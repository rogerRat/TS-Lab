"""BF16 dense score-matrix construction, LRU cache eviction, and bit-exact replay."""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = str(_Path(__file__).resolve().parents[2])
for _source_path in (_PROJECT_ROOT, str(_Path(_PROJECT_ROOT) / "src")):
    if _source_path not in sys.path:
        sys.path.insert(0, _source_path)

import json
from pathlib import Path
import shutil
import time
from typing import Sequence

import numpy as np
import torch

from scripts.tools.fast_selection import ranked_prefix
from scripts.tools.runtime import replace_or_check_json, stage, write_json
from scripts.tools.shard_io import write_score_blocks

SCORE_VERSION = "bf16-signed-v1"


class DenseScoreBank:
    """Hold BF16 candidate gradient banks and norms across checkpoints on device."""

    def __init__(
        self,
        banks: dict[int, torch.Tensor],
        norms: dict[int, torch.Tensor],
        source_ids: np.ndarray,
        *,
        device: str | torch.device = "cuda",
    ) -> None:
        self.banks = banks
        self.norms = norms
        self.source_ids = source_ids
        self.device = device

    @classmethod
    def from_shards(
        cls,
        shard_dirs: dict[int, Path],
        source_ids: np.ndarray,
        shard_rows: int,
        *,
        device: str | torch.device = "cuda",
        array_key: str = "sketches",
        id_key: str = "ids",
        logger=None,
    ) -> "DenseScoreBank":
        if not shard_dirs:
            raise ValueError("shard_dirs must be non-empty")
        total = len(source_ids)
        banks: dict[int, torch.Tensor] = {}
        norms: dict[int, torch.Tensor] = {}
        for checkpoint, directory in shard_dirs.items():
            bank = None
            norm_vec = torch.empty(total, dtype=torch.float32, device=device)
            for start in range(0, total, shard_rows):
                end = min(start + shard_rows, total)
                path = Path(directory) / f"{start:08d}.npz"
                with np.load(path, allow_pickle=False) as block:
                    if not np.array_equal(block[id_key], source_ids[start:end]):
                        raise ValueError(f"Source gradient IDs changed: {path}")
                    sketches = torch.from_numpy(block[array_key]).to(device=device)
                if bank is None:
                    bank = torch.empty((total, sketches.shape[1]), dtype=torch.bfloat16, device=device)
                norm_vec[start:end] = torch.linalg.vector_norm(sketches, dim=1)
                bank[start:end] = sketches.to(torch.bfloat16)
            if bank is None:
                raise ValueError("Empty source gradient cache")
            banks[checkpoint] = bank
            norms[checkpoint] = norm_vec
            if logger is not None:
                logger.info(
                    "stage=dense-bank-loaded checkpoint=%s rows=%d valid=%d",
                    checkpoint,
                    total,
                    int((norm_vec > 0).sum()),
                )
        return cls(banks, norms, source_ids, device=device)

    def prepare_references(
        self,
        sketches_by_checkpoint: dict[int, np.ndarray],
        checkpoints: Sequence[int],
    ) -> tuple[np.ndarray, list[torch.Tensor], list[torch.Tensor]]:
        refs: list[torch.Tensor] = []
        norms: list[torch.Tensor] = []
        for checkpoint in checkpoints:
            values = torch.from_numpy(sketches_by_checkpoint[checkpoint]).to(
                device=self.device, dtype=torch.bfloat16
            )
            row_norm = torch.linalg.vector_norm(values.float(), dim=1)
            refs.append(values)
            norms.append(row_norm)
        valid = torch.stack([row_norm > 0 for row_norm in norms]).all(0)
        return (
            np.flatnonzero(valid.cpu().numpy()),
            [values[valid] for values in refs],
            [row_norm[valid] for row_norm in norms],
        )

    def valid(self, checkpoints: Sequence[int]) -> torch.Tensor:
        return torch.stack([self.norms[checkpoint] > 0 for checkpoint in checkpoints]).all(0)

    def score(
        self,
        refs: Sequence[torch.Tensor],
        norms: Sequence[torch.Tensor],
        checkpoints: Sequence[int],
        metric: str,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        if metric not in ("cos", "dot"):
            raise ValueError(f"Unsupported metric: {metric}")
        total = None
        for checkpoint, ref, norm in zip(checkpoints, refs, norms):
            score = torch.mm(ref, self.banks[checkpoint].T).float()
            if metric == "cos":
                source_norm = self.norms[checkpoint]
                score.div_(norm[:, None])
                score.div_(torch.where(source_norm > 0, source_norm, 1.0))
                score.clamp_(-1, 1)
            total = score if total is None else total.add_(score)
        assert total is not None
        total.div_(len(checkpoints)).masked_fill_(~valid, -torch.inf)
        return total.to(torch.bfloat16).view(torch.int16)


def evict_replayed_matrices(
    cache_root: Path,
    required_bytes: int,
    *,
    reserve_bytes: int,
    marker_name: str = ".replayed",
    filename: str = "scores.npy",
    logger=None,
) -> None:
    """Evict oldest already-replayed score matrices until free space suffices."""
    cache_root.mkdir(parents=True, exist_ok=True)
    needed = required_bytes + reserve_bytes
    ready = sorted(cache_root.rglob(marker_name), key=lambda item: item.stat().st_mtime)
    for marker in ready:
        if shutil.disk_usage(cache_root).free >= needed:
            return
        matrix = marker.parent / filename
        if matrix.exists():
            bytes_used = matrix.stat().st_blocks * 512
            matrix.unlink()
            if logger is not None:
                logger.info(
                    "stage=score-cache-evict matrix=%s allocated_bytes=%d",
                    matrix,
                    bytes_used,
                )
    if shutil.disk_usage(cache_root).free < needed:
        raise RuntimeError(f"Insufficient space for score matrix: need {needed} bytes")


def build_score_matrix(
    bank: DenseScoreBank,
    cache_root: Path,
    dest: Path,
    sketches_by_checkpoint: dict[int, np.ndarray],
    checkpoints: Sequence[int],
    metric: str,
    *,
    row_block: int = 128,
    reserve_bytes: int = 12 * 2**30,
    use_overlap_writer: bool = True,
    label: str = "matrix",
    logger=None,
) -> tuple[np.ndarray, dict]:
    """Compute and persist a BF16 (int16-viewed) dense score matrix with atomic rename."""
    dest.mkdir(parents=True, exist_ok=True)
    ref_started = time.monotonic()
    indices, refs, norms = bank.prepare_references(sketches_by_checkpoint, checkpoints)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    reference_seconds = time.monotonic() - ref_started
    shape = (len(indices), len(bank.source_ids))
    if not shape[0]:
        raise ValueError(f"No nonzero reference windows: {label}")
    target = dest / "scores.npy"
    stats_file = dest / "matrix.json"
    replace_or_check_json(
        dest / "contract.json",
        {
            "scoring": SCORE_VERSION,
            "shape": list(shape),
            "checkpoints": list(checkpoints),
            "metric": metric,
            "reference_original_rows": indices.tolist(),
        },
    )
    if target.exists() and stats_file.exists():
        return indices, json.loads(stats_file.read_text(encoding="ascii"))

    partial = dest / "scores.partial.npy"
    partial.unlink(missing_ok=True)
    evict_replayed_matrices(
        cache_root, shape[0] * shape[1] * 2 + 4096, reserve_bytes=reserve_bytes, logger=logger
    )
    started = time.monotonic()
    valid = bank.valid(checkpoints)
    trace = dest / f"build-{time.time_ns()}.jsonl"

    def score_rows(start: int, end: int) -> torch.Tensor:
        return bank.score(
            [ref[start:end] for ref in refs],
            [norm[start:end] for norm in norms],
            checkpoints,
            metric,
            valid,
        )

    def _run_build() -> float:
        matrix = np.lib.format.open_memmap(partial, mode="w+", dtype=np.int16, shape=shape)
        with trace.open("w", encoding="ascii", buffering=1) as stream:
            if use_overlap_writer:
                write_score_blocks(matrix, shape[0], row_block, score_rows, trace_stream=stream)
            else:
                for start in range(0, shape[0], row_block):
                    end = min(start + row_block, shape[0])
                    t0 = time.monotonic()
                    values = score_rows(start, end)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t1 = time.monotonic()
                    arr = values.cpu().numpy()
                    t2 = time.monotonic()
                    matrix[start:end] = arr
                    t3 = time.monotonic()
                    stream.write(
                        json.dumps(
                            {
                                "start": start,
                                "end": end,
                                "gpu_score_seconds": t1 - t0,
                                "device_to_host_seconds": t2 - t1,
                                "mmap_copy_seconds": t3 - t2,
                            }
                        )
                        + "\n"
                    )
            flush_start = time.monotonic()
            matrix.flush()
            flush_seconds = time.monotonic() - flush_start
            stream.write(json.dumps({"flush_seconds": flush_seconds}) + "\n")
        del matrix
        partial.replace(target)
        return flush_seconds

    if logger is not None:
        with stage(logger, f"matrix/{label}"):
            flush_seconds = _run_build()
    else:
        flush_seconds = _run_build()

    report = {
        "wall_seconds": time.monotonic() - started,
        "allocated_bytes": target.stat().st_blocks * 512,
        "valid_reference_rows": shape[0],
        "candidate_rows": shape[1],
        "score_encoding": "bf16",
        "reference_prepare_seconds": reference_seconds,
        "flush_seconds": flush_seconds,
        "raw_timing_file": trace.name,
        "writer": "pinned-overlap" if use_overlap_writer else "serial",
    }
    write_json(stats_file, report)
    return indices, report


def _read_score_rows(matrix: np.ndarray, rows: np.ndarray, device: str | torch.device, trace: list | None) -> torch.Tensor:
    started = time.monotonic()
    values = matrix.read_rows(rows) if hasattr(matrix, "read_rows") else matrix[rows]
    loaded = time.monotonic()
    tensor = values if torch.is_tensor(values) else torch.from_numpy(values).to(device=device)
    if trace is not None:
        trace.append(
            {
                "matrix_rows": rows.tolist(),
                "host_read_seconds": loaded - started,
                "host_to_device_seconds": time.monotonic() - loaded,
            }
        )
    return tensor


def replay_linear(
    matrix: np.ndarray,
    rows: np.ndarray,
    valid: torch.Tensor,
    budget: int,
    *,
    block_size: int = 512,
    trace: list | None = None,
    prior: tuple[torch.Tensor, int] | None = None,
) -> np.ndarray:
    """Replay linear mean selection from a BF16 int16-viewed score matrix."""
    device = valid.device
    if prior is None:
        total, offset = torch.zeros(len(valid), device=device), 0
    else:
        total, offset = prior
    for start in range(offset, len(rows), block_size):
        scores = _read_score_rows(matrix, rows[start : start + block_size], device, trace).view(
            torch.bfloat16
        )
        t0 = time.monotonic()
        total += scores.float().masked_fill_(~valid, 0.0).sum(0)
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()
        if trace is not None:
            trace[-1]["gpu_reduce_seconds"] = time.monotonic() - t0
    t0 = time.monotonic()
    scores_np = total.div_(len(rows)).masked_fill_(~valid, -torch.inf).cpu().numpy()
    t1 = time.monotonic()
    if int(np.isfinite(scores_np).sum()) < budget:
        raise ValueError("Insufficient eligible candidates for linear replay")
    selected = ranked_prefix(scores_np, budget)
    if trace is not None:
        trace.append(
            {
                "final_reduce_and_device_to_host_seconds": t1 - t0,
                "cpu_rank_seconds": time.monotonic() - t1,
            }
        )
    return selected


def replay_rr(
    matrix: np.ndarray,
    rows: np.ndarray,
    valid: torch.Tensor,
    budget: int,
    *,
    absolute: bool = False,
    block_size: int = 512,
    prefix_len: int = 128,
    refill_threshold: int = 4,
    trace: list | None = None,
) -> np.ndarray:
    """Replay signed or absolute round-robin selection from a BF16 score matrix."""
    rows = rows[:budget]
    width, candidate_count = len(rows), len(valid)
    device = valid.device
    bits = max(1, candidate_count.bit_length())
    mask = (1 << bits) - 1
    tie = mask - torch.arange(candidate_count, dtype=torch.int64, device=device)
    taken = np.zeros(candidate_count, dtype=bool)
    k = min(prefix_len, candidate_count)

    def prefixes(refs: np.ndarray) -> tuple[np.ndarray, int]:
        keep = valid & ~torch.from_numpy(taken).to(device=device)
        available = int(keep.sum())
        chunks = []
        for start in range(0, len(refs), block_size):
            value = _read_score_rows(matrix, refs[start : start + block_size], device, trace)
            t0 = time.monotonic()
            value = value.to(torch.int32)
            magnitude = value & 0x7FFF
            ordered = (
                magnitude
                if absolute
                else torch.where(
                    magnitude == 0,
                    0,
                    torch.where(value < 0, value ^ 0x7FFF, value),
                )
            )
            keys = ((ordered.to(torch.int64) << bits) | tie).masked_fill_(
                ~keep, torch.iinfo(torch.int64).min
            )
            best = torch.topk(keys, k, dim=1).values
            out = mask - (best & mask)
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.monotonic()
            chunks.append(out.cpu().numpy()[:, :available])
            if trace is not None:
                trace[-1].update(
                    gpu_rank_seconds=t1 - t0,
                    device_to_host_seconds=time.monotonic() - t1,
                )
        return np.concatenate(chunks), available

    t_init = time.monotonic()
    rankings, available = prefixes(rows)
    if available < budget:
        raise ValueError("Insufficient eligible candidates for RR replay")
    initial_seconds = time.monotonic() - t_init
    refill_seconds = 0.0
    t_dispatch = time.monotonic()
    cursor = np.zeros(width, dtype=np.int64)
    selected = np.empty(budget, dtype=np.int64)
    for step in range(budget):
        ref = step % width
        index = cursor[ref]
        while index < rankings.shape[1] and taken[rankings[ref, index]]:
            index += 1
        if index == rankings.shape[1]:
            upcoming = (ref + np.arange(min(width, budget - step))) % width
            refill = upcoming[np.sum(~taken[rankings[upcoming]], axis=1) <= refill_threshold]
            t_refill = time.monotonic()
            fresh, available = prefixes(rows[refill])
            refill_seconds += time.monotonic() - t_refill
            if available < budget - step:
                raise ValueError("Candidate recount is below the remaining budget")
            for row, candidates in zip(refill, fresh):
                rankings[row, : len(candidates)] = candidates
                rankings[row, len(candidates) :] = candidates[0]
            cursor[refill] = 0
            index = 0
        candidate = rankings[ref, index]
        cursor[ref] = index + 1
        taken[candidate] = True
        selected[step] = candidate
    if trace is not None:
        trace.append(
            {
                "initial_prefix_seconds": initial_seconds,
                "refill_prefix_seconds": refill_seconds,
                "cpu_rr_dispatch_seconds": time.monotonic() - t_dispatch - refill_seconds,
            }
        )
    return selected
