"""GPU-accelerated gradient selection: sharded RR/linear and temporal-NMS RR."""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = str(_Path(__file__).resolve().parents[2])
for _source_path in (_PROJECT_ROOT, str(_Path(_PROJECT_ROOT) / "src")):
    if _source_path not in sys.path:
        sys.path.insert(0, _source_path)

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from scripts.tools.shard_io import ResidentBlocks, mapped_npz_array


def unit_rows(sketches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate finiteness and return L2-normalized rows and nonzero mask."""
    if not np.isfinite(sketches).all():
        raise ValueError("Nonfinite gradient sketch")
    norms = np.linalg.norm(sketches, axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("Nonfinite gradient norm")
    valid = norms > 0
    unit = np.zeros_like(sketches)
    np.divide(sketches, norms[:, None], out=unit, where=valid[:, None])
    return unit, valid


def ranked_prefix(scores: np.ndarray, count: int) -> np.ndarray:
    """Return top-count indices ordered by descending score, ascending row ID."""
    if count <= 0:
        raise ValueError("count must be positive")
    if count > len(scores):
        raise ValueError("count exceeds score length")
    cut = np.partition(scores, len(scores) - count)[len(scores) - count]
    higher = np.flatnonzero(scores > cut)
    tied = np.flatnonzero(scores == cut)[: count - len(higher)]
    rows = np.concatenate((higher, tied))
    return rows[np.lexsort((rows, -scores[rows]))]


def to_device_vectors(
    array: np.ndarray,
    metric: str,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transfer gradient sketches to device and normalize when metric is cos."""
    if metric not in ("cos", "dot"):
        raise ValueError(f"Unsupported metric: {metric}")
    vectors = torch.from_numpy(array).to(device)
    norms = torch.linalg.vector_norm(vectors, dim=1)
    valid = norms > 0
    if metric == "cos":
        vectors = vectors / torch.where(valid, norms, 1.0)[:, None]
    return vectors, valid


class ShardedRanker:
    """Stream sharded gradient caches with optional zero-copy mmap and GPU caching."""

    def __init__(
        self,
        checkpoint_dirs: Sequence[Path],
        expected_ids: np.ndarray,
        shard_rows: int,
        *,
        metric: str = "cos",
        device: str | torch.device = "cuda",
        resident_budget_bytes: int = 0,
        array_key: str = "sketches",
        id_key: str = "ids",
    ) -> None:
        if not checkpoint_dirs:
            raise ValueError("checkpoint_dirs must be non-empty")
        if shard_rows <= 0:
            raise ValueError("shard_rows must be positive")
        if metric not in ("cos", "dot"):
            raise ValueError(f"Unsupported metric: {metric}")
        self.paths = [Path(directory) for directory in checkpoint_dirs]
        self.expected_ids = expected_ids
        self.total_rows = len(expected_ids)
        self.shard_rows = int(shard_rows)
        self.metric = metric
        self.device = device
        self.array_key = array_key
        self.id_key = id_key
        self.bits = max(1, self.total_rows.bit_length())
        self.mask = (1 << self.bits) - 1
        use_resident = resident_budget_bytes > 0 and str(device).startswith("cuda")
        self.resident = ResidentBlocks(resident_budget_bytes) if use_resident else None

    def candidate_blocks(self):
        for start in range(0, self.total_rows, self.shard_rows):
            end = min(start + self.shard_rows, self.total_rows)
            cached = self.resident.get(start) if self.resident is not None else None
            if cached is not None:
                vectors, valid = cached
                yield start, end, vectors, valid
                continue
            batch = []
            for directory in self.paths:
                path = directory / f"{start:08d}.npz"
                with np.load(path, allow_pickle=False) as cache:
                    if not np.array_equal(cache[self.id_key], self.expected_ids[start:end]):
                        raise ValueError(f"Source gradient IDs changed: {path}")
                    sketches = (
                        cache[self.array_key]
                        if self.resident is None
                        else mapped_npz_array(path, self.array_key)
                    )
                    batch.append(to_device_vectors(sketches, self.metric, self.device))
            vectors, masks = zip(*batch)
            valid = torch.stack(masks).all(0)
            if self.resident is not None:
                self.resident.put(start, vectors, valid)
            yield start, end, vectors, valid

    def reference_vectors(self, sketches_by_checkpoint: Sequence[np.ndarray]) -> list[torch.Tensor]:
        if len(sketches_by_checkpoint) != len(self.paths):
            raise ValueError("Reference checkpoints must match ranker checkpoints")
        vectors, masks = zip(
            *(to_device_vectors(array, self.metric, self.device) for array in sketches_by_checkpoint)
        )
        valid = torch.stack(masks).all(0)
        if not bool(valid.any()):
            raise ValueError("The reference set contains no nonzero projected directions")
        return [matrix[valid] for matrix in vectors]

    @staticmethod
    def scores(source: Sequence[torch.Tensor], references: Sequence[torch.Tensor]) -> torch.Tensor:
        result = references[0] @ source[0].T
        for left, right in zip(references[1:], source[1:]):
            result.addmm_(left, right.T)
        return result.div_(len(source))

    def linear(self, refs: Sequence[torch.Tensor], count: int) -> np.ndarray:
        centroid = [matrix.mean(0, keepdim=True) for matrix in refs]
        scores = np.empty(self.total_rows, dtype=np.float32)
        for start, end, source, valid in self.candidate_blocks():
            value = self.scores(source, centroid).flatten().masked_fill_(~valid, -torch.inf)
            scores[start:end] = value.cpu().numpy()
        if int(np.isfinite(scores).sum()) < count:
            raise ValueError("Insufficient eligible candidates")
        return ranked_prefix(scores, count)

    def prefixes(
        self,
        refs: Sequence[torch.Tensor],
        size: int,
        *,
        absolute: bool = False,
        excluded: np.ndarray | None = None,
        ref_tile: int = 128,
    ) -> tuple[np.ndarray, int]:
        width = len(refs[0])
        top = torch.full((width, size), torch.iinfo(torch.int64).min, device=self.device)
        available = torch.zeros((), dtype=torch.int64, device=self.device)
        for start, end, source, valid in self.candidate_blocks():
            if excluded is not None:
                valid = valid & ~torch.from_numpy(excluded[start:end]).to(self.device)
            available += valid.sum()
            rows = self.mask - torch.arange(start, end, device=self.device)
            for offset in range(0, width, ref_tile):
                sl = slice(offset, min(offset + ref_tile, width))
                scores = self.scores(source, [matrix[sl] for matrix in refs])
                if absolute:
                    scores.abs_()
                scores = (scores + 0.0).masked_fill_(~valid, -torch.inf)
                bits = scores.view(torch.int32).to(torch.int64)
                ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
                keys = (ordered << self.bits) | rows
                best = torch.topk(keys, min(size, end - start), dim=1, sorted=False).values
                top[sl] = torch.topk(torch.cat((top[sl], best), dim=1), size, dim=1).values
        indices = (self.mask - (top & self.mask)).cpu().numpy()
        available_count = int(available)
        return indices[:, :available_count], available_count

    def round_robin(
        self,
        refs: Sequence[torch.Tensor],
        count: int,
        *,
        absolute: bool = False,
        prefix_size: int = 128,
        refill_threshold: int = 4,
        ref_tile: int = 128,
        logger=None,
    ) -> np.ndarray:
        active = [matrix[:count] for matrix in refs]
        width = len(active[0])
        limit = min(count, prefix_size)
        taken = np.zeros(self.total_rows, dtype=bool)
        rankings, available = self.prefixes(
            active, limit, absolute=absolute, excluded=taken, ref_tile=ref_tile
        )
        if available < count:
            raise ValueError("Insufficient eligible candidates")
        cursor = np.zeros(width, dtype=np.int64)
        result = np.empty(count, dtype=np.int64)
        refills = 0
        for step in range(count):
            ref = step % width
            index = cursor[ref]
            while index < rankings.shape[1] and taken[rankings[ref, index]]:
                index += 1
            if index == rankings.shape[1]:
                upcoming = (ref + np.arange(min(width, count - step))) % width
                remaining = np.sum(~taken[rankings[upcoming]], axis=1)
                refill = upcoming[remaining <= refill_threshold]
                fresh, available = self.prefixes(
                    [matrix[refill] for matrix in active],
                    limit,
                    absolute=absolute,
                    excluded=taken,
                    ref_tile=ref_tile,
                )
                if available < count - step:
                    raise ValueError("Candidate recount is below the remaining budget")
                for updated_ref, rows in zip(refill, fresh):
                    rankings[updated_ref, : len(rows)] = rows
                    rankings[updated_ref, len(rows) :] = rows[0]
                cursor[refill] = 0
                index = 0
                refills += 1
                if logger is not None:
                    logger.info(
                        "stage=rr-refill selected=%d/%d references=%d",
                        step,
                        count,
                        len(refill),
                    )
            row = rankings[ref, index]
            cursor[ref] = index + 1
            taken[row] = True
            result[step] = row
        if logger is not None:
            logger.info("stage=rr windows=%d active_references=%d refills=%d", count, width, refills)
        return result


def overlap_bounds(ids: np.ndarray, offsets: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exclusive same-trajectory overlap index intervals [left, right)."""
    trajectories, starts = ids.T
    positions = offsets[trajectories] + starts
    gaps = np.diff(positions)
    if np.any(gaps <= 0) or np.any(gaps[trajectories[1:] != trajectories[:-1]] < width):
        raise ValueError("Source rows are not sorted with disjoint trajectory coordinates")
    left = np.searchsorted(positions, positions - width, side="right")
    right = np.searchsorted(positions, positions + width, side="left")
    return left, right


def _rank_score_tile(scores: torch.Tensor, limit: int) -> np.ndarray:
    limit = min(limit, scores.shape[1])
    k = min(limit + 1, scores.shape[1])
    values, ids = scores.topk(k, dim=1)
    values_np, ids_np = values.cpu().numpy(), ids.cpu().numpy()
    result = np.full((len(values_np), limit), -1, dtype=np.int32)
    for index, (row, candidates) in enumerate(zip(values_np, ids_np)):
        finite = np.isfinite(row[:limit])
        count = int(finite.sum())
        if count == limit and k > limit and row[limit - 1] == row[limit]:
            result[index] = ranked_prefix(scores[index].cpu().numpy(), limit)
        else:
            row, candidates = row[:count], candidates[:count]
            result[index, :count] = candidates[np.lexsort((candidates, -row))]
    return result


def choose_temporal_nms_rr(
    rankings: np.ndarray,
    available: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    budget: int,
    replenish: Callable[[int, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, int]:
    """Select budget windows in round-robin order with trajectory overlap suppression."""
    cursors = np.zeros(len(rankings), dtype=np.int64)
    chosen = np.empty(budget, dtype=np.int64)
    refills = 0
    for step in range(budget):
        expert = step % len(rankings)
        ranks = rankings[expert]
        cursor = cursors[expert]
        while cursor < len(ranks) and ranks[cursor] >= 0 and not available[ranks[cursor]]:
            cursor += 1
        if cursor == len(ranks) or ranks[cursor] < 0:
            ranks = replenish(expert, available)
            rankings[expert] = ranks
            refills += 1
            cursor = 0
        row = ranks[cursor]
        if row < 0 or not available[row]:
            raise ValueError(f"Could not fill the NMS-RR budget; selected {step}/{budget}")
        chosen[step] = row
        cursors[expert] = cursor + 1
        available[left[row] : right[row]] = False
    return chosen, refills


def temporal_nms_round_robin(
    matrix: torch.Tensor,
    refs: torch.Tensor,
    valid: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    budget: int,
    *,
    prefix_size: int = 1024,
    ref_tile: int = 64,
) -> tuple[np.ndarray, int]:
    """Select non-overlapping same-trajectory windows by tiled GPU round-robin."""
    mask = torch.as_tensor(valid, device=matrix.device)
    ranks = np.empty((len(refs), min(prefix_size, len(matrix))), dtype=np.int32)
    for start in range(0, len(refs), ref_tile):
        scores = refs[start : start + ref_tile] @ matrix.T
        scores.masked_fill_(~mask, -torch.inf)
        ranks[start : start + len(scores)] = _rank_score_tile(scores, prefix_size)

    def replenish(expert: int, available: np.ndarray) -> np.ndarray:
        start = expert // ref_tile * ref_tile
        scores = (refs[start : start + ref_tile] @ matrix.T)[expert - start : expert - start + 1]
        scores.masked_fill_(~torch.as_tensor(available, device=matrix.device), -torch.inf)
        return _rank_score_tile(scores, prefix_size)[0]

    return choose_temporal_nms_rr(ranks, valid.copy(), left, right, budget, replenish)
