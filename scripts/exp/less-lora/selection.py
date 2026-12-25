"""Checkpoint-weighted ranking with stable window-ID ties."""
import gc
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from core import CONFIG, complete, replace_or_check_json, stage
from rr_resident import ResidentBlocks, mapped_sketches
from scoring import ranked_prefix

_RANKER_CACHE = {}


def clear_ranker_cache():
    """Release any cached CUDA resident candidate blocks."""
    if _RANKER_CACHE:
        _RANKER_CACHE.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_ranker(root, source, checkpoints, metric, device="cuda"):
    """Reuse a single Ranker instance across calls sharing checkpoints and metric."""
    key = (str(root), len(source), tuple(checkpoints), metric, str(device))
    ranker = _RANKER_CACHE.get(key)
    if ranker is None:
        clear_ranker_cache()
        ranker = Ranker(root, source, checkpoints, metric, device=device)
        _RANKER_CACHE[key] = ranker
    return ranker


def _evict_file_pages(fd, byte_offset, byte_length):
    if fd is None or byte_length <= 0 or not hasattr(os, "posix_fadvise"):
        return
    try:
        os.posix_fadvise(fd, byte_offset, byte_length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def cleanup_rr_tmp(root):
    tmp_dir = Path(root) / ".rr-tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)


def references(root, checkpoints, code, reference, pool, rows):
    arrays = []
    for checkpoint in checkpoints:
        file = root / "s01-grad-cache" / f"ckpt-{checkpoint}" / code / f"{reference}.npz"
        with np.load(file, allow_pickle=False) as cache:
            if not np.array_equal(cache["ids"], pool.ids):
                raise ValueError(f"Reference IDs changed: {file}")
            arrays.append(cache["sketches"][rows])
    return arrays


def to_vectors(array, metric, device):
    vectors = torch.from_numpy(array).to(device)
    norms = torch.linalg.vector_norm(vectors, dim=1)
    valid = norms > 0
    if metric == "cos":
        vectors = vectors / torch.where(valid, norms, 1.0)[:, None]
    return vectors, valid


class Ranker:
    """Read one candidate shard at a time and keep sorted ranking prefixes."""

    def __init__(self, root, source, checkpoints, metric, device="cuda"):
        self.root = Path(root)
        self.source = source
        self.paths = [self.root / "s01-grad-cache" / f"ckpt-{n}" / "source" for n in checkpoints]
        self.metric, self.device = metric, device
        self.bits = len(source).bit_length()
        self.mask = (1 << self.bits) - 1
        gib = int(os.environ.get("LESS_RR_RESIDENT_GIB", "0"))
        self.resident = ResidentBlocks(gib * 2**30) if gib and str(device).startswith("cuda") else None

    def candidate_blocks(self):
        size = CONFIG["shard_rows"]
        for start in range(0, len(self.source), size):
            end = min(start + size, len(self.source))
            cached = self.resident.get(start) if self.resident is not None else None
            if cached is not None:
                vectors, valid = cached
                yield start, end, vectors, valid
                continue
            batch = []
            for directory in self.paths:
                path = directory / f"{start:08d}.npz"
                with np.load(path, allow_pickle=False) as cache:
                    if not np.array_equal(cache["ids"], self.source.ids[start:end]):
                        raise ValueError("Source gradient IDs changed")
                    sketches = cache["sketches"] if self.resident is None else mapped_sketches(path)
                    batch.append(to_vectors(sketches, self.metric, self.device))
            vectors, masks = zip(*batch)
            valid = torch.stack(masks).all(0)
            if self.resident is not None:
                self.resident.put(start, vectors, valid)
            yield start, end, vectors, valid

    def reference_vectors(self, sketches):
        vectors, masks = zip(*(to_vectors(array, self.metric, self.device) for array in sketches))
        valid = torch.stack(masks).all(0)
        if not bool(valid.any()):
            raise ValueError("The reference set contains no nonzero projected directions")
        return [matrix[valid] for matrix in vectors]

    @staticmethod
    def scores(source, references):
        result = references[0] @ source[0].T
        for left, right in zip(references[1:], source[1:]):
            result.addmm_(left, right.T)
        return result.div_(len(source))

    def linear(self, refs, count):
        centroid = [matrix.mean(0, keepdim=True) for matrix in refs]
        scores = np.empty(len(self.source), dtype=np.float32)
        for start, end, source, valid in self.candidate_blocks():
            value = self.scores(source, centroid).flatten().masked_fill_(~valid, -torch.inf)
            scores[start:end] = value.cpu().numpy()
        if np.isfinite(scores).sum() < count:
            raise ValueError("Insufficient eligible candidates")
        return ranked_prefix(scores, count)

    def _fill_score_strip(self, sub_refs, absolute, target, valid_mask=None):
        width = len(sub_refs[0])
        for start, end, source, valid in self.candidate_blocks():
            if valid_mask is not None:
                valid_mask[start:end] = valid.cpu().numpy()
            for offset in range(0, width, 128):
                sl = slice(offset, min(offset + 128, width))
                scores = self.scores(source, [m[sl] for m in sub_refs])
                if absolute:
                    scores.abs_()
                scores = (scores + 0.0).masked_fill_(~valid, -torch.inf)
                target[sl, start:end] = scores.cpu().numpy()

    def _build_score_matrix(self, refs, absolute, logger=None, allow_memmap=True):
        started = time.monotonic()
        width = len(refs[0])
        cols = len(self.source)
        matrix_bytes = width * cols * 4
        memmap_limit_gib = float(os.environ.get("LESS_RR_MEMMAP_GIB", "24"))
        use_memmap = allow_memmap and matrix_bytes > int(memmap_limit_gib * 2**30)
        valid_mask = np.zeros(cols, dtype=bool)
        if not use_memmap:
            matrix = np.empty((width, cols), dtype=np.float32)
            self._fill_score_strip(refs, absolute, matrix, valid_mask=valid_mask)
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize()
            if logger is not None:
                logger.info("stage=rr-matrix mode=ram shape=%dx%d elapsed=%.2fs",
                            width, cols, time.monotonic() - started)
            return matrix, valid_mask, None, None

        tmp_dir = self.root / ".rr-tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(tmp_dir).free
        reserve_bytes = 12 * 2**30
        if free_bytes < matrix_bytes + reserve_bytes:
            raise RuntimeError(
                f"Insufficient disk for RR memmap: need {matrix_bytes + reserve_bytes} bytes, "
                f"free {free_bytes} bytes"
            )
        tmp_path = tmp_dir / f"rr-matrix-{os.getpid()}-{time.time_ns()}.bin"
        row_block = max(128, int(os.environ.get("LESS_RR_ROW_BLOCK", "2048")))
        tmp_fp = tmp_path.open("w+b")
        try:
            tmp_fp.truncate(matrix_bytes)
            tmp_fp.flush()
            matrix = np.memmap(tmp_fp, mode="r+", dtype=np.float32, shape=(width, cols))
            buf = np.empty((min(row_block, width), cols), dtype=np.float32)
            fd = tmp_fp.fileno()
            row_bytes = cols * 4
            for row_start in range(0, width, row_block):
                row_end = min(row_start + row_block, width)
                chunk_rows = row_end - row_start
                sub_refs = [m[row_start:row_end] for m in refs]
                view = buf[:chunk_rows]
                self._fill_score_strip(sub_refs, absolute, view,
                                       valid_mask=valid_mask if row_start == 0 else None)
                matrix[row_start:row_end, :] = view
                matrix.flush()
                _evict_file_pages(fd, row_start * row_bytes, chunk_rows * row_bytes)
            del buf
            if str(self.device).startswith("cuda"):
                torch.cuda.synchronize()
            if logger is not None:
                logger.info("stage=rr-matrix mode=memmap shape=%dx%d row_block=%d elapsed=%.2fs",
                            width, cols, row_block, time.monotonic() - started)
            return matrix, valid_mask, tmp_fp, tmp_path
        except Exception:
            tmp_fp.close()
            tmp_path.unlink(missing_ok=True)
            raise

    def score_matrix(self, refs, absolute, logger=None):
        matrix, valid_mask, _, _ = self._build_score_matrix(
            refs, absolute, logger=logger, allow_memmap=False)
        return matrix, valid_mask

    def round_robin(self, refs, count, absolute, logger):
        active = [matrix[:count] for matrix in refs]
        matrix, valid_mask, tmp_fp, tmp_path = self._build_score_matrix(
            active, absolute, logger=logger, allow_memmap=True)
        try:
            evict_fd = tmp_fp.fileno() if tmp_fp is not None else None
            return cpu_replay_rr(matrix, valid_mask, count, logger=logger, evict_fd=evict_fd)
        finally:
            del matrix
            if tmp_fp is not None:
                tmp_fp.close()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def select(self, sketches, count, selector, absolute, logger):
        refs = self.reference_vectors(sketches)
        if selector == "linear" and not absolute:
            return self.linear(refs, count)
        if selector == "rr":
            return self.round_robin(refs, count, absolute, logger)
        raise ValueError("Unexpected selector")


def selection(root, source, code, destination, pool, ref_rows, reference, selector, metric,
              checkpoints, count, logger, *, absolute=False):
    path = root / "selections" / code / destination
    path.mkdir(parents=True, exist_ok=True)
    replace_or_check_json(path / "contract.json", dict(reference=reference, selector=selector,
                          metric=metric, checkpoints=list(checkpoints), budget=count,
                          absolute=absolute, reference_window_ids=pool.ids[ref_rows].tolist()))
    target = path / "rows.npz"
    if not (path / ".complete").exists():
        sketches = references(root, checkpoints, code, reference, pool, ref_rows)
        with stage(logger, f"select/{code}/{destination}"):
            rows = get_ranker(root, source, checkpoints, metric).select(
                sketches, count, selector, absolute, logger)
        with target.with_suffix(".partial").open("wb") as stream:
            np.savez(stream, rows=rows, ids=source.ids[rows])
        target.with_suffix(".partial").replace(target)
        complete(path)
    with np.load(target, allow_pickle=False) as block:
        rows = block["rows"]
        if len(rows) != count or not np.array_equal(source.ids[rows], block["ids"]):
            raise ValueError(f"Frozen candidate budget or IDs differ: {path}")
    return target


def cpu_replay_rr(matrix, valid_mask, count, logger=None, *, evict_fd=None):
    """Pure CPU Round-Robin replay on a precomputed static score matrix."""
    started = time.monotonic()
    width, source_count = matrix.shape
    valid_count = int(valid_mask.sum())
    if valid_count < count:
        raise ValueError("Insufficient eligible candidates")
    per_ref = (count + width - 1) // width
    limit = min(valid_count, count, max(min(count, 256), min(count, per_ref * 4)), 4096)
    rankings = np.empty((width, limit), dtype=np.int64)
    row_bytes = source_count * 4
    evict_batch = 256
    for r in range(width):
        rankings[r] = ranked_prefix(matrix[r], limit)
        if evict_fd is not None and ((r + 1) % evict_batch == 0 or r + 1 == width):
            start_row = (r // evict_batch) * evict_batch
            _evict_file_pages(evict_fd, start_row * row_bytes, (r - start_row + 1) * row_bytes)
    taken = np.zeros(source_count, dtype=bool)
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
            refill = upcoming[remaining <= 4]
            available = int((valid_mask & ~taken).sum())
            if available < count - step:
                raise ValueError("Candidate recount is below the remaining budget")
            take_len = min(limit, available)
            blocked = taken | ~valid_mask
            for updated_ref in refill:
                row_scores = np.where(blocked, -np.inf, matrix[updated_ref])
                fresh = ranked_prefix(row_scores, take_len)
                rankings[updated_ref, :len(fresh)] = fresh
                rankings[updated_ref, len(fresh):] = fresh[0]
                if evict_fd is not None:
                    _evict_file_pages(evict_fd, int(updated_ref) * row_bytes, row_bytes)
            cursor[refill] = 0
            index = 0
            refills += 1
            if logger is not None:
                logger.info("stage=rr-refill selected=%d/%d references=%d", step, count, len(refill))
        row = rankings[ref, index]
        cursor[ref] = index + 1
        taken[row] = True
        result[step] = row
    if logger is not None:
        logger.info("stage=rr windows=%d active_references=%d refills=%d cpu_replay_seconds=%.2f",
                    count, width, refills, time.monotonic() - started)
    return result
