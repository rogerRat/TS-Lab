"""LETS gradient sketch normalization, ranking, and round-robin selection kernels."""
from __future__ import annotations

import numpy as np
import torch


def unit_rows(sketches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-normalize finite gradient sketches and return validity mask."""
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
    """Return top-count indices by descending score and ascending stable ID."""
    cut = np.partition(scores, len(scores) - count)[len(scores) - count]
    higher = np.flatnonzero(scores > cut)
    tied = np.flatnonzero(scores == cut)[:count - len(higher)]
    rows = np.concatenate((higher, tied))
    return rows[np.lexsort((rows, -scores[rows]))]


def round_robin(rankings: np.ndarray, source_count: int, count: int) -> np.ndarray:
    """Consume one remaining candidate from each reference per turn."""
    if not len(rankings) or rankings.shape[1] < count:
        raise ValueError("Reference rankings do not cover the selection budget")
    taken = np.zeros(source_count, dtype=bool)
    cursors = np.zeros(len(rankings), dtype=np.int64)
    chosen = np.empty(count, dtype=np.int64)
    for step in range(count):
        reference = step % len(rankings)
        row = rankings[reference]
        cursor = cursors[reference]
        while taken[row[cursor]]:
            cursor += 1
        candidate = row[cursor]
        taken[candidate] = True
        chosen[step] = candidate
        cursors[reference] = cursor + 1
    return chosen


def linear_top_rows(source_chunks, unit_references: np.ndarray, count: int) -> tuple[np.ndarray, int]:
    """Rank once by the mean of reference-wise cosine scores (Linear-Cos)."""
    centroid = unit_references.mean(axis=0, dtype=np.float32)
    chunks = []
    for sketches in source_chunks:
        directions, valid = unit_rows(sketches)
        scores = directions @ centroid
        scores[~valid] = -np.inf
        chunks.append(scores)
    scores = np.concatenate(chunks)
    valid_count = int(np.isfinite(scores).sum())
    if valid_count < count:
        raise ValueError("Insufficient valid source gradients for linear selection")
    return ranked_prefix(scores, count), valid_count


def ranking_scores(banks, norms, refs, ref_norms, order, *, tile_size: int = 65536) -> torch.Tensor:
    """Compute cross-checkpoint averaged cosine similarity matrix for a reference block."""
    total = len(banks[0])
    scores = torch.empty((len(order), total), device=banks[0].device)
    for start in range(0, total, tile_size):
        end = min(start + tile_size, total)
        values = []
        available = torch.ones(end - start, dtype=torch.bool, device=banks[0].device)
        for bank, norm, ref, ref_norm in zip(banks, norms, refs, ref_norms, strict=True):
            part = bank[start:end].float()
            scales = norm[start:end]
            dot = ref[order] @ part.T
            dot /= ref_norm[order, None].clamp_min(1e-30)
            dot /= scales[None, :].clamp_min(1e-30)
            values.append(dot.clamp_(-1, 1))
            available &= scales > 0
        scores[:, start:end] = (sum(values) / len(values)).masked_fill(~available, -torch.inf)
    return scores


def pick_rr(
    banks,
    norms,
    refs,
    ref_norms,
    reference_valid,
    count: int,
    *,
    reference_block: int = 128,
    tile_size: int = 65536,
) -> np.ndarray:
    """Select unique candidates by round-robin cosine across valid references (RR-Cos)."""
    torch_device = banks[0].device
    active = torch.where(reference_valid)[0][:count]
    if not active.numel() or int(torch.stack([norm > 0 for norm in norms]).all(dim=0).sum()) < count:
        raise ValueError("Insufficient valid source or reference gradients")
    visited = torch.zeros(len(banks[0]), dtype=torch.bool, device=torch_device)
    chosen = torch.empty(count, device=torch_device, dtype=torch.long)
    position = 0
    while position < count:
        for block in active.split(reference_block):
            if position == count:
                break
            scores = ranking_scores(banks, norms, refs, ref_norms, block[:count - position], tile_size=tile_size)
            repeats = (count - position + len(scores) - 1) // len(scores) if len(active) <= reference_block else 1
            for _ in range(repeats):
                for score in scores[:count - position]:
                    masked = score.masked_fill(visited, -torch.inf)
                    candidate = masked.argmax()
                    visited.scatter_(0, candidate.reshape(1), True)
                    chosen[position] = candidate
                    position += 1
    return chosen.cpu().numpy()
