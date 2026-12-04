"""Window-wise gradient sketches and deterministic cosine ranking."""
import numpy as np


def unit_rows(sketches):
    if not np.isfinite(sketches).all():
        raise ValueError("Nonfinite gradient sketch")
    norms = np.linalg.norm(sketches, axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("Nonfinite gradient norm")
    valid = norms > 0
    unit = np.zeros_like(sketches)
    np.divide(sketches, norms[:, None], out=unit, where=valid[:, None])
    return unit, valid


def ranked_prefix(scores, count):
    """Return the best rows by descending score and ascending stable window ID."""
    cut = np.partition(scores, len(scores) - count)[len(scores) - count]
    higher = np.flatnonzero(scores > cut)
    tied = np.flatnonzero(scores == cut)[:count - len(higher)]
    rows = np.concatenate((higher, tied))
    return rows[np.lexsort((rows, -scores[rows]))]


def round_robin(rankings, source_count, count):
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


def linear_top_rows(source_chunks, unit_references, count):
    """Rank once by the mean of the reference-wise cosine scores."""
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
