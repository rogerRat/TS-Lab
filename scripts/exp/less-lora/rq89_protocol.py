"""Statistics for the long-warmup and loss-probe experiments."""

import numpy as np


def ranked_strata(scores, budget):
    scores = np.asarray(scores)
    if scores.ndim != 1 or budget <= 0:
        raise ValueError("Expected a score vector and positive budget")
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) < 3 * budget:
        raise ValueError("Too few valid candidates for disjoint strata")
    ordered = valid[np.lexsort((valid, -scores[valid]))]
    middle = len(ordered) // 2 - budget // 2
    return {"top": ordered[:budget], "mid": ordered[middle:middle + budget],
            "bot": ordered[-budget:]}


def cosine_summary(current, reference):
    current = np.asarray(current, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if current.shape != reference.shape or current.ndim != 2 or not len(current):
        raise ValueError("Expected matched nonempty gradient matrices")
    denominator = np.linalg.norm(current, axis=1) * np.linalg.norm(reference, axis=1)
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        raise ValueError("Probe gradients must be finite and nonzero")
    values = np.clip(np.einsum("ij,ij->i", current, reference) / denominator, -1, 1)
    low, median, high = np.percentile(values, [5, 50, 95])
    return dict(mean=float(values.mean()), median=float(median), std=float(values.std()),
                p05=float(low), p95=float(high), below_02=float((values < 0.2).mean()),
                below_zero=float((values < 0).mean()))


def warmup_audit(step, current, norms, initial, initial_norms, previous, previous_norms):
    for vector in (norms, initial_norms, previous_norms):
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape != (len(current),) or not np.isfinite(vector).all() or np.any(vector <= 0):
            raise ValueError("Expected one finite positive raw norm per window")
    low, median, high = np.percentile(norms, [10, 50, 90])
    mean = float(np.mean(norms, dtype=np.float64))
    adjacent = cosine_summary(current, previous)
    return dict(step=step, adjacent=adjacent, initial=cosine_summary(current, initial),
                raw_norm=dict(mean=mean, median=float(median), p10=float(low), p90=float(high),
                              relative_previous=mean / np.mean(previous_norms, dtype=np.float64) - 1,
                              relative_initial=mean / np.mean(initial_norms, dtype=np.float64) - 1),
                stable=step >= 400 and adjacent["mean"] >= 0.80)


def linear_reference(sketches, metric):
    sketches = np.asarray(sketches, dtype=np.float64)
    norms = np.linalg.norm(sketches, axis=1)
    valid = np.isfinite(norms) & (norms > 0)
    if not np.any(valid):
        raise ValueError("No valid reference gradients")
    if metric == "dot":
        return sketches[valid].mean(axis=0)
    if metric == "cos":
        return (sketches[valid] / norms[valid, None]).mean(axis=0)
    raise ValueError(f"Unsupported metric: {metric}")
