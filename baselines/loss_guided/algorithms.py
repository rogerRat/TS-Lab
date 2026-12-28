"""Loss-Guided TSFM central-difficulty interval selection kernel."""
from __future__ import annotations

import numpy as np


def middle_rows(loss: np.ndarray, keys: np.ndarray, budget: int) -> tuple[np.ndarray, dict[str, int]]:
    """Allocate largest-remainder quotas per stratum and pick centered loss ranks."""
    names, sizes = np.unique(keys, return_counts=True)
    quotas, remainders = np.divmod(sizes * budget, len(keys))
    remaining = budget - int(quotas.sum())
    quotas[np.argsort(-remainders, kind="stable")[:remaining]] += 1
    result = []
    for name, quota in zip(names, quotas, strict=True):
        rows = np.flatnonzero(keys == name)
        ranks = rows[np.lexsort((rows, loss[rows]))]
        begin = (len(rows) - quota) // 2
        result.append(ranks[begin:begin + quota])
    return np.sort(np.concatenate(result)), dict(zip(names.tolist(), quotas.tolist(), strict=True))
