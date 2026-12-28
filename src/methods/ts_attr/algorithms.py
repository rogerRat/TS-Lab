"""TS-Attr statistical/spectral feature extraction and unique-neighbor selection."""
from __future__ import annotations

import numpy as np

FEATURES = (
    "mean", "std", "skew", "excess_kurtosis", "observed_fraction", "trend_correlation",
    "acf_1", "acf_24", "acf_96", "mean_absolute_change", "spectral_entropy",
    "dominant_frequency", "low_frequency_power", "high_frequency_power",
)


def attribute_rows(windows: np.ndarray) -> np.ndarray:
    """Compute 14 statistical, temporal, and spectral attributes per window."""
    available = np.isfinite(windows)
    count = available.sum(axis=1).clip(1)
    mean = np.where(available, windows, 0).sum(axis=1) / count
    centered = np.where(available, windows - mean[:, None], 0)
    variance = np.square(centered).sum(axis=1) / count
    scale = np.sqrt(variance)
    standard = centered / np.maximum(scale[:, None], 1e-12)
    skew = (standard ** 3).sum(axis=1) / count
    kurtosis = (standard ** 4).sum(axis=1) / count - 3
    offsets = np.arange(windows.shape[1])
    timeline = np.where(available, offsets - (available * offsets).sum(1)[:, None] / count[:, None], 0)
    timeline_norm = np.linalg.norm(timeline, axis=1)
    trend = (timeline * standard).sum(1) / (np.maximum(timeline_norm, 1e-12) * np.sqrt(count))
    correlations = [
        (standard[:, lag:] * standard[:, :-lag]).sum(axis=1)
        / (available[:, lag:] & available[:, :-lag]).sum(axis=1).clip(1)
        for lag in (1, 24, 96)
    ]
    pair_observed = available[:, 1:] & available[:, :-1]
    change = (abs(np.diff(standard, axis=1)) * pair_observed).sum(1) / pair_observed.sum(1).clip(1)
    power = np.abs(np.fft.rfft(standard, axis=1)[:, 1:]) ** 2
    power /= power.sum(axis=1, keepdims=True).clip(1e-12)
    entropy = -(power * np.log(power.clip(1e-12))).sum(axis=1) / np.log(power.shape[1])
    dominant = np.where(variance > 0, (power.argmax(1) + 1) / windows.shape[1], 0.)
    split = power.shape[1] // 4
    result = np.column_stack([
        mean, scale, skew, kurtosis, count / windows.shape[1], trend,
        *correlations, change, entropy, dominant,
        power[:, :split].sum(1), power[:, -split:].sum(1),
    ]).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite window attributes")
    return result


def extract_attribute_features(pool, rows: np.ndarray, *, chunk_size: int = 2048) -> np.ndarray:
    """Extract attribute vectors in chunks over a window pool."""
    return np.concatenate([
        attribute_rows(pool[rows[start:start + chunk_size]])
        for start in range(0, len(rows), chunk_size)
    ])


def round_robin_neighborhoods(index, query: np.ndarray, budget: int) -> np.ndarray:
    """Select unique nearest neighbors in round-robin order over query points."""
    active = query[:budget]
    selected = np.zeros(index.n, dtype=bool)
    out = []
    for lower in range(0, budget, len(active)):
        limit = min(len(active), budget - lower)
        for row in active[:limit]:
            depth = min(index.n, 16)
            while True:
                distance, neighbors = index.query(row, k=depth)
                distance, neighbors = np.atleast_1d(distance), np.atleast_1d(neighbors)
                order = np.lexsort((neighbors, distance))
                available = neighbors[order][~selected[neighbors[order]]]
                if len(available):
                    threshold = distance[np.flatnonzero(neighbors == available[0])[0]]
                    if threshold == distance[-1] and depth < index.n:
                        tied = np.asarray(
                            index.query_ball_point(row, np.nextafter(threshold, np.inf)),
                            dtype=int,
                        )
                        eligible = tied[~selected[tied]]
                        metric = np.square(index.data[eligible] - row).sum(axis=1)
                        chosen = eligible[np.lexsort((eligible, metric))[0]]
                    else:
                        chosen = available[0]
                    selected[chosen] = True
                    out.append(chosen)
                    break
                if depth == index.n:
                    raise ValueError("Not enough unique neighbors")
                depth = min(index.n, depth * 2)
    return np.asarray(out)
