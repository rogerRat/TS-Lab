"""Task-level paired relative comparisons and deterministic bootstrap intervals."""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np


def paired_bootstrap_summary(
    rows: Sequence[Mapping[str, Any]],
    groups: Mapping[str, Sequence[str]],
    metrics: Sequence[str] = ("mase", "wql"),
    *,
    replicates: int = 10000,
    seed: int = 0,
    task_key: str = "task",
) -> list[dict[str, Any]]:
    """Aggregate task means and paired bootstrap 95% CIs across task groups."""
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    rng = np.random.default_rng(seed)
    summaries: list[dict[str, Any]] = []
    for label, codes in groups.items():
        if not codes:
            continue
        for metric in metrics:
            means = np.array(
                [
                    np.mean([row[metric] for row in rows if row[task_key] == code])
                    for code in codes
                ],
                dtype=np.float64,
            )
            indices = rng.integers(0, len(means), size=(replicates, len(means)))
            low, high = np.quantile(means[indices].mean(axis=1), (0.025, 0.975))
            summaries.append(
                {
                    "group": label,
                    "metric": metric,
                    "tasks": len(means),
                    "mean": float(means.mean()),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "wins": int((means < 0).sum()),
                    "losses": int((means > 0).sum()),
                    "ties": int((means == 0).sum()),
                }
            )
    return summaries


def compare_paired_metrics(
    load_metrics: Callable[[Any, str, int], Mapping[str, float]],
    treatment: Any,
    control: Any,
    codes: Sequence[str],
    seeds: Sequence[int],
    groups: Mapping[str, Sequence[str]],
    *,
    metrics: Sequence[str] = ("mase", "wql"),
    replicates: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute paired relative delta (arm / base - 1) and bootstrap summary."""
    rows: list[dict[str, Any]] = []
    for code in codes:
        for run_seed in seeds:
            arm = load_metrics(treatment, code, run_seed)
            base = load_metrics(control, code, run_seed)
            if any(base[metric] <= 0 for metric in metrics):
                raise ValueError(f"Zero or negative paired baseline denominator: {code}/{run_seed}")
            rows.append(
                {
                    "task": code,
                    "seed": run_seed,
                    **{metric: arm[metric] / base[metric] - 1.0 for metric in metrics},
                }
            )
    return {
        "treatment": treatment,
        "comparator": control,
        "pairs": rows,
        "summary": paired_bootstrap_summary(
            rows, groups, metrics, replicates=replicates, seed=seed
        ),
    }
