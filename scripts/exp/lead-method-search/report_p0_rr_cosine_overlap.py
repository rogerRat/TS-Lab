"""Summarize audited P0 source pools with equal weight per task."""

import csv
from collections import defaultdict
import json
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_p0_rr_cosine_overlap import BATCH, BINS, BUDGET, OUTPUT, write_json
from run_route_a import logger_for
from run import format_duration, stage


def read_csv(name):
    with (OUTPUT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def grouped(rows):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)
    return tasks


def summarize(rows, fields):
    # Random seeds are averaged within each task before summarizing tasks.
    result = {}
    for key in fields:
        per_task = [np.mean([float(row[key]) for row in runs if row[key]])
                    for runs in grouped(rows).values() if any(row[key] for row in runs)]
        result[key] = dict(mean=float(np.mean(per_task)), median=float(np.median(per_task)),
                           min=float(min(per_task)), max=float(max(per_task)), n=len(per_task))
    return result


def cosine_plot(axes, records, histograms, task_indices):
    probability = {}
    cdf = {}
    keys = ("max_cosine", "mean_cosine")
    grid = np.linspace(-1.0, 1.0, 401)
    for arm, runs in records.items():
        hist_by_task = []
        cdf_by_task = []
        for task in runs:
            index = task_indices[task]
            with np.load(OUTPUT / f"task-{index:02d}.npz", allow_pickle=False) as arrays:
                curves = []
                for row in runs[task]:
                    entry = []
                    for key in keys:
                        values = arrays[f"{arm}_{row['seed']}_{key}"]
                        scores = np.sort(values[np.isfinite(values)])
                        entry.append(np.searchsorted(scores, grid, side="right") / len(scores))
                    curves.append(entry)
                cdf_by_task.append(np.mean(curves, axis=0))
            seed_histograms = []
            for row in runs[task]:
                counts = histograms[(task, arm, row["seed"])]
                seed_histograms.append(counts / counts.sum())
            hist_by_task.append(np.mean(seed_histograms, axis=0))
        probability[arm] = np.mean(hist_by_task, axis=0)
        cdf[arm] = np.mean(cdf_by_task, axis=0)

    colors = dict(rr="#ac4625", random="#216b82")
    labels = dict(rr="1% RR", random="1% random")
    for arm in records:
        for axis, curve in zip(axes[:2], cdf[arm]):
            axis.plot(grid, curve, color=colors[arm], lw=2, label=labels[arm])
        axes[2].stairs(probability[arm] * 100, BINS, color=colors[arm], lw=2, label=labels[arm])
        x = [np.mean([100 * float(row["adjacent_fraction"]) for row in runs])
             for runs in records[arm].values()]
        y = [np.mean([float(row["trajectories"]) for row in runs])
             for runs in records[arm].values()]
        axes[3].scatter(x, y, alpha=0.75, s=29, color=colors[arm], label=labels[arm])

    for axis, title, xlabel, ylabel in zip(
        axes,
        ("Nearest reference", "Average across references", "All source-reference pairs", "Source diversity"),
        ("Maximum signed cosine", "Mean signed cosine", "Signed cosine", "Windows with a 128-step neighbor (%)"),
        ("Cumulative fraction", "Cumulative fraction", "Window pairs per bin (%)", "Distinct source trajectories"),
    ):
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=0.23)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left")
    axes[3].set_xlim(left=0)


def main():
    if not (OUTPUT / ".complete").is_file():
        raise ValueError("Expected a completed audit")
    logger = logger_for('p0-rr-cosine-overlap-report', 30, BATCH)
    started = time.monotonic()
    logger.info('stage=config output=%s bins=%d budget=%d', OUTPUT, len(BINS) - 1, BUDGET)
    selected = read_csv("by_task.csv")
    pool = read_csv("full_pool.csv")
    run = json.loads((OUTPUT / "run_summary.json").read_text())
    if len(selected) != run["selected_pools"] or len(pool) != run["tasks"]:
        raise ValueError("The task summary is incomplete")
    task_indices = {row["task"]: index for index, row in enumerate(pool, start=1)}
    logger.info("stage=aggregate tasks=%d pools=%d", len(pool), len(selected))
    arms = {name: [row for row in selected if row["arm"] == name] for name in ("rr", "random")}
    common = (
        "max_cosine_p05", "max_cosine_p25", "max_cosine_p50", "max_cosine_p75", "max_cosine_p95",
        "max_cosine_mean", "max_cosine_ge05", "max_cosine_ge08", "mean_cosine_p50", "mean_cosine_mean",
        "mean_cosine_positive", "trajectories", "adjacent_fraction", "adjacent_pairs",
        "overlapping_fraction", "top1_fraction", "top10_fraction", "ge08_trajectories",
        "ge08_adjacent_fraction", "ge08_overlapping_fraction", "ge08_top10_fraction", "valid",
    )
    measures = {name: summarize(rows, common) for name, rows in arms.items()}
    measures["rr"].update(summarize(arms["rr"], (
        "assigned_cosine_p05", "assigned_cosine_p25", "assigned_cosine_p50",
        "assigned_cosine_p75", "assigned_cosine_p95", "assigned_cosine_mean",
        "assigned_cosine_ge08", "assigned_cosine_ge05", "assigned_cosine_positive",
    )))
    measures["full_pool"] = summarize(pool, (
        "max_cosine_p50", "max_cosine_ge05", "max_cosine_ge08",
        "ge05_windows", "ge08_windows", "ge08_trajectories",
    ))
    measures["full_pool"]["tasks_under_budget_ge08"] = sum(int(row["ge08_windows"]) < BUDGET for row in pool)
    measures["full_pool"]["tasks_under_budget_ge05"] = sum(int(row["ge05_windows"]) < BUDGET for row in pool)
    pairs = dict()
    for metric in ("max_cosine_p50", "mean_cosine_mean", "max_cosine_ge08",
                   "trajectories", "adjacent_fraction", "overlapping_fraction"):
        r = {task: float(rows[0][metric]) for task, rows in grouped(arms["rr"]).items()}
        s = {task: np.mean([float(row[metric]) for row in rows])
             for task, rows in grouped(arms["random"]).items()}
        deltas = [r[task] - s[task] for task in r]
        pairs[metric] = dict(rr_higher=sum(1 for delta in deltas if delta > 0),
                             rr_lower=sum(1 for delta in deltas if delta < 0),
                             mean_delta=float(np.mean(deltas)))
    measures["rr_vs_random"] = pairs

    counts = defaultdict(list)
    for row in read_csv("pair_cosine_histogram.csv"):
        counts[(row["task"], row["arm"], row["seed"])].append(int(row["count"]))
    histograms = {key: np.array(values) for key, values in counts.items()}
    for name, rows in arms.items():
        fractions = []
        for task, runs in grouped(rows).items():
            per_seed = []
            for row in runs:
                hist = histograms[(task, name, row["seed"])]
                if hist.sum() != int(row["valid"]) * int(row["references"]):
                    raise ValueError(f"Invalid histogram pair count: {task}/{name}")
                per_seed.append(hist / hist.sum())
            fractions.append(np.mean(per_seed, axis=0))
        probability = np.mean(fractions, axis=0)
        measures[name]["pair_cosine_ge0"] = float(probability[50:].sum())
        measures[name]["pair_cosine_ge05"] = float(probability[75:].sum())
        measures[name]["pair_cosine_ge08"] = float(probability[90:].sum())
        median_bin = min(int(np.searchsorted(np.cumsum(probability), 0.5)), len(probability) - 1)
        measures[name]["pair_cosine_median_bin"] = BINS[median_bin:median_bin + 2].round(2).tolist()
    with stage(logger, "plot-and-save"):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
        cosine_plot(axes.ravel(), {name: grouped(rows) for name, rows in arms.items()},
                    histograms, task_indices)
        fig.suptitle("P0 union controls | Historical gradient alignment and source diversity", fontsize=15)
        fig.savefig(OUTPUT / "cosine_overlap.png", dpi=180)
        plt.close(fig)
        write_json(OUTPUT / "summary.json", measures)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), OUTPUT)



if __name__ == "__main__":
    main()
