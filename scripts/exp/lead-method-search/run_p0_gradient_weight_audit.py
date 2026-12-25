"""Audit cached gradient magnitudes and matched P0 sampling weights on CPU."""

import argparse
from collections import defaultdict
import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import ASSETS, BASELINE, EXPERIMENT, ROOT, SOURCE_SKETCHES, WARMUP, complete, output_path, project_path, write_json
from run import format_duration, open_model, read_source, shard_slices, stage
from run_p0_rr_cosine_overlap import BUDGET, timestamp
from run_p0_union_controls import SEEDS, TOP as P0
from run_route_a import logger_for, random_rows, task_dir, write_csv
from select_p0_temporal_nms_rr import SELECTIONS

BATCH = "p0-gradient-weight-audit"
OUTPUT = output_path(EXPERIMENT, ROOT / "outputs" / EXPERIMENT / BATCH)
CROSSOVER = BUDGET * 3 / 29
BOUNDS = np.ceil(np.array([0.5, 1, 2]) * CROSSOVER).astype(int)
LABELS = ("<740", "740-1,479", "1,480-2,959", ">=2,960")
METRICS = ("mase", "wql")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def projected_norms(source, config, logger):
    result = np.empty(len(source), dtype=np.float32)
    started = time.monotonic()
    for start, end in shard_slices(source, config):
        with np.load(SOURCE_SKETCHES / f"{start:08d}.npz", allow_pickle=False) as block:
            if not np.array_equal(block["ids"], source.ids[start:end]):
                raise ValueError(f"Invalid archived source IDs at {start}")
            result[start:end] = np.linalg.norm(block["sketches"], axis=1)
        if end == len(source) or end % (config["shard_rows"] * 16) == 0:
            eta = (time.monotonic() - started) * (len(source) - end) / end
            logger.info("stage=projected-norm rows=%d/%d eta=%s", end, len(source), format_duration(eta))
    if not np.isfinite(result).all():
        raise ValueError("Invalid projected gradient norms")
    return result


def describe(values, threshold):
    quantiles = np.quantile(values, (0.01, 0.05, 0.10, 0.20, 0.25, 0.5, 0.75, 0.95, 0.99))
    return {**dict(zip(("p01", "p05", "p10", "p20", "p25", "p50", "p75", "p95", "p99"), map(float, quantiles))),
            "zero_fraction": float((values == 0).mean()),
            "bottom5_fraction": float((values <= threshold).mean())}


def pools(source, items):
    result = {}
    for item in items:
        root = SELECTIONS / task_dir(item).name
        rows = np.load(root / "selected.npy", allow_pickle=False)
        if (not (root / ".complete").is_file() or len(rows) != BUDGET
                or not np.array_equal(source.ids[rows], np.load(root / "source_window_ids.npy", allow_pickle=False))):
            raise ValueError(f"Invalid archived NMS selection: {root}")
        result["nms", item["id"]] = rows
    for seed in SEEDS:
        result["random", str(seed)] = random_rows(source, 1, seed)
    return result


def weight_audit():
    records = defaultdict(dict)
    for row in read_csv(P0 / "by_task.csv"):
        if row["arm"] in ("rr-1-uniform", "rr-1-weighted"):
            records[row["task"], int(row["seed"])][row["arm"]] = row
    grouped = defaultdict(list)
    for (task, seed), data in records.items():
        uniform, fixed = data["rr-1-uniform"], data["rr-1-weighted"]
        history = int(uniform["history_windows"])
        if (history != int(fixed["history_windows"])
                or any(int(row["source_windows"]) != BUDGET or int(row["sample_exposures"]) != 32000
                       for row in data.values()) or int(fixed["history_draws"]) != 3000):
            raise ValueError(f"Unmatched archived P0 pair: {task}/{seed}")
        grouped[task].append(dict(seed=seed, history_windows=history,
                                  actual=int(uniform["history_draws"]) / 32000,
                                  **{metric: float(uniform[metric]) / float(fixed[metric]) - 1 for metric in METRICS}))
    by_task = []
    for task, group in grouped.items():
        nref = group[0]["history_windows"]
        if sorted(row["seed"] for row in group) != list(SEEDS) or any(row["history_windows"] != nref for row in group):
            raise ValueError(f"Incomplete P0 pairings: {task}")
        by_task.append(dict(task=task, history_windows=nref, bucket=int(np.searchsorted(BOUNDS, nref, side="right")),
                            expected_history=nref / (nref + BUDGET),
                            actual_history=float(np.mean([row["actual"] for row in group])),
                            **{metric: float(np.mean([row[metric] for row in group])) for metric in METRICS}))
    if len(by_task) != 32:
        raise ValueError("Expected 32 P0 tasks")
    bins = []
    rng = np.random.default_rng(0)
    for index, label in enumerate(LABELS):
        group = [row for row in by_task if row["bucket"] == index]
        if not group:
            continue
        resamples = rng.integers(0, len(group), size=(10000, len(group)))
        for metric in METRICS:
            effects = np.array([row[metric] for row in group])
            low, high = np.quantile(effects[resamples].mean(axis=1), (0.025, 0.975))
            bins.append(dict(bucket=index, history_bin=label, tasks=len(group), metric=metric,
                             expected_history=float(np.mean([row["expected_history"] for row in group])),
                             actual_history=float(np.mean([row["actual_history"] for row in group])),
                             relative_mean=float(effects.mean()), ci_low=float(low), ci_high=float(high),
                             uniform_wins=int((effects < 0).sum())))
    write_csv(OUTPUT / "weight_by_task.csv", by_task)
    write_csv(OUTPUT / "weight_bins.csv", bins)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    x = np.geomspace(min(row["history_windows"] for row in by_task), max(row["history_windows"] for row in by_task))
    axes[0].plot(x, 100 * x / (x + BUDGET), color="#246984", label="Uniform expectation")
    axes[0].scatter([row["history_windows"] for row in by_task],
                    [100 * row["actual_history"] for row in by_task], s=18, color="#bc5035", label="Observed")
    axes[0].axhline(100 * 3 / 32, color="#525b60", linestyle="--", label="Fixed 9.375%")
    axes[0].axvline(CROSSOVER, color="#a6aeb1", linestyle=":")
    axes[0].set(xscale="log", xlabel="Safe historical windows", ylabel="Historical draw share (%)")
    axes[0].legend(frameon=False, fontsize=8)
    for axis, metric in zip(axes[1:], METRICS):
        results = [row for row in bins if row["metric"] == metric]
        xp = np.arange(len(results))
        means = np.array([row["relative_mean"] for row in results]) * 100
        errors = [means - np.array([row["ci_low"] for row in results]) * 100,
                  np.array([row["ci_high"] for row in results]) * 100 - means]
        axis.errorbar(xp, means, yerr=np.maximum(errors, 0), fmt="o", color="#246984", capsize=4)
        axis.axhline(0, color="#525b60", linestyle="--")
        axis.set(xticks=xp, xticklabels=[f"{row['history_bin']}\n(n={row['tasks']})" for row in results],
                 xlabel="Safe historical windows", ylabel=f"{metric.upper()} change (%)")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("P0 union vs fixed history | Same 1% RR source pool")
    fig.savefig(OUTPUT / "weight_bins.png", dpi=170)
    plt.close(fig)


def exact_sample(source, config, groups, projected, logger):
    _, engine = open_model(config, WARMUP, device="cpu")
    params = [p for p in engine.model.parameters() if p.requires_grad]
    rng = np.random.default_rng(0)
    jobs = [(arm, unit, int(row)) for (arm, unit), pool in groups.items()
            for row in rng.choice(pool, size=4 if arm == "nms" else 48, replace=False)]
    rows, existing = [], {}
    started = time.monotonic()
    for index, (arm, unit, row) in enumerate(jobs, start=1):
        if row not in existing:
            loss = engine.training_loss(source[np.array([row])])
            gradients = torch.autograd.grad(loss, params, allow_unused=True)
            per_param = [torch.linalg.vector_norm(value, dtype=torch.float32)
                         for value in gradients if value is not None]
            exact = float(torch.linalg.vector_norm(torch.stack(per_param)))
            existing[row] = float(loss.detach()), exact
            del gradients
        loss, exact = existing[row]
        rows.append(dict(arm=arm, unit=unit, row=row, loss=loss, raw_norm=exact, projected_norm=float(projected[row])))
        if index % 16 == 0 or index == len(jobs):
            eta = (time.monotonic() - started) * (len(jobs) - index) / index
            logger.info("stage=raw-cpu-norm progress=%d/%d eta=%s", index, len(jobs), format_duration(eta))
    if any(not np.isfinite(row["raw_norm"]) or not np.isfinite(row["loss"]) for row in rows):
        raise ValueError("Invalid raw norm or native loss")
    write_csv(OUTPUT / "raw_norm_sample.csv", rows)
    threshold = float(np.quantile([row["raw_norm"] for row in rows if row["arm"] == "random"], 0.05))
    result = {}
    for arm in ("nms", "random"):
        selected = [row for row in rows if row["arm"] == arm]
        raw = np.array([row["raw_norm"] for row in selected])
        proxy = np.array([row["projected_norm"] for row in selected])
        positive = raw > 0
        result[arm] = dict(samples=len(raw), **describe(raw, threshold),
                           loss_p50=float(np.median([row["loss"] for row in selected])),
                           proxy_to_raw_ratio_p50=float(np.median(proxy[positive] / raw[positive])),
                           proxy_raw_correlation=float(np.corrcoef(proxy, raw)[0, 1]))
    result["sample_random_p05"] = threshold
    write_json(OUTPUT / "raw_norm_summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        raise ValueError("This audit requires CUDA_VISIBLE_DEVICES to be empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logger = logger_for("p0-gradient-weight-audit", args.heartbeat_seconds, BATCH)
    started = time.monotonic()
    manifest = json.loads((BASELINE / "run.json").read_text())
    config, items = manifest["config"], manifest["tasks"]
    logger.info("stage=config tasks=%d budget=%d device=cpu threads=%d output=%s",
                len(items), BUDGET, args.threads, OUTPUT)
    write_json(OUTPUT / "launch.json", dict(started_at=timestamp(), device="cpu", threads=args.threads))
    with stage(logger, "weight-strata"):
        weight_audit()
    with stage(logger, "source-projected-norms"):
        source, audit = read_source(project_path(config["source"]), config)
        if audit != json.loads((ASSETS / "data.json").read_text())["source"]:
            raise ValueError("Frozen source audit changed")
        group = pools(source, items)
        projected = projected_norms(source, config, logger)
        threshold = float(np.quantile(projected, 0.05))
        records = [dict(arm=arm, unit=unit, windows=len(rows), **describe(projected[rows], threshold))
                   for (arm, unit), rows in group.items()]
        write_csv(OUTPUT / "projected_norms_by_pool.csv", records)
        summaries = {arm: {key: float(np.mean([r[key] for r in records if r["arm"] == arm]))
                           for key in describe(projected[:1], threshold)}
                     for arm in ("nms", "random")}
        summaries["full_pool"] = describe(projected, threshold)
        summaries["full_pool_p05"] = threshold
        write_json(OUTPUT / "projected_norm_summary.json", summaries)
    with stage(logger, "unprojected-cpu-norm-sample"):
        exact_sample(source, config, group, projected, logger)
    write_json(OUTPUT / "run_summary.json", dict(finished_at=timestamp(), elapsed_seconds=time.monotonic() - started))
    complete(OUTPUT)
    logger.info("stage=summary output=%s elapsed=%s", OUTPUT, format_duration(time.monotonic() - started))


if __name__ == "__main__":
    main()
