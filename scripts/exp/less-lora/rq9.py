"""Run matched loss probes with RQ6 scores and recomputed raw norms."""
import argparse
from itertools import product
import multiprocessing as mp

import numpy as np

from core import OUT, OPTIONS, SEEDS, TASKS, complete, json, logger_for, run_workers
from core import source_data, stage, task_data, write_json
from gradients import make_probe
from rq7 import source_rows
from rq8_warmup import LR, RANK
from rq9_scores import METRICS, VARIANTS, score_summary, selections
from rq9_trajectory import POINTS, trajectory
from sgd_sgd import WARMUP, setup_gpu

ROOT = OUT / "followups/rq9-loss-probe"
PAIRS = (("top", "mid"), ("top", "bot"), ("top", "random"), ("mid", "bot"))


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def norms_worker(root, jobs, index):
    setup_gpu()
    source = source_data()
    logger = logger_for(f"rq9-norms-{index}")
    for point, chunks in jobs:
        probe = make_probe(WARMUP, point, RANK, LR, raw=True)
        for shard, rows in chunks:
            dest = root / "norms" / str(point) / f"{shard:06d}.npz"
            with stage(logger, f"raw-norms/{point}/{shard}"):
                if dest.exists():
                    with np.load(dest, allow_pickle=False) as data:
                        np.testing.assert_array_equal(data["ids"], source.ids[rows])
                    continue
                norms = np.empty(len(rows), dtype=np.float32)
                for start in range(0, len(rows), 8):
                    end = min(start + 8, len(rows))
                    losses, _ = probe._batched_gradient_sketch(
                        source[rows[start:end]], raw_norms=norms[start:end])
                    if not np.isfinite(losses).all():
                        raise ValueError("Nonfinite gradient loss")
                if not np.isfinite(norms).all():
                    raise ValueError("Nonfinite raw norms")
                save_arrays(dest, rows=rows, ids=source.ids[rows], norms=norms)
        del probe


def path_for(root, variant, code, seed, metric, level):
    return root / "cells" / variant / code / str(seed) / metric / level


def train_worker(root, jobs, cursor, smoke, index):
    setup_gpu()
    source = source_data()
    logger = logger_for(f"rq9-train-{index}")
    norms = {}
    for point in (100, 500):
        values = np.full(len(source), np.nan, dtype=np.float32)
        for path in (root / "norms" / str(point)).glob("*.npz"):
            with np.load(path, allow_pickle=False) as data:
                values[data["rows"]] = data["norms"]
        norms[point] = values
    while True:
        with cursor.get_lock():
            position = cursor.value
            cursor.value += 1
        if position >= len(jobs):
            break
        variant, code, seed, metric, level = jobs[position]
        dest = path_for(root, variant, code, seed, metric, level)
        history, test, _, _ = task_data(code)
        with np.load(dest / "selection.npz", allow_pickle=False) as data:
            rows = data["rows"]
            np.testing.assert_array_equal(data["ids"], source.ids[rows])
            values = data["scores"]
            raw = np.mean([norms[point][rows] for point in VARIANTS[variant]], axis=0)
            write_json(dest / "selection-summary.json", {
                label: score_summary(values[:, column], raw)
                for column, label in enumerate(METRICS if metric == "shared" else (metric,))})
            trajectory(dest, source, rows, history, test, variant, seed, logger,
                       scores=values if metric == "shared" else values[:, 0],
                       points=(0, 1, 2) if smoke else None)


def bootstrap(values):
    rng = np.random.default_rng(0)
    indices = rng.integers(0, len(values), size=(OPTIONS["bootstrap_replicates"], len(values)))
    low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return dict(mean=float(values.mean()), low=float(low), high=float(high),
                wins=int((values < 0).sum()), ties=int((values == 0).sum()),
                losses=int((values > 0).sum()))


def summarize(root, codes, seeds, smoke):
    records = []
    for variant, metric in product(VARIANTS, METRICS):
        curves = {}
        for code, seed, level in product(codes, seeds, ("top", "mid", "bot", "random")):
            dest = path_for(root, variant, code, seed, "shared" if level == "random" else metric, level)
            curves[code, seed, level] = {row["step"]: row for row in json.loads((dest / "curve.json").read_text())}
        for (left, right), step, label in product(PAIRS, (0, 1, 2) if smoke else POINTS[variant],
                                                   ("delta_ref", "delta_tst")):
            values = np.array([np.mean([curves[code, seed, left][step][label]
                                        - curves[code, seed, right][step][label] for seed in seeds])
                               for code in codes])
            records.append(dict(variant=variant, metric=metric, step=step, loss=label,
                                left=left, right=right, tasks=dict(zip(codes, values.tolist())),
                                **bootstrap(values)))
    write_json(root / "paired.json", records)
    grouped = {}
    for row in records:
        if row["step"] > 50:
            continue
        key = (row["metric"], row["step"], row["loss"], row["left"], row["right"])
        grouped.setdefault(key, {})[row["variant"]] = row
    write_json(root / "joint.json", [
        dict(metric=metric, step=step, loss=loss, left=left, right=right, **variants)
        for (metric, step, loss, left, right), variants in grouped.items()
        if set(variants) == set(VARIANTS)])


def run(root, workers, smoke, logger):
    root.mkdir(parents=True, exist_ok=True)
    source = source_data()
    codes, seeds = (("07",), (0,)) if smoke else (tuple(TASKS), SEEDS)
    histories = {code: task_data(code)[0] for code in codes}
    jobs = []
    selected_by_point = {point: np.zeros(len(source), dtype=bool) for point in (100, 500)}
    if not (root / "scoring.complete").exists():
        random_scores = {}
        for variant, metric, code, scores, strata in selections(
                OUT, source, histories, 4 if smoke else OPTIONS["budget"], logger):
            for seed in seeds:
                random = source_rows(source, code, "random", seed)
                if smoke:
                    random = random[:4]
                random_scores.setdefault((variant, code, seed), []).append(scores[random])
                for level, rows in strata.items():
                    dest = path_for(root, variant, code, seed, metric, level)
                    save_arrays(dest / "selection.npz", rows=rows, ids=source.ids[rows],
                                scores=scores[rows, None])
        for (variant, code, seed), scores in random_scores.items():
            rows = source_rows(source, code, "random", seed)
            if smoke:
                rows = rows[:4]
            dest = path_for(root, variant, code, seed, "shared", "random")
            save_arrays(dest / "selection.npz", rows=rows, ids=source.ids[rows], scores=np.stack(scores, axis=1))
        (root / "scoring.complete").touch()
    for variant, code, seed in product(VARIANTS, codes, seeds):
        for metric, level in [("shared", "random"), *product(METRICS, ("top", "mid", "bot"))]:
            dest = path_for(root, variant, code, seed, metric, level)
            with np.load(dest / "selection.npz", allow_pickle=False) as data:
                for point in VARIANTS[variant]:
                    selected_by_point[point][data["rows"]] = True
            if not (dest / ".complete").exists():
                jobs.append((variant, code, seed, metric, level))
    if jobs:
        lanes = [[] for _ in range(workers)]
        for point, mask in selected_by_point.items():
            rows = np.flatnonzero(mask)
            chunks = [(start // 4096, rows[start:start + 4096]) for start in range(0, len(rows), 4096)]
            for index, lane in enumerate(lanes):
                lane.append((point, chunks[index::workers]))
        run_workers(norms_worker, [(root, lane, index) for index, lane in enumerate(lanes)])
        ctx = mp.get_context("spawn")
        cursor = ctx.Value("i", 0)
        run_workers(train_worker, [(root, jobs, cursor, smoke, index)
                                   for index in range(min(workers, len(jobs)))])
    summarize(root, codes, seeds, smoke)
    complete(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    setup_gpu()
    logger = logger_for("rq9")
    run(ROOT / "smoke-e2e" if args.smoke else ROOT, args.workers, args.smoke, logger)


if __name__ == "__main__":
    main()
