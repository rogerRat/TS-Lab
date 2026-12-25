"""Run signed RR selection with opposite-fold test prediction."""

import argparse
import fcntl
import json
import multiprocessing as mp
import time

import numpy as np
import torch

from common import BASELINE, EXPERIMENT, ROOT, SOURCE_SKETCHES, complete, output_path, project_path
from common import validate_source, write_json
from report_tst_slct_abs import METHODS as COMPARISON_METHODS, baseline_scores, publish
from run import (
    configure_logger, evaluate_with_predictions, format_duration, open_model, predict_quantiles,
    read_source, replace_or_check_json, run_workers, select, source_directions, stage, train,
)
from run_tst_slct_abs import OUTPUT as REFERENCE_BATCH, SEEDS, frozen_task

METHOD = "tst-absplit-slct"
METHODS = (METHOD + " (rr)", *COMPARISON_METHODS[1:])
GROUP = f"{EXPERIMENT}/{METHOD}"
OUTPUT = output_path(EXPERIMENT, ROOT / "outputs" / GROUP)
FOLDS = ("a", "b")


def logger_for(name, heartbeat):
    return configure_logger(name, GROUP, name, "ablation", script_stage_format=True,
                            heartbeat_interval_seconds=heartbeat)


def task_output(item):
    return OUTPUT / "runs" / project_path(item["path"]).name


def test_folds(test, horizon):
    # Target intervals are disjoint within each trajectory. Contexts can overlap.
    order = np.lexsort((test.ids[:, 1], test.ids[:, 0]))
    series, starts = test.ids[order].T
    if np.any((series[1:] == series[:-1]) & (np.diff(starts) < horizon)):
        raise ValueError("Overlapping target labels in the frozen test windows")
    return tuple(np.arange(parity, len(test), 2) for parity in range(2))


def split_references(item, test, config):
    task_id = project_path(item["path"]).name
    cache = REFERENCE_BATCH / "runs" / task_id / "test_reference.npz"
    signed = project_path(item["path"]) / "selector-01/tst-slct-selection"
    expected = np.load(signed / "reference_window_ids.npy", allow_pickle=False)
    with np.load(cache, allow_pickle=False) as block:
        vectors, ids = block["directions"], block["ids"]
    if (not np.array_equal(ids, expected) or vectors.dtype != np.float32
            or vectors.shape != (len(expected), config["projection_dimension"])
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=2e-6)):
        raise ValueError(f"Invalid cached unit test references: {item['id']}")
    positions = {tuple(row): index for index, row in enumerate(test.ids)}
    indices = np.array([positions[tuple(row)] for row in ids])
    if not np.all(np.diff(indices) > 0):
        raise ValueError(f"Cached test reference order changed: {item['id']}")
    return tuple((vectors[indices % 2 == parity], ids[indices % 2 == parity]) for parity in range(2))


def prepare(tasks, config, rank_workers, logger):
    pending = [item for item in tasks
               if any(not (task_output(item) / f"selection-{fold}/.complete").is_file() for fold in FOLDS)]
    if not pending:
        return
    with stage(logger, "load-source-directions"):
        source, audit = read_source(project_path(config["source"]), config)
        validate_source(source, audit, config)
        resident = source_directions(source, SOURCE_SKETCHES, config, logger=logger)
    for item in pending:
        dest = task_output(item)
        dest.mkdir(parents=True, exist_ok=True)
        test, _ = frozen_task(item, config)
        folds = test_folds(test, config["horizon"])
        references = split_references(item, test, config)
        replace_or_check_json(dest / "folds.json", {
            fold: dict(windows=len(rows), nonzero_references=len(ref[0]),
                       window_ids=test.ids[rows].tolist())
            for fold, rows, ref in zip(FOLDS, folds, references)
        })
        for fold, rows, ref in zip(FOLDS, folds, references):
            with stage(logger, f"{item['id']}/{fold}/signed-rr"):
                select(test.subset(rows), source, resident, SOURCE_SKETCHES, None,
                       dest / f"selection-{fold}", config, logger, "rr", rank_workers=rank_workers,
                       reference=ref)
    del resident
    torch.cuda.empty_cache()


def fit_fold(source, task, fold, dest, seed, config, logger):
    selection = task / f"selection-{fold}"
    rows = np.load(selection / "selected.npy", allow_pickle=False)
    ids = np.load(selection / "source_window_ids.npy", allow_pickle=False)
    count = len(source) * config["selection_percent"] // 100
    if len(rows) != count or not np.array_equal(source.ids[rows], ids):
        raise ValueError(f"Frozen candidate budget or IDs differ: {task}/{fold}")
    checkpoint = train(source.subset(rows), dest / f"train-{fold}", config,
                       config["training_steps"], seed, logger, output_category=EXPERIMENT)
    record = json.loads((checkpoint.parent / "training.json").read_text())
    if (record["seed"], record["steps"], record["sample_exposures"],
            record["initial_revision"], record["pool_windows"]) != (
            seed, config["training_steps"], config["training_steps"] * config["batch_size"],
            config["model_revision"], count):
        raise ValueError(f"Training record differs from the frozen protocol: {task}/{fold}")
    return checkpoint, record


def cross_predict(test, folds, checkpoints, config, logger):
    levels = (np.arange(1, 10, dtype=np.float64) / 10).tolist()
    horizon, context, batch = (config[key] for key in ("horizon", "context", "evaluation_batch"))
    predictions = np.empty((len(test), len(levels), horizon), dtype=np.float32)
    for fold, checkpoint, eval_rows in zip(FOLDS, checkpoints, reversed(folds)):
        with stage(logger, f"predict-from-{fold}"):
            adapter, engine = open_model(config, checkpoint)
            for start in range(0, len(eval_rows), batch):
                rows = eval_rows[start:start + batch]
                predictions[rows] = predict_quantiles(adapter, test[rows][:, :context], horizon, levels)
            del adapter, engine
    return predictions


def train_worker(config, jobs, cursor, rank, heartbeat):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = logger_for(f"train-{rank}", heartbeat)
    logger.info("stage=config rank=%d output=%s steps_per_fold=%d", rank, OUTPUT,
                config["training_steps"])
    with stage(logger, "load-training-source"):
        source, _ = read_source(project_path(config["source"]), config)
    while True:
        with cursor.get_lock():
            position = cursor.value
            if position == len(jobs):
                return
            cursor.value += 1
        item, seed = jobs[position]
        task = task_output(item)
        dest = task / f"seed-{seed}"
        dest.mkdir(exist_ok=True)
        checkpoints, records = [], {}
        label = f"{item['id']}/seed-{seed}"
        for fold in FOLDS:
            with stage(logger, f"{label}/train-{fold}"):
                checkpoint, records[fold] = fit_fold(source, task, fold, dest, seed, config, logger)
                checkpoints.append(checkpoint)
        with stage(logger, f"{label}/cross-evaluation"):
            test, scales = frozen_task(item, config)
            folds = test_folds(test, config["horizon"])
            predictions = cross_predict(test, folds, checkpoints, config, logger)
            metrics = evaluate_with_predictions(
                test, scales, config, logger, lambda rows, _contexts, _levels: predictions[rows])
            write_json(dest / "metrics.json", dict(
                metrics, training=dict(seed=seed, folds=records), test_informed=True,
                evaluation_windows={"a_from_b": len(folds[0]), "b_from_a": len(folds[1])}))
            complete(dest)


def diagnostic_gaps(output, baseline, tasks, seeds):
    from statistics import mean

    records = {}
    for item in tasks:
        task = item["id"]
        results = [json.loads((task_output(item) / f"seed-{seed}/metrics.json").read_text())
                   for seed in seeds]
        records[task] = tuple(mean(cell[metric] for cell in results) for metric in ("mase", "wql"))
    diagnostic = {}
    for index, metric in enumerate(("mase", "wql")):
        retained, lost = [], []
        for task, split in records.items():
            hist = baseline[task]["hist-slct (rr)"][index]
            signed = baseline[task]["tst-slct (rr)"][index]
            if hist > 0:
                retained.append((hist - split[index]) / hist)
                lost.append((split[index] - signed) / hist)
        keep, drop = mean(retained), mean(lost)
        total = keep + drop
        diagnostic[metric] = dict(
            tasks=len(retained), full_gain_relative_to_hist=total, cross_fold_gain_relative_to_hist=keep,
            full_minus_cross_fold_relative_to_hist=drop, retained_share=keep / total if total > 0 else None,
            lost_share=drop / total if total > 0 else None)
    write_json(output / "diagnostic_gaps.json", diagnostic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--rank-workers", type=int, default=8)
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    args = parser.parse_args()
    if min(args.workers, args.rank_workers, args.heartbeat_seconds) <= 0:
        parser.error("Worker counts and heartbeat interval must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logger = logger_for(METHOD, args.heartbeat_seconds)
        started = time.monotonic()
        with stage(logger, "ablation"):
            launch = json.loads((BASELINE / "run.json").read_text())
            config, registry = launch["config"], launch["tasks"]
            keys = ("projection_dimension", "selection_percent", "model", "training_steps",
                    "learning_rate", "batch_size", "seasonality", "horizon", "reference_stride")
            expected = (4096, 10, "chronos-2-small", 1000, 1e-5, 32, 96, 64, 64)
            if (len({item["id"] for item in registry}) != 32 or tuple(config[key] for key in keys) != expected
                    or tuple(config["training_seeds"]) != SEEDS):
                raise ValueError("Unexpected frozen experiment settings")
            tasks = [item for item in registry if item["test"] > 1]
            skipped = [dict(task=item["id"], test_windows=item["test"], reason="fewer than two test windows")
                       for item in registry if item["test"] <= 1]
            logger.info("stage=config frozen=%s output=%s eligible_tasks=%d skipped=%d seeds=%s "
                        "workers=%d rank_workers=%d", BASELINE / "run.json", OUTPUT, len(tasks), len(skipped),
                        SEEDS, args.workers, args.rank_workers)
            baseline = baseline_scores(tasks, SEEDS)
            replace_or_check_json(OUTPUT / "protocol.json", dict(
                method=METHOD, selector="rr", split="a=even zero-based raw test row, b=odd",
                reference_cache=str(REFERENCE_BATCH), tasks=tasks, skipped=skipped, config=config))
            write_json(OUTPUT / "skipped_tasks.json", skipped)
            prepare(tasks, config, args.rank_workers, logger)
            jobs = [(item, seed) for item in sorted(tasks, key=lambda row: -row["test"]) for seed in SEEDS
                    if not (task_output(item) / f"seed-{seed}" / ".complete").is_file()]
            if jobs:
                cursor = mp.get_context("spawn").Value("i", 0)
                with stage(logger, "train-and-evaluate"):
                    run_workers(train_worker, [
                        (config, jobs, cursor, rank, args.heartbeat_seconds)
                        for rank in range(min(args.workers, len(jobs)))
                    ])
            with stage(logger, "publish"):
                publish(OUTPUT, tasks, SEEDS, baseline, task_output, methods=METHODS,
                        title="Test A/B split round-robin ablation")
                diagnostic_gaps(OUTPUT, baseline, tasks, SEEDS)
                complete(OUTPUT)
        logger.info("stage=summary output=%s elapsed=%s", OUTPUT, format_duration(time.monotonic() - started))


if __name__ == "__main__":
    main()
