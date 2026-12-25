"""Run the frozen 32-task absolute-cosine round-robin ablation."""

import argparse
import fcntl
import json
import multiprocessing as mp
import time

import numpy as np
import torch

from common import (
    ASSETS, BASELINE, EXPERIMENT, ROOT, SOURCE_SKETCHES, WARMUP, complete,
    output_path, project_path, read_task, validate_source, write_json,
)
from run import (
    configure_logger, evaluate, format_duration, make_probe, read_source, reference_directions,
    replace_or_check_json, run_workers, select, source_directions, stage, train,
)

METHOD = "tst-slct-abs"
LOG_GROUP = f"{EXPERIMENT}/{METHOD}"
OUTPUT = output_path(EXPERIMENT, ROOT / "outputs" / LOG_GROUP)
SEEDS = (0, 1, 2)


def logger_for(name, heartbeat):
    return configure_logger(name, LOG_GROUP, name, "ablation", script_stage_format=True,
                            heartbeat_interval_seconds=heartbeat)


def task_output(item):
    return OUTPUT / "runs" / project_path(item["path"]).name


def frozen_task(item, config):
    history, test, scales, _ = read_task(item["definition"], config)
    if (len(history), len(test)) != (item["history"], item["test"]):
        raise ValueError(f"Frozen task window count changed: {item['id']}")
    return test, scales


def test_reference(item, test, probe, config, logger):
    original = project_path(item["path"]) / "selector-01/tst-slct-selection"
    expected = np.load(original / "reference_window_ids.npy", allow_pickle=False)
    cache = task_output(item) / "test_reference.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as block:
            vectors, ids = block["directions"], block["ids"]
    else:
        vectors, ids = reference_directions(test, probe, config, logger)
    if (not np.array_equal(ids, expected) or vectors.dtype != np.float32
            or vectors.shape != (len(expected), config["projection_dimension"])
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=2e-6)):
        raise ValueError(f"Test references differ from the frozen window IDs or unit norm: {item['id']}")
    if not cache.is_file():
        pending = cache.with_suffix(".partial.npz")
        np.savez(pending, directions=vectors, ids=ids)
        pending.replace(cache)
    return vectors, ids


def prepare(tasks, config, rank_workers, logger):
    pending = [item for item in tasks if not (task_output(item) / "selection/.complete").is_file()]
    if not pending:
        return
    with stage(logger, "load-source-directions"):
        source, audit = read_source(project_path(config["source"]), config)
        validate_source(source, audit, config)
        resident = source_directions(source, SOURCE_SKETCHES, config, logger=logger)
        probe = make_probe(config, WARMUP)
    for item in pending:
        dest = task_output(item)
        dest.mkdir(parents=True, exist_ok=True)
        test, _ = frozen_task(item, config)
        with stage(logger, f"{item['id']}/test-reference"):
            refs = test_reference(item, test, probe, config, logger)
        with stage(logger, f"{item['id']}/absolute-rr"):
            chosen = select(test, source, resident, SOURCE_SKETCHES, probe, dest / "selection",
                            config, logger, "rr", rank_workers=rank_workers, reference=refs,
                            absolute_similarity=True)
            if len(chosen) != len(np.unique(chosen)) or not resident[1][chosen].all():
                raise ValueError(f"Selection contains duplicates or invalid rows: {item['id']}")
            logger.info("stage=selected task=%s rows=%d", item["id"], len(chosen))
    del resident, probe
    torch.cuda.empty_cache()


def train_worker(config, jobs, cursor, rank, heartbeat):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = logger_for(f"train-{rank}", heartbeat)
    logger.info("stage=config rank=%d output=%s steps=%d", rank, OUTPUT, config["training_steps"])
    with stage(logger, "load-training-source"):
        source, _ = read_source(project_path(config["source"]), config)
    count = len(source) * config["selection_percent"] // 100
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
        label = f"{item['id']}/seed-{seed}"
        with stage(logger, label + "/training"):
            selection = task / "selection"
            rows = np.load(selection / "selected.npy", allow_pickle=False)
            ids = np.load(selection / "source_window_ids.npy", allow_pickle=False)
            if len(rows) != count or not np.array_equal(source.ids[rows], ids):
                raise ValueError(f"Frozen candidate budget or IDs differ: {label}")
            checkpoint = train(source.subset(rows), dest / "training", config,
                               config["training_steps"], seed, logger, output_category=EXPERIMENT)
            record = json.loads((dest / "training/training.json").read_text())
            if (record["seed"], record["steps"], record["sample_exposures"],
                record["initial_revision"], record["pool_windows"]) != (
                    seed, config["training_steps"], config["training_steps"] * config["batch_size"],
                    config["model_revision"], count):
                raise ValueError(f"Training record differs from the frozen protocol: {label}")
        with stage(logger, label + "/evaluation"):
            test, scales = frozen_task(item, config)
            metrics = evaluate(test, scales, checkpoint, config, logger)
            write_json(dest / "metrics.json", dict(metrics, training=record, test_informed=True))
            complete(dest)


def main():
    from report_tst_slct_abs import baseline_scores, publish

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
            config, tasks = launch["config"], launch["tasks"]
            if (len({item["id"] for item in tasks}), config["projection_dimension"],
                    config["selection_percent"], config["model"], config["training_steps"],
                    config["learning_rate"], config["batch_size"], tuple(config["training_seeds"]),
                    config["seasonality"]) != (32, 4096, 10, "chronos-2-small", 1000, 1e-5, 32, SEEDS, 96):
                raise ValueError("Unexpected frozen experiment settings")
            config_path = BASELINE / "run.json"
            logger.info("stage=config frozen=%s output=%s tasks=%d seeds=%s workers=%d rank_workers=%d",
                        config_path, OUTPUT, len(tasks), SEEDS, args.workers, args.rank_workers)
            baseline = baseline_scores(tasks, SEEDS)
            replace_or_check_json(OUTPUT / "protocol.json", dict(
                method=METHOD, selector="rr", similarity="absolute_cosine", baseline=str(config_path),
                gradient_source=str(ASSETS), test_reference="rebuild_at_frozen_warmup_checkpoint",
                tasks=tasks, config=config))
            prepare(tasks, config, args.rank_workers, logger)
            jobs = [(item, seed) for item in tasks for seed in SEEDS
                    if not (task_output(item) / f"seed-{seed}" / ".complete").is_file()]
            if jobs:
                cursor = mp.get_context("spawn").Value("i", 0)
                with stage(logger, "train-and-evaluate"):
                    run_workers(train_worker, [
                        (config, jobs, cursor, rank, args.heartbeat_seconds)
                        for rank in range(min(args.workers, len(jobs)))
                    ])
            with stage(logger, "publish"):
                publish(OUTPUT, tasks, SEEDS, baseline, task_output)
                complete(OUTPUT)
        logger.info("stage=summary output=%s elapsed=%s", OUTPUT,
                    format_duration(time.monotonic() - started))


if __name__ == "__main__":
    main()
