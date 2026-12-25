"""Prepare, train, and report the eight-task extfut pilot."""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import signal
import time

import numpy as np
import torch

from common import (ASSETS, BATCH, EXPERIMENT, OUTPUT, SEED, SOURCE_SKETCHES, WARMUP,
                    baseline_metrics, cell_path, complete, project_path, settings, task_data,
                    validate_source, write_json)
from data import CombinedPool
from eval_lead_method_search_summary import publish
from report_three_seeds import EXPANSION, SEEDS, publish_expansion
from extfut import SELECTORS, VARIANTS, build_experts, select
from run import (configure_logger, evaluate, format_duration, make_probe, read_source,
                 replace_or_check_json, run_workers, sketch_rows, source_directions, stage)
from configs.logger import format_bytes
from run import train as train_pool
from scoring import unit_rows


def save_array(path, values):
    pending = path.with_suffix(".partial")
    with pending.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    pending.replace(path)


def history_cache(history, destination, probe, config, item, logger):
    cache = destination / "history"
    cache.mkdir(parents=True, exist_ok=True)
    if not (cache / ".complete").is_file():
        started = time.monotonic()
        vectors = np.empty((len(history), config["projection_dimension"]), dtype=np.float32)
        valid = np.empty(len(history), dtype=bool)
        for start in range(0, len(history), 128):
            end = min(start + 128, len(history))
            vectors[start:end], valid[start:end] = unit_rows(
                sketch_rows(history, probe, np.arange(start, end), config))
            if end % 1024 == 0 or end == len(history):
                eta = (time.monotonic() - started) * (len(history) - end) / end
                logger.info("stage=history-gradients task=%s rows=%d/%d eta=%s",
                            item["id"], end, len(history), format_duration(eta))
        old_ids = project_path(item["path"]) / "selector-01/hist-slct-selection/reference_window_ids.npy"
        if not np.array_equal(history.ids[valid], np.load(old_ids, allow_pickle=False)):
            raise ValueError("Historical gradient row identities differ from Experiment 01")
        save_array(cache / "ids.npy", history.ids)
        save_array(cache / "directions.npy", vectors)
        save_array(cache / "valid.npy", valid)
        write_json(cache / "history.json", dict(seconds=time.monotonic() - started,
                                                windows=len(history), valid=int(valid.sum())))
        complete(cache)
    if not np.array_equal(np.load(cache / "ids.npy", allow_pickle=False), history.ids):
        raise ValueError("Cached history window IDs changed")
    return (np.load(cache / "directions.npy", allow_pickle=False),
            np.load(cache / "valid.npy", allow_pickle=False))


def selection_path(root, item, variant, selector):
    return cell_path(root, item, variant, selector).parents[1] / "selection" / selector


def prepare(root, tasks, variants, selectors, source, config, options, logger):
    needed = {item["id"] for item in tasks if any(
        not (selection_path(root, item, variant, selector) / ".complete").is_file()
        for variant in variants for selector in selectors)}
    if not needed:
        return
    with stage(logger, "source-directions"):
        started = time.monotonic()
        vectors, eligible = source_directions(source, SOURCE_SKETCHES, config, logger=logger)
        write_json(root / "source.json", dict(seconds=time.monotonic() - started,
                                              rows=len(source), eligible=int(eligible.sum()),
                                              device=str(vectors.device)))
    probe = make_probe(config, WARMUP)
    budget = len(source) * config["selection_percent"] // 100
    for item in tasks:
        if item["id"] not in needed:
            continue
        task_dir = root / "runs" / item["path"].split("/")[-1]
        with stage(logger, item["id"] + "/history"):
            history, _, _, details = task_data(item, config, history_only=True)
            directions, valid = history_cache(history, task_dir, probe, config, item, logger)
        for variant in variants:
            remaining = [selector for selector in selectors
                         if not (selection_path(root, item, variant, selector) / ".complete").is_file()]
            if not remaining:
                continue
            started = time.monotonic()
            experts, records = build_experts(variant, history.ids, directions, valid, details, history.width,
                                             config["horizon"], config["reference_stride"], options)
            variant_dir = task_dir / variant
            variant_dir.mkdir(parents=True, exist_ok=True)
            write_json(variant_dir / "experts.json", dict(
                trajectories=records, construction_seconds=time.monotonic() - started))
            for selector in remaining:
                dest = selection_path(root, item, variant, selector)
                dest.mkdir(parents=True, exist_ok=True)
                with stage(logger, f'{item["id"]}/{variant}/{selector}/selection'):
                    started = time.monotonic()
                    if experts is None:
                        write_json(dest / "selection.json", dict(status="unavailable",
                                                               reason="No eligible reference experts"))
                    else:
                        chosen = select(vectors, eligible, experts, budget, selector, logger)
                        if len(np.unique(chosen)) != budget or not eligible[chosen].all():
                            raise RuntimeError("Selection violates the frozen budget or source mask")
                        save_array(dest / "selected.npy", chosen)
                        save_array(dest / "source_window_ids.npy", source.ids[chosen])
                        write_json(dest / "selection.json", dict(
                            status="complete", selected=len(chosen), expert_count=len(experts.weights),
                            device=str(vectors.device), seconds=time.monotonic() - started))
                    complete(dest)


def pending_jobs(jobs, cursor):
    while True:
        with cursor.get_lock():
            position = cursor.value
            if position == len(jobs):
                return
            cursor.value += 1
        yield jobs[position]


def training_worker(root, config, jobs, cursor, rank, steps, pilot, heartbeat_seconds, expanded):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = configure_logger(f"extfut-worker-{rank}", f"{EXPERIMENT}/{BATCH}", f"train-{rank}", "train",
                              script_stage_format=True, heartbeat_interval_seconds=heartbeat_seconds)
    logger.info("stage=config root=%s rank=%d jobs=%d steps=%d", root, rank, len(jobs), steps)
    with stage(logger, "load-training-source"):
        source, _ = read_source(project_path(config["source"]), config)
    for item, variant, selector, seed in pending_jobs(jobs, cursor):
        dest = cell_path(root, item, variant, selector, seed)
        dest.mkdir(parents=True, exist_ok=True)
        label = f'{item["id"]}/{variant}/{selector}/seed-{seed}'
        with stage(logger, label + "/training"):
            history, _, _, _ = task_data(item, config, history_only=True)
            selection = selection_path(root, item, variant, selector)
            indices = np.load(selection / "selected.npy", allow_pickle=False)
            if not np.array_equal(source.ids[indices], np.load(selection / "source_window_ids.npy")):
                raise ValueError("Persisted select rows differ from frozen source identities")
            pool = CombinedPool(history, source.subset(indices))
            checkpoint = train_pool(pool, dest / "training", config, steps, seed, logger,
                                    output_category=EXPERIMENT)
            record = json.loads((dest / "training/training.json").read_text())
            if (record["steps"], record["sample_exposures"], record["initial_revision"], record["seed"]) != (
                    steps, steps * config["batch_size"], config["model_revision"], seed):
                raise ValueError("Training differs from the frozen experiment")
        with stage(logger, label + "/evaluation"):
            _, test, scales, _ = task_data(item, config)
            metrics = evaluate(test, scales, checkpoint, config, logger)
            write_json(dest / "metrics.json", dict(metrics, training=record, test_informed=False))
            complete(dest)
        if pilot is not None:
            (publish_expansion if expanded else publish)(pilot, "running")


def train(root, tasks, variants, selectors, config, workers, steps, pilot, heartbeat_seconds,
          *, expanded=False):
    jobs = []
    for item in tasks:
        for variant in variants:
            for selector in selectors:
                selection = selection_path(root, item, variant, selector)
                outcome = json.loads((selection / "selection.json").read_text())
                for seed in SEEDS if expanded else (SEED,):
                    dest = cell_path(root, item, variant, selector, seed)
                    if outcome["status"] == "complete" and not (dest / ".complete").is_file():
                        jobs.append((item, variant, selector, seed))
    lanes = min(workers, len(jobs))
    if lanes:
        cursor = mp.get_context("spawn").Value("i", 0)
        run_workers(training_worker, [(root, config, jobs, cursor, rank, steps, pilot, heartbeat_seconds, expanded)
                                      for rank in range(lanes)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--smoke", action="store_true")
    actions.add_argument("--pilot", action="store_true")
    actions.add_argument("--expand-seeds", action="store_true")
    actions.add_argument("--summary", action="store_true")
    actions.add_argument("--init-records", action="store_true")
    parser.add_argument("--task", help="Exact task ID in the frozen pilot")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--selector", choices=SELECTORS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--heartbeat-seconds", type=int, default=30)
    args = parser.parse_args()
    if min(args.workers, args.heartbeat_seconds) < 1:
        parser.error("Workers and heartbeat interval must be positive")
    if not (args.pilot or args.smoke) and any((args.task, args.variant, args.selector)):
        parser.error("Task, variant and selector filters require --pilot or --smoke")
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    logger = configure_logger("extfut-pipeline", f"{EXPERIMENT}/{BATCH}", "pipeline", "pipeline",
                              script_stage_format=True, heartbeat_interval_seconds=args.heartbeat_seconds)
    config, pilot, options = settings()
    tasks = [item for item in pilot if item["id"] == args.task] if args.task else pilot
    if not tasks:
        parser.error("Unknown pilot task")
    if args.smoke:
        tasks = tasks[:1]
    variants = (args.variant,) if args.variant else (("recency",) if args.smoke else VARIANTS)
    selectors = (args.selector,) if args.selector else SELECTORS
    root = OUTPUT / "smoke" if args.smoke else OUTPUT
    steps = 2 if args.smoke else config["training_steps"]
    logger.info("stage=config model=%s revision=%s tasks=%s variants=%s selectors=%s workers=%d steps=%d "
                "seed=%d warmup=%d dimensions=%d options=%s",
                config["model"], config["model_revision"], [item["id"] for item in tasks], variants,
                selectors, args.workers, steps, SEED, config["warmup_steps"], config["projection_dimension"], options)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Do not let concurrent commands revise the same resume contract or outputs.
    with (OUTPUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.init_records:
                publish(pilot, "ready")
                return
            if args.summary:
                phase = "complete" if (OUTPUT / ".complete").is_file() else "partial"
                publish(pilot, phase)
                if (EXPANSION / "protocol.json").is_file():
                    publish_expansion(pilot, "partial")
                return
            with stage(logger, "preflight"):
                preflight_started = time.monotonic()
                baseline = baseline_metrics()
                if any((item["id"], selector) not in baseline for item in pilot for selector in SELECTORS):
                    raise ValueError("Missing matching seed-0 historical controls")
                source, audit = read_source(project_path(config["source"]), config)
                validate_source(source, audit, config)
                for item in tasks:
                    task_data(item, config, history_only=True)
            if args.preflight:
                return
            root.mkdir(exist_ok=True)
            write_json(root / "preflight.json", dict(seconds=time.monotonic() - preflight_started,
                                                    tasks=[item["id"] for item in tasks]))
            replace_or_check_json(root / "protocol.json", dict(
                model=config, options=options, tasks=pilot, smoke=args.smoke, seed=SEED))
            if args.expand_seeds:
                if tuple(config["training_seeds"]) != SEEDS or not (OUTPUT / ".complete").is_file():
                    raise ValueError("Three-seed expansion requires the completed frozen seed-0 pilot")
                for item in pilot:
                    for variant in VARIANTS:
                        for selector in SELECTORS:
                            if not (selection_path(root, item, variant, selector) / ".complete").is_file():
                                raise ValueError("Missing frozen seed-0 selection")
                EXPANSION.mkdir(exist_ok=True)
                replace_or_check_json(EXPANSION / "protocol.json", dict(seeds=list(SEEDS), tasks=pilot))
                publish_expansion(pilot, "running")
                del source
                with stage(logger, "three-seed-training-queue"):
                    train(root, tasks, variants, selectors, config, args.workers, steps, pilot,
                          args.heartbeat_seconds, expanded=True)
                if not publish_expansion(pilot, "partial"):
                    raise RuntimeError("Three-seed result matrix is incomplete")
                complete(EXPANSION)
                return
            if args.pilot:
                publish(pilot, "running")
            prepare(root, tasks, variants, selectors, source, config, options, logger)
            del source
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info()
                logger.info("stage=release-preparation-memory free_gpu=%s", format_bytes(free))
            with stage(logger, "training-queue"):
                train(root, tasks, variants, selectors, config, 1 if args.smoke else args.workers,
                      steps, pilot if args.pilot else None, args.heartbeat_seconds)
            if args.smoke:
                complete(root)
            elif publish(pilot, "partial"):
                publish(pilot, "complete")
                complete(root)
        except BaseException:
            logger.exception("stage=failed output=%s", root)
            if args.pilot:
                publish(pilot, "failed")
            if args.expand_seeds and (EXPANSION / "protocol.json").is_file():
                publish_expansion(pilot, "failed")
            raise
        finally:
            logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), root)


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    signal.signal(signal.SIGTERM, interrupt)
    main()
