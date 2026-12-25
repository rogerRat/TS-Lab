"""Train and evaluate the temporal NMS-RR arm against frozen P0 controls."""

import argparse
import json
import math
import os
import shutil
import time

import numpy as np
import torch

from common import BASELINE, EXPERIMENT, ROOT, complete, project_path, task_data, write_json
from data import CombinedPool
from run import evaluate, format_duration, read_source, replace_or_check_json, stage
from run_p0_rr_cosine_overlap import BUDGET, overlap, timestamp
from run_p0_union_controls import ARMS, SEEDS, TOP as P0, existing_cells
from run_route_a import METRICS, Arm, cell_path, execute, fit, logger_for, task_dir, write_csv
from select_p0_temporal_nms_rr import BATCH, OUTPUT, SELECTIONS
from temporal_nms_rr_records import publish

ARM = Arm("nms-rr-1-uniform", 1, "union")
CONTROLS = ("rr-1-uniform", "random-1-uniform")


def source_rows(source, config, item, selections=SELECTIONS):
    directory = selections / task_dir(item).name
    if not (directory / ".complete").is_file():
        raise ValueError(f"Incomplete selected windows: {item['id']}")
    rows = np.load(directory / "selected.npy", allow_pickle=False)
    ids = np.load(directory / "source_window_ids.npy", allow_pickle=False)
    if (rows.shape != (BUDGET,) or rows.dtype.kind not in "iu" or rows.min() < 0
            or rows.max() >= len(source) or np.unique(rows).size != BUDGET
            or not np.array_equal(ids, source.ids[rows])
            or overlap(ids, config["source_stride"], source.width)[0]["overlapping_windows"]):
        raise ValueError(f"Invalid or overlapping selected windows: {item['id']}")
    return rows


def worker(config, root, jobs, cursor, rank, heartbeat, batch):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = logger_for(f"train-{rank:02d}-{os.getpid()}", heartbeat, batch)
    with stage(logger, "load-training-source"):
        source, _ = read_source(project_path(config["source"]), config)
    while True:
        with cursor.get_lock():
            index = cursor.value
            if index == len(jobs):
                return
            cursor.value += 1
        item, arm, seed = jobs[index]
        dest = cell_path(root, arm, seed, item)
        with stage(logger, f"{arm.name}/seed-{seed}/{item['id']}"):
            rows = source_rows(source, config, item, root / "selections")
            history, test, scales, _ = task_data(item, config)
            dest.mkdir(parents=True, exist_ok=True)
            pool = CombinedPool(history, source.subset(rows))
            checkpoint, training = fit(pool, dest / "train", config, seed, logger)
            metrics = evaluate(test, scales, checkpoint, config, logger)
            write_json(dest / "metrics.json", dict(
                metrics, training=training, seed=seed, test_informed=False, arm=arm.name))
            complete(dest)


def read_completed(path):
    if not (path / ".complete").is_file():
        raise ValueError(f"Incomplete training and evaluation: {path}")
    return json.loads((path / "metrics.json").read_text())


def report(items, seeds):
    rows, paired, summaries = [], [], []
    for seed in seeds:
        for item in items:
            nms = read_completed(cell_path(OUTPUT, ARM, seed, item))
            rr = existing_cells(item, seed)["rr-1-uniform"]
            random = read_completed(cell_path(P0, ARMS[0], seed, item))
            for arm, result in zip((ARM.name, *CONTROLS), (nms, rr, random)):
                record, reference = result["training"], rr["training"]
                fields = ("seed", "steps", "initial_revision", "pool_composition",
                          "component_draws", "sample_exposures", "optimizer")
                if (any(record[key] != reference[key] for key in fields)
                        or any(not math.isfinite(result[key]) or result[key] <= 0 for key in METRICS)):
                    raise ValueError(f"Invalid paired protocol or metrics: {item['id']}/{seed}/{arm}")
                rows.append(dict(task=item["id"], seed=seed, arm=arm,
                                 history_draws=record["component_draws"]["history"],
                                 source_windows=record["pool_composition"]["selected_source_windows"],
                                 **{key: result[key] for key in METRICS}))
            for arm, result in zip(CONTROLS, (rr, random)):
                paired.append(dict(task=item["id"], seed=seed, control=arm,
                                   **{key: nms[key] / result[key] - 1 for key in METRICS}))
    bootstrap = np.random.default_rng(0).integers(0, len(items), (10000, len(items)))
    for arm in CONTROLS:
        per_task = {item["id"]: [] for item in items}
        for row in paired:
            if row["control"] == arm:
                per_task[row["task"]].append(row)
        for key in METRICS:
            differences = np.array([np.mean([row[key] for row in group]) for group in per_task.values()])
            low, high = np.quantile(differences[bootstrap].mean(axis=1), (0.025, 0.975))
            summaries.append(dict(control=arm, metric=key, tasks=len(items), seeds=len(seeds),
                                  relative_mean=float(differences.mean()), ci_low=float(low), ci_high=float(high),
                                  task_wins=int((differences < 0).sum())))
    write_csv(OUTPUT / "by_task.csv", rows)
    write_csv(OUTPUT / "paired.csv", paired)
    write_csv(OUTPUT / "summary.csv", summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if (OUTPUT / ".complete").is_file():
        return
    logger = logger_for("p0-temporal-nms-rr-train", args.heartbeat_seconds, BATCH)
    started = time.monotonic()
    manifest = json.loads((BASELINE / "run.json").read_text())
    config, items = manifest["config"], manifest["tasks"]
    logger.info("stage=config output=%s tasks=%d seeds=%s workers=%d protocol=%s", OUTPUT, len(items),
                SEEDS, args.workers, config)
    finished = 0
    summaries = []
    launch_path = OUTPUT / "launch.json"
    if not launch_path.exists():
        write_json(launch_path, dict(started_at=timestamp(), workers=args.workers))
    launch = json.loads(launch_path.read_text())
    try:
        with stage(logger, "validate-run-inputs"):
            if not (P0 / ".complete").is_file() or not (SELECTIONS / ".complete").is_file():
                raise ValueError("The P0 controls and all NMS selections must be complete")
            if shutil.disk_usage(OUTPUT).free < 10 * 2**30:
                raise OSError("Less than 10 GiB free for the NMS training queue")
            source, _ = read_source(project_path(config["source"]), config)
            for item in items:
                source_rows(source, config, item)
            replace_or_check_json(OUTPUT / "protocol.json", dict(
                config=config, tasks=items, seeds=SEEDS, budget=BUDGET,
                minimum_start_gap=source.width, controls=CONTROLS, bootstrap_seed=0, bootstrap_draws=10000))
        publish("running", launch, 0, [])
        ordered = sorted(items, key=lambda item: -item["test"])
        average_seconds = 0
        for index, seed in enumerate(SEEDS, start=1):
            jobs = [(item, ARM, seed) for item in ordered]
            seed_started = time.monotonic()
            execute(OUTPUT, jobs, config, args, logger, batch=BATCH, worker_fn=worker)
            summaries = report(items, SEEDS[:index])
            finished = index
            publish("running", launch, finished, summaries)
            average_seconds += (time.monotonic() - seed_started) / len(SEEDS)
            eta = average_seconds * len(SEEDS) * (len(SEEDS) - index) / index
            logger.info("stage=paired-report seeds=%d/%d eta=%s", index, len(SEEDS), format_duration(eta))
        write_json(OUTPUT / "run_summary.json", dict(
            finished_at=timestamp(), elapsed_seconds=time.monotonic() - started,
            tasks=len(items), seeds=len(SEEDS), evaluations=len(items) * len(SEEDS)))
        publish("complete", launch, finished, summaries)
        complete(OUTPUT)
    except (Exception, KeyboardInterrupt) as error:
        write_json(OUTPUT / f"failure-{time.time_ns()}.json", dict(error=repr(error), at=timestamp()))
        publish("failed", launch, finished, summaries)
        raise
    logger.info("stage=summary output=%s elapsed=%s", OUTPUT, format_duration(time.monotonic() - started))


if __name__ == "__main__":
    main()
