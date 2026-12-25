"""Run paired P0 controls on the frozen Experiment 01 training protocol."""

import argparse
from dataclasses import asdict
import json
import os
import shutil
from statistics import mean
import time

import numpy as np
import torch

from common import BASELINE, EXPERIMENT, ROOT, complete, output_path, project_path, write_json
from run import format_duration, read_source, replace_or_check_json, stage
from run_route_a import (
    TOP as ROUTE_A, METRICS, Arm, baseline_selection, cached_selection, cell_path,
    execute, logger_for, selection_count, task_dir, write_csv,
)

BATCH = "p0-union-controls"
TOP = output_path(EXPERIMENT, ROOT / "outputs" / EXPERIMENT / BATCH)
ARMS = (
    Arm("random-1-uniform", 1, "random"),
    Arm("rr-0p5-uniform", 0.5, "union"),
    Arm("rr-0p2-uniform", 0.2, "union"),
    Arm("rr-0p1-uniform", 0.1, "union"),
    Arm("rr-10-weighted", 10, "mix", 10),
)
SEEDS = (0, 1, 2)
PROFILES = (8, 12, 16)
COMPARISONS = (
    ("rr-1-vs-random-1", "rr-1-uniform", "random-1-uniform"),
    ("rr-0p5-vs-rr-1", "rr-0p5-uniform", "rr-1-uniform"),
    ("rr-0p2-vs-rr-0p5", "rr-0p2-uniform", "rr-0p5-uniform"),
    ("rr-0p1-vs-rr-0p2", "rr-0p1-uniform", "rr-0p2-uniform"),
    ("weight-at-rr-10", "rr-10-weighted", "rr-10-uniform"),
    ("weight-at-rr-1", "rr-1-weighted", "rr-1-uniform"),
    ("size-at-fixed-weight", "rr-1-weighted", "rr-10-weighted"),
    ("size-at-uniform-sampling", "rr-1-uniform", "rr-10-uniform"),
)


def existing_cells(item, seed):
    paths = {
        "rr-1-uniform": cell_path(ROUTE_A, Arm("route-a-alpha01-union", 1, "union"), seed, item),
        "rr-1-weighted": cell_path(ROUTE_A, Arm("route-a-mix10-hist", 1, "mix", 10), seed, item),
    }
    results = {}
    for name, path in paths.items():
        if not (path / ".complete").is_file():
            raise ValueError(f"Missing completed Route A control: {path}")
        results[name] = json.loads((path / "metrics.json").read_text())
    base = task_dir(item) / "selector-01"
    metrics = json.loads((base / f"reft+hist-slct-seed-{seed}-metrics.json").read_text())
    training = json.loads((base / f"reft+hist-slct-seed-{seed}/training.json").read_text())
    results["rr-10-uniform"] = dict(metrics, training=training)
    for name, result in results.items():
        record = result["training"]
        expected = 14305 if name.startswith("rr-1-") else 143053
        if (record["seed"], record["steps"], record["sample_exposures"],
                record["pool_composition"]["selected_source_windows"]) != (seed, 1000, 32000, expected):
            raise ValueError(f"Control protocol differs: {item['id']}/{seed}/{name}")
        if name == "rr-1-weighted" and record["component_draws"]["history"] != 3000:
            raise ValueError("The fixed history control must draw 3000 history windows")
        if any(not np.isfinite(result[key]) or result[key] <= 0 for key in METRICS):
            raise ValueError(f"Invalid baseline metric: {item['id']}/{seed}/{name}")
    return results


def validate(config, items):
    if (len({item["id"] for item in items}), config["selection_percent"],
            config["batch_size"], config["training_steps"], config["training_seeds"]) != (
            32, 10, 32, 1000, list(SEEDS)):
        raise ValueError("Unexpected frozen task or training protocol")
    source, audit = read_source(project_path(config["source"]), config)
    if len(source) != 1430533 or audit != json.loads((BASELINE / "assets/data.json").read_text())["source"]:
        raise ValueError("Frozen candidate audit differs")
    budgets = [selection_count(source, arm.alpha) for arm in ARMS]
    if budgets != [14305, 7152, 2861, 1430, 143053]:
        raise ValueError(f"Unexpected sample budgets: {budgets}")
    phase = json.loads((ROUTE_A / "chosen-alpha.json").read_text())
    if phase["alpha"] != 1:
        raise ValueError("Route A fixed-history control must use a 1% RR pool")
    for item in items:
        rows = cached_selection(baseline_selection(item), source, 10)
        if len(rows) != budgets[-1]:
            raise ValueError("The frozen RR budget differs")
        for seed in SEEDS:
            existing_cells(item, seed)
    return dict(zip((arm.name for arm in ARMS), budgets))


def pilot_jobs(items):
    by_size = sorted(items, key=lambda item: (item["test"], item["id"]))
    tasks = [by_size[index] for index in (0, 7, 15, 23, 31)]
    jobs = [(item, arm, 0) for item in reversed(tasks) for arm in ARMS]
    return jobs[:-1]


def pilot(items, config, args, logger):
    jobs = pilot_jobs(items)
    config = dict(config, training_steps=32)
    records = []
    for workers in args.profiles:
        root = TOP / "preflight" / f"workers-{workers}"
        root.mkdir(parents=True, exist_ok=True)
        protocol = dict(config=config, workers=workers, jobs=[
            dict(task=item["id"], seed=seed, **asdict(arm)) for item, arm, seed in jobs])
        replace_or_check_json(root / "protocol.json", protocol)
        if not (root / ".complete").is_file():
            if any((cell_path(root, arm, seed, item) / ".complete").is_file()
                   for item, arm, seed in jobs):
                raise ValueError(f"Partially completed timing profile: {root}")
            args.workers = workers
            started = time.monotonic()
            execute(root, jobs, config, args, logger, retry=False, batch=BATCH)
            elapsed = time.monotonic() - started
            cells = [json.loads((cell_path(root, arm, seed, item) / "metrics.json").read_text())
                     for item, arm, seed in jobs]
            if any(not np.isfinite(cell[k]) for cell in cells for k in METRICS):
                raise ValueError("Nonfinite rehearsal metrics")
            write_json(root / "summary.json", dict(
                workers=workers, cells=len(cells), seconds=elapsed, steps=32,
                largest_test_windows=max(item["test"] for item, _, _ in jobs)))
            complete(root)
        records.append(json.loads((root / "summary.json").read_text()))
    write_csv(TOP / "preflight" / "profiles.csv", records)
    logger.info("stage=timing profiles=%s", records)


def report(items, seeds, root=TOP):
    rows, paired, summaries = [], [], []
    for seed in seeds:
        for item in items:
            all_results = existing_cells(item, seed)
            all_results.update({
                arm.name: json.loads((cell_path(root, arm, seed, item) / "metrics.json").read_text())
                for arm in ARMS
            })
            history_draws = {}
            for name, result in all_results.items():
                train = result["training"]
                history_draws[name] = train["component_draws"]["history"]
                rows.append(dict(task=item["id"], seed=seed, arm=name,
                                 source_windows=train["pool_composition"]["selected_source_windows"],
                                 history_windows=train["pool_composition"]["history_windows"],
                                 history_draws=history_draws[name],
                                 sample_exposures=train["sample_exposures"],
                                 **{key: result[key] for key in METRICS}))
            if history_draws["random-1-uniform"] != history_draws["rr-1-uniform"]:
                raise ValueError(f"Same-size controls drew different history exposure: {item['id']}/{seed}")
            for name, arm, control in COMPARISONS:
                result, reference = all_results[arm], all_results[control]
                paired.append(dict(task=item["id"], seed=seed, comparison=name,
                                   left=arm, right=control, history_draw_delta=history_draws[arm] -
                                   history_draws[control],
                                   **{key: result[key] / reference[key] - 1 for key in METRICS}))
    bootstrap = np.random.default_rng(0).integers(0, len(items), (10000, len(items)))
    for name, _, _ in COMPARISONS:
        groups = {item["id"]: [] for item in items}
        for row in paired:
            if row["comparison"] == name:
                groups[row["task"]].append(row)
        for key in METRICS:
            differences = np.array([mean(row[key] for row in records) for records in groups.values()])
            low, high = np.quantile(differences[bootstrap].mean(axis=1), (0.025, 0.975))
            summaries.append(dict(comparison=name, metric=key, tasks=len(items), seeds=len(seeds),
                                  relative_mean=float(differences.mean()), ci_low=float(low),
                                  ci_high=float(high), task_wins=int((differences < 0).sum())))
    write_csv(root / "by_task.csv", rows)
    write_csv(root / "paired.csv", paired)
    write_csv(root / "summary.csv", summaries)
    return summaries


def production(items, config, args, logger):
    proof = TOP / "preflight" / f"workers-{args.workers}" / ".complete"
    if not proof.is_file():
        raise ValueError("Requested worker count has no completed real rehearsal")
    if shutil.disk_usage(TOP).free < 32 * 2**30:
        raise OSError("Less than 32 GiB free for the production queue")
    started = time.time()
    write_json(TOP / "launch.json", dict(pid=os.getpid(), started_unix=started, workers=args.workers))
    ordered = sorted(items, key=lambda item: -item["test"])
    try:
        publish("running", 0, args.workers)
        for seed in SEEDS:
            jobs = [(item, arm, seed) for item in ordered for arm in ARMS]
            execute(TOP, jobs, config, args, logger, batch=BATCH)
            report(items, SEEDS[:seed + 1])
            publish("running", seed + 1, args.workers)
        publish("complete", len(SEEDS), args.workers)
        complete(TOP)
    except (Exception, KeyboardInterrupt) as error:
        write_json(TOP / f"failure-{time.time_ns()}.json", dict(error=repr(error), time_unix=time.time()))
        finished = sum((TOP / "summary.csv").is_file() and all(
            (cell_path(TOP, arm, seed, item) / ".complete").is_file()
            for item in items for arm in ARMS) for seed in SEEDS)
        publish("failed", finished, args.workers)
        raise


def publish(state, seeds, workers):
    from p0_union_controls_records import publish_results

    publish_results(TOP, EXPERIMENT, BATCH, state, seeds, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "preflight", "queue"), required=True)
    parser.add_argument("--profiles", type=int, nargs="+", choices=PROFILES, default=PROFILES)
    parser.add_argument("--workers", type=int, choices=PROFILES, default=12)
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = logger_for(f"{args.mode}-{os.getpid()}", args.heartbeat_seconds, BATCH)
    started = time.monotonic()
    manifest = json.loads((BASELINE / "run.json").read_text())
    config, items = manifest["config"], manifest["tasks"]
    with stage(logger, "validate-frozen-inputs"):
        budgets = validate(config, items)
    logger.info("stage=config mode=%s workers=%d profiles=%s source_budgets=%s config=%s",
                args.mode, args.workers, args.profiles, budgets, config)
    TOP.mkdir(parents=True, exist_ok=True)
    replace_or_check_json(TOP / "protocol.json", dict(
        config=config, tasks=items, arms=[asdict(arm) for arm in ARMS], source_budgets=budgets,
        seeds=SEEDS, comparisons=COMPARISONS))
    if args.mode == "preflight":
        with stage(logger, "real-mps-rehearsal"):
            pilot(items, config, args, logger)
    if args.mode == "queue":
        with stage(logger, "production-queue"):
            production(items, config, args, logger)
    logger.info("stage=summary output=%s elapsed=%s", TOP, format_duration(time.monotonic() - started))


if __name__ == "__main__":
    main()
