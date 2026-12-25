"""Run the frozen LEAD protocol on the downstream benchmark tasks."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from data import CombinedPool, read_fev, read_time
from run import (
    ARMS, COMBINED_ARMS, zero_shot, run_cell, complete, configure_logger, evaluate, make_probe, project_path,
    read_source, reference_directions, replace_or_check_json, run_workers, select, source_directions,
    stage, summarize, train, write_json,
)

from status import refresh

BASE = Path("outputs/lead-v0-gradient-alignment/assets")
ROOT = Path("outputs/lead-v0-gradient-alignment")
METHODS = ("rr", "linear")

def selector_directory(value):
    return {"rr": "selector-01", "linear": "selector-02"}.get(value, value)



def read_task(definition, config, *, history_only=False):
    if definition["benchmark"] == "fev":
        return read_fev(definition, config, history_only=history_only)
    name = definition["time"]
    return read_time(project_path(config["time_root"]), name,
                     dict(config, tasks={name: definition["split"]}), history_only=history_only)


def metrics_path(output, group, arm, seed):
    return output / selector_directory(group) / ("%s-seed-%d-metrics.json" % (arm, seed))


def train_and_evaluate(config, definition, output, jobs, rank):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = configure_logger("lead", "lead-v0-gradient-alignment", "train-%d" % rank, "LEAD")
    source, _ = read_source(project_path(config["source"]), config)
    history, test, scales, _ = read_task(definition, config)
    for group, arm, seed in jobs:
        dest = metrics_path(output, group, arm, seed)
        if dest.exists():
            continue
        name = "%s-seed-%d" % (arm, seed)
        with stage(logger, output.name + "/" + group + "/" + name):
            if arm in ("rand", "full"):
                # The source pool, seeds, and training schedule are unchanged.
                training = BASE / name
                if not (training / ".complete").is_file():
                    raise ValueError("Required source-only control training is incomplete")
            else:
                if group == "controls":
                    pool = history if arm == "reft" else test
                else:
                    selected_arm = arm.removeprefix("reft+")
                    selected = source.subset(np.load(output / selector_directory(group) / (selected_arm + "-selection") / "selected.npy"))
                    if len(selected) != len(source) * config["selection_percent"] // 100:
                        raise ValueError("Selected source count differs from the frozen budget")
                    pool = CombinedPool(history, selected) if arm in COMBINED_ARMS else selected
                training = output / selector_directory(group) / name
                train(pool, training, config, config["training_steps"], seed, logger)
            record = json.loads((training / "training.json").read_text())
            if (record["seed"] != seed or record["initial_revision"] != config["model_revision"]
                    or record["steps"] != config["training_steps"]
                    or record["sample_exposures"] != config["training_steps"] * config["batch_size"]):
                raise ValueError("Training record differs from the frozen protocol")
            scores = evaluate(test, scales, training / "checkpoint", config, logger)
            scores.update(test_informed=arm in ("tst-slct", "reft+tst-slct", "tstt"), training=record)
            write_json(dest, scores)
            if (ROOT / ".complete").exists():
                refresh()


def run_task(config, item, dest, source, source_dir, vectors, probe, workers, rank_workers, logger):
    definition = item["definition"]
    history, test, scales, details = read_task(definition, config)
    if (len(history), len(test)) != (item["history"], item["test"]):
        raise ValueError("Task data changed after candidate screening")
    dest.mkdir(parents=True, exist_ok=True)
    replace_or_check_json(dest / "task.json", dict(item, series_metadata=details))
    seeds = config["training_seeds"]
    for group in (*METHODS, "controls"):
        (dest / selector_directory(group)).mkdir(exist_ok=True)
    for arm, pool in (("hist-slct", history), ("tst-slct", test)):
        missing = [method for method in METHODS
                   if not (dest / selector_directory(method) / (arm + "-selection") / ".complete").is_file()]
        if missing:
            with stage(logger, item["id"] + "/reference/" + arm):
                references = reference_directions(pool, probe, config, logger)
            for method in missing:
                with stage(logger, item["id"] + "/" + method + "/" + arm):
                    select(pool, source, vectors, source_dir, probe,
                           dest / selector_directory(method) / (arm + "-selection"), config, logger, method,
                           rank_workers=rank_workers, reference=references)
            del references
    zero_shot(test, scales, dest / "controls" / "zero-shot-metrics.json", config, logger)
    jobs = [(group, arm, seed) for seed in seeds
            for group, arms in (("controls", ("rand", "full", "reft", "tstt")),
                                ("rr", (*COMBINED_ARMS, "hist-slct", "tst-slct")),
                                ("linear", (*COMBINED_ARMS, "hist-slct", "tst-slct")))
            for arm in arms if not metrics_path(dest, group, arm, seed).is_file()]
    if jobs:
        n = min(workers, len(jobs))
        run_workers(train_and_evaluate, [
            (config, definition, dest, jobs[rank::n], rank) for rank in range(n)
        ])
    results = {}
    for method in METHODS:
        cells = {item["id"]: {seed: {
            arm: json.loads((dest / "controls" / "zero-shot-metrics.json" if arm == "zero-shot"
                            else metrics_path(dest, method if arm in ("hist-slct", "tst-slct", *COMBINED_ARMS)
                                              else "controls", arm, seed)).read_text())
            for arm in ARMS} for seed in seeds}}
        results[method] = dict(cells=cells, mase_differences=summarize(cells))
    write_json(dest / "results.json", results)
    complete(dest)
    refresh()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate and refresh all CSV files without training")
    parser.add_argument("--resume", action="store_true", help="Resume missing formal cells using frozen tasks")
    parser.add_argument("--training-processes", type=int, default=3)
    parser.add_argument("--rank-workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.training_processes,args.rank_workers)<1:
        parser.error("Worker counts must be positive")
    if not args.resume:
        refresh()
        return
    with (ROOT / ".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run = json.loads((ROOT / "run.json").read_text())
        config = run["config"]
        pending = [x for x in run["tasks"] if not (project_path(x["path"]) / ".complete").exists()]
        if not pending:
            refresh()
            return
        logger = configure_logger("lead", "lead-v0-gradient-alignment", "benchmark", "LEAD")
        source,audit = read_source(project_path(config["source"]),config)
        if audit != json.loads((BASE / "data.json").read_text())["source"]:
            raise ValueError("Source pool differs from the frozen protocol")
        source_dir = BASE / "source_sketches"
        probe = make_probe(config,BASE / "warmup/checkpoint")
        vectors = source_directions(source,source_dir,config)
        for item in pending:
            run_task(config,item,project_path(item["path"]),source,source_dir,vectors,probe,
                     args.training_processes,args.rank_workers,logger)
        refresh()

if __name__ == "__main__":
    main()
