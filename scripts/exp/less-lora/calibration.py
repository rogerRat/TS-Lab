"""Choose the adapter rank and learning rate using the frozen calibration tasks."""
import argparse
from itertools import product
import multiprocessing as mp
import time

import numpy as np
import torch

from core import (
    BASE, OPTIONS, OUT, complete, evaluate, fit, format_duration, json, logger_for,
    model, run_workers, stage, task_data, write_json,
)

DIRECTORY = OUT / "s00-lora-calib"


def cell(rank, index, code, arm, *, smoke=False):
    root = OUT / "development" if smoke else DIRECTORY
    return root / f"r{rank}-lr{index}" / code / arm


def worker(jobs, cursor, rank_id):
    torch.set_num_threads(1)
    logger = logger_for(f"calib-{rank_id}")
    while True:
        with cursor.get_lock():
            index = cursor.value
            if index == len(jobs):
                return
            cursor.value += 1
        rank, lr_index, code, arm, smoke = jobs[index]
        output = cell(rank, lr_index, code, arm, smoke=smoke)
        if (output / "metrics.json").exists():
            continue
        history, test, scales, _ = task_data(code)
        fit(history if arm == "reft" else test, output, rank, OPTIONS["learning_rates"][lr_index],
            0, logger, steps=2 if smoke else None)
        with stage(logger, f"evaluate/{code}/{arm}"):
            adapter, _ = model(rank, 0, output / "adapter")
            scores = evaluate(adapter, test, scales, logger)
        write_json(output / "metrics.json", scores)


def calibrate(workers, logger):
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    settings = list(product(OPTIONS["ranks"], range(len(OPTIONS["learning_rates"]))))
    tasks = OPTIONS["calibration_tasks"]
    arms = ("reft", "tstt")
    jobs = [(*setting, code, arm, False) for setting in settings for code in tasks for arm in arms]
    if not (DIRECTORY / "grid.json").exists():
        cursor = mp.get_context("spawn").Value("i", 0)
        run_workers(worker, [(jobs, cursor, index) for index in range(min(workers, len(jobs)))])
    rows = []
    for rank, index in settings:
        records, log_ratios = [], []
        for code, arm in product(tasks, arms):
            path = cell(rank, index, code, arm)
            scores = json.loads((path / "metrics.json").read_text())
            baseline = json.loads((BASE / f"tasks/{code}/controls/{arm}-seed-0-metrics.json").read_text())
            ratios = [scores[k] / baseline[k] for k in ("mase", "wql")]
            if any(ratio <= 0 or not np.isfinite(ratio) for ratio in ratios):
                raise ValueError(f"Invalid full-parameter pairing: {code}/{arm}")
            log_ratios.extend(np.log(ratios))
            records.append(dict(task=code, arm=arm, mase=scores["mase"], wql=scores["wql"],
                                full_mase=baseline["mase"], full_wql=baseline["wql"]))
        rows.append(dict(rank=rank, learning_rate=OPTIONS["learning_rates"][index],
                         geometric_ratio=float(np.exp(np.mean(log_ratios))), pairs=records))
    rows.sort(key=lambda row: (row["geometric_ratio"], row["rank"], row["learning_rate"]))
    winner = rows[0]
    passed = winner["geometric_ratio"] <= OPTIONS["calibration_max_geometric_ratio"]
    write_json(DIRECTORY / "grid.json", dict(passed=passed, grid=rows))
    if not passed:
        from less_lora_records import refresh
        refresh()
        raise ValueError(f"Calibration gate failed: {winner['geometric_ratio']:.6f}")
    chosen = {key: winner[key] for key in ("rank", "learning_rate", "geometric_ratio")}
    write_json(DIRECTORY / "chosen.json", chosen)
    complete(DIRECTORY)
    from less_lora_records import refresh
    refresh()
    logger.info("stage=calibration frozen=%s", chosen)
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=OPTIONS["training_workers"])
    args = parser.parse_args()
    start = time.monotonic()
    logger = logger_for("s00-lora-calib")
    logger.info("stage=config options=%s output=%s", OPTIONS, DIRECTORY)
    if args.smoke:
        worker([(8, 1, "07", "reft", True)], mp.get_context("spawn").Value("i", 0), 0)
    else:
        calibrate(args.workers, logger)
    logger.info("stage=summary output=%s elapsed=%s", DIRECTORY, format_duration(time.monotonic() - start))

