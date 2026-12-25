"""Run a bounded end-to-end trial or the gated formal LESS-LoRA batches."""
import argparse
import shutil
import time

import torch

from calibration import DIRECTORY as CALIBRATION
from core import (
    ABLATIONS, BASELINES, CONFIG, DIAGNOSES, MATRIX, OPTIONS, OUT, SEEDS, TASKS, complete,
    format_duration, json, logger_for, replace_or_check_json, stage, write_json,
)
from audit import run_audit
from experiment import prepare, read_candidate_pool, train_cells
from gradients import cache_tasks, warmup
import report
from less_lora_records import refresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "formal"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    pilot = args.mode == "pilot"
    logger = logger_for(args.mode)
    start = time.monotonic()
    if pilot:
        root = OUT / "formal-pilot"
        codes, seeds, count, budget, steps = ["07", "06"], (0,), 1024, 48, 3
        chosen = dict(rank=16, learning_rate=0.0001)
        arms = (*BASELINES, "s1-slct-hist-rr-cos", "s1-union-hist-rr-cos",
                "s1-slct-tst-linear-dot", *ABLATIONS)
        train_workers, gradient_workers = 2, 2
    else:
        root = OUT
        for marker, phase in ((OUT / "formal-pilot/.complete", "formal-pilot"),
                              (CALIBRATION / ".complete", "s00-lora-calib")):
            if not marker.exists():
                error = f"Required successful precheck is missing: {marker}"
                write_json(OUT / "status.json", dict(state="failed", stage=phase, error=error))
                refresh()
                raise RuntimeError(error)
        chosen = json.loads((CALIBRATION / "chosen.json").read_text())
        codes, seeds, steps = list(TASKS), SEEDS, CONFIG["training_steps"]
        count, budget = OPTIONS["source_windows"], OPTIONS["budget"]
        arms = (*BASELINES, *MATRIX, *ABLATIONS)
        train_workers, gradient_workers = OPTIONS["training_workers"], OPTIONS["gradient_workers"]
    root.mkdir(parents=True, exist_ok=True)
    if (root / ".complete").exists():
        return
    status = root / "status.json"
    replace_or_check_json(root / "protocol.json", dict(
        mode=args.mode, options=OPTIONS, task_registry={code: TASKS[code] for code in codes},
        source_windows=count, budget=budget, seeds=list(seeds), steps=steps, stage1=list(arms),
        stage2=list(DIAGNOSES), stage2_lane="slct", chosen=chosen, config=CONFIG,
        training_workers=train_workers, gradient_workers=gradient_workers))
    logger.info("stage=config mode=%s cells=%d tasks=%d seeds=%s candidate_windows=%d budget=%d "
                "steps=%d chosen=%s training_workers=%d gradient_workers=%d output=%s",
                args.mode, len(arms) + len(DIAGNOSES), len(codes), seeds, count, budget, steps, chosen,
                train_workers, gradient_workers, root)
    step = "inputs"
    try:
        if not pilot:
            need = len(OPTIONS["score_checkpoints"]) * (
                count + sum(TASKS[code]["history"] + TASKS[code]["test"] for code in codes)
            ) * (4 * CONFIG["projection_dimension"] + 24)
            cache_root = root / "s01-grad-cache"
            existing = sum(path.stat().st_size for path in cache_root.rglob("*.npz"))
            if shutil.disk_usage(root).free + existing < need + 16 * 2**30:
                raise RuntimeError("Insufficient data-disk capacity for cache and scratch")
        source = read_candidate_pool(count)
        step = "s00-warmup-selfcos"
        write_json(status, dict(state="running", stage=step))
        refresh()
        warmup(root, source, chosen, logger, pilot=pilot)
        checkpoints = (1, 2) if pilot else tuple(OPTIONS["score_checkpoints"])
        step = "s01-grad-cache"
        write_json(status, dict(state="running", stage=step))
        refresh()
        for checkpoint in checkpoints:
            cache_tasks(root, source, {code: TASKS[code] for code in codes},
                        checkpoint, chosen, gradient_workers, logger)
        complete(root / step)
        step = "s01-grad-audit"
        write_json(status, dict(state="running", stage=step))
        refresh()
        run_audit(root, codes, checkpoints, logger)
        if not pilot:
            step = "formal-scale-pilot"
            write_json(status, dict(state="running", stage=step))
            refresh()
            trial_codes = ["06", "07"]
            trial_arms = ("s1-base-reft", "s1-base-slct-rand", "s1-slct-hist-rr-cos")
            trial_dest = root / step
            trial_dest.mkdir(exist_ok=True)
            if not (trial_dest / ".complete").exists():
                with stage(logger, step):
                    trial = prepare(root, source, trial_codes, checkpoints, budget, logger, trial_arms)
                    train_cells(root, source, trial_codes, chosen, trial_arms, trial, (0,),
                                budget, train_workers, logger, steps=steps, mark_batches=False)
                    write_json(trial_dest / "summary.json",
                               dict(cells=6, tasks=trial_codes, arms=trial_arms, steps=steps))
                    complete(trial_dest)
        step = "stage1"
        write_json(status, dict(state="running", stage=step))
        refresh()
        with stage(logger, step):
            plans = prepare(root, source, codes, checkpoints, budget, logger, arms)
            train_cells(root, source, codes, chosen, arms, plans, seeds, budget, train_workers,
                        logger, steps=steps)
            report.stage1(root, codes, seeds, arms)
        step = "stage2"
        write_json(status, dict(state="running", stage=step))
        refresh()
        with stage(logger, step):
            plans = prepare(root, source, codes, checkpoints, budget, logger, DIAGNOSES, diagnostic=True)
            train_cells(root, source, codes, chosen, DIAGNOSES, plans, seeds, budget, train_workers,
                        logger, steps=steps)
            report.stage2(root, codes, seeds)
    except BaseException as error:
        write_json(status, dict(state="failed", stage=step, error=repr(error)))
        refresh()
        raise
    write_json(status, dict(state="complete", elapsed_seconds=time.monotonic() - start))
    complete(root)
    refresh()
    logger.info("stage=summary output=%s elapsed=%s", root, format_duration(time.monotonic() - start))


if __name__ == "__main__":
    main()

