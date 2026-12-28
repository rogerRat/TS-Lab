"""Validate Moirai learning rates on four history-only tasks for 1,000 steps."""
import argparse
import json
import time

import numpy as np
import torch
import yaml

from preflight import BATCH as DATA, PROJECT, ROOT, configuration, destination
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from moirai_pilot import MODEL, REVISION, TARGETS, open_engine
from reft_early_stop import temporal_rows, validation_loss
from scripts.tools.exp_runtime.run import TrackedPool, TrainingRecipe, complete, fine_tune, replace_or_check_json, stage, write_json


BATCH = "gbds1225-t1/moirai-history-1000-v1"
TASKS = (7, 3, 25, 9)
RATES = {"sgd": (0.002, 0.01, 0.02), "adamw": (1e-5, 1e-4)}
STEPS = (0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000)
MODULES = tuple(TARGETS[1])


def key(task, optimizer, rate):
    return f"{task:02d}-{optimizer}-{rate:g}"


def run_cell(task, optimizer, rate, cfg, dest, logger):
    case = cfg["task_definitions"][task - 1]
    history, _, _, details = read_task(case["definition"], cfg, history_only=True)
    with np.load(destination(DATA) / "task_window_ids.npz", allow_pickle=False) as frozen:
        np.testing.assert_array_equal(history.ids, frozen[f"{task:02d}_history"])
    early, late = temporal_rows(history.ids, details, history.width)
    pool, validation = history.subset(early), history.subset(late)
    _, engine = open_engine(cfg, MODULES)
    for parameter in engine.model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    replace_or_check_json(dest / "manifest.json", dict(
        task=case["id"], task_number=task, model=MODEL, revision=REVISION,
        train_windows=len(pool), validation_windows=len(validation), observations=STEPS,
        optimizer=optimizer, learning_rate=rate, weight_decay=0, seed=0, lora_targets=MODULES,
        batch_size=cfg["batch_size"], micro_batch_size=cfg["micro_batch_size"],
        history_only=True, temporal_split="Relative forecast end to frozen safe-history cut.",
    ))
    logger.info("stage=config task=%d optimizer=%s learning_rate=%g history_train=%d history_val=%d",
                task, optimizer, rate, len(pool), len(validation))
    losses = dest / "validation.json"
    result = json.loads(losses.read_text()) if losses.exists() else {}
    original_loss = engine.training_loss
    rolling = dest / "rolling.pt"
    resume_step = torch.load(rolling, map_location="cpu", weights_only=False)["step"] if rolling.exists() else 0
    began = time.monotonic()

    def autocast_loss(windows):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return original_loss(windows)

    def observe(step):
        if step not in STEPS:
            return
        engine.training_loss = original_loss
        engine.model.eval()
        try:
            result[str(step)] = validation_loss(engine, validation, cfg["evaluation_batch"])
            write_json(losses, result)
        finally:
            engine.model.train()
            engine.training_loss = autocast_loss
        eta = (time.monotonic() - began) * (1000 - step) / max(1, step - resume_step)
        logger.info("stage=validation step=%d/1000 loss=%.8f eta=%s", step,
                    result[str(step)], format_duration(eta))

    if "0" not in result:
        observe(0)
    engine.training_loss = autocast_loss
    batch = cfg["batch_size"]
    epochs = 1000 * batch / len(pool)
    recipe = TrainingRecipe(learning_rate=rate, epochs=epochs, schedule_epochs=epochs,
                            batch_size=batch, micro_batch_size=cfg["micro_batch_size"], min_lr_ratio=1)
    with stage(logger, "train"):
        stats = fine_tune(engine, TrackedPool(pool), steps=1000, batch_size=batch, learning_rate=rate,
                          seed=0, recipe=recipe, weight_decay=0, pure_sgd=optimizer == "sgd",
                          on_step=observe, resume_path=rolling, checkpoint_steps=STEPS[1:])
        if stats["steps"] != 1000 or set(result) != {str(step) for step in STEPS}:
            raise ValueError("Incomplete Moirai training or validation trajectory")
        write_json(dest / "training.json", stats)
        complete(dest)


def freeze_if_stable(logger):
    output = destination(BATCH)
    report = {}
    chosen = {}
    for optimizer, candidates in RATES.items():
        records = []
        for rate in candidates:
            tasks = {}
            for task in TASKS:
                path = output / key(task, optimizer, rate)
                if not (path / ".complete").is_file():
                    raise FileNotFoundError(f"Unfinished history validation: {path}")
                metrics = json.loads((path / "validation.json").read_text())
                base = metrics["0"]
                if base <= 0:
                    raise ValueError(f"Expected positive initial training loss: {path}")
                final = metrics["1000"]
                tasks[f"{task:02d}"] = dict(
                    initial=base, final=final, relative_delta=(final / base - 1),
                    stable=all(metrics[str(step)] < base for step in (800, 900, 1000)))
            records.append(dict(rate=rate, tasks=tasks, stable=all(v["stable"] for v in tasks.values()),
                                mean_delta=float(np.mean([x["relative_delta"] for x in tasks.values()]))))
        eligible = [record for record in records if record["stable"]]
        if eligible:
            chosen[optimizer] = min(eligible, key=lambda item: (item["mean_delta"], item["rate"]))["rate"]
        report[optimizer] = records
    status = "frozen" if set(chosen) == set(RATES) else "insufficient_history_validation"
    write_json(output / "comparison.json", dict(
        status=status, tasks=TASKS, criteria="Steps 800, 900 and 1000 must each improve on step 0 in all four tasks.",
        decision="Choose the lowest mean task-relative loss at 1000 among stable rates.", chosen=chosen, rates=report))
    if status == "frozen":
        path = ROOT / "configs/models/moirai2_small.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(model=MODEL, revision=REVISION, context=1024, horizon=64, selection_percent=1,
                       training_steps=1000, batch_size=32, micro_batch_size=8, warmup_seed=0,
                       training_seeds=[0, 1, 2], warmup_checkpoints=[0, 100, 500],
                       precision="bf16_autocast_with_fp32_lora_parameters",
                       lora=dict(r=16, alpha=32, dropout=0., target_modules=list(MODULES)),
                       sgd=dict(learning_rate=chosen["sgd"], momentum=0, weight_decay=0),
                       adamw=dict(learning_rate=chosen["adamw"], weight_decay=0),
                       validation_batch=BATCH)
        frozen = yaml.safe_dump(payload, sort_keys=False)
        if path.exists() and path.read_text() != frozen:
            raise ValueError("Existing frozen Moirai configuration differs")
        pending = path.with_suffix(".partial")
        pending.write_text(frozen)
        pending.replace(path)
        lock = output / "frozen"
        lock.mkdir(exist_ok=True)
        complete(lock)
    logger.info("stage=decision status=%s rates=%s", status, chosen)
    complete(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, type=int)
    parser.add_argument("--optimizer", choices=RATES)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if not args.freeze and (args.task is None or args.optimizer is None or args.lr not in RATES[args.optimizer]):
        parser.error("Specify a task, optimizer and scheduled rate, or --freeze")
    started = time.monotonic()
    torch.set_num_threads(1)
    suffix = "freeze" if args.freeze else key(args.task, args.optimizer, args.lr)
    logger = configure_logger(f"gbds1225-moirai-t1-{suffix}", PROJECT, f"moirai-t1-{suffix}",
                              "setup", script_stage_format=True)
    if args.freeze:
        dest = destination(BATCH)
        freeze_if_stable(logger)
    else:
        dest = destination(BATCH) / suffix
        dest.mkdir(parents=True, exist_ok=True)
        if not (dest / ".complete").is_file():
            run_cell(args.task, args.optimizer, args.lr, configuration(), dest, logger)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
