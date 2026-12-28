"""Choose a Chronos refT checkpoint using only held-out historical loss."""
import argparse
import fcntl
import json
import time

import numpy as np
import torch

from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from gradient_cache import checkpoint_model
from scripts.tools.exp_runtime.run import complete, replace_or_check_json, stage, write_json
from train_cells import measure, train


BATCH = "gbds1225-rq1-3/chronos-reft-early-stop-v1"
STEPS = (10, 20, 50, 100, 200, 500, 800, 1000)


def temporal_rows(ids, details, width):
    """Order by forecast target end relative to each trajectory's frozen cut."""
    tracks, starts = ids.T
    safe_end = np.asarray([item["safe_end"] for item in details])
    distance = starts + width - safe_end[tracks]
    if (distance > 0).any():
        raise ValueError("Historical forecast labels extend past the frozen cut")
    ordered = np.lexsort((tracks, distance))
    holdout = max(16, (len(ordered) + 4) // 5)
    if holdout >= len(ordered):
        raise ValueError("Insufficient history for training and validation")
    return ordered[:-holdout], ordered[-holdout:]


def validation_loss(engine, pool, batch_size):
    losses = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for first in range(0, len(pool), batch_size):
            rows = np.arange(first, min(first + batch_size, len(pool)))
            loss = float(engine.training_loss(pool[rows]))
            if not np.isfinite(loss):
                raise ValueError("Nonfinite held-out loss")
            losses.append(loss * len(rows))
    return sum(losses) / len(pool)


def execute(task, dest, logger):
    began = time.monotonic()
    cfg = configuration()
    case = cfg["task_definitions"][task - 1]
    preflight = destination(DATA_BATCH)
    points = dest / "validation.json"
    with stage(logger, "inputs"):
        history, _, _, details = read_task(case["definition"], cfg, history_only=True)
        with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as frozen:
            np.testing.assert_array_equal(history.ids, frozen[f"{task:02d}_history"])
        train_rows, valid_rows = temporal_rows(history.ids, details, history.width)
        pool, validation = history.subset(train_rows), history.subset(valid_rows)
        adapter, engine = checkpoint_model(cfg, 0)
        replace_or_check_json(dest / "manifest.json", dict(
            task=case["id"], task_number=task, training_windows=len(pool), validation_windows=len(validation),
            split="Forecast target end relative to each trajectory safe-history cut; ties by track.",
            validation_steps=STEPS, checkpoint=0, seed=0, model_revision=cfg["model_revision"],
            lr=cfg["learning_rate"], batch_size=cfg["batch_size"], micro_batch_size=cfg["micro_batch_size"],
            optimizer="sgd", data_batch=DATA_BATCH, loss="chronos2_native"))
        logger.info("stage=config task=%d training_windows=%d validation_windows=%d points=%s",
                    task, len(pool), len(validation), STEPS)
    records = json.loads(points.read_text()) if points.exists() else {}
    best_path = dest / "best.pt"

    def observe(step):
        if step not in STEPS:
            return
        with stage(logger, f"validate-{step}"):
            engine.model.eval()
            try:
                loss = validation_loss(engine, validation, cfg["evaluation_batch"])
                incumbent = min((value, int(key)) for key, value in records.items()) if records else (float("inf"), 0)
                if (loss, step) <= incumbent:
                    pending = best_path.with_suffix(".partial")
                    torch.save(dict(model=engine.model.state_dict(), step=step, validation_loss=loss), pending)
                    pending.replace(best_path)
                records[str(step)] = loss
                write_json(points, records)
            finally:
                engine.model.train()

    with stage(logger, "train-and-validate"):
        stats = train(cfg, engine, pool, dest, 0, STEPS[-1], logger, observe=observe)
        write_json(dest / "training.json", stats)
        if set(records) != {str(step) for step in STEPS}:
            raise ValueError("Incomplete validation checkpoints")
        best = min(STEPS, key=lambda step: (records[str(step)], step))
        state = torch.load(best_path, map_location="cpu", weights_only=True)
        if state["step"] != best or state["validation_loss"] != records[str(best)]:
            raise ValueError("Saved checkpoint does not match the selected historical loss")
        engine.model.load_state_dict(state["model"], strict=True)
        write_json(dest / "chosen_step.json", dict(step=best, validation_loss=records[str(best)]))
    with stage(logger, "dual-domain-evaluation"):
        engine.model.eval()
        measure(cfg, adapter, engine, [case], task, preflight, dest / "per_task_metrics.json", logger)
    complete(dest)
    logger.info("stage=summary chosen_step=%d elapsed=%s output=%s",
                best, format_duration(time.monotonic() - began), dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=range(1, 33), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dest = destination(f"{BATCH}/{args.task:02d}")
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(f"gbds1225-reft-early-stop-{args.task:02d}", PROJECT,
                              f"reft-early-stop-{args.task:02d}", "setup", script_stage_format=True)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (dest / ".complete").is_file():
            execute(args.task, dest, logger)


if __name__ == "__main__":
    main()
