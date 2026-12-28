"""Create a fresh, resumable Chronos-2 SGD checkpoint trajectory."""
import argparse
import fcntl
import json
import os
import time

import numpy as np
import torch

from chronos_audit import model
from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, source_data
from configs.logger import configure_logger, format_bytes, format_duration
from model_protocol import MOIRAI_WARMUP, add_model_argument, config_for
from scripts.tools.exp_runtime.run import TrackedPool, TrainingRecipe, complete, fine_tune, replace_or_check_json, stage, write_json


EXPERIMENT = "gbds1225-rq1-1"


def train(cfg, pool, dest, checkpoints, logger):
    steps = checkpoints[-1]
    batch = cfg["batch_size"]
    lr = cfg["learning_rate"]
    seed = cfg["warmup_seed"]
    progress_start = time.monotonic()
    _, engine = model(cfg, dtype=torch.bfloat16)
    original_loss = engine.training_loss
    parameters = [p for p in engine.model.parameters() if p.requires_grad]
    for parameter in parameters:
        parameter.data = parameter.data.float()

    def loss(windows):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return original_loss(windows)

    engine.training_loss = loss
    epochs = steps * batch / len(pool)
    recipe = TrainingRecipe(
        learning_rate=lr, batch_size=batch, micro_batch_size=cfg["micro_batch_size"],
        epochs=epochs, schedule_epochs=epochs, weight_decay=0, warmup_ratio=0, min_lr_ratio=1)
    interval = 100
    saves = sorted({*checkpoints[1:], *range(interval, steps, interval)})
    rolling = dest / "rolling.pt"
    pending = rolling.with_suffix(".pt.tmp")
    initial = dest / "ckpt-0.pt"
    if not initial.is_file():
        optimizer = torch.optim.SGD(parameters, lr=lr, foreach=False)
        torch.save(dict(step=0, model=engine.model.state_dict(), optimizer=optimizer.state_dict()),
                   initial.with_suffix(".partial"))
        initial.with_suffix(".partial").replace(initial)
    started_step = 0
    if rolling.is_file():
        started_step = int(torch.load(rolling, map_location="cpu", weights_only=False)["step"])

    def observe(step):
        if step in checkpoints:
            saved = dest / f"ckpt-{step}.pt"
            staging = saved.with_suffix(".partial")
            staging.unlink(missing_ok=True)
            os.link(pending, staging)
            staging.replace(saved)
        if step == steps or step == started_step + 1 or step % 25 == 0:
            eta = (time.monotonic() - progress_start) * (steps - step) / (step - started_step)
            logger.info("stage=warmup steps=%d/%d eta=%s", step, steps, format_duration(eta))

    torch.cuda.reset_peak_memory_stats()
    stats = fine_tune(engine, TrackedPool(pool), steps=steps, batch_size=batch,
                      learning_rate=lr, seed=seed, recipe=recipe, schedule_total_steps=steps,
                      pure_sgd=True, on_step=observe, resume_path=rolling, checkpoint_steps=saves)
    if stats["steps"] != steps or not all((dest / f"ckpt-{p}.pt").is_file() for p in checkpoints):
        raise RuntimeError("Fresh SGD trajectory is incomplete")
    draws = np.random.default_rng(seed).integers(0, len(pool), size=batch * steps)
    peak = torch.cuda.max_memory_allocated()
    write_json(dest / "training.json", dict(stats, unique_windows=int(np.unique(draws).size),
                                           peak_gpu_allocated_bytes=peak))
    complete(dest)
    logger.info("stage=summary peak_gpu_allocated=%s output=%s", format_bytes(peak), dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    add_model_argument(parser)
    args = parser.parse_args()
    cfg = config_for(args.model)
    batch = "chronos-sgd-warmup-smoke-v1" if args.smoke else "chronos-sgd-warmup-v1"
    if args.model == "moirai":
        batch = "moirai-sgd-warmup-smoke-v1" if args.smoke else MOIRAI_WARMUP.split("/")[-1]
    dest = destination(f"{EXPERIMENT}/{batch}")
    logger = configure_logger("gbds1225-sgd-warmup", PROJECT, batch, "config",
                              script_stage_format=True)
    started = time.monotonic()
    preflight = destination(DATA_BATCH)
    if not (preflight / ".complete").is_file():
        raise ValueError("Complete data preflight before warmup")
    manifest = json.loads((preflight / "manifest.json").read_text())
    checkpoints = [0, 1, 2] if args.smoke else cfg["warmup_checkpoints"]
    logger.info("stage=config batch=%s checkpoints=%s lr=%g output=%s",
                batch, checkpoints, cfg["learning_rate"], dest)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (dest / ".complete").is_file():
            logger.info("stage=summary existing_output=%s", dest)
            return
        with stage(logger, "source"):
            pool, _, _ = source_data(cfg)
            with np.load(preflight / "source_window_ids.npz", allow_pickle=False) as source:
                np.testing.assert_array_equal(pool.ids, source["ids"])
            if len(pool) != manifest["source"]["eligible"]:
                raise ValueError("Source preflight and reconstructed pool differ")
            if args.smoke:
                pool = pool.subset(np.r_[0:32, np.flatnonzero(pool.ids[:, 1] < 0)[:32]])
        replace_or_check_json(dest / "manifest.json", dict(
            data_batch=DATA_BATCH, batch=batch, original_model=cfg["model"],
            revision=cfg["model_revision"], optimizer="sgd", learning_rate=cfg["learning_rate"],
            weight_decay=0, momentum=0, clip=None, lora=cfg["lora"],
            native_loss_quantiles=cfg["native_loss_quantiles"], loss="native_training_loss",
            warmup_seed=cfg["warmup_seed"], checkpoints=checkpoints,
            batch_size=cfg["batch_size"], micro_batch_size=cfg["micro_batch_size"],
            precision="bf16_autocast_with_fp32_lora_parameters",
            candidate_windows=len(pool), gpu=torch.cuda.get_device_name(0)))
        with stage(logger, "warmup"):
            train(cfg, pool, dest, checkpoints, logger)
    logger.info("stage=summary elapsed=%s output=%s",
                format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
