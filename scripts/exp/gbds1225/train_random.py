"""Train shared pure-source random controls and evaluate all downstream tasks."""
import argparse
import fcntl
import json
import time

import numpy as np
import torch

from gradient_cache import checkpoint_model, WARMUP
from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, source_data
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from random_controls import RQ1_BATCH as RQ1_INDICES, RQ3_BATCH as RQ3_INDICES
from scripts.tools.exp_runtime.run import TrackedPool, TrainingRecipe, complete, fine_tune, replace_or_check_json, stage, write_json
from runtime.worker_pool import run_workers
from zero_shot import evaluate


RQ1 = "gbds1225-rq1-1/chronos-random-train-v1"
RQ3 = "gbds1225-rq3-4/chronos-random-nonoverlap-train-v1"


def cell(cfg, experiment, seed, selection_path):
    torch.set_num_threads(1)
    batch = cfg["batch_size"]
    steps = cfg["training_steps"]
    lr = cfg["learning_rate"]
    preflight = destination(DATA_BATCH)
    dest = destination(experiment) / f"seed-{seed}"
    logger = configure_logger(f"random-{experiment.split('/')[0]}-seed-{seed}", PROJECT,
                              f"{experiment.split('/')[0]}-random-seed-{seed}", "setup",
                              script_stage_format=True)
    start = time.monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".complete").is_file():
        logger.info("stage=summary existing_output=%s", dest)
        return
    with stage(logger, "load-model-and-selection"):
        adapter, engine = checkpoint_model(cfg, 0)
        source, _, _ = source_data(cfg)
        with np.load(selection_path, allow_pickle=False) as selection:
            rows = selection["rows"]
            np.testing.assert_array_equal(source.ids[rows], selection["ids"])
        audit = json.loads((preflight / "manifest.json").read_text())
        if len(rows) != audit["selection_count"] or len(np.unique(rows)) != len(rows):
            raise ValueError("Selection has incorrect window count or duplicates")
        pool = source.subset(rows)
    contract = dict(model=cfg["model"], model_revision=cfg["model_revision"], data_batch=DATA_BATCH,
                    warmup_batch=WARMUP, start_checkpoint=0, initial_seed=0, seed=seed,
                    training_steps=steps, optimizer="sgd", lr=lr, weight_decay=0, momentum=0,
                    clip=None, batch_size=batch, micro_batch_size=cfg["micro_batch_size"],
                    precision="bf16_autocast_with_fp32_lora_parameters",
                    loss="native_training_loss", native_loss_quantiles=cfg["native_loss_quantiles"],
                    mase_quantile=0.5, wql_quantiles=[i / 10 for i in range(1, 10)],
                    mase_lag=cfg["seasonality"], source_selection=str(selection_path),
                    local_exposure_probability=0.0, observed_local_draws=0,
                    eval_ref_seed=cfg["eval_ref_seed"], gpu=torch.cuda.get_device_name(0))
    replace_or_check_json(dest / "manifest.json", contract)
    logger.info("stage=config selection=%s epochs=%.4f seed=%d output=%s",
                selection_path, steps * batch / len(pool), seed, dest)
    torch.cuda.reset_peak_memory_stats()
    trained = dest / "training.json"
    rolling = dest / "rolling.pt"
    if not trained.is_file():
        original_loss = engine.training_loss

        def loss(windows):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return original_loss(windows)

        def progress(step):
            if step == 1 or step == steps or step % 50 == 0:
                now = time.monotonic()
                elapsed, base_step = progress.state
                if base_step < 0:
                    base_step, elapsed = step - 1, now
                    progress.state = (elapsed, base_step)
                eta = (now - elapsed) * (steps - step) / (step - base_step)
                logger.info("stage=train steps=%d/%d eta=%s", step, steps, format_duration(eta))

        progress.state = (0.0, -1)
        epochs = steps * batch / len(pool)
        recipe = TrainingRecipe(learning_rate=lr, epochs=epochs, schedule_epochs=epochs,
                                batch_size=batch, micro_batch_size=cfg["micro_batch_size"],
                                min_lr_ratio=1.0)
        engine.training_loss = loss
        with stage(logger, "pure-sgd-train"):
            stats = fine_tune(engine, TrackedPool(pool), steps=steps, batch_size=batch,
                              learning_rate=lr, seed=seed, recipe=recipe, pure_sgd=True,
                              on_step=progress, resume_path=rolling,
                              checkpoint_steps=sorted({*range(100, steps, 100), steps}))
        engine.training_loss = original_loss
        if stats["steps"] != steps:
            raise RuntimeError("Unexpected training step count")
        draws = np.random.default_rng(seed).integers(len(pool), size=steps * batch)
        write_json(trained, dict(stats, unique_windows=int(np.unique(draws).size),
                                 peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
    else:
        saved = torch.load(rolling, map_location="cpu", weights_only=False)
        if saved["step"] != steps:
            raise ValueError("The final trained checkpoint is incomplete")
        engine.model.load_state_dict(saved["model"], strict=True)
    engine.model.eval()
    metrics_file = dest / "per_task_metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.is_file() else {}
    with stage(logger, "dual-domain-evaluation"):
        with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as indices:
            for n, task in enumerate(cfg["task_definitions"], 1):
                code = f"{n:02d}"
                if code in metrics:
                    continue
                history, test, scales, _ = read_task(task["definition"], cfg)
                rng = np.random.default_rng(cfg["eval_ref_seed"])
                ref = history.subset(np.sort(rng.choice(len(history), len(test), replace=False)))
                np.testing.assert_array_equal(ref.ids, indices[f"{code}_ref"])
                np.testing.assert_array_equal(test.ids, indices[f"{code}_test"])
                metrics[code] = dict(task=task["id"], ref=evaluate(adapter, engine, ref, scales, cfg, logger),
                                     tst=evaluate(adapter, engine, test, scales, cfg, logger))
                write_json(metrics_file, metrics)
                logger.info("stage=eval completed_tasks=%d/32", len(metrics))
    write_json(dest / "resources.json", dict(elapsed_seconds=time.monotonic() - start,
                                             peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - start), dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-nonoverlap", action="store_true")
    args = parser.parse_args()
    cfg = configuration()
    root = destination(RQ1)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [ (cfg, RQ1, seed, destination(RQ1_INDICES) / f"uniform-seed-{seed}.npz")
                 for seed in cfg["training_seeds"] ]
        if args.include_nonoverlap:
            jobs.append((cfg, RQ3, 0, destination(RQ3_INDICES) / "nonoverlap-seed-0.npz"))
        run_workers(cell, jobs)
        for experiment in {job[1] for job in jobs}:
            complete(destination(experiment))


if __name__ == "__main__":
    main()
