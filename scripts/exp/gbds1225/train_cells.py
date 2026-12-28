"""Execute one resumable Chronos-2 training/evaluation cell for the dependency queue."""
import argparse
import fcntl
import json
import os
import time

import numpy as np
import torch

from gradient_cache import checkpoint_model, WARMUP
from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, source_data
from scripts.tools.exp_runtime.data import CombinedPool
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from random_controls import RQ1_BATCH as RANDOM
from model_protocol import MOIRAI_WARMUP, add_model_argument, config_for
from scripts.tools.exp_runtime.run import TrackedPool, TrainingRecipe, complete, fine_tune, replace_or_check_json, stage, write_json
from zero_shot import evaluate


def train(cfg, engine, pool, dest, seed, steps, logger, observe=None, keep=()):
    learning_rate = cfg["learning_rate"]
    batch = cfg["batch_size"]
    rolling = dest / "rolling.pt"
    epochs = steps * batch / len(pool)
    recipe = TrainingRecipe(
        learning_rate=learning_rate, epochs=epochs, schedule_epochs=epochs,
        batch_size=batch, micro_batch_size=cfg["micro_batch_size"], min_lr_ratio=1.0,
    )
    native_loss = engine.training_loss
    began = time.monotonic()
    resumed = 0
    if rolling.is_file():
        resumed = int(torch.load(rolling, map_location="cpu", weights_only=False)["step"])

    def loss(windows):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return native_loss(windows)

    def on_step(step):
        if step in keep:
            target = dest / f"ckpt-{step}.pt"
            pending = target.with_suffix(".partial")
            pending.unlink(missing_ok=True)
            os.link(rolling.with_suffix(".pt.tmp"), pending)
            pending.replace(target)
        if observe is not None:
            engine.training_loss = native_loss
            try:
                observe(step)
            finally:
                engine.training_loss = loss
        if step == steps or step == resumed + 1 or step % 50 == 0:
            eta = (time.monotonic() - began) * (steps - step) / (step - resumed)
            logger.info("stage=training steps=%d/%d eta=%s", step, steps, format_duration(eta))

    engine.training_loss = loss
    try:
        stats = fine_tune(engine, TrackedPool(pool), steps=steps, batch_size=batch,
                          learning_rate=learning_rate, seed=seed, recipe=recipe, pure_sgd=True,
                          on_step=on_step, resume_path=rolling,
                          checkpoint_steps=sorted({*range(100, steps, 100), steps, *keep}))
    finally:
        engine.training_loss = native_loss
    if stats["steps"] != steps:
        raise RuntimeError("The SGD cell did not complete its requested steps")
    sampled = np.random.default_rng(seed).integers(len(pool), size=steps * batch)
    history_n = len(pool.history) if isinstance(pool, CombinedPool) else 0
    stats["unique_windows"] = int(np.unique(sampled).size)
    if history_n:
        stats["theoretical_history_share"] = history_n / len(pool)
        stats["observed_history_draws"] = int((sampled < history_n).sum())
    return stats


def load_selection(selection, pool, budget, *, allow_short=False):
    with np.load(selection, allow_pickle=False) as file:
        rows = file["rows"]
        valid_count = 0 < len(rows) <= budget if allow_short else len(rows) == budget
        if not valid_count or len(np.unique(rows)) != len(rows):
            raise ValueError("Unexpected selection size or repeated candidates")
        np.testing.assert_array_equal(file["ids"], pool.ids[rows])
    return pool.subset(rows)


def measure(cfg, adapter, engine, cases, offset, preflight, metrics_path, logger):
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as ids:
        for n, case in enumerate(cases, offset):
            code = f"{n:02d}"
            if code in metrics:
                continue
            history, test, scales, _ = read_task(case["definition"], cfg)
            rng = np.random.default_rng(cfg["eval_ref_seed"])
            ref = history.subset(np.sort(rng.choice(len(history), len(test), replace=False)))
            np.testing.assert_array_equal(ref.ids, ids[f"{code}_ref"])
            np.testing.assert_array_equal(test.ids, ids[f"{code}_test"])
            metrics[code] = dict(task=case["id"], ref=evaluate(adapter, engine, ref, scales, cfg, logger),
                                 tst=evaluate(adapter, engine, test, scales, cfg, logger))
            write_json(metrics_path, metrics)
    return metrics


def execute(args, dest, logger):
    cfg = config_for(args.model)
    preflight = destination(DATA_BATCH)
    budget = json.loads((preflight / "manifest.json").read_text())["selection_count"]
    history = None
    cases = cfg["task_definitions"] if args.task is None else [cfg["task_definitions"][args.task - 1]]
    steps = args.steps or cfg["training_steps"]
    selection = args.selection
    started = time.monotonic()
    with stage(logger, "inputs"):
        if args.mode in ("ref", "exposure-ref", "union"):
            if args.task is None:
                raise ValueError("Task-specific training requires a task")
            history, _, _, _ = read_task(cases[0]["definition"], cfg, history_only=True)
        if args.mode in ("ref", "exposure-ref"):
            pool = history
            if args.mode == "exposure-ref":
                steps = max(1, round(cfg["training_steps"] * len(history) / (len(history) + budget)))
        else:
            source, _, _ = source_data(cfg)
            if args.mode == "full":
                pool = source
            else:
                if selection is None:
                    selection = destination(RANDOM) / f"uniform-seed-{args.seed}.npz"
                pool = load_selection(selection, source, budget, allow_short=args.allow_short_selection)
                if args.mode == "union":
                    pool = CombinedPool(history, pool)
        adapter, engine = checkpoint_model(cfg, args.point)
    expected = dict(batch=args.batch, task=args.task, method=args.mode, selection=str(selection) if selection else None,
                    data_batch=DATA_BATCH, model_revision=cfg["model_revision"], warmup_batch=WARMUP if args.model == "chronos" else MOIRAI_WARMUP,
                    checkpoint=args.point, initial_seed=cfg["warmup_seed"], seed=args.seed,
                    steps=steps, lr=cfg["learning_rate"], batch_size=cfg["batch_size"],
                    micro_batch_size=cfg["micro_batch_size"], optimizer="sgd", momentum=0,
                    weight_decay=0, clip=None, candidate_budget=budget, pool_windows=len(pool),
                    loss="native_training_loss", native_loss_quantiles=cfg["native_loss_quantiles"],
                    eval_ref_seed=cfg["eval_ref_seed"], mase_quantile=0.5,
                    wql_quantiles=[i / 10 for i in range(1, 10)], mase_lag=cfg["seasonality"],
                    precision="bf16_autocast_with_fp32_lora_parameters", gpu=torch.cuda.get_device_name(0))
    expected.update(observations=sorted(set(args.observe)), saved_trajectory_points=sorted(set(args.keep)))
    replace_or_check_json(dest / "manifest.json", expected)
    logger.info("stage=config manifest=%s", expected)
    torch.cuda.reset_peak_memory_stats()
    def observe(step):
        if step not in args.observe:
            return
        with stage(logger, f"observe-{step}"):
            was_training = engine.model.training
            engine.model.eval()
            try:
                measure(cfg, adapter, engine, cases, args.task or 1, preflight,
                        dest / f"metrics-step-{step:04d}.json", logger)
            finally:
                engine.model.train(was_training)

    trained = dest / "training.json"
    if not trained.is_file():
        with stage(logger, "training"):
            if 0 in args.observe and not (dest / "rolling.pt").is_file():
                observe(0)
            stats = train(cfg, engine, pool, dest, args.seed, steps, logger,
                          observe=observe if args.observe else None, keep=args.keep)
            if args.mode in ("ref", "exposure-ref"):
                stats.update(theoretical_history_share=1, observed_history_draws=steps * cfg["batch_size"])
            elif args.mode != "union":
                stats.update(theoretical_history_share=0, observed_history_draws=0)
            write_json(trained, stats)
    else:
        state = torch.load(dest / "rolling.pt", map_location="cpu", weights_only=False)
        if state["step"] != steps:
            raise ValueError("Incomplete final weights")
        engine.model.load_state_dict(state["model"], strict=True)
    engine.model.eval()
    metrics_path = dest / "per_task_metrics.json"
    final_observation = dest / f"metrics-step-{steps:04d}.json"
    with stage(logger, "dual-domain-evaluation"):
        if final_observation.is_file():
            metrics = json.loads(final_observation.read_text())
            if len(metrics) != len(cases):
                raise ValueError("Final observation is incomplete")
            write_json(metrics_path, metrics)
        else:
            measure(cfg, adapter, engine, cases, args.task or 1, preflight, metrics_path, logger)
    write_json(dest / "resources.json", dict(elapsed_seconds=time.monotonic() - started,
                                             peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--task", type=int, choices=range(1, 33))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=["full", "ref", "exposure-ref", "union", "selected"], required=True)
    parser.add_argument("--point", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--observe", type=int, nargs="*", default=[])
    parser.add_argument("--keep", type=int, nargs="*", default=[])
    parser.add_argument("--allow-short-selection", action="store_true",
                        help="Allow nonempty metadata selections smaller than the fixed budget")
    parser.add_argument("--selection", type=lambda value: destination(value))
    add_model_argument(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dest = destination(f"{args.batch}/{args.cell}")
    if (dest / ".complete").is_file():
        return
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(args.cell, PROJECT, args.cell, "setup", script_stage_format=True)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (dest / ".complete").is_file():
            execute(args, dest, logger)


if __name__ == "__main__":
    main()
