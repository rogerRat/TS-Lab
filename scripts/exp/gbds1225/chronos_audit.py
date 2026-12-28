"""Run independent Chronos-2 source padding and gradient-direction checks."""
import argparse
import time

import numpy as np
import torch

from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, save_indices, source_data
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from gbds.experiments.lora import apply_student_lora
from gradient.new_foundation import ChronosFamilyGradientEngine, Moirai2GradientEngine
from model_protocol import MOIRAI
from scripts.tools.exp_runtime.run import complete, open_model, stage, write_json
from scripts.tools.exp_runtime.scoring import unit_rows


AUDIT = "gbds1225-check2/chronos-adam-pairs-v1"


def model(cfg, dtype=torch.bfloat16):
    torch.manual_seed(cfg["warmup_seed"])
    if cfg["model"] == MOIRAI:
        from moirai_pilot import open_engine
        adapter, engine = open_engine(cfg, cfg["lora"]["target_modules"])
        return adapter, engine
    adapter, engine = open_model(cfg)
    engine.model.to(dtype=dtype)
    apply_student_lora(engine, cfg["model"], cfg["lora"])
    return adapter, engine


def gradient_probe(engine, cfg):
    if cfg["model"] == MOIRAI:
        return Moirai2GradientEngine(
            engine, model_key=cfg["model_revision"], projection_dimension=cfg["projection_dimension"],
            projection_seed=cfg["projection_seed"])
    return ChronosFamilyGradientEngine(
        engine, model_key=cfg["model_revision"], normalized_loss=True,
        projection_dimension=cfg["projection_dimension"], projection_seed=cfg["projection_seed"])


def adam_sketch(probe, windows, optimizer, steps):
    group, = optimizer.param_groups
    beta1, beta2 = group["betas"]
    moment = [optimizer.state[p] for p in probe.parameters]
    correction1 = 1 - beta1 ** (steps + 1)
    correction2 = 1 - beta2 ** (steps + 1)

    def direction(index, gradients):
        state = moment[index]
        if int(state["step"]) != steps:
            raise ValueError("Unexpected Adam step")
        m = state["exp_avg"].flatten().float() * beta1 + (1 - beta1) * gradients.float()
        v = state["exp_avg_sq"].flatten().float() * beta2 + (1 - beta2) * gradients.float().square()
        return -(m / correction1) / ((v / correction2).sqrt() + group["eps"])

    return probe._batched_gradient_sketch(windows, project_gradient=direction)


def summarize(values):
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                quantiles=np.quantile(values, [0.05, 0.25, 0.75, 0.95]).tolist(),
                fraction_above_0_5=float((values > 0.5).mean()),
                fraction_above_0_9=float((values > 0.9).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adam-lr", type=float, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    args = parser.parse_args()
    if not args.adam_lr > 0 or args.warmup_steps < 1:
        parser.error("Expected positive Adam learning rate and warmup length")
    cfg = configuration()
    dest = destination(AUDIT)
    logger = configure_logger("gbds1225-chronos-audit", PROJECT, "chronos-adam-pairs-v1", "config",
                              script_stage_format=True)
    begun = time.monotonic()
    expected = dict(lr=args.adam_lr, steps=args.warmup_steps, source_seed=0, pair_seed=0,
                    pairs=1024, weight_decay=0, model_revision=cfg["model_revision"])
    if (dest / ".complete").is_file():
        import json
        if json.loads((dest / "manifest.json").read_text()) != expected:
            raise ValueError("Existing batch has a different configuration")
        return
    logger.info("stage=config config=%s output=%s", expected, dest)
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "manifest.json", expected)
    if not (destination(DATA_BATCH) / ".complete").is_file():
        raise ValueError("Complete the data audit before this run")
    with stage(logger, "padding-and-native-loss"):
        pool, _, _ = source_data(cfg)
        _, engine = model(cfg, dtype=torch.float32)
        engine.model.eval()
        probe = gradient_probe(engine, cfg)
        short = np.flatnonzero(pool.ids[:, 1] < 0)[:4]
        windows = pool[np.r_[0:4, short]]
        with torch.no_grad():
            scalar = float(engine.training_loss(windows))
        losses, sketches = probe._batched_gradient_sketch(windows)
        if not np.isfinite(sketches).all():
            raise ValueError("Nonfinite padding gradient")
        np.testing.assert_allclose(losses.mean(), scalar, rtol=2e-4, atol=1e-5)
        del probe
    with stage(logger, "fresh-adam-warmup"):
        optimizer = torch.optim.Adam(engine.model.parameters(), lr=args.adam_lr, foreach=False)
        rng = np.random.default_rng(0)
        engine.model.train()
        for step in range(1, args.warmup_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            rows = rng.integers(len(pool), size=cfg["batch_size"])
            for part in np.array_split(rows, cfg["batch_size"] // cfg["micro_batch_size"]):
                loss = engine.training_loss(pool[part])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite Adam warmup loss")
                (loss * len(part) / len(rows)).backward()
            optimizer.step()
            if step == 1 or step % 10 == 0 or step == args.warmup_steps:
                logger.info("stage=warmup progress=%d/%d loss=%.6f", step, args.warmup_steps, loss)
        optimizer.zero_grad(set_to_none=True)
        probe = gradient_probe(engine, cfg)
    with stage(logger, "paired-audit"):
        rng = np.random.default_rng(0)
        chosen = rng.choice(len(pool), 1024, replace=False)
        source_values = pool[chosen]
        history_windows, ref_ids = [], []
        for code, task in enumerate(cfg["task_definitions"], 1):
            history, _, _, _ = read_task(task["definition"], cfg, history_only=True)
            rows = rng.choice(len(history), 32, replace=False)
            history_windows.append(history[rows])
            ref_ids.extend((code, *history.ids[row]) for row in rows)
        reference_values = np.concatenate(history_windows)
        raw_scores, adam_scores = [], []
        start = time.monotonic()
        for first in range(0, len(chosen), cfg["gradient_batch"]):
            end = min(first + cfg["gradient_batch"], len(chosen))
            vectors = []
            for values in (source_values[first:end], reference_values[first:end]):
                raw_loss, raw = probe._batched_gradient_sketch(values)
                adam_loss, adam = adam_sketch(probe, values, optimizer, args.warmup_steps)
                np.testing.assert_allclose(raw_loss, adam_loss, rtol=1e-5, atol=1e-6)
                unit_raw, raw_valid = unit_rows(raw)
                unit_adam, adam_valid = unit_rows(adam)
                vectors.append((unit_raw, raw_valid, unit_adam, adam_valid))
            left, right = vectors
            for scores, ix in ((raw_scores, 0), (adam_scores, 2)):
                valid = left[ix + 1] & right[ix + 1]
                value = np.clip((left[ix] * right[ix]).sum(axis=1), -1, 1)
                scores.extend(np.where(valid, value, np.nan))
            if end == len(chosen) or end % 64 == 0:
                logger.info("stage=pairs progress=%d/%d eta=%s", end, len(chosen),
                            format_duration((time.monotonic() - start) * (len(chosen) - end) / end))
    raw, adaptive = np.array(raw_scores), np.array(adam_scores)
    common = np.isfinite(raw) & np.isfinite(adaptive)
    if not common.any():
        raise ValueError("No comparable gradient pairs")
    save_indices(dest / "pairs.npz", source_ids=pool.ids[chosen], reference_ids=np.array(ref_ids),
                 sgd_cosine=raw, adam_cosine=adaptive)
    write_json(dest / "results.json", dict(
        pairs=1024, compared=int(common.sum()), sgd= summarize(raw[common]),
        adam=summarize(adaptive[common]), padding_rows=len(short),
        initial_native_loss=scalar, elapsed_seconds=time.monotonic() - begun))
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - begun), dest)


if __name__ == "__main__":
    main()
