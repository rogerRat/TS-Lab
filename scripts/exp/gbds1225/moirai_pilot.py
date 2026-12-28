"""Run a no-test-label Moirai 2.0 stability pilot for T1."""
from dataclasses import replace
from itertools import product
import time

import numpy as np
import torch

from preflight import PROJECT, configuration, destination
from adapters.foundation import build_adapter
from configs.logger import configure_logger, format_duration
from configs.paths import pretrained_model_path
from scripts.tools.exp_runtime.formal import read_task
from gbds.experiments.lora import apply_student_lora
from gbds.experiments.students import adapter_engine
from scripts.tools.exp_runtime.run import complete, predict_quantiles, stage, write_json


BATCH = "gbds1225-t1/moirai-history-grid-v2"
MODEL = "moirai-2.0-small"
REVISION = "30f43ff08c8494f4943ae1521e9d4e94a0fbb389"
TARGETS = [("q_proj", "v_proj"), ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj")]
RATES = {"sgd": (0.002, 0.02), "adamw": (1e-5, 1e-4)}
TASKS = (7, 23, 31)
STEPS = 16


def history_windows(cfg):
    training, validation = [], []
    rng = np.random.default_rng(0)
    for code in TASKS:
        task = cfg["task_definitions"][code - 1]
        history, _, _, details = read_task(task["definition"], cfg, history_only=True)
        track, starts = history.ids.T
        ends = starts + history.width
        cuts = np.array([int(row["safe_end"] * 0.8) for row in details])
        early = np.flatnonzero(ends <= cuts[track])
        late = np.flatnonzero(ends - cfg["horizon"] >= cuts[track])
        training.append(history[rng.choice(early, 32, replace=False)])
        validation.append(history[rng.choice(late, min(len(late), 16), replace=False)])
    return np.concatenate(training), np.concatenate(validation)


def open_engine(cfg, targets):
    torch.manual_seed(0)
    adapter = build_adapter(MODEL, device="cuda")
    if adapter.spec.revision != REVISION:
        raise ValueError("Moirai revision differs from the pilot")
    checkpoint = pretrained_model_path(
        "cache/pretrained_models/huggingface/models--Salesforce--moirai-2.0-R-small/snapshots/" +
        REVISION)
    adapter.spec = replace(adapter.spec, model_id=str(checkpoint))
    engine = adapter_engine(adapter, cfg["context"], cfg["horizon"])
    apply_student_lora(engine, MODEL, dict(r=16, alpha=32, dropout=0.0, target_modules=targets))
    return adapter, engine


def run_cell(cfg, training, validation, targets, optim, rate):
    adapter, engine = open_engine(cfg, targets)
    params = [p for p in engine.model.parameters() if p.requires_grad]
    optimizer_type = torch.optim.SGD if optim == "sgd" else torch.optim.AdamW
    optimizer = optimizer_type(params, lr=rate, weight_decay=0.0, foreach=False)
    rng = np.random.default_rng(0)
    batch_size = cfg["batch_size"]
    accum = batch_size // cfg["micro_batch_size"]

    def loss(windows):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return engine.training_loss(windows)

    def validation_loss():
        engine.model.eval()
        with torch.no_grad():
            parts = np.array_split(validation, 6)
            value = sum(float(loss(part)) * len(part) for part in parts) / len(validation)
        if not np.isfinite(value):
            raise ValueError("Nonfinite held-out historical loss")
        return value

    initial = validation_loss()
    padded = validation[:2].copy()
    padded[:, :128] = np.nan
    if not torch.isfinite(loss(padded)):
        raise ValueError("Moirai padding produced nonfinite native loss")
    engine.model.train()
    norms = []
    for _ in range(STEPS):
        rows = rng.integers(len(training), size=batch_size)
        optimizer.zero_grad(set_to_none=True)
        for part in np.array_split(rows, accum):
            value = loss(training[part])
            if not torch.isfinite(value):
                raise ValueError("Nonfinite pilot training loss")
            (value / accum).backward()
        grad = torch.stack([p.grad.float().norm() for p in params if p.grad is not None]).norm()
        if not torch.isfinite(grad) or not float(grad):
            raise ValueError("Nonfinite or zero pilot gradient")
        norms.append(float(grad))
        optimizer.step()
    final = validation_loss()
    levels = [i / 10 for i in range(1, 10)]
    predictions = predict_quantiles(adapter, validation[:2, :cfg["context"]], cfg["horizon"], levels)
    if predictions.shape != (2, 9, cfg["horizon"]):
        raise ValueError("Invalid native Moirai quantile output")
    return dict(optimizer=optim, lr=rate, targets=list(targets), start_loss=initial, end_loss=final,
                median_gradient_norm=float(np.median(norms)), peak_gradient_norm=max(norms))


def main():
    cfg = configuration()
    dest = destination(BATCH)
    logger = configure_logger("gbds1225-moirai-pilot", PROJECT, "moirai-history-grid-v2", "config",
                              script_stage_format=True)
    started = time.monotonic()
    logger.info("stage=config tasks=%s optimizer_rates=%s steps=%s output=%s", TASKS, RATES, STEPS, dest)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".complete").is_file():
        logger.info("stage=summary existing_output=%s", dest)
        return
    training, validation = history_windows(cfg)
    cells = list(product(TARGETS, [(kind, lr) for kind, rates in RATES.items() for lr in rates]))
    results = []
    for i, (targets, (kind, lr)) in enumerate(cells, 1):
        with stage(logger, f"trial-{i}"):
            try:
                result = run_cell(cfg, training, validation, targets, kind, lr)
            except (RuntimeError, ValueError) as exc:
                logger.error("Pilot trial failed: %s", exc)
                result = dict(optimizer=kind, lr=lr, targets=list(targets), error=str(exc))
            results.append(result)
        write_json(dest / "pilot_results.json", dict(
            batch=BATCH, model=MODEL, revision=REVISION, seed=0, tasks=TASKS,
            steps=STEPS, train_windows=len(training), validation_windows=len(validation),
            results=results))
        logger.info("stage=progress trials=%d/%d eta=%s", i, len(cells),
                    format_duration((time.monotonic() - started) * (len(cells) - i) / i))
    if not any("end_loss" in item for item in results):
        raise RuntimeError("Every pilot configuration failed")
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
