"""Run the Chronos-2 dual-domain zero-shot baseline on frozen GBDS1225 windows."""
import argparse
import time

import numpy as np
import torch

from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination
from configs.logger import configure_logger, format_duration, format_bytes
from scripts.tools.exp_runtime.formal import read_task
from model_protocol import MOIRAI_ZERO, add_model_argument, config_for, quantiles
from scripts.tools.exp_runtime.run import complete, evaluate_with_predictions, open_model, predict_quantiles, stage, write_json


BATCH = "gbds1225-rq1-1/chronos-zero-shot-v3"


def evaluate(adapter, engine, pool, scales, cfg, logger):
    horizon = cfg["horizon"]
    native_sum = 0.0

    def predict(rows, values, levels):
        nonlocal native_sum
        with torch.no_grad():
            loss = engine.training_loss(pool[rows])
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("Expected a finite native training loss")
        native_sum += float(loss) * len(rows)
        return predict_quantiles(adapter, values, horizon, levels)

    metrics = evaluate_with_predictions(pool, scales, cfg, logger, predict)
    metrics["loss"] = native_sum / len(pool)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_argument(parser)
    args = parser.parse_args()
    cfg = config_for(args.model)
    batch = BATCH if args.model == "chronos" else MOIRAI_ZERO
    logger = configure_logger("gbds1225-zero-shot", PROJECT, batch.split("/")[-1], "config",
                              script_stage_format=True)
    begun = time.monotonic()
    dest = destination(batch)
    preflight = destination(DATA_BATCH)
    if not (preflight / ".complete").is_file():
        raise ValueError("Complete the data audit first")
    dest.mkdir(parents=True, exist_ok=True)
    logger.info("stage=config model=%s rev=%s tasks=32 eval_ref_seed=%d output=%s",
                cfg["model"], cfg["model_revision"], cfg["eval_ref_seed"], dest)
    if (dest / ".complete").is_file():
        logger.info("stage=summary existing_output=%s", dest)
        return
    torch.cuda.reset_peak_memory_stats()
    contract = dict(batch=batch, model=cfg["model"], model_revision=cfg["model_revision"],
                    data_batch=DATA_BATCH, eval_ref_seed=cfg["eval_ref_seed"], precision="bf16",
                    task_count=len(cfg["task_definitions"]), selection=None, learning_rate=None,
                    training_steps=0, history_exposure=None, evaluation_batch=cfg["evaluation_batch"],
                    loss="native_training_loss",
                    native_loss_quantiles=list(cfg["native_loss_quantiles"]),
                    mase_quantile=0.5, wql_quantiles=[i / 10 for i in range(1, 10)],
                    mase_lag=cfg["seasonality"], gpu=torch.cuda.get_device_name(0))
    write_json(dest / "manifest.json", contract)
    if args.model == "chronos":
        adapter, engine = open_model(cfg)
    else:
        from gradient_cache import checkpoint_model
        adapter, engine = checkpoint_model(cfg, 0)
    if tuple(quantiles(adapter, cfg)) != tuple(cfg["native_loss_quantiles"]):
        raise ValueError("Model native quantile levels differ from the run contract")
    results = {}
    with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as indices:
        task_start = time.monotonic()
        for i, task in enumerate(cfg["task_definitions"], 1):
            code = f"{i:02d}"
            item_start = time.monotonic()
            with stage(logger, f"task-{code}"):
                history, test, scales, _ = read_task(task["definition"], cfg)
                rng = np.random.default_rng(cfg["eval_ref_seed"])
                ref = history.subset(np.sort(rng.choice(len(history), len(test), replace=False)))
                np.testing.assert_array_equal(ref.ids, indices[f"{code}_ref"])
                np.testing.assert_array_equal(test.ids, indices[f"{code}_test"])
                results[code] = {
                    "task": task["id"],
                    "ref": evaluate(adapter, engine, ref, scales, cfg, logger),
                    "tst": evaluate(adapter, engine, test, scales, cfg, logger),
                    "seconds": time.monotonic() - item_start,
                }
                write_json(dest / "per_task_metrics.json", results)
            logger.info("stage=progress tasks=%d/32 eta=%s", i,
                        format_duration((time.monotonic() - task_start) * (32 - i) / i))
    peak = torch.cuda.max_memory_allocated()
    write_json(dest / "manifest.json", dict(contract, elapsed_seconds=time.monotonic() - begun,
                                           peak_gpu_allocated_bytes=peak))
    complete(dest)
    logger.info("stage=summary elapsed=%s peak_gpu=%s output=%s",
                format_duration(time.monotonic() - begun), format_bytes(peak), dest)


if __name__ == "__main__":
    main()
