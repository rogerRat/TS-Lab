"""Compute checkpoint-specific Chronos native-loss CountSketch shards in parallel."""
import argparse
import fcntl
import json
import time

import numpy as np
import torch

from chronos_audit import gradient_probe, model
from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, save_indices, source_data
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from model_protocol import MOIRAI, MOIRAI_CACHE, MOIRAI_WARMUP, add_model_argument, config_for, quantiles
from scripts.tools.exp_runtime.run import complete, replace_or_check_json, stage, write_json
from runtime.worker_pool import run_workers


BATCH = "gbds1225-rq1-1/chronos-gradient-cache-v1"
WARMUP = "gbds1225-rq1-1/chronos-sgd-warmup-v1"
ROWS = 4096


def checkpoint_model(cfg, point):
    adapter, engine = model(cfg, dtype=torch.bfloat16)
    for parameter in engine.model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    path = destination(MOIRAI_WARMUP if cfg["model"] == MOIRAI else WARMUP) / f"ckpt-{point}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["step"] != point:
        raise ValueError(f"Mismatched checkpoint: {path}")
    engine.model.load_state_dict(saved["model"], strict=True)
    engine.model.eval()
    return adapter, engine


def sketch(probe, pool, rows, batch_size):
    count = len(rows)
    dim = probe.config.projection_dimension
    sketches = np.empty((count, dim), dtype=np.uint16)
    norms = np.empty(count, dtype=np.float32)
    losses = np.empty(count, dtype=np.float32)
    for first in range(0, count, batch_size):
        last = min(first + batch_size, count)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, vector = probe._batched_gradient_sketch(pool[rows[first:last]],
                                                          raw_norms=norms[first:last])
        if not np.isfinite(vector).all() or not np.isfinite(loss).all():
            raise ValueError("Nonfinite native gradient sketch")
        sketches[first:last] = torch.from_numpy(vector).to(torch.bfloat16).view(torch.uint16).numpy()
        losses[first:last] = loss
    if not np.isfinite(norms).all():
        raise ValueError("Nonfinite LoRA gradient norm")
    return dict(ids=pool.ids[rows], sketches_bf16=sketches, raw_norm=norms, loss=losses)


def worker(cfg, dest, point, lane, lanes, scope):
    torch.set_num_threads(1)
    logger = configure_logger(f"cache-ckpt-{point}-lane-{lane}", PROJECT, f"cache-{point}-{lane}",
                              "setup", script_stage_format=True)
    folder = dest / f"ckpt-{point}"
    adapter, engine = checkpoint_model(cfg, point)
    if quantiles(adapter, cfg) != cfg["native_loss_quantiles"]:
        raise ValueError("Checkpoint native loss contract differs")
    probe = gradient_probe(engine, cfg)
    begun = time.monotonic()
    finished = 0
    if scope != "source":
        with stage(logger, "history-and-test"):
            with np.load(destination(DATA_BATCH) / "task_window_ids.npz", allow_pickle=False) as ids:
                for i in range(lane, len(cfg["task_definitions"]), lanes):
                    task = cfg["task_definitions"][i]
                    code = f"{i+1:02d}"
                    history, test, _, _ = read_task(task["definition"], cfg)
                    for domain, pool in (("history", history), ("test", test)):
                        np.testing.assert_array_equal(pool.ids, ids[f"{code}_{domain}"])
                        target = folder / domain / f"{code}.npz"
                        if not target.is_file():
                            arrays = sketch(probe, pool, np.arange(len(pool)), cfg["gradient_batch"])
                            save_indices(target, **arrays)
                            finished += len(pool)
                        logger.info("stage=%s task=%s rows=%d new_rows=%d", domain, code,
                                    len(pool), finished)
    if scope != "reference":
        with stage(logger, "source"):
            source, _, _ = source_data(cfg)
            with np.load(destination(DATA_BATCH) / "source_window_ids.npz", allow_pickle=False) as ids:
                np.testing.assert_array_equal(source.ids, ids["ids"])
            indices = list(range(0, len(source), ROWS))[lane::lanes]
            waiting = [n for n in indices if not (folder / "source" / f"{n:08d}.npz").is_file()]
            start = time.monotonic()
            windows_done = 0
            for i, first in enumerate(waiting, 1):
                rows = np.arange(first, min(first + ROWS, len(source)))
                arrays = sketch(probe, source, rows, cfg["gradient_batch"])
                save_indices(folder / "source" / f"{first:08d}.npz", **arrays)
                windows_done += len(rows)
                logger.info("stage=source shards=%d/%d lane_new_windows=%d eta=%s",
                            len(indices) - len(waiting) + i, len(indices), windows_done,
                            format_duration((time.monotonic() - start) * (len(waiting) - i) / i))
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - begun), folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, nargs="+", default=[100, 500])
    parser.add_argument("--lanes-per-point", type=int, default=1)
    parser.add_argument("--scope", choices=["both", "source", "reference"], default="both")
    add_model_argument(parser)
    args = parser.parse_args()
    cfg = config_for(args.model)
    if args.lanes_per_point <= 0 or not set(args.points).issubset(cfg["warmup_checkpoints"]):
        parser.error("Invalid checkpoint points or lane count")
    batch = BATCH if args.model == "chronos" else MOIRAI_CACHE
    warmup = WARMUP if args.model == "chronos" else MOIRAI_WARMUP
    dest = destination(batch)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-gradient-cache", PROJECT, "gradient-cache", "setup",
                              script_stage_format=True)
    start = time.monotonic()
    logger.info("stage=config points=%s lanes=%d gradient_batch=%d scope=%s output=%s",
                args.points, args.lanes_per_point, cfg["gradient_batch"], args.scope, dest)
    source = json.loads((destination(DATA_BATCH) / "manifest.json").read_text())["source"]["eligible"]
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replace_or_check_json(dest / "manifest.json", dict(
            batch=batch, data_batch=DATA_BATCH, warmup_batch=warmup, model_revision=cfg["model_revision"],
            native_loss="chronos2_train" if args.model == "chronos" else "moirai2_train", representation="raw_sgd_gradient",
            precision="bf16_autocast_with_fp32_lora_parameters", storage="uint16_bf16_bits",
            projection=cfg["projection_dimension"], projection_seed=cfg["projection_seed"],
            shard_rows=ROWS, source_windows=source, task_count=len(cfg["task_definitions"])))
        for point in args.points:
            folder = dest / f"ckpt-{point}"
            for part in ("source", "history", "test"):
                (folder / part).mkdir(parents=True, exist_ok=True)
        run_workers(worker, [(cfg, dest, point, lane, args.lanes_per_point, args.scope)
                             for point in args.points for lane in range(args.lanes_per_point)])
        for point in args.points:
            base = dest / f"ckpt-{point}"
            present = (all((base / "source" / f"{n:08d}.npz").is_file()
                           for n in range(0, source, ROWS))
                       and all((base / part / f"{i+1:02d}.npz").is_file()
                               for part in ("history", "test")
                               for i in range(len(cfg["task_definitions"]))))
            if present:
                complete(base)
        if all((dest / f"ckpt-{point}" / ".complete").is_file() for point in (100, 500)):
            complete(dest)
        write_json(dest / "last_dispatch.json", vars(args))
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - start), dest)


if __name__ == "__main__":
    main()
