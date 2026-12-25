"""Run resumable pure SGD warmup to 6000 steps with every-200-step audits and fixed 4000/6000 checkpoints."""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from core import CONFIG, ROOT, TrackedPool, TrainingRecipe, complete, fine_tune, json
from core import logger_for, model, replace_or_check_json, source_data, stage, write_json
from gradients import make_probe
from rq89_protocol import warmup_audit
from sgd_sgd import setup_gpu

ROOT_DIR = ROOT / "outputs/less-lora-v0-sgd-longwarm"
RANK = 16
LR = 0.02
INTERVAL = 200
MAX_STEPS = 6000
KEEP_POINTS = (4000, 6000)


def recipe(steps, size):
    epochs = steps * 32 / size
    return TrainingRecipe(learning_rate=LR, batch_size=32, micro_batch_size=8,
                          epochs=epochs, schedule_epochs=epochs, weight_decay=0.0,
                          betas=tuple(CONFIG["betas"]), eps=CONFIG["eps"],
                          max_grad_norm=CONFIG["max_grad_norm"], warmup_ratio=0, min_lr_ratio=1)


def snapshot(engine, path):
    temporary = path.with_suffix(".partial")
    torch.save(dict(model=engine.model.state_dict(), step=0), temporary)
    temporary.replace(path)


def audit_probe(root, point, source, rows, batch):
    path = root / f"probe-{point}.npz"
    if not path.exists():
        probe = make_probe(root, point, RANK, LR, raw=True)
        sketches, norms = [], np.empty(len(rows), dtype=np.float32)
        for start in range(0, len(rows), batch):
            end = min(start + batch, len(rows))
            losses, projection = probe._batched_gradient_sketch(
                source[rows[start:end]], raw_norms=norms[start:end])
            if not np.isfinite(losses).all():
                raise ValueError("Nonfinite probe loss")
            sketches.append(projection)
        temporary = path.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez(stream, ids=source.ids[rows], sketches=np.concatenate(sketches), norms=norms)
        temporary.replace(path)
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], source.ids[rows])
        return data["sketches"], data["norms"]


def warmup(root, source, logger, *, steps=MAX_STEPS, interval=INTERVAL, count=1024, batch=8, keep_points=KEEP_POINTS):
    if steps < 2 * interval or steps % interval or not 0 < count <= len(source):
        raise ValueError("Invalid audit schedule")
    if not all(0 < p <= steps and p % interval == 0 for p in keep_points):
        keep_points = (steps - interval, steps)
    root.mkdir(parents=True, exist_ok=True)
    rolling = root / "rolling.pt"
    terminal = root / "terminal.json"
    seed = CONFIG["warmup_seed"]
    rows = np.sort(np.random.default_rng(0).choice(len(source), count, replace=False))
    replace_or_check_json(root / "contract.json", dict(
        steps=steps, interval=interval, rank=RANK, lr=LR, seed=seed,
        windows=len(source), keep_points=list(keep_points), probe_ids=source.ids[rows].tolist()))
    if terminal.exists():
        points = json.loads(terminal.read_text())["points"]
        for path in root.glob("ckpt-*.pt"):
            if int(path.stem.split("-")[-1]) not in points:
                path.unlink()
        rolling.unlink(missing_ok=True)
        rolling.with_suffix(".pt.tmp").unlink(missing_ok=True)
        complete(root)
        return points
    _, engine = model(RANK, seed)
    if not (root / "probe-0.npz").exists():
        snapshot(engine, root / "ckpt-0.pt")
    initial, initial_norms = audit_probe(root, 0, source, rows, batch)
    (root / "ckpt-0.pt").unlink(missing_ok=True)
    started = time.monotonic()

    def audit_step(point):
        if point % interval:
            return
        current_path = root / f"ckpt-{point}.pt"
        current_path.unlink(missing_ok=True)
        os.link(rolling.with_suffix(".pt.tmp"), current_path)
        with stage(logger, f"audit/{point}"):
            current, norms = audit_probe(root, point, source, rows, batch)
            previous, previous_norms = audit_probe(root, point - interval, source, rows, batch)
            record = warmup_audit(point, current, norms, initial, initial_norms,
                                  previous, previous_norms)
            write_json(root / f"audit-{point}.json", record)
        elapsed = time.monotonic() - started
        logger.info("stage=warmup step=%d/%d adjacent=%.5f initial=%.5f elapsed_seconds=%.1f",
                    point, steps, record["adjacent"]["mean"], record["initial"]["mean"], elapsed)
        if point not in keep_points:
            current_path.unlink(missing_ok=True)
        if point == steps:
            for p in keep_points:
                if not (root / f"ckpt-{p}.pt").is_file():
                    raise FileNotFoundError(root / f"ckpt-{p}.pt")
            write_json(terminal, dict(points=list(keep_points), stable=record["stable"]))

    with stage(logger, "long-warmup"):
        fine_tune(engine, TrackedPool(source), steps=steps, batch_size=32,
                  learning_rate=LR, seed=seed, recipe=recipe(steps, len(source)),
                  pure_sgd=True, on_step=audit_step, resume_path=rolling,
                  checkpoint_steps=range(interval, steps + 1, interval))
    if terminal.exists():
        return warmup(root, source, logger, steps=steps, interval=interval,
                      count=count, batch=batch, keep_points=keep_points)
    raise RuntimeError("Warmup finished without a terminal audit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    setup_gpu()
    source = source_data()
    logger = logger_for("rq8-warmup")
    if args.smoke:
        warmup(ROOT_DIR / "smoke/warmup", source.subset(np.arange(64)), logger,
               steps=2, interval=1, count=8, keep_points=(1, 2))
    else:
        warmup(ROOT_DIR / "s00-warmup-selfcos", source, logger)


if __name__ == "__main__":
    main()
