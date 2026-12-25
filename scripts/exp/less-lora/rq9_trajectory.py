"""Evaluate native Chronos loss along a resumable pure SGD trajectory."""
import numpy as np
import torch

from core import TrackedPool, complete, fine_tune, json, model, replace_or_check_json, stage, write_json
from rq8_warmup import LR, RANK, recipe
from sgd_sgd import WARMUP

POINTS = {"2A": (0, 1, 5, 10, 20, 50), "2B": (0, 1, 5, 10, 20, 50, 100, 200, 500)}
START = {"2A": 500, "2B": 0}


@torch.no_grad()
def native_loss(engine, pool, batch=8):
    engine.model.eval()
    total = 0.0
    for start in range(0, len(pool), batch):
        end = min(start + batch, len(pool))
        total += float(engine.training_loss(pool[np.arange(start, end)])) * (end - start)
    mean = total / len(pool)
    if not np.isfinite(mean):
        raise ValueError("Nonfinite native training loss")
    return mean


def trajectory(dest, source, rows, history, test, variant, seed, logger, *, scores=None, points=None):
    points = POINTS[variant] if points is None else tuple(points)
    if points[0] != 0 or tuple(sorted(set(points))) != points or len(points) < 2:
        raise ValueError("Invalid evaluation steps")
    if variant == "2A" and scores is None:
        raise ValueError("On-checkpoint probes require first-batch scores")
    dest.mkdir(parents=True, exist_ok=True)
    replace_or_check_json(dest / "contract.json", dict(
        variant=variant, start=START[variant], seed=seed, points=list(points),
        ids=source.ids[rows].tolist(), history_windows=len(history), test_windows=len(test)))
    if (dest / ".complete").exists():
        return json.loads((dest / "curve.json").read_text())
    _, engine = model(RANK, seed)
    snapshot = torch.load(WARMUP / f"ckpt-{START[variant]}.pt", map_location="cpu", weights_only=False)
    engine.model.load_state_dict(snapshot["model"], strict=True)
    del snapshot
    selected = source.subset(rows)
    rolling = dest / "rolling.pt"
    first = dest / "step-0.json"

    def evaluate(step):
        with stage(logger, f"native-loss/{step}"):
            mode = engine.model.training
            try:
                ref, tst = native_loss(engine, history), native_loss(engine, test)
            finally:
                engine.model.train(mode)
            record = dict(step=step, ref=ref, tst=tst, delta_ref=0.0, delta_tst=0.0)
            if step:
                initial = json.loads(first.read_text())
                record.update(delta_ref=ref - initial["ref"], delta_tst=tst - initial["tst"])
            if step == 1 and variant == "2A":
                indices = np.random.default_rng(seed).integers(0, len(rows), size=32)
                gradients = [parameter.grad.float().square().sum() for parameter in
                             engine.model.parameters() if parameter.grad is not None]
                if not gradients:
                    raise ValueError("Missing gradients for first SGD batch")
                record.update(first_batch_gradient_norm=float(torch.stack(gradients).sum().sqrt()),
                              first_batch_mean_score=np.mean(scores[indices], axis=0).tolist(),
                              first_batch_ids=source.ids[rows[indices]].tolist())
            write_json(dest / f"step-{step}.json", record)

    if not first.exists():
        evaluate(0)
    with stage(logger, f"loss-trajectory/{variant}"):
        fine_tune(engine, TrackedPool(selected), steps=points[-1], batch_size=32,
                  learning_rate=LR, seed=seed, recipe=recipe(points[-1], len(selected)),
                  pure_sgd=True, resume_path=rolling, checkpoint_steps=points[1:],
                  on_step=lambda step: evaluate(step) if step in points else None)
    curve = [json.loads((dest / f"step-{step}.json").read_text()) for step in points]
    write_json(dest / "curve.json", curve)
    complete(dest)
    rolling.unlink(missing_ok=True)
    return curve
