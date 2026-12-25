"""Warmup, optimizer-aware gradient projection, and sharded caches."""
from itertools import pairwise
import multiprocessing as mp
import time

import numpy as np
import torch

from core import (
    CONFIG, OPTIONS, complete, fit, format_duration, logger_for, model, run_workers,
    stage, task_data, write_json,
)
from gradient.new_foundation import ChronosFamilyGradientEngine
from scoring import unit_rows


class AdamDirection:
    """Bias-corrected adaptive parameter displacement from one window."""

    def __init__(self, parameters, optimizer, step, lr):
        group, = optimizer["param_groups"]
        identities = group["params"]
        if len(identities) != len(parameters):
            raise ValueError("Optimizer and probe parameter counts differ")
        self.beta1, self.beta2 = group["betas"]
        self.bias1 = 1 - self.beta1 ** (step + 1)
        self.bias2 = 1 - self.beta2 ** (step + 1)
        self.eps = group["eps"]
        self.lr = lr
        self.moments = []
        for identity, parameter in zip(identities, parameters):
            if step == 0:
                first = second = torch.zeros(parameter.numel(), device=parameter.device)
            else:
                state = optimizer["state"][identity]
                if int(state["step"]) != step or state["exp_avg"].shape != parameter.shape:
                    raise ValueError("Optimizer and probe parameter order or step differ")
                first = state["exp_avg"].to(device=parameter.device, dtype=torch.float32).flatten()
                second = state["exp_avg_sq"].to(device=parameter.device, dtype=torch.float32).flatten()
            self.moments.append((first * (self.beta1 / self.bias1),
                                 second * (self.beta2 / self.bias2)))

    def __call__(self, index, gradient):
        first, second = self.moments[index]
        gradient = gradient.float()
        numerator = torch.add(first, gradient, alpha=(1 - self.beta1) / self.bias1)
        variance = torch.addcmul(second, gradient, gradient, value=(1 - self.beta2) / self.bias2)
        if self.squared is None:
            self.squared = torch.zeros(len(gradient), device=gradient.device)
        if index <= self.last_index:
            self.completed.append(self.squared)
            self.squared = torch.zeros(len(gradient), device=gradient.device)
        self.last_index = index
        update = numerator.div_(variance.sqrt_().add_(self.eps)).mul_(-self.lr)
        self.squared.add_(torch.linalg.vector_norm(update, dim=1).square())
        return update

    def start_batch(self):
        self.completed = []
        self.last_index = -1
        self.squared = None

    def norms(self):
        return torch.cat([*self.completed, self.squared]).sqrt().cpu().numpy()


def make_probe(path, step, rank, lr, *, raw=False):
    # Trusted optimizer snapshots contain NumPy RNG state for training resume.
    snapshot = torch.load(path / f"ckpt-{step}.pt", map_location="cpu", weights_only=False)
    if snapshot["step"] != step:
        raise ValueError("Warmup snapshot has a mismatched step")
    _, engine = model(rank, CONFIG["warmup_seed"])
    engine.model.load_state_dict(snapshot["model"], strict=True)
    probe = ChronosFamilyGradientEngine(
        engine, model_key=str(path), projection_dimension=CONFIG["projection_dimension"],
        projection_seed=CONFIG["projection_seed"], normalized_loss=True)
    if raw:
        return probe
    return probe, AdamDirection(probe.parameters, snapshot["optimizer"], step, lr)


def cache_block(dest, pool, rows, probe, transform):
    if dest.exists():
        with np.load(dest, allow_pickle=False) as saved:
            if not np.array_equal(saved["ids"], pool.ids[rows]):
                raise ValueError(f"Cached window IDs changed: {dest}")
        return
    gradient_norm = np.empty(len(rows), dtype=np.float32)
    update_norm = np.empty(len(rows), dtype=np.float32)
    sketches = np.empty((len(rows), CONFIG["projection_dimension"]), dtype=np.float32)
    batch = CONFIG["gradient_batch"]
    for start in range(0, len(rows), batch):
        end = min(start + batch, len(rows))
        transform.start_batch()
        loss, sketches[start:end] = probe._batched_gradient_sketch(
            pool[rows[start:end]], raw_norms=gradient_norm[start:end], project_gradient=transform)
        update_norm[start:end] = transform.norms()
        if not np.isfinite(loss).all():
            raise ValueError(f"Nonfinite window loss in {dest}")
    if not all(np.isfinite(array).all() for array in (gradient_norm, update_norm, sketches)):
        raise ValueError(f"Nonfinite gradient cache in {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez(stream, ids=pool.ids[rows], sketches=sketches, update_norm=update_norm,
                 gradient_norm=gradient_norm)
    partial.replace(dest)


def warmup(root, source, chosen, logger, *, pilot=False):
    dest = root / "s00-warmup-selfcos"
    checkpoints = (0, 1, 2, 3) if pilot else tuple(OPTIONS["checkpoints"])
    with stage(logger, "warmup"):
        fit(source, dest, chosen["rank"], chosen["learning_rate"], CONFIG["warmup_seed"],
            logger, steps=checkpoints[-1], warmup_steps=checkpoints)
    if (dest / "selfcos.json").exists():
        return checkpoints
    with stage(logger, "warmup-selfcos"):
        count = min(len(source), 16 if pilot else OPTIONS["selfcos_windows"])
        rows = np.sort(np.random.default_rng(0).choice(len(source), count, replace=False))
        reports = {}
        for step in checkpoints:
            probe, transform = make_probe(dest, step, chosen["rank"], chosen["learning_rate"])
            cache_block(dest / f"sample-ckpt-{step}.npz", source, rows, probe, transform)
            del probe, transform
        for left, right in pairwise(checkpoints):
            with np.load(dest / f"sample-ckpt-{left}.npz") as lhs, np.load(
                    dest / f"sample-ckpt-{right}.npz") as rhs:
                x, x_valid = unit_rows(lhs["sketches"])
                y, y_valid = unit_rows(rhs["sketches"])
            valid = x_valid & y_valid
            cosine = np.clip(np.einsum("ij,ij->i", x[valid], y[valid]), -1, 1)
            if not len(cosine):
                raise ValueError("No valid same-window cosine pairs")
            reports[f"{left}-{right}"] = dict(pairs=int(valid.sum()), mean=float(cosine.mean()),
                                               p05=float(np.quantile(cosine, .05)),
                                               median=float(np.median(cosine)),
                                               p95=float(np.quantile(cosine, .95)))
        write_json(dest / "selfcos.json", dict(sample_windows=count, comparisons=reports))
        (dest / ".audit-complete").touch()
    return checkpoints


def cache_tasks(root, source, tasks, checkpoint, chosen, workers, logger):
    dest = root / "s01-grad-cache" / f"ckpt-{checkpoint}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".complete").exists():
        return
    step = CONFIG["shard_rows"]
    jobs = [("source", "", start, min(start + step, len(source)))
            for start in range(0, len(source), step)]
    jobs.extend(("reference", code, 0, 0) for code in tasks)
    expected = len(source) + sum(tasks[code]["history"] + tasks[code]["test"] for code in tasks)
    context = mp.get_context("spawn")
    cursor = context.Value("i", 0)
    finished = context.Value("i", 0)
    with stage(logger, f"cache-ckpt-{checkpoint}"):
        run_workers(cache_worker, [(root, len(source), checkpoint, chosen, jobs, cursor, finished,
                                   expected, index) for index in range(min(workers, len(jobs)))])
    if finished.value != expected:
        raise ValueError("Cache worker count differs from frozen window census")
    write_json(dest / "manifest.json", dict(checkpoint=checkpoint, total_windows=expected,
                                            source_windows=len(source), tasks=list(tasks), **chosen))
    complete(dest)


def cache_worker(root, source_count, checkpoint, chosen, jobs, cursor, finished, expected, index):
    from core import source_data
    torch.set_num_threads(1)
    logger = logger_for(f"cache-{checkpoint}-{index}")
    probe, transform = make_probe(root / "s00-warmup-selfcos", checkpoint,
                                  chosen["rank"], chosen["learning_rate"])
    source = source_data()
    if source_count != len(source):
        rows = np.sort(np.random.default_rng(0).choice(len(source), source_count, replace=False))
        source = source.subset(rows)
    dest = root / "s01-grad-cache" / f"ckpt-{checkpoint}"
    started = time.monotonic()
    while True:
        with cursor.get_lock():
            position = cursor.value
            if position == len(jobs):
                return
            cursor.value += 1
        group, code, start, stop = jobs[position]
        if group == "source":
            cache_block(dest / group / f"{start:08d}.npz", source, np.arange(start, stop), probe, transform)
            size = stop - start
        else:
            history, test, _, _ = task_data(code)
            for name, pool in (("hist", history), ("tst", test)):
                cache_block(dest / code / f"{name}.npz", pool, np.arange(len(pool)), probe, transform)
            size = len(history) + len(test)
        with finished.get_lock():
            finished.value += size
            done = finished.value
        eta = (time.monotonic() - started) * (expected - done) / done
        logger.info("stage=cache windows=%d/%d eta=%s group=%s task=%s", done, expected,
                    format_duration(eta), group, code)

