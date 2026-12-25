"""Warmup snapshots and projected gradient assets for the P0 pressure test."""

import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from common import ASSETS, BASELINE, EXPERIMENT, ROOT, WARMUP, complete, output_path, task_data, write_json
from run import TrackedPool, TrainingRecipe, fine_tune, format_duration, open_model, read_source, run_workers
from run_p0_rr_cosine_overlap import timestamp
from run_route_a import logger_for, project_path, random_rows, task_dir
from gradient.new_foundation import ChronosFamilyGradientEngine

BATCH = "p0-fullgrad-pressure"
OUTPUT = output_path(EXPERIMENT, ROOT / "outputs" / EXPERIMENT / BATCH)
STEPS = (25, 50, 75, 100)
CHUNK = 2048
SAMPLE = OUTPUT / "shortlist.npy"


def choose_tasks(items):
    result = []
    for suite in ("time", "fev"):
        ordered = sorted((item for item in items if item["definition"]["benchmark"] == suite),
                         key=lambda item: (item["history"], item["id"]))
        for index, group in enumerate(np.array_split(np.array(ordered, dtype=object), 3)):
            double = index in ((0, 2) if suite == "time" else (1,))
            quantiles = (1 / 3, 2 / 3) if double else (0.5,)
            result.extend(group[math.floor(q * (len(group) - 1) + 0.5)] for q in quantiles)
    if len({item["id"] for item in result}) != 9:
        raise ValueError("Invalid stratified task subset")
    return result


def shortlist(source):
    controls = np.unique(np.concatenate([random_rows(source, 1, seed) for seed in (0, 1, 2)]))
    others = np.setdiff1d(np.arange(len(source)), controls, assume_unique=True)
    extra = np.random.default_rng(0).choice(others, len(source) // 10 - len(controls), replace=False)
    rows = np.sort(np.concatenate((controls, extra)))
    if SAMPLE.exists():
        if not np.array_equal(rows, np.load(SAMPLE, allow_pickle=False)):
            raise ValueError("Frozen shortlist differs")
    else:
        np.save(SAMPLE, rows, allow_pickle=False)
    return rows


def warmup(source, config, logger):
    directory = OUTPUT / "warmup"
    directory.mkdir(exist_ok=True)
    if (directory / ".complete").is_file():
        return
    if (config["warmup_steps"], config["warmup_seed"]) != (100, 0):
        raise ValueError("Unexpected original warmup")
    _, engine = open_model(config)
    tracker = TrackedPool(source)
    steps = config["warmup_steps"]
    exposures = steps * config["batch_size"] / len(tracker)
    recipe = TrainingRecipe(
        learning_rate=config["learning_rate"], batch_size=config["batch_size"],
        micro_batch_size=config["micro_batch_size"], epochs=exposures, schedule_epochs=exposures,
        weight_decay=config["weight_decay"], eps=config["eps"], betas=tuple(config["betas"]),
        max_grad_norm=config["max_grad_norm"], warmup_ratio=0, min_lr_ratio=1)
    scratch = directory / "rolling.pt"

    def save(step):
        if step in STEPS:
            pending = scratch.with_suffix(".pt.tmp")
            if not pending.is_file():
                raise ValueError("Missing durable optimizer state")
            shutil.copyfile(pending, directory / f"step-{step:03d}.partial")
            (directory / f"step-{step:03d}.partial").replace(directory / f"step-{step:03d}.pt")
            logger.info("stage=warmup checkpoint=%d/%d", step, steps)

    result = fine_tune(engine, tracker, steps=steps, batch_size=config["batch_size"],
                       learning_rate=recipe.learning_rate, seed=config["warmup_seed"], recipe=recipe,
                       schedule_total_steps=steps, on_step=save, resume_path=scratch, checkpoint_steps=STEPS)
    if result["steps"] != steps or not all((directory / f"step-{step:03d}.pt").is_file() for step in STEPS):
        raise ValueError("The warmup did not preserve the four checkpoints")
    from safetensors.torch import load_file

    original = load_file(WARMUP / "model.safetensors", device="cpu")
    current = engine.model.state_dict()
    if set(original) != set(current):
        raise ValueError("Warmup model key space differs")
    equal_values = sum(int((p.cpu() == original[k]).sum()) for k, p in current.items())
    total_values = sum(p.numel() for p in current.values())
    result.update(original_final_equal_fraction=equal_values / total_values)
    write_json(directory / "training.json", result)
    logger.info("stage=warmup original_final_equal_fraction=%.7f", equal_values / total_values)
    complete(directory)


class AdamContribution:
    """Compute the bias-corrected one-observation update minus its zero-input value."""

    def __init__(self, probe, state, step, config):
        self.beta1, self.beta2 = config["betas"]
        self.bias1 = 1 - self.beta1 ** (step + 1)
        self.bias2 = 1 - self.beta2 ** (step + 1)
        self.eps = config["eps"]
        params = state["param_groups"][0]["params"]
        if len(state["param_groups"]) != 1 or len(params) != len(probe.parameters):
            raise ValueError("Adam state parameter order differs from the gradient probe")
        self.terms = []
        for identity, parameter in zip(params, probe.parameters):
            moments = state["state"].get(identity)
            if moments is None:
                first = second = torch.zeros(parameter.numel(), dtype=torch.float32, device=probe.device)
            else:
                if int(moments["step"]) != step or moments["exp_avg"].shape != parameter.shape:
                    raise ValueError("Adam checkpoint step or parameter shape differs")
                first = moments["exp_avg"].to(device=probe.device, dtype=torch.float32).flatten()
                second = moments["exp_avg_sq"].to(device=probe.device, dtype=torch.float32).flatten()
            first = first * (self.beta1 / self.bias1)
            second = second * (self.beta2 / self.bias2)
            baseline = first / (second.sqrt() + self.eps)
            self.terms.append((first, second, baseline))

    def __call__(self, index, gradient):
        first, second, baseline = self.terms[index]
        gradient = gradient.float()
        numerator = torch.add(first, gradient, alpha=(1 - self.beta1) / self.bias1)
        variance = torch.addcmul(second, gradient, gradient, value=(1 - self.beta2) / self.bias2)
        return numerator.div_(variance.sqrt_().add_(self.eps)).sub_(baseline)


def build_probe(config, step):
    path = OUTPUT / "warmup" / f"step-{step:03d}.pt"
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    _, engine = open_model(config)
    engine.model.load_state_dict(snapshot["model"], strict=True)
    probe = ChronosFamilyGradientEngine(engine, model_key=str(path),
                                      projection_dimension=config["projection_dimension"],
                                      projection_seed=config["projection_seed"])
    contribution = AdamContribution(probe, snapshot["optimizer"], step, config)
    return probe, contribution


def cache_block(dest, pool, indices, probe, transform, config):
    norms = np.empty(len(indices), dtype=np.float32)
    values = np.empty((len(indices), config["projection_dimension"]), dtype=np.float32)
    width = config["gradient_batch"]
    for start in range(0, len(indices), width):
        end = min(start + width, len(indices))
        _, projected = probe._batched_gradient_sketch(
            pool[indices[start:end]], raw_norms=norms[start:end], project_gradient=transform)
        values[start:end] = projected
    if not np.isfinite(norms).all() or not np.isfinite(values).all():
        raise ValueError(f"Nonfinite gradient block: {dest}")
    with dest.with_suffix(".partial").open("wb") as stream:
        np.savez(stream, norms=norms, sketches=values, ids=pool.ids[indices])
    dest.with_suffix(".partial").replace(dest)


def gradient_worker(config, items, jobs, cursor, completed, rank, heartbeat):
    torch.set_num_threads(1)
    logger = logger_for(f"gradient-{rank:02d}", heartbeat, BATCH)
    source, _ = read_source(project_path(config["source"]), config)
    rows = np.load(SAMPLE, allow_pickle=False)
    shortlist_pool = source.subset(rows)
    step_loaded = None
    worker_started = time.monotonic()
    while True:
        with cursor.get_lock():
            index = cursor.value
            if index >= len(jobs):
                return
            cursor.value += 1
        step, task, start, end, dest = jobs[index]
        if step != step_loaded:
            if step_loaded is not None:
                del probe, transform
                torch.cuda.empty_cache()
            probe, transform = build_probe(config, step)
            step_loaded = step
        started = time.monotonic()
        pool = shortlist_pool
        project = transform
        if task is not None:
            pool, _, _, _ = task_data(items[task], config, history_only=True)
            project = None
        cache_block(Path(dest), pool, np.arange(start, end), probe, project, config)
        elapsed = time.monotonic() - started
        with completed.get_lock():
            completed.value += 1
            done = completed.value
        eta = (time.monotonic() - worker_started) * (len(jobs) - done) / done
        logger.info("stage=gradient step=%d group=%s rows=%d:%d elapsed=%s blocks=%d/%d eta=%s",
                    step, task, start, end, format_duration(elapsed), done, len(jobs), format_duration(eta))


def create_jobs(items, n_source):
    jobs = []
    for step in STEPS:
        root = OUTPUT / "gradients" / f"step-{step:03d}"
        groups = [(None, "source", n_source)] + [
            (index, task_dir(item).name, item["history"]) for index, item in enumerate(items)]
        for task, name, size in groups:
            directory = root / name
            directory.mkdir(parents=True, exist_ok=True)
            jobs.extend((step, task, start, min(start + CHUNK, size), str(directory / f"{start:06d}.npz"))
                        for start in range(0, size, CHUNK))
    return jobs


def gradient_assets(config, items, rows, args, logger):
    import multiprocessing as mp

    jobs = create_jobs(items, len(rows))
    started = time.monotonic()
    for workers in (args.gradient_workers, max(1, args.gradient_workers // 2)):
        pending = [job for job in jobs if not Path(job[-1]).is_file()]
        if not pending:
            break
        cursor = mp.get_context("spawn").Value("i", 0)
        completed = mp.get_context("spawn").Value("i", 0)
        logger.info("stage=gradient jobs=%d/%d workers=%d", len(pending), len(jobs), workers)
        try:
            run_workers(gradient_worker, [(config, items, pending, cursor, completed, rank, args.heartbeat_seconds)
                                          for rank in range(min(workers, len(pending)))])
        except RuntimeError:
            logger.exception("stage=gradient worker failure")
        else:
            break
    if not all(Path(job[-1]).is_file() for job in jobs):
        raise ValueError("Incomplete gradient archive after retry")
    write_json(OUTPUT / "gradients" / "summary.json", dict(
        finished_at=timestamp(), elapsed_seconds=time.monotonic() - started, blocks=len(jobs)))
    complete(OUTPUT / "gradients")
