"""Development-history schedule calibration with online metrics.

This is NOT a replacement test table. Never use RAGE-vs-Random test gains to
select a schedule. The initial calibration uses only the unconditioned Random
selection and validation windows strictly preceding the formal exam.
The full-pool exploration entry optionally persists the latest optimizer state.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import os
import random
from pathlib import Path
import time

import numpy as np
import torch

from .students import STUDENTS, ENVIRONMENTS, adapter_engine, atomic_json
from .train_eval import evaluate, fine_tune


def validation_from_history(fragments, *, context_length=512, prediction_length=64, count=8,
                            gap_windows=0, seasonality=None):
    from .metrics import history_seasonal_scale, seasonality_for
    windows, entities, scales, boundaries = [], [], [], []
    for fragment in fragments:
        stop = len(fragment.data) - gap_windows * prediction_length
        values = fragment.data[:stop]
        first = len(values) - count * prediction_length - context_length
        if first < context_length + prediction_length:
            raise ValueError(f"Insufficient development history: {fragment.entity_id}")
        for start in range(first, len(values) - context_length, prediction_length):
            windows.append(values[start:start + context_length + prediction_length])
            entities.append(fragment.entity_id)
            scales.append(history_seasonal_scale(values[:start + context_length],
                                                   seasonality if seasonality is not None else seasonality_for(fragment.entity_id)))
        boundaries.append(dict(entity=fragment.entity_id, reference_stop_exclusive=first,
            validation_first_window=first, validation_first_target=first + context_length,
            validation_stop_exclusive=len(values)))
    return dict(test_windows=np.stack(windows), test_entities=entities,
                test_scales=np.asarray(scales), context_length=context_length), boundaries


def online_curve(engine, windows, *, base_state, learning_rate, seed, checkpoints,
                 batch_size, evaluate_fn, on_record=None, sampling_probabilities=None,
                 resume_path=None, observations_path=None, weight_decay=0.01,
                 training_options=None):
    """Keep one continuous optimizer; evaluation cannot consume training RNG."""
    observations_path = Path(observations_path) if observations_path is not None else None
    records = (json.loads(observations_path.read_text()) if observations_path is not None
               and observations_path.exists() else [])
    started = time.monotonic()
    eval_seconds = 0.
    step_epochs = {}
    for epoch, step in checkpoints:
        step_epochs.setdefault(step, []).append(epoch)
    device = torch.device(engine.device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []

    def observe(step):
        nonlocal eval_seconds
        if step not in step_epochs:
            return
        was_training = engine.model.training
        eval_started = time.monotonic()
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            with torch.random.fork_rng(devices=devices):
                metrics = evaluate_fn()
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
            engine.model.train(was_training)
        eval_seconds += time.monotonic() - eval_started
        for epoch in step_epochs[step]:
            record = dict(epoch=epoch, step=step, metrics=metrics,
                          sample_exposures=step * batch_size,
                          training_seconds=time.monotonic() - started - eval_seconds,
                          evaluation_seconds=eval_seconds)
            if hasattr(windows, "pool_n"):
                record["actual_epoch"] = step * batch_size / windows.pool_n
            records[:] = [previous for previous in records if previous["epoch"] != epoch]
            records.append(record)
            records.sort(key=lambda item: item["epoch"])
            if observations_path is not None:
                atomic_json(observations_path, records)
            if on_record:
                on_record(record)

    engine.model.load_state_dict(base_state)
    try:
        log = fine_tune(engine, windows, steps=max(step_epochs), batch_size=batch_size,
                        learning_rate=learning_rate, seed=seed, on_step=observe,
                        sampling_probabilities=sampling_probabilities,
                        resume_path=resume_path, checkpoint_steps=list(step_epochs),
                        weight_decay=weight_decay, training_options=training_options)
        return dict(curve=records, train=log, learning_rate=learning_rate, seed=seed,
                    checkpoint_policy=("online_metrics_and_latest_optimizer_state" if resume_path is not None
                                       else "online_metrics_only"), evaluation_seconds=eval_seconds)
    finally:
        engine.model.load_state_dict(base_state)
        engine.model.eval()


def build_student(student, model_path=None):
    if student in ("chronos-tiny", "chronos-base", "chronos-small"):
        from rage.engines import ChronosT5Config, ChronosT5Engine, DEFAULT_CHRONOS_T5_TINY, DEFAULT_CHRONOS_T5_SMALL, DEFAULT_CHRONOS_T5_BASE
        default = {"chronos-tiny": DEFAULT_CHRONOS_T5_TINY, "chronos-small": DEFAULT_CHRONOS_T5_SMALL, "chronos-base": DEFAULT_CHRONOS_T5_BASE}[student]
        return ChronosT5Engine(ChronosT5Config(context_length=512, prediction_length=64,
            model_path=model_path or default), device="cuda")
    adapter = _foundation_adapter(student, model_path)
    return adapter_engine(adapter, 512, 64)


def _foundation_adapter(student, model_path):
    # Foundation adapter honoring the pinned environment's HF cache.
    import subprocess
    from adapters.foundation import build_adapter
    adapter = build_adapter(student, device="cuda")
    if model_path:
        adapter.spec = replace(adapter.spec, model_id=model_path)
        return adapter
    environment = ENVIRONMENTS.get(student)
    if "/" in environment:
        prefix = [environment]
    else:
        import shutil
        conda = shutil.which("conda") or os.environ.get("CONDA_EXE")
        if conda is None:
            # Frozen envs may have no conda shim on PATH; fall back to the
            # per-model HF cache convention before the data disk finishes.
            fallback = Path("/root/autodl-tmp/hf-integration/hub") / adapter.spec.model_id
            if fallback.is_dir():
                adapter.spec = replace(adapter.spec, model_id=str(fallback))
            return adapter
        prefix = [conda, "run", "--no-capture-output", "-n", environment]
    result = subprocess.run(prefix + [
        "-c", "import json, os, sys; print(json.dumps([os.environ.get('HF_HUB_CACHE'), sys.executable]))"],
        capture_output=True, text=True, check=True)
    cache, executable = json.loads(result.stdout.strip().splitlines()[-1])
    if cache and Path(cache).is_dir():
        cache_root = Path(cache)
    else:
        env_root = Path(executable).resolve().parents[1]
        cache_root = env_root / "share" / "hf-integration" / "hub"
    if (cache_root / adapter.spec.model_id).is_dir():
        adapter.spec = replace(adapter.spec, model_id=str(cache_root / adapter.spec.model_id))
    return adapter
