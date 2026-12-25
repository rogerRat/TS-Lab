"""Prepare raw reference gradients and audit the candidate sign convention."""
from itertools import product
import multiprocessing as mp
import time

import numpy as np
import torch

from core import ARCHIVE, CONFIG, OPTIONS, OUT, TASKS, complete, format_duration, logger_for
from core import run_workers, stage, task_data, write_json
from gradients import AdamDirection, make_probe
from memory_track import cuda_memory_record
from raw_linear_audit import save_npz


def sign_check(source, checkpoints, chosen):
    # A zero-moment Adam step on a gradient must have a negative directional derivative.
    parameter = torch.zeros(4, device="cuda")
    optimizer = {"param_groups": [{"params": [0], "betas": (0.9, 0.999), "eps": 1e-8}],
                 "state": {}}
    transform = AdamDirection([parameter], optimizer, 0, chosen["learning_rate"])
    gradient = torch.tensor([[1., -2., 3., -4.]], device="cuda")
    transform.start_batch()
    displacement = transform(0, gradient)
    assert float((gradient * -displacement).sum()) > 0
    assert float((gradient * displacement).sum()) < 0
    assert float((gradient * gradient).sum()) > 0

    samples = []
    for checkpoint in checkpoints:
        probe, transform = make_probe(ARCHIVE / "s00-warmup-selfcos", checkpoint,
                                      chosen["rank"], chosen["learning_rate"])
        cache = ARCHIVE / f"s01-grad-cache/ckpt-{checkpoint}/source/00000000.npz"
        rows = np.arange(CONFIG["gradient_batch"])
        windows = source[rows]
        _, raw = probe._batched_gradient_sketch(windows)
        transform.start_batch()
        _, actual_delta = probe._batched_gradient_sketch(windows, project_gradient=transform)
        with np.load(cache, allow_pickle=False) as block:
            np.testing.assert_array_equal(block["ids"][rows], source.ids[rows])
            cached = block["sketches"][rows]
            relative_error = float(np.linalg.norm(actual_delta - cached) / np.linalg.norm(cached))
            if not relative_error < 0.02:
                raise ValueError(f"Candidate sign or projection differs for checkpoint {checkpoint}")
            scores = -np.einsum("ij,ij->i", raw, cached)
        # This regression fixture has positive alignment on every same-window pair.
        if not np.all(scores > 0):
            raise ValueError(f"No positive same-window alignment at checkpoint {checkpoint}")
        samples.append(dict(checkpoint=checkpoint, relative_cache_error=relative_error,
                            same_window_descent_scores=scores.tolist()))
        del probe, transform
    write_json(OUT / "sign-check.json", dict(status="passed", candidate="negative_cached_displacement",
                                           reference="raw_loss_gradient", checkpoints=samples))


def reference_worker(jobs, chosen, cursor, done, total, worker):
    torch.set_num_threads(1)
    logger = logger_for(f"sgd-ref-{worker}")
    previous, probe = None, None
    started = time.monotonic()
    trace = OUT / "process-resources" / f"sgd-reference-{time.time_ns()}" / f"worker-{worker}"
    with cuda_memory_record(trace, logger):
        while True:
            with cursor.get_lock():
                i = cursor.value
                cursor.value += 1
            if i >= len(jobs):
                return
            checkpoint, code = jobs[i]
            if previous != checkpoint:
                probe = None
                probe = make_probe(ARCHIVE / "s00-warmup-selfcos", checkpoint,
                                   chosen["rank"], chosen["learning_rate"], raw=True)
                previous = checkpoint
            history, test, _, _ = task_data(code)
            cache = OUT / f"s01-grad-cache/ckpt-{checkpoint}" / code
            for label, pool in (("hist", history), ("tst", test)):
                target = cache / f"{label}.npz"
                with stage(logger, f"reference/{checkpoint}/{code}/{label}"):
                    if target.is_file():
                        with np.load(target, allow_pickle=False) as data:
                            np.testing.assert_array_equal(data["ids"], pool.ids)
                            if data["method"].item() != "sgd":
                                raise ValueError(f"Invalid raw gradient artifact: {target}")
                    else:
                        raw_norms = np.empty(len(pool), dtype=np.float32)
                        sketches = np.empty((len(pool), CONFIG["projection_dimension"]), dtype=np.float32)
                        batch = CONFIG["gradient_batch"]
                        for start in range(0, len(pool), batch):
                            stop = min(start + batch, len(pool))
                            indices = np.arange(start, stop)
                            loss, sketches[start:stop] = probe._batched_gradient_sketch(
                                pool[indices], raw_norms=raw_norms[start:stop])
                            if not np.isfinite(loss).all():
                                raise ValueError(f"Nonfinite loss in {target}")
                        if not np.isfinite(sketches).all() or not np.isfinite(raw_norms).all():
                            raise ValueError(f"Nonfinite raw gradient in {target}")
                        save_npz(target, ids=pool.ids, sketches=sketches, gradient_norm=raw_norms,
                                 method="sgd")
                with done.get_lock():
                    done.value += len(pool)
                    count = done.value
                eta = (time.monotonic() - started) * (total - count) / count
                logger.info("stage=reference-progress windows=%d/%d eta=%s", count, total,
                            format_duration(eta))


def cache_references(checkpoints, chosen):
    root = OUT / "s01-grad-cache"
    if (root / ".complete").is_file():
        return
    context = mp.get_context("spawn")
    jobs = list(product(checkpoints, TASKS))
    total = len(checkpoints) * sum(row["history"] + row["test"] for row in TASKS.values())
    cursor, done = context.Value("i", 0), context.Value("i", 0)
    run_workers(reference_worker, [(jobs, chosen, cursor, done, total, worker)
                                   for worker in range(OPTIONS["gradient_workers"])])
    if done.value != total:
        raise ValueError("Reference cache is incomplete")
    write_json(root / "manifest.json", dict(method="sgd", checkpoints=list(checkpoints), tasks=list(TASKS),
                                          total_windows=total))
    complete(root)
