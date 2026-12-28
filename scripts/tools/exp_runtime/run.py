"""Run the LEAD v0 TIME gradient-alignment experiment on one CUDA device."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from dataclasses import replace
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import signal
from importlib.metadata import version
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from configs.logger import configure_logger, format_duration
from configs.paths import config_file, output_path, project_path
from adapters.foundation import build_adapter
from adapters.foundation.eval.common import predict_quantiles
from gradient.new_foundation import ChronosFamilyGradientEngine
from gbds.experiments.students import adapter_engine
from gbds.experiments.resampling import FixedSubsetWindows
from gbds.experiments.train_eval import TrainingRecipe, fine_tune

from .data import CombinedPool, read_source, read_time
from .scoring import linear_top_rows, ranked_prefix, round_robin, unit_rows


COMBINED_ARMS = ("reft+hist-slct", "reft+tst-slct")
TRAINING_ARMS = ("rand", "full", "hist-slct", "tst-slct", "reft", "tstt", *COMBINED_ARMS)
ARMS = (*TRAINING_ARMS, "zero-shot")
COMPARISONS = (("hist-slct", "rand"), ("tst-slct", "hist-slct"), ("tst-slct", "rand"),
               ("reft+hist-slct", "hist-slct"), ("reft+hist-slct", "reft"),
               ("reft+tst-slct", "tst-slct"), ("reft+tst-slct", "reft"))


def write_json(path, payload):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    pending.replace(path)


def complete(path):
    (path / ".complete").write_text("complete\n", encoding="ascii")


@contextmanager
def stage(logger, name):
    started = time.monotonic()
    logger.info("stage=start name=%s", name)
    try:
        yield
    finally:
        logger.info("stage=end name=%s elapsed=%s", name, format_duration(time.monotonic() - started))


def open_model(config, checkpoint=None, *, device="cuda"):
    adapter = build_adapter(config["model"], device=device)
    if adapter.spec.revision != config["model_revision"]:
        raise ValueError("Unexpected Chronos-2 public revision")
    if checkpoint is None:
        base = ROOT / "cache/pretrained_models/huggingface/models--autogluon--chronos-2-small"
        checkpoint = base / "snapshots" / config["model_revision"]
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    adapter.spec = replace(adapter.spec, model_id=str(checkpoint))
    engine = adapter_engine(adapter, config["context"], config["horizon"])
    engine.model.to(dtype=torch.bfloat16)
    if sum(parameter.numel() for parameter in engine.model.parameters()) != 27934624:
        raise ValueError("Unexpected Chronos-2 Small parameter count")
    engine.model.eval()
    return adapter, engine


class TrackedPool(FixedSubsetWindows):
    def __init__(self, pool, history_batch_size=None):
        if history_batch_size is not None and not isinstance(pool, CombinedPool):
            raise ValueError("Fixed history sampling requires a combined pool")
        self.pool = pool
        self.history_batch_size = history_batch_size
        self.seen = np.zeros(len(pool), dtype=bool)
        self.component_draws = dict(history=0, selected_source=0)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, rows):
        return self.pool[rows]

    def sample_indices(self, rng, count):
        if self.history_batch_size is None:
            rows = rng.integers(0, len(self), size=count)
        else:
            history_count = self.history_batch_size
            if not 0 < history_count < count:
                raise ValueError("Both mixture components must be present in each batch")
            boundary = len(self.pool.history)
            rows = np.concatenate((
                rng.integers(0, boundary, size=history_count),
                rng.integers(boundary, len(self), size=count - history_count),
            ))
            rng.shuffle(rows)
        self.seen[rows] = True
        if isinstance(self.pool, CombinedPool):
            history_count = int((rows < len(self.pool.history)).sum())
            self.component_draws["history"] += history_count
            self.component_draws["selected_source"] += count - history_count
        return rows


def train(pool, destination, config, steps, seed, logger, *,
          output_category="lead-v0-gradient-alignment", history_batch_size=None):
    destination = output_path(output_category, destination)
    if (destination / ".complete").is_file():
        return destination / "checkpoint"
    if destination.exists():
        raise FileExistsError(destination)
    pending = Path(tempfile.mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent))
    _, engine = open_model(config)
    tracker = TrackedPool(pool, history_batch_size)
    batch = config["batch_size"]
    exposures = steps * batch / len(pool)
    recipe = TrainingRecipe(
        learning_rate=config["learning_rate"], batch_size=batch,
        micro_batch_size=config["micro_batch_size"], epochs=exposures, schedule_epochs=exposures,
        weight_decay=config["weight_decay"], eps=config["eps"], betas=tuple(config["betas"]),
        max_grad_norm=config["max_grad_norm"], warmup_ratio=0, min_lr_ratio=1,
    )
    started = time.monotonic()

    def progress(step):
        if step == 1 or step % 25 == 0 or step == steps:
            eta = (time.monotonic() - started) * (steps - step) / step
            logger.info("stage=train run=%s step=%d/%d eta=%s",
                        destination.name, step, steps, format_duration(eta))

    result = fine_tune(engine, tracker, steps=steps, batch_size=batch,
                       learning_rate=recipe.learning_rate, seed=seed, recipe=recipe,
                       schedule_total_steps=steps, on_step=progress)
    if result["sample_exposures"] != steps * batch:
        raise RuntimeError("Unexpected training slot count")
    engine.model.save_pretrained(pending / "checkpoint", safe_serialization=True)
    write_json(pending / "training.json", dict(
        result, seed=seed, pool_windows=len(pool), unique_slots=int(tracker.seen.sum()),
        initial_revision=config["model_revision"], parameter_dtype="bfloat16",
        optimizer=recipe.as_dict(), pool_composition=getattr(pool, "metadata", None),
        component_draws=tracker.component_draws if isinstance(pool, CombinedPool) else None))
    complete(pending)
    pending.rename(destination)
    return destination / "checkpoint"


def make_probe(config, checkpoint):
    _, engine = open_model(config, checkpoint)
    return ChronosFamilyGradientEngine(
        engine, model_key=str(checkpoint), projection_dimension=config["projection_dimension"],
        projection_seed=config["projection_seed"],
        normalized_loss=config.get("normalized_gradient_loss", False),
    )


def sketch_rows(pool, probe, rows, config):
    if config.get("normalized_gradient_loss"):
        losses, sketches = [], []
        size = config["gradient_batch"]
        for start in range(0, len(rows), size):
            values = pool[rows[start:start + size]]
            norms = np.empty(len(values), dtype=np.float32)
            loss, sketch = probe._batched_gradient_sketch(values, raw_norms=norms)
            if not np.isfinite(norms).all():
                raise ValueError("Nonfinite raw gradient norm")
            sketch[norms <= config["min_raw_gradient_norm"]] = 0
            losses.append(loss)
            sketches.append(sketch)
        losses, sketches = np.concatenate(losses), np.concatenate(sketches)
    else:
        losses, sketches = probe.batch_gradient_sketch(pool[rows], batch_size=config["gradient_batch"])
    if (sketches.shape != (len(rows), config["projection_dimension"])
            or sketches.dtype != np.float32 or not np.isfinite(sketches).all()
            or not np.isfinite(losses).all()):
        raise ValueError("Invalid per-window gradients")
    return sketches


def shard_slices(pool, config):
    size = config["shard_rows"]
    for start in range(0, len(pool), size):
        yield start, min(start + size, len(pool))


def source_sketches(pool, probe, destination, config, logger, *, assigned=None, checkpoint=None):
    destination.mkdir(exist_ok=True)
    started = time.monotonic()
    model_path = str(checkpoint) if probe is None else probe.config.model_path
    computed = reused = 0
    slices = list(shard_slices(pool, config)) if assigned is None else assigned
    total = sum(end - start for start, end in slices)
    for start, end in slices:
        path = destination / ("%08d.npz" % start)
        if path.exists():
            with np.load(path, allow_pickle=False) as block:
                if (not np.array_equal(block["ids"], pool.ids[start:end])
                        or str(block["checkpoint"]) != model_path
                        or int(block["projection_seed"]) != config["projection_seed"]
                        or block["sketches"].shape != (end - start, config["projection_dimension"])
                        or block["sketches"].dtype != np.float32):
                    raise ValueError("Source sketch shard contract changed")
            reused += end - start
            continue
        if probe is None:
            raise FileNotFoundError(path)
        sketches = np.empty((end - start, config["projection_dimension"]), dtype=np.float32)
        for first in range(start, end, 128):
            last = min(first + 128, end)
            sketches[first - start:last - start] = sketch_rows(
                pool, probe, np.arange(first, last), config)
            computed += last - first
            if computed % 128 == 0 or last == end:
                elapsed = time.monotonic() - started
                rate = computed / elapsed
                logger.info("stage=source-gradients row_end=%d computed=%d assigned=%d rate=%.2f windows/s eta=%s",
                            last, computed, total, rate, format_duration((total - reused - computed) / rate))
        with path.with_suffix(".partial").open("wb") as stream:
            np.savez(stream, sketches=sketches, ids=pool.ids[start:end],
                     checkpoint=model_path, projection_seed=config["projection_seed"])
        path.with_suffix(".partial").replace(path)
    if assigned is None:
        complete(destination)


def source_worker(config, checkpoint, destination, assigned, rank):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    group = "lead-method-search" if config.get("normalized_gradient_loss") else "lead-v0-gradient-alignment"
    logger = configure_logger("lead", group, "source-worker-%d" % rank, "LEAD")
    with stage(logger, "source-worker-%d" % rank):
        pool, _ = read_source(project_path(config["source"]), config)
        probe = make_probe(config, checkpoint)
        source_sketches(pool, probe, destination, config, logger, assigned=assigned)


def run_workers(target, arguments):
    ctx = mp.get_context("spawn")
    active = {}
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        for rank, args in enumerate(arguments):
            process = ctx.Process(target=target, name="%s-%d" % (target.__name__, rank), args=args)
            process.start()
            active[process.sentinel] = process
        while active:
            for completed in wait(list(active)):
                process = active.pop(completed)
                process.join()
                if process.exitcode != 0:
                    raise RuntimeError("%s failed with exit code %d" % (process.name, process.exitcode))
    finally:
        signal.signal(signal.SIGTERM, previous)
        for process in active.values():
            if process.is_alive():
                os.kill(process.pid, signal.SIGINT)
        for process in active.values():
            process.join()


def parallel_source_sketches(source, checkpoint, destination, config, processes, logger):
    destination.mkdir(exist_ok=True)
    slices = list(shard_slices(source, config))
    pending = [(start, end) for start, end in slices
               if not (destination / ("%08d.npz" % start)).exists()]
    if pending:
        count = min(processes, len(pending))
        logger.info("stage=source-parallel workers=%d pending_shards=%d reused_shards=%d",
                    count, len(pending), len(slices) - len(pending))
        run_workers(source_worker, [
            (config, checkpoint, destination, pending[rank::count], rank) for rank in range(count)
        ])
    # Validate every persisted shard before publishing the source complete marker.
    source_sketches(source, None, destination, config, logger, checkpoint=checkpoint)


def iter_source_sketches(pool, destination, config):
    for start, _ in shard_slices(pool, config):
        with np.load(destination / ("%08d.npz" % start), allow_pickle=False) as block:
            yield block["sketches"]


def evaluate(pool, scales, checkpoint, config, logger):
    adapter, _ = open_model(config, checkpoint)

    def predict_batch(_rows, contexts, levels):
        return predict_quantiles(adapter, contexts, config["horizon"], levels)

    return evaluate_with_predictions(pool, scales, config, logger, predict_batch)


def evaluate_with_predictions(pool, scales, config, logger, predict_batch):
    levels = np.arange(1, 10, dtype=np.float64) / 10
    context = config["context"]
    batch = config["evaluation_batch"]
    sums = np.zeros(len(scales), dtype=np.float64)
    counts = np.zeros(len(scales), dtype=np.int64)
    quantile_error = target_total = 0.0
    for first in range(0, len(pool), batch):
        rows = np.arange(first, min(first + batch, len(pool)))
        windows = pool[rows]
        labels = windows[:, context:].astype(np.float64)
        predictions = predict_batch(rows, windows[:, :context], levels.tolist()).astype(np.float64)
        errors = np.abs(predictions[:, 4] - labels).mean(axis=1)
        series = pool.ids[rows, 0]
        np.add.at(sums, series, errors)
        np.add.at(counts, series, 1)
        difference = labels[:, None, :] - predictions
        q = levels[None, :, None]
        quantile_error += np.maximum(q * difference, (q - 1) * difference).sum()
        target_total += np.abs(labels).sum()
    valid = (counts > 0) & (scales > 0)
    present = counts > 0
    result = {"mae": float((sums[present] / counts[present]).mean()),
              "mase": float((sums[valid] / counts[valid] / scales[valid]).mean()) if valid.any() else None,
              "wql": float(2 * quantile_error / (len(levels) * target_total)) if target_total else None,
              "windows": len(pool), "series": int(present.sum()), "scaled_series": int(valid.sum())}
    logger.info("stage=rolling-eval windows=%d mase=%s", len(pool), result["mase"])
    return result



def zero_shot(test, scales, destination, config, logger):
    """Evaluate the pinned public checkpoint once, independently of training seeds."""
    destination = output_path("lead-v0-gradient-alignment", destination)
    if not destination.is_file():
        with stage(logger, "zero-shot"):
            scores = evaluate(test, scales, None, config, logger)
            scores.update(test_informed=False, training=None,
                          model_revision=config["model_revision"], arm="zero-shot")
            write_json(destination, scores)
            marker = destination.parent / "zero-shot"
            marker.mkdir(exist_ok=True)
            complete(marker)
    return json.loads(destination.read_text())


def summarize(cells):
    result = {}
    for task, task_cells in cells.items():
        comparisons = {}
        for left, right in COMPARISONS:
            if any(left not in arms or right not in arms for arms in task_cells.values()):
                continue
            differences = {}
            for seed, arms in task_cells.items():
                a, b = arms[left]["mase"], arms[right]["mase"]
                differences[seed] = a - b if a is not None and b is not None else None
            sample = [x for x in differences.values() if x is not None]
            comparisons[left + "-" + right] = {
                "per_seed": differences,
                "mean": float(np.mean(sample)) if sample else None,
                "sample_std": float(np.std(sample, ddof=1)) if len(sample) > 1 else None,
            }
        result[task] = comparisons
    return result


def source_directions(source, directory, config, *, logger=None):
    """Normalize the common source once and keep it resident for both references."""
    shape = (len(source), config["projection_dimension"])
    free_bytes, _ = torch.cuda.mem_get_info()
    device = "cuda" if free_bytes > np.prod(shape) * 4 + 3 * 2**30 else "cpu"
    vectors = torch.empty(shape, dtype=torch.float32, device=device)
    valid = np.empty(len(source), dtype=bool)
    position = 0
    started = time.monotonic()
    for sketches in iter_source_sketches(source, directory, config):
        rows, mask = unit_rows(sketches)
        end = position + len(rows)
        vectors[position:end].copy_(torch.from_numpy(rows))
        valid[position:end] = mask
        position = end
        if logger is not None and (end == len(source) or end % (config["shard_rows"] * 16) == 0):
            eta = (time.monotonic() - started) * (len(source) - end) / end
            logger.info("stage=source-directions rows=%d/%d eta=%s", end, len(source), format_duration(eta))
    return vectors, valid


def reference_directions(pool, probe, config, logger):
    blocks, reference_ids = [], []
    for start in range(0, len(pool), 128):
        rows = np.arange(start, min(start + 128, len(pool)))
        directions, valid = unit_rows(sketch_rows(pool, probe, rows, config))
        blocks.append(directions[valid])
        reference_ids.append(pool.ids[rows[valid]])
        if (start // 128) % 8 == 0:
            logger.info("stage=reference-gradients rows=%d/%d", start + len(rows), len(pool))
    return np.concatenate(blocks), np.concatenate(reference_ids)


def select(pool, source, rr_source, source_dir, probe, destination, config, logger, selector,
           *, rank_workers=1, reference=None, absolute_similarity=False):
    if absolute_similarity and selector != "rr":
        raise ValueError("Absolute similarity requires round-robin selection")
    if (destination / ".complete").is_file():
        return np.load(destination / "selected.npy")
    if destination.exists():
        raise FileExistsError(destination)
    pending = Path(tempfile.mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent))
    references, reference_ids = (reference_directions(pool, probe, config, logger)
                                 if reference is None else reference)
    count = len(source) * config["selection_percent"] // 100
    if not len(references) or not count:
        raise ValueError("Insufficient valid gradients or selection budget")
    if selector == "linear" and rr_source is not None:
        chosen, valid_count = resident_linear_top_rows(*rr_source, references, count)
    elif selector == "linear":
        chosen, valid_count = linear_top_rows(
            iter_source_sketches(source, source_dir, config), references, count)
    else:
        source_vectors, source_valid = rr_source
        valid_count = int(source_valid.sum())
        if valid_count < count:
            raise ValueError("Insufficient valid source gradients for round-robin selection")
        chosen = select_rr(references, source_vectors, source_valid, count, pending, logger, rank_workers,
                           absolute_similarity=absolute_similarity)
    np.save(pending / "selected.npy", chosen)
    np.save(pending / "source_window_ids.npy", source.ids[chosen])
    np.save(pending / "reference_window_ids.npy", reference_ids)
    write_json(pending / "selection.json", {
        "rule": ("mean-cosine-top-k" if selector == "linear"
                 else "round-robin-absolute-cosine-without-replacement" if absolute_similarity
                 else "round-robin-cosine-without-replacement"),
        "selected": count,
        "score_device": (str(rr_source[0].device) if rr_source is not None else "cpu"),
        "reference_windows": len(pool), "nonzero_reference_windows": len(references),
        "nonzero_source_windows": valid_count,
    })
    complete(pending)
    pending.rename(destination)
    return chosen


def resident_linear_top_rows(source_vectors, source_valid, references, count):
    count_valid = int(source_valid.sum())
    if count_valid < count:
        raise ValueError("Insufficient valid source gradients for linear selection")
    centroid = torch.from_numpy(references.mean(axis=0, dtype=np.float32)).to(source_vectors.device)
    scores = torch.mv(source_vectors, centroid).cpu().numpy()
    scores[~source_valid] = -np.inf
    return ranked_prefix(scores, count), count_valid


def select_rr(references, source_vectors, source_valid, count, pending, logger, rank_workers=1,
              *, absolute_similarity=False):
    # Fewer than K source rows can already have been taken at any turn.
    device = source_vectors.device
    with tempfile.TemporaryFile(dir=pending) as scratch:
        rankings = np.memmap(scratch, mode="w+", dtype=np.int32, shape=(len(references), count))

        def rank_row(index, row):
            rankings[index] = ranked_prefix(row, count)

        def finish_batch(batch):
            end, futures = batch
            for future in futures:
                future.result()
            logger.info("stage=rank reference_rows=%d/%d", end, len(references))

        pending_batches = deque()
        with ThreadPoolExecutor(max_workers=rank_workers) as executor:
            for start in range(0, len(references), 64):
                block = torch.from_numpy(references[start:start + 64]).to(device)
                scores = (block @ source_vectors.T).cpu().numpy()
                if absolute_similarity:
                    np.abs(scores, out=scores)
                scores[:, ~source_valid] = -np.inf
                futures = [executor.submit(rank_row, start + offset, row)
                           for offset, row in enumerate(scores)]
                pending_batches.append((start + len(block), futures))
                if len(pending_batches) >= (2 if rank_workers > 1 else 1):
                    finish_batch(pending_batches.popleft())
            while pending_batches:
                finish_batch(pending_batches.popleft())
        chosen = round_robin(rankings, len(source_valid), count)
        del rankings
    return chosen


def replace_or_check_json(path, payload):
    if path.exists():
        if path.read_text() == json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n":
            return
        raise ValueError("Run contract changed: %s" % path)
    write_json(path, payload)


def prepare(config, mode, output):
    source, audit = read_source(project_path(config["source"]), config)
    chosen_tasks = list(config["tasks"])
    if mode == "smoke":
        source = source.subset(np.linspace(0, len(source) - 1, 256, dtype=np.int64))
        chosen_tasks = chosen_tasks[:1]
    datasets = {
        task: read_time(project_path(config["time_root"]), task, config)
        for task in chosen_tasks
    }
    replace_or_check_json(output / "data.json", {
        "source": audit, "run_source_windows": len(source),
        "tasks": {task: data[3] for task, data in datasets.items()},
    })
    return source, datasets


def throughput(config, output, checkpoint, logger):
    source, _ = read_source(project_path(config["source"]), config)
    probe = make_probe(config, checkpoint)
    # Bench rows exclude the deterministic smoke-pool selection.
    smoke_rows = np.linspace(0, len(source) - 1, 256, dtype=np.int64)
    candidates = np.setdiff1d(np.arange(len(source)), smoke_rows, assume_unique=True)
    rows = candidates[np.linspace(0, len(candidates) - 1, 1024, dtype=np.int64)]
    single = sketch_rows(source, probe, rows[:1], config)[0]
    batched = sketch_rows(source, probe, rows[:8], config)[0]
    similarity = float(np.dot(unit_rows(single[None])[0][0], unit_rows(batched[None])[0][0]))
    if not similarity >= 0.995:
        raise ValueError("Batched and single-window gradient directions differ")
    torch.cuda.synchronize()
    started = time.monotonic()
    for first in range(0, len(rows), 128):
        sketch_rows(source, probe, rows[first:first + 128], config)
        logger.info("stage=throughput rows=%d/%d", first + 128, len(rows))
    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    result = {
        "windows": len(rows), "seconds": seconds, "windows_per_second": len(rows) / seconds,
        "full_source_windows": len(source), "source_gradient_eta_seconds": len(source) * seconds / len(rows),
        "single_vs_batched_cosine": similarity,
        "cuda_device": torch.cuda.get_device_name(),
        "chronos_version": version("chronos-forecasting"),
        "torch_version": torch.__version__,
    }
    write_json(output / "throughput.json", result)
    logger.info("stage=throughput complete rate=%.2f windows/s source_eta=%s",
                result["windows_per_second"], format_duration(result["source_gradient_eta_seconds"]))


def run_cell(arm, task, seed, pool, test, scales, output, config, steps, logger):
    if arm == "zero-shot":
        return zero_shot(test, scales, output / task / "zero-shot-metrics.json", config, logger)
    task_dir = output / task
    name = "%s-seed-%d" % (arm, seed)
    metrics_path = task_dir / (name + "-metrics.json")
    if not metrics_path.is_file():
        parent = output if arm in ("rand", "full") else task_dir
        destination = parent / name
        with stage(logger, task + "/" + name + "/train"):
            checkpoint = train(pool, destination, config, steps, seed, logger)
        with stage(logger, task + "/" + name + "/rolling-eval"):
            metrics = evaluate(test, scales, checkpoint, config, logger)
        metrics.update(test_informed=arm in ("tst-slct", "reft+tst-slct", "tstt"),
                       training=json.loads((destination / "training.json").read_text()))
        write_json(metrics_path, metrics)
    return json.loads(metrics_path.read_text())


def training_worker(config, output, assignments, rank):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = configure_logger("lead", "lead-v0-gradient-alignment", "train-worker-%d" % rank, "LEAD")
    source, _ = read_source(project_path(config["source"]), config)
    datasets = {task: read_time(project_path(config["time_root"]), task, config)
                for task in dict.fromkeys(task for _, task, _ in assignments)}
    for arm, task, seed in assignments:
        selected = np.load(output / task / (arm + "-selection") / "selected.npy")
        _, test, scales, _ = datasets[task]
        run_cell(arm, task, seed, source.subset(selected), test, scales,
                 output, config, config["training_steps"], logger)


def parallel_selected_training(config, output, datasets, seeds, processes, logger):
    pending = [(arm, task, seed) for seed in seeds for task in datasets
               for arm in ("hist-slct", "tst-slct")
               if not (output / task / ("%s-seed-%d-metrics.json" % (arm, seed))).is_file()]
    if pending:
        count = min(processes, len(pending))
        logger.info("stage=training-parallel workers=%d jobs=%d", count, len(pending))
        run_workers(training_worker, [
            (config, output, pending[rank::count], rank) for rank in range(count)
        ])


def run(config, mode, output, shared, logger, selector, gradient_processes, training_processes):
    with stage(logger, "prepare"):
        source, datasets = prepare(config, mode, output)
    seeds = [0] if mode == "smoke" else config["training_seeds"]
    warmup_steps = 2 if mode == "smoke" else config["warmup_steps"]
    training_steps = 2 if mode == "smoke" else config["training_steps"]
    with stage(logger, "warmup"):
        checkpoint = train(source, shared / "warmup", config, warmup_steps, config["warmup_seed"], logger)
    source_dir = shared / "source_sketches"
    with stage(logger, "source-gradients"):
        if (selector == "linear" and (shared / ".complete").is_file()
                and (source_dir / ".complete").is_file()):
            # RR finished using all shards under the same run contract.
            probe = make_probe(config, checkpoint)
            logger.info("stage=source-gradients reuse=completed-rr")
        elif gradient_processes > 1 and mode == "formal":
            parallel_source_sketches(source, checkpoint, source_dir, config, gradient_processes, logger)
            probe = make_probe(config, checkpoint)
        else:
            probe = make_probe(config, checkpoint)
            source_sketches(source, probe, source_dir, config, logger)
    rr_source = source_directions(source, source_dir, config) if selector == "rr" else None
    selections = {}
    for task, (history, test, _, _) in datasets.items():
        task_dir = output / task
        task_dir.mkdir(parents=True, exist_ok=True)
        for arm, reference in (("hist-slct", history), ("tst-slct", test)):
            with stage(logger, task + "/" + arm + "/selection"):
                selected = select(reference, source, rr_source, source_dir, probe,
                                  task_dir / (arm + "-selection"), config, logger, selector)
                selections[task, arm] = source.subset(selected)
    del rr_source, probe
    torch.cuda.empty_cache()

    if mode == "formal" and training_processes > 1:
        parallel_selected_training(config, output, datasets, seeds, training_processes, logger)
    cells = {task: {} for task in datasets}
    count = len(source) * config["selection_percent"] // 100
    for seed in seeds:
        random_rows = np.sort(np.random.default_rng(seed).choice(len(source), size=count, replace=False))
        random_pool = source.subset(random_rows)
        np.save(output / ("rand-seed-%d-ids.npy" % seed), random_pool.ids)
        for task, (history, test, scales, _) in datasets.items():
            task_dir = output / task
            pools = (random_pool, source, selections[task, "hist-slct"], selections[task, "tst-slct"], history, test,
                     CombinedPool(history, selections[task, "hist-slct"]),
                     CombinedPool(history, selections[task, "tst-slct"]), None)
            cells[task][seed] = {}
            for arm, pool in zip(ARMS, pools):
                cells[task][seed][arm] = run_cell(
                    arm, task, seed, pool, test, scales, output, config, training_steps, logger)
    write_json(output / "results.json", {"selector": selector, "cells": cells,
                                         "mase_differences": summarize(cells)})
    if mode == "smoke" and selector == "rr":
        with stage(logger, "gradient-throughput"):
            throughput(config, output, output / "warmup" / "checkpoint", logger)
    complete(output)


def development_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exp/lead-v0-gradient-alignment/lead-v0-gradient-alignment.yaml")
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--selector", choices=("rr", "linear"), default="rr")
    parser.add_argument("--gradient-processes", type=int, default=1,
                        help="Independent CUDA processes computing disjoint formal source shards")
    parser.add_argument("--training-processes", type=int, default=1,
                        help="Independent CUDA processes for formal hist-slct and tst-slct training")
    args = parser.parse_args()
    if min(args.gradient_processes, args.training_processes) < 1:
        parser.error("Process counts must be positive")
    config = yaml.safe_load(config_file(args.config).read_text(encoding="ascii"))
    shared = output_path("lead-v0-gradient-alignment", Path("outputs/lead-v0-gradient-alignment/development") / args.mode)
    shared.mkdir(parents=True, exist_ok=True)
    with (shared / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another LEAD selector is running for this mode") from exc
        replace_or_check_json(shared / "run.json", {"config": config, "mode": args.mode, "selection": "rr-v1"})
        output = shared if args.selector == "rr" else shared.with_name(shared.name + "-selector-02")
        output.mkdir(parents=True, exist_ok=True)
        logger = configure_logger("lead", "lead-v0-gradient-alignment", output.name, "LEAD")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        if args.selector == "linear":
            replace_or_check_json(output / "run.json", {
                "config": config, "mode": args.mode, "selection": "linear-v1", "shared": str(shared),
            })
        logger.info("stage=config mode=%s output=%s config=%s", args.mode, output, config)
        with stage(logger, args.mode):
            run(config, args.mode, output, shared, logger, args.selector,
                args.gradient_processes, args.training_processes)
        logger.info("stage=complete output=%s", output)


def main():
    if "--mode" in sys.argv and sys.argv[sys.argv.index("--mode") + 1] == "formal":
        raise RuntimeError("Legacy lead-v0 formal CLI has been removed")
        sys.argv = [sys.argv[0], "--check"]
        formal_main()
    else:
        development_main()


if __name__ == "__main__":
    main()
