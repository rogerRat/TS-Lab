"""Run the LEAD v0 TIME gradient-alignment experiment on one CUDA device."""
import argparse
from contextlib import contextmanager
import fcntl
from dataclasses import replace
import json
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

from adapters.foundation import build_adapter
from adapters.foundation.eval.common import predict_quantiles
from configs.logger import configure_logger, format_duration
from configs.paths import config_file, output_path, project_path
from gradient.new_foundation import ChronosFamilyGradientEngine
from rage.experiments.students import adapter_engine
from rage.experiments.resampling import FixedSubsetWindows
from rage.experiments.train_eval import TrainingRecipe, fine_tune

from data import read_source, read_time
from scoring import linear_top_rows, ranked_prefix, round_robin, unit_rows


ARMS = ("rand", "full", "hist", "oracle", "reft", "tstt")
COMPARISONS = (("hist", "rand"), ("oracle", "hist"), ("oracle", "rand"))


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


def open_model(config, checkpoint=None):
    adapter = build_adapter(config["model"], device="cuda")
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
    def __init__(self, pool):
        self.pool = pool
        self.seen = np.zeros(len(pool), dtype=bool)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, rows):
        return self.pool[rows]

    def sample_indices(self, rng, count):
        rows = rng.integers(0, len(self), size=count)
        self.seen[rows] = True
        return rows


def train(pool, destination, config, steps, seed, logger):
    if (destination / ".complete").is_file():
        return destination / "checkpoint"
    if destination.exists():
        raise FileExistsError(destination)
    pending = Path(tempfile.mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent))
    _, engine = open_model(config)
    tracker = TrackedPool(pool)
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
        optimizer=recipe.as_dict()))
    complete(pending)
    pending.rename(destination)
    return destination / "checkpoint"


def make_probe(config, checkpoint):
    _, engine = open_model(config, checkpoint)
    return ChronosFamilyGradientEngine(
        engine, model_key=str(checkpoint), projection_dimension=config["projection_dimension"],
        projection_seed=config["projection_seed"],
    )


def sketch_rows(pool, probe, rows, config):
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


def source_sketches(pool, probe, destination, config, logger):
    destination.mkdir(exist_ok=True)
    started = time.monotonic()
    computed = 0
    for start, end in shard_slices(pool, config):
        path = destination / ("%08d.npz" % start)
        if path.exists():
            with np.load(path, allow_pickle=False) as block:
                if (not np.array_equal(block["ids"], pool.ids[start:end])
                        or str(block["checkpoint"]) != probe.config.model_path
                        or int(block["projection_seed"]) != config["projection_seed"]
                        or block["sketches"].shape != (end - start, config["projection_dimension"])
                        or block["sketches"].dtype != np.float32):
                    raise ValueError("Source sketch shard contract changed")
            continue
        sketches = np.empty((end - start, config["projection_dimension"]), dtype=np.float32)
        for first in range(start, end, 128):
            last = min(first + 128, end)
            sketches[first - start:last - start] = sketch_rows(
                pool, probe, np.arange(first, last), config)
            computed += last - first
            if computed % 128 == 0 or last == len(pool):
                eta = (time.monotonic() - started) * (len(pool) - last) / computed
                logger.info("stage=source-gradients rows=%d/%d eta=%s", last, len(pool),
                            format_duration(eta))
        with path.with_suffix(".partial").open("wb") as stream:
            np.savez(stream, sketches=sketches, ids=pool.ids[start:end],
                     checkpoint=probe.config.model_path, projection_seed=config["projection_seed"])
        path.with_suffix(".partial").replace(path)
    complete(destination)


def iter_source_sketches(pool, destination, config):
    for start, _ in shard_slices(pool, config):
        with np.load(destination / ("%08d.npz" % start), allow_pickle=False) as block:
            yield block["sketches"]


def evaluate(pool, scales, checkpoint, config, logger):
    adapter, _ = open_model(config, checkpoint)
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
        predictions = predict_quantiles(adapter, windows[:, :context], config["horizon"],
                                        levels.tolist()).astype(np.float64)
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


def summarize(cells):
    result = {}
    for task, task_cells in cells.items():
        comparisons = {}
        for left, right in COMPARISONS:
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


def source_directions(source, directory, config):
    """Normalize the common source once and keep it resident for both references."""
    shape = (len(source), config["projection_dimension"])
    free_bytes, _ = torch.cuda.mem_get_info()
    device = "cuda" if free_bytes > np.prod(shape) * 4 + 3 * 2**30 else "cpu"
    vectors = torch.empty(shape, dtype=torch.float32, device=device)
    valid = np.empty(len(source), dtype=bool)
    position = 0
    for sketches in iter_source_sketches(source, directory, config):
        rows, mask = unit_rows(sketches)
        end = position + len(rows)
        vectors[position:end].copy_(torch.from_numpy(rows))
        valid[position:end] = mask
        position = end
    return vectors, valid


def select(pool, source, rr_source, source_dir, probe, destination, config, logger, selector):
    if (destination / ".complete").is_file():
        return np.load(destination / "selected.npy")
    if destination.exists():
        raise FileExistsError(destination)
    pending = Path(tempfile.mkdtemp(prefix=destination.name + ".partial-", dir=destination.parent))
    blocks, reference_ids = [], []
    for start in range(0, len(pool), 128):
        rows = np.arange(start, min(start + 128, len(pool)))
        directions, valid = unit_rows(sketch_rows(pool, probe, rows, config))
        blocks.append(directions[valid])
        reference_ids.append(pool.ids[rows[valid]])
        if (start // 128) % 8 == 0:
            logger.info("stage=reference-gradients rows=%d/%d", start + len(rows), len(pool))
    references = np.concatenate(blocks)
    reference_ids = np.concatenate(reference_ids)
    count = len(source) * config["selection_percent"] // 100
    if not len(references) or not count:
        raise ValueError("Insufficient valid gradients or selection budget")
    if selector == "linear":
        chosen, valid_count = linear_top_rows(
            iter_source_sketches(source, source_dir, config), references, count)
    else:
        source_vectors, source_valid = rr_source
        valid_count = int(source_valid.sum())
        if valid_count < count:
            raise ValueError("Insufficient valid source gradients for round-robin selection")
        chosen = select_rr(references, source_vectors, source_valid, count, pending, logger)
    np.save(pending / "selected.npy", chosen)
    np.save(pending / "source_window_ids.npy", source.ids[chosen])
    np.save(pending / "reference_window_ids.npy", reference_ids)
    write_json(pending / "selection.json", {
        "rule": ("mean-cosine-top-k" if selector == "linear"
                 else "round-robin-cosine-without-replacement"),
        "selected": count,
        "reference_windows": len(pool), "nonzero_reference_windows": len(references),
        "nonzero_source_windows": valid_count,
    })
    complete(pending)
    pending.rename(destination)
    return chosen


def select_rr(references, source_vectors, source_valid, count, pending, logger):
    # The first K entries are sufficient: fewer than K windows can already
    # have been taken at any turn.
    device = source_vectors.device
    with tempfile.TemporaryFile(dir=pending) as scratch:
        rankings = np.memmap(scratch, mode="w+", dtype=np.int32, shape=(len(references), count))
        for start in range(0, len(references), 64):
            block = torch.from_numpy(references[start:start + 64]).to(device)
            scores = (block @ source_vectors.T).cpu().numpy()
            scores[:, ~source_valid] = -np.inf
            for offset, row in enumerate(scores):
                rankings[start + offset] = ranked_prefix(row, count)
            logger.info("stage=rank reference_rows=%d/%d", start + len(block), len(references))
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


def run(config, mode, output, shared, logger, selector):
    with stage(logger, "prepare"):
        source, datasets = prepare(config, mode, output)
    seeds = [0] if mode == "smoke" else config["training_seeds"]
    warmup_steps = 2 if mode == "smoke" else config["warmup_steps"]
    training_steps = 2 if mode == "smoke" else config["training_steps"]
    with stage(logger, "warmup"):
        checkpoint = train(source, shared / "warmup", config, warmup_steps, config["warmup_seed"], logger)
    probe = make_probe(config, checkpoint)
    source_dir = shared / "source_sketches"
    with stage(logger, "source-gradients"):
        source_sketches(source, probe, source_dir, config, logger)
    rr_source = source_directions(source, source_dir, config) if selector == "rr" else None
    selections = {}
    for task, (history, test, _, _) in datasets.items():
        task_dir = output / task
        task_dir.mkdir(parents=True, exist_ok=True)
        for arm, reference in (("hist", history), ("oracle", test)):
            with stage(logger, task + "/" + arm + "/selection"):
                selected = select(reference, source, rr_source, source_dir, probe,
                                  task_dir / (arm + "-selection"), config, logger, selector)
                selections[task, arm] = source.subset(selected)
    del rr_source, probe
    torch.cuda.empty_cache()

    cells = {task: {} for task in datasets}
    count = len(source) * config["selection_percent"] // 100
    for seed in seeds:
        random_rows = np.sort(np.random.default_rng(seed).choice(len(source), size=count, replace=False))
        random_pool = source.subset(random_rows)
        np.save(output / ("rand-seed-%d-ids.npy" % seed), random_pool.ids)
        for task, (history, test, scales, _) in datasets.items():
            task_dir = output / task
            pools = (random_pool, source, selections[task, "hist"], selections[task, "oracle"], history, test)
            cells[task][seed] = {}
            for arm, pool in zip(ARMS, pools):
                name = "%s-seed-%d" % (arm, seed)
                parent = output if arm in ("rand", "full") else task_dir
                destination = parent / name
                with stage(logger, task + "/" + name + "/train"):
                    checkpoint = train(pool, destination, config, training_steps, seed, logger)
                metrics_path = task_dir / (name + "-metrics.json")
                if not metrics_path.exists():
                    with stage(logger, task + "/" + name + "/rolling-eval"):
                        metrics = evaluate(test, scales, checkpoint, config, logger)
                    metrics.update(test_informed=arm in ("oracle", "tstt"),
                                   training=json.loads((destination / "training.json").read_text()))
                    write_json(metrics_path, metrics)
                cells[task][seed][arm] = json.loads(metrics_path.read_text())
    write_json(output / "results.json", {"selector": selector, "cells": cells,
                                         "mase_differences": summarize(cells)})
    if mode == "smoke" and selector == "rr":
        with stage(logger, "gradient-throughput"):
            throughput(config, output, output / "warmup" / "checkpoint", logger)
    complete(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/lead/v0.yaml")
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--selector", choices=("rr", "linear"), default="rr")
    args = parser.parse_args()
    config = yaml.safe_load(config_file(args.config).read_text(encoding="ascii"))
    shared = output_path("lead", Path("outputs/lead") / args.mode)
    shared.mkdir(parents=True, exist_ok=True)
    with (shared / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another LEAD selector is running for this mode") from exc
        replace_or_check_json(shared / "run.json", {"config": config, "mode": args.mode, "selection": "rr-v1"})
        output = shared if args.selector == "rr" else shared.with_name(shared.name + "-linear")
        output.mkdir(parents=True, exist_ok=True)
        logger = configure_logger("lead", "lead", output.name, "LEAD")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        if args.selector == "linear":
            replace_or_check_json(output / "run.json", {
                "config": config, "mode": args.mode, "selection": "linear-v1", "shared": str(shared),
            })
        logger.info("stage=config mode=%s output=%s config=%s", args.mode, output, config)
        with stage(logger, args.mode):
            run(config, args.mode, output, shared, logger, args.selector)
        logger.info("stage=complete output=%s", output)


if __name__ == "__main__":
    main()
