"""Audit the two finished 1% external pools from the P0 union comparison."""

import argparse
import csv
from datetime import datetime
import fcntl
import json
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

from common import (
    ASSETS, BASELINE, EXPERIMENT, ROOT, SOURCE_SKETCHES, WARMUP, complete,
    output_path, project_path, task_data, write_json,
)
from run import format_duration, read_source, shard_slices, stage
from run_p0_union_controls import ARMS, SEEDS, TOP as P0, existing_cells
from run_route_a import (
    ALIGN, baseline_selection, cached_selection, cell_path, history_directions,
    logger_for, random_rows, write_csv,
)
from scoring import unit_rows

BATCH = "p0-rr-cosine-overlap"
OUTPUT = output_path(EXPERIMENT, ROOT / "outputs" / EXPERIMENT / BATCH)
BUDGET = 14305
BINS = np.linspace(-1, 1, 101)
SHANGHAI = ZoneInfo("Asia/Shanghai")


def timestamp():
    return datetime.now(SHANGHAI).isoformat(timespec="seconds")


def overlap(ids, stride, width):
    order = np.lexsort((ids[:, 1], ids[:, 0]))
    series, starts = ids[order].T
    same = series[1:] == series[:-1]
    delta = np.diff(starts)
    adjacent = same & (delta == stride)
    overlapping = same & (delta < width)
    # On a sorted trajectory, a window has a qualifying neighbor iff one
    # of its immediate neighbors qualifies.
    adjacent_mask = np.empty(len(ids), dtype=bool)
    overlap_mask = np.empty(len(ids), dtype=bool)
    if len(ids):
        adjacent_mask[order] = np.r_[False, adjacent] | np.r_[adjacent, False]
        overlap_mask[order] = np.r_[False, overlapping] | np.r_[overlapping, False]
    counts = np.sort(np.unique(series, return_counts=True)[1])
    return dict(
        trajectories=len(counts),
        adjacent_windows=int(adjacent_mask.sum()),
        adjacent_fraction=float(adjacent_mask.mean()) if len(ids) else None,
        adjacent_pairs=int(adjacent.sum()),
        overlapping_windows=int(overlap_mask.sum()),
        overlapping_fraction=float(overlap_mask.mean()) if len(ids) else None,
        top1_fraction=float(counts[-1] / len(ids)) if len(ids) else None,
        top10_fraction=float(counts[-10:].sum() / len(ids)) if len(ids) else None,
    ), adjacent_mask, overlap_mask


def stats(prefix, values):
    scores = values[np.isfinite(values)]
    if not len(scores):
        raise ValueError(f"No valid scores for {prefix}")
    quantiles = np.quantile(scores, (0.05, 0.25, 0.5, 0.75, 0.95))
    summary = dict(mean=scores.mean(dtype=np.float64), max=scores.max(),
                   positive=(scores > 0).mean(), ge05=(scores >= 0.5).mean(),
                   ge08=(scores >= 0.8).mean())
    summary.update(zip(("p05", "p25", "p50", "p75", "p95"), quantiles))
    return {f"{prefix}_{key}": float(value) for key, value in summary.items()}


def load_source(source, config, logger):
    if not (SOURCE_SKETCHES / ".complete").is_file():
        raise ValueError("The source sketch cache is incomplete")
    shape = (len(source), config["projection_dimension"])
    matrix = torch.empty(shape, device="cuda", dtype=torch.float32)
    valid = np.empty(len(source), dtype=bool)
    checkpoint = ASSETS.resolve().parent.parent / "lead/formal/warmup/checkpoint"
    started = time.monotonic()
    for start, end in shard_slices(source, config):
        with np.load(SOURCE_SKETCHES / f"{start:08d}.npz", allow_pickle=False) as block:
            sketches = block["sketches"]
            if (not np.array_equal(block["ids"], source.ids[start:end])
                    or int(block["projection_seed"]) != config["projection_seed"]
                    or str(block["checkpoint"]) not in (str(WARMUP), str(checkpoint))
                    or sketches.shape != (end - start, shape[1]) or sketches.dtype != np.float32):
                raise ValueError(f"Unexpected source sketch block at {start}")
            directions, valid[start:end] = unit_rows(sketches)
            matrix[start:end].copy_(torch.from_numpy(directions))
        if end == len(source) or end % (config["shard_rows"] * 16) == 0:
            eta = (time.monotonic() - started) * (len(source) - end) / end
            logger.info("stage=load-source rows=%d/%d eta=%s", end, len(source), format_duration(eta))
    return matrix, valid


def pool_maxima(matrix, refs, valid):
    maxima = torch.empty(len(valid), device="cuda")
    # Target 128 MiB per score tile, with at least 1024 source rows.
    block = min(16384, max(1024, (32 * 2**20) // len(refs)))
    for start in range(0, len(valid), block):
        end = min(len(valid), start + block)
        maxima[start:end] = (matrix[start:end] @ refs.T).amax(dim=1)
    values = maxima.cpu().numpy()
    np.clip(values, -1, 1, out=values)
    values[~valid] = np.nan
    return values


def selected_cosines(matrix, refs, rows, valid, rr):
    selected = matrix[torch.as_tensor(rows, device="cuda")]
    centroid = refs.mean(dim=0)
    mean = (selected @ centroid).cpu().numpy()
    mean[~valid] = np.nan
    histogram = np.zeros(len(BINS) - 1, dtype=np.int64)
    assigned = np.full(len(rows), np.nan, dtype=np.float32)
    # Count individual reference pairs without retaining the full matrix.
    for start in range(0, len(rows), 512):
        end = min(len(rows), start + 512)
        scores = (selected[start:end] @ refs.T).clamp_(-1, 1)
        if rr:
            indices = torch.arange(end - start, device="cuda")
            assigned[start:end] = scores[indices, (indices + start) % len(refs)].cpu().numpy()
        good = torch.as_tensor(valid[start:end], device="cuda")
        counts = torch.histc(scores[good], bins=len(histogram), min=-1, max=1)
        histogram += counts.cpu().numpy().astype(np.int64)
    if histogram.sum() != valid.sum() * len(refs):
        raise ValueError("Pairwise cosine histogram lost observations")
    return mean, assigned, histogram


def validate_training(item):
    for seed in SEEDS:
        rr = existing_cells(item, seed)["rr-1-uniform"]["training"]
        path = cell_path(P0, ARMS[0], seed, item)
        record = json.loads((path / "metrics.json").read_text())
        random = record["training"]
        if (not (path / ".complete").is_file() or record["kind"] != "random"
                or record["alpha"] != 1 or record["test_informed"] or random["seed"] != seed
                or random["pool_composition"] != rr["pool_composition"]
                or random["component_draws"] != rr["component_draws"]
                or random["steps"] != rr["steps"]
                or random["sample_exposures"] != rr["sample_exposures"]):
            raise ValueError(f"Unmatched P0 pair: {item['id']}/{seed}")


def audit_task(item, config, align, source, matrix, valid, random_pools):
    validate_training(item)
    history, _, _, _ = task_data(item, config, history_only=True)
    reference, ref_ids = history_directions(item, history, config, align)
    refs = torch.from_numpy(reference).cuda()
    rr = cached_selection(baseline_selection(item), source, 1)
    selection = json.loads((baseline_selection(item) / "selection.json").read_text())
    if (selection["nonzero_source_windows"] != valid.sum()
            or selection["nonzero_reference_windows"] != len(refs)
            or selection["rule"] != "round-robin-cosine-without-replacement"
            or not valid[rr].all()):
        raise ValueError(f"Frozen RR policy differs: {item['id']}")
    maxima = pool_maxima(matrix, refs, valid)
    arrays = {"reference_ids": ref_ids}
    records, histograms = [], []
    pools = [("rr", "shared", rr)] + [("random", seed, rows) for seed, rows in random_pools.items()]
    for arm, seed, rows in pools:
        if len(rows) != BUDGET:
            raise ValueError("Invalid 1% pool budget")
        key = f"{arm}_{seed}"
        ids = source.ids[rows]
        composition, adjacent, overlapping = overlap(ids, config["source_stride"], source.width)
        high, _, _ = overlap(ids[maxima[rows] >= 0.8], config["source_stride"], source.width)
        mean, assigned, histogram = selected_cosines(matrix, refs, rows, valid[rows], arm == "rr")
        if arm == "rr" and np.any(assigned > maxima[rows] + 2e-5):
            raise ValueError("RR assigned score exceeds the maximum cosine")
        arrays.update({f"{key}_{name}": value for name, value in dict(
            rows=rows, ids=ids, max_cosine=maxima[rows], mean_cosine=mean,
            adjacent=adjacent, overlapping=overlapping).items()})
        if arm == "rr":
            arrays["rr_assigned_cosine"] = assigned
        records.append(dict(
            task=item["id"], benchmark=item["definition"]["benchmark"], arm=arm, seed=seed,
            windows=len(rows), valid=int(valid[rows].sum()), references=len(refs), **composition,
            **{f"ge08_{key}": value for key, value in high.items()},
            **stats("max_cosine", maxima[rows]), **stats("mean_cosine", mean),
            **(stats("assigned_cosine", assigned) if arm == "rr" else {}),
        ))
        histograms.extend(dict(task=item["id"], arm=arm, seed=seed, low=round(BINS[i], 2),
                               high=round(BINS[i + 1], 2), count=int(count))
                          for i, count in enumerate(histogram))
    strong = maxima >= 0.8
    full = dict(task=item["id"], references=len(refs), windows=len(source), valid=int(valid.sum()),
                ge05_windows=int((maxima >= 0.5).sum()), ge08_windows=int(strong.sum()),
                ge08_trajectories=len(np.unique(source.ids[strong, 0])),
                **stats("max_cosine", maxima))
    return records, histograms, full, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUTPUT / ".complete").exists():
            raise FileExistsError(OUTPUT / ".complete")
        logger = logger_for("p0-rr-cosine-overlap", args.heartbeat_seconds, BATCH)
        started_at = timestamp()
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        launch = json.loads((BASELINE / "run.json").read_text())
        config, items = launch["config"], launch["tasks"]
        logger.info("stage=config tasks=%d seeds=%s budget=%d output=%s config=%s",
                    len(items), SEEDS, BUDGET, OUTPUT, config)
        with stage(logger, "validate-inputs"):
            if not (P0 / ".complete").is_file() or len(items) != 32:
                raise ValueError("The original P0 comparison is incomplete")
            with (ALIGN / "by_task.csv").open() as stream:
                align = {row["task"]: row for row in csv.DictReader(stream)}
            source, audit = read_source(project_path(config["source"]), config)
            if (len(source) != 1430533 or config["source_stride"] != 128 or source.width != 1088
                    or audit != json.loads((ASSETS / "data.json").read_text())["source"]):
                raise ValueError("Frozen source audit or geometry differs")
            random_pools = {seed: random_rows(source, 1, seed) for seed in SEEDS}
            source_geometry, _, _ = overlap(source.ids, config["source_stride"], source.width)
            write_json(OUTPUT / "launch.json", dict(
                started_at=started_at, source=source_geometry, source_windows=len(source),
                config=config, seeds=SEEDS, window_budget=BUDGET, torch=torch.__version__,
                numpy=np.__version__, gpu=torch.cuda.get_device_name(),
                reference_caches=sorted({row["history_cache"] for row in align.values()}),
            ))
        with stage(logger, "load-source"):
            matrix, valid = load_source(source, config, logger)
        with stage(logger, "score-tasks"):
            task_started = time.monotonic()
            task_records, pair_records, pool_records = [], [], []
            for index, item in enumerate(items, start=1):
                records, pairs, full, arrays = audit_task(item, config, align, source, matrix, valid, random_pools)
                np.savez_compressed(OUTPUT / f"task-{index:02d}.npz", **arrays)
                task_records.extend(records)
                pair_records.extend(pairs)
                pool_records.append(full)
                eta = (time.monotonic() - task_started) * (len(items) - index) / index
                logger.info("stage=score-tasks task=%s done=%d/%d eta=%s",
                            item["id"], index, len(items), format_duration(eta))
        with stage(logger, "publish"):
            fields = dict.fromkeys(key for row in task_records for key in row)
            write_csv(OUTPUT / "by_task.csv", [{key: row.get(key) for key in fields} for row in task_records])
            write_csv(OUTPUT / "pair_cosine_histogram.csv", pair_records)
            write_csv(OUTPUT / "full_pool.csv", pool_records)
            write_json(OUTPUT / "run_summary.json", dict(
                finished_at=timestamp(), elapsed_seconds=time.monotonic() - started,
                tasks=len(items), selected_pools=len(task_records), valid_source_windows=int(valid.sum()),
                rows_per_pool=BUDGET, training_steps=0,
            ))
            complete(OUTPUT)
        logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), OUTPUT)


if __name__ == "__main__":
    main()
