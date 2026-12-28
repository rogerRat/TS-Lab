"""Audit aggregation SNR and random-half stability from frozen gradient sketches."""
import argparse
import json
import time

import numpy as np
from scipy.stats import spearmanr
import torch

from alignment_report import csv_write
from configs.logger import configure_logger, format_duration
from gradient_cache import BATCH as CACHE
from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination
from scripts.tools.exp_runtime.run import complete, stage, write_json
from score_cache import CANDIDATE_TILE, POINTS, REFERENCE_TILE, reference_bank, source_bank
from scripts.tools.exp_runtime.scoring import ranked_prefix


BATCH = "gbds1225-rq3-1/chronos-reference-stability-v1"
BLOCKS = (16, 32, 64, 128)
SEED = 0


def cached_vectors(path, expected):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["ids"], expected)
        bits = archive["sketches_bf16"]
    return (bits.astype(np.uint32) << 16).view(np.float32)


def split_rows(count):
    return np.array_split(np.random.default_rng(SEED).permutation(count), 2)


def aggregate(ids, values):
    order = np.lexsort((ids[:, 1], ids[:, 0]))
    boundaries = np.r_[0, np.flatnonzero(np.diff(ids[order, 0])) + 1, len(order)]
    tracks = [order[a:b] for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)]
    yield "window", values
    for size in BLOCKS:
        yield f"block-{size}", np.stack([
            values[track[start:start + size]].mean(axis=0)
            for track in tracks for start in range(0, len(track), size)
        ])
    yield "trajectory", np.stack([values[track].mean(axis=0) for track in tracks])
    yield "task", values.mean(axis=0, keepdims=True)


def snr(values):
    variance = 0.0
    mean = values.mean(axis=0, dtype=np.float64)
    for start in range(0, len(values), 4096):
        residual = values[start:start + 4096] - mean
        variance += np.einsum("ij,ij->", residual, residual)
    variance /= len(values)
    signal = float(mean @ mean)
    return dict(units=len(values), signal=signal, noise=variance,
                snr=signal / variance if variance > 0 else None)


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm else None


def describe(paths, task_ids, count, dest, logger):
    signal_rows, directions = [], []
    for task in range(1, count + 1):
        code = f"{task:02d}"
        for point, path in zip(POINTS, paths, strict=True):
            means = {}
            for domain in ("history", "test"):
                ids = task_ids[f"{code}_{domain}"]
                values = cached_vectors(path / domain / f"{code}.npz", ids)
                means[domain] = values.mean(axis=0)
                for granularity, units in aggregate(ids, values):
                    signal_rows.append(dict(task=code, point=point, domain=domain,
                                            granularity=granularity, **snr(units)))
                if domain == "history":
                    left, right = split_rows(len(values))
                    half = cosine(values[left].mean(axis=0), values[right].mean(axis=0))
                del values
            directions.append(dict(task=code, point=point, half_direction_cosine=half,
                                   history_test_direction_cosine=cosine(means["history"], means["test"])))
        logger.info("stage=task-summary task=%d/%d", task, count)
    csv_write(dest / "snr.csv", signal_rows)
    csv_write(dest / "direction.csv", directions)
    (dest / "descriptive").mkdir(exist_ok=True)
    complete(dest / "descriptive")


def half_max_scores(banks, norms, refs, ref_norms, valid, halves):
    result = np.empty((2, len(banks[0])), dtype=np.float32)
    labels = torch.zeros(len(valid), dtype=torch.bool, device="cuda")
    labels[halves[1]] = True
    for start in range(0, len(banks[0]), CANDIDATE_TILE):
        stop = min(start + CANDIDATE_TILE, len(banks[0]))
        source = [bank[start:stop].float() for bank in banks]
        s_norm = [norm[start:stop] for norm in norms]
        accum = torch.full((2, stop - start), -torch.inf, device="cuda")
        for first in range(0, len(valid), REFERENCE_TILE):
            last = min(first + REFERENCE_TILE, len(valid))
            sims = []
            for a, b, na, nb in zip(source, refs, s_norm, ref_norms, strict=True):
                dot = a @ b[first:last].T
                dot /= na[:, None].clamp_min(1e-30)
                dot /= nb[first:last].clamp_min(1e-30)
                sims.append(dot.clamp_(-1, 1))
            combined = (sims[0] + sims[1]) * .5
            members = labels[first:last]
            eligible = valid[first:last]
            for half, mask in enumerate((eligible & ~members, eligible & members)):
                best = combined.masked_fill(~mask, -torch.inf).amax(dim=1)
                accum[half] = torch.maximum(accum[half], best)
        accum[:, (s_norm[0] == 0) | (s_norm[1] == 0)] = -torch.inf
        result[:, start:stop] = accum.cpu().numpy()
    return result


def ranking(paths, task_ids, count, dest, logger):
    cache_dest = destination(CACHE)
    preflight = destination(DATA_BATCH)
    cfg = configuration()
    budget = json.loads((preflight / "manifest.json").read_text())["selection_count"]
    manifest = json.loads((cache_dest / "manifest.json").read_text())
    pending = [code for code in (f"{i:02d}" for i in range(1, count + 1))
               if not (dest / "ranking" / code / ".complete").is_file()]
    if pending:
        with stage(logger, "source-bank"):
            with np.load(preflight / "source_window_ids.npz", allow_pickle=False) as archive:
                banks, norms = source_bank(paths, archive["ids"], manifest["shard_rows"],
                                           cfg["projection_dimension"])
    started = time.monotonic()
    completed_windows = 0
    total_windows = sum(len(task_ids[f"{code}_history"]) for code in pending)
    for code in pending:
        with stage(logger, f"rank-{code}"):
            ids = task_ids[f"{code}_history"]
            refs, ref_norms, valid = reference_bank(paths, code, ids)
            halves = split_rows(len(ids))
            scores = half_max_scores(banks, norms, refs, ref_norms, valid, halves)
            common = np.flatnonzero(np.isfinite(scores).all(axis=0))
            if len(common) < budget:
                raise ValueError(f"Insufficient valid candidate rows for task {code}")
            top = [common[ranked_prefix(values[common], budget)] for values in scores]
            shared = int(np.intersect1d(*top, assume_unique=True).size)
            target = dest / "ranking" / code
            target.mkdir(parents=True, exist_ok=True)
            write_json(target / "result.json", dict(
                task=code, half_a_windows=len(halves[0]), half_b_windows=len(halves[1]),
                common_candidates=len(common), spearman=float(spearmanr(*scores[:, common]).statistic),
                top_k=budget, top_intersection=shared, jaccard=shared / (2 * budget - shared)))
            complete(target)
        completed_windows += len(ids)
        elapsed = time.monotonic() - started
        logger.info("stage=progress reference_windows=%d/%d eta=%s",
                    completed_windows, total_windows,
                    format_duration(elapsed * (total_windows - completed_windows) / completed_windows))
    reports = [json.loads((dest / "ranking" / f"{i:02d}" / "result.json").read_text())
               for i in range(1, count + 1)]
    csv_write(dest / "rank_stability.csv", reports)
    complete(dest / "ranking")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking", action="store_true")
    args = parser.parse_args()
    dest = destination(BATCH)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-reference-stability", PROJECT, "reference-stability", "setup",
                              script_stage_format=True)
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    count = len(configuration()["task_definitions"])
    paths = [destination(CACHE) / f"ckpt-{point}" for point in POINTS]
    logger.info("stage=config seed=%d checkpoints=%s tasks=%d ranking=%s",
                SEED, POINTS, count, args.ranking)
    with np.load(destination(DATA_BATCH) / "task_window_ids.npz", allow_pickle=False) as task_ids:
        if args.ranking:
            ranking(paths, task_ids, count, dest, logger)
        else:
            describe(paths, task_ids, count, dest, logger)
    if all((dest / part / ".complete").is_file() for part in ("descriptive", "ranking")):
        complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
