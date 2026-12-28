"""Replay cached SGD gradients into LETS, linear, and matched diagnostic selections."""
import argparse
import fcntl
import json
import time

import numpy as np
from scipy.stats import spearmanr
import torch

from gradient_cache import BATCH as CACHE
from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, save_indices
from configs.logger import configure_logger, format_duration
from random_controls import disjoint_rows
from model_protocol import MOIRAI_CACHE, MOIRAI_SCORES, add_model_argument, config_for
from scripts.tools.exp_runtime.run import complete, replace_or_check_json, stage, write_json
from scripts.tools.exp_runtime.scoring import ranked_prefix


BATCH = "gbds1225-rq1-2/chronos-let-score-v1"
ZERO_BATCH = "gbds1225-rq2-3/chronos-point0-score-v1"
POINTS = (100, 500)
CANDIDATE_TILE = 16384
REFERENCE_TILE = 512


def decoded(bits, device="cuda"):
    return torch.from_numpy(bits).view(torch.bfloat16).to(device=device)


def source_bank(paths, source_ids, shard_rows, dimension):
    banks = [
        torch.empty((len(source_ids), dimension), device="cuda", dtype=torch.bfloat16)
        for _ in paths
    ]
    for start in range(0, len(source_ids), shard_rows):
        end = min(start + shard_rows, len(source_ids))
        for bank, path in zip(banks, paths, strict=True):
            with np.load(path / "source" / f"{start:08d}.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["ids"], source_ids[start:end])
                bank[start:end].copy_(decoded(data["sketches_bf16"]))
    norms = []
    for bank in banks:
        norm = torch.empty(len(source_ids), device="cuda")
        for start in range(0, len(source_ids), CANDIDATE_TILE):
            end = min(start + CANDIDATE_TILE, len(source_ids))
            norm[start:end] = torch.linalg.vector_norm(bank[start:end].float(), dim=1)
        norms.append(norm)
    return banks, norms


def reference_bank(paths, code, expected, device="cuda"):
    banks = []
    for path in paths:
        with np.load(path / "history" / f"{code}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], expected)
            banks.append(decoded(data["sketches_bf16"], device=device).float())
    norms = [torch.linalg.vector_norm(bank, dim=1) for bank in banks]
    valid = torch.stack([norm > 0 for norm in norms]).all(dim=0)
    if not valid.any():
        raise ValueError(f"No valid reference gradients for {code}")
    return banks, norms, valid


def score(banks, norms, refs, ref_norms, ref_valid):
    count = len(banks[0])
    scores = np.empty((4, count), dtype=np.float32)
    common_count = ref_valid.sum()
    point_count = (ref_norms[1] > 0).sum()
    if not point_count:
        raise ValueError("No valid ckpt-500 references")
    for start in range(0, count, CANDIDATE_TILE):
        end = min(start + CANDIDATE_TILE, count)
        source = [bank[start:end].float() for bank in banks]
        s_norm = [norm[start:end] for norm in norms]
        accum = torch.zeros((4, end - start), device="cuda")
        accum[0].fill_(-torch.inf)
        accum[3].fill_(-torch.inf)
        for first in range(0, len(refs[0]), REFERENCE_TILE):
            last = min(first + REFERENCE_TILE, len(refs[0]))
            eligible = ref_valid[first:last]
            point_valid = ref_norms[1][first:last] > 0
            a = source[0] @ refs[0][first:last].T
            b = source[1] @ refs[1][first:last].T
            accum[2] += (a[:, eligible] + b[:, eligible]).sum(dim=1)
            cosine_a = a / s_norm[0][:, None].clamp_min(1e-30) / ref_norms[0][first:last].clamp_min(1e-30)
            cosine_b = b / s_norm[1][:, None].clamp_min(1e-30) / ref_norms[1][first:last].clamp_min(1e-30)
            cosine_b.clamp_(-1, 1)
            b_max = cosine_b.masked_fill(~point_valid, -torch.inf).amax(dim=1)
            accum[3] = torch.maximum(accum[3], b_max)
            combined = (cosine_a.clamp_(-1, 1) + cosine_b) * 0.5
            accum[0] = torch.maximum(accum[0], combined.masked_fill(~eligible, -torch.inf).amax(dim=1))
            accum[1] += combined.masked_fill(~eligible, 0).sum(dim=1)
        accum[1] /= common_count
        accum[2] /= 2 * common_count
        accum[:3, (s_norm[0] == 0) | (s_norm[1] == 0)] = -torch.inf
        accum[3, s_norm[1] == 0] = -torch.inf
        scores[:, start:end] = accum.cpu().numpy()
    return scores


def score_single(bank, norm, refs, ref_norm, ref_valid):
    if not ref_valid.any():
        raise ValueError("No nonzero single-checkpoint reference gradients")
    count = len(bank)
    output = np.empty(count, dtype=np.float32)
    for start in range(0, count, CANDIDATE_TILE):
        end = min(start + CANDIDATE_TILE, count)
        source = bank[start:end].float()
        s_norm = norm[start:end]
        best = torch.full((end - start,), -torch.inf, device="cuda")
        for first in range(0, len(refs), REFERENCE_TILE):
            last = min(first + REFERENCE_TILE, len(refs))
            cosine = source @ refs[first:last].T
            cosine /= s_norm[:, None].clamp_min(1e-30)
            cosine /= ref_norm[first:last].clamp_min(1e-30)
            cosine.clamp_(-1, 1).masked_fill_(~ref_valid[first:last], -torch.inf)
            best = torch.maximum(best, cosine.amax(dim=1))
        best[s_norm == 0] = -torch.inf
        output[start:end] = best.cpu().numpy()
    return output


def save_trajectory_quota(folder, ids, best):
    tracks, quota = np.unique(ids[best, 0], return_counts=True)
    cut = np.searchsorted(ids[:, 0], np.r_[tracks, ids[-1, 0] + 1], side="left")
    ends = np.searchsorted(ids[:, 0], tracks, side="right")
    for b in (0, 1, 2):
        rng = np.random.default_rng(b)
        rows = np.concatenate([rng.choice(end - first, n, replace=False) + first
                               for first, end, n in zip(cut[:-1], ends, quota, strict=True)])
        save_indices(folder / f"trajectory-quota-seed-{b}.npz", rows=rows, ids=ids[rows])


def save_selections(folder, ids, scores, budget, interval, seed):
    methods = ("max-cos", "linear-cos", "linear-dot", "point500-max-cos")
    for label, values in zip(methods, scores, strict=True):
        if np.isfinite(values).sum() < budget:
            raise ValueError(f"Insufficient valid candidates for {label}")
        selected = ranked_prefix(values, budget)
        save_indices(folder / f"{label}.npz", rows=selected, ids=ids[selected])
    with np.load(folder / "max-cos.npz", allow_pickle=False) as selected:
        best = selected["rows"]
    finite = np.flatnonzero(np.isfinite(scores[0]))
    ordered = finite[np.lexsort((finite, -scores[0][finite]))]
    unique_window = disjoint_rows(ids, ordered, interval, budget)
    save_indices(folder / "max-cos-nonoverlap.npz", rows=unique_window, ids=ids[unique_window])
    save_trajectory_quota(folder, ids, best)
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(np.isfinite(scores[3]))
    ordered = valid[np.lexsort((valid, scores[3][valid]))]
    deciles = np.array_split(ordered, 10)
    for i, decile in enumerate(deciles, 1):
        rows = rng.choice(decile, budget, replace=False)
        save_indices(folder / f"point500-d{i}.npz", rows=rows, ids=ids[rows])
    rows = rng.choice(np.concatenate(deciles[1:]), budget, replace=False)
    save_indices(folder / "point500-bottom-filter.npz", rows=rows, ids=ids[rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-zero", action="store_true")
    parser.add_argument("--tasks", type=int, choices=range(1, 33), nargs="+", default=list(range(1, 33)))
    add_model_argument(parser)
    args = parser.parse_args()
    if args.model == "moirai" and args.point_zero:
        parser.error("The Moirai formal design uses the two warmed score checkpoints.")
    torch.set_num_threads(1)
    # TF32 inputs represent decoded BF16 values exactly, with FP32 accumulation.
    torch.backends.cuda.matmul.allow_tf32 = True
    started = time.monotonic()
    cfg = config_for(args.model)
    preflight = destination(DATA_BATCH)
    batch = ZERO_BATCH if args.point_zero else BATCH
    if args.model == "moirai":
        batch = MOIRAI_SCORES
    points = (0,) if args.point_zero else POINTS
    output = destination(batch)
    cache_batch = CACHE if args.model == "chronos" else MOIRAI_CACHE
    cache = destination(cache_batch)
    paths = [cache / f"ckpt-{p}" for p in points]
    if not all((path / ".complete").is_file() for path in paths):
        raise RuntimeError("Source and reference caches are required before scoring")
    manifest = json.loads((cache / "manifest.json").read_text())
    report = json.loads((preflight / "manifest.json").read_text())
    logger = configure_logger("gbds1225-score-cache", PROJECT, "score-cache", "setup", script_stage_format=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replace_or_check_json(output / "manifest.json", dict(
            batch=batch, cache=cache_batch, points=list(points), data_batch=DATA_BATCH,
            reference="full_safe_history", budget=report["selection_count"], seed=cfg["projection_seed"],
            methods=["point0-max-cos"] if args.point_zero else
            ["max-cos", "linear-cos", "linear-dot", "point500-max-cos"] if args.model == "chronos" else
            ["max-cos", "linear-cos", "linear-dot"],
            stored_input="bf16", score="fp32"))
        waiting = [n for n in args.tasks if not (output / f"{n:02d}" / ".complete").is_file()]
        if not waiting:
            if all((output / f"{n:02d}" / ".complete").is_file() for n in range(1, 33)):
                complete(output)
            return
        with np.load(preflight / "source_window_ids.npz", allow_pickle=False) as file:
            ids = file["ids"]
        with stage(logger, "load-source"):
            banks, norms = source_bank(paths, ids, manifest["shard_rows"], manifest["projection"])
        with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as task_ids:
            begin = time.monotonic()
            for n, ordinal in enumerate(waiting, 1):
                code = f"{ordinal:02d}"
                folder = output / code
                folder.mkdir(parents=True, exist_ok=True)
                with stage(logger, f"score-{code}"):
                    refs, scales, valid = reference_bank(paths, code, task_ids[f"{code}_history"])
                    if args.point_zero:
                        vector = score_single(banks[0], norms[0], refs[0], scales[0], valid)
                        if np.isfinite(vector).sum() < report["selection_count"]:
                            raise ValueError("Insufficient valid ckpt-0 candidates")
                        selected = ranked_prefix(vector, report["selection_count"])
                        save_indices(folder / "point0-max-cos.npz", rows=selected, ids=ids[selected])
                        previous = destination(BATCH) / code / "scores.npz"
                        with np.load(previous, allow_pickle=False) as archived:
                            warm = archived["scores"][3]
                        comparable = np.isfinite(warm) & np.isfinite(vector)
                        k = report["selection_count"]
                        if comparable.sum() < k:
                            raise ValueError("Insufficient shared nonzero candidates for the ranking audit")
                        old_top = ranked_prefix(warm[comparable], k)
                        new_top = ranked_prefix(vector[comparable], k)
                        write_json(folder / "rank_audit.json", dict(
                            common_candidates=int(comparable.sum()),
                            spearman=float(spearmanr(vector[comparable], warm[comparable]).statistic),
                            shared_top_k=int(np.intersect1d(old_top, new_top).size),
                            k=k))
                        values = vector[None, :]
                    else:
                        values = score(banks, norms, refs, scales, valid)
                        if args.model == "chronos":
                            save_selections(folder, ids, values, report["selection_count"],
                                            cfg["context"] + cfg["horizon"], cfg["projection_seed"])
                        else:
                            for method, vector in zip(("max-cos", "linear-cos", "linear-dot"), values[:3], strict=True):
                                if np.isfinite(vector).sum() < report["selection_count"]:
                                    raise ValueError(f"Insufficient eligible Moirai gradients for {method}")
                                selected = ranked_prefix(vector, report["selection_count"])
                                save_indices(folder / f"{method}.npz", rows=selected, ids=ids[selected])
                            max_rows = ranked_prefix(values[0], report["selection_count"])
                            save_trajectory_quota(folder, ids, max_rows)
                    del refs, scales, valid
                    save_indices(folder / "scores.npz", scores=values)
                    write_json(folder / "scoring.json", dict(
                        valid_candidates=[int(np.isfinite(a).sum()) for a in values],
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
                    complete(folder)
                logger.info("stage=progress tasks=%d/%d eta=%s", n, len(waiting),
                            format_duration((time.monotonic() - begin) * (len(waiting) - n) / n))
        if all((output / f"{n:02d}" / ".complete").is_file() for n in range(1, 33)):
            complete(output)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), output)


if __name__ == "__main__":
    main()
