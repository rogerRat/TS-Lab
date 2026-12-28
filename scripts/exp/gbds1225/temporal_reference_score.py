"""Replay Chronos gradient caches for historical density and test-fold contrasts."""
import json
import time

import numpy as np
import torch

from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, save_indices
from alignment_geometry import load
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from gradient_cache import BATCH as CACHE
from scripts.tools.exp_runtime.run import complete, stage, write_json
from score_cache import CANDIDATE_TILE, POINTS, REFERENCE_TILE, source_bank
from scripts.tools.exp_runtime.scoring import ranked_prefix


BATCH = "gbds1225-rq3/chronos-temporal-reference-score-v1"
HISTORY_ARMS = ("far", "middle", "near", "dense-third", "dense-two-thirds")
FOLD_ARMS = ("signed-a", "signed-b", "abs-a", "abs-b", "recent-a", "recent-b")


def temporal_order(ids, details, width):
    tracks, starts = ids.T
    cuts = np.asarray([row["safe_end"] for row in details])
    return np.lexsort((tracks, starts + width - cuts[tracks]))


def reference_arms(order, test_ids, horizon):
    a, b = np.arange(len(test_ids))[::2], np.arange(1, len(test_ids), 2)
    by_track = test_ids[np.lexsort((test_ids[:, 1], test_ids[:, 0]))]
    if ((np.diff(by_track[:, 0]) == 0) & (np.diff(by_track[:, 1]) < horizon)).any():
        raise ValueError("Test forecast target windows overlap")
    thirds = np.array_split(order, 3)
    dense = [order[np.linspace(0, len(order) - 1, num=count, dtype=np.int64)]
             for count in (len(thirds[0]), len(thirds[0]) + len(thirds[1]))]
    history = dict(zip(HISTORY_ARMS, [*thirds, *dense], strict=True))
    history.update({"recent-a": order[-len(a):], "recent-b": order[-len(b):]})
    future = {"signed-a": a, "signed-b": b, "abs-a": a, "abs-b": b}
    return history, future


def score_arms(banks, norms, ref, groups):
    _, vectors, ref_norms = ref
    valid = (ref_norms[0] > 0) & (ref_norms[1] > 0)
    masks = {}
    for arm, rows in groups.items():
        mask = torch.zeros_like(valid)
        mask[rows] = True
        masks[arm] = mask & valid
    count = len(banks[0])
    result = np.empty((len(masks), count), dtype=np.float32)
    for start in range(0, count, CANDIDATE_TILE):
        stop = min(start + CANDIDATE_TILE, count)
        source = [bank[start:stop].float() for bank in banks]
        source_norms = [norm[start:stop] for norm in norms]
        best = torch.full((len(masks), stop - start), -torch.inf, device="cuda")
        for first in range(0, len(valid), REFERENCE_TILE):
            last = min(first + REFERENCE_TILE, len(valid))
            sims = []
            for s, r, ns, nr in zip(source, vectors, source_norms, ref_norms, strict=True):
                sim = s @ r[first:last].T
                sim /= ns[:, None].clamp_min(1e-30)
                sim /= nr[first:last].clamp_min(1e-30)
                sims.append(sim.clamp_(-1, 1))
            signed = (sims[0] + sims[1]) * .5
            absolute = signed.abs() if any(arm.startswith("abs-") for arm in masks) else signed
            for i, (arm, mask) in enumerate(masks.items()):
                values = absolute if arm.startswith("abs-") else signed
                best[i] = torch.maximum(best[i], values.masked_fill(~mask[first:last], -torch.inf).amax(1))
        best[:, (source_norms[0] == 0) | (source_norms[1] == 0)] = -torch.inf
        result[:, start:stop] = best.cpu().numpy()
    return dict(zip(masks, result, strict=True))


def register(dest, scores, budget, ids):
    for label, values in scores.items():
        if np.isfinite(values).sum() < budget:
            raise ValueError(f"Insufficient candidates for {label}")
        rows = ranked_prefix(values, budget)
        save_indices(dest / f"{label}.npz", rows=rows, ids=ids[rows])


def main():
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = configuration()
    output = destination(BATCH)
    output.mkdir(parents=True, exist_ok=True)
    preflight = destination(DATA_BATCH)
    cache = destination(CACHE)
    manifest = json.loads((cache / "manifest.json").read_text())
    budget = json.loads((preflight / "manifest.json").read_text())["selection_count"]
    logger = configure_logger("gbds1225-temporal-score", PROJECT, "temporal-score", "setup",
                              script_stage_format=True)
    waiting = [(f"{i:02d}", case) for i, case in enumerate(cfg["task_definitions"], 1)
               if not (output / f"{i:02d}" / ".complete").is_file()]
    logger.info("stage=config tasks=%d checkpoints=%s selection_budget=%d", len(waiting), POINTS, budget)
    if waiting:
        with stage(logger, "source-bank"):
            with np.load(preflight / "source_window_ids.npz", allow_pickle=False) as archive:
                ids = archive["ids"]
            banks, norms = source_bank([cache / f"ckpt-{p}" for p in POINTS], ids,
                                       manifest["shard_rows"], cfg["projection_dimension"])
    total = sum(case["history"] + case["test"] for _, case in waiting)
    done = 0
    began = time.monotonic()
    for code, case in waiting:
        with stage(logger, f"score-{code}"):
            history, _, _, details = read_task(case["definition"], cfg, history_only=True)
            ref = load(code, "history")
            test = load(code, "test")
            np.testing.assert_array_equal(history.ids, ref[0].cpu().numpy())
            order = temporal_order(history.ids, details, history.width)
            history_groups, test_groups = reference_arms(order, test[0].cpu().numpy(), cfg["horizon"])
            dest = output / code
            dest.mkdir(exist_ok=True)
            for bank, groups in ((ref, history_groups), (test, test_groups)):
                register(dest, score_arms(banks, norms, bank, groups), budget, ids)
            variance = {}
            for point, gradients in zip(POINTS, ref[1], strict=True):
                means = torch.stack([gradients[history_groups[name]].mean(0) for name in HISTORY_ARMS[:3]])
                units = torch.nn.functional.normalize(means, dim=1)
                variance[str(point)] = float((1 - units.mean(0).square().sum()).clamp_min(0))
            write_json(dest / "manifest.json", dict(
                task=code, history_sizes={k: len(v) for k, v in history_groups.items()},
                test_sizes={k: len(v) for k, v in test_groups.items()}, direction_variance=variance,
                selection_budget=budget, checkpoints=POINTS, future_informed=list(test_groups)))
            complete(dest)
        done += case["history"] + case["test"]
        logger.info("stage=progress windows=%d/%d eta=%s", done, total,
                    format_duration((time.monotonic() - began) * (total - done) / done))
    complete(output)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), output)


if __name__ == "__main__":
    main()
