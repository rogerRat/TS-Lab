"""Build the GBDS1225 source, reference, and shared candidate index."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from configs.logger import configure_logger, format_duration
from configs.paths import output_path, project_path
from scripts.tools.exp_runtime.data import WindowPool, read_source
from scripts.tools.exp_runtime.formal import read_task
from scripts.tools.exp_runtime.run import complete, stage, write_json
from scripts.tools.exp_runtime.scoring import round_robin, unit_rows


PROJECT = "gbds1225"
BATCH = "gbds1225-check1/data-contract-v1"


def configuration():
    folder = ROOT / "configs/exp" / PROJECT
    cfg = {**yaml.safe_load((folder / "data.yaml").read_text()),
           **yaml.safe_load((folder / "chronos2.yaml").read_text())}
    contract = yaml.safe_load((ROOT / cfg["source_contract"]).read_text())
    aligned = dict(
        source=contract["dataset_path"], context=contract["context"], horizon=contract["horizon"],
        source_stride=contract["source_stride"], complete_source_windows=contract["complete_source_windows"],
        selection_percent=contract["selection_percent"],
    )
    if any(cfg[key] != value for key, value in aligned.items()):
        raise ValueError("GBDS1225 configuration differs from the project src-8192 contract")
    if contract["manifest_path"] != f"{contract['dataset_path']}/manifest.json":
        raise ValueError("Source manifest does not belong to the contracted dataset")
    return {**cfg, **aligned, "source_definition": contract}


def destination(batch):
    return output_path(PROJECT, ROOT / "outputs" / PROJECT / batch)


def save_indices(path, **arrays):
    pending = path.with_suffix(".partial")
    with pending.open("wb") as stream:
        np.savez(stream, **arrays)
    pending.replace(path)


class PaddedPool(WindowPool):
    """Use signed starts for left padding without reading neighboring series."""

    def __getitem__(self, rows):
        tracks, starts = self.ids[rows].T
        positions = starts[..., None] + np.arange(self.width)
        indices = self.offsets[tracks][..., None] + np.maximum(positions, 0)
        return np.where(positions >= 0, self.values[indices], np.nan).astype(np.float32)

    def subset(self, rows):
        return PaddedPool(self.values, self.offsets, self.ids[rows], self.width)


def source_data(cfg):
    source_path = project_path(cfg["source"])
    pool, audit = read_source(source_path, cfg)
    if len(pool) != cfg["complete_source_windows"]:
        raise ValueError("Complete source window count changed")
    contract = cfg["source_definition"]
    meta = json.loads(project_path(contract["manifest_path"]).read_text())["trajectories"]
    if len(meta) != contract["trajectories"]:
        raise ValueError("Source trajectory count changed")
    sizes = np.diff(pool.offsets)
    short = np.flatnonzero((sizes > cfg["horizon"]) & (sizes < pool.width))
    excluded = {row["ordinal"] for row in audit["excluded"]}
    padded = [
        (int(i), int(sizes[i] - pool.width)) for i in short
        if i not in excluded and np.isfinite(
            pool.values[pool.offsets[i + 1] - cfg["horizon"]:pool.offsets[i + 1]]
        ).all()
    ]
    ids = np.concatenate((pool.ids, np.asarray(padded, dtype=np.int64).reshape(-1, 2)))
    if len(padded) != contract["short_trajectory_padding_windows"] or len(ids) != contract["total_source_windows"]:
        raise ValueError("Source window counts differ from the project contract")
    order = np.lexsort((ids[:, 1], ids[:, 0]))
    audit.update(short_trajectories=len(short), added_padded=len(padded), eligible=len(ids))
    result = PaddedPool(pool.values, pool.offsets, ids[order], pool.width)
    for i in np.flatnonzero(result.ids[:, 1] < 0)[:4]:
        row = result[i]
        padding = -result.ids[i, 1]
        if not np.isnan(row[:padding]).all() or not np.isfinite(row[-cfg["horizon"]:]).all():
            raise ValueError("Invalid terminal padding")
    return result, meta, audit


def score_pairs(candidates_by_step, references_by_step, metric="cos"):
    """Average aligned pair scores before reducing over reference windows."""
    if metric not in ("cos", "dot"):
        raise ValueError(f"Unknown similarity metric: {metric}")
    total = None
    candidates_valid = np.ones(len(candidates_by_step[0]), dtype=bool)
    refs_valid = np.ones(len(references_by_step[0]), dtype=bool)
    for candidates, refs in zip(candidates_by_step, references_by_step, strict=True):
        if metric == "cos":
            candidates, cv = unit_rows(candidates)
            refs, rv = unit_rows(refs)
            candidates_valid &= cv
            refs_valid &= rv
        pair = candidates @ refs.T
        total = pair if total is None else total + pair
    if not refs_valid.any():
        raise ValueError("No nonzero reference gradients")
    pair = total[:, refs_valid] / len(candidates_by_step)
    pair[~candidates_valid] = -np.inf
    return pair


def scoring_check():
    candidates = [np.array([[0.9, 0.1, np.sqrt(0.18)]]),
                  np.array([[0.1, 0.7, np.sqrt(0.50)]])]
    pair = score_pairs(candidates, [np.eye(3)[:2]] * 2)
    np.testing.assert_allclose(pair, [[0.5, 0.4]])
    np.testing.assert_allclose(pair.max(1), [0.50])
    np.testing.assert_allclose(pair.mean(1), [0.45])
    picked = round_robin(np.array([[0, 1, 2], [0, 2, 1]]), 3, 3)
    np.testing.assert_array_equal(picked, [0, 2, 1])
    return dict(max_cos=float(pair.max()), linear_cos=float(pair.mean()), rr=picked.tolist())


def stratified_rows(pool, meta, count, seed):
    row_library = np.array([item["source"] for item in meta])[pool.ids[:, 0]]
    names, sizes = np.unique(row_library, return_counts=True)
    quota, remainder = np.divmod(sizes * count, len(pool))
    quota[np.argsort(-remainder, kind="stable")[:count - quota.sum()]] += 1
    rng = np.random.default_rng(seed)
    rows = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(row_library == name), n, replace=False)
        for name, n in zip(names, quota, strict=True)]))
    if len(rows) != count or len(np.unique(rows)) != count:
        raise ValueError("Invalid shared subpool")
    return rows, dict(zip(names.tolist(), quota.tolist(), strict=True))


def index_series(groups, identity, values):
    field = [float(values[i]) for i in (0, len(values) // 2, -1)]
    key = (len(values), *(None if np.isnan(v) else v for v in field))
    groups[key].append((identity, values))


def exact_overlaps(groups):
    hits = []
    for members in groups.values():
        for i, (left, values) in enumerate(members):
            for right, other in members[i + 1:]:
                if left["library"] != right["library"] and np.array_equal(
                        values, other, equal_nan=True):
                    hits.append(dict(left=left, right=right))
    return hits


def task_indices(cfg, groups, logger):
    counts, indices = [], {}
    start = time.monotonic()
    for n, task in enumerate(cfg["task_definitions"], 1):
        code = f"{n:02d}"
        history, test, _, details = read_task(task["definition"], cfg)
        if (len(history), len(test)) != (task["history"], task["test"]):
            raise ValueError(f"Frozen task count changed: {code}")
        safe = np.array([row["safe_end"] for row in details])
        first = np.array([row["test_start"] for row in details])
        end = np.array([row["test_end"] for row in details])
        hs, hi = history.ids.T
        ts, ti = test.ids.T
        if (np.any(safe > first) or np.any(hi + history.width > safe[hs])
                or np.any(ti + cfg["context"] < first[ts])
                or np.any(ti + test.width > end[ts])):
            raise ValueError(f"Invalid target boundary: {code}")
        for idx, detail in enumerate(details):
            left, right = history.offsets[idx:idx + 2]
            index_series(groups, dict(library=task["definition"]["benchmark"], task=code,
                                      ordinal=idx, **detail), history.values[left:right])
        rng = np.random.default_rng(cfg["eval_ref_seed"])
        chosen = np.sort(rng.choice(len(history), len(test), replace=False))
        indices.update({f"{code}_history": history.ids, f"{code}_test": test.ids,
                        f"{code}_ref": history.ids[chosen]})
        counts.append(dict(code=code, task=task["id"], history=len(history), test=len(test),
                           ref=len(chosen), series=len(details), gap=sorted(set((first-safe).tolist()))))
        logger.info("stage=tasks progress=%d/32 eta=%s", n,
                    format_duration((time.monotonic() - start) * (32 - n) / n))
    return counts, indices


def main():
    cfg = configuration()
    dest = destination(BATCH)
    logger = configure_logger("gbds1225-preflight", PROJECT, "data-contract-v1", "config",
                              script_stage_format=True)
    started = time.monotonic()
    logger.info("stage=config batch=%s context=%d horizon=%d selection_percent=%d output=%s",
                BATCH, cfg["context"], cfg["horizon"], cfg["selection_percent"], dest)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".complete").exists():
        logger.info("stage=summary existing_output=%s", dest)
        return
    with stage(logger, "scoring"):
        scores = scoring_check()
    with stage(logger, "source"):
        pool, meta, audit = source_data(cfg)
        groups = defaultdict(list)
        for i, item in enumerate(meta):
            left, right = pool.offsets[i:i + 2]
            index_series(groups, dict(library=item["source"], ordinal=i, **item),
                         pool.values[left:right])
        picked, quotas = stratified_rows(pool, meta, 20_000, cfg["projection_seed"])
        save_indices(dest / "subpool_20k.npz", rows=picked, ids=pool.ids[picked])
        save_indices(dest / "source_window_ids.npz", ids=pool.ids)
    with stage(logger, "tasks"):
        tasks, indices = task_indices(cfg, groups, logger)
        counts = {k: sum(item[k] for item in tasks) for k in ("history", "test", "ref")}
        if counts != dict(history=cfg["history_windows"], test=cfg["test_windows"],
                          ref=cfg["test_windows"]):
            raise ValueError(f"Unexpected reference counts: {counts}")
        save_indices(dest / "task_window_ids.npz", **indices)
    with stage(logger, "whole-sequence-overlap"):
        matches = exact_overlaps(groups)
        write_json(dest / "overlap_exact_full_sequences.json", dict(
            scope="Exact full raw arrays across libraries; excludes subsequences and transforms",
            candidates=len(meta), downstream=sum(item["series"] for item in tasks), matches=matches))
    budget = cfg["source_definition"]["selection_count"]
    if budget != len(pool) * cfg["selection_percent"] // 100:
        raise ValueError("Selection budget differs from the contracted fraction")
    write_json(dest / "manifest.json", dict(
        batch=BATCH, task_totals=counts, tasks=tasks, source=audit, selection_count=budget,
        eval_ref_seed=cfg["eval_ref_seed"], subpool_quotas=quotas,
        exact_cross_library_matches=len(matches), score_check=scores))
    complete(dest)
    logger.info("stage=summary source=%d budget=%d overlaps=%d elapsed=%s output=%s",
                len(pool), budget, len(matches), format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
