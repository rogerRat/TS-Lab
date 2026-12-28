"""Check exact containment between candidate and benchmark raw trajectories."""
from collections import defaultdict
import json
import time

import numpy as np

from preflight import PROJECT, configuration, destination
from configs.logger import configure_logger, format_duration
from configs.paths import project_path
from scripts.tools.exp_runtime.formal import read_task
from scripts.tools.exp_runtime.run import complete, stage, write_json


BATCH = "gbds1225-check1/exact-containment-v1"


def candidate_series(cfg):
    path = project_path(cfg["source"])
    meta = json.loads((path / "manifest.json").read_text())["trajectories"]
    offsets = np.load(path / "offsets.npy", mmap_mode="r")
    values = np.load(path / "values.npy", mmap_mode="r")
    return [(dict(library=row["source"], ordinal=i, subset=row["subset"], series_id=row["series_id"]),
             values[offsets[i]:offsets[i + 1]]) for i, row in enumerate(meta)]


def benchmark_series(cfg):
    result = []
    for code, task in enumerate(cfg["task_definitions"], 1):
        history, _, _, details = read_task(task["definition"], cfg)
        for i, detail in enumerate(details):
            left, right = history.offsets[i:i + 2]
            result.append((dict(library=task["definition"]["benchmark"], task=f"{code:02d}",
                                ordinal=i, item_id=detail["item_id"], channel=detail["channel"]),
                           history.values[left:right]))
    return result


def anchors(series):
    index = defaultdict(list)
    for identity, values in series:
        finite = np.flatnonzero(np.isfinite(values))
        if len(values) < 64 or not len(finite):
            continue
        anchor = finite[np.argmax(np.abs(values[finite]))]
        points = np.unique(np.r_[finite[0], finite[len(finite) // 2], finite[-1]])
        index[values[anchor]].append((identity, values, anchor, points))
    keys = np.array(sorted(index), dtype=np.float32)
    return index, keys


def contained(needles, haystacks, logger, phase):
    index, keys = anchors(needles)
    if not len(keys):
        raise ValueError("No anchor values")
    start = time.monotonic()
    hits = []
    for i, (identity, values) in enumerate(haystacks, 1):
        slot = np.searchsorted(keys, values).clip(max=len(keys)-1)
        indices = np.flatnonzero(keys[slot] == values)
        by_key = defaultdict(list)
        for at in indices:
            by_key[slot[at]].append(at)
        for loc, positions in by_key.items():
            for inner, sequence, anchor, points in index[keys[loc]]:
                starts = np.asarray(positions) - anchor
                starts = starts[(starts >= 0) & (starts + len(sequence) <= len(values))]
                for point in points:
                    starts = starts[values[starts + point] == sequence[point]]
                for candidate in starts:
                    if np.array_equal(values[candidate:candidate + len(sequence)], sequence,
                                      equal_nan=True):
                        hits.append(dict(inner=inner, outer=identity, start=int(candidate),
                                         length=len(sequence)))
                        break
        if i % 1000 == 0 or i == len(haystacks):
            logger.info("stage=%s progress=%d/%d eta=%s", phase, i, len(haystacks),
                        format_duration((time.monotonic() - start) * (len(haystacks) - i) / i))
    return hits


def main():
    cfg = configuration()
    dest = destination(BATCH)
    logger = configure_logger("gbds1225-containment-audit", PROJECT, "exact-containment-v1", "config",
                              script_stage_format=True)
    started = time.monotonic()
    logger.info("stage=config batch=%s output=%s min_needle_length=64", BATCH, dest)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".complete").is_file():
        logger.info("stage=summary existing_output=%s", dest)
        return
    with stage(logger, "input"):
        candidates = candidate_series(cfg)
        benchmarks = benchmark_series(cfg)
    reaches = {}
    for label, needles, haystacks in (("candidate-in-benchmark", candidates, benchmarks),
                                     ("benchmark-in-candidate", benchmarks, candidates)):
        with stage(logger, label):
            reaches[label] = contained(needles, haystacks, logger, label)
    write_json(dest / "overlap_audit.json", dict(
        scope="One exact containment location per ordered trajectory pair, min length 64",
        candidates=len(candidates), benchmarks=len(benchmarks), matches=reaches,
        elapsed_seconds=time.monotonic() - started))
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
