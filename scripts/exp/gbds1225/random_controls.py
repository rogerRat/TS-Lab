"""Materialize RQ1.1 random controls and the random half of the RQ3.4 matrix."""
from bisect import bisect_left
import json
import time

import numpy as np

from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, save_indices
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.run import complete, stage, write_json


RQ1_BATCH = "gbds1225-rq1-1/random-indices-v1"
RQ3_BATCH = "gbds1225-rq3-4/random-overlap-controls-v1"


def disjoint_rows(ids, order, length, count):
    """Greedily accept nonintersecting half-open intervals on each trajectory."""
    starts_by_series = {}
    chosen = []
    for row in order:
        trajectory, start = ids[row]
        found = starts_by_series.setdefault(int(trajectory), [])
        pos = bisect_left(found, start)
        if pos and found[pos - 1] + length > start:
            continue
        if pos < len(found) and start + length > found[pos]:
            continue
        found.insert(pos, int(start))
        chosen.append(row)
        if len(chosen) == count:
            return np.asarray(chosen, dtype=np.int64)
    raise ValueError("Candidate order cannot fill the non-overlap budget")


def main():
    cfg = configuration()
    preflight = destination(DATA_BATCH)
    if not (preflight / ".complete").is_file():
        raise ValueError("Complete the data audit first")
    logger = configure_logger("gbds1225-random-controls", PROJECT, "random-controls", "config",
                              script_stage_format=True)
    started = time.monotonic()
    report = json.loads((preflight / "manifest.json").read_text())
    count = report["selection_count"]
    with np.load(preflight / "source_window_ids.npz", allow_pickle=False) as file:
        ids = file["ids"]
    n = len(ids)
    logger.info("stage=config population=%d budget=%d seeds=%s", n, count, cfg["training_seeds"])
    for batch, seeds in ((RQ1_BATCH, cfg["training_seeds"]), (RQ3_BATCH, [0])):
        dest = destination(batch)
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / ".complete").is_file():
            logger.info("stage=summary existing_output=%s", dest)
            continue
        interval = cfg["context"] + cfg["horizon"]
        details = []
        for seed in seeds:
            with stage(logger, f"{batch}/seed-{seed}"):
                order = np.random.default_rng(seed).permutation(n)
                controls = {"uniform": order[:count]}
                if batch == RQ3_BATCH:
                    controls["nonoverlap"] = disjoint_rows(ids, order, interval, count)
                for label, rows in controls.items():
                    if len(rows) != count or len(np.unique(rows)) != count:
                        raise ValueError("Random control did not fill its unique-window budget")
                    selected = ids[rows]
                    ordered = selected[np.lexsort((selected[:, 1], selected[:, 0]))]
                    adjacent = ordered[1:, 0] == ordered[:-1, 0]
                    overlaps = int((adjacent & (np.diff(ordered[:, 1]) < interval)).sum())
                    if label == "nonoverlap" and overlaps:
                        raise ValueError("Full-window non-overlap check failed")
                    save_indices(dest / f"{label}-seed-{seed}.npz", rows=rows, ids=selected)
                    details.append(dict(method=label, seed=seed, windows=len(rows),
                                        trajectories=int(np.unique(selected[:, 0]).size),
                                        adjacent_overlaps=overlaps))
        write_json(dest / "manifest.json", dict(batch=batch, source_batch=DATA_BATCH,
                                               budget=count, cells=details))
        complete(dest)
        logger.info("stage=summary elapsed=%s output=%s",
                    format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
