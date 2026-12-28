"""Select source windows through statistical, temporal, and spectral neighborhoods."""
import argparse
import time

import numpy as np
from scipy.spatial import cKDTree

from preflight import BATCH as DATA, PROJECT, configuration, destination, save_indices, source_data
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from scripts.tools.exp_runtime.run import complete, stage, write_json


BATCH = "gbds1225-rq1-1/chronos-ts-attr-selection-v1"
PILOT = "gbds1225-t3/chronos-ts-attr-small-v1"
from baselines.ts_attr.algorithms import (
    FEATURES,
    attribute_rows,
    extract_attribute_features as features,
    round_robin_neighborhoods as neighborhoods,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    began = time.monotonic()
    cfg = configuration()
    dest = destination(PILOT if args.pilot else BATCH)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-ts-attr", PROJECT, dest.name, "setup", script_stage_format=True)
    source, _, _ = source_data(cfg)
    preflight = destination(DATA)
    if args.pilot:
        with np.load(preflight / "subpool_20k.npz", allow_pickle=False) as archive:
            rows = archive["rows"]
            np.testing.assert_array_equal(source.ids[rows], archive["ids"])
        tasks = (7, 3, 25, 9)
    else:
        rows = np.arange(len(source))
        tasks = range(1, 33)
    budget = len(rows) // 100 if args.pilot else cfg["source_definition"]["selection_count"]
    logger.info("stage=config rows=%d budget=%d attributes=%d", len(rows), budget, len(FEATURES))
    with stage(logger, "source-attributes"):
        blocks = []
        for start in range(0, len(rows), 16384):
            stop = min(start + 16384, len(rows))
            blocks.append(features(source, rows[start:stop]))
            logger.info("stage=attributes windows=%d/%d eta=%s", stop, len(rows),
                        format_duration((time.monotonic() - began) * (len(rows) - stop) / stop))
        source_features = np.concatenate(blocks)
        mean = source_features.mean(0, dtype=np.float64)
        scale = source_features.std(0, dtype=np.float64)
        scale[scale < 1e-12] = 1
        index = cKDTree((source_features - mean) / scale)
    for task in tasks:
        code = f"{task:02d}"
        folder = dest / code
        if (folder / ".complete").is_file():
            continue
        folder.mkdir(exist_ok=True)
        with stage(logger, f"query-{code}"):
            case = cfg["task_definitions"][task - 1]
            history, _, _, _ = read_task(case["definition"], cfg, history_only=True)
            with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(history.ids, archive[f"{code}_history"])
            query = (features(history, np.arange(len(history))) - mean) / scale
            selected = rows[neighborhoods(index, query, budget)]
            if len(np.unique(selected)) != budget:
                raise ValueError("Unexpected duplicate nearest-neighbor selections")
            save_indices(folder / "ts-attr.npz", rows=selected, ids=source.ids[selected])
            complete(folder)
    write_json(dest / "manifest.json", dict(
        source_windows=len(rows), budget=budget, attributes=FEATURES, tasks=list(tasks),
        distance="Euclidean after source feature standardization; unique neighbors in reference order",
        method="Window-level adaptation of TS-Attr neighborhoods with a compact feature set",
        canonical_url="https://doi.org/10.1109/ICASSP55912.2026.11462456"))
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - began), dest)


if __name__ == "__main__":
    main()
