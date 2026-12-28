"""Prepare the upper-half selection and its matched Chronos-2 training queue."""
import fcntl
import json
import time

import numpy as np

from preflight import BATCH as DATA_BATCH, PROJECT, ROOT, configuration, destination, save_indices
from configs.logger import configure_logger, format_duration
from queue_plan import OBSERVATIONS, SCORES, cell
from scripts.tools.exp_runtime.run import stage, write_json


BATCH = "gbds1225-rq2-1/chronos-bot-half-filter-v1"
SELECTION = "point500-bot-half-filter.npz"


def prepare(logger):
    started = time.monotonic()
    output = destination(BATCH)
    preflight = destination(DATA_BATCH)
    budget = json.loads((preflight / "manifest.json").read_text())["selection_count"]
    cfg = configuration()
    seed = cfg["projection_seed"]
    tasks = len(cfg["task_definitions"])
    logger.info("stage=setup tasks=%d budget=%d seed=%d slots=4", tasks, budget, seed)
    with np.load(preflight / "source_window_ids.npz", allow_pickle=False) as archive:
        ids = archive["ids"]
    jobs = []
    inventory = []
    for number in range(1, tasks + 1):
        code = f"{number:02d}"
        folder = destination(f"{SCORES}/{code}")
        with stage(logger, f"select-{code}"):
            if not (folder / ".complete").is_file():
                raise FileNotFoundError(f"Unfinished source scores: {folder}")
            with np.load(folder / "scores.npz", allow_pickle=False) as archive:
                point500 = archive["scores"][3]
            if point500.shape != (len(ids),):
                raise ValueError(f"Score and candidate lengths differ for task {code}")
            valid = np.flatnonzero(np.isfinite(point500))
            ordered = valid[np.lexsort((valid, point500[valid]))]
            upper_half = np.concatenate(np.array_split(ordered, 10)[5:])
            rows = np.random.default_rng(seed).choice(upper_half, budget, replace=False)
            path = folder / SELECTION
            if path.exists():
                with np.load(path, allow_pickle=False) as previous:
                    np.testing.assert_array_equal(previous["rows"], rows)
                    np.testing.assert_array_equal(previous["ids"], ids[rows])
            else:
                save_indices(path, rows=rows, ids=ids[rows])
            inventory.append(dict(task=code, eligible=len(upper_half), selected=len(rows),
                                  valid=len(valid), min_selected_score=float(point500[rows].min())))
        selection = f"{SCORES}/{code}/{SELECTION}"
        jobs.extend([
            cell(BATCH, f"bot-half-filter-inplace-{code}", "selected", 0, task=number,
                 point=500, steps=1000, observe=OBSERVATIONS, selection=selection),
            cell(BATCH, f"bot-half-filter-from-zero-{code}", "selected", 0, task=number,
                 steps=1000, selection=selection),
        ])
        elapsed = time.monotonic() - started
        logger.info("stage=progress tasks=%d/%d eta=%s", number, tasks,
                    format_duration(elapsed * (tasks - number) / number))
    write_json(output / "selections.json", inventory)
    write_json(output / "plan.json", dict(project=str(ROOT), max_slots=4, jobs=jobs, reserved_slots=[]))
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), output)


def main():
    output = destination(BATCH)
    output.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-bot-half-filter", PROJECT, "bot-half-filter", "setup",
                              script_stage_format=True)
    with (output / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(logger)


if __name__ == "__main__":
    main()
