"""Replay the long-warmup checkpoints for the eight prespecified Chronos tasks."""
import json
import time

import numpy as np
import torch

from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, save_indices
from configs.logger import configure_logger, format_duration
from gradient_cache import BATCH as CACHE
from scripts.tools.exp_runtime.run import complete, stage, write_json
from score_cache import reference_bank, score, source_bank
from scripts.tools.exp_runtime.scoring import ranked_prefix


BATCH = "gbds1225-rq1-2/chronos-long-warmup-score-v1"
POINTS = (4000, 6000)
TASKS = (3, 7, 9, 18, 23, 25, 26, 31)


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = configuration()
    preflight = destination(DATA_BATCH)
    output = destination(BATCH)
    output.mkdir(parents=True, exist_ok=True)
    cache = destination(CACHE)
    paths = [cache / f"ckpt-{point}" for point in POINTS]
    if not all((path / ".complete").is_file() for path in paths):
        raise FileNotFoundError("Long-warmup gradient caches are incomplete")
    manifest = json.loads((cache / "manifest.json").read_text())
    budget = json.loads((preflight / "manifest.json").read_text())["selection_count"]
    logger = configure_logger("gbds1225-long-warmup-score", PROJECT, "long-warmup-score", "setup",
                              script_stage_format=True)
    logger.info("stage=config points=%s tasks=%s budget=%d", POINTS, TASKS, budget)
    pending = [f"{task:02d}" for task in TASKS if not (output / f"{task:02d}/.complete").is_file()]
    if pending:
        with stage(logger, "source-bank"):
            with np.load(preflight / "source_window_ids.npz", allow_pickle=False) as archive:
                ids = archive["ids"]
            banks, norms = source_bank(paths, ids, manifest["shard_rows"], cfg["projection_dimension"])
        with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as task_ids:
            started = time.monotonic()
            done = 0
            total = sum(len(task_ids[f"{code}_history"]) for code in pending)
            for code in pending:
                with stage(logger, f"score-{code}"):
                    expected = task_ids[f"{code}_history"]
                    refs, ref_norms, valid = reference_bank(paths, code, expected)
                    scores = score(banks, norms, refs, ref_norms, valid)[0]
                    if np.isfinite(scores).sum() < budget:
                        raise ValueError(f"Insufficient valid candidates for task {code}")
                    rows = ranked_prefix(scores, budget)
                    target = output / code
                    target.mkdir(parents=True, exist_ok=True)
                    save_indices(target / "max-cos.npz", rows=rows, ids=ids[rows])
                    save_indices(target / "scores.npz", scores=scores)
                    complete(target)
                done += len(expected)
                logger.info("stage=progress reference_windows=%d/%d eta=%s", done, total,
                            format_duration((time.monotonic() - started) * (total - done) / done))
    write_json(output / "manifest.json", dict(points=POINTS, tasks=TASKS, cache=CACHE, budget=budget))
    complete(output)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - start), output)


if __name__ == "__main__":
    main()
