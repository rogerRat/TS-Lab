"""Replay deterministic Round-Robin cosine on the frozen two-point gradients."""
import argparse
import json
import time

import numpy as np
import torch

from preflight import BATCH as DATA, PROJECT, configuration, destination, save_indices
from configs.logger import configure_logger, format_duration
from gradient_cache import BATCH as CACHE
from model_protocol import MOIRAI_CACHE, MOIRAI_RR, add_model_argument, config_for
from scripts.tools.exp_runtime.run import complete, stage, write_json
from score_cache import CANDIDATE_TILE, POINTS, reference_bank, source_bank


BATCH = "gbds1225-rq1-2/chronos-rr-cos-score-v1"
REFERENCE_BLOCK = 128


from methods.lets.algorithms import pick_rr as _pick_rr, ranking_scores as _ranking_scores


def ranking_scores(banks, norms, refs, ref_norms, order):
    return _ranking_scores(banks, norms, refs, ref_norms, order, tile_size=CANDIDATE_TILE)


def pick_rr(banks, norms, refs, ref_norms, reference_valid, count):
    return _pick_rr(
        banks, norms, refs, ref_norms, reference_valid, count,
        reference_block=REFERENCE_BLOCK, tile_size=CANDIDATE_TILE,
    )


def main():
    began = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_argument(parser)
    args = parser.parse_args()
    cfg = config_for(args.model)
    output = destination(BATCH if args.model == "chronos" else MOIRAI_RR)
    output.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-rr-cos", PROJECT, "rr-cos", "setup", script_stage_format=True)
    preflight = destination(DATA)
    cache = destination(CACHE if args.model == "chronos" else MOIRAI_CACHE)
    paths = [cache / f"ckpt-{point}" for point in POINTS]
    manifest = json.loads((cache / "manifest.json").read_text())
    count = cfg["source_definition"]["selection_count"]
    pending = [(f"{number:02d}", case) for number, case in enumerate(cfg["task_definitions"], 1)
               if not (output / f"{number:02d}" / ".complete").is_file()]
    logger.info("stage=config budget=%d checkpoints=%s tasks=%d", count, POINTS, len(pending))
    if pending:
        with stage(logger, "source-bank"):
            with np.load(preflight / "source_window_ids.npz", allow_pickle=False) as data:
                ids = data["ids"]
            banks, norms = source_bank(paths, ids, manifest["shard_rows"], cfg["projection_dimension"])
    started = time.monotonic()
    work = sum(max(count, case["history"]) for _, case in pending)
    done = 0
    with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as data:
        for code, case in pending:
            with stage(logger, f"rank-{code}"):
                refs, ref_norms, valid = reference_bank(paths, code, data[f"{code}_history"])
                rows = pick_rr(banks, norms, refs, ref_norms, valid, count)
                if len(np.unique(rows)) != count:
                    raise ValueError("Round-Robin generated duplicate window IDs")
                target = output / code
                target.mkdir(exist_ok=True)
                save_indices(target / "rr-cos.npz", rows=rows, ids=ids[rows])
                complete(target)
            done += max(count, case["history"])
            logger.info("stage=progress task=%s eta=%s", code,
                        format_duration((time.monotonic() - started) * (work - done) / done))
    write_json(output / "manifest.json", dict(
        checkpoints=POINTS, budget=count, reference_order="Frozen safe history window order",
        tie_break="Ascending frozen candidate row ID", metric="Mean of checkpoint-specific cosine",
    ))
    complete(output)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - began), output)


if __name__ == "__main__":
    main()
