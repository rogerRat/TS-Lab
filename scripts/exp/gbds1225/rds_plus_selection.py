"""Select from frozen Chronos encoder representations with positional pooling."""
import argparse
import json
import time

import numpy as np
import torch

from preflight import BATCH as DATA, PROJECT, configuration, destination, save_indices, source_data
from chronos_audit import model
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from model_protocol import add_model_argument, config_for
from rr_cos_score import pick_rr
from scripts.tools.exp_runtime.run import complete, stage, write_json


BATCH = "gbds1225-rq1-1/chronos-rds-plus-selection-v1"
PILOT = "gbds1225-t3/chronos-rds-plus-small-v1"
MOIRAI = "gbds1225-rq1-1/moirai-rds-plus-selection-v1"


from baselines.rds_plus.algorithms import extract_rds_features as features, moirai_hidden


def query_features(adapter, pool, batch):
    return features(adapter, pool, np.arange(len(pool)), batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    add_model_argument(parser)
    args = parser.parse_args()
    if args.model == "moirai" and args.pilot:
        parser.error("Run Moirai selection only after the formal history validation.")
    started = time.monotonic()
    torch.set_num_threads(1)
    cfg = config_for(args.model)
    dest = destination(PILOT if args.pilot else BATCH if args.model == "chronos" else MOIRAI)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-rds-plus", PROJECT, dest.name, "setup", script_stage_format=True)
    adapter, engine = model(cfg)
    engine.model.eval()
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
    batch = cfg["evaluation_batch"]
    logger.info("stage=config rows=%d budget=%d encoder=final-layer tasks=%d", len(rows), budget, len(tasks))
    stored = dest / "source-features.npz"
    with stage(logger, "source-representations"):
        if stored.is_file():
            with np.load(stored, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["ids"], source.ids[rows])
                source_features = torch.from_numpy(archive["features"]).view(torch.bfloat16).cuda()
        else:
            batches = []
            for start in range(0, len(rows), 8192):
                batches.append(features(adapter, source, rows[start:start + 8192], batch).cpu())
                logger.info("stage=source progress=%d/%d eta=%s", min(start + 8192, len(rows)), len(rows),
                            format_duration((time.monotonic() - started) *
                                            max(0, len(rows) - start - 8192) / min(start + 8192, len(rows))))
            source_features = torch.cat(batches).cuda()
            save_indices(stored, ids=source.ids[rows], features=source_features.cpu().view(torch.uint16).numpy())
        norms = source_features.float().norm(dim=1)
    for task in tasks:
        code = f"{task:02d}"
        folder = dest / code
        if (folder / ".complete").is_file():
            continue
        folder.mkdir(exist_ok=True)
        with stage(logger, f"rank-{code}"):
            case = cfg["task_definitions"][task - 1]
            history, _, _, _ = read_task(case["definition"], cfg, history_only=True)
            with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as frozen:
                np.testing.assert_array_equal(history.ids, frozen[f"{code}_history"])
            reference = query_features(adapter, history, batch).float()
            ref_norm = reference.norm(dim=1)
            selected = pick_rr([source_features], [norms], [reference], [ref_norm], ref_norm > 0, budget)
            save_indices(folder / "rds-plus.npz", rows=rows[selected], ids=source.ids[rows[selected]])
            complete(folder)
    write_json(dest / "manifest.json", dict(
        budget=budget, model_revision=cfg["model_revision"], scope="History-only reference, full observed windows",
        features="Last context encoder layer, increasing weights over observed input patches, excluding REG and future tokens",
        selector="Round-Robin cosine", canonical_url="https://arxiv.org/abs/2503.01807", tasks=list(tasks)))
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
