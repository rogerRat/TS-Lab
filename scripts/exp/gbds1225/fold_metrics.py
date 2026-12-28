"""Evaluate RQ3.3 arms by held-out window parity with shared checkpoints."""
import argparse
import json
import time

import numpy as np
import torch

from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from gradient_cache import checkpoint_model
from scripts.tools.exp_runtime.run import complete, stage, write_json
from temporal_reference_score import FOLD_ARMS
from train_random import RQ1 as RANDOM
from zero_shot import evaluate


BATCH = "gbds1225-rq3-3/chronos-fold-contrast-v1"
TRAIN = "gbds1225-rq3-3/chronos-fold-training-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, required=True, choices=range(1, 33))
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(1)
    cfg = configuration()
    code = f"{args.task:02d}"
    dest = destination(BATCH) / code
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(f"gbds1225-fold-metrics-{code}", PROJECT, f"fold-metrics-{code}", "setup",
                              script_stage_format=True)
    case = cfg["task_definitions"][args.task - 1]
    _, test, scales, _ = read_task(case["definition"], cfg)
    with np.load(destination(DATA_BATCH) / "task_window_ids.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(test.ids, data[f"{code}_test"])
    folds = {"a": test.subset(np.arange(0, len(test), 2)),
             "b": test.subset(np.arange(1, len(test), 2))}
    adapter, engine = checkpoint_model(cfg, 0)
    ckpts = {arm: destination(TRAIN) / f"{arm}-{code}" / "rolling.pt" for arm in FOLD_ARMS}
    ckpts["random"] = destination(RANDOM) / "seed-0/rolling.pt"
    target = dest / "metrics.json"
    output = json.loads(target.read_text()) if target.exists() else {}
    logger.info("stage=config task=%s fold_a=%d fold_b=%d models=%d",
                code, len(folds["a"]), len(folds["b"]), len(ckpts))
    for arm, checkpoint in ckpts.items():
        if arm in output:
            continue
        with stage(logger, arm):
            if not (checkpoint.parent / ".complete").is_file():
                raise FileNotFoundError(f"Incomplete training: {checkpoint}")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved["step"] != 1000:
                raise ValueError(f"Expected a 1000-step model: {checkpoint}")
            engine.model.load_state_dict(saved["model"], strict=True)
            engine.model.eval()
            output[arm] = {label: evaluate(adapter, engine, pool, scales, cfg, logger)
                           for label, pool in folds.items()}
            write_json(target, output)
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
