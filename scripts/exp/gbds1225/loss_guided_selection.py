"""Select the central native-loss percentile interval in each source subset."""
import argparse
import json
import time

import numpy as np

from preflight import BATCH as DATA, PROJECT, ROOT, configuration, destination, save_indices
from configs.logger import configure_logger, format_duration
from gradient_cache import BATCH as CACHE
from model_protocol import MOIRAI_CACHE, add_model_argument, config_for
from scripts.tools.exp_runtime.run import complete, stage, write_json


BATCH = "gbds1225-rq1-1/chronos-loss-guided-selection-v1"
PILOT = "gbds1225-t3/chronos-loss-guided-small-v1"
MOIRAI = "gbds1225-rq1-1/moirai-loss-guided-selection-v1"


from baselines.loss_guided.algorithms import middle_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    add_model_argument(parser)
    args = parser.parse_args()
    if args.model == "moirai" and args.pilot:
        parser.error("Run Moirai selection only after the formal history validation.")
    began = time.monotonic()
    cfg = config_for(args.model)
    contract = cfg["source_definition"]
    dest = destination(PILOT if args.pilot else BATCH if args.model == "chronos" else MOIRAI)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-loss-guided", PROJECT, "loss-guided", "setup",
                              script_stage_format=True)
    budget = contract["selection_count"]
    source = destination(CACHE if args.model == "chronos" else MOIRAI_CACHE) / "ckpt-0"
    logger.info("stage=config budget=%d score_checkpoint=0 strata=source/subset", budget)
    with stage(logger, "read-zero-shot-native-losses"):
        if not (source / ".complete").is_file():
            raise FileNotFoundError("Required ckpt-0 gradient archive is incomplete")
        with np.load(destination(DATA) / "source_window_ids.npz", allow_pickle=False) as archive:
            ids = archive["ids"]
        metadata = json.loads((ROOT / contract["manifest_path"]).read_text())["trajectories"]
        names = np.array([f"{item['source']}/{item['subset']}" for item in metadata])[ids[:, 0]]
        shard_rows = json.loads((source.parent / "manifest.json").read_text())["shard_rows"]
        loss = np.empty(len(ids), dtype=np.float32)
        for start in range(0, len(ids), shard_rows):
            with np.load(source / "source" / f"{start:08d}.npz", allow_pickle=False) as block:
                shard = block["loss"]
                end = start + len(shard)
                np.testing.assert_array_equal(ids[start:end], block["ids"])
                loss[start:end] = shard
        if not np.isfinite(loss).all():
            raise ValueError("Unexpected nonfinite zero-shot reference loss")
    original_rows = np.arange(len(ids))
    if args.pilot:
        with np.load(destination(DATA) / "subpool_20k.npz", allow_pickle=False) as archive:
            original_rows = archive["rows"]
            np.testing.assert_array_equal(ids[original_rows], archive["ids"])
        budget = len(original_rows) // 100
    with stage(logger, "stratified-central-interval"):
        rows, quotas = middle_rows(loss[original_rows], names[original_rows], budget)
        rows = original_rows[rows]
        if len(np.unique(rows)) != budget:
            raise ValueError("Central loss selection does not match the fixed unique budget")
        save_indices(dest / "loss-guided.npz", rows=rows, ids=ids[rows])
        write_json(dest / "manifest.json", dict(
            budget=budget, quotas=quotas, checkpoint=0, metric=f"{cfg['model']} native per-window quantile loss",
            rule="Proportional quotas with largest remainder; centered contiguous interval within each source subset.",
            cache=str(source), canonical_url="https://arxiv.org/abs/2609.37255",
            total_windows=len(original_rows), finite_losses=int(np.isfinite(loss[original_rows]).sum())))
        complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - began), dest)


if __name__ == "__main__":
    main()
