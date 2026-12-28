"""Compute damped relative influence in the frozen CountSketch gradient space."""
import argparse
import json
import time

import numpy as np
import torch
import yaml

from preflight import BATCH as DATA, PROJECT, ROOT, configuration, destination, save_indices
from configs.logger import configure_logger, format_duration
from gradient_cache import BATCH as CACHE
from model_protocol import MOIRAI_CACHE, add_model_argument, config_for
from scripts.tools.exp_runtime.run import complete, stage, write_json
from score_cache import CANDIDATE_TILE, POINTS, decoded, reference_bank, source_bank
from scripts.tools.exp_runtime.scoring import ranked_prefix


BATCH = "gbds1225-rq1-1/chronos-projected-influence-v1"
PILOT = "gbds1225-t3/chronos-projected-influence-small-v1"
MOIRAI = "gbds1225-rq1-1/moirai-projected-influence-v1"
DAMPINGS = (1e-4, 1e-3, 1e-2)


from baselines.logra.algorithms import (
    cholesky_factor as factor,
    damped_relatif_scores,
    empirical_fisher,
    whiten_gradients as whiten,
)


def fisher(bank):
    return empirical_fisher(bank, tile_size=CANDIDATE_TILE)


def scores_from(lower, bank, refs):
    return damped_relatif_scores(lower, bank, refs, tile_size=CANDIDATE_TILE)


def small_bank(paths, indices, ids, shard_rows, dimension, device):
    banks = [torch.empty((len(indices), dimension), device=device, dtype=torch.bfloat16) for _ in paths]
    for shard in np.unique(indices // shard_rows):
        first = int(shard) * shard_rows
        where = np.flatnonzero(indices // shard_rows == shard)
        inner = indices[where] - first
        for path, bank in zip(paths, banks, strict=True):
            with np.load(path / "source" / f"{first:08d}.npz", allow_pickle=False) as file:
                np.testing.assert_array_equal(file["ids"][inner], ids[indices[where]])
                bank[where] = decoded(file["sketches_bf16"][inner], device=device)
    return banks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--relative-damping", type=float, choices=DAMPINGS)
    group.add_argument("--approved", action="store_true")
    add_model_argument(parser)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cpu" and not args.pilot:
        parser.error("Use CUDA for the full candidate pool.")
    if args.approved:
        approved = yaml.safe_load((ROOT / "configs/baselines/external_5.yaml").read_text())
        args.relative_damping = approved["methods"]["projected_influence"]["full_damping_relative_to_mean_fisher_diagonal"]
        if approved["status"] != "frozen" or args.relative_damping not in DAMPINGS:
            parser.error("Formal baseline parameters have not been approved.")
    if args.model == "moirai" and args.pilot:
        parser.error("Run Moirai selection only after the formal history validation.")
    began = time.monotonic()
    torch.set_num_threads(1)
    cfg = config_for(args.model)
    batch = PILOT if args.pilot else BATCH if args.model == "chronos" else MOIRAI
    dest = destination(batch)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-projected-influence", PROJECT, batch.split("/")[-1],
                              "setup", script_stage_format=True)
    paths = [destination(CACHE if args.model == "chronos" else MOIRAI_CACHE) / f"ckpt-{point}" for point in POINTS]
    if not all((path / ".complete").is_file() for path in paths):
        raise FileNotFoundError("Required two-point gradient caches are incomplete")
    preflight = destination(DATA)
    shard_rows = json.loads((paths[0].parent / "manifest.json").read_text())["shard_rows"]
    dimension = cfg["projection_dimension"]
    selected = cfg["source_definition"]["selection_count"]
    codes = ("03", "07", "09", "25") if args.pilot else tuple(f"{i:02d}" for i in range(1, 33))
    with stage(logger, "source-bank"):
        with np.load(preflight / "source_window_ids.npz", allow_pickle=False) as archive:
            ids = archive["ids"]
        if args.pilot:
            with np.load(preflight / "subpool_20k.npz", allow_pickle=False) as archive:
                indices = archive["rows"]
            banks = small_bank(paths, indices, ids, shard_rows, dimension, args.device)
            ids = ids[indices]
            selected = len(ids) // 100
        else:
            banks, _ = source_bank(paths, ids, shard_rows, dimension)
    logger.info("stage=config pilot=%s dimension=%d budget=%d tasks=%d", args.pilot, dimension, selected, len(codes))
    with stage(logger, "empirical-fisher"):
        matrices = [fisher(bank) for bank in banks]
    records = {}
    with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as task_ids:
        for damping in (DAMPINGS if args.pilot else (args.relative_damping,)):
            systems = [factor(matrix, damping) for matrix in matrices]
            pilot_features = None
            if args.pilot:
                pilot_features = [whiten(lower, bank) for (lower, _), bank in zip(systems, banks, strict=True)]
                pilot_norms = [features.norm(dim=1) for features in pilot_features]
            by_task = {}
            for code in codes:
                with stage(logger, f"score-{code}-{damping:g}"):
                    refs, _, valid = reference_bank(paths, code, task_ids[f"{code}_history"], args.device)
                    active = [gradient[valid] for gradient in refs]
                    if pilot_features is None:
                        scores = [scores_from(lower, bank, ref) for (lower, _), bank, ref
                                  in zip(systems, banks, active, strict=True)]
                    else:
                        scores = [
                            ((features @ whiten(lower, ref).mean(0)) / norms.clamp_min(1e-30))
                            .masked_fill(norms == 0, -torch.inf)
                            for (lower, _), features, norms, ref
                            in zip(systems, pilot_features, pilot_norms, active, strict=True)
                        ]
                    combined = ((scores[0] + scores[1]) * .5).cpu().numpy()
                    if np.isfinite(combined).sum() < selected:
                        raise ValueError("Insufficient finite relative influence scores")
                    rows = ranked_prefix(combined, selected)
                    stats = dict(eligible=int(np.isfinite(combined).sum()),
                                 selected=selected, selected_mean=float(combined[rows].mean()))
                    if args.pilot:
                        stats["top_rows"] = rows.tolist()
                    else:
                        target = dest / code
                        target.mkdir(exist_ok=True)
                        save_indices(target / "projected-influence.npz", rows=rows, ids=ids[rows])
                        complete(target)
                    by_task[code] = stats
            records[str(damping)] = dict(ridges=[ridge for _, ridge in systems], tasks=by_task)
    write_json(dest / "manifest.json", dict(
        checkpoints=POINTS, budget=selected, projected_dimension=dimension, execution_device=args.device,
        method="Damped projected empirical Fisher and source-side local relative influence.",
        projection="Frozen CountSketch replay", canonical_url="https://arxiv.org/abs/2405.13954",
        results=records))
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - began), dest)


if __name__ == "__main__":
    main()
