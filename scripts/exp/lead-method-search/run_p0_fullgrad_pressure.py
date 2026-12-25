"""Run the confirmed nine-task pressure test and publish matched P0 results."""

import argparse
import csv
from itertools import combinations
import json
import math
import time

import numpy as np
import torch

from common import ASSETS, BASELINE, complete, project_path, task_data, write_json
from run import format_duration, read_source, replace_or_check_json, stage
from fullgrad_pressure_assets import (
    BATCH, CHUNK, OUTPUT, STEPS, choose_tasks, gradient_assets, shortlist, warmup,
)
from run_p0_rr_cosine_overlap import BUDGET, overlap, timestamp
from run_p0_union_controls import ARMS, SEEDS, TOP as P0
from run_route_a import METRICS, Arm, cell_path, execute, logger_for, task_dir, write_csv
from scoring import unit_rows
from select_p0_temporal_nms_rr import overlap_bounds, score_selected, select
from train_p0_temporal_nms_rr import read_completed, worker

ARM = Arm("fullgrad-1-uniform", 1, "union")
SELECTIONS = OUTPUT / "selections"


def load_gradients(pool, step, group, dimension):
    base = OUTPUT / "gradients" / f"step-{step:03d}" / group
    vectors = np.empty((len(pool), dimension), dtype=np.float32)
    norms = np.empty(len(pool), dtype=np.float32)
    for start in range(0, len(pool), CHUNK):
        end = min(start + CHUNK, len(pool))
        with np.load(base / f"{start:06d}.npz", allow_pickle=False) as block:
            if not np.array_equal(block["ids"], pool.ids[start:end]):
                raise ValueError(f"Gradient cache window IDs differ: {base}/{start}")
            vectors[start:end], norms[start:end] = block["sketches"], block["norms"]
    return vectors, norms


def norm_row(group, step, norms):
    return dict(group=group, step=step, windows=len(norms), zeros=int((norms == 0).sum()),
                **dict(zip(("p05", "p10", "p20"), np.quantile(norms, (0.05, 0.1, 0.2)))))


def stability(group, history, masks):
    for left, right in combinations(range(len(STEPS)), 2):
        valid = masks[left] & masks[right]
        if not valid.any():
            raise ValueError(f"No common reference directions: {group}/{left}/{right}")
        cos = np.einsum("ij,ij->i", history[left][valid], history[right][valid])
        np.clip(cos, -1.0, 1.0, out=cos)
        yield dict(task=group, left_step=STEPS[left], right_step=STEPS[right],
                   history_windows=len(valid), paired=int(valid.sum()), excluded=int((~valid).sum()),
                   mean=float(cos.mean()), **dict(zip(("p05", "p50", "p95"), np.quantile(cos, (0.05, 0.5, 0.95)))))


def build_selections(items, config, source, rows, logger):
    if (SELECTIONS / ".complete").is_file():
        return
    SELECTIONS.mkdir(exist_ok=True)
    pool = source.subset(rows)
    dimension = config["projection_dimension"]
    matrix = torch.empty((len(rows), len(STEPS) * dimension), dtype=torch.float32, device="cuda")
    eligible = np.ones(len(rows), dtype=bool)
    norm_rows = []
    for index, step in enumerate(STEPS):
        sketches, norms = load_gradients(pool, step, "source", dimension)
        unit, valid = unit_rows(sketches)
        summary = norm_row("source", step, norms)
        norm_rows.append(summary)
        eligible &= valid & (norms > summary["p05"])
        matrix[:, index * dimension:(index + 1) * dimension].copy_(torch.from_numpy(unit).mul_(0.5))
        logger.info("stage=norm group=source step=%d raw_p05=%.5g raw_p10=%.5g raw_p20=%.5g",
                    step, summary["p05"], summary["p10"], summary["p20"])
        del sketches, unit
    del norms
    left, right = overlap_bounds(pool)
    stability_rows, records = [], []
    for item in items:
        name, path = item["id"], task_dir(item).name
        history, _, _, _ = task_data(item, config, history_only=True)
        directions, masks = [], []
        for step in STEPS:
            sketches, norms = load_gradients(history, step, path, dimension)
            unit, valid = unit_rows(sketches)
            directions.append(unit)
            masks.append(valid & (norms > 0))
            norm_rows.append(norm_row(name, step, norms))
        diagnostics = list(stability(name, directions, masks))
        stability_rows.extend(diagnostics)
        logger.info("stage=checkpoint-stability task=%s step_pair_p50=%s",
                    name, [(r["left_step"], r["right_step"], round(r["p50"], 4)) for r in diagnostics])
        valid = np.logical_and.reduce(masks)
        refs = torch.from_numpy(np.concatenate([part[valid] for part in directions], axis=1) * 0.5).cuda()
        chosen, refills = select(matrix, refs, eligible, left, right)
        if not eligible[chosen].all() or len(np.unique(chosen)) != BUDGET:
            raise ValueError("Invalid pressure selection eligibility or budget")
        ids = pool.ids[chosen]
        composition, _, _ = overlap(ids, config["source_stride"], source.width)
        if composition["overlapping_windows"]:
            raise ValueError("Pressure selection contains overlapping windows")
        nearest, assigned = score_selected(matrix, refs, chosen)
        destination = SELECTIONS / path
        destination.mkdir(exist_ok=True)
        np.save(destination / "selected.npy", rows[chosen], allow_pickle=False)
        np.save(destination / "source_window_ids.npy", ids, allow_pickle=False)
        np.savez_compressed(destination / "scores.npz", mean_checkpoint_max_cosine=nearest,
                            mean_checkpoint_assigned_cosine=assigned, reference_ids=history.ids[valid])
        record = dict(task=name, windows=len(chosen), references=int(valid.sum()), eligible=int(eligible.sum()),
                      rank_refills=refills, max_cosine_p50=float(np.median(nearest)),
                      assigned_cosine_p50=float(np.median(assigned)), **composition)
        write_json(destination / "summary.json", record)
        complete(destination)
        records.append(record)
    write_csv(OUTPUT / "raw_norm_quantiles.csv", norm_rows)
    write_csv(OUTPUT / "checkpoint_self_cosines.csv", stability_rows)
    write_csv(SELECTIONS / "by_task.csv", records)
    write_json(SELECTIONS / "summary.json", dict(
        tasks=len(records), windows=BUDGET, source_candidates=len(rows), eligible=int(eligible.sum()),
        source_raw_norms=[r for r in norm_rows if r["group"] == "source"],
        pair_macro_p50=[dict(left_step=a, right_step=b, cosine=float(np.mean(
            [r["p50"] for r in stability_rows if r["left_step"] == a and r["right_step"] == b])))
                        for a, b in combinations(STEPS, 2)],
        **{key: float(np.mean([r[key] for r in records]))
           for key in ("max_cosine_p50", "assigned_cosine_p50", "trajectories")}))
    complete(SELECTIONS)


def report(items, seeds):
    rows = []
    for item in items:
        for seed in seeds:
            result = read_completed(cell_path(OUTPUT, ARM, seed, item))
            control = read_completed(cell_path(P0, ARMS[0], seed, item))
            fields = ("seed", "steps", "initial_revision", "pool_composition", "component_draws",
                      "sample_exposures", "optimizer")
            if any(result["training"][key] != control["training"][key] for key in fields):
                raise ValueError(f"Unmatched paired training: {item['id']}/{seed}")
            if any(not math.isfinite(x[key]) or x[key] <= 0 for x in (result, control) for key in METRICS):
                raise ValueError(f"Invalid evaluation: {item['id']}/{seed}")
            rows.append(dict(task=item["id"], seed=seed,
                             history_draws=result["training"]["component_draws"]["history"],
                             **{key: result[key] / control[key] - 1 for key in METRICS},
                             **{f"random_{key}": control[key] for key in METRICS},
                             **{f"fullgrad_{key}": result[key] for key in METRICS}))
    bootstrap = np.random.default_rng(0).integers(0, len(items), size=(10000, len(items)))
    summaries = []
    for key in METRICS:
        effects = np.array([np.mean([r[key] for r in rows if r["task"] == item["id"]]) for item in items])
        low, high = np.quantile(effects[bootstrap].mean(axis=1), (0.025, 0.975))
        summaries.append(dict(metric=key, tasks=len(items), seeds=len(seeds), relative_mean=float(effects.mean()),
                              ci_low=float(low), ci_high=float(high), wins=int((effects < 0).sum())))
    write_csv(OUTPUT / "paired.csv", rows)
    write_csv(OUTPUT / "summary.csv", summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gradient-workers", type=int, default=6)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    args = parser.parse_args()
    if min(args.gradient_workers, args.workers, args.heartbeat_seconds) <= 0:
        parser.error("Process counts and the heartbeat interval must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = logger_for(BATCH, args.heartbeat_seconds, BATCH)
    started = time.monotonic()
    manifest = json.loads((BASELINE / "run.json").read_text())
    config, items = manifest["config"], choose_tasks(manifest["tasks"])
    OUTPUT.mkdir(exist_ok=True)
    from fullgrad_pressure_records import publish

    if (OUTPUT / ".complete").is_file():
        return
    launch = OUTPUT / "launch.json"
    if not launch.exists():
        write_json(launch, dict(started_at=timestamp(), workers=args.workers, gradient_workers=args.gradient_workers))
    logger.info("stage=config tasks=%s steps=%s seeds=%s output=%s protocol=%s",
                [item["id"] for item in items], STEPS, SEEDS, OUTPUT, config)
    summaries = []
    seeds = 0
    try:
        with stage(logger, "validate-inputs"):
            source, audit = read_source(project_path(config["source"]), config)
            if (len(source) != 1430533 or source.width != 1088 or config["source_stride"] != 128
                    or audit != json.loads((ASSETS / "data.json").read_text())["source"]):
                raise ValueError("Unexpected frozen source audit")
            rows = shortlist(source)
            replace_or_check_json(OUTPUT / "protocol.json", dict(
                tasks=items, candidate_count=len(rows), budget=BUDGET, warmup_checkpoints=STEPS,
                config=config, near_zero_percentile=5, training_seeds=SEEDS))
        publish("warmup", items, seeds, summaries)
        with stage(logger, "freeze-warmup-model-and-optimizer"):
            warmup(source, config, logger)
        publish("gradients", items, seeds, summaries)
        with stage(logger, "gradient-cache"):
            gradient_assets(config, items, rows, args, logger)
        with stage(logger, "selection-and-checkpoint-diagnostics"):
            build_selections(items, config, source, rows, logger)
        torch.cuda.empty_cache()
        publish("training", items, seeds, summaries)
        for index, seed in enumerate(SEEDS, start=1):
            jobs = [(item, ARM, seed) for item in sorted(items, key=lambda it: -it["test"])]
            execute(OUTPUT, jobs, config, args, logger, batch=BATCH, worker_fn=worker)
            summaries = report(items, SEEDS[:index])
            seeds = index
            publish("training", items, seeds, summaries)
        write_json(OUTPUT / "run_summary.json", dict(tasks=len(items), seeds=seeds, cells=len(items) * seeds,
                   finished_at=timestamp(), elapsed_seconds=time.monotonic() - started))
        publish("complete", items, seeds, summaries)
        complete(OUTPUT)
    except (Exception, KeyboardInterrupt) as error:
        write_json(OUTPUT / f"failure-{time.time_ns()}.json", dict(message=repr(error), at=timestamp()))
        publish("failed", items, seeds, summaries)
        raise
    logger.info("stage=summary output=%s elapsed=%s", OUTPUT, format_duration(time.monotonic() - started))


if __name__ == "__main__":
    main()
