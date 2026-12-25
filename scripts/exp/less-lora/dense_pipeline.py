"""Run the restartable BF16 dense-score protocol using frozen FP32 gradients."""
import argparse
from collections import defaultdict
import time

import torch

from core import (
    ABLATIONS, BASELINES, CONFIG, DIAGNOSES, MATRIX, OPTIONS, OUT, SEEDS, TASKS,
    complete, json, logger_for, replace_or_check_json, stage, write_json,
)
from dense_scores import CandidateBank, SCORE_VERSION, matrices, selection_path
from experiment import read_candidate_pool, stage1_specs, train_cells
from less_lora_records import refresh
from memory_track import cuda_memory_record
from parallel_training import ParallelTraining
from seed_order import SeedOrder
import report


def archive_previous_selection():
    archive = OUT / "fp32-selection-archive"
    archive.mkdir(exist_ok=True)
    if (archive / ".complete").exists():
        return
    for path in ("selections", "formal-scale-pilot", "status.json", "s1-slct-hist-rr-cos-seed-0",
                 "resources/final.json"):
        source = OUT / path
        target = archive / path
        if source.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
    complete(archive)


def plan(codes, arms, checkpoints):
    stage_one = {code: {arm: selection_path(OUT, code, name) / "rows.npz"
                       for arm, name, *_ in stage1_specs(arms, checkpoints)}
                 for code in codes}
    stage_two = {}
    for code in codes:
        paths = {}
        for name in ("s2-ab-signed", "s2-ab-abs"):
            paths[name] = {fold: selection_path(OUT, code, f"{name}-{fold}") / "rows.npz"
                           for fold in ("a", "b")}
        for tag in ("recent", "early"):
            arm = f"s2-hist-{tag}-n"
            paths[arm] = selection_path(OUT, code, arm) / "rows.npz"
        stage_two[code] = paths
    return stage_one, stage_two


def publish_timing():
    cache = OUT / "score-matrices"
    grouped = defaultdict(lambda: dict(replays=0, replay_wall_seconds=0.0,
                                       estimated_standalone_warm_seconds_sum=0.0))
    for file in (OUT / "selections").glob("*/*/timing.json"):
        data = json.loads(file.read_text())
        row = grouped[data["selector"]]
        row["replays"] += 1
        row["replay_wall_seconds"] += data["replay_wall_seconds"]
        row["estimated_standalone_warm_seconds_sum"] += data["estimated_standalone_warm_seconds"]
    matrices = [json.loads(path.read_text()) for path in cache.glob("*/*/matrix.json")]
    banks = [json.loads(path.read_text()) for path in cache.glob("source-bank-*.json")]
    writers = defaultdict(lambda: dict(matrix_builds=0, wall_seconds=0.0, matrix_rows=0))
    for row in matrices:
        writer = writers[row.get("writer", "serial")]
        writer["matrix_builds"] += 1
        writer["wall_seconds"] += row["wall_seconds"]
        writer["matrix_rows"] += row["valid_reference_rows"]
    write_json(OUT / "score-timing-summary.json", dict(
        scoring=SCORE_VERSION,
        matrix_builds=len(matrices),
        shared_matrix_wall_seconds=sum(row["wall_seconds"] for row in matrices),
        shared_reference_prepare_seconds=sum(row["reference_prepare_seconds"] for row in matrices),
        sum_matrix_allocated_bytes_at_creation=sum(row["allocated_bytes"] for row in matrices),
        source_bank_wall_seconds=sum(row["wall_seconds"] for row in banks),
        selector_totals=dict(grouped), writers=dict(writers)))

def prepare(source, codes, budget, checkpoints, logger, on_available=None, *, on_task_complete=None):
    phase_started = time.monotonic()
    pending = [code for code in codes if not (OUT / "score-matrices" / code / ".complete").exists()]
    if not pending:
        return
    bank = CandidateBank(OUT, source, checkpoints, logger)
    for index, code in enumerate(pending, 1):
        with stage(logger, f"dense-task/{code}"):
            matrices(OUT, bank, code, budget, logger, on_available=on_available)
            complete(OUT / "score-matrices" / code)
        publish_timing()
        if on_task_complete is not None:
            on_task_complete()
        elapsed = time.monotonic() - phase_started
        logger.info("stage=dense-selection tasks=%d/%d last_task=%s eta_seconds=%.1f",
                    index, len(pending), code, elapsed * (len(pending) - index) / index)
    del bank
    torch.cuda.empty_cache()


def smoke(logger):
    root = OUT / "bf16-development"
    source = read_candidate_pool(1024)
    pilot = OUT / "formal-pilot/s01-grad-cache"
    cache = root / "s01-grad-cache"
    cache.mkdir(parents=True, exist_ok=True)
    checkpoints = tuple(OPTIONS["score_checkpoints"])
    for point, old in zip(checkpoints, (1, 2)):
        alias = cache / f"ckpt-{point}"
        if not alias.exists():
            alias.symlink_to(pilot / f"ckpt-{old}", target_is_directory=True)
    bank = CandidateBank(root, source, checkpoints, logger)
    for code in ("06", "07"):
        matrices(root, bank, code, 170, logger)
        records = list((root / "selections" / code).glob("*/.complete"))
        if len(records) != 15:
            raise ValueError(f"Expected 15 unique replay outputs for {code}, got {len(records)}")
    complete(root)


def formal(logger):
    archive_previous_selection()
    chosen_file = OUT / "s00-lora-calib/chosen.json"
    if not (OUT / "bf16-development/.complete").exists() or not (OUT / "s01-grad-cache/.complete").exists():
        raise RuntimeError("Missing a successful BF16 smoke test or reusable gradient cache")
    chosen = json.loads(chosen_file.read_text())
    timing_path = OUT / "score-protocol.json"
    replace_or_check_json(timing_path, dict(
        version=SCORE_VERSION, candidate_input_precision="bf16", checkpoint_product_precision="bf16",
        checkpoint_combination_precision="fp32", score_disk_precision="bf16",
        selection_scope="one matrix per task, reference set, metric, and checkpoint combination",
        scores_used_by_linear="arithmetic mean of the persisted pair scores",
        scores_used_by_rr="quantized pair scores with ascending source-row ties",
        scoring_order="hist and test matrices, then single-checkpoint ablation per task",
        reuse="Stage 1 and Stage 2 selectors replay before releasing a matrix",
        standalone_estimate="reference preparation plus matrix build prorated by reference rows plus measured replay",
        seeds=list(SEEDS), chosen=chosen, stage2_selector=OPTIONS["stage2_selector"]))
    budget, workers, steps = OPTIONS["budget"], OPTIONS["training_workers"], CONFIG["training_steps"]
    checkpoints = tuple(OPTIONS["score_checkpoints"])
    codes, trial = list(TASKS), ["06", "07"]
    arms = (*BASELINES, *MATRIX, *ABLATIONS)
    stage_one, stage_two = plan(codes, arms, checkpoints)
    status = OUT / "status.json"
    begun = time.monotonic()
    schedule_file = OUT / "parallel-schedule.json"
    schedule = json.loads(schedule_file.read_text()) if schedule_file.is_file() else {}
    overlap_workers = int(schedule.get("overlap_workers", 0))
    exclusive_workers = int(schedule.get("exclusive_workers", workers))
    run_id = time.time_ns()
    phase = "inputs"
    try:
        source = read_candidate_pool(OPTIONS["source_windows"])
        phase = "formal-scale-pilot"
        write_json(status, dict(state="running", stage=phase, scoring=SCORE_VERSION))
        refresh()
        dest = OUT / phase
        dest.mkdir(exist_ok=True)
        if not (dest / ".complete").exists():
            with stage(logger, phase):
                with stage(logger, "formal-pilot-selection"):
                    prepare(source, trial, budget, checkpoints, logger)
                with stage(logger, "formal-pilot-training"):
                    trial_arms = ("s1-base-reft", "s1-base-slct-rand", "s1-slct-hist-rr-cos")
                    train_cells(OUT, source, trial, chosen, trial_arms, stage_one, (0,),
                                budget, workers, logger, steps=steps, mark_batches=False)
                write_json(dest / "summary.json", dict(cells=6, tasks=trial, arms=trial_arms,
                                                       steps=steps, scoring=SCORE_VERSION))
                complete(dest)
        phase = "seed-order"
        write_json(status, dict(state="running", stage=phase, scoring=SCORE_VERSION,
                                training_dispatch="seed-task-stages-v1"))
        refresh()
        logger.info("stage=config training_dispatch=seed-task-stages-v1 overlap_workers=%d", overlap_workers)
        label = f"seed-order-{run_id}"
        with ParallelTraining(OUT, chosen, len(source), budget, label, 2 * exclusive_workers,
                              logger, track_events=True) as pool:
            pool.grow(overlap_workers)
            with SeedOrder(OUT, pool, codes, SEEDS, arms, stage_one, stage_two, overlap_workers, logger) as order:
                with stage(logger, "dense-selection"):
                    with cuda_memory_record(OUT / "process-resources" / label / "selection", logger):
                        prepare(source, codes, budget, checkpoints, logger, on_available=order.notify)
                with stage(logger, "seed-ordered-training-and-evaluation"):
                    pool.grow(exclusive_workers)
                    order.resize(exclusive_workers)
                    order.finish()
                    pool.finish()
        phase = "paired-reporting"
        with stage(logger, phase):
            report.stage1(OUT, codes, SEEDS, arms)
            report.stage2(OUT, codes, SEEDS)
    except BaseException as error:
        write_json(status, dict(state="failed", stage=phase, scoring=SCORE_VERSION, error=repr(error)))
        refresh()
        raise
    write_json(status, dict(state="complete", scoring=SCORE_VERSION, elapsed_seconds=time.monotonic()-begun))
    complete(OUT)
    refresh()
    logger.info("stage=summary output=%s elapsed_seconds=%.3f", OUT, time.monotonic()-begun)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    logger = logger_for("bf16-smoke" if args.smoke else "formal")
    logger.info("stage=config scoring=%s output=%s", SCORE_VERSION, OUT)
    if args.smoke:
        smoke(logger)
    else:
        formal(logger)


if __name__ == "__main__":
    main()

