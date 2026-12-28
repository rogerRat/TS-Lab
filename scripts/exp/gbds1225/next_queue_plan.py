"""Schedule ready offline and long-warmup work after the filter comparison."""
import argparse
import json

from aggregation_matrix import BATCH as MATRIX
from bot_half_filter import BATCH as FILTER
from bot_half_report import MATCHED
from fold_metrics import BATCH as FOLDS, TRAIN as FOLD_TRAIN
from gradient_cache import BATCH as CACHE, WARMUP
from long_warmup_score import BATCH as SCORES, TASKS
from one_step_decomposition import BATCH as DECOMPOSE, TRIAL_STEPS
from preflight import BATCH as DATA, ROOT, destination
from queue_plan import OBSERVATIONS, POINT_CURVES, SCORES as BASE_SCORES, cell, marker
from reference_stability import BATCH as STABILITY
from reft_early_stop import BATCH as EARLY_STOP
from scripts.tools.exp_runtime.run import write_json
from temporal_reference_score import BATCH as TEMPORAL, FOLD_ARMS, HISTORY_ARMS
from train_random import RQ1 as RANDOM
from wrong_reference import BATCH as WRONG_REF, PLAN as WRONG_MAP


QUEUE = "gbds1225-queue/chronos-post-filter-v1"
TRAIN = "gbds1225-rq1-2/chronos-long-warmup-training-v1"
HISTORY_TRAIN = "gbds1225-rq3-2/chronos-reference-density-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--gradient-lanes", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.gradient_lanes <= args.slots:
        parser.error("gradient lanes must fit within the available slots")
    dest = destination(QUEUE)
    dest.mkdir(parents=True, exist_ok=True)
    ranking = f"{STABILITY}/ranking"
    checkpoints = [f"{CACHE}/ckpt-{point}" for point in (4000, 6000)]
    mapping = json.loads((destination(WRONG_MAP) / "mapping.json").read_text())
    wrong_ref = [
        cell(WRONG_REF, f"wrong-ref-inplace-{code}", "selected", 0, task=int(code), point=500,
             observe=OBSERVATIONS, selection=details["selection"])
        for code, details in mapping.items()
    ]
    for job in wrong_ref:
        job["depends"].extend((marker(FILTER), marker(WRONG_MAP)))
    early_stop = [
        dict(key=f"{EARLY_STOP}/{task:02d}", command=["reft_early_stop.py", "--task", str(task)],
             depends=[marker(FILTER), marker(DATA), marker(WARMUP)], slots=1)
        for task in range(1, 33)
    ]
    controls = [
        cell(MATCHED, f"{arm}-from-zero-{code}", "selected", 0, task=int(code), steps=1000,
             selection=f"{BASE_SCORES}/{code}/point500-{selection}.npz")
        for code in mapping for arm, selection in (("d10", "d10"), ("top_point500", "max-cos"))
    ]
    for job in controls:
        job["depends"].append(marker(FILTER))
    matched_report = f"{MATCHED}/comparison"
    jobs = [
        *controls,
        dict(key=matched_report, command=["bot_half_report.py", "--matched"], slots=1,
             depends=[marker(job["key"]) for job in controls]),
        dict(key=MATRIX, command=["aggregation_matrix.py"],
             depends=[marker(matched_report), marker(CACHE)], slots=4),
        dict(key=ranking, command=["reference_stability.py", "--ranking"],
             depends=[marker(MATRIX), marker(f"{STABILITY}/descriptive"), marker(CACHE)], slots=4),
        dict(key=checkpoints[0], command=["gradient_cache.py", "--points", "4000",
                                         "--lanes-per-point", str(args.gradient_lanes)],
             depends=[marker(ranking), marker(DATA), marker(WARMUP)], slots=4),
        dict(key=checkpoints[1], command=["gradient_cache.py", "--points", "6000",
                                         "--lanes-per-point", str(args.gradient_lanes)],
             depends=[marker(checkpoints[0]), marker(DATA), marker(WARMUP)], slots=4),
        dict(key=SCORES, command=["long_warmup_score.py"], slots=4,
             depends=[marker(checkpoint) for checkpoint in checkpoints]),
        dict(key=TEMPORAL, command=["temporal_reference_score.py"], slots=4,
             depends=[marker(ranking), marker(CACHE)]),
        *wrong_ref,
        *early_stop,
    ]
    jobs.extend(
        cell(TRAIN, f"max-cos-long-warmup-{task:02d}", "selected", 0, task=task,
             selection=f"{SCORES}/{task:02d}/max-cos.npz")
        for task in TASKS
    )
    trajectory_ready = [marker(f"{POINT_CURVES}/random-inplace-seed-0")]
    candidate_banks = [
        dict(key=f"{DECOMPOSE}/random-bank-{step}", command=[
            "one_step_decomposition.py", "--random-bank", str(step),
        ], slots=1, depends=[marker(FILTER), *trajectory_ready])
        for step in TRIAL_STEPS[1:]
    ]
    jobs.extend(candidate_banks)
    drift = [
        dict(key=f"{DECOMPOSE}/{anchor}-{number:02d}", command=[
            "one_step_decomposition.py", "--task", str(number), "--anchor", anchor,
        ], slots=1, depends=[marker(FILTER), *trajectory_ready] + (
            [marker(job["key"]) for job in candidate_banks] if anchor == "random"
            else [marker(f"{POINT_CURVES}/top-inplace-{number:02d}-seed-0")]
        ))
        for number in range(1, 33) for anchor in ("top", "random")
    ]
    jobs.extend(drift)
    for arm_set, batch in ((HISTORY_ARMS, HISTORY_TRAIN), (FOLD_ARMS, FOLD_TRAIN)):
        for number in range(1, 33):
            code = f"{number:02d}"
            for arm in arm_set:
                job = cell(batch, f"{arm}-{code}", "selected", 0, task=number,
                           selection=f"{TEMPORAL}/{code}/{arm}.npz")
                job["depends"].append(marker(TEMPORAL))
                jobs.append(job)
    jobs.extend(dict(key=f"{FOLDS}/{number:02d}", command=["fold_metrics.py", "--task", str(number)],
                     slots=1, depends=[marker(f"{RANDOM}/seed-0"),
                                       *(marker(f"{FOLD_TRAIN}/{arm}-{number:02d}") for arm in FOLD_ARMS)])
                for number in range(1, 33))
    jobs.append(dict(key="gbds1225-queue/chronos-mechanism-report-v1",
                     command=["mechanism_results.py"], slots=1,
                     depends=[marker(job["key"]) for job in jobs]))
    for job in jobs:
        if job["slots"] == 4:
            job["slots"] = args.slots
            job["drain"] = True
    write_json(dest / "plan.json", dict(project=str(ROOT), max_slots=args.slots, jobs=jobs, reserved_slots=[]))


if __name__ == "__main__":
    main()
