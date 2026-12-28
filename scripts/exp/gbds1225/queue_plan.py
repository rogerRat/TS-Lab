"""Build the GBDS1225 follow-up execution plan from frozen experiment arms."""
from pathlib import Path

from gradient_cache import BATCH as CACHE, WARMUP
from preflight import BATCH as DATA_BATCH, ROOT, configuration, destination
from scripts.tools.exp_runtime.run import write_json
from score_cache import BATCH as SCORES, ZERO_BATCH
from train_random import RQ1 as RANDOM, RQ3 as RANDOM_NMS
from random_controls import RQ1_BATCH as RANDOM_INDICES


QUEUE = "gbds1225-queue/chronos-followups-v1"
BASELINES = "gbds1225-rq1-1/chronos-full-reft-v1"
UNION = "gbds1225-rq1-2/chronos-union-random-v1"
EXPOSURE = "gbds1225-rq1-3/chronos-exposure-reft-v1"
LETS = "gbds1225-rq1-2/chronos-let-training-v1"
OVERLAP = "gbds1225-rq3-4/chronos-let-overlap-v1"
POINT_CURVES = "gbds1225-rq2-1/chronos-point500-curves-v1"
POINT_CROSS = "gbds1225-rq2-3/chronos-point500-cross-v1"
OBSERVATIONS = [0, 1, 2, 5, 10, 20, 50, 1000]


def marker(batch):
    return str(Path(batch) / ".complete")


def cell(batch, name, mode, seed, *, task=None, selection=None, point=0, steps=None,
         observe=(), keep=()):
    command = ["train_cells.py", "--batch", batch, "--cell", name, "--mode", mode, "--seed", str(seed)]
    if task is not None:
        command.extend(("--task", str(task)))
    parents = [marker(DATA_BATCH), str(Path(WARMUP) / f"ckpt-{point}.pt")]
    if point:
        command.extend(("--point", str(point)))
    if steps is not None:
        command.extend(("--steps", str(steps)))
    if observe:
        command.extend(("--observe", *map(str, observe)))
    if keep:
        command.extend(("--keep", *map(str, keep)))
    if selection:
        command.extend(("--selection", selection))
        parents.append(marker(Path(selection).parent))
    return dict(key=f"{batch}/{name}", command=command, depends=parents, slots=1)


def build():
    cfg = configuration()
    seeds = cfg["training_seeds"]
    tasks = range(1, len(cfg["task_definitions"]) + 1)
    items = []
    for seed in seeds:
        items.append(cell(BASELINES, f"full-seed-{seed}", "full", seed))
    for seed in seeds:
        for t in tasks:
            for batch, name, method in ((BASELINES, "reft", "ref"), (UNION, "union-random", "union")):
                items.append(cell(batch, f"{name}-{t:02d}-seed-{seed}", method, seed, task=t))
            if seed == 0:
                items.append(cell(EXPOSURE, f"exposure-reft-{t:02d}", "exposure-ref", seed, task=t))
    zero_cache = f"{CACHE}/ckpt-0"
    post_cache = [
        dict(key=SCORES, command=["score_cache.py"], depends=[marker(CACHE)], slots=1),
        dict(key=zero_cache, command=["gradient_cache.py", "--points", "0", "--lanes-per-point", "2"],
             depends=[marker(CACHE)], slots=1),
        dict(key=ZERO_BATCH, command=["score_cache.py", "--point-zero"],
             depends=[marker(SCORES), marker(zero_cache)], slots=1),
    ]
    scored = []
    for seed in seeds:
        for task in tasks:
            for method in ("max-cos", "linear-cos", "linear-dot"):
                selection = f"{SCORES}/{task:02d}/{method}.npz"
                for mode in ("selected", "union"):
                    scored.append(cell(LETS, f"{method}-{mode}-{task:02d}-seed-{seed}", mode, seed,
                                       task=task, selection=selection))
            scored.append(cell(OVERLAP, f"trajectory-quota-{task:02d}-seed-{seed}", "selected",
                               seed, task=task, selection=f"{SCORES}/{task:02d}/trajectory-quota-seed-{seed}.npz"))
            if seed == 0:
                scored.append(cell(OVERLAP, f"max-cos-nonoverlap-{task:02d}", "selected", seed, task=task,
                                   selection=f"{SCORES}/{task:02d}/max-cos-nonoverlap.npz"))
    curves = [
        cell(POINT_CURVES, f"random-inplace-seed-{b}", "selected", b, point=500,
             observe=OBSERVATIONS, selection=f"{RANDOM_INDICES}/uniform-seed-{b}.npz",
             keep=(1, 2, 5, 10, 20, 50, 100, 200, 500) if b == 0 else ())
        for b in seeds
    ]
    curves.extend(cell(POINT_CROSS, f"random-from-zero-seed-{b}", "selected", b, steps=500,
                       observe=(0, 1, 2, 5, 10, 20, 50, 500),
                       selection=f"{RANDOM_INDICES}/uniform-seed-{b}.npz") for b in seeds)
    diagnostics = []
    for t in tasks:
        for point in (0, 500):
            observations = (0, 1, 2, 5, 10, 20, 50, 500) if point == 0 else (0, 1, 2, 5, 10, 20, 50)
            diagnostics.append(cell(POINT_CROSS, f"point0-from-{point}-{t:02d}", "selected", 0, task=t,
                                    point=point, steps=observations[-1], observe=observations,
                                    selection=f"{ZERO_BATCH}/{t:02d}/point0-max-cos.npz"))
    for b in seeds:
        for t in tasks:
            prefix = f"{SCORES}/{t:02d}/point500"
            diagnostics.append(cell(POINT_CURVES, f"top-inplace-{t:02d}-seed-{b}", "selected",
                                    b, task=t, point=500, observe=OBSERVATIONS,
                                    keep=(1, 2, 5, 10, 20, 50, 100, 200, 500) if b == 0 else (),
                                    selection=f"{prefix}-max-cos.npz"))
            diagnostics.append(cell(POINT_CROSS, f"top-from-zero-{t:02d}-seed-{b}", "selected",
                                    b, task=t, steps=500, observe=(0, 1, 2, 5, 10, 20, 50, 500),
                                    selection=f"{prefix}-max-cos.npz"))
            if b == 0:
                for name in [*(f"d{k}" for k in range(1, 11)), "bottom-filter"]:
                    diagnostics.append(cell(POINT_CURVES, f"{name}-inplace-{t:02d}", "selected", 0,
                                            task=t, point=500, observe=OBSERVATIONS,
                                            selection=f"{prefix}-{name}.npz"))
                diagnostics.append(cell(POINT_CURVES, f"bottom-filter-from-zero-{t:02d}", "selected",
                                        0, task=t, selection=f"{prefix}-bottom-filter.npz"))
    # Give completed per-task scores a route to training before the full replay ends.
    first_seed = 3 + 3 * len(tasks)
    jobs = post_cache + items[:3] + curves + items[3:first_seed] + scored + diagnostics + items[first_seed:]
    prerequisites = [marker(job["key"]) for job in jobs
                     if job["key"].startswith(POINT_CURVES + "/") or
                     job["key"].startswith((LETS + "/max-cos-selected-", LETS + "/linear-cos-selected-"))]
    jobs.insert(0, dict(key="gbds1225-alignment/chronos-score-report-final-v1",
                        command=["alignment_report.py", "--final"], depends=prerequisites, slots=1))
    return jobs


def main():
    dest = destination(QUEUE)
    dest.mkdir(parents=True, exist_ok=True)
    jobs = build()
    maximum = 4
    write_json(dest / "plan.json", dict(
        project=str(ROOT), max_slots=maximum, jobs=jobs,
        reserved_slots=[marker(f"{RANDOM}/seed-{seed}") for seed in (0, 1, 2)] +
        [marker(f"{RANDOM_NMS}/seed-0")]))
    print(f"jobs={len(jobs)} slots={maximum} plan={dest / 'plan.json'}")


if __name__ == "__main__":
    main()
