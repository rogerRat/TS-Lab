"""Run the Route A queue using only frozen projected gradients for selection."""

import argparse
import csv
from dataclasses import asdict, dataclass
import fcntl
import json
import multiprocessing as mp
import os
import shutil
from statistics import mean
import time

import numpy as np
import torch

from common import (
    ASSETS, BASELINE, EXPERIMENT, ROOT, SOURCE_SKETCHES, complete, output_path, project_path,
    task_data, validate_source, write_json,
)
from data import CombinedPool
from run import (
    configure_logger, evaluate, evaluate_with_predictions, format_duration, read_source,
    replace_or_check_json, run_workers, select, source_directions, stage, train,
)
from scoring import unit_rows
from run_tst_absplit_slct import OUTPUT as SPLIT, cross_predict, test_folds
from run_tst_absplit_grad_align import OUTPUT as ALIGN, write_csv

BATCH = "route-a"
TOP = output_path(EXPERIMENT, ROOT / "outputs" / EXPERIMENT / BATCH)
ALPHAS = (1, 2, 5)
RATIOS = (10, 25, 50)
EXPERTS = ("km08", "km16", "block04", "block08")
METRICS = ("mase", "wql")


@dataclass(frozen=True)
class Arm:
    name: str
    alpha: int | float
    kind: str
    ratio: int = 0
    expert: str = ""

    def history_slots(self, config):
        return (self.ratio * config["batch_size"] + 50) // 100 if self.ratio else None


def alpha_arm(alpha, joint):
    kind = "union" if joint else "hist"
    return Arm(f"route-a-alpha{alpha:02d}-{kind}", alpha, kind)


def mix_arm(alpha, ratio, random=False):
    kind = "random" if random else "mix"
    name = "route-a-mix-rand10" if random else f"route-a-mix{ratio:02d}-hist"
    return Arm(name, 10 if random else alpha, kind, ratio)


def expert_arm(alpha, expert):
    return Arm(f"route-a-expert-{expert}", alpha, "expert", expert=expert)


CROSS = Arm("route-a-cross02", 2, "cross")


def logger_for(name, heartbeat, batch=BATCH):
    return configure_logger(name, f"{EXPERIMENT}/{batch}", name, batch,
                            script_stage_format=True, heartbeat_interval_seconds=heartbeat)


def task_dir(item):
    return project_path(item["path"])


def fold_dir(item):
    return SPLIT / "runs" / task_dir(item).name


def baseline_selection(item):
    return task_dir(item) / "selector-01/hist-slct-selection"


def selection_count(source, alpha):
    basis_points = round(alpha * 100)
    if alpha != basis_points / 100 or not 0 < basis_points <= 10000:
        raise ValueError(f"Unsupported selection percentage: {alpha}")
    return len(source) * basis_points // 10000


def random_rows(source, alpha, seed):
    count = selection_count(source, alpha)
    return np.sort(np.random.default_rng(seed).choice(len(source), size=count, replace=False))


def cached_selection(path, source, alpha):
    if not (path / ".complete").is_file():
        raise ValueError(f"Incomplete selection: {path}")
    rows = np.load(path / "selected.npy", allow_pickle=False)
    ids = np.load(path / "source_window_ids.npy", allow_pickle=False)
    expected = len(source) * 10 // 100
    if (rows.shape != (expected,) or rows.dtype.kind not in "iu" or rows.min() < 0
            or rows.max() >= len(source) or np.unique(rows).size != len(rows)
            or not np.array_equal(ids, source.ids[rows])):
        raise ValueError(f"Frozen selection IDs or budget differ: {path}")
    return rows[:selection_count(source, alpha)]


def history_directions(item, history, config, align):
    dest = ROOT / "outputs" / EXPERIMENT / align[item["id"]]["history_cache"]
    path = dest / "runs" / task_dir(item).name / "history"
    if not (path / ".complete").is_file():
        raise ValueError(f"Incomplete history gradients: {path}")
    ids = np.load(path / "ids.npy", allow_pickle=False)
    valid = np.load(path / "valid.npy", allow_pickle=False)
    vectors = np.load(path / "directions.npy", mmap_mode="r", allow_pickle=False)
    if (not np.array_equal(ids, history.ids) or valid.shape != (len(history),)
            or valid.dtype != np.bool_ or vectors.dtype != np.float32
            or vectors.shape != (len(history), config["projection_dimension"])
            or not np.array_equal(ids[valid], np.load(
                baseline_selection(item) / "reference_window_ids.npy", allow_pickle=False))):
        raise ValueError(f"Frozen history gradient IDs or shape differ: {path}")
    unit = vectors[valid]
    if not len(unit) or not np.allclose(np.linalg.norm(unit, axis=1), 1, rtol=0, atol=2e-6):
        raise ValueError(f"Invalid unit directions: {path}")
    return unit, ids[valid]


def denoise(vectors, ids, expert, stride):
    count = int(expert[-2:])
    if expert.startswith("km"):
        if len(vectors) < count:
            return vectors, ids
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            model = KMeans(n_clusters=count, random_state=0, n_init=1,
                           max_iter=100, algorithm="lloyd").fit(vectors)
        centers = model.cluster_centers_
        labels, first = np.unique(model.labels_, return_index=True)
        order = np.argsort(first)
        normalized, nonzero = unit_rows(centers[labels[order]])
        return normalized[nonzero], ids[first[order]][nonzero]

    order = np.lexsort((ids[:, 1], ids[:, 0]))
    vectors, ids = vectors[order], ids[order]
    boundaries = np.flatnonzero((np.diff(ids[:, 0]) != 0) | (np.diff(ids[:, 1]) != stride)) + 1
    limits = np.r_[0, boundaries, len(ids)]
    starts, ends = [], []
    for left, right in zip(limits[:-1], limits[1:]):
        block_starts = np.arange(left, right, count)
        starts.extend(block_starts)
        ends.extend(np.minimum(block_starts + count, right))
    sizes = np.asarray(ends) - starts
    centers = np.add.reduceat(vectors, starts, axis=0) / sizes[:, None].astype(np.float32)
    normalized, valid = unit_rows(centers)
    return normalized[valid], ids[starts][valid]


def expert_dir(item, arm):
    return TOP / "selections" / task_dir(item).name / f"{arm.expert}-alpha{arm.alpha:02d}"


def prepare_experts(items, arms, source, config, align, logger, rank_workers):
    pending = [(item, arm) for item in items for arm in arms
               if not (expert_dir(item, arm) / ".complete").is_file()]
    if not pending:
        return
    with stage(logger, "load-frozen-source-directions"):
        resident = source_directions(source, SOURCE_SKETCHES, config, logger=logger)
    previous = None
    for item, arm in pending:
        with stage(logger, f"{item['id']}/{arm.expert}/select"):
            if previous != item:
                history, _, _, _ = task_data(item, config, history_only=True)
                vectors, ids = history_directions(item, history, config, align)
                previous = item
            dest = expert_dir(item, arm)
            dest.parent.mkdir(parents=True, exist_ok=True)
            reference = denoise(vectors, ids, arm.expert, config["reference_stride"])
            select(history, source, resident, SOURCE_SKETCHES, None, dest,
                   dict(config, selection_percent=arm.alpha), logger, "rr",
                   rank_workers=rank_workers, reference=reference)
    del resident
    torch.cuda.empty_cache()


def diagnostic(items, source, config, align, logger):
    output = TOP / "route-a-diagnostics"
    if (output / ".complete").is_file():
        return
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for item in items:
        name = item["id"]
        row = align[name]
        hist = json.loads((task_dir(item) / "selector-01/reft+hist-slct-seed-0/training.json").read_text())
        folds = json.loads((fold_dir(item) / "folds.json").read_text())
        history, test, _, _ = task_data(item, config)
        history_directions(item, history, config, align)
        cached_selection(baseline_selection(item), source, 10)
        for fold, indices in zip(("a", "b"), test_folds(test, config["horizon"])):
            cached_selection(fold_dir(item) / f"selection-{fold}", source, 2)
            if folds[fold]["window_ids"] != test.ids[indices].tolist():
                raise ValueError(f"Frozen fold IDs differ: {name}/{fold}")
        focus = ("epf_fr" in name or "epf_pjm" in name or "Coastal_T_S/20T" in name
                 or row["family"] == "ENTSO-E")
        draws = hist["component_draws"]
        records.append(dict(
            task=name, focus=focus, history_windows=len(history),
            test_a_windows=folds["a"]["windows"], test_b_windows=folds["b"]["windows"],
            history_draws_seed0=draws["history"],
            history_share_seed0=draws["history"] / hist["sample_exposures"],
            cos_a_b_minus_cos_hist_b=float(row["cos_delta"]),
            split_mase_improvement_pct=-100 * float(row["split_vs_hist_mase_relative"]),
            split_wql_improvement_pct=-100 * float(row["split_vs_hist_wql_relative"]),
        ))
        logger.info("stage=diagnostic task=%s progress=%d/%d", name, len(records), len(items))
    records.sort(key=lambda row: not row["focus"])
    write_csv(output / "by_task.csv", records)
    complete(output)


def fit(pool, dest, config, seed, logger, slots=None):
    checkpoint = train(pool, dest, config, config["training_steps"], seed, logger,
                       output_category=EXPERIMENT, history_batch_size=slots)
    record = json.loads((dest / "training.json").read_text())
    steps = config["training_steps"]
    if (record["steps"], record["seed"], record["pool_windows"], record["initial_revision"],
            record["sample_exposures"]) != (
            steps, seed, len(pool), config["model_revision"], steps * config["batch_size"]):
        raise ValueError(f"Training protocol differs: {dest}")
    if slots is not None and record["component_draws"]["history"] != slots * steps:
        raise ValueError(f"Fixed mixture exposure differs: {dest}")
    return checkpoint, record


def run_cell(source, item, history, test, scales, arm, seed, dest, config, logger):
    dest.mkdir(parents=True, exist_ok=True)
    if arm.kind == "cross":
        checkpoints, training = [], {}
        for fold in ("a", "b"):
            rows = cached_selection(fold_dir(item) / f"selection-{fold}", source, arm.alpha)
            checkpoint, training[fold] = fit(source.subset(rows), dest / fold, config, seed, logger)
            checkpoints.append(checkpoint)
        folds = test_folds(test, config["horizon"])
        predicted = cross_predict(test, folds, checkpoints, config, logger)
        metrics = evaluate_with_predictions(
            test, scales, config, logger, lambda rows, _contexts, _levels: predicted[rows])
        metrics["evaluation_windows"] = dict(a_from_b=len(folds[0]), b_from_a=len(folds[1]))
    else:
        count = selection_count(source, arm.alpha)
        if arm.kind == "random":
            rows = random_rows(source, arm.alpha, seed)
            if arm.alpha == 10:
                expected = np.load(ASSETS / f"rand-seed-{seed}-ids.npy", allow_pickle=False)
                if not np.array_equal(source.ids[rows], expected):
                    raise ValueError("Random control differs from the frozen source draw")
        elif arm.expert:
            path = expert_dir(item, arm)
            if not (path / ".complete").is_file():
                raise ValueError(f"Incomplete expert selection: {path}")
            rows = np.load(path / "selected.npy", allow_pickle=False)
            ids = np.load(path / "source_window_ids.npy", allow_pickle=False)
            if (rows.shape != (count,) or rows.dtype.kind not in "iu" or rows.min() < 0
                    or rows.max() >= len(source) or np.unique(rows).size != count
                    or not np.array_equal(ids, source.ids[rows])):
                raise ValueError(f"Expert selection IDs or budget differ: {path}")
        else:
            rows = cached_selection(baseline_selection(item), source, arm.alpha)
        pool = source.subset(rows)
        slots = arm.history_slots(config)
        if arm.kind != "hist":
            pool = CombinedPool(history, pool)
            if slots is not None:
                pool.metadata.update(sampling="fixed_component_counts_with_replacement",
                                     history_batch_size=slots, requested_history_ratio=arm.ratio / 100)
        checkpoint, training = fit(pool, dest / "train", config, seed, logger, slots)
        metrics = evaluate(test, scales, checkpoint, config, logger)
    write_json(dest / "metrics.json", dict(metrics, training=training, seed=seed,
                                          test_informed=arm.kind == "cross", **asdict(arm)))
    complete(dest)


def cell_path(root, arm, seed, item):
    return root / arm.name / f"seed-{seed}" / "runs" / task_dir(item).name


def worker(config, root, jobs, cursor, rank, heartbeat, batch):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = logger_for(f"worker-{rank:02d}-{os.getpid()}", heartbeat, batch)
    with stage(logger, "load-training-source"):
        source, _ = read_source(project_path(config["source"]), config)
    while True:
        with cursor.get_lock():
            index = cursor.value
            if index == len(jobs):
                return
            cursor.value += 1
        item, arm, seed = jobs[index]
        dest = cell_path(root, arm, seed, item)
        with stage(logger, f"{arm.name}/seed-{seed}/{item['id']}"):
            history, test, scales, _ = task_data(item, config)
            run_cell(source, item, history, test, scales, arm, seed, dest, config, logger)


def execute(root, jobs, config, args, logger, *, retry=True, batch=BATCH, worker_fn=worker):
    for attempt in range(2 if retry else 1):
        pending = [(item, arm, seed) for item, arm, seed in jobs
                   if not (cell_path(root, arm, seed, item) / ".complete").is_file()]
        if not pending:
            return
        workers = args.workers if attempt == 0 else max(1, args.workers // 2)
        with stage(logger, f"train-and-evaluate/{len(pending)}-cells/{workers}-workers"):
            cursor = mp.get_context("spawn").Value("i", 0)
            try:
                run_workers(worker_fn, [
                    (config, root, pending, cursor, rank, args.heartbeat_seconds, batch)
                    for rank in range(min(workers, len(pending)))])
            except RuntimeError as error:
                if attempt or not retry:
                    raise
                logger.warning("stage=retry %s; retrying unfinished cells with %d workers",
                               error, max(1, args.workers // 2))
            else:
                if all((cell_path(root, arm, seed, item) / ".complete").is_file()
                       for item, arm, seed in pending):
                    return
                raise RuntimeError("Worker exit left incomplete cells")


def summarize_arm(root, items, arm, seed):
    dest = root / arm.name / f"seed-{seed}"
    records = []
    for item in items:
        result = json.loads((cell_path(root, arm, seed, item) / "metrics.json").read_text())
        baseline_name = "hist-slct" if arm.kind == "hist" else "reft+hist-slct"
        if arm.kind == "cross":
            control = fold_dir(item) / f"seed-{seed}/metrics.json"
        else:
            control = task_dir(item) / "selector-01" / f"{baseline_name}-seed-{seed}-metrics.json"
        baseline = json.loads(control.read_text())
        row = dict(task=item["id"])
        for key in METRICS:
            row[key] = result[key]
            row[f"baseline_{key}"] = baseline[key]
            row[f"relative_{key}"] = result[key] / baseline[key] - 1 if baseline[key] else None
        records.append(row)
    summary = {f"relative_{key}": mean(row[f"relative_{key}"] for row in records
                                       if row[f"relative_{key}"] is not None)
               for key in METRICS}
    write_csv(dest / "by_task.csv", records)
    write_json(dest / "summary.json", dict(tasks=len(records), **summary, **asdict(arm)))
    complete(dest)
    return summary


def wave(items, root, arms, seed, config, args, logger):
    from route_a_records import publish_progress

    for arm in arms:
        dest = root / arm.name / f"seed-{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        replace_or_check_json(dest / "protocol.json", dict(
            **asdict(arm), seed=seed, config=config, history_batch_size=arm.history_slots(config),
            tasks=[dict(task=item["id"], directory=task_dir(item).name) for item in items]))
    publish_progress(root)
    ordered = sorted(items, key=lambda row: -row["test"])
    jobs = [(item, arm, seed) for item in ordered for arm in arms]
    jobs.sort(key=lambda job: job[1].alpha == 5 and job[1].kind in ("hist", "union"))
    execute(root, jobs, config, args, logger)
    summaries = {arm.name: summarize_arm(root, items, arm, seed) for arm in arms}
    publish_progress(root)
    return summaries


def best(scores):
    return min(scores, key=lambda value: (scores[value]["relative_mase"],
                                          scores[value]["relative_wql"], value))


def production(items, source, config, align, args, logger):
    from route_a_records import publish_progress

    alphas = [alpha_arm(alpha, joint) for alpha in ALPHAS for joint in (False, True)]
    scores = wave(items, TOP, alphas, 0, config, args, logger)
    zero = dict(relative_mase=0.0, relative_wql=0.0)
    alpha = best({10: zero, **{a.alpha: scores[a.name] for a in alphas if a.kind == "union"}})
    replace_or_check_json(TOP / "chosen-alpha.json", dict(alpha=alpha, alpha_scores=scores))
    publish_progress(TOP)

    mixes = [mix_arm(alpha, ratio) for ratio in RATIOS]
    scores = wave(items, TOP, mixes, 0, config, args, logger)
    ratio = best({arm.ratio: scores[arm.name] for arm in mixes})
    replace_or_check_json(TOP / "chosen-ratio.json", dict(ratio=ratio, ratio_scores=scores))
    control = mix_arm(alpha, ratio, random=True)
    wave(items, TOP, [control], 0, config, args, logger)

    experts = [expert_arm(alpha, expert) for expert in EXPERTS]
    prepare_experts(items, experts, source, config, align, logger, args.rank_workers)
    wave(items, TOP, experts, 0, config, args, logger)

    wave(items, TOP, [CROSS], 0, config, args, logger)
    for seed in (1, 2):
        for arms in (alphas, [*mixes, control], experts, [CROSS]):
            wave(items, TOP, arms, seed, config, args, logger)
    complete(TOP)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("preflight", "queue"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--rank-workers", type=int, default=6)
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    args = parser.parse_args()
    if min(args.workers, args.rank_workers, args.heartbeat_seconds) <= 0:
        parser.error("Worker counts and heartbeat interval must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    TOP.mkdir(parents=True, exist_ok=True)
    with (TOP / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logger = logger_for(f"{args.mode}-{os.getpid()}", args.heartbeat_seconds)
        started = time.monotonic()
        launch = json.loads((BASELINE / "run.json").read_text())
        config, items = launch["config"], launch["tasks"]
        if (len({item["id"] for item in items}) != 32 or config["projection_dimension"] != 4096
                or config["batch_size"] != 32 or config["selection_percent"] != 10
                or config["training_steps"] != 1000 or config["training_seeds"] != [0, 1, 2]):
            raise ValueError("Unexpected frozen training or task configuration")
        logger.info("stage=config mode=%s tasks=%d workers=%d rank_workers=%d output=%s config=%s",
                    args.mode, len(items), args.workers, args.rank_workers, TOP, config)
        with (ALIGN / "by_task.csv").open() as stream:
            align = {row["task"]: row for row in csv.DictReader(stream)}
        with stage(logger, "validate-frozen-source"):
            source, audit = read_source(project_path(config["source"]), config)
            validate_source(source, audit, config)
        replace_or_check_json(TOP / "protocol.json", dict(config=config, tasks=items, alphas=ALPHAS,
                              ratios=RATIOS, experts=EXPERTS, expert_max_iter=100,
                              planned_batches=[a.name for a in (
                                  *[alpha_arm(p, joint) for p in ALPHAS for joint in (False, True)],
                                  *[mix_arm(10, p) for p in RATIOS], mix_arm(10, 25, random=True),
                                  *[expert_arm(10, mode) for mode in EXPERTS], CROSS)],
                              first_seed=0, replication_seeds=[1, 2]))
        with stage(logger, "cpu-diagnostic"):
            diagnostic(items, source, config, align, logger)
        rehearsal = TOP / "route-a-preflight"
        if args.mode == "preflight":
            with stage(logger, "real-rehearsal"):
                preflight(rehearsal, items, source, config, align, args, logger)
        else:
            proof = json.loads((rehearsal / "summary.json").read_text())
            if not (rehearsal / ".complete").is_file() or proof["requested_workers"] < args.workers:
                raise ValueError("A passing rehearsal at the requested concurrency is required")
            free = shutil.disk_usage(TOP).free
            if free < 100 * 2**30 and not (TOP / "chosen-alpha.json").is_file():
                raise OSError(f"Insufficient disk space for the complete queue: {free / 2**30:.1f} GiB")
            from route_a_records import publish_progress
            failure = TOP / "queue-failure.json"
            if failure.is_file():
                failure.rename(TOP / f"queue-failure-{time.time_ns()}.json")
            write_json(TOP / "launch.json", dict(
                pid=os.getpid(), started_unix=time.time(), workers=args.workers,
                rank_workers=args.rank_workers))
            publish_progress(TOP)
            try:
                with stage(logger, "production-queue"):
                    production(items, source, config, align, args, logger)
            except (Exception, KeyboardInterrupt) as error:
                write_json(failure, dict(error=repr(error), time_unix=time.time()))
                publish_progress(TOP)
                raise
        logger.info("stage=summary output=%s elapsed=%s", TOP, format_duration(time.monotonic() - started))


def preflight(root, items, source, config, align, args, logger):
    from route_a_records import publish_progress

    if (root / ".complete").is_file():
        return
    root.mkdir(parents=True, exist_ok=True)
    short = items[0]
    largest_test = max(items, key=lambda row: row["test"])
    experts = [expert_arm(2, expert) for expert in EXPERTS]
    prepare_experts([short], experts, source, config, align, logger, args.rank_workers)
    jobs = [(largest_test, alpha_arm(1, False), 0), (short, alpha_arm(2, True), 0),
            (short, alpha_arm(5, True), 0), (short, CROSS, 0),
            *[(short, mix_arm(2, ratio), 0) for ratio in RATIOS],
            (short, mix_arm(2, 25, random=True), 0),
            *[(short, arm, 0) for arm in experts]]
    steps = 32
    preflight_config = dict(config, training_steps=steps)
    replace_or_check_json(root / "protocol.json", dict(
        config=preflight_config, jobs=[dict(task=item["id"], seed=seed, **asdict(arm))
                                       for item, arm, seed in jobs]))
    execute(root, jobs, preflight_config, args, logger, retry=False)
    cells = [json.loads((cell_path(root, arm, seed, item) / "metrics.json").read_text())
             for item, arm, seed in jobs]
    if not all(np.isfinite(cell[key]) for cell in cells for key in METRICS):
        raise ValueError("Nonfinite rehearsal metric")
    write_json(root / "summary.json", dict(
        completed_cells=len(cells), full_evaluation=True, optimizer_steps=steps,
        requested_workers=args.workers, largest_test_windows=largest_test["test"]))
    publish_progress(TOP)
    complete(root)


if __name__ == "__main__":
    main()
