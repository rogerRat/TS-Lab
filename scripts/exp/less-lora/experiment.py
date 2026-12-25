"""Build the frozen training arms, fit cells, and assemble A/B predictions."""
from itertools import product
import multiprocessing as mp
import shutil
import time

import numpy as np
import torch

from core import (
    ABLATIONS, BASELINES, CONFIG, DIAGNOSES, MATRIX, OPTIONS, complete, evaluate,
    fit, format_duration, json, logger_for, model, predict_quantiles, replace_or_check_json,
    run_workers, source_data, stage, task_data, write_json,
)
from data import CombinedPool
from selection import selection


def splits(history, test, safe_ends):
    order = np.lexsort((test.ids[:, 1], test.ids[:, 0]))
    series, starts = test.ids[order].T
    if np.any((series[1:] == series[:-1]) & (np.diff(starts) < CONFIG["horizon"])):
        raise ValueError("Frozen test target intervals overlap")
    n = len(test) // 2
    if not 0 < n <= len(history):
        raise ValueError("History cannot match the single-fold budget")
    a, b = np.arange(0, len(test), 2), np.arange(1, len(test), 2)
    distance = safe_ends[history.ids[:, 0]] - (history.ids[:, 1] + history.width)
    history_order = np.argsort(-distance, kind="stable")
    return dict(a=a, b=b, early=history_order[:n], recent=history_order[-n:])


def stage1_specs(arms, checkpoints):
    for arm in arms:
        if arm in BASELINES:
            continue
        _, _, reference, strategy, metric, *ablation = arm.split("-")
        use = checkpoints[:1] if ablation else checkpoints
        name = "-".join((reference, strategy, metric, *ablation))
        yield arm, name, reference, strategy, metric, use


def prepare(root, source, codes, checkpoints, budget, logger, arms, *, diagnostic=False):
    plans = {}
    started = time.monotonic()
    for index, code in enumerate(codes, 1):
        history, test, _, safe_ends = task_data(code)
        paths = {}
        if diagnostic:
            folds = splits(history, test, safe_ends)
            records = dict(fold_a=len(folds["a"]), fold_b=len(folds["b"]), history=len(history),
                           n=len(folds["b"]), history_overlap=len(np.intersect1d(folds["early"], folds["recent"])),
                           **{name + "_ids": (test if name in ("a", "b") else history).ids[rows].tolist()
                              for name, rows in folds.items()})
            destination = root / "selections" / code
            destination.mkdir(parents=True, exist_ok=True)
            replace_or_check_json(destination / "stage2-splits.json", records)
            for name, arm in product(("a", "b"), ("s2-ab-signed", "s2-ab-abs")):
                if arm not in arms:
                    continue
                with stage(logger, f"select/{code}/{arm}/{name}"):
                    paths.setdefault(arm, {})[name] = selection(
                        root, source, code, f"{arm}-{name}", test, folds[name], "tst", "rr",
                        "cos", checkpoints, budget, logger, absolute=arm == "s2-ab-abs")
            for name in ("recent", "early"):
                arm = f"s2-hist-{name}-n"
                if arm in arms:
                    with stage(logger, f"select/{code}/{arm}"):
                        paths[arm] = selection(root, source, code, arm, history, folds[name],
                                               "hist", "rr", "cos", checkpoints, budget, logger)
        else:
            for arm, name, ref, strategy, metric, use in stage1_specs(arms, checkpoints):
                pool = history if ref == "hist" else test
                with stage(logger, f"select/{code}/{name}"):
                    paths[arm] = selection(root, source, code, name, pool, slice(None), ref,
                                           strategy, metric, use, budget, logger)
        plans[code] = paths
        elapsed = time.monotonic() - started
        logger.info("stage=selection tasks=%d/%d eta=%s", index, len(codes),
                    format_duration(elapsed * (len(codes) - index) / index))
    return plans


def selected(source, path):
    with np.load(path, allow_pickle=False) as block:
        rows = block["rows"]
        if not np.array_equal(block["ids"], source.ids[rows]):
            raise ValueError("Selection/source window identity differs")
    return source.subset(rows)


def predictions(adapter, test):
    size, horizon = CONFIG["evaluation_batch"], CONFIG["horizon"]
    levels = (np.arange(1, 10) / 10).tolist()
    return np.concatenate([predict_quantiles(adapter, test[rows][:, :CONFIG["context"]], horizon, levels)
                           for rows in np.array_split(np.arange(len(test)), (len(test) + size - 1) // size)])


def destination(root, arm, seed, code):
    return root / f"{arm}-seed-{seed}" / code


def fit_and_evaluate(root, source, code, arm, seed, data, choice, budget, chosen,
                     shared_full, logger, steps):
    dest = destination(root, arm, seed, code)
    if (dest / ".complete").exists():
        if chosen.get("discard_adapter") and (dest / "training/adapter").is_dir():
            shutil.rmtree(dest / "training/adapter")
        return
    dest.mkdir(parents=True, exist_ok=True)
    history, test, scales, safe_ends = data
    rank, lr = chosen["rank"], chosen["learning_rate"]
    label = arm.removeprefix("s1-base-")
    result = {}
    if arm in ("s2-ab-signed", "s2-ab-abs", "s2-ab-linear"):
        folds = splits(history, test, safe_ends)
        both = {}
        for name in ("a", "b"):
            directory = dest / name
            fit(selected(source, choice[name]), directory, rank, lr, seed, logger, steps=steps)
            adapter, _ = model(rank, seed, directory / "adapter")
            with stage(logger, f"fold-forecast/{name}"):
                both[name] = predictions(adapter, test)
            del adapter, _
        same = both["a"].copy()
        same[folds["b"]] = both["b"][folds["b"]]
        result["tst-abs" if arm == "s2-ab-abs" else "tst-same-fold"] = evaluate(
            None, test, scales, logger, predictions=same)
        if arm != "s2-ab-abs":
            cross = both["b"].copy()
            cross[folds["b"]] = both["a"][folds["b"]]
            result["tst-cross-fold"] = evaluate(None, test, scales, logger, predictions=cross)
    elif label == "zeroshot":
        adapter, _ = model(None, seed)
        result = evaluate(adapter, test, scales, logger)
    else:
        if label == "full":
            training = shared_full
        else:
            if label in ("reft", "tstt"):
                pool = history if label == "reft" else test
            else:
                if label in ("slct-rand", "union-rand"):
                    chosen_rows = np.random.default_rng(seed).choice(len(source), budget, replace=False)
                    chosen_rows.sort()
                    external = source.subset(chosen_rows)
                    with (dest / "random-selection.partial").open("wb") as stream:
                        np.savez(stream, rows=chosen_rows, ids=source.ids[chosen_rows])
                    (dest / "random-selection.partial").replace(dest / "random-selection.npz")
                else:
                    external = selected(source, choice)
                pool = CombinedPool(history, external) if label.startswith("union-") or arm.startswith(
                    "s1-union-") else external
            training = dest / "training"
            fit(pool, training, rank, lr, seed, logger, steps=steps, pure_sgd=chosen.get("pure_sgd", False),
                initial_checkpoint=chosen.get("initial_checkpoint"))
        adapter, _ = model(rank, seed, training / "adapter")
        result = evaluate(adapter, test, scales, logger)
    write_json(dest / "metrics.json", result)
    complete(dest)
    if chosen.get("discard_adapter") and (dest / "training/adapter").is_dir():
        shutil.rmtree(dest / "training/adapter")


def worker(root, chosen, jobs, cursor, finished, count, budget, steps, rank_id):
    from memory_track import cuda_memory_record
    logger = logger_for(f"train-{rank_id}")
    telemetry = root / "process-resources" / f"train-{time.time_ns()}" / f"worker-{rank_id}"
    if chosen.get("pure_sgd"):
        torch.backends.cuda.matmul.allow_tf32 = False
    with cuda_memory_record(telemetry, logger):
        train_worker(root, chosen, jobs, cursor, finished, count, budget, steps, rank_id, logger)


def train_worker(root, chosen, jobs, cursor, finished, count, budget, steps, rank_id, logger):
    torch.set_num_threads(1)
    source = read_candidate_pool(count)
    started = time.monotonic()
    code_before = None
    while True:
        with cursor.get_lock():
            index = cursor.value
            if index == len(jobs):
                return
            cursor.value += 1
        code, arm, seed, selection_path = jobs[index]
        with stage(logger, f"cell/{arm}-seed-{seed}/{code}"):
            if code_before != code:
                data = task_data(code)
                code_before = code
            fit_and_evaluate(root, source, code, arm, seed, data, selection_path,
                             budget, chosen, root / "shared" / f"full-seed-{seed}", logger, steps)
        with finished.get_lock():
            finished.value += 1
            done = finished.value
        eta = (time.monotonic() - started) * (len(jobs) - done) / done
        logger.info("stage=training cells=%d/%d eta=%s", done, len(jobs), format_duration(eta))


def read_candidate_pool(count):
    source = source_data()
    if count == len(source):
        return source
    rows = np.sort(np.random.default_rng(0).choice(len(source), count, replace=False))
    return source.subset(rows)


def train_cells(root, source, codes, chosen, arms, plans, seeds, budget, workers, logger, *, steps, mark_batches=True):
    if "s1-base-full" in arms:
        for seed in seeds:
            fit(source, root / "shared" / f"full-seed-{seed}", chosen["rank"],
                chosen["learning_rate"], seed, logger, steps=steps)
    jobs = [(code, arm, seed, plans[code].get(arm))
            for code, arm, seed in product(codes, arms, seeds)
            if not (destination(root, arm, seed, code) / ".complete").exists()]
    if jobs:
        context = mp.get_context("spawn")
        cursor, finished = context.Value("i", 0), context.Value("i", 0)
        run_workers(worker, [(root, chosen, jobs, cursor, finished, len(source), budget, steps, index)
                             for index in range(min(workers, len(jobs)))])
    if not mark_batches:
        return
    for arm, seed in product(arms, seeds):
        batch = root / f"{arm}-seed-{seed}"
        if not all((batch / code / ".complete").exists() for code in codes):
            raise ValueError(f"Incomplete batch: {batch}")
        complete(batch)

