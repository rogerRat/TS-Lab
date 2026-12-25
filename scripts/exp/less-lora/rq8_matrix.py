"""Reproject the terminal warmup pair and run the pure SGD matrix."""
import argparse
from itertools import combinations, product
import shutil

import numpy as np
import torch

from core import CONFIG, MATRIX, OPTIONS, OUT, SEEDS, TASKS, complete, logger_for
from core import run_workers, source_data, stage, task_data, write_json
from experiment import fit_and_evaluate, train_cells
from followup import block_selections, selection_file
from gradients import make_probe
from report import METRICS, compare, values
from rq8_warmup import LR, RANK, ROOT_DIR, warmup
from selection import cleanup_rr_tmp, clear_ranker_cache, selection
from sgd_sgd import WARMUP, raw_shard, setup_gpu, validate_shard

EXTRAS = tuple(f"s1-{lane}-hist-{method}" for lane, method in
               product(("slct", "union"), ("rr-cos-ckpt-terminal", "block-cos-b16", "block-cos-b32")))
CHOSEN = dict(rank=RANK, learning_rate=LR, pure_sgd=True, discard_adapter=True,
              initial_checkpoint=WARMUP / "ckpt-0.pt")


def project(root, point, count, jobs, batch, index):
    setup_gpu()
    logger = logger_for(f"rq8-project-{index}")
    source = source_data()
    if len(source) != count:
        source = source.subset(np.arange(count))
    probe = make_probe(root / "s00-warmup-selfcos", point, RANK, LR, raw=True)
    for code, first, last in jobs:
        if code:
            history, test, _, _ = task_data(code)
            pools = [(code + "/hist", history, 0, len(history)), (code + "/tst", test, 0, len(test))]
        else:
            pools = [(f"source/{first:08d}", source, first, last)]
        for name, pool, start, end in pools:
            path = root / f"s01-grad-cache/ckpt-{point}/{name}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            with stage(logger, f"project/{point}/{name}"):
                if not path.exists():
                    sketches = raw_shard(probe, pool, start, end, batch)
                    if not np.all(np.einsum("ij,ij->i", sketches, sketches, dtype=np.float64) > 0):
                        raise ValueError(f"Nonpositive gradient self-dot: {name}")
                    partial = path.with_suffix(".partial")
                    with partial.open("wb") as stream:
                        np.savez(stream, ids=pool.ids[start:end], sketches=sketches, method="sgd",
                                 checkpoint=point, projection_seed=CONFIG["projection_seed"])
                    partial.replace(path)
                validate_shard(path, pool.ids[start:end], point)


def run(root, source, codes, points, workers, logger, *, budget, steps, smoke=False):
    width = CONFIG["shard_rows"]
    shards = [("", start, min(start + width, len(source))) for start in range(0, len(source), width)]
    for point in points:
        directory = root / f"s01-grad-cache/ckpt-{point}"
        if (directory / ".complete").exists():
            continue
        jobs = shards + [(code, 0, 0) for code in codes]
        pending = sum(end - start for _, start, end in shards
                      if not (directory / f"source/{start:08d}.npz").exists())
        needed = pending * (4 * CONFIG["projection_dimension"] + 32) + 12 * 2**30
        if shutil.disk_usage(root).free < needed:
            raise RuntimeError(f"Insufficient data disk for checkpoint {point}: need {needed} bytes")
        lanes = min(workers, len(jobs))
        run_workers(project, [(root, point, len(source), jobs[index::lanes], 8, index)
                              for index in range(lanes)])
        complete(directory)
    block_selections(root, source, codes, logger, sizes=(16, 32), budget=budget,
                     candidate_root=root, reference_root=root, checkpoints=points)
    cleanup_rr_tmp(root)
    groups = (
        ("cos", points, (("hist", "linear"), ("hist", "rr"), ("tst", "linear"), ("tst", "rr"))),
        ("dot", points, (("hist", "linear"), ("hist", "rr"), ("tst", "linear"), ("tst", "rr"))),
        ("cos", points[-1:], (("hist", "rr"),)),
    )
    for metric, ckpts, specs in groups:
        suffix = "-ckpt-terminal" if len(ckpts) == 1 else ""
        for code in codes:
            destinations = [
                (label, method, f"{label}-{method}-{metric}{suffix}")
                for label, method in specs
            ]
            if all((root / "selections" / code / dest / ".complete").exists()
                   for _, _, dest in destinations):
                continue
            history, test, _, _ = task_data(code)
            pools = {"hist": history, "tst": test}
            for label, method, dest in destinations:
                selection(root, source, code, dest, pools[label], slice(None),
                          label, method, metric, ckpts, budget, logger)
    clear_ranker_cache()
    cleanup_rr_tmp(root)
    plans = {
        code: {arm: selection_file(root, code, arm.split("-", 2)[2]) for arm in MATRIX + EXTRAS}
        for code in codes
    }
    overlap = {}
    for arm in MATRIX + EXTRAS:
        name = arm.split("-", 2)[2]
        if name in overlap:
            continue
        sets = {}
        for code in codes:
            with np.load(plans[code][arm], allow_pickle=False) as data:
                sets[code] = set(data["rows"].tolist())
        pairs = [dict(left=left, right=right, fraction=len(sets[left] & sets[right]) / budget)
                 for left, right in combinations(codes, 2)]
        overlap[name] = dict(pairs=pairs, intersection=len(set.intersection(*sets.values())),
                             mean_overlap=float(np.mean([item["fraction"] for item in pairs])) if pairs else None)
    write_json(root / "overlap.json", overlap)
    if smoke:
        arm = MATRIX[0]
        for code in codes:
            fit_and_evaluate(root, source, code, arm, 0, task_data(code), plans[code][arm], budget,
                             CHOSEN, None, logger, steps)
        return
    torch.cuda.empty_cache()
    train_cells(root, source, codes, CHOSEN, MATRIX + EXTRAS, plans, SEEDS,
                budget, workers, logger, steps=steps)
    contrasts, unavailable, absolute = [], [], {}
    controls = ("s1-base-zeroshot", "s1-base-reft", "s1-base-slct-rand", "s1-base-union-rand")
    for arm in MATRIX + EXTRAS:
        lane = arm.split("-")[1]
        for baseline in (f"s1-base-{lane}-rand", "s1-base-reft", arm):
            if not all((OUT / f"{baseline}-seed-{seed}" / code / "metrics.json").exists()
                       for code, seed in product(codes, SEEDS)):
                unavailable.append(dict(arm=arm, baseline=baseline))
                continue
            contrasts.append(compare(root, (arm, None), (baseline, None), codes, SEEDS,
                                     {"all": codes}, control_root=OUT))
    for arm in MATRIX + EXTRAS + controls:
        origin = OUT if arm in controls else root
        cells = {(code, seed): values(origin, arm, code, seed) for code, seed in product(codes, SEEDS)}
        absolute[arm] = {
            metric: float(np.mean([np.mean([cells[code, seed][metric] for seed in SEEDS])
                                   for code in codes])) for metric in METRICS}
    write_json(root / "paired.json", dict(contrasts=contrasts, unavailable=unavailable, absolute=absolute))
    complete(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    setup_gpu()
    logger = logger_for("rq8-matrix")
    source = source_data()
    root = ROOT_DIR
    if args.smoke:
        root = root / "smoke/matrix"
        source = source.subset(np.arange(64))
    points = warmup(root / "s00-warmup-selfcos", source, logger, **(
        dict(steps=2, interval=1, count=8) if args.smoke else {}))
    run(root, source, ("07",) if args.smoke else tuple(TASKS), points, args.workers,
        logger, budget=4 if args.smoke else OPTIONS["budget"],
        steps=2 if args.smoke else CONFIG["training_steps"], smoke=args.smoke)


if __name__ == "__main__":
    main()
