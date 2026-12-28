"""Compare grouped and task-weighted inference for complete Chronos-2 arms."""
import argparse
from functools import cache
import json
import time

import numpy as np

from alignment_report import DOMAINS, METRICS, csv_write, metrics
from configs.logger import configure_logger, format_duration
from preflight import PROJECT, ROOT, configuration, destination
from queue_plan import BASELINES, LETS, OVERLAP, UNION
from scripts.tools.exp_runtime.run import complete, stage, write_json
from train_random import RQ1 as RANDOM
from zero_shot import BATCH as ZERO_SHOT


BATCH = "gbds1225-check1/chronos-main-table-statistics-v1"
FINAL = "gbds1225-check1/chronos-main-table-statistics-final-v1"
MOIRAI_CORE = "gbds1225-check1/moirai-main-table-core-statistics-v1"
MOIRAI_FINAL = "gbds1225-check1/moirai-main-table-statistics-final-v1"
REPLICATES = 10_000
SEED = 0
ARMS = {
    "zero-shot": (ZERO_SHOT, ""),
    "full": (BASELINES, "full-seed-{seed}"),
    "reft": (BASELINES, "reft-{task}-seed-{seed}"),
    "slct-rand": (RANDOM, "seed-{seed}"),
    "trajectory-quota": (OVERLAP, "trajectory-quota-{task}-seed-{seed}"),
    "union-rand": (UNION, "union-random-{task}-seed-{seed}"),
}
for method in ("max-cos", "linear-cos", "linear-dot"):
    for mode, cell_mode in (("slct", "selected"), ("union", "union")):
        ARMS[f"{mode}-{method}"] = (LETS, f"{method}-{cell_mode}-{{task}}-seed-{{seed}}")

COMPARISONS = {
    "slct": [
        *((arm, "slct-rand") for arm in (
            "zero-shot", "full", "reft", "trajectory-quota",
            "slct-max-cos", "slct-linear-cos", "slct-linear-dot",
        )),
        *(("slct-max-cos", arm) for arm in ("full", "zero-shot", "trajectory-quota", "slct-linear-cos")),
        ("slct-linear-dot", "slct-linear-cos"),
    ],
    "union": [
        *((arm, "union-rand") for arm in ("union-max-cos", "union-linear-cos", "union-linear-dot")),
        *(("union-rand", arm) for arm in ("zero-shot", "reft", "slct-rand")),
        ("union-linear-dot", "union-linear-cos"),
        ("union-max-cos", "union-linear-cos"),
    ],
}


@cache
def load(path):
    result = metrics(path)
    if not result:
        raise FileNotFoundError(f"Missing completed evaluation: {path}")
    return result


def value(arms, arm, task, seed, domain, metric):
    batch, pattern = arms[arm]
    return load(destination(batch) / pattern.format(task=task, seed=seed))[task][domain][metric]


def analysis_protocol(model, extended):
    arms = ARMS.copy()
    tests = {mode: list(pairs) for mode, pairs in COMPARISONS.items()}
    if model == "moirai":
        model_rq11 = "gbds1225-rq1-1/moirai-main-table-core-v1"
        model_rq12 = "gbds1225-rq1-2/moirai-main-table-core-v1"
        arms.update({
            "zero-shot": ("gbds1225-rq1-1/moirai-zero-shot-v1", ""),
            "full": (model_rq11, "full-seed-{seed}"),
            "reft": (model_rq11, "reft-{task}-seed-{seed}"),
            "slct-rand": (model_rq11, "slct-rand-seed-{seed}"),
            "union-rand": (model_rq12, "union-rand-{task}-seed-{seed}"),
            "trajectory-quota": (model_rq11, "trajectory-quota-{task}-seed-{seed}"),
        })
        for mode, cell_mode in (("slct", "selected"), ("union", "union")):
            for method in ("max-cos", "linear-cos", "linear-dot", "rr-cos"):
                arms[f"{mode}-{method}"] = (model_rq12, f"{method}-{cell_mode}-{{task}}-seed-{{seed}}")
    else:
        model_rq11 = "gbds1225-rq1-1/chronos-metadata-training-v1"
        for mode, cell_mode in (("slct", "selected"), ("union", "union")):
            arms[f"{mode}-rr-cos"] = ("gbds1225-rq1-2/chronos-rr-cos-training-v1",
                                      f"rr-cos-{cell_mode}-{{task}}-seed-{{seed}}")
    if model == "moirai" or extended:
        arms["source-balanced"] = (model_rq11, "source-balanced-seed-{seed}")
        for method in ("meta-domain", "meta-freq"):
            arms[method] = (model_rq11, f"{method}-{{task}}-seed-{{seed}}")
        for method in ("meta-domain", "meta-freq", "source-balanced", "slct-rr-cos"):
            tests["slct"].extend(((method, "slct-rand"), (method, "slct-max-cos")))
        tests["union"].extend((("union-rr-cos", "union-rand"), ("union-rr-cos", "union-max-cos")))
    if extended:
        external = f"gbds1225-rq1-1/{model}-external-method-training-v1"
        for method in ("projected-influence", "loss-guided", "rds-plus", "ts-attr", "lp-mirror"):
            cell = f"{method}-seed-{{seed}}" if method == "loss-guided" else f"{method}-{{task}}-seed-{{seed}}"
            arms[method] = (external, cell)
            tests["slct"].extend((method, baseline) for baseline in
                                 ("slct-rand", "slct-max-cos", "source-balanced", "trajectory-quota"))
    return arms, tests


def bootstrap(values):
    sample = np.random.default_rng(SEED).integers(0, len(values), size=(REPLICATES, len(values)))
    draws = values[sample].mean(axis=1)
    mean = values.mean()
    lower, upper = np.quantile(draws, (.025, .975))
    centered_p = (1 + np.count_nonzero(abs(draws - mean) >= abs(mean))) / (REPLICATES + 1)
    return dict(units=len(values), mean_delta_percent=float(mean), ci_low=float(lower),
                ci_high=float(upper), bootstrap_p=float(centered_p))


def holm(p_values):
    p_values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p_values, kind="stable")
    factors = np.arange(len(order), 0, -1)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p_values[order] * factors))
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("chronos", "moirai"), default="chronos")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    if args.model == "moirai":
        dest = destination(MOIRAI_FINAL if args.extended else MOIRAI_CORE)
    else:
        dest = destination(FINAL if args.extended else BATCH)
    arm_paths, comparisons_to_run = analysis_protocol(args.model, args.extended)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-main-table-stats", PROJECT, "main-table-stats", "setup",
                              script_stage_format=True)
    tasks = json.loads((ROOT / "configs/data/dataset_groups.json").read_text())["tasks"]
    seeds = configuration()["training_seeds"]
    main = list(tasks)
    sensitivity = [task for task in main if task not in {"07", "10", "23", "26"}]
    subsets = {"all": main, "without-pilot": sensitivity}
    comparisons, paired = [], []
    logger.info("stage=config task_count=%d seeds=%s replicates=%d bootstrap_seed=%d",
                len(main), seeds, REPLICATES, SEED)
    for mode, arms in comparisons_to_run.items():
        with stage(logger, mode):
            for treatment, control in arms:
                for domain in DOMAINS:
                    for metric in METRICS:
                        task_delta = {}
                        for task in main:
                            deltas = []
                            for seed in seeds:
                                a = value(arm_paths, treatment, task, seed, domain, metric)
                                b = value(arm_paths, control, task, seed, domain, metric)
                                if not np.isfinite(a) or not np.isfinite(b) or b <= 0:
                                    raise ValueError(f"Invalid metric for {control}/{task}/{seed}/{domain}/{metric}")
                                delta = 100 * (a / b - 1)
                                deltas.append(delta)
                                paired.append(dict(mode=mode, treatment=treatment, control=control, task=task,
                                                   seed=seed, dataset_group=tasks[task]["group"],
                                                   domain=domain, metric=metric, delta_percent=delta))
                            task_delta[task] = np.mean(deltas)
                        for subset, codes in subsets.items():
                            groups = {}
                            for task in codes:
                                groups.setdefault(tasks[task]["group"], []).append(task_delta[task])
                            for weighting, values in (
                                ("task", [task_delta[task] for task in codes]),
                                ("dataset", [np.mean(group) for group in groups.values()]),
                            ):
                                comparisons.append(dict(
                                    model="chronos2" if args.model == "chronos" else "moirai2", mode=mode, treatment=treatment, control=control,
                                    subset=subset, weighting=weighting, domain=domain, metric=metric,
                                    **bootstrap(np.array(values)), holm_p=None,
                                    within_0_5_percent=None, within_1_percent=None, within_2_percent=None,
                                ))
    families = {}
    for result in comparisons:
        if result["metric"] in ("mase", "wql"):
            key = result["mode"], result["subset"], result["weighting"]
            families.setdefault(key, []).append(result)
        for field, threshold in (
            ("within_0_5_percent", .5), ("within_1_percent", 1), ("within_2_percent", 2),
        ):
            result[field] = result["ci_low"] > -threshold and result["ci_high"] < threshold
    for family in families.values():
        adjusted = holm([row["bootstrap_p"] for row in family])
        for row, p_value in zip(family, adjusted, strict=True):
            row["holm_p"] = float(p_value)
    with stage(logger, "publish"):
        csv_write(dest / "summary.csv", comparisons)
        csv_write(dest / "paired.csv", paired)
        write_json(dest / "manifest.json", dict(
            replicates=REPLICATES, seed=SEED, tasks=len(main), seeds=seeds,
            groups=len({item["group"] for item in tasks.values()}),
            families={":".join(key): len(group) for key, group in families.items()},
            delta="100 * (treatment / control - 1), averaged over paired seeds first.",
            p_value="Two-sided centered bootstrap; Holm includes both domains and both primary metrics.",
            interval="Unadjusted percentile interval; assess Holm p separately.",
        ))
        complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
