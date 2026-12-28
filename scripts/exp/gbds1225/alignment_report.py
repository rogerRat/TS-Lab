"""Summarize published GBDS cosine scores and pair them with downstream metrics."""
import argparse
import csv
import fcntl
import json
import time

import numpy as np
from scipy.stats import pearsonr, spearmanr

from preflight import PROJECT, destination
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.run import complete, stage, write_json
from score_cache import BATCH as SCORES
from scripts.tools.exp_runtime.scoring import ranked_prefix
from train_random import RQ1 as RANDOM
from queue_plan import LETS, POINT_CURVES


BATCH = "gbds1225-alignment/chronos-score-report-v1"
FINAL = "gbds1225-alignment/chronos-score-report-final-v1"
EDGES = np.linspace(-1, 1, 41)
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
DOMAINS = ("ref", "tst")
METRICS = ("loss", "mase", "wql")
STEPS = (1, 2, 5, 10, 20, 50, 1000)


def summary(values):
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ValueError("No finite cosine scores")
    quantiles = np.quantile(finite, (0, .1, .25, .5, .75, .9, .95, .99, 1))
    result = dict(zip(("min", "p10", "p25", "median", "p75", "p90", "p95", "p99", "max"),
                      quantiles.tolist(), strict=True))
    result.update(n=len(finite), excluded=len(values)-len(finite),
                  mean=float(finite.mean(dtype=np.float64)), std=float(finite.std(dtype=np.float64)),
                  histogram=np.histogram(finite, EDGES)[0].tolist())
    result.update({f"gt_{t:g}": float((finite > t).mean()) for t in THRESHOLDS})
    if sum(result["histogram"]) != len(finite):
        raise ValueError("Cosine scores outside histogram bounds")
    return result


def association(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
        return dict(n=len(x), spearman=None, pearson=None)
    return dict(n=len(x), spearman=float(spearmanr(x, y).statistic),
                pearson=float(pearsonr(x, y).statistic))


def csv_write(path, rows):
    if not rows:
        return
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def metrics(folder, step=None):
    path = folder / ("per_task_metrics.json" if step is None else f"metrics-step-{step:04d}.json")
    if not path.is_file() or (step is None and not (folder / ".complete").is_file()):
        return {}
    return json.loads(path.read_text())


def selected_rows(folder, name):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
        rows = data["rows"]
    if len(np.unique(rows)) != 14318:
        raise ValueError(f"Unexpected selected rows: {folder}/{name}")
    return rows


def build(dest, logger):
    score_root = destination(SCORES)
    train_root = destination(LETS)
    curve_root = destination(POINT_CURVES)
    random = [metrics(destination(RANDOM) / f"seed-{seed}") for seed in range(3)]
    tasks, bins, effects, ranks, decile_results, curve_pairs = {}, [], [], [], [], []
    for i in range(1, 33):
        code = f"{i:02d}"
        folder = score_root / code
        if not (folder / ".complete").is_file():
            raise ValueError(f"Missing task scores: {code}")
        with np.load(folder / "scores.npz", allow_pickle=False) as data:
            scores = data["scores"]
        result = {}
        for method, row in (("max-cos", 0), ("linear-cos", 1)):
            values = scores[row]
            pools = {"all": summary(values), "top": summary(values[selected_rows(folder, method)])}
            pools["z"] = (pools["top"]["mean"] - pools["all"]["mean"]) / pools["all"]["std"]
            result[method] = pools
            for label in ("all", "top"):
                for j, count in enumerate(pools[label]["histogram"]):
                    bins.append(dict(task=code, method=method, pool=label, left=round(float(EDGES[j]), 2),
                                     right=round(float(EDGES[j+1]), 2), count=count))
            paired = [metrics(train_root / f"{method}-selected-{code}-seed-{seed}").get(code)
                      for seed in range(3)]
            for domain in DOMAINS:
                for metric in METRICS:
                    gain = [100 * (base[code][domain][metric] - arm[domain][metric]) / base[code][domain][metric]
                            for base, arm in zip(random, paired, strict=True)
                            if arm is not None and code in base and base[code][domain][metric] != 0]
                    if gain:
                        effects.append(dict(task=code, method=method, domain=domain, metric=metric,
                                            paired_seeds=len(gain), gain_percent=float(np.mean(gain))))
        tasks[code] = result
        values = scores[3]
        valid = np.flatnonzero(np.isfinite(values))
        ordered = valid[np.lexsort((valid, values[valid]))]
        strata = np.array_split(ordered, 10)
        for name, selection, population in [
                *((f"d{k}", f"point500-d{k}", s) for k, s in enumerate(strata, 1)),
                ("top", "point500-max-cos", ranked_prefix(values, 14318)),
                ("bottom-filter", "point500-bottom-filter", np.concatenate(strata[1:]))]:
            rows = selected_rows(folder, selection)
            if not np.isin(rows, population).all():
                raise ValueError(f"Selection tier mismatch: {code}/{name}")
            decile_results.append(dict(task=code, arm=name, n=len(rows),
                                       mean=float(values[rows].mean(dtype=np.float64)),
                                       median=float(np.median(values[rows])),
                                       lower=float(values[population].min()),
                                       upper=float(values[population].max())))
        logger.info("stage=progress task=%d/32", i)
    ref_counts = {}
    with np.load(destination("gbds1225-check1/data-contract-v1") / "task_window_ids.npz", allow_pickle=False) as data:
        ref_counts = {code: len(data[f"{code}_history"]) for code in tasks}
    cardinality = {}
    for method in ("max-cos", "linear-cos"):
        cardinality[method] = association([np.log(ref_counts[c]) for c in tasks],
                                         [tasks[c][method]["top"]["mean"] for c in tasks])
        ranking = sorted(tasks, key=lambda c: (tasks[c][method]["top"]["mean"], c))
        for domain in DOMAINS:
            for metric in METRICS:
                subset = {r["task"]: r["gain_percent"] for r in effects
                          if r["method"] == method and r["domain"] == domain and r["metric"] == metric
                          and r["paired_seeds"] == 3}
                for field in ("mean", "p90", "gt_0.7"):
                    item = association([tasks[c][method]["top"][field] for c in subset], list(subset.values()))
                    ranks.append(dict(method=method, domain=domain, metric=metric, predictor=field, **item))
                for label, codes in (("bottom8", ranking[:8]), ("top8", ranking[-8:])):
                    gains = [subset[c] for c in codes if c in subset]
                    ranks.append(dict(method=method, domain=domain, metric=metric, predictor=label,
                                      n=len(gains), spearman=None, pearson=None,
                                      group_mean_gain_percent=float(np.mean(gains)) if len(gains) == 8 else None,
                                      task_ids=codes))
    by_arm = {(item["task"], item["arm"]): item for item in decile_results}
    for code in tasks:
        for arm in [*(f"d{k}" for k in range(1, 11)), "top", "bottom-filter"]:
            name = f"{arm}-inplace-{code}" + ("-seed-0" if arm == "top" else "")
            path = curve_root / name
            base = metrics(path, 0).get(code)
            if not base:
                continue
            for step in STEPS:
                obs = metrics(path, step).get(code)
                if not obs:
                    continue
                for domain in DOMAINS:
                    for metric in METRICS:
                        initial = base[domain][metric]
                        if initial:
                            curve_pairs.append(dict(task=code, arm=arm, step=step, domain=domain, metric=metric,
                                                    cosine=by_arm[code, arm]["mean"],
                                                    gain_percent=100*(initial-obs[domain][metric])/initial))
    groups = {}
    for r in curve_pairs:
        if r["arm"] != "bottom-filter":
            groups.setdefault((r["task"], r["step"], r["domain"], r["metric"]), []).append(r)
    correlations = [dict(task=k[0], step=k[1], domain=k[2], metric=k[3],
                         **association([r["cosine"] for r in rows], [r["gain_percent"] for r in rows]))
                    for k, rows in sorted(groups.items()) if len(rows) == 11]
    csv_write(dest / "histogram.csv", bins)
    csv_write(dest / "paired_gains.csv", effects)
    csv_write(dest / "decile_alignment.csv", decile_results)
    csv_write(dest / "curve_alignment.csv", curve_pairs)
    csv_write(dest / "curve_correlations.csv", correlations)
    report = dict(tasks=tasks, history_reference_counts=ref_counts, reference_count_association=cardinality,
                  alignment_gain=ranks, curve_correlations=len(correlations),
                  paired_curves=len(curve_pairs))
    write_json(dest / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    dest = destination(FINAL if args.final else BATCH)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("alignment-report", PROJECT, "alignment-report", "setup", script_stage_format=True)
    start = time.monotonic()
    logger.info("stage=config tasks=32 budget=14318 output=%s", dest)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with stage(logger, "alignment"):
            build(dest, logger)
        complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic()-start), dest)


if __name__ == "__main__":
    main()
