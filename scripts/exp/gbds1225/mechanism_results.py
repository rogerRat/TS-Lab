"""Publish paired Chronos mechanism comparisons from completed queue cells."""
import json
import time

import numpy as np
from scipy.stats import spearmanr

from preflight import PROJECT, configuration, destination
from alignment_report import METRICS, DOMAINS, csv_write, metrics
from configs.logger import configure_logger, format_duration
from fold_metrics import BATCH as FOLDS
from one_step_decomposition import BATCH as STEPS, DRIFT_STEPS
from queue_plan import BASELINES, EXPOSURE, LETS, OBSERVATIONS, POINT_CURVES, UNION
from reft_early_stop import BATCH as EARLY
from scripts.tools.exp_runtime.run import complete, stage, write_json
from temporal_reference_score import BATCH as TEMPORAL, HISTORY_ARMS
from train_random import RQ1 as RANDOM
from wrong_reference import BATCH as WRONG


BATCH = "gbds1225-queue/chronos-mechanism-report-v1"
LONG = "gbds1225-rq1-2/chronos-long-warmup-training-v1"
HISTORY = "gbds1225-rq3-2/chronos-reference-density-v1"


def metrics_at(batch, cell, task, step=None):
    return metrics(destination(batch) / cell, step)[task]


def paired(task, family, fold, domain, arms, pairs):
    result = []
    for treatment, control in pairs:
        for metric in METRICS:
            value = arms[treatment][metric]
            reference = arms[control][metric]
            result.append(dict(task=task, family=family, fold=fold, domain=domain, metric=metric,
                               treatment=treatment, control=control, delta=value - reference,
                               delta_percent=100 * (value / reference - 1) if reference else None))
    return result


def main():
    began = time.monotonic()
    output = destination(BATCH)
    output.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-mechanism-results", PROJECT, "mechanism-results", "setup",
                              script_stage_format=True)
    rows, trials, drift, associations = [], [], [], []
    for number, case in enumerate(configuration()["task_definitions"], 1):
        code = f"{number:02d}"
        with stage(logger, f"task-{code}"):
            random = metrics_at(RANDOM, "seed-0", code)
            lets = metrics_at(LETS, f"max-cos-selected-{code}-seed-0", code)
            early = metrics_at(EARLY, code, code)
            union = metrics_at(UNION, f"union-random-{code}-seed-0", code)
            exposure = metrics_at(EXPOSURE, f"exposure-reft-{code}", code)
            ref = metrics_at(BASELINES, f"reft-{code}-seed-0", code)
            long_metrics = metrics(destination(LONG) / f"max-cos-long-warmup-{code}").get(code)
            history = {arm: metrics_at(HISTORY, f"{arm}-{code}", code) for arm in HISTORY_ARMS}
            for domain in DOMAINS:
                rows.extend(paired(code, "early-stop", "", domain, dict(
                    union=union[domain], early=early[domain], exposure=exposure[domain], reft=ref[domain]),
                    [("union", x) for x in ("early", "exposure", "reft")]))
                if long_metrics:
                    rows.extend(paired(code, "long-warmup", "", domain, dict(
                        long=long_metrics[domain], short=lets[domain], random=random[domain]),
                        [("long", "short"), ("long", "random")]))
                rows.extend(paired(code, "reference-density", "", domain, {
                    **{k: v[domain] for k, v in history.items()}, "full-history": lets[domain],
                }, [("near", "far"), ("near", "middle"), ("middle", "far"),
                    ("dense-third", "far"), ("dense-third", "middle"), ("dense-third", "near"),
                    ("dense-two-thirds", "dense-third"), ("full-history", "dense-two-thirds")]))
            for step in OBSERVATIONS:
                place = metrics_at(WRONG, f"wrong-ref-inplace-{code}", code, step)
                correct = metrics_at(POINT_CURVES, f"top-inplace-{code}-seed-0", code, step)
                neutral = metrics_at(POINT_CURVES, "random-inplace-seed-0", code, step)
                for domain in DOMAINS:
                    rows.extend(paired(code, "wrong-reference", str(step), domain,
                                       dict(wrong=place[domain], top=correct[domain], random=neutral[domain]),
                                       [("wrong", "top"), ("wrong", "random")]))
            folded = json.loads((destination(FOLDS) / code / "metrics.json").read_text())
            for fold, other in (("a", "b"), ("b", "a")):
                rows.extend(paired(code, "test-fold", fold, "tst", {
                    "same": folded[f"signed-{fold}"][fold], "cross": folded[f"signed-{other}"][fold],
                    "absolute": folded[f"abs-{fold}"][fold], "recent": folded[f"recent-{fold}"][fold],
                    "random": folded["random"][fold],
                }, [("same", "cross"), ("same", "absolute"), ("cross", "random"), ("cross", "recent")]))
            for anchor in ("top", "random"):
                for step in DRIFT_STEPS:
                    report = json.loads((destination(STEPS) / f"{anchor}-{code}/step-{step:04d}.json").read_text())
                    for field in ("drift_from_origin", "contemporaneous"):
                        drift.extend(dict(task=code, anchor=anchor, step=step, contrast=field, arm=arm, **stats)
                                     for arm, stats in report[field].items())
                    for field in ("trials", "full_pool_audit"):
                        trials.extend(dict(task=code, anchor=anchor, step=step, arm=arm, scope=field, **stats)
                                      for arm, stats in report.get(field, {}).items())
            temp = json.loads((destination(TEMPORAL) / code / "manifest.json").read_text())
            for name in METRICS:
                near, far = [history[label]["tst"][name] for label in ("near", "far")]
                if far:
                    associations.append(dict(task=code, metric=name, history_windows=case["history"],
                                             direction_variance=float(np.mean(list(temp["direction_variance"].values()))),
                                             relative_near_far=100 * (near / far - 1)))
    with stage(logger, "publish"):
        groups = {}
        for row in rows:
            key = tuple(row[field] for field in ("family", "fold", "domain", "metric", "treatment", "control"))
            if row["delta_percent"] is not None:
                groups.setdefault(key, []).append(row["delta_percent"])
        keys = ("family", "fold", "domain", "metric", "treatment", "control")
        pooled = [dict(zip(keys, k, strict=True), mean_percent=float(np.mean(v)), n=len(v),
                       wins=int((np.asarray(v) < 0).sum())) for k, v in groups.items()]
        correlations = {}
        for name in METRICS:
            values = [r for r in associations if r["metric"] == name]
            for x in ("direction_variance", "history_windows"):
                coefficient = spearmanr([r[x] for r in values], [r["relative_near_far"] for r in values]).statistic
                correlations[f"{name}:{x}"] = float(coefficient) if np.isfinite(coefficient) else None
        csv_write(output / "paired.csv", rows)
        csv_write(output / "summary.csv", pooled)
        csv_write(output / "single_step.csv", trials)
        csv_write(output / "gradient_drift.csv", drift)
        csv_write(output / "temporal_directions.csv", associations)
        write_json(output / "correlations.json", correlations)
        complete(output)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - began), output)


if __name__ == "__main__":
    main()
