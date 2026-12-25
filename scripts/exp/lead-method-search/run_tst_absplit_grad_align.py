"""Diagnose cross-fold gradient alignment and source selection without training."""

import argparse
import csv
import fcntl
import json
import time

import numpy as np
import torch

from common import (
    BASELINE, EXPERIMENT, OUTPUT as PILOT, ROOT, SOURCE_SKETCHES, WARMUP,
    complete, output_path, project_path, task_data, validate_source, write_json,
)
from run import (
    configure_logger, format_duration, make_probe, read_source, replace_or_check_json,
    source_directions, stage,
)
from run_lead_method_search_pipeline import history_cache
from run_tst_absplit_slct import OUTPUT as SPLIT, split_references, test_folds
from run_tst_slct_abs import OUTPUT as TEST_CACHE
from scoring import ranked_prefix

BATCH = "tst-absplit-grad-align"
GROUP = f"{EXPERIMENT}/{BATCH}"
OUTPUT = output_path(EXPERIMENT, ROOT / "outputs" / GROUP)
PAIRS = ((0, 1, "a_b"), (2, 1, "hist_b"), (2, 0, "hist_a"))
FAMILIES = ("EPF", "ENTSO-E", "Coastal_T_S", "other")


def family(task):
    if task.startswith("fev/"):
        dataset = task.split("-", 1)[-1]
        if dataset.startswith("epf_"):
            return "EPF"
        if dataset.startswith("entsoe_"):
            return "ENTSO-E"
    if task.startswith("time/Coastal_T_S/"):
        return "Coastal_T_S"
    return "other"


def mean_direction(vectors):
    if not len(vectors):
        raise ValueError("No nonzero reference directions")
    centroid = vectors.mean(axis=0, dtype=np.float64)
    norm = np.linalg.norm(centroid)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid reference centroid")
    return centroid, float(norm)


def read_centroids(tasks, config, logger):
    probe = None
    for item in tasks:
        label = item["id"]
        task = project_path(item["path"])
        dest = OUTPUT / "runs" / task.name
        dest.mkdir(parents=True, exist_ok=True)
        cache = dest / "centroids.json"
        if cache.is_file():
            yield json.loads(cache.read_text())
            continue
        with stage(logger, f"{label}/reference-centroids"):
            history, test, _, _ = task_data(item, config)
            folds = test_folds(test, config["horizon"])
            split = SPLIT / "runs" / task.name
            saved = json.loads((split / "folds.json").read_text())
            references = split_references(item, test, config)
            for fold, rows, (vectors, ids) in zip(("a", "b"), folds, references):
                selection = split / f"selection-{fold}"
                if (saved[fold]["window_ids"] != test.ids[rows].tolist()
                        or saved[fold]["nonzero_references"] != len(vectors)
                        or not np.array_equal(ids, np.load(selection / "reference_window_ids.npy"))):
                    raise ValueError(f"Frozen split references differ: {label}/{fold}")
            pilot_path = PILOT / "runs" / task.name
            reused = (pilot_path / "history/.complete").is_file()
            if not reused and not (dest / "history/.complete").is_file() and probe is None:
                probe = make_probe(config, WARMUP)
            history_vectors, valid = history_cache(history, pilot_path if reused else dest,
                                                   probe, config, item, logger)
            expected = np.load(task / "selector-01/hist-slct-selection/reference_window_ids.npy")
            if (history_vectors.shape != (len(history), config["projection_dimension"])
                    or history_vectors.dtype != np.float32 or valid.shape != (len(history),)
                    or valid.dtype != np.bool_ or not np.array_equal(history.ids[valid], expected)):
                raise ValueError(f"Invalid historical cache: {label}")
            valid_history = history_vectors[valid]
            if not np.allclose(np.linalg.norm(valid_history, axis=1), 1, rtol=0, atol=2e-6):
                raise ValueError(f"Invalid historical unit directions: {label}")
            directions = [references[0][0], references[1][0], valid_history]
            means, norms = zip(*(mean_direction(vectors) for vectors in directions))
            unit = [mean / norm for mean, norm in zip(means, norms)]
            metrics = {f"cos_{name}": float(np.clip(unit[i] @ unit[j], -1, 1))
                       for i, j, name in PAIRS}
            metrics.update(
                task=label, family=family(label), task_directory=task.name,
                history_cache="extfut-pilot" if reused else BATCH,
                test_windows=len(test), history_windows=len(history),
                a_nonzero=len(directions[0]), b_nonzero=len(directions[1]),
                hist_nonzero=len(directions[2]), a_centroid_norm=norms[0],
                b_centroid_norm=norms[1], hist_centroid_norm=norms[2],
            )
            metrics["cos_delta"] = metrics["cos_a_b"] - metrics["cos_hist_b"]
            write_json(cache, dict(metrics=metrics, means=[mean.tolist() for mean in means]))
        yield json.loads(cache.read_text())


def selection_rows(path, source, valid, k):
    if not (path / ".complete").is_file():
        raise ValueError(f"Incomplete RR selection: {path}")
    rows = np.load(path / "selected.npy", allow_pickle=False)
    ids = np.load(path / "source_window_ids.npy", allow_pickle=False)
    if (rows.shape != (k,) or rows.dtype.kind not in "iu" or np.unique(rows).size != k
            or rows.min() < 0 or rows.max() >= len(source) or not valid[rows].all()
            or not np.array_equal(ids, source.ids[rows])):
        raise ValueError(f"Invalid RR selection: {path}")
    return rows


def add_overlaps(metrics, prefix, selections, k):
    for i, j, name in PAIRS:
        shared = int(np.intersect1d(selections[i], selections[j], assume_unique=True).size)
        metrics[f"{prefix}_{name}_intersection"] = shared
        metrics[f"{prefix}_{name}_shared_fraction"] = shared / k
        metrics[f"{prefix}_{name}_jaccard"] = shared / (2 * k - shared)
    metrics[f"{prefix}_delta"] = (
        metrics[f"{prefix}_a_b_shared_fraction"] - metrics[f"{prefix}_hist_b_shared_fraction"]
    )


def score_task(record, item, source, resident, k, previous):
    metrics = record["metrics"]
    src, valid = resident
    means = torch.as_tensor(record["means"], dtype=src.dtype, device=src.device)
    linear = []
    for centroid in means:
        scores = torch.mv(src, centroid).cpu().numpy()
        scores[~valid] = -np.inf
        linear.append(ranked_prefix(scores, k))
    split_run = SPLIT / "runs" / metrics["task_directory"]
    history_selection = project_path(item["path"]) / "selector-01/hist-slct-selection"
    rr = [selection_rows(path, source, valid, k) for path in (
        split_run / "selection-a", split_run / "selection-b", history_selection)]
    add_overlaps(metrics, "linear", linear, k)
    add_overlaps(metrics, "rr", rr, k)
    metrics.update(previous)
    return metrics


def previous_results():
    with (SPLIT / "by_task.csv").open() as stream:
        results = {}
        for row in csv.DictReader(stream):
            key = row["metric"]
            split, hist = (float(row[col]) for col in ("tst-absplit-slct (rr)", "hist-slct (rr)"))
            results.setdefault(row["task"], {}).update({
                f"split_{key}": split, f"hist_{key}": hist,
                f"split_vs_hist_{key}_relative": split / hist - 1 if hist else None,
                f"split_vs_hist_{key}": row["vs hist-slct (rr)"],
            })
    return results


def write_csv(path, rows):
    pending = path.with_suffix(".partial")
    with pending.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def publish(records, k, n_valid):
    columns = ("cos_a_b", "cos_hist_b", "cos_delta", "linear_a_b_shared_fraction",
               "linear_hist_b_shared_fraction", "linear_delta", "rr_a_b_shared_fraction",
               "rr_hist_b_shared_fraction", "rr_delta")
    groups = {
        "all": records,
        "focus_families": [row for row in records if row["family"] != "other"],
        **{name: [row for row in records if row["family"] == name] for name in FAMILIES},
    }
    by_group = []
    for name, rows in groups.items():
        entry = dict(
            group=name, tasks=len(rows),
            positive_cos_delta=sum(row["cos_delta"] > 0 for row in rows),
            mase_wins=sum(row["split_vs_hist_mase"] == "win" for row in rows),
            wql_wins=sum(row["split_vs_hist_wql"] == "win" for row in rows),
        )
        for col in columns:
            values = np.asarray([row[col] for row in rows])
            q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
            entry.update({f"{col}_{key}": float(value) for key, value in
                          (("mean", values.mean()), ("q25", q25), ("median", median), ("q75", q75))})
        by_group.append(entry)
    write_csv(OUTPUT / "by_task.csv", records)
    write_csv(OUTPUT / "by_family.csv", by_group)
    write_json(OUTPUT / "summary.json", dict(
        tasks=len(records), k=k, eligible_source_windows=n_valid, random_shared_fraction=k / n_valid,
        training_steps=0, reused_history_tasks=sum(row["history_cache"] == "extfut-pilot" for row in records),
        groups=by_group,
    ))
    complete(OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    args = parser.parse_args()
    if args.heartbeat_seconds <= 0:
        parser.error("Heartbeat interval must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logger = configure_logger(BATCH, GROUP, BATCH, "diagnostic", script_stage_format=True,
                                  heartbeat_interval_seconds=args.heartbeat_seconds)
        started = time.monotonic()
        with stage(logger, "preflight"):
            launch = json.loads((BASELINE / "run.json").read_text())
            config, tasks = launch["config"], launch["tasks"]
            if (len(tasks) != 32 or len({item["id"] for item in tasks}) != 32
                    or config["projection_dimension"] != 4096 or config["projection_seed"] != 0
                    or config["selection_percent"] != 10):
                raise ValueError("Unexpected frozen diagnostic protocol")
            for path in (PILOT, SPLIT, TEST_CACHE, WARMUP.parent, SOURCE_SKETCHES):
                if not (path / ".complete").is_file():
                    raise ValueError(f"Incomplete upstream asset: {path}")
            split_protocol = json.loads((SPLIT / "protocol.json").read_text())
            test_protocol = json.loads((TEST_CACHE / "protocol.json").read_text())
            pilot_protocol = json.loads((PILOT / "protocol.json").read_text())
            if (split_protocol["tasks"] != tasks or split_protocol["config"] != config
                    or test_protocol["config"] != config or pilot_protocol["model"] != config):
                raise ValueError("Frozen cache protocols differ")
            previous = previous_results()
            if set(previous) != {item["id"] for item in tasks} or any(
                    len(row) != 8 for row in previous.values()):
                raise ValueError("Cross-fold performance table is incomplete")
            logger.info("stage=config tasks=%d dimension=%d projection_seed=%d selection_percent=%d "
                        "warmup=%s training_steps=0 output=%s", len(tasks), config["projection_dimension"],
                        config["projection_seed"], config["selection_percent"], WARMUP, OUTPUT)
            replace_or_check_json(OUTPUT / "protocol.json", dict(
                batch=BATCH, tasks=tasks, config=config, training_steps=0,
                baseline=str(BASELINE), pilot_history=str(PILOT), test_references=str(TEST_CACHE),
                split_batch=str(SPLIT), warmup=str(WARMUP), source_sketches=str(SOURCE_SKETCHES),
                reference_aggregation="equal weight over nonzero unit projected window gradients",
                family_rule="reuse the prior audit's five FEV EPF, three FEV ENTSO-E, four TIME Coastal_T_S",
                ranking="signed centroid top-K and saved signed round-robin",
            ))
        with stage(logger, "reference-centroids"):
            centroids = list(read_centroids(tasks, config, logger))
        with stage(logger, "source-directions"):
            source, audit = read_source(project_path(config["source"]), config)
            validate_source(source, audit, config)
            resident = source_directions(source, SOURCE_SKETCHES, config, logger=logger)
            k = len(source) * config["selection_percent"] // 100
            n_valid = int(resident[1].sum())
            if not 0 < k <= n_valid:
                raise ValueError("Insufficient eligible source candidates")
        with stage(logger, "top-k-overlap"):
            records = []
            for item, row in zip(tasks, centroids):
                task = item["id"]
                with stage(logger, f"{task}/top-k"):
                    records.append(score_task(row, item, source, resident, k, previous[task]))
        with stage(logger, "publish"):
            publish(records, k, n_valid)
        logger.info("stage=summary output=%s elapsed=%s", OUTPUT,
                    format_duration(time.monotonic() - started))


if __name__ == "__main__":
    main()
