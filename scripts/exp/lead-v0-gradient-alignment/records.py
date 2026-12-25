"""Validate and export the single completed experiment batch."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys
import yaml

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from configs.paths import output_path

EXPERIMENT = "lead-v0-gradient-alignment"
BATCH = EXPERIMENT
ROOT = PROJECT / "outputs" / EXPERIMENT
SELECTORS = {"selector-01": "rr", "selector-02": "linear"}
CONTROLS = ("rand", "full", "reft", "tstt")
SELECTED = ("hist-slct", "tst-slct", "reft+hist-slct", "reft+tst-slct")
TEST_ARMS = ("tst-slct", "reft+tst-slct", "tstt")


def write_csv(path, rows):
    output_path("lead-v0-gradient-alignment", path)
    with path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect():
    run = json.loads((ROOT / "run.json").read_text())
    config = run["config"]
    tasks = run["tasks"]
    assert len(tasks) == 32 and len({x["id"] for x in tasks}) == 32
    rows = []
    for item in tasks:
        dest = PROJECT / item["path"]
        methods = [("shared", "controls", "zero-shot")]
        methods += [("shared", "controls", a) for a in CONTROLS]
        methods += [(s, d, a) for d, s in SELECTORS.items() for a in SELECTED]
        for selector, group, arm in methods:
            for seed in ([None] if arm == "zero-shot" else config["training_seeds"]):
                name = "zero-shot-metrics.json" if seed is None else "%s-seed-%d-metrics.json" % (arm, seed)
                path = dest / group / name
                record = json.loads(path.read_text())
                assert all(math.isfinite(record[k]) for k in ("mase", "mae", "wql")), path
                informed = arm in TEST_ARMS
                assert record["test_informed"] == informed, path
                training = record.get("training")
                if seed is not None:
                    assert training["seed"] == seed and training["steps"] == config["training_steps"], path
                    assert training["initial_revision"] == config["model_revision"], path
                    assert training["sample_exposures"] == config["training_steps"] * config["batch_size"], path
                rows.append(dict(experiment=EXPERIMENT, batch=BATCH, task=item["id"], selector=selector,
                    arm=arm, seed=seed, test_informed=informed, mase=record["mase"], mae=record["mae"],
                    wql=record["wql"], source_metrics=str(path.relative_to(PROJECT)),
                    training_json=json.dumps(training,sort_keys=True)))
    assert len(rows) == 1184
    return run, rows


def export():
    run, rows = collect()
    original = json.loads((ROOT / "provenance/metric-records.json").read_text())
    key = lambda r: (r["task"],r["selector"],r["arm"],str(r["seed"]) if r["seed"] is not None else "")
    before = {key(r):r for r in original}
    assert len(before) == len(rows)
    for r in rows:
        previous = before[key(r)]
        assert all(float(previous[k]) == r[k] for k in ("mase","mae","wql"))
    groups = defaultdict(list)
    for r in rows: groups[(r["task"],r["selector"],r["arm"])].append(r)
    averaged = []
    for (task,selector,arm), group in groups.items():
        row = dict(experiment=EXPERIMENT,batch=BATCH,task=task,selector=selector,arm=arm,
                   seed_count=len(group),test_informed=arm in TEST_ARMS)
        assert len(group) == (1 if arm == "zero-shot" else 3)
        for metric in ("mase","mae","wql"):
            row[metric+"_mean"] = mean(r[metric] for r in group)
            row[metric+"_std"] = stdev(r[metric] for r in group) if len(group)>1 else None
        averaged.append(row)
    ranks = []
    for task in sorted({r["task"] for r in averaged}):
        task_rows = [r for r in averaged if r["task"] == task]
        assert len(task_rows)==13
        for metric in ("mase","wql"):
            values = { (r["selector"],r["arm"]):r[metric+"_mean"] for r in task_rows }
            for r in task_rows:
                value = values[(r["selector"],r["arm"])]
                rank = 1+sum(x<value for x in values.values())+(sum(x==value for x in values.values())-1)/2
                ranks.append(dict(experiment=EXPERIMENT,batch=BATCH,task=task,selector=r["selector"],
                    arm=r["arm"],test_informed=r["test_informed"],metric=metric,rank=rank,
                    beats_rand=value<values[("shared","rand")],beats_zero_shot=value<values[("shared","zero-shot")]))
    rank_groups = defaultdict(list)
    for r in ranks: rank_groups[(r["metric"],r["selector"],r["arm"])].append(r)
    summary = []
    for (metric,selector,arm), group in rank_groups.items():
        assert len(group)==32
        summary.append(dict(experiment=EXPERIMENT,batch=BATCH,metric=metric,selector=selector,arm=arm,
            test_informed=arm in TEST_ARMS,task_count=32,average_rank=mean(r["rank"] for r in group),
            wins_vs_rand=sum(r["beats_rand"] for r in group),wins_vs_zero_shot=sum(r["beats_zero_shot"] for r in group)))
    summary.sort(key=lambda r:(r["metric"],r["average_rank"]))
    tables = output_path("lead-v0-gradient-alignment",ROOT / "tables"); tables.mkdir(exist_ok=True)
    for name, data in (("results_by_seed",rows),("results_by_task",averaged),("ranks_by_task",ranks),("rank_and_wins",summary)):
        write_csv(tables / (name+".csv"),data)
    frozen = dict(experiment=EXPERIMENT,batch=BATCH,training_config=run["config"],tasks=run["tasks"],
        selectors=SELECTORS,test_informed_arms=list(TEST_ARMS),
        initialization="Public pretrained weights for each arm; warmup weights are only for scoring.",
        mixing="Uniform sampling with replacement over all windows in the combined pool; no fixed ratio.",
        boundary="All reference windows end before the first test target; TIME excludes validation.",
        full="All stride-128 source candidates are eligible; 1000 updates do not exhaust the pool.",
        aggregation="Average three seeds per task, then equal task weighting; average ties; strict wins; 13 methods including test-informed controls.",
        compute_budget="Equal post-training updates only; scoring costs are not equalized.")
    (ROOT / "experiment.yaml").write_text("# Frozen configuration for the completed experiment batch.\n"+yaml.safe_dump(frozen,sort_keys=False,allow_unicode=False),encoding="ascii")
    assert yaml.safe_load((ROOT / "experiment.yaml").read_text())==frozen
    validation=dict(experiment=EXPERIMENT,batch=BATCH,tasks=32,methods=13,seed_rows=len(rows),task_rows=len(averaged),
        rank_rows=len(ranks),summary_rows=len(summary),original_metric_fields_checked=len(rows)*3,hashes_computed=False)
    previous_validation=ROOT / "provenance/validation.json"
    if previous_validation.exists():
        previous=json.loads(previous_validation.read_text())
        for key in ("binary_sizes_checked","broken_links","protocol_tests_passed"):
            if key in previous:validation[key]=previous[key]
    (ROOT / "provenance/validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    return run,rows,summary
