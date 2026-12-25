"""Compare the absolute-cosine ablation with four frozen controls."""

import csv
import json
from math import isfinite
from statistics import mean

from common import project_path, write_json

METHODS = ("tst-slct-abs (rr)", "tst-slct (rr)", "hist-slct (rr)", "random", "zero-shot")
METRICS = ("mase", "wql")


def scores(path, windows, seed):
    record = json.loads(path.read_text())
    if (record["windows"] != windows
            or (seed is not None and record["training"]["seed"] != seed)):
        raise ValueError(f"Metric provenance does not match the task and seed: {path}")
    values = tuple(record[metric] for metric in METRICS)
    if not all(value is not None and isfinite(value) for value in values):
        raise ValueError(f"Nonfinite metric: {path}")
    return values


def baseline_scores(tasks, seeds):
    baseline = {}
    for item in tasks:
        root = project_path(item["path"])
        groups = {}
        paths = (("selector-01", "tst-slct"), ("selector-01", "hist-slct"), ("controls", "rand"))
        for method, (directory, arm) in zip(METHODS[1:], paths):
            samples = [scores(root / directory / f"{arm}-seed-{seed}-metrics.json",
                              item["test"], seed) for seed in seeds]
            groups[method] = tuple(map(mean, zip(*samples)))
        groups["zero-shot"] = scores(root / "controls/zero-shot-metrics.json", item["test"], None)
        baseline[item["id"]] = groups
    return baseline


def compare(means, methods=METHODS):
    ranks, comparisons, task_rows = [], [], []
    for index, metric in enumerate(METRICS):
        task_ranks = {method: [] for method in methods}
        totals = {method: {other: 0 for other in methods if other != method} for method in methods}
        for task, group in means.items():
            values = {method: group[method][index] for method in methods}
            ordered = sorted(values.values())
            row = {"task": task, "metric": metric}
            for method, value in values.items():
                rank = ordered.index(value) + (ordered.count(value) + 1) / 2
                task_ranks[method].append(rank)
                row[method] = value
                row[f"{method} rank"] = rank
                for other in totals[method]:
                    totals[method][other] += value < values[other]
            for other in methods[1:]:
                a, b = values[methods[0]], values[other]
                row[f"vs {other}"] = "win" if a < b else "loss" if a > b else "tie"
            task_rows.append(row)
        for method in methods:
            ranks.append({"metric": metric, "method": method, "mean_rank": mean(task_ranks[method]),
                          "first_place_tasks": task_ranks[method].count(1.0),
                          "best_or_tied_tasks": sum(
                              all(group[method][index] <= group[other][index] for other in methods)
                              for group in means.values())})
            for other, wins in totals[method].items():
                losses = totals[other][method]
                comparisons.append({"metric": metric, "method": method, "opponent": other,
                                    "wins": wins, "ties": len(means) - wins - losses, "losses": losses})
    return ranks, comparisons, task_rows


def write_csv(path, rows):
    pending = path.with_suffix(".partial")
    with pending.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def markdown(ranks, comparisons, task_rows, methods=METHODS,
             title="Absolute-cosine round-robin ablation"):
    lines = [
        "# " + title, "",
        "Training arms use their three-seed mean for each task. Zero-shot uses its original score.",
        "Rank 1 is best among the five methods. Ties receive average rank.",
        "MASE uses seasonality 96. Both metrics are minimized.",
        "The two tst-slct methods use test targets to select training windows.", "",
        "| Metric | Method | Mean rank | First outright | Best or tied |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for item in sorted(ranks, key=lambda row: (row["metric"], row["mean_rank"])):
        lines.append("| {metric} | {method} | {mean_rank:.4f} | {first_place_tasks} | {best_or_tied_tasks} |"
                     .format(**item))
    lines.extend(["", "## Pairwise task counts", "",
                  "| Metric | Ablation vs. | Wins | Ties | Losses |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for row in comparisons:
        if row["method"] == methods[0]:
            lines.append("| {metric} | {opponent} | {wins} | {ties} | {losses} |".format(**row))
    for metric in METRICS:
        columns = ["task", *methods, *(f"vs {method}" for method in methods[1:])]
        lines.extend(["", f"## {metric.upper()} by task", "", "| " + " | ".join(columns) + " |",
                      "| " + " | ".join(["---"] * len(columns)) + " |"])
        for row in task_rows:
            if row["metric"] == metric:
                values = [format(row[key], ".8g") if isinstance(row[key], float) else str(row[key])
                          for key in columns]
                lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def publish(output, tasks, seeds, baseline, task_output, *, methods=METHODS,
            title="Absolute-cosine round-robin ablation"):
    means, seed_rows = {}, []
    for item in tasks:
        task = item["id"]
        samples = []
        for seed in seeds:
            cell = task_output(item) / f"seed-{seed}"
            if not (cell / ".complete").is_file():
                raise ValueError(f"Missing completed result: {task}, seed {seed}")
            path = cell / "metrics.json"
            values = scores(path, item["test"], seed)
            samples.append(values)
            seed_rows.append(dict(task=task, seed=seed, mase=values[0], wql=values[1], metrics=str(path)))
        means[task] = {**baseline[task], methods[0]: tuple(map(mean, zip(*samples)))}
    ranks, comparisons, task_rows = compare(means, methods)
    write_csv(output / "by_seed.csv", seed_rows)
    write_csv(output / "by_task.csv", task_rows)
    write_csv(output / "average_ranks.csv", ranks)
    write_csv(output / "pairwise_wins.csv", comparisons)
    pending = output / "comparison.partial"
    pending.write_text(markdown(ranks, comparisons, task_rows, methods, title), encoding="ascii")
    pending.replace(output / "comparison.md")
    write_json(output / "summary.json", dict(tasks=len(tasks), runs=len(seed_rows), ranks=ranks,
                                              pairwise=comparisons))
