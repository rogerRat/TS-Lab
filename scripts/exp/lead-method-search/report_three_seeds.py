"""Publish expansion progress and the combined three-seed benchmark table."""

from collections import defaultdict
import csv
import fcntl
from statistics import mean

from common import BASELINE, BATCH, EXPERIMENT, OUTPUT, write_json
from eval_lead_method_search_summary import build_rows, display, publish_index, update_doc
from scripts.tools.experiment_docs import batch_docs

SEEDS = (0, 1, 2)
EXPANSION = OUTPUT / "three-seed"
METRICS = ("mase", "wql")
RANDOM = ("random", "shared")
ZERO = ("zero-shot", "shared")


def combined_table(rows):
    tasks = {row["task"] for row in rows}
    scores = defaultdict(dict)
    controls = set()
    labels = {"rand": "random", "reft": "refT", "tstt": "testT", "reft+hist-slct": "refT+hist-slct",
              "reft+tst-slct": "refT+tst-slct"}
    with (BASELINE / "tables/results_by_seed.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["task"] not in tasks or (row["arm"] != "zero-shot" and row["seed"] not in ("0", "1", "2")):
                continue
            method = (labels.get(row["arm"], row["arm"]), row["selector"])
            seed = -1 if row["arm"] == "zero-shot" else int(row["seed"])
            scores[row["task"], method][seed] = tuple(float(row[metric]) for metric in METRICS)
            if row["test_informed"] == "True":
                controls.add(method)
    for row in rows:
        method = ("extfut-" + row["method"], row["selector"])
        scores[row["task"], method][row["seed"]] = tuple(row[metric] for metric in METRICS)
    means = defaultdict(dict)
    for (task, method), seeds in scores.items():
        if set(seeds) != ({-1} if method == ZERO else set(SEEDS)):
            raise ValueError(f"Incomplete seed matrix for {task}: {method}")
        means[task][method] = tuple(map(mean, zip(*seeds.values())))
    methods = set(next(iter(means.values())))
    if len(methods) != 19 or any(set(group) != methods for group in means.values()):
        raise ValueError("The combined comparison requires 19 methods on every task")
    ranks = {method: [0., 0.] for method in methods}
    wins = {method: [[0, 0], [0, 0]] for method in methods}
    for group in means.values():
        for i in range(len(METRICS)):
            ordered = sorted(value[i] for value in group.values())
            for method, entry in group.items():
                rank = ordered.index(entry[i]) + (ordered.count(entry[i]) + 1) / 2
                ranks[method][i] += rank / len(tasks)
                for j, baseline in enumerate((RANDOM, ZERO)):
                    wins[method][i][j] += entry[i] < group[baseline][i]
    table = [
        "| \u65b9\u6cd5 | \u9009\u6cd5 | MASE \u5e73\u5747\u6392\u540d \u2193 | MASE \u80dc\u968f\u673a | MASE \u80dc zero-shot | WQL \u5e73\u5747\u6392\u540d \u2193 | WQL \u80dc\u968f\u673a | WQL \u80dc zero-shot |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in sorted(methods, key=lambda key: (*ranks[key], key)):
        name, selector = method
        cells = [name + (" \u2020" if method in controls else ""), "\u2014" if selector == "shared" else selector]
        for i in range(len(METRICS)):
            cells.append(f"{ranks[method][i]:.2f}")
            cells.extend("\u2014" if method == key else f"{wins[method][i][j]}/{len(tasks)}"
                         for j, key in enumerate((RANDOM, ZERO)))
        table.append("| " + " | ".join(cells) + " |")
    return table


def publish_expansion(tasks, phase):
    with (OUTPUT / ".records.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = build_rows(tasks, OUTPUT, SEEDS)
        count = sum(row["status"] == "complete" for row in rows)
        finished = count == len(rows)
        phase = "complete" if finished else phase
        label = {"complete": "\u5df2\u5b8c\u6210", "running": "\u8fd0\u884c\u4e2d", "failed": "\u4e2d\u65ad\uff0c\u5f85\u7eed\u8dd1",
                 "partial": "\u5f85\u5b8c\u6210"}[phase]
        write_json(EXPANSION / "progress.json", dict(phase=phase, complete=count, total=len(rows),
                                                     seeds=SEEDS))
        csv_path = EXPANSION / "per-task.csv"
        pending = csv_path.with_suffix(".partial")
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(csv_path)
        text = ["## \u516b\u4efb\u52a1\u4e09\u79cd\u5b50\u6269\u5c55", "", f"{label}\u3002\u5df2\u8bc4\u4f30 {count}/{len(rows)} \u7ec4\u3002", "",
                "\u6bcf\u4e2a\u4efb\u52a1\u5148\u5bf9\u79cd\u5b50 0\u30011\u30012 \u7684\u5206\u6570\u53d6\u5747\u503c\uff0c\u518d\u5728 19 \u4e2a\u8bbe\u7f6e\u95f4\u6392\u540d\u3002"
                "\u5404\u4efb\u52a1\u7b49\u6743\uff0c\u5e76\u5217\u53d6\u5e73\u5747\u540d\u6b21\u3002\u80dc\u573a\u6309\u4e09\u79cd\u5b50\u5747\u503c\u4e25\u683c\u4f4e\u4e8e\u5bf9\u7167\u8ba1\u6570\u3002"
                "zero-shot \u4f7f\u7528\u539f\u59cb\u8bc4\u4f30\u503c\u3002\u2020 \u8868\u793a\u4f7f\u7528\u771f\u5b9e\u6d4b\u8bd5\u76ee\u6807\u8f85\u52a9\u9009\u6570\u6216\u8bad\u7ec3\u3002", ""]
        if finished:
            ranking = combined_table(rows)
            pending = EXPANSION / "overall-ranking.partial"
            pending.write_text("\n".join(ranking) + "\n")
            pending.replace(EXPANSION / "overall-ranking.md")
            text += [*ranking, ""]
        text += ["| \u4efb\u52a1 | \u65b9\u6cd5 | \u9009\u6cd5 | \u79cd\u5b50 | \u72b6\u6001 | MASE | WQL | \u6307\u6807\u6587\u4ef6 |",
                 "| --- | --- | --- | ---: | --- | ---: | ---: | --- |"]
        states = {"complete": "\u5b8c\u6210", "unavailable": "\u65e0\u53ef\u8bc4\u5206\u4e13\u5bb6", "trained": "\u5df2\u8bad\u7ec3\uff0c\u5f85\u8bc4\u4f30", "pending": "\u5f85\u5b8c\u6210"}
        for row in rows:
            text.append("| " + " | ".join((row["task"], row["method"], row["selector"], str(row["seed"]),
                        states[row["status"]], display(row["mase"]), display(row["wql"]),
                        row["metric_path"] or "\u2014")) + " |")
        update_doc(batch_docs(EXPERIMENT, BATCH) / "results.md", "\n".join(text),
                   "EXTFUT-PILOT-THREE-SEEDS")
        publish_index(label, f"\u4e09\u79cd\u5b50\u5df2\u8bc4\u4f30 {count}/{len(rows)} \u7ec4\uff0c\u5305\u542b\u79cd\u5b50 0 \u5148\u5bfc\u3002",
                      "three-seed/per-task.csv")
        return finished
