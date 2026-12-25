"""Summarize extfut pilot cells against matching Experiment 01 controls."""

import csv
import fcntl
import json
from itertools import product
from statistics import mean

from common import BATCH, EXPERIMENT, OUTPUT, RESULTS, SEED, baseline_metrics, cell_path, write_json
from extfut import SELECTORS, VARIANTS
from scripts.tools.experiment_docs import batch_docs, update_indexes


def compare(value, reference):
    if value is None or reference is None:
        return None, None
    win = "win" if value < reference else "loss" if value > reference else "tie"
    return (100 * (value / reference - 1) if reference else None), win


def build_rows(tasks, root, seeds=(SEED,)):
    baselines = {seed: baseline_metrics(seed) for seed in seeds}
    rows = []
    for item in tasks:
        task = item["id"]
        for variant, selector, seed in product(VARIANTS, SELECTORS, seeds):
            dest = cell_path(root, item, variant, selector, seed)
            selection = dest.parents[1] / "selection" / selector / "selection.json"
            record = json.loads(selection.read_text()) if selection.is_file() else {}
            if record.get("status") == "unavailable":
                status = "unavailable"
            elif (dest / ".complete").is_file():
                status = "complete"
            elif (dest / "training/.complete").is_file():
                status = "trained"
            else:
                status = "pending"
            scores = json.loads((dest / "metrics.json").read_text()) if status == "complete" else {}
            metrics_path = (dest / "metrics.json").relative_to(OUTPUT)
            project_metrics = f"outputs/{EXPERIMENT}/{BATCH}/{metrics_path.as_posix()}"
            row = dict(experiment=EXPERIMENT, batch=BATCH, task=task, method=variant,
                       selector=selector, seed=seed, status=status,
                       selection_seconds=record.get("seconds"), metric_path=project_metrics if scores else None)
            for name in ("mase", "wql"):
                value = scores.get(name)
                reference = baselines[seed][task, selector][name]
                relative, outcome = compare(value, reference)
                row.update({name: value, f"{name}_baseline": reference,
                            f"{name}_change_percent": relative, f"{name}_outcome": outcome})
            rows.append(row)
    return rows


def statistics(rows):
    summary = []
    for variant in VARIANTS:
        for selector in SELECTORS:
            group = [row for row in rows if (row["method"], row["selector"]) == (variant, selector)]
            result = dict(method=variant, selector=selector,
                          complete=sum(r["status"] == "complete" for r in group),
                          unavailable=sum(r["status"] == "unavailable" for r in group),
                          selection_seconds=sum(r["selection_seconds"] or 0 for r in group))
            for name in ("mase", "wql"):
                changes = [r[f"{name}_change_percent"] for r in group if r[f"{name}_change_percent"] is not None]
                result[name] = {key: sum(r[f"{name}_outcome"] == key for r in group)
                                for key in ("win", "tie", "loss")}
                result[name]["paired_mean_change_percent"] = mean(changes) if changes else None
            summary.append(result)
    return summary


def update_doc(path, content, section="EXTFUT-PILOT"):
    start, end = f"<!-- {section} START -->", f"<!-- {section} END -->"
    old = path.read_text()
    before, marker, remainder = old.partition(start)
    if marker:
        _, _, after = remainder.partition(end)
    else:
        before, after = old.rstrip() + "\n\n", "\n"
    pending = path.with_suffix(".extfut-partial")
    pending.write_text(before + start + "\n" + content + "\n" + end + after)
    pending.replace(path)


def display(number, spec=".8g"):
    return "\u2014" if number is None else format(number, spec)


def publish(tasks, phase):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".records.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = build_rows(tasks, OUTPUT)
        summary = statistics(rows)
        count = sum(row["status"] == "complete" for row in rows)
        unavailable = sum(row["status"] == "unavailable" for row in rows)
        phases = {"ready": "\u5f85\u542f\u52a8", "running": "\u8fd0\u884c\u4e2d", "failed": "\u4e2d\u65ad\uff0c\u5f85\u7eed\u8dd1",
                  "partial": "\u5df2\u7ed3\u675f\u6240\u8bf7\u6c42\u7684\u5b50\u96c6", "complete": "\u5148\u5bfc\u7ed3\u675f\uff0c\u5f85\u4eba\u5de5\u51b3\u7b56"}
        status = f"\u72b6\u6001\u4e3a{phases[phase]}\u3002\u5df2\u8bc4\u4f30 {count}/{len(rows)} \u9879\uff0c\u65e0\u6cd5\u8bc4\u5206 {unavailable} \u9879\u3002"
        write_json(RESULTS / "pilot.json", dict(phase=phase, complete=count, total=len(rows),
                                               unavailable=unavailable, groups=summary))
        pending = RESULTS / "per-task.partial"
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(RESULTS / "per-task.csv")

        overview = [
            status, "",
            "\u540c\u4efb\u52a1\u3001\u540c\u79cd\u5b50\u3001\u540c\u9009\u6cd5\u5bf9\u6bd4\u5b9e\u9a8c 01 \u7684 refT+hist-slct\u3002\u76f8\u5bf9\u53d8\u5316\u53d6\u5404\u4efb\u52a1\u767e\u5206\u6bd4\u7684\u7b49\u6743\u5e73\u5747\uff0c\u8d1f\u503c\u8868\u793a\u6539\u8fdb\u3002"
            "\u80dc\u5e73\u8d1f\u6309\u539f\u59cb\u6570\u503c\u6bd4\u8f83\u3002\u7b5b\u9009\u65f6\u95f4\u7d2f\u8ba1\u4e3a\u6709\u4ea7\u7269\u7684\u4efb\u52a1\u8017\u65f6\uff0c\u5386\u53f2\u6c42\u68af\u5ea6\u4e0e\u5171\u4eab\u9884\u68c0\u8017\u65f6\u5355\u5217\u5728\u4ea7\u7269\u4e2d\u3002",
            "",
            "| \u65b9\u6cd5 | \u9009\u6cd5 | \u5df2\u8bc4\u4f30 | MASE \u80dc/\u5e73/\u8d1f | MASE \u5e73\u5747\u53d8\u5316\uff08%\uff09 | WQL \u80dc/\u5e73/\u8d1f | WQL \u5e73\u5747\u53d8\u5316\uff08%\uff09 | \u7b5b\u9009\u79d2\u6570 |",
            "| --- | --- | ---: | --- | ---: | --- | ---: | ---: |",
        ]
        for group in summary:
            cells = [group["method"], group["selector"], str(group["complete"])]
            for name in ("mase", "wql"):
                score = group[name]
                cells.extend(("/".join(str(score[key]) for key in ("win", "tie", "loss")),
                              display(score["paired_mean_change_percent"], "+.3f")))
            cells.append(f'{group["selection_seconds"]:.1f}')
            overview.append("| " + " | ".join(cells) + " |")
        if phase == "complete":
            overview.extend(["", "### \u516b\u4efb\u52a1\u914d\u5bf9\u5206\u6790", ""])
            complete_groups = [g for g in summary if g["complete"] == len(tasks)]
            for name in ("mase", "wql"):
                ranked = sorted(
                    (g for g in complete_groups if g[name]["paired_mean_change_percent"] is not None),
                    key=lambda g: g[name]["paired_mean_change_percent"])
                if ranked:
                    value = ranked[0]
                    score = value[name]
                    overview.append(
                        f'- {name.upper()} \u7684\u6700\u4f4e\u5e73\u5747\u76f8\u5bf9\u53d8\u5316\u6765\u81ea '
                        f'`{value["method"]}/{value["selector"]}`\uff0c\u4e3a '
                        f'{score["paired_mean_change_percent"]:+.3f}%\uff0c'
                        f'{score["win"]} \u80dc\u3001{score["tie"]} \u5e73\u3001{score["loss"]} \u8d1f\u3002')
            overview.append(
                "- \u8fd9\u516b\u4e2a\u4efb\u52a1\u6309\u5b9e\u9a8c 01 \u5386\u53f2\u53c2\u8003\u4e0e\u771f\u5b9e\u6d4b\u8bd5\u53c2\u8003\u7684\u5dee\u8ddd\u9009\u5b9a\uff0c\u5404\u4efb\u52a1\u5148\u5bfc\u53ea\u8fd0\u884c\u79cd\u5b50 0\u3002")
        headers = ["", "| \u6279\u6b21 | \u4efb\u52a1 | \u65b9\u6cd5 | \u9009\u6cd5 | \u79cd\u5b50 | \u72b6\u6001 | MASE | \u5bf9\u7167 | \u53d8\u5316\uff08%\uff09 | WQL | \u5bf9\u7167 | \u53d8\u5316\uff08%\uff09 | \u9009\u6570\u79d2 | \u6307\u6807\u6587\u4ef6 |",
                   "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        states = {"complete": "\u5b8c\u6210", "unavailable": "\u65e0\u53ef\u8bc4\u5206\u4e13\u5bb6", "trained": "\u5df2\u8bad\u7ec3\uff0c\u5f85\u8bc4\u4f30", "pending": "\u5f85\u5b8c\u6210"}
        for row in rows:
            cells = [BATCH, row["task"], row["method"], row["selector"], str(SEED), states[row["status"]]]
            for name in ("mase", "wql"):
                cells.extend((display(row[name]), display(row[f"{name}_baseline"]),
                              display(row[f"{name}_change_percent"], "+.3f")))
            cells.extend((display(row["selection_seconds"], ".1f"), row["metric_path"] or "\u2014"))
            headers.append("| " + " | ".join(cells) + " |")
        contents = "\n".join([*overview, *headers])
        update_doc(batch_docs(EXPERIMENT, BATCH) / "results.md", contents)
        if not (OUTPUT / "three-seed/progress.json").is_file():
            publish_index("\u5df2\u5b8c\u6210" if phase == "complete" else phases[phase], status,
                          "results/per-task.csv")
        return count + unavailable == len(rows)


def publish_index(status, detail, artifact):
    update_indexes([(EXPERIMENT, BATCH, "\u8fd1\u671f\u52a0\u6743\u3001Holt\u3001\u5cad\u56de\u5f52\uff0c\u5404 RR / Linear",
                     "8 \u4efb\u52a1\uff0c\u5148\u5bfc\u53ca\u4e09\u79cd\u5b50\u6269\u5c55", status, detail,
                     f"outputs/{EXPERIMENT}/{BATCH}/{artifact}")])
