"""Publish P0 status and paired results to the experiment indexes."""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/tools"))

from experiment_docs import batch_docs, update_indexes, write_text


def now():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def publish_results(output, experiment, batch, state, seeds, workers):
    directory = batch_docs(experiment, batch)
    statuses = dict(preflight="\u771f\u5b9e\u9884\u6f14\u4e2d", queued="\u5df2\u63d0\u4ea4", running="\u8fd0\u884c\u4e2d",
                    complete="\u5df2\u5b8c\u6210", failed="\u4e2d\u65ad")
    status = statuses[state]
    data = Path("outputs") / experiment / batch
    proof = data / "preflight/profiles.csv"
    path = directory / "results.md"
    lines = [
        f"# {experiment}/{batch} \u5b9e\u9a8c\u7ed3\u679c", "",
        f"**\u72b6\u6001** {status}\uff08{now()}\uff0c\u5317\u4eac\u65f6\u95f4\uff09\u3002",
    ]
    if workers:
        lines.append(f"\u6b63\u5f0f\u961f\u5217\u91c7\u7528 {workers} \u4e2a CUDA MPS \u8fdb\u7a0b\u3002")
    summaries = []
    if seeds:
        with (output / "summary.csv").open() as stream:
            summaries = list(csv.DictReader(stream))
    if summaries:
        lines += [
            "", f"\u5df2\u6c47\u603b {seeds}/3 \u4e2a\u79cd\u5b50\u3001{160 * seeds}/480 \u4e2a\u65b0\u8bad\u7ec3\u5355\u5143\u3002\u76f8\u5bf9\u5dee\u503c\u4e3a\u5de6\u4fa7\u65b9\u6cd5\u9664\u4ee5\u53f3\u4fa7\u65b9\u6cd5\u518d\u51cf\u4e00\uff0c\u8d1f\u503c\u8868\u793a\u5de6\u4fa7\u8bef\u5dee\u66f4\u4f4e\u3002",
            "\u6bcf\u9879\u4efb\u52a1\u5148\u8de8\u79cd\u5b50\u5e73\u5747\u3002\u533a\u95f4\u6309\u4efb\u52a1\u91cd\u91c7\u6837\uff0c\u53cd\u6620\u8fd9\u6279\u4efb\u52a1\u95f4\u7684\u5dee\u5f02\u3002", "",
            "| \u914d\u5bf9\u6bd4\u8f83 | \u6307\u6807 | \u5e73\u5747\u53d8\u5316 | 95% \u4efb\u52a1\u81ea\u4e3e\u533a\u95f4 | \u5de6\u4fa7\u80dc\u51fa\u7684\u4efb\u52a1\u6570 |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        labels = {
            "rr-1-vs-random-1": "\u5747\u5300\u8054\u5408 1% RR \u5bf9 1% random",
            "rr-0p5-vs-rr-1": "\u5747\u5300\u8054\u5408 0.5% RR \u5bf9 1% RR",
            "rr-0p2-vs-rr-0p5": "\u5747\u5300\u8054\u5408 0.2% RR \u5bf9 0.5% RR",
            "rr-0p1-vs-rr-0p2": "\u5747\u5300\u8054\u5408 0.1% RR \u5bf9 0.2% RR",
            "weight-at-rr-10": "10% RR \u56fa\u5b9a\u5386\u53f2\u66dd\u5149\u5bf9\u5747\u5300\u8054\u5408",
            "weight-at-rr-1": "1% RR \u56fa\u5b9a\u5386\u53f2\u66dd\u5149\u5bf9\u5747\u5300\u8054\u5408",
            "size-at-fixed-weight": "\u56fa\u5b9a\u5386\u53f2\u66dd\u5149 1% RR \u5bf9 10% RR",
            "size-at-uniform-sampling": "\u5747\u5300\u8054\u5408 1% RR \u5bf9 10% RR",
        }
        for row in summaries:
            rate, low, high = (float(row[key]) for key in ("relative_mean", "ci_low", "ci_high"))
            lines.append(f"| {labels[row['comparison']]} | {row['metric'].upper()} | {rate:+.3%} | "
                         f"[{low:+.3%}, {high:+.3%}] | {row['task_wins']}/{row['tasks']} |")
        lines += ["", f"\u9010\u4efb\u52a1\u6307\u6807\u3001\u5386\u53f2\u62bd\u6837\u8ba1\u6570\u548c\u76f8\u5bf9\u53d8\u5316\u89c1 `{data}/by_task.csv`\u3001`{data}/paired.csv`\u3002"]
        primary = [row for row in summaries if row["comparison"] == "rr-1-vs-random-1"]
        values = "\u3001".join(f"{row['metric'].upper()} {float(row['relative_mean']):+.3%}" for row in primary)
        detail = f"{160 * seeds}/480 \u7ec4\uff1b1% RR \u5bf9 1% random {values}\u3002"
        artifact = str(data / "summary.csv")
    else:
        lines += ["", "\u6b63\u5f0f\u8bc4\u6d4b\u6307\u6807\u5f85\u4ea7\u51fa\u3002"]
        detail = "\u6b63\u5f0f\u6307\u6807\u5f85\u4ea7\u51fa\u3002"
        artifact = ""
    if (ROOT / proof).is_file():
        with (ROOT / proof).open() as stream:
            profiles = list(csv.DictReader(stream))
        profile_text = "\u3001".join(f"{row['workers']} \u8fdb\u7a0b {float(row['seconds']):.1f} \u79d2" for row in profiles)
        lines += ["", f"\u771f\u5b9e\u9884\u6f14\u6bcf\u6863\u5b8c\u6210 24 \u4e2a\u5355\u5143\uff0c\u6bcf\u4e2a\u5355\u5143\u8bad\u7ec3 32 \u6b65\u5e76\u8bc4\u4f30\u5b8c\u6574\u6d4b\u8bd5\u7a97\u3002{profile_text}\u3002"
                   f"\u8ba1\u65f6\u89c1 `{proof}`\u3002"]
        if not artifact:
            artifact = str(proof)
        if not summaries:
            detail = "\u771f\u5b9e\u9884\u6f14\u5b8c\u6210\uff0c\u6b63\u5f0f\u6307\u6807\u5f85\u4ea7\u51fa\u3002"
    if state == "failed":
        lines += ["", f"\u5f02\u5e38\u8bb0\u5f55\u89c1 `{data}/failure-*.json`\uff0c\u8fd0\u884c\u65e5\u5fd7\u89c1 `logs/{experiment}/{batch}/`\u3002"]
    write_text(path, "\n".join(lines) + "\n")
    update_indexes([(
        experiment, batch, "1% \u968f\u673a\u3001\u4e9a 1% RR\u300110% RR \u56fa\u5b9a\u5386\u53f2\u66dd\u5149",
        "32 \u4efb\u52a1 \u00d7 3 \u79cd\u5b50 \u00d7 5 \u65b0\u65b9\u6cd5", status, detail, artifact,
    )])
