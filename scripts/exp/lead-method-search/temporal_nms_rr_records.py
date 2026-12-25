"""Publish temporal NMS selection and paired evaluation to the experiment indexes."""

import json
from pathlib import Path
import sys

from select_p0_temporal_nms_rr import BATCH, EXPERIMENT, OUTPUT, ROOT, SELECTIONS, timestamp

sys.path.insert(0, str(ROOT / "scripts/tools"))
from experiment_docs import batch_docs, update_indexes, write_text

LOCATION = Path("outputs") / EXPERIMENT / BATCH
QUESTION = "\u5b8c\u5168\u53bb\u9664\u540c\u8f68\u8ff9\u91cd\u53e0\u5207\u7247\u540e\uff0c1% RR \u7684\u9009\u96c6\u4e0e\u914d\u5bf9\u8bad\u7ec3\u7ed3\u679c\u6709\u4f55\u53d8\u5316\uff1f"
METHOD = "1% Temporal NMS-RR\uff0c\u6700\u5c0f\u8d77\u70b9\u95f4\u8ddd 1,088"
WORK = "32 \u4efb\u52a1 \u00d7 3 \u79cd\u5b50\uff0c\u914d\u5bf9\u539f RR \u548c random"
STATUSES = dict(queued="\u5df2\u5165\u961f", selecting="\u9009\u6570\u4e2d", running="\u8fd0\u884c\u4e2d", complete="\u5df2\u5b8c\u6210", failed="\u4e2d\u65ad")


def replace_row(path, prefix, row):
    text = path.read_text(encoding="utf-8")
    previous = next((line for line in text.splitlines() if line.startswith(prefix)), None)
    if previous:
        write_text(path, text.replace(previous, row, 1))


def update_tree(state, detail):
    for relative, offset in (
        ("historical-selection/README.md", "../../"),
        ("historical-selection/source-budget/results.md", "../../../"),
    ):
        prefix = f"| {EXPERIMENT} | {BATCH} |"
        folder = f"{offset}{EXPERIMENT}/{BATCH}"
        row = f"{prefix} {QUESTION} | {state}\u3002{detail} | [\u8bbe\u8ba1]({folder}/exp.md) \u00b7 [\u7ed3\u679c]({folder}/results.md) |"
        replace_row(ROOT / "docs/exp/research-tree" / relative, prefix, row)
    select_row = f"[{BATCH}](exp/{EXPERIMENT}/{BATCH}/results.md)"
    chronological = ROOT / "docs/0201-\u5b9e\u9a8c.md"
    text = chronological.read_text(encoding="utf-8")
    lines = text.splitlines()
    current = next((line for line in lines if select_row in line), None)
    if current:
        when = current.split(" | ", 1)[0]
        row = f"{when} | {EXPERIMENT} | {select_row} | {state} | {QUESTION} | {detail} |"
        write_text(chronological, text.replace(current, row, 1))


def publish(state, launch, seeds, summaries):
    path = batch_docs(EXPERIMENT, BATCH) / "results.md"
    status = STATUSES[state]
    lines = [
        f"# {EXPERIMENT}/{BATCH} \u5b9e\u9a8c\u7ed3\u679c", "",
        f"**\u72b6\u6001** {status}\u3002\u6700\u540e\u66f4\u65b0 {timestamp().replace('T', ' ')[:19]}\uff08\u5317\u4eac\u65f6\u95f4\uff09\u3002",
    ]
    if launch:
        starts = launch["started_at"].replace("T", " ")[:19]
        lines.append(f"\u914d\u5bf9\u91cd\u8bad\u4e8e {starts} \u542f\u52a8\uff0c\u4f7f\u7528 {launch['workers']} \u4e2a CUDA MPS \u5de5\u4f5c\u8fdb\u7a0b\u3002")
    detail = "\u6b63\u5728\u751f\u6210\u5b8c\u5168\u4e0d\u91cd\u53e0\u7684\u9009\u96c6\u3002"
    artifact = ""
    if (SELECTIONS / ".complete").is_file():
        selection = json.loads((SELECTIONS / "summary.json").read_text())
        budget = selection["budget"]
        delta = selection["assigned_cosine_p50"] - selection["rr_assigned_cosine_p50"]
        lines += [
            "", "## \u8bad\u7ec3\u524d\u9009\u96c6\u8bca\u65ad", "",
            f"32/32 \u4e2a\u4efb\u52a1\u5747\u9009\u6ee1 {budget:,} \u7a97\u3002\u540c\u8f68\u8ff9\u91cd\u53e0\u7a97\u53e3\u5360\u6bd4\u4e3a 0%\u3002",
            "\u8868\u4e2d\u4f59\u5f26\u4e3a\u4efb\u52a1\u7b49\u6743\u7684\u9010\u4efb\u52a1 P50\uff0crandom \u5148\u5728\u4efb\u52a1\u5185\u5e73\u5747\u4e09\u4e2a\u79cd\u5b50\u3002", "",
            "| \u6307\u6807 | 1% NMS-RR | 1% RR | 1% random |",
            "| --- | ---: | ---: | ---: |",
            f"| \u6bcf\u7a97\u6700\u9ad8\u5386\u53f2\u4f59\u5f26 | {selection['max_cosine_p50']:.3f} | {selection['rr_max_cosine_p50']:.3f} | {selection['random_max_cosine_p50']:.3f} |",
            f"| \u5b9e\u9645\u6295\u7968\u53c2\u8003\u7a97\u4f59\u5f26 | {selection['assigned_cosine_p50']:.3f} | {selection['rr_assigned_cosine_p50']:.3f} | \u2014 |",
            f"| \u72ec\u7acb\u6e90\u8f68\u8ff9\u6570\u5747\u503c | {selection['trajectories']:,.0f} | {selection['rr_trajectories']:,.0f} | {selection['random_trajectories']:,.0f} |",
            "",
            f"\u5b9e\u9645\u6295\u7968\u53c2\u8003\u7a97\u4f59\u5f26 P50 \u76f8\u5bf9\u539f RR \u53d8\u5316 {delta:+.3f}\u3002"
            f"\u72ec\u7acb\u8f68\u8ff9\u8986\u76d6\u4e0a\u5347\u7684\u4efb\u52a1\u4e3a {selection['trajectories_increased']}/32\uff0c"
            f"NMS-RR \u7684\u8f68\u8ff9\u6570\u5728 {selection['trajectories_min']:,}\u2013{selection['trajectories_max']:,} \u4e4b\u95f4\u3002"
            f"NMS-RR \u4e0e\u539f RR \u7684\u5165\u9009\u4ea4\u96c6\u4efb\u52a1\u5747\u503c\u4e3a {selection['original_rr_intersection']:,.0f} \u7a97\u3002",
            "",
            "[\u9010\u4efb\u52a1\u9009\u96c6\u6307\u6807](../../../../" + str(LOCATION / "selections/by_task.csv") + ") \u00b7 "
            "[\u9009\u96c6\u6c47\u603b](../../../../" + str(LOCATION / "selections/summary.json") + ")",
        ]
        detail = (f"\u9009\u6570 32/32\uff0c\u5b8c\u5168\u96f6\u91cd\u53e0\u3002\u6700\u9ad8\u4f59\u5f26 P50 {selection['max_cosine_p50']:.3f}\uff0c"
                  f"\u5b9e\u9645\u6295\u7968\u53c2\u8003\u7a97\u4f59\u5f26 P50 {selection['assigned_cosine_p50']:.3f}\uff0c"
                  f"\u6e90\u8f68\u8ff9\u5747\u503c {selection['trajectories']:,.0f}\u3002")
        artifact = str(LOCATION / "selections/summary.json")
    if not summaries:
        lines += ["", "\u914d\u5bf9\u8bad\u7ec3\u8bc4\u4f30\u5c1a\u65e0\u5df2\u6c47\u603b\u79cd\u5b50\u3002"]
    else:
        lines += [
            "", "## \u914d\u5bf9\u8bad\u7ec3\u4e0e\u8bc4\u4f30", "",
            f"\u5df2\u6c47\u603b {seeds}/3 \u4e2a\u79cd\u5b50\u3001{seeds * 32}/96 \u6b21\u65b0\u8bad\u7ec3\u8bc4\u4f30\u3002\u8d1f\u503c\u8868\u793a NMS-RR \u7684\u8bef\u5dee\u66f4\u4f4e\u3002",
            "\u6bcf\u9879\u4efb\u52a1\u5148\u5bf9\u8bad\u7ec3\u79cd\u5b50\u7b49\u6743\u5e73\u5747\u300295% \u533a\u95f4\u6765\u81ea 10,000 \u6b21\u914d\u5bf9\u4efb\u52a1\u81ea\u4e3e\u3002", "",
            "| \u53c2\u7167\u7ec4 | \u6307\u6807 | \u76f8\u5bf9\u5dee | 95% \u533a\u95f4 | NMS-RR \u80dc\u51fa\u4efb\u52a1 |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for row in summaries:
            label = "1% RR" if row["control"] == "rr-1-uniform" else "1% random"
            lines.append(f"| {label} | {row['metric'].upper()} | {row['relative_mean']:+.3%} | "
                         f"[{row['ci_low']:+.3%}, {row['ci_high']:+.3%}] | {row['task_wins']}/{row['tasks']} |")
        lines += [
            "", "[\u9010\u4efb\u52a1\u914d\u5bf9\u7ed3\u679c](../../../../" + str(LOCATION / "paired.csv") + ") \u00b7 "
            "[\u8bc4\u4f30\u6c47\u603b](../../../../" + str(LOCATION / "summary.csv") + ")",
        ]
        if seeds == 3:
            lines += ["", "### \u89e3\u8bfb", ""]
            for row in summaries:
                if row["metric"] != "mase":
                    continue
                label = "\u539f RR" if row["control"] == "rr-1-uniform" else "random"
                if row["ci_high"] < 0:
                    message = f"\u76f8\u5bf9 {label} \u7684 MASE \u533a\u95f4\u5168\u4f4e\u4e8e\u96f6\uff0c\u672c\u4efb\u52a1\u96c6\u4e0a\u89c2\u5bdf\u5230\u6539\u5584\u3002"
                elif row["ci_low"] > 0:
                    message = f"\u76f8\u5bf9 {label} \u7684 MASE \u533a\u95f4\u5168\u9ad8\u4e8e\u96f6\uff0c\u672c\u4efb\u52a1\u96c6\u4e0a\u89c2\u5bdf\u5230\u9000\u5316\u3002"
                else:
                    message = f"\u76f8\u5bf9 {label} \u7684 MASE \u533a\u95f4\u5305\u542b\u96f6\uff0c\u4ecd\u9700\u7ed3\u5408\u533a\u95f4\u5bbd\u5ea6\u5224\u65ad\u53ef\u80fd\u7684\u6548\u5e94\u5927\u5c0f\u3002"
                lines.append(f"- {message}")
            lines += ["", "NMS \u540c\u65f6\u6539\u53d8\u4e86\u7a97\u95f4\u91cd\u53e0\u3001\u8f68\u8ff9\u8986\u76d6\u4e0e\u4f59\u5f26\u3002\u7ed3\u679c\u8861\u91cf\u8be5\u9009\u96c6\u7ea6\u675f\u7684\u51c0\u6548\u679c\uff1b"
                      "\u672a\u8bbe\u7f6e\u8fd1\u96f6\u68af\u5ea6\u5206\u5c42\u3001\u591a\u68c0\u67e5\u70b9\u6216\u5355\u72ec\u7684\u5916\u90e8\u6b63\u5219\u673a\u5236\u5bf9\u7167\u3002"]
        detail += f" \u5df2\u914d\u5bf9\u8bc4\u4f30 {seeds * 32}/96\u3002"
        for row in summaries:
            if row["control"] == "random-1-uniform" and row["metric"] == "mase":
                detail += (f" \u5bf9 random \u7684 MASE {row['relative_mean']:+.3%}\uff0c"
                           f"95% \u533a\u95f4 [{row['ci_low']:+.3%}, {row['ci_high']:+.3%}]\u3002")
        artifact = str(LOCATION / "summary.csv")
    if state == "failed":
        lines += ["", f"\u4e2d\u65ad\u8bb0\u5f55\u89c1 {LOCATION}/failure-*.json\uff0c\u8fd0\u884c\u65e5\u5fd7\u89c1 logs/{EXPERIMENT}/{BATCH}/\u3002"]
    write_text(path, "\n".join(lines) + "\n")
    update_indexes([(EXPERIMENT, BATCH, METHOD, WORK, status, detail, artifact)])
    update_tree(status, detail)


if __name__ == "__main__":
    publish("queued", None, 0, [])
