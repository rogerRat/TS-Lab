"""Publish the pressure-test stage, diagnostics, and matched results."""

import json
from pathlib import Path
import sys

from fullgrad_pressure_assets import BATCH, EXPERIMENT, OUTPUT, ROOT, timestamp

sys.path.insert(0, str(ROOT / "scripts/tools"))
from experiment_docs import batch_docs, update_indexes, write_text

STATUS = dict(warmup="\u51c6\u5907\u68c0\u67e5\u70b9", gradients="\u8ba1\u7b97\u68af\u5ea6", training="\u914d\u5bf9\u91cd\u8bad",
              complete="\u5df2\u5b8c\u6210", failed="\u4e2d\u65ad")
ARTIFACT = Path("outputs") / EXPERIMENT / BATCH


def publish(state, items, seeds, summaries):
    status = STATUS[state]
    launch = json.loads((OUTPUT / "launch.json").read_text())
    lines = [f"# {EXPERIMENT}/{BATCH} \u5b9e\u9a8c\u7ed3\u679c", "",
             f"**\u72b6\u6001** {status}\uff0c\u5317\u4eac\u65f6\u95f4 {timestamp()[:19].replace('T', ' ')}\u3002"
             f"\u542f\u52a8\u4e8e {launch['started_at'][:19].replace('T', ' ')}\u3002", "",
             "9 \u9879\u9884\u6ce8\u518c\u5206\u5c42\u4efb\u52a1\uff0c\u590d\u7528 P0 \u7684 1% random \u8bc4\u4f30\u3002", "",
             "| \u4efb\u52a1 | \u5b89\u5168\u5386\u53f2\u7a97 |",
             "| --- | ---: |"]
    lines.extend(f"| {item['id']} | {item['history']:,} |" for item in items)
    detail = "\u914d\u5bf9\u8bad\u7ec3\u7ed3\u679c\u5f85\u4ea7\u51fa\u3002"
    artifact = ""
    summary_path = OUTPUT / "selections/summary.json"
    if summary_path.is_file():
        selection = json.loads(summary_path.read_text())
        lines += [
            "", "## \u8bad\u7ec3\u524d\u8bca\u65ad", "",
            f"9 \u9879\u4efb\u52a1\u5747\u9009\u6ee1 14,305 \u7a97\uff0c\u4e14\u540c\u8f68\u8ff9\u96f6\u91cd\u53e0\u3002\u5019\u9009 {selection['source_candidates']:,}\uff0c"
            f"\u56db\u68c0\u67e5\u70b9\u5747\u901a\u8fc7\u539f\u59cb\u8303\u6570\u95e8\u69db\u5e76\u6709\u975e\u96f6\u66f4\u65b0\u65b9\u5411\u7684\u6e90\u7a97 {selection['eligible']:,}\u3002"
            f"\u5165\u9009\u6c60\u5e73\u5747\u8986\u76d6 {selection['trajectories']:,.0f} \u6761\u8f68\u8ff9\u3002", "",
            "| \u68c0\u67e5\u70b9\u6b65\u6570 | \u6e90\u539f\u59cb\u8303\u6570 P05 | P10 | P20 |",
            "| --- | ---: | ---: | ---: |",
        ]
        lines.extend(f"| {r['step']} | {r['p05']:.4g} | {r['p10']:.4g} | {r['p20']:.4g} |"
                     for r in selection["source_raw_norms"])
        lines += ["", "| \u68c0\u67e5\u70b9\u5bf9 | \u540c\u4e00\u5386\u53f2\u7a97\u7684\u81ea\u4f59\u5f26 P50\uff08\u4efb\u52a1\u7b49\u6743\uff09 |", "| --- | ---: |"]
        lines.extend(f"| {r['left_step']} / {r['right_step']} | {r['cosine']:.4f} |"
                     for r in selection["pair_macro_p50"])
        lines += ["", "[\u5404\u4efb\u52a1\u5386\u53f2\u7a97\u81ea\u4f59\u5f26](../../../../" + str(ARTIFACT / "checkpoint_self_cosines.csv") + ") \u00b7 "
                   "[\u5404\u68c0\u67e5\u70b9\u539f\u59cb\u8303\u6570\u5206\u4f4d\u6570](../../../../" + str(ARTIFACT / "raw_norm_quantiles.csv") + ")"]
        detail = "\u9009\u6570 9/9\uff0c\u540c\u8f68\u8ff9\u96f6\u91cd\u53e0\u3002"
        artifact = str(ARTIFACT / "selections/summary.json")
    if summaries:
        lines += ["", "## \u76f8\u5bf9 1% random \u7684\u914d\u5bf9\u8bc4\u4f30", "",
                  f"\u5df2\u6c47\u603b {seeds}/3 \u79cd\u5b50\u3001{seeds * len(items)}/27 \u6b21\u91cd\u8bad\u3002\u8d1f\u503c\u4ee3\u8868\u6ee1\u914d\u68af\u5ea6\u8bef\u5dee\u66f4\u4f4e\u3002", "",
                  "| \u6307\u6807 | \u76f8\u5bf9\u5dee | 95% \u4efb\u52a1\u81ea\u4e3e\u533a\u95f4 | \u6ee1\u914d\u80dc\u51fa\u4efb\u52a1 |",
                  "| --- | ---: | ---: | ---: |"]
        for r in summaries:
            lines.append(f"| {r['metric'].upper()} | {r['relative_mean']:+.3%} | "
                         f"[{r['ci_low']:+.3%}, {r['ci_high']:+.3%}] | {r['wins']}/{r['tasks']} |")
        detail += f" \u914d\u5bf9\u8bc4\u4f30 {seeds * len(items)}/27\uff0cMASE {summaries[0]['relative_mean']:+.3%}\u3002"
        artifact = str(ARTIFACT / "summary.csv")
        if state == "complete":
            lines += ["", "\u533a\u95f4\u63cf\u8ff0\u8be5 9 \u4efb\u52a1\u5b50\u96c6\u7684\u4efb\u52a1\u95f4\u5dee\u5f02\u3002\u56db\u9879\u7a0b\u5e8f\u9009\u62e9\u5171\u540c\u6539\u53d8\u9009\u96c6\uff0c"
                      "\u7ed3\u8bba\u9650\u4e8e\u8be5\u8054\u5408\u914d\u7f6e\u548c 10% \u5019\u9009\u6c60\u3002"]
            if summaries[0]["ci_low"] <= 0 <= summaries[0]["ci_high"]:
                lines += ["\u672c\u914d\u7f6e\u7684\u4e3b\u6307\u6807 MASE \u672a\u663e\u793a\u53ef\u8fa8\u522b\u4f18\u52bf\uff0c\u6309\u9884\u5148\u786e\u8ba4\u7684\u51b3\u7b56\u7ed3\u675f\u672c\u8f6e\u5916\u90e8\u9009\u6cd5\u641c\u7d22\u3002"]
        lines += ["", "[\u9010\u4efb\u52a1\u914d\u5bf9](../../../../" + str(ARTIFACT / "paired.csv") + ")"]
    if state == "failed":
        lines += ["", "\u8fd0\u884c\u4e2d\u65ad\u3002\u4fdd\u7559\u9636\u6bb5\u7f13\u5b58\uff0c\u5931\u8d25\u539f\u56e0\u8bb0\u5f55\u5728\u8f93\u51fa\u76ee\u5f55\u7684 failure JSON \u548c\u9879\u76ee\u65e5\u5fd7\u3002"]
    write_text(batch_docs(EXPERIMENT, BATCH) / "results.md", "\n".join(lines) + "\n")
    update_indexes([(EXPERIMENT, BATCH, "\u56db\u68c0\u67e5\u70b9 + Adam \u51c0\u66f4\u65b0 + \u539f\u59cb\u8303\u6570\u8fc7\u6ee4 + NMS-RR",
                     "9 \u4efb\u52a1 \u00d7 3 \u79cd\u5b50\uff0c1% \u7b49\u9884\u7b97\u4e0e P0 random \u914d\u5bf9", status, detail, artifact)])
    chronological = ROOT / "docs/0201-\u5b9e\u9a8c.md"
    text = chronological.read_text(encoding="utf-8")
    link = f"[{BATCH}](exp/{EXPERIMENT}/{BATCH}/results.md)"
    row = (f"| {launch['started_at'][:19].replace('T', ' ')} | {EXPERIMENT} | {link} | {status} | "
           f"\u6ee1\u914d\u68af\u5ea6\u80fd\u5426\u5728\u4e5d\u9879\u4efb\u52a1\u4e0a\u4f18\u4e8e 1% random\uff1f | {detail} |")
    previous = next((line for line in text.splitlines() if link in line), None)
    if previous is None:
        previous = next(line for line in text.splitlines()
                        if "[p0-temporal-nms-rr](exp/" in line)
        row = previous + "\n" + row
    write_text(chronological, text.replace(previous, row, 1))
