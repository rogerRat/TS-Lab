"""Record the terminal state of the A/B ablation in the experiment indexes."""

from datetime import datetime
import json

from run_tst_absplit_slct import OUTPUT, ROOT, logger_for, stage
from scripts.tools.experiment_docs import batch_docs, replace_section, update_indexes

EXPERIMENT = "lead-method-search"
BATCH = "tst-absplit-slct"
PATH = f"outputs/{EXPERIMENT}/{BATCH}/"


def main():
    logger = logger_for("record", 30)
    now = datetime.now().astimezone()
    with stage(logger, "record-outcome"):
        if (OUTPUT / ".complete").is_file():
            data = json.loads((OUTPUT / "summary.json").read_text())
            gaps = json.loads((OUTPUT / "diagnostic_gaps.json").read_text())
            status = "\u5df2\u5b8c\u6210"
            detail = f"{data['tasks']} \u9879\u4efb\u52a1\u3001{data['runs']} \u7ec4\u914d\u5bf9\u8bc4\u6d4b"
            ranks = {(row["metric"], row["method"]): row["mean_rank"] for row in data["ranks"]}
            lines = ["## tst-absplit-slct \u8bca\u65ad\u6d88\u878d", "", f"\u5df2\u5b8c\u6210 {detail}\u3002", "",
                     "| \u65b9\u6cd5 | MASE \u5e73\u5747\u6392\u540d | WQL \u5e73\u5747\u6392\u540d |", "| --- | ---: | ---: |"]
            methods = ("tst-absplit-slct (rr)", "tst-slct (rr)", "hist-slct (rr)", "random", "zero-shot")
            for method in methods:
                lines.append(f"| {method} | {ranks['mase', method]:.4f} | {ranks['wql', method]:.4f} |")
            lines.extend(["", "| \u5bf9\u7167 | MASE \u80dc/\u5e73/\u8d1f | WQL \u80dc/\u5e73/\u8d1f |", "| --- | ---: | ---: |"])
            pairs = {(row["metric"], row["opponent"]): row for row in data["pairwise"] if row["method"] == methods[0]}
            for other in methods[1:]:
                cells = ["{wins}/{ties}/{losses}".format(**pairs[metric, other]) for metric in ("mase", "wql")]
                lines.append(f"| {other} | " + " | ".join(cells) + " |")
            lines.extend(["", "| \u6307\u6807 | \u76f8\u5bf9\u5386\u53f2\u57fa\u7ebf\u7684\u539f\u603b\u6536\u76ca | \u4ea4\u53c9\u8bc4\u6d4b\u4fdd\u7559\u6536\u76ca\u5360\u6bd4 | \u539f\u65b9\u6cd5\u989d\u5916\u6536\u76ca\u5360\u6bd4 |",
                          "| --- | ---: | ---: | ---: |"])
            for metric, values in gaps.items():
                shares = [f"{values[key]:.2%}" if values[key] is not None else "\u672a\u5b9a\u4e49"
                          for key in ("retained_share", "lost_share")]
                lines.append(f"| {metric.upper()} | {values['full_gain_relative_to_hist']:.2%} | "
                             + " | ".join(shares) + " |")
            lines.extend(["", f"\u9010\u4efb\u52a1\u7ed3\u679c\u89c1 `{PATH}comparison.md`\uff0c\u62c6\u89e3\u539f\u59cb\u503c\u89c1 `{PATH}diagnostic_gaps.json`\u3002",
                          "\u4ea4\u53c9\u8bc4\u6d4b\u7684\u4fdd\u7559\u6536\u76ca\u5ea6\u91cf\u672a\u76f4\u63a5\u4f7f\u7528\u88ab\u8bc4\u5206\u76ee\u6807\u6807\u7b7e\u65f6\u4ecd\u53ef\u83b7\u5f97\u7684\u6536\u76ca\u3002\u539f\u65b9\u6cd5\u989d\u5916\u6536\u76ca\u4e5f\u5305\u542b\u53c2\u8003\u7a97\u53e3\u6570\u91cf\u5dee\u5f02\uff0c\u8f93\u5165\u4e0a\u4e0b\u6587\u53ef\u4ee5\u91cd\u53e0\u3002"])
        else:
            status = "\u4e2d\u65ad"
            done = len(list(OUTPUT.glob("runs/*/seed-*/.complete")))
            detail = f"{done} \u7ec4\u914d\u5bf9\u8bc4\u6d4b\u5df2\u5b8c\u6210"
            lines = ["## tst-absplit-slct \u8bca\u65ad\u6d88\u878d", "",
                     f"{status}\uff0c{detail}\u3002\u8fc7\u7a0b\u65e5\u5fd7\u89c1 `logs/lead-method-search/tst-absplit-slct/`\u3002"]
        replace_section(batch_docs(EXPERIMENT, BATCH) / "results.md",
                        "TST-ABSPLIT-SLCT", "\n".join(lines))
        update_indexes([(EXPERIMENT, BATCH, "\u5e26\u7b26\u53f7 RR",
                         "32 \u4efb\u52a1 \xd7 3 \u79cd\u5b50 \xd7 2 \u6298\uff0c\u5bf9\u4fa7\u8bc4\u4f30", status, detail,
                         PATH + "by_seed.csv" if (OUTPUT / ".complete").is_file() else PATH)])
        stamp = now.strftime("%Y%m%d-%H%M%S")
        with (ROOT / "docs/logs" / f"{stamp}-tst-absplit-slct-outcome.md").open("x", encoding="utf-8") as stream:
            stream.write(f"# tst-absplit-slct \u6267\u884c\u7ed3\u679c\n\n\u5317\u4eac\u65f6\u95f4 {now:%Y-%m-%d %H:%M:%S}\u3002"
                         f"{status}\uff0c{detail}\u3002\u4ea7\u7269\u4f4d\u4e8e `{PATH}`\u3002\n")


if __name__ == "__main__":
    main()
