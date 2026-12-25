"""Record the diagnostic batch state and published results."""

import argparse
from datetime import datetime
import json
from zoneinfo import ZoneInfo

from run_tst_absplit_grad_align import BATCH, EXPERIMENT, GROUP, OUTPUT, ROOT, configure_logger, stage
from scripts.tools.experiment_docs import batch_docs, replace_section, update_indexes

PATH = f"outputs/{GROUP}/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=("running", "finished", "failed"))
    args = parser.parse_args()
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    logger = configure_logger("record", GROUP, "record", "diagnostic", script_stage_format=True)
    with stage(logger, "record-outcome"):
        state = {"running": "\u8fd0\u884c\u4e2d", "finished": "\u5df2\u5b8c\u6210", "failed": "\u4e2d\u65ad"}[args.state]
        lines = [f"## {BATCH} \u6295\u5f71\u68af\u5ea6\u8bca\u65ad", ""]
        if args.state == "finished":
            if not (OUTPUT / ".complete").is_file():
                raise ValueError("Completion marker missing")
            summary = json.loads((OUTPUT / "summary.json").read_text())
            total = summary["groups"][0]
            detail = (f"{summary['tasks']} \u9879\u4efb\u52a1\uff0c\u4f59\u5f26\u5dee\u4e2d\u4f4d\u6570 {total['cos_delta_median']:+.4f}\uff0c"
                      f"{total['positive_cos_delta']}/{summary['tasks']} \u9879\u4e3a\u6b63")
            lines.extend([
                f"{state}\u3002{detail}\u3002\u8bad\u7ec3\u6b65\u6570 0\uff0c\u590d\u7528 {summary['reused_history_tasks']} \u9879\u5386\u53f2\u7f13\u5b58\u3002",
                "",
                "| \u4efb\u52a1\u7ec4 | \u4efb\u52a1 | A\u2013B \u4f59\u5f26\u4e2d\u4f4d\u6570 | Hist\u2013B \u4f59\u5f26\u4e2d\u4f4d\u6570 | \u4f59\u5f26\u5dee\u4e2d\u4f4d\u6570 | \u5dee\u503c\u4e3a\u6b63 | Linear \u4ea4\u96c6/K \u4e2d\u4f4d\u5dee | RR \u4ea4\u96c6/K \u4e2d\u4f4d\u5dee | \u80dc\u5386\u53f2 MASE / WQL |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            labels = {"all": "\u5168\u90e8", "focus_families": "\u91cd\u70b9\u4e09\u65cf", "other": "\u5176\u4f59"}
            for row in summary["groups"]:
                label = labels.get(row["group"], row["group"])
                lines.append(
                    f"| {label} | {row['tasks']} | {row['cos_a_b_median']:.4f} | "
                    f"{row['cos_hist_b_median']:.4f} | {row['cos_delta_median']:+.4f} | "
                    f"{row['positive_cos_delta']} | {row['linear_delta_median']:+.2%} | "
                    f"{row['rr_delta_median']:+.2%} | {row['mase_wins']} / {row['wql_wins']} |"
                )
            lines.extend([
                "",
                f"\u540c\u4e00\u5019\u9009\u6c60\u7684 K \u4e3a {summary['k']:,}\u3002\u72ec\u7acb\u5747\u5300\u9009\u96c6\u7684\u671f\u671b\u4ea4\u96c6/K \u4e3a "
                f"{summary['random_shared_fraction']:.2%}\u3002\u9010\u4efb\u52a1\u548c\u7ec4\u5185\u56db\u5206\u4f4d\u6570\u5206\u522b\u89c1 "
                f"`{PATH}by_task.csv` \u4e0e `{PATH}by_family.csv`\u3002",
            ])
        else:
            count = len(list((OUTPUT / "runs").glob("*/centroids.json")))
            detail = f"{count}/32 \u9879\u8d28\u5fc3\u5df2\u5199\u5165\uff0c\u5b8c\u6574\u6c47\u603b\u5f85\u53d1\u5e03"
            lines.append(f"{state}\u3002{detail}\u3002\u65e5\u5fd7\u89c1 `logs/{GROUP}/`\u3002")
        docs = ROOT / "docs"
        replace_section(batch_docs(EXPERIMENT, BATCH) / "results.md",
                        "TST-ABSPLIT-GRAD-ALIGN", "\n".join(lines))
        update_indexes([(EXPERIMENT, BATCH, "\u68af\u5ea6\u4f59\u5f26\u3001Linear Top-K\u3001RR",
                         "32 \u4efb\u52a1\uff0c\u96f6\u8bad\u7ec3\u6295\u5f71\u68af\u5ea6\u4e0e\u9009\u96c6\u8bca\u65ad", state, detail,
                         PATH + "by_task.csv" if args.state == "finished" else PATH)])
        path = docs / "logs" / f"{now:%Y%m%d-%H%M%S}-{BATCH}-{args.state}.md"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(f"# {BATCH} {state}\n\n\u5317\u4eac\u65f6\u95f4 {now:%Y-%m-%d %H:%M:%S}\u3002{detail}\u3002\n\n"
                         f"\u5165\u53e3 `scripts/exp/lead-method-search/run_tst_absplit_grad_align.sh`\u3002"
                         f"\u4ea7\u7269 `{PATH}`\uff0c\u65e5\u5fd7 `logs/{GROUP}/`\u3002\n")


if __name__ == "__main__":
    main()
