"""Compare the seed-zero upper-half filter with completed RQ2.1 controls."""
import argparse
import time

import numpy as np

from alignment_report import DOMAINS, METRICS, csv_write, metrics
from bot_half_filter import BATCH
from configs.logger import configure_logger, format_duration
from preflight import PROJECT, ROOT, configuration, destination
from queue_plan import LETS, OBSERVATIONS, POINT_CURVES
from scripts.tools.exp_runtime.run import complete, stage, write_json
from train_random import RQ1 as RANDOM
from zero_shot import BATCH as ZERO_SHOT


REPORT = f"{BATCH}/comparison"
MATCHED = "gbds1225-rq2-1/chronos-standard-matched-controls-v1"


def comparisons(code, matched):
    new = destination(BATCH)
    curves = destination(POINT_CURVES)
    zero = metrics(destination(ZERO_SHOT))[code]
    for step in OBSERVATIONS:
        yield "ckpt-500", step, dict(
            bot_half_filter=metrics(new / f"bot-half-filter-inplace-{code}", step)[code],
            random=metrics(curves / "random-inplace-seed-0", step)[code],
            bot_filtering=metrics(curves / f"bottom-filter-inplace-{code}", step)[code],
            d10=metrics(curves / f"d10-inplace-{code}", step)[code],
            top_point500=metrics(curves / f"top-inplace-{code}-seed-0", step)[code],
            zero_shot=zero,
        )
    standard = dict(
        bot_half_filter=metrics(new / f"bot-half-filter-from-zero-{code}")[code],
        random=metrics(destination(RANDOM) / "seed-0")[code],
        bot_filtering=metrics(curves / f"bottom-filter-from-zero-{code}")[code],
        top_lets=metrics(destination(LETS) / f"max-cos-selected-{code}-seed-0")[code],
        zero_shot=zero,
    )
    if matched:
        for name in ("d10", "top_point500"):
            standard[name] = metrics(destination(MATCHED) / f"{name}-from-zero-{code}")[code]
    yield "ckpt-0", 1000, standard


def record_results(totals, matched):
    batch = MATCHED if matched else BATCH
    path = ROOT / "docs/exp" / batch / "results.md"
    if not path.is_file():
        return
    title = "## 1,000 \u6b65\u914d\u5bf9\u7ed3\u679c"
    existing = path.read_text().split(title, 1)[0].rstrip()
    columns = "| Start | Control | Test metric | Mean delta (%) | Wins |"
    border = "| --- | --- | --- | ---: | ---: |"
    rows = [columns, border]
    for row in totals:
        if row["domain"] != "tst" or row["step"] != 1000:
            continue
        mean = row["mean_delta_percent"]
        display = f"{mean:+.3f}" if mean is not None else ""
        rows.append(f"| {row['start']} | {row['control']} | {row['metric']} | {display} | "
                    f"{row['wins']}/{row['paired_tasks']} |")
    content = "\n".join([existing, "", title, "", "Completed, seed 0.", "", *rows, "",
                          f"Artifacts: `outputs/{PROJECT}/{batch}/comparison`.", ""])
    pending = path.with_suffix(".partial")
    pending.write_text(content)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    began = time.monotonic()
    dest = destination(f"{MATCHED}/comparison" if args.matched else REPORT)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-bot-half-report", PROJECT, "bot-half-report", "setup",
                              script_stage_format=True)
    rows = []
    groups = {}
    cfg = configuration()
    logger.info("stage=config seed=0 tasks=%d observation_steps=%s", len(cfg["task_definitions"]), OBSERVATIONS)
    with stage(logger, "compare"):
        for number, case in enumerate(cfg["task_definitions"], 1):
            code = f"{number:02d}"
            for start, step, arms in comparisons(code, args.matched):
                for domain in DOMAINS:
                    for metric in METRICS:
                        value = arms["bot_half_filter"][domain][metric]
                        for arm, result in arms.items():
                            if arm == "bot_half_filter":
                                continue
                            baseline = result[domain][metric]
                            relative = 100 * (value / baseline - 1) if baseline != 0 else None
                            group = start, step, domain, metric, arm
                            groups.setdefault(group, []).append((relative, value < baseline))
                            rows.append(dict(task=code, task_name=case["id"], start=start, step=step,
                                             domain=domain, metric=metric, control=arm,
                                             bot_half_filter=value, control_value=baseline,
                                             delta_percent=relative))
    with stage(logger, "publish"):
        totals = []
        for (start, step, domain, metric, arm), pairs in groups.items():
            values = [delta for delta, _ in pairs if delta is not None]
            totals.append(dict(start=start, step=step, domain=domain, metric=metric, control=arm,
                               paired_tasks=len(pairs), relative_tasks=len(values),
                               mean_delta_percent=float(np.mean(values)) if values else None,
                               wins=sum(won for _, won in pairs)))
        csv_write(dest / "per_task.csv", rows)
        csv_write(dest / "summary.csv", totals)
        write_json(dest / "coverage.json", dict(
            seed=0, reference="All deltas pair against seed zero; negative favors bot-half-filter.",
            standard_top_score="LETS average of ckpt-100 and ckpt-500.",
            missing_standard_controls=[] if args.matched else ["D10", "point500 top at 1000 steps"]))
        record_results(totals, args.matched)
        complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - began), dest)


if __name__ == "__main__":
    main()
