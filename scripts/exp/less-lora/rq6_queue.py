"""Run the measured B=128 and RQ6 jobs in GPU lock order."""
import argparse
from datetime import datetime
import signal
import subprocess
import time

from core import ADAM, OUT, ROOT, format_duration, logger_for, write_json

B128_PARENT = ADAM / "followups/hist-block-cos"
INDEX = ROOT / "docs/EXP.md"
RESULT_INDEX = ROOT / "docs/RESULTS.md"


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def publish_index(batch, timestamp, order, state, summary):
    for path in (INDEX, RESULT_INDEX):
        lines = path.read_text().splitlines()
        matches = [i for i, row in enumerate(lines) if row.startswith(f"| [`{batch}`]")]
        if len(matches) != 1:
            raise ValueError(f"Expected one index entry for {batch} in {path}")
        pos, = matches
        fields = lines[pos].split("|")
        fields[3:6] = [f" {timestamp} / {order} ", f" {state} ", f" {summary} "]
        lines[pos] = "|".join(fields)
        partial = path.with_suffix(".rq6.partial")
        partial.write_text("\n".join(lines) + "\n")
        partial.replace(path)
    design = ROOT / "docs/exp" / batch / "exp.md"
    boundary = "<!-- rq6-run -->"
    body = design.read_text().split(boundary, 1)[0].rstrip()
    partial = design.with_suffix(".partial")
    partial.write_text(f"{body}\n\n{boundary}\n\u5b9e\u9645\u542f\u52a8 {timestamp}\u3002\u72b6\u6001 {state}\u3002{summary}\u3002\n")
    partial.replace(design)


def publish_b128():
    import json
    root = B128_PARENT / "b128"
    timing = json.loads((root/"run-timing.json").read_text())
    paired = json.loads((B128_PARENT/"paired-b128.json").read_text())
    lines = ["# less-lora-v0/hist-block-cos-b128", "",
             f"\u5df2\u5b8c\u6210 192 \u4e2a\u8bad\u7ec3\u8bc4\u6d4b\u5355\u5143\u3002\u5168\u6d41\u7a0b\u5899\u949f {format_duration(timing['elapsed_seconds'])}\u3002",
             "", "| \u8bad\u7ec3\u65b9\u5f0f | \u5bf9\u7167 | \u6307\u6807 | \u53d8\u5316\uff0895% \u533a\u95f4\uff09 | \u80dc/\u5e73/\u8d1f |",
             "| --- | --- | --- | ---: | --- |"]
    for comparison in paired:
        for row in comparison["summary"]:
            lines.append(f"| {comparison['treatment'][0]} | {comparison['comparator'][0]} | "
                         f"{row['metric'].upper()} | {100*row['mean']:+.2f}% "
                         f"[{100*row['ci_low']:+.2f}%, {100*row['ci_high']:+.2f}%] | "
                         f"{row['wins']}/{row['ties']}/{row['losses']} |")
    lines += ["", "\u914d\u5bf9\u539f\u59cb JSON \u4f4d\u4e8e outputs/less-lora-v0/followups/hist-block-cos/paired-b128.json\u3002",
              "\u9636\u6bb5\u8ba1\u65f6\u548c\u8fdb\u7a0b\u663e\u5b58\u4f4d\u4e8e\u540c\u76ee\u5f55\u7684 b128/resources \u4e0e b128/process-resources\u3002", ""]
    doc = ROOT/"docs/exp/less-lora-v0/hist-block-cos-b128/results.md"
    partial = doc.with_suffix(".partial")
    partial.write_text("\n".join(lines))
    partial.replace(doc)


def main(args):
    logger = logger_for("formal-queue")
    state_file = OUT / "queue-status.json"
    launch = str(ROOT / "scripts/exp/less-lora/launch_rq6.sh")
    commands = [
        ("less-lora-v0/hist-block-cos-b128", B128_PARENT/"b128/.complete", 4,
         ["b128", "--workers", str(args.adam_workers)], "192 \u4e2a\u5355\u5143\uff0c`paired-b128.json`"),
        ("less-lora-v0-sgd-sgd/rq6", OUT/".complete", 5,
         ["formal", "--lr", str(args.lr), "--workers", str(args.workers),
          "--gradient-workers", str(args.gradient_workers), "--gradient-batch", str(args.gradient_batch)],
         "1,056 \u4e2a\u5355\u5143\uff0c`outputs/less-lora-v0-sgd-sgd/paired.json`"),
    ]
    states = {batch: dict(state="queued", sequence=order) for batch, _, order, _, _ in commands}
    write_json(state_file, states)
    queue_started = time.monotonic()
    child = None

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    for batch, marker, order, argv, summary in commands:
        record = states[batch]
        record.update(state="running", started_at=stamp(), command=argv)
        write_json(state_file, states)
        publish_index(batch, record["started_at"], order, "\u8fd0\u884c\u4e2d", "\u5f85\u6b63\u5f0f\u7ed3\u679c")
        begun = time.monotonic()
        try:
            logger.info("stage=dispatch batch=%s arguments=%s", batch, argv)
            child = subprocess.Popen(["bash", launch, *argv], cwd=ROOT)
            code = child.wait()
            if code or not marker.is_file():
                raise RuntimeError(f"{batch} exit={code}, completion marker={marker.exists()}")
            if order == 4:
                publish_b128()
            record.update(state="complete", finished_at=stamp(), elapsed_seconds=time.monotonic()-begun)
            publish_index(batch, record["started_at"], order, "\u5df2\u5b8c\u6210", summary)
        except BaseException as error:
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait()
            record.update(state="failed", finished_at=stamp(), elapsed_seconds=time.monotonic()-begun,
                          error=repr(error))
            publish_index(batch, record["started_at"], order, "\u4e2d\u65ad\u6216\u5931\u8d25", "\u8be6\u89c1 queue-status.json")
            logger.exception("stage=failed batch=%s", batch)
            if isinstance(error, KeyboardInterrupt):
                raise
        finally:
            write_json(state_file, states)
            child = None
    status = all(record["state"] == "complete" for record in states.values())
    write_json(OUT / "queue-timing.json", dict(elapsed_seconds=time.monotonic()-queue_started, complete=status))
    if not status:
        raise SystemExit(1)
    (OUT / "queue.complete").touch()
    logger.info("stage=summary elapsed=%s", format_duration(time.monotonic()-queue_started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--adam-workers", type=int, required=True)
    parser.add_argument("--gradient-workers", type=int, required=True)
    parser.add_argument("--gradient-batch", type=int, required=True)
    main(parser.parse_args())
