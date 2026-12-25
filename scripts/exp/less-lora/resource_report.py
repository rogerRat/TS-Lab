"""Record wall time, allocated artifact bytes, and fixed GPU specifications."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from configs.paths import OUTPUT_ROOTS, output_path

NAME = "less-lora-v0" if os.environ.get("LESS_ADAM_SGD") == "1" else "less-lora"
OUTPUT_ROOTS[NAME] = ROOT / "outputs" / NAME
OUT = output_path(NAME, OUTPUT_ROOTS[NAME])
LOGS = ROOT / "logs" / NAME
DEST = OUT / "resources"
TZ = ZoneInfo("Asia/Shanghai")
LOG_TIME = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})-")
STAGE = re.compile(r"stage=(start|end) name=(\S+)(?: elapsed=[^\]]+)?\]$")
TASKS = re.compile(r"stage=selection tasks=(\d+)/(\d+)")
PARENTS = {"formal-scale-pilot", "stage1", "stage2", "sgd-reference-cache",
           "sgd-gradient-geometry", "dense-selection", "seed-order", "paired-reporting"}


def iso(value):
    return value.isoformat(timespec="seconds") if value else None


def interval(name, start, end, **details):
    return dict(stage=name, started_at=iso(start), ended_at=iso(end),
                wall_seconds=int((end - start).total_seconds()) if end else None, **details)


def read_intervals(path):
    rows, open_stages = [], {}
    selection_ends = {}
    audit = defaultdict(list)
    first = last = None
    phase = None
    for line in path.read_text(errors="replace").splitlines():
        stamp = LOG_TIME.match(line)
        if not stamp:
            continue
        current = datetime.fromisoformat(stamp[1]).replace(tzinfo=TZ)
        first = first or current
        last = current
        event = STAGE.search(line)
        if event:
            action, name = event.groups()
            if action == "start":
                open_stages[name] = (current, phase)
                if name in PARENTS:
                    phase = name
            elif name in open_stages:
                begin, parent = open_stages.pop(name)
                rows.append(interval(name, begin, current, enclosing_stage=parent))
                if name.startswith("geometry/"):
                    audit["/".join(name.split("/")[:2])].append((begin, current))
                if name in PARENTS:
                    if name in selection_ends:
                        end_selection = selection_ends[name]
                        rows.append(interval(name + "/data-selection", begin, end_selection))
                        rows.append(interval(name + "/training-evaluation-and-reporting",
                                             end_selection, current))
                    phase = None
        task_progress = TASKS.search(line)
        if phase and task_progress and task_progress[1] == task_progress[2]:
            selection_ends[phase] = current
        if "stage=summary output=" in line and first is not None:
            rows.append(interval("process", first, current))
    for name, (begin, parent) in open_stages.items():
        rows.append(interval(name, begin, None, enclosing_stage=parent, last_log_at=iso(last)))
        if name in PARENTS and name in selection_ends:
            rows.append(interval(name + "/data-selection", begin, selection_ends[name]))
    for name, spans in audit.items():
        rows.append(interval(name, spans[0][0], spans[-1][1], scope="observed_task_spans"))
    rows.sort(key=lambda row: (row["started_at"], row["stage"]))
    return dict(log=path.relative_to(ROOT).as_posix(), first_log_at=iso(first),
                last_log_at=iso(last), intervals=rows)


def output_group(relative):
    head, *rest = relative.parts
    if head in {"formal-pilot", "development"}:
        return head + "/" + output_group(Path(*rest)) if rest else head
    if head == "s01-grad-cache" and rest and rest[0].startswith("ckpt-"):
        return head + "/" + rest[0]
    if head in ("score-matrices", "fp32-selection-archive", "bf16-development"):
        return head
    if head == "selections" and len(rest) >= 2:
        return "stage2/data-selection" if rest[1].startswith(("s2-", "stage2-")) else "stage1/data-selection"
    if head.startswith("s1-") or head == "shared":
        return "stage1/training-evaluation"
    if head.startswith("s2-"):
        return "stage2/training-evaluation"
    if head.startswith(("s00-", "s01-", "formal-scale-pilot")):
        return head
    return "run-metadata-and-reports"


def allocated_files(base, group_for):
    totals = defaultdict(int)
    seen = set()
    for path in base.rglob("*"):
        if path.is_relative_to(DEST):
            continue
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        key = (info.st_dev, info.st_ino)
        if stat.S_ISREG(info.st_mode) and key not in seen:
            seen.add(key)
            totals[group_for(path.relative_to(base))] += 512 * info.st_blocks
    return dict(sorted(totals.items()))


def gpu_specifications():
    fields = ("index", "name", "uuid", "driver_version", "memory.total",
              "pci.bus_id", "compute_cap", "power.limit")
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"], text=True)
    rows = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        details = dict(zip(fields, row, strict=True))
        details["memory_total_mib"] = int(details.pop("memory.total"))
        details["power_limit_w"] = float(details.pop("power.limit"))
        rows.append(details)
    return rows


def write_json(name, contents):
    target = DEST / name
    temporary = target.with_suffix(".partial")
    temporary.write_text(json.dumps(contents, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(target)


def snapshot(label):
    DEST.mkdir(parents=True, exist_ok=True)
    gpu_file = DEST / "gpu.json"
    if not gpu_file.exists():
        write_json("gpu.json", dict(captured_at=iso(datetime.now(TZ)), gpu=gpu_specifications()))
    log_files = [path for pattern in ("s00-lora-calib_*.log", "pilot_*.log", "formal_*.log")
                 for path in sorted(LOGS.glob(pattern))]
    status = OUT / "status.json"
    run = json.loads(status.read_text()) if status.exists() else {}
    current = datetime.now(TZ)
    started = run.get("started_at")
    elapsed = ((current-datetime.fromisoformat(started)).total_seconds() if started and
               run.get("state") != "complete" else run.get("elapsed_seconds"))
    report = dict(
        recorded_at=iso(current), run_state=run.get("state", "unknown"), gpu_spec_file="gpu.json",
        run_started_at=started, stage=run.get("stage"), elapsed_wall_seconds=elapsed,
        wall_clock=[read_intervals(path) for path in log_files],
        allocated_bytes=dict(outputs_by_stage=allocated_files(OUT, output_group),
                             logs=sum(allocated_files(LOGS, lambda _: "logs").values())),
    )
    write_json(label + ".json", report)
    print(f"{report['recorded_at']}-[resource_report]-[summary]-[output={DEST / (label + '.json')}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-run", action="store_true", help="Wait for the launcher lock, without polling")
    parser.add_argument("--label", choices=("snapshot", "final"), default=None)
    args = parser.parse_args()
    if args.after_run:
        with (OUT / ".launch.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            snapshot(args.label or "final")
    else:
        snapshot(args.label or "snapshot")


if __name__ == "__main__":
    main()

