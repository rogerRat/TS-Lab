"""Benchmark or calibrate concurrent worker throughput on a target command or model."""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = str(_Path(__file__).resolve().parents[2])
for _source_path in (_PROJECT_ROOT, str(_Path(_PROJECT_ROOT) / "src")):
    if _source_path not in sys.path:
        sys.path.insert(0, _source_path)

import argparse
from pathlib import Path
import time

from configs.logger import configure_logger, format_duration
from configs.paths import output_path
from scripts.tools.runtime import write_json
from scripts.tools.worker_pool import tune_worker_concurrency


def _subprocess_worker(destination, level, index, steps, ready, start_event, samples, command_template):
    import subprocess

    ready[index] = 1
    start_event.wait()
    started = time.monotonic()
    command = [
        part.replace("{worker_index}", str(index))
        .replace("{workers}", str(level))
        .replace("{steps}", str(steps))
        for part in command_template
    ]
    subprocess.run(command, check=True)
    samples[index * 2] = time.monotonic() - started
    samples[index * 2 + 1] = 0.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", type=int, required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-id", default="worker-benchmark")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        parser.error("Provide a worker command after --")
    if min(*args.levels, args.steps) <= 0 or len(set(args.levels)) != len(args.levels):
        parser.error("--levels and --steps must be positive and levels must be distinct")

    destination = output_path("train", args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("tsl.tools.benchmark_workers", "tools/benchmark_workers",
                              args.run_id, "BENCHMARK")
    started = time.monotonic()
    best, rows = tune_worker_concurrency(
        _subprocess_worker,
        destination,
        args.levels,
        args.steps,
        worker_args=(command,),
        logger=logger,
    )
    summary = {"best": best, "results": rows}
    write_json(destination / "summary.json", summary)
    logger.info(
        "stage=complete best_workers=%d aggregate_steps_per_second=%.3f elapsed=%s output=%s",
        best["workers"],
        best["aggregate_steps_per_second"],
        format_duration(time.monotonic() - started),
        destination,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
