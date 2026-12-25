"""Tune exclusive worker concurrency, then resume the formal dense queue."""
import signal
import time

import torch

from benchmark_workers import coordinate
from core import OUT, json, logger_for, stage, write_json
from dense_pipeline import formal


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    logger = logger_for("formal")
    schedule = OUT / "parallel-schedule.json"
    if not schedule.exists():
        prior_resource = OUT / "resources/final.json"
        if prior_resource.exists():
            prior_resource.rename(prior_resource.with_name(f"pre-parallel-exit-{time.time_ns()}.json"))
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, interrupted)
        try:
            root = OUT / "worker-benchmarks" / str(time.time_ns())
            root.mkdir(parents=True)
            rows = []
            with stage(logger, "exclusive-worker-tuning"):
                for workers in (8, 10, 12):
                    try:
                        row = coordinate(root, workers, 40)
                    except RuntimeError as error:
                        logger.warning("stage=exclusive-tuning workers=%d error=%s", workers, error)
                        continue
                    rows.append(row)
                    write_json(root / "summary.json", rows)
                    logger.info("stage=exclusive-tuning workers=%d aggregate_steps_per_second=%.3f",
                                workers, row["aggregate_steps_per_second"])
            if not rows:
                raise RuntimeError("All exclusive worker benchmarks failed")
            chosen = max(rows, key=lambda row: row["aggregate_steps_per_second"])
            write_json(schedule, dict(
                overlap_workers=6, exclusive_workers=chosen["workers"],
                overlap_benchmark="worker-benchmarks/1796702230700583652/summary.json",
                exclusive_benchmark=f"worker-benchmarks/{root.name}/summary.json",
                exclusive_steps_per_second=chosen["aggregate_steps_per_second"]))
        finally:
            signal.signal(signal.SIGTERM, previous)
    logger.info("stage=config parallel_schedule=%s", json.loads(schedule.read_text()))
    formal(logger)


if __name__ == "__main__":
    main()

