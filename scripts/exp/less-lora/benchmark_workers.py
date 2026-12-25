"""Measure fixed LoRA throughput at candidate worker counts."""
import argparse
import multiprocessing as mp
import time

import torch

from core import OUT, fit, json, logger_for, run_workers, task_data, write_json
from memory_track import cuda_memory_record


def worker(destination, level, index, steps, ready, start, samples):
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    history, _, _, _ = task_data("06" if index % 2 == 0 else "07")
    logger = logger_for(f"worker-bench-{level}-{index}")
    ready[index] = 1
    if not start.wait(timeout=90):
        raise RuntimeError("Benchmark did not start")
    begun = time.monotonic()
    directory = destination / f"workers-{level}" / f"worker-{index}"
    with cuda_memory_record(directory / "telemetry", logger):
        fit(history, directory, 16, 0.0002, 0, logger, steps=steps)
    samples[index * 2] = time.monotonic() - begun
    samples[index * 2 + 1] = torch.cuda.max_memory_reserved()


def coordinate(destination, level, steps):
    context = mp.get_context("spawn")
    ready = context.Array("b", level)
    samples = context.Array("d", level * 2)
    start = context.Event()
    supervisor = context.Process(target=run_workers, args=(
        worker, [(destination, level, index, steps, ready, start, samples) for index in range(level)]))
    supervisor.start()
    try:
        wait_started = time.monotonic()
        while not all(ready):
            if not supervisor.is_alive() or time.monotonic() - wait_started > 90:
                raise RuntimeError("Benchmark workers failed to initialize")
            time.sleep(0.1)
        begun = time.monotonic()
        start.set()
        supervisor.join()
        elapsed = time.monotonic() - begun
        if supervisor.exitcode != 0:
            raise RuntimeError(f"Benchmark failed at {level} workers")
        return dict(workers=level, steps_per_worker=steps, concurrent_wall_seconds=elapsed,
                    aggregate_steps_per_second=level * steps / elapsed,
                    each_worker_full_seconds=list(samples)[::2],
                    each_worker_cuda_peak_reserved_bytes=list(samples)[1::2],
                    each_worker_cuda_mean_reserved_bytes=[
                        json.loads((destination / f"workers-{level}" / f"worker-{i}" /
                                    "telemetry/cuda-memory.json").read_text())["mean_reserved_bytes"]
                        for i in range(level)])
    finally:
        if supervisor.is_alive():
            supervisor.terminate()
            supervisor.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", type=int, required=True)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    if min(*args.levels, args.steps) <= 0 or len(set(args.levels)) != len(args.levels):
        parser.error("Worker counts and steps must be positive and worker counts must be distinct")
    path = OUT / "worker-benchmarks" / str(time.time_ns())
    path.mkdir(parents=True)
    results = []
    for level in args.levels:
        item = coordinate(path, level, args.steps)
        results.append(item)
        write_json(path / "summary.json", results)
        print(item, flush=True)


if __name__ == "__main__":
    main()

