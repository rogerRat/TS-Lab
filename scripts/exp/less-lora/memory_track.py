"""Process-local CUDA allocator high watermarks and sampled occupancy."""
from contextlib import contextmanager
import os
from threading import Event, Thread
import time

import torch

from core import write_json


@contextmanager
def cuda_memory_record(destination, logger, *, interval_seconds=2.0):
    destination.mkdir(parents=True, exist_ok=True)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    stop = Event()
    samples = []

    def sample():
        samples.append(dict(elapsed_seconds=time.monotonic() - start,
                            allocated_bytes=torch.cuda.memory_allocated(),
                            reserved_bytes=torch.cuda.memory_reserved()))

    def gather():
        last_report = start
        while not stop.wait(interval_seconds):
            sample()
            now = time.monotonic()
            if now - last_report >= 30:
                summary = summarize()
                summary.pop("samples")
                write_json(destination / "cuda-memory-live.json", summary)
                last_report = now

    def summarize():
        duration = samples[-1]["elapsed_seconds"] - samples[0]["elapsed_seconds"]

        def mean(key):
            weighted = sum(left[key] * (right["elapsed_seconds"] - left["elapsed_seconds"])
                           for left, right in zip(samples, samples[1:]))
            return weighted / duration if duration else samples[-1][key]

        stats = dict(pid=os.getpid(), scope="pytorch_cuda_allocator", interval_seconds=interval_seconds,
                     wall_seconds=duration, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                     mean_allocated_bytes=mean("allocated_bytes"), mean_reserved_bytes=mean("reserved_bytes"),
                     samples=samples)
        return stats

    sample()
    thread = Thread(target=gather, name="cuda-memory-sampler", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        sample()
        stats = summarize()
        write_json(destination / "cuda-memory.json", stats)
        logger.info("stage=cuda-memory pid=%d peak_reserved_mib=%.1f mean_reserved_mib=%.1f",
                    stats["pid"], stats["peak_reserved_bytes"] / 2**20,
                    stats["mean_reserved_bytes"] / 2**20)

