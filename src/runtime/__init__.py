"""Project runtime utilities shared outside the GBDS domain kernel.

This package contains cgroup resource admission, child-process lifecycle,
persistent worker pools, and DAG/task queue management.
"""

from .followup_queue import run_followup_queue, run_locked_followup_queue
from .worker_pool import (
    ReadyJobDispatcher,
    WorkerPool,
    benchmark_worker_concurrency,
    run_workers,
    tune_worker_concurrency,
)

__all__ = [
    "ReadyJobDispatcher",
    "WorkerPool",
    "benchmark_worker_concurrency",
    "run_followup_queue",
    "run_locked_followup_queue",
    "run_workers",
    "tune_worker_concurrency",
]
