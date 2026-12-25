"""Persistent GPU worker pools, priority job dispatch, and concurrency tuning."""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = str(_Path(__file__).resolve().parents[2])
for _source_path in (_PROJECT_ROOT, str(_Path(_PROJECT_ROOT) / "src")):
    if _source_path not in sys.path:
        sys.path.insert(0, _source_path)

from collections import deque
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
from queue import Full
import signal
from threading import Condition, Thread, current_thread, main_thread
import time
from typing import Any, Callable, Iterable, Sequence


def _is_main_thread() -> bool:
    return current_thread() is main_thread()


def run_workers(target: Callable, arguments: Sequence[tuple]) -> None:
    """Spawn worker processes and propagate termination cleanly."""
    if not arguments:
        return
    ctx = mp.get_context("spawn")
    active = {}
    in_main = _is_main_thread()
    previous = signal.getsignal(signal.SIGTERM) if in_main else None

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    if in_main:
        signal.signal(signal.SIGTERM, interrupt)
    try:
        for rank, args in enumerate(arguments):
            process = ctx.Process(
                target=target,
                name=f"{getattr(target, '__name__', 'worker')}-{rank}",
                args=args,
            )
            process.start()
            active[process.sentinel] = process
        while active:
            for completed in wait(list(active)):
                process = active.pop(completed)
                process.join()
                if process.exitcode != 0:
                    raise RuntimeError(
                        f"{process.name} failed with exit code {process.exitcode}"
                    )
    finally:
        if in_main and previous is not None:
            signal.signal(signal.SIGTERM, previous)
        for process in active.values():
            if process.is_alive():
                os.kill(process.pid, signal.SIGINT)
        for process in active.values():
            process.join()


class WorkerPool:
    """Persistent spawn worker pool pulling jobs from a bounded queue."""

    def __init__(
        self,
        worker_fn: Callable,
        shared_args: tuple = (),
        *,
        label: str = "worker",
        queue_depth: int = 16,
        completion_fn: Callable[[Any], Path | None] | None = None,
        track_events: bool = False,
        logger=None,
    ) -> None:
        if queue_depth < 1:
            raise ValueError("queue_depth must be positive")
        self.worker_fn = worker_fn
        self.shared_args = tuple(shared_args)
        self.label = label
        self.completion_fn = completion_fn
        self.logger = logger
        self.context = mp.get_context("spawn")
        self.queue = self.context.Queue(maxsize=queue_depth)
        self.events = self.context.Queue() if track_events else None
        self.finished = self.context.Value("i", 0)
        self.processes: list[mp.Process] = []
        self.submitted: set[Any] = set()
        self._previous_sigterm = None

    def __enter__(self) -> "WorkerPool":
        if _is_main_thread():
            self._previous_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self._interrupt)
        return self

    @staticmethod
    def _interrupt(_signum, _frame):
        raise KeyboardInterrupt

    def grow(self, workers: int) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        self.check()
        for index in range(len(self.processes), workers):
            process = self.context.Process(
                target=self.worker_fn,
                name=f"{self.label}-{index}",
                args=(*self.shared_args, self.queue, self.finished, index, self.label, self.events),
            )
            process.start()
            self.processes.append(process)
        if self.logger is not None:
            self.logger.info("stage=worker-pool workers=%d label=%s", len(self.processes), self.label)

    def check(self) -> None:
        failed = [
            (proc.pid, proc.exitcode)
            for proc in self.processes
            if proc.exitcode not in (None, 0)
        ]
        if failed:
            raise RuntimeError(f"Workers failed: {failed}")

    def enqueue(
        self,
        job_key: Any,
        payload: Any,
        *,
        block: bool = True,
        timeout: float | None = None,
    ) -> bool:
        if job_key in self.submitted:
            return False
        if self.completion_fn is not None:
            marker_dir = self.completion_fn(payload)
            if marker_dir is not None and (Path(marker_dir) / ".complete").is_file():
                return False
        self.check()
        self.queue.put(payload, block=block, timeout=timeout)
        self.submitted.add(job_key)
        return True

    def finish(self) -> None:
        for _ in self.processes:
            while True:
                self.check()
                try:
                    self.queue.put(None, timeout=2.0)
                    break
                except Full:
                    continue
        for process in self.processes:
            process.join()
        self.check()

    def __exit__(self, kind, _error, _traceback) -> None:
        if _is_main_thread() and self._previous_sigterm is not None:
            signal.signal(signal.SIGTERM, self._previous_sigterm)
        for process in self.processes:
            if process.is_alive():
                os.kill(process.pid, signal.SIGINT)
        for process in self.processes:
            process.join()
        if kind:
            self.queue.cancel_join_thread()
        self.queue.close()
        if self.events is not None:
            self.events.close()


class ReadyJobDispatcher:
    """Background dispatcher feeding a bounded WorkerPool with priority and normal lanes."""

    def __init__(self, pool: WorkerPool) -> None:
        self.pool = pool
        self.condition = Condition()
        self.pending: deque[tuple[Any, Any]] = deque()
        self.priority: deque[tuple[Any, Any]] = deque()
        self.seen: set[Any] = set()
        self.error: Exception | None = None
        self.closed = False
        self.stopped = False
        self.thread = Thread(target=self._feed, name="ready-job-dispatcher")

    def __enter__(self) -> "ReadyJobDispatcher":
        self.thread.start()
        return self

    def submit(self, jobs: Iterable[tuple[Any, Any]], *, priority: bool = False) -> int:
        added = 0
        with self.condition:
            self.check()
            if self.closed:
                raise RuntimeError("Job dispatcher is closed")
            lane = self.priority if priority else self.pending
            for key, payload in jobs:
                if key in self.seen:
                    continue
                self.seen.add(key)
                lane.append((key, payload))
                added += 1
            if added:
                self.condition.notify()
        return added

    def check(self) -> None:
        if self.error is not None:
            raise RuntimeError("Job dispatcher failed") from self.error
        self.pool.check()

    def _feed(self) -> None:
        dispatched = 0
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(
                        lambda: self.stopped or self.priority or self.pending or self.closed
                    )
                    if self.stopped or (self.closed and not (self.priority or self.pending)):
                        break
                    lane = self.priority if self.priority else self.pending
                    key, payload = lane.popleft()
                while not self.stopped:
                    self.pool.check()
                    try:
                        if self.pool.enqueue(key, payload, block=True, timeout=0.5):
                            dispatched += 1
                            if self.pool.logger is not None and (
                                dispatched == 1 or dispatched % 50 == 0
                            ):
                                self.pool.logger.info(
                                    "stage=dispatch-feed queued_jobs=%d", dispatched
                                )
                        break
                    except Full:
                        continue
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()
        finally:
            if self.pool.logger is not None:
                self.pool.logger.info("stage=dispatch-feed total_queued_jobs=%d", dispatched)

    def finish(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join()
        self.check()

    def __exit__(self, _kind, _error, _traceback) -> None:
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        self.thread.join()


def benchmark_worker_concurrency(
    worker_fn: Callable,
    destination: Path,
    level: int,
    steps: int,
    *,
    worker_args: tuple = (),
    init_timeout_seconds: float = 90.0,
) -> dict[str, Any]:
    """Run a barrier-synchronized throughput benchmark for ``level`` concurrent workers."""
    if level <= 0 or steps <= 0:
        raise ValueError("level and steps must be positive")
    context = mp.get_context("spawn")
    ready = context.Array("b", level)
    samples = context.Array("d", level * 2)
    start_event = context.Event()
    supervisor = context.Process(
        target=run_workers,
        args=(
            worker_fn,
            [
                (destination, level, index, steps, ready, start_event, samples, *worker_args)
                for index in range(level)
            ],
        ),
    )
    supervisor.start()
    try:
        wait_started = time.monotonic()
        while not all(ready):
            if not supervisor.is_alive() or time.monotonic() - wait_started > init_timeout_seconds:
                raise RuntimeError(f"Benchmark workers failed to initialize at level={level}")
            time.sleep(0.1)
        begun = time.monotonic()
        start_event.set()
        supervisor.join()
        elapsed = time.monotonic() - begun
        if supervisor.exitcode != 0:
            raise RuntimeError(f"Benchmark failed at {level} workers")
        return {
            "workers": level,
            "steps_per_worker": steps,
            "concurrent_wall_seconds": elapsed,
            "aggregate_steps_per_second": level * steps / elapsed,
            "each_worker_seconds": list(samples)[::2],
            "each_worker_peak_memory_bytes": list(samples)[1::2],
        }
    finally:
        if supervisor.is_alive():
            supervisor.terminate()
            supervisor.join()


def tune_worker_concurrency(
    worker_fn: Callable,
    destination: Path,
    levels: Sequence[int],
    steps: int,
    *,
    worker_args: tuple = (),
    init_timeout_seconds: float = 90.0,
    logger=None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Benchmark candidate worker counts and return the highest-throughput row."""
    if not levels or min(levels) <= 0 or len(set(levels)) != len(levels):
        raise ValueError("levels must be non-empty distinct positive integers")
    rows: list[dict[str, Any]] = []
    for level in levels:
        try:
            row = benchmark_worker_concurrency(
                worker_fn,
                destination,
                level,
                steps,
                worker_args=worker_args,
                init_timeout_seconds=init_timeout_seconds,
            )
        except RuntimeError as error:
            if logger is not None:
                logger.warning("stage=worker-tuning workers=%d error=%s", level, error)
            continue
        rows.append(row)
        if logger is not None:
            logger.info(
                "stage=worker-tuning workers=%d aggregate_steps_per_second=%.3f",
                level,
                row["aggregate_steps_per_second"],
            )
    if not rows:
        raise RuntimeError("All worker concurrency benchmarks failed")
    best = max(rows, key=lambda item: item["aggregate_steps_per_second"])
    return best, rows
