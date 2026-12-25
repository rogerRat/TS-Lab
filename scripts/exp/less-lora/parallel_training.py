"""Feed persistent training workers while the dense selector prepares tasks."""
from itertools import product
import multiprocessing as mp
import os
from queue import Full
import signal

import torch

from core import CONFIG, fit, logger_for, stage, task_data
from experiment import destination, fit_and_evaluate, read_candidate_pool
from memory_track import cuda_memory_record


def worker(root, chosen, source_count, budget, queue, finished, index, label, events):
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    torch.set_num_threads(1)
    logger = logger_for(f"{label}-{index}")
    cache = root / "process-resources" / label / f"worker-{index}"
    with cuda_memory_record(cache, logger):
        source = read_candidate_pool(source_count)
        current_code = None
        for job in iter(queue.get, None):
            code, arm, seed, path = job
            with stage(logger, f"cell/{arm}-seed-{seed}/{code}"):
                if arm == "shared-full":
                    fit(source, root / "shared" / f"full-seed-{seed}",
                        chosen["rank"], chosen["learning_rate"], seed, logger)
                else:
                    if code != current_code:
                        data = task_data(code)
                        current_code = code
                    fit_and_evaluate(root, source, code, arm, seed, data, path, budget, chosen,
                                     root / "shared" / f"full-seed-{seed}", logger, CONFIG["training_steps"])
            if events is not None:
                events.put(("done", code, arm, seed))
            with finished.get_lock():
                finished.value += 1
                completed = finished.value
            logger.info("stage=training completed_cells=%d code=%s arm=%s seed=%d", completed, code, arm, seed)


class ParallelTraining:
    def __init__(self, root, chosen, source_count, budget, label, depth, logger, *, track_events=False):
        self.args = (root, chosen, source_count, budget)
        self.label, self.logger = label, logger
        self.context = mp.get_context("spawn")
        self.queue = self.context.Queue(maxsize=depth)
        self.events = self.context.Queue() if track_events else None
        self.finished = self.context.Value("i", 0)
        self.processes = []
        self.submitted = set()

    def __enter__(self):
        self.previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, self.interrupt)
        return self

    @staticmethod
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    def grow(self, workers):
        self.check()
        for index in range(len(self.processes), workers):
            process = self.context.Process(
                target=worker, args=(*self.args, self.queue, self.finished, index, self.label, self.events))
            process.start()
            self.processes.append(process)
        self.logger.info("stage=training-pool workers=%d run=%s", len(self.processes), self.label)

    def check(self):
        failed = [(proc.pid, proc.exitcode) for proc in self.processes if proc.exitcode not in (None, 0)]
        if failed:
            raise RuntimeError(f"Training workers failed: {failed}")

    def enqueue(self, job, *, block, timeout=None):
        root = self.args[0]
        code, arm, seed, _ = job
        key = (code, arm, seed)
        checkpoint = (root / "shared" / f"full-seed-{seed}" if arm == "shared-full"
                      else destination(root, arm, seed, code))
        if key in self.submitted or (checkpoint / ".complete").exists():
            return False
        self.check()
        self.queue.put(job, block=block, timeout=timeout)
        self.submitted.add(key)
        return True

    def offer(self, codes, arms, seeds, plans, *, block=False):
        for code, arm, seed in product(codes, arms, seeds):
            job = (code, arm, seed, plans[code].get(arm))
            while True:
                try:
                    self.enqueue(job, block=block, timeout=2 if block else None)
                    break
                except Full:
                    if not block:
                        return

    def finish(self):
        for _ in self.processes:
            while True:
                self.check()
                try:
                    self.queue.put(None, timeout=2)
                    break
                except Full:
                    continue
        for process in self.processes:
            process.join()
        self.check()

    def __exit__(self, kind, _error, _traceback):
        signal.signal(signal.SIGTERM, self.previous)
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

