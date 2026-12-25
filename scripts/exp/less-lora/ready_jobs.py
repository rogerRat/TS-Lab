"""Refill the bounded training queue as workers free slots."""
from collections import deque
from itertools import product
from queue import Full
from threading import Condition, Thread


class ReadyJobs:
    def __init__(self, pool):
        self.pool = pool
        self.condition = Condition()
        self.pending = deque()
        self.priority = deque()
        self.seen = set()
        self.error = None
        self.closed = False
        self.stopped = False
        self.thread = Thread(target=self.feed, name="ready-training-dispatcher")

    def __enter__(self):
        self.thread.start()
        return self

    def submit(self, codes, arms, seeds, plans, *, priority=False):
        with self.condition:
            self.check()
            if self.closed:
                raise RuntimeError("Training dispatcher is closed")
            for code, arm, seed in product(codes, arms, seeds):
                key = (code, arm, seed)
                if key in self.seen:
                    continue
                self.seen.add(key)
                lane = self.priority if priority else self.pending
                lane.append((*key, plans[code].get(arm)))
            self.condition.notify()

    def check(self):
        if self.error is not None:
            raise RuntimeError("Training dispatcher failed") from self.error
        self.pool.check()

    def feed(self):
        dispatched = 0
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.priority or self.pending or self.closed)
                    if self.stopped or (self.closed and not (self.priority or self.pending)):
                        break
                    jobs = self.priority if self.priority else self.pending
                    job = jobs.popleft()
                while not self.stopped:
                    self.pool.check()
                    try:
                        if self.pool.enqueue(job, block=True, timeout=0.5):
                            dispatched += 1
                            if dispatched == 1 or dispatched % 50 == 0:
                                self.pool.logger.info("stage=training-feed queued_jobs=%d", dispatched)
                        break
                    except Full:
                        continue
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()
        finally:
            self.pool.logger.info("stage=training-feed total_queued_jobs=%d", dispatched)

    def finish(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join()
        self.check()

    def __exit__(self, _kind, _error, _traceback):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        self.thread.join()

