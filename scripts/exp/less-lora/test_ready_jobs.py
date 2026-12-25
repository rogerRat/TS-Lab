"""Regression test for ready work outliving a full worker transport queue."""
import logging
from queue import Queue

from ready_jobs import ReadyJobs


class Pool:
    def __init__(self):
        self.queue = Queue(maxsize=1)
        self.logger = logging.getLogger("ready-jobs-test")

    def check(self):
        pass

    def enqueue(self, job, *, block, timeout):
        self.queue.put(job, block=block, timeout=timeout)
        return True


def test_one_submission_refills_after_workers_free_slots():
    pool = Pool()
    codes = ("a", "b", "c")
    plans = dict.fromkeys(codes, {})
    with ReadyJobs(pool) as dispatcher:
        dispatcher.submit(codes, ("refit",), (0,), plans)
        dispatcher.submit(codes, ("refit",), (0,), plans)
        for expected in codes:
            assert pool.queue.get(timeout=2) == (expected, "refit", 0, None)
        dispatcher.finish()
        assert pool.queue.empty()

