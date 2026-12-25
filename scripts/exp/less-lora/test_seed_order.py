"""Verify seed barriers, task-local stage dependencies and restart reuse."""
import logging
from queue import Queue

from core import DIAGNOSES, complete, write_json
from experiment import destination
import seed_order


class Pool:
    def __init__(self, root):
        self.root = root
        self.events = Queue()
        self.jobs = []

    def check(self):
        pass

    def enqueue(self, job, *, block):
        del block
        code, arm, seed, _ = job
        self.jobs.append((code, arm, seed))
        target = (self.root / "shared" / f"full-seed-{seed}" if arm == seed_order.SHARED
                  else destination(self.root, arm, seed, code))
        target.mkdir(parents=True, exist_ok=True)
        if arm != seed_order.SHARED:
            write_json(target / "metrics.json", {"mase": 1, "wql": 1})
        complete(target)
        self.events.put(("done", code, arm, seed))
        return True


def test_seed_order_and_local_stage_barriers(tmp_path, monkeypatch):
    monkeypatch.setattr(seed_order, "refresh", lambda: None)
    monkeypatch.setattr(seed_order.report, "stage1", lambda *a, **kw: None)
    monkeypatch.setattr(seed_order.report, "stage2", lambda *a, **kw: None)
    codes = ("01", "02")
    arms = ("s1-base-reft", seed_order.FULL)
    paths = {code: {} for code in codes}
    existing = destination(tmp_path, arms[0], 1, codes[0])
    existing.mkdir(parents=True)
    write_json(existing / "metrics.json", {"mase": 1, "wql": 1})
    complete(existing)
    pool = Pool(tmp_path)
    with seed_order.SeedOrder(tmp_path, pool, codes, (0, 1), arms, paths, paths, 2,
                              logging.getLogger("seed-order-test")) as order:
        order.finish()
    seeds = [seed for _, _, seed in pool.jobs]
    assert seeds == sorted(seeds)
    assert (codes[0], arms[0], 1) not in pool.jobs
    for seed in (0, 1):
        shared = pool.jobs.index((seed_order.GLOBAL, seed_order.SHARED, seed))
        for code in codes:
            full = pool.jobs.index((code, seed_order.FULL, seed))
            diagnostics = [pool.jobs.index((code, arm, seed)) for arm in DIAGNOSES]
            assert shared < full < min(diagnostics)
            assert (tmp_path / "seed-progress" / f"seed-{seed}" / code / ".complete").is_file()
        assert (tmp_path / "seed-progress" / f"seed-{seed}" / ".complete").is_file()

