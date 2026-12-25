"""Round scheduling by seed, with Stage 1 and Stage 2 linked per task."""
from queue import Empty
from threading import Event, Thread

from core import DIAGNOSES, complete, json, write_json
from experiment import destination
import report
from less_lora_records import refresh

FULL = "s1-base-full"
SHARED = "shared-full"
GLOBAL = "global"


def ready_path(value):
    paths = value.values() if isinstance(value, dict) else (value,)
    return all((path.parent / ".complete").is_file() for path in paths)


class SeedOrder:
    def __init__(self, root, pool, codes, seeds, arms, first, second, workers, logger, *, refresh_records=None):
        self.root, self.pool, self.codes, self.seeds = root, pool, tuple(codes), tuple(seeds)
        self.arms, self.first, self.second = arms, first, second
        self.workers, self.logger = workers, logger
        self.refresh_records = refresh if refresh_records is None else refresh_records
        self.events = pool.events
        self.stop = Event()
        self.failure = None
        self.thread = Thread(target=self.run, name="seed-order-dispatcher")
        self.progress = root / "seed-progress"

    def __enter__(self):
        self.progress.mkdir(parents=True, exist_ok=True)
        self.thread.start()
        return self

    def notify(self, code):
        self.check()
        self.events.put(("ready", code))

    def resize(self, workers):
        self.events.put(("workers", workers))

    def check(self):
        if self.failure:
            raise RuntimeError("Seed-order dispatcher failed") from self.failure
        self.pool.check()

    def finish(self):
        self.thread.join()
        self.check()

    def __exit__(self, _kind, _error, _traceback):
        self.stop.set()
        self.events.put(("stop",))
        self.thread.join()

    def initial_state(self, seed):
        done = {(code, arm) for code in self.codes for arm in (*self.arms, *DIAGNOSES)
                if (destination(self.root, arm, seed, code) / ".complete").is_file()}
        if (self.root / "shared" / f"full-seed-{seed}" / ".complete").is_file():
            done.add((GLOBAL, SHARED))
        return done

    def candidates(self, seed, done, active):
        if (GLOBAL, SHARED) not in done and (GLOBAL, SHARED) not in active:
            yield GLOBAL, SHARED, seed, None
        for code in self.codes:
            first_done = all((code, arm) in done for arm in self.arms)
            arms, plans = (DIAGNOSES, self.second) if first_done else (self.arms, self.first)
            for arm in arms:
                if (code, arm) in done or (code, arm) in active:
                    continue
                if arm == FULL and (GLOBAL, SHARED) not in done:
                    continue
                path = plans[code].get(arm)
                if path is None or ready_path(path):
                    yield code, arm, seed, path

    def publish_task(self, code, seed, seed_dir):
        dest = seed_dir / code
        dest.mkdir(exist_ok=True)
        for name, arms in (("stage1", self.arms), ("stage2", DIAGNOSES)):
            metrics = {arm: json.loads((destination(self.root, arm, seed, code) / "metrics.json").read_text())
                       for arm in arms}
            write_json(dest / (name + ".json"), metrics)
        complete(dest)

    def publish_seed(self, seed, seed_dir):
        for arm in (*self.arms, *DIAGNOSES):
            complete(self.root / f"{arm}-seed-{seed}")
        report.stage1(self.root, self.codes, (seed,), self.arms, output=seed_dir)
        report.stage2(self.root, self.codes, (seed,), output=seed_dir)
        complete(seed_dir)
        self.refresh_records()
        self.logger.info("stage=seed-complete seed=%d tasks=%d output=%s", seed, len(self.codes), seed_dir)

    def run_seed(self, seed):
        seed_dir = self.progress / f"seed-{seed}"
        seed_dir.mkdir(exist_ok=True)
        done = self.initial_state(seed)
        if (seed_dir / ".complete").exists():
            expected = len(self.codes) * (len(self.arms) + len(DIAGNOSES)) + 1
            if len(done) != expected:
                raise ValueError(f"Seed completion marker conflicts with cells: {seed}")
            return
        remaining = set(self.codes)
        active = set()
        last_state = None
        self.logger.info("stage=seed-start seed=%d previously_complete=%d", seed, len(done))
        while not self.stop.is_set():
            self.pool.check()
            for code in self.codes:
                if code in remaining and all((code, arm) in done for arm in (*self.arms, *DIAGNOSES)):
                    self.publish_task(code, seed, seed_dir)
                    remaining.remove(code)
                    self.logger.info("stage=seed-task-complete seed=%d task=%s done=%d/%d",
                                     seed, code, len(self.codes) - len(remaining), len(self.codes))
            progress = (len(self.codes)-len(remaining), len(active))
            if progress != last_state:
                write_json(self.progress / "current.json", dict(seed=seed, complete_tasks=progress[0],
                           total_tasks=len(self.codes), active_jobs=progress[1]))
                last_state = progress
            if not remaining:
                self.publish_seed(seed, seed_dir)
                return
            for job in self.candidates(seed, done, active):
                if len(active) >= self.workers:
                    break
                key = job[:2]
                if self.pool.enqueue(job, block=False):
                    active.add(key)
                else:
                    done.add(key)
            try:
                event = self.events.get(timeout=1)
            except Empty:
                continue
            if event[0] == "done":
                _, code, arm, event_seed = event
                if event_seed != seed or (code, arm) not in active:
                    raise ValueError(f"Unexpected training completion: {event}")
                active.remove((code, arm))
                done.add((code, arm))
            elif event[0] == "workers":
                self.workers = event[1]

    def run(self):
        try:
            for seed in self.seeds:
                if self.stop.is_set():
                    break
                self.run_seed(seed)
        except Exception as error:
            self.failure = error
            self.logger.error("stage=seed-dispatch-error error=%r", error)

