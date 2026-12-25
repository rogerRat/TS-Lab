"""Dispatch eligible experiment cells as predecessors release configured GPU slots."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

from preflight import PROJECT, ROOT, destination
from configs.logger import configure_logger, format_duration
from queue_plan import QUEUE
from run import complete, write_json


def present(path):
    return destination(path).is_file()


def stop_handler(_signum, _frame):
    raise KeyboardInterrupt


def run(dest, logger):
    plan_path = dest / "plan.json"
    errors_path = dest / "attempts.json"
    errors = json.loads(errors_path.read_text()) if errors_path.exists() else {}
    children = {}
    began = time.monotonic()
    previous = None
    try:
        while True:
            plan = json.loads(plan_path.read_text())
            jobs = plan["jobs"]
            lookup = {job["key"]: job for job in jobs}
            for key, child in list(children.items()):
                result = child.poll()
                if result is None:
                    continue
                children.pop(key)
                if not result and present(f"{key}/.complete"):
                    logger.info("stage=finished job=%s", key)
                else:
                    errors.setdefault(key, []).append(result)
                    write_json(errors_path, errors)
                    logger.error("stage=failed job=%s status=%s attempts=%d", key, result, len(errors[key]))
            done = {job["key"] for job in jobs if present(f"{job['key']}/.complete")}
            blocked = {key for key, attempts in errors.items() if len(attempts) >= 2 and key not in done}
            reserved = sum(not present(marker) for marker in plan["reserved_slots"])
            free = max(0, plan["max_slots"] - reserved -
                       sum(lookup[key]["slots"] for key in children))
            for job in jobs:
                key = job["key"]
                if key in done or key in children or key in blocked or job["slots"] > free:
                    continue
                if not all(present(marker) for marker in job["depends"]):
                    continue
                entry, *args = job["command"]
                children[key] = subprocess.Popen(
                    [sys.executable, "-u", str(ROOT / "scripts/exp/gbds1225" / entry), *args],
                    cwd=ROOT, start_new_session=True)
                free -= job["slots"]
                logger.info("stage=dispatch job=%s pid=%s free_slots=%s", key, children[key].pid, free)
                if not free:
                    break
            state = dict(total=len(jobs), complete=len(done), active=sorted(children),
                         reserved=reserved, failed=sorted(blocked))
            if state != previous:
                write_json(dest / "status.json", state)
                logger.info("stage=status complete=%d/%d active=%d reserved=%d failed=%d",
                            len(done), len(jobs), len(children), reserved, len(blocked))
                previous = state
            if len(done) == len(jobs):
                complete(dest)
                break
            time.sleep(12)
    finally:
        for child in children.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGINT)
        for child in children.values():
            child.wait()
        logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - began), dest)


def main():
    dest = destination(QUEUE)
    logger = configure_logger("gbds1225-followup-queue", PROJECT, "followup-queue", "setup",
                              script_stage_format=True)
    signal.signal(signal.SIGTERM, stop_handler)
    with (dest / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(dest, logger)


if __name__ == "__main__":
    main()
