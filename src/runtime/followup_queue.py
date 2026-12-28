"""Slot-based DAG subprocess queue dispatcher with flock and graceful shutdown."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from configs.logger import format_duration


def _stop_handler(_signum, _frame):
    raise KeyboardInterrupt


def run_followup_queue(
    dest: Path,
    logger,
    *,
    root: Path,
    script_dir: Path,
    resolve_marker: Callable[[str], Path],
    write_json: Callable[[Path, dict], None],
    complete: Callable[[Path], None],
    poll_interval: float = 12.0,
    max_attempts: int = 2,
) -> None:
    """Dispatch eligible DAG cells as predecessors release configured GPU slots."""
    def present(rel_path: str) -> bool:
        return resolve_marker(rel_path).is_file()

    plan_path = dest / "plan.json"
    errors_path = dest / "attempts.json"
    errors = json.loads(errors_path.read_text()) if errors_path.exists() else {}
    children: dict[str, subprocess.Popen] = {}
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
            blocked = {key for key, attempts in errors.items() if len(attempts) >= max_attempts and key not in done}
            reserved = sum(not present(marker) for marker in plan["reserved_slots"])
            free = max(0, plan["max_slots"] - reserved - sum(lookup[key]["slots"] for key in children))
            for job in jobs:
                key = job["key"]
                if key in done or key in children or key in blocked:
                    continue
                if not all(present(marker) for marker in job["depends"]):
                    continue
                if job["slots"] > free:
                    if job.get("drain", False):
                        break
                    continue
                entry, *args = job["command"]
                children[key] = subprocess.Popen(
                    [sys.executable, "-u", str(script_dir / entry), *args],
                    cwd=root,
                    start_new_session=True,
                )
                free -= job["slots"]
                logger.info("stage=dispatch job=%s pid=%s free_slots=%s", key, children[key].pid, free)
                if not free:
                    break
            state = dict(
                total=len(jobs),
                complete=len(done),
                active=sorted(children),
                reserved=reserved,
                failed=sorted(blocked),
            )
            if state != previous:
                write_json(dest / "status.json", state)
                logger.info(
                    "stage=status complete=%d/%d active=%d reserved=%d failed=%d",
                    len(done),
                    len(jobs),
                    len(children),
                    reserved,
                    len(blocked),
                )
                previous = state
            if len(done) == len(jobs):
                complete(dest)
                break
            time.sleep(poll_interval)
    finally:
        for child in children.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGINT)
        for child in children.values():
            child.wait()
        logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - began), dest)


def run_locked_followup_queue(
    dest: Path,
    logger,
    *,
    root: Path,
    script_dir: Path,
    resolve_marker: Callable[[str], Path],
    write_json: Callable[[Path, dict], None],
    complete: Callable[[Path], None],
    poll_interval: float = 12.0,
    max_attempts: int = 2,
) -> None:
    """Acquire exclusive dispatch.lock and run the slot-based DAG queue."""
    signal.signal(signal.SIGTERM, _stop_handler)
    with (dest / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_followup_queue(
            dest,
            logger,
            root=root,
            script_dir=script_dir,
            resolve_marker=resolve_marker,
            write_json=write_json,
            complete=complete,
            poll_interval=poll_interval,
            max_attempts=max_attempts,
        )
