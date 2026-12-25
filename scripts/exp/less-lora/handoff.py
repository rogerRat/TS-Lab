"""Hand a running queue over after an atomic matrix replay marker."""
import argparse
import ctypes
import os
from pathlib import Path
import select
import subprocess
import time

from core import OUT


def wait_for_path(path, deadline):
    if path.exists():
        return
    wait_for_path(path.parent, deadline)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "inotify_init1")
    try:
        if libc.inotify_add_watch(fd, os.fsencode(path.parent), 0x100 | 0x80) < 0:
            raise OSError(ctypes.get_errno(), "inotify_add_watch")
        while not path.exists():
            ready, _, _ = select.select([fd], [], [], max(0, deadline - time.monotonic()))
            if not ready:
                raise TimeoutError(f"No filesystem event for {path}")
            os.read(fd, 65536)
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_group", help="Task and matrix directory, e.g. 11/hist-cos")
    parser.add_argument("session", help="Current tmux session")
    args = parser.parse_args()
    base = OUT / "score-matrices"
    marker = (base / args.matrix_group / ".replayed").resolve()
    if not marker.is_relative_to(base.resolve()):
        parser.error("Matrix group must be below the score cache")
    wait_for_path(marker, time.monotonic() + 600)
    print(f"Completed matrix replay: {marker}", flush=True)
    subprocess.run(["tmux", "send-keys", "-t", f"{args.session}:0.0", "C-c"], check=True)


if __name__ == "__main__":
    main()

