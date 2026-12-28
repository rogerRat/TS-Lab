"""Dispatch eligible experiment cells as predecessors release configured GPU slots."""
import argparse

from preflight import PROJECT, ROOT, destination
from configs.logger import configure_logger
from queue_plan import QUEUE
from runtime.followup_queue import run_followup_queue, run_locked_followup_queue
from scripts.tools.exp_runtime.run import complete, write_json


def present(path):
    return destination(path).is_file()


def run(dest, logger, poll_interval=12):
    run_followup_queue(
        dest,
        logger,
        root=ROOT,
        script_dir=ROOT / "scripts/exp/gbds1225",
        resolve_marker=destination,
        write_json=write_json,
        complete=complete,
        poll_interval=poll_interval,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", default=QUEUE)
    parser.add_argument("--poll-interval", type=float, default=12)
    args = parser.parse_args()
    if args.poll_interval <= 0:
        parser.error("--poll-interval must be positive")
    dest = destination(args.batch)
    logger = configure_logger(
        "gbds1225-followup-queue",
        PROJECT,
        "followup-queue",
        "setup",
        script_stage_format=True,
    )
    run_locked_followup_queue(
        dest,
        logger,
        root=ROOT,
        script_dir=ROOT / "scripts/exp/gbds1225",
        resolve_marker=destination,
        write_json=write_json,
        complete=complete,
        poll_interval=args.poll_interval,
    )


if __name__ == "__main__":
    main()
