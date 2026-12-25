"""Run the Adam/SGD B=128 follow-up without reopening completed batches."""
import argparse
from itertools import product
import time

import numpy as np

from core import (
    ADAM, ARCHIVE, CONFIG, CORRECTED, MATRIX, SEEDS, SGD, TASKS, complete, format_duration,
    json, logger_for, replace_or_check_json, source_data, write_json,
)
from experiment import destination, train_cells
from followup import BLOCK, BUDGET, CHECKPOINTS, block_selections, selection_file
from sgd_sgd import measured, setup_gpu
import report


def main(workers, smoke=False):
    if not CORRECTED or SGD or workers <= 0:
        raise ValueError("B=128 requires the Adam/SGD launch mode and positive worker count")
    setup_gpu()
    started = time.monotonic()
    logger = logger_for("hist-block-cos-b128")
    parent = ADAM / "followups/hist-block-cos"
    root = parent / ("b128-smoke" if smoke else "b128")
    root.mkdir(parents=True, exist_ok=True)
    if (root / ".complete").exists():
        return
    if not (parent / ".complete").is_file():
        raise ValueError("The B=16 and B=32 parent batch is incomplete")
    name = f"{BLOCK}-b128"
    codes = ["01"] if smoke else list(TASKS)
    budget = 256 if smoke else BUDGET
    seeds = (0,) if smoke else SEEDS
    steps = 2 if smoke else CONFIG["training_steps"]
    arms = tuple(f"s1-{lane}-{name}" for lane in ("slct", "union"))
    controls = {arm: (f"s1-base-{arm.split('-')[1]}-rand",
                      *(item for item in MATRIX if item.startswith(f"s1-{arm.split('-')[1]}-hist-")))
                for arm in arms}
    chosen = json.loads((ARCHIVE / "s00-lora-calib/chosen.json").read_text()) | dict(discard_adapter=True)
    contract = dict(block_size=128, checkpoints=list(CHECKPOINTS), budget=budget,
                    seeds=list(seeds), chosen=chosen, workers=workers, steps=steps)
    replace_or_check_json(root / "contract.json", contract)
    logger.info("stage=config settings=%s output=%s", contract, root)
    with measured(root, "frozen-inputs", logger):
        for control, code, seed in product(set(sum(controls.values(), ())), codes, seeds):
            if not (destination(ADAM, control, seed, code) / ".complete").is_file():
                raise ValueError(f"Incomplete Adam/SGD control: {control}/{code}/{seed}")
        source = source_data()
    with measured(root, "selection-b128", logger):
        selection_source = source.subset(np.arange(CONFIG["shard_rows"])) if smoke else source
        block_selections(root, selection_source, codes, logger, sizes=(128,), budget=budget)
    plans = {code: {arm: selection_file(root, code, name) for arm in arms} for code in codes}
    with measured(root, "training-evaluation-b128", logger):
        for seed in seeds:
            train_cells(root, source, codes, chosen, arms, plans, (seed,), budget,
                        workers, logger, steps=steps)
    if smoke:
        write_json(root / "run-timing.json", dict(elapsed_seconds=time.monotonic()-started))
        complete(root)
        return
    with measured(root, "paired-report-b128", logger):
        comparisons = [report.compare(root, (arm, None), (control, None), codes, SEEDS,
                                      {"all": codes}, control_root=ADAM)
                       for arm in arms for control in controls[arm]]
        publication = parent / "paired-b128.json"
        if publication.exists():
            replace_or_check_json(publication, json.loads(json.dumps(comparisons)))
        else:
            write_json(publication, comparisons)
    write_json(root / "run-timing.json", dict(elapsed_seconds=time.monotonic()-started))
    complete(root)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic()-started), root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.workers, args.smoke)
