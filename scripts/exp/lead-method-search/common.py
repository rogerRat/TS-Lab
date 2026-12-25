"""Frozen experiment inputs and output contract for the extfut pilot."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/exp/lead-v0-gradient-alignment"))

from formal import read_task
from run import complete, output_path, project_path, shard_slices, write_json

EXPERIMENT = "lead-method-search"
BATCH = "extfut-pilot"
BASELINE = ROOT / "outputs/lead-v0-gradient-alignment"
ASSETS = BASELINE / "assets"
SOURCE_SKETCHES = ASSETS / "source_sketches"
WARMUP = ASSETS / "warmup/checkpoint"
CONFIG = ROOT / "configs/exp" / EXPERIMENT
OUTPUT = output_path(EXPERIMENT, ROOT / "outputs" / EXPERIMENT / BATCH)
RESULTS = OUTPUT / "results"
SEED = 0


def settings():
    launch = json.loads((BASELINE / "run.json").read_text())
    registry = {item["id"]: item for item in launch["tasks"]}
    pilot = yaml.safe_load((CONFIG / "lead-method-search-pilot-tasks.yaml").read_text())["tasks"]
    if len(registry) != 32 or len(pilot) != 8 or len(set(pilot)) != 8:
        raise ValueError("Unexpected frozen experiment or pilot task count")
    config = launch["config"]
    if config.get("normalized_gradient_loss"):
        raise ValueError("The pilot requires the original Experiment 01 gradient loss")
    options = yaml.safe_load((CONFIG / "extfut-default.yaml").read_text())
    holt, ridge = options["holt"], options["ridge"]
    percent = options["forecast_ratio_percent"]
    if (type(percent) is not int or not 0 < percent <= 100
            or not np.isfinite(options["recency_half_life"]) or options["recency_half_life"] <= 0
            or not all(0 < holt[key] < 1 for key in ("alpha", "beta", "phi", "short_phi"))
            or not holt["short_phi"] < holt["phi"]
            or not 0 < ridge["decay"] <= 1
            or not np.isfinite(ridge["short_penalty"])
            or not 0 < ridge["penalty"] <= ridge["short_penalty"]):
        raise ValueError("Invalid extfut configuration")
    return config, [registry[task] for task in pilot], options


def baseline_metrics(seed=SEED):
    with (BASELINE / "tables/results_by_seed.csv").open() as stream:
        return {(r["task"], r["selector"]): {name: float(r[name]) if r[name] else None
                                            for name in ("mase", "wql")}
                for r in csv.DictReader(stream)
                if r["arm"] == "reft+hist-slct" and r["seed"] == str(seed)
                and r["test_informed"] == "False"}


def task_data(item, config, *, history_only=False):
    history, test, scales, details = read_task(item["definition"], config, history_only=history_only)
    if len(history) != item["history"] or (test is not None and len(test) != item["test"]):
        raise ValueError("Frozen task window counts differ: " + item["id"])
    bounds = np.array([min(d["safe_end"], d["test_start"]) for d in details])
    ends = history.ids[:, 1] + history.width
    limits = bounds[history.ids[:, 0]]
    if np.any(ends > limits) or np.any((limits - ends) % config["reference_stride"]):
        raise ValueError("History is outside the safe scoring grid")
    return history, test, scales, details


def validate_source(source, audit, config):
    if audit != json.loads((ASSETS / "data.json").read_text())["source"]:
        raise ValueError("Frozen candidate audit differs")
    warm = json.loads((WARMUP.parent / "training.json").read_text())
    if (warm["steps"], warm["seed"], warm["initial_revision"], warm["pool_windows"]) != (
            config["warmup_steps"], config["warmup_seed"], config["model_revision"], len(source)):
        raise ValueError("Frozen warmup checkpoint metadata differs")
    for checkpoint in (WARMUP, ROOT / "cache/pretrained_models/huggingface"
                       / "models--autogluon--chronos-2-small/snapshots" / config["model_revision"]):
        if not (checkpoint / "model.safetensors").stat().st_size:
            raise ValueError("Empty checkpoint: " + str(checkpoint))
    if not (WARMUP.parent / ".complete").is_file() or not (SOURCE_SKETCHES / ".complete").is_file():
        raise ValueError("The frozen source assets are incomplete")
    for start, stop in shard_slices(source, config):
        with np.load(SOURCE_SKETCHES / f"{start:08d}.npz", allow_pickle=False) as block:
            # Experiment 01 moved the completed warmup and source cache together.
            archived = str(block["checkpoint"])
            matching_checkpoint = archived == str(WARMUP) or archived == str(
                ASSETS.resolve().parent.parent / "lead/formal/warmup/checkpoint")
            if (not np.array_equal(block["ids"], source.ids[start:stop])
                    or int(block["projection_seed"]) != config["projection_seed"]
                    or not matching_checkpoint):
                raise ValueError(f"Source sketch identity differs at row {start}")


def cell_path(root, item, variant, selector, seed=SEED):
    return root / "runs" / item["path"].split("/")[-1] / variant / selector / f"seed-{seed}"
