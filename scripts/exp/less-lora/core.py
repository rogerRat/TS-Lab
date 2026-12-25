"""Frozen inputs, adapter training, and evaluation for LESS-LoRA."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/exp/lead-v0-gradient-alignment"))
from formal import read_task
from run import (
    TrainingRecipe, TrackedPool, complete, configure_logger, evaluate_with_predictions,
    fine_tune, format_duration, open_model, predict_quantiles, read_source,
    replace_or_check_json, run_workers, stage, write_json,
)
from configs.paths import OUTPUT_ROOTS, output_path, project_path
from gbds.experiments.lora import apply_student_lora

ARCHIVE = ROOT / "outputs/less-lora"
CORRECTED = os.environ.get("LESS_ADAM_SGD") == "1"
SGD = os.environ.get("LESS_SGD_SGD") == "1"
ADAM = ROOT / "outputs/less-lora-v0"
NAME = "less-lora-v0-sgd-sgd" if SGD else "less-lora-v0" if CORRECTED else "less-lora"
OUTPUT_ROOTS[NAME] = ROOT / "outputs" / NAME
OUT = output_path(NAME, OUTPUT_ROOTS[NAME])
LONGWARM = "less-lora-v0-sgd-longwarm"
OUTPUT_ROOTS[LONGWARM] = ROOT / "outputs" / LONGWARM
BASE = ROOT / "outputs/lead-v0-gradient-alignment"
OPTIONS = json.loads((ROOT / "configs/exp/less-lora/protocol.json").read_text())
REGISTRY = json.loads((BASE / "run.json").read_text())
CONFIG = REGISTRY["config"]
TASKS = {Path(item["path"]).name: item for item in REGISTRY["tasks"]}
SEEDS = tuple(CONFIG["training_seeds"])
BASELINES = tuple("s1-base-" + arm for arm in ("zeroshot", "reft", "tstt", "full", "slct-rand", "union-rand"))
MATRIX = tuple(f"s1-{lane}-{reference}-{selector}-{metric}"
               for lane in ("slct", "union") for reference in ("hist", "tst")
               for selector in ("rr", "linear") for metric in ("cos", "dot"))
ABLATIONS = ("s1-slct-hist-rr-cos-ckpt100", "s1-union-hist-rr-cos-ckpt100")
DIAGNOSES = ("s2-ab-signed", "s2-ab-abs", "s2-hist-recent-n", "s2-hist-early-n")
TARGETS = ("self_attention.q", "self_attention.k", "self_attention.v", "self_attention.o",
           "mlp.wi", "mlp.wo")


def logger_for(label):
    return configure_logger(label, NAME, label, "run", script_stage_format=True,
                            heartbeat_interval_seconds=OPTIONS["heartbeat_seconds"])


def source_data():
    source, audit = read_source(project_path(CONFIG["source"]), CONFIG)
    previous = json.loads((BASE / "assets/data.json").read_text())["source"]
    if len(source) != OPTIONS["source_windows"] or audit != previous:
        raise ValueError("Frozen source identity differs")
    return source


def task_data(code):
    item = TASKS[code]
    history, test, scales, details = read_task(item["definition"], CONFIG)
    if (len(history), len(test)) != (item["history"], item["test"]):
        raise ValueError(f"Frozen window counts differ for {code}")
    safe_ends = np.array([min(row["safe_end"], row["test_start"]) for row in details])
    end = history.ids[:, 1] + history.width
    if np.any(end > safe_ends[history.ids[:, 0]]):
        raise ValueError(f"History crosses its safe boundary for {code}")
    return history, test, scales, safe_ends


def model(rank, seed, checkpoint=None):
    adapter, engine = open_model(CONFIG)
    if rank is None:
        return adapter, engine
    torch.manual_seed(seed)
    summary = apply_student_lora(engine, CONFIG["model"], {
        "r": rank, "alpha": OPTIONS["adapter_alpha_per_rank"] * rank,
        "dropout": 0.0, "target_modules": TARGETS,
    })
    if not summary["trainable_parameters"] or any(
            "lora_" not in name for name, p in engine.model.named_parameters() if p.requires_grad):
        raise ValueError("Invalid LoRA trainable parameter set")
    if checkpoint is not None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = load_file(checkpoint / "adapter_model.safetensors")
        result = set_peft_model_state_dict(engine.model, state)
        if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
            raise ValueError(f"Adapter snapshot differs: {checkpoint}")
    engine.model.eval()
    return adapter, engine


def evaluate(adapter, test, scales, logger, *, predictions=None):
    def predict(rows, context, levels):
        if predictions is not None:
            return predictions[rows]
        return predict_quantiles(adapter, context, CONFIG["horizon"], levels)

    started = time.monotonic()
    with stage(logger, "forecast-and-score" if predictions is None else "score-replayed-forecasts"):
        result = evaluate_with_predictions(test, scales, CONFIG, logger, predict)
    result["evaluation_wall_seconds"] = time.monotonic() - started
    if any(result[key] is None or not np.isfinite(result[key]) for key in ("mase", "wql")):
        raise ValueError("Invalid rolling metrics")
    return result


def fit(pool, destination, rank, lr, seed, logger, *, steps=None, warmup_steps=(),
        pure_sgd=False, initial_checkpoint=None):
    steps = CONFIG["training_steps"] if steps is None else steps
    category = LONGWARM if OUTPUT_ROOTS[LONGWARM].resolve() in project_path(destination).parents else NAME
    destination = output_path(category, destination)
    destination.mkdir(parents=True, exist_ok=True)
    size = CONFIG["batch_size"]
    contract = dict(rank=rank, lr=lr, seed=seed, steps=steps, windows=len(pool),
                    revision=CONFIG["model_revision"], checkpoints=list(warmup_steps))
    if initial_checkpoint is not None:
        contract["initial_checkpoint"] = str(initial_checkpoint)
    if pure_sgd:
        contract.update(optimizer="sgd", momentum=0.0, weight_decay=0.0, max_grad_norm=None)
    replace_or_check_json(destination / "contract.json", contract)
    if (destination / ".complete").exists():
        return
    _, engine = model(rank, seed)
    if initial_checkpoint is not None:
        initial = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
        if initial["step"] != 0:
            raise ValueError("Expected an initial LoRA checkpoint")
        engine.model.load_state_dict(initial["model"], strict=True)
    start = time.monotonic()
    recipe = TrainingRecipe(
        learning_rate=lr, batch_size=size, micro_batch_size=CONFIG["micro_batch_size"],
        epochs=steps * size / len(pool), schedule_epochs=steps * size / len(pool),
        weight_decay=0.0 if pure_sgd else CONFIG["weight_decay"],
        betas=tuple(CONFIG["betas"]), eps=CONFIG["eps"],
        max_grad_norm=CONFIG["max_grad_norm"], warmup_ratio=0, min_lr_ratio=1)
    rolling = destination / "rolling.pt"
    if warmup_steps and not (destination / "ckpt-0.pt").exists():
        parameters = [p for p in engine.model.parameters() if p.requires_grad]
        optimizer = (torch.optim.SGD(parameters, lr=lr, foreach=False) if pure_sgd
                     else torch.optim.AdamW(parameters, lr=lr, betas=recipe.betas, eps=recipe.eps,
                                            weight_decay=recipe.weight_decay, foreach=False))
        torch.save(dict(model=engine.model.state_dict(), optimizer=optimizer.state_dict(), step=0),
                   destination / "ckpt-0.partial")
        (destination / "ckpt-0.partial").replace(destination / "ckpt-0.pt")

    def on_step(step):
        if step in warmup_steps:
            path = destination / f"ckpt-{step}"
            shutil.copyfile(rolling.with_suffix(".pt.tmp"), path.with_suffix(".partial"))
            path.with_suffix(".partial").replace(path.with_suffix(".pt"))
        if step == 1 or step % 100 == 0 or step == steps:
            elapsed = time.monotonic() - start
            logger.info("stage=train cell=%s step=%s/%s eta=%s",
                        destination, step, steps, format_duration(elapsed * (steps - step) / step))

    with stage(logger, f"fit/{destination.parent.name}/{destination.name}"):
        tracker = TrackedPool(pool)
        result = fine_tune(engine, tracker, steps=steps, batch_size=size, learning_rate=lr,
                           seed=seed, recipe=recipe, schedule_total_steps=steps, on_step=on_step,
                           resume_path=rolling, checkpoint_steps=[steps, *warmup_steps,
                                             *(range(250, steps, 250) if pure_sgd else ())],
                           pure_sgd=pure_sgd)
        if result["steps"] != steps or result["sample_exposures"] != steps * size:
            raise ValueError("Training exposure contract failed")
        engine.model.save_pretrained(destination / "adapter", safe_serialization=True)
        optimizer = (dict(name="sgd", learning_rate=lr, momentum=0.0, dampening=0.0,
                          weight_decay=0.0, nesterov=False, max_grad_norm=None)
                     if pure_sgd else recipe.as_dict())
        write_json(destination / "training.json", dict(result, **(contract | {"optimizer": optimizer})))
        complete(destination)
        rolling.unlink(missing_ok=True)

