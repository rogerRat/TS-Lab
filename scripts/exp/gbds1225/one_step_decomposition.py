"""Measure identical-weight SGD trials and raw-gradient drift along RQ2.1 curves."""
import argparse
import time

import numpy as np
import torch

from preflight import BATCH as DATA, PROJECT, configuration, destination, save_indices, source_data
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from chronos_audit import gradient_probe
from gradient_cache import checkpoint_model, sketch
from queue_plan import POINT_CURVES, RANDOM_INDICES, SCORES
from scripts.tools.exp_runtime.run import complete, stage, write_json
from score_cache import decoded, score_single
from scripts.tools.exp_runtime.scoring import ranked_prefix
from train_cells import load_selection


BATCH = "gbds1225-rq2-2/chronos-one-step-v1"
TRIAL_STEPS = (0, 1, 2, 5, 10, 20, 50)
DRIFT_STEPS = (*TRIAL_STEPS, 100, 200, 500)


def subpool(source):
    with np.load(destination(DATA) / "subpool_20k.npz", allow_pickle=False) as archive:
        rows = archive["rows"]
        np.testing.assert_array_equal(source.ids[rows], archive["ids"])
    return rows


def load_weights(engine, anchor, code, step):
    tag = "random-inplace-seed-0" if anchor == "random" else f"top-inplace-{code}-seed-0"
    checkpoint = destination(POINT_CURVES) / tag / f"ckpt-{step}.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(state["step"]) != step:
        raise ValueError(f"Wrong saved trajectory step: {checkpoint}")
    engine.model.load_state_dict(state["model"], strict=True)


def candidate_sketch(path, engine, cfg, source, rows):
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["ids"], source.ids[rows])
            return archive["sketches_bf16"]
    values = sketch(gradient_probe(engine, cfg), source, rows, cfg["gradient_batch"])
    save_indices(path, **values)
    return values["sketches_bf16"]


def relevant(bits, probe, history, cfg, count):
    source = decoded(bits)
    ref = decoded(sketch(probe, history, np.arange(len(history)),
                         cfg["gradient_batch"])["sketches_bf16"]).float()
    norm = source.float().norm(dim=1)
    ref_norm = ref.norm(dim=1)
    scores = score_single(source, norm, ref, ref_norm, ref_norm > 0)
    if np.isfinite(scores).sum() < count:
        raise ValueError("Insufficient finite subpool scores")
    return ranked_prefix(scores, count)


def raw_mean(engine, parameters, pool, rows, cfg, *, backward=True):
    size = cfg["micro_batch_size"]
    sums = [torch.zeros_like(parameter) for parameter in parameters] if backward else None
    total = 0.0
    for start in range(0, len(rows), size):
        chunk = rows[start:start + size]
        with torch.set_grad_enabled(backward), torch.autocast("cuda", dtype=torch.bfloat16):
            loss = engine.training_loss(pool[chunk])
        scalar = float(loss.detach())
        if not np.isfinite(scalar):
            raise ValueError("Nonfinite native loss")
        weight = len(chunk) / len(rows)
        total += scalar * weight
        if backward:
            gradients = torch.autograd.grad(loss, parameters)
            for accumulator, gradient in zip(sums, gradients, strict=True):
                accumulator.add_(gradient.detach(), alpha=weight)
    return total, torch.cat([tensor.reshape(-1) for tensor in sums]) if backward else None


def one_step(engine, parameters, source, sample_rows, reference, cfg):
    reference_rows = np.arange(len(reference))
    original = [parameter.detach().clone() for parameter in parameters]
    engine.model.eval()
    base, reference_grad = raw_mean(engine, parameters, reference, reference_rows, cfg)
    gradients = {}
    for arm, rows in sample_rows.items():
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        engine.model.train()
        _, gradients[arm] = raw_mean(engine, parameters, source, rows, cfg)
    engine.model.eval()
    random_norm = float(gradients["random"].norm())
    results = {}
    for arm, gradient in gradients.items():
        norm = float(gradient.norm())
        if norm == 0 or random_norm == 0:
            raise ValueError("Zero updates cannot be L2 matched")
        factors = {"raw": cfg["learning_rate"]}
        if arm in ("old", "live"):
            factors["equal-l2"] = cfg["learning_rate"] * random_norm / norm
        for scale, factor in factors.items():
            offsets = torch.split(gradient, [parameter.numel() for parameter in parameters])
            try:
                with torch.no_grad():
                    for parameter, part, saved in zip(parameters, offsets, original, strict=True):
                        parameter.copy_(saved).add_(part.view_as(parameter), alpha=-factor)
                    update = torch.cat([(p - saved).reshape(-1)
                                        for p, saved in zip(parameters, original, strict=True)])
                moved, _ = raw_mean(engine, parameters, reference, reference_rows, cfg, backward=False)
                first_order = float(reference_grad @ update)
                delta = moved - base
                results[f"{arm}-{scale}"] = dict(
                    base_loss=base, updated_loss=moved, delta=delta,
                    direction=first_order, remainder=delta - first_order,
                    update_norm=float(update.norm()), gradient_norm=norm, effective_lr=factor)
            finally:
                with torch.no_grad():
                    for parameter, saved in zip(parameters, original, strict=True):
                        parameter.copy_(saved)
    return results


def relation(left, right):
    dot = float(left @ right)
    denom = float(left.norm() * right.norm())
    return dict(dot=dot, cosine=dot / denom if denom else None)


def drift_vectors(engine, parameters, top, random, reference, cfg):
    engine.model.eval()
    return {name: raw_mean(engine, parameters, pool, np.arange(len(pool)), cfg)[1]
            for name, pool in (("top", top), ("random", random), ("reference", reference))}


def run_task(cfg, task, anchor, dest, logger):
    code = f"{task:02d}"
    case = cfg["task_definitions"][task - 1]
    source, _, _ = source_data(cfg)
    rows = subpool(source)
    history, _, _, _ = read_task(case["definition"], cfg, history_only=True)
    with np.load(destination(DATA) / "task_window_ids.npz", allow_pickle=False) as frozen:
        np.testing.assert_array_equal(history.ids, frozen[f"{code}_history"])
        ref_ids = frozen[f"{code}_ref"]
        ref_count = len(ref_ids)
    reference = history.subset(np.sort(np.random.default_rng(cfg["eval_ref_seed"]).choice(
        len(history), ref_count, replace=False)))
    np.testing.assert_array_equal(reference.ids, ref_ids)
    score_dir = destination(SCORES) / code
    with np.load(score_dir / "scores.npz", allow_pickle=False) as archive:
        count = len(rows) // 100
        old = ranked_prefix(archive["scores"][3, rows], count)
    rng = np.random.default_rng(0)
    neutral = rng.choice(len(rows), count, replace=False)
    sampled = rng.integers(count, size=cfg["batch_size"])
    top = load_selection(score_dir / "point500-max-cos.npz", source, 14318)
    random = load_selection(destination(RANDOM_INDICES) / "uniform-seed-0.npz", source, 14318)
    _, engine = checkpoint_model(cfg, 500)
    parameters = [p for p in engine.model.parameters() if p.requires_grad]
    baseline = None
    base_file = dest / "initial-gradients.pt"
    if base_file.is_file():
        baseline = torch.load(base_file, map_location="cuda", weights_only=True)
    for step in DRIFT_STEPS:
        target = dest / f"step-{step:04d}.json"
        if target.is_file():
            continue
        with stage(logger, f"step-{step}"):
            if step:
                load_weights(engine, anchor, code, step)
            current = drift_vectors(engine, parameters, top, random, history, cfg)
            if step == 0:
                baseline = current
                tmp = base_file.with_suffix(".partial")
                torch.save(baseline, tmp)
                tmp.replace(base_file)
            if baseline is None:
                raise ValueError("Missing initial gradient baseline")
            result = dict(
                task=code, anchor=anchor, step=step,
                drift_from_origin={k: relation(v, baseline[k]) for k, v in current.items()},
                contemporaneous={k: relation(current[k], current["reference"]) for k in ("top", "random")},
            )
            if step in TRIAL_STEPS:
                live = old
                if step:
                    if anchor == "random":
                        path = destination(f"{BATCH}/random-bank-{step}") / "subpool.npz"
                        bits = candidate_sketch(path, engine, cfg, source, rows)
                    else:
                        bits = sketch(gradient_probe(engine, cfg), source, rows,
                                      cfg["gradient_batch"])["sketches_bf16"]
                    live = relevant(bits, gradient_probe(engine, cfg), history, cfg, count)
                result["subpool_top_common"] = int(np.intersect1d(old, live).size)
                trial_rows = {k: rows[v[sampled]]
                              for k, v in (("old", old), ("live", live), ("random", neutral))}
                full_sample = np.random.default_rng(0).integers(len(top), size=cfg["batch_size"])
                for label, path in (("full-top", score_dir / "point500-max-cos.npz"),
                                    ("full-random", destination(RANDOM_INDICES) / "uniform-seed-0.npz")):
                    with np.load(path, allow_pickle=False) as selected:
                        trial_rows[label] = selected["rows"][full_sample]
                trials = one_step(engine, parameters, source, trial_rows, reference, cfg)
                result["full_pool_audit"] = {k: v for k, v in trials.items() if k.startswith("full-")}
                result["trials"] = {k: v for k, v in trials.items() if not k.startswith("full-")}
            write_json(target, result)
    complete(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=range(1, 33))
    parser.add_argument("--anchor", choices=("top", "random"))
    parser.add_argument("--random-bank", type=int, choices=TRIAL_STEPS[1:])
    args = parser.parse_args()
    if ((args.random_bank is None and (args.task is None or args.anchor is None))
            or (args.random_bank is not None and (args.task is not None or args.anchor is not None))):
        parser.error("Specify --random-bank or both --task and --anchor")
    started = time.monotonic()
    torch.set_num_threads(1)
    cfg = configuration()
    suffix = f"random-bank-{args.random_bank}" if args.random_bank else f"{args.anchor}-{args.task:02d}"
    dest = destination(f"{BATCH}/{suffix}")
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(f"gbds1225-rq2-2-{suffix}", PROJECT, f"rq2-2-{suffix}", "setup",
                              script_stage_format=True)
    if (dest / ".complete").is_file():
        return
    logger.info("stage=config cell=%s trial_steps=%s drift_steps=%s seed=0", suffix, TRIAL_STEPS, DRIFT_STEPS)
    if args.random_bank:
        with stage(logger, "source-sketch"):
            source, _, _ = source_data(cfg)
            _, engine = checkpoint_model(cfg, 500)
            load_weights(engine, "random", "01", args.random_bank)
            candidate_sketch(dest / "subpool.npz", engine, cfg, source, subpool(source))
            complete(dest)
    else:
        run_task(cfg, args.task, args.anchor, dest, logger)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
