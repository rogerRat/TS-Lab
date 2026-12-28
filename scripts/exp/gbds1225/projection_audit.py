"""Compare full FP32 LoRA gradients with 4096-dimensional storage on 20k windows."""
import argparse
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn.functional import normalize

from chronos_audit import gradient_probe, model
from preflight import BATCH as DATA_BATCH, PROJECT, configuration, destination, save_indices, source_data
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from model_protocol import MOIRAI_PROJECTION, add_model_argument, config_for
from scripts.tools.exp_runtime.run import complete, stage, write_json
from scripts.tools.exp_runtime.scoring import ranked_prefix


BATCH = "gbds1225-check1/chronos-projection-20k-v1"


def full_and_projected(probe, windows):
    """Capture the same native-loss derivatives used by the CountSketch pass."""
    full = torch.zeros(len(windows), probe.projector.total_parameters,
                       device=probe.device, dtype=torch.float32)
    offsets = np.cumsum([0] + probe.projector.sizes)
    stop = 0
    last = -1
    width = 0

    def capture(index, gradient):
        nonlocal stop, last, width
        if index <= last:
            stop += width
        last = index
        width = len(gradient)
        full[stop:stop + width, offsets[index]:offsets[index + 1]] = gradient
        return gradient

    losses, projection = probe._batched_gradient_sketch(windows, project_gradient=capture)
    if stop + width != len(windows) or not np.isfinite(losses).all():
        raise ValueError("Incomplete native gradient capture")
    return losses, full, torch.from_numpy(projection).to(probe.device)


def comparison(reference, alternative):
    valid = np.isfinite(reference) & np.isfinite(alternative)
    baseline, projected = reference[valid], alternative[valid]
    if len(baseline) < 100:
        raise ValueError("Too few comparable gradient rows")
    k = len(baseline) // 100
    true_top = ranked_prefix(baseline, k)
    approx_top = ranked_prefix(projected, k)
    return dict(spearman=float(spearmanr(baseline, projected).statistic),
                top_fraction=float(np.intersect1d(true_top, approx_top).size / k),
                mean_abs_cosine_error=float(np.abs(baseline - projected).mean()),
                candidates=len(baseline), top_count=k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_argument(parser)
    args = parser.parse_args()
    cfg = config_for(args.model)
    scoring_batch = BATCH if args.model == "chronos" else MOIRAI_PROJECTION
    dest = destination(scoring_batch)
    logger = configure_logger("gbds1225-projection-audit", PROJECT, scoring_batch.split("/")[-1],
                              "config", script_stage_format=True)
    started = time.monotonic()
    logger.info("stage=config output=%s checkpoint=0 fp32_dim=full projected_dim=%d source_rows=20000",
                dest, cfg["projection_dimension"])
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".complete").is_file():
        logger.info("stage=summary existing_output=%s", dest)
        return
    preflight = destination(DATA_BATCH)
    if not (preflight / ".complete").is_file():
        raise ValueError("Complete the data audit first")
    torch.backends.cuda.matmul.allow_tf32 = False
    with stage(logger, "reference-anchors"):
        _, engine = model(cfg, dtype=torch.float32)
        probe = gradient_probe(engine, cfg)
        candidates, _, _ = source_data(cfg)
        with np.load(preflight / "subpool_20k.npz", allow_pickle=False) as file:
            rows = file["rows"]
            np.testing.assert_array_equal(candidates.ids[rows], file["ids"])
        references, anchors = [], []
        with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as file:
            for i, item in enumerate(cfg["task_definitions"], 1):
                history, _, _, _ = read_task(item["definition"], cfg, history_only=True)
                identifier = file[f"{i:02d}_ref"][0]
                match = np.flatnonzero((history.ids == identifier).all(axis=1))
                if len(match) != 1:
                    raise ValueError("Reference anchor identity changed")
                references.append(history[match[0]])
                anchors.append([i, *identifier])
        refs = np.array(references)
        gradient_parts = [full_and_projected(probe, chunk) for chunk in np.array_split(refs, 4)]
        full_ref = torch.cat([item[1] for item in gradient_parts])
        sketch_ref = torch.cat([item[2] for item in gradient_parts])
        for gradient in (full_ref, sketch_ref):
            if (torch.linalg.vector_norm(gradient, dim=1) == 0).any():
                raise ValueError("A reference gradient is zero")
        raw_loss, raw = probe.raw_gradient(refs[0])
        flat = torch.cat([part.flatten().float() for part in raw])
        torch.testing.assert_close(full_ref[0], flat, rtol=0.02, atol=2e-5)
        np.testing.assert_allclose(gradient_parts[0][0][0], raw_loss, rtol=1e-4, atol=1e-5)
        self_dot = float(torch.dot(full_ref[0], flat))
        descent_dot = float(torch.dot(full_ref[0], -cfg["learning_rate"] * flat))
        if self_dot <= 0 or descent_dot >= 0:
            raise ValueError("Invalid self-gradient or SGD update sign")
        reference_banks = [normalize(g) for g in
                           (full_ref, sketch_ref, sketch_ref.bfloat16().float())]
    matrices = np.empty((3, len(rows), len(refs)), dtype=np.float32)
    with stage(logger, "candidate-gradients"):
        probe_start = time.monotonic()
        for first in range(0, len(rows), cfg["gradient_batch"]):
            end = min(first + cfg["gradient_batch"], len(rows))
            _, full, projected = full_and_projected(probe, candidates[rows[first:end]])
            valid = torch.linalg.vector_norm(full, dim=1) > 0
            representations = (full, projected, projected.bfloat16().float())
            for i, (vec, ref) in enumerate(zip(representations, reference_banks, strict=True)):
                scores = normalize(vec) @ ref.T
                scores[~(valid & (torch.linalg.vector_norm(vec, dim=1) > 0))] = torch.nan
                matrices[i, first:end] = scores.cpu().numpy()
            if end == len(rows) or end % 256 == 0:
                logger.info("stage=projection progress=%d/%d eta=%s", end, len(rows),
                            format_duration((time.monotonic() - probe_start) * (len(rows) - end) / end))
    with stage(logger, "ranking"):
        results = {}
        for idx, label in ((1, "countsketch_fp32"), (2, "countsketch_bf16_storage")):
            per_task = {f"{i:02d}": comparison(matrices[0, :, i - 1], matrices[idx, :, i - 1])
                        for i in range(1, len(refs) + 1)}
            results[label] = dict(
                per_task=per_task,
                mean_task_spearman=float(np.mean([m["spearman"] for m in per_task.values()])),
                mean_task_top_fraction=float(np.mean([m["top_fraction"] for m in per_task.values()])))
        save_indices(dest / "score_pairs.npz", candidates=candidates.ids[rows],
                     references=np.asarray(anchors), full=matrices[0],
                     projected_fp32=matrices[1], projected_bf16=matrices[2])
        write_json(dest / "grad_proj_audit.json", dict(
            batch=scoring_batch, model_revision=cfg["model_revision"], checkpoint=0,
            full_parameters=probe.projector.total_parameters, projection_dimension=cfg["projection_dimension"],
            reference_scope="One fixed ref evaluation anchor per task", seed=cfg["projection_seed"],
            source_rows=len(rows), sgd_update_dot=descent_dot, self_dot=self_dot,
            comparisons=results, elapsed_seconds=time.monotonic() - started))
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
