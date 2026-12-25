"""Select the P0 external budget with exact same-trajectory overlap suppression."""

import argparse
import csv
import json
import time

import numpy as np
import torch

from common import ASSETS, BASELINE, EXPERIMENT, ROOT, complete, output_path, project_path, task_data, write_json
from run import format_duration, read_source, replace_or_check_json, stage
from run_p0_rr_cosine_overlap import BUDGET, OUTPUT as AUDIT, load_source, overlap, stats, timestamp
from run_route_a import ALIGN, baseline_selection, cached_selection, history_directions, logger_for, task_dir, write_csv
from scoring import ranked_prefix

BATCH = "p0-temporal-nms-rr"
OUTPUT = output_path(EXPERIMENT, ROOT / "outputs" / EXPERIMENT / BATCH)
SELECTIONS = OUTPUT / "selections"
TILE = 64
PREFIX = 1024


def overlap_bounds(source):
    trajectories, starts = source.ids.T
    positions = source.offsets[trajectories] + starts
    gaps = np.diff(positions)
    if np.any(gaps <= 0) or np.any(gaps[trajectories[1:] != trajectories[:-1]] < source.width):
        raise ValueError("Source rows are not sorted with disjoint trajectory coordinates")
    left = np.searchsorted(positions, positions - source.width, side="right")
    right = np.searchsorted(positions, positions + source.width, side="left")
    return left, right


def rank_rows(scores, limit):
    limit = min(limit, scores.shape[1])
    k = min(limit + 1, scores.shape[1])
    values, ids = scores.topk(k, dim=1)
    values, ids = values.cpu().numpy(), ids.cpu().numpy()
    result = np.full((len(values), limit), -1, dtype=np.int32)
    for index, (row, candidates) in enumerate(zip(values, ids)):
        finite = np.isfinite(row[:limit])
        count = int(finite.sum())
        if count == limit and k > limit and row[limit - 1] == row[limit]:
            result[index] = ranked_prefix(scores[index].cpu().numpy(), limit)
        else:
            row, candidates = row[:count], candidates[:count]
            result[index, :count] = candidates[np.lexsort((candidates, -row))]
    return result


def choose_rr(rankings, available, left, right, budget, replenish):
    cursors = np.zeros(len(rankings), dtype=np.int64)
    chosen = np.empty(budget, dtype=np.int64)
    refills = 0
    for step in range(budget):
        expert = step % len(rankings)
        ranks = rankings[expert]
        cursor = cursors[expert]
        while cursor < len(ranks) and ranks[cursor] >= 0 and not available[ranks[cursor]]:
            cursor += 1
        if cursor == len(ranks) or ranks[cursor] < 0:
            ranks = replenish(expert, available)
            rankings[expert] = ranks
            refills += 1
            cursor = 0
        row = ranks[cursor]
        if row < 0 or not available[row]:
            raise ValueError(f"Could not fill the NMS-RR budget; selected {step}/{budget}")
        chosen[step] = row
        cursors[expert] = cursor + 1
        available[left[row]:right[row]] = False
    return chosen, refills


def select(matrix, refs, valid, left, right):
    mask = torch.as_tensor(valid, device=matrix.device)
    ranks = np.empty((len(refs), min(PREFIX, len(matrix))), dtype=np.int32)
    for start in range(0, len(refs), TILE):
        scores = refs[start:start + TILE] @ matrix.T
        scores.masked_fill_(~mask, -torch.inf)
        ranks[start:start + len(scores)] = rank_rows(scores, PREFIX)

    def replenish(expert, available):
        # Use the same GEMM tile as the initial ranking, including on refill.
        start = expert // TILE * TILE
        scores = (refs[start:start + TILE] @ matrix.T)[expert - start:expert - start + 1]
        scores.masked_fill_(~torch.as_tensor(available, device=matrix.device), -torch.inf)
        return rank_rows(scores, PREFIX)[0]

    return choose_rr(ranks, valid.copy(), left, right, BUDGET, replenish)


def score_selected(matrix, refs, chosen):
    maxima, assigned = [], []
    for start in range(0, len(chosen), 512):
        rows = torch.as_tensor(chosen[start:start + 512], device=matrix.device)
        scores = (matrix[rows] @ refs.T).clamp_(-1, 1)
        turns = torch.arange(len(rows), device=matrix.device)
        maxima.append(scores.amax(dim=1).cpu().numpy())
        assigned.append(scores[turns, (turns + start) % len(refs)].cpu().numpy())
    return np.concatenate(maxima), np.concatenate(assigned)


def run(config, items, logger):
    if (SELECTIONS / ".complete").is_file():
        return
    SELECTIONS.mkdir(parents=True, exist_ok=True)
    if not (AUDIT / ".complete").is_file():
        raise ValueError("The P0 overlap audit is incomplete")
    source, audit = read_source(project_path(config["source"]), config)
    if (len(items) != 32 or len(source) != 1430533 or source.width != 1088
            or config["source_stride"] != 128 or config["projection_dimension"] != 4096
            or config["projection_seed"] != 0
            or audit != json.loads((ASSETS / "data.json").read_text())["source"]):
        raise ValueError("Unexpected frozen source geometry or tasks")
    with (ALIGN / "by_task.csv").open() as stream:
        align = {row["task"]: row for row in csv.DictReader(stream)}
    with (AUDIT / "by_task.csv").open() as stream:
        controls = list(csv.DictReader(stream))
    replace_or_check_json(SELECTIONS / "protocol.json", dict(
        config=config, tasks=[item["id"] for item in items], budget=BUDGET, width=source.width,
        score="signed_cosine", tie_break="ascending_source_row", prefix=PREFIX, reference_tile=TILE))
    left, right = overlap_bounds(source)
    with stage(logger, "load-frozen-gradients"):
        matrix, valid = load_source(source, config, logger)
    started = time.monotonic()
    records = []
    for index, item in enumerate(items, start=1):
        logger.info("stage=select task=%s index=%d/%d", item["id"], index, len(items))
        dest = SELECTIONS / task_dir(item).name
        dest.mkdir(exist_ok=True)
        if not (dest / ".complete").is_file():
            history, _, _, _ = task_data(item, config, history_only=True)
            reference, ref_ids = history_directions(item, history, config, align)
            refs = torch.from_numpy(reference).to(matrix.device)
            chosen, refills = select(matrix, refs, valid, left, right)
            ids = source.ids[chosen]
            composition, _, conflicting = overlap(ids, config["source_stride"], source.width)
            if len(chosen) != BUDGET or conflicting.any() or not valid[chosen].all():
                raise ValueError(f"Invalid selected windows: {item['id']}")
            nearest, assigned = score_selected(matrix, refs, chosen)
            original = cached_selection(baseline_selection(item), source, 1)
            np.save(dest / "selected.npy", chosen, allow_pickle=False)
            np.save(dest / "source_window_ids.npy", ids, allow_pickle=False)
            np.savez_compressed(dest / "cosines.npz", reference_ids=ref_ids, maximum=nearest, assigned=assigned)
            write_json(dest / "summary.json", dict(
                task=item["id"], windows=len(chosen), references=len(refs), rank_refills=refills,
                original_rr_intersection=len(np.intersect1d(original, chosen)), **composition,
                **stats("max_cosine", nearest), **stats("assigned_cosine", assigned)))
            complete(dest)
        record = json.loads((dest / "summary.json").read_text())
        for arm in ("rr", "random"):
            group = [row for row in controls if row["task"] == item["id"] and row["arm"] == arm]
            if len(group) != (1 if arm == "rr" else 3):
                raise ValueError(f"Incomplete prior audit summary: {item['id']}/{arm}")
            for key in ("trajectories", "max_cosine_p50", "adjacent_fraction", "overlapping_fraction", "top10_fraction"):
                record[f"{arm}_{key}"] = float(np.mean([float(row[key]) for row in group]))
            if arm == "rr":
                record["rr_assigned_cosine_p50"] = float(group[0]["assigned_cosine_p50"])
        records.append(record)
        eta = (time.monotonic() - started) * (len(items) - index) / index
        logger.info("stage=select task=%s progress=%d/%d refills=%d eta=%s",
                    item["id"], index, len(items), record["rank_refills"], format_duration(eta))
    write_csv(SELECTIONS / "by_task.csv", records)
    keys = ("trajectories", "max_cosine_p50", "assigned_cosine_p50", "max_cosine_ge05",
            "max_cosine_ge08", "top10_fraction", "rr_trajectories", "rr_max_cosine_p50",
            "rr_assigned_cosine_p50", "random_trajectories", "random_max_cosine_p50",
            "original_rr_intersection", "adjacent_fraction", "overlapping_fraction")
    write_json(SELECTIONS / "summary.json", dict(
        tasks=len(records), budget=BUDGET, finished_at=timestamp(),
        **{key: float(np.mean([row[key] for row in records])) for key in keys},
        trajectories_increased=sum(1 for row in records if row["trajectories"] > row["rr_trajectories"]),
        trajectories_min=min(row["trajectories"] for row in records),
        trajectories_max=max(row["trajectories"] for row in records),
        task_p50_above_random=sum(1 for row in records if row["max_cosine_p50"] > row["random_max_cosine_p50"])))
    complete(SELECTIONS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = logger_for("p0-temporal-nms-rr-select", args.heartbeat_seconds, BATCH)
    started = time.monotonic()
    manifest = json.loads((BASELINE / "run.json").read_text())
    logger.info("stage=config output=%s budget=%d tasks=%d prefix=%d", SELECTIONS, BUDGET,
                len(manifest["tasks"]), PREFIX)
    with stage(logger, "select-nonoverlapping-rr"):
        run(manifest["config"], manifest["tasks"], logger)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), SELECTIONS)


if __name__ == "__main__":
    main()
