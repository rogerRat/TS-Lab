"""Build exact-pair histograms for the frozen RQ3.1 aggregation matrix."""
from itertools import combinations, combinations_with_replacement
import json
import time

import numpy as np
import torch

from alignment_geometry import BATCH as WINDOW_AUDIT, BINS, load, statistics
from alignment_report import csv_write
from configs.logger import configure_logger, format_duration
from preflight import PROJECT, configuration, destination
from reference_stability import BLOCKS
from scripts.tools.exp_runtime.run import complete, stage, write_json
from task_domains import PATH


BATCH = "gbds1225-rq3-1/chronos-aggregation-matrix-v1"
TILE = 2048
LEVELS = ("window", *(f"block-{size}" for size in BLOCKS), "trajectory", "task")


def normalized(ids, values, ends):
    norms = [torch.linalg.vector_norm(vector, dim=1) for vector in values]
    valid = (norms[0] > 0) & (norms[1] > 0)
    unit = [vector / norm.clamp_min(1e-30)[:, None] for vector, norm in zip(values, norms, strict=True)]
    return ids, ends, unit, valid


def aggregate(ids, values, width):
    data = ids.cpu().numpy()
    order = np.lexsort((data[:, 1], data[:, 0]))
    boundaries = np.r_[0, np.flatnonzero(np.diff(data[order, 0])) + 1, len(order)]
    tracks = [order[a:b] for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)]
    output = {"window": normalized(ids, values, ids[:, 1] + width)}
    for label, groups in [
        *((f"block-{size}", [track[i:i + size] for track in tracks for i in range(0, len(track), size)])
          for size in BLOCKS),
        ("trajectory", tracks), ("task", [order]),
    ]:
        members = torch.from_numpy(np.concatenate(groups)).cuda()
        lengths = torch.tensor([len(group) for group in groups], device="cuda")
        means = [torch.segment_reduce(vector[members], "mean", lengths=lengths) for vector in values]
        first = torch.from_numpy(np.array([group[0] for group in groups])).cuda()
        last = torch.from_numpy(np.array([group[-1] for group in groups])).cuda()
        output[label] = normalized(ids[first], means, ids[last, 1] + width)
    return output


def window_pair_hist(left, right, *, symmetric=False, remove_overlap=False):
    a_ids, a_end, a_unit, a_valid = left
    b_ids, b_end, b_unit, b_valid = right
    hist = torch.zeros(BINS, device="cuda", dtype=torch.long)
    for i in range(0, len(a_ids), TILE):
        a = slice(i, i + TILE)
        for j in range(i if symmetric else 0, len(b_ids), TILE):
            b = slice(j, j + TILE)
            sim = (a_unit[0][a] @ b_unit[0][b].T).clamp_(-1, 1)
            sim += (a_unit[1][a] @ b_unit[1][b].T).clamp_(-1, 1)
            sim *= .5
            valid = a_valid[a, None] & b_valid[None, b]
            if symmetric and i == j:
                valid = valid.triu(diagonal=1)
            if remove_overlap:
                overlap = ((a_ids[a, 0, None] == b_ids[None, b, 0])
                           & (a_ids[a, 1, None] < b_end[None, b])
                           & (b_ids[None, b, 1] < a_end[a, None]))
                valid &= ~overlap
            hist += torch.histc(sim[valid], bins=BINS, min=-1, max=1).long()
    return hist.cpu().numpy()


def join(a, b):
    return (torch.cat([a[0], b[0]]), torch.cat([a[1], b[1]]),
            [torch.cat(p) for p in zip(a[2], b[2], strict=True)], torch.cat([a[3], b[3]]))


def task_banks(code, width):
    hist, test = [load(code, domain) for domain in ("history", "test")]
    left = aggregate(hist[0], hist[1], width)
    right = aggregate(test[0], test[1], width)
    merged_ids = torch.cat([hist[0], test[0]])
    merged_raw = [torch.cat(pair) for pair in zip(hist[1], test[1], strict=True)]
    merged = {
        level: join(left[level], right[level])
        for level in LEVELS if level not in ("trajectory", "task")
    }
    order = np.lexsort((merged_ids[:, 1].cpu().numpy(), merged_ids[:, 0].cpu().numpy()))
    ordered = torch.from_numpy(order).cuda()
    sorted_ids = merged_ids[ordered]
    first = torch.cat([torch.zeros(1, device="cuda", dtype=torch.long),
                       torch.nonzero(torch.diff(sorted_ids[:, 0]), as_tuple=True)[0] + 1])
    lengths = torch.diff(torch.cat([first, first.new_tensor([len(ordered)])]))
    last = first + lengths - 1
    merged["trajectory"] = normalized(
        sorted_ids[first], [torch.segment_reduce(v[ordered], "mean", lengths=lengths) for v in merged_raw],
        sorted_ids[last, 1] + width)
    merged["task"] = normalized(merged_ids[:1], [v.mean(0, keepdim=True) for v in merged_raw],
                                merged_ids[:1, 1] + width)
    return left, right, merged


def pair_rows(left_code, right_code, fine, banks):
    first = banks[left_code]
    second = banks[right_code]
    if left_code != right_code:
        relation = "same-domain" if fine[left_code] == fine[right_code] else "cross-domain"
        for level in LEVELS:
            yield level, relation, window_pair_hist(first[2][level], second[2][level])
        return
    existing = json.loads((destination(WINDOW_AUDIT) / left_code / "geometry.json").read_text())
    for name, relation in (("within-task-all", "within-task"),
                           ("within-task-nonoverlap", "within-task-nonoverlap"),
                           ("history-test-all", "history-test")):
        yield "window", relation, np.asarray(existing[name]["fine_histogram"], dtype=np.int64)
    for level in LEVELS[1:]:
        yield level, "history-test", window_pair_hist(first[0][level], first[1][level])
        if level != "task":
            whole = first[2][level]
            yield level, "within-task", window_pair_hist(whole, whole, symmetric=True)
            if level.startswith("block"):
                yield level, "within-task-nonoverlap", window_pair_hist(
                    whole, whole, symmetric=True, remove_overlap=True)


def main():
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    dest = destination(BATCH)
    dest.mkdir(parents=True, exist_ok=True)
    pairs_dir = dest / "pairs"
    pairs_dir.mkdir(exist_ok=True)
    logger = configure_logger("gbds1225-aggregation-matrix", PROJECT, "aggregation-matrix", "setup",
                              script_stage_format=True)
    tasks = json.loads(PATH.read_text())["tasks"]
    fine = {code: row["fine"] for code, row in tasks.items()}
    cfg = configuration()
    width = cfg["context"] + cfg["horizon"]
    pairs = list(combinations_with_replacement(fine, 2))
    logger.info("stage=config tasks=%d distinct_pairs=%d levels=%s", len(tasks),
                len(list(combinations(tasks, 2))), LEVELS)
    waiting = [(a, b) for a, b in pairs if not (pairs_dir / f"{a}-{b}.json").is_file()]
    if waiting:
        with stage(logger, "load-caches"):
            banks = {code: task_banks(code, width) for code in tasks}
        began = time.monotonic()
        for index, (a, b) in enumerate(waiting, 1):
            rows = [dict(level=level, relation=relation, counts=counts.tolist())
                    for level, relation, counts in pair_rows(a, b, fine, banks)]
            write_json(pairs_dir / f"{a}-{b}.json", rows)
            logger.info("stage=pair progress=%d/%d tasks=%s/%s eta=%s", index, len(waiting), a, b,
                        format_duration((time.monotonic() - began) * (len(waiting) - index) / index))
    with stage(logger, "aggregate"):
        histograms = {}
        per_pair = []
        for a, b in pairs:
            for row in json.loads((pairs_dir / f"{a}-{b}.json").read_text()):
                key = row["level"], row["relation"]
                counts = np.asarray(row["counts"], dtype=np.int64)
                histograms.setdefault(key, np.zeros(BINS, dtype=np.int64))[:] += counts
                item = statistics(counts)
                per_pair.append(dict(task_a=a, task_b=b, level=key[0], relation=key[1],
                                     n=item["n"], median=item["median"], p95=item["p95"]))
        matrix = []
        for (level, relation), counts in histograms.items():
            item = statistics(counts)
            for i, count in enumerate(item["histogram"]):
                matrix.append(dict(level=level, relation=relation, n=item["n"],
                                   median=item["median"], p95=item["p95"], count=count,
                                   left=round(-1 + i * .05, 2), right=round(-1 + (i + 1) * .05, 2)))
        csv_write(dest / "distribution.csv", matrix)
        csv_write(dest / "per_pair.csv", per_pair)
        complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), dest)


if __name__ == "__main__":
    main()
