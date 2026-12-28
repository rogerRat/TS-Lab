"""Replay within-task window cosine distributions from frozen gradient caches."""
import argparse
import json
import time

import numpy as np
import torch

from alignment_report import BATCH as REPORT, csv_write
from configs.logger import configure_logger, format_duration
from gradient_cache import BATCH as CACHE
from preflight import PROJECT, configuration, destination
from scripts.tools.exp_runtime.run import complete, stage, write_json


BATCH = "gbds1225-rq3-1/chronos-window-alignment-v1"
TILE = 1024
BINS = 2000


def load(code, domain):
    keys, vectors = [], []
    for point in (100, 500):
        path = destination(CACHE) / f"ckpt-{point}" / domain / f"{code}.npz"
        with np.load(path, allow_pickle=False) as data:
            keys.append(data["ids"])
            vectors.append(torch.from_numpy(data["sketches_bf16"]).view(torch.bfloat16)
                           .to(device="cuda", dtype=torch.float32))
    np.testing.assert_array_equal(*keys)
    norms = [torch.linalg.vector_norm(values, dim=1) for values in vectors]
    return torch.from_numpy(keys[0]).cuda(), vectors, norms


def pair_hist(left, right, same, interval):
    ids_a, a, norm_a = left
    ids_b, b, norm_b = right
    counts = torch.zeros((2, BINS), device="cuda", dtype=torch.int64)
    for i in range(0, len(ids_a), TILE):
        sa = slice(i, i + TILE)
        u = ids_a[sa]
        for j in range(i if same else 0, len(ids_b), TILE):
            sb = slice(j, j + TILE)
            v = ids_b[sb]
            eligible = torch.ones((len(u), len(v)), dtype=torch.bool, device="cuda")
            pair_score = torch.zeros_like(eligible, dtype=torch.float32)
            for x, y, nx, ny in zip(a, b, norm_a, norm_b, strict=True):
                dot = x[sa] @ y[sb].T
                dot /= nx[sa, None].clamp_min(1e-30)
                dot /= ny[None, sb].clamp_min(1e-30)
                pair_score += dot.clamp_(-1, 1) * .5
                eligible &= (nx[sa, None] > 0) & (ny[None, sb] > 0)
            if same and i == j:
                eligible = eligible.triu(diagonal=1)
            overlap = (u[:, 0, None] == v[None, :, 0]) & (
                (u[:, 1, None] - v[None, :, 1]).abs() < interval)
            for group, mask in enumerate((eligible, eligible & ~overlap)):
                counts[group] += torch.histc(pair_score[mask], bins=BINS, min=-1, max=1).long()
    return counts.cpu().numpy()


def statistics(hist):
    n = int(hist.sum())
    if not n:
        return dict(n=0, median=None, p95=None, histogram=hist.reshape(40, -1).sum(1).tolist())
    acc = hist.cumsum()
    quantiles = {name: float(-1 + (np.searchsorted(acc, p * n) + .5) * (2 / BINS))
                 for name, p in (("median", .5), ("p95", .95))}
    return dict(n=n, **quantiles, histogram=hist.reshape(40, -1).sum(1).tolist(),
                fine_histogram=hist.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=range(1, 33))
    args = parser.parse_args()
    root = destination(BATCH)
    root.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("alignment-geometry", PROJECT, "alignment-geometry", "setup",
                              script_stage_format=True)
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = configuration()
    interval = cfg["context"] + cfg["horizon"]
    report = json.loads((destination(REPORT) / "report.json").read_text())["tasks"]
    tasks = [args.task] if args.task else list(range(1, 33))
    logger.info("stage=config tasks=%d interval=%d bins=%d output=%s", len(tasks), interval, BINS, root)
    for task in tasks:
        code = f"{task:02d}"
        output = root / code
        if (output / ".complete").is_file():
            continue
        output.mkdir(parents=True, exist_ok=True)
        with stage(logger, f"pairs-{code}"):
            history, test = load(code, "history"), load(code, "test")
            cross = pair_hist(history, test, False, interval)
            internal = cross + pair_hist(history, history, True, interval) + pair_hist(test, test, True, interval)
            results = {f"{key}-{suffix}": statistics(vector)
                       for key, counts in (("within-task", internal), ("history-test", cross))
                       for suffix, vector in zip(("all", "nonoverlap"), counts, strict=True)}
            for method in ("max-cos", "linear-cos"):
                results[f"external-top-{method}"] = report[code][method]["top"]
            write_json(output / "geometry.json", results)
            complete(output)
        logger.info("stage=progress task=%s elapsed=%s", code, format_duration(time.monotonic() - start))
    if all((root / f"{i:02d}" / ".complete").is_file() for i in range(1, 33)):
        rows = []
        for task in range(1, 33):
            values = json.loads((root / f"{task:02d}" / "geometry.json").read_text())
            for group, item in values.items():
                for i, count in enumerate(item["histogram"]):
                    rows.append(dict(task=task, group=group, n=item["n"], median=item["median"],
                                     p95=item["p95"], left=round(-1 + i*.05, 2),
                                     right=round(-1 + (i+1)*.05, 2), count=count))
        csv_write(root / "histogram.csv", rows)
        complete(root)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic()-start), root)


if __name__ == "__main__":
    main()
