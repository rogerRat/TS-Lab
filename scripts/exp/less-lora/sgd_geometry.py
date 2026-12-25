"""Measure task, time, and domain geometry of the raw reference gradients."""
from collections import defaultdict
from itertools import combinations
import time

import numpy as np
import torch

from audit import DOMAINS, draw_heatmap, pairs
from core import ARCHIVE, OPTIONS, OUT, TASKS, complete, format_duration, stage, task_data, write_json
from dense_scores import selection_path


DOMAIN = {task: name for name, codes in DOMAINS.items() for task in codes}
EDGES = np.linspace(-1, 1, 201).tolist()


def read_vectors(checkpoint, code, label, pool):
    path = OUT / f"s01-grad-cache/ckpt-{checkpoint}/{code}/{label}.npz"
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], pool.ids)
        raw = torch.from_numpy(data["sketches"]).cuda()
    norm = torch.linalg.vector_norm(raw, dim=1)
    valid = norm > 0
    if not valid.any():
        raise ValueError(f"No nonzero vectors: {path}")
    return raw[valid], raw[valid] / norm[valid, None], pool.ids[valid.cpu().numpy()]


def window_geometry(checkpoint, code, dest):
    history, test, _, _ = task_data(code)
    h, hu, hi = read_vectors(checkpoint, code, "hist", history)
    t, tu, ti = read_vectors(checkpoint, code, "tst", test)
    vectors = torch.cat((hu, tu))
    identity = np.concatenate((hi, ti))
    history_mean, test_mean = h.mean(0), t.mean(0)
    centroid = torch.nn.functional.normalize((h.sum(0) + t.sum(0))[None, :])[0]
    row = dict(task=code, valid_hist=len(hi), valid_tst=len(ti),
               hist_to_tst_pair_mean=float(hu.mean(0) @ tu.mean(0)),
               hist_to_tst_mean_gradient_cosine=float(torch.nn.functional.cosine_similarity(
                   history_mean, test_mean, dim=0)),
               all_pairs=pairs(vectors, identity, history.width, dest, nonoverlap=False),
               disjoint_pairs=pairs(vectors, identity, history.width, dest, nonoverlap=True))
    return row, vectors.cpu(), centroid, dict(hist=hu.mean(0), tst=tu.mean(0))


def histogram(left, right):
    counts = torch.zeros(len(EDGES) - 1, device="cuda", dtype=torch.int64)
    for block in left.split(512):
        for other in right.split(8192):
            cosine = (block @ other.T).clamp_(-1, 1)
            counts += torch.histc(cosine, bins=len(counts), min=-1, max=1).to(torch.int64)
    return counts.cpu().numpy()


def domain_reports(records):
    matrices = [{name: {} for name in DOMAINS} for _ in range(2)]
    for by_windows, matrix in zip((True, False), matrices):
        groups = defaultdict(list)
        for row in records:
            key = tuple(sorted((DOMAIN[row["left"]], DOMAIN[row["right"]])))
            groups[key].append(row)

        def summarize(rows):
            key = "window_pairs" if by_windows else "task_pairs"
            metric = "window_cosine" if by_windows else "mean_gradient_cosine"
            weights = [row["window_pairs"] if by_windows else 1 for row in rows]
            return {key: sum(weights), "mean": float(
                np.average([row[metric] for row in rows], weights=weights)) if weights else None}

        for a in DOMAINS:
            for b in DOMAINS:
                matrix[a][b] = summarize(groups[tuple(sorted((a, b)))])
        same = [row for row in records if DOMAIN[row["left"]] == DOMAIN[row["right"]]]
        other = [row for row in records if DOMAIN[row["left"]] != DOMAIN[row["right"]]]
        yield dict(matrix=matrix, domains=list(DOMAINS), within=summarize(same),
                   between=summarize(other))


def run_geometry(checkpoints, logger):
    dest = OUT / "s01-grad-audit"
    dest.mkdir(exist_ok=True)
    if (dest / ".complete").exists():
        return
    codes = list(TASKS)
    reports = []
    for checkpoint in checkpoints:
        output = dest / f"ckpt-{checkpoint}.json"
        if output.is_file():
            from core import json
            reports.append(json.loads(output.read_text()))
            continue
        tasks, vectors, centroids, source_means = [], {}, {}, {}
        for code in codes:
            with stage(logger, f"sgd-geometry/{checkpoint}/{code}"):
                row, vectors[code], centroids[code], source_means[code] = window_geometry(
                    checkpoint, code, dest)
                tasks.append(row)
        records = []
        started = time.monotonic()
        total = len(codes) * (len(codes) - 1) // 2
        for i, a in enumerate(codes):
            left = vectors[a].cuda()
            left_mean = left.mean(0)
            for b in codes[i+1:]:
                right = vectors[b].cuda()
                counts = histogram(left, right)
                if counts.sum() != len(left) * len(right):
                    raise ValueError(f"Cross-task histogram dropped pairs: {a}/{b}")
                row = dict(left=a, right=b, window_pairs=int(counts.sum()),
                           window_cosine=float(left_mean @ right.mean(0)),
                           mean_gradient_cosine=float(centroids[a] @ centroids[b]),
                           hist_unit_mean_cosine=float(torch.nn.functional.cosine_similarity(
                               source_means[a]["hist"], source_means[b]["hist"], dim=0)),
                           tst_unit_mean_cosine=float(torch.nn.functional.cosine_similarity(
                               source_means[a]["tst"], source_means[b]["tst"], dim=0)),
                           histogram=counts.tolist())
                records.append(row)
                del right
            done = len(records)
            elapsed = time.monotonic() - started
            logger.info("stage=cross-task-geometry checkpoint=%d pairs=%d/%d eta=%s",
                        checkpoint, done, total, format_duration(elapsed * (total-done) / done))
        domains_window, domains_mean = domain_reports(records)
        draw_heatmap(domains_window, dest / f"ckpt-{checkpoint}-window-domains.png")
        draw_heatmap(domains_mean, dest / f"ckpt-{checkpoint}-mean-domains.png")
        counts = np.sum([row["histogram"] for row in records], axis=0, dtype=np.int64)
        result = dict(checkpoint=checkpoint, tasks=tasks, cross_task=records,
                      window_histogram=dict(edges=EDGES, counts=counts.tolist()),
                      mean_window_cosine=float(np.average([row["window_cosine"] for row in records],
                                                          weights=[row["window_pairs"] for row in records])),
                      mean_gradient_cosine=float(np.mean([row["mean_gradient_cosine"] for row in records])),
                      domains_window=domains_window, domains_mean=domains_mean)
        write_json(output, result)
        reports.append(result)
    # The pooled histogram and per-checkpoint means retain the window-pair counts.
    aggregate_pairs = []
    for pair in zip(*(report["cross_task"] for report in reports)):
        weights = [row["window_pairs"] for row in pair]
        aggregate_pairs.append(dict(left=pair[0]["left"], right=pair[0]["right"], window_pairs=sum(weights),
                                    window_cosine=float(np.average([r["window_cosine"] for r in pair],
                                                                  weights=weights)),
                                    mean_gradient_cosine=float(np.mean([r["mean_gradient_cosine"] for r in pair]))))
    window, mean = domain_reports(aggregate_pairs)
    draw_heatmap(window, dest / "pooled-window-domains.png")
    draw_heatmap(mean, dest / "pooled-mean-domains.png")
    write_json(dest / "checkpoint-summary.json", dict(
        checkpoints=list(checkpoints), domains_window=window, domains_mean=mean,
        pooled_histogram=dict(edges=EDGES, counts=np.sum(
            [report["window_histogram"]["counts"] for report in reports], axis=0).tolist()),
        within_task=[dict(task=code, per_checkpoint=[report["tasks"][i] for report in reports],
                          mean_of_checkpoint_hist_to_tst_pair_cosines=float(np.mean(
                              [report["tasks"][i]["hist_to_tst_pair_mean"] for report in reports])),
                          mean_of_checkpoint_hist_to_tst_centroid_cosines=float(np.mean(
                              [report["tasks"][i]["hist_to_tst_mean_gradient_cosine"] for report in reports])))
                     for i, code in enumerate(codes)],
        cross_task=aggregate_pairs,
        mean_gradient_cosine=float(np.mean([row["mean_gradient_cosine"] for row in aggregate_pairs])),
        mean_window_cosine=float(np.average([row["window_cosine"] for row in aggregate_pairs],
                                            weights=[row["window_pairs"] for row in aggregate_pairs]))))
    complete(dest)


def selection_overlap(root, name):
    lists = {}
    for code in TASKS:
        path = selection_path(root, code, name) / "rows.npz"
        with np.load(path, allow_pickle=False) as data:
            rows = set(map(int, data["rows"]))
        if len(rows) != OPTIONS["budget"]:
            raise ValueError(f"Selection budget mismatch: {path}")
        lists[code] = rows
    pairs = [dict(left=a, right=b, overlap=len(lists[a] & lists[b]) / OPTIONS["budget"])
             for a, b in combinations(lists, 2)]
    return dict(mean_overlap=float(np.mean([row["overlap"] for row in pairs])),
                all_tasks_intersection=len(set.intersection(*lists.values())), pairs=pairs)


def compare_selections():
    names = [f"{reference}-{selector}-cos" for reference in ("hist", "tst")
             for selector in ("linear", "rr")]
    write_json(OUT / "s01-grad-audit/selection-overlap.json",
               {name: dict(adam_sgd=selection_overlap(OUT, name), adam_adam=selection_overlap(ARCHIVE, name))
                for name in names})
