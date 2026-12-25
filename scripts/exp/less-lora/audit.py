"""Compute task, time, and domain geometry directly from cached updates."""
from itertools import combinations
import tempfile

import numpy as np
import torch

from core import complete, stage, task_data, write_json
from selection import references

DOMAINS = {
    "traffic": ("01",), "water-marine": ("02", "03", "05", "09", "11", "13", "15"),
    "electricity-load": ("04", "06", "07", "08", "10", "12", "14", "25", "27"),
    "electricity-price": ("16", "18", "20", "22", "23", "24"),
    "air-quality": ("17",), "wind": ("19",), "solar": ("21", "30", "32"),
    "retail": ("26", "28"), "port": ("29",), "finance": ("31",),
}


def pairs(vectors, ids, width, destination, *, nonoverlap):
    n = len(ids)
    if n < 2:
        return dict(pairs=0, mean=None, median=None)
    with tempfile.TemporaryFile(dir=destination) as scratch:
        values = np.memmap(scratch, dtype=np.float32, mode="w+", shape=(n * (n - 1) // 2,))
        offset = 0
        total = 0.0
        for start in range(0, n, 384):
            stop = min(start + 384, n)
            for left in range(start, n, 4096):
                right = min(left + 4096, n)
                scores = (vectors[start:stop] @ vectors[left:right].T).clamp_(-1, 1).cpu().numpy()
                eligible = np.arange(start, stop)[:, None] < np.arange(left, right)[None, :]
                if nonoverlap:
                    same = ids[start:stop, 0, None] == ids[None, left:right, 0]
                    overlaps = np.abs(ids[start:stop, 1, None] - ids[None, left:right, 1]) < width
                    eligible &= ~(same & overlaps)
                kept = scores[eligible]
                values[offset:offset + len(kept)] = kept
                offset += len(kept)
                total += kept.sum(dtype=np.float64)
        if not offset:
            return dict(pairs=0, mean=None, median=None)
        used = values[:offset]
        middle = ((offset - 1) // 2, offset // 2)
        used.partition(middle)
        median = float(np.mean(used[list(middle)], dtype=np.float64))
        del used, values
    return dict(pairs=offset, mean=float(total / offset), median=median)


def domain_audit(centroids):
    labels = [label for label, codes in DOMAINS.items() if any(code in centroids for code in codes)]
    matrix = {}
    within, between = [], []
    for ia, label in enumerate(labels):
        left = [code for code in DOMAINS[label] if code in centroids]
        for right_label in labels[ia:]:
            right = [code for code in DOMAINS[right_label] if code in centroids]
            pair_ids = combinations(left, 2) if label == right_label else (
                (a, b) for a in left for b in right)
            values = [float(centroids[a] @ centroids[b]) for a, b in pair_ids]
            cell = dict(task_pairs=len(values), mean=float(np.mean(values)) if values else None)
            matrix.setdefault(label, {})[right_label] = cell
            matrix.setdefault(right_label, {})[label] = cell
            (within if label == right_label else between).extend(values)
    return dict(matrix=matrix, domains=labels, within_pairs=len(within), between_pairs=len(between),
                within_mean=float(np.mean(within)) if within else None,
                between_mean=float(np.mean(between)) if between else None)


def draw_heatmap(report, path):
    from matplotlib import pyplot as plt
    labels = report["domains"]
    array = np.array([[report["matrix"][a][b]["mean"] for b in labels] for a in labels], dtype=float)
    figure, axis = plt.subplots(figsize=(10, 8), layout="constrained")
    image = axis.imshow(array, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    figure.colorbar(image, ax=axis, label="Mean cross-task window cosine")
    for i, j in np.ndindex(array.shape):
        axis.text(j, i, f"{array[i, j]:.3f}" if np.isfinite(array[i, j]) else "NA",
                  ha="center", va="center", fontsize=8)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run_audit(root, tasks, checkpoints, logger):
    dest = root / "s01-grad-audit"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".complete").exists():
        return
    if set(tasks) - {code for codes in DOMAINS.values() for code in codes}:
        raise ValueError("Missing domain metadata")
    for checkpoint in checkpoints:
        rows, centroids = [], {}
        for code in tasks:
            with stage(logger, f"geometry/ckpt-{checkpoint}/{code}"):
                history, test, _, _ = task_data(code)
                unit, raw, ids, totals = [], [], [], []
                for label, pool in (("hist", history), ("tst", test)):
                    array, = references(root, [checkpoint], code, label, pool, slice(None))
                    matrix = torch.from_numpy(array).cuda()
                    norms = torch.linalg.vector_norm(matrix, dim=1)
                    valid = norms > 0
                    if not bool(valid.any()):
                        raise ValueError(f"No nonzero vectors in {code}/{label}")
                    unit.append(matrix[valid] / norms[valid, None])
                    raw.append(matrix[valid].mean(0))
                    ids.append(pool.ids[valid.cpu().numpy()])
                    totals.append(len(pool))
                vectors = torch.cat(unit)
                joined_ids = np.concatenate(ids)
                within = pairs(vectors, joined_ids, history.width, dest, nonoverlap=False)
                nonoverlap = pairs(vectors, joined_ids, history.width, dest, nonoverlap=True)
                mean_pair = float(unit[0].mean(0) @ unit[1].mean(0))
                mean_cosine = torch.nn.functional.cosine_similarity(*raw, dim=0).item()
                centroids[code] = vectors.mean(0).cpu().numpy()
                rows.append(dict(task=code, all_pairs=within, disjoint_pairs=nonoverlap,
                                 hist_rows=totals[0], tst_rows=totals[1], valid_hist=len(ids[0]),
                                 valid_tst=len(ids[1]), hist_to_tst_pair_mean=mean_pair,
                                 hist_to_tst_mean_gradient_cosine=mean_cosine))
        domains = domain_audit(centroids)
        write_json(dest / f"ckpt-{checkpoint}.json", dict(tasks=rows, domains=domains))
        draw_heatmap(domains, dest / f"ckpt-{checkpoint}-domains.png")
    complete(dest)

