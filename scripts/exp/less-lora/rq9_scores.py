"""Reconstruct full-pool linear scores without dense reference matrices."""
from itertools import product

import numpy as np
import torch

from core import CONFIG
from rq89_protocol import ranked_strata
from selection import Ranker, references

METRICS = ("cos", "dot")
VARIANTS = {"2A": (500,), "2B": (100, 500)}


def score_tasks(root, source, histories, checkpoints, metric, logger):
    ranker = Ranker(root, source, checkpoints, metric)
    codes = tuple(histories)
    centroids = [ranker.reference_vectors(references(
        root, checkpoints, code, "hist", histories[code], slice(None))) for code in codes]
    targets = [torch.stack([per_task[index].mean(dim=0) for per_task in centroids])
               for index in range(len(checkpoints))]
    scores = np.empty((len(codes), len(source)), dtype=np.float32)
    for start, end, vectors, valid in ranker.candidate_blocks():
        block = ranker.scores(vectors, targets).masked_fill_(~valid, -torch.inf)
        scores[:, start:end] = block.cpu().numpy()
        if start % (16 * CONFIG["shard_rows"]) == 0 or end == len(source):
            logger.info("stage=linear-scoring metric=%s checkpoints=%s windows=%d/%d",
                        metric, checkpoints, end, len(source))
    return dict(zip(codes, scores))


def score_summary(scores, norms):
    if not np.isfinite(scores).all() or not np.isfinite(norms).all():
        raise ValueError("Selection statistics require finite scores and raw norms")
    quantiles = np.percentile(scores, [0, 5, 25, 50, 75, 95, 100])
    return dict(score_mean=float(scores.mean(dtype=np.float64)),
                score_quantiles=dict(zip(("p00", "p05", "p25", "p50", "p75", "p95", "p100"),
                                         quantiles.tolist())),
                original_gradient_norm_mean=float(norms.mean(dtype=np.float64)),
                original_gradient_norm_median=float(np.median(norms)))


def selections(root, source, histories, budget, logger):
    for variant, metric in product(VARIANTS, METRICS):
        for code, values in score_tasks(root, source, histories, VARIANTS[variant], metric, logger).items():
            yield variant, metric, code, values, ranked_strata(values, budget)
