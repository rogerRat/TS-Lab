"""Adapt the repository LP-Mirror loss-drop scorer to the frozen padded windows."""
import argparse
import time

import numpy as np
import torch
from torch import nn

from preflight import BATCH as DATA, PROJECT, configuration, destination, save_indices, source_data
from baselines.lp_mirror.algorithms import LP_MIRROR_REVISION, lp_mirror_scores, official_lp_mirror_classes
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.formal import read_task
from scripts.tools.exp_runtime.run import complete, stage, write_json
from scripts.tools.exp_runtime.scoring import ranked_prefix


BATCH = "gbds1225-rq1-1/chronos-lp-mirror-selection-v1"
PILOT = "gbds1225-t3/chronos-lp-mirror-small-v1"
PROXY_BATCH = 4096
PROXY_LR = .01
ADAPT_BATCH = 256
ADAPT_LR = .001
REFERENCE_CAP = 4096


def trajectory_stats(pool):
    means, scales = [], []
    for a, b in zip(pool.offsets[:-1], pool.offsets[1:], strict=True):
        values = pool.values[a:b]
        values = values[np.isfinite(values)]
        means.append(float(values.mean(dtype=np.float64)) if len(values) else 0.0)
        scales.append(float(values.std(dtype=np.float64)) if len(values) else 1.0)
    scales = np.asarray(scales, dtype=np.float32)
    return np.asarray(means, dtype=np.float32), np.where(scales > 0, scales, 1.0)


def standardized(pool, rows, stats, device):
    windows = pool[rows]
    tracks = pool.ids[rows, 0]
    mean, scale = stats
    windows = (windows - mean[tracks, None]) / scale[tracks, None]
    return torch.from_numpy(np.nan_to_num(windows, nan=0.)).to(device)


def train(proxy, pool, rows, stats, context, batch, optimizer):
    proxy.train()
    for start in range(0, len(rows), batch):
        windows = standardized(pool, rows[start:start + batch], stats, next(proxy.parameters()).device)
        optimizer.zero_grad(set_to_none=True)
        pred = proxy(windows[:, :context].unsqueeze(-1)).squeeze(-1)
        loss = nn.functional.mse_loss(pred, windows[:, context:])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite LP-Mirror training loss")
        loss.backward()
        optimizer.step()
    proxy.eval()


def losses(proxy, pool, rows, stats, context):
    results = np.empty(len(rows), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(rows), PROXY_BATCH):
            part = rows[start:start + PROXY_BATCH]
            windows = standardized(pool, part, stats, next(proxy.parameters()).device)
            pred = proxy(windows[:, :context].unsqueeze(-1)).squeeze(-1)
            loss = (pred - windows[:, context:]).square().mean(1)
            results[start:start + len(part)] = loss.cpu().numpy()
    if not np.isfinite(results).all():
        raise ValueError("Nonfinite LP-Mirror candidate loss")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    began = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    cfg = configuration()
    context = cfg["context"]
    dest = destination(PILOT if args.pilot else BATCH)
    dest.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-lp-mirror", PROJECT, dest.name, "setup", script_stage_format=True)
    source, _, _ = source_data(cfg)
    preflight = destination(DATA)
    if args.pilot:
        with np.load(preflight / "subpool_20k.npz", allow_pickle=False) as archive:
            rows = archive["rows"]
            np.testing.assert_array_equal(source.ids[rows], archive["ids"])
        tasks = (7, 3, 25, 9)
    else:
        rows = np.arange(len(source))
        tasks = range(1, 33)
    budget = len(rows) // 100 if args.pilot else cfg["source_definition"]["selection_count"]
    LinearProxy, _ = official_lp_mirror_classes()
    proxy = LinearProxy(seq_len=context, pred_len=cfg["horizon"], enc_in=1).to("cuda")
    nn.init.zeros_(proxy.linear.bias)
    stats = trajectory_stats(source)
    logger.info("stage=config rows=%d budget=%d source_lr=%g adapt_lr=%g", len(rows), budget, PROXY_LR, ADAPT_LR)
    with stage(logger, "source-proxy"):
        cache = dest / "source-proxy.pt"
        if cache.is_file():
            proxy.load_state_dict(torch.load(cache, map_location="cuda", weights_only=True))
        else:
            optimizer = torch.optim.Adam(proxy.parameters(), lr=PROXY_LR, foreach=False)
            train(proxy, source, rows, stats, context, PROXY_BATCH, optimizer)
            pending = cache.with_suffix(".partial")
            torch.save(proxy.state_dict(), pending)
            pending.replace(cache)
        frozen = {name: value.detach().clone() for name, value in proxy.state_dict().items()}
        base = losses(proxy, source, rows, stats, context)
    for task in tasks:
        code = f"{task:02d}"
        out = dest / code
        if (out / ".complete").is_file():
            continue
        out.mkdir(exist_ok=True)
        with stage(logger, f"adapt-and-score-{code}"):
            case = cfg["task_definitions"][task - 1]
            history, _, _, _ = read_task(case["definition"], cfg, history_only=True)
            with np.load(preflight / "task_window_ids.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(history.ids, archive[f"{code}_history"])
            guide = np.random.default_rng(0).choice(len(history), min(len(history), REFERENCE_CAP), replace=False)
            proxy.load_state_dict(frozen, strict=True)
            optimizer = torch.optim.SGD(proxy.parameters(), lr=ADAPT_LR)
            train(proxy, history, guide, trajectory_stats(history), context, ADAPT_BATCH, optimizer)
            score = lp_mirror_scores(base, losses(proxy, source, rows, stats, context))
            selected = rows[ranked_prefix(score, budget)]
            save_indices(out / "lp-mirror.npz", rows=selected, ids=source.ids[selected])
            complete(out)
    write_json(dest / "manifest.json", dict(
        budget=budget, source_rows=len(rows), proxy_epochs=1, proxy_batch=PROXY_BATCH, proxy_lr=PROXY_LR,
        adapt_epochs=1, adapt_batch=ADAPT_BATCH, adapt_lr=ADAPT_LR, reference_cap=REFERENCE_CAP,
        normalization="Source or safe-history trajectory mean and variance; left padding is mean-imputed for the linear proxy.",
        score="Before adaptation loss minus after adaptation loss", tasks=list(tasks),
        upstream_repo="https://github.com/LP-Mirror/LP_Mirror.git",
        upstream_revision=LP_MIRROR_REVISION,
        implementation="official_third_party_LinearProxy",
        canonical_url="https://www.nature.com/articles/s41598-026-43645-y"))
    complete(dest)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - began), dest)


if __name__ == "__main__":
    main()
