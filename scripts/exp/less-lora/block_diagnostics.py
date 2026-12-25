"""Measure candidate concentration, reference geometry, and coverage without training."""
import argparse
from collections import Counter
from datetime import datetime
from itertools import combinations
import signal
import time
from zoneinfo import ZoneInfo

import numpy as np
from scipy.fft import rfft
from scipy.spatial.distance import jensenshannon
import torch

from core import ADAM, ARCHIVE, CONFIG, CORRECTED, OPTIONS, OUT, SEEDS, SGD, TASKS, complete, format_duration
from core import json, logger_for, project_path, stage, task_data, write_json
from experiment import read_candidate_pool
from followup import BUDGET, CHECKPOINTS, partition, unit_rows
from gradient.count_sketch import add_count_sketch
from gradients import make_probe
from sgd_geometry import DOMAIN

BATCH = "hist-block-diagnostics"
DEST = OUT / "followups" / BATCH
SIZES = (1, 16, 32, 64, 128, "traj")
FEATURES = ("log_std", "lag1", "half_mean_shift", "spectral_centroid")
BANDS = (0.0, 1 / 16, 1 / 8, 1 / 4, 0.5)
SEED = 0
BLOCK_SAMPLE = 1000
PAIR_SAMPLE = 256
POOL_SAMPLE = 50000
CHUNK = 2048


def describe(values):
    x = np.asarray(values, dtype=np.float64)
    if not len(x):
        raise ValueError("Empty distribution")
    p05, med, p95 = np.quantile(x, [.05, .50, .95])
    return dict(count=len(x), mean=float(x.mean()), p05=float(p05), median=float(med), p95=float(p95))


def progress(logger, phase, start, count, total):
    if count == total or count % 16 == 0:
        eta = (time.monotonic() - start) * (total - count) / count
        logger.info("stage=%s progress=%d/%d eta=%s", phase, count, total, format_duration(eta))


def load_rows(path, ids):
    with np.load(path, allow_pickle=False) as data:
        rows = data["rows"]
        if (rows.shape != (BUDGET,) or np.any((rows < 0) | (rows >= len(ids)))
                or len(np.unique(rows)) != BUDGET or not np.array_equal(data["ids"], ids[rows])):
            raise ValueError(f"Candidate identity or budget differs: {path}")
    return np.sort(rows)


def selections(source):
    root = OUT / "followups/hist-block-cos/selections"
    groups = {}
    for label in ("b16", "b32", "rr-cos"):
        groups[label] = {}
        for code in TASKS:
            p = (OUT / "selections" / code / "hist-rr-cos" if label == "rr-cos"
                 else root / code / f"hist-block-cos-{label}")
            groups[label][code] = load_rows(p / "rows.npz", source.ids)
    groups["random"] = {}
    for seed in SEEDS:
        paths = (ADAM if SGD else OUT) / f"s1-base-slct-rand-seed-{seed}"
        rows = [load_rows(paths / code / "random-selection.npz", source.ids) for code in TASKS]
        if not all(np.array_equal(rows[0], value) for value in rows[1:]):
            raise ValueError(f"Random selection varies by task at seed {seed}")
        groups["random"][str(seed)] = rows[0]
    return groups


def overlap(selections_by_task):
    f = list(selections_by_task)
    sets = {k: set(v.tolist()) for k, v in selections_by_task.items()}
    pair = [dict(left=a, right=b, overlap=len(sets[a] & sets[b]) / BUDGET) for a, b in combinations(f, 2)]
    rates = describe([p["overlap"] for p in pair])
    return dict(pairwise=rates, all_tasks=len(set.intersection(*sets.values())), pairs=pair)


def moment_anchor(point, chosen):
    with torch.inference_mode():
        probe, adam = make_probe(ARCHIVE / "s00-warmup-selfcos", point,
                                 chosen["rank"], chosen["learning_rate"])
        out = torch.zeros((1, CONFIG["projection_dimension"]), device=probe.device)
        for (first, second), hasher in zip(adam.moments, probe.projector.hashers):
            values = first / (second.sqrt() + adam.eps)
            add_count_sketch(out, values[None], hasher.hashes, hasher.signs)
        return unit_rows(out)[0].cpu()


def window_baseline(source, chosen):
    root = ARCHIVE / "s00-warmup-selfcos"
    warmup_rows = np.sort(np.random.default_rng(SEED).choice(
        len(source), OPTIONS["selfcos_windows"], replace=False))
    sample = np.random.default_rng([SEED, 1]).choice(len(warmup_rows), BLOCK_SAMPLE, replace=False)
    pair_i, pair_j = torch.triu_indices(len(sample), len(sample), 1)
    result = {}
    for point in CHECKPOINTS:
        if SGD:
            rows = warmup_rows[sample]
            vectors = np.empty((len(rows), CONFIG["projection_dimension"]), dtype=np.float32)
            width = CONFIG["shard_rows"]
            for start in np.unique(rows // width) * width:
                mask = rows // width == start // width
                with np.load(OUT / f"s01-grad-cache/ckpt-{point}/source/{start:08d}.npz") as data:
                    local = rows[mask] - start
                    np.testing.assert_array_equal(data["ids"][local], source.ids[rows[mask]])
                    vectors[mask] = data["sketches"][local]
            windows = torch.from_numpy(vectors)
        else:
            path = root/f"sample-ckpt-{point}.npz"
            with np.load(path, allow_pickle=False) as data:
                if not np.array_equal(data["ids"], source.ids[warmup_rows]):
                    raise ValueError(f"Warmup sample identities differ: {path}")
                windows = torch.from_numpy(-data["sketches"][sample])
        unit = unit_rows(windows)
        result[str(point)] = dict(pair=describe((unit @ unit.T)[pair_i,pair_j].numpy()),
                                  to_zero_gradient_anchor=describe((unit @ moment_anchor(point, chosen)).numpy()))
    return dict(sample_window_rows=warmup_rows[sample].tolist(), checkpoints=result)


def candidate_shards(source, point, groups, partitions, logger):
    dimension = CONFIG["projection_dimension"]
    sums = {size: np.zeros((len(parts[0]), dimension), np.float32) for size, parts in partitions.items()}
    flattened = [rows for by_task in groups.values() for rows in by_task.values()]
    direction_sums = torch.zeros((len(flattened), dimension), device="cuda", dtype=torch.float64)
    valid_counts = torch.zeros((len(flattened),), device="cuda")
    shard_rows = CONFIG["shard_rows"]
    starts = np.arange(0, len(source), shard_rows)
    edges = np.asarray([np.searchsorted(rows, np.r_[starts, len(source)]) for rows in flattened])
    started = time.monotonic()
    for shard, left in enumerate(starts):
        right = min(left + shard_rows, len(source))
        path = (OUT if SGD else ARCHIVE) / f"s01-grad-cache/ckpt-{point}/source/{left:08d}.npz"
        with np.load(path, allow_pickle=False) as f:
            if not np.array_equal(f["ids"], source.ids[left:right]):
                raise ValueError(f"Candidate identities differ: {path}")
            vectors = f["sketches"] if SGD else -f["sketches"]
        for size, (_, _, membership, _) in partitions.items():
            labels = membership[left:right]
            order = np.argsort(labels, kind="stable")
            labels = labels[order]
            cuts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1]
            sums[size][labels[cuts]] += np.add.reduceat(vectors[order], cuts, axis=0)
        mask = np.zeros((len(flattened), right-left), dtype=np.float32)
        for i, rows in enumerate(flattened):
            lo, hi = edges[i, shard:shard+2]
            mask[i, rows[lo:hi] - left] = 1
        gpu = torch.from_numpy(vectors).cuda()
        valid = (torch.linalg.vector_norm(gpu, dim=1) > 0).float()
        if not torch.isfinite(gpu).all():
            raise ValueError(f"Nonfinite candidate vectors: {path}")
        chosen = torch.from_numpy(mask).cuda()
        direction_sums.add_((chosen @ unit_rows(gpu)).double())
        valid_counts.add_(chosen @ valid)
        progress(logger, f"candidate-cache-{point}", started, shard+1, len(starts))
    if torch.any(valid_counts < 2):
        raise ValueError("Too few nonzero candidate vectors")
    # Sum over ordered distinct pairs without materializing the cosine matrix.
    n = valid_counts.double()
    cosine = (direction_sums.square().sum(1) - n) / (n * (n - 1))
    records = iter(zip(cosine.cpu().tolist(), valid_counts.int().cpu().tolist()))
    internal = {label: {code: dict(zip(("mean", "valid"), next(records))) for code in by_task}
                for label, by_task in groups.items()}
    return sums, internal


def block_geometry(sums, lengths, references, sampled, anchor):
    means = torch.from_numpy(sums).cuda() / torch.as_tensor(lengths, device="cuda")[:, None]
    center = means.mean(0, keepdim=True)
    around_pool = unit_rows(center)[0]
    anchor = anchor.cuda()
    results, scores = {}, {}
    refs = unit_rows(references.cuda())
    ii, jj = torch.triu_indices(len(sampled), len(sampled), 1, device="cuda")
    for label, vectors in (("original", means), ("centered", means - center)):
        unit = unit_rows(vectors)
        window = unit[sampled]
        pair = (window @ window.T)[ii, jj].cpu().numpy()
        results[label] = dict(pair=describe(pair), to_pool=describe((window @ around_pool).cpu().numpy()),
                              to_zero_gradient_anchor=describe((window @ anchor).cpu().numpy()))
        scores[label] = (refs @ unit.T).cpu().numpy()
    results["pool_to_zero_gradient_anchor"] = float(around_pool @ anchor)
    return results, scores


def select_blocks(part, scores):
    blocks, lengths, _, first = part
    result = {}
    for code, values in zip(TASKS, scores):
        order = np.lexsort((first, -values))
        stop = np.searchsorted(np.cumsum(lengths[order]), BUDGET) + 1
        result[code] = np.sort(np.concatenate([blocks[i] for i in order[:stop]])[:BUDGET])
    return result


def read_history(code, point):
    history = task_data(code)[0]
    with np.load(OUT / f"s01-grad-cache/ckpt-{point}/{code}/hist.npz", allow_pickle=False) as f:
        if not np.array_equal(f["ids"], history.ids):
            raise ValueError(f"History identities differ: {code}/{point}")
        raw = torch.from_numpy(f["sketches"]).cuda()
    return history, raw


def reference_parts(ids, size):
    order = np.lexsort((ids[:, 1], ids[:, 0]))
    cuts = np.flatnonzero(np.diff(ids[order, 0])) + 1
    trajectories = np.split(order, cuts)
    if size == "traj":
        return trajectories
    return [b for rows in trajectories for b in np.array_split(rows, max(1, len(rows) // size))]


def grouped_history(history, raw, size):
    parts = reference_parts(history.ids, size)
    rows = np.concatenate(parts)
    lengths = np.asarray([len(p) for p in parts])
    if size == 1:
        vectors = raw[rows]
    else:
        # Segment sums preserve the chronological block construction.
        v = torch.zeros((len(parts), raw.shape[1]), device="cuda")
        v.index_add_(0, torch.from_numpy(np.repeat(np.arange(len(parts)), lengths)).cuda(), raw[rows])
        vectors = v / torch.as_tensor(lengths, device="cuda")[:, None]
    first = history.ids[np.array([p[0] for p in parts])]
    end = history.ids[np.array([p[-1] for p in parts]), 1] + history.width
    valid = torch.linalg.vector_norm(vectors, dim=1) > 0
    mask = valid.cpu().numpy()
    return unit_rows(vectors[valid]), first[mask], end[mask]


def within_stats(unit, first, end):
    n = len(unit)
    if n < 2:
        return None, None, 0
    total = unit.sum(0, dtype=torch.float64)
    all_pairs = (total.square().sum().item() - n) / 2
    pair_count = n * (n - 1) // 2
    overlap_sum, overlaps = 0, 0
    for indices in np.split(np.arange(n), np.flatnonzero(np.diff(first[:, 0])) + 1):
        if len(indices) < 2:
            continue
        very_first = first[indices, 1]
        # Overlap pairs start strictly before the preceding group's input ends.
        starts = np.arange(len(indices)) + 1
        stops = np.maximum(starts, np.searchsorted(very_first, end[indices], side="left"))
        overlaps += int((stops - starts).sum())
        if not np.any(stops > starts):
            continue
        values = unit[indices]
        cumulative = torch.cat((torch.zeros_like(values[:1]), values), 0).cumsum(0)
        overlap_sum += ((cumulative[stops] - cumulative[starts]) * values).sum().item()
    disjoint = None if pair_count == overlaps else (all_pairs-overlap_sum)/(pair_count-overlaps)
    return all_pairs/pair_count, disjoint, pair_count-overlaps


def cosine_sample(a, b, rng, same=False):
    if same:
        left = rng.integers(0, len(a), PAIR_SAMPLE)
        right = rng.integers(0, len(a)-1, PAIR_SAMPLE)
        right += right >= left
    else:
        left = rng.integers(0, len(a), PAIR_SAMPLE)
        right = rng.integers(0, len(b), PAIR_SAMPLE)
    dot = (a[left] * b[right]).sum(1)
    return float(dot.square().mean())


def compare_geometry(record, point, size):
    rng = np.random.default_rng([SEED, point, SIZES.index(size)])
    within, disjoint, across, same_domain, cross_domain = [], [], [], [], []
    names = list(record)
    means = {k: v[0].mean(0) for k, v in record.items()}
    for code, (unit, first, end) in record.items():
        mean, separated, n = within_stats(unit, first, end)
        if mean is not None:
            within.append((mean, cosine_sample(unit, unit, rng, True)))
        if separated is not None:
            disjoint.append((code, separated, n))
    for a, b in combinations(names, 2):
        row = (float(means[a] @ means[b]), cosine_sample(record[a][0], record[b][0], rng))
        across.append(row)
        (same_domain if DOMAIN[a] == DOMAIN[b] else cross_domain).append(row)

    def summary(rows):
        if not rows:
            return dict(groups=0, mean=None, sd=None)
        mean, second = np.mean(rows, axis=0)
        return dict(groups=len(rows), mean=float(mean), sd=float(np.sqrt(max(0, second - mean**2))))

    def separation(a, b):
        if not a["groups"] or not b["groups"]:
            return dict(gap=None, standardized=None)
        gap = a["mean"] - b["mean"]
        sd = np.hypot(a["sd"], b["sd"]) / np.sqrt(2)
        return dict(gap=gap, standardized=gap / sd if sd else None)

    w, a, s, c = map(summary, (within, across, same_domain, cross_domain))
    eligible = [code for code, *_ in disjoint]
    matching = [float(means[x] @ means[y]) for x, y in combinations(eligible, 2)]
    within_disjoint = dict(tasks=len(eligible), pairs=sum(item[2] for item in disjoint),
                           mean=float(np.mean([item[1] for item in disjoint])) if disjoint else None,
                           cross_task_matched_mean=float(np.mean(matching)) if matching else None)
    return dict(within_task=w, across_task=a, same_domain=s, cross_domain=c, within_disjoint=within_disjoint,
                task_separation=separation(w, a), domain_separation=separation(s, c),
                blocks_per_task={code: len(record[code][0]) for code in names})


def geometry(point, logger):
    by_size = {size: {} for size in SIZES}
    references = []
    started = time.monotonic()
    for i, code in enumerate(TASKS, 1):
        history, raw = read_history(code, point)
        references.append(raw.mean(0).cpu())
        for size in SIZES:
            unit, first, end = grouped_history(history, raw, size)
            if not len(unit):
                raise ValueError(f"No valid groups: {point}/{code}/{size}")
            # Keep per-task groups on host until each resolution is summarized.
            by_size[size][code] = (unit.cpu(), first, end)
        progress(logger, f"reference-groups-{point}", started, i, len(TASKS))
    reports = {}
    for size in SIZES:
        with stage(logger, f"reference-concentration/{point}/{size}"):
            record = {code: (v.cuda(), first, end) for code, (v, first, end) in by_size.pop(size).items()}
            reports[str(size)] = compare_geometry(record, point, size)
            del record
    return reports, torch.stack(references)


def window_features(source, rows, logger):
    context = CONFIG["context"]
    taper = np.hanning(context).astype(np.float32)
    freq = np.fft.rfftfreq(context)
    band = np.searchsorted(BANDS[1:-1], freq, side="right")
    result = np.empty((len(rows), len(FEATURES) + len(BANDS) - 1), dtype=np.float32)
    begun = time.monotonic()
    total = (len(rows) + CHUNK - 1) // CHUNK
    for i, start in enumerate(range(0, len(rows), CHUNK), 1):
        stop = min(start+CHUNK, len(rows))
        x = source[rows[start:stop]][:, :context]
        x -= x.mean(1, keepdims=True)
        std = x.std(1)
        safe = np.maximum(std, 1e-12)
        a, b = x[:, :-1], x[:, 1:]
        lag = (a*b).sum(1) / np.maximum(np.sqrt((a*a).sum(1)*(b*b).sum(1)), 1e-12)
        change = (x[:, context//2:].mean(1) - x[:, :context//2].mean(1)) / safe
        power = np.abs(rfft(x*taper, axis=1))**2
        power[:, 0] = 0
        energy = power.sum(1)
        desc = [np.log10(safe), lag, change, (power @ freq) / np.maximum(energy, 1e-30)]
        desc.extend(power[:, band == k].sum(1) / np.maximum(energy, 1e-30) for k in range(len(BANDS)-1))
        result[start:stop] = np.column_stack(desc)
        progress(logger, "candidate-features", begun, i, total)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite window features")
    return result


def diversity(source, groups, logger):
    sample = np.sort(np.random.default_rng(SEED).choice(len(source), POOL_SAMPLE, replace=False))
    needed = np.unique(np.concatenate([sample, *[a for g in groups.values() for a in g.values()]]))
    feats = window_features(source, needed, logger)
    ref = feats[np.searchsorted(needed, sample)]
    meta = json.loads((project_path(CONFIG["source"]) / "manifest.json").read_text())["trajectories"]
    labels = np.asarray([x["source"] for x in meta])
    subsets = np.asarray([x["source"] + "/" + x["subset"] for x in meta])
    pool_ids = source.ids[:, 0]
    pool_lengths = np.bincount(pool_ids, minlength=len(meta))
    long_cut = float(np.quantile(pool_lengths[pool_lengths > 0], .90))
    pool_sources = Counter(labels[pool_ids])
    source_keys = sorted(pool_sources)
    pool_distribution = [pool_sources[key]/len(source) for key in source_keys]
    edges = [np.r_[-np.inf, np.unique(np.quantile(c, np.arange(1, 10)/10)), np.inf] for c in ref[:, :len(FEATURES)].T]
    ref_prob = [np.histogram(c, edge)[0] / len(ref) for c, edge in zip(ref.T, edges)]
    band_ref = ref[:, len(FEATURES):].mean(0)
    dominant_reference = Counter(ref[:, len(FEATURES):].argmax(1)[ref[:, len(FEATURES):].sum(1)>0])
    by_method = {}
    for label, by_task in groups.items():
        details = {}
        for code, rows in by_task.items():
            ids = source.ids[rows, 0]
            unique, counts = np.unique(ids, return_counts=True)
            shares = counts / BUDGET
            subset = feats[np.searchsorted(needed, rows)]
            counts_source = Counter(labels[ids])
            matching = np.array([counts_source[key]/BUDGET for key in source_keys])
            hist = [np.histogram(x, edge)[0] / BUDGET for x, edge in zip(subset.T, edges)]
            value = [float(jensenshannon(p, q, base=2)**2) for p, q in zip(hist, ref_prob)]
            powers = subset[:, len(FEATURES):]
            occupied = powers.sum(1) > 0
            dominant_count = np.bincount(powers.argmax(1)[occupied], minlength=len(BANDS)-1)
            details[code] = dict(trajectories=len(unique), effective_trajectories=float(1/(shares**2).sum()),
                                 top10_trajectory_share=float(np.sort(shares)[-10:].sum()),
                                 long_trajectory_share=float(np.mean(pool_lengths[ids] >= long_cut)),
                                 sources={k: float(v) for k, v in zip(source_keys, matching)},
                                 subsets={k: int(v) for k, v in Counter(subsets[ids]).items()},
                                 source_jsd=float(jensenshannon(matching, pool_distribution, base=2)**2),
                                 feature_jsd=dict(zip(FEATURES, value)),
                                 feature_bins_used={k: int(np.count_nonzero(p)) for k, p in zip(FEATURES, hist)},
                                 band_power=powers.mean(0).tolist(), dominant_band_counts=dominant_count.tolist(),
                                 zero_band_energy=int(np.count_nonzero(~occupied)))
        by_method[label] = dict(sets=details)
        simple = ("trajectories", "effective_trajectories", "top10_trajectory_share", "long_trajectory_share", "source_jsd")
        by_method[label]["summary"] = {key: describe([i[key] for i in details.values()]) for key in simple}
        by_method[label]["summary"]["feature_jsd"] = {k: describe([i["feature_jsd"][k] for i in details.values()])
                                                       for k in FEATURES}
        by_method[label]["summary"]["feature_bins_used"] = {k: describe([i["feature_bins_used"][k] for i in details.values()])
                                                             for k in FEATURES}
        by_method[label]["summary"]["band_power"] = np.mean([i["band_power"] for i in details.values()], 0).tolist()
        by_method[label]["summary"]["dominant_band_covered"] = describe([
            np.count_nonzero(i["dominant_band_counts"]) for i in details.values()])
        by_method[label]["summary"]["source_shares"] = {
            k: describe([i["sources"][k] for i in details.values()]) for k in source_keys}
    return dict(pool_sources=dict(zip(source_keys, pool_distribution)),
                long_trajectory_cutoff=long_cut, pool_long_trajectory_share=float(
                    np.mean(pool_lengths[pool_ids]>=long_cut)), band_edges=BANDS,
                pool_band_power=band_ref.tolist(), pool_dominant_band_counts={str(k): v for k, v in dominant_reference.items()},
                feature_pool_sample=POOL_SAMPLE, feature_names=FEATURES, by_method=by_method)


def finish_coverage(source, groups, selected_gradient, logger):
    coverage = diversity(source, groups, logger)
    for method, payload in coverage["by_method"].items():
        payload["gradient"] = {p: selected_gradient[p][method] for p in selected_gradient}
        payload["summary"]["gradient"] = {p: describe([v["mean"] for v in sets.values()])
                                          for p, sets in payload["gradient"].items()}
    write_json(DEST/"diversity.json", coverage)


def resume_coverage(source, groups, logger):
    evidence = ["candidate-window-geometry.json", "observed-overlap.json", "candidate-replay.json"]
    for point in CHECKPOINTS:
        evidence.extend((f"reference-geometry-ckpt-{point}.json", f"candidate-geometry-ckpt-{point}.json"))
    if not all((DEST/name).is_file() for name in evidence):
        raise RuntimeError("The earlier geometry and replay stages are incomplete")
    selected = {}
    for point in CHECKPOINTS:
        path = DEST/f"selection-gradient-ckpt-{point}.json"
        if not path.is_file():
            _, selected[str(point)] = candidate_shards(source, point, groups, {}, logger)
            write_json(path, selected[str(point)])
        else:
            selected[str(point)] = json.loads(path.read_text())
    with stage(logger, "diversity"):
        finish_coverage(source, groups, selected, logger)


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main(coverage_only):
    if not CORRECTED or not (OUT/"followups/hist-block-cos/.complete").is_file():
        raise RuntimeError("This audit requires completed block selections")
    if (DEST/".complete").is_file():
        return
    DEST.mkdir(parents=True, exist_ok=True)
    logger = logger_for(BATCH)
    begun = time.monotonic()
    previous = json.loads((DEST/"status.json").read_text()) if coverage_only else {}
    started_at = previous.get("started_at", stamp())
    resume_started_at = stamp() if coverage_only else None
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    signal.signal(signal.SIGTERM, interrupt)
    logger.info("stage=config checkpoints=%s sizes=%s seed=%d sample_blocks=%d pair_draws=%d features_ref=%d output=%s",
                CHECKPOINTS, SIZES, SEED, BLOCK_SAMPLE, PAIR_SAMPLE, POOL_SAMPLE, DEST)
    write_json(DEST/"status.json", dict(state="running", started_at=started_at))
    try:
        with stage(logger, "verify-inputs"):
            source = read_candidate_pool(OPTIONS["source_windows"])
            groups = selections(source)
            if coverage_only:
                resume_coverage(source, groups, logger)
                write_json(DEST/"status.json", dict(state="complete", started_at=started_at,
                            resume_started_at=resume_started_at, finished_at=stamp(),
                            elapsed_seconds=(datetime.fromisoformat(stamp()) -
                                             datetime.fromisoformat(started_at)).total_seconds()))
                complete(DEST)
                logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic()-begun), DEST)
                return
            partitions = {size: partition(source.ids, size) for size in (16, 32)}
            parent = ADAM if SGD else OUT
            chosen = json.loads((parent/"followups/hist-block-cos/contract.json").read_text())["chosen"]
            actual = {l: overlap(g) for l, g in groups.items() if l != "random"}
            write_json(DEST/"observed-overlap.json", actual)
        centering, selected_gradient, candidate, ref_geometry = {}, {}, {}, {}
        for point in CHECKPOINTS:
            with stage(logger, f"hist-geometry/{point}"):
                ref_geometry[str(point)], refs = geometry(point, logger)
                write_json(DEST/f"reference-geometry-ckpt-{point}.json", ref_geometry[str(point)])
            with stage(logger, f"candidate-audit/{point}"):
                sums, selected_gradient[str(point)] = candidate_shards(source, point, groups, partitions, logger)
                write_json(DEST/f"selection-gradient-ckpt-{point}.json", selected_gradient[str(point)])
                anchor = moment_anchor(point, chosen)
                for size, part in partitions.items():
                    lengths = part[1]
                    sample = np.random.default_rng([SEED,size]).choice(len(lengths), BLOCK_SAMPLE, replace=False)
                    result, scores = block_geometry(sums.pop(size), lengths, refs, sample, anchor)
                    result["sample_block_ids"] = sample.tolist()
                    if SGD:
                        result["zero_gradient_sgd_anchor_cosine"] = None
                        result["reported_anchor"] = "adam_zero_gradient"
                    candidate.setdefault(str(point), {})[str(size)] = result
                    weights = np.sqrt(lengths.astype(np.float32)/(lengths+size)).astype(np.float32)
                    for name, data in scores.items():
                        if (size, name) not in centering:
                            centering[(size,name)] = np.zeros_like(data)
                        centering[(size,name)] += data * weights / len(CHECKPOINTS)
                write_json(DEST/f"candidate-geometry-ckpt-{point}.json", candidate[str(point)])
        with stage(logger, "candidate-window-baseline"):
            write_json(DEST/"candidate-window-geometry.json", window_baseline(source, chosen))
        with stage(logger, "counterfactual-block-ranking"):
            replay = {}
            for (size, variant), scores in centering.items():
                rows = select_blocks(partitions[size], scores)
                match = {code: float(np.intersect1d(a, groups[f"b{size}"][code], assume_unique=True).size/BUDGET)
                         for code, a in rows.items()}
                replay.setdefault(str(size), {})[variant] = dict(overlap=overlap(rows),
                    match_to_recorded=describe(list(match.values())), match_by_task=match)
            write_json(DEST/"candidate-replay.json", replay)
        with stage(logger, "diversity"):
            finish_coverage(source, groups, selected_gradient, logger)
        write_json(DEST/"status.json", dict(state="complete", started_at=started_at, finished_at=stamp(),
                                           elapsed_seconds=time.monotonic()-begun))
        complete(DEST)
    except BaseException as exc:
        write_json(DEST/"status.json", dict(state="failed", started_at=started_at, failed_at=stamp(), error=repr(exc)))
        raise
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic()-begun), DEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-only", action="store_true",
                        help="Resume coverage after completed geometry and replay stages")
    main(parser.parse_args().coverage_only)
