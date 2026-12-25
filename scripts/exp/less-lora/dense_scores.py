"""Build reusable dense score files and replay deterministic selection."""
from itertools import product
import shutil
import time

import numpy as np
import torch

from score_writer import write_blocks
from core import ARCHIVE, CONFIG, CORRECTED, OPTIONS, SGD, complete, json, replace_or_check_json, stage, task_data, write_json
from experiment import splits
from scoring import ranked_prefix

ROW_BLOCK = 16
REPLAY_BLOCK = 8
SCORE_VERSION = "bf16-dense-adam-sgd-v0" if CORRECTED else "bf16-dense-v1"
GIB = 2**30
RESERVE = 12 * GIB


class CandidateBank:
    def __init__(self, root, source, checkpoints, logger):
        self.source = source
        self.banks, self.norms = {}, {}
        self.started = time.monotonic()
        shards = []
        with stage(logger, "bf16-source-bank"):
            for checkpoint in checkpoints:
                shape = (len(source), CONFIG["projection_dimension"])
                bank = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
                norms = torch.empty(len(source), device="cuda")
                size = CONFIG["shard_rows"]
                for start in range(0, len(source), size):
                    end = min(start + size, len(source))
                    cache_root = ARCHIVE if CORRECTED and not SGD else root
                    path = cache_root / f"s01-grad-cache/ckpt-{checkpoint}/source/{start:08d}.npz"
                    started = time.monotonic()
                    with np.load(path, allow_pickle=False) as block:
                        if not np.array_equal(block["ids"], source.ids[start:end]):
                            raise ValueError(f"Source IDs changed: {path}")
                        values = block["sketches"]
                    read_done = time.monotonic()
                    bank[start:end].copy_(torch.from_numpy(-values if CORRECTED and not SGD else values))
                    torch.cuda.synchronize()
                    transfer_done = time.monotonic()
                    norms[start:end] = torch.linalg.vector_norm(bank[start:end].float(), dim=1)
                    torch.cuda.synchronize()
                    shards.append(dict(checkpoint=checkpoint, start=start, end=end,
                                       read_seconds=read_done-started,
                                       transfer_and_cast_seconds=transfer_done-read_done,
                                       norm_seconds=time.monotonic()-transfer_done))
                self.banks[checkpoint], self.norms[checkpoint] = bank, norms
            torch.cuda.synchronize()
        self.seconds = time.monotonic() - self.started
        trace = root / "score-matrices"
        trace.mkdir(exist_ok=True)
        write_json(trace / f"source-bank-{time.time_ns()}.json",
                   dict(wall_seconds=self.seconds, shards=shards))

    def references(self, root, code, reference, pool, checkpoints):
        refs, norms = [], []
        for checkpoint in checkpoints:
            path = root / f"s01-grad-cache/ckpt-{checkpoint}/{code}/{reference}.npz"
            with np.load(path, allow_pickle=False) as block:
                if not np.array_equal(block["ids"], pool.ids):
                    raise ValueError(f"Reference IDs changed: {path}")
                values = torch.from_numpy(block["sketches"]).to(device="cuda", dtype=torch.bfloat16)
            row_norm = torch.linalg.vector_norm(values.float(), dim=1)
            refs.append(values)
            norms.append(row_norm)
        valid = torch.stack([row_norm > 0 for row_norm in norms]).all(0)
        return np.flatnonzero(valid.cpu().numpy()), [values[valid] for values in refs], [
            row_norm[valid] for row_norm in norms]

    def fp32_check(self, root, code, reference, rows, checkpoints, metric, target):
        width = min(256, len(self.source))
        expected = None
        for checkpoint in checkpoints:
            cache = f"s01-grad-cache/ckpt-{checkpoint}"
            with np.load(ARCHIVE / cache / "source/00000000.npz", allow_pickle=False) as block:
                candidate = torch.from_numpy(-block["sketches"][:width]).cuda()
            with np.load(root / cache / code / f"{reference}.npz", allow_pickle=False) as block:
                ref = torch.from_numpy(block["sketches"][rows]).cuda()
            full = ref @ candidate.T
            if metric == "cos":
                full /= torch.linalg.vector_norm(ref, dim=1)[:, None].clamp_min(1e-30)
                full /= torch.linalg.vector_norm(candidate, dim=1).clamp_min(1e-30)
            expected = full if expected is None else expected + full
        expected /= len(checkpoints)
        matrix = np.load(target, mmap_mode="r", allow_pickle=False)
        actual = torch.from_numpy(matrix[:len(rows), :width].copy()).view(torch.bfloat16).float().cuda()
        del matrix
        valid = self.valid(checkpoints)[:width]
        expected, actual = expected[:, valid], actual[:, valid]
        error = (actual - expected).abs()
        if not error.numel() or not torch.isfinite(error).all():
            raise ValueError(f"Invalid FP32 comparison: {code}/{reference}/{metric}")
        return dict(reference_rows=rows.tolist(), candidate_rows=int(valid.sum()),
                    mean_abs_error=float(error.mean()), max_abs_error=float(error.max()),
                    fp32_max_abs_score=float(expected.abs().max()))

    def valid(self, checkpoints):
        return torch.stack([self.norms[checkpoint] > 0 for checkpoint in checkpoints]).all(0)

    def score(self, refs, norms, checkpoints, metric, valid):
        total = None
        for checkpoint, ref, norm in zip(checkpoints, refs, norms):
            score = torch.mm(ref, self.banks[checkpoint].T).float()
            if metric == "cos":
                source_norm = self.norms[checkpoint]
                score.div_(norm[:, None])
                score.div_(torch.where(source_norm > 0, source_norm, 1.0))
                score.clamp_(-1, 1)
            if total is None:
                total = score
            else:
                total.add_(score)
        total.div_(len(checkpoints)).masked_fill_(~valid, -torch.inf)
        return total.to(torch.bfloat16).view(torch.int16)


def ensure_space(cache, required, logger):
    ready = sorted(cache.glob("*/*/.replayed"), key=lambda item: item.stat().st_mtime)
    for marker in ready:
        if shutil.disk_usage(cache).free >= required + RESERVE:
            return
        matrix = marker.parent / "scores.npy"
        if matrix.exists():
            bytes_used = matrix.stat().st_blocks * 512
            matrix.unlink()
            logger.info("stage=score-cache-evict matrix=%s allocated_bytes=%d", matrix, bytes_used)
    if shutil.disk_usage(cache).free < required + RESERVE:
        raise RuntimeError(f"Insufficient space for score matrix: need {required + RESERVE} bytes")


def build_matrix(root, bank, code, reference, pool, checkpoints, metric, dest, logger):
    cache = root / "score-matrices"
    dest.mkdir(parents=True, exist_ok=True)
    reference_started = time.monotonic()
    indices, refs, norms = bank.references(root, code, reference, pool, checkpoints)
    torch.cuda.synchronize()
    reference_seconds = time.monotonic() - reference_started
    shape = (len(indices), len(bank.source))
    if not shape[0]:
        raise ValueError(f"No nonzero reference windows: {code}/{reference}")
    target = dest / "scores.npy"
    stats_file = dest / "matrix.json"
    replace_or_check_json(dest / "contract.json", dict(
        scoring=SCORE_VERSION, shape=list(shape), checkpoints=list(checkpoints), metric=metric,
        reference=reference, reference_original_rows=indices.tolist()))
    if target.exists() and stats_file.exists():
        return indices, json.loads(stats_file.read_text())
    partial = dest / "scores.partial.npy"
    partial.unlink(missing_ok=True)
    ensure_space(cache, shape[0] * shape[1] * 2 + 4096, logger)
    started = time.monotonic()
    with stage(logger, f"matrix/{code}/{dest.name}"):
        matrix = np.lib.format.open_memmap(partial, mode="w+", dtype=np.int16, shape=shape)
        valid = bank.valid(checkpoints)
        trace = dest / f"build-{time.time_ns()}.jsonl"
        def score_rows(start, end):
            return bank.score([ref[start:end] for ref in refs], [norm[start:end] for norm in norms],
                              checkpoints, metric, valid)

        def progress(start, end, written):
            if start == 0 or end == shape[0] or end % 1024 == 0:
                elapsed = written - started
                logger.info("stage=matrix-progress task=%s matrix=%s rows=%d/%d eta_seconds=%.1f",
                            code, dest.name, end, shape[0], elapsed * (shape[0] - end) / end)

        with trace.open("w", buffering=1) as stream:
            if CORRECTED:
                write_blocks(matrix, shape[0], ROW_BLOCK, score_rows, stream, progress)
            else:
                for start in range(0, shape[0], ROW_BLOCK):
                    end = min(start + ROW_BLOCK, shape[0])
                    chunk_started = time.monotonic()
                    score = score_rows(start, end)
                    torch.cuda.synchronize()
                    computed = time.monotonic()
                    values = score.cpu().numpy()
                    transferred = time.monotonic()
                    matrix[start:end] = values
                    written = time.monotonic()
                    stream.write(json.dumps(dict(start=start, end=end, gpu_score_seconds=computed-chunk_started,
                                                 device_to_host_seconds=transferred-computed,
                                                 mmap_copy_seconds=written-transferred)) + "\n")
                    progress(start, end, written)
            flush_start = time.monotonic()
            matrix.flush()
            flush_seconds = time.monotonic() - flush_start
            stream.write(json.dumps(dict(flush_seconds=flush_seconds)) + "\n")
        del matrix
        partial.replace(target)
    report = dict(wall_seconds=time.monotonic() - started, allocated_bytes=target.stat().st_blocks * 512,
                  valid_reference_rows=shape[0], candidate_rows=shape[1], score_encoding="bf16",
                  reference_prepare_seconds=reference_seconds, flush_seconds=flush_seconds,
                  raw_timing_file=trace.name,
                  writer="pinned-overlap" if CORRECTED else "serial")
    if CORRECTED:
        report["fp32_check"] = bank.fp32_check(root, code, reference, indices[:4], checkpoints, metric, target)
    write_json(stats_file, report)
    return indices, report


def read_score_rows(matrix, rows, trace):
    started = time.monotonic()
    values = matrix.read_rows(rows) if hasattr(matrix, "read_rows") else matrix[rows]
    loaded = time.monotonic()
    tensor = values if torch.is_tensor(values) else torch.from_numpy(values).to(device="cuda")
    trace.append(dict(matrix_rows=rows.tolist(), host_read_seconds=loaded-started,
                      host_to_device_seconds=time.monotonic()-loaded))
    return tensor


def replay_linear(matrix, rows, valid, budget, trace, *, prior=None):
    if prior is None:
        total, offset = torch.zeros(len(valid), device="cuda"), 0
    else:
        total, offset = prior
    for start in range(offset, len(rows), REPLAY_BLOCK):
        scores = read_score_rows(matrix, rows[start:start + REPLAY_BLOCK], trace).view(torch.bfloat16)
        started = time.monotonic()
        total += scores.float().masked_fill_(~valid, 0.0).sum(0)
        torch.cuda.synchronize()
        trace[-1]["gpu_reduce_seconds"] = time.monotonic() - started
    started = time.monotonic()
    scores = total.div_(len(rows)).masked_fill_(~valid, -torch.inf).cpu().numpy()
    transferred = time.monotonic()
    selected = ranked_prefix(scores, budget)
    trace.append(dict(final_reduce_and_device_to_host_seconds=transferred-started,
                      cpu_rank_seconds=time.monotonic()-transferred))
    return selected


def _read_cpu_score_rows(matrix, ref_rows, valid_cpu, absolute, trace):
    started = time.monotonic()
    values = matrix.read_rows(ref_rows) if hasattr(matrix, "read_rows") else matrix[ref_rows]
    loaded = time.monotonic()
    bits = values.cpu().numpy() if torch.is_tensor(values) else np.asarray(values)
    transferred = time.monotonic()
    trace.append(dict(matrix_rows=ref_rows.tolist(), host_read_seconds=loaded - started,
                      host_to_device_seconds=transferred - loaded))
    scores = (bits.astype(np.int32) << 16).view(np.float32)
    if absolute:
        scores = np.abs(scores)
    scores[:, ~valid_cpu] = -np.inf
    return scores


def replay_rr(matrix, rows, valid, budget, absolute, trace):
    rows = rows[:budget]
    width, candidate_count = len(rows), len(valid)
    valid_cpu = valid.cpu().numpy() if torch.is_tensor(valid) else np.asarray(valid, dtype=bool)
    valid_count = int(valid_cpu.sum())
    taken = np.zeros(candidate_count, dtype=bool)
    per_ref = (budget + width - 1) // width
    prefix_len = min(valid_count, budget, max(min(budget, 128), min(budget, per_ref * 4)), 4096)

    def prefixes(ref_indices):
        available = int((valid_cpu & ~taken).sum())
        take_len = min(prefix_len, available)
        chunks = []
        for start in range(0, len(ref_indices), REPLAY_BLOCK):
            scores = _read_cpu_score_rows(matrix, ref_indices[start:start + REPLAY_BLOCK], valid_cpu, absolute, trace)
            started = time.monotonic()
            blocked = taken | ~valid_cpu
            ranked = np.empty((len(scores), take_len), dtype=np.int64)
            for idx, row_scores in enumerate(scores):
                masked = np.where(blocked, -np.inf, row_scores) if taken.any() else row_scores
                ranked[idx] = ranked_prefix(masked, take_len)
            chunks.append(ranked)
            trace[-1].update(cpu_rank_seconds=time.monotonic() - started)
        return np.concatenate(chunks, axis=0)

    initial_started = time.monotonic()
    rankings = prefixes(rows)
    initial_seconds = time.monotonic() - initial_started
    refill_seconds = 0.0
    dispatch_started = time.monotonic()
    cursor = np.zeros(width, dtype=np.int64)
    selected = np.empty(budget, dtype=np.int64)
    for step in range(budget):
        ref = step % width
        index = cursor[ref]
        while index < rankings.shape[1] and taken[rankings[ref, index]]:
            index += 1
        if index == rankings.shape[1]:
            upcoming = (ref + np.arange(min(width, budget - step))) % width
            refill = upcoming[np.sum(~taken[rankings[upcoming]], axis=1) <= 4]
            refill_started = time.monotonic()
            fresh = prefixes(rows[refill])
            refill_seconds += time.monotonic() - refill_started
            for row, candidates in zip(refill, fresh):
                rankings[row, :len(candidates)] = candidates
                rankings[row, len(candidates):] = candidates[0]
            cursor[refill] = 0
            index = 0
        candidate = rankings[ref, index]
        cursor[ref] = index + 1
        taken[candidate] = True
        selected[step] = candidate
    trace.append(dict(initial_prefix_seconds=initial_seconds, refill_prefix_seconds=refill_seconds,
                      cpu_rr_dispatch_seconds=time.monotonic() - dispatch_started - refill_seconds))
    return selected

def selection_path(root, code, name):
    return root / "selections" / code / name


def replay(root, bank, code, name, matrix, matrix_report, valid_rows, requested, valid_candidates,
           budget, selector, absolute, logger):
    dest = selection_path(root, code, name)
    if (dest / ".complete").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    index_started = time.monotonic()
    lookup = {row: index for index, row in enumerate(valid_rows)}
    refs = np.array([lookup[row] for row in requested if row in lookup], dtype=np.int64)
    if not len(refs) or int(valid_candidates.sum()) < budget:
        raise ValueError(f"Insufficient eligible windows: {code}/{name}")
    trace = []
    started = time.monotonic()
    index_seconds = started - index_started
    with stage(logger, f"select/{code}/{name}"):
        if selector == "linear":
            rows = replay_linear(matrix, refs, valid_candidates, budget, trace)
        else:
            rows = replay_rr(matrix, refs, valid_candidates, budget, absolute, trace)
        read_rows = len(refs) if selector == "linear" else min(len(refs), budget)
        if len(np.unique(rows)) != budget or np.any(rows < 0) or np.any(rows >= len(bank.source)):
            raise ValueError(f"Invalid selection budget or identity: {code}/{name}")
        publish_started = time.monotonic()
        with (dest / "rows.partial").open("wb") as stream:
            np.savez(stream, rows=rows, ids=bank.source.ids[rows])
        (dest / "rows.partial").replace(dest / "rows.npz")
        publish_seconds = time.monotonic() - publish_started
        elapsed = time.monotonic() - started
        shared = matrix_report["wall_seconds"]
        scaled_matrix = shared * read_rows / matrix_report["valid_reference_rows"]
        estimate = elapsed + index_seconds + scaled_matrix + matrix_report["reference_prepare_seconds"]
        trace_started = time.monotonic()
        write_json(dest / "replay-blocks.json", trace)
        trace_seconds = time.monotonic() - trace_started
        write_json(dest / "timing.json", dict(
            implementation=SCORE_VERSION, selector=selector, absolute=absolute,
            reference_rows_used=read_rows, reference_original_rows=requested.tolist(),
            replay_wall_seconds=elapsed, index_prepare_seconds=index_seconds,
            selection_write_seconds=publish_seconds, trace_write_seconds=trace_seconds,
            shared_matrix_wall_seconds=shared, source_bank_wall_seconds=bank.seconds,
            reference_prepare_wall_seconds=matrix_report["reference_prepare_seconds"],
            estimated_unshared_matrix_seconds=scaled_matrix,
            matrix_allocated_bytes=matrix_report["allocated_bytes"],
            estimated_standalone_warm_seconds=estimate,
            estimated_standalone_cold_seconds=estimate + bank.seconds))
        logger.info("stage=replay-timing task=%s replay=%s actual_seconds=%.3f estimated_warm_seconds=%.3f",
                    code, name, elapsed, estimate)
        complete(dest)


def matrices(root, bank, code, budget, logger, *, on_available=None):
    history, test, _, safe = task_data(code)
    folds = splits(history, test, safe)
    metadata = root / "selections" / code
    metadata.mkdir(parents=True, exist_ok=True)
    replace_or_check_json(metadata / "stage2-splits.json", dict(
        **{name + "_ids": (test if name in ("a", "b") else history).ids[rows].tolist()
           for name, rows in folds.items()},
        n=len(folds["b"]), history_overlap=len(np.intersect1d(folds["recent"], folds["early"]))))
    for reference, metric in product(("hist", "tst"), ("cos", "dot")):
        pool = history if reference == "hist" else test
        all_rows = np.arange(len(pool))
        uses = [(f"{reference}-{method}-{metric}", method, all_rows, False)
                for method in ("rr", "linear")]
        if metric == "cos" and reference == "hist":
            uses += [(f"s2-hist-{tag}-n", "rr", folds[tag], False) for tag in ("recent", "early")]
        if metric == "cos" and reference == "tst":
            uses += [(f"s2-ab-{tag}-{fold}", "rr", folds[fold], tag == "abs")
                     for tag, fold in product(("signed", "abs"), ("a", "b"))]
            if CORRECTED:
                uses += [(f"s2-ab-linear-{fold}", "linear", folds[fold], False) for fold in ("a", "b")]
        matrix_group(root, bank, code, reference, pool, metric, tuple(OPTIONS["score_checkpoints"]),
                     uses, budget, logger, on_available=on_available)
    matrix_group(root, bank, code, "hist", history, "cos", (OPTIONS["score_checkpoints"][0],),
                 [("hist-rr-cos-ckpt100", "rr", np.arange(len(history)), False)], budget, logger,
                 on_available=on_available)


def matrix_group(root, bank, code, reference, pool, metric, checkpoints, uses, budget, logger,
                 *, on_available=None):
    pending = [spec for spec in uses if not (selection_path(root, code, spec[0]) / ".complete").exists()]
    suffix = "" if len(checkpoints) > 1 else f"-ckpt{checkpoints[0]}"
    dest = root / "score-matrices" / code / f"{reference}-{metric}{suffix}"
    if pending:
        rows, report = build_matrix(root, bank, code, reference, pool, checkpoints, metric, dest, logger)
        matrix = np.load(dest / "scores.npy", mmap_mode="r", allow_pickle=False)
        valid = bank.valid(checkpoints)
        for name, selector, requested, absolute in pending:
            replay(root, bank, code, name, matrix, report, rows, requested, valid, budget,
                   selector, absolute, logger)
            if on_available is not None:
                on_available(code)
        del matrix
    if (dest / "matrix.json").exists() and not (dest / ".replayed").exists():
        (dest / ".replayed").touch()

