"""Audit raw LoRA gradients and controlled Linear-Cos side transformations."""
import argparse
from itertools import combinations, product
import json
import multiprocessing as mp
import shutil
import signal
import time

import numpy as np
import torch

from audit import DOMAINS
from core import (
    CONFIG, OPTIONS, OUT, TASKS, complete, format_duration, logger_for, replace_or_check_json,
    run_workers, source_data, stage, task_data, write_json,
)
from gradients import make_probe
from scoring import ranked_prefix

DEST = OUT / "s01-raw-linear-audit"
CHECKPOINTS = tuple(OPTIONS["score_checkpoints"])
REFERENCES = ("hist", "tst")
VARIANTS = ("adam-adam", "adam-raw", "raw-raw")
DOMAINS_BY_TASK = {code: name for name, codes in DOMAINS.items() for code in codes}


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez(stream, **arrays)
    partial.replace(path)


def projected(pool, indices, probe):
    output = np.empty((len(indices), CONFIG["projection_dimension"]), dtype=np.float32)
    for start in range(0, len(indices), CONFIG["gradient_batch"]):
        end = min(start + CONFIG["gradient_batch"], len(indices))
        losses, output[start:end] = probe._batched_gradient_sketch(pool[indices[start:end]])
        if not np.isfinite(losses).all() or not np.isfinite(output[start:end]).all():
            raise ValueError("Nonfinite raw loss gradient")
    return output


def sums(matrix):
    total = np.zeros(matrix.shape[1], dtype=np.float64)
    unit = np.zeros_like(total)
    count = 0
    for start in range(0, len(matrix), 512):
        block = matrix[start:start+512].astype(np.float64)
        norms = np.linalg.norm(block, axis=1)
        valid = norms > 0
        block = block[valid]
        total += block.sum(0)
        unit += (block / norms[valid, None]).sum(0)
        count += len(block)
    if not count:
        raise ValueError("No valid gradients in the reference set")
    return total, unit, count


def reference_worker(root, chosen, jobs, cursor, done, total, index, smoke):
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    torch.set_num_threads(1)
    logger = logger_for(f"raw-ref-{index}")
    started = time.monotonic()
    previous, probe = None, None
    while True:
        with cursor.get_lock():
            i = cursor.value
            if i >= len(jobs):
                break
            cursor.value += 1
        checkpoint, code = jobs[i]
        if previous != checkpoint:
            probe = None
            probe, _ = make_probe(OUT / "s00-warmup-selfcos", checkpoint,
                                  chosen["rank"], chosen["learning_rate"])
            del _
            previous = checkpoint
        history, test, _, _ = task_data(code)
        for label, pool in zip(REFERENCES, (history, test)):
            rows = np.arange(min(24, len(pool)) if smoke else len(pool))
            target = root / "reference-moments" / f"ckpt-{checkpoint}" / code / f"{label}.npz"
            if not target.exists():
                begun = time.monotonic()
                with stage(logger, f"raw-reference/{checkpoint}/{code}/{label}"):
                    raw = projected(pool, rows, probe)
                    projection_seconds = time.monotonic() - begun
                    old = OUT / "s01-grad-cache" / f"ckpt-{checkpoint}" / code / f"{label}.npz"
                    with np.load(old, allow_pickle=False) as adam:
                        if not np.array_equal(adam["ids"], pool.ids):
                            raise ValueError(f"Reference IDs changed: {old}")
                        # The cached Adam displacement has negative descent sign.
                        _, adam_unit, adam_count = sums(-adam["sketches"][rows])
                    raw_sum, raw_unit, raw_count = sums(raw)
                    save_npz(target, raw_sum=raw_sum, raw_unit=raw_unit, raw_count=raw_count,
                             adam_unit=adam_unit, adam_count=adam_count,
                             windows=len(rows), projection_seconds=projection_seconds,
                             elapsed_seconds=time.monotonic()-begun)
            with done.get_lock():
                done.value += len(rows)
                completed = done.value
            elapsed = time.monotonic() - started
            logger.info("stage=raw-reference-progress windows=%d/%d eta=%s", completed, total,
                        format_duration(elapsed*(total-completed)/completed))


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    q = np.quantile(values, (.1,.5,.9))
    return dict(n=len(values), mean=float(values.mean()), p10=float(q[0]), median=float(q[1]),
                p90=float(q[2]), min=float(values.min()), max=float(values.max()))


def geometry(root, codes):
    for checkpoint in CHECKPOINTS:
        vectors = {}
        for code in codes:
            base = root / "reference-moments" / f"ckpt-{checkpoint}" / code
            parts = []
            for reference in REFERENCES:
                with np.load(base / f"{reference}.npz", allow_pickle=False) as data:
                    parts.append((data["raw_sum"], data["raw_unit"], int(data["raw_count"])))
            for scope, part in zip((*REFERENCES, "hist+tst"), (*parts, tuple(a+b for a,b in zip(*parts)))):
                for mode, vector in zip(("raw-mean","unit-window-mean"), part[:2]):
                    norm = np.linalg.norm(vector)
                    if not norm:
                        raise ValueError(f"Zero centroid norm: {checkpoint}/{code}/{scope}")
                    vectors.setdefault(f"{scope}/{mode}", []).append(vector/norm)
        sections = {}
        for key, rows in vectors.items():
            matrix = np.stack(rows)
            cos = np.clip(matrix @ matrix.T, -1, 1)
            pairs = [dict(left=codes[i],right=codes[j],cosine=float(cos[i,j]),
                          same_domain=DOMAINS_BY_TASK[codes[i]] == DOMAINS_BY_TASK[codes[j]])
                     for i,j in combinations(range(len(codes)),2)]
            summary = {"all":distribution([p["cosine"] for p in pairs])}
            for key_domain, same in (("same-domain",True),("different-domain",False)):
                group = [p["cosine"] for p in pairs if p["same_domain"]==same]
                if group:
                    summary[key_domain] = distribution(group)
            sections[key] = dict(summary=summary, pairs=pairs)
        write_json(root / f"raw-centroids-ckpt-{checkpoint}.json", sections)


def bank(root, checkpoint, codes, kind):
    data = []
    for code, reference in product(codes, REFERENCES):
        path = root / "reference-moments" / f"ckpt-{checkpoint}" / code / f"{reference}.npz"
        with np.load(path, allow_pickle=False) as record:
            data.append(record[f"{kind}_unit"] / int(record[f"{kind}_count"]))
    return torch.from_numpy(np.asarray(data,dtype=np.float32)).cuda()


def cosine_scores(matrix, centroids, negate=False):
    raw = torch.from_numpy(matrix).cuda()
    if negate:
        raw.neg_()
    norms = torch.linalg.vector_norm(raw,dim=1)
    eligible = norms > 0
    unit = raw / torch.where(eligible,norms,1.0)[:,None]
    return tuple((unit @ vector.T).masked_fill_(~eligible[:,None], -torch.inf).cpu().numpy()
                 for vector in centroids)


def source_worker(root, chosen, codes, jobs, cursor, done, total, index, kind, smoke):
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    logger = logger_for(f"raw-source-{kind}-{index}")
    source = source_data()
    started = time.monotonic()
    previous, probe = None, None
    while True:
        with cursor.get_lock():
            i = cursor.value
            if i >= len(jobs):
                break
            cursor.value += 1
        checkpoint, start, stop = jobs[i]
        if previous != checkpoint:
            probe = None
            raw_means = bank(root,checkpoint,codes,"raw")
            if kind == "adam":
                adam_means = bank(root,checkpoint,codes,"adam")
            else:
                probe, _ = make_probe(OUT / "s00-warmup-selfcos",checkpoint,
                                      chosen["rank"],chosen["learning_rate"])
                del _
            previous = checkpoint
        target = root / "source-scores" / kind / f"ckpt-{checkpoint}" / f"{start:08d}.npz"
        if not target.exists():
            begun = time.monotonic()
            if kind == "adam":
                path = OUT / "s01-grad-cache" / f"ckpt-{checkpoint}" / "source" / f"{start:08d}.npz"
                with np.load(path,allow_pickle=False) as block:
                    if not np.array_equal(block["ids"][:stop-start],source.ids[start:stop]):
                        raise ValueError(f"Candidate IDs changed: {path}")
                    matrix = block["sketches"][:stop-start]
                prepare_seconds = time.monotonic()-begun
                aa, ar = cosine_scores(matrix, (adam_means,raw_means), negate=True)
                scored = {"adam-adam":aa, "adam-raw":ar}
            else:
                matrix = projected(source,np.arange(start,stop),probe)
                prepare_seconds = time.monotonic()-begun
                rr, = cosine_scores(matrix,(raw_means,))
                scored = {"raw-raw":rr}
            save_npz(target,ids=source.ids[start:stop],preparation_seconds=prepare_seconds,
                     wall_seconds=time.monotonic()-begun,**scored)
        with done.get_lock():
            done.value += stop-start
            finished = done.value
        elapsed = time.monotonic()-started
        logger.info("stage=raw-source-progress kind=%s windows=%d/%d eta=%s",kind,finished,total,
                    format_duration(elapsed*(total-finished)/finished))


def run_jobs(handler, args, jobs, total, workers, suffix=()):
    context = mp.get_context("spawn")
    cursor, done = context.Value("i",0), context.Value("i",0)
    run_workers(handler, [(*args,jobs,cursor,done,total,index,*suffix)
                          for index in range(min(workers,len(jobs)))])
    if done.value != total:
        raise RuntimeError(f"Completed {done.value} windows, expected {total}")


def summarize_selection(root, codes, count, budget, variants, compare_bf16):
    source = source_data()
    block_size = CONFIG["shard_rows"]
    stats = {}
    for variant in variants:
        kind = "raw" if variant == "raw-raw" else "adam"
        scores = np.zeros((count,len(codes)*2),dtype=np.float32)
        for checkpoint, start in product(CHECKPOINTS,range(0,count,block_size)):
            stop = min(start+block_size,count)
            path = root / "source-scores" / kind / f"ckpt-{checkpoint}" / f"{start:08d}.npz"
            with np.load(path,allow_pickle=False) as block:
                if not np.array_equal(block["ids"],source.ids[start:stop]):
                    raise ValueError(f"Candidate identity differs during score aggregation: {path}")
                scores[start:stop] += block[variant] * .5
        for reference_index, reference in enumerate(REFERENCES):
            rows = []
            for task_index, code in enumerate(codes):
                column = scores[:,task_index*2+reference_index]
                if np.isfinite(column).sum()<budget:
                    raise ValueError(f"Insufficient eligible candidates: {code}/{variant}")
                selected = ranked_prefix(column,budget)
                rows.append(selected)
                save_npz(root / "selections" / variant / reference / f"{code}.npz",
                         rows=selected, ids=source.ids[selected])
            distinct, frequencies = np.unique(np.concatenate(rows),return_counts=True)
            pairs = [dict(left=codes[i],right=codes[j],fraction=int(np.intersect1d(
                     rows[i],rows[j],assume_unique=True).size)/budget)
                     for i,j in combinations(range(len(codes)),2)]
            data = dict(pairwise=distribution([p["fraction"] for p in pairs]), task_pairs=pairs,
                        distinct_windows=len(distinct), in_all_tasks=int((frequencies==len(codes)).sum()))
            if compare_bf16 and variant=="adam-adam":
                overlap = []
                for code, actual in zip(codes,rows):
                    with np.load(OUT/"selections"/code/f"{reference}-linear-cos"/"rows.npz",
                                 allow_pickle=False) as baseline:
                        overlap.append(len(np.intersect1d(actual,baseline["rows"],assume_unique=True))/budget)
                data["same_task_overlap_with_formal_bf16"] = distribution(overlap)
            stats[f"{variant}/{reference}"] = data
        del scores
    return stats


def publish_summary(root, result, state):
    direction = {}
    for checkpoint in CHECKPOINTS:
        data = json.loads((root/f"raw-centroids-ckpt-{checkpoint}.json").read_text())
        direction[f"ckpt-{checkpoint}"] = {k: v["summary"] for k,v in data.items()}
    overlap = {key: {k:v for k,v in row.items() if k != "task_pairs"}
               for key,row in result.items()}
    write_json(root/"summary.json", dict(state=state, cross_task_raw_cosine=direction,
                                        linear_cos_selection_overlap=overlap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","early","raw"))
    parser.add_argument("--workers",type=int,default=None)
    args = parser.parse_args()
    smoke = args.mode=="smoke"
    workers = args.workers if args.workers is not None else (4 if args.mode=="raw" else 2)
    if workers<1:
        parser.error("Workers must be positive")
    torch.set_num_threads(1)
    logger = logger_for(f"raw-linear-{args.mode}")
    root = DEST / "smoke" if smoke else DEST
    root.mkdir(parents=True,exist_ok=True)
    chosen = json.loads((OUT/"s00-lora-calib/chosen.json").read_text())
    codes = ["06","07"] if smoke else list(TASKS)
    count = 512 if smoke else OPTIONS["source_windows"]
    budget = 48 if smoke else OPTIONS["budget"]
    replace_or_check_json(root/"protocol.json",dict(
        checkpoints=list(CHECKPOINTS),codes=codes,source_windows=count,budget=budget,
        chosen=chosen,score_dtype="float32",projection="frozen CountSketch",
        sign="positive loss gradient and positive Adam preconditioned direction",
        comparison="mean of per-window projected cosine, equal checkpoint weights",
        scope="geometry and selection overlap, no training"))
    begun = time.monotonic()
    logger.info("stage=config mode=%s workers=%d candidates=%d budget=%d tasks=%d output=%s",
                args.mode,workers,count,budget,len(codes),root)
    status = root/"status.json"
    try:
        if shutil.disk_usage(root).free<8*2**30:
            raise RuntimeError("Insufficient disk space for compact scoring results")
        if args.mode!="raw":
            write_json(status,dict(stage="references",state="running"))
            total = len(CHECKPOINTS)*sum(min(TASKS[code][k],24) if smoke else TASKS[code][k]
                                        for code in codes for k in ("history","test"))
            with stage(logger,"raw-reference-projection"):
                run_jobs(reference_worker,(root,chosen),list(product(CHECKPOINTS,codes)),total,workers,(smoke,))
            with stage(logger,"raw-cross-task-geometry"):
                geometry(root,codes)
            write_json(status,dict(stage="adam-source-scoring",state="running"))
        elif not (root/"early.complete").is_file():
            raise RuntimeError("Raw candidate phase requires the completed early phase")
        jobs = [(checkpoint,start,min(start+CONFIG["shard_rows"],count))
                for checkpoint,start in product(CHECKPOINTS,range(0,count,CONFIG["shard_rows"]))]
        kinds = ("adam","raw") if smoke else (args.mode if args.mode=="raw" else "adam",)
        for kind in kinds:
            write_json(status,dict(stage=f"{kind}-source-scoring",state="running"))
            with stage(logger,f"source-scoring/{kind}"):
                run_jobs(source_worker,(root,chosen,codes),jobs,len(CHECKPOINTS)*count,workers,(kind,smoke))
        with stage(logger,"linear-selection-overlap"):
            if args.mode=="early":
                variants = VARIANTS[:2]
                result = summarize_selection(root,codes,count,budget,variants,True)
                write_json(root/"early-overlap.json",result)
                publish_summary(root,result,"early-complete")
                (root/"early.complete").touch()
                write_json(status,dict(stage="raw-source-scoring",state="waiting-for-formal-lock"))
            else:
                variants = VARIANTS if smoke else ("raw-raw",)
                result = summarize_selection(root,codes,count,budget,variants,not smoke)
                if not smoke:
                    result = {**json.loads((root/"early-overlap.json").read_text()),**result}
                write_json(root/"final-overlap.json",result)
                publish_summary(root,result,"complete")
                complete(root)
                write_json(status,dict(state="complete"))
    except BaseException as error:
        write_json(status,dict(state="failed",mode=args.mode,error=repr(error)))
        raise
    logger.info("stage=summary mode=%s output=%s elapsed=%s",args.mode,root,
                format_duration(time.monotonic()-begun))


if __name__ == "__main__":
    main()

