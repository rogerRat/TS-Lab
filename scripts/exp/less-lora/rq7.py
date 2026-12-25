"""Measure static alignment, finetuning drift, and warmup drift."""
from collections import defaultdict
from itertools import combinations, product
import argparse
import time

import numpy as np

from core import (
    ADAM, CONFIG, OPTIONS, OUT, SEEDS, TASKS, complete, fit, json, logger_for,
    run_workers, source_data, task_data, write_json,
)
from experiment import CombinedPool
from gradients import make_probe
from sgd_sgd import BLOCK_DIR, CHOSEN, measured, raw_shard, setup_gpu
from rq7_publish import publish

DEST = OUT / "followups/rq7-mechanism"
CODES = ("07", "10", "23", "26")
POINTS = (0, 10, 50, 100, 200, 500, 1000)
WARM_POINTS = tuple(range(0, 1001, 100))
BLOCK = "hist-block-cos-b32"
METHODS = ("random", "hist-linear-cos", "hist-rr-cos", "hist-block-cos-b16", BLOCK, "tst-rr-cos")
BUDGET = OPTIONS["budget"]


def cosine(left, right):
    denom = np.linalg.norm(left)*np.linalg.norm(right)
    if not denom:
        raise ValueError("Zero mean gradient direction")
    return float(np.clip(np.dot(left, right)/denom, -1, 1))


def source_rows(source, code, name, seed=0):
    if name == "random":
        path = OUT/f"s1-base-slct-rand-seed-{seed}"/code/"random-selection.npz"
        if not path.is_file():
            path = ADAM/f"s1-base-slct-rand-seed-{seed}"/code/"random-selection.npz"
    else:
        base = BLOCK_DIR if "-block-" in name else OUT
        path = base/"selections"/code/name/"rows.npz"
    with np.load(path, allow_pickle=False) as data:
        rows = data["rows"].copy()
        if rows.shape != (BUDGET,) or len(np.unique(rows)) != BUDGET or rows.min() < 0 or rows.max() >= len(source):
            raise ValueError(f"Invalid selected rows: {path}")
        np.testing.assert_array_equal(data["ids"], source.ids[rows])
    return rows


def cached_means(point, code):
    result = []
    for tag in ("hist", "tst"):
        with np.load(OUT/f"s01-grad-cache/ckpt-{point}"/code/f"{tag}.npz", allow_pickle=False) as data:
            if data["method"].item() != "sgd":
                raise ValueError("Expected raw reference gradients")
            result.append(data["sketches"].mean(axis=0, dtype=np.float64))
    return result


def static(source, logger):
    selections = {(code,name,seed): np.sort(source_rows(source,code,name,seed))
                  for code,name in product(TASKS,METHODS) for seed in (SEEDS if name=="random" else (0,))}
    records = []
    width = CONFIG["shard_rows"]
    for point in (100,500):
        sums = {key: np.zeros(CONFIG["projection_dimension"], np.float64) for key in selections}
        norm_sums = defaultdict(float)
        for first in range(0,len(source),width):
            last = min(first+width,len(source))
            with np.load(OUT/f"s01-grad-cache/ckpt-{point}/source/{first:08d}.npz",allow_pickle=False) as data:
                np.testing.assert_array_equal(data["ids"],source.ids[first:last])
                gradients = data["sketches"]
            norms = np.linalg.norm(gradients,axis=1)
            for key, rows in selections.items():
                a,b = np.searchsorted(rows,(first,last))
                indices = rows[a:b]-first
                if len(indices):
                    sums[key] += gradients[indices].sum(axis=0,dtype=np.float64)
                    norm_sums[key] += norms[indices].sum(dtype=np.float64)
            if first//width%16 == 0:
                logger.info("stage=static checkpoint=%d windows=%d/%d",point,last,len(source))
        refs = {code:cached_means(point,code) for code in TASKS}
        for (code,name,seed), vector in sums.items():
            hist,test = refs[code]
            records.append(dict(point=point,task=code,method=name,seed=seed,
                                to_history=cosine(vector,hist),to_test=cosine(vector,test),
                                norm_retention=float(np.linalg.norm(vector)/norm_sums[(code,name,seed)])))
    return records


def mean_probe(probe, pool):
    total = np.zeros(CONFIG["projection_dimension"], np.float64)
    for first in range(0, len(pool), 256):
        sketches = raw_shard(probe,pool,first,min(first+256,len(pool)),CONFIG["gradient_batch"])
        total += sketches.sum(axis=0,dtype=np.float64)
    return total/len(pool)


def drift_worker(jobs, rank, lr, worker):
    setup_gpu()
    logger = logger_for(f"rq7-drift-{worker}")
    source = source_data()
    for code, name in jobs:
        dest = DEST/"drift"/code/name
        dest.mkdir(parents=True,exist_ok=True)
        if (dest/".complete").is_file():
            continue
        hist,test,_,_ = task_data(code)
        rows = source_rows(source,code,"random" if name=="union-rand" else BLOCK)
        fit(CombinedPool(hist,source.subset(rows)),dest/"training",rank,lr,0,logger,
            steps=1000,warmup_steps=POINTS,pure_sgd=True)
        g100,g500 = [cached_means(p,code)[0] for p in (100,500)]
        for point in POINTS:
            path = dest/f"step-{point}.json"
            if path.is_file():
                continue
            logger.info("stage=drift task=%s arm=%s step=%d",code,name,point)
            probe = make_probe(dest/"training",point,rank,lr,raw=True)
            h,t = mean_probe(probe,hist),mean_probe(probe,test)
            del probe
            write_json(path,dict(task=code,arm=name,step=point,to_100=cosine(h,g100),
                                 to_500=cosine(h,g500),history_to_test=cosine(h,t)))
        complete(dest)


def drift(rank, lr):
    jobs = list(product(CODES,("union-rand","union-hist-block-cos-b32")))
    run_workers(drift_worker,[(jobs[k::4],rank,lr,k) for k in range(4)])
    return [json.loads((DEST/"drift"/code/name/f"step-{point}.json").read_text())
            for (code,name),point in product(jobs,POINTS)]


def sample(pool, count, seed):
    rows = np.sort(np.random.default_rng(seed).choice(len(pool), min(count,len(pool)),replace=False))
    return pool.subset(rows)


def warm_worker(points, rank, lr, worker):
    setup_gpu()
    logger = logger_for(f"rq7-warmup-{worker}")
    source = sample(source_data(),1000,0)
    cohorts = {"source":[source],"hist":[],"tst":[]}
    for code in CODES:
        h,t,_,_ = task_data(code)
        for key,pool in (("hist",h),("tst",t)):
            cohorts[key].append(sample(pool,128,[0,int(code),int(key=="tst")]))
    for point in points:
        path = DEST/"warmup"/f"projection-{point}.npz"
        if path.is_file():
            continue
        logger.info("stage=warmup-projection checkpoint=%d",point)
        probe = make_probe(DEST/"warmup"/"training",point,rank,lr,raw=True)
        sketches = {key:np.concatenate([raw_shard(probe,pool,0,len(pool),CONFIG["gradient_batch"])
                                        for pool in pools]) for key,pools in cohorts.items()}
        for key,pools in cohorts.items():
            sketches[f"{key}_ids"] = np.concatenate([pool.ids for pool in pools])
        partial = path.with_suffix(".partial")
        with partial.open("wb") as stream:
            np.savez(stream,**sketches)
        partial.replace(path)
        del probe


def warm(source, chosen, logger):
    rank,lr = chosen["rank"],chosen["learning_rate"]
    fit(source,DEST/"warmup"/"training",rank,lr,CONFIG["warmup_seed"],logger,
        steps=1000,warmup_steps=WARM_POINTS)
    run_workers(warm_worker,[(WARM_POINTS[i::4],rank,lr,i) for i in range(4)])
    records = []
    for a,b in combinations(WARM_POINTS,2):
        with np.load(DEST/"warmup"/f"projection-{a}.npz") as left, np.load(DEST/"warmup"/f"projection-{b}.npz") as right:
            for key in ("source","hist","tst"):
                np.testing.assert_array_equal(left[f"{key}_ids"],right[f"{key}_ids"])
                x,y = left[key].astype(np.float64),right[key].astype(np.float64)
                norms = np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
                valid = norms>0
                c = np.clip(np.einsum("ij,ij->i",x[valid],y[valid])/norms[valid],-1,1)
                records.append(dict(cohort=key,left=a,right=b,n=int(valid.sum()),zero=int((~valid).sum()),
                                    mean=float(c.mean()),median=float(np.median(c)),sd=float(c.std()),
                                    p05=float(np.quantile(c,.05)),p95=float(np.quantile(c,.95)),
                                    below_02=float(np.mean(c<.2)),negative=float(np.mean(c<0))))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    logger = logger_for("rq7")
    setup_gpu()
    source = source_data()
    chosen = json.loads(CHOSEN.read_text())
    if args.verify:
        for code,name in product(TASKS,METHODS):
            source_rows(source,code,name)
        for point,code in product((100,500),CODES):
            cached_means(point,code)
        logger.info("stage=verified selections=%d tasks=%d",len(TASKS)*len(METHODS),len(TASKS))
        return
    if not (OUT/".complete").is_file():
        raise RuntimeError("RQ6 must complete before RQ7")
    DEST.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    r6 = json.loads((OUT/"contract.json").read_text())["chosen"]
    preflight = DEST/"preflight"
    if not (preflight/".complete").is_file():
        with measured(DEST,"preflight",logger):
            sample = source.subset(np.arange(64))
            fit(sample,preflight/"training",r6["rank"],r6["learning_rate"],0,logger,
                steps=2,warmup_steps=(0,1,2),pure_sgd=True)
            for step in (0,1,2):
                probe = make_probe(preflight/"training",step,r6["rank"],r6["learning_rate"],raw=True)
                mean_probe(probe,sample.subset(np.arange(8)))
                del probe
            complete(preflight)
    for name, work in (("static",lambda:static(source,logger)),
                       ("drift",lambda:drift(r6["rank"],r6["learning_rate"])),
                       ("warmup",lambda:warm(source,chosen,logger))):
        path = DEST/f"{name}.json"
        if not path.is_file():
            with measured(DEST,name,logger):
                write_json(path,work())
    publish(DEST,time.monotonic()-start)
    complete(DEST)


if __name__ == "__main__":
    main()
