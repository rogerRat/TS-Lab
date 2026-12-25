"""Replay Linear-Cos and exact RR-Cos for the Adam moment ablation."""
import argparse
from itertools import combinations
import json
import shutil
import signal
import time

import numpy as np
import torch

from adam_mt_audit import CODES, DEST, bf16_bits
from core import CONFIG, OPTIONS, OUT, complete, format_duration, logger_for, source_data, stage, write_json
from moment_table import publish_table
from moment_projection import KINDS, MomentProjection
from raw_linear_audit import distribution, run_jobs, save_npz
from scoring import ranked_prefix, round_robin

VARIANTS={"a-adam-raw":("adam","raw"),"b-v-only":("v-only","v-only"),"c-raw-raw":("raw","raw")}


def raw_source_worker(root,chosen,kinds,jobs,cursor,done,total,index):
    signal.signal(signal.SIGINT,signal.default_int_handler)
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    torch.set_num_threads(1)
    logger=logger_for(f"adam-mt-source-{index}")
    source=source_data()
    probe=MomentProjection(100,chosen)
    started=time.monotonic()
    while True:
        with cursor.get_lock():
            current=cursor.value
            if current>=len(jobs):
                break
            cursor.value+=1
        start,stop=jobs[current]
        paths={kind:root/"source-scratch"/kind/f"{start:08d}.npz" for kind in kinds}
        pending=tuple(kind for kind,path in paths.items() if not path.exists())
        if pending:
            begin=time.monotonic()
            projected=probe.project(source,np.arange(start,stop),pending)
            for kind,vectors in projected.items():
                save_npz(paths[kind],bits=bf16_bits(vectors),ids=source.ids[start:stop],
                         wall_seconds=time.monotonic()-begin)
        with done.get_lock():
            done.value+=stop-start
            finished=done.value
        elapsed=time.monotonic()-started
        logger.info("stage=moment-candidate-progress windows=%d/%d eta=%s",finished,total,
                    format_duration(elapsed*(total-finished)/finished))


def load_bank(root,source,count,kind):
    bank=torch.empty((count,CONFIG["projection_dimension"]),dtype=torch.bfloat16,device="cuda")
    norms=torch.empty(count,dtype=torch.float32,device="cuda")
    for start in range(0,count,CONFIG["shard_rows"]):
        stop=min(start+CONFIG["shard_rows"],count)
        if kind=="adam":
            path=OUT/"s01-grad-cache/ckpt-100/source"/f"{start:08d}.npz"
        else:
            path=root/"source-scratch"/kind/f"{start:08d}.npz"
        with np.load(path,allow_pickle=False) as data:
            if not np.array_equal(data["ids"][:stop-start],source.ids[start:stop]):
                raise ValueError(f"Candidate IDs differ: {path}")
            values=(-torch.from_numpy(data["sketches"][:stop-start])) if kind=="adam" else (
                torch.from_numpy(data["bits"]).view(torch.bfloat16))
            bank[start:stop].copy_(values)
        norms[start:stop]=torch.linalg.vector_norm(bank[start:stop].float(),dim=1)
    return bank,norms


def reference(root,code,kind):
    f=root/"references/ckpt-100"/code/"hist.npz"
    with np.load(f,allow_pickle=False) as data:
        raw=torch.from_numpy(data["raw_bf16"]).view(torch.bfloat16).cuda()
        scaled=torch.from_numpy(data["v_only_bf16"]).view(torch.bfloat16).cuda()
    raw_norm=torch.linalg.vector_norm(raw.float(),dim=1)
    v_norm=torch.linalg.vector_norm(scaled.float(),dim=1)
    keep=(raw_norm>0)&(v_norm>0)
    vectors,norms=(raw,raw_norm) if kind=="raw" else (scaled,v_norm)
    if not bool(keep.any()):
        raise ValueError(f"No common nonzero references: {code}")
    return vectors[keep],norms[keep]


def score_rows(bank,scales,valid,refs,ref_norm):
    score=torch.mm(refs,bank.T).float()
    score.div_(ref_norm[:,None]).div_(scales).clamp_(-1,1)
    return score.to(torch.bfloat16)


def replay_both(bank,norms,refs,ref_norm,budget,logger,label):
    count=len(bank)
    active=min(len(refs),budget)
    valid=norms>0
    if int(valid.sum())<budget:
        raise ValueError("Fewer valid source rows than budget")
    scales=torch.where(valid,norms,1.0)
    total=torch.zeros(count,device="cuda",dtype=torch.float32)
    ranks=np.empty((active,budget),dtype=np.int32)
    bits=count.bit_length()
    mask=(1<<bits)-1
    tie=mask-torch.arange(count,device="cuda",dtype=torch.int64)
    scored_seconds, replay_seconds = 0.,0.
    begun=time.monotonic()
    step=8
    for start in range(0,len(refs),step):
        stop=min(start+step,len(refs))
        now=time.monotonic()
        score=score_rows(bank,scales,valid,refs[start:stop],ref_norm[start:stop])
        torch.cuda.synchronize()
        replay_started=time.monotonic()
        scored_seconds+=replay_started-now
        total+=score.float().sum(dim=0)
        if start<active:
            end=min(stop,active)
            raw=score[:end-start].view(torch.int16).to(torch.int32)
            magnitude=raw&0x7fff
            ordered=torch.where(magnitude==0,0,torch.where(raw<0,raw^0x7fff,raw))
            keys=((ordered.to(torch.int64)<<bits)|tie).masked_fill_(~valid,torch.iinfo(torch.int64).min)
            best=torch.topk(keys,budget,dim=1).values
            ranks[start:end]=(mask-(best&mask)).cpu().numpy()
        torch.cuda.synchronize()
        replay_seconds+=time.monotonic()-replay_started
        if start==0 or stop==len(refs) or stop%1024==0:
            elapsed=time.monotonic()-begun
            logger.info("stage=moment-selection-progress task=%s references=%d/%d eta=%s",label,stop,len(refs),
                        format_duration(elapsed*(len(refs)-stop)/stop))
    now=time.monotonic()
    linear=ranked_prefix(total.div_(len(refs)).masked_fill_(~valid,-torch.inf).cpu().numpy(),budget)
    rr=round_robin(ranks,count,budget)
    replay_seconds+=time.monotonic()-now
    return dict(linear=linear,rr=rr),dict(scoring_seconds=scored_seconds,replay_seconds=replay_seconds,
                                         wall_seconds=time.monotonic()-begun,reference_rows=len(refs),
                                         rr_active_rows=active,candidate_rows=count)


def variant_summary(root,variant,codes,budget):
    result={}
    for method in ("linear","rr"):
        by_task={}
        for code in codes:
            with np.load(root/"selections"/variant/code/f"{method}.npz",allow_pickle=False) as data:
                by_task[code]=data["rows"]
        stacked=np.concatenate(list(by_task.values()))
        _,freq=np.unique(stacked,return_counts=True)
        pairs=[dict(first=a,second=b,intersection=int(np.intersect1d(
                    by_task[a],by_task[b],assume_unique=True).size))
               for a,b in combinations(codes,2)]
        result[method]=dict(
            pairwise_overlap_fraction=distribution([row["intersection"]/budget for row in pairs]),
            shared_by_all_tasks=int((freq==len(codes)).sum()),distinct_windows=len(freq),pairs=pairs)
    return result


def run_variant(root,source,count,codes,budget,name,logger):
    output=root/"selections"/name
    if (output/".complete").is_file():
        return
    candidate,ref_kind=VARIANTS[name]
    with stage(logger,f"candidate-bank/{name}"):
        bank,norms=load_bank(root,source,count,candidate)
    for code in codes:
        path=output/code
        if (path/".complete").is_file():
            continue
        with stage(logger,f"moment-replay/{name}/{code}"):
            refs,ref_norm=reference(root,code,ref_kind)
            chosen,timing=replay_both(bank,norms,refs,ref_norm,budget,logger,f"{name}/{code}")
            for method,rows in chosen.items():
                if len(np.unique(rows))!=budget or np.any((rows<0)|(rows>=count)):
                    raise ValueError("The replay did not return a valid selection")
                save_npz(path/f"{method}.npz",rows=rows,ids=source.ids[rows])
            write_json(path/"timing.json",timing)
            complete(path)
    del bank,norms
    torch.cuda.empty_cache()
    write_json(output/"overlap.json",variant_summary(root,name,codes,budget))
    complete(output)
    publish_table(root)


def candidate_jobs(root,chosen,kinds,count,workers):
    jobs=[(start,min(start+CONFIG["shard_rows"],count)) for start in range(0,count,CONFIG["shard_rows"])]
    run_jobs(raw_source_worker,(root,chosen,kinds),jobs,count,workers)


def release_scratch(root,kind):
    folder=root/"source-scratch"/kind
    for file in folder.glob("*.npz"):
        file.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","adam","raw"))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.workers<1:
        parser.error("Workers must be positive")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    smoke=args.mode=="smoke"
    root=DEST/"smoke" if smoke else DEST
    logger=logger_for("adam-mt-selection")
    if not (root/"geometry.complete").is_file():
        raise RuntimeError("Reference ablation has not completed")
    source=source_data()
    count=512 if smoke else OPTIONS["source_windows"]
    budget=48 if smoke else OPTIONS["budget"]
    codes=("06","07") if smoke else CODES
    chosen=json.loads((OUT/"s00-lora-calib/chosen.json").read_text())
    status=root/"status.json"
    started=time.monotonic()
    logger.info("stage=config mode=%s tasks=%s checkpoint=100 budget=%d candidates=%d workers=%d",
                args.mode,codes,budget,count,args.workers)
    try:
        if args.mode in ("smoke","adam"):
            write_json(status,dict(state="running",stage="A-adam-raw"))
            run_variant(root,source,count,codes,budget,"a-adam-raw",logger)
        if args.mode in ("smoke","raw"):
            write_json(status,dict(state="running",stage="B-C"))
            variants=[(name,VARIANTS[name][0]) for name in ("b-v-only","c-raw-raw")
                      if not (root/"selections"/name/".complete").is_file()]
            kinds=tuple(kind for kind in KINDS if any(kind==x[1] for x in variants))
            required=count*CONFIG["projection_dimension"]*2
            cushion=4*2**30
            if kinds and shutil.disk_usage(root).free>=required*len(kinds)+cushion:
                with stage(logger,"shared-raw-v-only-candidates"):
                    candidate_jobs(root,chosen,kinds,count,args.workers)
            for name,kind in variants:
                scratch=root/"source-scratch"/kind
                missing=count*CONFIG["projection_dimension"]*2-sum(
                    file.stat().st_size for file in scratch.glob("*.npz"))
                if shutil.disk_usage(root).free<max(0,missing)+cushion:
                    raise RuntimeError(f"Insufficient independent scratch space for {kind}")
                with stage(logger,f"candidate-projection/{name}"):
                    candidate_jobs(root,chosen,(kind,),count,args.workers)
                run_variant(root,source,count,codes,budget,name,logger)
                release_scratch(root,kind)
        comparisons={}
        for name in VARIANTS:
            path=root/"selections"/name/"overlap.json"
            if path.exists():
                comparisons[name]=json.loads(path.read_text())
        write_json(root/"selection-overlap.json",comparisons)
        if len(comparisons)==3:
            complete(root)
            write_json(status,dict(state="complete"))
        else:
            write_json(status,dict(state="waiting-for-gpu-lock",stage="B-C"))
    except BaseException as error:
        write_json(status,dict(state="failed",stage=args.mode,error=repr(error)))
        raise
    logger.info("stage=summary output=%s elapsed=%s",root,format_duration(time.monotonic()-started))


if __name__=="__main__":
    main()

