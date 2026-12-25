"""Zero-training ablation of the Adam first moment in reference geometry."""
import argparse
from itertools import combinations, product
import json
import signal
import time

import numpy as np
import torch

from core import CONFIG, OUT, TASKS, format_duration, logger_for, stage, task_data, write_json
from moment_table import publish_table
from moment_projection import MomentProjection
from raw_linear_audit import distribution, run_jobs, save_npz, sums

DEST = OUT / "s01-grad-audit/adam-mt-ablation"
CODES = tuple(f"{i:02d}" for i in range(1,9))
CHECKPOINTS = (100,500)
LABELS = ("raw","v-only","adam","m-component")
REFERENCES = ("hist","tst")


def bf16_bits(matrix):
    return torch.from_numpy(matrix).to(torch.bfloat16).view(torch.int16).numpy()


def worker(root, chosen, jobs, cursor, done, total, index, limit):
    signal.signal(signal.SIGINT,signal.default_int_handler)
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    torch.set_num_threads(1)
    logger = logger_for(f"adam-mt-ref-{index}")
    started = time.monotonic()
    previous, probe = None, None
    while True:
        with cursor.get_lock():
            i=cursor.value
            if i>=len(jobs):
                break
            cursor.value+=1
        checkpoint,code=jobs[i]
        if previous != checkpoint:
            probe=None
            probe=MomentProjection(checkpoint,chosen)
            previous=checkpoint
        history,test,_,_=task_data(code)
        for reference,pool in zip(REFERENCES,(history,test)):
            size=min(limit,len(pool)) if limit else len(pool)
            rows=np.linspace(0,len(pool)-1,size,dtype=np.int64)
            dest=root/"references"/f"ckpt-{checkpoint}"/code/f"{reference}.npz"
            if not dest.exists():
                begun=time.monotonic()
                with stage(logger,f"moments/{checkpoint}/{code}/{reference}"):
                    result=probe.project(pool,rows)
                    projected=time.monotonic()
                    original=OUT/"s01-grad-cache"/f"ckpt-{checkpoint}"/code/f"{reference}.npz"
                    with np.load(original,allow_pickle=False) as old:
                        if not np.array_equal(old["ids"],pool.ids):
                            raise ValueError(f"Reference IDs changed: {code}/{reference}")
                        adam=-old["sketches"][rows]/np.float32(chosen["learning_rate"])
                    raw,v_only=(result[k] for k in ("raw","v-only"))
                    m_scale=np.float32((1-probe.adam.beta1)/probe.adam.bias1)
                    m_component=adam-m_scale*v_only
                    fields={}
                    for label,matrix in zip(LABELS,(raw,v_only,adam,m_component)):
                        raw_sum,unit_sum,count=sums(matrix)
                        fields.update({f"{label}_sum":raw_sum,f"{label}_unit":unit_sum,f"{label}_count":count})
                    if checkpoint==100 and reference=="hist":
                        fields.update(raw_bf16=bf16_bits(raw),v_only_bf16=bf16_bits(v_only),
                                      ids=pool.ids[rows])
                    save_npz(dest, windows=size, anchor=probe.zero_input_anchor(),
                             project_seconds=projected-begun, wall_seconds=time.monotonic()-begun, **fields)
            with done.get_lock():
                done.value+=size
                completed=done.value
            elapsed=time.monotonic()-started
            logger.info("stage=moment-geometry-progress windows=%d/%d eta=%s",completed,total,
                        format_duration(elapsed*(total-completed)/completed))


def summarize(root,codes,checkpoints):
    reports={}
    for checkpoint in checkpoints:
        centroids={}
        for code in codes:
            parts=[]
            for reference in REFERENCES:
                path=root/"references"/f"ckpt-{checkpoint}"/code/f"{reference}.npz"
                with np.load(path,allow_pickle=False) as data:
                    parts.append({(label,mode):data[f"{label}_{mode}"]
                                  for label,mode in product(LABELS,("sum","unit"))})
                    anchor=data["anchor"]
            combined={key:parts[0][key]+parts[1][key] for key in parts[0]}
            for scope,part in zip((*REFERENCES,"hist+tst"),(*parts,combined)):
                for (label,mode),values in part.items():
                    length=np.linalg.norm(values)
                    if not length:
                        raise ValueError(f"Degenerate mean vector: {checkpoint}/{code}/{scope}/{label}")
                    centroids.setdefault((scope,label,mode),[]).append(values/length)
        report={}
        anchor=anchor.astype(np.float64)
        anchor/=np.linalg.norm(anchor)
        for (scope,label,mode),values in centroids.items():
            array=np.stack(values)
            similarity=np.clip(array@array.T,-1,1)
            pairs=[dict(left=codes[i],right=codes[j],cosine=float(similarity[i,j]))
                   for i,j in combinations(range(len(codes)),2)]
            name="raw-mean" if mode=="sum" else "unit-window-mean"
            report.setdefault(scope,{}).setdefault(label,{})[name]=dict(
                summary=distribution([p["cosine"] for p in pairs]),task_pairs=pairs,
                to_zero_input_adam_anchor=distribution(np.clip(array@anchor,-1,1)))
        reports[str(checkpoint)]=report
        write_json(root/f"geometry-ckpt-{checkpoint}.json",report)
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--preview",action="store_true")
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.workers<1:
        parser.error("Worker count must be positive")
    root=DEST/"smoke" if args.smoke else DEST/"preview" if args.preview else DEST
    limit=16 if args.smoke else 96 if args.preview else 0
    root.mkdir(parents=True,exist_ok=True)
    logger=logger_for("adam-mt-geometry")
    chosen=json.loads((OUT/"s00-lora-calib/chosen.json").read_text())
    codes=("06","07") if args.smoke else CODES
    jobs=list(product(CHECKPOINTS,codes))
    total=len(CHECKPOINTS)*sum(min(TASKS[code][key],limit) if limit else TASKS[code][key]
                               for code in codes for key in ("history","test"))
    logger.info("stage=config tasks=%s checkpoints=%s windows=%d workers=%d output=%s",
                codes,CHECKPOINTS,total,args.workers,root)
    begun=time.monotonic()
    write_json(root/"status.json",dict(state="running",stage="geometry",checkpoints=list(CHECKPOINTS)))
    try:
        with stage(logger,"paired-vjp-moments"):
            run_jobs(worker,(root,chosen),jobs,total,args.workers,(limit,))
        with stage(logger,"centroid-similarity"):
            results=summarize(root,codes,CHECKPOINTS)
            summary={cp:{scope:{mode:{kind:{k:v for k,v in row.items() if k!="task_pairs"}
                                          for kind,row in modes.items()}
                                  for mode,modes in section.items()} for scope,section in block.items()}
                     for cp,block in results.items()}
            write_json(root/"geometry-summary.json",summary)
            publish_table(root)
        (root/"geometry.complete").touch()
        write_json(root/"status.json",dict(state="geometry-complete"))
    except BaseException as exc:
        write_json(root/"status.json",dict(state="failed",stage="geometry",error=repr(exc)))
        raise
    logger.info("stage=summary elapsed=%s output=%s",format_duration(time.monotonic()-begun),root)


if __name__=="__main__":
    main()

