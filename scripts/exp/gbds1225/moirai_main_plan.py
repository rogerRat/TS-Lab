"""Plan the Moirai audit, independent caches, and reusable main-table arms."""
from loss_guided_selection import MOIRAI as MOIRAI_LOSS
from lp_mirror_selection import BATCH as MIRROR
from main_table_stats import MOIRAI_FINAL
from projected_influence import MOIRAI as MOIRAI_INFLUENCE
from rds_plus_selection import MOIRAI as MOIRAI_RDS
from ts_attribute_selection import BATCH as ATTR
from external_method_plan import QUEUE as CHRONOS_P3
from metadata_selection import BATCH as METADATA
from model_protocol import MOIRAI_CACHE, MOIRAI_PROJECTION, MOIRAI_RR, MOIRAI_SCORES, MOIRAI_WARMUP, MOIRAI_ZERO
from moirai_t1_validation import BATCH as T1
from preflight import BATCH as DATA, ROOT, destination
from queue_plan import RANDOM_INDICES, WARMUP, cell, marker
from scripts.tools.exp_runtime.run import write_json


QUEUE = "gbds1225-queue/moirai-main-table-core-v1"
BASELINES = "gbds1225-rq1-1/moirai-main-table-core-v1"
LETS = "gbds1225-rq1-2/moirai-main-table-core-v1"
EXTERNAL = "gbds1225-rq1-1/moirai-external-method-training-v1"


def moirai_cell(batch, name, mode, seed, **kwargs):
    job = cell(batch, name, mode, seed, **kwargs)
    job["depends"] = [item.replace(WARMUP, MOIRAI_WARMUP) for item in job["depends"]]
    job["command"].extend(("--model", "moirai"))
    return job


def main():
    out = destination(QUEUE)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        dict(key=MOIRAI_PROJECTION, command=["projection_audit.py", "--model", "moirai"],
             slots=4, depends=[marker(DATA), marker(f"{T1}/frozen"), marker(CHRONOS_P3)]),
        dict(key=MOIRAI_WARMUP, command=["sgd_warmup.py", "--model", "moirai"],
             slots=4, depends=[marker(MOIRAI_PROJECTION)]),
        dict(key=MOIRAI_ZERO, command=["zero_shot.py", "--model", "moirai"],
             slots=1, depends=[marker(MOIRAI_WARMUP)]),
        dict(key=MOIRAI_CACHE, command=["gradient_cache.py", "--model", "moirai", "--lanes-per-point", "2"],
             slots=4, depends=[marker(MOIRAI_WARMUP)]),
        dict(key=MOIRAI_SCORES, command=["score_cache.py", "--model", "moirai"],
             slots=4, depends=[marker(MOIRAI_CACHE)]),
        dict(key=MOIRAI_RR, command=["rr_cos_score.py", "--model", "moirai"],
             slots=4, depends=[marker(MOIRAI_SCORES)]),
    ]
    for seed in (0, 1, 2):
        random = f"{RANDOM_INDICES}/uniform-seed-{seed}.npz"
        jobs.extend([
            moirai_cell(BASELINES, f"full-seed-{seed}", "full", seed),
            moirai_cell(BASELINES, f"slct-rand-seed-{seed}", "selected", seed, selection=random),
            moirai_cell(BASELINES, f"source-balanced-seed-{seed}", "selected", seed,
                        selection=f"{METADATA}/source-balanced-seed-{seed}.npz"),
        ])
        for number in range(1, 33):
            code = f"{number:02d}"
            jobs.append(moirai_cell(BASELINES, f"reft-{code}-seed-{seed}", "ref", seed, task=number))
            jobs.append(moirai_cell(BASELINES, f"trajectory-quota-{code}-seed-{seed}", "selected", seed,
                                    task=number, selection=f"{MOIRAI_SCORES}/{code}/trajectory-quota-seed-{seed}.npz"))
            jobs.append(moirai_cell(LETS, f"union-rand-{code}-seed-{seed}", "union", seed, task=number,
                                    selection=random))
            for arm in ("meta-domain", "meta-freq"):
                job = moirai_cell(BASELINES, f"{arm}-{code}-seed-{seed}", "selected", seed, task=number,
                                  selection=f"{METADATA}/{code}/{arm}-seed-{seed}.npz")
                job["command"].append("--allow-short-selection")
                jobs.append(job)
            for method in ("max-cos", "linear-cos", "linear-dot", "rr-cos"):
                scores = MOIRAI_RR if method == "rr-cos" else MOIRAI_SCORES
                for mode in ("selected", "union"):
                    jobs.append(moirai_cell(LETS, f"{method}-{mode}-{code}-seed-{seed}", mode, seed,
                                            task=number, selection=f"{scores}/{code}/{method}.npz"))
    for job in jobs[6:]:
        job["depends"].append(marker(MOIRAI_WARMUP))
    last = [marker(job["key"]) for job in jobs]
    zero_cache = f"{MOIRAI_CACHE}/ckpt-0"
    jobs.append(dict(key=zero_cache, slots=4, depends=last,
                     command=["gradient_cache.py", "--model", "moirai", "--points", "0",
                              "--lanes-per-point", "4"]))
    for arm, selection_batch, command in (
        ("projected-influence", MOIRAI_INFLUENCE, ["projected_influence.py", "--model", "moirai", "--approved"]),
        ("loss-guided", MOIRAI_LOSS, ["loss_guided_selection.py", "--model", "moirai"]),
        ("rds-plus", MOIRAI_RDS, ["rds_plus_selection.py", "--model", "moirai"]),
        ("ts-attr", ATTR, None), ("lp-mirror", MIRROR, None),
    ):
        if command:
            jobs.append(dict(key=selection_batch, slots=4, command=command, depends=[*last, marker(zero_cache)]))
        cells = []
        for seed in (0, 1, 2):
            for task in ((None,) if arm == "loss-guided" else range(1, 33)):
                if task is None:
                    name, path = f"{arm}-seed-{seed}", f"{selection_batch}/{arm}.npz"
                else:
                    name = f"{arm}-{task:02d}-seed-{seed}"
                    path = f"{selection_batch}/{task:02d}/{arm}.npz"
                job = moirai_cell(EXTERNAL, name, "selected", seed, task=task, selection=path)
                job["depends"].extend([*last, marker(selection_batch)])
                cells.append(job)
        jobs.extend(cells)
        last = [marker(job["key"]) for job in cells]
    jobs.append(dict(key=MOIRAI_FINAL, slots=1,
                     command=["main_table_stats.py", "--model", "moirai", "--extended"],
                     depends=[marker(job["key"]) for job in jobs]))
    write_json(out / "plan.json", dict(project=str(ROOT), max_slots=4, jobs=jobs, reserved_slots=[]))


if __name__ == "__main__":
    main()
