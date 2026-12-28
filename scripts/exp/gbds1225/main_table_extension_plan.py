"""Queue eligible Chronos main-table controls after the mechanism and T1 runs."""
from loss_guided_selection import PILOT as LOSS_PILOT
from lp_mirror_selection import PILOT as MIRROR_PILOT
from rds_plus_selection import PILOT as RDS_PILOT
from ts_attribute_selection import PILOT as ATTR_PILOT
from gradient_cache import BATCH as CACHE
from metadata_selection import BATCH as META
from moirai_t1_plan import QUEUE as T1
from next_queue_plan import QUEUE as CHRONOS
from preflight import ROOT, destination
from projected_influence import PILOT as T3_PILOT
from queue_plan import cell, marker
from rr_cos_score import BATCH as RR
from scripts.tools.exp_runtime.run import write_json


QUEUE = "gbds1225-queue/chronos-main-table-extension-v1"
TRAIN = "gbds1225-rq1-1/chronos-metadata-training-v1"
RR_TRAIN = "gbds1225-rq1-2/chronos-rr-cos-training-v1"


def main():
    dest = destination(QUEUE)
    dest.mkdir(parents=True, exist_ok=True)
    gates = [marker(CHRONOS), marker(T1), marker(META)]
    jobs = []
    for seed in (0, 1, 2):
        source_balanced = cell(TRAIN, f"source-balanced-seed-{seed}", "selected", seed,
                               selection=f"{META}/source-balanced-seed-{seed}.npz")
        source_balanced["depends"].extend(gates)
        jobs.append(source_balanced)
        for task in range(1, 33):
            code = f"{task:02d}"
            for arm in ("meta-domain", "meta-freq"):
                job = cell(TRAIN, f"{arm}-{code}-seed-{seed}", "selected", seed, task=task,
                           selection=f"{META}/{code}/{arm}-seed-{seed}.npz")
                job["depends"].extend(gates)
                job["command"].append("--allow-short-selection")
                jobs.append(job)
    jobs.append(dict(key=RR, command=["rr_cos_score.py"], slots=4,
                     depends=[marker(CACHE), *(marker(job["key"]) for job in jobs)]))
    for seed in (0, 1, 2):
        for task in range(1, 33):
            code = f"{task:02d}"
            for mode in ("selected", "union"):
                job = cell(RR_TRAIN, f"rr-cos-{mode}-{code}-seed-{seed}", mode, seed, task=task,
                           selection=f"{RR}/{code}/rr-cos.npz")
                job["depends"].append(marker(RR))
                jobs.append(job)
    jobs.append(dict(key=T3_PILOT, command=["projected_influence.py", "--pilot"], slots=4,
                     depends=[marker(job["key"]) for job in jobs if job["key"].startswith(f"{RR_TRAIN}/")]))
    previous = T3_PILOT
    for pilot, entry in (
        (LOSS_PILOT, "loss_guided_selection.py"),
        (RDS_PILOT, "rds_plus_selection.py"),
        (ATTR_PILOT, "ts_attribute_selection.py"),
        (MIRROR_PILOT, "lp_mirror_selection.py"),
    ):
        jobs.append(dict(key=pilot, command=[entry, "--pilot"], slots=4, depends=[marker(previous)]))
        previous = pilot
    write_json(dest / "plan.json", dict(project=str(ROOT), jobs=jobs, max_slots=4, reserved_slots=[]))


if __name__ == "__main__":
    main()
