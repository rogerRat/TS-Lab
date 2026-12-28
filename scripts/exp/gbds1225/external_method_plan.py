"""Build the full Chronos external-method queue after T3 is approved."""
import yaml

from preflight import ROOT, destination
from loss_guided_selection import BATCH as LOSS
from lp_mirror_selection import BATCH as MIRROR
from main_table_extension_plan import QUEUE as PILOTS
from main_table_stats import FINAL as STATISTICS
from projected_influence import BATCH as INFLUENCE, DAMPINGS
from queue_plan import cell, marker
from rds_plus_selection import BATCH as RDS
from scripts.tools.exp_runtime.run import write_json
from selection_features import FINAL as FEATURES
from ts_attribute_selection import BATCH as ATTR


QUEUE = "gbds1225-queue/chronos-external-methods-v1"
TRAIN = "gbds1225-rq1-1/chronos-external-method-training-v1"


def main():
    frozen = yaml.safe_load((ROOT / "configs/baselines/external_5.yaml").read_text())
    if frozen["status"] != "frozen":
        raise ValueError("T3 baseline settings must be frozen after the pilot and user confirmation")
    damping = frozen["methods"]["projected_influence"]["full_damping_relative_to_mean_fisher_diagonal"]
    if damping not in DAMPINGS:
        raise ValueError("Approved relative damping must match a tested pilot value")
    stages = (
        ("projected-influence", INFLUENCE, ["projected_influence.py", "--relative-damping", str(damping)]),
        ("loss-guided", LOSS, ["loss_guided_selection.py"]),
        ("rds-plus", RDS, ["rds_plus_selection.py"]),
        ("ts-attr", ATTR, ["ts_attribute_selection.py"]),
        ("lp-mirror", MIRROR, ["lp_mirror_selection.py"]),
    )
    output = destination(QUEUE)
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    gated = [marker(PILOTS)]
    for method, selections, command in stages:
        jobs.append(dict(key=selections, command=command, slots=4, depends=gated))
        cells = []
        for seed in (0, 1, 2):
            targets = (None,) if method == "loss-guided" else range(1, 33)
            for task in targets:
                if task is None:
                    name = f"{method}-seed-{seed}"
                    selected = f"{selections}/{method}.npz"
                else:
                    name = f"{method}-{task:02d}-seed-{seed}"
                    selected = f"{selections}/{task:02d}/{method}.npz"
                job = cell(TRAIN, name, "selected", seed, task=task, selection=selected)
                job["depends"].append(marker(selections))
                cells.append(job)
        jobs.extend(cells)
        gated = [marker(job["key"]) for job in cells]
    complete_training = [marker(job["key"]) for job in jobs]
    jobs.extend([
        dict(key=FEATURES, command=["selection_features.py", "--final"], slots=1, depends=complete_training),
        dict(key=STATISTICS, command=["main_table_stats.py", "--extended"], slots=1, depends=complete_training),
    ])
    write_json(output / "plan.json", dict(project=str(ROOT), max_slots=4, jobs=jobs, reserved_slots=[]))


if __name__ == "__main__":
    main()
