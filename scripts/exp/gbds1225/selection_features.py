"""Summarize trace coverage, metadata shares, and paired Jaccard for completed selections."""
import argparse
from itertools import combinations
import json
import time

import numpy as np

from preflight import BATCH as DATA, PROJECT, ROOT, configuration, destination
from alignment_report import csv_write
from configs.logger import configure_logger, format_duration
from loss_guided_selection import BATCH as LOSS
from lp_mirror_selection import BATCH as MIRROR
from metadata_selection import BATCH as META
from projected_influence import BATCH as INFLUENCE
from queue_plan import RANDOM_INDICES, SCORES
from rds_plus_selection import BATCH as RDS
from rr_cos_score import BATCH as RR
from scripts.tools.exp_runtime.run import complete, stage, write_json
from ts_attribute_selection import BATCH as ATTR


BATCH = "gbds1225-rq1-1/chronos-selection-features-v1"
FINAL = "gbds1225-rq1-1/chronos-selection-features-final-v1"


def paths(code, seed):
    return {
        "random": f"{RANDOM_INDICES}/uniform-seed-{seed}.npz",
        "max-cos": f"{SCORES}/{code}/max-cos.npz",
        "linear-cos": f"{SCORES}/{code}/linear-cos.npz",
        "linear-dot": f"{SCORES}/{code}/linear-dot.npz",
        "trajectory-quota": f"{SCORES}/{code}/trajectory-quota-seed-{seed}.npz",
        "meta-domain": f"{META}/{code}/meta-domain-seed-{seed}.npz",
        "meta-freq": f"{META}/{code}/meta-freq-seed-{seed}.npz",
        "source-balanced": f"{META}/source-balanced-seed-{seed}.npz",
        "rr-cos": f"{RR}/{code}/rr-cos.npz",
        "projected-influence": f"{INFLUENCE}/{code}/projected-influence.npz",
        "loss-guided": f"{LOSS}/loss-guided.npz",
        "rds-plus": f"{RDS}/{code}/rds-plus.npz",
        "ts-attr": f"{ATTR}/{code}/ts-attr.npz",
        "lp-mirror": f"{MIRROR}/{code}/lp-mirror.npz",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    out = destination(FINAL if args.final else BATCH)
    out.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-selection-features", PROJECT, out.name, "setup",
                              script_stage_format=True)
    cfg = configuration()
    metadata = json.loads((ROOT / cfg["source_definition"]["manifest_path"]).read_text())["trajectories"]
    subset = np.array([f"{track['source']}/{track['subset']}" for track in metadata])
    library = np.array([track["source"] for track in metadata])
    domain_map = json.loads((ROOT / "configs/data/src_metadata_map.json").read_text())["subsets"]
    dimensions = dict(
        library=library, subset=subset,
        domain=np.array([domain_map[code]["domain"] for code in subset]),
        frequency=np.array([domain_map[code]["frequency"] for code in subset]))
    with np.load(destination(DATA) / "source_window_ids.npz", allow_pickle=False) as archive:
        ids = archive["ids"]
    coverage, composition, overlap, missing = [], [], [], []
    for number, case in enumerate(cfg["task_definitions"], 1):
        code = f"{number:02d}"
        with stage(logger, f"task-{code}"):
            for seed in cfg["training_seeds"]:
                selections = {}
                for name, relative in paths(code, seed).items():
                    path = destination(relative)
                    if not path.is_file():
                        missing.append(dict(task=code, seed=seed, arm=name))
                        continue
                    with np.load(path, allow_pickle=False) as archive:
                        rows = archive["rows"]
                        np.testing.assert_array_equal(archive["ids"], ids[rows])
                    unique = np.unique(rows)
                    if len(unique) != len(rows):
                        raise ValueError(f"Duplicate selected windows: {path}")
                    selections[name] = unique
                    tracks = ids[rows, 0]
                    coverage.append(dict(task=code, task_name=case["id"], seed=seed, arm=name,
                                         windows=len(rows), unique_trajectories=len(np.unique(tracks))))
                    for field, labels in dimensions.items():
                        values, counts = np.unique(labels[tracks], return_counts=True)
                        composition.extend(dict(task=code, seed=seed, arm=name, dimension=field,
                                                label=label, count=int(count), fraction=float(count / len(rows)))
                                           for label, count in zip(values, counts, strict=True))
                for (a, left), (b, right) in combinations(selections.items(), 2):
                    common = int(np.intersect1d(left, right, assume_unique=True).size)
                    overlap.append(dict(task=code, seed=seed, arm_a=a, arm_b=b, intersection=common,
                                        jaccard=common / (len(left) + len(right) - common)))
    with stage(logger, "publish"):
        if args.final and missing:
            raise FileNotFoundError(f"Missing selections in final selection-feature report: {missing[:3]}")
        csv_write(out / "trajectory_coverage.csv", coverage)
        csv_write(out / "composition.csv", composition)
        csv_write(out / "jaccard.csv", overlap)
        write_json(out / "coverage.json", dict(rows=len(coverage), missing=missing, final=args.final))
        complete(out)
    logger.info("stage=summary rows=%d missing=%d elapsed=%s output=%s",
                len(coverage), len(missing), format_duration(time.monotonic() - start), out)


if __name__ == "__main__":
    main()
