"""Task-level paired effects and bootstrap intervals."""
from itertools import product

import numpy as np

from core import ABLATIONS, BASELINES, MATRIX, OPTIONS, TASKS, json, write_json
from experiment import destination

METRICS = ("mase", "wql")


def values(root, arm, code, seed, label=None):
    scores = json.loads((destination(root, arm, seed, code) / "metrics.json").read_text())
    return scores[label] if label else scores


def summarize(rows, groups):
    rng = np.random.default_rng(0)
    summaries = []
    for label, codes in groups.items():
        if not codes:
            continue
        for metric in METRICS:
            means = np.array([np.mean([row[metric] for row in rows if row["task"] == code])
                              for code in codes])
            indices = rng.integers(0, len(means), size=(OPTIONS["bootstrap_replicates"], len(means)))
            low, high = np.quantile(means[indices].mean(axis=1), (.025, .975))
            summaries.append(dict(group=label, metric=metric, tasks=len(means),
                                  mean=float(means.mean()), ci_low=float(low), ci_high=float(high),
                                  wins=int((means < 0).sum()), losses=int((means > 0).sum()),
                                  ties=int((means == 0).sum())))
    return summaries


def compare(root, treatment, control, codes, seeds, groups, *, control_root=None):
    rows = []
    for code, seed in product(codes, seeds):
        arm = values(root, treatment[0], code, seed, treatment[1])
        base = values(control_root or root, control[0], code, seed, control[1])
        if any(base[metric] <= 0 for metric in METRICS):
            raise ValueError(f"Zero paired metric denominator: {code}/{control}/{seed}")
        rows.append(dict(task=code, seed=seed, **{key: arm[key] / base[key] - 1 for key in METRICS}))
    return dict(treatment=treatment, comparator=control, pairs=rows, summary=summarize(rows, groups))


def stage1(root, codes, seeds, arms, *, output=None):
    full = {"all": codes}
    bins = dict(full)
    for low, high, label in ((0, 740, "under-740"), (740, 1480, "740-1479"),
                             (1480, 2960, "1480-2959"), (2960, float("inf"), "2960-plus")):
        bins[label] = [code for code in codes if low <= TASKS[code]["history"] < high]
    contrasts = []
    for arm in arms:
        if arm in BASELINES and arm != BASELINES[0]:
            control = BASELINES[0]
        elif arm in ABLATIONS:
            control = arm.removesuffix("-ckpt100")
        elif arm in MATRIX:
            control = "s1-base-" + ("union-rand" if arm.startswith("s1-union") else "slct-rand")
        else:
            continue
        if control in arms:
            groups = bins if arm.startswith("s1-union") or arm == "s1-base-union-rand" else full
            contrasts.append(compare(root, (arm, None), (control, None), codes, seeds, groups))
        if arm in MATRIX and arm.startswith("s1-union"):
            pure = arm.replace("s1-union-", "s1-slct-", 1)
            if pure in arms:
                contrasts.append(compare(root, (arm, None), (pure, None), codes, seeds, bins))
    for arm in (item for item in arms if item in MATRIX):
        _, lane, reference, selector, metric = arm.split("-")
        alternatives = []
        if reference == "tst":
            alternatives.append(f"s1-{lane}-hist-{selector}-{metric}")
        if selector == "rr":
            alternatives.append(f"s1-{lane}-{reference}-linear-{metric}")
        if metric == "dot":
            alternatives.append(f"s1-{lane}-{reference}-{selector}-cos")
        for control in alternatives:
            if control in arms:
                contrasts.append(compare(root, (arm, None), (control, None), codes, seeds,
                                         bins if lane == "union" else full))
    write_json((output or root) / "stage1-paired.json", contrasts)


def stage2(root, codes, seeds, *, output=None):
    nonoverlap = [code for code in codes if TASKS[code]["history"] >= 2 * (TASKS[code]["test"] // 2)]
    equal = [code for code in codes if TASKS[code]["test"] % 2 == 0]
    groups = {"all": codes, "nonoverlap": nonoverlap, "even-test-count": equal,
              "nonoverlap-and-even": [code for code in nonoverlap if code in equal]}
    same = ("s2-ab-signed", "tst-same-fold")
    cross = ("s2-ab-signed", "tst-cross-fold")
    absolute = ("s2-ab-abs", "tst-abs")
    recent = ("s2-hist-recent-n", None)
    early = ("s2-hist-early-n", None)
    full = ("s1-slct-hist-rr-cos", None)
    pairs = [(same, cross), (same, absolute), (cross, recent), (recent, early), (full, recent)]
    write_json((output or root) / "stage2-paired.json", [compare(root, arm, control, codes, seeds, groups)
                                             for arm, control in pairs])

