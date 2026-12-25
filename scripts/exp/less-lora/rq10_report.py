"""Paired bootstrap evaluation report for RQ10 dynamic selection vs static/random baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/exp/less-lora"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from configs.paths import OUTPUT_ROOTS, output_path
from core import OPTIONS, SEEDS, write_json
from rq10_dynamic import ARMS, EXP_NAME, ORDERED_TASKS, PRIORITY_8


def load_baseline_metric(base_root: Path, arm: str, seed: int, task_code: str) -> dict | None:
    for fn in ("metrics.json", "evaluation.json", "eval.json", "summary.json"):
        cand = base_root / f"{arm}-seed-{seed}" / task_code / fn
        if cand.exists():
            data = json.loads(cand.read_text())
            if "mase" in data and "wql" in data:
                return {"mase": float(data["mase"]), "wql": float(data["wql"])}
    return None


def load_rq10_metric(rq10_root: Path, arm: str, seed: int, task_code: str, ckpt_tag: str) -> dict | None:
    path = rq10_root / f"{arm}-seed-{seed}" / task_code / f"eval_{ckpt_tag}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return {
        "mase": float(data["mase"]),
        "wql": float(data["wql"]),
        "step": int(data["step"]),
        "total_fb_windows": int(data["compute_ledger"]["total_fb_windows"]),
    }


def paired_bootstrap(exp_vals: list[float], ref_vals: list[float], replicates: int = 10000) -> dict:
    exp_arr = np.asarray(exp_vals, dtype=np.float64)
    ref_arr = np.asarray(ref_vals, dtype=np.float64)
    rel = exp_arr / ref_arr - 1.0
    n = len(rel)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(replicates, n))
    boot = rel[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        n_tasks=n,
        mean_rel_pct=float(rel.mean() * 100.0),
        ci95_low_pct=float(lo * 100.0),
        ci95_high_pct=float(hi * 100.0),
        wins=int(np.sum(exp_arr < ref_arr)),
        ties=int(np.sum(exp_arr == ref_arr)),
        losses=int(np.sum(exp_arr > ref_arr)),
    )


def summarize(optimizer_name: str, seeds: tuple[int, ...], tasks: tuple[str, ...]) -> dict:
    rq10_root = output_path(EXP_NAME, OUTPUT_ROOTS[EXP_NAME] / f"rq10-{optimizer_name}")
    base_root = ROOT / "outputs" / ("less-lora-v0-sgd-sgd" if optimizer_name == "sgd" else "less-lora-v0")
    replicates = int(OPTIONS["bootstrap_replicates"])

    report = dict(optimizer=optimizer_name, seeds=list(seeds), n_requested_tasks=len(tasks), comparisons={})
    for arm_name, _sel, lane, _r in ARMS:
        rand_base = "s1-base-slct-rand" if lane == "slct" else "s1-base-union-rand"
        static_base = "s1-slct-hist-rr-cos" if lane == "slct" else "s1-union-hist-rr-cos"
        ref_bases = (rand_base, static_base, "s1-base-reft", "s1-base-zeroshot")
        report["comparisons"][arm_name] = {}

        for ckpt_tag in ("budget", "step1000"):
            ckpt_entry = {}
            for base_arm in ref_bases:
                exp_mase, ref_mase, exp_wql, ref_wql = [], [], [], []
                steps_seen, fb_seen = [], []
                for code in tasks:
                    em_s, rm_s, ew_s, rw_s = [], [], [], []
                    for seed in seeds:
                        e_rec = load_rq10_metric(rq10_root, arm_name, seed, code, ckpt_tag)
                        b_rec = load_baseline_metric(base_root, base_arm, seed, code)
                        if e_rec is None or b_rec is None:
                            continue
                        em_s.append(e_rec["mase"])
                        rm_s.append(b_rec["mase"])
                        ew_s.append(e_rec["wql"])
                        rw_s.append(b_rec["wql"])
                        steps_seen.append(e_rec["step"])
                        fb_seen.append(e_rec["total_fb_windows"])
                    if len(em_s) == len(seeds):
                        exp_mase.append(float(np.mean(em_s)))
                        ref_mase.append(float(np.mean(rm_s)))
                        exp_wql.append(float(np.mean(ew_s)))
                        ref_wql.append(float(np.mean(rw_s)))
                if exp_mase:
                    ckpt_entry[base_arm] = dict(
                        mase=paired_bootstrap(exp_mase, ref_mase, replicates),
                        wql=paired_bootstrap(exp_wql, ref_wql, replicates),
                        mean_step=float(np.mean(steps_seen)),
                        mean_total_fb_windows=float(np.mean(fb_seen)),
                    )
            report["comparisons"][arm_name][ckpt_tag] = ckpt_entry

    write_json(rq10_root / f"paired-n{len(tasks)}-s{len(seeds)}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Generate paired bootstrap report for RQ10")
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--subset", choices=("priority8", "all32"), default="all32")
    args = parser.parse_args()
    tasks = PRIORITY_8 if args.subset == "priority8" else ORDERED_TASKS
    rep = summarize(args.optimizer, tuple(args.seeds), tasks)
    print("Report: optimizer=%s subset=%s seeds=%s" % (args.optimizer, args.subset, args.seeds))
    for tag in ("budget", "step1000"):
        print("\n--- CHECKPOINT: %s ---" % tag)
        for arm_name, ckpts in rep["comparisons"].items():
            row = ckpts.get(tag, {})
            rand_key = "s1-base-slct-rand" if "slct" in arm_name else "s1-base-union-rand"
            stat_key = "s1-slct-hist-rr-cos" if "slct" in arm_name else "s1-union-hist-rr-cos"
            if rand_key not in row:
                continue
            mr, wr = row[rand_key]["mase"], row[rand_key]["wql"]
            ms, ws = row[stat_key]["mase"], row[stat_key]["wql"]
            mz, wz = row["s1-base-zeroshot"]["mase"], row["s1-base-zeroshot"]["wql"]
            print(
                "%-20s (n=%2d, s=%4.0f) | vs RAND: MASE %+6.2f%% [%+6.2f,%+6.2f] (%2d/%2d) "
                "WQL %+6.2f%% [%+6.2f,%+6.2f] (%2d/%2d) | vs STATIC: %+5.2f%%/%+5.2f%% | vs ZS: %+5.2f%%/%+5.2f%%"
                % (
                    arm_name, mr["n_tasks"], row[rand_key]["mean_step"],
                    mr["mean_rel_pct"], mr["ci95_low_pct"], mr["ci95_high_pct"], mr["wins"], mr["losses"],
                    wr["mean_rel_pct"], wr["ci95_low_pct"], wr["ci95_high_pct"], wr["wins"], wr["losses"],
                    ms["mean_rel_pct"], ws["mean_rel_pct"],
                    mz["mean_rel_pct"], wz["mean_rel_pct"],
                )
            )


if __name__ == "__main__":
    main()
