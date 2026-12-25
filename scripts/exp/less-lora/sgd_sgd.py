"""Run isolated raw-gradient caching, selection, training, and reporting."""
import argparse
from contextlib import contextmanager
from itertools import product
import math
import shutil
import time

import numpy as np
import torch

from core import (
    ADAM, ARCHIVE, CONFIG, OPTIONS, OUT, ROOT, SEEDS, SGD, TASKS, complete, format_duration,
    json, logger_for, replace_or_check_json, run_workers, source_data, stage, task_data, write_json,
)
from dense_scores import CandidateBank, REPLAY_BLOCK, ROW_BLOCK, replay_linear, replay_rr
from experiment import train_cells
from followup import BUDGET, CHECKPOINTS, block_selections, save_selection, selection_file
from gradients import make_probe
from memory_track import cuda_memory_record
from sgd_geometry import run_geometry, selection_overlap
import block_diagnostics
import report

CHOSEN = ARCHIVE / "s00-lora-calib/chosen.json"
WARMUP = ARCHIVE / "s00-warmup-selfcos"
BLOCK_DIR = OUT / "followups/hist-block-cos"
CONTROLS = tuple(f"s1-base-{name}" for name in ("reft", "slct-rand", "union-rand"))
METHODS = ("hist-linear-cos", "hist-rr-cos", "hist-block-cos-b16", "hist-block-cos-b32")
ARMS = {f"s1-{lane}-{name}": name for lane, name in product(("slct", "union"), METHODS)}


@contextmanager
def measured(root, label, logger):
    (root / "resources").mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status = "failed"
    try:
        with stage(logger, label):
            yield
        status = "complete"
    finally:
        write_json(root / "resources" / f"{label}-{time.time_ns()}.json", dict(
            phase=label, status=status, elapsed_seconds=time.monotonic() - started,
            free_disk_bytes=shutil.disk_usage(root).free))


def setup_gpu():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def link(target, source):
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    if not source.exists():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source, target_is_directory=source.is_dir())


def reference_links(root, codes):
    for point, code in product(CHECKPOINTS, codes):
        cache = f"s01-grad-cache/ckpt-{point}"
        for label in ("hist", "tst"):
            with np.load(ADAM / cache / code / f"{label}.npz", allow_pickle=False) as data:
                if data["method"].item() != "sgd":
                    raise ValueError(f"Expected raw reference at {point}/{code}/{label}")
        link(root / cache / code, ADAM / cache / code)


def raw_shard(probe, source, first, last, batch):
    values = np.empty((last - first, CONFIG["projection_dimension"]), dtype=np.float32)
    for i in range(first, last, batch):
        stop = min(i + batch, last)
        losses, sketch = probe._batched_gradient_sketch(source[np.arange(i, stop)])
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite raw gradient loss")
        values[i-first:stop-first] = sketch
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite candidate sketch")
    return values


def cache_worker(root, count, checkpoint, chosen, jobs, batch, worker_id):
    setup_gpu()
    logger = logger_for(f"candidate-{checkpoint}-{worker_id}")
    source = source_data().subset(np.arange(count)) if count < OPTIONS["source_windows"] else source_data()
    probe = make_probe(WARMUP, checkpoint, chosen["rank"], chosen["learning_rate"], raw=True)
    cache = root / f"s01-grad-cache/ckpt-{checkpoint}/source"
    elapsed = time.monotonic()
    done = 0
    total = sum(last - first for first, last in jobs)
    with cuda_memory_record(root / "process-resources" / f"source-{time.time_ns()}-{worker_id}", logger):
        for first, last in jobs:
            dest = cache / f"{first:08d}.npz"
            with stage(logger, f"candidate-shard/{checkpoint}/{first}"):
                values = raw_shard(probe, source, first, last, batch)
                partial = dest.with_suffix(".partial")
                with partial.open("wb") as stream:
                    np.savez(stream, ids=source.ids[first:last], sketches=values, method="sgd",
                             checkpoint=checkpoint, projection_seed=CONFIG["projection_seed"])
                partial.replace(dest)
            done += last - first
            seconds = time.monotonic() - elapsed
            logger.info("stage=candidate windows=%d/%d rate=%.2f eta=%s", done, total, done/seconds,
                        format_duration(seconds*(total-done)/done))


def validate_shard(path, ids, point):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], ids)
        values = data["sketches"]
        if (data["method"].item() != "sgd" or int(data["checkpoint"]) != point
                or int(data["projection_seed"]) != CONFIG["projection_seed"]
                or values.shape != (len(ids), CONFIG["projection_dimension"])
                or values.dtype != np.float32 or not np.isfinite(values).all()):
            raise ValueError(f"Invalid raw candidate shard: {path}")


def candidate_cache(root, source, chosen, workers, batch, logger, *, shard_rows=None, points=CHECKPOINTS):
    size = shard_rows or CONFIG["shard_rows"]
    sign = []
    for point in points:
        cache = root / f"s01-grad-cache/ckpt-{point}/source"
        cache.mkdir(parents=True, exist_ok=True)
        slices = [(i, min(i + size, len(source))) for i in range(0, len(source), size)]
        pending = [(i, end) for i, end in slices if not (cache / f"{i:08d}.npz").is_file()]
        lanes = min(workers, len(pending))
        if lanes:
            with measured(root, f"projection-ckpt-{point}", logger):
                run_workers(cache_worker, [(root, len(source), point, chosen, pending[k::lanes], batch, k)
                                           for k in range(lanes)])
        with measured(root, f"validate-ckpt-{point}", logger):
            for i, end in slices:
                validate_shard(cache / f"{i:08d}.npz", source.ids[i:end], point)
            probe = make_probe(WARMUP, point, chosen["rank"], chosen["learning_rate"], raw=True)
            for first, last in (slices[0], slices[len(slices)//2], slices[-1]):
                if any(x["checkpoint"] == point and x["shard"] == first for x in sign):
                    continue
                end = min(last, first + batch)
                recomputed = raw_shard(probe, source, first, end, batch)
                with np.load(cache / f"{first:08d}.npz", allow_pickle=False) as data:
                    cached = data["sketches"][:end-first]
                np.testing.assert_allclose(cached, recomputed, rtol=1e-3, atol=1e-5)
                scores = np.einsum("ij,ij->i", cached, recomputed, dtype=np.float64)
                if not np.all(scores > 0):
                    raise ValueError(f"Candidate sign check failed at {point}/{first}")
                sign.append(dict(checkpoint=point, shard=first, scores=scores.tolist()))
            del probe
        complete(cache)
    write_json(root / "sign-check.json", dict(status="passed", samples=sign))


class ScoreRows:
    """Serve scores in original dense row tiles with one resident GPU tile."""

    def __init__(self, bank, refs, norms, valid, *, collect_linear=False):
        self.bank, self.refs, self.norms, self.valid = bank, refs, norms, valid
        self.count = len(refs[0])
        self.tile_start = -1
        self.tile = None
        self.total = torch.zeros(len(valid), device=valid.device) if collect_linear else None
        self.offset = 0

    def read_rows(self, rows):
        first = int(rows[0]) // ROW_BLOCK * ROW_BLOCK
        if np.all(rows < first + ROW_BLOCK) and np.all(rows >= first):
            if first != self.tile_start:
                end = min(first + ROW_BLOCK, self.count)
                self.tile = self.bank.score([v[first:end] for v in self.refs],
                                            [n[first:end] for n in self.norms],
                                            CHECKPOINTS, "cos", self.valid)
                self.tile_start = first
            values = self.tile[rows-first]
        else:
            values = torch.cat([self.read_rows(rows[i:i+1]) for i in range(len(rows))])
        if (self.total is not None and len(rows) == min(REPLAY_BLOCK, self.count - self.offset)
                and np.array_equal(rows, np.arange(self.offset, self.offset + len(rows)))):
            self.total.add_(values.view(torch.bfloat16).float().masked_fill_(~self.valid, 0).sum(0))
            self.offset += len(rows)
        return values

    def linear_prior(self):
        if self.total is None:
            return None
        prior = self.total, self.offset
        self.total = None
        return prior


def single_window(root, source, codes, budget, logger, *, reference_limit=None):
    pending = [(code, label) for code, label in product(codes, ("hist", "tst"))
               if any(not (selection_file(root, code, f"{label}-{m}-cos").parent/".complete").is_file()
                      for m in ("linear", "rr"))]
    if not pending:
        return
    bank = CandidateBank(root, source, CHECKPOINTS, logger)
    valid = bank.valid(CHECKPOINTS)
    if int(valid.sum()) < budget:
        raise ValueError("Too few nonzero candidate windows")
    started = time.monotonic()
    for index, (code, label) in enumerate(pending, 1):
        history, test, _, _ = task_data(code)
        pool = history if label == "hist" else test
        active, refs, norms = bank.references(root, code, label, pool, CHECKPOINTS)
        n_rows = min(len(active), reference_limit) if reference_limit else len(active)
        if not n_rows:
            raise ValueError(f"No usable references: {code}/{label}")
        rows = np.arange(n_rows)
        want_linear = not (selection_file(root, code, f"{label}-linear-cos").parent/".complete").is_file()
        matrix = ScoreRows(bank, [v[:n_rows] for v in refs], [n[:n_rows] for n in norms],
                           valid, collect_linear=want_linear)
        for method in ("rr", "linear"):
            before = time.monotonic()
            trace = []
            name = f"{label}-{method}-cos"
            if (selection_file(root, code, name).parent/".complete").is_file():
                continue
            chosen = (replay_linear(matrix, rows, valid, budget, trace, prior=matrix.linear_prior())
                      if method == "linear"
                      else replay_rr(matrix, rows, valid, budget, False, trace))
            save_selection(root, source, code, name, chosen,
                           dict(budget=budget, valid_reference_rows=n_rows, precision="bf16",
                                elapsed_seconds=time.monotonic()-before))
        elapsed = time.monotonic()-started
        logger.info("stage=single-window completed=%d/%d eta=%s", index, len(pending),
                    format_duration(elapsed*(len(pending)-index)/index))
    del matrix, bank
    torch.cuda.empty_cache()


def train(root, source, chosen, codes, budget, seeds, workers, steps, logger, *, blocks=None):
    plans = {code: {arm: selection_file(blocks if "block" in name else root, code, name)
                    for arm, name in ARMS.items()} if blocks is not None else {}
             for code in codes}
    arms = CONTROLS + (tuple(ARMS) if blocks is not None else ())
    for seed in seeds:
        train_cells(root, source, codes, chosen, arms, plans, (seed,), budget, workers, logger, steps=steps)


def smoke(args, chosen, logger):
    root = OUT / "development" / args.label
    root.mkdir(parents=True, exist_ok=True)
    source = source_data().subset(np.arange(args.windows))
    codes = ["01"]
    budget = min(32, len(source))
    chosen = chosen | dict(learning_rate=args.lr, pure_sgd=True, discard_adapter=True)
    with measured(root, "smoke", logger):
        reference_links(root, codes)
        candidate_cache(root, source, chosen, args.gradient_workers, args.gradient_batch, logger)
        single_window(root, source, codes, budget, logger, reference_limit=16)
        with stage(logger, "small-block-selection"):
            from followup import block_scores, partition
            histories = {code: task_data(code)[0] for code in codes}
            parts = {size: partition(source.ids, size) for size in (16, 32, 128)}
            scores = block_scores(source, parts, histories, logger, candidate_root=root, reference_root=root)
            for size in (16, 32, 128):
                blocks, lengths, _, first = parts[size]
                ordered = np.lexsort((first, -scores[size][0]))
                used = ordered[:np.searchsorted(np.cumsum(lengths[ordered]), budget) + 1]
                rows = np.concatenate([blocks[i] for i in used])[:budget]
                save_selection(root, source, "01", f"hist-block-cos-b{size}", rows, dict(budget=budget))
        train(root, source_data(), chosen, codes, budget, (0,), args.workers, args.steps, logger, blocks=root)
        summary = report.compare(root, ("s1-union-hist-block-cos-b32", None),
                                 ("s1-base-union-rand", None), codes, (0,), {"all": codes})
        write_json(root / "paired.json", summary)
    complete(root)


def benchmark(args, chosen, logger):
    root = OUT / "development" / args.label
    root.mkdir(parents=True, exist_ok=True)
    source = source_data()
    rates = (2e-4, 2e-3, 2e-2)
    if args.kind == "lr":
        from core import fit
        results = []
        history, _, _, _ = task_data("01")
        for lr in rates:
            dest = root / f"lr-{lr:g}"
            started = time.monotonic()
            try:
                fit(history, dest, chosen["rank"], lr, 0, logger, steps=args.steps, pure_sgd=True)
                info = json.loads((dest/"training.json").read_text())
                results.append(dict(lr=lr, loss=info["tail_mean"], initial=info["initial_loss"],
                                    elapsed_seconds=time.monotonic()-started))
            except (ValueError, RuntimeError) as exc:
                results.append(dict(lr=lr, error=repr(exc), elapsed_seconds=time.monotonic()-started))
        write_json(root / "benchmark.json", results)
    elif args.kind == "projection":
        source = source.subset(np.arange(args.windows))
        started = time.monotonic()
        with measured(root, "projection-benchmark", logger):
            count = min(args.gradient_workers, len(source))
            candidate_cache(root, source, chosen, count, args.gradient_batch, logger,
                            shard_rows=math.ceil(len(source)/count), points=(100,))
        write_json(root / "benchmark.json", dict(workers=count, batch=args.gradient_batch,
                    windows=len(source), elapsed_seconds=time.monotonic()-started))
    else:
        chosen = chosen | dict(learning_rate=args.lr, pure_sgd=True, discard_adapter=True)
        codes = list(TASKS)[:4]
        seeds = (0,)
        started = time.monotonic()
        with measured(root, "training-benchmark", logger):
            train_cells(root, source, codes, chosen, CONTROLS, {code: {} for code in codes},
                        seeds, BUDGET, args.workers, logger, steps=args.steps)
        seconds = time.monotonic()-started
        write_json(root / "benchmark.json", dict(workers=args.workers, units=12, steps=args.steps,
                                                 elapsed_seconds=seconds, steps_per_second=12*args.steps/seconds))
    complete(root)


def paired_report():
    codes = list(TASKS)
    group = {"all": codes}
    results = []
    for arm, name in ARMS.items():
        random = f"s1-base-{arm.split('-')[1]}-rand"
        adam_root = ADAM / "followups/hist-block-cos" if "block" in name else ADAM
        local = [report.compare(OUT, (arm, None), (base, None), codes, SEEDS, group)
                 for base in CONTROLS]
        sgd = local[CONTROLS.index(random)]
        adam = report.compare(adam_root, (arm, None), (random, None), codes, SEEDS, group,
                              control_root=ADAM)
        cross = report.compare(OUT, (arm, None), (random, None), codes, SEEDS, group,
                               control_root=ADAM)
        delta = [dict(task=a["task"], seed=a["seed"], **{key: a[key]-b[key] for key in report.METRICS})
                 for a, b in zip(sgd["pairs"], adam["pairs"])]
        results.append(dict(arm=arm, sgd=local, against_adam_random=cross, adam=adam,
                            gain_difference=dict(pairs=delta, summary=report.summarize(delta, group))))
    write_json(OUT / "paired.json", results)
    lines = ["# \u53cc\u4fa7 SGD \u5b9e\u9a8c\u7ed3\u679c", "",
             "| \u9009\u6cd5 | \u5bf9\u7167 | \u6307\u6807 | \u76f8\u5bf9\u53d8\u5316\u6216\u767e\u5206\u70b9\u5dee | 95% \u533a\u95f4 | \u80dc/\u5e73/\u8d1f |",
             "| --- | --- | --- | ---: | --- | --- |"]
    for result in results:
        rows = [(item["comparator"][0] + " (SGD)", item) for item in result["sgd"]]
        rows += [("AdamW \u968f\u673a", result["against_adam_random"]),
                 ("\u539f Adam / SGD \u9009\u6cd5\u5bf9 AdamW \u968f\u673a", result["adam"]),
                 ("\u4e24\u534f\u8bae\u76f8\u5bf9\u5404\u81ea\u968f\u673a\u7684\u53d8\u5316\u4e4b\u5dee", result["gain_difference"])]
        for label, item in rows:
            for row in item["summary"]:
                lines.append(f"| {result['arm']} | {label} | {row['metric'].upper()} | "
                             f"{100*row['mean']:+.2f} | [{100*row['ci_low']:+.2f}, "
                             f"{100*row['ci_high']:+.2f}] | {row['wins']}/{row['ties']}/{row['losses']} |")
    return lines


def formal(args, chosen, logger):
    if (OUT / ".complete").exists():
        return
    codes = list(TASKS)
    chosen = chosen | dict(learning_rate=args.lr, pure_sgd=True, discard_adapter=True)
    replace_or_check_json(OUT / "contract.json", dict(chosen=chosen, seeds=list(SEEDS),
                          gradient_workers=args.gradient_workers, gradient_batch=args.gradient_batch,
                          training_workers=args.workers, checkpoints=list(CHECKPOINTS),
                          source_windows=OPTIONS["source_windows"], budget=BUDGET))
    source = source_data()
    start = time.monotonic()
    with measured(OUT, "preflight", logger):
        for arm, name in ARMS.items():
            legacy = ADAM / "followups/hist-block-cos" if "block" in name else ADAM
            random = f"s1-base-{arm.split('-')[1]}-rand"
            for code, seed in product(codes, SEEDS):
                for root, group in ((legacy, arm), (ADAM, random), (ADAM, "s1-base-zeroshot")):
                    values = report.values(root, group, code, seed)
                    if any(not math.isfinite(values[m]) or values[m] < 0 for m in report.METRICS):
                        raise ValueError(f"Invalid frozen metric at {group}/{code}/{seed}")
        pending_rows = sum(min(CONFIG["shard_rows"], len(source)-i)
                           for point in CHECKPOINTS
                           for i in range(0, len(source), CONFIG["shard_rows"])
                           if not (OUT / f"s01-grad-cache/ckpt-{point}/source/{i:08d}.npz").is_file())
        required = pending_rows * (4 * CONFIG["projection_dimension"] + 32) + 12 * 2**30
        if shutil.disk_usage(OUT).free < required:
            raise ValueError(f"Insufficient storage for candidate sketches and geometry: need {required} bytes")
    with measured(OUT, "reference-cache", logger):
        reference_links(OUT, codes)
        for seed in SEEDS:
            name = f"s1-base-zeroshot-seed-{seed}"
            link(OUT / name, ADAM / name)
    with measured(OUT, "candidate-cache", logger):
        candidate_cache(OUT, source, chosen, args.gradient_workers, args.gradient_batch, logger)
    with measured(OUT, "selection", logger):
        single_window(OUT, source, codes, BUDGET, logger)
        block_selections(BLOCK_DIR, source, codes, logger)
        complete(BLOCK_DIR)
        overlaps = {f"{label}-{m}-cos": selection_overlap(OUT, f"{label}-{m}-cos")
                    for label, m in product(("hist", "tst"), ("linear", "rr"))}
        for size in (16, 32):
            name = f"hist-block-cos-b{size}"
            overlaps[name] = selection_overlap(BLOCK_DIR, name)
        write_json(OUT / "selection-overlap.json", overlaps)
    with measured(OUT, "reference-geometry", logger):
        run_geometry(CHECKPOINTS, logger)
    with measured(OUT, "block-diagnostics", logger):
        block_diagnostics.main(False)
    with measured(OUT, "training-and-evaluation", logger):
        train(OUT, source, chosen, codes, BUDGET, SEEDS, args.workers, CONFIG["training_steps"],
              logger, blocks=BLOCK_DIR)
    with measured(OUT, "paired-report", logger):
        lines = paired_report()
        lines += ["", "## \u9009\u96c6\u91cd\u5408", "",
                  "| \u65b9\u6cd5 | \u4efb\u52a1\u5bf9\u5e73\u5747\u91cd\u5408\u7387 | \u5168\u4efb\u52a1\u4ea4\u96c6\u7a97\u53e3\u6570 |", "| --- | ---: | ---: |"]
        for name, overlap in overlaps.items():
            lines.append(f"| {name} | {100*overlap['mean_overlap']:.2f}% | {overlap['all_tasks_intersection']} |")
        lines += ["", "## \u8ba1\u7b97\u8d44\u6e90", "", f"\u672c\u6b21\u8fd0\u884c\u5899\u949f {format_duration(time.monotonic()-start)}\u3002",
                  "", "| \u9636\u6bb5 | \u72b6\u6001 | \u8017\u65f6 |", "| --- | --- | ---: |"]
        for path in sorted((OUT / "resources").glob("*.json")):
            row = json.loads(path.read_text())
            lines.append(f"| {row['phase']} | {row['status']} | {format_duration(row['elapsed_seconds'])} |")
        lines += ["", "\u9010\u5355\u5143\u8bc4\u6d4b\u4e0e\u8bad\u7ec3\u5206\u522b\u89c1 metrics.json \u548c training/training.json\u3002",
                  "\u914d\u5bf9\u539f\u59cb\u7ed3\u679c\u89c1 outputs/less-lora-v0-sgd-sgd/paired.json\u3002",
                  "\u51e0\u4f55\u4e0e\u8986\u76d6\u89c1 s01-grad-audit \u548c followups/hist-block-diagnostics\u3002", ""]
        dest = ROOT / "docs/exp/less-lora-v0-sgd-sgd/results.md"
        partial = dest.with_suffix(".partial")
        partial.write_text("\n".join(lines))
        partial.replace(dest)
    complete(OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "benchmark", "formal"))
    parser.add_argument("--kind", choices=("lr", "projection", "training"), default="lr")
    parser.add_argument("--label", default="smoke")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gradient-workers", type=int, default=1)
    parser.add_argument("--gradient-batch", type=int, default=CONFIG["gradient_batch"])
    parser.add_argument("--windows", type=int, default=256)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if not SGD or not math.isfinite(args.lr) or args.lr <= 0 or min(
            args.steps, args.workers, args.gradient_workers, args.gradient_batch, args.windows) <= 0:
        parser.error("Set LESS_SGD_SGD=1 and use positive finite run settings")
    setup_gpu()
    logger = logger_for(f"sgd-{args.mode}")
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    logger.info("stage=config settings=%s output=%s", vars(args), OUT)
    {"smoke": smoke, "benchmark": benchmark, "formal": formal}[args.mode](
        args, json.loads(CHOSEN.read_text()), logger)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic()-started), OUT)


if __name__ == "__main__":
    main()
