"""Run the corrected formal protocol with a training-free Stage 0 gate."""
from datetime import datetime
from itertools import product
import math
import signal
import time
from zoneinfo import ZoneInfo

import torch

from core import ABLATIONS, ARCHIVE, BASELINES, CONFIG, CORRECTED, MATRIX, OPTIONS, OUT, ROOT
from core import SEEDS, TASKS, complete, json, logger_for, replace_or_check_json, stage, write_json
from dense_pipeline import plan, prepare
from dense_scores import SCORE_VERSION, selection_path
from experiment import destination, read_candidate_pool, train_cells
from memory_track import cuda_memory_record
from parallel_training import ParallelTraining
from seed_order import SeedOrder
from sgd_geometry import compare_selections, run_geometry
from sgd_references import cache_references, sign_check
import report
import resource_report


def index_baselines():
    def alias(old, new):
        assert old.resolve().is_relative_to(ARCHIVE.resolve())
        new.parent.mkdir(parents=True, exist_ok=True)
        if new.is_symlink() and new.resolve() == old.resolve():
            return
        if new.exists():
            if (new / ".complete").is_file():
                return
            raise ValueError(f"Baseline reuse collides with an incomplete local cell: {new}")
        new.symlink_to(old, target_is_directory=True)

    items, shared = [], []
    for arm, code, seed in product(BASELINES, TASKS, SEEDS):
        old = destination(ARCHIVE, arm, seed, code)
        if not (old / ".complete").is_file():
            continue
        metrics = json.loads((old / "metrics.json").read_text())
        if not all(math.isfinite(metrics[key]) for key in ("mase", "wql")):
            raise ValueError(f"Nonfinite baseline metrics: {old}")
        if arm not in ("s1-base-zeroshot", "s1-base-full"):
            training = json.loads((old / "training/contract.json").read_text())
            if (training["steps"], training["rank"], training["lr"], training["revision"], training["seed"]) != (
                    1000, 16, 0.0002, CONFIG["model_revision"], seed):
                raise ValueError(f"Baseline training recipe differs: {old}")
        alias(old, destination(OUT, arm, seed, code))
        items.append(dict(arm=arm, task=code, seed=seed, path=str(old.relative_to(ROOT))))
    for seed in SEEDS:
        old = ARCHIVE / "shared" / f"full-seed-{seed}"
        if (old / ".complete").is_file():
            assert (old / "adapter/adapter_model.safetensors").is_file()
            training = json.loads((old / "contract.json").read_text())
            if (training["steps"], training["rank"], training["lr"], training["revision"],
                    training["seed"], training["windows"]) != (
                    1000, 16, 0.0002, CONFIG["model_revision"], seed, OPTIONS["source_windows"]):
                raise ValueError(f"Shared full baseline recipe differs: {old}")
            alias(old, OUT / "shared" / old.name)
            shared.append(dict(seed=seed, path=str(old.relative_to(ROOT))))
    write_json(OUT / "baseline-reuse.json", dict(cells=items, shared_full=shared))
    return len(items), len(shared)


def write_doc(path, content):
    temporary = path.with_suffix(".md.partial")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def records():
    status = json.loads((OUT / "status.json").read_text())
    state = {"running": "\u6267\u884c\u4e2d", "complete": "\u5df2\u5b8c\u6210", "failed": "\u5931\u8d25"}[status["state"]]
    evidence = []
    if (OUT / "sign-check.json").is_file():
        evidence.append("\u5019\u9009\u7b26\u53f7\u68c0\u67e5\u5df2\u901a\u8fc7")
    if (OUT / "s01-grad-cache/.complete").is_file():
        evidence.append("333,432 \u4e2a\u53c2\u8003\u7a97\u6295\u5f71\u5df2\u5b8c\u6210")
    if (OUT / "s01-grad-audit/.complete").is_file():
        evidence.append("\u68af\u5ea6\u51e0\u4f55\u68c0\u67e5\u5df2\u5b8c\u6210")
    prepared = len(list((OUT / "score-matrices").glob("??/.complete")))
    if prepared:
        evidence.append(f"\u8bc4\u5206\u4e0e\u91cd\u653e {prepared}/{len(TASKS)}")
    if (OUT / "s01-grad-audit/selection-overlap.json").is_file():
        overlap = json.loads((OUT / "s01-grad-audit/selection-overlap.json").read_text())
        evidence.append(", ".join(f"{name}={row['adam_sgd']['mean_overlap']:.2%}"
                                  for name, row in overlap.items()))
    seeds = [str(seed) for seed in SEEDS if (OUT / f"seed-progress/seed-{seed}/.complete").is_file()]
    if seeds:
        evidence.append("\u5df2\u5b8c\u6210\u79cd\u5b50 " + ", ".join(seeds))
    actual = " / ".join(evidence) or "\u6682\u65e0\u7ed3\u679c"
    batch = "less-lora-v0/adam-sgd"
    directory = ROOT / "docs/exp" / batch
    write_doc(directory / "results.md", f"# {batch}\n\n"
              f"- \u72b6\u6001 {state} / {status['stage']}\n"
              f"- \u5b9e\u9645\u7ed3\u679c {actual}\n"
              f"- \u4ea7\u7269 `outputs/less-lora-v0/`\n")
    for filename, page in (("EXP.md", "exp.md"), ("RESULTS.md", "results.md")):
        file = ROOT / "docs" / filename
        start, end = "<!-- less-lora-v0:begin -->", "<!-- less-lora-v0:end -->"
        text = file.read_text()
        index = (f"{start}\n## LESS-LoRA v0\n\n"
                 f"| \u6279\u6b21 | \u542f\u52a8\u65f6\u95f4 | \u72b6\u6001 | \u5b9e\u9645\u7ed3\u679c |\n"
                 f"| --- | --- | --- | --- |\n"
                 f"| [`{batch}`](exp/{batch}/{page}) | {status['started_at']} | "
                 f"{state} / {status['stage']} | {actual} |\n{end}")
        if start in text:
            left, right = text.split(start, 1)
            text = left + index + right.split(end, 1)[1]
        else:
            text = text.rstrip() + "\n\n" + index + "\n"
        write_doc(file, text)


def optional_linear(source, chosen, codes, logger):
    stage1 = json.loads((OUT / "stage1-paired.json").read_text())
    test = next(row for row in stage1 if row["treatment"][0] == "s1-slct-tst-rr-cos"
                and row["comparator"][0] == "s1-slct-tst-linear-cos")
    include = all(item["ci_low"] > 0 for item in test["summary"] if item["group"] == "all")
    write_json(OUT / "stage2-linear-trigger.json", dict(
        run=include, criterion="Both 95% task-bootstrap CIs favor test slct Linear-Cos over RR-Cos"))
    if not include:
        return
    arm = "s2-ab-linear"
    plans = {code: {arm: {fold: selection_path(OUT, code, f"{arm}-{fold}") / "rows.npz"
                          for fold in ("a", "b")}} for code in codes}
    for seed in SEEDS:
        train_cells(OUT, source, codes, chosen, (arm,), plans, (seed,), OPTIONS["budget"], 12,
                    logger, steps=CONFIG["training_steps"])
    groups = {"all": codes, "even-test-count": [code for code in codes if TASKS[code]["test"] % 2 == 0],
              "nonoverlap": [code for code in codes if TASKS[code]["history"] >= 2*(TASKS[code]["test"]//2)]}
    same, cross = (arm, "tst-same-fold"), (arm, "tst-cross-fold")
    write_json(OUT / "stage2-linear-paired.json", [
        report.compare(OUT, same, cross, codes, SEEDS, groups),
        report.compare(OUT, cross, ("s1-base-slct-rand", None), codes, SEEDS, groups)])


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main():
    assert CORRECTED, "Use launch.sh adam-sgd to select the corrected output scope"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    signal.signal(signal.SIGTERM, interrupt)
    logger = logger_for("formal")
    begun = time.monotonic()
    if (OUT / ".complete").is_file():
        return
    status = OUT / "status.json"
    now = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    previous = json.loads(status.read_text()) if status.is_file() else {}
    started_at = previous.get("started_at", now)
    run_id = time.time_ns()

    def publish(phase, state="running", **extra):
        write_json(status, dict(state=state, stage=phase, scoring=SCORE_VERSION,
                                started_at=started_at, attempt_started_at=now, updated_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), **extra))
        records()

    phase = "inputs"
    try:
        publish(phase)
        if json.loads((ARCHIVE / "status.json").read_text())["state"] != "invalidated":
            raise ValueError("The old Adam/Adam batch must be archived first")
        chosen = json.loads((ARCHIVE / "s00-lora-calib/chosen.json").read_text())
        checkpoints = tuple(OPTIONS["score_checkpoints"])
        codes, budget = list(TASKS), OPTIONS["budget"]
        arms = (*BASELINES, *MATRIX, *ABLATIONS)
        schedule = json.loads((ARCHIVE / "parallel-schedule.json").read_text())
        replace_or_check_json(OUT / "parallel-schedule.json", schedule)
        protocol = dict(version=SCORE_VERSION, candidate="negative_cached_adam_displacement",
                        reference="raw_sgd_loss_gradient", checkpoints=list(checkpoints),
                        checkpoint_weights=[0.5, 0.5], projection="fp32_countsketch",
                        projection_dimension=CONFIG["projection_dimension"],
                        projection_seed=CONFIG["projection_seed"], gemm="bf16", reduction="fp32",
                        score_disk="bf16", reserve_gib=12, budget=budget, seeds=list(SEEDS), chosen=chosen)
        replace_or_check_json(OUT / "score-protocol.json", protocol)
        logger.info("stage=config protocol=%s schedule=%s config=%s output=%s", protocol, schedule, CONFIG, OUT)
        with stage(logger, "frozen-inputs"):
            source = read_candidate_pool(OPTIONS["source_windows"])
            reuse = index_baselines()
            logger.info("stage=baseline-reuse complete_cells=%d shared_models=%d", *reuse)
        if not (OUT / "stage0/.complete").is_file():
            phase = "sign-check"
            publish(phase)
            with stage(logger, phase):
                sign_check(source, checkpoints, chosen)
            phase = "sgd-reference-cache"
            publish(phase)
            with stage(logger, phase):
                cache_references(checkpoints, chosen)
            phase = "sgd-gradient-geometry"
            publish(phase)
            with stage(logger, phase):
                run_geometry(checkpoints, logger)
            phase = "dense-selection"
            publish(phase)
            with stage(logger, phase):
                torch.cuda.empty_cache()
                original_reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
                try:
                    with cuda_memory_record(OUT / "process-resources" / str(run_id) / "selection", logger):
                        prepare(source, codes, budget, checkpoints, logger, on_task_complete=records)
                finally:
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original_reduction
                compare_selections()
            (OUT / "stage0").mkdir(exist_ok=True)
            complete(OUT / "stage0")
        phase = "seed-order"
        publish(phase)
        first, second = plan(codes, arms, checkpoints)
        workers = schedule["exclusive_workers"]
        with stage(logger, phase):
            with ParallelTraining(OUT, chosen, len(source), budget, f"seed-order-{run_id}", 2*workers,
                                  logger, track_events=True) as pool:
                pool.grow(workers)
                with SeedOrder(OUT, pool, codes, SEEDS, arms, first, second, workers, logger,
                               refresh_records=records) as order:
                    order.finish()
                    pool.finish()
        phase = "paired-reporting"
        publish(phase)
        with stage(logger, phase):
            report.stage1(OUT, codes, SEEDS, arms)
            report.stage2(OUT, codes, SEEDS)
            optional_linear(source, chosen, codes, logger)
        elapsed = (datetime.now(ZoneInfo("Asia/Shanghai")) - datetime.fromisoformat(started_at)).total_seconds()
        attempt_elapsed = time.monotonic() - begun
        publish("complete", "complete", elapsed_seconds=elapsed, attempt_elapsed_seconds=attempt_elapsed)
        logger.info("stage=summary output=%s total_wall_seconds=%.3f attempt_elapsed_seconds=%.3f",
                    OUT, elapsed, attempt_elapsed)
        resource_report.snapshot("final")
        complete(OUT)
    except BaseException as error:
        publish(phase, "failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
