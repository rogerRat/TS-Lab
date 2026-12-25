"""RQ10: Naive online dynamic batch-level gradient selection for Chronos-2 LoRA.

Implements:
- Per-step fresh candidate resampling (N_src=128) and exact per-sample LoRA
  gradients via forward/backward hooks (zero recomputation, zero disk caching).
- Reference compass estimation (N_ref=min(len(history), 128)) with refresh
  interval R in {1, 5}.
- Variant 1 (selection): top25 (top 32 of 128) vs filter_bot25 (drop bottom 32,
  uniformly subsample 1/3 of remaining 96 -> 32).
- Variant 2 (mixture): slct (external only) vs union (two-door 14305 : M_ref;
  ref never enters source ranking; updated ref samples always use fresh
  gradients on current theta_t, strictly decoupled from R=5 scoring cache).
- Dual-checkpoint evaluation ONLY at:
  1) budget_equiv (first step where cumulative fwd/bwd windows >= 32,000),
  2) step_1000 (1,000 actual optimizer updates).
- Continuous unattended queue: 8 representative tasks first, then remaining 24.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/exp/less-lora"))
sys.path.insert(0, str(ROOT / "scripts/exp/lead-v0-gradient-alignment"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from configs.logger import configure_logger, format_duration
from configs.paths import OUTPUT_ROOTS, output_path
from core import CONFIG, OPTIONS, SEEDS, TASKS, complete, evaluate, model, source_data, stage, task_data, write_json

EXP_NAME = "less-lora-v0-dynamic"
OUTPUT_ROOTS[EXP_NAME] = ROOT / "outputs" / EXP_NAME

RANK = 16
N_SRC = 128
B_EFF = 32
N_REF_CAP = 128
MICRO_BATCH = 32
TOTAL_STEPS = 1000
BUDGET_EQUIV_WINDOWS = TOTAL_STEPS * B_EFF  # 32,000 fwd/bwd windows
UNION_SRC_WEIGHT = int(OPTIONS["budget"])   # 14,305 (matches union-rand)
SGD_LR = 0.02
ADAMW_LR = 2e-4

# 8 representative tasks (2 per history-capacity bucket), followed seamlessly by remaining 24.
PRIORITY_8 = ("07", "01", "16", "32", "03", "29", "10", "23")
ORDERED_TASKS = PRIORITY_8 + tuple(code for code in sorted(TASKS) if code not in PRIORITY_8)

ARMS = (
    ("dyn-slct-top25-r1", "top25", "slct", 1),
    ("dyn-slct-top25-r5", "top25", "slct", 5),
    ("dyn-slct-bot25-r1", "filter_bot25", "slct", 1),
    ("dyn-slct-bot25-r5", "filter_bot25", "slct", 5),
    ("dyn-union-top25-r1", "top25", "union", 1),
    ("dyn-union-top25-r5", "top25", "union", 5),
    ("dyn-union-bot25-r1", "filter_bot25", "union", 1),
    ("dyn-union-bot25-r5", "filter_bot25", "union", 5),
)
ARM_MAP = {arm[0]: arm for arm in ARMS}


class LoraPerSampleGradCapture:
    """Capture exact per-sample LoRA Linear weight gradients in one fwd+bwd pass."""

    def __init__(self, torch_model: torch.nn.Module):
        self.modules: list[tuple[str, torch.nn.Linear, int]] = []
        self.params: list[torch.nn.Parameter] = []
        self.offsets: list[tuple[int, int, tuple[int, ...]]] = []
        offset = 0
        for name, mod in torch_model.named_modules():
            if isinstance(mod, torch.nn.Linear) and mod.weight.requires_grad:
                # Chronos-2 layer.1 is group_self_attention with shape [S, B, D].
                batch_dim = 1 if ".layer.1." in name else 0
                self.modules.append((name, mod, batch_dim))
                self.params.append(mod.weight)
                n = mod.weight.numel()
                self.offsets.append((offset, offset + n, tuple(mod.weight.shape)))
                offset += n
        if not self.modules:
            raise ValueError("No trainable LoRA Linear modules found")
        self.total_numel = offset
        self.enabled = False
        self._acts: dict[int, torch.Tensor] = {}
        self._grads: list[torch.Tensor | None] = [None] * len(self.modules)
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        for idx, (_name, mod, bdim) in enumerate(self.modules):
            self._handles.append(mod.register_forward_hook(self._make_fwd(idx)))
            self._handles.append(mod.register_full_backward_hook(self._make_bwd(idx, bdim)))

    def _make_fwd(self, idx: int):
        def hook(_mod, inp, _out):
            if self.enabled:
                self._acts[idx] = inp[0].detach()
        return hook

    def _make_bwd(self, idx: int, bdim: int):
        def hook(_mod, _grad_in, grad_out):
            if not self.enabled:
                return
            x = self._acts.pop(idx)
            go = grad_out[0].detach()
            if bdim == 0:
                g = torch.einsum("bso,bsi->boi", go.float(), x.float())
            else:
                g = torch.einsum("sbo,sbi->boi", go.float(), x.float())
            self._grads[idx] = g.reshape(x.shape[bdim], -1)
        return hook

    def pop_batch_grads(self) -> torch.Tensor:
        out = torch.cat(self._grads, dim=1)
        self._grads = [None] * len(self.modules)
        self._acts.clear()
        return out

    def write_flat_grad(self, flat_grad: torch.Tensor) -> None:
        for param, (start, stop, shape) in zip(self.params, self.offsets):
            param.grad = flat_grad[start:stop].reshape(shape).to(dtype=param.dtype)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.no_grad()
def native_loss(adapter, pool, batch: int = 32) -> float:
    """Compute exact Chronos-2 mean native quantile loss in eval mode."""
    model_obj = adapter.load()
    was_training = model_obj.training
    model_obj.eval()
    total = 0.0
    try:
        for start in range(0, len(pool), batch):
            end = min(start + batch, len(pool))
            losses = adapter.normalized_per_window_losses(
                pool[np.arange(start, end)],
                context_length=CONFIG["context"],
                prediction_length=CONFIG["horizon"],
            )
            total += float(losses.float().sum().item())
    finally:
        model_obj.train(was_training)
    mean = total / len(pool)
    if not math.isfinite(mean):
        raise ValueError("Nonfinite native quantile loss")
    return mean


def compute_sum_grad(adapter, capture: LoraPerSampleGradCapture, windows: np.ndarray,
                     micro_batch: int = MICRO_BATCH) -> torch.Tensor:
    """Compute sum of raw LoRA gradients over windows on current parameters (no hooks)."""
    capture.enabled = False
    model_obj = adapter.load()
    grad_sum = torch.zeros(capture.total_numel, dtype=torch.float32, device=capture.params[0].device)
    for start in range(0, len(windows), micro_batch):
        chunk = windows[start:min(start + micro_batch, len(windows))]
        model_obj.zero_grad(set_to_none=True)
        losses = adapter.normalized_per_window_losses(
            chunk,
            context_length=CONFIG["context"],
            prediction_length=CONFIG["horizon"],
        )
        losses.sum().backward()
        flat = torch.cat([p.grad.detach().float().reshape(-1) for p in capture.params])
        grad_sum.add_(flat)
    model_obj.zero_grad(set_to_none=True)
    return grad_sum


def compute_per_sample_grads(adapter, capture: LoraPerSampleGradCapture, windows: np.ndarray,
                             micro_batch: int = MICRO_BATCH) -> torch.Tensor:
    """Compute exact [N, P_LoRA] FP32 per-sample LoRA gradients on current parameters."""
    capture.enabled = True
    model_obj = adapter.load()
    chunks = []
    try:
        for start in range(0, len(windows), micro_batch):
            chunk = windows[start:min(start + micro_batch, len(windows))]
            model_obj.zero_grad(set_to_none=True)
            losses = adapter.normalized_per_window_losses(
                chunk,
                context_length=CONFIG["context"],
                prediction_length=CONFIG["horizon"],
            )
            losses.sum().backward()
            chunks.append(capture.pop_batch_grads())
    finally:
        capture.enabled = False
        model_obj.zero_grad(set_to_none=True)
    return torch.cat(chunks, dim=0)


def select_indices(scores: torch.Tensor, selector: str, k_keep: int, rng: np.random.Generator) -> np.ndarray:
    """Select k_keep indices from N_src=128 scored candidates.

    - top25: keep top 25% (32 of 128); if k_keep < 32 (union), uniformly subsample k_keep from top 32.
    - filter_bot25: drop bottom 25% (32 of 128), uniformly subsample k_keep from remaining 96 (ignoring score).
    """
    n = int(scores.numel())
    if k_keep <= 0:
        return np.empty(0, dtype=np.int64)
    q_count = n // 4  # 32 when n=128
    order = torch.argsort(scores, descending=True).cpu().numpy()
    if selector == "top25":
        pool = order[:q_count]
        if k_keep == len(pool):
            return pool
        return rng.choice(pool, size=k_keep, replace=False)
    if selector == "filter_bot25":
        pool = order[: n - q_count]  # remaining 75% (96)
        return rng.choice(pool, size=k_keep, replace=False)
    raise ValueError(f"Unknown selector: {selector}")


def make_optimizer(params, optimizer_name: str):
    if optimizer_name == "sgd":
        return torch.optim.SGD(params, lr=SGD_LR, momentum=0.0, weight_decay=0.0, foreach=False)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            params, lr=ADAMW_LR, betas=tuple(CONFIG["betas"]),
            eps=CONFIG["eps"], weight_decay=CONFIG["weight_decay"], foreach=False,
        )
    raise ValueError(f"Unknown optimizer: {optimizer_name}")


def evaluate_checkpoint(adapter, history, test, scales, dest: Path, tag: str, step: int,
                        ledger: dict, grad_norm: float, logger) -> dict:
    """Save adapter snapshot and run rolling MASE/WQL + native loss evaluation."""
    adapter_dir = dest / f"adapter_{tag}"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter.load().save_pretrained(adapter_dir, safe_serialization=True)
    ref_loss = native_loss(adapter, history)
    tst_loss = native_loss(adapter, test)
    metrics = evaluate(adapter, test, scales, logger)
    payload = dict(
        tag=tag,
        step=step,
        mase=float(metrics["mase"]),
        wql=float(metrics["wql"]),
        native_ref_loss=ref_loss,
        native_tst_loss=tst_loss,
        last_update_grad_norm=grad_norm,
        evaluation_wall_seconds=float(metrics["evaluation_wall_seconds"]),
        compute_ledger=dict(ledger),
    )
    write_json(dest / f"eval_{tag}.json", payload)
    return payload


def run_cell(task_code: str, arm_name: str, seed: int, optimizer_name: str,
             out_root: Path, steps: int = TOTAL_STEPS, budget_windows: int = BUDGET_EQUIV_WINDOWS) -> dict:
    """Execute one (task, arm, seed) RQ10 unit with dual-checkpoint evaluation."""
    _, selector, lane, refresh_r = ARM_MAP[arm_name]
    dest = output_path(EXP_NAME, out_root / f"{arm_name}-seed-{seed}" / task_code)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / ".complete").exists():
        return json.loads((dest / "summary.json").read_text())

    logger = configure_logger(
        f"rq10-{optimizer_name}", EXP_NAME, f"{arm_name}-s{seed}-t{task_code}", "run",
        script_stage_format=True, heartbeat_interval_seconds=OPTIONS["heartbeat_seconds"],
    )
    started = time.monotonic()
    source = source_data()
    history, test, scales, _safe_ends = task_data(task_code)
    m_ref = len(history)
    n_ref = min(m_ref, N_REF_CAP)
    p_ref = (m_ref / (m_ref + UNION_SRC_WEIGHT)) if lane == "union" else 0.0

    contract = dict(
        task=task_code, arm=arm_name, selector=selector, lane=lane,
        refresh_interval=refresh_r, seed=seed, optimizer=optimizer_name,
        lr=SGD_LR if optimizer_name == "sgd" else ADAMW_LR,
        rank=RANK, n_src=N_SRC, b_eff=B_EFF, n_ref=n_ref,
        m_ref=m_ref, p_ref=p_ref, steps=steps, budget_equiv_windows=budget_windows,
        union_src_weight=UNION_SRC_WEIGHT, micro_batch=MICRO_BATCH,
    )
    write_json(dest / "contract.json", contract)
    logger.info(
        "stage=config task=%s arm=%s seed=%d opt=%s n_ref=%d p_ref=%.4f steps=%d",
        task_code, arm_name, seed, optimizer_name, n_ref, p_ref, steps,
    )

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    adapter, engine = model(RANK, seed)
    capture = LoraPerSampleGradCapture(engine.model)
    opt = make_optimizer(capture.params, optimizer_name)

    rng_src = np.random.default_rng(seed * 100003 + int(task_code) * 97 + 11)
    rng_ref = np.random.default_rng(seed * 100003 + int(task_code) * 97 + 23)
    rng_sel = np.random.default_rng(seed * 100003 + int(task_code) * 97 + 37)
    rng_door = np.random.default_rng(seed * 100003 + int(task_code) * 97 + 53)
    rng_ref_upd = np.random.default_rng(seed * 100003 + int(task_code) * 97 + 71)

    ledger = dict(
        total_fb_windows=0,
        ref_compass_windows=0,
        src_scored_windows=0,
        src_updated_windows=0,
        src_discarded_windows=0,
        ref_updated_windows=0,
    )
    cached_ref_dir: torch.Tensor | None = None
    eval_budget: dict | None = None
    grad_norms: list[float] = []
    mean_sel_scores: list[float] = []
    mean_all_scores: list[float] = []
    train_start = time.monotonic()

    try:
        engine.model.train()
        for step_idx in range(steps):
            step_num = step_idx + 1

            # 1) Reference compass refresh every R steps
            if step_idx % refresh_r == 0:
                if m_ref <= n_ref:
                    ref_rows = np.arange(m_ref)
                else:
                    ref_rows = rng_ref.choice(m_ref, size=n_ref, replace=False)
                ref_sum = compute_sum_grad(adapter, capture, history[ref_rows])
                ref_norm = float(torch.linalg.vector_norm(ref_sum).item())
                if not math.isfinite(ref_norm) or ref_norm == 0.0:
                    raise ValueError(f"Zero or nonfinite reference gradient at step {step_num}")
                cached_ref_dir = ref_sum / ref_norm
                del ref_sum
                ledger["ref_compass_windows"] += n_ref
                ledger["total_fb_windows"] += n_ref

            # 2) Fresh candidate resampling and exact per-sample gradients on current theta_t
            src_rows = rng_src.integers(0, len(source), size=N_SRC)
            cand_grads = compute_per_sample_grads(adapter, capture, source[src_rows])
            ledger["src_scored_windows"] += N_SRC
            ledger["total_fb_windows"] += N_SRC

            # 3) Score source candidates ONLY (ref never enters ranking)
            cand_norms = torch.linalg.vector_norm(cand_grads, dim=1).clamp_min(1e-12)
            scores = (cand_grads @ cached_ref_dir) / cand_norms
            mean_all_scores.append(float(scores.mean().item()))

            if lane == "union":
                b_ref = int(rng_door.binomial(B_EFF, p_ref))
                b_src = B_EFF - b_ref
            else:
                b_ref = 0
                b_src = B_EFF

            sel_idx = select_indices(scores, selector, b_src, rng_sel)
            if len(sel_idx) > 0:
                src_grad_sum = cand_grads[torch.as_tensor(sel_idx, device=cand_grads.device)].sum(dim=0)
                mean_sel_scores.append(float(scores[sel_idx].mean().item()))
            else:
                src_grad_sum = torch.zeros(capture.total_numel, dtype=torch.float32, device=cand_grads.device)
            # Release per-sample gradients immediately (never persisted to disk)
            del cand_grads, cand_norms, scores
            ledger["src_updated_windows"] += b_src
            ledger["src_discarded_windows"] += (N_SRC - b_src)

            # 4) In union mode, compute FRESH gradients on current theta_t for updated ref samples
            if b_ref > 0:
                ref_upd_rows = rng_ref_upd.integers(0, m_ref, size=b_ref)
                ref_upd_sum = compute_sum_grad(adapter, capture, history[ref_upd_rows])
                ledger["ref_updated_windows"] += b_ref
                ledger["total_fb_windows"] += b_ref
                final_grad = (src_grad_sum + ref_upd_sum) / float(B_EFF)
                del ref_upd_sum
            else:
                final_grad = src_grad_sum / float(B_EFF)
            del src_grad_sum

            # 5) Apply exact gradient update
            update_norm = float(torch.linalg.vector_norm(final_grad).item())
            if not math.isfinite(update_norm):
                raise ValueError(f"Nonfinite update gradient norm at step {step_num}")
            grad_norms.append(update_norm)
            capture.write_flat_grad(final_grad)
            del final_grad
            if optimizer_name == "adamw":
                torch.nn.utils.clip_grad_norm_(capture.params, CONFIG["max_grad_norm"])
            opt.step()
            opt.zero_grad(set_to_none=True)

            # 6) Checkpoint 1: Equal total compute budget (only once)
            if eval_budget is None and ledger["total_fb_windows"] >= budget_windows:
                logger.info(
                    "stage=eval-budget task=%s arm=%s seed=%d step=%d total_fb=%d",
                    task_code, arm_name, seed, step_num, ledger["total_fb_windows"],
                )
                eval_budget = evaluate_checkpoint(
                    adapter, history, test, scales, dest, "budget", step_num, ledger, update_norm, logger,
                )
                engine.model.train()

            if step_num == 1 or step_num % 100 == 0 or step_num == steps:
                elapsed = time.monotonic() - train_start
                eta = format_duration(elapsed * (steps - step_num) / step_num)
                logger.info(
                    "stage=train task=%s arm=%s seed=%d step=%d/%d total_fb=%d grad_norm=%.4f eta=%s",
                    task_code, arm_name, seed, step_num, steps, ledger["total_fb_windows"], update_norm, eta,
                )

        # 7) Checkpoint 2: Equal 1,000 actual update steps
        eval_1000 = evaluate_checkpoint(
            adapter, history, test, scales, dest, "step1000", steps, ledger, grad_norms[-1], logger,
        )
        summary = dict(
            contract=contract,
            budget=eval_budget,
            step1000=eval_1000,
            mean_update_grad_norm=float(np.mean(grad_norms)),
            mean_selected_score=float(np.mean(mean_sel_scores)) if mean_sel_scores else None,
            mean_all_score=float(np.mean(mean_all_scores)) if mean_all_scores else None,
            total_wall_seconds=time.monotonic() - started,
        )
        write_json(dest / "summary.json", summary)
        complete(dest)
        logger.info(
            "stage=done task=%s arm=%s seed=%d budget_mase=%.5f step1000_mase=%.5f wall=%s out=%s",
            task_code, arm_name, seed,
            eval_budget["mase"] if eval_budget else float("nan"),
            eval_1000["mase"], format_duration(summary["total_wall_seconds"]), dest,
        )
        return summary
    finally:
        capture.remove()
        del adapter, engine, opt, cached_ref_dir
        torch.cuda.empty_cache()


def _worker_entry(job):
    task_code, arm_name, seed, optimizer_name, out_root_str, steps, budget_windows = job
    return run_cell(task_code, arm_name, seed, optimizer_name, Path(out_root_str), steps, budget_windows)


def build_jobs(tasks: tuple[str, ...], arms: tuple[str, ...], seeds: tuple[int, ...],
               optimizer_name: str, out_root: Path, steps: int, budget_windows: int):
    """Build continuous job queue: seed-by-seed, priority 8 tasks first then remaining 24."""
    jobs = []
    for seed in seeds:
        for task_code in tasks:
            for arm_name in arms:
                dest = out_root / f"{arm_name}-seed-{seed}" / task_code
                if not (dest / ".complete").exists():
                    jobs.append((task_code, arm_name, seed, optimizer_name, str(out_root), steps, budget_windows))
    return jobs


def main():
    parser = argparse.ArgumentParser(description="RQ10 naive online dynamic gradient selection runner")
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--tasks", nargs="+", default=list(ORDERED_TASKS))
    parser.add_argument("--arms", nargs="+", default=[a[0] for a in ARMS])
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--budget-windows", type=int, default=BUDGET_EQUIV_WINDOWS)
    args = parser.parse_args()

    out_root = output_path(EXP_NAME, OUTPUT_ROOTS[EXP_NAME] / f"rq10-{args.optimizer}")
    out_root.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(
        f"rq10-queue-{args.optimizer}", EXP_NAME, f"queue-{args.optimizer}", "run",
        script_stage_format=True, heartbeat_interval_seconds=OPTIONS["heartbeat_seconds"],
    )
    jobs = build_jobs(
        tuple(args.tasks), tuple(args.arms), tuple(args.seeds),
        args.optimizer, out_root, args.steps, args.budget_windows,
    )
    total_units = len(args.tasks) * len(args.arms) * len(args.seeds)
    logger.info(
        "stage=queue-start optimizer=%s workers=%d pending=%d total=%d out=%s",
        args.optimizer, args.workers, len(jobs), total_units, out_root,
    )
    started = time.monotonic()
    if not jobs:
        complete(out_root)
        logger.info("stage=queue-complete optimizer=%s elapsed=%s out=%s", args.optimizer, "0s", out_root)
        return

    stop_requested = False

    def handle_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        logger.warning("stage=signal signum=%d message=graceful-shutdown-requested", signum)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    if args.workers <= 1:
        for idx, job in enumerate(jobs, 1):
            if stop_requested:
                break
            _worker_entry(job)
            elapsed = time.monotonic() - started
            eta = format_duration(elapsed * (len(jobs) - idx) / idx)
            logger.info("stage=queue-progress done=%d/%d eta=%s", idx, len(jobs), eta)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            futures = {pool.submit(_worker_entry, job): job for job in jobs}
            done = 0
            try:
                for fut in as_completed(futures):
                    fut.result()
                    done += 1
                    elapsed = time.monotonic() - started
                    eta = format_duration(elapsed * (len(jobs) - done) / done)
                    logger.info("stage=queue-progress done=%d/%d eta=%s", done, len(jobs), eta)
                    if stop_requested:
                        for pending_fut in futures:
                            pending_fut.cancel()
                        break
            finally:
                pool.shutdown(wait=True, cancel_futures=True)

    if not stop_requested:
        complete(out_root)
        logger.info(
            "stage=queue-complete optimizer=%s elapsed=%s out=%s",
            args.optimizer, format_duration(time.monotonic() - started), out_root,
        )


if __name__ == "__main__":
    main()
