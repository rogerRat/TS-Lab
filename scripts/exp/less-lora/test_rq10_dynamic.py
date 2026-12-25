"""Unit and GPU smoke tests for RQ10 naive online dynamic gradient selection."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/exp/less-lora"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from core import CONFIG, model, task_data
import rq10_dynamic as rq10


def test_select_indices():
    scores = torch.arange(128, dtype=torch.float32)
    rng = np.random.default_rng(0)

    top32 = rq10.select_indices(scores, "top25", 32, rng)
    assert len(top32) == 32 and len(set(top32.tolist())) == 32
    assert set(top32.tolist()) == set(range(96, 128))

    top10 = rq10.select_indices(scores, "top25", 10, rng)
    assert len(top10) == 10 and set(top10.tolist()).issubset(set(range(96, 128)))

    bot32 = rq10.select_indices(scores, "filter_bot25", 32, rng)
    assert len(bot32) == 32 and len(set(bot32.tolist())) == 32
    # Must exclude bottom 32 (indices 0..31)
    assert all(i >= 32 for i in bot32.tolist())
    # Should sample across 32..127 (not only top 32)
    assert any(i < 96 for i in bot32.tolist())

    empty = rq10.select_indices(scores, "top25", 0, rng)
    assert len(empty) == 0
    print("[PASS] test_select_indices")


def test_ordered_tasks_and_arms():
    assert len(rq10.PRIORITY_8) == 8
    assert len(rq10.ORDERED_TASKS) == 32
    assert len(set(rq10.ORDERED_TASKS)) == 32
    assert rq10.ORDERED_TASKS[:8] == rq10.PRIORITY_8
    assert len(rq10.ARMS) == 8
    print("[PASS] test_ordered_tasks_and_arms")


def test_per_sample_grad_exactness():
    adapter, engine = model(rq10.RANK, 0)
    engine.model.eval()
    capture = rq10.LoraPerSampleGradCapture(engine.model)
    try:
        history, *_ = task_data("07")
        w = history[np.arange(8)]
        losses_gt = adapter.normalized_per_window_losses(
            w, context_length=CONFIG["context"], prediction_length=CONFIG["horizon"]
        )
        gt = []
        for i in range(len(w)):
            g = torch.autograd.grad(losses_gt[i], capture.params, retain_graph=(i < len(w) - 1))
            gt.append(torch.cat([x.detach().float().reshape(-1) for x in g]))
        gt = torch.stack(gt)

        hk = rq10.compute_per_sample_grads(adapter, capture, w, micro_batch=8)
        rel_diff = (gt - hk).norm().item() / gt.norm().item()
        assert rel_diff < 5e-3, f"Relative diff too high: {rel_diff}"

        sum_g = rq10.compute_sum_grad(adapter, capture, w, micro_batch=8)
        sum_rel_diff = (hk.sum(dim=0) - sum_g).norm().item() / sum_g.norm().item()
        assert sum_rel_diff < 5e-3, f"Sum grad relative diff too high: {sum_rel_diff}"
        print(f"[PASS] test_per_sample_grad_exactness (rel={rel_diff:.3e}, sum_rel={sum_rel_diff:.3e})")
    finally:
        capture.remove()
        del adapter, engine
        torch.cuda.empty_cache()


def test_end_to_end_smoke():
    tmp_root = Path(rq10.OUTPUT_ROOTS[rq10.EXP_NAME]) / "_smoke_test_rq10"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    try:
        # Test 1: slct + top25 + R=5 (6 steps, budget=400 windows -> triggers around step 3)
        res1 = rq10.run_cell(
            task_code="07", arm_name="dyn-slct-top25-r5", seed=0, optimizer_name="sgd",
            out_root=tmp_root, steps=6, budget_windows=400,
        )
        assert res1["budget"] is not None
        assert res1["step1000"]["step"] == 6
        assert 1 <= res1["budget"]["step"] < 6
        assert res1["step1000"]["compute_ledger"]["ref_compass_windows"] == 2 * 110  # steps 0 and 5
        assert res1["step1000"]["compute_ledger"]["src_scored_windows"] == 6 * 128
        assert res1["step1000"]["compute_ledger"]["src_updated_windows"] == 6 * 32
        assert res1["step1000"]["compute_ledger"]["src_discarded_windows"] == 6 * 96
        assert res1["step1000"]["compute_ledger"]["ref_updated_windows"] == 0
        assert np.isfinite(res1["budget"]["mase"]) and np.isfinite(res1["step1000"]["mase"])

        # Test 2: union + filter_bot25 + R=5 (6 steps, task 10 has large M_ref=16152 -> p_ref > 0.5)
        res2 = rq10.run_cell(
            task_code="10", arm_name="dyn-union-bot25-r5", seed=0, optimizer_name="adamw",
            out_root=tmp_root, steps=6, budget_windows=450,
        )
        assert res2["budget"] is not None
        assert res2["step1000"]["compute_ledger"]["ref_compass_windows"] == 2 * 128
        assert res2["step1000"]["compute_ledger"]["ref_updated_windows"] > 0
        total_upd = (
            res2["step1000"]["compute_ledger"]["src_updated_windows"]
            + res2["step1000"]["compute_ledger"]["ref_updated_windows"]
        )
        assert total_upd == 6 * 32
        assert (tmp_root / "dyn-union-bot25-r5-seed-0" / "10" / ".complete").exists()
        assert (tmp_root / "dyn-union-bot25-r5-seed-0" / "10" / "eval_budget.json").exists()
        assert (tmp_root / "dyn-union-bot25-r5-seed-0" / "10" / "eval_step1000.json").exists()
        print(
            "[PASS] test_end_to_end_smoke"
        )
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root)


if __name__ == "__main__":
    test_select_indices()
    test_ordered_tasks_and_arms()
    test_per_sample_grad_exactness()
    test_end_to_end_smoke()
    print("ALL RQ10 TESTS PASSED")
