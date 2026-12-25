"""Regression checks for score ties, prefix refill, and Adam displacement."""
import logging

import numpy as np
import torch

from core import CONFIG
from data import WindowPool
from gradients import AdamDirection
from scoring import ranked_prefix, round_robin, unit_rows
from selection import Ranker


def test_adam_direction_matches_adamw_without_decay():
    parameter = torch.nn.Parameter(torch.tensor([0.1, -0.5, 0.25]))
    lr = 0.01
    optimizer = torch.optim.AdamW([parameter], lr=lr, weight_decay=0)
    parameter.grad = torch.tensor([0.15, 0.05, -0.2])
    optimizer.step()
    initial = parameter.detach().clone()
    parameter.grad = torch.tensor([0.05, -0.1, 0.1])
    transform = AdamDirection([parameter], optimizer.state_dict(), 1, lr)
    transform.start_batch()
    displacement = transform(0, parameter.grad[None])[0]
    optimizer.step()
    torch.testing.assert_close(displacement, parameter.detach() - initial)
    np.testing.assert_allclose(transform.norms(), displacement.norm()[None].numpy())


def test_rankings_match_dense_reference(tmp_path, monkeypatch):
    monkeypatch.setitem(CONFIG, "shard_rows", 37)
    rng = np.random.default_rng(5)
    count = 163
    ids = np.column_stack((np.zeros(count, dtype=np.int64), np.arange(count)))
    source = WindowPool(np.empty(0), np.empty(0), ids, 4)
    vectors = [rng.integers(-2, 3, size=(count, 12)).astype(np.float32) for _ in range(2)]
    refs = [rng.integers(-2, 3, size=(8, 12)).astype(np.float32) for _ in range(2)]
    for checkpoint, array in enumerate(vectors):
        directory = tmp_path / "s01-grad-cache" / f"ckpt-{checkpoint}" / "source"
        directory.mkdir(parents=True)
        size = CONFIG["shard_rows"]
        for start in range(0, len(source), size):
            np.savez(directory / f"{start:08d}.npz",
                     ids=ids[start:start + size], sketches=array[start:start + size])
    logger = logging.getLogger("test")
    for metric in ("cos", "dot"):
        selector = Ranker(tmp_path, source, (0, 1), metric, "cpu")
        x, y = vectors, refs
        if metric == "cos":
            x = [unit_rows(array)[0] for array in x]
            y = [unit_rows(array)[0] for array in y]
        for absolute in (False, True):
            # Use a single reference to guarantee prefix exhaustion at turn 129.
            if absolute:
                y = [matrix[:1] for matrix in y]
                refs_in = [matrix[:1] for matrix in refs]
            else:
                refs_in = refs
            block_scores = (y[0] @ x[0].T + y[1] @ x[1].T) / 2
            if absolute:
                block_scores = np.abs(block_scores)
            if metric == "dot" or absolute:
                rankings = np.stack([ranked_prefix(row, 150) for row in block_scores])
                actual = selector.select(refs_in, 150, "rr", absolute, logger)
                expected = round_robin(rankings, len(source), 150)
                # Different GEMM reduction order can change exact FP32 cosine ties.
                if metric == "dot":
                    np.testing.assert_array_equal(actual, expected)
                else:
                    np.testing.assert_array_equal(np.sort(actual), np.sort(expected))
            else:
                actual = selector.select(refs_in, 150, "linear", False, logger)
                assert np.min(block_scores.mean(0)[actual]) >= np.sort(block_scores.mean(0))[-150] - 1e-7

