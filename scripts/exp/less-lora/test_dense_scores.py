"""Check quantized replay against an independently ranked score matrix."""
import numpy as np
import pytest
import torch

from dense_scores import replay_linear, replay_rr
from scoring import ranked_prefix, round_robin


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replay")
def test_replay_signed_absolute_linear_and_prefix_refill():
    rng = np.random.default_rng(1)
    # Duplicated reference rows force a ranking prefix refill. Quantized ties
    # include both signs and signed zeros; invalid rows are never selectable.
    half = rng.integers(-8, 9, size=217).astype(np.float32)
    half[0] = -0.0
    scores = np.stack((half, half, -half))
    valid = np.ones(scores.shape[1], dtype=bool)
    valid[[1, 7, 13]] = False
    scores[:, ~valid] = -np.inf
    bits = torch.from_numpy(scores).to(torch.bfloat16).view(torch.int16).numpy()
    budget = 161
    refs = np.arange(len(scores))
    mask = torch.from_numpy(valid).cuda()
    for absolute in (False, True):
        target = np.abs(scores) if absolute else scores.copy()
        target[:, ~valid] = -np.inf
        full = np.stack([ranked_prefix(row, budget) for row in target])
        replay = replay_rr(bits, refs, mask, budget, absolute, [])
        np.testing.assert_array_equal(replay, round_robin(full, len(valid), budget))
    linear = scores.mean(0)
    np.testing.assert_array_equal(replay_linear(bits, refs, mask, budget, []),
                                  ranked_prefix(linear, budget))

