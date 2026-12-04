"""Checks for the LEAD window geometry, ranking and cache recovery."""
from logging import getLogger
from types import SimpleNamespace

import numpy as np
import pytest

from run import source_sketches, summarize
from data import WindowPool, time_windows
from scoring import ranked_prefix, round_robin


def test_complete_safe_and_rolling_windows():
    values = np.arange(5200, dtype=np.float32)
    history, test, safe_end = time_windows(values, 320, 270, 1024, 64, 64)
    assert history[-1] + 1088 == safe_end
    assert (np.diff(history) == 64).all()
    forecasts = test + 1024
    assert forecasts.tolist() == [4930, 4994, 5058, 5122]
    values[4994] = np.nan
    _, finite_test, _ = time_windows(values, 320, 270, 1024, 64, 64)
    np.testing.assert_array_equal(finite_test, test[:1])


def test_round_robin_matches_explicit_greedy_and_restarts_cycle():
    scores = np.array([
        [2, 2, 1, 3, -np.inf, 0, -2],
        [0, 2, 2, 3, -np.inf, -2, 1],
    ], dtype=np.float32)
    count = 5
    rankings = np.stack([ranked_prefix(row, count) for row in scores])
    expected = []
    for turn in range(count):
        candidates = [row for row in range(scores.shape[1]) if row not in expected]
        expected.append(max(candidates, key=lambda row: (scores[turn % len(scores), row], -row)))
    np.testing.assert_array_equal(round_robin(rankings, scores.shape[1], count), expected)
    assert expected == [3, 1, 0, 2, 5]


def test_recover_source_shards_and_reject_contract_change(tmp_path):
    class Probe:
        config = SimpleNamespace(model_path="warmup")
        calls = 0

        def batch_gradient_sketch(self, windows, batch_size):
            self.calls += 1
            return (np.ones(len(windows)), np.ones((len(windows), 2), dtype=np.float32))

    pool = WindowPool(np.arange(8), np.array([0, 8]), np.array([[0, 0], [0, 2], [0, 4]]), 2)
    config = dict(shard_rows=2, projection_dimension=2, projection_seed=0, gradient_batch=1)
    probe = Probe()
    source_sketches(pool, probe, tmp_path, config, getLogger(__name__))
    assert probe.calls == 2
    (tmp_path / "00000002.npz").unlink()
    source_sketches(pool, probe, tmp_path, config, getLogger(__name__))
    assert probe.calls == 3
    with pytest.raises(ValueError, match="contract"):
        source_sketches(pool, probe, tmp_path, dict(config, projection_seed=42), getLogger(__name__))


def test_all_three_paired_mase_comparisons():
    cells = {"task": {0: {"rand": {"mase": 1.5}, "hist": {"mase": 1.25},
                         "oracle": {"mase": 1.0}}}}
    result = summarize(cells)["task"]
    assert {key: value["mean"] for key, value in result.items()} == {
        "hist-rand": -0.25, "oracle-hist": -0.25, "oracle-rand": -0.5}


def test_linear_matches_explicit_mean_cosine_across_shards():
    from scoring import linear_top_rows, unit_rows

    source = np.array([[1, 0], [0, 1], [4, 4], [0, 0], [-1, -1]], dtype=np.float32)
    references, _ = unit_rows(np.array([[3, 0], [0, 7]], dtype=np.float32))
    directions, valid = unit_rows(source)
    scores = (directions @ references.T).mean(axis=1)
    scores[~valid] = -np.inf
    result, eligible = linear_top_rows([source[:2], source[2:]], references, 2)
    np.testing.assert_array_equal(result, np.argsort(-scores, kind="stable")[:2])
    np.testing.assert_array_equal(result, [2, 0])
    assert eligible == 4


def test_linear_keeps_stable_ids_when_reference_directions_cancel():
    from scoring import linear_top_rows

    source = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    references = np.array([[1, 0], [-1, 0]], dtype=np.float32)
    result, _ = linear_top_rows([source], references, 1)
    np.testing.assert_array_equal(result, [1])
    with pytest.raises(ValueError, match="valid source"):
        linear_top_rows([source], references, 3)
