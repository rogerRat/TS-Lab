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
    cells = {"task": {0: {"rand": {"mase": 1.5}, "hist-slct": {"mase": 1.25},
                         "tst-slct": {"mase": 1.0}}}}
    result = summarize(cells)["task"]
    assert {key: value["mean"] for key, value in result.items()} == {
        "hist-slct-rand": -0.25, "tst-slct-hist-slct": -0.25, "tst-slct-rand": -0.5}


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



def test_source_workers_publish_only_assigned_shards(tmp_path):
    class Probe:
        config = SimpleNamespace(model_path="warmup")

        def batch_gradient_sketch(self, windows, batch_size):
            return np.ones(len(windows)), windows.astype(np.float32)

    pool = WindowPool(np.arange(4), np.array([0, 4]), np.array([[0, 0], [0, 2]]), 2)
    config = dict(shard_rows=1, projection_dimension=2, projection_seed=0, gradient_batch=1)
    logger = getLogger(__name__)
    source_sketches(pool, Probe(), tmp_path, config, logger, assigned=[(1, 2)])
    assert (tmp_path / "00000001.npz").is_file()
    assert not (tmp_path / "00000000.npz").exists()
    assert not (tmp_path / ".complete").exists()
    with pytest.raises(FileNotFoundError):
        source_sketches(pool, None, tmp_path, config, logger, checkpoint="warmup")
    source_sketches(pool, Probe(), tmp_path, config, logger, assigned=[(0, 1)])
    source_sketches(pool, None, tmp_path, config, logger, checkpoint="warmup")
    assert (tmp_path / ".complete").is_file()


def test_fev_uses_native_test_boundary_and_independent_targets(tmp_path):
    import datetime
    import pyarrow as pa
    import pyarrow.parquet as pq

    from data import read_fev

    length = 1550
    start = datetime.datetime(2026, 1, 1)
    timestamp = [start + datetime.timedelta(hours=i) for i in range(length)]
    path = tmp_path / "test.parquet"
    pq.write_table(pa.table({
        "id": ["one"], "timestamp": [timestamp],
        "a": [np.arange(length)], "b": [np.arange(length) + 100],
    }), path)
    config = {"context": 1024, "horizon": 64, "reference_stride": 64, "seasonality": 96}
    native = {"horizon": 48, "num_windows": 4, "target": ["a", "b"],
              "initial_cutoff": timestamp[1199].isoformat()}
    history, test, scales, details = read_fev({"fev": native, "files": [path]}, config)
    assert [row["test_start"] for row in details] == [1200, 1200]
    assert [row["test_end"] for row in details] == [1392, 1392]
    assert test.ids.tolist() == [[0, 176], [0, 240], [0, 304], [1, 176], [1, 240], [1, 304]]
    assert history.ids.tolist() == [[0, 48], [0, 112], [1, 48], [1, 112]]
    np.testing.assert_array_equal(scales, [96, 96])
    assert test[np.array([0, 3])][:, 1024].tolist() == [1200, 1300]


def test_parallel_rr_keeps_serial_selection(tmp_path):
    import torch

    from run import select_rr

    rng = np.random.default_rng(7)
    source = torch.as_tensor(rng.integers(-2, 3, (90, 8)), dtype=torch.float32)
    references = rng.integers(-2, 3, (130, 8)).astype(np.float32)
    valid = np.ones(len(source), dtype=bool)
    valid[:5] = False
    args = references, source, valid, 30, tmp_path, getLogger(__name__)
    np.testing.assert_array_equal(select_rr(*args, rank_workers=4), select_rr(*args))


def test_resident_linear_keeps_explicit_mean_cosine():
    import torch

    from run import resident_linear_top_rows
    from scoring import linear_top_rows, unit_rows

    raw = np.array([[2, 0], [0, 3], [1, 1], [-1, 1], [0, 0]], dtype=np.float32)
    source, valid = unit_rows(raw)
    references, _ = unit_rows(np.array([[2, 0], [1, 5]], dtype=np.float32))
    expected, count = linear_top_rows([raw], references, 3)
    actual, actual_count = resident_linear_top_rows(torch.from_numpy(source), valid, references, 3)
    np.testing.assert_array_equal(actual, expected)
    assert actual_count == count


def test_combined_pool_keeps_all_rows_and_draw_order():
    from data import CombinedPool
    from run import TrackedPool
    history = WindowPool(np.arange(8), np.array([0, 8]),
                         np.array([[0, 0], [0, 2]]), 2)
    selected = WindowPool(np.arange(20, 30), np.array([0, 10]),
                          np.array([[0, 0], [0, 2], [0, 4]]), 2)
    pool = CombinedPool(history, selected)
    assert len(pool) == 5
    rows = np.array([4, 0, 2, 1, 4])
    np.testing.assert_array_equal(pool[rows], [[24, 25], [0, 1], [20, 21], [2, 3], [24, 25]])
    tracker = TrackedPool(pool)
    expected = np.random.default_rng(0).integers(0, 5, size=32000)
    actual = tracker.sample_indices(np.random.default_rng(0), 32000)
    np.testing.assert_array_equal(actual, expected)
    assert tracker.component_draws["history"] == int((actual < 2).sum())
    assert sum(tracker.component_draws.values()) == 32000
    assert pool.metadata["history_windows"] == 2
    assert pool.metadata["selected_source_windows"] == 3


def test_zero_shot_reuses_single_evaluation_without_training(tmp_path, monkeypatch):
    import run
    calls = []
    monkeypatch.setattr(run, "output_path", lambda category, value: value)
    monkeypatch.setattr(run, "evaluate", lambda test, scales, checkpoint, config, logger:
                        calls.append(checkpoint) or dict(mase=1.0))
    destination = tmp_path / "zero-shot-metrics.json"
    first = run.zero_shot(None, None, destination, {"model_revision": "pinned"}, getLogger(__name__))
    second = run.zero_shot(None, None, destination, {"model_revision": "pinned"}, getLogger(__name__))
    assert first == second
    assert calls == [None]
    assert first["training"] is None
    assert (tmp_path / "zero-shot" / ".complete").is_file()


def test_formal_combined_arms_use_frozen_selection_and_budget(tmp_path, monkeypatch):
    import json
    import formal
    from data import CombinedPool
    source = WindowPool(np.arange(30), np.array([0, 30]),
                        np.array([[0, i] for i in range(20)]), 2)
    history = source.subset(np.array([0, 1, 2]))
    test = source.subset(np.array([5, 6]))
    config = dict(source="unused", training_steps=1000, batch_size=32,
                  selection_percent=10, model_revision="pinned")
    calls = []
    monkeypatch.setattr(formal, "read_source", lambda *args: (source, None))
    monkeypatch.setattr(formal, "read_task", lambda *args: (history, test, np.ones(1), None))
    monkeypatch.setattr(formal, "configure_logger", lambda *args: getLogger(__name__))
    monkeypatch.setattr(formal, "refresh", lambda: None)
    def fake_train(pool, output, config, steps, seed, logger):
        assert isinstance(pool, CombinedPool)
        assert len(pool) == 5
        assert steps == 1000
        calls.append(pool)
        output.mkdir()
        (output / "training.json").write_text(json.dumps(dict(
            seed=seed, initial_revision="pinned", steps=steps, sample_exposures=32000)))
        return output / "checkpoint"
    monkeypatch.setattr(formal, "train", fake_train)
    monkeypatch.setattr(formal, "evaluate", lambda *args: dict(mase=1.0))
    for arm in ("hist-slct", "tst-slct"):
        dest = tmp_path / "selector-01" / (arm + "-selection")
        dest.mkdir(parents=True)
        np.save(dest / "selected.npy", [8, 9])
    jobs = [("rr", "reft+hist-slct", 0), ("rr", "reft+tst-slct", 0)]
    formal.train_and_evaluate(config, {}, tmp_path, jobs, 0)
    formal.train_and_evaluate(config, {}, tmp_path, jobs, 0)
    assert len(calls) == 2
    assert not json.loads((tmp_path / "selector-01/reft+hist-slct-seed-0-metrics.json").read_text())["test_informed"]
    assert json.loads((tmp_path / "selector-01/reft+tst-slct-seed-0-metrics.json").read_text())["test_informed"]
