"""Unit tests for reusable optimization and orchestration modules in scripts/tools."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.tools import (
    dense_scoring,
    fast_selection,
    moment_projection,
    paired_stats,
    runtime,
    shard_io,
    worker_pool,
)


def _reference_round_robin(rankings: np.ndarray, source_count: int, count: int) -> np.ndarray:
    taken = np.zeros(source_count, dtype=bool)
    cursors = np.zeros(len(rankings), dtype=np.int64)
    chosen = np.empty(count, dtype=np.int64)
    for step in range(count):
        ref = step % len(rankings)
        row = rankings[ref]
        cursor = cursors[ref]
        while taken[row[cursor]]:
            cursor += 1
        candidate = row[cursor]
        taken[candidate] = True
        chosen[step] = candidate
        cursors[ref] = cursor + 1
    return chosen


def test_runtime_json_contracts_and_reclaim(tmp_path: Path) -> None:
    contract = tmp_path / "contract.json"
    runtime.replace_or_check_json(contract, {"a": 1, "b": [2, 3]})
    runtime.replace_or_check_json(contract, {"b": [2, 3], "a": 1})
    with pytest.raises(ValueError, match="Frozen contract differs"):
        runtime.replace_or_check_json(contract, {"a": 2})

    assert not runtime.is_complete(tmp_path)
    runtime.mark_complete(tmp_path)
    assert runtime.is_complete(tmp_path)

    runtime.ensure_free_disk(tmp_path, 1)

    target_file = tmp_path / "artifact.bin"
    target_file.write_bytes(b"x" * 4096)
    symlink = tmp_path / "link.bin"
    symlink.symlink_to(target_file)
    manifest_dir = tmp_path / "manifests"
    count, manifest, _ = runtime.reclaim_files(
        [symlink, target_file],
        manifest_dir,
        target_free_bytes=1,
        disk_probe_path=tmp_path,
    )
    assert count == 0
    assert target_file.exists()

    monkey = pytest.MonkeyPatch()

    def fake_disk_usage(_path):
        return SimpleNamespace(free=0 if target_file.exists() else 1024)

    monkey.setattr(runtime.shutil, "disk_usage", fake_disk_usage)
    try:
        removed, manifest2, free = runtime.reclaim_files(
            [symlink, target_file],
            manifest_dir,
            target_free_bytes=512,
            disk_probe_path=tmp_path,
        )
    finally:
        monkey.undo()
    assert removed == 1
    assert not target_file.exists()
    assert symlink.is_symlink()
    assert free == 1024
    rows = [json.loads(line) for line in manifest2.read_text(encoding="ascii").splitlines()]
    assert len(rows) == 1 and rows[0]["path"] == str(target_file)


@pytest.mark.parametrize("save", (np.savez, np.savez_compressed))
def test_mapped_npz_array_matches_numpy(tmp_path: Path, save) -> None:
    path = tmp_path / "shard.npz"
    expected = np.arange(30, dtype=np.float32).reshape(6, 5)
    save(path, ids=np.arange(6), sketches=expected)
    np.testing.assert_array_equal(shard_io.mapped_npz_array(path), expected)


def test_resident_blocks_budget() -> None:
    vectors = (torch.ones((8, 4)),)
    valid = torch.ones(8, dtype=torch.bool)
    cache = shard_io.ResidentBlocks(136)
    assert cache.put(0, vectors, valid) is True
    assert cache.put(8, vectors, valid) is False
    assert cache.used == 136
    assert cache.get(8) is None
    assert cache.get(0) is not None


def test_sharded_ranker_linear_and_rr(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_candidates, dim, shard_rows, n_refs, budget = 45, 8, 16, 10, 18
    ids = np.arange(n_candidates, dtype=np.int64)
    sketches_c0 = rng.standard_normal((n_candidates, dim), dtype=np.float32)
    sketches_c1 = rng.standard_normal((n_candidates, dim), dtype=np.float32)
    # Inject zero-norm rows that must never be selected.
    sketches_c0[[3, 19]] = 0.0
    sketches_c1[[25]] = 0.0

    dir0, dir1 = tmp_path / "c0", tmp_path / "c1"
    dir0.mkdir()
    dir1.mkdir()
    for start in range(0, n_candidates, shard_rows):
        end = min(start + shard_rows, n_candidates)
        np.savez(dir0 / f"{start:08d}.npz", ids=ids[start:end], sketches=sketches_c0[start:end])
        np.savez(dir1 / f"{start:08d}.npz", ids=ids[start:end], sketches=sketches_c1[start:end])

    ref0 = rng.standard_normal((n_refs, dim), dtype=np.float32)
    ref1 = rng.standard_normal((n_refs, dim), dtype=np.float32)
    ranker = fast_selection.ShardedRanker(
        [dir0, dir1], ids, shard_rows, metric="cos", device="cpu", resident_budget_bytes=0
    )
    refs = ranker.reference_vectors([ref0, ref1])

    u0, v0 = fast_selection.unit_rows(sketches_c0)
    u1, v1 = fast_selection.unit_rows(sketches_c1)
    ru0, rv0 = fast_selection.unit_rows(ref0)
    ru1, rv1 = fast_selection.unit_rows(ref1)
    valid = v0 & v1
    ref_valid = rv0 & rv1
    sim = 0.5 * (ru0[ref_valid] @ u0.T + ru1[ref_valid] @ u1.T)
    sim[:, ~valid] = -np.inf

    linear_expected = fast_selection.ranked_prefix(sim.mean(0), budget)
    np.testing.assert_array_equal(ranker.linear(refs, budget), linear_expected)

    for absolute in (False, True):
        target = np.abs(sim) if absolute else sim.copy()
        target[:, ~valid] = -np.inf
        full = np.stack([fast_selection.ranked_prefix(row, budget) for row in target])
        rr_expected = _reference_round_robin(full, n_candidates, budget)
        rr_actual = ranker.round_robin(refs, budget, absolute=absolute, prefix_size=6, refill_threshold=2)
        np.testing.assert_array_equal(rr_actual, rr_expected)


def test_temporal_nms_rr_disjoint_windows() -> None:
    rng = np.random.default_rng(11)
    width = 4
    # 2 trajectories of 10 positions each -> window ids (traj, start)
    ids = np.array([(0, i) for i in range(10)] + [(1, i) for i in range(10)], dtype=np.int64)
    offsets = np.array([0, 20, 40], dtype=np.int64)
    left, right = fast_selection.overlap_bounds(ids, offsets, width)
    matrix = torch.from_numpy(rng.standard_normal((len(ids), 6), dtype=np.float32))
    matrix = matrix / torch.linalg.vector_norm(matrix, dim=1, keepdim=True)
    refs = torch.from_numpy(rng.standard_normal((4, 6), dtype=np.float32))
    refs = refs / torch.linalg.vector_norm(refs, dim=1, keepdim=True)
    valid = np.ones(len(ids), dtype=bool)
    chosen, _ = fast_selection.temporal_nms_round_robin(
        matrix, refs, valid, left, right, budget=4, prefix_size=5, ref_tile=2
    )
    assert len(chosen) == 4
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            t_i, s_i = ids[chosen[i]]
            t_j, s_j = ids[chosen[j]]
            if t_i == t_j:
                assert abs(int(s_i) - int(s_j)) >= width


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA dense scoring and replay")
def test_dense_scoring_build_and_replay(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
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
        full = np.stack([fast_selection.ranked_prefix(row, budget) for row in target])
        replay = dense_scoring.replay_rr(bits, refs, mask, budget, absolute=absolute)
        np.testing.assert_array_equal(replay, _reference_round_robin(full, len(valid), budget))
    np.testing.assert_array_equal(
        dense_scoring.replay_linear(bits, refs, mask, budget),
        fast_selection.ranked_prefix(scores.mean(0), budget),
    )

    # Also verify DenseScoreBank.from_shards + build_score_matrix pinned-overlap writer.
    n_cand, dim, shard_rows = 64, 8, 32
    ids = np.arange(n_cand, dtype=np.int64)
    cand = rng.standard_normal((n_cand, dim), dtype=np.float32)
    cand[5] = 0.0
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for start in range(0, n_cand, shard_rows):
        end = min(start + shard_rows, n_cand)
        np.savez(shard_dir / f"{start:08d}.npz", ids=ids[start:end], sketches=cand[start:end])
    bank = dense_scoring.DenseScoreBank.from_shards({0: shard_dir}, ids, shard_rows, device="cuda")
    ref_sketches = {0: rng.standard_normal((12, dim), dtype=np.float32)}
    indices, report = dense_scoring.build_score_matrix(
        bank,
        tmp_path / "score-cache",
        tmp_path / "score-cache/task/hist-cos",
        ref_sketches,
        [0],
        "cos",
        row_block=5,
        reserve_bytes=1,
        use_overlap_writer=True,
        label="test",
    )
    assert len(indices) == 12
    assert report["writer"] == "pinned-overlap"
    saved = np.load(tmp_path / "score-cache/task/hist-cos/scores.npy", mmap_mode="r", allow_pickle=False)
    assert saved.shape == (12, n_cand)


def _dummy_pool_worker(queue, finished, _index, _label, events):
    for item in iter(queue.get, None):
        if events is not None:
            events.put(item)
        with finished.get_lock():
            finished.value += 1


def _dummy_bench_worker(_dest, _level, index, _steps, ready, start_event, samples):
    ready[index] = 1
    start_event.wait()
    samples[index * 2] = 0.01
    samples[index * 2 + 1] = 1024.0


def test_worker_pool_dispatcher_and_tuning(tmp_path: Path) -> None:
    done_dir = tmp_path / "done_job"
    runtime.mark_complete(done_dir)
    with worker_pool.WorkerPool(
        _dummy_pool_worker,
        queue_depth=2,
        completion_fn=lambda payload: done_dir if payload == "skip" else None,
        track_events=True,
    ) as pool:
        pool.grow(1)
        with worker_pool.ReadyJobDispatcher(pool) as dispatcher:
            dispatcher.submit([("k_skip", "skip"), ("k_norm", "norm")], priority=False)
            dispatcher.submit([("k_prio", "prio"), ("k_norm", "dup")], priority=True)
            dispatcher.finish()
        pool.finish()
        seen = []
        while not pool.events.empty():
            seen.append(pool.events.get())
        assert set(seen) == {"norm", "prio"}
        assert pool.finished.value == 2

    best, rows = worker_pool.tune_worker_concurrency(
        _dummy_bench_worker, tmp_path, levels=(1, 2), steps=5
    )
    assert len(rows) == 2
    assert best["workers"] == 2


def test_moment_projector_single_pass() -> None:
    dim = 16
    p_len = 10
    hashes = torch.arange(p_len, dtype=torch.int64) % dim
    signs = torch.where(torch.arange(p_len) % 2 == 0, 1.0, -1.0)
    hasher = SimpleNamespace(hashes=hashes, signs=signs)

    class FakeProbe:
        device = torch.device("cpu")
        projector = SimpleNamespace(hashers=[hasher])

        def _batched_gradient_sketch(self, windows, project_gradient=None):
            batch = len(windows)
            grads = torch.arange(batch * p_len, dtype=torch.float32).reshape(batch, p_len) + 1.0
            if project_gradient is not None:
                grads = project_gradient(0, grads)
            out = torch.zeros((batch, dim), dtype=torch.float32)
            out.index_add_(1, hashes, grads * signs)
            return torch.ones(batch, dtype=torch.float32), out.numpy()

    adam = SimpleNamespace(
        moments=[(torch.full((p_len,), 0.5), torch.full((p_len,), 4.0))],
        beta2=0.999,
        bias2=0.5,
        eps=1e-8,
    )
    projector = moment_projection.MomentProjector(FakeProbe(), adam, dim)
    windows = np.zeros((3, 6), dtype=np.float32)
    _, only_raw = projector.project_batch(windows, ("raw",))
    _, only_v = projector.project_batch(windows, ("v-only",))
    _, both = projector.project_batch(windows, ("raw", "v-only"))
    np.testing.assert_allclose(both["raw"], only_raw["raw"], atol=1e-6)
    np.testing.assert_allclose(both["v-only"], only_v["v-only"], atol=1e-6)
    anchor = projector.zero_input_anchor()
    assert anchor.shape == (dim,) and np.isfinite(anchor).all()


def test_paired_stats() -> None:
    metrics = {
        ("arm", "01", 0): {"mase": 0.8, "wql": 0.9},
        ("arm", "02", 0): {"mase": 1.0, "wql": 1.0},
        ("base", "01", 0): {"mase": 1.0, "wql": 1.0},
        ("base", "02", 0): {"mase": 1.0, "wql": 1.0},
    }
    res = paired_stats.compare_paired_metrics(
        lambda who, code, seed: metrics[(who, code, seed)],
        "arm",
        "base",
        ("01", "02"),
        (0,),
        {"all": ("01", "02")},
        replicates=200,
        seed=0,
    )
    mase_summary = [row for row in res["summary"] if row["metric"] == "mase"][0]
    assert pytest.approx(mase_summary["mean"]) == -0.1
    assert mase_summary["wins"] == 1
    assert mase_summary["ties"] == 1
    assert mase_summary["losses"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA telemetry")
def test_cuda_memory_record_and_determinism(tmp_path: Path) -> None:
    runtime.configure_torch_determinism()
    dest = tmp_path / "telemetry"
    with runtime.cuda_memory_record(dest, interval_seconds=0.05):
        _ = torch.empty((16, 16), device="cuda")
    payload = json.loads((dest / "cuda-memory.json").read_text(encoding="ascii"))
    assert payload["scope"] == "pytorch_cuda_allocator"
    assert payload["peak_allocated_bytes"] >= 0
