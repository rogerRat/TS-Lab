"""Verify that mapped and resident RR input data is unchanged."""
import numpy as np
import pytest
import torch

from rr_resident import ResidentBlocks, mapped_sketches


@pytest.mark.parametrize("save", (np.savez, np.savez_compressed))
def test_sketches_match_numpy(tmp_path, save):
    path = tmp_path / "shard.npz"
    expected = np.arange(30, dtype=np.float32).reshape(6, 5)
    save(path, ids=np.arange(6), sketches=expected)
    np.testing.assert_array_equal(mapped_sketches(path), expected)


def test_resident_budget_and_mask():
    vectors = (torch.ones((8, 4)),)
    valid = torch.ones(8, dtype=torch.bool)
    cache = ResidentBlocks(136)
    cache.put(0, vectors, valid)
    cache.put(8, vectors, valid)
    assert cache.used == 136
    assert cache.get(8) is None
    _, stored = cache.get(0)
    remaining = stored & ~torch.tensor([True] + [False] * 7)
    assert not remaining[0] and stored.all()
