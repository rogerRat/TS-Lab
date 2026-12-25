"""Regression checks for stateless SGD and bounded scoring."""
import numpy as np
import pytest
import torch

from core import TrainingRecipe, fine_tune
from dense_scores import replay_linear, replay_rr
from followup import partition
from sgd_sgd import ScoreRows


class QuadraticLoss:
    def __init__(self):
        self.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.fill_(2.0)

    def training_loss(self, windows):
        x = torch.from_numpy(windows)
        return self.model(x).square().mean()


def test_sgd_matches_unclipped_gradient(tmp_path):
    engine = QuadraticLoss()
    recipe = TrainingRecipe(learning_rate=0.1, epochs=1, batch_size=2, micro_batch_size=1, min_lr_ratio=1.0)
    path = tmp_path / "state.pt"
    result = fine_tune(engine, np.ones((2, 1), np.float32), steps=2, batch_size=2,
                       learning_rate=0.1, seed=0, recipe=recipe, pure_sgd=True, resume_path=path)
    torch.testing.assert_close(engine.model.weight, torch.tensor([[1.28]]))
    state = torch.load(path, weights_only=False)
    assert state["contract"]["optimizer"] == "sgd"
    assert state["optimizer"]["state"] == {}
    assert result["sample_exposures"] == 4


def test_b128_keeps_short_trajectories_and_final_bounds():
    ids = np.array([(series, time) for series, n in enumerate((3, 127, 257))
                    for time in range(n)])
    blocks, sizes, membership, first = partition(ids, 128)
    assert sizes.tolist() == [3, 127, 129, 128]
    np.testing.assert_equal(np.concatenate(blocks), np.arange(len(ids)))
    np.testing.assert_equal(membership[first], np.arange(len(blocks)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replay")
def test_on_demand_and_disk_replay_match():
    values = torch.tensor([[3., 2., -1., 0., 1., 2.],
                           [3., 2., 2., -1., 0., 2.],
                           [3., 2., 2., 1., 0., 2.]], device="cuda").to(torch.bfloat16).view(torch.int16)

    class Bank:
        def score(self, refs, norms, checkpoints, metric, valid):
            return values[refs[0]]

    index = torch.arange(len(values), device="cuda")
    valid = torch.ones(values.shape[1], dtype=torch.bool, device="cuda")
    matrix = values.cpu().numpy()
    stream = ScoreRows(Bank(), [index], [index], valid, collect_linear=True)
    rows = np.arange(len(values))
    np.testing.assert_equal(replay_rr(matrix, rows, valid, 4, False, []),
                            replay_rr(stream, rows, valid, 4, False, []))
    prior = stream.linear_prior()
    assert prior[1] == len(rows)
    np.testing.assert_equal(replay_linear(matrix, rows, valid, 4, []),
                            replay_linear(stream, rows, valid, 4, [], prior=prior))
