import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from rage.core import TimeSeriesFragment
from rage.experiments.development_inputs import save_fragments, load_fragments
from rage.experiments.optimization import learning_rate_factor, optimizer_options
from rage.experiments.train_eval import fine_tune


def engine():
    torch.manual_seed(8)
    model = torch.nn.Linear(4, 2)
    return SimpleNamespace(model=model, device="cpu", training_loss=lambda w:
        (model(torch.tensor(w[:, :4])) - torch.tensor(w[:, 4:])).square().mean())


def test_microbatch_accumulation_matches_effective_batch():
    windows = np.arange(120, dtype=np.float32).reshape(20, 6) / 100
    a, b = engine(), engine()
    kwargs = dict(steps=5, batch_size=7, learning_rate=.001, seed=4)
    fine_tune(a, windows, **kwargs)
    fine_tune(b, windows, **kwargs, training_options={"micro_batch_size": 2})
    for left, right in zip(a.model.parameters(), b.model.parameters()):
        torch.testing.assert_close(left, right, atol=1e-7, rtol=1e-6)


def test_bias_and_norm_can_be_excluded_from_weight_decay(tmp_path):
    tiny = engine()
    path = tmp_path / "resume.pt"
    fine_tune(tiny, np.ones((4, 6), dtype=np.float32), steps=1, batch_size=2,
              learning_rate=.001, seed=0, weight_decay=.1,
              training_options={"exclude_bias_norm": True}, resume_path=path)
    groups = torch.load(path, weights_only=False)["optimizer"]["param_groups"]
    assert [group["weight_decay"] for group in groups] == [.1, 0.]
    assert all(len(group["params"]) == 1 for group in groups)


def test_custom_optimizer_and_schedule_resume_exactly(tmp_path):
    windows = np.arange(120, dtype=np.float32).reshape(20, 6) / 100
    options = dict(betas=[.9, .95], eps=1e-7, max_grad_norm=.1, micro_batch_size=2,
                   schedule="cosine", min_lr_ratio=.5, warmup_ratio=.25, schedule_steps=8)
    kwargs = dict(steps=8, batch_size=4, learning_rate=.001, seed=4,
                  weight_decay=.1, training_options=options)
    a, b = engine(), engine()
    fine_tune(a, windows, **kwargs)
    path = tmp_path / "resume.pt"
    def interrupt(step):
        if step == 5:
            raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        fine_tune(b, windows, **kwargs, resume_path=path, checkpoint_steps=[4, 8], on_step=interrupt)
    fine_tune(b, windows, **kwargs, resume_path=path)
    for left, right in zip(a.model.parameters(), b.model.parameters()):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    state = torch.load(path, weights_only=False)
    group = state["optimizer"]["param_groups"][0]
    assert group["betas"] == (.9, .95) and group["eps"] == 1e-7 and group["weight_decay"] == .1
    assert group["lr"] == pytest.approx(.001 * learning_rate_factor(7, optimizer_options(options, batch_size=4, steps=8)))
    with pytest.raises(ValueError, match="contract"):
        fine_tune(engine(), windows, **dict(kwargs, training_options={**options, "max_grad_norm": 1.}), resume_path=path)
