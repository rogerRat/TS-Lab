from types import SimpleNamespace
import numpy as np
import torch

from rage.core import TimeSeriesFragment
from rage.experiments.arms import WindowIndex, streaming_random_select, RANDOM_SAMPLING_REVISION
from rage.experiments.train_eval import fine_tune


def test_random_training_draws_from_supplied_pool_with_replacement():
    pool = [TimeSeriesFragment(np.arange(n,dtype=np.float32)+i*100,
        entity_id=f'feasible::{i}',fragment_id=i) for i,n in enumerate([10,12])]
    index = WindowIndex(pool, context_length=4,prediction_length=2,stride=1)
    arm = streaming_random_select(index,n_select=2)
    assert len(arm.selected)==12 and arm.selected.budget_windows==2
    assert arm.diagnostics['random_sampling_revision']==RANDOM_SAMPLING_REVISION
    model = torch.nn.Linear(6,1)
    seen=[]
    def loss(windows):
        seen.append(windows.copy())
        return model(torch.from_numpy(windows)).square().mean()
    engine=SimpleNamespace(model=model,device='cpu',training_loss=loss)
    fine_tune(engine,arm.selected,steps=3,batch_size=32,learning_rate=1e-6,seed=7)
    rng=np.random.default_rng(7)
    expected=np.vstack([np.lib.stride_tricks.sliding_window_view(f.data,6) for f in pool])
    for batch in seen:
        draws=rng.integers(0,12,size=32)
        np.testing.assert_array_equal(batch,expected[draws])
        assert len(np.unique(draws))<len(draws)
    assert len(np.unique(np.concatenate(seen)[:,0]))>2
