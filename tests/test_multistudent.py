"""Offline contracts for the registered-student main table (no real-data jobs)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from adapters.foundation import build_adapter, get_model_spec
from adapters.foundation.training import FineTuneConfig
from rage.experiments.metrics import point_metrics
from rage.experiments.students import (STUDENTS, adapter_engine, atomic_json,
                                      run_student_task, worker_command)


class TinyAdapter:
    def __init__(self, key):
        self.spec = get_model_spec(key)
        torch.manual_seed(42)
        self._model = torch.nn.Linear(3, 1)

    def load(self):
        return self._model

    def training_loss(self, windows, **kwargs):
        x = torch.tensor(windows)
        return (self._model(x[:, :3]) - x[:, 3:]).square().mean()

    def forecast(self, contexts, **kwargs):
        with torch.no_grad():
            return self._model(torch.tensor(contexts)).numpy()


def make_manifest(tmp_path):
    windows = np.arange(32, dtype=np.float32).reshape(8, 4) / 10
    selection, exam = tmp_path / 'selection.npz', tmp_path / 'exam.npz'
    np.savez(selection, windows=windows, ids=np.array([(0, i*4+1) for i in range(8)]))
    np.savez(exam, windows=windows[:2], entities=np.array(['ETT_1H:a']*2), scales=np.ones(2))
    manifest = {'dataset':'ETT_1H', 'context_length':3, 'prediction_length':1,
                'training': {'epochs':4, 'batch_size':3, 'learning_rate':1e-5,
                             'weight_decay':.01,'gradient_clipping':None,'dtype':'float32','seeds':[0]},
                'exam': {'path':str(exam)},
                'selections': {'random':{'path':str(selection),
                                         'cost':{'wall_seconds':12.}}}}
    path = tmp_path / 'task.json'
    atomic_json(path,manifest)
    return path,manifest


def test_shared_artifact_workers_all_checkpoints_resume_and_restore(tmp_path):
    path,manifest=make_manifest(tmp_path)
    for student in ('timesfm-2.5','timemoe-200m'):
        engine=adapter_engine(TinyAdapter(student),3,1)
        original={k:v.clone() for k,v in engine.model.state_dict().items()}
        out=tmp_path/'students'/student
        run_student_task(student,path,out,engine=engine)
        cell=out/'cells'/'ETT_1H__random__seed0.json'
        result=json.loads(cell.read_text())
        assert [r['step'] for r in result['checkpoints']]==[3,6,8,11]
        assert result['selection_artifact']==manifest['selections']['random']['path']
        assert result['mase']==result['checkpoints'][-1]['metrics']['mase']
        assert 'sql' not in result and 'mae' not in result
        assert 'selection_cost' not in result  # Shared once, not billed to every student.
        for k,v in engine.model.state_dict().items():
            torch.testing.assert_close(v,original[k],rtol=0,atol=0)
        before=cell.read_bytes()
        run_student_task(student,path,out,engine=engine)
        assert cell.read_bytes()==before
        assert (out/'RUN.md').is_file()


def test_metric_series_equal_weight_zero_scale_separate():
    windows=np.zeros((4,4))
    result=point_metrics(windows,np.array([[1.],[1.],[5.],[10.]]),['a','a','b','constant'],
                         context_length=3,scales=np.array([1.,1.,1.,0.]))
    assert result['mase']==3.
    assert result['constant_series_mae']=={'constant':10.}
    assert 'sql' not in result


@pytest.mark.parametrize('student', STUDENTS)
def test_duplicate_selection_rows_reach_training_unchanged(tmp_path, monkeypatch, student):
    path, manifest = make_manifest(tmp_path)
    windows = np.repeat(np.arange(8, dtype=np.float32).reshape(2, 4), 4, axis=0)
    ids = np.repeat(np.array([(0, 1), (0, 5)]), 4, axis=0)
    np.savez(tmp_path / 'selection.npz', windows=windows, ids=ids)
    manifest['selections'] = {'tsds': manifest['selections']['random']}
    atomic_json(path, manifest)
    from rage.experiments import train_eval
    original_train = train_eval.run_arm_training
    received = []

    def train(*args, **kwargs):
        received.append(kwargs['source_windows'].copy())
        return original_train(*args, **kwargs)

    monkeypatch.setattr(train_eval, 'run_arm_training', train)
    # Inject the same tiny differentiable engine into all three worker routes.
    engine = adapter_engine(TinyAdapter('timesfm-2.5'), 3, 1)
    out = tmp_path / student
    run_student_task(student, path, out, engine=engine)
    np.testing.assert_array_equal(received[0], windows)
    result = json.loads((out / 'cells' / 'ETT_1H__tsds__seed0.json').read_text())
    assert [row['step'] for row in result['checkpoints']] == [3, 6, 8, 11]
    assert result['selection_coverage']['selected_windows'] == 8
    assert result['selection_coverage']['unique_windows'] == 2


def test_excluded_models_cannot_become_students_and_env_is_explicit(tmp_path):
    for key in ('sundial-base-128m','timesfm-3.0'):
        assert build_adapter(key)  # Historical adapters retained, not deployed.
        with pytest.raises(ValueError,match='excluded'):
            worker_command(key,tmp_path/'task.json',tmp_path/'out')
    command=worker_command('timemoe-200m',tmp_path/'task.json',tmp_path/'out')
    assert command[:6]==['conda','run','--no-capture-output','-n','rage-timemoe','python']
    assert worker_command('timemoe-200m',tmp_path/'t',tmp_path/'o',
                           environments={'timemoe-200m':'/env/bin/python'})[0]=='/env/bin/python'
    assert FineTuneConfig(512,64).weight_decay==.01
    assert FineTuneConfig(512,64).max_grad_norm is None




def test_official_timemoe_batch_is_shifted_all_selected_points_not_exam():
    from adapters.foundation.timemoe import native_training_batch
    x=np.array([[1,2,3,4],[5,5,5,5]],dtype=np.float32)
    batch=native_training_batch(x,device='cpu')
    expected=(x[0]-x[0].mean())/x[0].std()
    np.testing.assert_allclose(batch['input_ids'][0],expected[:-1])
    np.testing.assert_allclose(batch['labels'][0],expected[1:])
    assert torch.equal(batch['labels'][1],torch.zeros(3))
    assert batch['loss_masks'].sum()==6


def test_fev_scale_only_uses_history_before_each_forecast(monkeypatch,tmp_path):
    from rage.experiments import tasks
    values=np.arange(2000,dtype=np.float64)
    monkeypatch.setattr(tasks,'load_bundle_index',lambda path: None)
    monkeypatch.setattr(tasks,'_usable_full_series',lambda *a,**k: [('ETT_1H:a',values)])
    spec=tasks.TaskSpec(dataset='ETT_1H',load_dir=tmp_path)
    before=tasks.build_task_data(spec,context_length=512,prediction_length=64,pool_fragments=[])
    values[-64:]+=100000  # final exam future: cannot affect any forecast's y_past scale.
    after=tasks.build_task_data(spec,context_length=512,prediction_length=64,pool_fragments=[])
    np.testing.assert_array_equal(before.test_scales,after.test_scales)
    np.testing.assert_array_equal(before.reference_fragments[0].data,after.reference_fragments[0].data)
