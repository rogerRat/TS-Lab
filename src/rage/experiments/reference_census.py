"""Prepare and audit reference gradient caches."""
from __future__ import annotations

from dataclasses import asdict, replace
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .reference_geometry import summarize_trajectory, summarize_task, alignment_summary

SCHEMA = 'reference-census-20260921-v1'


def read_json(path):
    return json.loads(Path(path).read_text())


def publish(path, value):
    from assets.gradient.cache import atomic_json
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)


def safe_references(inputs, task, c, h):
    """Validate exhaustive native finite segments against the pre-exam manifest."""
    from .development_inputs import load_fragments
    inputs = Path(inputs)
    manifest = read_json(inputs / f'{task}__manifest.json')
    required = dict(full_reference_history=True, formal_exam_excluded_from_reference=True,
                    source_training_only=True, context_length=c, prediction_length=h)
    if any(manifest.get(k) != v for k, v in required.items()):
        raise ValueError(f'{task}: safe full-history identity missing/mismatched')
    if manifest.get('dataset') != task:
        raise ValueError('reference dataset identity mismatch')
    fragments = load_fragments(inputs / f'{task}__reference.npz')
    expected = {}
    for series in manifest['series']:
        for segment in series['reference_segments']:
            fid = int(segment['fragment_id'])
            if fid in expected or not 0 <= segment['start'] < segment['stop'] <= series['exam_boundary']:
                raise ValueError('duplicate segment or unsafe reference boundary')
            expected[fid] = (str(series['entity']), segment['stop']-segment['start'])
    if len(fragments) != len(expected) or len({f.fragment_id for f in fragments}) != len(fragments):
        raise ValueError('full reference fragment coverage mismatch')
    for f in fragments:
        if expected.get(f.fragment_id) != (f.entity_id, len(f.data)) or not np.isfinite(f.data).all():
            raise ValueError('reference segment identity/finite values mismatch')
        if len(f.data) < c+h:
            raise ValueError('manifest contains a segment without legal starts')
    return fragments, manifest


def inventory(runs):
    rows = []
    identities = {}
    for run in map(Path, runs):
        config = read_json(run/'protocol.json')
        c, h = config['context_length'], config['prediction_length']
        for task in config['datasets']:
            refs, manifest = safe_references(config['inputs'], task, c, h)
            n = sum(len(f.data)-c-h+1 for f in refs)
            for student in config['students']:
                key = (student, task)
                identity = dict(inputs=config['inputs'], manifest=manifest, c=c, h=h,
                                model_path=config.get('model_paths', {}).get(student))
                if key in identities and identities[key] != identity:
                    raise ValueError(f'conflicting reference/model identity across runs: {key}')
                duplicate = key in identities
                identities[key] = identity
                models = list((run/'students'/student).glob('model.json'))
                models += sorted(run.glob(f'rounds/seed*/students/{student}/model.json'))
                model = read_json(models[0]) if models else {}
                d = model.get('projection_dimension')
                timings = []
                cache_root = Path(config.get('gradient_cache_source') or run/'grad_cache')
                for timing_path in cache_root.glob('*/gradient_timing.json'):
                    for rec in read_json(timing_path).get('records', []):
                        if rec.get('identity', {}).get('model', {}).get('student') == student and rec.get('gradient_windows', 0)>0:
                            timings.append(rec['gradient_seconds']/rec['gradient_windows'])
                seconds = float(np.median(timings)) if timings else None
                rows.append(dict(run=str(run), student=student, dataset=task,
                    reference_fragments=len(refs), legal_windows=n, stride=1,
                    already_listed_reference=duplicate, projection_dimension=d,
                    gradient_bytes_bf16_lower_bound=n*d*2 if d else None,
                    historical_seconds_per_window=seconds,
                    estimated_gradient_seconds=n*seconds if seconds is not None else None,
                    note='BF16 gradient payload only; add IDs, losses, index, source draws, working memory and headroom'))
    return dict(schema=SCHEMA, status='planned_not_computed', runs=list(map(str, runs)), tasks=rows,
                unique_model_task_pairs=len(identities),
                unique_reference_windows=sum(r['legal_windows'] for r in rows if not r['already_listed_reference']))


def fragment_request(fragment, dataset, lo, hi, c, h):
    from assets.gradient.cache import WindowRequest
    starts = np.arange(lo+1, hi+1, dtype=np.int64)
    def windows(rows):
        locations = starts[rows]-1
        return fragment.data[locations[:, None]+np.arange(c+h)]
    return WindowRequest(dataset, np.column_stack((np.full(len(starts), fragment.fragment_id), starts)), windows)


def prepare_with_oom(cache, request):
    import torch
    from rage.execution import execution_policy
    while True:
        try:
            cache.prepare([request])
            return
        except torch.cuda.OutOfMemoryError:
            policy = execution_policy(cache.engine)
            current = policy.batch_size(cache.engine, 'gradient', fallback=32, count=len(request.ids))
            if current <= 1:
                raise
            cache.engine.execution = replace(policy, gradient_batch=max(1, current//2))
            torch.cuda.empty_cache()
            print('CENSUS_OOM_RETRY', current, '->', cache.engine.execution.gradient_batch, flush=True)


def validate_probe(probe, windows):
    """Small native check: independent batched rows agree with single windows."""
    losses, gradients = probe.batch_gradient_sketch(windows)
    singles = [probe.batch_gradient_sketch(windows[i:i+1]) for i in range(len(windows))]
    losses, gradients = np.asarray(losses), np.asarray(gradients)
    single_loss = np.concatenate([np.asarray(x[0]) for x in singles])
    single_gradient = np.concatenate([np.asarray(x[1]) for x in singles])
    if losses.shape != (len(windows),) or gradients.ndim != 2 or gradients.shape != single_gradient.shape:
        raise ValueError('probe does not return independent [N] losses and [N,D] gradients')
    if not all(np.isfinite(a).all() for a in (losses, gradients, single_loss, single_gradient)):
        raise ValueError('nonfinite native probe smoke result')
    denominator = np.maximum(np.linalg.norm(gradients,axis=1),np.linalg.norm(single_gradient,axis=1))
    delta = np.linalg.norm(gradients-single_gradient,axis=1)
    error = np.divide(delta,denominator,out=np.zeros_like(delta),where=denominator>0)
    loss_error = np.abs(losses-single_loss)/np.maximum(np.maximum(np.abs(losses),np.abs(single_loss)),1e-30)
    result = dict(windows=len(windows),loss_relative_error=loss_error.tolist(),
                  gradient_relative_l2_error=error.tolist(), tolerance=.05,
                  passed=bool(np.max(error)<=.05 and np.max(loss_error)<=.05))
    return result


def fragment_geometry(f, reader, c, h, crb, chunk):
    from rage.crb import CRBEngine
    from .reference_geometry import cosine
    n = len(f.data)-c-h+1
    def gradients(fragment, starts):
        # CRB requests need not be consecutive; preserve exact request order.
        return np.concatenate([reader.read(int(s)-1,int(s)) for s in starts])
    result = CRBEngine(crb, gradients).process_fragment(f)
    metrics = summarize_trajectory(reader.read, n, lags=(1,h,c+h),chunk=chunk,anchors=result.anchors)
    values=np.asarray(f.data,dtype=np.float64);scale=float(values.std())
    metrics['signal']=dict(std=scale,zero_fraction=float(np.mean(values==0)),constant=bool(scale==0),
        lag1_correlation=cosine(values[:-1]-values[:-1].mean(),values[1:]-values[1:].mean()),
        normalized_step_rms=float(np.sqrt(np.square(np.diff(values)).mean())/scale) if scale else None,
        standardized_early_late_mean_shift=float(abs(values[-max(1,len(values)//4):].mean()-values[:max(1,len(values)//4)].mean())/scale) if scale else None)
    return dict(metrics,fragment_id=int(f.fragment_id),entity_id=f.entity_id)


def collect_references(cache, refs, task, c, h, crb, *, chunk, progress=None, overlap_geometry=True):
    from .reference_execution import PublishedGradientRows
    namespace = 'reference:'+task
    rows = []
    pending = None
    # At most one CPU geometry job plus one active GPU fragment. CPU only
    # receives immutable published shard locations, never the live cache.
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='reference-geometry') as executor:
        for f in refs:
            n = len(f.data)-c-h+1
            for lo in range(0,n,chunk):
                request=fragment_request(f,namespace,lo,min(n,lo+chunk),c,h)
                prepare_with_oom(cache,request)
                if progress:
                    progress(f.fragment_id,min(n,lo+chunk),n)
            reader=PublishedGradientRows(cache,namespace,f.fragment_id,n)
            if pending is not None:
                rows.append(pending.result())
            if overlap_geometry:
                pending=executor.submit(fragment_geometry,f,reader,c,h,crb,chunk)
            else:
                rows.append(fragment_geometry(f,reader,c,h,crb,chunk));pending=None
        if pending is not None:
            rows.append(pending.result())
    expected = sum(len(f.data)-c-h+1 for f in refs)
    actual = sum(1 for key in cache.rows if key[0] == namespace)
    if actual != expected:
        raise ValueError(f'census coverage mismatch {task}: {actual} != {expected}')
    summary = summarize_task(rows)
    # Sensitivity: actual native channels may have several finite segments.
    entities = sorted({r['entity_id'] for r in rows})
    weights = np.asarray([1/len(entities)/sum(x['windows'] for x in rows if x['entity_id']==r['entity_id'])*r['windows'] for r in rows])
    summary['native_entity_mean_raw'] = (weights @ np.asarray([r['mean_raw'] for r in rows])).tolist()
    summary['native_entity_mean_unit'] = (weights @ np.asarray([r['mean_unit'] for r in rows])).tolist()
    return dict(coverage=dict(expected=expected, actual=actual, complete=True, stride=1),
                weighting='equal_finite_reference_fragment_primary; native_entity_equal_sensitivity',
                summary=summary, trajectories=rows)
