"""Regression tests for extfut timing, projections, and exact selection."""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import multiprocessing as mp

import numpy as np
import pytest
import torch

import common
import extfut
from data import time_windows
from eval_lead_method_search_summary import compare
from run_lead_method_search_pipeline import pending_jobs

OPTIONS = dict(forecast_ratio_percent=20, recency_half_life=8,
               holt=dict(alpha=.4, beta=.2, phi=.9, short_phi=.6),
               ridge=dict(decay=.9, penalty=1., short_penalty=4.))
LOGGER = logging.getLogger(__name__)


def test_relative_forecast_budget():
    assert [extfut.forecast_count(t, 20, 20) for t in (1, 4, 5, 12, 30)] == [1, 1, 1, 2, 6]
    assert extfut.forecast_count(100, 7, 20) == 7
    assert extfut.forecast_count(100, 0, 20) == 0
    assert json.dumps(extfut.forecast_count(np.int64(12), 20, 20)) == "2"


@pytest.mark.parametrize("method", ("holt", "ridge"))
def test_single_valid_expert_and_constant_scores(method):
    np.testing.assert_array_equal(extfut.forecast_weights(method, np.array([-6]), 3, OPTIONS[method]),
                                  np.ones((1, 3)))
    times = np.array([-8, -6, -3, -1])
    matrix = extfut.forecast_weights(method, times, 4, OPTIONS[method])
    np.testing.assert_allclose(np.full(len(times), .75) @ matrix, .75)


def test_holt_projection_matches_scalar_recurrence_through_gaps():
    times = np.array([-5, -3, -2])
    scores = {-5: .1, -3: .8, -2: .5}
    alpha, beta, phi = .4, .2, .6
    level, trend = scores[times[0]], 0.
    forecast = []
    for time in range(times[0] + 1, 3):
        previous = level
        level += phi * trend
        if time in scores:
            level = (1 - alpha) * level + alpha * scores[time]
            trend = beta * (level - previous) + (1 - beta) * phi * trend
        else:
            trend *= phi
        if time > 0:
            forecast.append(level)
    weights = extfut.forecast_weights("holt", times, 2, OPTIONS["holt"])
    np.testing.assert_allclose(list(scores.values()) @ weights, forecast)


def test_ridge_projection_matches_direct_fit_on_grid():
    times = np.array([-4, -1, 0])
    scores = np.array([.1, .8, .5])
    design = np.column_stack((np.ones(len(times)), times))
    weights = .9 ** (-times)
    coeff = np.linalg.solve(design.T @ (weights[:, None] * design) + np.diag([0, 4.]),
                            design.T @ (weights * scores))
    projection = extfut.forecast_weights("ridge", times, 4, OPTIONS["ridge"])
    np.testing.assert_allclose(scores @ projection, coeff[0] + coeff[1] * np.arange(1, 5))


def test_trajectory_budget_counts_zero_rows_but_does_not_fit_them():
    ids = np.array([(0, 64 * i) for i in range(12)] + [(1, 0), (2, 0)])
    directions = np.zeros((14, 2), dtype=np.float32)
    directions[[0, 11, 12]] = [[1, 0], [0, 1], [0, 1]]
    valid = np.any(directions != 0, axis=1)
    details = [dict(item_id=str(i), channel=0, safe_end=np.int64(safe_end),
                    test_start=np.int64(safe_end + 128), test_end=np.int64(safe_end + 384))
               for i, safe_end in enumerate((768, 64, 64))]
    experts, records = extfut.build_experts("ridge", ids, directions, valid, details, 64, 64, 64, OPTIONS)
    json.dumps(records)
    assert [(r["history_windows"], r["valid_windows"], r["expert_count"]) for r in records] == [
        (12, 2, 2), (1, 1, 1), (1, 0, 0)]
    np.testing.assert_array_equal(experts.directions[-1], [0, 1])
    recency, _ = extfut.build_experts("recency", ids, directions, valid, details, 64, 64, 64, OPTIONS)
    np.testing.assert_allclose(recency.weights[:2].sum(), 2)
    np.testing.assert_allclose(recency.weights[0] / recency.weights[1], 2 ** (-11 / 8))


@pytest.mark.parametrize("clip", (False, True))
@pytest.mark.parametrize("selector", ("linear", "rr"))
def test_selection_matches_full_reference(monkeypatch, clip, selector):
    monkeypatch.setattr(extfut, "EXPERT_BLOCK", 5)
    monkeypatch.setattr(extfut, "SOURCE_BLOCK", 13)
    rng = np.random.default_rng(23)
    source = torch.from_numpy(rng.normal(size=(180, 2)).astype(np.float32))
    source[-15:] = source[0]  # Force stable ties in the candidate pool.
    eligible = np.ones(len(source), dtype=bool)
    eligible[:5] = False
    directions = np.tile(np.array([[1., .5]], dtype=np.float32), (35, 1))
    experts = extfut.Experts(directions, np.resize([.5, 1., 2.], len(directions)), clip)
    budget = 90
    scores = extfut.score_rows(torch.from_numpy(directions), source, clip).numpy()
    scores[:, ~eligible] = -np.inf
    if selector == "linear":
        combined = np.full(len(source), -np.inf)
        combined[eligible] = experts.weights @ scores[:, eligible] / experts.weights.sum()
        chosen = np.argsort(-combined, kind="stable")[:budget]
    else:
        def picks():
            served = np.zeros(len(directions))
            available = eligible.copy()
            for _ in range(budget):
                expert = np.argmin((served + 1) / experts.weights)
                served[expert] += 1
                row = int(np.argmax(np.where(available, scores[expert], -np.inf)))
                available[row] = False
                yield row
        chosen = list(picks())
    np.testing.assert_array_equal(extfut.select(source, eligible, experts, budget, selector, LOGGER), chosen)


def test_history_only_does_not_screen_test_labels():
    values = np.arange(48, dtype=np.float32)
    kwargs = dict(validation=8, test=8, context=8, horizon=4, stride=4)
    expected, _, boundary = time_windows(values, **kwargs)
    values[boundary:] = np.nan
    history, test, safe_end = time_windows(values, **kwargs, history_only=True)
    np.testing.assert_array_equal(history, expected)
    assert safe_end == boundary
    assert test is None


def test_paired_reporting():
    assert compare(.75, 1.) == (-25., "win")
    assert compare(2., 2.) == (0., "tie")
    assert compare(2., 1.) == (100., "loss")
    assert compare(1., 0.) == (None, "loss")
    assert compare(None, 1.) == (None, None)



def test_workers_claim_each_cell_once():
    jobs = list(range(48))
    cursor = mp.get_context("spawn").Value("i", 0)
    with ThreadPoolExecutor(max_workers=6) as workers:
        calls = [workers.submit(list, pending_jobs(jobs, cursor)) for _ in range(6)]
        claimed = [job for call in calls for job in call.result()]
    assert sorted(claimed) == jobs
