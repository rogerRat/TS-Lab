"""Unit tests for the RQ8 audit and RQ9 ranking contracts."""

import unittest

import numpy as np

from rq89_protocol import linear_reference, ranked_strata, warmup_audit


class ResearchProtocolTests(unittest.TestCase):
    def test_strata_exclude_invalid_and_order_ties_by_row(self):
        strata = ranked_strata([5.0, 5.0, np.nan, 1.0, 0.0, -1.0, -2.0, -2.0], 2)
        for name, expected in {"top": [0, 1], "mid": [3, 4], "bot": [6, 7]}.items():
            np.testing.assert_array_equal(strata[name], expected)

    def test_audit_ignores_first_transition_for_stopping(self):
        initial = np.eye(2)
        norms = np.array([2.0, 4.0])
        for step, stable in ((200, False), (400, True)):
            audit = warmup_audit(step, initial, norms * 2, initial, norms, initial, norms)
            self.assertEqual(audit["stable"], stable)
            self.assertEqual(audit["raw_norm"]["relative_initial"], 1.0)
        opposite = warmup_audit(400, -initial, norms, initial, norms, initial, norms)
        self.assertFalse(opposite["stable"])
        self.assertEqual(opposite["adjacent"]["below_zero"], 1.0)

    def test_linear_reference_reduces_pairwise_scores(self):
        references = np.array([[3., 4.], [0., 2.], [0., 0.]])
        candidates = np.array([[5., 12.], [1., 0.]])
        expected_dot = (candidates @ references[:2].T).mean(axis=1)
        expected_cos = ((candidates @ references[:2].T) / [[65., 26.], [5., 2.]]).mean(axis=1)
        np.testing.assert_allclose(candidates @ linear_reference(references, "dot"), expected_dot)
        np.testing.assert_allclose(candidates @ linear_reference(references, "cos") / [13., 1.], expected_cos)
