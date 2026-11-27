import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from compact_forest._forest import _greedy_select_candidates


def select(predictions, *args, **kwargs):
    return _greedy_select_candidates(len(predictions), predictions.__getitem__, *args, **kwargs)


class SelectionTests(unittest.TestCase):
    def test_classification_prioritizes_auc_then_mse_then_candidate_order(self):
        y = np.array([0., 0., 1., 1.])
        predictions = np.array([
            [.1, .6, .4, .9],  # Lower MSE than candidate 1, but lower AUC.
            [.6, .7, .8, .9],
            [.2, .3, .6, .7],  # Same AUC as candidate 1, with lower MSE.
            [.2, .3, .6, .7],  # Exact tie with candidate 2.
        ])
        self.assertEqual(select(predictions[:2], y, count=1, binary=True), [1])
        self.assertEqual(select(predictions, y, count=1, binary=True), [2])

    def test_classification_gives_half_credit_for_equal_scores(self):
        y = np.array([0., 1., 0., 1.])
        predictions = np.array([
            [.25, .25, .5, .75],  # AUC 0.625, including a cross-class tie.
            [.61, .62, .63, .64],  # AUC 0.75. The first row has lower MSE.
        ])
        self.assertEqual(select(predictions, y, count=1, binary=True), [1])

    def test_regression_scores_the_combined_forest(self):
        y = np.zeros(2)
        predictions = np.array([[.5, .5], [.6, .6], [-.8, -.8]])
        self.assertEqual(select(predictions, y, count=2, binary=False), [0, 2])

    def test_equal_scores_keep_candidate_order_across_blocks(self):
        y = np.zeros(125_001)
        predictions = np.broadcast_to(np.array([.5, .25, .25])[:, None], (3, len(y)))
        self.assertEqual(select(predictions, y, count=2, binary=False), [1, 2])
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(select(predictions, y, count=2, binary=False, executor=pool, workers=2), [1, 2])
            with patch("compact_forest._forest._WORKER_ARRAY_BYTES", 1), patch.object(pool, "map") as score_map:
                self.assertEqual(select(predictions, y, count=2, binary=False, executor=pool, workers=2), [1, 2])
            score_map.assert_not_called()
