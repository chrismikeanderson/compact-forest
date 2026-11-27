import importlib.util
import io
import unittest
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from unittest.mock import patch

import numpy as np
import joblib
from scipy.sparse import csr_matrix
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted

from compact_forest import CompactForestClassifier, CompactForestRegressor
from compact_forest._forest import _predict_tree, _prediction_workers, _resolve_n_jobs


class CompactForestTests(unittest.TestCase):
    def test_direct_candidate_controls_override_only_the_supplied_pools(self):
        from sklearn.tree import DecisionTreeRegressor

        X = np.tile(np.arange(4, dtype=float), (80, 1)) + np.repeat(np.arange(80), 1)[:, None]
        y = np.tile([0., 1.], 40)
        seen = []
        original_fit = DecisionTreeRegressor.fit

        def record_fit(tree, features, target, *args, **kwargs):
            seen.append((tree.max_depth, tree.min_samples_leaf, tree.max_leaf_nodes, features.shape[1]))
            return original_fit(tree, features, target, *args, **kwargs)

        model = CompactForestRegressor(
            n_estimators=2, n_candidates=8, random_state=19,
            depths=(2, 5), min_samples_leaf=(2,), max_leaf_nodes=(None, 3),
            feature_fractions=(.5, 1.),
        )
        self.assertEqual(clone(model).get_params(), model.get_params())
        with patch.object(DecisionTreeRegressor, "fit", record_fit):
            model.fit(X[:60], y[:60], selection_set=(X[60:], y[60:]))
        self.assertEqual(len(seen), 8)
        self.assertTrue({item[0] for item in seen} <= {2, 5})
        self.assertTrue({item[1] for item in seen} <= {2})
        self.assertTrue({item[2] for item in seen} <= {None, 3})
        self.assertTrue({item[3] for item in seen} <= {2, 4})

    def test_explicit_depths_remove_implicit_leaf_caps_for_both_tasks(self):
        X = np.arange(240, dtype=float).reshape(-1, 1)
        for estimator, y in ((CompactForestClassifier, (X[:, 0] % 17 > 8).astype(int)),
                             (CompactForestRegressor, np.sin(X[:, 0]))):
            seen = []
            original_fit = DecisionTreeRegressor.fit

            def record_fit(tree, features, target, *args, **kwargs):
                seen.append((tree.max_depth, tree.max_leaf_nodes))
                return original_fit(tree, features, target, *args, **kwargs)

            model = estimator(n_estimators=1, n_candidates=1, random_state=31,
                              depths=[12], min_samples_leaf=[1], feature_fractions=[1.])
            with patch.object(DecisionTreeRegressor, "fit", record_fit):
                model.fit(X[:180], y[:180], selection_set=(X[180:], y[180:]))
            self.assertEqual(seen, [(12, None)])
            self.assertGreater(model.max_depth_, 10)

    def test_option_pool_validation_rejects_unordered_iterators_and_small_leaf_caps(self):
        X = np.arange(80, dtype=float).reshape(-1, 1)
        y = np.tile([0, 1], 40)
        invalid = (
            {2, 3},
            (value for value in [2, 3]),
        )
        for values in invalid:
            with self.subTest(values=type(values).__name__):
                with self.assertRaises(ValueError):
                    CompactForestClassifier(n_candidates=1, n_estimators=1, depths=values).fit(X, y)
        with self.assertRaisesRegex(ValueError, "at least 2"):
            CompactForestClassifier(n_candidates=1, n_estimators=1,
                                    max_leaf_nodes=[1]).fit(X, y)
        # A one-element explicit None pool is distinct from an omitted pool.
        model = CompactForestClassifier(n_candidates=1, n_estimators=1,
                                        max_leaf_nodes=[None], random_state=1).fit(X, y)
        self.assertEqual(model.n_estimators_, 1)

    def test_grid_profile_defaults_to_interaction_weighted_and_rejects_ignored_explicit_profile(self):
        X = np.arange(100, dtype=float).reshape(-1, 1)
        y = np.tile([0, 1], 50)
        implicit = CompactForestClassifier(n_candidates=8, n_estimators=2, random_state=23)
        explicit = clone(implicit).set_params(grid_profile="interaction_weighted")
        implicit.fit(X, y)
        explicit.fit(X, y)
        np.testing.assert_array_equal(implicit.predict_proba(X), explicit.predict_proba(X))
        with self.assertRaisesRegex(ValueError, "cannot be set"):
            CompactForestClassifier(n_candidates=1, n_estimators=1,
                                    grid_profile="baseline", depths=[2],
                                    min_samples_leaf=[1], max_leaf_nodes=[None],
                                    feature_fractions=[1.]).fit(X, y)
        with self.assertRaisesRegex(ValueError, "cannot be set"):
            CompactForestClassifier(n_candidates=1, n_estimators=1,
                                    grid_profile="baseline", depths=[2],
                                    min_samples_leaf=[1],
                                    feature_fractions=[1.]).fit(X, y)

    def test_custom_pools_clone_grid_search_pipeline_and_persist(self):
        X = np.arange(120, dtype=float).reshape(-1, 1)
        y = (X[:, 0] > 57).astype(int)
        model = CompactForestClassifier(n_candidates=2, n_estimators=1, random_state=8,
                                        depths=[2, 12], max_leaf_nodes=[None])
        original_depths = model.depths.copy()
        search = GridSearchCV(make_pipeline(StandardScaler(), model),
                              {"compactforestclassifier__depths": [[2], [12]]}, cv=2)
        search.fit(X, y)
        self.assertEqual(model.depths, original_depths)
        buffer = io.BytesIO()
        joblib.dump(search.best_estimator_, buffer)
        buffer.seek(0)
        restored = joblib.load(buffer)
        np.testing.assert_array_equal(restored.predict(X), search.best_estimator_.predict(X))

    def test_candidates_learn_missing_branch(self):
        X = np.tile([[0.], [2.], [np.nan]], (40, 1))
        for estimator, targets in ((CompactForestClassifier, [0, 1, 0]),
                                   (CompactForestRegressor, [-2., 4., -2.])):
            y = np.tile(targets, 40)
            for explicit in (False, True):
                with self.subTest(estimator=estimator.__name__, explicit=explicit):
                    model = estimator(n_candidates=8, n_estimators=3, random_state=42)
                    if explicit:
                        model.fit(X[:90], y[:90], selection_set=(X[90:], y[90:]))
                    else:
                        model.fit(X, y)
                    self.assertTrue(get_tags(model).input_tags.allow_nan)
                    np.testing.assert_array_equal(model.predict([[0.], [2.], [None]]), targets)
                    if is_classifier(model):
                        np.testing.assert_array_equal(model.predict_proba(X[:3])[:, 1], targets)
                    for fitted_tree in model.estimators_:
                        low, high, missing = fitted_tree.apply(X[:3])
                        self.assertEqual(missing, low)
                        self.assertNotEqual(missing, high)

    def test_missing_targets_out_of_range_features_and_sparse_inputs_are_rejected(self):
        X = np.arange(60, dtype=float).reshape(-1, 1)
        bad_X = X.copy()
        bad_X[0, 0] = 1e100
        y = np.tile([0., 1.], 30)
        bad_y = y.copy()
        bad_y[0] = np.nan
        for estimator in (CompactForestClassifier, CompactForestRegressor):
            with self.subTest(estimator=estimator.__name__):
                model = estimator(n_candidates=2, n_estimators=1, random_state=4)
                for features, target, message in ((bad_X, y, "too large"), (X, bad_y, "NaN|labels absent")):
                    with self.assertRaisesRegex(ValueError, message):
                        model.fit(features, target)
                    with self.assertRaisesRegex(ValueError, message):
                        model.fit(X, y, selection_set=(features, target))
                model.fit(X, y)
                with self.assertRaisesRegex(ValueError, "too large"):
                    model.predict(bad_X)
                with self.assertRaisesRegex(TypeError, "[Ss]parse"):
                    model.predict(csr_matrix(X))

    def test_signed_infinities_match_float32_extrema(self):
        X = np.tile([[-np.inf], [0.], [np.inf], [np.nan]], (40, 1))
        clipped = np.nan_to_num(X.astype(np.float32), nan=np.nan)
        for estimator in (CompactForestClassifier, CompactForestRegressor):
            with self.subTest(estimator=estimator.__name__):
                y = np.tile([0, 0, 1, 0], 40)
                model = estimator(n_candidates=6, n_estimators=2, random_state=17)
                reference = clone(model).fit(clipped[:120], y[:120], selection_set=(clipped[120:], y[120:]))
                model.fit(X[:120], y[:120], selection_set=(X[120:], y[120:]))
                np.testing.assert_array_equal(model.predict(X[:4].tolist()), reference.predict(clipped[:4]))
                np.testing.assert_array_equal(X[:4, 0], [-np.inf, 0., np.inf, np.nan])
                for bad in (1e100, Decimal("1e1000")):
                    with self.assertRaisesRegex(ValueError, "too large"):
                        model.predict([[np.inf], [bad]])

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "pandas is optional")
    def test_database_style_numeric_frames_match_float_input(self):
        import pandas as pd

        frame = pd.DataFrame({
            "quantity": pd.array([2, None, 7, 3] * 30, dtype="Int64"),
            "active": pd.array([True, pd.NA, False, True] * 30, dtype="boolean"),
            "rate": pd.array([np.nan, 2.5, 4., 1.] * 30, dtype="Float64"),
            "amount": [Decimal("1.25"), None, Decimal("Infinity"), pd.NA] * 30,
        })
        numeric = np.tile([[2, 1, np.nan, 1.25], [np.nan, np.nan, 2.5, np.nan],
                           [7, 0, 4, np.finfo(np.float32).max], [3, 1, 1, np.nan]], (30, 1))
        for features, expected_X in ((frame, numeric), (frame[["amount"]], numeric[:, -1:])):
            for estimator, targets in ((CompactForestClassifier, [0, 1, 1, 0]),
                                       (CompactForestRegressor, [-1., 2., 4., 6.])):
                with self.subTest(estimator=estimator.__name__, columns=list(features.columns)):
                    y = np.tile(targets, 30)
                    base = estimator(n_candidates=8, n_estimators=3, random_state=42)
                    reference = clone(base).fit(expected_X[:80], y[:80], selection_set=(expected_X[80:], y[80:]))
                    base.fit(features[:80], y[:80], selection_set=(features[80:], y[80:]))
                    np.testing.assert_array_equal(base.feature_names_in_, features.columns)
                    self.assertEqual(base.selected_candidates_, reference.selected_candidates_)
                    np.testing.assert_array_equal(base.predict(features[80:]), reference.predict(expected_X[80:]))
                    if is_classifier(base):
                        np.testing.assert_array_equal(base.predict_proba(features[80:]),
                                                      reference.predict_proba(expected_X[80:]))

    def test_probability_construction_at_boundaries(self):
        model = CompactForestClassifier()
        positive = np.array([0., np.nextafter(.5, 0), .5, np.nextafter(.5, 1), 1.])
        with patch.object(model, "_average", return_value=positive):
            actual = model.predict_proba(None)
        np.testing.assert_array_equal(actual[:, 1], positive)
        np.testing.assert_array_equal(actual[:, 0], 1 - positive)
        self.assertEqual(actual.dtype, positive.dtype)

    def test_chunked_prediction_matches_serial_and_concurrent_calls(self):
        for estimator, loader in ((CompactForestClassifier, load_breast_cancer),
                                  (CompactForestRegressor, load_diabetes)):
            X, y = loader(return_X_y=True)
            model = estimator(n_candidates=12, n_estimators=4, random_state=42).fit(X, y)
            X = np.tile(X, (3, 1))
            expected = model.predict(X)
            probabilities = model.predict_proba(X) if estimator is CompactForestClassifier else None
            with patch("compact_forest._forest._PREDICT_SLICE_BYTES", 100 * X.shape[1] * 4), patch(
                "compact_forest._forest._predict_tree", wraps=_predict_tree,
            ) as predict_tree:
                np.testing.assert_array_equal(model.predict(X), expected)
                self.assertEqual(max(len(call.args[2]) for call in predict_tree.call_args_list), 100)
                self.assertEqual(sum(len(call.args[2]) for call in predict_tree.call_args_list), len(X) * model.n_estimators_)
            model.set_params(n_jobs=4)
            with patch("compact_forest._forest._PREDICT_MIN_ROWS_PER_WORKER", 100):
                np.testing.assert_array_equal(model.predict(X), expected)
                if probabilities is not None:
                    np.testing.assert_array_equal(model.predict_proba(X), probabilities)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for actual in pool.map(model.predict, (X, X)):
                        np.testing.assert_array_equal(actual, expected)

            model.set_params(n_jobs=20)
            with patch("compact_forest._forest._PREDICT_MIN_ROWS_PER_WORKER", 1):
                np.testing.assert_array_equal(model.predict(X), expected)
                if probabilities is not None:
                    np.testing.assert_array_equal(model.predict_proba(X), probabilities)

            with patch("compact_forest._forest.ThreadPoolExecutor") as pool:
                model.predict(X[:1])
                pool.assert_not_called()
            for invalid in (0, True, 1.5):
                model.set_params(n_jobs=invalid)
                with self.assertRaisesRegex(ValueError, "n_jobs"):
                    model.predict(X[:1])

    def test_saved_model_uses_n_jobs_for_prediction(self):
        X, y = load_diabetes(return_X_y=True)
        model = CompactForestRegressor(n_candidates=8, random_state=42).fit(X, y)
        expected = model.predict(X)
        model.set_params(n_jobs=2)
        model.prediction_n_jobs = 1  # Simulate the former independent setting.
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        buffer.seek(0)
        restored = joblib.load(buffer)
        self.assertEqual(restored.n_jobs, 2)
        self.assertNotIn("prediction_n_jobs", restored.get_params())
        np.testing.assert_array_equal(restored.predict(X), expected)

    def test_n_jobs_uses_joblib_conventions(self):
        self.assertEqual(_resolve_n_jobs(None), 1)
        with joblib.parallel_config(n_jobs=2):
            self.assertEqual(_resolve_n_jobs(None), 2)
        self.assertEqual(_resolve_n_jobs(-2), joblib.effective_n_jobs(-2))
        self.assertEqual(_prediction_workers(8, 99_999), 1)
        self.assertEqual(_prediction_workers(8, 100_000), 2)
        self.assertEqual(_prediction_workers(8, 150_000), 3)
        self.assertEqual(_prediction_workers(8, 200_000), 4)
        self.assertEqual(_prediction_workers(20, 1_000_000), 20)
        self.assertEqual(_prediction_workers(32, 2_000_000), 20)

    def test_prediction_splits_at_100000_rows(self):
        X, y = load_diabetes(return_X_y=True)
        model = CompactForestRegressor(n_estimators=2, n_candidates=4, random_state=42).fit(X, y)
        X = np.tile(X.astype(np.float32), (227, 1))[:100_000]
        model.set_params(n_jobs=1)
        expected = model.predict(X)
        model.set_params(n_jobs=8)
        with patch("compact_forest._forest.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as executor:
            np.testing.assert_array_equal(model.predict(X), expected)
        executor.assert_called_once_with(max_workers=2)

    def test_threaded_classification_threshold(self):
        X = np.arange(6, dtype=np.float32).reshape(-1, 1)
        model = CompactForestClassifier(n_candidates=2, n_estimators=2, random_state=3).fit(
            X, [0, 0, 0, 1, 1, 1], selection_set=(X, [0, 0, 0, 1, 1, 1]),
        )
        tree = DecisionTreeRegressor().fit(X, [0, 0, .5, .5, 1, 1])
        leaves = tree.apply(X)
        tree.tree_.value[leaves[0], 0, 0] = .5 - 1e-12
        tree.tree_.value[leaves[2], 0, 0] = .5
        tree.tree_.value[leaves[4], 0, 0] = .5 + 1e-12
        model.estimators_ = (tree, tree)
        model.estimators_features_ = (np.array([0]), np.array([0]))
        model.set_params(n_jobs=2)
        with patch("compact_forest._forest._PREDICT_MIN_ROWS_PER_WORKER", 1):
            np.testing.assert_array_equal(model.predict(X), [0, 0, 0, 0, 1, 1])
            probabilities = model.predict_proba(X)
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(((0 <= probabilities) & (probabilities <= 1)).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)

    def test_selected_tree_feature_mapping_reconstructs_predictions(self):
        for estimator, loader in ((CompactForestClassifier, load_breast_cancer),
                                  (CompactForestRegressor, load_diabetes)):
            X, y = loader(return_X_y=True)
            model = estimator(n_candidates=16, n_estimators=3, random_state=42).fit(X, y)
            tree_predictions = [tree.predict(X[:, columns]) for tree, columns in
                                zip(model.estimators_, model.estimators_features_)]
            expected = np.mean(tree_predictions, axis=0)
            actual = model.predict_proba(X)[:, 1] if is_classifier(model) else model.predict(X)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)

    def test_used_feature_indices_follow_splits_and_refits(self):
        signal = np.tile([0., 2., np.nan], 40)
        target = np.tile([0, 1, 0], 40)
        X = np.zeros((len(target), 5))
        X[:, 3] = signal
        for estimator in (CompactForestClassifier, CompactForestRegressor):
            with self.subTest(estimator=estimator.__name__):
                model = estimator(n_candidates=16, n_estimators=3, random_state=42)
                with self.assertRaises(NotFittedError):
                    _ = model.used_feature_indices_
                model.fit(X, target)
                self.assertTrue(any(len(columns) > 1 for columns in model.estimators_features_))
                np.testing.assert_array_equal(model.used_feature_indices_, [3])
                model.used_feature_indices_[:] = 0
                np.testing.assert_array_equal(model.used_feature_indices_, [3])
                np.testing.assert_array_equal(model.predict(X), target)
                model.fit(X[:, ::-1], target)
                np.testing.assert_array_equal(model.used_feature_indices_, [1])
                model.fit(np.zeros_like(X), target)
                self.assertEqual(model.used_feature_indices_.size, 0)
                self.assertTrue(np.issubdtype(model.used_feature_indices_.dtype, np.integer))

    def test_default_candidate_grid_has_expected_depth_and_caps(self):
        from compact_forest._forest import _GRID
        self.assertEqual({setting[1] for setting in _GRID}, set(range(3, 11)))
        self.assertEqual(len(_GRID), 32)
        for _, depth, _, max_leaves in _GRID:
            self.assertEqual(max_leaves, {9: 384, 10: 768}.get(depth))

    def test_regenerating_large_prediction_blocks_preserves_fit(self):
        for estimator, loader in ((CompactForestClassifier, load_breast_cancer),
                                  (CompactForestRegressor, load_diabetes)):
            X, y = loader(return_X_y=True)
            train, selection, y_train, y_selection = train_test_split(X, y, random_state=7)
            indices = np.arange(12_000) % len(selection)
            selection_set = (selection[indices], y_selection[indices])
            base = estimator(n_candidates=24, n_estimators=4, n_jobs=2, random_state=31)
            expected = clone(base).fit(train, y_train, selection_set=selection_set)
            # Force regeneration with a small fixture and more than one scoring block.
            with patch("compact_forest._forest._PREDICTION_CACHE_BYTES", 0), patch(
                "compact_forest._forest._predict_tree", wraps=_predict_tree,
            ) as predict_tree:
                actual = clone(base).fit(train, y_train, selection_set=selection_set)
            self.assertGreater(predict_tree.call_count, base.n_candidates)
            self.assertEqual(actual.selected_candidates_, expected.selected_candidates_)
            np.testing.assert_array_equal(actual.predict(X), expected.predict(X))
            if estimator is CompactForestClassifier:
                np.testing.assert_array_equal(actual.predict_proba(X), expected.predict_proba(X))

    def test_worker_budget_reduces_parallelism(self):
        X, y = load_diabetes(return_X_y=True)
        base = CompactForestRegressor(n_candidates=12, n_estimators=4, random_state=21)
        expected = clone(base).fit(X, y)
        with patch("compact_forest._forest._WORKER_ARRAY_BYTES", 1), patch(
            "compact_forest._forest.ThreadPoolExecutor",
        ) as executor:
            actual = clone(base).set_params(n_jobs=4).fit(X, y)
        executor.assert_not_called()
        self.assertEqual(actual.selected_candidates_, expected.selected_candidates_)
        np.testing.assert_array_equal(actual.predict(X), expected.predict(X))

    def test_parallel_fit_matches_serial_and_validates_jobs(self):
        for estimator, loader in ((CompactForestClassifier, load_breast_cancer),
                                  (CompactForestRegressor, load_diabetes)):
            X, y = loader(return_X_y=True)
            base = estimator(n_estimators=4, n_candidates=25, random_state=31)
            expected = clone(base).fit(X, y)
            for jobs in (None, 2, 4, -1, -2):
                actual = clone(base).set_params(n_jobs=jobs).fit(X, y)
                self.assertEqual(actual.selected_candidates_, expected.selected_candidates_)
                np.testing.assert_array_equal(actual.predict(X), expected.predict(X))
                if estimator is CompactForestClassifier:
                    np.testing.assert_array_equal(actual.predict_proba(X), expected.predict_proba(X))
                for a, b in zip(actual.estimators_features_, expected.estimators_features_):
                    np.testing.assert_array_equal(a, b)
            for jobs in (0, True, 1.5):
                with self.assertRaisesRegex(ValueError, "n_jobs"):
                    clone(base).set_params(n_jobs=jobs).fit(X, y)

    def test_classifier_cross_validation_and_labels(self):
        X, y = load_breast_cancer(return_X_y=True)
        labels = np.where(y == 1, "low risk", "high risk")
        model = CompactForestClassifier(n_estimators=3, n_candidates=16, random_state=42)
        self.assertTrue(is_classifier(model))
        self.assertEqual(model.get_params(), clone(model).get_params())
        pipeline = make_pipeline(StandardScaler(), model)
        scores = cross_val_score(pipeline, X, labels, cv=3, scoring="roc_auc", error_score="raise")
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(np.isfinite(scores).all())
        pipeline.fit(X, labels)
        probabilities = pipeline.predict_proba(X)
        np.testing.assert_array_equal(model.classes_, ["high risk", "low risk"])
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
        np.testing.assert_array_equal(pipeline.predict(X), model.classes_[probabilities.argmax(axis=1)])
        self.assertEqual(model.n_features_in_, X.shape[1])
        self.assertEqual(model.n_estimators_, 3)
        self.assertLessEqual(model.max_depth_, 10)
        self.assertEqual(model.n_internal_nodes_, sum(t.get_n_leaves() - 1 for t in model.estimators_))

    def test_regressor_pipeline_cross_validation(self):
        X, y = load_diabetes(return_X_y=True)
        model = CompactForestRegressor(n_estimators=3, n_candidates=12, random_state=42)
        pipeline = make_pipeline(StandardScaler(), model)
        scores = cross_val_score(pipeline, X, y, cv=3, scoring="neg_mean_squared_error",
                                 error_score="raise")
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(np.isfinite(scores).all())
        pipeline.fit(X, y)
        self.assertEqual(model.n_features_in_, X.shape[1])
        self.assertEqual(model.predict(X).shape, y.shape)

    def test_each_candidate_draws_with_replacement_from_training_only(self):
        X = np.arange(160, dtype=np.float32).reshape(-1, 1)
        y = np.sin(X[:, 0])
        train, selection, y_train, y_selection = train_test_split(X, y, test_size=.25, random_state=21)
        original_fit = DecisionTreeRegressor.fit

        def record_draw(estimator, X_boot, y_boot, **kwargs):
            draws.append(X_boot[:, 0].copy())
            return original_fit(estimator, X_boot, y_boot, **kwargs)

        for budget, expected in ((50, 50), (200, 120), (.24, 29), (1.0, 120)):
            for explicit in (False, True):
                with self.subTest(budget=budget, explicit=explicit):
                    draws = []
                    model = CompactForestRegressor(n_estimators=2, n_candidates=8, max_samples=budget,
                                                   selection_size=.25, random_state=21)
                    self.assertTrue(is_regressor(model))
                    with patch.object(DecisionTreeRegressor, "fit", record_draw):
                        if explicit:
                            model.fit(train, y_train, selection_set=(selection, y_selection))
                        else:
                            model.fit(X, y)
                    self.assertEqual(len(draws), 8)
                    self.assertEqual(model.bootstrap_draws_, expected)
                    for draw in draws:
                        self.assertEqual(len(draw), expected)
                        self.assertTrue(np.isin(draw, train).all())
                    self.assertTrue(any(len(np.unique(draw)) < expected for draw in draws))

    def test_selection_size_matches_seeded_stratified_split(self):
        X = np.arange(160).reshape(-1, 1)
        y = X[:, 0] >= 100
        train, selection, y_train, y_selection = train_test_split(X, y, test_size=40,
                                                                 stratify=y, random_state=21)
        model = CompactForestClassifier(n_estimators=2, n_candidates=8, max_samples=.25, random_state=21)
        expected = clone(model).set_params(selection_size=160).fit(
            train, y_train, selection_set=(selection, y_selection),
        )
        for size in (np.int64(40), .25, np.float16(.25)):
            with self.subTest(selection_size=size):
                model.set_params(selection_size=size)
                actual = clone(model).fit(X, y)
                self.assertEqual(actual.bootstrap_draws_, 30)
                self.assertEqual(actual.selected_candidates_, expected.selected_candidates_)
                np.testing.assert_array_equal(actual.predict_proba(X), expected.predict_proba(X))

    def test_invalid_split_and_sample_sizes(self):
        X = np.arange(40).reshape(-1, 1)
        y = X[:, 0]
        model = CompactForestRegressor(n_estimators=1, n_candidates=2, random_state=21)
        for param, values in (("selection_size", (0, 1, 1.0, 2.0, 40, True, np.nan)),
                              ("max_samples", (0, 0.0, 1.01, 2.0, True, np.inf))):
            for value in values:
                with self.subTest(param=param, value=value):
                    with self.assertRaisesRegex(ValueError, param):
                        clone(model).set_params(**{param: value}).fit(X, y)

    def test_fixed_seed_reproduces_forest(self):
        X, y = load_diabetes(return_X_y=True)
        model = CompactForestRegressor(n_candidates=16, random_state=17, grid_profile="baseline")
        first, second = clone(model).fit(X, y), model.fit(X, y)
        self.assertEqual(first.selected_candidates_, second.selected_candidates_)
        np.testing.assert_array_equal(first.predict(X), second.predict(X))
        with self.assertRaises(ValueError):
            model.predict(X[:, :-1])

    def test_selection_labels_are_matched_without_rounding(self):
        X_train = np.arange(0, 80, 2).reshape(-1, 1)
        X_selection = np.arange(1, 80, 4).reshape(-1, 1)
        train_labels = np.repeat([2**53 + 1, 2**53 + 6], 20)
        model = CompactForestClassifier(n_estimators=2, n_candidates=8, random_state=17)

        for dtype in (np.float64, np.longdouble, object):
            with self.subTest(dtype=dtype):
                labels = np.array([np.float64(2**53), np.float64(2**53 + 6)], dtype=dtype)
                with self.assertRaisesRegex(ValueError, "labels absent from the training set"):
                    model.fit(X_train, train_labels, selection_set=(X_selection, labels.repeat(10)))

        selection_labels = np.repeat([2**53 + 1, 2**53 + 6], 10)
        expected = clone(model).fit(X_train, train_labels, selection_set=(X_selection, selection_labels))
        model.fit(X_train, train_labels, selection_set=(X_selection, selection_labels.astype(np.uint64)))
        self.assertEqual(model.selected_candidates_, expected.selected_candidates_)
        np.testing.assert_array_equal(model.predict_proba(X_selection), expected.predict_proba(X_selection))

    def test_explicit_selection_must_match_training_schema_and_labels(self):
        X = np.arange(80).reshape(-1, 2)
        y = np.tile([0, 1], 20)
        model = CompactForestClassifier(n_estimators=1, n_candidates=2, random_state=17)
        for X_selection, y_selection, message in (
            (X[30:, :1], y[30:], "features"),
            (X[30:], y[31:], "inconsistent numbers of samples"),
            (X[30:], y[30:] + 1, "labels absent"),
            (X[30:], np.ones(10), "selection rows must contain both classes"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    model.fit(X[:30], y[:30], selection_set=(X_selection, y_selection))

    def test_failed_fit_with_input_metadata_is_not_fitted(self):
        X = np.arange(120).reshape(-1, 1)
        y = X[:, 0]
        model = CompactForestRegressor(n_estimators=2, n_candidates=8, random_state=17)
        for previously_fitted in (False, True):
            with self.subTest(previously_fitted=previously_fitted):
                if previously_fitted:
                    model.fit(X, y)
                    check_is_fitted(model)
                with self.assertRaises(ValueError):
                    model.fit(X[:100], y[:100], selection_set=(X[100:], y[100:] * 1e154))
                with self.assertRaises(NotFittedError):
                    check_is_fitted(model)
                with self.assertRaises(NotFittedError):
                    model.predict(X)

    def test_regression_targets_that_can_overflow_are_rejected(self):
        X = np.arange(120, dtype=np.float32).reshape(-1, 1)
        y = np.where(X[:, 0] < 60, 1., -1.)
        model = CompactForestRegressor(n_estimators=2, n_candidates=8, random_state=1)

        with self.assertRaisesRegex(ValueError, "Rescale y and selection targets"):
            model.fit(X, y * 1e308)

        with self.assertRaisesRegex(ValueError, "Rescale y and selection targets"):
            model.fit(X[:90], y[:90], selection_set=(X[90:], y[90:] * 1e154))

        model.fit(X, y * 1e100)
        self.assertTrue(np.isfinite(model.predict(X)).all())

    def test_large_bootstrap_budgets(self):
        X = np.arange(240_000, dtype=np.float32).reshape(-1, 1)
        y = np.sin(X[:, 0])
        selection = (X[-32:], y[-32:])
        for eligible, cap, expected in ((80_000, 200_000, 80_000),
                                         (80_000, np.float16(.5), 40_000),
                                         (200_001, 200_000, 200_000),
                                         (200_001, 100_000, 100_000),
                                         (200_001, 50_000, 50_000)):
            with self.subTest(eligible=eligible, cap=cap):
                model = CompactForestRegressor(n_estimators=1, n_candidates=2,
                                               max_samples=cap, random_state=21)
                model.fit(X[:eligible], y[:eligible], selection_set=selection)
                self.assertEqual(model.bootstrap_draws_, expected)
                self.assertEqual(model.estimators_[0].tree_.n_node_samples[0], expected)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "pandas is optional")
    def test_dataframe_feature_names(self):
        import pandas as pd

        X, y = load_diabetes(return_X_y=True)
        frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
        model = CompactForestRegressor(n_candidates=8, random_state=17).fit(frame, y)
        np.testing.assert_array_equal(model.feature_names_in_, frame.columns)
        self.assertEqual(model.predict(frame).shape, y.shape)
        with self.assertRaises(ValueError):
            model.predict(frame[frame.columns[::-1]])


if __name__ == "__main__":
    unittest.main()
