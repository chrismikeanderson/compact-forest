import sqlite3
import unittest
from contextlib import closing

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeRegressor

from compact_forest import CompactForestClassifier, CompactForestRegressor, export_sql


def forest(trees, columns, n_features, classifier=False):
    model = CompactForestClassifier() if classifier else CompactForestRegressor()
    model.estimators_ = tuple(trees)
    model.estimators_features_ = tuple(np.array(c) for c in columns)
    model.n_features_in_ = n_features
    model.n_estimators_ = len(trees)
    if classifier:
        model.classes_ = np.array(["no", "yes"])
    return model


def tree(x, y):
    return DecisionTreeRegressor(random_state=4).fit(np.asarray(x, dtype=np.float32), y)


def score(sql, names, rows):
    identifiers = [f'"{name.replace(chr(34), chr(34) * 2)}"' for name in names]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE data (" + ", ".join(n + " REAL" for n in identifiers) + ")")
        db.executemany("INSERT INTO data VALUES (" + ",".join("?" for _ in names) + ")", rows)
        return [r[0] for r in db.execute("SELECT " + sql + " FROM data")]


class TestSQL(unittest.TestCase):
    def test_custom_search_pools_sqlite_parity_with_missing_values(self):
        rng = np.random.default_rng(921)
        x = rng.normal(size=(240, 4))
        x[rng.random(x.shape) < .15] = np.nan
        y = np.nan_to_num(x[:, 0], nan=0.) - np.nan_to_num(x[:, 2], nan=0.)
        model = CompactForestRegressor(
            n_candidates=16, n_estimators=4, max_samples=.8, random_state=21,
            depths=(3, 7), min_samples_leaf=(1, 4),
            max_leaf_nodes=(None, 16), feature_fractions=(.5, 1.),
        ).fit(x[:180], y[:180], selection_set=(x[180:], y[180:]))
        names = [f"f{i}" for i in range(x.shape[1])]
        rows = [[None if np.isnan(value) else value for value in row] for row in x[180:].tolist()]
        actual = score(export_sql(model, feature_names=names), names, rows)
        np.testing.assert_allclose(actual, model.predict(x[180:]), rtol=1e-12, atol=1e-12)

    def test_seeded_models(self):
        rng = np.random.default_rng(713)
        x = rng.normal(size=(350, 7))
        targets = [(CompactForestRegressor, x[:, 3] * 2 - x[:, 5]),
                   (CompactForestClassifier, np.where(x[:, 2] + x[:, 5] > 0, "z", "a"))]
        x[rng.random(x.shape) < .2] = np.nan
        x[0, :] = np.nan
        x[1:3, 3] = [-np.inf, np.inf]
        rows = [[None if np.isnan(value) else value for value in row] for row in x.tolist()]
        for cls, y in targets:
            model = cls(n_candidates=24, n_estimators=4, random_state=7).fit(x, y)
            names = [f"f{i}" for i in range(x.shape[1])]
            sql = export_sql(model, feature_names=names)
            actual = score(sql, names, rows)
            expected = model.predict_proba(x)[:, 1] if cls is CompactForestClassifier else model.predict(x)
            # Allow binary64 arithmetic roundoff. The single-tree tests below
            # verify routing exactly, including where averaging could mask it.
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_mapping_null_and_numbers(self):
        t = tree([[0, 0], [0, 2], [2, 0], [2, 2]], [-2.5, -2.5, 1.5, 3.5])
        model = forest([t], [[2, 1]], 4)
        names = ["unused", "branch", "root", "extra"]
        rows = [(None, None, 0, None), (None, 2, 2, None), (None, None, 2, None), (None, 0, None, None)]
        expected = [-2.5, 3.5, 3.5, 1.5]
        used = model.used_feature_indices_
        np.testing.assert_array_equal(used, [1, 2])
        self.assertEqual(score(export_sql(model, feature_names=names),
                               [names[i] for i in used], [tuple(row[i] for i in used) for row in rows]), expected)
        np.testing.assert_array_equal(model.predict(rows), expected)
        constants = forest([tree([[0], [1]], [-2, -2]), tree([[0], [1]], [3, 3])], [[0], [0]], 1)
        self.assertEqual(constants.used_feature_indices_.size, 0)
        self.assertEqual(score(export_sql(constants, feature_names=["x"]), ["row_id"], [(1,), (2,)]), [.5, .5])

        second = tree([[0, 1], [2, 1]], [0, 1])
        combined = forest([t, second, t], [[2, 1], [3, 0], [2, 1]], 4)
        np.testing.assert_array_equal(combined.used_feature_indices_, [1, 2, 3])

    def test_null_routing_matches_fitted_leaves(self):
        inputs = np.array([[0.], [2.], [np.nan]])
        limit = float(np.finfo(np.float32).max)
        extra = np.array([[-np.inf], [np.inf]])
        rows = [(0.,), (2.,), (None,), (-np.inf,), (np.inf,)]
        cases = (
            ("learned left", [0., 2., np.nan], [-3., 7., -3.], [-3., 7., -3.]),
            ("learned right", [0., 2., np.nan], [-3., 7., 7.], [-3., 7., 7.]),
            ("missingness only", [0., 0., np.nan], [-3., -3., 7.], [-3., -3., 7.]),
            ("fallback left", [0., 0., 2.], [-3., -3., 7.], [-3., 7., -3.]),
            ("fallback right", [0., 2., 2.], [-3., 7., 7.], [-3., 7., 7.]),
        )
        for kind, features, target, expected in cases:
            with self.subTest(kind=kind):
                fitted = tree(np.array(features).reshape(-1, 1), target)
                if kind == "missingness only":
                    self.assertEqual(fitted.tree_.threshold[0], np.inf)
                else:
                    self.assertTrue(np.isfinite(fitted.tree_.threshold[0]))
                leaves = fitted.apply(inputs)
                self.assertEqual(len(set(leaves)), 2)
                np.testing.assert_array_equal(fitted.tree_.value[leaves, 0, 0], expected)
                model = forest([fitted], [[0]], 1)
                expected = [*expected, *fitted.predict([[-limit], [limit]])]
                self.assertEqual(score(export_sql(model, feature_names=["x"]), ["x"], rows), expected)
                np.testing.assert_array_equal(model.predict(np.vstack((inputs, extra))), expected)

    def test_native_sql_nan_predicates(self):
        for dialect, missing in (("snowflake", "\"x\" IS NULL OR \"x\" = 'NaN'::FLOAT"),
                                 ("bigquery", "`x` IS NULL OR IS_NAN(`x`)")):
            for x, y, predicate in (
                ([[0], [2], [np.nan]], [0, 1, 0], f"WHEN {missing} OR "),
                ([[0], [0], [np.nan]], [0, 0, 1], f"WHEN NOT ({missing}) THEN "),
            ):
                with self.subTest(dialect=dialect, predicate=predicate):
                    model = forest([tree(x, y)], [[0]], 1)
                    self.assertIn(predicate, export_sql(model, feature_names=["x"], dialect=dialect))

    def test_boundaries_and_float32_rounding(self):
        t = tree([[0], [2]], [0, 1])
        model = forest([t], [[0]], 1)
        threshold = t.tree_.threshold[0]
        values = [float(np.nextafter(np.float32(threshold), np.float32(-np.inf))), threshold,
                  float(np.nextafter(np.float32(threshold), np.float32(np.inf)))]
        self.assertEqual(score(export_sql(model, feature_names=["x"]), ["x"], [(v,) for v in values]), [0, 0, 1])
        self.assertEqual(model.predict(np.array(values).reshape(-1, 1)).tolist(), [0, 0, 1])
        high_precision = 1 + 2**-25
        self.assertEqual(float(np.float32(high_precision)), 1.0)
        self.assertEqual(model.predict([[high_precision]])[0], 0)
        self.assertEqual(score(export_sql(model, feature_names=["x"]), ["x"], [(high_precision,)]), [0])

    def test_float32_midpoint_ties_and_sql_routing(self):
        # Adjacent float32 values have a float64 midpoint. Round-to-nearest,
        # ties-to-even sends the midpoint to whichever endpoint has an even
        # significand. Use both endpoint parities, and verify Python's route
        # independently through the fitted tree's apply() result.
        # At 2.0, adjacent float32 values are far enough apart for sklearn's
        # splitter to retain the boundary as a real split.
        one = np.float32(2.0)
        above_one = np.nextafter(one, np.float32(np.inf))
        above_above_one = np.nextafter(above_one, np.float32(np.inf))
        cases = [
            (one, above_one),                 # tie rounds down to even endpoint
            (above_one, above_above_one),     # tie rounds up to even endpoint
        ]
        cases += [(-upper, -lower) for lower, upper in cases]
        for lower, upper in cases:
            with self.subTest(lower=float(lower), upper=float(upper)):
                t = tree([[lower], [upper]], [10.0, 20.0])
                model = forest([t], [[0]], 1)
                threshold = float(t.tree_.threshold[0])
                midpoint = (float(lower) + float(upper)) / 2
                self.assertEqual(threshold, midpoint)
                values = [np.nextafter(midpoint, -np.inf), midpoint,
                          np.nextafter(midpoint, np.inf)]
                inputs = np.asarray(values).reshape(-1, 1)
                leaf_ids = t.apply(inputs)
                scores = [float(t.tree_.value[leaf, 0, 0]) for leaf in leaf_ids]
                even_lower = np.asarray(lower).view(np.uint32).item() % 2 == 0
                self.assertEqual(scores, [10.0, 10.0 if even_lower else 20.0, 20.0])
                self.assertEqual(model.predict(inputs).tolist(), scores)
                self.assertEqual(score(export_sql(model, feature_names=["x"]),
                                       ["x"], inputs.tolist()), scores)

    def test_float32_near_zero_sql_routing(self):
        t = tree([[-1e-4], [1e-4]], [-3.0, 7.0])
        model = forest([t], [[0]], 1)
        threshold = float(t.tree_.threshold[0])
        self.assertEqual(threshold, 0.0)
        # Half the smallest positive float32 subnormal ties with zero.
        half_subnormal = 2.0 ** -150
        inputs = np.array([-half_subnormal, 0.0, np.nextafter(half_subnormal, -np.inf),
                           half_subnormal, np.nextafter(half_subnormal, np.inf)]).reshape(-1, 1)
        scores = [float(t.tree_.value[leaf, 0, 0]) for leaf in t.apply(inputs)]
        self.assertEqual(scores, [-3.0, -3.0, -3.0, -3.0, 7.0])
        self.assertEqual(model.predict(inputs).tolist(), scores)
        self.assertEqual(score(export_sql(model, feature_names=["x"]),
                               ["x"], inputs.tolist()), scores)

    def test_classifier_tie(self):
        model = forest([tree([[0], [1]], [0, 0]), tree([[0], [1]], [1, 1])], [[0], [0]], 1, True)
        self.assertEqual(model.predict_proba([[0]])[0, 1], .5)
        self.assertEqual(model.predict([[0]])[0], "no")
        self.assertEqual(score(export_sql(model, feature_names=["x"]), ["x"], [(0,)]), [.5])

    def test_names_and_errors(self):
        model = forest([tree([[0, 0, 0, 0], [1, 1, 1, 1]], [0, 1])], [[0, 1, 2, 3]], 4)
        names = ['select', 'Mixed Case', 'a"b', 'tick`slash\\']
        model.feature_names_in_ = np.array(names)
        sql = export_sql(model)
        self.assertEqual(sql, export_sql(model, feature_names=iter(names)))
        self.assertEqual(score(sql, names, [(0, 0, 0, 0), (1, 1, 1, 1)]), [0, 1])
        self.assertEqual(sql, export_sql(model, dialect="snowflake"))
        self.assertIn('"a""b"', export_sql(forest([tree([[0], [1]], [0, 1])], [[0]], 1), feature_names=['a"b']))
        bq = export_sql(forest([tree([[0], [1]], [0, 1])], [[0]], 1), feature_names=['a`b\\c'], dialect="bigquery")
        self.assertIn('`a\\`b\\\\c`', bq)
        self.assertIn('"override"', export_sql(forest([tree([[0], [1]], [0, 1])], [[0]], 1), feature_names=['override']))
        del model.feature_names_in_
        for bad in [None, "str", [], ["x"] * 4, ["", "b", "c", "d"], ["a\0", "b", "c", "d"],
                    [1, "b", "c", "d"], set(names), dict.fromkeys(names)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                export_sql(model, feature_names=bad)
        for bad in ("mysql", None, np.array(["ansi"])):
            with self.subTest(dialect=bad), self.assertRaises(ValueError):
                export_sql(model, feature_names=names, dialect=bad)
        with self.assertRaises(TypeError):
            export_sql(object(), feature_names=names)
        with self.assertRaises(NotFittedError):
            export_sql(CompactForestRegressor(), feature_names=names)

    def test_single_feature_identifier_execution(self):
        # Exercise every emitted identifier with a tree that must split on it.
        names = ["select", "Mixed Case", "dotted.name", 'x" OR 1=1 --']
        t = tree([[0], [1]], [0, 1])
        model = forest([t], [[0]], 1)
        for name in names:
            with self.subTest(name=name):
                self.assertEqual(score(export_sql(model, feature_names=[name]),
                                       [name], [(0,), (1,)]), [0, 1])


if __name__ == "__main__":
    unittest.main()
