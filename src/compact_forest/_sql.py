"""Export fitted forests as SQL expressions."""

from collections.abc import Mapping, Set

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ._forest import CompactForestClassifier, CompactForestRegressor


def export_sql(estimator, *, feature_names=None, dialect="ansi"):
    """Return a SQL score expression for a fitted CompactForest.

    Classifiers return the probability for ``classes_[1]`` and regressors
    return the predicted value. Pass ``feature_names`` as an ordered iterable
    of unqualified column names in training order, or omit it to use fitted
    feature names. Mappings and sets raise ValueError.

    SQL NULL follows the fitted tree's missing-value direction. The Snowflake
    and BigQuery dialects also recognize floating-point NaN as missing.
    Dialect options are ``ansi`` (default), ``snowflake``, and ``bigquery``.
    See the model guide for float32 routing parity and verified engine coverage.
    """
    if not isinstance(estimator, (CompactForestClassifier, CompactForestRegressor)):
        raise TypeError("estimator must be a CompactForestClassifier or CompactForestRegressor.")
    check_is_fitted(estimator)
    if not isinstance(dialect, str) or dialect not in ("ansi", "snowflake", "bigquery"):
        raise ValueError("dialect must be 'ansi', 'snowflake', or 'bigquery'.")
    if feature_names is None:
        feature_names = getattr(estimator, "feature_names_in_", None)
    if feature_names is None or isinstance(feature_names, (str, bytes, Mapping, Set)):
        raise ValueError("feature_names must be a sequence of column names in input order.")
    try:
        names = list(feature_names)
    except TypeError as exc:
        raise ValueError("feature_names must be a sequence of column names in input order.") from exc
    if len(names) != estimator.n_features_in_:
        raise ValueError(f"feature_names must contain {estimator.n_features_in_} names.")
    if any(not isinstance(name, str) or not name or "\0" in name for name in names):
        raise ValueError("feature names must be nonempty strings without NUL characters.")
    if len(set(names)) != len(names):
        raise ValueError("feature names must be unique.")
    if dialect == "bigquery":
        escapes = {"\\": "\\\\", "`": "\\`", "\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f", "\v": "\\v", "\a": "\\a"}
        names = ["`" + "".join(escapes.get(c, c) for c in name) + "`" for name in names]
    else:
        names = ['"' + name.replace('"', '""') + '"' for name in names]

    def number(value):
        value = repr(float(value))
        return value if "e" in value else value + "e0"

    def sql_split(threshold):
        """Return SQL operator and boundary matching a float32 tree split."""
        threshold = float(threshold)
        rounded = np.float32(threshold)
        if float(rounded) > threshold:
            lower = np.nextafter(rounded, np.float32(-np.inf))
        else:
            lower = rounded
        upper = np.nextafter(lower, np.float32(np.inf))
        midpoint = (float(lower) + float(upper)) / 2.0
        # Float32 conversion uses round-to-nearest, ties-to-even, as the
        # estimator's input validation does. At an exact midpoint the side
        # selected depends on which adjacent float32 has an even significand.
        operator = "<=" if np.float32(midpoint) == lower else "<"
        return operator, number(midpoint)

    def missing_test(column):
        if dialect == "snowflake":
            return f"{column} IS NULL OR {column} = 'NaN'::FLOAT"
        if dialect == "bigquery":
            return f"{column} IS NULL OR IS_NAN({column})"
        return f"{column} IS NULL"

    def render(tree, columns, node):
        left, right = tree.children_left[node], tree.children_right[node]
        if left == right:
            return number(tree.value[node, 0, 0])
        column = names[columns[tree.feature[node]]]
        threshold = tree.threshold[node]
        if threshold == np.inf:
            # The missingness-only split stores observed values on the left.
            predicate = f"NOT ({missing_test(column)})"
        else:
            operator, boundary = sql_split(threshold)
            predicate = f"{column} {operator} {boundary}"
            if tree.missing_go_to_left[node]:
                predicate = f"{missing_test(column)} OR {predicate}"
        return (f"(CASE WHEN {predicate} THEN {render(tree, columns, left)} "
                f"ELSE {render(tree, columns, right)} END)")

    trees = [render(tree.tree_, columns, 0)
             for tree, columns in zip(estimator.estimators_, estimator.estimators_features_)]
    return "((" + " + ".join(trees) + f") / {number(estimator.n_estimators_)})"

