"""Scikit-learn estimators for validation-selected forests."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import islice, product
from numbers import Integral, Real
from joblib import effective_n_jobs
import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, is_classifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import assert_all_finite, check_is_fitted, validate_data

# Each band pairs column fractions with (depth, min leaf rows, max leaves) shapes.
_BANDS = (
    ((1 / 3, .5), ((3, 4, None), (4, 4, None), (6, 8, None), (8, 8, None))),
    ((.5, .75), ((3, 8, None), (5, 12, None), (7, 12, None), (9, 16, 384))),
    ((.25, 2 / 3), ((4, 4, None), (6, 4, None), (8, 8, None), (10, 12, 768))),
    ((.9, 1.), ((4, 8, None), (6, 8, None), (8, 8, None), (10, 12, 768))),
)
_GRID = tuple((fraction, *shape) for fractions, shapes in _BANDS
              for fraction, shape in product(fractions, shapes))
_BAND_SIZES = tuple(len(fractions) * len(shapes) for fractions, shapes in _BANDS)
_WEIGHTS = {"baseline": (20, 45, 20, 15), "interaction_weighted": (15, 35, 35, 15)}
_PREDICTION_CACHE_BYTES = 256 * 2**20
_WORKER_ARRAY_BYTES = 512 * 2**20
_PREDICT_MIN_ROWS_PER_WORKER = 50_000
_PREDICT_CHUNK_ROWS = 100_000
_PREDICT_SLICE_BYTES = 4 * 2**20


def _resolve_n_jobs(n_jobs):
    if n_jobs is not None and (not isinstance(n_jobs, Integral) or isinstance(n_jobs, bool) or n_jobs == 0):
        raise ValueError("n_jobs must be None or a nonzero integer.")
    return effective_n_jobs(None if n_jobs is None else int(n_jobs))


def _prediction_workers(n_jobs, n_rows):
    requested = _resolve_n_jobs(n_jobs)
    return max(1, min(requested, 20, n_rows // _PREDICT_MIN_ROWS_PER_WORKER))


def _ordered_map(executor, function, items, workers):
    """Map in order while limiting outstanding inputs and results."""
    if executor is None or workers == 1:
        yield from map(function, items)
        return
    items = iter(items)
    while batch := list(islice(items, workers)):
        yield from executor.map(function, batch)


def _greedy_select_candidates(n_candidates, prediction_rows, y, count, binary, executor=None, workers=1):
    """Greedily add the best candidate, breaking score ties by candidate order."""
    remaining = np.arange(n_candidates)
    total = np.zeros(len(y))
    chosen = []
    positive = y == 1
    # Bound the temporary matrices used for scores, sorting, and ranks.
    block_size = max(1, 250_000 // len(y))
    score_bytes = min(block_size, n_candidates) * len(y) * 64  # Estimate float and index buffers.
    workers = min(workers, max(1, _WORKER_ARRAY_BYTES // score_bytes))
    for size in range(1, count + 1):
        def score_block(start):
            indices = remaining[start:start + block_size]
            combined = total + prediction_rows(indices)
            combined /= size
            mse = np.square(combined - y).mean(axis=1)
            if binary:
                # Positive rank sum orders ROC-AUC with average ranks for ties.
                auc_order = rankdata(combined, axis=1, method="average")[:, positive].sum(axis=1)
                position = np.lexsort((mse, -auc_order))[0]
                return (-auc_order[position], mse[position], start + position)
            position = np.argmin(mse)
            return (mse[position], start + position)

        best = min(_ordered_map(executor, score_block,
                                range(0, len(remaining), block_size), workers))
        winner_position = best[-1]
        winner = remaining[winner_position]
        chosen.append(int(winner))
        if size < count:
            total += prediction_rows(remaining[winner_position:winner_position + 1])[0]
        remaining = np.delete(remaining, winner_position)
    return chosen


def _predict_tree(tree, columns, X):
    # The public estimator validates and converts the full batch once.
    return tree.predict(X if len(columns) == X.shape[1] else X[:, columns], check_input=False)


def _label_values(labels):
    """Use Python scalars for exact comparisons between label dtypes."""
    values = labels.astype(object)
    if labels.dtype == object or labels.dtype == np.longdouble:
        for i, value in enumerate(values):
            if isinstance(value, np.floating) and np.isfinite(value) and value == np.trunc(value):
                values[i] = int(value)
            elif isinstance(value, np.generic):
                values[i] = value.item()
    return values


def _validate_max_samples(value):
    if isinstance(value, Integral):
        valid = not isinstance(value, bool) and value >= 1
    else:
        valid = isinstance(value, Real) and 0 < value <= 1
    if not valid:
        raise ValueError("max_samples must be a positive integer or a fraction in (0, 1].")


def _option_pool(value, name, *, allow_none=False, fraction=False):
    """Validate a nonempty sequence of candidate values for one tree control."""
    if value is None:
        return None
    if isinstance(value, (str, bytes, set, frozenset, dict)):
        raise ValueError(f"{name} must be an ordered, nonempty sequence of valid values.")
    try:
        if iter(value) is value:
            raise ValueError(f"{name} must be a reusable sequence, not an iterator.")
        values = tuple(value)
    except TypeError:
        raise ValueError(f"{name} must be a nonempty sequence of valid values.") from None
    if not values:
        raise ValueError(f"{name} must be a nonempty sequence of valid values.")
    for item in values:
        if allow_none and item is None:
            continue
        if fraction:
            valid = isinstance(item, Real) and not isinstance(item, bool) and 0 < item <= 1
        else:
            minimum = 2 if name == "max_leaf_nodes" else 1
            valid = isinstance(item, Integral) and not isinstance(item, bool) and item >= minimum
        if not valid:
            expected = "a fraction in (0, 1]" if fraction else (
                "an integer of at least 2" if name == "max_leaf_nodes" else "a positive integer"
            )
            if allow_none:
                expected += " or None"
            raise ValueError(f"Every value in {name} must be {expected}.")
    return values


class _CompactForest(BaseEstimator):
    def __init__(self, *, n_estimators=6, n_candidates=1536, max_samples=200_000,
                 grid_profile=None, selection_size=0.2,
                 random_state=None, n_jobs=None, depths=None, min_samples_leaf=None,
                 max_leaf_nodes=None, feature_fractions=None):
        self.n_estimators = n_estimators
        self.n_candidates = n_candidates
        self.max_samples = max_samples
        self.grid_profile = grid_profile
        self.selection_size = selection_size
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.depths = depths
        self.min_samples_leaf = min_samples_leaf
        self.max_leaf_nodes = max_leaf_nodes
        self.feature_fractions = feature_fractions

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _validate_features(self, X, *y, **kwargs):
        # pandas object columns can contain pd.NA, which cannot cast to float.
        if hasattr(X, "select_dtypes") and object in X.dtypes.values:
            X = X.where(X.notna(), np.nan)
        with np.errstate(over="ignore", invalid="ignore"):
            try:
                return validate_data(self, X, *y, dtype=np.float32, ensure_all_finite="allow-nan", **kwargs)
            except ValueError:
                data = validate_data(self, X, *y, dtype=np.float32, ensure_all_finite=False, **kwargs)
                features = data[0] if y else data
                infinite = np.isinf(features)
                if not infinite.any():
                    raise
                # Check the original values so finite overflow is still rejected.
                original = X if isinstance(X, np.ndarray) else np.asarray(X, dtype=object)
                if not np.all(original[infinite] == features[infinite]):
                    raise
                features = np.nan_to_num(features, nan=np.nan)
                return (features, data[1]) if y else features

    def fit(self, X, y, *, selection_set=None):
        """Fit candidate trees on X and y and choose a forest on held-out rows.

        If provided, selection_set is a separate (X_selection, y_selection) pair.
        Its rows are excluded from candidate training. Otherwise, selection_size
        controls the internal split. Keep final test rows separate.
        """
        for name in ("n_estimators", "n_candidates"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        workers = _resolve_n_jobs(self.n_jobs)
        workers = min(workers, self.n_candidates)
        _validate_max_samples(self.max_samples)
        if self.n_estimators > self.n_candidates:
            raise ValueError("n_estimators must be at most n_candidates.")
        depth_pool = _option_pool(self.depths, "depths")
        leaf_pool = _option_pool(self.min_samples_leaf, "min_samples_leaf")
        max_leaf_pool = _option_pool(self.max_leaf_nodes, "max_leaf_nodes", allow_none=True)
        fraction_pool = _option_pool(self.feature_fractions, "feature_fractions", fraction=True)
        controls = (depth_pool, leaf_pool, max_leaf_pool, fraction_pool)
        profile_independent_controls = all(
            pool is not None for pool in (depth_pool, leaf_pool, fraction_pool)
        ) and (max_leaf_pool is not None or depth_pool is not None)
        if profile_independent_controls and self.grid_profile is not None:
            raise ValueError("grid_profile cannot be set when all four tree control pools are supplied.")
        if self.grid_profile is not None and self.grid_profile not in _WEIGHTS:
            raise ValueError(f"grid_profile must be None or one of {tuple(_WEIGHTS)}.")
        effective_profile = self.grid_profile or "interaction_weighted"
        # An explicit depth pool controls depth directly; unless the caller
        # also supplies leaf caps, do not retain hidden depth-specific caps.
        clear_leaf_caps = depth_pool is not None and max_leaf_pool is None
        random = check_random_state(self.random_state)
        seed = int(self.random_state) if isinstance(self.random_state, Integral) else int(random.randint(2**31))

        # A failed refit must not expose old trees with new input metadata.
        self.__dict__.pop("estimators_", None)
        binary = is_classifier(self)
        X, y = self._validate_features(X, y, y_numeric=not binary)
        if binary:
            target_type = type_of_target(y, input_name="y", raise_unknown=True)
            if target_type != "binary":
                raise ValueError(f"Only binary classification is supported. The target type is {target_type}.")
            classes = np.unique(y)
            if len(classes) != 2:
                raise ValueError("Found one class. CompactForestClassifier requires two classes.")
            labels = y
            y = (y == classes[1]).astype(np.float64)
        else:
            y = y.astype(np.float64)
            assert_all_finite(y, input_name="y")
            labels = None

        if selection_set is None:
            size = self.selection_size
            if isinstance(size, Integral) and not isinstance(size, bool) and 2 <= size < len(X):
                size = int(size)
            elif isinstance(size, Real) and not isinstance(size, bool) and 0 < size < 1:
                size = float(size)
            else:
                raise ValueError("selection_size must be a fraction in (0, 1) or an integer from 2 to n_rows - 1.")
            X, X_selection, y, y_selection = train_test_split(
                X, y, test_size=size, random_state=seed, stratify=labels,
            )
            if binary and (not np.any(y == 0) or not np.any(y == 1)):
                raise ValueError("The candidate training rows must contain both classes.")
        else:
            X_selection, y_selection = self._validate_features(
                *selection_set, reset=False, y_numeric=not binary,
            )
            if binary:
                selection_classes = classes
                if y_selection.dtype != classes.dtype:
                    y_selection, selection_classes = _label_values(y_selection), _label_values(classes)
                negative = y_selection == selection_classes[0]
                positive = y_selection == selection_classes[1]
                if not (negative | positive).all():
                    raise ValueError("selection_set contains labels absent from the training set.")
                y_selection = positive.astype(np.float64)
            else:
                y_selection = y_selection.astype(np.float64)
                assert_all_finite(y_selection, input_name="selection y")
        if binary and (not np.any(y_selection == 0) or not np.any(y_selection == 1)):
            raise ValueError("The selection rows must contain both classes.")

        if isinstance(self.max_samples, Integral):
            draw_count = min(int(self.max_samples), len(X))
        else:
            draw_count = max(1, round(float(self.max_samples) * len(X)))
        # Estimate the largest sampled feature slice plus row and target vectors.
        worker_bytes = max(draw_count, len(X_selection)) * (X.itemsize * X.shape[1] + 16)
        workers = min(workers, max(1, _WORKER_ARRAY_BYTES // worker_bytes))
        if not binary:
            # CART squares target sums, and selection sums squared residuals.
            max_rows = max(draw_count, len(y_selection))
            safe_target = np.sqrt(np.finfo(np.float64).max) / (2 * max_rows)
            if max(np.abs(y).max(), np.abs(y_selection).max()) > safe_target:
                raise ValueError("Regression targets exceed the squared-error range. Rescale y and selection targets.")

        rows_rng, cols_rng, grid_rng = [
            np.random.default_rng(np.random.SeedSequence([seed, stream])) for stream in range(3)
        ]
        weights = np.repeat(_WEIGHTS[effective_profile], _BAND_SIZES).astype(float)
        cumulative = np.cumsum(weights / weights.sum())
        cumulative[-1] = 1.0
        settings = np.searchsorted(cumulative, grid_rng.random(self.n_candidates), side="right")
        # Direct controls replace only the requested component of each sampled
        # legacy grid row. Omitted controls retain their weighted joint mix.
        # Separate streams preserve the historical default candidate sequence.
        candidate_controls = np.asarray([_GRID[index] for index in settings], dtype=object)
        for stream, pool, column in (
                (3, depth_pool, 1), (4, leaf_pool, 2),
                (5, max_leaf_pool, 3), (6, fraction_pool, 0)):
            if pool is not None:
                control_rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
                candidate_controls[:, column] = control_rng.choice(pool, size=self.n_candidates)
        if clear_leaf_caps:
            candidate_controls[:, 3] = None
        predictions = None
        if self.n_candidates <= _PREDICTION_CACHE_BYTES // (8 * len(X_selection)):
            predictions = np.empty((self.n_candidates, len(X_selection)), dtype=np.float64)

        def candidate_inputs():
            # Draw in candidate order on the calling thread for seeded parity.
            for fraction, depth, min_leaf, max_leaves in candidate_controls:
                rows = rows_rng.integers(len(X), size=draw_count)
                tree_seed = int(rows_rng.integers(2**31))
                width = max(1, round(X.shape[1] * fraction))
                columns = np.sort(cols_rng.permutation(X.shape[1])[:width])
                yield rows, columns, depth, min_leaf, max_leaves, tree_seed

        def fit_candidate(args):
            rows, columns, depth, min_leaf, max_leaves, tree_seed = args
            tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf,
                                         max_leaf_nodes=max_leaves, random_state=tree_seed)
            # Public fit initializes missing-value handling on this bootstrap slice.
            # sklearn's feature sum can overflow on valid saturated float32 values.
            with np.errstate(over="ignore", invalid="ignore"):
                tree.fit(X[np.ix_(rows, columns)], y[rows])
            prediction = _predict_tree(tree, columns, X_selection) if predictions is not None else None
            return tree, columns, prediction

        candidates = []

        def prediction_rows(indices):
            if predictions is not None:
                return predictions[indices]
            block = np.empty((len(indices), len(X_selection)), dtype=np.float64)
            for i, index in enumerate(indices):
                tree, columns = candidates[index]
                block[i] = _predict_tree(tree, columns, X_selection)
            return block

        pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
        with pool as executor:
            for i, (tree, columns, prediction) in enumerate(
                    _ordered_map(executor, fit_candidate, candidate_inputs(), workers)):
                if predictions is not None:
                    predictions[i] = prediction
                candidates.append((tree, columns))
            selected = _greedy_select_candidates(self.n_candidates, prediction_rows, y_selection, self.n_estimators,
                               binary, executor, workers)
        trees, columns = zip(*(candidates[i] for i in selected))
        self.estimators_features_ = columns
        self.selected_candidates_ = tuple(selected)
        self.bootstrap_draws_ = draw_count
        self.n_estimators_ = len(trees)
        self.n_internal_nodes_ = int(sum(tree.tree_.node_count - tree.tree_.n_leaves for tree in trees))
        self.max_depth_ = int(max(tree.get_depth() for tree in trees))
        if binary:
            self.classes_ = classes
        self.estimators_ = trees
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "estimators_")

    @property
    def used_feature_indices_(self):
        """Sorted input column indices referenced by splits in the fitted forest."""
        check_is_fitted(self)
        used = []
        for tree, columns in zip(self.estimators_, self.estimators_features_):
            features = tree.tree_.feature
            used.append(columns[features[features >= 0]])
        return np.unique(np.concatenate(used))

    def _average(self, X):
        check_is_fitted(self)
        X = self._validate_features(X, reset=False)
        workers = _prediction_workers(self.n_jobs, len(X))
        prediction = np.empty(len(X), dtype=np.float64)
        # Keep feature copies small even when scoring on one worker.
        chunk_size = max(1, min(_PREDICT_CHUNK_ROWS, (len(X) + workers - 1) // workers,
                                _PREDICT_SLICE_BYTES // (X.shape[1] * X.itemsize)))
        starts = range(0, len(X), chunk_size)

        def score(start):
            stop = min(start + chunk_size, len(X))
            batch = X[start:stop]
            result = prediction[start:stop]
            result.fill(0)
            for tree, columns in zip(self.estimators_, self.estimators_features_):
                result += _predict_tree(tree, columns, batch)
            result /= self.n_estimators_

        if workers == 1:
            for start in starts:
                score(start)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in _ordered_map(pool, score, starts, workers):
                    pass
        return prediction


class CompactForestClassifier(ClassifierMixin, _CompactForest):
    """Binary classifier that averages selected decision tree predictions.

    Parameters
    ----------
    n_estimators : int, default=6
        Number of trees retained for prediction.
    n_candidates : int, default=1536
        Number of candidate trees fitted before selection.
    max_samples : int or float, default=200000
        Bootstrap draws per candidate, as a count or fraction of training rows.
        Integer counts are capped at the number of training rows.
    grid_profile : {"baseline", "interaction_weighted"} or None, default=None
        Weighting of candidate tree shapes.
    depths : sequence of positive integers, default=None
        Optional per-candidate depth limits. Omitted values retain the built-in
        weighted grid distribution.
    min_samples_leaf : sequence of positive integers, default=None
        Optional per-candidate minimum leaf sizes.
    max_leaf_nodes : sequence of positive integers or None, default=None
        Optional per-candidate leaf caps; None means no cap.
    feature_fractions : sequence of floats in (0, 1], default=None
        Optional per-candidate fractions of columns to sample.
    selection_size : int or float, default=0.2
        Size of the internal selection split. Ignored when fit receives selection_set.
    random_state : int, RandomState instance or None, default=None
        Controls the split and candidate generation.
    n_jobs : int or None, default=None
        Maximum threads for fitting, selection, and prediction. None uses one
        unless a joblib parallel configuration sets a different value; -1 uses
        all available CPUs. Prediction uses at most twenty threads and batches
        below 100,000 rows are scored sequentially. Memory limits can reduce
        fitting concurrency.

    Attributes
    ----------
    estimators_ : tuple of DecisionTreeRegressor
        Selected trees, fitted to binary 0/1 targets.
    estimators_features_ : tuple of ndarray
        Input column indices corresponding to each selected tree.
    classes_ : ndarray
        Sorted class labels; predict_proba columns follow this order.
    """

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def predict(self, X):
        """Predict labels using a 0.5 probability threshold."""
        positive = self._average(X) > 0.5
        return self.classes_[positive.astype(np.intp)]

    def predict_proba(self, X):
        """Return probabilities in classes_ order."""
        positive = self._average(X)
        probabilities = np.empty((len(positive), 2), dtype=positive.dtype)
        np.subtract(1, positive, out=probabilities[:, 0])
        probabilities[:, 1] = positive
        return probabilities


class CompactForestRegressor(RegressorMixin, _CompactForest):
    """Regressor that averages selected decision tree predictions.

    Parameters
    ----------
    n_estimators : int, default=6
        Number of trees retained for prediction.
    n_candidates : int, default=1536
        Number of candidate trees fitted before selection.
    max_samples : int or float, default=200000
        Bootstrap draws per candidate, as a count or fraction of training rows.
        Integer counts are capped at the number of training rows.
    grid_profile : {"baseline", "interaction_weighted"} or None, default=None
        Weighting of candidate tree shapes.
    depths : sequence of positive integers, default=None
        Optional per-candidate depth limits. Omitted values retain the built-in
        weighted grid distribution.
    min_samples_leaf : sequence of positive integers, default=None
        Optional per-candidate minimum leaf sizes.
    max_leaf_nodes : sequence of positive integers or None, default=None
        Optional per-candidate leaf caps; None means no cap.
    feature_fractions : sequence of floats in (0, 1], default=None
        Optional per-candidate fractions of columns to sample.
    selection_size : int or float, default=0.2
        Size of the internal selection split. Ignored when fit receives selection_set.
    random_state : int, RandomState instance or None, default=None
        Controls the split and candidate generation.
    n_jobs : int or None, default=None
        Maximum threads for fitting, selection, and prediction. None uses one
        unless a joblib parallel configuration sets a different value; -1 uses
        all available CPUs. Prediction uses at most twenty threads and batches
        below 100,000 rows are scored sequentially. Memory limits can reduce
        fitting concurrency.

    Attributes
    ----------
    estimators_ : tuple of DecisionTreeRegressor
        Selected trees.
    estimators_features_ : tuple of ndarray
        Input column indices corresponding to each selected tree.
    """

    def predict(self, X):
        """Predict the mean of the selected tree predictions."""
        return self._average(X)
