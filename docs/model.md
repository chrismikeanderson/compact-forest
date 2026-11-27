# Model guide

CompactForest provides scikit-learn estimators for binary classification and single-target regression. Both support cloning, pipelines, and cross-validation. Pass dense numeric or boolean features. Missing feature values are supported during training, selection, and prediction. Targets must be present, and regression targets must fit the squared-error range. Sparse matrices require conversion upstream.

## Numeric data from SQL

Select feature columns in training order and pass the target separately. Dense arrays and pandas DataFrames can contain `None` or `numpy.nan`. DataFrames can also contain `pandas.NA` in nullable numeric, nullable boolean, and numeric object columns. Boolean values convert to 0 or 1. Numeric object columns, including mixed numbers and `Decimal` values, go through floating-point conversion and can lose precision. Pass `numpy.nan` in place of `pandas.NA` in standalone arrays or row lists. Signed feature infinities are clipped to the corresponding finite float32 extrema during fit, selection, and prediction; finite values that overflow float32 raise an error. Handle categorical features and semi-structured data upstream.

The Snowflake connector can return pandas batches with NaNs or Decimal objects. Snowpark's `to_pandas_batches()` materializes selected features as pandas DataFrames. SQL Server drivers can return `None`, booleans, and Decimal objects in row results. For large results, score batches using the same ordered feature projection for every batch. [Snowflake connector](https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-pandas) · [Snowpark batches](https://docs.snowflake.com/en/developer-guide/snowpark/reference/python/latest/snowpark/api/snowflake.snowpark.DataFrame.to_pandas_batches) · [SQL Server Python types](https://learn.microsoft.com/en-us/sql/connect/python/mssql-python/data-type-mappings)

For a Snowflake vectorized Python UDF, use a supported Python runtime with the exact package versions used to fit the model. Pass the feature arguments in training order. Snowflake supplies positional DataFrame columns, so explicitly assign the training names if the model was fitted with named columns. Score each supplied batch in one call and return one score per row in input order. A scalar UDF must be called on NULL input if it is to pass `None` through to the model. Check runtime package availability before deployment. [Vectorized Python UDFs](https://docs.snowflake.com/en/developer-guide/udf/python/udf-python-batch) · [Python UDF NULL handling](https://docs.snowflake.com/en/developer-guide/udf/python/udf-python-designing)

The supported import path is `from compact_forest import CompactForestClassifier, CompactForestRegressor`. The `_forest` module is an implementation detail.

## How fitting works

`fit(X, y)` first reserves selection rows, then generates a pool of candidate trees from the remaining candidate-training rows. Each candidate is a `DecisionTreeRegressor` fit to a bootstrap sample (rows drawn with replacement) and a random subset of columns. Candidate shapes vary in feature fraction, depth, minimum leaf size, and maximum leaf count. Maximum depth ranges from 3 through 10; depth-9 candidates are capped at 384 leaves and depth-10 candidates at 768 leaves. Shallower shapes have no separate leaf cap. The selected forest is built greedily: at each step it adds the candidate that gives the best score to the ensemble already selected. Every retained tree has equal weight.

Each tree learns how to route missing values from its own bootstrap sample. At a split without missing training values, scikit-learn sends a missing input to the child with more training rows, going right for equal counts.

The internal split is stratified for classification. You can supply a separate selection set with `fit(X_train, y_train, selection_set=(X_selection, y_selection))`; those rows are never used to fit candidate trees. Keep final evaluation data separate from both sets because selection influences the fitted model.

For classification, each tree predicts a fraction for the higher sorted class, and selection maximizes ROC AUC of the averaged prediction. Mean squared error against 0/1 labels breaks AUC ties. `predict_proba` returns columns in `classes_` order, and `predict` chooses the higher class only when its probability is greater than 0.5. Regression selection minimizes the averaged predictions' mean squared error. Exact objective ties go to the earlier candidate in the generated pool.

Probabilities are not guaranteed to be calibrated. If decisions depend on their magnitude, assess calibration and, if needed, calibrate using separate data. SQL export returns the original model score, without any separately fitted calibration.

## Parameters and tradeoffs

All parameters below are keyword-only. `n_estimators` and `n_candidates` must be positive integers, and `n_estimators` cannot exceed `n_candidates`.

| Parameter | Default | Behavior and tradeoff |
| --- | --- | --- |
| `n_estimators` | `6` | Number of selected trees and the main serving-complexity control. More trees can improve fit but increase prediction work and model size. |
| `n_candidates` | `1536` | Number of candidate trees searched during fitting. More candidates give the selection procedure a larger pool but increase fitting time and memory. Must be at least `n_estimators`. |
| `max_samples` | `200_000` | Per-candidate bootstrap draw budget, capped at the number of candidate-training rows. A positive integer is a draw count; a fraction in `(0, 1]` is multiplied by training rows and rounded with Python's `round`, with a minimum of one. Sampling is with replacement, so some rows may appear multiple times and others not at all. `1.0` means one draw per training row on average, not a unique-row sample. |
| `grid_profile` | `None` | Candidate-shape weighting; `None` uses the historical `"interaction_weighted"` profile. Choose `"baseline"` for the baseline mix or `"interaction_weighted"` to sample more heavily from the two shape bands intended to explore interactions. The profile changes candidate frequencies; it does not add interaction terms or guarantee interaction discovery. When `depths`, `min_samples_leaf`, and `feature_fractions` are supplied, the profile has no effect: depth also removes implicit leaf caps unless `max_leaf_nodes` is supplied. An explicit profile in this case is rejected. |
| `selection_size` | `0.2` | Size of the internal selection split: a fraction in `(0, 1)` or an integer row count from 2 through `n_rows - 1`. Fractional sizes are rounded up. Ignored when `selection_set` is provided. |
| `random_state` | `None` | Seed or NumPy random-state input. An integer makes the split and candidate generation reproducible for the same data, settings, software, and environment. `None` uses a generated seed; the chosen seed is not exposed as an estimator attribute. |
| `depths` | `None` | Ordered, nonempty sequence of positive integer depth limits sampled for candidates. Omitted means use the built-in depth mix. Supplying depths without `max_leaf_nodes` removes all built-in leaf caps, including caps otherwise attached to deep built-in shapes. |
| `min_samples_leaf` | `None` | Ordered, nonempty sequence of positive integer minimum leaf sizes sampled for candidates. Omitted means use the built-in mix. |
| `max_leaf_nodes` | `None` | Ordered, nonempty sequence of leaf caps (integers of at least 2) or `None` for no cap. Omitted means use the built-in depth-specific caps unless `depths` is supplied; use `[None]` to explicitly request uncapped trees while retaining the built-in depth mix. |
| `feature_fractions` | `None` | Ordered, nonempty sequence of fractions in `(0, 1]` sampled for candidates. Omitted means use the built-in mix. |
| `n_jobs` | `None` | Maximum workers for fitting, selection, and prediction. `None` normally means one, or uses a surrounding joblib parallel configuration; `-1` requests all CPUs, and other negative values follow joblib conventions. Fit memory limits may reduce concurrency. Prediction stays sequential below 100,000 rows and uses at most one worker per 50,000 rows, capped at 20. Concurrent requests can oversubscribe CPUs and increase memory use. |

Each supplied control pool is sampled independently and uniformly with replacement, once per candidate. Repeated pool entries therefore increase their probability. The candidate count is independent of the number of possible combinations: it can be smaller (some combinations may never occur) or larger (combinations can repeat). A supplied pool replaces only that control; omitted controls continue to come from the built-in weighted grid. `feature_fractions` chooses a column subset once for each candidate tree, unlike scikit-learn's `DecisionTreeRegressor(max_features=...)`, which considers a feature subset anew at each split. The other settings also apply once to each candidate tree. In scikit-learn's `DecisionTreeRegressor`, parameters such as `max_depth` constrain one tree globally; this package does not expose per-split parameters such as `min_impurity_decrease` or cost-complexity pruning alpha.

A fixed selection set is useful for grouped or time-ordered data where a random internal split would leak across groups or break chronology. Ensure the candidate-training and selection partitions match in feature count and, for classification, that selection rows contain both training classes and no other labels.

## Memory and runtime

Fit time and memory can be substantial even when the retained forest is small. Prediction uses float32 inputs and float64 accumulation. See [advanced model behavior](advanced.md#memory-and-runtime) for caching, concurrency, and chunking details.

## Inspect and use fitted models

After fitting, inspect `n_estimators_`, `n_internal_nodes_`, `max_depth_`, `bootstrap_draws_`, `estimators_`, `estimators_features_`, and `selected_candidates_`. `n_internal_nodes_` is the total number of internal decision nodes across selected trees. `estimators_features_[i]` maps the columns supplied when fitting the corresponding tree, including any it never split on. Pass `X[:, model.estimators_features_[i]]` when calling an individual tree on a NumPy array. For a DataFrame with string column names, `feature_names_in_` records the training columns. The following assumes a fitted `model` and a `feature_names` list in the original input order.

```python
from sklearn.tree import export_text

columns = model.estimators_features_[0]
names = [feature_names[i] for i in columns]
print(export_text(model.estimators_[0], feature_names=names))
```

Run the complete executable example from the project root with `python examples/usage.py`. It fits both estimators, shows a smaller search configuration, and verifies prediction parity after joblib save/load.

`used_feature_indices_` gives the sorted input positions referenced by splits across the selected forest. It is empty for a forest with no splits. For a model fitted on a DataFrame with string column names, `model.feature_names_in_[model.used_feature_indices_]` gives the corresponding names. Use these names to select the columns needed by the exported score expression. Pass the full training schema to Python prediction and when supplying names to `export_sql`. For a constant SQL score, keep the source rows in the query even though the expression references no feature columns.

## Save and score in a fresh environment

Joblib persistence records Python objects and is appropriate only for files from trusted sources. Record the environment and retain the wheel used to train the model:

```python
import joblib

joblib.dump(model, "compact_forest.joblib")
```

```console
python -VV > python-version.txt
python -m pip freeze > requirements.txt
```

Create a scoring environment with the recorded Python version and install the recorded packages, using the saved wheel if needed:

```console
python -m pip install --find-links /path/to/wheel-directory -r requirements.txt
```

Then load the model and call `predict_proba(X_new)` for a classifier or `predict(X_new)` for a regressor. CompactForest prediction uses the base dependencies; benchmark extras are not required. Check prediction parity in the target environment before replacing a serving model.

## Relationship to other methods

Like a [random forest](https://doi.org/10.1023/A:1010933404324), CompactForest averages randomized trees, but it selects a small subset on separate data. Unlike gradient boosting, its candidates are trained independently. Its greedy [ensemble selection](https://doi.org/10.1145/1015330.1015432) does not guarantee a globally optimal subset. Fewer trees do not guarantee simple rules or fast inference: tree size, implementation, batch size, and hardware also matter.

## Export a SQL score

`export_sql` takes a fitted model and returns one numeric expression for a
`SELECT`. It produces the regression prediction or the probability for
`classes_[1]` from `predict_proba(X)[:, 1]`. By default it uses fitted feature
names when available, such as string column names from a DataFrame. Pass
`feature_names` to override them positionally or when the model has no fitted
feature names.

```python
from compact_forest import export_sql

expression = export_sql(model, feature_names=["AGE", "TOTAL_SPEND"], dialect="snowflake")
query = f"SELECT {expression} AS score FROM customer_features"
```

Supply one unqualified column name per training feature, in training order. Use `ansi` (the default), `snowflake`, or `bigquery` as the dialect. SQL NULL follows the fitted missing-value branch. Validate feature mapping, numeric conversions, and representative boundary cases in the target engine; see [advanced SQL scoring](advanced.md#sql-scoring-details) for identifier and parity requirements.

Tests execute ANSI expressions in SQLite. Snowflake and BigQuery SQL generation is tested, but live execution on those engines, SQL Server, and Snowpark or UDF deployment have not been verified.
