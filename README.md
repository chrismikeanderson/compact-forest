# CompactForest

CompactForest allows for fast classification and regression either through an SKL interface or via SQL code generation.
This allows for more models at a lower cost or with lower latency.
On many datasets it's on par with LGBM and XGBoost with default hyperparameters and tuning and feature engineering unlocks parity with SOTA models  on the majority of use cases.

CompactForest is a scikit-learn-compatible ensemble designed for fast CPU batch scoring and low dependency and maintenance overhead. Try it when a model scores large batches repeatedly such as for scoring an entire customer base, or when SQL scoring allows for a simplified pipeline or enables a failover for a more complex production model. 

CompactForest supports both classification and single-target regression.

At fit time, CompactForest trains SKL based CART trees and from them iteratively builds a small forest by adding in the next tree which best improves ensemble performance based on a separately held out dataset. 

By default it searches 1,536 candidates, with up to 200,000 bootstrap draws per candidate tree, and retains six trees for scoring.
Fit time is reasonable, usually ranging from seconds to around 2 minutes for many datasets.

`export_sql` generates a score expression for database scoring without a separate Python inference service. ANSI SQL has been executed in SQLite; Snowflake and BigQuery SQL generation is tested, but live execution is not. Validate score parity and execution in the target engine; see the [SQL guide](docs/model.md#export-a-sql-score).
For the use case of "have a fallback for 100 different models" this can be particularly useful as it allows a single SQL script of DBT job to handle billions of inferences in a reasonably quick time span without the need to manage ML environments, manage packages, support data ingress / egress across environments or settings, etc. 


CompactForest accepts dense numeric or boolean features, including missing values. It does not support multiclass classification, native categorical or sparse inputs, GPU prediction, or sample weights.

## Install and try

From a downloaded or cloned source directory containing `pyproject.toml`, use Python 3.11 or later. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
```

Run the following with that environment's Python (on macOS or Linux, use `.venv/bin/python`).

```python
from compact_forest import CompactForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42,
)
model = CompactForestClassifier(n_candidates=64, random_state=42).fit(X_train, y_train)
print(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
```

The example uses 64 candidates for a quick fit; the default search uses 1,536. By default `fit` reserves 20% of its input to select trees, so keep a separate test set. For grouped or time-ordered data, provide an appropriate `selection_set`. For regression use `CompactForestRegressor` and `predict`. The complete [usage example](examples/usage.py) covers both estimators and persistence; the [SQL example](docs/model.md#export-a-sql-score) shows score export.

To restrict candidate tree shapes directly, pass ordered pools. Each supplied pool is sampled uniformly and independently with replacement for every candidate; omitted controls retain the built-in weighted mix. For example:

```python
model = CompactForestClassifier(
    n_estimators=4,
    n_candidates=64,
    depths=(4, 8),
    min_samples_leaf=(2, 8),
    max_leaf_nodes=(None, 128),
    feature_fractions=(0.5, 1.0),
    random_state=42,
).fit(X_train, y_train)
```

`depths` without `max_leaf_nodes` removes the built-in leaf caps. Use `max_leaf_nodes=(None,)` to request uncapped trees while retaining the default depth mix. When `depths`, `min_samples_leaf`, and `feature_fractions` are all supplied, `grid_profile` no longer affects candidate shapes and an explicit profile is rejected. See the [model guide](docs/model.md#parameters-and-tradeoffs) for how the pools interact with `grid_profile` and `n_candidates`.

## Evidence and trade-offs

The [public benchmarks](docs/public-benchmarks.md) report held-out quality, fit cost, and CPU batch throughput across nine sample workloads. The November 26 current-source run measures each model and prediction budget in a fresh process; the prior November 25 report is retained as historical evidence. The run uses two-million-row batches sampled with replacement from held-out data and matched requested prediction thread budgets. CompactForest uses part of the development pool to select trees; the boosted baselines fit on the full pool. Fit requested all available workers with an eight-worker environment limit; prediction used the requested 8, 12, or 20 workers. The candidate grid was chosen after inspecting results on these datasets, making the comparison exploratory. Results are not production latency estimates or evidence of general superiority. The report documents fit protocols, hardware, seeds, baseline settings, and reproduction steps; the [inference investigation](docs/inference-investigation.md) covers synthetic scaling and memory observations.

Evaluate quality, fit time, batch throughput, and deployment behavior against your current model on your own data. A longer fit may matter little when a model scores many batches between retraining runs, but frequent retraining or a material quality loss can outweigh a throughput gain. The [benchmark overview](docs/public-benchmarks.md#interpreting-the-results) includes a simple way to assess this trade-off.

## More information

- [Model guide](docs/model.md): inputs, parameters, selection, persistence, and SQL export.
- [Advanced model behavior](docs/advanced.md): memory, prediction, and SQL score parity.
- [Contributing](CONTRIBUTING.md): development setup, verification, and packaging.

## License

[MIT License](LICENSE). Copyright (c) 2026 Christopher Anderson.
