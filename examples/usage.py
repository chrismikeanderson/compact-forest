"""Small end-to-end CompactForest examples: python examples/usage.py"""

from pathlib import Path
import tempfile

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split

from compact_forest import CompactForestClassifier, CompactForestRegressor


def main():
    # Keep test rows out of both candidate fitting and tree selection.
    X_cls, y_cls = load_breast_cancer(return_X_y=True)
    X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
        X_cls, y_cls, test_size=0.2, stratify=y_cls, random_state=42,
    )

    # Smaller settings make this example quick. These four ordered pools
    # control candidate tree shapes directly; each is sampled independently
    # with replacement. Raise n_candidates to spend more time searching.
    classifier = CompactForestClassifier(
        n_estimators=4,
        n_candidates=48,
        max_samples=0.5,
        depths=(4, 8),
        min_samples_leaf=(2, 8),
        max_leaf_nodes=(None, 128),
        feature_fractions=(0.5, 1.0),
        selection_size=0.2,
        random_state=42,
        n_jobs=2,
    ).fit(X_cls_train, y_cls_train)
    cls_probability = classifier.predict_proba(X_cls_test)[:, 1]
    print(f"classification ROC AUC: {roc_auc_score(y_cls_test, cls_probability):.3f}")
    print(f"classifier trees/internal nodes: {classifier.n_estimators_}/{classifier.n_internal_nodes_}")

    X_reg, y_reg = load_diabetes(return_X_y=True)
    X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42,
    )
    regressor = CompactForestRegressor(
        n_estimators=4,
        n_candidates=48,
        max_samples=0.5,
        random_state=42,
        n_jobs=2,
    ).fit(X_reg_train, y_reg_train)
    reg_prediction = regressor.predict(X_reg_test)
    print(f"regression RMSE: {mean_squared_error(y_reg_test, reg_prediction) ** 0.5:.2f}")
    print(f"regressor trees/internal nodes: {regressor.n_estimators_}/{regressor.n_internal_nodes_}")

    # Save and reload both estimators; exact parity is expected in this process.
    with tempfile.TemporaryDirectory() as directory:
        for name, model, X in (
            ("classifier", classifier, X_cls_test),
            ("regressor", regressor, X_reg_test),
        ):
            path = Path(directory) / f"{name}.joblib"
            before = model.predict_proba(X) if name == "classifier" else model.predict(X)
            joblib.dump(model, path)
            restored = joblib.load(path)
            after = restored.predict_proba(X) if name == "classifier" else restored.predict(X)
            np.testing.assert_array_equal(before, after)
            print(f"{name} save/load prediction parity: verified")


if __name__ == "__main__":
    main()
