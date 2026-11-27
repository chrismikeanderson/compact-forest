"""Run with the built wheel installed in a fresh environment with base dependencies."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sqlite3
from sklearn.datasets import load_breast_cancer, load_diabetes

from compact_forest import CompactForestClassifier, CompactForestRegressor, export_sql

SOURCE_DIR = Path(__file__).resolve().parents[1] / "src"


SCORE = """
from importlib.util import find_spec
from pathlib import Path
import sys

import joblib
import numpy as np
import compact_forest

assert all(find_spec(name) is None for name in ("pandas", "lightgbm", "xgboost"))
model_path, data_path = map(Path, sys.argv[1:3])
source_dir = Path(sys.argv[3]).resolve()
assert source_dir not in Path(compact_forest.__file__).resolve().parents
model = joblib.load(model_path)
with np.load(data_path) as data:
    np.testing.assert_array_equal(model.used_feature_indices_, data["used"])
    np.testing.assert_array_equal(model.predict(data["X"]), data["prediction"])
    if "probability" in data:
        np.testing.assert_array_equal(model.predict_proba(data["X"]), data["probability"])
"""


def main():
    module_path = Path(__import__("compact_forest").__file__).resolve()
    if SOURCE_DIR in module_path.parents:
        raise RuntimeError(f"compact_forest imported from the checkout, not the installed wheel: {module_path}")
    from importlib.util import find_spec
    optional = ("pandas", "lightgbm", "xgboost")
    present = [name for name in optional if find_spec(name) is not None]
    if present:
        raise RuntimeError(f"Use a base-only environment; optional packages are installed: {', '.join(present)}")

    with TemporaryDirectory() as directory:
        model_path = Path(directory) / "model.joblib"
        data_path = Path(directory) / "test.npz"
        for estimator, load in ((CompactForestClassifier, load_breast_cancer),
                                (CompactForestRegressor, load_diabetes)):
            X, y = load(return_X_y=True)
            if estimator is CompactForestClassifier:
                y = np.where(y == 1, "low risk", "high risk")
            X[::4, 0] = np.nan
            model = estimator(n_estimators=4, n_candidates=16, random_state=167).fit(X[64:], y[64:])
            joblib.dump(model, model_path)
            used = model.used_feature_indices_
            expected = {"X": X[:64], "prediction": model.predict(X[:64]), "used": used}
            score = expected["prediction"]
            if estimator is CompactForestClassifier:
                expected["probability"] = model.predict_proba(X[:64])
                score = expected["probability"][:, 1]

            # Keep numeric inputs at float64 precision and bind missing values as SQL NULL.
            names = [f"x{i}" for i in range(X.shape[1])]
            expression = export_sql(model, feature_names=names, dialect="ansi")
            source = ", ".join(f'? AS "{names[i]}"' for i in used) or "1 AS row_marker"
            statement = f"SELECT {expression} FROM (SELECT {source})"
            with sqlite3.connect(":memory:") as connection:
                sql_scores = np.array([
                    connection.execute(statement, [None if np.isnan(x) else float(x) for x in row]).fetchone()[0]
                    for row in X[:64, used]
                ])
            np.testing.assert_allclose(sql_scores, score, rtol=1e-12, atol=1e-12)

            np.savez(data_path, **expected)
            subprocess.run([sys.executable, "-I", "-c", SCORE, str(model_path), str(data_path), str(SOURCE_DIR)],
                           cwd=directory, check=True)
            print(f"{estimator.__name__}: SQLite score parity and exact fresh-process persistence ({model_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
