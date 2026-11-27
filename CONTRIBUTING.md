# Contributing to CompactForest

Use Python 3.11 or later in a virtual environment. CompactForest requires scikit-learn 1.9.0 or later. Prefer 1.9.1 or a newer tested release. Run these commands from the project root with the environment's Python. See the [README](README.md) for virtual environment setup.

```console
python -m pip install -e .
python -m unittest discover -s tests -v
```

Install `pandas` to exercise the optional DataFrame tests. Install `pandas`, `lightgbm`, and `xgboost` to exercise the public benchmark tests. The base suite uses fixed inputs and seeds and requires only the package's base dependencies.

For minimum-version coverage, run `python -m pip install -e . "scikit-learn==1.9.0"` in a fresh environment before running the same suite.

## Continuous integration

The CI workflow is configured to run the base suite on Ubuntu with Python 3.11 and scikit-learn 1.9.0, and the full suite with benchmark extras on Windows with Python 3.12 and scikit-learn 1.9.1. Both jobs run `examples/usage.py`. Check the actual workflow results after pushing; this configuration alone does not establish that either job has passed. The minimum-version combination still needs verification.

Keep the two root benchmark result files, `benchmark-public.json` and `benchmark-scaling.json`. The ignored `/benchmark-data/` directory holds prepared datasets for local reruns.

## Where to work

| Path | Purpose |
| --- | --- |
| `src/compact_forest/` | Estimators |
| `tests/` | Deterministic unit and integration tests |
| `scripts/` | Installed-wheel checks and public dataset benchmarks |
| `docs/` | Model behavior, deployment, and benchmark evidence |

## Before requesting review

1. Explain the behavior you changed and give a small reproduction. Add a focused test if an existing check would miss the regression.
2. Run the deterministic suite. For packaging or persistence changes, also verify the installed wheel. For performance or model-quality claims, report the comparison setup and what it measures.
3. Flag changes to public parameters, dependencies, or saved-model compatibility. Review agent-generated changes and reproduce any result that affects the decision.

## Check the installed wheel

The source distribution includes tests, examples, docs, benchmark scripts, and both benchmark checkpoints. The wheel includes the package and release metadata.

Build from the project root.

```console
python -m pip wheel --no-deps --wheel-dir dist .
```

From the project root, create a fresh virtual environment and install the wheel you just built. Use the actual filename under `dist/` if the version differs.

```powershell
python -m venv .venv-wheel
.\.venv-wheel\Scripts\Activate.ps1
python -m pip install dist/compact_forest-0.2.0-py3-none-any.whl
python -m pip check
python -I scripts/check_persistence.py
```

On macOS or Linux, activate with `source .venv-wheel/bin/activate`. Use only the base dependencies for this check. It imports the installed package, fits both estimators, compares exported ANSI scores against Python in SQLite using numeric inputs and SQL NULLs, and checks exact predictions after reload in an isolated process. Recreate the training environment when deploying a saved model. Public benchmark setup is in [the benchmark report](docs/public-benchmarks.md).

