# Inference scaling

The November 25, 2026 synthetic run is historical evidence for CompactForest prediction. Its checkpoint records an estimator source hash that differs from the current `src/compact_forest/_forest.py`, so the measurements do not establish current-version throughput. Unlike the public comparison, this benchmark timed CompactForest by itself. Four- and twelve-tree classifiers and regressors were fit from 24 candidates on 4,000 rows. The prediction inputs are independently generated uniform float32 values. Their distribution differs from training data and can change tree traversal. The figures below have not been refreshed for the current source.

The table shows median **million rows per second** for public `predict_proba` and `predict` calls, including input validation and output construction. Each setting used one warmup and three timed calls, with worker order rotated. At 1M and 2M rows the worker heuristic allows all configured worker counts. Outputs matched the one-worker run exactly in all 192 cases. The [checkpoint](../benchmark-scaling-20261125.json) includes smaller batches, actual worker counts, and the raw timings.

| Task | Features | Trees | Rows | 1 worker | 8 workers | 12 workers | 20 workers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classification | 20 | 4 | 1,000,000 | 7.80 | 17.90 | 19.70 | 19.91 |
| Classification | 20 | 4 | 2,000,000 | 7.83 | 19.64 | 19.73 | 20.42 |
| Classification | 20 | 12 | 1,000,000 | 2.89 | 7.51 | 7.61 | 7.41 |
| Classification | 20 | 12 | 2,000,000 | 2.89 | 7.68 | 6.91 | 7.72 |
| Regression | 20 | 4 | 1,000,000 | 6.64 | 18.62 | 20.29 | 20.93 |
| Regression | 20 | 4 | 2,000,000 | 6.36 | 18.38 | 16.22 | 18.48 |
| Regression | 20 | 12 | 1,000,000 | 2.69 | 8.23 | 9.03 | 9.11 |
| Regression | 20 | 12 | 2,000,000 | 2.56 | 8.60 | 8.08 | 8.64 |
| Classification | 100 | 4 | 1,000,000 | 2.09 | 4.81 | 5.30 | 5.11 |
| Classification | 100 | 4 | 2,000,000 | 2.26 | 5.19 | 4.86 | 5.01 |
| Classification | 100 | 12 | 1,000,000 | 1.25 | 2.66 | 2.63 | 2.70 |
| Classification | 100 | 12 | 2,000,000 | 1.24 | 2.75 | 2.77 | 2.74 |
| Regression | 100 | 4 | 1,000,000 | 3.76 | 7.32 | 7.29 | 7.03 |
| Regression | 100 | 4 | 2,000,000 | 3.79 | 7.24 | 7.49 | 7.30 |
| Regression | 100 | 12 | 1,000,000 | 1.19 | 2.66 | 2.73 | 2.63 |
| Regression | 100 | 12 | 2,000,000 | 1.14 | 2.69 | 2.73 | 2.68 |

The run used a Ryzen AI 9 365 with 20 logical CPUs on Windows 11, Python 3.12.10, NumPy 2.5.5, and scikit-learn 1.9.1. Native pools were limited to one thread. The process lifetime peak working set was 1,040 MiB. That cumulative measure covers fits, inputs, outputs, libraries, and shared pages. CPU utilization and concurrent-request throughput were outside the measurement scope.

Run from the project root with the package installed. Choose a new output path. The 100-feature, two-million-row input alone takes about 763 MiB.

```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:LOKY_MAX_CPU_COUNT='20'
python scripts/benchmark_scaling.py --output benchmark-data/benchmark-scaling-new.json
```

The checkpoint records hashes of the estimator and benchmark script and a deterministic input recipe fingerprint. Throughput varies with tree shape, input distribution, hardware, and load. See the [public benchmark report](public-benchmarks.md) for matched-budget comparisons against XGBoost and LightGBM.
