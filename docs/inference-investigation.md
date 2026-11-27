# Inference scaling

The November 26, 2026 run measures CompactForest's current synthetic prediction workload in one process. It is a standalone CompactForest benchmark, not an isolated public-library comparison and not a matched comparison against XGBoost or LightGBM. The current estimator source hash is `62d2c1cdbc8303f40befa1e9eb2ef567b87f02b7800e68128dc00d5b20463a16`; the benchmark script hash is `fbb041a62fa50effed76b4de272ee1ae6dab57dcd9fd13f41ec8e23fe2369c2e`. The [raw checkpoint](../benchmark-scaling.json) records source hashes, exact timings, actual worker counts, and the deterministic input fingerprint.

The table reports median **million rows per second**, computed from the raw median duration for each 1M- and 2M-row setting. Timed public `predict_proba` and `predict` calls include validation and output construction. Models were fit from 24 candidates on 4,000 rows using four or twelve trees. Prediction inputs were independently generated uniform float32 values with 20 or 100 features; their distribution differs from training data and can change traversal. Each setting used one warmup and three timed calls, with measurement order rotated by requested worker count on each repeat. At these batch sizes the worker heuristic used all requested workers. Outputs matched the one-worker result exactly in every setting.

| Task | Features | Trees | Rows | 1 worker | 8 workers | 12 workers | 20 workers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classification | 20 | 4 | 1,000,000 | 8.40 | 21.37 | 23.25 | 23.23 |
| Classification | 20 | 4 | 2,000,000 | 8.39 | 21.40 | 21.50 | 23.81 |
| Classification | 20 | 12 | 1,000,000 | 2.71 | 7.66 | 7.89 | 7.94 |
| Classification | 20 | 12 | 2,000,000 | 2.82 | 8.24 | 8.08 | 8.10 |
| Regression | 20 | 4 | 1,000,000 | 6.58 | 18.95 | 20.26 | 21.40 |
| Regression | 20 | 4 | 2,000,000 | 6.49 | 20.26 | 18.92 | 20.16 |
| Regression | 20 | 12 | 1,000,000 | 2.72 | 8.62 | 9.17 | 9.19 |
| Regression | 20 | 12 | 2,000,000 | 2.61 | 9.24 | 8.72 | 8.95 |
| Classification | 100 | 4 | 1,000,000 | 2.35 | 5.23 | 5.37 | 5.33 |
| Classification | 100 | 4 | 2,000,000 | 2.45 | 5.22 | 5.15 | 5.20 |
| Classification | 100 | 12 | 1,000,000 | 1.25 | 2.75 | 2.78 | 2.72 |
| Classification | 100 | 12 | 2,000,000 | 1.21 | 2.75 | 2.78 | 2.68 |
| Regression | 100 | 4 | 1,000,000 | 3.80 | 7.40 | 7.48 | 7.26 |
| Regression | 100 | 4 | 2,000,000 | 3.70 | 7.41 | 7.54 | 7.47 |
| Regression | 100 | 12 | 1,000,000 | 1.20 | 2.67 | 2.70 | 2.65 |
| Regression | 100 | 12 | 2,000,000 | 1.17 | 2.63 | 2.73 | 2.63 |

The run used a Ryzen AI 9 365 with 20 logical CPUs on Windows 11, Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, and scikit-learn 1.9.1. Native thread pools were limited to one thread. The process lifetime peak working set was 1,040 MiB (1,091,014,656 bytes). This is a cumulative high-water mark for the entire process, including fits, inputs, outputs, libraries, and shared pages; it is not incremental prediction memory. CPU utilization and concurrent-request throughput were outside the measurement scope.

The November 25 run is retained as [historical report](inference-investigation-20261125.md) with its [original checkpoint](../benchmark-scaling-20261125.json). It used the same synthetic input recipe, fit size, warmup and repeat protocol, and environment, but its estimator source hash was `d72f18f7a1d787925437681f2301c022a92cd329d3537525ff1656c36ee829d0`, so it is historical rather than evidence for the current source. Throughput varies with tree shape, input distribution, hardware, and load. See the [public benchmark report](public-benchmarks.md) for matched-budget comparisons against XGBoost and LightGBM.

Run from the project root with the package installed. Choose a new output path. The 100-feature, two-million-row input alone takes about 763 MiB.

```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:LOKY_MAX_CPU_COUNT='20'
python scripts/benchmark_scaling.py --output benchmark-data/benchmark-scaling-new.json
```
