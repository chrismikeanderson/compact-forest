# Public dataset benchmarks

The November 26, 2026 current-source refresh completed all nine datasets and three seeds. Prediction timing ran each model and thread-budget pair in a fresh spawned process. The checkpoint uses the same datasets, splits, seeds, fit setup, requested thread budgets, and model settings as the November 25 historical comparison. The exact held-out scores match the historical checkpoint; this is the first isolated-process throughput comparison for the current estimator source.

The November 26, 2026 run is a comparison of CompactForest with default XGBoost, default LightGBM, and compact LightGBM on nine datasets. The machine was a Ryzen AI 9 365 running Windows 11. All models used the same labeled development pool, held-out test partitions, prediction batches, and requested prediction budgets. CompactForest fit candidates on a training partition and selected trees on a separate partition; the boosted baselines fit on both partitions combined. CompactForest used its default `grid_profile=None`, which resolves to the `interaction_weighted` candidate grid, with 1,536 candidates, up to 200,000 bootstrap draws per candidate, and six selected trees. The checkpoint records the current estimator source hash. Exact held-out scores match the November 25 checkpoint for all four models, datasets, and seeds. Unlike the historical measurement, each timed model and budget pair ran in a fresh spawned process, so other fitted estimators did not remain resident during prediction.

## Results

Quality is the mean across three seeds. Throughput is the median across seeds of the rates calculated from median prediction call times. Fit time is the median across seeds. Higher AUC and lower RMSE are better. In the relative table, a positive AUC difference or a negative RMSE difference favors CompactForest. Ratios divide CompactForest by compact LightGBM.

At 20 requested threads, CompactForest had higher throughput than default XGBoost on 7 of 9 datasets, default LightGBM on all 9, and compact LightGBM on 8 of 9. Its throughput was higher at 20 than at eight workers on 7 of 9 datasets. These measurements use two-million-row batches sampled with replacement from held-out data. Fit cost was substantially higher and predictive quality varied across workloads. Feature engineering and tuning can improve quality and narrow differences; this run does not measure those effects.

| Dataset (rows) | Model | Quality | Fit, s | 8 threads, M rows/s | 12 threads, M rows/s | 20 threads, M rows/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Breast cancer (569) | CompactForest | 0.9968 ROC AUC | 1.138 | 8.499 | 8.231 | 7.642 |
| Breast cancer (569) | XGBoost default | 0.9963 ROC AUC | 0.177 | 7.745 | 7.278 | 9.264 |
| Breast cancer (569) | LightGBM default | 0.9968 ROC AUC | 0.043 | 1.133 | 1.348 | 1.860 |
| Breast cancer (569) | LightGBM compact | 0.9964 ROC AUC | 0.010 | 6.752 | 6.607 | 7.616 |
| Digits parity (1,797) | CompactForest | 0.9901 ROC AUC | 2.518 | 4.690 | 4.559 | 4.580 |
| Digits parity (1,797) | XGBoost default | 0.9977 ROC AUC | 0.184 | 4.437 | 4.644 | 6.292 |
| Digits parity (1,797) | LightGBM default | 0.9987 ROC AUC | 0.059 | 0.764 | 0.995 | 1.397 |
| Digits parity (1,797) | LightGBM compact | 0.9942 ROC AUC | 0.012 | 4.614 | 4.929 | 5.997 |
| Pima diabetes (532) | CompactForest | 0.7898 ROC AUC | 0.813 | 19.570 | 22.113 | 22.795 |
| Pima diabetes (532) | XGBoost default | 0.8079 ROC AUC | 0.150 | 4.882 | 4.991 | 6.617 |
| Pima diabetes (532) | LightGBM default | 0.8266 ROC AUC | 0.022 | 1.124 | 1.421 | 1.982 |
| Pima diabetes (532) | LightGBM compact | 0.8353 ROC AUC | 0.007 | 6.939 | 7.153 | 9.160 |
| Diabetes progression (442) | CompactForest | 58.3799 RMSE | 0.776 | 17.220 | 20.572 | 21.345 |
| Diabetes progression (442) | XGBoost default | 61.0475 RMSE | 0.202 | 4.618 | 4.611 | 6.034 |
| Diabetes progression (442) | LightGBM default | 57.7407 RMSE | 0.018 | 1.338 | 1.681 | 2.329 |
| Diabetes progression (442) | LightGBM compact | 55.5109 RMSE | 0.006 | 7.310 | 7.220 | 9.822 |
| Dutch school scores (2,287) | CompactForest | 7.0071 RMSE | 0.883 | 19.194 | 22.565 | 28.056 |
| Dutch school scores (2,287) | XGBoost default | 7.9987 RMSE | 0.159 | 4.589 | 4.881 | 6.124 |
| Dutch school scores (2,287) | LightGBM default | 7.2903 RMSE | 0.036 | 1.149 | 1.421 | 1.955 |
| Dutch school scores (2,287) | LightGBM compact | 6.9269 RMSE | 0.006 | 7.246 | 7.538 | 10.023 |
| Diamond price (53,940) | CompactForest | 577.6729 RMSE | 14.050 | 12.017 | 15.268 | 20.176 |
| Diamond price (53,940) | XGBoost default | 555.1394 RMSE | 0.239 | 4.562 | 5.039 | 6.235 |
| Diamond price (53,940) | LightGBM default | 537.0560 RMSE | 0.095 | 1.399 | 1.680 | 2.277 |
| Diamond price (53,940) | LightGBM compact | 680.1265 RMSE | 0.028 | 6.570 | 6.629 | 9.680 |
| Poker hand (1,000,000) | CompactForest | 0.8583 ROC AUC | 119.727 | 12.177 | 15.750 | 19.013 |
| Poker hand (1,000,000) | XGBoost default | 0.9580 ROC AUC | 1.950 | 4.568 | 4.636 | 6.219 |
| Poker hand (1,000,000) | LightGBM default | 0.8045 ROC AUC | 1.317 | 1.594 | 1.901 | 2.751 |
| Poker hand (1,000,000) | LightGBM compact | 0.6816 ROC AUC | 0.499 | 6.881 | 7.646 | 9.254 |
| Computer performance (209) | CompactForest | 44.3933 RMSE | 0.650 | 26.351 | 29.831 | 29.808 |
| Computer performance (209) | XGBoost default | 30.6412 RMSE | 0.142 | 4.902 | 4.987 | 6.750 |
| Computer performance (209) | LightGBM default | 45.9748 RMSE | 0.010 | 2.782 | 3.042 | 3.752 |
| Computer performance (209) | LightGBM compact | 46.2169 RMSE | 0.004 | 10.335 | 9.038 | 12.341 |
| Glass window type (214) | CompactForest | 0.8814 ROC AUC | 0.669 | 21.761 | 24.662 | 24.997 |
| Glass window type (214) | XGBoost default | 0.9286 ROC AUC | 0.139 | 7.023 | 7.108 | 10.071 |
| Glass window type (214) | LightGBM default | 0.9031 ROC AUC | 0.012 | 2.847 | 3.323 | 3.932 |
| Glass window type (214) | LightGBM compact | 0.9060 ROC AUC | 0.005 | 9.463 | 8.964 | 11.549 |

| Dataset | Quality difference (CompactForest - compact LightGBM) | Fit ratio (CompactForest / compact LightGBM) | 8-thread throughput ratio | 12-thread throughput ratio | 20-thread throughput ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Breast cancer | +0.04 pp AUC | 118.85x | 1.26x | 1.25x | 1.00x |
| Digits parity | -0.40 pp AUC | 216.88x | 1.02x | 0.92x | 0.76x |
| Pima diabetes | -4.55 pp AUC | 124.98x | 2.82x | 3.09x | 2.49x |
| Diabetes progression | +2.87 RMSE | 131.44x | 2.36x | 2.85x | 2.17x |
| Dutch school scores | +0.08 RMSE | 137.61x | 2.65x | 2.99x | 2.80x |
| Diamond price | -102.45 RMSE | 496.20x | 1.83x | 2.30x | 2.08x |
| Poker hand | +17.67 pp AUC | 240.11x | 1.77x | 2.06x | 2.05x |
| Computer performance | -1.82 RMSE | 160.06x | 2.55x | 3.30x | 2.42x |
| Glass window type | -2.46 pp AUC | 139.09x | 2.30x | 2.75x | 2.16x |


The [current benchmark checkpoint](../benchmark-public.json) records per-seed scores, raw timing samples, input fingerprints, source hashes, versions, and thread settings. The [November 25 historical report and checkpoint](public-benchmarks-20261125.md) preserve the previous comparison.

## Interpreting the results

These comparisons are a starting point for evaluating a workload, not a prediction of its production performance. CompactForest's median fit times range from 0.65 to 119.73 seconds here, while compact LightGBM fits are substantially faster. Whether the extra fit time is reasonable depends on the retraining schedule, the number and size of scoring batches, available resources, and the quality required for the task.

For illustration, suppose one fit takes 100 seconds longer but scoring saves 0.05 seconds per million rows. It would take **2 billion scored rows per fit** to offset that difference in elapsed time, assuming those rates remain comparable. This is hypothetical, not a result from the table; data preparation, resource usage, cost, parallelism, and model quality can change the decision. Measure the full pipeline on representative data and batch sizes, and compare quality against the incumbent before adopting it.

## Method and limitations

- The process had access to 20 logical CPUs. All four models received the same requested prediction budget for each comparison. The calculated CompactForest fit worker limits were 8 for candidate training and selection in every split; actual fit concurrency was not separately measured. At prediction time its heuristic used 8, 12, and 20 workers for the corresponding requests. XGBoost used `n_jobs`, LightGBM used `num_threads`, and loaded native pools were limited to the same budget. Actual CPU utilization was outside the measurement scope.
- Each model was fit once per seed using the same labeled development pool. CompactForest fit candidate trees on the training partition and chose the ensemble on the selection partition. XGBoost and LightGBM fit on both partitions combined. All models were scored on the separate test split. Fitting used `n_jobs=-1`, with `LOKY_MAX_CPU_COUNT=8`, `OMP_NUM_THREADS=8`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1`. CompactForest fit time includes tree selection.
- Each prediction batch contains two million held-out rows sampled **with replacement**; small datasets repeat a limited set of rows. Timing covers the public prediction calls, including input validation and output construction. It excludes fitting, metric calculation, and batch creation. Classification times `predict_proba`, and regression times `predict`.
- Each model and budget pair ran sequentially in a fresh spawned process. Budget order was fixed at 8, 12, then 20 threads, and model order was fixed as CompactForest, XGBoost default, LightGBM default, then LightGBM compact; neither order rotated. Each pair had three warmups and five timed calls per model and seed. The checkpoint includes the raw call times. For distinct synthetic rows and smaller serving batches, see the [inference scaling results](inference-investigation.md).
- Compact LightGBM uses 32 trees, maximum depth 3, at most eight leaves per tree, and learning rate 0.2. The other baselines use default model hyperparameters and CPU prediction. The CompactForest candidate grid was chosen after inspecting results on these datasets. The three seeds describe variation across splits of these same datasets and the comparisons are exploratory.

## Data and splits

Features are contiguous float32; preprocessing is outside timed prediction. Seeds are 2027, 3037, and 4057. Most datasets use a 20% test split followed by a 20% selection split from the remaining pool, stratified for classification. Schools, Diamonds, and Poker use grouped splits, so actual fractions vary; Poker is not stratified. Groups prevent related rows from crossing partitions.

Candidate-training / selection / test row counts, in seed order 2027, 3037, 4057:

| Dataset | Row counts by seed |
| --- | --- |
| Breast cancer | 364 / 91 / 114 (each seed) |
| Digits parity | 1,149 / 288 / 360 (each seed) |
| Pima diabetes | 340 / 85 / 107 (each seed) |
| Diabetes progression | 282 / 71 / 89 (each seed) |
| Dutch school scores | 1,433 / 386 / 468; 1,434 / 390 / 463; 1,444 / 338 / 505 |
| Diamond price | 34,515 / 8,634 / 10,791; 34,525 / 8,628 / 10,787; 34,532 / 8,624 / 10,784 |
| Poker hand | 639,800 / 160,171 / 200,029; 640,083 / 159,939 / 199,978; 639,990 / 159,932 / 200,078 |
| Computer performance | 133 / 34 / 42 (each seed) |
| Glass window type | 136 / 35 / 43 (each seed) |

| Dataset | Source, target, and features |
| --- | --- |
| Breast cancer, 569 | scikit-learn `load_breast_cancer`: benign (1) vs malignant, 30 numerical features. |
| Digits parity, 1,797 | scikit-learn `load_digits`: digit modulo 2, 64 pixel features. |
| Pima diabetes, 532 | [MASS Pima.tr and Pima.te](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/Pima.tr.html), concatenated in that order; type Yes vs No; seven numerical features. |
| Diabetes progression, 442 | scikit-learn `load_diabetes(scaled=False)`, quantitative progression target, ten numerical features. |
| Dutch school scores, 2,287 | [MASS nlschools](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/nlschools.html), target `lang`; `class` groups rows; remaining four columns are numerical features. |
| Computer performance, 209 | [MASS cpus](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/cpus.html), target `perf`; use `syct`, `mmin`, `mmax`, `cach`, `chmin`, `chmax`; exclude name and `estperf`. Random split measures interpolation across observed historical machines. |
| Glass window type, 214 | [MASS fgl](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/fgl.html), `type == WinF` vs all others; nine numerical features. Random split measures interpolation within this small sample. |
| Diamond price, 53,940 | [ggplot2 diamonds](https://ggplot2.tidyverse.org/reference/diamonds.html), price in USD; cut, color, and clarity mapped to ordered grades, remaining columns numeric. Identical feature vectors stay in one partition. |
| Poker hand, 1,000,000 | [UCI Poker Hand](https://archive.ics.uci.edu/dataset/158/poker), the one-million-row `poker-hand-testing.data` file; any hand vs high card, ten suit/rank features. Permutations of each physical hand stay in one partition. |

## Verify held-out scores

With the recorded Python and R versions and prepared data, `python scripts/reproduce_public.py --output benchmark-data/score-check.json` reruns the comparisons and checks held-out scores against the current `benchmark-public.json` at an absolute tolerance of `1e-8`. Use `--current-python` when dependencies are already installed. This checks scores, not timing reproducibility; use a fresh output path.

## Reproduce performance measurements

The recorded environment used Python 3.12.10, R 4.4.2, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, pandas 3.1.1, and threadpoolctl 3.8.0. From the project root on Windows, create and activate a Python 3.12.10 environment, install the packages below, and ensure Rscript 4.4.2 is on PATH. Preparing inputs downloads the pinned MASS and ggplot2 archives and the UCI Poker archive. Network access and several gigabytes of free memory are needed.

```powershell
python -m pip install -e . numpy==2.5.5 scipy==1.18.1 scikit-learn==1.9.1 lightgbm==4.7.0 xgboost==3.4.1 pandas==3.1.1 threadpoolctl==3.8.0
python scripts/reproduce_public.py --prepare-only
$env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='8'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:LOKY_MAX_CPU_COUNT='8'
python scripts/benchmark_rerun.py --data-dir benchmark-data/reproduction --datasets 'Breast cancer' 'Digits parity' 'Pima diabetes' 'Diabetes progression' 'Dutch school scores' 'Diamond price' 'Poker hand' 'Computer performance' 'Glass window type' --batch-rows 2000000 --prediction-threads 8 12 20 --timing-repeats 5 --reference benchmark-public-20261125.json --output benchmark-data/public-benchmark-new.json
python scripts/summarize_rerun.py benchmark-data/public-benchmark-new.json
```

The recorded run used 20 logical CPUs. On a smaller CPU budget, reduce `--prediction-threads` for every model and record the new settings. The current runner checks input fingerprints against the [historical checkpoint](../benchmark-public-20261125.json) and saves progress after each seed. It measures each model and thread-budget pair sequentially in a fresh spawned process, with three warmups before timed calls. This isolates prediction timing from other resident estimators; it is a different protocol from the historical run, where all four fitted models remained resident. New checkpoints record the five thread environment variables above and require the same values when resuming. Use a fresh `--output` path for checkpoints created before this check was added, or after changing the source, datasets, budgets, or environment.

To generate current-source results offline with the dependencies and data already available, skip `--prepare-only`, apply the environment settings above, and set `--data-dir` to the folder containing the prepared files. The completed current-source run used prepared inputs in `benchmark-data/` and wrote `benchmark-data/public-isolated-20261126.json`. Exact reproduction of its performance measurements requires the estimator, runner, and loader sources represented by this checkpoint's source hashes, along with the recorded environment. Timing and hardware utilization will vary.

If a run is interrupted, resume it with the same command before generating tables. The summary command requires all requested datasets and all configured seeds.
