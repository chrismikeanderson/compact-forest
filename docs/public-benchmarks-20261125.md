# Public dataset benchmarks

A current-source isolated-process refresh was started but the full nine-dataset run has not been completed. The table below remains the historical run, not a refreshed comparison.

The November 25, 2026 run is a historical comparison of CompactForest with default XGBoost, default LightGBM, and compact LightGBM on nine datasets. The machine was a Ryzen AI 9 365 running Windows 11. All models used the same labeled development pool, held-out test partitions, prediction batches, and requested prediction budgets. CompactForest fit candidates on a training partition and selected trees on a separate partition; the boosted baselines fit on both partitions combined. The checkpoint records an estimator source hash that differs from the current `src/compact_forest/_forest.py`, so these results do not establish the current implementation's quality, fit cost, or throughput. The performance measurements were not isolated by model: all four fitted models remained resident during each model's timed prediction calls. The figures below are retained as historical evidence and have not been refreshed for the current source.

## Results

Quality is the mean across three seeds. Throughput is the median across seeds of the rates calculated from median prediction call times. Fit time is the median across seeds. Higher AUC and lower RMSE are better. In the relative table, a positive AUC difference or a negative RMSE difference favors CompactForest. Ratios divide CompactForest by compact LightGBM.

At 20 requested threads, CompactForest had higher throughput than default XGBoost on 7 of 9 datasets, default LightGBM on all 9, and compact LightGBM on 7 of 9. Its own throughput was higher at 20 than at eight workers on 7 of 9 datasets. These measurements use two-million-row batches sampled with replacement from held-out data. Fit cost was substantially higher and predictive quality varied across workloads. Feature engineering and tuning can improve quality, narrow differences, and sometimes matter more than model choice; this run does not measure those effects.

| Dataset (rows) | Model | Quality | Fit, s | 8 threads, M rows/s | 12 threads, M rows/s | 20 threads, M rows/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Breast cancer (569) | CompactForest | 0.9968 ROC AUC | 1.152 | 8.416 | 8.310 | 7.483 |
| Breast cancer (569) | XGBoost default | 0.9963 ROC AUC | 0.171 | 6.973 | 6.909 | 9.382 |
| Breast cancer (569) | LightGBM default | 0.9968 ROC AUC | 0.038 | 1.064 | 1.311 | 1.692 |
| Breast cancer (569) | LightGBM compact | 0.9964 ROC AUC | 0.008 | 6.055 | 5.817 | 7.716 |
| Digits parity (1,797) | CompactForest | 0.9901 ROC AUC | 2.727 | 4.430 | 4.296 | 4.286 |
| Digits parity (1,797) | XGBoost default | 0.9977 ROC AUC | 0.199 | 4.066 | 4.176 | 5.963 |
| Digits parity (1,797) | LightGBM default | 0.9987 ROC AUC | 0.059 | 0.750 | 0.971 | 1.369 |
| Digits parity (1,797) | LightGBM compact | 0.9942 ROC AUC | 0.012 | 4.476 | 4.692 | 6.189 |
| Pima diabetes (532) | CompactForest | 0.7898 ROC AUC | 0.850 | 16.959 | 19.754 | 21.589 |
| Pima diabetes (532) | XGBoost default | 0.8079 ROC AUC | 0.184 | 4.473 | 4.646 | 6.305 |
| Pima diabetes (532) | LightGBM default | 0.8266 ROC AUC | 0.027 | 1.085 | 1.397 | 1.876 |
| Pima diabetes (532) | LightGBM compact | 0.8353 ROC AUC | 0.007 | 6.304 | 5.826 | 8.570 |
| Diabetes progression (442) | CompactForest | 58.3799 RMSE | 0.815 | 14.799 | 18.631 | 20.485 |
| Diabetes progression (442) | XGBoost default | 61.0475 RMSE | 0.178 | 4.249 | 4.465 | 5.592 |
| Diabetes progression (442) | LightGBM default | 57.7407 RMSE | 0.020 | 1.313 | 1.672 | 2.219 |
| Diabetes progression (442) | LightGBM compact | 55.5109 RMSE | 0.006 | 6.896 | 6.768 | 9.269 |
| Dutch school scores (2,287) | CompactForest | 7.0071 RMSE | 0.910 | 16.593 | 21.168 | 28.650 |
| Dutch school scores (2,287) | XGBoost default | 7.9987 RMSE | 0.196 | 4.096 | 4.360 | 5.735 |
| Dutch school scores (2,287) | LightGBM default | 7.2903 RMSE | 0.035 | 1.125 | 1.390 | 1.818 |
| Dutch school scores (2,287) | LightGBM compact | 6.9269 RMSE | 0.006 | 6.817 | 6.867 | 8.918 |
| Diamond price (53,940) | CompactForest | 577.6729 RMSE | 15.187 | 9.432 | 13.048 | 18.030 |
| Diamond price (53,940) | XGBoost default | 555.1394 RMSE | 0.266 | 4.213 | 4.460 | 5.936 |
| Diamond price (53,940) | LightGBM default | 537.0560 RMSE | 0.103 | 1.369 | 1.586 | 2.242 |
| Diamond price (53,940) | LightGBM compact | 680.1265 RMSE | 0.030 | 5.850 | 6.174 | 8.477 |
| Poker hand (1,000,000) | CompactForest | 0.8583 ROC AUC | 126.860 | 10.396 | 13.444 | 16.979 |
| Poker hand (1,000,000) | XGBoost default | 0.9580 ROC AUC | 1.854 | 4.282 | 4.235 | 5.719 |
| Poker hand (1,000,000) | LightGBM default | 0.8045 ROC AUC | 1.401 | 1.697 | 1.982 | 2.667 |
| Poker hand (1,000,000) | LightGBM compact | 0.6816 ROC AUC | 0.542 | 6.338 | 6.390 | 8.455 |
| Computer performance (209) | CompactForest | 44.3933 RMSE | 0.646 | 23.525 | 26.885 | 29.154 |
| Computer performance (209) | XGBoost default | 30.6412 RMSE | 0.187 | 5.447 | 6.212 | 6.527 |
| Computer performance (209) | LightGBM default | 45.9748 RMSE | 0.011 | 3.061 | 3.408 | 3.793 |
| Computer performance (209) | LightGBM compact | 46.2169 RMSE | 0.005 | 10.977 | 11.266 | 12.138 |
| Glass window type (214) | CompactForest | 0.8814 ROC AUC | 0.664 | 19.763 | 22.103 | 21.349 |
| Glass window type (214) | XGBoost default | 0.9286 ROC AUC | 0.182 | 7.939 | 9.226 | 9.597 |
| Glass window type (214) | LightGBM default | 0.9031 ROC AUC | 0.013 | 3.186 | 3.569 | 3.874 |
| Glass window type (214) | LightGBM compact | 0.9060 ROC AUC | 0.006 | 10.255 | 10.542 | 11.072 |

| Dataset | Quality difference (CompactForest - compact LightGBM) | Fit ratio (CompactForest / compact LightGBM) | 8-thread throughput ratio | 12-thread throughput ratio | 20-thread throughput ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Breast cancer | +0.04 pp AUC | 147.05x | 1.39x | 1.43x | 0.97x |
| Digits parity | -0.40 pp AUC | 219.00x | 0.99x | 0.92x | 0.69x |
| Pima diabetes | -4.55 pp AUC | 121.55x | 2.69x | 3.39x | 2.52x |
| Diabetes progression | +2.87 RMSE | 144.40x | 2.15x | 2.75x | 2.21x |
| Dutch school scores | +0.08 RMSE | 159.15x | 2.43x | 3.08x | 3.21x |
| Diamond price | -102.45 RMSE | 513.91x | 1.61x | 2.11x | 2.13x |
| Poker hand | +17.67 pp AUC | 234.03x | 1.64x | 2.10x | 2.01x |
| Computer performance | -1.82 RMSE | 129.12x | 2.14x | 2.39x | 2.40x |
| Glass window type | -2.46 pp AUC | 102.73x | 1.93x | 2.10x | 1.93x |

The [benchmark checkpoint](../benchmark-public-20261125.json) records per-seed scores, raw timing samples, input fingerprints, source hashes, versions, and thread settings.

## Interpreting the results

These comparisons are a starting point for evaluating a workload, not a prediction of its production performance. CompactForest's median fit times range from 0.65 to 126.86 seconds here, while the compact LightGBM fits are substantially faster. Whether the extra fit time is reasonable depends on the retraining schedule, the number and size of scoring batches, available resources, and the quality required for the task.

For illustration, suppose one fit takes 100 seconds longer but scoring saves 0.05 seconds per million rows. It would take **2 billion scored rows per fit** to offset that difference in elapsed time, assuming those rates remain comparable. This is hypothetical, not a result from the table; data preparation, resource usage, cost, parallelism, and model quality can change the decision. Measure the full pipeline on representative data and batch sizes, and compare quality against the incumbent before adopting it.

## Method and limitations

- The process had access to 20 logical CPUs. All four models received the same requested prediction budget for each comparison. CompactForest used the requested number of workers at 2M rows. XGBoost used `n_jobs`, LightGBM used `num_threads`, and loaded native pools were limited to the same budget. Actual CPU utilization was outside the measurement scope.
- Each model was fit once per seed using the same labeled development pool. CompactForest fit candidate trees on the training partition and chose the ensemble on the selection partition. XGBoost and LightGBM fit on both partitions combined. All models were scored on the separate test split. Fitting used `n_jobs=-1`, with `LOKY_MAX_CPU_COUNT=8` and `OMP_NUM_THREADS=8`. CompactForest fit time includes tree selection.
- Each prediction batch contains two million held-out rows sampled **with replacement**; small datasets repeat a limited set of rows. Timing covers the public prediction calls, including input validation and output construction. It excludes fitting, metric calculation, and batch creation. Classification times `predict_proba`, and regression times `predict`.
- Each budget has three warmups and five timed calls per model and seed. Model order rotates across rounds, and budget order rotates across seeds. The checkpoint includes the raw call times. For distinct synthetic rows and smaller serving batches, see the [inference scaling results](inference-investigation.md).
- Compact LightGBM uses 32 trees, maximum depth 3, at most eight leaves per tree, and learning rate 0.2. The other baselines use default model hyperparameters and CPU prediction. The CompactForest candidate grid was chosen after inspecting results on these datasets. The three seeds describe variation across splits of these same datasets and the comparisons are exploratory.

## Data and splits

Features are contiguous float32; preprocessing is outside timed prediction. Seeds are 2027, 3037, and 4057. Most datasets use a 20% test split followed by a 20% selection split from the remaining pool, stratified for classification. Schools, Diamonds, and Poker use grouped splits, so actual fractions vary; Poker is not stratified. Groups prevent related rows from crossing partitions.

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

## Historical score verification

Use Python 3.12.10 and Rscript 4.4.2. From the project root, run:

```powershell
python scripts/reproduce_public.py --output benchmark-data/score-check.json
```

This driver prepares the inputs, installs the benchmark dependencies in
`.venv-benchmark`, and compares each model's held-out score for each seed with the
published checkpoint at an absolute tolerance of `1e-8`. That exact-score check
applies only when using the historical estimator and benchmark runner sources
represented by the checkpoint's source hashes. The current estimator source differs, so this
command is not a validation that current scores should equal the historical
scores; a score mismatch does not by itself indicate a data or split error. Use
the published checkpoint as a record of the historical result. To measure the
current implementation, use the fresh-run command below and treat its scores as
new results. Use `--current-python` if the pinned dependencies are already
installed. If a checkpoint is incompatible, choose a fresh `--output` path to
keep earlier results available.

## Reproduce performance measurements

The recorded environment used Python 3.12.10, R 4.4.2, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, pandas 3.1.1, and threadpoolctl 3.8.0. From the project root on Windows, create and activate a Python 3.12.10 environment, install the packages below, and ensure Rscript 4.4.2 is on PATH. Preparing inputs downloads the pinned MASS and ggplot2 archives and the UCI Poker archive. Network access and several gigabytes of free memory are needed.

```powershell
python -m pip install -e . numpy==2.5.5 scipy==1.18.1 scikit-learn==1.9.1 lightgbm==4.7.0 xgboost==3.4.1 pandas==3.1.1 threadpoolctl==3.8.0
python scripts/reproduce_public.py --prepare-only
$env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='8'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:LOKY_MAX_CPU_COUNT='8'
python scripts/benchmark_rerun.py --data-dir benchmark-data/reproduction --datasets 'Breast cancer' 'Digits parity' 'Pima diabetes' 'Diabetes progression' 'Dutch school scores' 'Diamond price' 'Poker hand' 'Computer performance' 'Glass window type' --batch-rows 2000000 --prediction-threads 8 12 20 --timing-repeats 5 --reference benchmark-public.json --output benchmark-data/public-benchmark-new.json
python scripts/summarize_rerun.py benchmark-data/public-benchmark-new.json
```

The historical run used 20 logical CPUs. On a smaller CPU budget, reduce `--prediction-threads` for every model and record the new settings. The current runner checks input fingerprints against the [historical checkpoint](../benchmark-public-20261125.json) and saves progress after each seed. It measures each model and thread-budget pair sequentially in a fresh spawned process, with three warmups before timed calls. This isolates prediction timing from other resident estimators; it is a different protocol from the historical run, where all four fitted models remained resident. New checkpoints record the five thread environment variables above and require the same values when resuming. Use a fresh `--output` path for checkpoints created before this check was added, or after changing the source, datasets, budgets, or environment.

To generate current-source results offline with the dependencies and data already available, skip `--prepare-only`, apply the environment settings above, and set `--data-dir` to the folder containing the prepared files. The recorded historical run used existing inputs in `benchmark-data/`. Exact reproduction of its performance measurements requires the historical estimator and benchmark runner source represented by the checkpoint hashes; the current isolated protocol generates a new comparison. Timing and hardware utilization will vary.

If a run is interrupted, resume it with the same command before generating tables. The summary command requires all requested datasets and all configured seeds.
