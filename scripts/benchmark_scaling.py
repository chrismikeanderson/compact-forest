"""Reproducible public-API prediction scaling benchmark.

Run from the repository root, for example:
    python scripts/benchmark_scaling.py --output scaling.json

The 100-feature, two-million-row case allocates roughly 800 MB for its float32
input alone. Peak working set is the Windows process lifetime high-water mark,
not a per-call or per-case measurement.
"""
import argparse
import ctypes
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy
import sklearn
from joblib import cpu_count
from sklearn.datasets import make_classification, make_regression
from threadpoolctl import threadpool_info, threadpool_limits

from compact_forest import CompactForestClassifier, CompactForestRegressor
from compact_forest._forest import _prediction_workers


ROWS = (1, 1_000, 100_000, 500_000, 1_000_000, 2_000_000)
WORKER_REQUESTS = (1, 8, 12, 20)
TREE_COUNTS = (4, 12)
FEATURE_COUNTS = (20, 100)
REPEATS = 3
SEED = 20261124


def windows_lifetime_peak_working_set_bytes():
    """Return process lifetime peak working set, or None off Windows."""
    if sys.platform != "win32":
        return None

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t)
            for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                         "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                         "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
        ]

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    process = ctypes.c_void_p(-1)
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    )
    if not ok:
        raise ctypes.WinError()
    return int(counters.PeakWorkingSetSize)


def fingerprint():
    digest = hashlib.sha256()
    digest.update(b"compact-forest-synthetic-scaling-v1\0")
    digest.update(str(SEED).encode())
    for features in FEATURE_COUNTS:
        rng = np.random.default_rng(SEED + features)
        sample = rng.random((min(ROWS[-1], 1024), features), dtype=np.float32)
        digest.update(sample.tobytes())
    return digest.hexdigest()


def make_batch(rows, features, seed):
    # Independent continuous draws avoid the repeated-row inputs used by some
    # large-batch probes; float32 matches the estimator's serving dtype.
    return np.random.default_rng(seed).random((rows, features), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Path to a new JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a fresh path.")

    results = []
    with threadpool_limits(limits=1):
        for features in FEATURE_COUNTS:
            for task, estimator_cls in (("classification", CompactForestClassifier),
                                        ("regression", CompactForestRegressor)):
                if task == "classification":
                    X_fit, y_fit = make_classification(
                        n_samples=4_000, n_features=features,
                        n_informative=min(12, features), n_redundant=0,
                        n_repeated=0, random_state=SEED,
                    )
                else:
                    X_fit, y_fit = make_regression(
                        n_samples=4_000, n_features=features,
                        n_informative=min(12, features), noise=10,
                        random_state=SEED,
                    )
                X_fit = np.asarray(X_fit, dtype=np.float32)
                for tree_count in TREE_COUNTS:
                    model = estimator_cls(n_estimators=tree_count, n_candidates=24,
                                          random_state=SEED, n_jobs=1).fit(X_fit, y_fit)
                    predict = model.predict_proba if task == "classification" else model.predict
                    for rows in ROWS:
                        X = make_batch(rows, features, SEED + rows + features)
                        timings = {(jobs): [] for jobs in WORKER_REQUESTS}
                        expected = None
                        # Warm every requested setting and verify against the
                        # one-worker public API before collecting measurements.
                        parity_diffs = {}
                        for jobs in WORKER_REQUESTS:
                            model.set_params(n_jobs=jobs)
                            warm = predict(X)
                            if jobs == 1:
                                expected = warm.copy()
                            parity = float(np.max(np.abs(warm - expected)))
                            parity_diffs[jobs] = parity
                            del warm
                            if parity > 1e-12:
                                raise AssertionError(
                                    f"prediction parity failed: task={task}, features={features}, "
                                    f"rows={rows}, n_estimators={tree_count}, n_jobs={jobs}, "
                                    f"max_abs_diff={parity}"
                                )
                        del expected
                        # Three measured rounds, rotating start order to reduce
                        # fixed-order cache and thermal bias.
                        for repetition in range(REPEATS):
                            offset = repetition % len(WORKER_REQUESTS)
                            order = WORKER_REQUESTS[offset:] + WORKER_REQUESTS[:offset]
                            for jobs in order:
                                model.set_params(n_jobs=jobs)
                                start = perf_counter()
                                output = predict(X)
                                elapsed = perf_counter() - start
                                timings[jobs].append(elapsed)
                                del output
                        for jobs in WORKER_REQUESTS:
                            samples = timings[jobs]
                            results.append({
                                "task": task,
                                "features": features,
                                "rows": rows,
                                "n_estimators": tree_count,
                                "n_candidates": 24,
                                "n_jobs_requested": jobs,
                                "workers_by_prediction_heuristic": _prediction_workers(jobs, rows),
                                "warmup_calls_per_setting": 1,
                                "repeats": REPEATS,
                                "seconds": samples,
                                "median_seconds": median(samples),
                                "parity_max_abs": parity_diffs[jobs],
                            })
                        del X
                    del model
                del X_fit, y_fit

    payload = {
        "benchmark": "CompactForest public predict/predict_proba synthetic scaling",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint_sha256": fingerprint(),
        "source_sha256": {
            path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in ('src/compact_forest/_forest.py', 'scripts/benchmark_scaling.py')
        },
        "seed": SEED,
        "input": "independent uniform float32 values; 20 or 100 features",
        "rows": list(ROWS),
        "worker_requests": list(WORKER_REQUESTS),
        "worker_label": "actual heuristic worker count from _prediction_workers",
        "fit": {"n_samples": 4000, "n_candidates": 24, "n_jobs": 1,
                "random_state": SEED},
        "warmup_calls_per_setting": 1,
        "timing_repeats": REPEATS,
        "measurement_order": "rotated by requested worker count each repeat",
        "memory": {
            "metric": "Windows process lifetime peak working set",
            "measurement_scope": "entire benchmark process lifetime; cumulative high-water mark",
            "peak_working_set_bytes": windows_lifetime_peak_working_set_bytes(),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "available_cpus": cpu_count(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "threadpools": [{**pool, "filepath": Path(pool["filepath"]).name} for pool in threadpool_info()],
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2)
    print(f"Wrote {len(results)} measurements to {args.output}")
    print(f"Windows lifetime peak working set: {payload['memory']['peak_working_set_bytes']}")


if __name__ == "__main__":
    main()
