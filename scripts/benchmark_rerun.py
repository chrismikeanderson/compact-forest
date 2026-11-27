"""Four-model public benchmark; checkpoint each matched seed.

CompactForest consumes selection rows to choose trees. Reference estimators
fit on the concatenation of training and selection rows, giving each model
the same fitting rows. All models are scored on the same untouched test
partition. Prediction budgets use warmed public API calls on one shared batch.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import traceback
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import mean_squared_error, roc_auc_score
from threadpoolctl import threadpool_info, threadpool_limits
from compact_forest import CompactForestClassifier, CompactForestRegressor
import compact_forest._forest as forest_module
from benchmark_public import datasets, partitions, SEEDS, LIGHTGBM_SMALL

NAMES = ('CompactForest', 'XGBoost default', 'LightGBM default', 'LightGBM compact')

def input_digest(X, y, groups, test_start, binary):
    """Fingerprint prepared inputs and fixed split boundary before checkpointing."""
    digest = hashlib.sha256()
    for values in (X, y, groups):
        if values is None:
            digest.update(b'none\0')
            continue
        array = np.asarray(values)
        digest.update(repr((array.shape, array.dtype.str)).encode('utf-8'))
        if array.dtype.hasobject:
            digest.update(pd.util.hash_array(array).tobytes())
        else:
            digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(repr((test_start, binary)).encode('ascii'))
    return digest.hexdigest()


def validate_checkpoint(name, record, shape, fingerprint):
    if any(record[key] != value for key, value in shape.items()):
        raise ValueError(f'Input shape or task changed for {name}')
    if [run['seed'] for run in record['runs']] != list(SEEDS[:len(record['runs'])]):
        raise ValueError(f'Unexpected checkpoint seeds for {name}')
    if record.get('input_sha256') != fingerprint:
        raise ValueError(f'Cannot reuse {name}: inputs changed or checkpoint lacks an input fingerprint; use a fresh output')


def _isolated_prediction(model, batch, test_X, test_y, binary, budget, repeats, lightgbm=False,
                         compact_forest=False):
    """Warm, score, and time one model in its own process."""
    with threadpool_limits(limits=budget):
        pools = threadpool_info()
        if any(p['num_threads'] != budget for p in pools):
            raise RuntimeError(f'Prediction thread limit failed for budget {budget}: {pools}')
        pools = [{**pool, 'filepath': Path(pool['filepath']).name} for pool in pools]
        predict = model.predict_proba if binary else model.predict
        kwargs = {'num_threads': budget} if lightgbm else {}
        predicted = predict(test_X, **kwargs)
        score = float(roc_auc_score(test_y, predicted[:, 1]) if binary else mean_squared_error(test_y, predicted) ** .5)
        for _ in range(3):
            predict(batch, **kwargs)
        timings = []
        for _ in range(repeats):
            start = perf_counter()
            predict(batch, **kwargs)
            timings.append(perf_counter() - start)
    workers = forest_module._prediction_workers(budget, len(batch)) if compact_forest else None
    return score, timings, pools, workers


def _prediction_process(send_conn, *args):
    """Run inference in a non-daemon child so joblib can start its workers."""
    try:
        send_conn.send(('ok', _isolated_prediction(*args)))
    except BaseException:
        send_conn.send(('error', traceback.format_exc()))
    finally:
        send_conn.close()


def run(X, y, binary, groups, seed, index, test_start, batch_rows=10000, prediction_threads=(1,), timing_repeats=31):
    train, selection, test = partitions(X, y, binary, groups, seed, test_start)
    forest = CompactForestClassifier if binary else CompactForestRegressor
    xgb = XGBClassifier if binary else XGBRegressor
    lgb = LGBMClassifier if binary else LGBMRegressor
    baseline_X = np.concatenate((train[0], selection[0]))
    baseline_y = np.concatenate((train[1], selection[1]))
    models = dict(zip(NAMES, [forest(random_state=seed, n_jobs=-1),
        xgb(random_state=seed, n_jobs=-1, device='cpu', verbosity=0),
        lgb(random_state=seed, n_jobs=-1, verbosity=-1),
        lgb(random_state=seed, n_jobs=-1, verbosity=-1, **LIGHTGBM_SMALL)]))
    out = {}
    for name in NAMES[index:] + NAMES[:index]:
        print(f'  fitting {name}', flush=True)
        start = perf_counter()
        # Give every estimator the same fitting rows. CompactForest keeps the
        # selection split for its prescribed tree-selection workflow.
        if name == 'CompactForest':
            models[name].fit(*train, selection_set=selection)
        else:
            models[name].fit(baseline_X, baseline_y)
        out[name] = {'fit_seconds': perf_counter() - start}
        if name == 'CompactForest':
            out[name]['selected_trees'] = [dict(depth=int(tree.get_depth()), leaves=int(tree.get_n_leaves()),
                                                 splits=int(tree.tree_.node_count - tree.tree_.n_leaves))
                                           for tree in models[name].estimators_]
    from joblib import effective_n_jobs
    ncpu = effective_n_jobs(-1)
    draw = min(200000, len(train[1]))
    worker_bytes = max(draw, len(selection[1])) * (X.dtype.itemsize * X.shape[1] + 16)
    workers = min(ncpu, 1536, max(1, (512 * 2**20) // worker_bytes))
    block = max(1, 250000 // len(selection[1]))
    score_bytes = min(block, 1536) * len(selection[1]) * 64
    out['CompactForest']['candidate_worker_limit'] = workers
    out['CompactForest']['selection_worker_limit'] = min(workers, max(1, (512 * 2**20) // score_bytes))
    batch = np.ascontiguousarray(test[0][np.random.default_rng(seed).integers(len(test[1]), size=batch_rows)])
    pools_by_budget = {}
    # Each model/budget pair gets a fresh process, so native thread pools and
    # library state cannot leak between estimators.
    ctx = multiprocessing.get_context('spawn')
    for budget in prediction_threads:
        budget_key = str(budget)
        models['XGBoost default'].set_params(n_jobs=budget)
        models['CompactForest'].set_params(n_jobs=budget)
        pools_by_budget[budget_key] = {}
        for name in NAMES:
            recv_conn, send_conn = ctx.Pipe(duplex=False)
            process = ctx.Process(target=_prediction_process, args=(send_conn, models[name], batch,
                test[0], test[1], binary, budget, timing_repeats, name.startswith('LightGBM'),
                name == 'CompactForest'))
            process.start()
            send_conn.close()
            process.join()
            if process.exitcode != 0 or not recv_conn.poll():
                recv_conn.close()
                raise RuntimeError(f'{name} inference process exited with code {process.exitcode}')
            status, payload = recv_conn.recv()
            recv_conn.close()
            if status == 'error':
                raise RuntimeError(f'{name} inference failed in child process:\n{payload}')
            score, timings, pools, workers = payload
            if 'score' not in out[name]:
                out[name]['score'] = score
            pools_by_budget[budget_key][name] = pools
            out[name].setdefault('prediction_seconds', {})[budget_key] = timings
            out[name].setdefault('million_rows_per_second', {})[budget_key] = batch_rows / 1e6 / median(timings)
            if name == 'CompactForest':
                out[name].setdefault('effective_prediction_workers', {})[budget_key] = workers
    return dict(seed=seed, train_rows=len(train[1]), selection_rows=len(selection[1]), test_rows=len(test[1]), native_pools_by_budget=pools_by_budget, models=out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('benchmark-data'))
    p.add_argument('--datasets', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference', type=Path, help='Check all prepared inputs against this complete reference before fitting.')
    p.add_argument('--batch-rows', type=int, default=10000)
    p.add_argument('--prediction-threads', nargs='+', type=int, default=[1])
    p.add_argument('--timing-repeats', type=int, default=31)
    args = p.parse_args()
    if min(args.batch_rows, args.timing_repeats, *args.prediction_threads) < 1:
        p.error('batch rows, prediction threads, and timing repeats must be positive')
    if len(set(args.prediction_threads)) != len(args.prediction_threads):
        p.error('prediction thread budgets must be unique')
    wanted = set(args.datasets)
    config = dict(seeds=list(SEEDS), batch_rows=args.batch_rows, timing_repeats=args.timing_repeats,
        requested_datasets=sorted(wanted), development_pool='train + selection',
        training_n_jobs=-1, prediction_threads=args.prediction_threads, platform=platform.platform(),
        cpu=platform.processor(), logical_cpus=os.cpu_count(),
        process_logical_cpus=getattr(os, 'process_cpu_count', os.cpu_count)(),
        python=platform.python_version(), versions={n: version(n) for n in ('numpy','scipy','scikit-learn','lightgbm','xgboost','pandas','threadpoolctl')},
        compact_lgbm=LIGHTGBM_SMALL)
    config['fit_thread_environment'] = {
        name: os.environ.get(name) for name in
        ('LOKY_MAX_CPU_COUNT', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
    }
    # Bind checkpoints to the actual implementations used, not just shapes
    # and package version labels, so resume cannot mix changed code.
    paths = {'estimator': Path(forest_module.__file__),
             'runner': Path(__file__),
             'loaders': Path(__file__).with_name('benchmark_public.py')}
    config['source_sha256'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for name, path in paths.items()}
    config['candidate_grid'] = [list(setting) for setting in forest_module._GRID]
    config['compact_forest_parameters'] = CompactForestClassifier(random_state=SEEDS[0], n_jobs=-1).get_params()
    config['compact_forest_parameters']['random_state'] = 'per split seed'
    config['inference_protocol'] = {
        'process': 'fresh spawned process per model and thread budget',
        'batch': 'float32 test rows sampled with replacement using split seed',
        'warmups': 3, 'timed_calls': args.timing_repeats,
        'classification_api': 'predict_proba', 'regression_api': 'predict',
        'preprocessing': 'input conversion and batch creation excluded',
    }
    report = json.loads(args.output.read_text()) if args.output.exists() else dict(config=config, datasets={})
    if report['config'] != config:
        raise ValueError('Existing output has incompatible configuration; use a fresh --output path.')
    inputs = [(*item, None) for item in datasets(args.data_dir, wanted)]
    missing = wanted - {item[0] for item in inputs}
    if missing:
        raise ValueError(f'Unknown or unavailable datasets: {missing}')
    if args.reference:
        reference = json.loads(args.reference.read_text(encoding='utf-8'))['datasets']
        if wanted != set(reference):
            raise ValueError('Requested datasets do not match the complete reference.')
        for name, X, y, binary, groups, test_start in inputs:
            X = np.ascontiguousarray(X, dtype=np.float32)
            if input_digest(X, y, groups, test_start, binary) != reference[name]['input_sha256']:
                raise ValueError(f'{name}: prepared input fingerprint does not match the reference.')
            print(f'{name}: prepared inputs match', flush=True)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='X does not have valid feature names, but LGBM.*')
        for name, X, y, binary, groups, test_start in inputs:
            X = np.ascontiguousarray(X, dtype=np.float32)
            fingerprint = input_digest(X, y, groups, test_start, binary)
            shape = dict(rows=len(y), features=X.shape[1], metric='ROC AUC' if binary else 'RMSE')
            record = report['datasets'].setdefault(name, dict(**shape, input_sha256=fingerprint, runs=[]))
            validate_checkpoint(name, record, shape, fingerprint)
            for i in range(len(record['runs']), len(SEEDS)):
                print(f'{name}, seed {SEEDS[i]}', flush=True)
                record['runs'].append(run(X, y, binary, groups, SEEDS[i], i, test_start, args.batch_rows, args.prediction_threads, args.timing_repeats))
                tmp = args.output.with_suffix('.tmp')
                tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
                tmp.replace(args.output)


if __name__ == '__main__':
    main()
