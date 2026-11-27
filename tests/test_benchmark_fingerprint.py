"""Checks for optional public-benchmark checkpoint safety."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('pandas', 'lightgbm', 'xgboost')),
                     'public benchmark dependencies are not installed')
class BenchmarkFingerprintTests(unittest.TestCase):
    def test_rerun_matches_fit_rows_and_prediction_timing_inputs(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        self.addCleanup(sys.path.pop, 0)
        import benchmark_rerun as benchmark

        # Distinct values make accidental loss or mixing of the selection rows visible.
        train = (np.array([[10.], [11.]], dtype=np.float32), np.array([0, 1]))
        selection = (np.array([[20.], [21.]], dtype=np.float32), np.array([1, 0]))
        test = (np.array([[30.], [31.]], dtype=np.float32), np.array([0, 1]))
        calls = {}

        class FakeModel:
            def __init__(self, name, **kwargs):
                self.name = name
                self.init_kwargs = kwargs
                self.fit_calls = []
                self.predict_calls = []
                calls[name] = self
                if name == 'CompactForest':
                    self.estimators_ = []

            def fit(self, *args, **kwargs):
                self.fit_calls.append((args, kwargs))
                return self

            def set_params(self, **kwargs):
                self.set_kwargs = kwargs
                return self

            def predict_proba(self, X, **kwargs):
                self.predict_calls.append((X, kwargs))
                return np.column_stack((np.full(len(X), .5), np.full(len(X), .5)))

        def classifier(name):
            return lambda **kwargs: FakeModel(name, **kwargs)

        class InlineContext:
            class Conn:
                def __init__(self, shared):
                    self.shared = shared

                def send(self, value):
                    self.shared.append(value)

                def poll(self):
                    return bool(self.shared)

                def recv(self):
                    return self.shared.pop(0)

                def close(self):
                    pass

            class InlineProcess:
                def __init__(self, target, args):
                    self.target, self.args = target, args
                    self.exitcode = None

                def start(self):
                    self.target(*self.args)
                    self.exitcode = 0

                def join(self):
                    pass

            @staticmethod
            def Pipe(duplex=False):
                shared = []
                return InlineContext.Conn(shared), InlineContext.Conn(shared)

            @staticmethod
            def Process(target, args):
                return InlineContext.InlineProcess(target, args)

        with patch.object(benchmark, 'partitions', return_value=(train, selection, test)), \
             patch.object(benchmark, 'CompactForestClassifier', classifier('CompactForest')), \
             patch.object(benchmark, 'XGBClassifier', classifier('XGBoost default')), \
             patch.object(benchmark, 'LGBMClassifier'), \
             patch.object(benchmark, 'threadpool_limits'), patch.object(benchmark, 'threadpool_info', return_value=[]), \
             patch.object(benchmark.multiprocessing, 'get_context', return_value=InlineContext()), \
             patch('joblib.effective_n_jobs', return_value=1), \
             patch.object(benchmark.forest_module, '_prediction_workers', return_value=1):
            benchmark.LGBMClassifier.side_effect = lambda **kwargs: FakeModel(
                'LightGBM compact' if kwargs.get('n_estimators') == benchmark.LIGHTGBM_SMALL['n_estimators']
                else 'LightGBM default', **kwargs)
            result = benchmark.run(np.vstack((train[0], selection[0], test[0])),
                                   np.concatenate((train[1], selection[1], test[1])),
                                   True, None, 7, 0, None, batch_rows=3,
                                   prediction_threads=(2,), timing_repeats=1)

        cf_args, cf_kwargs = calls['CompactForest'].fit_calls[0]
        self.assertIs(cf_args[0], train[0])
        np.testing.assert_array_equal(cf_args[1], train[1])
        self.assertIs(cf_kwargs['selection_set'], selection)
        expected_X = np.concatenate((train[0], selection[0]))
        expected_y = np.concatenate((train[1], selection[1]))
        for name in ('XGBoost default', 'LightGBM default', 'LightGBM compact'):
            args, kwargs = calls[name].fit_calls[0]
            np.testing.assert_array_equal(args[0], expected_X)
            np.testing.assert_array_equal(args[1], expected_y)
            self.assertEqual(kwargs, {})
            self.assertEqual(len(calls[name].fit_calls), 1)
            self.assertEqual(calls[name].init_kwargs['n_jobs'], -1)
        self.assertEqual(len(calls['CompactForest'].fit_calls), 1)
        self.assertEqual(calls['CompactForest'].init_kwargs['n_jobs'], -1)
        self.assertEqual(result['train_rows'], 2)
        self.assertEqual(result['selection_rows'], 2)
        self.assertEqual(result['test_rows'], 2)
        self.assertEqual(calls['CompactForest'].set_kwargs, {'n_jobs': 2})
        self.assertEqual(calls['XGBoost default'].set_kwargs, {'n_jobs': 2})
        batch_inputs = [call[0] for model in calls.values() for call in model.predict_calls
                        if len(call[0]) == 3]
        self.assertEqual(len(batch_inputs), 16)  # four models, one score + three warmups + one timing call
        self.assertTrue(all(batch is batch_inputs[0] for batch in batch_inputs))
        self.assertTrue(all(len(model.predict_calls) == 5 for model in calls.values()))
        for name in ('LightGBM default', 'LightGBM compact'):
            self.assertTrue(all(kwargs == {'num_threads': 2} for _, kwargs in calls[name].predict_calls))

    def test_isolated_prediction_runs_in_a_spawned_process(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        self.addCleanup(sys.path.pop, 0)
        import benchmark_rerun as benchmark
        from compact_forest import CompactForestClassifier

        X = np.array([[0.], [1.], [2.], [3.], [4.], [5.]], dtype=np.float32)
        y = np.array([0, 0, 0, 1, 1, 1])
        model = CompactForestClassifier(n_estimators=1, n_candidates=1, max_samples=6,
                                        random_state=3).fit(X, y)
        ctx = benchmark.multiprocessing.get_context('spawn')
        recv_conn, send_conn = ctx.Pipe(duplex=False)
        process = ctx.Process(target=benchmark._prediction_process,
                              args=(send_conn, model, X, X, y, True, 1, 1, False, True))
        process.start()
        send_conn.close()
        process.join()
        self.assertEqual(process.exitcode, 0)
        status, result = recv_conn.recv()
        recv_conn.close()
        self.assertEqual(status, 'ok')
        score, timings, pools, workers = result
        self.assertGreaterEqual(score, 0.)
        self.assertLessEqual(score, 1.)
        self.assertEqual(len(timings), 1)
        self.assertGreater(timings[0], 0.)
        self.assertIsInstance(pools, list)
        self.assertEqual(workers, 1)

    def test_resume_requires_the_same_fit_thread_environment(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        self.addCleanup(sys.path.pop, 0)
        import benchmark_rerun as benchmark

        name = 'example'
        inputs = [(name, np.array([[1], [2]], dtype=np.float32), np.array([0, 1]), True, None)]
        first, *remaining = benchmark.SEEDS
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'out.json'
            argv = ['benchmark_rerun.py', '--datasets', name, '--output', str(output),
                    '--prediction-threads', '8', '12', '20']
            with patch.object(sys, 'argv', argv), patch.object(benchmark, 'datasets', return_value=inputs), \
                 patch.object(benchmark, 'run') as fit, patch.dict(os.environ, {'LOKY_MAX_CPU_COUNT': '1'}):
                fit.side_effect = [{'seed': first}, InterruptedError]
                with self.assertRaises(InterruptedError):
                    benchmark.main()
                partial = output.read_bytes()

                fit.reset_mock()
                fit.side_effect = lambda *args: {'seed': args[4]}
                with patch.dict(os.environ, {'LOKY_MAX_CPU_COUNT': '4'}):
                    with self.assertRaisesRegex(ValueError, 'incompatible configuration'):
                        benchmark.main()
                fit.assert_not_called()
                self.assertEqual(output.read_bytes(), partial)

                benchmark.main()
                self.assertEqual([call.args[4] for call in fit.call_args_list], remaining)
                self.assertTrue(all(call.args[8] == [8, 12, 20] for call in fit.call_args_list))
                report = json.loads(output.read_text(encoding='utf-8'))
                self.assertEqual(report['datasets'][name]['runs'], [{'seed': seed} for seed in benchmark.SEEDS])

    def test_all_reference_inputs_are_checked_before_fitting(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        try:
            import benchmark_rerun as benchmark
            X = np.array([[1], [2]], dtype=np.float32)
            y = np.array([0, 1])
            fixture = [('first', X, y, True, None), ('second', X, y, True, None)]
            digest = benchmark.input_digest(X, y, None, None, True)
            reference = {'datasets': {'first': {'input_sha256': digest}, 'second': {'input_sha256': 'wrong'}}}
            with TemporaryDirectory() as directory:
                ref = Path(directory) / 'reference.json'
                ref.write_text(json.dumps(reference), encoding='utf-8')
                argv = ['benchmark_rerun.py', '--datasets', 'first', 'second', '--output',
                        str(Path(directory) / 'out.json'), '--reference', str(ref)]
                with patch.object(sys, 'argv', argv), patch.object(benchmark, 'datasets', return_value=iter(fixture)), \
                     patch.object(benchmark, 'run') as fit:
                    with self.assertRaisesRegex(ValueError, 'second.*fingerprint'):
                        benchmark.main()
                    fit.assert_not_called()
        finally:
            sys.path.pop(0)

    def test_current_grid_matches_benchmark(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        try:
            from compact_forest._forest import _GRID
            report = json.loads((Path(__file__).resolve().parents[1] / 'benchmark-public.json').read_text(encoding='utf-8'))
            self.assertEqual([list(setting) for setting in _GRID], report['config']['candidate_grid'])
        finally:
            sys.path.pop(0)

    def test_builtin_smoke_datasets_need_no_csv_exports(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        try:
            from benchmark_public import datasets

            names = {'Breast cancer', 'Diabetes progression'}
            self.assertEqual({item[0] for item in datasets(Path('missing-data'), names)}, names)
        finally:
            sys.path.pop(0)

    def test_same_shape_content_and_split_changes_are_detected(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        try:
            from benchmark_rerun import input_digest
            X = np.array([[1, 2], [3, 4]], dtype=np.float32)
            y = np.array([0, 1])
            groups = np.array(['a', 'b'], dtype=object)
            baseline = input_digest(X, y, groups, None, True)
            self.assertEqual(baseline, input_digest(X.copy(), y.copy(), groups.copy(), None, True))
            self.assertNotEqual(baseline, input_digest(X + 1, y, groups, None, True))
            self.assertNotEqual(baseline, input_digest(X, 1 - y, groups, None, True))
            self.assertNotEqual(baseline, input_digest(X, y, groups[::-1], None, True))
            self.assertNotEqual(baseline, input_digest(X, y, groups, 1, True))
            self.assertNotEqual(baseline, input_digest(X, y, groups, None, False))
        finally:
            sys.path.pop(0)

    def test_resume_rejects_changed_or_incomplete_checkpoints(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        try:
            from benchmark_rerun import validate_checkpoint
            shape = dict(rows=2, features=2, metric='ROC AUC')
            record = dict(**shape, input_sha256='original', runs=[{'seed': 2027}])
            validate_checkpoint('example', record, shape, 'original')
            with self.assertRaises(ValueError):
                validate_checkpoint('example', record, shape, 'changed')
            with self.assertRaises(ValueError):
                validate_checkpoint('example', {**record, 'runs': [{'seed': 3037}]}, shape, 'original')
            with self.assertRaises(ValueError):
                validate_checkpoint('example', {k: v for k, v in record.items() if k != 'input_sha256'}, shape, 'original')
            legacy = {**shape, 'runs': [{'seed': seed} for seed in (2027, 3037, 4057)]}
            with self.assertRaises(ValueError):
                validate_checkpoint('example', legacy, shape, 'original')
        finally:
            sys.path.pop(0)
