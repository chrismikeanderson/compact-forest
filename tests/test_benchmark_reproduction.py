"""Checks that benchmark reproduction rejects incorrect data and scores."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class BenchmarkOutputTests(unittest.TestCase):
    def test_scaling_requires_a_new_output_before_running(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        self.addCleanup(sys.path.pop, 0)
        import benchmark_scaling

        with TemporaryDirectory() as directory:
            existing = Path(directory) / 'scaling.json'
            existing.write_bytes(b'historical evidence')
            for args in ([], ['--output', str(existing)]):
                with self.subTest(args=args), patch.object(sys, 'argv', ['benchmark_scaling.py', *args]), \
                     patch.object(benchmark_scaling, 'threadpool_limits',
                                  side_effect=AssertionError('benchmark should not start')) as timing:
                    with self.assertRaises(SystemExit) as error:
                        benchmark_scaling.main()
                    self.assertEqual(error.exception.code, 2)
                    timing.assert_not_called()
            self.assertEqual(existing.read_bytes(), b'historical evidence')

    def test_summary_rejects_an_incomplete_dataset(self):
        root = Path(__file__).resolve().parents[1]
        script = root / 'scripts' / 'summarize_rerun.py'
        report = json.loads((root / 'benchmark-public.json').read_text(encoding='utf-8'))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'partial.json'
            for missing_dataset, message in ((False, 'Poker hand'), (True, 'requested datasets')):
                with self.subTest(missing_dataset=missing_dataset):
                    incomplete = copy.deepcopy(report)
                    if missing_dataset:
                        incomplete['datasets'].pop('Poker hand')
                    else:
                        incomplete['datasets']['Poker hand']['runs'].pop()
                    path.write_text(json.dumps(incomplete), encoding='utf-8')
                    result = subprocess.run([sys.executable, str(script), str(path)], capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertEqual(result.stdout, '')


class ReproductionTests(unittest.TestCase):
    def test_driver_checks_reference_and_verifies_scores(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        self.addCleanup(sys.path.pop, 0)
        import reproduce_public as reproduction
        reference = Path(__file__).resolve().parents[1] / 'benchmark-public.json'
        self.assertEqual(reproduction.REFERENCE, reference)
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / 'benchmark-reproduced.json').write_bytes(reference.read_bytes())
            with patch.object(reproduction, 'DATA', root), \
                 patch.object(reproduction, 'prepare'), patch.object(reproduction.subprocess, 'run') as run, \
                 patch.object(sys, 'version_info', (3, 12, 10)), \
                 patch.object(sys, 'argv', ['reproduce_public.py', '--current-python', '--rscript', 'Rscript']):
                reproduction.main()
            self.assertEqual(run.call_count, 1)
            command = run.call_args.args[0]
            self.assertIn('--reference', command)
            self.assertIn(str(reference), command)
            self.assertEqual(Path(command[command.index('--output') + 1]), root / 'benchmark-reproduced.json')

    def test_driver_can_choose_a_fresh_output(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        self.addCleanup(sys.path.pop, 0)
        import reproduce_public as reproduction

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = reproduction.REFERENCE.read_bytes()
            legacy = root / 'benchmark-reproduced.json'
            legacy.write_bytes(b'old checkpoint')
            fresh = root / 'new' / 'result.json'

            def run_benchmark(command, **kwargs):
                output = Path(command[command.index('--output') + 1])
                self.assertEqual(output, fresh)
                output.write_bytes(reference)

            argv = ['reproduce_public.py', '--current-python', '--rscript', 'Rscript', '--output', str(fresh)]
            with patch.object(reproduction, 'DATA', root), patch.object(reproduction, 'prepare'), \
                 patch.object(reproduction.subprocess, 'run', side_effect=run_benchmark) as run, \
                 patch.object(sys, 'version_info', (3, 12, 10)), patch.object(sys, 'argv', argv):
                reproduction.main()
            run.assert_called_once()
            self.assertEqual(legacy.read_bytes(), b'old checkpoint')

    def test_quality_check_accepts_matching_scores_and_rejects_changes(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        self.addCleanup(sys.path.pop, 0)
        from reproduce_public import verify_quality
        sample = {'config': {'seeds': [7]}, 'datasets': {'example': {
            'rows': 10, 'features': 2, 'metric': 'ROC AUC', 'input_sha256': 'abc',
            'runs': [{'seed': 7, 'train_rows': 6, 'selection_rows': 2, 'test_rows': 2,
                      'models': {'model': {'score': .75}}}]}}}
        with TemporaryDirectory() as temp:
            first, second = (Path(temp) / 'a.json', Path(temp) / 'b.json')
            first.write_text(json.dumps(sample), encoding='utf-8')
            second.write_text(json.dumps(sample), encoding='utf-8')
            verify_quality(first, second)
            for invalid in (-1, float('nan'), float('inf')):
                with self.subTest(atol=invalid), self.assertRaises(ValueError):
                    verify_quality(first, second, atol=invalid)
            for field in ('score', 'fingerprint', 'seed'):
                changed = copy.deepcopy(sample)
                record = changed['datasets']['example']
                if field == 'score':
                    record['runs'][0]['models']['model']['score'] += .01
                elif field == 'fingerprint':
                    record['input_sha256'] = 'different'
                else:
                    record['runs'][0]['seed'] = 8
                second.write_text(json.dumps(changed), encoding='utf-8')
                with self.subTest(field=field), self.assertRaises(ValueError):
                    verify_quality(first, second)

    def test_summary_uses_medians_and_all_configured_budgets(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        self.addCleanup(sys.path.pop, 0)
        from summarize_rerun import render
        import io
        from contextlib import redirect_stdout

        model_names = ('CompactForest', 'XGBoost default', 'LightGBM default', 'LightGBM compact')
        runs = []
        for seed, forest_speed, light_speed, forest_fit, light_fit in (
                (7, 2, 1, 8, 4), (8, 4, 2, 10, 5), (9, 6, 3, 12, 6)):
            models = {}
            for name in model_names:
                speed = forest_speed if name == 'CompactForest' else light_speed if name == 'LightGBM compact' else 1
                fit = forest_fit if name == 'CompactForest' else light_fit if name == 'LightGBM compact' else 2
                models[name] = {'score': .8 if name == 'CompactForest' else .75,
                                'fit_seconds': fit,
                                'million_rows_per_second': {'8': speed, '12': speed * 2}}
            runs.append({'seed': seed, 'models': models})
        report = {'config': {'seeds': [7, 8, 9], 'prediction_threads': [8, 12]},
                  'datasets': {'Example': {'rows': 100, 'metric': 'ROC AUC', 'runs': runs}}}
        output = io.StringIO()
        with redirect_stdout(output):
            render(report)
        text = output.getvalue()
        self.assertIn('Example (100) | CompactForest | 0.8000 ROC AUC | 10.000 | 4.000 | 8.000', text)
        self.assertIn('Example | +5.00 pp AUC | 2.00x | 2.00x | 2.00x', text)
