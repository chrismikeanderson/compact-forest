"""Print concise quality, fit, and prediction-throughput tables."""
import argparse
import json
from statistics import mean, median

MODELS = ('CompactForest', 'XGBoost default', 'LightGBM default', 'LightGBM compact')


def summarize(report):
    """Return per-dataset model medians and CompactForest comparison values."""
    seeds = report['config']['seeds']
    budgets = report['config']['prediction_threads']
    if not budgets or len(set(budgets)) != len(budgets):
        raise ValueError('Configured prediction thread budgets must be nonempty and unique')
    requested = report['config'].get('requested_datasets')
    if requested is not None and set(requested) != set(report['datasets']):
        raise ValueError('Checkpoint datasets differ from the requested datasets')
    output = {}
    incomplete = []
    for dataset, record in report['datasets'].items():
        runs = record['runs']
        if [run['seed'] for run in runs] != seeds:
            incomplete.append(dataset)
            continue
        values = {}
        for name in MODELS:
            models = [run['models'][name] for run in runs]
            values[name] = {
                'score': mean(item['score'] for item in models),
                'fit': median(item['fit_seconds'] for item in models),
                'throughput': {
                    budget: median(item['million_rows_per_second'][str(budget)] for item in models)
                    for budget in budgets
                },
            }
        output[dataset] = (record, values)
    if incomplete:
        raise ValueError('Incomplete or unexpected seed results for ' + ', '.join(incomplete))
    return budgets, output


def render(report):
    budgets, results = summarize(report)
    columns = ['Dataset (rows)', 'Model', 'Quality', 'Fit, s'] + [f'{n} threads, M rows/s' for n in budgets]
    print('| ' + ' | '.join(columns) + ' |')
    print('| ' + ' | '.join(['---'] * 2 + ['---:'] * (len(columns) - 2)) + ' |')
    for dataset, (record, models) in results.items():
        for name in MODELS:
            value = models[name]
            cells = [f"{dataset} ({record['rows']:,})", name,
                     f"{value['score']:.4f} {record['metric']}", f"{value['fit']:.3f}"]
            cells.extend(f"{value['throughput'][budget]:.3f}" for budget in budgets)
            print('| ' + ' | '.join(cells) + ' |')

    compact = 'LightGBM compact'
    comparison_headers = ['Dataset', 'Quality difference (CompactForest - compact LightGBM)',
                          'Fit ratio (CompactForest / compact LightGBM)'] + [
                              f'{budget}-thread throughput ratio' for budget in budgets]
    print('\n| ' + ' | '.join(comparison_headers) + ' |')
    print('| ' + ' | '.join(['---'] + ['---:'] * (len(comparison_headers) - 1)) + ' |')
    for dataset, (record, models) in results.items():
        forest, baseline = models['CompactForest'], models[compact]
        delta = forest['score'] - baseline['score']
        quality = f'{delta * 100:+.2f} pp AUC' if record['metric'] == 'ROC AUC' else f'{delta:+.2f} RMSE'
        ratios = [f"{forest['throughput'][budget] / baseline['throughput'][budget]:.2f}x" for budget in budgets]
        print('| ' + ' | '.join([dataset, quality, f"{forest['fit'] / baseline['fit']:.2f}x", *ratios]) + ' |')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', help='Completed benchmark JSON checkpoint')
    args = parser.parse_args()
    with open(args.checkpoint, encoding='utf-8') as checkpoint:
        report = json.load(checkpoint)
    try:
        render(report)
    except (KeyError, ValueError) as error:
        raise SystemExit(f'Cannot summarize checkpoint: {error}') from error


if __name__ == '__main__':
    main()
