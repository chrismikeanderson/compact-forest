"""Prepare public inputs, run all benchmark seeds, and compare held-out scores."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import venv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmark-data' / 'reproduction'
DOWNLOADS = ROOT / 'benchmark-data' / 'public-downloads'
REFERENCE = ROOT / 'benchmark-public.json'
DATASETS = ('Breast cancer', 'Digits parity', 'Pima diabetes', 'Diabetes progression',
            'Dutch school scores', 'Diamond price', 'Poker hand', 'Computer performance', 'Glass window type')
PINS = ('numpy==2.5.5', 'scipy==1.18.1', 'scikit-learn==1.9.1', 'lightgbm==4.7.0',
        'xgboost==3.4.1', 'pandas==3.1.1', 'threadpoolctl==3.8.0')
SOURCES = {
    'MASS_7.3-61.tar.gz': 'https://cran.r-project.org/src/contrib/Archive/MASS/MASS_7.3-61.tar.gz',
    'ggplot2_3.5.1.tar.gz': 'https://cran.r-project.org/src/contrib/Archive/ggplot2/ggplot2_3.5.1.tar.gz',
    'poker+hand.zip': 'https://archive.ics.uci.edu/static/public/158/poker+hand.zip',
}
POKER_SHA256 = 'c18333f541b344effb8f446c30f398634d1d045e7b991f3c3399e69af940c4c9'


def verify_quality(reference_path, reproduced_path, atol=1e-8):
    """Verify every dataset, split, and model score against the published run."""
    if not math.isfinite(atol) or atol < 0:
        raise ValueError('atol must be finite and nonnegative')
    reference, reproduced = (json.loads(path.read_text(encoding='utf-8'))
                             for path in (reference_path, reproduced_path))
    if set(reference['datasets']) != set(reproduced['datasets']):
        raise ValueError('Dataset sets differ')
    if reference['config']['seeds'] != reproduced['config']['seeds']:
        raise ValueError('Configured seeds differ')
    for name, expected in reference['datasets'].items():
        actual = reproduced['datasets'][name]
        for key in ('rows', 'features', 'metric', 'input_sha256'):
            if expected.get(key) is None or expected.get(key) != actual.get(key):
                raise ValueError(f'{name}: {key} missing or differs')
        if len(expected['runs']) != len(reference['config']['seeds']) or len(actual['runs']) != len(expected['runs']):
            raise ValueError(f'{name}: incomplete seed results')
        for i, (a, b) in enumerate(zip(expected['runs'], actual['runs'])):
            for key in ('seed', 'train_rows', 'selection_rows', 'test_rows'):
                if a[key] != b[key] or (key == 'seed' and a[key] != reference['config']['seeds'][i]):
                    raise ValueError(f'{name}: split {key} differs')
            if set(a['models']) != set(b['models']):
                raise ValueError(f'{name}: model sets differ')
            for model in a['models']:
                x, y = a['models'][model]['score'], b['models'][model]['score']
                if not (math.isfinite(x) and math.isfinite(y) and abs(x-y) <= atol):
                    raise ValueError(f'{name}, seed {a["seed"]}, {model}: {x} vs {y}')
        print(f'{name}: all matched split scores agree within {atol:g}', flush=True)


def download(name):
    path = DOWNLOADS / name
    if not path.is_file():
        print(f'Downloading {name}', flush=True)
        tmp = path.with_name(path.name + '.part')
        try:
            urllib.request.urlretrieve(SOURCES[name], tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def find_rscript():
    found = shutil.which('Rscript')
    if found:
        return found
    candidate = Path('C:/Program Files/R/R-4.4.2/bin/Rscript.exe')
    if sys.platform == 'win32' and candidate.is_file():
        return str(candidate)
    raise SystemExit('Install R 4.4.2 and put Rscript on PATH, or pass --rscript PATH.')


def prepare(rscript):
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    source = DATA / 'source-rda'
    source.mkdir(exist_ok=True)
    for archive, prefix, names in (
        ('MASS_7.3-61.tar.gz', 'MASS', ('Pima.tr', 'Pima.te', 'nlschools', 'cpus', 'fgl')),
        ('ggplot2_3.5.1.tar.gz', 'ggplot2', ('diamonds',)),
    ):
        with tarfile.open(download(archive), 'r:gz') as tar:
            for name in names:
                member = tar.getmember(f'{prefix}/data/{name}.rda')
                with tar.extractfile(member) as inp, (source / f'{name}.rda').open('wb') as out:
                    shutil.copyfileobj(inp, out)
    poker = download('poker+hand.zip')
    if hashlib.sha256(poker.read_bytes()).hexdigest() != POKER_SHA256:
        raise SystemExit('Poker archive checksum mismatch. Remove the cached archive and retry.')
    shutil.copyfile(poker, DATA / 'poker+hand.zip')
    subprocess.run([str(rscript), str(ROOT / 'scripts/prepare_benchmark_data.R'), str(source), str(DATA)],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rscript', help='Path to Rscript 4.4.2 if it is not on PATH.')
    parser.add_argument('--current-python', action='store_true', help='Use the current environment; skip installing dependencies.')
    parser.add_argument('--prepare-only', action='store_true', help='Prepare inputs but do not fit models.')
    parser.add_argument('--output', type=Path, help='Checkpoint path (default: benchmark-data/reproduction/benchmark-reproduced.json).')
    args = parser.parse_args()
    if sys.version_info[:3] != (3, 12, 10):
        raise SystemExit('Run this command using Python 3.12.10, the recorded Python version.')
    rscript = args.rscript or find_rscript()
    if not REFERENCE.is_file():
        raise SystemExit(f'Missing reference result file: {REFERENCE.name}')
    prepare(rscript)
    if args.prepare_only:
        print(f'Prepared inputs in {DATA}')
        return
    output = (args.output or DATA / 'benchmark-reproduced.json').resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        print(f'Continuing or checking existing checkpoint: {output}', flush=True)
    python = Path(sys.executable)
    if not args.current_python:
        env_dir = ROOT / '.venv-benchmark'
        if not env_dir.exists():
            venv.create(env_dir, with_pip=True)
        python = env_dir / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        subprocess.run([str(python), '-m', 'pip', 'install', '-e', str(ROOT), *PINS], cwd=ROOT, check=True)
    print('Running all datasets with seeds 2027, 3037 and 4057. Poker can take several minutes.', flush=True)
    env = os.environ.copy()
    if args.current_python:
        env['PYTHONPATH'] = str(ROOT / 'src')
    subprocess.run([str(python), str(ROOT / 'scripts/benchmark_rerun.py'), '--data-dir', str(DATA),
                    '--datasets', *DATASETS, '--output', str(output), '--reference', str(REFERENCE)],
                   cwd=ROOT, env=env, check=True)
    verify_quality(REFERENCE, output)
    print(f'Per-seed scores match. Results: {output}')


if __name__ == '__main__':
    main()
