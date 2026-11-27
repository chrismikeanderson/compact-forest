"""Public benchmark dataset loaders and matched partition rules."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SEEDS = (2027, 3037, 4057)
LIGHTGBM_SMALL = dict(n_estimators=32, max_depth=3, num_leaves=8, learning_rate=.2)


def datasets(data_dir, names=None):
    if names is None or "Breast cancer" in names:
        X, y = load_breast_cancer(return_X_y=True)
        yield "Breast cancer", X, y, True, None
    if names is None or "Digits parity" in names:
        X, y = load_digits(return_X_y=True)
        yield "Digits parity", X, y % 2, True, None
    if names is None or "Pima diabetes" in names:
        pima = pd.read_csv(data_dir / "pima.csv")
        y = pima.pop("type").eq("Yes").to_numpy()
        yield "Pima diabetes", pima.to_numpy(), y, True, None
    if names is None or "Diabetes progression" in names:
        X, y = load_diabetes(return_X_y=True, scaled=False)
        yield "Diabetes progression", X, y, False, None
    if names is None or "Dutch school scores" in names:
        schools = pd.read_csv(data_dir / "schools.csv")
        groups, y = schools.pop("class").to_numpy(), schools.pop("lang").to_numpy()
        yield "Dutch school scores", schools.to_numpy(), y, False, groups
    if names is None or "Diamond price" in names:
        diamonds = pd.read_csv(data_dir / "diamonds.csv")
        y = diamonds.pop("price").to_numpy()
        orders = {"cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
                  "color": list("JIHGFED"),
                  "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]}
        for column, levels in orders.items():
            diamonds[column] = diamonds[column].map({level: i for i, level in enumerate(levels)})
        X = diamonds.to_numpy(dtype=np.float32)
        _, groups = np.unique(X, axis=0, return_inverse=True)
        yield "Diamond price", X, y, False, groups.reshape(-1)
    if names is None or "Poker hand" in names:
        with ZipFile(data_dir / "poker+hand.zip") as archive:
            with archive.open("poker-hand-testing.data") as source:
                data = pd.read_csv(source, header=None, dtype=np.uint8).to_numpy()
        X = data[:, :-1]
        cards = np.sort((X[:, ::2] - 1) * 13 + X[:, 1::2] - 1, axis=1)
        groups = cards.astype(np.int64) @ (64 ** np.arange(5, dtype=np.int64))
        yield "Poker hand", X, data[:, -1] > 0, True, groups
    if names is None or "Computer performance" in names:
        data = pd.read_csv(data_dir / "cpu.csv")
        X = data[['syct', 'mmin', 'mmax', 'cach', 'chmin', 'chmax']].to_numpy()
        yield "Computer performance", X, data['perf'].to_numpy(), False, None
    if names is None or "Glass window type" in names:
        data = pd.read_csv(data_dir / "glass.csv")
        y = data.pop('type').eq('WinF').to_numpy()
        yield "Glass window type", data.to_numpy(), y, True, None


def partitions(X, y, binary, groups, seed, test_start=None):
    rows = np.arange(len(y))
    if test_start is not None or groups is None:
        if test_start is None:
            pool, test = train_test_split(rows, test_size=.2, random_state=seed, stratify=y if binary else None)
        else:
            pool, test = rows[:test_start], rows[test_start:]
        train, selection = train_test_split(pool, test_size=.2, random_state=seed,
                                             stratify=y[pool] if binary else None)
    else:
        split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
        pool, test = next(split.split(rows, groups=groups))
        train, selection = (pool[idx] for idx in next(split.split(pool, groups=groups[pool])))
    return tuple((X[idx], y[idx]) for idx in (train, selection, test))


