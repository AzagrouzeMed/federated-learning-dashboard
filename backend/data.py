"""
Load the Iris dataset and split it across several simulated clients.

Each client gets a disjoint slice of the shuffled data so every example
appears on exactly one client (classic non-IID is not modeled here).
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris

NUM_FEATURES = 4
NUM_CLASSES = 3


def load_iris_data() -> tuple[np.ndarray, np.ndarray]:
    """Return X (n_samples, 4) and y (n_samples,) with labels 0, 1, 2."""
    iris = load_iris()
    X = np.asarray(iris.data, dtype=np.float64)
    y = np.asarray(iris.target, dtype=np.int64)
    return X, y


def split_among_clients(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int = 3,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Shuffle, then partition rows evenly across `num_clients` clients.

    Returns a list of (X_client, y_client) tuples.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    order = rng.permutation(n)
    Xs, ys = X[order], y[order]

    # Split indices into roughly equal chunks
    splits = np.array_split(np.arange(n), num_clients)
    clients: list[tuple[np.ndarray, np.ndarray]] = []
    for idx in splits:
        clients.append((Xs[idx], ys[idx]))
    return clients


def train_test_split_stratified(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simple stratified holdout split for reporting metrics."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for c in classes:
        loc = np.where(y == c)[0]
        rng.shuffle(loc)
        n_test = max(1, int(round(len(loc) * test_size)))
        test_idx.extend(loc[:n_test].tolist())
        train_idx.extend(loc[n_test:].tolist())
    train_idx = np.array(train_idx, dtype=int)
    test_idx = np.array(test_idx, dtype=int)
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]
