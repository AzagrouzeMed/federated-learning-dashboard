"""
Multiclass logistic regression (softmax) implemented with NumPy.

Weights are easy to average across clients (FedAvg): one matrix W and
vector b per model.
"""

from __future__ import annotations

import numpy as np

from data import NUM_CLASSES, NUM_FEATURES


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / np.sum(exp, axis=1, keepdims=True)


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((len(y), num_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


class SoftmaxLogisticModel:
    """
    Linear model: logits = X @ W.T + b, then softmax for class probabilities.

    W shape: (num_classes, num_features)
    b shape: (num_classes,)
    """

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        scale = 0.01
        self.W = rng.normal(0.0, scale, size=(NUM_CLASSES, NUM_FEATURES))
        self.b = rng.normal(0.0, scale, size=(NUM_CLASSES,))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = X @ self.W.T + self.b
        return softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Average cross-entropy (natural log)."""
        probs = self.predict_proba(X)
        n = len(y)
        logp = np.log(probs[np.arange(n), y] + 1e-15)
        return float(-np.mean(logp))

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        pred = self.predict(X)
        return float(np.mean(pred == y))

    def get_weights(self) -> dict[str, list]:
        """JSON-serializable weights."""
        return {
            "W": self.W.tolist(),
            "b": self.b.tolist(),
        }

    def set_weights(self, weights: dict[str, list]) -> None:
        self.W = np.asarray(weights["W"], dtype=np.float64)
        self.b = np.asarray(weights["b"], dtype=np.float64)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 50,
        lr: float = 0.5,
        batch_size: int | None = None,
    ) -> None:
        """Full-batch gradient descent on cross-entropy."""
        n = len(X)
        Y = one_hot(y, NUM_CLASSES)
        use_batch = batch_size if batch_size and batch_size < n else n

        for _ in range(epochs):
            idx = np.arange(n)
            np.random.shuffle(idx)
            for start in range(0, n, use_batch):
                batch = idx[start : start + use_batch]
                xb, yb = X[batch], Y[batch]
                probs = softmax(xb @ self.W.T + self.b)
                diff = (probs - yb) / len(xb)
                grad_W = diff.T @ xb
                grad_b = np.sum(diff, axis=0)
                self.W -= lr * grad_W
                self.b -= lr * grad_b
