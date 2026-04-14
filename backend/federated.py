"""
Federated Averaging (FedAvg): average model weights from multiple clients.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from model import SoftmaxLogisticModel


def federated_average(weight_dicts: list[dict[str, list]]) -> dict[str, list]:
    """
    Average client weight dictionaries (keys 'W' and 'b').

    Each entry must have the same shapes.
    """
    if not weight_dicts:
        raise ValueError("Need at least one client weight dict to average.")

    W_stack = np.stack([np.asarray(w["W"], dtype=np.float64) for w in weight_dicts], axis=0)
    b_stack = np.stack([np.asarray(w["b"], dtype=np.float64) for w in weight_dicts], axis=0)
    W_mean = np.mean(W_stack, axis=0)
    b_mean = np.mean(b_stack, axis=0)
    return {"W": W_mean.tolist(), "b": b_mean.tolist()}


def train_client_local(
    global_weights: dict[str, list] | None,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int,
    lr: float,
    seed: int,
) -> dict[str, list]:
    """
    Train one client starting from a copy of the global weights (if any).

    Returns that client's weight dict after local training.
    """
    model = SoftmaxLogisticModel(seed=seed)
    if global_weights is not None:
        model.set_weights(copy.deepcopy(global_weights))
    model.fit(X, y, epochs=epochs, lr=lr)
    return model.get_weights()


def run_federated_training_round(
    clients_data: list[tuple[np.ndarray, np.ndarray]],
    global_weights: dict[str, list] | None,
    epochs: int,
    lr: float,
) -> tuple[dict[str, list], list[dict[str, list]], list[dict[str, Any]]]:
    """
    Train each client locally, then FedAvg.

    Returns (new_global_weights, client_weights, per_client_info).
    """
    client_weights: list[dict[str, list]] = []
    details: list[dict[str, Any]] = []
    for i, (X_i, y_i) in enumerate(clients_data):
        w = train_client_local(
            global_weights,
            X_i,
            y_i,
            epochs=epochs,
            lr=lr,
            seed=100 + i,
        )
        client_weights.append(w)
        local = SoftmaxLogisticModel(seed=0)
        local.set_weights(w)
        details.append(
            {
                "client_id": i,
                "n_samples": int(len(X_i)),
                "local_accuracy": local.accuracy(X_i, y_i),
                "local_loss": local.loss(X_i, y_i),
            }
        )

    new_global = federated_average(client_weights)
    return new_global, client_weights, details
