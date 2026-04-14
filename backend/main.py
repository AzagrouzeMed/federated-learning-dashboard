"""
FastAPI server: simulated federated learning on Iris with FedAvg.
"""

from __future__ import annotations

import copy
import logging
import time
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from data import load_iris_data, split_among_clients, train_test_split_stratified
from federated import federated_average, run_federated_training_round
from model import SoftmaxLogisticModel

NUM_CLIENTS = 3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("federated_api")

app = FastAPI(
    title="Federated Learning Demo",
    description="Iris + softmax logistic regression + FedAvg (educational).",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrainRequest(BaseModel):
    epochs: int = Field(default=80, ge=1, le=500, description="Local epochs per client per round")
    lr: float = Field(default=0.45, gt=0, le=5, description="Learning rate for local SGD")
    federated_rounds: int = Field(
        default=10,
        ge=1,
        le=500,
        description="Number of federated (FedAvg) rounds to run in this request",
    )
    delay_ms: float = Field(
        default=0.0,
        ge=0,
        le=60_000,
        description="Optional pause between federated rounds (for demos / auto mode)",
    )


class ClientWeightsPayload(BaseModel):
    """One client's serialized weights."""

    W: list[list[float]]
    b: list[float]


class AggregateRequest(BaseModel):
    """
    Optional list of client weights.

    If omitted, the server averages the weights from the last `/train` call.
    """

    client_weights: list[ClientWeightsPayload] | None = None


class AppState:
    """In-memory state for the demo (resets when the server restarts)."""

    def __init__(self) -> None:
        self.global_model = SoftmaxLogisticModel(seed=42)
        self.global_weights: dict[str, list] | None = None
        self.last_client_weights: list[dict[str, list]] = []
        self.last_client_details: list[dict[str, Any]] = []
        self.metrics: dict[str, float] = {"accuracy": 0.0, "loss": 0.0}
        self.accuracy_history: list[float] = []
        self.loss_history: list[float] = []
        self.X_train, self.y_train, self.X_test, self.y_test = self._prepare_data()

    @staticmethod
    def _prepare_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X, y = load_iris_data()
        return train_test_split_stratified(X, y, test_size=0.2, seed=42)

    def clients_data(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return split_among_clients(self.X_train, self.y_train, NUM_CLIENTS, seed=42)

    def sync_model_from_weights(self) -> None:
        if self.global_weights is None:
            return
        self.global_model.set_weights(self.global_weights)

    def evaluate_global(self) -> None:
        self.sync_model_from_weights()
        acc = self.global_model.accuracy(self.X_test, self.y_test)
        loss = self.global_model.loss(self.X_test, self.y_test)
        self.metrics = {"accuracy": acc, "loss": loss}

    def metrics_payload(self) -> dict[str, Any]:
        """Shape expected by GET /metrics."""
        rounds = len(self.accuracy_history)
        return {
            "accuracy": list(self.accuracy_history),
            "loss": list(self.loss_history),
            "rounds": rounds,
        }

    def reset(self) -> None:
        self.global_model = SoftmaxLogisticModel(seed=42)
        self.global_weights = None
        self.last_client_weights = []
        self.last_client_details = []
        self.metrics = {"accuracy": 0.0, "loss": 0.0}
        self.accuracy_history = []
        self.loss_history = []


state = AppState()


@app.post("/train")
def train(req: TrainRequest) -> dict[str, Any]:
    """
    Run multiple federated rounds: each round trains all clients and applies FedAvg.
    """
    clients = state.clients_data()
    total_rounds = req.federated_rounds

    for r in range(1, total_rounds + 1):
        new_w, client_weights, details = run_federated_training_round(
            clients,
            state.global_weights,
            epochs=req.epochs,
            lr=req.lr,
        )
        state.global_weights = new_w
        state.last_client_weights = [copy.deepcopy(w) for w in client_weights]
        state.last_client_details = details
        state.sync_model_from_weights()
        state.evaluate_global()

        acc = float(state.metrics["accuracy"])
        loss = float(state.metrics["loss"])
        state.accuracy_history.append(acc)
        state.loss_history.append(loss)

        logger.info(
            "Federated round %d/%d complete | accuracy=%.4f loss=%.4f | clients=%d",
            r,
            total_rounds,
            acc,
            loss,
            NUM_CLIENTS,
        )

        if req.delay_ms > 0 and r < total_rounds:
            time.sleep(req.delay_ms / 1000.0)

    hist = state.metrics_payload()
    return {
        "message": f"Completed {total_rounds} federated round(s) (FedAvg).",
        "federated_rounds_run": total_rounds,
        "num_clients": NUM_CLIENTS,
        "metrics": {
            "accuracy": state.metrics["accuracy"],
            "loss": state.metrics["loss"],
        },
        "history": hist,
        "clients_last_round": state.last_client_details,
    }


@app.post("/reset")
def reset_training() -> dict[str, Any]:
    """Clear model weights and metrics history (new training session)."""
    state.reset()
    logger.info("Training state reset via POST /reset")
    return {
        "message": "Training state reset. Metrics history cleared.",
        "metrics": state.metrics_payload(),
    }


@app.post("/aggregate")
def aggregate(req: AggregateRequest) -> dict[str, Any]:
    """
    Average client weights (FedAvg) without running another local training step.

    Send `client_weights` in the body, or omit it to reuse weights from the
    last `/train` call.
    """
    if req.client_weights is not None:
        if len(req.client_weights) < 1:
            raise HTTPException(status_code=400, detail="client_weights must be non-empty.")
        weights_list = [{"W": cw.W, "b": cw.b} for cw in req.client_weights]
    else:
        if not state.last_client_weights:
            raise HTTPException(
                status_code=400,
                detail="No stored client weights yet. Run POST /train first, or send client_weights.",
            )
        weights_list = state.last_client_weights

    state.global_weights = federated_average(weights_list)
    state.sync_model_from_weights()
    state.evaluate_global()

    return {
        "message": "Aggregated client weights into the global model.",
        "num_clients_averaged": len(weights_list),
        "metrics": {
            "accuracy": state.metrics["accuracy"],
            "loss": state.metrics["loss"],
        },
    }


@app.get("/global-model")
def global_model() -> dict[str, Any]:
    """Return the current global model weights (and basic shape info)."""
    if state.global_weights is None:
        return {
            "trained": False,
            "weights": None,
            "note": "Run POST /train to fit a global model.",
        }
    w = state.global_weights
    return {
        "trained": True,
        "weights": w,
        "shapes": {
            "W": [len(w["W"]), len(w["W"][0])] if w["W"] else [],
            "b": len(w["b"]),
        },
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """
    Full metrics history: accuracy and loss per completed federated round,
    plus total round count.
    """
    return state.metrics_payload()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
