"""
Federated Learning Client for Simulated Vehicular On-Board Units (OBUs).
Loads local partition from data/processed/clients/client_{id}_train.npz,
trains an SGDClassifier locally, and exchanges parameters with the FL server.

Privacy Note:
Raw vehicular CAN logs are kept strictly on the local client device.
Only model weights (coefficients and intercepts) and sample counts are transmitted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import setup_logger

logger = setup_logger("fl_client")

# Optional Flower import with informative fallback
try:
    import flwr as fl
    FLOWER_AVAILABLE = True
except ImportError:
    FLOWER_AVAILABLE = False


def create_base_model() -> SGDClassifier:
    """
    Create a base linear classifier suitable for federated parameter aggregation.
    SGDClassifier with log_loss implements logistic regression with stochastic gradient descent.
    """
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        max_iter=1,  # Iterations controlled per round
        warm_start=True,
        random_state=config.RANDOM_STATE,
    )


def load_client_data(client_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load private training partition for specified client.
    """
    client_file = config.CLIENTS_DATA_DIR / f"client_{client_id}_train.npz"
    if not client_file.exists():
        raise FileNotFoundError(
            f"Client partition file '{client_file}' not found.\n"
            f"Please run client partitioning first:\n"
            f"  python src/partition_clients.py\n"
        )
    data = np.load(client_file)
    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.int64)
    return X, y


def get_model_parameters(model: SGDClassifier) -> List[np.ndarray]:
    """
    Extract model weights [coef_, intercept_] as numpy arrays.
    """
    if hasattr(model, "coef_"):
        return [model.coef_.copy(), model.intercept_.copy()]
    return []


def set_model_parameters(model: SGDClassifier, parameters: List[np.ndarray]) -> SGDClassifier:
    """
    Set model weights [coef_, intercept_] from server aggregation.
    """
    if len(parameters) >= 2:
        model.coef_ = np.array(parameters[0], dtype=np.float64)
        model.intercept_ = np.array(parameters[1], dtype=np.float64)
    return model


if FLOWER_AVAILABLE:
    class VehicleFlowerClient(fl.client.NumPyClient):
        """
        Flower NumPyClient implementation for Vehicular On-Board Units.
        """

        def __init__(self, client_id: int, X: np.ndarray, y: np.ndarray):
            self.client_id = client_id
            self.X = X
            self.y = y
            self.model = create_base_model()
            # Initialize classes_ attribute for partial_fit
            self.model.classes_ = np.array([0, 1], dtype=np.int64)
            # Initialize weights to zeros
            num_features = self.X.shape[1]
            self.model.coef_ = np.zeros((1, num_features), dtype=np.float64)
            self.model.intercept_ = np.zeros(1, dtype=np.float64)

        def get_parameters(self, config: Dict[str, str]) -> List[np.ndarray]:
            return get_model_parameters(self.model)

        def fit(self, parameters: List[np.ndarray], conf: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
            set_model_parameters(self.model, parameters)

            # Local training epochs using mini-batches or partial_fit
            epochs = int(conf.get("local_epochs", config.FL_LOCAL_EPOCHS))
            for _ in range(epochs):
                self.model.partial_fit(self.X, self.y, classes=np.array([0, 1]))

            y_pred = self.model.predict(self.X)
            acc = float(accuracy_score(self.y, y_pred))
            f1 = float(f1_score(self.y, y_pred, zero_division=0))

            logger.info(f"[Client {self.client_id}] Round complete. Local train Acc: {acc*100:.2f}%, F1: {f1*100:.2f}%")
            return get_model_parameters(self.model), len(self.X), {"train_accuracy": acc, "train_f1": f1}

        def evaluate(self, parameters: List[np.ndarray], conf: Dict[str, str]) -> Tuple[float, int, Dict]:
            set_model_parameters(self.model, parameters)
            y_pred = self.model.predict(self.X)
            loss = float(log_loss(self.y, self.model.predict_proba(self.X), labels=[0, 1]))
            acc = float(accuracy_score(self.y, y_pred))
            return loss, len(self.X), {"accuracy": acc}


def start_client(client_id: int, server_address: str = config.FL_SERVER_ADDRESS):
    """
    Launch Flower client connected to FL server.
    """
    if not FLOWER_AVAILABLE:
        print("\n[ERROR] Flower ('flwr') is not installed in the current environment.")
        print("Please install requirements using: pip install -r requirements.txt")
        print("Or run the integrated simulation mode using: python src/fl_server.py --simulation\n")
        sys.exit(1)

    X_train, y_train = load_client_data(client_id)
    logger.info(f"Starting Flower Client {client_id} with {len(y_train)} samples -> connecting to {server_address}")

    client = VehicleFlowerClient(client_id=client_id, X=X_train, y=y_train)
    fl.client.start_numpy_client(server_address=server_address, client=client)


def main():
    parser = argparse.ArgumentParser(description="Start IoV Federated Learning Client")
    parser.add_argument("--client-id", type=int, required=True, help="Client ID (0, 1, 2...)")
    parser.add_argument("--server", type=str, default=config.FL_SERVER_ADDRESS, help="Server address (host:port)")
    args = parser.parse_args()

    try:
        start_client(client_id=args.client_id, server_address=args.server)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
