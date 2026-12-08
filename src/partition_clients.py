"""
Client Data Partitioning Module for Federated Learning in IoV.
Partitions the preprocessed training dataset across simulated vehicular On-Board Units (OBUs).
Test dataset remains isolated on the centralized evaluation server.

Non-IID Extension Note:
To simulate non-IID data distributions (e.g., vehicles encountering distinct attack types
such as DoS vs. Fuzzy or varying message frequencies):
- A Dirichlet distribution (Dir(alpha)) can be applied across class labels.
- Alternatively, vehicle partitions can be stratified by CAN ID clusters.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import ensure_dir, save_metrics, setup_logger

logger = setup_logger("partition_clients")


def partition_iid(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int = config.NUM_CLIENTS,
    random_state: int = config.RANDOM_STATE,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Partition dataset into `num_clients` independent and identically distributed (IID) subsets.
    Uses random permutation with fixed seed to ensure reproducibility.
    """
    rng = np.random.default_rng(random_state)
    n_samples = len(y)
    indices = rng.permutation(n_samples)

    client_splits = np.array_split(indices, num_clients)
    partitions = []

    for i, idx in enumerate(client_splits):
        client_X = X[idx]
        client_y = y[idx]
        partitions.append((client_X, client_y))
        logger.info(
            f"Client {i}: {len(client_y)} samples, "
            f"Class 0 (Normal): {np.sum(client_y == 0)}, "
            f"Class 1 (Attack): {np.sum(client_y == 1)}"
        )

    return partitions


def run_partitioning(
    num_clients: int = config.NUM_CLIENTS,
    random_state: int = config.RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Loads processed training data and creates client partitions saved to data/processed/clients/.
    """
    if not config.TRAIN_DATA_FILE.exists():
        msg = (
            f"Training data not found at '{config.TRAIN_DATA_FILE}'.\n"
            "Please run preprocessing first:\n"
            "  python src/preprocess.py\n"
        )
        logger.error(msg)
        raise FileNotFoundError(msg)

    train_data = np.load(config.TRAIN_DATA_FILE)
    X_train, y_train = train_data["X"], train_data["y"]

    logger.info(f"Loaded {len(y_train)} training records. Partitioning among {num_clients} simulated vehicles (IID)...")

    ensure_dir(config.CLIENTS_DATA_DIR)
    partitions = partition_iid(X_train, y_train, num_clients=num_clients, random_state=random_state)

    partition_summary: Dict[str, Any] = {
        "num_clients": num_clients,
        "partition_type": "IID",
        "random_state": random_state,
        "total_samples": int(len(y_train)),
        "clients": {},
    }

    for client_id, (X_c, y_c) in enumerate(partitions):
        client_filename = config.CLIENTS_DATA_DIR / f"client_{client_id}_train.npz"
        np.savez_compressed(client_filename, X=X_c, y=y_c)

        unique_cls, counts = np.unique(y_c, return_counts=True)
        class_dist = {int(k): int(v) for k, v in zip(unique_cls, counts)}

        partition_summary["clients"][f"client_{client_id}"] = {
            "samples": int(len(y_c)),
            "file": str(client_filename.name),
            "class_distribution": class_dist,
        }

    summary_file = config.CLIENTS_DATA_DIR / "partition_summary.json"
    save_metrics(partition_summary, summary_file)
    logger.info(f"Client partitions successfully saved to '{config.CLIENTS_DATA_DIR}'")
    return partition_summary


def main():
    parser = argparse.ArgumentParser(description="Partition training data for simulated FL vehicle clients")
    parser.add_argument("--num-clients", type=int, default=config.NUM_CLIENTS, help="Number of simulated vehicle clients")
    parser.add_argument("--random-state", type=int, default=config.RANDOM_STATE, help="Random seed")
    args = parser.parse_args()

    try:
        run_partitioning(num_clients=args.num_clients, random_state=args.random_state)
    except FileNotFoundError:
        sys.exit(1)


if __name__ == "__main__":
    main()
