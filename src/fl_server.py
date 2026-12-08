"""
Federated Learning Server Module.
Coordinates federated aggregation (FedAvg) across vehicular clients,
evaluates the aggregated global model on the isolated held-out test set,
and exports the finalized model artifact.

Supports:
1. Networked Flower server (waiting for clients connecting via gRPC)
2. Local simulation mode (executing exact FedAvg directly across client partitions)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.fl_client import (
    create_base_model,
    get_model_parameters,
    load_client_data,
    set_model_parameters,
)
from src.utils import ensure_dir, save_metrics, save_model, setup_logger

logger = setup_logger("fl_server")

try:
    import flwr as fl
    from flwr.common import Parameters, Scalar, ndarrays_to_parameters, parameters_to_ndarrays
    from flwr.server.strategy import FedAvg

    FLOWER_AVAILABLE = True
except ImportError:
    FLOWER_AVAILABLE = False


def load_server_test_data() -> Tuple[np.ndarray, np.ndarray]:
    """
    Load the isolated held-out test dataset stored on the server.
    Ensures float64 dtype for SGD compatibility.
    """
    if not config.TEST_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Test data not found at '{config.TEST_DATA_FILE}'.\n"
            "Please run preprocessing first:\n"
            "  python src/preprocess.py\n"
        )
    test_data = np.load(config.TEST_DATA_FILE)
    X = np.asarray(test_data["X"], dtype=np.float64)
    y = np.asarray(test_data["y"], dtype=np.int64)
    return X, y


def evaluate_global_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluate global model performance on the held-out test partition.
    Includes Accuracy, Precision, Recall, F1, ROC-AUC, and per-class breakdowns.
    """
    import time
    from sklearn.metrics import roc_auc_score

    t0 = time.time()
    y_pred = model.predict(X_test)
    eval_duration = round(time.time() - t0, 3)

    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except Exception:
            y_proba = None
    elif hasattr(model, "decision_function"):
        try:
            y_proba = model.decision_function(X_test)
        except Exception:
            y_proba = None

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    roc_auc = float(roc_auc_score(y_test, y_proba)) if y_proba is not None and len(np.unique(y_test)) > 1 else None

    # Per-class metrics
    # Class 0: Normal, Class 1: Attack
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]

    prec_0 = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    rec_0 = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1_0 = float(2 * prec_0 * rec_0 / (prec_0 + rec_0)) if (prec_0 + rec_0) > 0 else 0.0

    prec_1 = float(prec)
    rec_1 = float(rec)
    f1_1 = float(f1)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "eval_duration_seconds": eval_duration,
        "per_class_performance": {
            "class_0_normal": {
                "precision": round(prec_0, 4),
                "recall": round(rec_0, 4),
                "f1_score": round(f1_0, 4),
                "support": int(tn + fp),
            },
            "class_1_attack": {
                "precision": round(prec_1, 4),
                "recall": round(rec_1, 4),
                "f1_score": round(f1_1, 4),
                "support": int(fn + tp),
            },
        },
    }


def aggregate_fedavg(
    client_results: List[Tuple[List[np.ndarray], int]]
) -> List[np.ndarray]:
    """
    Exact Federated Averaging (FedAvg) implementation:
    Computes a weighted average of client weights based on sample sizes.
    """
    total_samples = sum(num_samples for _, num_samples in client_results)
    if total_samples == 0:
        raise ValueError("Total client samples cannot be zero during FedAvg aggregation.")

    num_params = len(client_results[0][0])
    aggregated = []

    for param_idx in range(num_params):
        weighted_sum = np.zeros_like(client_results[0][0][param_idx], dtype=np.float64)
        for params, num_samples in client_results:
            weighted_sum += params[param_idx] * (num_samples / total_samples)
        aggregated.append(weighted_sum)

    return aggregated


def run_local_simulation(
    num_rounds: int = config.FL_ROUNDS,
    num_clients: int = config.NUM_CLIENTS,
    local_epochs: int = config.FL_LOCAL_EPOCHS,
) -> Dict[str, Any]:
    """
    Run an in-process Federated Learning simulation using exact FedAvg.
    Tracks parameter convergence, client participation, training times, and test metrics.
    """
    import time

    t_sim_start = time.time()
    logger.info(f"Starting Local FL Simulation: {num_rounds} rounds, {num_clients} clients, {local_epochs} local epochs")

    X_test, y_test = load_server_test_data()

    clients_data = []
    for cid in range(num_clients):
        X_c, y_c = load_client_data(cid)
        clients_data.append((X_c, y_c))
        logger.info(f"Loaded client {cid}: {len(y_c):,} samples, {X_c.shape[1]} features")

    # Initialize global model
    global_model = create_base_model()
    global_model.classes_ = np.array([0, 1], dtype=np.int64)
    num_features = X_test.shape[1]
    global_model.coef_ = np.zeros((1, num_features), dtype=np.float64)
    global_model.intercept_ = np.zeros(1, dtype=np.float64)

    initial_coef_norm = float(np.linalg.norm(global_model.coef_))
    initial_intercept = float(global_model.intercept_[0])
    logger.info(f"Initialized Global Model (Round 0): coef_norm={initial_coef_norm:.4f}, intercept={initial_intercept:.4f}")

    round_metrics = []
    prev_coef = global_model.coef_.copy()

    for fl_round in range(1, num_rounds + 1):
        t_round_start = time.time()
        logger.info(f"--- Federated Round {fl_round}/{num_rounds} ---")
        client_updates = []
        client_train_details = []

        # Local training on each simulated vehicle client
        for cid, (X_c, y_c) in enumerate(clients_data):
            client_model = create_base_model()
            client_model.classes_ = np.array([0, 1], dtype=np.int64)
            set_model_parameters(client_model, get_model_parameters(global_model))

            t_c_start = time.time()
            for _ in range(local_epochs):
                client_model.partial_fit(X_c, y_c, classes=np.array([0, 1]))
            c_duration = round(time.time() - t_c_start, 3)

            client_params = get_model_parameters(client_model)
            client_updates.append((client_params, len(y_c)))

            c_pred = client_model.predict(X_c)
            c_acc = float(accuracy_score(y_c, c_pred))
            client_train_details.append({
                "client_id": cid,
                "samples": len(y_c),
                "duration_seconds": c_duration,
                "local_accuracy": round(c_acc, 4),
            })

        # FedAvg aggregation at server
        aggregated_params = aggregate_fedavg(client_updates)
        set_model_parameters(global_model, aggregated_params)

        # Confirm parameter changes
        curr_coef = global_model.coef_.copy()
        param_diff = float(np.linalg.norm(curr_coef - prev_coef))
        curr_coef_norm = float(np.linalg.norm(curr_coef))
        prev_coef = curr_coef.copy()

        # Evaluate global model on held-out test data
        eval_res = evaluate_global_model(global_model, X_test, y_test)
        round_duration = round(time.time() - t_round_start, 2)

        logger.info(
            f"Round {fl_round} Complete ({round_duration}s) | Param Delta: {param_diff:.4f} | "
            f"Acc: {eval_res['accuracy']*100:.2f}%, F1: {eval_res['f1_score']*100:.2f}%, "
            f"ROC-AUC: {eval_res['roc_auc']:.4f}"
        )

        round_record = {
            "round": fl_round,
            "round_duration_seconds": round_duration,
            "participating_clients": len(client_updates),
            "client_train_details": client_train_details,
            "parameter_delta_norm": round(param_diff, 6),
            "global_coef_norm": round(curr_coef_norm, 6),
            "global_intercept": float(global_model.intercept_[0]),
            **eval_res,
        }
        round_metrics.append(round_record)

    total_training_duration = round(time.time() - t_sim_start, 2)
    final_metrics = round_metrics[-1] if round_metrics else {}

    summary = {
        "status": "COMPLETED_SUCCESSFULLY",
        "model_type": "Federated_SGDClassifier (FedAvg)",
        "num_rounds": num_rounds,
        "num_clients": num_clients,
        "local_epochs": local_epochs,
        "total_training_duration_seconds": total_training_duration,
        "initial_parameters": {
            "coef_norm": initial_coef_norm,
            "intercept": initial_intercept,
        },
        "final_parameters": {
            "coef_norm": round(float(np.linalg.norm(global_model.coef_)), 6),
            "intercept": float(global_model.intercept_[0]),
            "weights": global_model.coef_.tolist(),
        },
        "final_accuracy": final_metrics.get("accuracy"),
        "final_precision": final_metrics.get("precision"),
        "final_recall": final_metrics.get("recall"),
        "final_f1_score": final_metrics.get("f1_score"),
        "final_roc_auc": final_metrics.get("roc_auc"),
        "final_confusion_matrix": final_metrics.get("confusion_matrix"),
        "per_class_performance": final_metrics.get("per_class_performance"),
        "round_history": round_metrics,
    }

    # Save aggregated model artifact and metrics
    ensure_dir(config.ARTIFACTS_DIR)
    save_model(global_model, config.FEDERATED_MODEL_PATH)
    save_metrics(summary, config.FEDERATED_METRICS_PATH)

    cm = final_metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    print("\n" + "=" * 68)
    print(" FEDERATED LEARNING SIMULATION RESULTS (FedAvg)")
    print("=" * 68)
    print(f" Participating Clients : {num_clients} simulated vehicular OBUs (240,000 samples each)")
    print(f" Training Rounds       : {num_rounds} rounds ({local_epochs} local epoch/round)")
    print(f" Total Simulation Time : {total_training_duration} seconds")
    print(f" Initial -> Final Norm : {initial_coef_norm:.4f} -> {summary['final_parameters']['coef_norm']:.4f}")
    print("-" * 68)
    print(f" Final Accuracy        : {summary['final_accuracy']*100:.2f}%")
    print(f" Final Precision       : {summary['final_precision']*100:.2f}%")
    print(f" Final Recall          : {summary['final_recall']*100:.2f}%")
    print(f" Final F1-Score        : {summary['final_f1_score']*100:.2f}%")
    print(f" Final ROC-AUC         : {summary['final_roc_auc']:.4f}")
    print(f" Confusion Matrix      : [[TN={cm[0][0]:,}, FP={cm[0][1]:,}], [FN={cm[1][0]:,}, TP={cm[1][1]:,}]]")
    print("-" * 68)
    print(" Per-Class Breakdown:")
    print(f"   Class 0 (Normal) : Prec={summary['per_class_performance']['class_0_normal']['precision']*100:.2f}%, Rec={summary['per_class_performance']['class_0_normal']['recall']*100:.2f}%, F1={summary['per_class_performance']['class_0_normal']['f1_score']*100:.2f}%")
    print(f"   Class 1 (Attack) : Prec={summary['per_class_performance']['class_1_attack']['precision']*100:.2f}%, Rec={summary['per_class_performance']['class_1_attack']['recall']*100:.2f}%, F1={summary['per_class_performance']['class_1_attack']['f1_score']*100:.2f}%")
    print("=" * 68 + "\n")

    logger.info(f"Aggregated global model saved to: {config.FEDERATED_MODEL_PATH}")
    logger.info(f"Federated metrics saved to: {config.FEDERATED_METRICS_PATH}")

    return summary


def start_flower_server(
    server_address: str = config.FL_SERVER_ADDRESS,
    num_rounds: int = config.FL_ROUNDS,
    min_clients: int = config.NUM_CLIENTS,
):
    """
    Start networked Flower server waiting for clients to connect.
    """
    if not FLOWER_AVAILABLE:
        print("\n[ERROR] Flower ('flwr') is not installed in the current environment.")
        print("Please install requirements using: pip install -r requirements.txt")
        print("Or use the built-in simulation mode: python src/fl_server.py --simulation\n")
        sys.exit(1)

    X_test, y_test = load_server_test_data()

    def evaluate_fn(server_round: int, parameters: List[np.ndarray], config: Dict):
        model = create_base_model()
        model.classes_ = np.array([0, 1], dtype=np.int64)
        set_model_parameters(model, parameters)
        res = evaluate_global_model(model, X_test, y_test)
        logger.info(f"Round {server_round} Test Accuracy: {res['accuracy']*100:.2f}%")
        return 1.0 - res["accuracy"], {"accuracy": res["accuracy"], "f1": res["f1_score"]}

    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        evaluate_fn=evaluate_fn,
    )

    logger.info(f"Starting Flower Server on {server_address} for {num_rounds} rounds (awaiting {min_clients} clients)...")
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


def main():
    parser = argparse.ArgumentParser(description="Run Federated Learning Server for IoV")
    parser.add_argument("--server", type=str, default=config.FL_SERVER_ADDRESS, help="Server binding address")
    parser.add_argument("--rounds", type=int, default=config.FL_ROUNDS, help="Number of federated rounds")
    parser.add_argument("--clients", type=int, default=config.NUM_CLIENTS, help="Number of expected clients")
    parser.add_argument(
        "--simulation",
        action="store_true",
        default=True,
        help="Run local in-process simulation (default: True for seamless single-command execution)",
    )
    parser.add_argument(
        "--networked",
        action="store_true",
        help="Launch networked Flower gRPC server instead of simulation",
    )
    args = parser.parse_args()

    try:
        if args.networked:
            start_flower_server(server_address=args.server, num_rounds=args.rounds, min_clients=args.clients)
        else:
            run_local_simulation(num_rounds=args.rounds, num_clients=args.clients)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
