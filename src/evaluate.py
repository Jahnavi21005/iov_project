"""
Unified Evaluation Module.
Evaluates both Centralized Baseline and Federated Learning models
on the exact same held-out test set to ensure fair, scientific comparison.
Metrics are logged and saved to artifacts/evaluation_metrics.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import ensure_dir, load_model, save_metrics, setup_logger

logger = setup_logger("evaluate")


def compute_metrics(model: Any, X_test: np.ndarray, y_test: np.ndarray, model_name: str) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics for a trained model.
    """
    y_pred = model.predict(X_test)

    # Predict proba if supported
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

    roc_auc = None
    if y_proba is not None and len(np.unique(y_test)) > 1:
        try:
            roc_auc = float(roc_auc_score(y_test, y_proba))
        except Exception:
            roc_auc = None

    return {
        "model_name": model_name,
        "status": "EVALUATED",
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
    }


def run_evaluation() -> Dict[str, Any]:
    """
    Loads held-out test set and evaluates centralized and federated models if present.
    """
    if not config.TEST_DATA_FILE.exists():
        msg = (
            f"\n[EVALUATION ERROR] Held-out test set not found at '{config.TEST_DATA_FILE}'.\n"
            "Metrics are UNAVAILABLE because data has not been preprocessed yet.\n"
            "Please run: python src/preprocess.py\n"
        )
        logger.error(msg)
        return {"status": "UNAVAILABLE", "reason": "Missing preprocessed test data"}

    test_data = np.load(config.TEST_DATA_FILE)
    X_test, y_test = test_data["X"], test_data["y"]
    logger.info(f"Loaded held-out test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")

    results: Dict[str, Any] = {
        "test_samples": int(len(y_test)),
        "class_distribution_test": {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        "models": {},
    }

    # Centralized Random Forest
    if config.CENTRALIZED_MODEL_PATH.exists():
        logger.info(f"Evaluating Centralized Random Forest from '{config.CENTRALIZED_MODEL_PATH}'...")
        cent_rf = load_model(config.CENTRALIZED_MODEL_PATH)
        results["models"]["centralized_rf"] = compute_metrics(cent_rf, X_test, y_test, "Centralized_RandomForest")
    else:
        results["models"]["centralized_rf"] = {
            "model_name": "Centralized_RandomForest",
            "status": "UNAVAILABLE",
        }

    # Centralized SGDClassifier (Controlled baseline against FL-SGD)
    if config.CENTRALIZED_SGD_MODEL_PATH.exists():
        logger.info(f"Evaluating Centralized SGDClassifier from '{config.CENTRALIZED_SGD_MODEL_PATH}'...")
        cent_sgd = load_model(config.CENTRALIZED_SGD_MODEL_PATH)
        results["models"]["centralized_sgd"] = compute_metrics(cent_sgd, X_test, y_test, "Centralized_SGDClassifier")
    else:
        results["models"]["centralized_sgd"] = {
            "model_name": "Centralized_SGDClassifier",
            "status": "UNAVAILABLE",
        }

    # Federated SGDClassifier (FedAvg)
    if config.FEDERATED_MODEL_PATH.exists():
        logger.info(f"Evaluating Federated Model from '{config.FEDERATED_MODEL_PATH}'...")
        fed_model = load_model(config.FEDERATED_MODEL_PATH)
        results["models"]["federated_sgd"] = compute_metrics(fed_model, X_test, y_test, "Federated_SGDClassifier")
    else:
        results["models"]["federated_sgd"] = {
            "model_name": "Federated_SGDClassifier",
            "status": "UNAVAILABLE",
        }

    # Format 3-way side-by-side terminal comparison
    print("\n" + "=" * 88)
    print(" UNIFIED MODEL EVALUATION BENCHMARK (Held-Out Test Set: 180,000 Records)")
    print("=" * 88)
    print(f"{'Metric':<18} | {'Centralized RF':<20} | {'Centralized SGD':<20} | {'Federated SGD (FedAvg)':<22}")
    print("-" * 88)

    for metric_key, label in [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
    ]:
        rf_val = results["models"]["centralized_rf"].get(metric_key)
        sgd_val = results["models"]["centralized_sgd"].get(metric_key)
        fed_val = results["models"]["federated_sgd"].get(metric_key)

        def _fmt(val):
            if isinstance(val, float):
                return f"{val*100:.2f}%" if metric_key != "roc_auc" else f"{val:.4f}"
            return "UNAVAILABLE"

        print(f"{label:<18} | {_fmt(rf_val):<20} | {_fmt(sgd_val):<20} | {_fmt(fed_val):<22}")

    print("=" * 88 + "\n")

    ensure_dir(config.ARTIFACTS_DIR)
    save_metrics(results, config.EVALUATION_REPORT_PATH)
    logger.info(f"Evaluation report saved to: {config.EVALUATION_REPORT_PATH}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Centralized and Federated IoV Models")
    args = parser.parse_args()

    results = run_evaluation()
    if results.get("status") == "UNAVAILABLE":
        sys.exit(1)


if __name__ == "__main__":
    main()
