"""
Centralized Baseline Training Module.
Trains a centralized baseline classifier (RandomForestClassifier) on processed CAN data,
handles class imbalance, evaluates on held-out test data, and logs real metrics.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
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
from src.utils import ensure_dir, save_metrics, save_model, setup_logger

logger = setup_logger("centralized_train")


def check_processed_data() -> bool:
    """
    Check if processed train and test data exist.
    """
    return config.TRAIN_DATA_FILE.exists() and config.TEST_DATA_FILE.exists()


def load_processed_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load preprocessed train and test data arrays.
    """
    if not check_processed_data():
        raise FileNotFoundError(
            f"Processed data not found at '{config.PROCESSED_DATA_DIR}'.\n"
            "Please run preprocessing first using:\n"
            "  python src/preprocess.py\n"
        )

    train_data = np.load(config.TRAIN_DATA_FILE)
    test_data = np.load(config.TEST_DATA_FILE)

    X_train, y_train = train_data["X"], train_data["y"]
    X_test, y_test = test_data["X"], test_data["y"]

    return X_train, y_train, X_test, y_test


def train_centralized_model(
    n_estimators: int = config.RF_N_ESTIMATORS,
    max_depth: int | None = config.RF_MAX_DEPTH,
    random_state: int = config.RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Train and evaluate a centralized baseline classifier.
    """
    logger.info("Loading preprocessed training and test partitions...")
    try:
        X_train, y_train, X_test, y_test = load_processed_data()
    except FileNotFoundError as e:
        logger.error(str(e))
        raise

    logger.info(f"Loaded Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples, Features: {X_train.shape[1]}")
    logger.info(f"Initializing RandomForestClassifier (n_estimators={n_estimators}, max_depth={max_depth}, class_weight='balanced')")

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=config.RF_CLASS_WEIGHT,
        random_state=random_state,
        n_jobs=-1,
    )

    import time

    t_fit_start = time.time()
    logger.info("Fitting centralized model on training set...")
    clf.fit(X_train, y_train)
    fit_duration = round(time.time() - t_fit_start, 2)
    logger.info(f"Model training completed in {fit_duration} seconds.")

    t_eval_start = time.time()
    logger.info("Evaluating on held-out test set...")
    y_pred = clf.predict(X_test)
    eval_duration = round(time.time() - t_eval_start, 2)
    y_pred_proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else None

    # Calculate actual metrics
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    roc_auc = float(roc_auc_score(y_test, y_pred_proba)) if y_pred_proba is not None and len(np.unique(y_test)) > 1 else None

    train_dist = {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
    test_dist = {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))}

    metrics = {
        "model_type": "RandomForestClassifier",
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "fit_duration_seconds": fit_duration,
        "eval_duration_seconds": eval_duration,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "train_class_distribution": train_dist,
        "test_class_distribution": test_dist,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
    }

    # Print evaluation metrics clearly
    print("\n" + "=" * 65)
    print(" CENTRALIZED BASELINE EVALUATION RESULTS")
    print("=" * 65)
    print(f" Model Type       : RandomForestClassifier (trees={n_estimators}, max_depth={max_depth})")
    print(f" Training Time    : {fit_duration} seconds")
    print(f" Inference Time   : {eval_duration} seconds ({int(len(y_test) / eval_duration):,} samples/sec)")
    print(f" Train Samples    : {len(y_train):,} {train_dist}")
    print(f" Test Samples     : {len(y_test):,} {test_dist}")
    print("-" * 65)
    print(f" Accuracy         : {acc * 100:.2f}%")
    print(f" Precision        : {prec * 100:.2f}%")
    print(f" Recall           : {rec * 100:.2f}%")
    print(f" F1-Score         : {f1 * 100:.2f}%")
    if roc_auc is not None:
        print(f" ROC-AUC          : {roc_auc:.4f}")
    print(f" Confusion Matrix : [[TN={cm[0][0]:,}, FP={cm[0][1]:,}], [FN={cm[1][0]:,}, TP={cm[1][1]:,}]]")
    print("=" * 65 + "\n")

    # Save artifacts
    ensure_dir(config.ARTIFACTS_DIR)
    save_model(clf, config.CENTRALIZED_MODEL_PATH)
    save_metrics(metrics, config.CENTRALIZED_METRICS_PATH)

    logger.info(f"Model saved to: {config.CENTRALIZED_MODEL_PATH}")
    logger.info(f"Metrics saved to: {config.CENTRALIZED_METRICS_PATH}")
    return metrics


def train_centralized_sgd(
    alpha: float = 1e-4,
    max_iter: int = 20,
    random_state: int = config.RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Train and evaluate a centralized SGDClassifier (Logistic Regression via SGD)
    using the exact same preprocessing and training data as Federated Learning.
    Provides a fair, controlled comparison between Centralized and Federated linear models.
    """
    from sklearn.linear_model import SGDClassifier
    import time

    logger.info("Loading preprocessed training and test partitions for Centralized SGD...")
    X_train, y_train, X_test, y_test = load_processed_data()
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    X_test = np.asarray(X_test, dtype=np.float64)
    y_test = np.asarray(y_test, dtype=np.int64)

    logger.info(f"Initializing SGDClassifier (loss='log_loss', penalty='l2', alpha={alpha}, max_iter={max_iter})")
    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
    )

    t_fit_start = time.time()
    logger.info("Fitting centralized SGDClassifier on training set...")
    clf.fit(X_train, y_train)
    fit_duration = round(time.time() - t_fit_start, 2)

    t_eval_start = time.time()
    y_pred = clf.predict(X_test)
    eval_duration = round(time.time() - t_eval_start, 2)
    y_pred_proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else None

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()
    roc_auc = float(roc_auc_score(y_test, y_pred_proba)) if y_pred_proba is not None and len(np.unique(y_test)) > 1 else None

    train_dist = {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
    test_dist = {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))}

    metrics = {
        "model_type": "Centralized_SGDClassifier",
        "loss": "log_loss",
        "penalty": "l2",
        "alpha": alpha,
        "max_iter": max_iter,
        "fit_duration_seconds": fit_duration,
        "eval_duration_seconds": eval_duration,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "train_class_distribution": train_dist,
        "test_class_distribution": test_dist,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
    }

    print("\n" + "=" * 65)
    print(" CENTRALIZED SGDCLASSIFIER EVALUATION RESULTS")
    print("=" * 65)
    print(f" Model Type       : SGDClassifier (loss='log_loss', alpha={alpha})")
    print(f" Training Time    : {fit_duration} seconds")
    print(f" Inference Time   : {eval_duration} seconds ({int(len(y_test) / eval_duration):,} samples/sec)")
    print(f" Train Samples    : {len(y_train):,} {train_dist}")
    print(f" Test Samples     : {len(y_test):,} {test_dist}")
    print("-" * 65)
    print(f" Accuracy         : {acc * 100:.2f}%")
    print(f" Precision        : {prec * 100:.2f}%")
    print(f" Recall           : {rec * 100:.2f}%")
    print(f" F1-Score         : {f1 * 100:.2f}%")
    if roc_auc is not None:
        print(f" ROC-AUC          : {roc_auc:.4f}")
    print(f" Confusion Matrix : [[TN={cm[0][0]:,}, FP={cm[0][1]:,}], [FN={cm[1][0]:,}, TP={cm[1][1]:,}]]")
    print("=" * 65 + "\n")

    ensure_dir(config.ARTIFACTS_DIR)
    save_model(clf, config.CENTRALIZED_SGD_MODEL_PATH)
    save_metrics(metrics, config.CENTRALIZED_SGD_METRICS_PATH)

    logger.info(f"Model saved to: {config.CENTRALIZED_SGD_MODEL_PATH}")
    logger.info(f"Metrics saved to: {config.CENTRALIZED_SGD_METRICS_PATH}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train centralized baseline models")
    parser.add_argument("--model-type", type=str, choices=["all", "rf", "sgd"], default="all", help="Model type to train")
    parser.add_argument("--n-estimators", type=int, default=config.RF_N_ESTIMATORS, help="Number of trees for RF")
    parser.add_argument("--max-depth", type=int, default=config.RF_MAX_DEPTH, help="Max depth of trees for RF")
    args = parser.parse_args()

    try:
        if args.model_type in ("all", "rf"):
            train_centralized_model(n_estimators=args.n_estimators, max_depth=args.max_depth)
        if args.model_type in ("all", "sgd"):
            train_centralized_sgd()
    except FileNotFoundError:
        sys.exit(1)


if __name__ == "__main__":
    main()
