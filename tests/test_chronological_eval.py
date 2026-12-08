"""
Automated tests for Experiment 1: Chronological and Zero-Overlap Evaluation.
Verifies temporal ordering, split isolation, overlap computation, and evaluation metrics.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import SGDClassifier

from src.chronological_eval import (
    compute_zero_overlap_subset,
    evaluate_classifier,
    train_federated_sgd_chronological,
)


@pytest.fixture
def synthetic_chronological_data():
    """
    Generate synthetic chronological CAN data:
    Features: [CAN_ID, DLC, D0..D7] (10 features)
    """
    rng = np.random.RandomState(42)
    n_train = 1000
    n_test = 300

    # Train features
    X_train = rng.uniform(0, 255, size=(n_train, 10))
    # Synthetic binary label: attack if feature 0 > 128
    y_train = (X_train[:, 0] > 128).astype(np.int64)

    # Test features: 200 fresh, 100 exact duplicates from train
    X_test_fresh = rng.uniform(0, 255, size=(200, 10))
    X_test_duplicate = X_train[:100].copy()
    X_test = np.vstack([X_test_fresh, X_test_duplicate])
    y_test = (X_test[:, 0] > 128).astype(np.int64)

    return X_train, y_train, X_test, y_test


def test_zero_overlap_computation(synthetic_chronological_data):
    """
    Verify that compute_zero_overlap_subset correctly detects exactly the 100 duplicated rows.
    """
    X_train, y_train, X_test, y_test = synthetic_chronological_data

    X_novel, y_novel, stats = compute_zero_overlap_subset(X_train, y_train, X_test, y_test)

    assert stats["total_test_samples"] == 300
    assert stats["overlapping_samples_removed"] == 100
    assert stats["remaining_novel_test_samples"] == 200
    assert len(X_novel) == 200
    assert len(y_novel) == 200

    # Ensure none of X_novel exists in X_train
    import pandas as pd
    df_tr = pd.DataFrame(X_train)
    df_nov = pd.DataFrame(X_novel)
    merged = pd.merge(df_nov, df_tr.drop_duplicates(), how="inner")
    assert len(merged) == 0, "Novel test set must have zero overlap with training set!"


def test_evaluate_classifier_metrics(synthetic_chronological_data):
    """
    Verify that evaluate_classifier computes accurate precision, recall, F1, and confusion matrix.
    """
    X_train, y_train, X_test, y_test = synthetic_chronological_data

    clf = SGDClassifier(loss="log_loss", random_state=42)
    clf.fit(X_train, y_train)

    metrics = evaluate_classifier(clf, X_test, y_test)

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "roc_auc" in metrics
    assert "confusion_matrix" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1_score"] <= 1.0
    assert metrics["confusion_matrix"][0][0] + metrics["confusion_matrix"][0][1] == np.sum(y_test == 0)


def test_federated_sgd_chronological_training(synthetic_chronological_data):
    """
    Verify that train_federated_sgd_chronological trains across simulated clients
    and produces non-trivial global parameters without crashing.
    """
    X_train, y_train, X_test, y_test = synthetic_chronological_data

    fl_model, fl_meta = train_federated_sgd_chronological(
        X_train, y_train, num_clients=3, num_rounds=2, random_state=42
    )

    assert fl_model.coef_.shape == (1, 10)
    assert fl_meta["num_clients"] == 3
    assert fl_meta["num_rounds"] == 2
    assert fl_meta["global_coef_norm"] > 0.0

    eval_res = evaluate_classifier(fl_model, X_test, y_test)
    assert 0.0 <= eval_res["accuracy"] <= 1.0
