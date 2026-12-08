"""
Automated tests for Overfitting and Generalization Audit.
Tests evaluate_classifier_full, tree depth/feature importance inspection,
and CAN-ID-only feature extraction.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.overfitting_audit import evaluate_classifier_full


@pytest.fixture
def dummy_rf_data():
    """
    Synthetic dataset for testing tree evaluation.
    """
    rng = np.random.RandomState(42)
    X = rng.uniform(0, 255, size=(200, 10))
    y = (X[:, 0] > 128).astype(np.int64)
    return X, y


def test_evaluate_classifier_full_metrics(dummy_rf_data):
    """
    Ensure evaluate_classifier_full computes all required metrics correctly.
    """
    X, y = dummy_rf_data
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X, y)

    res = evaluate_classifier_full(clf, X, y)

    assert "accuracy" in res
    assert "precision" in res
    assert "recall" in res
    assert "f1_score" in res
    assert "roc_auc" in res
    assert "confusion_matrix" in res
    assert "class_support" in res
    assert res["samples"] == 200
    assert 0.0 <= res["accuracy"] <= 1.0


def test_tree_inspection_metrics(dummy_rf_data):
    """
    Verify depths and leaf counts can be extracted from estimators.
    """
    X, y = dummy_rf_data
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X, y)

    depths = [e.get_depth() for e in clf.estimators_]
    leaves = [e.get_n_leaves() for e in clf.estimators_]

    assert len(depths) == 10
    assert all(d > 0 for d in depths)
    assert all(l > 1 for l in leaves)
    assert len(clf.feature_importances_) == 10
    assert np.isclose(np.sum(clf.feature_importances_), 1.0)


def test_can_id_only_extraction_shape(dummy_rf_data):
    """
    Verify slicing first column produces (N, 1) matrix suitable for single-feature baseline.
    """
    X, y = dummy_rf_data
    X_id = X[:, :1]
    assert X_id.shape == (200, 1)

    clf = RandomForestClassifier(n_estimators=5, random_state=42)
    clf.fit(X_id, y)
    preds = clf.predict(X_id)
    assert len(preds) == 200
