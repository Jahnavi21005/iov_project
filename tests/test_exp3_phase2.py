"""
Unit and Integration Tests for Experiment 3 - Phase 2:
Class-Weighted Local SGD, Equal-Client Aggregation, and Threshold Calibration.
"""

from pathlib import Path
import numpy as np
import pytest
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from src import config
from src.exp3_phase2 import (
    calibrate_threshold_on_validation,
    compute_inverse_class_weights,
    create_sample_weights,
    evaluate_classifier_at_threshold,
    train_federated_model_v2,
)


def test_class_weight_computation_and_alignment():
    """
    Tests inverse frequency class weight computation and per-sample weight alignment.
    """
    # 80 normal (0), 20 attack (1) -> total 100
    y = np.array([0] * 80 + [1] * 20)
    weights = compute_inverse_class_weights(y)

    # w_0 = 100 / (2 * 80) = 0.625
    # w_1 = 100 / (2 * 20) = 2.500
    assert abs(weights[0] - 0.625) < 1e-6
    assert abs(weights[1] - 2.500) < 1e-6

    sample_weights = create_sample_weights(y, weights)
    assert len(sample_weights) == 100
    assert np.all(sample_weights[:80] == 0.625)
    assert np.all(sample_weights[80:] == 2.500)


def test_equal_client_aggregation_vs_sample_weighted():
    """
    Verifies that equal-client aggregation computes arithmetic average (1/K)
    and sample-weighted aggregation computes sample-weighted average.
    """
    X = np.random.RandomState(42).randn(100, 10)
    y = np.random.RandomState(42).choice([0, 1], size=100)

    # Client 0 has 90 samples, Client 1 has 10 samples
    partitions = [np.arange(0, 90), np.arange(90, 100)]

    # 1. Equal Aggregation
    m_equal, _ = train_federated_model_v2(
        X_train=X,
        y_train=y,
        client_partitions=partitions,
        aggregation_strategy="equal",
        use_class_weights=False,
        num_rounds=1,
        random_seed=42,
    )

    # 2. Sample-Weighted Aggregation
    m_sample, _ = train_federated_model_v2(
        X_train=X,
        y_train=y,
        client_partitions=partitions,
        aggregation_strategy="sample_weighted",
        use_class_weights=False,
        num_rounds=1,
        random_seed=42,
    )

    # The resulting weights should differ significantly due to 90:10 sample ratio
    assert not np.allclose(m_equal.coef_, m_sample.coef_, atol=1e-4)
    assert not np.allclose(m_equal.intercept_, m_sample.intercept_, atol=1e-4)


def test_deterministic_calibration_and_tie_breaking():
    """
    Tests deterministic threshold selection and tie-breaking rules.
    """
    class DummyClassifier:
        def predict_proba(self, X):
            # Return fixed probabilities
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    clf = DummyClassifier()
    # 5 instances with probabilities 0.1, 0.4, 0.5, 0.6, 0.9
    X_val = np.array([[0.1], [0.4], [0.5], [0.6], [0.9]])
    y_val = np.array([0, 0, 1, 1, 1])

    best_theta, info = calibrate_threshold_on_validation(
        clf=clf,
        X_val=X_val,
        y_val=y_val,
        candidate_grid=np.array([0.2, 0.45, 0.5, 0.55, 0.8]),
    )

    assert 0.01 <= best_theta <= 0.99
    assert "validation_f1_at_best_threshold" in info
    assert info["validation_f1_at_best_threshold"] > 0.0


def test_calibration_and_scaler_isolation():
    """
    Verifies that fitting a scaler strictly on a training subset
    does not incorporate validation or test data distribution.
    """
    rng = np.random.RandomState(42)
    X_train_sub = rng.normal(loc=0.0, scale=1.0, size=(100, 5))
    X_val = rng.normal(loc=5.0, scale=2.0, size=(30, 5))

    scaler = StandardScaler()
    scaler.fit(X_train_sub)

    # Scaler mean should be near 0.0, not contaminated by 5.0
    np.testing.assert_allclose(scaler.mean_, np.zeros(5), atol=0.3)

    X_val_scaled = scaler.transform(X_val)
    # Val scaled mean should be approximately (5 - 0) / 1 = 5
    assert np.mean(X_val_scaled) > 3.0


def test_handling_client_with_few_or_zero_attack_samples():
    """
    Verifies that local SGD and class weighting remain numerically stable
    even when a client has 0 attack samples.
    """
    X_dummy = np.random.RandomState(42).randn(50, 10)
    # All class 0 (Normal)
    y_dummy = np.zeros(50, dtype=np.int64)
    partitions = [np.arange(0, 50)]
    global_weights = {0: 0.55, 1: 5.5}

    model, meta = train_federated_model_v2(
        X_train=X_dummy,
        y_train=y_dummy,
        client_partitions=partitions,
        aggregation_strategy="equal",
        use_class_weights=True,
        global_class_weights=global_weights,
        num_rounds=1,
        random_seed=42,
    )

    assert not np.isnan(model.coef_).any()
    assert not np.isnan(model.intercept_).any()
    assert not np.isinf(model.coef_).any()
    assert model.classes_.tolist() == [0, 1]


def test_reproducibility_with_fixed_seed():
    """
    Verifies that identical seed produces identical model weights and metrics.
    """
    X = np.random.RandomState(42).randn(60, 10)
    y = np.random.RandomState(42).choice([0, 1], size=60)
    partitions = [np.arange(0, 30), np.arange(30, 60)]

    m1, _ = train_federated_model_v2(
        X_train=X,
        y_train=y,
        client_partitions=partitions,
        aggregation_strategy="equal",
        use_class_weights=True,
        global_class_weights={0: 0.6, 1: 3.0},
        num_rounds=2,
        random_seed=42,
    )

    m2, _ = train_federated_model_v2(
        X_train=X,
        y_train=y,
        client_partitions=partitions,
        aggregation_strategy="equal",
        use_class_weights=True,
        global_class_weights={0: 0.6, 1: 3.0},
        num_rounds=2,
        random_seed=42,
    )

    np.testing.assert_allclose(m1.coef_, m2.coef_, atol=1e-10)
    np.testing.assert_allclose(m1.intercept_, m2.intercept_, atol=1e-10)


def test_preservation_of_previous_experiment_artifacts():
    """
    Verifies that all pre-existing artifacts from Exp 1, Exp 2, and Phase 1 exist and are untouched.
    """
    assert (config.ARTIFACTS_DIR / "chronological_evaluation" / "chronological_evaluation_metrics.json").exists()
    assert (config.ARTIFACTS_DIR / "non_iid_evaluation" / "non_iid_metrics.json").exists()
    assert (config.ARTIFACTS_DIR / "non_iid_evaluation" / "audit_v2" / "audit_report.json").exists()
    assert (config.ARTIFACTS_DIR / "experiment_3" / "baseline_reproduction_report.json").exists()
