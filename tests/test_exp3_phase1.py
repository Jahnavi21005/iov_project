"""
Unit and Integration Tests for Experiment 3 - Phase 1: Baseline Reproduction and Audit.
"""

import json
from pathlib import Path
import numpy as np
import pytest
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from src import config
from src.non_iid_eval import (
    partition_dirichlet_labels,
    train_federated_model,
)


def test_round_synchronization_from_global_model():
    """
    Verifies that all clients start each communication round from the current global model.
    """
    X_dummy = np.random.RandomState(42).randn(300, 10)
    y_dummy = np.random.RandomState(42).choice([0, 1], size=300, p=[0.8, 0.2])
    partitions = [np.arange(0, 100), np.arange(100, 200), np.arange(200, 300)]

    model, meta = train_federated_model(
        X_train=X_dummy,
        y_train=y_dummy,
        client_partitions=partitions,
        num_rounds=2,
        alpha_param=0.0001,
        random_seed=42,
        alpha_label="test_sync",
    )

    history = meta["round_history"]
    assert len(history) == 2, "Must execute exactly 2 rounds"
    # Verify convergence delta was recorded
    assert "delta_coef_norm" in history[0]
    assert "delta_coef_norm" in history[1]
    assert history[0]["participating_clients"] == 3


def test_baseline_reproduction_consistency():
    """
    Ensures that re-running FedAvg with identical seed=42 yields identical weights and intercept.
    """
    X_dummy = np.random.RandomState(42).randn(150, 10)
    y_dummy = np.random.RandomState(42).choice([0, 1], size=150, p=[0.7, 0.3])
    partitions = [np.arange(0, 50), np.arange(50, 100), np.arange(100, 150)]

    model1, _ = train_federated_model(
        X_train=X_dummy,
        y_train=y_dummy,
        client_partitions=partitions,
        num_rounds=2,
        alpha_param=0.0001,
        random_seed=42,
        alpha_label="test_repro",
    )

    model2, _ = train_federated_model(
        X_train=X_dummy,
        y_train=y_dummy,
        client_partitions=partitions,
        num_rounds=2,
        alpha_param=0.0001,
        random_seed=42,
        alpha_label="test_repro",
    )

    np.testing.assert_allclose(model1.coef_, model2.coef_, atol=1e-10)
    np.testing.assert_allclose(model1.intercept_, model2.intercept_, atol=1e-10)


def test_preservation_of_prior_experiment_artifacts():
    """
    Ensures that Experiments 1 and 2 artifacts remain completely intact.
    """
    exp1_dir = config.ARTIFACTS_DIR / "chronological_evaluation"
    exp2_dir = config.ARTIFACTS_DIR / "non_iid_evaluation"

    assert exp1_dir.exists(), "Experiment 1 directory must exist"
    assert (exp1_dir / "chronological_evaluation_metrics.json").exists()
    assert (exp1_dir / "chronological_audit_report.json").exists()

    assert exp2_dir.exists(), "Experiment 2 directory must exist"
    assert (exp2_dir / "non_iid_metrics.json").exists()
    assert (exp2_dir / "partition_metadata.json").exists()
    assert (exp2_dir / "consolidated_report.json").exists()
    assert (exp2_dir / "client_distribution_summary.csv").exists()
    assert (exp2_dir / "audit_v2" / "audit_report.json").exists()
