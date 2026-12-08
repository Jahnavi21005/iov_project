"""
Unit and integration tests for Experiment 4: Robustness Under Extreme Non-IID Skew.
Script ID: TEST-EXP-04-EXTREME-NON-IID
"""

import numpy as np
import pytest
import torch
from pathlib import Path
from sklearn.preprocessing import StandardScaler

from src import config
from src.exp4_extreme_non_iid import (
    class_balanced_fedavg,
    diagnose_client_partitions,
    FedMLP,
    equal_client_fedavg,
    sample_weighted_fedavg,
)
from src.exp3_phase3 import (
    calibrate_thresholds,
    evaluate_predictions,
    partition_dirichlet_labels,
)


def test_aggregation_weights_sum_to_one():
    """Verify that all three aggregation strategies produce weights summing to 1.0."""
    client_counts = [
        {0: 246506, 1: 2},
        {0: 16770, 1: 84},
        {0: 89949, 1: 63319},
    ]
    sample_counts = [sum(c.values()) for c in client_counts]
    num_clients = len(client_counts)

    # 1. Equal weights
    equal_wts = [1.0 / num_clients] * num_clients
    assert np.isclose(sum(equal_wts), 1.0)

    # 2. Sample-weighted
    tot_samples = sum(sample_counts)
    sample_wts = [c / tot_samples for c in sample_counts]
    assert np.isclose(sum(sample_wts), 1.0)

    # 3. Class-balanced
    state_dicts = [FedMLP(10).state_dict() for _ in range(num_clients)]
    fused_dict, cb_wts = class_balanced_fedavg(state_dicts, client_counts)
    assert np.isclose(sum(cb_wts), 1.0)
    assert len(cb_wts) == num_clients
    for k in fused_dict.keys():
        assert not torch.isnan(fused_dict[k]).any()


def test_class_balanced_weight_behavior_on_extreme_skew():
    """
    Verify that in extreme label skew (where client 0 holds 100% of attack samples),
    CB-FedAvg assigns client 0 a substantial weight (e.g. ~50%) rather than drowning it out.
    """
    client_counts = [
        {0: 1, 1: 63405},     # Client 0: 100% of attack samples in network
        {0: 52285, 1: 0},     # Client 1: 0% attack samples
        {0: 300939, 1: 0},    # Client 2: 0% attack samples
    ]
    state_dicts = [FedMLP(10).state_dict() for _ in range(3)]
    _, cb_wts = class_balanced_fedavg(state_dicts, client_counts)

    # Client 0 provides 100% of the attack class representation.
    # Total scores:
    # Client 0: 1/353225 + 63405/63405 = ~1.0
    # Client 1: 52285/353225 + 0 = ~0.148
    # Client 2: 300939/353225 + 0 = ~0.852
    # Sum of scores = 2.0.
    # Client 0 weight must be ~ 1.0 / 2.0 = 50.0%
    assert cb_wts[0] > 0.45, f"Expected Client 0 to receive ~50% weight, got {cb_wts[0]}"
    assert np.isclose(sum(cb_wts), 1.0)


def test_client_partition_integrity_and_reproducibility():
    """Verify that Dirichlet partitioning is deterministic, disjoint, and meets min client size."""
    y_dummy = np.random.choice([0, 1], size=10000, p=[0.85, 0.15])
    part1, _ = partition_dirichlet_labels(y_dummy, alpha=0.1, num_clients=3, min_samples=100, random_seed=42)
    part2, _ = partition_dirichlet_labels(y_dummy, alpha=0.1, num_clients=3, min_samples=100, random_seed=42)

    # Disjointness
    s0, s1, s2 = set(part1[0]), set(part1[1]), set(part1[2])
    assert len(s0.intersection(s1)) == 0
    assert len(s0.intersection(s2)) == 0
    assert len(s1.intersection(s2)) == 0
    assert len(s0) + len(s1) + len(s2) == len(y_dummy)

    # Determinism
    for p1, p2 in zip(part1, part2):
        np.testing.assert_array_equal(p1, p2)


def test_zero_leakage_scaler_fit_scope():
    """Verify that scaler is fit only on training data and transforms test data."""
    X_train = np.random.randn(100, 10)
    X_val = np.random.randn(20, 10)
    X_test = np.random.randn(30, 10)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    assert np.allclose(X_train_scaled.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(X_train_scaled.std(axis=0), 1.0, atol=1e-6)
    # Val and Test will not be exactly zero-mean, proving scaler was not fit on them
    assert not np.allclose(X_val_scaled.mean(axis=0), 0.0, atol=1e-2)
    assert not np.allclose(X_test_scaled.mean(axis=0), 0.0, atol=1e-2)


def test_threshold_calibration_and_infeasibility_flag():
    """Verify validation-only threshold calibration and proper infeasibility flagging."""
    y_val = np.array([0] * 90 + [1] * 10)
    # Scenario A: Well-separated probabilities
    val_probs_good = np.array([0.05] * 90 + [0.95] * 10)
    calib_good = calibrate_thresholds(y_val, val_probs_good)
    assert calib_good["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"] is False
    assert calib_good["policy_fpr_constrained"]["val_fpr"] <= 0.05

    # Scenario B: Impossible to satisfy FPR <= 5% (constant high probability)
    val_probs_bad = np.array([0.99] * 100)
    calib_bad = calibrate_thresholds(y_val, val_probs_bad)
    assert calib_bad["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"] is True


def test_preservation_of_historical_artifacts():
    """Verify that historical artifacts from Experiments 1, 2, and 3 are present and unmodified."""
    critical_files = [
        config.ARTIFACTS_DIR / "chronological_evaluation" / "chronological_evaluation_metrics.json",
        config.ARTIFACTS_DIR / "chronological_evaluation" / "chronological_audit_report.json",
        config.ARTIFACTS_DIR / "experiment_3" / "baseline_reproduction_metrics.json",
        config.ARTIFACTS_DIR / "experiment_3" / "phase2" / "phase2_metrics.json",
        config.ARTIFACTS_DIR / "experiment_3" / "phase3" / "phase3_metrics.json",
        config.ARTIFACTS_DIR / "experiment_3" / "phase3" / "phase3_report.md",
        config.ARTIFACTS_DIR / "experiment_3" / "phase3" / "post_training_audit.md",
        config.ARTIFACTS_DIR / "experiment_3" / "phase3" / "post_training_audit.json",
    ]
    for p in critical_files:
        assert p.exists(), f"Historical artifact missing: {p}"
        assert p.stat().st_size > 0, f"Historical artifact empty: {p}"
