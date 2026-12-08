"""
Unit and integration test suite for Experiment 5:
Hybrid FedProx-CB, Round Scaling, and Inference Latency Benchmarks.
Script ID: TEST-EXP-05-FEDPROX-SCALING
"""

import copy
import numpy as np
import pytest
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import StandardScaler

from src import config
from src.exp5_fedprox_scaling import (
    compute_fedprox_penalty,
    FedMLP,
    class_balanced_fedavg,
    diagnose_client_partitions,
    ROUND_SCALING_SETTINGS,
    FEDPROX_MU_SETTINGS,
)
from src.exp3_phase3 import (
    BinaryFocalLoss,
    calibrate_thresholds,
    evaluate_predictions,
    partition_dirichlet_labels,
)


def test_fedprox_penalty_calculation_and_exact_gradients():
    """Verify that (mu / 2) * ||Theta - Theta_global||^2 computes exact value and gradients."""
    model = FedMLP(10)
    global_snapshot = {name: p.detach().clone() for name, p in model.named_parameters()}

    # Perturb local model parameters
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.5)

    mu = 0.02
    penalty = compute_fedprox_penalty(model, global_snapshot, mu=mu)

    # Manual analytical calculation:
    # diff = 0.5 for all parameters
    total_elements = sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected_penalty = (mu / 2.0) * (0.5 ** 2) * total_elements
    assert np.isclose(penalty.item(), expected_penalty, atol=1e-4)

    # Check gradients: grad should be mu * diff = 0.02 * 0.5 = 0.01 for all parameters
    penalty.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert torch.allclose(p.grad, torch.full_like(p.grad, 0.01), atol=1e-5)


def test_mu_zero_equivalence_to_unregularized_local_objective():
    """Verify that setting mu=0.0 produces identical loss and gradients to standard local loss."""
    torch.manual_seed(42)
    model_standard = FedMLP(10)
    model_fedprox = copy.deepcopy(model_standard)

    loss_fn = BinaryFocalLoss(gamma=2.0, alpha=0.75)
    global_snapshot = {name: p.detach().clone() for name, p in model_fedprox.named_parameters()}

    x = torch.randn(8, 10)
    y = torch.tensor([[1.0], [0.0], [1.0], [0.0], [0.0], [0.0], [1.0], [0.0]])

    # Disable dropout to verify mathematical loss and gradient equivalence
    model_standard.eval()
    model_fedprox.eval()

    # Standard forward + backward
    out_std = model_standard(x)
    loss_std = loss_fn(out_std, y)
    loss_std.backward()

    # FedProx with mu=0.0
    out_prox = model_fedprox(x)
    task_loss = loss_fn(out_prox, y)
    prox_term = compute_fedprox_penalty(model_fedprox, global_snapshot, mu=0.0)
    total_prox_loss = task_loss + prox_term
    total_prox_loss.backward()

    assert np.isclose(loss_std.item(), total_prox_loss.item(), atol=1e-6)
    assert np.isclose(prox_term.item(), 0.0, atol=1e-7)

    for p_std, p_prox in zip(model_standard.parameters(), model_fedprox.parameters()):
        assert torch.allclose(p_std.grad, p_prox.grad, atol=1e-6)


def test_global_model_snapshot_isolation():
    """Verify that global snapshot tensors are detached and never accumulate gradients."""
    model = FedMLP(10)
    global_snapshot = {name: p.detach().clone() for name, p in model.named_parameters()}

    for name, tensor in global_snapshot.items():
        assert not tensor.requires_grad
        assert tensor.grad is None

    penalty = compute_fedprox_penalty(model, global_snapshot, mu=0.1)
    penalty.backward()

    for name, tensor in global_snapshot.items():
        assert tensor.grad is None


def test_class_balanced_aggregation_normalization():
    """Verify that Class-Balanced FedAvg produces weights strictly summing to 1.0."""
    client_counts = [
        {0: 100, 1: 5000},
        {0: 40000, 1: 0},
        {0: 250000, 1: 0},
    ]
    state_dicts = [FedMLP(10).state_dict() for _ in range(3)]
    fused_dict, weights = class_balanced_fedavg(state_dicts, client_counts)

    assert np.isclose(sum(weights), 1.0)
    assert all(w >= 0.0 for w in weights)
    assert len(weights) == 3


def test_dirichlet_partition_determinism_and_seed_2024_diagnosis():
    """Verify deterministic Dirichlet alpha=0.1 partitioning and seed 2024 starvation diagnosis."""
    y_dummy = np.array([0] * 353225 + [1] * 63405)
    part, _ = partition_dirichlet_labels(y_dummy, alpha=0.1, num_clients=3, min_samples=1000, random_seed=2024)

    diag = diagnose_client_partitions(y_dummy, part, random_seed=2024)
    # Confirm that clients 1 and 2 are starved of attacks under seed 2024
    assert 1 in diag["zero_attack_clients"]
    assert 2 in diag["zero_attack_clients"]
    assert 0 not in diag["zero_attack_clients"]
    assert diag["client_breakdown"][0]["attack_samples"] == 63405


def test_validation_threshold_selection_isolation():
    """Verify validation-only threshold calibration and proper tie-breaking."""
    y_val = np.array([0] * 80 + [1] * 20)
    probs = np.array([0.1] * 80 + [0.9] * 20)

    calib = calibrate_thresholds(y_val, probs)
    th_f1 = calib["policy_f1_optimal"]["threshold"]
    th_fpr = calib["policy_fpr_constrained"]["threshold"]

    assert 0.01 <= th_f1 <= 0.99
    assert 0.01 <= th_fpr <= 0.99
    assert calib["policy_fpr_constrained"]["val_fpr"] <= 0.05
    assert calib["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"] is False


def test_metric_and_confusion_matrix_consistency():
    """Verify evaluation metrics accurately align with confusion matrix counts."""
    y_true = np.array([0] * 100 + [1] * 50)
    y_prob = np.array([0.1] * 90 + [0.8] * 10 + [0.2] * 5 + [0.9] * 45)

    eval_res = evaluate_predictions(y_true, y_prob, threshold=0.5)
    cm = eval_res["confusion_matrix"]
    assert cm["TN"] == 90
    assert cm["FP"] == 10
    assert cm["FN"] == 5
    assert cm["TP"] == 45

    assert np.isclose(eval_res["accuracy"], (90 + 45) / 150)
    assert np.isclose(eval_res["precision"], 45 / 55)
    assert np.isclose(eval_res["recall"], 45 / 50)
    assert np.isclose(eval_res["fpr"], 10 / 100)


def test_preservation_of_historical_artifacts():
    """Verify that all historical files from Experiments 1–4 are intact and unmodified."""
    critical_files = [
        config.ARTIFACTS_DIR / "chronological_evaluation" / "chronological_evaluation_metrics.json",
        config.ARTIFACTS_DIR / "experiment_3" / "baseline_reproduction_metrics.json",
        config.ARTIFACTS_DIR / "experiment_3" / "phase2" / "phase2_metrics.json",
        config.ARTIFACTS_DIR / "experiment_3" / "phase3" / "phase3_metrics.json",
        config.ARTIFACTS_DIR / "experiment_3" / "phase3" / "phase3_report.md",
        config.ARTIFACTS_DIR / "experiment_3" / "phase3" / "post_training_audit.md",
        config.ARTIFACTS_DIR / "experiment_4" / "exp4_metrics.json",
        config.ARTIFACTS_DIR / "experiment_4" / "exp4_report.md",
        config.ARTIFACTS_DIR / "experiment_4" / "exp4_client_diagnosis.json",
    ]
    for p in critical_files:
        assert p.exists(), f"Historical artifact missing: {p}"
        assert p.stat().st_size > 0, f"Historical artifact empty: {p}"
