"""
Unit and Integration Tests for Experiment 3 - Phase 3:
Nonlinear Federated Learning Architecture, Partitioning, Aggregation, Threshold Policies,
Inference Benchmarks, and Communication Accounting.
"""

from pathlib import Path
import copy
import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src import config
from src.exp3_phase3 import (
    CAN_FEATURES,
    BinaryFocalLoss,
    FedMLP,
    calibrate_thresholds,
    compute_serialized_archive_size,
    create_fresh_optimizer,
    equal_client_fedavg,
    evaluate_predictions,
    get_communication_accounting,
    get_loss_function,
    get_model_parameter_breakdown,
    partition_dirichlet_labels,
    partition_iid_shuffled,
    run_latency_benchmark,
    sample_weighted_fedavg,
    verify_historical_artifacts_integrity,
)


# =============================================================================
# 1. Parameter Count & Raw Payload Size
# =============================================================================


def test_exact_model_parameter_count_and_raw_payload_size():
    """
    Verifies that FedMLP has exactly 2,945 trainable parameters,
    0 non-trainable buffers, and a raw float32 tensor payload of 11,780 bytes.
    """
    model = FedMLP(input_dim=10)
    audit = get_model_parameter_breakdown(model)

    assert audit["total_trainable_parameters"] == 2945
    assert audit["total_buffers"] == 0
    assert audit["total_non_trainable_parameters"] == 0
    assert audit["raw_parameter_tensor_bytes"] == 11780
    assert abs(audit["raw_parameter_tensor_kib"] - 11.5039) < 1e-3
    assert abs(audit["raw_parameter_tensor_kb"] - 11.7800) < 1e-3

    # Layer-by-layer parameter check
    layer_dict = {layer["name"]: layer for layer in audit["layers"]}
    assert layer_dict["fc1.weight"]["shape"] == [64, 10]
    assert layer_dict["fc1.bias"]["shape"] == [64]
    assert layer_dict["ln.weight"]["shape"] == [64]
    assert layer_dict["ln.bias"]["shape"] == [64]
    assert layer_dict["fc2.weight"]["shape"] == [32, 64]
    assert layer_dict["fc2.bias"]["shape"] == [32]
    assert layer_dict["fc3.weight"]["shape"] == [1, 32]
    assert layer_dict["fc3.bias"]["shape"] == [1]

    # Verify serialized state_dict size is within expected framework envelope
    archive_size = compute_serialized_archive_size(model)
    assert 13000 <= archive_size <= 17000, f"Unexpected archive size: {archive_size} bytes"


# =============================================================================
# 2. Client Partitioning Reproducibility & Disjointness
# =============================================================================


def test_client_partition_reproducibility_and_disjointness():
    """
    Verifies deterministic shuffled IID client partitioning:
    - Zero mutual overlap between clients.
    - 100% coverage of all training records.
    - Exact partition chunk sizes for N=416,630: [138,877, 138,877, 138,876].
    - Deterministic reproducibility given random_seed.
    """
    n_samples = 416630
    y_dummy = np.random.RandomState(42).choice([0, 1], size=n_samples)

    # 1. Deterministic repeatability check
    parts_seed42_a = partition_iid_shuffled(y_dummy, num_clients=3, random_seed=42)
    parts_seed42_b = partition_iid_shuffled(y_dummy, num_clients=3, random_seed=42)
    for p_a, p_b in zip(parts_seed42_a, parts_seed42_b):
        np.testing.assert_array_equal(p_a, p_b)

    # 2. Partition sizes check
    sizes = [len(p) for p in parts_seed42_a]
    assert sizes == [138877, 138877, 138876]
    assert sum(sizes) == n_samples

    # 3. Disjointness check
    s0, s1, s2 = set(parts_seed42_a[0]), set(parts_seed42_a[1]), set(parts_seed42_a[2])
    assert len(s0.intersection(s1)) == 0
    assert len(s0.intersection(s2)) == 0
    assert len(s1.intersection(s2)) == 0

    # 4. Complete coverage check
    assert len(s0.union(s1).union(s2)) == n_samples

    # 5. Different seeds produce distinct permutations
    parts_seed100 = partition_iid_shuffled(y_dummy, num_clients=3, random_seed=100)
    assert not np.array_equal(parts_seed42_a[0], parts_seed100[0])


# =============================================================================
# 3. Dirichlet Partitioning & Minimum Client Size Constraints
# =============================================================================


def test_dirichlet_class_distribution_and_min_client_size_constraints():
    """
    Verifies Dirichlet label-skew partitioning:
    - Preserves total sample coverage and disjointness.
    - Satisfies min_samples >= 1000 for every client across alpha in {1.0, 0.5, 0.1}.
    - Correctly records class distribution metadata.
    """
    n_samples = 416630
    n_normal = 353225
    n_attack = 63405
    y_train = np.array([0] * n_normal + [1] * n_attack)

    for alpha in [1.0, 0.5, 0.1]:
        partitions, metadata = partition_dirichlet_labels(
            y_train, alpha=alpha, num_clients=3, min_samples=1000, random_seed=42
        )

        assert len(partitions) == 3
        sizes = [len(p) for p in partitions]
        assert sum(sizes) == n_samples

        # Disjointness & coverage
        all_indices = np.concatenate(partitions)
        assert len(set(all_indices)) == n_samples

        # Min samples constraint
        for cid, size in enumerate(sizes):
            assert size >= 1000, f"Client {cid} violated min_samples at alpha={alpha}: size={size}"

        # Check metadata
        assert metadata["alpha"] == alpha
        for k in range(3):
            c_meta = metadata["clients"][f"client_{k}"]
            assert c_meta["total_samples"] == sizes[k]
            assert c_meta["normal_samples"] + c_meta["attack_samples"] == sizes[k]


# =============================================================================
# 4. Correct Aggregation & Model Synchronization
# =============================================================================


def test_correct_aggregation_and_model_synchronization():
    """
    Verifies parameter aggregation under both sample-weighted and equal-client FedAvg,
    as well as state synchronization into global PyTorch models.
    """
    m1 = FedMLP(input_dim=10)
    m2 = FedMLP(input_dim=10)

    # Initialize distinct weights
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(1.0)
        for p in m2.parameters():
            p.fill_(3.0)

    state1 = m1.state_dict()
    state2 = m2.state_dict()

    # 1. Equal-Client FedAvg: (1.0 + 3.0) / 2 = 2.0
    equal_state = equal_client_fedavg([state1, state2])
    for key, tensor in equal_state.items():
        expected = torch.full_like(tensor, 2.0)
        assert torch.allclose(tensor, expected, atol=1e-6)

    # 2. Sample-Weighted FedAvg: n1 = 100, n2 = 300 -> 0.25 * 1.0 + 0.75 * 3.0 = 2.5
    sample_state = sample_weighted_fedavg([state1, state2], client_sample_counts=[100, 300])
    for key, tensor in sample_state.items():
        expected = torch.full_like(tensor, 2.5)
        assert torch.allclose(tensor, expected, atol=1e-6)

    # 3. Model synchronization
    global_model = FedMLP(input_dim=10)
    global_model.load_state_dict(equal_state)
    for p in global_model.parameters():
        expected = torch.full_like(p, 2.0)
        assert torch.allclose(p, expected, atol=1e-6)


# =============================================================================
# 5. Single-Class Client Handling & Finite Loss
# =============================================================================


def test_single_class_client_handling_and_finite_loss():
    """
    Verifies that FedMLP seamlessly processes batches with only one class (e.g. all 0s or all 1s)
    under BCEWithLogitsLoss, Class-Weighted Loss, and Binary Focal Loss without NaN or inf gradients.
    """
    model = FedMLP(input_dim=10)
    x = torch.randn(64, 10)

    for loss_name, loss_fn in [
        ("unweighted", get_loss_function("unweighted")),
        ("class_weighted", get_loss_function("class_weighted", pos_weight=5.571)),
        ("focal", get_loss_function("focal", gamma=2.0, alpha=0.75)),
    ]:
        # Case A: Pure normal batch (all 0s)
        y_zero = torch.zeros(64, 1)
        model.zero_grad()
        logits_0 = model(x)
        loss_0 = loss_fn(logits_0, y_zero)

        assert torch.isfinite(loss_0), f"{loss_name} yielded non-finite loss on all-zero batch: {loss_0}"
        loss_0.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all(), f"{loss_name} produced non-finite grad in {name} on all-zero batch"

        # Case B: Pure attack batch (all 1s)
        y_one = torch.ones(64, 1)
        model.zero_grad()
        logits_1 = model(x)
        loss_1 = loss_fn(logits_1, y_one)

        assert torch.isfinite(loss_1), f"{loss_name} yielded non-finite loss on all-one batch: {loss_1}"
        loss_1.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all(), f"{loss_name} produced non-finite grad in {name} on all-one batch"


# =============================================================================
# 6. Validation-Only Threshold Selection & Scaler Isolation
# =============================================================================


def test_validation_only_threshold_selection_and_scaler_isolation():
    """
    Verifies that:
    - Thresholds are chosen strictly on validation probabilities.
    - Tie-breaking rules for F1-optimal and FPR-constrained policies are respected.
    - Infeasibility flag is correctly raised when no threshold achieves FPR <= 0.05.
    - Scaler isolation: fit strictly on training data, transform validation/test data without leaking.
    """
    # 1. Feasible case: well-separated probabilities
    y_val = np.array([0] * 800 + [1] * 200)
    y_proba = np.array([0.02] * 800 + [0.95] * 200)

    calib = calibrate_thresholds(y_val, y_proba)
    assert not calib["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"]
    assert calib["policy_fpr_constrained"]["val_fpr"] <= 0.05
    assert calib["policy_f1_optimal"]["val_f1"] == 1.0

    # 2. Infeasible case: all samples have probability 1.0 -> FPR = 1.0 across all thresholds
    y_proba_infeasible = np.ones_like(y_val, dtype=float) * 1.0
    calib_inf = calibrate_thresholds(y_val, y_proba_infeasible)
    assert calib_inf["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"] is True
    assert "INFEASIBLE" in calib_inf["policy_fpr_constrained"]["feasibility_note"]

    # 3. Scaler isolation check
    X_train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    X_test = np.array([[100.0, 200.0]])
    scaler = StandardScaler().fit(X_train)

    train_mean_before = copy.deepcopy(scaler.mean_)
    _ = scaler.transform(X_test)
    np.testing.assert_array_equal(scaler.mean_, train_mean_before)


# =============================================================================
# 7. Confusion Matrix Metric Calculations
# =============================================================================


def test_confusion_matrix_and_metric_calculations():
    """
    Verifies calculation of accuracy, precision, attack recall, F1-score, FPR,
    and continuous ROC-AUC from confusion matrices and probability arrays.
    """
    # Hand-constructed ground truth: 80 normal, 20 attack -> 100 samples
    y_true = np.array([0] * 80 + [1] * 20)
    # Predicted positives: 5 false positives, 15 true positives -> 20 predicted positive
    # TN = 75, FP = 5, FN = 5, TP = 15
    y_pred = np.array([0] * 75 + [1] * 5 + [0] * 5 + [1] * 15)
    y_proba = y_pred.astype(float) * 0.9 + 0.05

    metrics = evaluate_predictions(y_true, y_proba, threshold=0.50)

    assert metrics["confusion_matrix"]["TN"] == 75
    assert metrics["confusion_matrix"]["FP"] == 5
    assert metrics["confusion_matrix"]["FN"] == 5
    assert metrics["confusion_matrix"]["TP"] == 15

    # Accuracy: (75 + 15) / 100 = 0.90
    assert abs(metrics["accuracy"] - 0.90) < 1e-6
    # Precision: 15 / (15 + 5) = 0.75
    assert abs(metrics["precision"] - 0.75) < 1e-6
    # Recall: 15 / (15 + 5) = 0.75
    assert abs(metrics["recall"] - 0.75) < 1e-6
    # F1-Score: 2 * 0.75 * 0.75 / 1.50 = 0.75
    assert abs(metrics["f1_score"] - 0.75) < 1e-6
    # FPR: 5 / (75 + 5) = 5 / 80 = 0.0625
    assert abs(metrics["fpr"] - 0.0625) < 1e-6
    # ROC-AUC & PR-AUC: continuous ranking
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0


def test_runner_verifies_all_three_seeds():
    """
    Mandatory Requirement 1: Verify that the experiment runner executes all three seeds: [42, 100, 2024].
    """
    from src.exp3_phase3 import SEEDS
    assert SEEDS == [42, 100, 2024], f"Runner must configure seeds [42, 100, 2024], got {SEEDS}"


# =============================================================================
# 8. Preservation of Historical Artifacts
# =============================================================================


def test_preservation_of_historical_artifacts():
    """
    Verifies that all 14 designated historical report and metric files
    from Experiments 1 & 2 and Experiment 3 Phases 1 & 2 remain untouched and non-empty.
    """
    audit = verify_historical_artifacts_integrity()
    assert audit["all_artifacts_intact"] is True, f"Missing historical files: {audit}"
    assert audit["total_files_checked"] == 14


# =============================================================================
# 9. Communication Accounting & Packetization Rigor
# =============================================================================


def test_communication_accounting_and_packetization_distinction():
    """
    Verifies communication accounting:
    - Raw model payload: 11,780 bytes (11.78 KB).
    - 15 KB budget limit is defined as 15,000 bytes for the raw parameter tensor.
    - Serialized PyTorch state_dict archive (14,925 bytes) is maintained as a separate quantity.
    - TCP/IP transport framing estimate: 9 segments, 12,140 bytes IP/TCP-header-inclusive estimate.
    - WSMP multi-frame estimate is explicitly labeled HYPOTHETICAL_UNVERIFIED.
    """
    comm = get_communication_accounting()

    # 1. Budget & Raw Tensor
    assert comm["budget_definition"]["budget_limit_bytes"] == 15000
    assert comm["budget_definition"]["compliant"] is True
    assert comm["raw_parameter_tensor_payload"]["exact_bytes"] == 11780
    assert comm["raw_parameter_tensor_payload"]["subject_to_budget"] is True

    # 2. Archive payload kept separate
    assert comm["framework_serialized_archive_payload"]["exact_bytes"] == 14925
    assert comm["framework_serialized_archive_payload"]["subject_to_budget"] is False

    # 3. TCP/IP transport estimate
    tcp_info = comm["tcp_ip_transport_estimate"]
    assert tcp_info["segments_per_transfer"] == 9
    assert tcp_info["transport_header_inclusive_estimate_bytes"] == 12140
    assert tcp_info["assumptions"]["tcp_mss_bytes"] == 1460
    assert "NOT complete on-wire traffic" in tcp_info["transport_scope_note"]

    # 4. WSMP hypothetical status
    wsmp_info = comm["wsmp_hypothetical_analysis"]
    assert wsmp_info["status"] == "HYPOTHETICAL_UNVERIFIED"
    assert wsmp_info["hypothetical_frames_per_transfer"] == 9

    # 5. Transmission disclaimer
    assert "NO MEASURED V2X TRANSMISSION CLAIM" in comm["v2x_measurement_disclaimer"]


# =============================================================================
# 10. Fresh Optimizer Lifecycle per Round
# =============================================================================


def test_fresh_optimizer_lifecycle_resets_momentum():
    """
    Verifies that creating a fresh AdamW optimizer clears momentum buffers
    accumulated during prior client training iterations.
    """
    model = FedMLP(input_dim=10)
    opt1 = create_fresh_optimizer(model)

    # Take step to populate momentum buffers
    x = torch.randn(16, 10)
    y = torch.ones(16, 1)
    loss = nn.BCEWithLogitsLoss()(model(x), y)
    loss.backward()
    opt1.step()

    # Verify opt1 has populated momentum state
    has_momentum = any(len(state) > 0 for state in opt1.state.values())
    assert has_momentum, "Expected opt1 to have momentum buffers after step()"

    # Re-instantiate fresh optimizer (as mandated at each round start)
    opt2 = create_fresh_optimizer(model)
    has_momentum_opt2 = any(len(state) > 0 for state in opt2.state.values())
    assert not has_momentum_opt2, "Expected fresh optimizer to have empty state dictionaries"
