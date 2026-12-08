"""
Experiment 3 - Phase 3: Nonlinear Federated Learning for IoV Attack Detection.
Script ID: EXP-03-PHASE-3-IMPLEMENTATION
Version: v2.1

Implements the verified Fed-MLP architecture, deterministic IID/Dirichlet partitioning,
FedAvg aggregation (sample-weighted and equal-client), dual validation-threshold policies,
and single-frame latency benchmarks with CPU thread-count control.

Planning Spec: artifacts/experiment_3/phase3/planning_v2_1/research_plan_v2_1.md
Preserves all historical artifacts from Experiments 1 & 2 and Experiment 3 Phases 1 & 2.
"""

from __future__ import annotations

import copy
import io
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.chronological_eval import (
    compute_zero_overlap_subset,
    extract_active_chronological_data,
)
from src.utils import ensure_dir, setup_logger

logger = setup_logger("exp3_phase3")

PHASE3_DIR = config.ARTIFACTS_DIR / "experiment_3" / "phase3"
PRE_TRAINING_VAL_DIR = PHASE3_DIR / "pre_training_validation"

SEEDS = [42, 100, 2024]

CAN_FEATURES = [
    "CAN_ID",
    "DLC",
    "DATA_0",
    "DATA_1",
    "DATA_2",
    "DATA_3",
    "DATA_4",
    "DATA_5",
    "DATA_6",
    "DATA_7",
]


# =============================================================================
# 1. Candidate Architecture: Fed-MLP
# =============================================================================


class FedMLP(nn.Module):
    """
    Compact Multi-Layer Perceptron for CAN frame misbehavior detection.

    Architecture (verified 2,945 trainable parameters):
    - fc1: Linear(10, 64) -> 640 weights + 64 biases = 704
    - ln: LayerNorm(64)   -> 64 scale (gamma) + 64 bias (beta) = 128 (0 running buffers)
    - act1: ReLU()
    - dropout: Dropout(p=0.1)
    - fc2: Linear(64, 32) -> 2048 weights + 32 biases = 2080
    - act2: ReLU()
    - fc3: Linear(32, 1)  -> 32 weights + 1 bias = 33
    Total: 704 + 128 + 2080 + 33 = 2,945 trainable float32 parameters.
    """

    def __init__(self, input_dim: int = 10, dropout_rate: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.fc1 = nn.Linear(input_dim, 64)
        self.ln = nn.LayerNorm(64)
        self.act1 = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(64, 32)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits of shape (N, 1)."""
        x = self.fc1(x)
        x = self.ln(x)
        x = self.act1(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.act2(x)
        x = self.fc3(x)
        return x

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes continuous positive-class probabilities under inference mode.
        Safe for both training and evaluation contexts.
        """
        was_training = self.training
        self.eval()
        with torch.inference_mode():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
        if was_training:
            self.train()
        return probs


def get_model_parameter_breakdown(model: nn.Module) -> Dict[str, Any]:
    """
    Computes exact parameter counts, shapes, and layer breakdown.
    Verifies that total parameters match 2,945 and non-trainable buffers are 0.
    """
    layer_info = []
    total_trainable = 0
    total_non_trainable = 0

    for name, param in model.named_parameters():
        numel = param.numel()
        if param.requires_grad:
            total_trainable += numel
        else:
            total_non_trainable += numel
        layer_info.append({
            "name": name,
            "shape": list(param.shape),
            "numel": numel,
            "requires_grad": param.requires_grad,
            "dtype": str(param.dtype),
        })

    buffer_info = []
    total_buffers = 0
    for name, buf in model.named_buffers():
        numel = buf.numel()
        total_buffers += numel
        buffer_info.append({
            "name": name,
            "shape": list(buf.shape),
            "numel": numel,
            "dtype": str(buf.dtype),
        })

    raw_payload_bytes = total_trainable * 4  # float32 = 4 bytes

    return {
        "layers": layer_info,
        "buffers": buffer_info,
        "total_trainable_parameters": total_trainable,
        "total_non_trainable_parameters": total_non_trainable,
        "total_buffers": total_buffers,
        "raw_parameter_tensor_bytes": raw_payload_bytes,
        "raw_parameter_tensor_kib": raw_payload_bytes / 1024.0,
        "raw_parameter_tensor_kb": raw_payload_bytes / 1000.0,
        "target_parameter_count": 2945,
        "parameter_count_matches": total_trainable == 2945,
        "zero_buffers_verified": total_buffers == 0,
    }


def compute_serialized_archive_size(model: nn.Module) -> int:
    """Computes exact byte size of PyTorch state_dict serialized archive."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes


# =============================================================================
# 2. Loss Functions: Unweighted, Class-Weighted, and Binary Focal Loss
# =============================================================================


class BinaryFocalLoss(nn.Module):
    """
    Numerically stable Binary Focal Loss for imbalanced binary classification.
    FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)
    where alpha_t = alpha if y=1 else (1 - alpha).
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.75, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Align target shape with logits (N, 1) or (N,)
        targets = targets.view_as(logits).float()
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal_weight = alpha_t * torch.pow((1.0 - p_t).clamp(min=0.0, max=1.0), self.gamma)
        loss = focal_weight * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def get_loss_function(
    loss_type: str,
    pos_weight: Optional[float] = None,
    gamma: float = 2.0,
    alpha: float = 0.75,
) -> nn.Module:
    """
    Factory for Phase 3 loss functions:
    - 'unweighted': BCEWithLogitsLoss()
    - 'class_weighted': BCEWithLogitsLoss(pos_weight=pos_weight)
    - 'focal': BinaryFocalLoss(gamma=gamma, alpha=alpha)
    """
    loss_type = loss_type.lower()
    if loss_type in ("unweighted", "bce"):
        return nn.BCEWithLogitsLoss(reduction="mean")
    elif loss_type in ("class_weighted", "weighted"):
        if pos_weight is None:
            raise ValueError("pos_weight must be specified for class_weighted loss")
        pw_tensor = torch.tensor([float(pos_weight)], dtype=torch.float32)
        return nn.BCEWithLogitsLoss(pos_weight=pw_tensor, reduction="mean")
    elif loss_type in ("focal", "binary_focal"):
        return BinaryFocalLoss(gamma=gamma, alpha=alpha, reduction="mean")
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")


# =============================================================================
# 3. Client Partitioning: Deterministic Shuffled IID and Dirichlet Non-IID
# =============================================================================


def partition_iid_shuffled(
    y_train: np.ndarray,
    num_clients: int = 3,
    random_seed: int = 42,
) -> List[np.ndarray]:
    """
    Deterministically shuffles training indices using the configured seed before
    assigning approximately equal-sized IID client partitions.

    Guarantees:
    - Zero mutual overlap between client partitions.
    - 100% coverage of all training records.
    - Slices for 416,630 samples: [138,877, 138,877, 138,876].
    - Deterministic reproducibility given random_seed.
    """
    n_samples = len(y_train)
    indices = np.arange(n_samples)
    rng = np.random.RandomState(random_seed)
    rng.shuffle(indices)

    client_partitions = [np.array(p, dtype=np.int64) for p in np.array_split(indices, num_clients)]
    return client_partitions


def partition_dirichlet_labels(
    y_train: np.ndarray,
    alpha: float,
    num_clients: int = 3,
    min_samples: int = 1000,
    random_seed: int = 42,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """
    Label-distribution Dirichlet allocation for non-IID partitioning.

    Guarantees:
    - Draws client proportions q_c ~ Dir(alpha * 1_K) per class.
    - Assigns rounding remainders to Client 0.
    - Re-samples if any client size is < min_samples (up to 200 attempts).
    - Preserves pairwise disjointness and complete coverage.
    - Deterministic across seeds.
    """
    rng = np.random.RandomState(random_seed)
    n_samples = len(y_train)
    classes = np.unique(y_train)

    class_indices: Dict[int, np.ndarray] = {}
    for c in classes:
        idx = np.where(y_train == c)[0]
        rng.shuffle(idx)
        class_indices[int(c)] = idx

    best_proportions: Dict[int, List[float]] = {}
    client_idx_map: Dict[int, List[int]] = {k: [] for k in range(num_clients)}

    for attempt in range(200):
        temp_proportions: Dict[int, List[float]] = {}
        temp_client_idx: Dict[int, List[int]] = {k: [] for k in range(num_clients)}

        for c in classes:
            q_c = rng.dirichlet(np.repeat(alpha, num_clients))
            temp_proportions[int(c)] = q_c.tolist()

            idx_c = class_indices[int(c)]
            n_c = len(idx_c)
            counts = (q_c * n_c).astype(int)
            counts[0] += n_c - counts.sum()  # assign rounding remainder to client 0

            start = 0
            for k in range(num_clients):
                end = start + counts[k]
                temp_client_idx[k].extend(idx_c[start:end])
                start = end

        client_sizes = [len(temp_client_idx[k]) for k in range(num_clients)]
        if all(s >= min_samples for s in client_sizes) or attempt == 199:
            best_proportions = temp_proportions
            client_idx_map = temp_client_idx
            break

    client_partitions: List[np.ndarray] = []
    metadata: Dict[str, Any] = {
        "alpha": alpha,
        "num_clients": num_clients,
        "random_seed": random_seed,
        "total_samples": n_samples,
        "min_samples_constraint": min_samples,
        "dirichlet_proportions": best_proportions,
        "clients": {},
    }

    all_assigned: List[int] = []
    for k in range(num_clients):
        c_indices = np.array(client_idx_map[k], dtype=np.int64)
        rng.shuffle(c_indices)
        client_partitions.append(c_indices)
        all_assigned.extend(c_indices.tolist())

        c_labels = y_train[c_indices]
        normal_cnt = int(np.sum(c_labels == 0))
        attack_cnt = int(np.sum(c_labels == 1))
        metadata["clients"][f"client_{k}"] = {
            "total_samples": len(c_indices),
            "normal_samples": normal_cnt,
            "attack_samples": attack_cnt,
            "attack_ratio": float(attack_cnt / len(c_indices)) if len(c_indices) > 0 else 0.0,
        }

    # Integrity verification
    assert len(all_assigned) == n_samples, f"Sample count mismatch: {len(all_assigned)} vs {n_samples}"
    assert len(set(all_assigned)) == n_samples, "Duplicate sample assignment detected!"

    return client_partitions, metadata


# =============================================================================
# 4. Federated Aggregation & Local Optimizer Lifecycle
# =============================================================================


def sample_weighted_fedavg(
    client_state_dicts: List[Dict[str, torch.Tensor]],
    client_sample_counts: List[int],
) -> Dict[str, torch.Tensor]:
    """
    Standard Federated Averaging: Theta_global = sum((n_k / N) * Theta_k).
    Aggregates all trainable tensors.
    """
    total_samples = sum(client_sample_counts)
    global_dict: Dict[str, torch.Tensor] = {}

    for key in client_state_dicts[0].keys():
        weighted_sum = torch.zeros_like(client_state_dicts[0][key], dtype=torch.float32)
        for state_dict, count in zip(client_state_dicts, client_sample_counts):
            weight = float(count) / float(total_samples)
            weighted_sum += weight * state_dict[key].to(dtype=torch.float32)
        global_dict[key] = weighted_sum

    return global_dict


def equal_client_fedavg(
    client_state_dicts: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """
    Equal-Client Federated Averaging: Theta_global = (1 / K) * sum(Theta_k).
    Aggregates all trainable tensors giving equal voice to each client.
    """
    num_clients = len(client_state_dicts)
    global_dict: Dict[str, torch.Tensor] = {}

    for key in client_state_dicts[0].keys():
        param_sum = torch.zeros_like(client_state_dicts[0][key], dtype=torch.float32)
        for state_dict in client_state_dicts:
            param_sum += state_dict[key].to(dtype=torch.float32)
        global_dict[key] = param_sum / float(num_clients)

    return global_dict


def create_fresh_optimizer(
    model: nn.Module,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """
    Instantiates a fresh AdamW optimizer for a client at the beginning of each round.
    Resetting momentum buffers prevents optimizer divergence from stale momentum
    accumulated prior to parameter aggregation.
    """
    return torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
    )


# =============================================================================
# 5. Dual Validation-Threshold Policies
# =============================================================================


def calibrate_thresholds(
    y_val: np.ndarray,
    y_proba_val: np.ndarray,
    threshold_grid: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Calibrates decision thresholds strictly on validation data (N = 73,524).

    Evaluates across three distinct policies:
    1. Fixed Baseline: theta = 0.50
    2. F1-Optimal (theta*_F1): argmax F1_val(theta)
    3. FPR-Constrained (theta*_FPR<=5%): argmax F1_val(theta) s.t. FPR_val(theta) <= 0.05

    Infeasibility Protocol:
    - If no candidate threshold achieves FPR_val <= 0.05, mark
      "FPR_CONSTRAINT_INFEASIBLE": True.
    - Select argmin FPR_val(theta) strictly as an informational fallback and report
      actual validation FPR (>5%) without falsely claiming compliance.
    """
    if threshold_grid is None:
        threshold_grid = np.linspace(0.01, 0.99, 99)

    records = []
    feasible_records = []

    for th in threshold_grid:
        th = float(np.round(th, 4))
        y_pred = (y_proba_val >= th).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
        prec = float(precision_score(y_val, y_pred, zero_division=0))
        rec = float(recall_score(y_val, y_pred, zero_division=0))
        f1 = float(f1_score(y_val, y_pred, zero_division=0))
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        acc = float(accuracy_score(y_val, y_pred))

        rec_dict = {
            "threshold": th,
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "fpr": fpr,
            "accuracy": acc,
            "distance_from_half": abs(th - 0.50),
        }
        records.append(rec_dict)

        if fpr <= 0.05:
            feasible_records.append(rec_dict)

    # 1. Default threshold 0.50 record
    default_rec = min(records, key=lambda r: abs(r["threshold"] - 0.50))

    # 2. F1-Optimal Policy: max F1 -> min dist to 0.5 -> max precision -> min theta
    sorted_f1 = sorted(
        records,
        key=lambda r: (-r["f1"], r["distance_from_half"], -r["precision"], r["threshold"]),
    )
    best_f1_rec = sorted_f1[0]

    # 3. FPR-Constrained Policy: FPR <= 0.05
    if len(feasible_records) > 0:
        sorted_fpr_feasible = sorted(
            feasible_records,
            key=lambda r: (-r["f1"], r["fpr"], r["distance_from_half"], r["threshold"]),
        )
        best_fpr_rec = sorted_fpr_feasible[0]
        fpr_infeasible = False
    else:
        # Constraint is infeasible: select minimum FPR fallback
        sorted_by_fpr = sorted(
            records,
            key=lambda r: (r["fpr"], -r["f1"], r["distance_from_half"], r["threshold"]),
        )
        best_fpr_rec = sorted_by_fpr[0]
        fpr_infeasible = True

    return {
        "policy_default_050": {
            "threshold": default_rec["threshold"],
            "val_f1": default_rec["f1"],
            "val_precision": default_rec["precision"],
            "val_recall": default_rec["recall"],
            "val_fpr": default_rec["fpr"],
            "val_accuracy": default_rec["accuracy"],
        },
        "policy_f1_optimal": {
            "threshold": best_f1_rec["threshold"],
            "val_f1": best_f1_rec["f1"],
            "val_precision": best_f1_rec["precision"],
            "val_recall": best_f1_rec["recall"],
            "val_fpr": best_f1_rec["fpr"],
            "val_accuracy": best_f1_rec["accuracy"],
        },
        "policy_fpr_constrained": {
            "threshold": best_fpr_rec["threshold"],
            "val_f1": best_fpr_rec["f1"],
            "val_precision": best_fpr_rec["precision"],
            "val_recall": best_fpr_rec["recall"],
            "val_fpr": best_fpr_rec["fpr"],
            "val_accuracy": best_fpr_rec["accuracy"],
            "FPR_CONSTRAINT_INFEASIBLE": fpr_infeasible,
            "feasibility_note": (
                "Constraint FPR <= 5.0% achieved on validation"
                if not fpr_infeasible
                else "INFEASIBLE: No threshold achieved FPR <= 5.0% on validation; fallback to argmin FPR."
            ),
        },
    }


# =============================================================================
# 6. Evaluation Metrics: Continuous Probabilities and Confusion Matrix
# =============================================================================


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Computes confusion matrix, classification metrics, and continuous ROC-AUC.
    Positive class = 1 (Attack). Negative class = 0 (Normal).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float).ravel()
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    # Continuous ROC-AUC & PR-AUC: check if both classes exist in y_true
    if len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, y_proba))
        pr_auc = float(average_precision_score(y_true, y_proba))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return {
        "threshold": float(threshold),
        "total_samples": int(len(y_true)),
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "fpr": fpr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


# =============================================================================
# 7. Single-Frame Inference Latency Benchmark with CPU Thread-Count Control
# =============================================================================


def run_latency_benchmark(
    model: FedMLP,
    scaler: StandardScaler,
    num_warmup: int = 100,
    num_repeats: int = 1000,
) -> Dict[str, Any]:
    """
    Benchmarks single-frame (batch size 1) inference latency under CPU thread-count control.

    Tiers:
    1. Single-Thread: torch.set_num_threads(1) [Simulates isolated ECU execution]
    2. Multi-Thread: torch.set_num_threads(8)  [Simulates domain controller execution]

    Measures:
    - Model-Only Latency: tensor forward pass + sigmoid activation
    - Preprocessing-Inclusive Latency: raw CAN array -> scaler.transform -> tensor -> forward -> sigmoid -> threshold
    """
    sample_raw = np.array([[0x130, 8, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]], dtype=np.float64)
    sample_scaled = scaler.transform(sample_raw).astype(np.float32)
    sample_tensor = torch.from_numpy(sample_scaled)

    original_threads = torch.get_num_threads()
    benchmark_results: Dict[str, Any] = {
        "benchmark_environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "original_num_threads": original_threads,
        },
        "warmup_iterations": num_warmup,
        "timed_repetitions": num_repeats,
        "batch_size": 1,
        "results_by_thread_tier": {},
        "automotive_ecu_disclaimer": (
            "Desktop CPU latency (AMD64) is reported for relative algorithmic comparison and "
            "does NOT directly establish execution latency on embedded automotive ECUs (e.g. ARM "
            "Cortex-M/R or AURIX TriCore) due to differences in microarchitecture, clock rates, "
            "memory bandwidth, and cache hierarchy."
        ),
    }

    try:
        for n_threads in [1, 8]:
            torch.set_num_threads(n_threads)
            model.eval()

            # Warm-up model-only
            with torch.inference_mode():
                for _ in range(num_warmup):
                    _ = torch.sigmoid(model(sample_tensor))

            # Timed repetitions: Model-Only
            model_only_times = []
            with torch.inference_mode():
                for _ in range(num_repeats):
                    t0 = time.perf_counter()
                    _ = torch.sigmoid(model(sample_tensor))
                    t1 = time.perf_counter()
                    model_only_times.append((t1 - t0) * 1e6)  # microseconds

            # Warm-up preprocessing-inclusive
            with torch.inference_mode():
                for _ in range(num_warmup):
                    x_sc = scaler.transform(sample_raw).astype(np.float32)
                    t_in = torch.from_numpy(x_sc)
                    prob = float(torch.sigmoid(model(t_in))[0, 0])
                    _ = prob >= 0.50

            # Timed repetitions: Preprocessing-Inclusive
            preproc_times = []
            with torch.inference_mode():
                for _ in range(num_repeats):
                    t0 = time.perf_counter()
                    x_sc = scaler.transform(sample_raw).astype(np.float32)
                    t_in = torch.from_numpy(x_sc)
                    prob = float(torch.sigmoid(model(t_in))[0, 0])
                    _ = prob >= 0.50
                    t1 = time.perf_counter()
                    preproc_times.append((t1 - t0) * 1e6)

            tier_name = f"threads_{n_threads}"
            benchmark_results["results_by_thread_tier"][tier_name] = {
                "num_threads": n_threads,
                "model_only": {
                    "median_us": float(np.median(model_only_times)),
                    "p95_us": float(np.percentile(model_only_times, 95)),
                    "mean_us": float(np.mean(model_only_times)),
                    "std_us": float(np.std(model_only_times)),
                    "min_us": float(np.min(model_only_times)),
                    "max_us": float(np.max(model_only_times)),
                },
                "preprocessing_inclusive": {
                    "median_us": float(np.median(preproc_times)),
                    "p95_us": float(np.percentile(preproc_times, 95)),
                    "mean_us": float(np.mean(preproc_times)),
                    "std_us": float(np.std(preproc_times)),
                    "min_us": float(np.min(preproc_times)),
                    "max_us": float(np.max(preproc_times)),
                },
            }
    finally:
        torch.set_num_threads(original_threads)

    return benchmark_results


# =============================================================================
# 8. Communication Accounting & V2X Packetization Analysis
# =============================================================================


def get_communication_accounting() -> Dict[str, Any]:
    """
    Computes communication traffic and resolves V2X packetization accounting.

    Accounting Quantities & Standards:
    1. Budget Target: 15 KB is defined strictly as 15,000 bytes (decimal KB).
    2. Transmitted Representation Subject to Budget:
       - Raw FP32 parameter tensor: 2,945 parameters * 4 bytes = 11,780 bytes (11.780 KB).
         Compliant: 11,780 bytes <= 15,000 bytes.
    3. Separate Framework Archive Representation:
       - Serialized PyTorch state_dict zip archive: 14,925 bytes (14.925 KB).
         Maintained as a separate quantity.
    4. TCP/IP Transport-Layer Assumptions (over Ethernet / C-V2X IP stack):
       - Assumes MTU = 1,500 bytes.
       - Assumes IPv4 header without options = 20 bytes.
       - Assumes TCP header without options = 20 bytes.
       - Resulting TCP Maximum Segment Size (MSS) = 1,460 bytes.
       - Number of segments per transfer: ceil(11,780 / 1,460) = 9 segments.
       - Transport header overhead per transfer: 9 * 40 bytes = 360 bytes.
       - Transport-header-inclusive estimate: 11,780 + 360 = 12,140 bytes.
       - EXCLUSIONS: 12,140 bytes is an IP/TCP-header-inclusive estimate, NOT complete
         on-wire traffic. Excluded: Data link layer / Ethernet framing (38 bytes per frame:
         14B header + 4B FCS + 8B preamble/SFD + 12B inter-packet gap), 802.11p / C-V2X
         MAC/PHY encapsulation, TCP handshake (SYN/ACK), connection teardown (FIN/ACK),
         TCP acknowledgment packets from receiver, TCP options (SACK, timestamps), ARP,
         and physical wireless retransmissions.
    5. IEEE 1609.3 WSMP (WAVE Short Message Protocol):
       - WSMP is a single-datagram protocol without native transport-layer fragmentation.
       - Multi-frame estimates are HYPOTHETICAL ONLY: No standard upper-layer segmentation
         mechanism (e.g. WTP or custom framing) has been specified or benchmarked on hardware.
       - The 9-frame estimate is NOT a verified IEEE 1609.3 result.
    6. Transmission Overhead Boundary:
       - NO MEASURED V2X TRANSMISSION CLAIM: No physical wireless RF transmissions were
         conducted. Figures are analytical estimates based on nominal payload sizes.
    """
    raw_bytes = 2945 * 4  # 11,780 bytes
    raw_kib = raw_bytes / 1024.0
    raw_kb = raw_bytes / 1000.0

    archive_bytes = 14925
    archive_kib = archive_bytes / 1024.0
    archive_kb = archive_bytes / 1000.0

    # Per round (3 clients)
    client_upload_1_round = raw_bytes
    total_upload_1_round = raw_bytes * 3
    total_broadcast_1_round = raw_bytes * 3
    round_traffic_raw = total_upload_1_round + total_broadcast_1_round

    # 3 rounds cumulative
    cum_upload_3_rounds = total_upload_1_round * 3
    cum_broadcast_3_rounds = total_broadcast_1_round * 3
    grand_total_raw = cum_upload_3_rounds + cum_broadcast_3_rounds

    # TCP/IP packetization
    tcp_mss = 1460
    tcp_segments_per_transfer = int(np.ceil(raw_bytes / tcp_mss))  # 9
    tcp_header_overhead_per_transfer = tcp_segments_per_transfer * 40  # 360 B
    transport_header_inclusive_tcp_bytes = raw_bytes + tcp_header_overhead_per_transfer  # 12,140 B

    # WSMP hypothetical calculation
    wsmp_hypothetical_segment_payload = 1380
    wsmp_hypothetical_frames = int(np.ceil(raw_bytes / wsmp_hypothetical_segment_payload))  # 9
    wsmp_hypothetical_header_overhead = wsmp_hypothetical_frames * 8  # 72 B
    wsmp_hypothetical_total_bytes = raw_bytes + wsmp_hypothetical_header_overhead  # 11,852 B

    return {
        "budget_definition": {
            "budget_limit_bytes": 15000,
            "budget_limit_decimal_kb": 15.0,
            "target_representation": "Raw contiguous FP32 parameter tensor payload",
            "compliant": raw_bytes <= 15000,
        },
        "raw_parameter_tensor_payload": {
            "exact_bytes": raw_bytes,
            "binary_kib": float(np.round(raw_kib, 4)),
            "decimal_kb": float(np.round(raw_kb, 4)),
            "subject_to_budget": True,
        },
        "framework_serialized_archive_payload": {
            "exact_bytes": archive_bytes,
            "binary_kib": float(np.round(archive_kib, 4)),
            "decimal_kb": float(np.round(archive_kb, 4)),
            "subject_to_budget": False,
            "note": "Maintained as a separate quantity from raw parameter tensor.",
        },
        "tcp_ip_transport_estimate": {
            "assumptions": {
                "mtu_bytes": 1500,
                "ip_header_bytes": 20,
                "tcp_header_bytes": 20,
                "tcp_mss_bytes": tcp_mss,
            },
            "segments_per_transfer": tcp_segments_per_transfer,
            "ip_tcp_header_overhead_bytes": tcp_header_overhead_per_transfer,
            "transport_header_inclusive_estimate_bytes": transport_header_inclusive_tcp_bytes,
            "transport_scope_note": (
                "12,140 bytes is an IP/TCP-header-inclusive estimate, NOT complete on-wire traffic. "
                "Excludes Ethernet framing (38B/frame), 802.11p/C-V2X MAC/PHY preambles, TCP ACKs, "
                "handshake, teardown, TCP options, ARP, and wireless retransmissions."
            ),
        },
        "wsmp_hypothetical_analysis": {
            "status": "HYPOTHETICAL_UNVERIFIED",
            "reason": (
                "IEEE 1609.3 WSMP has no native transport fragmentation mechanism. Any multi-frame "
                "calculation requires a specified upper-layer segmentation protocol that is not part "
                "of standard WSMP and has not been tested on hardware."
            ),
            "hypothetical_segment_payload_bytes": wsmp_hypothetical_segment_payload,
            "hypothetical_frames_per_transfer": wsmp_hypothetical_frames,
            "hypothetical_header_overhead_bytes": wsmp_hypothetical_header_overhead,
            "hypothetical_total_bytes": wsmp_hypothetical_total_bytes,
        },
        "v2x_measurement_disclaimer": (
            "NO MEASURED V2X TRANSMISSION CLAIM: No physical wireless RF transmissions were "
            "conducted or measured. All values are analytical estimates based on nominal payload sizes."
        ),
        "multi_round_traffic_accounting_raw_tensors": {
            "single_round_3_clients": {
                "upload_bytes": total_upload_1_round,
                "download_bytes": total_broadcast_1_round,
                "total_raw_bytes": round_traffic_raw,
                "total_raw_kb": round_traffic_raw / 1000.0,
            },
            "cumulative_3_rounds_3_clients": {
                "cumulative_upload_bytes": cum_upload_3_rounds,
                "cumulative_download_bytes": cum_broadcast_3_rounds,
                "grand_total_raw_bytes": grand_total_raw,
                "grand_total_raw_kb": grand_total_raw / 1000.0,
                "initial_round_0_broadcast_bytes": total_broadcast_1_round,
                "grand_total_with_round_0_bytes": grand_total_raw + total_broadcast_1_round,
            },
        },
    }


# =============================================================================
# 9. Preservation & Pre-Training Validation Checker
# =============================================================================


def verify_historical_artifacts_integrity() -> Dict[str, Any]:
    """
    Verifies that all historical files from Experiments 1 & 2 and Experiment 3
    Phases 1 & 2 exist and are non-empty.
    """
    artifacts_dir = config.ARTIFACTS_DIR

    expected_files = [
        # Experiment 1
        artifacts_dir / "chronological_evaluation" / "chronological_evaluation_metrics.json",
        artifacts_dir / "chronological_evaluation" / "chronological_audit_report.json",
        # Overfitting Audit
        artifacts_dir / "overfitting_audit" / "overfitting_generalization_report.json",
        artifacts_dir / "overfitting_audit" / "train_test_gap_analysis.json",
        # Experiment 2
        artifacts_dir / "non_iid_evaluation" / "consolidated_report.json",
        artifacts_dir / "non_iid_evaluation" / "non_iid_metrics.json",
        # Experiment 3 Phase 1
        artifacts_dir / "experiment_3" / "baseline_reproduction_metrics.json",
        artifacts_dir / "experiment_3" / "baseline_reproduction_report.json",
        # Experiment 3 Phase 2
        artifacts_dir / "experiment_3" / "phase2" / "phase2_metrics.json",
        artifacts_dir / "experiment_3" / "phase2" / "phase2_report.json",
        artifacts_dir / "experiment_3" / "phase2" / "audit_v1" / "audit_report.json",
        # Experiment 3 Phase 3 Planning v2.1
        artifacts_dir / "experiment_3" / "phase3" / "planning_v2_1" / "research_plan_v2_1.md",
        artifacts_dir / "experiment_3" / "phase3" / "planning_v2_1" / "candidate_architecture_spec_v2_1.json",
        artifacts_dir / "experiment_3" / "phase3" / "planning_v2_1" / "experimental_protocol_spec_v2_1.json",
    ]

    results = []
    all_intact = True

    for p in expected_files:
        exists = p.exists()
        size = p.stat().st_size if exists else 0
        is_valid = exists and size > 0
        if not is_valid:
            all_intact = False
        results.append({
            "path": str(p),
            "exists": exists,
            "size_bytes": size,
            "intact": is_valid,
        })

    return {
        "all_artifacts_intact": all_intact,
        "total_files_checked": len(expected_files),
        "files": results,
    }


def run_pre_training_validation() -> Dict[str, Any]:
    """
    Executes programmatic validation across all Phase 3 infrastructure modules
    prior to any model training.
    """
    logger.info("Starting Experiment 3 Phase 3 pre-training validation checks...")

    # 1. Model architecture verification
    model = FedMLP(input_dim=10)
    param_audit = get_model_parameter_breakdown(model)

    # 2. Communication accounting verification
    comm_audit = get_communication_accounting()

    # 3. Partitioning test with synthetic dummy array
    dummy_y = np.array([0] * 353225 + [1] * 63405)  # exact training subset counts
    iid_partitions = partition_iid_shuffled(dummy_y, num_clients=3, random_seed=42)
    iid_sizes = [len(p) for p in iid_partitions]
    iid_disjoint = len(set(np.concatenate(iid_partitions))) == len(dummy_y)

    dirichlet_partitions, dirichlet_meta = partition_dirichlet_labels(
        dummy_y, alpha=0.5, num_clients=3, min_samples=1000, random_seed=42
    )
    dir_sizes = [len(p) for p in dirichlet_partitions]
    dir_disjoint = len(set(np.concatenate(dirichlet_partitions))) == len(dummy_y)

    # 4. Aggregation verification
    m1 = FedMLP(input_dim=10)
    m2 = FedMLP(input_dim=10)
    state1 = copy.deepcopy(m1.state_dict())
    state2 = copy.deepcopy(m2.state_dict())

    equal_state = equal_client_fedavg([state1, state2])
    sample_state = sample_weighted_fedavg([state1, state2], client_sample_counts=[100, 300])

    # 5. Single-class client loss stability
    single_class_y = torch.zeros(128, 1)
    single_class_logits = model(torch.randn(128, 10))
    loss_unweighted = get_loss_function("unweighted")(single_class_logits, single_class_y)
    loss_weighted = get_loss_function("class_weighted", pos_weight=5.571)(single_class_logits, single_class_y)
    loss_focal = get_loss_function("focal", gamma=2.0, alpha=0.75)(single_class_logits, single_class_y)

    finite_losses = (
        torch.isfinite(loss_unweighted).item()
        and torch.isfinite(loss_weighted).item()
        and torch.isfinite(loss_focal).item()
    )

    # 6. Threshold calibration & infeasibility verification
    val_y = np.array([0] * 60000 + [1] * 13524)
    # Case A: Separable probabilities -> Feasible FPR
    val_probs_feasible = np.where(val_y == 1, 0.85, 0.05)
    calib_feasible = calibrate_thresholds(val_y, val_probs_feasible)

    # Case B: All positive predictions (FPR = 1.0 > 0.05 across all thresholds) -> Infeasible FPR
    val_probs_infeasible = np.ones_like(val_y, dtype=float) * 1.0
    calib_infeasible = calibrate_thresholds(val_y, val_probs_infeasible)

    # 7. Historical artifacts integrity
    hist_audit = verify_historical_artifacts_integrity()

    validation_summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "PRE_TRAINING_VALIDATION_COMPLETE",
        "zero_training_guarantee": "No models were trained; all operations were structural and algorithmic validation.",
        "architecture_check": {
            "trainable_parameters": param_audit["total_trainable_parameters"],
            "expected_trainable_parameters": 2945,
            "passed": param_audit["parameter_count_matches"],
            "buffers_count": param_audit["total_buffers"],
            "buffers_passed": param_audit["zero_buffers_verified"],
            "raw_payload_bytes": param_audit["raw_parameter_tensor_bytes"],
            "expected_raw_payload_bytes": 11780,
        },
        "communication_check": {
            "application_layer_budget_bytes": comm_audit["budget_definition"]["budget_limit_bytes"],
            "raw_tensor_bytes": comm_audit["raw_parameter_tensor_payload"]["exact_bytes"],
            "raw_tensor_kb": comm_audit["raw_parameter_tensor_payload"]["decimal_kb"],
            "archive_bytes": comm_audit["framework_serialized_archive_payload"]["exact_bytes"],
            "archive_kb": comm_audit["framework_serialized_archive_payload"]["decimal_kb"],
            "tcp_segments_per_transfer": comm_audit["tcp_ip_transport_estimate"]["segments_per_transfer"],
            "tcp_transport_header_inclusive_bytes": comm_audit["tcp_ip_transport_estimate"]["transport_header_inclusive_estimate_bytes"],
            "wsmp_hypothetical_frames": comm_audit["wsmp_hypothetical_analysis"]["hypothetical_frames_per_transfer"],
            "wsmp_status": comm_audit["wsmp_hypothetical_analysis"]["status"],
            "passed": comm_audit["budget_definition"]["compliant"],
        },
        "partitioning_check": {
            "iid_partition_sizes": iid_sizes,
            "iid_expected_sizes": [138877, 138877, 138876],
            "iid_disjoint": iid_disjoint,
            "dirichlet_partition_sizes": dir_sizes,
            "dirichlet_disjoint": dir_disjoint,
            "dirichlet_min_samples_met": all(s >= 1000 for s in dir_sizes),
            "passed": iid_disjoint and dir_disjoint and all(s >= 1000 for s in dir_sizes),
        },
        "aggregation_check": {
            "equal_aggregation_keys": len(equal_state),
            "sample_weighted_keys": len(sample_state),
            "passed": len(equal_state) == len(model.state_dict()) and len(sample_state) == len(model.state_dict()),
        },
        "single_class_stability_check": {
            "unweighted_loss": float(loss_unweighted.item()),
            "weighted_loss": float(loss_weighted.item()),
            "focal_loss": float(loss_focal.item()),
            "all_finite": finite_losses,
            "passed": finite_losses,
        },
        "threshold_calibration_check": {
            "feasible_case_flag": calib_feasible["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"],
            "infeasible_case_flag": calib_infeasible["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"],
            "infeasibility_logic_passed": (not calib_feasible["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"])
            and calib_infeasible["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"],
        },
        "historical_artifacts_check": {
            "all_artifacts_intact": hist_audit["all_artifacts_intact"],
            "files_checked": hist_audit["total_files_checked"],
            "passed": hist_audit["all_artifacts_intact"],
        },
    }

# =============================================================================
# 10. Training Pipeline: Local Training, Aggregation & Matched Baselines
# =============================================================================


def compute_inverse_class_weights(y_train: np.ndarray) -> Dict[int, float]:
    """
    Computes balanced class weights strictly from training labels:
    w_c = N / (n_classes * count_c).
    """
    n_samples = len(y_train)
    classes, counts = np.unique(y_train, return_counts=True)
    n_classes = len(classes)
    weights = {}
    for c, count in zip(classes, counts):
        weights[int(c)] = float(n_samples / (n_classes * count))
    return weights


def create_sample_weights(y: np.ndarray, class_weights: Dict[int, float]) -> np.ndarray:
    """Maps class weights to per-sample weights."""
    return np.array([class_weights[int(label)] for label in y], dtype=np.float64)


def train_federated_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    client_partitions: List[np.ndarray],
    loss_type: str = "unweighted",
    pos_weight: Optional[float] = None,
    gamma: float = 2.0,
    alpha: float = 0.75,
    aggregation_strategy: str = "sample_weighted",
    num_rounds: int = 3,
    batch_size: int = 256,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    random_seed: int = 42,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Tuple[FedMLP, Dict[str, Any]]:
    """
    Trains a Federated FedMLP across communication rounds.

    Local Optimizer Lifecycle:
    - AdamW is freshly instantiated for each client at the start of each round.
    - Eliminates momentum buffer divergence across discontinuous global parameter updates.
    """
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    global_model = FedMLP(input_dim=X_train.shape[1], dropout_rate=0.1)

    # Deterministic layer initialization
    with torch.no_grad():
        for m in global_model.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    round_telemetry = []
    t_start = time.perf_counter()

    loss_fn = get_loss_function(loss_type=loss_type, pos_weight=pos_weight, gamma=gamma, alpha=alpha)

    for r in range(1, num_rounds + 1):
        t_round_start = time.perf_counter()
        client_state_dicts = []
        client_sample_counts = []
        client_losses = []

        global_state = copy.deepcopy(global_model.state_dict())

        for cid, client_indices in enumerate(client_partitions):
            n_c = len(client_indices)
            if n_c == 0:
                continue

            client_model = FedMLP(input_dim=X_train.shape[1], dropout_rate=0.1)
            client_model.load_state_dict(global_state)
            client_model.train()

            # Fresh optimizer per round
            optimizer = create_fresh_optimizer(
                client_model, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8
            )

            X_c = torch.from_numpy(X_train[client_indices].astype(np.float32))
            y_c = torch.from_numpy(y_train[client_indices].astype(np.float32)).view(-1, 1)

            dataset = torch.utils.data.TensorDataset(X_c, y_c)
            worker_seed = random_seed + cid * 100 + r * 10
            gen = torch.Generator().manual_seed(worker_seed)
            loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=gen)

            epoch_losses = []
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = client_model(batch_x)
                loss = loss_fn(logits, batch_y)
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())

            client_state_dicts.append(copy.deepcopy(client_model.state_dict()))
            client_sample_counts.append(n_c)
            client_losses.append(float(np.mean(epoch_losses)))

        # Aggregate parameters
        if aggregation_strategy == "equal":
            new_global_state = equal_client_fedavg(client_state_dicts)
        else:
            new_global_state = sample_weighted_fedavg(client_state_dicts, client_sample_counts)

        # Parameter convergence delta norm ||Theta_r - Theta_{r-1}||
        delta_norm_sq = 0.0
        for k in global_state.keys():
            delta_norm_sq += float(torch.sum((new_global_state[k] - global_state[k]) ** 2))
        param_delta_norm = float(np.sqrt(delta_norm_sq))

        global_model.load_state_dict(new_global_state)
        round_duration = float(time.perf_counter() - t_round_start)

        # Validation telemetry if X_val provided
        val_telemetry = {}
        if X_val is not None and y_val is not None:
            global_model.eval()
            with torch.inference_mode():
                X_val_t = torch.from_numpy(X_val.astype(np.float32))
                y_val_t = torch.from_numpy(y_val.astype(np.float32)).view(-1, 1)
                val_logits = global_model(X_val_t)
                v_loss = float(loss_fn(val_logits, y_val_t).item())
                v_probs = torch.sigmoid(val_logits).cpu().numpy().ravel()
                v_preds = (v_probs >= 0.50).astype(int)
                v_f1 = float(f1_score(y_val, v_preds, zero_division=0))
            val_telemetry = {"val_loss": v_loss, "val_f1_at_05": v_f1}

        round_telemetry.append({
            "round": r,
            "duration_seconds": round_duration,
            "mean_client_loss": float(np.mean(client_losses)),
            "client_losses": client_losses,
            "param_delta_norm": param_delta_norm,
            **val_telemetry,
        })

    total_training_time = float(time.perf_counter() - t_start)
    training_meta = {
        "total_training_time_seconds": total_training_time,
        "rounds_telemetry": round_telemetry,
        "loss_type": loss_type,
        "aggregation_strategy": aggregation_strategy,
    }
    return global_model, training_meta


def train_federated_linear_sgd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    client_partitions: List[np.ndarray],
    aggregation_strategy: str = "sample_weighted",
    use_class_weights: bool = False,
    global_class_weights: Optional[Dict[int, float]] = None,
    num_rounds: int = 3,
    alpha_param: float = 0.0001,
    random_seed: int = 42,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Tuple[SGDClassifier, Dict[str, Any]]:
    """
    Trains a matched Linear SGDClassifier baseline matching Phase 2.
    """
    n_features = X_train.shape[1]
    global_coef = np.zeros((1, n_features), dtype=np.float64)
    global_intercept = np.zeros(1, dtype=np.float64)

    round_telemetry = []
    t_start = time.perf_counter()

    for r in range(1, num_rounds + 1):
        t_round_start = time.perf_counter()
        client_coefs = []
        client_intercepts = []
        client_sample_counts = []

        for cid, indices in enumerate(client_partitions):
            n_c = len(indices)
            if n_c == 0:
                continue

            X_c = X_train[indices]
            y_c = y_train[indices]

            local_model = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=alpha_param,
                max_iter=1,
                warm_start=True,
                random_state=random_seed + cid * 100 + r * 10,
            )
            local_model.coef_ = global_coef.copy()
            local_model.intercept_ = global_intercept.copy()
            local_model.classes_ = np.array([0, 1], dtype=np.int64)

            if use_class_weights and global_class_weights is not None:
                sample_weights_c = create_sample_weights(y_c, global_class_weights)
                local_model.partial_fit(X_c, y_c, classes=np.array([0, 1]), sample_weight=sample_weights_c)
            else:
                local_model.partial_fit(X_c, y_c, classes=np.array([0, 1]))

            client_coefs.append(local_model.coef_)
            client_intercepts.append(local_model.intercept_)
            client_sample_counts.append(n_c)

        # Aggregation
        if aggregation_strategy == "equal":
            k_active = len(client_coefs)
            new_global_coef = sum(c / k_active for c in client_coefs)
            new_global_intercept = sum(b / k_active for b in client_intercepts)
        else:
            tot = sum(client_sample_counts)
            new_global_coef = sum((cnt / tot) * c for c, cnt in zip(client_coefs, client_sample_counts))
            new_global_intercept = sum((cnt / tot) * b for b, cnt in zip(client_intercepts, client_sample_counts))

        param_delta_norm = float(np.linalg.norm(new_global_coef - global_coef))
        global_coef = new_global_coef
        global_intercept = new_global_intercept
        round_duration = float(time.perf_counter() - t_round_start)

        # Validation telemetry
        val_telemetry = {}
        if X_val is not None and y_val is not None:
            v_probs = 1.0 / (1.0 + np.exp(-(np.dot(X_val, global_coef.T) + global_intercept))).ravel()
            v_preds = (v_probs >= 0.50).astype(int)
            v_f1 = float(f1_score(y_val, v_preds, zero_division=0))
            val_telemetry = {"val_f1_at_05": v_f1}

        round_telemetry.append({
            "round": r,
            "duration_seconds": round_duration,
            "param_delta_norm": param_delta_norm,
            **val_telemetry,
        })

    model = SGDClassifier(loss="log_loss", penalty="l2", alpha=alpha_param, random_state=random_seed)
    model.coef_ = global_coef
    model.intercept_ = global_intercept
    model.classes_ = np.array([0, 1], dtype=np.int64)

    total_training_time = float(time.perf_counter() - t_start)
    training_meta = {
        "total_training_time_seconds": total_training_time,
        "rounds_telemetry": round_telemetry,
        "final_coef_norm": float(np.linalg.norm(global_coef)),
        "final_intercept": float(global_intercept[0]),
    }
    return model, training_meta


def predict_model_probabilities(
    model: Union[FedMLP, SGDClassifier],
    X: np.ndarray,
) -> np.ndarray:
    """Predicts continuous probabilities for positive class (Attack = 1)."""
    if isinstance(model, FedMLP):
        model.eval()
        with torch.inference_mode():
            X_t = torch.from_numpy(X.astype(np.float32))
            probs = torch.sigmoid(model(X_t)).cpu().numpy().ravel()
        return probs
    else:
        return model.predict_proba(X)[:, 1]


# =============================================================================
# 11. Full Phase 3 Experiment Runner across Seeds [42, 100, 2024]
# =============================================================================


def run_phase3_experiments(
    seeds: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Executes Experiment 3 Phase 3 training and evaluation across all planned conditions:
    - Seeds: [42, 100, 2024] (Mandatory requirement 1)
    - Distributions: IID, Dirichlet alpha=1.0, 0.5, 0.1
    - Variants:
      1. FedMLP Standard FedAvg (Unweighted, Sample-Weighted)
      2. FedMLP Class-Weighted FedAvg (Class-Weighted pos_weight=5.571, Sample-Weighted)
      3. FedMLP Equal-Client FedAvg (Unweighted, Equal)
      4. FedMLP Combined (Class-Weighted pos_weight=5.571, Equal)
      5. FedMLP Binary Focal Loss (gamma=2.0, alpha=0.75, Equal)
      6. Linear SGD Control (Unweighted, Sample-Weighted)
      7. Linear SGD Class-Weighted (Inverse Class Weights, Sample-Weighted)
      8. Linear SGD Equal-Client (Unweighted, Equal)
      9. Linear SGD Combined (Inverse Class Weights, Equal)
    - Thresholds evaluated: Threshold 0.50, F1-optimal, and FPR-constrained (with infeasibility flags)
    - Held-out evaluations: Chronological Stream Test (122,542) and Zero-Overlap Novel Test (23,298)
    - Output directory: artifacts/experiment_3/phase3/
    """
    if seeds is None:
        seeds = list(SEEDS)

    # Mandatory seed verification check
    assert seeds == [42, 100, 2024], f"Runner must execute all three seeds [42, 100, 2024], got {seeds}"

    logger.info("=" * 80)
    logger.info(" EXPERIMENT 3 - PHASE 3: NONLINEAR FEDERATED LEARNING EVALUATION")
    logger.info("=" * 80)
    logger.info(f"Target Seeds: {seeds}")

    ensure_dir(PHASE3_DIR)
    t_all_start = time.perf_counter()

    # 1. Load active chronological and novel test data
    logger.info("Loading active chronological datasets...")
    X_train_raw, y_train, X_chrono_raw, y_chrono, _ = extract_active_chronological_data(stride=25)
    X_novel_raw, y_novel, _ = compute_zero_overlap_subset(X_train_raw, y_train, X_chrono_raw, y_chrono)

    logger.info(f"Loaded: Train={len(y_train):,}, Chrono_Test={len(y_chrono):,}, Novel_Test={len(y_novel):,}")

    distributions = ["IID", "Dirichlet_1.0", "Dirichlet_0.5", "Dirichlet_0.1"]

    variant_specs = [
        # FedMLP variants
        {
            "id": "FedMLP_Standard_FedAvg",
            "model_family": "FedMLP",
            "loss_type": "unweighted",
            "aggregation": "sample_weighted",
            "pos_weight": None,
        },
        {
            "id": "FedMLP_Class_Weighted_FedAvg",
            "model_family": "FedMLP",
            "loss_type": "class_weighted",
            "aggregation": "sample_weighted",
            "pos_weight": 5.571,
        },
        {
            "id": "FedMLP_Equal_Client_FedAvg",
            "model_family": "FedMLP",
            "loss_type": "unweighted",
            "aggregation": "equal",
            "pos_weight": None,
        },
        {
            "id": "FedMLP_Combined_Weighted_Equal",
            "model_family": "FedMLP",
            "loss_type": "class_weighted",
            "aggregation": "equal",
            "pos_weight": 5.571,
        },
        {
            "id": "FedMLP_Binary_Focal_Equal",
            "model_family": "FedMLP",
            "loss_type": "focal",
            "aggregation": "equal",
            "pos_weight": None,
            "gamma": 2.0,
            "alpha": 0.75,
        },
        # Matched Linear Baselines
        {
            "id": "LinearSGD_Standard_FedAvg",
            "model_family": "LinearSGD",
            "loss_type": "unweighted",
            "aggregation": "sample_weighted",
            "use_class_weights": False,
        },
        {
            "id": "LinearSGD_Class_Weighted_FedAvg",
            "model_family": "LinearSGD",
            "loss_type": "class_weighted",
            "aggregation": "sample_weighted",
            "use_class_weights": True,
        },
        {
            "id": "LinearSGD_Equal_Client_FedAvg",
            "model_family": "LinearSGD",
            "loss_type": "unweighted",
            "aggregation": "equal",
            "use_class_weights": False,
        },
        {
            "id": "LinearSGD_Combined_Weighted_Equal",
            "model_family": "LinearSGD",
            "loss_type": "class_weighted",
            "aggregation": "equal",
            "use_class_weights": True,
        },
    ]

    all_seed_results: Dict[int, Dict[str, Any]] = {}
    total_runs_count = 0

    for seed in seeds:
        logger.info(f"\n==================== EXECUTING SEED {seed} ====================")
        all_seed_results[seed] = {}

        # Stratified Train/Val Split (85% Train, 15% Val)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        train_sub_idx, val_idx = next(sss.split(X_train_raw, y_train))

        X_train_sub_raw = X_train_raw[train_sub_idx]
        y_train_sub = y_train[train_sub_idx]
        X_val_raw = X_train_raw[val_idx]
        y_val = y_train[val_idx]

        # Scaler fit STRICTLY on 85% training subset
        scaler = StandardScaler()
        X_train_sub_scaled = scaler.fit_transform(X_train_sub_raw)
        X_val_scaled = scaler.transform(X_val_raw)
        X_chrono_scaled = scaler.transform(X_chrono_raw)
        X_novel_scaled = scaler.transform(X_novel_raw)

        # Precompute class weights on training subset
        sub_class_weights = compute_inverse_class_weights(y_train_sub)
        pos_weight_val = float(np.sum(y_train_sub == 0) / np.sum(y_train_sub == 1))

        # Build client partitions deterministically for this seed
        partitions_by_dist: Dict[str, List[np.ndarray]] = {
            "IID": partition_iid_shuffled(y_train_sub, num_clients=3, random_seed=seed),
        }
        for a_val, dist_name in [(1.0, "Dirichlet_1.0"), (0.5, "Dirichlet_0.5"), (0.1, "Dirichlet_0.1")]:
            part, _ = partition_dirichlet_labels(y_train_sub, alpha=a_val, num_clients=3, min_samples=1000, random_seed=seed)
            partitions_by_dist[dist_name] = part

        for v_spec in variant_specs:
            v_id = v_spec["id"]
            all_seed_results[seed][v_id] = {}

            for dist_name in distributions:
                client_parts = partitions_by_dist[dist_name]
                run_tag = f"[Seed {seed}] {v_id}__{dist_name}"
                logger.info(f"Training {run_tag}...")

                t0 = time.perf_counter()
                if v_spec["model_family"] == "FedMLP":
                    model, train_meta = train_federated_mlp(
                        X_train=X_train_sub_scaled,
                        y_train=y_train_sub,
                        client_partitions=client_parts,
                        loss_type=v_spec["loss_type"],
                        pos_weight=pos_weight_val if v_spec["loss_type"] == "class_weighted" else None,
                        gamma=v_spec.get("gamma", 2.0),
                        alpha=v_spec.get("alpha", 0.75),
                        aggregation_strategy=v_spec["aggregation"],
                        num_rounds=3,
                        batch_size=256,
                        lr=0.001,
                        weight_decay=1e-4,
                        random_seed=seed,
                        X_val=X_val_scaled,
                        y_val=y_val,
                    )
                else:
                    model, train_meta = train_federated_linear_sgd(
                        X_train=X_train_sub_scaled,
                        y_train=y_train_sub,
                        client_partitions=client_parts,
                        aggregation_strategy=v_spec["aggregation"],
                        use_class_weights=v_spec["use_class_weights"],
                        global_class_weights=sub_class_weights if v_spec["use_class_weights"] else None,
                        num_rounds=3,
                        alpha_param=0.0001,
                        random_seed=seed,
                        X_val=X_val_scaled,
                        y_val=y_val,
                    )
                train_duration = float(time.perf_counter() - t0)

                # Predictions on Validation
                val_probs = predict_model_probabilities(model, X_val_scaled)
                calib = calibrate_thresholds(y_val, val_probs)

                # Predictions on Chronological and Novel Tests
                chrono_probs = predict_model_probabilities(model, X_chrono_scaled)
                novel_probs = predict_model_probabilities(model, X_novel_scaled)

                # Threshold 0.50
                th_050 = 0.50
                eval_chrono_050 = evaluate_predictions(y_chrono, chrono_probs, threshold=th_050)
                eval_novel_050 = evaluate_predictions(y_novel, novel_probs, threshold=th_050)

                # F1-Optimal Threshold
                th_f1 = calib["policy_f1_optimal"]["threshold"]
                eval_chrono_f1 = evaluate_predictions(y_chrono, chrono_probs, threshold=th_f1)
                eval_novel_f1 = evaluate_predictions(y_novel, novel_probs, threshold=th_f1)

                # FPR-Constrained Threshold
                th_fpr = calib["policy_fpr_constrained"]["threshold"]
                fpr_infeasible = calib["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"]
                eval_chrono_fpr = evaluate_predictions(y_chrono, chrono_probs, threshold=th_fpr)
                eval_novel_fpr = evaluate_predictions(y_novel, novel_probs, threshold=th_fpr)

                all_seed_results[seed][v_id][dist_name] = {
                    "seed": seed,
                    "variant_id": v_id,
                    "model_family": v_spec["model_family"],
                    "distribution": dist_name,
                    "training_duration_seconds": train_duration,
                    "training_telemetry": train_meta,
                    "calibration": calib,
                    "threshold_050": {
                        "threshold": th_050,
                        "chronological_test": eval_chrono_050,
                        "novel_feature_test": eval_novel_050,
                    },
                    "threshold_f1_optimal": {
                        "threshold": th_f1,
                        "val_f1": calib["policy_f1_optimal"]["val_f1"],
                        "chronological_test": eval_chrono_f1,
                        "novel_feature_test": eval_novel_f1,
                    },
                    "threshold_fpr_constrained": {
                        "threshold": th_fpr,
                        "val_fpr": calib["policy_fpr_constrained"]["val_fpr"],
                        "FPR_CONSTRAINT_INFEASIBLE": fpr_infeasible,
                        "feasibility_note": calib["policy_fpr_constrained"]["feasibility_note"],
                        "chronological_test": eval_chrono_fpr,
                        "novel_feature_test": eval_novel_fpr,
                    },
                }
                total_runs_count += 1

    total_experiment_duration = float(time.perf_counter() - t_all_start)
    logger.info(f"\nAll {total_runs_count} runs across seeds {seeds} completed in {total_experiment_duration:.2f}s.")

    # 2. Cross-Seed Aggregation (Mean +- Std)
    logger.info("Computing cross-seed mean and standard deviation aggregations...")
    aggregated_metrics: Dict[str, Any] = {}

    for v_spec in variant_specs:
        v_id = v_spec["id"]
        aggregated_metrics[v_id] = {}

        for dist_name in distributions:
            seed_records = [all_seed_results[s][v_id][dist_name] for s in seeds]

            def agg_metric_suite(key_path: List[str]) -> Dict[str, Any]:
                metric_keys = ["accuracy", "precision", "recall", "f1_score", "fpr", "roc_auc", "pr_auc"]
                res = {}
                for mk in metric_keys:
                    values = []
                    for sr in seed_records:
                        target = sr
                        for kp in key_path:
                            target = target[kp]
                        val = target[mk]
                        if not np.isnan(val):
                            values.append(val)
                    if len(values) > 0:
                        res[mk] = {
                            "mean": float(np.mean(values)),
                            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                            "min": float(np.min(values)),
                            "max": float(np.max(values)),
                        }
                    else:
                        res[mk] = {"mean": float("nan"), "std": float("nan")}
                return res

            # Threshold values
            th_f1_vals = [sr["threshold_f1_optimal"]["threshold"] for sr in seed_records]
            th_fpr_vals = [sr["threshold_fpr_constrained"]["threshold"] for sr in seed_records]
            infeasible_count = sum(1 for sr in seed_records if sr["threshold_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"])

            aggregated_metrics[v_id][dist_name] = {
                "variant_id": v_id,
                "model_family": v_spec["model_family"],
                "distribution": dist_name,
                "seeds_evaluated": seeds,
                "mean_training_duration_seconds": float(np.mean([sr["training_duration_seconds"] for sr in seed_records])),
                "threshold_050": {
                    "threshold": 0.50,
                    "chronological_test": agg_metric_suite(["threshold_050", "chronological_test"]),
                    "novel_feature_test": agg_metric_suite(["threshold_050", "novel_feature_test"]),
                },
                "threshold_f1_optimal": {
                    "threshold": {
                        "mean": float(np.mean(th_f1_vals)),
                        "std": float(np.std(th_f1_vals, ddof=1)) if len(th_f1_vals) > 1 else 0.0,
                    },
                    "chronological_test": agg_metric_suite(["threshold_f1_optimal", "chronological_test"]),
                    "novel_feature_test": agg_metric_suite(["threshold_f1_optimal", "novel_feature_test"]),
                },
                "threshold_fpr_constrained": {
                    "threshold": {
                        "mean": float(np.mean(th_fpr_vals)),
                        "std": float(np.std(th_fpr_vals, ddof=1)) if len(th_fpr_vals) > 1 else 0.0,
                    },
                    "infeasible_seed_count": infeasible_count,
                    "infeasible_all_seeds": infeasible_count == len(seeds),
                    "chronological_test": agg_metric_suite(["threshold_fpr_constrained", "chronological_test"]),
                    "novel_feature_test": agg_metric_suite(["threshold_fpr_constrained", "novel_feature_test"]),
                },
            }

    # 3. Single-Frame Latency Benchmark
    logger.info("Executing Single-Frame CPU Latency Benchmarks...")
    benchmark_model = FedMLP(input_dim=10)
    scaler_dummy = StandardScaler().fit(X_train_sub_raw[:1000])
    latency_results = run_latency_benchmark(benchmark_model, scaler_dummy, num_warmup=100, num_repeats=1000)

    # 4. Communication Accounting
    comm_accounting = get_communication_accounting()

    # 5. Historical Artifact Integrity Check
    hist_integrity = verify_historical_artifacts_integrity()

    # 6. Save Deliverables
    logger.info("Serializing Phase 3 deliverables...")
    # A. Per-Seed Results
    per_seed_path = PHASE3_DIR / "phase3_per_seed_results.json"
    with open(per_seed_path, "w", encoding="utf-8") as f:
        # Convert non-serializable objects
        json.dump(all_seed_results, f, indent=2, default=str)
    logger.info(f"Saved: {per_seed_path}")

    # B. Aggregated Metrics
    metrics_path = PHASE3_DIR / "phase3_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(aggregated_metrics, f, indent=2, default=str)
    logger.info(f"Saved: {metrics_path}")

    # C. Execution Config
    config_record = {
        "seeds": seeds,
        "distributions": distributions,
        "variants": variant_specs,
        "total_runs": total_runs_count,
        "dataset_samples": {
            "train_subset": len(y_train_sub),
            "val_calibration": len(y_val),
            "chronological_test": len(y_chrono),
            "novel_feature_test": len(y_novel),
        },
        "hardware_environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
        },
    }
    config_path = PHASE3_DIR / "phase3_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_record, f, indent=2)
    logger.info(f"Saved: {config_path}")

    # D. Comprehensive Report JSON
    summary_report = {
        "experiment_id": "EXP-03-PHASE-3-FINAL-EVALUATION",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_runs_executed": total_runs_count,
        "seeds_evaluated": seeds,
        "total_experiment_duration_seconds": total_experiment_duration,
        "hardware_environment": config_record["hardware_environment"],
        "latency_benchmark": latency_results,
        "communication_accounting": comm_accounting,
        "historical_artifacts_integrity": hist_integrity,
        "aggregated_metrics": aggregated_metrics,
    }
    report_json_path = PHASE3_DIR / "phase3_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2, default=str)
    logger.info(f"Saved: {report_json_path}")

    return summary_report
