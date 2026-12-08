"""
Experiment 4: Robustness Under Extreme Non-IID Client Distributions.
Script ID: EXP-04-EXTREME-NON-IID-AGGREGATION
Version: v1.0

Objectives:
1. Reproduce the Experiment 3 baseline for Dirichlet alpha=0.1 with seeds 42, 100, and 2024.
2. Controlled comparison of aggregation strategies:
   - Equal-Client FedAvg (Theta_global = 1/K * sum(Theta_k))
   - Sample-Count-Weighted FedAvg (Theta_global = sum((n_k/N) * Theta_k))
   - Class-Balanced FedAvg (Theta_global = sum(w_k * Theta_k), where w_k proportional to sum_c (n_k,c / N_c))
3. Systematic diagnosis of client-label imbalance:
   - Quantify total samples, normal samples, attack samples, and attack proportions per client.
   - Detect single-class and zero-attack clients.
4. Comprehensive evaluation across:
   - Fixed Threshold 0.50
   - Validation F1-Optimal Threshold (theta*_F1)
   - Validation FPR-Constrained Threshold (theta*_FPR<=5%)
   - Evaluated on Chronological Stream Test (N=122,542) and Zero-Overlap Novel Test (N=23,298).
5. Strict zero-leakage protocol:
   - Scaler fit exclusively on 416,630 training subset.
   - Threshold calibration exclusively on 73,524 validation split.
   - Test sets isolated until final evaluation.

Preserves all historical artifacts from Experiments 1, 2, and 3.
Saves all outputs under artifacts/experiment_4/.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from src.exp3_phase3 import (
    BinaryFocalLoss,
    FedMLP,
    calibrate_thresholds,
    create_fresh_optimizer,
    equal_client_fedavg,
    evaluate_predictions,
    partition_dirichlet_labels,
    sample_weighted_fedavg,
)
from src.utils import ensure_dir, setup_logger

logger = setup_logger("exp4_extreme_non_iid")

EXP4_DIR = config.ARTIFACTS_DIR / "experiment_4"
SEEDS = [42, 100, 2024]
DIRICHLET_ALPHA = 0.1
NUM_CLIENTS = 3
COMMUNICATION_ROUNDS = 3
BATCH_SIZE = 256
LOCAL_EPOCHS = 1
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75


# =============================================================================
# 1. Methodologically Justified Aggregation Strategies
# =============================================================================

def class_balanced_fedavg(
    client_state_dicts: List[Dict[str, torch.Tensor]],
    client_class_counts: List[Dict[int, int]],
) -> Tuple[Dict[str, torch.Tensor], List[float]]:
    """
    Class-Balanced Federated Averaging (CB-FedAvg).

    Methodological Justification:
    In extreme non-IID label skew (e.g. Dirichlet alpha=0.1), client sample counts
    are decoupled from class representation. A client holding 100% of the network's
    attack telemetry may possess only 15% of the total sample volume.
    Under standard sample-weighted FedAvg, the majority clients (holding 85% normal samples)
    drown out the attack telemetry. Under equal FedAvg, two normal-only clients (67% weight)
    still suppress the minority attack class.

    CB-FedAvg assigns client weights proportional to their balanced class coverage:
        s_k = sum_{c in {0, 1}} (n_{k,c} / N_c)
        w_k = s_k / sum_j s_j
    where n_{k,c} is client k's count for class c, and N_c is total network samples for class c.
    This guarantees that a client holding all attack samples receives fair weight for
    the minority class without transmitting raw telemetry.

    Returns:
        aggregated_dict: Fused PyTorch state dict.
        normalized_weights: List of float weights summing to 1.0.
    """
    num_clients = len(client_state_dicts)
    all_classes = sorted(list({c for counts in client_class_counts for c in counts.keys()}))

    # Compute network-wide class totals
    class_totals: Dict[int, int] = {c: 0 for c in all_classes}
    for counts in client_class_counts:
        for c, count in counts.items():
            class_totals[c] += count

    # Compute raw client scores s_k
    raw_scores = []
    for counts in client_class_counts:
        score_k = 0.0
        for c in all_classes:
            if class_totals[c] > 0:
                score_k += float(counts.get(c, 0)) / float(class_totals[c])
        raw_scores.append(score_k)

    total_score = sum(raw_scores)
    if total_score > 0:
        normalized_weights = [s / total_score for s in raw_scores]
    else:
        normalized_weights = [1.0 / num_clients] * num_clients

    # Aggregate state dicts
    global_dict: Dict[str, torch.Tensor] = {}
    for key in client_state_dicts[0].keys():
        weighted_sum = torch.zeros_like(client_state_dicts[0][key], dtype=torch.float32)
        for state_dict, weight in zip(client_state_dicts, normalized_weights):
            weighted_sum += weight * state_dict[key].to(dtype=torch.float32)
        global_dict[key] = weighted_sum

    return global_dict, normalized_weights


# =============================================================================
# 2. Client Diagnosis Utilities
# =============================================================================

def diagnose_client_partitions(
    y_train_sub: np.ndarray,
    client_partitions: List[np.ndarray],
    random_seed: int,
) -> Dict[str, Any]:
    """
    Performs comprehensive diagnosis of client-label skew and sample distribution.
    Identifies single-class clients, attack proportions, and starvation states.
    """
    total_train = len(y_train_sub)
    total_normal = int(np.sum(y_train_sub == 0))
    total_attack = int(np.sum(y_train_sub == 1))

    clients_data = []
    zero_attack_clients = []
    zero_normal_clients = []

    for cid, part_indices in enumerate(client_partitions):
        part_y = y_train_sub[part_indices]
        n_total = len(part_y)
        n_normal = int(np.sum(part_y == 0))
        n_attack = int(np.sum(part_y == 1))
        attack_ratio = float(n_attack / n_total) if n_total > 0 else 0.0
        normal_ratio = float(n_normal / n_total) if n_total > 0 else 0.0

        is_zero_attack = (n_attack == 0)
        is_zero_normal = (n_normal == 0)

        if is_zero_attack:
            zero_attack_clients.append(cid)
        if is_zero_normal:
            zero_normal_clients.append(cid)

        # Theoretical weights under the three strategies
        equal_wt = 1.0 / len(client_partitions)
        sample_wt = float(n_total / total_train) if total_train > 0 else equal_wt

        # Class balanced raw score
        cb_score = (n_normal / total_normal if total_normal > 0 else 0.0) + \
                   (n_attack / total_attack if total_attack > 0 else 0.0)

        clients_data.append({
            "client_id": cid,
            "total_samples": n_total,
            "sample_share_pct": round(n_total / total_train * 100, 2),
            "normal_samples": n_normal,
            "attack_samples": n_attack,
            "attack_proportion_pct": round(attack_ratio * 100, 4),
            "normal_proportion_pct": round(normal_ratio * 100, 4),
            "zero_attack_samples": is_zero_attack,
            "zero_normal_samples": is_zero_normal,
            "equal_weight": equal_wt,
            "sample_weight": sample_wt,
            "cb_score": cb_score,
        })

    # Normalize CB weights
    total_cb = sum(c["cb_score"] for c in clients_data)
    for c in clients_data:
        c["class_balanced_weight"] = float(c["cb_score"] / total_cb) if total_cb > 0 else c["equal_weight"]

    diagnosis = {
        "random_seed": random_seed,
        "alpha": DIRICHLET_ALPHA,
        "num_clients": len(client_partitions),
        "network_total_samples": total_train,
        "network_normal_samples": total_normal,
        "network_attack_samples": total_attack,
        "network_attack_rate_pct": round(total_attack / total_train * 100, 2),
        "zero_attack_clients": zero_attack_clients,
        "zero_normal_clients": zero_normal_clients,
        "has_single_class_clients": len(zero_attack_clients) > 0 or len(zero_normal_clients) > 0,
        "client_breakdown": clients_data,
    }
    return diagnosis


# =============================================================================
# 3. Model Training Runner with Controlled Aggregation
# =============================================================================

def train_exp4_federated_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    client_partitions: List[np.ndarray],
    aggregation_strategy: str,
    random_seed: int,
    num_rounds: int = COMMUNICATION_ROUNDS,
    epochs_per_round: int = LOCAL_EPOCHS,
    batch_size: int = BATCH_SIZE,
    gamma: float = FOCAL_GAMMA,
    alpha: float = FOCAL_ALPHA,
) -> Tuple[FedMLP, Dict[str, Any]]:
    """
    Trains Fed-MLP under a strictly controlled aggregation strategy.
    Strategies supported:
    - 'equal': Equal-Client FedAvg (Theta_global = 1/K * sum(Theta_k))
    - 'sample_weighted': Sample-Count FedAvg (Theta_global = sum((n_k/N) * Theta_k))
    - 'class_balanced': Class-Balanced FedAvg (Theta_global = sum(w_k * Theta_k))
    """
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    global_model = FedMLP(input_dim=10, dropout_rate=0.1)
    loss_fn = BinaryFocalLoss(gamma=gamma, alpha=alpha, reduction="mean")

    client_sample_counts = [len(part) for part in client_partitions]
    client_class_counts = [
        {int(c): int(cnt) for c, cnt in zip(*np.unique(y_train[part], return_counts=True))}
        for part in client_partitions
    ]

    telemetry = {
        "aggregation_strategy": aggregation_strategy,
        "rounds": [],
        "aggregation_weights_applied": [],
    }

    t0_train = time.perf_counter()

    for r in range(1, num_rounds + 1):
        t0_round = time.perf_counter()
        client_local_states = []
        client_losses = []

        for cid, part_indices in enumerate(client_partitions):
            # Client worker seed
            client_seed = random_seed + cid * 100 + r * 10
            torch.manual_seed(client_seed)
            np.random.seed(client_seed)

            # Local copy of global model
            local_model = copy.deepcopy(global_model)
            local_model.train()

            # Fresh optimizer per round to prevent momentum divergence
            optimizer = create_fresh_optimizer(local_model)

            X_client = torch.tensor(X_train[part_indices], dtype=torch.float32)
            y_client = torch.tensor(y_train[part_indices], dtype=torch.float32).unsqueeze(1)

            dataset = torch.utils.data.TensorDataset(X_client, y_client)
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                drop_last=False,
            )

            round_loss = 0.0
            num_batches = 0
            for epoch in range(epochs_per_round):
                for b_x, b_y in loader:
                    optimizer.zero_grad()
                    logits = local_model(b_x)
                    loss = loss_fn(logits, b_y)
                    loss.backward()
                    optimizer.step()
                    round_loss += loss.item()
                    num_batches += 1

            client_losses.append(round_loss / max(num_batches, 1))
            client_local_states.append(local_model.state_dict())

        # Perform aggregation
        old_params = copy.deepcopy(global_model.state_dict())
        weights_applied = []

        if aggregation_strategy == "equal":
            new_global_dict = equal_client_fedavg(client_local_states)
            weights_applied = [1.0 / len(client_partitions)] * len(client_partitions)
        elif aggregation_strategy == "sample_weighted":
            new_global_dict = sample_weighted_fedavg(client_local_states, client_sample_counts)
            tot_samples = sum(client_sample_counts)
            weights_applied = [c / tot_samples for c in client_sample_counts]
        elif aggregation_strategy == "class_balanced":
            new_global_dict, weights_applied = class_balanced_fedavg(client_local_states, client_class_counts)
        else:
            raise ValueError(f"Unknown aggregation strategy: {aggregation_strategy}")

        global_model.load_state_dict(new_global_dict)

        # Compute parameter drift delta norm
        delta_norm = 0.0
        for k in old_params.keys():
            diff = (new_global_dict[k] - old_params[k]).float()
            delta_norm += torch.norm(diff).item() ** 2
        delta_norm = float(np.sqrt(delta_norm))

        round_duration = float(time.perf_counter() - t0_round)
        telemetry["rounds"].append({
            "round": r,
            "duration_seconds": round_duration,
            "mean_client_loss": float(np.mean(client_losses)),
            "client_losses": [float(l) for l in client_losses],
            "param_delta_norm": delta_norm,
        })
        telemetry["aggregation_weights_applied"] = weights_applied

    telemetry["total_training_duration_seconds"] = float(time.perf_counter() - t0_train)
    return global_model, telemetry


# =============================================================================
# 4. Matched Linear SGD Baseline Runner
# =============================================================================

def train_exp4_linear_sgd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    client_partitions: List[np.ndarray],
    aggregation_strategy: str,
    random_seed: int,
    num_rounds: int = COMMUNICATION_ROUNDS,
    epochs_per_round: int = LOCAL_EPOCHS,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Trains matched Linear SGD (logistic loss) under identical partitions.
    """
    client_sample_counts = [len(part) for part in client_partitions]
    client_class_counts = [
        {int(c): int(cnt) for c, cnt in zip(*np.unique(y_train[part], return_counts=True))}
        for part in client_partitions
    ]

    global_coef = np.zeros((1, X_train.shape[1]), dtype=np.float64)
    global_intercept = np.zeros(1, dtype=np.float64)

    t0 = time.perf_counter()

    for r in range(1, num_rounds + 1):
        local_coefs = []
        local_intercepts = []

        for cid, part_indices in enumerate(client_partitions):
            clf = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=0.0001,
                max_iter=epochs_per_round,
                tol=None,
                random_state=random_seed + cid * 100 + r * 10,
                warm_start=True,
            )
            clf.classes_ = np.array([0, 1])
            clf.coef_ = global_coef.copy()
            clf.intercept_ = global_intercept.copy()

            clf.partial_fit(X_train[part_indices], y_train[part_indices], classes=np.array([0, 1]))
            local_coefs.append(clf.coef_)
            local_intercepts.append(clf.intercept_)

        if aggregation_strategy == "equal":
            global_coef = np.mean(local_coefs, axis=0)
            global_intercept = np.mean(local_intercepts, axis=0)
            weights_applied = [1.0 / len(client_partitions)] * len(client_partitions)
        elif aggregation_strategy == "sample_weighted":
            tot = sum(client_sample_counts)
            weights_applied = [c / tot for c in client_sample_counts]
            global_coef = sum(w * c for w, c in zip(weights_applied, local_coefs))
            global_intercept = sum(w * i for w, i in zip(weights_applied, local_intercepts))
        elif aggregation_strategy == "class_balanced":
            all_classes = [0, 1]
            class_totals = {c: sum(cnt.get(c, 0) for cnt in client_class_counts) for c in all_classes}
            raw_scores = []
            for cnt in client_class_counts:
                s = sum(float(cnt.get(c, 0)) / class_totals[c] for c in all_classes if class_totals[c] > 0)
                raw_scores.append(s)
            tot_s = sum(raw_scores)
            weights_applied = [s / tot_s for s in raw_scores] if tot_s > 0 else [1.0/3, 1.0/3, 1.0/3]
            global_coef = sum(w * c for w, c in zip(weights_applied, local_coefs))
            global_intercept = sum(w * i for w, i in zip(weights_applied, local_intercepts))

    class LinearGlobalModel:
        def __init__(self, coef, intercept):
            self.coef_ = coef
            self.intercept_ = intercept

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            z = np.dot(X, self.coef_.T) + self.intercept_
            probs = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            return np.hstack([1.0 - probs, probs])

    model = LinearGlobalModel(global_coef, global_intercept)
    duration = float(time.perf_counter() - t0)
    return model, {"training_duration_seconds": duration, "weights_applied": weights_applied}


# =============================================================================
# 5. Full Experiment 4 Execution Pipeline
# =============================================================================

def run_experiment_4() -> Dict[str, Any]:
    """
    Executes the complete Experiment 4 benchmark.
    """
    logger.info("=" * 80)
    logger.info(" EXPERIMENT 4: ROBUSTNESS UNDER EXTREME NON-IID CLIENT DISTRIBUTIONS")
    logger.info("=" * 80)
    logger.info(f"Target Seeds: {SEEDS}, Dirichlet Alpha: {DIRICHLET_ALPHA}")

    ensure_dir(EXP4_DIR)
    t_start_exp4 = time.perf_counter()

    # 1. Load active chronological and novel datasets
    logger.info("Loading active chronological and novel test datasets...")
    X_train_raw, y_train, X_chrono_raw, y_chrono, _ = extract_active_chronological_data(stride=25)
    X_novel_raw, y_novel, overlap_stats = compute_zero_overlap_subset(X_train_raw, y_train, X_chrono_raw, y_chrono)

    logger.info(f"Loaded: Train={len(y_train):,}, Chrono_Test={len(y_chrono):,}, Novel_Test={len(y_novel):,}")

    # Aggregation strategies to evaluate
    aggregation_strategies = [
        "equal",            # Reproduces Exp 3 baseline
        "sample_weighted",   # Standard McMahan FedAvg
        "class_balanced",   # Methodologically justified mitigation
    ]

    all_seed_results: Dict[str, Any] = {}
    client_diagnoses_by_seed: Dict[str, Any] = {}

    for seed in SEEDS:
        seed_str = str(seed)
        logger.info(f"\n==================== EXECUTING SEED {seed} ====================")
        all_seed_results[seed_str] = {}

        # Stratified 85% Train / 15% Val Split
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

        # Generate identical deterministic Dirichlet alpha=0.1 partition
        client_parts, part_meta = partition_dirichlet_labels(
            y_train_sub,
            alpha=DIRICHLET_ALPHA,
            num_clients=NUM_CLIENTS,
            min_samples=1000,
            random_seed=seed,
        )

        # Diagnose client partitions
        seed_diagnosis = diagnose_client_partitions(y_train_sub, client_parts, random_seed=seed)
        client_diagnoses_by_seed[seed_str] = seed_diagnosis

        logger.info(f"[Seed {seed}] Zero-Attack Clients: {seed_diagnosis['zero_attack_clients']}, "
                    f"Zero-Normal Clients: {seed_diagnosis['zero_normal_clients']}")

        for agg_strat in aggregation_strategies:
            variant_key = f"FedMLP_Binary_Focal_{agg_strat}"
            logger.info(f"Training [Seed {seed}] {variant_key}...")

            # Train FedMLP
            t0_run = time.perf_counter()
            model, train_telemetry = train_exp4_federated_mlp(
                X_train=X_train_sub_scaled,
                y_train=y_train_sub,
                client_partitions=client_parts,
                aggregation_strategy=agg_strat,
                random_seed=seed,
                gamma=FOCAL_GAMMA,
                alpha=FOCAL_ALPHA,
            )
            run_duration = float(time.perf_counter() - t0_run)

            # Predict probabilities
            model.eval()
            with torch.inference_mode():
                val_probs = torch.sigmoid(model(torch.tensor(X_val_scaled, dtype=torch.float32))).squeeze(1).numpy()
                chrono_probs = torch.sigmoid(model(torch.tensor(X_chrono_scaled, dtype=torch.float32))).squeeze(1).numpy()
                novel_probs = torch.sigmoid(model(torch.tensor(X_novel_scaled, dtype=torch.float32))).squeeze(1).numpy()

            # Calibrate thresholds on validation split only
            calib = calibrate_thresholds(y_val, val_probs)

            # Evaluate at Fixed 0.50
            eval_chrono_050 = evaluate_predictions(y_chrono, chrono_probs, threshold=0.50)
            eval_novel_050 = evaluate_predictions(y_novel, novel_probs, threshold=0.50)

            # Evaluate at F1-Optimal Threshold
            th_f1 = calib["policy_f1_optimal"]["threshold"]
            eval_chrono_f1 = evaluate_predictions(y_chrono, chrono_probs, threshold=th_f1)
            eval_novel_f1 = evaluate_predictions(y_novel, novel_probs, threshold=th_f1)

            # Evaluate at FPR-Constrained Threshold
            th_fpr = calib["policy_fpr_constrained"]["threshold"]
            fpr_infeasible = calib["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"]
            eval_chrono_fpr = evaluate_predictions(y_chrono, chrono_probs, threshold=th_fpr)
            eval_novel_fpr = evaluate_predictions(y_novel, novel_probs, threshold=th_fpr)

            all_seed_results[seed_str][variant_key] = {
                "seed": seed,
                "variant_id": variant_key,
                "aggregation_strategy": agg_strat,
                "model_family": "FedMLP",
                "loss": "BinaryFocalLoss(gamma=2.0, alpha=0.75)",
                "training_duration_seconds": run_duration,
                "training_telemetry": train_telemetry,
                "applied_aggregation_weights": train_telemetry["aggregation_weights_applied"],
                "calibration": calib,
                "threshold_050": {
                    "threshold": 0.50,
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

        # Also evaluate matched Linear SGD controls
        for agg_strat in aggregation_strategies:
            linear_key = f"LinearSGD_{agg_strat}"
            logger.info(f"Training [Seed {seed}] {linear_key}...")
            lin_model, lin_telemetry = train_exp4_linear_sgd(
                X_train=X_train_sub_scaled,
                y_train=y_train_sub,
                client_partitions=client_parts,
                aggregation_strategy=agg_strat,
                random_seed=seed,
            )
            val_probs_lin = lin_model.predict_proba(X_val_scaled)[:, 1]
            chrono_probs_lin = lin_model.predict_proba(X_chrono_scaled)[:, 1]
            novel_probs_lin = lin_model.predict_proba(X_novel_scaled)[:, 1]

            calib_lin = calibrate_thresholds(y_val, val_probs_lin)

            eval_chrono_050_l = evaluate_predictions(y_chrono, chrono_probs_lin, threshold=0.50)
            eval_novel_050_l = evaluate_predictions(y_novel, novel_probs_lin, threshold=0.50)

            th_f1_l = calib_lin["policy_f1_optimal"]["threshold"]
            eval_chrono_f1_l = evaluate_predictions(y_chrono, chrono_probs_lin, threshold=th_f1_l)
            eval_novel_f1_l = evaluate_predictions(y_novel, novel_probs_lin, threshold=th_f1_l)

            th_fpr_l = calib_lin["policy_fpr_constrained"]["threshold"]
            fpr_inf_l = calib_lin["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"]
            eval_chrono_fpr_l = evaluate_predictions(y_chrono, chrono_probs_lin, threshold=th_fpr_l)
            eval_novel_fpr_l = evaluate_predictions(y_novel, novel_probs_lin, threshold=th_fpr_l)

            all_seed_results[seed_str][linear_key] = {
                "seed": seed,
                "variant_id": linear_key,
                "aggregation_strategy": agg_strat,
                "model_family": "LinearSGD",
                "loss": "log_loss",
                "training_duration_seconds": lin_telemetry["training_duration_seconds"],
                "applied_aggregation_weights": lin_telemetry["weights_applied"],
                "calibration": calib_lin,
                "threshold_050": {
                    "threshold": 0.50,
                    "chronological_test": eval_chrono_050_l,
                    "novel_feature_test": eval_novel_050_l,
                },
                "threshold_f1_optimal": {
                    "threshold": th_f1_l,
                    "val_f1": calib_lin["policy_f1_optimal"]["val_f1"],
                    "chronological_test": eval_chrono_f1_l,
                    "novel_feature_test": eval_novel_f1_l,
                },
                "threshold_fpr_constrained": {
                    "threshold": th_fpr_l,
                    "val_fpr": calib_lin["policy_fpr_constrained"]["val_fpr"],
                    "FPR_CONSTRAINT_INFEASIBLE": fpr_inf_l,
                    "feasibility_note": calib_lin["policy_fpr_constrained"]["feasibility_note"],
                    "chronological_test": eval_chrono_fpr_l,
                    "novel_feature_test": eval_novel_fpr_l,
                },
            }

    total_experiment_duration = float(time.perf_counter() - t_start_exp4)
    logger.info(f"Experiment 4 execution completed in {total_experiment_duration:.2f} seconds.")

    # Compute aggregate metrics (mean +/- std)
    all_variant_keys = list(all_seed_results["42"].keys())
    metric_fields = ["accuracy", "precision", "recall", "f1_score", "fpr", "roc_auc", "pr_auc"]

    aggregated_metrics: Dict[str, Any] = {}

    for v_key in all_variant_keys:
        aggregated_metrics[v_key] = {}
        for pol in ["threshold_050", "threshold_f1_optimal", "threshold_fpr_constrained"]:
            aggregated_metrics[v_key][pol] = {}

            # Threshold statistics
            thresh_vals = [all_seed_results[str(s)][v_key][pol]["threshold"] for s in SEEDS]
            aggregated_metrics[v_key][pol]["threshold"] = {
                "mean": float(np.mean(thresh_vals)),
                "std": float(np.std(thresh_vals, ddof=1)),
                "values": thresh_vals,
            }

            if pol == "threshold_fpr_constrained":
                infeas_count = sum(
                    1 for s in SEEDS
                    if all_seed_results[str(s)][v_key][pol].get("FPR_CONSTRAINT_INFEASIBLE", False)
                )
                aggregated_metrics[v_key][pol]["infeasible_seed_count"] = infeas_count
                aggregated_metrics[v_key][pol]["infeasible_seeds"] = [
                    s for s in SEEDS
                    if all_seed_results[str(s)][v_key][pol].get("FPR_CONSTRAINT_INFEASIBLE", False)
                ]

            for ts in ["chronological_test", "novel_feature_test"]:
                aggregated_metrics[v_key][pol][ts] = {}
                for mf in metric_fields:
                    vals = [all_seed_results[str(s)][v_key][pol][ts][mf] for s in SEEDS]
                    aggregated_metrics[v_key][pol][ts][mf] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "min": float(np.min(vals)),
                        "max": float(np.max(vals)),
                        "values": vals,
                    }

    # Save deliverables
    logger.info("Saving Experiment 4 deliverables...")

    # A. Client Diagnosis JSON
    diag_path = EXP4_DIR / "exp4_client_diagnosis.json"
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(client_diagnoses_by_seed, f, indent=2)
    logger.info(f"Saved: {diag_path}")

    # B. Per-Seed Results JSON
    per_seed_path = EXP4_DIR / "exp4_per_seed_results.json"
    with open(per_seed_path, "w", encoding="utf-8") as f:
        json.dump(all_seed_results, f, indent=2)
    logger.info(f"Saved: {per_seed_path}")

    # C. Aggregated Metrics JSON
    metrics_path = EXP4_DIR / "exp4_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(aggregated_metrics, f, indent=2)
    logger.info(f"Saved: {metrics_path}")

    # D. Configuration Record JSON
    config_record = {
        "experiment_id": "EXP-04-EXTREME-NON-IID-AGGREGATION",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seeds": SEEDS,
        "dirichlet_alpha": DIRICHLET_ALPHA,
        "aggregation_strategies_evaluated": aggregation_strategies,
        "variants_evaluated": all_variant_keys,
        "total_training_runs": len(all_variant_keys) * len(SEEDS),
        "total_test_evaluations": len(all_variant_keys) * len(SEEDS) * 3 * 2,
        "hardware_environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
        },
    }
    cfg_path = EXP4_DIR / "exp4_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(config_record, f, indent=2)
    logger.info(f"Saved: {cfg_path}")

    # E. Summary Report JSON
    summary_report = {
        "experiment_id": "EXP-04-EXTREME-NON-IID-AGGREGATION",
        "timestamp": config_record["timestamp"],
        "total_experiment_duration_seconds": total_experiment_duration,
        "hardware_environment": config_record["hardware_environment"],
        "client_diagnoses": client_diagnoses_by_seed,
        "aggregated_metrics": aggregated_metrics,
    }
    report_json_path = EXP4_DIR / "exp4_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    logger.info(f"Saved: {report_json_path}")

    return summary_report


if __name__ == "__main__":
    run_experiment_4()
