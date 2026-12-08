"""
Experiment 5: Hybrid Proximal-Balanced Federated Learning (FedProx-CB) and Communication-Round Scaling.
Script ID: EXP-05-FEDPROX-CB-SCALING
Version: v1.0

Objectives:
1. Controlled Round Scaling:
   - Evaluate Class-Balanced FedAvg across communication rounds R in {3, 5, 10, 20}.
   - Benchmark convergence on extreme non-IID label skew (Dirichlet alpha=0.1) across seeds [42, 100, 2024].
   - Determine whether additional communication rounds resolve the Seed 2024 starvation bottleneck.
2. FedProx-CB Proximal Regularization:
   - Implement FedProx local training with proximal penalty: (mu / 2) * ||Theta_local - Theta_global_start||^2.
   - Test mu in {0.0, 0.001, 0.01, 0.1} to evaluate local client drift mitigation.
   - Verify mu=0.0 equivalence to baseline unregularized local objective.
3. Strict Zero-Leakage Protocol:
   - StandardScaler fit strictly on 416,630-sample training subset.
   - Operating thresholds calibrated strictly on 73,524-sample validation split.
   - Chronological Stream Test (N=122,542) and Zero-Overlap Novel Test (N=23,298) isolated until final inference.
   - Separate reporting for Fixed 0.50, Validation F1-Optimal, and Validation FPR-Constrained (<= 5%).
4. Inference Latency & ONNX Runtime Benchmark:
   - Compare PyTorch CPU vs ONNX Runtime CPU single-frame latency (batch_size=1, 100 warmup, 1000 timed reps).
   - Report median, p95, and p99 for model-only and preprocessing-inclusive execution.
   - Record automotive ECU execution constraints.

Preserves all historical artifacts from Experiments 1–4.
Saves all outputs under artifacts/experiment_5/.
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
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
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
    evaluate_predictions,
    partition_dirichlet_labels,
)
from src.exp4_extreme_non_iid import (
    class_balanced_fedavg,
    diagnose_client_partitions,
)
from src.utils import ensure_dir, setup_logger

logger = setup_logger("exp5_fedprox_scaling")

EXP5_DIR = config.ARTIFACTS_DIR / "experiment_5"
SEEDS = [42, 100, 2024]
DIRICHLET_ALPHA = 0.1
NUM_CLIENTS = 3
BATCH_SIZE = 256
LOCAL_EPOCHS = 1
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75

ROUND_SCALING_SETTINGS = [3, 5, 10, 20]
FEDPROX_MU_SETTINGS = [0.0, 0.001, 0.01, 0.1]
FEDPROX_BASE_ROUNDS = 5  # Controlled base rounds for FedProx mu ablation


# =============================================================================
# 1. FedProx Local Trainer Implementation
# =============================================================================

def compute_fedprox_penalty(
    local_model: nn.Module,
    global_snapshot: Dict[str, torch.Tensor],
    mu: float,
) -> torch.Tensor:
    """
    Computes the FedProx proximal penalty: (mu / 2) * sum_p ||Theta_p - Theta_global_p||^2.
    When mu == 0.0, returns exact zero scalar without graph construction.
    """
    if mu <= 0.0:
        return torch.tensor(0.0, dtype=torch.float32, device=next(local_model.parameters()).device)

    penalty = torch.tensor(0.0, dtype=torch.float32, device=next(local_model.parameters()).device)
    for name, param in local_model.named_parameters():
        if param.requires_grad and name in global_snapshot:
            diff = param - global_snapshot[name]
            penalty = penalty + torch.sum(diff ** 2)

    return (mu / 2.0) * penalty


def train_fedprox_cb_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    client_partitions: List[np.ndarray],
    num_rounds: int,
    mu: float,
    random_seed: int,
    epochs_per_round: int = LOCAL_EPOCHS,
    batch_size: int = BATCH_SIZE,
    gamma: float = FOCAL_GAMMA,
    alpha: float = FOCAL_ALPHA,
) -> Tuple[FedMLP, Dict[str, Any]]:
    """
    Trains Fed-MLP under Hybrid FedProx with Class-Balanced FedAvg aggregation.
    - Global parameter fusion: Class-Balanced FedAvg.
    - Local objective: BinaryFocalLoss + (mu / 2) * ||Theta - Theta_global||^2.
    - Fresh AdamW optimizer per client per round.
    """
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    global_model = FedMLP(input_dim=10, dropout_rate=0.1)
    loss_fn = BinaryFocalLoss(gamma=gamma, alpha=alpha, reduction="mean")

    client_class_counts = [
        {int(c): int(cnt) for c, cnt in zip(*np.unique(y_train[part], return_counts=True))}
        for part in client_partitions
    ]

    telemetry = {
        "num_rounds": num_rounds,
        "mu": mu,
        "random_seed": random_seed,
        "rounds_telemetry": [],
        "final_aggregation_weights": [],
    }

    t0_train = time.perf_counter()

    for r in range(1, num_rounds + 1):
        t0_round = time.perf_counter()
        client_local_states = []
        client_task_losses = []
        client_prox_losses = []

        # Create detached snapshot of global model parameters for proximal penalty
        global_snapshot = {
            name: param.detach().clone()
            for name, param in global_model.named_parameters()
            if param.requires_grad
        }

        for cid, part_indices in enumerate(client_partitions):
            client_seed = random_seed + cid * 100 + r * 10
            torch.manual_seed(client_seed)
            np.random.seed(client_seed)

            local_model = copy.deepcopy(global_model)
            local_model.train()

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

            round_task_loss = 0.0
            round_prox_loss = 0.0
            num_batches = 0

            for epoch in range(epochs_per_round):
                for b_x, b_y in loader:
                    optimizer.zero_grad()
                    logits = local_model(b_x)
                    task_loss = loss_fn(logits, b_y)

                    if mu > 0.0:
                        prox_penalty = compute_fedprox_penalty(local_model, global_snapshot, mu=mu)
                        total_loss = task_loss + prox_penalty
                        round_prox_loss += prox_penalty.item()
                    else:
                        total_loss = task_loss

                    total_loss.backward()
                    optimizer.step()

                    round_task_loss += task_loss.item()
                    num_batches += 1

            client_task_losses.append(round_task_loss / max(num_batches, 1))
            client_prox_losses.append(round_prox_loss / max(num_batches, 1))
            client_local_states.append(local_model.state_dict())

        # Class-Balanced Aggregation
        old_params = copy.deepcopy(global_model.state_dict())
        new_global_dict, weights_applied = class_balanced_fedavg(client_local_states, client_class_counts)
        global_model.load_state_dict(new_global_dict)

        # Global convergence delta norm
        delta_norm = 0.0
        for k in old_params.keys():
            diff = (new_global_dict[k] - old_params[k]).float()
            delta_norm += torch.norm(diff).item() ** 2
        delta_norm = float(np.sqrt(delta_norm))

        round_duration = float(time.perf_counter() - t0_round)
        telemetry["rounds_telemetry"].append({
            "round": r,
            "duration_seconds": round_duration,
            "mean_task_loss": float(np.mean(client_task_losses)),
            "client_task_losses": [float(l) for l in client_task_losses],
            "mean_prox_loss": float(np.mean(client_prox_losses)),
            "param_delta_norm": delta_norm,
        })
        telemetry["final_aggregation_weights"] = weights_applied

    telemetry["total_training_duration_seconds"] = float(time.perf_counter() - t0_train)
    return global_model, telemetry


# =============================================================================
# 2. ONNX Export and Inference Latency Benchmarks
# =============================================================================

def benchmark_single_frame_inference(
    pytorch_model: FedMLP,
    scaler: StandardScaler,
    onnx_output_path: Path,
    num_warmup: int = 100,
    num_reps: int = 1000,
) -> Dict[str, Any]:
    """
    Benchmarks single-frame execution (batch_size=1) comparing PyTorch CPU vs ONNX Runtime CPU.
    Separates input preparation / preprocessing from model-only forward pass.
    """
    pytorch_model.eval()

    # Synthetic single CAN frame raw vector (10 features: CAN_ID, DLC, DATA_0..DATA_7)
    sample_raw = np.array([[0x140, 8, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07]], dtype=np.float64)

    # 1. Export to ONNX if available, otherwise record fallback
    dummy_input = torch.tensor(scaler.transform(sample_raw), dtype=torch.float32)
    ensure_dir(onnx_output_path.parent)
    
    ort_session = None
    ort_input_name = None
    onnx_error_msg = None

    try:
        torch.onnx.export(
            pytorch_model,
            dummy_input,
            str(onnx_output_path),
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        )

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        ort_session = ort.InferenceSession(str(onnx_output_path), sess_options, providers=["CPUExecutionProvider"])
        ort_input_name = ort_session.get_inputs()[0].name
    except Exception as e:
        onnx_error_msg = f"ONNX export/runtime unavailable: {str(e)}"
        logger.warning(f"Could not initialize ONNX runtime session: {onnx_error_msg}. Falling back to PyTorch CPU.")

    # --- Benchmark A: Input Preprocessing Latency ---
    # Measures: raw vector -> scaler.transform() -> float32 conversion
    prep_times = []
    for _ in range(num_warmup):
        _ = scaler.transform(sample_raw).astype(np.float32)

    for _ in range(num_reps):
        t0 = time.perf_counter()
        _ = scaler.transform(sample_raw).astype(np.float32)
        prep_times.append((time.perf_counter() - t0) * 1e6)  # microseconds

    # --- Benchmark B: PyTorch CPU Model-Only ---
    sample_scaled_torch = torch.tensor(scaler.transform(sample_raw), dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(num_warmup):
            _ = torch.sigmoid(pytorch_model(sample_scaled_torch))

        pytorch_model_times = []
        for _ in range(num_reps):
            t0 = time.perf_counter()
            _ = torch.sigmoid(pytorch_model(sample_scaled_torch))
            pytorch_model_times.append((time.perf_counter() - t0) * 1e6)

    # --- Benchmark C: PyTorch CPU Preprocessing-Inclusive ---
    with torch.inference_mode():
        pytorch_full_times = []
        for _ in range(num_reps):
            t0 = time.perf_counter()
            s_scaled = scaler.transform(sample_raw).astype(np.float32)
            t_in = torch.tensor(s_scaled, dtype=torch.float32)
            _ = torch.sigmoid(pytorch_model(t_in))
            pytorch_full_times.append((time.perf_counter() - t0) * 1e6)

    # --- Benchmark D: ONNX Runtime CPU Model-Only ---
    sample_scaled_np = scaler.transform(sample_raw).astype(np.float32)
    onnx_model_times = []
    onnx_full_times = []

    if ort_session is not None:
        for _ in range(num_warmup):
            _ = ort_session.run(None, {ort_input_name: sample_scaled_np})

        for _ in range(num_reps):
            t0 = time.perf_counter()
            _ = ort_session.run(None, {ort_input_name: sample_scaled_np})
            onnx_model_times.append((time.perf_counter() - t0) * 1e6)

        # --- Benchmark E: ONNX Runtime CPU Preprocessing-Inclusive ---
        for _ in range(num_reps):
            t0 = time.perf_counter()
            s_scaled = scaler.transform(sample_raw).astype(np.float32)
            _ = ort_session.run(None, {ort_input_name: s_scaled})
            onnx_full_times.append((time.perf_counter() - t0) * 1e6)

    def summarize_latencies(lat_list: List[float]) -> Dict[str, Any]:
        if not lat_list:
            return {"status": "unavailable", "note": onnx_error_msg or "Not executed"}
        arr = np.array(lat_list)
        return {
            "median_us": float(np.median(arr)),
            "p95_us": float(np.percentile(arr, 95)),
            "p99_us": float(np.percentile(arr, 99)),
            "mean_us": float(np.mean(arr)),
            "std_us": float(np.std(arr, ddof=1)),
            "min_us": float(np.min(arr)),
            "max_us": float(np.max(arr)),
        }

    return {
        "benchmark_environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
            "num_threads": 1,
            "warmup_iterations": num_warmup,
            "timed_repetitions": num_reps,
            "batch_size": 1,
        },
        "preprocessing_preparation_only": summarize_latencies(prep_times),
        "pytorch_cpu": {
            "model_only": summarize_latencies(pytorch_model_times),
            "preprocessing_inclusive": summarize_latencies(pytorch_full_times),
        },
        "onnxruntime_cpu": {
            "model_only": summarize_latencies(onnx_model_times),
            "preprocessing_inclusive": summarize_latencies(onnx_full_times),
        },
        "automotive_ecu_disclaimer": (
            "Desktop CPU measurements (Intel/AMD x86_64) provide algorithmic comparisons only. "
            "Microsecond-level performance on automotive ECUs (e.g. ARM Cortex-M7 or Infineon AURIX TriCore) "
            "requires compiled C/C++ firmware or hardware-in-the-loop (HIL) profiling and cannot be claimed from desktop runtimes."
        ),
    }


# =============================================================================
# 3. Main Experiment 5 Execution Pipeline
# =============================================================================

def run_experiment_5() -> Dict[str, Any]:
    """
    Executes Experiment 5: Round Scaling and FedProx-CB.
    """
    logger.info("=" * 80)
    logger.info(" EXPERIMENT 5: HYBRID FEDPROX-CB & COMMUNICATION-ROUND SCALING")
    logger.info("=" * 80)

    ensure_dir(EXP5_DIR)
    t_start_exp5 = time.perf_counter()

    # 1. Load active chronological and novel datasets
    logger.info("Loading active chronological datasets...")
    X_train_raw, y_train, X_chrono_raw, y_chrono, _ = extract_active_chronological_data(stride=25)
    X_novel_raw, y_novel, overlap_stats = compute_zero_overlap_subset(X_train_raw, y_train, X_chrono_raw, y_chrono)

    logger.info(f"Loaded: Train={len(y_train):,}, Chrono_Test={len(y_chrono):,}, Novel_Test={len(y_novel):,}")

    # Build experiment configurations
    # Phase 2: Round Scaling with CB-FedAvg (mu=0.0)
    # Phase 3: FedProx mu Ablation (R=5)
    variants_to_run = []

    # Round scaling variants (mu=0.0)
    for r in ROUND_SCALING_SETTINGS:
        variants_to_run.append({
            "variant_id": f"CB_FedAvg_R{r}",
            "phase": "round_scaling",
            "num_rounds": r,
            "mu": 0.0,
            "description": f"Class-Balanced FedAvg with R={r} rounds, unregularized local training (mu=0.0)",
        })

    # FedProx mu variants (R=FEDPROX_BASE_ROUNDS=5)
    # Note: mu=0.0 is CB_FedAvg_R5
    for mu_val in [0.001, 0.01, 0.1]:
        variants_to_run.append({
            "variant_id": f"FedProx_CB_R5_mu{mu_val}",
            "phase": "fedprox_ablation",
            "num_rounds": FEDPROX_BASE_ROUNDS,
            "mu": mu_val,
            "description": f"FedProx-CB with R=5 rounds and proximal parameter mu={mu_val}",
        })

    all_seed_results: Dict[str, Any] = {}
    client_diagnoses_by_seed: Dict[str, Any] = {}

    best_model_for_benchmark = None
    best_scaler_for_benchmark = None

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

        if best_scaler_for_benchmark is None:
            best_scaler_for_benchmark = scaler

        # Client partition (Dirichlet alpha=0.1)
        client_parts, part_meta = partition_dirichlet_labels(
            y_train_sub,
            alpha=DIRICHLET_ALPHA,
            num_clients=NUM_CLIENTS,
            min_samples=1000,
            random_seed=seed,
        )

        seed_diag = diagnose_client_partitions(y_train_sub, client_parts, random_seed=seed)
        client_diagnoses_by_seed[seed_str] = seed_diag

        for v_cfg in variants_to_run:
            v_id = v_cfg["variant_id"]
            num_r = v_cfg["num_rounds"]
            mu_val = v_cfg["mu"]

            logger.info(f"Training [Seed {seed}] {v_id} (R={num_r}, mu={mu_val})...")
            t0_run = time.perf_counter()

            model, telemetry = train_fedprox_cb_mlp(
                X_train=X_train_sub_scaled,
                y_train=y_train_sub,
                client_partitions=client_parts,
                num_rounds=num_r,
                mu=mu_val,
                random_seed=seed,
            )
            run_duration = float(time.perf_counter() - t0_run)

            if best_model_for_benchmark is None and v_id == "CB_FedAvg_R10":
                best_model_for_benchmark = model

            # Predict probabilities
            model.eval()
            with torch.inference_mode():
                val_probs = torch.sigmoid(model(torch.tensor(X_val_scaled, dtype=torch.float32))).squeeze(1).numpy()
                chrono_probs = torch.sigmoid(model(torch.tensor(X_chrono_scaled, dtype=torch.float32))).squeeze(1).numpy()
                novel_probs = torch.sigmoid(model(torch.tensor(X_novel_scaled, dtype=torch.float32))).squeeze(1).numpy()

            # Calibrate thresholds on validation data ONLY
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
            fpr_inf = calib["policy_fpr_constrained"]["FPR_CONSTRAINT_INFEASIBLE"]
            eval_chrono_fpr = evaluate_predictions(y_chrono, chrono_probs, threshold=th_fpr)
            eval_novel_fpr = evaluate_predictions(y_novel, novel_probs, threshold=th_fpr)

            all_seed_results[seed_str][v_id] = {
                "seed": seed,
                "variant_id": v_id,
                "phase": v_cfg["phase"],
                "num_rounds": num_r,
                "mu": mu_val,
                "training_duration_seconds": run_duration,
                "telemetry": telemetry,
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
                    "FPR_CONSTRAINT_INFEASIBLE": fpr_inf,
                    "feasibility_note": calib["policy_fpr_constrained"]["feasibility_note"],
                    "chronological_test": eval_chrono_fpr,
                    "novel_feature_test": eval_novel_fpr,
                },
            }

    total_experiment_duration = float(time.perf_counter() - t_start_exp5)
    logger.info(f"Experiment 5 training runs completed in {total_experiment_duration:.2f} seconds.")

    # 4. Latency and ONNX Benchmark
    logger.info("Executing Phase 6 Inference Latency Benchmarks (PyTorch CPU vs ONNX Runtime CPU)...")
    onnx_path = EXP5_DIR / "fedmlp_exp5.onnx"
    latency_report = benchmark_single_frame_inference(
        pytorch_model=best_model_for_benchmark if best_model_for_benchmark is not None else model,
        scaler=best_scaler_for_benchmark,
        onnx_output_path=onnx_path,
        num_warmup=100,
        num_reps=1000,
    )

    # 5. Compute aggregate metrics across seeds
    all_variant_ids = [v["variant_id"] for v in variants_to_run]
    metric_fields = ["accuracy", "precision", "recall", "f1_score", "fpr", "roc_auc", "pr_auc"]
    aggregated_metrics: Dict[str, Any] = {}

    for v_id in all_variant_ids:
        aggregated_metrics[v_id] = {}
        for pol in ["threshold_050", "threshold_f1_optimal", "threshold_fpr_constrained"]:
            aggregated_metrics[v_id][pol] = {}

            thresh_vals = [all_seed_results[s][v_id][pol]["threshold"] for s in [str(x) for x in SEEDS]]
            aggregated_metrics[v_id][pol]["threshold"] = {
                "mean": float(np.mean(thresh_vals)),
                "std": float(np.std(thresh_vals, ddof=1)),
                "values": thresh_vals,
            }

            if pol == "threshold_fpr_constrained":
                infeas_cnt = sum(
                    1 for s in [str(x) for x in SEEDS]
                    if all_seed_results[s][v_id][pol].get("FPR_CONSTRAINT_INFEASIBLE", False)
                )
                aggregated_metrics[v_id][pol]["infeasible_seed_count"] = infeas_cnt
                aggregated_metrics[v_id][pol]["infeasible_seeds"] = [
                    int(s) for s in [str(x) for x in SEEDS]
                    if all_seed_results[s][v_id][pol].get("FPR_CONSTRAINT_INFEASIBLE", False)
                ]

            for ts in ["chronological_test", "novel_feature_test"]:
                aggregated_metrics[v_id][pol][ts] = {}
                for mf in metric_fields:
                    vals = [all_seed_results[s][v_id][pol][ts][mf] for s in [str(x) for x in SEEDS]]
                    aggregated_metrics[v_id][pol][ts][mf] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "min": float(np.min(vals)),
                        "max": float(np.max(vals)),
                        "worst": float(np.min(vals)) if mf in ["recall", "f1_score", "accuracy", "precision", "pr_auc", "roc_auc"] else float(np.max(vals)),
                        "values": vals,
                    }

    # Save deliverables
    logger.info("Saving Experiment 5 deliverables...")

    # A. Client Diagnosis JSON
    diag_path = EXP5_DIR / "exp5_client_diagnosis.json"
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(client_diagnoses_by_seed, f, indent=2)

    # B. Per-Seed Results JSON
    per_seed_path = EXP5_DIR / "exp5_per_seed_results.json"
    with open(per_seed_path, "w", encoding="utf-8") as f:
        json.dump(all_seed_results, f, indent=2)

    # C. Aggregated Metrics JSON
    metrics_path = EXP5_DIR / "exp5_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(aggregated_metrics, f, indent=2)

    # D. Configuration Record JSON
    config_record = {
        "experiment_id": "EXP-05-FEDPROX-CB-SCALING",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seeds": SEEDS,
        "dirichlet_alpha": DIRICHLET_ALPHA,
        "round_scaling_settings": ROUND_SCALING_SETTINGS,
        "fedprox_mu_settings": FEDPROX_MU_SETTINGS,
        "fedprox_base_rounds": FEDPROX_BASE_ROUNDS,
        "variants_evaluated": all_variant_ids,
        "total_training_runs": len(all_variant_ids) * len(SEEDS),
        "total_test_evaluations": len(all_variant_ids) * len(SEEDS) * 3 * 2,
        "dataset_samples": {
            "train_subset": 416630,
            "val_calibration": 73524,
            "chronological_test": 122542,
            "novel_feature_test": 23298,
        },
        "hardware_environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
        },
    }
    cfg_path = EXP5_DIR / "exp5_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(config_record, f, indent=2)

    # E. Summary Report JSON
    summary_report = {
        "experiment_id": "EXP-05-FEDPROX-CB-SCALING",
        "timestamp": config_record["timestamp"],
        "total_experiment_duration_seconds": total_experiment_duration,
        "hardware_environment": config_record["hardware_environment"],
        "latency_benchmark": latency_report,
        "client_diagnoses": client_diagnoses_by_seed,
        "aggregated_metrics": aggregated_metrics,
    }
    report_json_path = EXP5_DIR / "exp5_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)

    logger.info("All Experiment 5 JSON deliverables written successfully.")
    return summary_report


if __name__ == "__main__":
    run_experiment_5()
