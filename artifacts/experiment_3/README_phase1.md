# Experiment 3 - Phase 1: Baseline Reproduction and Implementation Audit

**Experiment ID:** EXP-03-IMPROVED-FEDERATED-LEARNING  
**Timestamp (UTC):** 2026-10-24T09:10:28.501650+00:00  
**Reproduction Status:** **EXACT_REPRODUCTION_VERIFIED** (0 discrepancies across all metrics)  

## 1. Codebase Implementation Audit

- **Source File Inspected:** `src/non_iid_eval.py`
- **Global Model Synchronization:** **VERIFIED** — lines 230-231 explicitly copy `global_coef` and `global_intercept` to every client at the start of each round.
- **Local Training Step:** `SGDClassifier(loss='log_loss', penalty='l2', alpha=0.0001).partial_fit(classes=[0, 1])` — Safe for missing classes.
- **Client Sample Weighting:** Standard arithmetic sample weighting $w_k = n_k / N$ — Confirmed vulnerability at $\alpha = 0.1$ where Client 1 (80.79% samples, 99.96% normal) overwhelms attack gradients.
- **Preprocessing Isolation:** `StandardScaler()` fit strictly on training set ($N = 490,154$), test sets transformed downstream.

## 2. Exact Baseline Reproduction Matrix

| Model Configuration | Evaluation Split | Accuracy | Precision | Attack Recall | F1-Score | Continuous ROC-AUC | Exact Match with Exp 2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FedAvg_IID** | Chrono Stream | 89.48% | 99.67% | 29.76% | 45.83% | 0.709660 | **YES (<1e-6)** |
| **FedAvg_IID** | Novel Feature | 85.50% | 85.25% | 3.00% | 5.80% | 0.777322 | **YES (<1e-6)** |
| **FedAvg_Alpha_1.0** | Chrono Stream | 92.90% | 93.27% | 56.59% | 70.44% | 0.832773 | **YES (<1e-6)** |
| **FedAvg_Alpha_1.0** | Novel Feature | 83.49% | 29.59% | 8.00% | 12.59% | 0.479891 | **YES (<1e-6)** |
| **FedAvg_Alpha_0.5** | Chrono Stream | 92.96% | 94.42% | 56.25% | 70.50% | 0.835073 | **YES (<1e-6)** |
| **FedAvg_Alpha_0.5** | Novel Feature | 83.80% | 28.96% | 6.18% | 10.18% | 0.455547 | **YES (<1e-6)** |
| **FedAvg_Alpha_0.1** | Chrono Stream | 85.05% | 0.00% | 0.00% | 0.00% | 0.828274 | **YES (<1e-6)** |
| **FedAvg_Alpha_0.1** | Novel Feature | 85.13% | 0.00% | 0.00% | 0.00% | 0.502097 | **YES (<1e-6)** |

## 3. Discrepancies from Experiment 2

- **Metric Discrepancy Count:** `0`
- **Mathematical Consistency:** All recomputed accuracy, precision, attack recall, F1-score, and ROC-AUC metrics match Experiment 2 saved records to $< 10^{-6}$ precision.

## 4. Proposed Implementation Design (Phases 2–4)

### A. Class-Weighted Local SGD
- Compute global class weights strictly from the training partition: $w_0 = 0.5897$, $w_1 = 3.2855$.
- Apply sample-weighted loss within each client's `partial_fit()` step to balance normal vs. attack gradient magnitudes.

### B. Imbalance-Aware Objective (Cost-Sensitive Scaling)
- Document compatibility limitation: exact Focal Loss requires custom computational graphs incompatible with scikit-learn's optimized Cython SGD.
- Implement Cost-Sensitive Loss via sample weighting without changing the model architecture.

### C. Improved Aggregation Strategy (Equal-Weight FedAvg)
- Control: Standard sample-weighted FedAvg ($w_k = n_k / N$).
- Alternative: Equal-Client FedAvg ($w_k = 1 / K = 1/3$), preventing large, routine-driving normal clients from erasing minority attack gradients.

### D. Validation-Based Decision-Threshold Calibration
- Split 15% stratified holdout strictly from the training partition ($N = 490,154$).
- Optimize $\theta^* \in [0.05, 0.95]$ on validation F1-score.
- Keep both test sets 100% blind.

## 5. Artifact Paths

- Baseline Reproduction Report: `artifacts/experiment_3/baseline_reproduction_report.json`
- Baseline Metrics: `artifacts/experiment_3/baseline_reproduction_metrics.json`
- Phase 1 Audit Config: `artifacts/experiment_3/phase1_audit_config.json`
- Phase 1 Markdown Summary: `artifacts/experiment_3/README_phase1.md`