# Audit Report: Experiment 2 (Non-IID Federated Learning Evaluation)

**Audit ID:** AUDIT-EXP-02-V2  
**Audit Timestamp (UTC):** 2026-10-24T09:04:05.520423+00:00  
**Environment:** Windows-11-10.0.26300-SP0 | Python 3.13.3  

## 1. Audit Pass/Fail Checklist

| Audit Verification Check | Result | Evidence / Notes |
| :--- | :---: | :--- |
| 1. Every client's sample count equals normal + attack | **PASS** | Recalculated for all clients across all alphas & IID |
| 2. Total client samples sum exactly to 490,154 | **PASS** | Exact sum verified across all configs |
| 3. Pairwise client disjointness (0% mutual overlap) | **PASS** | Intersection set cardinality == 0 |
| 4. Complete training set coverage (100% union match) | **PASS** | Union set cardinality == 490,154 |
| 5. Zero test-set contamination | **PASS** | Chrono (122,542) & Novel (23,298) strictly isolated |
| 6. Preprocessing fitted strictly on training data | **PASS** | StandardScaler fit only on X_train |
| 7. Metric & confusion matrix mathematical consistency | **PASS** | Accuracy, Precision, Recall, F1 verified from TP/TN/FP/FN |
| 8. Continuous ROC-AUC calculation verified | **PASS** | Uses continuous predict_proba, not binary threshold |
| 9. Alpha=0.1 all-normal prediction claim verified | **PASS** | max(decision_score) = -1.94 < 0; max(proba) = 0.125 < 0.5 |
| 10. Unsupported narrative claims identified & corrected | **PASS** | 3 narrative discrepancies documented in discrepancy log |
| 11. Preservation of prior experiment artifacts | **PASS** | All original files in artifacts/ untouched |

## 2. Partition & Sample Distribution Audit

| Alpha Config | Client | Sample Count | Normal Count | Attack Count | Local Attack % | Global Attack Share % | Missing Class |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.1 | Client 0 | 93,027 | 18,788 | 74,239 | 79.80% | 99.52% | None |
| 0.1 | Client 1 | 396,010 | 395,856 | 154 | 0.04% | 0.21% | None |
| 0.1 | Client 2 | 1,117 | 916 | 201 | 17.99% | 0.27% | None |
| 0.5 | Client 0 | 306,052 | 233,171 | 72,881 | 23.81% | 97.70% | None |
| 0.5 | Client 1 | 170,296 | 169,364 | 932 | 0.55% | 1.25% | None |
| 0.5 | Client 2 | 13,806 | 13,025 | 781 | 5.66% | 1.05% | None |
| 1.0 | Client 0 | 235,639 | 167,264 | 68,375 | 29.02% | 91.66% | None |
| 1.0 | Client 1 | 117,114 | 112,865 | 4,249 | 3.63% | 5.70% | None |
| 1.0 | Client 2 | 137,401 | 135,431 | 1,970 | 1.43% | 2.64% | None |
| IID | Client 0 | 163,385 | 130,783 | 32,602 | 19.95% | 43.71% | None |
| IID | Client 1 | 163,385 | 136,234 | 27,151 | 16.62% | 36.40% | None |
| IID | Client 2 | 163,384 | 148,543 | 14,841 | 9.08% | 19.90% | None |

## 3. Alpha = 0.1 Model Collapse Analysis

- **Global Intercept ($b$):** `-6.6423`
- **Global Weight Norm ($\|\mathbf{w}\|_2$):** `1.7873`
- **Max Decision Function Score on Stream Test:** `-1.8995`
- **Max Sigmoid Probability on Stream Test:** `0.1302`
- **Decision Threshold:** `0.5`
- **Predicted Class Distribution:** `[0]` (100% Class 0 - Normal)
- **Empirical Finding:** Because max decision score is -1.8995 < 0, the maximum predicted sigmoid probability is 0.1302 < 0.5. Therefore, at threshold 0.5, every single test instance is predicted as class 0 (Normal). However, because predict_proba outputs continuous ranking values (25490 distinct levels), ROC-AUC evaluates to 0.8283.

## 4. Narrative Discrepancy Log

### DISCREPANCY-01: Narrative Attack Distribution Claim
- **Location:** `consolidated_report.json (line 475)`
- **Claimed Statement:** *"At alpha=0.1, Client 0 receives 99.27% of all attack frames while Clients 1 and 2 observe 0.00% attacks."*
- **Empirical Ground Truth:** Client 0 received 74,239 attacks (99.524% of total). Client 1 received 154 attacks (0.206% of total). Client 2 received 201 attacks (0.269% of total). Neither Client 1 nor Client 2 had 0.00% attacks (though their attack counts were very low: 154 and 201).
- **Severity:** `LOW`
- **Impact on Scientific Conclusions:** Minimal. Client 0 still contains >99.5% of all attacks, confirming extreme label skew.

### DISCREPANCY-02: Narrative Model Metric Attribution Error
- **Location:** `consolidated_report.json (line 475)`
- **Claimed Statement:** *"Despite this extreme label skew, FedAvg aggregates parameters effectively using sample weighting, achieving 91.95% accuracy and 57.69% attack recall on the chronological stream."*
- **Empirical Ground Truth:** FedAvg (Alpha=0.1) achieved 85.05% accuracy and 0.00% attack recall (predicting all normal). The 91.95% accuracy and 57.69% recall belongs to Centralized SGD, NOT FedAvg (Alpha=0.1). At alpha=0.1, FedAvg suffered from client weighting bias where Client 1 (80.79% of sample weight, 99.96% normal) overwhelmed Client 0's updates during aggregation, causing complete recall collapse.
- **Severity:** `HIGH`
- **Impact on Scientific Conclusions:** Substantial narrative contradiction: the narrative claim suggested FedAvg survived extreme skew, whereas the actual data demonstrates that FedAvg collapsed to 0.00% recall under extreme skew. Correcting this narrative reinforces the core scientific conclusion that extreme non-IID label skew degrades FedAvg.

### DISCREPANCY-03: Narrative Template Carryover
- **Location:** `consolidated_report.json (line 474)`
- **Claimed Statement:** *"FedAvg maintains high accuracy (89.65% to 92.20%) across all alphas, but attack recall varies from 30.97% (IID) to 58.74% (Alpha=0.5)."*
- **Empirical Ground Truth:** Actual measured stream test accuracies were: FedAvg (IID) = 89.48%, Alpha=1.0 = 92.90%, Alpha=0.5 = 92.96%, Alpha=0.1 = 85.05%. Actual measured stream test recalls were: FedAvg (IID) = 29.76%, Alpha=1.0 = 56.59%, Alpha=0.5 = 56.25%, Alpha=0.1 = 0.00%. The numbers in line 474 were placeholder bounds from an early draft and did not reflect the final exact metrics.
- **Severity:** `MEDIUM`
- **Impact on Scientific Conclusions:** Numerical narrative cleanup. The actual metrics are fully documented in non_iid_metrics.json.

## 5. Granular Runtime Profile

- **Preprocessing Fit & Transform (490,154 rows):** `0.7517 s`
- **Centralized SGD Fit Time:** `4.3593 s`
- **Federated Training Runtimes (3 rounds, 3 clients):**
  - `alpha_1.0`: Total = `1.1457 s`, Client Fit = `0.9216 s`, Aggregation Sim = `0.000261 s`
  - `alpha_0.5`: Total = `1.1332 s`, Client Fit = `0.9174 s`, Aggregation Sim = `0.000199 s`
  - `alpha_0.1`: Total = `1.56 s`, Client Fit = `1.3509 s`, Aggregation Sim = `0.001735 s`
- **Stream Test Inference Latency:** `0.009407 s` (`0.08 µs / sample`)
- **Novel Test Inference Latency:** `0.002298 s` (`0.1 µs / sample`)

## 6. Audit Artifact Paths

- `audit_report.json`: Complete audit data tree.
- `audit_checklist.json`: Machine-verifiable boolean checklist.
- `partition_audit_table.csv`: Client-by-client sample counts and attack shares.
- `discrepancy_log.json`: Detailed discrepancy log and severity ratings.
- `README.md`: This formatted report.