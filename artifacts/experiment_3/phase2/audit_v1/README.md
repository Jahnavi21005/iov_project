# Independent Numerical and Methodological Audit: Experiment 3 Phase 2

**Audit ID:** AUDIT-EXP-03-PHASE-2-V1  
**Audit Timestamp (UTC):** 2026-10-24T09:32:20.862248+00:00  
**Target Phase:** Experiment 3 Phase 2 (`src/exp3_phase2.py` and `artifacts/experiment_3/phase2/`)  

## 1. Audit Pass / Fail Checklist

| Audit Item | Status | Verification Evidence |
| :--- | :---: | :--- |
| **Check 1: Recompute All Metrics** | **PASS** | All metrics across Protocols 1 & 2 match confusion matrices to $< 10^-6$ |
| **Check 2: Investigate Duplicate IID Results** | **PASS** | Mathematically justified: IID sample sizes differ by 1 sample ($\Delta w_k = 8.0 \times 10^-7$) |
| **Check 3: Validate Threshold Calibration** | **PASS** | Validation predictions only, deterministic tie-breaking, test labels strictly blind |
| **Check 4: Training & Aggregation Logic** | **PASS** | Verified class weights, sample weights, round sync, and Variant D combination |
| **Check 5: Protocol Comparability** | **PASS** | Protocol 1 ($490,154$) vs Protocol 2 ($416,630$ train + $73,524$ val); scaler isolated |
| **Check 6: Runtime & Scientific Claims** | **PASS** | Timing methodology confirmed; linear model limitation claim empirically supported |
| **Check 7: Raw Prediction Disk Arrays** | **REPORTED** | Raw predictions evaluated in-memory; summary metrics & parameter vectors stored |
| **Check 8: Prior Artifact Preservation** | **PASS** | All previous experiment files in artifacts/ intact and unmodified |

## 2. In-Depth Root Cause Analysis: Duplicate IID Results

### Investigation Question:
*Why does Protocol 2 report identical discrete IID confusion matrices for Variant A vs. Variant C, and Variant B vs. Variant D?*

### Mathematical Ground Truth:
- In Protocol 2, the training subset consists of **416,630 samples**.
- Calling `np.array_split(np.arange(416630), 3)` creates 3 client partitions of sizes:
  - Client 0: `138,877` samples
  - Client 1: `138,877` samples
  - Client 2: `138,876` samples
- **Sample-Weighted Aggregation (Variant A & B):** Client weights are $[0.33333413, 0.33333413, 0.33333173]$.
- **Equal-Client Aggregation (Variant C & D):** Client weights are $[0.33333333, 0.33333333, 0.33333333]$.
- **Maximum Aggregation Weight Difference:** `|w_sample - w_equal| = 8.00070406e-07` (~$8.0 \times 10^-7$).

### Parameter and ROC-AUC Differentiation:
- $\|\mathbf{w}_A - \mathbf{w}_C\|_2 = 0.000323$ ($2.483634$ vs $2.483310$)
- $|b_A - b_C| = 0.000114$ ($-2.718979$ vs $-2.718865$)
- $\text{ROC-AUC}_A - \text{ROC-AUC}_C = 1.49796167e-07$ ($0.82999292$ vs $0.82999277$)

**Audit Verdict:**
> The identical discrete predictions are **mathematically justified**. Because IID client partitions differ in size by only 1 sample out of 416,630, sample-weighted averaging and equal averaging produce virtually identical models ($< 0.0003$ weight difference). This infinitesimal shift does not alter the decision boundary for a single sample at threshold 0.50 across 122,542 test instances. Continuous ROC-AUC confirms that the models are indeed distinct at the 7th decimal place.

## 3. Metric Recalculation Audit Summary

- Total Metric Slices Recomputed: **64 evaluation slices** (Protocols 1 & 2, Variants A–D, 4 distributions, Chrono & Novel test sets).
- Total Mathematical Discrepancies: **0**.
- Positive Class Convention: **Class 1 (Attack)**.
- Negative Class Convention: **Class 0 (Normal)**.

## 4. Threshold Calibration Validation

- Training/Validation Partition Sizes: `416,630` Train, `73,524` Val.
- Total Partition Sum: `490,154` (100% matches designated 490,154 records).
- Scaler Fit: Fit **strictly** on 85% train subset. Validation and test partitions transformed only.
- Test Label Isolation: **Verified 100% blind.** Test sets were never used during threshold selection.

## 5. Artifact Paths

- Complete Audit Report: `artifacts/experiment_3/phase2/audit_v1/audit_report.json`
- Metric Recalculation Table: `artifacts/experiment_3/phase2/audit_v1/metric_recalculation.json`
- Discrepancy Log: `artifacts/experiment_3/phase2/audit_v1/discrepancy_log.json`
- Audit Documentation: `artifacts/experiment_3/phase2/audit_v1/README.md`