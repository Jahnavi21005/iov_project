# Formal Verification & Reconciliation Audit Report
## Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain

> **Document ID:** `VERIFICATION-AUDIT-REPORT-V1`  
> **Timestamp:** `2026-10-24T16:33:22.902146+00:00`  
> **Mode:** READ-ONLY Verification (Zero model retraining, zero historical artifact overwrites)  

---

## 1. Verified Model Parameter Count & Architecture Discrepancy

### 1.1 Programmatic Parameter Breakdown
Inspection of the actual `FedMLP` model class (`src/exp3_phase3.py`, lines 83–108) and execution of PyTorch `named_parameters()` reveals the exact layer-by-layer structure:

| Layer Component | Parameter Tensor Name | Tensor Shape | Trainable Parameters | Buffer Count | Layer Type |
| :--- | :--- | :---: | :---: | :---: | :--- |
| First Linear Layer Weights | `fc1.weight` | `[64, 10]` | 640 | 0 | `nn.Linear(10, 64)` |
| First Linear Layer Biases | `fc1.bias` | `[64]` | 64 | 0 | `nn.Linear(10, 64)` |
| **Layer Normalization Scale** | **`ln.weight`** | **`[64]`** | **64** | **0** | **`nn.LayerNorm(64)`** |
| **Layer Normalization Shift** | **`ln.bias`** | **`[64]`** | **64** | **0** | **`nn.LayerNorm(64)`** |
| Second Linear Layer Weights | `fc2.weight` | `[32, 64]` | 2,048 | 0 | `nn.Linear(64, 32)` |
| Second Linear Layer Biases | `fc2.bias` | `[32]` | 32 | 0 | `nn.Linear(64, 32)` |
| Final Projection Weights | `fc3.weight` | `[1, 32]` | 32 | 0 | `nn.Linear(32, 1)` |
| Final Projection Bias | `fc3.bias` | `[1]` | 1 | 0 | `nn.Linear(32, 1)` |
| **TOTALS** | — | — | **2,945** | **0** | **Exact Verified Model** |

### 1.2 Mathematical Explanation of the 2,817 vs. 2,945 Discrepancy
- **The 2,817 count:** Represents the sum of only the three fully-connected layers (`fc1` + `fc2` + `fc3`):
  $$\text{Linear Parameters} = (10 \times 64 + 64) + (64 \times 32 + 32) + (32 \times 1 + 1) = 704 + 2,080 + 33 = 2,817$$
  This count omitted the affine scale ($\gamma$) and bias ($\beta$) parameters of `nn.LayerNorm(64)`.
- **The 2,945 count:** Represents the true, complete trainable parameter count of the `FedMLP` module as instantiated and executed in Experiments 3, 4, and 5:
  $$\text{Total Parameters} = 2,817 + (64 + 64) = 2,817 + 128 = 2,945$$
- **Raw FP32 Payload:**
  $$\text{Raw Payload} = 2,945 \times 4\text{ bytes} = 11,780\text{ bytes} = 11.5039\text{ KiB} = 11.7800\text{ kB}$$
  *(Note: 2,817 parameters would have been 11,268 bytes / 11.268 kB. The true model requires 11,780 bytes per raw state dict parameter upload).* 
- **Serialized PyTorch Archive:** `torch.save(model.state_dict())` yields **14,039 bytes** (~14.04 kB) due to ZIP container metadata.

---

## 2. Experiment 5 Metrics & Threshold Policy Verification

Direct recomputation of sample means and sample standard deviations ($ddof=1$) from `artifacts/experiment_5/exp5_per_seed_results.json` confirms **100% mathematical consistency** with `artifacts/experiment_5/exp5_metrics.json`.

### 2.1 Chronological Stream Test ($N = 122,542$)
Policy: **Validation FPR-Constrained Threshold ($	heta^*_{\text{FPR}\le 5\%}$)**

| Variant Name | Calibrated Threshold $\theta^*$ | Attack Recall (Mean ± Std) | False Positive Rate (Mean ± Std) | F1-Score (Mean ± Std) | Precision (Mean ± Std) | ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CB_FedAvg_R5`** | 0.470 ± 0.276 | **94.56 ± 4.62%** | **1.30 ± 1.09%** | **93.68 ± 5.27%** | 92.83 ± 5.90% | 98.21 ± 2.53% |
| **`CB_FedAvg_R10`** | 0.483 ± 0.289 | **95.55 ± 3.59%** | **0.74 ± 0.56%** | **95.67 ± 3.37%** | 95.79 ± 3.20% | 99.26 ± 0.85% |
| **`CB_FedAvg_R20`** | 0.513 ± 0.294 | **95.43 ± 3.35%** | **0.54 ± 0.26%** | **96.12 ± 2.45%** | 96.84 ± 1.57% | 99.53 ± 0.47% |
| **`FedProx_CB_R5_mu0.001`** | 0.610 ± 0.082 | **95.15 ± 2.86%** | **1.85 ± 1.68%** | **92.65 ± 5.25%** | 90.44 ± 8.03% | 98.88 ± 1.08% |

### 2.2 Zero-Overlap Novel Feature Test ($N = 23,298$)
Policy: **Validation FPR-Constrained Threshold ($	heta^*_{\text{FPR}\le 5\%}$)**

| Variant Name | Calibrated Threshold $\theta^*$ | Attack Recall (Mean ± Std) | False Positive Rate (Mean ± Std) | F1-Score (Mean ± Std) | Precision (Mean ± Std) | ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CB_FedAvg_R5`** | 0.470 ± 0.276 | **71.26 ± 24.41%** | **3.26 ± 1.11%** | **73.78 ± 19.43%** | 77.58 ± 12.37% | 93.66 ± 8.11% |
| **`CB_FedAvg_R10`** | 0.483 ± 0.289 | **76.46 ± 19.00%** | **2.91 ± 1.40%** | **78.59 ± 15.44%** | 81.23 ± 11.36% | 96.39 ± 4.34% |
| **`CB_FedAvg_R20`** | 0.513 ± 0.294 | **75.82 ± 17.72%** | **2.54 ± 0.93%** | **79.05 ± 13.73%** | 83.13 ± 8.71% | 97.53 ± 2.81% |
| **`FedProx_CB_R5_mu0.001`** | 0.610 ± 0.082 | **74.34 ± 15.13%** | **4.93 ± 2.59%** | **73.35 ± 14.44%** | 72.48 ± 14.02% | 94.21 ± 4.63% |

---

## 3. Comprehensive Reconciliation of Test FPR Violations (>5%)

### 3.1 Precise Audit Scope and Definitions
- **Constraint Evaluated:** Operational decision threshold calibrated on validation split to satisfy $\text{FPR}_{\text{val}} \le 5.0\%$.
- **Violation Definition:** A run is flagged as a violation if the frozen threshold applied to a TEST set produces $\text{FPR}_{\text{test}} > 0.0500$ (5.0%).
- **Validation FPR Exclusion:** Validation FPR was strictly excluded from violation totals.

### 3.2 Breakdown by Experiment Under the Validation FPR-Constrained Policy

| Experiment Scope | Evaluated Runs | Test Evaluations | Chrono Test Violations (>5%) | Novel Test Violations (>5%) | Total Test Violations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Experiment 3 Phase 3** | 108 runs | 216 evaluations | 7 | 22 | **29** |
| **Experiment 4** | 18 runs | 36 evaluations | 1 | 6 | **7** |
| **Experiment 5** | 21 runs | 42 evaluations | 0 | 7 | **7** |
| **COMBINED (Exp 4 + Exp 5)** | 39 runs | 78 evaluations | 1 | 13 | **14** |
| **GRAND TOTAL (Exp 3 + Exp 4 + Exp 5)** | 147 runs | 294 evaluations | 8 | 35 | **43** |

### 3.3 Reconciling Conflicting Document Summaries
- In `artifacts/final_audit/final_audit_summary.json`, line 38 reported: `"test_fpr_violations_count": 14`.
- **Resolution:** The count of **14** was specifically computed over **Experiment 4 (7 violations) + Experiment 5 (7 violations)**.
- When expanding scope to include **Experiment 3 Phase 3**, there are **29 additional violations** (primarily on `LinearSGD` and non-IID configurations), yielding **43 total violations** across Experiments 3, 4, and 5.
- **Detailed Itemization of Violations in Exp 4 & Exp 5:**
  - **Exp 4 (7 violations):**
    - `FedMLP_Binary_Focal_sample_weighted` [Seed 42, Novel Test]: **7.41%**
    - `LinearSGD_class_balanced` [Seed 42, Novel Test]: **6.94%**
    - `FedMLP_Binary_Focal_equal` [Seed 100, Novel Test]: **5.24%**
    - `FedMLP_Binary_Focal_class_balanced` [Seed 100, Novel Test]: **5.20%**
    - `LinearSGD_equal` [Seed 100, Chrono Test]: **41.68%**
    - `LinearSGD_equal` [Seed 100, Novel Test]: **75.11%**
    - `LinearSGD_sample_weighted` [Seed 100, Novel Test]: **8.44%**
  - **Exp 5 (7 violations):**
    - `FedProx_CB_R5_mu0.1` [Seed 42, Novel Test]: **5.39%**
    - `CB_FedAvg_R3` [Seed 100, Novel Test]: **5.20%**
    - `FedProx_CB_R5_mu0.001` [Seed 100, Novel Test]: **5.59%**
    - `FedProx_CB_R5_mu0.01` [Seed 100, Novel Test]: **16.18%**
    - `FedProx_CB_R5_mu0.001` [Seed 2024, Novel Test]: **7.13%**
    - `FedProx_CB_R5_mu0.01` [Seed 2024, Novel Test]: **5.76%**
    - `FedProx_CB_R5_mu0.1` [Seed 2024, Novel Test]: **7.29%**
- **Crucial Model Selection Finding:**
  For `CB_FedAvg_R5`, `CB_FedAvg_R10`, and `CB_FedAvg_R20`, **THERE ARE ZERO TEST FPR VIOLATIONS (0/3 on Chrono, 0/3 on Novel)** across all three random seeds!

---

## 4. Communication Cost & Network Transport Analysis

### 4.1 Upload Payload Quantification
Based on the verified 2,945 parameter architecture:
- **Raw FP32 Parameter Payload:** $2,945 \times 4\text{ bytes} = \mathbf{11,780\text{ bytes}}$ ($11.780\text{ kB} / 11.504\text{ KiB}$).
  - For $R = 5$ rounds: $5 \times 11.78\text{ kB} = \mathbf{58.90\text{ kB}}$ raw upload.
  - For $R = 10$ rounds: $10 \times 11.78\text{ kB} = \mathbf{117.80\text{ kB}}$ raw upload.
  - *(Note: If computed using the linear-only 2,817 count, $10 \times 11.268\text{ kB} = 112.68\text{ kB}$. Paper should cite the exact 117.80 kB verified raw payload).* 
- **Serialized PyTorch Archive (`state_dict`):** **14,039 bytes** (~14.04 kB) per round, yielding **140.39 kB** for $R = 10$ rounds.

### 4.2 Transport Layer Boundaries (What is NOT Counted)
The reported upload totals represent **application-layer model weights only**. They CANNOT be described as complete on-wire network traffic because they do not include:
1. **Server-to-Client Global Model Downloads:** In each round, clients must download the aggregated global model, which at minimum doubles raw transport traffic ($2 \times 117.8\text{ kB} = 235.6\text{ kB}$).
2. **TCP/IP Segmentation and Protocol Overhead:**
   - A 14,039-byte payload segmented into standard Ethernet MTU (1,500 bytes) / MSS (1,460 bytes) requires **10 TCP segments**.
   - 10 segments $\times$ 40 bytes (TCP + IPv4 headers) adds 400 bytes per transmission, plus TCP connection establishment (3-way handshake) and FIN teardown.
3. **Vehicular Security & Encapsulation:**
   - IEEE 1609.2 / ETSI security envelopes add digital signatures (e.g. ECDSA P-256: 64 bytes) and certificate digests (32 bytes).
4. **RPC & Control Metadata:**
   - gRPC / HTTP2 framing, client ID headers, and round status synchronization messages.

---

## 5. Audit Trail, Evidence Integrity & Verification Checklist

- [x] Verified actual `FedMLP` source code in `src/exp3_phase3.py` and unit test in `tests/test_exp3_phase3.py`.
- [x] Resolved parameter discrepancy: 2,817 (Linear-only) vs 2,945 (Linear + LayerNorm).
- [x] Recomputed sample means and sample standard deviations ($ddof=1$) from `exp5_per_seed_results.json` with 100% precision.
- [x] Audited every test FPR value across Experiments 3, 4, and 5; reconciled 14 (Exp 4+5) vs 43 (Exp 3+4+5).
- [x] Clarified communication accounting (raw FP32 vs serialized archive vs on-wire traffic).
- [x] Verified zero modifications to historical artifacts.

