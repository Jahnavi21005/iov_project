# Defensible Final Model & Architecture Recommendation for Research Paper
## Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain

> **Document ID:** `FINAL-MODEL-RECOMMENDATION-V1`  
> **Timestamp:** `2026-10-24T15:55:33.183437+00:00`  
> **Audit Status:** Verified against Experiments 1–5 empirical JSON deliverables.  

---

## 1. The Recommended Final Model Configuration

Based on an independent cross-experiment Pareto audit of 21 training runs in Experiment 5, 18 runs in Experiment 4, 108 runs in Experiment 3, and baselines from Experiments 1–2, we recommend the following candidate as the primary model for publication:

### Primary Model Specification: **`CB_FedAvg_R10`**
- **Model Architecture:** Federated Multi-Layer Perceptron (`Fed-MLP`)
  - Topology: `Input (10) -> Linear(10, 64) -> ReLU -> Dropout(0.1) -> Linear(64, 32) -> ReLU -> Dropout(0.1) -> Linear(32, 1)`
  - Trainable Parameters: **2,817 parameters**
  - Raw FP32 Parameter Payload: **11,268 bytes** (~11.00 KB per round)
- **Federated Aggregation Strategy:** Class-Balanced Federated Averaging (`CB-FedAvg`)
  - Dynamic client weighting: $w_k \propto \sum_{c} \frac{n_{k,c}}{N_c}$
- **Local Training Objective:** Binary Focal Loss ($\alpha = 0.75$, $\gamma = 2.0$, AdamW $\text{lr} = 10^{-3}$, weight decay $= 10^{-4}$)
- **Communication Rounds:** **$R = 10$ rounds** (Local epochs $E = 1$, Batch size $B = 128$)
- **Proximal Regularization:** $\mu = 0.0$ (Unregularized local objective)
- **Operating Threshold Policy:** **Validation FPR-Constrained Threshold ($\theta^*_{\text{FPR}\le 5\%} = 0.483 \pm 0.289$)**

---

## 2. Rigorous Justification & Empirical Trade-Off Analysis

### 2.1 The Pareto Frontier: Why `CB_FedAvg_R10` Dominates

| Evaluation Criterion | `CB_FedAvg_R3` (Exp 4 Baseline) | `CB_FedAvg_R5` | `CB_FedAvg_R10` (RECOMMENDED) | `CB_FedAvg_R20` | `FedProx_CB_R5_mu0.001` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Chrono Stream Recall (Mean)** | 75.62 ± 36.93% | 94.56 ± 4.62% | **95.55 ± 3.59%** | 95.43 ± 3.35% | 95.15 ± 2.86% |
| **Chrono Stream FPR (Mean)** | 1.96 ± 1.71% | 1.30 ± 1.09% | **0.74 ± 0.56%** | 0.54 ± 0.26% | 1.85 ± 1.68% |
| **Chrono F1-Score (Mean)** | 77.97 ± 30.76% | 93.68 ± 5.27% | **95.67 ± 3.37%** | 96.12 ± 2.45% | 92.65 ± 5.25% |
| **Novel Feature Recall (Mean)** | 68.36 ± 27.31% | 71.26 ± 24.41% | **76.46 ± 19.00%** | 75.82 ± 17.72% | 74.34 ± 15.13% |
| **Novel Feature FPR (Mean)** | 3.03 ± 1.91% | 3.26 ± 1.11% | **2.91 ± 1.40%** | 2.54 ± 0.93% | 4.93 ± 2.59% |
| **Seed 2024 Chrono Recall** | 32.99% | 89.37% | **91.57%** | 91.72% | 93.95% |
| **Seed 2024 Novel Recall** | 37.53% | 43.76% | **55.43%** | 56.24% | 68.01% |
| **Test FPR Violations (>5%)** | 1 (Seed 100 Novel: 5.20%) | **0 (Zero)** | **0 (Zero)** | **0 (Zero)** | **2 (Seed 100: 5.59%, Seed 2024: 7.13%)** |
| **Total Client Upload Payload** | 33.8 KB | 56.3 KB | **112.7 KB** | 225.4 KB | 56.3 KB |
| **Communication Efficiency** | High (3 rounds) | Very High (5 rounds) | **Optimal (10 rounds)** | Diminishing returns (20 rds) | Very High (5 rounds) |

### 2.2 Why Not `FedProx_CB_R5_mu0.001`?
While `FedProx_CB_R5_mu0.001` achieved the highest single-seed attack recall on Seed 2024 (93.95%), the audit revealed a critical flaw: **it produces out-of-distribution False Positive Rate violations on the Zero-Overlap Novel Feature Test (7.13% on Seed 2024 and 5.59% on Seed 100)**. In vehicular safety-critical CAN networks, an operational alarm threshold that breaches the 5% false alarm limit under novel payloads undermines driver trust and vehicle availability. `CB_FedAvg_R10` maintains strict FPR constraint compliance on every single seed across both test sets.

### 2.3 Why $R=10$ Rather Than $R=5$ or $R=20$?
- **Against $R=5$:** $R=10$ delivers a **+11.67% absolute gain** in Seed 2024 novel test recall (55.43% vs 43.76%) and cuts false alarm rates on the chronological stream nearly in half (0.74% vs 1.30%), providing substantial protection against distribution shift.
- **Against $R=20$:** $R=20$ exhibits diminishing returns (Chrono recall 95.43% vs 95.55%, Novel recall 75.82% vs 76.46%) while doubling communication bandwidth and energy overhead. $R=10$ represents the optimal knee of the convergence curve.

---

## 3. Full Per-Seed and Aggregate Performance Metrics (`CB_FedAvg_R10`)

### 3.1 Chronological Stream Test ($N = 122,542$)
- **Validation-Selected Thresholds:** Seed 42 = 0.2600, Seed 100 = 0.8100, Seed 2024 = 0.3800 (Mean = 0.483 ± 0.289).
- **Seed 42:** Recall = **98.56%**, Precision = 97.72%, F1 = 98.14%, FPR = 0.40%, ROC-AUC = 99.98%
- **Seed 100:** Recall = **96.52%**, Precision = 97.56%, F1 = 97.04%, FPR = 0.42%, ROC-AUC = 99.53%
- **Seed 2024:** Recall = **91.57%**, Precision = 92.09%, F1 = 91.83%, FPR = 1.38%, ROC-AUC = 98.28%
- **Aggregate:** Recall = **95.55 ± 3.59%**, Precision = **95.79 ± 3.20%**, F1 = **95.67 ± 3.37%**, FPR = **0.74 ± 0.56%**, ROC-AUC = **99.26 ± 0.85%**

### 3.2 Zero-Overlap Novel Feature Test ($N = 23,298$)
- **Seed 42:** Recall = **92.38%**, Precision = 88.66%, F1 = 90.48%, FPR = 2.06%, ROC-AUC = 99.88%
- **Seed 100:** Recall = **81.58%**, Precision = 86.87%, F1 = 84.14%, FPR = 2.15%, ROC-AUC = 97.69%
- **Seed 2024:** Recall = **55.43%**, Precision = 68.17%, F1 = 61.14%, FPR = 4.52%, ROC-AUC = 91.59%
- **Aggregate:** Recall = **76.46 ± 19.00%**, Precision = **81.23 ± 11.36%**, F1 = **78.59 ± 15.44%**, FPR = **2.91 ± 1.40%**, ROC-AUC = **96.39 ± 4.34%**

---

## 4. Alternative Secondary Candidate for Resource-Constrained IoV: `CB_FedAvg_R5`

For vehicular networks with stringent cellular V2X data budgets (e.g. edge micro-brokers or low-bandwidth DSRC links):
- Total upload per client: **56.3 KB** (5 rounds $\times$ 11.27 KB)
- Chronological Stream Recall: **94.56 ± 4.62%** (Seed 2024: **89.37%**)
- Chronological Stream FPR: **1.30 ± 1.09%**
- Zero Test FPR Violations: All seeds remain strictly $< 5\%$ FPR on both test sets.

---

## 5. Architectural & Deployment Summary

| Property | Value | Notes |
| :--- | :--- | :--- |
| **Framework** | PyTorch 2.11 CPU | Deterministic seed initialization |
| **Model Footprint** | 2,817 parameters (11.27 KB FP32) | Extremely lightweight, fits in MCU SRAM |
| **Serialized PyTorch Archive** | 14,039 bytes | Transport-layer payload size |
| **Desktop CPU Inference** | 104.85 µs median model-only, 284.05 µs total | Measured single-frame ($B=1$) latency |
| **ECU Feasibility** | Requires compiled C fixed-point firmware | Microsecond inline CAN bus execution |
| **Integrity Assurance** | SHA-256 local tamper-evident registry | Cryptographic provenance tracking |

