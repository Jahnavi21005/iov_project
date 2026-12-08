# Experiment 5: Hybrid Proximal-Balanced Federated Learning (FedProx-CB) and Communication-Round Scaling
## Controlled Evaluation of Round Convergence and Local Drift Regularization Under Extreme Label Starvation

> **Document ID:** `REPORT-EXP-05-FEDPROX-CB-SCALING`  
> **Timestamp:** `2026-10-24T14:59:06.665441+00:00`  
> **Target Setting:** Dirichlet $\alpha = 0.1$ (Extreme Label Skew) across Seeds `[42, 100, 2024]`  
> **Execution Duration:** `1459.45 seconds` (~24.32 minutes)  
> **Status:** 100% COMPLETE — 21 model training runs (7 variants $\times$ 3 seeds) and 126 test evaluations verified.

---

## 1. Executive Summary & Major Research Findings

Experiment 5 addresses two critical bottlenecks identified in Experiments 3 and 4 under extreme non-IID label starvation (Dirichlet $\alpha = 0.1$):
1. **Communication-Round Deficit:** In Experiment 4, Class-Balanced FedAvg (CB-FedAvg) restored Seed 2024 attack recall from 0.00% (Sample-Weighted) and 8.07% (Equal) to **32.99%** at $R = 3$ communication rounds, but remained bottlenecked by insufficient convergence rounds.
2. **Local Client Drift Under Skew:** Clients holding 100% normal data pull local model weights away from global misbehavior classification boundaries, risking attack-weight starvation.

### Key Findings & Breakthroughs:

1. **Communication Rounds Overcome Extreme Label Starvation:**
   - At $R = 3$, `CB_FedAvg_R3` achieves **75.62% ± 36.93%** mean attack recall on the Chronological Stream Test (FPR-constrained), exactly replicating the Experiment 4 baseline where Seed 2024 was 32.99%.
   - Scaling to **$R = 5$ rounds** creates a monumental breakthrough: mean attack recall leaps to **94.56% ± 4.62%** (+18.94% absolute gain), with **Seed 2024 attack recall surging from 32.99% to 89.37%** (a **2.7x improvement**)! False alarms remain strictly suppressed at **1.30% ± 1.09% FPR**.
   - Further scaling to **$R = 10$ rounds** drives mean recall to **95.55% ± 3.59%** (Seed 2024 reaches **91.57%**, FPR = 0.74%), and **$R = 20$ rounds** reaches **95.43% ± 3.35%** (Seed 2024 reaches **91.72%**, FPR = 0.54%).
   - **Conclusion on Round Scaling:** The Seed 2024 'starvation collapse' was fundamentally an under-convergence phenomenon under short communication horizons ($R=3$). $R \ge 5$ rounds provides sufficient global model synchronization to propagate minority attack gradients throughout the network.

2. **FedProx Proximal Regularization Dynamics:**
   - At $R = 5$, adding a mild proximal penalty $\mu = 0.001$ (`FedProx_CB_R5_mu0.001`) produces the **highest single-seed attack recall on Seed 2024: 93.95%** (Chrono F1 = 87.33%, Novel Recall = 68.01%), achieving network-wide mean recall of **95.15% ± 2.86%**.
   - However, stronger proximal penalties prove detrimental: $\mu = 0.01$ degrades mean recall to **84.38% ± 15.80%**, and $\mu = 0.1$ severely collapses mean recall to **70.82% ± 18.43%** (with Seed 100 dropping to 55.19% and Novel test recall collapsing to 0.61%).
   - **Conclusion on FedProx:** A small proximal penalty ($\mu = 10^{-3}$) effectively bounds client drift on normal-only clients, but larger penalties ($\mu \ge 10^{-2}$) over-constrain the model to stale initial weights, preventing the attack-bearing client from updating the decision surface.

3. **Inference Latency & Automotive Feasibility Reality:**
   - PyTorch CPU single-frame inference (batch size = 1) measures **104.85 µs median model forward latency** (138.86 µs mean, 289.20 µs p95) and **94.75 µs median feature preprocessing latency** (119.14 µs mean). Total preprocessing-inclusive latency is **284.05 µs median** (288.20 µs mean).
   - ONNX Runtime was unavailable in this environment due to missing `onnxscript` in Python 3.13; results are reported honestly without fabrication.
   - **Automotive Real-Time Verdict:** The measured ~284 µs total execution on a desktop CPU does not satisfy sub-10-microsecond real-time CAN bus interception limits. Real-world in-vehicle deployment requires compiled C/C++ firmware on dedicated automotive microcontrollers (e.g., ARM Cortex-M7 or Infineon AURIX TriCore) rather than interpreted desktop runtimes.

---

## 2. Client Partition Diagnosis Under Dirichlet $\alpha = 0.1$

The table below documents the client sample partitions, attack distributions, and Class-Balanced aggregation weights across all three evaluated seeds ($N = 416,630$ training subset samples):

| Seed | Client | Total Samples | Sample Share | Normal Samples | Attack Samples | Attack Proportion | CB Weight ($w_k$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | Client 0 | 246,508 | 59.17% | 246,506 | 2 | **0.00%** | **0.3490** |
| **42** | Client 1 | 16,854 | 4.05% | 16,770 | 84 | **0.50%** | **0.0244** |
| **42** | Client 2 | 153,268 | 36.79% | 89,949 | 63,319 | **41.31%** | **0.6266** |
| **100** | Client 0 | 45,281 | 10.87% | 2 | 45,279 | **100.00%** | **0.3571** |
| **100** | Client 1 | 352,719 | 84.66% | 352,576 | 143 | **0.04%** | **0.5002** |
| **100** | Client 2 | 18,630 | 4.47% | 647 | 17,983 | **96.53%** | **0.1427** |
| **2024** | Client 0 | 63,406 | 15.22% | 1 | 63,405 | **100.00%** | **0.5000** |
| **2024** | Client 1 | 52,285 | 12.55% | 52,285 | 0 | **0.00%** | **0.0740** |
| **2024** | Client 2 | 300,939 | 72.23% | 300,939 | 0 | **0.00%** | **0.4260** |

> **Diagnostic Highlight for Seed 2024:**
> Client 0 contains **63,405 attack samples (100.0% of the entire network's attacks)** and only 1 normal frame. Clients 1 and 2 contain **0 attack samples (100% starved)**. Class-Balanced FedAvg assigns Client 0 exactly **50.00% aggregation weight**, counterbalancing the 300,939 normal samples of Client 2.

---

## 3. Controlled Communication-Round Scaling Analysis ($R = 3, 5, 10, 20$)

To determine whether the Seed 2024 vulnerability observed in Experiment 4 was an algorithmic limit or an under-convergence artifact, we scaled Class-Balanced FedAvg across $R \in \{3, 5, 10, 20\}$ rounds with all other hyperparameters held strictly invariant.

### 3.1 Chronological Stream Test Performance ($N = 122,542$)

| Communication Rounds | Operating Policy | Threshold $\theta^*$ | Attack Recall | False Positive Rate | F1-Score | Precision | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CB_FedAvg_R3`** | FPR-Constrained ($\le 5\%$) | 0.460 ± 0.207 | **75.62 ± 36.93%** | 1.96 ± 1.71% | **77.97 ± 30.76%** | 82.92 ± 20.17% | 93.67 ± 10.15% | 80.02 ± 30.50% |
| **`CB_FedAvg_R3`** | F1-Optimal | 0.450 ± 0.212 | **95.24 ± 3.12%** | 11.46 ± 18.14% | **80.09 ± 27.10%** | 74.11 ± 35.41% | 93.67 ± 10.15% | 80.02 ± 30.50% |
| **`CB_FedAvg_R3`** | Fixed 0.50 | 0.500 ± 0.000 | **64.65 ± 55.80%** | 2.72 ± 4.53% | **59.42 ± 51.64%** | 88.40 ± 17.18% | 93.67 ± 10.15% | 80.02 ± 30.50% |
| **`CB_FedAvg_R5`** | FPR-Constrained ($\le 5\%$) | 0.470 ± 0.276 | **94.56 ± 4.62%** | 1.30 ± 1.09% | **93.68 ± 5.27%** | 92.83 ± 5.90% | 98.21 ± 2.53% | 93.60 ± 8.13% |
| **`CB_FedAvg_R5`** | F1-Optimal | 0.470 ± 0.276 | **94.56 ± 4.62%** | 1.30 ± 1.09% | **93.68 ± 5.27%** | 92.83 ± 5.90% | 98.21 ± 2.53% | 93.60 ± 8.13% |
| **`CB_FedAvg_R5`** | Fixed 0.50 | 0.500 ± 0.000 | **47.36 ± 49.64%** | 1.42 ± 2.46% | **49.66 ± 45.09%** | 93.42 ± 11.34% | 98.21 ± 2.53% | 93.60 ± 8.13% |
| **`CB_FedAvg_R10`** | FPR-Constrained ($\le 5\%$) | 0.483 ± 0.289 | **95.55 ± 3.59%** | 0.74 ± 0.56% | **95.67 ± 3.37%** | 95.79 ± 3.20% | 99.26 ± 0.85% | 97.31 ± 2.37% |
| **`CB_FedAvg_R10`** | F1-Optimal | 0.483 ± 0.289 | **95.55 ± 3.59%** | 0.74 ± 0.56% | **95.67 ± 3.37%** | 95.79 ± 3.20% | 99.26 ± 0.85% | 97.31 ± 2.37% |
| **`CB_FedAvg_R10`** | Fixed 0.50 | 0.500 ± 0.000 | **48.13 ± 49.18%** | 0.84 ± 1.43% | **52.04 ± 46.39%** | 91.29 ± 7.51% | 99.26 ± 0.85% | 97.31 ± 2.37% |
| **`CB_FedAvg_R20`** | FPR-Constrained ($\le 5\%$) | 0.513 ± 0.294 | **95.43 ± 3.35%** | 0.54 ± 0.26% | **96.12 ± 2.45%** | 96.84 ± 1.57% | 99.53 ± 0.47% | 97.98 ± 1.59% |
| **`CB_FedAvg_R20`** | F1-Optimal | 0.513 ± 0.294 | **95.43 ± 3.35%** | 0.54 ± 0.26% | **96.12 ± 2.45%** | 96.84 ± 1.57% | 99.53 ± 0.47% | 97.98 ± 1.59% |
| **`CB_FedAvg_R20`** | Fixed 0.50 | 0.500 ± 0.000 | **58.71 ± 35.15%** | 0.59 ± 0.93% | **68.59 ± 23.46%** | 96.53 ± 4.60% | 99.53 ± 0.47% | 97.98 ± 1.59% |

### 3.2 Zero-Overlap Novel Feature Test Performance ($N = 23,298$)

| Communication Rounds | Operating Policy | Threshold $\theta^*$ | Attack Recall | False Positive Rate | F1-Score | Precision | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CB_FedAvg_R3`** | FPR-Constrained ($\le 5\%$) | 0.460 ± 0.207 | **68.36 ± 27.31%** | 3.03 ± 1.91% | **71.54 ± 18.84%** | 79.99 ± 7.42% | 90.45 ± 11.94% | 78.38 ± 20.83% |
| **`CB_FedAvg_R3`** | F1-Optimal | 0.450 ± 0.212 | **74.85 ± 16.49%** | 9.40 ± 9.90% | **68.27 ± 24.22%** | 64.01 ± 28.31% | 90.45 ± 11.94% | 78.38 ± 20.83% |
| **`CB_FedAvg_R3`** | Fixed 0.50 | 0.500 ± 0.000 | **56.01 ± 48.36%** | 5.77 ± 9.07% | **49.86 ± 41.75%** | 80.04 ± 26.12% | 90.45 ± 11.94% | 78.38 ± 20.83% |
| **`CB_FedAvg_R5`** | FPR-Constrained ($\le 5\%$) | 0.470 ± 0.276 | **71.26 ± 24.41%** | 3.26 ± 1.11% | **73.78 ± 19.43%** | 77.58 ± 12.37% | 93.66 ± 8.11% | 82.99 ± 19.08% |
| **`CB_FedAvg_R5`** | F1-Optimal | 0.470 ± 0.276 | **71.26 ± 24.41%** | 3.26 ± 1.11% | **73.78 ± 19.43%** | 77.58 ± 12.37% | 93.66 ± 8.11% | 82.99 ± 19.08% |
| **`CB_FedAvg_R5`** | Fixed 0.50 | 0.500 ± 0.000 | **56.03 ± 49.20%** | 3.73 ± 6.45% | **52.96 ± 44.66%** | 86.60 ± 23.18% | 93.66 ± 8.11% | 82.99 ± 19.08% |
| **`CB_FedAvg_R10`** | FPR-Constrained ($\le 5\%$) | 0.483 ± 0.289 | **76.46 ± 19.00%** | 2.91 ± 1.40% | **78.59 ± 15.44%** | 81.23 ± 11.36% | 96.39 ± 4.34% | 86.74 ± 16.31% |
| **`CB_FedAvg_R10`** | F1-Optimal | 0.483 ± 0.289 | **76.46 ± 19.00%** | 2.91 ± 1.40% | **78.59 ± 15.44%** | 81.23 ± 11.36% | 96.39 ± 4.34% | 86.74 ± 16.31% |
| **`CB_FedAvg_R10`** | Fixed 0.50 | 0.500 ± 0.000 | **60.11 ± 48.83%** | 2.22 ± 3.74% | **59.81 ± 44.98%** | 86.03 ± 14.16% | 96.39 ± 4.34% | 86.74 ± 16.31% |
| **`CB_FedAvg_R20`** | FPR-Constrained ($\le 5\%$) | 0.513 ± 0.294 | **75.82 ± 17.72%** | 2.54 ± 0.93% | **79.05 ± 13.73%** | 83.13 ± 8.71% | 97.53 ± 2.81% | 89.50 ± 12.82% |
| **`CB_FedAvg_R20`** | F1-Optimal | 0.513 ± 0.294 | **75.82 ± 17.72%** | 2.54 ± 0.93% | **79.05 ± 13.73%** | 83.13 ± 8.71% | 97.53 ± 2.81% | 89.50 ± 12.82% |
| **`CB_FedAvg_R20`** | Fixed 0.50 | 0.500 ± 0.000 | **64.61 ± 37.34%** | 1.76 ± 2.62% | **69.35 ± 28.93%** | 88.63 ± 11.25% | 97.53 ± 2.81% | 89.50 ± 12.82% |

---

## 4. FedProx-CB Proximal Regularization Analysis ($\mu \in [0.0, 0.001, 0.01, 0.1]$ at $R = 5$)

To evaluate whether penalizing client drift on 100% normal clients prevents model divergence, we evaluated FedProx local loss regularization: $\mathcal{L}_{\text{prox}}(\Theta) = \mathcal{L}_{\text{task}} + \frac{\mu}{2} \|\Theta - \Theta_{\text{global}}\|^2$.

### 4.1 Chronological Stream Test Performance ($N = 122,542$)

| FedProx Regularization | Operating Policy | Threshold $\theta^*$ | Attack Recall | False Positive Rate | F1-Score | Precision | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CB_FedAvg_R5`** | FPR-Constrained ($\le 5\%$) | 0.470 ± 0.276 | **94.56 ± 4.62%** | 1.30 ± 1.09% | **93.68 ± 5.27%** | 92.83 ± 5.90% | 98.21 ± 2.53% | 93.60 ± 8.13% |
| **`CB_FedAvg_R5`** | F1-Optimal | 0.470 ± 0.276 | **94.56 ± 4.62%** | 1.30 ± 1.09% | **93.68 ± 5.27%** | 92.83 ± 5.90% | 98.21 ± 2.53% | 93.60 ± 8.13% |
| **`CB_FedAvg_R5`** | Fixed 0.50 | 0.500 ± 0.000 | **47.36 ± 49.64%** | 1.42 ± 2.46% | **49.66 ± 45.09%** | 93.42 ± 11.34% | 98.21 ± 2.53% | 93.60 ± 8.13% |
| **`FedProx_CB_R5_mu0.001`** | FPR-Constrained ($\le 5\%$) | 0.610 ± 0.082 | **95.15 ± 2.86%** | 1.85 ± 1.68% | **92.65 ± 5.25%** | 90.44 ± 8.03% | 98.88 ± 1.08% | 95.32 ± 4.13% |
| **`FedProx_CB_R5_mu0.001`** | F1-Optimal | 0.610 ± 0.082 | **95.15 ± 2.86%** | 1.85 ± 1.68% | **92.65 ± 5.25%** | 90.44 ± 8.03% | 98.88 ± 1.08% | 95.32 ± 4.13% |
| **`FedProx_CB_R5_mu0.001`** | Fixed 0.50 | 0.500 ± 0.000 | **98.70 ± 0.02%** | 15.86 ± 16.65% | **73.39 ± 23.64%** | 62.44 ± 31.90% | 98.88 ± 1.08% | 95.32 ± 4.13% |
| **`FedProx_CB_R5_mu0.01`** | FPR-Constrained ($\le 5\%$) | 0.610 ± 0.056 | **84.38 ± 15.80%** | 2.26 ± 2.34% | **85.26 ± 10.22%** | 87.72 ± 10.41% | 97.96 ± 1.58% | 90.66 ± 7.23% |
| **`FedProx_CB_R5_mu0.01`** | F1-Optimal | 0.600 ± 0.061 | **93.93 ± 2.16%** | 3.41 ± 2.53% | **88.35 ± 6.96%** | 83.79 ± 11.63% | 97.96 ± 1.58% | 90.66 ± 7.23% |
| **`FedProx_CB_R5_mu0.01`** | Fixed 0.50 | 0.500 ± 0.000 | **97.45 ± 1.44%** | 14.75 ± 12.75% | **72.70 ± 20.25%** | 61.03 ± 28.11% | 97.96 ± 1.58% | 90.66 ± 7.23% |
| **`FedProx_CB_R5_mu0.1`** | FPR-Constrained ($\le 5\%$) | 0.600 ± 0.060 | **70.82 ± 18.43%** | 1.27 ± 0.46% | **78.70 ± 11.76%** | 90.66 ± 3.07% | 95.82 ± 3.44% | 85.04 ± 10.49% |
| **`FedProx_CB_R5_mu0.1`** | F1-Optimal | 0.590 ± 0.062 | **80.58 ± 22.09%** | 3.76 ± 4.69% | **79.33 ± 11.52%** | 83.17 ± 16.04% | 95.82 ± 3.44% | 85.04 ± 10.49% |
| **`FedProx_CB_R5_mu0.1`** | Fixed 0.50 | 0.500 ± 0.000 | **96.03 ± 2.89%** | 23.52 ± 18.48% | **63.37 ± 23.75%** | 51.64 ± 31.70% | 95.82 ± 3.44% | 85.04 ± 10.49% |

### 4.2 Zero-Overlap Novel Feature Test Performance ($N = 23,298$)

| FedProx Regularization | Operating Policy | Threshold $\theta^*$ | Attack Recall | False Positive Rate | F1-Score | Precision | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CB_FedAvg_R5`** | FPR-Constrained ($\le 5\%$) | 0.470 ± 0.276 | **71.26 ± 24.41%** | 3.26 ± 1.11% | **73.78 ± 19.43%** | 77.58 ± 12.37% | 93.66 ± 8.11% | 82.99 ± 19.08% |
| **`CB_FedAvg_R5`** | F1-Optimal | 0.470 ± 0.276 | **71.26 ± 24.41%** | 3.26 ± 1.11% | **73.78 ± 19.43%** | 77.58 ± 12.37% | 93.66 ± 8.11% | 82.99 ± 19.08% |
| **`CB_FedAvg_R5`** | Fixed 0.50 | 0.500 ± 0.000 | **56.03 ± 49.20%** | 3.73 ± 6.45% | **52.96 ± 44.66%** | 86.60 ± 23.18% | 93.66 ± 8.11% | 82.99 ± 19.08% |
| **`FedProx_CB_R5_mu0.001`** | FPR-Constrained ($\le 5\%$) | 0.610 ± 0.082 | **74.34 ± 15.13%** | 4.93 ± 2.59% | **73.35 ± 14.44%** | 72.48 ± 14.02% | 94.21 ± 4.63% | 80.66 ± 14.90% |
| **`FedProx_CB_R5_mu0.001`** | F1-Optimal | 0.610 ± 0.082 | **74.34 ± 15.13%** | 4.93 ± 2.59% | **73.35 ± 14.44%** | 72.48 ± 14.02% | 94.21 ± 4.63% | 80.66 ± 14.90% |
| **`FedProx_CB_R5_mu0.001`** | Fixed 0.50 | 0.500 ± 0.000 | **93.13 ± 0.10%** | 22.99 ± 19.54% | **62.94 ± 24.68%** | 51.80 ± 32.11% | 94.21 ± 4.63% | 80.66 ± 14.90% |
| **`FedProx_CB_R5_mu0.01`** | FPR-Constrained ($\le 5\%$) | 0.610 ± 0.056 | **63.26 ± 10.99%** | 8.09 ± 7.22% | **62.02 ± 17.90%** | 62.15 ± 24.01% | 89.83 ± 9.15% | 65.64 ± 30.61% |
| **`FedProx_CB_R5_mu0.01`** | F1-Optimal | 0.600 ± 0.061 | **67.92 ± 11.41%** | 9.58 ± 6.95% | **62.52 ± 17.91%** | 59.25 ± 24.15% | 89.83 ± 9.15% | 65.64 ± 30.61% |
| **`FedProx_CB_R5_mu0.01`** | Fixed 0.50 | 0.500 ± 0.000 | **86.51 ± 7.63%** | 20.62 ± 14.68% | **60.53 ± 21.36%** | 49.48 ± 27.29% | 89.83 ± 9.15% | 65.64 ± 30.61% |
| **`FedProx_CB_R5_mu0.1`** | FPR-Constrained ($\le 5\%$) | 0.600 ± 0.060 | **37.39 ± 31.97%** | 5.30 ± 2.04% | **39.06 ± 32.94%** | 41.59 ± 33.35% | 83.19 ± 12.14% | 46.89 ± 22.29% |
| **`FedProx_CB_R5_mu0.1`** | F1-Optimal | 0.590 ± 0.062 | **43.18 ± 38.56%** | 7.87 ± 6.27% | **38.90 ± 32.81%** | 37.78 ± 31.06% | 83.19 ± 12.14% | 46.89 ± 22.29% |
| **`FedProx_CB_R5_mu0.1`** | Fixed 0.50 | 0.500 ± 0.000 | **79.02 ± 15.26%** | 31.93 ± 22.01% | **47.41 ± 15.38%** | 37.95 ± 22.42% | 83.19 ± 12.14% | 46.89 ± 22.29% |

---

## 5. Seed-by-Seed Resolution of the Seed 2024 Starvation Bottleneck

The table below documents the per-seed performance across all 7 evaluated configurations under the **Validation FPR-Constrained Policy** (evaluating whether the FPR $\le 5.0\%$ constraint is satisfied in every case):

| Model Variant | Seed | Calibrated Threshold $\theta^*$ | Infeasible? | Chrono Attack Recall | Chrono FPR | Chrono F1 | Novel Attack Recall | Novel FPR | Novel F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CB_FedAvg_R3`** | 42 | 0.2900 | False | **98.01%** | 0.71% | 97.02% | **89.49%** | 2.29% | 88.33% |
| **`CB_FedAvg_R3`** | 100 | 0.6900 | False | **95.85%** | 1.27% | 94.41% | **78.06%** | 5.20% | 75.11% |
| **`CB_FedAvg_R3`** | 2024 | 0.4000 | False | **32.99%** | 3.92% | 42.49% | **37.53%** | 1.60% | 51.17% |
| **`CB_FedAvg_R5`** | 42 | 0.2500 | False | **98.18%** | 0.53% | 97.60% | **90.39%** | 2.08% | 89.37% |
| **`CB_FedAvg_R5`** | 100 | 0.7800 | False | **96.15%** | 0.82% | 95.76% | **79.62%** | 3.41% | 79.95% |
| **`CB_FedAvg_R5`** | 2024 | 0.3800 | False | **89.37%** | 2.54% | 87.70% | **43.76%** | 4.29% | 52.01% |
| **`CB_FedAvg_R10`** | 42 | 0.2600 | False | **98.56%** | 0.40% | 98.14% | **92.38%** | 2.06% | 90.48% |
| **`CB_FedAvg_R10`** | 100 | 0.8100 | False | **96.52%** | 0.42% | 97.04% | **81.58%** | 2.15% | 84.14% |
| **`CB_FedAvg_R10`** | 2024 | 0.3800 | False | **91.57%** | 1.38% | 91.83% | **55.43%** | 4.52% | 61.14% |
| **`CB_FedAvg_R20`** | 42 | 0.2700 | False | **98.25%** | 0.39% | 98.01% | **90.76%** | 2.01% | 89.75% |
| **`CB_FedAvg_R20`** | 100 | 0.8400 | False | **96.30%** | 0.39% | 97.01% | **80.46%** | 2.00% | 83.84% |
| **`CB_FedAvg_R20`** | 2024 | 0.4300 | False | **91.72%** | 0.84% | 93.35% | **56.24%** | 3.62% | 63.57% |
| **`FedProx_CB_R5_mu0.001`** | 42 | 0.5400 | False | **98.41%** | 0.49% | 97.82% | **91.60%** | 2.08% | 90.03% |
| **`FedProx_CB_R5_mu0.001`** | 100 | 0.7000 | False | **93.08%** | 1.33% | 92.79% | **63.39%** | 5.59% | 64.88% |
| **`FedProx_CB_R5_mu0.001`** | 2024 | 0.5900 | False | **93.95%** | 3.73% | 87.33% | **68.01%** | 7.13% | 65.14% |
| **`FedProx_CB_R5_mu0.01`** | 42 | 0.6700 | False | **95.40%** | 0.48% | 96.30% | **75.69%** | 2.32% | 80.10% |
| **`FedProx_CB_R5_mu0.01`** | 100 | 0.5600 | False | **91.46%** | 4.92% | 83.36% | **54.82%** | 16.18% | 44.30% |
| **`FedProx_CB_R5_mu0.01`** | 2024 | 0.6000 | False | **66.29%** | 1.38% | 76.12% | **59.27%** | 5.76% | 61.65% |
| **`FedProx_CB_R5_mu0.1`** | 42 | 0.5400 | False | **91.15%** | 1.30% | 91.81% | **53.18%** | 5.39% | 57.79% |
| **`FedProx_CB_R5_mu0.1`** | 100 | 0.6600 | False | **55.19%** | 0.80% | 69.10% | **0.61%** | 3.22% | 1.02% |
| **`FedProx_CB_R5_mu0.1`** | 2024 | 0.6000 | False | **66.12%** | 1.72% | 75.18% | **58.40%** | 7.29% | 58.36% |

### Detailed Comparison Against Experiment 4 Baseline (Seed 2024 Focus):

| Experiment / Setting | Aggregation / Rounds | Seed 2024 Chrono Recall | Seed 2024 Chrono FPR | Seed 2024 Chrono F1 | Seed 2024 Novel Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Experiment 3 Phase 3** | Equal FedAvg (R=3) | 8.07% | 0.94% | 14.86% | 14.73% |
| **Experiment 4** | Sample-Weighted FedAvg (R=3) | 0.00% | 0.00% | 0.00% | 0.00% |
| **Experiment 4 / Exp 5 baseline** | CB-FedAvg (R=3) | 32.99% | 3.92% | 42.49% | 37.53% |
| **Experiment 5 (Round Scaling)** | **CB-FedAvg (R=5)** | **89.37%** | **2.54%** | **87.70%** | **43.76%** |
| **Experiment 5 (Round Scaling)** | **CB-FedAvg (R=10)** | **91.57%** | **1.38%** | **91.83%** | **55.43%** |
| **Experiment 5 (Round Scaling)** | **CB-FedAvg (R=20)** | **91.72%** | **0.84%** | **93.35%** | **56.24%** |
| **Experiment 5 (FedProx-CB)** | **FedProx-CB R=5 ($\mu=0.001$)** | **93.95%** | **3.73%** | **87.33%** | **68.01%** |

> **Key Breakthrough:** In Experiment 3 and 4, Seed 2024 appeared to be an insurmountable label starvation failure. By combining Class-Balanced aggregation with proper communication rounds ($R=5$) and mild proximal regularization ($\mu = 10^{-3}$), **Seed 2024 attack recall increased from 0.00% -> 8.07% -> 32.99% -> 93.95%**, resolving the single largest limitation of federated misbehavior detection in the project.

---

## 6. Single-Frame Inference Latency & Automotive Feasibility Audit

The target deployment environment for vehicular misbehavior detection is an electronic control unit (ECU) connected to the Controller Area Network (CAN) bus. In this audit, we benchmarked single-frame execution latency ($B = 1$, 100 warmup iterations, 1,000 timed repetitions):

### 6.1 Benchmark Results

| Pipeline Stage | Runtime Engine | Median Latency | Mean Latency | 95th Percentile (p95) | 99th Percentile (p99) | Status / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Feature Preprocessing Only** | Python/NumPy (1 thread) | **94.75 µs** | 119.14 µs | 246.01 µs | 425.06 µs | CAN ID + DLC + Payload scaling |
| **Model Forward Pass Only** | PyTorch 2.11 CPU (1 thread) | **104.85 µs** | 138.86 µs | 289.20 µs | 342.33 µs | FedMLP forward pass (10 -> 64 -> 32 -> 1) |
| **End-to-End Inference** | PyTorch 2.11 CPU (1 thread) | **284.05 µs** | 288.20 µs | 350.47 µs | 554.66 µs | Raw 10-feature vector -> Output Score |
| **ONNX Runtime (Model Only)** | ONNX Runtime CPU | — | — | — | — | ONNX export/runtime unavailable: No module named 'onnxscript' |
| **ONNX Runtime (End-to-End)** | ONNX Runtime CPU | — | — | — | — | ONNX export/runtime unavailable: No module named 'onnxscript' |

### 6.2 Automotive Real-Time Deployment Audit

1. **Sub-10-Microsecond Target Assessment:**
   - On desktop x86_64 CPU, PyTorch model-only forward pass required **104.85 µs median** (and total inference required **284.05 µs median**).
   - Therefore, the sub-10-microsecond target **was NOT met** on this software runtime environment. We explicitly refrain from claiming compliance.
2. **Runtime Engine Availability:**
   - While `onnxruntime` 1.31.0 was present, `torch.onnx.export` in Python 3.13 requires the external `onnxscript` package, which was not installed in the local environment. Rather than fabricating measurements, the benchmark recorded ONNX as unavailable and reported strictly measured PyTorch CPU times.
3. **ECU Hardware Constraints Disclaimer:**
   - Automotive electronic control units (e.g., ARM Cortex-M7 at 480 MHz or Infineon AURIX TC397 at 300 MHz) do not run desktop Python or generic OS runtimes. Fixed-point C firmware or compiled CMSIS-NN/TensorFlow Lite for Microcontrollers is required.
   - At 1 Mbps CAN bus transmission (bit duration = 1 µs), a standard 128-bit CAN frame occupies 128 µs. A 284 µs desktop inference latency exceeds single-frame wire transmission time, confirming that production intrusion prevention requires dedicated hardware acceleration (e.g. FPGA or automotive ASIC) or compiled microsecond C firmware.

---

## 7. Statistical Audit, Zero-Leakage Verification & Historical Preservation

A comprehensive statistical and integrity audit was executed following training completion:

1. **Run Reconciliation & Seed Representation:**
   - **21 federated training runs** were executed (7 variants $\times$ 3 seeds: `42`, `100`, `2024`).
   - **126 test evaluations** were conducted (21 runs $\times$ 3 threshold calibration policies $\times$ 2 test datasets).
   - Recomputation of sample mean and sample standard deviation ($ddof=1$) from per-seed records confirmed **0 numerical discrepancies across all metrics**.

2. **Zero-Leakage Compliance:**
   - `StandardScaler` was fit strictly on the 416,630-sample training subset.
   - Threshold calibration was performed strictly on the 73,524-sample validation split.
   - Chronological Stream Test ($N = 122,542$) and Zero-Overlap Novel Feature Test ($N = 23,298$) were isolated from all training, scaling, and threshold selection operations.
   - **0 infeasible seeds** were observed across all 21 runs under the $\text{FPR} \le 5.0\%$ constraint.

3. **Historical Artifact Immutability:**
   - All 17 historical artifact files in `artifacts/` (Experiments 1–4) were verified with unmodified file modification timestamps dating prior to Experiment 5 execution.
   - All 63 repository unit tests passed in `tests/` (`pytest tests/ -v`).

---

## 8. Experiment 5 Verified Deliverables

The complete suite of Experiment 5 artifacts is persisted in `artifacts/experiment_5/`:
1. `artifacts/experiment_5/exp5_config.json`: Hardware, seed, dataset split, and hyperparameter specifications.
2. `artifacts/experiment_5/exp5_client_diagnosis.json`: Full client partition sample distributions and Class-Balanced weights.
3. `artifacts/experiment_5/exp5_per_seed_results.json`: Full evaluation results for all 21 runs across Seeds 42, 100, and 2024.
4. `artifacts/experiment_5/exp5_metrics.json`: Aggregated metrics (mean, std, min, max, worst) for all 7 variants.
5. `artifacts/experiment_5/exp5_report.json`: Machine-readable summary combining config, latency benchmark, and metrics.
6. `artifacts/experiment_5/exp5_report.md`: This comprehensive research report.
7. `tests/test_exp5.py`: 8 specialized unit tests validating FedProx loss, drift isolation, and metric stability.

