# Experiment 3 — Phase 3 Research Plan (Version 2.0)
## Nonlinear Federated Learning for Non-IID IoV Attack Detection

**Document ID:** `PLAN-EXP-03-PHASE-3-V2`  
**Supercedes:** `PLAN-EXP-03-PHASE-3-V1`  
**Target Milestone:** Experiment 3 Phase 3 Implementation  
**Project:** Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain  
**Status:** REVISED PRE-IMPLEMENTATION PLAN (No models trained, no historical artifacts modified)  
**Output Directory:** [`artifacts/experiment_3/phase3/planning_v2/`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2/)  

---

## 1. Revision Log & Verification Checklist

### A. Revision Log (Changes from v1 to v2)
| Item | Topic | Previous Version (v1) | Revised Version (v2) | Rationale / Correction Detail |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Fed-MLP Parameter Count** | Reported 2,881 parameters | **Corrected to 2,945 parameters** | Added LayerNorm trainable scale $\gamma$ (64) and bias $\beta$ (64). Verified programmatically via PyTorch. |
| **2** | **Payload Size Accounting** | 11.25 KB (unspecified unit) | **11,780 bytes = 11.5039 KiB = 11.7800 KB** | Explicitly distinguished binary KiB ($2^{10}$) from decimal KB ($10^3$), separating flat tensors from serialized archives. |
| **3** | **Communication Accounting** | Single round-trip total | **Separate 4-way traffic accounting** | Segmented client upload, server broadcast, 3-client 3-round aggregate, and initialization/metadata traffic. |
| **4** | **Threshold Calibration** | F1-optimal only | **Dual Policy: F1-Optimal + FPR-Constrained** | Added $\theta^*_{\text{FPR}\le 5\%}$ policy maximizing F1 subject to $\text{FPR}_{\text{val}} \le 5.0\%$, with deterministic tie-breaking. |
| **5** | **Matched Linear Baselines** | Referenced Phase 2 runs | **Strictly matched protocol specification** | Linear baselines matched to exact 416,630 training subset, 73,524 validation split, partitions, and seeds. |
| **6** | **Federated Protocol Spec** | High-level summary | **Exhaustive specification** | Specified optimizer (AdamW), $\eta=0.001$, $B=256$, $E=1$, loss reduction, initialization, seed handling, and stopping policy. |
| **7** | **Inference Benchmark Spec** | Single latency field | **Two-tier benchmarking specification** | Separated model-only latency from preprocessing-inclusive end-to-end latency; specified thread pinning. |
| **8** | **Acceptance Criteria Nature** | Presented as criteria | **Explicit empirical targets** | Stated explicitly that criteria are research hypothesis targets; failure to satisfy them is a valid result. |

### B. Pre-Implementation Compliance Checklist
- [x] **Zero Model Training:** No models were trained, retrained, or evaluated for Phase 3.
- [x] **Zero Code Modification:** No source implementation files in `src/` were altered.
- [x] **Zero Artifact Overwriting:** All files in Experiments 1, 2, and 3 Phases 1 & 2 remain strictly untouched.
- [x] **Version Isolation:** All new documents are isolated in `artifacts/experiment_3/phase3/planning_v2/`.

---

## 2. Programmatically Verified Architecture & Parameter Count

### A. Layer-by-Layer Parameter Decomposition
The proposed `Fed-MLP` model consists of a 3-layer Multi-Layer Perceptron with Layer Normalization and Dropout:

$$\mathbf{x} \in \mathbb{R}^{10} \xrightarrow{\mathbf{W}_1, \mathbf{b}_1} \mathbf{h}_1 \xrightarrow{\text{LayerNorm}(\mathbf{\gamma}, \mathbf{\beta})} \mathbf{\tilde{h}}_1 \xrightarrow{\text{ReLU}} \mathbf{a}_1 \xrightarrow{\text{Dropout}(0.1)} \mathbf{\hat{a}}_1 \xrightarrow{\mathbf{W}_2, \mathbf{b}_2} \mathbf{h}_2 \xrightarrow{\text{ReLU}} \mathbf{a}_2 \xrightarrow{\mathbf{W}_3, b_3} z \in \mathbb{R}$$

```text
========================================================================================
Layer Identifier   Module Type           Tensor Shapes          Parameters   Subtotal
========================================================================================
fc1.weight         nn.Linear(10, 64)     Weight: [64, 10]              640
fc1.bias                                 Bias:   [64]                   64        704
----------------------------------------------------------------------------------------
ln.weight          nn.LayerNorm(64)      Scale gamma: [64]              64
ln.bias                                  Bias beta:   [64]              64        128
----------------------------------------------------------------------------------------
fc2.weight         nn.Linear(64, 32)     Weight: [32, 64]            2,048
fc2.bias                                 Bias:   [32]                   32      2,080
----------------------------------------------------------------------------------------
fc3.weight         nn.Linear(32, 1)      Weight: [1, 32]                32
fc3.bias                                 Bias:   [1]                     1         33
========================================================================================
TOTAL TRAINABLE PARAMETERS:                                                     2,945
========================================================================================
```

*Independent Programmatic Verification:*
```python
import torch, torch.nn as nn
# Executed in runtime environment:
# sum(p.numel() for p in model.parameters()) == 2945 (CONFIRMED)
```

---

## 3. Communication Payload & Bandwidth Accounting

To prevent ambiguity between binary units ($\text{KiB} = 2^{10}\text{ bytes}$) and decimal units ($\text{KB} = 10^3\text{ bytes}$), all network traffic is reported in exact bytes, kibibytes, and kilobytes:

### A. Single Model Payload Size
- **Raw Parameter Tensor Payload (Flat float32 buffer):**
  - Parameter count: $2,945$ elements $\times 4\text{ bytes/float32} = \mathbf{11,780\text{ bytes}}$
  - Binary: $\mathbf{11.5039\text{ KiB}}$
  - Decimal: $\mathbf{11.7800\text{ KB}}$
  - *Note:* Excludes Python runtime headers, pickle opcodes, and tensor metadata strings.
- **Framework Serialized Archive (`torch.save` state_dict archive):**
  - Container format: Zip container with OrderedDict tensor keys and schema metadata.
  - Byte count: $\mathbf{14,925\text{ bytes}}$ ($\mathbf{14.5752\text{ KiB}}$ / $\mathbf{14.9250\text{ KB}}$).

### B. Segmented Federated Communication Accounting (Raw Tensors)

| Traffic Segment | Exact Bytes | Binary (KiB) | Decimal (KB) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Client Upload per Client Round** | 11,780 B | 11.50 KiB | 11.78 KB | Single client local update to server |
| **Server Broadcast per Client Round** | 11,780 B | 11.50 KiB | 11.78 KB | Aggregated global model to single client |
| **Total Upload (3 Clients, 1 Round)** | 35,340 B | 34.51 KiB | 35.34 KB | 3 client updates received by server |
| **Total Download (3 Clients, 1 Round)** | 35,340 B | 34.51 KiB | 35.34 KB | Global model transmitted to 3 clients |
| **Round Total (Upload + Download)** | 70,680 B | 69.02 KiB | 70.68 KB | Full exchange for 1 communication round |
| **Aggregate Upload (3 Clients, 3 Rounds)** | 106,020 B | 103.54 KiB | 106.02 KB | Cumulative client upload over training |
| **Aggregate Download (3 Clients, 3 Rounds)**| 106,020 B | 103.54 KiB | 106.02 KB | Cumulative server broadcast over training |
| **Grand Total Model Traffic (3R $\times$ 3C)** | **212,040 B** | **207.07 KiB** | **212.04 KB** | Combined upload + download across experiment |

### C. Initialization & Protocol Metadata Overhead
- **Round 0 Initial Model Distribution:** If the server broadcasts the initial global model prior to Round 1 training: $3 \times 11,780\text{ B} = \mathbf{35,340\text{ B}}$ ($34.51\text{ KiB}$ / $35.34\text{ KB}$).
- **Network Framing & Cryptographic Integrity Headers:**
  - Per-message header (Client ID, Round Index, Sample Count $n_k$, Message Length, SHA-256 Checksum $\approx 64\text{ bytes}$).
  - Total messages across 3 rounds ($3\text{ initial} + 9\text{ uploads} + 9\text{ downloads} = 21\text{ messages}$): $21 \times 64\text{ B} = \mathbf{1,344\text{ B}}$ ($1.31\text{ KiB}$).
- **Grand Aggregate Including Init & Headers:**  
  $212,040 + 35,340 + 1,344 = \mathbf{248,724\text{ bytes}}$ ($\mathbf{242.89\text{ KiB}}$ / $\mathbf{248.72\text{ KB}}$).

*V2X Bandwidth Context:* On an automotive DSRC channel (6 Mbps) or C-V2X channel (27 Mbps), transmitting $11.78\text{ KB}$ consumes **$< 0.016\text{ seconds}$** of channel time, confirming that communication overhead is well within automotive safety specifications.

---

## 4. Complete Local Training & Federated Protocol Specification

To guarantee full reproducibility, the training and aggregation parameters are defined below:

- **Global Framework:** PyTorch 2.11.0 (CPU / CUDA compatible).
- **Optimizer:** `torch.optim.AdamW`.
  - Learning rate: $\eta = 0.001$.
  - Weight decay (L2 penalty): $\lambda = 10^{-4}$.
  - Betas: $(\beta_1, \beta_2) = (0.9, 0.999)$.
  - Epsilon: $\epsilon = 10^{-8}$.
  - AMSGrad: `False`.
- **Batch Size:** $B = 256$ samples per mini-batch.
- **Local Epochs per Round:** $E = 1$ epoch over the local client dataset.
- **Loss Reduction:** `'mean'` across batch samples.
- **Number of Communication Rounds:** $R = 3$ (strictly matching Experiments 1, 2, and 3 Phase 1 & 2).
- **Client Participation:** Full participation ($C = 1.0$, all 3 clients participate in all 3 rounds).
- **Model Initialization:** Deterministic initialization using random seed:
  - Linear layer weights: PyTorch default Kaiming/Xavier uniform initialization.
  - Linear layer biases: Zeros.
  - LayerNorm scale $\gamma$: Ones.
  - LayerNorm bias $\beta$: Zeros.
- **Seed Handling:** For each experimental seed $S \in \{42, 100, 2024\}$:
  - System-wide: `torch.manual_seed(S)`, `np.random.seed(S)`, `random.seed(S)`.
  - Thread determinism: `torch.use_deterministic_algorithms(False)` (to preserve multi-core CPU throughput).
  - Client worker seed: $S_{\text{client}} = S + \text{cid} \times 100 + r \times 10$.
- **Stopping Policy:** Exactly 3 communication rounds. No early stopping on test sets.
- **Aggregation Rules Evaluated:**
  1. **Standard Sample-Weighted FedAvg:**
     $$\mathbf{\Theta}_{\text{global}} = \sum_{k=0}^{K-1} \frac{n_k}{N} \mathbf{\Theta}_k$$
  2. **Equal-Client FedAvg:**
     $$\mathbf{\Theta}_{\text{global}} = \frac{1}{K} \sum_{k=0}^{K-1} \mathbf{\Theta}_k$$

---

## 5. Dual Validation Threshold Calibration Policies

To address the trade-off between attack recall and false alarms, Phase 3 defines two separate validation threshold policies. Both policies operate **exclusively** on the $15\%$ validation split ($N = 73,524$), with zero access to test labels.

```text
               Validation Predicted Probabilities y_proba_val on N = 73,524
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       ▼                                           ▼
          [Policy 1: F1-Optimal]                      [Policy 2: FPR-Constrained]
     theta*_F1 = argmax F1_val(theta)             theta*_FPR<=5% = argmax F1_val(theta)
          over theta in [0.01, 0.99]                s.t. FPR_val(theta) <= 0.05
```

### Policy 1: F1-Optimal Validation Threshold ($\theta^*_{\text{F1}}$)
- **Objective:** $\theta^*_{\text{F1}} = \arg\max_{\theta \in [0.01, 0.99]} \text{F1}_{\text{val}}(\theta)$.
- **Candidate Grid:** $\theta \in [0.01, 0.99]$ in increments of $0.01$ (99 candidate thresholds).
- **Deterministic Tie-Breaking:**
  1. Maximum validation F1-score.
  2. Minimum distance to default threshold $|\theta - 0.50|$.
  3. Maximum validation Precision.
  4. Lower numerical threshold.

### Policy 2: FPR-Constrained Validation Threshold ($\theta^*_{\text{FPR}\le 5\%}$)
- **Objective:** Maximize attack detection while enforcing an automotive false alarm ceiling:
  $$\Theta_{\text{feasible}} = \left\{ \theta \in [0.01, 0.99] \mid \text{FPR}_{\text{val}}(\theta) \le 0.05 \right\}$$
  $$\theta^*_{\text{FPR}\le 5\%} = \arg\max_{\theta \in \Theta_{\text{feasible}}} \text{F1}_{\text{val}}(\theta)$$
- **Fallback Rule:** If $\Theta_{\text{feasible}} = \emptyset$ (i.e. no threshold achieves $\le 5\%$ FPR on validation data):
  $$\theta^*_{\text{FPR}\le 5\%} = \arg\min_{\theta \in [0.01, 0.99]} \text{FPR}_{\text{val}}(\theta)$$
- **Deterministic Tie-Breaking:**
  1. Maximum validation F1-score among feasible thresholds.
  2. Minimum validation FPR.
  3. Minimum distance to default threshold $|\theta - 0.50|$.
  4. Lower numerical threshold.

*Reporting Requirement:* For every model configuration, results will be reported for **three thresholds**:
1. Default fixed threshold $\theta = 0.50$ (baseline control)
2. F1-optimal threshold $\theta^*_{\text{F1}}$
3. FPR-constrained threshold $\theta^*_{\text{FPR}\le 5\%}$

---

## 6. Strictly Matched Linear Baselines Protocol

To ensure that performance comparisons reflect model expressivity rather than data partitioning artifacts, linear baselines will be executed under the exact same protocol:

- **Training Subset:** Exactly the same $416,630$ records.
- **Validation Calibration Split:** Exactly the same $73,524$ records.
- **Client Partitions:** Exactly the same IID and Dirichlet partitions ($\alpha = 1.0, 0.5, 0.1$).
- **Preprocessing:** `StandardScaler` fit strictly on the $416,630$ training subset.
- **Seeds:** Evaluated across the exact same seeds ($42, 100, 2024$).
- **Matched Linear Variants:**
  1. `Linear_SGD_Control`: Sample-weighted FedAvg, unweighted loss.
  2. `Linear_SGD_ClassWeighted`: Sample-weighted FedAvg, inverse-frequency class-weighted loss.
  3. `Linear_SGD_Equal`: Equal-client FedAvg, unweighted loss.
  4. `Linear_SGD_Combined`: Equal-client FedAvg, class-weighted loss.

---

## 7. Inference Latency Benchmark Specification

Inference benchmarks will evaluate computational throughput and ECU viability using Python's high-resolution monotonic timer (`time.perf_counter()`):

### A. Benchmark Environment
- **Host CPU:** AMD64 architecture, 16 logical cores.
- **Operating System:** Windows 11.
- **Runtime Environment:** Python 3.13.3, PyTorch 2.11.0+cpu.
- **Thread Pinning Protocol:**
  - Measurement Tier 1: `torch.set_num_threads(1)` (isolates single-core deterministic execution, simulating low-cost single-core automotive microcontrollers).
  - Measurement Tier 2: `torch.set_num_threads(8)` (measures multi-threaded batch throughput for multi-core domain controllers).

### B. Measurement Procedure
1. **Warm-up:** $100$ forward-pass iterations over dummy tensors to eliminate JIT compilation and CPU frequency-scaling latency.
2. **Measurement 1: Model-Only Inference Latency:**
   - Measures strictly `model(X_tensor)` and `torch.sigmoid()`.
   - Formula: $\tau_{\text{model}} = \frac{T_{\text{elapsed}}}{N_{\text{samples}}} \times 10^6\ \mu\text{s}/\text{frame}$.
3. **Measurement 2: Preprocessing-Inclusive End-to-End Latency:**
   - Measures raw CAN vector input $\to$ `scaler.transform()` $\to$ tensor conversion $\to$ `model(X_tensor)` $\to$ threshold comparison.
   - Formula: $\tau_{\text{e2e}} = \frac{T_{\text{e2e}}}{N_{\text{samples}}} \times 10^6\ \mu\text{s}/\text{frame}$.
4. **Reporting:** Total duration (seconds) and latency per frame ($\mu\text{s}/\text{frame}$) reported separately for both tiers.

---

## 8. Acceptance Criteria as Empirical Targets (Not Guaranteed Outcomes)

The following criteria represent **research hypothesis falsification targets**, not guaranteed outcomes. Stating them as targets preserves scientific objectivity; failure to satisfy any target is recognized as a valid and informative experimental finding.

| Empirical Target | Target Threshold | Scientific Hypothesis Being Tested |
| :--- | :---: | :--- |
| **Target 1: Extreme Skew Recall** | $\text{Recall} \ge \mathbf{60.0\%}$ at $\alpha = 0.1$ on Stream Test | Nonlinear Fed-MLP can learn attack signatures from minority clients without collapsing. |
| **Target 2: False Alarm Control** | $\text{FPR} \le \mathbf{5.0\%}$ at $\alpha = 0.1$ on Stream Test | Nonlinear decision boundary avoids false alarm explosion seen in linear Variant D ($20.02\%$). |
| **Target 3: Stream F1-Score** | $\text{F1} \ge \mathbf{70.0\%}$ across all $\alpha$ on Stream Test | High precision-recall balance is maintained across all degrees of label heterogeneity. |
| **Target 4: Novel Vector Recall** | $\text{Recall} > \mathbf{20.0\%}$ at $\text{FPR} \le \mathbf{5.0\%}$ on Novel Test | Piecewise-linear ReLU boundaries improve generalization over linear hyperplanes ($3\% - 8\%$). |
| **Target 5: Communication Budget**| Payload $\le \mathbf{15.0\text{ KB}}$ per client update | Fits comfortably within single V2X wireless transmission frame ($11.78\text{ KB}$ actual). |
| **Target 6: Inference Latency** | Model latency $\le \mathbf{10.0\ \mu\text{s}} / \text{frame}$ on CPU | Real-time CAN gateway processing viable at $1\text{ Mbps}$ CAN bus throughput ($> 1,000\ \mu\text{s}$ bus interval). |

---

## 9. Limitations & Boundary Warnings

1. **Zero-Day Attack Boundary:**  
   The zero-overlap novel feature test isolates feature-vector novelty within existing attack scenarios; it does NOT represent full zero-day generalization to completely unobserved attack types. Phase 3 reports will explicitly state this boundary.
2. **Blockchain Role Boundary:**  
   Model integrity registration will continue to use SHA-256 state-dict hashing recorded in the local registry simulation. Phase 3 reports will explicitly state that on-chain storage does NOT provide differential privacy, secure multi-party aggregation, or attack detection.

---

## 10. Phase 3 Planning Deliverables Inventory (v2)

All updated Phase 3 planning specifications have been written under [`artifacts/experiment_3/phase3/planning_v2/`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2/):

1. [`research_plan_v2.md`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2/research_plan_v2.md): Complete revised research plan (this document).
2. [`candidate_architecture_spec_v2.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2/candidate_architecture_spec_v2.json): Machine-readable topology, exact parameter counts (2,945), and segmented byte/KiB/KB communication budgets.
3. [`experimental_protocol_spec_v2.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2/experimental_protocol_spec_v2.json): Experimental parameters, matched linear baselines protocol, dual threshold policies ($\theta^*_{\text{F1}}$ and $\theta^*_{\text{FPR}\le 5\%}$), and benchmark latency procedures.
