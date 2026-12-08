# Experiment 3 — Phase 3 Research Plan: Nonlinear Federated Learning for Non-IID IoV Attack Detection

**Document ID:** `PLAN-EXP-03-PHASE-3-V1`  
**Target Milestone:** Experiment 3 Phase 3 Implementation  
**Project:** Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain  
**Status:** PROPOSED RESEARCH PLAN (Pre-Implementation)  
**Output Directory:** [`artifacts/experiment_3/phase3/planning/`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning/)  

---

## 1. Executive Summary & Objective

In Experiments 1, 2, and 3 Phase 2, linear federated learning models (`SGDClassifier` with log-loss) were rigorously audited across chronological stream evaluation and zero-overlap novel feature evaluation. The empirical findings revealed two fundamental limitations:
1. **Severe Vulnerability to Label Skew ($\alpha = 0.1$):** Standard sample-weighted FedAvg collapsed to **0.00% attack recall** due to majority-normal client weight domination. While equal-client aggregation and threshold calibration rescued recall to $\sim 56\% - 86\%$, it incurred a high False Positive Rate ($\sim 20\%$).
2. **The Linear Generalization Ceiling on Novel Vectors:** On the Zero-Overlap Novel Feature Test ($N = 23,298$), linear model attack recall remained severely bounded between **$3.00\%$ and $29.16\%$**, whereas the reference Random Forest achieved **$99.97\%$ recall**.

**Phase 3 Objective:**  
Design and evaluate a **compact, nonlinear Federated Learning architecture (Fed-MLP)** that bridges the expressivity gap between linear SGD models and decision tree ensembles on CAN bus traffic. The goal is to substantially improve attack recall and precision under non-IID client distributions while strictly controlling false positive rates ($\text{FPR} \le 5.0\%$) and maintaining minimal communication footprint on vehicular V2X networks.

---

## 2. Nonlinear Federated Candidate: Federated Multi-Layer Perceptron (Fed-MLP)

### A. Candidate Topology & Layer Specifications
To maintain feasibility on embedded automotive Electronic Control Units (ECUs) and minimize vehicular wireless transmission payloads, we propose a lightweight 3-layer Multi-Layer Perceptron (`Fed-MLP`):

```text
Input CAN Vector (10 Canonical Telemetry Features)
               │
               ▼
┌──────────────────────────────────────────────┐
│  Dense Layer 1: 10 -> 64 (Weights: 640, Biases: 64)
│  Normalization: LayerNorm(64)                │
│  Activation:    ReLU                         │
│  Regularization: Dropout(p=0.1)              │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  Dense Layer 2: 64 -> 32 (Weights: 2,048, Biases: 32)
│  Activation:    ReLU                         │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  Dense Layer 3: 32 -> 1  (Weights: 32, Biases: 1)
│  Activation:    Sigmoid (during inference)   │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
            Binary Threat Probability P(Y = 1 | x)
```

### B. Why Fed-MLP is Appropriate for CAN Bus Intrusion Detection
1. **Piecewise-Linear Approximation of Discontinuous Bitfields:**  
   CAN bus payloads consist of discrete byte boundaries where attacks (e.g. DoS zeroing bytes, Fuzzy randomization, RPM/Gear byte manipulation) introduce axis-aligned rectangular anomalies or non-linear XOR/bit-shift modifications. A single linear hyperplane $\mathbf{w}^T \mathbf{x} + b = 0$ cannot isolate non-convex, disconnected bounding boxes. Multi-layer networks with ReLU non-linearities naturally partition the feature space into intersecting half-spaces, capturing multi-byte combinatorial dependencies.
2. **Standard FedAvg Aggregation Compatibility:**  
   Unlike decision trees (which cannot be easily averaged across clients without structural growth), all parameters of an MLP are continuous tensors. Standard Federated Averaging (FedAvg) and Equal-Client FedAvg operate seamlessly on client state dictionaries:
   $$\mathbf{\Theta}_{\text{global}} = \sum_{k=0}^{K-1} w_k \mathbf{\Theta}_k$$
3. **Exact Imbalance Loss Functions:**  
   In Phase 2, `SGDClassifier` was constrained by compiled Cython routines that precluded exact Focal Loss. With PyTorch, exact loss functions like **Focal Loss** and **Class-Weighted Binary Cross-Entropy with Logits** can be natively implemented.

---

## 3. Complexity & Communication Cost Comparison

| Architectural Dimension | Baseline Linear Model (`SGDClassifier`) | Proposed Nonlinear Model (`Fed-MLP`) | Reference Random Forest (Centralized) |
| :--- | :---: | :---: | :---: |
| **Model Family** | Linear Hyperplane | 3-Layer Feedforward Neural Network | Bagged Decision Trees (50 Trees) |
| **Trainable Parameters** | **11** (10 weights + 1 intercept) | **2,881** float32 parameters | $> 120,000$ split nodes |
| **Model Memory Footprint** | $\approx 88\text{ bytes}$ | $\mathbf{\approx 11.25\text{ KB}}$ ($11,524\text{ bytes}$) | $\approx 2.4\text{ MB}$ |
| **Client Upload per Round** | $88\text{ bytes}$ | $\mathbf{11.25\text{ KB}}$ | N/A (Cannot average trees directly) |
| **Total Exchange (3 Clients, 3 Rounds)** | $0.77\text{ KB}$ | $\mathbf{101.25\text{ KB}}$ | N/A |
| **V2X Communication Feasibility** | Negligible | **Highly Feasible** ($< 0.01\%$ of V2X channel) | Infeasible for high-frequency FedAvg |
| **Inference Latency Target** | $< 0.3\ \mu\text{s} / \text{sample}$ | **$\le 5.0\ \mu\text{s} / \text{sample}$** (PyTorch CPU) | $\approx 1.2\ \mu\text{s} / \text{sample}$ |
| **Non-Linear Expressivity** | None (Single hyperplane) | **High** (Universal approximator) | High (Orthogonal cuts) |

*Automotive V2X Feasibility Assessment:* Standard Dedicated Short-Range Communications (DSRC IEEE 802.11p) and Cellular-V2X (C-V2X 3GPP Rel 14/15) offer data throughputs between 6 Mbps and 27 Mbps. Transmitting an $11.25\text{ KB}$ parameter payload once per communication round requires $< 0.015\text{ seconds}$ of transmission time, confirming direct vehicular deployment viability.

---

## 4. Imbalance-Aware Loss Formulations

Two distinct loss functions will be implemented and compared against standard unweighted cross-entropy:

### Loss 1: Exact Class-Weighted BCEWithLogits
$$\mathcal{L}_{\text{CW}}(\mathbf{z}, y) = - \left[ \alpha_{\text{pos}} \cdot y \log(\sigma(z)) + (1 - y) \log(1 - \sigma(z)) \right]$$
Where:
- $\alpha_{\text{pos}} = \frac{N_{\text{normal}}}{N_{\text{attack}}} = \frac{353,225}{63,405} \approx \mathbf{5.571}$ (computed exclusively from the 85% training subset).
- Directly counteracts majority-class gradient domination during local backpropagation.

### Loss 2: Binary Focal Loss
$$\mathcal{L}_{\text{Focal}}(p_t) = - \alpha_t (1 - p_t)^\gamma \log(p_t)$$
Where:
- $p_t = p$ if $y = 1$ else $(1 - p)$.
- Focusing parameter $\gamma = 2.0$.
- Modulating factor $(1 - p_t)^2$ dynamically down-weights easy routine driving frames (where $p_t \approx 1$), forcing backpropagation gradients to focus exclusively on hard, ambiguous CAN bit transitions.

---

## 5. Experimental Matrix & Evaluation Protocol

### A. Evaluated Experimental Matrix (16 Configurations per Seed)
For each seed $\in \{42, 100, 2024\}$ ($3 \times 16 = 48$ total training runs):

| Configuration ID | Model Architecture | Loss Function | Aggregation Strategy | Evaluated Distributions |
| :---: | :---: | :---: | :---: | :---: |
| **CFG-01** | Linear SGD (Phase 2 Control) | Log-Loss | Standard Sample-Weighted | IID, $\alpha=1.0, 0.5, 0.1$ |
| **CFG-02** | Linear SGD (Combined Variant D) | Class-Weighted | Equal-Client FedAvg | IID, $\alpha=1.0, 0.5, 0.1$ |
| **CFG-03** | Fed-MLP (Standard Control) | Unweighted BCE | Standard Sample-Weighted | IID, $\alpha=1.0, 0.5, 0.1$ |
| **CFG-04** | Fed-MLP (Class-Weighted) | Weighted BCE ($\alpha=5.57$) | Standard Sample-Weighted | IID, $\alpha=1.0, 0.5, 0.1$ |
| **CFG-05** | Fed-MLP (Focal Loss) | Focal Loss ($\gamma=2.0$) | Standard Sample-Weighted | IID, $\alpha=1.0, 0.5, 0.1$ |
| **CFG-06** | Fed-MLP (Equal Aggregation) | Unweighted BCE | Equal-Client FedAvg | IID, $\alpha=1.0, 0.5, 0.1$ |
| **CFG-07** | Fed-MLP (Weighted + Equal) | Weighted BCE ($\alpha=5.57$) | Equal-Client FedAvg | IID, $\alpha=1.0, 0.5, 0.1$ |
| **CFG-08** | Fed-MLP (Focal + Equal) | Focal Loss ($\gamma=2.0$) | Equal-Client FedAvg | IID, $\alpha=1.0, 0.5, 0.1$ |

### B. Dual Test Partition Parity
All models will be evaluated strictly on the unchanged held-out test partitions established in Experiment 1:
1. **Chronological Stream Test Set:** $N = 122,542$ samples ($104,223$ normal, $18,319$ attack). Tests sequential temporal misbehavior detection under class imbalance.
2. **Zero-Overlap Novel Feature Test Set:** $N = 23,298$ samples ($19,834$ normal, $3,464$ attack). Tests generalization to previously unseen CAN payload bit-vectors.
3. **Reference Controls:** Centralized Random Forest and Centralized SGD reported side-by-side.

### C. Required Reporting Metrics
For every configuration, reporting will include:
- **Accuracy**
- **Attack Recall (True Positive Rate)**
- **Attack Precision**
- **F1-Score**
- **False Positive Rate ($\text{FPR} = \text{FP} / (\text{FP} + \text{TN})$)**
- **PR-AUC (Average Precision score across continuous probabilities)**
- **ROC-AUC (Continuous ranking quality)**
- **Confusion Matrix ($[[\text{TN}, \text{FP}], [\text{FN}, \text{TP}]]$)**
- **Calibrated Threshold ($\theta^*$) vs. Standard Threshold ($0.50$)**
- **Inference Latency per frame ($\mu\text{s}$) and total evaluation runtime**
- **Multi-Seed Aggregate Statistics:** Mean $\pm$ Standard Deviation across seeds $\{42, 100, 2024\}$.

---

## 6. Preprocessing Isolation & Threshold Calibration Protocol

1. **Strict Data Partitioning:**
   - Designated Training Partition ($N = 490,154$).
   - 85% Training Subset ($N = 416,630$) used for client partitioning.
   - 15% Validation Calibration Split ($N = 73,524$) held out strictly for threshold optimization.
2. **Scaler Fit Isolation:**
   - `StandardScaler()` is fit **exclusively** on the $416,630$ training subset. Validation, stream test, and novel test sets are transformed downstream without refitting.
3. **Threshold Calibration Rules:**
   - Optimization target: $\theta^* = \arg\max_{\theta \in [0.01, 0.99]} \text{F1}_{\text{val}}(\theta)$ with grid resolution $0.01$ ($99$ steps).
   - Deterministic tie-breaking:
     1. Maximum validation F1-score.
     2. Minimum distance $|\theta - 0.50|$.
     3. Maximum validation Precision.
     4. Minimum numerical threshold.
   - **Zero Leakage Rule:** Neither test set is ever used for model checkpoint selection or threshold tuning. Both thresholds ($\theta = 0.50$ and $\theta^*$) will be reported side-by-side.

---

## 7. Compute Requirements & Hardware Profiling

- **Host Hardware:** Windows 11 (AMD64), 16 logical cores, Python 3.13.3, PyTorch 2.11.0+cpu.
- **Estimated Runtime per Model:**
  - Mini-batch size: $256$.
  - 1 epoch over local client data per round $\approx 416,630 / 256 \approx 1,628$ gradient steps per round.
  - Estimated local training time per round: $\approx 1.2\text{ s}$ per client on multi-threaded CPU.
  - Total training time for 3 rounds $\times$ 3 clients: $\approx 10 - 15\text{ s}$ per federated run.
  - Multi-seed run (48 runs): Total expected compute time $\approx 8 - 12\text{ minutes}$.
- **Timing Methodology:** All timing will use Python's high-resolution monotonic clock (`time.perf_counter()`), separating feature scaling, model backpropagation, aggregation simulation, and inference latency.

---

## 8. Acceptance Criteria & Quantitative Success Thresholds

A candidate architecture will be judged successful in Phase 3 if it satisfies the following verifiable criteria:

1. **Resolution of $\alpha = 0.1$ Model Collapse Without False Alarm Explosion:**
   - Under extreme non-IID skew ($\alpha = 0.1$), the model must achieve **$\text{Attack Recall} \ge 60.0\%$** on the Chronological Stream Test.
   - The False Positive Rate must be controlled at **$\text{FPR} \le 5.0\%$** (improving over Phase 2 Variant D's $20.02\%$ FPR).
   - **F1-Score $\ge 70.0\%$** on Chronological Stream Test.
2. **Improvement on Zero-Overlap Novel Vectors:**
   - Attack recall on the Zero-Overlap Novel Feature Test must exceed the linear baseline ceiling (**$\text{Recall} > 20.0\%$** at **$\text{FPR} \le 5.0\%$**).
3. **Communication & Latency Bounds:**
   - Model update size $\le 20\text{ KB}$ per client round.
   - Inference latency $\le 10\ \mu\text{s} / \text{frame}$ on CPU.
4. **Reproducibility & Safety:**
   - Identical seeds must yield identical metrics.
   - Zero test set contamination.
   - All historical artifacts (Experiments 1, 2, and 3 Phase 1 & 2) must remain unmodified.

---

## 9. Risk Analysis, Limitations, & Boundary Warnings

1. **Zero-Day Classification Claim Limitation:**  
   The zero-overlap novel feature test isolates feature-vector novelty within existing attack scenarios; it does NOT represent full zero-day generalization to completely unobserved attack types. Phase 3 reports will explicitly state this boundary.
2. **CPU Backpropagation Throughput:**  
   PyTorch CPU execution on $416,630$ rows per epoch requires careful batching ($B = 256$) and pinned PyTorch thread pools (`torch.set_num_threads(8)`) to maintain runtime under 15 seconds per model.
3. **Blockchain Simulation Disclaimer:**  
   Model integrity registration will continue to use SHA-256 state-dict hashing recorded in the local registry simulation. Phase 3 reports will explicitly state that on-chain storage does NOT provide differential privacy, secure multi-party aggregation, or attack detection.

---

## 10. Required First Deliverable Artifact Inventory

All Phase 3 planning specifications have been written to [`artifacts/experiment_3/phase3/planning/`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning/):

- [`research_plan.md`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning/research_plan.md): Complete research plan (this document).
- [`candidate_architecture_spec.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning/candidate_architecture_spec.json): Machine-readable topology, layer dimensions, parameter counts, and communication byte budgets.
- [`experimental_protocol_spec.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning/experimental_protocol_spec.json): Formal protocol configuration, multi-seed list (`[42, 100, 2024]`), calibration grid, and metric suites.
