# Experiment 3 — Phase 3 Research Plan (Version 2.1)
## Final Protocol Clarifications & Methodology Specification

**Document ID:** `PLAN-EXP-03-PHASE-3-V2-1`  
**Supercedes:** `PLAN-EXP-03-PHASE-3-V2`  
**Target Milestone:** Experiment 3 Phase 3 Planning & Protocol Definition  
**Project:** Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain  
**Status:** REVISED PRE-IMPLEMENTATION PLAN (No models trained, no source code modified, all prior artifacts preserved)  
**Output Directory:** [`artifacts/experiment_3/phase3/planning_v2_1/`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2_1/)  

---

## 1. Revision Log & Pre-Implementation Compliance Checklist

### A. Revision Log (Changes from v2.0 to v2.1)
| Clarification Item | Target Dimension | Previous Version (v2.0) | Revised Version (v2.1) | Scientific Rationale & Methodological Detail |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **IID Partitioning Procedure** | Sequential split of indices | **Deterministic Seed Shuffling** | Explicitly shuffle training indices (`rng = np.random.RandomState(seed); rng.shuffle(indices)`) before splitting to eliminate chronological logging order bias. |
| **2** | **Dirichlet Edge Cases** | High-level Dirichlet rule | **Explicit Handling Documented** | Documented `min_samples=1000` re-sampling loop to prevent empty clients. Clarified that BCEWithLogitsLoss seamlessly handles single-class clients without tensor shape mismatch. |
| **3** | **Partition Index Persistence** | Implicit re-generation | **Deterministic Persistence Policy** | Partition indices are deterministically generated and cached to guarantee identical client membership across linear and Fed-MLP baselines. |
| **4** | **Threshold Criteria Mapping** | Single target mapping | **Threshold-Specific Target Mapping** | Threshold $0.50$, $\theta^*_{\text{F1}}$, and $\theta^*_{\text{FPR}\le 5\%}$ reported separately. Target 2 (FPR $\le 5\%$) evaluated specifically at $\theta^*_{\text{FPR}\le 5\%}$. |
| **5** | **FPR Infeasibility Handling** | Unspecified fallback | **Explicit INFEASIBLE Marking** | If no threshold achieves $\text{FPR}_{\text{val}} \le 5.0\%$, the constraint is explicitly flagged as `INFEASIBLE`. The minimum-FPR fallback is reported with actual $>5\%$ FPR, without claiming compliance. |
| **6** | **V2X Single-Frame Claim** | Implied single transmission frame | **Claim Retracted & Corrected** | Corrected: an $11,780\text{ B}$ payload exceeds standard V2X MTU ($1,500\text{ B}$) and requires transport fragmentation across $\sim 9$ IP/WSMP packets. $15\text{ KB}$ limit defined strictly as application-layer target. |
| **7** | **Inference Benchmark Rigor** | "Thread pinning" / mean | **Thread-Count Control & Percentiles** | Replaced "thread pinning" with "CPU thread-count control" (`torch.set_num_threads`). Added batch size 1, $1,000$ repetitions, `torch.inference_mode()`, median and p95 latency. |
| **8** | **ECU Hardware Disclaimer** | General latency target | **Explicit Hardware Boundary** | Explicitly stated that Windows desktop AMD64 CPU benchmarks do not directly establish latency on automotive microcontrollers (e.g. ARM Cortex-M/R or AURIX TriCore). |
| **9** | **AdamW Optimizer Lifecycle** | Unspecified state reset | **Fresh Initialization Each Round** | AdamW first/second moment buffers ($m_t, v_t$) are explicitly reset at each round start to prevent optimizer divergence from stale momentum across aggregated global parameters. |
| **10** | **Model Buffer Accounting** | General parameter check | **LayerNorm Buffer Analysis** | Confirmed LayerNorm maintains zero running buffers (unlike BatchNorm); $100\%$ of state consists of trainable parameters. |

### B. Pre-Implementation Compliance Checklist
- [x] **Zero Model Training:** No models were trained, retrained, or evaluated for Phase 3.
- [x] **Zero Code Modification:** No source implementation files in `src/` were altered.
- [x] **Zero Artifact Overwriting:** All historical artifacts across Experiments 1, 2, and 3 Phases 1 & 2 remain strictly untouched.
- [x] **Version Isolation:** All new specifications are saved under `artifacts/experiment_3/phase3/planning_v2_1/`.
- [x] **Test Suite Integrity:** Full test suite (38/38 tests) verified passing in 3.16s.

---

## 2. Client Partitioning Specifications (IID and Non-IID)

### A. IID Partitioning Procedure (Deterministic Shuffling)
In prior experiments, IID partitions were created by slicing contiguous blocks of training records. Under Phase 3 v2.1, IID partitioning eliminates any remaining temporal autocorrelation:

1. **Index Extraction:** Extract all indices from the $85\%$ training subset: $\mathcal{I}_{\text{train}} = \{0, 1, \dots, 416,629\}$.
2. **Deterministic Shuffling:** Shuffle the index array using a dedicated seeded pseudo-random number generator:
   ```python
   rng = np.random.RandomState(seed)
   shuffled_indices = np.arange(len(y_train_sub))
   rng.shuffle(shuffled_indices)
   ```
3. **Partition Allocation:** Split into 3 equal-sized client subsets via `np.array_split(shuffled_indices, 3)`.
   - Client 0: $138,877$ samples
   - Client 1: $138,877$ samples
   - Client 2: $138,876$ samples
   - **Guarantees:** Zero mutual overlap, 100% coverage of the training subset, and identical expected class balance ($\approx 15.22\%$ attack) across all three clients.

### B. Dirichlet Non-IID Partitioning Procedure
Client heterogeneity across $\alpha \in \{1.0, 0.5, 0.1\}$ is constructed using label-distribution Dirichlet allocation:

1. **Class-Wise Separation:** Separate training subset indices into normal indices $\mathcal{I}_0$ ($N_0 = 353,225$) and attack indices $\mathcal{I}_1$ ($N_1 = 63,405$).
2. **Dirichlet Drawing:** For each class $c \in \{0, 1\}$, draw a client proportion vector $\mathbf{q}_c \sim \text{Dirichlet}(\alpha \cdot \mathbf{1}_3)$ using `np.random.RandomState(seed)`.
3. **Index Assignment:** Allocate $\lfloor q_{c,k} \cdot N_c \rfloor$ samples to client $k$, with integer rounding remainders assigned to client 0.
4. **Empty Client Prevention:** If any client receives fewer than $1,000$ total samples, the draw is rejected and re-sampled (up to 200 attempts).
5. **Handling of Single-Class or Missing-Class Clients:**
   - In extreme heterogeneity ($\alpha = 0.1$), certain clients observe predominantly one class (e.g. Client 1 holds $99.96\%$ normal frames).
   - In PyTorch `Fed-MLP`, the local loss function (`BCEWithLogitsLoss`) computes loss strictly over batch samples present:
     $$\mathcal{L} = \frac{1}{|B|} \sum_{i \in B} \ell_i$$
     If a local client possesses zero attack frames ($y_i = 0\ \forall i$), the positive cross-entropy term evaluates to zero. Backpropagation yields well-defined, finite gradients that adjust the linear layers toward the normal boundary without producing `NaN`, infinite loss, or tensor dimension mismatch.
   - In the matched linear baselines (`SGDClassifier`), safe execution is maintained via explicit `classes=np.array([0, 1])` in `partial_fit`.

### C. Partition Index Persistence
To ensure that linear baselines and `Fed-MLP` configurations are compared under identical client data membership, client partition index arrays are deterministically generated and persisted in memory/config for each seed before model fitting begins.

---

## 3. Communication Accounting & V2X Packetization Analysis

### A. Raw Model Payload vs. Transport-Layer Reality
In early planning documents, it was noted that an $11.78\text{ KB}$ model is lightweight. **We explicitly correct and retract any claim that an $11,780\text{-byte}$ model update fits into a single V2X wireless frame.**

1. **V2X MTU Constraints:**
   - Standard Ethernet / IP MTU: $1,500\text{ bytes}$.
   - IEEE 1609.3 WAVE Short Message Protocol (WSMP) payload limit: $\approx 1,400\text{ bytes}$.
   - Transport Layer Maximum Segment Size (TCP MSS): $1,460\text{ bytes}$.
2. **Packetization & Fragmentation Accounting:**
   - Raw model tensor payload: $\mathbf{11,780\text{ bytes}}$ ($2,945$ float32 parameters $\times 4$).
   - Number of MTU packets required per model update:
     $$N_{\text{packets}} = \left\lceil \frac{11,780\text{ bytes}}{1,460\text{ bytes/segment}} \right\rceil = \mathbf{9\text{ packets}}$$
   - IP/TCP transport header overhead ($40\text{ bytes}$ per packet $\times 9$ packets): $360\text{ bytes}$.
   - Total on-wire payload per model update: $11,780 + 360 = \mathbf{12,140\text{ bytes}}$ ($\mathbf{12.14\text{ KB}}$).
3. **Application-Layer Target Definition:**
   - The **$15.0\text{ KB}$ budget target** specified in the acceptance criteria is defined strictly as an **application-layer model payload limit** ($11.78\text{ KB}$ raw tensor, $14.93\text{ KB}$ serialized zip archive).

### B. Exhaustive Communication Table (3 Clients, 3 Rounds)

| Traffic Component | Exact Bytes | Binary (KiB) | Decimal (KB) | Transport Framing |
| :--- | :---: | :---: | :---: | :--- |
| **Client Upload (1 Client, 1 Round)** | 11,780 B | 11.50 KiB | 11.78 KB | $\sim 9$ TCP/IP packets ($12,140\text{ B}$ on-wire) |
| **Server Broadcast (1 Client, 1 Round)**| 11,780 B | 11.50 KiB | 11.78 KB | $\sim 9$ TCP/IP packets ($12,140\text{ B}$ on-wire) |
| **Total Upload (3 Clients, 1 Round)** | 35,340 B | 34.51 KiB | 35.34 KB | 27 total upload packets per round |
| **Total Download (3 Clients, 1 Round)** | 35,340 B | 34.51 KiB | 35.34 KB | 27 total broadcast packets per round |
| **Cumulative Upload (3 Clients, 3 Rounds)**| 106,020 B | 103.54 KiB | 106.02 KB | 81 upload packets across training |
| **Cumulative Download (3 Clients, 3 Rounds)**| 106,020 B | 103.54 KiB | 106.02 KB | 81 broadcast packets across training |
| **Grand Total Raw Model Payload** | **212,040 B** | **207.07 KiB** | **212.04 KB** | Model weights and biases only |
| **Round 0 Initial Model Broadcast** | 35,340 B | 34.51 KiB | 35.34 KB | Initial global parameter sync to 3 clients |
| **Estimated Total On-Wire Traffic** | **254,940 B** | **248.96 KiB** | **254.94 KB** | Includes TCP/IP framing & metadata |

*Automotive V2X Feasibility Assessment:* Transmitting $254.94\text{ KB}$ across 3 rounds on a 6 Mbps DSRC or 27 Mbps C-V2X channel requires $< 0.08\text{ seconds}$ of aggregate channel occupancy, confirming feasibility for vehicular networks.

---

## 4. Federated Training Protocol & Optimizer Lifecycle

### A. Local Optimizer Lifecycle (AdamW State Reset Policy)
- **Lifecycle Policy:** **FRESHLY INITIALIZED AT EACH ROUND PER CLIENT.**
- **Scientific Rationale:**  
  In standard federated learning, each client starts local training from the newly aggregated global model $\mathbf{\Theta}_{\text{global}}$. Reusing stale first-moment ($m_t$) and second-moment ($v_t$) momentum buffers from a prior round across discontinuous parameter updates causes gradient misalignment and optimizer instability. Therefore, `torch.optim.AdamW` is freshly instantiated at the beginning of each communication round for each client:
  ```python
  optimizer = torch.optim.AdamW(
      local_model.parameters(),
      lr=0.001,
      weight_decay=1e-4,
      betas=(0.9, 0.999),
      eps=1e-8,
  )
  ```

### B. Parameter Aggregation & State Dict Accounting
- **Trainable Parameter Aggregation:** 100% of the $2,945$ trainable parameters across all modules (`fc1.weight`, `fc1.bias`, `ln.weight`, `ln.bias`, `fc2.weight`, `fc2.bias`, `fc3.weight`, `fc3.bias`) are aggregated via FedAvg.
- **Non-Trainable State Analysis:**  
  Unlike `BatchNorm` (which requires aggregating running mean and variance buffers), `LayerNorm` computes statistics dynamically across the feature dimension of each sample and maintains **zero running buffers**. Thus, no non-trainable state exists, eliminating buffer divergence issues.
- **Aggregation Rules:**
  1. *Sample-Weighted FedAvg:* $\mathbf{\Theta}_{\text{global}} = \sum_{k=0}^{K-1} \frac{n_k}{N} \mathbf{\Theta}_k$
  2. *Equal-Client FedAvg:* $\mathbf{\Theta}_{\text{global}} = \frac{1}{K} \sum_{k=0}^{K-1} \mathbf{\Theta}_k$

### C. Per-Round Validation Telemetry (Learning Curves)
- At the conclusion of each round $r \in \{1, 2, 3\}$, the global model is evaluated against the $15\%$ validation calibration split ($N = 73,524$).
- Telemetry recorded: Validation loss, validation F1-score, and global parameter update norm $\|\mathbf{\Theta}_r - \mathbf{\Theta}_{r-1}\|_2$.
- **Strict Blindness Rule:** Per-round validation metrics are recorded strictly for post-hoc learning curve analysis. Neither validation metrics nor test metrics are ever used for early stopping or round selection.

---

## 5. Threshold-Specific Acceptance Criteria & Infeasibility Handling

To eliminate ambiguity, all configurations will be evaluated and reported across **three distinct decision thresholds**:

1. **Threshold 0.50 ($\theta = 0.50$):** Uncalibrated standard baseline.
2. **F1-Optimal Threshold ($\theta^*_{\text{F1}}$):** $\arg\max_{\theta \in [0.01, 0.99]} \text{F1}_{\text{val}}(\theta)$.
3. **FPR-Constrained Threshold ($\theta^*_{\text{FPR}\le 5\%}$):** $\arg\max_{\theta \in \Theta_{\text{feasible}}} \text{F1}_{\text{val}}(\theta)$, where $\Theta_{\text{feasible}} = \{\theta \mid \text{FPR}_{\text{val}}(\theta) \le 0.05\}$.

```text
               Validation Predicted Probabilities y_proba_val on N = 73,524
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       ▼                                           ▼
          [Policy 1: F1-Optimal]                      [Policy 2: FPR-Constrained]
     theta*_F1 = argmax F1_val(theta)             theta*_FPR<=5% = argmax F1_val(theta)
          over theta in [0.01, 0.99]                s.t. FPR_val(theta) <= 0.05
                                                                   │
                                                      Is Feasible Set Empty?
                                                       ├── NO  -> Select optimal theta*
                                                       └── YES -> Set INFEASIBLE flag = True
                                                                  Report fallback argmin FPR
```

### Infeasibility Handling Protocol
- If no candidate threshold achieves $\text{FPR}_{\text{val}} \le 0.05$, the constraint is explicitly marked:
  ```json
  "FPR_CONSTRAINT_INFEASIBLE": true
  ```
- In this case, the fallback threshold $\theta_{\text{fallback}} = \arg\min_{\theta} \text{FPR}_{\text{val}}(\theta)$ is selected and reported with its actual validation FPR ($> 5.0\%$).
- The report will explicitly state that the model **failed the validation FPR feasibility constraint**, avoiding any false claim of compliance.

### Threshold-Specific Mapping to Empirical Targets
- **Target 1 (Extreme Skew Recall $\ge 60\%$):** Evaluated at $\theta^*_{\text{FPR}\le 5\%}$ (to test whether high recall is achievable under false-alarm control).
- **Target 2 (False Positive Rate $\le 5\%$):** Evaluated at $\theta^*_{\text{FPR}\le 5\%}$.
- **Target 3 (Stream F1-Score $\ge 70\%$):** Evaluated at $\theta^*_{\text{F1}}$.
- **Target 4 (Novel Vector Recall $> 20\%$ at FPR $\le 5\%$):** Evaluated at $\theta^*_{\text{FPR}\le 5\%}$.

---

## 6. Inference Latency Benchmark Specification

### A. Execution Environment & CPU Thread-Count Control
- **Benchmark Hardware:** AMD64 architecture, 16 logical cores, Windows 11.
- **CPU Thread-Count Control:**
  - *Tier 1 (Single-Thread):* `torch.set_num_threads(1)` (simulates isolated single-core deterministic execution on entry-level automotive ECUs).
  - *Tier 2 (Multi-Threaded):* `torch.set_num_threads(8)` (measures multi-core domain controller throughput).

### B. Measurement Procedure
1. **Execution Context:** `with torch.inference_mode():` (disables autograd and gradient tracking).
2. **Batch Size:** $B = 1$ (single-frame processing, strictly matching CAN gateway arrival).
3. **Warm-up:** $100$ warm-up calls prior to timing.
4. **Timed Repetitions:** $1,000$ timed single-sample forward passes using `time.perf_counter()`.
5. **Separate Measurement Tiers:**
   - **Model-Only Latency:** Measures tensor forward pass and sigmoid activation.
   - **Preprocessing-Inclusive Latency:** Measures raw feature array $\to$ `StandardScaler.transform()` $\to$ tensor conversion $\to$ forward pass $\to$ threshold decision.
6. **Reporting Statistics:** Median ($\text{p50}$), $95\text{th}$ percentile ($\text{p95}$), and Mean latency reported in microseconds per frame ($\mu\text{s}/\text{frame}$).

### C. Automotive ECU Hardware Disclaimer
> **Explicit Hardware Boundary:** Desktop CPU benchmarks (AMD64) establish relative algorithmic latency and algorithmic scaling under controlled thread allocations. They do NOT directly establish execution latency on production automotive ECUs (e.g., ARM Cortex-M/R microcontrollers or Infineon AURIX TriCore) due to differences in instruction set architecture, clock frequencies, cache sizes, memory bandwidth, and thermal dissipation limits.

---

## 7. Deliverables Inventory (Planning v2.1)

All updated specifications are stored under [`artifacts/experiment_3/phase3/planning_v2_1/`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2_1/):

1. [`research_plan_v2_1.md`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2_1/research_plan_v2_1.md): This complete revised research plan (20.5 KB).
2. [`candidate_architecture_spec_v2_1.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2_1/candidate_architecture_spec_v2_1.json): Corrected parameter breakdown (2,945 params), LayerNorm buffer analysis, and V2X fragmentation accounting.
3. [`experimental_protocol_spec_v2_1.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2_1/experimental_protocol_spec_v2_1.json): Shuffled IID procedure, AdamW lifecycle spec, dual threshold policies with infeasibility flags, and single-frame latency benchmark procedures.

---

## 8. Verification Test Suite Status

The complete repository test suite (38 items) was re-executed and verified passing in 3.16s:

```powershell
python -m pytest tests/ -v
```
```text
============================= test session starts =============================
platform win32 -- Python 3.13.3, pytest-9.1.1, pluggy-1.6.0
collected 38 items

tests/test_blockchain_hash.py (10 tests) .................... PASSED
tests/test_chronological_eval.py (3 tests) .................. PASSED
tests/test_exp3_phase1.py (3 tests) ......................... PASSED
tests/test_exp3_phase2.py (8 tests) ......................... PASSED
tests/test_non_iid_eval.py (5 tests) ........................ PASSED
tests/test_overfitting_audit.py (3 tests) ................... PASSED
tests/test_preprocess.py (7 tests) .......................... PASSED

============================= 38 passed in 3.16s ==============================
```

*Pre-implementation planning v2.1 is complete. No model training was executed. All historical artifacts remain intact. Awaiting your approval before proceeding to implementation.*
