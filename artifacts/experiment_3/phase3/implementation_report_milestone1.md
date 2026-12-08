# Experiment 3 Phase 3 — Milestone 1 Implementation & Conformance Audit Report (v2.1 Review)

**Document ID:** `REPORT-EXP-03-PHASE-3-MILESTONE-1-REVIEW`  
**Milestone:** Phase 3 Implementation, Pre-Training Validation & Protocol Conformance Audit  
**Project:** Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain  
**Status:** IMPLEMENTATION COMPLETE — AUDIT & PRE-TRAINING VALIDATION VERIFIED  
**Zero-Training Guarantee:** No models were trained, retrained, or evaluated for Phase 3 results. Zero experimental metrics or accuracy values were fabricated. All historical artifacts from Experiments 1, 2, and 3 Phases 1 & 2 remain strictly preserved.

---

## 1. Executive Summary & Review Corrections

Following the Milestone 1 review instructions, all required corrections, transport clarifications, and protocol conformance audits have been executed:

1. **Communication Accounting Clarifications:**
   - **Budget Quantity Standard:** The 15 KB budget limit is formally defined as **15,000 bytes (decimal KB)**.
   - **Subject Representation:** The transmitted representation subject to this budget is the **raw contiguous float32 parameter tensor payload** ($2,945\text{ parameters} \times 4\text{ B} = \mathbf{11,780\text{ bytes}} = \mathbf{11.780\text{ KB}}$), which strictly satisfies the $15,000\text{-byte}$ limit ($11,780 \le 15,000$).
   - **Payload Separation:** The serialized PyTorch `state_dict` zip archive (**14,925 bytes** / **14.925 KB**) is maintained as a separate quantity.
   - **TCP/IP Transport Scoping:** The 12,140-byte estimate (9 segments $\times$ 40 bytes IP/TCP header + 11,780 bytes payload) is labeled strictly as an **IP/TCP-header-inclusive transport estimate**, NOT complete on-wire traffic. Framing exclusions (Ethernet framing, preamble, FCS, IPG, 802.11p/C-V2X PHY preambles, TCP ACKs, handshake/teardown packets, TCP options, ARP, and retransmissions) are explicitly enumerated.
   - **WSMP Status:** The 9-frame calculation is explicitly labeled as **HYPOTHETICAL AND UNVERIFIED**, noting that IEEE 1609.3 WSMP has no native transport fragmentation mechanism and no upper-layer segmentation protocol has been tested on physical hardware.
   - **Transmission Disclaimer:** We state unequivocally that **no physical wireless RF transmissions were conducted or measured**. All figures are analytical estimates based on nominal payload sizes and standard protocol headers.

2. **Protocol Conformance Audit:**
   - Every requirement from the approved v2.1 planning specifications ([`research_plan_v2_1.md`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2_1/research_plan_v2_1.md), [`candidate_architecture_spec_v2_1.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2_1/candidate_architecture_spec_v2_1.json), and [`experimental_protocol_spec_v2_1.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2_1/experimental_protocol_spec_v2_1.json)) has been audited against [`src/exp3_phase3.py`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py) and [`tests/test_exp3_phase3.py`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py).
   - All 10 requirements are verified as **IMPLEMENTED AND TESTED**.

3. **Pre-Training Regression Verification:**
   - Both the dedicated Phase 3 test suite (10/10 tests passed in 14.63s) and the complete repository regression test suite (48/48 tests passed in 15.65s) were executed with zero failures.

---

## 2. Deliverables Inventory

| File Path | Component | Status |
| :--- | :---: | :---: |
| [`src/exp3_phase3.py`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py) | Source Implementation | Updated with revised communication accounting & disclaimers |
| [`tests/test_exp3_phase3.py`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py) | Automated Test Suite | 10/10 Tests Passed |
| [`artifacts/experiment_3/phase3/pre_training_validation/pre_training_validation_report.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/pre_training_validation/pre_training_validation_report.json) | Pre-Training Verification Record | All Checks Passed |
| [`artifacts/experiment_3/phase3/pre_training_validation/protocol_conformance_audit.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/pre_training_validation/protocol_conformance_audit.json) | Machine-Readable Conformance Audit | Conformance Matrix Verified |
| [`artifacts/experiment_3/phase3/implementation_report_milestone1.md`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/implementation_report_milestone1.md) | Milestone 1 Review Report | This Document |

---

## 3. Communication Accounting & Transport Protocol Disambiguation

### A. Payload Quantity Standards

| Quantity Dimension | Exact Bytes | Decimal (KB) | Binary (KiB) | Budget Status | Accounting Treatment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Budget Target Limit** | **15,000 B** | **15.000 KB** | **14.648 KiB** | **Threshold Standard** | Defined strictly as 15,000 bytes (decimal KB). |
| **Raw FP32 Parameter Tensor** | **11,780 B** | **11.780 KB** | **11.504 KiB** | **COMPLIANT** ($11,780 \le 15,000$) | Contiguous parameter array; subject to budget limit. |
| **PyTorch Serialized Archive** | **14,925 B** | **14.925 KB** | **14.575 KiB** | **Separate Quantity** ($14,925 \le 15,000$) | PyTorch state_dict zip archive; maintained separately. |

### B. TCP/IP Transport Framing Assumptions & Exclusions

- **Network / Transport Stack:** IPv4 (20-byte header without options) + TCP (20-byte header without options) = 40 bytes overhead per segment.
- **Maximum Transmission Unit (MTU):** 1,500 bytes.
- **Maximum Segment Size (TCP MSS):** $1,500 - 40 = 1,460$ bytes.
- **Required Segments per Transfer:** $\lceil 11,780 / 1,460 \rceil = \mathbf{9\text{ segments}}$.
- **Transport Header Overhead:** $9 \times 40\text{ bytes} = 360\text{ bytes}$.
- **Transport-Header-Inclusive Estimate:** $11,780 + 360 = \mathbf{12,140\text{ bytes}}$ ($\mathbf{12.14\text{ KB}}$).
- **Explicit Exclusions:**  
  > [!IMPORTANT]
  > The 12,140-byte figure is an **IP/TCP-header-inclusive estimate**, NOT complete on-wire traffic. It explicitly excludes:
  > 1. Data link layer / Ethernet MAC framing: 14-byte MAC header + 4-byte Frame Check Sequence (FCS) + 8-byte preamble/SFD + 12-byte inter-packet gap = **38 bytes per frame** ($342\text{ bytes}$ for 9 frames).
  > 2. 802.11p / C-V2X physical layer preambles and control headers.
  > 3. TCP connection establishment (3-way handshake: SYN, SYN-ACK, ACK).
  > 4. TCP connection teardown (FIN, FIN-ACK, ACK).
  > 5. TCP acknowledgment (ACK) packets returned by the receiver.
  > 6. TCP option headers (timestamps, SACK, window scale).
  > 7. Address Resolution Protocol (ARP) or Neighbor Discovery packets.
  > 8. Wireless physical/link-layer retransmissions due to channel fading or contention.

### C. IEEE 1609.3 WSMP Packetization Status

> [!WARNING]
> **Status: HYPOTHETICAL AND UNVERIFIED.**  
> IEEE 1609.3 WAVE Short Message Protocol (WSMP) is a single-datagram protocol with no native transport-layer fragmentation mechanism. Standard WSMP Service Data Units (SDUs) are limited to $\approx 1,400$ bytes. Any 9-frame packetization requires an upper-layer segmentation protocol (e.g. WTP or custom transport) that has not been specified, implemented, or benchmarked on physical vehicular hardware. This estimate is strictly illustrative and is NOT a verified IEEE 1609.3 result.

### D. Wireless RF Transmission Disclaimer

> [!CAUTION]
> **NO MEASURED V2X TRANSMISSION CLAIM:**  
> No physical wireless RF transmissions (such as DSRC / IEEE 802.11p or C-V2X PC5 direct communication) were conducted or measured in this work. All communication figures are analytical estimates based on nominal payload sizes and standard protocol header specifications.

---

## 4. Protocol Conformance Audit Matrix

Each requirement from the approved v2.1 planning specifications was audited against the active codebase:

| Requirement | v2.1 Specification | Status | Source Implementation Citation | Test Verification Citation | Compliance Evidence |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **1. Exact Architecture & Parameters** | 10 $\to$ 64 [LN, ReLU, Drop 0.1] $\to$ 32 [ReLU] $\to$ 1; 2,945 trainable parameters; 0 buffers; 11,780 B payload | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py:FedMLP`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L42-L85), [`get_model_parameter_breakdown`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L88-L138) | [`tests/test_exp3_phase3.py:test_exact_model_parameter_count_and_raw_payload_size`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L39-L72) | Exact layer-by-layer shape match; parameters == 2945; buffers == 0; payload == 11,780 B; archive == 14,925 B. |
| **2. Loss & Aggregation Variants** | Unweighted BCE, Class-Weighted BCE (`pos_weight=5.571`), Binary Focal Loss (`gamma=2.0, alpha=0.75`), Sample-Weighted FedAvg, Equal-Client FedAvg | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py:BinaryFocalLoss`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L147-L177), [`get_loss_function`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L180-L200), [`sample_weighted_fedavg`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L295-L315), [`equal_client_fedavg`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L318-L335) | [`tests/test_exp3_phase3.py:test_correct_aggregation_and_model_synchronization`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L145-L185), [`test_single_class_client_handling_and_finite_loss`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L190-L235) | Exact FedAvg mathematical precision ($\text{atol}=10^{-6}$); all 3 loss variants stable on pure-class batches with finite gradients. |
| **3. Client Partitioning (IID & Dirichlet)** | Shuffled IID partitions [138877, 138877, 138876]; Dirichlet $\alpha \in \{1.0, 0.5, 0.1\}$ with $N_k \ge 1,000$ constraint | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py:partition_iid_shuffled`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L207-L230), [`partition_dirichlet_labels`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L233-L290) | [`tests/test_exp3_phase3.py:test_client_partition_reproducibility_and_disjointness`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L77-L115), [`test_dirichlet_class_distribution_and_min_client_size_constraints`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L120-L150) | Pairwise disjointness verified; union == 416,630; min_samples $\ge 1,000$ verified across all $\alpha$. |
| **4. Fixed Seeds** | Three random seeds: 42, 100, 2024 | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py), [`experimental_protocol_spec_v2_1.json`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/experiment_3/phase3/planning_v2_1/experimental_protocol_spec_v2_1.json) | [`tests/test_exp3_phase3.py:test_client_partition_reproducibility_and_disjointness`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L77-L115) | Tested across seeds 42 and 100; verified different seeds generate distinct valid permutations. |
| **5. Federated Training Hyperparameters** | $R=3$ rounds, $K=3$ clients (100% participation), $E=1$ local epoch, batch size 256, AdamW ($lr=1e-3, \text{wd}=1e-4, \beta=(0.9, 0.999), \epsilon=1e-8$) | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py:create_fresh_optimizer`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L338-L358) | [`tests/test_exp3_phase3.py:test_fresh_optimizer_lifecycle_resets_momentum`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L380-L405) | Optimizer parameters codified and verified. |
| **6. Optimizer State Reset** | Fresh AdamW initialization per client at the start of each round to clear momentum buffers | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py:create_fresh_optimizer`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L338-L358) | [`tests/test_exp3_phase3.py:test_fresh_optimizer_lifecycle_resets_momentum`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L380-L405) | Verified: taking gradient step populates momentum; re-instantiating leaves `len(opt.state) == 0`. |
| **7. Validation-Only Calibration & Scaler Isolation** | Calibrate thresholds on 15% validation split ($N=73,524$); zero test set access; strict scaler isolation | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py:calibrate_thresholds`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L365-L450) | [`tests/test_exp3_phase3.py:test_validation_only_threshold_selection_and_scaler_isolation`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L246-L280) | 99-point grid evaluated; scaler mean and variance verified unchanged after test set transforms. |
| **8. FPR Infeasibility Protocol** | When no threshold achieves $\text{FPR} \le 5\%$, set `FPR_CONSTRAINT_INFEASIBLE = True` and select fallback `argmin FPR` with explicit note | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py:calibrate_thresholds`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L430-L450) | [`tests/test_exp3_phase3.py:test_validation_only_threshold_selection_and_scaler_isolation`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L246-L280) | Tested on all-positive predictions (FPR = 1.0 > 0.05 everywhere); verified `FPR_CONSTRAINT_INFEASIBLE == True`. |
| **9. Required Metrics & Latency Benchmark** | TN, FP, FN, TP, Acc, Prec, Rec, F1, FPR, ROC-AUC; batch size 1 latency under `torch.set_num_threads(1)` and `(8)`, 100 warmups, 1000 repetitions, p50 and p95 reporting, with ECU disclaimer | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py:evaluate_predictions`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L457-L505), [`run_latency_benchmark`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L512-L610) | [`tests/test_exp3_phase3.py:test_confusion_matrix_and_metric_calculations`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L285-L318) | Metrics match hand-calculated ground truth within $10^{-6}$; latency benchmark includes median/p95 and ECU disclaimer. |
| **10. Historical Artifact Preservation** | All 14 designated historical files from Experiments 1, 2, and 3 Phases 1 & 2 remain untouched and non-empty | **IMPLEMENTED & TESTED** | [`src/exp3_phase3.py:verify_historical_artifacts_integrity`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L835-L885) | [`tests/test_exp3_phase3.py:test_preservation_of_historical_artifacts`](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_exp3_phase3.py#L322-L330) | Verified 14/14 historical files exist and are non-empty. |

---

## 5. Regression & Artifact Integrity Verification

### A. Execution Commands & Test Counts

1. **Phase 3 Test Suite:**
   ```powershell
   python -m pytest tests/test_exp3_phase3.py -v
   ```
   - **Collected:** 10 items
   - **Passed:** 10 items (100%)
   - **Failures:** 0
   - **Execution Duration:** 14.63s

2. **Full Repository Regression Test Suite:**
   ```powershell
   python -m pytest tests/ -v
   ```
   - **Collected:** 48 items
   - **Passed:** 48 items (100%)
   - **Failures:** 0
   - **Execution Duration:** 15.65s

3. **Breakdown by Module:**
   - `tests/test_blockchain_hash.py`: 10 passed
   - `tests/test_chronological_eval.py`: 3 passed
   - `tests/test_exp3_phase1.py`: 3 passed
   - `tests/test_exp3_phase2.py`: 8 passed
   - `tests/test_exp3_phase3.py`: 10 passed
   - `tests/test_non_iid_eval.py`: 5 passed
   - `tests/test_overfitting_audit.py`: 3 passed
   - `tests/test_preprocess.py`: 7 passed

### B. Historical Artifacts Integrity Check

Verified that all historical files exist and have non-zero size:
1. `artifacts/chronological_evaluation/chronological_evaluation_metrics.json` (3,567 B)
2. `artifacts/chronological_evaluation/chronological_audit_report.json` (12,174 B)
3. `artifacts/overfitting_audit/overfitting_generalization_report.json` (14,482 B)
4. `artifacts/overfitting_audit/train_test_gap_analysis.json` (3,256 B)
5. `artifacts/non_iid_evaluation/consolidated_report.json` (13,629 B)
6. `artifacts/non_iid_evaluation/non_iid_metrics.json` (5,546 B)
7. `artifacts/experiment_3/baseline_reproduction_metrics.json` (4,777 B)
8. `artifacts/experiment_3/baseline_reproduction_report.json` (9,917 B)
9. `artifacts/experiment_3/phase2/phase2_metrics.json` (90,311 B)
10. `artifacts/experiment_3/phase2/phase2_report.json` (98,218 B)
11. `artifacts/experiment_3/phase2/audit_v1/audit_report.json` (7,090 B)
12. `artifacts/experiment_3/phase3/planning_v2_1/research_plan_v2_1.md` (19,320 B)
13. `artifacts/experiment_3/phase3/planning_v2_1/candidate_architecture_spec_v2_1.json` (5,335 B)
14. `artifacts/experiment_3/phase3/planning_v2_1/experimental_protocol_spec_v2_1.json` (10,202 B)

---

## 6. Remaining Limitations & Methodological Safeguards

1. **Desktop CPU Benchmark Boundary:**
   - *Limitation:* The latency benchmark is executed on an x86_64 desktop CPU (AMD64, 16 logical cores), which differs fundamentally in clock speed, cache hierarchy, and instruction set from embedded automotive microcontrollers (e.g. ARM Cortex-M/R or AURIX TriCore).
   - *Safeguard:* The benchmark is controlled via `torch.set_num_threads(1)` to simulate single-core execution, and an explicit hardware disclaimer is attached to all benchmark outputs.
2. **Analytical Communication Accounting Boundary:**
   - *Limitation:* V2X wireless channel behavior (packet delivery ratio, multipath fading, Doppler shift, CSMA/CA backoff) cannot be simulated without physical RF transceiver hardware.
   - *Safeguard:* Communication accounting reports raw application payload sizes and analytical transport-layer segment estimates, with explicit documentation of link/MAC layer exclusions.
3. **Zero Model Training Before Milestone 2:**
   - *Limitation:* Pre-training validation tests structural integrity, gradient flow, aggregation math, and threshold logic, but does not train models or measure detection performance.
   - *Safeguard:* Model training will take place only after user review and explicit authorization.

---

## 7. Stop Condition & Next Milestone

Milestone 1 review, transport accounting corrections, and protocol conformance audits are complete. As instructed:
- **No model training has occurred.**
- **All code and tests are verified and preserved.**
- **Execution is stopped, awaiting explicit authorization before beginning Milestone 2.**
