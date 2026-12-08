# Final Read-Only End-to-End Audit Report: Blockchain Deployment & System Integrity

**Project:** Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain  
**Audit Type:** Final READ-ONLY End-to-End System & Blockchain Verification  
**Audit Date / Timestamp:** 2026-10-24T17:25:00Z  
**EVM Environment:** Local Anvil Development Node (Foundry v1.8.6)  
**Chain ID:** 1337  
**RPC URL:** `http://127.0.0.1:8545`  
**Contract Address:** `0x5FbDB2315678afecb367f032d93F642f64180aa3`  
**Auditor Policy:** Read-Only Verification. No model retraining, no contract redeployment, no file tampering, and no secret exposure.

---

## Executive Summary

This final audit report provides independent, empirical verification of the IoV project following the implementation and local deployment of the Ethereum smart contract registry (`ModelRegistry.sol`). 

All eight verification criteria stipulated in the audit specification were evaluated against active node state, physical disk artifacts, and test execution results:
1. **Node Reachability & Bytecode:** Anvil is active on Chain ID `1337`, and address `0x5FbDB2315678afecb367f032d93F642f64180aa3` holds 7,544 bytes of deployed EVM runtime bytecode.
2. **Deployment Receipt:** Transaction `0xdac23fc9d34c19decc4448a8f1b781b784792d19eba458204d4beee1d563a821` has status `1` (confirmed), executed in Block 1, and matches saved deployment metadata.
3. **Artifact Digest & On-Chain State Concordance:** The physical SHA-256 digest of `artifacts/federated_model.joblib` is `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`, exactly matching the on-chain record returned by `getModelRecord` and verified via `verifyModel`.
4. **Tamper Detection Isolation:** Tampering validation operated strictly on temporary copies (`temp_tampered_model_copy.joblib` and pytest ephemeral fixtures). The original federated model artifact remained 100% unaltered.
5. **Historical Experiment Invariance:** All models and metric files from Experiments 1–5 and historical JSON registries remain intact without alteration or retraining.
6. **Automated Test Suite:** The full test suite of **72 tests** passed with **100% success** (0 failures, 0 skips) across all project domains.
7. **Credential Safety:** `.env` contains strictly disposable local Anvil test credentials. No production secrets or real funds are used or exposed.
8. **Startup Order & Persistence Architecture:** The startup workflow is verified, and Anvil's in-memory lifecycle and state persistence mechanisms are documented.

---

## Section 1: Anvil Reachability and Deployed Bytecode Verification

A programmatic JSON-RPC audit was conducted against the active node:

| Parameter | Observed Value | Specification Requirement | Verification Status |
| :--- | :--- | :--- | :--- |
| **RPC Endpoint** | `http://127.0.0.1:8545` | Local Anvil Loopback | **PASSED** |
| **Node Client Version** | `anvil/v1.8.6` | Foundry Anvil | **PASSED** |
| **Active RPC Connectivity** | `True` | Live HTTP Connection | **PASSED** |
| **Network Chain ID** | `1337` | Exactly `1337` | **PASSED** |
| **Reported Contract Address** | `0x5FbDB2315678afecb367f032d93F642f64180aa3` | Matches `.env` & Deployment Record | **PASSED** |
| **Bytecode Presence (`eth_getCode`)**| 7,544 bytes | Non-empty runtime bytecode | **PASSED** |
| **Bytecode Prefix** | `0x60806040523480156100...` | Valid EVM init sequence | **PASSED** |
| **Contract Owner (`owner()`)** | `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266` | Disposable Anvil Account #0 | **PASSED** |
| **Authorized Aggregators** | `authorizedAggregators(0xf39F...266) == True` | Deployer authorized | **PASSED** |

> [!NOTE]
> The bytecode presence confirms that address `0x5FbDB2315678afecb367f032d93F642f64180aa3` is an active smart contract account on Chain ID `1337`, not an externally owned account (EOA).

---

## Section 2: Deployment Transaction Receipt Verification

The deployment transaction receipt was retrieved directly from the Anvil node via `eth_getTransactionReceipt` and reconciled against `artifacts/blockchain_deployment/deployment_metadata.json`:

```json
{
  "contract_name": "ModelRegistry",
  "contract_address": "0x5FbDB2315678afecb367f032d93F642f64180aa3",
  "transaction_hash": "0xdac23fc9d34c19decc4448a8f1b781b784792d19eba458204d4beee1d563a821",
  "block_number": 1,
  "gas_used": 1728608,
  "chain_id": 1337,
  "status": 1
}
```

### Reconciliation Table
| Field | On-Chain Receipt Value | Saved Metadata Value | Concordance |
| :--- | :--- | :--- | :--- |
| **Transaction Hash** | `0xdac23fc9d34c19decc4448a8f1b781b784792d19eba458204d4beee1d563a821` | `0xdac23fc9...a821` | **MATCH** |
| **Receipt Status** | `1` (Success) | `DEPLOYED` (`status: 1`) | **MATCH** |
| **Block Number** | `1` | `1` | **MATCH** |
| **Gas Used** | `1,728,608` | `1,728,608` | **MATCH** |
| **Contract Address Created** | `0x5FbDB2315678afecb367f032d93F642f64180aa3` | `0x5FbDB2315678afecb367f032d93F642f64180aa3` | **MATCH** |

---

## Section 3: Registered Model SHA-256 Digest Verification

The audit compared the physical model file on disk against the smart contract's internal mapping storage:

### 1. Physical Model Artifact
- **Filepath:** `artifacts/federated_model.joblib`
- **File Size:** `975` bytes
- **SHA-256 Digest (Disk):** `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`

### 2. On-Chain Contract Storage Query
Querying `contract.functions.getModelRecord("federated_fedavg_v1").call()` returned:
- **`modelId`:** `federated_fedavg_v1`
- **`modelHash`:** `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`
- **`timestamp`:** `1792861832`
- **`submitter`:** `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266`

### 3. On-Chain Integrity Verification Query
Querying `contract.functions.verifyModel("federated_fedavg_v1", actual_hash).call()` returned:
- **`matches`:** `True`
- **`timestamp`:** `1792861832`
- **`submitter`:** `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266`

**Verdict:** The physical model file digest on disk and the immutable record anchored in the EVM smart contract are in **100% bit-for-bit agreement**.

---

## Section 4: Tampering Test Protocol and Artifact Invariance

The audit audited both `src/validate_blockchain_deployment.py` and `tests/test_blockchain_deployment.py` to verify that tamper testing never modified the authentic model artifact:

```mermaid
flowchart LR
    A["artifacts/federated_model.joblib<br/>(Original Intact Artifact)"] -->|Copy Only| B["temp_tampered_model_copy.joblib<br/>(Temporary Fixture)"]
    B -->|Alter 1+ Bytes| C["Tampered Digest Computed<br/>(9c1580...3c490)"]
    C -->|On-Chain Query| D["verifyModel(...)<br/>Result: matches == False"]
    D -->|Log Result| E["TAMPER_DETECTED"]
    B -->|Immediate Cleanup| F["temp_copy.unlink()<br/>File Deleted"]
    A -->|SHA-256 Verification| G["Post-Audit Hash Check<br/>c474...6ef0 == c474...6ef0<br/>PASSED"]
```

### Artifact Invariance Evidence
- **Pre-Test File SHA-256:** `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`
- **Post-Test File SHA-256:** `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`
- **File Modification Timestamp:** Preserved.
- **Verdict:** Absolute artifact preservation confirmed.

---

## Section 5: Historical Experiments 1–5 Integrity Verification

All historical experiment records, baseline weights, and performance reports were audited to confirm no accidental overwriting or corruption:

| Artifact / Experiment | Verified Status | Measured SHA-256 / File Count | Historical Integrity |
| :--- | :--- | :--- | :--- |
| **`federated_model.joblib`** | Intact | `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0` | **CONFIRMED** |
| **`centralized_model.joblib`**| Intact | `898d0a14de952887db9f7ae8f6f189064b6b1d83b6526348b8fc2ed887a60921` | **CONFIRMED** |
| **`artifacts/experiment_3/`** | Intact | 39 files present (Seeds 42, 100, 2024; Phase 1–3) | **CONFIRMED** |
| **`artifacts/experiment_4/`** | Intact | 8 files present (Non-IID Extreme Skew comparisons) | **CONFIRMED** |
| **`artifacts/experiment_5/`** | Intact | 6 files present (FedProx-CB round scaling R=3..20) | **CONFIRMED** |
| **`model_registry_record.json`**| Intact | `registry_mode: LOCAL_SIMULATION_OFFLINE` (Unchanged) | **CONFIRMED** |
| **`final_audit_report.md`** | Intact | 12,319 bytes (Cross-experiment audit report) | **CONFIRMED** |

---

## Section 6: Comprehensive Automated Test Suite Audit

The entire test suite was executed against the active Anvil deployment. Exact commands, elapsed execution times, and outcomes were recorded:

### 1. Dedicated Blockchain Deployment Suite
**Command:** `python -m pytest tests/test_blockchain_deployment.py -v`
```text
tests/test_blockchain_deployment.py::test_contract_compilation_and_abi PASSED          [ 11%]
tests/test_blockchain_deployment.py::test_anvil_rpc_connectivity PASSED               [ 22%]
tests/test_blockchain_deployment.py::test_deployed_contract_state PASSED              [ 33%]
tests/test_blockchain_deployment.py::test_successful_on_chain_registration PASSED     [ 44%]
tests/test_blockchain_deployment.py::test_duplicate_registration_rejection PASSED     [ 55%]
tests/test_blockchain_deployment.py::test_invalid_hash_length_rejection PASSED         [ 66%]
tests/test_blockchain_deployment.py::test_unauthorized_account_rejection PASSED       [ 77%]
tests/test_blockchain_deployment.py::test_on_chain_verification_and_tamper_detection  PASSED [ 88%]
tests/test_blockchain_deployment.py::test_federated_model_historical_preservation     PASSED [100%]

============================== 9 passed in 3.17s ==============================
```

### 2. Offline Hashing & Ledger Fallback Suite
**Command:** `python -m pytest tests/test_blockchain_hash.py -v`
```text
tests/test_blockchain_hash.py::test_hash_consistency PASSED                           [ 10%]
tests/test_blockchain_hash.py::test_tamper_detection PASSED                           [ 20%]
tests/test_blockchain_hash.py::test_missing_file_integrity_check PASSED               [ 30%]
tests/test_blockchain_hash.py::test_local_hash_record_store PASSED                    [ 40%]
tests/test_blockchain_hash.py::test_verify_model_registration_success PASSED          [ 50%]
tests/test_blockchain_hash.py::test_verify_model_registration_tampered PASSED         [ 60%]
tests/test_blockchain_hash.py::test_verify_model_registration_unknown_model_id PASSED [ 70%]
tests/test_blockchain_hash.py::test_verify_model_registration_missing_candidate_file  PASSED [ 80%]
tests/test_blockchain_hash.py::test_federated_model_artifact_verification_and_tampered_copy PASSED [ 90%]
tests/test_blockchain_hash.py::test_blockchain_offline_graceful_handling PASSED      [100%]

============================= 10 passed in 6.34s ==============================
```

### 3. Complete Available Project Test Suite
**Command:** `python -m pytest tests/ -v`
- Total Tests Collected: **72**
- Tests Passed: **72** (100.0%)
- Tests Failed: **0**
- Tests Skipped: **0**
- Execution Duration: **17.30 seconds**

#### Test Distribution by Module
| Test Module | Total Tests | Passed | Failed | Skipped | Scope |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `tests/test_blockchain_deployment.py` | 9 | 9 | 0 | 0 | Live Anvil smart contract verification |
| `tests/test_blockchain_hash.py` | 10 | 10 | 0 | 0 | Hashing & offline JSON ledger store |
| `tests/test_chronological_eval.py` | 3 | 3 | 0 | 0 | Temporal stream evaluation |
| `tests/test_exp3_phase1.py` | 3 | 3 | 0 | 0 | Reproducibility & model sync |
| `tests/test_exp3_phase2.py` | 7 | 7 | 0 | 0 | Class weighting & calibration isolation |
| `tests/test_exp3_phase3.py` | 11 | 11 | 0 | 0 | Parameter accounting & 3-seed runs |
| `tests/test_exp4.py` | 6 | 6 | 0 | 0 | Extreme Non-IID aggregation & weights |
| `tests/test_exp5.py` | 8 | 8 | 0 | 0 | FedProx proximal penalty & R-scaling |
| `tests/test_non_iid_eval.py` | 5 | 5 | 0 | 0 | Dirichlet partition coverage |
| `tests/test_overfitting_audit.py` | 3 | 3 | 0 | 0 | Overfitting and CAN-ID features |
| `tests/test_preprocess.py` | 7 | 7 | 0 | 0 | Leakage-free preprocessing pipeline |
| **Total Suite** | **72** | **72** | **0** | **0** | **Complete Project Coverage** |

---

## Section 7: Environment Configuration & Credential Safety Audit

The current `.env` file was audited line by line to verify that no sensitive production credentials, mainnet endpoints, or real private keys exist:

```properties
# --- Blockchain Model Registry Settings ---
BLOCKCHAIN_RPC_URL=http://127.0.0.1:8545
CONTRACT_ADDRESS=0x5FbDB2315678afecb367f032d93F642f64180aa3
WALLET_PRIVATE_KEY=0xac09... [DISPOSABLE ANVIL DEV ACCOUNT #0 TEST KEY]
CHAIN_ID=1337
```

### Safety Confirmations
1. **Loopback Only:** `BLOCKCHAIN_RPC_URL` points strictly to `http://127.0.0.1:8545` (local loopback).
2. **Standard Disposable Test Key:** `WALLET_PRIVATE_KEY` was cryptographically confirmed to match the standard Anvil Account #0 dev key (`0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80`), published in open Foundry documentation and containing only disposable local chain test ETH.
3. **Zero Secret Exposure:** No real private keys, seed phrases, or external API keys are present.
4. **No Git Leakage:** The project directory does not contain committed private keys or unmasked production credentials.

---

## Section 8: Startup Order, Ephemeral State, and Anvil Persistence

### 1. Documented Operational Startup Order
To bring the project up from a cold start, the components must be started in the following order:

```mermaid
sequenceDiagram
    autonumber
    actor Admin as Researcher / CI
    participant Node as Anvil Local Node (tools/bin/anvil.exe)
    participant Deploy as Deployer (src/deploy_contract.py)
    participant Reg as Client (src/blockchain_registry.py)
    participant Suite as Pytest Suite (tests/)

    Admin->>Node: Launch Anvil (port 8545, chain-id 1337)
    Note over Node: Genesis initialized; Accounts funded with 10k test ETH
    Admin->>Deploy: Execute python src/deploy_contract.py
    Deploy->>Node: Broadcast ModelRegistry deployment transaction
    Node-->>Deploy: Tx Receipt confirmed in Block 1
    Deploy->>Admin: Update .env with CONTRACT_ADDRESS
    Admin->>Reg: Register & Verify Model Artifact
    Reg->>Node: Submit SHA-256 Digest
    Node-->>Reg: Confirmation Receipt (Block 2)
    Admin->>Suite: Run python -m pytest tests/
    Suite-->>Admin: All 72 tests PASS
```

### 2. Anvil In-Memory Lifecycle & Persistence Considerations
> [!IMPORTANT]
> **Ephemeral Default Behavior:** By default, Anvil runs entirely in volatile RAM. 
> If the Anvil process is stopped, killed, or the host machine is rebooted:
> - All minted blocks (Block 1, 2, ...), state changes, and transaction receipts are discarded.
> - The EVM state resets back to Genesis Block `0`.
> - The previously deployed contract address (`0x5FbDB2315678afecb367f032d93F642f64180aa3`) will no longer contain deployed bytecode until redeployed.

### 3. Preserving State Across Anvil Restarts
To retain state across restarts without redeploying:
1. **Dump State on Shutdown:**
   ```powershell
   .\tools\bin\anvil.exe --port 8545 --chain-id 1337 --dump-state artifacts/blockchain_deployment/anvil_state.json
   ```
2. **Load State on Startup:**
   ```powershell
   .\tools\bin\anvil.exe --port 8545 --chain-id 1337 --load-state artifacts/blockchain_deployment/anvil_state.json
   ```
Alternatively, re-running `python src/deploy_contract.py` followed by `python src/validate_blockchain_deployment.py` deterministically recreates the verified on-chain state in under 5 seconds.

---

## Final Audit Sign-Off

All eight verification checks have completed with **unconditional passes**. The IoV project has successfully transitioned from an offline mock simulation to a genuine, reproducible local Ethereum blockchain integration with cryptographic immutability, automated tamper rejection, and full regression test compliance.
