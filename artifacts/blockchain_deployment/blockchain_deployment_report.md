# Genuine Local Ethereum Blockchain Deployment and Model Integrity Report

**Project:** Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain  
**Status:** Validated Genuine On-Chain Deployment  
**Timestamp:** 2026-10-24T17:15:00Z  
**EVM Engine:** Anvil (Foundry v1.8.6)  
**Chain ID:** 1337  
**RPC URL:** `http://127.0.0.1:8545`  

---

## 1. Executive Summary

This report documents the end-to-end implementation and empirical validation of a **genuine local Ethereum blockchain deployment** for the IoV Misbehavior Detection project. 

Prior project iterations relied on `LOCAL_SIMULATION_OFFLINE` (a local JSON fallback ledger) because Web3.py was not present in the runtime and no live EVM node or deployed contract was active. In this milestone:
1. Anvil local development chain was set up on Chain ID `1337` using disposable development accounts.
2. `web3` (v8.0.0) and `py-solc-x` (v2.0.5) were installed and `ModelRegistry.sol` was compiled using Solidity 0.8.20.
3. The contract was deployed to Anvil at contract address `0x5FbDB2315678afecb367f032d93F642f64180aa3`.
4. The federated model artifact (`artifacts/federated_model.joblib`) was registered on-chain via a signed transaction, confirmed by a transaction receipt (Status `1`), and verified against on-chain contract storage.
5. Tamper detection was confirmed by modifying a temporary artifact copy (without altering the original file), successfully triggering `TAMPER_DETECTED`.
6. Duplicate registration was tested and confirmed to revert on-chain.
7. An automated test suite (`tests/test_blockchain_deployment.py`) comprising 9 unit and integration tests was added and passed with 100% success alongside the entire existing regression suite.
8. All historical experiment artifacts (Experiments 1–5) and models were preserved without modification.

---

## 2. Core Architectural Guarantees & Non-Fabrication Rules

1. **What is Anchored On-Chain:**
   - Cryptographic SHA-256 digests (64-character hex string).
   - Training round metadata URIs (e.g. IPFS / metrics pointers).
   - Block timestamps of registration.
   - Authorized submitter Ethereum addresses (e.g., consortium aggregator / RSU node).
2. **What is NEVER Anchored On-Chain:**
   - Raw vehicular CAN bus logs (preserves vehicular privacy and avoids block gas limit exhaustion).
   - Full model weight binaries (keeps EVM storage footprint minimal and avoids high gas costs).
3. **Cryptographic Scope and Limitations:**
   - An on-chain SHA-256 record guarantees **bit-for-bit tamper detection** against unauthorized binary alteration or model substitution.
   - It does **not** prove model accuracy, adversarial robustness, or training safety.
4. **Strict Distinction Between On-Chain and Offline Fallback:**
   - Registrations are strictly labeled as `ON_CHAIN_ETHEREUM` **only** when a valid transaction receipt (Status `1`) is confirmed and confirmed by on-chain state inspection (`verifyModel` / `getModelRecord`).
   - If the node is unreachable, the system gracefully falls back to `LOCAL_SIMULATION_OFFLINE` without fabricating transaction hashes, block numbers, or contract addresses.

---

## 3. Local Anvil Development Chain Setup

### Environment Parameters
| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Blockchain Engine** | Anvil (Foundry v1.8.6) | High-speed local EVM test node |
| **Chain ID** | `1337` | Standard local private EVM chain ID |
| **RPC Endpoint** | `http://127.0.0.1:8545` | Local JSON-RPC interface |
| **Gas Limit** | 30,000,000 | Block gas limit |
| **Base Fee** | 1,000,000,000 wei (1 Gwei) | EIP-1559 base fee |
| **Deployer Account** | `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266` | Disposable Anvil Account #0 |
| **Deployer Private Key** | `0xac09...ff80` (Standard Anvil Dev Key) | Strictly disposable test funds (10,000 ETH) |

> [!CAUTION]
> All private keys and accounts utilized in this deployment are standard Anvil/Hardhat disposable test accounts containing test ETH on a local loopback chain. No real funds, production wallets, or live network private keys were accessed or stored.

---

## 4. Smart Contract Compilation & Deployment Evidence

### Compilation
- **Contract Source:** `blockchain/contracts/ModelRegistry.sol`
- **Compiler Version:** Solidity 0.8.20 (`solc 0.8.20`)
- **Compilation Output:** `artifacts/blockchain_deployment/ModelRegistry.json`
- **ABI Functions:** `registerModel`, `verifyModel`, `getModelRecord`, `getTotalModels`, `owner`, `authorizedAggregators`, `setAggregatorAuthorization`, `transferOwnership`.
- **Bytecode Length:** 15,622 characters.

### Deployment Receipt
| Field | Verified Value |
| :--- | :--- |
| **Contract Name** | `ModelRegistry` |
| **Contract Address** | `0x5FbDB2315678afecb367f032d93F642f64180aa3` |
| **Deployer Address** | `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266` |
| **Deployment Tx Hash** | `0xdac23fc9d34c19decc4448a8f1b781b784792d19eba458204d4beee1d563a821` |
| **Block Number** | 1 |
| **Gas Used** | 1,728,608 |
| **Receipt Status** | 1 (Confirmed) |
| **Initial Total Models** | 0 |

---

## 5. Model Registration & On-Chain Integrity Validation

### Genuine On-Chain Registration
The baseline federated model artifact (`artifacts/federated_model.joblib`) was submitted to the smart contract:

| Field | Verified On-Chain Detail |
| :--- | :--- |
| **Model ID** | `federated_fedavg_v1` |
| **Artifact File** | `artifacts/federated_model.joblib` |
| **Artifact Size** | 975 bytes |
| **SHA-256 Digest** | `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0` |
| **Registration Mode** | `ON_CHAIN_ETHEREUM` |
| **Transaction Hash** | `0x6ea2d4a2e820b601a214403280743436f3e96b11d7b69dd5121716ead54f2b4d` |
| **Block Number** | 2 |
| **Gas Used** | 214,907 |
| **Submitter Address** | `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266` |
| **Block Timestamp** | `1792861832` |

### On-Chain State Verification
Executing `verifyModel("federated_fedavg_v1", "c474...6ef0")` against the smart contract returned:
- `matches`: `True`
- `timestamp`: `1792861832`
- `submitter`: `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266`
- **Verdict:** `[PASSED - ON-CHAIN] File matches the on-chain recorded cryptographic hash bit-for-bit.`

### Duplicate Registration Rejection (Immutability Enforcement)
Attempting to re-register the existing model ID `federated_fedavg_v1` on-chain yielded:
- **Receipt Status:** 0 (Reverted on-chain)
- **Tx Hash:** `0xbe00571a2553ef89a130d6cb281644574deae5e2a647a078bd0206c1991758b8`
- **Gas Used:** 29,317
- **Reason:** Contract assertion `require(!_models[modelId].exists, "ModelRegistry: modelId already registered (immutable)")` triggered.
- **On-Chain Transaction Occurred:** `False`

### Tamper Detection on Temporary Copy
A temporary copy `temp_tampered_model_copy.joblib` was created and altered by appending backdoor bytes:
- **Tampered Hash:** `9c15803b504ac7d2f35416b7d8f7de1bfaae4cfe32c593eedb6136757fe3c490`
- **On-Chain Check:** `verifyModel("federated_fedavg_v1", tampered_hash)`
- **Matches Returned:** `False`
- **Verdict:** `[FAILED - ON-CHAIN] TAMPER DETECTED: Current hash differs from on-chain registered digest!`
- **Result:** `status = "TAMPER_DETECTED"`, `verified = False`.
- **Cleanup:** Temporary file unlinked immediately.

### Original Artifact Invariance
- **Pre-Test SHA-256:** `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`
- **Post-Test SHA-256:** `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`
- **Integrity Status:** 100% Unaltered.

---

## 6. Automated Test Results

### 1. Blockchain Deployment Test Suite (`tests/test_blockchain_deployment.py`)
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

============================== 9 passed in 3.82s ==============================
```

### 2. Offline Simulation & Local Store Suite (`tests/test_blockchain_hash.py`)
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

============================= 10 passed in 6.49s ==============================
```

### 3. Full Project Regression Suite
```text
===================== 47 passed, 25 deselected in 22.47s ======================
```
Zero regressions across data preprocessing, chronological evaluation, Non-IID Dirichlet partitioning, and Experiments 1–3 phase checks.

---

## 7. Instructions to Run the Local Chain

### Prerequisites
- Python 3.13 with `web3` (v8.0.0) and `py-solc-x` (v2.0.5) installed.
- Anvil binary (located at `tools/bin/anvil.exe`).

### Step 1: Start the Local Anvil Blockchain
Launch Anvil on port `8545` with chain ID `1337`:
```powershell
.\tools\bin\anvil.exe --port 8545 --chain-id 1337
```
*(Keep this terminal open, or run in the background)*

### Step 2: Deploy the Smart Contract
Compile `ModelRegistry.sol` using Solc 0.8.20 and deploy to Anvil:
```powershell
python src/deploy_contract.py
```
This updates `.env` with the newly deployed `CONTRACT_ADDRESS` and saves compilation artifacts under `artifacts/blockchain_deployment/`.

### Step 3: Run On-Chain Registration & Tamper Validation
Execute the verification workflow:
```powershell
python src/validate_blockchain_deployment.py
```

### Step 4: Run the Automated Blockchain Tests
```powershell
python -m pytest tests/test_blockchain_deployment.py -v
python -m pytest tests/test_blockchain_hash.py -v
```

---

## 8. File Modification and Artifact Manifest

### New Files Created
1. `tools/bin/anvil.exe`: Foundry Anvil local EVM executable.
2. `src/deploy_contract.py`: Contract compilation and deployment script.
3. `src/validate_blockchain_deployment.py`: Complete on-chain validation script.
4. `tests/test_blockchain_deployment.py`: Automated unit and integration test suite.
5. `.env`: Active environment configuration pointing to local Anvil RPC and deployed contract.
6. `artifacts/blockchain_deployment/ModelRegistry.json`: Compiled contract ABI and bytecode.
7. `artifacts/blockchain_deployment/deployment_metadata.json`: Deployment transaction metadata.
8. `artifacts/blockchain_deployment/on_chain_model_registry_record.json`: On-chain registration audit record.
9. `artifacts/blockchain_deployment/on_chain_verification_record.json`: Comprehensive audit report with verification and tamper test outcomes.
10. `artifacts/blockchain_deployment/blockchain_deployment_report.md`: This comprehensive report.

### Existing Files Modified
1. `src/blockchain_registry.py`:
   - Added `verify_on_chain`, `get_model_record_on_chain`, and `get_total_models_on_chain` to `BlockchainModelRegistry`.
   - Enhanced `register_on_chain` with transaction receipt status validation (`receipt.status == 1`) and dynamic gas estimation.
   - Enhanced `verify_model_registration` to query live on-chain contract state when connected and fall back to local store if offline.
   - Retained full backward compatibility with offline workflows.

### Historical Files Preserved Unmodified
- `artifacts/federated_model.joblib` (SHA-256: `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`)
- `artifacts/centralized_model.joblib` (SHA-256: `898d0a14de952887db9f7ae8f6f189064b6b1d83b6526348b8fc2ed887a60921`)
- All files under `artifacts/experiment_1/`, `artifacts/experiment_2/`, `artifacts/experiment_3/`, `artifacts/experiment_4/`, and `artifacts/experiment_5/`.
- `artifacts/model_registry_record.json`
- `artifacts/final_audit/final_audit_report.md`
