# Comprehensive Blockchain Component Audit Report
## Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain

> **Document ID:** `BLOCKCHAIN-STATUS-REPORT-V1`  
> **Timestamp:** `2026-10-24T16:55:00+00:00`  
> **Repository Path:** `c:\Users\mohan\OneDrive\Desktop\Projects\iov_project`  
> **Audit Type:** READ-ONLY Architectural, Codebase, and Deployment Audit  
> **Audit Status:** Verified against actual source code, configuration files, environment dependencies, and artifact ledgers.  

---

## 1. Executive Summary & Core Verdict

A rigorous read-only inspection of the blockchain subsystem within the IoV project was conducted to determine the actual technical implementation status, distinguish implemented software modules from planned designs, and assess readiness for scientific publication.

### The Core Verdict:
The current blockchain component is a **dual-layer hybrid**:
1. **Operating / Measured Layer:** A **Local SHA-256 Cryptographic Hash Store & JSON Audit Ledger Simulation** (`LocalHashRecordStore` saving to `artifacts/model_registry_record.json`). In all historical experiments (Experiments 1–5), model hashes were stored strictly on local disk. Zero on-chain transactions have occurred.
2. **Designed / Code-Level Layer:** A **Syntactically Complete EVM Smart Contract (`ModelRegistry.sol`) with a Web3.py RPC client interface (`BlockchainModelRegistry`)**. The smart contract is written in Solidity `^0.8.20` and follows best architectural practices (zero raw CAN logs on-chain, zero model weights on-chain, storing only SHA-256 digests and submitter metadata). However, **it has never been compiled, deployed to an active blockchain node, or exercised with a funded wallet**.

---

## 2. Inventory of Blockchain Files & Components

The audit identified the following blockchain-related assets across the repository:

| Asset Category | File Path | Lines / Size | Technical Description |
| :--- | :--- | :---: | :--- |
| **Smart Contract** | `blockchain/contracts/ModelRegistry.sol` | 168 lines / 5.98 KB | Solidity `^0.8.20` contract for immutable model SHA-256 anchoring |
| **Python Interface** | `src/blockchain_registry.py` | 516 lines / 19.5 KB | Cryptographic hasher, local ledger store, and Web3 transaction client |
| **Configuration** | `src/config.py` (lines 33–34, 98–106) | — | RPC URL, contract address, private key, and file path resolvers |
| **Environment Template**| `.env.example` (lines 27–32) | 32 lines / 973 B | Sample template configuring RPC, Hardhat default key, and chain ID |
| **Unit Test Suite** | `tests/test_blockchain_hash.py` | 222 lines / 8.17 KB | 10 offline unit tests validating hashing, tamper detection, and offline mode |
| **Documentation** | `blockchain/README.md` | 71 lines / 3.16 KB | Architecture overview, security principles, and deployment guide |
| **Documentation** | `README.md` (lines 3, 35, 70, 198–213) | — | Architectural overview and CLI usage documentation |
| **Saved JSON Report** | `artifacts/blockchain_verification_report.json` | 55 lines / 2.99 KB | Verification pipeline output labeled `LOCAL_SIMULATION_OFFLINE` |
| **Saved JSON Ledger** | `artifacts/model_registry_record.json` | 32 lines / 1.44 KB | Offline JSON ledger recording model IDs, file paths, and SHA-256 digests |
| **Dependencies** | `requirements.txt` (line 12) | — | Declares `web3>=6.15.0` (Note: not installed in active environment) |

---

## 3. Detailed Component Architecture Analysis

### 3.1 Solidity Smart Contract: `ModelRegistry.sol`
- **Compiler Version:** `pragma solidity ^0.8.20;`
- **State Architecture:**
  - `struct ModelRecord`: Stores `modelId`, `modelHash` (string SHA-256 hex digest), `metadataURI`, block `timestamp`, `submitter` address, and boolean `exists`.
  - `mapping(string => ModelRecord) private _models`: Primary hash storage.
  - `string[] private _modelIds`: Array for enumeration of registered models.
  - `mapping(address => bool) public authorizedAggregators`: Role-based access control for consortium nodes.
- **Key Functions:**
  - `registerModel(string modelId, string modelHash, string metadataURI)`: Validates that `bytes(modelHash).length == 64` and that `modelId` has not been registered previously (`require(!_models[modelId].exists)`), enforcing append-only immutability.
  - `verifyModel(string modelId, string modelHash)`: Read-only `view` function performing `keccak256(bytes(record.modelHash)) == keccak256(bytes(modelHash))`.
  - `getModelRecord(string modelId)`: View function retrieving complete audit provenance.
  - `setAggregatorAuthorization(address aggregator, bool authorized)`: Owner-restricted access control.
- **Architectural Soundness:** Excellent. The contract adheres strictly to vehicular edge constraints: neither high-frequency raw CAN frames nor multi-kilobyte model parameter weights are stored on-chain, preventing prohibitive gas costs.

### 3.2 Python Web3 Client & Local Simulation: `src/blockchain_registry.py`
The module is divided into three distinct functional tiers:
1. **Cryptographic Hasher (`compute_file_sha256`, `verify_artifact_integrity`):**
   - Implements streaming SHA-256 hashing in 64 KB binary chunks (`hashlib.sha256()`).
   - Bit-level tamper detection: modifying even a single byte alters the digest and triggers immediate failure.
2. **Offline JSON Ledger (`LocalHashRecordStore`):**
   - Maintains an offline JSON ledger at `artifacts/model_registry_record.json`.
   - Records: `model_id`, absolute `artifact_path`, `sha256_hash`, `submitter`, `timestamp_utc`, `"registry_mode": "LOCAL_SIMULATION_OFFLINE"`, and `"on_chain_transaction_occurred": false`.
3. **Web3 RPC Client (`BlockchainModelRegistry`):**
   - Contains a minimal JSON ABI covering `registerModel`, `verifyModel`, and `getModelRecord`.
   - Handles connection detection (`is_connected()`), transaction construction, nonce lookup, gas estimation, private key transaction signing, and receipt polling (`wait_for_transaction_receipt`).
   - **Graceful Fallback:** When `is_connected()` is `False`, the client does not crash; it logs a warning and marks the transaction as `LOCAL_SIMULATION_OFFLINE` with `tx_hash = None`.

---

## 4. Search for Frameworks, RPC Nodes, and Wallets

| Investigation Item | Search Finding | Exact Inspection Result |
| :--- | :---: | :--- |
| **Solidity Contract** | **FOUND** | `blockchain/contracts/ModelRegistry.sol` exists and is syntactically complete. |
| **Web3 Python Library** | **DECLARED / NOT INSTALLED** | Listed in `requirements.txt`, but running `import web3` fails with `ModuleNotFoundError: No module named 'web3'`. |
| **Ethers.js / Web3.js** | **NOT FOUND** | No JavaScript/TypeScript Web3 libraries are present in the repository. |
| **Hardhat Tooling** | **NOT FOUND** | No `hardhat.config.js/ts`, `package.json`, or Hardhat deployment scripts exist. |
| **Foundry Tooling** | **NOT FOUND** | No `foundry.toml`, `forge` scripts, or `lib/` submodules exist. |
| **Truffle Tooling** | **NOT FOUND** | No `truffle-config.js` exists. |
| **Hyperledger Fabric** | **NOT FOUND** | No chaincode (Go/Java/Node), connection profiles, or cryptogen configs exist. |
| **Active RPC Endpoint** | **INACTIVE** | Config points to default `http://127.0.0.1:8545`, but no Ethereum/Anvil node is running. |
| **Active `.env` File** | **NOT FOUND** | Only `.env.example` exists. No live `.env` file exists in the workspace. |
| **Wallet / Private Keys** | **SAMPLE TEMPLATE ONLY** | `.env.example` contains the well-known public test key for Hardhat Account #0 (`0xac09...ff80`). No real funded wallets or private keys exist. |
| **Transaction Hashes / Receipts**| **NONE** | All saved records in `artifacts/` have `tx_hash: null`, `block_number: null`, `on_chain_transaction_occurred: false`. |

---

## 5. End-to-End Execution Trace

### 5.1 What Happens When a Federated Model is Registered
When invoking `register_model_artifact(filepath, model_id, submitter)`:
```mermaid
sequenceDiagram
    participant Caller as Pipeline / CLI
    participant Hasher as compute_file_sha256()
    participant Store as LocalHashRecordStore
    participant Client as BlockchainModelRegistry
    participant Node as EVM RPC Node (127.0.0.1:8545)

    Caller->>Hasher: Stream artifact in 64 KB chunks
    Hasher-->>Caller: Returns 64-char SHA-256 digest
    Caller->>Store: record_hash(model_id, sha256)
    Store->>Store: Write entry to artifacts/model_registry_record.json
    Store-->>Caller: Stored (mode="LOCAL_SIMULATION_OFFLINE")
    Caller->>Client: Check is_connected()
    Client->>Node: HTTP RPC ping (web3.is_connected())
    Node-->>Client: Connection Refused / Web3 not installed
    Client-->>Caller: is_connected() = False
    Caller->>Caller: Set on_chain_transaction_occurred = False, tx_hash = null
    Caller-->>Caller: Return registration dictionary
```
1. `compute_file_sha256()` streams the artifact file from disk (e.g., `artifacts/federated_model.joblib`), producing its 64-character hex digest (`c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`).
2. `LocalHashRecordStore.record_hash()` saves the metadata entry into `artifacts/model_registry_record.json`.
3. `BlockchainModelRegistry.is_connected()` checks for an active EVM node.
4. Because `web3` is not installed in the environment and no local node is running on port 8545, it returns `False`.
5. The function explicitly records `"registry_mode": "LOCAL_SIMULATION_OFFLINE"`, `"on_chain_transaction_occurred": false`, `"contract_address": null`, and `"tx_hash": null`.
6. **Verdict:** Model hashes are written **strictly to local files**; no blockchain network receives the digest.

### 5.2 What Happens When a Model is Verified
When invoking `verify_model_registration(filepath, model_id)`:
1. Queries `LocalHashRecordStore.get_record(model_id)` to retrieve the expected hash from `artifacts/model_registry_record.json`.
2. Reads the candidate file on disk and recomputes its current SHA-256 digest.
3. Performs a constant-time string comparison:
   - If hashes match: Returns `status: "VERIFIED"`, `verified: True`.
   - If hashes differ: Returns `status: "TAMPER_DETECTED"`, `verified: False`.
4. Writes audit results to `artifacts/blockchain_verification_report.json`.

---

## 6. Implementation Status Matrix: Implemented vs. Missing

| Layer / Feature | Implemented Status | Verification Evidence |
| :--- | :---: | :--- |
| **Deterministic SHA-256 Hashing** | **FULLY IMPLEMENTED** | Verified in `compute_file_sha256()`; tested in 10/10 unit tests in `test_blockchain_hash.py`. |
| **Bit-Level Tamper Detection** | **FULLY IMPLEMENTED** | Modifying a single byte triggers `TAMPER_DETECTED` with 100% reliability. |
| **Local Audit Ledger** | **FULLY IMPLEMENTED** | `artifacts/model_registry_record.json` tracks model IDs, file paths, and timestamps. |
| **Solidity Smart Contract** | **WRITTEN / NOT COMPILED** | `blockchain/contracts/ModelRegistry.sol` is syntactically complete, but has no compiled ABI/bytecode artifacts. |
| **Web3 Transaction Builder** | **WRITTEN / NOT ACTIVE** | Python transaction signing and RPC logic exist in `src/blockchain_registry.py`, but cannot execute without `web3` and a live node. |
| **EVM Local Devnet** | **MISSING** | No Hardhat node, Ganache, or Anvil process configured or running. |
| **Smart Contract Deployment** | **MISSING** | No deployment transaction has ever been submitted. `contract_address` is empty. |
| **Consortium Access Control** | **DESIGNED / UNTESTED** | Role-based modifier `onlyAuthorized` exists in Solidity, but has never been exercised on-chain. |
| **Gas Profiling & Cost Analysis** | **MISSING** | No on-chain transaction receipts exist; gas usage has not been benchmarked. |

---

## 7. Minimum Step-by-Step Roadmap for Genuine Blockchain Integration

To transition the blockchain subsystem from a local cryptographic simulation to a genuine, working blockchain integration without modifying existing experimental machine learning results, follow these minimum steps:

### Step 1: Install Python Web3 Dependency
Install `web3` in the virtual environment:
```bash
pip install web3
```

### Step 2: Set Up Local Development Node (Anvil or Hardhat)
Initialize a lightweight local EVM node:
- **Option A (Foundry Anvil - Recommended for speed and zero config):**
  ```bash
  anvil --port 8545 --chain-id 1337
  ```
- **Option B (Hardhat):**
  ```bash
  npm install --save-dev hardhat @nomicfoundation/hardhat-toolbox
  npx hardhat node
  ```

### Step 3: Compile and Deploy `ModelRegistry.sol`
Create a minimal deployment script (e.g., using Python Web3 `eth.contract().constructor().transact()` or Hardhat Ignition):
```python
# Deployment via Python Web3
compiled_sol = solcx.compile_files(["blockchain/contracts/ModelRegistry.sol"])
# Deploy contract to http://127.0.0.1:8545 using local devnet Account #0
```
Capture the resulting deployed contract address (e.g., `0x5FbDB2315678afecb367f032d93F642f64180aa3`).

### Step 4: Configure Active `.env` File
Create `.env` from `.env.example`:
```env
BLOCKCHAIN_RPC_URL=http://127.0.0.1:8545
CONTRACT_ADDRESS=<Deployed_Contract_Address>
WALLET_PRIVATE_KEY=0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80
CHAIN_ID=1337
```

### Step 5: Execute On-Chain Anchoring Pipeline
Run the registry pipeline with the active node:
```bash
python src/blockchain_registry.py --run-pipeline
```
This will:
1. Connect to the local node (`web3.is_connected() == True`).
2. Broadcast a signed `registerModel` transaction to the EVM node.
3. Await the transaction receipt and record genuine `tx_hash`, `block_number`, and `gas_used` in `artifacts/blockchain_verification_report.json`.

---

## 8. Guidance for Research Paper Writing

When discussing the blockchain component in the research publication:

1. **What to Claim (Defensible & Accurate):**
   - The framework implements an **immutable cryptographic model integrity verification architecture**.
   - Model artifacts are audited using deterministic SHA-256 streaming digests that detect single-bit binary corruption or adversarial weight tampering.
   - The design guarantees that **zero raw vehicular CAN bus logs and zero model weights are stored on-chain**, preserving passenger privacy and avoiding blockchain storage bloat.
   - An EVM-compatible smart contract (`ModelRegistry.sol`) is architected with role-based consortium access control to anchor model digests.

2. **What NOT to Claim (Overstated / Unsupported):**
   - **Do NOT claim a "live deployed blockchain network" or "decentralized P2P consensus execution":** The experimental results were produced using the local simulation ledger.
   - **Do NOT claim measured transaction gas fees or on-chain throughput:** Gas profiling has not been measured on-chain.
   - **Explicitly describe the prototype as evaluated via a local cryptographic integrity simulation with an accompanying EVM smart contract design.**
