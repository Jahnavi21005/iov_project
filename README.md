# Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain

A modular, privacy-first machine learning framework designed for the **Internet of Vehicles (IoV)**. This system detects Controller Area Network (CAN bus) intrusions and vehicular misbehavior using **Federated Learning (FL)** to keep raw vehicle telemetry decentralized, paired with an **EVM-compatible Blockchain Model Registry** for immutable cryptographic integrity auditing.

---

## 1. System Architecture

```text
       +-------------------------------------------------------------+
       |               Simulated Vehicular Network (IoV)            |
       |                                                             |
       |  [Vehicle 1 (OBU)]       [Vehicle 2 (OBU)]       [Vehicle 3 (OBU)]  |
       |   CAN Bus Telemetry       CAN Bus Telemetry       CAN Bus Telemetry |
       |          |                       |                       |          |
       |    Local Training          Local Training          Local Training   |
       |          |                       |                       |          |
       +----------|-----------------------|-----------------------|----------+
                  | (Weights only: coef, intercept)               |
                  +-----------------------+-----------------------+
                                          |
                                          v
                      +---------------------------------------+
                      |    Federated Aggregator (Server / RSU)|
                      |         FedAvg Parameter Fusion        |
                      +---------------------------------------+
                                          |
                           Global Aggregated Model Artifact
                           (federated_model.joblib)
                                          |
                      +-------------------+-------------------+
                      |                                       |
                      v                                       v
        +---------------------------+           +---------------------------+
        |  Centralized Test Server  |           |   Blockchain Devnet       |
        |  Held-out Test Evaluation |           |   ModelRegistry.sol       |
        |  Accuracy / F1 / ROC-AUC  |           |   SHA-256 Immutability    |
        +---------------------------+           +---------------------------+
```

### Core Security & Privacy Principles
1. **Raw CAN Telemetry Remains Local:** Raw vehicle sensor signals and CAN messages never leave vehicular On-Board Units (OBUs). Only model parameter updates are transmitted to the aggregator.
2. **Zero Raw Data On-Chain:** Public or consortium ledgers must never store high-frequency vehicle telemetry or large model weight files. The `ModelRegistry.sol` smart contract exclusively stores 64-character SHA-256 cryptographic digests, timestamps, and validator addresses.
3. **Tamper Auditing:** Any modification to a deployed model artifact is instantly caught by SHA-256 digest verification before deployment to roadside units (RSUs) or vehicles.

---

## 2. Project Directory Structure

```text
iov-project/
├── data/
│   ├── raw/                      # User-provided CAN intrusion CSVs
│   │   └── .gitkeep
│   └── processed/                # Normalized train/test sets and fitted pipeline
│       ├── clients/              # Private client training partitions
│       └── .gitkeep
├── notebooks/                    # Exploratory data analysis notebooks
│   └── README.md
├── src/                          # Modular Python source code
│   ├── __init__.py
│   ├── config.py                 # Paths, hyperparameters, and environment variables
│   ├── data_audit.py             # Schema inspection, missing values, leakage checks
│   ├── preprocess.py             # Leak-free scikit-learn preprocessing & splitting
│   ├── centralized_train.py      # Baseline binary classifier (RandomForest)
│   ├── partition_clients.py      # IID/Non-IID partitioning across simulated vehicles
│   ├── fl_client.py              # Vehicular FL client (Flower / SGDClassifier)
│   ├── fl_server.py              # FedAvg aggregator & standalone simulation runner
│   ├── evaluate.py               # Fair side-by-side evaluation on held-out test data
│   ├── blockchain_registry.py    # SHA-256 hasher, integrity verifier & Web3 client
│   └── utils.py                  # Reusable logging, metric saving, and serialization
├── blockchain/
│   ├── contracts/
│   │   └── ModelRegistry.sol     # Solidity smart contract for model digest anchoring
│   └── README.md                 # Contract deployment and devnet setup instructions
├── artifacts/                    # Trained models, metrics JSON, and audit reports
│   └── .gitkeep
├── tests/                        # Automated unit and integration tests (pytest)
│   ├── __init__.py
│   ├── test_preprocess.py        # Preprocessing, leakage prevention & synthetic CAN test
│   └── test_blockchain_hash.py   # Deterministic hashing & tamper detection tests
├── requirements.txt              # Production and development dependencies
├── .gitignore                    # Git rules excluding datasets, venvs, and model files
├── .env.example                  # Environment configuration template
└── README.md                     # Comprehensive project guide
```

---

## 3. Prerequisites & Windows Setup

### Step 1: Python Environment
Ensure Python 3.10+ (tested on Python 3.10 through 3.13) is installed.

```powershell
# Open PowerShell in the project directory
cd c:\Users\mohan\OneDrive\Desktop\Projects\iov_project

# Create a virtual environment (optional but recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install project dependencies
pip install -r requirements.txt
```

---

## 4. Dataset Placement & Inspection

The candidate benchmark is the **Car-Hacking CAN Intrusion Dataset** (HCRL / Korea University), which includes attack scenarios such as DoS, Fuzzy, Gear spoofing, and RPM spoofing.

1. **Place raw CSV files:**
   Place one or more uncompressed CSV files into `data/raw/`:
   ```text
   data/raw/DoS_dataset.csv
   data/raw/Fuzzy_dataset.csv
   ```
2. **Inspect & Audit Data:**
   Run the automated audit tool to check columns, row counts, missing values, duplicate records, class distribution, and data leakage risks:
   ```powershell
   python src/data_audit.py
   ```
   *Report will be printed to console and saved in `artifacts/data_audit_report.json`.*

---

## 5. End-to-End Workflow Commands

### Step 1: Preprocess Dataset
Loads raw CAN logs, normalizes hex bytes, removes raw timestamps (preventing temporal data leakage), stratifies train/test splits, and fits the preprocessing pipeline strictly on the training partition:
```powershell
python src/preprocess.py
```
*Outputs: `data/processed/train_data.npz`, `test_data.npz`, and `pipeline.joblib`.*

### Step 2: Train Centralized Baseline Models
Trains the centralized baseline classifiers on the preprocessed training set (720,000 samples) and evaluates on the held-out test set (180,000 samples):
```powershell
# Train both Random Forest and controlled SGDClassifier baselines
python src/centralized_train.py --model-type all
```
*Outputs: `artifacts/centralized_model.joblib`, `centralized_sgd_model.joblib`, and corresponding metrics JSON.*

### Step 3: Partition Data for Simulated Vehicle Clients
Partitions the 720,000 training records into 3 independent client partitions (240,000 samples each) representing vehicular On-Board Units (OBUs):
```powershell
python src/partition_clients.py --num-clients 3
```
*Outputs: `data/processed/clients/client_0_train.npz`, `client_1_train.npz`, `client_2_train.npz`, and `partition_summary.json`.*

### Step 4: Run Federated Learning (FedAvg)

#### Option A: Standalone In-Process Simulation (Recommended for Windows)
Executes exact Federated Averaging (FedAvg) across the 3 client partitions, evaluates convergence round-by-round, and exports the global model:
```powershell
python src/fl_server.py --simulation
```
*Outputs: `artifacts/federated_model.joblib` and `artifacts/federated_metrics.json`.*

#### Option B: Networked Flower Mode
To run over real gRPC sockets with Flower, open separate terminals:
```powershell
# Terminal 1: Start Server
python src/fl_server.py --networked

# Terminal 2: Start Client 0
python src/fl_client.py --client-id 0

# Terminal 3: Start Client 1
python src/fl_client.py --client-id 1

# Terminal 4: Start Client 2
python src/fl_client.py --client-id 2
```

### Step 5: Unified Benchmark Evaluation
Evaluates all three models on the identical, untouched 180,000-sample test set:
```powershell
python src/evaluate.py
```

#### Real Benchmark Results (Held-Out Test Set: 180,000 Records)
| Metric | Centralized RF | Centralized SGD | Federated SGD (FedAvg) |
| :--- | :--- | :--- | :--- |
| **Accuracy** | **100.00%** | 93.58% | 93.55% |
| **Precision** | **100.00%** | 95.08% | 96.38% |
| **Recall** | **99.99%** | 51.50% | 50.44% |
| **F1-Score** | **99.99%** | 66.81% | 66.22% |
| **ROC-AUC** | **1.0000** | 0.8325 | 0.8129 |
| **Training Time** | 10.56s | 1.37s | 1.31s (3 rounds) |

*Key Findings:*
1. **FL vs. Centralized Equivalence:** Federated SGD achieves 66.22% F1-score, remarkably close to Centralized SGD (66.81%), proving that FedAvg effectively aggregates decentralized parameters without transmitting private vehicle records.
2. **Linear vs. Non-Linear Modeling:** Random Forest achieves near-perfect classification because CAN intrusions involve non-linear logical byte patterns that decision trees segment cleanly, whereas linear models ($w^T x + b$) cannot represent exclusive byte boundaries.
3. **Generalization Caution:** In vehicular CAN networks, periodic broadcasting creates repetitive message signatures. While 50.61% of test signatures are novel in our sample, true zero-day or cross-vehicle generalization cannot be claimed without physical testing across distinct vehicle makes.

### Step 6: Blockchain Model Integrity Anchoring & Verification

Calculates the deterministic SHA-256 cryptographic digest of trained model artifacts (`artifacts/federated_model.joblib` and `artifacts/centralized_model.joblib`), records them in an audit ledger, and submits transactions to `ModelRegistry.sol` if an Ethereum node is online. If offline, registrations are explicitly labeled as `LOCAL_SIMULATION_OFFLINE`.

```powershell
# 1. Run the complete automated registration and audit pipeline:
python src/blockchain_registry.py --run-pipeline

# 2. Register an individual model artifact:
python src/blockchain_registry.py --register artifacts/federated_model.joblib --model-id federated_fedavg_v1 --submitter OBU_Consortium_Aggregator_Node

# 3. Verify artifact integrity (confirms bit-level match and detects unauthorized tampering):
python src/blockchain_registry.py --verify artifacts/federated_model.joblib --model-id federated_fedavg_v1
```

*Outputs: `artifacts/blockchain_verification_report.json` and `artifacts/model_registry_record.json`.*

---

## 6. Running Automated Tests

Run the complete test suite (17 automated tests) using `pytest`. All tests execute deterministically offline without requiring an external Ethereum node or remote RPC service:

```powershell
python -m pytest tests/ -v
```

Execution output:
```text
tests/test_blockchain_hash.py::test_hash_consistency PASSED              [  5%]
tests/test_blockchain_hash.py::test_tamper_detection PASSED              [ 11%]
tests/test_blockchain_hash.py::test_missing_file_integrity_check PASSED  [ 17%]
tests/test_blockchain_hash.py::test_local_hash_record_store PASSED       [ 23%]
tests/test_blockchain_hash.py::test_verify_model_registration_success PASSED [ 29%]
tests/test_blockchain_hash.py::test_verify_model_registration_tampered PASSED [ 35%]
tests/test_blockchain_hash.py::test_verify_model_registration_unknown_model_id PASSED [ 41%]
tests/test_blockchain_hash.py::test_verify_model_registration_missing_candidate_file PASSED [ 47%]
tests/test_blockchain_hash.py::test_federated_model_artifact_verification_and_tampered_copy PASSED [ 52%]
tests/test_blockchain_hash.py::test_blockchain_offline_graceful_handling PASSED [ 58%]
tests/test_preprocess.py::test_parse_raw_can_row_variable_lengths PASSED [ 64%]
tests/test_preprocess.py::test_parse_normal_run_line PASSED              [ 70%]
tests/test_preprocess.py::test_label_encoding PASSED                     [ 76%]
tests/test_preprocess.py::test_hex_conversion PASSED                     [ 82%]
tests/test_preprocess.py::test_clean_can_dataframe_leakage_prevention PASSED [ 88%]
tests/test_duplicate_leakage_analysis PASSED                             [ 94%]
tests/test_preprocess.py::test_multi_scenario_preprocessing_execution PASSED [100%]

============================= 17 passed in 2.72s ==============================
```

---

## 7. Blockchain Setup, Deployment & Integrity Verification

### 7.1 Smart Contract: `ModelRegistry.sol`
The smart contract located in `blockchain/contracts/ModelRegistry.sol` provides an on-chain registry for vehicular federated models:
- `registerModel(string modelId, string modelHash, string metadataURI)`: Anchors the model's SHA-256 digest, recording `block.timestamp` and `msg.sender` as the authorized submitter. Prevents duplicate registration of the same ID unless submitted by the authorized contract owner.
- `verifyModel(string modelId, string modelHash)`: Compares a candidate hash against the stored hash and returns a boolean match flag along with registration metadata.
- `getModelRecord(string modelId)`: Retrieves stored hash, timestamp, submitter address, and metadata URI.

### 7.2 Running with a Live Ethereum Node
To deploy and register models to a live Ethereum development node:

1. **Launch a local node (Hardhat or Anvil):**
   ```bash
   npx hardhat node
   # or
   anvil
   ```
2. **Deploy `ModelRegistry.sol`:**
   Use Hardhat, Foundry, or Remix to deploy `blockchain/contracts/ModelRegistry.sol` to your local devnet.
3. **Configure `.env`:**
   ```env
   BLOCKCHAIN_RPC_URL=http://127.0.0.1:8545
   CHAIN_ID=31337
   CONTRACT_ADDRESS=0x5FbDB2315678afecb367f032d93F642f64180aa3
   WALLET_PRIVATE_KEY=0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80
   ```
4. **Execute Registration:**
   ```powershell
   python src/blockchain_registry.py --run-pipeline
   ```
   When connected, `BlockchainModelRegistry` sends a signed transaction, waits for the receipt, and records the real transaction hash, contract address, block number, and gas used.

### 7.3 Offline Simulation Mode (`LOCAL_SIMULATION_OFFLINE`)
If no EVM node is active at `BLOCKCHAIN_RPC_URL` (the default state in local development), the system automatically operates in **Offline Simulation Mode**:
- Registrations are stored in `artifacts/model_registry_record.json`.
- The audit report strictly labels `registry_mode: "LOCAL_SIMULATION_OFFLINE"`.
- `on_chain_transaction_occurred` is set to `false`.
- `tx_hash` and `contract_address` are set to `null` (no fabricated hashes or mock transaction receipts are generated).

---

## 8. Cryptographic Guarantees, Limitations & Disclaimers

> [!IMPORTANT]
> **What SHA-256 Hashing Does and Does Not Prove:**
> - **Tamper Detection (Guaranteed):** Cryptographic SHA-256 hashing guarantees bit-level detection of unauthorized binary modifications, file corruption, or backdoor weight replacement after the model is trained. Modifying even a single bit in a 10 MB weight artifact produces an entirely different 64-character hash.
> - **Model Quality & Accuracy (Not Proven):** A cryptographic hash does **NOT** prove that a model is accurate, generalizable, or safe to deploy. An adversary could train a completely dysfunctional or maliciously poisoned model and register its hash legitimately.
> - **Training Process Correctness (Not Proven):** The hash does not prove that client vehicles followed the FedAvg optimization rules, used unpoisoned local datasets, or maintained differential privacy during training.
> - **Verification vs. Attestation:** Hashing ensures **immutability and traceability**, not semantic safety. It must be paired with automated evaluation benchmarks (`src/evaluate.py`) and anomaly scoring before deploying models to vehicular ECUs or Roadside Units (RSUs).

### Additional Practical Limitations:
1. **Model Weight Inversion Risks:** Standard FedAvg aggregates weight updates without differential privacy. In future phases, Differential Privacy (DP-SGD) and Secure Multi-Party Computation (SMPC) will be introduced to protect individual vehicular telemetry against inference attacks.
2. **Dynamic Driving Scenarios:** The Car-Hacking dataset represents stationary or controlled vehicle states. Generalization across distinct vehicle manufacturers, CAN DBC databases, and physical microcontrollers requires hardware-in-the-loop (HIL) CAN testbeds.
