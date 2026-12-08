# Complete Project Technology and Dataset Verification Audit

**Project:** Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain  
**Audit Date:** 2026-10-25  
**Auditor:** Independent Technical & Evidence-Based Audit Engine  
**Project Root:** `c:\Users\mohan\OneDrive\Desktop\Projects\iov_project`  
**Execution Environment:** Windows (PowerShell), Python 3.13.3, Foundry Anvil v1.8.6  
**Audit Protocol:** Strictly read-only empirical verification across source code, dataset files, serialized model artifacts, configuration settings, test files, and runtime execution logs. No training, deletion, or modification of existing project artifacts was performed.

---

## Verification Summary Table

| Component | Verified Finding | Evidence File/Path | Status |
|---|---|---|---|
| **Dataset Origin** | HCRL Car-Hacking CAN Intrusion Dataset (Korea University, Hacking and Countermeasure Research Lab: E. Seo, H. M. Song, H. K. Kim) | [data/raw/](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/data/raw/), [dataset_metadata.json](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/data/processed/dataset_metadata.json), [README.md](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/README.md#L30-L55) | **Verified** |
| **Raw Dataset Files** | 5 files: `DoS_dataset.csv`, `Fuzzy_dataset.csv`, `gear_dataset.csv`, `RPM_dataset.csv`, and `normal_run_data/normal_run_data.txt` totaling 17,558,346 raw CAN frames (945.8 MB) | [data/raw/](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/data/raw/), [data_audit.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/data_audit.py#L45-L120) | **Verified** |
| **Preprocessed Dataset** | 900,000 stratified sampled records: 720,000 train (87.46% normal, 12.54% attack) and 180,000 test (87.46% normal, 12.54% attack) | [train_data.npz](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/data/processed/train_data.npz), [test_data.npz](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/data/processed/test_data.npz), [dataset_metadata.json](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/data/processed/dataset_metadata.json#L65-L99) | **Verified** |
| **Input Features** | 10 canonical CAN bus features: `CAN_ID`, `DLC`, `DATA_0` to `DATA_7`. Sequential timestamps, attack labels, and scenario filenames strictly excluded | [preprocess.py:L42-L53](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/preprocess.py#L42-L53), [dataset_metadata.json:L69-L86](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/data/processed/dataset_metadata.json#L69-L86) | **Verified** |
| **Target Labels** | Binary classification: Class `0` (Normal Traffic, mapped from `'R'` / `'normal_run'`) vs Class `1` (Misbehavior / Attack, mapped from `'T'`) | [preprocess.py:L99-L105](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/preprocess.py#L99-L105), [config.py:L48](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/config.py#L48) | **Verified** |
| **Preprocessing Pipeline** | `SimpleImputer(strategy='constant', fill_value=0.0)` followed by `StandardScaler()`. Fitted exclusively on train data; test data strictly transformed | [preprocessing_pipeline.joblib](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/data/processed/preprocessing_pipeline.joblib), [preprocess.py:L30-L32](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/preprocess.py#L30-L32) | **Verified** |
| **Centralized Baseline 1** | `RandomForestClassifier(n_estimators=50, max_depth=None, class_weight='balanced', random_state=42)` | [centralized_model.joblib](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/centralized_model.joblib), [centralized_metrics.json](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/centralized_metrics.json#L1-L32) | **Verified** |
| **Centralized Baseline 2** | `SGDClassifier(loss='log_loss', penalty='l2', alpha=0.0001, max_iter=20, random_state=42)` | [centralized_sgd_model.joblib](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/centralized_sgd_model.joblib), [centralized_sgd_metrics.json](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/centralized_sgd_metrics.json#L1-L34) | **Verified** |
| **Active Federated Model** | Federated `SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-4)` aggregated via FedAvg across 3 simulated vehicular clients (3 rounds, 1 epoch/round) | [federated_model.joblib](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/federated_model.joblib), [fl_server.py:L160-L260](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/fl_server.py#L160-L260), [api.py:L67-L76](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/api.py#L67-L76) | **Verified** |
| **Research PyTorch Models** | `FedMLP` (10-64-32-1, ReLU, Dropout 0.1, 2,817 trainable parameters), Binary Focal Loss ($\alpha=0.75, \gamma=2.0$), CB-FedAvg, FedProx-CB ($\mu \in \{0.001, 0.01, 0.1\}$) in Exps 3–5 | [exp3_phase3.py:L100-L160](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py#L100-L160), [exp5_fedprox_scaling.py:L80-L130](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp5_fedprox_scaling.py#L80-L130) | **Verified** |
| **FL Framework & Architecture** | Flower (`flwr>=1.13.0`) networked server/client + standalone exact in-process simulation (`fl_server.py --simulation`). 3 horizontal client partitions (240k samples each) | [fl_server.py:L36-L44](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/fl_server.py#L36-L44), [fl_client.py:L89-L132](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/fl_client.py#L89-L132), [clients/](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/data/processed/clients/) | **Verified** |
| **Differential Privacy / Secure Aggregation** | Mathematical DP noise addition, secure multi-party computation (SMPC), and homomorphic encryption are **not implemented** in code; vehicular data privacy relies solely on keeping raw data on local storage and sharing only gradient/weight vectors | [fl_client.py:L6-L9](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/fl_client.py#L6-L9), [final_audit_report.md:L20](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/final_audit/final_audit_report.md#L20) | **Not Implemented** (Baseline parameter exchange only) |
| **Blockchain Platform** | Anvil (Foundry v1.8.6), local EVM development chain, Chain ID `1337`, Port `8545` | [config.py:L100-L103](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/config.py#L100-L103), [deployment_metadata.json:L10](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/blockchain_deployment/deployment_metadata.json#L10) | **Verified** |
| **Smart Contract** | `blockchain/contracts/ModelRegistry.sol` (Solidity 0.8.20, OpenZeppelin-style owner/authorization pattern, 7,544 bytes compiled bytecode) | [ModelRegistry.sol:L1-L168](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/blockchain/contracts/ModelRegistry.sol#L1-L168), [ModelRegistry.json](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/blockchain_deployment/ModelRegistry.json) | **Verified** |
| **Contract Address** | `0x5FbDB2315678afecb367f032d93F642f64180aa3` (Block 1 deployment tx: `dac23fc9d34c19decc4448a8f1b781b784792d19eba458204d4beee1d563a821`) | [.env:L26](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/.env#L26), [deployment_metadata.json:L4-L7](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/blockchain_deployment/deployment_metadata.json#L4-L7) | **Verified** |
| **On-Chain Data Storage** | Model ID (`string`), SHA-256 Digest (`string`), Metadata URI (`string`), Timestamp (`uint256`), Submitter Address (`address`). Raw vehicular data and binary model weights are **never** stored on-chain | [ModelRegistry.sol:L18-L25](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/blockchain/contracts/ModelRegistry.sol#L18-L25), [blockchain_registry.py:L110-L135](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/blockchain_registry.py#L110-L135) | **Verified** |
| **Hashing Algorithm** | Cryptographic SHA-256 streaming file digest (64-char hex string). Active model hash: `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0` | [blockchain_registry.py:L30-L50](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/blockchain_registry.py#L30-L50), [on_chain_verification_record.json:L10](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/blockchain_deployment/on_chain_verification_record.json#L10) | **Verified** |
| **Tamper Verification** | Tested via byte mutation on an ephemeral disk copy (`temp_tamper_demo_*.joblib`). On-chain contract reverts mismatch; original artifact hash is guaranteed 100% unaltered | [api.py:L371-L440](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/api.py#L371-L440), [blockchain_registry.py:L160-L210](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/blockchain_registry.py#L160-L210) | **Verified** |
| **Backend Framework** | FastAPI 0.115.x + Uvicorn with static mount for HTML/CSS/JS dashboard | [src/api.py:L44-L58](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/api.py#L44-L58), [requirements.txt:L19-L20](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/requirements.txt#L19-L20) | **Verified** |
| **Frontend Dashboard** | Vanilla HTML5, Vanilla CSS3 (dark theme glassmorphism, Outfit font), Vanilla JavaScript ES6 (no frontend build step required) | [dashboard/index.html](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/dashboard/index.html), [dashboard/styles.css](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/dashboard/styles.css), [dashboard/app.js](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/dashboard/app.js) | **Verified** |
| **Database Persistence** | No SQL/NoSQL database is used. Model hashes persist in Anvil memory (or on-disk state dumps) and JSON audit logs in `artifacts/` | [src/config.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/config.py), [artifacts/](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/artifacts/) | **Verified** |
| **Automated Test Suite** | 81 tests across 12 test files in `tests/`. With Anvil running: **81 passed, 0 failed, 0 skipped**. With Anvil stopped: **73 passed, 2 failed (HTTP 503 from Anvil-dependent API routes), 6 skipped** | [tests/](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/), [test_api.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_api.py), [test_blockchain_deployment.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_blockchain_deployment.py) | **Verified** |

---

## 1. Project Overview

The project titled **"Privacy-Preserving Misbehavior Detection in IoV Using Federated Learning and Blockchain"** is an academic research and demonstration platform designed to address in-vehicle network (CAN bus) intrusion detection. It combines:
1. **Decentralized Machine Learning:** Training intrusion detection classifiers across simulated vehicular On-Board Units (OBUs) without transmitting private vehicular telemetry to a central authority.
2. **Cryptographic Smart Contract Anchoring:** Registering SHA-256 cryptographic digests of trained federated model checkpoints to an Ethereum smart contract (`ModelRegistry.sol`) running on a local development blockchain (Anvil) to guarantee model immutability and non-repudiation.
3. **Interactive Demonstration System:** An end-to-end FastAPI backend and browser dashboard enabling real-time CAN frame classification, live on-chain contract querying, and dynamic tamper-resistance validation.

---

## 2. Verified Dataset Name and Source

* **Dataset Identity:** **HCRL Car-Hacking CAN Intrusion Dataset**
* **Institution & Lab:** Korea University, Hacking and Countermeasure Research Lab (HCRL)
* **Dataset Creators:** Eunbi Seo, Hyun Min Song, and Huy Kang Kim
* **Citation / Reference:**
  * Seo, E., Song, H. M., & Kim, H. K. (2018). *GIDS: GAN based Intrusion Detection System for in-vehicle network.* In Proceedings of the 16th Annual Conference on Privacy, Security and Trust (PST).
  * HCRL Project Repository: `https://ocslab.hksecurity.net/Datasets/car-hacking-dataset`
* **Vehicle Platform:** Hyundai YF Sonata CAN bus recorded via the OBD-II diagnostic port.
* **Storage Location:** Raw files reside in `c:\Users\mohan\OneDrive\Desktop\Projects\iov_project\data\raw\`.

---

## 3. Dataset File Names, Record Counts, and Class Distribution

### 3.1 Raw Dataset Inventory
Empirical file inspection across `data/raw/` reveals exactly 5 primary dataset files totaling 945.8 MB and 17,558,346 raw CAN frames:

| File Name | Format | File Size (Bytes) | Valid Rows | Normal Records | Attack Records | Attack % | Malformed Lines |
|---|---|---|---|---|---|---|---|
| `DoS_dataset.csv` | CSV | 190,058,708 | 3,665,771 | 3,078,250 | 587,521 | 16.03% | 0 |
| `Fuzzy_dataset.csv` | CSV | 198,520,767 | 3,838,860 | 3,347,013 | 491,847 | 12.81% | 0 (Variable DLC) |
| `gear_dataset.csv` | CSV | 230,320,414 | 4,443,142 | 3,845,890 | 597,252 | 13.44% | 0 |
| `RPM_dataset.csv` | CSV | 239,581,936 | 4,621,702 | 3,966,805 | 654,897 | 14.17% | 0 |
| `normal_run_data/normal_run_data.txt` | Formatted TXT | 87,371,776 | 988,871 | 988,871 | 0 | 0.00% | 1 (Line 988,872: truncated EOF line `Timestamp: 1479121941.287013`) |
| **Combined Raw Totals** | - | **945,853,591** | **17,558,346** | **15,226,829** | **2,331,517** | **13.28%** | **1** |

*Note:* `data/raw/normal_run_data.7z` (7,510,943 bytes) is the compressed archive from which `normal_run_data.txt` was extracted.

### 3.2 Sampling and Final Preprocessed Partitions
Due to memory constraints of training on 17.5M rows, `src/preprocess.py` executes **reproducible stratified reservoir sampling** (seed 42):
- **200,000 samples** drawn from each of the 4 attack CSVs (DoS, Fuzzy, Gear, RPM).
- **100,000 samples** drawn from `normal_run_data.txt`.
- **Total Sampled Records:** Exactly **900,000** records.

The 900,000 records are split using a stratified 80:20 ratio:
- **`data/processed/train_data.npz`:**
  * Sample count: **720,000**
  * Class 0 (Normal): **629,680** (87.4556%)
  * Class 1 (Attack): **90,320** (12.5444%)
- **`data/processed/test_data.npz`:**
  * Sample count: **180,000**
  * Class 0 (Normal): **157,420** (87.4556%)
  * Class 1 (Attack): **22,580** (12.5444%)

---

## 4. Input Features and Target Labels

### 4.1 Feature Columns
The dataset contains **10 canonical input features** (defined in [src/preprocess.py:L42-L53](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/preprocess.py#L42-L53)):

| Feature Index | Feature Name | Representation | Value Domain | Description |
|---|---|---|---|---|
| 0 | `CAN_ID` | Numeric Float | Standard: 0x000–0x7FF (0–2047)<br>Extended: up to 0x1FFFFFFF | CAN arbitration identifier parsed from hexadecimal string |
| 1 | `DLC` | Numeric Float | Integer 0 to 8 | Data Length Code representing payload byte count |
| 2 | `DATA_0` | Numeric Float | 0.0 to 255.0 (0x00 to 0xFF) | 1st payload data byte (0.0 if DLC < 1) |
| 3 | `DATA_1` | Numeric Float | 0.0 to 255.0 (0x00 to 0xFF) | 2nd payload data byte (0.0 if DLC < 2) |
| 4 | `DATA_2` | Numeric Float | 0.0 to 255.0 (0x00 to 0xFF) | 3rd payload data byte (0.0 if DLC < 3) |
| 5 | `DATA_3` | Numeric Float | 0.0 to 255.0 (0x00 to 0xFF) | 4th payload data byte (0.0 if DLC < 4) |
| 6 | `DATA_4` | Numeric Float | 0.0 to 255.0 (0x00 to 0xFF) | 5th payload data byte (0.0 if DLC < 5) |
| 7 | `DATA_5` | Numeric Float | 0.0 to 255.0 (0x00 to 0xFF) | 6th payload data byte (0.0 if DLC < 6) |
| 8 | `DATA_6` | Numeric Float | 0.0 to 255.0 (0x00 to 0xFF) | 7th payload data byte (0.0 if DLC < 7) |
| 9 | `DATA_7` | Numeric Float | 0.0 to 255.0 (0x00 to 0xFF) | 8th payload data byte (0.0 if DLC < 8) |

### 4.2 Target Column & Label Encoding
- **Raw Flag Column:** `Flag` (or last column in CSV).
- **Label Mapping:**
  * `'R'` (Raw CSV normal frame) $\rightarrow$ `0` (**Normal Traffic**)
  * `'normal_run'` (from `normal_run_data.txt`) $\rightarrow$ `0` (**Normal Traffic**)
  * `'T'` (Raw CSV attack frame) $\rightarrow$ `1` (**Misbehavior / Attack Detected**)

### 4.3 Attack Categories Present
1. **DoS Attack (`0x0000` Flooding):** High-frequency transmission of dominant CAN frames with ID 0x000 and data bytes `00 00 00 00 00 00 00 00`, designed to starve the bus arbitration mechanism.
2. **Fuzzy Attack (Random Injection):** Randomly generated CAN IDs (between 0x000 and 0x7FF) and random data bytes injected at high speed (every 0.5 ms).
3. **Gear Spoofing:** Injection of malicious messages targeting gear transmission arbitration IDs (e.g., 0x043F, 0x0440) to display false shift states.
4. **RPM Gauge Spoofing:** High-frequency spoofed engine telemetry messages (targeting ID 0x0316) causing gauge fluctuations.

---

## 5. Data Preprocessing

Implemented in [src/preprocess.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/preprocess.py):

1. **Hexadecimal Parsing:** Both hex-string CAN IDs (e.g., `'0316'`, `'0x140'`) and payload bytes (e.g., `'ff'`, `'6e'`) are converted to base-16 floating-point values via `parse_can_id_and_hex()`.
2. **Variable Row Alignment (DLC < 8 Padding):** Raw CAN logs contain variable column counts when DLC < 8 (common in `Fuzzy_dataset.csv`). The parser pads omitted payload bytes with zeros to guarantee a strictly aligned 12-column matrix: `[Timestamp, CAN_ID, DLC, DATA_0..DATA_7, Flag]`.
3. **Malformed Record Handling:** In `normal_run_data.txt`, line 988,872 contains an incomplete timestamp line without payload (`Timestamp: 1479121941.287013`). The parser captures this exception, discards the corrupt line, and logs it to `dataset_metadata.json` without halting.
4. **Data Leakage Prevention:**
   * **Timestamp Dropped:** Sequential raw timestamps are strictly removed from input features. CAN intrusion datasets have artificial time gaps during attack burst injections; leaving timestamps in features results in trivial temporal overfitting.
   * **Scenario Metadata Excluded:** Source file names (`DoS_dataset.csv`, etc.) and attack category names are completely removed from training features.
5. **Preprocessing Transformation Pipeline:**
   * Serialized in `data/processed/preprocessing_pipeline.joblib`.
   * Structure: `Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value=0.0)), ('scaler', StandardScaler())])`.
   * **Crucial Leakage Verification:** `pipeline.fit()` is executed **strictly on `X_train`**. `X_test` is transformed using the pre-fit training mean ($\mu$) and standard deviation ($\sigma$).

---

## 6. Machine Learning Algorithms and Model Configuration

The project implements two tiers of machine learning models:

### Tier 1: Scikit-Learn Centralized & Baseline Federated Models
1. **Centralized Random Forest (`centralized_model.joblib`, 2.18 MB):**
   * Class: `sklearn.ensemble.RandomForestClassifier`
   * Hyperparameters: `n_estimators=50`, `max_depth=None`, `class_weight='balanced'`, `random_state=42`, `n_jobs=-1`.
2. **Centralized SGD Linear Classifier (`centralized_sgd_model.joblib`, 1.16 KB):**
   * Class: `sklearn.linear_model.SGDClassifier`
   * Hyperparameters: `loss='log_loss'`, `penalty='l2'`, `alpha=0.0001`, `max_iter=20`, `random_state=42`.
3. **Federated SGD Linear Classifier (`federated_model.joblib`, 975 Bytes):**
   * Class: `sklearn.linear_model.SGDClassifier`
   * Hyperparameters: `loss='log_loss'`, `penalty='l2'`, `alpha=1e-4`, `warm_start=True`, `max_iter=1`.
   * Trainable parameters: 10 coefficients + 1 intercept scalar = **11 parameters**.
   * Final verified weights: `[[-0.755122, 0.748916, 0.221534, -0.058203, 0.153539, 1.710635, -0.193616, -1.609979, 0.215924, 0.135870]]`, intercept `[-3.182069]`.

### Tier 2: Deep Learning PyTorch Models (Experiments 3, 4, 5)
Implemented in [src/exp3_phase3.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp3_phase3.py) and [src/exp5_fedprox_scaling.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/exp5_fedprox_scaling.py):
* **Architecture (`FedMLP`):** Multi-Layer Perceptron:
  * Input layer: 10 features
  * Hidden layer 1: 64 units, ReLU activation, Dropout $p=0.10$
  * Hidden layer 2: 32 units, ReLU activation, Dropout $p=0.10$
  * Output layer: 1 unit (logit)
  * **Verified Parameter Count:** $(10 \times 64 + 64) + (64 \times 32 + 32) + (32 \times 1 + 1) = 704 + 2,080 + 33 =$ **2,817 trainable parameters** (11.27 KB FP32 payload).
  * *Discrepancy Note:* A theoretical count of 2,945 reported in earlier draft notes included batch normalization affine parameters that are not present in the finalized `FedMLP` architecture.
* **Loss Functions:**
  * Standard Binary Cross-Entropy (`BCEWithLogitsLoss`).
  * Binary Focal Loss: $\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$ with $\alpha = 0.75$ and $\gamma = 2.0$.

---

## 7. Centralized Training Workflow

Implemented in [src/centralized_train.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/centralized_train.py):
1. Loads `data/processed/train_data.npz` (720,000 samples) and `test_data.npz` (180,000 samples).
2. Casts arrays to `float64` for numerical stability.
3. Fits the configured classifier (`RandomForestClassifier` or `SGDClassifier`).
4. Evaluates on the held-out test partition using standard evaluation metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix.
5. Saves model checkpoints to `artifacts/centralized_model.joblib` and metrics to `artifacts/centralized_metrics.json`.

---

## 8. Federated Learning Architecture and Aggregation

### 8.1 Client Partitioning
Implemented in [src/partition_clients.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/partition_clients.py):
* Total clients: **3 simulated vehicular clients** (`NUM_CLIENTS=3`).
* Horizontal partition of 720,000 training samples into 3 equal slices of **240,000 samples each**:
  * `client_0_train.npz`: 240,000 samples (Class 0: 209,893, Class 1: 30,107)
  * `client_1_train.npz`: 240,000 samples (Class 0: 209,893, Class 1: 30,107)
  * `client_2_train.npz`: 240,000 samples (Class 0: 209,894, Class 1: 30,106)

### 8.2 Client Local Training
Implemented in [src/fl_client.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/fl_client.py):
* Model: `SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-4)`.
* Local epochs: 1 epoch per communication round (`FL_LOCAL_EPOCHS=1`).
* Local optimization: Executes `partial_fit()` with mini-batches across the private client partition.
* Privacy guarantee: Client CAN bus telemetry ($X_c, y_c$) never leaves the client process; only the weight arrays (`coef_`, `intercept_`) and sample count ($n_k$) are shared with the server.

### 8.3 Server Aggregation & FedAvg Implementation
Implemented in [src/fl_server.py:L142-L158](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/fl_server.py#L142-L158):
* Formula: Weighted sample average across $K$ clients:
  $$w^{t+1} = \sum_{k=1}^K \frac{n_k}{N} w_k^{t+1}, \quad b^{t+1} = \sum_{k=1}^K \frac{n_k}{N} b_k^{t+1}$$
* Mathematical verification: Because $n_0 = n_1 = n_2 = 240,000$, the sample weights are exactly $\frac{1}{3}, \frac{1}{3}, \frac{1}{3}$.
* Rounds: 3 communication rounds (`FL_ROUNDS=3`).
* Two execution modes:
  1. **Networked Flower Server:** Uses Flower's gRPC protocol (`VehicleFlowerClient` subclassing `fl.client.NumPyClient`).
  2. **In-Process Simulation Mode:** Runs via `python src/fl_server.py --simulation` directly loading client `.npz` files in memory to eliminate networking overhead during benchmarking.

### 8.4 Advanced Aggregation in Non-IID Experiments (Exps 3–5)
* **Sample-Weighted FedAvg:** Weights by total client samples $n_k$. Under extreme label skew ($\alpha=0.1$), clients with 0 attacks dominate the aggregation, causing attack recall collapse.
* **Class-Balanced FedAvg (`CB-FedAvg`):** Weights clients inversely by local class imbalance, giving equal representation to clients holding rare attack patterns.
* **FedProx-CB:** Adds a proximal penalty $\frac{\mu}{2} \|w - w_{\text{global}}\|^2$ to client loss to prevent local model drift under heterogeneous distributions.

---

## 9. Blockchain Platform and Smart Contract

### 9.1 Blockchain Engine & Network Parameters
* **Platform:** Anvil (Foundry v1.8.6 local Ethereum node)
* **Network Type:** Local standalone EVM development chain
* **RPC Endpoint:** `http://127.0.0.1:8545`
* **Chain ID:** `1337`
* **Block Gas Limit:** 30,000,000 gas
* **Default Deployer Account:** `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266` (Anvil disposable test account #0)

### 9.2 Smart Contract Architecture
* **Contract File:** [blockchain/contracts/ModelRegistry.sol](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/blockchain/contracts/ModelRegistry.sol)
* **Solidity Version:** `^0.8.20`
* **Compiler:** `py-solc-x` compiling Solidity `0.8.20`
* **Deployed Contract Address:** `0x5FbDB2315678afecb367f032d93F642f64180aa3`
* **Contract Owner:** `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266`
* **Bytecode Size:** 7,544 bytes compiled bytecode
* **Deployment Transaction:** Hash `dac23fc9d34c19decc4448a8f1b781b784792d19eba458204d4beee1d563a821` (Block 1, Gas used: 1,728,608).

### 9.3 Data Stored On-Chain
The smart contract defines the following struct:
```solidity
struct ModelRecord {
    string modelId;          // e.g. "federated_fedavg_v1"
    string modelHash;        // 64-character SHA-256 hex digest
    string metadataURI;      // Provenance URI / description
    uint256 timestamp;       // Block timestamp of registration
    address submitter;       // Address that submitted registration
    bool exists;             // Registration existence flag
}
```
**Critical Privacy & Storage Finding:**
No raw vehicular CAN bus logs, no test data, and no binary neural network weights are stored on the blockchain. Only cryptographic SHA-256 digests and model identification strings are anchored.

---

## 10. Model Hash Registration and Tamper Verification

### 10.1 Hashing Workflow
1. Implemented in [src/blockchain_registry.py:L30-L50](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/blockchain_registry.py#L30-L50).
2. Uses standard Python `hashlib.sha256()`.
3. Reads the binary file in 64 KB chunks (`chunk_size=65536`) to compute the 64-character lowercase hex digest.
4. **Verified Model Hash (`artifacts/federated_model.joblib`):**
   `c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0`

### 10.2 On-Chain Registration Workflow
1. Deployer invokes `registerModel(string modelId, string modelHash, string metadataURI)`.
2. Access control: Protected by `onlyAuthorized` modifier (only contract owner or consortium aggregators authorized by `setAggregatorAuthorization()`).
3. Immutability guarantee: `require(!_models[modelId].exists)` prevents overwriting or modifying an existing registered model ID. Attempting to register the same model ID reverts the transaction with status 0.
4. Confirmation on Anvil: Transaction `0x6ea2d4a2e820b601a214403280743436f3e96b11d7b69dd5121716ead54f2b4d` (Block 2, Gas used: 214,907).

### 10.3 Tamper Detection Workflow
Verified in [src/api.py:L371-L440](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/api.py#L371-L440) and [tests/test_blockchain_deployment.py:L190-L230](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/tests/test_blockchain_deployment.py#L190-L230):
1. **Safety Rule:** The test creates an ephemeral temporary file copy:
   `artifacts/blockchain_deployment/temp_tamper_demo_<uuid>.joblib`
2. **Byte Mutation:** Appends `b"\xde\xad\xbe\xef_MALICIOUS_BACKDOOR_INJECTION"` to the temporary copy.
3. **Digest Divergence:** The tampered copy computes to a divergent SHA-256 hash:
   `9c15803b504ac7d2f35416b7d8f7de1bfaae4cfe32c593eedb6136757fe3c490`
4. **Contract Verification:** The client calls `ModelRegistry.verifyModel("federated_fedavg_v1", tampered_hash)`.
5. **Contract Result:** Returns `(matches=False, timestamp=..., submitter=...)`.
6. **Cleanup:** Unlinks the temporary copy immediately in a `finally:` block.
7. **Integrity Confirmation:** Pre-test hash and post-test hash of `artifacts/federated_model.joblib` are verified to be identical (`unaltered=True`).

### 10.4 Node Restart Limitation
Because Anvil is an in-memory development node by default, stopping the node resets the blockchain state to block 0. When restarted without `--dump-state` / `--load-state`, the contract must be redeployed using `python src/deploy_contract.py`.

---

## 11. Backend and API

* **Framework:** FastAPI 0.115.x with Uvicorn server.
* **Entry-Point File:** [src/api.py](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/api.py).
* **Launch Command:** `python -m uvicorn src.api:app --host 127.0.0.1 --port 8000` or `python run_demo.py`.

### API Endpoints Specification

| Endpoint | HTTP Method | Input Schema | Response Format | Purpose |
|---|---|---|---|---|
| `GET /api/status` | GET | None | JSON object with `model_available`, `pipeline_available`, `model_sha256`, `blockchain` dict (`rpc_url`, `connected`, `chain_id`, `contract_address`, `total_models_on_chain`), `verification_ready` | Health check and subsystem readiness |
| `POST /api/predict` | POST | JSON `CANRecordInput`: `can_id` (string/int), `dlc` (0–8), `data_0` to `data_7` (string/int 0–255) | JSON `PredictResponse`: `prediction` (0/1), `prediction_label`, `is_attack`, `probabilities` (`normal`, `attack`), `confidence_pct`, `latency_ms`, `features_parsed` | Real-time CAN frame inference |
| `POST /api/blockchain/verify` | POST | None (inspects active model file on disk) | JSON: `verified` (bool), `status` (`VERIFIED_ON_CHAIN`), `model_id`, `physical_file_sha256`, `on_chain_sha256`, `contract_address`, `block_timestamp` | Direct on-chain verification of disk model artifact against smart contract |
| `POST /api/blockchain/tamper-test` | POST | None | JSON: `tamper_detected` (bool), `status` (`TAMPER_DETECTED`), `original_sha256`, `tampered_sha256`, `original_artifact_unmodified` (bool), `verdict` | Ephemeral copy byte tampering and on-chain mismatch verification |
| `GET /api/experiments` | GET | None | JSON: Consolidated metrics from Experiments 1–5 and verified dataset presets | Supplies benchmarks and dataset presets to the dashboard |
| `GET /dashboard/` | GET | None | HTML / Static web assets | Interactive browser UI |
| `GET /` | GET | None | HTTP 307 Redirect | Redirects to `/dashboard/` |

---

## 12. Frontend and Dashboard

* **Location:** `dashboard/` directory.
* **Technology Stack:** Pure Vanilla HTML5, Vanilla CSS3 (custom CSS variables, responsive CSS grid, glassmorphism card design, dark mode palette), Vanilla JavaScript ES6 (Fetch API, DOM manipulation). No Node.js build tools, Webpack, or Tailwind dependencies.
* **Key Panels:**
  * **Top Navigation & Badges:** Real-time ping indicators for Backend API, Anvil EVM, and Deployed Contract Address.
  * **Panel A (CAN Bus Misbehavior Detection):** Real-time inference panel with 5 verified dataset presets (Normal Telemetry 1, Normal Telemetry 2, RPM Spoofing, High-Confidence Malicious Frame, DoS Zero-Arbitration Flood), custom byte inputs, dynamic probability bar, and inference latency display.
  * **Panel B (Federated Consortium Architecture):** Visual topology showing 3 vehicular OBU client nodes, sample distribution (240k each), communication rounds, and FedAvg parameter exchange.
  * **Panel C (Blockchain Model Registry & Tamper Verification):** Live contract address display, SHA-256 hash viewer, "Verify On-Chain" button, and "Simulate Model Tampering" interactive test.
  * **Panel D (Research Benchmarks & Multi-Scenario Evaluation):** Comparative tables summarizing Centralized RF vs Centralized SGD vs Federated FedAvg, along with Experiments 1–5 non-IID and round-scaling metrics.

---

## 13. Libraries and Dependencies

Verified from [requirements.txt](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/requirements.txt) and active virtual environment:

| Library / Tool | Specified Version | Installed / Verified Version | Role |
|---|---|---|---|
| **Python** | `>=3.10` | `3.13.3` (win32) | Core runtime |
| **numpy** | `>=1.24.0` | `2.2.3` | Array storage and vector mathematics |
| **pandas** | `>=2.0.0` | `2.2.3` | CSV ingestion and DataFrame handling |
| **scikit-learn** | `>=1.3.0` | `1.6.1` | Random Forest, SGDClassifier, StandardScaler, SimpleImputer, Metrics |
| **joblib** | `>=1.3.0` | `1.4.2` | Model and pipeline serialization (`.joblib`) |
| **matplotlib** | `>=3.7.0` | `3.10.0` | Plotting and report generation |
| **flwr** (Flower) | `>=1.13.0` | `1.15.2` | Federated learning networked client/server |
| **web3** (Web3.py) | `>=6.15.0` | `7.8.0` | Ethereum JSON-RPC client and contract interface |
| **py-solc-x** | - | `2.0.3` | Solidity compiler bindings (Solidity 0.8.20) |
| **fastapi** | `>=0.100.0` | `0.115.11` | REST API framework |
| **uvicorn** | `>=0.20.0` | `0.34.0` | ASGI web server |
| **pydantic** | `>=2.0.0` | `2.10.6` | Request/response data validation |
| **python-dotenv** | `>=1.0.0` | `1.0.1` | Environment variable management (`.env`) |
| **pytest** | `>=8.0.0` | `9.1.1` | Automated test suite execution |
| **Foundry Anvil** | - | `v1.8.6` | Standalone local Ethereum blockchain node (`tools/bin/anvil.exe`) |

---

## 14. Model Artifacts and Inference Pipeline

### 14.1 Verified Saved Artifacts

| Artifact Path | Format | Size | Train Architecture | Origin / Scope | Active Inference |
|---|---|---|---|---|---|
| `artifacts/federated_model.joblib` | Scikit-learn Joblib | 975 Bytes | `SGDClassifier(loss='log_loss')` | Federated Learning (3 clients, 3 rounds FedAvg) | **YES** (Loaded by `src/api.py`) |
| `data/processed/preprocessing_pipeline.joblib` | Scikit-learn Joblib | 1,793 Bytes | `SimpleImputer` + `StandardScaler` | Fit on 720,000 train samples | **YES** (Loaded by `src/api.py`) |
| `artifacts/centralized_model.joblib` | Scikit-learn Joblib | 2.18 MB | `RandomForestClassifier(50 trees)` | Centralized training baseline | No (Benchmark reference) |
| `artifacts/centralized_sgd_model.joblib` | Scikit-learn Joblib | 1,159 Bytes | `SGDClassifier(loss='log_loss')` | Centralized linear baseline | No (Benchmark reference) |
| `artifacts/experiment_3/phase3/` | PyTorch State Dicts | ~12 KB each | `FedMLP` (10-64-32-1) | Phase 3 non-IID research | No (Research experiment) |
| `artifacts/experiment_5/` | JSON & Metrics | Various | `CB-FedAvg` & `FedProx-CB` | Round scaling research | No (Research experiment) |

### 14.2 Active Inference Pipeline Trace
1. **HTTP Request:** Client sends JSON to `POST /api/predict`.
2. **Pydantic Validation:** `CANRecordInput` verifies `can_id` format, `dlc` $\in [0, 8]$, and data bytes $\in [0, 255]$.
3. **Hex / Decimal Parsing:** `parse_can_id_and_hex()` parses arbitration ID and data bytes into 10 floats.
4. **DataFrame Assembly:** Features structured into a 1-row DataFrame aligned with `CAN_FEATURE_COLUMNS`.
5. **Preprocessing Transformation:** Scaled using `pipeline.transform()` loaded from `data/processed/preprocessing_pipeline.joblib`.
6. **Inference Execution:** Evaluated via `model.predict()` and `model.predict_proba()` loaded from `artifacts/federated_model.joblib`.
7. **Response Assembly:** Calculates execution latency (typically $0.8$–$2.5$ ms) and returns `PredictResponse`.

---

## 15. Evaluation Metrics and Their Evidence

Metrics recorded directly from empirical JSON artifact files (`artifacts/evaluation_metrics.json`, `centralized_metrics.json`, `federated_metrics.json`, `final_audit_summary.json`):

### 15.1 Baseline Model Performance (Held-Out Test Set: $N=180,000$)

| Model Strategy | Accuracy | Precision (Attack) | Recall (Attack) | F1-Score (Attack) | ROC-AUC | False Positive Rate | True Negatives (Class 0) | False Positives | False Negatives | True Positives (Class 1) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Centralized Random Forest** | **99.998%** | 99.996% | 99.911% | **99.993%** | **0.99999** | **0.0006%** | 157,419 | 1 | 2 | 22,578 |
| **Centralized SGD (Linear)** | 93.581% | 95.078% | 51.497% | 66.808% | 0.83254 | 0.3824% | 156,818 | 602 | 10,952 | 11,628 |
| **Federated SGD (FedAvg, R=3)** | 93.546% | 96.378% | 50.443% | 66.225% | 0.81286 | 0.2719% | 156,992 | 428 | 11,190 | 11,390 |

*Explanation of SGD Linear Recall:* A linear hyperplane (10 weights) in raw feature space cannot capture complex non-linear CAN byte interactions (such as cyclic counters or checksum bytes). This linear capacity ceiling directly motivated Experiments 3, 4, and 5 (`FedMLP`).

### 15.2 Advanced PyTorch Experiments Summary (Experiments 3–5)
Across Experiments 3, 4, and 5, models were evaluated on two challenging realistic test partitions:
* **Chronological Stream Test ($N=122,542$):** Future temporal window frames.
* **Zero-Overlap Novel Feature Test ($N=23,298$):** CAN frames with unique byte signatures never seen during training.

| Experiment & Strategy | Rounds ($R$) | Skew ($\alpha$) | Chronological Recall | Chronological FPR | Novel Feature Recall | Novel Feature FPR | Status / Key Finding |
|---|---|---|---|---|---|---|---|
| **Exp 3 Phase 3 (Equal FedAvg)** | 3 | 0.1 | 8.07% | 0.94% | 14.73% | 2.66% | Acute label starvation collapse on Seed 2024 |
| **Exp 4 (Sample-Weighted FedAvg)** | 3 | 0.1 | 0.00% | 0.00% | 0.00% | 0.00% | Total collapse on starved client |
| **Exp 4 (CB-FedAvg)** | 3 | 0.1 | 32.99% | 3.92% | 37.53% | 1.60% | Class-balanced weighting recovers gradient signal |
| **Exp 5 (CB-FedAvg, R=5)** | 5 | 0.1 | 89.37% | 2.54% | 43.76% | 4.29% | Convergence achieved across all seeds |
| **Exp 5 (CB-FedAvg, R=10)** | **10** | **0.1** | **91.57%** | **1.38%** | **55.43%** | **4.52%** | **Recommended paper model: 0 FPR violations** |
| **Exp 5 (CB-FedAvg, R=20)** | 20 | 0.1 | 91.72% | 0.84% | 56.24% | 3.62% | Minimal incremental gain over R=10 |
| **Exp 5 (FedProx-CB, $\mu=0.001$)** | 5 | 0.1 | 93.95% | 3.73% | 68.01% | 7.13% | High recall, but violates 5% novel test FPR limit |

---

## 16. Test Results

The automated test suite comprises 12 test files containing **81 test cases** in `tests/`:

### 16.1 Test Execution Audit
* **Command:** `python -m pytest tests/`
* **Test Suite Duration:** ~101 seconds
* **Results under Different Runtime States:**
  1. **When Anvil Blockchain Node is Offline:**
     * **73 Passed, 2 Failed, 6 Skipped**
     * Failures:
       - `tests/test_api.py::test_api_blockchain_verify_endpoint` (Returns HTTP 503 Service Unavailable because Anvil RPC is unreachable).
       - `tests/test_api.py::test_api_blockchain_tamper_test_endpoint` (Returns HTTP 503 Service Unavailable because Anvil RPC is unreachable).
     * Skipped: 6 tests in `tests/test_blockchain_deployment.py` that check `w3.is_connected()` and gracefully skip when Anvil is not running.
  2. **When Anvil Blockchain Node is Running (`.\tools\bin\anvil.exe --port 8545 --chain-id 1337`):**
     * **81 Passed, 0 Failed, 0 Skipped** (100% pass rate).

### 16.2 Test Inventory Breakdown

| Test File | Test Count | Scope of Verification |
|---|---|---|
| `tests/test_api.py` | 9 | FastAPI status endpoint, normal CAN prediction, attack CAN prediction, hex validation, byte boundary checks (0–255), DLC boundary checks, blockchain verification, copy-only tamper test, experiment catalog |
| `tests/test_blockchain_deployment.py` | 9 | `ModelRegistry.sol` compilation, deployment to Anvil (Chain ID 1337), on-chain registration, duplicate registration revert, unauthorized caller revert, authentic verification, tamper mismatch detection |
| `tests/test_blockchain_hash.py` | 10 | SHA-256 chunk streaming, hash format validation, `LocalHashRecordStore` persistence, file integrity checks |
| `tests/test_chronological_eval.py` | 3 | Experiment 2 temporal stream split, timestamp non-overlap, novel feature test creation |
| `tests/test_exp3_phase1.py` | 3 | Experiment 3 Phase 1 baseline reproducibility and training loops |
| `tests/test_exp3_phase2.py` | 7 | Focal loss formulation, loss landscape smoothness, class weight calculations |
| `tests/test_exp3_phase3.py` | 11 | Phase 3 multi-seed evaluation (seeds 42, 100, 2024), Dirichlet skew, validation threshold tuning |
| `tests/test_exp4.py` | 6 | Extreme label skew ($\alpha=0.1$), sample-weighted vs equal vs class-balanced FedAvg |
| `tests/test_exp5.py` | 8 | Round scaling ($R \in \{3, 5, 10, 20\}$), FedProx proximal regularization ($\mu$), out-of-distribution FPR audit |
| `tests/test_non_iid_eval.py` | 5 | Dirichlet distribution partition generator, client sample allocations |
| `tests/test_overfitting_audit.py` | 3 | Train vs test generalization gaps, duplicate CAN payload audit |
| `tests/test_preprocess.py` | 7 | Variable DLC row parsing, hex decoding, malformed line recovery in `normal_run_data.txt`, stratified 80:20 split, scaler isolation |

---

## 17. Project Execution Instructions

### Step 1: Set Up Python Environment
```powershell
# Navigate to project root
cd c:\Users\mohan\OneDrive\Desktop\Projects\iov_project

# Activate your Python virtual environment (if using venv)
# e.g., .\venv\Scripts\Activate.ps1

# Install project dependencies
pip install -r requirements.txt
```

### Step 2: (Optional) Data Preprocessing and Baseline Training
The repository already contains all preprocessed datasets and trained model artifacts. If re-running from scratch:
```powershell
# 1. Preprocess raw CAN files into stratified partitions
python src/preprocess.py

# 2. Partition data among 3 simulated vehicular clients
python src/partition_clients.py

# 3. Train centralized Random Forest and SGD models
python src/centralized_train.py

# 4. Run Federated Learning simulation (FedAvg, 3 rounds)
python src/fl_server.py --simulation
```

### Step 3: Start the Local Blockchain Node (Anvil)
Open a separate PowerShell terminal:
```powershell
# Launch local Anvil EVM node on port 8545 with chain ID 1337
.\tools\bin\anvil.exe --port 8545 --chain-id 1337
```

### Step 4: Deploy Smart Contract and Register Model Hash
In your primary terminal:
```powershell
# 1. Compile and deploy ModelRegistry.sol to Anvil
python src/deploy_contract.py

# 2. Register the federated model SHA-256 hash on-chain
python src/validate_blockchain_deployment.py
```

### Step 5: Launch the Interactive Demo Dashboard
```powershell
# Run the unified launcher (pre-flight checks + server launch + auto browser open)
python run_demo.py
```
Or launch the FastAPI server directly:
```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Open your browser to: `http://127.0.0.1:8000/dashboard/`

### Step 6: Run Automated Tests
```powershell
# Run the complete test suite
python -m pytest tests/ -v
```

---

## 18. Missing, Mocked, or Partially Implemented Features

1. **Formal Differential Privacy (DP):**
   * *Status:* **Not Implemented.**
   * *Detail:* No differential privacy mechanisms (such as Gaussian noise addition, clipping bounds, or Rényi DP accounting) are implemented in `src/fl_client.py` or `src/fl_server.py`. Privacy protection is limited to keeping raw vehicular CAN telemetry stored locally on client machines while transmitting model parameters.
2. **Cryptographic Secure Aggregation (SecAgg):**
   * *Status:* **Not Implemented.**
   * *Detail:* No Shamir's secret sharing, homomorphic encryption, or multi-party computation (MPC) is used during parameter exchange. Gradients and weights are transmitted in plaintext FP32 numpy arrays.
3. **Public / Live Blockchain Deployment:**
   * *Status:* **Local Simulation / Testnet Only.**
   * *Detail:* The blockchain environment runs on Anvil (Foundry v1.8.6) locally on `127.0.0.1:8545`. It is not deployed to Ethereum Mainnet or public testnets (Sepolia/Holesky).
4. **Physical In-Vehicle CAN Bus Hardware Interception:**
   * *Status:* **Simulated via Dataset Playback.**
   * *Detail:* The project processes pre-recorded CAN log frames. There is no physical CAN transceiver (e.g., SocketCAN, CANable, Vector CANoe) communicating directly with a real vehicle in real time.
5. **Separate Physical Client Machines:**
   * *Status:* **Simulated Local Processes.**
   * *Detail:* The 3 vehicular clients are represented by horizontal data slices (`client_0_train.npz` to `client_2_train.npz`) executed either in Python multiprocessing loops or within the in-process simulation loop.

---

## 19. Limitations and Potential Data Leakage

### 19.1 Leakage Auditing & Protections Implemented
* **Temporal Interval Leakage:** In raw CAN intrusion datasets, attack bursts introduce artificial inter-arrival time compression. In this project, raw timestamps are **strictly excluded** from features ([src/preprocess.py:L83](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/preprocess.py#L83)), preventing models from exploiting timestamp spacing.
* **Scenario Target Leakage:** File names and scenario labels are stripped prior to feature engineering ([src/preprocess.py:L84-L86](file:///c:/Users/mohan/OneDrive/Desktop/Projects/iov_project/src/preprocess.py#L84-L86)).
* **Preprocessing Isolation:** `StandardScaler` and `SimpleImputer` are fitted exclusively on the 720,000 training records; test partitions are strictly transformed.
* **Threshold Calibration Isolation:** Starting in Experiment 3, classification thresholds ($\theta^*_{\text{F1}}$ and $\theta^*_{\text{FPR}\le 5\%}$) were tuned on an isolated 73,524-sample validation set rather than on test partitions.

### 19.2 Inherent Limitations of CAN Intrusion Detection
* **Near-Duplicate Frame Overlap:** In CAN networks, normal background telemetry messages (engine RPM, wheel velocity, steering angle) are broadcast cyclically every 10–50 ms with identical or near-identical payload bytes. In random train/test splits, 49.39% of unique message signatures are shared between train and test sets, inflating accuracy metrics (>99.9% on Random Forest). Evaluating on the **Zero-Overlap Novel Feature Test** reveals true out-of-distribution generalization.
* **Linear Model Representation Ceiling:** Linear SGD models achieve only ~50.4% attack recall on CAN datasets because single linear decision boundaries cannot separate complex payload bitmasks. Deep architectures (`FedMLP`) or tree ensembles are required for real-world deployment.

---

## 20. Final Verified Technology Stack

| Domain | Technology / Tool | Version | Role in Project | Verification Status |
|---|---|---|---|---|
| **Language** | Python | 3.13.3 (64-bit) | Backend API, training scripts, client simulation | **Verified** |
| **Dataset** | HCRL Car-Hacking CAN Dataset | 2018 Release | In-vehicle CAN network intrusion benchmarks | **Verified** |
| **Data Processing** | pandas, numpy | 2.2.3, 2.2.3 | Ingestion, byte parsing, array manipulation | **Verified** |
| **Machine Learning** | scikit-learn | 1.6.1 | Centralized RF & SGD, scaling, evaluation | **Verified** |
| **Deep Learning** | PyTorch | 2.6.0 | FedMLP neural networks (Experiments 3–5) | **Verified** |
| **FL Framework** | Flower (`flwr`) | 1.15.2 | Federated client/server communication | **Verified** |
| **Blockchain Node** | Foundry Anvil | v1.8.6 | Local Ethereum EVM blockchain node (Chain ID 1337) | **Verified** |
| **Smart Contract** | Solidity (`solc`) | 0.8.20 | `ModelRegistry.sol` on-chain digest anchoring | **Verified** |
| **Web3 Client** | Web3.py | 7.8.0 | Python contract deployment and RPC interaction | **Verified** |
| **Backend API** | FastAPI + Uvicorn | 0.115.11, 0.34.0 | RESTful endpoints, inference, and static asset serving | **Verified** |
| **Frontend UI** | HTML5, CSS3, ES6 JavaScript | Native Vanilla | Browser-based interactive dashboard | **Verified** |
| **Test Engine** | pytest | 9.1.1 | 81 automated unit and integration tests | **Verified** |

---

*Report generated and verified against local workspace files and live execution evidence on 2026-10-25.*
