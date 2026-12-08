"""
Configuration module for Privacy-Preserving Misbehavior Detection in IoV.
Centralizes project paths, training hyperparameters, federated learning settings,
and blockchain configurations. Paths are dynamically resolved relative to this file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Base Project Directories & sys.path registration
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Attempt to load .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CLIENTS_DATA_DIR = PROCESSED_DATA_DIR / "clients"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BLOCKCHAIN_DIR = PROJECT_ROOT / "blockchain"
CONTRACTS_DIR = BLOCKCHAIN_DIR / "contracts"
TESTS_DIR = PROJECT_ROOT / "tests"

# -----------------------------------------------------------------------------
# Dataset & Preprocessing Configuration
# -----------------------------------------------------------------------------
# Specific CSV filename in data/raw/ (if None, the first found CSV will be inspected)
RAW_DATA_FILENAME = os.getenv("RAW_DATA_FILENAME", "")

# Default target label column candidate names to inspect
DEFAULT_TARGET_CANDIDATES = ["Flag", "flag", "Label", "label", "Class", "class", "target"]
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "Flag")

# Value in target column indicating normal traffic (case-insensitive checking supported)
NORMAL_LABEL_VALUES = ["R", "0", 0, "normal", "Normal", "BENIGN", "benign"]

# Train/Test split parameters
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.20"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
STRATIFY = os.getenv("STRATIFY", "True").lower() in ("true", "1", "yes")

# Multi-scenario sampling limits
SAMPLE_ROWS_PER_ATTACK_CSV = int(os.getenv("SAMPLE_ROWS_PER_ATTACK_CSV", "200000"))
SAMPLE_ROWS_NORMAL_RUN = int(os.getenv("SAMPLE_ROWS_NORMAL_RUN", "100000"))

# Processed data output filenames
TRAIN_DATA_FILE = PROCESSED_DATA_DIR / "train_data.npz"
TEST_DATA_FILE = PROCESSED_DATA_DIR / "test_data.npz"
PIPELINE_FILE = PROCESSED_DATA_DIR / "preprocessing_pipeline.joblib"
METADATA_FILE = PROCESSED_DATA_DIR / "dataset_metadata.json"
PREPROCESSING_AUDIT_REPORT_PATH = ARTIFACTS_DIR / "preprocessing_audit_report.json"

# -----------------------------------------------------------------------------
# Model & Centralized Training Configuration
# -----------------------------------------------------------------------------
CENTRALIZED_MODEL_TYPE = os.getenv("CENTRALIZED_MODEL_TYPE", "random_forest")
RF_N_ESTIMATORS = int(os.getenv("RF_N_ESTIMATORS", "50"))
RF_MAX_DEPTH = int(os.getenv("RF_MAX_DEPTH", "15")) if os.getenv("RF_MAX_DEPTH") else None
RF_CLASS_WEIGHT = "balanced"

CENTRALIZED_MODEL_PATH = ARTIFACTS_DIR / "centralized_model.joblib"
CENTRALIZED_METRICS_PATH = ARTIFACTS_DIR / "centralized_metrics.json"
CENTRALIZED_SGD_MODEL_PATH = ARTIFACTS_DIR / "centralized_sgd_model.joblib"
CENTRALIZED_SGD_METRICS_PATH = ARTIFACTS_DIR / "centralized_sgd_metrics.json"

# -----------------------------------------------------------------------------
# Federated Learning Configuration
# -----------------------------------------------------------------------------
NUM_CLIENTS = int(os.getenv("NUM_CLIENTS", "3"))
FL_ROUNDS = int(os.getenv("FL_ROUNDS", "3"))
FL_SERVER_ADDRESS = os.getenv("FL_SERVER_ADDRESS", "127.0.0.1:8080")
FL_LOCAL_EPOCHS = int(os.getenv("FL_LOCAL_EPOCHS", "1"))
FL_BATCH_SIZE = int(os.getenv("FL_BATCH_SIZE", "64"))
FL_LEARNING_RATE = float(os.getenv("FL_LEARNING_RATE", "0.01"))

FEDERATED_MODEL_PATH = ARTIFACTS_DIR / "federated_model.joblib"
FEDERATED_METRICS_PATH = ARTIFACTS_DIR / "federated_metrics.json"

# -----------------------------------------------------------------------------
# Evaluation Configuration
# -----------------------------------------------------------------------------
EVALUATION_REPORT_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"

# -----------------------------------------------------------------------------
# Blockchain Model Registry Configuration
# -----------------------------------------------------------------------------
BLOCKCHAIN_RPC_URL = os.getenv("BLOCKCHAIN_RPC_URL", "http://127.0.0.1:8545")
CONTRACT_ADDRESS = os.getenv("CONTRACT_ADDRESS", "")
WALLET_PRIVATE_KEY = os.getenv("WALLET_PRIVATE_KEY", "")
CHAIN_ID = int(os.getenv("CHAIN_ID", "1337"))

MODEL_REGISTRY_RECORD_PATH = ARTIFACTS_DIR / "model_registry_record.json"
BLOCKCHAIN_VERIFICATION_REPORT_PATH = ARTIFACTS_DIR / "blockchain_verification_report.json"
DATA_AUDIT_REPORT_PATH = ARTIFACTS_DIR / "data_audit_report.json"
