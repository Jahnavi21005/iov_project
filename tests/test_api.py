"""
Automated tests for FastAPI backend API (src/api.py).
Tests status endpoint, input validation, inference predictions, blockchain verification,
tamper detection on temporary copies, and experiment metadata.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import config
from src.api import app
from src.blockchain_registry import compute_file_sha256

client = TestClient(app)


def test_api_status_endpoint():
    """
    Test GET /api/status returns model status, blockchain status, and safe metadata.
    """
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ONLINE"
    assert data["model_available"] is True
    assert data["pipeline_available"] is True
    assert data["model_sha256"] is not None
    assert len(data["model_sha256"]) == 64
    assert data["blockchain"]["chain_id"] == 1337
    assert data["blockchain"]["contract_address"] == config.CONTRACT_ADDRESS
    assert "private_key" not in str(data).lower()


def test_api_predict_normal_record():
    """
    Test POST /api/predict with authentic normal CAN record.
    """
    payload = {
        "can_id": "0x0316",
        "dlc": 8,
        "data_0": "05",
        "data_1": "21",
        "data_2": "68",
        "data_3": "09",
        "data_4": "21",
        "data_5": "21",
        "data_6": "00",
        "data_7": "6f",
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == 0
    assert data["prediction_label"] == "Normal Traffic"
    assert data["is_attack"] is False
    assert "normal" in data["probabilities"]
    assert "attack" in data["probabilities"]
    assert data["probabilities"]["normal"] > 0.5
    assert data["confidence_pct"] > 50.0
    assert data["latency_ms"] >= 0.0


def test_api_predict_attack_record():
    """
    Test POST /api/predict with authentic high-confidence attack CAN record.
    """
    payload = {
        "can_id": "0x00c5",
        "dlc": 8,
        "data_0": "78",
        "data_1": "77",
        "data_2": "f6",
        "data_3": "de",
        "data_4": "4e",
        "data_5": "48",
        "data_6": "b5",
        "data_7": "ee",
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == 1
    assert data["prediction_label"] == "Misbehavior / Attack Detected"
    assert data["is_attack"] is True
    assert data["probabilities"]["attack"] > 0.5


def test_api_predict_invalid_can_id_validation():
    """
    Test POST /api/predict returns HTTP 422 for invalid CAN ID.
    """
    payload = {
        "can_id": "invalid_hex_or_number_xyz",
        "dlc": 8,
        "data_0": 0,
        "data_1": 0,
        "data_2": 0,
        "data_3": 0,
        "data_4": 0,
        "data_5": 0,
        "data_6": 0,
        "data_7": 0,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_api_predict_invalid_byte_range():
    """
    Test POST /api/predict returns HTTP 422 for byte values outside 0-255.
    """
    payload = {
        "can_id": "0x140",
        "dlc": 8,
        "data_0": 999,  # Invalid byte > 255
        "data_1": 0,
        "data_2": 0,
        "data_3": 0,
        "data_4": 0,
        "data_5": 0,
        "data_6": 0,
        "data_7": 0,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_api_predict_invalid_dlc_range():
    """
    Test POST /api/predict returns HTTP 422 for DLC > 8.
    """
    payload = {
        "can_id": "0x140",
        "dlc": 12,  # Invalid DLC > 8
        "data_0": 0,
        "data_1": 0,
        "data_2": 0,
        "data_3": 0,
        "data_4": 0,
        "data_5": 0,
        "data_6": 0,
        "data_7": 0,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_api_blockchain_verify_endpoint():
    """
    Test POST /api/blockchain/verify returns verified status from running Anvil node.
    """
    response = client.post("/api/blockchain/verify")
    assert response.status_code == 200
    data = response.json()
    assert data["verified"] is True
    assert data["status"] == "VERIFIED_ON_CHAIN"
    assert data["model_id"] == "federated_fedavg_v1"
    assert data["physical_file_sha256"] == data["on_chain_sha256"]
    assert data["physical_file_sha256"] == "c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0"
    assert data["submitter"] is not None


def test_api_blockchain_tamper_test_endpoint():
    """
    Test POST /api/blockchain/tamper-test:
    1. Modifies only a temporary copy.
    2. Proves mismatch detection by on-chain contract.
    3. Guarantees original artifact is not altered.
    """
    orig_hash = compute_file_sha256(config.FEDERATED_MODEL_PATH)
    response = client.post("/api/blockchain/tamper-test")
    assert response.status_code == 200
    data = response.json()
    assert data["tamper_detected"] is True
    assert data["status"] == "TAMPER_DETECTED"
    assert data["original_sha256"] != data["tampered_sha256"]
    assert data["contract_returned_match"] is False
    assert data["original_artifact_unmodified"] is True

    # Check physical file on disk directly
    post_hash = compute_file_sha256(config.FEDERATED_MODEL_PATH)
    assert post_hash == orig_hash, "Original federated model artifact was modified!"


def test_api_experiments_endpoint():
    """
    Test GET /api/experiments returns historical metrics and verified presets.
    """
    response = client.get("/api/experiments")
    assert response.status_code == 200
    data = response.json()
    assert "experiment_1_federated_fedavg" in data
    assert "experiment_1_centralized_rf" in data
    assert "verified_presets" in data
    assert len(data["verified_presets"]) >= 3
