"""
Tests for model artifact hashing, tamper detection, and blockchain registry interface.
Tests run completely offline and do NOT require an active Ethereum node.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import pytest

from src.blockchain_registry import (
    BlockchainModelRegistry,
    LocalHashRecordStore,
    compute_file_sha256,
    verify_artifact_integrity,
    verify_model_registration,
)


@pytest.fixture
def sample_artifact(tmp_path) -> Path:
    """
    Create a sample dummy model artifact file in tmp_path.
    """
    artifact = tmp_path / "sample_model.joblib"
    artifact.write_bytes(b"dummy_model_weights_and_hyperparameters_v1_payload")
    return artifact


def test_hash_consistency(sample_artifact):
    """
    Test SHA-256 hashing produces identical deterministic digests across multiple runs.
    """
    hash_1 = compute_file_sha256(sample_artifact)
    hash_2 = compute_file_sha256(sample_artifact)

    expected = hashlib.sha256(b"dummy_model_weights_and_hyperparameters_v1_payload").hexdigest()

    assert hash_1 == expected
    assert hash_1 == hash_2
    assert len(hash_1) == 64


def test_tamper_detection(sample_artifact):
    """
    Test that modifying even a single byte in the artifact fails verification.
    """
    original_hash = compute_file_sha256(sample_artifact)

    # Verify original passes
    valid, current = verify_artifact_integrity(sample_artifact, original_hash)
    assert valid is True
    assert current == original_hash

    # Tamper with the artifact: alter one byte
    tampered_bytes = b"dummy_model_weights_and_hyperparameters_v1_payloae"  # altered last char 'd' -> 'e'
    sample_artifact.write_bytes(tampered_bytes)

    # Verification must fail
    valid_after_tamper, tampered_hash = verify_artifact_integrity(sample_artifact, original_hash)
    assert valid_after_tamper is False
    assert tampered_hash != original_hash


def test_missing_file_integrity_check():
    """
    Ensure compute_file_sha256 raises FileNotFoundError on non-existent files.
    """
    with pytest.raises(FileNotFoundError):
        compute_file_sha256("non_existent_model_file.joblib")


def test_local_hash_record_store(tmp_path, sample_artifact):
    """
    Test recording and reading model hashes from local JSON store.
    """
    store_file = tmp_path / "test_records.json"
    store = LocalHashRecordStore(record_path=store_file)

    sha = compute_file_sha256(sample_artifact)
    record = store.record_hash("rf_model_v1", sample_artifact, sha, metadata={"accuracy": 0.98})

    assert record["model_id"] == "rf_model_v1"
    assert record["sha256_hash"] == sha
    assert record["registry_mode"] == "LOCAL_SIMULATION_OFFLINE"
    assert record["on_chain_transaction_occurred"] is False
    assert store_file.exists()

    loaded = store.load_records()
    assert "rf_model_v1" in loaded["registered_models"]
    assert loaded["registered_models"]["rf_model_v1"]["sha256_hash"] == sha


def test_verify_model_registration_success(tmp_path, sample_artifact):
    """
    Test successful verification of an unchanged model via verify_model_registration.
    """
    store_file = tmp_path / "test_records.json"
    store = LocalHashRecordStore(record_path=store_file)

    sha = compute_file_sha256(sample_artifact)
    store.record_hash("test_model_v1", sample_artifact, sha)

    result = verify_model_registration(sample_artifact, "test_model_v1", record_store=store)
    assert result["status"] == "VERIFIED"
    assert result["verified"] is True
    assert result["current_sha256_hash"] == sha
    assert result["registered_sha256_hash"] == sha


def test_verify_model_registration_tampered(tmp_path, sample_artifact):
    """
    Test failed verification when an artifact is modified (tamper detection).
    """
    store_file = tmp_path / "test_records.json"
    store = LocalHashRecordStore(record_path=store_file)

    original_sha = compute_file_sha256(sample_artifact)
    store.record_hash("test_model_v1", sample_artifact, original_sha)

    # Modify the artifact copy
    sample_artifact.write_bytes(sample_artifact.read_bytes() + b"_corrupted_tail")

    result = verify_model_registration(sample_artifact, "test_model_v1", record_store=store)
    assert result["status"] == "TAMPER_DETECTED"
    assert result["verified"] is False
    assert result["current_sha256_hash"] != original_sha
    assert result["registered_sha256_hash"] == original_sha


def test_verify_model_registration_unknown_model_id(tmp_path, sample_artifact):
    """
    Test verification failure when model_id is not registered in the store.
    """
    store_file = tmp_path / "test_records.json"
    store = LocalHashRecordStore(record_path=store_file)

    result = verify_model_registration(sample_artifact, "non_existent_model_id", record_store=store)
    assert result["status"] == "UNKNOWN_MODEL_ID"
    assert result["verified"] is False
    assert "not registered" in result["reason"]


def test_verify_model_registration_missing_candidate_file(tmp_path):
    """
    Test verification failure when target model artifact file does not exist.
    """
    store_file = tmp_path / "test_records.json"
    store = LocalHashRecordStore(record_path=store_file)

    dummy_path = tmp_path / "ghost_model.joblib"
    store.record_hash("ghost_model_v1", dummy_path, "a" * 64)

    result = verify_model_registration(dummy_path, "ghost_model_v1", record_store=store)
    assert result["status"] == "MISSING_FILE"
    assert result["verified"] is False
    assert "does not exist" in result["reason"]


def test_federated_model_artifact_verification_and_tampered_copy(tmp_path):
    """
    Test verification on actual artifacts/federated_model.joblib:
    1. Unchanged original passes verification.
    2. A temporary copy is deliberately altered and fails verification.
    3. The original artifact is NEVER modified or corrupted.
    """
    from src import config
    from src.blockchain_registry import register_model_artifact

    fed_path = config.FEDERATED_MODEL_PATH
    if not fed_path.exists():
        pytest.skip("Federated model artifact not yet generated.")

    # Record hash of original federated model in temporary store
    temp_store_file = tmp_path / "fl_temp_registry.json"
    store = LocalHashRecordStore(record_path=temp_store_file)

    orig_sha = compute_file_sha256(fed_path)
    store.record_hash("federated_fedavg_v1", fed_path, orig_sha)

    # 1. Test authentic unchanged original model
    verif_orig = verify_model_registration(fed_path, "federated_fedavg_v1", record_store=store)
    assert verif_orig["status"] == "VERIFIED"
    assert verif_orig["verified"] is True
    assert verif_orig["current_sha256_hash"] == orig_sha

    # 2. Make a temporary copy in tmp_path and tamper with the copy ONLY
    temp_copy = tmp_path / "tampered_federated_copy.joblib"
    temp_copy.write_bytes(fed_path.read_bytes())
    # Alter the copy
    with open(temp_copy, "ab") as f:
        f.write(b"\x00\xff\xfe\x01MALICIOUS_BACKDOOR_INJECTION")

    # Verify tampered copy fails
    verif_tampered = verify_model_registration(temp_copy, "federated_fedavg_v1", record_store=store)
    assert verif_tampered["status"] == "TAMPER_DETECTED"
    assert verif_tampered["verified"] is False
    assert verif_tampered["current_sha256_hash"] != orig_sha

    # 3. Confirm original file hash is completely unaffected and intact
    post_check_sha = compute_file_sha256(fed_path)
    assert post_check_sha == orig_sha, "Original federated model artifact was modified!"


def test_blockchain_offline_graceful_handling():
    """
    Ensure BlockchainModelRegistry handles offline node without crashing.
    """
    # Use invalid RPC address to simulate offline node
    registry = BlockchainModelRegistry(rpc_url="http://127.0.0.1:9999")
    assert registry.is_connected() is False

    # Attempting to register on offline node should return clean failure dict
    res = registry.register_on_chain("model_test", "a" * 64)
    assert res["status"] == "FAILED"
    assert res["on_chain_transaction_occurred"] is False
    assert "not reachable" in res["reason"]

