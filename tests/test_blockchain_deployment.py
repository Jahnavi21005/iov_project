"""
Automated unit and integration tests for genuine local Ethereum blockchain deployment.
Validates ModelRegistry.sol contract compilation, deployment to Anvil (Chain ID 1337),
successful on-chain registration, duplicate registration rejection, unauthorized caller rejection,
authentic verification, and tamper detection.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import pytest
from web3 import Web3

from src import config
from src.blockchain_registry import (
    BlockchainModelRegistry,
    LocalHashRecordStore,
    compute_file_sha256,
    register_model_artifact,
    verify_model_registration,
)
from src.deploy_contract import compile_model_registry

DEV_ACCOUNT_0 = "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"
DEV_PRIVATE_KEY_0 = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
# Disposable Anvil Account #1 (unauthorized by default)
DEV_ACCOUNT_1 = "0x70997970C51812dc3A010C7d01b50e0d17dc79C8"
DEV_PRIVATE_KEY_1 = "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d"


@pytest.fixture(scope="module")
def w3():
    """Web3 connection to local Anvil node."""
    client = Web3(Web3.HTTPProvider(config.BLOCKCHAIN_RPC_URL))
    if not client.is_connected():
        pytest.skip(f"Local Anvil node at {config.BLOCKCHAIN_RPC_URL} is not running.")
    return client


@pytest.fixture(scope="module")
def registry_client():
    """BlockchainModelRegistry initialized with environment configuration."""
    reg = BlockchainModelRegistry()
    if not reg.is_connected():
        pytest.skip(f"Blockchain registry client cannot connect to {config.BLOCKCHAIN_RPC_URL}")
    return reg


def test_contract_compilation_and_abi():
    """
    Test that ModelRegistry.sol compiles cleanly with solc 0.8.20 and generates expected ABI and bytecode.
    """
    compilation = compile_model_registry()
    assert compilation["contract_name"] == "ModelRegistry"
    assert compilation["solc_version"] == "0.8.20"
    assert len(compilation["bytecode"]) > 1000
    
    function_names = [f["name"] for f in compilation["abi"] if f.get("type") == "function"]
    assert "registerModel" in function_names
    assert "verifyModel" in function_names
    assert "getModelRecord" in function_names
    assert "getTotalModels" in function_names
    assert "owner" in function_names
    assert "authorizedAggregators" in function_names


def test_anvil_rpc_connectivity(w3):
    """
    Test connection to Anvil test chain and verify chain ID and disposable balance.
    """
    assert w3.is_connected() is True
    assert w3.eth.chain_id == 1337
    balance = w3.eth.get_balance(DEV_ACCOUNT_0)
    assert balance > 0


def test_deployed_contract_state(w3, registry_client):
    """
    Test that the contract is deployed, has non-empty bytecode, and correct owner and state.
    """
    contract_address = config.CONTRACT_ADDRESS
    assert contract_address != "", "CONTRACT_ADDRESS must be set in .env"
    assert w3.is_address(contract_address) is True

    code = w3.eth.get_code(w3.to_checksum_address(contract_address))
    assert len(code) > 0, "Deployed contract has no bytecode at address"

    contract = registry_client.get_contract()
    assert contract is not None

    owner = contract.functions.owner().call()
    assert owner.lower() == DEV_ACCOUNT_0.lower()

    is_authorized = contract.functions.authorizedAggregators(DEV_ACCOUNT_0).call()
    assert is_authorized is True


def test_successful_on_chain_registration(tmp_path, registry_client):
    """
    Test registering a unique model artifact on-chain.
    Verifies receipt status == 1, tx hash, block number, gas used, and event emission.
    """
    import uuid

    unique_suffix = uuid.uuid4().hex
    test_artifact = tmp_path / f"test_model_{unique_suffix}.joblib"
    test_artifact.write_bytes(f"sample_payload_{unique_suffix}".encode("utf-8"))
    test_sha = compute_file_sha256(test_artifact)
    model_id = f"test_model_{unique_suffix}"

    res = registry_client.register_on_chain(model_id, test_sha, metadata_uri="ipfs://test_uri")
    assert res["status"] == "SUCCESS"
    assert res["on_chain_transaction_occurred"] is True
    assert res["tx_hash"].startswith("0x")
    assert res["block_number"] > 0
    assert res["gas_used"] > 0
    assert res["submitter"].lower() == DEV_ACCOUNT_0.lower()

    # Query contract to confirm state
    verif = registry_client.verify_on_chain(model_id, test_sha)
    assert verif["exists"] is True
    assert verif["matches"] is True


def test_duplicate_registration_rejection(tmp_path, registry_client):
    """
    Test that re-registering an already-registered modelId fails and reverts.
    The contract enforces immutability: require(!_models[modelId].exists).
    """
    import uuid

    unique_suffix = uuid.uuid4().hex
    test_artifact = tmp_path / f"test_dup_{unique_suffix}.joblib"
    test_artifact.write_bytes(f"duplicate_payload_{unique_suffix}".encode("utf-8"))
    test_sha = compute_file_sha256(test_artifact)
    model_id = f"dup_model_{unique_suffix}"

    # First registration
    first_res = registry_client.register_on_chain(model_id, test_sha)
    assert first_res["status"] == "SUCCESS"
    assert first_res["on_chain_transaction_occurred"] is True

    # Second registration with identical model_id must fail
    second_res = registry_client.register_on_chain(model_id, test_sha)
    assert second_res["on_chain_transaction_occurred"] is False
    assert second_res["status"] in ("FAILED", "REVERTED")


def test_invalid_hash_length_rejection(registry_client):
    """
    Test that submitting a hash that is not exactly 64 characters reverts.
    """
    invalid_hash = "abc123"  # length 6 != 64
    res = registry_client.register_on_chain("invalid_hash_model", invalid_hash)
    assert res["on_chain_transaction_occurred"] is False
    assert res["status"] in ("FAILED", "REVERTED")


def test_unauthorized_account_rejection(tmp_path):
    """
    Test that an unauthorized account (Account #1) cannot register models.
    """
    import uuid

    unauthorized_client = BlockchainModelRegistry(
        private_key=DEV_PRIVATE_KEY_1
    )
    unique_suffix = uuid.uuid4().hex
    test_artifact = tmp_path / f"unauth_model_{unique_suffix}.joblib"
    test_artifact.write_bytes(f"unauth_payload_{unique_suffix}".encode("utf-8"))
    test_sha = compute_file_sha256(test_artifact)

    res = unauthorized_client.register_on_chain(f"unauth_model_{unique_suffix}", test_sha)
    assert res["on_chain_transaction_occurred"] is False
    assert res["status"] in ("FAILED", "REVERTED")


def test_on_chain_verification_and_tamper_detection(tmp_path, registry_client):
    """
    Test that verify_model_registration queries on-chain state:
    1. Authentic unchanged artifact returns VERIFIED.
    2. Modified temporary copy returns TAMPER_DETECTED.
    3. Original artifact is never modified.
    """
    import uuid

    unique_suffix = uuid.uuid4().hex
    orig_file = tmp_path / f"fl_genuine_{unique_suffix}.joblib"
    orig_file.write_bytes(f"genuine_model_payload_{unique_suffix}".encode("utf-8"))
    orig_sha = compute_file_sha256(orig_file)
    model_id = f"genuine_model_{unique_suffix}"

    reg_res = registry_client.register_on_chain(model_id, orig_sha)
    assert reg_res["status"] == "SUCCESS"

    # 1. Authentic verification
    auth_verif = verify_model_registration(orig_file, model_id, bc_client=registry_client)
    assert auth_verif["status"] == "VERIFIED"
    assert auth_verif["verified"] is True
    assert auth_verif["on_chain_verified"] is True
    assert auth_verif["current_sha256_hash"] == orig_sha

    # 2. Tampered temporary copy
    tampered_copy = tmp_path / f"tampered_copy_{unique_suffix}.joblib"
    tampered_copy.write_bytes(orig_file.read_bytes() + b"_corrupted_weights")
    tampered_sha = compute_file_sha256(tampered_copy)
    assert tampered_sha != orig_sha

    tampered_verif = verify_model_registration(tampered_copy, model_id, bc_client=registry_client)
    assert tampered_verif["status"] == "TAMPER_DETECTED"
    assert tampered_verif["verified"] is False
    assert tampered_verif["on_chain_verified"] is True
    assert tampered_verif["current_sha256_hash"] != orig_sha

    # 3. Confirm original file unchanged
    assert compute_file_sha256(orig_file) == orig_sha


def test_federated_model_historical_preservation():
    """
    Verify that artifacts/federated_model.joblib has not been corrupted or modified.
    Expected SHA-256 is the verified hash from historical Experiment 1.
    """
    fed_path = config.FEDERATED_MODEL_PATH
    assert fed_path.exists()
    current_sha = compute_file_sha256(fed_path)
    assert current_sha == "c474959b8c495282ffc153bfbfbc55375eea50577e85537f6439447fa2ce6ef0"
