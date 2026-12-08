"""
Validation script for local Ethereum blockchain deployment of ModelRegistry.
Executes genuine on-chain registration, duplicate rejection testing, on-chain verification,
and tamper detection on a temporary artifact copy without modifying historical models.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.blockchain_registry import (
    BlockchainModelRegistry,
    LocalHashRecordStore,
    compute_file_sha256,
    register_model_artifact,
    verify_model_registration,
)
from src.utils import ensure_dir, save_metrics, setup_logger

logger = setup_logger("validate_blockchain")


def run_blockchain_validation() -> Dict[str, Any]:
    deployment_dir = config.ARTIFACTS_DIR / "blockchain_deployment"
    ensure_dir(deployment_dir)

    fed_path = config.FEDERATED_MODEL_PATH
    if not fed_path.exists():
        raise FileNotFoundError(f"Federated model artifact not found at {fed_path}")

    # Check connection and contract
    bc_client = BlockchainModelRegistry()
    if not bc_client.is_connected():
        raise ConnectionError(f"Ethereum RPC at {bc_client.rpc_url} is not connected.")

    logger.info(f"Connected to Ethereum RPC at {bc_client.rpc_url}")
    logger.info(f"Target Contract Address: {bc_client.contract_address}")
    logger.info(f"Chain ID: {bc_client.chain_id}")

    # Dedicated store for blockchain deployment validation to preserve historical files
    on_chain_store_path = deployment_dir / "on_chain_model_registry_record.json"
    deploy_store = LocalHashRecordStore(record_path=on_chain_store_path)

    # 1. Compute original SHA-256 hash
    orig_sha256 = compute_file_sha256(fed_path)
    logger.info(f"Original federated model SHA-256: {orig_sha256}")

    # 2. Register model on-chain
    model_id = "federated_fedavg_v1"
    logger.info(f"Submitting on-chain registration for model_id: '{model_id}'...")
    reg_result = register_model_artifact(
        filepath=fed_path,
        model_id=model_id,
        submitter="IoV_Consortium_Aggregator_Node",
        metadata={
            "description": "Federated Learning SGDClassifier (FedAvg) over 3 vehicular clients",
            "framework": "scikit-learn / flower",
            "artifact_size_bytes": fed_path.stat().st_size,
        },
        record_store=deploy_store,
        bc_client=bc_client,
    )

    if not reg_result.get("on_chain_transaction_occurred"):
        raise RuntimeError(f"On-chain registration failed! Details: {reg_result}")

    logger.info("On-chain registration succeeded!")
    logger.info(f"  Transaction Hash: {reg_result.get('tx_hash')}")
    logger.info(f"  Block Number: {reg_result.get('block_number')}")
    logger.info(f"  Gas Used: {reg_result.get('gas_used')}")
    logger.info(f"  Contract Address: {reg_result.get('contract_address')}")
    logger.info(f"  Chain ID: {reg_result.get('chain_id')}")

    # 3. Test duplicate registration rejection (immutable on-chain registry)
    logger.info(f"Testing duplicate registration behavior for '{model_id}'...")
    dup_attempt = bc_client.register_on_chain(model_id, orig_sha256)
    logger.info(f"Duplicate registration response: {dup_attempt}")
    duplicate_rejected = (
        dup_attempt.get("on_chain_transaction_occurred") is False
        and ("already registered" in str(dup_attempt.get("reason", ""))
             or "reverted" in str(dup_attempt.get("reason", "")).lower()
             or dup_attempt.get("status") in ("FAILED", "REVERTED"))
    )
    logger.info(f"Duplicate registration properly rejected: {duplicate_rejected}")

    # 4. Verify on-chain record for authentic unchanged model
    logger.info(f"Verifying authentic model '{model_id}' via on-chain contract query...")
    verif_authentic = verify_model_registration(
        filepath=fed_path,
        model_id=model_id,
        record_store=deploy_store,
        bc_client=bc_client,
    )
    logger.info(f"Authentic verification status: {verif_authentic['status']} (Verified: {verif_authentic['verified']})")
    assert verif_authentic["status"] == "VERIFIED"
    assert verif_authentic["verified"] is True
    assert verif_authentic["on_chain_verified"] is True

    # 5. Verify tamper detection on temporary copy (NEVER modify original)
    temp_copy_path = deployment_dir / "temp_tampered_model_copy.joblib"
    shutil.copy2(fed_path, temp_copy_path)
    logger.info(f"Created temporary artifact copy at: {temp_copy_path}")

    # Tamper with the temporary copy: append modified bytes
    with open(temp_copy_path, "ab") as f:
        f.write(b"\xde\xad\xbe\xef_MALICIOUS_CAN_INJECTION_TAMPERING")

    tampered_sha256 = compute_file_sha256(temp_copy_path)
    logger.info(f"Tampered copy SHA-256: {tampered_sha256}")
    assert tampered_sha256 != orig_sha256, "Tampering failed to alter SHA-256 digest!"

    logger.info(f"Verifying tampered temporary copy against on-chain record...")
    verif_tampered = verify_model_registration(
        filepath=temp_copy_path,
        model_id=model_id,
        record_store=deploy_store,
        bc_client=bc_client,
    )
    logger.info(f"Tampered copy verification status: {verif_tampered['status']} (Verified: {verif_tampered['verified']})")
    assert verif_tampered["status"] == "TAMPER_DETECTED"
    assert verif_tampered["verified"] is False
    assert verif_tampered["on_chain_verified"] is True

    # Clean up temporary copy
    if temp_copy_path.exists():
        temp_copy_path.unlink()
        logger.info(f"Deleted temporary artifact copy: {temp_copy_path}")

    # 6. Verify original file is bit-for-bit identical to original
    final_orig_sha256 = compute_file_sha256(fed_path)
    assert final_orig_sha256 == orig_sha256, "CRITICAL ERROR: Original federated model artifact was modified!"
    logger.info("Confirmed: Original federated model artifact is 100% unmodified and intact.")

    # 7. Check total models registered on-chain
    total_models = bc_client.get_total_models_on_chain()
    logger.info(f"Total models registered on-chain: {total_models}")

    # 8. Retrieve complete on-chain model record
    on_chain_record = bc_client.get_model_record_on_chain(model_id)
    logger.info(f"Retrieved on-chain record: {on_chain_record}")

    audit_summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "chain_id": bc_client.chain_id,
        "rpc_url": bc_client.rpc_url,
        "contract_address": bc_client.contract_address,
        "deployer_address": reg_result.get("submitter"),
        "total_models_on_chain": total_models,
        "registration_transaction": {
            "model_id": model_id,
            "sha256_hash": orig_sha256,
            "tx_hash": reg_result.get("tx_hash"),
            "block_number": reg_result.get("block_number"),
            "gas_used": reg_result.get("gas_used"),
            "status": "CONFIRMED_ON_CHAIN",
        },
        "duplicate_registration_test": {
            "model_id": model_id,
            "properly_rejected": duplicate_rejected,
            "rejection_reason": dup_attempt.get("reason"),
            "status": dup_attempt.get("status"),
        },
        "authentic_verification": {
            "model_id": model_id,
            "status": verif_authentic["status"],
            "verified": verif_authentic["verified"],
            "verification_source": verif_authentic["verification_source"],
            "on_chain_verified": verif_authentic["on_chain_verified"],
            "block_timestamp": verif_authentic["on_chain_timestamp"],
            "registered_submitter": verif_authentic["on_chain_submitter"],
        },
        "tamper_detection_test": {
            "model_id": model_id,
            "tampered_sha256": tampered_sha256,
            "status": verif_tampered["status"],
            "verified": verif_tampered["verified"],
            "verification_source": verif_tampered["verification_source"],
            "tamper_detected_successfully": (verif_tampered["status"] == "TAMPER_DETECTED"),
        },
        "original_artifact_integrity": {
            "artifact_file": str(fed_path.name),
            "pre_test_hash": orig_sha256,
            "post_test_hash": final_orig_sha256,
            "unaltered": (orig_sha256 == final_orig_sha256),
        },
    }

    report_path = deployment_dir / "on_chain_verification_record.json"
    save_metrics(audit_summary, report_path)
    logger.info(f"Saved complete on-chain verification record to: {report_path}")

    return audit_summary


if __name__ == "__main__":
    run_blockchain_validation()
