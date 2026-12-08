"""
Blockchain Model Registry Interface and Artifact Integrity Verifier.
Computes cryptographic SHA-256 digests of trained models, provides local integrity
auditing against tampering, and defines a Web3 interface for on-chain anchoring.

CRITICAL ARCHITECTURAL GUARANTEE & DISCLAIMER:
1. Neither raw vehicular CAN bus logs nor model weight binaries are stored on-chain.
   Only SHA-256 cryptographic digests, timestamps, and authorized submitter addresses
   are anchored.
2. A cryptographic hash verifies solely that the file artifact is bit-for-bit identical
   to the registered copy (tamper detection). It does NOT prove model accuracy,
   generalization safety, or mathematical correctness of the federated training process.
3. If no live EVM node is active, registrations are strictly labeled as
   LOCAL_SIMULATION_OFFLINE. No fake transaction hashes or contract addresses are generated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.utils import ensure_dir, save_metrics, setup_logger

logger = setup_logger("blockchain_registry")

# Optional Web3 import
try:
    from web3 import Web3
    WEB3_AVAILABLE = True
except ImportError:
    WEB3_AVAILABLE = False


def compute_file_sha256(filepath: Union[str, Path], chunk_size: int = 65536) -> str:
    """
    Compute SHA-256 cryptographic digest of a file artifact in chunks.
    Guarantees deterministic, streaming hashing even for large binary artifacts.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Target artifact does not exist: {path}")

    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_artifact_integrity(
    filepath: Union[str, Path],
    expected_hash: str,
) -> Tuple[bool, str]:
    """
    Compare current file SHA-256 hash against an expected hash digest.
    """
    current_hash = compute_file_sha256(filepath)
    is_valid = current_hash.lower() == expected_hash.strip().lower()
    return is_valid, current_hash


class LocalHashRecordStore:
    """
    Maintains an offline JSON ledger of registered model hashes for auditing
    and tamper verification when an external blockchain node is not active.
    """

    def __init__(self, record_path: Union[str, Path] = config.MODEL_REGISTRY_RECORD_PATH):
        self.record_path = Path(record_path)

    def load_records(self) -> Dict[str, Any]:
        if not self.record_path.exists():
            return {"registered_models": {}}
        try:
            with open(self.record_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"registered_models": {}}

    def record_hash(
        self,
        model_id: str,
        artifact_path: Union[str, Path],
        sha256_hash: str,
        submitter: str = "local_obu_authority",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        records = self.load_records()
        entry = {
            "model_id": model_id,
            "artifact_path": str(Path(artifact_path).resolve()),
            "artifact_filename": Path(artifact_path).name,
            "sha256_hash": sha256_hash,
            "submitter": submitter,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "registry_mode": "LOCAL_SIMULATION_OFFLINE",
            "on_chain_transaction_occurred": False,
            "metadata": metadata or {},
        }
        records["registered_models"][model_id] = entry
        save_metrics(records, self.record_path)
        logger.info(f"Recorded hash for '{model_id}' in local audit store: {self.record_path}")
        return entry

    def get_record(self, model_id: str) -> Optional[Dict[str, Any]]:
        records = self.load_records()
        return records.get("registered_models", {}).get(model_id)


class BlockchainModelRegistry:
    """
    Web3.py client interface for interacting with ModelRegistry.sol.
    Only claims on-chain anchoring when a live EVM node and deployed contract exist.
    """

    MINIMAL_ABI = [
        {
            "inputs": [
                {"internalType": "string", "name": "modelId", "type": "string"},
                {"internalType": "string", "name": "modelHash", "type": "string"},
                {"internalType": "string", "name": "metadataURI", "type": "string"},
            ],
            "name": "registerModel",
            "outputs": [],
            "stateMutability": "nonpayable",
            "type": "function",
        },
        {
            "inputs": [
                {"internalType": "string", "name": "modelId", "type": "string"},
                {"internalType": "string", "name": "modelHash", "type": "string"},
            ],
            "name": "verifyModel",
            "outputs": [
                {"internalType": "bool", "name": "matches", "type": "bool"},
                {"internalType": "uint256", "name": "timestamp", "type": "uint256"},
                {"internalType": "address", "name": "submitter", "type": "address"},
            ],
            "stateMutability": "view",
            "type": "function",
        },
        {
            "inputs": [{"internalType": "string", "name": "modelId", "type": "string"}],
            "name": "getModelRecord",
            "outputs": [
                {"internalType": "string", "name": "id", "type": "string"},
                {"internalType": "string", "name": "hashDigest", "type": "string"},
                {"internalType": "string", "name": "metadataURI", "type": "string"},
                {"internalType": "uint256", "name": "timestamp", "type": "uint256"},
                {"internalType": "address", "name": "submitter", "type": "address"},
            ],
            "stateMutability": "view",
            "type": "function",
        },
        {
            "inputs": [],
            "name": "getTotalModels",
            "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
            "stateMutability": "view",
            "type": "function",
        },
        {
            "inputs": [],
            "name": "owner",
            "outputs": [{"internalType": "address", "name": "", "type": "address"}],
            "stateMutability": "view",
            "type": "function",
        },
    ]

    def __init__(
        self,
        rpc_url: Optional[str] = None,
        contract_address: Optional[str] = None,
        private_key: Optional[str] = None,
        chain_id: Optional[int] = None,
        abi: Optional[list] = None,
    ):
        self.rpc_url = rpc_url or config.BLOCKCHAIN_RPC_URL
        self.contract_address = contract_address or config.CONTRACT_ADDRESS
        self.private_key = private_key or config.WALLET_PRIVATE_KEY
        self.chain_id = chain_id or config.CHAIN_ID
        self.web3 = None

        # Load full ABI from compiled artifact if available
        self.abi = abi
        if self.abi is None:
            compiled_artifact = config.ARTIFACTS_DIR / "blockchain_deployment" / "ModelRegistry.json"
            if compiled_artifact.exists():
                try:
                    with open(compiled_artifact, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        self.abi = data.get("abi", self.MINIMAL_ABI)
                except Exception:
                    self.abi = self.MINIMAL_ABI
            else:
                self.abi = self.MINIMAL_ABI

        if WEB3_AVAILABLE:
            try:
                self.web3 = Web3(Web3.HTTPProvider(self.rpc_url))
            except Exception as e:
                logger.warning(f"Could not initialize Web3 provider for '{self.rpc_url}': {e}")

    def is_connected(self) -> bool:
        """
        Check if connection to Ethereum / EVM RPC node is healthy.
        """
        if not WEB3_AVAILABLE or self.web3 is None:
            return False
        try:
            return bool(self.web3.is_connected())
        except Exception:
            return False

    def get_contract(self):
        """
        Return web3 contract instance if connected and valid address configured.
        """
        if not self.is_connected() or not self.contract_address:
            return None
        if not self.web3.is_address(self.contract_address):
            return None
        checksum_addr = self.web3.to_checksum_address(self.contract_address)
        return self.web3.eth.contract(address=checksum_addr, abi=self.abi)

    def register_on_chain(
        self,
        model_id: str,
        model_hash: str,
        metadata_uri: str = "",
    ) -> Dict[str, Any]:
        """
        Submit a model registration transaction to the deployed smart contract.
        Requires active node, contract address, and private key.
        Guarantees that on_chain_transaction_occurred is True ONLY IF receipt status is 1.
        """
        if not self.is_connected():
            return {
                "status": "FAILED",
                "on_chain_transaction_occurred": False,
                "reason": f"Web3 node at '{self.rpc_url}' is not reachable.",
            }

        if not self.contract_address or not self.web3.is_address(self.contract_address):
            return {
                "status": "FAILED",
                "on_chain_transaction_occurred": False,
                "reason": "Valid CONTRACT_ADDRESS is not configured in .env.",
            }

        if not self.private_key:
            return {
                "status": "FAILED",
                "on_chain_transaction_occurred": False,
                "reason": "WALLET_PRIVATE_KEY is not configured for signing transactions.",
            }

        try:
            contract = self.get_contract()
            if contract is None:
                return {
                    "status": "FAILED",
                    "on_chain_transaction_occurred": False,
                    "reason": "Contract instantiation failed.",
                }

            account = self.web3.eth.account.from_key(self.private_key)
            nonce = self.web3.eth.get_transaction_count(account.address)

            # Estimate gas with safe headroom
            try:
                estimated_gas = contract.functions.registerModel(model_id, model_hash, metadata_uri).estimate_gas({
                    "from": account.address
                })
                gas_limit = int(estimated_gas * 1.25)
            except Exception:
                gas_limit = 500000

            tx = contract.functions.registerModel(model_id, model_hash, metadata_uri).build_transaction({
                "from": account.address,
                "nonce": nonce,
                "gas": gas_limit,
                "gasPrice": self.web3.eth.gas_price,
                "chainId": self.chain_id,
            })

            signed_tx = self.web3.eth.account.sign_transaction(tx, private_key=self.private_key)
            tx_hash = self.web3.eth.send_raw_transaction(signed_tx.raw_transaction)
            receipt = self.web3.eth.wait_for_transaction_receipt(tx_hash, timeout=60)

            tx_hash_hex = tx_hash.hex()
            if not tx_hash_hex.startswith("0x"):
                tx_hash_hex = f"0x{tx_hash_hex}"

            if receipt.status != 1:
                return {
                    "status": "REVERTED",
                    "on_chain_transaction_occurred": False,
                    "reason": f"Transaction reverted on chain (status 0).",
                    "tx_hash": tx_hash_hex,
                    "block_number": receipt.blockNumber,
                    "gas_used": receipt.gasUsed,
                    "contract_address": self.contract_address,
                    "chain_id": self.chain_id,
                }

            return {
                "status": "SUCCESS",
                "on_chain_transaction_occurred": True,
                "tx_hash": tx_hash_hex,
                "contract_address": self.contract_address,
                "block_number": receipt.blockNumber,
                "gas_used": receipt.gasUsed,
                "chain_id": self.chain_id,
                "submitter": account.address,
            }
        except Exception as e:
            return {
                "status": "FAILED",
                "on_chain_transaction_occurred": False,
                "reason": f"Transaction failed: {str(e)}",
            }

    def verify_on_chain(
        self,
        model_id: str,
        model_hash: str,
    ) -> Dict[str, Any]:
        """
        Call on-chain verifyModel view function.
        Returns:
            matches: True if modelId exists and hashes match exactly.
            timestamp: Registration block timestamp.
            submitter: Submitter address.
            exists: True if modelId is registered on chain.
        """
        contract = self.get_contract()
        if contract is None:
            return {
                "connected": False,
                "exists": False,
                "matches": False,
                "timestamp": 0,
                "submitter": None,
                "reason": "EVM node not reachable or contract address invalid.",
            }

        try:
            matches, timestamp, submitter = contract.functions.verifyModel(model_id, model_hash).call()
            exists = (timestamp > 0) or (submitter != "0x0000000000000000000000000000000000000000")
            return {
                "connected": True,
                "exists": exists,
                "matches": bool(matches),
                "timestamp": timestamp,
                "submitter": submitter,
                "contract_address": self.contract_address,
                "chain_id": self.chain_id,
            }
        except Exception as e:
            return {
                "connected": True,
                "exists": False,
                "matches": False,
                "timestamp": 0,
                "submitter": None,
                "reason": f"verifyModel call failed: {str(e)}",
            }

    def get_model_record_on_chain(self, model_id: str) -> Optional[Dict[str, Any]]:
        """
        Call on-chain getModelRecord view function to retrieve full record.
        """
        contract = self.get_contract()
        if contract is None:
            return None
        try:
            rec = contract.functions.getModelRecord(model_id).call()
            return {
                "model_id": rec[0],
                "model_hash": rec[1],
                "metadata_uri": rec[2],
                "timestamp": rec[3],
                "submitter": rec[4],
            }
        except Exception as e:
            logger.debug(f"getModelRecord call failed for '{model_id}': {e}")
            return None

    def get_total_models_on_chain(self) -> Optional[int]:
        """
        Return the total count of models registered in the smart contract.
        """
        contract = self.get_contract()
        if contract is None:
            return None
        try:
            return contract.functions.getTotalModels().call()
        except Exception as e:
            logger.debug(f"getTotalModels call failed: {e}")
            return None


def register_model_artifact(
    filepath: Union[str, Path],
    model_id: Optional[str] = None,
    submitter: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    record_store: Optional[LocalHashRecordStore] = None,
    bc_client: Optional[BlockchainModelRegistry] = None,
) -> Dict[str, Any]:
    """
    1. Compute SHA-256 hash of target artifact file.
    2. Register in local store (audit ledger).
    3. Check blockchain connection:
       - If node online & configured: register on-chain, record real tx_hash.
       - If node offline: label strictly as LOCAL_SIMULATION_OFFLINE, tx_hash = None.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")

    mid = model_id or path.stem
    sha256 = compute_file_sha256(path)
    sub = submitter or "IoV_Consortium_Aggregator"

    # 1. Local Store
    store = record_store or LocalHashRecordStore()
    local_entry = store.record_hash(mid, path, sha256, submitter=sub, metadata=metadata)

    # 2. Blockchain Client Check
    client = bc_client or BlockchainModelRegistry()
    is_live = client.is_connected()

    tx_info = None
    if is_live and client.contract_address:
        logger.info(f"Live Ethereum node detected. Submitting transaction to ModelRegistry at {client.contract_address}...")
        tx_info = client.register_on_chain(mid, sha256)
        if tx_info.get("status") == "SUCCESS" and tx_info.get("on_chain_transaction_occurred"):
            registry_mode = "ON_CHAIN_ETHEREUM"
        else:
            registry_mode = "LOCAL_SIMULATION_OFFLINE"
            logger.warning(f"On-chain registration unsuccessful: {tx_info.get('reason')}. Fallback active.")
    else:
        registry_mode = "LOCAL_SIMULATION_OFFLINE"
        logger.info("No live blockchain node running or contract not configured. Labeled strictly as LOCAL_SIMULATION_OFFLINE.")

    result = {
        "model_id": mid,
        "artifact_path": str(path.resolve()),
        "artifact_filename": path.name,
        "sha256_hash": sha256,
        "submitter": sub,
        "timestamp_utc": local_entry["timestamp_utc"],
        "registry_mode": registry_mode,
        "on_chain_transaction_occurred": bool(tx_info and tx_info.get("on_chain_transaction_occurred")),
        "contract_address": tx_info.get("contract_address") if tx_info else None,
        "tx_hash": tx_info.get("tx_hash") if tx_info else None,
        "block_number": tx_info.get("block_number") if tx_info else None,
        "gas_used": tx_info.get("gas_used") if tx_info else None,
        "chain_id": tx_info.get("chain_id") if tx_info else None,
        "tx_details": tx_info if (tx_info and tx_info.get("on_chain_transaction_occurred")) else None,
        "disclaimer": (
            "Cryptographic hash registration guarantees bit-level tamper detection "
            "against unauthorized file modifications. It does NOT prove model accuracy, "
            "safety, or correctness of the training process."
        ),
    }

    print("\n" + "=" * 70)
    print(" MODEL INTEGRITY REGISTRATION")
    print("=" * 70)
    print(f" Model ID                     : {mid}")
    print(f" Artifact File                : {path.name}")
    print(f" SHA-256 Digest               : {sha256}")
    print(f" Registry Mode                : {registry_mode}")
    print(f" On-Chain Transaction Occurred: {result['on_chain_transaction_occurred']}")
    print(f" Contract Address             : {result['contract_address'] or 'None (Offline Simulation)'}")
    print(f" Transaction Hash             : {result['tx_hash'] or 'None (Offline Simulation)'}")
    if result["block_number"]:
        print(f" Block Number                 : {result['block_number']}")
        print(f" Gas Used                     : {result['gas_used']}")
        print(f" Chain ID                     : {result['chain_id']}")
    print("=" * 70 + "\n")

    return result


def verify_model_registration(
    filepath: Union[str, Path],
    model_id: str,
    record_store: Optional[LocalHashRecordStore] = None,
    bc_client: Optional[BlockchainModelRegistry] = None,
) -> Dict[str, Any]:
    """
    Verify model artifact by reading registered hash (from on-chain smart contract
    if active, and falling back to local audit store) and comparing against current file hash.
    Detects:
    - VERIFIED: unchanged authentic model
    - TAMPER_DETECTED: model modified or corrupted
    - UNKNOWN_MODEL_ID: model ID was never registered
    - MISSING_FILE: candidate artifact file does not exist
    """
    path = Path(filepath)
    if not path.exists():
        msg = f"Candidate artifact file does not exist: {path}"
        logger.error(msg)
        return {
            "status": "MISSING_FILE",
            "model_id": model_id,
            "target_path": str(path),
            "verified": False,
            "reason": msg,
        }

    current_hash = compute_file_sha256(path)
    client = bc_client or BlockchainModelRegistry()
    store = record_store or LocalHashRecordStore()

    # Attempt on-chain verification first if live node & contract are present
    on_chain_data = None
    if client.is_connected() and client.contract_address:
        on_chain_res = client.verify_on_chain(model_id, current_hash)
        if on_chain_res.get("connected") and on_chain_res.get("exists"):
            on_chain_data = on_chain_res

    if on_chain_data is not None:
        # Genuine On-Chain Verification
        is_match = on_chain_data["matches"]
        rec = client.get_model_record_on_chain(model_id)
        expected_hash = rec["model_hash"] if rec else (current_hash if is_match else "unknown_on_chain_hash")
        verification_status = "VERIFIED" if is_match else "TAMPER_DETECTED"
        verification_source = "ON_CHAIN_ETHEREUM"

        result = {
            "status": verification_status,
            "verified": is_match,
            "model_id": model_id,
            "artifact_file": path.name,
            "current_sha256_hash": current_hash,
            "registered_sha256_hash": expected_hash,
            "verification_source": verification_source,
            "on_chain_verified": True,
            "on_chain_timestamp": on_chain_data["timestamp"],
            "on_chain_submitter": on_chain_data["submitter"],
            "contract_address": on_chain_data.get("contract_address"),
            "chain_id": on_chain_data.get("chain_id"),
            "registry_mode": "ON_CHAIN_ETHEREUM",
            "verification_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "integrity_verdict": (
                "[PASSED - ON-CHAIN] File matches the on-chain recorded cryptographic hash bit-for-bit."
                if is_match
                else "[FAILED - ON-CHAIN] TAMPER DETECTED: Current hash differs from on-chain registered digest!"
            ),
        }
    else:
        # Local JSON Fallback Store
        record = store.get_record(model_id)
        if record is None:
            msg = f"Model ID '{model_id}' is not registered on-chain or in local registry."
            logger.warning(msg)
            return {
                "status": "UNKNOWN_MODEL_ID",
                "model_id": model_id,
                "verified": False,
                "reason": msg,
            }

        expected_hash = record["sha256_hash"]
        is_match = current_hash.lower() == expected_hash.lower()
        verification_status = "VERIFIED" if is_match else "TAMPER_DETECTED"
        verification_source = "LOCAL_FALLBACK_STORE"

        result = {
            "status": verification_status,
            "verified": is_match,
            "model_id": model_id,
            "artifact_file": path.name,
            "current_sha256_hash": current_hash,
            "registered_sha256_hash": expected_hash,
            "verification_source": verification_source,
            "on_chain_verified": False,
            "registered_timestamp_utc": record.get("timestamp_utc"),
            "registered_submitter": record.get("submitter"),
            "registry_mode": record.get("registry_mode", "LOCAL_SIMULATION_OFFLINE"),
            "verification_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "integrity_verdict": (
                "[PASSED - LOCAL] File matches the locally registered cryptographic hash bit-for-bit."
                if is_match
                else "[FAILED - LOCAL] TAMPER DETECTED: Current hash differs from registered digest!"
            ),
        }

    print("\n" + "=" * 70)
    print(" MODEL ARTIFACT INTEGRITY AUDIT")
    print("=" * 70)
    print(f" Model ID            : {model_id}")
    print(f" Target File         : {path.name}")
    print(f" Verification Source : {result['verification_source']}")
    print(f" Current Hash        : {current_hash}")
    print(f" Registered Hash     : {result['registered_sha256_hash']}")
    print(f" On-Chain Verified   : {result.get('on_chain_verified', False)}")
    if result.get("on_chain_verified"):
        print(f" Submitter Address   : {result.get('on_chain_submitter')}")
        print(f" Block Timestamp     : {result.get('on_chain_timestamp')}")
    print(f" Verification        : {result['integrity_verdict']}")
    print("=" * 70 + "\n")

    return result


def run_full_verification_pipeline() -> Dict[str, Any]:
    """
    Executes the full integrity pipeline:
    1. Registers federated_model.joblib.
    2. Registers centralized_model.joblib if available.
    3. Verifies unchanged federated model (expected to PASS).
    4. Saves report to artifacts/blockchain_verification_report.json.
    """
    fed_path = config.FEDERATED_MODEL_PATH
    if not fed_path.exists():
        raise FileNotFoundError(f"Federated model artifact not found at '{fed_path}'. Run FL first.")

    # 1. Register Federated Model
    reg_res = register_model_artifact(
        filepath=fed_path,
        model_id="federated_fedavg_v1",
        submitter="OBU_Consortium_Aggregator_Node",
        metadata={
            "description": "Federated Learning SGDClassifier (FedAvg) over 3 vehicular clients",
            "training_samples": 720000,
            "test_samples": 180000,
        },
    )

    # 2. Register Centralized RF Model if present
    cent_path = config.CENTRALIZED_MODEL_PATH
    cent_reg = None
    if cent_path.exists():
        cent_reg = register_model_artifact(
            filepath=cent_path,
            model_id="centralized_rf_v1",
            submitter="Central_Server_Authority",
            metadata={"description": "Centralized RandomForestClassifier baseline"},
        )

    # 3. Verify Authenticity of Unchanged Federated Model
    verif_res = verify_model_registration(
        filepath=fed_path,
        model_id="federated_fedavg_v1",
    )

    report = {
        "pipeline_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "registry_type": reg_res["registry_mode"],
        "blockchain_node_connected": BlockchainModelRegistry().is_connected(),
        "disclaimer": (
            "Cryptographic hashing guarantees bit-level tamper detection against "
            "unauthorized binary modifications. It does not certify training correctness "
            "or adversarial robustness."
        ),
        "registrations": {
            "federated_model": reg_res,
            "centralized_model": cent_reg,
        },
        "verification_audit": {
            "model_tested": "federated_fedavg_v1",
            "test_type": "AUTHENTIC_UNCHANGED_ARTIFACT",
            "verdict": verif_res["status"],
            "hash_matches": verif_res["verified"],
            "details": verif_res,
        },
    }

    ensure_dir(config.ARTIFACTS_DIR)
    save_metrics(report, config.BLOCKCHAIN_VERIFICATION_REPORT_PATH)
    logger.info(f"Saved blockchain verification report to: {config.BLOCKCHAIN_VERIFICATION_REPORT_PATH}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Blockchain Model Registry and Integrity Verifier")
    parser.add_argument("--register", type=str, help="Path to artifact file to register")
    parser.add_argument("--model-id", type=str, default=None, help="Identifier for the model")
    parser.add_argument("--submitter", type=str, default=None, help="Authorized submitter address/identifier")
    parser.add_argument("--verify", type=str, help="Path to artifact file to verify")
    parser.add_argument("--run-pipeline", action="store_true", help="Run full registration & verification pipeline")
    args = parser.parse_args()

    if args.run_pipeline:
        try:
            run_full_verification_pipeline()
        except Exception as e:
            logger.error(str(e))
            sys.exit(1)
    elif args.register:
        try:
            register_model_artifact(args.register, model_id=args.model_id, submitter=args.submitter)
        except Exception as e:
            logger.error(str(e))
            sys.exit(1)
    elif args.verify:
        mid = args.model_id or Path(args.verify).stem
        res = verify_model_registration(args.verify, model_id=mid)
        sys.exit(0 if res.get("verified") else 1)
    else:
        # Default action: run the complete pipeline for existing artifacts
        try:
            run_full_verification_pipeline()
        except Exception as e:
            logger.error(str(e))
            sys.exit(1)


if __name__ == "__main__":
    main()
