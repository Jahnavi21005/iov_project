"""
Deployment script for ModelRegistry smart contract on local Anvil Ethereum network.
Compiles blockchain/contracts/ModelRegistry.sol using solc 0.8.20 and deploys
using disposable local Anvil development accounts.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import solcx
from web3 import Web3

from src import config
from src.utils import ensure_dir, save_metrics, setup_logger

logger = setup_logger("contract_deployer")

# Disposable Anvil development Account #0
DEFAULT_ANVIL_RPC = "http://127.0.0.1:8545"
DEFAULT_CHAIN_ID = 1337
DEFAULT_DEV_PRIVATE_KEY = (
    "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
)
SOLC_VERSION = "0.8.20"


def compile_model_registry() -> Dict[str, Any]:
    """
    Compile blockchain/contracts/ModelRegistry.sol with Solc 0.8.20.
    Returns dictionary with ABI and Bytecode.
    """
    contract_file = config.CONTRACTS_DIR / "ModelRegistry.sol"
    if not contract_file.exists():
        raise FileNotFoundError(f"Contract file not found at: {contract_file}")

    logger.info(f"Compiling {contract_file} using solc version {SOLC_VERSION}...")
    
    # Ensure solc is installed
    installed = solcx.get_installed_solc_versions()
    installed_strs = [str(v) for v in installed]
    if SOLC_VERSION not in installed_strs:
        logger.info(f"Installing solc {SOLC_VERSION}...")
        solcx.install_solc(SOLC_VERSION)

    solcx.set_solc_version(SOLC_VERSION)
    compiled = solcx.compile_files(
        [str(contract_file)],
        solc_version=SOLC_VERSION,
        output_values=["abi", "bin", "metadata"],
    )

    contract_key = None
    for k in compiled.keys():
        if "ModelRegistry" in k:
            contract_key = k
            break

    if not contract_key:
        raise ValueError(f"Could not locate ModelRegistry in compilation outputs: {list(compiled.keys())}")

    abi = compiled[contract_key]["abi"]
    bytecode = compiled[contract_key]["bin"]

    logger.info(f"Compilation successful! ABI entries: {len(abi)}, Bytecode length: {len(bytecode)} characters.")
    return {
        "contract_name": "ModelRegistry",
        "contract_file": str(contract_file),
        "solc_version": SOLC_VERSION,
        "abi": abi,
        "bytecode": bytecode,
    }


def deploy_model_registry(
    rpc_url: str = DEFAULT_ANVIL_RPC,
    chain_id: int = DEFAULT_CHAIN_ID,
    private_key: str = DEFAULT_DEV_PRIVATE_KEY,
    output_dir: Path = None,
) -> Dict[str, Any]:
    """
    Deploys ModelRegistry contract to the specified EVM RPC endpoint.
    """
    if output_dir is None:
        output_dir = config.ARTIFACTS_DIR / "blockchain_deployment"
    ensure_dir(output_dir)

    # 1. Compile contract
    compilation_result = compile_model_registry()
    abi = compilation_result["abi"]
    bytecode = compilation_result["bytecode"]

    # Save compiled contract artifact
    contract_artifact_path = output_dir / "ModelRegistry.json"
    save_metrics(compilation_result, contract_artifact_path)
    logger.info(f"Saved compiled contract artifact to {contract_artifact_path}")

    # 2. Connect to Web3 provider
    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise ConnectionError(
            f"Unable to connect to local Ethereum node at '{rpc_url}'. "
            "Please ensure Anvil is running (e.g., .\\tools\\bin\\anvil.exe --port 8545 --chain-id 1337)."
        )

    network_chain_id = w3.eth.chain_id
    logger.info(f"Connected to Ethereum node: Chain ID {network_chain_id}")
    if network_chain_id != chain_id:
        logger.warning(f"Target chain ID ({chain_id}) differs from network chain ID ({network_chain_id}). Using {network_chain_id}.")
        chain_id = network_chain_id

    # 3. Prepare account
    account = w3.eth.account.from_key(private_key)
    deployer_address = account.address
    deployer_balance = w3.eth.get_balance(deployer_address)
    logger.info(f"Deployer account: {deployer_address} (Balance: {w3.from_wei(deployer_balance, 'ether')} ETH)")

    # 4. Construct deployment transaction
    contract_factory = w3.eth.contract(abi=abi, bytecode=bytecode)
    nonce = w3.eth.get_transaction_count(deployer_address)

    construct_tx = contract_factory.constructor().build_transaction({
        "from": deployer_address,
        "nonce": nonce,
        "gas": 3000000,
        "gasPrice": w3.eth.gas_price,
        "chainId": chain_id,
    })

    # 5. Sign and send transaction
    signed_tx = w3.eth.account.sign_transaction(construct_tx, private_key=private_key)
    tx_hash = w3.eth.send_raw_transaction(signed_tx.raw_transaction)
    logger.info(f"Deployment transaction broadcasted. Tx Hash: {tx_hash.hex()}")

    # 6. Wait for transaction receipt
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=60)
    if receipt.status != 1:
        raise RuntimeError(f"Contract deployment transaction reverted! Receipt: {receipt}")

    deployed_address = receipt.contractAddress
    logger.info(f"Contract ModelRegistry deployed successfully at address: {deployed_address}")
    logger.info(f"Block Number: {receipt.blockNumber}, Gas Used: {receipt.gasUsed}")

    # 7. Verify deployed contract on-chain
    deployed_contract = w3.eth.contract(address=deployed_address, abi=abi)
    owner = deployed_contract.functions.owner().call()
    total_models = deployed_contract.functions.getTotalModels().call()
    is_deployer_authorized = deployed_contract.functions.authorizedAggregators(deployer_address).call()

    logger.info(f"Verified on-chain contract state:")
    logger.info(f"  Owner: {owner}")
    logger.info(f"  Total Models: {total_models}")
    logger.info(f"  Deployer Authorized: {is_deployer_authorized}")

    deployment_record = {
        "status": "DEPLOYED",
        "contract_name": "ModelRegistry",
        "contract_address": deployed_address,
        "deployer_address": deployer_address,
        "transaction_hash": tx_hash.hex(),
        "block_number": receipt.blockNumber,
        "gas_used": receipt.gasUsed,
        "gas_price_wei": construct_tx["gasPrice"],
        "chain_id": chain_id,
        "rpc_url": rpc_url,
        "solc_version": SOLC_VERSION,
        "owner": owner,
        "initial_total_models": total_models,
        "deployed_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract_artifact_file": str(contract_artifact_path.resolve()),
    }

    metadata_path = output_dir / "deployment_metadata.json"
    save_metrics(deployment_record, metadata_path)
    logger.info(f"Saved deployment metadata to {metadata_path}")

    # Update/create root .env file
    env_path = PROJECT_ROOT / ".env"
    env_content = f"""# =====================================================================
# Privacy-Preserving Misbehavior Detection in IoV
# Active Environment Configuration
# Deployed Local Anvil Blockchain
# =====================================================================

RAW_DATA_FILENAME=DoS_dataset.csv
TARGET_COLUMN=Flag
TEST_SIZE=0.20
RANDOM_STATE=42
STRATIFY=True

CENTRALIZED_MODEL_TYPE=random_forest
RF_N_ESTIMATORS=100
RF_MAX_DEPTH=15

NUM_CLIENTS=3
FL_ROUNDS=3
FL_SERVER_ADDRESS=127.0.0.1:8080
FL_LOCAL_EPOCHS=1
FL_BATCH_SIZE=64
FL_LEARNING_RATE=0.01

# --- Blockchain Model Registry Settings ---
BLOCKCHAIN_RPC_URL={rpc_url}
CONTRACT_ADDRESS={deployed_address}
WALLET_PRIVATE_KEY={private_key}
CHAIN_ID={chain_id}
"""
    with open(env_path, "w", encoding="utf-8") as f:
        f.write(env_content)
    logger.info(f"Updated .env with CONTRACT_ADDRESS={deployed_address}")

    return deployment_record


if __name__ == "__main__":
    deploy_model_registry()
