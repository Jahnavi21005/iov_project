"""
Unified Demo Launcher for Privacy-Preserving IoV Misbehavior Detection.
Performs pre-flight checks (model, pipeline, Anvil blockchain, deployed contract),
starts the FastAPI backend server on 127.0.0.1:8000, and opens the interactive dashboard.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config

BANNER = r"""
=============================================================================
  PRIVACY-PRESERVING MISBEHAVIOR DETECTION IN INTERNET OF VEHICLES (IoV)
  Federated Learning (FedAvg/FedProx) + Ethereum Blockchain Registry Demo
=============================================================================
"""


def perform_preflight_checks() -> bool:
    print("\n[+] Running pre-flight diagnostic checks...")

    # 1. Check ML Model & Preprocessing Pipeline Artifacts
    if not config.FEDERATED_MODEL_PATH.exists():
        print(f"[-] ERROR: Federated model artifact missing at '{config.FEDERATED_MODEL_PATH}'")
        print("    Please ensure training artifacts are generated or restored.")
        return False
    print(f"[OK] Federated model verified: {config.FEDERATED_MODEL_PATH.name}")

    if not config.PIPELINE_FILE.exists():
        print(f"[-] ERROR: Preprocessing pipeline missing at '{config.PIPELINE_FILE}'")
        print("    Please run preprocessing first: python src/preprocess.py")
        return False
    print(f"[OK] Preprocessing pipeline verified: {config.PIPELINE_FILE.name}")

    # 2. Check Dashboard Static Assets
    dashboard_dir = PROJECT_ROOT / "dashboard"
    if not (dashboard_dir / "index.html").exists():
        print(f"[-] ERROR: Dashboard HTML not found in '{dashboard_dir}'")
        return False
    print(f"[OK] Dashboard UI assets verified: {dashboard_dir.name}")

    # 3. Check Blockchain RPC & Deployed Contract
    try:
        from web3 import Web3

        w3 = Web3(Web3.HTTPProvider(config.BLOCKCHAIN_RPC_URL))
        if w3.is_connected():
            chain_id = w3.eth.chain_id
            print(f"[OK] Connected to local Ethereum node (RPC: {config.BLOCKCHAIN_RPC_URL}, Chain ID: {chain_id})")

            contract_addr = config.CONTRACT_ADDRESS
            if contract_addr and w3.is_address(contract_addr):
                code = w3.eth.get_code(w3.to_checksum_address(contract_addr))
                if len(code) > 0:
                    print(f"[OK] ModelRegistry contract verified on-chain ({contract_addr}, {len(code)} bytes bytecode)")
                else:
                    print(f"[!] WARNING: Contract address '{contract_addr}' has no bytecode on chain {chain_id}.")
                    print("    If Anvil was restarted, redeploy the contract with:")
                    print("      python src/deploy_contract.py\n")
            else:
                print(f"[!] WARNING: Valid CONTRACT_ADDRESS is not configured in .env.")
                print("    To deploy ModelRegistry to your local node, run:")
                print("      python src/deploy_contract.py\n")
        else:
            print(f"[!] NOTICE: Local Ethereum blockchain is currently offline at '{config.BLOCKCHAIN_RPC_URL}'.")
            print("    The dashboard will run in offline simulation mode for inference.")
            print("    To enable live on-chain anchoring and verification, start Anvil in another terminal:")
            print("      .\\tools\\bin\\anvil.exe --port 8545 --chain-id 1337\n")
    except Exception as e:
        print(f"[!] Blockchain check warning: {e}")

    return True


def open_browser_delayed(url: str, delay_seconds: float = 1.2):
    """
    Open web browser to dashboard after giving uvicorn a moment to bind the port.
    """
    def _open():
        time.sleep(delay_seconds)
        print(f"[+] Opening interactive dashboard at: {url}")
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_open, daemon=True).start()


def main():
    print(BANNER)

    # Perform preflight diagnostics
    checks_passed = perform_preflight_checks()
    if not checks_passed:
        print("\n[-] Pre-flight checks failed. Please resolve above issues.")
        sys.exit(1)

    host = "127.0.0.1"
    port = 8000
    dashboard_url = f"http://{host}:{port}/dashboard/"

    print("=" * 77)
    print(f" Starting FastAPI Server on http://{host}:{port}")
    print(f" Interactive Dashboard:  {dashboard_url}")
    print(f" API Documentation:      http://{host}:{port}/docs")
    print("=" * 77)
    print("\nPress Ctrl+C to terminate the demonstration server.\n")

    # Schedule browser opening
    open_browser_delayed(dashboard_url, delay_seconds=1.2)

    # Launch Uvicorn
    import uvicorn
    uvicorn.run("src.api:app", host=host, port=port, log_level="info", reload=False)


if __name__ == "__main__":
    main()
