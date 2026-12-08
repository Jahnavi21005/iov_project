# Blockchain Model Registry for IoV Misbehavior Detection

This directory contains the smart contract architecture for anchoring machine learning model integrity in an Internet of Vehicles (IoV) environment.

## Architectural Security Principles

1. **Zero Raw CAN Data On-Chain:**
   Vehicular CAN bus logs are high-frequency, safety-critical, and privacy-sensitive. Storing raw frames on a public or consortium blockchain violates data privacy regulations and incurs exorbitant gas overhead.
2. **Zero Model Weight Storage On-Chain:**
   Machine learning model weights (megabytes to gigabytes) are too large for on-chain storage.
3. **Cryptographic Integrity Anchoring:**
   Only the cryptographic digest (**SHA-256**) of finalized model artifacts (`centralized_model.joblib`, `federated_model.joblib`), along with training round IDs, timestamps, and validator addresses, are anchored on-chain. This provides an immutable audit trail guaranteeing non-repudiation and immediate detection of tampering or adversarial poisoning.

---

## Smart Contract Specification: `ModelRegistry.sol`

- **Solidity Version:** `^0.8.20`
- **Key Functions:**
  - `registerModel(string modelId, string modelHash, string metadataURI)`: Registers a 64-character SHA-256 hash. Can only be invoked by authorized consortium nodes/aggregators.
  - `verifyModel(string modelId, string modelHash)`: Free read-only view function that checks whether a candidate file's SHA-256 digest matches the on-chain record.
  - `getModelRecord(string modelId)`: Returns complete audit provenance (submitter address, block timestamp, hash).
  - `setAggregatorAuthorization(address aggregator, bool authorized)`: Consortium governance access control.

---

## Deployment Options

### Option A: Local Devnet (Hardhat / Ganache / Anvil)

1. **Launch a local node:**
   ```bash
   # If using Hardhat:
   npx hardhat node

   # Or if using Anvil (Foundry):
   anvil
   ```
2. **Deploy the contract:**
   Compile and deploy `ModelRegistry.sol` using standard deploy scripts or Remix IDE connected to `localhost:8545`.
3. **Configure environment:**
   In your root `.env` file, configure:
   ```env
   BLOCKCHAIN_RPC_URL=http://127.0.0.1:8545
   CONTRACT_ADDRESS=0xYourDeployedContractAddressHere
   WALLET_PRIVATE_KEY=0xYourLocalDevPrivateKeyHere
   CHAIN_ID=1337
   ```

### Option B: Remix IDE (Quickest Interactive Test)

1. Open [https://remix.ethereum.org](https://remix.ethereum.org).
2. Load `blockchain/contracts/ModelRegistry.sol`.
3. Compile with Solidity compiler `0.8.20` or higher.
4. In the "Deploy & Run Transactions" tab, select "Remix VM" or "Injected Provider (MetaMask)".
5. Deploy `ModelRegistry`.

---

## Python Verification Workflow

Once deployed, the Python module `src/blockchain_registry.py` interacts automatically with the contract:

```bash
# Verify local artifact integrity
python src/blockchain_registry.py --verify artifacts/centralized_model.joblib

# Hash and anchor artifact (will register on-chain if RPC node is running, or record to local ledger if offline)
python src/blockchain_registry.py --hash artifacts/centralized_model.joblib --model-id centralized_rf_v1
```
