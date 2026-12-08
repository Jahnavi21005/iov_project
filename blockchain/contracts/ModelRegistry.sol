// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title ModelRegistry
 * @dev Immutable on-chain registry for cryptographic SHA-256 hashes of trained IoV misbehavior detection models.
 *
 * CRITICAL ARCHITECTURAL GUARANTEE:
 * Neither raw vehicular CAN bus logs nor large model weight binaries are stored on-chain.
 * Only cryptographic digests (SHA-256), training round metadata identifiers, and timestamps
 * are anchored to ensure auditability, tamper-resistance, and non-repudiation across the IoV network.
 */
contract ModelRegistry {
    // Contract deployer / consortium authority
    address public owner;

    // Struct to store model verification metadata
    struct ModelRecord {
        string modelId;
        string modelHash;        // SHA-256 hex digest
        string metadataURI;      // IPFS or external URI pointing to audit/metrics summary
        uint256 timestamp;       // Block timestamp of registration
        address submitter;       // OBU or FL Aggregator address
        bool exists;
    }

    // Mapping from modelId => ModelRecord
    mapping(string => ModelRecord) private _models;

    // List of registered model IDs for enumeration
    string[] private _modelIds;

    // Authorized aggregator nodes permitted to register federated rounds
    mapping(address => bool) public authorizedAggregators;

    // Events
    event ModelRegistered(
        string indexed modelIdIndexed,
        string modelId,
        string modelHash,
        address indexed submitter,
        uint256 timestamp
    );

    event AggregatorAuthorizationUpdated(address indexed aggregator, bool authorized);
    event OwnershipTransferred(address indexed previousOwner, address indexed newOwner);

    modifier onlyOwner() {
        require(msg.sender == owner, "ModelRegistry: caller is not the owner");
        _;
    }

    modifier onlyAuthorized() {
        require(
            msg.sender == owner || authorizedAggregators[msg.sender],
            "ModelRegistry: caller is not authorized to register models"
        );
        _;
    }

    constructor() {
        owner = msg.sender;
        authorizedAggregators[msg.sender] = true;
        emit OwnershipTransferred(address(0), msg.sender);
    }

    /**
     * @dev Authorize or revoke an aggregation node (e.g., Roadside Unit or Consortium Server).
     */
    function setAggregatorAuthorization(address aggregator, bool authorized) external onlyOwner {
        require(aggregator != address(0), "ModelRegistry: invalid aggregator address");
        authorizedAggregators[aggregator] = authorized;
        emit AggregatorAuthorizationUpdated(aggregator, authorized);
    }

    /**
     * @dev Register a new trained model SHA-256 hash.
     * @param modelId Unique identifier for the model (e.g. 'centralized_rf_v1' or 'fl_round_3').
     * @param modelHash SHA-256 hash string of the model artifact file.
     * @param metadataURI Optional URI linking to performance metrics or training provenance.
     */
    function registerModel(
        string calldata modelId,
        string calldata modelHash,
        string calldata metadataURI
    ) external onlyAuthorized {
        require(bytes(modelId).length > 0, "ModelRegistry: modelId cannot be empty");
        require(bytes(modelHash).length == 64, "ModelRegistry: SHA-256 hash must be 64 characters");
        require(!_models[modelId].exists, "ModelRegistry: modelId already registered (immutable)");

        ModelRecord memory newRecord = ModelRecord({
            modelId: modelId,
            modelHash: modelHash,
            metadataURI: metadataURI,
            timestamp: block.timestamp,
            submitter: msg.sender,
            exists: true
        });

        _models[modelId] = newRecord;
        _modelIds.push(modelId);

        emit ModelRegistered(modelId, modelId, modelHash, msg.sender, block.timestamp);
    }

    /**
     * @dev Verify if a locally computed file hash matches the on-chain recorded digest.
     * @param modelId Model identifier to check.
     * @param modelHash SHA-256 hash to test against the registered digest.
     * @return matches True if modelId exists and hashes match exactly.
     * @return timestamp Block timestamp of registration.
     * @return submitter Submitter address that registered the model.
     */
    function verifyModel(
        string calldata modelId,
        string calldata modelHash
    ) external view returns (bool matches, uint256 timestamp, address submitter) {
        ModelRecord memory record = _models[modelId];
        if (!record.exists) {
            return (false, 0, address(0));
        }

        bool hashesMatch = keccak256(bytes(record.modelHash)) == keccak256(bytes(modelHash));
        return (hashesMatch, record.timestamp, record.submitter);
    }

    /**
     * @dev Retrieve complete details for a registered model.
     */
    function getModelRecord(string calldata modelId)
        external
        view
        returns (
            string memory id,
            string memory hashDigest,
            string memory metadataURI,
            uint256 timestamp,
            address submitter
        )
    {
        require(_models[modelId].exists, "ModelRegistry: model not registered");
        ModelRecord memory record = _models[modelId];
        return (
            record.modelId,
            record.modelHash,
            record.metadataURI,
            record.timestamp,
            record.submitter
        );
    }

    /**
     * @dev Returns total number of registered models.
     */
    function getTotalModels() external view returns (uint256) {
        return _modelIds.length;
    }

    /**
     * @dev Transfer contract ownership to a new address.
     */
    function transferOwnership(address newOwner) external onlyOwner {
        require(newOwner != address(0), "ModelRegistry: new owner is the zero address");
        emit OwnershipTransferred(owner, newOwner);
        owner = newOwner;
    }
}
