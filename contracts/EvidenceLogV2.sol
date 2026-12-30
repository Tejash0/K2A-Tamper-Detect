// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// @title EvidenceLogV2
/// @notice Seals batches of continuous 10-second CCTV segments (Rows) per camera:
///         one Merkle root per batch is stored, and the rows themselves are emitted.
/// @dev ML-DSA batch signatures are verified off-chain against the camera's pqKeyHash;
///      the chain stores only keccak256 of the signature (pqSigHash). The leaf and
///      tree rules must stay byte-identical to k2a/record.py.
contract EvidenceLogV2 {
    struct Row {
        uint64 seq;
        uint64 startMs;
        uint32 durationMs;
        uint8 eventFlag;
        bytes32 sha256;
        bytes32[2] k2a; // the 64-byte perceptual hash
    }

    struct Camera {
        bytes32 pqKeyHash;
        address submitter;
        bool active;
        uint64 lastBatchNo;
        uint64 lastSeq;
        uint64 lastEndMs;
    }

    struct Batch {
        bytes32 root;
        uint64 sealedAt;
        uint32 rowCount;
        uint64 firstSeq;
    }

    uint256 public constant MAX_ROWS = 512;
    uint64 public constant MAX_CLOCK_SKEW_MS = 3_600_000;

    address public immutable admin;

    mapping(bytes32 => Camera) public cameras;
    mapping(bytes32 cameraId => mapping(uint64 batchNo => Batch)) internal batches;

    event CameraRegistered(bytes32 indexed cameraId, bytes32 pqKeyHash, address submitter);
    event CameraActiveSet(bytes32 indexed cameraId, bool active);
    event BatchSealed(
        bytes32 indexed cameraId,
        uint64 indexed batchNo,
        bytes32 root,
        bytes32 pqSigHash,
        bytes32 swVersion,
        Row[] rows
    );
    event GapDeclared(bytes32 indexed cameraId, uint64 afterSeq, uint64 fromMs, uint64 toMs, uint8 reason);

    error NotAdmin();
    error ZeroCameraId();
    error ZeroSubmitter();
    error ZeroPqKeyHash();
    error CameraAlreadyRegistered(bytes32 cameraId);
    error UnknownCamera(bytes32 cameraId);
    error NotSubmitter();
    error CameraInactive(bytes32 cameraId);
    error EmptyBatch();
    error TooManyRows(uint256 count);
    error BadBatchNo(uint64 expected, uint64 got);
    error BadSeq(uint256 index, uint64 expected, uint64 got);
    error ZeroDuration(uint256 index);
    error ZeroSha256(uint256 index);
    error BadEventFlag(uint256 index, uint8 flag);
    error TimeDiscontinuity(uint256 index, uint64 expected, uint64 got);
    error ZeroPqSigHash();
    error NoTimeReference();
    error GapNotForward(uint64 lastEndMs, uint64 toMs);
    error FromTheFuture(uint64 endMs, uint256 limit);

    constructor() {
        admin = msg.sender;
    }

    modifier onlyAdmin() {
        if (msg.sender != admin) revert NotAdmin();
        _;
    }

    function registerCamera(bytes32 cameraId, bytes32 pqKeyHash, address submitter) external onlyAdmin {
        if (cameraId == bytes32(0)) revert ZeroCameraId();
        if (submitter == address(0)) revert ZeroSubmitter();
        if (pqKeyHash == bytes32(0)) revert ZeroPqKeyHash();
        Camera storage cam = cameras[cameraId];
        if (cam.submitter != address(0)) revert CameraAlreadyRegistered(cameraId);
        cam.pqKeyHash = pqKeyHash;
        cam.submitter = submitter;
        cam.active = true;
        emit CameraRegistered(cameraId, pqKeyHash, submitter);
    }

    function setCameraActive(bytes32 cameraId, bool active) external onlyAdmin {
        Camera storage cam = cameras[cameraId];
        if (cam.submitter == address(0)) revert UnknownCamera(cameraId);
        cam.active = active;
        emit CameraActiveSet(cameraId, active);
    }

    function sealBatch(
        bytes32 cameraId,
        uint64 batchNo,
        Row[] calldata rows,
        bytes32 pqSigHash,
        bytes32 swVersion
    ) external {
        Camera storage cam = _submitterCamera(cameraId);
        uint256 n = rows.length;
        if (n == 0) revert EmptyBatch();
        if (n > MAX_ROWS) revert TooManyRows(n);
        uint64 lastBatchNo = cam.lastBatchNo;
        if (batchNo != lastBatchNo + 1) revert BadBatchNo(lastBatchNo + 1, batchNo);

        uint64 expectedSeq = cam.lastSeq + 1;
        uint64 expectedStart = cam.lastEndMs;
        bytes32[] memory nodes = new bytes32[](n);
        for (uint256 i = 0; i < n; ++i) {
            Row calldata r = rows[i];
            if (r.seq != expectedSeq) revert BadSeq(i, expectedSeq, r.seq);
            if (r.durationMs == 0) revert ZeroDuration(i);
            if (r.eventFlag > 2) revert BadEventFlag(i, r.eventFlag);
            // A zero k2a stays legal: black footage can hash to zero.
            if (r.sha256 == bytes32(0)) revert ZeroSha256(i);
            // The first batch of a camera may start at any time.
            if ((i > 0 || lastBatchNo > 0) && r.startMs != expectedStart) {
                revert TimeDiscontinuity(i, expectedStart, r.startMs);
            }
            ++expectedSeq;
            expectedStart = r.startMs + r.durationMs;
            nodes[i] = leafHash(cameraId, r);
        }
        _notInFuture(expectedStart);
        if (pqSigHash == bytes32(0)) revert ZeroPqSigHash();

        // Pairwise, left to right, in place; an odd last node is carried up unchanged.
        for (uint256 len = n; len > 1; len = (len + 1) / 2) {
            for (uint256 i = 0; i < len / 2; ++i) {
                nodes[i] = _hashPair(nodes[2 * i], nodes[2 * i + 1]);
            }
            if (len % 2 == 1) nodes[len / 2] = nodes[len - 1];
        }
        bytes32 root = nodes[0];

        batches[cameraId][batchNo] = Batch(root, uint64(block.timestamp), uint32(n), rows[0].seq);
        cam.lastBatchNo = batchNo;
        cam.lastSeq = expectedSeq - 1;
        cam.lastEndMs = expectedStart;
        emit BatchSealed(cameraId, batchNo, root, pqSigHash, swVersion, rows);
    }

    /// @notice The only legal way to skip time; seq numbers never skip.
    function declareGap(bytes32 cameraId, uint64 toMs, uint8 reason) external {
        Camera storage cam = _submitterCamera(cameraId);
        if (cam.lastBatchNo == 0) revert NoTimeReference();
        uint64 fromMs = cam.lastEndMs;
        if (toMs <= fromMs) revert GapNotForward(fromMs, toMs);
        _notInFuture(toMs);
        cam.lastEndMs = toMs;
        emit GapDeclared(cameraId, cam.lastSeq, fromMs, toMs, reason);
    }

    function leafHash(bytes32 cameraId, Row calldata row) public pure returns (bytes32) {
        return keccak256(
            abi.encode(cameraId, row.seq, row.startMs, row.durationMs, row.eventFlag, row.sha256, row.k2a)
        );
    }

    function getBatch(bytes32 cameraId, uint64 batchNo) external view returns (Batch memory) {
        return batches[cameraId][batchNo];
    }

    function verifySegment(
        bytes32 cameraId,
        uint64 batchNo,
        Row calldata row,
        bytes32[] calldata proof
    ) external view returns (bool) {
        bytes32 root = batches[cameraId][batchNo].root;
        if (root == bytes32(0)) return false;
        bytes32 node = leafHash(cameraId, row);
        for (uint256 i = 0; i < proof.length; ++i) {
            node = _hashPair(node, proof[i]);
        }
        return node == root;
    }

    function _submitterCamera(bytes32 cameraId) private view returns (Camera storage cam) {
        cam = cameras[cameraId];
        if (cam.submitter == address(0)) revert UnknownCamera(cameraId);
        if (msg.sender != cam.submitter) revert NotSubmitter();
        if (!cam.active) revert CameraInactive(cameraId);
    }

    /// @dev Footage cannot end in the future; this also stops a declareGap(type(uint64).max)
    ///      from bricking the camera through uint64 overflow. Computed in uint256 so it cannot overflow.
    function _notInFuture(uint64 endMs) private view {
        uint256 limit = block.timestamp * 1000 + MAX_CLOCK_SKEW_MS;
        if (endMs > limit) revert FromTheFuture(endMs, limit);
    }

    function _hashPair(bytes32 a, bytes32 b) private pure returns (bytes32) {
        return uint256(a) < uint256(b) ? keccak256(abi.encodePacked(a, b)) : keccak256(abi.encodePacked(b, a));
    }
}
