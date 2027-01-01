# K2A - blockchain-anchored perceptual hashing for CCTV evidence

An edge camera agent records video as consecutive segments with a 10-second target length.
Each segment gets a row: SHA-256 of the bytes and a 512-bit perceptual hash of the content (pHash per frame, with a majority vote over every 1.25 s).
The camera signs every row and every batch with ML-DSA-44 (FIPS 204, quantum-safe).
One Merkle root per batch is sealed on the `EvidenceLogV2` contract; when capture resumes after a time discontinuity, the edge declares the gap on-chain.
A verification server answers one question about an uploaded file: which recorded segment is this, and how far can that be trusted?

Read [what K2A does and does not detect](#what-k2a-does-and-does-not-detect) before calling this tamper detection.

## How it fits together

```
camera -> edge/ (ffmpeg, 10 s segments, signed logbook) -> EvidenceLogV2 (one Merkle root per batch)
              |                                                  |
              +-- signed batches, flagged videos, alerts -->  server/ (indexer, /api/verify, /api/live)
                                                                 |
                                                         frontend/ (Live, Verify, Chain)
```

| Part | Path | Port | Does |
|---|---|---|---|
| Shared package | `k2a/` | - | the perceptual hash (`phash.py`), the older K2A hashes v1 (frozen, paper 1) to v3, row format, Merkle tree, ML-DSA, PyAV decoder, contract ABI |
| Edge agent | `edge/` | - | ffmpeg capture into 10 s segments, signed SQLite logbook, outbox that seals batches on-chain, motion or person detector, backup to the server |
| Server | `server/` | 8600 | FastAPI: chain indexer, edge backups, `/api/verify`, `/api/chain`, `/api/health`, `/api/live` (WebSocket) |
| Frontend | `frontend/` | 5173 | React pages Live, Verify, Chain. Vite proxies `/api` (and the WebSocket) to :8600 |
| Contracts | `contracts/` | 8545 (local chain) | `EvidenceLogV2.sol` (this system), `EvidenceLog.sol` (V1, paper 1) |

## Requirements

| Tool | Version | Why |
|---|---|---|
| uv | any recent | Python 3.13 env from `pyproject.toml` |
| Node.js | 22 (`.nvmrc`) | Hardhat; `dev.sh` and `smoke.sh` switch to it through nvm if `~/.nvm/nvm.sh` exists, otherwise the `node` on `PATH` must be 22 |
| ffmpeg | on `PATH`, built with `libx264` | capture, segmenting, re-encodes in the smoke test |
| jq, curl | on `PATH` | `dev.sh` and `smoke.sh` |
| NTP-synchronised clock | `timedatectl` reports `NTPSynchronized=yes` | the edge refuses to start without it, whatever the source; `dev.sh up` stops at camera registration |

`test_videos/` (UCF-Crime clips, not in git) holds the fixtures: `smoke.sh` needs `Shoplifting/Shoplifting003_x264.mp4` (or a clip passed as its argument) and `Normal_Videos_for_Event_Recognition/Normal_Videos_015_x264.mp4`; the slow tests need the 60 clips of `experiments/results.csv`.
A `file:` source can be any local video.

## Setup

```bash
uv sync --all-extras                    # extras: exp (experiments), edge, server
npm install && (cd frontend && npm install)
```

## Run the stack

```bash
./dev.sh up file:$PWD/test_videos/Shoplifting/Shoplifting003_x264.mp4
./dev.sh status
./dev.sh logs edge                      # or chain | server | frontend; Ctrl-C to leave
./dev.sh down
```

`up` starts a fresh local Hardhat chain, deploys `EvidenceLogV2`, registers camera `cam-01`, then starts the server, the edge agent and the UI.
With no argument it records from the camera (`v4l2:/dev/video0`); `lavfi:<graph>` is a synthetic source.
Open http://localhost:5173.
Two environment variables tune `up`: `SEAL_ROWS` (rows per batch, default 6, about one batch a minute with 10 s segments) and `DETECTOR=person|motion|none` (default `person`).
A batch closes when it holds `SEAL_ROWS` rows, or earlier at a capture discontinuity or a clean shutdown.

Every `up` wipes `.dev/edge-data` and `.dev/server-data`: signatures are bound to one deployment, and each `up` is a new one.

Recorded segments are in `.dev/edge-data/segments/`.
A segment's row reaches the server only after its batch closes (about a minute in the demo) and is then backed up or indexed from the chain.
Until then the server cannot match that segment, though the upload may still match a similar segment the server already holds.
To verify a file from the command line while the stack runs:

```bash
curl -s -F "file=@clip.mp4" http://127.0.0.1:8600/api/verify | jq
```

## Verification results

Only an exact SHA-256 match with a valid seal proves where a file came from. Every other result is perceptual similarity: it says what recorded footage the file looks like, never that it is that footage. The response says which with `basis` (`sha256` or `perceptual`), and every perceptual result starts its `notes` with that statement.

| `verdict` | `basis` | Meaning |
|---|---|---|
| `exact` | `sha256` | SHA-256 of the whole upload matches a recorded segment. Exact matches win, ignore the `camera` and time hints, and are not decoded (`file.frames` and `file.duration_s` are null) |
| `content_match` | `perceptual` | Looks like one continuous stretch of one camera's recording: every comparable part within the match threshold (a distance of 161 per 10 s, see below), nothing recorded skipped, every matched run unambiguous and with enough change over time (below). A re-encode or a trimmed copy looks like this. **It does not mean "not edited": short edits can go unnoticed** |
| `edited` | `perceptual` | Looks like recorded footage with changes: footage skipped (`match.recording`), `foreign` or `altered` spans, or a jump to another camera or back in time |
| `ambiguous` | `perceptual` | Other recorded footage (another camera, or a time at least 1.25 s away) looks about as similar (within a distance of 161 per 10 s on the same stretch, over half of its evidence), and nothing else locates it |
| `inconclusive` | `perceptual` | Similar to recorded footage, but not even the similarity is settled: too little change over time (a static or quiet scene looks like other times of the same camera), parts not verified, many frames that do not look like the ones around them (another video may be mixed in), the file goes on past what was examined, or a search budget was reached (`notes` says which) |
| `no_match` | `perceptual` | Nothing that passes the `camera` and time hints looks like 2.5 s or more of the upload; uploads under 2.5 s never compare |

An upload that matches no recorded bytes and does not decode as video gets HTTP 422. `camera` and `from_ms`/`to_ms` filter the perceptual search.

| `trust` | Meaning |
|---|---|
| `sealed` | The row is Merkle-proven under an indexed on-chain root, the backed-up camera public key hashes to the camera's registered on-chain key hash, and the camera's deployment-bound ML-DSA batch signature verifies and hashes to the on-chain `pqSigHash` |
| `signed` | No seal is proven, but the row is in an edge backup and its camera signature verifies with that registered key |
| `unknown` | Neither is proven, or key material is missing; `notes` says why. A stored signature that does not verify, or a seal that disagrees with the camera's batch signature, adds a `TAMPER WARNING`: a discrepancy in the stored records or the seal, not a finding about the video's content |

Trust always describes a stored row, never the uploaded file. With `basis: sha256` the upload is that row's file. With `basis: perceptual` it is the trust of the reference row the upload looks like: the top-level `trust` of a `content_match` or `edited` is the weakest among its `matched` and `partial` spans, and for other verdicts it is `unknown`. Trust is attached only if the stored row is still the matched one (every committed field: seq, start, duration, event flag, SHA-256, k2a).
The verifier checks the ML-DSA signature off-chain; the contract only authorises the camera's submitter and records the signature hash in its `BatchSealed` event.
The submitter's Ethereum key never makes a row `sealed`: it is not the camera and it is not quantum-safe.

**Distance.** A bit of the upload that differs from the recording counts 0 to 15, by how clearly the upload's own frames agree on it; `distance` is the sum. 161 per 10 s is therefore about 11 clear bits of 512. The limit was fixed on development clips and passed an exam on 159 clips new to this hash (`experiments/phash_verifier.md`).

### Spans: what the upload looks like, stretch by stretch

`match.spans` is one ordered partition of the upload, with no holes or overlaps (`server/verify.py`, `match`, explains the algorithm):

| Span `type` | Meaning |
|---|---|
| `matched` | Looks like a whole recorded segment |
| `partial` | Looks like part of a recorded segment (a trimmed end, or the side of a cut) |
| `altered` | Sits where a recorded segment belongs on both sides' alignment, but clearly differs from it at every plausible offset of those anchors: a 1.25 s bucket over a distance of 219, or 2.5 s or more averaging 185 per bucket (a third more than the most any honest copy of the development clips was off). Only those buckets are altered, not the whole segment |
| `foreign` | Looks like nothing recorded: 3.75 s or more that clearly differs (as for `altered`) from the recording along every neighbouring alignment, after a complete search. A stretch only just over the threshold is `unresolved`, never `foreign` |
| `unresolved` | No evidence either way: too short to compare, similar without enough change over time, between edits, or not examined |

`match.recording` lists what the recording holds that the upload skips, at the place in the upload where it is skipped: `missing` (a known row's footage), `gap` (between consecutive seqs, so nothing was recorded) and `unindexed` (a seq hole: the store lacks those rows, so what was there is unknown).

Each span has `upload_from_s`/`upload_to_s` (seconds from the upload's earliest frame), `camera`, `seq`, `source`, `record_from_s`/`record_to_s` (from the segment's first frame, within its duration), `offset_s` (upload time of the segment's first frame) and `offset_range_s` (the offsets that fit about as well), `distance` and `buckets` (the distance over the 1.25 s buckets compared), and its own `trust` and `pq_signature`.

When nothing in the upload can be placed (`ambiguous`, or `inconclusive` with no placed stretch), `places` lists the recorded times its longest similar stretch could be from, as at most 20 ranges in all; a recording gap under 1.25 s does not split a range. `more_places` is true when that list may not be complete. It is similarity, like the verdict: those rows get no trust label.

Temporal evidence: a matched run must reproduce at least 15 of the recording's bit changes between consecutive buckets, and 8 per 10 s of its length. A static or quiet scene looks like the same camera at other times; only the changes tell the times apart. In the exam, 638 uploads of other times of the same clip gave no `content_match` and no `edited`; one more clip, a web video that replays its own footage, was left out of that count beforehand. Cases from one clip are in `tests/fixtures/same_camera_negatives.json`.

Limits (the settings were fixed on development clips and the exam then tested the verdicts, not each setting; those of the checks for mixed-in frames and flicker were chosen on development and exam clips and tested on 112 others):

- It describes similarity; it does not detect tampering in general. A change within the threshold (an overlay, a few frames, a short cut) looks matched. In the exam 81 of 158 copies with 1 s replaced were a `content_match`, and none was found.
- At least 2 whole buckets (2.5 s) are needed to compare. Slivers under 1.25 s at edges and junctions are `unresolved` and do not block a `content_match`, unless a whole bucket compared there failed. So a small change (up to a distance of 219) within the first or last 1.25 s can pass as `content_match` when a slightly shifted offset explains the rest; that stretch is then shown as `unresolved`.
- Offsets are only about as precise as `offset_range_s`, which widens wherever the fit is flat, and can be two frames off even then: around a change in the picture the upload's frames disagree, and a slightly wrong offset costs little. In the exam 72 of the uploads with a known truth named footage they do not hold (95 with K2A v3). Offset shifts that every plausible offset puts under 1.25 s (a short edit, or playback a few per cent slower or faster) are reported as unresolved, not as cuts or repeats; skipped footage is given as bounds.
- One archive holds one perceptual hash: rows carry no hash version of their own (their batch's `sw_version` does), so rows of the older 256-bit hashes (`v2d`, `v3np`) cannot be mixed in; they are 32 bytes long, and the server refuses to start on a database that holds them. The edge refuses to append to a logbook of another hash.
- Only the first 10 minutes of an upload are compared, decoding stops after 60 s of work, at most 100,000 different candidate rows are read, and comparisons, alignments and votes are capped; any cap that could hide similar footage makes the result `inconclusive` (or leaves it `ambiguous`) with a "search incomplete" note.

## Tests

```bash
uv run pytest -q                        # fast set; slow, live and chain tests are opt-in markers
npx hardhat test                        # under Node 22; with nvm, first: source ~/.nvm/nvm.sh && nvm use 22
uv run ruff check k2a edge server tests scripts
uv run ruff format --check k2a edge server tests scripts
(cd frontend && npx vite build)
scripts/smoke.sh                        # whole stack on a recorded clip, about 2-3 min
```

`smoke.sh` needs an idle dev stack: it refuses to start if one is already running (`./dev.sh down` first), and it tears down only a stack it started itself. Interrupting it while the stack is still starting can leave services running; `./dev.sh down` stops them.
It passes only if a batch is sealed, a person alert reaches `/api/live`, a recorded segment verifies as `exact` + `sealed` and its CRF-28 re-encode as `content_match` + `sealed` (both with `pq_signature` `valid`), and 10 s of an unrelated clip as `no_match`. It then cuts five exports of the live recording with `experiments/make_exports.py` (exact, CRF 28, trimmed at both ends, a cut segment, a splice) and fails if any verdict is outside its expected set.

## What K2A does and does not detect

### K2A v1 (paper 1, `k2a/hash_v1.py`)

Measured over 60 UCF-Crime clips (`experiments/results.csv`):

| Change | Mean K2A distance (of 64 bits) | Above the 8-bit threshold |
|---|---|---|
| Re-encoding (CRF 28) | 0.58 | No, by design |
| Frame deletion (one frame at 40%, x264) | 0.58 | No |
| Frame deletion (one frame at 40%, mp4v) | 0.67 | No |
| Brightness (+0.3 EQ) | 27.73 (s.d. 10.87) | Yes, 57 of 60 clips |
| Text overlay | 1.33 | No |
| Two unrelated videos | 28.68 (s.d. 7.70) | 1,756 of 1,770 pairs; overlaps the brightness range |

- Of paper 1's three tamper types (frame deletion, brightness, text overlay; re-encoding is the benign control), it detects only brightness. It does not detect localised edits, frame deletion or overlays.
- Deleting one frame under x264 has the same mean distance as a benign re-encode (0.583 bits, equal per clip in 34 of 60 clips), so the two cannot be told apart. pHash (0.42) and dHash (0.43) miss it too.
- Deepfake and frame-substitution detection are untested.
- Thresholding against the constant 128 collapses entropy on dark footage: 22.35 set bits of 64 on average over all 60 clips, minimum 1. 14 of the 1,770 unrelated pairs (0.8 per cent) fall at or below the 8-bit threshold.
- d' between brightened copies and unrelated clips is 0.10 for K2A, against 9.61 for pHash and 7.48 for dHash. The large brightness distance is decorrelation, not detection.
- The threshold comes from the same 60 clips, so every rate is in-sample.

### K2A v2 (`k2a/hash_v2.py`, replaced by v3)

256 bits per 10 s segment: 8 buckets of 1.25 s, 32 bits each, anchored to presentation time.
The default variant `d` compares the mean of each 8x8 block's two diagonals with 128 and with the same mean of the next block in its row (wrapping around).
On dark footage it sets more bits than absolute thresholds alone: 68.7 of 256 on average against 25.8 for variant `a`.
On the first 10 s of the 20 darkest clips, with a libx264 CRF-28 re-encode (`experiments/v2_precheck.md`): re-encode distance mean 0.8, max 5; unrelated pairs min 19; no unrelated pair within 8 bits.
The iteration-2 ROC study over all 60 clips (`experiments/roc_v2.md`) gave it no threshold under the registered rule (zero matches between different clips in leave-one-category-out, false-accept rate at most 0.1 %): different clips collided under simulated low light, and pairs of segments from one static scene pushed the false-accept rate over the cap even at 1 bit.

### K2A v3 (`k2a/hash_v3.py`, replaced by pHash with a vote)

The same 8 buckets and 256-bit digest; only the 32 bits per frame change.
The variant used, `norm.128.nb.plus`, first stretches each 32x32 frame between its 2nd and 98th luma percentiles, then takes each 8x8 block's mean over its two centre rows and two centre columns (the "+" cross), and compares it with 128 and with the next block in its row.
It was picked from 48 grid variants on the 60 development clips (`experiments/roc_v3_dev.md`), with its threshold fixed at 2 bits before the held-out run (`experiments/roc_v3_dev_registration.json`). One held-out clip, `Arson023`, had been opened earlier to count set bits; no distances were computed on it.
On 180 unseen UCF-Crime clips (`experiments/roc_v3_heldout.md`, 1,224,468 negative pairs) it passed: no pair of different clips within 2 bits; false-accept rate 0.07 %, all of it from segments of the same static clip (856 of 6,060 same-clip pairs); 85.2 % of benign copies (CRF 23, CRF 28, half size) matched, 81.8 % on dark footage.
The 512-bit pHash also passed, matching 96.2 %, but needed a wider on-chain field; a 256-bit DCT variant failed.
On the same held-out clips the whole verifier called no benign copy `edited` and matched no other time of the same clip, but 39 % of benign copies came back `ambiguous`, mostly still scenes (`experiments/heldout_verifier.md`). On 160 more new clips it again called no benign copy `edited` and left 36 % `ambiguous`; it matched another time of the same clip in 3 of 652 uploads, all from one web video that plays its footage twice (`experiments/heldout2_verifier.md`).

### pHash with a weighted vote (this system, `k2a/phash.py`)

pHash is a known, published hash, not one of ours: a frame is shrunk to 32x32 pixels, and each of the 8x8 lowest frequencies of its DCT gives one bit, above their median or not.
A segment holds 8 buckets of 1.25 s, and each of a bucket's 64 bits is the majority of its frames: 512 bits per 10 s.
The verifier counts a differing bit by how clear the majority is in the copy. Voting and weighting unreliable bits are known ideas too.

Why it replaced K2A v3: at equal size pHash matched more copies than K2A (`experiments/search_results.md`, `experiments/compare.md`). Both then went through the same verifier on the same 158 clips, new to pHash but used once before for K2A v3 (`experiments/phash_verifier.md`):

| Exam | K2A v3, 256 bits | pHash with the vote, 512 bits |
|---|---|---|
| Honest copies matched (of 1,422) | 665 (46.8 %) | 903 (63.5 %) |
| Honest copies called `edited` | 0 | 0 |
| Another clip, or another time of the same clip, matched | 0 | 0 |
| Copies with a known edit called `edited` (of 948) | 301 (31.8 %) | 371 (39.1 %) |
| Copies with a known edit that pass as `content_match` (of 948) | 38 (4.0 %) | **107 (11.3 %)** |

- The last row is what got worse. Nearly all of it is copies with 1 s replaced.
- A third of honest copies are still not matched, mostly still scenes, where several times fit equally well.
- Frames of another video mixed into a copy, or another video shown in turn with its own negative, make the votes unclear and would score too well. The verifier looks for both and answers `inconclusive`. In the final check on 112 other clips none of 1,904 such copies of 17 kinds was a `content_match` (76 with K2A v3). If a bit more than half of every 1.25 s is real, the vote follows that half: 10 of 224 such copies passed (8 with K2A v3). Fewer than about one foreign frame in five can escape too (`experiments/mixed_frames.md`, `experiments/flicker.md`).
- Those checks can hold back an honest copy as `inconclusive`: 1 of 1,008 in that check, 3 of 112 copies with simulated low light (noise in a dark picture looks like jumps), and footage in which the whole picture moves fast for 10 s on end (a patrolling or vehicle camera). Real night footage was not tested.
- All clips are from UCF-Crime; no real camera footage was tested.

The hash matches a copy back to its recorded segment (`content_match`, perceptual similarity, not proof of origin). It is not a tamper detector.

## Contracts

| Contract | Use | Where |
|---|---|---|
| `EvidenceLogV2.sol` | This system. Cameras registered by an admin; a submitter seals batches of rows (max 512); gaps are declared on-chain | Local Hardhat (`dev.sh`). Gas per hour of footage, estimated from one warm batch on in-process Hardhat (`experiments/gas_v2.txt`): 7.43M (1 min batches), 2.97M (10 min), 2.64M (1 h); 4 to 13 % more than with the 32-byte hash |
| `EvidenceLog.sol` | V1, cited by paper 1 | Polygon Amoy (chainId 80002), [`0x1721939863cb1a54cC712C03dc828D8751FA109F`](https://amoy.polygonscan.com/address/0x1721939863cb1a54cC712C03dc828D8751FA109F), block 44,795,368 |

The V1 deployment record and its compiled artifact are tracked in `ignition/deployments/chain-80002/`, so the deployed bytecode can be checked against the build.

## Layout

| Path | What |
|---|---|
| `k2a/` | Shared package used by edge, server and experiments |
| `edge/`, `edge.example.toml` | Camera agent and its config |
| `server/`, `server.example.toml` | Verification server and its config |
| `frontend/` | React UI |
| `contracts/`, `ignition/`, `test/` | Solidity, deploy modules, Hardhat tests |
| `tests/` | pytest suite |
| `scripts/` | `register_camera.py`, `smoke.sh`, `bench.py` (speed of each step; results in `experiments/speed.md`), gas scripts, `export_abi.py` |
| `models/yolov8n-320.onnx` | Person detector |
| `experiments/` | Paper 1 harness (`results.csv` is ground truth), the v2 pre-check, `make_exports.py` (edited copies of recorded footage: trims, cuts, splice, replace, re-encodes, photometric, each with a ground-truth `expected/<name>.json` computed from the applied edits, never from the verifier), and the iteration-2 study: `harness.py` and `analyze.py` (`roc_v2.md`, `roc_v3_dev.md`, `roc_v3_heldout.md`, each with a provenance record) and the held-out clip lists `heldout_manifest.csv` and `heldout2_manifest.csv`. The search for a better hash (`search_results.md`), the exam of the present one (`phash_verifier.md`) and the check of the whole system against it (`system_verify.py`, `mixed_frames.md`); programs of finished studies are in the tag `k2a-v3-final` |
| `dev.sh` | Local stack up/down |

## Paper

Paper 1 (K2A v1) was accepted at ICNSBT 2026 as paper 162. Its LaTeX source lives one directory above this repo and is not part of it.
The git tag `paper1-final` marks the code as it was before the v2 overhaul.

## Licence

`models/yolov8n-320.onnx` is exported from Ultralytics YOLOv8n weights, which are AGPL-3.0.
Anything that distributes the model must meet AGPL-3.0 terms.
