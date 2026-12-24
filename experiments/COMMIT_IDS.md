# Old and new commit ids

On 2026-12-24 commit messages, a few test comments and `.gitignore` were edited in the whole
history, so every commit got a new id. Authors, dates, program code and results did not change.
Records made before that day (`*_provenance.json`, the reports, notes outside this repository)
quote the old ids. They are kept as they were written; this table translates them.

| Old | New | Commit |
|---|---|---|
| `5385440` | `5864a8d` | Size paper figures to the IEEE column width |
| `ef3d506` | `c3d3f46` | Stage 1: shared k2a package with frozen v1 hash and PyAV decoder |
| `d7f9b1f` | `bfcf90c` | Stage 2: K2A-Hash v2 (8 x 1.25 s buckets, 256 bits) with five per-frame encodings |
| `addaa02` | `9cd8e8e` | Stage 3: evidence record format and EvidenceLogV2 |
| `7ee9f54` | `f83b71e` | Stage 4: edge agent (camera -> signed segments -> sealed batches) |
| `5c9d04e` | `d2795d4` | Stage 5 (checkpoint, independent review pending): verification server and edge backup |
| `c6e8053` | `2ef5cf9` | Stage 5: verification server and edge backup, independent review closed |
| `2f779fa` | `659bfa5` | Stage 6: Live/Verify/Chain UI, dev.sh stack, smoke test, person detector |
| `117d9f8` | `85ab0a4` | Stage 7: README for the v2 system; dev.sh and smoke.sh fixes |
| `41741c5` | `1fefc79` | Iteration 2 Stage 1: trim-aware verifier (perceptual similarity spans) |
| `cf4e88f` | `ea996ce` | Iteration 2 Stage 2: export harness with frame-exact ground truth |
| `f8d46ba` | `c9f9329` | Verifier: two span-labelling fixes found by the Stage 2 oracle |
| `05c230c` | `cf2b20d` | K2A v3 held-out set: 180 unseen UCF-Crime clips, registered before any v3 result |
| `29a8d4b` | `17ade1d` | Iteration 2 Stage 3 code: ROC harness and analysis, review fixes |
| `5cd9acd` | `383112a` | Iteration 2 Stage 3 run 1: ROC study results (first run, reproduced) |
| `5ceca3b` | `462fa16` | K2A v3 candidates and study wiring (before the dev screening) |
| `a39bae0` | `61d85fc` | K2A v3 registration: dev screening done, thresholds fixed before the held-out run |
| `684f287` | `395cf70` | K2A v3 held-out result: norm.128.nb.plus passes, becomes the system hash |
| `edd7756` | `5787ee9` | System hash is K2A v3 norm.128.nb.plus at 2 bits, with a reworked matcher |
| `e07eb58` | `7aa03f8` | Held-out verifier check: 0 benign copies edited, 0 same-camera false matches |
| `1f8bf97` | `6113fde` | Second held-out set: 160 unused clips for the brightness note, chosen before any result |
| `84be999` | `1308341` | Verifier lists the possible times of a still scene; brightness note in the matcher (experiments only) |
| `f51db20` | `262bead` | Camera signs the brightness note; edge records it and the verifier uses it |
| `db0ab27` | `20bbfb4` | Verify page: do not repeat the similarity note, singular for one bit |
| `fbbb745` | `7711750` | Backup copies no longer use up the row budget; a backup arriving mid-check keeps the trust; faster note lookups |
| `eeeb37b` | `46f9bfe` | Verify page: do not repeat the similarity note, singular for one bit |
| `101c3df` | `20ddb93` | Second held-out result: the brightness note fails its rules and stays out of the system |
| `f8ca430` | `deba87f` | Backup copies no longer use up the row budget of a search |
| `4d625fa` | `d8e5bf7` | Hash design search: plan, programs, tests and clip lists, fixed before the full run |
