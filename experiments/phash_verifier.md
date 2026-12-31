# pHash-512 with the weighted vote in the real verifier: passed

Exam run on 2026-12-27 and 2026-12-30 (stopped once and continued), on the 159 clips of `heldout2_manifest.csv` that give exports. None of these clips is in the development set or in a clip list of the hash search (`search_step2` to `search_step4`).
Program: `phash_verify.py`, sha256 `ca6629b6...`, unchanged from before the exam to its end. It runs `server/verify.py`'s own matcher with the few lines changed that depend on the hash, so both hashes go through the same logic.
**The system still uses K2A v3 (256 bits).** `server/`, `edge/`, `k2a/` and `contracts/` were not changed.

Unlike in `search_results.md`, the matcher is not told the copy's place in time. It has to find it.

## Rules, written on 2026-12-27 before the first run (all must hold)

`Robbery135` replays its own footage (known since the earlier exam) and was left out of the rules beforehand. That leaves 158 clips.

| Rule | Today's hash | pHash + weighted vote | Result |
|---|---|---|---|
| 1. No honest copy called `edited` (of 1,580) | 0 | 0 | pass |
| 2. No other time of the same clip matched (of 638) | 0 | 0 | pass |
| 3. No other clip matched (158 copies, each against all other clips) | 0 | 0 | pass |
| 4. More honest copies matched (of 1,422) | 665 (46.8 %) | 903 (63.5 %) | pass, gain +12.0 to +21.6 points (95 % interval) |
| 5. At least as many known edits called `edited` (of 948) | 301 (31.8 %) | 371 (39.1 %) | pass |
| 6. No more uploads naming footage they do not hold | 95 | 72 | pass |

Rule 3 had no match at all, so no pair of clips had to be judged by eye.
Check of the test itself: today's hash gives the same verdict as in the earlier exam (`heldout2_verifier.md`) in every upload both runs share.

## Weak spot no rule covered: more edited copies pass as a clean match

`content_match` on a copy that was edited:

| Edit (158 copies each) | Today: found / called a clean match | pHash + vote: found / called a clean match |
|---|---|---|
| 1 s replaced | 1 / 24 | **0 / 81** |
| 2 s replaced | 2 / 12 | 14 / 25 |
| spliced | 99 / 0 | 115 / 0 |
| replaced | 96 / 0 | 114 / 0 |
| one segment cut out | 52 / 2 | 66 / 1 |
| short cut from the middle | 51 / 0 | 62 / 0 |
| **All 948** | **301 / 38** | **371 / 107** |

- Edited copies called a clean match rise from 4.0 % to 11.3 % (+5.4 to +9.4 points). Nearly all of the rise is 1 s swaps: half of them (81 of 158) now pass as a clean match, and none is found.
- Today's hash does not find them either (1 of 158). It answers `ambiguous` or `inconclusive` more often, which at least does not look like approval.
- So `content_match` must never be presented as "not edited". It means "looks like this recording". Only an exact copy with a valid seal proves more.
- This showed already in practice (17 against 28 of 198) and was noted before the exam. No rule was added for it, and that is a gap in the rules.

## Weak spot found after the exam: mixed-in frames

The weights come from the uploaded copy, so whoever makes the copy can influence them: bits on which its frames disagree count for little. Checked on 2026-12-30 on the 33 practice clips, by mixing the hashes of single frames (no real video was made, no rule was set beforehand). Verdict `content_match`, of 33:

| Upload | Today | pHash + weighted vote |
|---|---|---|
| Honest copy | 19 | 25 |
| Every 3rd frame from another video | 0 | **15** |
| Every 2nd frame from another video | 0 | **4** |
| Two of 3 frames from another video | 0 | 0 |
| Only the other video, also with every 2nd frame as a negative | 0 | 0 |

A person watching would see the flicker, but the verifier would not mention it. Before adoption the verifier needs a check for unusually low weights, tested with real videos. Program: `phash_flicker.py`.

## Other results

| | Today | pHash + weighted vote |
|---|---|---|
| Honest copies `ambiguous` / `inconclusive` (of 1,422) | 565 / 187 | 480 / 39 |
| Clips with all 9 honest copies matched (of 158) | 19 | 75 |
| Clips with none matched | 53 | 41 |
| Heavy compression (CRF 35) matched | 28 | 79 |
| Right clip found among all clips / wrong clip | 65 / 0 | 109 / 0 |

- **A third of honest copies are still not matched**, mostly still scenes, where several times fit equally well.
- 17 clips get fewer matches than with today's hash. 9 of them drop from some to none; in those looked at, the answer became `ambiguous`.
- Changed brightness stays weak: 8 of 158 brightened and 37 darkened copies match (today 4 and 6). Two brightened copies are called `edited` (`Arson003`, `Explosion042`). Of its 72 wrong places, 21 are brightened or darkened copies, where today's hash has none.

## Limits

- The clips are new to this hash, but not to the project: K2A v3.1's exam used them on 2026-12-21. The matcher's logic was developed with K2A, not with pHash.
- pHash's settings come from the 60 development clips by today's proportions. Nothing was tuned after the exam.
- Rule 3 uses one kind of copy per clip (CRF 28), in an archive of 159 clips. It does not prove zero false matches in a large archive.
- All clips are from UCF-Crime. No real camera footage was tested.

## If it is adopted

The hash is 64 bytes per 10 s; the signed row, the Merkle leaf and the contract hold 32. That is a change of the record format and needs its own plan, with a new test of the finished system on new clips.

`phash_verify.py`, its test and `phash_flicker.py` need the verifier as it was then: run them from the tag `k2a-v3-final`.
Again, there: `uv run python experiments/phash_verify.py --set exam --report` (it needs the finished results in `.cache/phash_verify/`, which are not in git). Every verdict, practice included, is also in `results_phash_verify.csv`; there `k2a` is today's hash and `phash` is pHash with the weighted vote.

## The system on branch `phash-vote`

Since 2026-12-30 the camera, the signed row and the verifier use this hash. `system_verify.py` ran them on the exam's own video files, with every segment hashed again by the camera's code. Verdict, named segment, right camera and wrong place were the same as in the exam in all 863 development and 4,140 exam uploads. This shows that the switch changed nothing; it is not a new exam.
