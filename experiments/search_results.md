# Hash design search: results

Plan and rules: `SEARCH_PLAN.md`. Written 2026-12-27 from the programs' own output.
**The system does not use any of these designs.** At the time it ran K2A v3 `norm.128.nb.plus` (256 bits, limit 2 bits).

| File | What | sha256 |
|---|---|---|
| `search_step2_ranking.csv` | 50 designs on 200 clips, and the limits fixed for steps 3 and 4 | `2b3a4037...` |
| `search_step3_verdict.csv` | First final test, 200 clips | `7cd794ed...` |
| `search_step4_verdict.csv` | Second final test, 127 clips | `813c215e...` |

The programs are in the tag `k2a-v3-final`. The step 1 ranking (34 MB) and the per-segment files are not in git; the project keeps them in a separate archive. The picture frames were deleted on 2026-12-31 and can be made again from the videos.

## What was run

| Step | Date | Clips | Designs | Outcome |
|---|---|---|---|---|
| 1 | 2026-12-25 | 59 development clips | 52,272 | 7,693 qualify; 50 go on |
| 2 | 2026-12-26 | 200 unused clips | 50 | 47 qualify; one winner per size class. No design of at most 256 bits qualifies |
| 3, final test | 2026-12-26 | 200 other clips, limits fixed | 3 | **All three fail** |
| 4, second final test | 2026-12-27 | 127 other clips, same limits | 3 | **All three pass** |

## The designs

| Short name | Design | Bits per 10 s | Match limit |
|---|---|---|---|
| Today | `norm.128.nb.plus`, the system's hash | 256 | 2 |
| Small | `img64-grid4-ovb0-star-stretch2-128-RL-m4-p1.25-ovt0-weighted` | 384 | 25 (weighted) |
| Medium | `img64-grid4-ovb1-plus-stretch2-128-R-m2-p1.25-ovt0-average` | 784 | 7 |
| Large, first candidate | `img64-grid4-ovb1-full-stretch2-128-R-m4-p0.625-ovt0-weighted` | 1,568 | 198 (weighted) |
| pHash-512 | One frame per 1.25 s, on 64x64 input. Reference, not a candidate | 512 | 17 |

## Step 3: failed

| Hash | Copies matched | Edits flagged | Honest copies flagged | Different-video matches (of 18,179,574) | Same-video matches (of 81,102) | Verdict |
|---|---|---|---|---|---|---|
| Today | 80.8 % | 9.6 % | 0.18 % | 454 | 10,463 | reference |
| Small | 84.6 % | 21.2 % | 0.44 % | 149 | 5,168 | fail |
| Medium | 87.9 % | 27.1 % | 0.26 % | 702 | 6,105 | fail |
| Large | 92.2 % | 33.0 % | 0.21 % | 293 | 5,766 | fail |
| pHash-512 | 94.3 % | 19.6 % | 0.45 % | 292 | 4,416 | reference |

All three broke one rule, zero different-video matches, and met the other four.
Found afterwards: every one of those matches, for all five hashes, comes from one pair of files with the same footage, `Arrest009_x264.mp4` and `Shooting015_x264.mp4`. The set had not been checked for double videos. The verdict stays "fail".
Also found afterwards: `Robbery139` (step 3) looks like the same recording as `Robbery003` (step 1), with another crop.

## Step 4: passed

Rules, limits and designs as in step 3. 133 unused clips were long enough; 6 were dropped as doubles before any hash saw them (`search_step4_dropped.csv`).

| Hash | Copies matched | Edits flagged | Honest copies flagged | Different-video matches (of 7,951,566) | Same-video matches (of 55,860) | Verdict |
|---|---|---|---|---|---|---|
| Today | 83.8 % | 6.4 % | 0.04 % | 0 | 8,692 | reference |
| Small | 86.7 % | 17.5 % | 0.33 % | 0 | 6,661 | pass |
| Medium | 86.6 % | 20.1 % | 0.27 % | 0 | 4,078 | pass |
| Large | 92.3 % | 26.9 % | 0.18 % | 0 | 5,370 | pass |
| pHash-512 | 95.7 % | 15.2 % | 0.30 % | 0 | 5,745 | reference |

Large minus today, 95 % interval from resampling clips: copies +5.9 to +11.0 points, edits +17.1 to +24.3 points.

By condition, share matched (copies) or flagged (edits):

| Hash | CRF 23 | CRF 28 | Half size | Heavy (CRF 35) | 15 fps | Trimmed | 0.5 s edit | 1 s edit | 2 s edit |
|---|---|---|---|---|---|---|---|---|---|
| Today | 95.6 % | 88.6 % | 85.9 % | 55.0 % | 94.0 % | 83.8 % | 0.2 % | 8.0 % | 11.1 % |
| Small | 98.7 % | 92.8 % | 90.2 % | 47.7 % | 99.2 % | 92.0 % | 0.4 % | 13.4 % | 38.7 % |
| Medium | 98.7 % | 94.4 % | 88.3 % | 46.0 % | 99.0 % | 93.0 % | 8.0 % | 20.9 % | 31.2 % |
| Large | 99.9 % | 99.1 % | 96.2 % | 59.4 % | 99.9 % | 99.0 % | 7.7 % | 30.2 % | 42.9 % |
| pHash-512 | 99.6 % | 99.2 % | 99.1 % | 79.5 % | 97.6 % | 99.2 % | 7.2 % | 15.9 % | 22.6 % |

An "edit" is 0.5, 1 or 2 s of footage replaced by other footage of the same video.

## Limits, to state with the numbers

- Report both final tests, with step 3's failure and its reason.
- Most edits are missed: Large flags 26.9 % overall and 7.7 % of 0.5 s edits. A small text overlay is flagged in 0.3 % of copies. K2A does not detect tampering in general.
- pHash-512 matches more copies than every K2A design, most clearly after heavy compression.
- Large holds about 3 times the bits of pHash-512 (196 against 64 bytes per 10 s). At fewer bits than pHash-512, Small flags 17.5 % against 15.2 %, with overlapping intervals (14.7 to 20.3, 11.8 to 19.1). Whether Large's lead over pHash comes from the design or from the size is answered in the next section: from neither, once pHash uses the same voting.
- Step 4 is a second final test after a failed one, smaller, and mostly from four categories (Robbery, RoadAccidents, Burglary, Stealing). The check for doubles covers the first 65 s of each clip.
- No unused clip that is long enough is left for a third test.
- Hash-level only: the copy's position in time was given. `server/verify.py` has to find it, which can raise wrong matches. None of K2A's designs from this search has been through it; pHash-512 with the weighted vote has (`phash_verifier.md`).

## K2A against other hashes at equal size (2026-12-27, evening)

Full tables: `compare.md`, graph: `compare.png`, rules and methods: top of `compare.py`. Six other hashes, each tuned on step 2's clips and tested on step 4's, at up to 256, 512, 1,024 and 2,048 bits. Run once, with the script at sha256 `dea23aa0...`; afterwards only the graph's legend was moved. The program gives the same pHash-512 counts as the search on both sets.

**K2A does not beat pHash at any size.**

| At most | K2A: copies / edits | pHash: copies / edits | Copies | Edits |
|---|---|---|---|---|
| 256 bits | 83.8 % / 6.4 % | 89.7 % / 13.0 % | pHash | pHash |
| 512 bits | 86.7 % / 17.5 % | 98.0 % / 25.3 % | pHash | pHash |
| 1,024 bits | 86.6 % / 20.1 % | 98.2 % / 27.4 % | pHash | pHash |
| 2,048 bits | 92.3 % / 26.9 % | 97.7 % / 28.1 % | pHash | tie |

At 2,048 bits K2A beats aHash, wHash and the 3D-DCT video hash on both scores, and dHash on copies; the PDQ-style hash is better on copies and ties on edits.
dHash flags the most edits from 1,024 bits on (29.5 %), but matches fewer copies, and its smaller settings matched different videos (39, 11 and 8 times), which breaks the first pass rule.

**K2A's weighted vote makes other hashes better.** Same bits, 8 parts of 1.25 s; copies / edits on step 4's clips:

| Hash | Bits | Middle frame (the usual way) | Weighted vote over all frames (K2A's way) |
|---|---|---|---|
| aHash 8x8 | 512 | 58.9 % / 15.6 % | 84.0 % / 19.4 % |
| dHash 8x8 | 512 | 84.3 % / 13.8 % | 88.4 % / 12.9 % |
| pHash 8x8 | 512 | 95.7 % / 15.2 % | 98.0 % / 25.3 % |
| PDQ-style | 2,048 | 96.1 % / 12.3 % | 97.4 % / 26.6 % |
| wHash 16x16 | 2,048 | 87.0 % / 2.1 % | 90.3 % / 2.2 % |

For pHash-512 the 95 % intervals of the gain are +1.8 to +3.0 points on copies and +7.7 to +12.1 on edits. Copies improve for all five hashes; edits clearly for pHash and the PDQ-style hash, a little for aHash, not for dHash. Step 2's clips show the same pattern. The weights come from the copy, so nothing extra is stored.

**pHash-512 with the weighted vote** (`phash-n8-p1.25-weighted`, limit 161, 64 bytes per 10 s) is the best small option seen so far:
- It meets all five pass rules of step 4. Against today's hash: copies +11.7 to +16.9 points, edits +16.6 to +21.2.
- Against Large, at a third of the bits: copies +4.8 to +6.8 points, edits a tie (-4.8 to +1.5). After heavy compression it matches 88.6 % against 59.4 %.
- Weak point: it flags 0.2 % of 0.5 s edits (Large 7.7 %); 1 s 19.1 %, 2 s 56.7 %.

Limits of this comparison:
- It was added after K2A's and pHash-512's step 4 results were known. K2A was not changed, and every other setting was chosen on step 2.
- Picking pHash with the weighted vote as the best option is a conclusion drawn from step 4's clips. It was then confirmed on step 3's clips (next section).
- K2A had 52,272 designs to choose from, the others 6 to 51 settings each. This favours K2A.
- PDQ is only its main step, on 64x64 frames. Learned (neural) hashes were not tested.
- Weighting bits by their reliability is a known idea: a video fingerprint patent gives weak bits less weight (US 9,323,840 B2, read in part; there, weak seems to mean close to the threshold within one frame), and iris recognition uses weight maps (Dong, Sun, Tan, TPAMI 2011). Weights from the agreement between frames of a time part were not found, but the search was short. Do not claim the idea as new.

## Confirmation of pHash-512 with the weighted vote (2026-12-27, night)

Rule 7 of `compare.py`, written before the run. Step 3's clips, on which this hash had never been run, without `Shooting015` (the double of `Arrest009`): 199 clips, limits from step 2. **Confirmed**: it meets all five pass rules and beats the middle frame on both scores.

| Hash, same 199 clips | Bits | Copies | Edits | 0.5 s | 1 s | 2 s | Different-video matches (of 17,984,694) | Same-video matches (of 80,682) |
|---|---|---|---|---|---|---|---|---|
| Today | 256 | 80.8 % | 9.6 % | | | | 0 | 10,304 |
| pHash-512, middle frame | 512 | 94.3 % | 19.6 % | 10.6 % | 20.8 % | 27.5 % | 0 | 4,375 |
| **pHash-512, weighted vote** | 512 | 97.6 % | 27.1 % | 0.6 % | 21.2 % | 59.5 % | 0 | 4,532 |

- Gain over the middle frame, 95 % intervals: copies +2.5 to +4.2 points, edits +5.7 to +9.2. The gain on edits comes from 2 s edits only; 0.5 s edits are flagged less often than with the middle frame.
- 0.50 % of honest copies are flagged (rule: at most 1 %).
- **K2A's Large keeps one advantage: short edits.** On these clips it flags 33.0 % of edits, more than pHash with the weighted vote at 512 bits (+3.5 to +8.3 points) and at 2,048 bits (+0.4 to +5.6). On step 4's clips both comparisons are ties. Large does better at 0.5 and 1 s, pHash at 2 s. On copies pHash is 4 to 7 points better on both sets.
- The clips are not new to the project: K2A's designs and normal pHash had been scored on them. A final test of the finished system still needs new clips; our copy of UCF-Crime has 50 of its 950 normal videos.

## Before the system can change

1. Done on 2026-12-30: pHash-512 with the weighted vote passed all six rules in the real verifier, with one weak spot, 1 s swaps called a clean match (`phash_verifier.md`). Whether to adopt it is not decided.
2. The row, the Merkle leaf and the contract hold a 32-byte hash, so a larger one changes the record format.
