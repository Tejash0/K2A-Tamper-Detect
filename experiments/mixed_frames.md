# Frames of another video mixed into a copy

**Passed on 2027-01-01**, on 112 clips this hash had not seen in the verifier. Rules fixed on 2026-12-31 before the run; the two settings were corrected once before it, and nothing after it.
Run once at commit `8c0205e`. Every verdict: `results_mixed_frames_final.csv`; the clips used to choose the settings: `results_mixed_frames_dev.csv`, `results_mixed_frames_exam.csv`.

## The problem

The verifier counts a differing bit by how clearly the copy's frames agree on it. If every third frame comes from another video, the frames disagree on many bits, these count for little, and the copy can score as a clean match (`phash_verifier.md`, last section but one).

## The check

`server/verify.py`, `_Track.mixed`: a copy that would be `content_match` becomes `inconclusive`, with a note, if in some 10 s every part of 1.25 s has at least 20 % of frames more than 11 of 64 bits away from the part's vote, wherever the parts are placed. No other verdict changes.

A camera pan or a cut also gives such frames, but only in some parts. In mixed copies they are everywhere.

The mixed copies are real encoded videos: segments 2 to 4 of a clip, frames of another clip laid over it, CRF 28.

## How the settings were chosen, and changed once

1. First set to 10 bits and 10 %, on the 33 practice clips, where no honest copy had a share above 0.
2. Then tried on the 159 exam clips, whose verdicts were known. It held back 19 of 1,431 honest copies (1.3 %), all of 3 clips (`Fighting007`, `Fighting010`, `RoadAccidents117`), in which compression alone makes frames differ by 11 to 14 bits. That is within rule 3 but near it.
3. So the share was measured for limits of 8 to 20 bits on all 192 clips, and the settings were chosen again. For the 1,116 honest copies and 229 mixed copies that match without the check:

| Limit | Honest copies held back | Mixed copies missed |
|---|---|---|
| 10 bits, 10 % (first) | 19 | 0 |
| 11 bits, 10 % | 18 | 0 |
| **11 bits, 20 % (now)** | **0** | **0** |
| 12 bits, 20 % | 0 | 1 |
| 14 bits, 10 % | 0 | 1 |

At 11 bits the highest share of an honest copy is 0.162, the lowest of a mixed copy 0.236. The numbers on these 192 clips are therefore no test of the check; only the final check is.

## Rules, written before the final check

The final check is `system_verify.py --set final`, run once, on the 112 clips of `heldout_manifest.csv` with 60 s or more. K2A v3's held-out test used them; this hash has never been through the verifier on them, and no setting of it was chosen with them.

1. No honest copy (the 9 kinds of `HONEST`, or the exact file) is called `edited`. No later window of the same clip, and no copy searched against the other clips, is `content_match` or `edited`. Searched against all clips, no copy is matched to a wrong one.
2. Of the 448 mixed copies, no more are `content_match` than with the old system (tag `k2a-v3-final`) on the same files.
3. The check costs at most 2 points: the honest copies it holds back are at most 2 % of all honest copies.

As in the exam, a match between clips that show the same footage, judged from the pictures and not from a hash, is listed and not counted. Nothing is tuned after the final check. If a rule fails, that is the result.

## Result of the final check

| Rule | Result | |
|---|---|---|
| 1. Honest copy called `edited` (of 1,120) / other time matched (of 491) / other clip matched (112 copies against the other clips, and against all) | 0 / 0 / 0 | pass |
| 2. Mixed copies called `content_match` (of 448) | 0, old system 18 | pass |
| 3. Honest copies held back by the check (of 1,008) | 0 | pass |

No match had to be judged by eye.

| Mixed copies (112 each) | `content_match` now | Would match without the check | Old system |
|---|---|---|---|
| Every 2nd frame | 0 | 5 | 0 |
| Every 3rd frame | 0 | 32 | 4 |
| Every 4th frame | 0 | 51 | 11 |
| 5 of every 15 frames | 0 | 37 | 3 |
| **All 448** | **0** | **125** | **18** |

Rule 2 compares with a system that has the weakness too, only less. The 95 % upper limit for 0 of 448 is 0.7 %, if the copies were independent; they come from 112 clips, so it is really higher (2.6 % for 0 of 112).

### The other uploads of this run (no rules)

| Upload | Matched, or found as `edited` | Rest |
|---|---|---|
| Honest copies (1,008) | 626 matched (62.1 %; exam 63.1 %) | 353 `ambiguous`, 29 `inconclusive` |
| Edited: segment cut, middle cut, splice, replace (448) | 247 `edited` (55.1 %) | **1 `content_match`** |
| 1 s replaced (112) | 0 `edited` | **62 `content_match` (55 %)** |
| 2 s replaced (112) | 6 `edited` | **31 `content_match` (28 %)** |
| Right clip found among all 112 | 72 | 0 wrong |

So the known weak spot is confirmed on new clips: more than half of the copies with one second replaced pass as a match. The mixed-frames check does not touch that.

## Known limits

- **Closed later the same day, see `flicker.md`:** one clean part of 1.25 s in every 10 s escapes the check, and the rest can then be almost anything.
- Fewer than about one foreign frame in five escapes the check. (With the first settings it was one in ten.) A majority vote ignores such a minority of frames by design; whether the older system would notice them was not tested.
- So do frames of a picture that looks much the same, such as the same camera at another time.
- Found after the final check, by a live test with a computer-made zoom: constant fast movement of the whole picture looks like mixed frames too, so an honest copy is held back as `inconclusive`. In a trial with a window sliding over one clip, 20 pixels a second in a picture 320 wide passed and 40 did not. No honest copy of the 304 UCF-Crime clips used here did this, but a camera on patrol or on a vehicle would. The check was not changed after its final test; telling the two apart (in a movement each frame resembles the one before it) needs a new version and new clips.
- Swaps of a second or two are not what this check looks for.
