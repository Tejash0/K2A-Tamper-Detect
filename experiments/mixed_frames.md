# Frames of another video mixed into a copy

Status: rules fixed on 2026-12-31. The two settings were corrected once, the same day, before the final check. Final check not run yet.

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

## Known limits, whatever the result

- One clean part of 1.25 s in every 10 s, or fewer than about one foreign frame in five, escapes the check. (With the first settings it was one in ten.) A majority vote ignores such a minority of frames by design; whether the older system would notice them was not tested.
- So do frames of a picture that looks much the same, such as the same camera at another time.
- Swaps of a second or two are not what this check looks for.
