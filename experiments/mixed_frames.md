# Frames of another video mixed into a copy

Status: rules and settings fixed on 2026-12-31, final check not run yet.

## The problem

The verifier counts a differing bit by how clearly the copy's frames agree on it. If every third frame comes from another video, the frames disagree on many bits, these count for little, and the copy can score as a clean match (`phash_verifier.md`, last section but one).

## The check

`server/verify.py`, `_Track.mixed`: a copy that would be `content_match` becomes `inconclusive`, with a note, if in some 10 s every part of 1.25 s has at least 10 % of frames more than 10 of 64 bits away from the part's vote, wherever the parts are placed. No other verdict changes.

A camera pan or a cut also gives such frames, but only in some parts. In mixed copies they are everywhere.

Set on the 33 practice clips, with real encoded videos (segments 2 to 4 of a clip, frames of another practice clip laid over it, CRF 28):

| Copies | Share of such frames, lowest and highest |
|---|---|
| Honest (297) | 0 for all |
| Every 2nd, 3rd or 4th frame, or 5 of every 15 (132) | 0.236 or more for all |

## Rules, written before the final check

The final check is `system_verify.py --set final`, run once, on the 112 clips of `heldout_manifest.csv` with 60 s or more. K2A v3's held-out test used them; this hash has never been through the verifier on them, and no setting of it was chosen with them.

1. No honest copy (the 9 kinds of `HONEST`, or the exact file) is called `edited`. No later window of the same clip, and no copy searched against the other clips, is `content_match` or `edited`. Searched against all clips, no copy is matched to a wrong one.
2. Of the 448 mixed copies, no more are `content_match` than with the old system (tag `k2a-v3-final`) on the same files.
3. The check costs at most 2 points: the honest copies it holds back are at most 2 % of all honest copies.

As in the exam, a match between clips that show the same footage, judged from the pictures and not from a hash, is listed and not counted. Nothing is tuned after the final check. If a rule fails, that is the result.

## Known limits, whatever the result

- One clean part of 1.25 s in every 10 s, or fewer than about one foreign frame in ten, escapes the check.
- So do frames of a picture that looks much the same, such as the same camera at another time.
- Swaps of a second or two are not what this check looks for.
