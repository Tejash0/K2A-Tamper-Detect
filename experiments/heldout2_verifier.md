# Second held-out set: the brightness note did not pass (K2A v3.1, iteration 2)

The note's code was removed afterwards; the tag `k2a-v3-final` still has it.
Run 2026-12-21 on the clean commit `1f8bf97`: 160 UCF-Crime clips never used before (`heldout2_manifest.csv`: 10 random per category + the 20 darkest of the rest, each 60.5 s or longer).
The same clips were run twice, without (`_bare`) and with (`_note`) the brightness note (`k2a/note.py`). Settings and rules were fixed before the clips were chosen; nothing was tuned afterwards.
159 clips give 16 exports each (2,544); 139 clips give 652 uploads of another time of the same clip.
Data: `results_v31_heldout2_{bare,note}_spans.csv`, `_samecam.csv`; environment and input hashes in `_provenance.json`.

## Rules, written before the run (all must hold)

| Rule | Without | With the note | Result |
|---|---|---|---|
| No benign export called `edited` (of 1,272) | 0 | 1 | **fail** |
| No other time of the same clip matched (of 652) | 3 | 3 | **fail** |
| Fewer benign exports `ambiguous` (of 1,113) | 400 | 109 | pass |
| No more exports naming footage they do not hold (of 2,544) | 82 | 99 | **fail** |
| No more benign copies whose named times miss the true one | 1 | 0 | pass |
| More known edits called `edited` (of 636) | 300 | 456 | pass |

**Decision: the note stays out of the system.** The edge does not record it and the server does not use it. The list of possible times for a still scene ships without it.

## Why it failed (looked at after the result; it does not change the result)

- **One clip shows its footage twice.** `Robbery135` replays seconds 0-45 from second 65 on (checked on the pixels). It is an edited web video, not one continuous camera recording. All 3 same-clip matches, in both runs, and the 1 benign copy called `edited` come from it. Two of the three failed rules rest on this clip alone.
- **Wrong places: a real weakness.** 21 exports newly name footage they do not hold there, and 4 no longer do. Of the 21, 14 name the right moment 0.10 to 0.33 s off (the oracle's tolerance is tighter), 1 is `Robbery135`, 5 are cut copies placed 5 to 10 s wrong (`Arson007` twice, `Stealing074` twice, `Burglary075`), and 1 (`Burglary005`) shows a recorded segment where footage was replaced.
- **What it did well.** 291 `ambiguous` benign copies became `inconclusive`, every one with the right time among those named. That is a clearer "not sure", not a match: `content_match` went from 562 to 561.

## The verifier without the note: a second look at K2A v3

| Export (159 each) | Correct verdict | Reported |
|---|---|---|
| exact copy | `exact` | 159 |
| spliced | `edited` | 100 |
| replaced | `edited` | 97 |
| one segment cut out | `edited` | 52 |
| short cut from the middle | `edited` | 51 |

The 1,113 benign exports that are not exact copies: 562 `content_match` (50 %), 400 `ambiguous` (36 %), 151 `inconclusive` (14 %), 0 `edited`. This agrees with the first held-out set (47 %, 39 %, 14 %, 0).
Two cut copies are `content_match` (`Arson031`, `Robbery057`, one segment cut out).
Same-clip rule: 3 of 652 uploads matched another time, all from the replayed footage in `Robbery135`, where the picture really is the same (distance 0). The verifier cannot tell a replay from the original moment.
