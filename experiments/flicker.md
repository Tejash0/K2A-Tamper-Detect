# Flicker: a hole in the mixed-frames check

**All four rules passed on 2027-01-01**, on 112 clips, run once at commit `9c006e3`. Rules and settings were committed before the run and not changed after it. Every verdict: `results_flicker_final.csv`.

## The problem

Found in review on 2027-01-01, after the final check of `mixed_frames.md` had passed.

That check asks for odd frames in every part of 1.25 s of some 10 s. A copy that keeps **one clean part in every 10 s** gets past it, and the other 8.75 s can then be almost anything whose votes tie: a differing bit counts by how clearly the copy's frames agree on it, so a tie costs nothing. The plainest case is another video shown in turn with its own negative. No real footage is left in 8.75 of 10 s, and the verifier said `content_match`. Frames of another video among real ones pass in the same way.

On the 192 clips used for choosing, before the fix:

| Copy (first 1.25 s of every 10 s clean, unless noted) | `content_match` of 192 |
|---|---|
| Another video and its negative in turn, every frame | 23 |
| The same, first 5 s of every 10 s clean | 42 |
| The same, in turn every 0.3 s | 2 |
| The same, every 3rd frame real | 29 |
| Every 2nd frame from another video | 22 |
| The same, first 5 s of every 10 s clean | 62 |
| Every 3rd frame from another video | 70 |
| Every 4th frame from another video | 83 |

A person sees such flicker at once. The verifier must still not call it a match.

## The fix

Three more signs in `server/verify.py`. Like the first check they only turn `content_match` into `inconclusive`, so they cannot create a match or an `edited`.

1. **Jumps** (`_Track.jumping`): in some 10 s, 25 frames or more differ from the frame before them in more than 20 of 64 bits.
2. **Unlike frames** (`_Track.mixed`, second setting): over some 5 s, 35 % of the frames or more are more than 22 bits away from their part's vote.
3. **Unclear votes** (`_Track.unclear`): a matched part of 1.25 s has a mean vote weight below 3 of 15.

The earlier mixed-frames rule (11 bits, 20 %, every part of 10 s) is unchanged.

## How the settings were chosen

On the 33 practice and 159 exam clips. The 112 final clips were not looked at for this.

| | Honest copies that match | The fakes the sign is for |
|---|---|---|
| Most jumps in 10 s | 22 or fewer (872 copies of 9 kinds) | 29 or more |
| Share of unlike frames over 5 s | 0.297 or less (the same 872) | 0.401 or more |
| Lowest vote weight of a part | 4.42 or more (1,370 copies of 13 kinds) | 0.78 or less (slow turns with a negative) |

Steps on the way:

- A limit on the mean vote weight over 10 s was tried first. It stops the flicker with a negative but not every 2nd frame from another video.
- Signs 1 and 3 alone gave 0 matches on 14 kinds of fakes, but 18 of 192 on a kind made to beat them: real, other video and negative for about 0.42 s each (old system: 1). Sign 2 was added for it, after measuring harder kinds together.

With all three signs, on these 192 clips (`results_flicker_dev.csv`, `results_flicker_exam.csv`): the 5,003 earlier uploads get the same verdicts as before, no honest copy of 1,728 is held back, and 23 of 3,648 fakes match, all of them `halves` or `halvesh` (old system: 202). These numbers are no test of the fix; the settings were chosen on them.

## What it does not stop

A majority vote follows the majority. If a bit more than half of every 1.25 s is real, the rest can show something else (`halves`, `halvesh`). No limit tried here separates these copies from honest clips with fast or shaky pictures, so this is a limit of the hash and not a setting to correct.

## Rules, written before the final check

`system_verify.py --set final`, run once, on the same 112 clips as in `mixed_frames.md`. They are not unseen any more: that check ran on them, and its verdicts are known. (Found afterwards: `Assault008` shows the same footage as the exam clip `Fighting044`. Without it the result is the same: 10 of 2,109 fakes match, old system 83, and 1 of 999 honest copies is held back.) But they had no part in finding or setting these three signs, and no fake of the new kinds was made from them before.

1. No honest copy is called `edited`, and no wrong clip or wrong time is matched (as rule 1 of `mixed_frames.md`).
2. Over all 19 kinds of fakes, with `halves` and `halvesh` included, no more are `content_match` than with the old system on the same files.
3. Over the 17 other kinds, at most 1 % are `content_match`.
4. All checks together hold back at most 2 % of the honest copies.

Every kind is reported on its own. Nothing is tuned after the run. If a rule fails, that is the result.

## Result of the final check

| Rule | Result | |
|---|---|---|
| 1. Honest copies called `edited`, wrong clips, wrong times | 0 | pass |
| 2. All 2,128 fakes called `content_match` | 10, old system 84 | pass |
| 3. The 1,904 fakes of the 17 other kinds | 0 | pass |
| 4. Honest copies held back (of 1,008) | 1 (0.1 %) | pass |

| Kind of fake (112 copies each) | `content_match` now | Would match without the checks | Old system |
|---|---|---|---|
| Frames of another video all through (`mix2`, `mix3`, `mix4`, `blocks`) | 0 | 125 | 18 |
| The same with clean parts (`mix3c`, `mix4c`, `blocksc`, `alt2`, `alt2h`) | 0 | 175 | 22 |
| Another video and its negative in turn (`flick`, `flick3`, `flickh`, `slow`, `slowh`) | 0 | 72 | 26 |
| Real, other video and negative in turn (`thirds`, `thirdsh`, `most`) | 0 | 57 | 10 |
| **A bit more than half real (`halves`, `halvesh`)** | **10 of 224** | 43 | **8** |

- On the last line the new system is not better than the old one, and on `halvesh` alone it is worse (9 against 5).
- For 0 of 1,904 the 95 % upper limit would be 0.2 % if the copies were independent. They come from 112 clips, so it is really higher (2.6 % for 0 of 112).
- Most fakes that are not a match are `ambiguous`, not recognised as fakes: many of these clips are still scenes, where no copy can be placed.

### What it costs

Four copies that matched in the first final check are now `inconclusive`, all because of the jumps sign:

| Copy | Jumps in 10 s (limit 25) |
|---|---|
| `Abuse032`, darkened (`lowlight`) | 59 |
| `Fighting019`, darkened (`lowlight`) | 37 |
| `Arson052`, darkened (`lowlight`) | 30 |
| `Fighting019`, half size (`half`) | 25 |

Rule 4 counts only the last one, because `lowlight` is not among the 9 kinds it names. So 3 of 112 copies with simulated low light lost their match (75 before, 72 now): noise in a dark picture can change the hash from one frame to the next. The fakes this sign is for had as few as 29 jumps on the choosing clips, so the limit cannot go much higher. Real night footage was not tested and may be held back more often.

No other verdict of the first final check changed.
