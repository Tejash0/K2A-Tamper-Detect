# Verifier on the held-out clips (K2A v3, iteration 2)

Run 2026-12-16/17 on the clean commit `edd7756`, with the matcher as tuned on the 60 development clips.
Data: `results_v3_heldout_verifier_spans.csv` and `_samecam.csv`; environment and input hashes in `_provenance.json`.
180 unseen UCF-Crime clips; the 112 with 60 s or more give 16 exports each (1,792).

## Criteria, written before the run

| Criterion | Result |
|---|---|
| H1: no benign export is called `edited` | **pass**: 0 of 896 (112 clips, 8 kinds) |
| H2: no other time of the same clip is called `content_match` or `edited` | **pass**: 0 of 491 uploads (100 clips) |

## What the verifier said

| Export | Correct verdict | Held-out (of 112) | Development (of 33) |
|---|---|---|---|
| exact copy | `exact` | 112 | 33 |
| spliced | `edited` | 70 | 23 |
| replaced | `edited` | 66 | 25 |
| one segment cut out | `edited` | 35 | 15 |
| short cut from the middle | `edited` | 30 | 13 |

The 784 benign exports that are not exact copies (three joined segments, CRF 23, CRF 28, half size, three trims): 371 `content_match` (47 %), 306 `ambiguous` (39 %), 107 `inconclusive` (14 %).
On the development clips: 140, 72 and 19 of 231 (61 %, 31 %, 8 %).
788 of 1,792 exports meet the strict span oracle (development: 288 of 528).

## Weak spots

- **Still scenes.** In 42 of the 112 clips at least 4 of the 7 benign exports are `ambiguous`. The median segment there has 1 bit change in 10 s (7.5 in the other clips), and every one of the 42 has two recorded segments within 4 bits of each other (24 of the other 70). The picture does not say which moment it is. Without these 42 clips, 348 of 490 benign exports (71 %) are `content_match`.
- **One missed cut.** `Fighting025`, one segment cut out, is `content_match`: its first three segments have the same hash, so leaving one out shows no difference.
- **Cuts in general** are found in 27 to 31 % of exports; most of the others are `ambiguous` or `inconclusive`.
- **Wrong place in a still scene.** 66 exports have a span that names recorded footage the export does not hold there (development: 12 of 528).
