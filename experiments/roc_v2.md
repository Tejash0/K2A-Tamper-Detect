# K2A v2 ROC study (iteration 2, Stage 3)

Data: `results_v2.csv` (sha256 `f216a4d336a1fa0a7e3d8ed197118e2361dfbc257b69a3f5774c64f61444c5c7`; matches the run's provenance record).
59 clips in 6 categories; 274 full 10 s segments, each as original, lowlight15, lowlight33 footage.
Pairs: a positive is a segment and its own benign copy in the same source; a negative is two original segments of one source only (no mixed-exposure pairs), and the 3 sources are pooled.
Dark subset: the 20 darkest eligible clips (at least one full segment), ranked by the mean 32x32 luma of each clip's first 10 s only (v2_precheck's measure; 11.0 to 89.0), plus every low-light segment. Not ranked (no full 10 s segment, so no rows): RoadAccidents005_x264.mp4 (7.47 s) (input list: the run's record).
Positives: 2466 (same segment after crf23, crf28, half). Negatives: 112203 pairs of different segments within one source, same clip included (110424 unrelated = different clips, 1779 same-clip). A match is distance <= t.

## Decision (rule registered 2026-12-13)

Threshold: the largest t with zero held-out unrelated matches (every leave-one-category-out fold) and a false-accept rate over all negatives <= 0.1%. Variant: keep d unless another variant wins held-out true-positive rate on the dark subset.

Held-out dark TPR: a 0.00%, b 0.00%, c 0.00%, d 0.00%, e 0.00%.

**Chosen: variant d, no threshold**: no t meets the rule, so its false-accept and true-positive rates are n/a.

## All methods (original, lowlight15, lowlight33 pooled)

Baselines hash each bucket's middle frame (8 x 64 bits). Set bits are means over original segments. Max benign = largest positive distance per condition (crf23/crf28/half). Rates at t are n/a without a threshold; held-out rates count a fold without one as matching nothing.

| Method | Bits | Set bits original / lowlight15 / lowlight33 | AUC | d' | EER | Min unrelated | Min same-clip | Max benign | Rule t | FAR at t | TPR at t | Held-out TPR | Held-out dark TPR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k2a_v1 | 64 | 23.5 / 6.4 / 0.0 | 0.781 | 1.37 | 31.74% | 0 | 0 | 4/5/6 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v2_a | 256 | 88.7 / 11.7 / 0.0 | 0.742 | 1.11 | 34.74% | 0 | 0 | 10/13/14 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v2_b | 256 | 104.2 / 66.5 / 63.9 | 0.995 | 2.93 | 1.18% | 0 | 0 | 8/13/14 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v2_c | 256 | 104.3 / 66.9 / 63.9 | 0.995 | 2.92 | 1.36% | 0 | 0 | 15/13/13 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v2_d | 256 | 105.1 / 67.5 / 65.1 | 0.999 | 3.08 | 0.59% | 0 | 0 | 16/32/31 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v2_e | 256 | 105.1 / 67.7 / 64.9 | 0.998 | 3.04 | 0.60% | 0 | 0 | 15/30/26 | none | n/a | n/a | 0.00% | 0.00% |
| phash | 512 | 255.9 / 256.0 / 256.0 | 1.000 | 9.97 | 0.22% | 86 | 0 | 34/42/44 | 15 | 0.09% | 98.50% | 97.04% | 96.19% |
| dhash | 512 | 252.8 / 250.3 / 243.3 | 0.999 | 7.94 | 0.47% | 97 | 0 | 54/60/61 | 9 | 0.10% | 73.88% | 68.65% | 61.65% |
| ahash | 512 | 251.8 / 251.4 / 251.2 | 0.999 | 5.64 | 0.30% | 38 | 0 | 19/17/15 | 3 | 0.08% | 79.89% | 69.67% | 65.26% |

## Collisions per source

What drives the pooled minima: per method and source, the negatives within that source, its closest unrelated and same-clip pairs, and its unrelated pairs at 0 bits (identical hashes of two different clips).

| Method | Source | Negatives | Min unrelated | Min same-clip | Unrelated at 0 bits |
|---|---|---|---|---|---|
| k2a_v1 | original | 37401 | 1 | 0 | 0 |
| k2a_v1 | lowlight15 | 37401 | 0 | 0 | 375 |
| k2a_v1 | lowlight33 | 37401 | 0 | 0 | 36808 |
| k2a_v2_a | original | 37401 | 0 | 0 | 49 |
| k2a_v2_a | lowlight15 | 37401 | 0 | 0 | 10598 |
| k2a_v2_a | lowlight33 | 37401 | 0 | 0 | 36808 |
| k2a_v2_b | original | 37401 | 0 | 0 | 17 |
| k2a_v2_b | lowlight15 | 37401 | 0 | 0 | 113 |
| k2a_v2_b | lowlight33 | 37401 | 0 | 0 | 267 |
| k2a_v2_c | original | 37401 | 0 | 0 | 23 |
| k2a_v2_c | lowlight15 | 37401 | 0 | 0 | 176 |
| k2a_v2_c | lowlight33 | 37401 | 0 | 0 | 392 |
| k2a_v2_d | original | 37401 | 18 | 0 | 0 |
| k2a_v2_d | lowlight15 | 37401 | 0 | 0 | 2 |
| k2a_v2_d | lowlight33 | 37401 | 0 | 0 | 5 |
| k2a_v2_e | original | 37401 | 11 | 0 | 0 |
| k2a_v2_e | lowlight15 | 37401 | 0 | 0 | 24 |
| k2a_v2_e | lowlight33 | 37401 | 0 | 0 | 32 |
| phash | original | 37401 | 86 | 0 | 0 |
| phash | lowlight15 | 37401 | 98 | 0 | 0 |
| phash | lowlight33 | 37401 | 102 | 0 | 0 |
| dhash | original | 37401 | 97 | 0 | 0 |
| dhash | lowlight15 | 37401 | 98 | 2 | 0 |
| dhash | lowlight33 | 37401 | 102 | 2 | 0 |
| ahash | original | 37401 | 38 | 0 | 0 |
| ahash | lowlight15 | 37401 | 39 | 0 | 0 |
| ahash | lowlight33 | 37401 | 38 | 0 | 0 |

## Dark subset

Negatives here are pairs of two dark segments; t is the rule threshold from all data.

| Method | Positives | Negatives | AUC | d' | EER | Min unrelated | TPR at t | FAR at t |
|---|---|---|---|---|---|---|---|---|
| k2a_v1 | 1914 | 78807 | 0.709 | 1.07 | 37.48% | 0 | n/a | n/a |
| k2a_v2_a | 1914 | 78807 | 0.659 | 0.79 | 40.78% | 0 | n/a | n/a |
| k2a_v2_b | 1914 | 78807 | 0.994 | 3.82 | 1.50% | 0 | n/a | n/a |
| k2a_v2_c | 1914 | 78807 | 0.993 | 3.74 | 1.74% | 0 | n/a | n/a |
| k2a_v2_d | 1914 | 78807 | 0.998 | 4.05 | 0.74% | 0 | n/a | n/a |
| k2a_v2_e | 1914 | 78807 | 0.998 | 3.96 | 0.76% | 0 | n/a | n/a |
| phash | 1914 | 78807 | 1.000 | 9.77 | 0.22% | 86 | 98.07% | 0.10% |
| dhash | 1914 | 78807 | 0.999 | 7.82 | 0.50% | 98 | 67.87% | 0.10% |
| ahash | 1914 | 78807 | 0.999 | 5.54 | 0.32% | 38 | 75.34% | 0.08% |

## Leave-one-category-out

Per fold, t is chosen by the registered rule on the other categories only and scored on the held-out one: its positives, and the held-out negatives (pairs with at least one segment in the held-out category, same clip included). A fold without a t (none) matches nothing. Shown for the chosen variant and each baseline that gets a threshold.

### k2a_v2_d

| Held-out category | t | TPR | Dark TPR | False accepts | FAR | Unrelated false accepts |
|---|---|---|---|---|---|---|
| Normal | none | 0/270 | 0/243 | 0/23265 | 0.00% | 0 |
| RoadAccidents | none | 0/234 | 0/156 | 0/20319 | 0.00% | 0 |
| Robbery | none | 0/477 | 0/363 | 0/39273 | 0.00% | 0 |
| Shoplifting | none | 0/540 | 0/414 | 0/43830 | 0.00% | 0 |
| Stealing | none | 0/531 | 0/372 | 0/43188 | 0.00% | 0 |
| Vandalism | none | 0/414 | 0/366 | 0/34569 | 0.00% | 0 |

### phash

| Held-out category | t | TPR | Dark TPR | False accepts | FAR | Unrelated false accepts |
|---|---|---|---|---|---|---|
| Normal | 13 | 269/270 | 242/243 | 3/23265 | 0.01% | 0 |
| RoadAccidents | 13 | 232/234 | 154/156 | 0/20319 | 0.00% | 0 |
| Robbery | 11 | 467/477 | 353/363 | 7/39273 | 0.02% | 0 |
| Shoplifting | 13 | 533/540 | 407/414 | 25/43830 | 0.06% | 0 |
| Stealing | 15 | 528/531 | 369/372 | 53/43188 | 0.12% | 0 |
| Vandalism | 11 | 364/414 | 316/366 | 5/34569 | 0.01% | 0 |

### dhash

| Held-out category | t | TPR | Dark TPR | False accepts | FAR | Unrelated false accepts |
|---|---|---|---|---|---|---|
| Normal | 7 | 98/270 | 78/243 | 0/23265 | 0.00% | 0 |
| RoadAccidents | 7 | 155/234 | 79/156 | 0/20319 | 0.00% | 0 |
| Robbery | 6 | 322/477 | 217/363 | 5/39273 | 0.01% | 0 |
| Shoplifting | 9 | 488/540 | 364/414 | 45/43830 | 0.10% | 0 |
| Stealing | 10 | 455/531 | 302/372 | 53/43188 | 0.12% | 0 |
| Vandalism | 6 | 175/414 | 140/366 | 3/34569 | 0.01% | 0 |

### ahash

| Held-out category | t | TPR | Dark TPR | False accepts | FAR | Unrelated false accepts |
|---|---|---|---|---|---|---|
| Normal | 3 | 240/270 | 215/243 | 6/23265 | 0.03% | 0 |
| RoadAccidents | 3 | 185/234 | 112/156 | 3/20319 | 0.01% | 0 |
| Robbery | 1 | 256/477 | 164/363 | 1/39273 | 0.00% | 0 |
| Shoplifting | 1 | 282/540 | 198/414 | 1/43830 | 0.00% | 0 |
| Stealing | 6 | 503/531 | 345/372 | 101/43188 | 0.23% | 0 |
| Vandalism | 2 | 252/414 | 215/366 | 1/34569 | 0.00% | 0 |

## FAR / TPR at fixed thresholds (K2A v2, all segments)

| Variant | t = 4 | t = 8 | t = 12 | t = 16 | t = 20 | t = 24 | t = 32 |
|---|---|---|---|---|---|---|---|
| a | 45.60% / 98.62% | 48.56% / 99.72% | 50.56% / 99.88% | 52.85% / 100.00% | 54.22% / 100.00% | 56.70% / 100.00% | 59.24% / 100.00% |
| b | 1.02% / 97.12% | 1.43% / 99.31% | 1.81% / 99.88% | 2.88% / 100.00% | 3.81% / 100.00% | 4.63% / 100.00% | 8.59% / 100.00% |
| c | 1.35% / 98.62% | 1.68% / 99.80% | 2.07% / 99.84% | 3.24% / 100.00% | 4.06% / 100.00% | 4.80% / 100.00% | 8.80% / 100.00% |
| d | 0.38% / 97.85% | 0.71% / 99.47% | 1.03% / 99.76% | 1.56% / 99.84% | 2.23% / 99.84% | 3.27% / 99.92% | 6.11% / 100.00% |
| e | 0.47% / 98.70% | 0.80% / 99.64% | 1.24% / 99.76% | 1.74% / 99.84% | 2.43% / 99.84% | 3.45% / 99.88% | 6.39% / 100.00% |

## Photometric edits (detection rates only; not used for the threshold)

Share of edited segments (original footage) farther than the method's rule threshold, i.e. that would not get a content match; n/a without a threshold. This measures what the hash notices, not tampering in general.

| Method | t | bright | darken | overlay |
|---|---|---|---|---|
| k2a_v1 | none | n/a | n/a | n/a |
| k2a_v2_a | none | n/a | n/a | n/a |
| k2a_v2_b | none | n/a | n/a | n/a |
| k2a_v2_c | none | n/a | n/a | n/a |
| k2a_v2_d | none | n/a | n/a | n/a |
| k2a_v2_e | none | n/a | n/a | n/a |
| phash | 15 | 91.61% | 53.28% | 30.66% |
| dhash | 9 | 83.94% | 59.49% | 27.74% |
| ahash | 3 | 89.78% | 84.31% | 42.70% |

## Same-camera footage the archive does not hold (false similarity)

Verified with server/verify.py's own decision steps (exact SHA-256 lookup, then the perceptual matcher; no seal check) at MATCH_BITS = 12, variant d (recorded by the run). Only an exact SHA-256 match with a valid seal proves origin; content_match or edited here is a false similarity (perceptual, not proof).

Systematic set: archive = a clip's first 60 s cut like the edge; each upload is a later 10 s window of the same clip (footage of the archived camera from a time the archive does not hold), 4.4 s off the segment grid, CRF 23.

| Group | Uploads | False similarity | content_match | edited | inconclusive | ambiguous | no_match |
|---|---|---|---|---|---|---|---|
| all | 137 | 0.00% | 0 | 0 | 9 | 117 | 11 |
| Normal | 18 | 0.00% | 0 | 0 | 1 | 17 | 0 |
| Robbery | 18 | 0.00% | 0 | 0 | 2 | 13 | 3 |
| Shoplifting | 48 | 0.00% | 0 | 0 | 1 | 47 | 0 |
| Stealing | 39 | 0.00% | 0 | 0 | 2 | 34 | 3 |
| Vandalism | 14 | 0.00% | 0 | 0 | 3 | 6 | 5 |

Listed cases (tests/fixtures/same_camera_negatives.json): 2 of 4 uploads got a false similarity verdict. Upload pieces are times of the archived clip that the archive does not hold, except a piece written `<file>:a-b`, which is footage of another clip.

| Clip | Archive s | Upload | CRF | Verdict | Spans |
|---|---|---|---|---|---|
| Shoplifting010_x264.mp4 | 0-10 | 36.8-46.8 | 23 | content_match | unresolved;partial;unresolved |
| Shoplifting010_x264.mp4 | 0-10 | 36.8-46.8+RoadAccidents003_x264.mp4:0-6 | 23 | edited | unresolved;partial;foreign |
| Shoplifting010_x264.mp4 | 40-50 | 4.933-14.933 | 23 | ambiguous | - |
| Shoplifting010_x264.mp4 | 40-50 | 4.933-14.933 | 28 | ambiguous | - |

## Span accuracy (Stage 2 exports)

The 16 make_exports.py copies of the first 6 segments of 33 clips of at least 60 s, each verified against every segment of its clip at MATCH_BITS = 12, variant d (recorded by the run) and scored by make_exports.check(), the oracle (verdict, spans, missing recording). The export-level oracle pass rate is the share of exports with no oracle problem; it includes acceptable no_match outcomes (a no_match where the expected verdicts allow it, last column). Problems per export: `results_v2_spans.csv`.

| Export | Exports | Verdict as expected | Export-level oracle pass | Oracle passes with no_match |
|---|---|---|---|---|
| exact | 33 | 33 (100.00%) | 33 (100.00%) | 0 |
| concat3 | 33 | 21 (63.64%) | 20 (60.61%) | 0 |
| crf23 | 33 | 22 (66.67%) | 20 (60.61%) | 0 |
| crf28 | 33 | 23 (69.70%) | 21 (63.64%) | 0 |
| half | 33 | 22 (66.67%) | 19 (57.58%) | 0 |
| trim_start | 33 | 23 (69.70%) | 23 (69.70%) | 0 |
| trim_end | 33 | 20 (60.61%) | 19 (57.58%) | 0 |
| trim_both | 33 | 20 (60.61%) | 20 (60.61%) | 0 |
| cut_segment | 33 | 7 (21.21%) | 5 (15.15%) | 0 |
| cut_mid | 33 | 8 (24.24%) | 6 (18.18%) | 0 |
| splice | 33 | 26 (78.79%) | 14 (42.42%) | 0 |
| replace | 33 | 28 (84.85%) | 13 (39.39%) | 0 |
| bright | 33 | 30 (90.91%) | 30 (90.91%) | 30 |
| darken | 33 | 23 (69.70%) | 18 (54.55%) | 18 |
| lowlight | 33 | 26 (78.79%) | 23 (69.70%) | 23 |
| overlay | 33 | 19 (57.58%) | 18 (54.55%) | 0 |
| all | 528 | 351 (66.48%) | 302 (57.20%) | 71 |

## Figures

![roc_v2_roc.png](roc_v2_roc.png)
![roc_v2_dist.png](roc_v2_dist.png)

## Provenance

- `results_v2.csv`: sha256 matches the run's record.
- `results_v2_samecam.csv`: sha256 matches the run's record.
- `results_v2_spans.csv`: sha256 matches the run's record.
- Code: git commit `29a8d4bda7414caf2940c227d61f38d233bc6174`, tracked files clean; experiments/harness.py sha256 `142325408b6d51d9a21ac122ccff6e904492eba1aac1deee21945b527b9e3d25`.
- Command: `experiments/harness.py --workers 4 --out experiments/.cache/rerun/warm/results_v2.csv`.
- Inputs: 60 clips and 2 fixture clips (path and sha256 of each in `results_v2_provenance.json`); experiments/results.csv sha256 `ff1dd2eaa9ec926ac9c1429f9cc192b974a185a0da2a9a44c6dd007270cddc37`; tests/fixtures/same_camera_negatives.json sha256 `5b851aa56faeb0b3563097020cdec81c269c3d1a4023bab4f267134d66e10b99`; uv.lock sha256 `2237e2e8b27bca8a26b3297ad1a52c04b78d3ab007f5d356fb0a5f122569950f`.
- Builds: ffmpeg version n9.1 Copyright (c) 2000-2026 the FFmpeg developers (the whole `ffmpeg -version` output is in the record); libx264 `x264 - core 165 r3222 b35605a`; overlay font `/usr/share/fonts/TTF/DejaVuSans.ttf` (sha256 `6038a160b491e121c1f12c7bccb4a9c8730296e3adc1086a059404ed84b7451c`); PyAV's FFmpeg libavcodec 63.24.100, libavdevice 63.5.100, libavfilter 12.8.100, libavformat 63.16.100, libavutil 61.19.100, libswresample 7.6.100, libswscale 10.5.100.
- Python 3.13.12 (main, Feb  3 2026, 22:52:12) [Clang 21.1.4 ]; av 19.1.0, imagehash 4.3.2, numpy 2.5.5, opencv-python-headless 5.1.0.95, pillow 13.0.0, scipy 1.18.1.
- Verifier: MATCH_BITS = 12, variant d.

Software: Python 3.13.12, numpy 2.5.5, av 19.1.0, opencv-python-headless 5.1.0.95, imagehash 4.3.2, ffmpeg version n9.1 Copyright (c) 2000-2026 the FFmpeg developers (at analysis time).
