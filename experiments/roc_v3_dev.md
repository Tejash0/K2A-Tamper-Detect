# K2A v3 dev screening (iteration 2)

Data: `results_v3_dev.csv` (sha256 `4d115c619b94b227a55d0a5a4a07528c899b47cacf05344680092dd64c1b2a98`; matches the run's provenance record).
59 clips in 6 categories; 274 full 10 s segments, each as original, lowlight15, lowlight33 footage.
Pairs: a positive is a segment and its own benign copy in the same source; a negative is two original segments of one source only (no mixed-exposure pairs), and the 3 sources are pooled.
Dark subset: the 20 darkest eligible clips (at least one full segment), ranked by the mean 32x32 luma of each clip's first 10 s only (v2_precheck's measure; 11.0 to 89.0), plus every low-light segment. Not ranked (no full 10 s segment, so no rows): RoadAccidents005_x264.mp4 (7.47 s) (input list: the run's record).
Positives: 2466 (same segment after crf23, crf28, half). Negatives: 112203 pairs of different segments within one source, same clip included (110424 unrelated = different clips, 1779 same-clip). A match is distance <= t.

## Registration for the held-out run

Rule (registered 2026-12-13, unchanged): for every method, the largest t with zero unrelated matches in every leave-one-category-out fold and a false-accept rate over all negatives (same-clip pairs included) <= 0.1%. The v3 code: among the grid codes (dct apart) that get a t, the highest pooled leave-one-category-out (LOCO) dark TPR, then the highest TPR at t, then name order; dct and pHash-512 are registered at their own rule t. LOCO here is within these dev clips, not the held-out set. The held-out run tests the candidates once, in this order; the first that passes is the system's hash.

1. K2A v3 norm.128.nb.plus (`k2a_v3_norm.128.nb.plus`): t = 2 (TPR at t 89.98%, leave-one-category-out dark TPR 81.82%).
2. DCT-256 (`k2a_v3_dct`): t = 3 (TPR at t 92.34%, leave-one-category-out dark TPR 63.79%).
3. pHash-512 (`phash`): t = 15 (TPR at t 98.50%, leave-one-category-out dark TPR 96.19%).

Written to `roc_v3_dev_registration.json` with this CSV's sha256. Commit it before the held-out set is hashed.

## All methods (original, lowlight15, lowlight33 pooled)

Columns as in roc_v2.md; LOCO = leave-one-category-out within the dev clips. The other methods first, in CSV order, then the grid codes: those with a rule t first, then by LOCO dark TPR, TPR at t and name.

| Method | Bits | Set bits original / lowlight15 / lowlight33 | AUC | d' | EER | Min unrelated | Min same-clip | Max benign | Rule t | FAR at t | TPR at t | LOCO TPR | LOCO dark TPR |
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
| k2a_v3_dct | 256 | 128.3 / 128.2 / 128.3 | 0.999 | 7.38 | 0.23% | 47 | 0 | 13/14/17 | 3 | 0.09% | 92.34% | 65.77% | 63.79% |
| k2a_v3_norm.128.nb.plus | 256 | 112.0 / 111.9 / 112.0 | 1.000 | 5.22 | 0.45% | 28 | 0 | 24/28/35 | 2 | 0.08% | 89.98% | 84.67% | 81.82% |
| k2a_v3_norm.mean.nb.plus | 256 | 123.9 / 124.0 / 124.1 | 0.999 | 5.10 | 0.52% | 22 | 0 | 25/32/38 | 2 | 0.10% | 91.69% | 77.25% | 74.40% |
| k2a_v3_raw.mean.nb.plus | 256 | 123.8 / 124.0 / 123.9 | 0.999 | 5.10 | 0.52% | 21 | 0 | 24/31/38 | 2 | 0.10% | 90.39% | 75.75% | 72.94% |
| k2a_v3_raw.mean.mo1.plus | 256 | 90.7 / 82.9 / 74.1 | 0.999 | 4.07 | 0.37% | 3 | 0 | 14/18/19 | 2 | 0.06% | 64.72% | 64.72% | 65.26% |
| k2a_v3_norm.mean.nb.x | 256 | 125.0 / 125.0 / 125.2 | 0.999 | 4.75 | 0.56% | 13 | 0 | 18/42/39 | 1 | 0.08% | 78.87% | 66.67% | 63.22% |
| k2a_v3_norm.128.nb.full | 256 | 111.8 / 111.6 / 111.7 | 0.999 | 4.91 | 0.38% | 6 | 0 | 16/29/30 | 1 | 0.08% | 79.89% | 65.33% | 61.86% |
| k2a_v3_raw.mean.nb.x | 256 | 124.9 / 125.1 / 125.1 | 0.999 | 4.77 | 0.48% | 12 | 0 | 16/35/36 | 1 | 0.10% | 80.01% | 64.88% | 60.71% |
| k2a_v3_norm.128.nb.x | 256 | 111.2 / 110.9 / 111.1 | 0.999 | 4.95 | 0.46% | 13 | 0 | 17/37/34 | 2 | 0.10% | 85.36% | 62.57% | 59.51% |
| k2a_v3_norm.mean.mo2.plus | 256 | 86.1 / 87.9 / 91.1 | 0.999 | 4.23 | 1.15% | 8 | 0 | 41/49/49 | 6 | 0.09% | 68.05% | 58.03% | 51.41% |
| k2a_v3_norm.128.mo1.full | 256 | 90.5 / 97.1 / 113.2 | 0.997 | 4.37 | 1.97% | 15 | 0 | 91/105/83 | 14 | 0.10% | 62.73% | 55.60% | 47.28% |
| k2a_v3_norm.128.mo2.plus | 256 | 74.3 / 75.8 / 79.0 | 0.999 | 4.32 | 1.01% | 9 | 0 | 40/47/49 | 4 | 0.08% | 54.79% | 52.88% | 45.82% |
| k2a_v3_norm.128.mo1.plus | 256 | 91.5 / 99.7 / 117.9 | 0.998 | 4.45 | 1.88% | 12 | 0 | 75/98/79 | 11 | 0.05% | 51.82% | 53.73% | 45.19% |
| k2a_v3_norm.128.mo1.x | 256 | 93.0 / 101.7 / 121.4 | 0.997 | 4.43 | 1.98% | 12 | 0 | 76/104/87 | 11 | 0.05% | 48.42% | 51.30% | 42.37% |
| k2a_v3_norm.128.mo4.plus | 256 | 62.7 / 62.7 / 63.1 | 0.999 | 3.92 | 0.45% | 5 | 0 | 13/24/25 | 1 | 0.09% | 51.95% | 42.70% | 37.30% |
| k2a_v3_norm.128.mo2.x | 256 | 75.2 / 76.6 / 80.6 | 0.999 | 4.39 | 1.01% | 6 | 0 | 47/52/57 | 5 | 0.09% | 55.52% | 43.59% | 36.83% |
| k2a_v3_norm.mean.mo1.x | 256 | 106.9 / 115.7 / 135.5 | 0.998 | 4.33 | 2.00% | 11 | 0 | 76/104/87 | 10 | 0.04% | 45.09% | 45.09% | 35.89% |
| k2a_v3_norm.mean.mo4.plus | 256 | 74.5 / 74.9 / 75.2 | 0.999 | 3.88 | 0.65% | 1 | 0 | 13/27/28 | 0 | 0.04% | 33.01% | 36.37% | 33.18% |
| k2a_v3_norm.mean.mo1.plus | 256 | 103.3 / 111.9 / 130.0 | 0.998 | 4.42 | 1.88% | 5 | 0 | 75/98/79 | 4 | 0.02% | 21.82% | 36.29% | 30.56% |
| k2a_v3_norm.128.mo2.full | 256 | 72.9 / 73.8 / 76.2 | 0.998 | 4.16 | 1.07% | 7 | 0 | 43/45/42 | 2 | 0.08% | 41.48% | 36.98% | 30.51% |
| k2a_v3_norm.mean.mo2.x | 256 | 89.0 / 90.7 / 94.7 | 0.998 | 4.18 | 1.24% | 5 | 0 | 45/51/53 | 4 | 0.10% | 49.68% | 36.62% | 29.21% |
| k2a_v3_raw.mean.mo1.x | 256 | 94.0 / 85.6 / 75.9 | 0.999 | 4.03 | 0.40% | 1 | 0 | 12/16/17 | 0 | 0.05% | 21.70% | 28.02% | 28.68% |
| k2a_v3_norm.mean.nb.full | 256 | 124.2 / 124.4 / 124.6 | 0.999 | 4.67 | 0.46% | 15 | 0 | 18/32/34 | 0 | 0.08% | 58.35% | 25.43% | 23.25% |
| k2a_v3_norm.mean.mo1.full | 256 | 103.0 / 109.9 / 126.1 | 0.997 | 4.24 | 2.22% | 4 | 0 | 91/105/83 | 3 | 0.02% | 19.22% | 23.15% | 16.51% |
| k2a_v3_norm.mean.mo2.full | 256 | 85.3 / 86.5 / 89.1 | 0.998 | 3.95 | 1.44% | 1 | 0 | 43/45/42 | 0 | 0.03% | 15.82% | 20.03% | 15.78% |
| k2a_v3_norm.128.mo4.x | 256 | 62.2 / 62.3 / 62.7 | 0.999 | 3.95 | 0.54% | 2 | 0 | 13/24/25 | 1 | 0.09% | 45.90% | 15.86% | 12.59% |
| k2a_v3_raw.mean.nb.full | 256 | 124.2 / 124.2 / 124.4 | 0.999 | 4.67 | 0.49% | 17 | 0 | 16/32/28 | 0 | 0.10% | 62.25% | 13.67% | 10.87% |
| k2a_v3_raw.mean.mo2.plus | 256 | 78.9 / 72.7 / 67.0 | 0.999 | 3.78 | 0.39% | 0 | 0 | 8/12/13 | none | n/a | n/a | 17.15% | 16.20% |
| k2a_v3_raw.128.nb.plus | 256 | 107.4 / 69.4 / 65.1 | 0.999 | 3.22 | 0.56% | 0 | 0 | 23/27/34 | none | n/a | n/a | 13.38% | 13.85% |
| k2a_v3_norm.128.mo4.full | 256 | 60.8 / 60.8 / 60.8 | 0.998 | 3.78 | 0.63% | 2 | 0 | 12/23/24 | none | n/a | n/a | 8.64% | 6.37% |
| k2a_v3_norm.mean.mo4.x | 256 | 76.1 / 76.4 / 76.8 | 0.998 | 3.81 | 0.73% | 0 | 0 | 13/29/28 | none | n/a | n/a | 6.85% | 5.38% |
| k2a_v3_norm.mean.mo4.full | 256 | 73.2 / 73.6 / 73.7 | 0.998 | 3.63 | 1.02% | 0 | 0 | 14/25/26 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.mo1.full | 256 | 71.6 / 25.8 / 13.9 | 0.974 | 1.81 | 6.65% | 0 | 0 | 8/16/15 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.mo1.plus | 256 | 74.3 / 28.3 / 15.3 | 0.984 | 1.91 | 5.07% | 0 | 0 | 13/17/19 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.mo1.x | 256 | 74.2 / 28.0 / 15.9 | 0.980 | 1.90 | 5.71% | 0 | 0 | 12/16/17 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.mo2.full | 256 | 59.1 / 15.3 / 6.9 | 0.946 | 1.46 | 10.44% | 0 | 0 | 10/12/11 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.mo2.plus | 256 | 62.5 / 18.1 / 8.2 | 0.966 | 1.57 | 7.98% | 0 | 0 | 8/13/10 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.mo2.x | 256 | 61.6 / 16.9 / 7.9 | 0.958 | 1.52 | 9.54% | 0 | 0 | 11/13/12 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.mo4.full | 256 | 50.4 / 9.0 / 2.9 | 0.889 | 1.22 | 17.99% | 0 | 0 | 3/7/6 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.mo4.plus | 256 | 53.8 / 11.5 / 3.7 | 0.927 | 1.32 | 13.38% | 0 | 0 | 7/9/9 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.mo4.x | 256 | 51.9 / 9.5 / 3.1 | 0.896 | 1.24 | 17.49% | 0 | 0 | 8/8/8 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.nb.full | 256 | 105.1 / 67.7 / 64.9 | 0.998 | 3.04 | 0.60% | 0 | 0 | 15/30/26 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.128.nb.x | 256 | 105.1 / 67.5 / 65.1 | 0.999 | 3.08 | 0.59% | 0 | 0 | 16/32/31 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.mean.mo1.full | 256 | 90.7 / 82.3 / 73.4 | 0.999 | 3.84 | 0.50% | 0 | 0 | 12/16/16 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.mean.mo2.full | 256 | 78.2 / 71.8 / 66.4 | 0.998 | 3.57 | 0.66% | 0 | 0 | 10/12/14 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.mean.mo2.x | 256 | 81.4 / 74.4 / 68.0 | 0.999 | 3.70 | 0.55% | 0 | 0 | 11/15/17 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.mean.mo4.full | 256 | 69.5 / 65.4 / 62.4 | 0.998 | 3.51 | 0.83% | 0 | 0 | 5/8/8 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.mean.mo4.plus | 256 | 70.2 / 66.1 / 62.5 | 0.999 | 3.68 | 0.50% | 0 | 0 | 7/11/9 | none | n/a | n/a | 0.00% | 0.00% |
| k2a_v3_raw.mean.mo4.x | 256 | 71.7 / 67.0 / 63.2 | 0.998 | 3.59 | 0.66% | 0 | 0 | 9/9/10 | none | n/a | n/a | 0.00% | 0.00% |

## Factor summary (grid codes)

Grid code = `<norm>.<ref>.<second>.<pattern>` (k2a/hash_v3.py). Per factor and level: the grid codes with that level, how many get a rule threshold, and the best and median LOCO dark TPR over them (codes without dark data left out).

| Factor | Level | Codes | With a threshold | Best LOCO dark TPR | Median LOCO dark TPR |
|---|---|---|---|---|---|
| norm | raw | 24 | 5 | 72.94% | 0.00% |
| norm | norm | 24 | 21 | 81.82% | 36.36% |
| ref | 128 | 24 | 11 | 81.82% | 9.48% |
| ref | mean | 24 | 15 | 74.40% | 19.88% |
| second | nb | 12 | 9 | 81.82% | 60.11% |
| second | mo1 | 12 | 8 | 65.26% | 29.62% |
| second | mo2 | 12 | 6 | 51.41% | 15.99% |
| second | mo4 | 12 | 3 | 37.30% | 0.00% |
| pattern | x | 16 | 9 | 63.22% | 20.64% |
| pattern | plus | 16 | 10 | 81.82% | 35.24% |
| pattern | full | 16 | 7 | 61.86% | 3.19% |

## Collisions per source (top 5 grid codes in table order, dct, pHash, v2 d)

| Method | Source | Negatives | Min unrelated | Min same-clip | Unrelated at 0 bits |
|---|---|---|---|---|---|
| k2a_v3_norm.128.nb.plus | original | 37401 | 28 | 0 | 0 |
| k2a_v3_norm.128.nb.plus | lowlight15 | 37401 | 28 | 0 | 0 |
| k2a_v3_norm.128.nb.plus | lowlight33 | 37401 | 28 | 0 | 0 |
| k2a_v3_norm.mean.nb.plus | original | 37401 | 22 | 0 | 0 |
| k2a_v3_norm.mean.nb.plus | lowlight15 | 37401 | 24 | 0 | 0 |
| k2a_v3_norm.mean.nb.plus | lowlight33 | 37401 | 23 | 0 | 0 |
| k2a_v3_raw.mean.nb.plus | original | 37401 | 21 | 0 | 0 |
| k2a_v3_raw.mean.nb.plus | lowlight15 | 37401 | 23 | 0 | 0 |
| k2a_v3_raw.mean.nb.plus | lowlight33 | 37401 | 22 | 0 | 0 |
| k2a_v3_raw.mean.mo1.plus | original | 37401 | 15 | 0 | 0 |
| k2a_v3_raw.mean.mo1.plus | lowlight15 | 37401 | 10 | 0 | 0 |
| k2a_v3_raw.mean.mo1.plus | lowlight33 | 37401 | 3 | 0 | 0 |
| k2a_v3_norm.mean.nb.x | original | 37401 | 13 | 0 | 0 |
| k2a_v3_norm.mean.nb.x | lowlight15 | 37401 | 13 | 0 | 0 |
| k2a_v3_norm.mean.nb.x | lowlight33 | 37401 | 18 | 0 | 0 |
| k2a_v3_dct | original | 37401 | 47 | 0 | 0 |
| k2a_v3_dct | lowlight15 | 37401 | 48 | 0 | 0 |
| k2a_v3_dct | lowlight33 | 37401 | 48 | 0 | 0 |
| phash | original | 37401 | 86 | 0 | 0 |
| phash | lowlight15 | 37401 | 98 | 0 | 0 |
| phash | lowlight33 | 37401 | 102 | 0 | 0 |
| k2a_v2_d | original | 37401 | 18 | 0 | 0 |
| k2a_v2_d | lowlight15 | 37401 | 0 | 0 | 2 |
| k2a_v2_d | lowlight33 | 37401 | 0 | 0 | 5 |

## Provenance

- `results_v3_dev.csv`: sha256 matches the run's record.
- Code: git commit `5ceca3b32a26d1b6c5438bb08e365ab23ec6e8bb`, tracked files clean; experiments/harness.py sha256 `854e58601e2413bbe5c53cddda44618b9632fcc6da6d70e5fcfe4ecad93057e1`.
- Command: `experiments/harness.py --methods v3 --hashes-only --workers 4 --out experiments/results_v3_dev.csv`.
- Run: methods v3, hashes only (no verifier parts); manifest `experiments/results.csv`; clips from `test_videos`. Hash sources sha256: k2a/hash_v1.py `06b3e6c0a09c884c1ac82f1811ae4495aaaf37f00030e69fb28fa34b568b33d3`; k2a/hash_v2.py `4c230034d75ce5650728564aa60f4dbb516baaa622183f154996075378a65d07`; k2a/hash_v3.py `b3f8ccc842c4f424f05dae04d8bfeeb69513140a87a56958036b5d4ce37bffb3`; k2a/video.py `1457cc47423f97e90ed3f5bb613e51573f822bf0dd9d28ec5a523c7f854dba46`.
- Inputs: 60 clips and 0 fixture clips (path and sha256 of each in `results_v3_dev_provenance.json`); experiments/results.csv sha256 `ff1dd2eaa9ec926ac9c1429f9cc192b974a185a0da2a9a44c6dd007270cddc37`; uv.lock sha256 `2237e2e8b27bca8a26b3297ad1a52c04b78d3ab007f5d356fb0a5f122569950f`.
- Builds: ffmpeg version n9.1 Copyright (c) 2000-2026 the FFmpeg developers (the whole `ffmpeg -version` output is in the record); libx264 `x264 - core 165 r3222 b35605a`; overlay font `/usr/share/fonts/TTF/DejaVuSans.ttf` (sha256 `6038a160b491e121c1f12c7bccb4a9c8730296e3adc1086a059404ed84b7451c`); PyAV's FFmpeg libavcodec 63.24.100, libavdevice 63.5.100, libavfilter 12.8.100, libavformat 63.16.100, libavutil 61.19.100, libswresample 7.6.100, libswscale 10.5.100.
- Python 3.13.12 (main, Feb  3 2026, 22:52:12) [Clang 21.1.4 ]; av 19.1.0, imagehash 4.3.2, numpy 2.5.5, opencv-python-headless 5.1.0.95, pillow 13.0.0, scipy 1.18.1.
- Verifier: MATCH_BITS = 12, variant d.

Software: Python 3.13.12, numpy 2.5.5, av 19.1.0, opencv-python-headless 5.1.0.95, imagehash 4.3.2, ffmpeg version n9.1 Copyright (c) 2000-2026 the FFmpeg developers (at analysis time).
