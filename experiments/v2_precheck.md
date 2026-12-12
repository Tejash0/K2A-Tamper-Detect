# K2A v2 dark-footage pre-check

First 10 s segment of the 20 darkest of 60 clips (mean 32x32 luma 11.0 to 87.9).
Distances are Hamming bits out of 256. AUC = how often an edit lands farther than the benign re-encode (1.0 = perfect separation).

| Variant | Set bits (mean / min of 256) | Re-encode dist (mean / max) | Bright +0.3 (mean / min) | Darken -0.15 (mean / min) | Unrelated pairs (mean / min) | Unrelated within 8 bits | AUC bright | AUC darken | AUC unrelated |
|---|---|---|---|---|---|---|---|---|---|
| a | 25.8 / 0 | 0.8 / 4 | 117.2 / 16 | 22.2 / 0 | 44.2 / 0 | 19 of 190 | 1.000 | 0.891 | 0.988 |
| b | 71.5 / 50 | 0.3 / 2 | 77.3 / 13 | 20.3 / 0 | 62.3 / 0 | 1 of 190 | 1.000 | 0.969 | 0.997 |
| c | 71.5 / 51 | 0.3 / 2 | 76.8 / 13 | 19.8 / 0 | 60.8 / 0 | 2 of 190 | 1.000 | 0.938 | 0.997 |
| d | 68.7 / 44 | 0.8 / 5 | 77.5 / 15 | 15.4 / 1 | 72.8 / 19 | 0 of 190 | 1.000 | 0.965 | 1.000 |
| e | 68.9 / 48 | 0.8 / 7 | 77.7 / 13 | 15.7 / 0 | 69.9 / 20 | 0 of 190 | 1.000 | 0.960 | 1.000 |
