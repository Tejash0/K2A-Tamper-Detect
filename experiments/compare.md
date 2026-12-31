# K2A against other hashes at equal size

Made by `compare.py --report`; its rules are at the top of that file, which is in the tag `k2a-v3-final`. Tuned on 200 clips (step 2), tested on 127 other clips (step 4) with the limits of the tuning clips.
Copies: share of honest copies matched. Edits: share of 0.5, 1 and 2 s swaps flagged. Brackets: 95 % interval of K2A minus the other method, in points, from resampling clips.

## At most 256 bits (32 bytes) per 10 s

| Method | Setting | Bits | Copies | Edits | Honest flagged | Wrong-video matches | Same-video matches | Copies: better | Edits: better |
|---|---|---|---|---|---|---|---|---|---|
| K2A | `today` | 256 | 83.8 % | 6.4 % | 0.04 % | 0 | 8692 |  |  |
| dhash | `dhash-n5-p1.25-weighted` | 200 | 84.2 % | 13.4 % | 0.34 % | 39 | 6197 | tie [-3.9, +2.9] | other [-8.9, -5.3] |
| phash | `phash-n8-p2.5-middle` | 256 | 89.7 % | 13.0 % | 0.31 % | 0 | 4746 | other [-8.6, -3.3] | other [-8.5, -4.7] |
| dct3 | `dct3-n4-p2.5-cube` | 256 | 84.5 % | 5.6 % | 0.34 % | 0 | 19 | tie [-5.2, +4.2] | tie [-1.5, +3.2] |

## At most 512 bits (64 bytes) per 10 s

| Method | Setting | Bits | Copies | Edits | Honest flagged | Wrong-video matches | Same-video matches | Copies: better | Edits: better |
|---|---|---|---|---|---|---|---|---|---|
| K2A | `img64-grid4-ovb0-star-stretch2-128-RL-m4-p1.25-ovt0-weighted` | 384 | 86.7 % | 17.5 % | 0.33 % | 0 | 6661 |  |  |
| ahash | `ahash-n8-p1.25-weighted` | 512 | 84.0 % | 19.4 % | 0.31 % | 0 | 4358 | K2A [+0.3, +5.3] | other [-3.6, -0.2] |
| dhash | `dhash-n5-p0.625-weighted` | 400 | 84.8 % | 22.9 % | 0.49 % | 11 | 6399 | tie [-0.9, +4.8] | other [-7.7, -3.2] |
| phash | `phash-n8-p1.25-weighted` | 512 | 98.0 % | 25.3 % | 0.15 % | 0 | 5760 | other [-13.4, -9.3] | other [-9.7, -5.9] |
| dct3 | `dct3-n4-p1.25-cube` | 512 | 89.4 % | 6.4 % | 0.47 % | 0 | 41 | tie [-5.7, +1.0] | K2A [+7.9, +14.1] |

## At most 1024 bits (128 bytes) per 10 s

| Method | Setting | Bits | Copies | Edits | Honest flagged | Wrong-video matches | Same-video matches | Copies: better | Edits: better |
|---|---|---|---|---|---|---|---|---|---|
| K2A | `img64-grid4-ovb1-plus-stretch2-128-R-m2-p1.25-ovt0-average` | 784 | 86.6 % | 20.1 % | 0.27 % | 0 | 4078 |  |  |
| ahash | `ahash-n11-p1.25-vote` | 968 | 87.2 % | 22.2 % | 0.08 % | 0 | 4993 | tie [-3.0, +1.6] | tie [-4.5, +0.1] |
| dhash | `dhash-n5-p0.333-weighted` | 750 | 84.5 % | 29.5 % | 0.47 % | 8 | 6341 | tie [-1.1, +5.4] | other [-12.2, -6.9] |
| phash | `phash-n11-p1.25-weighted` | 968 | 98.2 % | 27.4 % | 0.14 % | 0 | 5214 | other [-13.5, -9.8] | other [-10.4, -4.1] |
| whash | `whash-n16-p2.5-weighted` | 1024 | 89.7 % | 1.3 % | 0.13 % | 0 | 4455 | other [-4.8, -1.6] | K2A [+14.9, +22.7] |
| pdq | `pdq-n16-p2.5-vote` | 1024 | 93.7 % | 14.7 % | 0.23 % | 0 | 4199 | other [-9.1, -5.4] | K2A [+2.4, +8.4] |
| dct3 | `dct3-n4-p1.25-cube` | 512 | 89.4 % | 6.4 % | 0.47 % | 0 | 41 | tie [-5.9, +0.7] | K2A [+9.3, +18.1] |

## At most 2048 bits (256 bytes) per 10 s

| Method | Setting | Bits | Copies | Edits | Honest flagged | Wrong-video matches | Same-video matches | Copies: better | Edits: better |
|---|---|---|---|---|---|---|---|---|---|
| K2A | `img64-grid4-ovb1-full-stretch2-128-R-m4-p0.625-ovt0-weighted` | 1568 | 92.3 % | 26.9 % | 0.18 % | 0 | 5370 |  |  |
| ahash | `ahash-n16-p1.25-vote` | 2048 | 86.9 % | 22.6 % | 0.12 % | 0 | 4882 | K2A [+3.6, +7.2] | K2A [+2.0, +6.7] |
| dhash | `dhash-n8-p0.333-weighted` | 1920 | 89.3 % | 29.5 % | 0.23 % | 0 | 6424 | K2A [+0.7, +5.4] | tie [-5.7, +0.4] |
| phash | `phash-n16-p1.25-weighted` | 2048 | 97.7 % | 28.1 % | 0.20 % | 0 | 4663 | other [-6.6, -4.3] | tie [-4.6, +2.2] |
| whash | `whash-n16-p1.25-vote` | 2048 | 86.7 % | 2.3 % | 0.12 % | 0 | 4382 | K2A [+3.9, +7.2] | K2A [+20.4, +29.1] |
| pdq | `pdq-n16-p1.25-weighted` | 2048 | 97.4 % | 26.6 % | 0.22 % | 0 | 4392 | other [-6.2, -4.0] | tie [-3.2, +3.8] |
| dct3 | `dct3-n4-p1.25-cube` | 512 | 89.4 % | 6.4 % | 0.47 % | 0 | 41 | K2A [+0.3, +5.9] | K2A [+15.9, +25.4] |
