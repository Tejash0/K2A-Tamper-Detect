# K2A v3 held-out run (iteration 2)

Data: `results_v3_heldout.csv` (sha256 `282c13da0156e9437d405e51972a1e7d50d354f0078231c70349565999e9b9ca`; matches the run's provenance record).
180 clips in 14 categories; 904 full 10 s segments, each as original, lowlight15, lowlight33 footage.
Pairs: a positive is a segment and its own benign copy in the same source; a negative is two original segments of one source only (no mixed-exposure pairs), and the 3 sources are pooled.
Dark subset: the clips the manifest selected for darkness (reason = dark; 40 with rows), plus every low-light segment.
Positives: 8136 (same segment after crf23, crf28, half). Negatives: 1224468 pairs of different segments within one source, same clip included (1218408 unrelated = different clips, 6060 same-clip). A match is distance <= t.

Registration: `roc_v3_dev_registration.json` (sha256 `14ae474d1b4e931d40e47f415e5ebf99e176cb92e52c20b9366102ca3a69b85e`), from dev CSV `results_v3_dev.csv` (sha256 `4d115c619b94b227a55d0a5a4a07528c899b47cacf05344680092dd64c1b2a98`); the run's record names `experiments/roc_v3_dev_registration.json` from commit `a39bae00f8bfb17790d92f6dd6417fa8206ced01`.
Manifest: `heldout_manifest.csv` (sha256 `9718645567e34b201e3eb0924ece99b562b9a722f7a2357c02d94a31ac76e423`). 180 of 180 manifest clips have rows; in the run's record but without a full 10 s segment: none; not in the run: none.

## Decision

Each registered (method, t) is tested once on the held-out clips. It passes with zero unrelated matches (pairs of two different clips within t; a tie at t is a match) and a false-accept rate over all held-out negatives, same-clip pairs included, <= 0.1%. The first candidate that passes, in the registered order, is the system's hash.

| Candidate | Method | t | TPR | Dark TPR | Unrelated matches | Same-clip matches | FAR (all negatives) | Pass |
|---|---|---|---|---|---|---|---|---|
| v3 | `k2a_v3_norm.128.nb.plus` | 2 | 85.16% | 81.81% | 0/1218408 | 14.13% (856/6060) | 0.07% (856/1224468) | **yes** |
| dct | `k2a_v3_dct` | 3 | 89.25% | 86.69% | 10/1218408 | 7.36% (446/6060) | 0.04% (456/1224468) | no |
| phash | `phash` | 15 | 96.17% | 94.92% | 0/1218408 | 6.95% (421/6060) | 0.03% (421/1224468) | **yes** |

**Decision: K2A v3 norm.128.nb.plus**

## Exploratory: every method (not used for the decision)

Held-out closest pairs, and FAR / TPR at fixed thresholds and at each method's dev rule t (from the registration file; none when the dev rule gave none). Looking at these does not change the decision above.

| Method | Min unrelated | Min same-clip | t = 4 | t = 8 | t = 12 | t = 16 | Dev rule t | At dev rule t |
|---|---|---|---|---|---|---|---|---|
| k2a_v1 | 0 | 0 | 48.96% / 99.58% | 58.34% / 100.00% | 65.43% / 100.00% | 71.19% / 100.00% | none | n/a |
| k2a_v2_a | 0 | 0 | 53.10% / 98.75% | 56.68% / 99.90% | 58.63% / 99.96% | 62.06% / 100.00% | none | n/a |
| k2a_v2_b | 0 | 0 | 2.01% / 96.96% | 2.56% / 99.40% | 3.21% / 99.86% | 5.94% / 99.94% | none | n/a |
| k2a_v2_c | 0 | 0 | 2.12% / 97.78% | 2.84% / 99.55% | 3.45% / 99.84% | 6.00% / 99.95% | none | n/a |
| k2a_v2_d | 0 | 0 | 0.18% / 94.49% | 0.33% / 97.55% | 0.50% / 98.62% | 0.77% / 99.09% | none | n/a |
| k2a_v2_e | 0 | 0 | 0.20% / 96.46% | 0.36% / 98.18% | 0.53% / 98.67% | 0.85% / 99.12% | none | n/a |
| phash | 52 | 0 | 0.01% / 64.91% | 0.02% / 87.27% | 0.03% / 94.58% | 0.04% / 97.27% | 15 | 0.03% / 96.17% |
| dhash | 63 | 0 | 0.01% / 35.37% | 0.02% / 56.07% | 0.03% / 69.42% | 0.05% / 79.79% | 9 | 0.02% / 59.75% |
| ahash | 0 | 0 | 0.06% / 86.79% | 0.11% / 96.44% | 0.16% / 98.50% | 0.21% / 99.21% | 3 | 0.05% / 80.20% |
| k2a_v3_raw.128.nb.x | 0 | 0 | 0.18% / 94.49% | 0.33% / 97.55% | 0.50% / 98.62% | 0.77% / 99.09% | none | n/a |
| k2a_v3_raw.128.nb.plus | 0 | 0 | 0.16% / 94.53% | 0.28% / 97.81% | 0.40% / 98.53% | 0.65% / 98.94% | none | n/a |
| k2a_v3_raw.128.nb.full | 0 | 0 | 0.20% / 96.46% | 0.36% / 98.18% | 0.53% / 98.67% | 0.85% / 99.12% | none | n/a |
| k2a_v3_raw.128.mo1.x | 0 | 0 | 5.08% / 85.71% | 9.23% / 97.82% | 13.84% / 99.73% | 18.90% / 99.98% | none | n/a |
| k2a_v3_raw.128.mo1.plus | 0 | 0 | 5.13% / 88.83% | 9.69% / 98.49% | 14.77% / 99.75% | 19.73% / 99.94% | none | n/a |
| k2a_v3_raw.128.mo1.full | 0 | 0 | 7.12% / 92.13% | 12.12% / 98.82% | 17.34% / 99.80% | 22.49% / 99.96% | none | n/a |
| k2a_v3_raw.128.mo2.x | 0 | 0 | 14.96% / 96.20% | 22.53% / 99.82% | 29.07% / 99.98% | 35.13% / 99.99% | none | n/a |
| k2a_v3_raw.128.mo2.plus | 0 | 0 | 13.88% / 97.06% | 21.73% / 99.72% | 28.43% / 99.99% | 34.54% / 100.00% | none | n/a |
| k2a_v3_raw.128.mo2.full | 0 | 0 | 17.99% / 98.13% | 26.14% / 99.91% | 32.26% / 99.98% | 38.49% / 99.99% | none | n/a |
| k2a_v3_raw.128.mo4.x | 0 | 0 | 30.33% / 99.26% | 39.47% / 99.99% | 46.18% / 100.00% | 52.32% / 100.00% | none | n/a |
| k2a_v3_raw.128.mo4.plus | 0 | 0 | 27.73% / 99.25% | 36.97% / 99.99% | 43.65% / 100.00% | 50.34% / 100.00% | none | n/a |
| k2a_v3_raw.128.mo4.full | 0 | 0 | 32.91% / 99.62% | 42.21% / 100.00% | 48.39% / 100.00% | 54.71% / 100.00% | none | n/a |
| k2a_v3_raw.mean.nb.x | 4 | 0 | 0.09% / 93.10% | 0.14% / 97.22% | 0.19% / 98.38% | 0.24% / 99.04% | 1 | 0.05% / 72.48% |
| k2a_v3_raw.mean.nb.plus | 8 | 0 | 0.09% / 93.25% | 0.15% / 97.55% | 0.19% / 98.40% | 0.23% / 98.88% | 2 | 0.06% / 85.44% |
| k2a_v3_raw.mean.nb.full | 0 | 0 | 0.10% / 95.23% | 0.15% / 97.97% | 0.21% / 98.57% | 0.26% / 99.10% | 0 | 0.04% / 60.13% |
| k2a_v3_raw.mean.mo1.x | 0 | 0 | 0.14% / 82.61% | 0.33% / 97.31% | 0.62% / 99.62% | 1.05% / 99.96% | 0 | 0.03% / 25.77% |
| k2a_v3_raw.mean.mo1.plus | 0 | 0 | 0.14% / 86.37% | 0.29% / 98.08% | 0.54% / 99.72% | 0.89% / 99.94% | 2 | 0.09% / 67.01% |
| k2a_v3_raw.mean.mo1.full | 0 | 0 | 0.24% / 90.18% | 0.49% / 98.60% | 0.87% / 99.82% | 1.44% / 99.98% | none | n/a |
| k2a_v3_raw.mean.mo2.x | 0 | 0 | 0.39% / 94.36% | 0.86% / 99.58% | 1.48% / 99.99% | 2.33% / 99.99% | none | n/a |
| k2a_v3_raw.mean.mo2.plus | 0 | 0 | 0.31% / 95.67% | 0.65% / 99.57% | 1.20% / 99.96% | 1.94% / 100.00% | none | n/a |
| k2a_v3_raw.mean.mo2.full | 0 | 0 | 0.58% / 96.89% | 1.12% / 99.79% | 1.82% / 99.96% | 2.81% / 99.98% | none | n/a |
| k2a_v3_raw.mean.mo4.x | 0 | 0 | 0.83% / 98.23% | 1.68% / 99.95% | 2.59% / 100.00% | 4.05% / 100.00% | none | n/a |
| k2a_v3_raw.mean.mo4.plus | 0 | 0 | 0.61% / 98.33% | 1.21% / 99.93% | 2.13% / 100.00% | 3.27% / 100.00% | none | n/a |
| k2a_v3_raw.mean.mo4.full | 0 | 0 | 1.01% / 98.83% | 1.96% / 99.95% | 2.88% / 99.99% | 4.47% / 100.00% | none | n/a |
| k2a_v3_norm.128.nb.x | 0 | 0 | 0.10% / 92.96% | 0.16% / 97.25% | 0.20% / 98.49% | 0.26% / 99.05% | 2 | 0.07% / 84.57% |
| k2a_v3_norm.128.nb.plus | 8 | 0 | 0.10% / 93.31% | 0.15% / 97.60% | 0.21% / 98.40% | 0.26% / 98.88% | 2 | 0.07% / 85.16% |
| k2a_v3_norm.128.nb.full | 0 | 0 | 0.11% / 95.11% | 0.17% / 98.07% | 0.22% / 98.68% | 0.28% / 99.16% | 1 | 0.06% / 79.62% |
| k2a_v3_norm.128.mo1.x | 0 | 0 | 0.03% / 27.91% | 0.06% / 47.26% | 0.10% / 62.17% | 0.18% / 72.37% | 11 | 0.09% / 58.68% |
| k2a_v3_norm.128.mo1.plus | 0 | 0 | 0.03% / 30.24% | 0.05% / 49.75% | 0.10% / 64.71% | 0.18% / 75.60% | 11 | 0.09% / 61.62% |
| k2a_v3_norm.128.mo1.full | 0 | 0 | 0.04% / 34.12% | 0.10% / 54.61% | 0.17% / 69.24% | 0.27% / 79.01% | 14 | 0.20% / 74.69% |
| k2a_v3_norm.128.mo2.x | 0 | 0 | 0.11% / 58.08% | 0.22% / 80.00% | 0.38% / 89.37% | 0.65% / 94.80% | 5 | 0.13% / 64.84% |
| k2a_v3_norm.128.mo2.plus | 0 | 0 | 0.09% / 61.16% | 0.19% / 81.82% | 0.35% / 90.74% | 0.62% / 95.21% | 4 | 0.09% / 61.16% |
| k2a_v3_norm.128.mo2.full | 0 | 0 | 0.17% / 65.77% | 0.35% / 84.61% | 0.55% / 92.97% | 0.94% / 96.42% | 2 | 0.11% / 47.47% |
| k2a_v3_norm.128.mo4.x | 0 | 0 | 0.32% / 83.17% | 0.59% / 95.51% | 1.05% / 98.60% | 1.75% / 99.35% | 1 | 0.18% / 52.62% |
| k2a_v3_norm.128.mo4.plus | 0 | 0 | 0.25% / 84.93% | 0.47% / 96.05% | 0.88% / 98.54% | 1.46% / 99.34% | 1 | 0.12% / 56.33% |
| k2a_v3_norm.128.mo4.full | 0 | 0 | 0.48% / 87.43% | 0.82% / 96.74% | 1.38% / 98.80% | 2.23% / 99.40% | none | n/a |
| k2a_v3_norm.mean.nb.x | 3 | 0 | 0.09% / 93.10% | 0.15% / 97.27% | 0.19% / 98.48% | 0.25% / 98.99% | 1 | 0.05% / 72.82% |
| k2a_v3_norm.mean.nb.plus | 6 | 0 | 0.09% / 93.69% | 0.15% / 97.53% | 0.20% / 98.39% | 0.23% / 98.86% | 2 | 0.06% / 85.89% |
| k2a_v3_norm.mean.nb.full | 0 | 0 | 0.10% / 95.44% | 0.16% / 97.97% | 0.21% / 98.62% | 0.26% / 99.15% | 0 | 0.04% / 60.44% |
| k2a_v3_norm.mean.mo1.x | 0 | 0 | 0.02% / 27.84% | 0.05% / 47.35% | 0.09% / 62.19% | 0.15% / 72.43% | 10 | 0.07% / 54.98% |
| k2a_v3_norm.mean.mo1.plus | 0 | 0 | 0.02% / 30.52% | 0.05% / 50.01% | 0.09% / 64.70% | 0.15% / 75.90% | 4 | 0.02% / 30.52% |
| k2a_v3_norm.mean.mo1.full | 0 | 0 | 0.04% / 34.40% | 0.08% / 54.88% | 0.14% / 69.40% | 0.25% / 79.04% | 3 | 0.03% / 28.54% |
| k2a_v3_norm.mean.mo2.x | 0 | 0 | 0.08% / 58.04% | 0.19% / 79.76% | 0.40% / 89.60% | 0.70% / 94.75% | 4 | 0.08% / 58.04% |
| k2a_v3_norm.mean.mo2.plus | 0 | 0 | 0.09% / 61.76% | 0.19% / 82.19% | 0.36% / 90.92% | 0.60% / 95.16% | 6 | 0.12% / 73.82% |
| k2a_v3_norm.mean.mo2.full | 0 | 0 | 0.15% / 66.06% | 0.34% / 84.67% | 0.61% / 92.75% | 1.02% / 96.44% | 0 | 0.05% / 22.26% |
| k2a_v3_norm.mean.mo4.x | 0 | 0 | 0.34% / 83.64% | 0.75% / 95.46% | 1.38% / 98.55% | 2.16% / 99.30% | none | n/a |
| k2a_v3_norm.mean.mo4.plus | 0 | 0 | 0.26% / 85.61% | 0.55% / 95.88% | 0.98% / 98.51% | 1.65% / 99.35% | 0 | 0.07% / 35.61% |
| k2a_v3_norm.mean.mo4.full | 0 | 0 | 0.54% / 87.62% | 1.07% / 96.52% | 1.79% / 98.77% | 2.70% / 99.42% | none | n/a |
| k2a_v3_dct | 1 | 0 | 0.04% / 93.39% | 0.07% / 98.21% | 0.11% / 99.20% | 0.15% / 99.63% | 3 | 0.04% / 89.25% |

## Provenance

- `results_v3_heldout.csv`: sha256 matches the run's record.
- Code: git commit `a39bae00f8bfb17790d92f6dd6417fa8206ced01`, tracked files clean; experiments/harness.py sha256 `854e58601e2413bbe5c53cddda44618b9632fcc6da6d70e5fcfe4ecad93057e1`.
- Command: `experiments/harness.py --manifest experiments/heldout_manifest.csv --videos videos --methods v3 --hashes-only --registration experiments/roc_v3_dev_registration.json --workers 4 --out experiments/results_v3_heldout.csv`.
- Run: methods v3, hashes only (no verifier parts); manifest `experiments/heldout_manifest.csv`; clips from `videos`. Hash sources sha256: k2a/hash_v1.py `06b3e6c0a09c884c1ac82f1811ae4495aaaf37f00030e69fb28fa34b568b33d3`; k2a/hash_v2.py `4c230034d75ce5650728564aa60f4dbb516baaa622183f154996075378a65d07`; k2a/hash_v3.py `b3f8ccc842c4f424f05dae04d8bfeeb69513140a87a56958036b5d4ce37bffb3`; k2a/video.py `1457cc47423f97e90ed3f5bb613e51573f822bf0dd9d28ec5a523c7f854dba46`.
- Inputs: 180 clips and 0 fixture clips (path and sha256 of each in `results_v3_heldout_provenance.json`); experiments/heldout_manifest.csv sha256 `9718645567e34b201e3eb0924ece99b562b9a722f7a2357c02d94a31ac76e423`; uv.lock sha256 `2237e2e8b27bca8a26b3297ad1a52c04b78d3ab007f5d356fb0a5f122569950f`.
- Builds: ffmpeg version n9.1 Copyright (c) 2000-2026 the FFmpeg developers (the whole `ffmpeg -version` output is in the record); libx264 `x264 - core 165 r3222 b35605a`; overlay font `/usr/share/fonts/TTF/DejaVuSans.ttf` (sha256 `6038a160b491e121c1f12c7bccb4a9c8730296e3adc1086a059404ed84b7451c`); PyAV's FFmpeg libavcodec 63.24.100, libavdevice 63.5.100, libavfilter 12.8.100, libavformat 63.16.100, libavutil 61.19.100, libswresample 7.6.100, libswscale 10.5.100.
- Python 3.13.12 (main, Feb  3 2026, 22:52:12) [Clang 21.1.4 ]; av 19.1.0, imagehash 4.3.2, numpy 2.5.5, opencv-python-headless 5.1.0.95, pillow 13.0.0, scipy 1.18.1.
- Verifier: not run (--hashes-only).

Software: Python 3.13.12, numpy 2.5.5, av 19.1.0, opencv-python-headless 5.1.0.95, imagehash 4.3.2, ffmpeg version n9.1 Copyright (c) 2000-2026 the FFmpeg developers (at analysis time).
