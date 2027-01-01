# How long each step takes on a laptop

Measured on 2027-01-01 with `scripts/bench.py`, two rounds one after the other, 30 runs per step (300 for the steps under 3 ms).
Laptop: AMD Ryzen 5 4600H, 6 cores, 7 GB of memory, on mains power, nothing else running. Python 3.13.

| Step | Median, round 1 | Median, round 2 | 95 % within (slower round) | Processor time (slower round) |
|---|---|---|---|---|
| Camera: read 10 s, both hashes, 320x240 | 155 ms | 112 ms | 165 ms | 304 ms |
| - of it: decoding and shrinking, 320x240 | 92.9 ms | 92.6 ms | 102 ms | 241 ms |
| - of it: SHA-256, 320x240 | 0.389 ms | 0.384 ms | 0.397 ms | 0.386 ms |
| Camera: read 10 s, both hashes, 1280x720 | 849 ms | 1.00 s | 1.06 s | 2.50 s |
| - of it: decoding and shrinking, 1280x720 | 739 ms | 898 ms | 927 ms | 2.37 s |
| - of it: SHA-256, 1280x720 | 1.36 ms | 1.59 ms | 1.62 ms | 1.59 ms |
| Camera: read 10 s, both hashes, 1920x1080 | 2.04 s | 2.15 s | 2.18 s | 5.67 s |
| - of it: decoding and shrinking, 1920x1080 | 1.93 s | 1.98 s | 2.07 s | 5.28 s |
| - of it: SHA-256, 1920x1080 | 2.87 ms | 2.24 ms | 2.94 ms | 2.86 ms |
| Camera: sign one row (ML-DSA-44) | 0.227 ms | 0.164 ms | 0.542 ms | 0.221 ms |
| Camera: Merkle root of 60 rows | 2.33 ms | 1.7 ms | 2.36 ms | 2.32 ms |
| Server: check one row signature | 0.118 ms | 0.0885 ms | 0.126 ms | 0.119 ms |
| Server: read and hash a 30 s copy, 320x240 | 425 ms | 436 ms | 454 ms | 790 ms |
| Server: search it in 1 hour of footage, changing scene (`content_match`) | 94.1 ms | 71.2 ms | 94.9 ms | 93.6 ms |
| Server: search it in 1 hour of footage, still scene (`content_match`) | 8.49 s | 8.75 s | 10.11 s | 8.70 s |
| Server: search it in 1 day of footage, changing scene (`content_match`) | 553 ms | 421 ms | 560 ms | 551 ms |
| Server: search it in 1 day of footage, still scene (`inconclusive`) | 2.32 s | 2.27 s | 2.98 s | 2.31 s |

The two rounds differ by up to 28 % on single steps, because the laptop changes its clock speed. Use the numbers as a size, not to the last digit.

## What it shows

- **The camera side keeps up.** A 10 s piece of 1080p video at 30 frames a second needs about 2.1 s, so about a fifth of the time available; 320x240 needs about 0.15 s.
- **Decoding is nearly all of it** in large pictures. SHA-256, the signature and the Merkle tree take 3 ms or less each.
- **Searching depends on the scene, not only on the length.** With changing footage a day is searched in about half a second. If everything looks the same, an hour can take about 9 s, because many places fit and each has to be compared. A day is then faster than an hour, because a limit on the work stops the search and the answer is `inconclusive`.

## Limits

- The 720p and 1080p pictures are scaled up from a 320x240 clip. A real HD camera gives more detail, so decoding may take longer.
- The made-up archive rows are two extremes: random hashes, and one hash repeated. Real archives lie between them.
- Not included: recording itself, person detection, the blockchain, the network and the database.
- One laptop. A Raspberry Pi was not measured. Processor time at 1080p is about 5 s per 10 s, spread over several cores, so a small board may not manage 1080p (an estimate, not a measurement).
