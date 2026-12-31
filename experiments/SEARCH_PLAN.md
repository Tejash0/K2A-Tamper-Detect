# K2A hash search: project context and test plan

Read this whole file before working on the hash search. Nothing loads it automatically.
**Since 2026-12-31 the programs named here are only in the tag `k2a-v3-final`.**
Status (2026-12-24): first trial done, rules revised after it and after an independent review (section 11). **The full run starts only when the user says so, in a new conversation. How to run it: section 10.**
Status (2026-12-27, midday): steps 1 to 3 are done and no design passed step 3. One new final test, step 4, is fixed in section 12.
**Status (2026-12-27, evening): the search is finished. All three designs passed step 4. Results, both final tests: `search_results.md`. The system still uses today's hash; the winner has not been through `server/verify.py`. The two status lines above are history.**

## 1. The project in short

K2A records CCTV as 10 s segments. Each segment gets a SHA-256 (exact file) and a perceptual hash, K2A (what the picture roughly looks like). Rows are signed and anchored on a blockchain. When someone uploads a video, SHA-256 proves an untouched file; K2A finds which recording a re-compressed copy came from.

Today's hash is K2A v3 `norm.128.nb.plus` (`k2a/hash_v3.py`, buckets in `k2a/hash_v2.py`): 32x32 gray frame, brightness stretch, 16 blocks, "+" shape, 2 bits per block, majority vote over 8 parts of 1.25 s = 256 bits.
On the 59 usable development clips it matches 89.98 % of honest copies at a limit of 2 bits (`roc_v3_dev.md`). pHash-512 gets 98.50 % on the same data.

Earlier studies changed how the bits are made. This search tests how the bits should be divided over picture, questions and time, in every combination.

Read also: `k2a/hash_v3.py`, `k2a/hash_v2.py`, `experiments/harness.py`, `experiments/analyze.py`.

## 2. Hard rules for everyone who works on this

- The search consists of `experiments/search_select.py`, `experiments/search_prepare.py`, `experiments/search.py`, `experiments/search_run.sh`, `tests/test_search_prepare.py`, `tests/test_search.py` and the two `search_step*_manifest.csv` files, and for step 4 of `experiments/search_select4.py`, `tests/test_search_select4.py`, `search_step4_dropped.csv` and `search_step4_manifest.csv`. Do not change any other file, and never change the manifests. Never touch `experiments/*.csv`, `k2a/`, `server/`, `edge/`, `contracts/`.
- No git commits, no installs, no camera, no dev stack.
- Everything generated goes under `experiments/.cache/search/` or `experiments/.cache/search_stepN/` (gitignored). Never delete other folders in `.cache/`.
- Use the project environment without syncing: `uv run --no-sync python ...`.
- **The laptop is in use: 12 threads, 7 GB RAM, about 3 GB free.** Run anything heavier than a unit test as
  `systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout <limit> uv run --no-sync python ...`
  with at most 4 workers. One heavy job at a time.
- Long jobs must be resumable: write to a temporary name, then `os.replace`. A finished output is never recomputed.
- Do not look at, hash or decode clips outside the development list (`experiments/results.csv`). The others are kept for steps 2 and 3, and step 3's clips are prepared only after step 2 is final.
- Never use the em dash character. Never claim that K2A "detects tampering" in general.
- Report faithfully. If a check fails, say so with the output.

## 3. Fixed parts

Grayscale; brightness stretch on; every frame used; 2 or 3 bits per block; at most 512 bits per hash row; a row covers at least 2.5 s.

## 4. The design space: 52,272 designs

| Field | Values | Meaning |
|---|---|---|
| `img` | 32, 64 | Gray frame size (cv2 INTER_AREA from the full luma) |
| `grid` | 4, 8 | Blocks per side; block side p = img / grid pixels |
| `ovb` | 0, 1 | 1: blocks start every p/2 pixels, giving (2 grid - 1)^2 blocks |
| `shape` | diag, x, plus, star, full | Pixels averaged in a block |
| `stretch` | 2, 5 | Percentiles s and 100 - s map to 0 and 255, per frame, exactly as `hash_v3._stretch` |
| `ref` | 128, mean | Bit 1: level >= 128, or level > mean of the frame's block levels |
| `quest` | R, B, L, T, N, M; or a pair of them | 1 extra question for 2 bits, 2 for 3 bits. L and T only with margin 2 or 4 |
| `margin` | 0, 2, 4 | A question is true when level > other + margin. Bit 1 has no margin |
| `part` | 1.25 s, 0.625 s, 1/3 s | Length of a time part |
| `ovt` | 0, 1 | 1: parts start every half part |
| `join` | vote, weighted, average | How a part's frames give its bits |

Exact definitions:

- **Shapes** on an 8x8 block: diag = main diagonal (8 pixels), x = both diagonals (16), plus = rows 3, 4 and columns 3, 4 (28), star = x or plus (40), full (64). On 4x4: diag 4, x 8, plus = rows 1, 2 and columns 1, 2 (12), and star equals full, so star is left out. On 16x16: each 8x8 mask pixel becomes 2x2 pixels.
- **Level** = mean of the shape's pixels after the stretch, in float64 (so ties behave as in `hash_v3`).
- **Neighbours** are one full block width away: 1 grid step without overlap, 2 steps with overlap.
  R = the block to the right, L = to the left, both wrapping in the row. B = the block below, T = above, both wrapping in the column.
  N = mean of the up to 8 surrounding blocks that exist (no wrap).
  M = the same block one part length earlier: the latest frame at least `part` seconds earlier. No such frame: the bit is 0.
- **vote**: each bit is 1 when at least half of the part's frames say 1 (as `hash_v2.buckets`).
- **weighted**: same bits as vote. In a comparison each differing bit counts round(15 * |2f - 1|), where f is the share of 1 votes on the **copy's** side.
- **average**: average the levels over the part's frames, then ask the questions once. M compares with the average of the part that starts one part length earlier.
- **Parts**: times in integer microseconds from the segment's first frame, part k = [k * step, k * step + part), step = part or part / 2, edges rounded. A frame belongs to a part by its time. Only parts that end within 10 s count.
- **L and T with margin 0 are left out**: apart from exact ties they are R and B again. With a margin they carry new information, so they are in. Per layout this gives 4 + 6 + 6 question choices for 2 bits and 6 + 15 + 15 for 3 bits (margins 0, 2, 4).
- **Ties**: for vote and weighted, bit 1, R, B, L and T compare bare float64 levels, exactly as `hash_v3`. For N, M and every comparison of `average`, levels within 1e-10 count as equal, because a mean of equal values can differ by float noise.
- **Empty part**: all its bits are 0 and its weight is 0. Weights round half to even.

**Allowed layouts.** With n = bits per part: rows = floor(512 / n) parts, and rows * step must be at least 2.5 s. This leaves 38 layouts and 52,272 designs. (Recording is continuous, so a row simply holds the next floor(512 / n) parts; it does not have to line up with 10 s.) The code must compute this number and a test must check it.

**256 or 512 bits is packing.** All designs are compared on the same 10 s of video, using every part in it. How many blockchain rows hold those bits is decided at the end.

**Batches.** One batch = one level stream (img, grid, ovb, shape, stretch): 58 batches. Every design in a batch reuses the same block levels, so this is far cheaper than mixed batches. Mixing was only needed for dropping designs early, and nothing is dropped. The batch with today's hash runs first.

## 5. Test data

Development clips: the clips of `experiments/results.csv`, first 6 full 10 s segments each, cut as the edge cuts them, in 3 sources (original, lowlight15, lowlight33). This is 274 segments per source, 822 in all. Reuse `harness.cut`, `harness.encode`, `harness.SOURCES`, `harness._full` and `make_exports.CONDITIONS`, so the existing cache is used.

**Honest copies (6)**, each must still match:

| Name | How |
|---|---|
| crf23, crf28, half | As in `make_exports.CONDITIONS` |
| heavy | libx264, preset veryfast, CRF 35 |
| fps15 | `fps=15` filter, CRF 23 |
| trim | Frames of the crf28 copy from 0.6 s to 9.4 s, times kept. Only parts fully inside are compared (for M, the part one length earlier must be inside too); the distance is scaled to 10 s |

**Edits (3)**: 0.5, 1 and 2 s of frames replaced in the crf28 copy by the frames of the crf28 copy of **another segment of the same clip and source**. The swap is done on the decoded gray frames. Position and donor are random with a fixed seed, the same for every design, and not aligned to parts. An edit counts only if the picture really changes: in at least half of the replaced frames, at least one 8x8-pixel cell of the 64x64 frame differs by 10 levels or more on average. Try up to 10 positions and donors; otherwise the segment has no edit of that length. Report how many there are.

**Report only (original source)**: bright, darken, overlay. Not part of the score.

**Known simplification**: the copy's time offset is given, not searched. The real verifier searches it, which can raise false matches. So the final candidates must also go through `server/verify.py` before any system change.

## 6. Scoring

For each design:

1. **Distance** D = differing bits over the 10 s (weighted sum for `weighted`, with the copy's weights).
2. **Wrong pairs** (for false matches). Queries: every segment as original and as each of the 6 honest copies. References: every **other** original segment of the same source. Every ordered pair counts, for every join. A trimmed query is compared and scaled exactly like a trimmed copy.
   *Different-video* pairs come from two clips, *same-video* pairs from one clip.
3. **Match limit t** = the largest t with **zero** different-video matches and **at most 70 % of the same-video matches that today's hash has at its 2-bit limit on the same pairs**. No such t >= 0: the design is out.
   Reason: the old 0.1 % rule pools both kinds, so it allows more same-video mistakes simply because a set has more clips (about 6 % here, about 24 % with 200 clips). The new rule means the same on every set. On the development clips the old rule must also give t = 2 for today's hash, as in `roc_v3_dev.md`, and a check confirms it.
   **Today's hash as the reference is always used at 2 bits, in all three steps**, in its own row named `today`. The same design inside a batch is an ordinary candidate, and its fitted limit may differ on other clips.
   Why 70 % and not 100 %: a limit set exactly at today's count goes over it on new clips about half the time (48 % in 200 random halvings of the development clips, 60 best designs of one batch; 30 % with 70 %, and less with 200 clips instead of 30). Step 3 then tests against the full count.
   A design without a limit matches nothing: its copies score is 0.
4. **Copies score** = mean over the 6 honest conditions of the share with D <= t.
5. **Edit limits**: d_k = distance in part k. Two statistics: the largest d_k, and the largest sum over r neighbouring parts, r chosen so that part + (r - 1) * step is closest to 1.25 s (the smaller r on a tie). If r = 1 there is one statistic. A copy is flagged when either statistic is above its limit. For an integer a, each limit is the smallest value that at most a honest copies exceed; take the largest a for which at most 0.5 % of all honest copies are flagged **by either**. (Goal agreed with the user: at most 1 % on new clips.)
6. **Edits score** = mean over 0.5, 1 and 2 s of the share of edits flagged.
7. **Qualified** = the copies score is at least 2 points (0.02) above today's hash's on the same data. The room is there for the same reason: the difference from today's hash varies by about 1 point (standard deviation) between sets of 200 clips.
8. **Ranking** = qualified designs by edits score, then copies score, then fewer bits, then name. Compare exact fractions of counts, never rounded numbers.
9. **Size classes** by bits per 10 s: 256 or fewer, up to 512, up to 1,024, any size. Each has its own ranking, so a big hash cannot hide a good small one.

Also stored: t, old-rule t, different-video and same-video match counts and pair counts, smallest different-video distance, the count behind every share, honest share flagged, and for bright, darken and overlay both the share matched and the share flagged.

Report only: for each edit length, also the share flagged where the unedited crf28 copy of the same segment was **not** flagged, so a flag that was there before the edit is visible.

**pHash-512 reference** (not a candidate, row `phash512`): one extra row scored the same way. Per 1.25 s part, `imagehash.phash` (64 bits) of the frame nearest the part's middle (as `harness._middles`), from the stored 64x64 frames. Compared once with the full-resolution pHash of the earlier study over all 822 originals: 2.74 of 512 bits apart on average (median 2, maximum 16), and 97.93 % instead of 98.50 % matched at its old limit. Call it "pHash-512 on 64x64 input" in the paper.

## 7. The three steps

| Step | Clips | What |
|---|---|---|
| 1 | 59 development clips | All designs |
| 2 | 200 unused clips (`search_step2_manifest.csv`) | 50 designs: the first 10 of each size class, then the next best of any size until there are 50. Limits set again on these clips |
| 3 | 200 other unused clips (`search_step3_manifest.csv`) | The best design of each size class in step 2, today's hash and pHash-512. Limits **fixed** from step 2, run **once** |

Both manifests were chosen on 2026-12-24 by `search_select.py`, before any full-run result existed: random clips of at least 20.5 s (two segments, so edits have a donor), none used before, the same number per category in both sets.

**Step 3 pass rules**, for each candidate: zero different-video matches; no more same-video matches than today's hash at 2 bits; at most 1 % of honest copies flagged; copies score at least today's; edits score above today's. The first candidate for the system is the any-size winner; the others are reported as smaller options. If none passes, today's hash stays, and that is reported. Every rule is checked by the program and shown per candidate. A candidate that fails is never called a winner. 95 % intervals come from resampling whole clips (2,000 times, fixed seed) for the copies score, the edits score, the honest share flagged, and the difference from today's hash in the first two. Wrong pairs are reported as counts, without an interval: zero seen does not mean zero in the world.

**After step 3**, before any system change: the winner goes through `server/verify.py`, because this search is given the copy's time offset and the real verifier has to find it.

## 8. Program interfaces

`experiments/search_prepare.py [--manifest CSV] [--videos DIR] [--out DIR] [--clips N] [--workers W]`
- Defaults: the development clips and `experiments/.cache/search/`. Steps 2 and 3 use `--manifest experiments/search_stepN_manifest.csv --videos videos --out experiments/.cache/search_stepN`.
- Writes one file per clip and source: `<out>/frames/<source>/<clip stem>.npz` (uncompressed `np.savez`). Keys per segment i and condition c in (`orig`, crf23, crf28, half, heavy, fps15, and for original also bright, darken, overlay): `s{i}_{c}_pts` (float64 seconds), `s{i}_{c}_g32` (n, 32, 32 uint8), `s{i}_{c}_g64` (n, 64, 64 uint8). Plus `segments` (int array of i).
- g32 must equal `k2a.video.iter_frames` exactly.
- A finished file is never recomputed, also when only one source of a clip is missing.
- Writes `<out>/edits.json`: seed, a list of {source, clip, segment, length_s, start_s, donor_segment, donor_start_s} with times from each segment's first frame, and the count of segments without an edit per length.
- Writes `<out>/index.json`, in a fixed order: the entries {source, category, clip, segments, file, sha256 of the file}, plus the sha256 of `search_prepare.py` and the ffmpeg, x264, PyAV, OpenCV and NumPy versions. So the index's own sha256 identifies the exact frames. Also `clips` (number in the clip list), `without_segments` (clips with no full segment) and `complete` (true only when every clip of the list is prepared or in `without_segments`).
- Edits are chosen and checked with the same frame selection that `search.py` uses to apply them (integer microseconds).
- The development frames were made on 2026-12-24 by the first version of the program. The current one rebuilt 36 of the 177 files from nothing with identical sha256.

`experiments/search.py --list | --check | --baseline | --batch NAME | --all | --rank | --status  [--workers W] [--index PATH] [--designs FILE] [--limits CSV]`
- `--check`: re-hash every frame file against the index, compare the index's `search_prepare.py` hash with the file, and check that every finished result belongs to these inputs; exit 1 on any problem. A damaged result is only reported, because `--all` makes it again.
- `--baseline`: today's hash and pHash-512; writes `results/baseline.json` (same-video match count and copies counts of today's hash). `--batch` and `--all` need it and stop with a clear message if it is missing or from other inputs.
- `--batch`: one batch. `--all`: every unfinished batch. Before starting any work, `--all` validates every finished result. If one batch fails, the others go on; the failure is printed and the exit code is 1.
- `--status`: finished and missing batches, average time, time left.
- `--rank`: merges all finished batches, checks that none is missing and that the index is `complete`, and writes `results/ranking.csv` and the list of 50 designs for step 2. Ranking is separate from scoring, so a batch never has to be repeated for it.
- `--designs FILE` (steps 2 and 3): only the named designs, one name per line; also writes one row per segment, condition and design (distance, matched, flagged) for the intervals.
- `--limits CSV` (step 3): use t and the edit limits of an earlier result and do not fit any. Then `--rank` gives the step 3 verdicts and intervals of section 7.
- Each batch writes `<index folder>/results/<batch>.csv` and then `<batch>.json` with seconds, peak memory, git commit and the sha256 of `search.py`, `index.json`, `edits.json`, `baseline.json` and the CSV itself. A batch is finished only if both files are there and agree.
- Files are flushed to disk (fsync) before the rename, so a power cut cannot leave a finished-looking broken result.
- Load one clip file at a time. A worker stays under about 600 MB.

## 9. Trial results so far

First trial (2026-12-24, old rules, results in `experiments/.cache/search/results_trial1/`): today's hash gave t = 2 and 89.98 % on crf23, crf28 and half, as expected. With the final code two batches took 158 s (32-pixel, 1,656 designs) and 400 s (64-pixel, 504 designs), at most 451 MB each. Early best design: `img32-grid4-ovb0-plus-stretch2-128-RN-m4-p0.625-ovt0-weighted` (copies 91.3 %, edits 27.0 %, against 82.8 % and 14.1 % today). It is a trial number on the clips used for choosing: do not quote it.

## 10. How to run it

**The code is frozen.** Do not edit `search.py`, `search_prepare.py` or the manifests: every result carries their sha256, and any edit, even a comment, makes finished results stale. sha256: `search.py` 13f12b88..., `search_prepare.py` aba6f03b..., step 1 `index.json` 354faa8f....

All commands from the repository root, in this order. Each step needs the one before it.

| Command | What | Time (estimate) |
|---|---|---|
| `experiments/search_run.sh start 1` | 52,272 designs on 59 clips | 2 to 4 h |
| `experiments/search_run.sh rank 1` | Ranking and the 50 designs for step 2 | seconds |
| `experiments/search_run.sh prepare 2` | Frames of 200 new clips, about 29 GB | 2 to 3 h |
| `experiments/search_run.sh start 2`, then `rank 2` | 50 designs, limits set again, winners per size | not measured, under a few hours |
| `experiments/search_run.sh prepare 3` | Frames of 200 other clips, about 29 GB. **Only after `rank 2` is final** | 2 to 3 h |
| `experiments/search_run.sh start 3`, then `rank 3` | The one final test: `verdict.csv` | under an hour |

- **Progress**: `experiments/search_run.sh status 1` (or 2, 3). Done when it says `inactive`, the last log line is `exit code 0` and no batch is left. The log is `run.log` in the step's folder.
- **Stop**: `experiments/search_run.sh stop`. **Resume, also after a crash, restart or empty battery**: the same `start` or `prepare` command. Only the batches in progress are lost (up to about 8 minutes each).
- **Laptop**: keep it on the charger with the lid open. The service stops the 60-minute idle suspend while it runs; closing the lid still suspends, which only pauses the run. Logging out or shutting down stops it; then resume.
- **Load**: 2 workers, lowest priority, at most 2 GB. `WORKERS=3` is allowed for step 1, never more than 2 for steps 2 and 3.
- **No system upgrade** (ffmpeg, Python packages) between starting and finishing a `prepare`: it then refuses to resume, on purpose.
- **`baseline: result is damaged`** in the log: run `uv run --no-sync python experiments/search.py --baseline` once, then start again.
- **"result is stale"** or **"not the file in the index"**: stop and find out what changed. Do not delete results to get past it.
- Look at step 3 once. Whatever it says is the result; no design or limit is changed afterwards.

Rehearsal (2026-12-24, 4 development clips per step, folder `search_rehearsal*`): all three steps ran through these commands, with a sudden kill and a damaged result in step 1. Its numbers mean nothing.

## 11. What changed after the first trial, and why

To be stated in the paper. Changed after 3 of 58 batches had been seen, all on development clips; steps 2 and 3 clips were not touched.

| Change | Reason |
|---|---|
| Winner = most edits caught among designs that match at least as many copies as today's hash (was: the lower of the two scores) | Edits caught was the lower score in all 895 scored designs, so copies never counted |
| L and T added with margins 2 and 4 | The plan wrongly called them duplicates |
| False matches measured with the copies as queries, not only originals | Weights and trimming act on the copy, so originals alone could hide false matches |
| Same-video false matches capped at today's hash's own count | The pooled 0.1 % rule depends on the number of clips |
| Edit limits fitted jointly; the second statistic always spans about 1.25 s | Designs with one and two statistics were not treated equally |
| Size classes | Larger hashes have an advantage |
| Room to spare when limits are set (70 % of same-video matches, 2 points on copies); step 3 stays strict | The rehearsal: designs exactly on the bar fail a strict final test by chance |

## 12. Step 4: one new final test, without double videos

Written on 2026-12-27, after step 3 and before any clip of step 4 was opened (only their durations were read).

**Why.** Step 3's verdict is "no candidate passes: today's hash stays", and it stands. All three designs failed one rule, "zero different-video matches". Afterwards every one of those matches, for all five hashes, was traced to one pair of files with the same footage: `Arrest009_x264.mp4` and `Shooting015_x264.mp4`. The set was never checked for double videos. Also found afterwards: step 3's `Robbery139` looks like the same recording as step 1's `Robbery003`, with another crop. Step 4 asks the same question again on clips that are checked first.

**Rules, fixed now:**

1. **Clips**: every clip of `videos/` that is in no earlier list and lasts at least 20.5 s (133 clips), minus those dropped by rule 3. No random choice and no quotas. The set is unbalanced: Robbery 58, RoadAccidents 41, Burglary 17, Stealing 12, five other categories 1 each.
2. **Finder** (`search_select4.py pairs`): the first 65 s of each clip (the test uses at most the first six segments), 2 frames per second, 32x32 gray, mean correlation of the pictures over 5 s at any time offset. A frame with a standard deviation under 3 gray levels counts as like nothing. Each new clip is compared with every other new clip and with all 800 used clips. **Every pair at 0.88 or more is viewed.** No K2A hash and no pHash is used, so the check cannot favour a hash. On the 800 used clips the finder puts the known double first (1.00) and gives `Robbery003` / `Robbery139` 0.89.
3. **A clip is dropped only if** the pictures show the same footage for at least 5 s (a shared opening counts), or the same place from the same camera. New against used: the new clip goes. New against new: the first by category and file name stays. Two readers judge the pictures apart from each other.
4. **Lookalikes stay in**: different places that look similar, black or plain screens, and every case that is still unclear after a second look. Dropping them would make the test easier.
5. **Designs, limits and pass rules** are those of step 3 (section 7): `step3_designs.txt` and the limits in step 2's `ranking.csv`. `search.py` and `search_prepare.py` stay frozen.
6. **Run once. The program's verdict is final**, also if a missed double turns up later. If no candidate passes, today's hash stays. Both final tests are reported, step 3's failure included.
7. Fewer than 100 clips left after the check: stop and ask the user.

**To state with the result**: fewer clips than step 3 and mostly from three categories, so zero wrong matches is weaker evidence; the finder can miss a very different crop and anything after 65 s; it is a second final test after a failed one; no long enough unused clip is left for a third.

| Command, in this order | What |
|---|---|
| `uv run --no-sync python experiments/search_select4.py pairs` | Pair list and pictures in `experiments/.cache/search_step4/screen/`. The pairs judged to be the same go into `same.csv` there (pair, reason) |
| `uv run --no-sync python experiments/search_select4.py write` | `search_step4_dropped.csv` and `search_step4_manifest.csv`, never replaced |
| `experiments/search_run.sh prepare 4` | Frames, about 18 GB |
| `experiments/search_run.sh start 4`, then `rank 4` | `verdict.csv` |

As after step 3, a winner still has to go through `server/verify.py` before any system change.

**Result (2026-12-27):** run once, on 127 clips after dropping 6 doubles. All three designs pass all five rules (`search_results.md`).
