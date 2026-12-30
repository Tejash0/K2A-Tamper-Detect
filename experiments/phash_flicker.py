"""Can a crafted copy silence the weighted vote? Practice clips only, on the hashes of frames.

The weights of the vote come from the uploaded copy. Here the per-frame hashes of a clip's crf28
export are mixed with those of another practice clip, and both hashes of phash_verify.py judge the
result against the clip's own archive. No mixed video is encoded and no rule was set beforehand.
Results: phash_verifier.md. Needs the caches of phash_verify.py --set dev (about 8 minutes).
"""

import os
from collections import Counter, defaultdict

import numpy as np
import phash_verify as v

SHIFT = 7  # the other video is the clip this many places further on


def uploads(a: np.ndarray, b: np.ndarray, bits: int) -> dict[str, np.ndarray]:
    k = np.arange(len(a))
    negative = b ^ np.array((1 << bits) - 1, dtype=b.dtype)
    return {
        "honest copy": a,
        "other video only": b,
        "every 3rd frame from the other video": np.where(k % 3 == 0, b, a),
        "every 2nd frame from the other video": np.where(k % 2 == 0, b, a),
        "2 of 3 frames from the other video": np.where(k % 3 != 0, b, a),
        "other video, every 2nd frame negative": np.where(k % 2 == 0, negative, b),
    }


def main() -> None:
    paths = v.clips("dev", None)
    count = defaultdict(Counter)
    for i, src in enumerate(paths):
        out, rows = v.archive_of(src)
        pts, mine = v.tracks(os.path.join(out, "crf28.mp4"))
        other, _ = v.archive_of(paths[(i + SHIFT) % len(paths)])
        times, theirs = v.tracks(os.path.join(other, "crf28.mp4"))
        at = np.minimum(np.searchsorted(times - times[0], pts - pts[0]), len(times) - 1)
        for m, bits in (("k2a", 32), ("phash", 64)):
            for name, track in uploads(mine[m], theirs[m][at], bits).items():
                count[name, m][v.MATCHERS[m].match(pts, track, rows[m]).verdict] += 1
    print(len(paths), "clips")
    for (name, m), verdicts in count.items():
        print(f"{name:40} {m:6}", dict(verdicts.most_common()))


if __name__ == "__main__":
    main()
