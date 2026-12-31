"""The verdicts of the old system (tag k2a-v3-final) on given files, for system_verify.py.

Run with PYTHONPATH set to a checkout of the tag, so that edge and server are the old ones.
Input: JSON lines {"rows": rows.json of an export folder, "segments": [its files], "uploads":
{name: file}}. Output: JSON lines {name: verdict}. The rows are described again by the old camera.
"""

import json
import sys

from edge import segments
from server import verify

assert segments.HASH_TAG == "v3np", "PYTHONPATH must point to the tag k2a-v3-final"
for text in sys.stdin:
    job = json.loads(text)
    rows = [
        verify.Candidate(*r[:2], segments.describe(path, None, 1e6).k2a, *r[3:])
        for r, path in zip(job["rows"], job["segments"], strict=True)
    ]
    out = {}
    for name, path in job["uploads"].items():
        info = verify.inspect(path)
        out[name] = verify.decide(info, [], rows).verdict
    print(json.dumps(out), flush=True)
