#!/usr/bin/env bash
# End-to-end smoke test of the whole stack on a recorded clip (local chain only).
#
#   scripts/smoke.sh [clip]     default: test_videos/Shoplifting/Shoplifting003_x264.mp4
#
# Passes (exit 0) only if, within 3 minutes: a batch is sealed and indexed; a person alert
# reaches the Live WebSocket through the UI's proxy; a recorded segment verifies as an exact,
# sealed match with a valid camera signature; its CRF-28 re-encode verifies as a sealed content
# match; 10 s of an unrelated clip matches nothing; and five exports of the sealed segments 1-6
# with known edits (experiments/make_exports.py: exact, CRF 28, both ends trimmed, a segment cut
# out, foreign footage spliced in) each get a verdict their expected/<name>.json allows. The
# stack is always torn down.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
clip=${1:-test_videos/Shoplifting/Shoplifting003_x264.mp4}
other=test_videos/Normal_Videos_for_Event_Recognition/Normal_Videos_015_x264.mp4
for f in "$clip" "$other"; do
  [[ -f $f ]] || { echo "clip not found: $f"; exit 2; }
done
API=http://127.0.0.1:8600
OUT=.dev/smoke
mkdir -p "$OUT"
fail() { echo "FAIL: $1"; exit 1; }
listener=""
started=0
exports="" # this run's export directory
cleanup() {
  [[ -n $listener ]] && kill "$listener" 2>/dev/null
  [[ -n $exports ]] && rm -rf -- "$exports"
  [[ $started == 1 ]] && ./dev.sh down >/dev/null 2>&1 # never a stack someone else started
}
trap cleanup EXIT
trap 'exit 130' INT TERM # exit runs the EXIT trap, so Ctrl-C also tears the stack down

# up refuses (and starts nothing) if a dev stack is already running; on a later failure it
# stops what it started itself.
SEAL_ROWS=6 DETECTOR=person ./dev.sh up "file:$(realpath "$clip")" || fail "stack did not start"
started=1

# Listen on the Live socket (Node 22 has WebSocket built in) while the first batch is recorded.
[[ -s $HOME/.nvm/nvm.sh ]] && source "$HOME/.nvm/nvm.sh" >/dev/null && nvm use 22 >/dev/null
timeout 180 node -e '
  const ws = new WebSocket("ws://localhost:5173/api/live");
  ws.onmessage = (m) => { if (JSON.parse(m.data).type === "alert") { console.log(m.data); process.exit(0) } };
  ws.onerror = () => process.exit(1);
' >"$OUT/alert.json" 2>/dev/null &
listener=$!

echo "waiting for the first sealed batch (up to 180 s)"
n=0
for ((i = 0; i < 90; i++)); do
  n=$(curl -s -m 2 "$API/api/chain" | jq '[.cameras[].batches[]] | length' 2>/dev/null)
  [[ ${n:-0} -ge 1 ]] && break
  sleep 2
done
[[ ${n:-0} -ge 1 ]] || fail "no batch sealed in 180 s; see .dev/logs/"
echo "  batch sealed"
wait "$listener" && grep -q '"person"' "$OUT/alert.json" || fail "no person alert on /api/live"
echo "  alert: $(cat "$OUT/alert.json")"

check() { # check <file> <jq condition>
  local out
  out=$(curl -s -m 120 -F "file=@$1" http://localhost:5173/api/verify)
  echo "  $(basename "$1"): $(jq -c '{verdict, trust, pq_signature, seq: .match.seq, distance: .match.distance}' <<<"$out")"
  jq -e "$2" <<<"$out" >/dev/null
}
sealed='.trust == "sealed" and .pq_signature == "valid"'
seg=$(find .dev/edge-data/segments -name '*.mp4' | sort | sed -n 2p) # the 2nd segment, in batch 1
[[ -n $seg ]] || fail "no recorded segment found"
check "$seg" ".verdict == \"exact\" and $sealed" || fail "exact copy did not verify as sealed"
ffmpeg -loglevel error -y -i "$seg" -c:v libx264 -crf 28 "$OUT/reencoded.mp4" || fail "ffmpeg"
check "$OUT/reencoded.mp4" ".verdict == \"content_match\" and $sealed" ||
  fail "re-encode did not verify as a sealed content match"
ffmpeg -loglevel error -y -t 10 -i "$other" -map 0:v:0 -c:v libx264 "$OUT/unrelated.mp4" || fail "ffmpeg"
check "$OUT/unrelated.mp4" '.verdict == "no_match"' || fail "an unrelated clip matched"

# Segments 1-6 are batch 1 (SEAL_ROWS=6), sealed and indexed by now.
names="exact crf28 trim_both cut_segment splice"
exports=$(mktemp -d "$OUT/exports.XXXXXX") || fail "mktemp"
uv run python experiments/make_exports.py --logbook .dev/edge-data --first-seq 1 --segments 6 \
  --only "${names// /,}" --out "$exports" || fail "make_exports.py failed"
for name in $names; do
  out=$(curl -sS --fail-with-body -m 120 -F "file=@$exports/$name.mp4" http://localhost:5173/api/verify) ||
    fail "export $name: /api/verify failed: $out"
  want=$(jq -c .verdicts "$exports/expected/$name.json") || fail "export $name: no expected file"
  echo "  export $name: $(jq -c '{verdict, spans: [.match.spans[]? | "\(.type) \(.seq // "-")"],
    recording: [.match.recording[]? | "\(.type) \(.seq // "-")"]}' <<<"$out") expected $want"
  jq -e --argjson want "$want" '.verdict as $v | ($v | type) == "string" and ($want | any(.[]; . == $v))' \
    <<<"$out" >/dev/null || fail "export $name: verdict outside $want"
done
echo "PASS"
