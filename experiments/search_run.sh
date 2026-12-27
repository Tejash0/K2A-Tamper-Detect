#!/bin/sh
# Runs the hash search in the background (experiments/SEARCH_PLAN.md, sections 10 and 12).
#   search_run.sh prepare 2|3|4  make the frames of step 2, 3 or 4
#   search_run.sh start 1|2|3|4  check the data, then start or resume a step
#   search_run.sh status 1|2|3|4 service state, last log lines, progress
#   search_run.sh rank 1|2|3|4   results of a finished step, and the designs of the next one
#   search_run.sh stop           stop; only the batches in progress are lost
# The service is capped at 2 GB, has the lowest priority and keeps the laptop from suspending.
# WORKERS (default 2) and BASE (folder of step 1, for rehearsals) can be set.
set -eu
cd "$(dirname "$0")/.."
base=$(realpath "${BASE:-experiments/.cache/search}")
step=${2:-}
case "${1:-}:$step" in
stop:*) ;;
prepare:[234] | start:[1234] | status:[1234] | rank:[1234]) ;;
*) sed -n '2,8s/^# //p' "$0"; exit 2 ;;
esac
dir=$base
set -- "$1"
search="uv run --no-sync python -B experiments/search.py"
case "$step" in
2) dir=${base}_step2; set -- "$1" --designs "$base/results/step2_designs.txt" ;;
[34]) dir=${base}_step$step; set -- "$1" --designs "${base}_step2/results/step3_designs.txt" \
    --limits "${base}_step2/results/ranking.csv" ;;
esac
command=$1
shift
set -- --index "$dir/index.json" --workers "${WORKERS:-2}" "$@"

service() { # a shell line, which gets the options above as "$@"
    line=$1
    shift
    mkdir -p "$dir"
    systemd-run --user --collect --unit=k2a-search -p WorkingDirectory="$PWD" \
        -p MemoryMax=2G -p MemorySwapMax=0 -p Nice=19 -p RuntimeMaxSec=4d -p TimeoutStopSec=30 \
        -p StandardOutput=append:"$dir/run.log" -p StandardError=append:"$dir/run.log" \
        -E PATH="$PATH" -E OMP_NUM_THREADS=1 -E OPENBLAS_NUM_THREADS=1 \
        systemd-inhibit --what=sleep --who=k2a-search --why="hash search is running" \
        sh -c "$line; code=\$?; echo \"exit code \$code\"; exit \$code" sh "$@"
}

case "$command" in
prepare) service 'uv run --no-sync python -B experiments/search_prepare.py "$@"' \
    --manifest "experiments/search_step${step}_manifest.csv" --videos videos --out "$dir" \
    --workers "${WORKERS:-2}" ;;
start) service "$search --check \"\$@\" && $search --baseline \"\$@\" && $search --all \"\$@\"" "$@" ;;
rank) $search --rank "$@" ;;
stop) systemctl --user stop k2a-search ;;
status)
    systemctl --user is-active k2a-search || true
    tail -n 4 "$dir/run.log" 2>/dev/null || true
    [ ! -f "$dir/index.json" ] || $search --status "$@"
    ;;
esac
