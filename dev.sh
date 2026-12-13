#!/usr/bin/env bash
# Bring the K2A stack up or down with one command (local Hardhat chain only).
#
#   ./dev.sh up [source]   chain, deploy EvidenceLogV2, register the camera, server, edge, UI
#                          source: v4l2:/dev/video0 (default) | file:<path> | lavfi:<graph>
#   ./dev.sh down          stop everything this script started (edge first, so it can drain)
#   ./dev.sh status        what is running
#   ./dev.sh logs <chain|server|edge|frontend>
#
# Env: SEAL_ROWS (rows per batch; default 6 = one batch a minute), DETECTOR (person|motion|none;
# default person).
# Every `up` starts a fresh chain, so .dev/edge-data and .dev/server-data are wiped too: the
# edge's logbook and every signature are bound to one deployment.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT=$PWD
DEV=$ROOT/.dev
LOGS=$DEV/logs
mkdir -p "$LOGS"

CHAIN_PORT=8545
SERVER_PORT=8600
FRONTEND_PORT=5173
CAMERA=cam-01
SEAL_ROWS=${SEAL_ROWS:-6}
DETECTOR=${DETECTOR:-person}
# Hardhat's deterministic accounts #0 (deployer = admin) and #1 (edge submitter).
# Public keys of a local test chain; never use them anywhere else.
ADMIN_KEY=0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80
EDGE_KEY=0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d
EDGE_ADDR=0x70997970C51812dc3A010C7d01b50e0d17dc79C8
PY=(uv run --extra edge --extra server python)

c_ok()   { printf '  \033[32m✓\033[0m %s\n' "$1"; }
c_bad()  { printf '  \033[31m✗\033[0m %s\n' "$1"; }
c_info() { printf '  \033[2m%s\033[0m\n' "$1"; }
step()   { printf '\n\033[1m%s\033[0m\n' "$1"; }

use_node22() { # Hardhat is tested under Node 22 (.nvmrc)
  [[ -s $HOME/.nvm/nvm.sh ]] || return 0
  # shellcheck disable=SC1091
  source "$HOME/.nvm/nvm.sh" >/dev/null && nvm use 22 >/dev/null 2>&1
}

started_at() { ps -o lstart= -p "$1" 2>/dev/null | xargs; }

start() { # start <name> <cmd...>: own process group (pgid = pid); .dev/<name>.pid = pid + start time
  local name=$1
  shift
  setsid "$@" >"$LOGS/$name.log" 2>&1 </dev/null &
  echo "$! $(started_at $!)" >"$DEV/$name.pid"
}

pid_of() { # prints the pid if that process group is still the one we started
  local pid when
  read -r pid when 2>/dev/null <"$DEV/$1.pid" || return 1
  [[ $pid =~ ^[0-9]+$ && $pid -gt 1 ]] || return 1
  kill -0 -- "-$pid" 2>/dev/null || return 1 # nothing left in the group
  # A live leader with another start time is a recycled pid, not ours.
  if kill -0 "$pid" 2>/dev/null && [[ $(started_at "$pid") != "$when" ]]; then
    return 1
  fi
  echo "$pid"
}

alive() { pid_of "$1" >/dev/null; }

wait_until() { # wait_until <seconds> <cmd...>: true once cmd succeeds, false at the deadline
  local secs=$1 i
  shift
  for ((i = 0; i < secs * 2; i++)); do
    "$@" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  return 1
}

rpc_up() {
  curl -sf -m 2 -X POST -H 'Content-Type: application/json' \
    --data '{"jsonrpc":"2.0","method":"eth_blockNumber","params":[],"id":1}' \
    "http://127.0.0.1:$CHAIN_PORT" | grep -q result
}

port_busy() { ss -ltnH "sport = :$1" 2>/dev/null | grep -q .; }

stop_one() { # TERM the whole process group, wait up to <secs> for all of it, then KILL
  local name=$1 secs=${2:-10} pid i
  if pid=$(pid_of "$name"); then
    kill -TERM -- "-$pid" 2>/dev/null
    for ((i = 0; i < secs * 2; i++)); do
      kill -0 -- "-$pid" 2>/dev/null || break
      sleep 0.5
    done
    if kill -0 -- "-$pid" 2>/dev/null; then
      kill -KILL -- "-$pid" 2>/dev/null
      c_info "force-killed $name"
    else
      c_ok "stopped $name"
    fi
  fi
  rm -f "$DEV/$name.pid"
}

cmd_down() {
  step "Stopping"
  stop_one edge 30 # it seals what it holds before exiting
  stop_one frontend
  stop_one server
  stop_one chain
  return 0
}

fail() {
  c_bad "$1"
  c_info "stopping what was started"
  cmd_down >/dev/null
  return 1
}

cmd_up() {
  local source=${1:-v4l2:/dev/video0} name
  step "Preflight"
  for name in chain server edge frontend; do
    alive "$name" && { c_bad "$name already running; run ./dev.sh down first"; return 1; }
  done
  for p in $CHAIN_PORT $SERVER_PORT $FRONTEND_PORT; do
    port_busy "$p" && { c_bad "port $p is in use by another program"; return 1; }
  done
  command -v ffmpeg >/dev/null || { c_bad "ffmpeg not on PATH"; return 1; }
  [[ -d node_modules && -d frontend/node_modules ]] || {
    c_bad "run: npm install && (cd frontend && npm install)"
    return 1
  }
  [[ $DETECTOR != person || -f models/yolov8n-320.onnx ]] || {
    c_bad "models/yolov8n-320.onnx missing (needed for DETECTOR=person)"
    return 1
  }
  use_node22
  c_ok "ports free, node $(node -v), source $source, detector $DETECTOR, $SEAL_ROWS rows/batch"
  rm -rf "$DEV/edge-data" "$DEV/server-data"

  step "Chain (:$CHAIN_PORT)"
  start chain npx hardhat node --port "$CHAIN_PORT"
  wait_until 60 rpc_up || fail "chain did not come up; see $LOGS/chain.log" || return 1
  c_ok "hardhat node ready"

  step "Deploy"
  # --reset: Ignition caches deployments, but every `hardhat node` is a brand new chain.
  npx hardhat ignition deploy ./ignition/modules/EvidenceLogV2.ts --network localhost --reset \
    >"$LOGS/deploy.log" 2>&1 || fail "deploy failed; see $LOGS/deploy.log" || return 1
  local addr
  addr=$(jq -r '."EvidenceLogV2Module#EvidenceLogV2"' \
    ignition/deployments/chain-31337/deployed_addresses.json 2>/dev/null)
  [[ $addr == 0x* ]] || fail "could not read the deployed address" || return 1
  c_ok "EvidenceLogV2 at $addr"

  cat >"$DEV/server.toml" <<EOF
rpc_url = "http://127.0.0.1:$CHAIN_PORT"
contract = "$addr"
chain_id = 31337
data_dir = "$DEV/server-data"
confirmations = 0   # Hardhat mines only when a transaction arrives, and never reorgs
poll_s = 1.0
port = $SERVER_PORT
EOF
  cat >"$DEV/edge.toml" <<EOF
camera = "$CAMERA"
source = "$source"
data_dir = "$DEV/edge-data"
seal_rows = $SEAL_ROWS
detector = "$DETECTOR"
person_model = "$ROOT/models/yolov8n-320.onnx"

[chain]
rpc_url = "http://127.0.0.1:$CHAIN_PORT"
contract = "$addr"
key_env = "K2A_EDGE_ETH_KEY"

[server]
url = "http://127.0.0.1:$SERVER_PORT"
EOF

  step "Register camera $CAMERA"
  local pqhash
  pqhash=$(K2A_EDGE_ETH_KEY=$EDGE_KEY "${PY[@]}" -m edge.main --config "$DEV/edge.toml" \
    --show-registration 2>>"$LOGS/register.log" | sed -n 's/^pqKeyHash=//p')
  [[ $pqhash == 0x* ]] || fail "edge did not report its key; see $LOGS/register.log" || return 1
  K2A_ADMIN_KEY=$ADMIN_KEY "${PY[@]}" scripts/register_camera.py --rpc "http://127.0.0.1:$CHAIN_PORT" \
    --contract "$addr" --camera "$CAMERA" --pq-key-hash "$pqhash" --submitter "$EDGE_ADDR" \
    >>"$LOGS/register.log" 2>&1 || fail "registerCamera failed; see $LOGS/register.log" || return 1
  c_ok "registered (ML-DSA key hash ${pqhash:0:18}...)"

  step "Services"
  start server "${PY[@]}" -m server.main --config "$DEV/server.toml"
  wait_until 60 curl -sf -m 2 "http://127.0.0.1:$SERVER_PORT/api/health" ||
    fail "server did not come up; see $LOGS/server.log" || return 1
  c_ok "server :$SERVER_PORT"
  start edge env K2A_EDGE_ETH_KEY="$EDGE_KEY" "${PY[@]}" -m edge.main --config "$DEV/edge.toml"
  sleep 3
  alive edge || fail "edge exited; see $LOGS/edge.log" || return 1
  c_ok "edge recording"
  start frontend npm --prefix frontend run dev -- --port "$FRONTEND_PORT" --strictPort
  wait_until 60 curl -sf -m 2 "http://localhost:$FRONTEND_PORT/" ||
    fail "frontend did not come up; see $LOGS/frontend.log" || return 1
  c_ok "frontend :$FRONTEND_PORT"
  cmd_status
}

cmd_status() {
  step "Status"
  local name
  for name in chain server edge frontend; do
    if alive "$name"; then
      c_ok "$(printf '%-9s' "$name") pid $(pid_of "$name")"
    else
      c_bad "$(printf '%-9s' "$name") not running"
    fi
  done
  local health
  health=$(curl -s -m 3 "http://127.0.0.1:$SERVER_PORT/api/health" 2>/dev/null)
  [[ -n $health ]] && c_info "server health: $health"
  printf '\n  Open \033[4mhttp://localhost:%s\033[0m\n' "$FRONTEND_PORT"
  c_info "logs: ./dev.sh logs <chain|server|edge|frontend>"
}

cmd_logs() {
  local f="$LOGS/${1:-}.log"
  [[ -n ${1:-} && -f $f ]] || { echo "usage: ./dev.sh logs <chain|server|edge|frontend>"; return 1; }
  tail -f "$f"
}

case "${1:-up}" in
  up) cmd_up "${2:-}" ;;
  down) cmd_down ;;
  status) cmd_status ;;
  logs) cmd_logs "${2:-}" ;;
  *) sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;;
esac
