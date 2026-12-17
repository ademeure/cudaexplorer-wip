#!/usr/bin/env bash
# Stop the gateway (and optionally the backends with --all).
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
source "$PWD/lib.sh"
PIDFILE="$PWD/logs/gateway.pid"
pid="$(gateway_pid)"
if [[ -n "$pid" ]]; then
  kill "$pid" && echo "stopped gateway (pid $pid)"
else
  echo "gateway not running"
fi
rm -f "$PIDFILE"

# Stop one backend BY PID, and only if THIS checkout owns it.
stop_backend() {
  local name=$1 host=$2 port=$3 pid
  if [[ "$host" != "127.0.0.1" && "$host" != "localhost" ]]; then
    echo "note: $name backend is remote ($host:$port) — not stopping it"
    return
  fi
  pid=$(listener_pid "$port")
  if [[ -z "$pid" ]]; then
    echo "$name not running"
  elif listener_owned "$name" "$port"; then
    kill "$pid" && echo "stopped $name (pid $pid, port $port)"
  else
    echo "left $name on port $port alone (pid $pid is not this checkout's)"
  fi
}

if [[ "${1:-}" == "--all" ]]; then
  # This was `pkill -f "viewer/serve.py"` + `pkill -f "lineinfo_split.cli serve"`.
  # Both are wrong twice over on a box shared with other checkouts and other
  # agent sessions: they signal EVERY matching process rather than ours, and
  # they kill the externally-managed (systemd) viewer that start.sh explicitly
  # refuses to touch — "a valid externally-managed backend: leave it untouched
  # and proxy to it". Ask the configured port who is listening, confirm it is
  # ours with start.sh's own predicate, and signal that one PID.
  if [[ -f gateway.env ]]; then
    GW_APPS="$(getkey GW_APPS)"
    for_each_app stop_backend
  else
    echo "no gateway.env — cannot tell which backends belong to this checkout;" \
         "stopping nothing (run ./setup.sh, or kill the PID yourself)" >&2
  fi
fi
