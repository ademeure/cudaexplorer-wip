#!/usr/bin/env bash
# funnel.sh — OPTIONAL off-tailnet exposure of the viewer + kernelscope via
# Tailscale Funnel. OFF BY DEFAULT: nothing here runs until you invoke it, and
# `./funnel.sh off` fully reverts it (verified), leaving your tailnet access untouched.
#
#   ./funnel.sh on        start the auth gateway (loopback) + open Funnel; prints URL + login
#   ./funnel.sh off       close Funnel (verified, surgical) + stop the gateway; tailnet stays up
#   ./funnel.sh status    show current state
#   ./funnel.sh selftest  assert auth/obfuscation locally WITHOUT going public (pass/fail exit)
#
# Layering (PUBLIC path only — the tailnet path is never touched):
#   internet --Funnel (real TLS)--> gateway :GW_PORT loopback (secret path prefix
#            + HTTP basic auth) --> viewer/kernelscope on 127.0.0.1:8765 and :8321
#
# The viewer and kernelscope listen on loopback, their default, so only the gateway
# reaches them; start them before `on`.
#
# Public Funnel port defaults to 8443. Override with GW_FUNNEL_PORT=10000. 443 is refused, because a
# node's own `tailscale serve` mapping often uses it, and this script never changes other mappings.
#
# SECURITY: the proxied apps run code (kernelscope /api/recompile compiles CUDA,
# /api/sassrun runs kernels). Anyone with BOTH the secret URL and the password can
# run code on this GPU box — treat gateway.env like an SSH key. That is why Funnel
# is off by default and why the auth gateway always sits in front of it.
set -euo pipefail
cd "$(dirname "$0")"

FPORT="${GW_FUNNEL_PORT:-8443}"          # public Funnel port (8443 | 10000)
# this checkout's own tmux session for its gateway, named from the checkout's physical path (a symlink to it names
# the same session), so on and off end only the gateway this checkout started, never another checkout's. The fixed
# width keeps tmux from taking one name for a prefix of another, and no name starts with gw-gateway, the session an
# older funnel.sh ends, which tmux would match by prefix.
TMUX_SESS="gw-funnel-$(printf '%s' "$(pwd -P)" | sha256sum | cut -c1-12)"
LOG="$PWD/logs"; ( umask 077; mkdir -p "$LOG" )
STATE="$LOG/funnel_state"                # gitignored (under logs/); records enabled port + gateway pid

# ---- helpers ---------------------------------------------------------------
# Helpers ending in pipelines MUST swallow non-zero exit (no-match, or head/SIGPIPE)
# — under `set -euo pipefail`, `x="$(helper)"` would otherwise abort the script.
magicdns() {
  local j; j="$(timeout 15 tailscale status --json 2>/dev/null || true)"
  [[ -n "$j" ]] || return 0
  printf '%s' "$j" | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("Self",{}).get("DNSName","").rstrip("."))
except Exception: pass' 2>/dev/null || true
}
# as lib.sh's getkey and proxy.py read gateway.env (spaces around the key and value dropped, the last line for a key
# counts), so funnel watches the port the gateway binds
getkey()   { grep -E "^[[:space:]]*$1[[:space:]]*=" gateway.env 2>/dev/null | tail -n 1 | cut -d= -f2- \
               | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' || true; }

# PID of the process listening on 127.0.0.1:<GW_PORT> ONLY (never a 0.0.0.0 bind,
# never another local port) — the authoritative "who is actually serving" check.
gw_listener_pid() {
  [[ -n "${GW_PORT:-}" ]] || return 0
  local out
  out="$(ss -tlnpH 2>/dev/null)" || return 1
  printf '%s\n' "$out" | awk -v a="127.0.0.1:$GW_PORT" '
    $4==a && match($0,/pid=[0-9]+/){ if (!seen) { print substr($0,RSTART+4,RLENGTH-4); seen=1 } }'
}
gw_running() { [[ -n "${GW_PID:-}" ]] && kill -0 "$GW_PID" 2>/dev/null \
               && [[ "$(gw_listener_pid)" == "${GW_PID}" ]]; }
# Whether anything listens on GW_PORT, on any address and of any user: ss shows another user's socket, though not
# its pid.
gw_port_taken() {
  [[ -n "$(ss -tlnH "sport = :$GW_PORT" 2>/dev/null)" ]]
}
# Whether the Funnel status shows port $1: 0 yes, 1 no, and 2 when the status cannot be read, which never counts as no.
funnel_on_port() {
  local out
  out="$(timeout 20 tailscale funnel status 2>/dev/null)" || return 2
  grep -qE "ts\.net:${1}([/ ]|$)" <<<"$out"
}

save_state()  { ( umask 077; printf 'FUNNEL_PORT=%s\nGW_PID=%s\n' "$FPORT" "${GW_PID:-}" > "$STATE" ); }
load_state()  { [[ -f "$STATE" ]] || return 1
                SAVED_FPORT="$(getstate FUNNEL_PORT)"; GW_PID="$(getstate GW_PID)"; }
getstate()    { grep -E "^$1=" "$STATE" 2>/dev/null | head -1 | cut -d= -f2- || true; }
clear_state() { rm -f "$STATE"; }

die() { echo "$@" >&2; exit 1; }

# curl with the gateway login. The password goes to curl as a config on
# stdin (-K -, printf is a builtin), never on a command line: argv is
# world-readable in ps and /proc. curl's config quoting escapes \, ", and
# the control characters that would end or bend the line. Every curl here asks the
# gateway or its apps on 127.0.0.1 with --noproxy '*', so no HTTP(S) proxy in the
# environment sees a request, least of all this login.
curl_auth() {
  local u="${GW_USER}:${GW_PASS}"
  u="${u//\\/\\\\}"; u="${u//\"/\\\"}"
  u="${u//$'\n'/\\n}"; u="${u//$'\r'/\\r}"; u="${u//$'\t'/\\t}"
  printf 'user = "%s"\n' "$u" | curl --noproxy '*' -K - "$@"
}

# gateway.env's keys as they are, unchecked, which is all off and status read, so a gateway.env that on would refuse
# never keeps Funnel on
read_env() {
  GW_PORT="$(getkey GW_PORT)"; GW_PREFIX="$(getkey GW_PREFIX)"
  GW_USER="$(getkey GW_USER)"; GW_PASS="$(getkey GW_PASS)"
}

parse_env() {
  [[ -f gateway.env ]] || ./setup.sh
  read_env
  [[ "$GW_PORT" =~ ^[0-9]+$ && "$GW_PORT" -gt 1024 ]] || die "bad GW_PORT '$GW_PORT' in gateway.env"
  [[ "$GW_PORT" != 8765 && "$GW_PORT" != 8321 ]]      || die "GW_PORT collides with a backend port (8765/8321)"
  [[ -n "$GW_PREFIX" ]]                               || die "empty GW_PREFIX in gateway.env"
}

validate_fport() {
  case "$FPORT" in
    8443|10000) : ;;
    443) die "refusing port 443, which a node's own 'tailscale serve' mapping often uses. Use 8443 or 10000." ;;
    *)   die "GW_FUNNEL_PORT must be 8443 or 10000 (Tailscale Funnel ports). Got '$FPORT'." ;;
  esac
}

# Start the loopback-only auth gateway in front of the viewer and kernelscope on 127.0.0.1, set by env (no
# gateway.env mutation). It starts only while nothing else listens on GW_PORT, and GW_PID is the process in its own
# tmux pane, which must be the listener, so funnel publishes only the gateway it started, never one left running
# from another checkout.
start_gateway() {
  local apps="viewer:127.0.0.1:8765,lineinfo:127.0.0.1:8321" app
  # a gateway whose apps do not answer would publish only 502s, as for an older setup that started them on the
  # tailnet address alone, so funnel.sh refuses before anything starts or becomes public
  for app in "viewer 8765" "CUDA Explorer 8321"; do
    curl -s -m10 --noproxy '*' -o /dev/null "http://127.0.0.1:${app##* }/" \
      || die "the ${app% *} does not answer on 127.0.0.1:${app##* } — start it there first (loopback is its default; one started on the tailnet address alone cannot be reached by the gateway). Nothing was started or published."
  done
  if gw_running; then return; fi
  ( umask 077; : >> "$LOG/gateway.log" )
  # a subshell, as lib.sh has a getkey too; the gateway's own stderr goes to its log, so warn here
  ( ROOT="$(cd ../.. && pwd)"; source "$PWD/lib.sh"; warn_example_values; build_kg_edge )
  tmux kill-session -t "$TMUX_SESS" 2>/dev/null || true
  # our own session's gateway, just stopped, gets a few seconds to let the port go
  local i
  for i in $(seq 1 6); do gw_port_taken || break; sleep 0.5; done
  ! gw_port_taken || die "something already listens on port $GW_PORT — funnel.sh starts no gateway beside it (stop it, or set another GW_PORT)"
  # exec so the tmux pane process IS the gateway (proxy.py, which execs kg-edge; clean lifecycle); loopback bind.
  tmux new-session -d -s "$TMUX_SESS" \
    "exec env GW_BIND=127.0.0.1 GW_APPS='$apps' python3 '$PWD/proxy.py' >>'$LOG/gateway.log' 2>&1" \
    || die "tmux could not start the session $TMUX_SESS (is another funnel.sh of this checkout running?). Nothing was started or published."
  local pane pid=""
  pane="$(tmux display-message -p -t "$TMUX_SESS" '#{pane_pid}' 2>/dev/null || true)"
  for i in $(seq 1 12); do pid="$(gw_listener_pid)"; [[ -n "$pid" ]] && break; sleep 0.5; done
  [[ -n "$pid" ]] || { tmux kill-session -t "$TMUX_SESS" 2>/dev/null || true
                       die "gateway failed to bind 127.0.0.1:$GW_PORT — see $LOG/gateway.log"; }
  [[ "$pid" == "$pane" ]] || { tmux kill-session -t "$TMUX_SESS" 2>/dev/null || true
    die "the listener on 127.0.0.1:$GW_PORT (pid $pid) is not the gateway funnel.sh started (pid ${pane:-unknown}) — see $LOG/gateway.log"; }
  GW_PID="$pid"
}

# Stop only OUR managed loopback gateway, by exact PID (no blanket fuser kill): this checkout's tmux session, and the
# process listening on the gateway's loopback port only while it is the recorded GW_PID. With no pid recorded, as
# after an `off` that could not confirm Funnel was gone, the listener may be a gateway someone started since, so it is
# left alone; a recorded pid whose gateway already stopped may now be another process's, so it must still be the
# listener.
stop_gateway() {
  tmux kill-session -t "$TMUX_SESS" 2>/dev/null || true
  local pid; pid="$(gw_listener_pid)" || pid=
  [[ -n "${GW_PID:-}" && "$pid" == "$GW_PID" ]] || pid=
  if [[ -n "$pid" ]]; then
    kill "$pid" 2>/dev/null || true; sleep 0.5
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
  fi
}

# ---- commands --------------------------------------------------------------
cmd_on() {
  parse_env; validate_fport
  # 1) Resolve + validate the public hostname BEFORE anything becomes public.
  local host; host="$(magicdns)"
  [[ "$host" == *.ts.net ]] || die "could not resolve this node's *.ts.net name (tailscaled up? MagicDNS/HTTPS enabled?) — not exposing."
  # 2) Bring up the loopback auth gateway.
  start_gateway
  # 3) Safety interlock: never expose unless auth is enforced AND the loopback
  #    listener is OUR managed gateway. Require curl success AND exactly 401.
  local code rc
  code="$(curl -sk -m4 --noproxy '*' -o /dev/null -w '%{http_code}' "https://127.0.0.1:${GW_PORT}/${GW_PREFIX}/")" && rc=0 || rc=$?
  [[ $rc -eq 0 ]]           || { stop_gateway; die "ABORT: auth probe failed (curl rc=$rc) — not exposing."; }
  [[ "$code" == "401" ]]    || { stop_gateway; die "ABORT: gateway did not require auth (got '$code') — not exposing."; }
  [[ "$(gw_listener_pid)" == "$GW_PID" ]] || { stop_gateway; die "ABORT: loopback :$GW_PORT is not our managed gateway — not exposing."; }
  # 4) Open Funnel (timeout-guarded so a coordination-server stall can't wedge us).
  if ! timeout 45 tailscale funnel --bg --https="$FPORT" "https+insecure://127.0.0.1:${GW_PORT}"; then
    timeout 20 tailscale funnel --https="$FPORT" off >/dev/null 2>&1 || true
    stop_gateway
    die "ABORT: 'tailscale funnel' failed or timed out — nothing exposed, gateway stopped."
  fi
  # 5) Verify it actually came up; record the exact port we enabled.
  funnel_on_port "$FPORT" || echo "WARN: funnel enable returned OK but status does not show :$FPORT — check 'tailscale funnel status'." >&2
  save_state
  echo
  echo "  Funnel is ON — reachable from anywhere:"
  echo "    URL:    https://${host}:${FPORT}/${GW_PREFIX}/"
  echo "    login:  ${GW_USER} / (GW_PASS in gateway.env)"
  echo "    off:    ./funnel.sh off"
}

cmd_off() {
  read_env
  load_state 2>/dev/null || true
  local port="${SAVED_FPORT:-$FPORT}" ok=1
  # Surgical: only this port's mapping — never `funnel reset`, so the existing
  # serve config on 443/8494 is untouched.
  timeout 45 tailscale funnel --https="$port" off || ok=0
  # Verify regardless of the CLI's exit code: a background Funnel persists across
  # reboots, so we must PROVE it's gone rather than trust "off". A status that
  # cannot be read proves nothing.
  local seen=0; funnel_on_port "$port" || seen=$?
  [[ $seen -eq 1 ]] || ok=0
  stop_gateway
  if [[ $ok -eq 1 ]]; then
    clear_state
    echo "Funnel OFF (port $port). Gateway stopped. Tailnet access unchanged."
  else
    # only the port stays, so `off` can be run again on the same port, and no stopped gateway's pid is kept
    FPORT="$port"; GW_PID=; save_state
    die "WARNING: could not CONFIRM Funnel on port $port is disabled — run 'tailscale funnel status' and disable it manually, or run './funnel.sh off' again. (Gateway was stopped; port $port stays recorded.)"
  fi
}

cmd_status() {
  read_env
  load_state 2>/dev/null || true
  local port="${SAVED_FPORT:-$FPORT}" seen=0
  funnel_on_port "$port" || seen=$?
  case $seen in
    0) echo "Funnel: ON  (public, port $port)" ;;
    1) echo "Funnel: off (tailnet-only)" ;;
    *) echo "Funnel: unknown ('tailscale funnel status' could not be read)" ;;
  esac
  if gw_running; then echo "Gateway: running (pid ${GW_PID}, loopback :${GW_PORT})"; else echo "Gateway: stopped"; fi
}

cmd_selftest() {
  parse_env
  load_state 2>/dev/null || true
  local was_running=0; gw_running && was_running=1
  start_gateway
  local base="https://127.0.0.1:${GW_PORT}" fail=0
  chk() { # desc want url [auth]
    local desc="$1" want="$2" url="$3" auth="${4:-}" got rc
    if [[ "$auth" == auth ]]; then
      got="$(curl_auth -sk -m6 -o /dev/null -w '%{http_code}' "$url")" && rc=0 || rc=$?
    else
      got="$(curl -sk -m6 --noproxy '*' -o /dev/null -w '%{http_code}' "$url")" && rc=0 || rc=$?
    fi
    if [[ $rc -eq 0 && "$got" == "$want" ]]; then
      printf '  ok    %-22s %s\n' "$desc" "$got"
    else
      printf '  FAIL  %-22s got=%s rc=%s (want %s)\n' "$desc" "${got:-?}" "$rc" "$want"; fail=1
    fi
  }
  echo "Local checks against the loopback gateway (Funnel NOT touched):"
  chk "root, no prefix"     200 "$base/"
  chk "bogus path, no auth" 404 "$base/nope/"
  chk "prefix, no auth"     401 "$base/${GW_PREFIX}/"
  chk "prefix + auth"       200 "$base/${GW_PREFIX}/"          auth
  chk "viewer via gateway"  200 "$base/${GW_PREFIX}/isa/"      auth
  chk "viewer's old path"   308 "$base/${GW_PREFIX}/viewer/"   auth
  chk "CUDA Explorer via gw" 200 "$base/${GW_PREFIX}/lineinfo/" auth
  [[ "$was_running" == 1 ]] || stop_gateway   # restore prior (off-by-default) state
  [[ $fail -eq 0 ]] && echo "selftest PASSED" || die "selftest FAILED"
}

case "${1:-}" in
  on)       cmd_on ;;
  off)      cmd_off ;;
  status)   cmd_status ;;
  selftest) cmd_selftest ;;
  *) sed -n '2,24p' "$0" | sed 's/^# \?//'; exit 2 ;;
esac
