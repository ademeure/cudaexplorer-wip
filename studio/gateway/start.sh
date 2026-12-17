#!/usr/bin/env bash
# Bring up the loopback backends + the public TLS gateway.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
[[ -f gateway.env ]] || { echo "run ./setup.sh first"; exit 1; }
source "$PWD/lib.sh"
build_kg_edge
# stderr stays on the terminal, so the check's warnings (such as an old example value) are seen
python3 "$PWD/proxy.py" --check >/dev/null
GW_PORT="$(getkey GW_PORT)"
GW_PREFIX="$(getkey GW_PREFIX)"
GW_USER="$(getkey GW_USER)"
GW_PASS="$(getkey GW_PASS)"
GW_PUBLIC_IP="$(getkey GW_PUBLIC_IP)"
GW_APPS="$(getkey GW_APPS)"
# The key the gateway signs X-KScope-Actor with (proxy.py falls back to
# GW_PASS when unset) — the lineinfo backend needs the SAME value as
# KSCOPE_ACTOR_KEY or every gateway-signed actor resolves to "unknown".
GW_ACTOR_KEY="$(getkey GW_ACTOR_KEY || true)"
# the serve's KernelBox bundle path secret, the same file the gateway reads (README)
GW_KBOX_BUNDLE_TOKEN_FILE="$(getkey GW_KBOX_BUNDLE_TOKEN_FILE || true)"
# the serve starts in studio/kernelscope, so a relative name is made whole from this directory
[[ -z "$GW_KBOX_BUNDLE_TOKEN_FILE" || "$GW_KBOX_BUNDLE_TOKEN_FILE" == /* ]] \
  || GW_KBOX_BUNDLE_TOKEN_FILE="$PWD/$GW_KBOX_BUNDLE_TOKEN_FILE"
GW_NVCC_FLAGS_POLICY="$(getkey GW_NVCC_FLAGS_POLICY || true)"
GW_NVCC_FLAGS_POLICY="${GW_NVCC_FLAGS_POLICY:-safe}"
case "$GW_NVCC_FLAGS_POLICY" in
  safe|arbitrary) ;;
  *) echo "GW_NVCC_FLAGS_POLICY must be safe or arbitrary" >&2; exit 2 ;;
esac
# proxy.py --check above already refused any value but 0 or 1 for these two.
# GW_LINEINFO_DOOR=1: the lineinfo app is a self-host install's door, proxied as
# is. GW_LINEINFO_PUBLIC=1: the lineinfo serve started here runs public.
GW_LINEINFO_DOOR="$(getkey GW_LINEINFO_DOOR || true)"
GW_LINEINFO_PUBLIC="$(getkey GW_LINEINFO_PUBLIC || true)"
LOG="$PWD/logs"; ( umask 077; mkdir -p "$LOG" )
PIDFILE="$LOG/gateway.pid"

is_up() { curl -s -m2 -o /dev/null "http://$1:$2/" 2>/dev/null; }
# listener_pid / listener_owned live in lib.sh — stop.sh must decide "is this
# mine?" with the SAME predicate that decides reuse here.
gateway_responding() {
  curl -sk -m2 -o /dev/null "https://127.0.0.1:$GW_PORT/" 2>/dev/null
}

# The serve start_app launches takes no unsigned request (KSCOPE_REQUIRE_PRINCIPAL), so this read is signed as the
# gateway signs what it relays, as its login. The login and key go to the signer on its stdin, from printf, a shell
# builtin, and the signed headers go to curl on its stdin, so neither is ever on a command line, which every
# account on the box can read (ps). The login is printable ASCII, since proxy.py --check above refuses any other, so
# its bytes are the same in every encoding the gateways and the serve use.
lineinfo_policy() {
  printf '%s\n%s\n' "$GW_USER" "${GW_ACTOR_KEY:-$GW_PASS}" | python3 -c '
import hashlib, hmac, sys, time
user, key = sys.stdin.buffer.read().decode().split("\n")[:2]
ts = str(int(time.time()))
sig = hmac.new(key.encode(), f"{ts}\n{user}".encode(), hashlib.sha256).hexdigest()
sys.stdout.buffer.write(f"X-KScope-Actor: {user}\nX-KScope-Actor-Ts: {ts}\nX-KScope-Actor-Sig: {sig}\n".encode("ascii"))
' 2>/dev/null | curl -fsS -m2 -H @- "http://$1:$2/api/status" 2>/dev/null | python3 -c '
import json, sys
try:
    print(json.load(sys.stdin)["execution"]["nvcc_flags"]["policy"])
except Exception:
    raise SystemExit(1)
' 2>/dev/null
}

require_lineinfo_policy() {
  local actual
  actual=$(lineinfo_policy "$1" "$2") || {
    echo "refusing lineinfo: cannot confirm its nvcc flags policy (its /api/status did not answer a read signed" \
         "with this gateway's key; a serve started with another key, such as before GW_PASS changed, answers" \
         "401: ./stop.sh --all && ./start.sh)" >&2
    return 1
  }
  [[ "$actual" == "$GW_NVCC_FLAGS_POLICY" ]] || {
    echo "refusing lineinfo: gateway requests nvcc policy " \
         "$GW_NVCC_FLAGS_POLICY but backend reports $actual" >&2
    return 1
  }
}

# Backend launchers, keyed by the app name used in GW_APPS.
start_app() {
  local name=$1 host=$2 port=$3
  if [[ "$name" == lineinfo && "$GW_LINEINFO_DOOR" == 1 ]]; then
    # The door supervises its own serve, so start.sh never starts, checks
    # or refuses it, local or remote.
    lineinfo_door_note "$host" "$port"
    return
  fi
  if [[ "$host" != "127.0.0.1" && "$host" != "localhost" ]]; then
    echo "note: $name backend is remote ($host:$port) — not auto-starting it"
    return
  fi
  case "$name" in
    viewer)
      if is_up "$host" "$port"; then
        listener_owned "$name" "$port" \
          && { echo "viewer already up at $host:$port"; return; }
        # The viewer is often its own systemd release: a healthy one is an
        # externally managed backend, so proxy to it untouched.
        echo "viewer already up at $host:$port (externally managed)"
        return
      fi
      ( cd "$ROOT/sass-isa/viewer" && setsid nohup env \
          VIEWER_HOST="$host" VIEWER_PORT="$port" ./run.sh \
          >"$LOG/viewer.log" 2>&1 </dev/null & )
      echo "started viewer -> $host:$port" ;;
    lineinfo)
      if is_up "$host" "$port"; then
        listener_owned "$name" "$port" \
          && { require_lineinfo_policy "$host" "$port";
               echo "lineinfo already up at $host:$port " \
                    "(nvcc policy $GW_NVCC_FLAGS_POLICY)";
               echo "note: it keeps the settings it started with (KSCOPE_LOCAL_ACTOR, KSCOPE_ADMINS," \
                    "KSCOPE_REQUIRE_PRINCIPAL, KSCOPE_TOOL_SANDBOX, the actor key);" \
                    "./stop.sh --all && ./start.sh starts it again with this script's"; return; }
        echo "refusing lineinfo: $host:$port is served by another checkout/process" >&2
        return 1
      fi
      # kernelbox on PYTHONPATH makes /api/sassrun and /api/trace run through
      # its GPU worker (/api/status trace_runner says which loaded). The actor
      # key is exported, not passed in argv (world-readable in ps).
      # A request the gateway did not sign and no listed agent token names gets
      # a 401 (KSCOPE_REQUIRE_PRINCIPAL), because every account and process on
      # the box, and any page a browser there opens, can reach loopback; the
      # gateway's KernelBox bundle GET still passes. Its tools run sandboxed
      # (KSCOPE_TOOL_SANDBOX=1; a caller on a kernel without Landlock exports
      # KSCOPE_TOOL_SANDBOX=0, or the serve refuses to start). An operator
      # who wants one named local owner exports KSCOPE_LOCAL_ACTOR (and lists it
      # in KSCOPE_ADMINS) before running this script; the serve inherits both,
      # takes such a request for that owner instead of refusing it, and checks
      # the name it was made for. The one gateway login is this box's admin, so
      # it may stop any work on it (a serve with a gateway key is shared).
      # A public serve (GW_LINEINFO_PUBLIC=1) gets KSCOPE_PUBLIC=1 instead, and
      # no KSCOPE_LOCAL_ACTOR, so no loopback request is anyone's in particular.
      # KSCOPE_ADMINS is split at commas, so a login holding one cannot be listed, and
      # the serve then has no admin unless the caller exports KSCOPE_ADMINS
      local admins=""
      if [[ "$GW_USER" != *,* ]]; then
        admins="$GW_USER"
      elif [[ "$GW_LINEINFO_PUBLIC" != 1 && -z "${KSCOPE_ADMINS:-}" ]]; then
        echo "start.sh: the gateway login holds a comma, so KSCOPE_ADMINS cannot name it and the lineinfo serve" \
             "has no admin (nobody can stop others' builds or the warm GPU pool); pick a login without one" >&2
      fi
      ( cd "$ROOT/studio/kernelscope" \
          && export KSCOPE_ACTOR_KEY="${GW_ACTOR_KEY:-$GW_PASS}" \
          && if [[ "$GW_LINEINFO_PUBLIC" == 1 ]]; then export KSCOPE_PUBLIC=1; unset KSCOPE_LOCAL_ACTOR;
             else export KSCOPE_ADMINS="${KSCOPE_ADMINS:-$admins}" KSCOPE_TOOL_SANDBOX="${KSCOPE_TOOL_SANDBOX:-1}";
                  [[ -n "${KSCOPE_LOCAL_ACTOR:-}" ]] || export KSCOPE_REQUIRE_PRINCIPAL=1; fi \
          && setsid nohup env \
          PYTHONPATH="src:$ROOT/studio/kernelbox/python:$ROOT/studio/kerneltools/python" \
          CUDA_EDIT="$ROOT/cudaparsers/target/release/cuda-edit" \
          KSCOPE_NVCC_FLAGS_POLICY="$GW_NVCC_FLAGS_POLICY" \
          KSCOPE_KBOX_BUNDLE_TOKEN_FILE="$GW_KBOX_BUNDLE_TOKEN_FILE" \
          "$ROOT/studio/.venv/bin/python" \
          -m lineinfo_split.cli serve --host "$host" --port "$port" --arch sm_120a \
          --nvcc-flags-policy "$GW_NVCC_FLAGS_POLICY" \
          >"$LOG/lineinfo.log" 2>&1 </dev/null & )
      # 15 s: the serve builds and proves its tool sandbox's launcher before it binds its port
      for _ in $(seq 1 60); do
        is_up "$host" "$port" && break
        sleep 0.25
      done
      is_up "$host" "$port" || {
        echo "lineinfo failed to start; see $LOG/lineinfo.log" >&2
        return 1
      }
      require_lineinfo_policy "$host" "$port"
      echo "started lineinfo -> $host:$port " \
           "(nvcc policy $GW_NVCC_FLAGS_POLICY${GW_LINEINFO_PUBLIC:+, public=$GW_LINEINFO_PUBLIC})" ;;
    *) echo "note: no launcher for app '$name' — start its $host:$port backend yourself" ;;
  esac
}

# Start only the apps listed in GW_APPS (name[:host]:port).
for_each_app start_app

if pid="$(gateway_pid)"; [[ -n "$pid" ]]; then
  echo "gateway already running (pid $pid; ./stop.sh to restart)"
else
  setsid nohup python3 "$PWD/proxy.py" >"$LOG/gateway.log" 2>&1 </dev/null &
  launched=$!
  pid=""
  for _ in $(seq 1 20); do
    pid="$(gateway_pid)"
    [[ -n "$pid" ]] && gateway_responding && break
    pid=""
    kill -0 "$launched" 2>/dev/null || break
    sleep 0.25
  done
  [[ -n "$pid" ]] || {
    echo "gateway failed to start; see $LOG/gateway.log" >&2
    exit 1
  }
  ( umask 077; printf '%s\n' "$pid" > "$PIDFILE" )
  echo "started gateway (pid $pid)"
fi
echo
echo "  public URL:  https://$GW_PUBLIC_IP:$GW_PORT/$GW_PREFIX/"
echo "  login:       $GW_USER / (GW_PASS in gateway.env)"
