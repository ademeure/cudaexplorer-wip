#!/usr/bin/env bash
# demo_common.sh: the shared half of examples/*/demo.sh. One command brings a demo
# up (resolve tools from this checkout, start the serve if the port is free, install projects,
# copy captured tensors, print the URL); rerunning updates, never duplicates. Resolution failures
# name the path and its env var; there is no fallback to another checkout. Sourced, never run:
# the caller sets DEMO_NAME and calls demo_resolve / demo_serve / demo_copy_h5.

set -euo pipefail

die() { echo "demo.sh: $*" >&2; exit 1; }
say() { echo "  $*"; }

# ---------------------------------------------------------------- resolving

# pick <label> <env var name> <path in this checkout>...
# The env var wins, else the first executable of this checkout's paths, else refuse naming them all.
pick() {
  local label="$1" var="$2" fromenv="${!2:-}" here
  shift 2
  if [[ -n "$fromenv" ]]; then
    [[ -x "$fromenv" ]] || die "\$$var points at $fromenv, which is not executable"
    printf '%s' "$fromenv"
    return
  fi
  for here in "$@"; do
    if [[ -x "$here" ]]; then printf '%s' "$here"; return; fi
  done
  die "cannot find $label.
  looked for: $*
  build it in this checkout, or set \$$var to the one you want.
  (there is NO fallback to another checkout — a demo that runs another
   tree's binaries is not a demo of this one)"
  printf '%s' "$here"
}

# demo_resolve <examples/xxx dir> <demo name>
# Sets: ROOT KSCOPE PY SASS_BIN CEDIT DATA WORK RUN LOG BASE
# Each demo gets its own data dir and workdir (a shared data dir shares journal, projects, lock). The serve's log
# and pid file go in RUN beside the workdir, because a serve refuses to lay out a workdir that already holds a
# file ("carry the existing workspace offline").
demo_resolve() {
  local here="$1" name="$2"
  KSCOPE="$(cd "$here/../.." && pwd)"          # studio/kernelscope
  ROOT="$(cd "$KSCOPE/../.." && pwd)"          # the repository checkout
  # The tools `uv run local.py --cpu` builds, else the Cargo builds of `make check-tools`.
  local bins="$ROOT/studio/kernelbox/build/modal-bins"
  PY="$(pick        "the python venv" KSCOPE_PYTHON  "$ROOT/.venv/bin/python")"
  SASS_BIN="$(pick  "the sass engine" SASS_SERVE_BIN "$bins/sass" "$ROOT/sass-isa/regen-rs/target/fast/sass" \
                                                     "$ROOT/sass-isa/regen-rs/target/release/sass")"
  CEDIT="$(pick     "cuda-edit"       CUDA_EDIT      "$bins/cuda-edit" "$ROOT/cudaparsers/target/release/cuda-edit")"
  DATA="$KSCOPE/webui/data-$name"
  WORK="$KSCOPE/work/serve-$name"
  RUN="$KSCOPE/work/serve-$name.run"
  LOG="$RUN/serve-$PORT.log"
  BASE="http://127.0.0.1:$PORT"
  mkdir -p "$DATA" "$WORK" "$RUN"
  # An earlier launcher wrote these two into a workdir no serve had laid out yet, so its serve never started:
  # they move to RUN, and nothing else in an unlaid workdir is touched.
  if [[ ! -e "$WORK/format.json" ]]; then
    local f
    for f in "$WORK"/serve-*.log "$WORK"/serve-*.pid; do
      if [[ -f "$f" && ! -L "$f" ]]; then mv -f "$f" "$RUN/"; fi
    done
  fi
  say "checkout   $ROOT"
  say "python     $PY"
  say "sass       $SASS_BIN"
  say "cuda-edit  $CEDIT"
}

# ------------------------------------------------------------------- serving

# Who answers on this port? One line on stdout:
#   NONE                 - nothing listens; the port is ours
#   STRANGER             - something answers that is not a KernelScope serve
#   FOREIGN <data dir>   - a KernelScope serve on another data dir (would take our projects)
#   OK                   - our serve on our data dir: reuse it
#   SLOW                 - accepts but no answer within $KSCOPE_DEMO_PROBE_TIMEOUT s (default 20):
#                          a busy serve, which a second serve could only fail to bind beside
# Identity is the schema string plus the data dir: the schema alone would adopt another demo's
# serve and report success while showing nothing.
demo_serve_who() {
  "$PY" - "$BASE" "$DATA" <<'PYEOF' 2>/dev/null || echo STRANGER
import json, os, socket, sys, urllib.error, urllib.request
url, want = sys.argv[1], os.path.realpath(sys.argv[2])
wait = float(os.environ.get("KSCOPE_DEMO_PROBE_TIMEOUT") or 20)
try:
    with urllib.request.urlopen(url + "/api/status", timeout=wait) as r:
        d = json.load(r)
except urllib.error.HTTPError:
    print("STRANGER")              # listening, but not answering our API
    raise SystemExit(0)
except Exception as e:
    why = getattr(e, "reason", e)
    if isinstance(why, (ConnectionRefusedError, socket.gaierror)):
        print("NONE")              # nothing listens there
    else:
        print("SLOW")              # a listener that did not answer in time
    raise SystemExit(0)
if not isinstance(d, dict) or d.get("schema") != "lineinfo-split/serve-status@1":
    print("STRANGER")
elif os.path.realpath(str(d.get("data_dir") or "")) != want:
    print("FOREIGN " + str(d.get("data_dir") or "?"))
else:
    print("OK")
PYEOF
}

# Start the serve unless one already answers (a rerun reuses it and refreshes content).
demo_serve() {
  local who
  who="$(demo_serve_who)"
  case "$who" in
    OK)
      say "serve already up on $BASE — reusing it (nothing to restart)"
      return ;;
    FOREIGN*)
      die "a KernelScope serve answers on port $PORT, but it serves
  ${who#FOREIGN } — not this demo's $DATA.
  reusing it would post the projects there and copy the captures here.
  stop it, or pick another port: $0 <PORT>" ;;
    STRANGER)
      die "something that is NOT a KernelScope serve answers on port $PORT.
  pick another port: $0 <PORT>" ;;
    SLOW)
      die "something listens on port $PORT but gave no /api/status answer
  within ${KSCOPE_DEMO_PROBE_TIMEOUT:-20}s: a busy serve, or not a serve at all.
  a second serve there could only fail to bind.
  run again when it is idle (or raise KSCOPE_DEMO_PROBE_TIMEOUT),
  or pick another port: $0 <PORT>" ;;
  esac
  # Boundary, arch and GPU type are the caller's (inherited KBOX_MCP_* env, the registry's pick);
  # KSCOPE_DEMO_ARCH / KSCOPE_DEMO_GPU pass through when set.
  local extra=()
  [[ -n "${KSCOPE_DEMO_ARCH:-}" ]] && extra+=(--arch "$KSCOPE_DEMO_ARCH")
  [[ -n "${KSCOPE_DEMO_GPU:-}" ]] && extra+=(--gpu-type "$KSCOPE_DEMO_GPU")
  # The demos ship python plans: this loopback-only serve raises trust.local_python for them
  # (export KSCOPE_TRUST_LOCAL_PYTHON=never|ask to keep it down).
  local trust="${KSCOPE_TRUST_LOCAL_PYTHON:-always}"
  say "boundary   ${KBOX_MCP_BOUNDARY:-${KBOX_MCP_URL:-the default of the serve registry}}"
  say "python plans: trust.local_python=$trust (KSCOPE_TRUST_LOCAL_PYTHON)"
  say "starting the serve on $BASE (log: $LOG)"
  # `exec`, so $! is the serve itself, not a shell that exits at once (a stale pid file once
  # left the serve running after `kill $(cat pid)`).
  ( cd "$KSCOPE" && exec nohup env \
      PYTHONPATH="$ROOT/core:$KSCOPE/src:$KSCOPE/capture:$ROOT/studio/kernelbox/python:$ROOT/studio/kerneltools/python:$ROOT/studio:$ROOT/torchgraph" \
      SASS_SERVE_BIN="$SASS_BIN" \
      SASS_SCHED_DATA="${SASS_SCHED_DATA:-$ROOT/scheduler}" \
      CUDA_EDIT="$CEDIT" \
      KBOX_MCP_AGENT="${KBOX_MCP_AGENT:-kscope-admin}" \
      KSCOPE_TRUST_LOCAL_PYTHON="$trust" \
      "$PY" -m lineinfo_split.cli serve --host 127.0.0.1 --port "$PORT" \
        ${extra[@]+"${extra[@]}"} \
        ${KSCOPE_DEMO_OP_TIMEOUT:+--op-timeout "$KSCOPE_DEMO_OP_TIMEOUT"} \
        --webui "$KSCOPE/webui" --data "$DATA" --workdir "$WORK" \
      >"$LOG" 2>&1 ) &
  local pid=$!
  echo "$pid" >"$RUN/serve-$PORT.pid"
  local i
  for i in $(seq 1 60); do
    sleep 1
    if [[ "$(demo_serve_who)" == "OK" ]]; then
      say "serve up after ${i}s (pid $pid, log $LOG)"
      return
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "--- last 40 log lines ---" >&2
      tail -40 "$LOG" >&2 || true
      die "the serve exited before it answered /api/status (log: $LOG)"
    fi
  done
  echo "--- last 40 log lines ---" >&2
  tail -40 "$LOG" >&2 || true
  die "the serve did not answer /api/status within 60s (log: $LOG)"
}

# demo_copy_h5 <source dir> <subdir under the data dir>
demo_copy_h5() {
  local src="$1" sub="$2"
  [[ -d "$src" ]] || die "no captures at $src"
  mkdir -p "$DATA/$sub"
  cp -f "$src"/*.h5 "$DATA/$sub/"
  say "captures  -> $DATA/$sub/ ($(ls -1 "$DATA/$sub"/*.h5 | wc -l) files)"
}
