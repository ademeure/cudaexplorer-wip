#!/usr/bin/env bash
# GPU-free KernelScope serves of the tutorial bakes, for a manual walk in a browser
# (docs/TUTORIAL_BUNDLES.md, "Checking the tours").
#
#   tutorial_tour_serves.sh start [--dir DIR] [--reuse] [--unrecorded] [--updated PORT|--no-updated] [ARCH:PORT ...]
#   tutorial_tour_serves.sh stop  [--dir DIR]
#
# start   bakes this checkout's tutorials per ARCH into DIR/ARCH (compile only) and starts one
#         serve per arch on 127.0.0.1:PORT with KBOX_MCP_OFFLINE=1 (every GPU action refuses).
#         --updated PORT also serves a pre-tutorial install state and posts `tutorial_offer`
#         {"arch": "sm_90a"} to it (blocking). --reuse skips finished bakes; --unrecorded also
#         builds tutorials with no recording. Default: sm_90a:8421 sm_100a:8422 sm_103a:8423
#         sm_120a:8424 sm_89:8425, updated 8426.
# stop    kills exactly the serves this script started (DIR/serves.pids: "PID PORT ARCH
#         STARTTIME PIDNS"; a PID whose start time changed is not signalled) and their descendants,
#         by PID and start time, never by name, through signal_proc's safe_target floor. A line
#         another pid namespace wrote is neither signalled nor dropped: stop it from there.
#
# DIR: --dir, else TOUR_SERVES_DIR; with neither it refuses (no machine path in the repo).
# Everything runs at nice 15; TMPDIR defaults to DIR/tmp.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
KS=$(dirname "$HERE")                      # studio/kernelscope
PY=${TOUR_PYTHON:-$KS/../.venv/bin/python}
NICE=${TOUR_NICE:-15}
# GPU-free throughout: the bakes, the pipeline and the serves never reach a boundary
export KBOX_MCP_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset KBOX_MCP_URL KBOX_MCP_TOKEN KBOX_MCP_BOUNDARY
usage() { sed -n '5,6p' "$0" >&2; exit 2; }

MODE=${1:-}; [ -n "$MODE" ] || usage; shift
DIR=${TOUR_SERVES_DIR:-}
REUSE=0 UPDATED=8426 SPECS=() UNREC=()
while [ $# -gt 0 ]; do
  case $1 in
    --dir) DIR=${2:?}; shift 2 ;;
    --reuse) REUSE=1; shift ;;
    --unrecorded) UNREC=(--unrecorded); shift ;;
    --updated) UPDATED=${2:?}; shift 2 ;;
    --no-updated) UPDATED=""; shift ;;
    -h|--help) usage ;;
    sm_*:*) SPECS+=("$1"); shift ;;
    *) echo "tutorial_tour_serves: unknown argument $1" >&2; usage ;;
  esac
done
[ ${#SPECS[@]} -gt 0 ] || SPECS=(sm_90a:8421 sm_100a:8422 sm_103a:8423 sm_120a:8424 sm_89:8425)
# every ARCH label names a directory under DIR: check them all before any path is used
for s in "${SPECS[@]}"; do
  a=${s%:*} p=${s##*:}
  if ! [[ $a =~ ^[A-Za-z0-9_.-]+$ ]] || [[ $a == *..* ]] || ! [[ $p =~ ^[0-9]+$ ]]; then
    echo "tutorial_tour_serves: bad ARCH:PORT label '$s' (ARCH: letters, digits, _ . -, no '..'; PORT: digits)" >&2; exit 2
  fi
done
if [ -n "$UPDATED" ] && ! [[ $UPDATED =~ ^[0-9]+$ ]]; then echo "tutorial_tour_serves: bad --updated port label '$UPDATED'" >&2; exit 2; fi
[ -n "$DIR" ] || { echo "tutorial_tour_serves: no serve dir: pass --dir DIR or set TOUR_SERVES_DIR" >&2; exit 2; }
case $DIR in /*) ;; *) DIR=$PWD/$DIR ;; esac
export TMPDIR=${TMPDIR:-$DIR/tmp}
PIDS=$DIR/serves.pids
# A PID means something only in the pid namespace that wrote it, so each line carries that namespace
# and a line from another one is never judged. A line with none is from before the mark.
PIDNS=$(readlink /proc/self/ns/pid 2>/dev/null || echo unknown)
elsewhere() { [ -n "${1:-}" ] && [ "$1" != "$PIDNS" ]; }

# PID is still the serve this script started: the start time recorded at start
# (/proc/PID/stat field 22) matches, and it runs lineinfo_split.cli serve on PORT.
# A line with no start time is never ours: a reused PID refuses.
is_ours() {
  local pid=$1 port=$2 st=${3:-}; st=${st#-}
  [ -n "$st" ] && [ -r "/proc/$pid/cmdline" ] || return 1
  [ "$(starttime "$pid")" = "$st" ] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q -- "lineinfo_split.cli serve --host 127.0.0.1 --port $port "
}

port_free() { ! ss -tln 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"; }

# /proc/PID/stat fields after the ")" of the command name: state is $1, pgrp $3, starttime $20
stat_field() {
  local st n=$2; st=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  local -a f; read -r -a f <<< "${st##*) }"; echo "${f[$((n - 1))]}"
}
starttime() { stat_field "$1" 20; }
# every descendant of PID, depth first, as "PID STARTTIME" lines
descendants() {
  local c
  for c in $(cat /proc/"$1"/task/*/children 2>/dev/null); do
    echo "$c $(starttime "$c")"
    descendants "$c"
  done
}
# PID still names the process recorded with STARTTIME (not a reused PID) and has not exited
same_proc() { [ "$(starttime "$1")" = "$2" ] && [ "$(stat_field "$1" 1)" != Z ]; }
# PID may be signalled, alone or as a process group: decimal digits with no
# leading zero, 2..pid_max (a longer number would wrap to pid_t: 4294967297 is
# 1, and `kill -- -1` is every process of this user), not this shell, and
# neither PID nor PID's group is this shell's group. Anything else refuses, on
# stderr. Callers prove ownership first (is_ours / same_proc); this is the floor.
safe_target() {
  local pid=${1-} max own st tg
  max=$(cat /proc/sys/kernel/pid_max 2>/dev/null) || max=4194304
  [[ $max =~ ^[0-9]+$ ]] || max=4194304
  st=$(cat "/proc/$$/stat" 2>/dev/null) || st=""
  own=${st##*) }; own=$(echo "$own" | awk '{print $3}')       # field 5: this shell's pgrp
  if ! [[ $pid =~ ^[1-9][0-9]{0,9}$ ]] || (( pid <= 1 || pid > max )) || [ "$pid" = "$$" ] \
     || ! [[ $own =~ ^[1-9][0-9]*$ ]] || [ "$pid" = "$own" ]; then
    echo "tutorial_tour_serves: refusing to signal '$pid' (not a PID in 2..$max, this script $$, or its group ${own:-unknown})" >&2
    return 1
  fi
  st=$(cat "/proc/$pid/stat" 2>/dev/null) || return 1           # gone: nothing to signal
  tg=${st##*) }; tg=$(echo "$tg" | awk '{print $3}')
  if [ "$tg" = "$own" ]; then
    echo "tutorial_tour_serves: refusing to signal '$pid' (it is in this script's process group $own)" >&2
    return 1
  fi
}
# SIG to PID's process group when PID leads one (a lane worker calls setsid(): its
# nvcc/nvdisasm children are in its group), else to PID alone. Keep this the only
# place this script runs kill, so every signal passes safe_target.
signal_proc() {
  local sig=$1 pid=$2 st
  safe_target "$pid" || return 0
  st=$(cat "/proc/$pid/stat" 2>/dev/null) || return 0
  st=${st##*) }
  if [ "$(echo "$st" | awk '{print $3}')" = "$pid" ]; then
    kill "-$sig" -- "-$pid" 2>/dev/null || true
  else
    kill "-$sig" "$pid" 2>/dev/null || true
  fi
}

stop_all() {
  [ -f "$PIDS" ] || { echo "tutorial_tour_serves: no $PIDS, nothing to stop"; return 0; }
  # lane workers setsid() themselves (serve/op_worker.py), so list every descendant
  # by PID and start time before the serve dies
  local kids keep; kids=$(mktemp "$DIR/.tour-stop.XXXXXX"); keep=$(mktemp "$DIR/.tour-keep.XXXXXX")
  while read -r pid port arch st ns; do
    [ -n "$pid" ] || continue
    if elsewhere "$ns"; then
      echo "$pid $port $arch $st $ns" >> "$keep"
      echo "kept    $arch :$port pid $pid (recorded in pid namespace $ns: stop it from there)"
    elif is_ours "$pid" "$port" "$st"; then
      local n0; n0=$(wc -l < "$kids")
      descendants "$pid" >> "$kids"
      signal_proc TERM "$pid"
      echo "stopped $arch :$port pid $pid (+$(( $(wc -l < "$kids") - n0 )) descendant(s))"
    else
      echo "gone    $arch :$port pid $pid (not running, or not our serve)"
    fi
  done < "$PIDS"
  while read -r cpid cst; do same_proc "$cpid" "$cst" && signal_proc TERM "$cpid"; done < "$kids"
  # whatever ignores TERM for 10 s gets KILL, again by recorded PID only
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    alive=0
    # a serve whose process is gone can hold its socket a moment longer
    while read -r pid port arch st ns; do elsewhere "$ns" && continue; { is_ours "$pid" "$port" "$st" || { [ -n "${st#-}" ] && ! port_free "$port"; }; } && alive=1; done < "$PIDS"
    while read -r cpid cst; do same_proc "$cpid" "$cst" && alive=1; done < "$kids"
    [ $alive -eq 0 ] && break
    sleep 1
  done
  while read -r pid port arch st ns; do
    elsewhere "$ns" && continue
    is_ours "$pid" "$port" "$st" && { signal_proc KILL "$pid"; echo "killed  $arch :$port pid $pid"; }
  done < "$PIDS"
  while read -r cpid cst; do
    same_proc "$cpid" "$cst" && { signal_proc KILL "$cpid"; echo "killed  descendant pid $cpid"; }
  done < "$kids"
  if [ -s "$keep" ]; then mv -f -- "$keep" "$PIDS"; else rm -f -- "$PIDS" "$keep"; fi
  rm -f -- "$kids"
}

wait_up() {   # PORT PID: up to 120 s for /api/status
  local i
  for i in $(seq 1 120); do
    curl -fsS -m 2 "http://127.0.0.1:$1/api/status" > /dev/null 2>&1 && return 0
    [ -d "/proc/$2" ] || return 1
    sleep 1
  done
  return 1
}

serve() {   # ARCH PORT DATA WORK LOG [NAME]
  local arch=$1 port=$2 data=$3 work=$4 log=$5 name=${6:-$1}
  # GPU-free: no boundary at all, so every GPU action must refuse
  ( cd "$KS"
    export KSCOPE_MAX_WORKERS=${KSCOPE_MAX_WORKERS:-2} KSCOPE_WORKER_MEM_BUDGET_GB=${KSCOPE_WORKER_MEM_BUDGET_GB:-4}
    exec setsid nohup nice -n "$NICE" "$PY" -m lineinfo_split.cli serve --host 127.0.0.1 --port "$port" \
      --arch "$arch" --data "$data" --workdir "$work" > "$log" 2>&1 < /dev/null ) &
  local pid=$! st=""
  for _ in 1 2 3 4 5 6 7 8 9 10; do st=$(starttime "$pid") && [ -n "$st" ] && break; sleep 0.1; done
  echo "$pid $port $name ${st:--} $PIDNS" >> "$PIDS"     # "-": no start time read, so never ours
  if wait_up "$port" "$pid"; then
    echo "serve   $name ($arch) http://127.0.0.1:$port pid $pid (log $log)"
  else
    echo "tutorial_tour_serves: the $name serve on :$port did not come up; tail of $log:" >&2
    tail -20 "$log" >&2 || true
    return 1
  fi
}

case $MODE in
  stop) stop_all; exit 0 ;;
  start) ;;
  *) usage ;;
esac

mkdir -p "$DIR" "$TMPDIR"
if [ -f "$PIDS" ]; then
  while read -r pid port arch st ns; do
    if elsewhere "$ns"; then
      echo "tutorial_tour_serves: $arch :$port (pid $pid) was started in pid namespace $ns, where this one cannot tell whether it runs; stop it from there first" >&2; exit 1
    fi
    is_ours "$pid" "$port" "$st" && { echo "tutorial_tour_serves: $arch :$port (pid $pid) still runs from $PIDS; stop first" >&2; exit 1; }
  done < "$PIDS"
  rm -f -- "$PIDS"
fi
ALL_PORTS=(); for s in "${SPECS[@]}"; do ALL_PORTS+=("${s#*:}"); done
[ -n "$UPDATED" ] && ALL_PORTS+=("$UPDATED")
for p in "${ALL_PORTS[@]}"; do port_free "$p" || { echo "tutorial_tour_serves: port $p is taken (ss -tlnp)" >&2; exit 1; }; done

export PYTHONPATH=$KS/src:$KS/../kernelbox/python:$KS/../kerneltools/python:$KS/../../core${PYTHONPATH:+:$PYTHONPATH}
cd "$KS"
echo "checkout $(git -C "$KS" rev-parse --short HEAD) ($KS)"
for s in "${SPECS[@]}"; do
  arch=${s%%:*} port=${s#*:} out=$DIR/$arch
  if [ $REUSE -eq 1 ] && [ -f "$out/tutorial_bake.json" ]; then
    echo "bake    $arch reused ($out)"
  else
    rm -rf -- "$out"; mkdir -p "$out"
    t0=$(date +%s)
    # run from the bake's own dir: a relative default ("work") lands there, never in the checkout
    if ! ( cd "$out" && nice -n "$NICE" "$PY" -m lineinfo_split.tutorial bake --out "$out" --arch "$arch" ${UNREC[@]+"${UNREC[@]}"} ) \
         > "$DIR/$arch.bake.json" 2> "$DIR/$arch.bake.err"; then
      echo "tutorial_tour_serves: the $arch bake failed; tail of $DIR/$arch.bake.err:" >&2
      tail -20 "$DIR/$arch.bake.err" >&2; exit 1
    fi
    echo "bake    $arch done in $(( $(date +%s) - t0 )) s ($out)"
  fi
  serve "$arch" "$port" "$out/data" "$out/work" "$DIR/$arch.serve.log"
done

if [ -n "$UPDATED" ]; then
  S=$DIR/updated
  if [ $REUSE -eq 1 ] && [ -f "$S/data/tutorials_offered.json" ]; then
    echo "updated state reused ($S)"; offer=0
  else
    rm -rf -- "$S"; mkdir -p "$S/data" "$S/work"
    # an install from before the tutorials: the image's example kernels only. The
    # pipeline builds in ./work (run_pipeline's default, no CLI flag): run it from
    # the state's own dir so that is $S/work, never the checkout's work/
    ( cd "$S" && nice -n "$NICE" "$PY" -m lineinfo_split.cli pipeline "$KS/tests/kernels/complex_math.cu" \
      "$KS/tests/kernels/gemm.cu" "$KS/tests/kernels/loopy.cu" --arch sm_90a --out "$S/data" ) > "$DIR/updated.pipeline.log" 2>&1 \
      || { echo "tutorial_tour_serves: the example-kernel pipeline failed: $DIR/updated.pipeline.log" >&2; exit 1; }
    offer=1
  fi
  # the PID file names it "updated" (its arch is sm_90a)
  serve sm_90a "$UPDATED" "$S/data" "$S/work" "$DIR/updated.serve.log" updated
  if [ $offer -eq 1 ]; then
    t0=$(date +%s)
    curl -sS -m 1900 -X POST -H 'Content-Type: application/json' -d '{"arch": "sm_90a"}' \
      "http://127.0.0.1:$UPDATED/api/tutorial_offer" > "$DIR/updated.offer.json" || true
    echo "offer   $(( $(date +%s) - t0 )) s: $(head -c 300 "$DIR/updated.offer.json")"
  fi
fi
echo "pids in $PIDS; serves at:"
awk '{printf "  %s http://127.0.0.1:%s\n", $3, $2}' "$PIDS"
