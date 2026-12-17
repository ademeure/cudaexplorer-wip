# Shared helpers for start.sh / stop.sh. Sourced, never executed.
#
# `listener_owned` is the ONE definition of "this checkout's backend", and it
# has to be shared because both scripts decide the same question with it:
# start.sh whether a live listener may be REUSED, stop.sh whether it may be
# KILLED. While only start.sh had it, stop.sh --all fell back to
# `pkill -f "viewer/serve.py"`, which signalled every other checkout's backend
# on the box -- and killed the externally-managed viewer that start.sh
# deliberately leaves untouched. Two scripts disagreeing about what they own is
# how a teardown step grows a pattern kill; one predicate is the fix.
#
# Callers must have cd'd to studio/gateway and set ROOT.

# as proxy.py _load_env reads it: spaces around the key and the value are dropped, and of two lines for one key the
# last counts, so a value proxy.py --check accepted is the value start.sh acts on
getkey() { grep -E "^[[:space:]]*$1[[:space:]]*=" gateway.env | tail -n 1 | cut -d= -f2- \
            | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//'; }

# Older releases shipped gateway.env.example with these values filled in, so a gateway.env that still holds one was
# copied from it and every reader of the repository knows the value. setup.sh and funnel.sh say so loudly but never
# refuse, because a running gateway must keep starting until its owner makes new values. proxy.py holds the same
# list (OLD_EXAMPLE_VALUES) and warns as it starts, which covers start.sh and an installed gateway.
warn_example_values() {
  local pair found=""
  for pair in GW_PREFIX=deadbeefcafe0123456789ab GW_USER=a1b2c3 GW_PASS=some-generated-password \
              GW_ACTOR_KEY=another-generated-secret; do
    [[ "$(getkey "${pair%%=*}" || true)" == "${pair#*=}" ]] && found="$found ${pair%%=*}"
  done
  [[ -z "$found" ]] && return 0
  echo "WARNING: gateway.env still holds the published example's value of$found, which anyone who has read" \
       "the repository knows. Replace each with a new random value as setup.sh makes them (a setting not named" \
       "here keeps its value), then restart with ./stop.sh --all && ./start.sh." >&2
}

# kg-edge, the gateway in Rust, runs unless gateway.env says GW_EDGE=0 (README). An installed gateway has the binary
# beside proxy.py. In a checkout kg-edge/ is its source folder, so this brings the checkout's build up to date with
# make kg-edge every time, which cargo answers at once when the source is unchanged, so a changed source does not
# start as its old build. A make that fails (a source that does not compile, no cargo) leaves a build that is there in
# use, loudly, so start.sh still brings up the backends; with no build it stops start.sh.
build_kg_edge() {
  [[ "$(getkey GW_EDGE || true)" != 0 ]] || return 0
  if [[ -f kg-edge && -x kg-edge ]]; then return 0; fi
  echo "building kg-edge (make kg-edge)"
  make -s -C "$ROOT" kg-edge && return 0
  local rc=$? build=kg-edge/target/release/kg-edge
  if [[ ! -f $build || ! -x $build ]]; then
    echo "make kg-edge failed (rc $rc) and there is no build: fix the build (it needs cargo), or set GW_EDGE=0 in" \
         "gateway.env to run the Python gateway (LEGACY)" >&2
    return "$rc"
  fi
  echo "WARNING: make kg-edge failed (rc $rc), so the gateway uses the build already in $build" >&2
}

listener_pid() {
  local row
  row=$(ss -H -ltnp "sport = :$1" 2>/dev/null | head -1 || true)
  [[ "$row" =~ pid=([0-9]+) ]] && printf '%s\n' "${BASH_REMATCH[1]}"
}

listener_owned() {
  local name=$1 port=$2 pid cwd cmd expected
  pid=$(listener_pid "$port")
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  cwd=$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)
  cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
  case "$name" in
    viewer)
      expected="$ROOT/sass-isa/viewer"
      [[ "$cwd" == "$expected" && "$cmd" == *"$expected/serve.py"* ]] ;;
    lineinfo)
      expected="$ROOT/studio/kernelscope"
      [[ "$cwd" == "$expected" && "$cmd" == *"lineinfo_split.cli serve"* ]] ;;
    *) return 1 ;;
  esac
}

# Call `$1 name host port` for each "name[:host]:port" entry in GW_APPS.
for_each_app() {
  local fn=$1 entry name rest host port
  for entry in ${GW_APPS//,/ }; do
    name="${entry%%:*}"
    rest="${entry#*:}"
    if [[ "$rest" == *:* ]]; then
      host="${rest%:*}"
      port="${rest##*:}"
    else
      host="127.0.0.1"
      port="$rest"
    fi
    "$fn" "$name" "$host" "$port"
  done
}

# GW_LINEINFO_DOOR=1: the lineinfo app is a self-host install's door, which
# signs in its own users and supervises its own serve. Say so in one line and
# never fail, so a door that is down does not stop the other apps.
lineinfo_door_note() {
  local host=$1 port=$2
  if curl -s -m2 -o /dev/null "http://$host:$port/" 2>/dev/null; then
    echo "lineinfo: proxying the self-host door at $host:$port as is"
  else
    echo "lineinfo: proxying the self-host door at $host:$port as is," \
         "but nothing answers there yet (run cudaexplorer start to start it)"
  fi
}

# Is pid $1 the kg-edge this directory's proxy.py became (unless GW_EDGE=0)? Its arguments after the binary are
# "gateway --dir <this directory>", wherever the binary is (spaces and all); proxy.py names the
# directory with its symbolic links resolved, so both spellings count.
is_our_edge() {
  local -a args=()
  mapfile -d '' args < "/proc/$1/cmdline" 2>/dev/null || return 1
  [[ "${args[1]:-}" == gateway && "${args[2]:-}" == --dir \
     && ( "${args[3]:-}" == "$PWD" || "${args[3]:-}" == "$(pwd -P)" ) ]]
}

gateway_pid() {
  local pid="" cmd=""
  [[ -f "$PIDFILE" ]] && read -r pid < "$PIDFILE" || true
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
    if [[ "$cmd" == *"$PWD/proxy.py "* ]] || is_our_edge "$pid"; then     # not proxy.py.new or a .bak
      printf '%s\n' "$pid"
      return
    fi
  fi
  # A gateway from before pid files, or one start.sh has just started and not yet written down.
  pid=$(pgrep -f "python3? $PWD/proxy.py( |$)" | head -1 || true)
  if [[ -z "$pid" ]]; then
    for pid in $(pgrep -f "gateway --dir" || true); do
      is_our_edge "$pid" && break
      pid=""
    done
  fi
  if [[ -n "$pid" ]]; then printf '%s\n' "$pid"; fi
}
