#!/usr/bin/env bash
# Build the LD_PRELOAD shim (nvfs.so) and the drop-in wrapper (nvdisasm_warm).
set -euo pipefail
cd "$(dirname "$0")"
umask 077
CC=${CC:-cc}
CFLAGS_WARN="-Wall -Wextra"
HARDEN_CFLAGS=""
HARDEN_LDFLAGS=""
if [[ "$(uname -s)" == "Linux" ]]; then
  HARDEN_CFLAGS="-fstack-protector-strong"
  HARDEN_LDFLAGS="-Wl,-z,relro,-z,now"
fi

stale() {
  local out=$1
  shift
  [[ ! -x "$out" ]] && return 0
  local src
  for src in "$@"; do
    [[ "$src" -nt "$out" ]] && return 0
  done
  return 1
}

if stale nvfs.so nvfs.c nvfs_proto.h; then
  tmp="nvfs.so.$$.tmp"
  trap 'rm -f -- "${tmp:-}"' EXIT
  "$CC" -shared -fPIC -O2 $CFLAGS_WARN $HARDEN_CFLAGS nvfs.c -o "$tmp" $HARDEN_LDFLAGS -ldl
  chmod 0700 "$tmp"
  mv -f -- "$tmp" nvfs.so
  tmp=
fi
if stale nvdisasm_warm nvdisasm_warm.c nvfs_proto.h; then
  tmp="nvdisasm_warm.$$.tmp"
  trap 'rm -f -- "${tmp:-}"' EXIT
  "$CC" -O2 $CFLAGS_WARN $HARDEN_CFLAGS nvdisasm_warm.c -o "$tmp" $HARDEN_LDFLAGS
  chmod 0700 "$tmp"
  mv -f -- "$tmp" nvdisasm_warm
  tmp=
fi
trap - EXIT

echo "ready: $PWD/nvfs.so  $PWD/nvdisasm_warm"
echo
echo "rsi_core.nvdisasm (automatic): its --binary calls use nvdisasm_warm from here"
echo "  (NVDISASM_WARM=0 to disable)."
echo
echo "any nvdisasm consumer (e.g. the solver's sass oracle) — drop-in wrapper:"
echo "  export NVFS_SO=$PWD/nvfs.so"
echo "  export NVFS_REAL_NVDISASM=\$(command -v nvdisasm)"
echo "  export NVDISASM=$PWD/nvdisasm_warm   # solver honors \$NVDISASM"
echo "  # defaults: NVFS_PREFORK=80 NVFS_PRETOUCH_MB=16"
echo "  #           NVFS_REFILL_CONCURRENCY=2 NVFS_REFILL_LOW_WATER=16"
