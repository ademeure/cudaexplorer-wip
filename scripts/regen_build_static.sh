#!/usr/bin/env bash
# Build ONE static `sass` (x86_64-unknown-linux-musl, no dynamic loader, no
# libc dependency) from sass-isa/regen-rs.
#
#   scripts/regen_build_static.sh build <out-dir> [--src <regen-rs dir>] [--target-dir <dir>]
#
# One static file can run on the serves and the Modal image, so their identity check
# becomes a sha256 compare. mimalloc (musl only) recovers the 25-80% musl malloc costs.
# Needs the musl rust target and zig as the C compiler (a wrapper drops cc-rs's rust
# triple, which zig cannot parse). `build` refuses a binary that holds the source path
# or is not static. Exit 0 ok, 1 refused, 2 usage.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
CARGO=${CARGO:-cargo}
ZIG=${ZIG:-zig}
TRIPLE=x86_64-unknown-linux-musl

die() { echo "REFUSED: $*" >&2; exit 1; }
usage() { sed -n '5p' "$0" >&2; exit 2; }

build() {   # build <src> <target-dir> <out-dir>
  local src target out
  src=$(cd "$1" && pwd -P)
  [ -f "$src/Cargo.lock" ] || die "$src has no Cargo.lock (not a regen-rs dir)"
  mkdir -p "$2" "$3"; target=$(cd "$2" && pwd -P); out=$(cd "$3" && pwd -P)
  command -v "$ZIG" >/dev/null 2>&1 || die "no zig at '$ZIG' (set ZIG): it is the musl C compiler"
  local cargo_home=${CARGO_HOME:-$HOME/.cargo}
  cargo_home=${cargo_home%/}      # a trailing slash would make the remap and the check below miss
  wrap=$(mktemp -d "${TMPDIR:-/tmp}/regen_static_cc.XXXXXX")   # global: the EXIT trap reads it
  trap 'rm -rf "${wrap:-}"' EXIT
  # The C sources (mimalloc) print __DATE__ and __TIME__, and zig keeps compiled objects in a cache, so a build
  # could pick up a date from a prior build. A fixed date and the cargo home's path mapped away make the bytes the same on every box and every day.
  cat > "$wrap/cc" <<EOF
#!/usr/bin/env bash
args=()
for a in "\$@"; do case "\$a" in --target=*) ;; *) args+=("\$a");; esac; done
exec "$ZIG" cc -target x86_64-linux-musl -Wno-builtin-macro-redefined '-D__DATE__="Jan  1 1970"' \\
  '-D__TIME__="00:00:00"' "-ffile-prefix-map=$cargo_home=/cargo" "\${args[@]}"
EOF
  printf '#!/bin/sh\nexec "%s" ar "$@"\n' "$ZIG" > "$wrap/ar"
  chmod +x "$wrap/cc" "$wrap/ar"
  echo "[build] $src -> $target ($TRIPLE)" >&2
  local sep=$'\x1f'
  local flags="--remap-path-prefix=$src=/regen-rs${sep}--remap-path-prefix=$cargo_home=/cargo${sep}-C${sep}target-feature=+crt-static"
  ( cd "$src" && CARGO_ENCODED_RUSTFLAGS="$flags" \
      CARGO_TARGET_DIR="$target" CC_x86_64_unknown_linux_musl="$wrap/cc" AR_x86_64_unknown_linux_musl="$wrap/ar" \
      "$CARGO" build --locked --profile fast -p regen-bin --bin sass --target "$TRIPLE" ) >&2 \
    || die "cargo build failed in $src"
  local b="$target/$TRIPLE/fast/sass"
  [ -f "$b" ] || die "cargo built no sass"
  if grep -qaF -- "$src" "$b"; then
    die "sass still contains the source path $src (the path remap did not apply)"
  fi
  # ... nor the checkout that holds it (the remap covers regen-rs only)
  local top
  top=$(git -C "$src" rev-parse --show-toplevel 2>/dev/null || true)
  if [ -n "$top" ] && grep -qaF -- "$top" "$b"; then
    die "sass still contains the checkout path $top"
  fi
  # ... nor the cargo home, whose registry paths the crates' panic messages would carry
  if grep -qaF -- "$cargo_home/" "$b"; then
    die "sass still contains the cargo home $cargo_home (its remap did not apply)"
  fi
  # static: an ELF with no PT_INTERP and no DT_NEEDED library
  local hdr
  hdr=$(LC_ALL=C readelf -hW "$b" 2>/dev/null) || die "sass is not an ELF file"
  grep -qE 'Type:[[:space:]]+(EXEC|DYN)' <<<"$hdr" || die "sass is not an executable ELF (EXEC or static-pie DYN)"
  grep -qE 'Machine:[[:space:]]+Advanced Micro Devices X86-64' <<<"$hdr" || die "sass is not an x86-64 ELF"
  LC_ALL=C readelf -lW "$b" 2>/dev/null | grep -qE '^[[:space:]]+LOAD[[:space:]]' || die "sass has no LOAD segment"
  if LC_ALL=C readelf -lW "$b" 2>/dev/null | grep -q 'Requesting program interpreter' \
     || LC_ALL=C readelf -dW "$b" 2>/dev/null | grep -q '(NEEDED)'; then
    die "sass is not statically linked"
  fi
  "$b" --help >/dev/null 2>&1 || die "sass does not run (--help failed)"
  install -m 0555 "$b" "$out/sass"
  ( cd "$out" && sha256sum sass > SHA256SUMS )
  "${PYTHON:-python3}" - "$out" "$src" "$ZIG" <<'EOF'
import json, os, subprocess, sys
out, src, zig = sys.argv[1], sys.argv[2], sys.argv[3]
def v(*c):
    try:
        return subprocess.run(c, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
shas = dict(reversed(l.split()) for l in open(os.path.join(out, "SHA256SUMS")))
json.dump({"format": "regen-static-build@1", "sha256": shas, "target": "x86_64-unknown-linux-musl",
           "rustflags": "--remap-path-prefix=<src>=/regen-rs --remap-path-prefix=<cargo home>=/cargo "
                        "-C target-feature=+crt-static",
           "cflags": "-Wno-builtin-macro-redefined -D__DATE__=\"Jan  1 1970\" -D__TIME__=\"00:00:00\" "
                     "-ffile-prefix-map=<cargo home>=/cargo",
           "command": "cargo build --locked --profile fast -p regen-bin --bin sass --target x86_64-unknown-linux-musl",
           "rustc": v(os.environ.get("RUSTC", "rustc"), "-V"),
           "cargo": v(os.environ.get("CARGO", "cargo"), "-V"),
           "zig": v(zig, "version"),
           "cargo_home": os.environ.get("CARGO_HOME") or os.path.expanduser("~/.cargo"),
           "source_commit": v("git", "-C", src, "rev-parse", "HEAD")},
          open(os.path.join(out, "build.json"), "w"), indent=1, sort_keys=True)
EOF
  cat "$out/SHA256SUMS"
}

cmd=${1:-}; shift || true
case "$cmd" in
build)
  out=${1:-}; [ -n "$out" ] || usage; shift
  src="$REPO/sass-isa/regen-rs"; target=""
  while [ $# -gt 0 ]; do case "$1" in
    --src) src=$2; shift 2;; --target-dir) target=$2; shift 2;; *) usage;; esac; done
  build "$src" "${target:-$out/target}" "$out";;
*) usage;;
esac
