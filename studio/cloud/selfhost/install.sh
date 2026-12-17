#!/bin/sh
# CUDA Explorer on your own Linux box, in one command (docs/self-hosting.md):
#
#   curl -fsSL <install host>/install.sh | sh                  # GPU box: KernelScope, the viewer, KernelBox
#   curl -fsSL <install host>/install.sh | sh -s -- --cpu-only # no GPU runs
#   curl -fsSL <install host>/install.sh | sh -s -- --uninstall [--purge]
#
# From a checkout, run this file beside installer.py with KG_BUNDLE naming a bundle that
# build_bundle.py wrote. It needs curl, tar and gzip, and installs as you, under
# ~/.local/share/cudaexplorer (KG_HOME), listening on 127.0.0.1 only. It fetches uv (pinned by
# sha256), Python 3.12 through uv, then runs the installer below, which fetches the bundle by digest.
# build_bundle.py writes the published copy of this file, with the installer in it and the bundle's
# digest pinned. To run CUDA Explorer in your Modal workspace instead, use `uv run deploy.py`.
set -eu

KG_BUNDLE_PINNED='@BUNDLE@'
KG_EMBEDDED='@EMBEDDED@'      # 1 in the published copy, which carries the installer below
UV_VERSION=0.12.3
UV_SHA256=0643b9fb8c9fb27458e709ce6ff939695013c41975ff7b02d3f3b138d8d4bdb3
UV_URL="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-musl.tar.gz"

die() { echo "cudaexplorer: $*" >&2; exit 1; }

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1
  else die "needs sha256sum or shasum to check what it downloads"; fi
}

# uv, pinned by sha256, cached in $1 (set as $uv)
fetch_uv() {
  uv="$1/uv-$UV_VERSION/uv"
  [ -x "$uv" ] && return 0
  echo "cudaexplorer: fetching uv $UV_VERSION"
  tmp="$1/uv.$$.tar.gz"
  curl -fsSL -o "$tmp" "$UV_URL" || { rm -f "$tmp"; die "could not download uv from $UV_URL"; }
  [ "$(sha256 "$tmp")" = "$UV_SHA256" ] || { rm -f "$tmp"; die "uv arrived with the wrong sha256: refused"; }
  # unpacked beside, then moved into place, so a cut-short unpack is never taken for uv
  part="$1/uv-$UV_VERSION.$$"
  rm -rf "$part" && mkdir -p "$part"
  tar -xzf "$tmp" -C "$part" --strip-components=1 || { rm -rf "$part" "$tmp"; die "could not unpack uv"; }
  rm -f "$tmp"
  rm -rf "$1/uv-$UV_VERSION" && mv "$part" "$1/uv-$UV_VERSION"
}

main() {
  for t in curl tar gzip; do command -v "$t" >/dev/null 2>&1 || die "needs $t"; done
  [ "$(uname -s)" = Linux ] || die "this installer is for Linux; this is $(uname -s) (uv run deploy.py installs on Modal from any machine)"
  [ "$(uname -m)" = x86_64 ] || die "this installer is for x86_64; this is $(uname -m)"
  [ "$(id -u)" != 0 ] || [ "${KG_ALLOW_ROOT:-}" = 1 ] || \
    die "run it as your own user, not root (the install is rootless and needs no sudo)"
  KG_HOME="${KG_HOME:-$HOME/.local/share/cudaexplorer}"
  uninstall=0; prev=""
  for arg in "$@"; do
    [ "$prev" = --home ] && KG_HOME="$arg"
    case "$arg" in --uninstall) uninstall=1 ;; --home=*) KG_HOME="${arg#--home=}" ;; esac
    prev="$arg"
  done
  # a quoted --home=~/x reaches us unexpanded: expand it here, as installer.py does
  case "$KG_HOME" in "~") KG_HOME="$HOME" ;; "~/"*) KG_HOME="$HOME/${KG_HOME#"~/"}" ;; esac
  # KG_HOME is marked as an install's before anything lands in it (installer.py:claim_home
  # writes the same record), and a directory with files but no marker is someone else's
  marker="$KG_HOME/.cudaexplorer-home"
  if [ ! -f "$marker" ]; then
    if [ "$uninstall" = 1 ]; then
      if [ -e "$KG_HOME" ]; then die "$KG_HOME holds no .cudaexplorer-home, so it is not a CUDA Explorer install: nothing was changed"; fi
      echo "cudaexplorer: nothing is installed under $KG_HOME"; exit 0
    fi
    if [ -e "$KG_HOME" ] && [ -n "$(ls -A "$KG_HOME" 2>/dev/null)" ]; then
      die "$KG_HOME exists, is not empty, and holds no .cudaexplorer-home, so it is not a CUDA Explorer install: pass --home with a new or empty directory"
    fi
    home_existed=false
    # an empty directory made before the install is made private too, as installer.py:claim_home does
    if [ -e "$KG_HOME" ]; then home_existed=true; else mkdir -p "$KG_HOME"; fi
    chmod 700 "$KG_HOME" || die "could not make $KG_HOME private (chmod 700)"
    config_existed=false
    [ -e "${XDG_CONFIG_HOME:-$HOME/.config}/cudaexplorer" ] && config_existed=true
    printf '{"format": "kernelgod-home@1", "uid": %s, "home_existed": %s, "config_existed": %s}\n' \
      "$(id -u)" "$home_existed" "$config_existed" > "$marker"
  fi
  if [ ! -d "$KG_HOME/cache" ]; then mkdir "$KG_HOME/cache" && chmod 700 "$KG_HOME/cache"; fi
  fetch_uv "$KG_HOME/cache"
  UV_PYTHON_INSTALL_DIR="$KG_HOME/cache/python"; UV_CACHE_DIR="$KG_HOME/cache/uv"
  UV_NO_CONFIG=1; UV_PYTHON_DOWNLOADS=automatic
  export UV_PYTHON_INSTALL_DIR UV_CACHE_DIR UV_NO_CONFIG UV_PYTHON_DOWNLOADS
  # --no-bin: no python3.12 link in ~/.local/bin, which would outlive an uninstall
  "$uv" python install --quiet --no-bin 3.12 || die "uv could not install Python 3.12"
  py="$("$uv" python find --managed-python 3.12)" || die "uv found no Python 3.12"
  bundle="${KG_BUNDLE:-$KG_BUNDLE_PINNED}"
  [ "$bundle" != '@BUNDLE@' ] || bundle=""
  if [ "$KG_EMBEDDED" != 1 ]; then
    # the checkout's copy, run as a file next to installer.py
    here="$(cd "$(dirname "$0")" && pwd)"
    [ -f "$here/installer.py" ] || die "this is the checkout's install.sh: run it as a file beside installer.py"
    KG_HOME="$KG_HOME" KG_UV="$uv" KG_PYTHON="$py" KG_BUNDLE="$bundle" exec "$py" -I "$here/installer.py" "$@"
  fi
  KG_HOME="$KG_HOME" KG_UV="$uv" KG_PYTHON="$py" KG_BUNDLE="$bundle" exec "$py" -I - "$@" <<'KG_INSTALLER_PY'
@INSTALLER_PY@
KG_INSTALLER_PY
}

main "$@"
