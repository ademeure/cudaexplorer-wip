#!/usr/bin/env bash
# Compile and strip with one Rust release on both the build host and Modal.
set -euo pipefail
if [[ $# != 5 ]]; then
    echo 'usage: build_assembler.sh STATIC_SCRIPT SOURCE OUTPUT_DIR TARGET_DIR BINARY' >&2
    exit 2
fi
sysroot=$(rustc --print sysroot)
tools="$sysroot/lib/rustlib/x86_64-unknown-linux-gnu/bin"
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="$tools/rust-lld"
export LD_LIBRARY_PATH="$sysroot/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$1" build "$3" --src "$2" --target-dir "$4"
"$tools/rust-objcopy" --remove-section=.note.gnu.build-id --remove-section=.comment --strip-all "$3/sass" "$5"
chmod 755 "$5"
