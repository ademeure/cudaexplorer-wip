#!/usr/bin/env bash
# demo.sh — nanochat block primitives in KernelScope with ONE command.
#
#   examples/nanochat/demo.sh [PORT]    # default 8411
#   make nanochat-demo                  # same, from studio/kernelscope
#
# Same shape as examples/llmc/demo.sh: resolve the tools from THIS checkout
# (or from $KSCOPE_PYTHON / $SASS_SERVE_BIN / $CUDA_EDIT), start a serve if
# nothing answers on the port, install the project, copy the captured
# activations into <data>/nc/, print the URL.  Re-running updates in place.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${1:-8411}"
. "$HERE/../demo_common.sh"

echo "nanochat demo — port $PORT"
demo_resolve "$HERE" nanochat
demo_serve

say "installing the project"
"$PY" "$HERE/build_project.py" --post "$BASE"
demo_copy_h5 "$HERE/data" nc

cat <<EOF

  ready:  $BASE/index.html

  Open the PROJECT pane and try these three kernels (all pre-bound to the
  REAL captured activations):
    * nanochat-block · rmsnorm_forward_kernel — one block per row, shmem
                                                tree reduction
    * nanochat-block · rotary_forward_kernel  — three bound inputs, base 100000
    * nanochat-block · relu2_forward_kernel   — elementwise over the MLP hidden

  build the target first (the entry row's "build"), then run or trace it.
  the captures are under $DATA/nc/ and open in the H5 explorer.
EOF
