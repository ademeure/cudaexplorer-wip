#!/usr/bin/env bash
# demo.sh — the DeepSeek-ish FP8/FP4 reference kernels in KernelScope with
# ONE command.
#
#   examples/deepseek/demo.sh [PORT]    # default 8412
#   make deepseek-demo                  # same, from studio/kernelscope
#
# Same shape as examples/llmc/demo.sh: resolve tools from this checkout (or $KSCOPE_PYTHON /
# $SASS_SERVE_BIN / $CUDA_EDIT), start a serve if none answers, build the four kernels, save one
# plan per entry, print the URL; rerunning updates in place. GPU legs need the KernelBox boundary.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${1:-8412}"
. "$HERE/../demo_common.sh"

echo "deepseek demo — port $PORT"
demo_resolve "$HERE" deepseek
demo_serve

say "building the kernels and saving the plans"
"$PY" "$HERE/install.py" --base "$BASE"

cat <<EOF

  ready:  $BASE/index.html

  Four artifacts, each with one plan per shape:
    * fp8_gemv_live       — FP8 (e4m3) weights x bf16 activations,
                            3 shapes, one warp per output row
    * fp4_gemv_live       — the same with PACKED FP4 (e2m1) weights
    * fp4_moe_swiglu_live — an FP4 SwiGLU expert block, 6 or 2 experts,
                            atomics plus a last-block finish, ONE launch
    * fp8_multi_gemv_live — 4 unrelated GEMVs for 1, 4 or 8 tokens

  Pick an artifact, pick a kernel, then press run in the launch tab.
  The FIRST run of a plan uploads its weights (up to 80 MB for the
  6-expert MoE, about half a minute); later runs reuse the staged copy.
EOF
