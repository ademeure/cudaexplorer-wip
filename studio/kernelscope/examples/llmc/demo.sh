#!/usr/bin/env bash
# demo.sh — llm.c in KernelScope with ONE command.
#
#   examples/llmc/demo.sh [PORT]        # default 8410
#   make llmc-demo                      # same, from studio/kernelscope
#
# Resolves the venv, sass oracle and cuda-edit from this checkout (or $KSCOPE_PYTHON /
# $SASS_SERVE_BIN / $CUDA_EDIT), starts a serve if none answers, installs both llm.c projects,
# copies the GPT-2 captures and prints the URL; rerunning updates in place. GPU legs need the
# KernelBox boundary ($KBOX_MCP_URL + $KBOX_MCP_TOKEN_FILE); without it run/trace refuse in words.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PORT="${1:-8410}"
. "$HERE/../demo_common.sh"

echo "llm.c demo — port $PORT"
demo_resolve "$HERE" llmc
demo_serve

say "installing the projects"
"$PY" "$HERE/build_projects.py" --post "$BASE"
demo_copy_h5 "$HERE/data" kqv

# One plan per kernel (plans/, from gen_plans.py); install_plans.py builds never-built targets
# first, keeps users' plans, updates only unedited generated ones, and names (never rebuilds) a
# stale target with SASS patches. A failed plan does not stop the demo.
say "installing the launch plans (builds every target the first time)"
"$PY" "$HERE/install_plans.py" --base "$BASE" \
  || say "some plans did not install (listed above); the demo runs without them"

cat <<EOF

  ready:  $BASE/index.html

  Open the PROJECT pane and try these three kernels:
    * llmc-train      · gelu_forward_kernel2      — elementwise
    * llmc-train      · layernorm_forward_kernel6 — warp-x layout, real smem
    * llmc-dev-cuda   · attention_forward         — 22 targets whose kernel
                                                    names collide on purpose

  every kernel has a launch plan at the sizes llm.c's own main() uses
  (a plan's header names any exception): open the launch tab to read or
  edit it, then run or trace the kernel.
  the GPT-2 captures are under $DATA/kqv/ and open in the H5 explorer.
EOF
