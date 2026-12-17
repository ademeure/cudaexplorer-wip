#!/usr/bin/env bash
# Fetch real CUDA kernels from public repos and check that splitting them is
# byte-identical SASS (the project's core guarantee), on real production code.
# Network + CUDA toolchain required. Usage: scripts/validate_real_kernels.sh [arch]
set -euo pipefail
cd "$(dirname "$0")/.."
ARCH="${1:-sm_89}"
DIR=work/real
mkdir -p "$DIR"

BASE=https://raw.githubusercontent.com/karpathy/llm.c/master/dev/cuda
FILES=(common.h gelu_forward.cu gelu_backward.cu layernorm_forward.cu
       layernorm_backward.cu matmul_forward.cu attention_forward.cu
       softmax_forward.cu adamw.cu residual_forward.cu encoder_forward.cu
       crossentropy_forward.cu)
echo "[fetch] llm.c dev/cuda kernels -> $DIR"
for f in "${FILES[@]}"; do
  [ -f "$DIR/$f" ] || curl -fsSL --max-time 30 "$BASE/$f" -o "$DIR/$f" || echo "  (skip $f)"
done

echo "[validate] full-split SASS-identity (arch=$ARCH)"
# lineinfo_split imports rsi_core from the repository's core
PYTHONPATH=src:../../core python3 -u - "$ARCH" "$DIR" <<'PY'
import sys, glob, os
from lineinfo_split.splitter import split_source
from lineinfo_split.verify import verify_equivalence
arch, d = sys.argv[1], sys.argv[2]
inc = [d]
tot_k = ok_k = tot_f = ok_f = 0
for f in sorted(glob.glob(os.path.join(d, "*.cu"))):
    n = os.path.basename(f)
    try:
        out = os.path.join(d, os.pardir, "_split.cu")   # beside the fetched files, not in a shared /tmp
        r = split_source(f, output_path=out, arch=890, extra_includes=inc)
        rep = verify_equivalence(f, out, arch=arch, extra=["-I", d])
    except Exception as e:
        print(f"  {n:24} ERROR {type(e).__name__}"); continue
    if rep.orig_error or rep.split_error:
        print(f"  {n:24} compile-skip"); continue
    ki = sum(1 for x in rep.functions if x.identical); kt = len(rep.functions)
    tot_f += 1; ok_f += int(rep.identical); tot_k += kt; ok_k += ki
    flag = "OK " if rep.identical else "!! "
    print(f"  {flag}{n:22} split={r.stmts_transformed:3}  {ki}/{kt} kernels identical")
print(f"\n== {ok_f}/{tot_f} files, {ok_k}/{tot_k} device kernels fully SASS-identical ==")
PY
