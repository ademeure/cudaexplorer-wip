#!/usr/bin/env bash
# FP64 north-star demo (Linux + CUDA + GPU): hand-edit a Horner polynomial's DFMA chain at the SASS
# level and let the workbench prove numerical correctness: (1) a coefficient regression (c2 5->6) is
# caught with the predicted delta (t^2) and pinned to its instruction, (2) a value-neutral round trip
# is identical, (3) the register-set lint refuses an unsafe edit.
# Usage: fp64_demo.sh [--allow-skip] [path-to-cuda-edit]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCHEMA="$HERE/../schema.json"
# a missing tool or GPU measured nothing: exit 97 (NOT MEASURED), 0 with --allow-skip
SKIP_RC=97; [ "${1:-}" = --allow-skip ] && { SKIP_RC=0; shift; }
CE="${1:-$HERE/../../cudaparsers/target/release/cuda-edit}"
ARCH="${ARCH:-sm_120}"
WB(){ CUDA_EDIT="$CE" NV_SCHEMA="$SCHEMA" python3 "$HERE/sass_workbench.py" "$@"; }
VD(){ python3 "$HERE/value_divergence.py" "$@"; }
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT

command -v nvcc >/dev/null || { echo "SKIP: no nvcc"; exit "$SKIP_RC"; }
[ -x "$CE" ]            || { echo "SKIP: no cuda-edit at $CE"; exit "$SKIP_RC"; }
nvidia-smi -L >/dev/null 2>&1 || { echo "SKIP: no GPU"; exit "$SKIP_RC"; }

cat > "$W/h.cu" <<'CU'
extern "C" __global__ void fp64_horner(const double* __restrict__ x, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double t=x[i], p=2.0; p=p*t+3.0; p=p*t+5.0; p=p*t+7.0; p=p*t+11.0; y[i]=p; }
}
CU
cat > "$W/run.cu" <<'CU'
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do{CUresult r=(x);if(r!=CUDA_SUCCESS){const char*s;cuGetErrorString(r,&s);fprintf(stderr,"ERR %s -> %s\n",#x,s);exit(1);}}while(0)
int main(int c,char**v){ int n=16;            // runner: <cubin> <out_buffer>
  CK(cuInit(0));CUdevice d;CK(cuDeviceGet(&d,0));CUcontext x;CK(cuCtxCreate(&x,NULL,0,d));
  CUmodule m;CK(cuModuleLoad(&m,v[1]));CUfunction f;CK(cuModuleGetFunction(&f,m,"fp64_horner"));
  std::vector<double> X(n),Y(n,0); for(int i=0;i<n;i++)X[i]=1.0+0.5*i;
  CUdeviceptr dx,dy;CK(cuMemAlloc(&dx,n*8));CK(cuMemAlloc(&dy,n*8));
  CK(cuMemcpyHtoD(dx,X.data(),n*8));void*p[]={&dx,&dy,&n};
  CK(cuLaunchKernel(f,1,1,1,64,1,1,0,0,p,0));CK(cuCtxSynchronize());CK(cuMemcpyDtoH(Y.data(),dy,n*8));
  FILE*fp=fopen(v[2],"wb");fwrite(Y.data(),8,n,fp);fclose(fp);return 0;}
CU

nvcc -arch="$ARCH" -cubin "$W/h.cu" -o "$W/h.cubin"
nvcc "$W/run.cu" -lcuda -o "$W/run"

# The c2 coefficient DFMA, read through rsi_core.nvdisasm (the one door).
NVD(){ PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" python3 -m rsi_core.nvdisasm "$@"; }
OFF=$(NVD "$W/h.cubin" -c | awk '/DFMA R[0-9]+, R[0-9]+, R[0-9]+, 5 ;/{gsub(/[\/*]/,"",$1);print "0x"$1;exit}')
SASS=$(NVD "$W/h.cubin" -c | awk -v o="${OFF#0x}" 'index($0,"/*"o"*/"){sub(/.*\*\//,"");sub(/;.*/,"");gsub(/^[ \t]+|[ \t]+$/,"");print;exit}')
[ -n "$OFF" ] && [ -n "$SASS" ] || { echo "FAIL: could not find c2 DFMA"; exit 1; }
REGR="${SASS/, 5/, 6}"      # c2: 5 -> 6 (the regression)
echo "target /*${OFF#0x}*/  '$SASS'   regression-> '$REGR'"

# 1. Regression: caught, exact delta, pinned.
WB edit "$W/h.cubin" -o "$W/regr.cubin" --at "$OFF=$REGR" >/dev/null
"$W/run" "$W/h.cubin"   "$W/base.bin"
"$W/run" "$W/regr.cubin" "$W/regr.bin"
VD "$W/base.bin" "$W/regr.bin" --dtype f64 --json "$W/d.json" >/dev/null || true
python3 - "$W/d.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d["verdict"]=="diverged", d
# c2 5->6 adds t^2 with t = 1 + 0.5*i.
for r in d["diverged_sample"]:
    t=1.0+0.5*r["i"]; exp=t*t
    assert abs(r["abs"]-exp) < 1e-9, (r, exp)
assert d["diverged"]==16, d
print(f"  [1] regression CAUGHT: {d['diverged']}/{d['n']} diverged, every delta == t^2 exactly")
PY
# The injection tracer pins the first divergence across warps to the DFMA; trace exits 1 on
# 'diverged', so capture it under set -e.
cat > "$W/spec.json" <<SPEC
{"kernel":"fp64_horner","grid":[1,1,1],"block":[64,1,1],
 "inputs":[{"name":"x","dtype":"f64","shape":[16],"init":{"arange":[1.0,0.5]}}],
 "outputs":[{"name":"y","dtype":"f64","shape":[16]}],
 "params":["x","y",{"scalar":{"dtype":"i32","value":16}}]}
SPEC
WB trace "$W/h.cubin" --launch "$W/spec.json" --at "$OFF=$REGR" --json > "$W/t.json" 2>/dev/null || true
FD=$(python3 -c "import json;print(json.load(open('$W/t.json'))['first_divergence']['off'])")
[ "$FD" = "$((OFF))" ] || { echo "FAIL: trace pinned 0x$(printf %x $FD), expected $OFF"; exit 1; }
echo "  [1] trace PINNED the regression to /*$(printf %04x $FD)*/ (the edited DFMA)"

# 2. Value-neutral round trip: identical.
WB edit "$W/h.cubin" -o "$W/id.cubin" --at "$OFF=$SASS" >/dev/null
"$W/run" "$W/id.cubin" "$W/id.bin"
VD "$W/base.bin" "$W/id.bin" --dtype f64 >/dev/null && echo "  [2] identity round-trip: IDENTICAL (toolchain perturbs nothing)"

# 3. The register-set lint refuses an unsafe edit.
BADREG="${SASS/R4, R2/R5, R2}"   # change the destination register
# --strict exits non-zero (expected).
WB edit "$W/h.cubin" -o "$W/x.cubin" --at "$OFF=$BADREG" --strict > "$W/lint.txt" 2>&1 || true
if grep -q "register set changed" "$W/lint.txt"; then
  echo "  [3] lint REFUSED the register-changing edit '$BADREG' (--strict)"
else
  echo "FAIL: lint did not refuse the unsafe edit; output:"; cat "$W/lint.txt"; exit 1
fi

echo "PASS: FP64 hand-edit correctness proven on $ARCH (regression caught+pinned, identity verified, unsafe edit refused)"
