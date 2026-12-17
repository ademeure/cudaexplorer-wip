#!/usr/bin/env bash
# End-to-end round-trip self-test on real silicon (Linux + CUDA + GPU): CUDA -> cubin -> cuda-edit
# dump -> SASS edit -> cuda-edit apply -> GPU run; the result must change by exactly the predicted
# amount with exactly one SASS instruction different.
# Usage: roundtrip_selftest.sh [--allow-skip] [path-to-cuda-edit]   ($CUDA_EDIT, then the checkout's build)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCHEMA="$HERE/../schema.json"
# a missing tool or GPU measured nothing: exit 97 (NOT MEASURED), 0 with --allow-skip
SKIP_RC=97; [ "${1:-}" = --allow-skip ] && { SKIP_RC=0; shift; }
CE="${1:-${CUDA_EDIT:-}}"
if [ -z "$CE" ]; then
  ROOT="$HERE"
  while [ "$ROOT" != "/" ]; do
    for build in release debug; do
      if [ -x "$ROOT/cudaparsers/target/$build/cuda-edit" ]; then
        CE="$ROOT/cudaparsers/target/$build/cuda-edit"
        break 2
      fi
    done
    ROOT="$(dirname "$ROOT")"
  done
fi
[ -n "$CE" ] || CE="cuda-edit"
ARCH="${ARCH:-sm_120}"   # local GPU arch (RTX PRO 6000 = sm_120). .text is byte-identical to sm_103a.
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT

command -v nvcc   >/dev/null || { echo "SKIP: no nvcc"; exit "$SKIP_RC"; }
[ -x "$CE" ]              || { echo "SKIP: no cuda-edit at $CE"; exit "$SKIP_RC"; }
nvidia-smi -L >/dev/null 2>&1 || { echo "SKIP: no GPU"; exit "$SKIP_RC"; }

cat > "$W/k.cu" <<'CU'
extern "C" __global__ void fp64_axpy(const double* __restrict__ a,
    const double* __restrict__ b, double* __restrict__ c, double alpha, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if(i<n){ double x=a[i],y=b[i]; double r=alpha*x+y; r=r*r+x; r=r+y*2.0; c[i]=r; }
}
CU
cat > "$W/run.cu" <<'CU'
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do{CUresult r=(x);if(r!=CUDA_SUCCESS){const char*s;cuGetErrorString(r,&s);fprintf(stderr,"ERR %s -> %s\n",#x,s);exit(1);}}while(0)
int main(int c,char**v){double alpha=3.0;int n=8;CK(cuInit(0));CUdevice d;CK(cuDeviceGet(&d,0));
 CUcontext x;CK(cuCtxCreate(&x,NULL,0,d));CUmodule m;CK(cuModuleLoad(&m,v[1]));CUfunction f;CK(cuModuleGetFunction(&f,m,"fp64_axpy"));
 std::vector<double> a(n),b(n),o(n,0);for(int i=0;i<n;i++){a[i]=i+1;b[i]=10*(i+1);}
 CUdeviceptr da,db,dc;CK(cuMemAlloc(&da,n*8));CK(cuMemAlloc(&db,n*8));CK(cuMemAlloc(&dc,n*8));
 CK(cuMemcpyHtoD(da,a.data(),n*8));CK(cuMemcpyHtoD(db,b.data(),n*8));void*p[]={&da,&db,&dc,&alpha,&n};
 CK(cuLaunchKernel(f,1,1,1,64,1,1,0,0,p,0));CK(cuCtxSynchronize());CK(cuMemcpyDtoH(o.data(),dc,n*8));
 double s=0;for(int i=0;i<n;i++)s+=o[i];printf("%.6f\n",s);return 0;}
CU

nvcc -arch="$ARCH" -cubin "$W/k.cu" -o "$W/k.cubin"
nvcc "$W/run.cu" -lcuda -o "$W/run"
"$CE" dump "$W/k.cubin" "$W/dump" >/dev/null

# The `+ y*2.0` DFMA.
OFF=$(nvdisasm -c "$W/k.cubin" | awk '/DFMA R[0-9]+, R[0-9]+, 2, R[0-9]+/{gsub(/[\/*]/,"",$1);print "0x"$1;exit}')
[ -n "$OFF" ] || { echo "FAIL: could not find target DFMA"; exit 1; }

BASE=$("$W/run" "$W/k.cubin")
NEW_SASS=$(nvdisasm -c "$W/k.cubin" | awk -v o="${OFF#0x}" 'index($0,"/*"o"*/"){sub(/.*\*\//,"");sub(/;.*/,"");sub(/, 2,/,", 4,");gsub(/^[ \t]+|[ \t]+$/,"");print;exit}')
python3 "$HERE/sass_edit.py" "$W/dump/cubin0/fp64_axpy.bin" "$OFF" "$NEW_SASS" --schema "$SCHEMA" >/dev/null
"$CE" apply "$W/dump" "$W/patched.cubin" >/dev/null
PATCHED=$("$W/run" "$W/patched.cubin")

# y*2 -> y*4 adds 20*(i+1) per lane: 720 over i=0..7.
DELTA=$(python3 -c "print(f'{$PATCHED-$BASE:.6f}')")
nvdisasm -c "$W/k.cubin" > "$W/orig.sass" || { echo "FAIL: nvdisasm $W/k.cubin"; exit 1; }
nvdisasm -c "$W/patched.cubin" > "$W/patched.sass" || { echo "FAIL: nvdisasm $W/patched.cubin"; exit 1; }
ec=0; diff "$W/orig.sass" "$W/patched.sass" > "$W/diff.sass" || ec=$?
[ "$ec" -le 1 ] || { echo "FAIL: diff failed"; exit 1; }
NCHANGED=$(python3 -c 'import re, sys; print(sum(1 for ln in open(sys.argv[1]) if re.search(r"^[<>].*DFMA", ln)))' "$W/diff.sass")

echo "target offset=$OFF  edit: '$NEW_SASS'"
echo "baseline=$BASE  patched=$PATCHED  delta=$DELTA (predicted 720.000000)  sass-lines-changed=$NCHANGED"
nvdisasm "$W/patched.cubin" >/dev/null 2>&1 || { echo "FAIL: patched cubin invalid"; exit 1; }
[ "$DELTA" = "720.000000" ] || { echo "FAIL: delta mismatch"; exit 1; }
[ "$NCHANGED" = "2" ]       || { echo "FAIL: expected exactly one instruction to change (one < and one >)"; exit 1; }

# The workbench driver must match.
python3 "$HERE/sass_workbench.py" decode "$W/k.cubin" >/dev/null || { echo "FAIL: workbench decode"; exit 1; }
python3 "$HERE/sass_workbench.py" edit "$W/k.cubin" -o "$W/wb.cubin" --at "$OFF=$NEW_SASS" >/dev/null
WB=$("$W/run" "$W/wb.cubin")
[ "$WB" = "$PATCHED" ] || { echo "FAIL: workbench result $WB != direct $PATCHED"; exit 1; }
echo "  sass_workbench driver: decode + one-command edit OK (result matches direct path)"
echo "PASS: round-trip verified end-to-end on $ARCH"
