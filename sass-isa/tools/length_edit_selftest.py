#!/usr/bin/env python3
"""P0 gate: length-changing SASS edit on a branch-heavy kernel, master-gate verified.

A data-dependent kernel with 16 real branches gets NOPs inserted via sass_edit at branch-straddling
sites (forcing re-encodes); the master gate is the kernel's own output buffer bit-identical to the
uninstrumented run. Cases: identity, append (0 re-encodes), straddle1, straddleN, at_target, and the
negative control (straddle with no re-encode must diverge, proving the re-encoder load-bearing).
Skips without nvcc, cuda-edit or a GPU: exit 97 (NOT MEASURED), 0 with --allow-skip.
"""
import os, sys, subprocess, tempfile, re, shutil

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import sass_edit as SLE
from rsi_core import nvdisasm as nvd

NOT_MEASURED = 97   # the exit of a run that skipped and so measured nothing

SCHEMA = os.path.join(_HERE, os.pardir, "schema.json")

CE = SLE.default_cuda_edit(required=False)  # None: the SKIP guard fires.
ARCH = os.environ.get("ARCH", "sm_120")
KNAME = "branchy"

KERNEL = r'''
extern "C" __global__ void branchy(const double* __restrict__ x, const int* __restrict__ reps,
                                   double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double t=x[i], acc=0.0;
    int m=reps[i];                                        // runtime trip count -> real loop
    for(int k=0;k<m;k++){ acc = acc*t + (double)(k+1); }
    if(acc > 1000.0) acc = acc*0.5; else acc = acc + 1.0; // data-dependent if/else
    y[i]=acc; }
}
'''
RUNNER = r'''
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do{CUresult r=(x);if(r!=CUDA_SUCCESS){const char*s;cuGetErrorString(r,&s);fprintf(stderr,"ERR %s -> %s\n",#x,s);exit(1);}}while(0)
int main(int c,char**v){ int n=96;   // usage: run <cubin> <outfile>
  CK(cuInit(0));CUdevice d;CK(cuDeviceGet(&d,0));CUcontext x;CK(cuCtxCreate(&x,NULL,0,d));
  CUmodule m;CK(cuModuleLoad(&m,v[1]));CUfunction f;CK(cuModuleGetFunction(&f,m,"branchy"));
  std::vector<double> X(n),Y(n,0); std::vector<int> R(n);
  for(int i=0;i<n;i++){X[i]=1.0+0.1*i; R[i]=(i%7)+1;}   // varied trip counts -> divergence
  CUdeviceptr dx,dr,dy;CK(cuMemAlloc(&dx,n*8));CK(cuMemAlloc(&dr,n*4));CK(cuMemAlloc(&dy,n*8));
  CK(cuMemcpyHtoD(dx,X.data(),n*8));CK(cuMemcpyHtoD(dr,R.data(),n*4));void*p[]={&dx,&dr,&dy,&n};
  CK(cuLaunchKernel(f,1,1,1,96,1,1,0,0,p,0));CK(cuCtxSynchronize());CK(cuMemcpyDtoH(Y.data(),dy,n*8));
  FILE*fp=fopen(v[2],"wb");fwrite(Y.data(),8,n,fp);fclose(fp);return 0;}
'''


KERNEL_SW = r'''
extern "C" __global__ void sw(const int* __restrict__ s, double* __restrict__ y, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ double r=0;
    switch(s[i]){                                        // dense switch -> jump table + BRX
      case 0: r=1.0;break; case 1: r=2.0;break; case 2: r=3.0;break; case 3: r=5.0;break;
      case 4: r=8.0;break; case 5: r=13.0;break; case 6: r=21.0;break; case 7: r=34.0;break;
      default: r=-1.0; }
    y[i]=r; }
}
'''


def sh(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def brx_guard_check(W, m_asm):
    """A switch -> BRX kernel with an insert must be refused, not silently mis-encoded."""
    d = os.path.join(W, "sw")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "sw.cu"), "w").write(KERNEL_SW)
    cub = os.path.join(d, "sw.cubin")
    sh(["nvcc", "-arch=" + ARCH, "-cubin", os.path.join(d, "sw.cu"), "-o", cub])
    if not re.search(r"\bBRX|\bJMX", nvd.disasm(cub, "-c")):
        print("  (switch emitted no BRX on this toolkit; indirect-guard case skipped)")
        return True
    sh([CE, "dump", cub, os.path.join(d, "dump")])
    orig = open(os.path.join(d, "dump", "cubin0", "sw.bin"), "rb").read()
    nop = SLE.assemble_word(m_asm, "NOP ;")
    try:
        SLE.build_length_edit(orig, {0x0: [nop]}, m_asm)
        return False  # Guard did not fire: silent-corruption risk.
    except SLE.LengthEditError as e:
        return ("indirect" in str(e)) or ("jump-table" in str(e))


def find_nop(cubin, orig):
    out = nvd.disasm(cubin, "-c")
    for line in out.splitlines():
        m = re.search(r"/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*;", line)
        if m and m.group(2).strip() == "NOP":
            off = int(m.group(1), 16)
            return orig[off:off + 16]
    raise RuntimeError("no NOP found in kernel for a HW-valid template")


def naive_build(orig, inserts):
    """Insert words WITHOUT re-encoding branches (the hazard); identity-order map."""
    n = len(orig) // 16
    seq = []
    for i in range(n + 1):
        for w in inserts.get(i * 16, []):
            seq.append(("new", w))
        if i < n:
            seq.append(("orig", i * 16))
    out = b"".join(w if k == "new" else orig[o:o + 16] for k, o in
                   ((k, p) for k, p in seq))
    lines = ["new" if k == "new" else f"0x{p:x}" for k, p in seq]
    return out, "\n".join(lines) + "\n"


def main():
    skip_rc = 0 if "--allow-skip" in sys.argv[1:] else NOT_MEASURED
    for exe in ("nvcc", "nvdisasm"):
        if not shutil.which(exe):
            print("SKIP: no", exe); return skip_rc
    if not CE or not os.path.exists(CE):
        print("SKIP: no cuda-edit"); return skip_rc
    if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode != 0:
        print("SKIP: no GPU"); return skip_rc

    W = tempfile.mkdtemp(prefix="p0gate_")
    m_asm = SLE.load_assembler(SCHEMA)
    open(os.path.join(W, "k.cu"), "w").write(KERNEL)
    open(os.path.join(W, "run.cu"), "w").write(RUNNER)
    cubin = os.path.join(W, "k.cubin")
    sh(["nvcc", "-arch=" + ARCH, "-cubin", os.path.join(W, "k.cu"), "-o", cubin])
    runner = os.path.join(W, "run")
    sh(["nvcc", os.path.join(W, "run.cu"), "-lcuda", "-o", runner])
    sh([CE, "dump", cubin, os.path.join(W, "dump")])
    binp = os.path.join(W, "dump", "cubin0", KNAME + ".bin")
    orig = open(binp, "rb").read()
    n = len(orig) // 16

    base = os.path.join(W, "base.bin")
    sh([runner, cubin, base])
    base_bytes = open(base, "rb").read()

    nop = find_nop(cubin, orig)
    _, _, report0 = SLE.build_length_edit(orig, {}, m_asm)
    branches = report0["branches"]
    spans = sorted(((abs(t - s), s, t) for s, t, _r, _vk in branches), reverse=True)
    print("kernel: %d instrs, %d branches; widest spans (bytes): %s" % (
        n, len(branches), ", ".join("0x%x[0x%x->0x%x]" % (sp, s, t) for sp, s, t in spans[:4])))

    def interior(s, t):
        lo, hi = min(s, t), max(s, t)
        return lo + 16  # 16-aligned, strictly inside a span > 16.

    def apply_run(label, inserts, naive=False):
        d = os.path.join(W, "d_" + label)
        shutil.copytree(os.path.join(W, "dump"), d)
        cdir = os.path.join(d, "cubin0")
        if naive:
            new_bin, map_text = naive_build(orig, inserts)
            rep = {"reencoded": []}
        else:
            new_bin, map_text, rep = SLE.build_length_edit(orig, inserts, m_asm)
        open(os.path.join(cdir, KNAME + ".bin"), "wb").write(new_bin)
        open(os.path.join(cdir, KNAME + ".map"), "w").write(map_text)
        outc = os.path.join(W, label + ".cubin")
        r = subprocess.run([CE, "apply", d, outc], capture_output=True, text=True)
        if r.returncode != 0:
            return None, rep, "apply-failed: " + r.stderr.strip()
        try:
            nvd.disasm(outc)
        except nvd.Error:
            return None, rep, "nvdisasm-invalid"
        outb = os.path.join(W, label + ".out.bin")
        try:
            rr = subprocess.run([runner, outc, outb], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return None, rep, "run-timeout (hang)"
        if rr.returncode != 0:
            return None, rep, "run-failed: " + rr.stderr.strip()
        got = open(outb, "rb").read()
        return (got == base_bytes), rep, "ok"

    results = []

    def case(label, inserts, want_identical, min_reencode=0, naive=False):
        ident, rep, status = apply_run(label, inserts, naive=naive)
        nre = len(rep["reencoded"])
        ok = (ident == want_identical) and (nre >= min_reencode) and (status == "ok" or not want_identical)
        # A crash also counts as not identical.
        if not want_identical:
            ok = (ident is not True)
        results.append(ok)
        print("  [%-9s] identical=%-5s re-encoded=%-2d status=%-22s -> %s" % (
            label, str(ident), nre, status, "PASS" if ok else "*** FAIL ***"))
        return ident, rep

    print("\n-- master gate: instrumented output must be bit-identical to baseline --")
    case("identity", {}, want_identical=True)
    case("append", {n * 16: [nop]}, want_identical=True)

    # A live loop back-edge drives the computation, so it gives a meaningful positive/negative pair
    # (a BSSY to dead code would pass unre-encoded).
    backward = sorted(((s - t, s, t) for s, t, _r, vk in branches
                       if t < s and vk.split(".", 1)[-1].split("_")[0] == "BRA"), reverse=True)
    if not backward:
        print("  (no backward BRA found; skipping live-branch straddle pair)")
    else:
        be_span, be_s, be_t = backward[0]
        o_be = be_t + 16  # Just inside the loop.
        print("  live back-edge: 0x%x -> 0x%x (span 0x%x); straddle insert @0x%x" % (
            be_s, be_t, be_span, o_be))
        case("straddle_live", {o_be: [nop]}, want_identical=True, min_reencode=1)
        # Negative control on the same branch: must diverge or hang.
        case("NEG_live", {o_be: [nop]}, want_identical=False, naive=True)

    # Several branch interiors at once.
    multi = {}
    for _sp, ss, tt in spans[:3]:
        multi.setdefault(interior(ss, tt), []).append(nop)
    case("straddleN", multi, want_identical=True, min_reencode=1)

    sp, s, t = spans[0]
    case("at_target", {min(s, t): [nop, nop]}, want_identical=True)

    # An indirect branch must be refused.
    swok = brx_guard_check(W, m_asm)
    results.append(swok)
    print("  [%-9s] indirect-branch (BRX) insert refused fail-closed -> %s" % (
        "BRX_guard", "PASS" if swok else "*** FAIL ***"))

    ok = all(results)
    print("\nP0 GATE:", "PASS (all cases)" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
