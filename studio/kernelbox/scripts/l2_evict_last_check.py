#!/usr/bin/env python3
"""Silicon check of the worker's cold L2 prep against evict_last lines.

A read with evict_last loads is timed from full-clean and full-dirty beside the same read with
plain loads, warmups marking the buffer. A fixed worker's prep evicts the lines, so both read cold;
before the fix, at 16 MiB on the RTX PRO 6000 the kept read took 4.96/6.46 us against 15.20/22.72
us plain. Controls: the kept read must hit L2 under the warm start, and at 64 MiB (too big to keep)
both reads must time alike (0.85x-1.18x). FIXED also needs the sweep's lines demoted (a warm 112
MiB plain read at most 0.5x its full-clean time) and every result echoing ``l2_prep`` 2.

    PYTHONPATH=core:studio/kernelbox/python:studio/kerneltools/python KBOX_MCP_BOUNDARY=modal \\
        python studio/kernelbox/scripts/l2_evict_last_check.py [--arch sm_120a] [--gpu-type RTX-PRO-6000]

Exit 0 = fixed, 1 = the old behaviour, 2 = anything else."""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile

SRC = r"""
__device__ __forceinline__ uint4 ld_keep(const uint4* p, unsigned long long pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(__cvta_generic_to_global(p)), "l"(pol));
    return v;
}
template <bool KEEP>
__device__ void read_all(const uint4* in, unsigned* out, long long n16) {
    unsigned long long pol = 0;
    if (KEEP) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    long long stride = (long long)gridDim.x * blockDim.x;
    unsigned x = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
        uint4 v = KEEP ? ld_keep(in + i, pol) : in[i];
        x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (x == 0x9E3779B9u) out[threadIdx.x] = x;
}
extern "C" __global__ void read_keep(const uint4* in, unsigned* out, long long n16) {
    read_all<true>(in, out, n16);
}
extern "C" __global__ void read_plain(const uint4* in, unsigned* out, long long n16) {
    read_all<false>(in, out, n16);
}
"""

SIZES_MIB = (16, 24)  # 8 MiB is too fast cold for a clear ratio
CONTROL_MIB = 64  # cold on any worker
DEMOTE_MIB = 112  # demote check
# fixed: kept >= COLD_FRAC x plain; old: kept < WARM_FRAC x plain
COLD_FRAC, WARM_FRAC = 0.85, 0.6


def build(arch: str, nvcc: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="kbox_l2_evict_check_") as d:
        cu, out = os.path.join(d, "k.cu"), os.path.join(d, "k.cubin")
        with open(cu, "w") as f:
            f.write(SRC)
        subprocess.run([nvcc, "-cubin", f"-arch={arch}", "-O3", "-o", out, cu],
                       check=True)
        with open(out, "rb") as f:
            return f.read()


def item(cubin: bytes, func: str, mib: int, l2_start: str) -> dict:
    n16 = mib * (1 << 20) // 16
    grid = min(-(-n16 // 256), 188 * 8)
    return {
        "cubins": [base64.b64encode(cubin).decode()], "func_names": [func], "n": 1,
        "plan": {"steps": [{"kernel": 0, "grid": [grid, 1, 1], "block": [256, 1, 1],
                            "clear_outputs": False,
                            "params": [{"ptr": "output", "idx": 0},
                                       {"ptr": "output", "idx": 1},
                                       {"scalar": "int64", "value": n16}]}]},
        "outputs": [{"spec": f"int32;n={n16 * 4}", "seed": {"fill": "zeros"},
                     "return": {"mode": "none"}},
                    {"spec": "int32;n=256", "seed": {"fill": "zeros"},
                     "return": {"mode": "none"}}],
        "eval_timeout_s": 10.0,
        "benchmark": {"benchtime": 0.2, "warmup": 10, "l2_start": l2_start},
    }


def prep_echo_ok(results) -> bool:
    """Every result echoes l2_prep as the number L2_PREP."""
    from rsi_core.l2_policy import L2_PREP
    preps = [((r or {}).get("benchmark") or {}).get("l2_prep") for r in results or ()]
    return bool(preps) and all(type(p) is int and p == L2_PREP for p in preps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", default="sm_120a")
    from rsi_core import toolkit
    ap.add_argument("--nvcc", default=f"{toolkit.ROOT}/bin/nvcc")
    ap.add_argument("--json", help="also write the raw results here")
    ap.add_argument("--gpu-type", help="the server's gpu_type (default: its own)")
    a = ap.parse_args()
    from rsi_core import mcp
    cubin = build(a.arch, a.nvcc)
    cases = [(f, mib, l2) for mib in SIZES_MIB for l2 in ("full-clean", "full-dirty")
             for f in ("read_plain", "read_keep")]
    cases += [("read_keep", mib, "warm") for mib in SIZES_MIB]
    cases += [(f, CONTROL_MIB, "full-clean") for f in ("read_plain", "read_keep")]
    cases += [("read_plain", DEMOTE_MIB, l2) for l2 in ("full-clean", "warm")]
    items = [item(cubin, f, mib, l2) for f, mib, l2 in cases]
    env = mcp.call("run_cubin_batch", {"items": items, "priority": "background",
                                       **({"gpu_type": a.gpu_type} if a.gpu_type else {})})
    res = env.get("results") if isinstance(env, dict) else None
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"cases": cases, "results": res}, f, indent=1, default=str)
    if not isinstance(res, list) or len(res) != len(items):
        print("no results:", json.dumps(env, default=str)[:2000])
        return 2
    us = {}
    for (f, mib, l2), r in zip(cases, res):
        b = (r or {}).get("benchmark") or {}
        if not (r or {}).get("ok") or b.get("l2_start") != l2 \
                or not isinstance(b.get("median_ms"), (int, float)):
            print(f"{f} {mib} MiB {l2}: no benchmark or no l2_start echo "
                  f"(error {str((r or {}).get('error'))[:300]})")
            return 2
        us[f, mib, l2] = b["median_ms"] * 1e3
    gpu = (res[0].get("gpu") or {}).get("device_name")
    print(f"GPU: {gpu}")
    from rsi_core.l2_policy import L2_PREP
    echoed = sorted({repr(((r or {}).get("benchmark") or {}).get("l2_prep")) for r in res})
    print(f"l2_prep echoed: {', '.join(echoed)} (this checkout's prep: {L2_PREP})")
    cp, ck = us["read_plain", CONTROL_MIB, "full-clean"], us["read_keep", CONTROL_MIB, "full-clean"]
    print(f"{CONTROL_MIB:3d} MiB full-clean  plain {cp:7.2f} us  evict_last {ck:7.2f} us"
          f"  ({ck / cp:4.2f}x)  same-kernel control")
    if not COLD_FRAC <= ck / cp <= 1 / COLD_FRAC:
        print("verdict: UNEXPECTED (the kept and plain reads differ where L2 cannot "
              "keep either: the kernels differ cold, so their ratio at the smaller "
              "sizes proves nothing)")
        return 2
    verdicts = []
    for mib in SIZES_MIB:
        warm = us["read_keep", mib, "warm"]
        for l2 in ("full-clean", "full-dirty"):
            plain, keep = us["read_plain", mib, l2], us["read_keep", mib, l2]
            ratio = keep / plain
            # A hit: well under the cold time, or as fast as the warm read.
            v = ("cold" if ratio >= COLD_FRAC else
                 "L2 HIT" if ratio < WARM_FRAC or keep <= 1.3 * warm else "partial")
            if warm >= WARM_FRAC * plain:
                v = "no control"  # the warm kept read missed L2 too
            verdicts.append(v)
            print(f"{mib:3d} MiB {l2:10s}  plain {plain:7.2f} us  evict_last {keep:7.2f} us"
                  f"  ({ratio:4.2f}x)  warm evict_last {warm:6.2f} us  -> {v}")
    dc, dw = us["read_plain", DEMOTE_MIB, "full-clean"], us["read_plain", DEMOTE_MIB, "warm"]
    demoted = dw <= 0.5 * dc
    print(f"{DEMOTE_MIB:3d} MiB plain  full-clean {dc:7.2f} us  warm {dw:7.2f} us  -> "
          + ("fits L2 when warm" if demoted else "warm read NOT resident: the prep's "
             "lines hold L2 (the demote pass?)"))
    if all(v == "cold" for v in verdicts) and demoted:
        if not prep_echo_ok(res):
            print(f"verdict: UNEXPECTED (the prep is fixed, but the results echo "
                  f"l2_prep {', '.join(echoed)}, not {L2_PREP})")
            return 2
        print("verdict: FIXED (the cold prep evicts evict_last lines)")
        return 0
    if all(v == "L2 HIT" for v in verdicts):
        print("verdict: OLD (evict_last lines survive the cold prep)")
        return 1
    print("verdict: UNEXPECTED")
    return 2


if __name__ == "__main__":
    sys.exit(main())
