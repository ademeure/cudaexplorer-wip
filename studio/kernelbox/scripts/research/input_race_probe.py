#!/usr/bin/env python3
"""Silicon positive control: does a worker kernel read inputs before the
parent's copy lands? (docs/INTERNALS.md, "Two processes")

cuMemcpyDtoD returns before the bytes land, and the kernel runs in another process. A plan of N
per-step dispatches re-copies large fillers then a small probe input each step; each step plants a
marker in the probe's last word and keeps re-planting it, so a step that starts on the marker read
the arena before its refresh landed.

    python scripts/research/input_race_probe.py build --gib 8 6 4 > req.json
    # send req.json as the arguments of run_cubin_batch (KernelBox MCP)
    python scripts/research/input_race_probe.py read res.json --gib 8 6 4

B300, 2026-09-26, before the fix: 8 GiB 24/24 stale, 6 GiB and below 0/45; with
vmm.wait_null_stream every size reads 0. ``read`` exits 1 on any stale step. ``build`` needs
nvcc ($NVCC, PATH, /usr/local/cuda/bin)."""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

MARK = 0xDEADBEEF
PROBE_WORDS = 1024
REC = 8  # u32 words per step record

KERNEL = r"""
#include <stdint.h>
__device__ __forceinline__ uint64_t gtime() {
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t ld_cv(const uint32_t* p) {
    uint32_t v; asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_cg(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
extern "C" __global__ void detect(uint32_t* probe, uint32_t* out, uint64_t spin_ns,
                                  uint32_t n, uint32_t step, uint32_t marker) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t* p = probe + (n - 1);
    uint64_t t0 = gtime();
    uint32_t v0 = ld_cv(p);
    st_cg(p, marker);
    uint32_t ow = 0; uint64_t first = 0, t = t0;
    while ((t = gtime()) - t0 < spin_ns) {
        if (ld_cv(p) != marker) { if (!ow) first = t - t0; ow++; st_cg(p, marker); }
    }
    uint32_t* r = out + step * 8;
    r[0] = v0; r[1] = ow; r[2] = (uint32_t)first; r[3] = (uint32_t)(t - t0);
    r[4] = ld_cv(p); r[5] = 0xC0FFEE00u | step; r[6] = (uint32_t)(t0 >> 10); r[7] = 0;
}
"""


def _nvcc():
    return (os.environ.get("NVCC") or shutil.which("nvcc")
            or "/usr/local/cuda/bin/nvcc")


def _fillers(gib):
    """int32 filler shapes totalling ``gib`` GiB, at most 2 GiB each (the per-input cap)."""
    left, shapes = gib, []
    while left > 0:
        g = min(2, left)
        shapes.append([int(256 * g), 1048576])
        left -= g
    return shapes


def build(args):
    with tempfile.TemporaryDirectory(prefix="kbox_input_race_probe_") as d:
        src, cub = os.path.join(d, "detect.cu"), os.path.join(d, "detect.cubin")
        with open(src, "w") as f:
            f.write(KERNEL)
        subprocess.run([_nvcc(), "-cubin", f"-arch={args.arch}", "-O3", "-o", cub, src],
                       check=True)
        with open(cub, "rb") as f:
            cubin = base64.b64encode(f.read()).decode()
    items = []
    for gib in args.gib:
        fill = _fillers(gib)
        spin_ns = int(max(4.0, 2.0 * gib) * 1e6)
        steps = [{"kernel": 0, "grid": [1, 1, 1], "block": [32, 1, 1],
                  "params": [{"ptr": "input", "idx": len(fill)},
                             {"ptr": "output", "idx": 0},
                             {"scalar": "uint64", "value": spin_ns},
                             {"scalar": "uint32", "value": PROBE_WORDS},
                             {"scalar": "uint32", "value": k},
                             {"scalar": "uint32", "value": MARK}]}
                 for k in range(args.steps)]
        inputs = [{"dtype": "int32", "shape": s, "distribution": "zeros"} for s in fill]
        inputs.append({"dtype": "int32", "shape": [PROBE_WORDS], "distribution": "ones"})
        items.append({"cubins": [cubin], "func_names": ["detect"],
                      "plan": {"steps": steps}, "per_step_dispatch": True,
                      "inputs": inputs,
                      "outputs": [{"spec": f"int32;n={args.steps * REC}"}]})
    json.dump({"items": items, "gpu_type": args.gpu_type}, sys.stdout)


def read(args):
    with open(args.result) as f:
        results = json.load(f)["results"]
    labels = [f"{g} GiB" for g in args.gib] if args.gib else []
    any_stale = False
    for i, r in enumerate(results):
        label = labels[i] if i < len(labels) else f"item {i}"
        if not r.get("ok"):
            print(f"{label}: ERROR {r.get('error')}")
            any_stale = True       # no verdict is not a pass
            continue
        raw = zlib.decompress(base64.b64decode(r["outputs"][0]["data"]))
        w = struct.unpack(f"<{len(raw) // 4}I", raw)
        n = len(w) // REC
        stale = sum(w[k * REC] == MARK for k in range(1, n))
        seen = [w[k * REC + 2] / 1e3 for k in range(n) if w[k * REC + 1]]
        tags_ok = all(w[k * REC + 5] == (0xC0FFEE00 | k) for k in range(n))
        gaps = sorted((w[k * REC + 6] - w[(k - 1) * REC + 6]) * 1024
                      - w[(k - 1) * REC + 3] for k in range(1, n))
        print(f"{label}: stale starts {stale}/{n - 1}; refresh seen after kernel "
              f"start in {len(seen)}/{n} steps"
              + (f" ({min(seen):.0f}-{max(seen):.0f} us)" if seen else "")
              + f"; median step gap {gaps[len(gaps) // 2] / 1e3:.0f} us"
              + ("" if tags_ok else "; RECORDS MISSING"))
        any_stale |= bool(stale) or not tags_ok
    return 1 if any_stale else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="print a run_cubin_batch request")
    b.add_argument("--gib", type=float, nargs="+", default=[8, 6, 4],
                   help="GiB of filler input copied ahead of the probe, one item each")
    b.add_argument("--steps", type=int, default=8)
    b.add_argument("--arch", default="sm_103a")
    b.add_argument("--gpu-type", default="B300")
    r = sub.add_parser("read", help="judge a run_cubin_batch result")
    r.add_argument("result")
    r.add_argument("--gib", type=float, nargs="*", help="the build's --gib, for labels")
    args = ap.parse_args()
    if args.cmd == "build":
        build(args)
        return 0
    return read(args)


if __name__ == "__main__":
    sys.exit(main())
