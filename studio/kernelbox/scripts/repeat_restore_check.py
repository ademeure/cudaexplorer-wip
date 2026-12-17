#!/usr/bin/env python3
"""Silicon check of run_cubin's repeat restore.

One kernel strays once: repeat run 2 writes one word into output 1, which nothing else touches. A
fixed server restores every output before every run, so that is one unstable and one wrong run;
before the fix only outputs the first run wrote were restored, and every run from 2 on counted. The
launch counter is a module __device__ variable, so each check builds with a fresh nonce.

    PYTHONPATH=core:studio/kernelbox/python:studio/kerneltools/python KBOX_MCP_BOUNDARY=modal \
        python studio/kernelbox/scripts/repeat_restore_check.py [--arch sm_120a] [--gpu-type RTX-PRO-6000]

Exit 0 = fixed, 1 = old behaviour, 2 = other."""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import subprocess
import sys
import tempfile

RUNS = 6
STRAY_RUN = 2

# A mutable, initialised global the kernel reads, so builds differ; never 0, so
# the guarded store never runs.
SRC = r"""
__device__ unsigned g_launch;
__device__ unsigned g_nonce = NONCE;
extern "C" __global__ void stray(float* out0, float* out1) {
    if (threadIdx.x < 4) out0[threadIdx.x] = 42.0f;
    if (threadIdx.x == 0 && g_nonce == 0u) out1[3] = 1.0f;
    if (threadIdx.x == 0 && atomicAdd(&g_launch, 1u) == STRAY_RUN) out1[2] = 5.0f;
}
extern "C" __global__ void clean(float* out0, float* out1) {
    if (threadIdx.x < 4) out0[threadIdx.x] = 42.0f;
    if (threadIdx.x == 0 && g_nonce == 0u) out1[3] = 1.0f;
}
"""


def build(arch: str, nvcc: str) -> bytes:
    nonce = secrets.randbits(31) | 1
    with tempfile.TemporaryDirectory(prefix="kbox_repeat_restore_check_") as d:
        cu, out = os.path.join(d, "k.cu"), os.path.join(d, "k.cubin")
        with open(cu, "w") as f:
            f.write(SRC)
        subprocess.run([nvcc, "-cubin", f"-arch={arch}", f"-DNONCE={nonce}u",
                        f"-DSTRAY_RUN={STRAY_RUN}u", "-o", out, cu], check=True)
        with open(out, "rb") as f:
            return f.read()


def item(cubin: bytes, func: str, repeat: dict) -> dict:
    return {
        "cubins": [base64.b64encode(cubin).decode()], "func_names": [func], "n": 4,
        "plan": {"steps": [{"kernel": 0, "grid": [1, 1, 1], "block": [32, 1, 1],
                            "clear_outputs": False,
                            "params": [{"ptr": "output", "idx": 0},
                                       {"ptr": "output", "idx": 1}]}]},
        "outputs": [{"spec": "float32;n=4", "seed": {"fill": "zeros"}},
                    {"spec": "float32;n=4", "seed": {"fill": "zeros"}}],
        "eval_timeout_s": 60.0,
        "repeat": repeat,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", default="sm_120a")
    from rsi_core import toolkit
    ap.add_argument("--nvcc", default=f"{toolkit.ROOT}/bin/nvcc")
    ap.add_argument("--json", help="also write the raw results here")
    ap.add_argument("--gpu-type", help="the server's gpu_type (default: its own)")
    a = ap.parse_args()
    from rsi_core import mcp
    caps = (mcp.call("server_status", {}) or {}).get("capabilities") or {}
    # Two modules, so the reference and stray items never share a counter.
    clean_cubin, stray_cubin = build(a.arch, a.nvcc), build(a.arch, a.nvcc)
    items = [item(clean_cubin, "clean", {"runs": 2, "outputs": [0, 1]}),
             item(stray_cubin, "stray", {"runs": RUNS, "outputs": [0, 1],
                                         "reference": {"item": 0}, "digests": True})]
    env = mcp.call("run_cubin_batch", {"items": items, "session": True, "priority": "background",
                                       **({"gpu_type": a.gpu_type} if a.gpu_type else {})})
    res = env.get("results") if isinstance(env, dict) else None
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"capabilities": caps, "results": res}, f, indent=1)
    if not isinstance(res, list) or len(res) != 2 or "repeat" not in (res[1] or {}):
        print("no repeat result:", json.dumps(env)[:2000])
        return 2
    rep = res[1]["repeat"]
    keys = ("runs", "restored_outputs", "unstable_runs", "first_unstable_run",
            "wrong_runs", "wrong_words", "first_wrong_run", "wrong_words_runs")
    print("capability run_cubin_repeat_restore_all:",
          caps.get("run_cubin_repeat_restore_all"))
    print("reference item:", {k: res[0]["repeat"].get(k) for k in ("stable", "restored_outputs")})
    print("stray item:", json.dumps({k: rep.get(k) for k in keys}))
    fixed = (rep.get("restored_outputs") == [0, 1]
             and rep.get("unstable_runs") == {"0": 0, "1": 1}
             and rep.get("wrong_runs") == {"0": 0, "1": 1}
             and rep.get("first_wrong_run") == STRAY_RUN
             and res[0]["repeat"].get("stable") is True)
    old = (rep.get("restored_outputs") == [0]
           and rep.get("wrong_runs") == {"0": 0, "1": RUNS - STRAY_RUN})
    print("verdict:", "FIXED (one stray run counts once)" if fixed else
          "OLD (the stray word stayed for every later run)" if old else "UNEXPECTED")
    return 0 if fixed else 1 if old else 2


if __name__ == "__main__":
    sys.exit(main())
