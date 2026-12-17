#!/usr/bin/env python
"""kbox_numscope.py — local deep accuracy analysis of an op vs true math.

The "LLM equivalent of an h5 diff" for numerics: compute an op in a working
dtype (f32/bf16/f16) and compare it, element-by-element, against a float64
reference across a broad input spectrum — then print numscope's compact ULP
report (per-regime percentiles, the dtype precision floor, and whether the
error is dtype-inherent vs a GENUINE defect). Runs locally on CPU/torch — no
GPU, no MCP — so it's the right tool for designing/triaging a kernel's MATH
before validating the CUDA implementation on a GPU (run_cubin through the
KernelBox MCP).

Use a GPU run to confirm the CUDA kernel matches the math; use this to
understand where the math itself loses precision and why.

Usage:
  .venv/bin/python scripts/kbox_numscope.py gelu
  .venv/bin/python scripts/kbox_numscope.py softplus --dtype bf16
  .venv/bin/python scripts/kbox_numscope.py --list
"""
from __future__ import annotations

import argparse
import sys

from _repo_paths import STUDIO_ROOT

if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

# op -> (torch callable, (lo, hi) domain); the float64 reference is the same op in double.
_OPS = {}


def _register():
    import torch
    import torch.nn.functional as F
    g = {
        "gelu": (F.gelu, (-8, 8)),
        "silu": (F.silu, (-12, 12)),
        "sigmoid": (torch.sigmoid, (-20, 20)),
        "tanh": (torch.tanh, (-8, 8)),
        "softplus": (F.softplus, (-20, 30)),
        "mish": (F.mish, (-12, 12)),
        "exp": (torch.exp, (-10, 10)),
        "expm1": (torch.expm1, (-5, 5)),
        "log": (torch.log, (1e-6, 50)),
        "log1p": (torch.log1p, (-0.9, 50)),
        "sin": (torch.sin, (-20, 20)),
        "cos": (torch.cos, (-20, 20)),
        "sqrt": (torch.sqrt, (0, 50)),
        "rsqrt": (torch.rsqrt, (1e-4, 50)),
        "erf": (torch.erf, (-4, 4)),
    }
    _OPS.update(g)


_DTYPES = {"f32": "float32", "float32": "float32",
           "bf16": "bfloat16", "bfloat16": "bfloat16",
           "f16": "float16", "float16": "float16"}


def _sample(lo, hi, n=8000):
    import torch
    # Uniform, a dense band near zero (where sign crossings show), and the endpoints.
    g = torch.Generator().manual_seed(0)
    bulk = torch.rand(n - 600, generator=g, dtype=torch.float64) * (hi - lo) + lo
    near0 = (torch.rand(500, generator=g, dtype=torch.float64) * 2 - 1) * 1e-2
    near0 = near0[(near0 >= lo) & (near0 <= hi)]
    ends = torch.tensor([lo, hi, 0.0], dtype=torch.float64)
    ends = ends[(ends >= lo) & (ends <= hi)]
    return torch.cat([bulk, near0, ends])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("op", nargs="?")
    ap.add_argument("--dtype", default="f32")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("-n", type=int, default=8000, help="sample count")
    args = ap.parse_args(argv)

    import torch
    import numscope
    _register()
    if args.list or not args.op:
        print("ops:", ", ".join(sorted(_OPS)))
        return
    if args.op not in _OPS:
        raise SystemExit(f"unknown op {args.op!r}; known: {', '.join(sorted(_OPS))}")
    dt = _DTYPES.get(args.dtype)
    if dt is None:
        raise SystemExit(f"--dtype must be one of {sorted(set(_DTYPES))}")

    fn, (lo, hi) = _OPS[args.op]
    x = _sample(lo, hi, args.n)
    wdt = getattr(torch, dt)
    candidate = fn(x.to(wdt)).to(torch.float64).numpy()
    truth = fn(x).numpy()
    rep = numscope.profile_arrays(candidate, truth, dt,
                                  op=f"{args.op}_{args.dtype}", inputs=x.numpy())
    print(rep.render())


if __name__ == "__main__":
    main()
