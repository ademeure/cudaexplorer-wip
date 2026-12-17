#!/usr/bin/env python3
"""GELU approximation lab — one op, several implementations, one report.

Four GELU kernels with different accuracy/speed trade-offs, authored against one seeded input and
the exact-erf torch reference, rendered into one HTML report (``kernelbox.report``) with
error-vs-input curves (tanh's ~4.7e-4 bump near |x|=2), ULP histograms and worst offenders:
``erf_exact`` (scalar erff), ``tanh_scalar`` (llm.c gelu_forward), ``tanh_x4`` (float4 loads,
exp2-identity tanh) and ``registry_c`` (the aten registry's C kernel, erf branch). No GPU: each
candidate is a host simulation (``host-sim:*``), faithful in shape but not at the ulp level.

    studio/kernelbox/.venv/bin/python studio/kernelbox/examples/authoring/gelu_lab.py
"""
from __future__ import annotations

import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_DIR = os.path.join(HERE, "kernels")
SEED = 20260720
# 1e6, not 2^20: deployed workers may still enforce the old decimal cap.
N_DEFAULT = 1_000_000


def _read(name: str) -> str:
    with open(os.path.join(KERNEL_DIR, name), "r", encoding="utf-8") as f:
        return f.read()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def entry(src: str) -> str:
    m = re.search(r"__global__\s+void\s+([A-Za-z_]\w*)", src)
    if not m:
        raise ValueError("no __global__ entry found in kernel source")
    return m.group(1)


def host_erf(t):
    import torch.nn.functional as F
    return F.gelu(t.x)  # exact erf GELU


def _host_tanh(t):
    import torch.nn.functional as F
    return F.gelu(t.x, approximate="tanh")   # llm.c-style approximation


def _host_tanh_exp2(t):
    # As gelu_tanh_x4.cu: tanh(u) = 1 - 2/(exp2(2u*log2e)+1).
    import torch
    v = t.x.to(torch.float32)
    u = 0.7978845608028654 * (v + 0.044715 * v * v * v)
    e = torch.exp2(u * 2.8853900817779268)
    return 0.5 * v * (1.0 + (1.0 - 2.0 / (e + 1.0)))


def _registry_gelu_source():
    """The aten registry's C gelu kernel (erf/tanh runtime switch), or None."""
    try:
        from kernelbox.ref_kernels import registry as _reg
        src = (_reg.OPS.get("gelu") or {}).get("kernel")
        if isinstance(src, str) and "__global__" in src:
            return src
    except Exception as ex:                            # torch missing, etc.
        print(f"  (registry variant skipped: {type(ex).__name__}: {ex})")
    return None


def variants(n: int) -> list[dict]:
    """Variant descriptors; ``params`` binds kernels off the default
    [*inputs, *outputs, n] layout."""
    out = [
        dict(key="erf_exact", src=_read("gelu_erf.cu"),
             grid=[_cdiv(n, 256), 1, 1], block=[256, 1, 1],
             host=host_erf, host_label="host-sim:F.gelu(exact)",
             atol=1e-5, rtol=1e-5,
             notes="exact erf GELU — reference-grade (couple of ulp)"),
        dict(key="tanh_scalar", src=_read("gelu.cu"),
             grid=[_cdiv(n, 256), 1, 1], block=[256, 1, 1],
             host=_host_tanh, host_label="host-sim:F.gelu(tanh)",
             atol=5e-3, rtol=5e-3,
             notes="llm.c-style tanh approximation, scalar"),
        dict(key="tanh_x4", src=_read("gelu_tanh_x4.cu"),
             grid=[_cdiv(n, 4 * 256), 1, 1], block=[256, 1, 1],
             host=_host_tanh_exp2, host_label="host-sim:exp2-tanh(f32)",
             atol=5e-3, rtol=5e-3,
             notes="float4 LDG.128, 4 elems/thread, exp2-identity tanh"),
    ]
    rsrc = _registry_gelu_source()
    if rsrc:
        out.append(dict(
            key="registry_c", src=rsrc,
            grid=[_cdiv(n, 256), 1, 1], block=[256, 1, 1],
            host=host_erf, host_label="host-sim:F.gelu(exact)",
            atol=1e-5, rtol=1e-5,
            params=["in0", "out0",
                    {"scalar": "uint32", "value": 0},      # GELU_APPROXIMATE
                    {"scalar": "uint32", "value": int(n)}],
            notes="aten registry C kernel (kernelbox.ref_kernels.registry "
                  "'gelu'), GELU_APPROXIMATE=0 → erf branch"))
    return out


def author_cpu(out_dir: str, n: int) -> list[str]:
    import kernelbox as kbox
    paths = []
    for v in variants(n):
        path = os.path.join(out_dir, f"gelu_{v['key']}.h5")
        summ = kbox.author_case(
            path, kernel_source=v["src"], func_name=entry(v["src"]),
            inputs=[kbox.input_spec("f32", [n], name="x",
                                    distribution="uniform", low=-6.0,
                                    high=6.0)],
            reference=host_erf,               # expected = exact erf GELU
            candidate=v["host"], candidate_label=v["host_label"],
            grid=v["grid"], block=v["block"], seed=SEED,
            atol=v["atol"], rtol=v["rtol"], params=v.get("params"),
            notes=v["notes"])
        print(f"  {os.path.relpath(summ['path'], out_dir)}  "
              f"(got: {v['host_label']})")
        paths.append(summ["path"])
    return paths


def main(out_dir: str | None = None, n: int | None = None) -> dict:
    from kernelbox.report import report_html
    if n is None:
        n = N_DEFAULT
    out_dir = os.path.abspath(out_dir or os.path.join(HERE, "data",
                                                      "gelu_lab"))
    os.makedirs(out_dir, exist_ok=True)
    print(f"gelu lab -> {out_dir}  (n={n}, seed={SEED})")
    print("expected = exact host GELU; got_* = host simulations")
    paths = author_cpu(out_dir, n)
    if not paths:
        raise SystemExit("no variant produced a case file")
    report = report_html(
        paths, out=os.path.join(out_dir, "gelu_lab_report.html"),
        title="GELU approximation lab")
    print(f"report: {report}")
    return {"paths": paths, "report": report}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="output dir (default data/gelu_lab)")
    ap.add_argument("--n", type=int, default=None,
                    help=f"elements (default: {N_DEFAULT})")
    a = ap.parse_args()
    main(a.out, a.n)
