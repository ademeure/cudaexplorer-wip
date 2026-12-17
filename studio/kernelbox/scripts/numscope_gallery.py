#!/usr/bin/env python
"""Regenerate the numscope demo gallery: self-contained interactive HTML reports plus an
index.

    .venv/bin/python scripts/numscope_gallery.py [--out DIR]     (from studio/kernelbox)

Registry pages need KernelBox's reference registry (kernelbox.registry_ref, torch); the rest
are pure numpy. Sections: bf16 vs the fp32
aten reference, true bf16/fp32 accuracy vs an f64 golden, 2D error maps, binary (a,b)
heatmaps vs mpmath, unary ops vs golden, and cautionary bug demos.
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import numpy as np

from _repo_paths import STUDIO_ROOT

# numscope without an installed copy: studio/ holds the package
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import numscope as ns  # noqa: E402

F32 = np.float32


def _u(fn):
    """Wrap a numpy unary so it evaluates honestly in fp32 (ignoring overflow)."""
    def cand(xs):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return fn(xs.astype(F32)).astype(np.float64)
    return cand


def _b(fn):
    def cand(a, b):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return fn(a.astype(F32), b.astype(F32)).astype(np.float64)
    return cand


UNARY = {
    "exp": _u(np.exp), "log": _u(np.log), "tanh": _u(np.tanh), "erf":
    _u(lambda x: np.vectorize(__import__("math").erf)(x)),
    "expm1": _u(np.expm1), "log1p": _u(np.log1p),
}
BINARY = {
    "div": _b(lambda a, b: a / b), "pow": _b(np.power),
    "atan2": _b(np.arctan2), "hypot": _b(np.hypot),
}


def naive_log1p(xs):
    """log1p done the wrong way (log(1+x)) — catastrophic near 0."""
    with np.errstate(divide="ignore"):
        return np.log((1.0 + xs.astype(F32)).astype(F32)).astype(np.float64)


def naive_hypot(a, b):
    """hypot via sqrt(a^2+b^2) in fp32 — overflows when the true value fits."""
    a32, b32 = a.astype(F32), b.astype(F32)
    with np.errstate(over="ignore"):
        return np.sqrt((a32 * a32 + b32 * b32)).astype(np.float64)


def _mm_run(K, rng, M=64, N=64, dt="bfloat16"):
    """One M×N matmul at contraction length K: candidate in `dt`, truth in f64."""
    import torch
    g = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    A = torch.randn(M, K, generator=g)
    B = torch.randn(K, N, generator=g)
    cand = (A.to(getattr(torch, dt)) @ B.to(getattr(torch, dt))).float().numpy()
    truth = (A.double() @ B.double()).numpy()
    return cand, truth


def _sum_run(N, rng, batch=256, dt="bfloat16"):
    """A batch of length-N reductions: sum in `dt` vs an f64 sum."""
    import torch
    g = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    X = torch.randn(batch, N, generator=g)
    cand = X.to(getattr(torch, dt)).sum(dim=1).float().numpy()
    truth = X.double().sum(dim=1).numpy()
    return cand, truth


def _stat(rep) -> str:
    """A short worst-case ULP tag for the index, for any report kind."""
    try:
        if hasattr(rep, "worst_output"):                  # MultiOutputReport
            sub = rep.outputs[rep.worst_output()]
            sp = getattr(sub, "candidate", sub)           # AccuracyReport.candidate, else exact panel
        else:                                             # AccuracyReport / BinaryReport
            sp = getattr(rep, "candidate", None) or getattr(rep, "spec", None)
        p99 = sp.ulp_percentiles((99,))["p99"]
        mx = sp.ulp_stats()["max"]
        return f"p99 {p99:.3g} / max {mx:.3g} ULP"
    except Exception:
        return ""


def build(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    sections: list[tuple[str, str, list[tuple[str, str, str]]]] = []

    def add(group_key, title, fname, rep, blurb="", **save_kw):
        path = out / fname
        ns.save_html(rep, path, **save_kw)
        for g in sections:
            if g[0] == group_key:
                g[2].append((fname, blurb, _stat(rep)))
                return
        sections.append((group_key, title, [(fname, blurb, _stat(rep))]))

    reg_ok = True
    try:
        from kernelbox.registry_ref import from_registry, list_registry_ops
        have = set(list_registry_ops())
    except Exception as e:  # pragma: no cover
        print(f"  [skip registry pages: {e}]")
        reg_ok = False

    if reg_ok:
        bf16_vs_f32 = ["exp", "gelu", "tanh", "sigmoid", "silu", "_softmax",
                       "_log_softmax", "sum", "mean", "var", "rsqrt", "reciprocal",
                       "mm", "native_layer_norm", "_fused_rms_norm"]
        for op in bf16_vs_f32:
            if op not in have:
                continue
            try:
                rep = from_registry(op, candidate_dtype="bfloat16",
                                    reference_dtype="float32", seeds=4)
                add("bf16f32", "bf16 vs torch fp32 aten — practical correctness",
                    f"reg_{op}_bf16_vs_fp32aten.html", rep,
                    f"{op}: bf16 vs fp32 aten")
            except Exception as e:
                print(f"  [skip {op} bf16/fp32: {type(e).__name__}: {e}]")

        for dt, key, title in [("bfloat16", "bf16f64", "true bf16 accuracy (vs f64 golden)"),
                               ("float32", "f32f64", "true fp32 accuracy (vs f64 golden)")]:
            for op in ["exp", "log", "sin", "gelu", "sum", "mm", "_fused_rms_norm"]:
                if op not in have:
                    continue
                try:
                    rep = from_registry(op, candidate_dtype=dt, reference_dtype="float64",
                                        seeds=4 if op in ("exp", "log", "sin", "gelu") else 2)
                    add(key, title, f"reg_{op}_{dt}_vs_f64.html", rep, f"{op}: {dt} vs f64")
                except Exception as e:
                    print(f"  [skip {op} {dt}/f64: {type(e).__name__}: {e}]")

        # Multi-dim ops with a spatial/element-wise 2D map (a
        # single matmul's map is noise; its story is the K-sweep).
        for op in ["native_layer_norm", "_fused_rms_norm", "_softmax", "add", "mul", "div"]:
            if op not in have:
                continue
            try:
                rep = from_registry(op, candidate_dtype="bfloat16", reference_dtype="float32")
                add("maps2d", "2D error maps — spatial & element-wise",
                    f"map_{op}_bf16.html", rep,
                    f"{op}: 2D map (pos dims / inputs)")
            except Exception as e:
                print(f"  [skip {op} 2D map: {type(e).__name__}: {e}]")

    try:
        import torch  # noqa: F401
        sweep_title = "reduction-size sweeps — how error scales with K / N"
        pow2 = lambda lo, hi: [1 << e for e in range(lo, hi + 1)]
        rep = ns.profile_sweep(_mm_run, "bfloat16", sizes=pow2(0, 13), trials=6,
                               op="mm — bf16 matmul accuracy vs K",
                               size_label="reduction size K", seed=0)
        add("sweeps", sweep_title, "sweep_mm_K_bf16.html", rep,
            "bf16 M·N matmul: ULP error distribution vs the contraction length K",
            scatter_max=15000)
        rep = ns.profile_sweep(_sum_run, "bfloat16", sizes=pow2(1, 14), trials=4,
                               op="sum — bf16 reduction accuracy vs N",
                               size_label="reduction size N", seed=0)
        add("sweeps", sweep_title, "sweep_sum_N_bf16.html", rep,
            "bf16 sum over N: ULP error distribution vs the reduction length N",
            scatter_max=12000)
    except Exception as e:
        print(f"  [skip sweeps: {type(e).__name__}: {e}]")

    add("maps2d", "2D error maps — spatial & element-wise", "map_spatial_demo.html",
        _spatial_demo(), "synthetic 64×64: a high-ULP band + a spurious-inf corner")

    for op, cand in BINARY.items():
        try:
            rep = ns.profile_binary(op, cand, "float32", n_side=112)
            add("binary", "binary (a,b) dense heatmaps — fp32 vs mpmath golden",
                f"binary_{op}.html", rep, f"{op}(a,b) over the (a,b) plane")
        except Exception as e:
            print(f"  [skip binary {op}: {type(e).__name__}: {e}]")

    for op, cand in UNARY.items():
        try:
            rep = ns.profile_op(op, cand, "float32", sample_n=6000, seed=0)
            add("unary", "unary library vs golden — graph error vs the input axis",
                f"unary_{op}.html", rep, f"{op}: fp32 vs mpmath golden")
        except Exception as e:
            print(f"  [skip unary {op}: {type(e).__name__}: {e}]")

    add("bugs", "cautionary bug demos", "bug_log1p.html",
        ns.profile_op("log1p", naive_log1p, "float32", sample_n=6000, seed=0),
        "log1p via log(1+x): precision lost near 0")
    add("bugs", "cautionary bug demos", "bug_hypot.html",
        ns.profile_binary("hypot", naive_hypot, "float32", n_side=112),
        "hypot via sqrt(a²+b²): spurious overflow")

    _write_index(out, sections)
    n = sum(len(g[2]) for g in sections)
    print(f"\n{n} reports + index → {out}/index.html")


def _spatial_demo():
    """A 64×64 output with deliberate spatial structure (a high-ULP band and a
    spurious-inf corner) so the spatial 2D map clearly shows where error lives."""
    M, N = 64, 64
    ii, jj = np.mgrid[0:M, 0:N]
    truth = np.sin(ii * 0.2) * np.cos(jj * 0.15) * 10.0 + 0.01
    cand = truth.astype(F32).copy()
    band = (ii >= 20) & (ii < 28)
    cand[band] = (truth[band] * (1 + 3e-6)).astype(F32)
    corner = (ii < 8) & (jj > 56)
    cand[corner] = F32(np.inf)
    return ns.profile_arrays(cand, truth, "float32", op="spatial_demo (64×64)")


def _write_index(out: Path, sections):
    rows = []
    for _key, title, items in sections:
        rows.append(f"<h2>{html.escape(title)}</h2><div class='grid'>")
        for fname, blurb, stat in items:
            rows.append(
                f"<a class='cell' href='{fname}'><b>{html.escape(fname)}</b>"
                f"<span class='blurb'>{html.escape(blurb)}</span>"
                f"<span class='stat'>{html.escape(stat)}</span></a>"
            )
        rows.append("</div>")
    body = "\n".join(rows)
    doc = f"""<!doctype html><meta charset="utf-8"><title>numscope gallery</title>
<style>
  body{{font:14px/1.5 -apple-system,system-ui,sans-serif;margin:32px;max-width:1100px;color:#1b1f24}}
  h1{{margin:0 0 4px}} h2{{margin:26px 0 8px;font-size:15px;color:#364152;border-bottom:1px solid #e6e8eb;padding-bottom:4px}}
  .sub{{color:#5f6b7a}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:8px}}
  a.cell{{display:flex;flex-direction:column;padding:9px 11px;border:1px solid #e6e8eb;border-radius:8px;
    text-decoration:none;color:#1b1f24;background:#fff}}
  a.cell:hover{{border-color:#1c7ed6;background:#f8fbff}}
  a.cell b{{font-family:ui-monospace,monospace;font-size:12.5px;color:#1c7ed6}}
  .blurb{{color:#364152;margin-top:2px}} .stat{{color:#868e96;font-family:ui-monospace,monospace;font-size:11.5px;margin-top:3px}}
</style>
<h1>numscope gallery</h1>
<div class="sub">Self-contained interactive accuracy reports. Every report has a <b>2D error map</b> — bin the
compared elements by any two axes (input value · output value · output position dims) and color each cell by the
aggregated error; ⚠ pathology cells (spurious inf/NaN, sign errors…) show in their vivid category color.</div>
{body}
"""
    (out / "index.html").write_text(doc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/numscope_pages")
    build(Path(ap.parse_args().out))
