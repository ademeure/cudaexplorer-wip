#!/usr/bin/env python3
"""Baseline-vs-edited value divergence: "what matched by value, what diverged".

Classifies every element of two raw output buffers (same inputs) as exact / within-tol / diverged
with absolute, relative and ULP distance, NaN/Inf transitions surfaced. Emits a summary and compact
JSON (the viewer waveform's and an LLM's contract). dtypes f64/f32/f16/i64/i32/u32/u16/u8.

Usage:
  value_divergence.py <baseline.bin> <edited.bin> --dtype f64 [--atol 0] [--rtol 0]
                      [--json out.json] [--max-report 32]
Buffers must be the same byte length; trailing partial elements are an error.
"""
from __future__ import annotations
import sys, json, struct

try:
    import numpy as _np
except Exception:
    _np = None

_NP = {"f64": "float64", "f32": "float32", "f16": "float16",
       "i64": "int64", "i32": "int32", "u32": "uint32", "u16": "uint16", "u8": "uint8"}
_STRUCT = {"f64": ("d", 8), "f32": ("f", 4), "f16": ("e", 2), "i64": ("q", 8),
           "i32": ("i", 4), "u32": ("I", 4), "u16": ("H", 2), "u8": ("B", 1)}
_UCODE = {"f64": "Q", "f32": "I", "f16": "H"}
_FLOAT = {"f64", "f32", "f16"}
_UINT_VIEW = {"f64": ("uint64", 1 << 63, (1 << 64)), "f32": ("uint32", 1 << 31, (1 << 32)),
              "f16": ("uint16", 1 << 15, (1 << 16))}


def diff(buf_a: bytes, buf_b: bytes, dtype: str, atol=0.0, rtol=0.0, max_report=32):
    if dtype not in _NP:
        raise ValueError(f"unknown dtype {dtype!r} (one of {sorted(_NP)})")
    if len(buf_a) != len(buf_b):
        raise ValueError(f"length mismatch: {len(buf_a)} vs {len(buf_b)} bytes")
    size = _STRUCT[dtype][1]
    if len(buf_a) % size:
        raise ValueError(
            f"buffer length {len(buf_a)} is not a multiple of the "
            f"{dtype} element size ({size}); trailing partial element"
        )
    is_float = dtype in _FLOAT
    if _np is not None:
        return _diff_np(buf_a, buf_b, dtype, atol, rtol, max_report, is_float)
    return _diff_std(buf_a, buf_b, dtype, atol, rtol, max_report, is_float)


def _summary(n, exact, within, diverged, max_abs, max_ulp, nan_flips, inf_flips, report):
    return {
        "n": n, "exact": exact, "within_tol": within, "diverged": diverged,
        "exact_frac": (exact / n) if n else 1.0,
        "max_abs_delta": max_abs, "max_ulp": max_ulp,
        "nan_flips": nan_flips, "inf_flips": inf_flips,
        "verdict": "identical" if diverged == 0 and within == 0 and nan_flips == 0 and inf_flips == 0
                   else ("within-tol" if diverged == 0 else "diverged"),
        "diverged_sample": report,
    }


def _diff_np(a, b, dtype, atol, rtol, max_report, is_float):
    A = _np.frombuffer(a, dtype=_NP[dtype]); B = _np.frombuffer(b, dtype=_NP[dtype])
    n = A.size
    nan_flips = inf_flips = 0
    if is_float:
        ua = _np.frombuffer(a, dtype=_UINT_VIEW[dtype][0])
        ub = _np.frombuffer(b, dtype=_UINT_VIEW[dtype][0])
        bit_eq = ua == ub
        nan_a, nan_b = _np.isnan(A), _np.isnan(B)
        inf_a, inf_b = _np.isinf(A), _np.isinf(B)
        nan_flips = int(_np.sum(nan_a != nan_b))
        inf_flips = int(_np.sum(inf_a != inf_b))
        # ULP via an order-isomorphic key in uint space (overflow-free, same |distance| as the
        # stdlib mapping): negative -> ~u, non-negative -> u|sb.
        sb = ua.dtype.type(_UINT_VIEW[dtype][1])
        full = ua.dtype.type(_UINT_VIEW[dtype][2] - 1)
        ka = _np.where(ua >= sb, full ^ ua, ua | sb)
        kb = _np.where(ub >= sb, full ^ ub, ub | sb)
        finite = ~(nan_a | nan_b | inf_a | inf_b)
        ulp = _np.where(ka >= kb, ka - kb, kb - ka)  # Exact in uint.
        absd = _np.abs(A.astype("float64") - B.astype("float64"))
        with _np.errstate(invalid="ignore"):
            reld = absd / _np.maximum(_np.abs(A.astype("float64")), 1e-300)
        within = (~bit_eq) & finite & ((absd <= atol) | (reld <= rtol))
        diverged_mask = (~bit_eq) & (~within)
        exact = int(_np.sum(bit_eq))
        within_n = int(_np.sum(within))
        diverged = int(_np.sum(diverged_mask))
        max_abs = float(_np.max(absd)) if n else 0.0
        max_ulp = int(_np.max(_np.where(finite, ulp, 0))) if n else 0
        idx = _np.nonzero(diverged_mask)[0][:max_report]
        report = [{"i": int(i), "baseline": float(A[i]), "edited": float(B[i]),
                   "abs": float(absd[i]), "ulp": int(ulp[i]) if finite[i] else None}
                  for i in idx]
    else:
        eq = A == B
        exact = int(_np.sum(eq)); within_n = 0
        diverged = int(_np.sum(~eq))
        d = _np.abs(A.astype("int64") - B.astype("int64"))
        max_abs = int(_np.max(d)) if n else 0
        max_ulp = 0
        idx = _np.nonzero(~eq)[0][:max_report]
        report = [{"i": int(i), "baseline": int(A[i]), "edited": int(B[i]), "abs": int(d[i])} for i in idx]
    return _summary(n, exact, within_n, diverged, max_abs, max_ulp, nan_flips, inf_flips, report)


def _diff_std(a, b, dtype, atol, rtol, max_report, is_float):
    code, size = _STRUCT[dtype]
    n = len(a) // size
    A = struct.unpack(f"<{n}{code}", a[:n * size])
    B = struct.unpack(f"<{n}{code}", b[:n * size])
    UA = UB = None
    signbit = 0
    if is_float:
        UA = struct.unpack(f"<{n}{_UCODE[dtype]}", a[:n * size])
        UB = struct.unpack(f"<{n}{_UCODE[dtype]}", b[:n * size])
        signbit = _UINT_VIEW[dtype][1]
    def _ord(u):  # Adjacent floats differ by 1.
        return (signbit - 1 - u) if u >= signbit else u
    exact = within = diverged = 0
    max_abs = 0.0; max_ulp = 0; nan_flips = inf_flips = 0
    report = []
    for i in range(n):
        x, y = A[i], B[i]
        if is_float and UA[i] == UB[i]:
            exact += 1; continue
        if (not is_float) and x == y:
            exact += 1; continue
        if is_float:
            xn, yn = x != x, y != y
            xi, yi = (x in (float("inf"), float("-inf"))), (y in (float("inf"), float("-inf")))
            if xn or yn or xi or yi:
                if xn != yn: nan_flips += 1
                if xi != yi: inf_flips += 1
                diverged += 1
                if len(report) < max_report:
                    report.append({"i": i, "baseline": x, "edited": y, "abs": None, "ulp": None})
                continue
            absd = abs(x - y)
            reld = absd / max(abs(x), 1e-300)
            ulp = abs(_ord(UA[i]) - _ord(UB[i]))
            max_ulp = max(max_ulp, ulp)
            if absd <= atol or reld <= rtol:
                within += 1
            else:
                diverged += 1
                if len(report) < max_report:
                    report.append({"i": i, "baseline": x, "edited": y, "abs": absd, "ulp": ulp})
            max_abs = max(max_abs, absd)
        else:
            diverged += 1
            d = abs(x - y); max_abs = max(max_abs, d)
            if len(report) < max_report:
                report.append({"i": i, "baseline": x, "edited": y, "abs": d})
    return _summary(n, exact, within, diverged, float(max_abs), max_ulp, nan_flips, inf_flips, report)


def _selftest():
    # GPU-free: synthetic buffers with a known divergence, numpy vs stdlib.
    import struct as _s
    base = _s.pack("<4d", 1.0, 2.0, 3.0, float("nan"))
    edit = _s.pack("<4d", 1.0, 2.0, 3.0000000000001, 5.0)  # [2] tiny diverge, [3] nan->5
    global _np
    saved = _np
    results = []
    for engine in ("numpy", "stdlib"):
        _np = saved if engine == "numpy" and saved is not None else None
        if engine == "numpy" and saved is None:
            continue
        s = diff(base, edit, "f64", atol=0.0, rtol=0.0)
        results.append((engine, s))
        assert s["exact"] == 2, (engine, s)
        assert s["diverged"] == 2, (engine, s)
        assert s["nan_flips"] == 1, (engine, s)
        assert s["verdict"] == "diverged", (engine, s)
    _np = saved
    # A loose rtol folds the tiny diff into within_tol.
    s2 = diff(base, edit, "f64", atol=0.0, rtol=1e-6)
    assert s2["within_tol"] >= 1, s2
    if len(results) == 2:
        a, b = results[0][1], results[1][1]
        assert a["exact"] == b["exact"] and a["diverged"] == b["diverged"], (a, b)
        assert a["max_ulp"] == b["max_ulp"], ("ulp engines disagree", a["max_ulp"], b["max_ulp"])
    # The payload goes into the data slot only (count == 1): the loader guard once compared against
    # the placeholder, which substitution rewrote, so inlined pages never rendered.
    import os as _os, tempfile as _tf
    s1 = diff(base, edit, "f64")
    with _tf.TemporaryDirectory() as td:
        hp = _os.path.join(td, "w.html")
        to_html(s1, hp)
        html = open(hp).read()
        payload = json.dumps(s1)
        assert html.count(payload) == 1, f"payload inlined {html.count(payload)}x (want exactly 1: the data slot)"
        assert "__DIVERGENCE_DATA__" not in html, "placeholder survived substitution"
    try:
        diff(b"\x00" * 12, b"\x00" * 12, "f64")
        assert False, "expected ValueError on a trailing partial element"
    except ValueError:
        pass
    print(f"value_divergence selftest PASS (engines: {[r[0] for r in results]}, to_html single-slot)")
    return 0


def to_html(summary, path):
    """Write a self-contained value-waveform page with `summary` inlined."""
    import os
    tmpl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             os.pardir, "viewer", "value_waveform.html")
    tmpl = open(tmpl_path).read()
    open(path, "w").write(tmpl.replace("__DIVERGENCE_DATA__", json.dumps(summary)))
    return path


def _main(argv):
    import argparse
    if argv and argv[0] == "--selftest":
        return _selftest()
    p = argparse.ArgumentParser()
    p.add_argument("baseline"); p.add_argument("edited")
    p.add_argument("--dtype", default="f64")
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument("--rtol", type=float, default=0.0)
    p.add_argument("--json")
    p.add_argument("--html", help="emit a self-contained value-waveform page with the report inlined")
    p.add_argument("--max-report", type=int, default=256)
    a = p.parse_args(argv)
    s = diff(open(a.baseline, "rb").read(), open(a.edited, "rb").read(),
             a.dtype, a.atol, a.rtol, a.max_report)
    if a.json:
        json.dump(s, open(a.json, "w"), indent=2)
    if a.html:
        to_html(s, a.html)
        print(f"wrote {a.html}")
    tag = {"identical": "✓ IDENTICAL", "within-tol": "~ within tol", "diverged": "✗ DIVERGED"}[s["verdict"]]
    print(f"{tag}  n={s['n']} exact={s['exact']} ({s['exact_frac']*100:.1f}%) "
          f"within_tol={s['within_tol']} diverged={s['diverged']}")
    print(f"  max_abs_delta={s['max_abs_delta']:.6g} max_ulp={s['max_ulp']} "
          f"nan_flips={s['nan_flips']} inf_flips={s['inf_flips']}")
    for r in s["diverged_sample"][:8]:
        u = f" ulp={r['ulp']}" if r.get("ulp") is not None else ""
        print(f"  [{r['i']}] {r['baseline']!r} -> {r['edited']!r}  Δ={r['abs']}{u}")
    return 0 if s["verdict"] != "diverged" else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
