"""Self-contained HTML accuracy reports for authored kernel cases (.h5): CSS, JS, plot data and
optionally the raw .h5 with an inline H5Web browser in one offline file. Per output, candidate
(``got_<i>``) against reference (``expected_<i>``): metric cards, error-vs-input scatter (the
tanh-GELU peak near |x|~2), a block-max error heatmap, log10 error and ULP histograms, and variants
side by side. The H5Web bundle is a build artifact (``KBOX_H5WEB_BUNDLE_DIR`` or a parent walk to
torchgraph's), never an import, and it is embedded only together with its third-party notices
(``h5web.txt``); without them the tab uses esm.sh or a notice.

python -m kernelbox.report -o report.html case1.h5 case2.h5 ..."""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import html as _html
import json
import math
import os
import re
import sys
from fractions import Fraction
from typing import Any, Sequence

import numpy as np

CASE_REPORT_SCHEMA = "kernelbox/case-report@1"

_SCATTER_K = 4000          # evenly-sampled scatter points per output
_WORST_K = 64              # worst elements kept as scatter points
_WORST_ROWS = 16           # rows in the worst-offenders table
_HEAT_ROWS = 128           # heatmap block grid bound
_HEAT_COLS = 192
_HIST_LO, _HIST_HI, _HIST_BINS = -12, 3, 60   # log10 |err| histogram range
_MAX_EMBED_FILE = 64 * 1024 * 1024            # skip embedding bigger files
_MAX_EMBED_TOTAL = 256 * 1024 * 1024
_MAX_LOAD_BYTES = 1 << 30                     # in-memory cap for one case


_MAX_ATTR_BYTES = 4 * 1024 * 1024


def _decode_attr(v: Any) -> Any:
    if isinstance(v, (bytes, str)) and len(v) > _MAX_ATTR_BYTES:
        return f"<attr too large: {len(v)} bytes>"
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, list):                 # e.g. an array of byte strings
        return [_decode_attr(x) for x in v]
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def _output_id(key: str) -> tuple[str, int | None] | None:
    """``("expected", 3)`` for ``expected_3`` (and ``expected`` alone is id 0), ``("expected", None)``
    for a labelled ``expected_out``, and None for an input. As in ``h5.load_test``, every
    ``expected*`` and ``got*`` dataset is an output, never an input."""
    for prefix in ("expected", "got"):
        if key == prefix:
            return prefix, 0
        if key.startswith(prefix + "_"):
            tok = key[len(prefix) + 1:].split("_", 1)[0]
            tok = tok.lstrip("0") or "0" if tok.isascii() and tok.isdigit() else ""
            return prefix, (int(tok) if tok and len(tok) <= 30 else None)   # expected_007 is 7
    return None


def _unsupported(dtype: np.dtype) -> str | None:
    """Why the report cannot compare values of this dtype, or None when it can."""
    if dtype.kind not in "iufb":
        return f"its {dtype} values are not integers, floats or booleans"
    if dtype.kind == "f" and dtype.itemsize > 8:
        return f"its {dtype} values are wider than float64"
    return None


def load_case(path: str) -> dict[str, Any]:
    """One flat-convention case file as ``{path, name, attrs, inputs: [(key, array)], expected,
    got}``, inputs ordered by ``input_order`` (else by their zero-padded keys). ``expected`` and
    ``got`` map each output id to every dataset that carries it, so a caller can see gaps and
    duplicates. An output dataset the report cannot read appears with a reason string in place of
    its array, so it is reported rather than silently dropped."""
    attrs: dict[str, Any] = {}
    tensors: dict[str, np.ndarray | str] = {}
    if path.endswith((".pt", ".pth")):
        import torch
        if os.path.getsize(path) > _MAX_LOAD_BYTES:
            raise ValueError(f"{path}: exceeds the {_MAX_LOAD_BYTES}-byte "
                             "report load cap")
        d = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(d, dict):
            raise ValueError(f"{path}: .pt must hold a dict")
        for k, v in d.items():
            if k == "__attrs__" and isinstance(v, dict):
                attrs = {ak: _decode_attr(av) for ak, av in v.items()}
            elif isinstance(v, torch.Tensor):
                try:
                    a = v.detach().cpu().numpy()
                except TypeError as e:        # bfloat16 and other types NumPy lacks
                    tensors[str(k)] = f"it could not be read ({e})"
                    continue
                tensors[str(k)] = _unsupported(a.dtype) or a
            else:
                tensors[str(k)] = "it is not a tensor"
    else:
        import h5py
        budget = _MAX_LOAD_BYTES
        with h5py.File(path, "r") as f:
            attrs = {str(k): _decode_attr(v) for k, v in f.attrs.items()}
            for k in f:
                # Never follow links out of the file: an ExternalLink or virtual dataset would
                # smuggle another file's bytes into the report.
                lnk = f.get(k, getlink=True)
                if isinstance(lnk, (h5py.ExternalLink, h5py.SoftLink)):
                    tensors[str(k)] = "it is a link, which the report does not follow"
                    continue
                ds = f.get(k)
                if not isinstance(ds, h5py.Dataset):
                    tensors[str(k)] = "it is a group, not a dataset"
                    continue
                if getattr(ds, "is_virtual", False) or getattr(ds, "external", None):
                    tensors[str(k)] = "its storage is in another file"
                    continue
                try:
                    dtype, shape = ds.dtype, ds.shape
                except (TypeError, ValueError) as e:  # e.g. IEEE binary128
                    tensors[str(k)] = f"its type could not be read ({e})"
                    continue
                reason = _unsupported(dtype)   # vlen/object/reference: itemsize is a lie
                if reason is None and shape is None:
                    reason = "it is a null dataset with no values"
                if reason:
                    tensors[str(k)] = reason
                    continue
                # Size from dtype x shape before reading (a tiny compressed file can declare a huge
                # dataset), with exact Python ints: np.prod wraps to 0 for (2**32, 2**32).
                budget -= int(dtype.itemsize) * math.prod(shape or (1,))
                if budget < 0:
                    raise ValueError(f"{path}: datasets exceed the "
                                     f"{_MAX_LOAD_BYTES}-byte report load cap")
                try:
                    tensors[str(k)] = np.asarray(ds[()])
                except OSError as e:          # e.g. a failed checksum or compression filter
                    tensors[str(k)] = f"its data could not be read ({e})"

    # Outputs pair by their numeric id, never by position: {id: [(key, array or reason)]}. A list
    # longer than one is a duplicate id (expected and expected_0, or expected_1 and expected_01).
    outputs: dict[str, dict[int, list[tuple[str, np.ndarray | str]]]] = {"expected": {}, "got": {}}
    inputs: dict[str, np.ndarray] = {}
    unread_inputs: list[str] = []
    labelled: dict[str, list[tuple[str, np.ndarray | str]]] = {"expected": [], "got": []}
    for k, a in tensors.items():
        oid = _output_id(k)
        if oid is None:
            if isinstance(a, np.ndarray):
                inputs[k] = a
            else:
                unread_inputs.append(f"{k} ({a})")
        elif oid[1] is None:
            labelled[oid[0]].append((k, a))
        else:
            outputs[oid[0]].setdefault(oid[1], []).append((k, a))
    # A lone labelled dataset is output 0, as h5.load_test reads it; otherwise its id is unknown.
    unpaired: list[str] = []
    for prefix, sets in labelled.items():
        if len(sets) == 1 and not outputs[prefix]:
            outputs[prefix][0] = sets
        else:
            unpaired += [k for k, _a in sets]

    order = attrs.get("input_order")
    keys = list(inputs)
    if isinstance(order, list) and all(isinstance(k, str) and k in inputs for k in order):
        keys = list(order) + sorted(k for k in keys if k not in set(order))
    else:
        keys.sort()
    return {
        "path": os.path.abspath(path),
        "name": os.path.splitext(os.path.basename(path))[0],
        "attrs": attrs,
        "inputs": [(k, inputs[k]) for k in keys],
        "unread_inputs": unread_inputs,
        "unpaired": sorted(unpaired),
        "expected": outputs["expected"],
        "got": outputs["got"],
    }


def _r(v: Any, sig: int = 5) -> Any:
    """A compact JSON-safe number."""
    f = float(v)
    if not math.isfinite(f):
        return None if math.isnan(f) else ("inf" if f > 0 else "-inf")
    if f == 0:
        return 0
    r = float(f"{f:.{sig}g}")
    return r if math.isfinite(r) else f     # rounding float64's maximum up would overflow


_UINT = {2: np.uint16, 4: np.uint32, 8: np.uint64}


def _mono_bits(a: np.ndarray) -> np.ndarray | None:
    """Order-preserving unsigned mapping of IEEE floats (ULP lattice), with -0 and +0 on one point,
    so the smallest subnormal of either sign is one step from zero."""
    ut = _UINT.get(a.dtype.itemsize)
    if ut is None or a.dtype.kind != "f":
        return None
    a = a.astype(a.dtype.newbyteorder("="), copy=False)   # a big-endian file stays big-endian
    u = np.ascontiguousarray(a).view(ut)
    sign = ut(1) << ut(a.dtype.itemsize * 8 - 1)
    return np.where(u & sign, ~u + ut(1), u | sign)      # -0 and +0 meet


def ulp_diff(got: np.ndarray, exp: np.ndarray) -> np.ndarray | None:
    """|ULP distance| on got's lattice (inf for a finite/non-finite mismatch); None for
    differing or non-IEEE dtypes."""
    if got.dtype.newbyteorder("=") != exp.dtype.newbyteorder("="):
        return None
    ma, mb = _mono_bits(got), _mono_bits(exp)
    if ma is None or mb is None:
        return None
    ma, mb = ma.ravel(), mb.ravel()
    d = np.where(ma >= mb, ma - mb, mb - ma).astype(np.float64)
    g, e = got.ravel(), exp.ravel()
    fa, fb = np.isfinite(g), np.isfinite(e)
    same_special = (np.isnan(g) & np.isnan(e)) | \
        (np.isinf(g) & np.isinf(e) & (np.sign(g) == np.sign(e)))
    return np.where(fa & fb, d, np.where(same_special, 0.0, np.inf))


def _stats(a: np.ndarray) -> dict[str, Any]:
    f = a[np.isfinite(a)] if a.dtype.kind == "f" else a
    if f.size == 0:
        return {"min": None, "max": None, "mean": None, "std": None}
    f64 = f.astype(np.float64, copy=False)
    return {"min": _r(f64.min()), "max": _r(f64.max()),
            "mean": _r(f64.mean()), "std": _r(f64.std())}


def _ints(a: np.ndarray) -> np.ndarray:
    return a.astype(np.uint8) if a.dtype.kind == "b" else a


def _int_float_equal(i: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Exact integer == float: the float must be finite, integral and inside the integer type's
    range, and then it converts to that type without rounding."""
    f = f.astype(np.float64)                # exact for float16/32/64, and keeps 2**64 representable
    unsigned = i.dtype.kind == "u"
    lo, hi = (0, 2 ** 64) if unsigned else (-2 ** 63, 2 ** 63)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(f) & (f == np.floor(f)) & (f >= lo) & (f < hi)
    eq = np.zeros(i.shape, dtype=bool)
    eq[ok] = f[ok].astype(np.uint64 if unsigned else np.int64) == i[ok]
    return eq


def exact_equal(got: np.ndarray, exp: np.ndarray) -> np.ndarray:
    """Element-wise value equality of two same-size arrays, flattened, without losing bits. NumPy
    would compare int64 with float64 (and int64 with uint64) in float64, where 2**53 equals
    2**53 + 1. NaN equals nothing here; the caller treats matching specials separately."""
    g, e = _ints(got.ravel()), _ints(exp.ravel())
    gi, ei = g.dtype.kind in "iu", e.dtype.kind in "iu"
    if gi and ei:
        if g.dtype.kind == e.dtype.kind or max(g.dtype.itemsize, e.dtype.itemsize) < 8:
            return g == e                   # promotes losslessly
        s, u = (g, e) if g.dtype.kind == "i" else (e, g)
        return (s >= 0) & (s.astype(np.uint64) == u)
    if gi:
        return _int_float_equal(g, e)
    if ei:
        return _int_float_equal(e, g)
    return g == e                           # float vs float promotes to the wider float


# Integers up to 2**52 differ by at most 2**53, which float64 holds exactly; beyond, use exact values.
_EXACT_LIMIT = 2 ** 52


def _exact_number(v: int | float) -> int | Fraction:
    if isinstance(v, float) and not v.is_integer():
        return Fraction(v)
    return int(v)


def _exact_deltas(got: np.ndarray, exp: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """got - expected at ``idx``, correctly rounded to float64 from the exact values. Integers of
    one kind, with any integral float that fits that kind, subtract exactly in int64 or uint64;
    the rest (and any int64 subtraction that wraps) use exact Python arithmetic."""
    g, e = _ints(got.ravel()[idx]), _ints(exp.ravel()[idx])
    out = np.empty(idx.size)
    slow = np.ones(idx.size, dtype=bool)
    for kind, wide, lo, hi in (("i", np.int64, -2 ** 63, 2 ** 63), ("u", np.uint64, 0, 2 ** 64)):
        fits = slow.copy()
        for a in (g, e):
            if a.dtype.kind == "f":
                f = a.astype(np.float64)
                fits &= (f == np.floor(f)) & (f >= lo) & (f < hi)
            elif a.dtype.kind == "i" and kind == "u":
                fits &= a >= 0                  # a nonnegative int64 fits uint64
            elif a.dtype.kind == "u" and kind == "i":
                fits &= a < 2 ** 63             # and a uint64 below 2**63 fits int64
        sub = np.flatnonzero(fits)
        if not sub.size:
            continue
        gi, ei = g[sub].astype(wide), e[sub].astype(wide)
        if kind == "i":
            d = gi - ei
            ok = ~(((gi < 0) != (ei < 0)) & ((d < 0) != (gi < 0)))   # did not wrap
            out[sub] = d.astype(np.float64)
        else:
            ok = np.ones(sub.size, dtype=bool)
            out[sub] = np.where(gi >= ei, (gi - ei).astype(np.float64),
                                -(ei - gi).astype(np.float64))
        slow[sub[ok]] = False
    for j in np.flatnonzero(slow).tolist():
        out[j] = float(_exact_number(g[j].item()) - _exact_number(e[j].item()))
    return out


def compare(got: np.ndarray, exp: np.ndarray) -> dict[str, np.ndarray]:
    """The element-wise comparison every metric and plot shares, flattened.

    ``eq`` is exact equality of finite values and ``special_ok`` marks matching NaN or same-signed
    infinities. ``delta`` is got - expected in float64: 0 where equal or matching specials, inf
    where only one side is finite or a NaN meets a number, and otherwise taken from the exact values
    wherever an integer operand is too large for float64 to hold, so a real difference never shows
    as zero or as a rounded size."""
    g = got.astype(np.float64, copy=False).ravel()
    e = exp.astype(np.float64, copy=False).ravel()
    fin = np.isfinite(g) & np.isfinite(e)
    special_ok = (np.isnan(g) & np.isnan(e)) | \
        (np.isinf(g) & np.isinf(e) & (np.sign(g) == np.sign(e)))
    eq = fin & exact_equal(got, exp)
    with np.errstate(invalid="ignore", over="ignore"):
        delta = np.where(eq | special_ok, 0.0, np.where(fin, g - e, np.inf))
    big = np.zeros(g.size, dtype=bool)
    for a in (got, exp):
        if a.dtype.kind in "iu":
            r = a.ravel()
            big |= (r > _EXACT_LIMIT) if a.dtype.kind == "u" else \
                (r > _EXACT_LIMIT) | (r < -_EXACT_LIMIT)
    redo = np.flatnonzero(fin & ~eq & big)
    if redo.size:
        delta[redo] = _exact_deltas(got, exp, redo)
    return {"g": g, "e": e, "fin": fin, "special_ok": special_ok, "eq": eq, "delta": delta,
            "exact_idx": redo}


def _pct(k: int, n: int) -> Any:
    """A percentage that reads 100 only when k == n and 0 only when k == 0."""
    v = _r(100.0 * k / n, 4)
    if k < n and v >= 100:
        return 99.999
    if k > 0 and v <= 0:
        return 0.001
    return v


def case_metrics(got: np.ndarray, exp: np.ndarray, atol: float, rtol: float,
                 c: dict[str, np.ndarray] | None = None,
                 u: np.ndarray | None = None) -> dict[str, Any]:
    """Accuracy metrics for one candidate/reference output pair (``c`` is its :func:`compare` and
    ``u`` its :func:`ulp_diff`, computed here when not given).
    Equality is exact for every integer and float mix, and a NaN or infinity that the other side
    does not match counts as an infinite error. ``max_rel`` covers nonzero references only, and
    ``zero_ref_diff`` counts the differing elements whose reference is 0, where no relative error
    exists. Errors are float64, so one beyond its range reads as infinite."""
    n = got.size
    if n == 0:
        raise ValueError("an empty output has no values to compare")
    c = compare(got, exp) if c is None else c
    e, fin, special_ok, eq = c["e"], c["fin"], c["special_ok"], c["eq"]
    special_bad = int((~fin & ~special_ok).sum())
    d = np.abs(c["delta"])
    max_abs = float(d.max())
    arg = int(d.argmax())
    ae = np.abs(np.where(fin, e, 0.0))
    nonzero_ref = fin & (e != 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rel = np.where(nonzero_ref, d / ae, 0.0)
        within = d <= atol + rtol * ae
        over = fin & np.isinf(d)            # the difference of two finite values overflowed
        if over.any():                      # so compare it at half scale, where it fits
            half = np.abs(0.5 * c["g"][over] - 0.5 * e[over])
            rel[over] = np.where(nonzero_ref[over], half / (0.5 * ae[over]), 0.0)
            within[over] = half <= 0.5 * atol + 0.5 * rtol * ae[over]
    # float64 rounds the difference and the tolerance (beside a large integer, or a fraction beside
    # a large value), so every finite pair within a few ulps of its tolerance, on either side, is
    # settled with exact arithmetic on the original operands.
    gf, ef = got.ravel(), exp.ravel()
    with np.errstate(invalid="ignore", over="ignore"):
        bound = atol + rtol * ae
        near = np.flatnonzero(fin & ~eq & np.isfinite(d) & (np.abs(bound - d) <= 4 * np.spacing(
            np.maximum(d, bound))))
    for i in near.tolist():
        ge, ee = _exact_number(gf[i].item()), _exact_number(ef[i].item())
        within[i] = abs(ge - ee) <= Fraction(atol) + Fraction(rtol) * abs(ee)
    # A NaN or infinity the other side does not match is an infinite relative error too.
    special_rel = ~fin & ~special_ok & (e != 0)
    rel[special_rel] = np.inf
    nonzero_ref |= special_rel
    mism = int((fin & ~eq & ~within).sum()) + special_bad
    bitexact = got.dtype == exp.dtype and got.nbytes == exp.nbytes and bool(
        (np.ascontiguousarray(got).view(np.uint8) ==
         np.ascontiguousarray(exp).view(np.uint8)).all(axis=None))
    exact = int((eq | special_ok).sum())
    peak = max_abs if math.isfinite(max_abs) and max_abs > 0 else 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        rmse = peak * math.sqrt(float(np.mean((d / peak) ** 2)))   # scaled: no under/overflow
    with np.errstate(over="ignore", invalid="ignore"):
        mean_abs = peak * float(np.mean(d / peak))                  # scaled like the RMSE
    if max_abs > 0:                         # a mean below the smallest subnormal is still not 0
        tiny = float(np.nextafter(0.0, 1.0))
        rmse, mean_abs = max(rmse, tiny), max(mean_abs, tiny)

    u = ulp_diff(got, exp) if u is None else u
    ustats = None
    if u is not None:
        ustats = {
            "max": _r(u.max()),
            "p99": _r(np.percentile(u, 99, method="higher")),
            "p50": _r(np.percentile(u, 50, method="higher")),
            "inf": int(np.isinf(u).sum()),
        }
    return {
        "n": n,
        "max_abs": _r(max_abs), "argmax": _multi_index(arg, exp.shape),
        "rmse": _r(rmse),
        "mean_abs": _r(mean_abs),
        "max_rel": _r(float(rel.max())) if nonzero_ref.any() else None,
        "zero_ref_diff": int(((e == 0) & ~eq & ~special_ok).sum()),
        "mismatch": mism, "special_bad": special_bad,
        "exact": exact, "exact_pct": _pct(exact, n),
        "file_bitexact": bitexact,
        "ulp": ustats,
        "nonfinite_got": int((~np.isfinite(c["g"])).sum()),
        "nonfinite_exp": int((~np.isfinite(e)).sum()),
    }


def _multi_index(flat: int, shape: Sequence[int]) -> list[int]:
    return [int(x) for x in np.unravel_index(flat, shape)] if shape else [0]


def _worst_rows(x: np.ndarray | None, got: np.ndarray, exp: np.ndarray,
                c: dict[str, np.ndarray], u: np.ndarray | None,
                worst: np.ndarray) -> list[dict[str, Any]]:
    """The worst-offenders table: the largest real errors, with the values themselves as text so
    that unequal operands never print alike (exact float64 text when the dtypes differ)."""
    rank = np.abs(c["delta"])
    gf, ef = got.ravel(), exp.ravel()
    mixed = got.dtype != exp.dtype
    def text(v: np.generic) -> str:
        return repr(float(v)) if mixed and v.dtype.kind == "f" else str(v)
    return [{
        "i": _multi_index(int(i), exp.shape),
        "x": _r(x[i], 6) if x is not None else None,
        "g": text(gf[i]), "e": text(ef[i]),
        "a": _r(rank[i], 4),
        "u": (_r(u[i], 4) if u is not None else None),
    } for i in worst[rank[worst] > 0][:_WORST_ROWS]]          # only REAL offenders


def _worst_order(c: dict[str, np.ndarray]) -> np.ndarray:
    return np.argsort(-np.abs(c["delta"]), kind="stable")[:_WORST_K]


def _err_scatter(x: np.ndarray, got: np.ndarray, exp: np.ndarray, c: dict[str, np.ndarray],
                 u: np.ndarray | None) -> dict[str, Any]:
    xv = x.astype(np.float64, copy=False).ravel()
    err = c["delta"]                               # matching specials agree (0)
    n = err.size
    worst = _worst_order(c)
    sample = np.unique(np.round(np.linspace(0, n - 1, min(_SCATTER_K, n)))
                       .astype(np.int64))
    idx = np.unique(np.concatenate([sample, worst]))
    return {
        "x": [_r(v, 5) for v in xv[idx]],
        "e": [_r(v, 4) for v in err[idx]],
        "worst": _worst_rows(xv, got, exp, c, u, worst),
    }


def _as_2d(a: np.ndarray) -> np.ndarray:
    if a.size == 0:                          # degenerate: one padding cell
        return np.full((1, 1), -1.0)
    if a.ndim == 0:
        return a.reshape(1, 1)
    if a.ndim == 2:
        return a
    if a.ndim == 1:
        cols = 1 << max(0, int(math.ceil(math.log2(math.sqrt(max(1, a.size))))))
        cols = max(1, min(cols, a.size))
        rows = (a.size + cols - 1) // cols
        pad = rows * cols - a.size
        return np.pad(a, (0, pad), constant_values=-1.0).reshape(rows, cols)
    return a.reshape(-1, a.shape[-1])


def _err_heat(c: dict[str, np.ndarray], shape: Sequence[int]) -> dict[str, Any]:
    d = np.abs(c["delta"])                # special mismatches glow (inf); matching specials are 0
    m = _as_2d(d.reshape(shape))          # padding cells are exactly -1
    r, cols = m.shape
    bh = max(1, (r + _HEAT_ROWS - 1) // _HEAT_ROWS)
    bw = max(1, (cols + _HEAT_COLS - 1) // _HEAT_COLS)
    rp, cp = ((r + bh - 1) // bh) * bh, ((cols + bw - 1) // bw) * bw
    mp = np.full((rp, cp), -1.0)
    mp[:r, :cols] = m
    blk = mp.reshape(rp // bh, bh, cp // bw, bw).max(axis=(1, 3))
    pos = blk[np.isfinite(blk) & (blk > 0)]
    return {
        "rows": blk.shape[0], "cols": blk.shape[1], "bh": bh, "bw": bw,
        "shape": list(shape),
        "vmax": _r(pos.max()) if pos.size else 0,
        "has_inf": bool(np.isinf(blk).any()),     # infinite cells, drawn in their own colour
        "vmin": _r(pos.min()) if pos.size else 0,
        "data": [[_r(v, 3) if v >= 0 else None for v in row] for row in blk],
    }


def _err_hist(c: dict[str, np.ndarray]) -> dict[str, Any]:
    """log10 |err| counts. The range widens to hold every finite error, so a tiny error is never
    drawn in a bucket that misstates its size."""
    fin = c["fin"]
    d = np.abs(c["delta"][fin])
    zeros = int((d == 0).sum())
    pos = d[(d > 0) & np.isfinite(d)]
    lo, hi = _HIST_LO, _HIST_HI
    if pos.size:
        lo = min(lo, math.floor(math.log10(pos.min())))
        hi = max(hi, math.ceil(math.log10(pos.max())))
    counts = np.histogram(np.log10(pos), bins=_HIST_BINS, range=(lo, hi))[0] \
        if pos.size else np.zeros(_HIST_BINS, np.int64)
    return {"lo": lo, "hi": hi, "counts": counts.tolist(), "zeros": zeros,
            "inf": int(np.isinf(c["delta"]).sum()),       # infinite errors, drawn apart
            "nonfinite": int(c["special_ok"].sum())}     # matching NaN or infinity


_ULP_EDGES = [0, 1, 2, 4, 8, 16, 64, 256, 4096, 65536, 1 << 20]


def _ulp_hist(u: np.ndarray) -> dict[str, Any]:
    uf = u[np.isfinite(u)]
    ups = _ULP_EDGES[1:]
    counts = [int((uf == 0).sum())]     # bucket by upper edge, exclusive lower
    prev = 0
    for e in ups:
        counts.append(int(((uf > prev) & (uf <= e)).sum()))
        prev = e
    counts.append(int((uf > prev).sum()) + int(np.isinf(u).sum()))
    labels = ["0"] + [f"≤{e}" for e in ups] + [f">{prev}"]
    return {"labels": labels, "counts": counts}


def _input_sha(inputs: list[tuple[str, np.ndarray]]) -> str:
    h = hashlib.sha256()
    for k, a in inputs:
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(repr(tuple(a.shape)).encode())   # same bytes, [2,2] != [4]
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def _output_entry(oid: int, exp_sets: list, got_sets: list, has_got: bool,
                  single_in: np.ndarray | None, at: float, rt: float) -> dict[str, Any]:
    """One output's report entry. ``status`` says plainly whether it was compared and, if not, why:
    ``duplicate``, ``unreadable``, ``extra`` (a got with no expected), ``missing`` (an expected with
    no got while others have one), ``shape`` (shapes differ), ``empty`` (no values) or
    ``expected_only`` (the file has no candidates). Only ``compared`` carries metrics."""
    o: dict[str, Any] = {"index": oid, "label": str(oid)}   # label: exact even past 2**53 in JS
    if len(exp_sets) > 1 or len(got_sets) > 1:
        keys = [k for sets in (exp_sets, got_sets) if len(sets) > 1 for k, _a in sets]
        o.update(status="duplicate", error=f"output {oid} is stored more than once ("
                 + ", ".join(sorted(keys)) + "), so nothing was compared")
        return o
    (ek, exp), = exp_sets or [(None, None)]
    (gk, got), = got_sets or [(None, None)]
    bad = [f"{k} was not read because {a}" for k, a in ((ek, exp), (gk, got)) if isinstance(a, str)]
    if bad:
        o.update(status="unreadable", error="; ".join(bad) + ", so nothing was compared")
        return o
    shown = exp if exp is not None else got
    o.update(dtype=str(shown.dtype), shape=list(shown.shape))
    if exp is not None:
        o["exp_stats"] = _stats(exp)
    if exp is None:
        o.update(status="extra", error=f"{gk} has no expected_{oid} to compare against")
    elif got is None:
        o["status"] = "missing" if has_got else "expected_only"
        if has_got:
            o["error"] = f"{ek} has no got_{oid}, so this output was not checked"
    elif tuple(got.shape) != tuple(exp.shape):
        o.update(status="shape", error=f"{gk} shape {list(got.shape)} != {ek} shape "
                 f"{list(exp.shape)}, so nothing was compared")
    elif exp.size == 0:
        o["status"] = "empty"
    else:
        o["status"] = "compared"
        if got.dtype != exp.dtype:
            o["got_dtype"] = str(got.dtype)
        c = compare(got, exp)
        u = ulp_diff(got, exp)
        o["metrics"] = case_metrics(got, exp, at, rt, c, u)
        o["hist"] = _err_hist(c)
        if u is not None:
            o["ulp_hist"] = _ulp_hist(u)
        o["heat"] = _err_heat(c, exp.shape)
        if single_in is not None and single_in.size == exp.size:
            o["scatter"] = _err_scatter(single_in, got, exp, c, u)
        else:                               # no single input to plot against: the table alone
            o["worst"] = _worst_rows(None, got, exp, c, u, _worst_order(c))
    return o


def build_file_entry(case: dict[str, Any], atol: float | None,
                     rtol: float | None) -> dict[str, Any]:
    attrs = case["attrs"]
    notes = []
    def _tol(key: str) -> float:
        v = attrs.get(key)                  # 0.0 is a VALID exact tolerance
        if v is None:
            return 1e-3
        if isinstance(v, list) and len(v) == 1:
            v = v[0]                        # a one-element array attribute
        try:
            f = float(v) if not isinstance(v, bool) else math.nan   # a number or a numeric string
        except (TypeError, ValueError, OverflowError):
            f = math.nan
        if math.isfinite(f) and f >= 0:
            return f
        notes.append(f"the recorded {key} {v!r} is not a finite number >= 0, so the report used 1e-3")
        return 1e-3
    at = float(atol) if atol is not None else _tol("atol")
    rt = float(rtol) if rtol is not None else _tol("rtol")
    single_in = case["inputs"][0][1] if len(case["inputs"]) == 1 else None
    expected, got = case["expected"], case["got"]
    outs = [_output_entry(oid, expected.get(oid, []), got.get(oid, []), bool(got),
                          single_in, at, rt)
            for oid in sorted(set(expected) | set(got))]
    src = attrs.get("kernel_source")
    return {
        "name": case["name"], "path": case["path"],
        "attrs": {k: v for k, v in attrs.items()
                  if k not in ("kernel_source", "reference_source")},
        "source": src if isinstance(src, str) else None,
        "reference_source": attrs.get("reference_source") or None,
        "atol": at, "rtol": rt,
        "has_got": bool(got),
        "problems": sum(o["status"] not in ("compared", "expected_only", "empty") for o in outs)
        + len(case.get("unpaired", [])) + (not outs),
        "input_sha": _input_sha(case["inputs"]),
        "unread_inputs": case.get("unread_inputs", []),
        "unpaired": case.get("unpaired", []),
        "notes": notes,
        "inputs": [{"key": k, "dtype": str(a.dtype), "shape": list(a.shape),
                    "stats": _stats(a)} for k, a in case["inputs"]],
        "outputs": outs,
    }


def build_report(paths: Sequence[str], title: str | None = None,
                 atol: float | None = None,
                 rtol: float | None = None) -> dict[str, Any]:
    """Pure-data report over one or more case files (JSON-safe dict)."""
    if not paths:
        raise ValueError("no case files given")
    files = [build_file_entry(load_case(p), atol, rtol) for p in paths]
    used: set = set()
    for f in files:  # a/foo.h5 and b/foo.h5 -> foo, foo~2,
        base = f["name"]  # collision-proof even against
        name, i = base, 2  # literal 'foo~2' input names
        while name in used:
            name, i = f"{base}~{i}", i + 1
        used.add(name)
        f["name"] = name
    shas = {f["input_sha"] for f in files}
    return {
        "schema": CASE_REPORT_SCHEMA,
        "title": title or (files[0]["name"] if len(files) == 1 else
                           f"{len(files)} kernel variants"),
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        # None: some input could not be read, so whether they match is unknown.
        "identical_inputs": None if any(f["unread_inputs"] for f in files)
        else len(files) > 1 and len(shas) == 1,
        "files": files,
    }


def _h5web_bundle_dir() -> str | None:
    env = os.environ.get("KBOX_H5WEB_BUNDLE_DIR")
    if env:
        return env if os.path.exists(os.path.join(env, "h5web_bundle.js")) \
            else None
    p = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(p, "torchgraph", "torch_graph", "h5web_bundle")
        if os.path.exists(os.path.join(cand, "h5web_bundle.js")):
            return cand
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return None


def _h5web_notices(d: str) -> str | None:
    """The bundle's notices file, or None unless it is complete: it must name the SHA-256 of the
    bundle's package-lock.json and hold a section for every package that lockfile installs."""
    try:
        with open(os.path.join(d, "h5web.txt"), encoding="utf-8") as f:
            notices = f.read()
        with open(os.path.join(d, "package-lock.json"), "rb") as f:
            lock = f.read()
        packages = json.loads(lock)["packages"]
        packages.items()
    except (OSError, ValueError, LookupError, TypeError, AttributeError):  # missing or malformed
        return None
    if f"SHA-256 of package-lock.json {hashlib.sha256(lock).hexdigest()}\n" not in notices:
        return None
    # Each package's section runs to the next heading and must hold its licence text, so a file
    # cut short after a heading fails too (the shortest real section is about 470 characters).
    heads = list(re.finditer(r"^Package \S+@\S+$", notices, flags=re.M))
    ends = [m.start() for m in heads[1:]] + [len(notices)]
    sections = {m.group(0): notices[m.start():end] for m, end in zip(heads, ends)}
    for path, pkg in packages.items():
        if not isinstance(pkg, dict):
            return None
        if path and not pkg.get("dev"):
            name = path.rsplit("node_modules/", 1)[-1]
            if len(sections.get(f"Package {name}@{pkg.get('version')}", "")) < 300:
                return None
    return notices


def _h5web_tags(enable: bool) -> tuple[str, str, str]:
    """The inline H5Web script, its style and its notices section. The bundle is third-party code,
    so it is embedded only together with its complete notices file (``h5web.txt``); without that
    the report falls back to loading H5Web from a CDN at view time."""
    if not enable:
        return "", "", ""
    d = _h5web_bundle_dir()
    notices = _h5web_notices(d) if d else None
    if notices is None:
        return "", "", ""                 # template falls back to CDN
    with open(os.path.join(d, "h5web_bundle.js"), encoding="utf-8") as f:
        js = f.read()
    css = ""
    css_path = os.path.join(d, "h5web_styles.css")
    if os.path.exists(css_path):
        with open(css_path, encoding="utf-8") as f:
            css = f.read()                # the template's own <style> element holds it
    section = ('<details id="third-party-notices" class="notices">'
               "<summary>Third-party notices for the embedded H5Web viewer</summary>"
               "<p>This file includes H5Web and its dependencies, which are distributed under "
               "the licences below.</p>"
               f"<pre>{_html.escape(notices)}</pre></details>")
    return f"<script>{js}</script>", css, section


def _embed_h5(named_paths: Sequence[tuple[str, str]]
              ) -> tuple[dict[str, str], list[str]]:
    """(tab name, path) pairs -> {name: b64}, keyed by the report's collision-free tab names so
    the H5Web selector and tabs cannot desynchronize."""
    out: dict[str, str] = {}
    skipped: list[str] = []
    total = 0
    for name, p in named_paths:
        if not p.endswith((".h5", ".hdf5")):
            skipped.append(f"{name} (not HDF5)")
            continue
        sz = os.path.getsize(p)
        if sz > _MAX_EMBED_FILE or total + sz > _MAX_EMBED_TOTAL:
            skipped.append(f"{name} ({sz >> 20} MiB)")
            continue
        total += sz
        while name in out:                   # belt: never clobber
            name += "~"
        with open(p, "rb") as f:
            out[name] = base64.b64encode(f.read()).decode("ascii")
    return out, skipped


def _json_for_script(v: Any) -> str:
    return json.dumps(v, separators=(",", ":"), default=str).replace("<", "\\u003c")


_template_cache: str | None = None


def _template() -> str:
    global _template_cache
    if _template_cache is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "report_template.html"), encoding="utf-8") as f:
            _template_cache = f.read()
    return _template_cache


def render_html(report: dict[str, Any], h5_paths: Sequence[str] = (),
                embed_h5: bool = True, h5web: bool = True) -> str:
    """Render a report dict (see :func:`build_report`) to standalone HTML."""
    names = [f["name"] for f in report.get("files", [])]
    pairs = list(zip(names, h5_paths)) if len(names) == len(h5_paths) \
        else [(os.path.splitext(os.path.basename(p))[0], p)
              for p in h5_paths]
    embedded, skipped = _embed_h5(pairs) if (embed_h5 and h5web) else ({}, [])
    js, css, notices = _h5web_tags(h5web and bool(embedded))
    values = {
        "TITLE": _html.escape(str(report.get("title", ""))),
        "GENERATED": _html.escape(report.get("generated", "")),
        "H5WEB_CSS": css,
        "REPORT_JSON": _json_for_script(report),
        "H5_JSON": _json_for_script({"files": embedded, "skipped": skipped}),
        "H5WEB_JS": js,
        "NOTICES": notices,
    }
    # One pass, so a marker-like string inside an inserted value is never replaced again.
    return re.sub(r"%%([A-Z0-9_]+)%%", lambda m: values.get(m.group(1), m.group(0)), _template())


def report_html(paths: Sequence[str] | str, out: str | None = None,
                title: str | None = None, atol: float | None = None,
                rtol: float | None = None, embed_h5: bool = True,
                h5web: bool = True) -> str:
    """Build, render and optionally write a report: the output path with ``out``, else the HTML."""
    plist = [paths] if isinstance(paths, str) else list(paths)
    rep = build_report(plist, title=title, atol=atol, rtol=rtol)
    html_text = render_html(rep, h5_paths=plist, embed_h5=embed_h5,
                            h5web=h5web)
    if out is None:
        return html_text
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html_text)
    return os.path.abspath(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m kernelbox.report",
        description="Self-contained HTML accuracy report for authored kernel "
                    "case files (.h5): got_* vs expected_* error landscapes, "
                    "with an embedded H5Web browser.")
    ap.add_argument("paths", nargs="+", help="case .h5 files (order = tabs)")
    ap.add_argument("-o", "--out", help="output HTML path (default: "
                    "<first-case>_report.html)")
    ap.add_argument("--stdout", action="store_true",
                    help="print the HTML to stdout instead of writing a file")
    ap.add_argument("--title")
    ap.add_argument("--atol", type=float, help="override the recorded atol")
    ap.add_argument("--rtol", type=float, help="override the recorded rtol")
    ap.add_argument("--no-embed-h5", action="store_true",
                    help="skip embedding raw .h5 bytes (smaller file, "
                    "no H5Web tab)")
    args = ap.parse_args(argv)
    embed = not args.no_embed_h5
    if args.stdout:
        sys.stdout.write(report_html(args.paths, title=args.title,
                                     atol=args.atol, rtol=args.rtol,
                                     embed_h5=embed, h5web=embed))
        return 0
    out = args.out or (os.path.splitext(args.paths[0])[0] + "_report.html")
    p = report_html(args.paths, out=out, title=args.title, atol=args.atol,
                    rtol=args.rtol, embed_h5=embed, h5web=embed)
    print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
