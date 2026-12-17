"""Judging outputs: the compare verdict, tier-2 numscope evidence and expected
references."""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from numbers import Real
from typing import Optional, Tuple

from rsi_core import exact_ints

from ... import acceptance
from ...abi import ELEM_BYTES
from .. import run_outcome
from ..validate import _OpConfig, refuse
from .base import RUN_DEFAULT_TOL
from .readback import run_side_payload
from .plan_layers import probe_names

_MAX_SHARE = 1.7976931348623157e308    # the largest double: an overflowing relative error


# Integer elems are compared in integer math: float64 keeps 53 mantissa bits, so
# two distinct 64-bit integers can read as equal.
_INT_ELEMS = frozenset({"i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"})


def _wire_int(v):
    """KernelBox sends integers past 2**53-1 as decimal strings."""
    if isinstance(v, str) and 1 <= len(v) <= 41:
        digits = v[1:] if v[0] == "-" else v
        if len(digits) <= 40 and digits.isdecimal():
            return int(v)
    return v


def _beyond_tol(ref: float, out: float, atol: float, rtol: float) -> bool:
    """|out - ref| > atol + rtol*|ref| when finite; a non-finite value agrees only with itself, and
    two finite values whose difference overflows are beyond any bound (KernelBox's
    compare_tensors, the whole-buffer twin, judges alike)."""
    if math.isnan(ref) or math.isnan(out):
        return not (math.isnan(ref) and math.isnan(out))
    if math.isinf(ref) or math.isinf(out):
        return ref != out
    d = abs(out - ref)
    return math.isinf(d) or d > atol + rtol * abs(ref)


def _digest_ok(d, nbytes: int) -> bool:
    return (isinstance(d, dict) and isinstance(d.get("sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", d["sha256"]) is not None
            and isinstance(d.get("nbytes"), int)
            and not isinstance(d.get("nbytes"), bool) and d["nbytes"] == nbytes > 0)


def _readback_values(side: dict, elem, count: int):
    """Validate the entire window and return its numbers and whether they are all plain floats.

    Only a wire integer that needs converting requires a copy. The original record
    stays intact and the comparison can use the exact integer we already checked.
    """
    values = side.get("values")
    if elem is not None and not isinstance(elem, str):
        return None
    if not isinstance(values, (list, tuple)) or side.get("elem", elem) != elem:
        return None
    rb = side.get("read_back", len(values))
    if not _count(rb) or rb != len(values) or rb > count:
        return None
    if elem in _INT_ELEMS:
        bits = int(elem[1:])
        lo = -(1 << (bits - 1)) if elem.startswith("i") else 0
        hi = lo + (1 << bits)
        decoded = None
        for i, value in enumerate(values):
            if type(value) is not int:
                value = _wire_int(value)
                if type(value) is not int:
                    return None
                if decoded is None:
                    decoded = list(values)
                decoded[i] = value
            if not lo <= value < hi:
                return None
        return (values if decoded is None else decoded), False
    else:
        floats = True
        for value in values:
            if type(value) is float:
                continue
            floats = False
            # Saved records can carry numbers as strings. Explicit infinities
            # are valid, but an overflowing decimal must not become one.
            if isinstance(value, bool) or not isinstance(value, (Real, str)):
                return None
            try:
                x = float(value)
            except (ValueError, OverflowError):
                return None
            if math.isinf(x) and isinstance(value, str):
                if value.strip().lower().lstrip("+-") not in ("inf", "infinity"):
                    return None
        return values, floats


def _readback_layout(meta: dict, *sides, allow_undeclared=False):
    """Return the common count, validated windows and whether every value is a plain float."""
    counts = [o["count"] for o in (meta, *sides) if "count" in o]
    elems = [o["elem"] for o in (meta, *sides) if o.get("elem")]
    if not counts and allow_undeclared:
        # Older stored comparisons carried two complete arrays without a count.
        if not all(isinstance(o.get("values"), (list, tuple)) for o in sides):
            return None, (), False
        counts = [len(o["values"]) for o in sides]
    if not counts or not all(_count(n) and n > 0 and n == counts[0] for n in counts):
        return None, (), False
    elem = elems[0] if elems else None
    windows = []
    floats = True
    for o in sides:
        window = _readback_values(o, elem, counts[0])
        if window is None:
            return None, (), False
        windows.append(window[0])
        floats = floats and window[1]
    return counts[0], windows, floats


def _readback_count(meta: dict, *sides, allow_undeclared=False) -> Optional[int]:
    """The size of the same buffer on both sides, or None on conflicting evidence."""
    return _readback_layout(meta, *sides, allow_undeclared=allow_undeclared)[0]


#: compare_outputs' default predicate: judge rows as a pin does, every written buffer included
#: (acceptance.judged_as_output), so a caller that names no predicate gets the strictest rows
AS_PINNED: dict = {}


def judged_row(m: dict, predicate) -> bool:
    """Whether a verdict under ``predicate`` judges the buffer of meta ``m`` (acceptance.evaluate's
    own skips: a read-only input, a probe, or a not_judged buffer with no pin)."""
    return (acceptance.judged_as_output(m, predicate) and not m.get("probe")
            and not (m.get("not_judged") and predicate is None))


def compare_outputs(rr0, rr1, meta: list, tol_by_param=None, *,
                     strict_whole: bool = False, predicate=AS_PINNED, not_sent=()) -> list:
    """Per-buffer verdict of two runs' readback, side 0 the reference.

    Fields: atol/rtol (plan tol, else 1e-5), n_diff, n_bad, within_tol, first_diffs (the first 3),
    worst. NaN agrees only with NaN and an infinity only with the same infinity, as on the GPU
    server (compare_tensors); a NaN pair differs only in its bits. Integer buffers are compared in exact integer
    math, and past 2**52 any unequal pair is bad, as on the worker. `compared` is "full",
    "digest+window" (both sides carry the worker's whole-buffer digest, which decides `identical`)
    or "window"; `strict_whole` never calls a window identical. A not_judged buffer is
    listed and judged nothing.

    A buffer the verdict judges under ``predicate`` (the run's pin, None without one) that
    compared only a window, with neither whole-buffer digests nor KernelBox's whole compare to
    vouch for the rest, is ``unverified_beyond_window``: never identical or within tolerance, so
    its verdict is unverified, and a difference inside the window still fails.

    Where KernelBox compared every element of a buffer with side 0's on the GPU
    (``rr1.whole_compare``, :func:`_apply_whole`), its verdict stands for the whole buffer:
    `compared` "full", `judged_elements` the buffer's count, `whole_by` "kernelbox". Where it was
    asked and could not, `whole_unavailable` says why and the window rules stand; a judged buffer
    with no window at all (read_back 0, as a ``compare: "summary"`` run allows) is then
    ``unverified_beyond_window``, and so is one that neither side read back and nothing was asked
    to judge whole, except a buffer of ``not_sent``, which the reference takes no parameter for
   : it has no row, and the verdict names it (_name_not_sent)."""
    whole = getattr(rr1, "whole_compare", None) or {}
    out = []
    for pos, m in enumerate(meta):
        # Reference binding excludes this name before dispatch. Its absence
        # is intentional and _name_not_sent records it in the verdict.
        if m.get("name") in not_sent:
            continue
        o0 = rr0.outputs[pos] if pos < len(rr0.outputs) else None
        o1 = rr1.outputs[pos] if pos < len(rr1.outputs) else None
        judged = m.get("kind", "buffer") == "buffer" and judged_row(m, predicate)
        conflict = None
        count = None
        if o0 is not None and o1 is not None:
            if isinstance(o0, dict) and isinstance(o1, dict):
                count, windows, floats = _readback_layout(m, o0, o1, allow_undeclared=True)
            if count is None:
                conflict = "the read-back values, element types or counts do not fit the buffers"
        elif (o0 is None) != (o1 is None):
            conflict = "only one side returned the buffer"
        if o0 is None or o1 is None or conflict:
            w = whole.get(pos)
            if not m.get("not_judged") and (judged or conflict or (
                    o0 is None and o1 is None and isinstance(w, dict))):
                # nothing read back: every element judged on the GPU server all the same, or a
                # judged buffer nothing was asked to judge whole (side 0 did not run beside it)
                t = (tol_by_param or {}).get(pos) or {}
                # the row says what the window's row would: a pin judges a written "input"
                ent = {"param": pos, "name": m["name"], "role": m.get("role"),
                       **{k: m[k] for k in ("sig_role", "probe", "measured") if m.get(k)},
                       "elem": m.get("elem"), "read_back": 0, "identical": None,
                       "atol": float(t.get("atol", RUN_DEFAULT_TOL)),
                       "rtol": float(t.get("rtol", RUN_DEFAULT_TOL))}
                if "count" in m:
                    ent["count"] = m["count"]
                if conflict:
                    ent["whole_unavailable"] = conflict
                elif not isinstance(w, dict):
                    ent["whole_unavailable"] = ("nothing read it back, and the GPU server was not "
                                                "asked to judge it whole")
                elif isinstance(w.get("ok"), bool):
                    _apply_whole(ent, w, False)
                else:
                    ent["whole_unavailable"] = str(w.get("error") or "the GPU server returned "
                                                   "no verdict for it")[:300]
                if ent.get("whole_by"):
                    if strict_whole and ent["atol"] == 0 and ent["rtol"] == 0 \
                            and ent["identical"] is not True:
                        ent["within_tol"] = False
                else:
                    # judged and read none of: a buffer the GPU server could not judge either (a
                    # compare: "summary" run on an older KernelBox, say) or was not asked to reads
                    # unverified, never left out of the verdict
                    ent.update(identical=False, within_tol=False, compared="none",
                               unverified_beyond_window=True)
                out.append(ent)
                continue
            if m.get("not_judged"):
                out.append({"param": pos, "name": m["name"], "role": m.get("role"),
                            "elem": m.get("elem"), "read_back": 0, "identical": None,
                            "compared": "none", "not_judged": m["not_judged"]})
            continue
        t = (tol_by_param or {}).get(pos) or {}
        atol = float(t.get("atol", RUN_DEFAULT_TOL))
        rtol = float(t.get("rtol", RUN_DEFAULT_TOL))
        va, vb = windows
        elem = o0.get("elem") or o1.get("elem") or m.get("elem")
        is_int = elem in _INT_ELEMS
        n = min(len(va), len(vb))
        first = None
        n_diff = n_bad = 0
        first_diffs = []
        worst = None
        max_abs = 0.0
        max_abs_int = 0  # an integer buffer's exact max |out - ref|
        all_int = is_int  # exact only while every pair is two ints
        max_rel = 0.0     # over nonzero references, as KernelBox's compare_tensors
        zero_ref = 0      # pairs that differ from a zero reference, which have no relative error
        # every pair of a float buffer at once, the same numbers as the loop
        whole_float = None if is_int else _float_pairs(va, vb, n, atol, rtol, floats)
        if whole_float is not None:
            first, n_diff, n_bad, first_diffs, worst, max_abs, max_rel, zero_ref = whole_float
        skip_equal = is_int and atol >= 0 and rtol >= 0
        for i in range(n if whole_float is None else 0):
            x, y = va[i], vb[i]
            if is_int:
                if skip_equal and x == y:
                    if worst is None:
                        worst = {"idx": i, "ref": x, "out": y, "abs": 0, "rel": 0.0}
                    continue
                differs = x != y
                di = abs(y - x)
                d = float(di)
                if differs and d == 0.0:
                    d = 1.0
                r = _rel(d, x)
                # int vs float compares exactly, so this threshold stays honest past 2**53.
                huge = abs(x) > 2 ** 52 or abs(y) > 2 ** 52
                bad = (di > atol + rtol * abs(x)) or (differs and huge)
                if di > max_abs_int:
                    max_abs_int = di
                fx, fy = x, y
                ad = di
            else:
                all_int = False
                # +0.0 == -0.0 to Python, but bit-identical means bits (1/x and copysign see them).
                zdiff = (x == y and x == 0.0 and isinstance(x, float)
                         and isinstance(y, float)
                         and math.copysign(1.0, x) != math.copysign(1.0, y))
                fx, fy = float(x), float(y)
                # NaN against NaN agrees, as equal infinities do (compare_tensors and _beyond_tol
                # alike), so it stretches no pinned max_abs or max_rel; it differs only when its
                # bits do (a payload or a sign), as +0.0 against -0.0 does
                both_nan = math.isnan(fx) and math.isnan(fy)
                differs = ((struct.pack("<d", fx) != struct.pack("<d", fy)) if both_nan
                           else (x != y or zdiff))
                if math.isfinite(fx) and math.isfinite(fy):
                    d = abs(fy - fx)
                    r = _rel(d, fx)
                else:
                    d = r = (0.0 if (x == y or both_nan) else float("inf"))
                bad = _beyond_tol(fx, fy, atol, rtol)
                ad = d
            if differs:
                if first is None:
                    first = i
                n_diff += 1
                if len(first_diffs) < 3:
                    first_diffs.append({"idx": i, "ref": fx, "out": fy, "abs": ad, "rel": r})
            if bad:
                n_bad += 1
            if d > max_abs:
                max_abs = d
            if r is None:
                zero_ref += 1
            elif r > max_rel:
                max_rel = r
            if worst is None or ad > worst["abs"]:
                worst = {"idx": i, "ref": fx, "out": fy, "abs": ad, "rel": r}
        ent = {"param": pos, "name": meta[pos]["name"],
               "role": meta[pos].get("role"),
               **({"sig_role": meta[pos]["sig_role"]}
                  if meta[pos].get("sig_role") else {}),
               **({"probe": True} if meta[pos].get("probe") else {}),
               **({"measured": meta[pos]["measured"]}
                  if meta[pos].get("measured") else {}),
               "elem": elem, "read_back": n,
               "identical": first is None,
               "first_diff_index": first,
               "max_abs_diff": max_abs, "max_rel_diff": max_rel,
               **({"zero_ref_diffs": zero_ref} if zero_ref else {}),
               # exact, for a pinned max_abs past 2**53
               **({"max_abs_diff_int": max_abs_int} if all_int else {}),
               "atol": atol, "rtol": rtol,
               "n_diff": n_diff, "n_bad": n_bad,
               "within_tol": n_bad == 0,
               "first_diffs": first_diffs}
        d0, d1 = o0.get("digest"), o1.get("digest")
        nbytes = count * ELEM_BYTES.get(elem, 0)
        both = _digest_ok(d0, nbytes) and _digest_ok(d1, nbytes)
        if both:
            ent["digest"] = {"side0": d0.get("sha256"), "side1": d1.get("sha256"),
                             "nbytes": d0.get("nbytes")}
            ent["digest_equal"] = (d0.get("sha256") == d1.get("sha256")
                                   and d0.get("nbytes") == d1.get("nbytes"))
            # NaNs and signed zeros were compared by bits above. A differing
            # readback contradicts an equal digest, so the digest cannot vouch
            # for the tail or erase the difference in front of us.
            if ent["digest_equal"] and first is not None:
                both = False
                ent["digest_conflict"] = True
        if n == count:
            ent["compared"] = "full"
            if both and not ent["digest_equal"] and first is None:
                # the values compare equal and the bytes do not (NaN
                # payloads, signed zeros the value path cannot see)
                ent.update(identical=False, bits_differ=True)
            # Equal integer values have only one encoding. Even for floats,
            # a worker's value mismatch cannot be a mere change of NaN bits.
            w = whole.get(pos)
            if first is None and ((is_int and ent.get("bits_differ"))
                                  or (isinstance(w, dict) and _reports_difference(w, is_int))):
                ent.update(identical=False, within_tol=False,
                           comparison_conflict="the equal full readbacks contradict the worker's "
                                               "comparison or whole-buffer digests")
        elif both:
            ent["compared"] = "digest+window"
            ent["count"] = count
            same = ent["digest_equal"]
            if not same and first is None:
                ent.update(identical=False, differs_beyond_window=True,
                           within_tol=False, n_diff=None, n_bad=None)
            elif not same:
                ent.update(identical=False, within_tol=False, tail_unverified=True)
        else:
            ent["compared"] = "window"
            ent["count"] = count
            # Only the first values came back, and no whole-buffer digest vouches for the rest
            # (a packed member has none, nor does a run under readback_storage "selected"): a
            # window is no pass for a judged buffer, and KernelBox's whole compare below, where
            # it judged every element, clears the mark. A read-only input is never judged, so
            # its row keeps what its window says.
            if strict_whole or meta[pos].get("read_back_cut") \
                    or judged_row(meta[pos], predicate):
                ent.update(identical=False, within_tol=False, unverified_beyond_window=True)
        if pos in whole and ent["compared"] != "full":
            # a window that read the whole buffer back judged every element exactly already
            _apply_whole(ent, whole[pos], both)
        if strict_whole and atol == 0 and rtol == 0 and ent["identical"] is not True:
            # A replay's zero tolerance is bit-exactness: -0.0 vs +0.0, or two NaN
            # payloads, are within no tolerance there.
            ent["within_tol"] = False
        if worst is not None and not ent.get("whole_by"):
            ent["worst"] = worst
        nj = meta[pos].get("not_judged")
        if nj:
            nf = sum(1 for v in vb[:n] if isinstance(v, float) and not math.isfinite(v))
            ent["not_judged"] = (f"{nj}; NaN/Inf not judged either"
                                 + (f" ({nf} in the {n} read back)" if nf else ""))
        if meta[pos].get("shape"):
            ent["shape"] = [int(v) for v in meta[pos]["shape"]]
        out.append(ent)
    return out


def _rel(d, ref):
    """``d`` as a share of ``ref``: |out - ref| / |ref|, or None for a difference from a zero
    reference, which has no share. KernelBox's compare_tensors and report.py use the same rule:
    max_rel covers nonzero references, zero_ref_diffs counts the rest, and a max_rel limit needs
    both. A subnormal reference divides by its own value, and a finite share that overflows reads as
    the largest double, as on the worker, because strict JSON has no inf."""
    if ref != 0:
        return d / abs(ref) if d == math.inf else min(d / abs(ref), _MAX_SHARE)
    return 0.0 if d == 0 else None


def _float_pairs(va, vb, n: int, atol: float, rtol: float, floats=False):
    """:func:`compare_outputs`' loop over a float buffer's ``n`` pairs, in numpy: ``(first, n_diff,
    n_bad, first_diffs, worst, max_abs, max_rel, zero_ref_diffs)`` with the loop's numbers to the bit. None when a
    value is not a Python float (an int or a string in a stored record), so the loop judges it."""
    from itertools import islice
    if n <= 0 or not floats and (
            set(map(type, islice(va, n))) != {float} or set(map(type, islice(vb, n))) != {float}):
        return None
    import numpy as np
    x = np.fromiter(va, np.float64, n)
    y = np.fromiter(vb, np.float64, n)
    # Bit differences include the signs of zeros and the payloads of NaNs.
    # The first pair wins the tie for the worst error on an equal buffer.
    at = np.flatnonzero(x.view(np.uint64) != y.view(np.uint64))
    if not at.size and atol >= 0 and rtol >= 0:
        return (None, 0, 0, [], {"idx": 0, "ref": va[0], "out": vb[0], "abs": 0.0, "rel": 0.0}, 0.0, 0.0, 0)
    with np.errstate(all="ignore"):
        nan_x, nan_y = np.isnan(x), np.isnan(y)
        both_nan = nan_x & nan_y
        finite = np.isfinite(x) & np.isfinite(y)
        diff = np.abs(y - x)
        ax = np.abs(x)
        d = np.where(finite, diff, np.where((x == y) | both_nan, 0.0, np.inf))
        # a share of a nonzero reference only (_rel); a zero reference's difference is counted
        zero_ref = finite & (ax == 0) & (diff > 0)
        r = np.where(finite, np.where(ax != 0, np.minimum(diff / np.where(ax != 0, ax, 1.0),
                                                          _MAX_SHARE), 0.0), d)
        bad = np.where(nan_x | nan_y, ~both_nan,
                       np.where(np.isinf(x) | np.isinf(y), x != y,
                                np.isinf(diff) | (diff > atol + rtol * ax)))

    def row(i):
        i = int(i)
        return {"idx": i, "ref": float(x[i]), "out": float(y[i]), "abs": float(d[i]),
                "rel": None if zero_ref[i] else float(r[i])}
    return (int(at[0]) if at.size else None, int(at.size), int(np.count_nonzero(bad)),
            [row(i) for i in at[:3]], row(np.argmax(d)),
            max(float(d.max()), 0.0), max(float(r.max()), 0.0), int(np.count_nonzero(zero_ref)))


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _nonfinite_conflict(w: dict) -> bool:
    """A match requires equal NaN and infinity counts and no mismatched positions."""
    for key in ("nan", "inf"):
        counts = w.get(key, {})
        if not isinstance(counts, dict):
            return True
        if any(not _count(counts[k]) for k in ("actual", "expected", "mismatch") if k in counts):
            return True
        if counts.get("mismatch") or counts.get("actual") != counts.get("expected"):
            return True
    return False


def _reports_difference(w: dict, bits: bool) -> bool:
    """Even a partial report of a miss contradicts an otherwise identical buffer."""
    return (w.get("ok") is False or _nonfinite_conflict(w)
            or (bits and _count(w.get("bits_diff")) and w["bits_diff"] > 0)
            or any(type(v) in (int, float) and v > 0 for v in (
                w.get("failed_elements"), w.get("n_diff"), w.get("unbounded"),
                w.get("nonfinite_mismatch"), w.get("max_abs"), w.get("max_rel"),
                _wire_int(w.get("max_abs_int")))))


def _decode_maximum(w: dict) -> dict:
    """Only MCP's own decimal spelling of a large integer is an exact maximum."""
    value = w.get("max_abs_int")
    if isinstance(value, str):
        n = _wire_int(value)
        if exact_ints.is_big(n) and 0 < n <= 2**53 and str(n) == value:
            return dict(w, max_abs_int=n)
    return w


def _worker_pass_problem(w: dict, dtype: str, atol: float, rtol: float) -> Optional[str]:
    """Check the statistics a worker supplied, including on an expected output.

    Older workers omitted some statistics. When present they must agree
    with a pass. Signed zeros and NaN payloads can change only float bits.
    """
    diff, bits = w.get("n_diff"), w.get("bits_diff")
    if _nonfinite_conflict(w):
        return "the worker's NaN or infinity counts contradict its reported match"
    if not acceptance.errors_allow_pass(w.get("max_abs", 0), w.get("max_rel", 0), atol, rtol):
        return "the worker's maximum error contradicts a tolerance pass"
    if diff == 0 and (w.get("max_abs", 0) or w.get("max_rel", 0)):
        return "the worker reported a nonzero error on equal values"
    if diff and w.get("max_abs") == 0:
        return "the worker reported a zero error on unequal values"
    if diff and (w.get("exact") is True or (atol == 0 and rtol == 0)):
        return "the worker reported a value difference on an exact match"
    if dtype == "int":
        if diff is not None and bits is not None and diff != bits:
            return "the worker's integer value and bit difference counts disagree"
        if "max_abs_int" in w and (not acceptance.integer_maxima_agree(
                w["max_abs_int"], w.get("max_abs")) or w["max_abs_int"] > 2**53):
            # KernelBox fails any unequal pair past 2**52 and returns no exact maximum.
            return "the worker did not confirm an exact integer maximum for its pass"
    return None


def _understates_error(ent: dict, w: dict) -> bool:
    """A whole-buffer maximum bounds even an error within the plan's tolerance.

    A pin can still reject that error. A worker with an inexact integer
    maximum already refuses such a pin and its rounded maxima need not agree.
    """
    if w["unbounded"] or (w.get("dtype_class") == "int" and w.get("max_abs_int") is None):
        return False
    # a KernelBox without zero_ref_diffs divided by max(|ref|, 1e-30), so its max_rel can read
    # below the window's for a reference under 1e-30; _apply_whole keeps the larger then
    new_rel = "zero_ref_diffs" in w
    for src, dst in (("max_abs", "max_abs_diff"), ("max_rel", "max_rel_diff"),
                     ("max_abs_int", "max_abs_diff_int")):
        if src == "max_rel" and not new_rel:
            continue
        v = w.get(src)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if v < ent.get(dst, 0) or (src != "max_rel" and w["n_diff"] and v == 0):
                return True
    zero_ref = w.get("zero_ref_diffs")
    return _count(zero_ref) and zero_ref < ent.get("zero_ref_diffs", 0)


def _apply_whole(ent: dict, w: dict, both_digests: bool) -> None:
    """One compare row with KernelBox's verdict over every element (its ``outputs[].reference``
    entry, ``_run_returns.compare_tensors``, the definition of close the window used) in place of
    the window's. A verdict that is missing, malformed or contradicts the window is no verdict:
    ``whole_unavailable`` says why and the window's rules stand."""
    if not isinstance(w, dict):
        ent["whole_unavailable"] = "the GPU server returned no verdict for it"
        return
    w = _decode_maximum(w)
    numel, n_bad, n_diff = w.get("numel"), w.get("failed_elements"), w.get("n_diff")
    bits, unbounded = w.get("bits_diff"), w.get("unbounded")
    nonfinite = w.get("nonfinite_mismatch", 0)
    dtype = "int" if ent.get("elem") in _INT_ELEMS else "float"
    count = ent.get("count")
    # Even an incomplete report of a mismatch rules out falling back to
    # equal digests as proof that the unseen elements are identical.
    digest_conflict = both_digests and (
        (_count(bits) and ent["digest_equal"] != (bits == 0))
        or (ent["digest_equal"] and _reports_difference(w, bits=True)))
    if digest_conflict:
        ent.update(identical=False, within_tol=False, unverified_beyond_window=True,
                   digest_conflict=True)
        if not ent["digest_equal"]:
            ent["bits_differ"] = True
    if w.get("error") or not isinstance(w.get("ok"), bool):
        why = w.get("error") or "the GPU server returned no verdict for it"
    elif not all(_count(v) for v in (numel, n_bad, n_diff, bits, unbounded, nonfinite)) \
            or not (nonfinite <= unbounded <= n_bad <= n_diff <= bits <= numel) or numel == 0 \
            or w.get("dtype_class", dtype) != dtype \
            or (w["ok"] is True) != (n_bad == 0) \
            or ("count" in ent and (not _count(count) or numel != count)) \
            or numel < ent.get("read_back", 0) \
            or not isinstance(w.get("worst", []), list):
        why = "the GPU server's verdict over the whole buffer was malformed"
    elif w["ok"] and (problem := _worker_pass_problem(w, dtype, ent["atol"], ent["rtol"])):
        why = problem
    elif _count(ent.get("n_bad")) and ent["n_bad"] > n_bad:
        # one definition on both sides: the window cannot hold more misses than the buffer
        why = (f"the GPU server's verdict counts {n_bad} element(s) beyond the tolerance and the "
               f"read-back window alone {ent['n_bad']}")
    elif _count(ent.get("n_diff")) and ent["n_diff"] > bits:
        why = "the read-back window alone has more bit differences than the GPU server reported"
    elif w.get("dtype_class") == "int" and w.get("max_abs_int") is not None and not (
            acceptance.integer_maxima_agree(w["max_abs_int"], w.get("max_abs"))):
        why = "the GPU server's integer and floating maximum absolute differences disagree"
    elif _understates_error(ent, w):
        why = "the GPU server's maximum error is smaller than the known differences"
    elif digest_conflict:
        why = "the GPU server's bit comparison disagrees with the whole-buffer digests"
    else:
        why = None
    if why is not None:
        if not (ent.get("compared") == "full" and ent.get("identical") is not None):
            # a window that read the whole buffer back judged every element already
            ent["whole_unavailable"] = str(why)[:300]
        return
    for k in run_outcome.UNCOVERED:       # the window's marks of a part never value-compared
        ent.pop(k, None)
    first = _first_diffs_from_worker(w.get("first")) or []
    worst = _first_diffs_from_worker((w.get("worst") or [])[:1]) or []
    ent.update(compared="full", count=numel, judged_elements=numel, whole_by="kernelbox",
               n_bad=n_bad, n_diff=n_diff, within_tol=n_bad == 0, first_diffs=first,
               max_abs_index=w.get("max_abs_index"), max_rel_index=w.get("max_rel_index"))
    # a newer KernelBox's summary (run_cubin_compare_summary): the RMS of the differences, and
    # each row's argmax where a compare: "summary" run asked for it
    if isinstance(w.get("rms_err"), (int, float)) and not isinstance(w.get("rms_err"), bool):
        ent["rms_err"] = float(w["rms_err"])
    if isinstance(w.get("argmax_match"), dict):
        ent["argmax_match"] = w["argmax_match"]
    window_rel = ent.get("max_rel_diff")
    for k, src in (("max_abs_diff", "max_abs"), ("max_rel_diff", "max_rel")):
        v = w.get(src, 0.0 if n_diff == 0 else None)
        # a NaN or infinite difference that fails is an infinite one, as in the window
        ent[k] = math.inf if unbounded else acceptance.reported_error(v)
    if "zero_ref_diffs" not in w and isinstance(window_rel, float) and window_rel > ent["max_rel_diff"]:
        ent["max_rel_diff"] = window_rel        # an older KernelBox's floored share (_understates_error)
    # max_rel_diff leaves out differences from a zero reference; an older KernelBox did not count
    # them, so the window's count stands then
    if _count(w.get("zero_ref_diffs")):
        ent.pop("zero_ref_diffs", None)
        if w["zero_ref_diffs"]:
            ent["zero_ref_diffs"] = w["zero_ref_diffs"]
    if worst and worst[0]["abs"] > 0:
        ent["worst"] = worst[0]
    else:
        ent.pop("worst", None)
    ent.pop("max_abs_diff_int", None)
    if w.get("dtype_class") == "int":
        exact = w.get("max_abs_int")
        if _count(exact):
            # exact, for a pinned max_abs past 2**53
            ent["max_abs_diff_int"] = exact
        else:
            # a pair past 2**52 differs: neither maximum is exact, so a pinned one refuses
            ent["inexact_int"] = True
    if n_diff == 0 or n_bad == 0:
        # the first difference, when the first entries are not the misses
        ent["first_diff_index"] = first[0]["idx"] if first else None
    if both_digests:
        same = ent.get("digest_equal") is True
        ent["identical"] = same
        if not same and n_diff == 0:
            # the values agree and the bytes do not (NaN payloads, signed zeros)
            ent["bits_differ"] = True
    else:
        # bit identity, which value equality is not (signed zeros, NaN payloads)
        ent["identical"] = bits == 0
        if bits and n_diff == 0:
            ent["bits_differ"] = True


# Tier 2: numscope evidence over the raw readback (docs/ACCEPTANCE.md). A
# predicate carrying one of these keys is the recorded opt-in for it.
_TIER2_KEYS = ("max_ulp", "exact_pct")
# Readback elem -> numpy dtype of the values; bf16 arrives widened to exact f32.
_HOST_EXPECTED_DTYPE = {"f32": "float32", "f64": "float64", "f16": "float16", "i32": "int32",
                        "u32": "uint32", "i64": "int64", "u64": "uint64", "i16": "int16",
                        "u16": "uint16", "i8": "int8", "u8": "uint8"}
_NS_NUMPY_DTYPE = {**_HOST_EXPECTED_DTYPE, "bf16": "float32"}
# Readback elem -> the ULP grid (integers go to compare_exact). A wrong bf16 grid
# is off by 16 mantissa bits.
_NS_GRID_DTYPE = {"f16": "float16", "bf16": "bfloat16", "f32": "float32", "f64": "float64"}


def tier2_wanted(predicate, names) -> bool:
    if not isinstance(predicate, dict):
        return False
    for n in names:
        tol = acceptance._resolve_tol(predicate, n) or {}
        if any(k in tol for k in _TIER2_KEYS):
            return True
    return False


def _pinned_plan_refusal(args_spec: list, meta: list):
    """Refuse a pin that cannot identify and judge every written buffer."""
    # A tensor map can write a buffer that has no pointer in the signature.
    # The historical input default cannot tell us whether the kernel stores to it.
    unknown = [repr(m.get("name")) for a, m in zip(args_spec, meta)
               if (a.get("hidden") or m.get("hidden"))
               and m.get("role") != "output" and m.get("declared_role") != "input"]
    if unknown:
        return refuse(409, "request", "hidden_role_under_pin",
                      f"The pinned predicate needs the role of [buffers] {', '.join(unknown)}. "
                      "A tensor map can write a buffer without a pointer parameter. "
                      "Nothing was launched.",
                      hint="List each written buffer in outputs or give its [buffers] entry "
                           "role = \"output\". Use role = \"input\" for a read-only buffer.")
    names = probe_names(args_spec, meta)
    if not names:
        return None
    return refuse(409, "request", "probe_under_pin",
                  f"plan probes {', '.join(names)} under a pinned predicate: the pin judges every "
                  "buffer the kernel writes, and a probe is never verified, so the verdict could "
                  "not judge them; nothing was launched",
                  hint="clear the predicate (ref_config {name, clear: true}) and carry the "
                       "tolerance in the plan's `tol`; or compare a build that writes no stamps. A "
                       "plan without the probes does not help: the pin still judges the stamp "
                       "buffer")


def _ref_supply_refusal(ref_binding, args_spec: list, meta: list, predicate, ref_vid):
    """(409, refusal) if a pin judges a written buffer the reference lacks a param for."""
    if predicate is None or not isinstance(ref_binding, dict):
        return None
    by_name = {m.get("name"): (a, m) for a, m in zip(args_spec, meta)}
    lost = [n for n in ref_binding.get("not_sent") or ()
            if n in by_name and by_name[n][0].get("kind") == "buffer"
            and acceptance.judged_as_output(by_name[n][1], predicate)]
    if not lost:
        return None
    return refuse(409, "resolve", "ref_cannot_supply",
                  "the pinned predicate judges every buffer the kernel writes, and the reference "
                  f"{ref_vid} takes no parameter {', '.join(map(repr, lost))}: it cannot supply "
                  "them, so the verdict could not judge them (fail closed); nothing was launched",
                  hint="clear the predicate (ref_config {name, clear: true}), carry the tolerance "
                       "in the plan's `tol`, and give that buffer `readback = 0` so the compare "
                       "lists it as not judged (a split-K workspace or semaphore the reference "
                       "never had); or rebuild the reference with the buffer and pin that (ref_set "
                       "{name, version})", ref_binding=ref_binding)


def _name_not_sent(verdict: dict, not_sent, args_spec: list, meta: list) -> None:
    """List each buffer the reference took no parameter for as not compared."""
    kinds = {m.get("name"): a.get("kind") for a, m in zip(args_spec, meta)}
    ev = verdict.setdefault("evaluated", {})
    for n in not_sent or ():
        if kinds.get(n) != "buffer" or n in ev:
            continue
        ev[n] = {"role": "not_sent", "skipped": True, "verified": False}
        verdict.setdefault("notes", []).append(
            f"{n}: the reference takes no parameter of that name, so it was not compared")


def _tier2_rows(compare_raw: list, predicate) -> list:
    """Tier-2 compare rows: judged ones; under a pin, a written buffer as its output."""
    if predicate is not None:
        return [dict(c, role="output")
                if acceptance.judged_as_output(c, predicate)
                and c.get("role") == "input" else c for c in compare_raw]
    return [c for c in compare_raw if not c.get("not_judged")]


def _sweep_predicate(cfg: _OpConfig, name: str, context):
    """A compare-sweep pair's predicate: the pinned ref's ref_config, only when the pair's reference is that pin
    (``context.against_pin``, a sweep or ref_compare with ``ref: "ref"``). The original, the stated twin or a saved
    version is judged by the plan's tolerances, as a run's compare against it is (docs/COMPARISONS.md section 6)."""
    if not getattr(context, "against_pin", False):
        return None
    from ...versions import ref_config_of
    _rcj = ref_config_of(cfg.data_dir, name)
    return (_rcj or {}).get("acceptance") if isinstance(_rcj, dict) else None


def _present_buffer_names(rr0, rr1, meta: list) -> list:
    """Meta names of every buffer position either side returned.

    As the evaluator's expected_outputs, a position one side dropped becomes a named
    refusal instead of a verdict certifying fewer buffers."""
    names = []
    for i in range(min(max(len(rr0.outputs), len(rr1.outputs)), len(meta))):
        o0 = rr0.outputs[i] if i < len(rr0.outputs) else None
        o1 = rr1.outputs[i] if i < len(rr1.outputs) else None
        if o0 is not None or o1 is not None:
            names.append(meta[i]["name"])
    return names


def _numscope_stem(name: str, salt: str, rr0, rr1, sampled: dict) -> str:
    """Stable report name (a re-run compare replaces it); `salt` splits same-named outputs."""
    h = hashlib.sha256(name.encode())
    h.update(b"\0" + salt.encode())
    for sha in (rr0.cubin_sha256, rr1.cubin_sha256):
        h.update(b"\0" + str(sha).encode())
    for bn in sorted(sampled):
        h.update(b"\0" + bn.encode() + b"\0" + str(sampled[bn]["read_back"]).encode())
    return h.hexdigest()[:16]


def lead_with_sanitizer(p: dict) -> dict:
    """A failed run's payload led by the sanitizer's cause when it found one; else unchanged."""
    san, head = p.get("sanitizer"), p.get("sanitizer_headline")
    if not (isinstance(san, dict) and san.get("status") == "errors"
            and san.get("faults") and isinstance(head, str) and head):
        return p
    tool = san.get("sanitizer_tool") or "compute-sanitizer"
    out = {"ok": False, "stage": "sanitizer", "code": "sanitizer_found",
           "error": f"{tool} found the cause: {head}",
           "hint": "sanitizer.faults has each fault on its SASS row and "
                   "source line; worker_error is the worker's own report"}
    for k, v in p.items():
        if k not in out and k != "error":
            out[k] = v
    out["worker_error"] = p.get("error")
    return out


def compare_side_labels(ref_meta, version_id, pid) -> dict:
    """What each compare side ran: the pinned reference or the original, and the current kernel."""
    vid = version_id or "unversioned"
    ref_vid = (ref_meta or {}).get("version_id")
    return {"original": (f"reference {ref_vid}" if ref_meta is not None
                         else f"original build {vid}"),
            "patched": f"current {vid}" + (f" patch p{pid}" if pid else "")}


def compare_build_note(cur_flags, ref_flags) -> Optional[str]:
    """A sentence when a side used --use_fast_math, else None: never fast-vs-fast in silence."""
    cf = "--use_fast_math" in (cur_flags or ())
    rf = "--use_fast_math" in (ref_flags or ())
    if not (cf or rf):
        return None
    who = ("both sides were" if cf and rf
           else "the current side was" if cf else "the reference side was")
    return (f"{who} built with --use_fast_math: expf, / and sqrt are approximate and denormals "
            "flush to zero; build a side with nvcc_flags: [\"--no-fast-math\"] for exact math")


def artifact_nvcc_flags(path: str):
    from ... import items
    try:
        # a version's artifact (run/prepare.py's reference side) is stored gzip-encoded
        flags = json.loads(items.read_payload(path)).get("nvcc_flags")
    except (OSError, ValueError, AttributeError):
        return None
    return flags if isinstance(flags, list) else None


def _numscope_tier2(cfg: _OpConfig, name: str, rr0, rr1, compare_raw: list,
                    salt: str = "", report_sink: Optional[list] = None,
                    data_words: str = "") -> Tuple[dict, Optional[dict]]:
    """Tier-2 numerical evidence for one compare -> (wire_block, report summary or None).

    In memory over the buffers the run returned. An absent or refusing engine is a
    reported {"stage": "unavailable"}, never an op failure: tier 1 is the contract. With
    ``report_sink`` (a list) the HTML report's inputs go into it, for the caller to publish as a
    capture of its run once the run is stored (:func:`publish_numscope_reports`); the report is
    rendered on its first open (``captures.numscope_html``). ``data_words``
    says in the report's header which input set the values come from."""
    def unavailable(why: str, **more):
        return {"stage": "unavailable", "why": why, **more}, None

    try:  # lazy: the engine lives in the canonical venv
        import numpy as np
        import numscope  # noqa: F401 - the engine itself, which captures.render_numscope runs
        from numscope import json_safe  # NaN/numpy-safe for allow_nan=False
    except Exception as e:
        from ...h5x import numscope_unavailable
        u = numscope_unavailable(e)
        return unavailable(u["error"], code=u["code"], hint=u["hint"])
    cand, ref, dtypes, sampled = {}, {}, {}, {}
    for c in compare_raw:
        # role None is an output everywhere
        if c.get("role") == "input":
            continue
        bn, pos, n = c["name"], c["param"], c["read_back"]
        npdt = _NS_NUMPY_DTYPE.get(c["elem"])
        o0 = rr0.outputs[pos] if pos < len(rr0.outputs) else None
        o1 = rr1.outputs[pos] if pos < len(rr1.outputs) else None
        if npdt is None or n <= 0 or o0 is None or o1 is None:
            continue
        if bn in cand:
            return unavailable(f"two compared buffers are both named {bn!r} "
                               "— per-output evidence could not be attributed")
        try:
            cand[bn] = np.asarray(o1["values"][:n], dtype=npdt)
            ref[bn] = np.asarray(o0["values"][:n], dtype=npdt)
        except Exception as e:
            return unavailable(f"buffer {bn!r} would not materialize as "
                               f"{npdt} ({type(e).__name__}: {e})")
        grid = _NS_GRID_DTYPE.get(c["elem"])
        if grid is not None:
            dtypes[bn] = grid
        sampled[bn] = {"read_back": n, "count": o1.get("count")}
    if not cand:
        return unavailable("no output-role buffer carried comparable readback")
    # Readback is a prefix: a ULP report over part of a buffer says so.
    part = [f"{bn}: elements 0..{v['read_back'] - 1} of "
            + (str(v["count"]) if isinstance(v.get("count"), int) else "?")
            for bn, v in sampled.items()
            if not isinstance(v.get("count"), int) or v["read_back"] < v["count"]]
    judged = ("judged the readback prefix only (" + "; ".join(part)
              + "); readback_elements {outputs: \"100%\"} widens it within the readback cap" if part
              else "judged every element of each compared output (the whole buffer was read back)")

    from ... import captures
    op = " · ".join(filter(None, (name, data_words)))
    try:
        # summary() too: an engine that cannot describe a degenerate report must not take the op
        # down.
        _rep, summary = captures.render_numscope(cand, ref, dtypes, op)
        block = {"report": json_safe(summary), "sampled": sampled, "judged": judged}
    except Exception as e:
        return unavailable(f"numscope refused these buffers ({type(e).__name__}: {e})")

    # The HTML report is rendered on its first open from the inputs its capture keeps.
    # With a sink the inputs wait for the run they judge, which owns the capture once stored;
    # without one (a sweep's point, which is no run) it is a capture of the kernel. The same
    # inputs again replace it. A failure costs the link, never the numbers.
    try:
        stem = _numscope_stem(name, salt, rr0, rr1, sampled)
        fname, inputs = stem + ".numscope.html", (cand, ref, dtypes, op)
        if report_sink is not None:
            report_sink.append((block, stem, fname, inputs))
        else:
            block["html_file"] = captures.publish_numscope_report(
                cfg.data_dir, stem, fname, inputs=inputs, kernel=name, owner=None)
    except Exception as e:
        block["html_error"] = f"{type(e).__name__}: {e}"
    return block, summary


def publish_numscope_reports(cfg: _OpConfig, name: str, reports: list, run_id) -> None:
    """Publish the reports whose inputs :func:`_numscope_tier2` put in its sink, each a capture
    owned by the run ``run_id`` when that run is stored (so it goes with the run), else by the
    kernel, and name each in its block. A failure costs the link, never the numbers."""
    if not reports:
        return
    from ... import captures, items
    owner = ("run", run_id) if isinstance(run_id, str) and run_id \
        and items.get(cfg.data_dir, "run", run_id) is not None else None
    for block, stem, fname, inputs in reports:
        try:
            block["html_file"] = captures.publish_numscope_report(
                cfg.data_dir, stem, fname, inputs=inputs, kernel=name, owner=owner)
        except Exception as e:                  # noqa: BLE001 - the link only
            block["html_error"] = f"{type(e).__name__}: {e}"
    reports.clear()


def _first_diffs_from_worker(first):
    """The worker compare block's `first` -> first_diffs; None when the worker sent nothing."""
    if not isinstance(first, list):
        return None
    out = []
    for e in first[:3]:
        if not isinstance(e, dict):
            continue
        try:
            idx = int(e["index"])
            ref, got = _wire_int(e["want"]), _wire_int(e["got"])
            if isinstance(ref, bool) or isinstance(got, bool):
                raise TypeError("a bool is not a value")
            if not (isinstance(ref, int) and isinstance(got, int)):
                ref, got = float(ref), float(got)
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(ref, int):
            # exact ints: float() printed 2**60 and 2**60 + 1 as one number
            ad = abs(got - ref)
        else:
            try:
                ad = float(e.get("abs_diff"))
            except (TypeError, ValueError):
                ad = abs(got - ref)
        out.append({"idx": idx, "ref": ref, "out": got, "abs": ad, "rel": _rel(ad, ref)})
    return out


# Opens the sweep's two export seams (_judge_ctx, _reference_side): an object no
# JSON body can carry, so a client's dry_run "submit" never reaches them.
SWEEP_SEAM = object()
# a compare sweep's export: the item reads back what a compare run does
SWEEP_COMPARE_SEAM = object()


def _sweep_judged(v) -> bool:
    return v is SWEEP_SEAM or v is SWEEP_COMPARE_SEAM


def judge_run_result(rr, judge: dict) -> dict:
    """Read one swept item's RunResult as a run reads its own: payload, verdict, outcome, timing."""
    from .. import run_outcome, timing_verdict
    from ...json_indent import json_sanitize
    if not rr.ok:
        p = {"ok": False, "stage": rr.detail.get("stage", "run"), "code": rr.code,
             "error": rr.reason, "detail": json_sanitize(rr.detail), "runner": judge["runner"]}
        p["outcome"] = run_outcome.outcome(p)
        return p
    side = run_side_payload(rr, judge["patch_id"], judge["meta"], 0)
    p = {"ok": True, "runner": judge["runner"], "outputs": side["outputs"],
         "cubin_sha256": rr.cubin_sha256}
    raw = getattr(rr, "mcp_result", None) or {}
    if isinstance(raw.get("gpu"), dict):
        p["execution"] = {"gpu": raw["gpu"]}
    if raw.get("benchmark"):
        p["benchmark"] = raw["benchmark"]
    if judge.get("expected_map"):
        p["expected_verdict"] = expected_verdict(
            rr, judge["meta"], judge["args_spec"], judge["expected_map"])
        attach_output_verdicts(p)
    from .execute import repeat_reply
    rep = repeat_reply(rr, judge["meta"])
    if rep is not None:
        p["repeat"] = rep
    p["outcome"] = run_outcome.outcome(p)
    tb = timing_verdict.timing_block(p, None)
    if tb is not None:
        p["timing"] = tb
    if rr.detail.get("timings_withheld"):
        p["timings_withheld"] = str(rr.detail["timings_withheld"])
    return p


def judge_run_pair(rr0, rr1, judge0: dict, judge1: dict) -> dict:
    """A compare pair's RunResults read the way a compare run reads its own, for the sweep.

    `judge1` holds the launch's meta, tolerances and predicate for both sides."""
    from ... import acceptance as _acceptance
    from .. import run_outcome, timing_verdict
    from ...json_indent import json_sanitize
    for side, rr in (("original", rr0), ("patched", rr1)):
        if not rr.ok:
            p = {"ok": False, "stage": rr.detail.get("stage", "run"),
                 "code": rr.code, "error": rr.reason, "side": side,
                 "detail": json_sanitize(rr.detail), "runner": judge1["runner"]}
            p["outcome"] = run_outcome.outcome(p)
            return p
    meta = judge1["meta"]
    compare_raw = compare_outputs(rr0, rr1, meta, judge1.get("tol_by_param"),
                                   strict_whole=judge1.get("strict_whole"),
                                   predicate=judge1.get("predicate"))
    ns = judge1.get("numscope") if isinstance(judge1.get("numscope"), dict) else {}
    ns_block = ns_summary = None
    if ns.get("cfg") is not None and tier2_wanted(
            judge1.get("predicate"), [
                c["name"] for c in compare_raw
                if acceptance.judged_as_output(c, judge1.get("predicate"))]):
        # the evidence a compare run computes for the same predicate
        ns_block, ns_summary = _numscope_tier2(
            ns["cfg"], ns["name"], rr0, rr1, _tier2_rows(compare_raw, judge1.get("predicate")),
            salt=ns.get("salt") or "")
    verdict = _acceptance.evaluate(
        compare_raw, predicate=judge1.get("predicate"), numscope_summary=ns_summary,
        expected_outputs=_present_buffer_names(rr0, rr1, meta))
    p = {"ok": True, "mode": "compare", "runner": judge1["runner"],
         "run": {"compare": json_sanitize(compare_raw)},
         "original": run_side_payload(rr0, 0, meta, 0),
         "patched": run_side_payload(rr1, judge1["patch_id"], meta, 0),
         "verdict": json_sanitize(verdict)}
    if ns_block is not None:
        p["numscope"] = ns_block
    raw1 = getattr(rr1, "mcp_result", None) or {}
    if isinstance(raw1.get("gpu"), dict):
        p["execution"] = {"gpu": raw1["gpu"]}
    if judge1.get("expected_map"):
        for side, rr in (("original", rr0), ("patched", rr1)):
            p[side]["expected_verdict"] = expected_verdict(
                rr, meta, judge1["args_spec"], judge1["expected_map"])
            attach_output_verdicts(p[side])
        p["expected_verdict"] = p["patched"]["expected_verdict"]
    for k, rr in (("original", rr0), ("patched", rr1)):
        b = (getattr(rr, "mcp_result", None) or {}).get("benchmark")
        if b:
            p[k]["benchmark"] = b
        if rr.detail.get("timings_withheld"):
            p.setdefault("timings_withheld", {})[k] = str(rr.detail["timings_withheld"])
    p["outcome"] = run_outcome.outcome(p)
    tb = timing_verdict.timing_block(p, None)
    if tb is not None:
        p["timing"] = tb
    return p


def attach_output_verdicts(side: dict) -> None:
    """Mirror expected_verdict.outputs[name] to outputs[i].expected_verdict for the output pane."""
    ev = side.get("expected_verdict")
    outs = side.get("outputs")
    if not isinstance(ev, dict) or not isinstance(outs, list):
        return
    by_name = ev.get("outputs") or {}
    nc = {str(n) for n in (ev.get("not_compared") or ())}
    for o in outs:
        if isinstance(o, dict) and o.get("name") in by_name:
            o["expected_verdict"] = by_name[o["name"]]
        elif isinstance(o, dict) and str(o.get("name")) in nc:
            o["expected_verdict"] = {"pass": None, "not_compared": True}


def _expected_entry_error(c, a: dict, ex: dict) -> Optional[str]:
    """A worker match must cover this whole buffer at the requested tolerances.

    An older worker may omit difference statistics. A reported failure
    still fails even when the worker cannot supply all the measurements.
    """
    if not isinstance(c, dict) or c.get("error") or not isinstance(c.get("ok"), bool):
        return "the worker returned no valid comparison for this expected output"
    if c["ok"] is False:
        return None
    n = c.get("numel")
    if not _count(n) or n == 0 or not _count(a.get("count")) or n != a["count"]:
        return "the worker did not compare the requested number of elements"
    for key in ("atol", "rtol"):
        v = c.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != ex.get(key, RUN_DEFAULT_TOL):
            return f"the worker did not confirm the requested {key}"
    dtype = "int" if a.get("elem") in _INT_ELEMS else "float"
    if c.get("dtype_class", dtype) != dtype:
        return "the worker compared the wrong kind of elements"
    diff, bits = c.get("n_diff", 0), c.get("bits_diff", n)
    if not _count(diff) or not _count(bits) or not diff <= bits <= n \
            or not _count(c.get("failed_elements")) or c["failed_elements"] != 0 \
            or any(not _count(c[k]) or c[k] != 0 for k in ("unbounded", "nonfinite_mismatch") if k in c):
        return "the worker's element counts contradict its reported match"
    return _worker_pass_problem(_decode_maximum(c), dtype, c["atol"], c["rtol"])


def expected_verdict(rr, meta: list, args_spec: list, expected_map: dict):
    """The worker's `compare` block -> expected_verdict by param name; None if nothing expected."""
    if not expected_map:
        return None
    raw = getattr(rr, "mcp_result", None) or {}
    cmp_ = raw.get("compare")
    # The worker indexes compares by item output, and a pack group folds several
    # buffers into one output: mirror build_run_item's order. None marks a group,
    # whose packed members are judged on the host.
    buf_params = []
    _seen_groups = set()
    for _pi, _a in enumerate(args_spec):
        if _a.get("kind") != "buffer":
            continue
        _pk = _a.get("pack")
        if isinstance(_pk, dict):
            if _pk.get("group") in _seen_groups:
                continue
            _seen_groups.add(_pk.get("group"))
            buf_params.append(None)
        else:
            buf_params.append(_pi)
    host_pis = [pi for pi, ex in expected_map.items() if ex.get("host")]
    worker_pis = [pi for pi in expected_map if not expected_map[pi].get("host")]
    outs = {}
    src = []
    worker_pass = True
    worker_why = None
    if worker_pis:
        if isinstance(cmp_, dict) and isinstance(cmp_.get("outputs"), list):
            # Each buffer occupies a slot, including inputs. An appended
            # pre-launch record may add a slot but never has an expectation.
            slots_match = len(cmp_["outputs"]) >= len(buf_params)
            for bi, c in enumerate(cmp_["outputs"]):
                if c is None:
                    continue
                pi = buf_params[bi] if bi < len(buf_params) else None
                if pi not in worker_pis:
                    slots_match = False
                    continue
                why = _expected_entry_error(c, args_spec[pi], expected_map[pi])
                # The worker covers the tail, but cannot overrule a visible miss.
                returned = getattr(rr, "outputs", None) or ()
                readback = returned[pi] if pi < len(returned) else None
                if not why and c["ok"] and isinstance(readback, dict) and "values" in readback:
                    local = host_expected_verdict(rr, pi, args_spec[pi], expected_map[pi])
                    if local["pass"] is False:
                        local.setdefault("why", "the readback differs from the expected values "
                                         "despite the worker's match")
                        outs[meta[pi]["name"]] = local
                        continue
                if why:
                    outs[meta[pi]["name"]] = {
                        "param": pi, "pass": None, "not_compared": True, "why": why}
                    continue
                outs[meta[pi]["name"]] = {
                    "param": pi, "pass": c["ok"], "exact": c.get("exact") is True,
                    "atol": c.get("atol"), "rtol": c.get("rtol"), "max_abs": c.get("max_abs"),
                    "max_rel": c.get("max_rel"), "n_bad": c.get("failed_elements"),
                    "numel": c.get("numel"), "worst": c.get("worst") or [], "nan": c.get("nan"),
                    "inf": c.get("inf"), "nonfinite_mismatch": c.get("nonfinite_mismatch")}
                # an older worker sends neither, and then neither is reported
                fd = _first_diffs_from_worker(c.get("first"))
                if fd is not None:
                    outs[meta[pi]["name"]]["first_diffs"] = fd
                # max_rel's companion count, from a worker that sends it (_count)
                if _count(c.get("zero_ref_diffs")):
                    outs[meta[pi]["name"]]["zero_ref_diffs"] = c["zero_ref_diffs"]
                if isinstance(c.get("n_diff"), int) and not isinstance(c.get("n_diff"), bool):
                    outs[meta[pi]["name"]]["n_diff"] = int(c["n_diff"])
                # a newer worker's (run_cubin_compare_summary)
                if isinstance(c.get("rms_err"), (int, float)) and not isinstance(c.get("rms_err"), bool):
                    outs[meta[pi]["name"]]["rms_err"] = float(c["rms_err"])
            worker_pass = cmp_.get("pass")
            if not isinstance(worker_pass, bool):
                worker_pass = None
                worker_why = "the worker did not return a boolean verdict for the expected outputs"
            elif worker_pass and not slots_match:
                worker_pass = None
                worker_why = "the worker's compare slots do not match the requested buffers"
            # An expected output the worker left uncompared makes the verdict unknown,
            # never a pass by omission.
            missing = [pi for pi in worker_pis if meta[pi]["name"] not in outs]
            for pi in missing:
                outs[meta[pi]["name"]] = {
                    "param": pi, "pass": None, "not_compared": True,
                    "why": "the worker returned no compare for this expected output"}
            src.append("worker")
        else:
            if not host_pis:
                return {"pass": None, "outputs": {},
                        "source": "unavailable",
                        "not_compared": [meta[pi]["name"] for pi in worker_pis],
                        "why": "the worker returned no compare block for the expected outputs "
                               "(older worker?) — the verdict is unknown"}
            worker_pass = None
            worker_why = "the worker returned no compare block for the expected outputs"
    host_pass = True
    partial = []
    for pi in host_pis:
        v = host_expected_verdict(rr, pi, args_spec[pi], expected_map[pi])
        outs[meta[pi]["name"]] = v
        if v.get("unverified_beyond_window"):
            partial.append(meta[pi]["name"])
        elif v["pass"] is not True:
            host_pass = False
    if host_pis:
        src.append("host")
    # Any known failure is the verdict; otherwise an uncompared expected output
    # makes it unknown, never a pass (run_outcome.py).
    missing = [meta[pi]["name"] for pi in worker_pis
               if meta[pi]["name"] not in outs
               or (outs.get(meta[pi]["name"]) or {}).get("not_compared")]
    if worker_pass is False or host_pass is False or any(
            isinstance(v, dict) and v.get("pass") is False for v in outs.values()):
        overall = False
    elif worker_pass is None or missing or partial:
        overall = None
    else:
        overall = True
    out = {"pass": overall, "outputs": outs, "source": "+".join(src) or "unavailable"}
    if missing:
        out["not_compared"] = missing
    if partial:
        out["unverified"] = partial
    if worker_why:
        out["why"] = worker_why
    elif missing:
        out["why"] = f"the worker did not return a valid comparison for {missing}"[:300]
    elif partial and overall is None:
        out["why"] = (f"only part of {partial} came back to compare, so the rest is "
                      "unverified")[:300]
    # strict JSON at the source: a NaN or an overflowed share is its json_sanitize word
    from ...json_indent import json_sanitize
    return json_sanitize(out)


def expected_row(ev, plan_wire) -> dict:
    """The durable part of an expected verdict plus the plan identity, for a run row.

    A run that missed its expected values must not read as green later."""
    row = {}
    if isinstance(ev, dict):
        outs = ev.get("outputs") or {}
        row["expected"] = {
            "pass": ev.get("pass"),
            "source": ev.get("source"),
            "n_outputs": len(outs),
            "failed": [k for k, v in outs.items()
                       if isinstance(v, dict) and v.get("pass") is False][:8]}
    pid_ = (plan_wire or {}).get("plan_id")
    if isinstance(pid_, dict):
        row["plan"] = {"hash": pid_.get("hash"), "dir": pid_.get("dir"),
                       # which named plan and shape point ran (S1/S2)
                       "name": pid_.get("name"), "hash8": pid_.get("hash8"),
                       "shape": pid_.get("shape"),
                       **({"project": pid_["project"], "target": pid_.get("target")}
                          if pid_.get("project") else {})}
    return row


def outcome_row(payload: dict) -> dict:
    """The run record's outcome and withheld time (gating the pair verdict); {} if unreadable."""
    try:
        o = run_outcome.outcome(payload)
    except Exception:  # advisory: the run stands
        return {}
    row = {}
    if isinstance(o, dict) and isinstance(o.get("state"), str):
        # the word and tolerance a compare's record shows later (exptree.py), as its reply showed them
        row["outcome"] = {"state": o["state"],
                          **({"note": str(o["note"])[:200]} if o.get("note") else {}),
                          **{k: o[k] for k in ("word", "tolerance") if o.get(k)}}
    tw = payload.get("timing_withheld")
    if isinstance(tw, str) and tw:
        row["timing_withheld"] = tw[:300]
    return row


def host_expected_verdict(rr, pi: int, a: dict, ex: dict) -> dict:
    """One host-judged buffer's verdict, |got - want| <= atol + rtol*|want| as on the worker.

    bf16 (readback widened to exact f32, expected bytes bf16 bit patterns) and
    packed members of any elem, whose readback is their slice of the group."""
    import numpy as np
    atol, rtol = float(ex.get("atol", 1e-5)), float(ex.get("rtol", 1e-5))
    base = {"param": pi, "atol": atol, "rtol": rtol, "source": "host"}
    o = rr.outputs[pi] if pi < len(rr.outputs) else None
    why = None
    if not isinstance(o, dict) or not o.get("values"):
        why = "no readback for this buffer — cannot judge"
    elif _readback_values(o, a["elem"], a["count"]) is None:
        why = "the read-back values, element type or length do not fit the expected buffer"
    elif "count" in o and (not _count(o["count"]) or o["count"] not in (a["count"], len(o["values"]))):
        # Older records counted the part returned. A clean prefix in such a
        # record remains unverified through _judged_part.
        why = "the read-back count disagrees with the expected buffer"
    elif ex.get("bytes") is None or len(ex["bytes"]) != a["count"] * ELEM_BYTES[a["elem"]]:
        why = "the reference length disagrees with the expected buffer"
    if why is not None:
        return dict(base, **{"pass": False, "exact": False, "max_abs": None, "max_rel": None,
                             "n_bad": None, "numel": int(a["count"]), "worst": [], "nan": None,
                             "inf": None, "nonfinite_mismatch": None,
                             "why": why})
    if ex.get("set_row"):
        return _judged_part(_host_set_verdict(o, a, ex, base), a)
    if a["elem"] in _INT_ELEMS:
        return _judged_part(_host_expected_verdict_int(o, a, ex, base), a)
    got, want = _host_values(o, a, ex)
    n = min(len(got), len(want))
    got, want = got[:n], want[:n]
    gnan, wnan = np.isnan(got), np.isnan(want)
    ginf, winf = np.isinf(got), np.isinf(want)
    finite = ~(gnan | wnan | ginf | winf)
    # Nonfinite pairs are judged separately. Overflow of a finite
    # difference is a mismatch even when the bound overflowed too.
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(got - want)
        tol = atol + rtol * np.abs(want)
    bad = np.zeros(n, dtype=bool)
    bad[finite] = (diff[finite] > tol[finite]) | np.isinf(diff[finite])
    nf_bad = ((gnan != wnan) | ((ginf != winf) | (ginf & winf & (got != want))))
    nonfinite_mismatch = int(np.count_nonzero(nf_bad))
    n_bad = int(np.count_nonzero(bad)) + nonfinite_mismatch
    exact = bool(n_bad == 0 and np.array_equal(got[finite], want[finite]))
    order = np.argsort(-np.where(finite, diff, 0.0))[:8]
    worst = [{"index": int(i), "abs_diff": float(diff[i]),
              "got": float(got[i]), "want": float(want[i])}
             for i in order if finite[i] and diff[i] > 0]
    # |got - want| / |want| over nonzero references. A zero reference that differs has no relative
    # error, so it is counted in zero_ref_diffs and its first_diffs entry carries rel None (null),
    # never a made-up share. A share that overflows (a subnormal reference) reads as the largest
    # double, as the worker's, so the two agree and the reply stays strict JSON.
    zero_ref = finite & (want == 0) & (diff > 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rel = np.where(finite & (want != 0),
                       np.minimum(diff / np.abs(want.astype(np.float64)), _MAX_SHARE), 0.0)
    differ = ~((got == want) | (gnan & wnan))
    n_diff = int(np.count_nonzero(differ))
    pick = np.flatnonzero(bad | nf_bad)[:3]
    if pick.size == 0:
        pick = np.flatnonzero(differ)[:3]
    first_diffs = [{"idx": int(i), "ref": float(want[i]), "out": float(got[i]),
                    "abs": float(diff[i]),
                    "rel": None if zero_ref[i] else float(rel[i] if finite[i] else diff[i])}
                   for i in pick.tolist()]
    return _judged_part(dict(base, **{
        "n_diff": n_diff, "first_diffs": first_diffs,
        "pass": bool(n_bad == 0), "exact": exact,
        "max_abs": float(diff[finite].max()) if finite.any() else 0.0,
        "max_rel": float(rel.max()) if n else 0.0,
        "zero_ref_diffs": int(zero_ref.sum()),
        "n_bad": n_bad, "numel": int(n), "worst": worst,
        "nan": {"actual": int(gnan.sum()), "expected": int(wnan.sum()),
                "mismatch": int(np.count_nonzero(gnan != wnan))},
        "inf": {"actual": int(ginf.sum()), "expected": int(winf.sum())},
        "nonfinite_mismatch": nonfinite_mismatch}), a)


def _host_values(o: dict, a: dict, ex: dict):
    """``(got, want)`` of a host-judged buffer as numpy arrays: integers exact (int64, or uint64
    for u64), floats widened to float64 (bf16 from its bit patterns)."""
    import numpy as np
    if a["elem"] in _INT_ELEMS:
        dt = np.uint64 if a["elem"] == "u64" else np.int64
        got = np.asarray([int(v) for v in o["values"]], dtype=dt)
        want = np.frombuffer(bytes(ex["bytes"]), count=len(got),
                             dtype=np.dtype(_HOST_EXPECTED_DTYPE[a["elem"]])).astype(dt)
        return got, want
    got = np.asarray([float(v) if not isinstance(v, str) else float(v.replace("Infinity", "inf"))
                      for v in o["values"]], dtype=np.float64)
    if a["elem"] == "bf16":
        bits = np.frombuffer(bytes(ex["bytes"]), dtype=np.uint16, count=len(got))
        want = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    else:
        want = np.frombuffer(bytes(ex["bytes"]), count=len(got),
                             dtype=np.dtype(_HOST_EXPECTED_DTYPE[a["elem"]])).astype(np.float64)
    return got, want


# the rows and values a failing set verdict names, and the bad rows past which it counts the
# elements that differ only as at least one per row
_SET_ROWS_SHOWN, _SET_VALUES_SHOWN, _SET_ROWS_COUNTED = 3, 4, 20000


def _host_set_verdict(o: dict, a: dict, ex: dict, base: dict) -> dict:
    """``set_row = K``: the buffer is rows of K elements, and each row must hold the reference row's
    elements in any order, as a multiset (a top-k's indices, or its values). Exact, with no
    tolerance: +0 and -0 are one value, every NaN equals every NaN, an infinity only itself.
    Ties are the reference's: where its top-k broke a tie by position, the kernel must pick the
    same elements. Only whole rows that came back are judged (:func:`_judged_part` then makes a
    clean verdict over part of the buffer unknown)."""
    import numpy as np
    k = int(ex["set_row"])
    got, want = _host_values(o, a, ex)
    rows = min(len(got), len(want)) // k
    floats = got.dtype.kind == "f"

    def canon(x):
        # one bit pattern per value: +0.0 for both zeros, one NaN for every NaN
        if not floats:
            return x[:rows * k].reshape(rows, k)
        with np.errstate(invalid="ignore"):             # a signalling NaN quiets here
            c = x[:rows * k] + 0.0
        c[np.isnan(c)] = np.nan
        return c.view(np.uint64).reshape(rows, k)
    g, w = np.sort(canon(got), axis=1), np.sort(canon(want), axis=1)
    bad = np.flatnonzero((g != w).any(axis=1))

    def value(v):
        return float(np.array([v], dtype=np.uint64).view(np.float64)[0]) if floats else int(v)

    def apart(r):
        # row r's multiset difference both ways: what the reference holds that the row lacks, and
        # what the row holds besides
        gu, gc = np.unique(g[r], return_counts=True)
        wu, wc = np.unique(w[r], return_counts=True)
        _both, gi, wi = np.intersect1d(gu, wu, assume_unique=True, return_indices=True)
        take = np.minimum(gc[gi], wc[wi])
        gc, wc = gc.copy(), wc.copy()
        gc[gi] -= take
        wc[wi] -= take
        missing, extra = np.repeat(wu, wc), np.repeat(gu, gc)
        return {"row": int(r), "missing": [value(v) for v in missing[:_SET_VALUES_SHOWN]],
                "extra": [value(v) for v in extra[:_SET_VALUES_SHOWN]], "n_missing": int(wc.sum())}
    first_rows = [apart(r) for r in bad[:_SET_ROWS_SHOWN]]
    counted = len(bad) <= _SET_ROWS_COUNTED
    n_bad = sum(apart(r)["n_missing"] for r in bad) if counted else len(bad)
    gn = int(np.isnan(got).sum()) if floats else 0
    wn = int(np.isnan(want).sum()) if floats else 0
    out = dict(base, **{
        # exact: no tolerance judged it, whatever the plan's atol and rtol say
        "atol": 0.0, "rtol": 0.0,
        "compare": "set", "set_row": k, "rows": rows, "bad_rows": int(len(bad)),
        "first_rows": first_rows, "pass": bool(rows) and not len(bad),
        "exact": bool(rows) and bool(np.array_equal(got[:rows * k], want[:rows * k],
                                                    equal_nan=floats)),
        "max_abs": None, "max_rel": None, "n_bad": int(n_bad), "numel": rows * k, "worst": [],
        "nan": {"actual": gn, "expected": wn, "mismatch": abs(gn - wn)},
        "inf": {"actual": int(np.isinf(got).sum()) if floats else 0,
                "expected": int(np.isinf(want).sum()) if floats else 0},
        "nonfinite_mismatch": 0})
    if not counted:
        out["n_bad_at_least"] = True
    if len(bad):
        f = first_rows[0]
        out["why"] = (f"{len(bad)} of {rows} rows hold other elements than the reference's; row "
                      f"{f['row']} lacks {f['missing']} and holds {f['extra']} instead")
    elif not rows:
        # the readback was cut short of one row: unknown, never a fail of the kernel's
        out["pass"] = None
        out["unverified_beyond_window"] = True
        out["why"] = f"no whole row of {k} came back to judge"
    return out


def _judged_part(v: dict, a: dict) -> dict:
    """A verdict over only the first values of its buffer, because the readback was cut to fit
    the run (launch/args.py cap_to_buffer, readback.py cut_to_budget), is no pass: with nothing
    wrong in what came back it is unknown, marked ``unverified_beyond_window`` like a compare
    row's window (run_outcome.py says "unverified"). A wrong value there still fails."""
    count = int(a["count"])
    if v.get("pass") is True and v["numel"] < count:
        v.update({"pass": None, "count": count, "unverified_beyond_window": True,
                  "why": f"only the first {v['numel']:,} of {count:,} values came back to "
                         "compare"})
    return v


def _host_expected_verdict_int(o: dict, a: dict, ex: dict, base: dict) -> dict:
    """host_expected_verdict in exact integer math (float64 read 2**60 + 1 against 2**60 as exact);
    any unequal pair past 2**52 is bad, as on the worker."""
    import numpy as np
    atol, rtol = base["atol"], base["rtol"]
    got = [int(v) for v in o["values"]]
    want = np.frombuffer(bytes(ex["bytes"]), count=len(got),
                         dtype=np.dtype(_HOST_EXPECTED_DTYPE[a["elem"]])).tolist()
    n = min(len(got), len(want))
    got, want = got[:n], want[:n]
    diffs = [abs(g - w) for g, w in zip(got, want)]
    bad = [bool(d > atol + rtol * abs(w)
                or (d and (abs(g) > 2 ** 52 or abs(w) > 2 ** 52)))
           for g, w, d in zip(got, want, diffs)]
    n_bad = sum(bad)
    differ = [i for i, d in enumerate(diffs) if d]

    def rel(i):
        # a zero reference that differs has no relative error, as in the float verdict
        return diffs[i] / abs(want[i]) if want[i] else None

    pick = [i for i, b in enumerate(bad) if b][:3] or differ[:3]
    first_diffs = [{"idx": i, "ref": want[i], "out": got[i], "abs": diffs[i],
                    "rel": rel(i)} for i in pick]
    order = sorted(differ, key=lambda i: (-diffs[i], i))[:8]
    worst = [{"index": i, "abs_diff": diffs[i], "got": got[i], "want": want[i]} for i in order]
    return dict(base, **{
        "n_diff": len(differ), "first_diffs": first_diffs, "pass": n_bad == 0, "exact": not differ,
        "max_abs": max(diffs) if diffs else 0,
        "max_rel": max((rel(i) for i in differ if want[i]), default=0.0),
        "zero_ref_diffs": sum(1 for i in differ if not want[i]), "n_bad": n_bad, "numel": n,
        "worst": worst, "nan": {"actual": 0, "expected": 0, "mismatch": 0},
        "inf": {"actual": 0, "expected": 0}, "nonfinite_mismatch": 0})
