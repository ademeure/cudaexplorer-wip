"""The richer reference verifier for iterate and dev(): a callable or a list, tuple, dict or
single tensor on either side, with a PASS/FAIL line per output naming the worst index and
values."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import torch

from ._numscope_hook import _align_pair

# float64 holds every integer of smaller magnitude exactly.
_FLOAT64_EXACT_INT = 2 ** 53


def _broadcasts_onto(exp, out) -> bool:
    """Does ``exp`` broadcast onto ``out``'s shape without growing it?"""
    try:
        return tuple(torch.broadcast_shapes(out.shape, exp.shape)) \
            == tuple(out.shape)
    except RuntimeError:
        return False


def _sizes(out, exp):
    """Element counts and shapes, and where a KernelSession output's count comes from."""
    return (f"the output has {out.numel()} elements, shape "
            f"{list(out.shape)}; expected has {exp.numel()} elements, shape "
            f"{list(exp.shape)}. A KernelSession output holds n elements: "
            "the launch's n= (default: the first input's numel()), unless "
            "the init state's outputs spec sets its own count, e.g. "
            f"outputs=['{str(out.dtype).replace('torch.', '')};"
            f"n={exp.numel()}']. In the default argument layout the kernel "
            "also gets that n after the output pointers")


def _size_mismatch(out, exp):
    """Why ``out`` cannot be compared with ``exp``, or None. A smaller output used to broadcast:
    zeros passed and anything else raised IndexError. An expected broadcasting onto the output
    (a scalar, a row) compares with every element."""
    if out.shape == exp.shape or out.numel() == exp.numel() \
            or _broadcasts_onto(exp, out):
        return None
    return "size mismatch: " + _sizes(out, exp)


def _compares_against(ref) -> bool:
    """Does ``_verify`` compare against ``ref``? Not for None, plain lists or arrays, or an
    empty container; a callable always. Keep in step with _verify's branches."""
    if callable(ref) or isinstance(ref, torch.Tensor):
        return True
    if isinstance(ref, dict):
        return bool(ref)
    if isinstance(ref, (list, tuple)):
        return bool(ref) and all(isinstance(t, torch.Tensor) for t in ref)
    return False


def _at_least_float32(dtype):
    """``dtype``, or float32 for a narrower float (float8 does not promote with others)."""
    return dtype if dtype.itemsize >= 4 else torch.float32


def _common_float(a, b):
    """``a`` and ``b`` in one float dtype that holds every value of both exactly: the wider of
    two floats (at least float32), or float64 when a side is an integer or bool. None when an
    integer reaches 2**53, where float64 starts to round, so the pair needs _exact_diff."""
    if a.is_floating_point() and b.is_floating_point():
        dtype = torch.promote_types(_at_least_float32(a.dtype), _at_least_float32(b.dtype))
        return a.to(dtype), b.to(dtype)
    wide = a.to(torch.float64), b.to(torch.float64)
    for t, t64 in zip((a, b), wide):
        # Rounding is monotonic, so an integer at or past 2**53 never lands below it.
        if not t.is_floating_point() and bool((t64.abs() >= _FLOAT64_EXACT_INT).any()):
            return None
    return wide


def _exact(v):
    """A Python number as an exact rational; a NaN or infinity stays a float."""
    return v if isinstance(v, float) and not math.isfinite(v) else Fraction(v)


def _exact_close(diff, ref, atol, rtol):
    """Is the exact difference ``diff`` within atol + rtol * |ref|, with nothing rounded?"""
    if isinstance(diff, float):
        return False                     # a NaN or infinity against an integer
    if not (math.isfinite(atol) and math.isfinite(rtol)):
        return True
    return diff <= Fraction(atol) + Fraction(rtol) * abs(_exact(ref))


_EXACT_ABS_DIFF = np.frompyfunc(lambda x, y: abs(_exact(x) - _exact(y)), 2, 1)
_EXACT_CLOSE = np.frompyfunc(_exact_close, 4, 1)


def _host_values(t, shape):
    """``t`` on the host as NumPy (floats as float64), broadcast to ``shape``."""
    t = t.detach().cpu()
    return np.broadcast_to((t.to(torch.float64) if t.is_floating_point() else t).numpy(), shape)


def _int_equal(a, b):
    """Elementwise equality of two integer or bool arrays; NumPy would compare int64 with
    uint64 in float64."""
    if {a.dtype.kind, b.dtype.kind} == {"i", "u"}:
        signed, unsigned = (a, b) if a.dtype.kind == "i" else (b, a)
        return (signed >= 0) & (signed.astype(np.uint64) == unsigned.astype(np.uint64))
    return a == b


def _exact_diff(out, exp, atol, rtol):
    """(|out - exp| as float64, elementwise closeness) from exact rational arithmetic, for a pair
    with an integer past 2**53, with ``exp`` broadcast onto ``out``. ``atol`` and ``rtol`` may
    be arrays that broadcast onto ``out``. Equal integers skip the slow rational path."""
    shape = tuple(out.shape)
    a, b = _host_values(out, shape), _host_values(exp, shape)
    slow = np.ones(shape, dtype=bool)
    if a.dtype.kind in "biu" and b.dtype.kind in "biu":
        slow = ~_int_equal(a, b)
    diff = np.zeros(shape, dtype=np.float64)
    close = np.ones(shape, dtype=bool)
    if slow.any():
        a_obj, b_obj = a[slow].astype(object), b[slow].astype(object)
        exact = _EXACT_ABS_DIFF(a_obj, b_obj)
        diff[slow] = np.asarray(exact, dtype=np.float64)
        close[slow] = np.asarray(_EXACT_CLOSE(exact, b_obj, np.broadcast_to(atol, shape)[slow],
                                              np.broadcast_to(rtol, shape)[slow]), dtype=bool)
    return torch.from_numpy(diff).to(out.device), torch.from_numpy(close).to(out.device)


def _abs_diff_and_close(out, exp, atol, rtol):
    """(|out - exp|, elementwise allclose verdict) with ``exp`` broadcast onto ``out``, both on
    out's device. No value is rounded before the comparison: floats compare in the wider
    dtype, integers exactly. Matching NaNs and same-sign infinities are close. The difference
    and the verdict are taken in float64, so two finite float32 values never subtract to an
    infinity and the tolerance bound is not rounded to float32."""
    pair = _common_float(out, exp)
    if pair is None:
        return _exact_diff(out, exp, atol, rtol)
    o, e = pair
    e = e.expand_as(o)
    o64, e64 = o.to(torch.float64), e.to(torch.float64)
    close = torch.isclose(o64, e64, atol=atol, rtol=rtol, equal_nan=True)
    # A NaN or infinity passes only against the same NaN or infinity, whatever the tolerance.
    close &= (o64.isfinite() & e64.isfinite()) | (o64 == e64) | (o64.isnan() & e64.isnan())
    return (o64 - e64).abs(), close


def _rounded_match(out, exp, close):
    """Elements that fail ``close`` only because a narrower float output holds the wider
    expected rounded to its dtype, the best that dtype holds; None when the dtypes allow no
    such rounding. Both values must be finite and the rounding must not overflow, so an
    infinity never stands in for a finite expected."""
    if not (out.is_floating_point() and exp.is_floating_point()
            and out.dtype.itemsize < exp.dtype.itemsize):
        return None
    e = exp.expand_as(out)
    as_out = e.to(out.dtype)
    return (~close & out.isfinite() & e.isfinite() & as_out.isfinite()
            & (out.float() == as_out.float()))


def _as_tensor(value):
    """A plain number, list or array as a tensor, nothing rounded: NumPy keeps a Python float
    as float64 and an int as int64. Refuses a list whose integers float64 would round."""
    arr = np.asarray(value)
    if arr.dtype.kind == "f" and isinstance(value, (list, tuple)) and any(
            isinstance(v, int) and abs(v) >= _FLOAT64_EXACT_INT
            for v in np.asarray(value, dtype=object).reshape(-1)):
        raise ValueError("a list that mixes floats with integers past 2**53 cannot be "
                         "compared exactly; pass a tensor")
    return torch.from_numpy(arr)


def _value(t, flat_index):
    """One element of ``t`` as a Python number in its own dtype, for a message."""
    v = t.reshape(-1)[flat_index].item()
    return repr(v) if isinstance(v, float) else str(v)


def _check_output(out, exp, atol, rtol):
    """One output against its expected -> (ok, detail). ok is None when nothing was compared:
    zero elements compare nothing, so they are no pass."""
    if out.is_complex() or exp.is_complex():
        return False, ("FAIL (complex values are not compared; return the real and "
                       "imaginary parts as separate outputs)")
    size_msg = _size_mismatch(out, exp)
    if size_msg is not None:
        return False, f"FAIL ({size_msg})"
    notes = []
    if out.shape != exp.shape and not _broadcasts_onto(exp, out):
        # Equal counts. A KernelSession output is flat, so it takes the reference's shape. Other
        # layouts compare in flat order, as they always did, and the line says so.
        out, exp = _align_pair(out, exp)
        if out.shape != exp.shape:
            notes.append(f"output shape {list(out.shape)} compared in flat order with "
                         f"expected shape {list(exp.shape)}")
            out = out.reshape(exp.shape)
    n = out.numel()
    if n == 0:
        return None, "not compared (0 elements)"
    diff, close = _abs_diff_and_close(out, exp, atol, rtol)
    rounded = _rounded_match(out, exp, close)
    if rounded is not None:
        if bool(rounded.any()):
            close = close | rounded
            notes.append(f"{int(rounded.sum().item())} elements pass as the expected rounded "
                         f"to {str(out.dtype).removeprefix('torch.')}")
    note = "".join(f"; {text}" for text in notes)
    if bool(close.all()):
        # Over finite diffs only (matching NaNs and infinities diff NaN).
        finite_diff = diff[diff.isfinite()]
        max_err = finite_diff.max().item() if finite_diff.numel() > 0 else 0.0
        return True, f"PASS (max_err={max_err:.2e}{note})"
    bad = ~close
    # The worst failing element, a NaN difference (a NaN mismatch) ranking first.
    rank = torch.where(bad, torch.nan_to_num(diff, nan=float("inf"), posinf=float("inf")),
                       torch.full_like(diff, -1.0))
    worst_idx = int(rank.flatten().argmax().item())
    unrav, idx = [], worst_idx
    for s in reversed(out.shape):
        unrav.append(idx % s)
        idx //= s
    unrav.reverse()
    exp_full = exp.expand(out.shape)
    err = diff.flatten()[worst_idx].item()
    threshold = atol + rtol * abs(float(exp_full.reshape(-1)[worst_idx].item()))
    sizes = ("" if out.numel() == exp.numel() else
             "; an expected that broadcasts is compared with every "
             "output element: " + _sizes(out, exp))
    return False, (f"FAIL (err={err:.2e} vs tol={threshold:.2e}, "
                   f"worst@{unrav}: {_value(out, worst_idx)} vs "
                   f"{_value(exp_full, worst_idx)}, {int(bad.sum().item())}/{n} elements "
                   f"outside tolerance{sizes}{note})")


def verdict_word(ok, covered=True) -> str:
    """The word a verify line starts with: FAIL, PASS, or NOT VERIFIED when nothing failed but
    some output went uncompared."""
    if not ok:
        return "FAIL"
    return "PASS" if covered else "NOT VERIFIED"


def _verify(outputs, ref, inputs, atol=1e-5, rtol=1e-5, coverage=None, used=None):
    """Verify outputs against a reference -> (passed, message); dicts compare by key.
    ``coverage`` gets one bool: whether every output (at least one) was compared. A pass with
    False coverage certifies nothing about the skipped outputs. ``used`` gets the expected
    values compared (a reference callable's return), so a diff dump shows the same ones."""
    def _covered(flag):
        if coverage is not None:
            coverage.append(bool(flag))

    if callable(ref):
        expected = ref(inputs)
        if isinstance(expected, torch.Tensor):
            expected = (expected,)
        elif isinstance(expected, dict):
            pass  # keep as dict
        elif not isinstance(expected, (list, tuple)):
            expected = (expected,)
    elif isinstance(ref, torch.Tensor):
        expected = (ref,)
    elif isinstance(ref, dict):
        expected = ref
    elif isinstance(ref, (list, tuple)) and all(
            isinstance(t, torch.Tensor) for t in ref):
        expected = ref
    else:
        _covered(False)
        return True, "no reference"

    if used is not None:
        used.append(expected)
    if isinstance(expected, dict):
        if not isinstance(outputs, dict):
            _covered(False)
            return False, "expected is a dict but run() returned a list/tuple"
        pairs = [(k, outputs.get(k), expected[k]) for k in expected]
        # A key the expected dict lacks is never compared.
        all_compared = bool(pairs) and all(k in expected for k in outputs)
    elif isinstance(outputs, dict):
        _covered(False)
        return False, "run() returned a dict but expected is a list/tuple"
    else:
        if not isinstance(outputs, (list, tuple)):
            outputs = (outputs,)
        if len(outputs) != len(expected):
            _covered(False)
            return False, (f"output count mismatch: {len(outputs)} vs "
                           f"{len(expected)} expected")
        pairs = [(str(i), out, exp) for i, (out, exp) in
                 enumerate(zip(outputs, expected))]
        all_compared = bool(pairs)

    all_ok = True
    msgs = []
    for label, out, exp in pairs:
        if out is None:
            all_ok = False
            msgs.append(f"output[{label}]: FAIL (run() returned no {label!r} output)")
            continue
        if not isinstance(exp, torch.Tensor):
            try:
                exp = _as_tensor(exp)
            except (TypeError, ValueError) as exc:
                all_ok = False
                msgs.append(f"output[{label}]: FAIL (expected not read as numbers: {exc})")
                continue
        if exp.device != out.device:
            exp = exp.to(out.device)
        ok, detail = _check_output(out, exp, atol, rtol)
        if ok is None:
            all_compared = False
        elif not ok:
            all_ok = False
        msgs.append(f"output[{label}]: {detail}")
    if isinstance(expected, dict):
        msgs.extend(f"output[{k}]: not compared (expected has no {k!r} key)"
                    for k in outputs if k not in expected)
    _covered(all_compared)
    return all_ok, "; ".join(msgs)
