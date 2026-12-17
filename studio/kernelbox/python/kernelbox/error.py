"""Error computation for precision sweeps."""
from __future__ import annotations

import math
import torch


def _require_real(actual, expected):
    if actual.is_complex() or expected.is_complex():
        raise ValueError("complex tensors are unsupported by these real-valued error metrics")


def _integral_abs_error(actual, expected):
    """Exact integer magnitude, rounded to float64 only after subtraction."""
    if actual.dtype == torch.bool:
        return actual.logical_xor(expected).to(torch.float64)
    if actual.element_size() < 8:
        return (actual.to(torch.int64) - expected.to(torch.int64)).abs().to(torch.float64)

    # int64 differences span the full uint64 range and torch lacks CPU uint64 subtraction: bias
    # onto a monotonic uint64 line, subtract, round the exact magnitude once.
    import numpy as np
    av = actual.detach().cpu().numpy()
    ev = expected.detach().cpu().numpy()
    if actual.dtype == torch.int64:
        sign = np.uint64(1 << 63)
        av = av.view(np.uint64) ^ sign
        ev = ev.view(np.uint64) ^ sign
    delta = np.where(av >= ev, av - ev, ev - av)
    return torch.from_numpy(delta.astype(np.float64)).to(actual.device)


def compute_errors(actual, expected):
    """Per-element (abs_err, rel_err), both float64; same-dtype integers and bools compare
    exactly. Mixed float/integral or integral dtypes refuse (a cast can hide mismatches). Matching NaNs and same-sign infinities are 0; any
    NaN or infinity mismatch is inf."""
    if actual.shape != expected.shape:
        raise ValueError(
            "actual and expected must have identical shapes, got "
            f"{tuple(actual.shape)} and {tuple(expected.shape)}")
    _require_real(actual, expected)

    actual_float = actual.is_floating_point()
    expected_float = expected.is_floating_point()
    if actual_float != expected_float:
        raise ValueError("cannot compare floating and integral tensors implicitly")
    if not actual_float and actual.dtype != expected.dtype:
        raise ValueError("integral tensors must have identical dtypes")

    dtype = (torch.float64 if not actual_float or
             torch.float64 in (actual.dtype, expected.dtype) else torch.float32)
    raw_a, raw_e = actual.flatten(), expected.flatten()
    a = raw_a.to(dtype=dtype)
    e = raw_e.to(dtype=dtype)
    # In float64, so two finite float32 values never subtract to an infinity.
    abs_err = (
        (a.to(torch.float64) - e.to(torch.float64)).abs()
        if actual_float else _integral_abs_error(raw_a, raw_e)
    )
    # Relative to a zero reference, a difference is infinitely large: inf, never a small number
    # from a floored denominator. error_summary counts these apart (n_zero_ref). In float64, so
    # a float32 ratio cannot overflow to inf.
    abs64, ref64 = abs_err.to(torch.float64), e.abs().to(torch.float64)
    rel_err = torch.where(ref64 == 0, torch.where(abs64 == 0, 0.0, float('inf')),
                          abs64 / ref64)
    both_nan = a.isnan() & e.isnan()
    abs_err[both_nan] = 0.0
    rel_err[both_nan] = 0.0
    mm = a.isnan() != e.isnan()
    abs_err[mm] = float('inf')
    rel_err[mm] = float('inf')
    # Same-sign infinities are exactly right (saturating kernels, +inf
    # masking), but inf - inf gave NaN.
    matching_inf = (a.isinf() & e.isinf()
                    & (a.sign() == e.sign()))
    abs_err[matching_inf] = 0.0
    rel_err[matching_inf] = 0.0
    # inf/inf would be NaN: an infinity mismatch is a wrong answer.
    mismatched_inf = (a.isinf() | e.isinf()) & ~matching_inf
    abs_err[mismatched_inf] = float('inf')
    rel_err[mismatched_inf] = float('inf')
    return abs_err, rel_err


def error_summary(abs_err, rel_err, expected=None):
    """Summary stats: mean and RMS over finite absolute errors; a nonfinite mismatch makes the
    maxima infinite, and p99 too once its rank reaches one. ``n_zero_ref`` counts differences
    against a zero reference. Pass ``expected`` (as given to compute_errors) to count exactly
    those; without it every infinite relative error counts, including a float64 ratio past
    float64's range against a tiny nonzero reference. Zero elements compare nothing:
    n_total is 0 and every statistic NaN, never a reading of agreement."""
    f = abs_err.isfinite()
    if expected is None:
        zero_ref = rel_err.isinf()
    else:
        zero_ref = (expected.flatten() == 0).to(abs_err.device) & (abs_err != 0)
    n = len(abs_err)
    if n == 0:
        nan = float('nan')
        return {'max_abs': nan, 'max_rel': nan,
                'rms_abs': nan, 'mean_abs': nan,
                'p99_rel': nan,
                'n_exact': 0, 'n_total': 0, 'n_nan_mm': 0, 'n_zero_ref': 0}
    if not f.any():
        return {'max_abs': float('inf'), 'max_rel': float('inf'),
                'rms_abs': float('inf'), 'mean_abs': float('inf'),
                'p99_rel': float('inf'),
                'n_exact': 0, 'n_total': n, 'n_nan_mm': n, 'n_zero_ref': 0}
    fa, fr = abs_err[f], rel_err[f]
    finite_max_abs = fa.max().item()
    if finite_max_abs == 0.0:
        mean_abs = rms_abs = 0.0
    else:
        scaled = fa / finite_max_abs
        mean_abs = (scaled.mean() * finite_max_abs).item()
        rms_abs = (scaled.pow(2).mean().sqrt() * finite_max_abs).item()

    hard_mismatch = (~f).any().item()
    max_abs = float('inf') if hard_mismatch else finite_max_abs
    if hard_mismatch or not rel_err.isfinite().all().item():
        max_rel = float('inf')
    else:
        max_rel = fr.max().item()

    # torch.quantile returns NaN when interpolation touches +inf: handle the infinite upper rank.
    rel_values = torch.nan_to_num(
        rel_err.flatten(), nan=float('inf'), posinf=float('inf'),
        neginf=float('inf'))
    if len(rel_values) <= 10:
        p99_rel = rel_values.max().item()
    elif rel_values.isfinite().all().item():
        p99_rel = rel_values.quantile(0.99).item()
    else:
        ordered = rel_values.sort().values
        rank = 0.99 * (len(ordered) - 1)
        lower_idx = math.floor(rank)
        upper_idx = math.ceil(rank)
        lower = ordered[lower_idx].item()
        upper = ordered[upper_idx].item()
        if lower_idx == upper_idx:
            p99_rel = lower
        elif math.isinf(upper):
            p99_rel = float('inf')
        else:
            p99_rel = lower + (upper - lower) * (rank - lower_idx)
    return {
        'max_abs': max_abs,
        'max_rel': max_rel,
        'mean_abs': mean_abs,
        'rms_abs': rms_abs,
        'p99_rel': p99_rel,
        'n_exact': (fa == 0).sum().item(),
        'n_total': n,
        'n_nan_mm': (~f).sum().item(),
        'n_zero_ref': (f & zero_ref).sum().item(),
    }


def ulp_error(actual, expected):
    """Exact ULP distances as float64 (+0 and -0 equal); more meaningful than relative error near
    zero. The grid is the actual's: float64's for a float64 actual, else float32's (float16 and
    bfloat16 count float32 ULPs), with the expected rounded onto it. Integer tensors refuse:
    they have no ULP. Matching NaNs or same-sign infinities are 0; a NaN on one side, an infinity
    on one side or opposite infinities are inf."""
    import numpy as np
    if actual.shape != expected.shape:
        raise ValueError(
            "actual and expected must have identical shapes, got "
            f"{tuple(actual.shape)} and {tuple(expected.shape)}")
    _require_real(actual, expected)
    if not (actual.is_floating_point() and expected.is_floating_point()):
        raise ValueError("ULP distance needs floating tensors; compare integers exactly")

    if actual.dtype == torch.float64:
        dtype, bits, width = torch.float64, np.uint64, 64
    else:
        dtype, bits, width = torch.float32, np.uint32, 32
    a = actual.to(dtype).flatten().cpu().numpy()
    e = expected.to(dtype).flatten().cpu().numpy()
    # Sign/magnitude bits onto one monotonic uint64 line, both zeros meeting at the sign bit.
    sign = np.uint64(1 << (width - 1))

    def ordered(x):
        b = x.view(bits).astype(np.uint64)
        mag = b & (sign - np.uint64(1))
        return np.where((b & sign) != 0, sign - mag, sign + mag)

    ai, ei = ordered(a), ordered(e)
    ulps = np.where(ai >= ei, ai - ei, ei - ai)
    result = torch.from_numpy(ulps.astype(np.float64))
    a_nan = torch.from_numpy(np.isnan(a))
    e_nan = torch.from_numpy(np.isnan(e))
    a_inf = torch.from_numpy(np.isinf(a))
    e_inf = torch.from_numpy(np.isinf(e))
    result[a_nan & e_nan] = 0.0
    result[a_nan != e_nan] = float('inf')
    # An infinity is no finite number of ULPs from anything but itself.
    result[(a_inf | e_inf) & torch.from_numpy(a != e)] = float('inf')
    return result


def unary_sweep_points():
    """~1800 points spanning the full float32 range."""
    pts = []
    for e in range(-45, 39):
        for m in [1.0, 2.0, 5.0]:
            v = m * (10.0 ** e)
            if 0 < v < 3.5e38:
                pts.append(v)
    pts += [-v for v in pts]
    pts += [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, math.pi, -math.pi,
            float('inf'), float('-inf'), float('nan')]
    pts += [i / 100 for i in range(-99, 100)]
    return sorted(set(pts), key=lambda x: (x != x, abs(x), x))


def binary_grid_points(n=40):
    """Critical values for 2D grid of binary ops."""
    pts = [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 100.0, -100.0,
           1e-7, -1e-7, 1e7, -1e7, float('inf'), float('-inf'), float('nan')]
    for e in [-38, -7, -1, 0, 1, 7, 38]:
        pts.extend([10.0 ** e, -(10.0 ** e)])
    return sorted(set(pts), key=lambda x: (x != x, abs(x), x))[:n]


DTYPE_MAP = {
    'f64': torch.float64,
    'f32': torch.float32,
    'bf16': torch.bfloat16,
    'f16': torch.float16,
}

try:
    DTYPE_MAP['fp8_e4m3'] = torch.float8_e4m3fn
    DTYPE_MAP['fp8_e5m2'] = torch.float8_e5m2
except AttributeError:
    pass  # PyTorch without FP8


def safe_cast(tensor, dtype):
    """Cast to dtype, clamping to a narrow type's range."""
    dt = DTYPE_MAP.get(dtype, dtype) if isinstance(dtype, str) else dtype
    if dt in (torch.float64, torch.float32):
        return tensor.to(dt)
    info = torch.finfo(dt)
    return tensor.clamp(info.min, info.max).to(dt)


def write_csv(path, rows):
    """Write list of dicts to CSV."""
    import csv, os
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
