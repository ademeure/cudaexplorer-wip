"""Universal input fuzzer for kbox test files: per seed ``fuzz_N`` (randn with every special:
NaN, inf, subnormals, boundaries), ``safe_N`` (no NaN/inf) and ``rand_N`` (plain randn). A
shared region covers the cross product of specials across float inputs (33^2 for binary ops),
each seed a different slice."""
from __future__ import annotations

import math
import torch

_FINITE_SPECIALS = [
    0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 4.0, -4.0,
    100.0, -100.0, 1e-7, -1e-7, 1e7, -1e7,
    1.401298464324817e-45,               # smallest subnormal (0x00000001)
    -1.401298464324817e-45,
    1.1754942106924411e-38,              # largest subnormal (0x007FFFFF)
    -1.1754942106924411e-38,
    1.1754943508222875e-38,              # smallest normal (0x00800000)
    -1.1754943508222875e-38,
    1e8, -1e8,  # large, yet no overflow in short dot products
    float("inf"), float("-inf"),
]

# The canonical quiet NaN by default: topk/sort-like ops promise no order across payloads. Payload
# and sign variants are a stress mode, built through a uint32 view to keep exact bits.
_CANONICAL_NAN_BITS = [0x7FC00000]
_NAN_BITS = [
    0x7FC00000,  # +qNaN (default, payload=0)
    0xFFC00000,  # -qNaN (sign bit set)
    0x7FC00001,  # +qNaN payload=1
    0x7FFFFFFF,  # +qNaN all payload bits set
    0x7F800001,  # +sNaN: no GPU trap, but a different bit pattern
]

SAFE_SPECIAL_VALUES = [v for v in _FINITE_SPECIALS
                       if not math.isinf(v)]


def _build_specials(device, *, nan_variants=False):
    """The specials tensor with exact NaN bit patterns."""
    import numpy as np
    finite = torch.tensor(_FINITE_SPECIALS, dtype=torch.float32, device=device)
    nan_bits_src = _NAN_BITS if nan_variants else _CANONICAL_NAN_BITS
    nan_np = np.array(nan_bits_src, dtype=np.uint32).view(np.int32)
    nan_bits = torch.from_numpy(nan_np).to(device)
    nans = nan_bits.view(torch.float32)
    return torch.cat([finite, nans])


def fuzz_inputs(baseline_inputs, seeds=10, specs=None, *, nan_variants=False):
    """Yield (label, variant_inputs), three per seed. Non-float tensors are cloned unchanged;
    bf16 and fp16 get the f32 specials cast down. List or tuple inputs only."""
    if not baseline_inputs:
        return
    if not isinstance(baseline_inputs, (list, tuple)):
        return  # dict inputs are not supported
    device = baseline_inputs[0].device
    all_specials = _build_specials(device, nan_variants=nan_variants)
    safe_specials = torch.tensor(SAFE_SPECIAL_VALUES, dtype=torch.float32,
                                 device=device)
    specs = list(specs or ())
    for seed in range(seeds):
        yield _gen(baseline_inputs, seed, all_specials, "fuzz", specs)
        yield _gen(baseline_inputs, seed, safe_specials, "safe", specs)
        yield _gen_rand(baseline_inputs, seed, specs)


def _gen(baseline, seed, specials_f32, prefix, specs=None):
    device = baseline[0].device
    g = torch.Generator(device=device).manual_seed(seed)
    ns = len(specials_f32)
    frac = 0.05 + 0.20 * ((seed * 7 + 3) % 11) / 10

    # Every float input shares one region length so every combination is covered.
    n_float = sum(1 for t in baseline if t.is_floating_point())
    full_xprod = ns ** n_float

    variant = []
    float_idx = 0
    for input_idx, t in enumerate(baseline):
        if not t.is_floating_point():
            variant.append(t.clone())
            continue

        s = specials_f32.to(t.dtype)
        flat = torch.randn(t.numel(), dtype=t.dtype, device=t.device, generator=g)
        n = flat.numel()

        mask = torch.rand(flat.shape, device=device, generator=g) < frac
        idx = torch.randint(ns, flat.shape, device=device, generator=g)
        flat[mask] = s[idx[mask]]

        # Position p is one combination: input k takes the k-th base-ns digit of the combination
        # index. ``guarantee_len = min(n, ns^n_float)``; the seed shift moves consecutive seeds
        # through disjoint slices. (The old ``positions // stride + seed`` made inputs constant and
        # collapsed coverage; test_fuzz_cross_product.py.)
        guarantee_len = min(full_xprod, n)
        stride = ns ** float_idx
        offset = (seed * guarantee_len) % n if guarantee_len < n else 0
        positions = torch.arange(guarantee_len, device=device,
                                  dtype=torch.int64)
        combo_idx = (seed * guarantee_len + positions) % full_xprod
        values = s[((combo_idx // stride) % ns).to(torch.long)]
        end = offset + guarantee_len
        if end <= n:
            flat[offset:end] = values
        else:
            split = n - offset
            flat[offset:] = values[:split]
            flat[:end - n] = values[split:]

        flat = _legalize_float(flat, _legal_spec(specs, input_idx))
        flat = _legalize_float(flat, _stable_spec(specs, input_idx))
        float_idx += 1
        variant.append(flat.view(t.shape))

    return (f"{prefix}_{seed}", variant)


def _gen_rand(baseline, seed, specs=None):
    """Plain randn: normal-range computation."""
    device = baseline[0].device
    # Salt above 32 bits so no user seed collides with _gen()'s generator.
    g = torch.Generator(device=device).manual_seed(seed + (1 << 32))

    variant = []
    for input_idx, t in enumerate(baseline):
        if not t.is_floating_point():
            variant.append(t.clone())
            continue
        flat = torch.randn(t.numel(), dtype=t.dtype, device=t.device,
                           generator=g)
        flat = _legalize_float(flat, _legal_spec(specs, input_idx))
        flat = _legalize_float(flat, _stable_spec(specs, input_idx))
        variant.append(flat.view(t.shape))

    return (f"rand_{seed}", variant)


def _legal_spec(specs, input_idx):
    if not specs or input_idx >= len(specs):
        return None
    spec = specs[input_idx]
    return getattr(spec, "legal", None)


def _stable_spec(specs, input_idx):
    if not specs or input_idx >= len(specs):
        return None
    spec = specs[input_idx]
    return getattr(spec, "stable", None)


def _legalize_float(values, spec):
    if spec is None or getattr(spec, "kind", "any") == "any":
        return values
    out = values
    stable_only = getattr(spec, "kind", None) == "stable"
    vmin = getattr(spec, "min", None)
    vmax = getattr(spec, "max", None)
    amin = getattr(spec, "amin", None)
    amax = getattr(spec, "amax", None)
    if vmin is not None or vmax is not None:
        lo = -float("inf") if vmin is None else float(vmin)
        hi = float("inf") if vmax is None else float(vmax)
        clamped = out.clamp(lo, hi)
        out = torch.where(torch.isfinite(out), clamped, out) if stable_only else clamped
    if amax is not None:
        clamped = out.clamp(-float(amax), float(amax))
        out = torch.where(torch.isfinite(out), clamped, out) if stable_only else clamped
    if amin is not None:
        min_abs = float(amin)
        signs = torch.where(out < 0, -1.0, 1.0)
        out = torch.where(out.abs() < min_abs, signs * min_abs, out)
    if getattr(spec, "finite", None):
        replacement = _finite_replacement(spec)
        posinf = float(amax) if amax is not None else (
            float(vmax) if vmax is not None else 1.0)
        neginf = -float(amax) if amax is not None else (
            float(vmin) if vmin is not None else -1.0)
        out = torch.nan_to_num(out, nan=replacement,
                               posinf=posinf, neginf=neginf)
        if vmin is not None or vmax is not None:
            lo = -float("inf") if vmin is None else float(vmin)
            hi = float("inf") if vmax is None else float(vmax)
            out = out.clamp(lo, hi)
        if amin is not None:
            min_abs = float(amin)
            signs = torch.where(out < 0, -1.0, 1.0)
            out = torch.where(out.abs() < min_abs, signs * min_abs, out)
    elif getattr(spec, "no_nan", None):
        out = torch.nan_to_num(
            out, nan=_finite_replacement(spec),
            posinf=float("inf"), neginf=-float("inf"))
    return out


def _finite_replacement(spec):
    amin = getattr(spec, "amin", None)
    if amin is not None:
        return float(amin)
    vmin = getattr(spec, "min", None)
    vmax = getattr(spec, "max", None)
    if vmin is not None and float(vmin) > 0.0:
        return float(vmin)
    if vmax is not None and float(vmax) < 0.0:
        return float(vmax)
    return 0.0
