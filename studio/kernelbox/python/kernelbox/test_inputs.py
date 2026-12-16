"""Shared test input utilities for adversarial and seeded random generation.

Used by MCP task definitions and compatible with the aten reference kernel
registry pattern in kernelbox/ref_kernels/registry.py.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch

# IEEE 754 edge cases: zero, negative zero, normals, subnormals, NaN, ±inf
SPECIAL = [
    0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 4.0, 100.0, -100.0,
    1e-7, 1e7, 1e-45, -1e-45, 1.18e-38, -1.18e-38,
    float("nan"), float("inf"), float("-inf"),
]


def special_values(n: int, dtype=torch.float32, device="cuda") -> torch.Tensor:
    """Tile SPECIAL values to fill n elements."""
    v = torch.tensor(SPECIAL, device=device, dtype=dtype)
    return v.repeat((n + len(v) - 1) // len(v))[:n]


def adversarial_1d(shape: Sequence[int], dtype=torch.float32,
                   device="cuda") -> list[torch.Tensor]:
    """Single tensor filled with adversarial special values."""
    n = math.prod(shape)
    return [special_values(n, dtype=dtype, device=device).reshape(shape)]


def adversarial_pair(shape: Sequence[int], dtype=torch.float32,
                     device="cuda") -> list[torch.Tensor]:
    """Two tensors: cross-product of all SPECIAL values with each other."""
    n = math.prod(shape)
    v = torch.tensor(SPECIAL, device=device, dtype=dtype)
    m = len(v)
    a = v.repeat_interleave(m).repeat((n + m * m - 1) // (m * m))[:n]
    b = v.repeat(m).repeat((n + m * m - 1) // (m * m))[:n]
    return [a.reshape(shape), b.reshape(shape)]


def adversarial_positive(shape: Sequence[int], dtype=torch.float32,
                         device="cuda", bias=0.01) -> list[torch.Tensor]:
    """Single tensor of positive adversarial values (for log, sqrt, etc.)."""
    n = math.prod(shape)
    v = special_values(n, dtype=dtype, device=device)
    v = v.abs().add_(bias)
    v[v.isnan()] = bias  # NaN → bias (small positive)
    return [v.reshape(shape)]


def adversarial_unit(shape: Sequence[int], dtype=torch.float32,
                     device="cuda") -> list[torch.Tensor]:
    """Single tensor with values in (-1, 1) for asin/acos/atanh."""
    n = math.prod(shape)
    unit = [0.0, 0.5, -0.5, 0.99, -0.99, 0.0, 0.1, -0.1]
    t = torch.tensor(unit * ((n + len(unit) - 1) // len(unit)),
                     device=device, dtype=dtype)[:n]
    return [t.reshape(shape)]


def seeded_randn(shape: Sequence[int], seed: int, dtype=torch.float32,
                 device="cuda") -> torch.Tensor:
    """Reproducible random normal tensor."""
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, device=device, dtype=dtype, generator=g)


def seeded_rand(shape: Sequence[int], seed: int, dtype=torch.float32,
                device="cuda") -> torch.Tensor:
    """Reproducible random uniform [0, 1) tensor."""
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, device=device, dtype=dtype, generator=g)


def seeded_uniform(shape: Sequence[int], seed: int, lo: float = 0.0,
                   hi: float = 1.0, dtype=torch.float32,
                   device="cuda") -> torch.Tensor:
    """Reproducible random uniform [lo, hi) tensor."""
    return seeded_rand(shape, seed, dtype=dtype, device=device) * (hi - lo) + lo


def seeded_positive(shape: Sequence[int], seed: int, bias: float = 0.01,
                    dtype=torch.float32, device="cuda") -> torch.Tensor:
    """Reproducible positive random tensor (for log/sqrt domains)."""
    return seeded_rand(shape, seed, dtype=dtype, device=device) + bias


# ── 2D adversarial patterns (for softmax, layernorm, etc.) ────────


def adversarial_2d(shape: tuple[int, int], dtype=torch.float32,
                   device="cuda") -> torch.Tensor:
    """2D tensor with systematic adversarial rows.

    Rows cycle through challenging patterns:
      0: tiled SPECIAL values (NaN, inf, subnormals, ±0)
      1: all identical (tests zero-variance)
      2: large positive (exp overflow)
      3: large negative (exp underflow)
      4: mixed ±extreme (dynamic range)
      5: all NaN
      6: all +inf
      7: all -inf
      8: alternating ±subnormal
      9: single nonzero (sparse)
     10: negative zero
     11: tiled SPECIAL (repeat)
    """
    rows, cols = shape
    x = torch.zeros(rows, cols, device=device, dtype=dtype)
    patterns = _ADVERSARIAL_ROW_PATTERNS
    for r in range(rows):
        pattern = patterns[r % len(patterns)]
        pattern(x, r, cols)
    return x


def _row_special(x, r, cols):
    v = torch.tensor(SPECIAL, device=x.device, dtype=x.dtype)
    x[r, :] = v.repeat((cols + len(v) - 1) // len(v))[:cols]


def _row_identical(x, r, cols):
    x[r, :] = 42.0


def _row_large_pos(x, r, cols):
    x[r, :] = 1000.0
    if cols > 1:
        x[r, 0] = 1001.0  # one slightly larger (tests argmax stability)


def _row_large_neg(x, r, cols):
    x[r, :] = -1000.0


def _row_mixed_extreme(x, r, cols):
    x[r, :cols // 2] = 500.0
    x[r, cols // 2:] = -500.0


def _row_all_nan(x, r, cols):
    x[r, :] = float("nan")


def _row_all_posinf(x, r, cols):
    x[r, :] = float("inf")


def _row_all_neginf(x, r, cols):
    x[r, :] = float("-inf")


def _row_alternating_subnormal(x, r, cols):
    x[r, 0::2] = 1e-45
    x[r, 1::2] = -1e-45


def _row_single_nonzero(x, r, cols):
    x[r, :] = 0.0
    if cols > 0:
        x[r, cols // 2] = 1.0


def _row_neg_zero(x, r, cols):
    x[r, :] = -0.0


_ADVERSARIAL_ROW_PATTERNS = [
    _row_special, _row_identical, _row_large_pos, _row_large_neg,
    _row_mixed_extreme, _row_all_nan, _row_all_posinf, _row_all_neginf,
    _row_alternating_subnormal, _row_single_nonzero, _row_neg_zero,
]


# ── Sentinel-probe generators (single special in sane tensor) ────


# ── 1D adversarial patterns (for reduction, etc.) ────────────────


def adversarial_reduction(shape: Sequence[int], dtype=torch.float32,
                          device="cuda") -> torch.Tensor:
    """1D tensor with systematic adversarial patterns for reduction.

    Layout (tiled if n > block_size):
      Section 0: tiled SPECIAL values
      Section 1: alternating +1/-1 (cancellation)
      Section 2: +inf, -inf, nan (propagation)
      Section 3: alternating ±subnormal
      Section 4: large magnitude (1e6, -1e6)
      Section 5: negative zeros
    """
    n = math.prod(shape)
    x = torch.zeros(n, device=device, dtype=dtype)

    # Divide into sections
    sec = max(n // 6, 1)

    # Section 0: tiled SPECIAL
    v = torch.tensor(SPECIAL, device=device, dtype=dtype)
    end = min(sec, n)
    x[:end] = v.repeat((end + len(v) - 1) // len(v))[:end]

    # Section 1: alternating +1/-1
    s, e = sec, min(2 * sec, n)
    x[s:e:2] = 1.0
    x[s + 1:e:2] = -1.0

    # Section 2: inf/nan propagation
    s, e = 2 * sec, min(3 * sec, n)
    if e > s:
        x[s] = float("inf")
    if e > s + 1:
        x[s + 1] = float("-inf")
    if e > s + 2:
        x[s + 2] = float("nan")

    # Section 3: alternating subnormals
    s, e = 3 * sec, min(4 * sec, n)
    x[s:e:2] = 1e-45
    x[s + 1:e:2] = -1e-45

    # Section 4: large magnitude
    s, e = 4 * sec, min(5 * sec, n)
    x[s:e:2] = 1e6
    x[s + 1:e:2] = -1e6

    # Section 5: negative zeros
    s, e = 5 * sec, min(6 * sec, n)
    x[s:e] = -0.0

    return x.reshape(shape)


def adversarial_affine(cols: int, dtype=torch.float32,
                       device="cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Adversarial gamma/beta for layernorm testing.

    Returns (gamma, beta) with challenging patterns:
      gamma: mix of 0, negative, large, subnormal, 1.0
      beta:  mix of 0, large, ±inf, NaN
    """
    gamma = torch.ones(cols, device=device, dtype=dtype)
    beta = torch.zeros(cols, device=device, dtype=dtype)

    # Gamma challenges
    if cols > 0:
        gamma[0] = 0.0           # zero scale
    if cols > 1:
        gamma[1] = -1.0          # negative scale (sign inversion)
    if cols > 2:
        gamma[2] = 1e7           # large scale
    if cols > 3:
        gamma[3] = 1e-38         # subnormal scale
    if cols > 4:
        gamma[4] = float("inf")  # inf scale
    if cols > 5:
        gamma[5] = float("nan")  # nan scale

    # Beta challenges
    if cols > 6:
        beta[6] = 1e5            # large offset
    if cols > 7:
        beta[7] = float("inf")
    if cols > 8:
        beta[8] = float("-inf")
    if cols > 9:
        beta[9] = float("nan")

    return gamma, beta
