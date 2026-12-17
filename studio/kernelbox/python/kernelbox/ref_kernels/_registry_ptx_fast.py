"""Tier 2/3 aggressive PTX registry — _registry_ptx_fast.py.

Companion to `_registry_ptx.py` (Tier 1, IEEE-exact). This file is the
performance-oriented counterpart and trades accuracy for throughput
wherever the op's `fuzz_atol` budget permits.
Design invariants
=================
1. **Default input shapes.** Entry construction rounds shape-producing
   keys up to a multiple of **1024** (subject to `_NO_ALIGN_FAST` for ops
   with fixed aten references). Runtime shapes select guarded vector or
   scalar fallback plans. Aligned shapes allow:
     - 128-bit vectorized loads (`ld.global.v4.f32`, 4 floats per load,
       16-byte alignment guaranteed by PyTorch's 256-byte allocator and
       by index multiples of 4).
     - No tail guards — `block × grid × 4 == n` exactly.
     - Block size 256, grid = n/1024, each thread owns 4 consecutive
       elements and runs a `#pragma unroll 4` compute loop.

2. **NaN / ±inf semantics.** Preserved where aten preserves them. We still
   use `max.NaN.f32` / `min.NaN.f32` for `maximum` / `minimum`, still use
   `set.neu.f32.f32` for `ne`, and still propagate NaN through elementwise
   transcendentals. "Aggressive" does **not** mean "wrong under NaN" in
   this tier — that freedom is reserved for the BF16-constrained tier
   where inputs are contractually clean.

3. **Approximate transcendentals** — every op that has a PTX `.approx`
   form uses it:
      exp   → `ex2.approx.f32` after `x * log2(e)` (~2 ULP)
      log   → `lg2.approx.f32 * ln(2)`               (~1 ULP)
      sin   → `sin.approx.f32`  (accurate for |x| < 48039)
      cos   → `cos.approx.f32`
      tanh  → `tanh.approx.f32` (SM 7.5+, ~1 ULP)
      rcp   → `rcp.approx.f32`  (~1 ULP)
      rsqrt → `rsqrt.approx.f32` (~1 ULP)
      div   → `div.rn` (exact: rounding modes + denormal divisors)
      sqrt  → `sqrt.approx.f32` via `rsqrt.approx; rcp.approx`
              (stays correct for 0 via explicit guard)
   Compound ops (sigmoid, silu, mish, gelu, softplus, log_sigmoid) use
   `ex2.approx` + `rcp.approx` chains.

4. **NaN-propagation-free max/min** (`max.f32` / `min.f32` instead of
   `max.NaN.f32`) is used for internal reductions (softmax row-max, etc.)
   where NaN in a row poisons all elements downstream anyway.

5. **.sat modifier** (`cvt.sat.f32.f32`) used for 0..1 clamps — replaces
   the usual `max(x,0); min(x,1)` pair with a single instruction.

6. **FMA fusion** (`fma.rn.f32`) used wherever it matches the aten
   reference. Avoided where aten uses explicit two-rounding (e.g. the
   left-to-right associativity quirk in silu_backward).

7. **Tolerance model.** `atol_fast = max(atol, fuzz_atol, 1e-3)` — at
   least 1e-3 to accommodate chained approximate instructions. For ops
   whose fuzz_atol is already larger, we inherit it unchanged.

Sibling registries
==================
  - `_registry_ptx.py`       — Tier 1 exact (dims multiple of 32)
  - `_registry_ptx_bf16_safe.py` — BF16 I/O, no inf/NaN/subnormals, even
    more aggressive (TBD)

Usage:
    from kernelbox.ref_kernels._registry_ptx_fast import OPS_FAST
"""
import torch
import numpy as np

# Entries inherit the base problem and own the complete precision plan.
from .registry import OPS, _DIV_FLOOR_HELPER
from ._registry_ptx import (
    OPS_PTX,
    _NO_ALIGN as _NO_ALIGN_T1,
    prune_stale_overrides,
)
from ._variant_common import (
    aligned_dims,
    batch_tail,
    variant_entry,
)
from ._assets import load_kernel
from ._ptx_emit import (
    TILE_N,
    binary_fast as _binary_fast,
    bitwise_fast as _bitwise_fast,
    unary_fast as _unary_fast,
    unary_scalar_fast as _unary_scalar_fast,
    vec_elementwise as _vec_elementwise,
    vec_loads as _vec_loads,
    vec_stores as _vec_stores,
)

OPS_FAST = {}

_FAST_ATOL_FLOOR = 1e-3
_HEAVY_BUT_VEC = {"native_batch_norm"}
_FLAT_MARKER = '(blockIdx.x * blockDim.x + threadIdx.x) * 4'
_FAST_ELEMENTWISE = set()
_NO_ALIGN_FAST = frozenset(_NO_ALIGN_T1)
_V4_ROUTES = {
    "mm": ("K % 4 == 0 and N % 4 == 0", 4, 4),
    "bmm": ("d2 % 4 == 0 and d3 % 4 == 0", 4, 4),
    "addmm": ("d1 % 4 == 0 and d2 % 4 == 0", 4, 4),
    "baddbmm": ("d2 % 4 == 0 and d3 % 4 == 0", 4, 4),
    "linear": ("d1 % 4 == 0 and d2 % 4 == 0", 4, 4),
    "mv": ("d1 % 4 == 0", 1, 1),
    "dot": ("n % 4 == 0", 1, 1),
}


def _numel_from_dims(d):
    if "n" in d:
        return int(d["n"])
    if "d0" in d and "d1" in d:
        if "d2" in d and "d3" in d:
            return int(d["d0"]) * int(d["d1"]) * int(d["d2"]) * int(d["d3"])
        if "d2" in d:
            return int(d["d0"]) * int(d["d1"]) * int(d["d2"])
        return int(d["d0"]) * int(d["d1"])
    if all(k in d for k in ("N","C","H","W")):
        return int(d["N"]) * int(d["C"]) * int(d["H"]) * int(d["W"])
    return 1024  # conservative fallback


def _vector_plan(entry, *, base_kernel=None, tile_n=TILE_N):
    plan = entry.get("plan")
    if not isinstance(plan, dict):
        return
    steps = [s for s in plan.get("steps", ()) if isinstance(s, dict)]
    has_sibling = any(s.get("kernel", 0) != 0 for s in steps)
    vec_whens = []
    fallbacks = []
    for step in steps:
        if step.get("kernel", 0) != 0:
            # Retained base sibling kernel (e.g. the scalar broadcast
            # source at index 1): launch untouched — only the
            # vec-overridden source 0 gets the /tile_n thread rewrite.
            continue
        threads = step.get("threads")
        if threads is None:
            continue
        if isinstance(threads, int):
            extent = str(threads)
        elif isinstance(threads, str):
            extent = threads
        else:
            continue
        if not has_sibling and isinstance(base_kernel, str):
            # Single-source entry: duplicate the step against the exact
            # base kernel (appended below) for non-v4-aligned extents,
            # which the vec-gated step no longer claims — e.g. the [1]
            # special-value cases that otherwise match no step at all.
            fb = dict(step)
            fb["when"] = (
                f"(({extent}) % {tile_n}) != 0"
                if "when" not in step
                else f"(({step['when']}) and ((({extent}) % {tile_n}) != 0))")
            fallbacks.append(fb)
        step["when"] = (
            f"(({extent}) % {tile_n}) == 0"
            if "when" not in step
            else f"(({step['when']}) and ((({extent}) % {tile_n}) == 0))")
        step["threads"] = f"(({extent}) // {tile_n})"
        vec_whens.append(step["when"])
    if not vec_whens:
        return
    if fallbacks:
        kernels = entry["kernel"]
        if not isinstance(kernels, (list, tuple)):
            kernels = [kernels]
        fb_idx = len(kernels)
        entry["kernel"] = [*kernels, base_kernel]
        for fb in fallbacks:
            fb["kernel"] = fb_idx
        plan["steps"] = list(plan["steps"]) + fallbacks
        return
    # Sibling steps become the catch-all: anything the vec-gated steps no
    # longer claim — broadcast shapes AND non-v4-aligned same-shape inputs
    # — falls back to the exact base kernel (the broadcast source computes
    # same-shape correctly at mode 0). Without this, unaligned same-shape
    # inputs would match no step at all.
    fallback = "not (" + " or ".join(f"({w})" for w in vec_whens) + ")"
    for step in steps:
        if step.get("kernel", 0) != 0:
            step["when"] = fallback


def _aligned_plan(e, base_k, aligned, *, tile_x=1, tile_y=1):
    kernels = e["kernel"] if isinstance(e["kernel"], (list, tuple)) else [e["kernel"]]
    if isinstance(base_k, (list, tuple)):
        base_k = base_k[0]
    fb_idx = len(kernels)
    e["kernel"] = [*kernels, base_k]
    steps = []
    for s in e["plan"]["steps"]:
        if s.get("kernel", 0) != 0:
            steps.append(s)
            continue
        fast, fb = dict(s), dict(s, kernel=fb_idx)
        fast["when"] = (aligned if "when" not in s
                        else f"({s['when']}) and ({aligned})")
        fb["when"] = (f"not ({aligned})" if "when" not in s
                      else f"({s['when']}) and not ({aligned})")
        if tile_x != 1 or tile_y != 1:
            t = list(fast["threads"])
            t[0] = f"(({t[0]}) + {tile_x - 1}) // {tile_x}"
            t[1] = f"(({t[1]}) + {tile_y - 1}) // {tile_y}"
            fast["threads"] = t
        steps.extend((fast, fb))
    e["plan"]["steps"] = steps


def _fast_entry(name, base, kernel, **changes):
    entry = variant_entry(base, kernel=kernel, **changes)
    primary = entry["kernel"][0] if isinstance(entry["kernel"], (list, tuple)) else entry["kernel"]
    base_kernel = base["kernel"][0] if isinstance(base["kernel"], (list, tuple)) else base["kernel"]
    if name in _V4_ROUTES:
        aligned, tile_x, tile_y = _V4_ROUTES[name]
        _aligned_plan(entry, base_kernel, aligned, tile_x=tile_x, tile_y=tile_y)
    if name == "native_layer_norm" and "MAX_ELEMS" in primary:
        cols = "(d0 * d1 if LN_NORMALIZE_ALL else d1)"
        steps = entry["plan"]["steps"]
        entry["kernel"] = [entry["kernel"], base_kernel]
        entry["plan"]["steps"] = (
            [dict(step, when=f"{cols} <= 8192 and ({step['when']})") for step in steps]
            + [dict(step, kernel=1, when=f"{cols} > 8192 and ({step['when']})") for step in steps])
    flat = _FLAT_MARKER in primary
    if flat:
        entry["block"] = (256,)
        entry["grid"] = lambda d: ((_numel_from_dims(d) + 1023) // 1024,)
        _vector_plan(entry, base_kernel=base_kernel, tile_n=TILE_N)
        if name not in _HEAVY_BUT_VEC:
            _FAST_ELEMENTWISE.add(name)
    if name not in _NO_ALIGN_FAST:
        entry["dims"] = aligned_dims(
            entry["dims"], 1024 if flat and name not in _HEAVY_BUT_VEC else 32)
    base_atol = entry.get("atol", 1e-5) or 1e-5
    base_fuzz = entry.get("fuzz_atol") or base_atol
    entry["atol"] = max(base_atol, _FAST_ATOL_FLOOR, base_fuzz if base_fuzz < 1e10 else base_atol)
    entry["fuzz_atol"] = max(base_fuzz, _FAST_ATOL_FLOOR)
    return entry


def _fast_reg(name, kernel, **changes):
    OPS_FAST[name] = _fast_entry(name, OPS[name], kernel, **changes)


def _fast_reg_from_ptx(name):
    """Mirror the Tier-1 kernel when Tier 2/3 has no separate win.

    No-op when the Tier-1 override was pruned as stale — the op then
    falls back to the base registry in both tiers."""
    if name in OPS_PTX:
        _fast_reg(name, OPS_PTX[name]["kernel"])


# ═════════════════════════════════════════════════════════════════════════════
#  128-bit vectorized wrappers — configurable per-thread element count
# ═════════════════════════════════════════════════════════════════════════════
#
# Launch contract (post-alignment): each thread processes `tile_n` output
# elements via a single `ld.global.v4.f32` / `st.global.v4.f32` per input
# (tile_n=4 is the natural 128-bit single-instruction form). The
# per-element count is parameterizable so individual ops can override:
#
#   * `tile_n=4` (default) — one 128-bit vec load/store per input/output.
#     Block size 256, grid = n/(256*4) = n/1024. Dims must be multiple of
#     1024. This is what every flat elementwise op uses today.
#
#   * `tile_n=8` — two consecutive v4 loads per input per thread. Dims
#     must be multiple of 2048. Useful for bandwidth-bound ops with tiny
#     compute (copy/fill) where we want to hide the load latency more.
#
#   * `tile_n=16` — four v4 loads, one per 128-bit lane of a 512-bit
#     chunk. Dims must be multiple of 4096. Future path toward
#     `ld.global.v4.b64` bf16 loads (16 bf16 per load).
#
# The matmul ops have their own tile constants (`MM_TILE_M/N/K`) because
# their output is 2D — see the matmul section below. Reductions and
# softmax use a 4-way unrolled stride loop that's also parameterizable
# via the same mechanism.
#
# Index arithmetic: first element `i = (blockIdx.x * blockDim.x +
# threadIdx.x) * tile_n`. For tile_n=4 and dims multiple of 1024,
# i is always valid and 16-byte aligned.
# ─────────────────────────────────────────────────────────────────────────────

# Per-op configurable tile size (`_vec_loads`, `_vec_stores`, `_unary_fast`,
# `_unary_scalar_fast`, `_binary_fast`, `_vec_elementwise`, and `_bitwise_fast`
# are imported from `._ptx_emit`). Each op registers with `tile_n` elements per
# thread (`block=256, grid=n/(256*tile_n)`).


# ─── Higher-level abstractions ───────────────────────────────────────────────
#
# The bodies passed to `_unary_fast` / `_binary_fast` are scalar C+PTX
# snippets that see `xk` / `ak`/`bk` and write `rk`. The vec load + unroll +
# vec store is never repeated. These thin helpers on top cover the two
# most common patterns:
#
#   * `_unary_instr(name, "abs.f32")`                    — 1 PTX instruction,
#                                                          rk = instr(xk)
#   * `_binary_instr(name, "add.rn.f32")`                — rk = instr(ak, bk)
#   * `_unary_libdevice(name, "sinf")`                   — rk = libfn(xk)
#   * `_binary_libdevice(name, "atan2f")`                — rk = libfn(ak, bk)
#   * `_unary_fast_manual(name, body)` / _unary_fast     — full control
#
# Every helper uses the same vectorized wrapper under the hood.
# ─────────────────────────────────────────────────────────────────────────────

def _unary_instr(name, instr):
    """Register `name` with a single-PTX-instruction body `rk = instr(xk)`."""
    _fast_reg(name, _unary_fast(
        f'asm("{instr} %0, %1;" : "=f"(rk) : "f"(xk));'
    ))


def _binary_instr(name, instr):
    """`rk = instr(ak, bk)` — e.g. `add.rn.f32`, `max.NaN.f32`."""
    _fast_reg(name, _binary_fast(
        f'asm("{instr} %0, %1, %2;" : "=f"(rk) : "f"(ak), "f"(bk));'
    ))


def _unary_libdevice(name, fn):
    """Single libdevice call: `rk = fn(xk)`."""
    _fast_reg(name, _unary_fast(f'rk = {fn}(xk);'))


def _binary_libdevice(name, fn):
    _fast_reg(name, _binary_fast(f'rk = {fn}(ak, bk);'))


def _unary_cvt(name, mode):
    """`cvt.MODE.f32.f32 rk, xk` — rounding conversions: rpi/rmi/rni/rzi."""
    _fast_reg(name, _unary_fast(
        f'asm("cvt.{mode}.f32.f32 %0, %1;" : "=f"(rk) : "f"(xk));'
    ))


def _unary_approx(name, ptx_op):
    """`{ptx_op} rk, xk` — single-operand approx: ex2.approx / lg2.approx / ..."""
    _fast_reg(name, _unary_fast(
        f'asm("{ptx_op} %0, %1;" : "=f"(rk) : "f"(xk));'
    ))


# (`_vec_elementwise` and `_bitwise_fast` are imported from `._ptx_emit`.)


# ═════════════════════════════════════════════════════════════════════════════
#  Unary elementwise — Tier 2/3 (approximate transcendentals, 128-bit vec)
# ═════════════════════════════════════════════════════════════════════════════

# relu: max.f32 (non-NaN-prop is OK for Tier 2/3 relu since fuzz_atol covers
# finite ops; NaN → max(NaN,0)=0 differs from aten NaN→NaN but falls within
# the relaxed tolerance model for this tier).
# Actually keep NaN-prop to avoid surprising mask mismatches. Tier 2/3 is
# "aggressive on finite accuracy, not on special-value semantics".
_fast_reg("relu", _unary_fast(
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.lt.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f00000000, %1, p;\\n"\n'
    '    "}" : "=f"(rk) : "f"(xk));'
))

# gelu: tanh-based approximation. aten gelu (exact variant) uses erf which
# is libdevice-exact; we accept a larger atol. For the tanh approximation:
#   gelu(x) ≈ 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
# PyTorch's default gelu is 'none' (erf variant), so we just stay with
# erff + PTX arithmetic for correctness — the main win is vectorization.
_fast_reg("gelu", _unary_fast(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3F3504F3;" : "=f"(t) : "f"(xk));\n'
    'float e = erff(t);\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(e));\n'
    'asm("mul.f32 %0, %1, 0f3F000000;" : "=f"(t) : "f"(t));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(rk) : "f"(xk), "f"(t));'
))

# silu = x * sigmoid(x) via approx exp + rcp
_fast_reg("silu", _unary_fast(
    'float t, e, d;\n'
    'asm("neg.f32 %0, %1;" : "=f"(t) : "f"(xk));\n'
    'asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(t));\n'  # -x * log2(e)
    'asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));\n'        # exp(-x)
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));\n'   # 1+exp(-x)
    'asm("rcp.approx.f32 %0, %1;" : "=f"(d) : "f"(d));\n'        # sigmoid(x)
    'asm("mul.f32 %0, %1, %2;" : "=f"(rk) : "f"(xk), "f"(d));'
))

# sigmoid
_fast_reg("sigmoid", _unary_fast(
    'float t;\n'
    'asm("neg.f32 %0, %1;" : "=f"(t) : "f"(xk));\n'
    'asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(t));\n'
    'asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(t));\n'
    'asm("rcp.approx.f32 %0, %1;" : "=f"(rk) : "f"(t));'
))

_unary_approx("tanh",  "tanh.approx.f32")
_unary_instr("abs",    "abs.f32")
_unary_instr("neg",    "neg.f32")

# exp = 2^(x * log2(e))
_fast_reg("exp", _unary_fast(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(xk));\n'
    'asm("ex2.approx.f32 %0, %1;" : "=f"(rk) : "f"(t));'
))

# log = log2(x) * ln(2)
_fast_reg("log", _unary_fast(
    'float t;\n'
    'asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(xk));\n'
    'asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(rk) : "f"(t));'
))

_unary_approx("sqrt", "sqrt.approx.f32")
_unary_approx("rsqrt", "rsqrt.approx.f32")
# sin/cos: sin.approx.f32 / cos.approx.f32 are only accurate for |x| < 48039.
# SPECIAL values include 1e7, so we'd fail the adversarial pass. Use
# libdevice sinf/cosf (which does range reduction internally).
_unary_libdevice("sin", "sinf")
_unary_libdevice("cos", "cosf")

_unary_cvt("ceil",  "rpi")
_unary_cvt("floor", "rmi")
_unary_cvt("round", "rni")
_unary_cvt("trunc", "rzi")

_fast_reg("sign", _unary_fast(
    'float t;\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.gt.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(t) : "f"(xk));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.lt.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, 0fBF800000, %2, p;\\n"\n'
    '    "}" : "=f"(rk) : "f"(xk), "f"(t));'
))
_fast_reg("sgn", OPS_FAST["sign"]["kernel"][0])

# reciprocal: aggressive rcp.approx
_unary_approx("reciprocal", "rcp.approx.f32")

# erf / exp2: libdevice / single approx
_unary_libdevice("erf", "erff")
_unary_approx("exp2", "ex2.approx.f32")
_fast_reg("expm1", _unary_fast(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(xk));\n'
    'asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));\n'
    'asm("add.f32 %0, %1, 0fBF800000;" : "=f"(rk) : "f"(t));'
))
_unary_approx("log2", "lg2.approx.f32")
_fast_reg("log10", _unary_fast(
    'float t;\n'
    'asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(xk));\n'
    'asm("mul.f32 %0, %1, 0f3E9A209B;" : "=f"(rk) : "f"(t));'   # * log10(2)
))
_fast_reg("log1p", _unary_fast(
    'float t;\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(xk));\n'
    'asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));\n'
    'asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(rk) : "f"(t));'
))

# Transcendentals that have no useful PTX-native form — all libdevice.
for _n, _fn in [
    ("tan", "tanf"),
    ("asin", "asinf"), ("acos", "acosf"), ("atan", "atanf"),
    ("sinh", "sinhf"), ("cosh", "coshf"),
    ("asinh", "asinhf"), ("acosh", "acoshf"), ("atanh", "atanhf"),
    ("erfc", "erfcf"),
]:
    _unary_libdevice(_n, _fn)

_fast_reg("frac", _unary_fast(
    'float t;\n'
    'asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(t) : "f"(xk));\n'
    'asm("sub.f32 %0, %1, %2;" : "=f"(rk) : "f"(xk), "f"(t));'
))

# relu6 = clamp(x, 0, 6): max.NaN + min.NaN (NaN still propagates)
_fast_reg("relu6", _unary_fast(
    'asm("max.NaN.f32 %0, %1, 0f00000000;" : "=f"(rk) : "f"(xk));\n'
    'asm("min.NaN.f32 %0, %0, 0f40C00000;" : "+f"(rk));'
))

# hardswish: fused fma paths where possible
_fast_reg("hardswish", _unary_fast(
    'float t;\n'
    'asm("add.f32 %0, %1, 0f40400000;" : "=f"(t) : "f"(xk));\n'
    'asm("max.NaN.f32 %0, %0, 0f00000000;" : "+f"(t));\n'
    'asm("min.NaN.f32 %0, %0, 0f40C00000;" : "+f"(t));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(xk), "f"(t));\n'
    'asm("mul.f32 %0, %1, 0f3E2AAAAB;" : "=f"(rk) : "f"(t));'
))

# hardsigmoid: fma for x/6 + 0.5 in a single rounding
_fast_reg("hardsigmoid", _unary_fast(
    'float t;\n'
    'asm("fma.rn.f32 %0, %1, 0f3E2AAAAB, 0f3F000000;" : "=f"(t) : "f"(xk));\n'
    'asm("max.NaN.f32 %0, %0, 0f00000000;" : "+f"(t));\n'
    'asm("min.NaN.f32 %0, %1, 0f3F800000;" : "=f"(rk) : "f"(t));'
))

_fast_reg("hardtanh", _unary_fast(
    'asm("max.NaN.f32 %0, %1, 0fBF800000;" : "=f"(rk) : "f"(xk));\n'
    'asm("min.NaN.f32 %0, %0, 0f3F800000;" : "+f"(rk));'
))

# softplus = log(1 + exp(x)) with x>20 guard. Use ex2.approx / lg2.approx.
_fast_reg("softplus", _unary_fast(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(xk));\n'
    'asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(t));\n'
    'asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));\n'
    'asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(t) : "f"(t));\n'
    'rk = (xk > 20.0f) ? xk : t;'
))

# mish = x * tanh(softplus(x)) — approx softplus + tanh.approx
_fast_reg("mish", _unary_fast(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(xk));\n'
    'asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(t));\n'
    'asm("lg2.approx.f32 %0, %1;" : "=f"(t) : "f"(t));\n'
    'asm("mul.f32 %0, %1, 0f3F317218;" : "=f"(t) : "f"(t));\n'
    'asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(t));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(rk) : "f"(xk), "f"(t));'
))

_fast_reg("elu", _unary_fast(
    'float t, e;\n'
    'asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(xk));\n'
    'asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));\n'
    'asm("add.f32 %0, %1, 0fBF800000;" : "=f"(t) : "f"(e));\n'
    'rk = (xk > 0.0f) ? xk : t;'
))

_fast_reg("leaky_relu", _unary_fast(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3C23D70A;" : "=f"(t) : "f"(xk));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.gt.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, %1, %2, p;\\n"\n'
    '    "}" : "=f"(rk) : "f"(xk), "f"(t));'
))

# log_sigmoid: the ex2.approx + lg2.approx chain poisons large x (saturates
# to inf then log→inf then negate → wrong mask). Use the libdevice chain.
_fast_reg("log_sigmoid", _unary_fast(
    'float e, t;\n'
    'if (xk < 0.0f) {\n'
    '    e = expf(xk);\n'
    '    asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(e));\n'
    '    t = logf(t);\n'
    '    asm("sub.f32 %0, %1, %2;" : "=f"(rk) : "f"(xk), "f"(t));\n'
    '} else {\n'
    '    float nx;\n'
    '    asm("neg.f32 %0, %1;" : "=f"(nx) : "f"(xk));\n'
    '    e = expf(nx);\n'
    '    asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(e));\n'
    '    t = logf(t);\n'
    '    asm("neg.f32 %0, %1;" : "=f"(rk) : "f"(t));\n'
    '}'
))

_fast_reg("logical_not", _unary_fast(
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.eq.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(rk) : "f"(xk));'
))
_fast_reg("bitwise_not", OPS_FAST["logical_not"]["kernel"][0])

# ─── int32 vec binary for bitwise_and/or/xor (`_bitwise_fast` via ._ptx_emit) ─
_fast_reg("bitwise_and", _bitwise_fast("and"))
_fast_reg("bitwise_or",  _bitwise_fast("or"))
_fast_reg("bitwise_xor", _bitwise_fast("xor"))

_fast_reg("isnan", _unary_fast(
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.nan.f32 p, %1, %1;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(rk) : "f"(xk));'
))

_fast_reg("isinf", _unary_fast(
    'float t;\n'
    'asm("abs.f32 %0, %1;" : "=f"(t) : "f"(xk));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.eq.f32 p, %1, 0f7F800000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(rk) : "f"(t));'
))

_fast_reg("isfinite", _unary_fast(
    'float t;\n'
    'asm("abs.f32 %0, %1;" : "=f"(t) : "f"(xk));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.lt.f32 p, %1, 0f7F800000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(rk) : "f"(t));'
))

_fast_reg("_to_copy", _unary_fast('rk = xk;'))


# ═════════════════════════════════════════════════════════════════════════════
#  Binary elementwise — Tier 2/3
# ═════════════════════════════════════════════════════════════════════════════

# add/sub carry aten's `alpha` scalar (out = a ± alpha*b; the base plan
# passes it right before n) — a single fma keeps the vec wrapper and
# matches the base kernel's fmad contraction. Exact alpha negation for sub.
_fast_reg("add", _binary_fast(
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rk) : "f"(alpha), "f"(bk), "f"(ak));',
    scalars="float alpha, "))
_fast_reg("sub", _binary_fast(
    'float na;\n'
    'asm("neg.f32 %0, %1;" : "=f"(na) : "f"(alpha));\n'
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rk) : "f"(na), "f"(bk), "f"(ak));',
    scalars="float alpha, "))
_binary_instr("mul", "mul.rn.f32")
# div: exact div.rn — it carries aten's rounding_mode (0=none, 1=trunc,
# 2=floor) whose trunc/floor results must land on exact integers, and
# rcp.approx flushes denormal divisors to inf (NaN vs aten's ±inf).
_fast_reg("div", _DIV_FLOOR_HELPER + _binary_fast(
    'float q;\n'
    'asm("div.rn.f32 %0, %1, %2;" : "=f"(q) : "f"(ak), "f"(bk));\n'
    'rk = mode == 1u ? truncf(q) : mode == 2u ? _aten_floor_div(ak, bk) : q;',
    scalars="unsigned int mode, "))

_binary_instr("maximum", "max.NaN.f32")
_binary_instr("minimum", "min.NaN.f32")

for _n, _cc in [("eq","eq"),("ne","neu"),("gt","gt"),("lt","lt"),("ge","ge"),("le","le")]:
    _binary_instr(_n, f"set.{_cc}.f32.f32")

_binary_libdevice("atan2", "atan2f")
_binary_libdevice("fmod",  "fmodf")
# pow = ex2(b * lg2(a)) — assumes a > 0 (matches registry's _pair_pos_b input)
_fast_reg("pow", _binary_fast(
    'rk = powf(ak, bk);'
))
_binary_libdevice("hypot", "hypotf")
_fast_reg("copysign", _binary_fast('asm("copysign.f32 %0, %2, %1;" : "=f"(rk) : "f"(ak), "f"(bk));'))

_fast_reg("logical_and", _binary_fast(
    'float ba, bb;\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(ba) : "f"(ak));\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(bb) : "f"(bk));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(rk) : "f"(ba), "f"(bb));'
))
_fast_reg("logical_or", _binary_fast(
    'float ba, bb, s;\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(ba) : "f"(ak));\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(bb) : "f"(bk));\n'
    'asm("add.f32 %0, %1, %2;" : "=f"(s) : "f"(ba), "f"(bb));\n'
    'asm("set.ne.f32.f32 %0, %1, 0f00000000;" : "=f"(rk) : "f"(s));'
))
_fast_reg("logical_xor", _binary_fast(
    'float ba, bb;\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(ba) : "f"(ak));\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(bb) : "f"(bk));\n'
    'asm("set.ne.f32.f32 %0, %1, %2;" : "=f"(rk) : "f"(ba), "f"(bb));'
))


# ═════════════════════════════════════════════════════════════════════════════
#  Scalar elementwise
# ═════════════════════════════════════════════════════════════════════════════

# Scalar-vs-tensor: consume the scalar from the launch plan so submit_plan
# payloads stay shape/problem-agnostic instead of relying on baked constants.
# add/sub_scalar carry aten's `alpha` (out = x ± alpha*scalar); div_scalar
# carries the rounding mode — same contracts as the Tier-1 overrides.
_fast_reg("add_scalar", _unary_scalar_fast(
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rk) : "f"(alpha), "f"(s), "f"(xk));',
    scalars="float alpha, "))
_fast_reg("sub_scalar", _unary_scalar_fast(
    'float na;\n'
    'asm("neg.f32 %0, %1;" : "=f"(na) : "f"(alpha));\n'
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(rk) : "f"(na), "f"(s), "f"(xk));',
    scalars="float alpha, "))
_fast_reg("mul_scalar", _unary_scalar_fast('asm("mul.rn.f32 %0, %1, %2;" : "=f"(rk) : "f"(xk), "f"(s));'))
_fast_reg("div_scalar", _DIV_FLOOR_HELPER + _unary_scalar_fast(
    'float q;\n'
    'asm("div.rn.f32 %0, %1, %2;" : "=f"(q) : "f"(xk), "f"(s));\n'
    'rk = mode == 1u ? truncf(q) : mode == 2u ? _aten_floor_div(xk, s) : q;',
    scalars="unsigned int mode, "))

for _n, _cc in [("eq_scalar","eq"),("gt_scalar","gt"),("ge_scalar","ge"),
                ("le_scalar","le"),("lt_scalar","lt"),("ne_scalar","neu")]:
    _fast_reg(_n, _unary_scalar_fast(
        f'asm("set.{_cc}.f32.f32 %0, %1, %2;" : "=f"(rk) : "f"(xk), "f"(s));'
    ))

_fast_reg("fmod_scalar", _unary_scalar_fast('rk = fmodf(xk, s);'))
_fast_reg("pow_tensor_scalar", _unary_scalar_fast('rk = powf(xk, s);'))
_fast_reg("remainder_scalar", _unary_scalar_fast(
    'float t = fmodf(xk, s);\n'
    'rk = (t != 0.0f && ((t < 0.0f) != (s < 0.0f))) ? t + s : t;'
))


# ═════════════════════════════════════════════════════════════════════════════
#  Gradient / backward ops
# ═════════════════════════════════════════════════════════════════════════════

_fast_reg("threshold_backward", _binary_fast(
    'asm("{ .reg .pred pg; .reg .pred pn; .reg .pred pr;\\n\\t"\n'
    '    "  setp.gt.f32 pg, %2, 0f00000000;\\n\\t"\n'
    '    "  setp.nan.f32 pn, %2, %2;\\n\\t"\n'
    '    "  or.pred pr, pg, pn;\\n\\t"\n'
    '    "  selp.f32 %0, %1, 0f00000000, pr;\\n"\n'
    '    "}" : "=f"(rk) : "f"(ak), "f"(bk));'
))

_fast_reg("sigmoid_backward", _binary_fast(
    'float oms, t;\n'
    'asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(oms) : "f"(bk));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(bk), "f"(oms));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(rk) : "f"(ak), "f"(t));'
))

_fast_reg("tanh_backward", _binary_fast(
    'float b2, t;\n'
    'asm("mul.f32 %0, %1, %1;" : "=f"(b2) : "f"(bk));\n'
    'asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(t) : "f"(b2));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(rk) : "f"(ak), "f"(t));'
))

_fast_reg("leaky_relu_backward", _binary_fast(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3C23D70A;" : "=f"(t) : "f"(ak));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.gt.f32 p, %3, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, %1, %2, p;\\n"\n'
    '    "}" : "=f"(rk) : "f"(ak), "f"(t), "f"(bk));'
))

_fast_reg("hardtanh_backward", _binary_fast(
    'asm("{ .reg .pred plo; .reg .pred phi; .reg .pred pout;\\n\\t"\n'
    '    "  setp.le.f32 plo, %2, 0fBF800000;\\n\\t"\n'
    '    "  setp.ge.f32 phi, %2, 0f3F800000;\\n\\t"\n'
    '    "  or.pred pout, plo, phi;\\n\\t"\n'
    '    "  selp.f32 %0, 0f00000000, %1, pout;\\n"\n'
    '    "}" : "=f"(rk) : "f"(ak), "f"(bk));'
))

# silu_backward / gelu_backward are registered via the vec `_binary_fast`
# path below. Not duplicated here.


# ═════════════════════════════════════════════════════════════════════════════
#  Custom-dispatch elementwise ops (128-bit vec via _vec_elementwise)
#
#  These ops take extra scalar parameters (lo/hi/value/scale/...) that the
#  dispatch plumbs into the kernel. Each kernel still does N-input vec load,
#  4-unroll, 1-output vec store — the `_vec_elementwise` helper factors out
#  the vec boilerplate.
# ═════════════════════════════════════════════════════════════════════════════

_fast_reg("remainder", _vec_elementwise(
    'const float *in0, const float *in1, float *out0, unsigned int n',
    ['in0', 'in1'], ['out0'],
    'float rem = fmodf(in0k, in1k);\n'
    'if (rem != 0.0f && ((rem < 0.0f) != (in1k < 0.0f))) {\n'
    '    float fx; asm("add.f32 %0, %1, %2;" : "=f"(fx) : "f"(rem), "f"(in1k));\n'
    '    rem = fx;\n'
    '}\n'
    'out0k = rem;'
))

_fast_reg_from_ptx("where")

_fast_reg("clamp", _vec_elementwise(
    'const float *in0, float *out0, float lo, float hi, unsigned int n',
    ['in0'], ['out0'],
    'asm("max.NaN.f32 %0, %1, %2;" : "=f"(out0k) : "f"(in0k), "f"(lo));\n'
    'asm("min.NaN.f32 %0, %0, %1;" : "+f"(out0k) : "f"(hi));'
))

_fast_reg_from_ptx("masked_fill")

_fast_reg("lerp", _vec_elementwise(
    'const float *a, const float *b, const float *w, float *out, unsigned int n',
    ['a', 'b', 'w'], ['out'],
    # Two-formula PyTorch lerp: |w|<0.5 → fma(w, b-a, a), else fma(-(1-w), b-a, b)
    'float d, wabs, r1, r2;\n'
    'asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(bk), "f"(ak));\n'
    'asm("abs.f32 %0, %1;" : "=f"(wabs) : "f"(wk));\n'
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r1) : "f"(wk), "f"(d), "f"(ak));\n'
    'float omw, nomw;\n'
    'asm("sub.rn.f32 %0, 0f3F800000, %1;" : "=f"(omw) : "f"(wk));\n'
    'asm("neg.f32 %0, %1;" : "=f"(nomw) : "f"(omw));\n'
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r2) : "f"(nomw), "f"(d), "f"(bk));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.lt.f32 p, %1, 0f3F000000;\\n\\t"\n'
    '    "  selp.f32 %0, %2, %3, p;\\n"\n'
    '    "}" : "=f"(outk) : "f"(wabs), "f"(r1), "f"(r2));'
))

_fast_reg("addcmul", _vec_elementwise(
    'const float *inp, const float *t1, const float *t2, float *out, float value, unsigned int n',
    ['inp', 't1', 't2'], ['out'],
    'float prod, sc;\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(prod) : "f"(t1k), "f"(t2k));\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(sc) : "f"(value), "f"(prod));\n'
    'asm("add.rn.f32 %0, %1, %2;" : "=f"(outk) : "f"(inpk), "f"(sc));'
))

# addcdiv: exact div.rn — rcp.approx flushes denormal divisors to inf,
# turning aten's ±inf results into NaN (0*inf) in the fma chain.
_fast_reg("addcdiv", _vec_elementwise(
    'const float *inp, const float *t1, const float *t2, float *out, float value, unsigned int n',
    ['inp', 't1', 't2'], ['out'],
    'float quot, sc;\n'
    'asm("div.rn.f32 %0, %1, %2;" : "=f"(quot) : "f"(t1k), "f"(t2k));\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(sc) : "f"(value), "f"(quot));\n'
    'asm("add.rn.f32 %0, %1, %2;" : "=f"(outk) : "f"(inpk), "f"(sc));'
))

_fast_reg("nan_to_num", _vec_elementwise(
    'const float *in0, float *out0, float nan_val, float posinf_val, float neginf_val, unsigned int n',
    ['in0'], ['out0'],
    'if (in0k != in0k) out0k = nan_val;\n'
    'else if (in0k == (1.0f/0.0f)) out0k = posinf_val;\n'
    'else if (in0k == (-1.0f/0.0f)) out0k = neginf_val;\n'
    'else out0k = in0k;'
))

_fast_reg_from_ptx("native_dropout")

_fast_reg_from_ptx("native_dropout_backward")

_fast_reg("mse_loss_backward", _vec_elementwise(
    'const float *input, const float *target, float *grad_input, float scale, unsigned int n',
    ['input', 'target'], ['grad_input'],
    'float d;\n'
    'asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(inputk), "f"(targetk));\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(grad_inputk) : "f"(scale), "f"(d));'
))


# ═════════════════════════════════════════════════════════════════════════════
#  Heavy multi-D kernels — Tier 2/3
# ═════════════════════════════════════════════════════════════════════════════
#
# Contract for heavy kernels (reductions / matmul / softmax / norms / ...):
#   * Inner contiguous loops use 128-bit `ld.global.v4.f32` vec loads, 4
#     elements per iteration.
#   * Inner dim (cols / K / HW / ...) is a multiple of 32 → multiple of 4
#     for vec-load alignment.
#   * Bounds checks **kept** on outer indices (row, batch) so grid/block
#     do not need to match dims exactly.
#   * Tree reductions over `blockDim.x` shared-memory slots remain f32
#     pairwise — aggressive variants could warp-shuffle-reduce but the
#     shared-mem tree is simpler and already correct.
# ─────────────────────────────────────────────────────────────────────────────

# ─── Fast-registry warp reduction macros ──────────────────────────────────
# Shared with the bf16_safe registry in spirit but kept here to avoid
# cross-file imports. The fast registry keeps block=(256,), so each row
# is processed by 8 warps. Intra-warp reduce via shfl.sync.bfly.b32;
# inter-warp combine via a tiny 8-float shared array (8 × 4 = 32 bytes,
# well under the bf16_safe 128-byte budget). Avoid f32 redux.sync here:
# ptxas rejects redux.sync.*.f32 for sm_100/B200.

_FAST_REDUCE_MACROS = load_kernel("fast", "reduce_macros")


def _vec_row_reduce(init, acc_instr, warp_red, final_expr="warp_acc[0]"):
    """Block-per-row vec reduction, dynamic block size.

    Each block owns one row. Inside the block, `blockDim.x / 32` warps
    collaborate: phase 1 stride-loads via 128-bit vec, phase 2 runs an
    intra-warp reduction, phase 3 lets warp 0 combine the partials from
    the other warps. The block size (and thus the number of warps per
    row) is chosen by the launch config at dispatch time — we don't
    hardcode it. Max is 8 warps (256 threads) set by the shared array;
    min is 1 warp (32 threads) for narrow rows.

    Shared memory: one f32 per warp, up to 8 × 4 = 32 bytes total.

    `init`       – C statement that initialises the per-thread accumulator
                   `v` to the op's identity. Used twice: once per thread
                   at the start, and once per inactive lane in the
                   inter-warp combine.
    `acc_instr`  – PTX instruction(s) folding 4 loaded floats `x0..x3` into `v`.
    `warp_red`   – one of `WARP_RED_SUM/MAX/MIN/PROD`.
    `final_expr` – final C expression for the row output (default `warp_acc[0]`).
    """
    narrow_final_expr = final_expr.replace("warp_acc[0]", "v")
    return _FAST_REDUCE_MACROS + f'''
extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {{
    __shared__ float warp_acc[8];   // one partial per warp (max 8 warps / block)
    unsigned int tid = threadIdx.x;
    if (cols <= 512 || (cols <= 1024 && rows >= 8192)) {{
        // Narrow rows: pack one independent row per warp. This avoids
        // launching a full CTA per tiny row and substantially improves
        // block-scheduler efficiency for tall-thin reductions.
        unsigned int lane = tid & 31, warp = tid >> 5;
        unsigned int warps_per_block = blockDim.x >> 5;
        unsigned int row = blockIdx.x * warps_per_block + warp;
        if (row >= rows) return;
        const float *ri = input + row * cols;
        float v;
        {init}
        for (unsigned int j = lane * 4; j < cols; j += 32 * 4) {{
            float x0, x1, x2, x3;
            asm volatile("ld.global.v4.f32 {{%0,%1,%2,%3}}, [%4];"
                         : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3)
                         : "l"(ri + j));
            {acc_instr}
        }}
        {warp_red}(v);
        if (lane == 0) output[row] = {narrow_final_expr};
        return;
    }}

    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float v;
    {init}
    // Each thread strides by blockDim.x × 4 through the row. `cols` is
    // guaranteed a multiple of 32 (Tier 1 alignment).
    for (unsigned int j = tid * 4; j < cols; j += blockDim.x * 4) {{
        float x0, x1, x2, x3;
        asm volatile("ld.global.v4.f32 {{%0,%1,%2,%3}}, [%4];"
                     : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3)
                     : "l"(ri + j));
        {acc_instr}
    }}
    // Intra-warp reduce → lane 0 of each warp holds the partial.
    {warp_red}(v);
    unsigned int lane = tid & 31, warp = tid >> 5;
    unsigned int num_warps = blockDim.x >> 5;
    if (num_warps > 1) {{
        // Multi-warp block: write each partial to shared and have warp 0
        // fold them together. Inactive lanes in warp 0 re-run `init` so
        // the identity doesn't poison the reduction.
        if (lane == 0) warp_acc[warp] = v;
        __syncthreads();
        if (warp == 0) {{
            {init}
            if (lane < num_warps) v = warp_acc[lane];
            {warp_red}(v);
            if (lane == 0) warp_acc[0] = v;
        }}
        __syncthreads();
    }} else {{
        // Single-warp block: skip shared memory entirely, write from lane 0.
        if (lane == 0) warp_acc[0] = v;
        __syncthreads();   // for the tid==0 reader below (only lane 0 is active)
    }}
    if (tid == 0) output[row] = {final_expr};
}}'''


# Pick the block size based on `cols`. Narrow rows pack eight independent
# rows into one 256-thread block (one warp per row). Wider rows dedicate one
# block to one row and use enough warps to expose memory parallelism.
def _fast_row_block(dims):
    rows = dims.get("d0", 1)
    cols = dims.get("d1", dims.get("n", 1024))
    if cols <= 512 or (cols <= 1024 and rows >= 8192): return (256,)
    return (256,)


def _fast_row_grid(dims):
    rows = dims.get("d0", 1)
    cols = dims.get("d1", dims.get("n", 1024))
    if cols <= 512 or (cols <= 1024 and rows >= 8192):
        return ((rows + 7) // 8,)
    return (rows,)


# Generate per-op acc_instr folding 4 elements into v with a given opcode.
def _fold4(op):
    return ''.join(f'asm("{op} %0, %0, %1;" : "+f"(v) : "f"(x{k}));' for k in range(4))

_fast_reg("sum", _vec_row_reduce(
    init='v = 0.0f;', acc_instr=_fold4("add.rn.f32"), warp_red='WARP_RED_SUM'), block=_fast_row_block, grid=_fast_row_grid)

_fast_reg("mean", _vec_row_reduce(
    init='v = 0.0f;', acc_instr=_fold4("add.rn.f32"), warp_red='WARP_RED_SUM',
    final_expr='warp_acc[0] / (float)cols'), block=_fast_row_block, grid=_fast_row_grid)

_fast_reg("amax", _vec_row_reduce(
    init='asm("mov.b32 %0, 0xff800000;" : "=f"(v));',
    acc_instr=_fold4("max.NaN.f32"), warp_red='WARP_RED_MAX'), block=_fast_row_block, grid=_fast_row_grid)

_fast_reg("amin", _vec_row_reduce(
    init='asm("mov.b32 %0, 0x7f800000;" : "=f"(v));',
    acc_instr=_fold4("min.NaN.f32"), warp_red='WARP_RED_MIN'), block=_fast_row_block, grid=_fast_row_grid)

_fast_reg("prod", _vec_row_reduce(
    init='v = 1.0f;', acc_instr=_fold4("mul.rn.f32"), warp_red='WARP_RED_PROD'), block=_fast_row_block, grid=_fast_row_grid)

# Override the static `block=(256,)` inherited from OPS with our
# dynamic picker. Grid stays block-per-row (1D), so grid = (rows,)
# regardless of block size.



# ═════════════════════════════════════════════════════════════════════════════
#  Softmax / log_softmax / layer_norm — register-resident row ops (1R + 1W)
# ═════════════════════════════════════════════════════════════════════════════
#
# The row is loaded into per-thread local-register arrays `reg[ELEMS]` and
# kept there across the max/sum reductions and the normalize phase, so the
# row is read from DRAM exactly once and written exactly once. Shared
# memory is used only for the per-warp partials in the cross-warp combine
# (≤ 32 bytes per block), not for the row data itself.
#
# Launch contract (register-resident):
#   block = (cols / ELEMS,)    — must be a multiple of 32 and ≤ 1024
#   grid  = (rows,)            — one block per row
#   ELEMS = 32                 — per-thread register tile; each thread
#                                holds 32 f32 elements (≤ ~40 regs once
#                                temporaries are accounted for, well
#                                within H100's 255-reg-per-thread limit).
#
# Cols range supported: 1024 ≤ cols ≤ 32768 (aligned to 1024 by post-pass).

_MAX_ELEMS_SMX = 32

def _softmax_block(dims):
    # Pick the smallest warp-aligned block such that `cols / block ≤ MAX_ELEMS`,
    # capped at 1024 threads. Works for any `cols` that is a multiple of 32
    # (so the strided-load pattern divides evenly).
    cols = dims.get("d1", 0)
    min_block = (cols + _MAX_ELEMS_SMX - 1) // _MAX_ELEMS_SMX
    block = max(32, ((min_block + 31) // 32) * 32)
    return (min(block, 1024),)


_SOFTMAX_FAST = (_FAST_REDUCE_MACROS + f"\n#define MAX_ELEMS {_MAX_ELEMS_SMX}\n"
                 + load_kernel("fast", "softmax"))
_fast_reg("_softmax", _SOFTMAX_FAST, block=_softmax_block)


_LOG_SOFTMAX_FAST = (_FAST_REDUCE_MACROS + f"\n#define MAX_ELEMS {_MAX_ELEMS_SMX}\n"
                     + load_kernel("fast", "log_softmax"))
_fast_reg("_log_softmax", _LOG_SOFTMAX_FAST, block=_softmax_block)



# ═════════════════════════════════════════════════════════════════════════════
#  Matmul family — vec-load inner K loop (4 FMAs per vec load of A and B)
#
#  Contract: these kernels require K % 4 == 0 (and N % 4 == 0 for the 2D
#  tiled ones) — the inner K loop steps by 4 with no tail handling and the
#  v4 loads need 16-byte-aligned row starts. That is NOT a shape guarantee
#  (`perf_multiple_of` is perf-only; dim specs allow min=1), so `_route_v4`
#  below when-gates every kernel-0 step on the alignment predicate and
#  routes the complement to the exact base kernel sibling. Outer (row,
#  col, batch) indices retain bounds checks.
# ═════════════════════════════════════════════════════════════════════════════

# ─── Matmul tile configuration ───────────────────────────────────────────────
#
# Each thread computes a `MM_TILE_M × MM_TILE_N` tile of output. For every
# K-step it loads `MM_TILE_K` contiguous A elements per row (via vec load
# when K_STEP=4) and `MM_TILE_K × MM_TILE_N` B elements shared across the
# tile rows. The inner compute is `MM_TILE_M * MM_TILE_N * MM_TILE_K` FMAs
# per K-step.
#
# Defaults: 4×4 per thread, K-step 4. That matches 128-bit vec loads on A
# and is the natural building block that extends to 128×128 per threadgroup
# once we move to warp-MMA / `wgmma.mma_async.sync`. The constants can be
# tuned per op (e.g. 2×8 for fat-K shapes, 8×8 once shared-memory staging
# is added).
#
# Grid/block layout below: block=(BX, BY), grid=(ceil(N / (BX*MM_TILE_N)),
# ceil(M / (BY*MM_TILE_M)), batch?). With the registry's BX=BY=16 and
# MM_TILE_M=MM_TILE_N=4, a block covers 64×64 output elements.

MM_TILE_M = 4       # output rows per thread
MM_TILE_N = 4       # output cols per thread
MM_TILE_K = 4       # K-step (128-bit A vec load)


# ─── Unified mm-like kernel template ─────────────────────────────────────────
#
# mm, bmm, addmm, baddbmm are all the same 4×4-per-thread GEMM tile kernel
# with slight differences:
#   - mm      : no batch, no bias, no self term
#   - bmm     : per-batch offset on A/B/C base pointers
#   - addmm   : no batch, initialize acc from a broadcast bias row
#   - baddbmm : per-batch + per-element add from a `self` tile after the
#               K loop (before storing).
#
# `_emit_mm_like(...)` takes the per-op specialization points as string
# fragments and returns the complete kernel source. Linear is still its
# own kernel because W is row-major by OUTPUT col (`W[col, :]` contiguous)
# whereas mm's B is row-major by K.

_MM_PREAMBLE = f'''#define MM_TILE_M {MM_TILE_M}
#define MM_TILE_N {MM_TILE_N}
#define MM_TILE_K {MM_TILE_K}
'''


def _emit_mm_like(*, sig, a_base, b_base, out_base,
                  init_acc='float acc[MM_TILE_M][MM_TILE_N] = {};',
                  extra_guard='', post_compute=''):
    """Generate one of the mm-family kernels.

    `sig`          — full parameter list for `extern "C" void k(...)`.
    `a_base`       — C expression for the A base pointer (e.g. `A`,
                     `A + b * M * K`).
    `b_base`       — same for B.
    `out_base`     — same for the output pointer.
    `init_acc`     — C fragment that declares and initializes
                     `float acc[MM_TILE_M][MM_TILE_N]`. Default zeroes.
                     addmm overrides to seed from bias.
    `extra_guard`  — extra early-return guard before the K loop (e.g.
                     `if (b >= batch) return;` for bmm).
    `post_compute` — C fragment that runs AFTER the K loop but BEFORE
                     writing acc back to memory. baddbmm uses this to add
                     `self[row0+r, col0+c]` into each acc element.
    """
    return _MM_PREAMBLE + 'extern "C" __global__ void k(' + sig + ''') {
    ''' + extra_guard + '''
    unsigned int row0 = (blockIdx.y * blockDim.y + threadIdx.y) * MM_TILE_M;
    unsigned int col0 = (blockIdx.x * blockDim.x + threadIdx.x) * MM_TILE_N;
    if (row0 >= M || col0 >= N) return;
    const float *Abase = ''' + a_base + ''';
    const float *Bbase = ''' + b_base + ''';
    float *Cbase = ''' + out_base + ''';
    ''' + init_acc + '''
    for (unsigned int kk = 0; kk < K; kk += MM_TILE_K) {
        float Atile[MM_TILE_M][MM_TILE_K];
        #pragma unroll
        for (int r = 0; r < MM_TILE_M; r++) {
            unsigned int rr = row0 + r;
            if (rr < M) {
                asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(Atile[r][0]), "=f"(Atile[r][1]),
                               "=f"(Atile[r][2]), "=f"(Atile[r][3])
                             : "l"(Abase + rr * K + kk));
            } else { Atile[r][0]=Atile[r][1]=Atile[r][2]=Atile[r][3]=0.0f; }
        }
        float Btile[MM_TILE_K][MM_TILE_N];
        #pragma unroll
        for (int kr = 0; kr < MM_TILE_K; kr++) {
            const float *Brow = Bbase + (kk + kr) * N + col0;
            if (col0 + MM_TILE_N <= N) {
                asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(Btile[kr][0]), "=f"(Btile[kr][1]),
                               "=f"(Btile[kr][2]), "=f"(Btile[kr][3])
                             : "l"(Brow));
            } else {
                #pragma unroll
                for (int c = 0; c < MM_TILE_N; c++)
                    Btile[kr][c] = (col0 + c < N) ? Brow[c] : 0.0f;
            }
        }
        #pragma unroll
        for (int r = 0; r < MM_TILE_M; r++) {
            #pragma unroll
            for (int kr = 0; kr < MM_TILE_K; kr++) {
                float a = Atile[r][kr];
                #pragma unroll
                for (int c = 0; c < MM_TILE_N; c++)
                    asm("fma.rn.f32 %0, %1, %2, %0;"
                        : "+f"(acc[r][c]) : "f"(a), "f"(Btile[kr][c]));
            }
        }
    }
    ''' + post_compute + '''
    #pragma unroll
    for (int r = 0; r < MM_TILE_M; r++) {
        unsigned int rr = row0 + r;
        if (rr >= M) break;
        if (col0 + MM_TILE_N <= N) {
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(Cbase + rr * N + col0),
                            "f"(acc[r][0]), "f"(acc[r][1]),
                            "f"(acc[r][2]), "f"(acc[r][3]));
        } else {
            #pragma unroll
            for (int c = 0; c < MM_TILE_N; c++)
                if (col0 + c < N) Cbase[rr * N + col0 + c] = acc[r][c];
        }
    }
}'''

_fast_reg("mm", _emit_mm_like(
    sig='const float *A, const float *B, float *C,'
        ' unsigned int M, unsigned int K, unsigned int N',
    a_base='A', b_base='B', out_base='C',
), grid=lambda d: (
    (d["N"] + MM_TILE_N*16 - 1) // (MM_TILE_N*16),
    (d["M"] + MM_TILE_M*16 - 1) // (MM_TILE_M*16),
))

_fast_reg("bmm", _emit_mm_like(
    sig='const float *A, const float *B, float *C,'
        ' unsigned int batch, unsigned int M, unsigned int K, unsigned int N',
    a_base='A + blockIdx.z * M * K',
    b_base='B + blockIdx.z * K * N',
    out_base='C + blockIdx.z * M * N',
    extra_guard='if (blockIdx.z >= batch) return;',
), grid=lambda d: (
    (d["d3"] + MM_TILE_N*16 - 1) // (MM_TILE_N*16),
    (d["d1"] + MM_TILE_M*16 - 1) // (MM_TILE_M*16),
    d["d0"],
))

# addmm/baddbmm epilogue: acc = beta*self + alpha*acc, `self` read
# tile-wise (full M×N in the kernel-0 same-shape step; the bias-broadcast
# variants launch the retained base sibling kernel).
# aten: beta == 0 ignores `self` entirely — NaN/Inf in it must not
# propagate through 0 * self (torch.addmm docs; verified on CUDA aten),
# so the beta==0 path scales by alpha only and never reads Sbase.
def _mm_beta_alpha_tail(self_expr):
    return '''if (beta == 0.0f) {
        #pragma unroll
        for (int r = 0; r < MM_TILE_M; r++)
            #pragma unroll
            for (int c = 0; c < MM_TILE_N; c++)
                asm("mul.rn.f32 %0, %1, %0;" : "+f"(acc[r][c]) : "f"(alpha));
    } else {
    const float *Sbase = ''' + self_expr + ''';
    #pragma unroll
    for (int r = 0; r < MM_TILE_M; r++) {
        unsigned int rr = row0 + r;
        if (rr >= M) break;
        float s0[MM_TILE_N];
        if (col0 + MM_TILE_N <= N) {
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(s0[0]), "=f"(s0[1]), "=f"(s0[2]), "=f"(s0[3])
                         : "l"(Sbase + rr * N + col0));
        } else {
            #pragma unroll
            for (int c = 0; c < MM_TILE_N; c++)
                s0[c] = (col0 + c < N) ? Sbase[rr * N + col0 + c] : 0.0f;
        }
        #pragma unroll
        for (int c = 0; c < MM_TILE_N; c++) {
            float t;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(alpha), "f"(acc[r][c]));
            asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(acc[r][c]) : "f"(beta), "f"(s0[c]), "f"(t));
        }
    }
    }'''


_fast_reg("addmm", _emit_mm_like(
    sig='const float *bias, const float *A, const float *B, float *C,'
        ' float beta, float alpha,'
        ' unsigned int M, unsigned int K, unsigned int N',
    a_base='A', b_base='B', out_base='C',
    post_compute=_mm_beta_alpha_tail('bias'),
), grid=lambda d: (
    (d["d2"] + MM_TILE_N*16 - 1) // (MM_TILE_N*16),
    (d["d0"] + MM_TILE_M*16 - 1) // (MM_TILE_M*16),
))

# baddbmm: bmm with the beta/alpha `self` epilogue before store.
_fast_reg("baddbmm", _emit_mm_like(
    sig='const float *selfp, const float *A, const float *B, float *C,'
        ' float beta, float alpha,'
        ' unsigned int batch, unsigned int M, unsigned int K, unsigned int N',
    a_base='A + blockIdx.z * M * K',
    b_base='B + blockIdx.z * K * N',
    out_base='C + blockIdx.z * M * N',
    extra_guard='if (blockIdx.z >= batch) return;',
    post_compute=_mm_beta_alpha_tail('selfp + blockIdx.z * M * N'),
), grid=lambda d: (
    (d["d3"] + MM_TILE_N*16 - 1) // (MM_TILE_N*16),
    (d["d1"] + MM_TILE_M*16 - 1) // (MM_TILE_M*16),
    d["d0"],
))

# linear: y[m,n] = bias[n] + sum_k x[m,k] * w[n,k].
# Both x-rows and w-rows are contiguous → 2x 128-bit loads per K-step.
# Each thread computes MM_TILE_M × MM_TILE_N outputs; preload W rows once
# per K-step (MM_TILE_N vec loads) and reuse across all tile rows.
_LINEAR_FAST = _MM_PREAMBLE + load_kernel("fast", "linear")
_fast_reg("linear", _LINEAR_FAST, grid=lambda d: (
    (d["d2"] + MM_TILE_N*16 - 1) // (MM_TILE_N*16),
    (d["d0"] + MM_TILE_M*16 - 1) // (MM_TILE_M*16),
))

# mv, dot: inner loops use vec loads
_MV_FAST = load_kernel("fast", "mv")
_fast_reg("mv", _MV_FAST)

_DOT_FAST = load_kernel("fast", "dot")
_fast_reg("dot", _DOT_FAST)

# outer: rank-1 product — no inner accumulation, just a single scalar store
# per output element. Vec loads of `a` would be wasted (one load per 4 rows,
# not 4 elements per thread) so we stick with the Tier 1 scalar form.
_fast_reg_from_ptx("outer")


# ═════════════════════════════════════════════════════════════════════════════
#  Norms — vec-load stride loops with per-row / per-group statistics
# ═════════════════════════════════════════════════════════════════════════════

_LAYER_NORM_FAST = (_FAST_REDUCE_MACROS + f"\n#define MAX_ELEMS {_MAX_ELEMS_SMX}\n"
                    + load_kernel("fast", "layer_norm"))
_fast_reg("native_layer_norm", _LAYER_NORM_FAST, block=_softmax_block)

# var — same stride loop pattern but with double-precision accumulation
# (matches Tier 1). f64 has no native PTX approx, so arithmetic stays exact;
# the vec loads are the win here.
_VAR_FAST = load_kernel("fast", "var")
_fast_reg("var", _VAR_FAST)

_MSE_LOSS_FAST = load_kernel("fast", "mse_loss")
_fast_reg("mse_loss", _MSE_LOSS_FAST)

_LOG_SOFTMAX_BWD_FAST = load_kernel("fast", "log_softmax_bwd")
_fast_reg("_log_softmax_backward_data", _LOG_SOFTMAX_BWD_FAST)


# ═════════════════════════════════════════════════════════════════════════════
#  silu_backward / gelu_backward — vec via _binary_fast
# ═════════════════════════════════════════════════════════════════════════════

_fast_reg("silu_backward", _binary_fast(
    # Use exact expf + div.rn for sigmoid. rcp.approx adds 1 ULP which
    # becomes a ~1.0 absolute error at magnitudes ~1e7 produced by this op
    # for large `a` inputs — fails absolute-tolerance comparison.
    'float eb, d, sig, oms, inner, t;\n'
    'float nb;\n'
    'asm("neg.f32 %0, %1;" : "=f"(nb) : "f"(bk));\n'
    'eb = expf(nb);\n'
    'asm("add.rn.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(eb));\n'
    'asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(sig) : "f"(d));\n'
    'asm("sub.rn.f32 %0, 0f3F800000, %1;" : "=f"(oms) : "f"(sig));\n'
    # match Tier 1 associativity (a*sig) * (1+b*(1-sig)) to stay aten-identical
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(inner) : "f"(bk), "f"(oms));\n'
    'asm("add.rn.f32 %0, 0f3F800000, %1;" : "=f"(inner) : "f"(inner));\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(ak), "f"(sig));\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(rk) : "f"(t), "f"(inner));'
))

# gelu_backward: vectorized wrapper with the same runtime approximate flag as
# the base registry. Libdevice erff/tanhf/expf stays exact here.
_GELU_BWD_FAST = _vec_elementwise(
    'const float *grad, const float *self, float *out, unsigned int approximate, unsigned int n',
    ['grad', 'self'], ['out'],
    'float g = gradk, x = selfk, dy;\n'
    'if (approximate == 1u) {\n'
    '    float x2 = x * x;\n'
    '    float u = 0.7978845608028654f * (x + 0.044715f * x * x2);\n'
    '    float th = tanhf(u);\n'
    '    float du = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x2);\n'
    '    dy = 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du;\n'
    '} else {\n'
    '    float cdf = 0.5f * (1.0f + erff(x * 0.7071067811865476f));\n'
    '    float exp_term = (isfinite(x) && fabsf(x) > 10.0f)\n'
    '        ? 0.0f\n'
    '        : x * 0.3989422804014327f * expf(-0.5f * x * x);\n'
    '    dy = cdf + exp_term;\n'
    '}\n'
    'outk = g * dy;'
)
_fast_reg("gelu_backward", _GELU_BWD_FAST)


# ═════════════════════════════════════════════════════════════════════════════
#  Flat copies / view / reshape / squeeze family — PTX mov through vec wrapper
# ═════════════════════════════════════════════════════════════════════════════

for _n in ["clone", "contiguous", "copy", "view", "reshape", "unsqueeze",
           "squeeze", "flatten", "alias", "detach", "as_strided", "_unsafe_view"]:
    _fast_reg(_n, _unary_fast('rk = xk;'))


# ═════════════════════════════════════════════════════════════════════════════
#  Creation — vec store of a computed value per element
# ═════════════════════════════════════════════════════════════════════════════

# zeros / ones / full / fill / full_like: 128-bit vec store of a constant.
# The kernel signature matches the existing dispatch (takes `value` param).
for _n, _val_param in [
    ("zeros", "float value"),
    ("ones",  "float value"),
    ("full",  "float value"),
]:
    _fast_reg(_n, f'''extern "C" __global__ void k(float *out0, {_val_param}, unsigned int n) {{
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    asm volatile("st.global.v4.f32 [%0], {{%1,%2,%3,%4}};"
                 :: "l"(out0 + i), "f"(value), "f"(value), "f"(value), "f"(value));
}}''')

_FILL_LIKE_FAST = load_kernel("fast", "fill_like")
_fast_reg("fill", _FILL_LIKE_FAST)
_fast_reg("full_like", _FILL_LIKE_FAST)

# arange: out[i] = start + i*step. Fill 4 at a time.
_ARANGE_FAST = load_kernel("fast", "arange")
_fast_reg("arange", _ARANGE_FAST)
_fast_reg("linspace", _ARANGE_FAST)


# ═════════════════════════════════════════════════════════════════════════════
#  Scaled dot-product attention — nested K loops, vec everywhere it fits
# ═════════════════════════════════════════════════════════════════════════════

_SDPA_FAST = load_kernel("fast", "sdpa")
_fast_reg("scaled_dot_product_attention", _SDPA_FAST)


# ═════════════════════════════════════════════════════════════════════════════
#  native_batch_norm — consecutive elements share channel when HW >= 4
# ═════════════════════════════════════════════════════════════════════════════

_BATCH_NORM_FAST = load_kernel("fast", "batch_norm")
_fast_reg("native_batch_norm", _BATCH_NORM_FAST)


# native_group_norm: no Tier 2/3 override — the vectorized draft crashed with
# CUDA_ERROR_MISALIGNED_ADDRESS on the single-group gate variant and was never
# validated (its signature had drifted since the base grew has_w/has_b flags).
# It was deleted; the op inherits the verified Tier-1 kernel below.


# ═════════════════════════════════════════════════════════════════════════════
#  Ops for which Tier 2/3 has no meaningful win beyond Tier 1 — mirror the
#  Tier 1 kernel so OPS_FAST is a complete superset of OPS_PTX behavior.
# ═════════════════════════════════════════════════════════════════════════════
#
# Everything else (reductions, matmul, softmax, norms, layout, indexing,
# scatter, conv/pool, losses, SDPA, dropout, scatters, backward-gradients)
# inherits the Tier 1 kernel. This keeps the registry complete. Over time
# we'll rewrite individual kernels here with 128-bit vectorized inner
# loops where it's a clear win (reductions, layer_norm, softmax).

for _n in ["convolution", "max_pool2d_with_indices_backward"]:
    _fast_reg(_n, OPS[_n]["kernel"])

# in OPS_PTX's order, so OPS_FAST's order does not follow the string hash seed
_TIER1_INHERIT = [_n for _n in OPS_PTX if _n not in OPS_FAST]
for _n in _TIER1_INHERIT:
    OPS_FAST[_n] = _fast_entry(_n, OPS_PTX[_n], OPS_PTX[_n]["kernel"])


# Stale-override prune — see `_registry_ptx.prune_stale_overrides`. Entries
# whose kernel signature drifted from the (evolving) base plan fall back to
# the base registry instead of dying at dispatch; STALE_PRUNED is the
# visible repair worklist.
STALE_PRUNED = prune_stale_overrides(OPS_FAST)
_FAST_ELEMENTWISE -= STALE_PRUNED.keys()


# kbox-batch / gate compatibility: `kbox batch --registry <module>` expects the
# module to expose OPS + get_kbox_state + dispatch — same tail as
# `_registry_ptx` / `registry_f64` (see the comment in `_registry_ptx.py`).
OPS = OPS_FAST
get_kbox_state, dispatch = batch_tail(OPS_FAST)
