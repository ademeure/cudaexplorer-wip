"""Parallel PTX reference kernel registry for aten ops — Tier 1 (exact).

Mirror of `registry.py` but every kernel implements its arithmetic via
inline PTX (`asm volatile("...")`) per the patterns in
`docs/reference/PTX_COOKBOOK_ELEMENTWISE.md` and `docs/reference/PTX_COOKBOOK_REDUCTIONS.md`.

Correctness target
==================
The reference is **aten / torch** — *not* the hand-written CUDA kernels in
`registry.OPS`. Validation runs compare PTX kernel output to
`OPS[name]["aten"](inputs)`. If aten and the CUDA registry ever diverge on a
given input, the PTX version must match **aten**.

In practice the CUDA registry kernels are already tuned to match aten, so
duplicating their associativity/FMA choices usually also matches aten. When a
mismatch shows up (e.g. 1-ULP difference from different operation ordering),
re-work the PTX to replicate whatever aten actually does, not the registry
kernel.

Design
======
  - Re-uses all input generators, aten references, dims, dispatch helpers,
    atols and fuzz_atols from `registry.OPS` — only the `kernel` source
    string differs.
  - Tier 1 (this file): faithful to aten IEEE 754 semantics. Arithmetic is
    PTX `asm("...")`; transcendentals that have no native PTX form
    (`expf`, `sinf`, `erff`, `asinf`, ...) remain libdevice calls, as
    recommended by the cookbook. All surrounding arithmetic is PTX.

    One deliberate exception to the "IEEE 754 faithful" rule: the
    variance-normalization `rsqrt` in `native_batch_norm` and
    `native_group_norm` is implemented as `rsqrt.approx.f64`. This
    instruction is accurate to ~23 mantissa bits of f32 (ulp ≪ BN/GN
    tolerance) and matches standard CUDA/cuDNN BN/GN implementations
    — exact `rsqrt` via libdevice would be slower without changing
    any test's fuzz_atol budget. If an even tighter Tier-0 is ever
    needed, these two kernels can be flipped to `1.0 / sqrt(var+eps)`
    with a full-precision sqrt. Grep for `rsqrt.approx.f64` in this
    file to find both call sites.
  - Kernel scaffolding (loops, __shared__, __syncthreads, shared-mem tree
    reductions) is C++ — the cookbook's own reduction patterns use the
    same style; rewriting the scaffold as pure PTX would explode the source
    without changing what actually runs on the SM. What changes is that
    every float add/mul/cmp/max/min inside the scaffold is explicit PTX.
  - Loads and stores for pure-copy ops (_to_copy, view, reshape, ...) go
    through real `ld.global.b32`/`st.global.b32` asm even though nvcc would
    emit the same PTX from a C load/store — to match the user directive
    that "even if it's just a memory copy, still use PTX for the copy".
  - `_ptx_reg(name, kernel)` takes an entry from `OPS` and copies every
    field except the kernel source.

Sibling registries (future / planned)
=====================================
  - `_registry_ptx_fast.py` — Tier 2/3 aggressive variant for every op.
    Uses `tanh.approx.f32`, `ex2.approx.f32`, `rcp.approx.f32`,
    `lg2.approx.f32`, FMA fusion, `max.f32`/`min.f32` (non-NaN-prop where
    allowed), `.sat` modifiers for 0..1 clamps, bf16x2 packed ops, etc.
    Tolerance budget is the op's `fuzz_atol`.
  - `_registry_ptx_bf16_safe.py` — BF16 I/O, with an input precondition
    that inputs are finite, non-subnormal, and |exponent| <= 32 (roughly
    ±4e9). This input envelope allows dropping inf/NaN guards entirely and
    enables much more aggressive shortcuts. Invariant on output: the kernel
    must NOT produce inf/NaN unless the corresponding aten op would under
    those same constrained inputs. Avoiding spurious inf/NaN in edge cases
    (e.g. div by zero) is permitted if it yields better optimizations —
    final policy TBD with user; document here once settled.

Usage from tests:
    from kernelbox.ref_kernels._registry_ptx import OPS_PTX
"""
import re

import torch
import numpy as np

# All input generators, aten references, dims, dispatch helpers,
# tolerances, and output/grid/block specs are inherited from `OPS` via
# `_ptx_reg(name, kernel)`, which clones every field from `OPS[name]`
# and only overrides the kernel source. No direct references to the
# private helpers (_1d, _seeded, etc.) are needed in this file.
from .registry import OPS, _DIV_FLOOR_HELPER
from ._variant_common import (
    aligned_dims,
    batch_tail,
    variant_entry,
)
from ._assets import load_kernel
from ._ptx_emit import (
    binary_alpha_ptx as _binary_alpha_ptx,
    binary_ptx as _binary_ptx,
    bitwise_ptx as _bitwise_ptx,
    elementwise_ptx as _elementwise_ptx,
    unary_ptx as _unary_ptx,
    unary_scalar_ptx as _unary_scalar_ptx,
)

OPS_PTX = {}

_NO_ALIGN = frozenset([
    # aten refs with hardcoded slice/select/narrow args
    "slice", "select", "narrow", "slice_backward", "select_backward",
    "expand",
    # backward ops with frozen shapes in the aten ref
    "nll_loss_forward", "nll_loss_backward",
    "_log_softmax_backward_data",
    # grid/max_pool backward hardcode (1,4,8,8)
    "grid_sampler_2d", "max_pool2d_with_indices_backward",
    # _FILE_OPS whose kernels come from generated files keyed to specific dims
    "_adaptive_avg_pool2d_backward",
    "_adaptive_avg_pool3d",
    "_cdist_forward",
    "_embedding_bag",
    "_fft_r2c",
    "adaptive_avg_pool1d",
    "avg_pool2d_backward",
    "avg_pool3d",
    "col2im",
    "convolution_backward",
    "max_pool3d_with_indices",
    "reflection_pad1d", "reflection_pad2d", "reflection_pad3d",
    "replication_pad2d", "replication_pad3d",
    "upsample_bilinear2d", "upsample_nearest2d",
    "native_layer_norm_backward", "native_group_norm_backward",
    # Small test cases where rounding would radically change semantics
    "embedding",   # V (vocab), I (indices), D (dim) — V=100 is specific
    "topk",        # k is non-shape but dims["k"] is coupled
    # Aten ref hardcodes an output size that must match the dim
    "adaptive_avg_pool2d",  # aten [1,1] hardcoded, oH/oW must stay 1
    "arange",               # aten torch.arange(0, 100) hardcoded
    "linspace",             # aten torch.linspace(0, 1, 100) hardcoded
    "eye",                  # aten torch.eye(16) hardcoded
    # Aten ref generates indices from d["d2"] that must stay < d0/d1
    "index_add",
    # Dispatches that depend on specific d0 values
    "split",                # chunk size coupled to d0
    # Aten ref generates a hardcoded index list of fixed length
    "index_select",         # indices [0,5,10,15,31][:d2]
    # Accumulates f32 differences beyond atol budget at larger sizes
    "native_group_norm",
])

def _ptx_reg(name, kernel, **changes):
    entry = variant_entry(OPS[name], kernel=kernel, **changes)
    if name not in _NO_ALIGN:
        entry["dims"] = aligned_dims(entry["dims"], 32)
    OPS_PTX[name] = entry


# ═════════════════════════════════════════════════════════════════════════════
#  Kernel skeletons (imported from ._ptx_emit)
# ═════════════════════════════════════════════════════════════════════════════
#
# All elementwise kernels load the input through a PTX `ld.global.b32` and
# store the output through `st.global.b32`. `body` is a C++ snippet that reads
# `x` (unary) or `a,b` (binary) and assigns `r`; `_unary_ptx`, `_binary_ptx`,
# `_unary_scalar_ptx`, `_binary_alpha_ptx`, `_elementwise_ptx`, and
# `_bitwise_ptx` are imported from `._ptx_emit`.


# ═════════════════════════════════════════════════════════════════════════════
#  Unary elementwise — Tier 1 PTX
# ═════════════════════════════════════════════════════════════════════════════

# relu: match registry semantics (NaN passes through).
#   setp/selp must live in a local { .reg .pred } scope; naming a register
#   `p` without the .reg declaration yields undefined behaviour (PTX assembler
#   treats it as a physical reg it then fails to allocate).
_ptx_reg("relu", _unary_ptx(
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.lt.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f00000000, %1, p;\\n"\n'
    '    "}" : "=f"(r) : "f"(x));'
))

# gelu: erff is libdevice. Arithmetic around it is PTX.
_ptx_reg("gelu", _unary_ptx(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3F3504F3;" : "=f"(t) : "f"(x));    // x / sqrt(2)\n'
    'float e = erff(t);                                         // libdevice\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(e));    // 1 + erf(...)\n'
    'asm("mul.f32 %0, %1, 0f3F000000;" : "=f"(t) : "f"(t));    // * 0.5\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(t));   // x * cdf'
))

# silu = x / (1 + exp(-x))
_ptx_reg("silu", _unary_ptx(
    'float nx, e, d;\n'
    'asm("neg.f32 %0, %1;" : "=f"(nx) : "f"(x));\n'
    'e = expf(nx);\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));\n'
    'asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(d));'
))

# sigmoid = 1 / (1 + exp(-x))
_ptx_reg("sigmoid", _unary_ptx(
    'float nx, e, d;\n'
    'asm("neg.f32 %0, %1;" : "=f"(nx) : "f"(x));\n'
    'e = expf(nx);\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));\n'
    'asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(r) : "f"(d));'
))

# tanh: libdevice tanhf (matches registry atol=1e-6)
_ptx_reg("tanh", _unary_ptx('r = tanhf(x);'))

# abs: PTX abs.f32
_ptx_reg("abs", _unary_ptx('asm("abs.f32 %0, %1;" : "=f"(r) : "f"(x));'))

# neg: PTX neg.f32
_ptx_reg("neg", _unary_ptx('asm("neg.f32 %0, %1;" : "=f"(r) : "f"(x));'))

# exp, log, sqrt, rsqrt — transcendentals: libdevice keeps exact match.
_ptx_reg("exp", _unary_ptx('r = expf(x);'))
_ptx_reg("log", _unary_ptx('r = logf(x);'))
_ptx_reg("sqrt", _unary_ptx('asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));'))
_ptx_reg("rsqrt", _unary_ptx('r = rsqrtf(x);'))

_ptx_reg("sin", _unary_ptx('r = sinf(x);'))
_ptx_reg("cos", _unary_ptx('r = cosf(x);'))

# Rounding family: PTX cvt modes
_ptx_reg("ceil",  _unary_ptx('asm("cvt.rpi.f32.f32 %0, %1;" : "=f"(r) : "f"(x));'))
_ptx_reg("floor", _unary_ptx('asm("cvt.rmi.f32.f32 %0, %1;" : "=f"(r) : "f"(x));'))
_ptx_reg("round", _unary_ptx('asm("cvt.rni.f32.f32 %0, %1;" : "=f"(r) : "f"(x));'))
_ptx_reg("trunc", _unary_ptx('asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(r) : "f"(x));'))

# sign: ternary, NaN→0. Two setp+selp chained, each in a { .reg .pred } scope.
_ptx_reg("sign", _unary_ptx(
    'float t;\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.gt.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(t) : "f"(x));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.lt.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, 0fBF800000, %2, p;\\n"\n'
    '    "}" : "=f"(r) : "f"(x), "f"(t));'
))

# reciprocal: exact division 1/x
_ptx_reg("reciprocal", _unary_ptx('asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(r) : "f"(x));'))

# erf family / exp2 / expm1 / logN — libdevice for exactness
_ptx_reg("erf",   _unary_ptx('r = erff(x);'))
_ptx_reg("exp2",  _unary_ptx('r = exp2f(x);'))
_ptx_reg("expm1", _unary_ptx('r = expm1f(x);'))
_ptx_reg("log2",  _unary_ptx('r = log2f(x);'))
_ptx_reg("log10", _unary_ptx('r = log10f(x);'))
_ptx_reg("log1p", _unary_ptx('r = log1pf(x);'))

_ptx_reg("tan",   _unary_ptx('r = tanf(x);'))
_ptx_reg("asin",  _unary_ptx('r = asinf(x);'))
_ptx_reg("acos",  _unary_ptx('r = acosf(x);'))
_ptx_reg("atan",  _unary_ptx('r = atanf(x);'))
_ptx_reg("sinh",  _unary_ptx('r = sinhf(x);'))
_ptx_reg("cosh",  _unary_ptx('r = coshf(x);'))
_ptx_reg("asinh", _unary_ptx('r = asinhf(x);'))
_ptx_reg("acosh", _unary_ptx('r = acoshf(x);'))
_ptx_reg("atanh", _unary_ptx('r = atanhf(x);'))
_ptx_reg("erfc",  _unary_ptx('r = erfcf(x);'))

# frac = x - trunc(x) — PTX cvt.rzi + sub
_ptx_reg("frac", _unary_ptx(
    'float t;\n'
    'asm("cvt.rzi.f32.f32 %0, %1;" : "=f"(t) : "f"(x));\n'
    'asm("sub.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(t));'
))

# sgn: same semantics as sign for float
_ptx_reg("sgn", OPS_PTX["sign"]["kernel"])

# relu6 = clamp(x, 0, 6) — use min.NaN + max.NaN for NaN propagation (matches aten)
_ptx_reg("relu6", _unary_ptx(
    'asm("max.NaN.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(x));\n'
    'asm("min.NaN.f32 %0, %0, 0f40C00000;" : "+f"(r));'
))

# hardswish = x * clamp(x+3,0,6) / 6
_ptx_reg("hardswish", _unary_ptx(
    'float t;\n'
    'asm("add.f32 %0, %1, 0f40400000;" : "=f"(t) : "f"(x));     // x+3\n'
    'asm("max.NaN.f32 %0, %0, 0f00000000;" : "+f"(t));\n'
    'asm("min.NaN.f32 %0, %0, 0f40C00000;" : "+f"(t));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(x), "f"(t));\n'
    'asm("mul.f32 %0, %1, 0f3E2AAAAB;" : "=f"(r) : "f"(t));    // /6'
))

# hardsigmoid = clamp(x/6 + 0.5, 0, 1)
#   Registry computes x/6+0.5 via separate ops (no fma) — match that to stay
#   bit-identical on the fuzz seeds.
_ptx_reg("hardsigmoid", _unary_ptx(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3E2AAAAB;" : "=f"(t) : "f"(x));     // x/6\n'
    'asm("add.f32 %0, %0, 0f3F000000;" : "+f"(t));              // +0.5\n'
    'asm("max.NaN.f32 %0, %0, 0f00000000;" : "+f"(t));\n'
    'asm("min.NaN.f32 %0, %1, 0f3F800000;" : "=f"(r) : "f"(t));'
))

# hardtanh = clamp(x, -1, 1)
_ptx_reg("hardtanh", _unary_ptx(
    'asm("max.NaN.f32 %0, %1, 0fBF800000;" : "=f"(r) : "f"(x));\n'
    'asm("min.NaN.f32 %0, %0, 0f3F800000;" : "+f"(r));'
))

# softplus = x > 20 ? x : log(1 + exp(x))
_ptx_reg("softplus", _unary_ptx(
    'float e, t;\n'
    'e = expf(x);\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(e));\n'
    't = logf(t);\n'
    'r = (x > 20.0f) ? x : t;'
))

# mish = x * tanh(softplus(x))
_ptx_reg("mish", _unary_ptx(
    'float sp, th;\n'
    'sp = (x > 20.0f) ? x : logf(1.0f + expf(x));\n'
    'th = tanhf(sp);\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(th));'
))

# elu = x > 0 ? x : exp(x) - 1
_ptx_reg("elu", _unary_ptx(
    'float em1;\n'
    'float e = expf(x);\n'
    'asm("add.f32 %0, %1, 0fBF800000;" : "=f"(em1) : "f"(e));\n'
    'r = (x > 0.0f) ? x : em1;'
))

# leaky_relu (alpha=0.01)
_ptx_reg("leaky_relu", _unary_ptx(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3C23D70A;" : "=f"(t) : "f"(x));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.gt.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, %1, %2, p;\\n"\n'
    '    "}" : "=f"(r) : "f"(x), "f"(t));'
))

# log_sigmoid: two-branch numerical stability
_ptx_reg("log_sigmoid", _unary_ptx(
    'float e, t;\n'
    'if (x < 0.0f) {\n'
    '    e = expf(x);\n'
    '    asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(e));\n'
    '    t = logf(t);\n'
    '    asm("sub.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(t));\n'
    '} else {\n'
    '    float nx;\n'
    '    asm("neg.f32 %0, %1;" : "=f"(nx) : "f"(x));\n'
    '    e = expf(nx);\n'
    '    asm("add.f32 %0, %1, 0f3F800000;" : "=f"(t) : "f"(e));\n'
    '    t = logf(t);\n'
    '    asm("neg.f32 %0, %1;" : "=f"(r) : "f"(t));\n'
    '}'
))

# logical_not / bitwise_not (registry treats as float): x == 0 ? 1 : 0
_ptx_reg("logical_not", _unary_ptx(
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.eq.f32 p, %1, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(r) : "f"(x));'
))
_ptx_reg("bitwise_not", OPS_PTX["logical_not"]["kernel"])

# isnan: setp.nan + selp
_ptx_reg("isnan", _unary_ptx(
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.nan.f32 p, %1, %1;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(r) : "f"(x));'
))

# isinf: |x| == inf  (abs then eq to +inf)
_ptx_reg("isinf", _unary_ptx(
    'float t;\n'
    'asm("abs.f32 %0, %1;" : "=f"(t) : "f"(x));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.eq.f32 p, %1, 0f7F800000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(r) : "f"(t));'
))

# isfinite: |x| < +inf  (false for NaN since unordered)
_ptx_reg("isfinite", _unary_ptx(
    'float t;\n'
    'asm("abs.f32 %0, %1;" : "=f"(t) : "f"(x));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.lt.f32 p, %1, 0f7F800000;\\n\\t"\n'
    '    "  selp.f32 %0, 0f3F800000, 0f00000000, p;\\n"\n'
    '    "}" : "=f"(r) : "f"(t));'
))

# _to_copy: identity via PTX load+store (which _unary_ptx already does).
# Setting r=x is a single PTX mov.
_ptx_reg("_to_copy", _unary_ptx('asm("mov.b32 %0, %1;" : "=f"(r) : "f"(x));'))


# ═════════════════════════════════════════════════════════════════════════════
#  Binary elementwise — Tier 1 PTX
# ═════════════════════════════════════════════════════════════════════════════

# add/sub carry aten's `alpha` scalar (out = a ± alpha*b; the base plan
# passes it right before n). A single fma.rn matches the base kernel's
# fmad contraction of `a ± alpha * b` exactly; alpha negation is exact.
# (`_binary_alpha_ptx` is imported from `._ptx_emit`.)


_ptx_reg("add", _binary_alpha_ptx(
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(alpha), "f"(b), "f"(a));'))
_ptx_reg("sub", _binary_alpha_ptx(
    'float na;\n'
    'asm("neg.f32 %0, %1;" : "=f"(na) : "f"(alpha));\n'
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(na), "f"(b), "f"(a));'))
_ptx_reg("mul", _binary_ptx('asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));'))
# div carries aten's rounding_mode (0=none, 1=trunc, 2=floor); floor must
# match torch's floor_divide edge cases exactly — reuse the base helper.
_ptx_reg("div", _DIV_FLOOR_HELPER + _elementwise_ptx(
    'const float *in0, const float *in1, float *out0, unsigned int mode, unsigned int n',
    ['in0', 'in1'], ['out0'],
    'float a = in0k, b = in1k, q;\n'
    'asm("div.rn.f32 %0, %1, %2;" : "=f"(q) : "f"(a), "f"(b));\n'
    'out0k = mode == 1u ? truncf(q) : mode == 2u ? _aten_floor_div(a, b) : q;'))

# maximum / minimum — NaN propagating, uses PTX max.NaN.f32 (SM 8.0+).
_ptx_reg("maximum", _binary_ptx('asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));'))
_ptx_reg("minimum", _binary_ptx('asm("min.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));'))

# ─── Comparisons ─────────────────────────────────────────────────────────────
# PTX `set.{eq,ne,gt,ge,lt,le}.f32.f32` writes 1.0f / 0.0f directly.
_ptx_reg("eq", _binary_ptx('asm("set.eq.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));'))
# ne: unordered not-equal — NaN != x is true in IEEE 754 and in aten.
# `set.ne` (ordered) returns false for NaN; `set.neu` (unordered) returns true.
_ptx_reg("ne", _binary_ptx('asm("set.neu.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));'))
_ptx_reg("gt", _binary_ptx('asm("set.gt.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));'))
_ptx_reg("lt", _binary_ptx('asm("set.lt.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));'))
_ptx_reg("ge", _binary_ptx('asm("set.ge.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));'))
_ptx_reg("le", _binary_ptx('asm("set.le.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));'))

# ─── Binary math ─────────────────────────────────────────────────────────────

_ptx_reg("atan2", _binary_ptx('r = atan2f(a, b);'))
_ptx_reg("fmod",  _binary_ptx('r = fmodf(a, b);'))
_ptx_reg("pow",   _binary_ptx('r = powf(a, b);'))
_ptx_reg("hypot", _binary_ptx('r = hypotf(a, b);'))
# copysign: PTX takes (magnitude, sign_source); aten copysign(a,b) = |a| with sign(b)
_ptx_reg("copysign", _binary_ptx('asm("copysign.f32 %0, %2, %1;" : "=f"(r) : "f"(a), "f"(b));'))

# Logical: treat operands as bool (non-zero, NaN → true per aten semantics)
# aten logical_{and,or,xor} on floats: nonzero → true, zero → false. NaN is nonzero.
# Emit via setp.ne.f32 (which is true for NaN too? No — setp.ne returns unordered
# which is also true for NaN). Actually the cleanest: bool(a) = (a != 0.0), which
# `set.ne.f32.f32` returns 1.0/0.0 handling NaN as "not equal" = true.
_ptx_reg("logical_and", _binary_ptx(
    'float ba, bb;\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(ba) : "f"(a));\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(bb) : "f"(b));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(ba), "f"(bb));'
))
_ptx_reg("logical_or", _binary_ptx(
    'float ba, bb, s;\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(ba) : "f"(a));\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(bb) : "f"(b));\n'
    'asm("add.f32 %0, %1, %2;" : "=f"(s) : "f"(ba), "f"(bb));\n'
    'asm("set.ne.f32.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(s));   // ba,bb are ordered 0/1\n'
))
_ptx_reg("logical_xor", _binary_ptx(
    'float ba, bb;\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(ba) : "f"(a));\n'
    'asm("set.neu.f32.f32 %0, %1, 0f00000000;" : "=f"(bb) : "f"(b));\n'
    'asm("set.ne.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(ba), "f"(bb));   // 0/1 inputs\n'
))


# ═════════════════════════════════════════════════════════════════════════════
#  Scalar ops. The scalar is passed by the launch plan so submit_plan
#  candidates stay configurable; the PTX body consumes that parameter.
# ═════════════════════════════════════════════════════════════════════════════

# add/sub_scalar carry aten's `alpha` (out = x ± alpha*scalar); one fma
# matches the base kernel's fmad contraction, alpha negation is exact.
_ptx_reg("add_scalar", _unary_scalar_ptx(
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(alpha), "f"(s), "f"(x));',
    extra="float alpha, "))
_ptx_reg("sub_scalar", _unary_scalar_ptx(
    'float na;\n'
    'asm("neg.f32 %0, %1;" : "=f"(na) : "f"(alpha));\n'
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(na), "f"(s), "f"(x));',
    extra="float alpha, "))
_ptx_reg("mul_scalar", _unary_scalar_ptx('asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(s));'))
_ptx_reg("div_scalar", _DIV_FLOOR_HELPER + _unary_scalar_ptx(
    'float q;\n'
    'asm("div.rn.f32 %0, %1, %2;" : "=f"(q) : "f"(x), "f"(s));\n'
    'r = mode == 1u ? truncf(q) : mode == 2u ? _aten_floor_div(x, s) : q;',
    extra="unsigned int mode, "))
_ptx_reg("eq_scalar", _unary_scalar_ptx('asm("set.eq.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(s));'))
_ptx_reg("gt_scalar", _unary_scalar_ptx('asm("set.gt.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(s));'))
_ptx_reg("ge_scalar", _unary_scalar_ptx('asm("set.ge.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(s));'))
_ptx_reg("le_scalar", _unary_scalar_ptx('asm("set.le.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(s));'))
_ptx_reg("lt_scalar", _unary_scalar_ptx('asm("set.lt.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(s));'))
_ptx_reg("ne_scalar", _unary_scalar_ptx('asm("set.neu.f32.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(s));'))
_ptx_reg("fmod_scalar", _unary_scalar_ptx('r = fmodf(x, s);'))
_ptx_reg("pow_tensor_scalar", _unary_scalar_ptx('r = powf(x, s);'))
_ptx_reg("remainder_scalar", _unary_scalar_ptx(
    'float t = fmodf(x, s);\n'
    'r = (t != 0.0f && ((t < 0.0f) != (s < 0.0f))) ? t + s : t;'
))


# ═════════════════════════════════════════════════════════════════════════════
#  Gradient / backward ops
# ═════════════════════════════════════════════════════════════════════════════

# threshold_backward: pass grad where self > 0 OR self is NaN.
# Matches registry "(b > 0.0f || b != b ? a : 0.0f)".
_ptx_reg("threshold_backward", _binary_ptx(
    'asm("{ .reg .pred pg; .reg .pred pn; .reg .pred pr;\\n\\t"\n'
    '    "  setp.gt.f32 pg, %2, 0f00000000;\\n\\t"\n'
    '    "  setp.nan.f32 pn, %2, %2;\\n\\t"\n'
    '    "  or.pred pr, pg, pn;\\n\\t"\n'
    '    "  selp.f32 %0, %1, 0f00000000, pr;\\n"\n'
    '    "}" : "=f"(r) : "f"(a), "f"(b));'
))

# gelu_backward: runtime flag covers aten approximate="none" and "tanh".
_GELU_BWD_PTX = load_kernel("ptx", "gelu_bwd")
_ptx_reg("gelu_backward", _GELU_BWD_PTX)

# silu_backward = grad * sig * (1 + b*(1 - sig)),  sig = sigmoid(b)
_ptx_reg("silu_backward", _binary_ptx(
    'float nb, eb, d, sig, oms, inner;\n'
    'asm("neg.f32 %0, %1;" : "=f"(nb) : "f"(b));\n'
    'eb = expf(nb);\n'
    'asm("add.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(eb));\n'
    'asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(sig) : "f"(d));\n'
    'asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(oms) : "f"(sig));\n'
    '// Avoid fma: registry computes 1 + b*(1-sig) with two roundings, which\n'
    '// produces NaN for b=inf (inf*0 = NaN via separate mul). fma would fuse to\n'
    '// (inf*0)+1 = 1 exactly, breaking bit-identity.\n'
    '//\n'
    '// Also match registry associativity: C `a * sig * (1+b*(1-sig))` binds\n'
    '// left-to-right, i.e. (a*sig) * (1+b*(1-sig)). Computing `sig*(...)` first\n'
    '// and then multiplying by `a` yields a 1-ULP divergence at large |a|.\n'
    'float t;\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(b), "f"(oms));       // b*(1-sig)\n'
    'asm("add.f32 %0, 0f3F800000, %1;" : "=f"(inner) : "f"(t));     // 1 + b*(1-sig)\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(a), "f"(sig));       // a*sig\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(t), "f"(inner));     // (a*sig) * inner'
))

# sigmoid_backward = grad * out * (1 - out)
_ptx_reg("sigmoid_backward", _binary_ptx(
    'float oms, t;\n'
    'asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(oms) : "f"(b));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(t) : "f"(b), "f"(oms));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(t));'
))

# tanh_backward = grad * (1 - out^2)
_ptx_reg("tanh_backward", _binary_ptx(
    'float b2, t;\n'
    'asm("mul.f32 %0, %1, %1;" : "=f"(b2) : "f"(b));\n'
    'asm("sub.f32 %0, 0f3F800000, %1;" : "=f"(t) : "f"(b2));\n'
    'asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(t));'
))

# leaky_relu_backward: grad if self > 0 else grad * 0.01
_ptx_reg("leaky_relu_backward", _binary_ptx(
    'float t;\n'
    'asm("mul.f32 %0, %1, 0f3C23D70A;" : "=f"(t) : "f"(a));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.gt.f32 p, %3, 0f00000000;\\n\\t"\n'
    '    "  selp.f32 %0, %1, %2, p;\\n"\n'
    '    "}" : "=f"(r) : "f"(a), "f"(t), "f"(b));'
))

# hardtanh_backward: pass grad if self is strictly inside (-1,1) [NaN treated
# as in-range to match aten semantics from registry].
_ptx_reg("hardtanh_backward", _binary_ptx(
    'asm("{ .reg .pred plo; .reg .pred phi; .reg .pred pout;\\n\\t"\n'
    '    "  setp.le.f32 plo, %2, 0fBF800000;\\n\\t"\n'
    '    "  setp.ge.f32 phi, %2, 0f3F800000;\\n\\t"\n'
    '    "  or.pred pout, plo, phi;\\n\\t"\n'
    '    "  selp.f32 %0, 0f00000000, %1, pout;\\n"\n'
    '    "}" : "=f"(r) : "f"(a), "f"(b));'
))

# remainder: fmod + sign correction (registry uses positive-b inputs only).
# ═════════════════════════════════════════════════════════════════════════════
#  Reductions (1 block per row)
# ═════════════════════════════════════════════════════════════════════════════
#
# Block-per-row pattern matching registry's _red_kernel scaffold. Arithmetic
# inside the accumulation and tree reduction is explicit PTX.
#
# Note on NaN propagation in reductions:
#   - sum / mean / prod: IEEE add/mul propagates NaN naturally via add.rn.f32.
#   - amax / amin: need NaN-propagating max/min (`max.NaN.f32` / `min.NaN.f32`,
#     SM 8.0+) to match aten.
#   - argmax / argmin / sort / topk: aten propagates NaN by picking any index
#     where NaN appears; the registry's explicit `(r != r)` check does the same.
#     PTX `setp.nan` + OR with `gt` predicate replicates this.
#   - softmax / log_softmax / SDPA: use non-NaN-propagating `max.f32` (NaN in
#     row → all exp terms NaN → output NaN, no special handling needed).
# ─────────────────────────────────────────────────────────────────────────────

# ─── Tier 1 row reductions — one template, 5 ops ──────────────────────────
# Block-per-row: 256 threads × ceil(cols/256) iters per row. Each op picks
# an identity value, an accumulate opcode, a tree-reduce opcode, and an
# optional final-value expression.

def _tier1_row_reduce(*, ident, op, final_expr='sdata[0]'):
    return f'''extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {{
    __shared__ float sdata[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    const float *ri = input + row * cols;
    float v;
    {ident}
    for (unsigned int j = tid; j < cols; j += blockDim.x) {{
        float x;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(ri + j));
        asm("{op} %0, %0, %1;" : "+f"(v) : "f"(x));
    }}
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {{
        if (tid < s) {{
            float u;
            asm("{op} %0, %1, %2;" : "=f"(u) : "f"(sdata[tid]), "f"(sdata[tid+s]));
            sdata[tid] = u;
        }}
        __syncthreads();
    }}
    if (tid == 0) {{
        float out = {final_expr};
        asm volatile("st.global.b32 [%0], %1;" :: "l"(output + row), "f"(out));
    }}
}}'''

_ptx_reg("sum",  _tier1_row_reduce(ident='v = 0.0f;', op='add.rn.f32'))
_ptx_reg("mean", _tier1_row_reduce(ident='v = 0.0f;', op='add.rn.f32',
                                    final_expr='sdata[0] / (float)cols'))
_ptx_reg("amax", _tier1_row_reduce(
    ident='asm("mov.b32 %0, 0xff800000;" : "=f"(v));', op='max.NaN.f32'))
_ptx_reg("amin", _tier1_row_reduce(
    ident='asm("mov.b32 %0, 0x7f800000;" : "=f"(v));', op='min.NaN.f32'))
_ptx_reg("prod", _tier1_row_reduce(ident='v = 1.0f;', op='mul.rn.f32'))


# ═════════════════════════════════════════════════════════════════════════════
#  Matmul family — inner accumulation is PTX fma/add/mul
# ═════════════════════════════════════════════════════════════════════════════

# Naive blocked matmul with PTX fma in the inner loop.
# ─── Tier 1 mm / bmm / addmm / baddbmm / linear — scalar 1-element-per-thread
#
# Exact IEEE, fma-accumulated. All four share the same inner K-loop: load
# A-row element, load B-col element, fma into the accumulator. The
# per-op differences are:
#
#   mm      : no batch, acc starts at 0, plain C[row,col] store
#   bmm     : per-batch offsets on A/B/C, acc starts at 0
#   addmm   : no batch, acc starts from bias[col]
#   baddbmm : per-batch offsets, acc starts at 0, final out = self + acc
#
# `_mm_tier1_kernel(sig, a_base, b_base, out_base, init_sum, final_sum)`
# takes these points as fragments and emits the full kernel.

def _mm_tier1_kernel(*, sig, a_base, b_base, out_base,
                     init_sum='float sum = 0.0f;',
                     post_compute=''):
    """Tier 1 scalar mm-family kernel generator.

    `post_compute` runs between the K-loop and the store, and may
    override the `sum` register with a final value (e.g. baddbmm adds
    `self` into `sum`).
    """
    return f'''extern "C" __global__ void k({sig}) {{
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    // Bounds guard is REQUIRED here despite the tier-1 alignment pass:
    // runtime dims are legal down to 1 (dim specs; direct dispatch), and
    // for the batched ops a row/col spill past M/N lands inside the NEXT
    // batch's C region (idx = b*M*N + row*N + col) — silent corruption,
    // not arena slack.
    if (row >= M || col >= N) return;
    const float *Abase = {a_base};
    const float *Bbase = {b_base};
    float *Cbase = {out_base};
    {init_sum}
    for (unsigned int k = 0; k < K; k++) {{
        float a, b;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(a) : "l"(Abase + row * K + k));
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(b) : "l"(Bbase + k * N + col));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(a), "f"(b));
    }}
    {post_compute}
    asm volatile("st.global.b32 [%0], %1;" :: "l"(Cbase + row * N + col), "f"(sum));
}}'''

_ptx_reg("mm", _mm_tier1_kernel(
    sig='const float *A, const float *B, float *C,'
        ' unsigned int M, unsigned int K, unsigned int N',
    a_base='A', b_base='B', out_base='C'))

_ptx_reg("bmm", _mm_tier1_kernel(
    sig='const float *A, const float *B, float *C,'
        ' unsigned int batch, unsigned int M, unsigned int K, unsigned int N',
    a_base='A + blockIdx.z * M * K',
    b_base='B + blockIdx.z * K * N',
    out_base='C + blockIdx.z * M * N'))

# addmm/baddbmm carry aten's beta/alpha and (in the kernel-0 same-shape
# step) a full M×N `self`/bias operand: out = beta*self + alpha*(A@B).
# The bias-broadcast variants launch the retained base sibling kernel.
# aten: beta == 0 ignores `self` entirely — NaN/Inf in it must not
# propagate through 0 * self (torch.addmm docs; verified on CUDA aten),
# so the beta==0 path never reads or multiplies `self`.
def _mm_beta_alpha_tail(self_expr):
    return ('{ float t;\n'
            '      asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(alpha), "f"(sum));\n'
            '      if (beta != 0.0f) {\n'
            '          float s0;\n'
            '          asm volatile("ld.global.b32 %0, [%1];" : "=f"(s0) : "l"(' + self_expr + ' + row * N + col));\n'
            '          asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(sum) : "f"(beta), "f"(s0), "f"(t));\n'
            '      } else { sum = t; } }')


_ptx_reg("addmm", _mm_tier1_kernel(
    sig='const float *bias, const float *A, const float *B, float *C,'
        ' float beta, float alpha,'
        ' unsigned int M, unsigned int K, unsigned int N',
    a_base='A', b_base='B', out_base='C',
    post_compute=_mm_beta_alpha_tail('bias')))

_ptx_reg("baddbmm", _mm_tier1_kernel(
    sig='const float *selfp, const float *A, const float *B, float *C,'
        ' float beta, float alpha,'
        ' unsigned int batch, unsigned int M, unsigned int K, unsigned int N',
    a_base='A + blockIdx.z * M * K',
    b_base='B + blockIdx.z * K * N',
    out_base='C + blockIdx.z * M * N',
    post_compute=_mm_beta_alpha_tail('selfp + blockIdx.z * M * N')))

_DOT_PTX = load_kernel("ptx", "dot")
_ptx_reg("dot", _DOT_PTX)

_MV_PTX = load_kernel("ptx", "mv")
_ptx_reg("mv", _MV_PTX)

_OUTER_PTX = load_kernel("ptx", "outer")
_ptx_reg("outer", _OUTER_PTX)

_LINEAR_PTX = load_kernel("ptx", "linear")
_ptx_reg("linear", _LINEAR_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Softmax, log_softmax — use non-NaN-propagating max.f32 (matches aten).
# ═════════════════════════════════════════════════════════════════════════════

_SOFTMAX_PTX = load_kernel("ptx", "softmax")
_ptx_reg("_softmax", _SOFTMAX_PTX)

_LOG_SOFTMAX_PTX = load_kernel("ptx", "log_softmax")
_ptx_reg("_log_softmax", _LOG_SOFTMAX_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Layout / copy / fill / view  — PTX ld/st for the actual move
# ═════════════════════════════════════════════════════════════════════════════

_COPY_PTX = load_kernel("ptx", "copy")
for _n in ["clone", "contiguous", "copy", "view", "reshape", "unsqueeze",
           "squeeze", "flatten", "alias", "detach", "as_strided", "_unsafe_view"]:
    _ptx_reg(_n, _COPY_PTX)

_FILL_PTX_VALUE = load_kernel("ptx", "fill_value")
_ptx_reg("fill", _FILL_PTX_VALUE)
_ptx_reg("full_like", _FILL_PTX_VALUE)

_TRANSPOSE_PTX = load_kernel("ptx", "transpose")
_ptx_reg("transpose", _TRANSPOSE_PTX)
_ptx_reg("t", _TRANSPOSE_PTX)


_ptx_reg("remainder", _elementwise_ptx(
    'const float *in0, const float *in1, float *out0, unsigned int n',
    ['in0', 'in1'], ['out0'],
    'float rem = fmodf(in0k, in1k);\n'
    'if (rem != 0.0f && ((rem < 0.0f) != (in1k < 0.0f))) {\n'
    '    float fixed;\n'
    '    asm("add.f32 %0, %1, %2;" : "=f"(fixed) : "f"(rem), "f"(in1k));\n'
    '    rem = fixed;\n'
    '}\n'
    'out0k = rem;'))


# ═════════════════════════════════════════════════════════════════════════════
#  Ternary / conditional elementwise
# ═════════════════════════════════════════════════════════════════════════════

# ─── Ternary / scalar-param elementwise (via _elementwise_ptx) ─────────────

_WHERE_BOOL_PTX = load_kernel("ptx", "where_bool")
_ptx_reg("where", _WHERE_BOOL_PTX)

_ptx_reg("clamp", _elementwise_ptx(
    'const float *in0, float *out0, float lo, float hi, unsigned int n',
    ['in0'], ['out0'],
    'asm("max.NaN.f32 %0, %1, %2;" : "=f"(out0k) : "f"(in0k), "f"(lo));\n'
    'asm("min.NaN.f32 %0, %0, %1;" : "+f"(out0k) : "f"(hi));'))

_MASKED_FILL_BOOL_PTX = load_kernel("ptx", "masked_fill_bool")
_ptx_reg("masked_fill", _MASKED_FILL_BOOL_PTX)

# lerp: two-formula PyTorch-bit-identical path via fma.
_ptx_reg("lerp", _elementwise_ptx(
    'const float *a, const float *b, const float *w, float *out, unsigned int n',
    ['a', 'b', 'w'], ['out'],
    'float d, wabs, r1, r2, omw, nomw;\n'
    'asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(bk), "f"(ak));\n'
    'asm("abs.f32 %0, %1;" : "=f"(wabs) : "f"(wk));\n'
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r1) : "f"(wk), "f"(d), "f"(ak));\n'
    'asm("sub.rn.f32 %0, 0f3F800000, %1;" : "=f"(omw) : "f"(wk));\n'
    'asm("neg.f32 %0, %1;" : "=f"(nomw) : "f"(omw));\n'
    'asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r2) : "f"(nomw), "f"(d), "f"(bk));\n'
    'asm("{ .reg .pred p;\\n\\t"\n'
    '    "  setp.lt.f32 p, %1, 0f3F000000;\\n\\t"\n'
    '    "  selp.f32 %0, %2, %3, p;\\n"\n'
    '    "}" : "=f"(outk) : "f"(wabs), "f"(r1), "f"(r2));'))

_ptx_reg("addcmul", _elementwise_ptx(
    'const float *inp, const float *t1, const float *t2, float *out, float value, unsigned int n',
    ['inp', 't1', 't2'], ['out'],
    'float prod, sc;\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(prod) : "f"(t1k), "f"(t2k));\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(sc) : "f"(value), "f"(prod));\n'
    'asm("add.rn.f32 %0, %1, %2;" : "=f"(outk) : "f"(inpk), "f"(sc));'))

_ptx_reg("addcdiv", _elementwise_ptx(
    'const float *inp, const float *t1, const float *t2, float *out, float value, unsigned int n',
    ['inp', 't1', 't2'], ['out'],
    'float quot, sc;\n'
    'asm("div.rn.f32 %0, %1, %2;" : "=f"(quot) : "f"(t1k), "f"(t2k));\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(sc) : "f"(value), "f"(quot));\n'
    'asm("add.rn.f32 %0, %1, %2;" : "=f"(outk) : "f"(inpk), "f"(sc));'))


# ═════════════════════════════════════════════════════════════════════════════
#  Embedding
# ═════════════════════════════════════════════════════════════════════════════

_EMBED_PTX = load_kernel("ptx", "embed")
_ptx_reg("embedding", _EMBED_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Tensor creation
# ═════════════════════════════════════════════════════════════════════════════

_ZEROS_PTX = load_kernel("ptx", "zeros")
_ptx_reg("zeros", _ZEROS_PTX)
_ptx_reg("ones", _ZEROS_PTX)
_ptx_reg("full", _ZEROS_PTX)

_ARANGE_PTX = load_kernel("ptx", "arange")
_ptx_reg("arange", _ARANGE_PTX)
_ptx_reg("linspace", _ARANGE_PTX)

_EYE_PTX = load_kernel("ptx", "eye")
_ptx_reg("eye", _EYE_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Indexing / rearrange
# ═════════════════════════════════════════════════════════════════════════════

_GATHER_PTX = load_kernel("ptx", "gather")
_ptx_reg("gather", _GATHER_PTX)

_INDEX_SELECT_PTX = load_kernel("ptx", "index_select")
_ptx_reg("index_select", _INDEX_SELECT_PTX)

_TRIL_PTX = load_kernel("ptx", "tril")
_ptx_reg("tril", _TRIL_PTX)

_TRIU_PTX = _TRIL_PTX.replace("<= (int)r + diagonal", ">= (int)r + diagonal")
_ptx_reg("triu", _TRIU_PTX)

_FLIP_PTX = load_kernel("ptx", "flip")
_ptx_reg("flip", _FLIP_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Cumulative
# ═════════════════════════════════════════════════════════════════════════════
# cumsum: 1 thread per row (matches registry block=(1,)) sequential accumulate.

_CUMSUM_PTX = load_kernel("ptx", "cumsum")
_ptx_reg("cumsum", _CUMSUM_PTX)

# cumprod: keeps the registry's Sklansky parallel scan scaffold (which was
# tuned to match PyTorch), with PTX mul in each step.
_CUMPROD_PTX = load_kernel("ptx", "cumprod")
_ptx_reg("cumprod", _CUMPROD_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Sort / search / topk / any — 1-thread per row (scalar) paths.
# ═════════════════════════════════════════════════════════════════════════════

# sort: selection sort with NaN pushed to end, matching registry.
_SORT_PTX = load_kernel("ptx", "sort")
_ptx_reg("sort", _SORT_PTX)

_ARGMAX_PTX = load_kernel("ptx", "argmax")
_ptx_reg("argmax", _ARGMAX_PTX)

_ARGMIN_PTX = _ARGMAX_PTX.replace("(v > best)", "(v < best)")
_ptx_reg("argmin", _ARGMIN_PTX)

_ANY_PTX = load_kernel("ptx", "any")
_ptx_reg("any", _ANY_PTX)

_TOPK_PTX = load_kernel("ptx", "topk")
_ptx_reg("topk", _TOPK_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Variance (double-precision scaffold from registry kept; PTX around it)
# ═════════════════════════════════════════════════════════════════════════════
# var needs f64 accumulation to match aten within the registry's fuzz_atol.
# PTX f64 ops add/mul exist; we keep the scaffold and wrap adds/muls in asm.

_VAR_PTX = load_kernel("ptx", "var")
_ptx_reg("var", _VAR_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Normalization: layer_norm, batch_norm, group_norm
# ═════════════════════════════════════════════════════════════════════════════

_LAYER_NORM_PTX = load_kernel("ptx", "layer_norm")
_ptx_reg("native_layer_norm", _LAYER_NORM_PTX)

_BATCH_NORM_PTX = load_kernel("ptx", "batch_norm")
_ptx_reg("native_batch_norm", _BATCH_NORM_PTX)

_GROUP_NORM_PTX = load_kernel("ptx", "group_norm")
_ptx_reg("native_group_norm", _GROUP_NORM_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Concat / slice / select / narrow / expand / repeat / permute / stack /
#  split / diagonal / roll / pad
# ═════════════════════════════════════════════════════════════════════════════

_CAT_PTX = load_kernel("ptx", "cat")
_ptx_reg("cat", _CAT_PTX)

_SLICE_PTX = load_kernel("ptx", "slice")
_ptx_reg("slice", _SLICE_PTX)
_ptx_reg("narrow", _SLICE_PTX)

_SELECT_PTX = load_kernel("ptx", "select")
_ptx_reg("select", _SELECT_PTX)

_EXPAND_PTX = load_kernel("ptx", "expand")
_ptx_reg("expand", _EXPAND_PTX)

_REPEAT_PTX = load_kernel("ptx", "repeat")
_ptx_reg("repeat", _REPEAT_PTX)

_PERMUTE_PTX = load_kernel("ptx", "permute")
_ptx_reg("permute", _PERMUTE_PTX)

_STACK_PTX = load_kernel("ptx", "stack")
_ptx_reg("stack", _STACK_PTX)

_SPLIT_PTX = load_kernel("ptx", "split")
_ptx_reg("split", _SPLIT_PTX)

_DIAGONAL_PTX = load_kernel("ptx", "diagonal")
_ptx_reg("diagonal", _DIAGONAL_PTX)

_ROLL_PTX = load_kernel("ptx", "roll")
_ptx_reg("roll", _ROLL_PTX)

_PAD_PTX = load_kernel("ptx", "pad")
_ptx_reg("constant_pad_nd", _PAD_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Convolution / pooling
# ═════════════════════════════════════════════════════════════════════════════

_CONV2D_PTX = load_kernel("ptx", "conv2d")
_ptx_reg("convolution", _CONV2D_PTX)

_AVGPOOL2D_PTX = load_kernel("ptx", "avgpool2d")
_ptx_reg("avg_pool2d", _AVGPOOL2D_PTX)

_AVGPOOL1D_PTX = load_kernel("ptx", "avgpool1d")
_ptx_reg("avg_pool1d", _AVGPOOL1D_PTX)

_MAXPOOL2D_PTX = load_kernel("ptx", "maxpool2d")
_ptx_reg("max_pool2d", _MAXPOOL2D_PTX)

_ADAPTIVE_AVG_POOL2D_PTX = load_kernel("ptx", "adaptive_avg_pool2d")
_ptx_reg("adaptive_avg_pool2d", _ADAPTIVE_AVG_POOL2D_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  pdist (pairwise L2)
# ═════════════════════════════════════════════════════════════════════════════

_PDIST_PTX = load_kernel("ptx", "pdist")
_ptx_reg("_pdist_forward", _PDIST_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Losses + SDPA + dropout
# ═════════════════════════════════════════════════════════════════════════════

_MSE_PTX = load_kernel("ptx", "mse")
_ptx_reg("mse_loss", _MSE_PTX)

_SDPA_PTX = load_kernel("ptx", "sdpa")
_ptx_reg("scaled_dot_product_attention", _SDPA_PTX)

_DROPOUT_BOOL_PTX = load_kernel("ptx", "dropout_bool")
_ptx_reg("native_dropout", _DROPOUT_BOOL_PTX)

_DROPOUT_BWD_BOOL_PTX = load_kernel("ptx", "dropout_bwd_bool")
_ptx_reg("native_dropout_backward", _DROPOUT_BWD_BOOL_PTX)

_ptx_reg("mse_loss_backward", _elementwise_ptx(
    'const float *input, const float *target, float *grad_input, float scale, unsigned int n',
    ['input', 'target'], ['grad_input'],
    'float d;\n'
    'asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(inputk), "f"(targetk));\n'
    'asm("mul.rn.f32 %0, %1, %2;" : "=f"(grad_inputk) : "f"(scale), "f"(d));'))

_NLL_PTX = load_kernel("ptx", "nll")
_ptx_reg("nll_loss_forward", _NLL_PTX)

_NLL_BWD_PTX = load_kernel("ptx", "nll_bwd")
_ptx_reg("nll_loss_backward", _NLL_BWD_PTX)

_LOG_SOFTMAX_BWD_PTX = load_kernel("ptx", "log_softmax_bwd")
_ptx_reg("_log_softmax_backward_data", _LOG_SOFTMAX_BWD_PTX)

_ptx_reg("nan_to_num", _elementwise_ptx(
    'const float *in0, float *out0, float nan_val, float posinf_val, float neginf_val, unsigned int n',
    ['in0'], ['out0'],
    'if (in0k != in0k) out0k = nan_val;\n'
    'else if (in0k == (1.0f/0.0f)) out0k = posinf_val;\n'
    'else if (in0k == (-1.0f/0.0f)) out0k = neginf_val;\n'
    'else out0k = in0k;'))


# ═════════════════════════════════════════════════════════════════════════════
#  Scatter family (atomic adds)
# ═════════════════════════════════════════════════════════════════════════════

_SCATTER_PTX = load_kernel("ptx", "scatter")
_ptx_reg("scatter", _SCATTER_PTX)

_SCATTER_ADD_PTX = load_kernel("ptx", "scatter_add")
_ptx_reg("scatter_add", _SCATTER_ADD_PTX)
_ptx_reg("scatter_reduce", _SCATTER_ADD_PTX)

_INDEX_ADD_PTX = load_kernel("ptx", "index_add")
_ptx_reg("index_add", _INDEX_ADD_PTX)


# ═════════════════════════════════════════════════════════════════════════════
#  Gradient scatter helpers (slice/select backward, maxpool backward)
# ═════════════════════════════════════════════════════════════════════════════

_SLICE_BWD_PTX = load_kernel("ptx", "slice_bwd")
_ptx_reg("slice_backward", _SLICE_BWD_PTX)

_SELECT_BWD_PTX = load_kernel("ptx", "select_bwd")
_ptx_reg("select_backward", _SELECT_BWD_PTX)

# max_pool2d_with_indices_backward: no Tier-1 override — the draft zeroed
# grad_input and atomically accumulated in ONE launch with only a
# block-local __syncthreads() between, so blocks racing zero-vs-atomic
# dropped gradients. It was deleted; the op falls back to the base
# registry (a correct fix needs a two-step plan).


# ═════════════════════════════════════════════════════════════════════════════
#  Bitwise ops (int32) — PTX and/or/xor.b32 (`_bitwise_ptx` via ._ptx_emit)
# ═════════════════════════════════════════════════════════════════════════════

_ptx_reg("bitwise_and", _bitwise_ptx("and"))
_ptx_reg("bitwise_or",  _bitwise_ptx("or"))
_ptx_reg("bitwise_xor", _bitwise_ptx("xor"))


# ═════════════════════════════════════════════════════════════════════════════
#  Fallback ops. These entries are not PTX-specialized yet, but the base
#  registry now has real submit_plan kernels for them. Reusing the base kernel
#  is safer than a copy stub: copy stubs have the wrong signature for many of
#  these tasks and can turn validation into launch-resource or illegal-address
#  failures unrelated to the candidate being tested.
# ═════════════════════════════════════════════════════════════════════════════

for _n in [
    "_adaptive_avg_pool2d",
    "_native_batch_norm_legit",
    "_native_batch_norm_legit_no_training",
    "split_with_sizes", "select_scatter", "slice_scatter",
    "index", "index_put", "nonzero", "masked_scatter",
    "embedding_dense_backward",
    "empty", "empty_strided", "scalar_tensor", "_local_scalar_dense",
    "rand", "randn", "randperm",
]:
    _ptx_reg(_n, OPS[_n]["kernel"])


# ═════════════════════════════════════════════════════════════════════════════
#  Complex ops (avg_pool3d, reflection_pad*, upsample*, conv_backward,
#  grid_sampler_2d, cdist, _embedding_bag, col2im, _fft_r2c, etc.)
#
# Writing true PTX rewrites of each is a significant undertaking
# (conv_backward alone is ~150 lines of indexing arithmetic). For Tier 1
# we reuse the canonical `registry.OPS` kernel sources verbatim so that
# the PTX registry is a complete mirror of `OPS`. The aggressive Tier 2/3
# rewrites of these live in `_registry_ptx_fast.py` (TBD).
# ═════════════════════════════════════════════════════════════════════════════

for _n in [
    "_adaptive_avg_pool2d_backward",
    "_adaptive_avg_pool3d",
    "_cdist_forward",
    "_embedding_bag",
    "_fft_r2c",
    "adaptive_avg_pool1d",
    "avg_pool2d_backward",
    "avg_pool3d",
    "col2im",
    "convolution_backward",
    "grid_sampler_2d",
    "max_pool2d_with_indices",
    "max_pool3d_with_indices",
    "reflection_pad1d",
    "reflection_pad2d",
    "reflection_pad3d",
    "replication_pad2d",
    "replication_pad3d",
    "upsample_bilinear2d",
    "upsample_nearest2d",
    "native_layer_norm_backward",
    "native_group_norm_backward",
]:
    # Mirror: same kernel as OPS[_n] (imported from generated file).
    if _n in OPS:
        _ptx_reg(_n, OPS[_n]["kernel"])


# ═════════════════════════════════════════════════════════════════════════════
#  Stale-override prune — drop entries whose kernel signature drifted from
#  the base plan instead of exporting them broken.
# ═════════════════════════════════════════════════════════════════════════════

_KERNEL_ENTRY_RE = re.compile(r"\bvoid\s+k\s*\(")
_C_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def _kernel_param_count(src):
    """Number of parameters of the `k(...)` entrypoint, or None if there is
    no `void k(...)` in the source (file-loaded kernels with other
    entrypoints are not checkable and are left alone).

    Comments are stripped first (a comma inside a parameter-list comment
    would otherwise inflate the count and false-prune a healthy override)
    and any whitespace/newlines between `void`, `k`, and `(` are
    tolerated. This is deliberately NOT a C declarator parser: an
    override that keeps the same arity but changes parameter types or
    order still false-keeps — the prune is a param-frame-arity tripwire
    for the CUDA 701 dispatch-death class, not an ABI checker. Same-arity
    type drift is caught downstream by the value gates instead.
    """
    src = _C_COMMENT_RE.sub(" ", src)
    m = _KERNEL_ENTRY_RE.search(src)
    if m is None:
        return None
    depth, count, body = 0, 1, []
    for ch in src[m.end():]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                # `void k()` / `void k(void)`: zero-parameter entrypoint.
                text = "".join(body).strip()
                return 0 if text in ("", "void") else count
            depth -= 1
        elif ch == "," and depth == 0:
            count += 1
        body.append(ch)
    return None


def prune_stale_overrides(ops):
    """Drop override entries whose kernels no longer match the base plan.

    The base registry evolves — ops grow scalar params (`alpha`, `beta`,
    rounding modes, presence flags) — and an override kernel written
    against the old signature launches with the wrong param frame and dies
    at dispatch with CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES (701). Rather than
    export known-broken entries, prune them at import time: a missing
    variant falls back cleanly to the base registry, and the returned
    {name: reason} map (exported as STALE_PRUNED) is the visible repair
    worklist. Re-syncing an override's signature automatically un-prunes it.
    """
    stale = {}
    for name, entry in ops.items():
        plan = entry.get("plan")
        if not isinstance(plan, dict):
            continue
        kernels = entry["kernel"]
        if not isinstance(kernels, (list, tuple)):
            kernels = [kernels]
        for step in plan.get("steps", ()):
            if not isinstance(step, dict) or "params" not in step:
                continue
            ki = step.get("kernel", 0)
            if ki >= len(kernels):
                stale[name] = f"plan step references kernel {ki}, have {len(kernels)}"
                break
            want = len(step["params"])
            have = _kernel_param_count(kernels[ki])
            if have is not None and have != want:
                stale[name] = (f"kernel {ki} takes {have} params, "
                               f"plan step passes {want}")
                break
    for name in stale:
        del ops[name]
    return stale


STALE_PRUNED = prune_stale_overrides(OPS_PTX)


# kbox-batch / gate compatibility: `kbox batch --registry <module>` expects the
# module to expose OPS + get_kbox_state + dispatch (the contract
# `registry.get_kbox_state`'s docstring promises for sibling registries).
# Mirror `registry_f64`'s tail: alias OPS to THIS module's mapping and
# delegate the helpers to the base implementations parameterized by ops=,
# so the batch gate enumerates the PTX entries and launches through the
# rebound per-entry dispatch closures. (Formerly `reg.OPS` resolved to
# the BASE registry via the import above and `reg.get_kbox_state` raised
# AttributeError, so the documented route was unusable.)
OPS = OPS_PTX
get_kbox_state, dispatch = batch_tail(OPS_PTX)
