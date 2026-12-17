"""FP64 reference registry — clones base OPS and converts kernels f32 -> f64.

Mirrors the `_registry_ptx.py` pattern (clone every field from `OPS[name]`,
swap the kernel) but produces **double-precision** kernels. Crucially it
*reuses the base registry's input generators and aten references* rather than
duplicating them. The f64 mode (see ``kernelbox/ref_kernels/aten_tasks.py``
-> ``_f64_inputs``) upcasts the base f32 problem inputs to f64 and runs the
reference + comparison in f64, so the only thing this file owns is the f64
KERNEL. This module is the auto-generated breadth pass over the whole base
registry; the hand-tuned interactive f64 scripts left with the task platform
(kbox-arena).

Validation is TWO-TIER:
- `kbox_fp64_sweep.py` (submit_plan path; it left with the task platform and
  is now `kbox-arena:studio/kernelbox/scripts/kbox_fp64_sweep.py`) validates
  ops whose resolved plan is context-free (uses only built-in runtime vars). It is bit-exact for
  elementwise ops and reports the rest as SKIP(ctx).
- The registry-context gate (`kbox batch --registry --precision f64`) validates
  EVERY op — including multi-source/broadcast/param-heavy ops whose plan
  references registry params/derived (TOPK_AXIS, RED_AXIS, d0, ...). Those run
  through the hidden module's launch_context, which the submit_plan sweep cannot
  supply. The multi-source + __int_as_float ops recovered here are validated
  on that gate, not the sweep.
"""
from __future__ import annotations

import re

from .registry import OPS
from ._variant_common import batch_tail, variant_entry

OPS_F64: dict[str, dict] = {}

# Math intrinsics that take an `f` suffix in single precision (expf -> exp …).
# Longest-first so e.g. `atan2f` is rewritten before `atanf` can match.
_F32_FUNCS = [
    "exp2", "expm1", "exp", "log1p", "log10", "log2", "log", "sqrt", "rsqrt",
    "cbrt", "sincos", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "atan2", "asin", "acos", "atan", "sin", "cos", "tan", "erfc", "erf",
    "pow", "fabs", "fmax", "fmin", "floor", "ceil", "trunc", "nearbyint",
    "rint", "round", "copysign", "fmod", "hypot", "lgamma", "tgamma", "fma",
    "ldexp", "scalbn", "remainder", "fdim", "logb",
]

# Tokens that mean a kernel can't be mechanically converted to f64: f32
# bit-pattern reinterpretations (operate on 32-bit storage) and vector/half
# types (no clean double analogue). A kernel containing any of these is skipped
# rather than silently mangled — `_PRE_CONVERT` can pre-rewrite specific ops
# (e.g. SDPA's TF32 sim) so the residue is gone before this check.
_F64_UNSAFE_TOKENS = ("__int_as_float", "float2", "float4", "__half", "__nv_bfloat16")


def _to_f64(src: str) -> str:
    """Best-effort f32 -> f64 source rewrite. Failures are caught by validation
    (compile error or numeric mismatch), so an imperfect rewrite is safe."""
    # float literals: `1.0f` -> `1.0`, `1e-3f` -> `1e-3`, `.5f` -> `.5`
    src = re.sub(r'(?<![\w.])(\d+\.?\d*(?:[eE][+-]?\d+)?)[fF]\b', r'\1', src)
    src = re.sub(r'(?<![\w.])(\.\d+(?:[eE][+-]?\d+)?)[fF]\b', r'\1', src)
    # single-precision intrinsics -> double (expf( -> exp()
    for fn in sorted(_F32_FUNCS, key=len, reverse=True):
        src = re.sub(rf'\b{fn}f\s*\(', f'{fn}(', src)
    # `__`-prefixed fast f32 intrinsics: the `\bfoof\b` rule above can't reach
    # them (the `__` prefix / `_rn` suffix defeat the word boundary). The fused
    # multiply-add `__fmaf_rn` has a clean double analogue (`fma`); any OTHER
    # residual fast intrinsic is caught by the fail-safe in `_f64_reg` so it
    # can never silently compute in single precision.
    src = src.replace("__fmaf_rn(", "fma(")
    # the scalar `float` type -> `double` (word boundary leaves float2/4 alone)
    src = re.sub(r'\bfloat\b', 'double', src)
    return src


# A `__`-prefixed fast SINGLE-precision intrinsic surviving conversion (e.g.
# `__expf(`, `__fdividef(`, `__fadd_rn(`) means the "f64" kernel would silently
# run that op in f32. `_f64_reg` skips any kernel still matching this. The two
# alternatives end either in `f(` or in `__f…_r[nzud](`; double fast intrinsics
# (`__dadd_rn`, …) start with `__d` and are never produced here.
_RESIDUAL_F32_INTRINSIC = re.compile(r'__\w*f\s*\(|__f\w*_r[nzud]\s*\(')


# f32 ±inf/NaN bit-pattern sentinels are used as reduction identities in
# amax/amin/pooling/scatter/topk (e.g. __int_as_float(0xff800000) == -inf as the
# max-reduction identity). Those 32-bit patterns are meaningless at f64, so map
# the known ones to exact DOUBLE sentinels BEFORE the unsafe-token guard, so
# these ops convert cleanly. __longlong_as_double survives _to_f64 untouched (no
# float token, no f-suffixed intrinsic) and passes both guards. Any UNRECOGNISED
# __int_as_float(...) is left intact and safely bails out at the unsafe check.
_INT_AS_FLOAT_F64 = {
    "0xff800000": "__longlong_as_double(0xfff0000000000000ULL)",  # -inf (max identity)
    "0x7f800000": "__longlong_as_double(0x7ff0000000000000ULL)",  # +inf (min identity)
    "0x7fffffff": "__longlong_as_double(0x7ff8000000000000ULL)",  # NaN
    "0x7fc00000": "__longlong_as_double(0x7ff8000000000000ULL)",  # qNaN
}


def _int_as_float_to_f64(src: str) -> str:
    def _repl(m):
        const = m.group(1).lower().rstrip("u")
        return _INT_AS_FLOAT_F64.get(const, m.group(0))
    return re.sub(r"__int_as_float\s*\(\s*(0x[0-9a-fA-F]+[uU]?)\s*\)", _repl, src)


def _is_float_op(entry: dict) -> bool:
    """Only ops with at least one float32 tensor input get an f64 variant —
    int/index/bool ops have no meaningful double precision."""
    for spec in (entry.get("tensors") or ()):
        if getattr(spec, "dtype", "") == "float32":
            return True
    return False


def _strip_tf32(src: str) -> str:
    """SDPA's f32 reference simulates TF32 (the `kbox_tf32` helper rounds Q/K
    mantissas to 10 bits) to match torch's fp32 SDPA, which runs the QK matmul
    on TF32 tensor cores. torch's *f64* SDPA uses full precision, so the f64
    variant must do a full-precision QK — drop the helper + its calls. Without
    this the f64 kernel is ~0.012 off torch-f64; with it, ~1e-13 (matmul floor)."""
    if 'extern "C"' in src:
        src = src[src.index('extern "C"'):]   # drop the kbox_tf32 helper def
    return src.replace("kbox_tf32(", "(")      # identity-ize the calls


# Per-op source transform applied to the f32 kernel BEFORE f32->f64 conversion.
# Lets a few ops opt out of an f32-only simulation that is wrong at f64. Keep
# this tiny and documented — most ops need nothing here.
_PRE_CONVERT: dict[str, "callable[[str], str]"] = {
    "scaled_dot_product_attention": _strip_tf32,
}


# Ops whose f64 conversion is known-unsafe (f32 bit-pattern intrinsics like
# __int_as_float for ±inf identities, half/vector types, etc.) or that fail f64
# validation and need per-op work. The kbox_fp64_sweep validates everything
# else (elementwise bit-exact, accumulation ops within the FP32+bits bar).
#
# NOTE: the 5 backward kernels formerly skipped here (mse_loss_backward,
# {avg,_adaptive_avg,max}_pool2d*_backward, _log_softmax_backward_data) were
# NOT intrinsically hard — they were blocked by a latent dtype bug in their
# base `expected` refs, which synthesized an internal grad/template tensor at
# the default f32 dtype (e.g. `torch.ones(1)`) or passed an explicit
# `torch.float32` arg, so the f64-upcast inputs hit a Float/Double mismatch.
# Making those refs follow the problem dtype (`dtype=t.<input>.dtype`) is a
# no-op at f32 and unblocks them at f64. SDPA was likewise unblocked via a
# `_PRE_CONVERT` hook (its f32 ref simulates TF32, wrong at f64 — see
# `_strip_tf32`). Only 1 op below remains genuinely hard.
_SKIP: set[str] = {
    # finite inputs ARE bit-exact at f64 (max_abs ~7e-15), but 68/358 special-value
    # (inf/nan) cases diverge from torch's NaN/inf semantics. Follow-up: match
    # torch's special-value handling in the kernel (not a precision issue).
    "_fused_rms_norm",
}


def _split_f64_incompatible_variants(base):
    """Partition base semantic variants into (kept, skipped-tag->reason).

    The matmul family declares `*_out_dtype_float32` variants pinning
    out_dtype=float32 — the f16/bf16 -> f32 accumulation path. At precision=f64
    the inputs become float64 and aten ITSELF rejects the call ("out_dtype must
    be the same as input dtype or fp32 for fp16/bf16 inputs"), so the variant
    has no f64 analogue: it must be skipped, not failed. The skip is LOUD, not
    silent: skipped tags land in entry["skip_variants"], the gate
    (kernelbox/tools/kbox_batch.py) prints a SKIP line per variant and records
    them in the manifest row's `variants_skipped_not_applicable` field.
    """
    variants = tuple(base.get("semantic_variants") or ())
    kept, skipped = [], {}
    for idx, spec in enumerate(variants):
        args = dict(spec.get("argument_variants") or {})
        if args.get("out_dtype") == "float32":
            tag = str(spec.get("tag") or f"variant_{idx}")
            skipped[tag] = (
                "pins out_dtype=float32; aten rejects float64 inputs with a "
                "float32 out_dtype (f16/bf16-only path) — no f64 analogue")
        else:
            kept.append(spec)
    return tuple(kept), skipped


def _view_dtype_f64(entry) -> None:
    """float64 storage viewed as int32 has TWO 4-byte words per element.

    The base op's reference (`aten.view.dtype(x, int32)`) returns n int32 words
    for an n-element float32 input but 2n for float64, so the mechanically
    converted kernel under-launches and under-allocates by 2x (the gate fails
    on shape (n,) != (2n,)). Same bit-copy kernel, but launch/copy/allocate
    2*n words via a plan var so the variant stays meaningfully exercised at
    f64 (double bit patterns round-trip exactly) instead of being skipped.
    """
    plan = entry["plan"]  # deepcopy owned by this f64 entry — safe to mutate
    plan_vars = dict(plan.get("vars") or {})
    plan_vars["VIEW_DTYPE_WORDS"] = "2*n"
    plan["vars"] = plan_vars
    step = plan["steps"][0]
    step["threads"] = "VIEW_DTYPE_WORDS"
    for param in step.get("params", []):
        if isinstance(param, dict) and param.get("expr") == "n":
            param["expr"] = "VIEW_DTYPE_WORDS"
    entry["outputs"] = lambda d: ["int32;n=VIEW_DTYPE_WORDS"]


# Per-op transform applied to the F64 ENTRY after kernel conversion + plan
# ownership, before publication. For ops whose f64 semantics differ
# structurally from a mechanical f32->f64 swap (itemsize-dependent shapes).
_POST_CONVERT: dict[str, "callable[[dict], None]"] = {
    "view_dtype": _view_dtype_f64,
}


def _f64_reg(name: str) -> None:
    base = OPS[name]
    if name in _SKIP or not _is_float_op(base):
        return
    from .registry_dsl import registry_candidate
    try:
        cand = registry_candidate(name, base)
    except Exception:
        return
    raw = cand["kernel_source"]
    inner = raw["source"] if isinstance(raw, dict) else raw
    # Normalize to a list of source strings. Multi-source (path/broadcast) ops
    # carry a list here; each element is an independent kernel that converts with
    # the SAME mechanical transform, so handle them per-element instead of
    # Bailing (this is what regressed OPS_F64 from ~216 to 171 after
    # expanded variants into multi-source kernels).
    if isinstance(inner, str):
        sources, was_list = [inner], False
    elif isinstance(inner, (list, tuple)):
        sources, was_list = [], True
        for s in inner:
            s = s["source"] if isinstance(s, dict) else s
            if not isinstance(s, str):
                return  # nested non-string source needs per-op f64 handling
            sources.append(s)
    else:
        return
    pre = _PRE_CONVERT.get(name)
    converted_sources = []
    for s in sources:
        if pre is not None:
            s = pre(s)                       # e.g. strip TF32 sim, wrong at f64
        s = _int_as_float_to_f64(s)          # ±inf/NaN f32 bit-sentinels -> f64
        if any(tok in s for tok in _F64_UNSAFE_TOKENS):
            return  # f32-bit-pattern / vector / half code doesn't convert cleanly
        c = _to_f64(s)
        if _RESIDUAL_F32_INTRINSIC.search(c):
            return  # an unhandled fast f32 intrinsic would silently run in f32
        converted_sources.append(c)
    converted = converted_sources if was_list else converted_sources[0]
    entry = variant_entry(base, kernel=converted, plan=cand["plan"],
                          defines=cand.get("defines", base.get("defines")))
    # Drop variants that have no f64 analogue (out_dtype=float32 pins) and
    # record them so the gate skips their exact-cases loudly (manifest field
    # `variants_skipped_not_applicable`), never silently.
    kept_variants, skipped_variants = _split_f64_incompatible_variants(base)
    if skipped_variants:
        entry["semantic_variants"] = kept_variants
        entry["skip_variants"] = skipped_variants
    # The kernel signature is now double; any float32 scalar plan param must
    # become float64 too, or the launcher passes 4 bytes where the kernel reads
    # 8 (corruption — e.g. sub_scalar read max_abs=1e8 before this).
    # variant_entry owns the nested plan; importing f64 leaves base OPS intact.
    plan = entry["plan"]
    for step in plan.get("steps", []):
        for p in step.get("params", []):
            if isinstance(p, dict) and p.get("scalar") == "float32":
                p["scalar"] = "float64"
    post = _POST_CONVERT.get(name)
    if post is not None:
        post(entry)  # e.g. view_dtype: 2x int32 words per f64 element
    OPS_F64[name] = entry


for _name in list(OPS):
    _f64_reg(_name)


# kbox-batch / gate compatibility: `kbox batch --registry <module> --precision f64`
# expects the module to expose OPS + get_kbox_state + dispatch. Alias OPS_F64 and
# delegate the helpers to the base implementations (parameterized by ops=).
OPS = OPS_F64
get_kbox_state, dispatch = batch_tail(OPS_F64)
