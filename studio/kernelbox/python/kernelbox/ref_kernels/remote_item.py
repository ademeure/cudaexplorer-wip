"""One captured ATen op bound to its registry entry and lowered to a run_cubin@1 item: the registry
half of torch_graph's remote check (``python -m torch_graph kbox <h5> --remote``,
torchgraph/docs/TORCH_GRAPH_TO_KERNELBOX.md §5.1).

:func:`bind` guesses nothing. A ``semantic_variant`` binds only when its own input shapes at the
bound dims equal the captured ones (else addmm's ``[N]`` bias would bind the same-shape path and
read out of bounds) and its CPU reference reproduces every captured output within tolerance.
Anything else is a :class:`Refusal` with a :data:`NEXT_STEP` code.

The captured outputs must be exactly the buffers the entry writes: a pass never claims more than it
checked. A single fp32 output buffer larger than the result (``sum``) is compared whole, its tail
seeded with a NaN sentinel, so writing past the result or skipping an element fails. bf16 binds
against ``OPS_BF16`` with tolerance ``rtol >= 2^-7`` (one bf16 ulp) and its own refusals; fp16
refuses ``dtype``.

:func:`run_item` lowers a :class:`Binding`: the registry CUDA source (the worker compiles it),
the launching plan steps only, dims and context as plan ``vars``, inputs as exact ``raw`` bytes
and one output per captured tensor with its ``expected``. The item's ``n`` is the first input's
element count (``launch_plan.build_expr_context``)."""
from __future__ import annotations

import base64
import contextlib
import itertools
import math
import re
import struct
import sys
import types
from dataclasses import dataclass, field

__all__ = ["Binding", "Refusal", "NEXT_STEP", "SENTINEL_F32",
           "BF16_RTOL_FLOOR", "bind", "run_item", "validate_item",
           "registry_tensor_count", "registry_output_count",
           "item_inline_bytes", "OUTPUT_NAMES"]

# The fp32 quiet NaN the sentinel tail is seeded with and expected as.
SENTINEL_F32 = struct.pack("<I", 0x7FC0BEEF)
# One bf16 ulp: the floor of a bf16 rtol.
BF16_RTOL_FLOOR = 2.0 ** -7
# The bf16 tier's kernels use sm_90 PTX (mul.bf16x2, tanh.bf16x2).
BF16_MIN_SM = 90
_BF16_RTOL_TEXT = "2^-7"
# Named in the refusal that says which outputs the entry does not write.
OUTPUT_NAMES = {
    "native_layer_norm": ("out", "mean", "rstd"),
    "native_layer_norm_backward": ("grad_input", "grad_weight", "grad_bias"),
    "native_batch_norm": ("out", "save_mean", "save_invstd"),
    "native_group_norm": ("out", "mean", "rstd"),
}

# Refusal code -> what the user can do about it today.
NEXT_STEP = {
    "no_registry_kernel":
        "the registry has no CUDA kernel for this op: check it in torch on CPU or your own GPU, "
        "or add and test an entry in kernelbox.ref_kernels.registry",
    "no_launch_plan":
        "the registry entry has no plan step that launches at these shapes "
        "(plan=False, or every step's `when` fails, e.g. a bf16 kernel's "
        "n % 8 == 0): check it in torch, or give the entry a plan for them",
    "dtype":
        "the registry has no kernel of this precision (fp16; bf16 mm, addmm, "
        "bmm) or the entry does not declare this integer dtype: capture in "
        "fp32 (model.float()) to check the op",
    "bf16_variant":
        "the op needs a non-default variant and the bf16 tier's kernels carry "
        "no variant flags: capture in fp32 to check it",
    "bf16_contract":
        "the captured bf16 inputs break the bf16 tier's input contract "
        "(finite, zero or normal, |x| <= 2^32): capture in fp32 to check it",
    "binding_unproven":
        "no registry variant reproduces the captured value on CPU (the "
        "residual is shown): compare the op's literal arguments with the "
        "entry's semantic_variants, or add the missing variant",
    "output_size_mismatch":
        "the registry buffer's size cannot be checked whole against the "
        "capture (smaller than the result, several outputs, bf16, or a "
        "captured NaN the sentinel tail cannot tell from a skipped "
        "element): check this op in torch",
    "multi_output":
        "the registry entry must write every output the op returns "
        "(layer_norm forward: the entry writes out, it must write mean and "
        "rstd too); meanwhile check the op in torch",
    "scalar_arg":
        "a Python number sits where the registry entry takes a tensor, and "
        "the op is not in the scalar table ({add,sub,mul,div}.Tensor): check "
        "it in torch",
    "list_arg":
        "the op takes a list of tensors and is not one the registry lowers "
        "(cat of 2 or 3 tensors): check it in torch",
    "not_in_h5":
        "a tensor this op reads or writes is not in the dump: capture with "
        "record_real_tensors=True and dump with include_params=True",
    "empty":
        "a zero-element tensor: there is nothing to check",
    "too_large":
        "the item's inline bytes exceed the cap: raise --max-inline-mib "
        "(the server takes up to 96 MiB per blob) or wait for staged "
        "uploads (a next step)",
}

# Filled by the launch context itself; a plan var may not carry them.
_AUTO_NAMES = frozenset({"n", "ndim", "rows", "cols", "depth", "shapes",
                         "elements", "num_sms"})
_GLOBAL_RE = re.compile(
    r"__global__\s+(?:__launch_bounds__\([^)]*\)\s*)?void\s+(\w+)")
_SPEC_DTYPES = {"float32": "float32", "float": "float32", "f32": "float32",
                "bfloat16": "bfloat16", "bf16": "bfloat16"}


@dataclass
class Refusal:
    code: str
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}" if self.detail else self.code


@dataclass
class Binding:
    """A proven binding. ``inputs`` are as the kernel sees them (contiguous,
    leading dims folded); ``out_numels`` the registry buffer per output; ``tail``
    output 0's sentinel elements."""
    op: str
    variant: str
    dims: dict
    context: dict
    atol: float
    rtol: float
    cpu_residual: float
    inputs: list = field(repr=False)
    out_numels: list = field(default_factory=list)
    precision: str = "fp32"
    tail: int = 0
    tolerance_rule: str = ""
    out_dtypes: list = field(default_factory=list)
    # None: any SM. The bf16 tier's sm_90 PTX is refused by an L4.
    min_sm: int | None = None
    # A call bool the bound variant's label contradicts (keepdim=True bound to
    # ``..._keepdim_false``): the values are proven equal, only the label differs.
    literal_note: str = ""


def _bool_tag(v: bool) -> str:
    return "true" if v else "false"


def _literal_mismatches(variant: dict, bool_literals: dict) -> list:
    """The call bools a variant's ``argument_variants`` contradicts (only
    "true"/"false" tags count)."""
    av = dict(variant.get("argument_variants") or {})
    return [k for k, v in bool_literals.items()
            if av.get(k) in ("true", "false") and av[k] != _bool_tag(v)]


def _ops():
    from kernelbox.ref_kernels.registry import OPS
    return OPS


def _bf16_ops():
    from kernelbox.ref_kernels._registry_ptx_bf16_safe import OPS_BF16
    return OPS_BF16


def _dsl():
    from kernelbox.ref_kernels import registry_dsl
    return registry_dsl


def registry_output_count(op: str) -> int | None:
    """How many buffers the entry writes (None: no entry, or its lowering fails)."""
    e = _ops().get(op)
    if e is None:
        return None
    try:
        outs = _dsl().registry_candidate(op, e).get("outputs")
    except Exception:
        return None
    return len(outs) if isinstance(outs, list) and outs else 1


def registry_tensor_count(op: str) -> int | None:
    """How many tensors the registry entry of ``op`` takes (None: no entry)."""
    e = _ops().get(op)
    return None if e is None else len(tuple(e.get("tensors") or ()))


def _spec_shape(spec) -> tuple:
    shp = spec.shape
    return tuple(shp) if isinstance(shp, (tuple, list)) else (shp,)


def _fold(spec, t):
    """``t`` at the spec's rank: a flat ``('n',)`` spec takes it flat, a lower rank folds
    leading dims (exact for elementwise and last-dim ops; the value gate proves the rest)."""
    t = t.contiguous()
    shp = _spec_shape(spec)
    if shp == ("n",):
        return t.reshape(-1)
    r = len(shp)
    if r == 0 or r >= t.dim():
        return t
    return t.reshape(-1, *t.shape[t.dim() - r + 1:]) if r > 1 else t.reshape(-1)


def _unify(specs, tensors):
    """Dims from the tensors whose rank matches their spec. A disagreeing (broadcast) tensor is
    skipped, not refused: the shape gate then demands exact shapes."""
    dims: dict = {}
    for spec, t in zip(specs, tensors):
        shp = _spec_shape(spec)
        if len(shp) != t.dim():
            continue               # a variant may shape this one; gated later
        mine = {}
        ok = True
        for sym, v in zip(shp, t.shape):
            v = int(v)
            if isinstance(sym, int):
                ok = ok and sym == v
            elif dims.get(sym, mine.get(sym, v)) != v:
                ok = False
            else:
                mine[sym] = v
        if ok:
            dims.update(mine)
    return dims


@contextlib.contextmanager
def _cpu_factories():
    """Run registry input factories on the CPU: they hardcode CUDA, so a GPU-less host would
    fail every shape gate and a GPU host would allocate. The modules' ``torch`` becomes a proxy
    with a CPU ``Generator``, and a torch function mode maps CUDA devices to the CPU."""
    import torch
    from torch.overrides import TorchFunctionMode

    real = torch

    class _Torch(types.ModuleType):
        def __getattr__(self, name):
            if name == "Generator":
                return lambda *a, **k: real.Generator(device="cpu")
            return getattr(real, name)

    def _cpu(v):
        if isinstance(v, (str, real.device)) and str(v).startswith("cuda"):
            return "cpu"
        return v

    class _Mode(TorchFunctionMode):
        def __torch_function__(self, func, types_, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            if "device" in kwargs:
                kwargs["device"] = _cpu(kwargs["device"])
            if func is real.Tensor.cuda:
                return args[0]
            if func is real.Tensor.to:
                args = tuple(_cpu(a) for a in args)
            return func(*args, **kwargs)

    proxy = _Torch("torch")
    mods = [m for n, m in list(sys.modules.items())
            if n.startswith("kernelbox.ref_kernels.")
            and getattr(m, "torch", None) is real]
    for m in mods:
        m.torch = proxy
    try:
        with _Mode():
            yield
    finally:
        for m in mods:
            m.torch = real


def _variant_shapes(variant, entry, specs, ins, dims):
    if callable(variant.get("inputs_fn")):
        with _cpu_factories():
            made = variant["inputs_fn"]({**entry.get("params", {}), **dims}, 0)
        return [tuple(x.shape) for x in made]
    out = []
    for spec, t in zip(specs, ins):
        shp = _spec_shape(spec)
        if shp == ("n",):
            out.append(tuple(t.shape))
        else:
            out.append(tuple(dims.get(s, -1) if isinstance(s, str) else s
                             for s in shp))
    return out


def _numeric(v):
    if isinstance(v, bool):
        return int(v)
    return v


def _dt(t) -> str:
    return str(t.dtype).replace("torch.", "")


def _precision(inputs, expected):
    """("fp32"|"bf16", None) or (None, Refusal) from the floating dtypes."""
    import torch
    floats = {t.dtype for t in list(inputs) + list(expected)
              if t.dtype.is_floating_point}
    if not floats or floats == {torch.float32}:
        return "fp32", None
    if floats == {torch.bfloat16}:
        return "bf16", None
    other = sorted(str(d).replace("torch.", "") for d in floats)
    return None, Refusal("dtype", f"{'/'.join(other)} tensors (fp32, or bf16 "
                         "through the bf16 tier, only)")


def _bf16_contract(inputs):
    import torch
    tiny = torch.finfo(torch.bfloat16).tiny
    for i, t in enumerate(inputs):
        if not t.dtype.is_floating_point:
            continue
        v = t.float()
        if not bool(torch.isfinite(v).all()):
            return Refusal("bf16_contract", f"input {i} holds inf or NaN")
        a = v.abs()
        if bool(((a > 0) & (a < tiny)).any()):
            return Refusal("bf16_contract", f"input {i} holds a subnormal")
        if bool((a > 2.0 ** 32).any()):
            return Refusal("bf16_contract", f"input {i} holds |x| > 2^32")
    return None


def _missing_outputs_text(op, n_entry, n_capture):
    names = OUTPUT_NAMES.get(op)
    if names and n_capture > n_entry and len(names) >= n_capture:
        wrote = ", ".join(names[:n_entry])
        lack = " and ".join(names[n_entry:n_capture])
        return (f"the capture returns {n_capture} tensors; the registry entry "
                f"writes {wrote} only: it must write {lack} too")
    return (f"the capture returns {n_capture} tensor(s); the registry entry "
            f"writes {n_entry}")


def bind(op: str, inputs: list, expected, *, overload: str | None = None,
         scalar_literal: bool = False, param_values: dict | None = None,
         int_literals=(), bool_literals: dict | None = None):
    """Bind captured op ``op`` (registry name) with its tensor ``inputs`` (call order) and
    captured ``expected`` output(s) to a variant -> :class:`Binding` or :class:`Refusal`.
    ``scalar_literal``: the call also has a Python number; ``param_values``: entry params the
    call fixes; ``int_literals``: ints tried for dims no tensor fixes; ``bool_literals``: bool
    arguments by name, which only break ties on the smallest CPU residual (``sum(x, [0], True)``
    binds ``dim_0_keepdim_true``) and are noted in ``literal_note`` when contradicted."""
    import torch
    exp = list(expected) if isinstance(expected, (list, tuple)) else [expected]
    entry = _ops().get(op)
    if entry is None:
        return Refusal("no_registry_kernel", f"no registry entry {op!r}")
    if not isinstance(entry.get("plan"), dict):
        return Refusal("no_launch_plan", f"registry entry {op!r} has no plan")
    precision, bad = _precision(inputs, exp)
    if bad:
        return bad
    kentry = entry
    if precision == "bf16":
        kentry = _bf16_ops().get(op)
        if kentry is None:
            return Refusal("dtype", f"bfloat16 tensors and no bf16 kernel for "
                           f"{op!r} in the registry's bf16 tier")
        if not isinstance(kentry.get("plan"), dict):
            return Refusal("no_launch_plan", f"the bf16 entry {op!r} has no plan")
    try:
        cand = _dsl().registry_candidate(op, kentry)
    except Exception as e:      # an entry the lowering refuses
        return Refusal("no_launch_plan", f"registry_candidate: {e}")
    outs = cand.get("outputs")
    n_entry = len(outs) if isinstance(outs, list) and outs else 1
    if n_entry != len(exp):
        return Refusal("multi_output", _missing_outputs_text(op, n_entry, len(exp)))
    specs = tuple(entry.get("tensors") or ())
    if len(specs) != len(inputs):
        if scalar_literal and len(inputs) < len(specs):
            return Refusal("scalar_arg", f"{len(inputs)} tensor(s) and a "
                           f"Python number; the entry takes {len(specs)} tensors")
        return Refusal("binding_unproven", f"{len(inputs)} tensor argument(s); "
                       f"the entry takes {len(specs)}")
    for i, (spec, t) in enumerate(zip(specs, inputs)):
        sd = str(getattr(spec, "dtype", "float32"))
        if t.dtype.is_floating_point:
            if sd != "float32":
                return Refusal("dtype", f"input {i} is {_dt(t)}; the entry "
                               f"takes {sd}")
        elif _dt(t) != sd:
            return Refusal("dtype", f"input {i} is {_dt(t)}; the entry "
                           f"takes {sd}")
    for i, t in enumerate(exp):
        if not t.dtype.is_floating_point:
            return Refusal("dtype", f"output {i} is {_dt(t)} (float outputs only)")
    if precision == "bf16":
        bad = _bf16_contract(inputs)
        if bad:
            return bad
        atol = float(kentry.get("atol", 0.05))
        base_rtol = float(kentry.get("rtol") or 1e-5)
        if atol > 0:
            rtol = max(base_rtol, BF16_RTOL_FLOOR)
            rule = (f"bf16 tolerance: rtol >= {_BF16_RTOL_TEXT} (one bf16 ulp; "
                    f"both sides rounded to bf16), atol {atol:g}")
        else:
            rtol = base_rtol
            rule = f"bf16 tolerance: exact entry (atol 0, rtol {rtol:g})"
    else:
        atol = float(entry.get("atol", 1e-5))
        rtol = float(entry.get("rtol", 1e-5))
        rule = f"registry tolerance: atol {atol:g}, rtol {rtol:g}"
    # The CPU reference sees exact values in fp32 (bf16 upcasts exactly).
    ref_inputs = [t.float() if t.dtype == torch.bfloat16 else t for t in inputs]
    wants = [t.float().contiguous().reshape(-1).double() for t in exp]
    best = None
    folded = [_fold(s, t) for s, t in zip(specs, ref_inputs)]
    plain = [t.contiguous() for t in ref_inputs]
    # The folded view first (elementwise and last-dim ops), then the captured shapes as they are.
    for ins in ([folded, plain] if any(a.shape != b.shape for a, b in
                                       zip(folded, plain)) else [folded]):
        got = _try_variants(
            op, entry, kentry, cand, specs, ins, wants, exp, overload,
            atol, rtol, precision, dict(param_values or {}), int_literals,
            dict(bool_literals or {}))
        if isinstance(got, (Binding, Refusal)):
            if isinstance(got, Binding):
                got.tolerance_rule = rule
                if precision == "bf16":
                    got.inputs = [_fold(s, t) if a.shape != t.shape else
                                  t.contiguous().reshape(a.shape)
                                  for s, t, a in zip(specs, inputs, got.inputs)]
            return got
        if got is not None and (best is None or got < best):
            best = got
    return Refusal("binding_unproven",
                   "no variant passes the shape and value gates"
                   + (f" (best CPU residual {best:.3g}, atol {atol:g})"
                      if best is not None else ""))


def _dim_assignments(entry, dims, int_literals, floor=0):
    """The dims to try, all from the capture: tensor shapes, or up to two dims assigned from the
    call's positive ints. Never a variant's context: a vocabulary smaller than the captured
    indices runs the CPU reference out of bounds (it crashed the test process)."""
    missing = [k for k in dict(entry.get("dims") or {})
               if k not in dims and k not in dict(entry.get("derived") or {})]
    if not missing:
        yield dict(dims)
        return
    # A literal at or below an integer input's max is never a size (embedding_dense_backward's
    # padding_idx 3 against indices up to 49).
    ints = sorted({int(v) for v in int_literals
                   if isinstance(v, int) and not isinstance(v, bool)
                   and v > 0 and v > floor})
    if not ints or len(missing) > 2:
        return
    for combo in itertools.product(ints, repeat=len(missing)):
        yield {**dims, **dict(zip(missing, combo))}


_PROBE_PRIMES = (11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
_SYM_CACHE: dict = {}


def _symbolic_shapes(op, entry, variant, specs):
    """The variant's input shapes as dim names, or None. One with ``inputs_fn`` is
    probed once on the CPU with a distinct prime per dim, so renamed axes (cat on dim 1)
    unify against its own shapes."""
    if not callable(variant.get("inputs_fn")):
        return [_spec_shape(sp) for sp in specs]
    key = (op, variant.get("tag"))
    if key not in _SYM_CACHE:
        names = list(dict(entry.get("dims") or {}))
        if len(names) > len(_PROBE_PRIMES):
            _SYM_CACHE[key] = None
            return None
        primes = dict(zip(names, _PROBE_PRIMES))
        by_prime = {v: k for k, v in primes.items()}
        try:
            with _cpu_factories():
                made = variant["inputs_fn"](
                    {**entry.get("params", {}),
                     **dict(variant.get("context") or {}), **primes}, 0)
            sym = [tuple(by_prime.get(int(x), int(x)) for x in t.shape)
                   for t in made]
        except Exception:
            sym = None
        _SYM_CACHE[key] = sym
    return _SYM_CACHE[key]


def _unify_shapes(sym, tensors):
    dims: dict = {}
    for shp, t in zip(sym, tensors):
        if len(shp) != t.dim():
            continue
        mine, ok = {}, True
        for s_, v in zip(shp, t.shape):
            v = int(v)
            if isinstance(s_, int):
                ok = ok and s_ == v
            elif dims.get(s_, mine.get(s_, v)) != v:
                ok = False
            else:
                mine[s_] = v
        if ok:
            dims.update(mine)
    return dims


def _try_variants(op, entry, kentry, cand, specs, ins, wants, exp, overload,
                  atol, rtol, precision, param_values, int_literals,
                  bool_literals=None):
    """A Binding (or the Refusal its outputs earn) for the best-fitting variant and
    dims passing both gates: the smallest CPU residual (at bf16 tolerance gelu's erf
    and tanh forms both pass), then agreement with ``bool_literals``, then registry
    order; else the best residual seen."""
    bool_literals = dict(bool_literals or {})
    import torch
    shapes = [tuple(t.shape) for t in ins]
    best = None
    params = dict(entry.get("params", {}))
    passing = []
    floor = max((int(t.max()) for t in ins
                 if not t.dtype.is_floating_point and t.numel()), default=0)
    for variant in list(entry.get("semantic_variants") or ()) or [{}]:
        vo = variant.get("aten_overload")
        if vo and overload and vo != overload:
            continue
        vctx = dict(variant.get("context") or {})
        sym = _symbolic_shapes(op, entry, variant, specs)
        base = _unify_shapes(sym, ins) if sym else _unify(specs, ins)
        for dims in _dim_assignments(entry, base, int_literals, floor):
            try:
                if _variant_shapes(variant, entry, specs, ins,
                                   {**vctx, **dims}) != shapes:
                    continue
            except Exception:
                continue
            ctx = {**params, **vctx, **dims, **param_values}
            try:
                ctx = _dsl().dims_with_derived(ctx, entry.get("derived", {}))
                fn = variant.get("expected_fn") or entry["expected_fn"]
                names = tuple(variant.get("tensor_names") or entry["tensor_names"])
                # Clones: an in-place reference must not change the bytes the item ships.
                got = list(fn(_dsl().TensorArgs(names, [t.clone() for t in ins]),
                              ctx))
            except Exception:
                continue
            if len(got) < len(wants):
                continue
            resid, ok, compared = 0.0, True, True
            for g, want in zip(got, wants):
                if not isinstance(g, torch.Tensor):
                    ok = compared = False       # a masked-off output: None
                    break
                g = g.detach().contiguous().reshape(-1)
                if precision == "bf16":
                    g = g.to(torch.bfloat16)
                g = g.double()
                if g.numel() != want.numel():
                    ok = compared = False
                    break
                finite = torch.isfinite(g) & torch.isfinite(want)
                if bool(finite.any()):
                    resid = max(resid, float((g[finite] - want[finite]).abs().max()))
                ok = ok and torch.allclose(g, want, atol=atol, rtol=rtol,
                                           equal_nan=True)
            if compared:
                best = resid if best is None else min(best, resid)
            if ok:
                # bf16: no literal preference, its kernels carry no variant flags.
                off = 0 if precision == "bf16" else len(
                    _literal_mismatches(variant, bool_literals))
                passing.append((resid, off, len(passing), variant, vctx,
                                dict(dims)))
    if not passing:
        return best
    resid, _, _, variant, vctx, dims = min(passing,
                                           key=lambda c: (c[0], c[1], c[2]))
    context = {k: _numeric(v) for k, v in
               {**params, **vctx, **param_values}.items() if k not in dims}
    if precision == "bf16":
        bad = [k for k, v in {**vctx, **param_values}.items()
               if k in params and k not in dims
               and _numeric(v) != _numeric(params[k])]
        if bad:
            return Refusal("bf16_variant", f"the best-fitting variant "
                           f"{variant.get('tag', 'default')!r} sets "
                           f"{', '.join(sorted(bad))}; the bf16 kernel has "
                           "no such flag")
    b = Binding(op=op, variant=str(variant.get("tag", "default")),
                dims=dict(dims), context=context, atol=atol,
                rtol=rtol, cpu_residual=resid, inputs=list(ins),
                precision=precision,
                min_sm=BF16_MIN_SM if precision == "bf16" else None)
    off = _literal_mismatches(variant, bool_literals)
    if off:
        b.literal_note = (
            "; ".join(f"the call passes {k}={bool_literals[k]}, the variant "
                      f"says {k}={dict(variant['argument_variants'])[k]}"
                      for k in off)
            + ": this variant's CPU reference reproduces the captured "
            "values (items compare flat buffers), so only the label differs")
    numels = _out_numels(b, cand)
    if isinstance(numels, Refusal):
        return numels
    b.out_numels = [n for n, _ in numels]
    b.out_dtypes = [d for _, d in numels]
    for i, ((n, d), t) in enumerate(zip(numels, exp)):
        want_dt = "bfloat16" if precision == "bf16" else "float32"
        if d != want_dt or _dt(t) != want_dt:
            return Refusal("dtype", f"output {i}: the registry writes "
                           f"{d}, the capture holds {_dt(t)}")
        if n == t.numel():
            continue
        if i == 0 and len(exp) == 1 and precision == "fp32" and n > t.numel():
            if bool(torch.isnan(t).any()):
                return Refusal(
                    "output_size_mismatch", "the registry buffer holds "
                    f"{n} elements for a {t.numel()}-element result, and "
                    "the captured result holds a NaN that the sentinel tail "
                    "cannot tell from a skipped element")
            b.tail = n - t.numel()
            continue
        return Refusal("output_size_mismatch",
                       f"output {i}: the registry buffer holds {n} "
                       f"elements, the capture {t.numel()}")
    bad = _launches(b, cand)
    if bad:
        return bad
    if precision == "bf16":
        bad = _reads_every_input(b, cand)
        if bad:
            return bad
    return b


def _reads_every_input(b: Binding, cand: dict):
    """A Refusal when the bf16 kernel's launching steps do not read exactly the base entry's
    inputs: a kernel built for a constrained form is not the captured op."""
    from kernelbox import launch_plan
    steps = launch_plan.enabled_step_specs(_plan_with_vars(b, cand), b.inputs,
                                           _item_n(b))
    read = {int(p.get("idx", 0)) for s in steps for p in s.get("params", ())
            if isinstance(p, dict) and p.get("ptr") == "input"}
    if read != set(range(len(b.inputs))):
        return Refusal("bf16_variant", f"the bf16 kernel reads inputs "
                       f"{sorted(read)}; the op has {len(b.inputs)}")
    return None


def _launches(b: Binding, cand: dict):
    """A Refusal when no step launches at the bound dims (a bf16 kernel's ``n % 8 == 0``)."""
    from kernelbox import launch_plan
    try:
        steps = launch_plan.enabled_step_specs(
            _plan_with_vars(b, cand), b.inputs, _item_n(b))
    except Exception as e:
        return Refusal("no_launch_plan", f"the plan does not resolve: {e}")
    if not steps:
        return Refusal("no_launch_plan", f"no plan step launches at {b.dims}")
    return None


def _vars(b: Binding, plan: dict) -> dict:
    entry = _ops()[b.op]
    out: dict = {}
    for k, v in {**b.context, **b.dims}.items():
        if k in _AUTO_NAMES:
            continue
        out[k] = _numeric(v)
    for k, v in dict(entry.get("derived") or {}).items():
        out.setdefault(k, _numeric(v))
    for k, v in dict(plan.get("vars") or {}).items():
        out.setdefault(k, _numeric(v))
    return out


def _context(b: Binding, plan: dict):
    from kernelbox import launch_plan
    ctx = launch_plan.build_expr_context(
        b.inputs, plan.get("constants", {}), None, plan.get("vars"))
    ctx["n"] = _item_n(b)
    return ctx


def _item_n(b: Binding) -> int:
    return int(b.inputs[0].numel()) if b.inputs else 1


def _check_auto_dims(b: Binding):
    """A dim named like an automatic context name must equal it."""
    n = _item_n(b)
    if "n" in b.dims and int(b.dims["n"]) != n:
        return Refusal("binding_unproven",
                       f"dim n={b.dims['n']} but the first input holds {n}")
    return None


def _kernel_entry(b: Binding) -> dict:
    return _bf16_ops()[b.op] if b.precision == "bf16" else _ops()[b.op]


def _concrete_defines(b: Binding, cand: dict, plan: dict) -> list:
    """The entry's NVRTC defines per kernel source, expression-valued ones (``COLS_STATIC: 'd1
    if ...'``) evaluated at the bound dims."""
    from kernelbox.safe_eval import safe_eval
    raw = cand.get("defines")
    src = cand["kernel_source"]
    src = src.get("source") if isinstance(src, dict) else src
    n_src = len(src) if isinstance(src, list) else 1
    per = raw if isinstance(raw, list) else [raw] * n_src
    ctx = _context(b, plan)
    out = []
    for d in per:
        conc = {}
        for k, v in dict(d or {}).items():
            if isinstance(v, str):
                try:
                    v = _numeric(safe_eval(v, ctx))
                except Exception:
                    pass                 # a macro's text, not an expression
            conc[k] = v
        out.append(conc)
    return out


def _plan_with_vars(b: Binding, cand: dict) -> dict:
    plan = {k: v for k, v in cand["plan"].items()}
    plan["steps"] = [dict(s) for s in plan["steps"]]
    plan["vars"] = _vars(b, plan)
    if cand.get("defines"):
        # A step's ``when`` may read a define: its value joins the vars when every source agrees.
        seen: dict = {}
        for d in _concrete_defines(b, cand, plan):
            for k, v in d.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    seen.setdefault(k, set()).add(v)
        for k, vals in seen.items():
            if len(vals) == 1 and k not in _AUTO_NAMES:
                plan["vars"].setdefault(k, next(iter(vals)))
    return plan


def _out_numels(b: Binding, cand: dict):
    """[(element count, dtype)] of each registry output buffer at the bound dims, or a Refusal."""
    from kernelbox.safe_eval import safe_eval
    bad = _check_auto_dims(b)
    if bad:
        return bad
    outs = cand.get("outputs")
    if not outs:
        return [(_item_n(b), "bfloat16" if b.precision == "bf16" else "float32")]
    ctx = None
    out = []
    for spec in outs:
        spec = str(spec)
        dtype, _, rest = spec.partition(";")
        dt = _SPEC_DTYPES.get(dtype.strip())
        if dt is None:
            return Refusal("dtype", f"the registry output is {dtype.strip()}")
        kv = dict(p.split("=", 1) for p in rest.split(";") if "=" in p)
        if "n" not in kv:
            return Refusal("binding_unproven", f"output spec {spec!r} has no n")
        try:
            if ctx is None:
                ctx = _context(b, _plan_with_vars(b, cand))
            v = safe_eval(kv["n"], ctx)
        except Exception as e:
            return Refusal("binding_unproven", f"output size {kv['n']!r}: {e}")
        if not isinstance(v, (int, float)) or v != int(v) or v <= 0:
            return Refusal("binding_unproven", f"output size {kv['n']!r} = {v!r}")
        out.append((int(v), dt))
    return out


def _raw(t) -> bytes:
    import torch
    t = t.detach().contiguous().cpu()
    return t.reshape(-1).view(torch.uint8).numpy().tobytes()


def _b64(t) -> str:
    return base64.b64encode(_raw(t)).decode("ascii")


def _exp_list(expected) -> list:
    return list(expected) if isinstance(expected, (list, tuple)) else [expected]


def item_inline_bytes(b: Binding, expected) -> int:
    """The raw bytes :func:`run_item` inlines."""
    exp = _exp_list(expected)
    n = sum(int(t.numel()) * t.element_size() for t in b.inputs)
    n += sum(int(t.numel()) * t.element_size() for t in exp)
    if b.tail:
        n += (b.out_numels[0] + b.tail) * len(SENTINEL_F32)
    return n


def run_item(b: Binding, expected, *, atol: float | None = None,
             rtol: float | None = None, benchmark: dict | None = None) -> dict:
    """The run_cubin@1 item for ``b`` checked against ``expected``; ``atol``/``rtol`` override
    the tolerance, ``benchmark`` passes through."""
    from kernelbox import launch_plan
    exp_t = _exp_list(expected)
    cand = _dsl().registry_candidate(b.op, _kernel_entry(b))
    plan = _plan_with_vars(b, cand)
    n = _item_n(b)
    steps = launch_plan.enabled_step_specs(plan, b.inputs, n)
    if not steps:
        raise ValueError(f"{b.op}: no plan step launches at {b.dims}")
    src = cand["kernel_source"]
    src = src.get("source") if isinstance(src, dict) else src
    sources = list(src) if isinstance(src, list) else [src]
    used = sorted({int(s.get("kernel", 0)) for s in steps})
    remap = {k: i for i, k in enumerate(used)}
    new_steps = []
    for s in steps:
        s = {k: v for k, v in s.items() if k not in ("when", "path")}
        s["kernel"] = remap[int(s.get("kernel", 0))]
        new_steps.append(s)
    if b.tail:
        new_steps[0]["clear_outputs"] = False     # keep the sentinel seed
    plan["steps"] = new_steps
    kept = [sources[k] for k in used]
    names = []
    for s in kept:
        found = _GLOBAL_RE.findall(s)
        if len(found) != 1:
            raise ValueError(f"{b.op}: a registry source with {len(found)} "
                             "kernels (one expected)")
        names.append(found[0])
    tol = {"atol": float(b.atol if atol is None else atol),
           "rtol": float(b.rtol if rtol is None else rtol)}
    if not math.isfinite(tol["atol"]) or not math.isfinite(tol["rtol"]):
        raise ValueError("atol/rtol must be finite")
    outputs = []
    for i, (t, numel, dt) in enumerate(zip(exp_t, b.out_numels, b.out_dtypes)):
        # No seed: step 0 clears outputs, and the worker refuses a seeded bf16
        # output (no zero-copy VMM view).
        out = {"spec": f"{dt};n={numel}", "return": {"mode": "none"}}
        raw = _raw(t)
        if i == 0 and b.tail:
            out["seed"] = {"data_b64": base64.b64encode(
                SENTINEL_F32 * numel).decode("ascii"), "encoding": "b64"}
            raw = raw + SENTINEL_F32 * b.tail
        out["expected"] = {"data_b64": base64.b64encode(raw).decode("ascii"),
                           "encoding": "b64", **tol}
        outputs.append(out)
    item = {
        "kernel_source": kept,
        "func_names": names,
        # a reference kernel, not a user build: IEEE on purpose, as ATen computes
        "math": "ieee",
        "plan": plan,
        "n": n,
        "inputs": [{"dtype": _dt(t), "shape": [int(d) for d in t.shape],
                    "distribution": "raw", "data_b64": _b64(t)}
                   for t in b.inputs],
        "outputs": outputs,
    }
    if cand.get("defines"):
        conc = _concrete_defines(b, cand, plan)
        kept_defs = [conc[k] if k < len(conc) else {} for k in used]
        if any(kept_defs):
            item["defines"] = kept_defs if len(kept_defs) > 1 else kept_defs[0]
    if cand.get("kernel_scratch_mib") is not None:   # a {'ptr': 'scratch'} plan
        item["kernel_scratch_mib"] = int(cand["kernel_scratch_mib"])
    if benchmark:
        item["benchmark"] = dict(benchmark)
    return item


def validate_item(item: dict) -> None:
    """Run the KernelBox MCP's own item validator offline (no server, GPU or [mcp] extra), then
    the shared structural schema check; raises ValueError on an item the server would refuse.

    The MCP validator runs first, so a refused item gets the MCP's own sentence, with its hints.
    The schema check's rules are a subset of the MCP's, so it refuses nothing the MCP accepted;
    it stays as the check that the shared rules and the MCP's agree."""
    from kernelbox import launch_plan
    from kernelbox.mcp import validate as _validate
    from kernelbox.mcp.state import ServerState
    from rsi_core import run_cubin_schema as _schema
    launch_plan.validate_plan(item.get("plan"))
    st = ServerState()
    try:
        _validate.validate_run_cubin_item(st, dict(item), label="item")
    finally:
        st.close()
    _schema.validate_item_core(item, label="item", allowed_keys=_schema.MCP_ITEM_KEYS)
