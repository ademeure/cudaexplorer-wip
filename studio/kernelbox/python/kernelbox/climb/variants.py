"""Hidden input variants: the inputs a candidate is checked on. Variant #0 is the args as
written; each ``input_variants`` entry redraws the float inputs (or a plan table's ``inputs``)
with a seed hidden from the agent. Integer and quantized buffers keep their fill and take only
the hidden seed, so indices stay in range and pairs stay paired. Grammar ``BASE[*SCALE][+OFFSET
| -OFFSET]``, BASE one of randn, rand, neg, abs, zeros, ones, numbers or ``eps``; anything
beyond a plain fill adds a ``climb_xform_<elem>`` step that :func:`apply_host` mirrors in numpy
and the harness proves by sha256."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

EPS = 2.0 ** -23
BASES = ("randn", "rand", "neg", "abs", "zeros", "ones")
F_ABS, F_NEG, F_MUL, F_ADD = 1, 2, 4, 8
# Outputs hold P1 before a checked launch and P2 once per shape; unwritten elements keep it.
POISON_1 = 0xFFFFFFFF  # a NaN in f32, f16, bf16 and f64
POISON_2 = 0x7F7F7F7F
_NUM = r"(?:eps|[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
_RE = re.compile(rf"^\s*(?P<base>[a-z]+)\s*(?:\*\s*(?P<ssign>-)?\s*(?P<scale>{_NUM}))?"
                 rf"\s*(?:(?P<osign>[-+])\s*(?P<off>{_NUM}))?\s*$")
_SEEDED = ("randn", "rand", "randbytes", "perm", "randint")


@dataclass(frozen=True)
class Variant:
    text: str
    base: str
    scale: float | None = None
    offset: float | None = None

    @property
    def needs_xform(self) -> bool:
        return self.base in ("neg", "abs") or (
            self.base in ("randn", "rand") and (self.scale is not None
                                                or self.offset is not None))


def _num(s: str) -> float:
    return EPS if s == "eps" else float(s)


def parse_variant(text: str) -> Variant:
    m = _RE.match(text or "")
    if not m or m.group("base") not in BASES:
        raise ValueError(f"{text!r} is not a variant: BASE[*SCALE][+OFFSET] with "
                         f"BASE one of {', '.join(BASES)} and numbers or eps "
                         f"(e.g. 'randn*1000', 'zeros+eps', 'neg')")
    scale = offset = None
    if m.group("scale"):
        scale = _num(m.group("scale")) * (-1 if m.group("ssign") else 1)
    if m.group("off"):
        offset = _num(m.group("off")) * (-1 if m.group("osign") == "-" else 1)
    return Variant(text.strip(), m.group("base"), scale, offset)


def variant_names(check) -> list:
    return ["args"] + list(check.input_variants)


def hidden_seed(secret: str, shape: str, vi, arg) -> int:
    d = hashlib.sha256(f"{secret}|{shape}|{vi}|{arg}".encode()).digest()
    # >= 2: seeds 0 and 1 are salted by the parameter index.
    return int.from_bytes(d[:4], "little") % ((1 << 31) - 3) + 2


def build_rng(secret: str, shape: str, vi) -> np.random.Generator:
    d = hashlib.sha256(f"{secret}|{shape}|{vi}|build".encode()).digest()
    return np.random.default_rng(int.from_bytes(d[:8], "little"))


@dataclass
class Xform:
    arg: int            # the parameter index
    buf: int            # its index among the launch's outputs
    elem: str
    count: int
    scale: float
    offset: float
    flags: int


@dataclass
class VariantPlan:
    shape: str
    vi: int
    name: str
    args_spec: list      # what the worker seeds
    xforms: list         # steps before the candidate
    # Host-built bytes shipped inline in place of the recipe.
    built: dict = None

    def __post_init__(self):
        if self.built is None:
            self.built = {}


# bench.py's per-case upload cap: build on small check shapes.
MAX_BUILT_BYTES = 12 << 20


class BuildError(ValueError):
    """A builder variant's function failed or returned what cannot be a buffer's bytes."""


def numeric_array(values, elem: str) -> np.ndarray:
    """Keep 64-bit integers intact when NumPy infers a float for a mixed sequence."""
    a = np.asarray(values)
    if (elem not in ("i64", "u64") or a.dtype.kind != "f" or not isinstance(values, (list, tuple))
            or not a.size or np.max(np.abs(a)) < 2**53):
        return a

    # Even 2**53 itself may be a rounded 2**53 + 1. Recover the original
    # scalars before checking the range and converting to the target type.
    original = np.asarray(values, dtype=object)
    dt = np.int64 if elem == "i64" else np.uint64
    info = np.iinfo(dt)

    def exact(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v) or not v.is_integer() or abs(v) > 2**53:
                raise ValueError(f"{v!r} is not an exact {elem} value")
        elif not isinstance(v, (int, np.integer, bool, np.bool_)):
            raise ValueError(f"expected an integer for {elem}")
        n = int(v)
        if not info.min <= n <= info.max:
            raise ValueError(f"{n} does not fit {elem}")
        return n

    return np.fromiter((exact(v) for v in original.flat), dtype=dt, count=a.size).reshape(a.shape)


def encode_built(arr, elem: str, count: int, where: str) -> bytes:
    """A builder's array as exactly ``count`` ``elem`` elements (floats rounded to even,
    integers exact and in range)."""
    from kerneltools import seed_patterns as sp
    try:
        a = numeric_array(arr, elem)
    except (TypeError, ValueError, OverflowError) as e:
        raise BuildError(f"{where}: {e}") from None
    if a.dtype.kind not in "biuf":
        raise BuildError(f"{where}: a {a.dtype} array is not numbers")
    if a.size != count:
        raise BuildError(f"{where}: {a.size} elements; the buffer holds {count}")
    a = a.reshape(-1)
    if elem in ("f32", "f64", "f16", "bf16"):
        f = a.astype(np.float64)
        if elem == "f64":
            return f.tobytes()
        if elem == "f16":
            with np.errstate(over="ignore"):
                return f.astype(np.float16).tobytes()
        with np.errstate(over="ignore"):
            f32 = f.astype(np.float32)
        return (sp.bf16_bits_from_f32(f32) if elem == "bf16" else f32).tobytes()
    check_integers(a, elem, where)
    return a.astype(sp.ELEMS[elem][0]).tobytes()


def check_integers(a: np.ndarray, elem: str, where: str) -> None:
    """Validate a numeric array before converting it to an integer input or reference."""
    from kerneltools import seed_patterns as sp
    dt = np.dtype(sp.ELEMS[elem][0])
    info = np.iinfo(dt)
    if a.dtype.kind == "f":
        with np.errstate(invalid="ignore"):
            if not (np.isfinite(a).all() and (a == np.floor(a)).all()):
                raise BuildError(f"{where}: an {elem} buffer takes integers; the "
                                 "array holds a fraction, a NaN or an infinity")
    if a.size and (int(a.min()) < info.min or int(a.max()) > info.max):
        raise BuildError(f"{where}: values [{int(a.min())}, {int(a.max())}] do not "
                         f"fit {elem} [{info.min}, {info.max}]")
    if a.dtype.kind == "f" and a.size and max(abs(int(a.min())), abs(int(a.max()))) > 2 ** 53:
        raise BuildError(f"{where}: integers past 2^53 in a float array are not exact: "
                         "return an integer array")


def run_builder(fn, name: str, args: list, params: dict, rng, shape,
                where: str) -> dict:
    """``fn(args, p, rng) -> {param name: array}`` -> ``{arg index:
    bytes}`` for input buffers only."""
    try:
        got = fn(args, dict(params), rng)
    except Exception as e:
        raise BuildError(f"{where}: the builder {name}() raised "
                         f"{type(e).__name__}: {e}") from None
    if not isinstance(got, dict) or not got:
        raise BuildError(f"{where}: the builder {name}() must return a non-empty "
                         "dict {parameter name: array}")
    by_name = {a.name: a for a in shape.args}
    out = {}
    for nm, arr in got.items():
        a = by_name.get(nm)
        if a is None or a.kind != "buffer" or a.role not in ("input", "inout") \
                or not a.vary:
            raise BuildError(f"{where}: the builder {name}() returned {nm!r}, which "
                             "is not an input or inout buffer a variant may vary "
                             "(fixed, scratch and pure outputs are not)")
        out[a.index] = encode_built(arr, a.elem, a.count, f"{where}: {name}()[{nm!r}]")
    total = sum(len(b) for b in out.values())
    if total > MAX_BUILT_BYTES:
        raise BuildError(f"{where}: the builder {name}() made {total} bytes; one "
                         f"launch item ships at most {MAX_BUILT_BYTES} (build on a "
                         "smaller check shape)")
    return out


class Builders:
    """Builder results memoized per (shape, variant, secret, fresh), so the reference and
    every launch see the same bytes."""

    def __init__(self, load):
        self._load, self._fns, self._memo = load, {}, {}

    def fn(self, name: str):
        if name not in self._fns:
            self._fns[name] = self._load(name)
        return self._fns[name]

    def built(self, shape, vi: int, name: str, func: str, secret: str, fresh: bool,
              plan) -> dict:
        key = (shape.name, vi, secret, bool(fresh))
        if key not in self._memo:
            from kernelbox.climb import refcheck as rc
            skip = [a.index for a in shape.args if a.role in ("output", "scratch")]
            args = rc.ref_args(shape, host_inputs(plan, skip))
            where = f"shape {shape.name}, variant {name}"
            self._memo[key] = run_builder(self.fn(func), func, args, shape.params,
                                          build_rng(secret, shape.name, vi), shape, where)
        return self._memo[key]


def plan_variant(shape, vi: int, check, secret: str, *, poison: int | None = POISON_1,
                 reseed: bool = False, builders: Builders | None = None) -> VariantPlan:
    """The args, transform steps and poisoned outputs for ``shape`` under variant ``vi``
    (``poison`` None for timed runs). ``reseed`` with ``vi`` 0 redraws under hidden seeds;
    builder arrays replace their inputs."""
    name = variant_names(check)[vi]
    vs = check.spec(name) if vi else {}
    var = parse_variant(vs["variant"]) if vi and vs.get("variant") else None
    # A table variant redraws these only and rebinds others with their own fills.
    targets = set(vs["inputs"]) if vs.get("inputs") is not None else None
    rebound = (getattr(shape, "variant_args", None) or {}).get(name) or {} \
        if vi else {}
    spec, xforms, bidx = [], [], shape.buf_index()
    for a in shape.args:
        e = dict(a.spec)
        if a.kind == "buffer" and a.role == "output" and poison is not None:
            e = {"kind": "buffer", "elem": a.elem, "count": a.count,
                 "init": "bits", "value": poison}
        elif a.kind == "buffer" and a.index in rebound:
            e = dict(rebound[a.index])
            e.pop("fill_sha256", None)
            e.pop("fill_digest", None)
            if _seeded(e.get("init")):
                e["seed"] = hidden_seed(secret, shape.name, vi, _seed_key(e, a.index))
        elif a.kind == "buffer" and var is None and reseed and a.vary:
            if _seeded(e.get("init")):
                e = dict(e, seed=hidden_seed(secret, shape.name, "fresh",
                                             _seed_key(e, a.index)))
                e.pop("fill_sha256", None)
                e.pop("fill_digest", None)
        elif a.kind == "buffer" and var is not None and a.vary \
                and (targets is None or a.name in targets):
            seed = hidden_seed(secret, shape.name, vi, _seed_key(e, a.index))
            if a.elem in ("f32", "f64", "f16", "bf16") and not _quantized(e.get("init")):
                e, x = _float_fill(a, var, seed, bidx[a.index])
                if x is not None:
                    xforms.append(x)
            elif _seeded(e.get("init")):
                e = dict(e, seed=seed)
                e.pop("fill_sha256", None)
                e.pop("fill_digest", None)
        for k in ROW_FLAGS:
            # A [buffers] row stays one (no kernel parameter).
            if k in a.spec:
                e[k] = a.spec[k]
        spec.append(e)
    plan = VariantPlan(shape.name, vi, name, spec, xforms)
    if vi and vs.get("build"):
        if builders is None:
            raise BuildError(f"variant {name!r} builds its inputs on the host "
                             f"({vs['build']}()): plan it with the task's builders")
        plan.built = dict(builders.built(shape, vi, name, vs["build"], secret,
                                         reseed, plan))
        # The builder's bytes are the input: no transform on them.
        plan.xforms = [x for x in plan.xforms if x.arg not in plan.built]
    return plan


# Row flags no rewrite may drop.
ROW_FLAGS = ("hidden",)


def _seeded(init) -> bool:
    """A fill whose bytes the seed draws (a new seed keeps it valid)."""
    return init in _SEEDED or _quantized(init)


def _quantized(init) -> bool:
    """Quantized fills keep their format (AWQ scales are bf16) and take only a new seed."""
    from kerneltools import seed_patterns as sp
    return init in sp.QUANT_PATTERNS


def _seed_key(e: dict, index: int):
    """The hidden-seed key: the parameter index, or a quantized half's written
    seed so halves stay paired."""
    from kerneltools import seed_patterns as sp
    from kernelbox.remote_run import fill_salt
    if e.get("init") in sp.PAIRED:
        seed = int(e.get("seed", 1))
        pair = (e.get("fill_params") or {}).get("pair")
        if pair is None:
            pair = fill_salt(e["init"], e, index)
        return f"pair{seed}.{int(pair)}"
    return index


def variant_fast(spec: dict, init: str):
    """The ``fast`` a hidden variant drawn as ``init`` takes: the input's own on
    randn, "mix" on rand, else None."""
    f = spec.get("fast")
    if f is None or f is False:
        return None
    if init == "randn" or (init == "rand" and f == "mix"):
        return f
    return None


def _float_fill(a, var: Variant, seed: int, buf: int):
    base = {"kind": "buffer", "elem": a.elem, "count": a.count}
    if a.spec.get("read_back") is not None:
        base["read_back"] = a.spec["read_back"]
    s = 1.0 if var.scale is None else var.scale
    o = 0.0 if var.offset is None else var.offset
    if var.base == "zeros":
        return (dict(base, init="constant", value=o) if o else dict(base, init="zero")), None
    if var.base == "ones":
        return dict(base, init="constant", value=1.0 * s + o), None
    e = dict(base, init="rand" if var.base == "rand" else "randn", seed=seed)
    fast = variant_fast(a.spec, e["init"])
    if fast is not None:
        e["fast"] = fast                    # the input's own fast, for big buffers
    if not var.needs_xform:
        return e, None
    flags = (F_ABS if var.base in ("neg", "abs") else 0) | (F_NEG if var.base == "neg" else 0)
    flags |= (F_MUL if var.scale is not None else 0) | (F_ADD if var.offset is not None else 0)
    return e, Xform(a.index, buf, a.elem, a.count, s, o, flags)



def seed_bytes(entry: dict, index: int) -> bytes:
    """The bytes the worker seeds ``entry`` with, by remote_run's recipe and module."""
    from kernelbox import remote_run as rr
    from kerneltools import seed_patterns as sp
    rec = rr.buffer_seed(entry, index)
    nbytes = entry["count"] * rr.ELEM_BYTES[entry["elem"]]
    if "fill" in rec:
        return bytes(nbytes)
    return sp.expand(rec, nbytes=nbytes)


def apply_host(raw: bytes, x: Xform) -> bytes:
    """xform.cu's arithmetic in numpy, one correctly rounded step at a time."""
    from kerneltools import seed_patterns as sp
    if x.elem == "f64":
        v = np.frombuffer(raw, np.float64).copy()
        s, o = np.float64(x.scale), np.float64(x.offset)
    else:
        if x.elem == "f32":
            v = np.frombuffer(raw, np.float32).copy()
        elif x.elem == "f16":
            v = np.frombuffer(raw, np.float16).astype(np.float32)
        else:
            v = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        s, o = np.float32(x.scale), np.float32(x.offset)
    if x.flags & F_ABS:
        v = np.abs(v)
    if x.flags & F_NEG:
        v = -v
    if x.flags & F_MUL:
        v = v * s
    if x.flags & F_ADD:
        v = v + o
    if x.elem == "f16":
        return v.astype(np.float16).tobytes()
    if x.elem == "bf16":
        return sp.bf16_bits_from_f32(v).tobytes()
    return v.tobytes()


def host_inputs(plan: VariantPlan, outputs=()) -> dict:
    """``{arg index: (pre-transform sha256, bytes after the steps)}``
    for every non-output buffer."""
    out = {}
    xf = {x.arg: x for x in plan.xforms}
    for i, e in enumerate(plan.args_spec):
        if e.get("kind") != "buffer" or i in outputs:
            continue
        if i in plan.built:
            raw = plan.built[i]
            out[i] = (hashlib.sha256(raw).hexdigest(), raw)
            continue
        raw = seed_bytes(e, i)
        pre = hashlib.sha256(raw).hexdigest()
        if i in xf:
            raw = apply_host(raw, xf[i])
        out[i] = (pre, raw)
    return out


def decode(raw: bytes, elem: str) -> np.ndarray:
    """Storage bytes as float64 (bf16 through its f32 bits) or int64 (u64 as uint64)."""
    from kerneltools import seed_patterns as sp
    dt = sp.ELEMS[elem][0]
    a = np.frombuffer(raw, dt)
    if elem in ("f32", "f64", "f16", "bf16"):
        if elem == "bf16":
            a = (a.astype(np.uint32) << 16).view(np.float32)
        # A signalling NaN in readback should reach the verdict like any other NaN.
        with np.errstate(invalid="ignore"):
            return a.astype(np.float64)
    return a.astype(np.uint64 if elem == "u64" else np.int64)


def poison_mask(raw: bytes, elem: str, word: int) -> np.ndarray:
    """Elements still holding the poison ``word``."""
    from kerneltools import seed_patterns as sp
    eb = sp.ELEM_BYTES[elem]
    pat = np.frombuffer(word.to_bytes(4, "little") * 2, np.uint8)[:eb]
    a = np.frombuffer(raw[: len(raw) // eb * eb], np.uint8).reshape(-1, eb)
    return np.all(a == pat, axis=1)
