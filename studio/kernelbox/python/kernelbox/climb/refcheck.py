"""The host reference and the element-by-element compare. ``[check] reference = "ref.py:fn"``
names a numpy ``fn(args, p)``: one arg per kernel parameter (an array for inputs, None for pure
outputs, a number for scalars, a :class:`MapArg` for a ``CUtensorMap``), returning one array per
checked output or ``{"any_of": [...]}`` for non-unique answers. :func:`compare` matches NaN for
NaN, the same infinity, else ``atol + rtol * |want|`` (integers exactly), and an unwritten
poison element always fails. :func:`judge` applies a ``[task.check.compare]`` kind."""
from __future__ import annotations

import importlib.util
import math
import os
import sys

import numpy as np

from kernelbox.climb import variants as va
from kernelbox.climb.task import FLOAT_ELEMS


class RefError(RuntimeError):
    """The reference raised, or returned something unusable."""


def load_reference(path: str, func: str):
    name = "kbox_climb_ref_%x" % (abs(hash(os.path.abspath(path))) & 0xFFFFFFFF)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RefError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        raise RefError(f"{path}: {type(e).__name__}: {e}") from None
    fn = getattr(mod, func, None)
    if not callable(fn):
        raise RefError(f"{path} defines no function {func!r}")
    return fn


class MapArgUse(TypeError):
    """A reference used a CUtensorMap's argument (:class:`MapArg`)."""


class MapArg:
    """A ``CUtensorMap``'s place in ``args``; any use raises, so an unadapted reference fails
    rather than compute on a stand-in (None became NaN and matched a kernel's NaN)."""

    __slots__ = ("_name", "_buffer")

    def __init__(self, name: str, buffer: str):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_buffer", buffer)

    def _refuse(self, *a, **k):
        raise MapArgUse(
            f"args for {self._name!r} is a CUtensorMap: it has no values; the "
            f"tensor it reads is the argument of its buffer {self._buffer!r}")

    def __getattr__(self, attr):
        # AttributeError keeps hasattr and copy working; any real use still stops here.
        raise AttributeError(
            f"args for {self._name!r} is a CUtensorMap and has no {attr!r}: "
            f"read its buffer {self._buffer!r}'s argument")

    def __repr__(self):
        return f"MapArg({self._name!r} -> {self._buffer!r})"

    # numpy defers every ufunc and reduction on this operand here.
    __array_ufunc__ = __array_function__ = _refuse
    __array__ = __len__ = __iter__ = __getitem__ = __setitem__ = _refuse
    __bool__ = __float__ = __int__ = __index__ = __complex__ = _refuse
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _refuse
    __truediv__ = __rtruediv__ = __floordiv__ = __rfloordiv__ = _refuse
    __mod__ = __rmod__ = __pow__ = __rpow__ = __matmul__ = __rmatmul__ = _refuse
    __neg__ = __pos__ = __abs__ = __lt__ = __le__ = __gt__ = __ge__ = _refuse
    __and__ = __rand__ = __or__ = __ror__ = __xor__ = __rxor__ = _refuse
    __contains__ = _refuse


def ref_args(shape, inputs: dict) -> list:
    """The reference's ``args``, from the host input bytes."""
    out = []
    for a in shape.args:
        if a.kind == "scalar":
            out.append(a.spec["value"])
        elif a.kind == "tensor_map":
            b = shape.args[int(a.spec["buffer"])].name
            out.append(MapArg(a.name, b))
        elif a.role in ("output", "scratch"):
            # A pure output, or a workspace.
            out.append(None)
        else:
            arr = va.decode(inputs[a.index][1], a.elem)
            if a.elem in ("f32", "f16", "bf16"):
                arr = arr.astype(np.float32)
            elif a.elem != "f64":
                from kerneltools import seed_patterns as sp
                arr = np.frombuffer(inputs[a.index][1], sp.ELEMS[a.elem][0])
            out.append(arr.reshape(a.shape) if a.shape else arr)
    return out


ANY_OF = "any_of"
MAX_ALTERNATIVES = 64


def reference_alternatives(got) -> list:
    """A reference's alternatives: ``[got]`` or the entries of ``{"any_of": [...]}``; a kernel
    passes when every output matches the same one. Integer-keyed dicts are never any_of."""
    if not (isinstance(got, dict) and ANY_OF in got):
        return [got]
    if set(got) != {ANY_OF}:
        raise RefError(f"an {ANY_OF!r} return holds nothing else (got keys "
                       f"{sorted(map(str, got))})")
    alts = got[ANY_OF]
    if not isinstance(alts, (list, tuple)) or not alts:
        raise RefError(f"{ANY_OF!r} must be a non-empty list of returns")
    if len(alts) > MAX_ALTERNATIVES:
        raise RefError(f"{ANY_OF!r} holds {len(alts)} alternatives; at most "
                       f"{MAX_ALTERNATIVES}")
    for a in alts:
        if isinstance(a, dict) and ANY_OF in a:
            raise RefError(f"an {ANY_OF!r} alternative may not hold another")
    return list(alts)


def run_reference(fn, shape, check, inputs: dict) -> dict:
    """The first alternative as flat float64, int64 or uint64 arrays by output parameter."""
    return run_reference_alts(fn, shape, check, inputs)[0]


def run_reference_alts(fn, shape, check, inputs: dict) -> list:
    """Every alternative the reference returns, each ``{output parameter index: flat array}``."""
    args = ref_args(shape, inputs)
    try:
        got = fn(args, dict(shape.params))
    except Exception as e:
        raise RefError(f"the reference raised on shape {shape.name!r}: "
                       f"{type(e).__name__}: {e}") from None
    if got is None:
        raise RefError(f"the reference returned None on shape {shape.name!r}: "
                       "it must return a number or an array of numbers per "
                       "output")
    return [reference_outputs(shape, check.outputs, g) for g in reference_alternatives(got)]


def reference_outputs(shape, outs, got) -> dict:
    """One reference alternative in parameter order, with each output checked before casting."""
    if isinstance(got, dict):
        if set(got) != set(outs):
            raise RefError(f"the reference returned keys {sorted(got, key=str)}; the "
                           f"outputs are {outs}")
        got = [got[o] for o in outs]
    elif isinstance(got, (list, tuple)):
        if len(got) != len(outs):
            raise RefError(f"the reference returned {len(got)} arrays for "
                           f"{len(outs)} outputs")
    elif len(outs) == 1:
        got = [got]
    else:
        raise RefError("the reference must return a list, a tuple or a dict "
                       f"for {len(outs)} outputs")
    res = {}
    for o, arr in zip(outs, got):
        a = shape.args[o]
        if arr is None:
            raise RefError(f"the reference's output for parameter {o} "
                           f"({a.name}) is None: it must return a number or "
                           "an array of numbers (None is never a NaN)")
        try:
            arr = va.numeric_array(arr, a.elem)
        except MapArgUse as e:
            raise RefError(f"the reference returned a CUtensorMap: {e}") from None
        except (TypeError, ValueError, OverflowError) as e:
            raise RefError(f"the reference's output for parameter {o} ({a.name}) "
                           f"is not a numeric array: {e}") from None
        if arr.dtype.kind not in "biuf":
            # An object or string array would convert None to NaN.
            raise RefError(f"the reference's output for parameter {o} "
                           f"({a.name}) holds {arr.dtype} values, not "
                           "numbers")
        if arr.size != a.count:
            raise RefError(f"the reference's output for parameter {o} "
                           f"({a.name}) holds {arr.size} elements; the buffer "
                           f"holds {a.count}")
        if a.elem not in FLOAT_ELEMS:
            try:
                va.check_integers(arr, a.elem, f"the reference's output for parameter {o} ({a.name})")
            except va.BuildError as exc:
                raise RefError(str(exc)) from None
        elif arr.dtype.kind in "iu" and arr.itemsize == 8:
            # topk_gather reads these values too. A float output does not make
            # adjacent integers in the reference interchangeable under ties.
            res[o] = arr.reshape(-1).copy()
            continue
        res[o] = arr.reshape(-1).astype(np.float64 if a.elem in FLOAT_ELEMS else
                                        np.uint64 if a.elem == "u64" else np.int64)
    return res


def flat_reference(want: np.ndarray, n: int) -> np.ndarray:
    """Check that NumPy cannot broadcast a short reference over several elements."""
    values = np.asarray(want).reshape(-1)
    if values.size != n:
        raise ValueError(f"compare: {n} elements, {values.size} reference values")
    return values


def integer_difference(got: np.ndarray, want: np.ndarray):
    """Elementwise mismatch and distance, without rounding adjacent 64-bit integers together."""
    if got.dtype.kind == want.dtype.kind and got.dtype.kind in "iu":
        mismatch = got != want
        if not mismatch.any():
            return mismatch, np.zeros(got.shape, dtype=np.float64)
        # The nonnegative difference fits uint64, including INT64_MAX minus INT64_MIN.
        diff = np.subtract(np.maximum(got, want), np.minimum(got, want),
                           dtype=np.uint64, casting="unsafe")
        return mismatch, diff.astype(np.float64)

    # A gather can mix int64, uint64 and floating point. NumPy promotes
    # mixed 64-bit integers to double, losing the low bits above 2**53.
    # Pick a floating type that represents every input integer exactly.
    def fits_double(a):
        return (a.dtype.kind not in "iu" or a.itemsize < 8 or not a.size
                or (int(a.max()) <= 2**53 and int(a.min()) >= -(2**53)))

    if fits_double(got) and fits_double(want):
        with np.errstate(invalid="ignore", over="ignore"):
            diff = np.subtract(got, want, dtype=np.float64)
            np.abs(diff, out=diff)
        return diff != 0, diff

    def distance(x, y):
        x, y = _num(x), _num(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            return abs(x - y)
        a, b = x.as_integer_ratio()
        c, d = y.as_integer_ratio()
        return abs(a * d - b * c) / (b * d)

    if np.finfo(np.longdouble).nmant >= 63:
        with np.errstate(invalid="ignore", over="ignore"):
            wide = np.subtract(got, want, dtype=np.longdouble)
            np.abs(wide, out=wide)
            diff = wide.astype(np.float64)
            # A fraction or a distance above 2**64 can round twice. Only an intermediate
            # exactly halfway between doubles can round the wrong way.
            # Scale its mantissa by the 53 significant bits of a double.
            uncertain = wide > 2.0**64
            for values in (got, want):
                if values.dtype.kind == "f":
                    uncertain |= values != np.trunc(values)
            rows = np.flatnonzero(uncertain)
            if rows.size:
                scaled = np.ldexp(np.frexp(wide[rows])[0], 53)
                for i in rows[scaled - np.floor(scaled) == 0.5]:
                    diff[i] = distance(got[i], want[i])
    else:
        # Some platforms have no extended precision.
        diff = np.fromiter((distance(x, y) for x, y in zip(got, want)),
                           dtype=np.float64, count=got.size)
    return diff != 0, diff


def compare(raw: bytes, elem: str, want: np.ndarray, *, atol: float,
            rtol: float, max_bad_frac: float = 0.0, poison: int = va.POISON_1) -> dict:
    """Every element of the kernel's ``raw`` bytes against ``want`` -> ``{ok, n, bad, poisoned,
    max_abs, max_rel, first_bad}``; ``poisoned`` counts unwritten elements."""
    got = va.decode(raw, elem)
    n = got.size
    want = flat_reference(want, n)
    mask = va.poison_mask(raw, elem, poison)
    unwritten = int(mask.sum())
    hard = 0
    if elem not in FLOAT_ELEMS:
        bad, diff = integer_difference(got, want)
        with np.errstate(over="ignore"):
            rel = diff / np.maximum(np.abs(want.astype(np.float64)), 1e-300)
        # max_bad_frac forgives near misses, never an unwritten element.
        hard = int((bad & mask).sum())
    else:
        wn, gn = np.isnan(want), np.isnan(got)
        wi = np.isinf(want)
        fin = ~(wn | wi)
        with np.errstate(invalid="ignore", over="ignore"):
            # Keep the original integers for the distance and first_bad.
            if want.dtype.kind in "iu":
                _, diff = integer_difference(got, want)
            else:
                diff = np.abs(got - want)
            magnitude = np.abs(want.astype(np.float64, copy=False))
            rel = diff / np.maximum(magnitude, 1e-300)
            ok = np.zeros(n, dtype=bool)
            ok[wn] = gn[wn]
            ok[wi] = got[wi] == want[wi]
            ok[fin] = np.isfinite(diff[fin]) & (diff[fin] <= atol + rtol * magnitude[fin])
        # The poison word is a NaN no arithmetic writes (NVIDIA writes 0x7FFFFFFF / 0x7FFF).
        bad = ~ok | mask
        # A NaN or infinity on either side of a mismatch is a wrong value, not a rounding flip.
        with np.errstate(invalid="ignore"):
            hard = int((~ok & ~mask & ~np.isfinite(diff)).sum())
    nbad = int(bad.sum())
    fin_mask = np.isfinite(diff)
    out = {"n": int(n), "bad": nbad, "poisoned": unwritten,
           "max_abs": float(diff[fin_mask].max()) if fin_mask.any() else 0.0,
           "max_rel": float(rel[fin_mask].max()) if fin_mask.any() else 0.0,
           # max_bad_frac excuses rounding flips only (for integers: ties, a code off by one).
           "ok": n > 0 and nbad <= int(max_bad_frac * n) and not hard and not (
               elem in FLOAT_ELEMS and unwritten)}
    if hard and elem in FLOAT_ELEMS:
        out["nonfinite"] = hard
    if nbad:
        i = int(np.argmax(bad))
        out["first_bad"] = {"index": i, "got": _num(got[i]), "want": _num(want[i])}
    return out


# The comparator kinds of ``[task.check.compare]`` (studio/kernelscope/docs/PLAN_TASKS.md).
COMPARE_KINDS = ("allclose", "topk_gather", "cosine")


def judge(raw: bytes, elem: str, want: np.ndarray, spec: dict | None, *,
          atol: float, rtol: float, allclose, poison: int = va.POISON_1,
          index: np.ndarray | None = None, values_want: np.ndarray | None = None,
          gather: tuple | None = None) -> dict:
    """One output's verdict under its comparator ``spec`` (None: allclose). ``index`` maps a
    sampled ``raw`` to offsets; ``range`` judges [lo, hi); ``topk_gather`` needs ``values_want``
    and ``gather``. -> ``ok``, ``n``, ``bad``, ``poisoned``, ``max_abs``, ``kind`` (``far`` and
    ``why`` for other kinds); ``first_bad`` indexes ``raw``."""
    spec = spec or {}
    kind = spec.get("kind", "allclose")
    if kind not in COMPARE_KINDS:
        raise ValueError(f"unknown comparator kind {kind!r}")
    from kerneltools import seed_patterns as sp
    eb = sp.ELEM_BYTES[elem]
    n_all, extra = divmod(len(raw), eb)
    if extra:
        raise ValueError(f"judge: {len(raw)} bytes do not hold whole {elem} elements")
    pos = np.arange(n_all, dtype=np.int64) if index is None \
        else np.asarray(index, dtype=np.int64)
    if pos.shape != (n_all,):
        raise ValueError(f"judge: {n_all} elements, offset array has shape {pos.shape}")
    want = flat_reference(want, n_all)
    keep = np.ones(n_all, dtype=bool)
    if spec.get("range"):
        lo, hi = spec["range"]
        keep = (pos >= lo) & (pos < hi)
    if kind == "topk_gather":
        if index is not None:
            raise ValueError("topk_gather judges whole outputs, never a sample")
        out = _topk_gather(raw, elem, want, spec, keep, atol=atol, rtol=rtol,
                           poison=poison, values_want=values_want, gather=gather)
    else:
        if spec.get("range"):
            rows = np.frombuffer(raw[: n_all * eb], np.uint8).reshape(-1, eb)
            sub, w = rows[keep].tobytes(), want[keep]
        else:
            sub, w = raw, want
        if kind == "cosine":
            out = _cosine(sub, elem, w, spec["min"], poison, spec.get("norm"))
        else:
            out = dict(allclose(sub, elem, w))
        if spec.get("range") and not keep.any():
            # A range with no element here judged nothing: never a pass.
            out.update(ok=False, n=0, why="no element of the range "
                       f"[{spec['range'][0]}, {spec['range'][1]}) to judge")
        fb = out.get("first_bad")
        if fb and spec.get("range"):
            # An offset among the kept elements -> its place in ``raw``.
            fb["index"] = int(np.flatnonzero(keep)[fb["index"]])
    if spec:
        out["kind"] = kind
    if spec.get("range"):
        out["range"] = list(spec["range"])
    return out


def _topk_gather(raw, elem, want, spec, keep, *, atol, rtol, poison,
                 values_want, gather) -> dict:
    """A rows x k index output into ``input``: indices in range, unique per row, gathering the
    reference's value. Any valid set passes under ties."""
    if values_want is None or gather is None:
        raise ValueError("topk_gather needs the reference's values and the input")
    k, n = int(spec["k"]), int(spec["n"])
    idx = va.decode(raw, elem)
    cnt = idx.size
    if k <= 0 or n < k or cnt % k or cnt != int(spec.get("rows", cnt // k)) * k:
        raise ValueError(f"topk_gather: {cnt} indices do not cover the requested rows of {k}")
    pmask = va.poison_mask(raw, elem, poison)
    in_raw, in_elem = gather
    xin = va.decode(in_raw, in_elem)
    rows = np.arange(cnt, dtype=np.int64) // k
    if xin.size != (int(rows[-1]) + 1 if cnt else 0) * n:
        raise ValueError(f"topk_gather: the input holds {xin.size} elements, "
                         f"not {cnt // k} rows of {n}")
    with np.errstate(invalid="ignore"):
        inr = (idx >= 0) & (idx < n)
    # Indices are 32-bit or wider and rows under 0x7F7F7F7F, so no poison word is valid.
    valid = keep & ~pmask & inr
    flat = np.where(valid, rows * n + np.where(valid, idx, 0).astype(np.int64), 0)
    dup = np.zeros(cnt, dtype=bool)
    sel = np.flatnonzero(valid)
    if sel.size:
        keys = flat[sel]
        order = np.argsort(keys, kind="stable")
        same = keys[order[1:]] == keys[order[:-1]]
        dup[sel[order[1:][same]]] = True
    got_v = xin[flat]
    want_v = np.asarray(values_want).reshape(-1)
    if want_v.size != cnt:
        raise ValueError(f"topk_gather: {cnt} indices for {want_v.size} reference values")
    # Exact: a gathered element is an input element, so tolerances never excuse a wrong pick.
    if got_v.dtype.kind in "iu" or want_v.dtype.kind in "iu":
        mismatch, diff = integer_difference(got_v, want_v)
    else:
        with np.errstate(invalid="ignore", over="ignore"):
            mismatch = (got_v != want_v) & ~(np.isnan(got_v) & np.isnan(want_v))
            diff = np.abs(got_v - want_v)
    vok = ~mismatch & valid
    bad = keep & (~valid | dup | ~vok)
    nk = int(keep.sum())
    nbad = int(bad.sum())
    oor = int((keep & ~pmask & ~inr).sum())
    poisoned = int((keep & pmask).sum())
    ndup = int(dup.sum())
    nval = int((keep & valid & ~dup & ~vok).sum())
    fm = valid & np.isfinite(diff)
    out = {"ok": nbad == 0 and nk > 0, "n": nk, "bad": nbad, "far": nbad,
           "poisoned": poisoned, "out_of_range": oor, "duplicates": ndup,
           "value_mismatch": nval,
           "max_abs": float(diff[fm].max()) if fm.any() else 0.0}
    if nbad:
        i = int(np.argmax(bad))
        out["first_bad"] = {"index": i, "got": _num(idx[i]),
                            "want": _num(want_v[i])}
        parts = [f"{x} {w}" for x, w in ((poisoned, "never written (still the poison)"),
                                         (oor, f"out of [0, {n})"),
                                         (ndup, "repeated in their row"),
                                         (nval, "gather a value other than the "
                                          "reference's (compared exactly)"))
                 if x]
        out["why"] = (f"{nbad} of {nk} indices wrong: " + ", ".join(parts)
                      + f"; first at [{i}]: index {_num(idx[i])}")
    elif not nk:
        out["why"] = "no element to judge"
    return out


# An exact output passes ``min = 1``.
COSINE_EPS = 1e-12


def _cosine(raw, elem, want, minimum: float, poison, norm=None) -> dict:
    """Cosine similarity at least ``minimum`` less :data:`COSINE_EPS`, every element written;
    ``norm = [lo, hi]`` bounds |got| / |want|, which cosine cannot see."""
    got = va.decode(raw, elem).astype(np.float64)
    w = np.asarray(want, dtype=np.float64)
    pmask = va.poison_mask(raw, elem, poison)
    poisoned = int(pmask.sum())
    nonfin = int((~pmask & ~np.isfinite(got)).sum())
    ref_bad = int((~np.isfinite(w)).sum())
    n = int(got.size)
    out = {"n": n, "poisoned": poisoned, "kind": "cosine", "min": float(minimum)}
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(got - w)
    fm = np.isfinite(diff)
    out["max_abs"] = float(diff[fm].max()) if fm.any() else 0.0
    if ref_bad:
        # A NaN or infinity in the reference gives no direction to compare with.
        out.update(ok=False, bad=ref_bad, far=ref_bad,
                   why=f"the reference is not finite at {ref_bad} elements: a cosine "
                       "has no direction to compare with (fix the reference, or use "
                       "allclose)")
        return out
    if poisoned or nonfin or not n:
        out.update(ok=False, bad=poisoned + nonfin or 1, far=poisoned + nonfin or 1,
                   why=(f"{poisoned} never written (still the poison), "
                        f"{nonfin} not finite" if n else "no element to judge"))
        bad = pmask | ~np.isfinite(got)
        if bad.any():
            i = int(np.argmax(bad))
            out["first_bad"] = {"index": i, "got": float(got[i]), "want": float(w[i])}
        return out
    # Scale each vector by its largest magnitude so squares neither overflow nor underflow.
    sg, sw = float(np.abs(got).max()), float(np.abs(w).max())
    if sg > 0:
        got = got / sg
    if sw > 0:
        w = w / sw
    ng, nw = float(np.sqrt(np.dot(got, got))), float(np.sqrt(np.dot(w, w)))
    if ng == 0.0 and nw == 0.0:
        cos = 1.0
    elif ng == 0.0 or nw == 0.0:
        cos = 0.0
    else:
        cos = float(np.dot(got, w) / (ng * nw))
    ok = cos >= minimum - COSINE_EPS
    out.update(cosine=cos)
    why = None
    if not ok:
        why = (f"cosine similarity {cos:.6f} with the reference is under "
               f"{minimum:g}" + (" (one side is all zeros)"
                                 if (ng == 0.0) != (nw == 0.0) else ""))
    if norm is not None and not (ng == 0.0 and nw == 0.0):
        # Both all-zero pass. Scaled norms, then the scales, so no product over/underflows.
        ratio = ((ng / nw) * (sg / sw) if nw > 0 else
                 1.0 if ng == 0 else math.inf)
        out["norm_ratio"] = ratio
        if not norm[0] <= ratio <= norm[1]:
            ok = False
            why = (why + "; " if why else "") + (
                f"|got| / |want| = {ratio:.6g} is outside norm [{norm[0]:g}, {norm[1]:g}]")
    out.update(ok=ok, bad=0 if ok else n, far=0 if ok else n)
    if why:
        out["why"] = why
    return out


def _num(v):
    v = v.item()
    return v if isinstance(v, int) else float(v)
