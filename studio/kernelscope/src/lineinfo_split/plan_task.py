"""Named shapes, [sweep] and [task] (docs/PLAN_TASKS.md, docs/PLAN_SWEEPS.md)."""
from __future__ import annotations

import hashlib
import itertools
import math
import os
import re
from typing import Optional

from .plan_eval import INHERITED_SASS_KEY, PLAN_KEYS, PlanError, _tol_num

WORKER_RECIPE_DATA = ("rand", "perm", "ones", "randint", "offsets")
WORKER_RECIPE = "worker_recipe"

SHAPE_RESERVED = ("target", "check", "note", "grid", "block", "smem", "shmem", "cooperative", "args",
                  "expected")
SHAPE_CHECKS = ("all", "args")
_SHAPE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def plan_shape_names(state: dict) -> list:
    shapes = state.get("shapes")
    default = state.get("default_shape")
    if shapes is None:
        if default is not None:
            raise PlanError("contract", "'default_shape' names a shape, and "
                            "the plan has no [shapes.<name>] tables")
        return []
    if not isinstance(shapes, dict):
        raise PlanError("contract", "'shapes' must be a table of named shapes [shapes.<name>]")
    if not shapes:
        raise PlanError("contract", "'shapes' needs at least one shape [shapes.<name>]")
    for nm, sh in shapes.items():
        if not isinstance(nm, str) or not _SHAPE_NAME.fullmatch(nm):
            raise PlanError("contract", f"shape {nm!r}: a shape name is a word "
                            "([A-Za-z0-9_-], at most 64 characters)")
        if not isinstance(sh, dict):
            raise PlanError("contract", f"shape {nm!r} must be a table of dims "
                            f"values (and {', '.join(SHAPE_RESERVED)})")
    if default is not None and (not isinstance(default, str) or default not in shapes):
        raise PlanError("contract", f"'default_shape' = {default!r} names no shape (shapes: {list(shapes)})")
    return list(shapes)


def _task_variant(state: dict, name: str) -> dict:
    task = state.get("task") if isinstance(state.get("task"), dict) else {}
    check = task.get("check") if isinstance(task.get("check"), dict) else {}
    for v in check.get("input_variants") or []:
        if isinstance(v, dict) and (v.get("name") or v.get("variant")) == name:
            return v
        if isinstance(v, str) and v == name:
            return {"variant": v}
    raise PlanError("contract", f"no variant {name!r} in [task.check] input_variants")


def select_shape(state: dict, name: Optional[str] = None, variant: Optional[str] = None):
    if names := plan_shape_names(state):
        flat, info = _merge_shape(state, names, name)
    elif name is not None:
        raise PlanError("contract", f"shape {name!r}: the plan has no [shapes] tables")
    else:
        info, flat = None, state
    if variant is not None:
        v = _task_variant(state, variant)
        if isinstance(v.get("args"), dict):
            base = flat.get("args") if isinstance(flat.get("args"), dict) else {}
            flat = dict(flat, args=dict(base, **v["args"]))
    return flat, info


def _merge_shape(state: dict, names: list, name: Optional[str]):
    sel = name if name is not None else (state.get("default_shape") or names[0])
    if sel not in names:
        raise PlanError("contract", f"no shape {sel!r} (shapes: {names})")
    sh = state["shapes"][sel]
    what = f"shape {sel!r}"
    flat = {k: v for k, v in state.items() if k not in ("shapes", "default_shape")}
    target = sh.get("target", False)
    if not isinstance(target, bool):
        raise PlanError("contract", f"{what}: 'target' must be true or false")
    check = sh.get("check", "all")
    if check not in SHAPE_CHECKS:
        raise PlanError("contract", f"{what}: 'check' must be one of {list(SHAPE_CHECKS)}")
    note = sh.get("note", "")
    if not isinstance(note, str):
        raise PlanError("contract", f"{what}: 'note' must be a string")
    dims = state.get("dims")
    if isinstance(dims, dict):
        dims = dict(dims or {})
    elif dims is not None:
        raise PlanError("contract", "'dims' must be a dict {name: int|expr}")
    overlay = {k: v for k, v in sh.items() if k not in SHAPE_RESERVED}
    for k in overlay:
        if k == "num_sms":
            raise PlanError("contract", f"{what}: num_sms is the GPU's SM "
                            "count (a grid-X symbol), never a dim")
        if launch_key(k):
            raise PlanError("contract", f"{what}: {k!r} is a plan key, and a shape table holds dims and "
                                        f"{', '.join(SHAPE_RESERVED)} only: a shape cannot set {k!r}")
    if "smem" in sh and "shmem" in sh:
        raise PlanError("contract", f"{what}: 'smem' and 'shmem' are one key: give one")
    # a key that names a [sass_defines] entry and no dim sets that SASS define at this point, as a [sweep]
    # product over it does (docs/PLAN_DEFINES.md §5.2); plan_defines checks its value
    sass = {k: overlay.pop(k) for k in list(overlay) if sass_point_key(k, state)}
    if sass:
        flat["sass_defines"] = dict(state["sass_defines"], **sass)
    for k, v in overlay.items():
        if isinstance(v, bool) or not isinstance(v, (int, str)):
            raise PlanError("contract", f"{what}: dim {k!r} = {v!r} must be an int or a dims expression "
                                        f"(reserved keys: {', '.join(SHAPE_RESERVED)})")
    if overlay:
        dims = dict(dims or {}, **overlay)
    if isinstance(dims, dict) and "num_sms" in dims:
        raise PlanError("contract", "'dims': num_sms is the GPU's SM count (a grid-X symbol), never a dim of "
                                    "a plan with shapes")
    if dims:
        flat["dims"] = dims
    flat.update({k: sh[k] for k in ("grid", "block", "cooperative") if k in sh})
    if "smem" in sh or "shmem" in sh:
        flat.pop("smem", None)
        flat.pop("shmem", None)
        flat["smem"] = sh.get("smem", sh.get("shmem"))
    if "args" in sh:
        if not isinstance(sh["args"], dict):
            raise PlanError("contract", f"{what}: 'args' must be a table by parameter name")
        base = state.get("args") if isinstance(state.get("args"), dict) else {}
        flat["args"] = dict(base, **sh["args"])
    if "expected" in sh:
        exp = sh["expected"]
        if not isinstance(exp, dict):
            raise PlanError("contract", f"{what}: 'expected' must be a table by output name "
                                        f"([shapes.<name>.expected] out = [...] or {{h5, dataset}})")
        base = state.get("expected")
        if base is not None and not isinstance(base, dict):
            raise PlanError("contract", f"{what}: 'expected' overlays the plan's [expected] by name, so that "
                                        f"must be a table by output name too")
        flat["expected"] = dict(base or {}, **exp)
    return flat, {"shape": sel, "shapes": names, "target": target, "check": check, "note": note,
                  **({"sass": sorted(sass)} if sass else {})}


SWEEP_KEYS = ("points", "product", "draw", "max_points")
SWEEP_DRAW_DIM_KEYS = ("range", "count", "odd", "prime")
SWEEP_DEFAULT_MAX_POINTS = 64
SWEEP_MAX_POINTS = 256
SWEEP_BASE_SHAPE = "base"
SWEEP_TOO_LARGE = "sweep_too_large"
SWEEP_EMPTY = "sweep_empty"
SWEEP_CPP_DEFINE = "sweep_cpp_define"
_DIM_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    return all(n % f for f in range(3, math.isqrt(n) + 1, 2))


def _drawn(seed, dim: str, i: int, lo: int, hi: int, odd: bool, prime: bool, what: str) -> int:
    h = int.from_bytes(hashlib.sha256(f"{seed}|{dim}|{i}".encode("utf-8")).digest()[:8], "big")
    v = lo + h % (hi - lo + 1)
    if prime:
        # the nearest prime at or above the draw, else the nearest below it
        found = next((x for x in itertools.chain(range(v, hi + 1), range(v - 1, lo - 1, -1)) if _is_prime(x)),
                     None)
        if found is None:
            raise PlanError("contract", f"{what}: no prime in [{lo}, {hi}]")
        return found
    if odd and v % 2 == 0:
        v = v + 1 if v + 1 <= hi else v - 1
        if v < lo:
            raise PlanError("contract", f"{what}: no odd value in [{lo}, {hi}]")
    return v


def _point_name(prefix: str, dims: dict, fallback: str) -> str:
    name = prefix + "-".join(f"{k}{v}" for k, v in dims.items())
    return name if _SHAPE_NAME.fullmatch(name) else fallback


#: a refusal names at most this many of a plan's shapes or of a dim's values, then says how many more
NAMES_SAMPLE = 16


def sample_names(names, cap: int = NAMES_SAMPLE, total: Optional[int] = None) -> str:
    """``names`` as a short list for a refusal: the first ``cap``, then how many more of ``total``
    (default: all of ``names``)."""
    names = list(names)
    more = (len(names) if total is None else total) - len(names[:cap])
    return repr(names[:cap]).rstrip("]") + (f", ... and {more} more]" if more > 0 else "]")


def outside_sweep(shape, generated) -> list:
    """Why ``shape``, named the way a ``[sweep]`` product names its points (``B2-S300``), is none of
    the generated points ``generated`` ({point: dims}): ``[{dim, value, values, values_total}]``
    for each dim whose value no point has, else []. A name that does not read as such a point
    gives [], so the refusal says only that the shape is not there."""
    if not isinstance(shape, str) or not isinstance(generated, dict):
        return []
    values: dict = {}
    for dims in generated.values():
        for k, v in (dims or {}).items():
            vals = values.setdefault(k, [])
            if v not in vals:
                vals.append(v)
    got: dict = {}
    for part in shape.split("-"):
        # ASCII digits only (int() of "²" raises, and a product names its points in ASCII), and few enough that int() takes them (it refuses past 4300 digits)
        dim = max((k for k in values if part.startswith(k) and part[len(k):].isascii()
                   and part[len(k):].isdigit() and len(part) - len(k) <= 18), key=len, default=None)
        if dim is None or dim in got:
            return []
        got[dim] = int(part[len(dim):])
    if not got or set(got) != set(values):
        return []
    out = []
    for k, v in got.items():
        vals = sorted(values[k])
        if v not in vals:
            near = [x for x in (max((x for x in vals if x < v), default=None),
                                min((x for x in vals if x > v), default=None)) if x is not None]
            out.append({"dim": k, "value": v, "nearest": near, "values": vals[:NAMES_SAMPLE],
                        "values_total": len(vals)})
    return out


def _define_names(state: dict, table: str) -> set:
    """The names of the plan's ``[defines]`` or ``[sass_defines]`` table (checked where the plan is)."""
    names = state.get(table)
    return set(names) if isinstance(names, dict) else set()


def launch_key(k) -> bool:
    """Whether a shape table's or a ``[sweep]`` key ``k`` is one the launch reads (a shape's own key, or a plan
    key other than ``n``), so a point that sets it sets the launch's, never a dim or a define."""
    return k in SHAPE_RESERVED or k in PLAN_KEYS and k != "n"


def sass_point_key(k, state: dict) -> bool:
    """Whether a shape table's or a ``[sweep]`` key ``k`` sets a SASS define at its point: it names a
    ``[sass_defines]`` entry and no dim, since a key that names a dim stays a dim (docs/PLAN_DEFINES.md §5.2),
    and the kernel's own block or its plan file declares that entry: one only a ``#plan`` block above gave
    (``INHERITED_SASS_KEY``) feeds ``#NAME`` rows and leaves the kernel's own keys dims (§3)."""
    dims = state.get("dims") if isinstance(state.get("dims"), dict) else {}
    return (k in _define_names(state, "sass_defines") and k not in dims
            and k not in (state.get(INHERITED_SASS_KEY) or ()))


def _sweep_dim_key(k, what, state: dict) -> bool:
    """Check one [sweep] product or draw key -> whether it sets a SASS define at each generated point instead
    of a dim (:func:`sass_point_key`). A C++ ``[defines]`` entry that is no dim refuses, because a sweep never
    compiles once per point (docs/PLAN_DEFINES.md §5.3)."""
    sass = isinstance(k, str) and sass_point_key(k, state)
    if sass:
        from .plan_defines import sass_name_reserved, sass_reserved_error
        if sass_name_reserved(k):
            raise sass_reserved_error(k)
        return True
    dims = state.get("dims") if isinstance(state.get("dims"), dict) else {}
    if isinstance(k, str) and k in _define_names(state, "defines") and k not in dims:
        words = f"{what}: {k} is a C++ define ([defines]), and a sweep never compiles once per point."
        err = PlanError("contract",
                        f"{words} Either move it to [sass_defines] if only inline SASS reads it, or write one "
                        "kernel per value that calls the shared code with the value as a template argument, each "
                        "under its own #plan block, and sweep over the kernels (functions = [...])",
                        code=SWEEP_CPP_DEFINE)
        # a define that a #plan block above gave gets other advice (plan_eval._say_inherited)
        err.define, err.words = k, words
        raise err
    if not isinstance(k, str) or not _DIM_NAME_RE.fullmatch(k) or k == "num_sms":
        raise PlanError("contract", f"{what}: {k!r} is not a dim name")
    if launch_key(k):
        raise PlanError("contract",
                        f"{what}: the dim {k!r} has the name of a shape/plan key, so a generated point would "
                        f"set the launch's {k!r} instead of the dim: rename the dim (in [dims] and its uses)")
    return False


def _sass_point_value(name: str, value, what: str) -> None:
    """Refuse a point's value of the SASS define ``name`` that ``[sass_defines]`` would refuse: a number C++
    and the assembler read alike (plan_defines.read_plan_defines)."""
    from .plan_defines import read_plan_defines
    try:
        read_plan_defines({"sass_defines": {name: value}})
    except PlanError as e:
        raise PlanError("contract", f"{what}: {e}", code=e.code) from None


def _draw_specs(draw, state: dict):
    if not isinstance(draw, dict):
        raise PlanError("contract", "[sweep] draw must be a table {seed, count?, dim = {range, ...}}")
    seed = draw.get("seed", "eval")
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise PlanError("contract", "[sweep] draw.seed must be an int or a string")
    top_count = draw.get("count")
    specs = {}
    for k, v in draw.items():
        if k in ("seed", "count"):
            continue
        _sweep_dim_key(k, "[sweep] draw", state)
        d = _closed_table(v, SWEEP_DRAW_DIM_KEYS, f"[sweep] draw.{k}")
        rng = d.get("range")
        if not isinstance(rng, list) or len(rng) != 2 or any(isinstance(x, bool) or not isinstance(x, int)
                                                             for x in rng) or not 1 <= rng[0] <= rng[1]:
            raise PlanError("contract", f"[sweep] draw.{k}.range must be [lo, hi], ints with 1 <= lo <= hi")
        for b in ("odd", "prime"):
            if b in d and not isinstance(d[b], bool):
                raise PlanError("contract", f"[sweep] draw.{k}.{b} must be true or false")
        specs[k] = d
    if not specs:
        raise PlanError("contract", "[sweep] draw names no dim to draw")
    counts = {d.get("count", top_count) for d in specs.values()}
    if len(counts) != 1 or None in counts:
        raise PlanError("contract", "[sweep] draw: give one count (draw."
                        "count, or the same count on every dim)")
    count = counts.pop()
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= SWEEP_MAX_POINTS:
        raise PlanError("contract", f"[sweep] draw count must be an int in [1, {SWEEP_MAX_POINTS}]",
                        code=(SWEEP_TOO_LARGE if isinstance(count, int) and not isinstance(count, bool)
                              and count > SWEEP_MAX_POINTS else None))
    return seed, count, specs


def expand_sweep(state: dict):
    sw = state.get("sweep")
    if sw is None:
        return state, None
    sw = _closed_table(sw, SWEEP_KEYS, "[sweep]")
    declared = plan_shape_names(state)
    mp = sw.get("max_points", SWEEP_DEFAULT_MAX_POINTS)
    if isinstance(mp, bool) or not isinstance(mp, int) or not 1 <= mp <= SWEEP_MAX_POINTS:
        raise PlanError("contract", f"[sweep] max_points must be an int in [1, {SWEEP_MAX_POINTS}]")
    gen: dict = {}
    if sw.get("product") is not None:
        for name, dims in _product_points(sw["product"], state):
            _add_sweep_point(gen, declared, name, dims, "[sweep] product")
    draw_info = None
    if sw.get("draw") is not None:
        seed, count, specs = _draw_specs(sw["draw"], state)
        for i in range(count):
            dims = {k: _drawn(seed, k, i, d["range"][0], d["range"][1],
                              d.get("odd", not d.get("prime", False)), d.get("prime", False),
                              f"[sweep] draw.{k}") for k, d in specs.items()}
            _add_sweep_point(gen, declared, _point_name(f"d{i}-", dims, f"d{i}"), dims, "[sweep] draw")
        draw_info = {"seed": seed, "count": count}
    points = _sweep_points(sw.get("points"), declared, gen, mp)
    out = dict(state)
    shapes = dict(state.get("shapes") or {})
    if not declared and gen:
        shapes = {SWEEP_BASE_SHAPE: {}}
        out["default_shape"] = state.get("default_shape") or SWEEP_BASE_SHAPE
    shapes.update({k: dict(v) for k, v in gen.items()})
    out["shapes"] = shapes
    info = {"points": points, "max_points": mp, "generated": {k: dict(v) for k, v in gen.items()}}
    if draw_info is not None:
        info["draw"] = draw_info
    if isinstance(state.get("sass_defines"), dict):
        # the sweep keys that set a SASS define, as the plan reads them, so a reader of the evaluation never
        # guesses (serve/sweep_ops.KernelPoints.generated_dims)
        info["sass_keys"] = sorted({k for part in ("product", "draw") if isinstance(sw.get(part), dict)
                                    for k in sw[part] if sass_point_key(k, state)})
    return out, info


def _add_sweep_point(gen: dict, declared: list, name: str, dims: dict, what: str) -> None:
    if name in declared or name in gen or name == SWEEP_BASE_SHAPE:
        raise PlanError("contract", f"{what}: the generated point {name!r} collides with another shape: "
                                    f"rename the declared shape")
    gen[name] = dims
    if len(gen) > SWEEP_MAX_POINTS:
        raise PlanError("contract", f"[sweep] generates more than "
                        f"{SWEEP_MAX_POINTS} points", code=SWEEP_TOO_LARGE)


def _product_points(prod, state: dict):
    if not isinstance(prod, dict) or not prod:
        raise PlanError("contract", "[sweep] product must be a table {dim = [values], ...}")
    total = 1
    for k, vals in prod.items():
        sass = _sweep_dim_key(k, "[sweep] product", state)
        if sass and (not isinstance(vals, list) or not vals):
            from .plan_defines import PLAN_DEFINES_BAD
            raise PlanError("contract", f"[sweep] product.{k} must be a nonempty list of values of the SASS "
                                        "define", code=PLAN_DEFINES_BAD)
        if not sass and (not isinstance(vals, list) or not vals or any(
                isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in vals)):
            # 0 is a dim value (resolve_dims), and the natural off of an on/off dim
            raise PlanError("contract", f"[sweep] product.{k} must be a nonempty list of ints >= 0")
        for v in vals if sass else ():
            _sass_point_value(k, v, f"[sweep] product.{k}")
        if len(set(vals)) != len(vals):
            raise PlanError("contract", f"[sweep] product.{k} repeats a value")
        total *= len(vals)
    if total > SWEEP_MAX_POINTS:
        raise PlanError("contract", f"[sweep] product makes {total} points, over the ceiling "
                                    f"{SWEEP_MAX_POINTS}", code=SWEEP_TOO_LARGE)
    keys = list(prod)
    for i, combo in enumerate(itertools.product(*(prod[k] for k in keys))):
        dims = dict(zip(keys, combo))
        yield _point_name("", dims, f"p{i}"), dims


def _sweep_points(pts, declared: list, gen: dict, mp: int) -> list:
    if pts is None:
        pts = list(declared)
    elif not isinstance(pts, list) or any(not isinstance(x, str) for x in pts):
        raise PlanError("contract", "[sweep] points must be a list of shape names, such as "
                                    "points = [\"small\", \"big\"] for [shapes] tables small and big; "
                                    "a size goes in a [shapes] table, never in points")
    points = list(pts) + list(gen)
    known = set(declared) | set(gen) | ({SWEEP_BASE_SHAPE} if not declared and gen else set())
    for nm in pts:
        if nm not in known:
            raise PlanError("contract", f"[sweep] points: no shape {nm!r} (shapes: {sample_names(sorted(known))})",
                            code="shape_not_found")
    if len(set(points)) != len(points):
        raise PlanError("contract", "[sweep] names a point twice")
    if not points:
        raise PlanError("contract", "[sweep] has no points", code=SWEEP_EMPTY)
    if len(points) > mp:
        raise PlanError("contract", f"[sweep] has {len(points)} points, over max_points = {mp}: nothing is "
                                    f"evaluated or run", code=SWEEP_TOO_LARGE)
    return points


TASK_KEYS = ("name", "summary", "arch", "entry", "baseline", "holdout", "check", "sol", "timing", "build",
             "provenance")
TASK_CHECK_KEYS = ("reference", "inout", "fixed", "scratch", "max_bad_frac", "input_variants", "variant_tol",
                   "deterministic", "suspicious_speedup", "allow_device_globals", "compare")
TASK_COMPARE_KINDS = {"allclose": ("kind", "range"), "topk_gather": ("kind", "values", "input", "k", "range"),
                      "cosine": ("kind", "min", "norm", "range")}
_INT_ELEMS = ("i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64")
_INDEX_ELEMS = ("i32", "u32", "i64", "u64")
_POISON_2_32 = 0x7F7F7F7F
TASK_SOL_KINDS = ("streamed", "resident", "written")
TASK_SOL_KEYS = ("bytes", "flops", *TASK_SOL_KINDS, "peak_bw", "peak_flops", "resident_args")
TASK_TIMING_KEYS = ("rounds", "benchtime", "warmup", "l2_mode", "l2_start", "accept", "eval_timeout_s",
                    "baseline_arm", "min_gain", "confirm", "dither")
TASK_BUILD_KEYS = ("nvcc_flags",)
TASK_PROVENANCE_KEYS = ("repo", "commit", "path", "license", "copyright")
TASK_VARIANT_KEYS = ("name", "variant", "inputs", "args", "build")
_TIMING_TYPES = {"rounds": int, "benchtime": (int, float), "warmup": int, "l2_mode": str, "l2_start": str,
                 "accept": str, "eval_timeout_s": (int, float), "baseline_arm": bool,
                 "min_gain": (int, float), "confirm": bool, "dither": bool}


def _closed_table(v, keys, what: str) -> dict:
    if v is None:
        return {}
    if not isinstance(v, dict):
        raise PlanError("contract", f"{what} must be a table")
    if unknown := sorted(k for k in v if k not in keys):
        raise PlanError("contract", f"{what}: unknown key(s) " + ", ".join(repr(k) for k in unknown)
                        + f" — known: {', '.join(keys)}")
    return v


def _rel_file(v, what: str) -> str:
    if not isinstance(v, str) or not v or os.path.isabs(v) or ".." in v.replace("\\", "/").split("/"):
        raise PlanError("contract", f"{what} must be a file path relative to "
                        f"the plan, inside its directory (got {v!r})")
    return v


class _TaskNames:
    # the kernel's parameters as [task] names them, with the counts and dims its checks read
    def __init__(self, params, by_name, roles, outs, counts, dims_res):
        self.params, self.by_name, self.roles = params, by_name, roles
        self.outs, self.counts, self.dims_res = outs, counts or {}, dims_res
        self.bufs = [p["name"] for p in params if p["kind"] == "buffer"]

    def count(self, name) -> int:
        pi = self.by_name[name]
        return int(self.counts.get(pi) or self.params[pi].get("count") or 0)

    def is_buffer(self, nm) -> bool:
        return nm in self.by_name and self.params[self.by_name[nm]]["kind"] == "buffer"

    def role(self, nm):
        return self.roles.get(self.by_name[nm])

    def names(self, v, what: str, role: Optional[str] = None) -> list:
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v) or len(set(v)) != len(v):
            raise PlanError("contract", f"{what} must be a list of distinct buffer names")
        for nm in v:
            if not self.is_buffer(nm):
                raise PlanError("contract", f"{what}: {nm!r} is not a buffer "
                                f"parameter (buffers: {self.bufs})")
            r = self.role(nm)
            if role == "output" and r != "output":
                raise PlanError("contract", f"{what}: {nm!r} is not an output "
                                "(list the outputs in 'outputs')")
            if role == "input" and r != "input":
                raise PlanError("contract", f"{what}: {nm!r} is not an input buffer (it is an output)")
        return list(v)


def _compare_int(v, what: str, dims_res: dict) -> int:
    from .abi import DimError, eval_dim
    if isinstance(v, bool) or not isinstance(v, (int, str)):
        raise PlanError("contract", f"{what} must be an integer or an expression of the dims (got {v!r})")
    try:
        return int(eval_dim(v, dims_res))
    except DimError as e:
        raise PlanError("contract", f"{what} {v!r}: {e}")


def _resolve_compare(ck: dict, names: _TaskNames, scratch, max_bad_frac) -> dict:
    cmp_ = ck.get("compare", {})
    if not isinstance(cmp_, dict):
        raise PlanError("contract", "[task.check] compare must be a table keyed by output name")
    outs = names.outs
    out = {}
    for o, ent in cmp_.items():
        what = f"[task.check.compare] {o}"
        if o not in outs:
            raise PlanError("contract", f"{what}: not an output (outputs: {outs})")
        if not isinstance(ent, dict):
            raise PlanError("contract", f"{what} must be a table {{ kind = ..., ... }}")
        kind = ent.get("kind", "allclose")
        if kind not in TASK_COMPARE_KINDS:
            raise PlanError("contract", f"{what}: kind {kind!r} is not one of {list(TASK_COMPARE_KINDS)}")
        _closed_table(ent, TASK_COMPARE_KINDS[kind], f"{what} ({kind})")
        n_o = names.count(o)
        r = {"kind": kind}
        if kind == "topk_gather":
            r.update(_compare_topk_gather(ent, o, what, n_o, names, scratch))
        elif kind == "cosine":
            m = ent.get("min")
            if isinstance(m, bool) or not isinstance(m, (int, float)) or not 0 < m <= 1:
                raise PlanError("contract", f"{what}.min must be a number in (0, 1]")
            r["min"] = float(m)
            if "norm" in ent:
                nm = ent["norm"]
                if not isinstance(nm, list) or len(nm) != 2 or any(isinstance(x, bool) or not isinstance(
                        x, (int, float)) for x in nm) or not 0 <= nm[0] <= nm[1] or nm[1] <= 0:
                    raise PlanError("contract", f"{what}.norm must be [lo, hi], numbers with 0 <= lo <= hi "
                                                f"and hi > 0: the bounds of |got| / |want|")
                r["norm"] = [float(nm[0]), float(nm[1])]
        if "range" in ent:
            rg = ent["range"]
            if not isinstance(rg, list) or len(rg) != 2:
                raise PlanError("contract",
                                f"{what}.range must be [lo, hi]: flat element offsets of the output")
            lo = _compare_int(rg[0], f"{what}.range[0]", names.dims_res)
            hi = _compare_int(rg[1], f"{what}.range[1]", names.dims_res)
            if not 0 <= lo < hi <= n_o:
                raise PlanError("contract", f"{what}.range = [{lo}, {hi}] must have 0 <= lo < hi <= {n_o} "
                                            f"(the output's count)")
            r["range"] = [lo, hi]
        if kind != "allclose" and max_bad_frac.get(o):
            raise PlanError("contract", f"{what}: max_bad_frac excuses near misses of an allclose compare; a "
                                        f"{kind} output takes none (give max_bad_frac per output)")
        if r != {"kind": "allclose"}:
            out[o] = r
    return out


def _compare_topk_gather(ent: dict, o: str, what: str, n_o: int, names: _TaskNames, scratch) -> dict:
    outs, params, by_name, count = names.outs, names.params, names.by_name, names.count
    elem = params[by_name[o]].get("elem")
    if elem not in _INT_ELEMS:
        raise PlanError("contract", f"{what}: a topk_gather output holds indices: its elem must be an "
                                    f"integer (it is {elem!r})")
    if elem not in _INDEX_ELEMS:
        raise PlanError("contract", f"{what}: a topk_gather index elem must be 32 bits or more ({elem} is "
                                    f"narrower): there a poison word (0xFF.., 0x7F..) can be a valid index, "
                                    f"and an unwritten element among ties would pass")
    for key in ("values", "input", "k"):
        if key not in ent:
            raise PlanError("contract", f"{what}: topk_gather needs '{key}'")
    v, inp = ent["values"], ent["input"]
    if not isinstance(v, str) or v not in outs or v == o:
        raise PlanError("contract", f"{what}.values {v!r} must name another output (outputs: {outs})")
    if count(v) != n_o:
        raise PlanError("contract",
                        f"{what}.values {v!r} holds {count(v)} elements, {o!r} {n_o}: one value per index")
    if not isinstance(inp, str) or inp not in by_name \
            or params[by_name[inp]]["kind"] != "buffer" \
            or names.roles.get(by_name[inp]) != "input" or inp in scratch:
        raise PlanError("contract", f"{what}.input {inp!r} must name "
                        "an input buffer (not an output or scratch)")
    k = _compare_int(ent["k"], f"{what}.k", names.dims_res)
    if k < 1 or n_o % k:
        raise PlanError("contract",
                        f"{what}.k = {k}: {o!r} holds {n_o} indices, not a whole number of rows of k")
    rows = n_o // k
    n_in = count(inp)
    if n_in % rows:
        raise PlanError("contract", f"{what}: input {inp!r} holds {n_in} elements, not {rows} rows (the rows "
                                    f"of {o!r}: {n_o} // k)")
    if elem in ("i32", "u32") and n_in // rows > _POISON_2_32:
        raise PlanError("contract",
                        f"{what}: a row of {inp!r} holds {n_in // rows} elements, past 0x7F7F7F7F: the "
                        f"second poison word would be a valid 32-bit index (use an i64 or u64 index output)")
    if k > n_in // rows:
        raise PlanError("contract", f"{what}.k = {k} is more than a row of {inp!r} holds ({n_in // rows})")
    return {"values": v, "input": inp, "k": k, "rows": rows, "n": n_in // rows}


def _resolve_task(task, *, params, by_name, roles, dims_res, outputs_order=None, counts=None) -> dict:
    t = _closed_table(task, TASK_KEYS, "[task]")
    out = {}
    for k in ("name", "arch", "entry"):
        if not isinstance(t.get(k), str) or not t[k].strip():
            raise PlanError("contract", f"[task] {k} must be a non-empty string")
        out[k] = t[k]
    out["summary"] = t.get("summary", "")
    if not isinstance(out["summary"], str):
        raise PlanError("contract", "[task] summary must be a string")
    out["baseline"] = _rel_file(t.get("baseline", "baseline.cu"), "[task] baseline")
    out["holdout"] = t.get("holdout", False)
    if not isinstance(out["holdout"], bool):
        raise PlanError("contract", "[task] holdout must be true or false")
    outs = [p["name"] for i, p in enumerate(params) if p["kind"] == "buffer" and roles.get(i) == "output"]
    if isinstance(outputs_order, (list, tuple)) and sorted(outputs_order) == sorted(outs):
        outs = list(outputs_order)
    names = _TaskNames(params, by_name, roles, outs, counts, dims_res)
    out["outputs"] = outs
    out["check"] = _task_check(t.get("check"), names)
    out["sol"] = _task_sol(t.get("sol"), names)
    tm = _closed_table(t.get("timing"), TASK_TIMING_KEYS, "[task.timing]")
    for k, v in tm.items():
        ty = _TIMING_TYPES[k]
        if isinstance(v, bool) and ty is not bool or not isinstance(v, ty):
            raise PlanError("contract", f"[task.timing] {k} = {v!r} has the wrong type")
    if "l2_mode" in tm and "l2_start" in tm:
        raise PlanError("contract", "[task.timing] gives l2_mode and l2_start: one L2 start state, one key")
    from rsi_core.l2_policy import L2_MODES, L2_STARTS
    if "l2_start" in tm and tm["l2_start"] not in L2_STARTS:
        raise PlanError("contract", f"[task.timing] l2_start must be one of {list(L2_STARTS)}")
    if "l2_mode" in tm and tm["l2_mode"] not in L2_MODES:
        raise PlanError("contract", f"[task.timing] l2_mode must be one of {list(L2_MODES)}")
    out["timing"] = dict(tm)
    b = _closed_table(t.get("build"), TASK_BUILD_KEYS, "[task.build]")
    if "nvcc_flags" in b and (not isinstance(b["nvcc_flags"], list) or not all(
            isinstance(x, str) for x in b["nvcc_flags"])):
        raise PlanError("contract", "[task.build] nvcc_flags must be a list of strings")
    out["build"] = dict(b)
    pv = _closed_table(t.get("provenance"), TASK_PROVENANCE_KEYS, "[task.provenance]")
    for k, v in pv.items():
        if not isinstance(v, str):
            raise PlanError("contract", f"[task.provenance] {k} must be a string")
    out["provenance"] = dict(pv)
    return out


def _frac(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < 1:
        raise PlanError("contract", f"{what} must be a number in [0, 1)")
    return float(v)


def _task_check(check, names: _TaskNames) -> dict:
    outs = names.outs
    ck = _closed_table(check, TASK_CHECK_KEYS, "[task.check]")
    ref = ck.get("reference")
    if not isinstance(ref, str) or ref.count(":") != 1 or not all(ref.split(":")):
        raise PlanError("contract", "[task.check] reference must be \"<file>.py:<function>\"")
    _rel_file(ref.split(":")[0], "[task.check] reference")
    c = {"reference": ref, "inout": names.names(ck.get("inout", []), "[task.check] inout", "output"),
         "fixed": names.names(ck.get("fixed", []), "[task.check] fixed", "input"),
         "scratch": names.names(ck.get("scratch", []), "[task.check] scratch", "input")}
    mbf = ck.get("max_bad_frac", 0.0)
    if isinstance(mbf, dict):
        names.names(list(mbf), "[task.check] max_bad_frac", "output")
        c["max_bad_frac"] = {o: _frac(mbf.get(o, 0.0), f"[task.check] max_bad_frac.{o}") for o in outs}
    else:
        f = _frac(mbf, "[task.check] max_bad_frac")
        c["max_bad_frac"] = {o: f for o in outs}
    c["compare"] = _resolve_compare(ck, names, c["scratch"], c["max_bad_frac"])
    c["input_variants"] = _task_variants(ck.get("input_variants") or [], names, c)
    c["variant_tol"] = _task_variant_tol(ck.get("variant_tol", {}), names,
                                         {v["name"] for v in c["input_variants"]})
    for k, default in (("deterministic", True), ("allow_device_globals", False)):
        c[k] = ck.get(k, default)
        if not isinstance(c[k], bool):
            raise PlanError("contract", f"[task.check] {k} must be true or false")
    sus = ck.get("suspicious_speedup", 5.0)
    if isinstance(sus, bool) or not isinstance(sus, (int, float)):
        raise PlanError("contract", "[task.check] suspicious_speedup must be a number")
    c["suspicious_speedup"] = float(sus)
    return c


def _task_variants(raw, names: _TaskNames, c: dict) -> list:
    variants, seen = [], set()
    for i, v in enumerate(raw):
        what = f"[task.check] input_variants[{i}]"
        if isinstance(v, str):
            if not v.strip():
                raise PlanError("contract", f"{what} is an empty string")
            ent = {"name": v, "variant": v}
        elif isinstance(v, dict):
            ent = _task_variant_table(v, what, names, c)
        else:
            raise PlanError("contract", f"{what} must be a variant string or a table")
        if ent["name"] in seen or ent["name"] == "args":
            raise PlanError("contract", f"{what}: the name {ent['name']!r} is taken (every variant needs its "
                                        f"own name; 'args' is the inputs as written)")
        seen.add(ent["name"])
        variants.append(ent)
    return variants


def _task_variant_table(v: dict, what: str, names: _TaskNames, c: dict) -> dict:
    _closed_table(v, TASK_VARIANT_KEYS, what)
    ent = {}
    if "variant" in v:
        if not isinstance(v["variant"], str) or not v["variant"].strip():
            raise PlanError("contract", f"{what}.variant must be a variant string (BASE[*SCALE][+OFFSET])")
        ent["variant"] = v["variant"]
    nm = v.get("name", ent.get("variant"))
    if not isinstance(nm, str) or not nm.strip():
        raise PlanError("contract", f"{what} needs a 'name' (or a 'variant' string that names it)")
    ent = {"name": nm, **ent}
    if "inputs" in v:
        if "variant" not in v:
            raise PlanError("contract", f"{what}: 'inputs' target the 'variant' string; give one")
        ent["inputs"] = names.names(v["inputs"], f"{what}.inputs", "input")
        if not ent["inputs"]:
            raise PlanError("contract", f"{what}.inputs is empty: it would target no input (drop the key to "
                                        f"target every float input)")
        if hit := sorted(set(ent["inputs"]) & set(c["fixed"])):
            raise PlanError("contract", f"{what}.inputs names {hit}, "
                            "which [task.check] fixed keeps as written")
    if "args" in v:
        a = v["args"]
        if not isinstance(a, dict) or not a:
            raise PlanError("contract", f"{what}.args must be a table of fill bindings by parameter name")
        for anm in a:
            if not names.is_buffer(anm):
                raise PlanError("contract", f"{what}.args: {anm!r} is not a buffer parameter ({names.bufs})")
            if anm in c["fixed"] or anm in c["scratch"]:
                raise PlanError("contract",
                                f"{what}.args: {anm!r} is in [task.check] "
                                f"{'fixed' if anm in c['fixed'] else 'scratch'}: no variant rebinds it")
            if names.role(anm) == "output" and anm not in c["inout"]:
                raise PlanError("contract", f"{what}.args: {anm!r} is an output, and only an input or an "
                                            f"inout buffer has an input to vary")
        ent["args"] = dict(a)
    if "build" in v:
        b = v["build"]
        if not isinstance(b, str) or not b.isidentifier():
            raise PlanError("contract", f"{what}.build must name a function of the reference's file (an "
                                        f"identifier; got {b!r})")
        ent["build"] = b
    if "variant" not in ent and "args" not in ent and "build" not in ent:
        raise PlanError("contract", f"{what} needs 'variant', 'args' or 'build'")
    return ent


def _task_variant_tol(vt, names: _TaskNames, seen: set) -> dict:
    if not isinstance(vt, dict):
        raise PlanError("contract", "[task.check] variant_tol must map variant names to {atol, rtol}")
    out = {}
    for vn, tt in vt.items():
        what = f"[task.check] variant_tol[{vn!r}]"
        if vn not in seen:
            raise PlanError("contract", f"{what}: no such variant in input_variants ({sorted(seen)})")
        _closed_table(tt, ("atol", "rtol"), what)
        ent = {}
        for k, x in tt.items():
            if isinstance(x, dict):
                names.names(list(x), f"{what}.{k}", "output")
                ent[k] = {o: _tol_num(x, o, f"{what}.{k}") for o in x}
            else:
                ent[k] = _tol_num(tt, k, what)
        out[vn] = ent
    return out


def _task_sol(sol, names: _TaskNames) -> dict:
    from .abi import DimError, eval_dim
    so = _closed_table(sol, TASK_SOL_KEYS, "[task.sol]")
    out = {}
    for k in [k for k in ("bytes", "flops", *TASK_SOL_KINDS) if k in so]:
        try:
            val = int(eval_dim(so[k], names.dims_res, bound=1 << 62))
        except DimError as e:
            raise PlanError("contract", f"[task.sol] {k} {so[k]!r}: {e}")
        if val < 0:
            raise PlanError("contract", f"[task.sol] {k} = {val}: must be >= 0")
        out[k] = val
    if "resident_args" in so:
        out["resident_args"] = names.names(so["resident_args"], "[task.sol] resident_args")
    for k in ("peak_bw", "peak_flops"):
        if k in so:
            v = so[k]
            if not (isinstance(v, str)
                    and v) and (isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0):
                raise PlanError("contract", f"[task.sol] {k} must be a peak name or a positive number")
            out[k] = v
    return out
