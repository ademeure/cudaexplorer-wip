"""Derive the launch argument binding from the kernel's ABI parameter types."""
# dtype and direction come from the parameter type string (AST canonical spelling or the
# demangled symbol): ``const T*`` is an input, ``T*`` an output; halves, every integer width and
# CUDA vector types are element code plus lanes, never a per-kernel table. Buffer sizes and
# integer scalars come from the dim vocabulary (a scalar named like a dim takes its value;
# buffers get max(floor, nthreads, buffer_elems)); without dims the historical heuristic holds
# (count max(4096, nthreads), int scalars nthreads, floats 1.0). Dim expressions use a closed
# evaluator, never eval. An unmodelled type is a structured refusal naming the parameter and the
# route that works (refusal_hint).
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

ELEM_BYTES = {"f64": 8, "f32": 4, "f16": 2, "bf16": 2,
              "i64": 8, "u64": 8, "i32": 4, "u32": 4,
              "i16": 2, "u16": 2, "i8": 1, "u8": 1}
INT_ELEMS = ("i64", "u64", "i32", "u32", "i16", "u16", "i8", "u8")

# base type -> (elem, lanes): a float4 buffer of N elements is an f32 buffer of 4N
_BASE_TYPES: Dict[str, Tuple[str, int]] = {
    "float": ("f32", 1), "double": ("f64", 1),
    "__half": ("f16", 1), "half": ("f16", 1),
    "__nv_bfloat16": ("bf16", 1), "nv_bfloat16": ("bf16", 1),
    "bool": ("u8", 1),
    "char": ("i8", 1), "signed char": ("i8", 1), "int8_t": ("i8", 1),
    "unsigned char": ("u8", 1), "uint8_t": ("u8", 1),
    "short": ("i16", 1), "int16_t": ("i16", 1),
    "unsigned short": ("u16", 1), "uint16_t": ("u16", 1),
    "int": ("i32", 1), "int32_t": ("i32", 1),
    "unsigned": ("u32", 1), "unsigned int": ("u32", 1), "uint32_t": ("u32", 1),
    "long": ("i64", 1), "long long": ("i64", 1), "int64_t": ("i64", 1),
    "ptrdiff_t": ("i64", 1),
    "unsigned long": ("u64", 1), "unsigned long long": ("u64", 1),
    "uint64_t": ("u64", 1), "size_t": ("u64", 1),
    "float2": ("f32", 2), "float3": ("f32", 3), "float4": ("f32", 4),
    "double2": ("f64", 2), "double4": ("f64", 4),
    "int2": ("i32", 2), "int3": ("i32", 3), "int4": ("i32", 4),
    "uint2": ("u32", 2), "uint3": ("u32", 3), "uint4": ("u32", 4),
    "longlong2": ("i64", 2), "ulonglong2": ("u64", 2),
    "short2": ("i16", 2), "short4": ("i16", 4),
    "ushort2": ("u16", 2), "ushort4": ("u16", 4),
    "char4": ("i8", 4), "uchar4": ("u8", 4),
    "__half2": ("f16", 2), "half2": ("f16", 2),
    "__nv_bfloat162": ("bf16", 2), "nv_bfloat162": ("bf16", 2),
}
# Scalars keep native widths (a short is 2 bytes in the param buffer; widening misaligns later
# params). Half scalars refuse: the wire has none.
_SCALAR_CTYPE = {"f32": "f32", "f64": "f64", "i32": "i32", "u32": "u32",
                 "i16": "i16", "u16": "u16", "i8": "i8", "u8": "u8",
                 "i64": "i64", "u64": "u64"}

# An empty std:: tag struct is sizeof 1, align 1: a u8 scalar of padding (a user type of the same
# name has no such guarantee).
_TAG_STRUCT = re.compile(r"^std::(integral_constant|bool_constant)<")


def parse_param_type(spelling: str) -> Optional[dict]:
    """One parameter type string -> ``{kind, base, elem, lanes, const}``, else None."""
    s = " ".join(str(spelling).split())
    if not s:
        return None
    s = re.sub(r"\[[^\]]*\]", "*", s)
    ptr_depth = s.count("*")
    if "&" in s:
        return None                        # pass-by-reference: not launchable
    # only const before the first '*' counts: the question is whether the kernel may write
    # through the pointer ("float* const p" is an output)
    pointee = s.split("*", 1)[0] if ptr_depth else s
    is_const = "const" in pointee.split()
    words = [w for w in s.replace("*", " ").split() if w not in
             ("const", "volatile", "__restrict__", "restrict", "__restrict")]
    base = " ".join(words)
    if ptr_depth == 0 and _TAG_STRUCT.match(base):
        return {"kind": "scalar", "base": base, "elem": "u8", "lanes": 1,
                "const": False, "tag": True}
    if base in ("struct", "class", "enum"):
        return None
    hit = _BASE_TYPES.get(base)
    if hit is None:
        for pfx in ("struct ", "class ", "enum "):
            if base.startswith(pfx):
                hit = _BASE_TYPES.get(base[len(pfx):])
                break
    if hit is None:
        return None
    elem, lanes = hit
    if ptr_depth >= 2:
        # T** holds device addresses nothing here can seed: a per-kernel override must bind it
        return None
    if ptr_depth >= 1:
        return {"kind": "buffer", "base": base, "elem": elem, "lanes": lanes,
                "const": is_const}
    if lanes > 1:
        # a by-value vector is an aligned aggregate the scalar wire cannot carry
        return None
    return {"kind": "scalar", "base": base, "elem": elem, "lanes": lanes,
            "const": is_const}


def const_pointee(typ) -> Optional[bool]:
    """``typ`` is a pointer to const ("float const*", "const float*"); None when it does not
    say (the caller then assumes a write)."""
    if not isinstance(typ, str) or "*" not in typ:
        return None
    head = typ[:typ.rindex("*")].strip()
    if head.endswith("*"):
        return None
    return bool(re.search(r"\bconst\b", head))


def read_only_params(param_types) -> List[int]:
    """Indices of a built kernel's buffer params both :func:`parse_param_type` and
    :func:`const_pointee` read as pointers to const; anything unreadable counts as written."""
    out = []
    for pi, t in enumerate(param_types or ()):
        info = parse_param_type(t) if isinstance(t, str) else None
        if info is not None and info["kind"] == "buffer" and info["const"] \
                and const_pointee(t) is True:
            out.append(pi)
    return out


# Dim-vocabulary expressions: a closed grammar, never eval().
_TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z_]\w*)|(//|.))")
_FUNCS = {"ceil_div": lambda a, b: -(-a // b),
          "cdiv": lambda a, b: -(-a // b), "min": min, "max": max}
_MAX_DIM_VALUE = 1 << 40
#: resolve_dims is a fixed-point loop, quadratic in a long chain: bound the vocabulary
_MAX_DIMS = 256


class DimError(ValueError):
    """A dim expression that cannot be evaluated (the message says why)."""


def _tokens(expr: str) -> List[Tuple[str, object]]:
    out = []
    pos = 0
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            raise DimError(f"bad character in dim expression {expr!r}")
        pos = m.end()
        num, name, ch = m.groups()
        if num is not None:
            out.append(("num", int(num)))
        elif name is not None:
            out.append(("name", name))
        elif ch.strip():
            if ch != "//" and ch not in "+-*/%(),":
                raise DimError(f"bad character {ch!r} in dim expression "
                               f"{expr!r}")
            out.append(("op", "/" if ch == "//" else ch))
    return out


def eval_dim(expr, dims: Dict[str, int], bound: int = _MAX_DIM_VALUE) -> int:
    """Evaluate one dim expression (ints, names, + - * / // %, parentheses,
    ceil_div/cdiv/min/max; / and // both floor-divide). ``bound`` caps the magnitude (``sol``
    counts pass a larger one: a 16k GEMM's 2*M*N*K is past 2^40)."""
    if isinstance(expr, bool):
        raise DimError("a boolean is not a dim value")
    if isinstance(expr, int):
        return expr
    if not isinstance(expr, str):
        raise DimError(f"dim value must be an int or expression string, "
                       f"got {type(expr).__name__}")
    toks = _tokens(expr)
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else ("end", None)

    def take(kind=None, val=None):
        nonlocal pos
        t = peek()
        if kind and t[0] != kind or (val is not None and t[1] != val):
            raise DimError(f"unexpected {t[1]!r} in dim expression {expr!r}")
        pos += 1
        return t

    def atom():
        k, v = peek()
        if k == "num":
            take()
            return v
        if k == "name":
            take()
            if peek() == ("op", "("):      # function call
                fn = _FUNCS.get(v)
                if fn is None:
                    raise DimError(f"unknown function {v!r} in {expr!r} "
                                   f"(known: {sorted(_FUNCS)})")
                take("op", "(")
                args = [add()]
                while peek() == ("op", ","):
                    take("op", ",")
                    args.append(add())
                take("op", ")")
                if len(args) != 2:
                    raise DimError(f"{v}() takes exactly 2 arguments")
                return fn(*args)
            if v not in dims:
                raise DimError(f"unknown dim {v!r} in expression {expr!r} "
                               f"(vocabulary: {sorted(dims)})")
            return int(dims[v])
        if (k, v) == ("op", "("):
            take()
            r = add()
            take("op", ")")
            return r
        if (k, v) == ("op", "-"):
            take()
            return -atom()
        raise DimError(f"unexpected token in dim expression {expr!r}")

    def mul():
        r = atom()
        while peek()[0] == "op" and peek()[1] in "*/%":
            op = take()[1]
            rhs = atom()
            if op in "/%" and rhs == 0:
                raise DimError(f"division by zero in {expr!r}")
            r = r * rhs if op == "*" else (r // rhs if op == "/" else r % rhs)
        return r

    def add():
        r = mul()
        while peek()[0] == "op" and peek()[1] in "+-":
            op = take()[1]
            r = r + mul() if op == "+" else r - mul()
        return r

    r = add()
    if pos != len(toks):
        raise DimError(f"trailing tokens in dim expression {expr!r}")
    if not -bound <= r <= bound:
        raise DimError(f"dim expression {expr!r} overflows the "
                       f"{bound} bound")
    return r


def _strip_tuple_brackets(expr: str) -> str:
    """``"(a, b, c)"`` / ``"[a, b]"`` -> ``"a, b, c"`` when one bracket pair encloses the whole
    string around a top-level comma (climb's tuple); a grouping bracket is kept."""
    t = expr.strip()
    if len(t) < 2 or (t[0], t[-1]) not in (("(", ")"), ("[", "]")):
        return expr
    depth, comma = 0, False
    for i, ch in enumerate(t):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth == 0 and i != len(t) - 1:
                return expr               # the first bracket closes early
        elif ch == "," and depth == 1:
            comma = True
    return t[1:-1] if comma and depth == 0 else expr


def eval_dim_csv(expr: str, dims: Dict[str, int]) -> List[int]:
    """A launch-geometry string (``"16,16"``, ``"ceil_div(n, 256), 2"``, ``"(n // 128, 2, 1)"``)
    -> ints, split at top-level commas, blanks dropped; DimError when a component does not
    evaluate. The one reader for plan_eval and wire_from_resolved, so the contract checks what
    the run launches."""
    expr = _strip_tuple_brackets(expr)
    parts, depth, cur = [], 0, ""
    for ch in expr:
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
            continue
        depth += (ch == "(") - (ch == ")")
        cur += ch
    parts.append(cur)
    vals: List[int] = []
    for x in (p.strip() for p in parts):
        if not x:
            continue
        try:
            vals.append(int(x))
        except ValueError:
            vals.append(int(eval_dim(x, dims)))
    return vals


def resolve_dims(dims: Optional[dict]) -> Dict[str, int]:
    """Resolve a vocabulary of ints and expressions (over names resolved before) into ints."""
    if not dims:
        return {}
    if not isinstance(dims, dict):
        raise DimError("'dims' must be an object {name: int|expression}")
    if len(dims) > _MAX_DIMS:
        raise DimError(f"'dims' has {len(dims)} names; at most {_MAX_DIMS}")
    resolved: Dict[str, int] = {}
    pending = {}
    for k, v in dims.items():
        if not isinstance(k, str) or not re.match(r"^[A-Za-z_]\w{0,31}$", k):
            raise DimError(f"bad dim name {k!r}")
        if isinstance(v, bool):
            raise DimError(f"dim {k!r}: a boolean is not a dim value")
        if isinstance(v, int):
            # literals get the same bounds as expression results
            if not 0 <= v <= _MAX_DIM_VALUE:
                raise DimError(f"dim {k!r} = {v} is outside 0..{_MAX_DIM_VALUE}")
            resolved[k] = v
        else:
            pending[k] = v
    # fixed point: pass while progress is made, so any acyclic chain resolves
    while pending:
        still = {}
        for k, v in pending.items():
            try:
                resolved[k] = eval_dim(v, resolved)
            except DimError:
                still[k] = v
        if len(still) == len(pending):     # no progress: cycle/unknown name
            k, v = next(iter(still.items()))
            eval_dim(v, resolved)          # raise with the real reason
        pending = still
    return resolved


# The deriver: parameter types + dims -> args_spec/meta (run-layer shapes).
_BUF_FLOOR = 4096                          # historical per-buffer minimum


def _env_int(name: str, default: int, lo: int = 1) -> int:
    import os
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
    except ValueError:
        return default
    return v if v >= lo else default


# Readback budget (docs/OUTPUT_PANE.md), read once at import: KSCOPE_READBACK_ELEMS is the
# per-buffer full-readback cap. The dispatch's result-leg budget is readback_total_bytes().
READBACK_ELEMS = _env_int("KSCOPE_READBACK_ELEMS", 65536)
#: the glimpse (docs/HEAD_READBACK.md): with return.mode "head" a derived readback shrinks to
#: this many leading elements, the rest one fetch away (as outputpane.js FIRST_N shows)
HEAD_ELEMS = _env_int("KSCOPE_HEAD_ELEMS", 10)
#: KSCOPE_READBACK_TOTAL_BYTES: the operator's result-leg budget for every KernelBox, or None, so
#: readback_total_bytes() picks one by where the reply comes from.
READBACK_TOTAL_BYTES: Optional[int] = _env_int("KSCOPE_READBACK_TOTAL_BYTES", 0) or None
#: The budget when KernelBox answers over a direct connection, such as a self-host box's shared
#: storeless KernelBox, and its worker advertises room for it (READBACK_OLD_WORKER_BYTES otherwise).
#: Every byte rides inline there. The serve's memory sets the number, and it grows with the count of
#: values, not their bytes, because each value read back becomes a Python number. A 128 MiB f16 or
#: bf16 output with a reference peaked at 6.1 to 6.3 GiB in a serve process, and at 64 MiB at 3.1 to
#: 3.2 GiB, an f32 one at 1.7 GiB (measured on the host, 2026-10-31; the table is in
#: docs/KBOX_BOUNDARY.md). Those are floors: the measurement leaves out ktime's merge and report and
#: a reply that asks for every value. On a self-host box every person's serve and lane workers share
#: one 24 GiB, so one person's largest readback should stay near 3 GiB.
READBACK_LOCAL_BYTES = 64 << 20
#: The direct budget against a KernelBox that does not advertise max_return_total_bytes: a worker
#: from before 2026-10-31, which refuses an item past 48 MiB of inline returns after its GPU work.
READBACK_OLD_WORKER_BYTES = 32 << 20
#: What the direct budget keeps below an advertised cap: the head glimpses and capped heads that the
#: serve's count leaves out (at most a few KiB an output) and the pre-launch record. A cap of at
#: most twice this keeps half of itself instead.
READBACK_CAP_SLACK_BYTES = 1 << 20
#: The least the cut charges a value read back against the budget. Memory follows the count of
#: values, because each becomes a Python number and the .h5 keeps its reference and two difference
#: arrays beside it, so a 1-byte type is charged as 2 bytes and holds at most an f16's count. A u8
#: output of 64M values with a float32 reference peaked at 6.2 GiB in a serve process, and at
#: 32M values u8 peaks at 2.1 GiB and i8 at 2.6 GiB (measured on the host, 2026-10-31;
#: docs/KBOX_BOUNDARY.md). The bytes a run reports stay the true bytes.
READBACK_MIN_CHARGE_BYTES = 2
#: The budget when the reply crosses Modal's web front: a Modal-hosted KernelBox, or a person's own
#: Modal GPU reached through their page. It is the measured safe result-leg size there. Where that
#: KernelBox has a volume, a buffer over 1 MiB rides a volume return outside this budget's count.
READBACK_MODAL_BYTES = 8 << 20
#: The most one dispatch reads back across Modal's web front when neither the request nor the
#: operator named a budget (readback_ceiling_bytes). A Warp timeline whose outputs and clock record
#: each fit READBACK_MODAL_BYTES, but not together, runs under this ceiling instead of refusing.
#: 32 MiB is under the 40 MiB of raw inline returns that a KernelBox whose GPU is Modal's lets one
#: item return (docs/KBOX_BOUNDARY.md), so the dispatch fits even if one launch carried all of it.
#: It is also the most a request may already name as its own budget, the transport's volume cap
#: (KSCOPE_HEAD_FULL_MAX_BYTES), which holds the ceiling too where an operator lowered it.
READBACK_MODAL_CEILING_BYTES = 32 << 20
#: The largest budget readback_total_bytes() gives without a request override.
READBACK_MAX_BYTES = READBACK_TOTAL_BYTES or READBACK_LOCAL_BYTES


def readback_charge(elem: str) -> int:
    """The bytes the cut charges one value of ``elem`` against the budget: its size, and at least
    READBACK_MIN_CHARGE_BYTES."""
    return max(READBACK_MIN_CHARGE_BYTES, ELEM_BYTES[elem])


#: ``readback_elements`` in words: one source for the validator, its refusal and the op schema
READBACK_PICK_DOC = ('{inputs, outputs, <buffer name>}: each "plan", a count ("0" = off) '
                     'or a percent ("25%")')
#: what the refusals add: a side's pick sizes every buffer on it, a name one buffer
READBACK_PICK_MORE = ('a side\'s pick applies to every buffer on that side, and a buffer\'s own '
                      'name takes its own pick ({inputs: "0", stamps: "100%"})')


def readback_pick(v) -> Optional[Tuple[str, Optional[int]]]:
    """One side of ``readback_elements`` -> ``("plan", None)``, ``("n", count)`` or ``("pct",
    percent)``, None otherwise; caps are the run's to enforce."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return ("n", v) if v >= 0 else None
    if not isinstance(v, str):
        return None
    s = v.strip()
    if s == "plan":
        return ("plan", None)
    if s.endswith("%") and s[:-1].isascii() and s[:-1].isdigit():
        p = int(s[:-1])
        return ("pct", p) if p <= 100 else None
    if s.isascii() and s.isdigit():
        return ("n", int(s))
    return None

# A request's own result-leg budget (ktime's ``readback_bytes``) as a context variable, so the
# run-time validators see it without an env override.
import contextlib as _contextlib
import contextvars as _contextvars
_READBACK_OVERRIDE: "_contextvars.ContextVar[Optional[int]]" = _contextvars.ContextVar(
    "kscope_readback_total_bytes", default=None)


def readback_total_bytes() -> int:
    """The raw readback bytes one dispatch may bring back inline over every run: the request's
    override (``readback_budget``, such as ktime's or SASS trace's ``readback_bytes``), else
    KSCOPE_READBACK_TOTAL_BYTES, either held under what a KernelBox that returns everything inline
    returns (:func:`_held_under_the_cap`), else READBACK_MODAL_BYTES where the reply crosses Modal's
    web front, else the direct budget (:func:`_direct_budget`). It is asked at run time, because one
    serve's lane workers may reach different KernelBoxes."""
    v = _READBACK_OVERRIDE.get()
    asked = int(v) if v else int(READBACK_TOTAL_BYTES or 0)
    if asked:
        return _held_under_the_cap(asked)
    where = _reply_path()
    if where == "modal":
        return READBACK_MODAL_BYTES
    return READBACK_LOCAL_BYTES if where == "none" else _direct_budget()


def readback_ceiling_bytes() -> int:
    """The most one dispatch may read back when its parts were each sized under
    :func:`readback_total_bytes` and need more than that together, as a Warp timeline's outputs
    and clock record can. A budget the request or the operator named is its own ceiling, so an
    owner lowers it with KSCOPE_READBACK_TOTAL_BYTES. With neither, it is
    READBACK_MODAL_CEILING_BYTES where the reply crosses Modal's web front, held under the
    KernelBox's inline cap as a named budget is (:func:`_held_under_the_cap`) and under the
    transport's volume cap, which a run refuses a budget past (ktime's
    ``validate_readback_bytes``), and the budget itself everywhere else, where the serve's memory
    already set it."""
    budget = readback_total_bytes()
    if _READBACK_OVERRIDE.get() or READBACK_TOTAL_BYTES or _reply_path() != "modal":
        return budget
    from . import mcp_exec
    ceiling = min(READBACK_MODAL_CEILING_BYTES, int(mcp_exec._HEAD_FULL_MAX_BYTES))
    return max(budget, _held_under_the_cap(ceiling))


def _direct_budget() -> int:
    """READBACK_LOCAL_BYTES, at most what the KernelBox returns (:func:`_worker_limit`)."""
    return min(READBACK_LOCAL_BYTES, _worker_limit())


def _held_under_the_cap(asked: int) -> int:
    """A budget a request or the operator asked for, at most what the KernelBox returns inline where
    every byte comes back inline (:func:`_kernelbox_returns`), since its worker refuses an item past
    its cap after the GPU work. Where buffers past 1 MiB ride a volume return, which the inline cap
    never counts, the budget stands, as it does with no boundary (nothing is dispatched)."""
    if _reply_path() == "none":
        return asked
    got = _kernelbox_returns()
    return min(asked, got["limit"]) if got["inline_only"] else asked


# One op's read of the KernelBox's cap (:func:`one_cap_per_op`), or None outside an op.
_OP_CAP: "_contextvars.ContextVar[Optional[dict]]" = _contextvars.ContextVar(
    "kscope_readback_op_cap", default=None)


@_contextlib.contextmanager
def one_cap_per_op():
    """Read the KernelBox's cap at most once in this block, which serve/op_worker.py opens around
    each op: the cut at prepare and the dispatch's own check then share one budget, so a caps cache
    dropped between them, whose re-probe fails, cannot refuse a run the cut already fitted. The
    threads an op starts with its context share the read."""
    tok = _OP_CAP.set({})
    try:
        yield
    finally:
        _OP_CAP.reset(tok)


# True inside :func:`caps_from_cache`: the KernelBox's cap is read from what the client has cached.
_CACHE_ONLY: "_contextvars.ContextVar[bool]" = _contextvars.ContextVar(
    "kscope_readback_caps_cache_only", default=False)


@_contextlib.contextmanager
def caps_from_cache(on: bool = True):
    """Read the KernelBox's cap only from what kbox_client has cached in this block, never by a
    probe, as a dry run must: it touches no boundary, so on a cold client its budget is the
    one an unread KernelBox gets."""
    tok = _CACHE_ONLY.set(bool(on))
    try:
        yield
    finally:
        _CACHE_ONLY.reset(tok)


def caps_cache_only() -> bool:
    """Whether this block reads the KernelBox's capabilities only from cache (:func:`caps_from_cache`)."""
    return _CACHE_ONLY.get()


def _worker_limit() -> int:
    """The most inline bytes one dispatch may ask of this KernelBox (:func:`_kernelbox_returns`)."""
    return _kernelbox_returns()["limit"]


def _kernelbox_returns() -> dict:
    """What this KernelBox returns, from one read of its capabilities: ``limit``, the most inline
    bytes one dispatch may ask of it, which is its advertised max_return_total_bytes less
    READBACK_CAP_SLACK_BYTES (half the cap, for a cap of at most twice the slack, so 0 for 0), or
    READBACK_OLD_WORKER_BYTES from a KernelBox that does not advertise a valid one (an older worker,
    or one whose capabilities cannot be read); and ``inline_only``, whether every byte comes back
    inline, because it keeps nothing remote or is storeless (mcp_exec._inline_only) or cannot
    return through a volume (run_cubin_return_volume and fetch_blob, as mcp_exec._seed_caps reads
    them). The capabilities are the cached answer kbox_client keeps per KernelBox, which a redeploy
    refreshes; inside :func:`one_cap_per_op` the first read stands for the op, and inside
    :func:`caps_from_cache` nothing is asked of the KernelBox, nor any refresh started behind the
    answer."""
    memo = _OP_CAP.get()
    if memo is not None and "limit" in memo:
        return memo
    from . import kbox_client
    cache_only = _CACHE_ONLY.get()
    try:
        caps = kbox_client._caps_peek() if cache_only else kbox_client.capabilities()
    except Exception:                       # noqa: BLE001 - unread: the older worker's limit
        caps = {}
    caps = caps if isinstance(caps, dict) else {}
    cap = caps.get("max_return_total_bytes")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
        limit = READBACK_OLD_WORKER_BYTES
    elif cap > 2 * READBACK_CAP_SLACK_BYTES:
        limit = cap - READBACK_CAP_SLACK_BYTES
    else:
        limit = cap // 2
    try:
        # the mode as the seed encoder reads it: inside caps_from_cache from the cache alone, with no
        # refresh started behind it
        from . import mcp_exec
        inline = bool(mcp_exec._inline_only())
    except Exception:                       # noqa: BLE001 - unknown: assume every byte is inline
        inline = True
    got = {"limit": limit, "inline_only": inline or not (caps.get("run_cubin_return_volume")
                                                         and caps.get("fetch_blob"))}
    if memo is not None and not cache_only:   # a later real run in the op reads the real caps
        memo.update(got)
    return got


def readback_budget_text() -> str:
    """The default budgets in words, for help text written at import time (an operator's
    KSCOPE_READBACK_TOTAL_BYTES is the server's to say)."""
    return (f"{READBACK_LOCAL_BYTES >> 20} MiB ({READBACK_MODAL_BYTES >> 20} MiB on a "
            "Modal-hosted KernelBox)")


def _reply_path() -> str:
    """Where this process's KernelBox replies from: ``"modal"`` through Modal's web front (the relay
    to a person's own Modal GPU, or a boundary URL on a ``*.modal.run`` host), ``"none"`` with no
    boundary (nothing is dispatched), else ``"direct"``."""
    from rsi_core import mcp as _mcp
    if _mcp.relayed():
        return "modal"
    try:
        url = _mcp.resolve_boundary()[0]
    except Exception:                       # noqa: BLE001 - no boundary: nothing is dispatched
        return "none"
    return "modal" if _mcp.modal_hosted(url) else "direct"


@_contextlib.contextmanager
def readback_budget(nbytes):
    """Run a block under a per-request budget (None keeps the env's); nesting restores."""
    tok = _READBACK_OVERRIDE.set(int(nbytes) if nbytes else None)
    try:
        yield
    finally:
        _READBACK_OVERRIDE.reset(tok)


def per_gpu_copy_elems(count, read_back=None) -> int:
    """The elements one GPU's copy of a buffer keeps (the plan's h5_every_gpu): an explicit
    read_back, else the first READBACK_ELEMS, which is what readback "all" reads, never past
    the buffer's count. The run's copy plan (serve/run/readback.py:per_gpu_copy_plan) and the
    Plan tab's size line (serve/plan_subproc.py:_per_gpu_summary) both size copies with it."""
    n = int(read_back) if read_back is not None else int(READBACK_ELEMS)
    return max(0, min(n, int(count or 0)))
_READBACK_CAP = READBACK_ELEMS             # per-buffer readback default cap


def tensor_map_param(spelling: str) -> bool:
    """A by-value ``CUtensorMap`` (docs/LAUNCH_PLAN.md §1.7); pointers and references are not."""
    s = " ".join(str(spelling).split())
    if not s or "*" in s or "&" in s or "[" in s:
        return False
    words = [w for w in s.split() if w not in
             ("const", "volatile", "__restrict__", "restrict", "__restrict",
              "__grid_constant__")]
    from rsi_core.tensormap import is_tensor_map_type
    return is_tensor_map_type(" ".join(words))


def _by_value_struct(spelling: str) -> bool:
    """A by-value user struct or class the deriver does not model."""
    s = " ".join(str(spelling).split())
    return bool(s) and not any(c in s for c in "*&[") \
        and parse_param_type(s) is None and not tensor_map_param(s)


def refusal_hint(param_types: List[str], param_names: List[str]
                 ) -> Optional[str]:
    """The next step after :func:`derive_args` refused a by-value struct, or None: such a struct
    is usually a TMA descriptor stand-in, and a CUtensorMap parameter is what a plan binds."""
    for pi, t in enumerate(param_types):
        if tensor_map_param(t):
            continue
        info = parse_param_type(t)
        if info is not None:
            if info["kind"] == "scalar" and info["elem"] in ("f16", "bf16"):
                return None
            continue
        if _by_value_struct(t):
            nm = (param_names[pi] if pi < len(param_names) else "") \
                or f"p{pi}"
            return (f"declare {nm} as 'const __grid_constant__ CUtensorMap "
                    f"{nm}' (#include <cuda.h>) if it is a TMA descriptor, "
                    "rebuild, then plan_generate {name, function, comments: "
                    "true} shows its binding: a [buffers] tensor and "
                    f"{nm} = {{ tensor_map = \"<buffer>\", dtype, global_dim, "
                    "box_dim }; any other struct: pass its members as "
                    "separate parameters")
        return None
    return None


def derive_args(param_types: List[str], param_names: List[str], *,
                nthreads: int, dims: Optional[Dict[str, int]] = None
                ) -> Tuple[Optional[list], Optional[list], Optional[str]]:
    """Parameter type strings -> ``(args_spec, meta, refusal_reason)`` in the shapes
    /api/sassrun and mcp_exec consume. A by-value ``CUtensorMap`` becomes a
    ``{"kind": "tensor_map"}`` row only a plan binds (docs/LAUNCH_PLAN.md §1.7); the dispatch
    gate refuses it unbound."""
    dims = dims or {}
    if len(param_types) != len(param_names):
        return None, None, (f"parameter type/name lists disagree "
                            f"({len(param_types)} types, "
                            f"{len(param_names)} names)")
    try:
        buf_elems = max(int(dims.get("buffer_elems", 0)),
                        int(dims.get("n", 0)))
    except (TypeError, ValueError):
        return None, None, "dims.buffer_elems/n must resolve to integers"
    cap = max(_BUF_FLOOR, nthreads, buf_elems)
    # the full buffer up to the cap; run.py shrinks derived captures when the total is over budget
    read_back = _READBACK_CAP
    spec, meta = [], []
    for pi, (t, pname) in enumerate(zip(param_types, param_names)):
        if tensor_map_param(t):
            spec.append({"kind": "tensor_map"})
            meta.append({"name": pname or f"p{pi}", "type": t,
                         "kind": "tensor_map"})
            continue
        info = parse_param_type(t)
        if info is None:
            label = f"'{t} {pname}'" if pname else repr(t)
            if _by_value_struct(t):
                route = (
                    ": a by-value struct has no launch binding. A TMA "
                    "descriptor must be declared 'const __grid_constant__ "
                    "CUtensorMap' (#include <cuda.h>; a 128-byte alignas(64) "
                    "stand-in struct has the same bytes) and bound in the "
                    "launch plan (every key: plan_generate {name, function, "
                    "comments: true}); pass "
                    "any other "
                    "struct's members as separate parameters")
            else:
                route = (": a launch binds pointers to the types abi."
                         "_BASE_TYPES names, those types by value, and "
                         "CUtensorMap")
            return None, None, (
                f"parameter {pi} ({label}) has a type the general ABI "
                "deriver cannot model (opaque struct / reference / unknown)"
                + route)
        if info["kind"] == "buffer":
            count = cap * info["lanes"]
            rb = min(read_back, count)
            # With dims, integer buffers seed zero: a ramp in an index input faults out of
            # bounds and its entropy blows the inline transport ceiling.
            init = "zero" if (dims and info["elem"] in INT_ELEMS) else "lis"
            spec.append({"kind": "buffer", "elem": info["elem"],
                         "count": count, "init": init, "read_back": rb})
            meta.append({"name": pname or f"p{pi}", "type": t,
                         "kind": "buffer", "elem": info["elem"],
                         "count": count, "read_back": rb,
                         "lanes": info["lanes"],
                         "role": "input" if info["const"] else "output"})
        else:
            if info["elem"] in ("f16", "bf16"):
                return None, None, (
                    f"parameter {pi} ('{t} {pname}') is a half-precision "
                    "SCALAR, which the launch wire does not model — take it "
                    "as a float, or its bits as an unsigned short")
            ct = _SCALAR_CTYPE[info["elem"]]
            if info.get("tag"):
                val = 0                    # empty tag struct: the byte is padding
            elif ct in ("f32", "f64"):
                val = 1.0
            elif pname and pname in dims:
                val = int(dims[pname])     # the dim vocabulary, by NAME
            elif ct in ("i8", "u8", "i16", "u16"):
                val = 1                    # a narrow int: nthreads would wrap
            else:
                val = nthreads
            spec.append({"kind": "scalar", "ctype": ct, "value": val})
            meta.append({"name": pname or f"p{pi}", "type": t,
                         "kind": "scalar", "elem": ct, "value": val,
                         **({"tag": True} if info.get("tag") else {})})
    return spec, meta, None
