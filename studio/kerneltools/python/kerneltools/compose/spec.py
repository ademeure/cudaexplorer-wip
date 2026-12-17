"""The compose spec (``sass-compose/spec@1``): what to build, read and
checked before anything is decoded.

A program is the SASS one kind of warp runs in place of its placeholder in the shell: a list of steps, each
calling a function, dispatching to one of several functions on a selector word in shared memory, leaving a loop
when a word holds a value, looping over steps of its own, or walking a function's code into the instruction cache.
Every function is argument-free: what a call needs (its params pointer, its task) the runtime's functions leave in
shared memory for it."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from kerneltools.compose.source import Refused

SCHEMA = "sass-compose/spec@1"


@dataclass(frozen=True)
class Call:
    fn: str


@dataclass(frozen=True)
class Dispatch:
    """``if lo <= tid < hi: call table[sel]``, with ``sel`` the u32 at shared byte ``select`` and ``lo, hi`` the
    u32 pair at ``threads``; the other threads call ``others`` (if named). A selector the table does not hold calls
    nothing. With ``per_warp`` each warp reads its own selector, at ``select + per_warp * warp``. With ``weights``
    the search is the one that costs the least per call for that mix of selectors."""
    select: int
    threads: int
    table: tuple                # ((selector, fn), ...), sorted
    others: str | None = None
    per_warp: int = 0
    weights: tuple = ()         # each entry's expected calls per launch, in table order; () for none (section 6)


@dataclass(frozen=True)
class ExitIf:
    """Leave the innermost loop when the u32 at shared byte ``at`` (``+ per_warp * warp``) equals ``equals``."""
    at: int
    equals: int
    per_warp: int = 0


@dataclass(frozen=True)
class Loop:
    steps: tuple


@dataclass(frozen=True)
class Walk:
    """Branch through the landings of one part of ``fn``'s unit, so that its code is in the instruction cache when
    it runs (SASS_COMPOSE.md section 11): the part the u32 at shared byte ``part`` (``+ per_warp * warp``) names;
    a part the unit does not have walks nothing."""
    fn: str
    part: int
    per_warp: int = 0


@dataclass(frozen=True)
class Program:
    kind: str
    placeholder: str            # the shell's function this program replaces
    cap: int                    # the registers its warps run at
    steps: tuple


@dataclass
class Spec:
    path: str
    arch: str
    shell: str                  # the shell cubin's path
    kernel: str
    functions: dict             # name -> {"cubin": path, "symbol": entry, "allow": (...), "walk": (every, parts)}
    programs: list
    ptx: dict = field(default_factory=dict)     # a cubin's absolute path -> nvcc's PTX of it, with its .loc lines


def _u32(where, v) -> int:
    """A u32 written as a JSON integer or an integer literal string (``"0x10"``); anything else refuses."""
    if isinstance(v, str):
        try:
            v = int(v, 0)
        except ValueError:
            raise Refused(f"{where}: {v!r} is not an integer") from None
    elif isinstance(v, bool) or not isinstance(v, int):
        raise Refused(f"{where}: {v!r} is not an integer")
    if not 0 <= v < 1 << 32:
        raise Refused(f"{where}: {v} is not a u32")
    return v


def _fields(where, body, required, optional=()) -> dict:
    """``body``, if it is an object with every key of ``required`` and none outside ``required`` and ``optional``."""
    if not isinstance(body, dict):
        raise Refused(f"{where}: expected an object, not {body!r}")
    missing = [k for k in required if k not in body]
    unknown = sorted(set(body) - set(required) - set(optional))
    if missing or unknown:
        raise Refused(f"{where}: " + "; ".join([f"missing {', '.join(missing)}"] * bool(missing) +
                                              [f"unknown {', '.join(map(repr, unknown))}"] * bool(unknown)))
    return body


def _word(where, body, key, align=4) -> int:
    off = _u32(where, body[key])
    if off % align:
        raise Refused(f"{where}: {key} is a shared offset the program loads with an aligned {8 * align}-bit LDS, so a "
                      f"multiple of {align}, not {off}")
    return off


def _steps(where, raw, functions, in_loop) -> tuple:
    if not isinstance(raw, list):
        raise Refused(f"{where}: steps are a list, not {raw!r}")
    out = []
    for k, s in enumerate(raw):
        at = f"{where} step {k}"
        if not isinstance(s, dict) or len(s) != 1:
            raise Refused(f"{at}: a step is one of call, dispatch, exit_if, loop or walk")
        (what, body), = s.items()
        if what == "call":
            out.append(Call(_fn(at, body, functions)))
        elif what == "dispatch":
            _fields(at, body, ("select", "threads", "table"), ("others", "per_warp", "weights"))
            if not isinstance(body["table"], dict) or not body["table"]:
                raise Refused(f"{at}: a dispatch's table maps selectors to functions, not {body['table']!r}")
            table = {}
            for sel, fn in body["table"].items():
                key = _u32(at, sel)
                if key in table:
                    raise Refused(f"{at}: the table names selector {key} twice")
                table[key] = _fn(at, fn, functions)
            others = _fn(at, body["others"], functions) if "others" in body else None
            table = tuple(sorted(table.items()))
            out.append(Dispatch(_word(at, body, "select"), _word(at, body, "threads", align=8), table, others,
                                _per_warp(at, body), _weights(at, body.get("weights"), table)))
        elif what == "exit_if":
            if not in_loop:
                raise Refused(f"{at}: exit_if outside a loop")
            _fields(at, body, ("at", "equals"), ("per_warp",))
            out.append(ExitIf(_word(at, body, "at"), _u32(at, body["equals"]), _per_warp(at, body)))
        elif what == "loop":
            if in_loop:
                raise Refused(f"{at}: a loop inside a loop")
            inner = _steps(at, body, functions, True)
            if not any(isinstance(x, ExitIf) for x in inner):
                raise Refused(f"{at}: a loop with no exit_if never ends")
            out.append(Loop(inner))
        elif what == "walk":
            _fields(at, body, ("fn", "part"), ("per_warp",))
            fn = _fn(at, body["fn"], functions)
            if not functions[fn]["walk"][0]:
                raise Refused(f"{at}: walks {fn}, whose function asks for no walk")
            out.append(Walk(fn, _word(at, body, "part"), _per_warp(at, body)))
        else:
            raise Refused(f"{at}: unknown step {what!r}")
    return tuple(out)


def _per_warp(where, body) -> int:
    stride = _u32(where, body.get("per_warp", 0))
    if stride and (stride < 4 or stride & (stride - 1)):
        raise Refused(f"{where}: per_warp is a power of two from 4, not {stride}")
    return stride


def _weights(where, raw, table) -> tuple:
    """A dispatch's ``weights``: ``{selector: expected calls per launch}`` for selectors of its table, a number from
    0 each (a selector it leaves out weighs 0), in table order; ``()`` without them."""
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise Refused(f"{where}: weights map selectors to expected calls per launch, not {raw!r}")
    got = {}
    for sel, w in raw.items():
        key = _u32(where, sel)
        if key not in dict(table) or key in got:
            raise Refused(f"{where}: weights name selector {key}, " +
                          ("twice" if key in got else "which the table does not hold"))
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not 0 <= w < float("inf"):
            raise Refused(f"{where}: selector {key}'s weight is a number from 0, not {w!r}")
        got[key] = w
    if not any(got.values()):
        raise Refused(f"{where}: weights that are all 0 say nothing about which selectors come")
    # past 2**53 a float stops counting whole calls, and the search's costs (link.plan_search) could overflow
    if sum(got.values()) > 2 ** 53:
        raise Refused(f"{where}: weights that sum to more than {2 ** 53} calls per launch are past what a float "
                      f"counts")
    return tuple(float(got.get(sel, 0)) for sel, _fn in table)


def _walk(where, raw) -> tuple:
    """A function's walk, ``(every, parts)``: a landing at most ``every`` bytes after the one before (1024 by
    default, a multiple of 16 from 64) through its unit's code, in ``parts`` chains (1 by default) that walkers
    take one each; ``(0, 0)`` without one."""
    if raw is None:
        return 0, 0
    body = _fields(where, raw, (), ("every", "parts"))
    every, parts = _u32(where, body.get("every", 1024)), _u32(where, body.get("parts", 1))
    if every < 64 or every % 16:
        raise Refused(f"{where}: a walk's landings are every multiple of 16 bytes from 64, not {every}")
    if not 1 <= parts <= 64:
        raise Refused(f"{where}: a walk has 1 to 64 parts, not {parts}")
    return every, parts


def _fn(where, name, functions) -> str:
    if not isinstance(name, str) or name not in functions:
        raise Refused(f"{where}: calls {name!r}, which 'functions' does not name")
    return name


def _text(where, v) -> str:
    if not isinstance(v, str) or "\x00" in v:
        raise Refused(f"{where}: expected a string without NUL bytes, not {v!r}")
    return v


def _no_duplicates(pairs) -> dict:
    keys = [k for k, _v in pairs]
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        raise Refused(f"a spec object names {', '.join(map(repr, twice))} twice")
    return dict(pairs)


def load(path: str) -> Spec:
    if not isinstance(path, (str, os.PathLike)):
        raise Refused(f"{path!r}: expected a filesystem path, not {type(path).__name__}")
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f, object_pairs_hook=_no_duplicates)
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Refused(f"{path}: cannot read spec: {exc}") from None
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise Refused(f"{path}: not a {SCHEMA} spec (schema {raw.get('schema') if isinstance(raw, dict) else raw!r})")
    _fields(path, raw, ("schema", "shell", "functions", "programs"), ("arch", "ptx"))
    here = os.path.dirname(os.path.abspath(path))

    def at(p):
        return p if os.path.isabs(p) else os.path.join(here, p)

    for part in ("functions", "programs"):
        if not isinstance(raw[part], dict) or not raw[part]:
            raise Refused(f"{path}: {part} is an object that names at least one, not {raw[part]!r}")
    functions = {}
    for name, f in raw["functions"].items():
        where_fn = f"{path}: function {name}"
        f = _fields(where_fn, f, ("cubin",), ("symbol", "allow", "walk"))
        cubin = _text(f"{where_fn}: cubin", f["cubin"])
        symbol = _text(f"{where_fn}: symbol", f.get("symbol", "mkc_body"))
        allow = f.get("allow", [])
        if not isinstance(allow, list) or not all(isinstance(a, str) and "\x00" not in a for a in allow):
            raise Refused(f"{where_fn}: allow is a list of names, not {allow!r}")
        functions[name] = {"cubin": at(cubin), "symbol": symbol, "allow": tuple(allow),
                           "walk": _walk(f"{where_fn}: walk", f.get("walk"))}
    programs = []
    for kind, p in raw["programs"].items():
        where = f"{path}: program {kind}"
        _fields(where, p, ("placeholder", "cap"), ("steps",))
        placeholder = _text(f"{where}: placeholder", p["placeholder"])
        cap = _u32(where, p["cap"])
        if not 1 <= cap <= 256:
            raise Refused(f"{where}: cap is the registers its warps hold, 1 to 256, not {cap}")
        programs.append(Program(kind, placeholder, cap, _steps(where, p.get("steps", []), functions, False)))
    if len({p.placeholder for p in programs}) != len(programs):
        raise Refused(f"{path}: two programs replace one placeholder")
    shell = _fields(f"{path}: shell", raw["shell"], ("cubin",), ("kernel",))
    shell_cubin = _text(f"{path}: shell.cubin", shell["cubin"])
    shell_kernel = _text(f"{path}: shell.kernel", shell.get("kernel", "mkc_main"))
    arch = _text(f"{path}: arch", raw.get("arch", "sm_100a"))
    ptx = raw.get("ptx", {})
    if not isinstance(ptx, dict) or not all(
        isinstance(k, str) and "\x00" not in k and isinstance(v, str) and "\x00" not in v
        for k, v in ptx.items()
    ):
        raise Refused(f"{path}: ptx maps a cubin to nvcc's PTX of it, not {ptx!r}")
    ptx = {os.path.abspath(at(c)): os.path.abspath(at(p)) for c, p in ptx.items()}
    cubins = {os.path.abspath(c) for c in [at(shell_cubin)] + [f["cubin"] for f in functions.values()]}
    if set(ptx) - cubins:
        raise Refused(f"{path}: ptx names {sorted(set(ptx) - cubins)}, which are neither the shell's cubin nor a "
                      f"function's")
    return Spec(path, arch, at(shell_cubin), shell_kernel, functions,
                programs, ptx)


def walks(steps):
    """Every walk step of a list of steps, in step order."""
    out = []
    for s in steps:
        out += [s] if isinstance(s, Walk) else walks(s.steps) if isinstance(s, Loop) else []
    return out


def calls(steps):
    """Every function a list of steps may call, in step order, once each (a walk runs none of its function's
    rows, so it calls nothing)."""
    out = []
    for s in steps:
        names = ([s.fn] if isinstance(s, Call) else
                 [fn for _sel, fn in s.table] + ([s.others] if s.others else []) if isinstance(s, Dispatch) else
                 calls(s.steps) if isinstance(s, Loop) else [])
        out += [n for n in names if n not in out]
    return out
