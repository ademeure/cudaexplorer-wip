"""Plan text rendering: the generated default plan and a declarative state, as toml or python."""
from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
import re
import tomllib
from typing import Optional, Tuple

from rsi_core.io import atomic_path

from .validate import _OpConfig


def _py(v) -> str:
    if isinstance(v, float):
        return repr(float(v)) if math.isfinite(v) else f'float("{float(v)}")'
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(_py(x) for x in v) + ")" if len(v) != 1 else "(" + _py(v[0]) + ",)"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_py(k)}: {_py(x)}" for k, x in v.items()) + "}"
    return repr(v)


_NP_DTYPE = {"f32": "np.float32", "f64": "np.float64", "f16": "np.float16",
             "bf16": "np.float32", "i32": "np.int32", "u32": "np.uint32",
             "i64": "np.int64", "u64": "np.uint64", "i16": "np.int16",
             "u16": "np.uint16", "i8": "np.int8", "u8": "np.uint8"}


_COUNT_NAMES = {"n", "N", "count", "num", "len", "length", "size", "numel",
                "n_elements", "nelem", "nelems", "total", "elements"}


def _py_var(nm: str) -> str:
    """A parameter name as a Python local (``in`` -> ``in_``)."""
    import keyword
    v = "".join(c if (c.isalnum() or c == "_") else "_" for c in str(nm))
    if not v or v[0].isdigit():
        v = "p_" + v
    if keyword.iskeyword(v) or v in ("np", "rng", "n"):
        v += "_"
    return v


def _is_count_name(nm: str) -> bool:
    return nm in _COUNT_NAMES or nm.lower() in _COUNT_NAMES


_COUNT_TYPES = ("int", "long", "size_t", "long long", "uint32_t", "int32_t", "int64_t", "uint64_t")


# A tree is a kernel and its headers, not a project.
_HINT_MAX_FILES = 64
_HINT_MAX_BYTES = 2 << 20
_HINT_SUFFIXES = (".cu", ".cuh", ".h", ".hpp", ".hh", ".inl", ".cc", ".cpp")


def _source_launch(cfg: _OpConfig, sub: dict, dry: dict) -> Optional[dict]:
    """The launch the artifact's own source states (serve/launch_hint.py), or None.

    A multi-file artifact is its whole posted tree: the launcher may sit in another file.
    """
    if sub.get("kind") != "artifact":
        return None
    from .launch_hint import infer
    from .patches import _find_source
    try:
        main = _find_source(cfg, sub["name"])
    except Exception:
        main = None
    if not main:
        return None
    paths = [main]
    parts = os.path.normpath(main).split(os.sep)
    if "tree" in parts:
        # the posted tree itself; its parent holds build products
        root = os.sep.join(parts[:len(parts) - parts[::-1].index("tree")]) or os.sep
        paths = []
        for d, _dirs, files in os.walk(root):
            paths += [os.path.join(d, f) for f in sorted(files) if f.endswith(_HINT_SUFFIXES)]
            if len(paths) > _HINT_MAX_FILES:
                return None
    texts, total = {}, 0
    for pth in paths:
        try:
            with open(pth, "rb") as f:
                raw = f.read(_HINT_MAX_BYTES + 1)
        except OSError:
            continue
        total += len(raw)
        if total > _HINT_MAX_BYTES:
            return None
        # keyed by the path in the tree: two l.cuh in two dirs are two files
        texts[os.path.relpath(pth, os.path.dirname(main)) if len(paths) > 1
              else os.path.basename(pth)] = raw.decode("utf-8", "replace")
    dem = dry.get("demangled") or ""
    fn = sub.get("function") or ""
    name = re.split(r"[<(]", dem, 1)[0].split()[-1] if dem.strip() else fn
    try:
        return infer(texts, name or fn, dem) or None
    except Exception:                       # a hint, never a refusal
        return None


def source_default_plan_facts(cfg, name, cubin, function, source):
    """Generate from the compiled source owner, with its native launch hint."""
    from .run import source_launch_facts
    from .launch_hint import infer
    launch, symbol, refusal = source_launch_facts(cfg, name, cubin, function)
    if refusal is not None:
        return None, refusal
    sub = {"label": f"{name} · {symbol}"}
    if symbol != function:
        sub["symbol_note"] = (f"kernel {function!r} is the cubin symbol "
                              f"{symbol!r}. Choose that kernel before recording.")
    try:
        with open(source, encoding="utf-8", errors="replace") as f:
            hint = infer({os.path.basename(source): f.read()},
                         re.split(r"[<(]", launch.get("demangled") or function,
                                  1)[0].split()[-1] or function,
                         launch.get("demangled"))
    except (OSError, IndexError):
        hint = None
    return dict(default_plan_facts(sub, **launch, hint=hint or None), symbol=symbol), None


def generated_args(facts: dict) -> list:
    """One row per parameter of a generated default, for the pane's plan line."""
    out = []
    for row in facts.get("params") or []:
        a = {"name": row["name"], "kind": row["kind"]}
        if row["kind"] == "buffer":
            a.update(elem=row.get("elem"), count=row.get("count"), role=row.get("role"))
        elif row["kind"] != "tensor_map":
            a["value"] = facts.get("n") if row.get("count_scalar") else row.get("value")
        out.append(a)
    return out


def default_plan_facts(sub: dict, *, params, launch, launch_from=None,
                       dims=None, inputs=(), hint=None, demangled=None) -> dict:
    """Default plan values from signature, launch and input facts supplied by their owners."""
    params = params or []
    launch = launch or {}
    dims = dims or None
    fill_by_pi = {int(r["param"]): r for r in inputs
                  if isinstance(r, dict) and r.get("param") is not None}
    # a project dry run's params carry no index: fall back to the name, then the position
    fill_by_name = {str(r.get("name")): r for r in inputs
                    if isinstance(r, dict) and r.get("name")}
    from_ = launch_from or {}
    grid = launch.get("grid") or [1, 1, 1]
    block = launch.get("block") or [32, 1, 1]
    # What no layer set and the source does not state is a placeholder: a default block of 32 once
    # ran a 128-thread template wrong, silently. The source's launch beats the default layer only.
    placeholders = []
    block_note = None
    grid_from_src = False
    grid_note = None
    if str(from_.get("block", "default")) in ("default", "unset"):
        if hint and hint.get("block"):
            block = list(hint["block"])
            if hint.get("guess"):
                # __launch_bounds__ or a template argument
                block_note = "a guess from " + hint["from"]
                placeholders.append("block")
            else:
                block_note = "from " + hint["from"]
            if hint.get("grid") and str(from_.get("grid", "default")) in ("default", "unset"):
                grid, grid_from_src = list(hint["grid"]), True
        else:
            placeholders.append("block")
    nthreads = math.prod(int(x) for x in [*grid, *block])
    counts = [int(p.get("count") or 0) for p in params if p.get("kind") == "buffer"]
    n = max(counts) if counts else max(nthreads, 1)
    if grid_from_src and counts:
        # the source's grid must not outgrow the generated buffers: an unguarded kernel would
        # write past them
        if nthreads > n:
            grid_note = (f"the launcher's grid {list(grid)} x block {block[0]}: "
                         f"{grid[0] * grid[1] * grid[2]} x {block[0] * block[1] * block[2]} "
                         f"threads > n = {n}, the buffers' count: set the counts first")
            grid_from_src = False
    if grid_from_src:
        for_n_note = block_note
    elif from_.get("grid", "default") in ("default", "unset") and counts:
        bx = max(1, int(block[0]))
        grid = [max(1, -(-n // bx)), 1, 1]
        for_n_note = "sized to cover n" + (f"; not {grid_note}" if grid_note else "")
        placeholders.append("grid")
    else:
        for_n_note = "from the " + str(from_.get("grid", "default")) + " layer"
        if from_.get("grid", "default") in ("default", "unset"):
            placeholders.append("grid")
    rows = []
    for i, p in enumerate(params):
        pi = p.get("param")
        pi = i if pi is None else int(pi)
        nm = p.get("name") or f"p{pi}"
        typ = p.get("type", "?")
        row = {"name": nm, "typ": typ, "kind": p.get("kind"), "h5": None,
               "value": None, "count_scalar": False}
        if p.get("kind") == "buffer":
            row["role"] = p.get("role") or "output"
            row["elem"] = p.get("elem", "f32")
            fill = fill_by_pi.get(pi) or fill_by_name.get(str(nm)) or {}
            cnt = int(p.get("count") or n)
            row["count"] = cnt
            row["cvar"] = "n" if cnt == n else str(cnt)
            if fill.get("pattern") == "h5":
                row["h5"] = {"path": fill.get("path"), "dataset": fill.get("dataset")}
        elif p.get("kind") == "tensor_map":
            pass                        # bound by hand (§1.7): no default
        else:
            row["value"] = p.get("value")
            row["count_scalar"] = bool(
                _is_count_name(nm)
                and str(typ).replace("unsigned ", "") in _COUNT_TYPES)
            if not row["count_scalar"] and not p.get("tag") \
                    and str(from_.get("args", "default")) in ("default", "unset") \
                    and str(nm) not in (dims or {}):
                row["placeholder"] = True
                placeholders.append(str(nm))
        rows.append(row)
    return {"label": sub["label"], "symbol_note": sub.get("symbol_note"),
            "n": n, "grid": list(grid), "block": list(block),
            "smem": int(launch.get("shmem") or 0), "dims": dims,
            "for_n_note": for_n_note,
            "block_src": str(from_.get("block", "default")),
            **({"block_note": block_note} if block_note else {}),
            "placeholders": placeholders,
            "params": rows}


_FLOAT_ELEMS = ("f32", "f64", "f16", "bf16")


def _param_comment(row: dict, toml: bool) -> str:
    """The comment a generated default writes beside one parameter, in either format."""
    typ, kind = row["typ"], row["kind"]
    if kind == "tensor_map":
        # no default: the map's geometry is the kernel's own contract (docs/LAUNCH_PLAN.md §1.7)
        return (f"{typ} (TMA descriptor: name its buffer and add dtype, global_dim, box_dim; every "
                "key: " + ("the note above)" if toml else
                           'plan_generate {name, function, format: "toml", comments: true})'))
    if kind != "buffer":
        if row["count_scalar"]:
            return f"{typ} (scalar: the element count)"
        return f"{typ} (scalar" + ("; PLACEHOLDER" if row.get("placeholder") else "") + ")"
    if row["h5"]:
        return f"{typ} ({row['role']}, from the project h5 binding)"
    if row["role"] != "input":
        return f"{typ} (output, zeroed; count in elements)"
    if row["elem"] in _FLOAT_ELEMS:
        note = " (f32 on the host, rounded to bf16 on the GPU)" if row["elem"] == "bf16" else ""
        return f"{typ} (input: generated on the GPU worker{note})"
    if row["elem"] in ("u8", "i8"):
        return f"{typ} (input)"
    return f"{typ} (input: index-like ramp" + (" 0, 1, 2, …)" if toml else ")")


def _block_comment(facts: dict) -> str:
    if "block" in facts.get("placeholders", ()):
        if facts.get("block_note"):
            return "threads per block: PLACEHOLDER, " + facts["block_note"]
        return ("threads per block: PLACEHOLDER (no layer set it and the source states none)")
    if facts.get("block_note"):
        return "threads per block (" + facts["block_note"] + ")"
    return f"threads per block (from the {facts['block_src']} layer)"


def _grid_comment(facts: dict) -> str:
    return (f"blocks ({facts['for_n_note']}"
            + ("; PLACEHOLDER" if "grid" in facts.get("placeholders", ()) else "")
            + ")")


#: in every generated plan that holds a placeholder (placeholder_note), and in no other text
#: KernelScope writes: a save of a text carrying it may be the untouched default (plan_ops)
MADE_UP_MARK = "A run on this default uses made-up sizes"


def placeholder_note(facts: dict) -> Optional[str]:
    """One sentence naming the generated values nothing stated, or None."""
    ph = facts.get("placeholders") or []
    if not ph:
        return None
    return ("placeholders (no plan, stored launch or source line states them): "
            + ", ".join(ph) + f". {MADE_UP_MARK} and values: set them to the kernel's real launch")


def _plan_head(facts: dict) -> list:
    """The first lines of a generated plan: what it is for, and what nothing stated."""
    notes = (facts.get("symbol_note"), placeholder_note(facts))
    return ([f"# CUDA Explorer plan for {facts['label']}   {PLAN_HEADER_NOTE}"]
            + [f"# NOTE: {n}" for n in notes if n])


def _render_python(facts: dict, comments: bool = False) -> str:
    """The python default: ``init_once()`` returning the state dict; terse unless ``comments``."""
    n = facts["n"]
    L = _plan_head(facts)
    CM = ((lambda code, cm: f"{code}   # {cm}") if comments else (lambda code, cm: code))
    C = L.append if comments else (lambda _line: None)   # comment-only lines
    C("# init_once() returns ONE launch: what to feed, how to launch,")
    C("# what to expect. Edit and save; the pane evaluates it and the")
    C("# next run/trace/profile uses it. Ctrl/Cmd-Enter = save + run.")
    L.append("import numpy as np")
    L.append("")
    L.append("")
    L.append("def init_once():")
    L.append(CM(f"    n = {n}       ", "element count of the buffers"))
    L.append(CM("    rng = np.random.default_rng(1)", "for numpy inputs of your own (real data)"))
    arg_lines = []
    exp_lines = []
    for row in facts["params"]:
        nm, cm = row["name"], _param_comment(row, toml=False)
        if row["kind"] == "tensor_map":
            arg_lines.append(CM(f'            "{nm}": {{"tensor_map": "<buffer>"}},', cm))
        elif row["kind"] != "buffer":
            value = "n" if row["count_scalar"] else _py(row["value"])
            arg_lines.append(CM(f'            "{nm}": {value},', cm))
        elif row["h5"]:
            arg_lines.append(CM(f'            "{nm}": {{"h5": {_py(row["h5"]["path"])}, '
                                f'"dataset": {_py(row["h5"]["dataset"])}}},', cm))
        elif row["role"] == "input":
            var, cvar, npd = _py_var(nm), row["cvar"], _NP_DTYPE.get(row["elem"], "np.float32")
            if row["elem"] in _FLOAT_ELEMS:
                # A recipe, not data: the worker regenerates it, so nothing is uploaded however
                # big n is (a numpy array would ship its bytes).
                code = f'    {var} = {{"fill": "randn", "n": {cvar}}}'
            elif row["elem"] in ("u8", "i8"):
                code = f"    {var} = np.zeros({cvar}, dtype={npd})"
            else:
                code = f"    {var} = np.arange({cvar}, dtype={npd})"
            L.append(CM(code, cm))
            arg_lines.append(f'            "{nm}": {var},')
        else:
            arg_lines.append(CM(f'            "{nm}": {{"fill": "zero", "n": {row["cvar"]}}},', cm))
            if comments:
                exp_lines.append(f'            # "{nm}": <numpy array of {row["cvar"]} {row["elem"]}>,')
    grid, block, dims = facts["grid"], facts["block"], facts["dims"]
    L.append("    return {")
    C("        # arguments by parameter NAME (pointer params take an")
    C("        # array, a spec string 'float32;n=4096', a fill dict, or")
    C("        # {'h5': path, 'dataset': name}; scalars take a number).")
    C("        # A fill dict (randn/lis/linspace/constant/zero) is a")
    C("        # recipe the GPU worker regenerates: nothing is uploaded.")
    C("        # randn/rand/randbytes draw the mix fast fill by default")
    C("        # (memory speed, no period); \"fast\": False asks for the")
    C("        # full draw.")
    C("        # A numpy array or an h5 dataset is real data: it is")
    C("        # staged once on the GPU side (by content) and reused.")
    L.append('        "args": {')
    L.extend(arg_lines)
    L.append("        },")
    C("        # expected output buffers, by name: the run compares the")
    C("        # FULL buffer (atol/rtol below) and the verdict is")
    C("        # PASS/FAIL. Or define run(inputs) -> {name: array} to")
    C("        # compute them on the host: inputs is the input buffers in")
    C("        # signature order, also by name (inputs['x']); h5-bound")
    C("        # inputs are loaded for it.")
    L.append('        "expected": {')
    L.extend(exp_lines)
    L.append("        },")
    L.append(CM(f'        "grid": {_py(list(grid))},', _grid_comment(facts)))
    C('        # or "grid": "num_sms" — X = the GPU\'s SM count at run')
    C('        # time ("2*num_sms" scales it); the persistent-grid size')
    L.append(CM(f'        "block": {_py(list(block))},', _block_comment(facts)))
    L.append(CM(f'        "smem": {facts["smem"]},', 'dynamic shared memory bytes'))
    if dims:
        L.append(CM(f'        "dims": {_py(dims)},', 'the dim vocabulary (abi.derive_args)'))
    L.append('        "atol": 1e-5, "rtol": 1e-5,')
    C('        # per buffer: "tol": {"out": {"atol": 1e-2, "rtol": 1e-2}}')
    L.append(CM('        "bench": False,', 'True or {"benchtime": 0.5, "warmup": 10,'))
    C('        #   "wall_time": False, "l2_start": "full-clean"}: time it.')
    C('        #   wall_time adds wall-clock stats beside the GPU-event ones.')
    C('        #   l2_start: full-clean (default), full-dirty, warm (the')
    C('        #   kernel\'s own previous run), or none; l2_mode still works.')
    C('        #   Preparation runs outside the timing events.')
    C('        #   "timed": False in the table keeps it for timed runs and')
    C('        #   leaves a plain run untimed.')
    C('        # "cooperative": True,   # cooperative grid launch (what')
    C('        #                        # grid.sync() needs); the whole grid')
    C('        #                        # must fit on the GPU at once')
    L.append(CM('        "trace": {"warp": 0},', 'value trace: warp index, -1 = all'))
    L.append("    }")
    L.append("")
    return "\n".join(L) + "\n"


_TOML_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


# a TOML basic string's escapes: the quote, the backslash, \n and \t by name, other controls as \uXXXX
_TOML_ESCAPES = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\t": "\\t",
                 **{chr(c): "\\u%04X" % c for c in (*range(0x20), 0x7f) if chr(c) not in "\n\t"}}


def _toml_str(s: str) -> str:
    return '"' + "".join(_TOML_ESCAPES.get(ch, ch) for ch in str(s)) + '"'


def _toml_key(k) -> str:
    """A key as TOML writes it: bare when it can be, else a quoted basic string (webui/launchinfile.js keyText
    spells it the same way)."""
    k = str(k)
    return k if _TOML_BARE_KEY.fullmatch(k) else _toml_str(k)


def toml_value(v) -> str:
    """One inline TOML value; anything but plain data raises ValueError."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(int(v))
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(float(v))                # nan, inf, -inf
        r = repr(float(v))
        return r if ("." in r or "e" in r or "E" in r) else r + ".0"
    if isinstance(v, str):
        return _toml_str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        if not v:
            return "{}"
        return "{ " + ", ".join(f"{_toml_key(k)} = {toml_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, (datetime.date, datetime.time)):
        return v.isoformat()                    # a TOML date, time or date-time, as tomllib reads them
    with contextlib.suppress(ImportError):
        import numpy as np
        if isinstance(v, np.integer):
            return str(int(v))
        if isinstance(v, np.floating):
            return toml_value(float(v))
        if isinstance(v, np.ndarray):
            return toml_value(v.tolist())
    raise ValueError(f"{type(v).__name__} has no TOML spelling")


def _toml_rows(rows, comment_col=44, comments=True) -> list:
    """``[(key_eq_value, comment)]`` -> aligned lines; without ``comments``, comment-only rows go too."""
    out = []
    for text, cm in rows:
        if not comments:
            if text is not None:
                out.append(text)
            continue
        if text is None:
            out.append("# " + cm if cm else "")
            continue
        if cm:
            pad = max(1, comment_col - len(text))
            out.append(text + " " * pad + "# " + cm)
        else:
            out.append(text)
    return out


_TOML_HEAD = (
    "# Declarative plan: this file is DATA, nothing runs. It says what to feed",
    "# the kernel, how to launch it and what to expect. Edit and save; the",
    "# pane checks it and the next run/trace/profile uses it.",
    "# Ctrl/Cmd-Enter = save + run. Need computed inputs or a CPU reference?",
    "# Switch the pane's format to python (same keys, as a dict).",
)
# The first line names what an MCP-only agent can read (no repo file) first.
PLAN_HEADER_NOTE = ("(keys: plan_generate {name, function, comments: "
                    "true})")
def _toml_tmap_note() -> Tuple[str, ...]:
    """Every tensor-map key, from ``tensormap`` (their owner), for an agent with no repo."""
    import textwrap
    from rsi_core import tensormap as tm
    alts = lambda d: " | ".join(d)                            # noqa: E731
    text = (f"tensor_map: the buffer it reads, a pointer parameter's name or, "
            f"when no pointer parameter reaches it, a [buffers] entry "
            f"(b = \"uint8;n=4096\", or a table with dtype and a fill). "
            f"dtype: {alts(tm.DTYPES)}. global_dim: elements per dimension; "
            f"box_dim: the tile one copy moves (1..256); both innermost "
            f"first. Optional: global_strides (bytes, one per dimension after "
            f"the first, multiples of 16; default packed), element_strides "
            f"(1..8), swizzle ({alts(tm.SWIZZLE)}), l2_promotion "
            f"({alts(tm.L2_PROMOTION)}), oob_fill ({alts(tm.OOB_FILL)}), "
            f"offset (bytes into the buffer, a multiple of 16).")
    return (("# a CUtensorMap parameter is bound here, never by a request:",
             '#   { tensor_map = "<buffer>", dtype = "float16", '
             "global_dim = [..], box_dim = [..] }")
            + tuple(textwrap.wrap(text, 76, initial_indent="#   ",
                                  subsequent_indent="#   ")))


_TOML_ARGS_HEAD = (
    "# arguments by parameter NAME.",
    "# a pointer takes a fill table  { fill = \"randn\", n = N, seed = S }",
    "#   (fills: randn | lis | linspace | constant (value = V) | zero — a RECIPE",
    "#   the GPU worker regenerates, nothing is uploaded; seq | ones | rand are",
    "#   built here and shipped), a spec string \"float32;n=4096\" (zeroed),",
    "#   an h5 dataset { h5 = \"path\", dataset = \"name\" }, or a list of numbers.",
    "# seed 0 or 1 (the default) mixes the parameter's position into a random",
    "#   fill, so two buffers of one launch differ; seed >= 2 or salt = K gives",
    "#   the same bytes at any position (to compare two kernels' outputs).",
    "# randn, rand and randbytes draw the mix fast fill by default (memory",
    "#   speed, no period, no repeated windows); fast = false asks for the full",
    "#   draw. On a quantized fill fast = true tiles one 64 KiB draw.",
    "# a scalar takes a number. n may be a dims expression: \"n\", \"ceil_div(n, 4)\".",
)
_TOML_TMA_HEAD = (
    "# a TMA descriptor (a CUtensorMap parameter) names the buffer it reads",
    "# and the tensor's geometry, innermost dimension first (every key: the",
    "# note below). A tensor the kernel reads ONLY through maps has no pointer",
    "# parameter: a [buffers] table declares it. Uncomment and size these:",
    "# [buffers]",
)
_TOML_EXP_HEAD = (
    "# expected output buffers, by name: { h5 = \"ref.h5\", dataset = \"out\" }",
    "# (a run's own .h5 names an output out_<param>, e.g. out_y),",
    "# or a list of numbers. The run compares the FULL buffer (atol/rtol",
    "# above) and the verdict is PASS/FAIL. Empty = no verdict.",
)


def render_toml(facts: dict, comments: bool = False) -> str:
    """The declarative default: the python default's launch as data; terse unless ``comments``."""
    n = facts["n"]
    L = _plan_head(facts)
    if comments:
        L.extend(_TOML_HEAD)
    L.append("")
    top = [
        (f"grid = {toml_value(facts['grid'])}", _grid_comment(facts)),
        (None, 'grid = "num_sms"      # or symbolic: X = the GPU\'s SM '
               'count at run time ("2*num_sms" scales it)'),
        (f"block = {toml_value(facts['block'])}", _block_comment(facts)),
        (f"smem = {facts['smem']}", "dynamic shared memory bytes"),
        ("atol = 1e-5", "verification tolerances for `expected`"),
        ("rtol = 1e-5", None),
        ("bench = false",
         "true, or { benchtime = 0.5, warmup = 10, wall_time = false, "
         'l2_start = "full-clean", launches = 1 }: time it'),
        (None, "  launches: N launches per timed sample (1..1024 or \"auto\");"),
        (None, "  every time is per launch"),
        (None, "  wall_time adds wall-clock stats beside the GPU-event "
               "ones;"),
        (None, "  l2_start: full-clean (default), full-dirty, warm (the "
               "kernel's own previous run), or none; l2_mode still works"),
        (None, "  preparation runs outside the timing events"),
        (None, "  timed = false in the table keeps it for timed runs and leaves "
               "a plain run untimed"),
        (None, "cooperative = true    # a cooperative grid launch (what "
               "grid.sync() needs);"),
        (None, "                      # the whole grid must fit on the GPU "
               "at once"),
        ("trace = { warp = 0 }", "value trace: warp index, -1 = all"),
    ]
    L.extend(_toml_rows(top, 24, comments))
    dims = facts.get("dims")
    if dims:
        L.append("")
        if comments:
            L.append("# the dim vocabulary (abi.derive_args); counts and grid may name these")
        L.append("[dims]")
        L.extend(_toml_rows([(f"{_toml_key(k)} = {toml_value(v)}", None) for k, v in dims.items()]))
    L.append("")
    tm_buf = None
    tmaps = [r for r in facts["params"] if r["kind"] == "tensor_map"]
    if comments and tmaps:
        # one worked binding for the first map; it evaluates as it stands
        # (tests/test_plan_tensor_map.py)
        names = {str(r["name"]) for r in facts["params"]}
        tm_buf = str(tmaps[0]["name"]) + "_buf"
        while tm_buf in names:
            tm_buf += "_"
        L.extend(_TOML_TMA_HEAD)
        L.append(f'# {_toml_key(tm_buf)} = {{ dtype = "float16", '
                 'fill = "randn", n = 16777216, fast = true }')
        L.append("")
    if comments:
        L.extend(_TOML_ARGS_HEAD)
        if any(row["kind"] == "tensor_map" for row in facts["params"]):
            L.extend(_toml_tmap_note())
    L.append("[args]")
    rows, exp = [], []
    for row in facts["params"]:
        key, cm = _toml_key(row["name"]), _param_comment(row, toml=True)
        if row["kind"] == "tensor_map":
            rows.append((f'{key} = {{ tensor_map = "<buffer>" }}', cm))
            if tm_buf is not None and row is tmaps[0]:
                rows.append((None, "  e.g. a 4096 x 4096 fp16 row-major "
                                   "tensor read in 128-row x 64-column boxes:"))
                rows.append((None, f'  {key} = {{ tensor_map = '
                                   f'"{tm_buf}", dtype = "float16", '
                                   'global_dim = [4096, 4096], box_dim = '
                                   '[64, 128], swizzle = "128b" }'))
        elif row["count_scalar"]:
            rows.append((f"{key} = {n}", cm))
        elif row["kind"] != "buffer":
            try:
                tv = toml_value(row["value"]) if row["value"] is not None else "0"
            except ValueError:
                tv = "0"
            rows.append((f"{key} = {tv}", cm))
        elif row["h5"]:
            rows.append((f"{key} = {toml_value({'h5': row['h5']['path'], 'dataset': row['h5']['dataset']})}",
                         cm))
        elif row["role"] == "input":
            fill = ("randn" if row["elem"] in _FLOAT_ELEMS else
                    "zero" if row["elem"] in ("u8", "i8") else "seq")
            rows.append((f'{key} = {{ fill = "{fill}", n = {int(row["count"])} }}', cm))
        else:
            cnt = int(row["count"])
            rows.append((f'{key} = {{ fill = "zero", n = {cnt} }}', cm))
            exp.append((None, f'{key} = {{ h5 = "<file>.h5", dataset = "out_{row["name"]}" }}'
                              f'   # {cnt} {row["elem"]} values'))
    L.extend(_toml_rows(rows, 44, comments))
    L.append("")
    if comments:
        L.extend(_TOML_EXP_HEAD)
    L.append("[expected]")
    L.extend(_toml_rows(exp, 44, comments))
    L.append("")
    return "\n".join(L) + "\n"


def _data_h5_name(sub: dict) -> str:
    return sub["stem"] + ".data.h5"


def _freeze_data(src_h5: str, data_path: str) -> int:
    """Copy inputs.h5 into ``<stem>.data.h5``, merged over what it holds; -> old datasets kept.

    A toml -> python -> toml round trip binds datasets of the earlier freeze, which a plain copy
    would drop. New datasets win a name clash.
    """
    import h5py
    kept = 0
    # no fsync: the plan convert that writes it never had one, and the file can be large
    with atomic_path(data_path, mode=0o644, fsync=False) as tmp:
        with h5py.File(tmp, "w") as out, h5py.File(src_h5, "r") as new:
            for k in new.attrs:
                out.attrs[k] = new.attrs[k]
            for name in new:
                new.copy(name, out)
            if os.path.isfile(data_path):
                try:
                    old = h5py.File(data_path, "r")
                except OSError:
                    old = None        # not an h5 file: replaced outright
                if old is not None:
                    with old:
                        for name in old:
                            if name not in out:
                                old.copy(name, out)
                                kept += 1
    return kept


_TOML_TOP_ORDER = ("grid", "block", "smem", "cluster", "dims", "packs",
                   "places", "probes", "gpu", "atol",
                   "rtol", "bench", "trace", "readback", "saved", "capture", "timeout",
                   "save_h5", "outputs")


# a dotted table ([bench.phased]) is a section of its own, so its keys are never read as its parent's
_TOML_HEADER_LINE = re.compile(r"^\s*\[\s*([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)\s*\]\s*(?:#.*)?$")
_TOML_KEY_LINE = re.compile(r'^\s*([A-Za-z0-9_-]+|"[^"]*")\s*=')


def _merge_toml_text(text: str, over: dict, merged: dict) -> str:
    """``text`` with ``over``'s keys written in as their ``merged`` values; every other line stays.

    One-line values only: the caller checks the result parses to the merged state.
    """
    lines = text.splitlines()

    def section_of(i):
        name = None
        for j in range(i + 1):
            m = _TOML_HEADER_LINE.match(lines[j])
            if m:
                name = m.group(1)
            elif lines[j].lstrip().startswith("[["):
                name = "\0"           # an array of tables: never edited
        return name

    def key_of(line):
        m = _TOML_KEY_LINE.match(line)
        return None if m is None else m.group(1).strip('"')

    def put(table, k, v):
        new = f"{_toml_key(k)} = {toml_value(v)}"
        rows = [i for i in range(len(lines)) if section_of(i) == table]
        if table is not None and not rows:
            lines.extend(["", f"[{table}]", new])
            return
        for i in rows:
            if key_of(lines[i]) == str(k):
                lines[i] = new
                return
        keyed = [i for i in rows if key_of(lines[i]) is not None]
        at = (keyed[-1] + 1 if keyed else
              rows[0] + 1 if table is not None else
              next((i for i, ln in enumerate(lines) if _TOML_HEADER_LINE.match(ln)),
                   len(lines)))
        lines.insert(at, new)

    def drop(table, k):
        for i in [i for i in range(len(lines)) if section_of(i) == table]:
            if key_of(lines[i]) == str(k):
                del lines[i]
                return

    def has_section(table):
        return any((m := _TOML_HEADER_LINE.match(ln)) and m.group(1) == table for ln in lines)

    def drop_section(table):
        # the table's header and every line under it, up to the next header
        for i, ln in enumerate(lines):
            m = _TOML_HEADER_LINE.match(ln)
            if m and m.group(1) == table:
                end = next((j for j in range(i + 1, len(lines))
                            if _TOML_HEADER_LINE.match(lines[j]) or lines[j].lstrip().startswith("[[")),
                           len(lines))
                # a comment or blank line just above the next table is that table's, so it stays
                while end > i + 1 and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")):
                    end -= 1
                del lines[i:end]
                return

    def merge_keys(table, want):
        # each key of `want` in place, and a key the table holds but `want` lacks deleted
        for kk in [key_of(lines[i]) for i in range(len(lines)) if section_of(i) == table]:
            if kk is not None and kk not in want:
                drop(table, kk)
        for kk, vv in want.items():
            if not holds(table, kk, vv):
                put(table, kk, vv)

    def holds(table, k, v):
        # the key's line already says v, so it and its comment stay as written
        for i in [i for i in range(len(lines)) if section_of(i) == table]:
            if key_of(lines[i]) == str(k):
                try:
                    return list(tomllib.loads(lines[i]).values()) == [v]
                except tomllib.TOMLDecodeError:
                    return False
        return False

    for k, v in over.items():
        if isinstance(v, dict) and k in ("args", "expected", "dims", "buffers"):
            # a key the merged table no longer holds goes, and a line that already says its value keeps its comment
            whole = merged.get(k) if isinstance(merged.get(k), dict) else v
            for kk in [key_of(lines[i]) for i in range(len(lines)) if section_of(i) == str(k)]:
                if kk is not None and kk not in whole:
                    drop(str(k), kk)
            for kk, vv in v.items():
                if not holds(str(k), kk, vv):
                    put(str(k), kk, vv)
        elif k == "bench" and has_section("bench"):
            # a [bench] table keeps its own lines: each key in place, a removed one deleted, and a
            # [bench.phased] table edited the same way; bench = true or false replaces both tables
            if not isinstance(v, dict):
                drop_section("bench.phased")
                drop_section("bench")
                put(None, k, merged[k])
                continue
            phased = v.get("phased")
            if has_section("bench.phased") and not isinstance(phased, dict):
                drop_section("bench.phased")
            if has_section("bench.phased"):
                merge_keys("bench.phased", phased)
                v = {kk: vv for kk, vv in v.items() if kk != "phased"}
            merge_keys("bench", v)
        else:
            put(None, k, merged[k])
    return "\n".join(lines) + "\n"


def render_toml_state(state: dict, label: str, head: Tuple[str, ...] = ()) -> str:
    """Any declarative state dict -> TOML text: scalars first, then the tables."""
    L = [f"# CUDA Explorer plan for {label}   {PLAN_HEADER_NOTE}"]
    L.extend(head)
    L.append("")
    tables = {}
    for k in _TOML_TOP_ORDER:
        if k not in state or state[k] is None:
            continue
        v = state[k]
        if k == "dims" and isinstance(v, dict):
            tables["dims"] = v
            continue
        L.append(f"{_toml_key(k)} = {toml_value(v)}")
    for k, v in state.items():
        if k in _TOML_TOP_ORDER or k in ("args", "expected", "buffers", "param_bytes") or v is None:
            continue
        L.append(f"{_toml_key(k)} = {toml_value(v)}")
    for name in ("dims", "buffers", "param_bytes", "args", "expected"):
        tab = tables.get(name) if name == "dims" else state.get(name)
        if name in ("dims", "buffers") and not tab:
            continue
        if name == "param_bytes":
            if isinstance(tab, dict):
                L.append("")
                L.extend(_render_param_bytes_table(tab))
            continue
        if name == "args" and "param_bytes" in state and not tab:
            continue            # [param_bytes] replaces [args] (§8.5)
        if tab is None:
            tab = {}
        L.append("")
        if name == "args":
            L.extend(_TOML_ARGS_HEAD)
        elif name == "expected":
            L.extend(_TOML_EXP_HEAD)
        L.append(f"[{name}]")
        for k, v in (tab or {}).items():
            L.append(f"{_toml_key(k)} = {toml_value(v)}")
    L.append("")
    return "\n".join(L) + "\n"


def _pyq(v) -> str:
    """Like _py with double-quoted strings and lists as lists; a non-data value (a datetime) raises."""
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_pyq(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_pyq(k)}: {_pyq(x)}" for k, x in v.items()) + "}"
    if v is None or isinstance(v, (bool, int, float)):
        return _py(v)
    raise ValueError(f"a {type(v).__name__} value has no plan spelling "
                     "(plans hold numbers, strings, lists and tables)")


def _py_pretty(v, indent: int = 0) -> str:
    """A multi-line literal: small flat dicts stay on one line, others open one key per line."""
    pad = " " * indent
    if isinstance(v, dict):
        if not v:
            return "{}"
        flat = all(not isinstance(x, (dict, list, tuple)) or
                   (isinstance(x, (list, tuple)) and len(x) <= 3)
                   for x in v.values())
        if flat and len(v) <= 4:
            return _pyq(v)
        inner = [f"{pad}    {_pyq(k)}: {_py_pretty(x, indent + 4)}," for k, x in v.items()]
        return "{\n" + "\n".join(inner) + f"\n{pad}}}"
    return _pyq(v)


_PY_KEY_ORDER = ("packs", "places", "probes", "buffers", "args", "expected", "outputs",
                 "grid", "block",
                 "smem", "dims", "gpu", "atol", "rtol", "bench", "trace",
                 "readback", "saved", "capture", "timeout", "save_h5")


def render_python_state(state: dict, label: str) -> str:
    """A declarative state dict -> python plan text returning the same dict; comments do not survive."""
    ordered = {k: state[k] for k in _PY_KEY_ORDER if k in state}
    ordered.update({k: v for k, v in state.items() if k not in ordered})
    L = [f"# CUDA Explorer plan for {label}   {PLAN_HEADER_NOTE}",
         "# Converted from the declarative (toml) plan: the same launch as a",
         "# python dict. init_once() may now compute inputs with numpy/torch,",
         "# and run(inputs) -> {name: array} computes expected on the host.",
         "# A python plan runs only for the local human (the serve's own machine,",
         "# no token): over MCP keep the toml plan.",
         "import numpy as np", "", "",
         "def init_once():",
         "    return " + _py_pretty(ordered, 4), ""]
    return "\n".join(L) + "\n"


def _render_param_bytes_table(tab: dict, notes: Optional[dict] = None) -> list:
    L = ["[param_bytes]           # the kernel's whole parameter buffer, as captured"]
    L.append(f"launch = {toml_value(tab.get('launch'))}")
    L.append("patches = [")
    for p in tab.get("patches") or []:
        cell = "  { " + ", ".join(f"{k} = {toml_value(p[k])}"
                                  for k in ("at", "buffer", "offset")
                                  if k in p) + " },"
        cm = (notes or {}).get(p.get("at"))
        L.append(cell + ("  # " + cm if cm else ""))
    L.append("]")
    if tab.get("not_pointer_tables"):
        L.append("not_pointer_tables = " + toml_value(list(tab["not_pointer_tables"])))
    return L
