"""The launch plan keys for agents: help {topic: "plan_keys"}, GET /api/plan_keys and the pair folder's
get ["plan_keys"].

Every key comes from lineinfo_split/plan_keys.json, which scripts/gen_plan_keys.py writes from the plan
editor's help (webui/planhelp.js) and the example plans of the launch plan reference page
(webui/planref.html). Beside each key stands what the plan check answers when that key holds a wrong
value: the key is set to its own example's value in a plan the check accepts, then to a value of
another kind (or past its limits), and the check's refusal is quoted. A key whose example does not stand
alone in such a plan has no such line."""
import copy
import functools
import json
import os
import re
import tempfile
import tomllib
from typing import Optional

from .. import plan_eval, plan_task

SCHEMA = "kernelscope/plan-keys@1"
_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plan_keys.json")

# A plan the check accepts, for a kernel with the parameters the keys' own examples name: inputs x and w,
# outputs out and stamps, a CUtensorMap m over w, and an int n. The map reads w, which no key's example binds,
# so a key's wrong value on x is never refused for the map's sake.
_PARAMS = [{"name": "x", "kind": "buffer", "elem": "f32", "role": "input", "type": "const float *"},
           {"name": "w", "kind": "buffer", "elem": "f32", "role": "input", "type": "const float *"},
           {"name": "out", "kind": "buffer", "elem": "f32", "role": "output", "type": "float *"},
           {"name": "stamps", "kind": "buffer", "elem": "u32", "role": "output", "type": "unsigned int *"},
           {"name": "m", "kind": "tensor_map"},
           {"name": "n", "kind": "scalar", "elem": "i32", "type": "int"}]
_PARAMS = [dict(p, param=i) for i, p in enumerate(_PARAMS)]
_BASE = {"grid": 4, "block": 32,
         "args": {"x": "float32;n=128", "w": "float32;n=128", "out": "float32;n=128", "stamps": "uint32;n=128",
                  "m": {"tensor_map": "w", "dtype": "float32", "global_dim": [128], "box_dim": [32]}, "n": 128},
         "dims": {"n": 128}, "shapes": {"small": {"n": 128}, "big": {"n": 256}}}
_TASK = {"name": "k", "arch": "sm_100a", "entry": "k",
         "check": {"reference": "ref.py:k", "input_variants": ["randn*8"]}}
# The name a `*` path segment takes, by the segment before it.
_NAME = {"args": "x", "places": "x", "readback": "x", "saved": "x", "expected": "x", "tol": "x", "ktime_compare": "x",
         "compare": "out", "dims": "n", "shapes": "small", "product": "n", "draw": "n",
         "variant_tol": "randn*8", "defines": "VEC", "sass_defines": "STRIDE", "packs": "g", "buffers": "b"}

RULES = [
    "One plan per kernel function, in TOML or Python. A Python plan's init_once() (or init()) returns the same "
    "keys as a dict, and its optional run(inputs) returns the reference outputs as {name: array}; inputs holds "
    "the input buffers by name.",
    "Save it with plan {name, function, source}. A save that does not evaluate is refused (code plan_broken) and "
    "the previous plan stays. Every verb then needs only {name, function}.",
    "Keys are closed: an unknown key is refused by name at stage contract. Every scalar parameter needs a value "
    "(code scalar_unbound). Arguments are bound by parameter name.",
    "In a key's path, * is a name you choose (a parameter, a shape, a pack group). fill=<kind> is one fill, and "
    "fill=<kind>.<key> a key of an argument's table with that fill. tmap.<key> is a key of a CUtensorMap "
    "parameter's binding.",
    "Counts, grid, block, smem, scalars and integer fill keys may be dims expressions over [dims], written as "
    "strings: integers, names, + - * / // % (both divisions round down), parentheses, ceil_div (cdiv), min, max.",
    "A refusal is {ok: false, stage, code?, error, hint?}. Stages: parse (TOML syntax, with line and column), "
    "contract (a key, a name, a type, a count or a limit), import and init (a Python plan raised), trust (a "
    "Python plan not yet authorized to run), write (the plan's files could not be written).",
]


def load(path: str = None) -> dict:
    path = path or _DATA
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {doc.get('schema')!r}, not {SCHEMA}")
    return doc


# ------------------------------------------------------------------ the check's answer to a wrong value

def _toml(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_toml(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{json.dumps(k) if not k.replace('_', '').isalnum() else k} = {_toml(x)}"
                                for k, x in v.items()) + " }"
    return json.dumps(str(v))


def _fast(state: dict) -> Optional[str]:
    """None when the plan check's review accepts ``state``, else its refusal in one line."""
    try:
        out = plan_eval.resolve_state({"params": _PARAMS, "digests": False}, copy.deepcopy(state), None, "review",
                                      fmt="toml")
    except plan_eval.PlanError as e:
        return f"{e.stage}: {e}"
    except (ValueError, TypeError, KeyError) as e:
        return f"contract: {e}"
    return None if out.get("ok") else f"{out.get('stage') or 'contract'}: {out.get('error')}"


def _full(state: dict) -> Optional[str]:
    """The same for the whole evaluation a save runs (fills drawn, shapes and sweep expanded), under the
    serve's own buffer limits (plan_files.py's job). None too when it cannot run here: no line beats a wrong one."""
    from ..sasspatch import _MAX_BUF_ELEMS, _MAX_GEN_BUF_BYTES
    try:
        with tempfile.TemporaryDirectory(prefix="kscope-plan-keys-") as tmp:
            plan = os.path.join(tmp, "k.toml")
            with open(plan, "w", encoding="utf-8") as f:
                f.write("\n".join(f"{k} = {_toml(v)}" for k, v in state.items()) + "\n")
            job = {"plan_path": plan, "format": "toml", "params": _PARAMS, "out_json": os.path.join(tmp, "k.json"),
                   "out_h5": os.path.join(tmp, "k.h5"), "h5_rel": "k.h5",
                   "gen_buf_max_bytes": int(_MAX_GEN_BUF_BYTES), "h5_roots": [tmp],
                   "h5_max_elems": int(_MAX_BUF_ELEMS), "plan_dir": tmp, "header_dirs": [tmp]}
            try:
                out = plan_eval.evaluate(job)
            except plan_eval.PlanError as e:
                return f"{e.stage}: {e}"
            except (ValueError, TypeError, KeyError, MemoryError) as e:
                return f"contract: {e}"
    except OSError:
        return None
    return None if out.get("ok") else f"{out.get('stage') or 'contract'}: {out.get('error')}"


# A refusal in Python's own words ('int' object is not iterable) tells an agent nothing about the key, so the
# next wrong value is tried instead.
_INTERNAL = re.compile(r"object is not (iterable|subscriptable|callable)|object has no attribute|unhashable type")


def _answer(why: Optional[str]) -> Optional[str]:
    if why is None or _INTERNAL.search(why):
        return None
    why = " ".join(why.split())
    return why if len(why) <= 300 else why[:why.rfind(" ", 0, 297)] + " …"


def _write(key: str, bad) -> str:
    """The wrong value as a TOML line, its key quoted when it is not a bare key (randn*8)."""
    return f"{key if re.fullmatch(r'[A-Za-z0-9_-]+', key) else json.dumps(key)} = {_toml(bad)}"


def _check(state: dict) -> Optional[str]:
    return _fast(state) or _full(state)


def _deep_set(state: dict, path: list, value) -> None:
    d = state
    for k in path[:-1]:
        if not isinstance(d.get(k), dict):
            d[k] = {}
        d = d[k]
    d[path[-1]] = value


def _deep_merge(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)


def _placed(eid: str, example: str):
    """(state, path of the key) with the entry's own example in a plan the check accepts, or None."""
    try:
        ex = tomllib.loads(example)
    except tomllib.TOMLDecodeError:
        return None
    if len(ex) != 1:
        return None
    (k0, v0), = ex.items()
    if eid.startswith("tmap."):                      # a tensor map's key: on the base plan's map over w
        key = eid[5:]
        v = v0.get(key) if isinstance(v0, dict) else None
        if v is None:
            return None
        v = "w" if key == "tensor_map" else v
        state = copy.deepcopy(_BASE)
        state["args"]["m"][key] = v
        return state, ["args", "m", key], v
    if eid.startswith("fill="):
        kind, _, key = eid[5:].partition(".")
        segs = ["args", "*", key or "fill"]
    else:
        segs = eid.split(".")
    for i, s in enumerate(segs):
        if s == k0 or (s == "*" and i > 0):
            break
    else:
        return None
    prefix = [(_NAME.get(segs[j - 1], "n") if s == "*" else s) for j, s in enumerate(segs[:i])]
    name = (_NAME.get(segs[i - 1], "n") if segs[i] == "*" else k0) if i > 0 else k0
    state = copy.deepcopy(_BASE)
    if segs[0] == "task":
        state["task"] = copy.deepcopy(_TASK)
    nested = {}
    _deep_set(nested, prefix + [name], v0)
    _deep_merge(state, nested)
    path, cur = prefix + [name], v0
    for s in segs[i + 1:]:
        if not isinstance(cur, dict) or not cur:
            return None
        key = next(iter(cur)) if s == "*" else s
        if key not in cur:
            return None
        path.append(key)
        cur = cur[key]
    return state, path, cur


def _wrong_values(value, choices) -> list:
    if isinstance(value, bool):
        return ["maybe"]
    if isinstance(value, (int, float)):
        return [10 ** 12, -1, "not-a-name"]
    if isinstance(value, str):
        return (["not-a-choice"] if choices else []) + [[1]]
    if isinstance(value, list):
        return ["not-a-list", 7]
    if isinstance(value, dict):
        return [7]
    return []


_UNSET = object()


# A program plan the program check accepts, in a project whose targets are blur and scale.
_PROGRAM = {"buffers": {"img": {"fill": "rand", "n": 1024}, "out": {"fill": "zero", "n": 1024}},
            "steps": [{"kernel": "blur::blur3x3", "grid": 4, "block": 256,
                       "args": {"in": {"buf": "img"}, "out": {"buf": "out"}}}]}
_PROJECT = {"targets": [{"id": "blur"}, {"id": "scale"}]}


def _program_check(doc: dict) -> Optional[str]:
    from .program_ops import parse_program
    text = "\n".join(f"{k} = {_toml(v)}" for k, v in doc.items()) + "\n"
    _doc, why = parse_program(text, _PROJECT)
    return None if why is None else f"contract: {why}"


def _program_refusal(entry: dict) -> Optional[dict]:
    """The same for a step's key of a program plan, through the program check."""
    segs = entry["id"].split(".")
    try:
        ex = tomllib.loads(entry.get("example") or "")
    except tomllib.TOMLDecodeError:
        return None
    if len(segs) != 2 or segs[0] != "steps" or segs[1] not in ex:
        return None
    key, value = segs[1], ex[segs[1]]
    doc = copy.deepcopy(_PROGRAM)
    if key != "args":
        doc["steps"][0][key] = value
    if _program_check(doc) is not None:
        return None
    for bad in _wrong_values(value, entry.get("choices")):
        d = copy.deepcopy(doc)
        d["steps"][0][key] = bad
        why = _answer(_program_check(d))
        if why is not None:
            return {"write": _write(key, bad), "answer": why}
    return None


def refusal(entry: dict) -> Optional[dict]:
    """{write, answer}: a wrong value for this key and the plan check's refusal of it, or None."""
    if entry["id"].startswith("steps."):
        return _program_refusal(entry)
    if entry["id"].startswith("fill=") and "." not in entry["id"]:
        return None                  # a fill's own row: the wrong value would be fill's, the same on every row
    placed = _placed(entry["id"], entry.get("example") or "")
    if placed is None:
        return None
    state, path, value = placed
    if _fast(state) is not None:
        return None
    whole = _UNSET                   # the whole evaluation of the right plan, run once when it is needed
    for bad in _wrong_values(value, entry.get("choices")):
        s = copy.deepcopy(state)
        _deep_set(s, path, bad)
        why = _fast(s)
        if why is None:
            if whole is _UNSET:
                whole = _full(state)
            why = _full(s) if whole is None else None
        why = _answer(why)
        if why is not None:
            return {"write": _write(path[-1], bad), "answer": why}
    return None


# ------------------------------------------------------------------ the reference

# The keys whose values name each arch's per-block shared-memory maximum (smem_arch_max).
_SMEM_KEYS = ("smem", "shmem")


def smem_arch_max() -> dict:
    """{arch: the static + dynamic shared bytes one block may use there, opted in}, for each fleet arch
    (rsi_core.arches), from the table the run's smem_over_arch_limit check reads
    (ktime/model.py:smem_per_block_max); None for an arch it does not know, where the GPU decides."""
    from rsi_core.arches import ALL_ARCHS
    from ..ktime.model import smem_per_block_max
    return {a: smem_per_block_max(a) for a in ALL_ARCHS}


def _smem_words(caps: dict) -> str:
    """``caps`` as one clause, arches of one maximum together, in the fleet's order, and the unknown
    ones last."""
    by: dict = {}
    for arch, cap in caps.items():
        by.setdefault(cap, []).append(arch)

    def names(archs):
        return ", ".join(archs[:-1]) + " and " + archs[-1] if len(archs) > 1 else archs[0]
    parts = [f"{names(archs)} {cap}" for cap, archs in by.items() if cap is not None]
    if by.get(None):
        parts.append(f"{names(by[None])} unknown, so the run checks nothing there and the GPU decides")
    return (" (static plus dynamic, opted in; a run on a known GPU refuses past it, code smem_over_arch_limit): "
            + "; ".join(parts))


@functools.lru_cache(maxsize=2)
def _built(stamp) -> dict:
    doc = load(stamp[0])
    keys = []
    for e in doc["entries"]:
        row = {k: e[k] for k in ("id", "title", "section", "what", "values", "default", "example") if k in e}
        if row.get("id") in _SMEM_KEYS and isinstance(row.get("values"), str):
            # kernel-lab 002 took the worker's 233472 ceiling for a B200's limit (232448)
            caps = smem_arch_max()
            row["values"] += _smem_words(caps)
            row["arch_max"] = caps
        if e.get("choices"):
            row["choices"] = [lit for lit, _line in e["choices"]]
        if e.get("complete") is False:
            row["alias_or_ignored"] = True
        r = refusal(e)
        if r is not None:
            row["refused"] = r
        keys.append(row)
    return {"ok": True, "schema": SCHEMA, "rules": list(RULES), "sections": doc["sections"],
            "examples": doc["examples"], "keys": keys}


def reference() -> dict:
    """Every key with its values, default, example, fixed values and the check's answer to a wrong value,
    the minimal plans and the rules, as JSON."""
    from ..statkey import from_stat
    return copy.deepcopy(_built((_DATA, *from_stat(os.stat(_DATA)))))


def _sig_line(ex: dict) -> str:
    sigs = [(f"{s} (target {t})" if t else s) for t, s in ex["sigs"]]
    return " and ".join(sigs)


def _key_line(k: dict) -> str:
    line = f"- `{k['title']}`: {k['what']} Values: {k['values']}. Default: {k['default']}."
    if k.get("choices"):
        line += " One of: " + ", ".join(f"`{c}`" for c in k["choices"]) + "."
    line += f" Example: `{k['example']}`."
    if k.get("refused"):
        line += f" Wrong: `{k['refused']['write']}` is refused ({k['refused']['answer']})."
    return line


def _head(ref: dict) -> list:
    out = ["# Launch plan keys", "",
           "Every key a KernelScope launch plan takes: its values (type and limits), its default, a one-line "
           "example, and what the plan check answers to a wrong value. The plan editor's hover shows the same "
           "help.", "", "## Rules", ""]
    out += [f"- {r}" for r in ref["rules"]]
    out += ["", "## Minimal plans", "", "Each plan below passes the plan check for the kernel named above it."]
    for i, ex in enumerate(ref["examples"], 1):
        title = f"Plan {i}: " + (ex["section"].get("title") or "")
        if ex.get("caption"):
            title += f", {ex['caption']}"
        out += ["", f"### {title}", "", f"For `{_sig_line(ex)}`" + (" (a program plan across targets)."
                                                                      if ex["format"] == "program" else ".")]
        for name, text in ex["files"].items():
            out += ["", f"{name}, the header it imports:", "```python", text.rstrip("\n"), "```"]
        lang = "python" if ex["format"] == "python" else "toml"
        out += ["", f"```{lang}", ex["plan"].rstrip("\n"), "```"]
    return out


def _sections(ref: dict) -> list:
    """[(section, its keys)] in the page's order."""
    by_sec = {}
    for k in ref["keys"]:
        by_sec.setdefault(k["section"], []).append(k)
    return [(sec, by_sec[sec["id"]]) for sec in ref["sections"] if by_sec.get(sec["id"])]


def section_names() -> list:
    return [sec["id"] for sec, _rows in _sections(reference())]


def markdown() -> str:
    """The whole reference: the rules, the minimal plans and every key in full (GET /api/plan_keys)."""
    ref = reference()
    out = _head(ref) + ["", "## Keys", ""]
    for sec, rows in _sections(ref):
        out += [f"### {sec['title']}", "", sec["blurb"], ""] + [_key_line(k) for k in rows] + [""]
    return "\n".join(out).rstrip("\n") + "\n"


def overview() -> str:
    """help {topic: "plan_keys"}: the rules, the minimal plans and each section's key names."""
    ref = reference()
    out = _head(ref) + ["", "## Keys by section", "",
                        'help {topic: "plan_keys", name: "<section>"} answers one section with every key in full: '
                        "values, default, example and the check's answer to a wrong value.", ""]
    for sec, rows in _sections(ref):
        out.append(f"- `{sec['id']}`, {sec['title'].lower()}: " + ", ".join(k["title"] for k in rows))
    out += ["", "smem is at most 233472 bytes, the worker's opt-in ceiling, and each GPU's own per-block maximum is "
            "lower" + _smem_words(smem_arch_max()) + "."]
    return "\n".join(out).rstrip("\n") + "\n"


def section_text(name: str) -> Optional[str]:
    """One section in full, by its id or its title; None for a name that is neither."""
    ref = reference()
    for sec, rows in _sections(ref):
        if name in (sec["id"], sec["title"]) or name.lower() == sec["title"].lower():
            return "\n".join([f"# Launch plan keys: {sec['title']}", "", sec["blurb"], ""]
                             + [_key_line(k) for k in rows]) + "\n"
    return None
