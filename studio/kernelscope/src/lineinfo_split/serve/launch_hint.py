"""The launch a kernel's own source states, for the default plan (a templated
kernel launched with 128 threads computed a wrong answer under the default
``block = [32, 1, 1]`` without failing).

Read in order: a host launcher ``name<...><<<grid, block, ...>>>`` of this
function (and instance) with a constant block, plus its grid when constant;
``__launch_bounds__(N, ...)`` (a maximum, so ``guess: true``); a thread-count
template parameter (``THREADS``, ``BLOCK_SIZE``, ...) bound from the instance
(a guess too). Other namespaces' launchers and twice-declared constants are
skipped; two disagreeing launchers give no answer. Constants are integers,
``+ - * / % ( )``, the files' ``#define``/``constexpr`` integers and the
instance's template arguments. The text is scanned, never compiled: a hint, not
a fact. Pure."""
from __future__ import annotations

import ast
import re
from typing import Dict, List, Optional

_THREAD_NAME = re.compile(
    r"^(k?n?threads?|k?num_?threads|k?nthreads|k?block_?(size|dim|threads)?|"
    r"k?threads_?per_?block|tpb|nt)$", re.I)
_DEFINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)[ \t]+([^\n]+)$", re.M)
_CONST = re.compile(r"\b(?:static\s+)?(?:constexpr|const)\s+(?:unsigned\s+|signed\s+)?"
                    r"(?:int|long|short|size_t|unsigned|u?int(?:8|16|32|64)_t)\s+"
                    r"([A-Za-z_]\w*)\s*=\s*([^;{}]+);")


def _strip_comments(text: str) -> str:
    """The text without comments, line numbers kept."""
    text = re.sub(r"/\*.*?\*/", lambda m: " " + "\n" * m.group(0).count("\n"),
                  text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _split_top(s: str) -> List[str]:
    """``s`` split at commas outside any bracket."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def _eval(expr: str, env: Dict[str, int]) -> Optional[int]:
    """A constant integer expression, or None."""
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip())
    e = {"true": "1", "false": "0"}.get(e, e)
    try:
        node = ast.parse(e, mode="eval").body
    except SyntaxError:
        return None

    def go(n, depth=0):
        if depth > 32:
            raise ValueError
        if isinstance(n, ast.Constant) and isinstance(n.value, int) \
                and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = go(n.operand, depth + 1)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = go(n.left, depth + 1), go(n.right, depth + 1)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, (ast.Div, ast.FloorDiv)) and b:
                return int(a / b)          # C integer division
            if isinstance(n.op, ast.Mod) and b:
                return a % b
        raise ValueError
    try:
        v = go(node)
    except (ValueError, RecursionError):
        return None
    return v if isinstance(v, int) else None


def _constants(texts: List[str]) -> Dict[str, int]:
    """``#define`` and ``constexpr``/``const`` integer constants."""
    raw = {}
    for t in texts:
        raw.update({m.group(1): m.group(2) for m in _DEFINE.finditer(t)})
        raw.update({m.group(1): m.group(2) for m in _CONST.finditer(t)})
    # a name declared twice is ambiguous: no value rather than the last one
    seen: Dict[str, set] = {}
    for t in texts:
        for m in list(_DEFINE.finditer(t)) + list(_CONST.finditer(t)):
            seen.setdefault(m.group(1), set()).add(" ".join(m.group(2).split()))
    raw = {k: v for k, v in raw.items() if len(seen.get(k, ())) <= 1}
    env: Dict[str, int] = {}
    for _ in range(4):                       # constants built from constants
        for k, v in raw.items():
            if k not in env:
                got = _eval(v, env)
                if got is not None:
                    env[k] = got
    return env


def _dim3(expr: str, env: Dict[str, int]) -> Optional[List[int]]:
    """A launch dimension: an integer expression or ``dim3(x, y, z)``."""
    m = re.fullmatch(r"\s*(?:dim3|::dim3)\s*[({]\s*(.*?)\s*[)}]\s*", expr, re.S)
    parts = _split_top(m.group(1)) if m else [expr]
    vals = [_eval(p, env) for p in parts]
    if not 1 <= len(vals) <= 3 or any(v is None or v < 1 for v in vals):
        return None
    return (vals + [1, 1])[:3]


def _norm_args(s: str) -> str:
    """Template arguments as one comparable string (``128u`` = ``128``)."""
    return re.sub(r"\b(\d+)[uUlL]+\b", r"\1", re.sub(r"\s+", "", s or ""))


def template_instance(demangled: Optional[str], base: str) -> Optional[List[str]]:
    """The template arguments of ``base<...>`` in a demangled name, or None."""
    if not demangled:
        return None
    i = demangled.find(base + "<")
    if i < 0:
        return None
    depth, j = 0, i + len(base)
    for k in range(j, len(demangled)):
        if demangled[k] == "<":
            depth += 1
        elif demangled[k] == ">":
            depth -= 1
            if depth == 0:
                return _split_top(demangled[j + 1:k])
    return None


def _definition(text: str, base: str):
    """(template parameter text or None, declaration text before the name) of
    ``base``'s ``__global__`` definition, or None."""
    for m in re.finditer(rf"\b{re.escape(base)}\s*\(", text):
        head_start = max(text.rfind(";", 0, m.start()), text.rfind("}", 0, m.start())) + 1
        head = text[head_start:m.start()]
        if "__global__" not in head:
            continue
        tm = re.search(r"template\s*<(.*)>", head, re.S)
        return (tm.group(1) if tm else None), head
    return None


def infer(texts: Dict[str, str], function: str,
          demangled: Optional[str] = None) -> dict:
    """``{block, grid?, from}`` from the source, or ``{}``. ``texts``: {file:
    text}; ``function``: the kernel's base or extern "C" name."""
    base = re.split(r"[<(]", function.split("::")[-1], 1)[0].strip()
    if not re.fullmatch(r"[A-Za-z_]\w*", base or ""):
        return {}
    # the kernel's namespace from the demangled name: other namespaces' launchers are skipped
    qual = None
    if demangled:
        head = re.split(r"[<(]", demangled, 1)[0].split()[-1] if demangled.split() else ""
        if "::" in head:
            qual = head.rsplit("::", 1)[0]
    clean = {k: _strip_comments(v) for k, v in texts.items()}
    env = _constants(list(clean.values()))
    inst = template_instance(demangled, base)
    # 1. host launchers of this function and instance
    found = []
    pat = re.compile(rf"((?:\w+\s*::\s*)*)\b{re.escape(base)}\s*(<(?:[^<>;]|<[^<>;]*>)*>)?"
                     rf"\s*<<<(.*?)>>>", re.S)
    for fname, t in clean.items():
        for m in pat.finditer(t):
            lq = re.sub(r"\s+", "", m.group(1)).rstrip(":")
            if lq and qual is not None and not (qual == lq or qual.endswith("::" + lq)):
                continue                     # another namespace's kernel
            if lq and qual is None:
                continue                     # a qualified kernel; this one is not
            targs = m.group(2)
            if targs and inst is not None and \
                    _norm_args(targs[1:-1]) != _norm_args(",".join(inst)):
                continue                     # another instance's launcher
            cfg = _split_top(m.group(3))
            if len(cfg) < 2:
                continue
            line = t.count("\n", 0, m.start()) + 1
            found.append((_dim3(cfg[1], env), _dim3(cfg[0], env),
                          f"{fname}:{line}", " ".join(m.group(0).split())[:80]))
    if found:
        blocks = {tuple(b) if b else None for b, _g, _w, _s in found}
        if len(blocks) == 1 and None not in blocks:
            b, _g, where, text = found[0]
            out = {"block": b, "from": f"the launcher `{text}` ({where})"}
            grids = {tuple(g) if g else None for _b, g, _w, _s in found}
            if len(grids) == 1 and None not in grids:
                out["grid"] = found[0][1]
            return out
    # the definition: __launch_bounds__, then a thread-count template parameter
    for fname, t in clean.items():
        d = _definition(t, base)
        if d is None:
            continue
        tparams, head = d
        tenv = dict(env)
        names = []
        if tparams is not None:
            for i, p in enumerate(_split_top(tparams)):
                pm = re.search(r"([A-Za-z_]\w*)\s*(?:=\s*([^,]+))?$", p.strip())
                if not pm:
                    continue
                names.append(pm.group(1))
                val = (inst[i] if inst is not None and i < len(inst)
                       else pm.group(2))
                v = _eval(val, env) if val is not None else None
                if v is not None:
                    tenv[pm.group(1)] = v
        lb = re.search(r"__launch_bounds__\s*\((.*)\)", head, re.S)
        if lb:
            arg = _split_top(lb.group(1))
            v = _eval(arg[0], tenv) if arg else None
            if v is not None and v >= 1:
                # a maximum, not the block: (16, 16) under bounds 256 is common
                return {"block": [v, 1, 1], "guess": True,
                        "from": f"__launch_bounds__({arg[0].strip()}) ({fname}), "
                                "a maximum; the block may be smaller or 2-D"}
        for nm in names:
            if _THREAD_NAME.match(nm) and tenv.get(nm, 0) >= 1:
                return {"block": [tenv[nm], 1, 1], "guess": True,
                        "from": f"the template argument {nm} = {tenv[nm]} ({fname})"}
    return {}
