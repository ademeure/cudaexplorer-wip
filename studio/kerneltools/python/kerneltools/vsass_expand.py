"""vsass's dynamic-variable layer (studio/kernelscope/docs/VSASS.md): ``expand`` runs ``.set``, ``.repeat``,
``.pressure``/``.precise`` and ``.vreg`` directives, ``{expr}`` interpolation and
post-instruction update blocks over SASS text, through a closed integer expression grammar.
The syntax it reads (the directive and token patterns, comment masking, scratch spelling)
is vsass.py's."""
from __future__ import annotations

import ast
import operator
import re
from typing import Dict, List, Optional, Set, Tuple

from .vsass import (BARE_RE, CLASS_FILE, CLASS_SIZE, ENDREPEAT_RE, INTERP_RE, PRECISE_RE,
    PRESSURE_RE, REPEAT_RE, SET_RE, VREG_ALIASES, VREG_CLASSES, UPDATE_RE, VPRED_CLASSES, VPRED_RE, VREG_DECL_HEAD,
    VREG_DECL_RE, VREG_RE, NAMED_BASE, VsassError, code_only, mask_block_comments, member_index, name_number,
    scratch_to_flat, splice, written_number)


_MAX_VAL = 1 << 64          # env values / expression results stay 64-bit
_MAX_EXPANDED_LINES = 65536  # aggregate .repeat blowup bound
_MAX_EXPAND_STEPS = 1 << 20  # evaluated lines: a directive-only .repeat emits nothing
_MAX_EXPR_LEN = 2048         # the parser recurses per term: no raw RecursionError

# '/' is integer floor division: register ids are integers
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.floordiv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
           ast.LShift: operator.lshift, ast.RShift: operator.rshift, ast.BitAnd: operator.and_,
           ast.BitOr: operator.or_, ast.BitXor: operator.xor}
# ast.Load: the ctx node every Name carries
_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
                  ast.USub, ast.UAdd, *_BINOPS)


def _eval_expr(expr: str, env: Dict[str, int], line: Optional[int]) -> int:
    if len(expr) > _MAX_EXPR_LEN:
        raise VsassError(f"expression exceeds {_MAX_EXPR_LEN} characters", line)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise VsassError(f"bad expression {expr!r}: {e.msg}", line)
    except (RecursionError, MemoryError):
        # CPython's parser overflows on deep nesting before the whitelist can refuse
        raise VsassError(f"expression {expr!r}: nesting too deep", line)
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise VsassError(
                f"expression {expr!r}: {type(node).__name__} is not part of "
                "the closed vsass grammar (ints, names, + - * / // % "
                "<< >> & | ^, unary -)", line)

    def ev(n) -> int:
        if isinstance(n, ast.Constant):
            if not isinstance(n.value, int) or isinstance(n.value, bool):
                raise VsassError(f"expression {expr!r}: only integer literals", line)
            if abs(n.value) > _MAX_VAL:
                raise VsassError(f"expression {expr!r}: literal exceeds 2^64", line)
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise VsassError(
                    f"undefined variable {n.id!r} (set it with "
                    f"'.set {n.id} = …' first)", line)
            return env[n.id]
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else +v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.LShift) and not 0 <= b <= 64:
                # bound the shift amount itself: 1 << 10**10 allocates gigabytes
                raise VsassError(f"expression {expr!r}: shift amount {b} outside 0..64", line)
            try:
                r = _BINOPS[type(n.op)](a, b)
            except ZeroDivisionError:
                raise VsassError(f"expression {expr!r}: division by zero", line)
            except (ArithmeticError, ValueError, TypeError, MemoryError) as e:
                # every arithmetic failure is a structured, line-numbered refusal
                raise VsassError(f"expression {expr!r}: {type(e).__name__}: {e}", line)
            if abs(r) > _MAX_VAL:
                raise VsassError(
                    f"expression {expr!r}: value overflow (|result| > 2^64)",
                    line)
            return r
        raise VsassError(f"expression {expr!r}: unsupported node", line)
    try:
        return ev(tree.body)
    except RecursionError:
        # a ~1000-term chain parses fine but overflows ev()'s recursion
        raise VsassError(f"expression {expr!r}: nesting too deep", line)


_INCDEC_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*(\+\+|--)\s*$")
_AUGSET_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*(\+=|-=|\*=|%=|=)\s*(.+?)\s*$")
_AUG_OPS = {"+=": operator.add, "-=": operator.sub, "*=": operator.mul, "%=": operator.mod}


def _apply_updates(body: str, env: Dict[str, int], line: int) -> None:
    for stmt in body.split(";"):
        if not stmt.strip():
            continue
        if m := _INCDEC_RE.match(stmt):
            name, op, expr, val = m.group(1), m.group(2)[0] + "=", "1", 1
        elif m := _AUGSET_RE.match(stmt):
            name, op, expr = m.groups()
            val = _eval_expr(expr, env, line)
        else:
            raise VsassError(f"bad update statement {stmt.strip()!r} "
                             "(want x = expr, x += n, x++, …)", line)
        if op != "=" and name not in env:
            raise VsassError(f"undefined variable {name!r} in update block", line)
        try:
            env[name] = val if op == "=" else _AUG_OPS[op](env[name], val)
        except (ArithmeticError, ValueError, TypeError, MemoryError) as e:
            raise VsassError(f"update {name}{op}{expr}: {type(e).__name__}: {e}", line)
        # the evaluator's 2^64 bound: '.repeat 32 { a *= a }' would exhaust memory
        if abs(env[name]) > _MAX_VAL:
            raise VsassError(f"update left |{name}| > 2^64 (value overflow)", line)


def _interp_line(text: str, env: Dict[str, int], line: int) -> str:
    def sub(m: "re.Match") -> str:
        val = _eval_expr(m.group(2), env, line)
        if val < 0:
            raise VsassError(
                f"{m.group(1)}{{{m.group(2)}}} evaluated to {val} — "
                "register ids cannot be negative", line)
        cls = VREG_ALIASES.get(m.group(1), m.group(1))
        if cls in CLASS_SIZE or cls in VPRED_CLASSES:      # a group's number, not a member's, as written
            written_number(val // CLASS_SIZE.get(cls, 1), f"{m.group(1)}{{{m.group(2)}}}", line)
        return f"{m.group(1)}{val}"
    text = INTERP_RE.sub(sub, text)

    def bare(m: "re.Match") -> str:
        name = m.group(1)
        if name not in env:
            raise VsassError(
                f"R{name}: variable {name!r} is undefined (bare-letter "
                f"sugar for R{{{name}}}; set it with '.set {name} = …')",
                line)
        v = env[name]
        if v < 0:
            raise VsassError(f"R{name} evaluated to {v}", line)
        return f"R{v}"
    return BARE_RE.sub(bare, text)


def _interp_masked(raw: str, spans, env: Dict[str, int], line: int) -> Tuple[str, str]:
    """Interpolate ``raw`` outside its block-comment spans: ``(emitted line, masked copy)``.
    The comment rides out verbatim; the masked copy is what later passes read as code."""
    parts: List[str] = []
    mparts: List[str] = []
    last = 0
    for s, e in spans:
        seg = _interp_line(raw[last:s], env, line)
        parts += [seg, raw[s:e]]
        mparts += [seg, " " * (e - s)]
        last = e
    seg = _interp_line(raw[last:], env, line)
    return "".join(parts) + seg, "".join(mparts) + seg


def _resolve_vreg_decls(out: List[str], out_masked: List[str],
                        decl_list: list, env: Dict[str, int],
                        opts_out: dict) -> List[str]:
    """Post-expansion ``.vreg`` resolution (studio/kernelscope/docs/VSASS.md "named vregs"): auto ids start
    past each class's max used id, group-aligned, so an alias never collides with or
    splits a group. Aliases become ordinary vreg tokens in code only; the map rides out in
    ``opts_out["vreg_aliases"]``. ``out_masked`` alone answers "is this token code?"."""
    used: Dict[str, Set[int]] = {}
    for ln in out_masked:
        code = ln.split("//")[0]
        for m in (*VREG_RE.finditer(code), *VPRED_RE.finditer(code)):
            cls, n = VREG_ALIASES.get(m.group(1), m.group(1)), int(m.group(2))
            if n // CLASS_SIZE.get(cls, 1) < NAMED_BASE:       # a named register's number is no id to count past
                used.setdefault(cls, set()).add(n)
    alias_map: Dict[str, str] = {}
    # explicit ids first, so both declaration orders land two names on distinct vregs
    for names, cls, expl, _lineno, _written in decl_list:
        if expl is not None and expl // CLASS_SIZE.get(cls, 1) < NAMED_BASE:    # '= Dsum' reserves no id to count past
            used.setdefault(cls, set()).update(range(expl, expl + len(names)))
    for names, cls, expl, lineno, written in decl_list:
        base = expl
        if expl is None:
            # group-aligned past the class's highest id; the whole group is reserved
            gsize = CLASS_SIZE.get(cls, 1)
            base = max(used.get(cls, ()), default=-1) + 1
            base = -(-base // gsize) * gsize
            # past a written V9223372036854775807 the next id would be a name's number
            written_number((base + max(len(names), gsize) - 1) // gsize, written, lineno)
            used.setdefault(cls, set()).update(range(base, base + max(len(names), gsize)))
        for k, nm in enumerate(names):
            if nm in env:
                raise VsassError(
                    f".vreg {nm!r} collides with variable {nm!r} (aliases "
                    "and .set variables share the identifier space)",
                    lineno)
            alias_map[nm] = f"{cls}{base + k}"
    pat = re.compile(r"\b(?:%s)\b" % "|".join(
        re.escape(n) for n in sorted(alias_map, key=len, reverse=True)))
    seen: Set[str] = set()

    def use(m: "re.Match") -> str:
        seen.add(m.group(0))
        return alias_map[m.group(0)]
    # names are found in the code copy (a '//' inside a block comment is no line comment) and
    # spliced into the real text: comments and strings keep the human name and are no use
    new_out = [splice(ln, code_only(mln), pat, use) for ln, mln in zip(out, out_masked)]
    new_masked = [splice(mln, code_only(mln), pat, use) for mln in out_masked]
    for names, _cls, _expl, lineno, _written in decl_list:
        for nm in names:
            if nm not in seen:
                raise VsassError(
                    f".vreg {nm!r} declared but never used (aliases match as "
                    "whole words in instruction text)", lineno)
    opts_out["vreg_aliases"] = dict(alias_map)
    return new_out, new_masked


def expand(text: str, env: Optional[Dict[str, int]] = None,
           options: Optional[dict] = None, *, flat: bool = False, masked: Optional[List[str]] = None
           ) -> Tuple[List[str], Dict[str, int]]:
    """Run the dynamic-variable layer over ``text``: ``(lines, final_env)``.

    Directives and update blocks are consumed; ``.repeat`` bodies are emitted N times with
    the environment advancing; lines without vsass syntax pass through byte-identical.
    ``options`` is filled from in-file directives (``.pressure`` -> ``on_pressure``,
    ``.precise`` -> ``precise``, ``.vreg`` -> ``vreg_aliases``, to pass on as
    ``aliases=``). ``.vreg`` is whole-file and refused inside ``.repeat``. Block comments
    carry across lines. Scratch tokens in the v2 spelling come out as flat member tokens;
    ``flat=True`` says the caller already ran :func:`scratch_to_flat`. ``masked``, when given, is filled with each
    line's copy with its block comments blanked, because a comment that a dropped directive line opened still
    covers the lines after it."""
    env = dict(env or {})
    opts_out = options if options is not None else {}
    if not flat:
        text = scratch_to_flat(text)
    ex = _Expander(text.splitlines(), env, opts_out)
    ex.run(0, in_repeat=False)
    out, out_masked = (_resolve_vreg_decls(ex.out, ex.out_masked, ex.decls, env, opts_out) if ex.decls
                       else (ex.out, ex.out_masked))
    if masked is not None:
        masked[:] = out_masked
    return out, env


_VREG_IN_REPEAT = ".vreg inside .repeat (aliases are whole-file — declare it outside the loop)"


class _Expander:
    """One expansion's state: the source lines with their block-comment spans and masked
    copies (every directive decision reads the masked copy), the environment, the in-file
    options, the ``.vreg`` declarations and the lines emitted so far. ``steps`` counts every
    line evaluated or scanned against the blowup bound."""

    def __init__(self, src: List[str], env: Dict[str, int], opts_out: dict):
        self.src = src
        self.masked, self.spans = mask_block_comments(src)
        self.env = env
        self.opts = opts_out
        self.out: List[str] = []
        self.out_masked: List[str] = []
        self.decls: list = []                # (names, class, explicit id or None, line, the directive as written)
        self.decl_names: Set[str] = set()
        self.steps = 0

    def run(self, i: int, in_repeat: bool) -> int:
        """Expand from line ``i`` to the end, or (``in_repeat``) to the ``.endrepeat`` that
        closes the body -> the index it stopped at."""
        while i < len(self.src):
            mraw = self.masked[i]
            lineno = i + 1
            self._step(lineno)
            if ENDREPEAT_RE.match(mraw):
                if in_repeat:
                    return i
                raise VsassError(".endrepeat without .repeat", lineno)
            if VREG_DECL_HEAD.match(mraw):
                if in_repeat:
                    # refused at any count: a second pass would redeclare, zero would drop
                    raise VsassError(_VREG_IN_REPEAT, lineno)
                self._declare(mraw, lineno)
            elif m := PRESSURE_RE.match(mraw):
                self.opts["on_pressure"] = m.group(1)
            elif m := PRECISE_RE.match(mraw):
                self.opts["precise"] = m.group(1) == "on"
            elif m := SET_RE.match(mraw):
                self.env[m.group(1)] = _eval_expr(m.group(2), self.env, lineno)
            elif m := REPEAT_RE.match(mraw):
                # the body runs here, not in a helper: one frame per nesting level keeps the
                # depth Python's recursion limit allows
                count = _eval_expr(m.group(1), self.env, lineno)
                if not 0 <= count <= 4096:
                    raise VsassError(f".repeat count {count} outside 0..4096", lineno)
                end = None
                for it in range(count):
                    if m.group(2) is not None:
                        self.env[m.group(2)] = it
                    end = self.run(i + 1, in_repeat=True)
                i = self._skip_body(i + 1, lineno) if end is None else end
            else:
                self._emit(i, lineno)
            i += 1
        if in_repeat:
            raise VsassError(".repeat without .endrepeat", len(self.src))
        return i

    def _step(self, lineno: int) -> None:
        self.steps += 1
        if self.steps > _MAX_EXPAND_STEPS:
            raise VsassError(
                f"expansion exceeded {_MAX_EXPAND_STEPS} evaluated "
                "lines (nested .repeat blowup?)", lineno)

    def _declare(self, mraw: str, lineno: int) -> None:
        """One ``.vreg`` line: names a class auto-numbers later, or explicit ids (a v2 group
        and its members from the base)."""
        m = VREG_DECL_RE.match(mraw)
        if m is None:
            raise VsassError("bad .vreg directive (want '.vreg name CLASS' to auto-number or "
                             "'.vreg name = CLASSn' / '.vreg lo, hi = D4' for explicit ids; "
                             "names are lowercase-initial; classes "
                             + "/".join([*(c[0] for c in VREG_CLASSES), *VPRED_CLASSES]) + ")", lineno)
        names = [s.strip() for s in m.group(1).split(",")]
        if len(set(names)) != len(names):
            raise VsassError("duplicate name in .vreg", lineno)
        for nm in names:
            if nm in self.decl_names:
                raise VsassError(f".vreg {nm!r} already declared (aliases are whole-file, "
                                 "declare each once — and outside .repeat)", lineno)
            self.decl_names.add(nm)
        dcls = m.group(2) or m.group(3)
        dcls = VREG_ALIASES.get(dcls, dcls)
        target = m.group(4)            # a number or a name: '.vreg acc = Dsum' names the register Dsum
        expl = None if target is None else (
            written_number(int(target), m.group(3) + target, lineno) if target.isdigit() else name_number(target))
        member, rhs = m.group(5), mraw.split("=")[-1].strip()
        if member is not None and dcls not in CLASS_SIZE:
            raise VsassError(f".vreg {rhs}: a predicate class has no members", lineno,
                             code="scratch_unit_access")
        if expl is not None and dcls in CLASS_SIZE:
            # v2: '= D2' names the pair and its members from the base
            size = CLASS_SIZE[dcls]
            k = 0 if member is None else member_index(dcls, member, rhs)
            if size > 1 and len(names) > size - k:
                raise VsassError(f".vreg names {len(names)} members from {rhs}, but a {dcls} "
                                 f"group has {size}: name at most {size - k}, or declare the "
                                 "rest on another group", lineno)
            expl = expl * size + k
        if expl is not None and CLASS_SIZE.get(dcls, 1) == 1 and len(names) > 1:
            # '.vreg lo, hi = V3' takes V3 and V4: the ids stay below 2**63, and the register after a name is another
            # name's, so a named single register takes one alias
            if not target.isdigit():
                raise VsassError(f"{mraw.strip()}: the named register {rhs} is one register, so it takes one name; "
                                 "declare the others on registers of their own", lineno)
            if expl + len(names) > NAMED_BASE:
                raise VsassError(f"{mraw.strip()}: {len(names)} names from {dcls}{expl} reach "
                                 f"{dcls}{expl + len(names) - 1}, but a virtual register's number must be below "
                                 f"{NAMED_BASE} (2**63); start the list at a smaller number", lineno)
        self.decls.append((names, dcls, expl, lineno, mraw.strip()))

    def _skip_body(self, j: int, lineno: int) -> int:
        """A zero-count body is still scanned to its ``.endrepeat`` (each line is a step: a
        skipped body is re-scanned per outer pass), and refuses a ``.vreg`` inside as a
        counted one does."""
        depth = 1
        while j < len(self.src):
            self._step(j + 1)
            mj = self.masked[j]
            if VREG_DECL_HEAD.match(mj):
                raise VsassError(_VREG_IN_REPEAT, j + 1)
            if REPEAT_RE.match(mj):
                depth += 1
            elif ENDREPEAT_RE.match(mj):
                depth -= 1
                if depth == 0:
                    return j
            j += 1
        raise VsassError(".repeat without .endrepeat", lineno)

    def _emit(self, i: int, lineno: int) -> None:
        """An ordinary line: strip its update block (found in the masked copy), interpolate,
        emit, then run the update."""
        raw = self.src[i]
        um = UPDATE_RE.search(self.masked[i])
        emit_text = raw
        keep = self.spans[i]
        if um:
            emit_text = raw[:um.start()] + ";"
            keep = [(s, e) for s, e in keep if e <= um.start()]
        line_out, line_masked = _interp_masked(emit_text, keep, self.env, lineno)
        self.out.append(line_out)
        self.out_masked.append(line_masked)
        if len(self.out) > _MAX_EXPANDED_LINES:
            raise VsassError(
                f"expansion exceeded {_MAX_EXPANDED_LINES} lines "
                "(nested .repeat blowup?)", lineno)
        if um:
            _apply_updates(um.group("body"), self.env, lineno)
