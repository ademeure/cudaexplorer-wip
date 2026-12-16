"""The plan of a block-scoped value trace (docs/INLINE_SASS.md §15): one sub_id per binder value at block
start and end and per ``__trace__`` argument, shared by the SASS and the reference twin so
``trace.diff_traces`` aligns them with no heuristic.

The probes are inline (``__lis_probe_i``): a ``__noinline__`` call beside a marker loop would make ptxas
spill the binder registers the marker exists to materialise. An alias binder ``in(y = a[i])`` declares
``y`` only in the SASS twin, so the reference twin probes ``(a[i])`` instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .errors import InlineSassError

__all__ = ["TracePoint", "TracePlan", "build_plan", "TRACE_TOKEN", "PROBE_FN", "TRACE_CODES"]

PROBE_FN = "__lis_probe_i"

TRACE_TOKEN = "__trace__"

# every refusal code this module raises; the driver maps them all to REFUSED_TRACE
TRACE_CODES = frozenset({"trace_expr", "trace_ref", "trace_arg", "trace_scope",
                         "trace_block"})

# the reference twin evaluates an alias binder's expression a second time, so it must be free of effects
_EFFECT_TOKENS = ("++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
                  "^=", "<<=", ">>=")

# A text scan cannot prove a call pure (atomicAdd, clock(), a volatile read and operator() look alike).
_CALL_RE = re.compile(r"[A-Za-z_]\w*\s*\(")

_IDENT_RE = re.compile(r"[A-Za-z_]\w*")

_NOT_A_VARIABLE = frozenset({
    "const", "static", "float", "double", "int", "unsigned", "signed",
    "char", "short", "long", "bool", "void", "sizeof", "true", "false",
    "nullptr", "reinterpret_cast", "static_cast", "const_cast", "auto"})

# A reference body that leaves skips the block's out-probes, and a __sass__ body cannot leave except by
# EXIT, whose lanes the trace reads as exited (TracePlan.exits). break and continue leave only outside the
# body's own loops or switches.
_ALWAYS_ESCAPE = ("return", "goto")
_NESTING_WORDS = ("for", "while", "do", "switch")
#: string-literal prefixes that make a raw string: R"delim( ... )delim" has no escapes
_RAW_PREFIXES = ("R", "u8R", "uR", "UR", "LR")


@dataclass
class TracePoint:
    """One probe: one value, one sub_id, in both twins."""

    id: int
    kind: str                     # "binder" | "trace"
    phase: str                    # "in" (before the block) | "out" (after) | "at"
    name: str
    line: int                     # original source line
    col: int                      # original 1-based byte column
    sass_expr: str
    ref_expr: str
    label: str
    block: Optional[int] = None   # for kind == "binder"
    role: Optional[str] = None    # in | out | inout, for kind == "binder"
    # "sass" or "diff" (__trace_diff__): a viewer names the row from it
    block_kind: str = "sass"
    width: Optional[int] = None   # a binder's asserted bits (in_128(x): 128), or None: the build learns it

    def to_subexpr(self) -> Dict[str, Any]:
        """The ``trace@1`` ``subexprs`` row for this point."""
        row: Dict[str, Any] = {
            "id": self.id, "temp": False, "op": self.phase,
            "text": self.label, "line": self.line, "col": self.col,
            "probe": "block" if self.kind == "binder" else "trace",
            "trace_kind": self.kind, "phase": self.phase, "name": self.name,
        }
        if self.block is not None:
            row["block"] = self.block
            row["block_kind"] = self.block_kind
        if self.role is not None:
            row["role"] = self.role
        return row


@dataclass
class TracePlan:
    """Every probe of one translation unit. ``sites`` is keyed by a ``__trace__`` token's byte offset and
    ``block_in``/``block_out`` by block id: both keys survive the two independent rewrites."""

    points: List[TracePoint] = field(default_factory=list)
    block_in: Dict[int, List[TracePoint]] = field(default_factory=dict)
    block_out: Dict[int, List[TracePoint]] = field(default_factory=dict)
    sites: Dict[int, List[TracePoint]] = field(default_factory=dict)
    # when not every block has an else clause, no reference twin can be built (§14)
    blocks_with_ref: List[int] = field(default_factory=list)
    blocks: List[int] = field(default_factory=list)
    # only these need a patched twin: __trace_diff__ blocks are plain CUDA on both sides
    sass_blocks: List[int] = field(default_factory=list)
    # traced blocks whose SASS body holds an EXIT -> that EXIT's source line. A lane that EXITs never runs
    # the block's out-probes, so it fires the block's first in-point more often than its first out-point:
    # the trace reads that from the fired counters as "exited" (blocktrace.exited_lanes), never as a value.
    exits: Dict[int, int] = field(default_factory=dict)
    file: str = "<src>"
    notes: List[str] = field(default_factory=list)

    def probes_in(self, block_id: int, side: str) -> List[str]:
        return [_call(p, side) for p in self.block_in.get(int(block_id), ())]

    def probes_out(self, block_id: int, side: str) -> List[str]:
        return [_call(p, side) for p in self.block_out.get(int(block_id), ())]

    def exprs_at(self, offset: int, side: str) -> List[str]:
        """The probe calls of one ``__trace__`` site as comma-operator expressions: a site may sit where
        only an expression is legal, and the comma operator keeps the written order."""
        return [_expr(p, side) for p in self.sites.get(int(offset), ())]

    @property
    def reference_possible(self) -> bool:
        return bool(self.blocks) and len(self.blocks_with_ref) == len(self.blocks)

    def subexprs(self) -> List[Dict[str, Any]]:
        """The ``subexprs`` list of both trace artifacts, dense in ``id`` from 0."""
        return [p.to_subexpr() for p in sorted(self.points, key=lambda x: x.id)]

    def by_id(self) -> Dict[int, TracePoint]:
        return {p.id: p for p in self.points}


def _expr(point: TracePoint, side: str) -> str:
    expr = point.sass_expr if side == "sass" else point.ref_expr
    return f"{PROBE_FN}({point.id}, {expr})"


def _call(point: TracePoint, side: str) -> str:
    return _expr(point, side) + ";"


def _refuse(code: str, message: str, *, line: Optional[int] = None,
            **detail: Any) -> InlineSassError:
    return InlineSassError(code, message, line=line, detail=detail or None)


def _has_effect(expr: str) -> Optional[str]:
    """The effect operator in ``expr`` (a bare ``=`` counts; comparisons do not), or None."""
    for tok in _EFFECT_TOKENS:
        if tok in expr:
            return tok
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "=":
            before = expr[i - 1] if i else ""
            after = expr[i + 1] if i + 1 < n else ""
            if before not in "=!<>+-*/%&|^" and after != "=":
                return "="
            i += 2 if after == "=" else 1
            continue
        i += 1
    return None


def _sass_body_exits(body: str, first_line: int) -> Optional[int]:
    """The line of the first EXIT in a ``__sass__`` body, of any branch of a conditional in it, or None (also when
    the grammar refuses the body)."""
    from . import conditionals
    try:
        rows, _directives, segments = conditionals.read_body(body, first_line)
        parsed = conditionals.written_rows(rows, segments)
    except InlineSassError:
        return None
    return next((r.line for r in parsed if r.kind == "insn" and r.base_opcode == "EXIT"), None)


def _escape_word(text: str) -> Optional[str]:
    """The first control transfer that leaves ``text``, or None. ``break`` counts only outside the body's
    own loops and switches, and ``continue`` only outside its own loops (a switch does not take one); a
    braceless loop body nests for one statement. A lambda's body is its
    own function, so nothing in it leaves ``text``."""
    i = 0
    n = len(text)
    depth = 0
    paren = 0
    loop_depths: List[Tuple[int, str]] = []    # (brace depth, keyword) a loop or switch owns
    pending_loop: Optional[str] = None         # a loop or switch keyword looking for its body
    lambda_depths: List[int] = []      # brace depths a lambda body owns
    # the paren depth of a ']' that may close a lambda's capture list: a '{' at that depth before a ';' or a
    # closing paren opens its body (an array's initialiser read as one holds no control transfer anyway)
    pending_lambda: Optional[int] = None
    while i < n:
        ch = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if ch == '"':
            k = i
            while k > 0 and (text[k - 1].isalnum() or text[k - 1] == "_"):
                k -= 1
            lp = text.find("(", i + 1)
            if text[k:i] in _RAW_PREFIXES and lp >= 0:
                close = ")" + text[i + 1:lp] + '"'
                j = text.find(close, lp + 1)
                i = n if j < 0 else j + len(close)
                continue
        if ch in "\"'":
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if ch == "]" and not text.startswith("]]", i) and not text[:i].endswith("]"):
            pending_lambda = paren
            i += 1
            continue
        if ch == "{":
            depth += 1
            if pending_lambda == paren:
                lambda_depths.append(depth)
                pending_lambda = None
                i += 1
                continue
            if pending_loop:
                loop_depths.append((depth, pending_loop))
                pending_loop = None
            i += 1
            continue
        if ch == "}":
            while loop_depths and loop_depths[-1][0] >= depth:
                loop_depths.pop()
            while lambda_depths and lambda_depths[-1] >= depth:
                lambda_depths.pop()
            depth -= 1
            i += 1
            continue
        if ch == "(":
            paren += 1
            i += 1
            continue
        if ch == ")":
            paren = max(0, paren - 1)
            if pending_lambda is not None and paren < pending_lambda:
                pending_lambda = None
            i += 1
            continue
        if ch == ";" and pending_lambda == paren:
            pending_lambda = None
        if ch == ";" and pending_loop and paren == 0:
            # a `for (a; b; c)` header's semicolons sit inside the parens and do not end the pending body
            pending_loop = None
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            if lambda_depths:
                i = j
                continue
            if word in _ALWAYS_ESCAPE:
                return word
            if word == "break" and not loop_depths and not pending_loop:
                return word
            if word == "continue" and pending_loop in (None, "switch") \
                    and all(k == "switch" for _d, k in loop_depths):
                return word
            if word in _NESTING_WORDS:
                pending_loop = word
            i = j
            continue
        i += 1
    return None


def _check_alias_stability(plan, file_label, block_id, aliases, rb, text, sc):
    """Prove each alias binder reads the same storage on both sides -> how many it examined. The reference
    probe reads ``(out0[i])`` after the body, so the body must not move anything it indexes with, and two
    aliases must not name one location (two registers on the SASS side). Refuses unless every alias was
    examined: a guard whose checks all sit inside a loop passes for free when the loop does not run."""
    if not aliases or not rb.has_ref:
        return 0
    body = text[rb.else_brace_open + 1:rb.else_brace_close]
    written = _assigned_names(body)
    checked = 0
    for b, line, expr in aliases:
        checked += 1
        names = set(_IDENT_RE.findall(expr)) - _NOT_A_VARIABLE
        # a plain-variable binder is the destination itself; an element write attributes to no name
        if _IDENT_RE.fullmatch(expr.strip() or " "):
            continue
        for name in names:
            if name in written:
                raise _refuse(
                    "trace_expr",
                    f"{file_label}:{line}: binder '{b.name}' of block {block_id} binds '{expr.strip()}', "
                    f"and the reference body assigns '{name}'. The reference probe reads that expression "
                    f"after the body runs, so the two sides would read different storage. Copy '{name}' "
                    "to another variable before the block, or bind a plain variable.",
                    line=line, block=block_id)
    seen: Dict[str, str] = {}
    for b, line, expr in aliases:
        key = "".join(expr.split())
        if key in seen:
            raise _refuse(
                "trace_expr",
                f"{file_label}:{line}: binders '{seen[key]}' and '{b.name}' of block {block_id} both bind "
                f"'{expr.strip()}'. That is two registers on the SASS side and one location on the reference "
                "side, so the two captures cannot describe the same values. Bind different storage.",
                line=line, block=block_id)
        seen[key] = b.name
    if checked != len(aliases) or len(seen) != len(aliases):
        raise _refuse(
            "trace_expr",
            f"{file_label}: the alias-stability guard examined {checked} of {len(aliases)} alias "
            f"binder(s) in block {block_id} — refusing rather than reporting a check that did not run",
            block=block_id)
    return checked


def _assigned_names(text: str) -> set:
    """Identifiers ``text`` writes (``x =``, ``x +=``, ``x++``, ``++x``). Deliberately coarse: it only adds
    refusals, and the message names the fix."""
    out = set()
    i, n = 0, len(text)
    last = None
    while i < n:
        ch = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            last = None
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            last = None
            continue
        if ch in "\"'":
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            last = None
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            # `p->f = 1` writes a member, which an alias binding `p->f` expects
            k = i - 1
            while k >= 0 and text[k] in " \t":
                k -= 1
            member = (k >= 0 and text[k] == ".") or (k >= 1 and text[k - 1:k + 1] == "->")
            last = None if member else text[i:j]
            i = j
            continue
        if text.startswith("++", i) or text.startswith("--", i):
            if last:
                out.add(last)
            k = i + 2
            while k < n and text[k] in " \t":
                k += 1
            m = _IDENT_RE.match(text, k)
            if m:
                out.add(m.group())
            i += 2
            last = None
            continue
        if ch == "=" and last:
            before = text[i - 1] if i else ""
            after = text[i + 1] if i + 1 < n else ""
            # `>>=` assigns, `>=` compares: two characters back tells them apart
            shift = text[i - 2:i] in (">>", "<<")
            if after != "=" and (shift or before not in "=!<>"):
                out.add(last)
            i += 1
            last = None
            continue
        # operator characters of a compound assignment keep the name; an index or call clears it
        if not ch.isspace() and ch not in "+-*/%&|^<>~!":
            last = None
        i += 1
    return out


def _plan_site(plan: TracePlan, sc, text: str, st, file_label: str,
               take, split_top_level) -> None:
    """One ``__trace__(...)`` call: one point per argument, in written order."""
    args_text = text[st.paren_open + 1:st.paren_close]
    s_line, s_col = sc.line_of(st.start), sc.col_of(st.start)
    try:
        args = split_top_level(args_text)
    except ValueError as e:
        raise _refuse(
            "trace_arg",
            f"{file_label}:{s_line}: {TRACE_TOKEN}(...) arguments do not "
            f"parse: {e}", line=s_line) from None
    args = [a.strip() for a in args]
    if len(args) == 1 and not args[0]:
        raise _refuse(
            "trace_arg",
            f"{file_label}:{s_line}: {TRACE_TOKEN}() needs at least one "
            f"expression; write {TRACE_TOKEN}(x) or {TRACE_TOKEN}(x, y, z)",
            line=s_line)
    for a in args:
        if not a:
            raise _refuse(
                "trace_arg",
                f"{file_label}:{s_line}: {TRACE_TOKEN}(...) has an empty "
                "argument (a stray comma)", line=s_line)
        if TRACE_TOKEN in a:
            raise _refuse(
                "trace_arg",
                f"{file_label}:{s_line}: {TRACE_TOKEN} argument '{a}' contains another "
                f"'{TRACE_TOKEN}'. Trace points are not expressions you can nest — write "
                f"them as separate statements: {TRACE_TOKEN}(x); {TRACE_TOKEN}(y);",
                line=s_line)
        bad = _has_effect(a)
        if bad is not None:
            raise _refuse(
                "trace_arg",
                f"{file_label}:{s_line}: {TRACE_TOKEN} argument '{a}' contains '{bad}'. A trace point "
                "reads a value; it must not change one. Move the assignment to its own statement.",
                line=s_line)
        pt = take(kind="trace", phase="at", name=a, line=s_line, col=s_col,
                  sass_expr=f"({a})", ref_expr=f"({a})",
                  label=f"{TRACE_TOKEN} {a}")
        plan.sites.setdefault(int(st.start), []).append(pt)


def _check_block_bodies(rb, text: str, sc, file_label: str, block_id: int) -> Optional[int]:
    """Every body of a traced block runs its out-probes or EXITs, and no ``__trace__`` sits on one side
    only. Returns the line of the SASS body's first EXIT, or None."""
    exit_line = None
    if rb.is_diff:
        # both diff bodies are CUDA, so both can leave early and never run their out-probes
        word = _escape_word(text[rb.brace_open + 1:rb.brace_close])
        if word is not None:
            raise _refuse(
                "trace_ref",
                f"{file_label}:{sc.line_of(rb.brace_open)}: the first body of "
                f"__trace_diff__ block {block_id} contains '{word}', which leaves the body "
                "without running the block's out-probes — the trace would show missing "
                f"values, not a difference. Move the '{word}' out of the block to trace it.",
                line=sc.line_of(rb.brace_open), block=block_id)
    else:
        exit_line = _sass_body_exits(text[rb.brace_open + 1:rb.brace_close], sc.line_of(rb.brace_open))
    if not rb.has_ref:
        return exit_line
    body = text[rb.else_brace_open + 1:rb.else_brace_close]
    word = _escape_word(body)
    if word is not None:
        raise _refuse(
            "trace_ref",
            f"{file_label}:{sc.line_of(rb.else_kw)}: the reference body of block {block_id} "
            f"contains '{word}', which leaves the body without running the block's out-probes — "
            "and a __sass__ body cannot transfer control at all, so the two sides would not be "
            f"the same program shape. Move the '{word}' out of the else body to trace this block.",
            line=sc.line_of(rb.else_kw), block=block_id)
    if TRACE_TOKEN in body:
        raise _refuse(
            "trace_scope",
            f"{file_label}:{sc.line_of(rb.else_kw)}: a '{TRACE_TOKEN}' call inside the reference body of "
            f"block {block_id} exists on the reference side only — the SASS twin compiles that body out, "
            f"so the two traces could never line up. Put the '{TRACE_TOKEN}' call after the block instead.",
            line=sc.line_of(rb.else_kw), block=block_id)
    return exit_line


def _exit_marks(block_id: int, line: int, col: int, has_in: bool, has_out: bool) -> Tuple[list, list]:
    """The in- and out-point rows a block with an EXIT lacks. Its first in-point counts the lanes that
    entered and its first out-point the lanes that came out, so a block that binds no in (or no out) value
    gets a constant probe in that place; both twins fire it, so it compares equal."""
    common = dict(kind="binder", line=line, col=col, sass_expr="1", ref_expr="1",
                  block=block_id, block_kind="sass")
    ins = [] if has_in else [dict(common, phase="in", name="(entered)",
                                  label=f"block {block_id} entered")]
    outs = [] if has_out else [dict(common, phase="out", name="(came out)",
                                    label=f"block {block_id} came out")]
    return ins, outs


def _binder_probes(rb, spec, sc, file_label: str, block_id: int, line: int, col: int):
    """The in- and out-probe rows of a block's binders, and its alias binders ``(binder, line, expr)``. An
    alias's expression is read again by the reference twin, so it must be free of effects and calls."""
    ins: List[Dict[str, Any]] = []
    outs: List[Dict[str, Any]] = []
    alias_exprs: List[Tuple[Any, int, str]] = []
    prefix = f"__is{block_id}_"
    for b in spec.binders:
        if rb.has_ref and not rb.is_diff and b.name == spec.options.cycles:
            # the count exists only in the SASS twin: the reference twin never writes it, and print_cycles's
            # own count is not even declared there, so the two sides have nothing to compare. A diff block's
            # two bodies are both CUDA and both write the variable, so its probe stays
            continue
        if b.offset >= 0:
            b_pos = rb.paren_open + 1 + b.offset
            b_line, b_col = sc.line_of(b_pos), sc.col_of(b_pos)
        else:
            b_line, b_col = line, col
        local = f"{prefix}{b.name}" if b.declared else b.name
        if getattr(b, "array", None) is not None:
            # a probe takes one value, and an array would reach it as its address (docs/INLINE_SASS.md §26)
            source = re.sub(r"\s+", " ", (b.expr or "").strip()) if b.declared else b.name
            source = source if re.fullmatch(r"\w+", source) else f"({source})"
            see = (f"bind the elements you want to see as scalars, like in({b.name}0 = {source}[0])"
                   if b.role != "out" else
                   f"copy the elements you want to see to scalar outs in the body, like out({b.name}0) with "
                   f"MOV ${b.name}0, ${b.name}[0]")
            raise _refuse(
                "trace_expr",
                f"{file_label}:{b_line}: binder '{b.name}' of block {block_id} is an array. A block trace "
                "records one value per binder, and an array would reach it as its address, so the two sides "
                f"could not be compared. Leave this block out of the trace, or {see}.", line=b_line, block=block_id)
        if b.declared and rb.is_diff:
            # an alias works on __sass__ because the marker glue declares the local; nothing declares
            # it for a __trace_diff__ body
            raise _refuse(
                "trace_expr",
                f"{file_label}:{b_line}: binder '{b.name}' of __trace_diff__ block {block_id} "
                f"binds an expression ('{(b.expr or '').strip()}'). Both bodies of a "
                f"__trace_diff__ are plain CUDA and neither declares '{b.name}', so nothing "
                "would compile. Assign it to a variable before the block and bind that name.",
                line=b_line, block=block_id)
        if b.declared:
            if b.expr is None:                    # unreachable after parse_binders
                raise _refuse(
                    "trace_expr",
                    f"{file_label}:{b_line}: binder '{b.name}' of block "
                    f"{block_id} declares a variable with no "
                    "initializer", line=b_line, block=block_id)
            bad = _has_effect(b.expr)
            if bad is not None:
                raise _refuse(
                    "trace_expr",
                    f"{file_label}:{b_line}: binder '{b.name}' of block {block_id} binds the "
                    f"expression '{b.expr.strip()}', which contains '{bad}'. The reference twin "
                    "reads that expression itself to see the same value, so it would run the effect "
                    "a second time. Bind a plain variable instead, or drop this block from the "
                    "trace.", line=b_line, block=block_id)
            call = _CALL_RE.search(b.expr)
            if call is not None:
                raise _refuse(
                    "trace_expr",
                    f"{file_label}:{b_line}: binder '{b.name}' of block {block_id} binds the expression "
                    f"'{b.expr.strip()}', which calls '{call.group().rstrip('( ')}'. The reference twin "
                    "evaluates that expression a SECOND time to read the same value, and no text scan "
                    "can prove a call is free of effects (atomicAdd, clock(), a volatile read and an "
                    "overloaded operator all look alike). Assign it to a variable first and bind that.",
                    line=b_line, block=block_id)
            alias_exprs.append((b, b_line, b.expr))
            ref_expr = f"({b.expr})"
        else:
            ref_expr = b.name
        # a diff block has no generated local: both twins probe the name the user wrote
        common = dict(kind="binder", line=b_line, col=b_col,
                      sass_expr=(ref_expr if rb.is_diff else local),
                      ref_expr=ref_expr,
                      block=block_id, role=b.role, name=b.name,
                      block_kind=rb.kind, width=getattr(b, "width", None))
        what = "diff block" if rb.is_diff else "block"
        if b.role in ("in", "inout"):
            ins.append(dict(common, phase="in", label=f"{b.name} into {what} {block_id}"))
        if b.role in ("out", "inout"):
            outs.append(dict(common, phase="out", label=f"{b.name} out of {what} {block_id}"))
    return ins, outs, alias_exprs


def build_plan(src: bytes, *, file_label: str = "<src>",
               counter_base: int = 0, first_id: int = 0,
               blocks: Optional[Sequence[int]] = None,
               marks: bool = True,
               skip_spans: Sequence[Tuple[int, int]] = ()) -> TracePlan:
    """Name every probe a block-scoped trace of ``src`` fires. ``counter_base`` must match the rewriters'
    (it decides block ids); ``first_id`` offsets sub_ids so several units can share one buffer.

    ``blocks`` and ``marks=False`` narrow the plan because fewer probes schedule better: a patched kernel
    shares six scoreboard indices. ``skip_spans`` (byte ranges, another kernel's body) drop the
    ``__trace__`` calls inside them, which the traced kernel never reaches. Ids stay dense whatever the
    selection."""
    from . import rewrite as _rw

    src = bytes(src)
    plan = TracePlan(file=file_label)
    text, sc, raw_blocks, sites = _rw.scan_as_built(src.decode("latin-1"), file_label)

    next_id = int(first_id)

    def take(**kw: Any) -> TracePoint:
        nonlocal next_id
        p = TracePoint(id=next_id, **kw)
        next_id += 1
        plan.points.append(p)
        return p

    from .syntax import parse_binders, split_top_level

    # source order, so a points table sorted by id reads in the file's order
    block_index = {id(rb): i for i, rb in enumerate(raw_blocks)}
    walk = sorted([(rb.start, "block", rb) for rb in raw_blocks] + [(st.start, "site", st) for st in sites])

    want = None if blocks is None else {int(b) for b in blocks}
    for _off, what, node in walk:
        if what == "site":
            if marks and not any(lo < node.start < hi for lo, hi in skip_spans):
                _plan_site(plan, sc, text, node, file_label, take, split_top_level)
            continue
        rb = node
        idx = block_index[id(rb)]
        block_id = int(counter_base) + idx
        if TRACE_TOKEN in text[rb.brace_open + 1:rb.brace_close]:
            # checked before the selection filter: it is wrong whether or not this run traces the block
            raise _refuse(
                "trace_scope",
                f"{file_label}:{sc.line_of(rb.start)}: a '{TRACE_TOKEN}' "
                + (f"call inside the first body of __trace_diff__ block "
                   f"{block_id} exists on that side only — the other side is the "
                   "else body, so the two traces could never line up. Bind the "
                   "value with an out(...) binder, or put the call after the block."
                   if rb.is_diff else
                   f"call inside the SASS body of block {block_id} is not a trace "
                   "point — the body holds machine instructions, not CUDA. Bind the "
                   "value with an out(...) binder, or put the call after the block."),
                line=sc.line_of(rb.start), block=block_id)
        if not rb.is_diff:
            plan.sass_blocks.append(block_id)
        plan.blocks.append(block_id)
        if rb.has_ref:
            plan.blocks_with_ref.append(block_id)
        if want is not None and block_id not in want:
            # still recorded: the reference twin is all-or-nothing over the file
            continue
        line = sc.line_of(rb.start)
        col = sc.col_of(rb.start)
        spec = parse_binders(text[rb.paren_open + 1:rb.paren_close], line=line, col=col)
        exit_line = _check_block_bodies(rb, text, sc, file_label, block_id)
        ins, outs, alias_exprs = _binder_probes(rb, spec, sc, file_label, block_id, line, col)
        if exit_line is not None:
            plan.exits[block_id] = exit_line
            more_in, more_out = _exit_marks(block_id, line, col, bool(ins), bool(outs))
            ins, outs = more_in + ins, outs + more_out
        n_alias = _check_alias_stability(plan, file_label, block_id, alias_exprs, rb, text, sc)
        if alias_exprs and rb.has_ref and not n_alias:
            raise _refuse(
                "trace_expr",
                f"{file_label}: block {block_id} has {len(alias_exprs)} alias "
                "binder(s) that the stability guard did not examine",
                block=block_id)
        # ids follow execution order: every in-probe before the block, every out-probe after
        for row in ins:
            plan.block_in.setdefault(block_id, []).append(take(**row))
        for row in outs:
            plan.block_out.setdefault(block_id, []).append(take(**row))

    if want is not None and want - set(plan.blocks):
        # a misspelt id must not trace only the marks and read as "the SASS matches its reference"
        raise _refuse(
            "trace_block",
            f"{file_label}: 'blocks' names block id(s) {sorted(want - set(plan.blocks))} that this "
            f"file does not have; its blocks are {sorted(plan.blocks) or 'none'} (0-based, in "
            "source order)", blocks=sorted(plan.blocks),
            unknown=sorted(want - set(plan.blocks)))
    if not plan.points:
        plan.notes.append(
            f"{file_label}: no trace point — the file has no __sass__ or "
            f"__trace_diff__ block binder and no {TRACE_TOKEN} call")
    return plan
