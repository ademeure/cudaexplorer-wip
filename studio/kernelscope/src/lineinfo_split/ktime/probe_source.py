"""Probe capture's source half: ``transform`` turns each ``__mark__("name");`` in the target
kernel, or in a ``__device__`` helper it may call, into an event store (runtime/ktp_probe.cuh)
and gives the kernel a buffer parameter and an entry/exit prologue. ptxas then allocates
registers, at the cost of a recompiled, perturbed build. Edits keep the file's lines, and the
build pre-includes the runtime header (``-include``), so a message names and quotes the user's
own line. A ``__sass__`` block is kept as written, and ``probe.compile_probe`` patches it with
inline SASS; a block row the probe build cannot keep (``_REFUSED_ROWS``) refuses by name (D16).
"""
from __future__ import annotations

import dataclasses
import re
from typing import List, Optional, Tuple, Union

from ..inline_sass.conditionals import has_word, read_body
from ..inline_sass.errors import InlineSassError
from ..inline_sass.rewrite import (diff_body_text, mark_blank, plain_scope_spans, scan_as_built, Scanner,
                                   splice_spans)
from ..inline_sass.sass_defines import reads_defines
from ..inline_sass.syntax import DIRECTIVE_KINDS, EXIT_OPCODES, parse_body, strip_comments
from .model import KtimeError

CODE = "ktime_probe_source"
# The most mark sites one kernel may hold (an event's tag is 8 bits: id + 1).
MAX_SITES = 250
# The first mark id (0 is the kernel's entry, 1 its exit).
FIRST_ID = 2
HEADER = "ktp_probe.cuh"
PARAM = "unsigned long long* __ktp_buf"
# A mark outside the kernel body: it finds its slice through the buffer the prologue published.
HELPER_EVENT = "ktp_mark({ident});"
PROLOGUE = " KtpCtx __ktp_c(__ktp_buf); KtpScope __ktp_scope(&__ktp_c);"

_QUALIFIER_CALLS = frozenset(("noexcept", "__launch_bounds__", "__attribute__",
                              "__maxnreg__", "requires", "__cluster_dims__",
                              "__nv_pure__", "__declspec", "alignas"))

# The kinds of __sass__ block row a probe build cannot keep, each with the reason a refusal gives
# (D16). Every other row stays as written for inline SASS to patch, under the patcher's own checks.
_REFUSED_ROWS = {
    "directive": ("the row emits no instruction, and the probe mode records __mark__ statements, "
                  "not such rows, so the probe would drop it"),
    "word": ("a raw word's 128 bits fix its registers and control bits, and the probe mode builds "
             "the kernel again with a register allocation and a schedule of its own, which those "
             "bits do not follow"),
    "exit": ("a thread that runs it ends without the exit event the probe records at the kernel's "
             "return, so the capture would not see when it ended"),
    "define": ("the probe build does not pass inline SASS the values a plan gives a block's "
               "defines, so inline SASS could not read the row"),
}


@dataclasses.dataclass
class ProbeSource:
    """The transformed source and what its events mean."""
    text: str
    sites: List[dict]  # [{"id", "name", "line", "function"}] in source order
    kernel: str
    lines: int  # the source line count (the transform adds none)
    blocks: int = 0  # the __sass__ blocks the text keeps as written, for compile_probe to patch


@dataclasses.dataclass
class _Region:
    header: str  # the code before the body's '{', comments out
    name: Optional[str]
    kernel: bool
    open: int  # offset of '{'
    close: int  # offset of the matching '}'
    params: Optional[Tuple[int, int]]  # offsets just inside the '(' and at the ')'
    opaque: str = ""  # "type" | "initializer" | "": what a non-function block is
    scope: Tuple[str, ...] = ()  # enclosing namespace / extern blocks, outermost first
    templ: bool = False  # a template declaration


def _refuse(message: str, **detail) -> KtimeError:
    return KtimeError(CODE, message, detail or None)


def _code_header(sc: Scanner, a: int, b: int) -> str:
    """The code between ``a`` and ``b``, comments and preprocessor lines removed, literals kept,
    whitespace collapsed."""
    out, i = [], a
    while i < b:
        t = sc.t
        if t.startswith("//", i):
            i = sc._skip_line_comment(i)
        elif t.startswith("/*", i):
            i = sc._skip_block_comment(i)
        elif t[i] == "#" and sc._at_line_start(i):
            i = sc._skip_preproc(i)
        elif t[i] in "\"'":
            j = sc._skip_literal(i)
            out.append(t[i:j])
            i = j
        else:
            out.append(t[i])
            i += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _last_paren_group(sc: Scanner, a: int, b: int) -> Optional[Tuple[int, int, int]]:
    """``(name_end, open, close)`` of the parameter list inside ``[a, b)``: the rightmost
    top-level ``(...)`` after an identifier (or a template's ``>``) that is no trailing
    qualifier (``noexcept``, ``__launch_bounds__``). None when there is none."""
    t = sc.t
    groups, i, depth, start = [], a, 0, -1
    while i < b:
        if t.startswith("//", i):
            i = sc._skip_line_comment(i)
            continue
        if t.startswith("/*", i):
            i = sc._skip_block_comment(i)
            continue
        if t[i] in "\"'":
            i = sc._skip_literal(i)
            continue
        if t[i] == "(":
            if depth == 0:
                start = i
            depth += 1
        elif t[i] == ")":
            depth -= 1
            if depth == 0 and start >= 0:
                groups.append((start, i))
        i += 1
    for o, c in reversed(groups):
        j = o - 1
        while True:  # blanks and block comments between name and '('
            while j >= a and t[j] in " \t\r\n":
                j -= 1
            if j > a and t[j] == "/" and t[j - 1] == "*":
                st = t.rfind("/*", a, j - 1)
                if st >= 0:
                    j = st - 1
                    continue
            break
        if j < a:
            continue
        if t[j] == ">" or t[j].isalnum() or t[j] == "_":
            k = j
            if t[j] != ">":
                while k - 1 >= a and (t[k - 1].isalnum() or t[k - 1] == "_"):
                    k -= 1
                if t[k:j + 1] in _QUALIFIER_CALLS:
                    continue
            return j + 1, o, c
    return None


def _skip_text(text: str, i: int) -> int:
    """The index past a literal or comment starting at ``i`` (``i`` when none does)."""
    n = len(text)
    if text.startswith("//", i):
        j = text.find("\n", i)
        return n if j < 0 else j + 1
    if text.startswith("/*", i):
        j = text.find("*/", i + 2)
        return n if j < 0 else j + 2
    if text[i] in "\"'":
        q, j = text[i], i + 1
        while j < n and text[j] != q:
            j += 2 if text[j] == "\\" else 1
        return min(n, j + 1)
    return i


def _head_prefix(header: str) -> str:
    """A declarator's text before its first top-level ``(``: what holds a name, a type, an
    ``operator`` or an initializer's ``=``."""
    depth, i, n = 0, 0, len(header)
    while i < n:
        j = _skip_text(header, i)
        if j != i:
            i = j
            continue
        c = header[i]
        if c == "(" and depth == 0:
            return header[:i]
        depth += c in "([{"
        depth -= c in ")]}" and depth > 0
        i += 1
    return header


def _drop_template_header(prefix: str) -> str:
    """``prefix`` without a leading ``template<...>`` (angle brackets nest)."""
    m = re.match(r"\s*template\s*<", prefix)
    if not m:
        return prefix
    depth, i = 1, m.end()
    while i < len(prefix) and depth:
        j = _skip_text(prefix, i)
        if j != i:
            i = j
            continue
        depth += prefix[i] == "<"
        depth -= prefix[i] == ">"
        i += 1
    return prefix[i:]


def _is_initializer(header: str) -> bool:
    """A braced block initializing a variable (``int t[] = {...}``): an ``=`` in the
    declarator before its parameters (not a default argument; ``operator=`` is a function)."""
    prefix = _drop_template_header(_head_prefix(header))
    if "operator" in prefix:
        return False
    return bool(re.search(r"(?<![=!<>+\-*/%&|^])=(?!=)", prefix))


def _func_name(text: str) -> Optional[str]:
    """The function's own name at the end of its declarator, after a trailing template argument
    list (``k<int>`` is ``k``)."""
    text = text.rstrip()
    if text.endswith(">"):
        depth, i, par = 0, len(text) - 1, 0
        while i >= 0:
            c = text[i]
            par += c == ")"
            par -= c == "(" and par > 0
            if not par:  # a comparison inside parentheses is no bracket
                depth += c == ">"
                depth -= c == "<"
                if depth == 0:
                    break
            i -= 1
        if i < 0:
            return None
        text = text[:i].rstrip()
    m = re.search(r"([A-Za-z_]\w*)$", text)
    return m.group(1) if m else None


def _regions(sc: Scanner) -> Tuple[List[_Region], List[dict]]:
    """``(regions, prototypes)``: every top-level function body (namespace and extern "C"
    included) and other braced block in source order, and every bodiless ``__global__``
    declaration ({"name", "line"})."""
    t, n = sc.t, sc.n
    out: List[_Region] = []
    protos: List[dict] = []
    decl = 0
    ns_stack: List[str] = []  # transparent blocks open (their headers)
    pdepth = 0  # parentheses open: a brace there is an expression's
    i = 0
    while i < n:
        c = t[i]
        if t.startswith("//", i):
            i = sc._skip_line_comment(i)
        elif t.startswith("/*", i):
            i = sc._skip_block_comment(i)
        elif c in "\"'":
            i = sc._skip_literal(i)
        elif c == "#" and sc._at_line_start(i):
            i = sc._skip_preproc(i)
            decl = i
        elif c == "(":
            pdepth += 1
            i += 1
        elif c == ")":
            pdepth = max(0, pdepth - 1)
            i += 1
        elif c == "{" and pdepth:
            i = sc._match_bracket(i, "{", "}", literals=True) + 1  # a lambda body, a braced default
        elif c == ";":
            pdepth = 0  # a declaration ends: parentheses cannot span it
            header = _code_header(sc, decl, i)
            if re.search(r"\b__global__\b", header) and "(" in header:
                grp = _last_paren_group(sc, decl, i)
                if grp is not None:
                    nm = _func_name(_code_header(sc, decl, grp[0]))
                    if nm:
                        protos.append({"name": nm, "scope": tuple(ns_stack),
                                       "templ": header.startswith("template"),
                                       "line": _line_of(sc, decl + (len(t[decl:i]) - len(t[decl:i].lstrip())))})
            decl = i + 1
            i += 1
        elif c == "}":
            if ns_stack:
                ns_stack.pop()
            decl = i + 1
            i += 1
        elif c == "{":
            header = _code_header(sc, decl, i)
            close = sc._match_bracket(i, "{", "}", literals=True)
            stripped = _drop_template_header(header).lstrip()
            if re.match(r'^(inline\s+)?namespace\b', stripped) \
                    or re.match(r'^extern\s*"[^"]*"\s*$', stripped):
                ns_stack.append(re.sub(r"\s+", " ", stripped))
                decl = i + 1
                i += 1
                continue
            if re.match(r"^(typedef\s+)?(struct|class|union|enum)\b", stripped) \
                    and "(" not in _ATTRS.sub("", stripped).split("{")[0].split(":")[0]:
                out.append(_Region(header, None, False, i, close, None, "type"))
            elif _is_initializer(header):
                out.append(_Region(header, None, False, i, close, None, "initializer"))
            else:
                grp = _last_paren_group(sc, decl, i)
                name = None
                params = None
                if grp is not None:
                    name_end, o, cl = grp
                    name = _func_name(_code_header(sc, decl, name_end))
                    params = (o + 1, cl)
                kernel = bool(re.search(r"\b__global__\b", header))
                out.append(_Region(header, name, kernel, i, close, params,
                                   scope=tuple(ns_stack),
                                   templ=header.startswith("template")))
            decl = close + 1
            i = close + 1
        else:
            i += 1
    return out, protos


# Attributes a type's header may hold before its name (``struct __align__(16) V``).
_ATTRS = re.compile(r"\b(?:__align__|alignas|__attribute__|__declspec)\s*\((?:[^()]|\([^()]*\))*\)")


def _type_name(header: str) -> Optional[str]:
    """The name a type's header declares (``struct Stage`` is ``Stage``), or None."""
    m = re.search(r"\b(?:struct|class|union)\s+([A-Za-z_]\w*)",
                  _ATTRS.sub("", _drop_template_header(header)))
    return m.group(1) if m else None


def _has_default(params: str) -> bool:
    """Does a parameter list hold a default argument (a top-level ``=``, not a comparison or
    compound assignment)? Angle brackets do not nest (``<`` may compare)."""
    depth, i, n = 0, 0, len(params)
    while i < n:
        j = _skip_text(params, i)
        if j != i:
            i = j
            continue
        c = params[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        elif c == "=" and depth == 0:
            prev = params[i - 1] if i else ""
            nxt = params[i + 1] if i + 1 < n else ""
            if prev not in "=!<>+-*/%&|^" and nxt != "=":
                return True
        i += 1
    return False


def _line_of(sc: Scanner, pos: int) -> int:
    return sc.line_of(pos)


def _refused_row(sc: Scanner, block) -> Optional[Tuple[int, str, str]]:
    """``(line, what the row is, its _REFUSED_ROWS kind)`` of the first row of a ``__sass__`` block,
    in any preprocessor branch, that the probe build cannot keep, or None. The rows are read as
    inline SASS reads them (rewrite._body_rows): directive lines apart, each row decoded as UTF-8
    and parsed alone. Raises the InlineSassError of a directive line inline SASS cannot read."""
    body = sc.t[block.brace_open + 1:block.brace_close]
    rows, _directives, _segments = read_body(body, _line_of(sc, block.brace_open))
    decoded = [(line, text.encode("latin-1").decode("utf-8", "replace")) for line, text in rows]
    for line, code in strip_comments(decoded):
        if reads_defines([code]):
            name = re.search(r"#([A-Za-z_]\w*)", code).group(1)
            return line, f"a row that reads #{name}", "define"
        if has_word([(line, code)]):        # before the parse: a pasted word's first row fails it
            return line, "a .word row", "word"
        try:
            parsed = parse_body([(line, code)], whole=False)
        except InlineSassError:
            continue        # the patcher refuses the row in its own words where its branch is built
        for r in parsed:
            if r.kind in DIRECTIVE_KINDS:
                return line, f"a .{r.kind} row", "directive"
            if r.kind == "insn" and r.base_opcode in EXIT_OPCODES:
                return line, "an EXIT row", "exit"
    return None


def transform(source: Union[str, bytes], *, function: str,
              file_label: str = "<src>") -> ProbeSource:
    """The probe build's source of kernel ``function``; refuses what it cannot instrument."""
    raw = source if isinstance(source, bytes) else source.encode("utf-8")
    try:
        # the scanner's own 1:1 decoding; a __ref__ block is the kernel's own branch, as its build compiles
        text, sc, blocks, traces = scan_as_built(raw.decode("latin-1"), file_label)
    except Exception as e:  # InlineSassError: a refusal by name
        raise _refuse(f"{file_label}: {e}") from None
    if sc.source_blocks:
        # a __clk__ is the plain scope it times
        text = splice_spans(text, plain_scope_spans(sc, text)).decode("latin-1")
        sc = Scanner(text, file_label)
        blocks, traces = sc.scan()
    if any(b.is_diff for b in blocks):
        # a __trace_diff__ block is plain CUDA: its first body, as a build ships it (lines and
        # columns kept, the header and else blanked)
        text = splice_spans(text, [(b.start, b.region_end, diff_body_text(sc, text, b, None, i, "sass"))
                                   for i, b in enumerate(blocks) if b.is_diff]).decode("latin-1")
        sc = Scanner(text, file_label)
        blocks, traces = sc.scan()
    if traces:
        raise _refuse(f"{file_label}: the source holds a __trace__ call: the probe mode "
                      f"recompiles the source with real stores and does not build one. Use "
                      f"the SASS-level capture, or time a build without it", function=function)
    for b in blocks:
        # Every block in the file, another kernel's too, though the patch scoped to this kernel
        # leaves those as marker loops the probe never launches: which blocks reach this kernel
        # depends on which helpers it calls, and the text does not say.
        try:
            bad = _refused_row(sc, b)
        except InlineSassError as e:                   # its text names the line
            raise _refuse(f"{file_label}: {e}", function=function, line=e.line,
                          inline_sass_code=e.code) from None
        if bad is not None:
            line, what, kind = bad
            raise _refuse(f"{file_label}: line {line} holds {what} in a __sass__ block: "
                          f"{_REFUSED_ROWS[kind]}. Use the SASS-level capture, or time a build "
                          f"without the row", function=function, line=line, row=kind)
    try:
        regions, protos = _regions(sc)
    except InlineSassError as e:
        # the scan reads source text, and each branch of an #if may open its own brace, so a balance
        # the compiler sees after preprocessing can be unbalanced here
        raise _refuse(f"{file_label}: the probe mode cannot find the kernel in the source text: {e}, "
                      "which usually means a preprocessor #if whose branches open a brace each. "
                      "Use the SASS-level capture (omit capture_mode), or balance the braces in every "
                      "#if branch", function=function) from None
    same = [r for r in regions if r.kernel and r.name == function]
    if len(same) > 1:
        where = "; ".join(f"line {_line_of(sc, r.open)}: {_code_header(sc, 0, r.open)[-100:]}"
                          for r in same[:6])
        raise _refuse(f"{file_label}: {len(same)} __global__ definitions are named "
                      f"'{function}' (overloads, or one per namespace): the probe mode "
                      f"cannot tell which one the symbol is. {where}. Fix: give the one "
                      f"to time a unique name", function=function,
                      lines=[_line_of(sc, r.open) for r in same])
    target = same[0] if same else None
    declared = [p for p in protos if p["name"] == function and target is not None
                and p["scope"] == target.scope and p["templ"] == target.templ]
    if declared:
        raise _refuse(f"{file_label}: '{function}' is declared without a body at line "
                      f"{declared[0]['line']}: the probe mode adds a parameter to the "
                      f"definition, and a prototype with the old parameter list would "
                      f"not match it. Fix: remove the prototype (or define the kernel "
                      f"before it is declared)", function=function,
                      lines=[p["line"] for p in declared])
    if target is None:
        kernels = sorted({r.name for r in regions if r.kernel and r.name})
        raise _refuse(f"{file_label}: no __global__ function named '{function}' "
                      f"to put the probe in (kernels here: "
                      f"{', '.join(kernels) or 'none found'}). The probe mode "
                      f"takes the kernel's source name", function=function,
                      kernels=kernels)
    if target.params is None:
        raise _refuse(f"{file_label}: could not read the parameter list of "
                      f"'{function}' (line {_line_of(sc, target.open)})",
                      function=function)
    edits: List[Tuple[int, int, str]] = []
    sites: List[dict] = []
    for rm in sc.marks:
        owner = next((r for r in regions if r.open < rm.start < r.close), None)
        line = _line_of(sc, rm.start)
        name = rm.name
        if owner is not None and owner.kernel and owner is not target:
            # Another kernel: blanked, as a plain build blanks it.
            edits.append((rm.start, rm.paren_close + 1,
                          mark_blank(text, rm)))
            continue
        if owner is None or owner.opaque == "initializer":
            where = "an initializer" if owner is not None else "no function body"
            raise _refuse(
                f"{file_label}: __mark__(\"{name}\") at line {line} is in {where}: "
                f"a probe mark is a statement in a function body (the kernel "
                f"'{function}', a lambda in it, or a __device__ function it calls). "
                f"Move the mark into one, or time it with the SASS-level capture",
                function=function, mark=name, line=line)
        if len(sites) >= MAX_SITES:
            raise _refuse(f"{file_label}: more than {MAX_SITES} __mark__ "
                          f"sites for '{function}' (line {line}): an event "
                          f"holds its mark's id in 8 bits. Keep the marks "
                          f"that answer the question", function=function,
                          sites=len(sc.marks))
        ident = FIRST_ID + len(sites)
        # A mark in a helper (or a member function of a type) records through the buffer
        # the kernel's prologue published; in host code it compiles to nothing.
        sites.append({"id": ident, "name": name, "line": line,
                      "function": function if owner is target else
                      _type_name(owner.header) if owner.opaque == "type" else owner.name})
        edits.append((rm.start, rm.semi + 1,
                      f"ktp_event(__ktp_c, {ident});" if owner is target
                      else HELPER_EVENT.format(ident=ident)))
    o, c = target.params
    inner = text[o:c]
    if inner.strip() in ("", "void"):
        edits.append((o, c, PARAM))
    elif _has_default(inner):
        # A parameter after one with a default argument needs a default too.
        edits.append((c, c, ", " + PARAM + " = nullptr"))
    else:
        edits.append((c, c, ", " + PARAM))
    edits.append((target.open + 1, target.open + 1, PROLOGUE))
    # Back to front: no edit moves an earlier one.
    out = text
    for a, b, new in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        out = out[:a] + new + out[b:]
    return ProbeSource(text=out, sites=sites, kernel=function, lines=text.count("\n"),
                       blocks=len(blocks))
