"""Forced-unroll source transform, the "unroll" build option."""
# The option lives in the launch and build record (docs/LAUNCH_SETTINGS.md) and the serve
# applies it on every compile; the user's source is never touched (``orig_source`` keeps it).
# ``none_*`` forces ``#pragma unroll 1``, ``full_*`` a bare ``#pragma unroll``; ``*_all``
# overrides a loop's own pragma, ``*_soft`` respects it.
# The line count is preserved by construction, so -lineinfo and split line maps stay valid;
# only offsets on edited lines shift, and :func:`to_user_offset` maps them back. An existing
# pragma line is rewritten in place (original kept in a trailing comment, ``*_all`` only); a bare
# device loop gets ``_Pragma(...)`` spliced before its token (nvcc honours it before for, while,
# do). Loops come from the splitter's clang parse of device functions; what the parse cannot see
# is noted, never guessed. :func:`undo_unroll1` reverses only the retired ``ks-unroll1`` markers.
from __future__ import annotations

import bisect
import os
import re
from typing import List, Optional, Tuple

from . import clang_setup, cuda_shim
from .entries import _qualified_name
from .splitter import safe_kind, is_device_fn, is_global_fn

#: keep in sync with serve/launch_spec.UNROLL_MODES (import-light; a test pins them equal)
UNROLL_MODES = ("none_all", "none_soft", "full_all", "full_soft")

#: inline forms before a bare loop token, unmarked (the build record holds the state)
INLINE = b'_Pragma("unroll 1") '
INLINE_FULL = b'_Pragma("unroll") '
_TARGET_ARG = {"none": b"1", "full": b""}
_TARGET_INLINE = {"none": INLINE, "full": INLINE_FULL}
_LOOP_TOKENS = (b"for", b"while", b"do")

# retired markers undo_unroll1 strips (a one-time migration)
MARK_INLINE = b'_Pragma("unroll 1") /*ks-unroll1*/ '
_REWRITTEN_RE = re.compile(
    rb"^(\s*)#pragma unroll 1  // ks-unroll1: was (.*?)\r?$")

_PRAGMA_RE = re.compile(rb"^(\s*)#\s*pragma\s+unroll\b[ \t]*(.*?)[ \t\r]*$")
# blank or comment-only lines between a pragma and its loop are transparent (multi-line block
# comments are not detected; an injected inline pragma wins anyway)
_BLANKISH_RE = re.compile(rb"^\s*((/\*.*?\*/)\s*)*(//.*)?\r?$")

_FN_KINDS = ("FUNCTION_DECL", "FUNCTION_TEMPLATE", "CXX_METHOD", "CONSTRUCTOR", "DESTRUCTOR",
             "CONVERSION_FUNCTION")
_LOOP_KINDS = ("FOR_STMT", "CXX_FOR_RANGE_STMT", "WHILE_STMT", "DO_STMT")


def _loop_token(b: bytes, off: int):
    """The loop keyword at byte offset ``off``, or None for a macro-shaped one."""
    for t in _LOOP_TOKENS:
        if b[off:off + len(t)] != t:
            continue
        nxt = b[off + len(t):off + len(t) + 1]
        if not nxt or not (nxt.isalnum() or nxt == b"_"):
            return t
    return None


def _device_loop_offsets(src: str, path: str, arch: int = 890,
                         parse_mode: str = "auto"
                         ) -> Tuple[List[int], List[str]]:
    offs, notes = _device_loops_by_file({path: src}, path, arch, parse_mode)
    return offs[path], notes


def _adjacent_pragma_line(lines_upto, li: int):
    """Index of the ``#pragma unroll`` line governing ``li`` across blank/comment lines, else None."""
    j = li - 1
    while j >= 0 and _BLANKISH_RE.match(lines_upto[j]):
        j -= 1
    if j >= 0 and _PRAGMA_RE.match(lines_upto[j]):
        return j
    return None


def _char_pos(b: bytes, off: int) -> int:
    return len(b[:off].decode("utf-8", "replace"))


def _char_positions(b: bytes, offs) -> dict:
    """``{byte offset: character offset}`` for each of ``offs``, in one pass over ``b``."""
    out, at, n = {}, 0, 0
    for o in sorted(set(offs)):
        n += len(b[at:o].decode("utf-8", "replace"))
        out[o], at = n, o
    return out


#: the virtual directory a multi-file parse mounts the posted (unsaved) tree under
_TU_VDIR = "/__ks_unroll_tu__"


def _device_loops_by_file(files: dict, main_rel: str, arch: int = 890,
                          parse_mode: str = "auto", defines=None):
    """Byte offsets of every device loop per posted file from one TU parse (an included body
    file only parses in its includer's context). ``defines`` reach the parse so the branch nvcc
    compiles is the one unrolled."""
    unit = _parse_unit(files, main_rel, arch, parse_mode, defines)
    return {rel: [off for off, _ in v] for rel, v in unit["loops"].items()}, unit["notes"]


def _parse_unit(files: dict, main_rel: str, arch: int = 890, parse_mode: str = "auto",
                defines=None, include_dirs=None) -> dict:
    """One TU parse -> ``{loops, functions, read, skipped, notes}``: per posted file its device
    loops as sorted ``(byte offset, function index)``, the index into ``functions`` naming the
    innermost definition around the loop; every function definition of a posted file; the
    posted files the unit read; and per file the line ranges its preprocessor skipped.
    ``include_dirs`` are the tree's own -I dirs, relative to its root."""
    import clang.cindex as C
    mode = clang_setup.resolve_parse_mode(parse_mode)
    index = clang_setup.get_index()
    args = (clang_setup.cuda_clang_args(arch, defines=defines) if mode == "cuda"
            else cuda_shim.clang_args(None, arch, defines=defines))
    for d in include_dirs or ():
        # only a clean path under the tree (the build refuses any other before it compiles)
        if (isinstance(d, str) and d and not d.startswith(("/", "\\"))
                and ".." not in d.replace("\\", "/").split("/")):
            args += ["-I", _TU_VDIR if d == "." else _TU_VDIR + "/" + d.replace("\\", "/")]
    args += ["-I", _TU_VDIR]
    vpath = {rel: _TU_VDIR + "/" + rel.replace("\\", "/") for rel in files}
    by_path = {os.path.normpath(v): k for k, v in vpath.items()}
    unsaved = [(vpath[rel], text) for rel, text in files.items()]
    tu, stand_ins = clang_setup.parse_with_missing_header_stand_ins(
        index, vpath[main_rel], args, unsaved,
        C.TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD)
    notes: List[str] = []
    if stand_ins:
        notes.append(clang_setup.missing_header_note(stand_ins))
    n_err = sum(1 for d in tu.diagnostics
                if d.severity >= C.Diagnostic.Error)
    if n_err:
        notes.append("%d parse error(s) — loops inside unparsed regions are "
                     "left untouched" % n_err)
    def rel_of(loc):
        try:
            return by_path.get(os.path.normpath(loc.file.name)) if loc.file else None
        except Exception:
            return None
    functions: List[dict] = []
    owner: dict = {}                       # (rel, loop offset) -> function index, innermost wins
    # a loop a macro writes: its raw location, unique per expansion -> function index, innermost
    in_macro: dict = {}
    for cur in tu.cursor.walk_preorder():
        if safe_kind(cur) not in _FN_KINDS or not cur.is_definition():
            continue
        try:
            device = is_device_fn(cur)
        except Exception:
            continue
        fi, calls = None, set()
        rel = rel_of(cur.extent.start)
        if rel is not None:
            fi = len(functions)
            functions.append(_function_row(cur, rel, device))
            functions[fi]["calls"] = calls
        if not device:
            continue
        for node in cur.walk_preorder():
            kind = safe_kind(node)
            if kind == "CALL_EXPR" and fi is not None:
                callee = _callee_key(node, rel_of)
                if callee is not None:
                    calls.add(callee)
            if kind not in _LOOP_KINDS:
                continue
            loc = node.extent.start
            lrel = rel_of(loc)
            if lrel is None:
                continue
            raw = getattr(loc, "int_data", 0)
            # a statement macro's `do { ... } while (0)` is no loop to set
            in_mac = raw if raw >= 1 << 31 and not (kind == "DO_STMT" and _while_false(node)) else None
            # preorder rows an outer definition first, so a nested one has the larger index
            for table, key in ((owner, (lrel, loc.offset)), (in_macro, in_mac)):
                if key is not None and (key not in table or (fi is not None and (
                        table[key] is None or fi > table[key]))):
                    table[key] = fi
    for fi in in_macro.values():
        if fi is not None:
            functions[fi]["macro_loops"] = functions[fi].get("macro_loops", 0) + 1
    loops: dict = {rel: [] for rel in files}
    for (rel, off), fi in owner.items():
        loops[rel].append((off, fi))
    read = {main_rel}
    for inc in tu.get_includes():
        try:
            r = by_path.get(os.path.normpath(inc.include.name))
        except Exception:
            r = None
        if r is not None:
            read.add(r)
    return {"loops": {rel: sorted(v, key=lambda t: t[0]) for rel, v in loops.items()},
            "functions": functions, "read": read,
            "skipped": _skipped_lines(tu, by_path), "notes": notes}


def _callee_key(call, rel_of):
    """A call's callee as ``(file, offset of its name)`` in a posted file, else None (a call
    through a pointer, or into a header the tree does not hold)."""
    try:
        ref = call.referenced
        if ref is None:
            return None
        ref = ref.get_definition() or ref
        rel = rel_of(ref.location)
        return (rel, ref.location.offset) if rel is not None else None
    except Exception:
        return None


def _function_row(cur, rel: str, device: bool) -> dict:
    """What a directive binds to: the definition's file, its first line, the line its body opens
    on, its last line, its names, and whether it is device code."""
    body = next((ch for ch in cur.get_children() if safe_kind(ch) == "COMPOUND_STMT"), None)
    try:
        mangled = cur.mangled_name or None
    except Exception:
        mangled = None
    start = cur.extent.start
    # `extern "C"` with no braces belongs to the one definition it carries, which may start a line
    # below it; the definition's own extent leaves it out
    lp = cur.lexical_parent
    while (lp is not None and safe_kind(lp) == "LINKAGE_SPEC"
           and lp.extent.end.offset == cur.extent.end.offset):
        start = lp.extent.start
        lp = lp.lexical_parent
    opens = body.extent.start if body is not None else cur.extent.end
    return {"file": rel, "line": start.line, "offset": start.offset,
            "body_line": opens.line, "body_offset": opens.offset,
            # a macro's location names no reading, so take the first that is the file's own
            "reading": next((r for r in map(_reading, (opens, cur.extent.end, start, cur.location))
                             if r is not None), None),
            "end_line": cur.extent.end.line, "name": cur.spelling, "mangled": mangled,
            "qualified": _qualified_name(cur), "device": device,
            "kernel": device and is_global_fn(cur), "key": (rel, cur.location.offset)}


def _skipped_lines(tu, by_path: dict) -> dict:
    """Per posted file, the ``(first, last, reading)`` line ranges of the branches the
    preprocessor skipped (:func:`_reading`), from libclang's ``clang_getAllSkippedRanges``;
    nothing when the library lacks it."""
    import ctypes
    import clang.cindex as C

    class _RangeList(ctypes.Structure):
        _fields_ = [("count", ctypes.c_uint), ("ranges", ctypes.POINTER(C.SourceRange))]
    lib = C.conf.lib
    try:
        get, dispose = lib.clang_getAllSkippedRanges, lib.clang_disposeSourceRangeList
    except AttributeError:
        return {}
    get.argtypes, get.restype = [C.TranslationUnit], ctypes.POINTER(_RangeList)
    dispose.argtypes, dispose.restype = [ctypes.POINTER(_RangeList)], None
    out: dict = {}
    got = get(tu)
    if not got:
        return out
    try:
        for i in range(got.contents.count):
            r = got.contents.ranges[i]
            try:
                rel = by_path.get(os.path.normpath(r.start.file.name)) if r.start.file else None
            except Exception:
                rel = None
            if rel is not None:
                out.setdefault(rel, []).append((r.start.line, r.end.line, _reading(r.start)))
    finally:
        dispose(got)
    return out


def _while_false(do_stmt) -> bool:
    """Whether a do-while's condition is a constant false (``while (0)``), by libclang's
    ``clang_Cursor_Evaluate``; False when the library lacks it."""
    import ctypes
    import clang.cindex as C
    lib = C.conf.lib
    try:
        ev, kind, as_int, dispose = (lib.clang_Cursor_Evaluate, lib.clang_EvalResult_getKind,
                                     lib.clang_EvalResult_getAsInt, lib.clang_EvalResult_dispose)
        cond = list(do_stmt.get_children())[-1]
    except (AttributeError, IndexError):
        return False
    ev.argtypes, ev.restype = [C.Cursor], ctypes.c_void_p
    kind.argtypes, kind.restype = [ctypes.c_void_p], ctypes.c_int
    as_int.argtypes, as_int.restype = [ctypes.c_void_p], ctypes.c_int
    dispose.argtypes, dispose.restype = [ctypes.c_void_p], None
    got = ev(cond)
    if not got:
        return False
    try:
        return kind(got) == 1 and as_int(got) == 0              # CXEval_Int
    finally:
        dispose(got)


def _reading(loc):
    """Which reading of its file a libclang location is in (a header included twice is read
    twice): its raw location less its offset in the file. None for a macro location."""
    try:
        return loc.int_data - loc.offset if loc.int_data < 1 << 31 else None
    except Exception:
        return None


#: The per-function form, read from the source when the build record names no mode: a ``//``
#: comment that opens with ``kernelscope:`` and gives ``unroll=<mode>``, on the lines just above a
#: function definition or on its head (docs/LAUNCH_SETTINGS.md "Unroll per function, in the
#: source"). Every compiler reads it as a comment, so the file builds unchanged elsewhere.
DIRECTIVE_PREFIX = "kernelscope:"
#: what ``unroll=`` may say: auto (the compiler decides, as if unset) or one of the record's modes
SOURCE_MODES = ("auto",) + UNROLL_MODES
_DIRECTIVE_KEYS = ("unroll",)
# a comment outside every literal, read from text whose backslash-newlines are already joined
# (_comments); the other alternatives only step over what could hide or fake one. A character
# literal never follows a name or a digit, so a digit separator (1'024) opens none.
_LEXEME_RE = re.compile(r'//[^\n]*|/\*.*?(?:\*/|\Z)|R"([^()\\\s]{0,16})\(.*?\)\1"'
                        r'|"(?:\\.|[^"\\\n])*"|(?<![\w\'])(?:u8|[uUL])?\'(?:\\.|[^\'\\\n])*\'',
                        re.S)
_PREFIX_RE = re.compile(r"\s*" + re.escape(DIRECTIVE_PREFIX), re.I)
_LINE_LEAD_RE = re.compile(r"[/!]*")
_SPLICE_RE = re.compile(r"\\\r?\n")
_BLOCK_LEAD_RE = re.compile(r"[\s*!]*")


class DirectiveError(ValueError):
    """A ``kernelscope:`` comment KernelScope cannot honour: the build stops and names the line."""

    def __init__(self, file: str, line: int, text: str, why: str):
        super().__init__(f"{file}:{line}: {why}")
        self.file, self.line, self.text, self.why = file, line, text, why

    def refusal(self) -> dict:
        """The build's answer: a compile failure in nvcc's spelling, so the page marks the line."""
        return {"ok": False, "stage": "compile", "code": "unroll_directive",
                "error": f"{self.file}:{self.line}: {self.why}; nothing was compiled",
                "stderr": f"{self.file}({self.line}): error: {self.why}\n    {self.text.strip()}\n",
                "hint": "fix or delete that kernelscope: comment; the form is "
                        "// kernelscope: unroll=<mode> on the line above a function, "
                        "with the mode one of " + ", ".join(SOURCE_MODES),
                "detail": {"file": self.file, "line": self.line, "text": self.text}}


def has_directive(text: str) -> bool:
    """A cheap first look: could ``text`` hold a directive at all (one a backslash-newline splits
    too)."""
    if not isinstance(text, str):
        return False
    low = text.lower()
    if DIRECTIVE_PREFIX in low:
        return True
    return "\\" in low and DIRECTIVE_PREFIX in _SPLICE_RE.sub("", low)


def scan_directives(text: str, rel: str) -> List[dict]:
    """Every ``kernelscope:`` setting comment in ``text`` as ``{line, text, unroll}``, in order,
    or ``{line, text, error}`` for one KernelScope cannot read (the binding raises it, unless the
    preprocessor skips its line). ``start`` and ``end`` are the comment's offsets in ``text``.

    Settings are ``name=value`` words (a space or a comma between them, spaces around ``=`` are
    fine), and a word that is not one ends them and starts free text. A comment that opens with
    the prefix but gives no setting and no known name is prose and is skipped. An unknown name or
    value, or a known name with no value, is an error."""
    return _scan(text)[0]


def _scan(text: str):
    """``(the directives, text with every comment and the inside of every literal blanked)``, as
    :func:`scan_directives`."""
    out: List[dict] = []
    if not has_directive(text):
        return out, text
    lines = text.split("\n")
    comments, literals, at = _comments(text)
    blank = _blank(text, [(s, e, True) for s, e, _, _ in comments] + literals)
    for s, e, tok, j in comments:
        # ///, //! (Doxygen) too; in a block, /** and the " * " lines below it
        lead = (_LINE_LEAD_RE if tok.startswith("//") else _BLOCK_LEAD_RE).match(tok, 2)
        p = _PREFIX_RE.match(tok, lead.end())
        if p is None:
            continue
        line = text.count("\n", 0, at(j + lead.end())) + 1
        where = {"line": line, "text": lines[line - 1], "start": s, "end": e,
                 "start_line": text.count("\n", 0, s) + 1, "end_line": text.count("\n", 0, e) + 1,
                 # code before it on its line (another comment there is no code)
                 "code_before": not _only_space(blank[_line_start(blank, s):s])}
        end = -2 if tok.startswith("/*") and tok.endswith("*/") else None
        settings, why = _settings(tok[p.end():end])
        if why:
            out.append(dict(where, error=why))
        elif settings:
            out.append(dict(where, **settings))
    return out, blank


def _comments(text: str):
    """``([(start, end, body, joined start)], [(start, end)], at)``: every comment of ``text``
    outside literals, ``start`` and ``end`` its offsets in ``text`` and ``body`` its text with
    backslash-newlines removed; then the inside of every string and character literal. C++ joins
    those lines before it reads a comment, so the lexing runs on the joined text, and ``at`` takes
    an offset there back to ``text``."""
    back: Optional[List[int]] = None
    if "\\" in text and _SPLICE_RE.search(text):
        back, k = [], 0
        for sp in _SPLICE_RE.finditer(text):
            back.extend(range(k, sp.start()))
            k = sp.end()
        back.extend(range(k, len(text) + 1))
        joined, at = _SPLICE_RE.sub("", text), back.__getitem__
    else:
        joined, at = text, (lambda j: j)
    out, literals, k = [], [], 0
    while True:
        m = _LEXEME_RE.search(joined, k)
        if m is None:
            return out, literals, at
        k, tok = m.end(), m.group(0)
        s, e = at(m.start()), at(m.end() - 1) + 1
        if tok.startswith(("//", "/*")):
            out.append((s, e, tok, m.start()))
            continue
        if back is not None and m.group(1) is not None:
            # a raw string: C++ undoes the joining inside it, so it ends where ``text`` says
            delim = m.group(1)
            close = text.find(")" + delim + '"', at(m.start() + 3 + len(delim)))
            e = close + len(delim) + 2 if close >= 0 else len(text)
            k = max(k, bisect.bisect_left(back, e))
        # its first and last characters stay code; C++ joins lines inside it, but not in a raw string
        literals.append((s + 1, e - 1, m.group(1) is None))


def _blank(text: str, spans) -> str:
    """``text`` with the characters of each span (``(start, end, keep the splices)``) but its
    newlines made spaces, so the same offsets; a kept backslash-newline still joins its lines."""
    parts, k = [], 0
    for s, e, keep in sorted(spans):
        parts += [text[k:s], (_KEEP_SPLICE_RE.sub(lambda m: m.group(1) or " ", text[s:e]) if keep
                              else re.sub(r"[^\n]", " ", text[s:e]))]
        k = e
    return "".join(parts) + text[k:]


_KEEP_SPLICE_RE = re.compile(r"(\\\r?(?=\n))|[^\n]")


def _line_start(text: str, pos: int) -> int:
    """The offset of the start of the line ``pos`` is on, a line a backslash-newline joins to the
    one above counting as that one."""
    i = text.rfind("\n", 0, pos)
    while i > 0 and _spliced(text, i):
        i = text.rfind("\n", 0, i)
    return i + 1


def _line_end(text: str, pos: int) -> int:
    """The offset of the newline that ends the line ``pos`` is on, past backslash-newlines."""
    i = text.find("\n", pos)
    while i > 0 and _spliced(text, i):
        i = text.find("\n", i + 1)
    return i if i >= 0 else len(text)


def _spliced(text: str, nl: int) -> bool:
    """Whether the newline at ``nl`` ends a backslash-newline."""
    return text.endswith("\\", 0, nl) or text.endswith("\\\r", 0, nl)


#: a C++11 attribute ([[nodiscard]], [[maybe_unused]]), which may sit on its own line above a
#: definition; its extent leaves it out. Read from blanked text, so a literal in it holds no bracket
_ATTR_RE = re.compile(r"\[\[(?:[^\[\]]|\[[^\[\]]*\])*\]\]")


def _only_space(blanked: str) -> bool:
    """Whether a stretch of blanked text (:func:`_scan`) holds no code: blanks, backslash-newlines
    and C++11 attributes only."""
    return not _ATTR_RE.sub("", _SPLICE_RE.sub("", blanked)).strip()


def _settings(rest: str):
    """A directive's words -> ``(settings, None)`` or ``(None, why)``."""
    settings: dict = {}
    for w in re.sub(r"\s*=\s*", "=", rest.replace(",", " ")).split():
        name, eq, value = w.partition("=")
        if not eq:
            if name.rstrip(":") in _DIRECTIVE_KEYS:
                return None, (f"'{name}' needs a value: write {name.rstrip(':')}=<mode>, one of "
                              f"{', '.join(SOURCE_MODES)}")
            break                                       # the free text after the settings
        if name not in _DIRECTIVE_KEYS:
            return None, (f"unknown kernelscope option '{name}': the one option is unroll=<mode>, "
                          f"one of {', '.join(SOURCE_MODES)}")
        if name in settings:
            return None, f"'{name}' is set twice in one comment"
        if value not in SOURCE_MODES:
            return None, f"unknown unroll mode '{value}': use one of {', '.join(SOURCE_MODES)}"
        settings[name] = value
    return settings, None


def _bind_directives(texts: dict, unit: dict) -> List[dict]:
    """Each directive of a file the unit read, bound to its function definition -> the source
    entries ``{function, qualified, mangled, file, line, mode, fn}`` (``fn`` indexes
    ``unit["functions"]``).

    A directive that opens on a definition's head (from its first character to the end of the
    line its body opens on) binds to it, and to the last of them to start before it when several
    share that line. One that opens its own line binds to the next definition, when only blanks,
    comments and C++11 attributes lie between. One in a branch the preprocessor skipped is
    ignored, unless another reading of its file (a header included twice) compiled it with its
    definition; one that binds to nothing, to host code, or to a function already set raises
    :class:`DirectiveError`."""
    entries: List[dict] = []
    for rel in sorted(unit["read"]):
        text = texts.get(rel)
        found, blank = _scan(text) if isinstance(text, str) else ([], "")
        if not found:
            continue
        mine = [(i, f) for i, f in enumerate(unit["functions"]) if f["file"] == rel]
        # the parse gives byte offsets, the scan character ones
        raw = text.encode("utf-8")
        pos = ((lambda o: o) if len(raw) == len(text) else
               _char_positions(raw, [o for _, f in mine
                                     for o in (f["offset"], f["body_offset"])]).__getitem__)
        fns = sorted((pos(f["offset"]), _line_end(blank, pos(f["body_offset"])), i, f)
                     for i, f in mine)                  # (start, end of the body's line, i, row)
        skipped = unit["skipped"].get(rel, [])
        readings = ({f["reading"] for _, f in mine} | {r for _, _, r in skipped}) - {None}
        set_by: dict = {}
        for d in found:
            L = d["line"]
            # the readings of the file that skipped it: it sits inside a branch the preprocessor
            # skipped there (whose #if, #else and #endif lines are read). A header included twice
            # is read twice, and None is a reading libclang does not name
            gone = {r for a, b, r in skipped if a < d["start_line"] < b}
            dead = bool(gone) and (None in gone or readings <= gone)    # on every reading
            if "error" in d:
                if dead:
                    continue
                raise DirectiveError(rel, L, d["text"], d["error"])
            t = None
            head = [u for u in fns if u[0] <= d["start"] <= u[1]]
            if head:
                t = max(head, key=lambda u: u[0])
            elif not d["code_before"]:                  # after other code it is that code's
                nxt = next((u for u in fns if u[0] >= d["end"]), None)
                if nxt is not None and _only_space(blank[d["end"]:nxt[0]]):
                    t = nxt
            # rows at one offset are one definition read twice (a header included twice) or the
            # definitions one macro call makes; each takes the comment when its own head holds it
            # and its reading compiled it
            rows = [] if t is None else [
                u for u in fns if u[0] == t[0] and (not head or u[0] <= d["start"] <= u[1])
                and not dead and (u[3]["reading"] is None or u[3]["reading"] not in gone)]
            if not rows:
                if gone:
                    continue
                raise DirectiveError(rel, L, d["text"],
                                     "this kernelscope: comment sits by no function definition: "
                                     "put it on the lines just above a __global__ function (only "
                                     "blank lines or comments between) or on its signature")
            # a macro that makes a kernel and its host launcher: the comment is the kernel's
            device = [u for u in rows if u[3]["device"]]
            if not device:
                raise DirectiveError(rel, L, d["text"],
                                     f"this kernelscope: comment names the host function "
                                     f"'{rows[0][3]['name']}': unroll applies to __global__ and "
                                     "__device__ functions")
            for _, _, fi, f in device:
                if fi in set_by:
                    raise DirectiveError(rel, L, d["text"],
                                         f"a second unroll setting for '{f['name']}' (the first is "
                                         f"on line {set_by[fi]})")
                set_by[fi] = L
                entries.append({"function": f["name"], "qualified": f["qualified"],
                                "mangled": f["mangled"], "file": rel, "line": L,
                                "mode": d["unroll"], "fn": fi})
    return entries


def force_unroll_files(files: dict, main_rel: str, mode: Optional[str] = "none_all",
                       arch: int = 890, parse_mode: str = "auto",
                       defines=None, parse_files=None, include_dirs=None) -> dict:
    """The transform over a posted tree from one TU parse (``defines`` as above); files with
    nothing to do are absent, and uninstantiated templates' loops are found too. ``parse_files``,
    each the same length as its file, is what the parse reads in place of ``files``.

    ``mode`` None reads each function's mode from its ``kernelscope:`` comment and leaves the rest
    alone; a mode applies to every device loop, and the comments are still checked and listed.
    ``source`` lists them, with ``loops`` (the device loops each covers) and ``applied``."""
    if mode is not None and mode not in UNROLL_MODES:
        raise ValueError(f"unroll mode {mode!r} is not one of {list(UNROLL_MODES)}")
    unit = _parse_unit(parse_files or files, main_rel, arch, parse_mode, defines, include_dirs)
    entries = _bind_directives(files, unit)
    for e in entries:
        e["applied"] = mode is None and e["mode"] != "auto"
        e["loops"] = 0
    govern = {e["fn"]: e for e in entries}
    # a loop a macro writes takes the call's place, which is no loop token, so no rewrite
    # reaches it: it counts for no comment and no helper note
    reach: set = set()
    for rel, text in files.items():
        loops = unit["loops"].get(rel, [])
        raw = text.encode("utf-8") if loops else b""
        reach |= {(rel, off) for off, _ in loops if _loop_token(raw, off) is not None}
    notes = unit["notes"] + (_helper_notes(unit, entries, reach) if mode is None else [])
    out = {}
    for rel, text in files.items():
        loops = unit["loops"].get(rel, [])
        for off, fi in loops:
            if fi in govern and (rel, off) in reach:
                govern[fi]["loops"] += 1
        if mode is None:
            want = [(off, govern[fi]["mode"]) for off, fi in loops
                    if fi in govern and govern[fi]["applied"]]
        else:
            want = [(off, mode) for off, _ in loops]
        if not want:
            continue
        r = _apply_modes(text, want, [off for off, _ in loops], [], backstop=mode is not None)
        if r["applied"] or r["rewritten"] or r["respected"]:
            out[rel] = r
    left: dict = {}                         # a comment's line -> the loops macros write for it
    for e in entries:
        if e["applied"]:
            at = (e["file"], e["line"])
            left[at] = left.get(at, 0) + unit["functions"][e["fn"]].get("macro_loops", 0)
    notes += [f"the kernelscope: comment at {rel}:{line} leaves {n} loop(s) alone: they are "
              "written inside a macro, which the source rewrite cannot reach"
              for (rel, line), n in left.items() if n]
    names: dict = {}
    for f in unit["functions"]:
        if f["device"]:
            names[f["qualified"]] = names.get(f["qualified"], 0) + 1
    for e in entries:
        e.pop("fn")
        # an overload or a template's other definition shares it: instances cannot tell them apart
        e["unique_name"] = names.get(e["qualified"], 0) == 1
    return {"files": out, "notes": notes, "source": entries}


def _helper_notes(unit: dict, entries: List[dict], reach: set) -> List[str]:
    """A note for each ``__device__`` function with loops and no comment of its own that a
    function with a setting calls, directly or through other such functions: the setting does not
    reach it, because a helper can be shared by functions with different settings and a rewrite
    of its text gives it only one. A call the parse cannot resolve (a dependent call in a
    template, a function pointer) finds nothing, so the notes may miss a helper; they never
    change one. Only the loops in ``reach`` (``(file, offset)``, those a rewrite reaches) count."""
    fns = unit["functions"]
    own = {e["fn"]: e for e in entries}
    by_key = {f["key"]: i for i, f in enumerate(fns)}
    n_loops: dict = {}
    for rel, v in unit["loops"].items():
        for off, fi in v:
            if (rel, off) in reach:
                n_loops[fi] = n_loops.get(fi, 0) + 1
    missed: dict = {}                     # helper index -> [names of the functions that set one]
    for r, e in own.items():
        if e["mode"] == "auto":
            continue
        seen, stack = set(), [by_key[k] for k in fns[r]["calls"] if k in by_key]
        while stack:
            c = stack.pop()
            if c in seen or c in own or not fns[c]["device"] or fns[c]["kernel"]:
                continue
            seen.add(c)
            if n_loops.get(c) and e["function"] not in missed.setdefault(c, []):
                missed[c].append(e["function"])
            stack.extend(by_key[k] for k in fns[c]["calls"] if k in by_key)
    return ["'%s' (%s:%d) has %d loop(s) that %s's kernelscope: comment does not reach, because "
            "a comment sets its own function's loops only; one on '%s' sets them"
            % (fns[c]["name"], fns[c]["file"], fns[c]["line"], n_loops[c],
               " and ".join(callers), fns[c]["name"])
            for c, callers in sorted(missed.items())]


def force_unroll(src: str, mode: str = "none_all", path: str = "kernel.cu",
                 arch: int = 890, parse_mode: str = "auto") -> dict:
    """Apply the transform to one source -> ``{source, applied, rewritten, respected, notes,
    edits}`` (sorted char-offset records against the input). Line count preserved; loops already
    at the target are skipped (idempotent)."""
    offs, notes = _device_loop_offsets(src, path, arch, parse_mode)
    return _apply_to_source(src, offs, notes, mode)


def _apply_to_source(src: str, offs: List[int], notes: List[str],
                     mode: str = "none_all") -> dict:
    if mode not in UNROLL_MODES:
        raise ValueError(f"unroll mode {mode!r} is not one of "
                         f"{list(UNROLL_MODES)}")
    return _apply_modes(src, [(off, mode) for off in offs], offs, notes)


def _apply_modes(src: str, want: List[Tuple[int, str]], offs: List[int], notes: List[str],
                 backstop: bool = True) -> dict:
    """The transform of the loops in ``want``, each ``(byte offset, mode)``; ``offs`` are all
    the device loops the parse saw, which decide what an adjacent pragma governs."""
    b = src.encode("utf-8")
    lines = b.split(b"\n")
    starts = [0]
    for ln in lines[:-1]:
        starts.append(starts[-1] + len(ln) + 1)

    def line_of(off: int) -> int:
        lo, hi = 0, len(starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= off:
                lo = mid
            else:
                hi = mid - 1
        return lo

    applied = rewritten = respected = 0
    edits = []                            # (byte pos in INPUT, byte delta)
    inserts = {}                          # line idx -> [(byte col, pragma), ...]
    # an adjacent pragma governs only the first loop after it; a second takes the inline form
    first_col = {}
    for off in offs:
        li = line_of(off)
        col = off - starts[li]
        if li not in first_col or col < first_col[li]:
            first_col[li] = col
    for off, mode in want:
        target, policy = mode.split("_", 1)
        inline, target_arg = _TARGET_INLINE[target], _TARGET_ARG[target]
        if _loop_token(b, off) is None:
            notes.append("loop at byte %d skipped — the parse's extent does "
                         "not start at a loop token (macro-shaped)" % off)
            continue
        li = line_of(off)
        col = off - starts[li]
        pfx = lines[li][:col]
        if (pfx.endswith(INLINE) or pfx.endswith(INLINE_FULL)
                or pfx.endswith(MARK_INLINE)):
            continue                                    # already pragma'd
        pj = (_adjacent_pragma_line(lines, li)
              if col == first_col.get(li) else None)
        if pj is not None:
            m = _PRAGMA_RE.match(lines[pj])
            arg = m.group(2).partition(b"//")[0].split()
            at_target = ((arg and arg[0] == target_arg) if target_arg
                         else not arg)       # the full target is the bare form
            if at_target:
                continue                                # already the target
            if policy == "soft":
                respected += 1                          # keep the program's word
                continue
            tail = lines[pj][len(m.group(1)):]          # original, verbatim
            cr = b"\r" if tail.endswith(b"\r") else b""
            head = (b"#pragma unroll " + target_arg + b"  // was: "
                    if target_arg else b"#pragma unroll  // was: ")
            new = (m.group(1) + head + (tail[:-1] if cr else tail) + cr)
            # later offsets shift by the delta (nothing an expression owns is on a pragma line)
            edits.append((starts[pj] + len(lines[pj]), len(new) - len(lines[pj])))
            lines[pj] = new
            rewritten += 1
        else:
            inserts.setdefault(li, []).append((col, inline))
            edits.append((off, len(inline)))
            applied += 1
    for li, cols in inserts.items():
        ln = lines[li]
        for col, ins in sorted(cols, reverse=True):
            ln = ln[:col] + ins + ln[col:]
        lines[li] = ln
    # backstop for what the parse could not see (host code, comments, strings, #if branches)
    n_tokens = (len(re.findall(rb"\b(?:for|while)\s*\(", b))
                + len(re.findall(rb"\bdo\s*\{", b))
                - len(re.findall(rb"\}\s*while\s*\(", b)))
    if backstop and n_tokens > len(offs):
        notes.append("%d loop token(s) in the text vs %d device loop(s) "
                     "the parse saw — loops in host code, comments/strings, "
                     "inactive #if branches, or unparsed regions are left "
                     "untouched" % (n_tokens, len(offs)))
    char_edits = sorted(({"pos": _char_pos(b, p), "delta": d}
                         for p, d in edits), key=lambda e: e["pos"])
    return {"source": b"\n".join(lines).decode("utf-8"), "applied": applied,
            "rewritten": rewritten, "respected": respected,
            "notes": notes, "edits": char_edits}


def to_user_col(user_text: str, user_off: int) -> int:
    return user_off - (user_text.rfind("\n", 0, user_off) + 1) + 1


def to_user_offset(edits, off: int) -> int:
    """Map a transformed-text char offset back to the user text (inside an insertion: its point)."""
    cum = 0
    for e in edits:
        tpos = e["pos"] + cum
        if off < tpos:
            break
        if off < tpos + e["delta"]:
            return e["pos"]
        cum += e["delta"]
    return off - cum


#: the extensions a posted tree's parse covers
SOURCE_EXTS = (".cu", ".cuh", ".h", ".hpp", ".hh", ".inl")


def undo_unroll1(src: str) -> dict:
    """Strip the retired ``ks-unroll1`` markers and restore rewritten pragmas (nothing else)."""
    b = src.encode("utf-8")
    removed = b.count(MARK_INLINE)
    b = b.replace(MARK_INLINE, b"")
    lines = b.split(b"\n")
    restored = 0
    for i, ln in enumerate(lines):
        m = _REWRITTEN_RE.match(ln)
        if m:
            lines[i] = (m.group(1) + m.group(2)
                        + (b"\r" if ln.endswith(b"\r") else b""))
            restored += 1
    return {"source": b"\n".join(lines).decode("utf-8"),
            "applied": -removed, "rewritten": -restored, "notes": []}
