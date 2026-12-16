"""The ``loc()`` resolver for an imported DSL binary's IR stages (docs/IMPORT_BINARY.md §6).

One module reads every location syntax a bundle carries and answers, per IR line, which Python
line it came from: MLIR (``#locN`` aliases, inline ``loc(...)``, ``callsite``, ``fused``, named
and ``unknown``), LLVM IR (``!dbg``, ``!DILocation`` with ``inlinedAt``, ``!DIFile``) and PTX
(``.file`` / ``.loc`` with ``inlined_at``). Each location is a chain of
``(display_path, line, col)`` frames, innermost first; frames in files the bundle does not ship
are dropped.

Per line: ``line_src[i]`` (innermost user frame, else library frame, else None), ``chains``
(only for chains longer than one) and ``loc_index["<file>:<line>"]`` (IR lines through that
Python line, every frame indexed so call sites find inlined IR). Nothing is guessed: unreadable
or undefined locations count in ``unresolved``. Tile IR has no locations in its text; it is
placed through the SASS rows from ``.nv.tileir.debug_line`` (:func:`tileir_line_table`).
"""
from __future__ import annotations

import posixpath
import re
import struct
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from . import nvtools
from ._capture import bundle_module

Frame = Tuple[str, int, int]

#: origin path as the IR spells it -> a shipped file's display path, or None
DisplayFn = Callable[[str], Optional[str]]

#: the most frames one location's chain keeps, its innermost, as deep as the resolvers follow a reference: a callsite
#: of two chains doubles them, so 31 lines of IR could otherwise hold a billion frames.
MAX_CHAIN_FRAMES = 64
#: Across an MLIR or LLVM IR stage, _Acc budgets one chain frame per character of text.
CHARS_PER_FRAME = 1


# -- the shared result
class _Acc:
    """Collects one stage's per-line chains into the result shape."""

    def __init__(self, n_lines: int, user_files: Iterable[str], frames: Optional[int] = None):
        """``frames``: the most frames the stage's chains and index keep in all (None, no bound). Past it a line keeps
        only its picked frame, since a short line that names a deep alias would otherwise add MAX_CHAIN_FRAMES of them
        (64 frames from each 9-character line held gigabytes for a 16 MiB stage)."""
        self.line_src: List[Optional[list]] = [None] * n_lines
        self.chains: Dict[str, list] = {}
        self.index: Dict[str, set] = {}
        self.user = frozenset(user_files)
        self.unresolved = 0
        self.lines_with_loc = 0
        self.frames_left = frames

    def put(self, lineno: int, chain: List[Frame]) -> None:
        if not chain:
            return
        pick = next((f for f in chain if f[0] in self.user), chain[0])
        self.line_src[lineno - 1] = [pick[0], pick[1], pick[2]]
        self.lines_with_loc += 1
        if self.frames_left is not None:
            if len(chain) > self.frames_left:
                chain = [pick]
            self.frames_left -= len(chain)
        if len(chain) > 1:
            self.chains[str(lineno)] = [[f[0], f[1], f[2]] for f in chain]
        for f in chain:
            if f[1] > 0:
                self.index.setdefault("%s:%d" % (f[0], f[1]), set()).add(lineno)

    def result(self, how: str) -> dict:
        return {"line_src": self.line_src,
                "chains": self.chains,
                "loc_index": {k: sorted(v) for k, v in sorted(self.index.items())},
                "loc_source": how,
                "lines_with_loc": self.lines_with_loc,
                "unresolved": self.unresolved}


def _map_chain(raw: List[Tuple[str, int, int]], display: DisplayFn
               ) -> List[Frame]:
    out: List[Frame] = []
    for path, line, col in raw:
        d = display(path)
        if d is not None:
            out.append((d, line, col))
    return out


# -- MLIR
_MLIR_ALIAS_DEF = re.compile(r"^\s*(#[A-Za-z_][\w.$\-]*)\s*=\s*loc\(")
_MLIR_LOC = re.compile(r"(?<![\w.$#])loc\(")
_HEX = "0123456789abcdefABCDEF"


class _MlirParseError(ValueError):
    pass


class _MlirParser:
    """Recursive descent over one ``loc(`` body into tuples: ("file", path, line, col),
    ("alias", name), ("callsite", callee, caller), ("fused", [..]), ("name", child), ("unknown",)."""

    def __init__(self, s: str, i: int):
        self.s = s
        self.i = i

    def ws(self) -> None:
        s, i = self.s, self.i
        while i < len(s) and s[i] in " \t\r\n":
            i += 1
        self.i = i

    def eat(self, tok: str) -> bool:
        self.ws()
        if self.s.startswith(tok, self.i):
            self.i += len(tok)
            return True
        return False

    def need(self, tok: str) -> None:
        if not self.eat(tok):
            raise _MlirParseError("expected %r at %d" % (tok, self.i))

    def string(self) -> str:
        self.ws()
        s = self.s
        if self.i >= len(s) or s[self.i] != '"':
            raise _MlirParseError("expected a string")
        i = self.i + 1
        out = bytearray()
        while i < len(s):
            c = s[i]
            if c == '"':
                self.i = i + 1
                return out.decode("utf-8", "replace")
            if c == "\\" and i + 1 < len(s):
                nx = s[i + 1]
                if (i + 2 < len(s) and nx in _HEX and s[i + 2] in _HEX):
                    out.append(int(s[i + 1:i + 3], 16))
                    i += 3
                    continue
                out += {"n": b"\n", "t": b"\t"}.get(nx, nx.encode())
                i += 2
                continue
            out += c.encode("utf-8")
            i += 1
        self.i = i                      # read to the line's end: _mlir_locs resumes past it
        raise _MlirParseError("unterminated string")

    def integer(self) -> int:
        self.ws()
        m = re.compile(r"\d+").match(self.s, self.i)
        if not m:
            raise _MlirParseError("expected an integer at %d" % self.i)
        self.i = m.end()
        if m.end() - m.start() > 18:
            raise _MlirParseError("integer has more than 18 digits")
        return int(m.group(0))

    def ident(self) -> str:
        self.ws()
        m = re.compile(r"#?[A-Za-z_][\w.$\-]*").match(self.s, self.i)
        if not m:
            raise _MlirParseError("expected a name at %d" % self.i)
        self.i = m.end()
        return m.group(0)

    def body(self):
        self.ws()
        s, i = self.s, self.i
        if i >= len(s):
            raise _MlirParseError("empty location")
        if s[i] == "#":
            return ("alias", self.ident())
        if s[i] == '"':
            text = self.string()
            if self.eat(":"):
                line = self.integer()
                col = self.integer() if self.eat(":") else 0
                self.ws()
                # FileLineColRange: "f":1:2 to 3:4 | to :4 | to 3:
                if self.s.startswith("to", self.i) and \
                        not self.s[self.i + 2:self.i + 3].isalnum():
                    self.i += 2
                    self.ws()
                    if self.s[self.i:self.i + 1].isdigit():
                        self.integer()
                    if self.eat(":"):
                        self.ws()
                        if self.s[self.i:self.i + 1].isdigit():
                            self.integer()
                return ("file", text, line, col)
            if self.eat("("):
                child = self.body()
                self.need(")")
                return ("name", child)
            return ("name", None)
        word = self.ident()
        if word == "unknown":
            return ("unknown",)
        if word == "callsite":
            self.need("(")
            callee = self.body()
            self.ws()
            if not self.s.startswith("at", self.i):
                raise _MlirParseError("callsite without 'at'")
            self.i += 2
            caller = self.body()
            self.need(")")
            return ("callsite", callee, caller)
        if word == "fused":
            self.ws()
            if self.s.startswith("<", self.i):
                self._skip_angle()
            self.need("[")
            kids = []
            if not self.eat("]"):
                while True:
                    kids.append(self.body())
                    if self.eat("]"):
                        break
                    self.need(",")
            return ("fused", kids)
        raise _MlirParseError("unknown location kind %r" % word)

    def _skip_angle(self) -> None:
        depth = 0
        s = self.s
        while self.i < len(s):
            c = s[self.i]
            if c == '"':
                self.string()
                continue
            self.i += 1
            if c == "<":
                depth += 1
            elif c == ">":
                depth -= 1
                if depth == 0:
                    return
        raise _MlirParseError("unterminated fused metadata")


def _outside_strings(line: str, pos: int, scan: Optional[list] = None) -> bool:
    """Whether ``pos`` lies outside every string literal of ``line``. ``scan``, ``[index, inside]``, carries the
    scan from one call to the next for growing ``pos``, so a line's many locations cost one pass over it, not one
    each (a long line of them was quadratic)."""
    i, inside = scan if scan else (0, False)
    while i < pos:
        c = line[i]
        if c == "\\" and inside:
            i += 2
            continue
        if c == '"':
            inside = not inside
        i += 1
    if scan is not None:
        scan[:] = [i, inside]
    return not inside


def _mlir_locs(line: str) -> List[tuple]:
    out = []
    pos = 0
    scan = [0, False]
    while True:
        m = _MLIR_LOC.search(line, pos)
        if not m:
            return out
        if not _outside_strings(line, m.start(), scan):
            pos = m.end()
            continue
        p = _MlirParser(line, m.end())
        try:
            node = p.body()
            p.need(")")
        except (_MlirParseError, RecursionError):   # nesting deeper than the stack is unreadable too
            out.append(None)
            # on from where the parse stopped: a loc( inside what it read (an unclosed fused<...>) is not parsed
            # again to the line's end, which made one long line quadratic
            pos = max(m.end(), p.i)
            continue
        out.append(node)
        pos = p.i


def resolve_mlir(text: str, display: DisplayFn,
                 user_files: Iterable[str]) -> dict:
    lines = text.split("\n")
    acc = _Acc(len(lines), user_files, frames=len(text) // CHARS_PER_FRAME)
    aliases: Dict[str, Optional[tuple]] = {}
    is_def = [False] * len(lines)
    for n, ln in enumerate(lines):
        m = _MLIR_ALIAS_DEF.match(ln)
        if not m:
            continue
        is_def[n] = True
        p = _MlirParser(ln, m.end())
        try:
            node = p.body()
            p.need(")")
        except (_MlirParseError, RecursionError):
            node = None
        aliases[m.group(1)] = node
    memo: Dict[str, Optional[list]] = {}

    def chain(node, depth=0) -> Optional[list]:
        if node is None or depth > 64:
            return None
        kind = node[0]
        if kind == "file":
            return [(node[1], node[2], node[3])]
        if kind == "unknown":
            return []
        if kind == "name":
            return chain(node[1], depth + 1) if node[1] is not None else []
        if kind == "alias":
            name = node[1]
            if name in memo:
                return memo[name]
            if name not in aliases:
                return None
            memo[name] = None          # a cycle resolves to None
            got = chain(aliases[name], depth + 1)
            memo[name] = got
            return got
        if kind == "callsite":
            a = chain(node[1], depth + 1)
            b = chain(node[2], depth + 1)
            if a is None or b is None:
                return None
            return (a + b)[:MAX_CHAIN_FRAMES]
        if kind == "fused":
            kids = [chain(k, depth + 1) for k in node[1]]
            if any(k is None for k in kids):
                return None
            # Repeated aliases share a chain. Map it once and keep only the raw chains for fallback.
            seen = set()
            first_raw = first_mapped = None
            for raw in kids:
                if not raw or id(raw) in seen:
                    continue
                seen.add(id(raw))
                if first_raw is None:
                    first_raw = raw
                for path, _, _ in _map_chain(raw, display):
                    if path in acc.user:
                        return raw
                    if first_mapped is None:
                        first_mapped = raw
            return first_mapped or first_raw or []
        return None

    for n, ln in enumerate(lines):
        if is_def[n] or "loc(" not in ln:
            continue
        nodes = _mlir_locs(ln)
        if not nodes:
            continue
        # the last location is the operation's own (block args and parameters come first)
        raw = chain(nodes[-1])
        if raw is None:
            acc.unresolved += 1
            continue
        acc.put(n + 1, _map_chain(raw, display))
    return acc.result("ir")


# -- LLVM IR
_LL_MD = re.compile(r"^\s*!(\d+)\s*=\s*(?:distinct\s+)?!(\w+)\((.*)\)\s*$")
# a field's name starts a word: tried from inside a long word too, it made one long line quadratic
_LL_FIELD = re.compile(r'(?<!\w)(\w+):\s*("(?:[^"\\]|\\.)*"|![0-9]+|[^,]+)')
_LL_DBG = re.compile(r"!dbg\s+!(\d+)")


def _ll_string(v: str) -> str:
    v = v.strip()
    if not (v.startswith('"') and v.endswith('"')):
        return v
    body = v[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 2 < len(body) + 1 and \
                body[i + 1:i + 3] and all(x in _HEX for x in body[i + 1:i + 3]) \
                and len(body[i + 1:i + 3]) == 2:
            out.append(int(body[i + 1:i + 3], 16))
            i += 3
            continue
        if c == "\\" and i + 1 < len(body):
            out += body[i + 1].encode()
            i += 2
            continue
        out += c.encode("utf-8")
        i += 1
    return out.decode("utf-8", "replace")


def resolve_llvm(text: str, display: DisplayFn,
                 user_files: Iterable[str]) -> dict:
    lines = text.split("\n")
    acc = _Acc(len(lines), user_files, frames=len(text) // CHARS_PER_FRAME)
    md: Dict[str, Tuple[str, Dict[str, str]]] = {}
    is_md = [False] * len(lines)
    for n, ln in enumerate(lines):
        m = _LL_MD.match(ln)
        if m:
            is_md[n] = True
            md[m.group(1)] = (m.group(2),
                              {k: v.strip() for k, v in _LL_FIELD.findall(m.group(3))})

    def ref(v: Optional[str]) -> Optional[str]:
        return v[1:] if isinstance(v, str) and v.startswith("!") else None

    # each DIFile's path is spelled out once, so locations sharing one hold one string, not a copy each
    paths: Dict[str, Optional[str]] = {}

    def file_of(node_id: Optional[str], depth=0) -> Optional[str]:
        if node_id is None or depth > 64 or node_id not in md:
            return None
        kind, f = md[node_id]
        if kind == "DIFile":
            if node_id not in paths:
                name = _ll_string(f.get("filename", '""'))
                d = _ll_string(f.get("directory", '""'))
                paths[node_id] = None if not name else \
                    name if name.startswith("/") or not d else posixpath.join(d, name)
            return paths[node_id]
        if "file" in f:
            return file_of(ref(f["file"]), depth + 1)
        return file_of(ref(f.get("scope")), depth + 1)

    memo: Dict[str, Optional[list]] = {}

    def chain(node_id: str, depth=0) -> Optional[list]:
        if node_id in memo:
            return memo[node_id]
        if depth > 64 or node_id not in md:
            return None
        memo[node_id] = None
        kind, f = md[node_id]
        got: Optional[list] = None
        if kind == "DILocation":
            path = file_of(ref(f.get("scope")))
            try:
                line = int(f.get("line", "0"))
                col = int(f.get("column", "0"))
            except ValueError:
                line = col = -1
            if path is not None and line >= 0:
                got = [(path, line, col)]
                up = ref(f.get("inlinedAt"))
                if up is not None:
                    outer = chain(up, depth + 1)
                    got = None if outer is None else (got + outer)[:MAX_CHAIN_FRAMES]
        elif kind == "DISubprogram":
            path = file_of(node_id)
            try:
                line = int(f.get("line", "0"))
            except ValueError:
                line = -1
            if path is not None and line >= 0:
                got = [(path, line, 0)]
        memo[node_id] = got
        return got

    for n, ln in enumerate(lines):
        if is_md[n]:
            continue
        m = _LL_DBG.search(ln)
        if not m:
            continue
        raw = chain(m.group(1))
        if raw is None:
            acc.unresolved += 1
            continue
        acc.put(n + 1, _map_chain(raw, display))
    return acc.result("ir")


# -- PTX
_PTX_LOC = re.compile(
    r"^\s*\.loc\s+(\d+)\s+(\d+)\s+(\d+)"
    r"(?:\s*,\s*function_name\s+[^,]+)?"
    r"(?:\s*,\s*inlined_at\s+(\d+)\s+(\d+)\s+(\d+))?")


def resolve_ptx(text: str, display: DisplayFn,
                user_files: Iterable[str]) -> dict:
    """Resolve PTX: each ``.loc`` places every instruction line up to the next one or the
    function's end."""
    text = text.replace("\0", "\n")
    lines = text.split("\n")
    acc = _Acc(len(lines), user_files)
    files_at = nvtools.ptx_file_tables(lines)
    cur: Optional[List[Frame]] = None
    depth = 0
    for n, ln in enumerate(lines):
        s = ln.split("//", 1)[0].strip()
        if not s:
            continue
        files = files_at[n]
        # an inline-asm `{ ... }` keeps the current .loc; only the function's close ends it
        depth = max(0, depth + s.count("{") - s.count("}"))
        m = _PTX_LOC.match(s)
        if m:
            if any(end - start > 18 for start, end in m.regs[1:4]):
                acc.unresolved += 1
                cur = None
                continue
            f, l, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
            raw = []
            if f in files:
                raw.append((files[f], l, c))
            if m.start(4) >= 0 and all(end - start <= 18 for start, end in m.regs[4:]):
                inline_file = int(m.group(4))
                if inline_file in files:
                    raw.append((files[inline_file], int(m.group(5)), int(m.group(6))))
            if f not in files:
                acc.unresolved += 1
                cur = None
                continue
            cur = _map_chain(raw, display)
            acc.put(n + 1, cur)
            continue
        if depth == 0:
            cur = None
        if s.startswith((".", "{", "}", "$")) or s.endswith(":"):
            continue
        if cur:
            acc.put(n + 1, cur)
    return acc.result("ir")


# -- dispatch
def resolve(text: str, dialect: str, display: DisplayFn,
            user_files: Iterable[str]) -> Optional[dict]:
    """The stage's line map, or None for ``tileir`` / ``text`` (placed through the SASS rows)."""
    if dialect == "mlir":
        return resolve_mlir(text, display, user_files)
    if dialect == "llvm":
        return resolve_llvm(text, display, user_files)
    if dialect == "ptx":
        return resolve_ptx(text, display, user_files)
    return None


def from_sass_rows(n_lines: int, pairs: Iterable[Tuple[int, Frame]],
                   user_files: Iterable[str]) -> dict:
    """A stage's line map from ``(ir line, frame)`` pairs of SASS rows (cuTile's table or -gp's
    PTX line); each IR line takes its rows' frames, ``line_src`` the most common user frame."""
    acc = _Acc(n_lines, user_files)
    by_line: Dict[int, Dict[Frame, int]] = {}
    for ir_line, frame in pairs:
        if 1 <= ir_line <= n_lines and frame is not None:
            d = by_line.setdefault(ir_line, {})
            d[frame] = d.get(frame, 0) + 1
    for ir_line in sorted(by_line):
        counts = by_line[ir_line]
        ranked = sorted(counts, key=lambda f: (f[0] not in acc.user,
                                               -counts[f], f))
        best = ranked[0]
        acc.line_src[ir_line - 1] = [best[0], best[1], best[2]]
        acc.lines_with_loc += 1
        for f in ranked:
            acc.index.setdefault("%s:%d" % (f[0], f[1]), set()).add(ir_line)
    return acc.result("sass")


# -- cuTile: .nv.tileir.debug_line
#: the symbol names _symbols reads, as a multiple of the string table's size. Names may share a tail, but a hostile
#: table names one long string from many symbols, so past this the rest go unnamed.
SYMBOL_NAME_SHARE = 4
#: the most rows tileir_line_table reads: a row per instruction of 16 MiB of SASS. It holds each row until its
#: sequence is placed, so a hostile section of one-byte rows would otherwise hold gigabytes.
MAX_TILEIR_ROWS = 1 << 20


def _symbols(sections: Dict[str, bytes]) -> List[str]:
    """Each .symtab entry's name, "" where it has none that can be read. The bytes read for the names stay within
    SYMBOL_NAME_SHARE times the string table."""
    tab = sections.get(".symtab") or b""
    strs = sections.get(".strtab") or b""
    out = []
    left = SYMBOL_NAME_SHARE * len(strs)
    for off in range(0, len(tab) - len(tab) % 24, 24):
        name_off = struct.unpack_from("<I", tab, off)[0]
        stop = min(len(strs), name_off + left + 1)
        end = strs.find(b"\0", name_off, stop)
        left -= max(0, (end if end >= 0 else stop) - name_off)
        out.append(strs[name_off:end].decode("latin-1") if end >= 0 else "")
    return out


def _relocs(sections: Dict[str, bytes], sec: str) -> Dict[int, int]:
    rela = sections.get(".rela" + sec) or b""
    out = {}
    for off in range(0, len(rela) - len(rela) % 24, 24):
        r_off, r_info, _add = struct.unpack_from("<QQq", rela, off)
        out[r_off] = r_info >> 32
    return out


def tileir_line_table(sections: Dict[str, bytes]) -> Tuple[dict, Optional[str]]:
    """cuTile's SASS -> Tile IR table -> ``({function: [(start, end, tileir_line)]}, why_not)``
    sorted by start. A DWARF row covers addresses up to the next row or the sequence end (the
    last row at one address wins); each sequence's function comes from the relocation on its
    DW_LNE_set_address. ``kscope_capture.bundle.line_program`` reads the DWARF."""
    if not sections.get(".nv.tileir.debug_line"):
        return {}, "the cubin has no .nv.tileir.debug_line section"
    line_program = getattr(bundle_module(), "line_program", None)
    if line_program is None:     # an installed kscope_capture older than this checkout
        return {}, ("the kscope_capture package in use has no line_program, so it is older "
                    "than this CUDA Explorer: pip install -e studio/kernelscope/capture")
    seqs: Dict[int, Tuple[dict, list]] = {}      # id(seq) -> (seq, its rows); seq stays alive
    try:
        for n, (seq, addr, fi, line) in enumerate(line_program(sections, ".nv.tileir.debug_line")):
            if n == MAX_TILEIR_ROWS:
                return {}, ".nv.tileir.debug_line has more than %d rows" % MAX_TILEIR_ROWS
            seqs.setdefault(id(seq), (seq, []))[1].append((addr, fi, line))
    except (ValueError, IndexError, struct.error) as e:
        return {}, ".nv.tileir.debug_line is unreadable: %s" % e
    syms = _symbols(sections)
    rel = _relocs(sections, ".nv.tileir.debug_line")
    out: Dict[str, List[Tuple[int, int, int]]] = {}
    for seq, rows in seqs.values():
        at = seq["set_address_at"]
        si = rel.get(at) if at is not None else None
        if si is None or si >= len(syms) or not syms[si]:
            return {}, ("a .nv.tileir.debug_line sequence has no function "
                        "relocation, so its addresses cannot be placed")
        fn = syms[si]
        files = seq["files"]
        rows = rows[:-1] if "end" in seq else rows   # end_sequence's row places none
        last: Dict[int, int] = {}
        for i, (addr, _f, _l) in enumerate(rows):
            last[addr] = i
        kept = [rows[i] for i in sorted(last.values())]
        kept.sort(key=lambda r: r[0])
        ranges = out.setdefault(fn, [])
        for i, (addr, fi, line) in enumerate(kept):
            end = kept[i + 1][0] if i + 1 < len(kept) else seq.get("end")
            if end is None or end <= addr:
                continue
            fname = files[fi] if 0 <= fi < len(files) else None
            if fname and posixpath.basename(fname).startswith(
                    ".nv.tileir.debug_txt"):
                ranges.append((addr, end, line))
        ranges.sort()
    out = {fn: r for fn, r in out.items() if r}
    return out, (None if out else
                 ".nv.tileir.debug_line names no Tile IR text rows")


def tileir_line_at(ranges: List[Tuple[int, int, int]], addr: int
                   ) -> Optional[int]:
    import bisect
    i = bisect.bisect_right(ranges, (addr, float("inf"), 0)) - 1
    if i >= 0:
        start, end, line = ranges[i]
        if start <= addr < end:
            return line
    return None
