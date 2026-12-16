"""Parsing nvdisasm and PTX listings (nvtools.py:parse_disasm and parse_ptx): the instruction records
(Insn, PtxInsn), the errors of a failed pass or parse (DisasmError, DisasmParseError), the labels a
listing's .nv.info tables print, and the grouping of records by function. nvtools.py re-exports every name
here. Nothing here reads a name a test patches on nvtools.py.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set

from rsi_core import cudaparsers_native as _cp_native
from rsi_core import nvinfo_notes

from . import library_sources


@dataclass
class Insn:
    idx: int            # position within its function (-1 for label records)
    addr: int           # byte address (-1 for label records)
    sass: str           # normalized instruction text (predicate + mnemonic + operands)
    file: Optional[str] # source file (from -lineinfo), basename
    line: Optional[int] # source line
    func: str
    label: Optional[str] = None  # branch-target label (".L_x_0"); then idx=addr=-1, sass=""
    ic: Optional[int] = None     # 128-bit encoding (lo | hi<<64), encodings=True only
    # -gi inline chain [(file, line), ...], deepest first (chain[0] == file/line); None
    # without inlining
    chain: Optional[list] = None
    # the original deepest location when project-first resolution re-attributed file/line
    deep_file: Optional[str] = None
    deep_line: Optional[int] = None


class DisasmParseError(RuntimeError):
    """A row inside a ``.text`` section of nvdisasm output could not be parsed."""

    def __init__(self, line: str, func: Optional[str]):
        self.line = line
        self.func = func
        super().__init__("unparseable instruction row in .text."
                         f"{func or '?'}: {line!r}")


class DisasmError(RuntimeError):
    """``nvdisasm`` itself failed on the input. ``bound`` names the KernelScope bound the run hit
    ("memory" or "time"), or is None for any other failure."""

    def __init__(self, cubin: str, returncode: Optional[int], stderr: str, cmd,
                 bound: Optional[str] = None, why: Optional[str] = None):
        self.cubin = cubin
        self.returncode = returncode
        self.stderr = stderr or ""
        self.cmd = cmd
        self.bound = bound
        super().__init__(why or f"nvdisasm failed on {cubin!r} (exit {returncode}): "
                                f"{self.stderr.strip() or '(no stderr)'}")


_INSN_PREFIX = "/*"
# a label line inside .text (".L_x_1:"; function-entry labels are filtered out)
_SASS_LABEL_RE = re.compile(r"^([.$\w]+):$")
# encodings=True: an instruction's trailing hex comment, and the continuation row holding only
# the high word, intercepted before the address parse would mis-eat it
_HEX_TAIL_RE = re.compile(r"/\*\s*(0x[0-9a-fA-F]+)\s*\*/$")
_HEX_ONLY_RE = re.compile(r"^/\*\s*(0x[0-9a-fA-F]+)\s*\*/$")


#: nvdisasm annotations such as `(*"SpillRefill"*)` or `(*"BRANCH_TARGETS ..."*)`
_NVDISASM_ANNOT_RE = re.compile(r'\(\*"[^"]*"\*\)')


_FILE_LINE_RE = re.compile(r"line\s+(\d+)")

# nvdisasm 13.5 prints the entries of a function's per-instruction .nv.info tables as labels
# (".word .L_x_4@srel", where 13.4 printed the hex offset), so it defines a label in front of
# every EXIT, cooperative-group instruction, system call, warp-wide instruction (a shuffle, a
# match), mbarrier instruction and the rest of rsi_core.nvinfo_notes.NOTE_TABLES. Such a table
# notes a fact about the instruction at that offset and names no place control can go, so a
# label that only these tables mention is not a row. Any other table's
# mention keeps a label: EIATTR_INDIRECT_BRANCH_TARGETS lists a jump table's targets, and a
# table this does not know may list targets too.
_NVINFO_ATTR_ROW = "//----- nvinfo : "
_NVINFO_NOTES = frozenset(nvinfo_notes.NOTE_TABLES.values())
_LOCAL_LABEL_RE = re.compile(r"\.L_[\w$]+")


def _note_labels_py(listing: str) -> Set[str]:
    noted: Set[str] = set()
    referred: Set[str] = set()
    in_info = False
    targets = True                     # whether a mention on this row is a reference
    for raw in listing.splitlines():
        if ".section" in raw:
            toks = raw.split(None, 2)
            if len(toks) > 1 and toks[0] == ".section":
                name = toks[1].split(",", 1)[0]
                in_info = name == ".nv.info" or name.startswith(".nv.info.")
                targets = True         # until a table's header row says it is one of notes
                continue
        if in_info and _NVINFO_ATTR_ROW in raw:
            targets = raw.split(_NVINFO_ATTR_ROW, 1)[1].strip() not in _NVINFO_NOTES
        elif ".L_" in raw and not _SASS_LABEL_RE.match(raw.strip()):
            (referred if targets else noted).update(_LOCAL_LABEL_RE.findall(raw))
    return noted - referred


def note_labels(listing: str) -> Set[str]:
    """The labels of an nvdisasm listing that only its per-instruction ``.nv.info`` tables
    (``_NVINFO_NOTES``) mention. A label that anything else mentions is not one: an operand, a
    BRANCH_TARGETS annotation, a function's ``.size``, any other table, or a row of any other
    section (a jump table in read-only data, a debug record). Nor is a label that nothing mentions.
    nvdisasm numbers a cubin's labels as one series, so a name is one label."""
    if _NVINFO_ATTR_ROW not in listing:
        return set()
    return _cp_native.choose("nvtools.note_labels", lambda: _cp_native.note_labels(listing),
                             lambda: _note_labels_py(listing))


def _parse_disasm_native(text: str, include_labels: bool, encodings: bool,
                         key: Callable[[str], str], only: Optional[str]):
    """_parse_disasm_py's Insns from cudaparsers_ffi, or the port's REFUSED or OUTSIDE."""
    got = _cp_native.parse_disasm(text, include_labels=include_labels, encodings=encodings, only=only)
    return _cp_native.converted(got, lambda parsed: _insns_of(parsed, key))


def _insns_of(parsed, key: Callable[[str], str]) -> List[Insn]:
    files, funcs, chains, rows = parsed
    # the port numbers files in the order the listing first names them, so key() sees the names in
    # the order _parse_disasm_py calls it
    files = [key(f) for f in files]
    # one list per -gi block, shared by its rows, as the original builds them
    chains = [[(files[fid], ln) for fid, ln in ch] for ch in chains]
    insns: List[Insn] = []
    append = insns.append
    for idx, addr, func_id, file_id, line, chain_id, is_label, ic, txt in rows:
        func = funcs[func_id]
        if is_label:
            append(Insn(idx=-1, addr=-1, sass="", file=None, line=None, func=func, label=txt))
        else:
            append(Insn(idx=idx, addr=addr, sass=txt, file=files[file_id] if file_id >= 0 else None,
                        line=line if line >= 0 else None, func=func or "?", ic=ic,
                        chain=chains[chain_id] if chain_id >= 0 else None))
    return insns


def _parse_disasm_py(text: str, include_labels: bool, encodings: bool,
                     key: Callable[[str], str], only: Optional[str]) -> List[Insn]:
    insns: List[Insn] = []
    cur_func: Optional[str] = None
    in_text = False
    cur_file: Optional[str] = None
    cur_line: Optional[int] = None
    cur_chain: Optional[list] = None   # -gi inline chain, deepest first
    pend_chain: list = []              # frames of an in-progress -gi block
    idx = 0
    pend_lo: Optional[int] = None      # encodings: lo word awaiting its hi row
    keyed: Dict[str, str] = {}         # key() once per distinct name, in order of first appearance
    notes = note_labels(text) if include_labels else ()
    for raw in text.splitlines():
        line = raw.strip()
        if encodings and in_text and pend_lo is not None:
            m_hi = _HEX_ONLY_RE.match(line)
            if m_hi:
                insns[-1].ic = pend_lo | (int(m_hi.group(1), 16) << 64)
                pend_lo = None
                continue
            pend_lo = None             # anything else: hi word missing, degrade
        toks = line.split(None, 1)
        if toks and toks[0] == ".section":
            seg = toks[1] if len(toks) > 1 else ""
            name = seg.split(",", 1)[0]
            if name.startswith(".text.") and only in (None, name[len(".text."):]):
                cur_func = name[len(".text."):]
                in_text = True
                idx = 0
            else:
                in_text = False
            cur_file = cur_line = None
            cur_chain = None
            pend_chain = []
            continue
        if not in_text:
            continue
        mlab = _SASS_LABEL_RE.match(line)
        if mlab:
            name = mlab.group(1)
            if (include_labels and cur_func and name not in notes
                    and name not in (cur_func, ".text." + cur_func)):
                insns.append(Insn(idx=-1, addr=-1, sass="", file=None,
                                  line=None, func=cur_func, label=name))
            continue
        if line.startswith("//## File"):
            # a malformed File directive refuses rather than leak stale attribution
            try:
                q1 = line.index('"')
                q2 = line.index('"', q1 + 1)
            except ValueError:
                raise DisasmParseError(raw, cur_func)
            name = line[q1 + 1:q2]
            if name not in keyed:
                keyed[name] = key(name)
            this_file = keyed[name]
            after = line[q2 + 1:]
            this_line: Optional[int] = None
            if "line" in after:
                # the first integer after "line": -gi rows carry a second pair in
                # "inlined at"; no number fails closed
                m = _FILE_LINE_RE.search(after)
                if m is None:
                    raise DisasmParseError(raw, cur_func)
                this_line = int(m.group(1))
            if " inlined at " in line:
                # -gi inner frame: accumulate until a row without "inlined at"
                if this_line is not None:
                    pend_chain.append((this_file, this_line))
                else:
                    pend_chain = []        # unusable frame — drop the block
                continue
            # commit: file/line stay the deepest frame (-g parity), chain deepest -> outermost
            if pend_chain and this_line is not None:
                cur_chain = pend_chain + [(this_file, this_line)]
                cur_file, cur_line = cur_chain[0]
            else:
                cur_chain = None
                cur_file = this_file
                if this_line is not None:
                    cur_line = this_line
            pend_chain = []
            continue
        if line.startswith(_INSN_PREFIX):
            # fail closed: a skipped row could be exactly the instruction that differs
            if "*/" not in line:
                raise DisasmParseError(raw, cur_func)
            try:
                addr_s = line[2:line.index("*/")]
                addr = int(addr_s, 16)
            except ValueError:
                raise DisasmParseError(raw, cur_func)
            rest = line[line.index("*/") + 2:].strip()
            if encodings:
                # strip "/* 0xLO */" first so Insn.sass matches non-hex mode
                m_lo = _HEX_TAIL_RE.search(rest)
                if m_lo:
                    pend_lo = int(m_lo.group(1), 16)
                    rest = rest[:m_lo.start()].strip()
            if rest.endswith(";"):
                rest = rest[:-1].strip()
            # annotations go before normalisation; ELF EIATTR stays the branch-target authority
            rest = _NVDISASM_ANNOT_RE.sub(" ", rest)
            rest = " ".join(rest.split())
            if not rest:
                pend_lo = None
                continue
            insns.append(Insn(idx=idx, addr=addr, sass=rest, file=cur_file,
                              line=cur_line, func=cur_func or "?",
                              chain=cur_chain))
            idx += 1
    return insns


def parse_disasm(text: str, include_labels: bool = False,
                 encodings: bool = False,
                 file_key: Optional[Callable[[str], str]] = None,
                 only: Optional[str] = None) -> List[Insn]:
    """Parse nvdisasm records; malformed directives fail closed naming the row, and
    annotations never alter instruction text or supply branch targets. ``only``: that
    function's section alone. ``include_labels`` gives a label its own row, unless it is one
    of :func:`note_labels`. ``file_key`` names a file from its path in the listing; it is called
    once per distinct path, in the order the listing first names them, in every mode (each
    caller's key is a function of the path alone)."""
    # a library header by its label, any other file by its name (library_sources.file_key); a -gi
    # listing names the same few paths in every inline frame, so each is worked out once
    key = library_sources.file_key() if file_key is None else file_key
    return _cp_native.choose("nvtools.parse_disasm",
                             lambda: _parse_disasm_native(text, include_labels, encodings, key, only),
                             lambda: _parse_disasm_py(text, include_labels, encodings, key, only))


@dataclass
class PtxInsn:
    idx: int             # position within its function (-1 for label records)
    line: Optional[int]  # source line from the preceding .loc (logical #line number)
    ptx: str             # normalized instruction text ("" for label records)
    func: str            # enclosing .entry / .func name (mangled, as in SASS sections)
    label: Optional[str] = None  # branch-target label ("$L__BB0_7") — label record
    file: Optional[str] = None   # source file BASENAME from the .loc's file index
    text_line: Optional[int] = None  # its 1-based line in the PTX text, as nvdisasm -gp counts


_PTX_FUNC_HEAD = re.compile(r"\.(?:entry|func)\b")
_PTX_NAME_START = re.compile(r"[_$A-Za-z]")


def _ptx_func_name(s: str) -> Optional[str]:
    """The name a PTX header line declares: the last word before the first ``(`` that follows ``.entry`` or ``.func``
    with no ``(`` between them, from its first letter, ``_`` or ``$``. It answers as the regex
    ``\\.(?:entry|func)\\b[^(]*?([_$A-Za-z][\\w$.]*)\\s*\\(`` did, but reads each ``(``-ended piece of the line once,
    where the regex was quadratic on a long line holding no name."""
    seg = 0
    while True:
        paren = s.find("(", seg)
        if paren < 0:
            return None
        head = _PTX_FUNC_HEAD.search(s, seg, paren)
        if head:
            tail = s[head.end():paren].rstrip()
            word = len(tail)
            while word and (tail[word - 1].isalnum() or tail[word - 1] in "_$."):
                word -= 1
            start = _PTX_NAME_START.search(tail, word)
            if start:
                return tail[start.start():]
        seg = paren + 1
_PTX_LOC_RE = re.compile(r"^\.loc\s+(\d+)\s+(\d+)\s+(\d+)")
_PTX_LABEL_RE = re.compile(r"^[$._\w]+:$")
_PTX_FILE_RE = re.compile(r'^\s*\.file\s+(\d{1,18})\s+"((?:[^"\\]|\\.)*)"')


def ptx_file_tables(lines: List[str], key: Optional[Callable[[str], str]] = None) -> List[Dict[int, str]]:
    """Each PTX line's ``.file`` table, {number: path, or ``key(path)``}. Each module (from its .version line)
    numbers its own files, and its table may follow the .loc lines that use it, so the tables come from a pass
    of their own; a composed kernel's PTX holds one module per component."""
    tables: List[Dict[int, str]] = []
    at: List[Dict[int, str]] = []
    for line in lines:
        if not tables or line.lstrip().startswith(".version"):
            tables.append({})
        at.append(tables[-1])
        m = _PTX_FILE_RE.match(line)
        if m:
            tables[-1][int(m.group(1))] = key(m.group(2)) if key else m.group(2)
    return at


def parse_ptx(text: str, include_labels: bool = False,
              file_key: Optional[Callable[[str], str]] = None
              ) -> List[PtxInsn]:
    """PTX text -> per-instruction records with .loc source lines."""
    lines = text.splitlines()
    file_table_at = ptx_file_tables(lines, file_key or os.path.basename)

    insns: List[PtxInsn] = []
    cur_func: Optional[str] = None
    pending_func: Optional[str] = None
    cur_line: Optional[int] = None
    cur_file: Optional[str] = None
    depth = 0
    idx = 0
    for n, raw in enumerate(lines, 1):
        s = raw.split("//", 1)[0].strip()
        if not s:
            continue
        if depth == 0:
            name = _ptx_func_name(s)
            if name:
                pending_func = name
                cur_line = None
                cur_file = None
        opens, closes = s.count("{"), s.count("}")
        if depth == 0 and opens:
            cur_func, pending_func = pending_func, None
            idx = 0
        body = cur_func is not None and depth > 0
        depth += opens - closes
        if depth <= 0:
            depth = 0
            if closes:
                cur_func = None
        if not body:
            continue
        mloc = _PTX_LOC_RE.match(s)
        if mloc:
            if any(end - start > 18 for start, end in mloc.regs[1:]):
                cur_line = cur_file = None
                continue
            cur_line = int(mloc.group(2))
            cur_file = file_table_at[n - 1].get(int(mloc.group(1)))
            continue
        if _PTX_LABEL_RE.match(s):
            if include_labels:
                insns.append(PtxInsn(idx=-1, line=None, ptx="", func=cur_func,
                                     label=s[:-1]))
            continue
        if s.startswith(".") or s in ("{", "}"):
            continue
        if not s.endswith(";"):
            continue  # not an instruction (e.g. multi-line param lists)
        ptx = " ".join(s[:-1].split())
        if not ptx:
            continue
        insns.append(PtxInsn(idx=idx, line=cur_line, ptx=ptx, func=cur_func,
                             file=cur_file, text_line=n))
        idx += 1
    return insns


def functions(insns: List[Insn]) -> List[str]:
    seen = []
    for i in insns:
        if i.func not in seen:
            seen.append(i.func)
    return seen


def by_function(insns: List[Insn]) -> Dict[str, List[Insn]]:
    out: Dict[str, List[Insn]] = {}
    for i in insns:
        out.setdefault(i.func, []).append(i)
    return out
