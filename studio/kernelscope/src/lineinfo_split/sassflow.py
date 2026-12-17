"""SASS dataflow: control bits, basic blocks and CFG, oracle liveness, reaching definitions
(RAW def-use) and scoreboard producer->consumer edges.

Control bits and register R/W marks are toolchain output (``nvdisasm -g -hex`` and
``nvdisasm -c -plr -lrm narrow``, passed through exactly); the CFG and reaching definitions
are exact rules over them; scoreboard edges and cross-CALL chains are labelled program-order.
Anything unparseable fails closed. The CFG rules mirror sass-isa's sass_sched/cfg.py statement
for statement (cross-checked by tests/test_sassflow.py). All indices are per-function
instruction indices (``nvtools.Insn.idx``); labels resolve to the next instruction.
"""
from __future__ import annotations

import array
import bisect
import collections
import ctypes
import functools
import hashlib
import json
import operator
import os
import re
import struct
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from rsi_core import forksafe, nvinfo_tables
from rsi_core.sass_text import may_fall_through, may_take
from rsi_core.ctrl import unpack as _unpack_ctrl

from . import _kscope_native, sasstext
from .nvtools import DisasmError, Insn, nvdisasm_raw

SCHEMA = "lineinfo-split/sassflow@1"

SOURCES = {
    "ctrl": ("nvdisasm -g -hex, bits 105-125 (exact, toolchain-emitted; "
             "y=1 means the warp yields, decoded from the active-low raw "
             "bit 109; wb/rb 7 = none; dispatch: no such field on Volta+)"),
    "live": ("nvdisasm -c -plr -lrm narrow passthrough (oracle, exact; "
             "display ranges are nvdisasm's own; its legend semantics are "
             "'register in use' = occupied, which can extend past the last "
             "read — e.g. a written-never-read register stays marked). "
             "Reconstruction: occupied-at(i) iff a live interval covers i; "
             "live-before(i) iff covered at i and the rw mark at i is not "
             "an UNPREDICATED pure write (^ on a row with no @-guard); "
             "live-after(i) iff the same holds at i+1 (NOTE: a read (v) row "
             "does NOT imply death, and a PREDICATED ^ is a may-def whose "
             "old value stays live — both verified empirically; "
             "death/last-use at i iff covered at i but not live-after i)"),
    "raw_deps": ("reaching-defs over the CFG using oracle R/W marks (exact; "
                 "predicated writes are may-defs and do not kill; CALL is "
                 "opaque — defs/kills nothing — and chains crossing one are "
                 "flagged xcall)"),
    "sb_deps": ("scoreboard producer->consumer, program-order scan (labeled: "
                "order=program — cross-block edges are program-order, not "
                "path-exact)"),
}

# Fixed 128-bit positions on sm_70..sm_120: stall[105,4] yield_raw[109,1] (active-low)
# wbar[110,3] rbar[113,3] (7 = none) wait[116,6] reuse[122,4]. sass-isa's schema swaps the
# R/W names of bits 110/113, so decode by position, as its own decoders do.


def decode_ctrl(ic: Optional[int]) -> Optional[List[int]]:
    """[stall, y, wb, rb, wait, reuse] from a 128-bit encoding, or None. ``y`` is decoded:
    1 = the warp yields (raw bit 109 is active-low)."""
    if ic is None:
        return None
    return list(_decode_ctrl_bits(ic >> _CTRL_LOW_BIT))


# every control field sits at or above bit 105, so a kernel's few thousand distinct control
# words decode once each however many rows share them
_CTRL_LOW_BIT = 105


@functools.lru_cache(maxsize=1 << 16)
def _decode_ctrl_bits(top: int) -> tuple:
    raw = _unpack_ctrl(top << _CTRL_LOW_BIT)
    return (raw["stall"], 1 - raw["yield"], raw["wbar"], raw["rbar"], raw["wait"], raw["reuse"])



_GROUP_PREFIX = {"GPR": "R", "PRED": "P", "UGPR": "UR", "UPRED": "UP"}
_MARK_CODE = {"^": 0, "v": 1, "x": 2}          # W / R / RW
_SECTION_RE = re.compile(r"^\s*\.section\s+([^,\s]+)")


class PlrParseError(Exception):
    """A -plr parse anomaly; the function fails closed."""


@dataclass
class PlrTable:
    """Mark table of one ``.text.<func>`` section: ``regs`` in printed order, ``rows`` addr ->
    [(col_index, mark)], ``counts`` addr -> nvdisasm's occupied-register count, and
    ``branch_targets`` BRX addr -> the targets the cubin's EIATTR_INDIRECT_BRANCH_TARGETS lists."""
    regs: List[str] = field(default_factory=list)
    rows: Dict[int, List[Tuple[int, str]]] = field(default_factory=dict)
    counts: Dict[int, int] = field(default_factory=dict)
    branch_targets: Dict[int, List[int]] = field(default_factory=dict)


def _parse_plr_header(name_row: str, digit_rows: List[str]):
    """Header -> (regs, columns, count_positions); a column's register index is its digit rows
    read vertically."""
    bars = [i for i, c in enumerate(name_row) if c == "|"]
    if len(bars) < 2:
        raise PlrParseError("mark-table name row has no group cells: %r"
                            % name_row[:80])
    for dr in digit_rows:
        if [i for i, c in enumerate(dr) if c == "|"] != bars:
            raise PlrParseError("mark-table header rows misaligned: %r vs %r"
                                % (name_row[:60], dr[:60]))
    regs: List[str] = []
    columns: List[Tuple[int, int]] = []
    countpos: Set[int] = set()
    for a, b in zip(bars, bars[1:]):
        name = name_row[a + 1:b].strip()
        if not name:
            continue
        prefix = _GROUP_PREFIX.get(name)
        if prefix is None:
            raise PlrParseError("unknown register group %r" % name)
        for p in range(a + 1, b):
            digits = "".join(dr[p] if p < len(dr) else " "
                             for dr in digit_rows).replace(" ", "")
            if digits.isdigit():
                columns.append((p, len(regs)))
                regs.append(prefix + str(int(digits)))
            elif digits in ("", "#"):
                countpos.add(p)         # non-register cell: count/blank space
            else:
                raise PlrParseError("unparseable header column %r at %d"
                                    % (digits, p))
    if not regs:
        raise PlrParseError("mark-table header defines no register columns")
    return regs, columns, countpos, bars


class _RowPlan:
    """A header's row layout, precomputed once per table: the column positions and, per count
    cell, the positions that are not register columns."""

    def __init__(self, columns, bars):
        self.reach = max([p for p, _ in columns] + list(bars))
        self.cols = operator.itemgetter(*[p for p, _ in columns]) if len(columns) > 1 else None
        self.ci = [ci for _, ci in columns]
        colset = {p for p, _ in columns}
        self.cells = []
        for a, b in zip(bars, bars[1:]):
            noncol = [p for p in range(a + 1, b) if p not in colset]
            self.cells.append(operator.itemgetter(*noncol) if len(noncol) > 1
                              else (lambda t, q=noncol: tuple(t[x] for x in q)))


_MARKS = frozenset(" ^vx:")       # a blank cell or one of nvdisasm's four marks


def _parse_plr_row_planned(table: str, columns, bars, plan: _RowPlan):
    """_parse_plr_row for a row that reaches every header position, by whole-row lookups: the
    same marks in the same column order, the same count and the same refusals."""
    if table.count("|") != len(bars) or any(table[b] != "|" for b in bars):
        raise PlrParseError("mark row misaligned with header: %r" % table[:80])
    cells = plan.cols(table) if plan.cols is not None else (table[columns[0][0]],)
    if not _MARKS.issuperset(cells):
        k, c = next((k, c) for k, c in enumerate(cells) if c not in _MARKS)
        raise PlrParseError("unknown mark %r at column %d in %r"
                            % (c, columns[k][0], table[:80]))
    ci = plan.ci
    marks: List[Tuple[int, str]] = [(ci[k], c) for k, c in enumerate(cells) if c != " "]
    total = 0
    for cell in plan.cells:
        got = cell(table)
        resid = ("".join(got) if isinstance(got, tuple) else got).strip()
        if resid:
            if not resid.isdigit():
                raise PlrParseError("unparseable count cell %r in %r"
                                    % (resid, table[:80]))
            total += int(resid)
    if total != len(marks):
        raise PlrParseError("count column %d != %d marked columns in %r"
                            % (total, len(marks), table[:80]))
    return marks, total


def _parse_plr_row(table: str, columns, bars) -> Tuple[List[Tuple[int, str]], int]:
    """One instruction mark row -> ([(col_index, mark)], total_count)."""
    rowbars = [i for i, c in enumerate(table) if c == "|"]
    if rowbars != bars:
        raise PlrParseError("mark row misaligned with header: %r" % table[:80])
    marks: List[Tuple[int, str]] = []
    for p, ci in columns:
        c = table[p] if p < len(table) else " "
        if c == " ":
            continue
        if c not in "^vx:":
            raise PlrParseError("unknown mark %r at column %d in %r"
                                % (c, p, table[:80]))
        marks.append((ci, c))
    total = 0
    colset = {p for p, _ in columns}
    for a, b in zip(bars, bars[1:]):
        resid = "".join(table[p] for p in range(a + 1, min(b, len(table)))
                        if p not in colset).strip()
        if resid:
            if not resid.isdigit():
                raise PlrParseError("unparseable count cell %r in %r"
                                    % (resid, table[:80]))
            total += int(resid)
    # the count column is nvdisasm's own: a mismatch with the marks means a misparse
    if total != len(marks):
        raise PlrParseError("count column %d != %d marked columns in %r"
                            % (total, len(marks), table[:80]))
    return marks, total


def _parse_plr_py(text: str) -> Tuple[Dict[str, PlrTable], Dict[str, str]]:
    """``nvdisasm -c -plr -lrm narrow`` output -> (tables, errors); a section with any anomaly
    lands in ``errors`` instead."""
    tables: Dict[str, PlrTable] = {}
    errors: Dict[str, str] = {}
    func: Optional[str] = None
    tab: Optional[PlrTable] = None
    header_rows: Optional[List[str]] = None   # collecting between borders
    parsed_header = None                      # (columns, countpos, bars, row plan)
    failed = False

    def finish():
        if func is not None and not failed:
            if tab is not None and parsed_header is not None:
                tables[func] = tab
            elif func not in errors:
                errors[func] = "no -plr mark table found for section"

    for raw in text.splitlines():
        p = raw.find("// ")
        code = (raw if p < 0 else raw[:p]).strip()
        table = None if p < 0 else raw[p + 3:].rstrip()
        if table is not None and not table.startswith(("|", "+")):
            table = None                      # legend / prose comment

        msec = _SECTION_RE.match(code) if code.startswith(".section") else None
        if msec:
            finish()
            name = msec.group(1)
            if name.startswith(".text."):
                func = name[len(".text."):]
                tab = None
                header_rows = None
                parsed_header = None
                failed = False
            else:
                func = None
            continue
        if func is None or failed:
            continue
        try:
            if table is None:
                continue
            if parsed_header is None:
                if table.startswith("+"):
                    if header_rows is None:
                        header_rows = []
                    elif header_rows:                   # closing border
                        regs, columns, countpos, bars = _parse_plr_header(
                            header_rows[0], header_rows[1:])
                        tab = PlrTable(regs=regs)
                        parsed_header = (columns, countpos, bars, _RowPlan(columns, bars))
                    continue
                if header_rows is not None:
                    header_rows.append(table)
                continue
            if table.startswith("+"):
                continue                       # section/dotted border rows
            if code.startswith("/*") and "*/" in code:
                try:
                    addr = int(code[2:code.index("*/")], 16)
                except ValueError:
                    continue
                if not code[code.index("*/") + 2:].strip():
                    continue                   # not an instruction row
                columns, countpos, bars, plan = parsed_header
                if len(table) > plan.reach:
                    marks, total = _parse_plr_row_planned(table, columns, bars, plan)
                else:
                    marks, total = _parse_plr_row(table, columns, bars)
                if addr in tab.rows:
                    raise PlrParseError("duplicate -plr row for addr %#x" % addr)
                tab.rows[addr] = marks
                tab.counts[addr] = total
        except PlrParseError as e:
            errors[func] = str(e)
            failed = True
    finish()
    return tables, errors


_PLR_MARK_CHR = [""] * 256
for _ch in "^vx:":
    _PLR_MARK_CHR[ord(_ch)] = _ch


def _parse_plr_native(text: str) -> Tuple[Dict[str, PlrTable], Dict[str, str]]:
    lib = _kscope_native.library()
    raw = text.encode("utf-8")
    h = _kscope_native.Handle(lib.ks_plr_free)
    try:
        lib.ks_parse_plr(raw, len(raw), h.ref)
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_parse_plr returned no handle")
        s = lib.ks_plr_summary(h.ptr).contents
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_parse_plr failed (status {s.status})")
        arena = ctypes.string_at(s.arena_ptr, s.arena_len) if s.arena_len else b""
        regs_spans = list(struct.iter_unpack(
            "<II", ctypes.string_at(s.regs_ptr, s.regs_len * 8)
        )) if s.regs_len else []
        addrs_buf = ctypes.string_at(s.addrs_ptr, s.addrs_len * 8) if s.addrs_len else b""
        counts_buf = ctypes.string_at(s.counts_ptr, s.addrs_len * 4) if s.addrs_len else b""
        rmo_buf = ctypes.string_at(
            s.row_mark_offs_ptr, s.row_mark_offs_len * 4
        ) if s.row_mark_offs_len else b""
        marks_buf = ctypes.string_at(s.marks_ptr, s.marks_len * 8) if s.marks_len else b""
        marks_list = [
            (col, _PLR_MARK_CHR[k]) for col, k in struct.iter_unpack("<IB3x", marks_buf)
        ] if s.marks_len else []

        tables: Dict[str, PlrTable] = {}
        rmo_idx = 0
        for ti in range(s.tables_len):
            th = s.tables_ptr[ti]
            func = arena[th.func_off:th.func_off + th.func_len].decode("utf-8")
            regs = [
                arena[ro:ro + rl].decode("utf-8")
                for ro, rl in regs_spans[th.regs_off:th.regs_off + th.regs_len]
            ]
            n_rows = th.rows_len
            tab = PlrTable(regs=regs)
            if n_rows:
                row_addrs = struct.unpack_from(f"<{n_rows}Q", addrs_buf, th.rows_off * 8)
                row_counts = struct.unpack_from(f"<{n_rows}I", counts_buf, th.rows_off * 4)
                row_moffs = struct.unpack_from(f"<{n_rows + 1}I", rmo_buf, rmo_idx * 4)
                base_m = th.marks_off
                tab.counts = dict(zip(row_addrs, row_counts))
                tab.rows = {
                    a: marks_list[base_m + s0:base_m + s1]
                    for a, s0, s1 in zip(row_addrs, row_moffs, row_moffs[1:])
                }
            rmo_idx += n_rows + 1
            tables[func] = tab

        errors: Dict[str, str] = {}
        for ei in range(s.errors_len):
            eh = s.errors_ptr[ei]
            func = arena[eh.func_off:eh.func_off + eh.func_len].decode("utf-8")
            msg = arena[eh.msg_off:eh.msg_off + eh.msg_len].decode("utf-8")
            errors[func] = msg
        return tables, errors
    finally:
        h.free()


def _diff_plr(py_res, nat_res) -> Optional[str]:
    pt, pe = py_res
    nt, ne = nat_res
    if pe != ne:
        return f"errors differ: py={pe!r} vs nat={ne!r}"
    if set(pt) != set(nt):
        return f"table keys differ: py={sorted(pt)} vs nat={sorted(nt)}"
    for k in pt:
        if pt[k] != nt[k]:
            return f"table {k!r} differs"
    return None


def parse_plr(text: str) -> Tuple[Dict[str, PlrTable], Dict[str, str]]:
    """``nvdisasm -c -plr -lrm narrow`` output -> (tables, errors); a section with any anomaly
    lands in ``errors`` instead."""
    return _kscope_native.run(
        "sassflow.parse_plr",
        lambda: _parse_plr_py(text),
        lambda: _parse_plr_native(text),
        _diff_plr,
    )


_DEBUG_SECTION_PREFIXES = (".debug_", ".nv_debug_")
_DEBUG_SECTION_WRAPPERS = (".rel", ".rela", ".nv.merc")


def _is_debug_section(name: str) -> bool:
    """Debug section under any wrapper (.rel.X, .nv.merc.X aliases the debug file range)."""
    core = name
    stripped = True
    while stripped:
        stripped = False
        for w in _DEBUG_SECTION_WRAPPERS:
            if core.startswith(w + "."):
                core = core[len(w):]
                stripped = True
    return core.startswith(_DEBUG_SECTION_PREFIXES)


def _nondebug_sha(cubin: str) -> Optional[str]:
    """sha256 of every non-debug section, or None: the -plr pass never reads debug sections,
    so a verified build's orig and split cubins share one table."""
    try:
        from elftools.elf.elffile import ELFFile
        h = hashlib.sha256()
        any_sec = False
        with open(cubin, "rb") as f:
            # The ELF header first (e_flags carries the arch), with only the fields that move
            # when debug sections change size masked out; a corrupt fixed field must not
            # inherit a valid cubin's cached products.
            f.seek(0)
            hdr = bytearray(f.read(64))
            hdr[32:48] = b"\0" * 16       # e_phoff, e_shoff
            hdr[60:64] = b"\0" * 4        # e_shnum, e_shstrndx
            h.update(hdr)
            for sec in ELFFile(f).iter_sections():
                if _is_debug_section(sec.name):
                    continue
                if sec["sh_type"] == "SHT_NOBITS":
                    continue
                data = sec.data()
                h.update(sec.name.encode("utf-8", "replace"))
                h.update(b"\0")
                for field_ in ("sh_type", "sh_flags", "sh_info", "sh_link",
                               "sh_addralign"):
                    v = sec[field_]
                    h.update(str(v).encode())
                    h.update(b"\0")
                h.update(len(data).to_bytes(8, "little"))
                h.update(data)
                any_sec = True
        return h.hexdigest() if any_sec else None
    except Exception:
        return None


# (sha, decoder) -> (tables, errors), shared: consumers never mutate parse products.
_PLR_MEMO: "collections.OrderedDict[str, tuple]" = forksafe.fresh(collections.OrderedDict())
_PLR_MEMO_LOCK = forksafe.fresh(threading.Lock())
_PLR_MEMO_CAP = 4


def _decoder_tag() -> Optional[str]:
    """The identity tag of the nvdisasm a pass runs (rsi_core.nvdisasm), or None without one."""
    from rsi_core import nvdisasm as nvd
    try:
        return nvd.identity().tag
    except nvd.Unavailable:
        return None


def disasm_plr(cubin: str) -> Tuple[Dict[str, PlrTable], Dict[str, str]]:
    """Run and parse the liveness-oracle pass, memoised on non-debug content (an edit's orig
    and split cubins differ only in line tables). KSCOPE_PLR_MEMO=0 disables the memo."""
    key = None
    if os.environ.get("KSCOPE_PLR_MEMO", "1") != "0":
        key = _nondebug_sha(cubin)
        if key is not None:
            key = (key, _decoder_tag())
            with _PLR_MEMO_LOCK:
                hit = _PLR_MEMO.get(key)
                if hit is not None:
                    _PLR_MEMO.move_to_end(key)
            if hit is not None:
                return _copy_plr(hit)
    try:
        text = nvdisasm_raw(cubin, ("-c", "-plr", "-lrm", "narrow"))
    except DisasmError as e:
        return {}, {"*": "nvdisasm -plr failed: %s" % e.stderr.strip()[:300]}
    result = parse_plr(text)
    _add_branch_targets(cubin, result[0])
    if key is not None and not result[1]:
        with _PLR_MEMO_LOCK:
            _PLR_MEMO[key] = result
            while len(_PLR_MEMO) > _PLR_MEMO_CAP:
                _PLR_MEMO.popitem(last=False)
        # hand out a copy: flow embeds plr.regs by reference, and a shared object would let
        # one build corrupt the next one's tables
        return _copy_plr(result)
    return result


def _add_branch_targets(cubin: str, tables: Dict[str, PlrTable]) -> None:
    """Each section's jump-table targets, from the cubin's own records (never from nvdisasm's
    BRANCH_TARGETS annotation, which parse_disasm does not read as a target). Records that cannot
    be read give none, so their BRX stays unresolved."""
    try:
        with open(cubin, "rb") as f:
            code = nvinfo_tables.functions(f.read())
    except (OSError, ValueError):
        return
    for fn, t in tables.items():
        try:
            recs = nvinfo_tables.branch_targets(nvinfo_tables.records(code.get(fn, (b"", b""))[1]))
        except ValueError:
            continue
        # two records at one branch both list its targets
        t.branch_targets = {a: sorted({x for ts in lists for x in ts}) for a, lists in recs.items()}


def _copy_plr(entry):
    tables, errors = entry
    return ({fn: PlrTable(regs=list(t.regs),
                          rows={a: list(v) for a, v in t.rows.items()},
                          counts=dict(t.counts),
                          branch_targets={a: list(v) for a, v in t.branch_targets.items()})
             for fn, t in tables.items()}, dict(errors))


# CFG: exact edge rules mirroring sass_isa sass_sched/cfg.py; parsing is shared with sasstext.py.
BOUNDARY_ROOTS = sasstext.BOUNDARY_ROOTS
_INDIRECT_ROOTS = sasstext.INDIRECT_ROOTS
_CALL_ROOTS = sasstext.CALL_ROOTS

_LABEL_TGT_RE = re.compile(r"`\(\s*([^)\s]+)\s*\)")
_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_BSSY_RE = re.compile(r"^BSSY(?:\.\w+)*\s+B(\d+)\s*,")   # dotted forms accepted
_BREG_RE = re.compile(r"\bB(\d+)\b")
# an unguarded trap (PTX trap and brkpt both assemble to it; @PT and @UPT always run it)
_TRAP_RE = re.compile(r"^(?:@U?PT\s+)?BPT\.TRAP\b")


_root = sasstext.base_opcode


@dataclass
class Cfg:
    blocks: List[Tuple[int, int]]            # (start, end) idx ranges, end excl
    edges: List[Tuple[int, int, str]]        # (from_block, to_block, kind)
    block_of: List[int]                      # insn idx -> block id
    loop_headers: Set[int]                   # block ids
    entry_reachable: Dict[int, int]          # reachable block -> its entry (0 or a callee's)
    notes: Dict[str, int]                    # bra_unresolved / term_indirect
    labels_at: Dict[int, str]                # leader idx -> label name
    indirect_idx: List[int] = field(         # insn idx of every UNRESOLVED
        default_factory=list)                # indirect terminator (BRX/JMX/…)
    calls: List[Tuple[int, Optional[int]]] = field(  # (insn idx, callee block or None) of every
        default_factory=list)                # row read as a call (a label target only)
    indirect_calls: List[int] = field(       # insn idx of every relative call through a register,
        default_factory=list)                # whose callee may be any row


_CALL_REG_RE = re.compile(r"\bU?R\d+\b")   # a register among a call's operands (RZ, URZ are zero)


def _resolve_targets(sass: str, label_to_idx: Dict[str, int],
                     addr_to_idx: Dict[int, int], n: int) -> List[int]:
    """Resolved in-function targets of a boundary/BSSY insn in text order: label refs via the
    label map, hex literals via the address map."""
    out: List[int] = []
    for m in _LABEL_TGT_RE.finditer(sass):
        j = label_to_idx.get(m.group(1))
        if j is not None and 0 <= j < n:
            out.append(j)
    for m in _HEX_RE.finditer(sass):
        j = addr_to_idx.get(int(m.group(0), 16))
        if j is not None and 0 <= j < n:
            out.append(j)
    return out


def build_cfg(texts: List[str], addrs: List[int],
              label_to_idx: Dict[str, int],
              labels_at: Dict[int, str],
              branch_targets: Optional[Dict[int, List[int]]] = None) -> Cfg:
    """Basic blocks and edges per the sass_isa reference rules:

    * boundary roots end a block; leaders are 0, the row after a boundary and every resolved
      target of a boundary or BSSY (convergence points included);
    * taken edges only for BRA/JMP (unresolved: none, ``bra_unresolved``); RET/WARPSYNC
      literals are never followed;
    * guarded and ``.DIV`` branches keep a not-taken ``brft`` edge; a BRX/BRXU/JMX/JMXU takes an
      edge to each target its EIATTR_INDIRECT_BRANCH_TARGETS record lists (``branch_targets``, by
      address), and with no record, or a target on no row, none (``term_indirect``);
    * EXIT/RET/KILL have no successor unless guarded; WARPSYNC falls through (``sync``), CALL
      falls through (``call``) with no edge to the callee, which is entry-reachable when its call
      is, and a relative call through a register has no known callee (``indirect_calls``), while
      an absolute one lands in another function's section;
    * an unguarded BPT.TRAP falls through, since a debugger may resume a brkpt there (ptxas lays
      its continuation straight after it, sass_sched/CFG.md "Traps"), except right before a
      callee's entry. That exception is this module's own rule, which CFG.md does not state: a
      continuation straight after such a trap would be the next function's first row, so the trap
      ends its function and never returns. (The scheduler proves a trap never returns another way,
      through the barrier pairing that CFG.md describes.)
    * BSSY is not control flow; it pairs per B-register with the later BSYNC (``bsync``).
      BREAK is fall-through only: it leaves the wait set without transferring control
      (B300 silicon, see sass_sched/cfg.py);
    * RPO-retreating edges become ``back``; unreachable blocks are extra DFS roots."""
    n = len(texts)
    notes = {"bra_unresolved": 0, "term_indirect": 0}
    if n == 0:
        return Cfg([], [], [], set(), set(), notes, {})
    addr_to_idx = {a: i for i, a in enumerate(addrs)}
    # base_opcode reads a control row that can never transfer as a NOP: no block end, no edge
    roots = [_root(t) for t in texts]

    leaders = {0}
    tgt: List[Optional[int]] = [None] * n
    # a jump table's rows, when its record names rows of this listing only
    jump: Dict[int, List[int]] = {}
    for a, ts in (branch_targets or {}).items():
        i, rows = addr_to_idx.get(a), [addr_to_idx.get(t) for t in ts]
        if i is not None and rows and None not in rows and roots[i] in _INDIRECT_ROOTS:
            jump[i] = rows
            leaders.update(rows)
    bssy_tgt: Dict[str, Optional[int]] = {}
    pair_tgt: List[Optional[int]] = [None] * n
    call_tgt: List[Optional[int]] = [None] * n
    indirect_calls: List[int] = []          # in row order: a call ends its block, so each is one block's end
    for i, t in enumerate(texts):
        r = roots[i]
        body = sasstext.strip_guard(t)
        if r in BOUNDARY_ROOTS or r == "BSSY":
            if r != "BSSY" and i + 1 < n:
                leaders.add(i + 1)
            resolved = _resolve_targets(t, label_to_idx, addr_to_idx, n)
            leaders.update(resolved)
            if r in ("BRA", "JMP") and resolved:
                tgt[i] = resolved[-1]
            if r in _CALL_ROOTS:
                # the callee as the leaders resolve it, a label or an in-function hex offset
                # (CALL.REL 0x50); CALL.ABS 0x.. names an absolute address, so only a label there,
                # and a register operand anywhere (CALLU R8, CALL.REL R8 0x60, CALL.REL P0, R8
                # 0x60) makes the target depend on that register, so nothing (as barrier_flow.py
                # call_target reads it, except that RZ and URZ are zero, so the literal still names
                # the callee)
                op, _, ops = (body or "").partition(" ")
                if _CALL_REG_RE.search(_LABEL_TGT_RE.sub("", ops)):
                    resolved = []
                    # A relative call lands inside this listing, at a callee nothing names: nvcc's
                    # function pointer or virtual call, whose callees it lays out after the kernel. An
                    # absolute one lands in another function's own section, such as the __assertfail
                    # and vprintf behind assert and printf (has the measurement).
                    if ".ABS" not in op:
                        indirect_calls.append(i)
                elif ".ABS" in op:
                    resolved = [j for j in (label_to_idx.get(m.group(1))
                                            for m in _LABEL_TGT_RE.finditer(t))
                                if j is not None and 0 <= j < n]
                call_tgt[i] = resolved[-1] if resolved else None
        if r == "BSSY":
            m = _BSSY_RE.match(body)
            if m:
                res = _resolve_targets(t, label_to_idx, addr_to_idx, n)
                bssy_tgt[m.group(1)] = res[-1] if res else None
        elif r == "BSYNC":
            m = _BREG_RE.search(body)
            if m:
                pair_tgt[i] = bssy_tgt.get(m.group(1))

    starts = sorted(leaders)
    ends = starts[1:] + [n]
    callee_rows = {j for j in call_tgt if j is not None}
    block_of = [0] * n
    for b, (s, e) in enumerate(zip(starts, ends)):
        for i in range(s, e):
            block_of[i] = b

    edges_by_block: List[List[Tuple[int, str]]] = []
    indirect_idx: List[int] = []
    calls: List[Tuple[int, Optional[int]]] = []
    for b, (s, e) in enumerate(zip(starts, ends)):
        i = e - 1
        r = roots[i]
        # the shared fall-through rule (rsi_core.sass_text): a guard that may be false, a
        # predicate operand, !PT/!UPT, or .DIV/.CONV; @PT never falls through
        g = may_fall_through(texts[i], r)
        out: List[Tuple[int, str]] = []

        def ft(cls="ft"):
            if b + 1 < len(starts):
                out.append((b + 1, cls))

        if r not in BOUNDARY_ROOTS:
            if not (e in callee_rows and _TRAP_RE.match(texts[i])):
                ft()                         # block ended by a leader
        elif r in ("BRA", "JMP"):
            if not may_take(texts[i]):
                pass                         # @!PT BRA / BRA.U !UPT: never taken
            elif tgt[i] is not None:
                out.append((block_of[tgt[i]], "br"))
            else:
                notes["bra_unresolved"] += 1
            if g:
                ft("brft")                   # not-taken path
        elif r in _INDIRECT_ROOTS and not may_take(texts[i]):
            ft("brft")                       # never taken: the next row only
        elif r in _INDIRECT_ROOTS and i in jump:
            out.extend((block_of[j], "br") for j in jump[i])
            if g:
                ft("brft")
        elif r in _INDIRECT_ROOTS:
            notes["term_indirect"] += 1
            indirect_idx.append(i)           # target unknowable -> flow degraded
            if g:
                ft("brft")
        elif r in ("EXIT", "RET", "KILL"):
            if g:
                ft()
        elif r == "BREAK":
            ft()                             # no control transfer (above)
        elif r == "BSYNC":
            ft("bsync")
            if pair_tgt[i] is not None:
                out.append((block_of[pair_tgt[i]], "bsync"))
        elif r == "WARPSYNC":
            ft("sync")
        elif r in _CALL_ROOTS:
            ft("call")
            calls.append((i, block_of[call_tgt[i]] if call_tgt[i] is not None else None))
        else:                                # remaining boundary roots
            ft()
        edges_by_block.append(sorted(set(out)))

    nb = len(starts)
    rpo, _roots = _rpo_multi(nb, edges_by_block)
    rpos = {b: i for i, b in enumerate(rpo)}
    edges: List[Tuple[int, int, str]] = []
    loop_headers: Set[int] = set()
    for u in range(nb):
        outs = set()
        for v, k in edges_by_block[u]:
            if rpos[v] <= rpos[u]:           # RPO-retreating -> back edge
                loop_headers.add(v)
                k = "back"
            outs.add((v, k))
        edges.extend((u, v, k) for v, k in sorted(outs))

    # A call adds no edge, but its callee runs: the blocks reachable from block 0 over edges, and
    # from the callee of each call in a reachable block, each mapped to the entry (block 0 or that
    # callee's block) that first reaches it. A body nothing reaches stays detached.
    callees: Dict[int, List[int]] = collections.defaultdict(list)
    for i, cb in calls:
        if cb is not None:
            callees[block_of[i]].append(cb)
    entry_reach = {0: 0}
    work = [0]
    while work:
        u = work.pop()
        for v in [v for v, _k in edges_by_block[u] if v not in entry_reach]:
            entry_reach[v] = entry_reach[u]
            work.append(v)
        for v in [v for v in callees[u] if v not in entry_reach]:
            entry_reach[v] = v
            work.append(v)

    return Cfg(list(zip(starts, ends)), edges, block_of, loop_headers,
               entry_reach, notes, {i: labels_at[i] for i in starts
                                    if i in labels_at}, indirect_idx, calls, indirect_calls)


def _rpo_multi(nb: int, edges_by_block) -> Tuple[List[int], List[int]]:
    """Reverse postorder by iterative DFS from 0, then every unvisited block ascending."""
    seen = [False] * nb
    order: List[int] = []
    roots: List[int] = []
    for root in range(nb):
        if seen[root]:
            continue
        roots.append(root)
        seen[root] = True
        post: List[int] = []
        stack: List[Tuple[int, int]] = [(root, 0)]
        while stack:
            b, ei = stack[-1]
            outs = edges_by_block[b]
            if ei < len(outs):
                stack[-1] = (b, ei + 1)
                v = outs[ei][0]
                if not seen[v]:
                    seen[v] = True
                    stack.append((v, 0))
            else:
                stack.pop()
                post.append(b)
        order.extend(reversed(post))
    return order, roots



def _pack_csr_u32(lists):
    offs = array.array("I", [0])
    flat = array.array("I")
    cur = 0
    for lst in lists:
        if lst:
            flat.extend(lst)
            cur += len(lst)
        offs.append(cur)
    return offs, flat


def _u32_ptr(arr: array.array):
    if not arr:
        return ctypes.POINTER(ctypes.c_uint32)()
    return (ctypes.c_uint32 * len(arr)).from_buffer(arr)


def _u8_ptr(buf: bytes):
    if not buf:
        return ctypes.POINTER(ctypes.c_uint8)()
    return (ctypes.c_uint8 * len(buf)).from_buffer_copy(buf)


def _reaching_defs_py(cfg: Cfg, n: int, reads: List[List[int]],
                      writes: List[List[int]], predicated: List[bool],
                      is_call: List[bool]):
    """Reaching definitions with may-defs and CALL taint.

    A predicated write does not kill; CALL defines and kills nothing but taints every def in
    flight, so chains crossing it carry ``xcall``. Returns (raw_deps sorted by (use, def,
    regbit), xcall_indices, uses_without_def).

    A def is one (row, register) write, one bit of an int. The state is a pair of bitsets, P
    (plain) and T (crossed a CALL). Every row maps (P, T) to ``((P&a)|b, (T&e)|(P&f)|h)``, a
    form closed under composition, so each block's transfer is five ints computed once, and the
    worklist (the same least fixpoint as a per-row walk) costs a few big-int operations per
    visit instead of copying a dict of sets (11 s on a 26k-row megakernel, now well under 1 s).
    """
    nb = len(cfg.blocks)
    preds: Dict[int, List[int]] = {b: [] for b in range(nb)}
    succs: Dict[int, List[int]] = {b: [] for b in range(nb)}
    for u, v, _k in cfg.edges:
        preds[v].append(u)
        succs[u].append(v)

    # def ids grouped by register, so one register's defs are one contiguous run of bits
    by_reg: Dict[int, List[int]] = {}
    for i in range(n):
        if not is_call[i]:
            for r in writes[i]:
                by_reg.setdefault(r, []).append(i)
    def_row: List[int] = []
    bit_of: Dict[Tuple[int, int], int] = {}
    reg_lo: Dict[int, int] = {}
    reg_mask: Dict[int, int] = {}
    for r in sorted(by_reg):
        lo = len(def_row)
        reg_lo[r] = lo
        for i in by_reg[r]:
            bit_of[(i, r)] = len(def_row)
            def_row.append(i)
        reg_mask[r] = ((1 << (len(def_row) - lo)) - 1) << lo
    full = (1 << len(def_row)) - 1

    def step(i, a, b, e, f, h):
        """One row's transfer composed after (a, b, e, f, h)."""
        if is_call[i]:
            return 0, 0, e, f | a, h | b
        for r in writes[i]:
            g = 1 << bit_of[(i, r)]
            if predicated[i]:
                b |= g
            else:
                k = ~reg_mask[r]
                a, b, e, f, h = a & k, (b & k) | g, e & k, f & k, h & k
        return a, b, e, f, h

    summary = []
    for s, e_ in cfg.blocks:
        t = (full, 0, full, 0, 0)
        for i in range(s, e_):
            t = step(i, *t)
        summary.append(t)

    IN: List[Tuple[int, int]] = [(0, 0)] * nb
    OUT: List[Tuple[int, int]] = [(0, 0)] * nb
    work = collections.deque(range(nb))
    in_work = [True] * nb
    passes = 0
    while work:
        passes += 1
        if passes > nb * (2 * n + 4) + 1024:   # monotone lattice: belt+braces
            raise RuntimeError("reaching-defs: no fixpoint")
        b = work.popleft()
        in_work[b] = False
        p = t = 0
        for q in preds[b]:
            op, ot = OUT[q]
            p |= op
            t |= ot
        IN[b] = (p, t)
        a, bb, e, f, h = summary[b]
        new_out = ((p & a) | bb, (t & e) | (p & f) | h)
        if new_out != OUT[b]:
            OUT[b] = new_out
            for sb_ in succs[b]:
                if not in_work[sb_]:
                    work.append(sb_)
                    in_work[sb_] = True

    def ids(x: int, lo: int):
        """Def rows of the set bits of x, a register's run shifted down to bit 0."""
        out = []
        while x:
            low = x & -x
            out.append(def_row[lo + low.bit_length() - 1])
            x ^= low
        return out

    edges: Dict[Tuple[int, int, int], bool] = {}
    no_def: List[Tuple[int, int]] = []
    for b, (s, e_) in enumerate(cfg.blocks):
        p, t = IN[b]
        for i in range(s, e_):
            for r in reads[i]:
                m = reg_mask.get(r, 0)
                dp, dt = p & m, t & m
                if not (dp or dt):
                    no_def.append((i, r))
                    continue
                lo = reg_lo[r]
                for d in ids(dp >> lo, lo):
                    edges.setdefault((i, d, r), False)
                for d in ids(dt >> lo, lo):
                    edges[(i, d, r)] = True
            if is_call[i]:
                p, t = 0, t | p
                continue
            for r in writes[i]:
                g = 1 << bit_of[(i, r)]
                if predicated[i]:
                    p |= g
                else:
                    k = ~reg_mask[r]
                    p, t = (p & k) | g, t & k
    raw = sorted(edges)
    xcall = [k for k, key in enumerate(raw) if edges[key]]
    return [list(k) for k in raw], xcall, no_def


def _reaching_defs_native(cfg: Cfg, n: int, reads: List[List[int]],
                          writes: List[List[int]], predicated: List[bool],
                          is_call: List[bool]):
    lib = _kscope_native.library()
    nb = len(cfg.blocks)
    b_starts = array.array("I", (b[0] for b in cfg.blocks))
    b_ends = array.array("I", (b[1] for b in cfg.blocks))
    block_of = array.array("I", cfg.block_of) if len(cfg.block_of) == n else array.array("I", [0] * n)
    edge_u = array.array("I", (e[0] for e in cfg.edges))
    edge_v = array.array("I", (e[1] for e in cfg.edges))
    r_offs, r_flat = _pack_csr_u32(reads)
    w_offs, w_flat = _pack_csr_u32(writes)
    pred_b = bytes(1 if p else 0 for p in predicated)
    call_b = bytes(1 if c else 0 for c in is_call)
    unm_b = b"\x00" * n
    m_offs = array.array("I", [0] * (n + 1))
    empty_u32 = ctypes.POINTER(ctypes.c_uint32)()
    empty_u8 = ctypes.POINTER(ctypes.c_uint8)()

    h = _kscope_native.Handle(lib.ks_flow_free)
    try:
        lib.ks_compute_flow(
            n, nb, 0,
            _u32_ptr(b_starts), _u32_ptr(b_ends), _u32_ptr(block_of),
            _u32_ptr(edge_u), _u32_ptr(edge_v), len(cfg.edges),
            _u32_ptr(r_offs), _u32_ptr(r_flat), len(r_flat),
            _u32_ptr(w_offs), _u32_ptr(w_flat), len(w_flat),
            _u8_ptr(pred_b), _u8_ptr(call_b), _u8_ptr(unm_b),
            _u32_ptr(m_offs), empty_u32, empty_u8, 0,
            1, 0, h.ref,
        )
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_compute_flow returned no handle")
        s = lib.ks_flow_summary(h.ptr).contents
        if s.status == 2:
            raise RuntimeError("reaching-defs: no fixpoint")
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_compute_flow failed (status {s.status})")
        raw: List[List[int]] = []
        xcall: List[int] = []
        if s.raw_deps_len:
            raw_buf = ctypes.string_at(s.raw_deps_ptr, s.raw_deps_len * 16)
            for idx, (u, d, r, xc) in enumerate(struct.iter_unpack("<IIIB3x", raw_buf)):
                raw.append([u, d, r])
                if xc:
                    xcall.append(idx)
        if s.no_def_len:
            nd_buf = ctypes.string_at(s.no_def_ptr, s.no_def_len * 8)
            no_def = list(struct.iter_unpack("<II", nd_buf))
        else:
            no_def = []
        return raw, xcall, no_def
    finally:
        h.free()


def _reaching_defs(cfg: Cfg, n: int, reads: List[List[int]],
                   writes: List[List[int]], predicated: List[bool],
                   is_call: List[bool]):
    """Reaching definitions with may-defs and CALL taint."""
    return _kscope_native.run(
        "sassflow._reaching_defs",
        lambda: _reaching_defs_py(cfg, n, reads, writes, predicated, is_call),
        lambda: _reaching_defs_native(cfg, n, reads, writes, predicated, is_call),
        lambda a, b: None if a == b else f"reaching_defs differ (len {len(a[0])} vs {len(b[0])})",
    )



def _sb_deps(ctrl: List[Optional[List[int]]]
             ) -> Tuple[List[List[int]], List[List]]:
    """A wait on scoreboard k retires every outstanding producer of k (program order; cross-
    block edges are not path-exact). Index 6 is reserved: its edge is skipped and recorded as
    ``[idx, "reserved-barrier:6", "wb"|"rb"]``. Returns (edges, anomalies)."""
    outstanding: Dict[int, List[int]] = {k: [] for k in range(6)}
    edges: List[List[int]] = []
    anomalies: List[List] = []
    for i, c in enumerate(ctrl):
        if c is None:
            continue
        _stall, _y, wb, rb, wait, _reuse = c
        for k in range(6):
            if (wait >> k) & 1 and outstanding[k]:
                edges.extend([p, i, k] for p in outstanding[k])
                outstanding[k] = []
        for field_name, bar in (("wb", wb), ("rb", rb)):
            if bar == 7:
                continue                       # no scoreboard on this operand
            if bar not in outstanding:         # only 6 (reserved) reaches here
                anomalies.append([i, "reserved-barrier:%d" % bar, field_name])
                continue
            outstanding[bar].append(i)
    return edges, anomalies



def _reach_unkilled(cfg: Cfg, succs: Dict[int, List[int]], n: int, writes, predicated):
    """reach_unkilled(i, r, j): can row j be reached from row i along CFG edges without an unpredicated
    write of r? A block's scan is one bisect over r's write rows, and the search past the start's block
    is memoised on (block, r, j), which it alone depends on. Row by row, with a fresh search per query,
    this was quadratic on a function whose subroutine bodies the CFG leaves without exits: 118 s of
    compute_flow on a 32k-instruction kernel, 5 s now, with the same flow."""
    # rows of each register's unpredicated writes, ascending: a block's scan is one bisect
    kills: Dict[int, List[int]] = {}
    for k in range(n):
        if not predicated[k]:
            for r in writes[k]:
                kills.setdefault(r, []).append(k)
    beyond: Dict[Tuple[int, int, int], bool] = {}

    def reach_unkilled(i: int, r: int, j: int) -> bool:
        """Can row j be reached from row i along CFG edges without an unpredicated write of r?"""
        kr = kills.get(r, ())

        def scan(s: int, e: int) -> Tuple[bool, bool]:
            x = bisect.bisect_left(kr, s)
            k = kr[x] if x < len(kr) else n      # the first kill at or after s
            if s <= j < e and j <= k:
                return True, False
            return False, k >= e
        b0 = cfg.block_of[i]
        s0, e0 = cfg.blocks[b0]
        hit, alive = scan(i + 1, e0)
        if hit:
            return True
        if not alive:
            return False
        # what lies past b0 depends on (b0, r, j) alone, and a suspicious point's neighbours in
        # its block share all three
        key = (b0, r, j)
        got = beyond.get(key)
        if got is not None:
            return got
        seen: Set[int] = set()
        work = list(succs[b0])
        got = False
        while work:
            b = work.pop()
            if b in seen:
                continue
            seen.add(b)
            hit, alive = scan(*cfg.blocks[b])
            if hit:
                got = True
                break
            if alive:
                work.extend(succs[b])
        beyond[key] = got
        return got

    return reach_unkilled


def _liveness_check_py(cfg: Cfg, n: int, reads, writes, predicated,
                       mark_of: List[Dict[int, str]], unmarked: Set[int] = frozenset()):
    """Backward may-liveness from the oracle's R/W sets, checked against the oracle's marks,
    except at the ``unmarked`` rows: those the oracle leaves out (proved-dead pads, tail NOPs) and
    those of blocks nothing reaches, which never run. A pad between two functions falls through
    into the next one's live-in, which says nothing of the pad.

    ``oracle ⊆ computed`` is the invariant. An oracle-live point the fixpoint calls dead is
    occupancy when no read follows in its display interval, else suspicious; a suspicious
    point whose later read a CFG DFS reaches without an unpredicated rewrite is a confirmed
    failure, otherwise the oracle's convex program-order display (benign). ``computed ⊃
    oracle`` is expected precision loss (nvdisasm kills through complementary predicates and
    models CALL clobbers). Returns (computed_only, computed_only_ex, occ_benign, suspicious,
    suspicious_ex, confirmed)."""
    nb = len(cfg.blocks)
    succs: Dict[int, List[int]] = {b: [] for b in range(nb)}
    for u, v, _k in cfg.edges:
        succs[u].append(v)
    live_in: List[Set[int]] = [set() for _ in range(nb)]

    def transfer(out: Set[int], s: int, e: int) -> Set[int]:
        live = set(out)
        for i in range(e - 1, s - 1, -1):
            if not predicated[i]:
                live.difference_update(writes[i])
            live.update(reads[i])
        return live

    changed = True
    guard = 0
    while changed:
        changed = False
        guard += 1
        if guard > 2 * nb + 16:
            raise RuntimeError("liveness: no fixpoint")
        for b in range(nb - 1, -1, -1):
            out: Set[int] = set()
            for sb_ in succs[b]:
                out.update(live_in[sb_])
            new_in = transfer(out, *cfg.blocks[b])
            if new_in != live_in[b]:
                live_in[b] = new_in
                changed = True

    # One backward pass instead of a forward scan per query (quadratic at 16k rows):
    # follows[j][r] = next read row of r's interval from j, so read_follows(i, r) = follows[i+1][r].
    follows: List[Dict[int, Optional[int]]] = [dict() for _ in range(n + 1)]
    for j in range(n - 1, -1, -1):
        nxt = follows[j + 1]
        cur = follows[j]
        for r, m in mark_of[j].items():
            if m in ("v", "x"):
                cur[r] = j
            elif m == "^" and not predicated[j]:
                cur[r] = None
            else:
                cur[r] = nxt.get(r)

    def read_follows(i: int, r: int) -> Optional[int]:
        return follows[i + 1][r] if i + 1 <= n and r in follows[i + 1] \
            else None

    # covered, unless the mark is an unpredicated pure write
    olive: List[Set[int]] = [
        {r for r, m in mark_of[j].items() if m != "^" or predicated[j]}
        for j in range(n)]

    def o_live(j):
        return olive[j]

    reach_unkilled = _reach_unkilled(cfg, succs, n, writes, predicated)

    cn = occ = susp = confirmed = 0
    cn_ex: List[List[int]] = []
    susp_ex: List[List[int]] = []

    def compare(point_i, computed: Set[int], oracle: Set[int], side: int):
        nonlocal cn, occ, susp, confirmed
        for r in computed - oracle:
            cn += 1
            if len(cn_ex) < 20:
                cn_ex.append([point_i, r, side])
        for r in oracle - computed:
            j = read_follows(point_i, r)
            if j is None:
                occ += 1
            else:
                susp += 1
                conf = reach_unkilled(point_i, r, j)
                if conf:
                    confirmed += 1
                if len(susp_ex) < 20 or (conf and len(susp_ex) < 40):
                    susp_ex.append([point_i, r, j, 1 if conf else 0])

    for b, (s, e) in enumerate(cfg.blocks):
        out: Set[int] = set()
        for sb_ in succs[b]:
            out.update(live_in[sb_])
        live = set(out)
        for i in range(e - 1, s - 1, -1):
            live_after = set(live)
            if not predicated[i]:
                live.difference_update(writes[i])
            live.update(reads[i])
            # compare after-state only where i+1 is the real fall-through: the oracle is a
            # program-order display
            if i in unmarked:
                continue
            compare(i, live, o_live(i), 0)
            if i < e - 1 and i + 1 not in unmarked:
                compare(i, live_after, o_live(i + 1), 1)
    return cn, cn_ex, occ, susp, susp_ex, confirmed


_LIVENESS_MARK = {"^": 0, "v": 1, "x": 2, ":": 3}


def _liveness_check_native(cfg: Cfg, n: int, reads, writes, predicated,
                           mark_of: List[Dict[int, str]], unmarked: Set[int] = frozenset()):
    lib = _kscope_native.library()
    nb = len(cfg.blocks)
    b_starts = array.array("I", (b[0] for b in cfg.blocks))
    b_ends = array.array("I", (b[1] for b in cfg.blocks))
    block_of = array.array("I", cfg.block_of)
    edge_u = array.array("I", (e[0] for e in cfg.edges))
    edge_v = array.array("I", (e[1] for e in cfg.edges))
    r_offs, r_flat = _pack_csr_u32(reads)
    w_offs, w_flat = _pack_csr_u32(writes)
    pred_b = bytes(1 if p else 0 for p in predicated)
    call_b = b"\x00" * n
    unm_b = bytes(1 if i in unmarked else 0 for i in range(n))

    m_offs = array.array("I", [0])
    m_reg = array.array("I")
    m_kind = bytearray()
    cur = 0
    max_r = max((max(row) for row in reads if row), default=-1)
    max_w = max((max(row) for row in writes if row), default=-1)
    max_reg = max(max_r, max_w)
    for row_marks in mark_of:
        for r, mk in row_marks.items():
            m_reg.append(r)
            m_kind.append(_LIVENESS_MARK.get(mk, 3))
            if r > max_reg:
                max_reg = r
            cur += 1
        m_offs.append(cur)
    n_regs = max_reg + 1

    h = _kscope_native.Handle(lib.ks_flow_free)
    try:
        lib.ks_compute_flow(
            n, nb, n_regs,
            _u32_ptr(b_starts), _u32_ptr(b_ends), _u32_ptr(block_of),
            _u32_ptr(edge_u), _u32_ptr(edge_v), len(cfg.edges),
            _u32_ptr(r_offs), _u32_ptr(r_flat), len(r_flat),
            _u32_ptr(w_offs), _u32_ptr(w_flat), len(w_flat),
            _u8_ptr(pred_b), _u8_ptr(call_b), _u8_ptr(unm_b),
            _u32_ptr(m_offs), _u32_ptr(m_reg), _u8_ptr(bytes(m_kind)), len(m_reg),
            0, 1, h.ref,
        )
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_compute_flow returned no handle")
        s = lib.ks_flow_summary(h.ptr).contents
        if s.status == 3:
            raise RuntimeError("liveness: no fixpoint")
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_compute_flow failed (status {s.status})")
        cn_ex = [
            list(t) for t in struct.iter_unpack(
                "<III", ctypes.string_at(s.cn_ex_ptr, s.cn_ex_len * 12)
            )
        ] if s.cn_ex_len else []
        susp_ex = [
            list(t) for t in struct.iter_unpack(
                "<IIII", ctypes.string_at(s.susp_ex_ptr, s.susp_ex_len * 16)
            )
        ] if s.susp_ex_len else []
        return int(s.cn), cn_ex, int(s.occ), int(s.susp), susp_ex, int(s.confirmed)
    finally:
        h.free()


def _diff_liveness(py_res, nat_res) -> Optional[str]:
    if py_res == nat_res:
        return None
    # Compare scalar counts and exemplar contents (cn_ex set-order may differ on hash buckets)
    if (py_res[0], py_res[2], py_res[3], py_res[5]) != (nat_res[0], nat_res[2], nat_res[3], nat_res[5]):
        return f"counts differ: py={py_res} vs nat={nat_res}"
    if sorted(py_res[1]) != sorted(nat_res[1]) or sorted(py_res[4]) != sorted(nat_res[4]):
        return f"exemplars differ: py={py_res} vs nat={nat_res}"
    return None


def _liveness_check(cfg: Cfg, n: int, reads, writes, predicated,
                    mark_of: List[Dict[int, str]], unmarked: Set[int] = frozenset()):
    """Backward may-liveness from the oracle's R/W sets, checked against the oracle's marks."""
    return _kscope_native.run(
        "sassflow._liveness_check",
        lambda: _liveness_check_py(cfg, n, reads, writes, predicated, mark_of, unmarked),
        lambda: _liveness_check_native(cfg, n, reads, writes, predicated, mark_of, unmarked),
        _diff_liveness,
    )


_BUDGET_PER_2000 = 150 * 1024


def _flow_json_lengths_py(flow: dict) -> Tuple[int, int]:
    return len(json.dumps(flow)), len(json.dumps(flow["live"]))


def _flow_json_lengths_native(flow: dict, n: int, regs: List[str],
                              mark_of: List[Dict[int, str]], live_counts: List[int],
                              ctrl: List[Optional[List[int]]],
                              raw_deps: List[List[int]], xcall: List[int],
                              sb: List[List[int]]) -> Tuple[int, int]:
    lib = _kscope_native.library()
    reg_name_lens = array.array("I", (len(json.dumps(r)) - 2 for r in regs))
    m_offs = array.array("I", [0])
    m_reg = array.array("I")
    m_kind = bytearray()
    cur = 0
    for row_marks in mark_of:
        for r, mk in row_marks.items():
            m_reg.append(r)
            m_kind.append(_LIVENESS_MARK.get(mk, 3))
            cur += 1
        m_offs.append(cur)
    lc_arr = array.array("I", live_counts)
    has_ic = bytearray(n)
    ctrl_vals = array.array("I", [0] * (6 * n))
    for i, c in enumerate(ctrl):
        if c is not None:
            has_ic[i] = 1
            base = i * 6
            ctrl_vals[base:base + 6] = array.array("I", c)

    raw_buf = bytearray(len(raw_deps) * 16)
    xset = set(xcall)
    for k, (u, d, r) in enumerate(raw_deps):
        struct.pack_into("<IIIB3x", raw_buf, k * 16, u, d, r, 1 if k in xset else 0)
    sb_arr = array.array("I")
    for p, i, k in sb:
        sb_arr.extend((p, i, k))

    out_7 = ctypes.c_uint64()
    out_live = ctypes.c_uint64()
    raw_c = (_kscope_native.CKsRawDep * len(raw_deps)).from_buffer(raw_buf) if raw_deps else ctypes.POINTER(_kscope_native.CKsRawDep)()
    rc = lib.ks_flow_arrays_json_len(
        n, len(regs), _u32_ptr(reg_name_lens),
        _u32_ptr(m_offs), _u32_ptr(m_reg), _u8_ptr(bytes(m_kind)), len(m_reg),
        _u32_ptr(lc_arr), _u8_ptr(bytes(has_ic)), _u32_ptr(ctrl_vals),
        raw_c, len(raw_deps),
        _u32_ptr(sb_arr), len(sb),
        ctypes.byref(out_7), ctypes.byref(out_live),
    )
    if rc != 0:
        raise RuntimeError(f"libtracedec: ks_flow_arrays_json_len failed (rc {rc})")
    small = dict(flow)
    for k in ("ctrl", "live", "live_counts", "rw", "raw_deps", "raw_deps_xcall", "sb_deps"):
        small[k] = 0
    nbytes = len(json.dumps(small)) - 7 + int(out_7.value)
    return nbytes, int(out_live.value)


def compute_flow(insns: List[Insn], plr: Optional[PlrTable],
                 plr_error: Optional[str] = None,
                 func: str = "?") -> Tuple[Optional[dict], List[str]]:
    """The ``flow`` dict for one function of the split cubin -> (flow, notes), or
    (None, [note]) on any anomaly. ``insns`` come from ``nvtools.disasm(cubin,
    include_labels=True, encodings=True)``; ``plr`` from :func:`disasm_plr`."""
    notes: List[str] = []
    real = [i for i in insns if i.label is None]
    n = len(real)
    if n == 0:
        return None, ["sassflow[%s]: no instructions — no flow" % func]
    if plr is None:
        return None, ["sassflow[%s]: -plr oracle unavailable (%s) — no flow"
                      % (func, plr_error or "section missing from -plr output")]

    label_to_idx: Dict[str, int] = {}
    labels_at: Dict[int, str] = {}
    pend: List[str] = []
    k = 0
    for rec in insns:
        if rec.label is not None:
            pend.append(rec.label)
            continue
        for name in pend:
            label_to_idx[name] = k
            labels_at[k] = name              # last label before the insn wins
        pend = []
        k += 1
    for name in pend:
        label_to_idx[name] = n               # trailing label = one past the end

    texts = [i.sass for i in real]
    addrs = [i.addr for i in real]
    if [i.idx for i in real] != list(range(n)):
        return None, ["sassflow[%s]: non-contiguous instruction idx" % func]

    # Join the oracle by address. -plr covers the rows inside function symbols, so it leaves out
    # NOP padding outside them: a contiguous tail past the function's .size, and the pads a
    # composed kernel puts between its copied functions. A pad row is tolerated only when it is a
    # literal NOP that nothing reaches: its block is not the entry, no edge enters it (so the row
    # before it cannot fall through) and no call lands in it, and no label sits on it, since
    # nvdisasm labels every branch target, a BRX's jump-table targets included. A transfer with no
    # known target (a BRX or JMX without its jump-table record, a relative call through a register)
    # may land on a pad, so with one the pads are refused, and no block is proved unreachable. The
    # tail is still tolerated: it is ptxas's own padding after the function's last row, the flow is
    # already labelled degraded-indirect, and refusing it would leave every compiled function with
    # such a transfer without a flow (test_flow_with_its_jump_table_record_is_exact).
    cfg = build_cfg(texts, addrs, label_to_idx, labels_at, plr.branch_targets)
    unresolved = sorted(cfg.indirect_idx + cfg.indirect_calls)
    missing = [i for i, a in enumerate(addrs) if a not in plr.rows]
    extra = sorted(set(plr.rows) - set(addrs))
    plr_tail_nops = 0
    while (plr_tail_nops < len(missing) and missing[-1 - plr_tail_nops] == n - 1 - plr_tail_nops
           and texts[n - 1 - plr_tail_nops] == "NOP"):
        plr_tail_nops += 1
    pads = missing[:len(missing) - plr_tail_nops]
    entered = ({0} | {v for _u, v, _k in cfg.edges}
               | {b for _i, b in cfg.calls if b is not None})
    pads_ok = all(texts[i] == "NOP" and i not in labels_at and cfg.block_of[i] not in entered
                  for i in pads)
    if extra or not pads_ok:
        return None, ["sassflow[%s]: -plr join mismatch (%d SASS rows without "
                      "oracle marks%s, %d oracle rows without SASS)"
                      % (func, len(missing),
                         "" if pads_ok else " (not a trailing or unreachable NOP pad)",
                         len(extra))]
    if pads and unresolved:
        return None, ["sassflow[%s]: -plr join refused (pad_may_run): %d NOP pad row(s) have no "
                      "oracle marks, and the transfer(s) at %s have no known target, so a pad "
                      "may run" % (func, len(pads), ", ".join("%#x" % addrs[i] for i in unresolved))]

    regs = plr.regs
    mark_of: List[Dict[int, str]] = [dict(plr.rows.get(a, ())) for a in addrs]
    rw = [sorted([ci, _MARK_CODE[m]] for ci, m in mark_of[i].items()
                 if m in _MARK_CODE) for i in range(n)]
    live_counts = [plr.counts.get(a, 0) for a in addrs]
    # A block nothing reaches never runs, so the liveness check compares nothing on its rows,
    # whatever nvdisasm's program-order display shows across them (a composed kernel's pads between
    # functions, ptxas's self-loop after a function's last row). Only a complete CFG proves it. The
    # live column keeps nvdisasm's own count there, as kbox sass disasm prints it
    # (test_live_column_parity). A transfer with no known target may reach any block, so then none
    # is proved unreachable.
    unreachable_blocks = [] if unresolved else sorted(
        b for b in range(len(cfg.blocks)) if b not in cfg.entry_reachable)
    dead = {i for b in unreachable_blocks for i in range(*cfg.blocks[b])}
    reads = [[ci for ci, m in mark_of[i].items() if m in ("v", "x")]
             for i in range(n)]
    writes = [[ci for ci, m in mark_of[i].items() if m in ("^", "x")]
              for i in range(n)]
    # one pass over the marks (scanning every cell was 4.3M probes at 16k rows)
    runs_by_ci: Dict[int, List[List[int]]] = {}
    for i in range(n):
        for ci in mark_of[i]:
            runs = runs_by_ci.get(ci)
            if runs is None:
                runs_by_ci[ci] = [[i, i]]
            elif runs[-1][1] == i - 1:
                runs[-1][1] = i
            else:
                runs.append([i, i])
    live: Dict[str, List[List[int]]] = {
        name: runs_by_ci[ci] for ci, name in enumerate(regs)
        if ci in runs_by_ci}

    ctrl = [decode_ctrl(i.ic) for i in real]
    missing_ic = sum(1 for c in ctrl if c is None)
    if missing_ic:
        notes.append("sassflow[%s]: %d/%d rows without encodings — their "
                     "ctrl is null" % (func, missing_ic, n))

    predicated = [t.startswith("@") for t in texts]
    is_call = [_root(t) in _CALL_ROOTS for t in texts]

    # CALL is opaque: its write marks are not defs, but are counted.
    call_write_marks = sum(len(writes[i]) for i in range(n) if is_call[i])
    rd_writes = [([] if is_call[i] else writes[i]) for i in range(n)]
    raw_deps, xcall, no_def = _reaching_defs(
        cfg, n, reads, rd_writes, predicated, is_call)

    # A use with no reaching def is fine when its register is oracle-live into the entry that
    # reaches its block (the kernel's, or a callee's, whose caller set it), but only in reachable
    # blocks; detached blocks report it (reachable=0).
    @functools.lru_cache(maxsize=None)
    def entry_live(b: int) -> frozenset:
        s = cfg.blocks[b][0]
        return frozenset(r for r, m in mark_of[s].items() if m != "^" or predicated[s])

    uses_wo_def: List[List[int]] = []
    for i, r in no_def:
        entry = cfg.entry_reachable.get(cfg.block_of[i])
        if entry is not None and r in entry_live(entry):
            continue                         # legit: the entry value reaches here
        uses_wo_def.append([i, r, 0 if entry is None else 1])
    if unreachable_blocks:
        notes.append("sassflow[%s]: %d block(s) unreachable from the entry and every call — their "
                     "unexplained register uses are reported (reachable=0), not "
                     "exempted as entry-live" % (func, len(unreachable_blocks)))

    sb, sb_anomalies = _sb_deps(ctrl)

    cn, cn_ex, occ, susp, susp_ex, confirmed = _liveness_check(
        cfg, n, reads, writes, predicated, mark_of, set(missing) | dead)

    # An unresolved BRX/JMX, or a relative call through a register, leaves the CFG incomplete: flag
    # the branches' addresses, label def-use and liveness degraded, and treat display-convex points
    # as unverifiable.
    indirect_addrs = [addrs[i] for i in cfg.indirect_idx]
    call_addrs = [addrs[i] for i in cfg.indirect_calls]
    degraded = bool(unresolved)
    display_convex = susp - confirmed
    if call_addrs:
        notes.append("sassflow[%s]: %d relative call(s) through a register at %s — the callee may be "
                     "any row, so def-use/liveness are downgraded to degraded-indirect and no block is "
                     "proved unreachable" % (func, len(call_addrs), ", ".join("%#x" % a for a in call_addrs)))
    if indirect_addrs:
        notes.append("sassflow[%s]: %d unresolved indirect branch(es) at %s — "
                     "CFG incomplete; def-use/liveness downgraded to "
                     "degraded-indirect (flags.indirect_branch_unresolved)"
                     % (func, len(indirect_addrs),
                        ", ".join("%#x" % a for a in indirect_addrs)))

    flags: dict = {}
    if indirect_addrs:
        flags["indirect_branch_unresolved"] = indirect_addrs
    if unreachable_blocks:
        flags["unreachable_blocks"] = unreachable_blocks
    if sb_anomalies:
        flags["reserved_barriers"] = sb_anomalies

    flow = {
        "schema": SCHEMA,
        "sources": SOURCES,
        "blocks": [{"id": b, "first": s, "last": e - 1,
                    "label": cfg.labels_at.get(s),
                    "loop_header": b in cfg.loop_headers}
                   for b, (s, e) in enumerate(cfg.blocks)],
        "edges": [list(e) for e in cfg.edges],
        # every row the CFG reads as a call and its callee's block (None: not a label in the
        # function); the edges cannot say, since a call's continuation edge may be relabelled back
        "calls": [[i, b] for i, b in cfg.calls],
        "cfg_notes": {"bra_unresolved": cfg.notes["bra_unresolved"],
                      "term_indirect": cfg.notes["term_indirect"],
                      "missing_ic": missing_ic},
        "ctrl": ctrl,
        "regs": regs,
        "live": live,
        "live_counts": live_counts,
        "rw": rw,
        "raw_deps": raw_deps,
        "raw_deps_xcall": xcall,
        "sb_deps": sb,
        "flags": flags,
        "validation": {
            "plr_rows_joined": n - len(missing),
            "plr_tail_nops": plr_tail_nops,
            "plr_dead_pads": len(pads),
            "uses_without_def": uses_wo_def[:200],
            "uses_without_def_total": len(uses_wo_def),
            "unreachable_blocks": unreachable_blocks,
            "dataflow_mode": "degraded-indirect" if degraded else "exact",
            # our fixpoint covers every oracle-live point with a kill-free reachable read;
            # an incomplete CFG cannot support the claim
            "computed_liveness_superset_ok": confirmed == 0 and not degraded,
            "oracle_only_confirmed": confirmed,
            # In degraded mode read_follows misses reads across the unmodelled back edge, so
            # both benign buckets fold into unverifiable-indirect.
            "oracle_only_display_convex": 0 if degraded else display_convex,
            "oracle_only_occupancy": 0 if degraded else occ,
            "oracle_only_unverifiable_indirect": (occ + display_convex)
                                                 if degraded else 0,
            "oracle_only_exemplars": susp_ex,   # [i, regbit, read_row, confirmed]
            "computed_only": cn,
            "computed_only_exemplars": cn_ex,
            "call_write_marks_ignored": call_write_marks,
        },
    }

    # Over budget, drop the live intervals only when that brings the flow under budget;
    # otherwise ship it intact rather than lose data for nothing.
    budget = int(_BUDGET_PER_2000 * max(1.0, n / 2000.0))
    nbytes, live_bytes = _kscope_native.run(
        "sassflow.flow_json_len",
        lambda: _flow_json_lengths_py(flow),
        lambda: _flow_json_lengths_native(flow, n, regs, mark_of, live_counts, ctrl, raw_deps, xcall, sb),
        lambda a, b: None if a == b else f"json_len differ: py={a} vs nat={b}",
    )
    if nbytes > budget:
        without_live = nbytes - live_bytes + 2
        if without_live <= budget:
            flow["live"] = {}
            flow["validation"]["live_dropped_for_size"] = True
            notes.append("sassflow[%s]: flow %d B over the %d B budget — "
                         "live intervals dropped (live_counts + rw kept)"
                         % (func, nbytes, budget))
        else:
            # shipped whole, so the reader loses nothing; the artifact's growth bound is checked
            # at build time
            flow["validation"]["size_over_budget"] = [nbytes, budget]
    return flow, notes
