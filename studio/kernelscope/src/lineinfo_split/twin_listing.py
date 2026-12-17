"""A twin cubin's ``nvdisasm -gi -hex`` listing, rendered from its twin's listing and both cubins'
bytes, byte-identical to nvdisasm's own; or None, and the caller runs the real pass.

A build compiles its kernel twice, the original and the split (each statement on its own line).
When every non-debug ELF section of the two is byte-identical (check_twins: "twins"), the only
parts of their -gi -hex listings that differ are the ``//## File ...`` line-info rows in code
sections, which come from ``.debug_line``, and the byte dumps of the debug sections themselves.
render_listing re-derives both from the other twin's bytes, so a build runs one real -gi pass
instead of two: the split's, from which the original is rendered, or, when an unsplit first view
already listed the original, the original's, from which the split is rendered. Anything it does
not fully understand raises Refuse, and render_listing returns None.

This is not a proof from the bytes. The instruction lines are the other twin's, from byte-identical
code sections, but the rows and dumps follow the rules below, which were learned from nvdisasm's
output: a line table of a shape no test or sweep met could print otherwise. So nvtools checks every
rendering against nvdisasm's own pass of the rendered cubin before anything but a build's first
view reads it, and replaces and reports one that differs (nvtools_disasm._twin_rendering).

The printing rules, against CUDA 13.4 nvdisasm (tests/test_twin_listing.py proves them on real
cubins, byte for byte):

* Rows come from ``.debug_line`` (DWARF 2 from CUDA 13.4, DWARF 3 from 13.5, whose
  set_prologue_end prints nothing). ``.nv_debug_line_sass`` (SASS to PTX lines) is only
  dumped. Each sequence starts with one DW_LNE_set_address relocated (R_CUDA_64) against a kernel
  symbol at offset 0 of its ``.text.*`` section and ends at the section's end.
* NVIDIA's extended opcode 0x90 (ULEB a, ULEB b) sets the inline context of the rows that follow
  until changed: a is the 1-based index, within the sequence, of the inlined-at row, b a
  .debug_str offset (the inlined function's name, never printed); (0, 0) clears it.
* An instruction gets a block when its address has rows. The block is the inline chain of the
  LAST row at that address, innermost first: ``\\t//## File "F", line N inlined at "G", line M``
  for each frame inlined somewhere, then ``\\t//## File "G", line M`` for the frame inlined
  nowhere. File spelling is include_directories[dir - 1] + "/" + name.
* nvdisasm prints the block only when the innermost frame's (file, line) differs from the last
  printed block's innermost (file, line). A change further down the chain alone prints nothing.
  The last key carries over instructions without rows, labels and section boundaries.
* The block sits right before the instruction line, after any label.
* A dumped debug section prints ``        /*%04x*/ \\t.byte\\t0x.., ...`` lines of up to 16
  bytes; a line is cut short before a relocation, which prints as one ``.dword\\t<target>`` line
  covering 8 bytes, and the next line restarts from there (no realignment).

Stdlib only.
"""
from __future__ import annotations

import bisect
import re
import struct
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

from rsi_core import cudaparsers_native as _cp_native
from rsi_core.elf_sections import sections as elf_sections


class Refuse(Exception):
    """A shape this renderer does not know; the caller runs the real pass."""


# --------------------------------------------------------------------------- ELF

SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_RELA = 4
SHT_NOBITS = 8
SHT_REL = 9
SHT_MERC_RELA = 0x70000082      # Mercury's relocation sections (.nv.merc.rela.*)
SHT_MERC_SYMTAB = 0x70000085    # Mercury's symbol table
SHF_EXECINSTR = 0x4
SHF_INFO_LINK = 0x40            # sh_info holds a section's index
SHF_MERC = 0x10000000           # set on every Mercury (.nv.merc.*) section
STT_FUNC = 2
STT_SECTION = 3
R_CUDA_64 = 2
R_CUDA_UNUSED_CLEAR64 = 73


@dataclass(slots=True)
class Section:
    index: int
    name: str
    type: int
    flags: int
    offset: int
    size: int
    link: int
    info: int
    align: int
    entsize: int
    data: bytes
    addr: int = 0


@dataclass(slots=True)
class Symbol:
    index: int
    name: str
    info: int
    other: int
    shndx: int
    value: int
    size: int

    @property
    def type(self) -> int:
        return self.info & 0xF


@dataclass(slots=True)
class Reloc:
    offset: int
    sym: int
    type: int
    addend: Optional[int]     # None for SHT_REL, whose addend is the relocated bytes


@dataclass
class Elf:
    data: bytes
    sections: List[Section]
    by_name: Dict[str, Section]
    symbols: List[Symbol]          # of .symtab, the one the .rela.* sections link to
    relocs: Dict[int, List[Reloc]] = field(default_factory=dict)  # target section -> relocs


def _cstr(b: bytes, off: int) -> str:
    return b[off:b.index(b"\0", off)].decode("utf-8", "surrogateescape")


def read_elf(b: bytes) -> Elf:
    """Sections, .symtab symbols and SHT_RELA/SHT_REL relocations of a 64-bit LE cubin. Bytes it
    cannot read raise Refuse."""
    try:
        return _read_elf(b, _section_table(b))
    except (LookupError, ValueError, struct.error) as e:
        raise Refuse(f"unreadable ELF ({type(e).__name__}: {e})") from e


def _section_table(b: bytes) -> List[Section]:
    """The section headers of a 64-bit LE cubin, names resolved, without any section's data. A
    table that is not plain (64-byte entries and a plain count), a header that points outside the
    file, a NOBITS name table, or a name outside the section name table raises Refuse."""
    try:
        raw = elf_sections(b, plain=True)
    except ValueError as e:
        raise Refuse(str(e)) from None
    for i, s in enumerate(raw):
        if s.type != SHT_NOBITS and s.offset + s.size > len(b):
            raise Refuse(f"section {i} runs past the file")
    if raw[struct.unpack_from("<H", b, 0x3E)[0]].type == SHT_NOBITS:
        raise Refuse("the section name table has no bytes")
    return [Section(i, s.name, s.type, s.flags, s.offset, s.size, s.link, s.info, s.addralign,
                    s.entsize, b"", s.addr) for i, s in enumerate(raw)]


def _read_elf(b: bytes, sections: List[Section]) -> Elf:
    """_read_elf_py's Elf, natively or not as CUDAPARSERS_NATIVE says."""
    return _cp_native.choose("twin_listing._read_elf", lambda: _read_elf_native(b, sections),
                             lambda: _read_elf_py(b, sections))


def _read_elf_native(b: bytes, sections: List[Section]):
    """_read_elf_py's Elf with its symbols and relocations read by cudaparsers_ffi
    (cudaparsers/ffi/src/twin_elf.rs), or REFUSED where the original raises. The section bytes and
    the by-name map are built here as the original builds them."""
    _cp_native.library()        # in mode 1 a missing library raises here, before any REFUSED
    by_name: Dict[str, Section] = {}
    for s in sections:
        if s.type != SHT_NOBITS:
            s.data = b[s.offset:s.offset + s.size]
        if s.name in by_name and s.name:
            return _cp_native.REFUSED       # "two sections named ..."
        by_name[s.name] = s
    table = b"".join(struct.pack("<4I3Q", s.type, s.link, s.info, 0, s.offset, s.size, s.entsize)
                     for s in sections)

    def elf(got) -> Elf:
        syms, rels = got
        symbols = [Symbol(i, b[start:end].decode("utf-8", "surrogateescape"), inf, oth, shn, val, sz)
                   for i, (start, end, inf, oth, shn, val, sz) in enumerate(syms)]
        relocs = {target: [Reloc(o, sym, t, a if rela else None) for o, sym, t, a in entries]
                  for target, rela, entries in rels}
        return Elf(b, sections, by_name, symbols, relocs)
    return _cp_native.converted(_cp_native.twin_elf_tables(b, table), elf)


def _read_elf_py(b: bytes, sections: List[Section]) -> Elf:
    by_name: Dict[str, Section] = {}
    for s in sections:
        if s.type != SHT_NOBITS:
            s.data = b[s.offset:s.offset + s.size]
        if s.name in by_name and s.name:
            raise Refuse(f"two sections named {s.name}")
        by_name[s.name] = s
    symtabs = [s for s in sections if s.type == SHT_SYMTAB]
    if len(symtabs) != 1:
        raise Refuse(f"{len(symtabs)} SHT_SYMTAB sections")
    st = symtabs[0]
    strtab = sections[st.link].data
    symbols = [Symbol(i, _cstr(strtab, nm), inf, oth, shn, val, sz)
               for i, (nm, inf, oth, shn, val, sz) in enumerate(struct.iter_unpack("<IBBHQQ", st.data[:st.size // 24 * 24]))]
    elf = Elf(b, sections, by_name, symbols)
    for s in sections:
        if s.type not in (SHT_RELA, SHT_REL):
            continue
        es = 24 if s.type == SHT_RELA else 16
        if s.link != st.index or s.entsize != es or s.size % es:
            raise Refuse(f"unexpected relocation section {s.name}")
        if s.info in elf.relocs:
            raise Refuse(f"two relocation sections for section {s.info}")
        # SHT_REL: the addend is implicit, in the relocated bytes
        rel = [Reloc(e[0], e[1] >> 32, e[1] & 0xFFFFFFFF, e[2] if es == 24 else None)
               for e in struct.iter_unpack("<QQq" if es == 24 else "<QQ", s.data)]
        if any(r.sym >= len(symbols) for r in rel):
            raise Refuse(f"relocation in {s.name} names a symbol past the table")
        elf.relocs[s.info] = rel
    return elf


# --------------------------------------------------------------------------- .debug_line


@dataclass
class LineSeq:
    function: str                  # the symbol DW_LNE_set_address is relocated against
    # rows as (address, file, line, column, is_stmt, ctx, end_sequence); address is relative to
    # the function symbol, ctx is the 0x90 marker in effect: (1-based inlined-at row, .debug_str
    # offset), or None
    rows: List[tuple]


@dataclass
class LineUnit:
    include_dirs: List[str]
    files: List[Tuple[str, int]]   # (name, directory index)
    sequences: List[LineSeq]


def _uleb(d: bytes, p: int) -> Tuple[int, int]:
    r = s = 0
    while True:
        if p >= len(d):
            raise Refuse("ULEB128 runs past the end")
        c = d[p]
        p += 1
        r |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            return r, p
        if s > 63:
            raise Refuse("ULEB128 too long")


def _sleb(d: bytes, p: int) -> Tuple[int, int]:
    r = s = 0
    while True:
        if p >= len(d):
            raise Refuse("SLEB128 runs past the end")
        c = d[p]
        p += 1
        r |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            return (r - (1 << s) if c & 0x40 else r), p
        if s > 63:
            raise Refuse("SLEB128 too long")


# standard_opcode_lengths by line table version, as nvcc writes them: CUDA 13.4 writes DWARF 2
# (opcode_base 10), CUDA 13.5 DWARF 3 (opcode_base 13: set_prologue_end, set_epilogue_begin and
# set_isa added), with the same header fields otherwise.
_OPCODE_LENGTHS = {2: [0, 1, 1, 1, 1, 0, 0, 0, 1], 3: [0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]}


def decode_line_units(elf: Elf, sec_name: str = ".debug_line") -> List[LineUnit]:
    """Every unit of a DWARF 2 or 3 line section, each sequence bound to the function symbol its
    one DW_LNE_set_address is relocated against. Refuses opcodes and shapes it does not know:
    DWARF 4+, a header other than nvcc's, define_file, basic_block, set_epilogue_begin, set_isa,
    vendor ops other than 0x90, a set_address without exactly one R_CUDA_64 relocation to a
    function, a missing end_sequence."""
    sec = elf.by_name.get(sec_name)
    if sec is None:
        return []
    relocs = {r.offset: r for r in elf.relocs.get(sec.index, [])}
    if len(relocs) != len(elf.relocs.get(sec.index, [])):
        raise Refuse("two relocations at one offset")
    return _cp_native.choose("twin_listing.decode_line_units",
                             lambda: _decode_line_units_native(elf, sec.data, relocs),
                             lambda: _decode_line_units_py(elf, sec.data, relocs))


def _decode_line_units_native(elf: Elf, d: bytes, relocs: Dict[int, Reloc]):
    """_decode_line_units_py's units through cudaparsers_ffi (cudaparsers/ffi/src/twin_lines.rs), or
    the port's REFUSED (where the original raises) or OUTSIDE."""
    rels = list(relocs.values())
    syms = [elf.symbols[r.sym] if 0 <= r.sym < len(elf.symbols) else None for r in rels]
    packed = b"".join(
        struct.pack("<QqIBBxx", r.offset, r.addend or 0, r.type,
                    (r.addend is not None) | bool(s and s.name) << 1 | (s is None) << 2, s.type if s else 0)
        for r, s in zip(rels, syms))

    def units(got) -> List[LineUnit]:
        return [LineUnit([d[s:e].decode("utf-8", "surrogateescape") for s, e in dirs],
                         [(d[s:e].decode("utf-8", "surrogateescape"), di) for s, e, di in files],
                         [LineSeq(syms[k].name, rows) for k, rows in seqs])
                for dirs, files, seqs in got]
    return _cp_native.converted(_cp_native.twin_line_units(d, packed), units)


def _decode_line_units_py(elf: Elf, d: bytes, relocs: Dict[int, Reloc]) -> List[LineUnit]:
    used = 0
    units: List[LineUnit] = []
    pos = 0
    while pos < len(d):
        if pos + 15 > len(d):
            raise Refuse("line unit header runs past the section")
        ulen, ver, hlen = struct.unpack_from("<IHI", d, pos)
        end = pos + 4 + ulen
        if ulen >= 0xFFFFFFF0 or end > len(d):
            raise Refuse("line unit length")
        lengths = _OPCODE_LENGTHS.get(ver)
        if lengths is None:
            raise Refuse(f"line table version {ver}")
        prog = pos + 10 + hlen
        min_inst, def_stmt, line_base, line_range, opcode_base = struct.unpack_from("<BBbBB", d, pos + 10)
        if min_inst == 0 or line_range == 0 or opcode_base != len(lengths) + 1:
            raise Refuse(f"line header min_inst={min_inst} line_range={line_range} opcode_base={opcode_base}")
        p = pos + 15
        if list(d[p:p + len(lengths)]) != lengths:
            raise Refuse(f"standard_opcode_lengths {list(d[p:p + len(lengths)])}")
        p += len(lengths)
        dirs: List[str] = []
        while True:
            if p >= end:
                raise Refuse("include_directories run past the unit")
            if d[p] == 0:
                p += 1
                break
            q = d.index(b"\0", p)
            dirs.append(d[p:q].decode("utf-8", "surrogateescape"))
            p = q + 1
        files: List[Tuple[str, int]] = []
        while True:
            if p >= end:
                raise Refuse("file_names run past the unit")
            if d[p] == 0:
                p += 1
                break
            q = d.index(b"\0", p)
            name = d[p:q].decode("utf-8", "surrogateescape")
            di, p = _uleb(d, q + 1)
            _mtime, p = _uleb(d, p)
            _size, p = _uleb(d, p)
            files.append((name, di))
        if p > prog or any(d[p:prog]):
            # nvcc pads the header with zero bytes up to header_length; anything else is unknown
            raise Refuse(f"line program starts at {prog:#x}, header ends at {p:#x}")
        seqs: List[LineSeq] = []
        p = prog
        const_add = ((255 - opcode_base) // line_range) * min_inst
        # sequence state, in locals for speed
        address, file, line, column, is_stmt, ctx = 0, 1, 1, 0, bool(def_stmt), None
        rows: List[tuple] = []
        func: Optional[str] = None
        touched = False
        while p < end:
            op = d[p]
            p += 1
            if op >= opcode_base:      # special opcode: advance address and line, add a row
                adj = op - opcode_base
                address += (adj // line_range) * min_inst
                line += line_base + adj % line_range
                rows.append((address, file, line, column, is_stmt, ctx, False))
                touched = True
            elif op == 0:
                ln, p = _uleb(d, p)
                if ln == 0 or p + ln > end:
                    raise Refuse("extended opcode with length 0 or past the unit")
                sub = d[p]
                if sub == 1:
                    if ln != 1 or func is None:
                        raise Refuse("end_sequence with operands, or without set_address")
                    rows.append((address, file, line, column, is_stmt, ctx, True))
                    seqs.append(LineSeq(func, rows))
                    address, file, line, column, is_stmt, ctx = 0, 1, 1, 0, bool(def_stmt), None
                    rows, func, touched = [], None, False
                    p += ln
                    continue
                if sub == 2:
                    if func is not None or rows or ln != 9:
                        raise Refuse("a second set_address, one after rows, or not 8 bytes")
                    r = relocs.get(p + 1)
                    if r is None or r.type != R_CUDA_64:
                        raise Refuse("set_address without an R_CUDA_64 relocation")
                    used += 1
                    sym = elf.symbols[r.sym]
                    val, = struct.unpack_from("<Q", d, p + 1)
                    add = val if r.addend is None else r.addend
                    if sym.type != STT_FUNC or not sym.name or (r.addend is not None and val) or add:
                        raise Refuse(f"set_address against {sym.name!r} type {sym.type} + {add}")
                    func = sym.name
                    address = 0
                elif sub == 0x90:
                    a, q = _uleb(d, p + 1)
                    b, q = _uleb(d, q)
                    if q != p + ln:
                        raise Refuse("0x90 marker with a malformed operand")
                    ctx = None if (a, b) == (0, 0) else (a, b)
                else:
                    raise Refuse(f"extended opcode {sub:#x}")
                touched = True
                p += ln
            else:
                touched = True
                if op == 1:
                    rows.append((address, file, line, column, is_stmt, ctx, False))
                elif op == 2:
                    v, p = _uleb(d, p)
                    address += v * min_inst
                elif op == 3:
                    v, p = _sleb(d, p)
                    line += v
                elif op == 4:
                    file, p = _uleb(d, p)
                elif op == 5:
                    column, p = _uleb(d, p)
                elif op == 6:
                    is_stmt = not is_stmt
                elif op == 8:
                    address += const_add
                elif op == 9:
                    if p + 2 > end:
                        raise Refuse("fixed_advance_pc past the unit")
                    address += d[p] | d[p + 1] << 8
                    p += 2
                elif op == 10 and opcode_base > 10:
                    pass    # DWARF 3 set_prologue_end: a flag on the next row, which -gi never prints
                else:
                    raise Refuse(f"standard opcode {op:#x}")
        if touched:
            raise Refuse("line program ends inside a sequence")
        units.append(LineUnit(dirs, files, seqs))
        pos = end
    if used != len(relocs):
        raise Refuse("a .debug_line relocation outside set_address")
    return units


def decode_line_rows(cubin) -> Dict[str, Tuple[LineUnit, List[tuple]]]:
    """{function symbol: (its unit, its rows)} from a cubin's .debug_line; raises Refuse."""
    elf = cubin if isinstance(cubin, Elf) else read_elf(cubin)
    out = {}
    for u in decode_line_units(elf):
        for s in u.sequences:
            if s.function in out:
                raise Refuse(f"two line sequences for {s.function}")
            out[s.function] = (u, s.rows)
    return out


# --------------------------------------------------------------------------- line-info blocks

ROW_PREFIX = "\t//## "
_PLAIN_PATH = re.compile(r'[ !#-\[\]-~]+')    # printable ASCII except " and \


def file_paths(unit: LineUnit) -> List[str]:
    """How -gi spells each file of a line unit (index 0 is file 1)."""
    out = []
    for name, di in unit.files:
        if not 1 <= di <= len(unit.include_dirs):
            raise Refuse(f"file {name!r} has directory index {di}")
        path = unit.include_dirs[di - 1] + "/" + name
        if not _PLAIN_PATH.fullmatch(path):   # how nvdisasm quotes anything else is unproven
            raise Refuse(f"file path with a quote, backslash, control or non-ASCII character: {path!r}")
        out.append(path)
    if len(set(out)) != len(out):   # would nvdisasm compare files by index or by spelling?
        raise Refuse("two file entries spell the same path")
    return out


# Every row of a chain keeps its whole spelled chain, so the memory grows with the square of the
# depth (about 8 MB at 512 frames), and a deeper chain is refused and runs the real pass instead.
MAX_CHAIN = 512

# {code section name: {address: (key, row index)}}, where key is the innermost frame's
# (file index, line), plus what is needed to spell a row's block
@dataclass
class Blocks:
    by_section: Dict[str, Dict[int, Tuple[Tuple[int, int], int]]]
    seq_of: Dict[str, Tuple[List[str], List[tuple]]]       # section -> (file paths, rows)
    _memo: Dict[Tuple[str, int], str] = field(default_factory=dict)

    def text(self, sec: str, i: int) -> str:
        """The //## lines -gi prints for row i of the section's sequence: its inline chain,
        innermost first."""
        paths, rows = self.seq_of[sec]
        # walk the chain outwards to a row already spelled or one inlined nowhere, then spell
        # the rows walked from the outermost in (a loop, so a deep chain is no deep recursion)
        chain, tail = [], ""
        while (got := self._memo.get((sec, i))) is None:
            chain.append(i)
            ctx = rows[i][5]
            if ctx is None:
                break
            a = ctx[0]
            if not 1 <= a <= i:    # strictly backwards, so the chain ends (a cycle melts nvdisasm)
                raise Refuse(f"inline marker of row {i + 1} names row {a}")
            if len(chain) > MAX_CHAIN:
                raise Refuse(f"an inline chain deeper than {MAX_CHAIN} frames")
            i = a - 1
        else:
            tail = got
        for j in reversed(chain):
            r = rows[j]
            here = f'{ROW_PREFIX}File "{paths[r[1] - 1]}", line {r[2]}'
            if r[5] is None:
                tail = here + "\n"
            else:
                at = rows[r[5][0] - 1]
                tail = f'{here} inlined at "{paths[at[1] - 1]}", line {at[2]}\n' + tail
            self._memo[(sec, j)] = tail
        return tail


def line_blocks(elf: Elf) -> Blocks:
    """Where -gi may print //## blocks in a cubin, from its .debug_line."""
    units = decode_line_units(elf)
    if len(units) > 1:      # one unit per cubin is all the corpus shows (no -rdc link)
        raise Refuse(f"{len(units)} line units")
    out = Blocks({}, {})
    funcs = {s.name: s for s in elf.symbols if s.type == STT_FUNC and s.name}
    for u in units:
        paths = file_paths(u)
        nfiles = len(paths)
        for seq in u.sequences:
            sym = funcs.get(seq.function)
            if sym is None or sum(1 for s in elf.symbols if s.name == seq.function) != 1:
                raise Refuse(f"function symbol {seq.function!r} is missing or not unique")
            if sym.shndx >= len(elf.sections) or sym.value != 0:
                raise Refuse(f"line sequence of {seq.function} does not start its section")
            sec = elf.sections[sym.shndx]
            rows = seq.rows
            end = rows[-1][0]
            if sec.name in out.seq_of or not sec.name.startswith(".text.") or end != sec.size:
                raise Refuse(f"line sequence of {seq.function} does not cover exactly {sec.name}")
            blocks: Dict[int, Tuple[Tuple[int, int], int]] = {}
            prev = 0
            for i, r in enumerate(rows[:-1]):
                address, file, line, column, is_stmt, ctx, _ = r
                # shapes the corpus never shows, so how nvdisasm prints them is unproven
                if address < prev or address >= end or address % 16:
                    raise Refuse(f"row at {sec.name}+{address:#x} out of order, past the end or not on an instruction")
                if not is_stmt or column or line < 0 or not 1 <= file <= nfiles:
                    raise Refuse(f"row at {sec.name}+{address:#x}: is_stmt {is_stmt}, column {column}, line {line}, file {file}")
                if ctx is not None and not 1 <= ctx[0] <= i:
                    # not strictly backwards: a cycle makes nvdisasm -gi expand a chain until it
                    # runs out of memory, so there is no listing to match
                    raise Refuse(f"inline marker of row {i + 1} at {sec.name}+{address:#x} names row {ctx[0]}")
                prev = address
                blocks[address] = ((file, line), i)    # the last row at an address wins
            for address, (key, i) in blocks.items():
                if key[1] == 0:     # how a line-0 innermost frame prints, or compares, is unproven
                    raise Refuse(f"innermost frame at {sec.name}+{address:#x} has line 0")
            out.by_section[sec.name] = blocks
            out.seq_of[sec.name] = (paths, rows)
    return out


# --------------------------------------------------------------------------- the listing

_HDR = "\n//--------------------- "
_HDR_RE = re.compile(r"//-{21} (\S+)\s+-{26}")
# one //## block and the instruction line it sits before
_BLOCK_RE = re.compile(r"\n((?:\t//## [^\n]*\n)+)        /\*([0-9a-f]{4,})\*/  ")


@dataclass
class Listing:
    """An nvdisasm listing cut at its section headers, with the //## blocks it prints."""
    text: str
    names: List[str]                 # section names in listing order
    starts: List[int]                # where each section's header line starts
    blocks: List[Tuple[int, int, str, int]]   # (block start, block end = instruction line start, section, address)


def scan_listing(text: str) -> Listing:
    names, starts = [], []
    p = text.find(_HDR)
    while p >= 0:
        q = text.find("\n", p + 1)
        m = _HDR_RE.fullmatch(text, p + 1, q if q >= 0 else len(text))
        if m is None:
            raise Refuse(f"section header line {text[p + 1:q]!r}")
        names.append(m.group(1))
        starts.append(p + 1)
        p = text.find(_HDR, p + 1)
    if len(set(names)) != len(names):
        raise Refuse("a section is listed twice")
    blocks = []
    nrows = 0
    for m in _BLOCK_RE.finditer(text):
        k = bisect.bisect_right(starts, m.start()) - 1
        if k < 0 or not names[k].startswith(".text."):
            raise Refuse("a //## block outside a code section")
        blocks.append((m.start(1), m.end(1), names[k], int(m.group(2), 16)))
        nrows += m.group(1).count("\n")
    if nrows != text.count("\n" + ROW_PREFIX):
        raise Refuse("a //## row that does not sit right before an instruction")
    return Listing(text, names, starts, blocks)


def print_plan(lst: Listing, blocks: Blocks) -> List[Tuple[str, int, int]]:
    """[(section, address, row index)] of the blocks nvdisasm prints, in listing order: an
    address with rows prints its block only when the innermost frame's (file, line) differs from
    the last printed one's, and that last key carries over instructions without rows, labels and
    section boundaries."""
    plan = []
    last = None
    for name in lst.names:
        sb = blocks.by_section.get(name)
        if not sb:
            continue
        for address in sorted(sb):
            key, i = sb[address]
            if key != last:
                plan.append((name, address, i))
                last = key
    if set(blocks.by_section) - set(lst.names):
        raise Refuse("line rows for a section the listing does not show")
    return plan


def _section_span(lst: Listing, name: str) -> Tuple[int, int]:
    k = lst.names.index(name)
    return lst.starts[k], (lst.starts[k + 1] if k + 1 < len(lst.starts) else len(lst.text))


def render_rows(lst: Listing, blocks: Blocks) -> List[str]:
    """The listing's text pieces with its own //## blocks replaced by those `blocks` print."""
    plan = print_plan(lst, blocks)
    # where each printed block goes: right before its instruction line
    ins = []
    cur_name, lo, hi, cursor = None, 0, 0, 0
    for name, address, i in plan:
        if name != cur_name:
            cur_name, (lo, hi) = name, _section_span(lst, name)
            cursor = lo
        at = lst.text.find("\n        /*%04x*/  " % address, cursor, hi)
        if at < 0:
            raise Refuse(f"no instruction line for {name}+{address:#x}")
        cursor = at + 1
        ins.append((at + 1, blocks.text(name, i)))
    # merge: drop the listing's own blocks, insert the new ones
    out = []
    pos = 0
    old = iter(lst.blocks)
    nxt = next(old, None)
    for at, txt in ins:
        while nxt is not None and nxt[1] <= at:
            out.append(lst.text[pos:nxt[0]])
            pos = nxt[1]
            nxt = next(old, None)
        out.append(lst.text[pos:at])
        out.append(txt)
        pos = at
    while nxt is not None:
        out.append(lst.text[pos:nxt[0]])
        pos = nxt[1]
        nxt = next(old, None)
    out.append(lst.text[pos:])
    return out


def strip_line_rows(listing: str) -> str:
    """The listing without its //## rows."""
    return "".join(render_rows(scan_listing(listing), Blocks({}, {})))


def render_line_rows(listing_without_line_rows: str, blocks: Blocks) -> str:
    """Insert the //## blocks `blocks` print into a listing that has none."""
    lst = scan_listing(listing_without_line_rows)
    if lst.blocks:
        raise Refuse("listing already has line-info rows")
    return "".join(render_rows(lst, blocks))


def check_rows(lst: Listing, blocks: Blocks) -> bool:
    """True when the rules print exactly the //## blocks the listing shows."""
    plan = print_plan(lst, blocks)
    if len(plan) != len(lst.blocks):
        return False
    for (name, address, i), (s, e, n2, a2) in zip(plan, lst.blocks):
        if (name, address) != (n2, a2) or lst.text[s:e] != blocks.text(name, i):
            return False
    return True


# --------------------------------------------------------------------------- debug-section dumps

def _reloc_expr(elf: Elf, sec: Section, r: Reloc) -> str:
    """How nvdisasm spells the target of an 8-byte relocation in a byte dump (shapes seen in
    CUDA 13.4 listings; anything else refuses)."""
    sym = elf.symbols[r.sym]
    addend = r.addend
    if r.type == R_CUDA_UNUSED_CLEAR64:
        # the bytes under it are the FDE's address range, which nvdisasm does not print
        if addend not in (0, None) or sym.type != STT_FUNC or not sym.name:
            raise Refuse(f"R_CUDA_UNUSED_CLEAR64 with addend {addend} on {sym.name!r}")
        return f"fun@R_CUDA_UNUSED_CLEAR64({sym.name})"
    if r.type != R_CUDA_64:
        raise Refuse(f"relocation type {r.type} in {sec.name}")
    under, = struct.unpack_from("<q", sec.data, r.offset)
    if addend is None:      # SHT_REL: the implicit addend is the relocated bytes
        addend = under
    elif under not in (0, addend):    # which of the two nvdisasm would use is unknown
        raise Refuse(f"RELA relocation over other bytes in {sec.name}+{r.offset:#x}")
    if sym.type == STT_SECTION:
        if sym.shndx >= len(elf.sections):
            raise Refuse("section symbol of no section")
        name = elf.sections[sym.shndx].name
        if sym.name not in ("", name) or not 0 <= addend <= elf.sections[sym.shndx].size:
            raise Refuse(f"section symbol {sym.name!r} of {name} with addend {addend}")
        return name if addend == 0 else f"({name} + {addend:#x})"
    if not sym.name or sym.type != STT_FUNC:
        raise Refuse(f"relocation against symbol {sym.name!r} of type {sym.type}")
    if addend == 0:
        return sym.name
    # a function reached at an offset into another function's section prints section-relative
    hits = [s for s in elf.symbols if s.type == STT_FUNC and s.shndx == sym.shndx
            and s.value == sym.value + addend and s.name]
    if len(hits) != 1 or addend < 0:
        raise Refuse(f"addend {addend:#x} on {sym.name} names {len(hits)} functions")
    return f"({sym.name} + {hits[0].name}@srel)"


def _dwords(elf: Elf, sec: Section) -> List[Tuple[int, str]]:
    """(offset, how nvdisasm spells its target) for each relocation of a dumped debug section, in
    order. Refuse when one overlaps the next, runs past the section or has a shape nvdisasm does
    not print (_reloc_expr): a corrupt addend leaves twins' code identical, but nvdisasm -g never
    finishes on it, so are_twins refuses such a pair and its proof is the row-by-row one, which
    bounds and reports that run. Other corrupt debug bytes, such as a flipped .debug_line header,
    still pass as twins, as on main: their code is identical, and the view's own listing of them
    fails as it would without this proof."""
    out, pos = [], 0
    for r in sorted(elf.relocs.get(sec.index, []), key=lambda r: r.offset):
        if r.offset < pos or r.offset + 8 > len(sec.data):
            raise Refuse(f"overlapping or out-of-range relocations in {sec.name}")
        out.append((r.offset, _reloc_expr(elf, sec, r)))
        pos = r.offset + 8
    return out


def dump_section(elf: Elf, name: str) -> List[str]:
    """The body lines nvdisasm prints for a debug section dumped as bytes."""
    sec = elf.by_name[name]
    data = sec.data
    out: List[str] = []
    pos = 0
    for stop, target in _dwords(elf, sec) + [(len(data), None)]:
        while pos < stop:
            end = min(pos + 16, stop)
            out.append("        /*%04x*/ \t.byte\t0x%s\n" % (pos, data[pos:end].hex(" ").replace(" ", ", 0x")))
            pos = end
        if target is not None:
            out.append(f"        /*{pos:04x}*/ \t.dword\t{target}\n")
            pos += 8
    return out


# --------------------------------------------------------------------------- the whole listing

def is_debug_name(name: str) -> bool:
    """Sections a split cubin may change: the DWARF line, string and frame tables and the PTX
    text, with their relocation (.rela./.rel.) and Mercury (.nv.merc.) twins."""
    return _name_parts(name)[2] in _DUMPED


_DUMPED = (".debug_frame", ".debug_line", ".debug_str", ".nv_debug_line_sass", ".nv_debug_ptx_txt")


def _name_parts(name: str) -> Tuple[str, bool, str]:
    """(".nv.merc" or "", whether a .rela./.rel. prefix follows it, the rest of the name): for
    .nv.merc.rela.debug_line, (".nv.merc", True, ".debug_line")."""
    merc = ".nv.merc" if name.startswith(".nv.merc.") else ""
    rest = name[len(merc):]
    for p in (".rela.", ".rel."):
        if rest.startswith(p):
            return merc, True, rest[len(p) - 1:]
    return merc, False, rest


def _debug_set(secs: List[Section]) -> Set[int]:
    """The indices of the sections a split may change. A name alone exempts nothing: a section is
    one of these only with a dumped debug name (is_debug_name), never loaded or executed, as a
    plain PROGBITS section with no link or info, or as a relocation section of the type, flags and
    links such a section has (its sh_link a symbol table, its sh_info the debug section its name
    says; Mercury's relocation type only under a .nv.merc. name). Refuse when a section outside
    the set points at one in it through sh_link, or through an sh_info that holds a section: a
    crafted .rela.debug_line that held .text.k's relocations, or a .strtab renamed .debug_str,
    would otherwise let the split's CALL operands change."""
    n = len(secs)
    plain, relas = set(), []
    for s in secs:
        if "debug" not in s.name:           # every dumped debug name has it
            continue
        merc, rela, base = _name_parts(s.name)
        if base not in _DUMPED:
            continue
        if rela:
            relas.append((s, merc + base, (SHT_RELA, SHT_REL, SHT_MERC_RELA) if merc else (SHT_RELA, SHT_REL)))
        elif s.type == SHT_PROGBITS and not s.flags & ~SHF_MERC and not s.link and not s.info:
            plain.add(s.index)
    out = set(plain)
    for s, target, types in relas:
        if (s.type in types and not s.flags & ~(SHF_INFO_LINK | SHF_MERC)
                and s.info in plain and secs[s.info].name == target
                and 0 < s.link < n and secs[s.link].type in (SHT_SYMTAB, SHT_MERC_SYMTAB)):
            out.add(s.index)
    for s in secs:
        holds = s.flags & SHF_INFO_LINK or s.type in (SHT_RELA, SHT_REL, SHT_MERC_RELA)
        if s.index not in out and (s.link in out or (holds and s.info in out)):
            raise Refuse(f"{s.name} points at a debug section")
    return out


def _same_layout(sa: List[Section], sb: List[Section]) -> Set[int]:
    """Refuse unless the two section tables match in every header field that does not follow the
    file layout (all but sh_offset and sh_size), names compared as names; return _debug_set."""
    if len(sa) != len(sb):
        raise Refuse("section counts differ")
    for a, b in zip(sa, sb):
        if (a.name, a.type, a.flags, a.addr, a.link, a.info, a.align, a.entsize) != \
                (b.name, b.type, b.flags, b.addr, b.link, b.info, b.align, b.entsize):
            raise Refuse(f"section headers differ at {a.index} ({a.name} / {b.name})")
    return _debug_set(sa)


def _phdrs(data: bytes) -> List[tuple]:
    """Program headers without p_offset, p_filesz and p_memsz, which follow the file layout (a
    segment's padding changes when a debug section before it changes size). The listing prints
    no program header field; the sections they cover are compared byte for byte. A segment that
    runs past the file refuses."""
    phoff, = struct.unpack_from("<Q", data, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    if phnum and (phentsize != 56 or phoff + phnum * 56 > len(data)):
        raise Refuse("unexpected program header table")
    out = []
    for i in range(phnum):
        f = struct.unpack_from("<IIQQQQQQ", data, phoff + i * 56)
        if f[2] + f[5] > len(data):
            raise Refuse(f"program header {i} runs past the file")
        out.append(f[:2] + f[3:5] + f[7:])
    return out


def split_differs(elf: Elf) -> bool:
    """Will a build's split of this compiled original differ outside its debug sections, so that
    the two are never twins? Two kinds of symbol name say so. An internal-linkage name
    (``_INTERNAL_<hash>`` or ``_GLOBAL__N__``) carries a module id that nvcc derives from the
    real path of the file it compiled, and a build compiles the original and the split from two
    different trees. A call to ``__assertfail`` passes the assert's line number as an immediate,
    and the split moves that line."""
    marks = (b"_INTERNAL_", b"_GLOBAL__N__", b"\0__assertfail\0")
    return any(s.name == ".strtab" and any(m in s.data for m in marks) for s in elf.sections)


def are_twins(oc_bytes: bytes, sc_bytes: bytes,
              judged: Optional[Callable[[], bool]] = None) -> bool:
    """check_twins on two cubins' bytes, as yes or no; bytes it cannot read are no twins. The
    sections that must be identical are compared in place, code first, before either cubin's
    symbols and relocations are parsed, so a changed kernel answers at its first differing
    section. The relocations of each dumped debug section that differs must also be ones nvdisasm
    prints (_dwords). ``judged()``, asked once those sections are found identical, is True when
    this very pair of bytes was found twins before, which skips the rest."""
    try:
        sa, sb = _section_table(oc_bytes), _section_table(sc_bytes)
        debug = _same_code(oc_bytes, sc_bytes, sa, sb)
        if judged is not None and judged():
            return True
        oc, sc = _read_elf(oc_bytes, sa), _read_elf(sc_bytes, sb)
        for name in _changed_dumps(oc, sc, debug):
            for e in (oc, sc):
                _dwords(e, e.by_name[name])
    except (Refuse, LookupError, ValueError, struct.error, OverflowError):
        return False
    return True


def check_twins(oc: Elf, sc: Elf) -> List[str]:
    """Refuse unless every section outside _debug_set is byte-identical and laid out alike;
    return the names of the dumped debug sections whose bytes or relocations differ."""
    return _changed_dumps(oc, sc, _same_code(oc.data, sc.data, oc.sections, sc.sections))


def _same_code(a: bytes, b: bytes, sa: List[Section], sb: List[Section]) -> Set[int]:
    """Refuse unless two cubins' section tables (_same_layout), ELF headers outside the fields
    that follow the file layout, program headers (_phdrs) and sections outside _debug_set match,
    those sections compared in place, code first; return _debug_set. _section_table has bounded
    every section with bytes by its file."""
    debug = _same_layout(sa, sb)
    if a[:0x20] != b[:0x20] or a[0x30:0x40] != b[0x30:0x40]:
        raise Refuse("ELF headers differ")
    if _phdrs(a) != _phdrs(b):
        raise Refuse("ELF headers differ: program headers")
    kept = [(x, y) for x, y in zip(sa, sb) if x.index not in debug]
    mb = memoryview(b)
    for x, y in kept:
        if x.size != y.size:
            raise Refuse(f"non-debug section {x.name} differs")
    for x, y in sorted(kept, key=lambda p: not p[0].flags & SHF_EXECINSTR):
        if x.type != SHT_NOBITS and not a.startswith(mb[y.offset:y.offset + y.size], x.offset):
            raise Refuse(f"non-debug section {x.name} differs")
    return debug


def _changed_dumps(oc: Elf, sc: Elf, debug: Set[int]) -> List[str]:
    """The names of the dumped debug sections whose bytes or relocations differ."""
    differ = []
    for a, b in zip(oc.sections, sc.sections):
        if a.index in debug and a.name in _DUMPED:
            ra = [(r.offset, r.sym, r.type, r.addend) for r in oc.relocs.get(a.index, [])]
            rb = [(r.offset, r.sym, r.type, r.addend) for r in sc.relocs.get(b.index, [])]
            if a.data != b.data or ra != rb:
                if a.size == 0 or b.size == 0:
                    raise Refuse(f"{a.name} is empty in one cubin only")
                differ.append(a.name)
    return differ


def _dump_span(lst: Listing, name: str) -> Tuple[int, int]:
    """(start, end) in the listing text of a dumped section's body lines."""
    if lst.names.count(name) != 1:
        raise Refuse(f"{name} is listed {lst.names.count(name)} times")
    lo, hi = _section_span(lst, name)
    head = "//--------------------- "
    first = lst.text.find("\n", lo) + 1
    want = f'\t.section\t{name},"",@progbits\n{name}:\n'
    if not lst.text.startswith(head, lo) or not lst.text.startswith(want, first):
        raise Refuse(f"unexpected layout of the {name} dump")
    start = first + len(want)
    end = lst.text.find("\n\n", start - 1, hi)
    if end < 0 or lst.text[end + 1:hi].strip("\n"):
        raise Refuse(f"unexpected end of the {name} dump")
    return start, end + 1


def render_listing(sc_listing: str, oc_bytes: bytes, sc_bytes: bytes,
                   verify_sc: bool = True) -> Optional[str]:
    """oc's `nvdisasm -gi -hex` listing, rendered from sc's listing (decoded as UTF-8 with
    surrogateescape) and both cubins' bytes, or None when a shape is unknown. Malformed bytes
    are an unknown shape too, so a lookup, value or struct error is None, not a failed build.
    No rule depends on which twin is the split, so a split's listing renders from its original's
    the same way, with the two swapped."""
    try:
        return render_listing_why(sc_listing, oc_bytes, sc_bytes, verify_sc)
    except (Refuse, LookupError, ValueError, struct.error):
        return None


def render_listing_why(sc_listing: str, oc_bytes: bytes, sc_bytes: bytes,
                       verify_sc: bool = True) -> str:
    """As render_listing, but a refusal raises Refuse with its reason. With verify_sc, the rules
    must first reproduce sc's own //## blocks and the dumps that change, from sc's bytes."""
    oc, sc = read_elf(oc_bytes), read_elf(sc_bytes)
    differ = check_twins(oc, sc)
    lst = scan_listing(sc_listing)
    if verify_sc and not check_rows(lst, line_blocks(sc)):
        raise Refuse("the line-info rules do not reproduce sc's own rows")
    pieces = render_rows(lst, line_blocks(oc))
    if not differ:
        return "".join(pieces)
    # the dumps sit before every code section, so they fall in the pieces' leading text
    spans = sorted((_dump_span(lst, name), name) for name in differ)
    first_block = lst.blocks[0][0] if lst.blocks else len(sc_listing)
    if spans[-1][0][1] > first_block or not pieces[0].startswith(sc_listing[:spans[-1][0][1]]):
        raise Refuse("a changed debug section is listed after a code section")
    head = []
    pos = 0
    for (s, e), name in spans:
        if verify_sc and "".join(dump_section(sc, name)) != sc_listing[s:e]:
            raise Refuse(f"the dump rules do not reproduce sc's {name}")
        head.append(sc_listing[pos:s])
        head.extend(dump_section(oc, name))
        pos = e
    pieces[0] = "".join(head) + pieces[0][pos:]
    return "".join(pieces)
