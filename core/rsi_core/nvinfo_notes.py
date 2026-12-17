"""The labels of an nvdisasm 13.5 listing that mark no place control can go.

A function's ``.nv.info.<function>`` section holds tables of attribute records. Some of them list
the offsets of instructions of one kind, or note a fact about each instruction they list: each
EXIT, each cooperative-group instruction, each warp-wide instruction (a shuffle, a match), each
system call, each mbarrier instruction, and so on (``NOTE_TABLES``). nvdisasm 13.4 printed those
entries as numbers. 13.5 prints them as labels, and so defines a label in the code in front of
every such instruction. Nothing branches to such a label and none starts a block, so no listing a
person or an agent reads should show it.

There are two ways to tell these labels, and both keep a label whenever anything else accounts
for it, because a branch target must never be hidden:

- a whole listing prints the tables, so the labels are read from its text
  (``lineinfo_split.nvtools.note_labels``, which takes the tables' names from here);
- a ``-c`` listing prints code only, so the tables are read from the cubin's bytes (this module).
"""
from __future__ import annotations

import collections
import re
import struct

from . import elf_sections
from . import nvinfo_tables

#: The per-instruction tables, by attribute code: the ones nvdisasm 13.5 was seen to print as
#: labels in the CUDA 13.5 corpus, less those that may name a place control goes
#: (INDIRECT_BRANCH_TARGETS) or whose meaning is not known (INSTR_OFFSETS). A record's offset is the
#: word ``nvinfo_tables.LAYOUTS`` names; its other words describe the instruction.
NOTE_TABLES = {attr: nvinfo_tables.NAMES[attr] for attr in (
    0x1c,   # EXIT_INSTR_OFFSETS
    0x28,   # COOP_GROUP_INSTR_OFFSETS
    0x31,   # INT_WARP_WIDE_INSTR_OFFSETS
    0x46,   # SYSCALL_OFFSETS
    0x2e,   # ATOM16_EMUL_INSTR_REG_MAP
    0x39,   # MBARRIER_INSTR_OFFSETS
    0x40,   # INSTR_REG_MAP
    0x44,   # UNUSED_LOAD_BYTE_OFFSET
    0x55,   # ANNOTATIONS
    0x65,   # IGNOREOOB_CP_ASYNC_BULK_INSTR_OFFSETS
)}
_SIZED = 4      # the record format with a payload; formats 1 to 3 hold their value in the header


def note_offsets(info: bytes, endian: str = "<") -> frozenset:
    """The code offsets that only the per-instruction tables of one ``.nv.info.<function>``
    section list. An offset that any other table holds is not one: EIATTR_INDIRECT_BRANCH_TARGETS
    lists a jump table's targets, and a table this does not know may list targets too, so every
    word of another table counts. A section that does not parse has none, nor does one whose
    per-instruction table does not divide into its records, so an offset is a note only when it is
    known to be."""
    notes: set = set()
    others: set = set()
    j = 0
    while j < len(info):
        if j + 4 > len(info) or not 1 <= info[j] <= _SIZED:
            return frozenset()
        size = struct.unpack_from(endian + "H", info, j + 2)[0] if info[j] == _SIZED else 0
        if j + 4 + size > len(info):
            return frozenset()
        words = struct.unpack_from(endian + "%dI" % (size // 4), info, j + 4)
        if info[j + 1] in NOTE_TABLES:
            stride, at = nvinfo_tables.LAYOUTS[info[j + 1]]
            if size % (4 * stride):
                return frozenset()
            notes.update(words[at::stride])
        else:
            others.update(words)
        j += 4 + size
    return frozenset(notes - others)


def cubin_notes(cubin) -> dict:
    """``{function: note_offsets}`` of a cubin's bytes, for each function that has any. A function
    counts only when its code and its tables are one section each, and bytes that are no ELF64
    cubin have none, as does a function whose table section does not lie whole inside the bytes:
    tables cut short could lack the record that says an offset is a target."""
    try:
        sections = elf_sections.sections(cubin, named=True)
    except ValueError:
        return {}
    code = collections.Counter(s.name[len(".text."):] for s in sections
                               if s.name.startswith(".text."))
    out = {}
    for s in sections:
        fn = s.name[len(".nv.info."):] if s.name.startswith(".nv.info.") else ""
        if fn and code[fn] == 1 and fn not in out and s.offset + s.size <= len(cubin):
            out[fn] = note_offsets(bytes(cubin[s.offset:s.offset + s.size]))
        elif fn:
            out[fn] = frozenset()       # a second table section of one name: not known
    return {fn: offsets for fn, offsets in out.items() if offsets}


_LABEL_LINE = re.compile(r"^\s*(\.L_[\w$]+):\s*$")
_LABEL_NAME = re.compile(r"\.L_[\w$]+")
_SECTION_ROW = re.compile(r"^\s*\.section\s+([^,\s]+)")
_INSTRUCTION_ROW = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/")


def without_note_labels(listing: str, cubin) -> str:
    """``listing``, nvdisasm's code listing of ``cubin`` (``-c``, with or without ``-hex`` or line
    info), without the label lines that only the per-instruction tables account for: a label in
    front of an instruction at one of the function's :func:`note_offsets` that no other line of
    the listing names. Every other line is returned as it is."""
    notes = cubin_notes(cubin) if ".L_" in listing else {}
    if not notes:
        return listing
    lines = listing.split("\n")
    named: set = set()
    for line in lines:
        if ".L_" in line and not _LABEL_LINE.match(line):
            named.update(_LABEL_NAME.findall(line))
    here: frozenset = frozenset()      # the notes of the code section being read
    pending: list = []                 # the unnamed label lines since the last instruction
    drop: set = set()
    for k, line in enumerate(lines):
        m = _SECTION_ROW.match(line)
        if m:
            name = m.group(1)
            here = notes.get(name[len(".text."):], frozenset()) if name.startswith(".text.") \
                else frozenset()
            pending = []
            continue
        m = _LABEL_LINE.match(line)
        if m:
            if m.group(1) not in named:
                pending.append(k)
            continue
        m = _INSTRUCTION_ROW.match(line)
        if m:
            if pending and int(m.group(1), 16) in here:
                drop.update(pending)
            pending = []
    return "\n".join(line for k, line in enumerate(lines) if k not in drop) if drop else listing
