"""Read an ELF64 image's section table, standard library only. This is the one reader of a cubin's
section headers that the units share.

:func:`sections` returns every section header in index order, so a header's ``link`` or ``info``
indexes the list. Each record holds the ten ``Elf64_Shdr`` fields, the name read from the
section-name table, and the file offset of the header itself, for a caller that patches a field in
place. It reads ELF extended numbering: an image with 0xff00 sections or more keeps 0 in
``e_shnum`` and ``SHN_XINDEX`` in ``e_shstrndx``, and section 0's ``sh_size`` and ``sh_link`` hold
the real count and the name table's index.

The bounds are checked here once. The image must be ELF64 little-endian, and the header table and
the name table must lie inside the data, or the image is refused with ValueError, and nothing is
read or allocated before that check. A section's own bytes are not checked, because a NOBITS
section's offset and size describe memory rather than the file, so a caller that slices a section
checks ``offset + size`` itself.

Names may share a string table's bytes, so a small hostile image can name thousands of sections or
symbols with one long string. Every name is therefore charged the bytes its search for a NUL scans,
and the names of one table may never take more bytes than the whole image holds. nvcc stores each
name once, so a real cubin stays well under that, and the work and the strings are bounded by the
file's size.

:func:`iter_sections` is the older four-field walk that the SASS editor and the compile helpers
call."""
from __future__ import annotations

import struct
from typing import NamedTuple, Optional

#: the e_shstrndx that says the name table's index is in section 0's sh_link
SHN_XINDEX = 0xFFFF
SHT_NULL, SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_NOBITS = 0, 1, 2, 3, 8
SHT_REL, SHT_RELA, SHT_SYMTAB_SHNDX, SHT_RELR = 9, 4, 18, 19
SHF_COMPRESSED = 0x800
STT_FUNC, SHN_UNDEF, STO_CUDA_ENTRY = 2, 0, 0x10
EM_CUDA = 190
_SHDR = struct.Struct("<IIQQQQIIQQ")
_SYM = struct.Struct("<IBBHQQ")
_U32 = struct.Struct("<I")


class Section(NamedTuple):
    """One section header. ``name`` is None when the name table cannot resolve it (an offset past
    the table, or no NUL after it). Otherwise it is decoded as UTF-8 with surrogate escapes, so a
    name that is not UTF-8 still round-trips to its exact bytes."""
    name: Optional[str]
    type: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    addralign: int
    entsize: int
    header: int     # the file offset of this section's own header


class Symbol(NamedTuple):
    """One ``Elf64_Sym`` entry from a symbol table."""
    name: str
    info: int
    other: int
    shndx: int
    value: int
    size: int


def sections(data, *, named: bool = False, plain: bool = False,
             max_sections: Optional[int] = None,
             max_name_bytes: Optional[int] = None) -> list:
    """Every section header of the ELF64 image ``data`` (bytes, bytearray or memoryview), in index
    order. Raises ValueError when ``data`` is not an ELF64 little-endian image ("not an ELF64
    little-endian cubin"), when its section header table is absent or does not fit inside it
    ("corrupt section header table"), or when its section-name table does not fit ("corrupt
    section string table"). ``named`` also refuses a name the table cannot resolve ("a
    section name outside the section name table"). ``plain`` refuses, before reading any header, a
    table the CUDA driver may read another way: entries wider than 64 bytes, or extended numbering
    ("malformed section table"); it implies ``named``. ``max_sections`` bounds the table before
    any header is read ("section table exceeds max_sections"). The names may take at most
    ``max_name_bytes``, and never more than ``len(data)``, or the image is refused before any name
    is decoded ("section names exceed max_name_bytes"), as :func:`_names` counts them."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not an ELF64 little-endian cubin")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    entsize, count, strndx = struct.unpack_from("<HHH", data, 0x3A)
    if plain and (entsize != 64 or count == 0 or strndx == SHN_XINDEX):
        raise ValueError("malformed section table")
    if shoff and shoff + 64 <= len(data) and (count == 0 or strndx == SHN_XINDEX):
        # Extended numbering: section 0 holds the count and the name table's index. The count is
        # bounded by the file size below, before anything is read with it.
        size0, link0 = struct.unpack_from("<QI", data, shoff + 0x20)
        count = count or size0
        strndx = link0 if strndx == SHN_XINDEX else strndx
    if shoff == 0 or strndx >= count or entsize < 64 or shoff + count * entsize > len(data):
        raise ValueError("corrupt section header table")
    if max_sections is not None and count > max_sections:
        raise ValueError("section table exceeds max_sections")
    head = _SHDR.unpack_from(data, shoff + strndx * entsize)
    str_off, str_size = head[4], head[5]
    if str_off + str_size > len(data):
        raise ValueError("corrupt section string table")
    bases = range(shoff, shoff + count * entsize, entsize)
    budget = len(data) if max_name_bytes is None else min(max_name_bytes, len(data))
    names = _names(bytes(data[str_off:str_off + str_size]), [_U32.unpack_from(data, b)[0] for b in bases],
                   budget, "section", named or plain)
    return [Section(name, *_SHDR.unpack_from(data, base)[1:], base) for name, base in zip(names, bases)]


def _names(table: bytes, offsets: list, budget: int, what: str, strict: bool) -> list:
    """The name at each of ``offsets`` in the string table ``table``, decoded as UTF-8 with
    surrogate escapes, or None for one the table cannot resolve (an offset past it, or no NUL after
    it), which ``strict`` refuses at once ("a <what> name outside the <what> name table").

    Every name is charged the bytes its search for a NUL scans, so a name with no NUL after it costs
    the rest of the table, and once the charges pass ``budget`` the table is refused ("<what> names
    exceed max_name_bytes"). Nothing is decoded until every name is counted, so the scanning stays
    within ``budget`` plus one table, and the strings within ``budget``."""
    spans, total = [], 0
    for at in offsets:
        end = table.find(b"\0", at) if at < len(table) else -1
        if end < 0 and strict:
            raise ValueError(f"a {what} name outside the {what} name table")
        total += max(0, (end if end >= 0 else len(table)) - at)
        if total > budget:
            raise ValueError(f"{what} names exceed max_name_bytes")
        spans.append((at, end))
    return [table[at:end].decode("utf-8", "surrogateescape") if end >= 0 else None for at, end in spans]


def iter_symtab(data, sec_table=None, *, section_name: str = ".symtab",
                max_symbols: Optional[int] = None,
                max_name_bytes: Optional[int] = None):
    """Yield :class:`Symbol` records from ``section_name`` (default ``.symtab``) in ``data``.

    Validates the section table (unless ``sec_table`` is passed), the symbol section, its linked
    string table and ``max_symbols``, then reads every name as :func:`sections` does, all before
    the first symbol is yielded. The names may take at most ``max_name_bytes``, and never more than
    ``len(data)``, and a name the string table cannot resolve is refused ("a symbol name outside the
    symbol name table"), because a catalog that skipped it could pick another function."""
    secs = sections(data) if sec_table is None else sec_table
    sym_idx, sym_sec = next(((i, s) for i, s in reversed(list(enumerate(secs))) if s.name == section_name), (None, None))
    if sym_sec is None:
        raise ValueError(f"cubin has no {section_name}")
    if sym_sec.type != SHT_SYMTAB or (sym_sec.flags & SHF_COMPRESSED):
        raise ValueError("corrupt symbol table")
    if sym_sec.entsize not in (0, 24) or sym_sec.size % 24 != 0 \
            or sym_sec.offset + sym_sec.size > len(data):
        raise ValueError("corrupt symbol table")
    n_syms = sym_sec.size // 24
    if max_symbols is not None and n_syms > max_symbols:
        raise ValueError("symbol table exceeds max_symbols")
    if not (0 <= sym_sec.link < len(secs)):
        raise ValueError("corrupt symbol string table")
    shndx_sec = next((s for s in secs if s.type == SHT_SYMTAB_SHNDX and s.link == sym_idx), None)
    if shndx_sec is not None:
        if (shndx_sec.flags & SHF_COMPRESSED) or shndx_sec.entsize not in (0, 4) \
                or shndx_sec.size != n_syms * 4 or shndx_sec.offset + shndx_sec.size > len(data):
            raise ValueError("corrupt extended symbol section index table")
    str_sec = secs[sym_sec.link]
    if str_sec.type != SHT_STRTAB or (str_sec.flags & SHF_COMPRESSED) \
            or str_sec.offset + str_sec.size > len(data):
        raise ValueError("corrupt symbol string table")
    rows = range(sym_sec.offset, sym_sec.offset + sym_sec.size, 24)
    budget = len(data) if max_name_bytes is None else min(max_name_bytes, len(data))
    names = _names(bytes(data[str_sec.offset:str_sec.offset + str_sec.size]),
                   [_U32.unpack_from(data, off)[0] for off in rows], budget, "symbol", True)

    def _gen():
        for sym_i, (name, off) in enumerate(zip(names, rows)):
            _st_name, info, other, shndx, value, size = _SYM.unpack_from(data, off)
            if shndx == SHN_XINDEX and shndx_sec is not None:
                shndx = _U32.unpack_from(data, shndx_sec.offset + sym_i * 4)[0]
            yield Symbol(name, info, other, shndx, value, size)
    return _gen()


def symtab_symbols(data, sec_table=None, *, section_name: str = ".symtab",
                   max_symbols: Optional[int] = None,
                   max_name_bytes: Optional[int] = None) -> list:
    """Return all :class:`Symbol` entries from ``section_name`` as a list."""
    return list(iter_symtab(data, sec_table, section_name=section_name,
                            max_symbols=max_symbols, max_name_bytes=max_name_bytes))


def iter_sections(data, *, strict: bool = False):
    """Yield ``(name, header, sh_offset, sh_size)`` for each section whose name resolves, where
    ``header`` is the header's own file offset (for patching ``sh_info`` at +44). Malformed input
    raises :func:`sections`' ValueError with ``strict`` (CubinText) or yields nothing (entry
    probing). A name byte outside ASCII reads as U+FFFD."""
    try:
        table = sections(data)
    except ValueError:
        if strict:
            raise
        return
    for s in table:
        if s.name is not None:
            name = s.name if s.name.isascii() else \
                s.name.encode("utf-8", "surrogateescape").decode("ascii", "replace")
            yield name, s.header, s.offset, s.size
