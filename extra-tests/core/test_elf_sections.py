"""rsi_core.elf_sections: the one ELF64 section-table reader.

Every image here is built by the test: the ELF header, each section's bytes, then the section
header table. The cases cover the fields read back, ELF extended numbering (e_shnum 0 and
e_shstrndx SHN_XINDEX, the real values in section 0), a table past 0xff00 sections, truncated and
corrupt tables, names the name table cannot resolve, the strict and lenient walks, the caps on
sections and name bytes, and the symbol reader.
"""
from __future__ import annotations

import struct

import pytest

from rsi_core.elf_sections import SHN_XINDEX, Section, iter_sections, iter_symtab, sections

SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_NOBITS = 1, 2, 3, 8
_SHDR = struct.Struct("<IIQQQQIIQQ")


def _image(specs, *, extended=False, shentsize=64, name_bytes=None):
    """An ELF64 image of the null section, ``specs`` (``(name, sh_type, body, fields)``) and the
    section-name table last. ``fields`` may set flags, addr, size, link, info, addralign and
    entsize. With ``extended`` the header holds 0 and SHN_XINDEX, and section 0 the real values.
    ``name_bytes`` replaces the name table's bytes."""
    rows = list(specs) + [(".shstrtab", SHT_STRTAB, None, {})]
    strtab = bytearray(b"\0")
    name_at = []
    for name, *_ in rows:
        name_at.append(len(strtab))
        strtab += name.encode("utf-8", "surrogateescape") + b"\0"
    strtab = bytes(strtab) if name_bytes is None else name_bytes
    out = bytearray(64)
    headers = [bytes(shentsize)]
    for (_name, typ, body, f), nm in zip(rows, name_at):
        body = strtab if body is None else body
        off = len(out)
        if typ != SHT_NOBITS:
            out += body
        headers.append(_SHDR.pack(nm, typ, f.get("flags", 0), f.get("addr", 0), off,
                                  f.get("size", len(body)), f.get("link", 0), f.get("info", 0),
                                  f.get("addralign", 1), f.get("entsize", 0))
                       + bytes(shentsize - 64))
    count, strndx = len(headers), len(headers) - 1
    if extended:
        headers[0] = _SHDR.pack(0, 0, 0, 0, 0, count, strndx, 0, 0, 0) + bytes(shentsize - 64)
    shoff = len(out)
    out += b"".join(headers)
    struct.pack_into("<4sBBB", out, 0, b"\x7fELF", 2, 1, 1)
    struct.pack_into("<HHI", out, 0x10, 2, 190, 1)          # ET_EXEC, EM_CUDA, EV_CURRENT
    struct.pack_into("<Q", out, 0x28, shoff)
    struct.pack_into("<HHHHHH", out, 0x34, 64, 0, 0, shentsize,
                     0 if extended else count, SHN_XINDEX if extended else strndx)
    return bytes(out)


def _kernel_specs(strtab=b"\0k\0", st_names=(1,)):
    """One kernel ``k``: its sections, and a symbol table of the null symbol and one global entry
    function named at each of ``st_names`` in ``strtab``."""
    sym = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0) + b"".join(
        struct.pack("<IBBHQQ", at, 0x12, 0x10, 1, 0, 32) for at in st_names)
    return [
        (".text.k", SHT_PROGBITS, bytes(range(32)),
         {"flags": 6, "addralign": 128, "info": 0x12000003}),
        (".nv.shared.k", SHT_NOBITS, b"", {"flags": 3, "size": 1 << 20, "addralign": 16}),
        (".strtab", SHT_STRTAB, strtab, {}),
        (".symtab", SHT_SYMTAB, sym, {"link": 3, "info": 1, "entsize": 24, "addralign": 8}),
        (".nv.info.k", 0x70000000, b"\x04\x2f\x08\x00" + struct.pack("<II", 1, 40),
         {"link": 4, "info": 1, "addralign": 4}),
    ]


def test_every_header_field_reads_back_in_index_order():
    data = _image(_kernel_specs())
    secs = sections(data)
    assert [s.name for s in secs] == ["", ".text.k", ".nv.shared.k", ".strtab", ".symtab",
                                      ".nv.info.k", ".shstrtab"]
    text = secs[1]
    assert (text.type, text.flags, text.size, text.addralign, text.info) == \
        (SHT_PROGBITS, 6, 32, 128, 0x12000003)
    assert data[text.offset:text.offset + text.size] == bytes(range(32))
    # a NOBITS section's size describes memory, so it may run past the file
    assert secs[2].type == SHT_NOBITS and secs[2].size == 1 << 20
    symtab = secs[4]
    assert secs[symtab.link].name == ".strtab" and symtab.entsize == 24
    # the header offset points at the header the record was read from
    for s in secs:
        assert Section(s.name, *_SHDR.unpack_from(data, s.header)[1:], s.header) == s


def test_extended_numbering_reads_as_the_plain_table():
    plain, ext = _image(_kernel_specs()), _image(_kernel_specs(), extended=True)
    assert struct.unpack_from("<HH", ext, 0x3C) == (0, SHN_XINDEX)
    a, b = sections(plain), sections(ext)
    assert a[1:] == b[1:]
    assert (b[0].size, b[0].link) == (len(b), len(b) - 1)
    # section 0 differs only in the count it carries
    assert list(iter_sections(ext, strict=True))[1:] == list(iter_sections(plain, strict=True))[1:]


def test_a_table_past_0xff00_sections_takes_its_count_and_name_index_from_section_0():
    n = 0xFF10
    specs = [(".s%d" % i, SHT_PROGBITS, b"", {}) for i in range(n)]
    data = _image(specs, extended=True)
    secs = sections(data)
    assert len(secs) == n + 2 and secs[-1].name == ".shstrtab"
    assert secs[0xFF05].name == ".s%d" % (0xFF05 - 1)
    walked = list(iter_sections(data, strict=True))
    assert len(walked) == n + 2 and walked[-1][0] == ".shstrtab"


def test_buffers_read_alike():
    data = _image(_kernel_specs())
    assert sections(bytearray(data)) == sections(memoryview(data)) == sections(data)


@pytest.mark.parametrize("cut", [0, 4, 63])
def test_a_header_too_short_is_not_an_elf64_cubin(cut):
    data = _image(_kernel_specs())[:cut]
    with pytest.raises(ValueError, match="not an ELF64 little-endian cubin"):
        sections(data)
    assert list(iter_sections(data)) == []


def test_bad_magic_elf32_and_big_endian_are_refused():
    data = bytearray(_image(_kernel_specs()))
    elf32 = bytes(data[:4]) + b"\x01" + bytes(data[5:])
    big = bytes(data[:5]) + b"\x02" + bytes(data[6:])          # EI_DATA 2, ELFDATA2MSB
    for image in (elf32, big):
        with pytest.raises(ValueError, match="not an ELF64 little-endian cubin"):
            sections(image)
    assert list(iter_sections(big)) == []
    data[0] = 0
    with pytest.raises(ValueError, match="not an ELF64 little-endian cubin"):
        list(iter_sections(bytes(data), strict=True))


@pytest.mark.parametrize("extended", [False, True])
def test_a_truncated_table_refuses_strict_and_yields_nothing_lenient(extended):
    data = _image(_kernel_specs(), extended=extended)
    for cut in (len(data) - 1, len(data) - 64, struct.unpack_from("<Q", data, 0x28)[0] + 8):
        short = data[:cut]
        with pytest.raises(ValueError, match="corrupt section header table"):
            sections(short)
        with pytest.raises(ValueError, match="corrupt section header table"):
            list(iter_sections(short, strict=True))
        assert list(iter_sections(short)) == []


def _patched(data, at, fmt, *values):
    out = bytearray(data)
    struct.pack_into(fmt, out, at, *values)
    return bytes(out)


def test_corrupt_header_tables_are_refused():
    data = _image(_kernel_specs())
    count = struct.unpack_from("<H", data, 0x3C)[0]
    bad = [
        _patched(data, 0x28, "<Q", 0),                  # no table
        _patched(data, 0x3E, "<H", count),              # name table index past the table
        _patched(data, 0x3A, "<H", 32),                 # entries shorter than an Elf64_Shdr
        _patched(data, 0x3A, "<H", 0),
        _patched(data, 0x3C, "<H", count + 1),          # one entry more than the file holds
    ]
    for image in bad:
        with pytest.raises(ValueError, match="corrupt section header table"):
            sections(image)
        assert list(iter_sections(image)) == []


def test_an_extended_count_the_file_cannot_hold_is_refused_before_reading():
    """Section 0's count is unbounded (2**30 here, and 2**64 - 1); it must be checked against the
    file before anything is read or allocated with it, whatever e_shentsize says."""
    ext = _image(_kernel_specs(), extended=True)
    shoff = struct.unpack_from("<Q", ext, 0x28)[0]
    for count in (1 << 30, (1 << 64) - 1):
        for entsize in (64, 0):
            image = _patched(_patched(ext, shoff + 0x20, "<Q", count), 0x3A, "<H", entsize)
            with pytest.raises(ValueError, match="corrupt section header table"):
                sections(image)
    # a zero count in section 0 is no table either
    with pytest.raises(ValueError, match="corrupt section header table"):
        sections(_patched(ext, shoff + 0x20, "<Q", 0))


def test_a_name_table_past_the_file_is_refused():
    data = _image(_kernel_specs())
    secs = sections(data)
    names = secs[-1]
    image = _patched(data, names.header + 0x20, "<Q", len(data))
    with pytest.raises(ValueError, match="corrupt section string table"):
        sections(image)
    with pytest.raises(ValueError, match="corrupt section string table"):
        list(iter_sections(image, strict=True))
    assert list(iter_sections(image)) == []


def test_a_name_the_table_cannot_resolve_is_none_and_the_walk_skips_it():
    data = _image(_kernel_specs())
    secs = sections(data)
    past = _patched(data, secs[2].header, "<I", 10 ** 6)       # an offset past the name table
    got = sections(past)
    assert got[2].name is None and got[2].size == secs[2].size
    assert [w[0] for w in iter_sections(past, strict=True)] == \
        ["", ".text.k", ".strtab", ".symtab", ".nv.info.k", ".shstrtab"]
    # a name table whose last name has no NUL leaves that one name unresolved
    names = secs[-1]
    table = data[names.offset:names.offset + names.size]
    unterminated = _image(_kernel_specs(), name_bytes=table[:-1] + b"x")
    assert sections(unterminated)[-1].name is None
    assert [w[0] for w in iter_sections(unterminated)][-1] == ".nv.info.k"


def test_named_refuses_a_name_the_table_cannot_resolve():
    data = _image(_kernel_specs())
    assert sections(data, named=True) == sections(data)
    past = _patched(data, sections(data)[2].header, "<I", 10 ** 6)
    for kw in ({"named": True}, {"plain": True}):           # plain implies named
        with pytest.raises(ValueError, match="a section name outside the section name table"):
            sections(past, **kw)


def test_plain_refuses_wide_entries_and_extended_numbering_before_reading():
    data = _image(_kernel_specs())
    assert sections(data, plain=True) == sections(data)
    no_table = _patched(data, 0x28, "<Q", 0)
    for image in (_image(_kernel_specs(), shentsize=80), _image(_kernel_specs(), extended=True),
                  _patched(data, 0x3E, "<H", SHN_XINDEX),
                  _patched(_patched(no_table, 0x3A, "<H", 128), 0x3C, "<H", 3),
                  _patched(no_table, 0x3C, "<H", 0)):
        with pytest.raises(ValueError, match="malformed section table"):
            sections(image, plain=True)


def test_names_round_trip_their_bytes_and_the_walk_reads_them_as_ascii():
    specs = [(".text.ké", SHT_PROGBITS, b"\0" * 16, {}),
             (".text.\udcff", SHT_PROGBITS, b"\0" * 16, {})]     # the byte 0xff, not UTF-8
    data = _image(specs)
    secs = sections(data)
    assert secs[1].name.encode("utf-8", "surrogateescape") == b".text.k\xc3\xa9"
    assert secs[2].name.encode("utf-8", "surrogateescape") == b".text.\xff"
    walked = [w[0] for w in iter_sections(data)]
    assert walked[1:3] == [".text.k��", ".text.�"]


def test_the_walk_yields_name_header_offset_and_size():
    data = _image(_kernel_specs())
    walked = list(iter_sections(data))
    assert walked == [(s.name, s.header, s.offset, s.size) for s in sections(data)]
    assert all(len(row) == 4 for row in walked)


def test_entries_larger_than_an_elf64_shdr_are_read_at_their_stride():
    wide = _image(_kernel_specs(), shentsize=80)
    assert [s[:-1] for s in sections(wide)] == [s[:-1] for s in sections(_image(_kernel_specs()))]


def _all_named_at(data, at):
    """``data`` with every section header's name at offset ``at`` of the name table."""
    shoff, = struct.unpack_from("<Q", data, 0x28)
    out = bytearray(data)
    for i in range(struct.unpack_from("<H", data, 0x3C)[0]):
        struct.pack_into("<I", out, shoff + 64 * i, at)
    return bytes(out)


def test_max_sections_refuses_a_longer_table_before_reading_a_header():
    data = _image(_kernel_specs())
    n = len(sections(data))
    assert sections(data, max_sections=n) == sections(data)
    # the name table past the file, which only reading its header would find
    corrupt = _patched(data, sections(data)[-1].header + 0x20, "<Q", len(data))
    with pytest.raises(ValueError, match="section table exceeds max_sections"):
        sections(corrupt, max_sections=n - 1)


def test_max_name_bytes_counts_every_name_byte():
    data = _image(_kernel_specs())
    total = sum(len(s.name) for s in sections(data))
    assert sections(data, max_name_bytes=total) == sections(data)
    with pytest.raises(ValueError, match="section names exceed max_name_bytes"):
        sections(data, max_name_bytes=total - 1)


def test_names_with_no_nul_are_charged_the_table_they_scan():
    """A name with no NUL after it counted nothing toward the
    cap, yet its search ran to the table's end, so headers pointing into a NUL-free table cost
    their count times the table before any refusal. Each name now costs the bytes it scans, so the
    cap refuses such a table, and so does the image's own size when no cap is given."""
    specs = [(".s", SHT_PROGBITS, b"", {})] * 64
    data = _all_named_at(_image(specs, name_bytes=b"\0" + b"x" * 4096), 1)
    for kw in ({}, {"max_name_bytes": 8192}):
        with pytest.raises(ValueError, match="section names exceed max_name_bytes"):
            sections(data, **kw)
    assert list(iter_sections(data)) == []


def test_sections_sharing_one_long_name_are_refused_past_the_image_size():
    """With no cap, headers sharing one long name decoded it once each,
    so a small image grew gigabytes of strings. The names of one table may take no more bytes than
    the image holds, whatever cap is given, and a cubin's names, each stored once, never do."""
    specs = [(".s", SHT_PROGBITS, b"", {})] * 64
    table = b"\0" + b"x" * 4096 + b"\0"
    for kw in ({}, {"max_name_bytes": 1 << 30}):
        with pytest.raises(ValueError, match="section names exceed max_name_bytes"):
            sections(_all_named_at(_image(specs, name_bytes=table), 1), **kw)
    # the same headers sharing the empty name at the table's end read
    assert {s.name for s in sections(_all_named_at(_image(specs, name_bytes=table), 4097))} == {""}


def test_the_symbol_reader_reads_every_field():
    data = _image(_kernel_specs())
    assert [tuple(s) for s in iter_symtab(data)] == [("", 0, 0, 0, 0, 0), ("k", 0x12, 0x10, 1, 0, 32)]


@pytest.mark.parametrize("strtab, at", [(b"\0k\0", 3), (b"\0k\0", 1 << 20), (b"\0k", 1)])
def test_a_symbol_name_the_string_table_cannot_resolve_is_refused(strtab, at):
    """An offset past the string table, or a name with no NUL after it,
    read as None, which the entry catalog skipped, so the catalog of a malformed cubin could
    resolve another function. The reader refuses it."""
    with pytest.raises(ValueError, match="a symbol name outside the symbol name table"):
        list(iter_symtab(_image(_kernel_specs(strtab, [at]))))


def test_symbol_names_are_bounded_by_max_name_bytes_and_the_image_size():
    """Nothing bounded the symbol names without a cap, so
    symbols sharing one long name decoded it once each. Their bytes count against max_name_bytes
    and the image's own size before any is decoded."""
    strtab = b"\0" + b"x" * 4096 + b"\0k\0"
    data = _image(_kernel_specs(strtab, [4098] * 64))
    assert [s.name for s in iter_symtab(data, max_name_bytes=64)][1:] == ["k"] * 64
    with pytest.raises(ValueError, match="symbol names exceed max_name_bytes"):
        list(iter_symtab(data, max_name_bytes=63))
    with pytest.raises(ValueError, match="symbol names exceed max_name_bytes"):
        list(iter_symtab(_image(_kernel_specs(strtab, [1] * 64))))
