"""The functions a linked cubin holds, so that an edit can name one of them (KernelScope the reported case).

A persistent megakernel's components are __noinline__ device functions, linked from LTO-IR. When ptxas
compiles the whole program once, each component lives inside its kernel's .text section as a local
FUNC symbol, ``$<kernel>$<symbol>`` (ptxas's own helpers read ``$__internal_<n>_$<symbol>``), called by
CALL.REL. When the link is partial (some objects already SASS), each has a .text.<symbol> section of its
own, called by CALL.ABS through a relocation. ``functions`` lists both kinds and the kernels, and
``resolve`` finds one by name.
"""
from __future__ import annotations

import io
import re
import struct
from dataclasses import dataclass

#: inside a kernel's own .text section, from a whole-program link
WHOLE_PROGRAM = "whole-program"
#: a device function with a .text section of its own, from a partial link
OWN_SECTION = "own-section"
#: a kernel entry, which holds its own section
KERNEL = "kernel"

#: CUDA's st_other bit for a kernel entry (readelf prints it as `[<other>: 10]`)
_STO_CUDA_ENTRY = 0x10
_STT_FUNC = 2
_LOCAL_PREFIX = re.compile(r"^\$(?:[^$]+|__internal_\d+_)\$")


@dataclass(frozen=True)
class Function:
    """One function of a cubin: ``section`` is the .text.<section> that holds it, ``offset`` and ``size``
    its bytes there."""
    section: str
    symbol: str
    offset: int
    size: int
    layout: str

    @property
    def name(self) -> str:
        """The symbol without the ``$<kernel>$`` a whole-program link puts before it."""
        return _LOCAL_PREFIX.sub("", self.symbol)

    @property
    def rows(self) -> tuple[int, int]:
        """Its rows in the section's listing, ``(first, past the last)``."""
        return self.offset // 16, (self.offset + self.size) // 16


def functions(cubin: bytes) -> list[Function]:
    """Every function the cubin's symbol table places in a .text section, in section and offset order.
    ValueError when the cubin cannot be read, has no symbol table, or places two functions of one section
    over each other or one past the section's end (a table whose rows no dump could trust)."""
    try:
        from elftools.elf.elffile import ELFFile
        elf = ELFFile(io.BytesIO(cubin))
        sections = list(elf.iter_sections())
        symtab = elf.get_section_by_name(".symtab")
        strtab = sections[symtab["sh_link"]].data() if symtab is not None else b""
        raw = symtab.data() if symtab is not None else b""
    except Exception as e:                                # noqa: BLE001 - pyelftools raises many kinds
        raise ValueError(f"the cubin cannot be read: {e}")
    if symtab is None:
        raise ValueError("the cubin has no symbol table")
    texts = {i: s.name[len(".text."):] for i, s in enumerate(sections) if s.name.startswith(".text.")}
    out, sizes = [], {}
    # the raw Elf64_Sym records: pyelftools' parse of st_other drops CUDA's entry bit
    for at in range(0, len(raw) - len(raw) % 24, 24):
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", raw, at)
        section = texts.get(st_shndx)
        if st_info & 0xf != _STT_FUNC or section is None:
            continue
        symbol = strtab[st_name:strtab.index(b"\0", st_name)].decode()
        layout = WHOLE_PROGRAM if symbol != section else KERNEL if st_other & _STO_CUDA_ENTRY else OWN_SECTION
        out.append(Function(section, symbol, st_value, st_size, layout))
        sizes[section] = sections[st_shndx]["sh_size"]
    out.sort(key=lambda f: (f.section, f.offset, f.layout == WHOLE_PROGRAM))
    inside = [f for f in out if f.layout == WHOLE_PROGRAM and f.size]
    for a, b in zip(inside, inside[1:]):
        if a.section == b.section and a.offset + a.size > b.offset:
            raise ValueError(f"the symbol table places {a.symbol} over {b.symbol} in .text.{a.section}")
    for f in inside:
        if f.offset + f.size > sizes[f.section]:
            raise ValueError(f"the symbol table places {f.symbol} past the end of .text.{f.section}")
    return out


def resolve(cubin: bytes, name: str) -> Function:
    """The function ``name`` names: its symbol, or the symbol without the ``$<kernel>$`` prefix. A name
    two functions share (a component a whole-program link copied into two kernels) refuses, naming both
    symbols; ValueError when nothing matches."""
    fns = functions(cubin)
    exact = [f for f in fns if f.symbol == name]
    hits = exact or [f for f in fns if f.name == name]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"{name!r} names {len(hits)} functions; name one by its symbol: "
                         + ", ".join(f.symbol for f in hits))
    raise ValueError(f"{name!r} names no function of the cubin; its functions: "
                     + ", ".join(f.name for f in fns))
