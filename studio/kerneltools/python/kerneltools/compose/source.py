"""A cubin the composer reads functions from, and the function trees it copies.

A **tree** is a function with every function it calls, transitively. The composer copies a template's
functions as one block, its **unit**: ptxas lays them out after the kernel's own rows, in an order that may
interleave two trees, so a tree's analyses run over the unit's rows. A copy moved by a multiple of 128 bytes
keeps every branch, call and jump-table entry inside it right (each is relative to its own row or to the
kernel's start), so only returns, baked return addresses and constant reads need rewriting (link.py).
"""
from __future__ import annotations

import io
import os
import struct
from dataclasses import dataclass
from functools import cached_property

from kerneltools.compose import sass as S
from kerneltools.compose.sass import Refused  # noqa: F401  (raised here, and imported from here by the others)
from kerneltools.sassedit import linked


FRAME_SIZE = 0x11                 # EIATTR_FRAME_SIZE: (symbol index, bytes)
REGCOUNT = 0x2f                   # EIATTR_REGCOUNT: (symbol index, registers)
#: the shared bytes the driver reserves below a kernel's own (sm_90 and later), where ``extern __shared__`` starts
#: in a kernel with no static shared memory: the composed programs and every copied function address it there
SMEM_BASE = 0x400


@dataclass(frozen=True)
class ConstSymbol:
    name: str
    offset: int
    size: int


class Source:
    """One cubin with one kernel, the way nvcc builds a template or a shell."""

    def __init__(self, path: str | os.PathLike, arch: str):
        if isinstance(path, os.PathLike):   # a pathlib.Path, as main took and spec.load takes
            path = os.fspath(path)
        if not isinstance(path, str) or not path or "\x00" in path:
            raise Refused(f"invalid cubin path: {path!r}")
        self.path, self.arch = path, arch
        try:
            with open(path, "rb") as f:
                self.data = f.read()
        except (OSError, ValueError) as exc:
            raise Refused(f"{path}: cannot read cubin: {exc}") from None
        from elftools.common.exceptions import ELFError
        from kerneltools.gpu_arch import elf_arch, fleet_arch
        try:
            found_arch = elf_arch(self.data)
            target_arch = fleet_arch(arch)
        except (ELFError, ValueError, KeyError, IndexError, struct.error) as exc:
            raise Refused(f"{path}: invalid cubin ELF: {exc}") from None
        if found_arch is None or found_arch != target_arch:
            raise Refused(f"{path}: the cubin is built for {found_arch}, the composition for {arch}")
        try:
            fns = linked.functions(self.data)
            kernels = [f for f in fns if f.layout == linked.KERNEL]
            if len(kernels) != 1:
                raise Refused(f"{path}: the composer reads cubins with one kernel; this one has "
                              f"{len(kernels)} ({', '.join(k.symbol for k in kernels)})")
            self.kernel = kernels[0].symbol
            self.functions = sorted((f for f in fns if f.section == self.kernel and f.layout != linked.KERNEL),
                                    key=lambda f: f.offset)
            self.sections, self.sizes = self._sections()
            static = self.sizes.get(".nv.shared." + self.kernel, 0)
            if static not in (0, SMEM_BASE):
                raise Refused(f"{path}: {self.kernel}'s shared memory is 0x{static:x} bytes before its dynamic window, "
                              f"not the driver's 0x{SMEM_BASE:x}: static shared memory moves the window, which the "
                              f"composed code addresses at 0x{SMEM_BASE:x}")
            for name in (".rel.nv.constant3", ".rela.nv.constant3"):
                if self.sizes.get(name):
                    raise Refused(f"{path}: {name}: its __constant__ data holds addresses the loader fills in, which a "
                                  f"copy of the bytes would lose")
            text = self.sections[".text." + self.kernel]
            self.text_size = len(text)
            # the section's bytes may stop short of its size, which is all linked.functions checks
            short = next((f for f in fns if f.section == self.kernel and f.offset + f.size > self.text_size), None)
            if short is not None:
                raise Refused(f"{path}: the symbol table places {short.symbol} up to byte "
                              f"0x{short.offset + short.size:x} of .text.{self.kernel}, but the cubin holds only "
                              f"0x{self.text_size:x} bytes of it: a truncated or corrupted cubin")
            self.words = S.words_of(text, 0, len(text))
        except Refused:
            raise
        except (ELFError, ValueError, KeyError, IndexError, struct.error, OSError) as exc:
            raise Refused(f"{path}: unreadable or malformed cubin: {exc}") from None

    def _sections(self) -> tuple:
        """``({name: bytes}, {name: size})``; a NOBITS section has no bytes, only its size."""
        from elftools.elf.elffile import ELFFile
        elf = ELFFile(io.BytesIO(self.data))
        return ({s.name: s.data() if s["sh_type"] != "SHT_NOBITS" else b"" for s in elf.iter_sections()},
                {s.name: s["sh_size"] for s in elf.iter_sections()})

    @cached_property
    def texts(self) -> list[str]:
        return S.decode(self.words, self.arch)

    @cached_property
    def const3(self) -> dict:
        """The OBJECT symbols in the cubin's ``.nv.constant3``, by name."""
        from elftools.common.exceptions import ELFError
        from elftools.elf.elffile import ELFFile
        try:
            elf = ELFFile(io.BytesIO(self.data))
            names = [s.name for s in elf.iter_sections()]
            if ".nv.constant3" not in names:
                return {}
            index = names.index(".nv.constant3")
            symtab = elf.get_section_by_name(".symtab")
            if symtab is None:
                return {}
            out = {}
            for sym in symtab.iter_symbols():
                if sym["st_shndx"] == index and sym["st_info"]["type"] == "STT_OBJECT":
                    out[sym.name] = ConstSymbol(sym.name, sym["st_value"], sym["st_size"])
            return out
        except (ELFError, ValueError, KeyError, IndexError, struct.error) as exc:
            raise Refused(f"{self.path}: malformed cubin .nv.constant3/.symtab: {exc}") from None

    def _kernel_record(self, attr: int) -> int | None:
        """The value of the kernel's ``attr`` record in the global ``.nv.info`` (symbol index, u32), or None."""
        from elftools.common.exceptions import ELFError
        from elftools.elf.elffile import ELFFile
        from rsi_core import nvinfo_tables
        try:
            symtab = ELFFile(io.BytesIO(self.data)).get_section_by_name(".symtab")
            if symtab is None:
                raise Refused(f"{self.path}: cubin has no .symtab")
            index = next(
                (i for i, sym in enumerate(symtab.iter_symbols()) if sym.name == self.kernel),
                None,
            )
            if index is None:
                raise Refused(f"{self.path}: kernel {self.kernel!r} missing from .symtab")
            for rec in nvinfo_tables.records(self.section(".nv.info")):
                if rec.attr == attr and le32(rec.payload, 0) == index:
                    return le32(rec.payload, 4)
            return None
        except (ELFError, ValueError, KeyError, IndexError, struct.error) as exc:
            raise Refused(f"{self.path}: malformed cubin metadata: {exc}") from None

    @cached_property
    def frame(self) -> int:
        """The kernel's own frame (EIATTR_FRAME_SIZE): in a whole-program link every function spills into it, from
        R1."""
        return self._kernel_record(FRAME_SIZE) or 0

    @cached_property
    def regcount(self) -> int:
        """The registers each of the kernel's threads launches with (EIATTR_REGCOUNT)."""
        n = self._kernel_record(REGCOUNT)
        if n is None:
            raise Refused(f"{self.path}: no EIATTR_REGCOUNT record for {self.kernel}")
        return n

    def section(self, name: str) -> bytes:
        return self.sections.get(name, b"")

    def function_at(self, offset: int):
        for f in self.functions:
            if f.offset == offset:
                return f
        return None

    def call_target(self, row: int) -> int | None:
        """The byte offset a ``CALL.REL`` at ``row`` calls, or None for another row."""
        m = S.CALL_REL.match(self.texts[row])
        return row * S.ROW + int(m.group("disp"), 16) if m else None

    @cached_property
    def unit(self) -> tuple:
        """``(start, end)``: the template's functions, all of them, which the composer copies as one block so that
        every call between them stays right. ptxas lays them out after the kernel's own rows."""
        if not self.functions:
            raise Refused(f"{self.path}: {self.kernel} has no functions to copy")
        start = min(f.offset for f in self.functions)
        if start == 0:
            raise Refused(f"{self.path}: a function starts at row 0, where {self.kernel}'s entry is")
        return start, max(f.offset + f.size for f in self.functions)

    def tree(self, name: str) -> "Tree":
        """The function ``name`` and every function it calls, transitively, over the rows of the unit."""
        if not isinstance(name, str) or not name:
            raise Refused(f"{self.path}: invalid symbol name {name!r}")
        from elftools.common.exceptions import ELFError
        try:
            entry = linked.resolve(self.data, name)
        except (ELFError, ValueError, KeyError, IndexError, struct.error) as exc:
            raise Refused(f"{self.path}: cannot resolve symbol {name!r}: {exc}") from None
        if entry.section != self.kernel or entry.layout == linked.KERNEL:
            raise Refused(f"{self.path}: {name} is not a device function inside {self.kernel}")
        members, todo = {entry.offset: entry}, [entry]
        while todo:
            fn = todo.pop()
            for row in range(fn.offset // S.ROW, (fn.offset + fn.size) // S.ROW):
                text = self.texts[row]
                if S.root(text) == "CALL":
                    target = self.call_target(row)
                    callee = self.function_at(target) if target is not None else None
                    if callee is None:
                        raise Refused(f"{self.path}: {fn.name} row 0x{row * S.ROW:x} is a call the composer "
                                      f"cannot follow: {text!r}")
                    if callee.offset not in members:
                        members[callee.offset] = callee
                        todo.append(callee)
        start, end = self.unit
        return Tree(self, entry, sorted(members.values(), key=lambda f: f.offset), start, end)


@dataclass
class Tree:
    """A function and its callees (``members``), inside the rows ``[start, end)`` of their unit."""
    source: Source
    entry: object                     # linked.Function
    members: list
    start: int
    end: int

    @property
    def name(self) -> str:
        return self.entry.name

    @property
    def rows(self) -> range:
        return range(self.start // S.ROW, self.end // S.ROW)

    @property
    def size(self) -> int:
        return self.end - self.start

    def texts(self) -> list[str]:
        return self.source.texts[self.start // S.ROW:self.end // S.ROW]

    def words(self) -> list[int]:
        return self.source.words[self.start // S.ROW:self.end // S.ROW]

def le32(data: bytes, at: int) -> int:
    return struct.unpack_from("<I", data, at)[0]
