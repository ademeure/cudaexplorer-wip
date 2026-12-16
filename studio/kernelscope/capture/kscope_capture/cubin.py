"""What a cubin says about itself, read with the standard library (the client often has no CUDA
tools): entry kernels, ``KPARAM_INFO`` layouts (as ``cuobjdump -elf`` prints), ``REQNTID`` block and
``CTA_PER_CLUSTER``, static shared memory, the suffixed arch (the recorded ``-arch``, else the
PTX ``.target``, else the ELF SM), the embedded PTX and cuTile's Tile IR. Attribute codes checked
against cuobjdump (CUDA 13.4); ``tests/test_capture.py`` keeps them honest.
"""
from __future__ import annotations

import re
import struct
from typing import Iterator

from .bundle import elf_arch, section_headers

EIATTR_REQNTID = 0x10
EIATTR_KPARAM_INFO = 0x17
EIATTR_CTA_PER_CLUSTER = 0x3D
EIATTR_KPARAM_INFO_V2 = 0x45

_EIFMT_SVAL = 0x04          # a record with a u16 size and that many bytes


def sections(elf: bytes) -> dict[str, tuple[int, bytes]]:
    """``{name: (sh_size, bytes)}``; NOBITS sections have empty bytes. A malformed cubin is a
    ``bad_cubin`` :class:`BundleError` (:func:`~kscope_capture.bundle.section_headers`)."""
    return {s.name: (s.size, b"" if s.type == 8 else elf[s.offset: s.offset + s.size])  # NOBITS
            for s in section_headers(elf)}


def _nv_info(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Each ``(attribute, value bytes)`` of one ``.nv.info.<symbol>`` section, read as it is asked for, so a hostile
    section of millions of records is never held at once."""
    i = 0
    while i + 4 <= len(data):
        fmt, attr = data[i], data[i + 1]
        if fmt == _EIFMT_SVAL:
            size, = struct.unpack_from("<H", data, i + 2)
            yield attr, data[i + 4: i + 4 + size]
            i += 4 + size
        else:
            yield attr, data[i + 2: i + 4]
            i += 4


def kernels(elf: bytes) -> dict[str, dict]:
    """``{symbol: {"params": [(ordinal, offset, size)], "block": [x,y,z] | None,
    "cluster": [x,y,z] | None, "smem_static": n}}`` for every entry."""
    secs = sections(elf)
    out: dict[str, dict] = {}
    for name in secs:
        if not name.startswith(".text."):
            continue
        sym = name[len(".text."):]
        k = {"params": [], "block": None, "cluster": None,
             "smem_static": secs.get(f".nv.shared.{sym}", (0, b""))[0]}
        info = secs.get(f".nv.info.{sym}")
        if info is None:
            continue                             # a device function, not an entry
        for attr, val in _nv_info(info[1]):
            if attr == EIATTR_KPARAM_INFO and len(val) >= 12:
                _, ordinal, offset, flags = struct.unpack_from("<IHHI", val)
                k["params"].append((ordinal, offset, (flags >> 18) & 0x3FFF))
            elif attr == EIATTR_KPARAM_INFO_V2 and len(val) >= 10:
                _, ordinal, offset, size = struct.unpack_from("<IHHH", val)
                k["params"].append((ordinal, offset, size))
            elif attr == EIATTR_REQNTID and len(val) >= 12:
                k["block"] = list(struct.unpack_from("<III", val))
            elif attr == EIATTR_CTA_PER_CLUSTER and len(val) >= 12:
                k["cluster"] = list(struct.unpack_from("<III", val))
        k["params"].sort()
        out[sym] = k
    return out


def ptx_text(elf: bytes) -> str | None:
    """The PTX the compiler embedded (``.nv_debug_ptx_txt``), if any."""
    d = sections(elf).get(".nv_debug_ptx_txt")
    return d[1].rstrip(b"\0").decode("utf-8", "replace") if d and d[1] else None


def tileir_text(elf: bytes) -> str | None:
    """cuTile's Tile IR text (``.nv.tileir.debug_txt*``), if any."""
    for name, (_, data) in sections(elf).items():
        if name.startswith(".nv.tileir.debug_txt") and data:
            return data.rstrip(b"\0").decode("utf-8", "replace")
    return None


_ARCH_FLAG = re.compile(rb"-arch[= ]+(sm_[0-9]{2,3}[af]?)\b")
_PTX_TARGET = re.compile(r"^\s*\.target\s+(sm_[0-9]{2,3}[af]?)\b", re.M)


def arch(elf: bytes, ptx: str | None = None) -> str:
    """The cubin's suffixed arch (``sm_100a``): the suffix from the recorded ``-arch``, else the
    PTX ``.target``, either agreeing with the ELF header's SM number."""
    sm = elf_arch(elf)
    cands = [m.group(1).decode() for m in _ARCH_FLAG.finditer(elf)]
    if ptx:
        cands += _PTX_TARGET.findall(ptx)
    for c in cands:
        if int(re.match(r"sm_([0-9]+)", c).group(1)) == sm:
            return c
    return f"sm_{sm}"
