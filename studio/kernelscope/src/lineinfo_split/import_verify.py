"""Whether an imported cubin is what this server's ptxas builds from its PTX (docs/IMPORT_BINARY.md
§11).

Every DSL cubin carries a ``.note.nv.tkinfo`` build note naming the ptxas that built it and that
ptxas's options. :func:`check` rebuilds the import's PTX with one of this deployment's ptxas builds
(:func:`candidates`): the note's exact version, else the nearest newer patch of its release, else the
next newer release, from the shipped builds (:mod:`.import_ptxas`, NVIDIA's own builds, pinned by
sha256) and this server's own, and with none newer the newest here; one that does not take the PTX
gives way to the next. It builds under the note's options (and, for a DSL that passes options its
notes leave out, those too), and compares the two cubins by default-deny: the ELF header, the
program headers, every symbol and every section must match, by name, with section indices read as
the names they point at and symbol indices as the whole symbols they point at. Only the sections in
:func:`_exempt` may differ (unloaded debug and line info, the build note and the string tables),
and what only describes the build (:func:`_descriptive_attr`, :data:`_DESCRIPTIVE_SECTIONS`): the
CUDA API version and source language a kernel names, an unused pre-exit flag and the toolkit note.
So the code, the register counts, the constant banks, the driver compatibility records and every
attribute that sets a kernel's resources or that the driver patches its code by must be ptxas's
own. ptxas 13.4 does not always build the same words
from the same PTX, so a code mismatch is built again, up to :data:`BUILDS_PER_SET` times per
option set; any build that matches proves the words are this ptxas's output. On a match the
rebuilt cubin and then the imported bytes are recorded as compiler output in the verdict store
(kerneltools.sassedit ``record_compiled``), so the base and every checked edit of it read as a
native build's do. Anything else reads unverified, and the result says why in a few words. One
check builds at a time, and a rebuild that differs only in code or register counts under the
same ptxas is checked at most :data:`MAX_RUNS` times for the same bytes.

The PTX is ptxas's input, never DSL source: KernelScope still compiles no DSL (§0). Which PTX is
used does not matter to the verdict, because matching words are the proof. The build note comes
from an uploaded file, so only options in :data:`_OPTIONS` reach ptxas; any other option makes the
import unverified, and no output or input path ever comes from the note. A cubin whose sections
could read differently to two ELF readers (a section name twice, or a ``.text`` section that holds
no code), or whose symbol tables name a symbol twice or name a section symbol after another
section, is refused before ptxas runs."""
from __future__ import annotations

import collections
import hashlib
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import traceback
from typing import Dict, List, Optional, Tuple

from rsi_core.elf_sections import sections as elf_sections
from rsi_core.io import atomic_write_bytes

from . import import_ptxas

# @3: the build is picked in candidates' order and the compare lets what only describes the build differ, so a result
# of @2 is checked again
SCHEMA = "lineinfo-split/import-check@3"
# a DSL kernel builds in well under a second here; this bounds a pathological PTX
PTXAS_TIMEOUT_S = 120.0
# a check that could come out otherwise (a timeout, a killed ptxas) is not run again before this
RETRY_S = 15 * 60
# completed compares of the same bytes under the same ptxas whose rebuild differed only in code
# or register counts: the last one's answer is final, so such a check is never rerun without end
MAX_RUNS = 2
# the names one symbol table may spell out, as a multiple of its string table, as import_loc.SYMBOL_NAME_SHARE:
# names may share a tail, but a hostile table names one long string from many symbols
_SYMBOL_NAME_SHARE = 4
# builds of one option set before a mismatch counts, since ptxas 13.4 does not always build the
# same words from the same PTX
BUILDS_PER_SET = 8
# all the builds of one check stop here, and a check cut short is not final; it starts once
# the check may build, and a check waits for another this long at most
CHECK_BUDGET_S = 300.0
# one check builds at a time in this process (one server): each runs up to 16 ptxas builds
_ONE_AT_A_TIME = threading.Semaphore(1)
_BUSY = "another import check was running"
# Options a DSL passes to ptxas that its build note leaves out, tried after the note's own.
# Triton 3.7 and 3.8 always add --regAllocOptLevel=2 (triton/backends/nvidia/compiler.py,
# make_cubin), which changes a matmul's code.
_DSL_EXTRA = {"triton": (("--regAllocOptLevel=2",),)}
# the ELF note that carries a cubin's build facts: owner "NVIDIA Corp", type 2000
_NOTE_SECTION = ".note.nv.tkinfo"
# each PTX module opens with its own .version directive
_PTX_VERSION_RE = re.compile(r"^[ \t]*\.version[ \t]", re.M)
_NOTE_OWNER = b"NVIDIA Corp\0"
_NOTE_TYPE = 2000
# the note's descriptor: a format word, then string-table offsets of the object name, the tool,
# its version, its build and its options
_NOTE_FIELDS = 6
_TOOL = re.compile(r"ptxas(-[A-Za-z0-9_]+)?")
_VERSION = re.compile(r"release (\d+\.\d+), V(\d+(?:\.\d+)+)")
_ARCH = re.compile(r"sm_(\d{2,3})[af]?")
# cuTile's PTX ends in the Tile IR it came from, which names a source file the embedded copy
# leaves out, so ptxas refuses it; the section holds no code
_TILE_IR_SECTION = ".nv_intermediate_source_section {"
# ptxas's warning for a `.pragma` it does not take (cuTile's compiler passes its own knobs)
_KNOB_IGNORED = re.compile(r"Pragma '[^']*' unsupported")

# ptxas options a build note may carry: spelling -> (canonical, value kind). None takes no value.
_OPTIONS = {
    "-arch": ("-arch", "arch"), "--gpu-name": ("-arch", "arch"),
    "-O": ("-O", "level"), "--opt-level": ("-O", "level"),
    "-lineinfo": ("-lineinfo", None), "--generate-line-info": ("-lineinfo", None),
    "-g": ("-g", None), "--device-debug": ("-g", None),
    "-fmad": ("--fmad", "bool"), "--fmad": ("--fmad", "bool"),
    "-maxrregcount": ("--maxrregcount", "count"), "--maxrregcount": ("--maxrregcount", "count"),
    # Triton's own: debug sections off (TRITON_DISABLE_LINE_INFO), and its register allocator
    # level (not in its notes; see _DSL_EXTRA)
    "-suppress-debug-info": ("--suppress-debug-info", None),
    "--suppress-debug-info": ("--suppress-debug-info", None),
    "--regAllocOptLevel": ("--regAllocOptLevel", "digit"),
    # nvcc's note always names the 64-bit machine, ptxas's default
    "-m": ("-m", "bits"), "--machine": ("-m", "bits"),
}
# options that only change what ptxas prints: a rebuild with and without each differs only in
# .note.nv.tkinfo, which names the options (a synthetic kernel on ptxas 13.5)
_DROPPED = frozenset({"-v", "--verbose", "-warn-spills", "--warn-on-spills",
                      "-warn-lmem-usage", "--warn-on-local-memory-usage"})
_VALUES = {"arch": re.compile(r"sm_\d{2,3}[af]?"), "level": re.compile(r"[0-4]"),
           "bool": re.compile(r"true|false"), "count": re.compile(r"\d{1,3}"),
           "digit": re.compile(r"\d"), "bits": re.compile(r"64")}


class Unverified(Exception):
    """Why an import cannot be verified, in a few words, and whether a later try could differ.
    ``differs``: a completed compare found the rebuild differs only in code or register
    counts, the one answer that counts toward :data:`MAX_RUNS`. ``other_ptxas``: the compare
    differed with no build of the note's own ptxas version here, the case a user step can fix."""

    def __init__(self, why: str, detail: Optional[str] = None, *, final: bool = True,
                 differs: bool = False, other_ptxas: bool = False):
        super().__init__(why)
        self.why, self.detail, self.final, self.differs = why, detail, final, differs
        self.other_ptxas = other_ptxas


def _sha(data) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


# ELF facts read here
_PROGBITS, _SYMTAB, _STRTAB, _NOBITS, _RELA, _REL = 1, 2, 3, 8, 4, 9
# CUDA's own section types: kernel attributes (.nv.info) and the call graph, then their Mercury
# twins (.nv.merc.*), which hold the code and its tables in the form the driver can finalize again
_INFO_TYPES = (0x70000000, 0x70000083)
_CALLGRAPH_TYPES = (0x70000001, 0x7000008a)
_SYMTAB_TYPES = (_SYMTAB, 0x70000085)
_RELA_TYPES = (_RELA, 0x70000082)
_SHF_INFO_LINK = 0x40          # sh_info holds a section's index
_STT_SECTION = 3
_SHN_SPECIAL = {0: "", 0xfff1: "ABS", 0xfff2: "COMMON"}
# one section header with its bytes (``data`` None for NOBITS)
_Section = collections.namedtuple(
    "_Section", "name type flags addr offset size link info align entsize data")
_Elf = collections.namedtuple("_Elf", "header segments sections")


def _parse(cubin: bytes) -> _Elf:
    """The ELF header fields, program headers and sections of a 64-bit little-endian cubin, NOBITS
    sections included; :class:`Unverified` when they do not parse."""
    c = bytes(cubin)
    try:
        table = elf_sections(c, plain=True)
        (e_type, machine, version, entry, phoff, _shoff, flags, ehsize, phentsize, phnum,
         shentsize, _shnum, _shstrndx) = struct.unpack_from("<HHIQQQIHHHHHH", c, 16)
        if phnum and (phentsize != 56 or phoff + phnum * 56 > len(c)):
            raise ValueError("the program header table is out of bounds")
        # what the loader reads from the header; the offsets and counts follow the layout
        header = {"ident": c[:16].hex(), "type": e_type, "machine": machine, "version": version,
                  "entry": entry, "flags": flags, "ehsize": ehsize, "phentsize": phentsize,
                  "shentsize": shentsize}
        segments = [struct.unpack_from("<IIQQQQQQ", c, phoff + i * 56) for i in range(phnum)]
        sections = []
        for name, typ, sflags, addr, off, size, link, info, align, entsize, _hdr in table:
            name = name.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
            data = None
            if typ != _NOBITS:
                if off + size > len(c):
                    raise ValueError("section %s runs past the file" % _clip(name))
                data = c[off:off + size]
            sections.append(_Section(name, typ, sflags, addr, off, size, link, info, align,
                                     entsize, data))
        return _Elf(header, segments, sections)
    except (ValueError, IndexError, struct.error) as e:
        raise Unverified("its ELF sections cannot be read", str(e))


def _well_formed(table: List[_Section]) -> None:
    """Each section but the null one has a name, each name appears once, and each ``.text.*``
    section holds code, so every ELF reader sees the same sections and each can be matched to the
    rebuild's; :class:`Unverified` names the first that does not."""
    seen: Dict[str, int] = {}
    for i, sec in enumerate(table):
        if i and not sec.name:
            raise Unverified("its sections are malformed", "section %d has no name" % i)
        if sec.name:
            seen[sec.name] = seen.get(sec.name, 0) + 1
        if sec.name.startswith(".text.") and sec.type != _PROGBITS:
            raise Unverified("its sections are malformed", "%s holds no code (section type %d)"
                             % (_clip(sec.name, 80), sec.type))
    twice = sorted(n for n, k in seen.items() if k > 1)
    if twice:
        raise Unverified("its sections are malformed",
                         "%s appears %d times" % (_clip(twice[0], 80), seen[twice[0]]))


def _cstr(table: bytes, at: int) -> str:
    if not 0 <= at < len(table):
        raise ValueError("an offset past the note's strings")
    end = table.index(b"\0", at)
    return table[at:end].decode("utf-8", "replace")


def build_note(cubin: bytes) -> dict:
    """``{tool, version, release, options}`` from the cubin's ``.note.nv.tkinfo``, where
    ``version`` is ``13.4.92`` and ``release`` ``13.4``; :class:`Unverified` when there is not
    exactly one readable note."""
    found = [sec.data for sec in _parse(cubin).sections if sec.name == _NOTE_SECTION]
    if len(found) > 1:
        raise Unverified("the cubin has %d ptxas build notes" % len(found))
    raw = found[0] if found else None
    if not raw:
        raise Unverified("the cubin has no ptxas build note")
    notes, i = [], 0
    try:
        while i + 12 <= len(raw):
            namesz, descsz, ntype = struct.unpack_from("<III", raw, i)
            name_at = i + 12
            desc_at = name_at + (namesz + 3) // 4 * 4
            if desc_at + descsz > len(raw):
                raise ValueError("a note runs past its section")
            if raw[name_at:name_at + namesz] == _NOTE_OWNER and ntype == _NOTE_TYPE:
                notes.append(raw[desc_at:desc_at + descsz])
            i = desc_at + (descsz + 3) // 4 * 4
        if len(notes) != 1:
            raise Unverified("the cubin has %d ptxas build notes" % len(notes)
                             if notes else "the cubin has no ptxas build note")
        desc = notes[0]
        head = struct.unpack_from("<%dI" % _NOTE_FIELDS, desc, 0)
        table = desc[4 * _NOTE_FIELDS:]
        tool, version, options = (_cstr(table, head[2]), _cstr(table, head[3]),
                                  _cstr(table, head[5]))
    except (ValueError, struct.error) as e:
        raise Unverified("its ptxas build note cannot be read", str(e))
    m = _VERSION.search(version)
    return {"tool": tool, "version": m.group(2) if m else None,
            "release": m.group(1) if m else None, "options": options}


def ptxas_argv(options: str, arch: str) -> List[str]:
    """The note's options as ptxas arguments: each allowlisted option in one canonical spelling,
    ``-v`` dropped, and ``-arch`` from ``arch`` when the note names none. :class:`Unverified`
    names the first option that is not allowed, and an ``-arch`` of another SM."""
    toks = str(options or "").split()
    out: List[str] = []
    seen = set()
    i = 0
    while i < len(toks):
        tok = toks[i]
        i += 1
        if tok in _DROPPED:
            continue
        name, eq, value = tok.partition("=")
        if name not in _OPTIONS and name.startswith("-O") and len(name) > 2:
            name, value, eq = "-O", name[2:], "="
        spec = _OPTIONS.get(name)
        if spec is None:
            raise Unverified("its ptxas option %s is not allowed here" % _clip(tok))
        canon, kind = spec
        if kind is None:
            if eq:
                raise Unverified("its ptxas option %s is not allowed here" % _clip(tok))
            out.append(canon)
            continue
        if not eq:
            if i >= len(toks):
                raise Unverified("its ptxas option %s has no value" % _clip(name))
            value = toks[i]
            i += 1
        if not _VALUES[kind].fullmatch(value):
            raise Unverified("its ptxas option %s %s is not allowed here"
                             % (_clip(name), _clip(value)))
        if canon in seen:
            raise Unverified("its ptxas option %s is given twice" % _clip(name))
        seen.add(canon)
        out.append("%s%s" % (canon, value) if canon == "-O" else "%s=%s" % (canon, value))
    want = _ARCH.fullmatch(str(arch or ""))
    if want is None:
        raise Unverified("its arch %s is not an SM arch" % _clip(str(arch)))
    named = [a.split("=", 1)[1] for a in out if a.startswith("-arch=")]
    if not named:
        out.append("-arch=%s" % arch)
    elif _ARCH.fullmatch(named[0]).group(1) != want.group(1):
        raise Unverified("its build note names %s, not %s" % (named[0], arch))
    return out


def _clip(s: str, n: int = 40) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n - 1] + "…"


_SERVER: Dict[tuple, Optional[str]] = {}


def server_ptxas() -> Tuple[Optional[str], Optional[str]]:
    """``(path, version)`` of this server's ptxas (nvtools resolves it as it does every CUDA
    tool), or ``(None, None)`` when there is none; asked once per binary."""
    from .nvtools import tool_path, _tool_env
    path = shutil.which(tool_path("ptxas"))
    if not path:
        return None, None
    try:
        st = os.stat(path)
    except OSError:
        return None, None
    from .statkey import from_stat
    key = (path, *from_stat(st))
    if not _SERVER.get(key):
        ver = None
        try:
            r = subprocess.run([path, "--version"], capture_output=True, text=True,
                               timeout=30, env=_tool_env())
            m = _VERSION.search(r.stdout or "") if r.returncode == 0 else None
            ver = m.group(2) if m else None
        except (OSError, subprocess.SubprocessError):
            pass
        if not ver:
            return None, None            # not kept: the next call asks again
        _SERVER[key] = ver
    return path, _SERVER[key]


def rebuildable_ptx(text: str) -> str:
    """``text`` without cuTile's trailing Tile IR section, the one part ptxas refuses; any other
    PTX unchanged."""
    lines = str(text).split("\n")
    at = next((i for i, ln in enumerate(lines) if ln.strip() == _TILE_IR_SECTION), None)
    if at is None:
        return str(text)
    tail = "\n".join(lines[at:]).rstrip()
    if ".source_end" not in tail or not tail.endswith("}"):
        return str(text)
    return "\n".join(lines[:at]) + "\n"


def _release(v: Optional[str]) -> Optional[str]:
    return ".".join(v.split(".")[:2]) if v else None


def _regcount(se, cubin: bytes, kernel: str) -> Optional[int]:
    try:
        return int(se.declared_regcount(bytes(cubin), kernel))
    except Exception:
        return None


def _names(label: str, names) -> str:
    names = sorted(str(n) for n in names)
    return "%s: %s%s" % (label, ", ".join(_clip(n, 60) for n in names[:4]),
                         " and %d more" % (len(names) - 4) if len(names) > 4 else "")


def _words(se, cubin: bytes) -> Dict[str, bytes]:
    """Each kernel's words as the verdict store reads them (sassedit ``text_sections``)."""
    return {n[len(".text."):]: bytes(w) for n, w in (se.text_sections(bytes(cubin)) or {}).items()}


# Sections that may differ between the import and the rebuild; every other section is compared.
# Each describes the build rather than what a launch runs: debug and line info (DWARF, the SASS
# and PTX line tables, Tile IR's debug text, their relocations and their Mercury copies), the build
# note (it names the ptxas and the options as they were typed), and the string tables (they only
# spell names, and every name is compared where a section, symbol or relocation uses it). A name
# alone exempts nothing: the section must also have the type, flags, link and info such a section
# has, so a forged one that the loader or the driver would act on is compared like the rest.
_DEBUG_PREFIXES = (".debug_", ".nv_debug", ".nv.tileir.debug")
_SHF_ALLOC = 0x2
_SHF_MERC = 0x10000000         # set on every Mercury (.nv.merc.*) section
_NOTE_FLAGS = 0x2000000        # what ptxas sets on its build note
_SHT_NOTE = 7
_STRING_TABLES = (".shstrtab", ".strtab")


def _debug_name(name: str) -> bool:
    base = name[len(".nv.merc"):] if name.startswith(".nv.merc.") else name
    return base.startswith(_DEBUG_PREFIXES)


def _rela_base(name: str) -> Optional[str]:
    """The name a debug relocation section's name says it relocates, else None."""
    merc = name.startswith(".nv.merc.")
    base = name[len(".nv.merc"):] if merc else name
    for rel in (".rela.", ".rel."):
        if base.startswith(rel):
            target = base[len(rel) - 1:]
            return (".nv.merc" + target) if merc else target
    return None


def _exempt(sec: _Section, table: List[_Section]) -> bool:
    if sec.flags & _SHF_ALLOC:
        return False
    if sec.name in _STRING_TABLES:
        return (sec.type == _STRTAB and sec.flags == 0 and sec.link == 0 and sec.info == 0)
    if sec.name == _NOTE_SECTION:
        return (sec.type == _SHT_NOTE and sec.flags == _NOTE_FLAGS and sec.link == 0
                and sec.info == 0)
    target = _rela_base(sec.name)
    if target is not None:
        # a debug relocation section relocates only a debug section: the one its name says
        if not (_debug_name(target) and sec.type in _RELA_TYPES + (_REL,)
                and sec.flags & ~(_SHF_INFO_LINK | _SHF_MERC) == 0
                and 0 < sec.info < len(table) and table[sec.info].name == target
                and 0 < sec.link < len(table) and table[sec.link].type in _SYMTAB_TYPES):
            return False
        return _exempt(table[sec.info], table)
    return (_debug_name(sec.name) and sec.type == _PROGBITS
            and sec.flags & ~_SHF_MERC == 0 and sec.link == 0 and sec.info == 0)


# Kernel attributes that only describe the build, so two builds of the same code may differ in them: the CUDA API
# version and the source language a kernel names, and a pre-exit flag that says none is used (measured 2026-12-16:
# ptxas 13.5 adds or changes these on kernels whose code 12.9 to 13.4 built the same). Every other attribute is
# compared, so one a later ptxas adds is compared until it is listed here.
_EIATTR_CUDA_API_VERSION, _EIATTR_LANGUAGE, _EIATTR_PREEXIT_USED = 0x37, 0x66, 0x6d
# sections that only describe the build, when nothing loads them: the toolkit note. .nv.compat stays compared: its ISA
# class, tensormap, accelerator and Mercury ISA records decide which GPUs and drivers load the cubin
# (cudaparsers/EDITING.md, import_ops.compat_says_specific)
_DESCRIPTIVE_SECTIONS = (".note.nv.cuinfo",)


def _descriptive_attr(attr: int, fmt: int, payload: bytes) -> bool:
    """Whether one EIATTR record only describes the build. The API version and language records in the one form ptxas
    writes (a 4-byte sized payload): the value may differ, and so may whether the record is there. The caller leaves
    out only the first such record of each attribute in a section, so a second copy is compared."""
    if attr in (_EIATTR_CUDA_API_VERSION, _EIATTR_LANGUAGE):
        return fmt == _EIFMT_SVAL and len(payload) == 4
    # a value of zero, never a record with no value, whose presence is the flag
    return attr == _EIATTR_PREEXIT_USED and fmt != _EIFMT_NVAL and len(payload) > 0 and not any(payload)


def _descriptive_section(sec: "_Section", elf: "_Elf") -> bool:
    """A section of :data:`_DESCRIPTIVE_SECTIONS` that is what such a note is: a NOTE that nothing loads, so a forged
    one of another kind is compared like the rest. Not allocated, its link and info valid section indices (ptxas
    links the toolkit note to .note.nv.tkinfo and .nv.compat, both compared, which means nothing to a loader), and
    no segment covering any of its bytes, since a segment's bytes are loaded."""
    t = elf.sections
    if not (sec.name in _DESCRIPTIVE_SECTIONS and sec.type == _SHT_NOTE and not sec.flags & _SHF_ALLOC
            and 0 <= sec.link < len(t) and 0 <= sec.info < len(t)):
        return False
    return not any(filesz and off < sec.offset + sec.size and sec.offset < off + filesz
                   for _typ, _flags, off, _vaddr, _paddr, filesz, _memsz, _align in elf.segments)


# kernel attribute (EIATTR) record formats: no value, a byte, a half-word, a sized payload
_EIFMT_NVAL, _EIFMT_BVAL, _EIFMT_HVAL, _EIFMT_SVAL = 1, 2, 3, 4
# a kernel attribute whose payload starts with a symbol's index, as every module attribute's
# does: the parameter bank's section symbol
_EIATTR_PARAM_CBANK = 0x0a


def _eiattrs(data: bytes) -> List[tuple]:
    """``(attr, fmt, payload)`` of each EIATTR record; ValueError when they do not parse."""
    out, j = [], 0
    while j < len(data):
        if j + 4 > len(data):
            raise ValueError("an attribute record runs past its section")
        fmt, attr = data[j], data[j + 1]
        if fmt == _EIFMT_SVAL:
            n, = struct.unpack_from("<H", data, j + 2)
            if j + 4 + n > len(data):
                raise ValueError("attribute 0x%02x runs past its section" % attr)
            out.append((attr, fmt, data[j + 4:j + 4 + n]))
            j += 4 + n
        elif fmt in (_EIFMT_NVAL, _EIFMT_BVAL, _EIFMT_HVAL):
            out.append((attr, fmt, data[j + 2:j + 4]))
            j += 4
        else:
            raise ValueError("attribute 0x%02x has an unknown format %d" % (attr, fmt))
    return out


def _named(index: int, symbols: List[tuple]) -> tuple:
    """The whole symbol ``index`` points at, or ``("#<index>",)`` for one past the table."""
    return symbols[index] if 0 <= index < len(symbols) else ("#%d" % index,)


def _own_names(section: str) -> Tuple[str, ...]:
    """The names a section symbol of ``section`` may have: its section's, in a Mercury symbol
    table the same name without the Mercury prefix (``.nv.merc.debug_frame``'s is
    ``.debug_frame``), and for the jump-table bank nvcc's own name for it (``.nv.constant2.k``'s
    is ``.nv.constant.optimizer.k``)."""
    for prefix in (".nv.capmerc.", ".nv.merc."):
        if section.startswith(prefix):
            return section, section[len(prefix) - 1:]
    if section.startswith(".nv.constant2."):
        return section, ".nv.constant.optimizer." + section[len(".nv.constant2."):]
    return (section,)


class _Facts:
    """What a launch can read from a cubin, with section indices read as the names they point at
    and symbol indices as the whole symbols they point at (two builds number them differently),
    and file offsets left out."""

    def __init__(self, elf: _Elf):
        self.elf, t = elf, elf.sections
        self.names = {}             # symbol table section index -> its symbols, whole
        self.symbols = collections.Counter()
        self.descriptive = {sec.name for sec in t if _descriptive_section(sec, elf)}
        for i, sec in enumerate(t):
            if sec.type in _SYMTAB_TYPES and sec.data is not None:
                self.names[i] = self._symbols(i, sec)
        kept = [sec for sec in t[1:] if not _exempt(sec, t) and sec.name not in self.descriptive]
        self.sections = {sec.name: self._section(sec, True) for sec in kept}
        # the same with each symbol a section points at read by its name alone: a section that
        # differs only here differs through a symbol, and the symbols comparison names it
        self.by_name = {sec.name: self._section(sec, False) for sec in kept}
        self.segments = [self._segment(p) for p in elf.segments]

    def _section_name(self, index: int) -> str:
        t = self.elf.sections
        return t[index].name if 0 < index < len(t) else _SHN_SPECIAL.get(index, "#%d" % index)

    def _symbols(self, i: int, sec: _Section) -> List[tuple]:
        """Each symbol of table ``sec`` as ``(name, value, size, info, other, section name)``,
        which is what a reference to it is compared by. Every symbol is compared, a debug
        section's own included. :class:`Unverified` when a name appears twice in the table or a
        section symbol is named after another section, since a reference by that name could
        then mean another symbol than the one it points at, and when the names come to more than
        _SYMBOL_NAME_SHARE times their string table."""
        t = self.elf.sections
        strtab = t[sec.link].data if 0 <= sec.link < len(t) else None
        out, seen = [], collections.Counter()
        left = _SYMBOL_NAME_SHARE * len(strtab or b"")
        for k in range(0, len(sec.data) - 23, 24):
            at, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", sec.data, k)
            name = _cstr(strtab or b"", at) if at else ""
            left -= len(name)
            if left < 0:
                raise Unverified("its symbols are malformed", "their names come to more than %d times "
                                 "their string table" % _SYMBOL_NAME_SHARE)
            where = self._section_name(shndx)
            if k and info & 0xf == _STT_SECTION:
                if name and name not in _own_names(where):
                    raise Unverified("its symbols are malformed",
                                     "the section symbol of %s is named %s"
                                     % (_clip(where, 80), _clip(name, 80)))
                name = name or where
            out.append((name, value, size, info, other, where))
            if k:
                seen[name] += 1
                # only a descriptive section's own section symbol is left out: any other symbol in it is compared
                if where not in self.descriptive or info & 0xf != _STT_SECTION:
                    self.symbols[(sec.name,) + out[-1]] += 1
        twice = sorted(n for n, c in seen.items() if c > 1)
        if twice:
            raise Unverified("its symbols are malformed", "%s appears %d times in %s"
                             % (_clip(twice[0], 80), seen[twice[0]], _clip(sec.name, 40)))
        return out

    def _syms_of(self, sec: _Section, whole: bool = True) -> List[tuple]:
        """The symbols a reference in ``sec`` points into, whole or (``whole`` False) by name."""
        syms = self.names[sec.link] if sec.link in self.names else next(
            iter(self.names.values()), [])
        return syms if whole else [s[:1] for s in syms]

    def _section(self, sec: _Section, whole: bool) -> tuple:
        t = self.elf.sections
        link = t[sec.link].name if 0 < sec.link < len(t) else sec.link
        if sec.type in _SYMTAB_TYPES:
            info = None             # the count of local symbols, which numbering decides
        elif sec.flags & _SHF_INFO_LINK:
            info = self._section_name(sec.info)
        elif sec.name.startswith((".text.", ".nv.capmerc.text.")):
            info = (_named(sec.info & 0xffffff, self._syms_of(sec, whole)), sec.info >> 24)
        else:
            info = sec.info
        # compared record by record, and symbols one by one (a descriptive section's symbol is left out of both)
        size = None if sec.type in _INFO_TYPES or sec.type in _SYMTAB_TYPES else sec.size
        head = (sec.type, sec.flags, sec.addr, size, link, info, sec.align, sec.entsize)
        return head, self._content(sec, whole)

    def _content(self, sec: _Section, whole: bool):
        data, syms = sec.data, self._syms_of(sec, whole)
        if data is None or sec.type in _SYMTAB_TYPES:
            return None             # symbols are compared one by one
        if sec.type in _RELA_TYPES or sec.type == _REL:
            step = 24 if sec.type in _RELA_TYPES else 16
            out = []
            for k in range(0, len(data) - step + 1, step):
                off, info = struct.unpack_from("<QQ", data, k)
                add = struct.unpack_from("<q", data, k + 16)[0] if step == 24 else 0
                out.append((off, info & 0xffffffff, _named(info >> 32, syms), add))
            return tuple(sorted(out))
        if sec.type in _INFO_TYPES:
            module = not sec.flags & _SHF_INFO_LINK
            # only an attribute's first record may be left out: a zero pre-exit record after a non-zero one is
            # compared, or it could stand in for the record the build has
            recs, seen = collections.Counter(), set()
            for attr, fmt, payload in _eiattrs(data):
                first = attr not in seen
                seen.add(attr)
                if first and _descriptive_attr(attr, fmt, payload):
                    continue
                key = None
                if fmt == _EIFMT_SVAL and len(payload) >= 4 and (
                        module or attr == _EIATTR_PARAM_CBANK):
                    key = _named(struct.unpack_from("<I", payload, 0)[0], syms)
                    payload = payload[4:]
                recs[(attr, fmt, key, payload.hex())] += 1
            return ("info", recs)
        if sec.type in _CALLGRAPH_TYPES:
            words = struct.unpack_from("<%dI" % (len(data) // 4), data)
            named = [_named(w, syms) if w < len(syms) else ("0x%x" % w,) for w in words]
            return tuple(sorted(zip(named[::2], named[1::2])))
        return bytes(data)

    def _segment(self, p: tuple) -> tuple:
        typ, flags, off, vaddr, paddr, filesz, memsz, align = p
        covered = tuple(sorted(
            (s.name, s.offset - off) for s in self.elf.sections
            if s.type != _NOBITS and s.size and not _exempt(s, self.elf.sections) and s.name not in self.descriptive
            and off <= s.offset and s.offset + s.size <= off + filesz))
        return typ, flags, vaddr, paddr, filesz, memsz, align, covered


# what differs, most telling first: the reason names the first
_KINDS = ("kernels", "code", "registers", "attributes", "constants", "symbols", "segments",
          "header", "sections")
# the kinds another build of the same PTX can change: ptxas 13.4 does not always build the same
# words, so only these are worth another build
_RETRY_KINDS = ("code", "registers")
# The kinds whose builds can differ from the import in their words, so two builds of the same kind can differ in how many
# instructions differ, and a tie between them goes to the closer one.
_WORD_KINDS = ("kernels", "code")


def _kind_of(name: str) -> str:
    if name.startswith(".text."):
        return "code"
    if name.startswith((".nv.info", ".nv.merc.nv.info", ".nv.shared.", ".nv.merc.nv.shared.")):
        return "attributes"
    if name.startswith((".nv.constant", ".nv.merc.nv.constant")):
        return "constants"
    return "sections"


def _facts(elf: _Elf) -> _Facts:
    try:
        return _Facts(elf)
    except (ValueError, IndexError, struct.error) as e:
        raise Unverified("its sections cannot be read", str(e))


def _differences(se, a: bytes, fa: _Facts, b: bytes, fb: _Facts) -> List[tuple]:
    """``[(kind, detail, section names)]`` of what differs between the import ``a`` and the
    rebuild ``b``, in the order of :data:`_KINDS`; empty when they match."""
    out: Dict[str, List[str]] = collections.defaultdict(list)
    wa, wb = _words(se, a), _words(se, b)
    if set(wa) != set(wb):
        for label, names in (("only in the import", set(wa) - set(wb)),
                             ("only in the rebuild", set(wb) - set(wa))):
            if names:
                out["kernels"].append(_names(label, names))
    same = set(wa) & set(wb)
    words = [k for k in same if wa[k] != wb[k]]
    if words:
        out["code"].append(_names("words differ", words))
    regs = [k for k in same if k not in words and _regcount(se, a, k) != _regcount(se, b, k)]
    if regs:
        out["registers"].append(_names("register counts differ", regs))
    by_kind: Dict[str, List[str]] = collections.defaultdict(list)
    names_of: Dict[str, List[str]] = {}
    through_symbols = fa.symbols != fb.symbols
    for name in sorted(set(fa.sections) | set(fb.sections)):
        x, y = fa.sections.get(name), fb.sections.get(name)
        if name.startswith(".text.") and (x is None or y is None):
            continue                    # a kernel on one side only, named above
        if x != y and through_symbols and x is not None and y is not None \
                and fa.by_name[name] == fb.by_name[name]:
            continue                    # only a symbol it points at differs, named below
        if x != y:
            by_kind[_kind_of(name)].append(name if x is not None and y is not None else
                                           "%s (only in the %s)" % (name, "import" if y is None
                                                                    else "rebuild"))
    for kind, names in by_kind.items():
        names_of[kind] = [n.split(" (only in")[0] for n in names]
        if kind == "code" and not words:
            out["code"].append(_names("code sections differ", names))
        elif kind != "code":
            out[kind].append(_names("%s differ" % kind, names))
    if fa.symbols != fb.symbols:
        out["symbols"].append(_names("symbols differ", {r[1] or r[6] for r in
                                                        (fa.symbols - fb.symbols)
                                                        + (fb.symbols - fa.symbols)}))
    if fa.segments != fb.segments:
        out["segments"].append("program headers differ")
    head = sorted(k for k in fa.elf.header if fa.elf.header[k] != fb.elf.header.get(k))
    if head:
        out["header"].append(_names("ELF header fields differ", head))
    return [(k, "; ".join(out[k]), names_of.get(k, [])) for k in _KINDS if out.get(k)]


# what each kind is called in a reason
_WHAT = {"code": "code", "registers": "register counts", "attributes": "kernel attributes",
         "constants": "constant data", "symbols": "symbols", "segments": "segments",
         "header": "ELF header"}


def _why(diffs: List[tuple], note_version: Optional[str], server: Optional[str],
         whose: str = "this server's build") -> str:
    """The reason for the first difference, in a few words, against ``whose`` rebuild. It names
    the two ptxas versions only when they differ, and never for a kernel present on one side
    only, which no ptxas makes by itself."""
    kind, _detail, names = diffs[0]
    if kind == "kernels":
        return "its kernels differ from %s" % whose
    if kind == "sections":
        what = "section " + _clip(names[0], 40) if len(names) == 1 else "sections"
    else:
        what = _WHAT[kind]
    one = kind in ("header", "constants") or what.startswith("section ")
    if note_version and server and note_version != server:
        a, b = ((_release(note_version), _release(server))
                if _release(note_version) != _release(server) else (note_version, server))
        return "built by ptxas %s; %s %s builds %s %s" % (
            a, "this server's" if whose == "this server's build" else "our ptxas", b,
            "a different" if one else "different", what)
    return "its %s %s from %s" % (what, "differs" if one or kind == "code" else "differ", whose)


def _ptxas_error(stderr: str, ptx_path: str) -> str:
    lines = [ln.replace(ptx_path, "the PTX").strip() for ln in (stderr or "").splitlines()]
    pick = next((ln for ln in lines if "error" in ln.lower()), None) or next(
        (ln for ln in lines if ln), "")
    return _clip(pick, 300)


_NO_ASSEMBLE = "its PTX does not assemble here"


def _version_key(v: Optional[str]) -> Optional[Tuple[int, ...]]:
    try:
        return tuple(int(x) for x in str(v).split(".")) if v else None
    except ValueError:
        return None             # a build note's version is the upload's word: one that is no version is none


def candidates(note_version: Optional[str], arch: str, server: Optional[str]) -> List[Tuple[str, str]]:
    """The ptxas builds to rebuild an import of ``arch`` with, in order, as ``(version, rule)``: the build note's
    exact version ("exact"), then the nearest newer patch of its release ("newer patch"), then the next newer releases
    ("newer release"), from the shipped builds that take ``arch`` and this server's own (``server``, its version, or
    None). With none of those, or no version in the note, every build here newest first ("newest", then "older"), so
    one that does not take the PTX gives way to the next."""
    have = {v for v in import_ptxas.available() if import_ptxas.takes(v, arch) and _version_key(v)}
    if server and _version_key(server):
        have.add(server)        # this server's own has no pin to say which arches it takes: it is tried
    ordered = sorted(have, key=_version_key)
    newest_first = [(v, "newest" if i == 0 else "older") for i, v in enumerate(reversed(ordered))]
    want = _version_key(note_version)
    if want is None:
        return newest_first
    out = [(v, "exact") for v in ordered if _version_key(v) == want]
    newer = [v for v in ordered if _version_key(v) > want]
    out += [(v, "newer patch") for v in newer if _version_key(v)[:2] == want[:2]]
    out += [(v, "newer release") for v in newer if _version_key(v)[:2] != want[:2]]
    return out or newest_first


# the largest pair of kernels (instructions times instructions) matched by difflib, whose time grows with the product
_MATCH_CELLS = 10_000_000


def instructions_differ(se, a: bytes, b: bytes) -> Tuple[int, int]:
    """``(differ, total)`` over all kernels: ``total`` the instructions of the longer of each kernel's two builds, and
    ``differ`` those not matched in the other by a match of their 16-byte words, so ``differ <= total``. A pair of
    kernels too long to match in a moment (:data:`_MATCH_CELLS`) is compared position by position."""
    import difflib
    wa, wb = _words(se, a), _words(se, b)
    differ = total = 0
    for k in sorted(set(wa) | set(wb)):
        x = [wa.get(k, b"")[i:i + 16] for i in range(0, len(wa.get(k, b"")), 16)]
        y = [wb.get(k, b"")[i:i + 16] for i in range(0, len(wb.get(k, b"")), 16)]
        longer = max(len(x), len(y))
        if len(x) * len(y) > _MATCH_CELLS:
            same = sum(p == q for p, q in zip(x, y))
        else:
            same = sum(n for _i, _j, n in difflib.SequenceMatcher(None, x, y, autojunk=False).get_matching_blocks())
        total += longer
        differ += longer - same
    return differ, total


def _differing(se, cubin: bytes, rebuilt: bytes) -> Optional[Tuple[int, int]]:
    """:func:`instructions_differ`, or None when it cannot count. The count is the page's words and the tie-break
    between two code mismatches; it never changes the answer."""
    try:
        return instructions_differ(se, cubin, rebuilt)
    except Exception:
        traceback.print_exc()
        return None


def _rebuild(ptxas: str, argv: List[str], ptx: str, work_dir: str,
             pass_fds: Tuple[int, ...] = (), timeout: float = PTXAS_TIMEOUT_S) -> Tuple[bytes, str]:
    """The ``ptxas`` the check picked on ``ptx`` in a private directory under ``work_dir``: the
    cubin it wrote and what it printed. ``pass_fds`` keeps a shipped build's descriptor open in
    the child, which runs it as ``/proc/self/fd/<fd>``."""
    from .nvtools import _tool_env
    os.makedirs(work_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".ptxas_check.", dir=work_dir)
    try:
        src, out = os.path.join(tmp, "import.ptx"), os.path.join(tmp, "rebuilt.cubin")
        with open(src, "w", encoding="utf-8") as f:
            f.write(ptx)
        try:
            r = subprocess.run([ptxas, *argv, "-o", out, src], cwd=tmp, env=_tool_env(),
                               capture_output=True, text=True, errors="replace",
                               timeout=max(1.0, min(PTXAS_TIMEOUT_S, timeout)), pass_fds=pass_fds)
        except subprocess.TimeoutExpired:
            if timeout < PTXAS_TIMEOUT_S:
                raise Unverified("the check ran out of time", final=False)
            raise Unverified("ptxas timed out on its PTX", final=False)
        except OSError as e:
            raise Unverified("ptxas did not run", str(e), final=False)
        if r.returncode < 0:
            # killed (the OOM killer, a stop): another try may finish
            raise Unverified("ptxas was killed (signal %d)" % -r.returncode, final=False)
        if r.returncode != 0 or not os.path.isfile(out):
            raise Unverified(_NO_ASSEMBLE, _ptxas_error(r.stderr, src))
        with open(out, "rb") as f:
            return f.read(), r.stderr or ""
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _record(se, cubin: bytes, rebuilt: bytes, arch: str, server: str) -> None:
    """The check's writes to the verdict store. The rebuilt cubin is ptxas's own output, so its
    record makes its kernels' words verified. The imported bytes are then recorded the same way,
    so the base reads as a native build's; the comparison already found the two the same. Each
    record must list exactly the import's kernels, words and register counts, or the imported
    bytes are marked unverified."""
    compiler = "ptxas %s, rebuilt from the import's PTX" % server
    want = {k: _sha(w) for k, w in _words(se, cubin).items()}
    counts = {k: _regcount(se, cubin, k) for k in want}
    for data in (rebuilt, cubin):
        rec = se.record_compiled(bytes(data), arch=arch, compiler=compiler)
        if not isinstance(rec, dict):
            raise Unverified("the verdict store does not read it verified", final=False)
        if rec.get("kernels") != want or rec.get("regcounts") != counts:
            se.record_write(bytes(cubin), kinds=["import_check_mismatch"], tool="import_verify")
            raise Unverified("the verdict store does not read it verified",
                             "its record lists other kernels than the import")


def ptx_digest(ptx: Optional[str]) -> Optional[str]:
    """The sha256 of the PTX a check ran on, None for none; a stored result names it."""
    return _sha(ptx.encode("utf-8")) if isinstance(ptx, str) and ptx.strip() else None


def option_sets(argv: List[str], dsl: Optional[str]) -> List[List[str]]:
    """The ptxas option sets to try: the build note's, then the note's plus each set of options
    the DSL passes that its notes leave out (:data:`_DSL_EXTRA`)."""
    out = [list(argv)]
    for extra in _DSL_EXTRA.get(str(dsl or "").lower(), ()):
        given = {a.split("=", 1)[0] for a in argv}
        if not any(e.split("=", 1)[0] in given for e in extra):
            out.append(list(argv) + list(extra))
    return out


def _match(se, cubin: bytes, facts: _Facts, note: dict, argv: List[str], dsl: Optional[str],
           text: str, ptxas: str, server: Optional[str], arch: str, work_dir: str, out: dict,
           started: float, pass_fds: Tuple[int, ...] = (),
           whose: str = "this server's build") -> None:
    """``ptxas`` (of version ``server``: this server's, or a shipped build :func:`candidates` picked)
    builds ``text`` under each option set until a build matches the import; on a match both are
    recorded in the verdict store and ``out`` names the options. Otherwise :class:`Unverified` says
    why, after the build that differed least, or the first refusal when no option set builds."""
    best = refused = None
    counts: Dict[str, Optional[Tuple[int, int]]] = {}

    def differing(build: bytes) -> Optional[Tuple[int, int]]:
        # each distinct build is counted once, however often ptxas builds it again
        key = _sha(build)
        if key not in counts:
            counts[key] = _differing(se, cubin, build)
        return counts[key]
    for opts in option_sets(argv, dsl):
        for _ in range(BUILDS_PER_SET):
            if time.time() - started > CHECK_BUDGET_S:
                raise Unverified("the check ran out of time", final=False)
            try:
                rebuilt, said = _rebuild(ptxas, opts, text, work_dir, pass_fds=pass_fds,
                                         timeout=CHECK_BUDGET_S - (time.time() - started))
            except Unverified as u:
                if u.why != _NO_ASSEMBLE:
                    raise
                refused = refused or u
                break               # this option set does not build here: the next one may
            out["builds"] += 1
            theirs = _parse(rebuilt)
            _well_formed(theirs.sections)
            diffs = _differences(se, cubin, facts, rebuilt, _facts(theirs))
            if not diffs:
                out["options"], out["_ours"] = opts, rebuilt
                _record(se, cubin, rebuilt, arch, server)
                v = se.cubin_verdict(bytes(cubin))
                if v.get("state") != "verified":
                    raise Unverified("the verdict store does not read it verified",
                                     se.verdict_line(v), final=False)
                return
            rank = _KINDS.index(diffs[0][0])
            if best is None or rank > best[0]:
                best = (rank, diffs, said, rebuilt)
            elif rank == best[0] and diffs[0][0] in _WORD_KINDS and rebuilt != best[3]:
                # the build that differs in fewer instructions is the closer one, and the one a public serve runs; a
                # build the same as the kept one is not counted here, since its count is the kept one's: that count
                # runs once after the loop, not inside it, where it can take seconds of the builds' budget
                now, kept = differing(rebuilt), differing(best[3])
                if now is not None and (kept is None or now[0] < kept[0]):
                    best = (rank, diffs, said, rebuilt)
            if diffs[0][0] not in _RETRY_KINDS:
                break       # the words match: another build changes nothing else
    if best is None:
        raise refused or Unverified(_NO_ASSEMBLE)
    _rank, diffs, said, rebuilt = best
    out["_ours"] = rebuilt          # the build closest to the import: what a public serve runs (check's keep)
    detail = _clip("; ".join(d for _k, d, _n in diffs), 600)
    out["differs_in"] = diffs[0][0]
    counted = differing(rebuilt)
    if counted:
        out["instructions"] = dict(zip(("differ", "of"), counted))
    if diffs[0][0] in _RETRY_KINDS and _KNOB_IGNORED.search(said):
        raise Unverified("its PTX sets ptxas knobs %s does not take" % (
            "this server's ptxas" if whose == "this server's build" else
            "NVIDIA's ptxas %s" % server), detail)
    # under the same ptxas, words or register counts that differ may be a build that came out
    # the other way: the next check tries again
    again = diffs[0][0] in _RETRY_KINDS and note["version"] == server
    # a kernel on one side only is other code, which no other ptxas would build
    raise Unverified(_why(diffs, note["version"], server, whose), detail, final=not again,
                     differs=again, other_ptxas=bool(note["version"]) and
                     note["version"] != server and diffs[0][0] != "kernels")


def _user_step(cubin_ptxas: str, server: Optional[str], shipped: List[str], arch: str,
               dsl: Optional[str]) -> Optional[str]:
    """What the user can do so that the next import verifies: build it with a ptxas this server
    rebuilds with exactly (its own, which just built ``arch``, or a shipped build that takes
    ``arch``). None when there is none."""
    can = [v for v in [server] + [v for v in shipped if import_ptxas.takes(v, arch)]
           if v and v != cubin_ptxas]
    can = list(dict.fromkeys(can))
    if not can:
        return None
    names = ", ".join(can[:-1]) + " or " + can[-1] if len(can) > 1 else (can[0] if can else "")
    how = (" For Triton, point TRITON_PTXAS_PATH and TRITON_PTXAS_BLACKWELL_PATH at the bin/ptxas "
           "of a CUDA toolkit of that version." if str(dsl or "").lower() == "triton" else "")
    return ("This server has no ptxas %s. To verify it here, build it with ptxas %s and import it "
            "again.%s" % (_clip(cubin_ptxas), names, how))


def check(cubin: bytes, ptx: Optional[str], arch: str, *, work_dir: str,
          ptx_from: Optional[str] = None, dsl: Optional[str] = None, runs: int = 0,
          keep: Optional[str] = None) -> dict:
    """:func:`_check`, and with ``keep`` (a file path) our build too: the rebuild that matched the import, or the one
    that differed least, written to ``keep`` and named by ``ours: {cubin_sha256, used, rule}``. A public serve runs that
    build and never the import's own bytes. A check with ``keep`` always builds,
    even for bytes the verdict store already reads verified. No ``ours`` when no build of ours took the PTX."""
    out = _check(cubin, ptx, arch, work_dir=work_dir, ptx_from=ptx_from, dsl=dsl, runs=runs, build_ours=bool(keep))
    rebuilt = out.pop("_ours", None)
    if keep and rebuilt is not None:
        try:
            atomic_write_bytes(keep, rebuilt)
            out["ours"] = {"cubin_sha256": _sha(rebuilt), "used": out["ptxas"].get("used"),
                           "rule": out["ptxas"].get("rule")}
        except (OSError, ValueError) as e:     # ValueError: rsi_core.io refuses a temp-like name for keep
            out["ours_error"] = str(e)
        if "ours" in out and out["state"] != "verified":
            _record_ours(rebuilt, arch, out["ptxas"].get("used"))
    return out


def _record_ours(rebuilt: bytes, arch: str, used: Optional[str]) -> None:
    """Our build of an import that differs from it, recorded in the verdict store as ptxas's own output (a match records
    it in :func:`_record`). The import then checks that build again under its build lock (serve/import_ops.py), and the
    record lets that check read it verified at once instead of running ptxas while every writer of the kernel waits.
    A store that refuses the record costs only that second build."""
    try:
        import kerneltools.sassedit as se
        se.record_compiled(bytes(rebuilt), arch=arch, compiler="ptxas %s, our build of an import's PTX" % used)
    except Exception:           # noqa: BLE001 - a record that fails costs only the second build's time
        pass


def _check(cubin: bytes, ptx: Optional[str], arch: str, *, work_dir: str,
           ptx_from: Optional[str] = None, dsl: Optional[str] = None, runs: int = 0,
           build_ours: bool = False) -> dict:
    """The import check of ``cubin`` (see the module docstring), recorded in the verdict store on
    a match: ``{schema, state, why?, detail?, step?, ptxas: {cubin, server, shipped, used?, rule?},
    differs_in?, instructions?, options, builds, ptx, ptx_sha256, cubin_sha256, final, runs?,
    retry_after?, checked_at}``. ``ptxas.used`` is the version that rebuilt the PTX and ``rule`` how
    :func:`candidates` picked it (``shipped`` lists the builds this deployment has). A rebuild with
    other code names the kind that differs first (``differs_in``) and how many of the import's
    instructions it builds otherwise (``instructions``: ``{differ, of}``). ``step`` says what the
    user can do when no build here is the cubin's own ptxas. ``state`` is
    ``verified`` only when the verdict store now reads these bytes verified, and bytes it already
    reads verified need no rebuild. ``final`` is False when another try could come out otherwise
    (a timeout, a killed ptxas, no ptxas, another check running, a store that would not take the
    record, or code that differs under the same ptxas); such a result holds until
    ``retry_after`` (epoch seconds). Only a completed compare whose rebuild differs in code or
    register counts (``differs``) counts a run: ``runs`` counts those for these bytes under this
    ptxas, ``runs`` the earlier ones (:func:`runs_before`), and the :data:`MAX_RUNS`-th is
    final. A check that could not finish counts none and is never final. One check builds at a
    time: another waits for it, and its time budget starts once it may build. A check that a
    missing or stale libidwalk stopped says the library's text as its ``why`` and carries ``keep``
    False: the import record does not store it, so the next call checks again. Never raises."""
    now = time.time()
    cands: List[Tuple[str, str]] = []
    given = arch                # the arch ptxas is given, the build note's once it is read
    out = {"schema": SCHEMA, "state": "unverified", "cubin_sha256": _sha(cubin),
           "ptxas": {"cubin": None, "server": None}, "options": [], "builds": 0,
           "ptx": ptx_from, "ptx_sha256": ptx_digest(ptx), "final": True,
           "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))}
    try:
        try:
            import kerneltools.sassedit as se
        except ImportError:
            raise Unverified("no verdict store here (kerneltools is not installed)", final=False)
        # named first, so a refusal before the rebuild also holds only under this ptxas
        ptxas, server = server_ptxas()
        out["ptxas"]["server"] = server
        out["ptxas"]["shipped"] = import_ptxas.available()
        if not build_ours and se.cubin_verdict(bytes(cubin)).get("state") == "verified":
            # a native build here, or the same bytes imported before: the page and the edits
            # read the store, so they agree
            try:
                out["ptxas"]["cubin"] = build_note(cubin)["version"]
            except Unverified:
                pass
            out["state"] = "verified"
            return out
        note = build_note(cubin)
        out["ptxas"]["cubin"] = note["version"]
        if not _TOOL.fullmatch(note["tool"] or ""):
            raise Unverified("built by %s, not ptxas" % _clip(note["tool"] or "an unnamed tool"))
        argv = ptxas_argv(note["options"], arch)
        out["options"] = argv
        mine = _parse(cubin)
        _well_formed(mine.sections)
        facts = _facts(mine)            # a malformed symbol table refuses here, before ptxas
        if not _words(se, cubin):
            raise Unverified("the import has no kernel code")
        if not (isinstance(ptx, str) and ptx.strip()):
            raise Unverified("no PTX in the import")
        # a composed cubin (cuda-edit compose) carries each source cubin's PTX module, and no one
        # ptxas run rebuilds a composition
        modules = len(_PTX_VERSION_RE.findall(ptx))
        if modules > 1:
            raise Unverified("its PTX joins %d modules, as a composed cubin's does, and no one "
                             "ptxas run rebuilds a composition" % modules)
        # the build note only picks a build by version: NVIDIA's own build of that version, or the nearest newer
        # one here, rebuilds the PTX as the DSL's ptxas did or as near as this deployment can
        # the builds tried are those that take the arch ptxas is given: the note's own, which may be a portable form of
        # the import's arch (sm_100 in a bundle of sm_100f), else the import's
        given = next((a.split("=", 1)[1] for a in argv if a.startswith("-arch=")), arch)
        cands[:] = candidates(note["version"], given, server if ptxas else None)
        if not cands:
            raise Unverified("no ptxas on this server", final=False)
        if not _ONE_AT_A_TIME.acquire(timeout=max(0.0, CHECK_BUDGET_S)):
            raise Unverified(_BUSY, final=False)
        try:
            started, text, refused = time.time(), rebuildable_ptx(ptx), None
            for used, rule in cands:
                fd, use, fds = None, ptxas, ()
                try:
                    if used != server:
                        # what runs is the descriptor just hashed, so a path replaced meanwhile never runs
                        fd = import_ptxas.open_shipped(used)
                        if fd is None:
                            raise Unverified("the shipped ptxas %s is not its pinned build now" % used, final=False)
                        use, fds = "/proc/self/fd/%d" % fd, (fd,)
                    out["ptxas"]["used"], out["ptxas"]["rule"] = used, rule
                    _match(se, cubin, facts, note, argv, dsl, text, use, used, arch, work_dir, out, started,
                           pass_fds=fds, whose="this server's build" if used == server else
                           "the build of NVIDIA's ptxas %s" % used)
                    break
                except Unverified as u:
                    if u.why != _NO_ASSEMBLE:
                        raise
                    # this build does not take the PTX: the next one may. The first's refusal says the most
                    refused = refused or (u, used, rule)
                finally:
                    if fd is not None:
                        os.close(fd)
            else:
                out["ptxas"]["used"], out["ptxas"]["rule"] = refused[1], refused[2]
                raise refused[0]
        finally:
            _ONE_AT_A_TIME.release()
        out["state"] = "verified"
        return out
    except Unverified as u:
        out.update(why=u.why, final=u.final, **({"detail": u.detail} if u.detail else {}),
                   **({"differs": True} if u.differs else {}))
        # a user step only when no build here is the cubin's own ptxas: one that is would have been tried first
        step = _user_step(out["ptxas"]["cubin"], out["ptxas"]["server"],
                          out["ptxas"]["shipped"], given, dsl) \
            if u.other_ptxas and not any(rule == "exact" for _v, rule in cands) else None
        if step:
            out["step"] = step
    except Exception as e:      # a check that fails says so; the import itself stands
        if unusable(e):
            # libidwalk missing or stale: its text, which names the fix, is the why the page shows,
            # and the import record does not keep the result, so the next call checks again
            out.update(why=str(e), final=False, keep=False)
        else:
            out.update(why="the check failed", detail="%s: %s" % (type(e).__name__, _clip(e, 200)),
                       final=False)
    if not out["final"]:
        # only a rebuild that differed says anything about these bytes; a check that could not
        # finish counts no run and is never final
        out["runs"] = runs + (1 if out.get("differs") else 0)
        if out.get("differs") and out["runs"] >= MAX_RUNS:
            out["final"] = True
        else:
            out["retry_after"] = int(now + RETRY_S)
    return out


def awaiting(result, cubin: bytes) -> bool:
    """The stored ``result`` is an answer for ``cubin`` under this server's ptxas that a later
    check could change (``final`` False)."""
    return (isinstance(result, dict) and result.get("schema") == SCHEMA
            and result.get("cubin_sha256") == _sha(cubin) and result.get("final") is False
            and result.get("state") != "verified" and _same_ptxas(result))


def _same_ptxas(result: dict) -> bool:
    """The ptxas builds a stored ``result`` ran under are still the ones here: this server's
    version, and the exact builds this deployment ships (a result from before any were shipped
    names none)."""
    p = result.get("ptxas") or {}
    return (p.get("server") == server_ptxas()[1]
            and list(p.get("shipped") or ()) == import_ptxas.available())


def runs_before(result, cubin: bytes) -> int:
    """How many completed compares of ``cubin`` under this server's ptxas found code or register
    counts that differ, by the stored ``result``: 0 unless it is an answer :func:`awaiting`."""
    if not awaiting(result, cubin):
        return 0
    runs = result.get("runs", 0)
    return runs if isinstance(runs, int) and not isinstance(runs, bool) and runs >= 0 else 0


def holds(result, cubin: bytes, *, retry_now: bool = False) -> bool:
    """A stored :func:`check` result still answers for ``cubin``. One that read verified holds
    while the verdict store still reads these bytes verified, whatever ptxas runs here now (its
    words were proved a compiler's output, and the store and the page must agree). An unverified
    one holds while this server's ptxas and the shipped builds are the ones it ran under; one that
    could come out otherwise (``final`` False) also only until its ``retry_after``, or not at all
    with ``retry_now``. One whose verdict a missing or stale libidwalk cannot read no longer holds,
    so the check runs again and says the library's text (:func:`check`)."""
    if not (isinstance(result, dict) and result.get("schema") == SCHEMA
            and result.get("cubin_sha256") == _sha(cubin)):
        return False
    if result.get("state") == "verified":
        try:
            import kerneltools.sassedit as se
            return se.cubin_verdict(bytes(cubin)).get("state") == "verified"
        except Exception:
            return False
    if not _same_ptxas(result):
        return False
    if result.get("final") is True:
        return True
    after = result.get("retry_after")
    return not retry_now and isinstance(after, (int, float)) and time.time() < after


# what an import shows when nothing has checked its own cubin here
UNCHECKED = {"state": "unverified", "why": "not checked yet", "label": "Not checked yet",
             "next": "Its first SASS edit checks it."}
# what an unverified import means for its SASS edits, by whether a later try could differ
_NEXT_FINAL = "Its SASS edits read unverified, so check one on a GPU against the original."
_NEXT_RETRY = ("Its SASS edits read unverified until a later check passes. A re-import checks it "
               "again at once; an edit starts that check in the background once %d minutes have "
               "passed." % (RETRY_S // 60))


def brief(result) -> Optional[dict]:
    """What a reply and the page show: ``{state, why?, next?, ptxas?}``; None for no result.
    ``next`` starts with the user step when there is one, and ``ptxas.used`` appears when a
    shipped build, not this server's ptxas, rebuilt the PTX."""
    if not isinstance(result, dict) or result.get("schema") != SCHEMA:
        return None
    out = {"state": "verified" if result.get("state") == "verified" else "unverified"}
    if out["state"] != "verified":
        out["why"] = str(result.get("why") or "the check failed")
        out["label"], out["tip"] = _page_words(result, out["why"])
        out["next"] = _NEXT_FINAL if result.get("final") is True else _NEXT_RETRY
        if result.get("step"):
            out["next"] = "%s %s" % (result["step"], out["next"])
    p = result.get("ptxas") or {}
    if p.get("cubin") or p.get("server") or p.get("used"):
        out["ptxas"] = {"cubin": p.get("cubin"), "server": p.get("server"),
                        **({"used": p["used"]} if p.get("used") and p["used"] != p.get("server")
                           else {})}
    return out


def _page_words(result: dict, why: str) -> Tuple[str, str]:
    """The page's words for an import whose code this server did not rebuild as it is, and the line under them:
    "Rebuilds differently" when our build differs, with how; otherwise what stopped it."""
    p = result.get("ptxas") or {}
    used = p.get("used") or p.get("server") or "here"
    kind = result.get("differs_in")
    if kind:
        n = result.get("instructions") or {}
        if n.get("differ"):
            return "Rebuilds differently", "Our ptxas %s builds %d of %d instructions differently from this PTX." % (
                used, n["differ"], n.get("of", 0))
        if kind in _WORD_KINDS and not n:
            # the words differ and could not be counted (instructions_differ raised): nothing is called the same
            return "Rebuilds differently", "Our ptxas %s builds this PTX differently." % used
        what = {"kernels": "other kernels", "code": "other code sections"}.get(kind, "other " + _WHAT.get(kind, kind))
        return "Rebuilds differently", "Our ptxas %s builds the same instructions from this PTX, with %s." % (used, what)
    if why == "no PTX in the import":
        return "No PTX to rebuild", "The import carries no PTX, so no ptxas here can build it again."
    if why == "not checked yet":
        return "Not checked yet", why
    return "Not rebuilt here", "%s%s." % (why[:1].upper(), why[1:].rstrip("."))


def current(result) -> Optional[dict]:
    """A stored :func:`check` result as it stands now: one that read verified, whose bytes the
    verdict store no longer reads verified, is None, so the import reads "not checked yet" and
    its next apply checks it again. The page shows what the edits will read. One whose verdict
    cannot be read because libidwalk is missing or stale reads unverified, saying the library's
    error and its fix."""
    if isinstance(result, dict) and result.get("state") == "verified":
        try:
            import kerneltools.sassedit as se
            ok = se.cubin_verdict(str(result.get("cubin_sha256"))).get("state") == "verified"
        except Exception as e:
            if unusable(e):
                return dict(result, state="unverified", why=str(e), final=False)
            ok = False
        if not ok:
            return None
    return result


def unusable(e: BaseException) -> bool:
    """Whether ``e`` is rsi_core.idwalk.Unusable: libidwalk is missing or stale, so no verdict
    can be read until it is rebuilt, and its text names that fix. False without rsi_core, which an
    image may ship this package without."""
    try:
        from rsi_core.idwalk import Unusable
    except ImportError:
        return False
    return isinstance(e, Unusable)


def brief_for(result, cubin_sha256: Optional[str]) -> dict:
    """:func:`brief` of a stored result when it is of the cubin ``cubin_sha256``; otherwise
    (another cubin's, or none) the import reads :data:`UNCHECKED`."""
    if not (isinstance(result, dict) and cubin_sha256
            and result.get("cubin_sha256") == cubin_sha256):
        return dict(UNCHECKED)
    return brief(result) or dict(UNCHECKED)
