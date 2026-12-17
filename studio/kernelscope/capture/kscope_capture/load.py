"""Load an edited cubin back into the user's own program (``kscope-load@1``).

KernelScope exports a verified SASS edit of an imported kernel as a **load entry**: a directory
holding ``manifest.json`` and ``edited.cubin`` (the ``load_export`` op, ``kscope-capture pull``).
With the loader on (``KSCOPE_LOAD=<dir>``, ``python -m kscope_capture run --load <dir> prog.py`` or
``kscope_capture.enable(load=<dir>)``), every Triton and CuTe DSL cubin the program is about to
load is checked against the entries in that directory:

* a cubin whose kernels no entry names (by symbol, and for Triton by the compile choices that pick
  one build: specialisation, constexprs, warps, stages) is loaded as built;
* a cubin with the code identity of an entry's base loads that entry's edited cubin instead, and
  says so once on stderr;
* a cubin an entry names but whose code identity differs is refused with :class:`LoadMismatch`,
  because the edit was made on other code. It never runs in silence.

The **code identity** is what an edit depends on and line info leaves alone: the ELF's SM and
whether it is built for that SM only (``sm_100a``: ``.nv.compat``), each entry kernel's ``.text``
bytes and relocations (by symbol name), its parameter layout and parameter buffer, its block,
cluster and static shared memory, and the device functions, constant data and global data the
kernels share, with their relocations. It is not the file's sha256: CuTe DSL's capture forces
line info, which adds debug sections only. Standard library only.

An edit loaded into a process stays loaded until the process exits: :data:`SWAPPED` keeps the
record after the loader is switched off or replaced, so the launch recorder still knows which
launches ran an edit.
"""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
import threading
from typing import Any, Mapping

from . import cubin as C
from .bundle import BundleError, elf_arch, section_headers

SCHEMA = "kscope-load@1"
MANIFEST = "manifest.json"
EDITED = "edited.cubin"
DSLS = ("triton", "cutedsl")
#: the Triton compile choices that pick one build of a kernel, as the bundle's producer.options
#: records them; a build that differs in one is another build, loaded as built
TRITON_KEYS = ("specialization", "constexprs", "num_warps", "num_ctas", "num_stages",
               "maxnreg", "enable_fp_fusion")
#: what the bundle records of a Triton build that is not a choice but part of what the edit was
#: made on: the dynamic shared memory the launch reserves. A build that differs is refused.
TRITON_FACTS = ("shared",)
MAX_MANIFEST_BYTES = 1 << 20
MAX_CUBIN_BYTES = 64 << 20
ELF_MAGIC = b"\x7fELF"
FATBIN_MAGIC = 0xBA55ED50
#: an entry's name, which is its import's artifact name: imp__ and a bundle subject
#: (kscope_capture.bundle's subject rule) with each character outside [A-Za-z0-9_-] as "_". The
#: serve's load_export checks a name with this same rule.
ENTRY_NAME_RE = re.compile(r"imp__[A-Za-z0-9_][A-Za-z0-9_\-]{0,159}")
#: sections the kernels share besides their own .text: constant banks 1 and up, global data
_SHARED_RE = re.compile(r"^\.nv\.constant[1-9][0-9]*(\..*)?$|^\.nv\.global(\.init)?$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
#: the sections whose data objects (their symbols' offsets and sizes) are part of the identity
_OBJECT_SECTION_RE = re.compile(r"^\.nv\.(global(\.init)?|constant[0-9]+(\..*)?|shared(\..*)?)$")
#: the sections whose relocations are part of the identity: a relocation section's target
_RELOC_TARGET_RE = re.compile(r"^\.text\.|^\.nv\.constant[1-9][0-9]*(\.|$)|^\.nv\.global(\.init)?$")
_TKINFO_ARCH_RE = re.compile(rb"-arch[= ]+(sm_([0-9]{2,3})[af]?)\b")
_ARCH_RE = re.compile(r"^sm_[0-9]{2,3}[af]?$")
EIATTR_PARAM_CBANK = 0x0A
EIATTR_EXTERNS = 0x0F
EIATTR_CBANK_PARAM_SIZE = 0x19
EICOMPAT_ATTR_CUDA_ACCELERATOR_TARGET = 0x09

#: sha256 of every program cubin an edit replaced in this process -> the edit's label. Kept for
#: the life of the process, because the edited cubin stays loaded after the loader stops.
SWAPPED: dict[str, str] = {}
#: the kernel names of those cubins, so a launch recorder made after the swap (capture turned off and on again) still
#: knows an edit may run under them
SWAPPED_SYMBOLS: set[str] = set()
_swapped_lock = threading.Lock()


def was_swapped(sha: str) -> bool:
    """Whether an edited cubin was loaded in place of the program cubin with this sha256."""
    return sha in SWAPPED


def was_swapped_symbol(symbol: str) -> bool:
    """Whether an edited cubin that defines kernel ``symbol`` was loaded in this process."""
    return symbol in SWAPPED_SYMBOLS


class LoadError(ValueError):
    """A load directory or entry that cannot be used."""


class LoadMismatch(RuntimeError):
    """The program built a kernel a load entry names, but not the code the edit was made on."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(v: Any) -> Any:
    return json.loads(json.dumps(v, sort_keys=True))


# ── code identity ───────────────────────────────────────────────────────────

def _elf_tables(cubin: bytes):
    """``(sections, cstr)`` of a cubin (:func:`~kscope_capture.bundle.section_headers`);
    ``cstr(offset)`` reads a NUL-terminated string."""
    def cstr(off: int) -> str:
        return cubin[off: cubin.index(b"\0", off)].decode("latin-1")
    return section_headers(cubin), cstr


def _data_objects(cubin: bytes) -> list[list]:
    """``[[name, section, offset, size]]`` of each symbol the cubin defines in global data, a
    constant bank or shared memory, whatever its type (STT_OBJECT, or STT_CUDA_OBJECT in a
    relocatable build), except section and file symbols: where each global sits is part of the
    code that reads it."""
    secs, cstr = _elf_tables(cubin)
    rows = []
    for s in secs:
        if s.type != 2 or s.name != ".symtab":         # SHT_SYMTAB; not .nv.merc.symtab
            continue
        strtab = secs[s.link].offset
        for off in range(s.offset, s.offset + s.size - 24 + 1, 24):
            st_name, st_info, _, st_shndx, value, size = struct.unpack_from("<IBBHQQ", cubin, off)
            if st_info & 0xF not in (3, 4) and 0 < st_shndx < len(secs) \
                    and _OBJECT_SECTION_RE.match(secs[st_shndx].name):
                rows.append([cstr(strtab + st_name), secs[st_shndx].name, value, size])
    return sorted(rows)


def _relocations(cubin: bytes) -> dict[str, list]:
    """``{section: [[offset, type, symbol name, addend]]}`` for the relocations of the sections
    the identity covers (code, constant banks 1 and up, global data), each symbol named (a
    section symbol by its section), so a symbol table renumbered by line info reads the same.
    Debug and Mercury sections' relocations change with line info and are not read."""
    secs, cstr = _elf_tables(cubin)
    out: dict[str, list] = {}
    for s in secs:
        rela = s.type == 4                             # SHT_RELA; SHT_REL is 9
        target = s.name[len(".rela"):] if s.name.startswith(".rela") else s.name[len(".rel"):]
        if s.type not in (4, 9) or not _RELOC_TARGET_RE.match(target):
            continue
        symtab = secs[s.link]
        strtab = secs[symtab.link].offset
        size = 24 if rela else 16
        rows = []
        for off in range(s.offset, s.offset + s.size - size + 1, size):
            r_off, r_info = struct.unpack_from("<QQ", cubin, off)
            addend = struct.unpack_from("<q", cubin, off + 16)[0] if rela else 0
            st_name, st_info, _, st_shndx = struct.unpack_from(
                "<IBBH", cubin, symtab.offset + (r_info >> 32) * 24)
            sym = (secs[st_shndx].name if st_info & 0xF == 3 and st_shndx < len(secs)
                   else cstr(strtab + st_name))
            rows.append([r_off, r_info & 0xFFFFFFFF, sym, addend])
        out[s.name] = rows
    return out


def _arch_name(sm: int, secs: Mapping) -> str:
    """The target the cubin was built for: ``sm_100a`` (that SM only), ``sm_100f`` (its family)
    or ``sm_100`` (portable). ptxas records it in ``.note.nv.tkinfo`` (``-arch sm_100f``), and
    ``.nv.compat``'s accelerator target, when recorded, must agree (1 for ``a``, else 0). A cubin
    that records neither, or whose two records disagree, gets a name that says so and equals no
    plain arch name."""
    m = _TKINFO_ARCH_RE.search(secs.get(".note.nv.tkinfo", (0, b""))[1])
    named = m.group(1).decode() if m else None
    if named is not None and int(m.group(2)) != sm:
        return f"sm_{sm} (but its -arch names {named})"
    compat = secs.get(".nv.compat")
    target = None
    for attr, val in C._nv_info(compat[1]) if compat is not None else ():
        if attr == EICOMPAT_ATTR_CUDA_ACCELERATOR_TARGET and val:
            target = val[0]
    if named is not None:
        if target is not None and target != (1 if named.endswith("a") else 0):
            return f"{named} (but accelerator target {target})"
        return named
    if sm < 90:
        return f"sm_{sm}"                      # before sm_90 there is no a or f target
    if target == 1:
        return f"sm_{sm}a"
    if target == 0:
        return f"sm_{sm} (or sm_{sm}f: no -arch recorded)"
    return f"sm_{sm} (no -arch and no accelerator target recorded)"


def _param_buffer(info: bytes | None) -> tuple[list | None, int | None]:
    """``([base, size], size)`` of a kernel's parameter buffer in constant bank 0, from
    EIATTR_PARAM_CBANK (its second word: base | size << 16) and EIATTR_CBANK_PARAM_SIZE."""
    cbank = total = None
    for attr, val in C._nv_info(info) if info else ():
        if attr == EIATTR_PARAM_CBANK and len(val) >= 8:
            word, = struct.unpack_from("<I", val, 4)
            cbank = [word & 0xFFFF, word >> 16]
        elif attr == EIATTR_CBANK_PARAM_SIZE and len(val) >= 2:
            total, = struct.unpack_from("<H", val)
    return cbank, total


def _attributes(info: bytes | None) -> list[list]:
    """A kernel's ``.nv.info.<kernel>`` attributes as ``[[attribute, value hex]]``: its thread,
    register and cluster limits among them (``.maxntid``, ``.maxnreg``, ``.explicitcluster``,
    ``.maxclusterrank``). Symbol indices are left out, because line info renumbers the symbol
    table: EIATTR_PARAM_CBANK's first word (its base and size are in ``param_cbank``) and
    EIATTR_EXTERNS (the relocations name the same symbols)."""
    out = []
    for attr, val in C._nv_info(info) if info else ():
        if attr == EIATTR_PARAM_CBANK:
            val = val[4:]
        elif attr == EIATTR_EXTERNS:
            continue
        out.append([attr, val.hex()])
    return out


def identity(cubin: bytes) -> dict:
    """``{"sm", "arch", "kernels": [{symbol, text_sha256, reloc_sha256, info_sha256, params,
    param_cbank, param_bytes, block, cluster, smem_static}], "shared_sha256"}`` of a cubin;
    :class:`~kscope_capture.bundle.BundleError` if it is not one."""
    secs = C.sections(cubin)
    facts = C.kernels(cubin)
    sm = elf_arch(cubin)
    try:
        relocs, objects = _relocations(cubin), _data_objects(cubin)
    except (struct.error, IndexError, ValueError) as e:
        raise BundleError("bad_cubin", f"the cubin's symbols or relocations cannot be read: "
                          f"{e}") from None
    kernels = []
    own = set()
    for sym in sorted(facts):
        f = facts[sym]
        mine = [".rela.text." + sym, ".rel.text." + sym]
        own.update(mine)
        rows = relocs.get(mine[0], []) + relocs.get(mine[1], [])
        info = secs.get(".nv.info." + sym, (0, b""))[1]
        cbank, total = _param_buffer(info)
        kernels.append({"symbol": sym,
                        "text_sha256": _sha(secs.get(".text." + sym, (0, b""))[1]),
                        "reloc_sha256": _sha(json.dumps(rows).encode()),
                        "info_sha256": _sha(json.dumps(_attributes(info)).encode()),
                        "params": [list(p) for p in f["params"]],
                        "param_cbank": cbank, "param_bytes": total,
                        "block": f["block"], "cluster": f["cluster"],
                        "smem_static": f["smem_static"]})
    shared = hashlib.sha256()
    for name in sorted(secs):
        callee = name.startswith(".text.") and name[len(".text."):] not in facts
        if callee or _SHARED_RE.match(name):
            size, raw = secs[name]
            shared.update(f"{name}\0{size}\0".encode())
            shared.update(hashlib.sha256(raw).digest())
    for name in sorted(set(relocs) - own):      # device functions', constant and global data's
        shared.update(f"{name}\0".encode() + json.dumps(relocs[name]).encode())
    shared.update(b"objects\0" + json.dumps(objects).encode())     # where each global sits
    return _canon({"sm": sm, "arch": _arch_name(sm, secs), "kernels": kernels,
                   "shared_sha256": shared.hexdigest()})


def device_sm() -> int | None:
    """The SM of the GPU this process runs its kernels on: the current context's device, else
    device 0. None when there is no CUDA driver or no device to ask (a build with no GPU)."""
    try:
        cuda = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    except OSError:
        return None
    dev, ctx = ctypes.c_int(), ctypes.c_void_p()
    try:
        current = cuda.cuCtxGetCurrent(ctypes.byref(ctx)) == 0 and ctx.value
        if not (current and cuda.cuCtxGetDevice(ctypes.byref(dev)) == 0):
            if cuda.cuInit(0) != 0 or cuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
                return None
        major, minor = ctypes.c_int(), ctypes.c_int()
        if cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev) or \
                cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev):
            return None                        # 75, 76: compute capability major, minor
    except (AttributeError, OSError):
        return None
    return major.value * 10 + minor.value


def runs_on(arch: str, sm: int, gpu: int) -> bool:
    """Whether the driver runs the SASS of a cubin built for ``arch`` (whose ELF names SM
    ``sm``) on a GPU of SM ``gpu`` as it is: ``sm_XYa`` only on sm_XY; ``sm_XYf`` on its family
    and a plain ``sm_XY`` on the same major version, each with a minor version at least its
    own."""
    if arch.endswith("a"):
        return gpu == sm
    return gpu // 10 == sm // 10 and gpu % 10 >= sm % 10


def _short(sym: str) -> str:
    return sym if len(sym) <= 48 else sym[:45] + "..."


def _layout(params) -> str:
    return "[" + ", ".join(f"{o}+{n}" for _, o, n in params) + "]"


def differences(want: Mapping, got: Mapping, *, here: str = "here",
                there: str = "when edited", interface_only: bool = False) -> list[str]:
    """How identity ``got`` (``here``) differs from ``want`` (``there``), in words; empty when
    they match. ``interface_only`` compares what a launch and the edit depend on: the arch, the
    symbols, the parameters and their buffer, block, cluster and static shared memory."""
    if want["sm"] != got["sm"] or want.get("arch") != got.get("arch"):
        return [f"it is built for {got.get('arch') or 'sm_%s' % got['sm']} {here}, "
                f"{want.get('arch') or 'sm_%s' % want['sm']} {there}"]
    w = {k["symbol"]: k for k in want["kernels"]}
    g = {k["symbol"]: k for k in got["kernels"]}
    if set(w) != set(g):
        return [f"its kernels differ ({', '.join(_short(s) for s in sorted(g)) or 'none'} "
                f"{here}, {', '.join(_short(s) for s in sorted(w)) or 'none'} {there})"]
    out = []
    for sym in sorted(w):
        a, b = w[sym], g[sym]
        if a["params"] != b["params"]:
            out.append(f"{_short(sym)}'s parameter layout differs ({_layout(b['params'])} "
                       f"{here}, {_layout(a['params'])} {there})")
        if (a.get("param_cbank"), a.get("param_bytes")) != (b.get("param_cbank"),
                                                            b.get("param_bytes")):
            out.append(f"{_short(sym)}'s parameter buffer differs (bank 0 base and size "
                       f"{b.get('param_cbank')}, {b.get('param_bytes')} B {here}; "
                       f"{a.get('param_cbank')}, {a.get('param_bytes')} B {there})")
        for key in ("block", "cluster"):
            if a.get(key) != b.get(key):
                out.append(f"{_short(sym)}'s {key} differs ({b.get(key)} {here}, "
                           f"{a.get(key)} {there})")
        if a.get("smem_static") != b.get("smem_static"):
            out.append(f"{_short(sym)}'s static shared memory differs ({b.get('smem_static')} B "
                       f"{here}, {a.get('smem_static')} B {there})")
        if interface_only:
            continue
        if a["text_sha256"] != b["text_sha256"]:
            out.append(f"{_short(sym)}'s code differs (.text sha256 {b['text_sha256'][:12]} "
                       f"{here}, {a['text_sha256'][:12]} {there})")
        elif a.get("reloc_sha256") != b.get("reloc_sha256"):
            out.append(f"{_short(sym)}'s relocations differ: its code refers to other "
                       "symbols")
        if a.get("info_sha256") != b.get("info_sha256"):
            out.append(f"{_short(sym)}'s attributes differ (.nv.info: its thread, register or "
                       "cluster limits)")
    if not interface_only and want["shared_sha256"] != got["shared_sha256"]:
        out.append("the device functions, constant data or global data its kernels share "
                   "differ")
    return out


def triton_fact_differences(want: Mapping | None, got: Mapping | None) -> list[str]:
    """How a build's :data:`TRITON_FACTS` differ from the edited build's, in words; a fact either
    side does not know is not compared."""
    out = []
    for k in TRITON_FACTS:
        a, b = (want or {}).get(k), (got or {}).get(k)
        if a is not None and b is not None and _canon(a) != _canon(b):
            out.append(f"its dynamic shared memory differs ({b} B here, {a} B when edited)"
                       if k == "shared" else f"its {k} differs ({b} here, {a} when edited)")
    return out


def triton_differences(want: Mapping | None, got: Mapping | None) -> list[str]:
    """Which recorded Triton compile choices differ, in words. ``got`` None means the program's
    choices could not be read, and nothing is compared."""
    if not want or got is None:
        return []

    def norm(k, v):
        # the JIT lists a parameter with no specialisation as [], an explicit compile omits it
        if k == "specialization" and isinstance(v, dict):
            v = {p: a for p, a in v.items() if a}
        return _canon(v)
    out = []
    for k in TRITON_KEYS:
        if k in want and norm(k, want[k]) != norm(k, got.get(k)):
            out.append(f"{k} {json.dumps(got.get(k), sort_keys=True)} here, "
                       f"{json.dumps(want[k], sort_keys=True)} when edited")
    return out


def fatbin_cubins(data: bytes) -> tuple[list[bytes], bool] | None:
    """The ELF cubins a CUDA fatbin holds, and whether some cubin entry could not be read (a
    compressed one); None when ``data`` is not a fatbin."""
    if len(data) < 16 or struct.unpack_from("<I", data)[0] != FATBIN_MAGIC:
        return None
    _, _, hsize, fsize = struct.unpack_from("<IHHQ", data)
    off, end = hsize, min(len(data), hsize + fsize)
    elfs, unreadable = [], False
    while off + 16 <= end:
        kind, _, ehsize, psize = struct.unpack_from("<HHIQ", data, off)
        if ehsize < 16 or off + ehsize + psize > end:
            unreadable = True
            break
        payload = data[off + ehsize: off + ehsize + psize]
        if kind == 2:                      # 1 is PTX, 2 an ELF; a compressed ELF is no ELF here
            if payload[:4] == ELF_MAGIC:
                elfs.append(payload)
            else:
                unreadable = True
        off += ehsize + psize
    return elfs, unreadable


# ── the manifest ────────────────────────────────────────────────────────────

def make_entry(*, base: bytes, edited: bytes, subject: str, dsl: str, arch: str | None = None,
               triton: Mapping | None = None, kernelscope: Mapping | None = None
               ) -> tuple[dict, dict[str, bytes]]:
    """``(manifest, {"manifest.json": …, "edited.cubin": …})`` for one edit of ``base``.
    ``triton`` is the bundle's producer.options (only :data:`TRITON_KEYS` are kept);
    ``kernelscope`` says where the edit came from (name, patch_id, version_id, …).
    :class:`LoadError` if the edited cubin no longer has the base's launch interface."""
    if dsl not in DSLS:
        raise LoadError(f"a {dsl} kernel cannot be loaded back; the loader takes "
                        + " and ".join(DSLS))
    try:
        want, got = identity(base), identity(edited)
    except BundleError as e:
        raise LoadError(f"a cubin cannot be read: {e.message}") from None
    if not want["kernels"]:
        raise LoadError("the base cubin has no entry kernels")
    _check_arch(arch, want["arch"], "the base cubin")
    diff = differences(want, got, here="edited", there="base", interface_only=True)
    if diff:
        raise LoadError("the edited cubin's launch interface differs from the base's: "
                        + "; ".join(diff))
    base_block = dict(want)
    if dsl == "triton" and triton:
        base_block["triton"] = _canon({k: triton[k] for k in TRITON_KEYS + TRITON_FACTS
                                       if k in triton})
    manifest = {"schema": SCHEMA, "subject": subject, "dsl": dsl, "arch": arch,
                "base": base_block,
                "edited": {"path": EDITED, "sha256": _sha(edited), "bytes": len(edited)},
                "kernelscope": _canon(dict(kernelscope or {}))}
    check_manifest(manifest)
    files = {MANIFEST: (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode(),
             EDITED: bytes(edited)}
    return manifest, files


def _check_arch(named: Any, built: str, what: str) -> None:
    """``named`` (a manifest's or an import's arch) must be the arch ``built`` reads from the
    cubin. A cubin that does not say which target it was built for cannot be checked, and is
    refused rather than taken on trust."""
    if not isinstance(named, str) or named == built:
        return
    if not _ARCH_RE.fullmatch(built):
        raise LoadError(f"{what} does not say which target it was built for ({built}), so it "
                        f"cannot be checked against the {named} its import names")
    raise LoadError(f"{what} is built for {built}, not the {named} its import names")


def _need(cond: bool, what: str) -> None:
    if not cond:
        raise LoadError(f"manifest.json: {what}")


def _is_int(v: Any, lo: int = 0) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= lo


def _ints(v: Any, n: int) -> bool:
    return isinstance(v, list) and len(v) == n and all(_is_int(x) for x in v)


def _check_kernel(i: int, k: Any) -> None:
    where = f"base.kernels[{i}]"
    _need(isinstance(k, dict), f"{where} is not an object")
    _need(isinstance(k.get("symbol"), str) and k["symbol"], f"{where} has no symbol")
    for key in ("text_sha256", "reloc_sha256", "info_sha256"):
        _need(isinstance(k.get(key), str) and _HEX64.fullmatch(k[key]),
              f"{where}.{key} is not a sha256")
    ps = k.get("params")
    _need(isinstance(ps, list) and all(_ints(p, 3) for p in ps),
          f"{where}.params must list [ordinal, offset, size] rows of integers")
    _need(k.get("param_cbank") is None or _ints(k["param_cbank"], 2),
          f"{where}.param_cbank must be [base, size] or null")
    _need(k.get("param_bytes") is None or _is_int(k["param_bytes"]),
          f"{where}.param_bytes must be an integer or null")
    for key in ("block", "cluster"):
        _need(k.get(key) is None or _ints(k[key], 3), f"{where}.{key} must be [x, y, z] or null")
    _need(_is_int(k.get("smem_static")), f"{where}.smem_static must be an integer")


def check_manifest(m: Any) -> dict:
    """Validate a ``kscope-load@1`` manifest's shape; :class:`LoadError` naming the first
    problem."""
    _need(isinstance(m, dict), "not an object")
    _need(m.get("schema") == SCHEMA, f"schema is {m.get('schema')!r}, not {SCHEMA!r}")
    _need(isinstance(m.get("subject"), str) and m["subject"], "no subject")
    _need(m.get("dsl") in DSLS, f"dsl {m.get('dsl')!r} is not one of {list(DSLS)}")
    _need(m.get("arch") is None or (isinstance(m["arch"], str) and _ARCH_RE.fullmatch(m["arch"])),
          f"arch {m.get('arch')!r} is not an arch like sm_100a")
    b = m.get("base")
    _need(isinstance(b, dict), "base is not an object")
    _need(_is_int(b.get("sm")), "base.sm must be an integer")
    _need(isinstance(b.get("arch"), str) and b["arch"].startswith(f"sm_{b['sm']}"),
          "base.arch must name the base cubin's arch")
    _need(isinstance(b.get("shared_sha256"), str) and _HEX64.fullmatch(b["shared_sha256"]),
          "base.shared_sha256 is not a sha256")
    ks = b.get("kernels")
    _need(isinstance(ks, list) and ks, "base.kernels must list the kernels")
    for i, k in enumerate(ks):
        _check_kernel(i, k)
    _need(len({k["symbol"] for k in ks}) == len(ks), "base.kernels names a symbol twice")
    _need(b.get("triton") is None or isinstance(b["triton"], dict), "base.triton is not an object")
    e = m.get("edited")
    _need(isinstance(e, dict) and e.get("path") == EDITED and isinstance(e.get("sha256"), str)
          and _HEX64.fullmatch(e["sha256"]) and _is_int(e.get("bytes")),
          f"edited must name {EDITED}, its sha256 and its size in bytes")
    ks_ = m.get("kernelscope", {})
    _need(isinstance(ks_, dict), "kernelscope is not an object")
    _need(ks_.get("patch_id") is None or _is_int(ks_["patch_id"], 1),
          "kernelscope.patch_id must be a patch id")
    try:
        _check_arch(m.get("arch"), b["arch"], "the base cubin")
    except LoadError as err:
        raise LoadError(f"manifest.json: {err}") from None
    return m


class Entry:
    """One load entry, read and checked: the manifest, the edited bytes and where they live."""

    def __init__(self, path: str, manifest: dict, edited: bytes):
        self.path, self.manifest, self.edited = path, manifest, edited
        self.subject, self.dsl = manifest["subject"], manifest["dsl"]
        self.base = {k: manifest["base"][k] for k in ("sm", "arch", "kernels",
                                                       "shared_sha256")}
        self.triton = manifest["base"].get("triton")
        self.symbols = {k["symbol"] for k in self.base["kernels"]}
        pid = (manifest.get("kernelscope") or {}).get("patch_id")
        self.label = f"{self.subject} patch p{pid}" if pid else self.subject
        self.edited_sha256 = manifest["edited"]["sha256"]


def _read_file(path: str, cap: int, what: str) -> bytes:
    try:
        if os.path.islink(path) or not os.path.isfile(path):
            raise LoadError(f"{what} is missing or not a regular file: {path}")
        if os.path.getsize(path) > cap:
            raise LoadError(f"{what} is over {cap} bytes: {path}")
        with open(path, "rb") as fh:
            return fh.read(cap + 1)
    except OSError as e:
        raise LoadError(f"{what} cannot be read: {path} "
                        f"({e.strerror or type(e).__name__})") from None


def read_entry(path: str) -> Entry:
    """Read and check one entry directory: the manifest, the edited cubin's sha256, and that the
    edited cubin keeps the base's symbols, parameters, block and cluster."""
    raw = _read_file(os.path.join(path, MANIFEST), MAX_MANIFEST_BYTES, MANIFEST)
    try:
        m = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise LoadError(f"{os.path.join(path, MANIFEST)} is not JSON ({e})") from None
    try:
        check_manifest(m)
    except LoadError as e:
        raise LoadError(f"{path}: {e}") from None
    edited = _read_file(os.path.join(path, EDITED), MAX_CUBIN_BYTES, EDITED)
    if _sha(edited) != m["edited"]["sha256"]:
        raise LoadError(f"{os.path.join(path, EDITED)} has sha256 {_sha(edited)[:16]}, not the "
                        f"{m['edited']['sha256'][:16]} its manifest names")
    try:
        got = identity(edited)
    except BundleError as e:
        raise LoadError(f"{os.path.join(path, EDITED)} cannot be read: {e.message}") from None
    try:
        diff = differences(m["base"], got, here="edited", there="base", interface_only=True)
        entry = Entry(os.path.abspath(path), m, edited)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        # check_manifest should have named it; a shape it missed is still not a traceback
        raise LoadError(f"{path}: manifest.json is malformed ({type(e).__name__}: {e})") from None
    if diff:
        raise LoadError(f"{path}: the edited cubin's launch interface differs from the base's: "
                        + "; ".join(diff))
    return entry


def read_dir(path: str) -> list[Entry]:
    """The entries under ``path``: the directory itself when it holds ``manifest.json``, else each
    subdirectory that does. :class:`LoadError` when there are none or one is bad."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise LoadError(f"the load directory {path} does not exist")
    if os.path.lexists(os.path.join(path, MANIFEST)):
        return [read_entry(path)]
    entries = []
    for name in sorted(os.listdir(path)):
        sub = os.path.join(path, name)
        if name.startswith(".") or not os.path.isdir(sub):
            continue
        if os.path.lexists(os.path.join(sub, MANIFEST)):
            entries.append(read_entry(sub))
    if not entries:
        raise LoadError(f"{path} holds no load entry (a directory with {MANIFEST} and {EDITED})")
    return entries


def write_entry(directory: str, entry: str, files: Mapping[str, bytes]) -> str:
    """Write ``<directory>/<entry>/`` from ``files`` (``manifest.json``, ``edited.cubin``),
    replacing an entry of that name; the new one is complete before it appears."""
    if not isinstance(entry, str) or not ENTRY_NAME_RE.fullmatch(entry):
        raise LoadError(f"{entry!r} is not a usable entry name")
    if set(files) != {MANIFEST, EDITED}:
        raise LoadError(f"an entry holds exactly {MANIFEST} and {EDITED}, not {sorted(files)}")
    directory = os.path.abspath(os.path.expanduser(directory))
    os.makedirs(directory, exist_ok=True)
    dest = os.path.join(directory, entry)
    # hidden names: read_dir skips them, so a crash here never leaves a second entry
    tmp = tempfile.mkdtemp(dir=directory, prefix=f".{entry}.", suffix=".partial")
    old = None
    try:
        for rel, data in files.items():
            with open(os.path.join(tmp, rel), "wb") as fh:
                fh.write(data)
        read_entry(tmp)                    # the bytes check out before they replace anything
        if os.path.lexists(dest):
            old = os.path.join(directory, f".{entry}.old-{os.getpid()}")
            os.rename(dest, old)
        os.rename(tmp, dest)
    except BaseException:
        if old is not None and not os.path.lexists(dest):
            os.rename(old, dest)           # the entry that was there stays
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)
    return dest


# ── the loader ──────────────────────────────────────────────────────────────

class Loader:
    """The entries of one load directory, asked once per cubin the program loads."""

    def __init__(self, entries: list[Entry], where: str):
        self.entries = list(entries)
        self.where = where
        self.dsls = {e.dsl for e in self.entries}
        self._lock = threading.Lock()
        self._memo: dict[tuple, tuple] = {}
        #: sha256 of each program cubin replaced -> its entry (the launch recorder reads it)
        self.swaps: dict[str, Entry] = {}
        self.loaded: dict[str, int] = {}          # entry path -> times its cubin was loaded
        self._said: set = set()
        self._other_build: dict[str, str] = {}    # entry path -> why a named build was not it
        self._refused: set[str] = set()           # entry paths a refusal named (said already)
        #: called as ``on_swap(sha, entry)`` after each first swap of a program cubin
        self.on_swap = None
        atexit.register(self.at_exit)

    @classmethod
    def from_dir(cls, path: str) -> "Loader":
        return cls(read_dir(path), os.path.abspath(os.path.expanduser(path)))

    def has(self, dsl: str) -> bool:
        return dsl in self.dsls

    def names(self, dsl: str, cubin: bytes) -> bool:
        """Whether an entry of ``dsl`` names a kernel of ``cubin`` (by symbol), with no effect on
        what the loader has loaded or said."""
        syms = set().union(*(e.symbols for e in self.entries if e.dsl == dsl))
        try:
            return bool(syms & {k["symbol"] for k in identity(cubin)["kernels"]})
        except BundleError:
            return any(s.encode() in cubin for s in syms)

    def _say_once(self, key, msg: str) -> None:
        from .runtime import say
        with self._lock:
            if key in self._said:
                return
            self._said.add(key)
        say(msg)

    def swap(self, dsl: str, cubin: bytes, *, triton: Mapping | None = None,
             count: bool = True) -> bytes | None:
        """The bytes to load in place of ``cubin``: an entry's edited cubin, or None to load it
        as built. :class:`LoadMismatch` when an entry names its kernels but its code differs.
        ``triton`` is the build's compile choices (None: unknown, so not compared). ``count``
        False asks again for a load already counted (the same build's second step)."""
        cands = [e for e in self.entries if e.dsl == dsl]
        if not cands:
            return None
        sha = _sha(cubin)
        key = (dsl, sha, json.dumps(triton, sort_keys=True, default=repr))
        with self._lock:
            hit = self._memo.get(key)
        if hit is None:
            hit = self._decide(cands, cubin, sha, triton)
            with self._lock:
                self._memo[key] = hit
        verdict, entry, msg = hit
        if verdict == "keep":
            return None
        if verdict == "swap":
            gpu = device_sm()
            if gpu is not None and not runs_on(entry.base["arch"], entry.base["sm"], gpu):
                verdict, key = "refuse", (key, gpu)
                msg = (f"kscope_capture: this GPU is sm_{gpu}, and the driver does not run the "
                       f"SASS of a cubin built for {entry.base['arch']} on it, so the edited "
                       f"cubin of {entry.label} would not run as edited. The driver runs an "
                       "sm_XYa cubin's SASS only on sm_XY, an sm_XYf cubin's on its family, and "
                       "a plain sm_XY cubin's on the same major version with a minor version at "
                       f"least its own. Pull an edit made on a build for sm_{gpu}, or run "
                       "without the load directory")
        if verdict == "refuse":
            with self._lock:
                self._refused.add(entry.path)
            self._say_once(("refuse", key), msg[len("kscope_capture: "):])
            raise LoadMismatch(msg)
        first = False
        with self._lock:
            if count:
                self.loaded[entry.path] = self.loaded.get(entry.path, 0) + 1
            if sha not in self.swaps:
                self.swaps[sha] = entry
                first = True
        with _swapped_lock:
            SWAPPED.setdefault(sha, entry.label)
            SWAPPED_SYMBOLS.update(entry.symbols)
        self._say_once(("loaded", entry.path),
                       f"loaded the edited cubin of {entry.label} (sha256 "
                       f"{entry.edited_sha256[:12]}) in place of the one this program built")
        if first and self.on_swap is not None:
            try:
                self.on_swap(sha, entry)
            except Exception:        # noqa: BLE001 - the swap stands; only a note is lost
                pass
        return entry.edited

    def _decide(self, cands: list[Entry], cubin: bytes, sha: str,
                triton: Mapping | None) -> tuple:
        try:
            got = identity(cubin)
        except BundleError as e:
            named = [c for c in cands if any(s.encode() in cubin for s in c.symbols)]
            if not named:
                return ("keep", None, None)
            return ("refuse", named[0],
                    f"kscope_capture: a cubin that names a kernel of the edited "
                    f"{named[0].label} cannot be read ({e.message}), so it cannot be checked "
                    f"against the edit in {self.where}; run without the load directory")
        syms = {k["symbol"] for k in got["kernels"]}
        by_symbol = [c for c in cands if c.symbols & syms]
        if not by_symbol:
            return ("keep", None, None)
        named = []
        for c in by_symbol:
            why = triton_differences(c.triton, triton)
            if why:
                with self._lock:
                    self._other_build.setdefault(c.path, "; ".join(why))
                self._say_once(("other", c.path),
                               f"{c.label}: a build with other compile choices is loaded as "
                               f"built ({'; '.join(why)})")
            else:
                named.append(c)
        if not named:
            return ("keep", None, None)
        exact = [c for c in named if not differences(c.base, got)
                 and not triton_fact_differences(c.triton, triton)]
        if len(exact) == 1:
            return ("swap", exact[0], None)
        what = "kernel " + ", ".join(_short(s) for s in sorted(syms))
        if len(exact) > 1:
            return ("refuse", exact[0],
                    f"kscope_capture: {what} matches {len(exact)} load entries in {self.where} "
                    f"({', '.join(os.path.basename(c.path) for c in exact)}); keep one of them")
        c = named[0]
        diff = differences(c.base, got) + triton_fact_differences(c.triton, triton)
        return ("refuse", c,
                f"kscope_capture: {what} does not match the edited cubin of {c.label} in "
                f"{self.where}: {'; '.join(diff)}. Import this build into KernelScope and "
                "edit it again, or run without the load directory")

    def report(self) -> list[dict]:
        """One row per entry: its subject, patch, edited sha256 and how often it was loaded."""
        with self._lock:
            return [{"subject": e.subject,
                     "patch_id": (e.manifest.get("kernelscope") or {}).get("patch_id"),
                     "edited_sha256": e.edited_sha256,
                     "loaded": self.loaded.get(e.path, 0)} for e in self.entries]

    def at_exit(self) -> None:
        """Say which entries were never loaded, so a run that kept every built kernel says so."""
        from .runtime import say
        for e in self.entries:
            if self.loaded.get(e.path) or e.path in self._refused:
                continue
            other = self._other_build.get(e.path)
            say(f"the edited cubin of {e.label} was not loaded: "
                + (f"this program built it only with other compile choices ({other})" if other
                   else "no kernel this program loaded after the loader started matched it"))

    def close(self) -> None:
        atexit.unregister(self.at_exit)
