"""Verify the locally built executables and their runtime requirements."""

from __future__ import annotations

import ast

import hashlib

import os

import struct

from pathlib import Path

IMAGE_BASES = {
    "python:3.12.14-slim-trixie": (2, 41),              # the MCP image (Debian 13)
    "nvidia/cuda:13.5.0-devel-ubuntu24.04": (2, 39),    # the devel GPU and CPU-NVRTC images
}

IMAGE_GLIBC = min(IMAGE_BASES.values())

SCHEMA = "kernelbox-modal-bins@2"

MANIFEST = "manifest.json"

NAMES = ("sass", "cuda-edit")

PIN = {"sass": {"engine": "source", "sha256": "727db681a04d46aa47079b387a90694cc684113cba7aed141f48f957561a8d90"}}

OVERRIDE_ENV = "KBOX_MODAL_BINS_OVERRIDE"

class ModalBinsError(RuntimeError):
    """The binaries are missing, not the serve's bytes, or would not start
    on the images."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))

_PT_LOAD = 1

_PT_DYNAMIC = 2

_PT_INTERP = 3

_DT_NEEDED = 1

_DT_STRTAB = 5

_DT_VERNEED = 0x6FFFFFFE

_DT_VERNEEDNUM = 0x6FFFFFFF

def _cstr(data, off):
    end = data.index(b"\0", off)
    return data[off:end].decode("ascii", "replace")

def _glibc_version(name):
    """``"GLIBC_2.39"`` -> ``(2, 39)``; None for other names (``GLIBC_PRIVATE``, ``GCC_3.0``)."""
    if not name.startswith("GLIBC_"):
        return None
    try:
        return tuple(int(p) for p in name[len("GLIBC_"):].split("."))
    except ValueError:
        return None

def elf_needs(path) -> dict:
    """Read ELF64 loader library/version requirements without executing the binary."""
    data = Path(path).read_bytes()
    if data[:4] != b"\x7fELF" or len(data) < 64:
        raise ValueError(f"{path}: not an ELF file")
    if data[4] != 2 or data[5] != 1:
        raise ValueError(f"{path}: not a little-endian ELF64 file")
    try:
        return _elf_needs(data)
    except (struct.error, IndexError, ValueError) as exc:
        raise ValueError(f"{path}: malformed ELF ({exc})") from None

def _elf_needs(data) -> dict:
    phoff = struct.unpack_from("<Q", data, 0x20)[0]
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    loads, dyn, interp = [], None, False
    for i in range(phnum):
        (typ, _flags, off, vaddr, _paddr, filesz,
         _memsz, _align) = struct.unpack_from("<IIQQQQQQ", data, phoff + i * phentsize)
        if typ == _PT_LOAD:
            loads.append((vaddr, filesz, off))
        elif typ == _PT_DYNAMIC:
            dyn = (off, filesz)
        elif typ == _PT_INTERP:
            interp = True
    if dyn is None:
        return {"static": not interp, "needed": [], "versions": {}, "glibc_max": None}

    def at(vaddr):
        for base, size, off in loads:
            if base <= vaddr < base + size:
                return off + vaddr - base
        raise ValueError(f"address {vaddr:#x} is in no loaded segment")

    tags, needed_offs = {}, []
    off, size = dyn
    for pos in range(off, off + size, 16):
        tag, val = struct.unpack_from("<qQ", data, pos)
        if tag == 0:
            break
        if tag == _DT_NEEDED:
            needed_offs.append(val)
        else:
            tags.setdefault(tag, val)
    if (needed_offs or _DT_VERNEED in tags) and _DT_STRTAB not in tags:
        raise ValueError("a dynamic segment with names but no DT_STRTAB")
    strtab = at(tags[_DT_STRTAB]) if _DT_STRTAB in tags else 0
    needed = [_cstr(data, strtab + v) for v in needed_offs]
    versions = {}
    if _DT_VERNEED in tags:
        if _DT_VERNEEDNUM not in tags:
            raise ValueError("DT_VERNEED without DT_VERNEEDNUM")
        pos = at(tags[_DT_VERNEED])
        for _ in range(tags[_DT_VERNEEDNUM]):
            _ver, cnt, file_, aux, nxt = struct.unpack_from("<HHIII", data, pos)
            lib = versions.setdefault(_cstr(data, strtab + file_), [])
            apos = pos + aux
            for _ in range(cnt):
                _hash, _vflags, _other, name, anext = struct.unpack_from("<IHHII", data, apos)
                lib.append(_cstr(data, strtab + name))
                if not anext:
                    break
                apos += anext
            if not nxt:
                break
            pos += nxt
    glibc = [v for names in versions.values() for n in names
             if (v := _glibc_version(n)) is not None]
    return {"static": not interp, "needed": needed,
            "versions": {k: sorted(set(v)) for k, v in sorted(versions.items())},
            "glibc_max": ".".join(map(str, max(glibc))) if glibc else None}

def glibc_problem(path, image_glibc=IMAGE_GLIBC):
    """None when ``path``'s version needs fit glibc ``image_glibc``, else every missing GLIBC
    version by name (the loader stops at the first; a fix must clear all)."""
    try:
        info = elf_needs(path)
    except (OSError, ValueError) as exc:
        return str(exc)
    missing = sorted({n for names in info["versions"].values() for n in names
                      if (v := _glibc_version(n)) is not None and v > tuple(image_glibc)},
                     key=_glibc_version)
    if missing:
        return (f"{Path(path).name} needs {', '.join(missing)}; the image's glibc "
                f"is {'.'.join(map(str, image_glibc))}")
    return None

def _kernelbox_root() -> Path:
    return Path(__file__).resolve().parents[2]

def default_out_dir() -> Path:
    env = (os.environ.get("KBOX_MODAL_BINS_DIR") or "").strip()
    return Path(env) if env else _kernelbox_root() / "build" / "modal-bins"

def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _sass_isa_root() -> Path:
    """sass-isa through rsi_core.paths; raises ``Unresolved`` in a
    standalone kernelbox checkout."""
    from rsi_core import paths
    return Path(paths.unit_root("sass-isa"))

def sources_present() -> bool:
    """Detect adjacent sass-isa build sources by layout; standalone KernelBox may omit them."""
    try:
        from rsi_core import paths
        _sass_isa_root()
        return True
    except ImportError:
        pass
    except paths.Unresolved:
        pass
    return (_kernelbox_root().parents[1] / "sass-isa").is_dir()

def engine_record(engine: str, ruler=None) -> dict:
    """``{"sass": sha256, "where": dir}`` of ``engine`` in sass-isa's ENGINE registry
    (``tools/ruler.py`` ``GENERATIONS``), read with ``ast``: importing a sass-isa tool would be
    an undeclared cross-unit edge. Raises ModalBinsError when missing."""
    try:
        path = Path(ruler) if ruler else _sass_isa_root() / "tools" / "ruler.py"
        tree = ast.parse(path.read_text(), filename=str(path))
    except Exception as exc:                # noqa: BLE001 - reported, not raised
        raise ModalBinsError([f"cannot read the ENGINE record (sass-isa "
                              f"tools/ruler.py): {exc}"]) from None
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "GENERATIONS"
                        for t in node.targets)):
            try:
                gens = ast.literal_eval(node.value)
            except ValueError as exc:
                raise ModalBinsError([f"{path}: GENERATIONS is not a literal ({exc})"]) from None
            ent = gens.get(engine) if isinstance(gens, dict) else None
            if not isinstance(ent, dict) or not isinstance(ent.get("sass"), str):
                raise ModalBinsError([f"{path}: no {engine} with a sass sha256 in "
                                      "GENERATIONS"])
            return {"sass": ent["sass"], "where": ent.get("where")}
    raise ModalBinsError([f"{path}: no GENERATIONS registry"])

def record_problem(name: str, sha: str, engine=None):
    """None when ``sha`` is ``name``'s pin, else why. ``sass`` must equal both the pin and the
    ENGINE record, so a drifted pin refuses too."""
    pin = PIN.get(name)
    if pin is None:
        return f"{name}: not a pinned binary"
    if sha != pin["sha256"]:
        what = (f"{pin['engine']} sass" if name == "sass"
                else f"release {pin['release'][:9]} cuda-edit")
        return (f"{name}: sha256 {sha[:16]} is not the pinned {what} "
                f"{pin['sha256'][:16]} (kernelbox.modal_bins.PIN)")
    if name == "sass":
        rec = engine if engine is not None else engine_record(pin["engine"])
        if rec["sass"] != sha:
            return (f"sass: sha256 {sha[:16]} is not the ENGINE record's "
                    f"{pin['engine']} sass {rec['sass'][:16]} (sass-isa tools/ruler.py)")
    return None
