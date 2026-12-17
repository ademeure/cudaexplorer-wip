"""The bridge to ``cudaparsers/ffi``: native ports of Python parsers and readers (the crate's README lists
them with their originals), and the mode that picks them.

``CUDAPARSERS_NATIVE`` decides at each call (unset or empty means ``1``):

- ``1`` runs the native port. A missing, stale or broken library raises NativeLibraryError, which
  names ``make cudaparsers-ffi``; nothing falls back to Python silently.
- ``0`` runs the Python original alone, and never loads the library.
- ``shadow-strict`` runs both and raises NativeShadowMismatch when they disagree.

A port gives one of three answers: a value, which equals the original's; REFUSED, where the original
raises; or OUTSIDE, for an input outside its domain (a listing with a non-ASCII or unusual control
byte or of 2 GiB or more, a number past 64 bits, a decimal number of more than 18 digits, a file
pyelftools may read otherwise than plainly, an LZ4 or zstd stream that does not decode to its declared
size).
On REFUSED and OUTSIDE the
original runs and returns or raises what it does, so a caller always gets the original's own
exception. ``choose`` runs that rule for every call site, which never sees the two sentinels.

Both errors derive from NativeError, a RuntimeError. Pools and servers deliver an ordinary exception
like any other, and each call site's broad handlers re-raise NativeError before they turn an
exception into a quiet value.

The library is current when the build inputs it records (the crate's build.rs puts them in at every
``cargo build``, and ``cp_source`` returns them) hash to the identity of the crate's build inputs now:
a sha256 over Cargo.toml, Cargo.lock and every .rs file under src/, read directly. It needs no git, so
a copy that is not a checkout checks the same way, and an edit to a README or a stray file leaves it
current.

``CUDAPARSERS_NATIVE_LIB`` names another library file (blank is unset), read when the library is
first loaded; it is checked against this tree's crate in the same way. The library is one of the
registry's in scripts/native_libs.py, which every route that sets up a checkout, a release, an image
or a bundle builds and checks.
"""
from __future__ import annotations

import hashlib
import os
import reprlib
import stat
import struct
import sys
import threading
from typing import Any, Callable, List, Mapping, Optional, Tuple

from . import forksafe as _forksafe
from . import paths as _paths

ABI = 6
MODES = ("0", "1", "shadow-strict")
BUILD = "make cudaparsers-ffi"
# a process keeps the library it has loaded, so one that met a stale or broken library starts again
FIX = f"run {BUILD} and start this process again, or set CUDAPARSERS_NATIVE=0"


class NativeError(RuntimeError):
    """The bridge's own errors. A handler that turns an exception into a quiet value (None, an empty
    map, a skipped file) re-raises this first."""


class NativeLibraryError(NativeError):
    """The library is missing, stale or broken, or CUDAPARSERS_NATIVE names no mode."""


class NativeShadowMismatch(NativeError):
    """CUDAPARSERS_NATIVE=shadow-strict saw the port and its original disagree."""


class _Sentinel:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return self.name


#: a port's answer for an input outside its domain: the original answers it
OUTSIDE = _Sentinel("OUTSIDE")
#: a port's answer where its original raises: the original runs and raises its own exception
REFUSED = _Sentinel("REFUSED")


def mode() -> str:
    raw = os.environ.get("CUDAPARSERS_NATIVE", "").strip()
    m = raw or "1"
    if m not in MODES:
        raise NativeLibraryError(f"CUDAPARSERS_NATIVE={raw!r} names no mode; use one of {', '.join(MODES)}")
    return m


def choose(what: str, native: Callable[[], Any], original: Callable[[], Any],
           same: Optional[Callable[[Any, Any], bool]] = None) -> Any:
    """Run ``native`` or ``original`` as CUDAPARSERS_NATIVE says, and return or raise what the caller
    gets. ``native`` returns a value, OUTSIDE or REFUSED; an exception from it (the bridge's own, a
    MemoryError, a caller's callback) passes through as it is. In shadow-strict a value must equal the
    original's (or, with ``same``, satisfy ``same(native's, original's)``, for a value that names
    bytes elsewhere), and REFUSED must meet an original that raises, whose exception is then raised.
    An exception from ``same`` means the comparison could not be made, and raises NativeError."""
    m = mode()
    if m == "0":
        return original()
    got = native()
    if m == "1":
        return original() if got is OUTSIDE or got is REFUSED else got
    if got is OUTSIDE:
        return original()
    try:
        want = original()
    except Exception as exc:
        if got is REFUSED:
            raise
        raise NativeShadowMismatch(f"{what}: the native port gave {_show(got)}, the Python original "
                                   f"raised {type(exc).__name__}: {_show(str(exc))}") from exc
    if got is not REFUSED and same is not None:
        try:
            agree = same(got, want)
        except Exception as exc:
            # never an ordinary exception, which a caller's broad handler could turn into a quiet value
            raise NativeError(f"{what}: shadow-strict could not compare the native port's value with "
                              f"the original's ({type(exc).__name__}: {_show(str(exc))})") from exc
    else:
        agree = got is not REFUSED and got == want
    if not agree:
        raise NativeShadowMismatch(f"{what}: the native port gave {_show(got)}, "
                                   f"the Python original {_show(want)}")
    return got


def converted(got: Any, convert: Callable[[Any], Any]) -> Any:
    """``convert(got)`` when a port gave a value; OUTSIDE or REFUSED as it is."""
    return got if got is OUTSIDE or got is REFUSED else convert(got)


class _Bounded(reprlib.Repr):
    """reprlib bounds the built-in containers and hands anything else to repr() whole. The parsers'
    rows are dataclasses that hold lists, so a dataclass is shown field by field under the same bounds."""

    def repr_instance(self, x: Any, level: int) -> str:
        fields = getattr(type(x), "__dataclass_fields__", None)
        if fields is None:
            return super().repr_instance(x, level)
        if level <= 0:
            return f"{type(x).__name__}(...)"
        return "%s(%s)" % (type(x).__name__, ", ".join(
            f"{name}={self.repr1(getattr(x, name, None), level - 1)}" for name in fields))


_REPR = _Bounded()
_REPR.maxstring = _REPR.maxother = 300


def _show(val: Any) -> str:
    """A bounded repr: it looks at a few items of a container, so a huge value cannot run out of memory
    in place of the mismatch it describes."""
    return _REPR.repr(val)


# --------------------------------------------------------------------------- the library

# a thread of the parent may hold the lock at a fork, and that thread does not exist in the child
_LOCK = _forksafe.fresh(threading.Lock())
_LIB: Optional["_Lib"] = None


def _ffi_dir() -> str:
    try:
        return os.path.join(_paths.unit_root("cudaparsers"), "ffi")
    except _paths.Unresolved as e:
        raise NativeLibraryError(f"cudaparsers_ffi: no cudaparsers folder ({e}); set "
                                 "CUDAPARSERS_NATIVE=0 or build it with " + BUILD) from None


def source_digest(ffi_dir: Optional[str] = None) -> str:
    """The identity of the crate's build inputs: a sha256 over Cargo.toml, Cargo.lock and every .rs
    file under src/, in sorted order of their path relative to the crate, each as the path, a NUL,
    the byte length in decimal, a NUL and the bytes. It refuses what the crate's build.rs refuses: a
    symlinked folder under src/ and a .rs path that is not UTF-8."""
    ffi_dir = ffi_dir or _ffi_dir()
    try:
        names = ["Cargo.toml", "Cargo.lock"]
        for top, dirs, files in os.walk(os.path.join(ffi_dir, "src")):
            for d in dirs:      # os.walk would skip it, and cargo would compile what it holds
                if os.path.islink(os.path.join(top, d)):
                    raise OSError(f"{os.path.join(top, d)} is a symlinked folder, which the identity does not follow")
            names += [os.path.relpath(os.path.join(top, f), ffi_dir).replace(os.sep, "/")
                      for f in files if f.endswith(".rs")]
        h = hashlib.sha256()
        for rel in sorted(names):
            with open(os.path.join(ffi_dir, rel), "rb") as f:
                data = f.read()
            # a .rs path that is not UTF-8 raises here, as it does in build.rs
            h.update(b"%s\0%d\0" % (rel.encode("utf-8"), len(data)))
            h.update(data)
        return h.hexdigest()
    except Exception as e:
        raise NativeLibraryError(f"cudaparsers_ffi: cannot read the source identity of {ffi_dir} "
                                 f"({type(e).__name__}: {e}); {FIX}") from e


def library_path(ffi_dir: Optional[str] = None) -> str:
    """The library ``make cudaparsers-ffi`` builds in the crate's target/release."""
    name = "libcudaparsers_ffi.dylib" if sys.platform == "darwin" else "libcudaparsers_ffi.so"
    return os.path.join(ffi_dir or _ffi_dir(), "target", "release", name)


def built_identity(lib: "_Lib") -> str:
    """The source identity of the build inputs ``lib`` records: the sha256 source_digest() computes.
    NativeLibraryError when the library answers no record (REFUSED or OUTSIDE)."""
    record = lib.call(lib.dll.cp_source)
    if not isinstance(record, bytes):
        raise NativeLibraryError(f"cudaparsers_ffi cp_source answered {record!r}, not its build inputs")
    return hashlib.sha256(record).hexdigest()


def library() -> "_Lib":
    """The loaded library, checked once a process; NativeLibraryError when it is missing, stale or
    broken. A loaded library is returned without taking the lock."""
    global _LIB
    lib = _LIB
    if lib is not None:
        return lib
    with _LOCK:
        if _LIB is None:
            _LIB = _load(_ffi_dir())
        return _LIB


def clear_cache() -> None:
    """Forget the loaded library, so the next call checks it again (tests)."""
    global _LIB
    with _LOCK:
        _LIB = None


def _load(ffi_dir: str) -> "_Lib":
    named = (os.environ.get("CUDAPARSERS_NATIVE_LIB") or "").strip()
    path = os.path.abspath(named) if named else library_path(ffi_dir)
    where = f"CUDAPARSERS_NATIVE_LIB={named!r}: {path}" if named else path
    if not os.path.isfile(path):
        raise NativeLibraryError(f"cudaparsers_ffi is not built ({where} is missing); {FIX}")
    import ctypes
    try:
        dll = ctypes.CDLL(path)
        # the ABI first: no other entry point runs before it matches
        dll.cp_abi.argtypes = []
        dll.cp_abi.restype = ctypes.c_uint32
        abi = dll.cp_abi()
    except (OSError, AttributeError) as e:
        raise NativeLibraryError(f"cudaparsers_ffi at {where} does not load ({e}); {FIX}") from None
    if abi != ABI:
        raise NativeLibraryError(f"cudaparsers_ffi at {where} has ABI {abi}, this bridge needs {ABI}; {FIX}")
    try:
        lib = _Lib(dll, ctypes)
        built_from = built_identity(lib)
    except (OSError, AttributeError, ValueError, NativeLibraryError) as e:
        # a failure to read the stamp is the library's and names the fix; a failed allocation stays MemoryError
        raise NativeLibraryError(f"cudaparsers_ffi at {where} does not load ({e}); {FIX}") from None
    now = source_digest(ffi_dir)
    if built_from != now:
        raise NativeLibraryError(f"cudaparsers_ffi at {where} is stale: built from source {built_from}, "
                                 f"the source is now {now}; {FIX}")
    return lib


class _Lib:
    def __init__(self, dll: Any, ctypes: Any):
        self.dll = dll
        self._ct = ctypes
        u8p = ctypes.POINTER(ctypes.c_uint8)
        out = [ctypes.POINTER(u8p), ctypes.POINTER(ctypes.c_size_t)]
        buf = [ctypes.c_char_p, ctypes.c_size_t]
        u32 = [ctypes.c_uint32]
        for name, args in (("cp_source", []),
                           ("cp_line_rows", buf + buf + u32),
                           ("cp_twin_line_units", buf + buf),
                           ("cp_parse_disasm", buf + u32 + buf + buf),
                           ("cp_note_labels", buf + buf),
                           ("cp_derive_listing", buf + u32),
                           ("cp_twin_elf_tables", buf + buf),
                           ("cp_device_text", buf),
                           ("cp_line_inputs", buf),
                           ("cp_patch_words", buf + buf + buf),
                           ("cp_dump_cubin_mem", buf),
                           ("cp_set_regcount_mem", buf + buf + u32 + u32),
                           ("cp_nvinfo_parse", buf),
                           ("cp_brx_imm", buf + u32)):
            fn = getattr(dll, name)
            fn.argtypes = args + out
            fn.restype = ctypes.c_int32
        for name in ("cp_lz4_block", "cp_zstd_block"):     # decode into a caller's buffer, a code only
            fn = getattr(dll, name)
            fn.argtypes = buf + [ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_int32
        dll.cp_free.argtypes = [u8p, ctypes.c_size_t]
        dll.cp_free.restype = None

    def call(self, fn: Any, *args: Any) -> Any:
        """``fn(*args)``'s result bytes, REFUSED or OUTSIDE. A failed allocation raises MemoryError, as
        the original would; any other failure is a broken library or a bridge bug, and raises
        NativeLibraryError."""
        ct = self._ct
        ptr = ct.POINTER(ct.c_uint8)()
        size = ct.c_size_t(0)
        rc = fn(*args, ct.byref(ptr), ct.byref(size))
        data = b""
        if ptr:
            try:
                # copied by length: ctypes.string_at takes its size as a C int, which a result of
                # 2 GiB or more overflows
                if size.value:
                    data = bytes((ct.c_uint8 * size.value).from_address(ct.addressof(ptr.contents)))
            finally:
                self.dll.cp_free(ptr, size)
        if rc == 0:
            return data
        if rc == -2:
            return REFUSED
        if rc == -3:
            return OUTSIDE
        if rc == -5:
            raise MemoryError(f"cudaparsers_ffi {fn.__name__}: an allocation failed")
        raise NativeLibraryError(f"cudaparsers_ffi {fn.__name__} failed with code {rc}")


# --------------------------------------------------------------------------- the ports


def line_rows(data: bytes, rela_by_offset: Optional[Mapping[int, Optional[str]]], *,
              viewer: bool = False) -> Any:
    """``[(addr, line, func)]`` as the `.nv_debug_line_sass` decoders of build_ptx_correlation and
    corpus_disasm (or, with ``viewer``, the corpus generator's viewer.py) return it, REFUSED or OUTSIDE. The
    others name a row's function by ``rela_by_offset.get(offset)`` when that is not None, viewer.py
    by ``offset in rela_by_offset``."""
    data = bytes(data)
    keys = [k for k, v in (rela_by_offset or {}).items()
            if isinstance(k, int) and 0 <= k < len(data) and (viewer or v is not None)]
    names = [rela_by_offset[k] for k in keys]
    lib = library()
    got = lib.call(lib.dll.cp_line_rows, data, len(data), struct.pack(f"<{len(keys)}Q", *keys),
                   8 * len(keys), int(viewer))
    return converted(got, lambda buf: [(a, ln, names[k] if k >= 0 else None)
                                       for a, ln, k in struct.iter_unpack("<qqq", buf)])


def twin_line_units(data: bytes, relocs: bytes) -> Any:
    """twin_listing's line units as ``[(dirs, files, seqs)]`` (cudaparsers/ffi/src/twin_lines.rs):
    dirs as ``(start, end)`` byte ranges of ``data``, files as ``(start, end, dir)``, seqs as
    ``(relocation record index, rows)``; or REFUSED or OUTSIDE."""
    data, relocs = bytes(data), bytes(relocs)     # ctypes takes bytes alone as a char pointer
    lib = library()
    return converted(lib.call(lib.dll.cp_twin_line_units, data, len(data), relocs, len(relocs)), _read_twin)


_TWIN_ROW = struct.Struct("<4q?B2q?")


def _read_twin(buf: bytes) -> List[tuple]:
    mv = memoryview(buf)
    n_units, = struct.unpack_from("<I", mv, 0)
    pos = 4
    units = []
    for _ in range(n_units):
        n, = struct.unpack_from("<I", mv, pos)
        dirs = list(struct.iter_unpack("<QQ", mv[pos + 4:pos + 4 + 16 * n]))
        pos += 4 + 16 * n
        n, = struct.unpack_from("<I", mv, pos)
        files = list(struct.iter_unpack("<QQq", mv[pos + 4:pos + 4 + 24 * n]))
        pos += 4 + 24 * n
        n_seqs, = struct.unpack_from("<I", mv, pos)
        pos += 4
        seqs = []
        for _ in range(n_seqs):
            reloc, n = struct.unpack_from("<II", mv, pos)
            pos += 8
            end = pos + _TWIN_ROW.size * n
            seqs.append((reloc, [(a, f, ln, c, st, (x, y) if has else None, last)
                                 for a, f, ln, c, st, has, x, y, last in _TWIN_ROW.iter_unpack(mv[pos:end])]))
            pos = end
        units.append((dirs, files, seqs))
    return units


def _ascii(text: str) -> Optional[bytes]:
    return text.encode("ascii") if text.isascii() else None


def _note_tables() -> bytes:
    from .nvinfo_notes import NOTE_TABLES
    return "\n".join(sorted(NOTE_TABLES.values())).encode("ascii")


def parse_disasm(text: str, *, include_labels: bool, encodings: bool, only: Optional[str]) -> Any:
    """``(files, funcs, chains, rows)`` of nvtools.parse_disasm's listing (cudaparsers/ffi/src/disasm.rs
    says the layout; files in the order the listing first names them), REFUSED where the original
    raises DisasmParseError, or OUTSIDE."""
    lib = library()     # every port loads the library first, so in mode 1 a missing one raises
    raw = _ascii(text)
    if raw is None:
        return OUTSIDE
    only_b = b"" if only is None else only.encode("utf-8", "surrogatepass")
    flags = int(include_labels) | int(encodings) << 1 | int(only is not None) << 2
    notes = _note_tables()
    return converted(lib.call(lib.dll.cp_parse_disasm, raw, len(raw), flags, only_b, len(only_b), notes,
                              len(notes)), _read_cpda)


def _names(mv: memoryview, pos: int, n: int) -> Tuple[List[str], int]:
    """``n`` (u32 length, ASCII bytes) names from ``pos``, and the position after them."""
    names = []
    for _ in range(n):
        size, = struct.unpack_from("<I", mv, pos)
        names.append(str(mv[pos + 4:pos + 4 + size], "ascii"))
        pos += 4 + size
    return names, pos


def _read_cpda(buf: bytes) -> Tuple[List[str], List[str], List[List[Tuple[int, int]]], List[tuple]]:
    mv = memoryview(buf)
    magic, version, n_files, n_funcs, n_chains, n_rows = struct.unpack_from("<4s5I", mv, 0)
    if magic != b"CPDA" or version != 2:
        raise NativeLibraryError(f"cudaparsers_ffi parse_disasm wrote {magic!r} v{version}, not CPDA v2")
    names, pos = _names(mv, 24, n_files + n_funcs)
    chains = []
    for _ in range(n_chains):
        depth, = struct.unpack_from("<I", mv, pos)
        pos += 4
        chains.append(list(struct.iter_unpack("<Iq", mv[pos:pos + 12 * depth])))
        pos += 12 * depth
    rows = []
    head = struct.Struct("<iqIiqiB")
    for _ in range(n_rows):
        idx, addr, func, file, line, chain, flags = head.unpack_from(mv, pos)
        pos += head.size
        ic = None
        if flags & 1:
            lo, hi = struct.unpack_from("<QQ", mv, pos)
            ic = lo | hi << 64
            pos += 16
        n, = struct.unpack_from("<I", mv, pos)
        rows.append((idx, addr, func, file, line, chain, bool(flags & 2), ic, str(mv[pos + 4:pos + 4 + n], "ascii")))
        pos += 4 + n
    return names[:n_files], names[n_files:], chains, rows


def note_labels(text: str) -> Any:
    """nvtools.note_labels's set, or OUTSIDE."""
    lib = library()
    raw = _ascii(text)
    if raw is None:
        return OUTSIDE
    notes = _note_tables()
    got = lib.call(lib.dll.cp_note_labels, raw, len(raw), notes, len(notes))
    return converted(got, lambda buf: set(_names(memoryview(buf), 4, struct.unpack_from("<I", buf, 0)[0])[0]))


_DERIVE = {("-gi",): 1, ("-g", "-hex"): 2, ("-g",): 3, (): 4}


def derive_listing(text: str, want: Tuple[str, ...]) -> Any:
    """nvtools.derive_listing's ``want`` listing from a ``-gi -hex`` one (``want`` one of _DERIVE), or
    OUTSIDE, which also stands for the original's None."""
    lib = library()
    raw = _ascii(text)
    if raw is None:
        return OUTSIDE
    return converted(lib.call(lib.dll.cp_derive_listing, raw, len(raw), _DERIVE[tuple(want)]),
                     lambda buf: buf.decode("ascii"))


_SYMBOL = struct.Struct("<QQBBHQQ")
_RELOC = struct.Struct("<QIIq")


def twin_elf_tables(data: bytes, table: bytes) -> Any:
    """The symbol and relocation tables twin_listing's ``_read_elf_py`` reads (cudaparsers/ffi/src/
    twin_elf.rs), as ``(symbols, relocs)``: symbols as ``(name_start, name_end, info, other, shndx,
    value, size)`` with the name's byte range in ``data``, relocs as ``[(target, rela, [(offset, sym,
    type, addend)])]`` in section order; or REFUSED. ``table`` packs each section header as
    ``<4I3Q`` (type, link, info, 0, offset, size, entsize)."""
    data = bytes(data)      # ctypes takes bytes alone as a char pointer
    lib = library()
    return converted(lib.call(lib.dll.cp_twin_elf_tables, data, len(data), table, len(table)), _read_tables)


def _read_tables(buf: bytes) -> Tuple[List[tuple], List[tuple]]:
    mv = memoryview(buf)
    n, = struct.unpack_from("<I", mv, 0)
    pos = 4 + _SYMBOL.size * n
    symbols = list(_SYMBOL.iter_unpack(mv[4:pos]))
    n_sections, = struct.unpack_from("<I", mv, pos)
    pos += 4
    relocs = []
    for _ in range(n_sections):
        target, rela, n = struct.unpack_from("<IBI", mv, pos)
        end = pos + 9 + _RELOC.size * n
        relocs.append((target, bool(rela), list(_RELOC.iter_unpack(mv[pos + 9:end]))))
        pos = end
    return symbols, relocs


#: The largest file the two file ports read: the corpus extractor's cap on one ELF member
#: (DEFAULT_FALLBACK_ELF_BYTES, 512 MiB), the only size cap among their callers. A larger file is
#: OUTSIDE, so the original answers it.
FILE_BYTES = 512 << 20


def _on_file(path: Any, read: Callable[["_Lib", bytes], Any]) -> Any:
    """``read(lib, data)`` over the bytes of the file at ``path``, read whole with one read of its size
    plus one byte; OUTSIDE when the path is not a regular file (with nothing opened, so a FIFO is
    opened once, by the original), when the file cannot be read, is empty or larger than FILE_BYTES
    (with nothing read), grew or shrank after its fstat (so a port never sees a prefix as a whole
    file), or when holding it fails for memory: that allocation is the bridge's own, which the
    original (pyelftools, reading lazily) never makes."""
    lib = library()
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return OUTSIDE
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            if not 0 < size <= FILE_BYTES:
                return OUTSIDE
            data = f.read(size + 1)
    except (OSError, MemoryError):
        return OUTSIDE
    if len(data) != size:
        return OUTSIDE
    return read(lib, data)


def device_text(path: Any) -> Any:
    """extract._has_callable_device_text_py's answer for the file at ``path``: does a section named
    ``.text.*`` have a nonzero size (cudaparsers/ffi/src/elftools.rs); or OUTSIDE."""
    return _on_file(path, lambda lib, data: converted(lib.call(lib.dll.cp_device_text, data, len(data)),
                                                      lambda got: got == b"\x01"))


_LINE_INPUTS = struct.Struct("<B4QI")


def cubin_line_inputs(path: Any, *, ptx_alone: bool = False) -> Any:
    """What the line-row callers read from the cubin at ``path`` through pyelftools
    (cudaparsers/ffi/src/elftools.rs): ``(line bytes, ptx bytes, {r_offset: symbol name})`` of
    ``.nv_debug_line_sass``, ``.nv_debug_ptx_txt`` and ``.rela.nv_debug_line_sass``. None when the PTX
    section is absent, or the line section is and ``ptx_alone`` is not set; with ``ptx_alone``, a
    missing line section gives ``(None, ptx bytes, None)``. Or OUTSIDE."""
    def read(lib: "_Lib", data: bytes) -> Any:
        got = lib.call(lib.dll.cp_line_inputs, data, len(data))
        if got is OUTSIDE or got is REFUSED:
            return got
        present, l0, l1, p0, p1, n = _LINE_INPUTS.unpack_from(got, 0)
        if not present & 2:
            return None
        ptx = data[p0:p1]
        if not present & 1:
            return (None, ptx, None) if ptx_alone else None
        rows = memoryview(got)[_LINE_INPUTS.size:_LINE_INPUTS.size + 24 * n]
        # the port gives only ASCII names, which every pyelftools version decodes alike
        names = {off: data[s:e].decode("ascii") for off, s, e in struct.iter_unpack("<QQQ", rows)}
        return data[l0:l1], ptx, names
    return _on_file(path, read)


def lz4_block(src: bytes, size: int) -> Any:
    """The ``size`` bytes, as a bytearray, that the LZ4 block ``src`` of a compressed fatbin member
    decodes to (cudaparsers/ffi/src/fatbin.rs); or OUTSIDE when it does not decode to exactly that
    many, breaks LZ4's end-of-block rules, or its buffer cannot be allocated."""
    return _decode_member("cp_lz4_block", src, size)


def zstd_block(src: bytes, size: int) -> Any:
    """The ``size`` bytes, as a bytearray, that the zstd frames ``src`` of a compressed fatbin member
    decode to; or OUTSIDE when they do not decode to exactly that many, the decoder rejects them, a
    frame is skippable or its window is past the streaming limit, they declare more than their
    length can decode to (``_zstd_within_bound``), or the buffer or the decoder's context cannot be
    allocated."""
    return _decode_member("cp_zstd_block", src, size)


#: The most bytes one member may declare before its buffer is allocated: cudaparsers' ENTRY_CEILING
#: (cudaparsers/src/fatbin.rs), at least 8 times the largest real decoded entry measured.
MEMBER_CEILING = 4 << 30


def _lz4_within_bound(src: bytes, size: int) -> bool:
    """Conservative upper bound: True if an LZ4 block of ``len(src)`` bytes could expand to ``size`` bytes."""
    return len(src) > 0 and size <= 255 * len(src) + 256


def _zstd_within_bound(src: bytes, size: int) -> bool:
    """True when zstd frames of ``len(src)`` bytes could decode to ``size`` bytes. A zstd block
    regenerates at most 128 KiB (the format's Block_Maximum_Size) and costs at least four input
    bytes (a three-byte block header and the one byte of an RLE block), so no valid input of n
    bytes decodes to more than n/4 blocks of 128 KiB. A member that declares more is OUTSIDE
    before its buffer is made, so a lying header can make this process commit no more than a
    valid member of the same length could."""
    return len(src) > 0 and size <= (len(src) // 4 + 1) * (128 << 10)


def _decode_member(name: str, src: bytes, size: int) -> Any:
    """A failed allocation is OUTSIDE, not MemoryError: the original is cuobjdump, which decodes in its
    own process and allocates nothing in this one, so the container goes to it. A member declaring
    more than MEMBER_CEILING, or more than its compressed bytes could decode to, goes to it the same
    way, before any buffer is allocated, so a header cannot make this process reserve what no real
    member needs."""
    import ctypes
    lib = library()
    within_bound = _lz4_within_bound if name == "cp_lz4_block" else _zstd_within_bound
    if size <= 0 or size > MEMBER_CEILING or not within_bound(src, size):
        return OUTSIDE
    try:
        out = bytearray(size)
        dst = (ctypes.c_char * size).from_buffer(out)
    except MemoryError:
        return OUTSIDE
    try:
        rc = getattr(lib.dll, name)(src, len(src), ctypes.addressof(dst), size)
    finally:
        del dst
    if rc == 0:
        return out
    if rc in (-3, -5):
        return OUTSIDE
    raise NativeLibraryError(f"cudaparsers_ffi {name} failed with code {rc}")


_PATCH_PACK = struct.Struct("<Q16s16s")
_DUMP_HDR = struct.Struct("<4sIIHBBQQI")
_DUMP_KERNEL = struct.Struct("<IBBBBi7Q")
_NVINFO_HDR = struct.Struct("<4sII")
_NVINFO_REC = struct.Struct("<BBH")
_BRX_REC = struct.Struct("<Bq")


def patch_words(cubin: bytes, kernel: str, patches: list[tuple[int, bytes, bytes]]) -> Any:
    """Patch 16-byte words in ``.text.<kernel>`` of an ELF64 cubin in memory
    (cudaparsers/ffi/src/cubin_ops.rs). ``patches`` holds ``(byte_offset, expected16, replacement16)``.
    Returns patched ``bytes``, or REFUSED / OUTSIDE."""
    lib = library()
    cubin_b = bytes(cubin)
    kernel_b = str(kernel).encode("utf-8")
    packed = b"".join(_PATCH_PACK.pack(addr, bytes(exp), bytes(rep)) for addr, exp, rep in patches)
    return lib.call(lib.dll.cp_patch_words, cubin_b, len(cubin_b), kernel_b, len(kernel_b),
                    packed, len(packed))


def set_regcount_mem(cubin: bytes, regcount: int, kernel: Optional[str] = None) -> Any:
    """Update ``EIATTR_REGCOUNT`` and ``.text.<kernel>`` ``sh_info`` regcount in memory
    (cudaparsers/ffi/src/cubin_ops.rs). Returns updated ``bytes``, or REFUSED / OUTSIDE."""
    lib = library()
    if isinstance(regcount, bool) or not isinstance(regcount, int) or not 1 <= regcount <= 255:
        return REFUSED
    cubin_b = bytes(cubin)
    has_kernel = 1 if kernel is not None else 0
    kernel_b = b"" if kernel is None else str(kernel).encode("utf-8")
    return lib.call(lib.dll.cp_set_regcount_mem, cubin_b, len(cubin_b), kernel_b, len(kernel_b),
                    has_kernel, regcount)


def nvinfo_parse(info: bytes) -> Any:
    """Strict parse of one ``.nv.info*`` section body into ``[(fmt, attr, payload_bytes)]``,
    or REFUSED / OUTSIDE."""
    lib = library()
    info_b = bytes(info)
    return converted(lib.call(lib.dll.cp_nvinfo_parse, info_b, len(info_b)), _read_cpni)


def _read_cpni(buf: bytes) -> List[Tuple[int, int, bytes]]:
    mv = memoryview(buf)
    magic, version, n = _NVINFO_HDR.unpack_from(mv, 0)
    if magic != b"CPNI" or version != 1:
        raise NativeLibraryError(f"cudaparsers_ffi nvinfo_parse wrote {magic!r} v{version}, not CPNI v1")
    pos = _NVINFO_HDR.size
    out = []
    for _ in range(n):
        fmt, attr, size = _NVINFO_REC.unpack_from(mv, pos)
        pos += _NVINFO_REC.size
        out.append((fmt, attr, bytes(mv[pos:pos + size])))
        pos += size
    return out


def brx_imm(word: bytes, sm: int) -> Any:
    """Decode one 16-byte BRX/BRXU word's signed byte displacement on ``sm``, or None."""
    lib = library()
    w = bytes(word)
    if len(w) != 16 or isinstance(sm, bool) or not isinstance(sm, int) or sm < 0:
        return None
    got = lib.call(lib.dll.cp_brx_imm, w, 16, sm)
    if got is OUTSIDE or got is REFUSED:
        return got
    valid, val = _BRX_REC.unpack_from(got, 0)
    return val if valid else None


def brx_imm_batch(words: bytes, sm: int) -> Any:
    """Decode ``N * 16`` instruction bytes into ``[Optional[int]]``."""
    lib = library()
    buf = bytes(words)
    if len(buf) % 16 != 0 or isinstance(sm, bool) or not isinstance(sm, int) or sm < 0:
        return REFUSED
    return converted(lib.call(lib.dll.cp_brx_imm, buf, len(buf), sm),
                     lambda got: [val if valid else None for valid, val in _BRX_REC.iter_unpack(got)])


def dump_cubin_mem(cubin: bytes) -> Any:
    """In-memory ELF64 cubin inspection (``sm``, ``e_type``, ``global_nvinfo``, ``kernels``),
    or REFUSED / OUTSIDE (for fatbins or host binaries)."""
    lib = library()
    cubin_b = bytes(cubin)
    got = lib.call(lib.dll.cp_dump_cubin_mem, cubin_b, len(cubin_b))
    return converted(got, lambda buf: _read_cpdc(buf, cubin_b))


def _read_cpdc(buf: bytes, cubin_b: bytes) -> dict:
    mv = memoryview(buf)
    magic, version, sm, e_type, has_gi, _pad, gi_off, gi_size, n_kernels = _DUMP_HDR.unpack_from(mv, 0)
    if magic != b"CPDC" or version != 1:
        raise NativeLibraryError(f"cudaparsers_ffi dump_cubin_mem wrote {magic!r} v{version}, not CPDC v1")
    pos = _DUMP_HDR.size
    kernels = []
    for _ in range(n_kernels):
        name_len, = struct.unpack_from("<I", mv, pos)
        pos += 4
        name = bytes(mv[pos:pos + name_len]).decode("utf-8", "surrogateescape")
        pos += name_len
        (sym_idx, is_entry, sh_info_reg, has_info, has_c2, eiattr_reg,
         t_off, t_size, i_off, i_size, c2_off, c2_size, c2_align) = _DUMP_KERNEL.unpack_from(mv, pos)
        pos += _DUMP_KERNEL.size
        kernels.append({
            "name": name,
            "sym_index": sym_idx,
            "is_entry": bool(is_entry),
            "sh_info_regcount": sh_info_reg,
            "regcount": None if eiattr_reg < 0 else eiattr_reg,
            "text_off": t_off,
            "text_size": t_size,
            "text": cubin_b[t_off:t_off + t_size],
            "nvinfo": cubin_b[i_off:i_off + i_size] if has_info else None,
            "const2": cubin_b[c2_off:c2_off + c2_size] if has_c2 else None,
            "const2_align": c2_align if has_c2 else None,
        })
    return {
        "sm": sm,
        "e_type": e_type,
        "global_nvinfo": cubin_b[gi_off:gi_off + gi_size] if has_gi else None,
        "kernels": kernels,
    }
