"""The ctypes bridge to libtracedec (``studio/kernelscope/native/tracedec``), sasstrace's native ring
decoder and guard scan, and the switch between it and the Python twins.

``SASSTRACE_NATIVE`` picks the path for ``decode.decode_buffer`` and ``decode.zero_guard``:

- ``1``, the default (also when unset or empty): libtracedec. A missing or stale library raises
  LibraryError at the native call, naming ``make tracedec-native``; Python never runs in its place.
- ``0``: the Python twins (LEGACY).
- ``shadow``: both, returning the native result; a difference is logged as a warning, which Python's
  last-resort handler prints on stderr when the process set up no logging of its own.
- ``shadow-strict``: both, returning the native result; a difference raises.

Both shadow modes need the library, as ``1`` does. Any other value refuses (ValueError).
``SASSTRACE_NATIVE_LIB`` names the library to open instead of the build tree's, opened at exactly that path
made absolute, never through the dynamic loader's search.

A library loads only when three things match this checkout: its ABI version, its source hash (abi.rs
``SRC_HASH``, FNV-1a over the crate's ``src/*.rs``), and its port stamp (the crate's ``REF_SHA``, the sha256
of the Python twins' syntax trees, ``PORTED``). So a library built from other sources, one whose sources are
not here to check, and one ported from other Python twins are refused. After changing a twin, port the
change to the crate, run ``python -m lineinfo_split.sasstrace._native --write`` (from studio/kernelscope/src)
to stamp it, and rebuild.

A library that loaded and passed every check stays in use for the life of the process, as cfgwalk's and
stallwalk's do: deploys restart their processes, so no call checks it again. A missing library, or one
dlopen could not load, is tried again at the next call, so building it fixes a running process. One that
loaded and was then refused stays mapped (CPython never unloads a CDLL, and dlopen hands back the mapped file
for the same path), so after ``make tracedec-native`` restart the process.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import logging
import os
import struct
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Set, TypeVar

from .model import KEEP_FIRST

ABI_VERSION = 6
PACKED_RECORD_BYTES = 156

MODES = ("0", "1", "shadow", "shadow-strict")

# abi.rs: a guard scan's and a decode's return codes
GUARD_OK = 0
ERR_OK = 0
# a read main makes past the buffer (a status record at a negative offset, or a vector slot of a ustgr
# layout's last ring): decode_rings repeats it, so struct raises main's own error
ERR_SHORT_BUF = 1
# Only a bug reaches these through decode.decode_buffer: ERR_INTERNAL_PANIC for a panic in the crate, and
# ERR_BAD_ARGS for a null pointer ctypes never passes, a zero slot size, or a keep "first" layout whose rings
# hold no slot, which decode.py hands to main's code instead.
ERR_INTERNAL = (9, 10)
# an offset main computes leaves an int64: decode_rings returns None, and decode.py runs main's code
ERR_OFFSET_RANGE = 11
STATUS_NOTE_BAD_TAG = 1

_LIB_NAME = "libtracedec.dylib" if sys.platform == "darwin" else "libtracedec.so"
_SRC_FILES = (
    "lib.rs", "abi.rs", "guard.rs", "sasstrace.rs",
    "sassflow.rs", "bank_timing.rs", "ktime.rs", "sassdiff.rs", "page_fmt.rs",
)   # abi.rs SRC_HASH's order

#: The Python twins libtracedec ports, by file in this package: the top-level functions and constants, and
#: ``Class.method`` for a method (sasstrace.rs computes ``Layout.slots`` itself), whose syntax trees the
#: crate's REF_SHA stamps. A change to one refuses the library until it is ported and stamped.
PORTED = {
    "decode.py": ("_ZERO_VECTOR_SLOT", "_VECTOR_WORDS", "_mapped", "_slot_vector", "_slot_ustgr",
                  "_decode_rings_py", "_zero_guard_py"),
    "model.py": ("STATUS_MAGIC", "LANES", "LANE_BYTES", "SLOT_BYTES", "META_OFF_USTGR", "ID_ROW_BITS",
                 "ID_REG_SHIFT", "ID_KIND_SHIFT", "ROWS_MAX", "unpack_id", "Layout.slots"),
}

# a mismatch in plain shadow mode is a warning: the process's own logging shows it, else Python's
# last-resort handler prints it on stderr
_LOG = logging.getLogger("kernelscope.sasstrace.native")


def _fresh_lock():
    lock = threading.Lock()
    try:
        from rsi_core import forksafe
    except ImportError:
        return lock
    return forksafe.fresh(lock)


_LOAD_LOCK = _fresh_lock()
_LIBS: Dict[str, ctypes.CDLL] = {}      # the libraries that loaded, by absolute path
_MAPPED: Set[str] = set()               # every path a CDLL opened, refused ones too, which stay mapped


def mode() -> str:
    """``SASSTRACE_NATIVE`` as one of MODES: unset or empty is "1", anything else unknown refuses."""
    raw = os.environ.get("SASSTRACE_NATIVE")
    v = (raw or "").strip().lower()
    if not v:
        return "1"
    if v not in MODES:
        raise ValueError(f"SASSTRACE_NATIVE={raw!r} is not one of {', '.join(MODES)} (unset means 1)")
    return v


class LibraryError(RuntimeError):
    """libtracedec is missing, stale or does not load: raised at the native call, never a quiet
    fallback to Python."""


class Refusal(Exception):
    """A decode refusal as libtracedec reports it: abi.rs's code and its numbers, which
    decode._decode_refusal words the way the Python decoder does."""

    def __init__(self, code: int, numbers: dict):
        super().__init__(code)
        self.code, self.numbers = code, numbers


T = TypeVar("T")


def run(op: str, python: Callable[[], T], native: Callable[[], T],
        differ: Callable[[T, T], Optional[str]]) -> T:
    """``op`` the way SASSTRACE_NATIVE says (the module docstring). ``native`` raises LibraryError when the
    library cannot run; ``differ(python's result, native's)`` names their first difference, or None."""
    m = mode()
    if m == "0":
        return python()                 # LEGACY: the switch's Python side
    if m == "1":
        return native()
    # LEGACY: the shadow modes compare the native path with its Python twin
    py, nat = _Outcome.of(python), _Outcome.of(native)
    why = py.differs(nat, differ)
    if why is not None:
        if m == "shadow-strict":
            raise AssertionError(f"SASSTRACE_NATIVE=shadow-strict: {op}: the native result differs "
                                 f"from Python's: {why}")
        _LOG.warning("sasstrace shadow: %s: the native result differs from Python's: %s", op, why)
    return nat.result()


class _Outcome:
    """What one side of a shadow run gave: a value, or the exception it raised."""

    def __init__(self, value=None, error: Optional[BaseException] = None):
        self.value, self.error = value, error

    @classmethod
    def of(cls, fn) -> "_Outcome":
        try:
            return cls(value=fn())
        except LibraryError:
            raise
        except Exception as e:  # noqa: BLE001 -- compared with the other side's, then raised again
            return cls(error=e)

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value

    def differs(self, other: "_Outcome", differ) -> Optional[str]:
        a, b = self.error, other.error
        if a is None and b is None:
            return differ(self.value, other.value)
        if a is None or b is None:
            return f"Python {'raised ' + repr(a) if a else 'returned'}, native {'raised ' + repr(b) if b else 'returned'}"
        if (type(a), str(a), getattr(a, "code", None), getattr(a, "detail", None)) != \
                (type(b), str(b), getattr(b, "code", None), getattr(b, "detail", None)):
            return f"Python raised {a!r} (detail {getattr(a, 'detail', None)!r}), native {b!r} " \
                   f"(detail {getattr(b, 'detail', None)!r})"
        return None


# ---- the port stamp ----------------------------------------------------------------------------------

def _canon(node) -> str:
    """A syntax tree as text: each node's class name and its fields, without positions, None values, empty
    lists and a function's docstring, so a comment, docstring or line wrapping keeps the stamp and a code
    edit changes it (sass-isa/tools/stall/native_lib.py _canon, which this package cannot import)."""
    if isinstance(node, list):
        return "[%s]" % ",".join(_canon(x) for x in node)
    if not isinstance(node, ast.AST):
        return repr(node)
    out = []
    for k in node._fields:
        v = getattr(node, k, None)
        if k == "body" and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and v \
                and isinstance(v[0], ast.Expr) and isinstance(v[0].value, ast.Constant) \
                and isinstance(v[0].value.value, str):
            v = v[1:]
        if v is None or (isinstance(v, list) and not v):
            continue
        out.append("%s=%s" % (k, _canon(v)))
    return "%s(%s)" % (type(node).__name__, ",".join(out))


def py_stamp() -> str:
    """The port stamp of this checkout's Python twins: the sha256 of PORTED's syntax trees, read from the
    source files (so a test's monkeypatch changes nothing). Raises KeyError naming a PORTED name the file
    no longer defines at its top level."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for file, names in PORTED.items():
        tree = ast.parse((here / file).read_bytes())
        defs = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                defs[node.name] = node
            elif isinstance(node, ast.ClassDef):
                for m in node.body:
                    if isinstance(m, ast.FunctionDef):
                        defs[f"{node.name}.{m.name}"] = m
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    if isinstance(t, ast.Name):
                        defs[t.id] = node
        for name in names:
            if name not in defs:
                raise KeyError(f"{file} defines no top-level {name}, which _native.PORTED names")
            h.update(f"{file}:{name}\0{_canon(defs[name])}\0".encode())
    return h.hexdigest()


# ---- the library -------------------------------------------------------------------------------------

def _default_crate_dir() -> Path:
    # .../studio/kernelscope/src/lineinfo_split/sasstrace/_native.py -> .../studio/kernelscope
    return Path(__file__).resolve().parents[3] / "native" / "tracedec"


def _src_hash(src_dir: Path) -> Optional[int]:
    """abi.rs SRC_HASH of the crate sources in ``src_dir``, or None when one is missing."""
    h, prime, mask = 0xCBF29CE484222325, 0x100000001B3, 0xFFFFFFFFFFFFFFFF
    for k, name in enumerate(_SRC_FILES):
        p = src_dir / name
        if not p.is_file():
            return None
        for b in p.read_bytes():
            h = ((h ^ b) * prime) & mask
        if k < len(_SRC_FILES) - 1:
            h = ((h ^ 0xFF) * prime) & mask
    return h


def library() -> ctypes.CDLL:
    """The loaded libtracedec, or LibraryError naming why it cannot run and what fixes it. A failed load
    is not kept: the next call tries again, which helps only a library that was never mapped (the module
    docstring)."""
    override = os.environ.get("SASSTRACE_NATIVE_LIB") or ""
    path = os.path.abspath(override) if override else \
        str(_default_crate_dir() / "target" / "release" / _LIB_NAME)
    with _LOAD_LOCK:
        lib = _LIBS.get(path)
        if lib is None:
            lib, why = _load(path)
            if lib is not None:
                _LIBS[path] = lib
    if lib is not None:
        return lib
    # a library that loaded and was refused stays mapped, and dlopen of the same path hands it back
    restart = " and then restart the process" if path in _MAPPED else ""
    if override:
        raise LibraryError(f"SASSTRACE_NATIVE_LIB={override!r} refused: {why}" +
                           (f"; replace it{restart}" if restart else ""))
    raise LibraryError(f"libtracedec is missing or stale: run `make tracedec-native`{restart}, or set "
                       f"SASSTRACE_NATIVE=0 for the legacy Python path ({why})")


def _load(path: str):
    """(the library at the absolute ``path``, None), or (None, why it cannot run)."""
    if not os.path.isfile(path):
        return None, f"no libtracedec at {path}"
    src = _default_crate_dir() / "src"
    try:
        want = _src_hash(src)
    except OSError as e:
        return None, f"the crate sources in {src} cannot be read, so {path} cannot be checked against them ({e})"
    if want is None:
        return None, (f"the crate sources in {src} are missing, so {path} cannot be checked against "
                      "the sources it was built from")
    try:
        lib = ctypes.CDLL(path)
        _MAPPED.add(path)
        _configure(lib)
        abi, got = int(lib.tracedec_abi()), int(lib.tracedec_src_hash())
        stamp = ctypes.create_string_buffer(65)
        lib.tracedec_ref_sha(stamp)
    except (OSError, AttributeError) as e:
        return None, f"{path} does not load ({e})"
    if abi != ABI_VERSION:
        return None, f"{path} has ABI {abi}, this module {ABI_VERSION}"
    if got != want:
        return None, f"{path} was built from other sources (hash {got:#x}, the sources here {want:#x})"
    try:
        here = py_stamp()
    except (OSError, SyntaxError, KeyError) as e:
        return None, f"the Python twins cannot be stamped, so {path} cannot be checked against them ({e})"
    ported = stamp.value.decode()
    if ported != here:
        return None, (f"{path} was ported from other Python twins (REF_SHA {ported[:12]}, the twins here "
                      f"{here[:12]}): port the change to the crate, then run "
                      "`python -m lineinfo_split.sasstrace._native --write` and rebuild")
    return lib, None


class CGuardResult(ctypes.Structure):
    _fields_ = [
        ("intact", ctypes.c_uint32),
        ("short_word", ctypes.c_uint32),
        ("diff_bytes", ctypes.c_uint64),
        ("first", ctypes.c_uint64),
        ("last", ctypes.c_uint64),
        ("n_words", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32),
        ("word_offs", ctypes.c_uint64 * 8),
        ("word_vals", ctypes.c_uint32 * 8),
    ]


class CPackedRecord(ctypes.Structure):
    _fields_ = [
        ("seq", ctypes.c_uint32),
        ("row", ctypes.c_uint32),
        ("reg", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("mask", ctypes.c_uint32),
        ("stored", ctypes.c_uint32),
        ("slot", ctypes.c_uint32),
        ("lanes", ctypes.c_uint32 * 32),
    ]


class CWarpMeta(ctypes.Structure):
    _fields_ = [
        ("ring_idx", ctypes.c_uint32),
        ("seen", ctypes.c_uint32),
        ("status_note", ctypes.c_uint32),
        ("bad_tag", ctypes.c_uint32),
        ("ring_off", ctypes.c_int64),
        ("rec_offset", ctypes.c_uint64),
        ("rec_count", ctypes.c_uint64),
        ("total", ctypes.c_uint64),
        ("lost", ctypes.c_uint64),
        ("missing_offset", ctypes.c_uint64),
        ("missing_count", ctypes.c_uint64),
        ("near_limit", ctypes.c_uint32),
        ("has_tail", ctypes.c_uint32),
        ("tail", CPackedRecord),
    ]


class CDecodeError(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint32),
        ("warp_i", ctypes.c_uint32),
        ("slot", ctypes.c_uint32),
        ("seq", ctypes.c_uint32),
        ("u64_a", ctypes.c_uint64),
        ("u64_b", ctypes.c_uint64),
        ("i64_a", ctypes.c_int64),
        ("i64_b", ctypes.c_int64),
        ("n_list_a", ctypes.c_uint32),
        ("n_list_b", ctypes.c_uint32),
        ("list_a", ctypes.c_uint32 * 6),
        ("list_b", ctypes.c_uint32 * 6),
    ]


class CDecodeSummary(ctypes.Structure):
    _fields_ = [
        ("err", CDecodeError),
        ("warps_ptr", ctypes.POINTER(CWarpMeta)),
        ("warps_len", ctypes.c_size_t),
        ("records_ptr", ctypes.POINTER(CPackedRecord)),
        ("records_len", ctypes.c_size_t),
        ("missing_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("missing_len", ctypes.c_size_t),
    ]


def _configure(lib: ctypes.CDLL) -> None:
    lib.tracedec_abi.argtypes = ()
    lib.tracedec_abi.restype = ctypes.c_uint32
    lib.tracedec_src_hash.argtypes = ()
    lib.tracedec_src_hash.restype = ctypes.c_uint64
    lib.tracedec_ref_sha.argtypes = (ctypes.c_char_p,)
    lib.tracedec_ref_sha.restype = None
    lib.tracedec_zero_guard.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
                                        ctypes.POINTER(CGuardResult))
    lib.tracedec_zero_guard.restype = ctypes.c_int
    lib.tracedec_sasstrace_decode.argtypes = (
        ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
    lib.tracedec_sasstrace_decode.restype = None
    lib.tracedec_sasstrace_summary.argtypes = (ctypes.c_void_p,)
    lib.tracedec_sasstrace_summary.restype = ctypes.POINTER(CDecodeSummary)
    lib.tracedec_sasstrace_free.argtypes = (ctypes.POINTER(ctypes.c_void_p),)
    lib.tracedec_sasstrace_free.restype = None


# ---- the two entry points: plain bytes in, plain values out ------------------------------------------

def _exact(buf: bytes) -> bytes:
    """``buf``, which must be an exact ``bytes``: ctypes hands the library its storage, and the library reads
    as many bytes as ``len`` says, which a subclass can say anything for (decode._snapshot makes one)."""
    if type(buf) is not bytes:
        raise TypeError(f"libtracedec reads an exact bytes, not {type(buf).__name__}")
    return buf


def zero_guard(zone: bytes, fill: bytes) -> Optional[dict]:
    """tracedec_zero_guard: ``{bytes, first, last, words}`` of the bytes of ``zone`` that differ from
    ``fill`` repeated, or None when it is intact (decode.zero_guard's contract)."""
    lib = library()
    zone, fill = _exact(zone), _exact(fill)
    out = CGuardResult()
    rc = lib.tracedec_zero_guard(zone, len(zone), fill, len(fill), ctypes.byref(out))
    if rc != GUARD_OK:
        raise RuntimeError(f"libtracedec: the guard scan failed internally (rc {rc})")
    if out.short_word:
        # main's scan reads the guard's last, short word whole, so struct raises its error there
        struct.unpack_from("<I", zone, len(zone) & ~3)
        raise RuntimeError("libtracedec: the guard scan named a short word the guard does not have")
    if out.intact:
        return None
    return {"bytes": int(out.diff_bytes), "first": int(out.first), "last": int(out.last),
            "words": [[int(out.word_offs[i]), int(out.word_vals[i])] for i in range(int(out.n_words))]}


#: per refusal code (abi.rs ERR_*), the DecodeError fields sasstrace.rs puts decode._decode_refusal's
#: numbers ``a`` and ``b`` in
_REFUSAL_FIELDS = {2: ("u64_a", None), 3: ("i64_a", None), 4: ("u64_a", "i64_a"), 5: ("u64_a", None),
                   8: ("u64_a", "u64_b")}


class Ring(NamedTuple):
    """One traced ring as tracedec_sasstrace_decode reads it."""
    ring: int
    seen: bool
    bad_tag: Optional[int]          # an unseen ring's status tag, when its record is not all zero
    ring_off: int
    records: bytes                  # PACKED_RECORD_BYTES a record, abi.rs PackedRecord
    total: int
    lost: int
    missing: List[int]
    near_limit: bool
    tail: Optional[bytes]           # one packed record


class _Handle:
    """A decode's handle, which tracedec_sasstrace_decode writes into ``ptr`` (memory Python owns before the
    call, so an exception right after the call's return still finds it). ``free`` releases it once: eagerly
    from decode_rings's `finally`, or from ``__del__`` when an exception (a trace function's, or Ctrl-C) leaves
    that `finally` before it frees, once the frame is released. tracedec_sasstrace_free nulls ``ptr`` and
    frees in one call, so no Python runs between the two: an interrupted ``free`` leaves either the handle,
    which ``__del__`` frees, or null. ``ref``, the address of ``ptr``, is bound here, so ``__del__`` looks up
    no module global, which may already be gone at interpreter shutdown."""

    def __init__(self, lib: ctypes.CDLL):
        self.lib, self.ptr = lib, ctypes.c_void_p()
        self.ref = ctypes.byref(self.ptr)

    def free(self) -> None:
        self.lib.tracedec_sasstrace_free(self.ref)

    __del__ = free


_I64_MIN, _I64_END = -(1 << 63), 1 << 63


def _fits_c_ints(layout, traced: list) -> bool:
    """Whether every integer decode_rings passes is an int that fits its C type. ctypes would otherwise wrap
    one without a word (a status stride of -2**64 became 0), or raise ArgumentError for
    another type, such as a float main computes with. Traced ring indices count up from 0."""
    u64s = (layout.ring_bytes, layout.slot_bytes)
    i64s = (layout.status_off, layout.status_bytes, layout.rings_off_min)
    return (all(type(v) is int and 0 <= v < 1 << 64 for v in u64s)
            and all(type(v) is int and _I64_MIN <= v < _I64_END for v in i64s)
            and (not traced or (type(traced[-1]) is int and traced[-1] < 1 << 32)))


def decode_rings(raw: bytes, layout, profile_is_vector: bool, partial: bool) -> Optional[List[Ring]]:
    """tracedec_sasstrace_decode over ``layout.traced_rings`` (a keep "first" layout's rings must hold a
    slot). Raises Refusal for a buffer the decoder refuses, main's struct.error for a read main makes past the
    buffer, and RuntimeError when the decode fails internally.

    Returns None, LEGACY, for a layout whose integers leave an int64 (absurd for a real capture): one
    that is not an int or does not fit its C type, or an offset that libtracedec finds leaves an int64
    (ERR_OFFSET_RANGE).
    Main's integers are unbounded, so decode.py runs main's code for that decode;
    removing the twin must turn this into a documented refusal."""
    lib = library()
    raw = _exact(raw)
    traced = layout.traced_rings
    if not _fits_c_ints(layout, traced):
        return None
    traced_arr = (ctypes.c_uint32 * max(1, len(traced)))(*traced)
    handle = _Handle(lib)
    try:
        lib.tracedec_sasstrace_decode(
            raw, len(raw), traced_arr, len(traced), layout.ring_bytes, layout.slot_bytes, layout.status_off,
            layout.status_bytes, layout.rings_off_min, 0 if profile_is_vector else 1,
            1 if layout.keep == KEEP_FIRST else 0, 1 if partial else 0, handle.ref)
        if not handle.ptr:
            raise RuntimeError("libtracedec: the decode returned no handle")
        s = lib.tracedec_sasstrace_summary(handle.ptr).contents
        e = s.err
        if e.code == ERR_OFFSET_RANGE:
            return None
        if e.code == ERR_SHORT_BUF:
            # main's read at that offset, of as many bytes, raises struct's own error
            struct.unpack_from(f"<{int(e.u64_a) // 4}I", raw, int(e.i64_a))
        if e.code in ERR_INTERNAL or e.code == ERR_SHORT_BUF:
            raise RuntimeError(f"libtracedec: the decode failed internally (code {e.code})")
        if e.code != ERR_OK:
            fa, fb = _REFUSAL_FIELDS.get(int(e.code), (None, None))
            raise Refusal(int(e.code), {
                "warp": int(e.warp_i), "slot": int(e.slot), "seq": int(e.seq),
                "a": int(getattr(e, fa)) if fa else 0, "b": int(getattr(e, fb)) if fb else 0,
                "list_a": list(e.list_a[:e.n_list_a]), "list_b": list(e.list_b[:e.n_list_b])})
        base = ctypes.addressof(s.records_ptr.contents) if s.records_len else 0
        rings = []
        for k in range(s.warps_len):
            w = s.warps_ptr[k]
            n = int(w.rec_count)
            rings.append(Ring(
                ring=int(w.ring_idx), seen=bool(w.seen),
                bad_tag=int(w.bad_tag) if w.status_note == STATUS_NOTE_BAD_TAG else None,
                ring_off=int(w.ring_off),
                records=ctypes.string_at(base + int(w.rec_offset) * PACKED_RECORD_BYTES,
                                         n * PACKED_RECORD_BYTES) if n else b"",
                total=int(w.total), lost=int(w.lost),
                missing=s.missing_ptr[w.missing_offset:w.missing_offset + w.missing_count]
                if w.missing_count else [],
                near_limit=bool(w.near_limit),
                tail=bytes(w.tail) if w.has_tail else None))
        return rings
    finally:
        handle.free()


if __name__ == "__main__":
    # python -m lineinfo_split.sasstrace._native [--write]: print the Python twins' port stamp, or write it
    # to the crate's REF_SHA once the change is ported
    stamp = py_stamp()
    ref = _default_crate_dir() / "REF_SHA"
    if sys.argv[1:] == ["--write"]:
        ref.write_text(stamp + "\n")
        print(f"wrote {stamp} to {ref}; rebuild with `make tracedec-native`")
    else:
        stamped = ref.read_text().strip() if ref.is_file() else "none"
        print(f"the Python twins: {stamp}\n{ref}: {stamped}" + ("" if stamped == stamp else
              "\nthey differ: port the change to the crate, then run this with --write and rebuild"))
