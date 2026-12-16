"""The loader and wire format of libidwalk (core/native/idwalk, built by ``make idwalk-native``), the
native tree walk and file hashing of rsi_core.identity. Other units use its public names through
rsi_core.idwalk (docs/PUBLIC_API.md).

The library is the only path: with RSI_IDWALK_NATIVE unset or 1, a library that is missing, cannot be
loaded, has another ABI or was built from other sources than those on disk raises :class:`Unusable` at
the first walk or hash, naming the command that fixes it. Python walks only with RSI_IDWALK_NATIVE=0,
the legacy path. ``RSI_IDWALK_LIB`` names another library.

Nothing here runs at import: ctypes is imported, and the library loaded and checked, only when a walk
first asks for it (core/AGENTS.md).
"""
from __future__ import annotations

import os
import struct
import sys
import threading
from typing import List, Optional, Sequence

from . import forksafe

ABI_VERSION = 5
#: the crate's sources, in core/native/idwalk/src/abi.rs SOURCES order
SOURCES = ("lib.rs", "abi.rs", "sha256.rs", "walk.rs")
# LEGACY: the switch and its modes go with the Python walk. '1' (unset or empty) is the
# library, which must load; '0' is Python's walk; the shadow modes run both, compare every field and
# answer with Python's, shadow-strict raising on a difference.
MODES = ("0", "1", "shadow", "shadow-strict")
FIX = "run `make idwalk-native`, or set RSI_IDWALK_NATIVE=0 for the legacy Python walk"
# a library this process opened stays loaded (ctypes cannot unload one), so a rebuild reaches it only
# in a new process
FIX_LOADED = ("run `make idwalk-native` and then restart this process, which keeps the library it "
              "loaded, or set RSI_IDWALK_NATIVE=0 for the legacy Python walk")

ANSWER, RAISED, RECURSED = 0, 1, 2
KIND_REG, KIND_OTHER, KIND_LINK, KIND_SAME = 0, 1, 2, 3
HASH_OK, HASH_ERRNO, HASH_ERRNO_BARE, HASH_NOT_REGULAR, HASH_CHANGING = 0, 1, 2, 3, 4

_COUNT = struct.Struct("<I")
_WALK_HEAD = struct.Struct("<BIqq")     # ANSWER, entries, newest ctime (seconds, nanoseconds)
_SIG = struct.Struct("<QQQqqqq")        # dev, ino, size, mtime and ctime (seconds, nanoseconds)
_ERRNO = struct.Struct("<i")
_RAISED = struct.Struct("<BiI")         # RAISED, errno, length of the file name it names

_LOCK = forksafe.fresh(threading.Lock())
_LOADED: dict = {}      # stats of the library and the sources -> the library, or why it is unusable
_OPENED: dict = {}      # path -> the library this process opened there, loaded for the process's life


class Unusable(RuntimeError):
    """libidwalk is missing, stale or failed a call, so rsi_core.identity cannot walk or hash."""


# ShadowMismatch texts since the last take_mismatches(); a forked child starts with none
_MISMATCHES: List[str] = forksafe.fresh([])
_MISMATCHES_MAX = 20
_MISMATCH_TEXT_MAX = 2000
_MISMATCH_LOCK = forksafe.fresh(threading.Lock())


class ShadowMismatch(BaseException):
    """RSI_IDWALK_NATIVE=shadow-strict found the native and Python answers differ. It is a
    BaseException, as KeyboardInterrupt is, because a difference is a test-mode parity failure and
    never a result: no ``except Exception`` on the many identity and verdict paths can turn it into
    an ordinary failure, and pytest still reports it as one.

    Each one also records its text where it is made (take_mismatches: the first 20, each cut to
    _MISMATCH_TEXT_MAX characters, since a one-side-raised difference holds both whole answers), so the
    test suites' autouse fixtures fail a test whose mismatch a thread ended with, a Future stored or
    any handler converted (mismatches_said). Documented limits: a mismatch made in another process (a
    workflow_pool worker, a server a test starts) records in that process only, and reaches the test
    as whatever that process reports (a workflow_pool WorkerError names ShadowMismatch); and one made
    on a thread an earlier test started fails the test running when it is made, or the run when it
    comes after the last test. The record fails the test or run in a plain serial pytest run only: a late
    mismatch under xdist, one in a test an xfail marker covers, and one made after the record's own
    pytest_sessionfinish hook drained it (in a later sessionfinish hook, or a hook-wrapper's cleanup)
    are not caught. LEGACY: it goes with the modes."""

    def __init__(self, *args):
        super().__init__(*args)
        text = str(self)
        if len(text) > _MISMATCH_TEXT_MAX:
            text = text[:_MISMATCH_TEXT_MAX] + "..."
        with _MISMATCH_LOCK:
            if len(_MISMATCHES) < _MISMATCHES_MAX:
                _MISMATCHES.append(text)


def take_mismatches() -> List[str]:
    """The texts of the ShadowMismatch made in this process since the last call (the first 20), and
    forget them."""
    with _MISMATCH_LOCK:
        got = list(_MISMATCHES)
        _MISMATCHES.clear()
    return got


def mismatches_said(session=None) -> Optional[str]:
    """For the test suites' conftests, which read this module through sys.modules and import nothing:
    take_mismatches() as one message, or None when there are none. A conftest's autouse fixture fails
    its test with it. Given a pytest session (from pytest_sessionfinish), it also prints the message
    and sets an exit status of 0 or 5 (no tests collected, which a tier runner reads as an emptied leg)
    to 1, so a difference made after the last test still fails the run. LEGACY."""
    lost = take_mismatches()
    if not lost:
        return None
    said = "RSI_IDWALK_NATIVE=shadow-strict differences %s: %s" % (
        "after the last test" if session is not None else
        "during this test, possibly on a thread an earlier test started", " | ".join(lost))
    if session is not None:
        try:
            print("\n" + said, file=sys.stderr, flush=True)
        except Exception:      # the exit status still says it
            pass
        if session.exitstatus in (0, 5):      # 5, no tests collected, must not read as an empty leg
            session.exitstatus = 1
    return said


class TooDeep(Exception):
    """A walk met a chain of more than 32 links nested one inside another, which the library leaves
    to Python (rsi_core.identity walks such a tree with its Python twin). LEGACY: without the
    Python twin this becomes a documented refusal."""


def mode() -> str:
    """RSI_IDWALK_NATIVE (MODES); an unknown value raises rather than quietly meaning one of them.
    LEGACY."""
    value = (os.environ.get("RSI_IDWALK_NATIVE") or "").strip()
    if not value:
        return "1"
    if value not in MODES:
        raise ValueError("RSI_IDWALK_NATIVE=%r: expected one of %s" % (value, ", ".join(MODES)))
    return value


def crate_dir() -> str:
    """core/native/idwalk, found from this file's realpath, so an import of rsi_core through one of
    the repo's links to it (sass-isa/tools/rsi_core and others) finds it too."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "native", "idwalk")


def default_path(crate: Optional[str] = None) -> str:
    """The library ``make idwalk-native`` builds in ``crate`` (crate_dir())."""
    return os.path.join(crate or crate_dir(), "target", "release",
                        "libidwalk.dylib" if sys.platform == "darwin" else "libidwalk.so")


def _stat(path: str):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def library():
    """The library (RSI_IDWALK_LIB, else default_path()), checked once for each stat of its file and
    of the crate's sources (five stats a call), so sources edited since the last check are checked
    again. Raises Unusable when it is missing, cannot be loaded, has another ABI or was built from
    other sources, or when the file system encoding is neither UTF-8 nor ASCII. A library this process
    opened stays loaded for its life, so once one fails a check after opening, only a new process can
    use a rebuilt one (FIX_LOADED); a missing one is looked for again at the next call. The library
    this process opened is checked even while its file is missing (a rebuild replacing it)."""
    enc, errors = sys.getfilesystemencoding(), sys.getfilesystemencodeerrors()
    if enc not in ("utf-8", "ascii") or errors != "surrogateescape":
        raise Unusable("libidwalk takes paths as UTF-8 or ASCII with surrogateescape, and the file "
                       "system encoding is %s/%s: set RSI_IDWALK_NATIVE=0 for the legacy Python walk"
                       % (enc, errors))
    crate = crate_dir()
    override = (os.environ.get("RSI_IDWALK_LIB") or "").strip()
    path = override or default_path(crate)
    key = (path, _stat(path)) + tuple(_stat(os.path.join(crate, "src", n)) for n in SOURCES)
    with _LOCK:
        got = _LOADED.get(key)
        if got is None:
            got = _load(path) if key[1] is not None or path in _OPENED else "there is no %s" % path
            _LOADED[key] = got
        opened = path in _OPENED
    if isinstance(got, str):
        raise Unusable("libidwalk is missing or stale: %s (%s%s)"
                       % (FIX_LOADED if opened else FIX,
                          "RSI_IDWALK_LIB=%r: " % override if override else "", got))
    return got


def clear_cache() -> None:
    """Forget the checks made so far (tests). The libraries opened stay loaded."""
    with _LOCK:
        _LOADED.clear()


def _load(path: str):
    """The library at ``path``, bound and checked against the sources on disk, or why it cannot be
    used. It is opened once: a later check of the same path checks that same library again."""
    import ctypes
    lib = _OPENED.get(path)
    if lib is None:
        try:
            lib = ctypes.CDLL(path)
        except OSError as e:
            return "%s does not load: %s" % (path, e)
        _OPENED[path] = lib
    try:
        lib.idwalk_abi_version.restype = ctypes.c_uint32
        lib.idwalk_source.restype = ctypes.c_void_p
        lib.idwalk_source.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        out = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
               ctypes.POINTER(ctypes.c_size_t)]
        lib.idwalk_walk.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                                    ctypes.c_size_t, ctypes.c_int32] + out
        lib.idwalk_hash.argtypes = [ctypes.c_char_p, ctypes.c_size_t] + out
        lib.idwalk_realpath.argtypes = [ctypes.c_char_p, ctypes.c_size_t] + out
        lib.idwalk_walk.restype = lib.idwalk_hash.restype = lib.idwalk_realpath.restype = ctypes.c_int32
        lib.idwalk_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.idwalk_free.restype = None
    except AttributeError as e:
        return "%s does not load: %s" % (path, e)
    abi = lib.idwalk_abi_version()
    if abi != ABI_VERSION:
        return "%s has ABI %d, and this module %d" % (path, abi, ABI_VERSION)
    n = ctypes.c_size_t()
    for i, name in enumerate(SOURCES + (None,)):
        ptr = lib.idwalk_source(i, ctypes.byref(n))
        built = ctypes.string_at(ptr, n.value) if ptr else None
        if name is None:
            if built is not None:
                return "%s was built from more sources than %s" % (path, ", ".join(SOURCES))
            break
        src = os.path.join(crate_dir(), "src", name)
        try:
            with open(src, "rb") as f:
                here = f.read()
        except OSError as e:
            return "cannot read %s to check %s against it: %s" % (src, path, e)
        if built != here:
            return "%s was built from another %s" % (path, src)
    return lib


def _call(lib, fn, *args) -> bytes:
    """The bytes ``fn(*args, out)`` answers with. Raises Unusable when it refuses. The buffer is freed
    here whenever the library handed one over, even when a signal's exception lands as the call
    returns."""
    import ctypes
    ptr, n, cap = ctypes.c_void_p(), ctypes.c_size_t(), ctypes.c_size_t()
    try:
        rc = fn(*args, ctypes.byref(ptr), ctypes.byref(n), ctypes.byref(cap))
        raw = ctypes.string_at(ptr.value, n.value) if ptr.value else b""
    finally:
        if ptr.value:
            lib.idwalk_free(ptr, n.value, cap.value)
    if rc:
        why = "it panicked" if rc == -1 else raw.decode("utf-8", "replace")
        raise Unusable("libidwalk failed: %s (RSI_IDWALK_NATIVE=0 runs the legacy Python walk)" % why)
    return raw


def _raise_if_raised(raw: bytes) -> None:
    """Raise the error a walk or a realpath answered with, as Python's raises it: an OSError with its
    errno and the file name it names (os.readlink's), if any; or TooDeep for a chain of links nested
    deeper than the library resolves."""
    if raw[0] == RECURSED:
        raise TooDeep()
    if raw[0] == RAISED:
        _tag, errno, n = _RAISED.unpack_from(raw, 0)
        name = raw[_RAISED.size:_RAISED.size + n]
        raise OSError(errno, os.strerror(errno), *([os.fsdecode(name)] if name else []))


def _ns(seconds: int, nanoseconds: int) -> int:
    """``st_*_ns`` as os.stat computes it, exact at any size."""
    return seconds * 1_000_000_000 + nanoseconds


def _sig(raw: bytes, pos: int) -> tuple:
    dev, ino, size, ms, mn, cs, cn = _SIG.unpack_from(raw, pos)
    return (dev, ino, size, _ns(ms, mn), _ns(cs, cn))


def walk(lib, root: str, registry_path):
    """rsi_core.identity._walk_tree_py(root, registry_path), from the library; TooDeep when a
    directory resolves through a chain of links too deep for it."""
    if "\0" in root:
        raise ValueError("scandir: embedded null character in path")    # as os.walk raises it
    rb, reg = os.fsencode(root), os.fsencode(registry_path) if registry_path else b""
    raw = _call(lib, lib.idwalk_walk, rb, len(rb), reg or None, len(reg),
                sys.getfilesystemencoding() == "ascii")
    _raise_if_raised(raw)
    _tag, count, newest_s, newest_n = _WALK_HEAD.unpack_from(raw, 0)
    pos, fsdecode, entries = _WALK_HEAD.size, os.fsdecode, []
    for _ in range(count):
        kind = raw[pos]
        (n,) = _COUNT.unpack_from(raw, pos + 1)
        pos += 5
        rel = fsdecode(raw[pos:pos + n])
        pos += n
        if kind == KIND_REG:
            entries.append((rel, _sig(raw, pos), None))
            pos += _SIG.size
        elif kind == KIND_OTHER:
            entries.append((rel, None, None))
        else:
            (n,) = _COUNT.unpack_from(raw, pos)
            val = fsdecode(raw[pos + 4:pos + 4 + n])
            pos += 4 + n
            entries.append((rel, None, ("link:" if kind == KIND_LINK else "same:") + val))
    return entries, _ns(newest_s, newest_n)


def realpath(lib, path: str) -> str:
    """os.path.realpath(path) as the walk resolves it in the library, or the OSError Python's raises
    (tests hold it to Python's). A chain of links nested deeper than the library resolves gets
    Python's own answer, RecursionError included. LEGACY: that hand-off goes with the twin."""
    if "\0" in path:
        raise ValueError("lstat: embedded null character in path")      # as os.lstat raises it
    pb = os.fsencode(path)
    raw = _call(lib, lib.idwalk_realpath, pb, len(pb))
    if raw[0] == RECURSED:
        return os.path.realpath(path)
    _raise_if_raised(raw)
    return os.fsdecode(raw[1:])


def hash_files(lib, paths: Sequence) -> list:
    """One ``(HASH_OK, sig, sha256 hex)`` or ``(status, errno or None)`` per path (str or bytes), as
    the library hashed it."""
    encoded: List[bytes] = [os.fsencode(p) for p in paths]
    if any(b"\0" in b for b in encoded):
        raise ValueError("stat: embedded null character in path")      # as os.stat raises it
    parts: List[bytes] = [_COUNT.pack(len(encoded))]
    for b in encoded:
        parts += [_COUNT.pack(len(b)), b]
    blob = b"".join(parts)
    raw = _call(lib, lib.idwalk_hash, blob, len(blob))
    pos, out = _COUNT.size, []
    for _ in range(_COUNT.unpack_from(raw, 0)[0]):
        status = raw[pos]
        pos += 1
        if status == HASH_OK:
            sig = _sig(raw, pos)
            pos += _SIG.size
            out.append((HASH_OK, sig, raw[pos:pos + 32].hex()))
            pos += 32
        elif status in (HASH_ERRNO, HASH_ERRNO_BARE):
            out.append((status, _ERRNO.unpack_from(raw, pos)[0]))
            pos += _ERRNO.size
        else:
            out.append((status, None))
    return out
