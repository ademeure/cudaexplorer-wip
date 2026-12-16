"""Cache identity: every cache key from what the computation read.

A cache entry has a key over what the caller sent, a read set of what the computation found it
needed while it ran, and the value. It is served only while every file in the read set holds the
same bytes, every place recorded as empty is still empty, and the code that made it is the code
that would make it now. Nobody lists inputs by hand.

Start at :class:`Store` (a persisted cache) or :class:`Reads` (a read set).

- :func:`digest` and :func:`stat_digest`: a file's content sha256, memoized in memory and on
  disk by its full stat (dev, ino, size, mtime_ns, ctime_ns). Inside :func:`batched` a walk over
  many files writes the disk memo once at the end instead of once per new file.
  :func:`stat_digests` takes many at once.
- :func:`walk_tree`: the verifier identity's walk of its trees (kerneltools.sassedit.identity), with
  the skip rules :func:`walk_skip_dir` and :func:`walk_skip_file`. It and :func:`stat_digests` run
  in libidwalk, which ``make idwalk-native`` builds and which raises when missing or stale; a call
  defers a Ctrl-C until it ends.
- :class:`Reads`: files with the stat and digest they had, the places that must stay without a
  file, and the working directory a bare name resolved against. ``current()`` costs one stat per
  file while nothing changed.
- :func:`reading` and :func:`note`: collect what the computations inside a block read, from
  any thread of the process.
- :func:`code`: the identity of the Python code this process loaded.
- :func:`tool`: the identity of an executable or a library and the files it runs with.
- :class:`CodeMaps`: code identity for a persisted cache that keeps its own entries.

Invariants. A digest is memoized only once its file's stat cannot recur with other bytes (the
racy guard, :data:`RACY_NS`). A read set counts only when nothing in it changed from shortly
before its computation started until the read set was taken. A computation that cannot say what
it read stores nothing, and nothing is stored for a request that keeps nothing
(``serve_mode.keep_nothing``). Nothing here reads a file or the
environment at import.

The disk memo is one small JSON file per directory under ``$RSI_IDENTITY_DIR/digests/`` (default
``~/.cache/rsi_identity``; ``off`` disables it), and deleting it only costs hashing again. Beside
it, ``site/`` keeps each installed distribution's part of its site directory's identity,
``site-files/`` the sha256 by which that identity covers each installed module's file, and
``site-hashes/`` the sha256 each file's RECORD lists for it (_site_identity, _as_recorded);
deleting them only costs reading the RECORDs and hashing those files again.
"""
from __future__ import annotations

# _csv (in treewalk.parse_record_rows, which _record_rows calls) and binascii rather than csv and
# base64: built into the interpreter, so they never enter a map, and identity's own work (a cold
# memo, a check of another process's map) loads nothing that a map made before it would lack.
# treewalk keeps to that: it imports csv only inside the function that reads a RECORD file.
import _imp
import binascii
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import json
import marshal
import os
import posixpath
import stat as _stat
import sys
import threading
import time
import weakref
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import _idwalk, _import_watch, forksafe, idwalk, spans, treewalk
from . import io as _io
from . import serve_mode
from ._import_watch import RACY_NS

__all__ = ["RACY_NS", "Changing", "Sig", "stat_sig", "file_sig", "stat_digest", "stat_digests",
           "digest", "batched", "walk_skip_dir", "walk_skip_file", "walk_tree",
           "absent_marks", "links_settled", "Reads", "Reading", "reading", "reading_open", "note",
           "note_absent", "note_reads", "unknown", "Code", "code", "process_start_ns", "tool",
           "CodeMaps", "Store", "would_load", "mark_used", "sweep", "forget_paths", "forget"]

# RACY_NS (100 ms, defined in _import_watch, which the first import of rsi_core runs): a
# file-system timestamp comes from a coarse clock, one scheduler tick (10 ms at most on Linux)
# behind time.time_ns(), so a change this close to a moment may not look later than it. A network
# file system whose server clock lags by more than this breaks the guard.

Sig = Tuple[int, int, int, int, int]        # (dev, ino, size, mtime_ns, ctime_ns)


class Changing(OSError):
    """A file kept changing while it was hashed."""


def stat_sig(st: os.stat_result) -> Sig:
    """What changes when a file changes: a write moves ctime, which no tool can set back."""
    return treewalk.stat_sig(st)


def file_sig(path) -> Optional[Sig]:
    """The stat signature of the file at path (symlinks followed); None when there is none."""
    try:
        return stat_sig(os.stat(path))
    except (OSError, ValueError):
        return None


def _settled_since(sig: Sig, now_ns: int) -> bool:
    # the ctime alone dates the last change: every write moves it and nothing sets it back, while
    # an mtime can be set ahead of the clock (a tar from a fast one), which kept such a file
    # unsettled, and so hashed again on every read, until the clock caught up
    return treewalk.is_settled(sig, now_ns, racy_ns=RACY_NS)


# ---------------------------------------------------------------------------------------------
# File digests

_MEMO_LOCK = forksafe.fresh(threading.Lock())  # guards _MEMO
_LOCKED: "weakref.WeakSet" = weakref.WeakSet()  # objects with a _lock a forked child renews
_MEMO: Dict[Tuple[int, int], Tuple[Sig, str]] = {}     # (dev, ino) -> (sig, sha256)


def _hash(path) -> Tuple[Sig, str]:
    """(sig, sha256) of the file at path. The bytes are read through the opened file, and count
    only when that file is the one the path named before and after, so a symlink switched and
    switched back around the open cannot pass another file's bytes off as this one's."""
    for _ in range(3):
        st = os.stat(path)
        if not _stat.S_ISREG(st.st_mode):
            raise IsADirectoryError(f"{path}: not a regular file")
        sig = stat_sig(st)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            opened = stat_sig(os.fstat(f.fileno()))
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
            read = stat_sig(os.fstat(f.fileno()))
        if opened == sig == read and stat_sig(os.stat(path)) == sig:
            return sig, h.hexdigest()
    raise Changing(f"{path}: changed while it was hashed")


def _stat_digest(path, flush: bool, tool: bool = False) -> Tuple[Sig, str]:
    sig = stat_sig(os.stat(path))
    with _MEMO_LOCK:
        hit = _MEMO.get(sig[:2])
    if hit is not None and hit[0] == sig:
        return hit
    sha = _DISK.get(path, sig)
    fresh = sha is None
    # measured before the read: a write during a slow hash can keep a coarse timestamp, so only
    # a file already settled when the hash began is known to hold the bytes it hashed
    began = time.time_ns()
    if fresh:
        sig, sha = _hash(path)
    if _settled_since(sig, began):
        with _MEMO_LOCK:
            _MEMO[sig[:2]] = (sig, sha)
        if fresh:
            _DISK.put(path, sig, sha, tool)
            if _batching():
                _BATCH.held = True          # the outermost block's end writes it
            elif flush:
                _DISK.flush()
    return sig, sha


# .depth and .pid: the batched() blocks this thread is inside; .held: whether a new digest it took
# in them, flushed at once or left for its caller to flush, waits for the outermost block's end
_BATCH = threading.local()


def _batching() -> bool:
    # a child forked inside a block is not inside it: it flushes as it would anyway
    return getattr(_BATCH, "depth", 0) > 0 and getattr(_BATCH, "pid", None) == os.getpid()


@contextlib.contextmanager
def batched():
    """Digests this thread takes inside the block skip the disk memo write each newly hashed file
    would make, and the outermost block's end writes them, unless an explicit flush (Reads.of,
    capture, code(), another thread's digest) wrote them sooner. A block that held nothing back
    writes nothing at its end, so it never waits on, or writes, another thread's memo. Without it a walk over many
    files rereads, merges, lists and rewrites a directory's memo file for each new file it
    hashes: the workflow pool's tool chain (1,341 files in 259 directories) waited 2 to 7 s on
    the build box's disk that way in a cold first ktime. The digests and the in-memory memo are the same
    either way."""
    outer = not _batching()
    if outer:
        _BATCH.depth, _BATCH.pid, _BATCH.held = 0, os.getpid(), False
    _BATCH.depth += 1
    try:
        yield
    finally:
        _BATCH.depth -= 1
        if outer and _BATCH.held:
            _DISK.flush()


def stat_digest(path) -> Tuple[Sig, str]:
    """(stat signature, sha256 hex) of the file at path, symlinks followed. Raises OSError, or
    :class:`Changing` when the file kept changing while it was hashed."""
    return _stat_digest(path, True)


def digest(path) -> str:
    """The sha256 hex of the file's bytes (see :func:`stat_digest`)."""
    return _stat_digest(path, True)[1]


def stat_digests(paths: Sequence) -> List[Tuple[Sig, str]]:
    """``[stat_digest(p) for p in paths]``, with the files the memo lacks hashed at once (natively and
    in parallel in libidwalk, _hash_files). Raises what the first failing path's stat_digest
    raises, once every path is done; each digest is memoized as stat_digest memoizes it."""
    paths = [os.fspath(p) for p in paths]
    got: list = []
    todo: List[int] = []
    for p in paths:
        try:
            sig = stat_sig(os.stat(p))
        except (OSError, ValueError) as e:
            got.append(e)
            continue
        with _MEMO_LOCK:
            hit = _MEMO.get(sig[:2])
        if hit is not None and hit[0] == sig:
            got.append(hit)
            continue
        sha = _DISK.get(p, sig)
        if sha is None:
            todo.append(len(got))
        elif _settled_since(sig, time.time_ns()):
            with _MEMO_LOCK:
                _MEMO[sig[:2]] = (sig, sha)
        got.append(None if sha is None else (sig, sha))
    began = time.time_ns()      # before the reads, as _stat_digest measures it
    kept = False
    for i, h in zip(todo, _hash_files([paths[i] for i in todo]) if todo else ()):
        got[i] = h
        if isinstance(h, tuple) and _settled_since(h[0], began):
            with _MEMO_LOCK:
                _MEMO[h[0][:2]] = h
            _DISK.put(paths[i], *h)
            kept = True
    if kept:
        if _batching():
            _BATCH.held = True
        else:
            _DISK.flush()
    for g in got:
        if isinstance(g, BaseException):
            raise g
    return got


# ---------------------------------------------------------------------------------------------
# The verifier identity's walk of its trees (kerneltools.sassedit.identity.tree_digest), and its
# native twin, libidwalk (_idwalk, core/native/idwalk), which is the only path: a missing or stale
# library raises _idwalk.Unusable. The Python twins below run only with RSI_IDWALK_NATIVE=0 or in the
# shadow modes; they are LEGACY, kept until the native walk has run everywhere for two weeks.

# What the identity never reads of its trees: caches, tests and docs, so a guide or a test edit
# leaves every verified record verified (catalogue 12.30)
_WALK_SKIP_DIRS = frozenset(("__pycache__", ".pytest_cache", ".git", ".mypy_cache", "tests", "test"))


def walk_skip_dir(name: str) -> bool:
    """A directory of the trees the identity leaves out. Its twin is core/native/idwalk/src/walk.rs
    (skip_dir)."""
    return name in _WALK_SKIP_DIRS or name.endswith(".egg-info")


def walk_skip_file(name: str, real_dir: str, registry_path: Optional[str]) -> bool:
    """A file of the trees the identity leaves out, in the directory whose realpath is ``real_dir``:
    bytecode, a doc (``*.md``), a test module (``test_*.py``, ``*_test.py``, ``conftest.py``), the knob
    registry ``rsi_core/env.tsv`` (at ``registry_path``, its realpath), an editor's own files anywhere
    in the trees (vim's ``4913`` probe and swap files ``*.swp``, ``*.swo``, ``*.swx``, a backup ``*~``,
    emacs's auto-save ``#<name>#`` and lock ``.#<name>``), and an editor's temp file for one of the
    files above, renamed onto it or aside from it (Claude Code's ``<name>.tmp.<pid>.<hex>``,
    rsi_core.io's ``.<name>.<hex>.tmp``, JetBrains' ``<name>___jb_tmp___`` and
    ``<name>___jb_old___``). The verifier reads the registry's names only, to refuse a record under
    an undeclared knob, and no verdict reads its rows; it changes with most landings, as every new
    knob anywhere adds a row. Its twin is core/native/idwalk/src/walk.rs (skip_file)."""
    if name.endswith((".pyc", ".pyo", ".md", ".swp", ".swo", ".swx", "~")) or \
            name in ("conftest.py", "4913") or name.startswith(".#") or \
            (len(name) > 2 and name[0] == name[-1] == "#"):
        return True
    if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")):
        return True
    if name == "env.tsv":
        return registry_path is not None and os.path.join(real_dir, name) == registry_path
    # the file an editor's temp file stands for
    return any(t and walk_skip_file(t, real_dir, registry_path) for t in (
        name.split(".tmp.", 1)[0] if ".tmp." in name else None, _io.temp_target(name),
        name[:-12] if name.endswith(("___jb_tmp___", "___jb_old___")) else None))


def walk_tree(root: str, registry_path: Optional[str] = None
              ) -> Tuple[List[Tuple[str, Optional[Sig], Optional[str]]], int]:
    """``(entries, newest ctime_ns)`` of the files under ``root`` that walk_skip_dir and
    walk_skip_file keep (``registry_path``: the knob registry's realpath), each directory symlink
    followed and each real directory walked once, in os.walk's order with each directory's
    subdirectories sorted. An entry is ``(rel, sig, None)`` for a regular file, ``(rel, None, None)``
    for any other file or one that cannot be statted, ``(rel + "/", None, "link:" + realpath)`` for a
    directory symlink, and ``(rel + "/=", None, "same:" + rel walked at)`` for a directory walked
    already. The newest ctime is of every file statted. A directory that cannot be listed is left
    out, as os.walk leaves it. rsi_core.treewalk.walk_tree is another walk, through opened
    directory descriptors with its options chosen per caller, for the
    harness extension cache; this one's entries are pinned by its native twin."""
    return _twin("walk of " + os.fspath(root), _walk_native, _walk_tree_py, os.fspath(root),
                 registry_path)


def _walk_native(lib, root: str, registry_path: Optional[str]):
    """The library's walk. Where the library meets a chain of links nested too deep for it
    (_idwalk.TooDeep), the Python walk answers, its realpath bounded by Python's recursion limit.
    LEGACY: without the Python twin this hand-off becomes a documented refusal."""
    try:
        return _idwalk.walk(lib, root, registry_path)
    except _idwalk.TooDeep:
        return _walk_tree_py(root, registry_path)


def _hash_files(paths: List[str]) -> list:
    """``_hash(p)`` of each path, or the error it raises (an OSError, Changing)."""
    def native(lib, paths):
        return [_hashed(p, h) for p, h in zip(paths, _idwalk.hash_files(lib, paths))]
    return _twin("hash of %d files" % len(paths), native, _hash_files_py, paths)


def _hashed(path: str, h: tuple):
    """One file's answer from libidwalk as _hash gives it: ``(sig, sha256)``, or the error."""
    if h[0] == _idwalk.HASH_OK:
        return h[1], h[2]
    if h[0] == _idwalk.HASH_ERRNO:
        return OSError(h[1], os.strerror(h[1]), path)     # os.stat's or open's
    if h[0] == _idwalk.HASH_ERRNO_BARE:
        return OSError(h[1], os.strerror(h[1]))           # os.fstat's or a read's
    if h[0] == _idwalk.HASH_NOT_REGULAR:
        return IsADirectoryError(f"{path}: not a regular file")
    return Changing(f"{path}: changed while it was hashed")


def _twin(what: str, native, python, *args):
    """``native(lib, *args)``, the library's answer. A library that is missing or stale raises
    _idwalk.Unusable, naming the command that fixes it; RSI_IDWALK_NATIVE=0 answers with
    ``python(*args)`` instead. The shadow modes run both, compare every field and the error either
    raises, say the first difference on stderr (shadow-strict raises _idwalk.ShadowMismatch, a
    BaseException) and answer as Python does. LEGACY: every branch but the library's answer
    goes with the Python twins."""
    m = _idwalk.mode()
    if m == "0":
        return python(*args)    # LEGACY
    lib = _idwalk.library()
    if m == "1":
        return native(lib, *args)
    got, want = _outcome(native, lib, *args), _outcome(python, *args)
    if got[0] != want[0]:
        diff = "native %s %r, Python %s %r" % (got[0], got[1], want[0], want[1])
    else:
        diff = _first_difference(got[1], want[1], got[0])
    if diff:
        msg = "rsi_core.identity RSI_IDWALK_NATIVE=%s: %s: %s" % (m, what, diff)
        # made (and so recorded) first, so a stderr that fails cannot hide the difference. idwalk's
        # ShadowMismatch is _idwalk's own class; what matters is this module's import of idwalk (above),
        # which loads the public module the test suites' conftests find in sys.modules to drain the record
        mismatch = idwalk.ShadowMismatch(msg) if m == "shadow-strict" else None
        try:
            print(msg, file=sys.stderr)
        except Exception:
            pass
        if mismatch is not None:
            raise mismatch
    if want[0] == "raised":
        raise want[1]
    return want[1]


def _outcome(fn, *args) -> tuple:
    """``("answer", fn(*args))``, or ``("raised", the exception)``. LEGACY."""
    try:
        return "answer", fn(*args)
    except Exception as e:
        return "raised", e


def _first_difference(native, python, where: str = "answer") -> Optional[str]:
    """Where the native and Python answers first differ, every field compared with its type (an
    error by its class, arguments and file name), or None when they agree. LEGACY."""
    if isinstance(native, (tuple, list)) and type(native) is type(python):
        for i, (a, b) in enumerate(zip(native, python)):
            diff = _first_difference(a, b, "%s[%d]" % (where, i))
            if diff:
                return diff
        if len(native) == len(python):
            return None
        return "%s: native has %d items, Python %d" % (where, len(native), len(python))
    if isinstance(python, BaseException):
        same = type(native) is type(python) and native.args == python.args and \
            getattr(native, "filename", None) == getattr(python, "filename", None)
    else:
        same = type(native) is type(python) and native == python
    return None if same else "%s: native %r, Python %r" % (where, native, python)


def _walk_tree_py(root: str, registry_path: Optional[str]):
    """walk_tree in Python, the walk kerneltools.sassedit.identity made itself before libidwalk.
    LEGACY: its native twin, core/native/idwalk/src/walk.rs (walk), must change with it."""
    entries: list = []
    newest = 0
    seen_dirs: Dict[str, str] = {}      # realpath -> the rel it was walked at
    # A directory's rel and realpath come from its parent's, the same strings os.path.relpath and
    # os.path.realpath return (an os.walk name holds no separator and is never . or ..; realpath
    # appends a component that is not a link as it is). Computed per file and per directory they
    # were most of an identity call, which every verdict lookup and record makes.
    rel_of: Dict[str, str] = {}
    real_of: Dict[str, str] = {}
    for d, dirs, files in os.walk(root, followlinks=True):
        rel_d = rel_of.pop(d, None)
        if rel_d is None:
            rel_d = os.path.relpath(d, root)
        real = real_of.pop(d, None)
        if real is None or os.path.islink(d):  # a directory that became a link since its parent was listed
            real = os.path.realpath(d)
        if real in seen_dirs:
            # an alias of a directory walked already, by where in the tree, so copies at different
            # paths agree
            entries.append((rel_d + "/=", None, "same:" + seen_dirs[real]))
            dirs[:] = []
            continue
        seen_dirs[real] = rel_d
        dirs[:] = sorted(x for x in dirs if not walk_skip_dir(x))
        for x in dirs:
            q = os.path.join(d, x)
            rel_q = x if rel_d == "." else os.path.join(rel_d, x)
            rel_of[q] = rel_q
            if os.path.islink(q):
                entries.append((rel_q + "/", None, "link:" + os.path.realpath(q)))
            else:
                real_of[q] = os.path.join(real, x)
        for fn in files:
            if walk_skip_file(fn, real, registry_path):
                continue
            rel = fn if rel_d == "." else os.path.join(rel_d, fn)
            try:
                st = os.stat(os.path.join(d, fn))
            except OSError:
                entries.append((rel, None, None))
                continue
            if st.st_ctime_ns > newest:
                newest = st.st_ctime_ns
            entries.append((rel, stat_sig(st) if _stat.S_ISREG(st.st_mode) else None, None))
    return entries, newest


def _hash_files_py(paths: List[str]) -> list:
    """_hash_files in Python. LEGACY: its native twin, core/native/idwalk/src/walk.rs
    (hash_files, hash), must change with it and with _hash."""
    out: list = []
    for p in paths:
        try:
            out.append(_hash(p))
        except OSError as e:
            out.append(e)
    return out


def cache_root() -> Optional[str]:
    """Where the digest memo lives, or None when ``RSI_IDENTITY_DIR`` turns it off."""
    value = (os.environ.get("RSI_IDENTITY_DIR") or "").strip()
    if value:
        return None if value.lower() in ("off", "0", "none", "disabled") else value
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "rsi_identity")


def _keeps_nothing(directory=None) -> bool:
    """A lasting store shared between sessions writes nothing for a request that keeps nothing
    (serve_mode.keep_nothing)."""
    if serve_mode.keep_nothing():
        return True
    local = serve_mode.local_memo_owner()
    workspace = local[0] if local is not None else None
    if local is not None and workspace is None:
        return True
    if workspace is None:
        return False
    if directory is None:
        return True
    try:
        root = os.path.realpath(workspace)
        return os.path.commonpath((root, os.path.realpath(directory))) != root
    except (OSError, ValueError):
        return True


class _DiskMemo:
    """The digest memo shared by this user's processes: one small JSON file per directory, mapping
    a file name to its stat signature and digest. A writer merges into what is on disk and
    replaces the file whole, so a reader sees one version or the other, and a lost update only
    costs a hash. Nothing is synced to disk, because a memo is only a speed-up."""

    def __init__(self, kind: str = "digests", prune: bool = True) -> None:
        # the memo's directory under RSI_IDENTITY_DIR. A shard is named by the directory it
        # describes, so the site memos keep directories of their own: in digests/ a site
        # directory's shard would be its digest shard too, where a site file's answer and a
        # file's digest share a name (six.py) and a stat
        self._kind = kind
        # whether a write drops the names that are no longer entries of the directory; a memo
        # whose names are paths below it (site files) keeps them
        self._prune = prune
        self._lock = threading.Lock()       # guards _shards and _dirty
        _LOCKED.add(self)
        self._shards: Dict[str, Tuple[Optional[str], dict]] = {}   # dir -> (memo file, entries)
        self._dirty: Dict[str, dict] = {}   # dir -> entries this process added

    def _shard(self, d: str) -> Tuple[Optional[str], dict]:
        hit = self._shards.get(d)
        if hit is not None:
            return hit
        root = cache_root()
        where = None if root is None else os.path.join(
            root, self._kind, hashlib.sha256(d.encode("utf-8", "surrogateescape")).hexdigest()[:32]
            + ".json")
        entries = {}
        if where is not None:
            try:
                with open(where, "rb") as f:
                    got = json.loads(f.read())
                if isinstance(got, dict) and got.get("dir") == d and isinstance(got.get("files"), dict):
                    entries = got["files"]
                    if not _keeps_nothing():
                        mark_used(where)    # a request that keeps nothing leaves no trace
            except (OSError, ValueError):
                pass
        self._shards[d] = (where, entries)
        return where, entries

    def get(self, path, sig: Sig) -> Optional[str]:
        return self.get_in(*os.path.split(os.path.abspath(path)), sig)

    def get_in(self, d: str, name: str, sig: tuple) -> Optional[str]:
        """What the shard of directory d keeps under name for stat sig, or None. ``sig`` may join
        the stats of several files an answer rests on."""
        with self._lock:
            e = self._shard(d)[1].get(name)
        if isinstance(e, list) and len(e) == len(sig) + 1 and tuple(e[:-1]) == sig and \
                _io.is_sha256(e[-1]):
            return e[-1]
        return None

    def put(self, path, sig: Sig, sha: str, tool: bool = False) -> None:
        self.put_in(*os.path.split(os.path.abspath(path)), sig, sha, tool)

    def put_in(self, d: str, name: str, sig: tuple, sha: str, tool: bool = False) -> None:
        # a request that keeps nothing leaves no trace of its files; a tool's file is none of them
        if _keeps_nothing() and not tool:
            return
        with self._lock:
            self._shard(d)[1][name] = [*sig, sha]
            self._dirty.setdefault(d, {})[name] = [*sig, sha]

    def flush(self) -> None:
        with self._lock:
            dirty, self._dirty = self._dirty, {}
            for d, added in dirty.items():
                where = self._shards[d][0]
                if where is None:
                    continue
                try:
                    with open(where, "rb") as f:
                        got = json.loads(f.read())
                    files = got["files"] if isinstance(got, dict) and got.get("dir") == d and \
                        isinstance(got.get("files"), dict) else {}
                except (OSError, ValueError):
                    files = {}
                files.update(added)
                # a name whose file is gone is not kept (a directory's churn would grow it)
                if self._prune:
                    with contextlib.suppress(OSError):
                        present = set(os.listdir(d))
                        files = {n: e for n, e in files.items() if n in present}
                try:
                    _io.atomic_write_bytes(where, json.dumps({"dir": d, "files": files},
                                                             separators=(",", ":")).encode(),
                                           fsync=False, mkdir=True)
                except OSError:
                    pass        # a read-only or full disk: the next process hashes again
                else:
                    sweep(os.path.dirname(where))

    def forget(self) -> None:
        with self._lock:
            self._shards.clear()
            self._dirty.clear()


_DISK = _DiskMemo()


# ---------------------------------------------------------------------------------------------
# Read sets

def absent_marks(paths: Iterable[str]) -> List[str]:
    """Where a file would have to appear to be found: the path itself while its directory exists,
    else the first missing directory on the way, marked with a trailing separator, which covers
    every path beneath it with one check."""
    marks = set()
    for path in paths:
        parent = os.path.dirname(path)
        if os.path.lexists(parent):
            marks.add(path)
            continue
        while not os.path.lexists(os.path.dirname(parent)) and \
                os.path.dirname(parent) != parent:
            parent = os.path.dirname(parent)
        marks.add(parent + os.sep)
    return sorted(marks)


def links_settled(path: str, limit_ns: int, settled: set) -> bool:
    """Whether no symlink on the way to path was made or moved at or after limit_ns: a link
    switched during a computation would have it read other bytes than a later hash does.
    ``settled`` holds the directories already checked."""
    return treewalk.links_settled(path, limit_ns, settled)


def _links_settled_seen(path: str, limit_ns: int, seen: dict) -> bool:
    """links_settled for one check of finds resolved at different times: ``seen`` maps each
    directory on the way that the check has looked at to its ctime when it is a symlink, or None
    when it is not. A link settled for one find's time is settled for every later one, so each
    directory is looked at once per check, whatever each find's time."""
    return treewalk.links_settled(path, limit_ns, seen=seen)


def _cwd() -> Optional[str]:
    try:
        return os.getcwd()
    except OSError:
        return None             # removed under the process: nothing resolves against it


class _Later:
    """A check that follows a computation on a thread of its own, off the computation's path:
    result() waits for it, and is False when it raised or never finished (in a child forked
    meanwhile, where the thread does not exist). Not a daemon, so a process finishes it first."""

    def __init__(self, work: Callable[[], bool]) -> None:
        self._out: list = []
        self._thread = threading.Thread(target=self._run, args=(work,), name="rsi-identity-check")
        self._thread.start()

    def _run(self, work) -> None:
        try:
            self._out.append(bool(work()))
        except Exception:       # noqa: BLE001 -- a check that failed vouches for nothing
            self._out.append(False)

    def result(self) -> bool:
        self._thread.join()
        return bool(self._out and self._out[0])


class Reads:
    """What one computation read: each file with the stat signature and digest it had, the places
    that must stay without a file (a mark ending in a separator: nothing at all at that
    directory), and the working directory a bare name resolved against, when one did. The
    request itself belongs in the cache key; the empty set means the computation read nothing
    else that can change."""
    __slots__ = ("files", "absent", "cwd", "_verdict")
    EMPTY: "Reads"

    def __init__(self, files: Optional[Dict[str, list]] = None,
                 absent: Optional[List[str]] = None, cwd: Optional[str] = None) -> None:
        self.files = files or {}      # path -> [sig (a tuple), sha256]
        self.absent = absent or []
        self.cwd = cwd
        self._verdict: Optional[_Later] = None

    @classmethod
    def of(cls, paths: Iterable[str], absent: Iterable[str] = (), *, started_ns: int,
           cwd: Optional[str] = None) -> Optional["Reads"]:
        """The read set of a computation that started at started_ns and read these files and
        looked in these empty places; None when one of them, or a symlink on its way, changed
        since shortly before it started, so the bytes hashed now may not be the bytes it read.
        A plain directory renamed into a file's path between the read and this call is not
        seen, because a directory's ctime also moves whenever an entry in it changes, so checking
        it would refuse every computation that writes beside what it read; a caller whose inputs
        can be swapped that way checks those directories itself, as the NVRTC scan does."""
        limit, settled, files = started_ns - RACY_NS, set(), {}
        for path in paths:
            try:
                sig, sha = _stat_digest(path, False)
            except OSError:
                return None
            if sig[4] >= limit or not links_settled(path, limit, settled):
                return None
            files[path] = [sig, sha]
        _DISK.flush()
        out = cls(files, absent_marks(absent), cwd)
        return out if out.still_absent() else None

    def still_absent(self) -> bool:
        for mark in self.absent:
            if (os.path.lexists(mark[:-1]) if mark.endswith(os.sep) else os.path.isfile(mark)):
                return False
        return True

    def settled(self) -> bool:
        """Whether every file still has its stat and every empty place is still empty, without
        hashing anything: the check right after a computation."""
        return all(file_sig(path) == entry[0] for path, entry in self.files.items()) \
            and self.still_absent()

    def settle_later(self, check: Optional[Callable[[], bool]] = None) -> None:
        """Run ``check`` (default settled()) right after the computation but off its path; the
        first use of the set waits for the answer."""
        self._verdict = _Later(check or self.settled)

    def verdict(self) -> bool:
        return self._verdict is None or self._verdict.result()

    def current(self) -> bool:
        """Whether a value computed from these reads may be served now: every file holds the same
        bytes (one stat each while nothing changed) and every empty place is still empty."""
        if not self.verdict() or (self.cwd is not None and _cwd() != self.cwd):
            return False
        for path, entry in self.files.items():
            sig = file_sig(path)
            if sig == entry[0]:
                continue
            began = time.time_ns()
            try:
                same = sig is not None and stat_digest(path)[1] == entry[1]
            except OSError:
                return False
            if not same:
                return False
            # the same bytes under a new stat (a touch): keep the stat unless it is too fresh to
            # vouch for the bytes just hashed
            if file_sig(path) == sig and _settled_since(sig, began):
                entry[0] = sig
        return self.still_absent()

    @classmethod
    def merge(cls, reads: Sequence[Optional["Reads"]]) -> Optional["Reads"]:
        """One read set for several computations; None when one is unknown, they read two
        versions of one file, or they resolved bare names against different working
        directories."""
        if any(r is None for r in reads):
            return None
        if len(reads) == 1:
            return reads[0]
        if not all(r.verdict() for r in reads):
            return None
        cwds = {r.cwd for r in reads if r.cwd is not None}
        if len(cwds) > 1:
            return None
        out = cls(cwd=next(iter(cwds), None))
        for r in reads:
            for path, entry in r.files.items():
                have = out.files.get(path)
                if have is not None and have[1] != entry[1]:
                    return None     # two versions of one file: no one set describes both
                out.files[path] = entry
        out.absent = sorted({m for r in reads for m in r.absent})
        return out

    def to_json(self) -> dict:
        return {"files": self.files, "absent": self.absent, "cwd": self.cwd}

    @classmethod
    def from_json(cls, obj) -> "Reads":
        """Raises ValueError for anything but the shape to_json writes."""
        try:
            files, absent, cwd = obj["files"], obj["absent"], obj["cwd"]
            if not isinstance(files, dict) or not isinstance(absent, list) or \
                    not isinstance(cwd, (str, type(None))):
                raise ValueError("read set")
            out = cls({str(p): [tuple(int(x) for x in v[0]), str(v[1])]
                       for p, v in files.items()}, [str(p) for p in absent], cwd)
        except (KeyError, TypeError, IndexError) as e:
            raise ValueError(f"read set: {e}") from e
        if any(len(entry[0]) != 5 for entry in out.files.values()):
            raise ValueError("read set: a stat signature has five fields")
        return out


Reads.EMPTY = Reads()


# ---------------------------------------------------------------------------------------------
# What the computations inside a block read

_NOTE_LOCK = forksafe.fresh(threading.Lock())  # guards _ACTIVE and every open Reading's notes
_ACTIVE: List["Reading"] = []


class Reading:
    """What the computations inside one :func:`reading` block read. A note made anywhere in the
    process while the block is open reaches it, from any thread, so work a computation hands to
    a thread is covered; a block may also see what another one read, which costs a miss at
    most."""

    def __init__(self) -> None:
        self.started_ns = time.time_ns()
        self._files: Dict[str, Tuple[Sig, str]] = {}
        self._absent: set = set()
        self._reads: List[Reads] = []
        self.unknown: Optional[str] = None

    def capture(self) -> Optional[Reads]:
        """The block's read set, or None when a read was unknown or something it read changed
        since shortly before the block opened."""
        with _NOTE_LOCK:
            files, absent = dict(self._files), set(self._absent)
            reads, why = list(self._reads), self.unknown
        if why is not None:
            return None
        limit, settled = self.started_ns - RACY_NS, set()
        out = Reads(cwd=None)
        for path, (sig, sha) in files.items():
            if sig[4] >= limit or file_sig(path) != sig or not links_settled(path, limit, settled):
                return None
            out.files[path] = [sig, sha]
        _DISK.flush()
        out.absent = absent_marks(absent)
        if not out.still_absent():
            return None
        return Reads.merge([out, *reads]) if reads else out


@contextlib.contextmanager
def reading():
    """Collect what the computations inside the block read; ``capture()`` on the yielded
    :class:`Reading` gives their read set after the block."""
    r = Reading()
    with _NOTE_LOCK:
        _ACTIVE.append(r)
    try:
        yield r
    finally:
        with _NOTE_LOCK:
            _ACTIVE.remove(r)


def reading_open() -> bool:
    """Whether a :func:`reading` block is open anywhere in the process, on any thread. A memo whose
    hits cannot note what their answers read computes them while one is (sass-isa's floor_memo),
    so the block still sees every file its computations read."""
    return bool(_ACTIVE)


def note(path) -> None:
    """Record that a computation read the file at path, on every use, a memo hit included. With
    no block open this costs one list check."""
    if not _ACTIVE:
        return
    path = os.path.abspath(path)
    try:
        entry = _stat_digest(path, False)
    except OSError as e:
        unknown(f"{path}: {e}")
        return
    with _NOTE_LOCK:
        for r in _ACTIVE:
            r._files.setdefault(path, entry)    # the first sighting: a later change shows


def note_absent(path) -> None:
    """Record that a computation looked for a file at path and found none."""
    if not _ACTIVE:
        return
    path = os.path.abspath(path)
    with _NOTE_LOCK:
        for r in _ACTIVE:
            r._absent.add(path)


def note_reads(reads: Optional[Reads]) -> None:
    """Record a whole read set (a compile's), or an unknown one."""
    if not _ACTIVE:
        return
    if reads is None:
        unknown("a computation inside could not say what it read")
        return
    with _NOTE_LOCK:
        for r in _ACTIVE:
            r._reads.append(reads)


def unknown(why: str) -> None:
    """Record that a computation read something it cannot name, so nothing may reuse it."""
    with _NOTE_LOCK:
        for r in _ACTIVE:
            if r.unknown is None:
                r.unknown = why


# ---------------------------------------------------------------------------------------------
# Code identity

_START: List[int] = []                  # the process start code identity measures from; see below


def _linux_start_ticks(pid) -> Tuple[int, int, bytes]:
    """(start tick, parent pid, command line) of a Linux process."""
    with open(f"/proc/{pid}/stat", "rb") as f:
        fields = f.read().rsplit(b")", 1)[1].split()
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        cmdline = f.read()
    return int(fields[19]), int(fields[1]), cmdline


def _linux_exe(pid) -> str:
    """The executable of a Linux process, which another process may be refused (ptrace rules)."""
    return os.readlink(f"/proc/{pid}/exe")


def _measure_start_ns() -> Optional[int]:
    """When this process's image began, as a time.time_ns() value that is never later than the
    truth. A child forked without an exec before this module was imported (so its fork hook did
    not run) runs modules its parent loaded before the fork, so a process with its parent's
    command line and executable counts from its parent's start: an exec'd child that matches is
    only counted from earlier than it needs to be. A parent with another command line is another
    program, so its executable is never read: systemd's user manager refuses its exe link to the
    services it starts, and that refusal left each of them with no start and no code. A
    parent with this command line whose executable is refused may be this image forked without an
    exec (one that turned its dumpable flag off), and one with no command line may be this image
    exiting (a zombie's reads as empty), so the start is then unknown, as is any read that fails
   . An orphan forked without an exec, whose parent exited before it
    measured, is not told from an exec'd process."""
    if sys.platform.startswith("linux"):
        try:
            ticks, ppid, cmdline = _linux_start_ticks("self")
            exe = _linux_exe("self")
            for _ in range(8):
                if ppid <= 1:
                    break
                p_ticks, p_ppid, p_cmdline = _linux_start_ticks(ppid)
                if not p_cmdline:
                    return None             # a zombie (a parent exiting now) shows no command line
                if p_cmdline != cmdline or _linux_exe(ppid) != exe:
                    break
                ticks, ppid = p_ticks, p_ppid
            hz = os.sysconf("SC_CLK_TCK")
            # the start tick is rounded down, so this is never later than the truth
            age = time.clock_gettime_ns(time.CLOCK_BOOTTIME) - ticks * 1_000_000_000 // hz
            return time.time_ns() - age
        except (OSError, ValueError, IndexError, AttributeError):
            return None
    if sys.platform == "darwin":
        from . import darwin_proc
        return darwin_proc.start_time_ns(os.getpid())
    return None


def process_start_ns() -> Optional[int]:
    """When the process image that loaded this process's modules began. A child forked from this
    process keeps its parent's value (it is set before the first fork), because the modules it
    inherits were loaded then. None where the platform cannot say."""
    if not _START:
        start = _measure_start_ns()
        _START.append(start if start is not None and start <= time.time_ns() else -1)
    return _START[0] if _START[0] >= 0 else None


def _after_fork_in_child() -> None:
    """A child forked while another thread held a holder's lock would wait on it for good, so the
    child starts with fresh ones, as forksafe.fresh gives the module's own. What they guarded is
    whole: each lock is held only around updates of in-memory maps."""
    for holder in list(_LOCKED):
        holder._lock = threading.Lock()


# Registering a fork hook is the one effect of importing this module (importing rsi_core starts
# the import watch, see _import_watch): it makes process_start_ns true in a forked child, which
# could not tell its parent's start otherwise.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=process_start_ns, after_in_child=_after_fork_in_child)


class Code:
    """The identity of the code a process loaded: each module's name with the digest of the file
    it came from, an installed module by its site directory's RECORDs while its file holds the
    bytes they list, and the interpreter. ``sha`` names the whole map; ``files`` and ``search``
    (not part of it) name each module's file and the search path it was found on, for
    :func:`would_load`."""
    __slots__ = ("sha", "modules", "files", "search")

    def __init__(self, modules: Mapping[str, str], files: Optional[Mapping[str, str]] = None,
                 search: Sequence[str] = ()) -> None:
        self.modules = dict(modules)
        self.files = dict(files or {})
        self.search = list(search)
        h = hashlib.sha256()
        for name in sorted(self.modules):
            h.update(f"{name}\0{self.modules[name]}\n".encode())
        self.sha = h.hexdigest()

    def to_json(self) -> dict:
        """The map as JSON, for a child process to report the code it ran (see from_json)."""
        return {"modules": self.modules, "files": self.files, "search": self.search}

    @classmethod
    def from_json(cls, data) -> Optional["Code"]:
        """A map another process reported with to_json, or None for anything else. A cache whose
        value a child process computes records the child's code, which ran, not its own."""
        if not isinstance(data, dict):
            return None
        modules, files, search = data.get("modules"), data.get("files", {}), data.get("search", [])
        if not isinstance(modules, dict) or not isinstance(files, dict) or \
                not isinstance(search, list) or \
                not all(isinstance(k, str) and isinstance(v, str) for k, v in modules.items()):
            return None
        return cls(modules, {k: v for k, v in files.items()
                             if isinstance(k, str) and isinstance(v, str) and os.path.isabs(v)},
                   [p for p in search if isinstance(p, str)])


_PYTHON = "<python>"
# guards _MODS, _SITES and _LAST. The site memos (_RECORD_DIGESTS, _PARSED, _ROWS) are written
# without it too (would_load, CodeMaps.holds): each entry is checked against its stats when read,
# so a race costs a parse, never a wrong answer
_CODE_LOCK = forksafe.fresh(threading.Lock())
# name -> (module's spec, identity or None). The spec is held, so its address names it: a reload
# or a re-import makes a new spec, and the memo misses even where the module object is the same
_MODS: Dict[str, Tuple[object, Optional[str], Optional[str]]] = {}   # ... and the module's file
# site dir -> _site_identity's answer for this process's loaded modules
_SITES: Dict[str, Optional[tuple]] = {}
# (entry, scope) -> (frozenset of (name, id(spec)) of the modules then loaded, Code or None), for
# the _LAST_SCOPES scopes asked last: a caller that makes a scope per call must not grow it
_LAST: Dict[tuple, Tuple[frozenset, Optional["Code"]]] = {}
_LAST_SCOPES = 8
_SETTLED: set = set()                   # directories on module paths with no symlink moved


def _site_dir(path: str) -> Optional[str]:
    """The site-packages (or dist-packages) directory a file was installed in, if any."""
    parts = path.split(os.sep)
    for i in range(len(parts) - 1, 0, -1):
        if parts[i] in ("site-packages", "dist-packages"):
            return os.sep.join(parts[:i + 1])
    return None


def _site_identity(site: str, fresh: Optional[dict] = None) -> Optional[tuple]:
    """(identity, newest ctime of the files it rests on, each distribution's (dist-info name,
    RECORD stat, direct_url.json stat or None), whether every RECORD held still while it was
    read) of a site directory, or None when a distribution there has no RECORD (an egg, a Debian
    package), so its modules count by their own files.

    The identity names the importable content the site's distributions installed: the files each
    RECORD lists with their sha256 that stay inside the site directory and are neither under a
    ``*.dist-info/`` directory nor bytecode (_importable). So it is the same for two venvs that
    installed the same wheels, though each console script's first line names its own venv's
    python and each distribution's metadata (direct_url.json, INSTALLER) can differ. An editable
    distribution is left out (_parse_record): its code lives in a source tree, whose modules code()
    names by their files' digests, so the identity does not move when an editable install of the
    same tree is made again or elsewhere. A distribution whose RECORD changed while it was read is
    left out as well, with its RECORD stat None, so its files count by their own digests and
    nothing read for the site is kept. Each distribution's part is kept by the stats of the files
    its parse read, in memory and on disk (_record_digest), so a later process parses no RECORD.
    Which installed module a site's identity names, and how, is _as_recorded's rule.

    The process keeps the answer for its loaded modules, whose files were read when they loaded;
    ``fresh`` (a dict for one check) reads the directory as it is now, as an import now would."""
    memo = _SITES if fresh is None else fresh
    if site in memo:
        return memo[site]
    out = None
    try:
        parts, newest, recs, whole = [], 0, [], True
        for name in sorted(os.listdir(site)):
            if name.endswith(".egg-info") or name.endswith(".egg"):
                raise FileNotFoundError(name)
            if name.endswith(".dist-info"):
                sig = stat_sig(os.stat(os.path.join(site, name, "RECORD")))
                url = file_sig(os.path.join(site, name, "direct_url.json"))
                newest = max(newest, sig[4], 0 if url is None else url[4])
                try:
                    part = _record_digest(site, name, sig, url)
                except Changing:
                    recs.append((name, None, None))
                    whole = False
                    continue
                recs.append((name, sig, url))
                if part != _NOTHING:
                    parts.append(part)
        h = hashlib.sha256()
        for part in sorted(parts):
            h.update(f"{part}\n".encode())
        out = ("site:" + h.hexdigest()[:32], newest, tuple(recs), whole)
    except OSError:
        out = None
    memo[site] = out
    return out


# A site directory's identity is made of one digest per distribution, kept for this user's later
# processes so that none parses a RECORD again: <site>/<name>.dist-info at the stats of its RECORD
# and its direct_url.json -> the digest of the importable files that RECORD lists, or _NOTHING.
# Beside it, one shard per site directory each: an installed module's file (its path below the
# site directory) at its stat and the site's identity -> the sha256 the identity covers it by
# (_FINDER for a finder) or _UNCOVERED (_as_recorded), and the same file under the site's identity
# -> the sha256 its RECORD lists for it (or _FINDER, _UNCOVERED), so that a file another venv
# linked again costs a hash and no parse. None of them is written, nor marked used, by a process
# that keeps nothing (_DiskMemo._shard, put_in).
_RECORDS = _DiskMemo("site")
_SITE_FILES = _DiskMemo("site-files", prune=False)
_SITE_HASHES = _DiskMemo("site-hashes", prune=False)
_NOTHING = hashlib.sha256(b"").hexdigest()      # an editable distribution, or one with no such file
_FINDER = hashlib.sha256(b"rsi_core.identity: an editable install's finder").hexdigest()
_UNCOVERED = hashlib.sha256(b"rsi_core.identity: no sha256 a non-editable RECORD lists").hexdigest()
_NO_FILE = (-1, -1, -1, -1, -1)                 # the stat key of a file that is not there
# (site, dist-info) -> ((RECORD sig, direct_url.json sig or None), digest)
_RECORD_DIGESTS: Dict[Tuple[str, str], Tuple[tuple, str]] = {}
# (site, dist-info) -> ((RECORD sig, direct_url.json sig or None), files, editable): what
# _record_digest parsed, for _site_rows to use rather than parse again; dropped at each flush
_PARSED: Dict[Tuple[str, str], Tuple[tuple, Dict[str, str], bool]] = {}
# site dir -> (its distributions as _site_identity lists them, each importable file -> (the sha256
# hashes non-editable RECORDs list for it, whether an editable install lists it as its finder),
# whether every file the parses read had settled)
_ROWS: Dict[str, Tuple[tuple, Dict[str, Tuple[Tuple[str, ...], bool]], bool]] = {}


def _record_rows(text: str) -> Iterable[Tuple[str, str]]:
    """(path, hash) of each row of a RECORD, a CSV file of path, hash and size. A row with no
    quote, which is nearly every one, is split by hand, which is about three times as fast as the
    csv module (treewalk.parse_record_rows)."""
    return treewalk.parse_record_rows(text)


def _importable(path: str) -> Optional[str]:
    """A RECORD path, normalized, when it names a file its distribution installed in the site
    directory for an import to find; None for a file it put elsewhere (a console script in bin/,
    whose first line names the venv's python), its own metadata (``*.dist-info/``: INSTALLER,
    direct_url.json, the RECORD itself) and bytecode (``__pycache__/``, compiled from the source
    beside it)."""
    norm = posixpath.normpath(path)
    if norm.startswith("/") or norm == ".." or norm.startswith("../"):
        return None
    parts = norm.split("/")
    if "__pycache__" in parts or any(p.endswith(".dist-info") for p in parts):
        return None
    return norm


def _read_held(path: str, sig: Optional[Sig], text: bool) -> Optional[object]:
    """The bytes (or text) of the file at path, which must have stat ``sig`` when it is opened and
    still when it has been read, from the same descriptor; None for no file where ``sig`` is None.
    Raises :class:`Changing` for another file, or one that changed during the read."""
    try:
        f = open(path, encoding="utf-8", errors="surrogateescape", newline="") if text \
            else open(path, "rb")
    except FileNotFoundError:
        if sig is None:
            return None
        raise Changing(f"{path}: gone since it was listed") from None
    with f:
        opened = stat_sig(os.fstat(f.fileno()))
        data = f.read() if text else f.read(1 << 16)
        after = stat_sig(os.fstat(f.fileno()))
    if opened != sig or after != sig:
        raise Changing(f"{path}: changed since it was listed")
    return data


def _parse_record(site: str, name: str, sig: Sig, url: Optional[Sig]
                  ) -> Tuple[str, Dict[str, str], bool]:
    """(digest, each importable file -> its hash as the RECORD writes it, editable) for the
    distribution whose metadata is ``<site>/<name>``, from its RECORD and its direct_url.json,
    which must have stats ``sig`` and ``url`` (None: not there) before and after each is read
    (_read_held). The digest is over the importable files, sorted, or _NOTHING for an editable
    distribution, which its direct_url.json says (``"editable": true``) or the ``__editable__*``
    files its RECORD lists do. Raises OSError, and :class:`Changing` when either file is not the
    file of that stat throughout its read."""
    meta = os.path.join(site, name)
    text = _read_held(os.path.join(meta, "RECORD"), sig, True)
    raw = _read_held(os.path.join(meta, "direct_url.json"), url, False)
    files: Dict[str, str] = {}
    editable = False
    for path, hashed in _record_rows(text):
        if posixpath.basename(path).startswith("__editable__"):
            editable = True
        norm = _importable(path)
        if norm is not None:
            files[norm] = hashed
    if not editable and raw is not None:
        try:
            info = json.loads(raw).get("dir_info")
            editable = isinstance(info, dict) and info.get("editable") is True
        except (ValueError, AttributeError):
            pass                # not PEP 610's: an ordinary install
    if editable or not files:
        return _NOTHING, files, editable
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(f"{path}\0{files[path]}\n".encode("utf-8", "surrogateescape"))
    return h.hexdigest(), files, editable


def _record_digest(site: str, name: str, sig: Sig, url: Optional[Sig]) -> str:
    """_parse_record's digest for a distribution whose RECORD and direct_url.json have stats
    ``sig`` and ``url``, kept by both stats in memory and on disk once both files have settled.
    Raises OSError, and :class:`Changing` (_parse_record)."""
    rests = (sig, url)
    hit = _RECORD_DIGESTS.get((site, name))
    if hit is not None and hit[0] == rests:
        return hit[1]
    began = time.time_ns()
    key = sig + (url or _NO_FILE)
    got = _RECORDS.get_in(site, name, key)
    if got is None:
        got, files, editable = _parse_record(site, name, sig, url)
        _PARSED[(site, name)] = (rests, files, editable)
        if not _settled_since(sig, began) or (url is not None and not _settled_since(url, began)):
            return got          # a second write in the same clock tick would keep the stat
        _RECORDS.put_in(site, name, key, got)
    _RECORD_DIGESTS[(site, name)] = (rests, got)
    return got


def _site_rows(site: str, recs: tuple
               ) -> Optional[Tuple[Dict[str, Tuple[Tuple[str, ...], bool]], bool]]:
    """(each importable file the distributions ``recs`` of a site list, whether every file read
    for them had settled) (_ROWS), parsed once per process while their stats hold, from what
    _record_digest parsed when it did; None when a file a parse reads changed since it was
    listed. Only a sha256 that a non-editable RECORD lists vouches for a file's bytes; a file an
    editable install lists counts only as its finder (``__editable__*``). A distribution left out
    of the identity (its RECORD stat None) lists nothing."""
    hit = _ROWS.get(site)
    if hit is not None and hit[0] == recs:
        return hit[1], hit[2]
    began = time.time_ns()
    rows: Dict[str, Tuple[Tuple[str, ...], bool]] = {}
    try:
        for name, sig, url in recs:
            if sig is None:
                continue
            parsed = _PARSED.pop((site, name), None)
            files, editable = parsed[1:] if parsed is not None and parsed[0] == (sig, url) \
                else _parse_record(site, name, sig, url)[1:]
            for path, hashed in files.items():
                hashes, finder = rows.get(path, ((), False))
                if editable:
                    finder = finder or posixpath.basename(path).startswith("__editable__")
                elif hashed.startswith("sha256="):
                    hashes += (hashed,)     # a file two distributions list: either's bytes
                rows[path] = (hashes, finder)
    except OSError:
        return None
    settled = all(sig is not None and _settled_since(sig, began) and
                  (url is None or _settled_since(url, began)) for _, sig, url in recs)
    _ROWS[site] = (recs, rows, settled)
    return rows, settled


def _below(path: str, site: str) -> str:
    """A file's path below its site directory, as a RECORD spells it."""
    return posixpath.normpath(path[len(site) + 1:].replace(os.sep, "/"))


def _installed_name(ident: str, rel: str, sha: str) -> str:
    """The name of the installed module at ``rel`` below a site directory of identity ident whose
    bytes have sha256 ``sha`` (_FINDER for a finder): the site's identity, which covers the other
    files the module may load (torch's shared libraries), with the file's own path, since two
    venvs whose .pth files or search paths pick different files of the same wheels run different
    code, and with its bytes, since two distributions may list the same path with different ones
    (clang and libclang both install clang/cindex.py)."""
    return "site:" + hashlib.sha256(f"{ident}\0{rel}\0{sha}".encode("utf-8", "surrogateescape")
                                    ).hexdigest()[:32]


def _listed(hashes: Tuple[str, ...], finder: bool) -> Optional[str]:
    """What _SITE_HASHES keeps for a file with this row of _site_rows: _FINDER, _UNCOVERED, or
    the sha256 in hex that its RECORD lists; None for two different ones, of which _as_recorded
    keeps the one the file's bytes match."""
    if finder:
        return _FINDER
    if not hashes:
        return _UNCOVERED
    if len(set(hashes)) > 1:
        return None
    return _hex(hashes[0])


_URLSAFE = str.maketrans("-_", "+/")


def _hex(hashed: str) -> str:
    """The sha256 in hex of a RECORD's ``sha256=<urlsafe base64>``, or _UNCOVERED for a bad one."""
    try:
        raw = binascii.a2b_base64(hashed[len("sha256="):].translate(_URLSAFE) + "==")
    except ValueError:
        return _UNCOVERED
    return raw.hex() if len(raw) == 32 else _UNCOVERED


def _as_recorded(path: str, st: os.stat_result, site: str, named: tuple) -> Optional[str]:
    """The sha256 by which the site's identity (``named``, from _site_identity) covers the
    installed file at ``path`` (stat ``st``), or None when it does not cover it. A module there
    that it covers is named by the site's identity with its path and that sha256
    (_installed_name), and one it does not by its own digest. It covers a file whose bytes have
    the sha256 that a non-editable distribution's RECORD lists for it, and an editable install's
    finder module (``__editable___*_finder.py``, by _FINDER). A finder needs no naming of its own,
    although it holds its tree's path: what it decides is which file a module is found in, and
    each module's own file is recorded (:attr:`Code.files`) and named. Every other file there is
    named by its digest: one no RECORD lists (dropped there by hand), one listed with no hash or by
    an editable install, and one whose bytes differ from what its RECORD lists, which an edit by
    hand or a RECORD left from an earlier install leaves.

    The file is hashed, because neither its ctime nor its RECORD's can tell: uv links each file of
    a wheel into every venv from its cache, and making a link moves the file's ctime, so nearly
    every installed file is younger than its RECORD on a box with many venvs (483 of the 489 that
    a KernelScope serve and the KernelBox MCP app load). The answer is kept by the
    file's stat and the site's identity, in memory and on disk, so a later process reads no RECORD
    and hashes no file for it, and this runs once per module per process (``_MODS``,
    ``_AT``). The sha256 its RECORD lists is kept by the site's identity too, so a file
    whose stat a new link moved costs one hash and no parse. Nothing is kept for a site whose
    RECORDs did not all hold still while they were read (``named[3]``).

    Raises OSError, and :class:`Changing` when the file's stat moved from ``st`` before or while
    it was hashed (another venv's link from uv's cache, or a write), so that the caller judges it
    again at its new stat rather than by bytes that ``st`` does not describe."""
    sig = stat_sig(st)
    rel = _below(path, site)
    ident, whole = named[0], named[3]
    got = _SITE_FILES.get_in(site, rel, sig + (ident,))
    if got is not None:
        return None if got == _UNCOVERED else got
    began = time.time_ns()
    want = _SITE_HASHES.get_in(site, rel, (ident,))
    hashes: Tuple[str, ...] = ()
    keep = False                # whether the rows read here may be kept by the site's identity
    if want is None:
        built = _site_rows(site, named[2])
        if built is None:
            return None
        hashes, finder = built[0].get(rel, ((), False))
        want, keep = _listed(hashes, finder), built[1] and whole
        if want is not None and keep:
            _SITE_HASHES.put_in(site, rel, (ident,), want)
    if want in (_FINDER, _UNCOVERED):
        out = None if want == _UNCOVERED else want
    else:
        now, sha = _hash(path)
        if now != sig:
            raise Changing(f"{path}: changed since its stat")
        if want is not None:
            out = sha if sha == want else None
        else:
            # two distributions list it (clang and libclang both install clang/cindex.py): the
            # one its bytes match is kept, so a later file with the other's bytes only misses
            out = sha if any(_hex(h) == sha for h in hashes) else None
            if out is not None and keep:
                _SITE_HASHES.put_in(site, rel, (ident,), sha)
    if _settled_since(sig, began) and whole:
        _SITE_FILES.put_in(site, rel, sig + (ident,), _UNCOVERED if out is None else out)
    return out


def _flush_site() -> None:
    """Write what this process added to the site memos (_RECORDS, _SITE_FILES, _SITE_HASHES), and
    drop the parses _site_rows did not take."""
    _RECORDS.flush()
    _SITE_FILES.flush()
    _SITE_HASHES.flush()
    _PARSED.clear()


# ---------------------------------------------------------------------------------------------
# Which bytecode each module's import ran

# How each loader made its latest code, kept by the import watch that the first import of rsi_core
# starts (_import_watch.how_made), and the get_code the watch wrapped
_WATCHED = _import_watch.WATCHED

# _judged_stale's answer when it had to compare a source: (source sig, bytecode sig) -> stale.
# It is kept in memory only, so no process trusts another's comparison.
_BYTECODE: Dict[Tuple[Sig, Sig], bool] = {}


def _stamps(head: bytes, sig: Sig) -> bool:
    """Whether a timestamp bytecode header names a source of this size and mtime second."""
    return (int.from_bytes(head[8:12], "little"), int.from_bytes(head[12:16], "little")) == \
        ((sig[3] // 1_000_000_000) & 0xFFFFFFFF, sig[2] & 0xFFFFFFFF)


def _judged_stale(path: str, sig: Sig, head: bytes, written: Optional[Sig],
                  cached: Optional[str] = None, compare: bool = True,
                  installed: bool = False) -> bool:
    """Whether bytecode with this header, written as stat ``written``, runs other code than the
    source ``path`` (stat ``sig``) compiles to. Its header still matches the source's size and
    mtime when an edit kept them, but no tool can set the source's ctime back to before the
    bytecode was written. A ctime after the bytecode's also comes from a chmod or a hard link, so
    then the source is compiled and compared with the bytecode, which must still be the file at
    ``cached`` (the source's bytecode path when None), unless the import watch judged it as it was
    read or noted (_import_watch.VERDICTS). ``written`` None means it is not there to compare, and
    ``compare`` False (bytecode of rewritten code, pytest's) that it cannot be, so such bytecode
    passes only when written after the source's ctime. Bytecode written after the source's ctime
    passes unread, so two limits remain, as on main: an edit that keeps the size and the second of
    the mtime and lands during the compile that writes the bytecode (an import compiles the source
    before it writes the bytecode), and stale bytecode touched by hand after the edit. Hash
    bytecode is never stale when the import checked it against the source's hash, which it does
    for checked bytecode unless --check-hash-based-pycs is "never", and for any with "always".
    ``installed`` is for an installed file whose bytes are what its RECORD lists (_as_recorded):
    bytecode older than its ctime is then stale only by a verdict the import watch made as it read
    or noted the file (fresh bytecode), and is never compiled and compared, because uv's links
    from its cache move the ctime of nearly every installed file past its bytecode's, and a
    compile each would cost cold code() over half a second (476 of a serve's 489 installed
    modules)."""
    if len(head) < 16 or head[:4] != importlib.util.MAGIC_NUMBER:
        return False            # not bytecode the import runs: it compiles the source
    flags = int.from_bytes(head[4:8], "little")
    if flags & 0b1:
        checks = getattr(_imp, "check_hash_based_pycs", "default")
        if checks != "never" and (flags & 0b10 or checks == "always"):
            return False
    elif not _stamps(head, sig):
        return False            # out of date by its own stamp: the import compiles the source
    if written is None:
        return True
    if written[3] >= sig[4]:
        return False            # written after the source last changed
    if installed:
        key = (sig, written)
        return _import_watch.VERDICTS.get(key, _BYTECODE.get(key, False))
    if not compare:
        return True
    # the source changed after the bytecode was written, or only its mode or links did (chmod,
    # a hard link, a Debian package whose bytecode is older than its unpacked source): the
    # bytecode is stale only if it is not what the source compiles to now. The code objects are
    # compared, not marshal's bytes, which differ between writers in reference flags alone.
    key = (sig, written)
    if key not in _BYTECODE:
        stale = _import_watch.VERDICTS.get(key)     # judged as the import read it
        _BYTECODE[key] = _compared(path, sig, written, cached) if stale is None else stale
    return _BYTECODE[key]


def _compared(path: str, sig: Sig, written: Sig, cached: Optional[str]) -> bool:
    """Whether the bytecode file at ``cached`` (the source's bytecode path when None), which must
    still be the file of stat ``written``, holds other code than the source ``path`` (stat
    ``sig``) compiles to. Its time is the step ``identity:compared`` (rsi_core.spans), one per call,
    so an op's timings say what judging bytecode by compiling its source cost it."""
    t0 = time.monotonic()
    try:
        return _code_differs(path, sig, written, cached)
    finally:
        spans.add("identity:compared", (time.monotonic() - t0) * 1000)


def _code_differs(path: str, sig: Sig, written: Sig, cached: Optional[str]) -> bool:
    """:func:`_compared`'s verdict, untimed."""
    try:
        cached = cached or importlib.util.cache_from_source(path)
        with open(cached, "rb") as f:
            if stat_sig(os.fstat(f.fileno())) != written:
                return True             # replaced since: not the file that ran
            bytecode = f.read()
        with open(path, "rb") as f:
            if stat_sig(os.fstat(f.fileno())) != sig:
                return True             # changed since it was judged: what ran is not known
            text = f.read()
    except (OSError, ValueError, NotImplementedError):
        return True
    try:
        return marshal.loads(bytecode[16:]) != _import_watch.compiled(text, path)
    except (SyntaxError, ValueError, EOFError, TypeError):
        return True


def _judged_made(path: str, sig: Sig, how: tuple, compare: bool = True,
                 installed: bool = False) -> bool:
    """Whether code made as the import watch recorded (``how``) is stale for this source."""
    if how[0] == "source":
        return False
    return how[0] != "bytecode" or \
        _judged_stale(path, sig, how[2], how[1], compare=compare, installed=installed)


def _on_disk(cached: str) -> Optional[Tuple[bytes, Sig]]:
    """(header, stat signature) of the bytecode file at cached, or None when there is none."""
    try:
        with open(cached, "rb") as f:
            return f.read(16), stat_sig(os.fstat(f.fileno()))
    except (OSError, ValueError):
        return None


def _absent_since(path: str, limit: int) -> bool:
    """Whether no file can have been at path since limit: the nearest directory on its way that
    exists has had no entry added, removed or renamed since then."""
    d = os.path.dirname(path)
    while True:
        try:
            st = os.stat(d)
        except FileNotFoundError:
            if os.path.dirname(d) == d:
                return False
            d = os.path.dirname(d)
            continue
        except (OSError, ValueError):
            return False
        return st.st_ctime_ns < limit       # the ctime: an mtime can be set ahead (a tar)


def _stale_bytecode(path: str, sig: Sig, start: Optional[int] = None, module=None,
                    installed: bool = False) -> bool:
    """Whether the code that runs for source ``path`` (stat ``sig``) differs from what the source
    compiles to now, because it comes from a cached bytecode file written before the source last
    changed (_judged_stale). With no ``module`` it is the code an import would run now, so the
    file there now is judged. For a module this process loaded (``module``, in a process that
    started at ``start``) it is the code its import ran, which the import watch recorded, for an
    import of the standard finders and for pytest's assertion rewriter.

    A module imported before the watch began has no record, but the watch noted its bytecode
    file as the watch began, with its stat (_import_watch.BEFORE) and header (NOTED). Processes
    that start together compile the same modules, and each replaces the bytecode file the others
    ran, so the noted file is judged, whatever is there later. When it has to be compared with
    its source, it is compared only while it is still that file, unless the watch judged it as
    it noted it (fresh bytecode). A file noted by its stat alone (one it could not read) is
    judged only while it is still that file, and one that changed while it was noted is stale.
    With none there when the watch began, the import compiled the source, unless the nearest
    directory on its way that existed then had changed shortly before (_import_watch.ABSENT),
    when one may have been removed. That leaves one window: bytecode another process rewrote or
    removed between this module's import and the watch's start. A module the watch did not note
    is judged by a file older than the watch only, and with none there now only while nothing on
    its way changed since a moment before the watch began. A module loaded by any other loader
    counts by its source's own ctime only (_file_identity). ``installed`` (_judged_stale's) keeps
    every check of the record, which reads no file but a bytecode file the watch did not note, and
    compiles nothing."""
    if not path.endswith(".py"):
        return False
    if module is None or start is None:
        try:
            cached = importlib.util.cache_from_source(path)
        except (ValueError, NotImplementedError):
            return False         # none: the import compiles the source
        got = _on_disk(cached)
        return got is not None and _judged_stale(path, sig, got[0], got[1], cached,
                                                 installed=installed)
    spec = getattr(module, "__spec__", None)
    if spec is None and getattr(module, "__name__", None) == "__main__":
        return False             # a script: the interpreter compiled its source
    loader = getattr(spec, "loader", None)
    how = _import_watch.how_made(loader)
    if how is not None:
        return _judged_made(path, sig, how, installed=installed)
    compare = True
    cached = _import_watch.rewriter_pyc(loader, path)
    if cached is not None:
        _import_watch.watch_pytest()
        how = _import_watch.PYTEST.get(path) or _import_watch.PYTEST.get(os.path.normpath(path))
        if how is not None:
            return _judged_made(path, sig, how, compare=False, installed=installed)
        if not cached:
            return True
        compare = False          # its bytecode holds rewritten code, which no compile matches
    elif _WATCHED is not None and getattr(type(loader), "get_code", None) is _WATCHED:
        try:
            cached = importlib.util.cache_from_source(path)
        except (ValueError, NotImplementedError):
            return False
    else:
        return False             # a loader of its own, which the watch does not see
    noted = _import_watch.BEFORE.get(cached)
    if noted is not None:
        head = _import_watch.NOTED.get(cached)
        if head is not None:
            return _judged_stale(path, sig, head, noted, cached, compare, installed)
        got = _on_disk(cached)
        if got is None or got[1] != noted:
            return True          # changed since the watch began: maybe not the file it ran
    elif cached in _import_watch.ABSENT:
        # none there when the watch began: the import compiled the source, unless the nearest
        # directory on its way changed shortly before, when one may have been removed
        return not _import_watch.ABSENT[cached]
    else:
        got = _on_disk(cached)
        # not noted (a module the watch's start did not see, or a copy of the watch that keeps
        # no ABSENT): in a process that writes bytecode its import wrote one, so it was removed
        # since, unless nothing on its way changed since a moment before the watch began; under
        # -B that alone says the import compiled the source
        limit = (_import_watch.STARTED or start) - RACY_NS
        if got is None:
            return not _absent_since(cached, limit)
        if got[1][4] >= limit:
            return True
    return _judged_stale(path, sig, got[0], got[1], cached, compare, installed)


def _file_identity(path: str, start: Optional[int], fresh: Optional[dict] = None,
                   module=None) -> Optional[str]:
    """A module file's identity: its site directory's, with its path there and its bytes, while
    that covers it (_as_recorded, _installed_name), else its digest. With ``start`` (a loaded
    module, ``module``) nothing it names, nor a symlink on its way, may have changed since the
    process started, or the bytes there now may not be the bytes that were loaded. An installed
    file whose ctime alone moved since then, with more than one link and an older mtime, still
    counts by its RECORD while it holds its bytes, because another venv's install linking it from
    uv's cache moves its ctime and writes nothing. A link made while it is judged has it judged
    again at its new stat, and :class:`Changing` is raised when its stat moved under each of
    three judgings: that answer holds for that moment only, so no caller may keep it. None too
    when the code that runs, or would run, comes from bytecode older than the source, or which
    code that is cannot be known (_stale_bytecode: a reload, a file that changed while the watch
    noted it). A loaded installed
    module's bytecode is judged by the watch's record and verdicts alone, without a compile
    (_judged_stale's ``installed``), and an installed module this process has not loaded by its
    source's bytes alone."""
    if start is not None and not links_settled(path, start - RACY_NS, _SETTLED):
        return None
    site = _site_dir(path)
    if fresh is None and start is None:
        fresh = {}
    named = None if site is None else _site_identity(site, None if start is not None else fresh)
    if named is not None:
        if start is not None and named[1] >= start - RACY_NS:
            return None         # an install or an upgrade since the process started
        for _ in range(3):
            try:
                st = os.stat(path)
                covered = _as_recorded(path, st, site, named)
                break
            except Changing:
                continue        # a link or a write after the stat: judged at the stat it has now
            except OSError:
                return None
        else:
            raise Changing(f"{path}: changed while it was judged, three times")
        if start is not None and st.st_ctime_ns >= start - RACY_NS and not (
                covered and st.st_nlink > 1 and st.st_mtime_ns < start - RACY_NS):
            return None
        if covered is not None:
            # the code that ran must be the code of those bytes: the watch's record decides, as
            # for any other file (a reload, a stale noted file, fresh stale bytecode), without a
            # compile (_judged_stale's installed)
            if start is not None and module is not None and \
                    _stale_bytecode(path, stat_sig(st), start, module, installed=True):
                return None
            return _installed_name(named[0], _below(path, site), covered)
        # not what a RECORD lists: named by its bytes, as a file outside site-packages is
    try:
        sig, sha = _stat_digest(path, False)
    except OSError:
        return None
    if (start is not None and sig[4] >= start - RACY_NS) or \
            _stale_bytecode(path, sig, start, module):
        return None
    return sha[:32]


def _module_file(m) -> Optional[str]:
    """The file a module's code came from, or None for one with no file of its own (builtin,
    frozen, a namespace package), which the interpreter's identity covers."""
    spec = getattr(m, "__spec__", None)
    origin = getattr(spec, "origin", None) if spec is not None else getattr(m, "__file__", None)
    if not isinstance(origin, str) or origin in ("built-in", "frozen") or \
            (spec is not None and not spec.has_location):
        return None
    archive = getattr(getattr(m, "__loader__", None), "archive", None)
    if isinstance(archive, str):
        return archive
    # a module object made at run time with a relative name for its file (torch.ops) has none
    # of its own: its package's file counts
    return origin if os.path.isabs(origin) else None


def _python_identity() -> Optional[str]:
    try:
        exe = digest(os.path.realpath(sys.executable))
    except OSError:
        return None
    return hashlib.sha256(f"{sys.version}\0{exe}".encode()).hexdigest()[:32]


def code(entry: bool = True, scope: Optional[Callable[[str], bool]] = None) -> Optional[Code]:
    """The identity of the code this process loaded, or None when it cannot be known: a module's
    file changed after the process started (an edit in a dev checkout), a module ran bytecode
    older than its source, or which bytecode it ran cannot be known (_stale_bytecode), or the
    platform cannot say when the process started. A persisted entry made by this code holds this
    map, and a later process serves it only while every module in it is the same for that
    process too (:meth:`Store.get`). ``entry=False`` leaves out the module the process was
    started with, a script or a module run with -m (a console script, a test runner), before it
    is judged, so it cannot make the map unknown either. It is the caller's word that its values
    do not depend on that module, which differs between a server, a command and a worker that
    share a store (``Store(code_of=lambda: code(entry=False))``).

    ``scope``, a test of a module's file path, leaves out every module whose file fails it, as if
    this process had not loaded it. A cache whose computation can run only part of the process's
    code (a unit that may import nothing but rsi_core, root rule 1) is then named by that part
    alone, so an edit to another unit's module, or a module that other code made at run time,
    neither misses its entries nor makes its code unknown. Like ``entry=False``, it is the
    caller's word. A module with no file of its own counts through the interpreter's identity,
    which every map holds. A module inside the scope is judged as in the whole map, by the
    bytecode its import ran."""
    items = list(sys.modules.items())
    seen = _seen(items)
    with _CODE_LOCK:
        key = (entry, scope)
        last = _LAST.get(key)
        if last is not None and last[0] == seen:
            return last[1]
        # working out the map can load modules (the daily sweep's subprocess, a lazy import in
        # the stdlib), and a map that leaves them out differs from the one every later call
        # makes, so it is taken again until it names everything then loaded
        for _ in range(3):
            out, settled = _loaded(items, entry, scope)
            items = list(sys.modules.items())
            now = _seen(items)
            if now == seen:
                break
            seen = now
        else:
            settled = False             # still changing (another thread importing): not kept
        if settled:
            _LAST.pop(key, None)
            while len(_LAST) >= _LAST_SCOPES:
                del _LAST[next(iter(_LAST))]
            _LAST[key] = (seen, out)
        return out


def unknown_modules() -> List[Tuple[str, Optional[str]]]:
    """The loaded modules that make :func:`code` None, each with its file: after a call of ``code``
    that answered None, the modules it judged unknown that are still loaded, each by the name
    sys.modules holds it under (a test's guard names them and drops them by that name, so a worker
    whose caches went quiet says which module did it)."""
    with _CODE_LOCK:
        held = {id(_key(m)): name for name, m in list(sys.modules.items())}   # one held under an alias is still loaded
        return sorted((held[id(memo[0])], memo[2]) for memo in _MODS.values()
                      if memo[1] is None and id(memo[0]) in held)


def _seen(items) -> frozenset:
    """Which modules ``items`` holds, each by its name and its key's address (see _MODS)."""
    return frozenset((name, id(_key(m))) for name, m in items)


def _key(m) -> object:
    """What names a loaded module in _MODS and _LAST: its spec, or the module itself when it has
    none (a module made by hand, runpy's), so that one replaced by another is judged again
    rather than sharing None with every other such module."""
    spec = getattr(m, "__spec__", None)
    return m if spec is None else spec


def _loaded(items, entry: bool,
            scope: Optional[Callable[[str], bool]] = None) -> Tuple[Optional[Code], bool]:
    """(the map of the loaded modules ``items``, without the entry module unless ``entry``, and
    of those in ``scope`` only when one is given, or None when one of them cannot be known;
    whether that answer holds while the same modules stay loaded, which it does not while a
    module's import is still running). ``_CODE_LOCK`` held."""
    start = process_start_ns()
    if start is None:
        return None, True
    python = _python_identity()
    if python is None:
        return None, True
    modules: Dict[str, str] = {_PYTHON: python}
    files: Dict[str, str] = {}
    main = sys.modules.get("__main__")
    settled = True
    for name, m in items:
        if m is main and (name != "__main__" or not entry):
            continue                # an alias (multiprocessing's __mp_main__), or left out
        spec, key = getattr(m, "__spec__", None), _key(m)
        if isinstance(getattr(spec, "name", None), str) and spec.name != name:
            # run with -m, or a module that put another in its place
            # (sys.modules[__name__] = other, os.path): named as an import of its
            # code would find it, so another process can check it
            name = spec.name
            if name in modules:
                continue
        memo = _MODS.get(name)
        if memo is None or memo[0] is not key:
            path = _module_file(m)
            if scope is not None and path is not None and not scope(path):
                continue            # out of scope: its identity is never asked
            # whether its import is still running, read before it is judged: an import that
            # ends during the judging may have been judged before its record was made. A module
            # being reloaded is unknown (its record will say so once the reload makes its code)
            reloading = name in getattr(importlib, "_RELOADING", ())
            running = getattr(spec, "_initializing", False) is True or reloading
            changing = False
            try:
                ident = None if reloading else \
                    "" if path is None else _file_identity(path, start, module=m)
            except Changing:
                ident, changing = None, True
            memo = (key, ident, path)
            if running or changing:
                # its import is still running, so how it ran is not known yet, or its file kept
                # changing as it was judged (other venvs' links): the next call judges it again
                settled = False
            else:
                _MODS[name] = memo
        elif scope is not None and memo[2] is not None and not scope(memo[2]):
            continue
        if memo[1] is None:
            out = None
            break
        if memo[1]:
            modules[name], files[name] = memo[1], memo[2]
    else:
        out = Code(modules, files, [p for p in sys.path if isinstance(p, str)])
    _DISK.flush()
    _flush_site()
    return out, settled


def _search_locations(package: str, memo: Optional[dict] = None):
    """Where a package's submodules are found, without importing it: its __path__ when loaded.
    ``memo`` keeps each package's answer for one check, so a map that names a hundred modules
    of a package this process has not loaded finds that package once, not once for each."""
    if memo is not None and ("where", package) in memo:
        return memo[("where", package)]
    m = sys.modules.get(package)
    if m is not None:
        where = getattr(m, "__path__", None)
    else:
        spec = _find_spec(package, located=False, memo=memo)
        where = None if spec is None else spec.submodule_search_locations
    if memo is not None:
        memo[("where", package)] = where
    return where


def _find_spec(name: str, located: bool = True, memo: Optional[dict] = None):
    """The spec an import of ``name`` would find now, asking each finder on sys.meta_path as the
    import system does (an editable install's finder too), without importing anything. None when
    there is none, or (``located``) it has no file of its own. ``memo`` is one check's
    (_search_locations)."""
    parent, _, _ = name.rpartition(".")
    where = _search_locations(parent, memo) if parent else None
    if parent and where is None:
        return None
    for finder in list(sys.meta_path):
        find = getattr(finder, "find_spec", None)
        if find is None:
            continue
        try:
            # one check hands the PathFinder only the directories that may hold the name
            spec = find(name, _narrowed(name, where, memo)
                        if memo is not None and finder is importlib.machinery.PathFinder
                        else where)
        except (ImportError, ValueError, TypeError, AttributeError, KeyError):
            return None         # a namespace package under a parent that is not loaded
        if spec is not None:
            return spec if not located or (spec.has_location and isinstance(spec.origin, str)) \
                else None
    return None


def _check_sig(path: str, memo: dict) -> Optional[Sig]:
    """file_sig of a directory one check (``memo``) searches or reads a module in, taken once,
    before the check lists it, asks its finder, has a finder look in it or reads a file there,
    and the stat every part of the check's answer that rests on that directory records. So a
    file made there while the check runs moves a stat the answer rests on, whichever module's
    part read the directory first, and the next check works that part out again."""
    key = ("sig", path)
    if key not in memo:
        memo[key] = file_sig(path)
    return memo[key]


def _listing(entry: str, memo: dict) -> Optional[Tuple[frozenset, Tuple[str, ...]]]:
    """(the names directory ``entry`` holds now, each in lower case, and the suffixes its finder
    loads), taken once per check (``memo``), while the import system searches that entry with
    the standard FileFinder; None for any other entry (a zip file, an editable install's hook, a
    finder of its own, or a directory no import has searched yet), which _narrowed keeps."""
    key = ("names", entry)
    if key in memo:
        return memo[key]
    out = None
    finder = sys.path_importer_cache.get(entry)
    if type(finder) is importlib.machinery.FileFinder and os.path.isabs(entry) and \
            getattr(finder, "path", None) == entry:
        try:
            suffixes = []
            for suffix, _loader in finder._loaders:
                if not isinstance(suffix, str):
                    raise TypeError(suffix)
                suffixes.append(suffix)
            out = (frozenset(n.lower() for n in os.listdir(entry)), tuple(suffixes))
        except (OSError, TypeError, ValueError, AttributeError):
            out = None
    memo[key] = out
    return out


def _narrowed(name: str, where, memo: dict) -> list:
    """The entries of ``where`` (sys.path when None) that the PathFinder may find ``name`` in:
    each but a directory searched by the standard FileFinder whose listing holds no name an
    import of ``name`` could take, the last part of the name alone (a package, or a namespace
    portion) or with a suffix that finder loads. A FileFinder finds a module only under such a
    name, and only one there when it looks, so leaving those directories out changes nothing the
    find returns, and a check of a map that names hundreds of modules this process never loaded
    does not ask the finder of each directory on the path for each of them.

    Each candidate is lowered whole, as each listed name is, because ``str.lower`` reads a
    capital sigma by what follows it ('ciΣ.py' lowers to 'ciσ.py', 'ciΣ' to 'ciς'), and as a
    finder that ignores case lowers it (the last part lowered, then the suffix), so a search
    that ignores case is never left out either. Each entry's stat is taken first, and then the
    stat of the place in each entry kept where a package or a namespace portion of the name
    would be (``entry/<last part>``), whose ``__init__`` decides what a find there returns,
    before the finder looks in it. The find rests on each such place that is there
    (``memo[("looked", name)]``, _recorded_identity), because an ``__init__`` made inside it
    moves no stat above it. A place that is not there rests on its entry's stat alone, which a
    directory made there moves, and which every find rests on: a warm check of a map that
    names hundreds of modules then stats one more file for few of them, not one for each
    directory each was looked for in."""
    raw = name.rpartition(".")[2]
    bare = raw.lower()
    entries = [e for e in (sys.path if where is None else where) if isinstance(e, str)]
    for entry in entries:
        _check_sig(entry, memo)
    out = []
    for entry in entries:
        got = _listing(entry, memo)
        if got is not None and bare not in got[0] and \
                not any((raw + suffix).lower() in got[0] or bare + suffix in got[0]
                        for suffix in got[1]):
            continue
        out.append(entry)
    places = [os.path.join(entry, raw) for entry in out]
    memo[("looked", name)] = [place for place in places if _check_sig(place, memo) is not None]
    return out


# site dir -> (its stat, _site_identity's answer read as an import now would)
_FRESH_SITES: Dict[str, Tuple[Optional[Sig], Optional[tuple]]] = {}

# The finders an import asks, as the last look saw them: sys.meta_path's and sys.path_hooks'
# objects, a copy of sys.path_importer_cache, and their generation (_finder_generation)
_FINDERS: dict = {"seen": None, "cache": {}, "gen": 0}
_FINDERS_LOCK = threading.Lock()
_BETWEEN = object()             # between the meta path's finders and the path hooks
_GONE = object()                # no entry in sys.path_importer_cache


def _made_for(d: str, f) -> bool:
    """Whether ``f``, cached for directory ``d``, is what the import system makes for a place
    that had no finder: none (no path hook takes it), or the standard FileFinder of that
    directory, which finds what the PathFinder would have found there."""
    return f is None or (type(f) is importlib.machinery.FileFinder and
                         getattr(f, "path", None) == d)


def _finder_generation() -> int:
    """The generation of the finders an import asks now. It moves when a finder on
    sys.meta_path or a path hook comes, goes or is replaced, and when a directory's cached
    finder is replaced or dropped, because each decides where an import looks without moving
    any stat. A find, or a verdict, kept in one generation holds only in that generation. A
    finder the import system makes for a place that had none (_made_for), and a None dropped,
    leave it: the directory's own stat, which every find rests on, sees what it holds. Each call
    compares the finders with those the previous call saw, so a change while a check runs moves
    the generation the next check sees. One look costs a pass over sys.path_importer_cache."""
    meta = (*sys.meta_path, _BETWEEN, *sys.path_hooks)
    cache = sys.path_importer_cache
    with _FINDERS_LOCK:
        seen, kept = _FINDERS["seen"], _FINDERS["cache"]
        same = seen is not None and len(seen) == len(meta) and \
            all(a is b for a, b in zip(seen, meta))
        if same:
            for d, f in kept.items():
                now = cache.get(d, _GONE)
                if now is not f and not (f is None and (now is _GONE or _made_for(d, now))):
                    same = False
                    break
        if same:
            same = all(d in kept or _made_for(d, f) for d, f in list(cache.items()))
        if not same:
            _FINDERS["gen"] += 1
        _FINDERS["seen"], _FINDERS["cache"] = meta, dict(cache)
        return _FINDERS["gen"]


def _resolve(name: str, fresh: dict, path: Optional[str] = None
             ) -> Tuple[Optional[str], List[str]]:
    """What a module would be if a new process imported it now, from ``path`` when the process
    that loaded it named its file, else as an import would find it, and what that answer rests on
    (the module's file, and its site directory for an installed one)."""
    if path is None:
        spec = _find_spec(name)
        if spec is None:
            return None, []
        path = spec.origin
    site = _site_dir(path)
    # an installed module counts by its site directory, which an install or an upgrade changes
    # (a dist-info directory comes or goes), while its file holds the bytes its RECORD lists
    rests = [path] if site is None else [path, site]
    try:
        return _file_identity(path, None, fresh), rests
    except Changing:
        return None, rests      # changing: would_load keeps nothing, since the file's stat moved


# a reported map -> (what it rests on, the verdict, the finders' generation)
_WOULD: Dict[frozenset, Tuple[list, bool, int]] = {}


def _shadowed(name: str, path: str, files: Mapping[str, str], search: Sequence[str]) -> bool:
    """Whether an import of ``name`` now would find another file than ``path``: one that newly
    shadows it from earlier on the search path (``search`` for a top-level module, its package's
    directory for a submodule). A submodule of a package with no file of its own (a namespace
    package) is not checked."""
    parent, _, _ = name.rpartition(".")
    if parent:
        home = files.get(parent)
        if not home or os.path.basename(home) != "__init__.py":
            return False
        where = [os.path.dirname(home)]
    else:
        where = list(search)
    try:
        spec = importlib.machinery.PathFinder.find_spec(name, where)
    except (ImportError, ValueError, TypeError, AttributeError, KeyError):
        return False
    origin = getattr(spec, "origin", None)
    # none found there: the module came from another finder, which a file there cannot shadow
    return isinstance(origin, str) and os.path.realpath(origin) != os.path.realpath(path)


def would_load(modules: Mapping[str, str], files: Optional[Mapping[str, str]] = None,
               search: Sequence[str] = ()) -> bool:
    """Whether a new process started now would load these modules as they are named (a map
    another process reported from its :func:`code`): each one resolved as an import would resolve
    it now, and the interpreter. A long-lived helper process, such as a compile server, is reused
    only while this holds. With ``files`` (the map's :attr:`Code.files`) each module is read from
    the file it came from and checked for a file that would now shadow it from earlier on
    ``search`` (the process's sys.path) or in its package's directory. The answer is kept while
    the stat of every file and directory it rests on holds (each module's file, the bytecode
    file an import of it would read, its directory, the search path and the site directories),
    which are taken before it is worked out, so an edit meanwhile is never vouched for, and while
    the finders an import asks are of the same generation (_finder_generation)."""
    files = files or {}
    key = frozenset(modules.items()) | frozenset(("\0file", n, p) for n, p in files.items()) | \
        frozenset(("\0search", i, d) for i, d in enumerate(search))
    gen = _finder_generation()
    hit = _WOULD.get(key)
    if hit is not None and hit[2] == gen and all(file_sig(p) == sig for p, sig in hit[0]):
        return hit[1]
    rests = [os.path.realpath(sys.executable), *search]
    for name, path in files.items():
        rests += [path, os.path.dirname(path), _bytecode_of(path)]
        site = _site_dir(path)
        if site is not None:
            rests.append(site)
    before = [(p, file_sig(p)) for p in dict.fromkeys(rests) if p is not None]
    fresh: dict = {}
    ok = True
    for name, ident in modules.items():
        if name == _PYTHON:
            here = _python_identity()
        else:
            path = files.get(name)
            shadow = path is not None
            if path is None:
                spec = _find_spec(name)
                path = getattr(spec, "origin", None)
                if not isinstance(path, str):
                    ok = False
                    break
                site = _site_dir(path)
                before += [(p, file_sig(p)) for p in (path, _bytecode_of(path), site)
                           if p is not None]
            here, _ = _resolve(name, fresh, path)
            if here == ident and shadow and _shadowed(name, path, files, search):
                here = None
        if here != ident:
            ok = False
            break
    if all(file_sig(p) == sig for p, sig in before):
        _WOULD[key] = (before, ok, gen)
    else:
        ok = False                  # something it rests on changed while it was worked out
    _DISK.flush()
    _flush_site()
    return ok


def _code_holds(stored: Mapping[str, str], mine: Code,
                files: Optional[Mapping[str, str]] = None,
                rests: Optional[list] = None, gen: Optional[int] = None) -> bool:
    """Whether every module a stored map names is the same for this process: the one it loaded,
    or the file it would load: the file the map recorded for it when there is one (a module
    loaded from a path under a name of its own, a directory this process puts on its path
    later), else the one an import finds now. When an import finds another file than the
    recorded one, that file counts only while the recorded file holds the same or is gone
    (_recorded_identity). A module no import finds now (one loaded by path under a name of its own,
    or from a directory this process puts on its path later) is judged last, by every place one of
    the map's modules would put it here, since its loader may have moved with the others
    (_places, _in_every_place). Modules this process loaded beyond the map did not run then. With
    ``rests`` (a list) a True answer appends the (path, stat) pairs it rests on
    besides ``mine`` and sys.path, each taken before the part of the answer it backs, or None
    when one part was not kept and so cannot be vouched for by stats. ``gen`` is the finders'
    generation the caller took for this check (_finder_generation)."""
    files = files or {}
    search: list = []
    # this check's memo: the finders' generation, where each package's submodules are found,
    # each directory's stat and listing, and where each find looked for a package of its name
    # (_search_locations, _check_sig, _listing, _narrowed)
    memo: dict = {} if gen is None else {("gen",): gen}
    settled: dict = {}              # each directory this check looked at -> its ctime if a link
    later: list = []                # modules no import finds: (name, recorded file, the find's rests)
    moved: list = []                # (recorded file, the file as an import spells it) where they differ
    for name, ident in stored.items():
        here = mine.modules.get(name)
        if here is None and name != _PYTHON and not (name in sys.modules):
            path = files.get(name)
            if not search:
                search.append(tuple((d, _check_sig(d, memo)) for d in sys.path
                                    if isinstance(d, str)))
            if path is None:
                # a map saved before files were kept: the file an import finds now, checked as
                # a recorded one is, so its find rests on what any other's does
                spec = _find_spec(name, memo=memo)
                path = getattr(spec, "origin", None)
                if not isinstance(path, str):
                    return False        # cannot be found without importing it
            here = _recorded_identity(name, path, search[0], rests, memo, settled, later, moved)
            if here is _LATER:
                continue
        if here != ident:
            return False
    if later:
        # A module no import finds (verify_schedule's timing modules, loaded by path) is loaded from
        # where this process's code puts it, which in a map saved under another root need not be the
        # recorded file. The map's modules that sit elsewhere here tell where it may be.
        moved += [(files[n], mine.files[n]) for n in stored if n in mine.modules
                  and isinstance(files.get(n), str) and isinstance(mine.files.get(n), str)
                  and files[n] != mine.files[n]]
        dirs = {(os.path.normpath(os.path.dirname(r)), os.path.normpath(os.path.dirname(h)))
                for r, h in moved}
        for name, path, below in later:
            if _in_every_place(path, _places(path, dirs), below, rests, memo) != stored[name]:
                return False
    if rests is not None and search:
        rests.extend(search[0])
    return True


# (name, file) -> (search path's stats, the stats of the directories below it the import searched
# and of the places it looked for a package of each name, the file the import found, the recorded
# file's real path, when they were resolved, the file the import found as it spelled it, the
# finders' generation)
_RECORDED: Dict[Tuple[str, str], tuple] = {}


def _below_top(name: str, memo: Optional[dict] = None) -> Optional[List[str]]:
    """The directories an import of ``name`` searches below sys.path: each enclosing package's
    __path__, every portion of a namespace package among them, as an import would find them now;
    None when a package cannot be found without importing it. ``memo`` keeps each package's
    answer for one check."""
    memo = {} if memo is None else memo
    out: List[str] = []
    parent = name.rpartition(".")[0]
    while parent:
        where = _search_locations(parent, memo)
        if where is None:
            return None
        out += [d for d in where if isinstance(d, str)]
        parent = parent.rpartition(".")[0]
    return out


def _and_enclosing(name: str) -> List[str]:
    """``name`` and each package that encloses it, innermost first ("a.b.c", "a.b", "a")."""
    out = [name]
    while "." in name:
        name = name.rpartition(".")[0]
        out.append(name)
    return out


def _recorded_identity(name: str, path: str, search: tuple, rests: Optional[list] = None,
                       below_memo: Optional[dict] = None,
                       settled: Optional[dict] = None, later: Optional[list] = None,
                       moved: Optional[list] = None):
    """A module this process has not loaded, by the file a map recorded for it: the recorded
    file's identity when an import of that name now finds that file, or none (a module loaded
    from a path under a name of its own). When an import would find another file (one that
    shadows it from earlier on the path, or in a portion of its namespace package, or the same
    module in another root), that file's identity while it holds the recorded file's bytes and
    the recorded file holds them still or is gone, else None. The find and
    the recorded file's real path are kept while the search path's stats and those of the
    directories below it the import searched hold, and no link on the way to the recorded file
    or to the file the import found (as the import spelled it, so a link in a package directory
    counts) moved since they were resolved (_links_settled_seen; ``settled`` is what the check has
    seen of each directory on the way): a realpath per module per check cost a
    product memo hit 21 of its 26 ms with 281 such modules (S4b), and a recorded
    alias outside the search path can be retargeted without any search stat moving.

    A find also rests on the place in each directory it searched where a package or a namespace
    portion of the name, or of an enclosing package's, would be, when there is one there
    (_narrowed), because an ``__init__`` made there, or an extension ``__init__`` built beside a
    package's, changes what an import finds without moving the directory above it; and on the
    finders' generation, since a finder put on sys.meta_path or in place of a directory's moves
    no stat at all.
    ``below_memo`` is the check's memo (_search_locations, _check_sig, _listing, _narrowed).

    ``later`` (a list): a module no import finds is not judged here. It gets (name, path, what the
    find rests on) and the answer is _LATER, for _code_holds to judge once the map's other modules
    have said where this process has them. ``moved`` (a list) gets (recorded file, the file as the
    import spells it) for each module an import finds under another spelling, through a link
    included, since code finds files beside its own as its own file is spelled."""
    memo = {} if below_memo is None else below_memo
    gen = memo.get(("gen",))
    if gen is None:
        gen = memo[("gen",)] = _finder_generation()
    hit = _RECORDED.get((name, path))
    seen = {} if settled is None else settled
    if hit is not None and hit[6] == gen and hit[0] == search and \
            all(_check_sig(d, memo) == sig for d, sig in hit[1]) \
            and _links_settled_seen(path, hit[4], seen) \
            and (hit[5] in (None, path) or _links_settled_seen(hit[5], hit[4], seen)):
        below, found, real, origin = hit[1], hit[2], hit[3], hit[5]
    else:
        when = time.time_ns() - RACY_NS
        dirs = _below_top(name, memo)
        for d in dirs or ():
            _check_sig(d, memo)
        spec = _find_spec(name, memo=memo)
        looked = [place for n in _and_enclosing(name) for place in memo.get(("looked", n), ())]
        below = tuple((d, _check_sig(d, memo)) for d in dict.fromkeys([*(dirs or ()), *looked]))
        origin = getattr(spec, "origin", None)
        origin = origin if isinstance(origin, str) else None
        if origin is None or origin == path:
            # the same spelling names the same file, so only another spelling needs its links
            # resolved: two realpaths per module were a third of a first check's cost
            found = real = origin
        else:
            found, real = os.path.realpath(origin), os.path.realpath(path)
        if dirs is not None:
            _RECORDED[(name, path)] = (search, below, found, real, when, origin, gen)
    if found is None and later is not None:
        later.append((name, path, below))      # no import finds it: judged once every other module is
        return _LATER
    if moved is not None and origin not in (None, path):
        moved.append((path, origin))
    if found is None or found == real:
        return _by_recorded_file(path, below, rests, memo)
    # An import finds another file of that name, and an import loads that one. It is the recorded
    # module when it holds the recorded file's bytes and the recorded file holds them still or is
    # gone, as in another root that holds the same tree: a self-host release is a hard-linked copy
    # of the one before it, which its fast-load cache's maps name until code that differs saves
    # new ones (a GPU box's batch 83 bake), and the release box's releases and worktrees share
    # ~/stall_data.
    # That file is judged as the import spells it, not by its real path: its bytecode is the one
    # beside that spelling, and its stat follows every link on the way, so a link retargeted after
    # the answer moves a stat the answer rests on.
    return _in_place_of(origin, path, below, rests, memo)


#: what _recorded_identity answers for a module no import finds, when its caller judges it later
_LATER = object()


def _by_recorded_file(path: str, below: tuple, rests: Optional[list], memo: dict) -> Optional[str]:
    """A module this process has not loaded, by the file the map recorded for it."""
    out = _file_identity_now(path, memo)
    if rests is not None:
        at = _AT.get(path)
        rests.extend(below)
        rests.extend(at[0] if at is not None and at[1] == out else [None])
    return out


def _in_place_of(here: str, path: str, below: tuple, rests: Optional[list], memo: dict) -> Optional[str]:
    """A module this process has not loaded, by the file ``here`` where this process would load it
    in place of the recorded ``path``: its identity while the recorded file holds the same or is
    gone (a process may load the recorded one by its path), else None."""
    out = _file_identity_now(here, memo)
    recorded = _file_identity_now(path, memo)
    gone = recorded is None and file_sig(path) is None
    if out is None or not (recorded == out or gone):
        return None
    if rests is not None:
        rests.extend(below)
        at = _AT.get(here)
        rests.extend(at[0] if at is not None and at[1] == out else [None])
        at = _AT.get(path)
        rests.extend([(path, None)] if gone else at[0] if at is not None and at[1] == recorded else [None])
    return out


def _places(path: str, dirs: Iterable[Tuple[str, str]]) -> set:
    """The places one of a map's modules would put ``path``, a module no import finds that the map
    recorded there, when it works the place out from its own file, some directories up and then
    down, as verify_schedule's TIMING_DIR is from abspath(__file__). A loader outside the map, or
    one that takes the place from elsewhere, is not followed. A module the map recorded in one
    directory and this process has in another (``dirs``, (recorded directory, this process's
    directory) pairs of absolute paths, normalised as abspath does) may be that loader, so for
    each directory its recorded one shares with ``path``, it gives the place as many directories
    above its own here, then down as ``path`` goes: ``…/82/repo/sass-isa/timing/t.py`` beside
    ``…/82/repo/sass-isa/tools`` found as ``…/83/repo/sass-isa/tools`` gives
    ``…/83/repo/sass-isa/timing/t.py``. Going up stops at the file system's root, as dirname does
    there, so a loader whose recorded climb reached the root may have gone further than it shows,
    and here it gives every directory from at least that far above its own up to the root. A
    loader that did not move, or that names the place outright, gives ``path`` itself, which is
    always one."""
    d = path.split(os.sep)
    out = {path}
    for recorded, here in dirs:
        r, h = recorded.rstrip(os.sep).split(os.sep), here.rstrip(os.sep).split(os.sep)
        shared = 0
        while shared < min(len(r), len(d) - 1) and r[shared] == d[shared]:
            shared += 1
        for kept in range(1, shared + 1):
            # the loader went len(r) - kept directories up; one that put the file under the root
            # may have gone further, since dirname stops there, and here it can go up to the root
            ups = [len(r) - kept] if kept > 1 else range(len(r) - 1, max(len(r), len(h)))
            for up in ups:
                out.add(os.sep.join([*h[:max(1, len(h) - up)], *d[kept:]]))
    return out


def _in_every_place(path: str, places: Iterable[str], below: tuple, rests: Optional[list],
                    memo: dict) -> Optional[str]:
    """A module no import finds, by its recorded file ``path`` as before and by the other
    places the map's modules would put it (_places): the recorded file's identity while every
    other place that has a file holds the same, else None. So it holds only where the recorded
    file alone held. Another place with no file is let pass, since most places are where a
    module that is not the loader would put the file, and the answer rests on its staying empty;
    a loader that catches a failed load there and carries on is not refused, as before
    (CACHE_IDENTITY.md section 6)."""
    out, kept = None, list(below)
    for place in sorted(places):
        got = _file_identity_now(place, memo)
        if got is None:
            if place == path or file_sig(place) is not None:
                return None             # the recorded file gone, a file changing, or not a module file
            kept.append((place, None))
            continue
        if out is not None and got != out:
            return None
        out = got
        at = _AT.get(place)
        kept.extend(at[0] if at is not None and at[1] == got else [None])
    if out is not None and rests is not None:
        rests.extend(kept)
    return out


# a module file this process has not loaded -> (what its answer rests on, with their stats, and
# the answer), kept while those stats hold: a stored map names hundreds of them, and a store
# checks maps on every lookup
_AT: Dict[str, Tuple[List[Tuple[str, Optional[Sig]]], Optional[str]]] = {}


def _bytecode_of(path: str) -> Optional[str]:
    """The bytecode file an import of the source ``path`` would read, or None for a file that is
    not Python source."""
    if not path.endswith(".py"):
        return None
    try:
        return importlib.util.cache_from_source(path)
    except (ValueError, NotImplementedError):
        return None


def _file_identity_now(path: str, memo: Optional[dict] = None) -> Optional[str]:
    """What the module file at ``path`` would be if a process loaded it now, kept while the
    file's stat, its directory's and its site directory's hold, and the stat of the bytecode
    file an import of it would read (none there counts too) when the answer read it: the
    bytecode decides whether the source's code is what runs (_stale_bytecode), and a bytecode
    file replaced inside its ``__pycache__`` moves no other stat. An installed file covered by
    its RECORD is named by its bytes alone, which read no bytecode. The file's stat is taken
    before the answer is worked out and again after, and the answer is kept only while they
    agree. The directories' stats come from the check's memo (``memo``, _check_sig), taken once
    per check before any part of it read them, and hundreds of modules share them. An answer
    kept with such a stat is worked out again by the next check once the directory changes, so a
    change while it was worked out is never vouched for past the check that saw it begin."""
    memo = {} if memo is None else memo
    d, site = os.path.dirname(path), _site_dir(path)
    hit = _AT.get(path)
    if hit is not None and all((_check_sig(p, memo) if p in (d, site) else file_sig(p)) == sig
                               for p, sig in hit[0]):
        return hit[1]
    pyc = _bytecode_of(path)
    pyc_sig = None if pyc is None else file_sig(pyc)
    sig = file_sig(path)
    if sig is None:
        return None                 # gone: an import of it fails
    rests = [(path, sig), (d, _check_sig(d, memo))]
    fresh: dict = {}
    if site is not None:
        at = _check_sig(site, memo)
        known = _FRESH_SITES.get(site)
        if known is None or known[0] != at or at is None:
            known = _FRESH_SITES[site] = (at, _site_identity(site, {}))
        fresh[site] = known[1]
        rests.append((site, at))
    try:
        out = _file_identity(path, None, fresh)
    except Changing:
        return None                 # changing: nothing is kept for it
    if all(s is not None for _, s in rests) and file_sig(path) == sig:
        if pyc is not None and not (out or "").startswith("site:"):
            rests.append((pyc, pyc_sig))
        _AT[path] = (rests, out)
    return out


# ---------------------------------------------------------------------------------------------
# Tools

def tool(path, companions: Iterable[str] = ()) -> str:
    """The identity of the executable or library at path and of the files it runs or loads with
    it (a driver's sub-tools, a library's builtins): a sha256 over each one's file name and
    content digest. The caller picks the path its computation actually runs, which belongs in
    the key. Raises OSError."""
    h = hashlib.sha256()
    for p in [os.fspath(path), *sorted(os.fspath(c) for c in companions)]:
        # remembered on disk even for a request that keeps nothing: a toolchain file is not the
        # request's, and hashing a 100 MB library again in every such process is what it costs
        h.update(f"{os.path.basename(p)}\0{_stat_digest(p, True, tool=True)[1]}\n".encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# Persisted caches

_FORMAT = 1
_MAX_ENTRY = 64 << 20           # a larger file is not an entry this module wrote


def _read_object(path: str) -> dict:
    """A JSON object from a file; raises OSError or ValueError for anything else."""
    return _io.read_json_object(path, max_bytes=_MAX_ENTRY)


# Retention. A cache file's mtime says, to within an hour, when a lookup last used it (mark_used
# moves it once it is over an hour old, the window a sweep always keeps), and sweep() deletes what
# went unused for a while before the previous sweep, so a cache nobody ran for months keeps
# everything. Deleting only ever makes a lookup miss.
_HOUR_NS = 3_600 * 1_000_000_000
_SWEPT = "_swept"               # each swept root's stamp: its mtime is the last finished sweep's start
_TAGS = "_tags"                 # a Store's index: _tags/<tag name>/<key dir name>, empty files
MAX_AGE_S = 30 * 86_400
_SWEEPER = ("import json, sys; sys.path.insert(0, sys.argv[1]); "
            "from rsi_core.identity import _sweep; _sweep(*json.loads(sys.argv[2]))")
_SPAWN_FAILED: List[bool] = []      # this process could not start a sweeper: it stops trying


def mark_used(path: str) -> None:
    """Record that a lookup used a cache file now, so a sweep keeps it (a stat, and a write once
    its mark is older than the hour a sweep keeps, so a byte sweep's least-recently-used order is
    right to the hour)."""
    try:
        st = os.stat(path)
        now = time.time_ns()
        if now - st.st_mtime_ns > _HOUR_NS:
            os.utime(path, ns=(st.st_atime_ns, now))
    except OSError:
        pass


def sweep(root, *, max_age_s: Optional[float] = MAX_AGE_S, max_bytes: Optional[int] = None,
          every_s: float = 86_400, wait: bool = False) -> bool:
    """Bound a cache directory. A sweep deletes every file no lookup used (see
    :func:`mark_used`) within ``max_age_s`` before the previous sweep, then, past ``max_bytes``
    of disk blocks in all, the least recently used, and then the directories left empty. A file
    used in the last hour, a ``*.lock`` file and a file directly in the root whose name starts
    with "_" (the stamp, a cache's own markers) always stay, and a file is deleted only if it is
    still the one the sweep looked at. A root's first call only starts its clock, so a
    cache nobody ran for months keeps all of it.

    A root is swept at most once per ``every_s``, by one process at a time, in a process of its
    own unless ``wait``, so a short-lived caller does not cut it short; the stamp moves only when
    a sweep finishes. Returns whether this call started one."""
    root = os.fspath(root)
    if _linked(root):
        return False
    stamp = os.path.join(root, _SWEPT)
    now = time.time_ns()
    try:
        st = os.lstat(stamp)
    except FileNotFoundError:
        with contextlib.suppress(OSError):
            os.close(os.open(stamp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600))
        return False
    except OSError:
        return False
    # a stamp ahead of the clock (the clock stepped back) would hold every sweep until it caught up
    if not _stat.S_ISREG(st.st_mode) or 0 <= now - st.st_mtime_ns < every_s * 1e9 or \
            (_SPAWN_FAILED and not wait):
        return False
    try:
        fd = os.open(stamp, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.fstat(fd).st_mtime_ns != st.st_mtime_ns:
            raise BlockingIOError       # another process finished a sweep since the check above
    except (OSError, ImportError):
        os.close(fd)
        return False
    args = [root, st.st_mtime_ns, max_age_s, max_bytes, now]
    try:
        if wait:
            _sweep(*args)
            return True
        import subprocess
        package = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        try:
            # the sweeper holds the stamp's lock through the descriptor it inherits
            subprocess.Popen([sys.executable, "-I", "-c", _SWEEPER, package, json.dumps(args)],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, pass_fds=(fd,), start_new_session=True)
        except (OSError, ValueError, subprocess.SubprocessError):
            _SPAWN_FAILED.append(True)
            return False
        return True
    finally:
        os.close(fd)


def _linked(root: str) -> bool:
    """Whether root, however spelt ("cache/", "cache/."), is a link put in a cache's place: a sweep
    never walks its target, which is not the cache's."""
    return os.path.islink(os.path.normpath(root))


def _blocks(st: os.stat_result) -> int:
    blocks = getattr(st, "st_blocks", None)
    return st.st_size if blocks is None else blocks * 512


def _unlink_if(path: str, seen: Tuple[int, int]) -> bool:
    """Delete path only while it is the file a sweep saw (same inode and mtime): an entry put or
    used since stays."""
    try:
        st = os.lstat(path)
        if (st.st_ino, st.st_mtime_ns) != seen:
            return False
        os.unlink(path)
        return True
    except OSError:
        return False


def _sweep(root: str, prev: int, max_age_s: Optional[float], max_bytes: Optional[int],
           now: int) -> None:
    """One sweep of root (see :func:`sweep`); ``prev`` is the previous sweep's start."""
    if _linked(root):
        return
    recent = time.time_ns() - _HOUR_NS
    cutoff = None if max_age_s is None else min(prev, now) - int(max_age_s * 1e9)
    files, dirs, held = [], [], 0
    for here, subdirs, names in os.walk(root):
        if here == root and _TAGS in subdirs:
            subdirs.remove(_TAGS)       # the index follows the entries (below), not their ages
        for d in subdirs:
            p = os.path.join(here, d)
            with contextlib.suppress(OSError):
                if _stat.S_ISLNK(os.lstat(p).st_mode):
                    names.append(d)     # a link is a file here: the walk does not follow it
                else:
                    dirs.append(p)
        for n in names:
            if n.endswith(".lock") or (here == root and n.startswith("_")):
                continue                # a lock, or a stamp of the root's own (_swept, ...)
            p = os.path.join(here, n)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if st.st_mtime_ns >= recent:
                held += _blocks(st)     # in use now, or a write's temporary file
                continue
            seen = (st.st_ino, st.st_mtime_ns)
            if cutoff is not None and st.st_mtime_ns < cutoff and _unlink_if(p, seen):
                continue                # deleted as the walk goes, so a cut-short sweep counts
            files.append((st.st_mtime_ns, _blocks(st), p, seen))
    if max_bytes is not None:
        files.sort()
        left = held + sum(f[1] for f in files)
        for _, size, p, seen in files:
            if left <= max_bytes:
                break
            if _unlink_if(p, seen):
                left -= size
    for d in sorted(dirs, key=len, reverse=True):
        with contextlib.suppress(OSError):
            if os.lstat(d).st_mtime_ns < recent:
                os.rmdir(d)             # only an empty one goes; a put makes it again
    _prune_tags(root)
    with contextlib.suppress(OSError):
        os.utime(os.path.join(root, _SWEPT), ns=(now, now), follow_symlinks=False)


def _holds_entry(key_dir: str) -> bool:
    """Whether a key directory holds an entry; one that cannot be read counts as holding one."""
    try:
        return any(n.endswith(".json") for n in os.listdir(key_dir))
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _entries_tagged(key_dir: str, tag: str, unreadable: bool = False) -> List[str]:
    """The entry files of a key directory that carry ``tag``: one whose tags are not recorded
    (written before entries kept them) carries every tag of its marker. With ``unreadable`` a
    directory or entry that cannot be read counts as carrying it."""
    try:
        names = [n for n in os.listdir(key_dir) if n.endswith(".json")]
    except FileNotFoundError:
        return []
    except OSError:
        return [key_dir] if unreadable else []
    out = []
    for n in names:
        path = os.path.join(key_dir, n)
        try:
            tags = _read_object(path).get("tags")
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            if unreadable:
                out.append(path)
            continue
        if not isinstance(tags, list) or tag in tags:
            out.append(path)
    return out


def _prune_tags(root: str) -> None:
    """Drop each tag marker whose key directory is gone or holds no entry, then the tag
    directories left empty."""
    index = os.path.join(root, _TAGS)
    try:
        if _stat.S_ISLNK(os.lstat(index).st_mode):
            return                      # a planted link: its target is not the index's to prune
        tags = os.listdir(index)
    except OSError:
        return
    for tag in tags:
        where = os.path.join(index, tag)
        with contextlib.suppress(OSError):
            if _stat.S_ISLNK(os.lstat(where).st_mode):
                continue
            for name in os.listdir(where):
                if _holds_entry(os.path.join(root, name)):
                    continue
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(where, name))
                # a put that wrote its entry meanwhile found the marker and left it, so the
                # marker comes back; one that writes later makes its own
                if _holds_entry(os.path.join(root, name)):
                    with contextlib.suppress(OSError):
                        os.close(os.open(os.path.join(where, name),
                                         os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600))
            os.rmdir(where)
    with contextlib.suppress(OSError):
        os.rmdir(index)


class CodeMaps:
    """Code maps kept for a persisted cache that stores entries its own way (a build memo, a
    product memo): ``save(c)`` keeps ``c``'s map under ``c.sha`` in ``root`` and returns the sha
    for the entry to record, and ``holds(sha)`` says whether the code that made such an entry is
    the code this process would make it with (see :func:`code`). An entry never keys on the sha
    itself, because two processes with the same code may have loaded different modules. A map
    that no save or holds used for ``max_age_s`` is swept (see :func:`sweep`); an entry whose map
    is gone only misses for other code."""

    def __init__(self, root, *, code_of: Callable[[], Optional[Code]] = code,
                 max_age_s: Optional[float] = MAX_AGE_S) -> None:
        self.root = os.fspath(root)
        self._code_of = code_of
        self._max_age = max_age_s
        self._lock = threading.Lock()       # guards _maps and _held
        _LOCKED.add(self)
        self._maps: Dict[str, Code] = {}    # code sha -> its stored map (only maps found)
        # (stored sha, this process's sha, sys.path, its modules' files) -> (the finders'
        # generation, the stats a True answer rests on). The files count because where this process
        # loaded a map's module tells where it would load one no import finds (_places).
        self._held: Dict[tuple, Tuple[int, Tuple[Tuple[str, Optional[Sig]], ...]]] = {}

    def save(self, c: Code) -> str:
        """Keep c's map, with each module's file, once per sha, and return c.sha; raises OSError
        when it cannot."""
        path = os.path.join(self.root, f"{c.sha}.json")
        if not os.path.exists(path):
            _io.atomic_write_bytes(path, json.dumps({"format": 2, **c.to_json()}, sort_keys=True,
                                                    separators=(",", ":")).encode(),
                                   fsync=False, mkdir=True)
        else:
            mark_used(path)
        sweep(self.root, max_age_s=self._max_age)
        return c.sha

    def holds(self, sha, mine: Optional[Code] = None, *, mark: bool = True) -> bool:
        """Whether the code an entry recorded as ``sha`` is the code this process would run: the
        same map, or a stored map every module of which is the same here. A True answer marks the
        map used, unless ``mark`` is False (a reader that may change nothing in ``root``)."""
        mine = self._code_of() if mine is None else mine
        if mine is None or not isinstance(sha, str):
            return False
        if sha == mine.sha:
            # this process's own map, which a sweep of a store by other code may otherwise take
            if mark:
                mark_used(os.path.join(self.root, f"{sha}.json"))
            return True
        stored = self._map(sha)
        if stored is None or not self._held_by(sha, stored, mine):
            return False
        if mark:
            mark_used(os.path.join(self.root, f"{sha}.json"))
        return True

    def _held_by(self, sha: str, stored: Code, mine: Code) -> bool:
        """_code_holds for a stored map, kept while every stat it rests on holds and the finders
        an import asks are of the same generation (_finder_generation), so a warm check of a map
        that names hundreds of modules this process has not loaded costs a stat of each file and
        directory its answer rested on and one pass over the cached finders, and resolves none
        of them again."""
        key = (sha, mine.sha, tuple(sys.path), frozenset(mine.files.items()))
        gen = _finder_generation()
        with self._lock:
            kept = self._held.get(key)
        if kept is not None and kept[0] == gen and all(file_sig(p) == sig for p, sig in kept[1]):
            return True
        rests: list = []
        held = _code_holds(stored.modules, mine, stored.files, rests, gen)
        _flush_site()           # what the check learned of installed modules not loaded here
        if not held:
            return False
        if None not in rests:
            pairs = dict(rests)
            if len(pairs) == len(set(rests)):       # no path rests on two stats
                with self._lock:
                    if len(self._held) >= 64:
                        self._held.pop(next(iter(self._held)))
                    self._held[key] = (gen, tuple(pairs.items()))
        return True

    def _map(self, sha: str) -> Optional[Code]:
        """The map stored under sha. One that is missing is looked for again next time, since
        another process may write it."""
        with self._lock:
            if sha in self._maps:
                return self._maps[sha]
        try:
            got = _read_object(os.path.join(self.root, f"{sha}.json"))
        except (OSError, ValueError, TypeError):
            return None
        stored = Code.from_json(got) if got.get("format") == 2 else \
            Code.from_json({"modules": got})      # a map saved before files were kept
        if stored is None or stored.sha != sha:
            return None
        with self._lock:
            self._maps[sha] = stored
        return stored


class Store:
    """A persisted cache: ``get(key)`` returns a value only while the read set it was put with is
    current and, for a store of computed values, the code that made it is the code that would
    make it now. A key is what the caller sent (source text, arguments, flags, the digests of the
    files it names, the tool it runs); everything else the computation found it needed belongs in
    its read set.

    Entries live in ``<root>/<sha256(key)>/<code sha>.json``, a few per key, so processes with
    different code do not overwrite each other's. ``code=False`` is for a value that is a pure
    function of the key and the read set, such as a compiler's output keyed on the compiler, its
    options and its input.

    Retention: a put sweeps the store at most once a day (see :func:`sweep`), deleting entries
    and code maps that no hit used within ``max_age_s`` of the store's last use, then the least
    recently used past ``max_bytes``. ``max_age_s=None`` keeps entries however old."""

    def __init__(self, root: str, *, code: bool = True, keep: int = 4,
                 code_of: Callable[[], Optional[Code]] = code,
                 max_age_s: Optional[float] = MAX_AGE_S, max_bytes: Optional[int] = None) -> None:
        self.root = os.fspath(root)
        self._code = code
        self._keep = keep
        self._code_of = code_of
        self._max_age, self._max_bytes = max_age_s, max_bytes
        self._maps = CodeMaps(os.path.join(self.root, "_code"), code_of=code_of,
                              max_age_s=max_age_s)
        self._lock = threading.Lock()       # guards _pending
        _LOCKED.add(self)
        self._pending: List[_Later] = []

    def _dir(self, key: str) -> str:
        return os.path.join(self.root, hashlib.sha256(key.encode()).hexdigest())

    def _code_now(self) -> Tuple[bool, Optional[Code]]:
        """(usable, code): a store of computed values is unusable while code is unknown."""
        if not self._code:
            return True, None
        c = self._code_of()
        return c is not None, c

    def flush(self) -> None:
        """Wait for the writes put() left to run after their read set's check."""
        while True:
            with self._lock:
                if not self._pending:
                    return
                later = self._pending.pop()
            later.result()

    def get(self, key: str):
        """The value put under key while it still holds, else None."""
        hit = self.entry(key)
        return None if hit is None else hit[0]

    def touch(self, key: str) -> None:
        """Mark the entries put under key used now. A hit marks its entry at most once an hour
        (:func:`mark_used`); a store bounded by bytes whose least recently used entries should go
        first in a finer order calls this on each hit."""
        where = self._dir(key)
        try:
            names = os.listdir(where)
        except OSError:
            return
        for name in names:
            if name.endswith(".json"):
                with contextlib.suppress(OSError):
                    os.utime(os.path.join(where, name))

    def entry(self, key: str, *, reads_ok=None) -> Optional[Tuple[object, Reads]]:
        """(value, read set) put under key while it still holds, else None."""
        if _keeps_nothing(self.root):
            return None
        usable, mine = self._code_now()
        if not usable:
            return None
        self.flush()
        where = self._dir(key)
        first = f"{mine.sha}.json" if mine is not None else "any.json"
        try:
            names = sorted(os.listdir(where))
        except OSError:
            return None
        for name in [first] + [n for n in names if n != first and n.endswith(".json")]:
            if name not in names:
                continue
            hit = self._valid(os.path.join(where, name), key, mine, reads_ok=reads_ok)
            if hit is not None:
                return hit
        return None

    def _valid(self, path: str, key: str, mine: Optional[Code], *, reads_ok=None):
        try:
            entry = _read_object(path)
            if entry.get("format") != _FORMAT or entry.get("key") != key:
                return None
            reads = Reads.from_json(entry["reads"])
            stored = entry.get("code")
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if mine is not None and not self._maps.holds(stored, mine):
            return None
        if reads_ok is not None and not reads_ok(reads):
            return None
        if not reads.current():
            return None
        mark_used(path)
        return entry.get("value"), reads

    def put(self, key: str, reads: Optional[Reads], value, made_by: Optional[Code] = None,
            tags: Sequence[str] = ()) -> bool:
        """Store a JSON value made from reads; False (nothing stored) when the reads or the code
        are unknown or the request keeps nothing. A value is never a failure: callers store only
        what succeeded. A read set still being checked is written once its check passes.
        ``made_by`` is the code that computed the value when another process did (a build
        child's :meth:`Code.to_json`, read back with :meth:`Code.from_json`). ``tags`` name what
        the entry was made from (a source's sha256, a path), so :meth:`purge` can delete it."""
        if reads is None or _keeps_nothing(self.root):
            return False
        if serve_mode.owned_memos() and reads._verdict is not None:
            return False       # a deferred writer has no workspace hold after its request ends
        usable, mine = self._code_now()
        if not usable:
            return False
        if made_by is not None and self._code:
            mine = made_by
        entry = {"format": _FORMAT, "key": key, "code": None if mine is None else mine.sha,
                 "reads": None, "value": value, "tags": list(tags)}

        def write() -> bool:
            if not reads.verdict():
                return False
            entry["reads"] = reads.to_json()
            try:
                if mine is not None:
                    self._maps.save(mine)
                where = self._dir(key)
                name = f"{mine.sha}.json" if mine is not None else "any.json"
                _io.atomic_write_bytes(os.path.join(where, name),
                                       json.dumps(entry, separators=(",", ":")).encode(),
                                       fsync=False, mkdir=True)
                self._prune(where, name)
                try:
                    for tag in tags:
                        self._tag(tag, os.path.basename(where), always=True)
                except OSError:
                    # an entry a purge could not find is not kept
                    with contextlib.suppress(OSError):
                        os.unlink(os.path.join(where, name))
                    return False
            except OSError:
                return False    # a cache that cannot write only costs a recompute
            sweep(self.root, max_age_s=self._max_age, max_bytes=self._max_bytes)
            return True

        if reads._verdict is None:
            return write()
        with self._lock:
            self._pending.append(_Later(write))
        return True

    def _tag(self, tag: str, key_dir: str, always: bool = False) -> None:
        """Make a tag's marker for a key. A put makes it after writing its entry even when it is
        there (``always``), so a purge that removes it meanwhile sees the entry again."""
        marker = os.path.join(self.root, _TAGS, _tag_name(tag), key_dir)
        if not always and os.path.exists(marker):
            return
        for attempt in range(2):    # a sweep may remove an empty tag directory meanwhile
            os.makedirs(os.path.dirname(marker), exist_ok=True)
            try:
                os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600))
                return
            except FileNotFoundError:
                if attempt:
                    raise

    def tag(self, key: str, tags: Sequence[str]) -> None:
        """Index an entry already stored under key by these tags too (one written before it
        was tagged), so a purge finds it."""
        if _keeps_nothing(self.root):
            return
        for t in tags:
            with contextlib.suppress(OSError):
                self._tag(t, os.path.basename(self._dir(key)))

    def purge(self, tag: str) -> int:
        """Delete every entry put with ``tag``, for a delete that must leave nothing behind (a
        user's kernel); returns how many entries went. An entry of that key made from other
        inputs stays. One that could not be deleted, or that a put wrote meanwhile, keeps its
        place in the index, so a later purge finds it. A put of that tag still running when
        this returns can land after it, so a caller purges once nothing makes such entries."""
        if _keeps_nothing(self.root):
            return 0
        self.flush()
        index = os.path.join(self.root, _TAGS, _tag_name(tag))
        try:
            names = os.listdir(index)
        except OSError:
            return 0
        gone = 0
        for name in names:
            if not (len(name) == 64 and all(c in "0123456789abcdef" for c in name)):
                continue
            where, marker = os.path.join(self.root, name), os.path.join(index, name)
            # the marker goes first: a put that lands from here on makes it again
            with contextlib.suppress(OSError):
                os.unlink(marker)
            for entry in _entries_tagged(where, tag):
                try:
                    os.unlink(entry)
                    gone += 1
                except FileNotFoundError:
                    pass
                except OSError:
                    pass                # it stays, and so does its marker (below)
            if _entries_tagged(where, tag, unreadable=True):
                with contextlib.suppress(OSError):
                    os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600))
                continue
            with contextlib.suppress(OSError):
                os.rmdir(where)
        with contextlib.suppress(OSError):
            os.rmdir(index)
        return gone

    def _prune(self, where: str, keep_name: str) -> None:
        """Keep the newest few entries of a key, so old code's entries do not pile up."""
        try:
            names = [n for n in os.listdir(where) if n.endswith(".json") and n != keep_name]
            if len(names) < self._keep:
                return
            names.sort(key=lambda n: os.stat(os.path.join(where, n)).st_mtime_ns)
            for n in names[:len(names) - self._keep + 1]:
                os.unlink(os.path.join(where, n))
        except OSError:
            pass                # another process pruned first


def _tag_name(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8", "surrogateescape")).hexdigest()[:32]


def forget_paths(paths: Iterable[str]) -> None:
    """Drop these files from the shared digest memo now (a deleted user file), rather than at
    their directory's next write."""
    by_dir: Dict[str, set] = {}
    for p in paths:
        d, name = os.path.split(os.path.abspath(p))
        by_dir.setdefault(d, set()).add(name)
    with _DISK._lock:
        for d, names in by_dir.items():
            where, entries = _DISK._shard(d)
            for n in names:
                entries.pop(n, None)
            for n in names:
                _DISK._dirty.get(d, {}).pop(n, None)
            if where is None:
                continue
            try:
                got = _read_object(where)
            except (OSError, ValueError):
                continue
            files = got.get("files") if got.get("dir") == d else None
            if not isinstance(files, dict) or not names & files.keys():
                continue
            for n in names:
                files.pop(n, None)
            with contextlib.suppress(OSError):
                _io.atomic_write_bytes(where, json.dumps({"dir": d, "files": files},
                                                         separators=(",", ":")).encode(),
                                       fsync=False)


def forget() -> None:
    """Drop this process's memos (tests): file digests, module identities, site directories. The
    import watch's record stays, because it says what the imports did, not what a check found."""
    with _MEMO_LOCK:
        _MEMO.clear()
    _DISK.forget()
    _RECORDS.forget()
    _SITE_FILES.forget()
    _SITE_HASHES.forget()
    with _CODE_LOCK:
        _MODS.clear()
        _SITES.clear()
        _RECORD_DIGESTS.clear()
        _PARSED.clear()
        _ROWS.clear()
        _WOULD.clear()
        _FRESH_SITES.clear()
        _AT.clear()
        _RECORDED.clear()
        _LAST.clear()
