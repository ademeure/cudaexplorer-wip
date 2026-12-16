"""A disk tier under the in-process memos that launch_spec's derived answers read (the kernels a
source defines, the project text a build preprocesses), so a lane worker forked after a reap or a
restart answers a kernel's open without a libclang parse or an ``nvcc -E`` (0.4-1.2 s, which every
other open read of the artifact queued behind).

An entry holds what its memo holds in process, its stamps included, and is used only when those
stamps still hold, as the memo checks them. It also holds the system include trees its answer
read from (:func:`system_trees`), since a package upgrade there can move an answer without
touching any file the parse read. Its name covers the request and the tools that computed it
(libclang's, nvcc's and the host compiler's file identity), and it holds the code that did
(``code_identity``), so a process with other code misses it. An answer is served for at most
``MAX_AGE_S`` after it was computed:
that bounds a change no stamp sees (four review rounds each found another one in the system
headers), and still covers the case the tier is for, a worker forked after a reap or a restart.
Only a caller that opens a :func:`scope` reads or writes the tier, and a request that keeps
nothing (``serve_mode.keep_nothing``) does neither. The directory keeps the newest ``DISK_CAP``
bytes.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import stat
import threading
import time
import zlib
from typing import Iterator, Optional

from rsi_core import forksafe, io as _rio
from rsi_core import serve_mode

from . import code_identity

DIR = ".launchmemo"
#: the newest entries kept, by bytes (a kernel list is under 1 KB, a project's preprocessed text
#: about 1-60 KB compressed)
DISK_CAP = 32 * 1024 * 1024
#: a put's temp file this old was left by a process killed mid-write
_STALE_PUT_S = 600
#: the longest an answer is served after it was computed (a reap or restart comes within it)
MAX_AGE_S = 3600

_SCOPE: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar(
    "lineinfo_split_disk_memo", default=None)


def _keeps_nothing() -> bool:
    """Whether this request may keep nothing here (``serve_mode.keep_nothing``)."""
    return serve_mode.keep_nothing()


@contextlib.contextmanager
def scope(directory: Optional[str]) -> Iterator[None]:
    """Lookups inside read and write the tier in ``directory``; None turns the tier off, as does a
    process that cannot say which code it runs (``code_identity.known``)."""
    token = _SCOPE.set((directory,) if directory and code_identity.known() else None)
    try:
        yield
    finally:
        _SCOPE.reset(token)


def tool_id(path: Optional[str]) -> Optional[tuple]:
    """A tool's file by identity: a toolkit or libclang swapped in under the same name is another
    tool. None when it does not stat, which keeps nothing."""
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
    except (OSError, TypeError, ValueError):
        return None
    from .statkey import from_stat
    return (real, *from_stat(st))


def _where(kind: str, key: tuple) -> Optional[tuple]:
    s = _SCOPE.get()
    if s is None or _keeps_nothing():
        return None
    directory = s[0]
    name = hashlib.sha256(repr((kind,) + tuple(key)).encode()).hexdigest()
    return os.path.join(directory, name[:40] + ".json.z"), name


def get(kind: str, key: tuple, max_age_s: Optional[float] = None):
    """The value kept under ``(kind, key)``, JSON-decoded (tuples read back as lists), or None; with
    ``max_age_s``, None for one written longer ago than that (or in the future), which goes."""
    return get_dated(kind, key, max_age_s)[0]


def fresh(written_ns: Optional[int]) -> bool:
    """Is an answer written at ``written_ns`` (None: computed in this process) still within
    ``MAX_AGE_S``? A memo that took it from the tier checks this before each reuse."""
    if written_ns is None:
        return True
    return 0 <= time.time_ns() - written_ns <= MAX_AGE_S * 1e9


def get_dated(kind: str, key: tuple, max_age_s: Optional[float] = None) -> tuple:
    """``(value, the time it was written)`` as :func:`get` reads it, or ``(None, None)``."""
    at = _where(kind, key)
    if at is None:
        return None, None
    path, name = at
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return None, None
    try:
        head, _, body = raw.partition(b"\n")
        got, written, code = (head.decode().split(" ") + ["", ""])[:3]
        if got != name:
            raise ValueError("another entry's key")
        if not code_identity.holds(os.path.dirname(path), code):
            return None, None              # other code computed it: a miss, kept for that code
        written_ns = int(written)
        age = time.time_ns() - written_ns
        if max_age_s is not None and not 0 <= age <= max_age_s * 1e9:
            raise ValueError("past its age")
        value = json.loads(zlib.decompress(body))
    except Exception:
        # a torn, foreign or expired file is dropped, and the caller computes the answer
        with contextlib.suppress(OSError):
            os.unlink(path)
        return None, None
    with contextlib.suppress(OSError):
        os.utime(path)                     # the newest read is the last evicted
    return value, written_ns


def put(kind: str, key: tuple, value) -> None:
    """Keep ``value`` (JSON-encodable) under ``(kind, key)``, then evict the oldest entries past
    ``DISK_CAP``. A full or read-only disk only loses the entry for next time."""
    at = _where(kind, key)
    if at is None:
        return
    path, name = at
    directory = os.path.dirname(path)
    try:
        if os.path.islink(directory) or not os.path.isdir(directory):
            return
        code = code_identity.record(directory)
        if code is None:
            return
        blob = f"{name} {time.time_ns()} {code}".encode() + b"\n" + zlib.compress(
            json.dumps(value, separators=(",", ":")).encode(), 1)
        # a derived entry on every put: no fsync, and 0600 as the tier always wrote them
        _rio.atomic_write_bytes(path, blob, fsync=False, create_mode=0o600)
        prune(directory)
    except Exception:
        pass


def prune(directory: str, cap: int = DISK_CAP) -> None:
    """Remove the least recently used entries past ``cap`` bytes of disk, and the put temps a
    killed writer left (rsi_core.io's names, and the ``.put.`` names of the writer before it);
    nothing else in ``directory``."""
    kept, old = [], time.time() - _STALE_PUT_S
    with os.scandir(directory) as it:
        for e in it:
            with contextlib.suppress(OSError):      # another process's eviction got there first
                st = e.stat(follow_symlinks=False)
                if e.name.endswith(".json.z") and e.is_file(follow_symlinks=False):
                    # the blocks it holds: a 300-byte entry takes a 4 KB block
                    kept.append((st.st_mtime_ns, st.st_blocks * 512, e.path))
                elif (e.name.startswith(".put.") or _rio.is_temp_name(e.name)) \
                        and st.st_mtime < old:
                    os.unlink(e.path)
    total = sum(s for _, s, _ in kept)
    for _, size, path in sorted(kept):
        if total <= cap:
            break
        with contextlib.suppress(OSError):
            os.unlink(path)
        total -= size


def tupled(value):
    """``value`` with every list read back as a tuple, as the memos built their stamps."""
    if isinstance(value, list):
        return tuple(tupled(v) for v in value)
    return value


# A directory moves its mtime and ctime when a name in it appears, goes or is renamed over, and a
# link moves its resolution when it is retargeted, so a root's directories and links stand for every
# name a search or a probe (``__has_include``) under it could find, nested ones included: an
# upgrade that replaces bits/foo.h moves bits/, never the root. A file edited in place moves
# neither, so an entry holds each file it read as well.
#: past this many directories and links a tree keeps nothing (a root linked to a large tree)
TREE_MAX = 20000
_TREES: dict = {}                  # this process's trees: root -> (digest, tree)
_TREES_MAX = 64
# a lock a parent thread held at the fork would never be released in the child (unit_text's check
# takes it for an entry that holds trees)
_TREES_LOCK = forksafe.fresh(threading.Lock())
_STORED: set = set()               # (tier directory, root, digest) this process saw in the tier
#: searched by every gcc and clang on Linux, though a parse may read no header from them
SYSTEM_DIRS = ("/usr/include", "/usr/local/include")
_LINK_HOPS = 40


def system_trees(files, search_dirs, settled_ns: int, absent=()) -> Optional[dict]:
    """What an answer that read the system headers ``files`` rests on, beyond those files:

    - ``trees``: ``[root, digest]`` for the directory tree of each root, which is each of
      ``search_dirs`` (the system directories the tool searched) and :data:`SYSTEM_DIRS`, and the
      nearest directory named ``include`` above each of ``files`` (its own directory when there
      is none). A root nested in another is in that one's tree.
    - ``names``: ``[spelling, resolved, links]`` for each root searched by a spelling that resolves
      elsewhere, with the links that resolution passes through.
    - ``absent``: the search directories that do not exist (``absent``, and :data:`SYSTEM_DIRS`
      when missing), since one created later joins the search.

    A tree is this process's or the tier's while it holds and predates ``settled_ns`` (the parse's
    start, less the settle window), else a new walk; outside a scope, or for a request that keeps
    nothing, only this process's trees are read and none is written, so an in-process memo can
    hold to them too. None when any of it changed at or after ``settled_ns``."""
    given = dict.fromkeys([_include_root(f) for f in files] + list(search_dirs) + list(SYSTEM_DIRS))
    gone = set(absent)
    by_real: dict = {}
    for d in given:
        if not os.path.isdir(d):
            # only the fixed directories may be missing: a searched or read one gone went during
            # the run, and a file or dangling link stands where a directory is searched
            if d not in SYSTEM_DIRS or os.path.lexists(d):
                return None
            gone.add(d)
            continue
        links = _chain(d)
        if links is None or any(c[2] >= settled_ns for c in links):
            return None
        by_real.setdefault(os.path.realpath(d), []).append([d, links])
    if any(os.path.lexists(d) for d in gone):
        return None
    tops: list = []
    for r in sorted(by_real, key=len):
        if not any(r == k or r.startswith(k + os.sep) for k in tops):
            tops.append(r)
    trees = []
    for r in sorted(tops):
        digest = _tree_for(r, settled_ns)
        if digest is None:
            return None
        trees.append([r, digest])
    names = sorted([d, real, links] for real, rows in by_real.items()
                   for d, links in rows if d != real)
    return {"trees": trees, "names": names, "absent": sorted(gone)}


def system_trees_hold(stamp) -> bool:
    """Does everything ``system_trees`` named still stand as it was? Outside a scope only this
    process's trees can say so."""
    try:
        if any(os.path.lexists(d) for d in stamp["absent"]):
            return False
        for d, real, links in stamp["names"]:
            if os.path.realpath(d) != real or not _chain_holds(links):
                return False
        for root, digest in stamp["trees"]:
            with _TREES_LOCK:
                mine = _TREES.get(root)
            if mine is not None and mine[0] == digest:
                tree = mine[1]                 # this process's, kept under that digest
            else:
                tree = get("system_tree", (root,))
                if tree is None or _digest(tree) != digest:
                    return False
            if not _tree_holds(tree):
                return False
            _remember(root, digest, tree)
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return False                   # a link or directory gone mid-check, or a malformed stamp
    return True


def _include_root(path: str) -> str:
    d = os.path.dirname(path)
    up = d
    while os.path.basename(up) != "include" and os.path.dirname(up) != up:
        up = os.path.dirname(up)
    return up if os.path.basename(up) == "include" else d


def _chain(path: str) -> Optional[list]:
    """``[[link, inode, ctime_ns], ...]`` for each link resolving ``path`` passes through, outside
    any tree too: a link switched while a parse ran gives no other sign. None past
    ``_LINK_HOPS`` links or when a component does not stat."""
    out: list = []
    # joined, not normalised: abspath folds link/.. before the link is read
    pending = [p for p in os.path.join(os.getcwd(), path).split(os.sep) if p]
    cur = os.sep
    while pending:
        name = pending.pop(0)
        if name == ".":
            continue
        if name == "..":
            cur = os.path.dirname(cur)
            continue
        nxt = os.path.join(cur, name)
        try:
            st = os.lstat(nxt)
        except FileNotFoundError:
            return out                 # the rest does not exist: the caller checks existence
        except OSError:
            return None
        if not stat.S_ISLNK(st.st_mode):
            cur = nxt
            continue
        if len(out) >= _LINK_HOPS:
            return None
        out.append([nxt, st.st_ino, st.st_ctime_ns])
        try:
            target = os.readlink(nxt)
        except OSError:
            return None
        if os.path.isabs(target):
            cur = os.sep
        pending = [p for p in target.split(os.sep) if p] + pending
    return out


def _chain_holds(links) -> bool:
    for link, ino, ctime in links:
        st = os.lstat(link)
        if not stat.S_ISLNK(st.st_mode) or (st.st_ino, st.st_ctime_ns) != (ino, ctime):
            return False
    return True


def _tree_for(root: str, settled_ns: int) -> Optional[str]:
    """``root``'s tree digest: this process's tree or the tier's while it holds and predates
    ``settled_ns``, else a new walk. The tier gets the tree the digest names, since a hit in
    another process reads it there."""
    with _TREES_LOCK:
        mine = _TREES.get(root)
    if mine is not None and _predates(mine[1], settled_ns) and _tree_holds(mine[1]):
        _store(root, *mine)
        return mine[0]
    disk = get("system_tree", (root,))
    if disk is not None and _predates(disk, settled_ns) and _tree_holds(disk):
        digest = _digest(disk)
        _remember(root, digest, disk)
        _stored(root, digest)
        return digest
    tree = _walk(root, settled_ns)
    if tree is None:
        return None
    digest = _digest(tree)
    _remember(root, digest, tree)
    _store(root, digest, tree)
    return digest


def _stored(root: str, digest: str) -> Optional[tuple]:
    """Note that the scope's tier holds ``root``'s tree ``digest``; the note's key, or None."""
    s = _SCOPE.get()
    if s is None:
        return None
    note = (s[0], root, digest)
    with _TREES_LOCK:
        if len(_STORED) > 4 * _TREES_MAX:
            _STORED.clear()
        _STORED.add(note)
    return note


def _store(root: str, digest: str, tree) -> None:
    """Put ``tree`` in the scope's tier unless this process saw it there: a hit in another process
    reads it there."""
    s = _SCOPE.get()
    if s is None:
        return
    with _TREES_LOCK:
        if (s[0], root, digest) in _STORED:
            return
    kept = get("system_tree", (root,))
    if kept is None or _digest(kept) != digest:
        put("system_tree", (root,), tree)
    _stored(root, digest)


def _predates(tree, settled_ns: int) -> bool:
    try:
        dirs, links = tree
        return all(d[4] < settled_ns for d in dirs) and all(
            c[2] < settled_ns for link in links for c in link[3])
    except (TypeError, ValueError, IndexError):
        return False


def _walk(root: str, settled_ns: int) -> Optional[list]:
    """``[directories, links]`` under ``root``, links followed: each directory's identity and times,
    each link's resolution, whether it resolves to anything and the links it passes through. None
    past ``TREE_MAX``, when a directory does not read, or when any of it changed at or after
    ``settled_ns``."""
    dirs, links, seen, stack = [], [], set(), [root]
    try:
        while stack:
            d = stack.pop()
            if d in seen:
                continue
            seen.add(d)
            st = os.stat(d)
            if st.st_ctime_ns >= settled_ns:
                return None
            dirs.append([d, st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns])
            with os.scandir(d) as it:
                for e in it:
                    if e.is_symlink():
                        chain = _chain(e.path)
                        if chain is None or any(c[2] >= settled_ns for c in chain):
                            return None
                        links.append([e.path, os.path.realpath(e.path), os.path.exists(e.path),
                                      chain])
                    if e.is_dir(follow_symlinks=True):
                        # a plain subdirectory of a resolved one is resolved already
                        stack.append(os.path.realpath(e.path) if e.is_symlink() else e.path)
            if len(dirs) + len(links) > TREE_MAX:
                return None
    except OSError:
        return None
    return [sorted(dirs), sorted(links)]


def _tree_holds(tree) -> bool:
    try:
        dirs, links = tree
        for d, dev, ino, mtime, ctime in dirs:
            st = os.stat(d)
            if (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns) != (dev, ino, mtime, ctime):
                return False
        for path, real, there, chain in links:
            if os.path.realpath(path) != real or os.path.exists(path) != there \
                    or not _chain_holds(chain):
                return False
    except (OSError, TypeError, ValueError):
        return False
    return True


def _digest(tree) -> str:
    return hashlib.sha256(json.dumps(tree, separators=(",", ":")).encode()).hexdigest()


def _remember(root: str, digest: str, tree) -> None:
    with _TREES_LOCK:
        _TREES.pop(root, None)
        _TREES[root] = (digest, tree)
        while len(_TREES) > _TREES_MAX:
            _TREES.pop(next(iter(_TREES)))
