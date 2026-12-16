"""The key a process-wide cache holds a value read from one file under, in one place.

Every cache of a value the scheduler reads from a bundle or checkout file derives its key here. The
key is the path and the sha256 of the bytes the file holds (``key``), taken from rsi_core.identity's
digests: memoized by the file's full stat (device, inode, size, mtime and ctime in ns), and never
trusted on a stat taken within ``identity.RACY_NS`` of the file's last change, because a second
write in the same clock tick can keep every stat field. So a rewrite in place misses even when it
keeps the size and the mtime, and a touch or a copy of the same bytes still hits.

A value is stored under the sha256 of the very bytes it was parsed from, which one descriptor read
(``read``, ``load_pickle``), never under a digest taken before or after the read. So a key and its
value cannot disagree, whatever happens to the path while the file is read: a rewrite, a copy over
it, or a symbolic link that moves and moves back. A compressed artifact's bytes go from the
descriptor to zstd unseen, so its digest is identity's digest of the file that descriptor opened,
taken only when the file still has the descriptor's stat and had settled before the read began;
otherwise the value is handed out but not kept.

A value built from many files (a Scheduler, the fast-load tables) cannot be read from one
descriptor, so its builder takes ``guard`` of the files before and after the build and keeps the
value only when the two are equal. A guard is each file's full stat and every symbolic link met on
its path, not its digest: it compares two moments of one build, and a digest would make every cold
build hash the bundle's floor files (1.5 GB) once more. A link that moves to another file and back
during the build leaves the file it names unchanged, which is why the links are in it. A builder
whose files are those it reads through ``cached`` can instead keep what ``recording`` collects and
ask ``current`` before it reuses the value: each recorded key is the key of the bytes the value
was built from.
"""

import contextlib
import contextvars
import hashlib
import io
import os
import pickle
import time

import artifact_io
from rsi_core import identity, plain_pickle, treewalk

_RECORD = contextvars.ContextVar("input_identity_record", default=None)
#: the second element of a key whose file is there but whose bytes cannot be had or named: no
#: cached value answers it, a missing file's included, and ``current`` never vouches for it
UNREADABLE = "unreadable"


def key(path, resolve=False):
    """``(path, sha256)`` of the bytes of the file ``path`` names (``resolve``: of the physical
    file behind artifact_io's raw or ``.zst`` alias), ``(path, None)`` when there is none, and
    ``(path, UNREADABLE)`` when its bytes cannot be had (the read says why)."""
    if path is None:
        return (None, None)
    try:
        physical = artifact_io.resolve(path) if resolve else path
        sha = identity.digest(physical)
        identity.note(physical)
        return (path, sha)
    except (FileNotFoundError, NotADirectoryError):
        identity.note_absent(path)
        return (path, None)
    except (OSError, artifact_io.ArtifactError):
        identity.unknown('an artifact content key could not be read')
        return (path, UNREADABLE)       # the read itself refuses an ambiguous alias


def _stat_key(path, resolve):
    """``(path, dev, ino, size, mtime_ns, ctime_ns)`` of the file ``path`` names, ``(path, None)``
    when there is none: what ``guard`` compares."""
    if path is None:
        return (None, None)
    try:
        st = os.stat(artifact_io.resolve(path) if resolve else path)
    except (OSError, artifact_io.ArtifactError):
        return (path, None)
    return (path,) + artifact_io._stat_key(st)


def _bound(physical, sig, began_ns):
    """The sha256 of the bytes a descriptor read from the file ``physical`` (``sig``, the stat
    the descriptor had the whole read long, which began at ``began_ns``), or None. It is
    identity's digest of that file while the file still has that stat and had settled before the
    read began: a stat that stays put hides a change only within one clock tick of it."""
    if began_ns - max(sig[3], sig[4]) < identity.RACY_NS:
        return None
    try:
        now, sha = identity.stat_digest(physical)
    except OSError:
        return None
    return sha if now == tuple(sig) else None


def read(path, resolve=False):
    """``(sha256, bytes)`` of the file ``path`` names, read from one descriptor whose stat is the
    same before and after the read (``resolve``: the decompressed bytes of artifact_io's raw or
    ``.zst`` alias). The sha256 is of the physical file's bytes, the one ``key`` gives them; None
    when a compressed file's bytes cannot be named (_bound). Raises artifact_io.ArtifactError
    when the file changed mid-read."""
    if resolve:
        seen = []
        began = time.time_ns()
        with artifact_io.open_artifact(path, seen=seen) as stream:
            data = stream.read()
        if len(data) == seen[0][2]:
            # a raw file's stream is its bytes. A compressed file this size would be named by
            # its logical bytes, a key no lookup of it computes, so that costs a miss at most
            return hashlib.sha256(data).hexdigest(), data
        try:
            physical = artifact_io.resolve(path)
        except (OSError, artifact_io.ArtifactError):
            return None, data
        return _bound(physical, seen[0], began), data
    with open(path, "rb") as f:
        before = artifact_io._stat_key(os.fstat(f.fileno()))
        data = f.read()
        if artifact_io._stat_key(os.fstat(f.fileno())) != before:
            raise artifact_io.ArtifactError(f"{path} changed while it was read")
    return hashlib.sha256(data).hexdigest(), data


def load_pickle(path):
    """``(sha256, value)`` of a pickle artifact, the sha256 as ``read`` gives it for the file
    the pickle came from. Refused as artifact_io.load_pickle refuses: a bad pickle, or bytes
    after it."""
    sha, data = read(path, resolve=True)
    try:
        with artifact_io.gc_disabled():
            reader = plain_pickle.Unpickler(io.BytesIO(data), plain_pickle.class_table())
            value = reader.load()
    except (EOFError, pickle.UnpicklingError, ValueError, TypeError, AttributeError,
            ImportError, IndexError) as exc:
        raise artifact_io.ArtifactError(f"invalid pickle artifact {path}: {exc}") from exc
    if reader.consumed() != len(data):
        raise artifact_io.ArtifactError(f"pickle artifact has trailing bytes: {path}")
    return sha, value


def _hit(cache, k, extra):
    """The cached value for key k, or the absent marker."""
    if k[1] == UNREADABLE:
        return _MISS
    return cache.get(k + tuple(extra), _MISS)


_MISS = object()


def cached(cache, path, parse, resolve=False, extra=(), missing=False):
    """``parse(bytes)`` of the file ``path`` names, held in ``cache`` under the path and the
    sha256 of the bytes it parsed (``read``), plus ``extra``. A lookup takes the file's digest
    (``key``), so a rewrite misses and a touch hits. ``missing``: a file that is not there gives
    ``parse(None)``, else the read's FileNotFoundError is raised."""
    k = key(path, resolve)
    got = _hit(cache, k, extra)
    if got is not _MISS:
        return _used(resolve, k, got)
    try:
        sha, data = read(path, resolve)
    except FileNotFoundError:
        if not missing:
            raise
        value = parse(None)
        if k[1] is None and key(path, resolve) == k:
            cache[k + tuple(extra)] = value
        return _used(resolve, k, value)
    value = parse(data)
    return _kept(cache, resolve, path, sha, extra, value)


def cached_pickle(cache, path, extra=(), transform=None):
    """A pickle artifact held under the sha256 of the bytes it was read from.

    An optional pure ``transform(value)`` runs before the value is exposed;
    its function identity also separates entries in this in-memory cache.
    """
    extra = tuple(extra) + (() if transform is None else (transform,))
    k = key(path, True)
    got = _hit(cache, k, extra) if k[1] is not None else _MISS
    if got is not _MISS:
        return _used(True, k, got)
    sha, value = load_pickle(path)
    if transform is not None:
        value = transform(value)
    return _kept(cache, True, path, sha, extra, value)


def _kept(cache, resolve, path, sha, extra, value):
    """Keep value under the bytes' key, or hand it out unkept when they could not be named."""
    if sha is None:
        return _used(resolve, (path, UNREADABLE), value)
    cache[(path, sha) + tuple(extra)] = value
    return _used(resolve, (path, sha), value)


def _used(resolve, k, value):
    got = _RECORD.get()
    if got is not None:
        got.append((resolve, k))
    return value


@contextlib.contextmanager
def recording():
    """Collect, in a list, the key of every value ``cached`` and ``cached_pickle`` hand out in
    this block: the keys of the bytes whatever is built from those values was built from."""
    got = []
    token = _RECORD.set(got)
    try:
        yield got
    finally:
        _RECORD.reset(token)


def current(recorded) -> bool:
    """Every file ``recording`` saw still holds the bytes it was read with (an unnamed read never
    does)."""
    return all(k[1] != UNREADABLE and key(k[0], resolve) == k for resolve, k in recorded)


def sha256(cache, path):
    """sha256 (hex) of the file ``path`` names, or None when it is not there; held as ``cached``
    holds a parse."""
    return cached(cache, path, lambda b: None if b is None else hashlib.sha256(b).hexdigest(),
                  missing=True)


def _links(path):
    """``(link, inode, ctime_ns, target)`` of every symbolic link met while resolving ``path``,
    in order; the walk stops at the first missing component."""
    return treewalk.trace_links(path)


def guard(paths, resolve=True):
    """What a build that reads ``paths`` is checked against afterwards: each file's full stat and
    the symbolic links on its path. Equal before and after the build means no file it read
    changed and no link on the way to one moved, so the build read the files the keys name."""
    out = []
    for p in paths:
        k = _stat_key(p, resolve)
        if p is None:
            out.append(k)
            continue
        try:
            phys = artifact_io.resolve(p) if resolve else p
        except (OSError, artifact_io.ArtifactError):
            phys = p
        out.append(k + (_links(phys),))
    return tuple(out)
