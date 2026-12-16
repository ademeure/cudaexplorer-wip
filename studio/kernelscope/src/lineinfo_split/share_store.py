"""The share-link store: content-addressed bundles of one kernel's build, as the page draws its Source
and SASS panes from it.

A bundle is ``{"format": "kscope-share@2", "name", "view"}``: the kernel's name and the closed projection of
its build (``artifact_view.view_of``, which carries the source files). Its id is the base64url SHA-256 of its
canonical JSON (keys sorted, no extra whitespace), 43 characters with no padding, so the same build under the
same name always gives the same link and is stored once.

The store holds ``<id[0:2]>/<id>.json.gz`` per link, beside ``<id>.who.jsonl``, the operator's record of who
made it, which nothing serves. Every change takes one exclusive lock, so a sweep never deletes a link that is
being opened, and a bundle is encoded before it, so a large one never holds up the store. A link lives
``keep_s`` (7 days) from its creation, which is its file's mtime: a share of the same bytes again starts its 7
days over, and opening it never extends them. A new link that would take
the store past its budget first evicts the oldest links, a daily sweep removes the links past their 7 days,
and the store keeps the day's count of saves itself, so every serve that shares it agrees. A creator record
counts toward the budget, and is written before its link becomes readable. The clock is passed in, so the
tests run these rules on a fake one.

A serve stores the links its own people make (serve/share_ops.py); a people front stores the bundles the
sharers' serves make, through the same :class:`ShareStore`. Either way the store keeps only the closed
projection of a view, whatever its caller handed it.

The store's root holds a marker file, so a route refuses every file below it wherever the store is renamed,
moved or copied to. The store empties a file before it lets go of it, by a replace or a removal, so a hard
link someone made to a creator record never keeps its bytes past the time the store holds that file and a
route refuses it.
"""
from __future__ import annotations

import base64
import contextlib
import fcntl
import gzip
import hashlib
import json
import os
import re
import stat
import time
import zlib
from typing import Callable, Iterator, List, Optional, Tuple

from rsi_core import io as _rio

from .served_lifetimes import note_file

FORMAT = "kscope-share@2"
SHARE_DIR_ENV = "KSCOPE_SHARE_DIR"
#: the header the page reads a link by (GET api/share), so its id or token goes in no URL path or query, where a log, a
#: proxy or a browser's history could keep it
SHARE_HEADER = "X-KScope-Share"
# the default store under the user's state dir, when KSCOPE_SHARE_DIR is unset
DEFAULT_SUBDIR = ("kernelscope", "shares")

MAX_STORED_BYTES = 512 * 1024             # after gzip at level 9: about 80 bytes a SASS row
MAX_INFLATED_BYTES = 8 * 1024 * 1024      # the canonical bytes; also caps a gzip bomb on read
MAX_NAME_CHARS = 128
KEEP_S = 7 * 86400                        # a link lives this long from its creation
STORE_MAX_BYTES = 5 * 1000 ** 3           # the oldest go first past this
SAVES_PER_DAY = 5000                      # successful saves a UTC day for the whole store, hits too
SWEEP_EVERY_S = 86400
WHO_MAX_LINES = 1000                      # past this, the first line and the newest 999 stay

ID_LEN = 43
_ID_RE = re.compile(r"[A-Za-z0-9_-]{43}\Z")
_KEYS = frozenset({"format", "name", "view"})
# how the canonical bytes of a bundle of this format begin ("format" sorts first)
_FORMAT_START = b'{"format":%s,' % json.dumps(FORMAT).encode()

_LINK_SUFFIX = ".json.gz"
_WHO_SUFFIX = ".who.jsonl"
_TMP_PREFIX = ".tmp-"                      # the temp files of writes before rsi_core.io's (_is_temp)
_LOCK = ".lock"
STORE_MARKER = ".kscope-share-store"      # in the root: every file below it is the store's
_SWEPT = ".swept"                         # its mtime is the last sweep
_TODAY = ".today.json"                    # {"day", "saves"}: the store's own count of saves


class ShareRefused(ValueError):
    """A bundle or request the store will not take, with a code a reply carries."""

    def __init__(self, code: str, error: str, *, retry_after_s: Optional[int] = None):
        super().__init__(error)
        self.code = code
        self.error = error
        self.retry_after_s = retry_after_s


# KSCOPE_SHARE_DIR=off: this serve offers no share links, keeps no store and checks no overlap
SHARE_OFF = "off"


def share_links_off() -> bool:
    return os.environ.get(SHARE_DIR_ENV, "").strip() == SHARE_OFF


def share_dir() -> str:
    """The store's directory: KSCOPE_SHARE_DIR, which must be absolute, else
    ``${XDG_STATE_HOME:-~/.local/state}/kernelscope/shares``. Either way it lies outside every tree a
    serve serves (:func:`served_overlap`), and several serves on one box may share it, because the
    store is content-addressed and keeps its own daily count. ``off`` has no store and raises."""
    raw = os.environ.get(SHARE_DIR_ENV, "").strip()
    if raw == SHARE_OFF:
        raise ShareRefused("share_off", f"share links are off on this serve ({SHARE_DIR_ENV}=off)")
    if raw:
        if not os.path.isabs(raw):
            raise ShareRefused("share_dir_bad", f"{SHARE_DIR_ENV} must be an absolute path, "
                                                f"got {raw!r}")
        return raw
    return _default_dir()


def _default_dir() -> str:
    state = os.environ.get("XDG_STATE_HOME", "").strip() or os.path.join(
        os.path.expanduser("~"), ".local", "state")
    return os.path.join(state, *DEFAULT_SUBDIR)


def served_overlap(share: str, served_roots) -> Optional[str]:
    """Why ``share`` may not hold the store of a serve whose static routes serve ``served_roots``,
    or None. A creator record must never be readable through any route, so the share dir, by
    realpath, may be neither inside nor equal to a served root, nor hold one."""
    real = os.path.realpath(share)
    for root in served_roots:
        if not root:
            continue
        r = os.path.realpath(root)
        if real == r or real.startswith(r.rstrip(os.sep) + os.sep) \
                or r.startswith(real.rstrip(os.sep) + os.sep):
            return (f"the share dir {real} overlaps {r}, which this serve reads files from, so a "
                    f"link's creator record could reach a client: move the store outside it with "
                    f"{SHARE_DIR_ENV}=<dir>, or set {SHARE_DIR_ENV}=off")
    return None


def valid_id(sid) -> bool:
    return isinstance(sid, str) and bool(_ID_RE.match(sid))


def share_id(canonical: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(canonical).digest()).rstrip(b"=").decode("ascii")


def bundle_error(bundle) -> Optional[str]:
    """Why ``bundle`` is not a kscope-share@2 bundle to store, or None."""
    if not isinstance(bundle, dict) or set(bundle) != _KEYS:
        return f"a bundle is exactly {sorted(_KEYS)}"
    if bundle["format"] != FORMAT:
        return f"format must be {FORMAT!r}"
    name = bundle["name"]
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME_CHARS \
            or any(ord(c) < 32 for c in name):
        return f"name must be 1-{MAX_NAME_CHARS} printable characters"
    if not isinstance(bundle["view"], dict) or not bundle["view"]:
        return "view must be a build's view (artifact_view.view_of)"
    return None


def encode(bundle: dict) -> Tuple[str, bytes, bytes]:
    """``(id, canonical bytes, gzip bytes)`` of a valid bundle, with its view cut to the closed projection, or
    ShareRefused."""
    from .artifact_view import view_of
    why = bundle_error(bundle)
    if why:
        raise ShareRefused("share_bad_bundle", why)
    try:
        raw = json.dumps(dict(bundle, view=view_of(bundle["view"])), sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, UnicodeEncodeError) as e:
        raise ShareRefused("share_bad_bundle", f"the view is not plain JSON text: {e}") from None
    if len(raw) > MAX_INFLATED_BYTES:
        raise ShareRefused("share_too_large", f"the bundle is {len(raw)} bytes; at most "
                                              f"{MAX_INFLATED_BYTES} before compression")
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    if len(gz) > MAX_STORED_BYTES:
        raise ShareRefused("share_too_large", f"the bundle compresses to {len(gz)} bytes; at most "
                                              f"{MAX_STORED_BYTES}")
    return share_id(raw), raw, gz


def inflate(gz: bytes) -> bytes:
    """The canonical bytes of a stored link, refusing past MAX_INFLATED_BYTES or a broken stream."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = d.decompress(gz, MAX_INFLATED_BYTES + 1)
        if len(out) <= MAX_INFLATED_BYTES and not d.unconsumed_tail:
            out += d.flush()
    except zlib.error as e:
        raise ShareRefused("share_corrupt", f"the stored link does not inflate: {e}") from None
    if len(out) > MAX_INFLATED_BYTES or d.unconsumed_tail:
        raise ShareRefused("share_corrupt", "the stored link inflates past the cap")
    if not d.eof or d.unused_data:
        raise ShareRefused("share_corrupt", "the stored link is not one whole gzip stream")
    return out


def _is_file(path: str) -> Optional[os.stat_result]:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    return st if stat.S_ISREG(st.st_mode) else None


def _read(path: str, cap: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        return f.read(cap)


def _open_to_empty(path: str) -> Optional[int]:
    """A write fd on the regular file at ``path``, or None when there is none: a symlink there is
    never followed, so emptying never reaches a file outside the store."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        return None
    return fd


def _is_temp(name: str) -> bool:
    """A temporary file of a store write: rsi_core.io's name, or the one writes used before it."""
    return name.startswith(_TMP_PREFIX) or _rio.is_temp_name(name)


def _let_go(path: str) -> bool:
    """Remove a store file, emptied first (the module's docstring); False when there is none."""
    fd = _open_to_empty(path)
    try:
        if fd is not None:
            os.ftruncate(fd, 0)
        os.unlink(path)
    except FileNotFoundError:
        return False
    finally:
        if fd is not None:
            os.close(fd)
    return True


def _share_real() -> Optional[str]:
    if share_links_off():
        # no store of this serve's, but one an earlier run left at the default stays unreadable
        return os.path.realpath(_default_dir())
    try:
        return os.path.realpath(share_dir())
    except ShareRefused:
        return None                      # a bad share dir, which refuses at start


def _in(real: str, share: str) -> bool:
    return real == share or real.startswith(share.rstrip(os.sep) + os.sep)


def _marked(d: str) -> bool:
    """Whether directory ``d`` or one above it holds the store marker: it is in a store, though
    not the configured one, as after a rename or a copy."""
    while True:
        if os.path.lexists(os.path.join(d, STORE_MARKER)):
            return True
        up = os.path.dirname(d)
        if up == d:
            return False
        d = up


def inside_share_dir(path: str) -> bool:
    """Whether ``path``, by realpath, is the share dir, lies inside it, or lies in a store found
    by its marker."""
    share = _share_real()
    real = os.path.realpath(path)
    if share is not None and _in(real, share):
        return True
    return _marked(real if os.path.isdir(real) else os.path.dirname(real))


class InShareDir(FileNotFoundError):
    """A file a route would serve lies in the share store, or in a root its caller refused:
    answered as a missing file."""


def fd_in_share_dir(fd: int, path: str, refuse=()) -> bool:
    """Whether the file open at ``fd`` is the share store's, or lies in one of the ``refuse``
    roots (realpaths): judged by the object the fd holds (its /proc link), so the check and the
    read see the same file whatever links or second decodings lead there.

    That is a file in the configured store, a file below a directory holding the store's marker
    (a store renamed, moved or copied), or a hard link to a file the store holds. The store
    empties a file before it lets go of it, so a hard link that this no longer matches holds no
    record."""
    st = os.fstat(fd)
    share = _share_real()
    if share is not None and _hard_link_into(st, share):
        return True
    try:
        real = os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        # no /proc: the realpath, held to the fd by device and inode
        real = os.path.realpath(path)
        try:
            b = os.stat(real)
        except OSError:
            return True
        from .statkey import inode_key
        if inode_key(st) != inode_key(b):
            return True
    if any(_in(real, root) for root in refuse):
        return True
    if share is not None and _in(real, share):
        return True
    return _marked(real if stat.S_ISDIR(st.st_mode) else os.path.dirname(real))


def _hard_link_into(st: os.stat_result, share: str) -> bool:
    """Whether the file ``st`` describes is a hard link to a file of the store: a second name for
    the same inode, which its /proc link would show under the name it was opened by. Only a file
    with more than one link on the store's file system is looked up, so the scan stays rare."""
    try:
        if not stat.S_ISREG(st.st_mode) or st.st_nlink < 2 or os.stat(share).st_dev != st.st_dev:
            return False
        with os.scandir(share) as shards:
            for shard in shards:
                if len(shard.name) != 2 or not shard.is_dir(follow_symlinks=False):
                    continue
                with os.scandir(shard.path) as it:
                    for e in it:
                        if e.inode() == st.st_ino:
                            return True
    except OSError:
        return False
    return False


def open_served(path, flags: int = os.O_RDONLY, refuse=()) -> int:
    """Open ``path`` for a route that sends its bytes or its listing to a client, refusing a file
    or directory of the share store, or of a ``refuse`` root (:func:`fd_in_share_dir`), with
    InShareDir (a FileNotFoundError, so a route answers it as a missing file). Every read of a file by a path a client names goes
    through here. So do three readers of the serve's own files by their role: the artifact loader (share_create
    reads the build it shares through it, because a link republishes what it reads), project_load and the plan
    reader.

    The other role readers do not. Only the serve's own Unix user, or root, can put a hard link to a
    creator record where they read, and either can as well copy the record there, which no reader
    can tell from any other file."""
    fd = os.open(path, flags | os.O_CLOEXEC)
    try:
        inside = fd_in_share_dir(fd, os.fspath(path), refuse)
    except BaseException:
        os.close(fd)
        raise
    if inside:
        os.close(fd)
        raise InShareDir(2, "No such file or directory", os.fspath(path))
    return fd


def open_served_file(path, mode: str = "rb", refuse=(), **kw):
    """:func:`open_served` as a file object; ``kw`` goes to ``open`` (an encoding)."""
    fd = open_served(path, refuse=refuse)
    try:
        note_file(fd)
        if 'b' in mode:
            kw.setdefault('buffering',0)
        return os.fdopen(fd,mode,**kw)
    except BaseException:
        os.close(fd)
        raise


@contextlib.contextmanager
def served_path(path):
    """A path naming the very file :func:`open_served` checked, for a reader that opens by name
    (h5py): on Linux the open fd's /proc link while the block runs, else ``path`` itself."""
    stream = open_served_file(path)
    fd = stream.fileno()
    try:
        proc = f"/proc/self/fd/{fd}"
        yield proc if os.path.exists(proc) else os.fspath(path)
    finally:
        stream.close()


# opens an entry to judge it without reading it, and without blocking on a FIFO
_O_PATH = getattr(os, "O_PATH", os.O_RDONLY | os.O_NONBLOCK)


def listdir_served(path, refuse=()) -> List[str]:
    """The names in a directory a route lists for a client, refusing the share store and leaving
    out every entry :func:`open_served` would refuse, so a listing never names a store file."""
    fd = open_served(path, os.O_RDONLY | os.O_DIRECTORY, refuse)
    try:
        return [name for name in os.listdir(fd)
                if not _entry_in_share_dir(fd, os.path.join(os.fspath(path), name), refuse)]
    finally:
        os.close(fd)


def _entry_in_share_dir(dfd: int, path: str, refuse=()) -> bool:
    try:
        fd = os.open(os.path.basename(path), _O_PATH | os.O_CLOEXEC, dir_fd=dfd)
    except OSError:
        return False                     # one it cannot open, as a dangling link: listed as before
    try:
        return fd_in_share_dir(fd, path, refuse)
    finally:
        os.close(fd)


class ShareStore:
    """One store directory. ``clock`` gives the time in seconds; every rule reads it."""

    def __init__(self, root: str, *, clock: Callable[[], float] = time.time,
                 max_bytes: int = STORE_MAX_BYTES, keep_s: float = KEEP_S,
                 saves_per_day: int = SAVES_PER_DAY, who_max_lines: int = WHO_MAX_LINES):
        self.root = root
        self.clock = clock
        self.max_bytes = max_bytes
        self.keep_s = keep_s
        self.saves_per_day = saves_per_day
        self.who_max_lines = who_max_lines
        self._tidied = False

    # -- paths and the lock -------------------------------------------------------------
    def link_path(self, sid: str) -> str:
        return os.path.join(self.root, sid[:2], sid + _LINK_SUFFIX)

    def who_path(self, sid: str) -> str:
        return os.path.join(self.root, sid[:2], sid + _WHO_SUFFIX)

    def _ensure_root(self) -> None:
        if os.path.islink(self.root):
            raise ShareRefused("share_dir_bad", "the share dir is a symlink")
        os.makedirs(self.root, mode=0o700, exist_ok=True)
        marker = os.path.join(self.root, STORE_MARKER)
        if not os.path.lexists(marker):
            os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600))

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self._ensure_root()
        fd = os.open(os.path.join(self.root, _LOCK), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if not self._tidied:
                self._tidy_root()
                self._tidied = True
            yield
        finally:
            os.close(fd)

    def _tidy_root(self) -> None:
        """Remove the root's temporary files. Every write happens under the lock, so one found
        while holding it is a crashed writer's."""
        with os.scandir(self.root) as it:
            for e in it:
                if _is_temp(e.name) and e.is_file(follow_symlinks=False):
                    with contextlib.suppress(OSError):
                        os.unlink(e.path)

    def _shard(self, sid: str, create: bool) -> Optional[str]:
        d = os.path.join(self.root, sid[:2])
        if os.path.islink(d):
            raise ShareRefused("share_dir_bad", f"the share shard {sid[:2]!r} is a symlink")
        if create:
            os.makedirs(d, mode=0o700, exist_ok=True)
        return d if os.path.isdir(d) else None

    # -- what the store holds -----------------------------------------------------------
    def _links(self) -> List[Tuple[float, int, str]]:
        """``(creation, bytes with the creator record, id)`` of every link, plus orphan
        records and stale temp files removed on the way."""
        out = []
        try:
            shards = list(os.scandir(self.root))
        except FileNotFoundError:
            return out
        for shard in shards:
            if len(shard.name) != 2 or not shard.is_dir(follow_symlinks=False):
                continue
            names = {e.name: e for e in os.scandir(shard.path)}
            for nm, e in names.items():
                if not e.is_file(follow_symlinks=False):
                    continue
                if nm.endswith(_LINK_SUFFIX):
                    sid = nm[:-len(_LINK_SUFFIX)]
                    st = e.stat(follow_symlinks=False)
                    who = names.get(sid + _WHO_SUFFIX)
                    size = st.st_size + (who.stat(follow_symlinks=False).st_size if who else 0)
                    out.append((st.st_mtime, size, sid))
                elif nm.endswith(_WHO_SUFFIX) and nm[:-len(_WHO_SUFFIX)] + _LINK_SUFFIX not in names:
                    # a record whose link is gone (a crash between the two unlinks)
                    with contextlib.suppress(OSError):
                        _let_go(e.path)
                elif _is_temp(nm):
                    # every write holds the lock, so a temporary file seen under it is a crash's
                    with contextlib.suppress(OSError):
                        _let_go(e.path)
        return out

    def _drop(self, sid: str) -> bool:
        gone = False
        for p in (self.link_path(sid), self.who_path(sid)):
            if _let_go(p):
                gone = gone or p.endswith(_LINK_SUFFIX)
        return gone

    def usage(self) -> int:
        """Bytes the links and their creator records take."""
        with self._locked():
            return sum(size for _t, size, _s in self._links())

    def ids(self) -> List[str]:
        with self._locked():
            return sorted(sid for _t, _z, sid in self._links())

    # -- the rules ----------------------------------------------------------------------
    def _sweep_locked(self, now: float) -> List[str]:
        gone = [sid for t, _z, sid in self._links() if now - t > self.keep_s]
        for sid in gone:
            self._drop(sid)
        p = os.path.join(self.root, _SWEPT)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        os.utime(p, (now, now))
        return gone

    def sweep(self) -> List[str]:
        """Remove every link past its ``keep_s``; returns their ids."""
        with self._locked():
            return self._sweep_locked(self.clock())

    def _maybe_sweep(self, now: float) -> None:
        st = _is_file(os.path.join(self.root, _SWEPT))
        if st is None or now - st.st_mtime >= SWEEP_EVERY_S or now < st.st_mtime:
            self._sweep_locked(now)

    def _make_room(self, need: int, keep: str) -> None:
        """Evict the oldest links, never ``keep``, until ``need`` more bytes fit."""
        links = sorted(entry for entry in self._links() if entry[2] != keep)
        total = sum(size for _t, size, _s in self._links())
        while links and total + need > self.max_bytes:
            _t, size, sid = links.pop(0)
            self._drop(sid)
            total -= size
        if total + need > self.max_bytes:
            raise ShareRefused("share_store_full", "the share store has no room for this link and "
                                                   "its record, even with every other link evicted")

    def _day_count(self, now: float) -> Tuple[int, int]:
        day = int(now // 86400)
        p = os.path.join(self.root, _TODAY)
        try:
            doc = json.loads(_read(p, 4096))
            if isinstance(doc, dict) and doc.get("day") == day and isinstance(doc.get("saves"), int):
                return day, doc["saves"]
        except (OSError, ValueError):
            pass
        return day, 0

    def _write_atomic(self, path: str, data: bytes, mtime: Optional[float] = None) -> None:
        """Write ``path`` whole (0600, flushed: a person's link), then empty the file it replaced,
        so a hard link to the old record keeps none of its bytes (the module's docstring)."""
        old = None
        try:
            with _rio.atomic_open(path, create_mode=0o600) as f:
                f.write(data)
                if mtime is not None:
                    f.flush()
                    os.utime(f.fileno(), (mtime, mtime))
                old = _open_to_empty(path)          # before the rename puts the new file there
            if old is not None:
                os.ftruncate(old, 0)
        finally:
            if old is not None:
                os.close(old)

    def _record_with(self, old: Optional[bytes], who: dict) -> Optional[bytes]:
        """The creator record with ``who`` appended, or None when the same user already has a line;
        it keeps the first line and the newest ``who_max_lines - 1``."""
        lines = [ln for ln in (old or b"").split(b"\n") if ln]
        for ln in lines:
            try:
                if json.loads(ln).get("user") == who.get("user"):
                    return None
            except (ValueError, AttributeError):
                continue
        lines.append(json.dumps(who, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        if len(lines) > self.who_max_lines:
            lines = lines[:1] + lines[len(lines) - (self.who_max_lines - 1):]
        return b"\n".join(lines) + b"\n"

    # -- the operations -----------------------------------------------------------------
    def put(self, bundle: dict, who: Optional[dict] = None) -> Tuple[str, float]:
        """Store ``bundle`` and return ``(its id, when it expires)``; a link already there starts its 7 days
        over. ``who`` (address, user, user agent) goes to the link's creator record, with the time.

        The record is written before the bundle becomes readable, the space both take is made first, and
        the day's count moves last: a failed write undoes what this call wrote, so no link is ever left
        without its record and a failure is never counted."""
        sid, _raw, gz = encode(bundle)
        with self._locked():
            now = self.clock()
            created = int(now)
            self._maybe_sweep(now)
            day, saves = self._day_count(now)
            # refused for a link already there too, so the reply never says whether it existed
            if saves >= self.saves_per_day:
                raise ShareRefused(
                    "share_rate_limited",
                    f"this server's store took its {self.saves_per_day} share links today; "
                    "try again tomorrow (UTC)",
                    retry_after_s=max(1, int((day + 1) * 86400 - now + 0.999)))
            path, wpath = self.link_path(sid), self.who_path(sid)
            self._shard(sid, create=True)
            st = _is_file(path)
            old = _read(wpath, 64 << 20) if st is not None and _is_file(wpath) is not None else None
            record = self._record_with(old, dict(who, t=round(now, 3))) if who is not None else None
            need = (len(gz) if st is None else 0) + \
                (len(record) - len(old or b"") if record is not None else 0)
            if need > 0:
                self._make_room(need, keep=sid)
            undo: List[Callable[[], None]] = []
            try:
                if record is not None:
                    self._write_atomic(wpath, record)
                    undo.append((lambda: self._write_atomic(wpath, old)) if old is not None
                                else (lambda: _let_go(wpath)))
                # the file's mtime is the link's creation, a share of the same bytes again included
                if st is None:
                    self._write_atomic(path, gz, mtime=created)
                    undo.append(lambda: _let_go(path))
                else:
                    os.utime(path, (created, created))
                    undo.append(lambda: os.utime(path, (st.st_atime, st.st_mtime)))
                self._write_atomic(os.path.join(self.root, _TODAY),
                                   json.dumps({"day": day, "saves": saves + 1}).encode())
            except BaseException:
                for step in reversed(undo):
                    with contextlib.suppress(OSError):
                        step()
                raise
        return sid, created + self.keep_s

    def get(self, sid: str) -> Optional[Tuple[bytes, bytes, float]]:
        """``(gzip bytes, canonical bytes, when it expires)`` of a link, or None when there is none: a link
        past its ``keep_s`` is gone, swept or not, and a link of an earlier format is none. Opening a link
        never extends it."""
        if not valid_id(sid):
            raise ShareRefused("bad_share_id", "a share id is 43 base64url characters")
        with self._locked():
            now = self.clock()
            self._maybe_sweep(now)
            path = self.link_path(sid)
            st = _is_file(path)
            if st is None:
                return None
            if now - st.st_mtime > self.keep_s:
                self._drop(sid)
                return None
            gz = _read(path, MAX_STORED_BYTES + 1)
        if len(gz) > MAX_STORED_BYTES:
            raise ShareRefused("share_corrupt", "the stored link is over the size cap")
        raw = inflate(gz)
        if not raw.startswith(_FORMAT_START):
            return None                  # a link of another format, such as kscope-share@1, whose page is gone
        if share_id(raw) != sid:
            raise ShareRefused("share_corrupt", "the stored link does not hash to its id")
        return gz, raw, st.st_mtime + self.keep_s

    def remove(self, sid: str) -> bool:
        """Delete a link and its creator record; False when there was none."""
        if not valid_id(sid):
            raise ShareRefused("bad_share_id", "a share id is 43 base64url characters")
        with self._locked():
            if self._shard(sid, create=False) is None:
                return False
            return self._drop(sid)

    def makers(self, sid: str) -> List[str]:
        """The creator record's lines, for the operator."""
        if not valid_id(sid):
            raise ShareRefused("bad_share_id", "a share id is 43 base64url characters")
        with self._locked():
            path = self.who_path(sid)
            if _is_file(path) is None:
                return []
            return [ln.decode("utf-8", "replace") for ln in _read(path, 64 << 20).split(b"\n") if ln]
