"""Serve-side file watch (docs/FILE_WATCH.md §2): for a serve on a remote box
whose files the user edits there, the serve stats them and the UI long-polls
for change events carrying the new text.

A watch reads anything the serve user can, so it is off until the operator
names roots (``KSCOPE_WATCH_ROOTS`` or ``--watch-root``). A path must resolve
under a root when added, and every open walks from the root's directory fd with
``O_NOFOLLOW`` per component (no symlink below the root, no check/read race),
reading only regular files (a FIFO cannot block the poll). The in-memory
registry is polled twice a second by one thread (no inotify: works on NFS and
sshfs). A poll with ``sync`` waits for that thread to finish a pass that
started after the poll arrived, so it sees a save the loop had not reached
yet. Ids carry a per-boot nonce, so a restarted serve never reuses an id an
old page still holds. A watched file that is not UTF-8 is refused by name
(source_text.SourceNotUtf8, code ``source_not_utf8``): its text never reaches
the page with a byte replaced, and a sync never writes over it.
"""
from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat as _st
import threading
import time
from typing import Dict, List, Optional, Tuple

from rsi_core.io import atomic_open

from ..source_text import SourceNotUtf8, cut_short, utf8_text

TEXT_CAP_BYTES = 2 * 1024 * 1024
MAX_WAIT_S = 25.0
# long-polls held open at once; beyond that a poll answers ``busy`` with ``retry_ms``
MAX_WAITERS = 8
BUSY_RETRY_MS = 1000
# the longest display name kept (echoed in every snapshot)
MAX_NAME = 256
POLL_S = 0.5
# No pass starts sooner than this after the last pass ended, so the sync polls
# of several tabs share passes instead of adding up to a busy loop.
SYNC_GAP_S = 0.05
# A sync poll (?sync=1) waits at most this long for the loop thread's pass,
# which keeps it under the page's 2 s bound on a read of the serve. A poll that
# gives up answers without one and says so (``synced: false``).
SYNC_WAIT_S = 1.0


class _Changed(Exception):
    """A restored file changed between its check and its rename, so the restore publishes nothing."""


class ReadFailed(OSError):
    """A pass could not open, stat or read a watched file for a transient
    reason (TRANSIENT_ERRNOS). It emitted no event for that file and kept its
    old (mtime, size), so the next pass tries again, and the pass counts as
    failed."""


# An add retries a quick transient failure of its own open, fstat or read this
# many times in all, this far apart, before it gives up, so a one-off blip on
# NFS or sshfs does not refuse a file the page is restoring. A failure that
# took ADD_RETRY_S x 2 or longer (a hung mount timing out) is not retried,
# because the add holds _io meanwhile and would stall every other watch.
ADD_TRIES = 3
ADD_RETRY_S = 0.05


def _add_clock() -> float:
    """The clock that times an add's tries (a seam, so a test can say which
    tries were quick without depending on how the box schedules threads)."""
    return time.monotonic()
# a UI mistake must not pin the loop
MAX_WATCHES = 64
# events kept for late pollers; only each watch's newest keeps its text, so
# memory is bounded by watches x cap
MAX_EVENTS = 256


# The errors that say the file system is having trouble right now (a stale
# NFS handle, a timed-out or dropped sshfs or NFS mount, a full fd table), not
# anything about the file. Only these are "error" in open_inside and a failed
# read in a pass or an add; every other errno keeps the meaning it always had
# (missing, or refused).
TRANSIENT_ERRNOS = frozenset(
    getattr(errno, n) for n in ("EIO", "EAGAIN", "EINTR", "ENOMEM", "ETIMEDOUT",
                                "ESTALE", "EBUSY", "ENFILE", "EMFILE",
                                "ENOTCONN", "ECONNRESET", "ECONNABORTED",
                                "ENETDOWN", "ENETUNREACH", "EHOSTUNREACH")
    if hasattr(errno, n))


def _transient_refusal(path: str) -> str:
    return f"{path!r} could not be opened or read just now; try again"


def roots_from_env(value: Optional[str]) -> List[str]:
    out: List[str] = []
    for part in (value or "").split(os.pathsep):
        part = part.strip()
        if part:
            out.append(os.path.realpath(os.path.expanduser(part)))
    return out


def _under(real: str, root: str) -> bool:
    from ..share_store import inside_share_dir
    if inside_share_dir(real):
        return False                       # the share-link store, whatever root holds it
    return real == root or real.startswith(root.rstrip(os.sep) + os.sep)


def dir_identity(path: str) -> Optional[Tuple[int, int]]:
    from ..statkey import inode_key
    try:
        st = os.stat(path)
    except OSError:
        return None
    return inode_key(st) if _st.S_ISDIR(st.st_mode) else None


def open_inside(root: str, real: str,
                root_id: Optional[Tuple[int, int]] = None
                ) -> Tuple[Optional[int], Optional[str]]:
    """Open ``real`` under ``root`` without following any symlink below it ->
    (fd, None) or (None, "missing" | "refused" | "error"). Refused: a symlink,
    a non-directory parent or a non-regular file on the path (a socket in
    place of the file fails its open with ENXIO). Error: one of the
    TRANSIENT_ERRNOS, which say nothing about whether the file is there, so a
    pass must not take them for a deletion. Missing: any other failure,
    which is how the file or the root being gone shows (EACCES too, as it
    always has). ``root_id`` is the root's (st_dev,
    st_ino) at registration: the root is opened by name, so a rename plus a
    symlink at the old name would otherwise lead outside."""
    if not _under(real, root):
        return None, "refused"
    rel = os.path.relpath(real, root)
    parts = [p for p in rel.split(os.sep) if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        return None, "refused"
    try:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as e:
        return None, "error" if e.errno in TRANSIENT_ERRNOS else "missing"
    if root_id is not None:
        from ..statkey import inode_key
        try:
            rst = os.fstat(fd)
        except OSError as e:
            os.close(fd)
            return None, "error" if e.errno in TRANSIENT_ERRNOS else "missing"
        if inode_key(rst) != tuple(root_id):
            os.close(fd)
            return None, "refused"
    dflags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fflags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    for i, p in enumerate(parts):
        last = i == len(parts) - 1
        try:
            nfd = os.open(p, fflags if last else dflags, dir_fd=fd)
        except OSError as e:
            os.close(fd)
            if e.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK) or (
                    last and e.errno == errno.ENXIO):
                return None, "refused"
            return None, "error" if e.errno in TRANSIENT_ERRNOS else "missing"
        os.close(fd)
        fd = nfd
    try:
        st = os.fstat(fd)
    except OSError as e:
        os.close(fd)
        return None, "error" if e.errno in TRANSIENT_ERRNOS else "missing"
    from ..share_store import fd_in_share_dir
    if not _st.S_ISREG(st.st_mode) or fd_in_share_dir(fd, real):
        os.close(fd)
        return None, "refused"
    return fd, None


def _read_fd(fd: int, size: int) -> Tuple[Optional[bytes], bool]:
    """The file's bytes from ``fd``, or (None, True) over the cap. A failed
    read raises its OSError, so the caller can tell a transient errno from a
    permanent one."""
    if size > TEXT_CAP_BYTES:
        return None, True
    chunks: List[bytes] = []
    got = 0
    while got <= TEXT_CAP_BYTES:
        b = os.read(fd, 1 << 16)
        if not b:
            break
        chunks.append(b)
        got += len(b)
    if got > TEXT_CAP_BYTES:
        return None, True
    return b"".join(chunks), False


class _CutShort(SourceNotUtf8):
    """A read that is UTF-8 but for one character its end cuts short (source_text.cut_short): as
    far as one read can tell, a save caught between two of its writes, not yet the file's own."""


def _read_text(fd: int, size: int, shown: str) -> Tuple[Optional[str], bool]:
    """:func:`_read_fd` as text. A file that is not UTF-8 raises SourceNotUtf8
    naming it ``shown`` (_CutShort when only its end cuts a character short),
    because its text with a byte replaced would reach the editor, and a sync
    would write that text back over the person's bytes."""
    data, too_large = _read_fd(fd, size)
    if data is None:
        return None, too_large
    try:
        return utf8_text(data, shown), too_large
    except SourceNotUtf8 as e:
        if cut_short(data):
            raise _CutShort(e.path, e.line, e.offset, e.byte) from None
        raise


def _not_utf8(e: SourceNotUtf8, then: str = "the watch loads it") -> dict:
    """The reply fields of a watched file that is not UTF-8, in the watch's words: it builds
    nothing, but it shows none of the file's text and writes nothing over it. ``then`` says
    what happens once the file is saved as UTF-8."""
    return {**e.reply_fields(),
            "error": (f"{e.where}. The watch took none of its text and writes nothing to it. "
                      f"Save the file as UTF-8 and {then}."),
            "hint": "save the file as UTF-8 (most editors offer it under Save with Encoding)"}


def _cut_refusal(path: str) -> str:
    """An add's words for a read that ends inside a character the first time its stamp is seen."""
    return (f"{path!r} ends inside a character, as a file does while a save is still writing "
            "it; try again")


class WatchRegistry:
    """The watched files, their last seen (mtime, size), and the event log."""

    def _root_id(self, root: str) -> Optional[Tuple[int, int]]:
        """The root's registered identity, learned on first sight if it did not exist then."""
        rid = self._root_ids.get(root)
        if rid is None:
            rid = dir_identity(root)
            if rid is not None:
                self._root_ids[root] = rid
        return rid

    def __init__(self, roots: Optional[List[str]] = None,
                 allow: bool = True):
        self.roots = [os.path.realpath(r) for r in (roots or [])]
        # each root's directory at registration (see open_inside)
        self._root_ids: Dict[str, Optional[Tuple[int, int]]] = {
            r: dir_identity(r) for r in self.roots}
        self.allow = bool(allow)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        # One file read at a time, so every event after an add's `seq` comes
        # from a read newer than the add's. Lock order: _io, then _lock.
        self._io = threading.Lock()
        self._watches: Dict[str, dict] = {}
        # real path -> the (mtime, size) of an add's read that ended inside a character, answered
        # "try again"; an add that reads it again with that stamp held refuses it by name (under _io)
        self._cut_adds: Dict[str, Tuple[int, int]] = {}
        self._events: List[dict] = []
        self._seq = 0
        self._next_id = 1
        # per-boot id nonce
        self._boot = secrets.token_hex(4)
        self._waiters = 0
        # Every pass runs in the loop thread, so no request thread runs one
        # (an add still reads the file it adds). A sync poll sets _wake to ask
        # for a pass soon, and waits on _cond until a pass that started after
        # it arrived has finished.
        self._wake = threading.Event()
        # the monotonic start of the loop's newest pass that finished without
        # an error, the end of its last pass, and how many passes it finished
        self._ok_started: Optional[float] = None
        self._pass_ended: Optional[float] = None
        self._passes = 0
        # sync polls waiting for a pass (MAX_WAITERS bounds them)
        self._sync_waiters = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def enabled(self) -> bool:
        return self.allow and bool(self.roots)

    def refusal(self) -> Optional[Tuple[int, dict]]:
        """Why a mutation is refused now, as (code, payload), or None."""
        if not self.allow:
            return 403, {"ok": False, "stage": "disabled",
                         "error": 'Building is disabled on this server, so file watching cannot trigger builds.'}
        if not self.roots:
            return 403, {"ok": False, "stage": "disabled",
                         "error": 'Server file watching is disabled. Pick local files or save this kernel to a folder to watch it.'}
        return None

    def resolve(self, path: str) -> Tuple[Optional[Tuple[str, str]], Optional[str]]:
        """A user path -> ((real path, root), None) or (None, why)."""
        if not isinstance(path, str) or not path.strip():
            return None, "'path' must be a non-empty string"
        p = os.path.expanduser(path.strip())
        if not os.path.isabs(p):
            # relative paths are relative to the first root
            p = os.path.join(self.roots[0], p) if self.roots else p
        real = os.path.realpath(p)
        root = next((r for r in self.roots if _under(real, r)), None)
        if root is None:
            return None, (f"{path!r} is not under a watch root "
                          f"{self.roots}")
        if os.path.isdir(real):
            return None, f"{path!r} is a directory; name one file"
        fd, why = open_inside(root, real, self._root_id(root))
        if fd is None:
            if why == "error":
                return None, _transient_refusal(path)
            return None, (f"{path!r} is not an existing regular file"
                          if why == "missing"
                          else f"{path!r} is not a plain file under the "
                               f"root (a symlink or special file is on "
                               f"the path)")
        os.close(fd)
        return (real, root), None

    def add(self, path: str, name: Optional[str] = None) -> Tuple[int, dict]:
        """Register a file; the reply carries its current text (or
        ``too_large``) and ``seq`` read before the text, so the UI skips this
        watch's events at or below it."""
        bad = self.refusal()
        if bad is not None:
            return bad
        if name is not None and (not isinstance(name, str) or len(name) > MAX_NAME):
            return 400, {"ok": False, "stage": "request",
                         "error": f"'name' must be a string of at most {MAX_NAME} "
                                  "characters, or absent"}
        res, why = self.resolve(path)
        if res is None:
            return 400, {"ok": False, "stage": "request", "error": why}
        real, root = res
        with self._io:
            with self._lock:
                seq0 = self._seq
                rec = next((w for w in self._watches.values()
                            if w["path"] == real), None)
                existing = rec is not None
                if not existing and len(self._watches) >= MAX_WATCHES:
                    return 429, {"ok": False, "stage": "request",
                                 "error": f"at most {MAX_WATCHES} watched "
                                          "files"}
            text, too_large, st, pair, err = self._read_for_add(root, real, path)
            if err is not None and err.get("code") == SourceNotUtf8.code:
                # refused even for a path the serve still watches: a page must never take the
                # watch for one it follows when it cannot have the file's text
                return 400, {"ok": False, "stage": "request", **err}
            # The recheck and the reply or the register step share one hold of
            # _lock: a remove() does not take _io, so the watch may be gone now,
            # and it must not go between the check and the reply.
            with self._lock:
                existing = existing and rec["id"] in self._watches
                if err is not None:
                    if existing:
                        # As before this change: a page re-adding a path the
                        # serve still watches keeps its row. The record keeps
                        # its state, so no stale event can follow, and the
                        # text comes with the next change.
                        return 200, {"ok": True, "watch": self._public(rec),
                                     "existing": True, "seq": seq0,
                                     "text": None, "too_large": False,
                                     "mtime_ns": None, "size": None}
                    # The page's first sight of a file's text must be this
                    # reply, never an event above its floor (a trigger would
                    # run the request already in the file), so an add that
                    # could not read the file registers nothing.
                    return 400, {"ok": False, "stage": "request", **err}
                # Created and recorded before _io is released, because a pass
                # reads a watch's state under _io. A pass in between would
                # otherwise see the new watch as never read and emit a stray
                # `created`.
                if not existing:
                    wid = f"w{self._next_id}-{self._boot}"
                    self._next_id += 1
                    rec = {"id": wid, "path": real, "root": root,
                           "name": name or None,
                           "basename": os.path.basename(real),
                           "mtime_ns": st[0] if st else None,
                           "size": st[1] if st else None,
                           "missing": st is None,
                           "refused": False, "added_at": time.time()}
                    self._watches[wid] = rec
                # The (mtime, size) of this read, which an event of the same
                # save carries too (None when the file kept changing during
                # its reads). The record's own pair can be older (a pass has
                # not seen the save yet), so the page cannot use it to tell
                # the event of this save from a later one.
                out = {"ok": True, "watch": self._public(rec), "existing": existing,
                       "seq": seq0, "text": text, "too_large": too_large,
                       "mtime_ns": pair[0] if pair else None,
                       "size": pair[1] if pair else None}
        return 200, out

    def sync(self, wid: str, expected=None, text=None, write_lock=None) -> Tuple[int, dict]:
        """Read a watched source, or restore it only while its exact read still stands.

        ``write_lock`` makes the context manager a write holds from its read of the expected text
        through its rename and re-check: the kernels' source locks (items.heads.source_lock), which
        a build holds only for its own check-and-write, so a save and a build's writes are ordered
        and the save never waits for a compile."""
        bad = self.refusal()
        if bad is not None:
            return bad
        if text is not None and (not isinstance(text, str) or not isinstance(expected, str)
                                 or len(text.encode("utf-8")) > TEXT_CAP_BYTES):
            return 400, {"ok": False, "error": "sync needs text and expected text within the watch limit"}
        held = write_lock() if write_lock is not None and text is not None else contextlib.nullcontext()
        with self._io, held:
            with self._lock:
                rec = self._watches.get(wid)
                rec = dict(rec) if rec else None
            if not rec:
                return 404, {"ok": False, "error": "that watch is no longer registered"}
            root, real = rec["root"], rec["path"]
            fd, why = open_inside(root, real, self._root_id(root))
            if fd is None:
                return 409, {"ok": False, "error": "the watched file could not be read: " + str(why)}
            try:
                st = os.fstat(fd)
                current, large = _read_text(fd, st.st_size, real)
            except _CutShort as e:
                # a save caught between two writes, as far as this read can tell, unless a pass
                # already read it cut at this same stamp: then it is the file's own, named
                if self._cut_seen(real, (st.st_mtime_ns, st.st_size)):
                    return 409, {"ok": False, **_not_utf8(e)}
                return 409, {"ok": False, "error": "the file changed on disk"}
            except SourceNotUtf8 as e:
                # nothing to show, and nothing is written over the person's bytes
                return 409, {"ok": False, **_not_utf8(e)}
            finally:
                os.close(fd)
            if text is None:
                return 200, {"ok": True, "text": current, "too_large": large}
            if current != expected:
                return 409, {"ok": False, "error": "the file changed on disk"}
            # Retain the parent fd through the swap, with the same root and no-symlink rules as reads.
            from ..statkey import inode_key
            parent = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                rst = os.fstat(parent)
                if inode_key(rst) != self._root_id(root):
                    return 409, {"ok": False, "error": "the watch root changed"}
                parts = os.path.relpath(real, root).split(os.sep)
                for part in parts[:-1]:
                    next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent)
                    os.close(parent)
                    parent = next_fd
                # The file keeps its bits. No fsync: it would sit between the check below and
                # the rename, and widen the window in which a newer agent save is overwritten.
                try:
                    with atomic_open(parts[-1], dir_fd=parent, mode=_st.S_IMODE(st.st_mode),
                                     create_mode=0o600, fsync=False) as f:
                        f.write(text.encode("utf-8"))
                        f.flush()
                        written = os.fstat(f.fileno())
                        check = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                                        dir_fd=parent)
                        try:
                            now = os.fstat(check)
                            same = _st.S_ISREG(now.st_mode) and inode_key(now) == inode_key(st)
                            again = _read_text(check, now.st_size, real)[0] if same else None
                        except SourceNotUtf8:
                            again = None             # changed meanwhile, to bytes UTF-8 cannot read
                        finally:
                            os.close(check)
                        if again != expected:
                            raise _Changed
                except _Changed:
                    return 409, {"ok": False, "error": "the file changed on disk"}
                # This is the page's write, not a new watched change. Keep the
                # written inode's stamp so a later agent save is still noticed.
                with self._lock:
                    live = self._watches.get(wid)
                    if live:
                        live.update(mtime_ns=written.st_mtime_ns, size=written.st_size,
                                    missing=False, refused=False)
                return 200, {"ok": True, "text": text}
            except (OSError, ValueError) as e:     # ValueError: a name the shared writer refuses
                return 409, {"ok": False, "error": "the watched file could not be synced: " + str(e)}
            finally:
                os.close(parent)

    def _read_for_add(self, root: str, real: str, path: str
                      ) -> Tuple[Optional[str], bool, Optional[Tuple[int, int]],
                                 Optional[Tuple[int, int]], Optional[dict]]:
        """An add's own read, under _io -> (text, too_large, (mtime, size) or
        None, the reply's (mtime, size) or None, the refusal's reply fields or
        None). A file that is not UTF-8 is refused at once, by name. The reply's
        pair is that of the text it carries: a read whose fstat after it
        differs from the one before it is made again, and when ADD_TRIES reads
        never agree, the pair is None, so the page lands that save's event as
        it did before the reported case. The record's pair stays the one before the first
        read, so a new watch whose read raced a write gets one event. A transient failure of the open, fstat or read
        is tried ADD_TRIES times, ADD_RETRY_S apart, and then refused with "try
        again", unless that failure was slow (ADD_RETRY_S x 2 or more), which
        is refused at once. A permanent read or fstat error is refused at once
        with its reason. A file gone (or refused) since resolve() is no error:
        the watch starts out missing, as before."""
        for attempt in range(ADD_TRIES):
            if attempt:
                time.sleep(ADD_RETRY_S)
            t0 = _add_clock()
            fd, why = open_inside(root, real, self._root_id(root))
            if fd is None:
                if why == "error":
                    if _add_clock() - t0 >= 2 * ADD_RETRY_S:
                        break
                    continue
                return None, False, None, None, None
            try:
                fst = os.fstat(fd)
                st = before = (fst.st_mtime_ns, fst.st_size)
                pair = None
                # A write in place during the read can give the new text under
                # the old pair, so the file is read again until an fstat after
                # the read agrees with the one before it, ADD_TRIES reads at most.
                for n in range(ADD_TRIES):
                    if n:
                        os.lseek(fd, 0, os.SEEK_SET)
                    data, too_large = _read_fd(fd, before[1])
                    after = os.fstat(fd)
                    if (after.st_mtime_ns, after.st_size) == before:
                        pair = before
                        break
                    before = (after.st_mtime_ns, after.st_size)
                # Decoded once a read stands, so a save caught between two bytes of one character is
                # read again above, never refused. A file that kept changing under every read says
                # nothing about its bytes: try again.
                # A read that ends inside a character may have come between two writes of one
                # save, which no stamp shows: the first such read of a stamp answers "try again",
                # and only one whose stamp held until a later add is the file's own, refused.
                try:
                    text = None if data is None else utf8_text(data, real)
                except SourceNotUtf8 as e:
                    if pair is None:
                        return None, False, None, None, {"error": _transient_refusal(path)}
                    if cut_short(data) and self._cut_adds.get(real) != pair and not self._cut_seen(real, pair):
                        self._cut_adds.pop(real, None)
                        self._cut_adds[real] = pair
                        del_n = len(self._cut_adds) - MAX_WATCHES
                        for old in list(self._cut_adds)[:max(0, del_n)]:
                            del self._cut_adds[old]
                        return None, False, None, None, {"error": _cut_refusal(path)}
                    return None, False, None, None, _not_utf8(e, "add it again")
                self._cut_adds.pop(real, None)
                return text, too_large, st, pair, None
            except OSError as e:
                if e.errno not in TRANSIENT_ERRNOS:
                    why = e.strerror or os.strerror(e.errno or 0)
                    return None, False, None, None, {"error": f"{path!r} could not be read ({why})"}
                if _add_clock() - t0 >= 2 * ADD_RETRY_S:
                    break
            finally:
                os.close(fd)
        return None, False, None, None, {"error": _transient_refusal(path)}

    @staticmethod
    def _public(rec: dict) -> dict:
        d = dict(rec)
        d.pop("root", None)
        d.pop("cut_at", None)
        return d

    def watched(self, wid: str) -> Optional[Tuple[str, Optional[str]]]:
        """``(real path, kernel name or None)`` of watch ``wid``, or None when it is gone."""
        with self._lock:
            rec = self._watches.get(str(wid))
            return (rec["path"], rec.get("name")) if rec else None

    def remove(self, wid: str) -> Tuple[int, dict]:
        """Drop a watch. The ``removed`` event wakes held polls, so another page
        following the same path re-registers at once."""
        with self._cond:
            rec = self._watches.pop(str(wid), None)
            if rec is not None:
                # a gone watch's text serves nobody: memory stays bounded by live watches
                for old in self._events:
                    if old["id"] == rec["id"] and old.get("text") is not None:
                        old["text"] = None
                        old["superseded"] = True
                self._seq += 1
                self._events.append({
                    "seq": self._seq, "id": rec["id"], "path": rec["path"],
                    "basename": rec["basename"], "name": rec["name"],
                    "kind": "removed", "at": time.time()})
                del self._events[:-MAX_EVENTS]
                self._cond.notify_all()
        if rec is None:
            return 404, {"ok": False, "stage": "request",
                         "error": f"no watch {wid!r}"}
        return 200, {"ok": True, "removed": rec["id"]}

    def clear(self) -> None:
        with self._lock:
            self._watches.clear()

    def status(self) -> dict:
        """The GET /api/status capability block (no events)."""
        with self._lock:
            n = len(self._watches)
        return {"enabled": self.enabled, "roots": list(self.roots),
                "count": n, "text_cap_bytes": TEXT_CAP_BYTES,
                "max_wait_s": MAX_WAIT_S}

    def snapshot(self, since: int = 0, wait: float = 0.0,
                 sync: bool = False) -> dict:
        """Watches and events after ``since``, blocking up to ``wait`` for a new
        one. Answers at once when disabled, when MAX_WAITERS polls are held
        (``busy``, ``retry_ms``), or for a ``since`` past this boot's sequence
        (an old boot's cursor: the page re-registers). With ``sync`` it never
        long-polls: it waits instead for the loop thread to finish a pass that
        started after the request arrived (see _await_pass), so a save made
        before the request is in the answer even when the loop had not reached
        it yet. The answer then says ``synced``: true only when such a pass
        covered it."""
        arrived = time.monotonic()
        wait = max(0.0, min(float(wait or 0.0), MAX_WAIT_S))
        if not self.enabled or sync:
            wait = 0.0
        deadline = time.monotonic() + wait
        synced, sync_busy = None, False
        if sync:
            synced = self.enabled and self._await_pass(arrived)
            if synced is None:                   # MAX_WAITERS sync polls wait
                synced, sync_busy = False, True
        with self._cond:
            if since > self._seq:
                wait = 0.0
            waiting = wait > 0 and self._waiters < MAX_WAITERS
            busy = wait > 0 and not waiting
            if waiting:
                self._waiters += 1
            try:
                while waiting and self._seq <= since:
                    left = deadline - time.monotonic()
                    if left <= 0 or self._stop.is_set():
                        break
                    self._cond.wait(left)
            finally:
                if waiting:
                    self._waiters -= 1
            events = [e for e in self._events if e["seq"] > since]
            out = {"ok": True, "enabled": self.enabled,
                   "roots": list(self.roots), "seq": self._seq,
                   "watches": [self._public(w)
                               for w in self._watches.values()],
                   "events": events}
            if busy or sync_busy:
                out.update(busy=True, retry_ms=BUSY_RETRY_MS)
            if synced is not None:
                out["synced"] = bool(synced)
            return out

    def _loop_alive(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive() and not self._stop.is_set()

    def _await_pass(self, arrived: float) -> Optional[bool]:
        """Wait until the loop thread has finished, without an error, a pass
        that started at or after ``arrived`` -> True when one has, False when
        SYNC_WAIT_S ran out or the loop thread is not running, None when
        MAX_WAITERS sync polls already wait (the caller answers ``busy``).

        With nothing watched there is nothing to miss, so this answers True
        at once, even while a pass is still stuck reading a watch just
        removed. Each time a pass ends without covering this poll (it
        started too early, or it failed), the poll asks for another one, which
        the loop starts SYNC_GAP_S after that pass ended."""
        with self._cond:
            if not self._watches:                # also checked on every wake
                return True
            if not self._loop_alive():
                return False
            if self._sync_waiters >= MAX_WAITERS:
                return None
            self._sync_waiters += 1
            try:
                deadline = arrived + SYNC_WAIT_S
                seen = None
                while True:
                    ok = self._ok_started
                    if (ok is not None and ok >= arrived) or not self._watches:
                        return True
                    if not self._loop_alive():
                        return False
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return False
                    if seen != self._passes:     # first time, or a pass ended
                        seen = self._passes
                        self._wake.set()
                    self._cond.wait(left)
            finally:
                self._sync_waiters -= 1

    def poll_once(self) -> int:
        """One pass -> events emitted. It raises ReadFailed at its end when a
        changed file could not be read. Two passes may run at once (the
        loop's and a test's, say), so each file's recorded state is read
        again under ``_io``: the second pass then compares with what the
        first one emitted and sees no change, and a save is emitted once."""
        with self._lock:
            wids = list(self._watches)
        emitted = failed = 0
        for wid in wids:
            with self._io:                       # read + emit: one step
                with self._lock:
                    w = self._watches.get(wid)
                    if w is None:                # removed since the list
                        continue
                    state = (w["path"], w["root"], w["mtime_ns"], w["size"],
                             w["missing"], w["refused"])
                n = self._poll_one(wid, *state)
            if n is None:
                failed += 1
            else:
                emitted += n
        if failed:
            raise ReadFailed(f"{failed} changed watched file(s) could not be read")
        return emitted

    def _poll_one(self, wid, path, root, mtime, size, missing,
                  refused) -> Optional[int]:
        """One file -> events emitted, or None when it could not be opened or
        it changed but could not be read."""
        fd, why = open_inside(root, path, self._root_id(root))
        if fd is None:
            if why == "error":
                # An open error is not a deletion: no event, the old state
                # stays, and the pass fails like a failed read.
                return None
            if why == "refused":
                if not refused:
                    return int(self._emit(wid, path, "refused", None, None, None))
            elif not missing or refused:
                return int(self._emit(wid, path, "deleted", None, None, None))
            return 0
        try:
            try:
                fst = os.fstat(fd)
            except OSError as e:
                if e.errno in TRANSIENT_ERRNOS:
                    return None
                raise                            # as before: the pass fails
            st = (fst.st_mtime_ns, fst.st_size)
            if missing or refused or st[0] != mtime or st[1] != size:
                not_utf8 = None
                try:
                    text, too_large = _read_text(fd, fst.st_size, path)
                except SourceNotUtf8 as e:
                    # One rule, as for an add: a refusal comes only from a read that held. A read
                    # whose stamp moved during it met a save under way, and one that ends inside a
                    # character may be a save caught between two writes. Either emits nothing and
                    # keeps the old record, so the next pass reads again; cut at the same stamp
                    # then, it is the file's own, refused as any other.
                    try:
                        after = os.fstat(fd)
                    except OSError:
                        return None
                    if (after.st_mtime_ns, after.st_size) != st:
                        return 0
                    if isinstance(e, _CutShort) and not self._cut_held(wid, st):
                        return 0
                    # the change lands with its refusal in place of its text
                    text, too_large, not_utf8 = None, False, _not_utf8(e)
                except OSError as e:
                    if e.errno in TRANSIENT_ERRNOS:
                        # A transient failed read is not a save: no event,
                        # and the old state stays, so the next pass tries again.
                        return None
                    # A permanent one means what it always did: the change
                    # lands without its text.
                    text, too_large = None, False
                kind = "created" if (missing or refused) else "modified"
                return int(self._emit(wid, path, kind, st, text, too_large, not_utf8))
            return 0
        finally:
            os.close(fd)

    def _cut_seen(self, real: str, pair: Tuple[int, int]) -> bool:
        """Whether a pass already read the watched file at ``real`` cut short at this same stamp
        (its record's cut_at), so an add's read of it has held too."""
        with self._lock:
            return any(w["path"] == real and w.get("cut_at") == pair for w in self._watches.values())

    def _cut_held(self, wid: str, st: Tuple[int, int]) -> bool:
        """Whether the last pass's read of watch ``wid`` was cut short at this same stamp, which
        it now records for the next pass."""
        with self._lock:
            w = self._watches.get(wid)
            if w is None:
                return True
            held = w.get("cut_at") == st
            w["cut_at"] = st
            return held

    def _emit(self, wid: str, path: str, kind: str,
              st: Optional[Tuple[int, int]], text: Optional[str],
              too_large: Optional[bool], refusal: Optional[dict] = None) -> bool:
        """Record one event -> False when the watch was removed meanwhile. A
        ``refusal`` (a file that is not UTF-8) rides on a change with no text."""
        with self._cond:
            rec = self._watches.get(wid)
            if rec is None:                      # removed under us
                return False
            rec["refused"] = kind == "refused"
            rec["missing"] = st is None
            rec["mtime_ns"] = st[0] if st else None
            rec["size"] = st[1] if st else None
            self._seq += 1
            ev = {"seq": self._seq, "id": wid, "path": path,
                  "basename": os.path.basename(path), "name": rec["name"],
                  "kind": kind, "at": time.time(),
                  "mtime_ns": rec["mtime_ns"], "size": rec["size"]}
            if kind == "refused":
                ev["error"] = ("the path now goes through a symlink or a "
                               "special file; the watch refuses to read it")
            elif kind != "deleted":
                ev["text"] = text
                ev["too_large"] = bool(too_large)
                ev.update(refusal or {})
            # only a watch's newest event keeps its text
            for old in self._events:
                if old["id"] == wid and "text" in old:
                    old["text"] = None
                    old["superseded"] = True
            self._events.append(ev)
            del self._events[:-MAX_EVENTS]
            self._cond.notify_all()
        return True

    def _loop(self) -> None:
        while not self._stop.is_set():
            # A sync poll that arrives from here on asks for the next pass.
            self._wake.clear()
            with self._cond:
                # stop() sets _stop under _cond, so once it has, no pass
                # starts, even when it landed just before the clear above.
                if self._stop.is_set():
                    break
                started = time.monotonic()
            ok = False
            try:
                self.poll_once()
                ok = True
            except Exception:                    # never let the loop die
                pass
            with self._cond:
                self._pass_ended = time.monotonic()
                self._passes += 1
                if ok:
                    self._ok_started = started
                self._cond.notify_all()
            # Every POLL_S, or sooner when a sync poll asks, but never sooner
            # than SYNC_GAP_S after this pass ended. stop() sets _wake and
            # _stop, so neither wait outlasts it.
            self._wake.wait(POLL_S)
            left = self._pass_ended + SYNC_GAP_S - time.monotonic()
            if left > 0:
                self._stop.wait(left)

    def start(self) -> None:
        if self._thread is not None or not self.enabled:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="file-watch")
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stop.set()
            self._wake.set()
            self._cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(3.0)
