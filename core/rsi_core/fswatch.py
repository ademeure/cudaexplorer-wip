"""Watches over inotify, so a memo can skip the stats that say nothing changed.

A memo that holds to many files (KernelScope's unit text holds every system header a unit read,
1,554 of them for a thrust unit) pays a stat per file on every check. A :class:`Watch` over what
those stats read answers :meth:`Watch.quiet` with True only while nothing it watches changed
since it was armed, so a check that passed after the arming still holds. False means "do the
full check", and :meth:`Watch.quiet` arms the watch again before it returns, so the caller's
check that follows is the new baseline.

What a watch covers:

- ``lookups``: every step a lookup of each path takes, as the kernel walks it. Each directory on
  the way is watched for the one name looked up in it, and a symbolic link's own directory first,
  then its target's way. Each directory is watched before its entry is read. The regular file a
  lookup ends at gets its own watch, which hears a write made through another hard link (no
  directory watch reports one). A lookup that stops at a missing name watches that name, so its
  appearing is a change. A ``(path, names)`` pair also looks up each name beside the file the
  path ends at, as nvcc reads the nvcc.profile beside its real file.
- ``listings``: the same walk, and the directory each one ends at, for every name made, deleted
  or renamed in it (a regular file at the end gets a file watch instead).

An event on a directory about a name that no watch asked for is dropped as it is read, so a home
directory that a PATH lookup passes through stays quiet while other files in it come and go.

The watch only speeds up a check and is never the check of record:

- Each process has one inotify queue (:func:`_queue`), opened with IN_CLOEXEC and IN_NONBLOCK,
  and records the pid that opened it. A forked child closes the copy it inherited and opens its
  own, since reading a shared queue would take the parent's events. A process that cannot open
  one (no inotify, or the per-user limit of instances or the descriptor limit reached, EMFILE)
  checks by stats, and nothing raises.
- A watch is armed only on a filesystem whose inotify events cover every writer (ext4, xfs,
  btrfs, tmpfs, by statfs), and never under gVisor (Modal), where a change made outside the
  sandbox raises none. The statfs answer is kept per device only until the mount table moves,
  since an anonymous device number can come back as another filesystem.
- A mount over a watched path changes what it names and raises no inotify event, so the queue
  polls ``/proc/self/mountinfo``, which reports POLLPRI after any mount or unmount in the
  process's namespace. It then reads the table again, and a mount that came or went at a path the
  queue watches reads as an overflow. A mount is told apart by its ID, device, root, mount point,
  type and source, since Linux hands a freed mount ID out again. A lookup watches every directory
  on its way, so a mount elsewhere (another process's scratch tmpfs) leaves it quiet.
- An overflowed queue, a watch the kernel dropped (a directory deleted, moved or unmounted), or
  any other failure makes :meth:`Watch.quiet` False. A watch that cannot be armed stays off, so
  its caller stats every time instead of paying for another try.
- The queue holds at most MAX_WATCHES watch descriptors, counted as each one is added, and each
  is removed once no watch holds it (:meth:`Watch.close`, a watch armed again, or a watch
  collected). An arming that would pass the cap gives back what it took and fails (``why`` is
  "full"); when the queue is already full, the next arming opens it afresh, at most once per
  RESET_S seconds.
- An arming hands the queue's lock over every _BATCH watches to any :meth:`Watch.quiet` waiting
  for it on another thread, so that call waits for one batch at most, never for a whole arming.

The arming point is taken before the first watch is added, and every directory is watched before
its entry is read, so any change made after :meth:`Watch.quiet` returns from an arming is an
event. A write to a file a lookup ends at, made after the lookup read the file but before its own
watch was added, raises nothing; the caller's full check, which comes after the arming, sees it.

A stated limit, which inotify sets: a write through a shared writable memory mapping raises no
event until the writer closes the file, which for a mapping means its last descriptor and the
mapping itself. A stat check does see such a write, since the first write fault on a clean page
moves the mtime, so here a watch can stay quiet over a change the full check would catch, for as
long as the writer keeps the mapping. Nothing in the toolchain writes headers or tables that way.
Watching IN_OPEN to stand guard while a file is open would make every compile on the box that
reads the file break the watch, so there is no guard.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import itertools
import os
import re
import select
import stat
import struct
import threading
import time
import weakref
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple, Union

from . import forksafe

IN_MODIFY = 0x00000002
IN_ATTRIB = 0x00000004
IN_CLOSE_WRITE = 0x00000008
IN_MOVED_FROM = 0x00000040
IN_MOVED_TO = 0x00000080
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_DELETE_SELF = 0x00000400
IN_MOVE_SELF = 0x00000800
IN_UNMOUNT = 0x00002000
IN_Q_OVERFLOW = 0x00004000
IN_IGNORED = 0x00008000
IN_ONLYDIR = 0x01000000
IN_MASK_ADD = 0x20000000
IN_CLOEXEC = 0o2000000
IN_NONBLOCK = 0o4000

#: a file's own watch: its bytes, its attributes, and the file going
FILE_MASK = IN_MODIFY | IN_ATTRIB | IN_CLOSE_WRITE | IN_DELETE_SELF | IN_MOVE_SELF | IN_UNMOUNT
#: a directory's watch: a name made, deleted or renamed in it, attributes, and the directory
#: going. A child's bytes are left to the child's own watch (FILE_MASK).
DIR_MASK = (IN_ATTRIB | IN_CREATE | IN_DELETE | IN_MOVED_FROM | IN_MOVED_TO | IN_DELETE_SELF
            | IN_MOVE_SELF | IN_UNMOUNT | IN_ONLYDIR)
#: events after which a watch descriptor no longer stands for what it watched
_GONE = IN_DELETE_SELF | IN_MOVE_SELF | IN_UNMOUNT | IN_IGNORED

#: statfs f_type of the filesystems whose inotify events cover every writer
TRUSTED_FS = {0xEF53: "ext4", 0x58465342: "xfs", 0x9123683E: "btrfs", 0x01021994: "tmpfs"}
#: the most watch descriptors one process's queue holds: an arming that would pass it fails and
#: gives back what it took, and a full queue is opened afresh, at most once per RESET_S seconds
MAX_WATCHES = 16384
RESET_S = 60.0
#: the kernel's own limit on the links one lookup follows
MAX_LINKS = 40
#: an arming gives the queue's lock up after this many watches, for a quiet() on another thread
_BATCH = 64

#: a test's switch: True turns every watch off (quiet() is always False)
FORCE_OFF = False

_EVENT = struct.Struct("iIII")          # wd, mask, cookie, len (then len bytes of name)
_MOUNTINFO = "/proc/self/mountinfo"
_OCTAL = re.compile(rb"\\([0-7]{3})")
_GEN = itertools.count(1)
_RESET = [0.0]                          # time.monotonic() of the last reset for the limit

Mount = Tuple[bytes, bytes, bytes, bytes, bytes, bytes]   # ID, major:minor, root, point, type, source


def _unescape(field: bytes) -> bytes:
    return _OCTAL.sub(lambda m: bytes([int(m.group(1), 8)]), field)


def _mount_table() -> FrozenSet[Mount]:
    """Every mount of this process's namespace, by its ID, device, root, mount point, type and
    source: a mount made again at the same point is another row even when it got the freed ID
    back (Linux hands out the lowest free one). Raises OSError."""
    with open(_MOUNTINFO, "rb") as f:
        data = f.read()
    out = set()
    for line in data.splitlines():
        parts = line.split(b" ")
        try:
            sep = parts.index(b"-", 6)
        except ValueError:
            continue
        rest = parts[sep + 1:] + [b"", b""]
        out.add((parts[0], parts[2], _unescape(parts[3]), _unescape(parts[4]), rest[0], rest[1]))
    return frozenset(out)


def _under_gvisor() -> bool:
    """Whether this process runs under gVisor (Modal's sandbox), whose inotify sees no change
    made outside the sandbox: its kernel version is a fixed fake, and Modal marks its containers
    (MODAL_ENVIRONMENT is not a mark: the Modal client on any host reads it)."""
    if os.environ.get("MODAL_IS_REMOTE") == "1" or os.environ.get("MODAL_TASK_ID"):
        return True
    try:
        with open("/proc/version") as f:
            version = f.read()
    except OSError:
        return True                     # no /proc: nothing says what kernel this is
    return "gVisor" in version or ("4.4.0" in version and "Sun Jan 10 15:06:54 PST 2016" in version)


class _StatFs(ctypes.Structure):
    _fields_ = [("f_type", ctypes.c_long), ("_rest", ctypes.c_byte * 112)]


class _Full(Exception):
    """An arming that would hold more than MAX_WATCHES watch descriptors."""


class _Queue:
    """The process's one inotify queue: what each watch descriptor was asked about, how many
    watches hold it, and the last event read for each."""

    def __init__(self, libc) -> None:
        self.libc = libc
        self.pid = os.getpid()
        self.gen = next(_GEN)
        self.fd = self.mounts = -1
        self.fd = libc.inotify_init1(IN_CLOEXEC | IN_NONBLOCK)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        try:
            # one poll asks both: the queue for events, mountinfo for a mount that moved. The
            # table is read after mountinfo opens, so a change after the read is always reported.
            self.mounts = os.open(_MOUNTINFO, os.O_RDONLY | os.O_CLOEXEC)
            self.poller = select.poll()
            self.poller.register(self.fd, select.POLLIN)
            self.poller.register(self.mounts, select.POLLPRI)
            self.table: Optional[FrozenSet[Mount]] = _mount_table()
        except BaseException:
            self.close()
            raise
        self.seq = 0                    # bumped by each event read
        self.heard = 0                  # seq of the last event some watch asked about
        self.overflow = 0               # seq of the last overflow or mount change
        self.last_self: Dict[int, int] = {}     # wd -> seq of its last event about itself
        self.last_any: Dict[int, int] = {}      # wd watched for every name -> seq of its last one
        self.last_name: Dict[Tuple[int, bytes], int] = {}
        self.every: Set[int] = set()            # wds some watch asked about every name of
        self.names: Dict[int, Set[bytes]] = {}  # wd -> the names some watch asked about
        self.alive: Dict[int, bool] = {}
        self.refs: Dict[int, int] = {}          # wd -> the armings that hold it
        self.kernel: Set[int] = set()           # the wds the kernel holds (until IN_IGNORED)
        self.fs_of: Dict[int, bool] = {}        # st_dev -> trusted, until the mounts move
        self.paths_of: Dict[int, Set[bytes]] = {}   # wd -> the paths it was added on
        self.watched: Dict[bytes, int] = {}     # path -> how many wds were added on it

    def close(self) -> None:
        for fd in (self.fd, self.mounts):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.fd = self.mounts = -1

    def _overflowed(self) -> None:
        self.seq += 1
        self.overflow = self.heard = self.seq

    def drain(self) -> bool:
        """Read every pending event; False when the queue cannot be read."""
        try:
            while True:
                more = False
                for fd, ev in self.poller.poll(0):
                    if fd == self.mounts:
                        if ev & select.POLLNVAL or not self._mounts_hold():
                            self._overflowed()
                    elif ev & (select.POLLNVAL | select.POLLERR) or fd != self.fd:
                        return False
                    elif ev & select.POLLIN:
                        try:
                            data = os.read(self.fd, 65536)
                        except BlockingIOError:
                            continue
                        if data:
                            self._parse(data)
                            more = True
                if not more:
                    return True
        except (OSError, ValueError):
            return False

    def _parse(self, data: bytes) -> None:
        size, at = _EVENT.size, 0
        while at + size <= len(data):
            wd, mask, _cookie, n = _EVENT.unpack_from(data, at)
            name = data[at + size:at + size + n].rstrip(b"\0")
            at += size + n
            self.seq += 1
            if mask & IN_Q_OVERFLOW:
                self.overflow = self.heard = self.seq
            elif not name:
                if mask & IN_IGNORED:
                    self.kernel.discard(wd)
                    if not self.refs.get(wd):
                        continue        # one this queue removed: no watch holds it
                self.last_self[wd] = self.heard = self.seq
                if mask & _GONE:
                    self.alive[wd] = False
            else:
                if wd in self.every:
                    self.last_any[wd] = self.heard = self.seq
                if name in self.names.get(wd, ()):
                    self.last_name[wd, name] = self.heard = self.seq

    def _mounts_hold(self) -> bool:
        """After a POLLPRI: whether every mount that came or went since the table was last read
        sits at a path no watch passes (the poll came first, so a later move polls again). Any
        move forgets which devices were trusted."""
        old = self.table
        try:
            self.table = _mount_table()
        except OSError:
            self.table = None
        if old is None or self.table is None:
            self.fs_of.clear()
            return False
        moved = old ^ self.table
        if moved:
            self.fs_of.clear()
        return not any(m[3] in self.watched for m in moved)

    def trusted(self, path: bytes, dev: int) -> bool:
        known = self.fs_of.get(dev)
        if known is None:
            buf = _StatFs()
            ok = self.libc.statfs(path, ctypes.byref(buf)) == 0
            known = self.fs_of[dev] = ok and (buf.f_type & 0xFFFFFFFF) in TRUSTED_FS
        return known

    def add(self, path: bytes, mask: int, dev: int) -> Optional[int]:
        """The watch descriptor of ``path``, or None when it cannot be watched; raises _Full
        rather than hold more than MAX_WATCHES. The caller takes a reference (hold)."""
        if not self.trusted(path, dev):
            return None
        # IN_MASK_ADD: a directory one watch asks more of keeps what another asked for
        wd = self.libc.inotify_add_watch(self.fd, path, mask | IN_MASK_ADD)
        if wd < 0:
            return None                 # the limit, a path that is gone, or no permission
        if wd not in self.kernel:
            if len(self.kernel) >= MAX_WATCHES:
                self.libc.inotify_rm_watch(self.fd, wd)
                raise _Full(path)
            self.kernel.add(wd)
        self.alive[wd] = True
        if path not in self.paths_of.setdefault(wd, set()):
            self.paths_of[wd].add(path)
            self.watched[path] = self.watched.get(path, 0) + 1
        return wd

    def hold(self, wd: int) -> None:
        self.refs[wd] = self.refs.get(wd, 0) + 1

    def release(self, wds: Iterable[int]) -> None:
        """Give back one reference to each of ``wds``; one no arming holds is removed."""
        for wd in wds:
            n = self.refs.get(wd, 0) - 1
            if n > 0:
                self.refs[wd] = n
                continue
            self.refs.pop(wd, None)
            if self.fd >= 0:
                self.libc.inotify_rm_watch(self.fd, wd)
            self.kernel.discard(wd)
            self.alive[wd] = False
            self.every.discard(wd)
            self.last_any.pop(wd, None)
            self.last_self.pop(wd, None)
            for name in self.names.pop(wd, ()):
                self.last_name.pop((wd, name), None)
            for path in self.paths_of.pop(wd, ()):
                left = self.watched.get(path, 0) - 1
                if left > 0:
                    self.watched[path] = left
                else:
                    self.watched.pop(path, None)


_LOCK = forksafe.fresh(threading.Lock())  # guards _Q and every _Queue's state
_ARM_LOCK = forksafe.fresh(threading.Lock())  # one arming at a time
_Q: list = [None]                       # [the process's _Queue, or False and the pid that failed]
_GVISOR: list = []
_ORPHANS: list = []                     # boxes of watches collected while armed (Watch._box)
_WAITERS: list = []                     # quiet() calls waiting for _LOCK, which an arming lets in


def _after_fork_in_child() -> None:
    """A forked child starts with no queue of its own: the inherited descriptors are closed, because
    reading them would take the parent's events."""
    q = _Q[0]
    if isinstance(q, _Queue):
        q.close()
    _Q[:] = [None]
    del _ORPHANS[:]
    del _WAITERS[:]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _libc():
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:                     # find_library runs ldconfig: 2.5 to 20 ms
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    libc.inotify_init1.argtypes = [ctypes.c_int]
    libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    libc.inotify_rm_watch.argtypes = [ctypes.c_int, ctypes.c_int]
    libc.statfs.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    return libc


def _queue() -> Optional[_Queue]:
    """This process's queue (the lock held), opened on first use, or None when it cannot be."""
    if FORCE_OFF:
        return None
    q = _Q[0]
    if isinstance(q, _Queue) and q.pid != os.getpid():
        q.close()                       # a forked child's inherited copy: never read it
        q = _Q[0] = None
    if q is False and _Q[1:] != [os.getpid()]:
        q = _Q[0] = None                # a child of a process that could not: it tries for itself
    if q is None:
        if not _GVISOR:
            _GVISOR.append(_under_gvisor())
        try:
            if _GVISOR[0]:
                raise OSError("gVisor")
            q = _Queue(_libc())
        except Exception:               # noqa: BLE001 - no inotify here: every check stats
            _Q[:] = [False, os.getpid()]
            return None
        _Q[:] = [q]
    return q if isinstance(q, _Queue) else None


#: (pid, queue generation, seq when armed, ((wd, names: None for every name, else the names),...))
Token = Tuple[int, int, int, Tuple[Tuple[int, Optional[FrozenSet[bytes]]], ...]]
Lookup = Union[str, Tuple[str, Iterable[str]]]


def _mine(q, token: Optional[Token]) -> bool:
    return isinstance(q, _Queue) and token is not None and q.pid == token[0] \
        and q.gen == token[1] and q.pid == os.getpid()


def _release_orphans(q) -> None:
    """Give back what each watch collected while armed held (the lock held)."""
    while _ORPHANS:
        token = _ORPHANS.pop()[0]
        if _mine(q, token):
            q.release(wd for wd, _names in token[3])


class _Fail(Exception):
    """A step of an arming that cannot be watched."""


class _Arming:
    """One arming: the watch descriptors it holds and what it asked of each. It runs with the
    queue's lock held and gives it up every _BATCH watches added."""

    def __init__(self, q: _Queue, lock) -> None:
        self.q = q
        self.lock = lock
        self.added = 0
        self.want: Dict[int, Optional[Set[bytes]]] = {}
        self.wd_of: Dict[bytes, int] = {}       # directory -> its wd, in this arming
        self.dev_of: Dict[bytes, int] = {b"/": os.stat(b"/").st_dev}   # directories passed
        self.ends: Dict[bytes, Tuple[Optional[bytes], int, int]] = {}  # lookup memo

    def _add(self, path: bytes, mask: int, dev: int) -> int:
        q = self.q
        wd = q.add(path, mask, dev)
        if wd is None:
            raise _Fail(path)
        if wd not in self.want:
            q.hold(wd)
            self.want[wd] = set()
        self.added += 1
        if self.added % _BATCH == 0 and _WAITERS:
            # a quiet() waiting on another thread takes the lock now (Python's lock is not fair,
            # so it is handed over, not just released) and reads events. A name this arming
            # registers later is one it reads only after registering it, so an event dropped
            # meanwhile came before the read.
            self.lock.release()
            deadline = time.monotonic() + 0.05
            while _WAITERS and time.monotonic() < deadline:
                time.sleep(0.0002)
            self.lock.acquire()
        return wd

    def watch_dir(self, d: bytes, dev: int, name: Optional[bytes] = None, *,
                  every: bool = False) -> None:
        q = self.q
        wd = self.wd_of.get(d)
        if wd is None:
            wd = self.wd_of[d] = self._add(d, DIR_MASK, dev)
        if every:
            self.want[wd] = None
            q.every.add(wd)
        elif name is not None:
            names = self.want[wd]
            if names is not None:
                names.add(name)
            q.names.setdefault(wd, set()).add(name)

    def watch_file(self, f: bytes, dev: int) -> None:
        self._add(f, FILE_MASK, dev)

    def _dev(self, d: bytes) -> int:
        dev = self.dev_of.get(d)
        if dev is None:
            dev = self.dev_of[d] = os.stat(d).st_dev
        return dev

    def _run(self, at: bytes, todo: List[bytes]) -> Tuple[Optional[bytes], int, int]:
        """Walk ``todo`` (the components left, the next one last) from the directory ``at``,
        watching each directory for its name before reading the entry: ``(where it ends, its
        st_mode, its st_dev)``, where None when a name on the way is missing or not a directory
        (its name is watched, so a change there is an event)."""
        mode, dev, links = stat.S_IFDIR, self._dev(at), 0
        while todo:
            part = todo.pop()
            if part in (b"", b"."):
                continue
            if not stat.S_ISDIR(mode):
                return None, 0, 0       # ENOTDIR: the lookup stops at a name that is watched
            if part == b"..":
                at = os.path.dirname(at)
                dev = self._dev(at)
                continue
            self.watch_dir(at, dev, part)
            nxt = (at if at != b"/" else b"") + b"/" + part
            known = self.dev_of.get(nxt)
            if known is not None:       # a directory this arming already passed
                at, mode, dev = nxt, stat.S_IFDIR, known
                continue
            try:
                st = os.lstat(nxt)
            except FileNotFoundError:
                return None, 0, 0
            except OSError as e:
                raise _Fail(nxt) from e
            if stat.S_ISLNK(st.st_mode):
                links += 1
                if links > MAX_LINKS:
                    raise _Fail(nxt)
                try:
                    target = os.readlink(nxt)
                except OSError as e:
                    raise _Fail(nxt) from e
                if target.startswith(b"/"):
                    at, dev = b"/", self.dev_of[b"/"]
                todo.extend(reversed(target.split(b"/")))
                continue                # still in the link's directory, or at the root
            if stat.S_ISDIR(st.st_mode):
                self.dev_of[nxt] = st.st_dev
            at, mode, dev = nxt, st.st_mode, st.st_dev
        return at, mode, dev

    def lookup(self, path: bytes) -> Tuple[Optional[bytes], int, int]:
        if not path.startswith(b"/"):
            raise _Fail(path)           # relative to a working directory nothing watches
        parent, _, name = path.rpartition(b"/")
        parent = parent or b"/"
        got = self.ends.get(parent)
        if got is None:
            got = self.ends[parent] = self._run(b"/", parent.split(b"/")[::-1])
        end, mode, _dev = got
        if end is None or not stat.S_ISDIR(mode):
            return None, 0, 0
        return self._run(end, [name])


def _arm(lookups: Iterable[Lookup], listings: Iterable[str]) -> Tuple[Optional[Token],
                                                                         Optional[str]]:
    """Watch the way of each of ``lookups`` and ``listings`` and what they end at (the module
    docstring): ``(the point a later _unchanged compares with, taken before the first watch is
    added, None)``, or ``(None, why)``: "off" (no queue here), "full" (past MAX_WATCHES) or
    "unwatchable" (a path that cannot be watched, or any other failure), and then nothing the
    arming took stays held."""
    try:
        with _ARM_LOCK:
            lock = _LOCK
            with lock:
                q = _queue()
                if q is None or not q.drain():
                    return None, "off"
                _release_orphans(q)
                if len(q.kernel) >= MAX_WATCHES:
                    now = time.monotonic()
                    if now - _RESET[0] < RESET_S:
                        return None, "full"
                    _RESET[0] = now
                    q.close()
                    _Q[:] = [None]
                    q = _queue()
                    if q is None or not q.drain():
                        return None, "off"
                seq = q.seq
                a = _Arming(q, lock)
                try:
                    for item in lookups:
                        path, beside = (item, ()) if isinstance(item, (str, bytes)) else item
                        end, mode, dev = a.lookup(os.fsencode(path))
                        if end is not None and stat.S_ISREG(mode):
                            a.watch_file(end, dev)
                            for name in beside:
                                got, mode2, dev2 = a.lookup(os.path.dirname(end) + b"/"
                                                            + os.fsencode(name))
                                if got is not None and stat.S_ISREG(mode2):
                                    a.watch_file(got, dev2)
                    for path in dict.fromkeys(listings):
                        end, mode, dev = a.lookup(os.fsencode(path))
                        if end is not None and stat.S_ISDIR(mode):
                            a.watch_dir(end, dev, every=True)
                        elif end is not None and stat.S_ISREG(mode):
                            a.watch_file(end, dev)
                except Exception as e:  # noqa: BLE001 - nothing of a failed arming stays
                    q.release(a.want)
                    return None, "full" if isinstance(e, _Full) else "unwatchable"
                return (q.pid, q.gen, seq, tuple(
                    (wd, None if names is None else frozenset(names))
                    for wd, names in a.want.items())), None
    except Exception:                   # noqa: BLE001 - a watch never raises: the caller stats
        return None, "unwatchable"


def _unchanged(token: Optional[Token], heard_upto: int = 0) -> Tuple[bool, int]:
    """``(whether nothing ``token`` watches changed since it was armed, in this process, on the
    same queue, with none of its watches dropped, no overflow and no mount moved on a watched
    path since, the queue's last heard seq)``. ``heard_upto`` is that seq from an earlier True for
    the same token: when nothing was heard since, the answer stands without looking at each
    descriptor."""
    if token is None:
        return False, 0
    me = object()
    _WAITERS.append(me)
    try:
        lock = _LOCK
        lock.acquire()
    finally:
        _WAITERS.remove(me)
    try:
        with _held(lock):
            q = _queue()
            if not _mine(q, token) or not q.drain():
                return False, 0
            seq, heard = token[2], q.heard
            if heard <= seq or heard <= heard_upto:
                return True, heard      # nothing anyone asked about since
            if q.overflow > seq:
                return False, 0
            alive, last_self, last_any, last_name = q.alive, q.last_self, q.last_any, q.last_name
            for wd, names in token[3]:
                if not alive.get(wd) or last_self.get(wd, 0) > seq:
                    return False, 0
                if names is None:
                    if last_any.get(wd, 0) > seq:
                        return False, 0
                else:
                    for n in names:
                        if last_name.get((wd, n), 0) > seq:
                            return False, 0
            return True, heard
    except Exception:                   # noqa: BLE001
        return False, 0


class _held:
    """Release a lock already taken, on the way out."""

    __slots__ = ("lock",)

    def __init__(self, lock) -> None:
        self.lock = lock

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc) -> None:
        self.lock.release()


def _release(token: Optional[Token]) -> None:
    if token is None:
        return
    try:
        with _LOCK:
            q = _Q[0]
            if _mine(q, token):
                q.release(wd for wd, _names in token[3])
    except Exception:                   # noqa: BLE001
        pass


class Watch:
    """A watch over the process's queue (the module docstring says what ``lookups`` and
    ``listings`` cover). :meth:`quiet` is True only while nothing it watches changed since the
    call that armed it, and that call returned False, so the caller runs its full check after
    each False. One caller at a time: a caller shared by threads holds its own lock around it."""

    __slots__ = ("lookups", "listings", "why", "_box", "_heard", "__weakref__")

    def __init__(self, lookups: Iterable[Lookup] = (), listings: Iterable[str] = ()) -> None:
        self.lookups = tuple(lookups)
        self.listings = tuple(dict.fromkeys(listings))
        #: why an arming failed (see _arm), or "closed", after which quiet() stays False
        self.why: Optional[str] = None
        self._box: list = [None]        # the token, in a box a collected watch leaves behind
        self._heard = 0
        weakref.finalize(self, _ORPHANS.append, self._box)

    def quiet(self) -> bool:
        token = self._box[0]
        if token is not None:
            ok, heard = _unchanged(token, self._heard)
            if ok:
                self._heard = heard
                return True
        new = None
        if self.why is None and (self.lookups or self.listings):
            new, why = _arm(self.lookups, self.listings)
            if new is None:
                self.why = why
        self._box[0], self._heard = new, 0
        _release(token)                 # after the new arming took what both share
        return False

    def close(self) -> None:
        """Give back the watch descriptors it holds; quiet() is False from then on."""
        token, self._box[0] = self._box[0], None
        self.why = "closed"
        _release(token)

    @property
    def failed(self) -> bool:
        """Whether an arming failed or the watch was closed, so every check stats."""
        return self.why is not None

    @property
    def armed(self) -> bool:
        """Whether the last :meth:`quiet` armed it (else every check stats)."""
        return self._box[0] is not None

    @property
    def token(self) -> Optional[Token]:
        """The arming the next :meth:`quiet` compares with: a caller that records which arming
        its full check passed under compares this with it."""
        return self._box[0]


def watching() -> int:
    """How many watch descriptors this process's queue holds (0 without one)."""
    with _LOCK:
        q = _Q[0]
        if not (isinstance(q, _Queue) and q.pid == os.getpid()):
            return 0
        q.drain()
        _release_orphans(q)
        return len(q.kernel)
