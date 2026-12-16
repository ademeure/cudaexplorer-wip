"""One writer for temporary result strings and binary volume returns. The byte limit covers this
process's view of the mount (independent Modal snapshots cannot share a quota), and
``_gc_blob_stores`` owns expiry.

The store is shared fairly between sessions. A write names its holder, the client key of the
run that made it (``owned_by``, which the server enters around every run it dispatches), as a
tag in the file name. When a write would pass the limit, the holder with the most bytes gives up
its oldest finished returns until the write fits, so one session's volume never refuses or evicts
another session that holds less. The returns of a call still open (``scope``) are never evicted,
so a reply never names a file that a write made while it ran removed. A spilled reply's file
(``transport``, kernelbox.result_spill) is not evicted by any writer for TRANSPORT_KEEP_S after
its write either, since its router reads it only after the reply arrives, which can be after the
call closed and a later call, in this container or another one on the same volume, needed room.
Its name tells it apart (TRANSPORT_RE), and its own mtime gives its age, so a writer that did not
write it keeps it too. That holds for every spilled reply, a single-use class's and a rejected
batch's included, so spills no router has read yet hold their room from every writer for 120 s,
and a large write meanwhile can be refused where it would have evicted them. A write is refused
only when it is larger than the whole store, or when the writer already holds the most and
nothing it holds may give way (all of it belongs to calls still open, or is a spilled reply its
router may still read).

An age rather than the router's read ends the keep, because a writer learns of that read only
once a reload shows the file gone, and a router that never reads must not hold the room for good.
The keep binds only writers that know the name: during a deployment overlap, a writer of an
older version takes the file for an ordinary return and may evict it at once. The age runs from
the file's write, so the time before the router resolves the reply (the commit and the reply's
way back) counts against it as well as the router's wait, and a router can find its file evicted
by a writer that needed room even inside its own wait, always so past 120 s
(KBOX_RESULT_SPILL_WAIT_S). The age is read against the evicting machine's clock, so a skew
between two containers' clocks moves the keep's end by as much. The returns sweep of a router
that mounts the task store (KBOX_RETURNS_TTL_S) removes files by its own age rule, which this keep
does not change."""
from __future__ import annotations

import collections
import contextlib
import contextvars
import hashlib
import logging
import os
import re
import threading
import time

from rsi_core.io import atomic_open

RETURNS_MAX_BYTES = int(os.environ.get("KBOX_RETURNS_MAX_BYTES", str(2 * 1024**3)))
if RETURNS_MAX_BYTES < 0:
    raise ValueError("KBOX_RETURNS_MAX_BYTES must be nonnegative")
#: A holder's tag: the first 16 hex digits of a hash of its client key, never the key itself.
_TAG = r"-u[0-9a-f]{16}"
NAME_RE = re.compile(r"blob-[0-9a-f]{64}(-[0-9a-f]{8,16})?(" + _TAG + r")?\.bin")
#: A write in progress: rsi_core.io's temp of a return (old writers used .part names), so its
#: bytes count toward the holder writing it when room is made.
PART_RE = re.compile(r"\.?" + NAME_RE.pattern + r"(?:\.part(?:-\d+)?|\.[0-9a-f]{12}\.tmp)")
#: Exactly the names write_return gives a return.
WRITTEN_RE = re.compile(r"blob-[0-9a-f]{64}-[0-9a-f]{12}(" + _TAG + r")?\.bin")
#: Exactly the names write_return gives a spilled reply's file: a 16-digit nonce where a return's
#: has 12, inside NAME_RE, so every router reads it and every writer can keep it (_make_room).
TRANSPORT_RE = re.compile(r"blob-[0-9a-f]{64}-[0-9a-f]{16}(" + _TAG + r")?\.bin")
_TAG_RE = re.compile(r"-u([0-9a-f]{16})\.bin$")
_TAG_INFO = b"kernelbox/returns-holder\0"
_write_lock = threading.Lock()
log = logging.getLogger(__name__)
#: The calls still open in this process, whose returns no write evicts (under _write_lock).
_open: set = set()
#: Names this process gave up for room, newest last, so a fetch of one fails at once.
_given_up: "collections.OrderedDict[str, None]" = collections.OrderedDict()
_GIVEN_UP_KEEP = 4096
#: How long after its write no writer evicts a spilled reply's file: the router's wait for it
#: (result_spill.RESOLVE_WAIT_S, 30 s by default) plus 90 s for the reply's way to the router.
#: What else bounds the keep (an older writer, the time before resolution, clock skew, the returns
#: sweep) is in the module's docstring.
TRANSPORT_KEEP_S = 120.0


class _Call:
    """One call's writes: its holder's tag and the names it published."""
    __slots__ = ("tag", "written")

    def __init__(self, tag: str):
        self.tag = tag
        self.written: set[str] = set()


_call_var: contextvars.ContextVar[_Call | None] = contextvars.ContextVar(
    "kbox_returns_call", default=None)


def holder_tag(key: str) -> str:
    """The tag a client key's returns carry ("" for no key)."""
    if not key:
        return ""
    return hashlib.sha256(_TAG_INFO + key.encode("utf-8", "replace")).hexdigest()[:16]


def _open_call(tag: str) -> tuple:
    call = _Call(tag)
    with _write_lock:
        _open.add(call)
    return call, _call_var.set(call)


def own(key: str) -> tuple:
    """Write this context's returns as ``key``'s, as one open call, until ``disown``;
    ``asyncio.to_thread`` carries it into the thread."""
    return _open_call(holder_tag(key))


def disown(opened: tuple) -> None:
    call, token = opened
    _call_var.reset(token)
    with _write_lock:
        _open.discard(call)


@contextlib.contextmanager
def owned_by(key: str):
    """``own`` for the block."""
    opened = own(key)
    try:
        yield
    finally:
        disown(opened)


@contextlib.contextmanager
def scope():
    """One call's writes: inside the call ``owned_by`` opened if there is one, else a call of its
    own with no holder."""
    if _call_var.get() is not None:
        yield
        return
    opened = _open_call("")
    try:
        yield
    finally:
        disown(opened)


def given_up(name: str) -> bool:
    """Whether this process gave ``returns/<name>`` up for room."""
    with _write_lock:
        return name in _given_up


def admission_policy() -> dict:
    """Configuration of this process, not a claim about another worker."""
    return {"max_bytes": RETURNS_MAX_BYTES, "scope": "visible_mount",
            "coordination": "process_threads",
            "on_limit": "largest_holder_gives_up_its_oldest",
            "global_quota": False,
            "limitation": "independent mount snapshots can admit concurrently"}


def _tag_of(name: str) -> str:
    m = _TAG_RE.search(re.sub(r"\.(?:part(?:-\d+)?|[0-9a-f]{12}\.tmp)$", "", name))
    return m.group(1) if m else ""


def _unread_transport(name: str, mtime: float, now: float) -> bool:
    """Whether ``name`` is a spilled reply's file written less than TRANSPORT_KEEP_S before
    ``now``, by its mtime, which its router may still read, whichever writer wrote it."""
    return TRANSPORT_RE.fullmatch(name) is not None and now - mtime < TRANSPORT_KEEP_S


def _make_room(directory: str, need: int, call: _Call) -> None:
    """Evict until ``need`` more bytes fit, or refuse. Every regular file counts toward the
    limit; only finished returns of calls no longer open can be evicted, and no spilled reply
    its router may still read (``_unread_transport``). Under _write_lock."""
    kept = set(call.written).union(*(c.written for c in _open))
    now = time.time()
    used = 0
    held: dict[str, int] = {}
    evictable: dict[str, list] = {}
    with os.scandir(directory) as entries:
        for entry in entries:
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                st = entry.stat(follow_symlinks=False)
            except FileNotFoundError:  # a reader accepted it meanwhile
                continue
            used += st.st_size
            finished = NAME_RE.fullmatch(entry.name) is not None
            if not (finished or PART_RE.fullmatch(entry.name)):
                continue
            tag = _tag_of(entry.name)
            held[tag] = held.get(tag, 0) + st.st_size
            if finished and entry.name not in kept \
                    and not _unread_transport(entry.name, st.st_mtime, now):
                evictable.setdefault(tag, []).append((st.st_mtime, st.st_size, entry.path))
    if used + need <= RETURNS_MAX_BYTES:
        return
    if need > RETURNS_MAX_BYTES:
        raise ValueError(
            f"returns retention limit: one {need}-byte return exceeds "
            f"KBOX_RETURNS_MAX_BYTES={RETURNS_MAX_BYTES}; return less of this output")
    me = call.tag
    before = held.get(me, 0)
    held[me] = before + need
    for files in evictable.values():
        files.sort(reverse=True)            # oldest last, for pop()
    # Choose every file to give up first, and remove them only once the write is sure to fit,
    # so a refused write evicts nothing.
    plan, room = [], used
    while room + need > RETURNS_MAX_BYTES:
        # The most bytes give way, counting the writer's with this write, and the writer first
        # among equals; but a holder is never cut for a writer that already held as much.
        victim = max((t for t, files in evictable.items() if files),
                     key=lambda t: (held[t], t == me), default=None)
        if victim is None or (victim != me and held[victim] <= before):
            raise ValueError(
                f"returns retention limit: {used} bytes held + {need} new exceed "
                f"KBOX_RETURNS_MAX_BYTES={RETURNS_MAX_BYTES}, and nothing may give way: this "
                f"writer holds {before} bytes, and open calls' returns, spilled replies not yet "
                "read, writes in progress and files the store did not write all stay; fetch "
                "earlier results or return less")
        _mtime, size, path = evictable[victim].pop()
        plan.append(path)
        room -= size
        held[victim] -= size
    for path in plan:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        _given_up[os.path.basename(path)] = None
        if len(_given_up) > _GIVEN_UP_KEEP:
            _given_up.popitem(last=False)
    log.info("returns store: evicted %d file(s), %d bytes, of the largest holder for a "
             "%d-byte write", len(plan), used - room, need)


def write_return(raw: bytes | memoryview, root: str, *, transport: bool = False) -> dict:
    """Publish one private, nonce-named file, making room as the module says, or refuse before
    writing. Only this call's partial is removed on failure. ``transport`` marks a spilled
    reply's file by its name (TRANSPORT_RE), which every writer then keeps for TRANSPORT_KEEP_S."""
    sha = hashlib.sha256(raw).hexdigest()
    call = _call_var.get() or _Call("")
    tag = f"-u{call.tag}" if call.tag else ""
    nonce = os.urandom(8 if transport else 6).hex()
    name = f"blob-{sha}-{nonce}{tag}.bin"
    directory = os.path.join(root, "returns")
    dest = os.path.join(directory, name)
    with _write_lock:
        os.makedirs(directory, exist_ok=True)
        _make_room(directory, len(raw), call)
        # flushed, renamed and its directory synced; a failure removes only this call's temp
        with atomic_open(dest, fsync_dir=True) as fh:
            fh.write(raw)
        call.written.add(name)
    return {"file": f"returns/{name}", "sha256": sha, "bytes": len(raw)}


def withdraw(files: list, root: str) -> None:
    """Remove files this process published (write_return's ``file`` values, under ``root``) that
    no reply will name, best effort, so they hold no room: a spill that failed part way."""
    with _write_lock:
        for rel in files:
            try:
                os.unlink(os.path.join(root, rel))
            except OSError:
                pass
