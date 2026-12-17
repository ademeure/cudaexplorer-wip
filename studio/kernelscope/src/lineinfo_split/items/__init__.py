"""Authoritative SQLite metadata and optional immutable payload directories.

Payload preparation and synchronization precede the short row transaction. SQLite
owns recovery; a FULL removal transaction queues exact retired paths before erasure.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import copy
import errno
import fcntl
import gzip
import hashlib
import io
import json
import logging
import os
import re
import shutil
import stat
import threading
import time
import uuid
import zlib

from rsi_core import forksafe, io as _rio

from .. import product_cache
from ..names import KERNEL_FILE_DIRS
from ..nofollow import open_nofollow, read_regular

LAYOUT = "kscope-items@2"
ITEM_SCHEMA = "kscope-item@1"
FORMAT_FILE = "format.json"
# The lock a first start takes while it lays the layout; every prepare opens it again.
LAYOUT_LOCK = ".layout.lock"
# A work folder's lock and stamp may lie where a person's own code writes (their home's work), and the front lays a
# person's layout before it starts their serve, so the step waits for the lock a bounded time and reads the stamp
# without following a link, without waiting for a FIFO's writer, and only up to a size no stamp reaches
# (_initialize_work_layout).
LAYOUT_LOCK_WAIT_S = 5.0
LAYOUT_LOCK_POLL_S = 0.05
STAMP_MAX_BYTES = 4096
_INSERT_PUB = ("INSERT INTO pubs(kind,iid,name,kernel,owner_kind,owner_id,published_ns,document,byte_size) "
               "VALUES(?,?,?,?,?,?,?,?,?)")
# The name a tree takes beside its old place while its erasure is queued (_queue_identity). The
# hosted save never holds one (studio/cloud/persist.py), because the queue row stays in SQLite.
ERASE_PREFIX = ".erase-"
ERASE_NAME = re.compile(re.escape(ERASE_PREFIX) + r"[0-9a-f]{32}")
KINDS = frozenset({"version", "event", "run", "runnote", "capture", "compare", "failed",
                   "payload", "memokey", "thinned", "vnote", "verification"})
ROLES = ("record", "payload")
_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}")
_ITEM_WORKERS = 16
_MAX_OWNER_DEPTH = 8
_CLOCK_LOCK = forksafe.fresh(threading.RLock())
_OP_STARTS = forksafe.fresh([])


class ItemError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class ItemExists(ItemError):
    def __init__(self, kind, iid):
        super().__init__("item_exists", f"item {kind}/{iid} already exists")


class LayoutError(ItemError):
    pass


from . import database  # The error types precede the backend's named refusals.


def _abs(data_dir):
    return os.path.abspath(data_dir)


def _check_kind(kind):
    if kind not in KINDS:
        raise ItemError("bad_item_kind", f"unknown item kind {kind!r}")
    return kind


def check_id(iid):
    if not isinstance(iid, str) or not _ID.fullmatch(iid):
        raise ItemError("bad_item_id", f"bad item id {iid!r}")
    return iid


def root(data_dir):
    return os.path.join(_abs(data_dir), "items")


def _kind_dir(data_dir, kind):
    return os.path.join(root(data_dir), _check_kind(kind))


def _sync(path):
    fd = open_nofollow(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json(dest, document):
    # the layout stamp: its bytes, then its directory entry, flushed as before
    _rio.atomic_write_text(dest, database.encode(document) + "\n", mkdir=True, fsync_dir=True)


def check_layout(data_dir):
    try:
        with open(os.path.join(data_dir, FORMAT_FILE), encoding="utf-8") as source:
            layout = json.load(source)
    except (FileNotFoundError, ValueError) as exc:
        raise LayoutError("store_layout", f"{data_dir}: initialize or carry this data directory offline") from exc
    if layout != {"layout": LAYOUT}:
        raise LayoutError("store_layout", f"{data_dir}: this data directory needs the offline carry-over")
    if not os.path.isfile(database.filename(data_dir)):
        raise LayoutError("store_missing", f"{data_dir}: the authoritative database is missing")


def ensure_layout(data_dir):
    """Initialize a fresh store, or add to a laid one the indexes this code declares and it lacks
    (database.add_indexes), so a CLI writer finds the indexes it names. The rest of the schema
    changes only at a serve's start (prepare), because a live serve may still use it. Never promote
    the old disposable index."""
    return _initialize_layout(data_dir)


def _old_store(data_dir, *, restoring=False):
    """The entry of an unstamped data directory that only an old store leaves, or None. The family
    locks in heads/.kernel-locks are this layout's own, since a hold takes them before its check."""
    for name in ("store",) if restoring else ("store", "items"):
        if os.path.lexists(os.path.join(data_dir, name)):
            return name
    if not restoring:
        try:
            if set(os.listdir(os.path.join(data_dir, "heads"))) - {family.LOCKS_DIR}:
                return "heads"
        except FileNotFoundError:
            pass
        except OSError:
            return "heads"
    return None


def _gone():
    return ItemError("store_gone", "The data directory is gone.")


def _readable(data_dir):
    """Whether a reader of a data directory reads its store (True), or reads it as an empty one
    (False): a directory no store was made in, such as a plan's own directory. It never writes, so
    an old store or an unstamped database refuses and is left to the next start or the offline
    carry."""
    if _stamped(data_dir):
        return True
    if not os.path.isdir(data_dir):
        if os.path.lexists(data_dir):
            raise LayoutError("store_layout", f"{data_dir} is not a directory")
        return False
    if not (_old_store(data_dir) or os.path.lexists(database.filename(data_dir))):
        return False
    # A first start holds the layout lock until it stamps, so wait for one in progress, then look
    # again: a store that was being laid, or that was laid since the first look, is no old store.
    with contextlib.suppress(FileNotFoundError):
        with open(os.path.join(data_dir, LAYOUT_LOCK), "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
    if _stamped(data_dir):
        return True
    raise LayoutError("store_layout", f"{data_dir}: initialize or carry this data directory offline")


def _writable(data_dir):
    """Lay a fresh store on a writer's first use of a data directory without the stamp, as
    ensure_layout does, so neither a library nor a CLI user runs a separate step; an old store
    refuses. It lays the directory itself but never a missing parent (a removed personal home)."""
    if _stamped(data_dir):
        return
    if not os.path.isdir(os.path.dirname(_abs(data_dir))):
        raise _gone()
    ensure_layout(data_dir)


def _stamped(data_dir):
    return os.path.isfile(os.path.join(data_dir, FORMAT_FILE))


def _upgrade(data_dir):
    """A serve's start: bring a laid store's schema to this code's (items/database.py), unless it
    holds it already. Missing indexes come first, under the store's gate shared, which a CLI's run
    leaves free. Whatever is still behind (a numbered step, a dropped or replaced index, a trigger
    or derived-table change) waits a little for the store's gate exclusively, so no request in
    flight sees it, then refuses."""
    if not database.behind(data_dir):
        return
    try:
        database.add_indexes(data_dir)
    except ItemError as exc:
        if exc.code != "store_schema":    # its refusal is what the exclusive upgrade below is for
            raise
    if not database.behind(data_dir):
        return
    with contextlib.ExitStack() as gate:
        try:
            gate.enter_context(family.restore_exclusive(data_dir, wait_s=family.EXCLUSIVE_WAIT_S))
        except ItemError as exc:
            raise ItemError("store_busy", "Bringing the item database's schema to this code's needs the store "
                            "to itself, and another request or process still uses it. Stop the others on "
                            "this data directory, then start the serve again.") from exc
        with _rio.locked(os.path.join(data_dir, LAYOUT_LOCK).removesuffix(".lock")):
            check_layout(data_dir)        # its database is still there, so create lays no new one
            with database.connection(data_dir, create=True):
                pass


def _initialize_layout(data_dir, *, restoring=False, full=False):
    database.check_runtime()
    data_dir = _abs(data_dir)
    if os.path.exists(os.path.join(data_dir, FORMAT_FILE)):
        check_layout(data_dir)
        if full:
            _upgrade(data_dir)
        else:
            database.add_indexes(data_dir)
        return False
    if not os.path.exists(os.path.join(data_dir, FORMAT_FILE)) and _old_store(data_dir, restoring=restoring):
        # An initializer may have completed since the missing-stamp check. Wait
        # for an existing first start without creating a file in a legacy store.
        with contextlib.suppress(FileNotFoundError):
            with open(os.path.join(data_dir, LAYOUT_LOCK), "rb") as pending:
                fcntl.flock(pending, fcntl.LOCK_SH)
        if not _stamped(data_dir):
            raise LayoutError("store_layout", f"{data_dir}: carry the existing store offline before opening it")
    with _rio.locked(os.path.join(data_dir, LAYOUT_LOCK).removesuffix(".lock")):
        if os.path.exists(os.path.join(data_dir, FORMAT_FILE)):
            check_layout(data_dir)        # another start laid it meanwhile
            return False
        if _old_store(data_dir, restoring=restoring) or not database.discard_empty(data_dir):
            raise LayoutError("store_layout", f"{data_dir}: carry the existing store offline before opening it")
        with database.connection(data_dir, create=True):
            pass
        database.flush(data_dir)
        _write_json(os.path.join(data_dir, FORMAT_FILE), {"layout": LAYOUT})
        return True


def prepare(data_dir):
    """A serve's start: lay a fresh store, or bring a laid one's whole schema to this code's
    (_upgrade), and finish its queued filesystem removals."""
    _initialize_layout(data_dir, full=True)
    # One kept connection for the sweep's per-entry checks: after the gzip re-encode of a large
    # store it erases thousands of old publications, 12 ms each with a connection apiece and 0.8 ms
    # with one.
    with database.operation():
        try:
            with family.restore_exclusive(data_dir):
                sweep_orphans(data_dir)
        except ItemError as exc:
            if exc.code != 'store_busy':
                raise
            # Another live process owns publication admission. Its staged bytes are
            # not abandoned; the next quiescent startup can sweep them safely.
            drain_erasure(data_dir, strict=False)


#: A checkout's markers in a kernel's work directory (serve/checkout_ops.py), which say a checkout
#: is unfinished, so every copy of the directory keeps them.
CHECKOUT_DIR = ".checkout"
# the memo and build folders without a leading dot: the build memo's dependencies, the shadow
# include tree each build target's folder keeps, and crossval's
_MEMO_DIRS = frozenset({"build_memo_deps", "shadow", "crossval"})
# a ktime or SASS-trace op's workdir in its kernel's dir (serve/shard_patches.py:op_workdir)
_OP_WORKDIR = re.compile(r"(?:ktime|sasstrace)-(tmp|kept)\.[a-z0-9_]{8}")


def work_memo(parts, directory=True) -> bool:
    """Whether the entry at ``parts`` (its path under a kernel's work directory, split) is made
    again by a build or a capture, or is a check's verdict, so a pack and the offline carry-over
    leave it out. Every hidden folder at the top is but the checkout markers, and nothing in the
    kernel's own tree/ and plans/ is but an old store's plan stage. The schedule verdicts in
    ``.products/verdicts`` (kerneltools' sassedit/verdict.py:root) stay behind too: a pack anyone
    can make by hand must never vouch for bytes, so a store trusts only the checks it ran itself
   , and a copy's checks run again. A hosted save keeps them, since it restores the same
    person's own store (studio/cloud/persist.py:_pruned)."""
    name = parts[-1]
    if parts[0] == product_cache.DIRNAME:
        return len(parts) == 2
    if not directory:
        return False
    if len(parts) == 1:
        return (name.startswith(".") and name != CHECKOUT_DIR or name in _MEMO_DIRS
                or _OP_WORKDIR.fullmatch(name) is not None)
    if parts[0] in KERNEL_FILE_DIRS:
        return list(parts) == ["plans", ".planstage"]   # serve/plan_files.py:STAGE_DIR, in old stores
    return name in _MEMO_DIRS


@contextlib.contextmanager
def _work_layout_lock(workdir):
    """Hold ``workdir``'s layout lock, waiting at most LAYOUT_LOCK_WAIT_S for another holder -> LayoutError store_busy
    past that, or store_layout when the lock cannot be made or opened (a link or a folder at its name)."""
    deadline = time.monotonic() + LAYOUT_LOCK_WAIT_S
    with contextlib.ExitStack() as held:
        while True:
            try:
                held.enter_context(_rio.locked(os.path.join(workdir, LAYOUT_LOCK).removesuffix(".lock"),
                                               blocking=False))
                break
            except _rio.LockBusy:
                if time.monotonic() >= deadline:
                    raise LayoutError("store_busy", f"{workdir}: another process holds its layout lock") from None
                time.sleep(LAYOUT_LOCK_POLL_S)
            except _rio.LockRefused:
                raise LayoutError("store_layout", f"{workdir}: its layout lock cannot be opened") from None
        yield


def _holds_work(workdir) -> bool:
    """Whether ``workdir`` holds any name but its layout lock, read up to the first such name."""
    with os.scandir(workdir) as entries:
        return any(entry.name != LAYOUT_LOCK for entry in entries)


def _initialize_work_layout(workdir, *, restoring=False, used_ok=False):
    with _work_layout_lock(workdir):
        stamp = os.path.join(workdir, FORMAT_FILE)
        try:
            laid = json.loads(read_regular(stamp, max_bytes=STAMP_MAX_BYTES))
        except FileNotFoundError:
            if not restoring and _holds_work(workdir):
                if used_ok:
                    return
                raise LayoutError("store_layout", f"{workdir}: carry the existing workspace offline before opening it")
            _write_json(stamp, {"layout": LAYOUT})
            return
        except (OSError, ValueError, RecursionError):
            # a link, a FIFO, a folder, a file over the cap, or bytes that are no JSON or nest too deep to read
            raise LayoutError("store_layout", f"{workdir}: its layout stamp is unreadable; carry the workspace "
                                              "offline") from None
        if laid != {"layout": LAYOUT}:
            raise LayoutError("store_layout", f"{workdir}: carry the workspace offline")


def ensure_work_layout(workdir):
    _initialize_work_layout(workdir)


def open_build_work(workdir):
    """A batch build's work dir (``lineinfo-split pipeline``): stamped when fresh, so a serve can
    open the pair later, and checked when stamped. An unstamped one that other commands already
    wrote into (``split``'s shadows, ``match``, a serve's own work root beneath it, an older build)
    is used as it is, unstamped: a batch build is never a tree build, so it writes only its
    kernel's own directory (pipeline.py:build_dir), and an old store's pair is refused by its data
    directory (ensure_layout), as the offline carry decides."""
    _initialize_work_layout(workdir, used_ok=True)


def stamp_restored_work(workdir):
    """Stamp files already accepted by an explicit restore or offline carry boundary."""
    _initialize_work_layout(workdir, restoring=True)


def write_block():
    """The item-store write this thread holds, in words, or None: a head update (heads.preparing
    holds the kernels' head locks) or a write transaction. A call that waits on a person's page
    (rsi_core.mcp.relay_send_check) is refused inside either, because the person's other requests
    wait for the same locks."""
    from . import heads
    if heads._states():
        return "items.heads.update"
    if database.writing_here():
        return "an item-store write transaction"
    return None


@contextlib.contextmanager
def reading(data_dir):
    """Read authoritative SQL rows while excluding whole-store restore.

    On a store, a nested call on this thread shares its outer block's handle, and the later
    outermost blocks of the request or op it runs in reuse its connection (database.operation).
    Callers retain decoded documents, never the handle or a cursor, because both stop working
    when the outermost block on the store ends.
    """
    if not _readable(data_dir):
        with database.empty() as db:
            yield db
        return
    with family.hold(data_dir, [], what='metadata read'):
        check_layout(data_dir)
        with database.connection(data_dir) as db:
            yield db


@contextlib.contextmanager
def writing(data_dir, *, destructive=False, wait_s=None):
    """Make one native SQL metadata decision after preparing filesystem inputs.

    Destructive decisions use FULL synchronization. Nested callers inherit the
    outer durability policy and may not upgrade a NORMAL transaction to FULL.
    """
    _writable(data_dir)
    from . import written
    try:
        with family.hold(data_dir, [], what='metadata write'):
            check_layout(data_dir)
            with database.transaction(data_dir, destructive=destructive, wait_s=wait_s) as db:
                yield db
    finally:
        # the kernels it wrote, to the listener once the outermost write ended (items/written.py)
        if not database.writing_here():
            written.flush()


@contextlib.contextmanager
def held(data_dir):
    """An explicit FULL metadata batch; payload preparation should precede entry."""
    _writable(data_dir)
    with family.hold(data_dir, [], what='metadata batch'):
        with database.connection(data_dir) as db:
            nested = db.in_transaction
            with writing(data_dir, destructive=True):
                floor = db.execute('SELECT coalesce(max(id),0) FROM erase_queue').fetchone()[0]
                yield
                queued = [r[0] for r in db.execute('SELECT id FROM erase_queue WHERE id>?', (floor,))]
            if not nested:
                drain_erasure(data_dir, queue_ids=queued)


@contextlib.contextmanager
def op_clock(start_ns):
    if not isinstance(start_ns, int) or isinstance(start_ns, bool) or not -(1 << 63) <= start_ns < (1 << 63):
        raise ItemError('bad_item_time', 'An operation clock must be an integer nanosecond timestamp.')
    mine = [int(start_ns)]
    with _CLOCK_LOCK:
        _OP_STARTS.append(mine)
    try:
        yield
    finally:
        with _CLOCK_LOCK:
            _OP_STARTS.remove(mine)


def current_clock():
    with _CLOCK_LOCK:
        return _OP_STARTS[-1][0] if _OP_STARTS else None


def role(item):
    return "payload" if item.get("role") == "payload" else "record"


def with_rows(reader, *args, rows=None):
    """``reader(*args)``, handing it ``rows`` (a lookups.Prefetched) only when there are some, so a
    reader called without rows is called exactly as it always was."""
    return reader(*args) if rows is None else reader(*args, rows=rows)


def _row(data_dir, kind, iid, rows=None):
    """``(publication name, document)`` of one item, or None. ``rows`` is a lookups.Prefetched read
    in bulk, which answers in place of the store round trip."""
    kind, iid = _check_kind(kind), check_id(iid)
    if rows is not None:
        return rows.row(kind, iid)
    with reading(data_dir) as db:
        return db.execute("SELECT name,document FROM pubs WHERE kind=? AND iid=?", (kind, iid)).fetchone()


def get(data_dir, kind, iid, rows=None):
    found = _row(data_dir, kind, iid, rows)
    return json.loads(found[1]) if found else None


def publication_name(data_dir, kind, iid):
    found = _row(data_dir, kind, iid)
    return found[0] if found else None


def locate(data_dir, kind, iid, rows=None):
    """Return a payload directory and fresh document from the same selected row.

    Metadata-only items have no directory on disk. A missing item returns None.
    """
    found = _row(data_dir, kind, iid, rows)
    return (os.path.join(_kind_dir(data_dir, kind), found[0]), json.loads(found[1])) if found else None


def _rel_name(name):
    if not isinstance(name, str) or not name or os.path.isabs(name):
        raise ItemError("bad_item_path", f"bad item path {name!r}")
    name = os.path.normpath(name)
    if name in (".", "..", "item.json") or name.startswith("../"):
        raise ItemError("bad_item_path", f"bad item path {name!r}")
    return name


def _plain_parents(base, relative, *, create=False):
    parent = os.path.abspath(base)
    for part in relative.split(os.sep)[:-1]:
        parent = os.path.join(parent, part)
        if create:
            with contextlib.suppress(FileExistsError):
                os.mkdir(parent, 0o700)
        if not stat.S_ISDIR(os.lstat(parent).st_mode):
            raise ItemError('snapshot_file', 'Payload ancestors must be plain directories.')


def _same_bytes(source, target):
    with os.fdopen(open_nofollow(source, os.O_RDONLY), 'rb') as left:
        with os.fdopen(open_nofollow(target, os.O_RDONLY), 'rb') as right:
            while True:
                a, b = left.read(1 << 20), right.read(1 << 20)
                if a != b:
                    return False
                if not a:
                    return True


def _import_payload(data_dir, payload_root, relative, size):
    source, target = os.path.join(payload_root, relative), os.path.join(data_dir, relative)
    try:
        _plain_parents(payload_root, relative)
        incoming = os.lstat(source)
        if not stat.S_ISREG(incoming.st_mode) or incoming.st_size != size:
            raise ItemError('snapshot_file', 'An exported payload is absent or has changed.')
        _plain_parents(data_dir, relative, create=True)
        if source != target:
            if os.path.lexists(target):
                if not stat.S_ISREG(os.lstat(target).st_mode) or not _same_bytes(source, target):
                    raise ItemError('snapshot_file', 'A restored immutable payload conflicts with its existing bytes.')
            else:
                with os.fdopen(open_nofollow(source, os.O_RDONLY), 'rb') as inp:
                    with os.fdopen(open_nofollow(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as out:
                        shutil.copyfileobj(inp, out)
        st = os.lstat(target)
        if not stat.S_ISREG(st.st_mode) or st.st_size != size or st.st_nlink != 1:
            raise ItemError('snapshot_file', 'An exported payload is absent or has changed.')
    except OSError as exc:
        raise ItemError('snapshot_file', 'An exported payload is absent or cannot be restored.') from exc
    return target


def publication_file(directory, filename):
    return os.path.join(os.path.abspath(directory), _rel_name(filename))


# A payload file may be stored gzip-encoded under its ordinary name (a version's artifact.json),
# and what the item holds is its decoded bytes. A reader tells the two encodings apart by the first
# two bytes, which no JSON text starts with, so a payload stored plain reads as before.
GZIP_MAGIC = b"\x1f\x8b"


# The most bytes one gzip-encoded payload may decode to: a pack's own cap (items.pack), so a file
# from someone else's pack that decodes 1000 to 1 costs a reader no more than a plain file could.
DECODED_MAX = 1 << 30


class _Decoded(gzip.GzipFile):
    """A gzip reader that refuses, with ValueError, to decode past DECODED_MAX bytes."""

    def read(self, size=-1):
        left = DECODED_MAX + 1 - self.tell()
        data = super().read(left if size is None or size < 0 else min(size, left))
        if self.tell() > DECODED_MAX:
            raise ValueError(f"a gzip-encoded payload decodes past {DECODED_MAX} bytes")
        return data


def gzip_bytes(data):
    """``data`` encoded as a payload is stored: level 1, which turns a 46 MB artifact into a tenth
    of that in 0.11 s, and no time or name in the header, so equal bytes encode alike."""
    return gzip.compress(data, compresslevel=1, mtime=0)


@contextlib.contextmanager
def gzip_writer(path):
    """A new payload file at ``path``, written as :func:`gzip_bytes` encodes."""
    with os.fdopen(open_nofollow(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as raw:
        # filename="" keeps the staging path out of the header
        with gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=raw, mtime=0) as out:
            yield out


def payload_gzipped(path):
    """Whether the payload file at ``path`` is stored gzip-encoded."""
    with open(path, "rb") as f:
        return f.read(2) == GZIP_MAGIC


def payload_stream(stream):
    """The open binary file ``stream``, at its start, as the bytes its payload holds: a gzip reader
    over it when it is stored gzip-encoded, else ``stream`` itself."""
    head = stream.read(2)
    stream.seek(0)
    return _Decoded(fileobj=stream, mode="rb") if head == GZIP_MAGIC else stream


def decode_payload(data):
    """A payload file's bytes as the item holds them. A damaged encoding, or one that decodes past
    DECODED_MAX, raises ValueError, as a damaged JSON text does, so a reader's existing refusal
    covers both."""
    if data[:2] != GZIP_MAGIC:
        return data
    try:
        return payload_stream(io.BytesIO(data)).read()
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"a gzip-encoded payload is damaged: {exc}") from exc


def read_payload(path):
    """The bytes the payload file at ``path`` holds, decoded when it is stored gzip-encoded."""
    with open(path, "rb") as f:
        return decode_payload(f.read())


def payload_claimed_size(source):
    """The decoded length a payload file names, from a path or an open binary file (left at its
    start): its size when it is stored plain, else the length its gzip trailer names. A file that
    came in someone else's pack can name any length there, so the claim may label a size or refuse
    early, but never admit work under a limit or set a Content-Length (payload_exceeds measures)."""
    if isinstance(source, (str, bytes, os.PathLike)):
        with open(source, "rb") as f:
            return payload_claimed_size(f)
    size = os.fstat(source.fileno()).st_size
    if source.read(2) == GZIP_MAGIC and size >= 18:
        source.seek(-4, os.SEEK_END)
        size = int.from_bytes(source.read(4), "little")
    source.seek(0)
    return size


def payload_exceeds(path, limit):
    """Whether the payload file at ``path`` holds more than ``limit`` bytes, measured: a file stored
    gzip-encoded is decoded until it passes ``limit``, so the answer costs at most that much work and
    no trailer can understate it. A damaged encoding raises ValueError, as decode_payload does."""
    with open(path, "rb") as f:
        stream = payload_stream(f)
        if stream is f:
            return os.fstat(f.fileno()).st_size > limit
        seen = 0
        try:
            while seen <= limit:
                block = stream.read(min(1 << 20, limit + 1 - seen))
                if not block:
                    return False
                seen += len(block)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError(f"a gzip-encoded payload is damaged: {exc}") from exc
        return True


def path(data_dir, kind, iid, *parts, rows=None):
    found = with_rows(locate, data_dir, kind, iid, rows=rows)
    if not found:
        raise ItemError("item_gone", f"item {kind}/{iid} is gone")
    if not parts:
        return found[0]
    filename = _rel_name(os.path.join(*parts))
    if filename not in found[1].get("files", {}):
        raise ItemError("item_file_gone", f"item {kind}/{iid} has no file {filename}")
    return publication_file(found[0], filename)


item_dir = path        # the selected publication's payload location


def ref(kind, iid, *parts):
    base = "items/" + _check_kind(kind) + "/" + check_id(iid)
    return base + "/" + _rel_name(os.path.join(*parts)) if parts else base


def resolve(data_dir, rel, rows=None):
    """Resolve either a stable item reference or an exact live publication path. ``rows`` is a
    lookups.Prefetched that answers a version reference's row reads (an exact publication's read
    goes to the store)."""
    parts = os.path.normpath(rel).split("/") if isinstance(rel, str) else []
    if len(parts) < 3 or parts[0] != "items":
        raise ItemError("bad_item_path", f"not an item reference: {rel!r}")
    kind, name = parts[1:3]
    if "@" not in name:
        if kind == 'version':
            from ..versions import content_id,legacy_item,_kernel_id
            exact = with_rows(get, data_dir, kind, name, rows=rows)
            if (content_id(name) == name and (exact is None
                    or _kernel_id(exact.get('kernel'),exact['meta']) != name)):
                carried = with_rows(legacy_item, data_dir, name, rows=rows)
                if carried is not None:
                    return with_rows(path, data_dir, kind, carried['id'], *parts[3:], rows=rows)
        return with_rows(path, data_dir, kind, name, *parts[3:], rows=rows)
    filename = _rel_name("/".join(parts[3:])) if len(parts) > 3 else None
    with reading(data_dir) as db:
        row = db.execute("SELECT document FROM pubs WHERE kind=? AND name=?", (_check_kind(kind), name)).fetchone()
    if not row or filename is not None and filename not in json.loads(row[0]).get("files", {}):
        raise ItemError("item_gone", "this exact item publication is unavailable")
    directory = os.path.join(_kind_dir(data_dir, kind), name)
    return directory if filename is None else publication_file(directory, filename)


def list_located(data_dir, kind, *, kernel=None, owner=None, iids=None):
    """``[(document, publication path)]`` of every item of ``kind``, oldest publication first, of one kernel, one
    owner or the item ids ``iids`` only when given."""
    sql, args = "SELECT name,document FROM pubs WHERE kind=?", [_check_kind(kind)]
    if kernel is not None:
        sql += " AND kernel=?"
        args.append(kernel)
    if owner is not None:
        sql += " AND owner_kind=? AND owner_id=?"
        args.extend(owner)
    if iids is not None:
        sql += " AND iid IN (SELECT value FROM json_each(?))"
        args.append(json.dumps(sorted(iids)))
    with reading(data_dir) as db:
        rows = list(db.execute(sql + " ORDER BY published_ns,iid", args))
    return [(json.loads(document), os.path.join(_kind_dir(data_dir, kind), name))
            for name, document in rows]


def list_items(data_dir, kind, *, kernel=None, owner=None):
    return [document for document, _ in list_located(data_dir, kind, kernel=kernel, owner=owner)]


def existing_ids(data_dir, kind, ids):
    wanted, found = sorted(set(ids)), set()
    with reading(data_dir) as db:
        for offset in range(0, len(wanted), 500):
            group = wanted[offset:offset + 500]
            found.update(r[0] for r in db.execute("SELECT iid FROM pubs WHERE kind=? AND iid IN ("
                         + ",".join("?" for _ in group) + ")", [_check_kind(kind)] + group))
    return found


def live_kernels(data_dir, candidates):
    with reading(data_dir) as db:
        return {kernel for kernel in candidates if db.execute("SELECT 1 FROM kernels WHERE kernel=?", (kernel,)).fetchone()}


def logical_total(data_dir):
    with reading(data_dir) as db:
        return db.execute("SELECT logical_bytes FROM store_state WHERE singleton=1").fetchone()[0]


def logical_size(document):
    return len(database.encode(document).encode()) + sum(document.get("files", {}).values())


def _item_document(kind, iid, meta, kernel, owner, created_ns, published_ns, role="record"):
    """An item's stored document, as logical_size counts it, with an empty files' manifest (Stage fills it)."""
    document = {"schema": ITEM_SCHEMA, "kind": kind, "id": iid, "kernel": kernel, "owner": owner,
                "created_ns": created_ns, "published_ns": published_ns, "files": {}, "meta": meta}
    if role != "record":
        document["role"] = role
    return document


def _owner_kernel(db, document):
    owner = document.get("owner")
    if owner:
        found = db.execute("SELECT kernel FROM pubs WHERE kind=? AND iid=?", (owner["kind"], owner["id"])).fetchone()
        if not found:
            raise ItemError("owner_gone", "The item's owner is gone.")
        if document.get("kernel") not in (None, found[0]):
            raise ItemError("owner_kernel", "An item and its owner must belong to the same kernel.")
        return found[0]
    return document["kernel"]


# An erase-queue row whose ``reusable`` is _KEPT is an item's earlier publication, kept readable
# since a re-encode moved the item to a new one. The serve's
# drains leave it; the item's removal releases it to be erased with the item, and startup erases it.
_KEPT = 2


def _queue(db, data_dir, target, kernel, *, reusable=False):
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return
    return _queue_identity(db, target, kernel, st.st_dev, st.st_ino, reusable=reusable)


def _queue_identity(db, target, kernel, device, inode, *, reusable=False):
    trash = os.path.join(os.path.dirname(target), ERASE_PREFIX + uuid.uuid4().hex)
    qid = db.execute("INSERT INTO erase_queue(path,retired,device,inode,kernel,created_ns,reusable) VALUES(?,?,?,?,?,?,?)",
                     (os.path.abspath(target), trash, device, inode, kernel, time.time_ns(), int(reusable))).lastrowid
    # Queue-only removals have private paths too. Their checkpoint must remain
    # retryable after the last intent is acknowledged, even with no publication.
    db.execute("UPDATE store_state SET generation=generation+1,erase_generation=erase_generation+1 WHERE singleton=1")
    return qid


def _selected(db, refs, cascade=True, references=False, known=frozenset()):
    pending, selected = list(refs), {}
    while pending:
        kind, iid = pending.pop()
        if (kind, iid) in selected or (kind, iid) in known:
            continue
        row = db.execute("SELECT name,kernel FROM pubs WHERE kind=? AND iid=?", (kind, iid)).fetchone()
        if not row:
            continue
        selected[kind, iid] = row
        if cascade:
            pending.extend(db.execute("SELECT kind,iid FROM pubs WHERE owner_kind=? AND owner_id=?", (kind, iid)))
        if references:
            pending.extend(db.execute("SELECT 'compare',compare_id FROM comparison_refs WHERE kind=? AND iid=?", (kind, iid)))
    return selected


def _release_kept(db, data_dir, selected):
    """The erase-queue ids of the selected items' kept earlier publications (_KEPT), released to be
    erased with the items."""
    kept = db.execute("SELECT id,path FROM erase_queue WHERE reusable=?", (_KEPT,)).fetchall() if selected else []
    wanted = {(_kind_dir(data_dir, kind), iid) for kind, iid in selected}
    ids = [qid for qid, path in kept if (os.path.dirname(path), os.path.basename(path).partition("@")[0]) in wanted]
    db.executemany("UPDATE erase_queue SET reusable=0 WHERE id=?", [(qid,) for qid in ids])
    return ids


def _delete_rows(db, data_dir, selected):
    queued = _release_kept(db, data_dir, selected)
    for (kind, iid), (name, kernel) in selected.items():
        queued.append(_queue(db, data_dir, os.path.join(_kind_dir(data_dir, kind), name), kernel))
        db.execute("DELETE FROM pubs WHERE kind=? AND iid=?", (kind, iid))
    return [qid for qid in queued if qid is not None]


def drain_erasure(data_dir, *, kernels=None, queue_ids=None, strict=True, certify=True, kept=False,
                  kinds=None):
    """Finish selected durable intents, retaining and reporting every failed removal.

    Explicit removals drain their own committed queue IDs strictly. Startup and
    the serve maintenance tick retry all rows without making unrelated work fail.
    Only ``kept`` (startup) erases the earlier publications a re-encode keeps (_KEPT).
    ``kinds``: the kinds of item ``queue_ids`` belong to, which the forget passes on.
    """
    if not _readable(data_dir):
        return True                                # no store, so nothing is queued
    with family.hold(data_dir, [], what="erase retired paths"):
        with database.connection(data_dir) as db:
            if db.in_transaction:
                return
            sql, args, where = "SELECT id,path,retired,device,inode,kernel,reusable FROM erase_queue", [], []
            if kernels is not None:
                where.append("kernel IN (SELECT value FROM json_each(?))")
                args.append(json.dumps(list(kernels)))
            if queue_ids is not None:
                where.append("id IN (SELECT value FROM json_each(?))")
                args.append(json.dumps(list(queue_ids)))
            if not kept:
                where.append("reusable<?")
                args.append(_KEPT)
            if where:
                sql += ' WHERE ' + ' AND '.join(where)
            rows = list(db.execute(sql + " ORDER BY id", args))
        erased, failures, deferred = [], [], False
        with contextlib.ExitStack() as leases:
            for qid, source, retired, device, inode, kernel, reusable in rows:
                try:
                    if reusable == 1 and kernel is not None:
                        leases.enter_context(family.exclusive(data_dir, [kernel], what='finish erasure', wait_s=0))
                    with database.connection(data_dir) as db:
                        if not db.execute("SELECT 1 FROM erase_queue WHERE id=? AND retired=?", (qid, retired)).fetchone():
                            continue
                    parent = _erase_path(data_dir, qid, source, retired, device, inode)
                    erased.append((qid, retired, parent))
                except family.FamilyBusy as exc:
                    if strict:
                        failures.append((qid, exc))
                    else:
                        deferred = True
                except (OSError, ItemError) as exc:
                    failures.append((qid, exc))
            # The durable queue already names both sides of every rename. Certify
            # the final absent names once per surviving parent before one FULL ack.
            groups = {}
            for qid, retired, parent in erased:
                while not os.path.isdir(parent):
                    parent = os.path.dirname(parent)
                groups.setdefault(parent, []).append((qid, retired))
            acknowledged = []
            if groups:
                with concurrent.futures.ThreadPoolExecutor(max_workers=_ITEM_WORKERS, thread_name_prefix='erase-fsync') as pool:
                    syncs = {parent: pool.submit(_sync, parent) for parent in groups}
                    for parent, future in syncs.items():
                        try:
                            future.result()
                            acknowledged.extend(groups[parent])
                        except OSError as exc:
                            failures.extend((qid, exc) for qid, _retired in groups[parent])
            else:
                acknowledged = [(qid, retired) for qid, retired, _parent in erased]
            if acknowledged:
                try:
                    with database.transaction(data_dir, destructive=True) as db:
                        db.executemany('DELETE FROM erase_queue WHERE id=? AND retired=?', acknowledged)
                except (OSError, ItemError) as exc:
                    failures.extend((qid, exc) for qid, _retired in acknowledged)
        if (rows or certify) and not database.try_flush(data_dir):
            deferred = True
        if acknowledged:
            forget_index(data_dir=data_dir, kinds=kinds if queue_ids is not None else None)
        for qid, exc in failures:
            logging.getLogger(__name__).warning('Erasure intent %s remains queued in %s: %s', qid, data_dir, exc)
        if strict and failures:
            exc = failures[0][1]
            if isinstance(exc, ItemError):
                raise exc
            raise ItemError('erase_io', f'The committed removal remains queued: {exc}') from exc
        return not failures and not deferred


def _erase_path(data_dir, qid, source, retired, device, inode):
    try:
        st = os.lstat(source)
    except FileNotFoundError:
        st = None
    if st and (st.st_dev, st.st_ino) == (device, inode):
        with contextlib.suppress(FileNotFoundError):
            os.rename(source, retired)
    try:
        st = os.lstat(retired)
    except FileNotFoundError:
        st = None
    if st is not None:
        if (st.st_dev, st.st_ino) != (device, inode):
            raise ItemError("erase_identity", "The retired path has an unexpected owner.")
        if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
            # a deleted kernel's worker being killed beside the delete may remove a scratch
            # directory inside this tree at the same time, which stops one rmtree partway
            for _ in range(5):
                with contextlib.suppress(FileNotFoundError):
                    shutil.rmtree(retired)
                if not os.path.lexists(retired):
                    break
            if os.path.lexists(retired):
                raise ItemError("erase_io", "The private tree remains queued after concurrent removal retries.")
        else:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(retired)
    # A prior process may have died between unlink and its directory fsync.
    # Certify the absent name on every retry before forgetting the intent.
    parent = os.path.dirname(retired)
    while not os.path.isdir(parent):
        parent = os.path.dirname(parent)
    return parent


def remove(data_dir, refs, *, cascade=True, expected=None, references=False, guard=None,
           retire_readers=True, trim=False):
    """Remove publications. Bounded history replacement may keep existing reader snapshots.

    ``trim`` is a history cap's removal of metadata-only rows, such as the oldest events past
    exptree's cap, on the reply path of every op that records one. It commits as a publication
    does (NORMAL, no erasure certification), where a FULL commit and a TRUNCATE checkpoint cost
    seven fsyncs: it retires no file and nothing a person asked to erase, and a power loss that
    undoes it leaves one more row for the next trim. A trim that would retire readers or meets
    files refuses, and nothing is removed."""
    if trim and retire_readers:
        raise ValueError("a trim keeps existing reader snapshots (retire_readers=False)")
    with family.hold(data_dir, [], what="remove"):
        refs = [(_check_kind(kind), check_id(iid)) for kind, iid in refs]
        nested = database.writing_here()            # an outer batch may still roll this back
        with writing(data_dir, destructive=not trim) as db:
            if guard is not None and guard() is False:
                return []
            wanted = refs
            if expected is not None:
                wanted = [(kind, iid) for kind, iid in refs if db.execute(
                    "SELECT name FROM pubs WHERE kind=? AND iid=?", (kind, iid)).fetchone() == (expected.get((kind, iid)),)]
            selected = _selected(db, wanted, cascade, references)
            if not cascade:
                for kind, iid in selected:
                    if db.execute("SELECT 1 FROM pubs WHERE owner_kind=? AND owner_id=? LIMIT 1", (kind, iid)).fetchone():
                        raise ItemError("item_has_children", "Remove owned items together with their owner.")
            seen = None
            if selected and retire_readers:
                if not nested:
                    seen = database.retirements(db)
                database.note_retirement(db)
            queued = _delete_rows(db, data_dir, selected)
            if trim and queued:
                raise ItemError("trim_owns_files", "A trim removes metadata-only rows; these own files.")
        kinds = {kind for kind, _iid in selected}
        if seen is not None and _SEEN_RETIREMENTS.get(_abs(data_dir)) == seen:
            # the forget below takes this removal's kinds, so this process's next look must not
            # count its own retirement as another's and forget everything
            _SEEN_RETIREMENTS[_abs(data_dir)] = (seen[0], seen[1] + 1)
        if selected:
            forget_index(data_dir=data_dir, kinds=kinds)
        if not trim:
            drain_erasure(data_dir, queue_ids=queued, kinds=kinds)
        return list(selected)


def remove_kernel_items(data_dir, kernel):
    with family.hold(data_dir, [], what="remove_kernel_items"):
        return _remove_kernel_items(data_dir, kernel)


def _remove_kernel_items(data_dir, kernel):
    with reading(data_dir) as db:
        refs = list(db.execute("SELECT kind,iid FROM pubs WHERE kernel=?", (kernel,)))
    return remove(data_dir, refs, references=True)


def retire_kernels(data_dir, kernels, *, paths=(), drain=True):
    """Durably remove claims and queue every exact owned path in the same transaction."""
    kernels = sorted(set(kernels))
    with family.exclusive(data_dir, kernels, what='retire kernels'):
        with writing(data_dir, destructive=True) as db:
            refs = []
            for kernel in kernels:
                refs.extend(db.execute("SELECT kind,iid FROM pubs WHERE kernel=?", (kernel,)))
            selected = _selected(db, refs, references=True)
            queued = _delete_rows(db, data_dir, selected)
            for kernel in kernels:
                queued.append(_queue(db, data_dir, os.path.join(root(data_dir), ".stage", kernel), kernel, reusable=True))
                db.execute("DELETE FROM heads WHERE kernel=?", (kernel,))
                db.execute("DELETE FROM kernels WHERE kernel=?", (kernel,))
            targets = []
            for target in paths:
                if isinstance(target, tuple):
                    owner, target = target
                else:
                    owner = kernels[0] if len(kernels) == 1 else None
                targets.append(os.path.abspath(target))
                queued.append(_queue(db, data_dir, target, owner, reusable=True))
            # A retry must still refuse its own old leftover, even after its claim
            # and source name are gone. Unrelated queued families remain independent.
            queued.extend(row[0] for row in db.execute(
                'SELECT id FROM erase_queue WHERE kernel IN (SELECT value FROM json_each(?)) '
                'OR path IN (SELECT value FROM json_each(?))', (json.dumps(kernels), json.dumps(targets))))
        if kernels or selected:
            forget_index(data_dir=data_dir)
        if drain:
            drain_erasure(data_dir, queue_ids=[qid for qid in queued if qid is not None])
        return list(selected)


def sweep_orphans(data_dir):
    """Explicit startup maintenance; normal reads never enumerate payload directories. It takes
    restore_exclusive itself, so a direct call can never erase a live publication's .stage."""
    with family.restore_exclusive(data_dir):
        removed = []
        targets = []
        with reading(data_dir) as db:
            pending = {path for row in db.execute('SELECT path,retired FROM erase_queue') for path in row}
        for kind in sorted(KINDS):
            parent = _kind_dir(data_dir, kind)
            if not os.path.isdir(parent):
                continue
            with reading(data_dir) as db:
                live_names = {r[0] for r in db.execute("SELECT name FROM pubs WHERE kind=?", (kind,))}
            for name in os.listdir(parent):
                path = os.path.join(parent, name)
                if "@" in name and name not in live_names and path not in pending:
                    targets.append(path)
                    removed.append((kind, name.split("@", 1)[0]))
        scratch = os.path.join(root(data_dir), '.stage')
        if os.path.lexists(scratch) and scratch not in pending:
            targets.append(scratch)
        if targets:
            with writing(data_dir, destructive=True) as db:
                for path in targets:
                    _queue(db, data_dir, path, None)
        drain_erasure(data_dir, strict=False, kept=True)
        return removed


def sweep_scratch(data_dir):
    # Only called after the backend has stopped accepting writers.
    scratch = os.path.join(root(data_dir), ".stage")
    if os.path.isdir(scratch):
        shutil.rmtree(scratch)


def flush(data_dir):
    database.flush(data_dir)


def export_metadata(data_dir):
    return database.snapshot(data_dir)[0]


def metadata_stamp(data_dir):
    return database.state(data_dir)[:2]


def import_metadata(data_dir, metadata, *, payload_root=None, replace=False, initialize=False):
    """Restore JSON metadata into an empty prepared store, preserving publication URLs.

    The caller restores ordinary authored files separately. Payloads may already be at
    their destination, or are streamed from payload_root. No untrusted SQLite file is
    opened at this transport boundary. ``initialize`` explicitly creates a missing
    native authority after validating the export, including when retained payload
    directories are already laid. It never discovers or promotes old metadata.
    """
    if not isinstance(metadata, dict) or metadata.get("schema") != database.SCHEMA:
        raise ItemError("snapshot_schema", "Unknown item metadata export.")
    if not all(isinstance(metadata.get(key), list) for key in ('kernels', 'items', 'heads')):
        raise ItemError('snapshot_schema', 'An item metadata export needs kernel, item and head arrays.')
    kernels = metadata["kernels"]
    if not all(family.kernel_ok(k) for k in kernels) or len(set(kernels)) != len(kernels):
        raise ItemError("snapshot_kernel", "Invalid kernel ownership in the metadata export.")
    documents, publications = {}, {}
    for entry in metadata["items"]:
        if not isinstance(entry, dict) or not isinstance(entry.get('document'), dict):
            raise ItemError('snapshot_item', 'An exported item must have a metadata document.')
        doc, name = entry['document'], entry.get('name')
        if not isinstance(doc.get('files'), dict) or not isinstance(name, str):
            raise ItemError('snapshot_item', 'An exported item needs a publication name and file manifest.')
        for field in ('created_ns', 'published_ns'):
            if (not isinstance(doc.get(field), int) or isinstance(doc[field], bool)
                    or not -(1 << 63) <= doc[field] < (1 << 63)):
                raise ItemError('snapshot_time', 'Item timestamps must be finite integer nanoseconds.')
        if doc.get('owner') is not None and not isinstance(doc['owner'], dict):
            raise ItemError('snapshot_owner', 'An item owner must be a kind and ID object.')
        key = _check_kind(doc.get('kind')), check_id(doc.get('id'))
        if (doc.get("schema") != ITEM_SCHEMA or key in documents
                or not re.fullmatch(re.escape(key[1]) + r"@[0-9a-f]{32}", name)):
            raise ItemError("snapshot_item", "Invalid or duplicate immutable item metadata.")
        for filename, size in doc["files"].items():
            if _rel_name(filename) != filename:
                raise ItemError('snapshot_file', 'An exported payload path is not canonical.')
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ItemError("snapshot_file", "Invalid item payload size.")
        if not isinstance(doc.get("meta"), dict):
            raise ItemError("snapshot_item", "An item metadata document must be an object.")
        database.encode(doc)
        documents[key], publications[key] = doc, name
    ownership, levels = {}, {}
    def owner(key, trail=()):
        if key in ownership:
            return ownership[key]
        if key not in documents or key in trail or len(trail) >= _MAX_OWNER_DEPTH:
            raise ItemError("snapshot_owner", "An item's owner is absent or cyclic.")
        doc = documents[key]
        parent = doc.get("owner")
        if parent:
            parent_key = _check_kind(parent.get('kind')), check_id(parent.get('id'))
            kernel = owner(parent_key, trail + (key,))
            levels[key] = levels[parent_key] + 1
            if doc.get("kernel") not in (None, kernel):
                raise ItemError("snapshot_owner", "An item and its owner name different kernels.")
        else:
            kernel, levels[key] = doc.get("kernel"), 0
        if kernel not in kernels:
            raise ItemError("snapshot_owner", "An item has no claimed kernel.")
        ownership[key] = kernel
        return kernel
    for key in documents:
        owner(key)
    exported_heads = {}
    for entry in metadata["heads"]:
        if not isinstance(entry, dict):
            raise ItemError('snapshot_head', 'An exported head must be an object.')
        kernel, name, doc = entry.get('kernel'), entry.get('name'), entry.get('document')
        heads._check(kernel, name)
        if kernel not in kernels or (kernel, name) in exported_heads or not isinstance(doc, dict):
            raise ItemError("snapshot_head", "Invalid or duplicate head metadata.")
        if name == heads.LIFETIME:
            heads.lifetime(doc)
        exported_heads[kernel, name] = database.encode(doc)
    payload_root = _abs(payload_root or data_dir)
    if initialize:
        os.makedirs(data_dir, exist_ok=True)
    with family.restore_exclusive(data_dir):
        if initialize:
            _initialize_layout(data_dir, restoring=True)
        else:
            check_layout(data_dir)
        with reading(data_dir) as db:
            if db.execute("SELECT 1 FROM erase_queue LIMIT 1").fetchone():
                raise ItemError('snapshot_erasure_pending', 'Finish queued erasure before laying a restored tree.')
            if not replace and (db.execute("SELECT 1 FROM kernels LIMIT 1").fetchone() or db.execute("SELECT 1 FROM pubs LIMIT 1").fetchone()):
                raise ItemError("snapshot_not_empty", "Restore needs an empty destination store.")
            if replace:
                for key, doc in documents.items():
                    old = db.execute("SELECT document FROM pubs WHERE kind=? AND name=?", (key[0], publications[key])).fetchone()
                    if old and old[0] != database.encode(doc):
                        raise ItemError("snapshot_publication", "An immutable publication cannot change its document during restore.")
        files, directories = [], set()
        for key, doc in documents.items():
            kind, _iid = key
            for filename, size in doc["files"].items():
                relative = os.path.join("items", kind, publications[key], filename)
                target = _import_payload(data_dir, payload_root, relative, size)
                files.append(target)
                parent = os.path.dirname(target)
                while parent.startswith(_abs(data_dir) + os.sep):
                    directories.add(parent)
                    parent = os.path.dirname(parent)
        if files:
            directories.add(_abs(data_dir))
        _sync_payloads(files, directories)
        queued = []
        with writing(data_dir, destructive=replace) as db:
            if replace:
                kept = {(key[0], publications[key]) for key in documents}
                for kind, name, kernel in db.execute("SELECT kind,name,kernel FROM pubs").fetchall():
                    if (kind, name) not in kept:
                        queued.append(_queue(db, data_dir, os.path.join(_kind_dir(data_dir, kind), name), kernel))
                db.execute("DELETE FROM heads")
                db.execute("DELETE FROM pubs")
                db.execute("DELETE FROM kernels")
            db.executemany("INSERT INTO kernels(kernel) VALUES(?)", [(k,) for k in kernels])
            from . import written
            for k in kernels:           # an imported kernel is no maker's own (serve/kernel_marks.py)
                written.note(k)
            for key in sorted(documents, key=levels.get):
                doc = documents[key]
                parent = doc.get("owner") or {}
                db.execute(_INSERT_PUB, (*key, publications[key], ownership[key],
                           parent.get("kind"), parent.get("id"), doc["published_ns"], database.encode(doc), logical_size(doc)))
            db.executemany("INSERT INTO heads(kernel,name,document,generation) VALUES(?,?,?,1)", [(k, n, doc) for (k, n), doc in exported_heads.items()])
        if replace:
            drain_erasure(data_dir, queue_ids=[qid for qid in queued if qid is not None])
            forget_index(data_dir=data_dir)
        else:
            database.flush(data_dir)


def erase_workspace(data_dir, workdir=None):
    """Offline erasure adapter. The supervisor must first stop the whole process tree.

    A person can put a link where their data or work directory should be, or anywhere below it,
    so the erase never follows one. A link is removed as a link and directories are walked by
    descriptor, so the directory a link points at, such as another person's work, is untouched."""
    forget_index(data_dir=data_dir)
    try:
        for directory in dict.fromkeys(_abs(p) for p in (data_dir, workdir) if p):
            erase_tree(directory)
    finally:
        # again once the files are gone, for a memo that keeps an entry while its files are unchanged
        forget_index(data_dir=data_dir)


# O_NOFOLLOW with O_DIRECTORY opens only a real directory, so a link swapped in after a listing
# fails the open (ELOOP or ENOTDIR) and is unlinked instead of followed.
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK


def _open_dir(name, dir_fd=None):
    """The directory ``name`` (in ``dir_fd``), or None when a link or another kind of file is there.

    The person's processes run as the front's user, so they can take their own permissions away
    from a directory to keep it. The erase gives them back, never through a link."""
    for repair in (True, False):
        try:
            fd = os.open(name, _DIR_FLAGS, dir_fd=dir_fd)
        except PermissionError:
            if not repair:
                raise
            with contextlib.suppress(OSError, ValueError, NotImplementedError):
                # On a link this fails (fchmodat with AT_SYMLINK_NOFOLLOW), so the next open refuses it.
                os.chmod(name, 0o700, dir_fd=dir_fd, follow_symlinks=False)
            continue
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                return None
            raise
        try:
            mode = stat.S_IMODE(os.fstat(fd).st_mode)
            if mode & 0o700 != 0o700:
                os.fchmod(fd, mode | 0o700)   # listing and unlinking need read, write and search
        except BaseException:
            os.close(fd)
            raise
        return fd


# The walk holds two descriptors per level, the directory's and its listing's, so it never goes deeper
# than this. A person can build a tree deeper than the front's open-file limit, and holding descriptors
# for every level would make every erase of it fail.
_ERASE_DEPTH = 32

# A file system may skip a name in a listing that removes names as it goes, so a folder is listed again
# until a listing removes nothing, at most this many times; a name still left makes its rmdir fail.
_ERASE_LISTINGS = 4

# The top is listed again for what was moved up into it at most this many times, so a tree that keeps
# growing while it is erased (a process adding chains of folders to it) cannot keep the walk going for good.
# A tree deeper than about _ERASE_DEPTH times this is left in part, and the top's rmdir fails.
_ERASE_ROUNDS = 1024


class _EraseLevel:
    """One directory of erase_tree's walk: its descriptor, its name in the level above, its open listing
    (None between listings), whether this listing removed anything, how many listings it has had, and (for the
    top) whether anything was moved up into it since its listing began."""

    def __init__(self, fd, name):
        self.fd, self.name, self.listing, self.removed, self.listings = fd, name, None, False, 0
        self.moved = False


def _empty_dir(levels):
    """Empty the directory of ``levels[0]``, never following a link. Each name is removed, or its directory
    entered, as the listing reaches it, so a folder of millions of names or subfolders costs the memory of one
    listing per level, never a list of the names. A subdirectory at depth _ERASE_DEPTH (2 or more) is moved up
    into the top with a rename, which never follows a link, and the top is listed again, at most _ERASE_ROUNDS
    times; each move takes _ERASE_DEPTH - 1 levels off the tree, so the walk ends."""
    top, rounds = levels[0], 0
    while True:
        level = levels[-1]
        if level.listing is None:
            os.lseek(level.fd, 0, os.SEEK_SET)      # each listing from the first name; the listing shares the offset
            level.listing, level.removed, level.listings = os.scandir(level.fd), False, level.listings + 1
        entry = next(level.listing, None)
        if entry is None:
            level.listing.close()
            level.listing = None
            again = level.removed and level.listings < _ERASE_LISTINGS
            if level is top and top.moved and rounds < _ERASE_ROUNDS:
                again, top.moved, top.listings, rounds = True, False, 0, rounds + 1
            if again:
                continue
            if len(levels) == 1:
                return
            levels.pop()
            os.close(level.fd)
            with contextlib.suppress(FileNotFoundError):
                os.rmdir(level.name, dir_fd=levels[-1].fd)
            levels[-1].removed = True
            continue
        try:
            if not entry.is_dir(follow_symlinks=False):
                os.unlink(entry.name, dir_fd=level.fd)
                level.removed = True
                continue
        except FileNotFoundError:
            continue
        except IsADirectoryError:
            pass
        if len(levels) >= _ERASE_DEPTH:
            # Moving a directory to a new parent needs write permission on it, which its person may have
            # taken away. On a link the chmod fails, and the link moves.
            with contextlib.suppress(OSError, ValueError, NotImplementedError):
                os.chmod(entry.name, 0o700, dir_fd=level.fd, follow_symlinks=False)
            try:
                os.rename(entry.name, ".erase-" + uuid.uuid4().hex, src_dir_fd=level.fd, dst_dir_fd=top.fd)
            except FileNotFoundError:
                continue
            level.removed = top.moved = True        # what moved up is erased by the top's next listing
            continue
        try:
            child = _open_dir(entry.name, level.fd)
        except FileNotFoundError:
            continue
        if child is None:                       # a link or another kind of file swapped in after the listing
            with contextlib.suppress(FileNotFoundError):
                os.unlink(entry.name, dir_fd=level.fd)
            level.removed = True
        else:
            levels.append(_EraseLevel(child, entry.name))


def erase_tree(path):
    """Remove ``path`` and everything below it without following any link (_empty_dir).

    Only the parts above ``path``'s parent are resolved by name, and the caller owns them. A link or a
    file at ``path`` is unlinked."""
    parent, name = os.path.split(path)
    try:
        parent_fd = _open_dir(parent)
    except FileNotFoundError:
        return
    if parent_fd is None:
        raise ItemError("erase_through_link", f"{parent} is not an ordinary directory, so it was not erased")
    levels = []
    try:
        try:
            top = _open_dir(name, parent_fd)
        except FileNotFoundError:
            pass                                # nothing is there
        else:
            if top is None:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=parent_fd)
            else:
                levels.append(_EraseLevel(top, name))
                _empty_dir(levels)
                levels.pop()
                os.close(top)
                with contextlib.suppress(FileNotFoundError):
                    os.rmdir(name, dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        for level in reversed(levels):
            if level.listing is not None:
                level.listing.close()
            os.close(level.fd)
        os.close(parent_fd)


class Stage:
    """Optional payload preparation. Source paths are streamed, never read into RAM."""
    def __init__(self, data_dir, kind, iid, meta, kernel=None, owner=None, created_ns=None, role="record", *, _owning_kernel=None):
        _check_kind(kind)
        check_id(iid)
        if role not in ROLES:
            raise ItemError("bad_item_role", f"unknown role {role!r}")
        if owner is not None:
            owner = {"kind": _check_kind(owner[0]), "id": check_id(owner[1])}
        if owner is None and not kernel:
            raise ItemError("item_unowned", "An item needs a kernel or an owner.")
        if kernel and not family.kernel_ok(kernel):
            raise ItemError("bad_head", f"bad kernel name {kernel!r}")
        self.data_dir, self.kind, self.id = _abs(data_dir), kind, iid
        self.name = iid + "@" + uuid.uuid4().hex
        self.final = os.path.join(_kind_dir(data_dir, kind), self.name)
        now = time.time_ns()
        created = current_clock() if created_ns is None else created_ns
        if created is None:
            created = now
        if not isinstance(created, int) or isinstance(created, bool) or not -(1 << 63) <= created < (1 << 63):
            raise ItemError('bad_item_time', 'An item timestamp must be finite integer nanoseconds.')
        self.document = _item_document(kind, iid, copy.deepcopy(meta), kernel, owner, created, now, role)
        self.meta = self.document["meta"]
        self.doc = None
        self._pending_erasure = []
        self._prepared = False
        self._pid = os.getpid()
        self._lease = contextlib.ExitStack()
        try:
            self._lease.enter_context(family.hold(data_dir, [], what='prepare item'))
            with reading(data_dir) as db:
                # Pending run payloads know their family before their owner row exists.
                # Publication still validates the live owner and its matching family.
                owning_kernel = _owning_kernel or kernel or _owner_kernel(db, self.document)
            self.owning_kernel = owning_kernel
            self.path = os.path.join(root(data_dir), ".stage", owning_kernel, kind + "." + self.name)
            self._lease.enter_context(family.ensure(data_dir, owning_kernel, what="prepare item"))
        except BaseException:
            self._lease.close()
            raise

    def file(self, name):
        name = _rel_name(name)
        os.makedirs(self.path, mode=0o700, exist_ok=True)
        if not self._pending_erasure:
            identity = os.lstat(self.path)
            if not stat.S_ISDIR(identity.st_mode):
                raise ItemError('bad_item_file', 'An item stage must be an owned plain directory.')
            # Before exposing a writable payload file, give the native queue both
            # names this inode can have across publication's rename. The live
            # Stage's family lease excludes an eraser until commit or abandonment.
            with database.connection(self.data_dir) as db:
                if db.in_transaction:
                    raise ItemError('transaction_active', 'Prepare payload files before entering a metadata transaction.')
                with writing(self.data_dir) as db:
                    self._pending_erasure = [
                        (_queue_identity(db, target, self.owning_kernel, identity.st_dev, identity.st_ino, reusable=True),
                         target, identity.st_dev, identity.st_ino)
                        for target in (self.path, self.final)]
        _plain_parents(self.path, name, create=True)
        target = publication_file(self.path, name)
        return target

    def add(self, name, source):
        target = self.file(name)
        fd = open_nofollow(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as out:
            if isinstance(source, (bytes, bytearray, memoryview)):
                out.write(source)
            else:
                srcfd = open_nofollow(os.fspath(source), os.O_RDONLY)
                with os.fdopen(srcfd, "rb") as inp:
                    if not stat.S_ISREG(os.fstat(inp.fileno()).st_mode):
                        raise ItemError("bad_item_file", "An item source must be a regular file.")
                    shutil.copyfileobj(inp, out)

    def ref(self, name=""):
        return ref(self.kind, self.id, name) if name else ref(self.kind, self.id)

    def _prepare(self):
        if self._prepared:
            return [], []
        files, directories, manifest = [], [], {}
        if os.path.isdir(self.path):
            for parent, dirs, names in os.walk(self.path):
                directories.append(parent)
                for name in dirs + names:
                    target = os.path.join(parent, name)
                    st = os.lstat(target)
                    if not stat.S_ISDIR(st.st_mode) and not (stat.S_ISREG(st.st_mode) and st.st_nlink == 1):
                        raise ItemError("bad_item_file", "Item payloads must be plain owned files.")
                for name in names:
                    target = os.path.join(parent, name)
                    manifest[os.path.relpath(target, self.path)] = os.path.getsize(target)
                    files.append(target)
            os.makedirs(os.path.dirname(self.final), exist_ok=True)
            os.rename(self.path, self.final)
            files = [self.final + p[len(self.path):] for p in files]
            directories = [self.final + p[len(self.path):] for p in directories]
            directories.extend([os.path.dirname(self.final), root(self.data_dir), self.data_dir])
        self.document["files"] = manifest
        self._prepared = True
        return files, directories

    def _insert(self, db, *, replace=False, guard=None):
        if guard is not None:
            guard()
        kernel = _owner_kernel(db, self.document)
        if not db.execute("SELECT 1 FROM kernels WHERE kernel=?", (kernel,)).fetchone():
            raise ItemError("kernel_gone", f"kernel {kernel!r} is gone; claim a new kernel explicitly")
        old = db.execute("SELECT name FROM pubs WHERE kind=? AND iid=?", (self.kind, self.id)).fetchone()
        if old and not replace:
            raise ItemExists(self.kind, self.id)
        queued = []
        if old:
            queued = _delete_rows(db, self.data_dir, _selected(db, [(self.kind, self.id)]))
            _owner_kernel(db, self.document)
        if self.kind == "compare":
            for reference in self.meta.get("refs", ()):
                if not db.execute("SELECT 1 FROM pubs WHERE kind=? AND iid=?",
                                  (reference["kind"], reference["id"])).fetchone():
                    raise ItemError("input_gone", "A comparison input is gone.")
        encoded = database.encode(self.document)
        owner = self.document["owner"] or {}
        from . import written
        written.note(kernel, kind=self.kind)
        db.execute(_INSERT_PUB, (self.kind, self.id, self.name, kernel,
                   owner.get("kind"), owner.get("id"), self.document["published_ns"], encoded,
                   logical_size(self.document)))
        if self._pending_erasure:
            db.executemany('DELETE FROM erase_queue WHERE id=? AND path=? AND device=? AND inode=?',
                           self._pending_erasure)
        return queued, bool(old)

    def publish(self, replace=False, guard=None):
        if self._pid != os.getpid():
            raise ItemError("forked_stage", "An inherited item stage belongs to its parent process.")
        files, directories = self._prepare()
        _sync_payloads(files, directories, ordered=False)      # the row below is what names them
        from .. import operation_budget
        operation_budget.left()
        with writing(self.data_dir, destructive=replace) as db:
            queued, replaced = self._insert(db, replace=replace, guard=guard)
        self.doc = copy.deepcopy(self.document)
        if replaced:
            forget_index(data_dir=self.data_dir)
            drain_erasure(self.data_dir, queue_ids=queued)
        return copy.deepcopy(self.doc)

    def close(self):
        if self._pid != os.getpid():
            return
        if os.path.isdir(self.path):
            shutil.rmtree(self.path)
        # Once a row is committed only its erasure queue may remove this nonce.
        if self.doc is None and os.path.isdir(self.final):
            # A commit can succeed just before an exception reaches its caller.
            # Only an actually unreferenced nonce is safe to discard here.
            with database.connection(self.data_dir) as db:
                committed = db.execute("SELECT 1 FROM pubs WHERE kind=? AND name=?", (self.kind, self.name)).fetchone()
            if not committed:
                shutil.rmtree(self.final)
        if self._lease is not None:
            self._lease.__exit__(None, None, None)
            self._lease = None


def _sync_payloads(files, directories, *, ordered=True):
    """Flush ``files`` and ``directories``: one bounded parallel file wave, then children before
    their directory parents. ``ordered=False`` flushes them all in one wave, for payloads that
    nothing names until a row commits after this returns: until then a crash leaves at most an
    orphan that startup maintenance sweeps, so the order between them protects nothing."""
    if not files and not directories:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=_ITEM_WORKERS, thread_name_prefix="item-fsync") as pool:
        if not ordered:
            list(pool.map(_sync, [*files, *sorted(set(directories))]))
            return
        list(pool.map(_sync, files))
        by_depth = {}
        for directory in set(directories):
            by_depth.setdefault(directory.count(os.sep), []).append(directory)
        for depth in sorted(by_depth, reverse=True):
            list(pool.map(_sync, by_depth[depth]))


sync_files = _sync_payloads


@contextlib.contextmanager
def stage(data_dir, kind, iid, meta, *, kernel=None, owner=None, created_ns=None,
          replace=False, role="record", guard=None):
    _writable(data_dir)
    check_layout(data_dir)
    st = Stage(data_dir, kind, iid, meta, kernel, owner, created_ns, role)
    try:
        yield st
        st.publish(replace=replace, guard=guard)
    finally:
        st.close()


def publish(data_dir, kind, iid, meta, files=None, *, kernel=None, owner=None,
            created_ns=None, replace=False, role="record"):
    with stage(data_dir, kind, iid, meta, kernel=kernel, owner=owner, created_ns=created_ns,
               replace=replace, role=role) as st:
        for filename, source in (files or {}).items():
            st.add(filename, source)
    return st.doc


def publish_many(data_dir, records, *, head_documents=None):
    """Prepare all payloads, flush once, then atomically insert owner-first rows, together with
    ``head_documents`` (``heads.write``'s map) when given."""
    stages, ownership = [], {}
    try:
        for record in records:
            owner = record.get("owner")
            owning_kernel = ownership.get(tuple(owner)) if owner else record.get("kernel")
            st = Stage(data_dir, record["kind"], record["id"], record.get("meta", {}),
                       record.get("kernel"), owner, record.get("created_ns"), record.get("role", "record"),
                       _owning_kernel=owning_kernel)
            ownership[st.kind, st.id] = st.owning_kernel
            stages.append(st)
            for filename, source in (record.get("files") or {}).items():
                st.add(filename, source)
        files, directories = [], []
        for st in stages:
            f, d = st._prepare()
            files.extend(f)
            directories.extend(d)
        _sync_payloads(files, directories, ordered=False)      # the rows below are what name them
        from .. import operation_budget
        operation_budget.left()
        with writing(data_dir, destructive=not all((head_documents or {}).values())) as db:
            for st in stages:
                st._insert(db)
            if head_documents:
                heads.write(db, head_documents)
        for st in stages:
            st.doc = copy.deepcopy(st.document)
        return [(st.kind, st.id) for st in stages]
    finally:
        for st in stages:
            st.close()


def _decoded_sha256(path):
    h = hashlib.sha256()
    with os.fdopen(open_nofollow(path, os.O_RDONLY), "rb") as raw:
        stream = payload_stream(raw)
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _family_free(data_dir, kernel):
    """Refuse kernel_busy at once while any request holds ``kernel``'s family."""
    with family.exclusive(data_dir, [kernel], what="re-encode a payload", wait_s=0):
        pass


def reencode(data_dir, kind, iid, gzip_files):
    """Store item ``kind/iid``'s files named in ``gzip_files`` gzip-encoded, in a new publication
    whose decoded bytes are the old one's.

    The new publication is written beside the old one with no family lock held, so a long encode
    holds up no request: the files to encode, copies (never links) of the others, every encoded file
    checked to decode to the bytes it was read from, and all of it durable. The kernel's family is
    then taken exclusively, without waiting, only for one FULL transaction that checks the row
    still names the publication encoded and swaps its publication name, files' sizes and byte
    charge. Its id, owner, times, meta and owned children stay, which a replacing publish would
    not keep. The old publication stays readable for anyone who resolved it a moment earlier: the
    same transaction queues it under the kernel as kept (_KEPT), which the serve's drains leave,
    the item's removal (a kernel delete, retention) erases with the item, and startup erases.
    An empty file, or one that decodes past DECODED_MAX, is never encoded, and a file whose size is
    not the one its row records refuses ``reencode_mismatch``.

    -> True when it swapped, False when the item is gone, has none of those files left to encode,
    or changed meanwhile. A family in use refuses ``kernel_busy``, before the encode and again at
    the swap, and a failed check refuses ``reencode_mismatch``; neither leaves anything behind.
    """
    with family.hold(data_dir, [], what="re-encode a payload"):
        with reading(data_dir) as db:
            row = db.execute("SELECT name,kernel,document FROM pubs WHERE kind=? AND iid=?",
                             (_check_kind(kind), check_id(iid))).fetchone()
        if row is None:
            return False
        old_name, kernel, document = row[0], row[1], json.loads(row[2])
        old = os.path.join(_kind_dir(data_dir, kind), old_name)
        # an empty file stays as it is, so a reader's check for an empty file still finds it, and
        # one past DECODED_MAX too, because every reader would refuse it encoded
        wanted = {f for f, size in document["files"].items()
                  if f in gzip_files and 0 < size <= DECODED_MAX and not payload_gzipped(publication_file(old, f))}
        if not wanted:
            return False
        _family_free(data_dir, kernel)          # a busy family costs no encode
        name = iid + "@" + uuid.uuid4().hex
        # under .stage, which startup sweeps, and never a kernel's own stage, which a delete erases
        scratch = os.path.join(root(data_dir), ".stage", ".reencode", kind + "." + name)
        final = os.path.join(_kind_dir(data_dir, kind), name)
        swapped = False
        try:
            os.makedirs(scratch, mode=0o700)
            read = {}
            for filename in document["files"]:
                _plain_parents(scratch, filename, create=True)
                target = publication_file(scratch, filename)
                with os.fdopen(open_nofollow(publication_file(old, filename), os.O_RDONLY), "rb") as inp:
                    if os.fstat(inp.fileno()).st_size != document["files"][filename]:
                        # damage stays where versions._whole and a reader can see it
                        raise ItemError("reencode_mismatch", f"item {kind}/{iid}'s {filename} is not the size "
                                        "its row records, so it stays as it was")
                    if filename not in wanted:
                        # a new file, never one already there, under the payload's own name (which
                        # rsi_core.io's temp-name rule could refuse); the wave below flushes them all
                        with os.fdopen(open_nofollow(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
                            shutil.copyfileobj(inp, out, 1 << 20)
                        continue
                    h = hashlib.sha256()
                    with gzip_writer(target) as out:
                        for block in iter(lambda: inp.read(1 << 20), b""):
                            h.update(block)
                            out.write(block)
                    read[filename] = h.hexdigest()
            for filename, sha in read.items():
                try:
                    same = _decoded_sha256(publication_file(scratch, filename)) == sha
                except (EOFError, zlib.error, gzip.BadGzipFile):
                    same = False
                if not same:
                    raise ItemError("reencode_mismatch", f"item {kind}/{iid} did not decode to its own bytes, so it stays as it was")
            files, directories, manifest = [], [], {}
            for parent, _dirs, names in os.walk(scratch):
                directories.append(final + parent[len(scratch):])
                for entry in names:
                    target = os.path.join(parent, entry)
                    manifest[os.path.relpath(target, scratch)] = os.path.getsize(target)
                    files.append(final + target[len(scratch):])
            os.rename(scratch, final)
            _sync_payloads(files, directories + [os.path.dirname(final), root(data_dir), _abs(data_dir)])
            moved = dict(document, files=manifest)
            with family.exclusive(data_dir, [kernel], what="re-encode a payload", wait_s=0):
                with writing(data_dir, destructive=True) as db:
                    if db.execute("SELECT name FROM pubs WHERE kind=? AND iid=?", (kind, iid)).fetchone() != (old_name,):
                        return False
                    db.execute("UPDATE pubs SET name=?,document=?,byte_size=? WHERE kind=? AND iid=?",
                               (name, database.encode(moved), logical_size(moved), kind, iid))
                    _queue(db, data_dir, old, kernel, reusable=_KEPT)
            swapped = True
            return True
        finally:
            if not swapped:
                shutil.rmtree(scratch, ignore_errors=True)
                if os.path.isdir(final):
                    # only a publication no row names, as Stage.close: a commit can land just
                    # before an exception reaches here
                    with database.connection(data_dir) as db:
                        named = db.execute("SELECT 1 FROM pubs WHERE kind=? AND name=?", (kind, name)).fetchone()
                    if not named:
                        shutil.rmtree(final)


def rewrite(data_dir, kind, iid, name, meta, *, drop=(), add=None, guard=None):
    """Give item ``kind/iid``, read as publication ``name``, a new publication: its files but those ``drop`` names,
    the files ``add`` maps a name to the bytes of, and ``meta``. Its id,
    owner, times and owned children stay, which a replacing publish would not keep: version retention keeps an old
    version slim this way, and a build of its bytes makes it whole again (versions.py). The new publication is
    staged and made durable as a publish's is, then one transaction checks that the row still names ``name`` and
    that ``guard()``, when given, still holds, and swaps the publication name, document and byte charge. The old
    publication stays readable for anyone who resolved it a moment earlier, as a re-encode's does (_KEPT: startup
    and the item's removal erase it), and so do the ones earlier rewrites kept. The caller holds the item's
    kernel family.

    -> True when it swapped, False when the item is gone, no longer publication ``name``, or ``guard()`` failed."""
    add = add or {}
    with family.hold(data_dir, [], what="rewrite an item"):
        found = _row(data_dir, kind, iid)
        if found is None or found[0] != name:
            return False
        document = json.loads(found[1])
        owner = document.get("owner")
        st = Stage(data_dir, kind, iid, meta, document.get("kernel"), (owner["kind"], owner["id"]) if owner else None,
                   document["created_ns"], document.get("role", "record"))
        old = os.path.join(_kind_dir(data_dir, kind), name)
        try:
            for filename in document["files"]:
                if filename not in drop and filename not in add:
                    st.add(filename, publication_file(old, filename))
            for filename, data in add.items():
                st.add(filename, data)
            files, directories = st._prepare()
            _sync_payloads(files, directories, ordered=False)      # the row below is what names them
            moved = dict(document, files=st.document["files"], meta=st.meta)
            with writing(data_dir, destructive=True) as db:
                row = db.execute("SELECT name,kernel FROM pubs WHERE kind=? AND iid=?", (kind, iid)).fetchone()
                if row is None or row[0] != name or (guard is not None and not guard()):
                    return False
                _queue(db, data_dir, old, row[1], reusable=_KEPT)
                from . import written
                written.note(row[1], kind=kind)
                db.execute("UPDATE pubs SET name=?,document=?,byte_size=? WHERE kind=? AND iid=?",
                           (st.name, database.encode(moved), logical_size(moved), kind, iid))
                if st._pending_erasure:
                    db.executemany('DELETE FROM erase_queue WHERE id=? AND path=? AND device=? AND inode=?',
                                   st._pending_erasure)
            st.doc = copy.deepcopy(moved)
        finally:
            st.close()
        forget_index(data_dir=data_dir, kinds={kind})
    return True


_ON_FORGET_SCOPE = []


def on_forget_scope(fn):
    if fn not in _ON_FORGET_SCOPE:
        _ON_FORGET_SCOPE.append(fn)
    return fn


# the kinds of item the forget now running follows the removal of, or None when it is not one
_FORGETTING = contextvars.ContextVar("items_forgetting", default=None)


def forget_index(*, data_dir=None, kinds=None):
    """Tell every memo that the store changed. ``kinds``: the kinds of item a removal took, for a
    memo that no such item can have fed to keep its answers (:func:`forgetting_only`)."""
    data_dir = _abs(data_dir) if data_dir is not None else None
    token = _FORGETTING.set(frozenset(kinds) if kinds is not None else None)
    try:
        for fn in list(_ON_FORGET_SCOPE):
            fn(data_dir)
    finally:
        _FORGETTING.reset(token)


# data dir -> (store incarnation, retirement generation) when this process last looked
_SEEN_RETIREMENTS = {}


def forget_retirements(data_dir):
    """Run the forget hooks when the store retired data since this process last looked: a kernel's
    delete or a removal a person asked for (database.note_retirement), never a routine prune such
    as a run's older .h5. A removal's hooks run only in the process that removed, so the serve looks
    on its maintenance tick and a lane worker before each operation. A process's first look
    forgets when the store ever retired anything, because what it holds, a warm parent's memos
    too, may predate that."""
    receipt, root = tuple(database.retirement_state(data_dir)), _abs(data_dir)
    before = _SEEN_RETIREMENTS.get(root)
    _SEEN_RETIREMENTS[root] = receipt
    if before != receipt and (before is not None or receipt[1]):
        forget_index(data_dir=data_dir)


def forgetting_only(kinds) -> bool:
    """Whether the forget now running follows a removal of items of these kinds alone."""
    got = _FORGETTING.get()
    return got is not None and got <= frozenset(kinds)


from . import family, heads, written
