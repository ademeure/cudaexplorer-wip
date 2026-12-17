"""The store, behind each process's RAM memo: one SQLite file of answer rows and a meta table, and in
the shared store whole listings as compressed files beside it, under one cap."""
from __future__ import annotations

import atexit
import collections
import contextlib
import hashlib
import os
import pathlib
import stat
import sys
import threading
import time
import zlib

from rsi_core import forksafe
from rsi_core import proc as _proc
from rsi_core import serve_mode
from rsi_core.io import LockBusy, atomic_write_bytes, locked, sweep_temps, unwatched

from . import admission, daemon, nvbinary


# ---- module settings (KernelScope raises the memo at startup; tests shrink them) --------------

MEMO_MAX = 100 << 20            # process memo of whole outputs, least recently used out


MEMO_OBJECT_MAX = 64 << 20      # larger outputs are never memoized


_lock = threading.RLock()


# The store's connection and every read or write through it. _lock is never held while this is
# taken, so a memo hit or a waiter's deadline (both under _lock) never waits behind store I/O. That
# matters because the first open of a fresh store took seconds on a loaded disk, and a write may
# wait up to its 30 s busy timeout for another process. This lock may take _lock briefly, never the
# other way round.
_store_lock = threading.RLock()


# The optional reads' own read-only connection (_peek), its store key and the thread using it. It
# never takes _store_lock, so nothing a store holder waits on delays it; a holder of _store_lock
# may take it, never the other way round. It is open only while db_state holds the same store
# open: closing that connection closes this one under the lock first (_close_store), and so does
# every fork.
# Re-entrant, so a signal handler that forks or parks inside its own thread's _peek takes it again
# rather than waiting on itself, and leaves that thread's reader to it.
_read_lock = threading.RLock()


_reader = {"conn": None, "key": None, "holder": None, "gen": None}


# One number per open of this process's store connection, counted on each open and close (under
# _store_lock): the optional reads' connection is good only for the open it was made under, since a
# store parked and opened again at the same path may be another database.
_store_gen = [0]


# listing key -> text, least recently used first, at most MEMO_MAX bytes of it (_remember): in a guest build's worker
# an entry goes once unused for serve_mode.LAST_USE_S (serve_mode.sweep)
_memo: collections.OrderedDict = serve_mode.LastUse(lock=lambda: _lock)


_inflight: dict = {}            # listing key -> Event: a second asker waits, never re-spawns


db_state = {"conn": None, "key": None, "flat": False}      # flat: listing files on (_with_index)


_owned_db_key = None


_owned_cap = 0                  # that store's cap, as its owner's _conn() last read it (_write's settle)


_local_store_refs = {}


# skipped: entries a put kept out of the shared store while it measured over its ceiling (_CEILING)
_counts = {"hit": 0, "miss": 0, "put": 0, "evicted": 0, "skipped": 0}


_since = {"events": 0, "puts": 49, "bytes": 0}   # a process's first put checks the size


_pass_children = {}             # store path -> the Popen of the pass this process started for it (_start_pass)


def _before_fork() -> None:
    # Keep another thread from reopening an owned database between parking it and the fork, and
    # wait for another thread's optional read to leave SQLite: a child forked while one is inside a
    # statement inherits SQLite's mutex held and hangs in its own _open (2 hangs in
    # 41,728 forks). A signal handler inside its own thread's _peek takes the lock again
    # (it is re-entrant) and leaves that reader to the child to drop (_after_fork). The park comes
    # first, so the main connection's last close, which checkpoints the WAL on a Python that cannot
    # keep the log (_connection_pragmas), runs before the wait for _read_lock and no optional read
    # waits behind it.
    _store_lock.acquire()
    if _owned_db_key is not None and db_state["key"] == _owned_db_key:
        park_store()
    _read_lock.acquire()
    _close_own_reader()


def _after_parent_fork() -> None:
    _read_lock.release()
    _store_lock.release()


def _after_fork() -> None:
    global _lock, _store_lock, _read_lock, _owned_db_key
    _lock = threading.RLock()
    _store_lock = threading.RLock()
    _read_lock = threading.RLock()
    for fd in list(admission._held):          # another thread's slot: the parent releases it, not the child
        with contextlib.suppress(OSError):
            os.close(fd)
    admission._held.clear()
    for conn in (db_state["conn"], _reader["conn"]):
        if conn is not None:        # closing a connection a fork inherited is unsafe: drop it
            forksafe.abandon(conn)
    db_state.update(conn=None, key=None)
    _reader.update(conn=None, key=None, holder=None)
    _owned_db_key = None
    _pass_children.clear()                    # the parent's passes are not this child's to wait on
    _local_store_refs.clear()
    _inflight.clear()
    for k in _counts:
        _counts[k] = 0
    _since.update(events=0, puts=49, bytes=0)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_after_parent_fork,
                        after_in_child=_after_fork)


# ---- the store: one SQLite file, answer rows and a meta table ----------------------------------

_SCHEMA = "nvdisasm-door-1"


_TOUCH_AFTER_S = 3600


# A put's cadence point for upkeep (_kept): every 50 puts or 64 MB, and a process's first put. A shared
# store with more free pages than _PRUNE_BYTES gives them back in a pass even within its cap.
_PRUNE_EVERY, _PRUNE_BYTES = 50, 64 << 20


# The shared store holds its cap by a pass (_pass) in a process of its own, which a put starts
# (_start_pass), never by a put or an exit. A pass deletes at most _PASS_BATCH entries in one
# transaction and gives back at most _VACUUM_PAGES free pages of each file in one step, so each step
# holds the write lock briefly. On the test box a cold row delete cost about 6 ms and a vacuumed page
# about 9 ms, nearly all of it one read from the disk, so an eviction step reads what it will delete
# before it takes the lock (_warm) and a vacuum step, whose reads cannot be made ahead, is small. With
# those reads under the lock and 64 pages a step, 240 puts beside a pass on a busy box waited 91 s in
# all and 5 s at the 99th percentile (ln9). A pass ends after _PASS_BUSY_TRIES steps in a
# row that found the store busy.
_PASS_BATCH, _VACUUM_PAGES, _PASS_BUSY_TRIES = 100, 8, 30


# While the shared store measures over this share of its cap, a put stores nothing and counts its
# entries as skipped, so the cap holds even while a pass lags or has died.
_CEILING = 1.05


# The program a put's pass runs in: it imports this package from the folder it is given and runs the
# CLI's `prune --pass` on the store it is given, the one the put wrote.
_PASS_PROGRAM = ("import os, sys; sys.path.insert(0, sys.argv[1]); "
                 "os.environ['NVDISASM_CACHE_DB'] = sys.argv[2]; "
                 "from rsi_core.nvdisasm.parse import _main; sys.exit(_main(['prune', '--pass']))")


# A serve owner (serve_mode.local_memo_owner) keeps its kernel's listings in a store of its own
# directory, which goes when the kernel is deleted. Its cap is the smaller of this and half the
# owner's byte budget, its log included. A put that would pass it, or a prune that finds it passed,
# first truncates the log, and only if that is not enough deletes the oldest rows down to
# _TREE_LOW_WATER of the cap (_tree_fit).
_TREE_STORE_MAX = 256 << 20


_TREE_LOW_WATER = 0.75


# a smaller room keeps no owner store at all
_TREE_STORE_MIN = 4 << 20


def _tree_store() -> str | None:
    """The owner's store, when a serve owner with a directory holds this call and the request keeps
    something."""
    owner = serve_mode.local_memo_owner()
    if owner is None:
        return None
    directory, _budget = owner
    if directory is None or _tree_cap() < _TREE_STORE_MIN or serve_mode.keep_nothing():
        return None
    path = os.path.join(directory, "nvdisasm", "nvdisasm.sqlite")
    if any(os.path.realpath(path + suffix) != path + suffix
           for suffix in ("", ".lock", "-wal", "-shm")):
        return None
    return path


def _tree_cap() -> int:
    owner = serve_mode.local_memo_owner()
    return min(_TREE_STORE_MAX, owner[1] // 2) if owner is not None else 0


def session_tree_store() -> str | None:
    """The path of the store that one owner keeps its listings in, or None when this process keeps
    them in the shared store or nowhere. The owner is a serve's kernel (serve_mode.local_memo_owner),
    whose delete removes the store. So a pass run only to fill the store for later must run in the
    op itself, never in a thread that outlives it: a delete it outlived finds the store made
    again."""
    return _tree_store()


def db_path() -> str:
    tree = _tree_store()
    if tree:
        return tree
    env = os.environ.get("NVDISASM_CACHE_DB")
    if env:
        return os.path.expanduser(env)
    root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(root, "cudaexplorer", "nvdisasm.sqlite")


def cache_on() -> bool:
    """Whether a call may read and fill the store and this process's memo. Never for a request
    that keeps nothing (serve_mode.keep_nothing), because its listing is a user's code. A serve
    owner's own store (db_path) holds only that kernel's listings, so NVDISASM_CACHE, which governs
    the shared store, does not govern it."""
    if _tree_store() is not None:
        return True
    if serve_mode.owned_memos():
        return False                     # a disabled private memo never falls back to the shared store
    return (os.environ.get("NVDISASM_CACHE", "1").strip().lower() not in nvbinary._OFF
            and not serve_mode.keep_nothing())


def _ram_only() -> bool:
    """Whether a call that may not use the store (cache_on false) may still use this process's RAM
    memo: a person-tier guest's request (serve_mode.memo_in_ram), with NVDISASM_CACHE on and no
    serve owner's store or private memo in the way, or a visitor's compile-only build in a guest build's
    worker (serve_mode.guest_worker), whose memo serves only such builds and drops what none used for
    serve_mode.LAST_USE_S. Its listings live in RAM only, up to MEMO_MAX, and never reach the store."""
    return (serve_mode.keep_nothing() and serve_mode.memo_in_ram()
            and os.environ.get("NVDISASM_CACHE", "1").strip().lower() not in nvbinary._OFF
            and (not serve_mode.owned_memos() or serve_mode.guest_worker()))


def keeps_listings() -> bool:
    """Whether a disasm() call made here now keeps its listing for a later call on the same input: the
    store and this process's memo (cache_on), or, in a guest build's worker, the RAM memo alone (_ram_only).
    A caller that runs a pass early, only so that the same call later is answered from it (or waits on it
    while it runs), asks this first: without them, the early pass is wasted work."""
    return cache_on() or (serve_mode.guest_worker() and _ram_only())


def _max_bytes() -> int | None:
    """$NVDISASM_CACHE_MAX_GB in bytes (default 8); None for 0/off or no finite cap. A serve owner's
    store has its own cap (_tree_cap) whatever the setting, because it shares the owner's budget."""
    if _tree_store() is not None:
        return _tree_cap()
    raw = os.environ.get("NVDISASM_CACHE_MAX_GB", "8").strip().lower()
    if raw in nvbinary._OFF + ("", "inf", "infinity"):
        return None
    try:
        gb = float(raw)
    except ValueError:
        gb = 8.0
    if gb != gb or gb <= 0:
        gb = 8.0
    return None if gb == float("inf") or gb > 1e9 else int(gb * (1 << 30))


def _open(p: str, keep_log: bool):
    """The store at ``p``, made when it is missing or another tool's, and whether listing files are on
    (_with_index). keep_log: a serve owner's store, whose close leaves its log (_connection_pragmas)."""
    import sqlite3
    with locked(p):                                   # one opener decides what the file is
        if os.path.exists(p) and os.path.getsize(p) > 0:
            # The connection that reads what the file is stays open as the store, so a file another
            # process removes or replaces after this read cannot be taken for ours.
            db = sqlite3.connect(p, timeout=30, check_same_thread=False, isolation_level=None)
            try:
                ours = (db.execute("SELECT v FROM meta WHERE k='schema'").fetchone() == (_SCHEMA,)
                        and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND "
                                       "name='nvd'").fetchone() is not None)
            except sqlite3.DatabaseError as e:     # no meta table, or not SQLite at all
                if not ("no such" in str(e) or "not a database" in str(e)):
                    db.close()
                    raise                          # a transient failure is no verdict on the file
                ours = False
            if ours:                               # a reopen writes nothing, so no writer delays it
                _connection_pragmas(db, keep_log)
                return db, not keep_log and _with_index(db, p)
            db.close()
            for suffix in ("", "-wal", "-shm"):    # another tool's file: set it aside once
                with contextlib.suppress(FileNotFoundError):
                    os.replace(p + suffix, p + ".pre-door" + suffix)
        db = sqlite3.connect(p, timeout=30, check_same_thread=False, isolation_level=None)
        db.execute("PRAGMA auto_vacuum=INCREMENTAL")   # before the first table: it can shrink
        _connection_pragmas(db, keep_log)
        db.execute("CREATE TABLE IF NOT EXISTS nvd (key BLOB PRIMARY KEY, val BLOB, "
                   "ts INTEGER NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v)")
        db.execute("INSERT OR IGNORE INTO meta (k, v) VALUES ('schema', ?)", (_SCHEMA,))
        return db, not keep_log and _with_index(db, p)


def _connection_pragmas(db, keep_log: bool) -> None:
    """WAL with NORMAL commits. A serve owner's store (keep_log) also closes without folding its
    write-ahead log into the pages (SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, as the item store's
    connections do), so its close leaves the log and its index for the next open. That store closes
    when the last scope that holds it ends (_park_local_store), which is each op's end unless a
    helper the op carried still holds it, and before every fork (_before_fork). A last close that
    folds the log in fsyncs the log and the database and then deletes both files, and the next
    write's new log fsyncs its header and its directory. On the build box's spinning RAID 0 a warm Inline SASS
    apply's first store write took 22-120 ms, and a probe of the same pattern took 41-358
    ms for the first commit and 80-198 ms for the close, which runs before the op's reply.
    The log still folds in at SQLite's auto checkpoint and where upkeep truncates it
    (_write, _tree_fit, _shrink, _pass). A close that checkpoints nothing also deletes no log or index by
    path, so a stale connection's close cannot remove a newer store's files. Since an
    owner's store is parked before every fork, no child inherits its connection or -shm mapping,
    and a child that uses one binds an owner scope of its own and opens its own connection
    (serve/workflow_workers.py). The shared store keeps the folding close, because _before_fork
    does not park it, and forked children that used a store whose -shm outlived its last close died
    with SIGBUS (see
    test_a_park_closes_the_reader_before_the_store_so_its_shm_goes). Python before 3.12 cannot set
    the flag, so there an owner's store folds its log in at the close as before."""
    if keep_log:
        import sqlite3
        flag = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
        if flag is not None:
            db.setconfig(flag, True)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute(f"PRAGMA journal_size_limit={64 << 20}")


def _store_key() -> tuple:
    """(pid, path, whether a serve owner's): two stores at one path never share a connection."""
    return os.getpid(), db_path(), serve_mode.local_memo_owner() is not None


def _conn():
    """This process's connection to the current $NVDISASM_CACHE_DB (call under _store_lock)."""
    global _owned_db_key, _owned_cap
    owner = serve_mode.local_memo_owner()
    if owner is not None:
        if _tree_store() is None:
            raise OSError("a serve disassembly memo has no persistent kernel owner")
        if serve_mode.local_memo_cleanup(_park_local_store):
            path = os.path.join(owner[0], "nvdisasm", "nvdisasm.sqlite")
            _local_store_refs[path] = _local_store_refs.get(path, 0) + 1
    key = _store_key()
    if db_state["key"] != key:
        if db_state["conn"] is not None and db_state["key"][0] == key[0]:
            _flush_counts()
            _close_store()
        conn, flat = _open(key[1], keep_log=key[2])
        db_state.update(conn=conn, key=key, flat=flat)
        _store_gen[0] += 1
    _owned_db_key, _owned_cap = (key, _tree_cap()) if owner is not None else (None, 0)
    return db_state["conn"]


def _close_store() -> None:
    """Close this process's store connection, and the optional reads' one with it (call under
    _store_lock). The store is marked closed first, so no optional read opens its connection
    again (_peek reads only a store db_state holds open). The reader closes under _read_lock, which
    waits for another thread's read to leave: the main connection must close last, since the last
    close of a store that folds its log in (the shared store, _connection_pragmas) removes its -shm
    mapping, and a reader left to close after it kept that file, which forked children then crashed
    on with SIGBUS 40 to 70 times as often with a fix that only tried the
    lock. So a signal handler that forks on a reading
    thread while another thread parks still meets that park's wait (a known lock inversion).
    A reader this thread's own _peek is using, which a signal handler finds, is left to that read
    and belongs to an open that is gone (_store_gen), so no later read uses it. The main connection
    closes last, outside _read_lock, since the last close of a store that folds its log in at a
    close (the shared store, _connection_pragmas) checkpoints the WAL and an optional read must not
    wait for that (25 ms with a 64 MiB WAL)."""
    conn = db_state["conn"]
    db_state.update(conn=None, key=None)
    _store_gen[0] += 1
    with _read_lock:
        _close_own_reader()
    conn.close()


def _close_own_reader() -> None:
    """Close the optional reads' connection (call under _read_lock) unless this thread's own _peek
    is using it, which a signal handler that forks or parks inside it would find."""
    if _reader["holder"] != threading.get_ident():
        _close_reader()


def _close_reader() -> None:
    """Close the optional reads' connection (call under _read_lock)."""
    import sqlite3
    if _reader["conn"] is not None:
        with contextlib.suppress(sqlite3.Error):
            _reader["conn"].close()
    _reader.update(conn=None, key=None)


def _park_local_store(owner) -> None:
    if owner is None or owner[0] is None:
        return
    expected = os.path.join(owner[0], "nvdisasm", "nvdisasm.sqlite")
    with _store_lock:
        remaining = _local_store_refs.get(expected, 1) - 1
        if remaining:
            _local_store_refs[expected] = remaining
            return
        _local_store_refs.pop(expected, None)
        key = db_state["key"]
        if key is not None and key == _owned_db_key and key[1] == expected:
            _flush_counts()
            park_store()


@contextlib.contextmanager
def _short_wait(db):
    """Upkeep waits at most 250 ms for another process's write lock, then gives up."""
    db.execute("PRAGMA busy_timeout=250")
    try:
        yield
    finally:
        db.execute("PRAGMA busy_timeout=30000")


@contextlib.contextmanager
def _transaction(db):
    """One write transaction (BEGIN IMMEDIATE locks every attached file), rolled back if it raises."""
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise


def _write(db, sql, rows) -> None:
    """One write transaction. A serve owner's store counts its log in its cap (_tree_used), and a write
    can take it past: _tree_room counts a put's rows twice but not their frame and page overhead, and a
    read's refresh of aged rows and a counter flush have no room check. So a write that leaves the store
    past its cap (_owned_cap, the store's own, whichever thread writes) truncates the log; below the cap
    the log stays, so most writes skip the checkpoint. A checkpoint that a reader blocks leaves the log
    until the next write, and rows under about 70 bytes can take the pages alone past the cap (they
    cost more in cells and index than _tree_room reserves), both as on main. The settle is upkeep after
    the commit, so its failure never fails the write."""
    import sqlite3
    db.execute("BEGIN IMMEDIATE")
    try:
        db.executemany(sql, rows)
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    if db is db_state["conn"] and db_state["key"] == _owned_db_key:
        with contextlib.suppress(sqlite3.Error):
            if _tree_used(db) > _owned_cap:
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()


def _get(keys: list, count: bool = True, stamp: bool = True) -> dict:
    """{key: val} for the stored keys; rows older than an hour move to the young end unless ``stamp``
    is false. A store that will not open or read answers nothing: it is a cache, never a reason a call fails.
    count=False leaves stats() to the caller (stored() counts only the hits it answers)."""
    import sqlite3
    found, old, now = {}, [], int(time.time())
    try:
        with admission._timed("nvdisasm:store_read"), _store_lock:
            db = _conn()
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                for k, v, ts in db.execute("SELECT key, val, ts FROM nvd WHERE key IN (%s)"
                                           % ",".join("?" * len(part)), part):
                    found[k] = v
                    if stamp and now - ts > _TOUCH_AFTER_S and (v is None or len(v) <= 1 << 20):
                        old.append(k)
            if old:
                with contextlib.suppress(sqlite3.Error), _short_wait(db):
                    _write(db, "UPDATE nvd SET ts=?, rowid=(SELECT MAX(rowid) + 1 FROM nvd) "
                               "WHERE key=? AND ts<=?",
                           [(now, k, now - _TOUCH_AFTER_S) for k in old])
    except (OSError, sqlite3.Error):
        return _UNREAD
    if count:
        _count("hit", len(found))
        _count("miss", len(keys) - len(found))
    return found


_UNREAD: dict = {}      # _get's answer when the store did not open or read; never written, compared with `is`


def _peek(keys: list) -> dict:
    """{key: val} for the stored keys, for an optional read: one whose caller runs its own pass on
    a miss. It writes nothing, counts nothing and waits for nothing. It never takes _store_lock,
    and it reads through a read-only connection of its own whose busy timeout is 0, so another
    thread's open, write or upkeep of the store and another process's lock cost it nothing: it
    reads past them, or answers nothing when SQLite would make it wait. (a
    gate waited 290 to 830 ms there before it ran the pass main ran at once.) It reads only the
    store this process holds open now (db_state), never opening or switching one, since opening
    one writes its schema row, and _close_store closes this connection with that one. Its span,
    like _get's, includes the wait for its lock."""
    try:
        key = _store_key()
    except OSError:
        return {}
    with admission._timed("nvdisasm:store_read"), _read_lock:
        _reader["holder"] = threading.get_ident()
        try:
            return _peek_held(key, keys)
        finally:
            _reader["holder"] = None
            if _reader["conn"] is not None and _reader["gen"] != _store_gen[0]:
                _close_reader()     # the store closed meanwhile, which left its reader to this read


def _peek_held(key, keys: list) -> dict:
    """_peek's read of the store ``key`` names (call under _read_lock as its holder)."""
    import sqlite3
    if db_state["conn"] is None or db_state["key"] != key:
        _close_reader()         # a store closed while another read held the lock left its reader
        return {}
    found = {}
    try:
        if _reader["key"] != key or _reader["gen"] != _store_gen[0]:
            _close_reader()         # a reader of another open: a close that found the lock held
            uri = pathlib.Path(os.path.abspath(key[1])).as_uri() + "?mode=ro"
            _reader.update(conn=sqlite3.connect(uri, uri=True, timeout=0, isolation_level=None,
                                                check_same_thread=False), key=key, gen=_store_gen[0])
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            found.update(_reader["conn"].execute(
                "SELECT key, val FROM nvd WHERE key IN (%s)" % ",".join("?" * len(part)),
                part).fetchall())
    except (OSError, ValueError, AttributeError, sqlite3.Error):
        _close_reader()         # no statement of a failed read stays open; a fork's child has none
        return {}
    return found


def _put(items: list) -> None:
    """Store (key, val) rows, at most 4,096 a transaction (no process holds the write lock for
    long), and count the put toward upkeep (_kept). A put to the shared store while it measures over
    its ceiling (_over_ceiling) stores nothing and counts its rows as skipped. A store that stays
    locked past its 30 s busy timeout, or will not open, keeps the answers out, never fails the call
    that made them."""
    import sqlite3
    if not items:
        return
    tree = _tree_store() is not None
    if tree:
        items = _tree_room(items)
        if not items:
            return
    else:
        try:
            with _store_lock:
                full = _over_ceiling(_conn())
        except (OSError, sqlite3.Error):
            return
        if full:
            _kept(len(items), 0, skipped=True)
            return
    now = int(time.time())
    for i in range(0, len(items), 4096):
        # the store is one sqlite file for the box, so a write may wait on another process's
        with admission._timed("nvdisasm:store_write"), _store_lock:
            try:
                _write(_conn(), "INSERT OR REPLACE INTO nvd (key, val, ts) VALUES (?, ?, ?)",
                       [(k, v, now) for k, v in items[i:i + 4096]])
            except (OSError, sqlite3.Error):
                return
    _kept(len(items), sum(len(v) for _, v in items if v))


def _kept(n: int, nbytes: int, skipped: bool = False) -> None:
    """Count a put of ``n`` entries and ``nbytes`` bytes, or (``skipped``) one the ceiling kept out,
    which counts toward the cadence too, so the puts a dead pass leaves blocked start another. At a
    cadence point an owner's store runs its upkeep here (prune), as on main, and the shared store
    starts a pass when it needs one (_upkeep)."""
    with _lock:
        _counts["skipped" if skipped else "put"] += n
        _since["puts"] += 1
        _since["bytes"] += nbytes
        due = _since["puts"] >= _PRUNE_EVERY or _since["bytes"] >= _PRUNE_BYTES
        if due:
            _since.update(puts=0, bytes=0)
    if due:
        if serve_mode.local_memo_owner() is not None:
            prune()
        else:
            _upkeep()


def _row_bytes(key, val) -> int:
    return len(key) + (len(val) if val else 0)


def _tree_used(db) -> int:
    """A tree store's bytes in use: its live pages and its write-ahead log. ``db`` is the open store
    (db_state), whose path db_state keeps, so a counter flush while the store switches (_conn) measures
    the store it writes."""
    try:
        wal = os.path.getsize(db_state["key"][1] + "-wal")
    except (OSError, TypeError):    # TypeError: db_state closed under the caller, whose _used then raises
        wal = 0
    return _used(db) + wal


def _tree_room(items: list) -> list:
    """The rows of ``items`` a tree store takes, in order, after making room for them under the cap
    (_tree_fit). While the put runs its rows sit twice, in the pages and in the log (which stays until
    a write passes the cap, _write), so they count twice. A row that would not fit even in
    _TREE_LOW_WATER of the cap is not stored (a memo: its answer is recomputed); the store is never
    emptied for a put."""
    import sqlite3
    cap = _tree_cap()
    room = int(cap * _TREE_LOW_WATER)
    kept, incoming = [], 0
    for k, v in items:
        n = _row_bytes(k, v)
        if 2 * (incoming + n) > room:
            continue
        kept.append((k, v))
        incoming += n
    if not kept:
        return []
    try:
        with _store_lock:
            _tree_fit(_conn(), cap - 2 * incoming, room - 2 * incoming)
    except (OSError, sqlite3.Error):
        return []
    return kept


def _tree_fit(db, limit: int, target: int) -> int:
    """Bring a tree store's bytes in use (_tree_used) to at most ``limit``: truncate its log first,
    which deletes no row, and only if that is not enough delete the oldest rows (by rowid) until the
    bytes in use are at most ``target``, and give the pages back. Only as many rows go as that takes.
    Returns rows deleted (call under _store_lock)."""
    if _tree_used(db) <= limit:
        return 0
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    used = _tree_used(db)
    if used <= limit:
        return 0
    need = used - target
    last, freed, n = None, 0, 0
    for rowid, size in db.execute("SELECT rowid, length(key) + coalesce(length(val), 0) FROM nvd "
                                  "ORDER BY rowid"):
        last, freed, n = rowid, freed + size, n + 1
        if freed >= need:
            break
    if last is None:
        return 0
    _write(db, "DELETE FROM nvd WHERE rowid <= ?", [(last,)])
    _shrink(db)
    return n


# ---- whole listings: one compressed file each, indexed in SQLite ------------------------------
# The shared store keeps a whole listing at <db_path()>.listings/<key hex[:2]>/<key hex>.nvd, its size
# and ts in <listings>/index.sqlite, attached as "flat", whose one-row table total triggers keep equal to
# the sizes' sum (sass-isa/docs/DATA.md). A serve owner's own store keeps listings as rows, by main's code.

# a file's first bytes; zlib's level (main's); the largest file read (about SQLite's row limit)
_NVD_MAGIC, _LEVEL, _FILE_MAX = b"NVD1", 6, 1 << 30


def _listings_dir() -> str:
    return db_path() + ".listings"


def _listing_path(key: bytes, ldir: str | None = None) -> str:
    h = key.hex()
    return os.path.join(_listings_dir() if ldir is None else ldir, h[:2], h + ".nvd")


def _with_index(db, p: str) -> bool:
    """Attach the listing index to ``db`` as "flat"; whether listings are on (call under _open's lock).
    A busy or locked index closes ``db`` and raises, as main's open does; one not a database or malformed
    is set aside and made again; any other failure turns listings off, so words are always served. An
    open makes what is missing, writes nothing when all exists, and reseeds a total with no row, several,
    or missing triggers."""
    import sqlite3
    ldir, index = p + ".listings", os.path.join(p + ".listings", "index.sqlite")
    triggers = (("insert", "INSERT", "+ new.size"), ("delete", "DELETE", "- old.size"),
                ("resize", "UPDATE OF size", "- old.size + new.size"))
    with contextlib.suppress(OSError):
        os.makedirs(ldir, exist_ok=True)
    if not (os.path.isdir(ldir) and os.access(ldir, os.W_OK | os.X_OK)) or (
            os.path.exists(index) and not os.access(index, os.R_OK | os.W_OK)):
        return False
    for attempt in (0, 1):
        try:
            db.execute("ATTACH DATABASE ? AS flat", (index,))
            names = {name for (name,) in db.execute("SELECT name FROM flat.sqlite_master")}
            if "files" not in names:            # a new index only: on a made one this pragma writes
                db.execute("PRAGMA flat.auto_vacuum=INCREMENTAL")
            for pragma in ("journal_mode=WAL", "synchronous=NORMAL", f"journal_size_limit={64 << 20}"):
                db.execute(f"PRAGMA flat.{pragma}")
            db.execute("CREATE TABLE IF NOT EXISTS flat.files (key BLOB PRIMARY KEY, "
                       "size INTEGER NOT NULL, ts INTEGER NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS flat.files_ts ON files (ts)")
            if not {"total", *("files_" + t[0] for t in triggers)} <= names or db.execute(
                    "SELECT count(*) FROM flat.total").fetchone()[0] != 1:
                with _transaction(db):
                    db.execute("CREATE TABLE IF NOT EXISTS flat.total (bytes INTEGER NOT NULL)")
                    db.execute("DELETE FROM flat.total")
                    db.execute("INSERT INTO flat.total SELECT coalesce(sum(size), 0) FROM flat.files")
                    for name, event, change in triggers:
                        db.execute(f"CREATE TRIGGER IF NOT EXISTS flat.files_{name} AFTER {event} ON "
                                   f"files BEGIN UPDATE total SET bytes = bytes {change}; END")
            return True
        except sqlite3.DatabaseError as e:
            with contextlib.suppress(sqlite3.Error):
                db.execute("DETACH DATABASE flat")
            if "locked" in str(e) or "busy" in str(e):
                db.close()                          # a passing failure fails the open, as main's does
                raise
            if attempt or not ("not a database" in str(e) or "malformed" in str(e)):
                return False
        try:
            for suffix in ("", "-wal", "-shm"):    # a damaged index: one set aside, with its log
                _remove(index + ".damaged" + suffix)
                with contextlib.suppress(FileNotFoundError):
                    os.replace(index + suffix, index + ".damaged" + suffix)
        except OSError:
            return False


def _put_listing(key: bytes, text: str) -> None:
    """Keep one whole listing: in an owner's store as a row (main's _put); in the shared store as a temp
    file, its index row committed, then renamed into place, unwatched; nothing if the store or the row
    fails or listings are off. The row's upsert (a REPLACE skips the delete trigger) keeps the larger
    size, so a failed rename leaves the old file counted; a key names its content. While the shared
    store measures over its ceiling (_over_ceiling) the put compresses and stores nothing, and counts
    itself as skipped. Counts in _kept."""
    import sqlite3
    if _tree_store() is not None:
        _put([(key, zlib.compress(text.encode("utf-8"), _LEVEL))])
        return
    try:
        with _store_lock:
            db = _conn()
            if not db_state["flat"]:
                return
            full = _over_ceiling(db)
    except (OSError, sqlite3.Error):
        return
    if full:
        _kept(1, 0, skipped=True)
        return
    payload = _NVD_MAGIC + zlib.compress(text.encode("utf-8"), _LEVEL)
    size = -(-len(payload) // 4096) * 4096      # its bytes on disk, in whole 4 KiB blocks

    def index():
        with _store_lock:
            _write(_conn(), "INSERT INTO flat.files (key, size, ts) VALUES (?, ?, ?) ON CONFLICT(key) "
                            "DO UPDATE SET size=max(size, excluded.size), ts=excluded.ts",
                   [(key, size, int(time.time()))])
    ldir = _listings_dir()
    try:
        with admission._timed("nvdisasm:store_write"), unwatched():
            atomic_write_bytes(_listing_path(key, ldir), payload, fsync=False, mkdir=True,
                               tmp_dir=os.path.join(ldir, "tmp"), before_replace=index)
    except (OSError, sqlite3.Error):
        return
    _kept(1, len(payload))


def _inflate(blob, max_bytes: int | None = None) -> str | None:
    """Main's read of a listing's zlib stream in stored(): None when the stream is cut off, damaged or
    padded, or the text is longer than max_bytes bytes of UTF-8. Running out of memory raises, as on main."""
    d = zlib.decompressobj()
    try:
        raw = d.decompress(blob, 0 if max_bytes is None else max_bytes + 1)
    except zlib.error:
        return None
    if (max_bytes is not None and (len(raw) > max_bytes or d.unconsumed_tail)
            or not d.eof or d.unused_data):
        return None
    return raw.decode("utf-8", "replace")


def _read_flat(path: str, max_bytes: int | None = None) -> str | None:
    """The listing in one file, or None for a miss: absent, not a regular file, too large (judged before
    any read), not NVD1, damaged, or out of memory. It removes nothing: the put after a miss replaces it."""
    bound = _FILE_MAX if max_bytes is None else min(_FILE_MAX, max_bytes + (max_bytes >> 10) + 64)
    try:
        with open(os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)), "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size > bound:
                return None
            blob = f.read(st.st_size + 1)
        if len(blob) > bound or blob[:len(_NVD_MAGIC)] != _NVD_MAGIC:
            return None
        return _inflate(memoryview(blob)[len(_NVD_MAGIC):], max_bytes)
    except (OSError, ValueError, MemoryError):
        return None


def _get_listing(key: bytes, *, max_bytes: int | None = None, touch: bool = True,
                 count: bool = False) -> str | None:
    """stored()'s read of a whole listing (None on a miss, a damaged entry or one past max_bytes): an
    owner's row by main's code; else the file, its index ts moved past an hour, or a row main's code
    stored, never stamped. touch=False (an optional read) opens, marks, counts and waits for nothing.
    count=True (_once's lookup) also counts a miss, once the answer is known: a row that answers nothing
    (damaged, or no memory to inflate it) is made again, so it is a miss. A store that does not open or
    read counts nothing, as main's _get."""
    import sqlite3
    owner, got = _tree_store() is not None, None
    if not owner:
        flat = True                     # an optional read reads a file that is there even with listings
        try:                            # off: the file is keyed by its content, so it is never stale
            p = db_path()
            if touch:
                with _store_lock:
                    _conn()
                    flat = db_state["flat"]
        except (OSError, sqlite3.Error):
            return None                 # a store that will not open answers nothing, as main's _get
        if flat:
            with admission._timed("nvdisasm:store_read"):
                got = _read_flat(_listing_path(key, p + ".listings"), max_bytes)
        if got is not None and touch:
            now = int(time.time())
            with contextlib.suppress(OSError, sqlite3.Error), _store_lock:
                db = _conn()
                ts = db.execute("SELECT ts FROM flat.files WHERE key=?", (key,)).fetchone()
                if ts is not None and now - ts[0] > _TOUCH_AFTER_S:
                    with _short_wait(db):
                        _write(db, "UPDATE flat.files SET ts=? WHERE key=? AND ts<=?",
                               [(now, key, now - _TOUCH_AFTER_S)])
    if got is None:                     # a row, by main's lookup in stored()
        rows = _get([key], count=False, stamp=owner) if touch else _peek([key])
        blob = rows.get(key)
        try:
            got = None if blob is None else _inflate(blob, max_bytes)
        except MemoryError:
            if owner:
                raise                   # an owner's store is main's, whose stored() raises it
        count = count and rows is not _UNREAD
    if touch and (got is not None or count):
        _count("hit" if got is not None else "miss")
    return got


def _shards(ldir: str) -> list:
    """The shard folders of ``ldir``; none when it is missing. A folder that cannot be read raises."""
    try:
        with os.scandir(ldir) as top:
            return [e.path for e in top if len(e.name) == 2 and e.is_dir(follow_symlinks=False)]
    except FileNotFoundError:
        return []


def _shard_files(shard: str) -> list:
    """The listing files of one shard folder; none when it is gone. One that cannot be read raises."""
    try:
        with os.scandir(shard) as entries:
            return [e.path for e in entries if len(e.name) == 68 and e.name.endswith(".nvd")]
    except FileNotFoundError:
        return []


def _remove(path: str) -> OSError | None:
    """Unlink one file: None when it is gone, or was already, else the error that kept it."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        return e


def _reconcile(ldir: str) -> int:
    """Remove the files without an index row (limit d), 500 at a time, then set flat.total from the sizes,
    so no drift outlives a person's prune; returns the files removed. Only a batch with orphans locks, and
    looks each up again before its unlink; a shard, batch or unlink that fails is passed over."""
    import sqlite3
    with _store_lock:
        _conn()
        if not db_state["flat"]:
            return 0
    gone = 0
    for shard in _shards(ldir):
        try:
            paths = _shard_files(shard)
        except OSError:
            continue
        for i in range(0, len(paths), 500):
            batch = {}
            for path in paths[i:i + 500]:
                with contextlib.suppress(ValueError):
                    batch[bytes.fromhex(os.path.basename(path)[:-4])] = path
            with contextlib.suppress(sqlite3.Error), _store_lock:
                db = _conn()
                held = {k for (k,) in db.execute("SELECT key FROM flat.files WHERE key IN (%s)"
                                                 % ",".join("?" * len(batch)), list(batch))}
                orphans = [k for k in batch if k not in held]
                if orphans:
                    with _transaction(db):
                        for k in orphans:
                            if (db.execute("SELECT 1 FROM flat.files WHERE key=?", (k,)).fetchone()
                                    is None and _remove(batch[k]) is None):
                                gone += 1
    with contextlib.suppress(sqlite3.Error), _store_lock:    # the open made sure of its one row
        _write(_conn(), "UPDATE flat.total SET bytes = (SELECT coalesce(sum(size), 0) FROM flat.files)",
               [()])
    return gone


def _measure(db) -> int:
    """The shared store's bytes for its cap: live pages, and with listings on the index's and flat.total."""
    n = _used(db)
    if db_state["flat"]:
        n += _used(db, "flat") + db.execute("SELECT bytes FROM flat.total").fetchone()[0]
    return n


def _over_ceiling(db) -> bool:
    """Whether the shared store ``db`` measures over _CEILING of its cap, so a put stores nothing (call
    under _store_lock). With no cap there is no ceiling, and nothing is measured."""
    cap = _max_bytes()
    return cap is not None and _measure(db) > cap * _CEILING


def _sweep_temps() -> None:
    """Remove the shared store's temp files over an hour old, which killed writers left."""
    with contextlib.suppress(OSError):          # a listing folder that is not one: listings are off
        sweep_temps(os.path.join(_listings_dir(), "tmp"), older_than_s=3600)


def _upkeep() -> None:
    """The shared store's upkeep at a put's cadence point (_kept): sweep the temp files, and start a
    pass (_start_pass) when the store measures over its cap or has over _PRUNE_BYTES of free pages. It
    deletes no entry and gives no page back; the temp files it sweeps are what killed writers left over
    an hour ago, as on main (one listing of a folder that is nearly always empty)."""
    import sqlite3
    _sweep_temps()
    cap = _max_bytes()
    if cap is None:
        return
    try:
        with _store_lock:
            db = _conn()
            due = _measure(db) > cap or _free(db) > _PRUNE_BYTES
    except (OSError, sqlite3.Error):
        return
    if due:
        _start_pass()


def _pass_held() -> bool | None:
    """Whether a pass holds the shared store's pass lock (<store>.prune.lock) now, found by taking the
    lock without waiting and letting it go; None when the probe cannot tell. It makes no folder."""
    try:
        with locked(db_path() + ".prune", mkdir=False, blocking=False):
            return False
    except LockBusy:
        return True
    except OSError:
        return None


def _start_pass() -> None:
    """Start a pass over the shared store (the CLI's `prune --pass`) in a detached process of its own,
    unless the pass this process started for this store still runs or another process's pass holds
    the lock. The passes this process started and that have ended are reaped here (a poll). The child
    gets the store this process uses, and the cap from the environment it inherits. A spawn that fails
    (an embedded interpreter, whose sys.executable is None, gives a TypeError, and a frozen module has
    no __file__ at all, a NameError) is passed over, and the next cadence point tries again. Call it
    holding neither _lock nor _store_lock. No preexec_fn, so the fork hooks do not run."""
    path = db_path()
    for p, child in list(_pass_children.items()):
        if child.poll() is not None:
            _pass_children.pop(p, None)
    if path in _pass_children or _pass_held() is not False:
        return
    import subprocess
    try:
        package = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _pass_children[path] = subprocess.Popen(
            [sys.executable, "-I", "-c", _PASS_PROGRAM, package, path], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except (OSError, ValueError, TypeError, NameError, subprocess.SubprocessError):
        pass


def _lower_priority() -> None:
    """Run this process at nice 19 and at the lowest level of the best-effort IO class, for a pass from
    the CLI. Not the idle IO class: a pass holds the store's write lock while it writes, and on a busy
    disk the idle class can be kept waiting for seconds with every put behind it. The level is set by
    the ioprio_set system call (IOPRIO_WHO_PROCESS, this process, IOPRIO_CLASS_BE at level 7), whose
    number is known here for Linux on x86_64 and aarch64. A step that fails, or a machine whose number
    is not known, is passed over."""
    with contextlib.suppress(OSError, AttributeError):
        os.nice(19)
    import platform
    number = {"x86_64": 251, "aarch64": 30}.get(platform.machine())
    if number is None or not sys.platform.startswith("linux"):
        return
    with contextlib.suppress(ImportError, OSError, AttributeError):
        import ctypes
        ctypes.CDLL(None, use_errno=True).syscall(number, 1, 0, (2 << 13) | 7)


def _pass(cap: int, seconds: float | None = None) -> int | None:
    """One pass that holds the shared store's cap: when the store measures over ``cap`` it deletes the
    oldest entries (_evict_batch's order) down to 90% of the cap, and it gives the free pages back
    until none is left or a step gives none back (a store whose auto_vacuum is not incremental never
    shrinks), then truncates the log. A store within its cap with at most _PRUNE_BYTES free writes
    nothing. Eviction steps (at most _PASS_BATCH entries, each step measuring again in its
    transaction) and vacuum steps (_vacuum) take turns, each under the write lock for a short time
    only (an eviction step first reads what it will delete, with no write lock: _warm), and after each the
    pass sleeps as long as the step took, at most 1 s, so other writers get at least half the time.
    No time limit ends it unless ``seconds`` is given: then the pass is a
    piece of one (a first pass over a store far above its cap, run in pieces). A piece starts no step
    once that many seconds have gone, so it stops between two transactions, and one whose time ran out
    leaves the log untruncated for the next piece (the truncation is not bounded). It evicts whenever the
    store is over 90% of the cap, not only over the cap, so the next piece goes on where the last one
    stopped and the pieces delete what one whole pass would, and no more. A step that finds the store
    busy or locked is tried again a second later, up to _PASS_BUSY_TRIES in a row; any other failure
    ends the pass quietly.
    One pass runs per store, holding <store>.prune.lock: a pass that finds it held does nothing and
    returns None. Else returns the entries deleted."""
    import sqlite3
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(locked(db_path() + ".prune", blocking=False))
        except LockBusy:
            return None
        except OSError:
            return 0
        start_at = cap if seconds is None else cap * 0.9        # where eviction starts; it ends at 90% always
        try:
            with _store_lock:
                db = _conn()
                evicting = _measure(db) > start_at
                if not evicting and _free(db) <= _PRUNE_BYTES:
                    return 0                    # within its cap: no write, so no other writer waits
        except (OSError, sqlite3.Error):
            return 0
        deleted, stuck, busy, vacuum_turn, free, spent = 0, set(), 0, False, None, False
        deadline = None if seconds is None else time.monotonic() + seconds
        while deadline is None or time.monotonic() < deadline:
            start = time.monotonic()
            try:
                with _store_lock:
                    db = _conn()
                    if evicting and not vacuum_turn:
                        passed_over = len(stuck)
                        with _short_wait(db):
                            _warm(db, stuck, _PASS_BATCH)
                            with _transaction(db):
                                used, n = _measure(db), 0
                                over = used > (cap * 0.9 if deleted else start_at)
                                if over:
                                    n = _evict_batch(db, used - int(cap * 0.9), stuck, _PASS_BATCH)
                        deleted += n
                        evicting = n > 0 or len(stuck) > passed_over
                        spent = over and not evicting       # over its target with nothing left that can go
                    else:
                        before, free = free, _vacuum(db)
                        # puts go on while a long vacuum runs: a store they took past its cap is evicted again
                        evicting = evicting or (not spent and _measure(db) > cap)
                        if not evicting and free in (0, before):
                            break
            except sqlite3.OperationalError as e:
                busy += 1
                if busy >= _PASS_BUSY_TRIES or not ("locked" in str(e) or "busy" in str(e)):
                    break
                time.sleep(1)
                continue
            except (OSError, sqlite3.Error):
                break
            busy, vacuum_turn = 0, evicting and not vacuum_turn
            time.sleep(min(time.monotonic() - start, 1.0))
        if deadline is None or time.monotonic() < deadline:     # a piece whose time ran out leaves the log
            with contextlib.suppress(OSError, sqlite3.Error), _store_lock:
                db = _conn()
                with _short_wait(db):
                    db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    with _lock:
        _counts["evicted"] += deleted
    return deleted


def _vacuum(db) -> int:
    """One vacuum step of a pass (call under _store_lock): give back at most _VACUUM_PAGES free pages
    of the SQLite file and of the listing index, each in its own short transaction, since one
    unbounded incremental_vacuum after a large eviction would hold the write lock for minutes.
    Returns the free pages left in both."""
    left = 0
    with _short_wait(db):
        for schema in ("main", "flat") if db_state["flat"] else ("main",):
            if db.execute(f"PRAGMA {schema}.freelist_count").fetchone()[0]:
                db.execute(f"PRAGMA {schema}.incremental_vacuum({_VACUUM_PAGES})").fetchall()
            left += db.execute(f"PRAGMA {schema}.freelist_count").fetchone()[0]
    return left


def _warm(db, stuck: set, limit: int) -> None:
    """Read, before an eviction step takes the write lock, what the step will read to delete its
    entries: the oldest rows' table pages and their places in the key index, and the oldest files' index
    rows and inodes. An entry costs about one such read from the disk when cold, and a read holds no
    write lock (WAL), so the pass waits for the disk here and no put waits behind it. No value is read:
    the store's files vacuum incrementally, so a delete frees a value's overflow pages from the pointer
    map without reading them, unless SQLite deletes securely (ours does not: PRAGMA secure_delete is 0).
    It decides and deletes nothing: the step selects again in its transaction, and what changed in
    between costs that step a cold read."""
    for (key,) in db.execute("SELECT key FROM nvd ORDER BY rowid LIMIT ?", (limit,)).fetchall():
        db.execute("SELECT 1 FROM nvd WHERE key=?", (key,)).fetchone()
    if db_state["flat"]:
        ldir = _listings_dir()
        for (key,) in db.execute("SELECT key FROM flat.files ORDER BY ts LIMIT ?",
                                 (limit + len(stuck),)).fetchall():
            db.execute("SELECT 1 FROM flat.files WHERE key=?", (key,)).fetchone()
            with contextlib.suppress(OSError):
                os.lstat(_listing_path(key, ldir))


def _evict_batch(db, need: int, stuck: set, limit: int) -> int:
    """One eviction step of a pass, in its transaction: up to ``limit`` of the oldest entries until their
    sizes reach ``need``, rows by rowid (main's query), files by ts less ``stuck``, merged by ts. A file
    goes by its unlink, then its row; one whose unlink fails keeps its row, counted, and joins ``stuck``.
    Returns entries deleted."""
    rows = db.execute("SELECT rowid, ts, length(key) + coalesce(length(val), 0) FROM nvd "
                      "ORDER BY rowid LIMIT ?", (limit,)).fetchall()
    files = ([row for row in db.execute("SELECT key, ts, size FROM flat.files ORDER BY ts LIMIT ?",
                                        (limit + len(stuck),)) if row[0] not in stuck][:limit]
             if db_state["flat"] else [])
    r = f = freed = 0
    while r + f < limit and freed < need and (r < len(rows) or f < len(files)):
        if f == len(files) or (r < len(rows) and rows[r][1] <= files[f][1]):
            freed, r = freed + rows[r][2], r + 1
        else:
            freed, f = freed + files[f][2], f + 1
    if r:
        db.execute("DELETE FROM nvd WHERE rowid <= ?", (rows[r - 1][0],))
    if f:
        ldir = _listings_dir()
        gone = []
        for key, _ts, _size in files[:f]:
            if _remove(_listing_path(key, ldir)) is None:
                gone.append((key,))
            else:
                stuck.add(key)                  # its file stays, so its row stays counted
        db.executemany("DELETE FROM flat.files WHERE key=?", gone)
        f = len(gone)
    return r + f


def _count(event: str, n: int = 1) -> None:
    with _lock:
        _counts[event] += n
        _since["events"] += 1
        due = _since["events"] >= 200
    if due:
        _flush_counts()


def _flush_counts() -> None:
    """Add this process's counters to the meta table; a failure keeps them for the next flush."""
    import sqlite3
    # The whole flush holds the store's lock, so a second flush takes its snapshot only after the
    # first has written and subtracted its own, and no count is written twice.
    with _store_lock:
        with _lock:
            pending = {k: v for k, v in _counts.items() if v}
            _since["events"] = 0
        if not pending or db_state["conn"] is None:
            return
        try:
            db = db_state["conn"]
            with _short_wait(db):
                _write(db, "INSERT INTO meta (k, v) VALUES (?, ?) "
                           "ON CONFLICT(k) DO UPDATE SET v = v + excluded.v", pending.items())
        except sqlite3.Error:
            return
        with _lock:             # the counts others added meanwhile stay for the next flush
            for k, v in pending.items():
                _counts[k] -= v


def _used(db, schema: str = "main") -> int:
    page = db.execute(f"PRAGMA {schema}.page_size").fetchone()[0]
    return (db.execute(f"PRAGMA {schema}.page_count").fetchone()[0]
            - db.execute(f"PRAGMA {schema}.freelist_count").fetchone()[0]) * page


def _free(db) -> int:
    return db.execute("PRAGMA freelist_count").fetchone()[0] * db.execute(
        "PRAGMA page_size").fetchone()[0]


def _shrink(db) -> None:
    """Give the free pages back to the disk (auto_vacuum=INCREMENTAL), then truncate the WAL."""
    with _short_wait(db):
        db.execute("PRAGMA incremental_vacuum").fetchall()
        if db_state["flat"]:
            db.execute("PRAGMA flat.incremental_vacuum").fetchall()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()


def prune(reconcile: bool = False) -> int:
    """The store's upkeep: an owner's store by main's _tree_fit (its puts and exit run it, as on
    main); the shared store, which a person prunes (the CLI) and a put never does, by sweeping temp
    files over an hour old, with reconcile (the CLI's prune) removing the files without an index row
    (_reconcile), and then a whole pass (_pass) in this process, unless another process's pass runs.
    Returns entries deleted; never raises."""
    return _prune(reconcile)[0]


def _prune(reconcile: bool) -> tuple:
    """prune()'s entries deleted, and whether another process's pass held the lock, so this call
    ran none (the CLI says so)."""
    import sqlite3
    cap = _max_bytes()
    if _tree_store() is not None:
        # a tree store deletes only the oldest rows it must (_tree_fit), never a batch of them
        try:
            with _store_lock:
                return _tree_fit(_conn(), cap, int(cap * _TREE_LOW_WATER)), False
        except (OSError, sqlite3.Error):
            return 0, False
    if serve_mode.local_memo_owner() is not None:
        return 0, False                         # an owner with no store of its own, which _conn refuses
    deleted = 0
    _sweep_temps()
    if reconcile:
        with contextlib.suppress(OSError, sqlite3.Error):
            deleted = _reconcile(_listings_dir())
    n = _pass(cap) if cap is not None else 0
    return deleted + (n or 0), n is None


def at_exit() -> None:
    """Add this process's counters to the store it used. An owner's store also gets its upkeep, as on
    main; the shared store's is a pass's (_start_pass), never the exit's."""
    with contextlib.suppress(Exception):
        with _store_lock:
            if db_state["conn"] is None or db_state["key"][0] != os.getpid():
                return
            ours = db_state["key"][1] == db_path()   # the store this process used, not one named since
        if ours and serve_mode.local_memo_owner() is not None:
            prune()
        _flush_counts()


atexit.register(at_exit)


def stats() -> dict:
    """The store's path, entries (rows and listing files), bytes, cap, lifetime hits and misses, and
    the binary in use; "listings" is "files", "rows" (a serve owner's store) or "off". "skipped"
    counts the entries puts kept out of the shared store over its ceiling, and "pass_running" says
    whether a pass holds the shared store's pass lock now (false when that cannot be told)."""
    _flush_counts()
    p, owner = db_path(), _tree_store() is not None
    if not os.path.exists(p):
        return {"path": p, "entries": 0, "bytes": 0, "used_bytes": 0, "max_bytes": _max_bytes(),
                "hits": 0, "misses": 0, "hit_rate": None, "puts": 0, "evicted": 0, "skipped": 0,
                "pass_running": False, "listings": "rows" if owner else "files"}
    with _store_lock:
        db = _conn()
        flat = db_state["flat"]
        n = db.execute("SELECT COUNT(*) FROM nvd").fetchone()[0]
        files, total = (db.execute("SELECT COUNT(*), (SELECT bytes FROM flat.total) FROM flat.files")
                        .fetchone() if flat else (0, 0))
        meta = dict(db.execute("SELECT k, v FROM meta"))
        used = _used(db) + (_used(db, "flat") + total if flat else 0)       # _measure, total read once
    try:
        index = os.path.getsize(os.path.join(p + ".listings", "index.sqlite")) if flat else 0
    except FileNotFoundError:           # removed by hand, or set aside by another process
        index = 0
    hits, misses = int(meta.get("hit", 0)), int(meta.get("miss", 0))
    out = {"path": p, "entries": n + files, "bytes": os.path.getsize(p) + total + index,
           "used_bytes": used, "max_bytes": _max_bytes(), "hits": hits, "misses": misses,
           "hit_rate": round(hits / (hits + misses), 4) if hits + misses else None,
           "puts": int(meta.get("put", 0)), "evicted": int(meta.get("evicted", 0)),
           "skipped": int(meta.get("skipped", 0)), "pass_running": not owner and _pass_held() is True,
           "listings": "rows" if owner else "files" if flat else "off"}
    with contextlib.suppress(nvbinary.Unavailable):
        ident = nvbinary.identity()
        out.update(nvdisasm=ident.version, nvdisasm_sha256=ident.sha256, tag=ident.tag)
    return out


def clear() -> None:
    """Empty the store and this process's memo, as main's clear did. The listing folder's top level is
    listed first (a failure there leaves all in place), then the index rows, each shard's files and the
    rows go; a shard or file that resists is passed over and its first error raised at the end. A racing
    put keeps its file only if it renames after its shard was listed (limits d and f in DATA.md)."""
    import sqlite3
    errors = []
    with _store_lock:
        db = _conn()
        if db_state["flat"]:
            shards = _shards(_listings_dir())
            _write(db, "DELETE FROM flat.files", [()])
            for shard in shards:
                try:
                    errors += [e for e in map(_remove, _shard_files(shard)) if e is not None]
                except OSError as e:
                    errors.append(e)
        _write(db, "DELETE FROM nvd", [()])
        with contextlib.suppress(sqlite3.Error):
            _shrink(db)
    with _lock:
        _memo.clear()
    if errors:
        raise errors[0]


def forget(*, listings: bool = True, forkserver: bool = True, binaries: bool = True) -> None:
    """Drop what this process remembers, as a fresh process starts: ``listings`` (the listing
    memo), ``forkserver`` (whether the fork server serves, and with what environment, which is
    read once) and ``binaries`` (the resolved nvdisasm paths and their identities). The store on
    disk stays; clear() empties it."""
    with _lock:
        if listings:
            _memo.clear()
        if forkserver:
            daemon._warm_memo.clear()
        if binaries:
            nvbinary._paths.clear()
            nvbinary._ids.clear()
            nvbinary._shas.clear()


def park_store() -> None:
    """Close a quiescent process's listing database before it forks a confined worker.

    Decoder/tool identities stay warm. The shared database is neither truncated nor removed;
    its writable descriptor simply does not reach a child with a different filesystem owner.
    """
    global _owned_db_key
    with _store_lock:
        key = db_state["key"]
        if key is not None and key[0] == os.getpid():
            _close_store()
            _owned_db_key = None


# ---- disasm: one whole input -------------------------------------------------------------------

def _process_memo(store: bool) -> bool:
    """Whether a call reads and fills this process's memo: where process memos may keep what it derives
    (serve_mode.process_memos), and for a call that keeps its listing in RAM only (``store`` false, which
    _ram_only chose), wherever it runs."""
    return serve_mode.process_memos() or not store


def _remember(key, text, store: bool = True) -> None:
    if not _process_memo(store):
        return                           # its own SQLite store holds the cross-op copy
    if len(text) > MEMO_OBJECT_MAX:
        return
    with _lock:
        _memo.put(key, text, max_bytes=MEMO_MAX)


def _once(key, make, keep, timeout=None, store=True) -> str:
    """The text for key: this process's memo, else the store, else make() once (a second thread
    asking for the same key waits for the first, within its own deadline, instead of spawning
    again). keep() says whether a made text may be kept. ``store=False`` (a keep-nothing request
    whose scope allows RAM, _ram_only) neither reads nor writes the store, only the memo."""
    while True:
        with _lock:
            scoped = not _process_memo(store)
            text = None if scoped else _memo.hit(key)
            if text is not None:
                _counts["hit"] += 1
                admission._answer.by = "memo"
                return text
            ev = _inflight.get(key)
            if ev is None:
                ev = _inflight[key] = threading.Event()
                break
        # The wait looks at this thread's cancel event as often as a run does, so a cancelled caller
        # stops here while the other call runs on for its own callers.
        waited, deadline, done = time.monotonic(), _proc.Deadline(timeout), False
        poll = admission._CANCEL_POLL_S if admission.cancel_event() is not None else _proc.WAIT_SLICE_S
        while not (done or deadline.expired() or admission._cancelled()):
            done = ev.wait(deadline.slice(poll))
        admission._waited("nvdisasm:same_input_wait", waited)
        if not done and admission._cancelled():
            raise nvbinary.Cancelled("cancelled while another call disassembled the same input")
        if not done:
            raise nvbinary.Timeout("the same input is being disassembled by another call that did not "
                          "finish before this call's deadline", tag="admission-timeout",
                          timeout=timeout)
    try:
        text = _get_listing(key, count=True) if store else None   # a damaged entry is a miss, made again
        if text is not None:
            admission._answer.by = "store"
        else:
            text = make()
            admission._answer.by = "run"
            if not keep():
                return text
            if store:
                _put_listing(key, text)
        _remember(key, text, store)
        return text
    finally:
        with _lock:
            _inflight.pop(key, None)
        ev.set()


#: the version of a listing's key. "L1" stores also hold twin listings that KernelScope rendered and
#: filed as nvdisasm's own without a check (releases up to r16, nvtools_disasm._store_split_listing),
#: so no L1 entry is read: each listing is made again once, by a run or a checked rendering.
LISTING_KEY_VERSION = "L2"


def _listing_key(ident, flags, caps, digest: bytes) -> bytes:
    """The memo and store key of one whole listing: the key's version, the binary, the flags (and an
    op memo's caps), then the input's sha256."""
    head = "\0".join((LISTING_KEY_VERSION, ident.sha256, ident.version, str(len(flags)), *flags, *caps))
    return hashlib.sha256(head.encode() + b"\0" + digest).digest()
