"""The authoritative item and head database. Payload bytes live beside it.

SQLite owns transaction recovery. A publication flushes its optional payload directory
before inserting a row. Destructive transactions use FULL and retain filesystem work
in erase_queue until the retired names and their parent directories are durable.

The schema has two parts. The base tables are version 1's (_BASE_V1) plus the numbered steps in
_STEPS, which a new store runs too, so a new store and an upgraded one are the same. Everything
else, the indexes, the triggers and the derived tables they keep (_SCHEMA, each table with its
refill in _REFILL), is reconciled with the store at a serve's start (items.prepare), and a CLI
write adds the indexes the store lacks (add_indexes), so adding, changing or dropping one needs no
other change and leaves the base version alone.
"""
from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import sqlite3
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
import weakref

from rsi_core import forksafe

from . import ItemError, family

SCHEMA = "kscope-store@1"
FILENAME = "store.sqlite"
#: a wait for the store's write lock, or a hold of it, longer than this is logged (_log_slow)
SLOW_LOCK_S = 1.0
_LOCAL = forksafe.fresh(threading.local())    # a connection is its process's: a forked child opens its own
# retirement_state's one kept connection, (store path, file ident, its forksafe.Owned, pid), shared by the process's
# threads under _WATCH_LOCK. A connection kept per thread outlived its thread: an unclosed sqlite3 connection
# is freed only by the cycle collector (its statement cache refers back to it), which the serve runs rarely
# (gc_tune), and the serve runs each request on a thread of its own, so it leaked the store's file and WAL
# descriptors on every request until it ran out (the host, 2026-11-24: 951 of 1,024).
_WATCH = forksafe.fresh({})
_WATCH_LOCK = forksafe.fresh(threading.Lock())

# The base tables as version 1 laid them. Never edit them: a change is a numbered step in _STEPS.
_BASE_V1 = """
CREATE TABLE store_state (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    identity TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0,
    erase_generation INTEGER NOT NULL DEFAULT 0,
    retirement_generation INTEGER NOT NULL DEFAULT 0,
    logical_bytes INTEGER NOT NULL DEFAULT 0 CHECK(logical_bytes>=0)
);
CREATE TABLE kernels (kernel TEXT PRIMARY KEY) WITHOUT ROWID;
CREATE TABLE pubs (
    kind TEXT NOT NULL, iid TEXT NOT NULL, name TEXT NOT NULL,
    kernel TEXT, owner_kind TEXT, owner_id TEXT,
    published_ns INTEGER NOT NULL, document TEXT NOT NULL,
    byte_size INTEGER NOT NULL CHECK(byte_size>=0),
    PRIMARY KEY(kind,iid), UNIQUE(kind,name)
);
CREATE TABLE heads (
    kernel TEXT NOT NULL REFERENCES kernels(kernel) ON DELETE CASCADE,
    name TEXT NOT NULL, document TEXT NOT NULL, generation INTEGER NOT NULL,
    PRIMARY KEY(kernel,name)
) WITHOUT ROWID;
CREATE TABLE erase_queue (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL, retired TEXT NOT NULL UNIQUE,
    device INTEGER NOT NULL, inode INTEGER NOT NULL,
    kernel TEXT, created_ns INTEGER NOT NULL, reusable INTEGER NOT NULL DEFAULT 0
);
"""

# These are native relational indexes, populated in the same transaction as their
# authoritative publication or head. Metadata transport still carries only those owners.
# {rows} is empty in a trigger, where new is the changed row, and names every row in a refill.
_JOB_KEYS = """
INSERT OR IGNORE INTO job_keys(kernel,rid,actor,lookup,direct,updated_ns)
SELECT new.kernel,j.key,json_extract(j.value,'$.actor'),j.key,1,NULL
FROM {rows}json_each(new.document,'$.jobs') j
UNION ALL
SELECT new.kernel,j.key,json_extract(j.value,'$.actor'),a.value,0,json_extract(j.value,'$.updated_ns')
FROM {rows}json_each(new.document,'$.jobs') j,json_each(j.value,'$.ids') a
WHERE a.type='text' AND a.value!=j.key;
"""
_COMPARE_REFS = """
INSERT OR IGNORE INTO comparison_refs(kind,iid,compare_id)
SELECT json_extract(r.value,'$.kind'),json_extract(r.value,'$.id'),new.iid
FROM {rows}json_each(new.document,'$.meta.refs') r
WHERE new.kind='compare' AND r.type='object'
AND json_type(r.value,'$.kind')='text' AND json_type(r.value,'$.id')='text';
"""

# Everything else, which a serve's start reconciles with the store (_reconcile): the indexes, the
# triggers that keep store_state's counters and the derived tables, and those tables.
_SCHEMA = """
CREATE INDEX pubs_kind_time ON pubs(kind,published_ns DESC,name DESC);
CREATE INDEX pubs_kernel ON pubs(kernel);
CREATE INDEX pubs_kernel_time ON pubs(kind,kernel,published_ns DESC,name DESC);
CREATE INDEX pubs_owner ON pubs(owner_kind,owner_id);
CREATE INDEX pubs_version_sha ON pubs(kind,json_extract(document,'$.meta.hashes.cubin_sha256'),kernel);
CREATE INDEX pubs_page_order ON pubs(kind,published_ns DESC,iid DESC,name DESC);
CREATE INDEX pubs_meta_version_id ON pubs(kind,json_extract(document,'$.meta.version_id'));
CREATE INDEX pubs_meta_measured_version_id ON pubs(kind,json_extract(document,'$.meta.measured_version_id'));
CREATE INDEX pubs_meta_cubin_sha256 ON pubs(kind,json_extract(document,'$.meta.cubin_sha256'));
CREATE INDEX pubs_meta_artifact ON pubs(kind,json_extract(document,'$.meta.artifact'));
CREATE INDEX pubs_meta_parent_event_id ON pubs(kind,json_extract(document,'$.meta.parent_event_id'));
CREATE INDEX pubs_meta_merged_from ON pubs(kind,json_extract(document,'$.meta.merged_from'));
CREATE INDEX pubs_meta_name ON pubs(kind,json_extract(document,'$.meta.name'));
CREATE INDEX pubs_note_version_id ON pubs(kind,json_extract(document,'$.meta.fields.version_id'));
CREATE INDEX pubs_note_measured_version_id ON pubs(kind,json_extract(document,'$.meta.fields.measured_version_id'));
CREATE INDEX pubs_note_cubin_sha256 ON pubs(kind,json_extract(document,'$.meta.fields.cubin_sha256'));
CREATE INDEX pubs_note_artifact ON pubs(kind,json_extract(document,'$.meta.fields.artifact'));
CREATE INDEX pubs_capture_type ON pubs(kind,json_extract(document,'$.meta.type'),kernel,published_ns,iid);
CREATE INDEX pubs_capture_role ON pubs(kind,json_extract(document,'$.meta.type'),json_extract(document,'$.meta.role'),published_ns,iid);
CREATE INDEX pubs_capture_row_id ON pubs(kind,json_extract(document,'$.meta.type'),json_extract(document,'$.meta.row.id'));
CREATE INDEX pubs_capture_row_file ON pubs(kind,json_extract(document,'$.meta.type'),json_extract(document,'$.meta.row.file'));
CREATE INDEX pubs_event_order ON pubs(kind,CAST(json_extract(document,'$.meta.seq') AS INTEGER),published_ns,iid);
CREATE INDEX pubs_newest_kind ON pubs(kernel,json_extract(document,'$.meta.artifact'),json_extract(document,'$.meta.kind'),published_ns DESC,iid DESC) WHERE kind='run' AND (COALESCE(json_extract(document,'$.meta.measured_from'),'')!='look')=1;
CREATE INDEX pubs_newest_function_kind ON pubs(kernel,json_extract(document,'$.meta.artifact'),json_extract(document,'$.meta.kind'),json_extract(document,'$.meta.function'),published_ns DESC,iid DESC) WHERE kind='run' AND (COALESCE(json_extract(document,'$.meta.measured_from'),'')!='look')=1;
CREATE INDEX heads_name ON heads(name,kernel);
CREATE INDEX heads_copy_base ON heads(name,json_extract(document,'$.copy_of'),kernel);
CREATE INDEX heads_picker_label ON heads(name,json_extract(document,'$.row.kernel'),kernel);
CREATE TRIGGER pubs_insert AFTER INSERT ON pubs BEGIN
    UPDATE store_state SET generation=generation+1,logical_bytes=logical_bytes+new.byte_size WHERE singleton=1;
END;
CREATE TRIGGER pubs_delete AFTER DELETE ON pubs BEGIN
    UPDATE store_state SET generation=generation+1,erase_generation=erase_generation+1,logical_bytes=logical_bytes-old.byte_size
    WHERE singleton=1;
END;
CREATE TRIGGER pubs_update AFTER UPDATE ON pubs BEGIN
    UPDATE store_state SET generation=generation+1,erase_generation=erase_generation+1,logical_bytes=logical_bytes-old.byte_size+new.byte_size
    WHERE singleton=1;
END;
CREATE TRIGGER heads_insert AFTER INSERT ON heads BEGIN
    UPDATE store_state SET generation=generation+1,logical_bytes=logical_bytes+length(cast(new.document AS BLOB)) WHERE singleton=1;
END;
CREATE TRIGGER heads_update AFTER UPDATE ON heads BEGIN
    UPDATE store_state SET generation=generation+1,logical_bytes=logical_bytes-length(cast(old.document AS BLOB))+length(cast(new.document AS BLOB)) WHERE singleton=1;
END;
CREATE TRIGGER heads_delete AFTER DELETE ON heads BEGIN
    UPDATE store_state SET generation=generation+1,erase_generation=erase_generation+1,logical_bytes=logical_bytes-length(cast(old.document AS BLOB))
    WHERE singleton=1;
END;
CREATE TRIGGER kernels_delete AFTER DELETE ON kernels BEGIN
    UPDATE store_state SET generation=generation+1,erase_generation=erase_generation+1,
        retirement_generation=retirement_generation+1 WHERE singleton=1;
END;
CREATE TABLE kind_counts(kind TEXT PRIMARY KEY,total INTEGER NOT NULL CHECK(total>=0)) WITHOUT ROWID;
CREATE TRIGGER kind_count_insert AFTER INSERT ON pubs BEGIN
    INSERT INTO kind_counts VALUES(new.kind,1) ON CONFLICT(kind) DO UPDATE SET total=total+1;
END;
CREATE TRIGGER kind_count_delete AFTER DELETE ON pubs BEGIN
    UPDATE kind_counts SET total=total-1 WHERE kind=old.kind;
END;
CREATE TRIGGER kind_count_update AFTER UPDATE OF kind ON pubs WHEN old.kind!=new.kind BEGIN
    UPDATE kind_counts SET total=total-1 WHERE kind=old.kind;
    INSERT INTO kind_counts VALUES(new.kind,1) ON CONFLICT(kind) DO UPDATE SET total=total+1;
END;
CREATE TABLE job_keys (
    kernel TEXT NOT NULL,rid TEXT NOT NULL,actor TEXT,lookup TEXT NOT NULL,
    direct INTEGER NOT NULL,updated_ns,PRIMARY KEY(kernel,rid,lookup)
) WITHOUT ROWID;
CREATE INDEX job_keys_lookup ON job_keys(actor,lookup,direct DESC,updated_ns DESC,kernel,rid);
CREATE TRIGGER job_keys_insert AFTER INSERT ON heads WHEN new.name='run_jobs' BEGIN
""" + _JOB_KEYS.format(rows="") + """
END;
CREATE TRIGGER job_keys_update AFTER UPDATE OF document ON heads WHEN new.name='run_jobs' BEGIN
    DELETE FROM job_keys WHERE kernel=old.kernel;
""" + _JOB_KEYS.format(rows="") + """
END;
CREATE TRIGGER job_keys_delete AFTER DELETE ON heads WHEN old.name='run_jobs' BEGIN
    DELETE FROM job_keys WHERE kernel=old.kernel;
END;
CREATE TABLE comparison_refs (
    kind TEXT NOT NULL,iid TEXT NOT NULL,compare_id TEXT NOT NULL,
    PRIMARY KEY(kind,iid,compare_id)
) WITHOUT ROWID;
CREATE INDEX comparison_refs_owner ON comparison_refs(compare_id);
CREATE TRIGGER comparison_refs_insert AFTER INSERT ON pubs WHEN new.kind='compare' BEGIN
""" + _COMPARE_REFS.format(rows="") + """
END;
CREATE TRIGGER comparison_refs_update AFTER UPDATE ON pubs WHEN old.kind='compare' OR new.kind='compare' BEGIN
    DELETE FROM comparison_refs WHERE old.kind='compare' AND compare_id=old.iid;
""" + _COMPARE_REFS.format(rows="") + """
END;
CREATE TRIGGER comparison_refs_delete AFTER DELETE ON pubs WHEN old.kind='compare' BEGIN
    DELETE FROM comparison_refs WHERE compare_id=old.iid;
END;
"""
_PLAIN_RUN = "COALESCE(json_extract(document,'$.meta.ktime_run_id'),'') IN ('',0)"
_SCHEMA += "".join(
    f"CREATE INDEX {name} ON pubs("
    "kernel,json_extract(document,'$.meta.artifact'),json_extract(document,'$.meta.kind'),"
    + ("json_extract(document,'$.meta.function')," if function else "")
    + "published_ns DESC,iid DESC) WHERE kind='run' AND "
    "(COALESCE(json_extract(document,'$.meta.measured_from'),'')!='look')=1 AND " + _PLAIN_RUN + ";\n"
    for name, function in (("pubs_newest_plain_kind", False), ("pubs_newest_plain_function_kind", True))
)
# How a rebuild refills each derived table from the base tables, and then recounts store_state's
# byte total and advances its generation, because a cache keyed on it may hold a count it corrects.
_REFILL = {
    "kind_counts": "INSERT INTO kind_counts(kind,total) SELECT kind,COUNT(*) FROM pubs GROUP BY kind",
    "job_keys": _JOB_KEYS.format(rows="(SELECT kernel,document FROM heads WHERE name='run_jobs') new,"),
    "comparison_refs": _COMPARE_REFS.format(rows="pubs new,"),
}
_RECOUNT = ("UPDATE store_state SET generation=generation+1,logical_bytes=(SELECT COALESCE(SUM(byte_size),0) "
            "FROM pubs)+(SELECT COALESCE(SUM(length(cast(document AS BLOB))),0) FROM heads) WHERE singleton=1")

# The numbered steps that change the base tables, oldest first, and the PRAGMA user_version stamp
# of each base version. _STEPS[n - 1](db) takes a store from version n, stamped _STAMPS[n - 1], to
# version n + 1, stamped _STAMPS[n], which is n + 1. A new store runs every step too, so it equals
# an upgraded one. A step runs on an existing store only at a serve's start, while it holds the
# store's gate exclusively, so no request in flight sees the change (items._upgrade), and before
# the reconcile, so it may drop an index or trigger in its way. Version 1's stamp is the one the
# store carried before it had numbered versions (31 bits of the SHA-256 of its whole DDL text at
# b66ed02539), so that older code still opens a store this code laid or reconciled. A store with a
# stamp this code does not know, such as a newer version's, refuses with store_schema. An existing
# step is never edited, since stores have run it already and the release loop's guard compares only
# these two lists: a change of the schema is always a new step.
_STEPS = ()
_STAMPS = (11071330,)
_LISTED = ("SELECT type,name,tbl_name,sql FROM sqlite_master WHERE sql IS NOT NULL "
           "AND substr(name,1,7)!='sqlite_' ORDER BY rowid")
_NEEDS_START = ("The authoritative item database needs a serve's start (items.prepare) to bring its schema "
                "to this code's: start a serve on this data directory.")


def _version(db):
    stamp = db.execute("PRAGMA user_version").fetchone()[0]
    if stamp not in _STAMPS:
        raise ItemError("store_schema", f"The authoritative item database has a newer or unknown schema "
                        f"(user_version {stamp}).")
    return _STAMPS.index(stamp) + 1


@functools.lru_cache(maxsize=1)
def _declared():
    """This code's schema as SQLite records it, each object a (type, name, table, sql) row in creation
    order: version 1's base tables, the base tables after every step, and every other object.
    Laying them in memory gives the text in SQLite's own spelling, so it compares with a store's
    sqlite_master as it is, and a new store is laid the same way."""
    if len(_STEPS) != len(_STAMPS) - 1:
        raise AssertionError("Each step in _STEPS needs its stamp in _STAMPS.")
    with contextlib.closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        db.executescript(_BASE_V1)
        first = db.execute(_LISTED).fetchall()
        for step in _STEPS:
            step(db)
        base = db.execute(_LISTED).fetchall()
        db.executescript(_SCHEMA)
        schema = [row for row in db.execute(_LISTED) if row not in base]
    derived = {name for kind, name, _, _ in schema if kind == "table"}
    if derived != set(_REFILL):
        raise AssertionError(f"_REFILL must refill each derived table and no other: tables {sorted(derived)}, "
                             f"refills {sorted(_REFILL)}")
    return tuple(first), tuple(base), tuple(schema)


def _uri(data_dir, mode):
    # quote() escapes '#', '?' and '%', which a SQLite URI would read as its own syntax.
    return f"file:{urllib.parse.quote(filename(data_dir))}?mode={mode}"


def _behind(db):
    """Whether the store's schema is not yet this code's. A newer or unknown store refuses."""
    _, base, schema = _declared()
    return _version(db) < len(_STAMPS) or sorted(db.execute(_LISTED)) != sorted(base + schema)


def behind(data_dir):
    """_behind for a laid store, read without a lock or a write. A store it cannot open answers
    True, so the caller takes the locked path, whose connection names the error."""
    check_runtime()
    try:
        with contextlib.closing(sqlite3.connect(_uri(data_dir, "ro"), uri=True, timeout=5)) as db:
            return _behind(db)
    except sqlite3.Error:
        return True


def add_indexes(data_dir):
    """Create the indexes this code declares that the store lacks, and change nothing else: a CLI
    writer's ensure_layout. A running serve's queries cannot mind an index they do not name, while
    dropping or replacing one, a trigger or derived-table change and a numbered step wait for a
    serve's start (items.prepare), because a live serve may still use what they change. A store
    whose base version, triggers or derived tables are not this code's refuses (store_schema), so
    the CLI is told to start a serve, and one it cannot open is left to the caller's own write,
    which names the error, as before."""
    def missing(db):
        have = {name: (kind, table, sql) for kind, name, table, sql in db.execute(_LISTED)}
        schema = _declared()[2]
        if _version(db) < len(_STAMPS) or any(
                kind != "index" and have.get(name) != (kind, table, sql) for kind, name, table, sql in schema):
            raise ItemError("store_schema", _NEEDS_START)
        return [sql for kind, name, _, sql in schema if kind == "index" and name not in have]
    check_runtime()
    try:
        with contextlib.closing(sqlite3.connect(_uri(data_dir, "ro"), uri=True, timeout=5)) as db:
            if not missing(db):
                return
    except sqlite3.Error:
        return
    with family.hold(data_dir, [], what="index add"), transaction(data_dir) as db:
        for sql in missing(db):
            db.execute(sql)


def _drop(db, kind, name):
    quoted = name.replace('"', '""')
    db.execute(f'DROP {kind} "{quoted}"')


def _reconcile(db):
    """Make the store's indexes, triggers and derived tables this code's, matched by name and SQL
    text: drop what the code no longer declares, lay what is missing and replace what changed.
    Triggers and the derived tables they keep change together, so when any of them differs, all
    are laid anew and refilled from the base tables (_REFILL). An index changes alone, because
    laying one reads its whole table."""
    _, base, schema = _declared()
    base = {name for _, name, _, _ in base}
    want = {name: (kind, table, sql) for kind, name, table, sql in schema}
    def listed():
        return {name: (kind, table, sql) for kind, name, table, sql in db.execute(_LISTED)}
    def kept(objects):
        return {name: entry for name, entry in objects.items() if entry[0] != "index" and name not in base}
    have = listed()
    if kept(have) != kept(want):
        for name, (kind, _, _) in sorted(kept(have).items(), key=lambda item: item[1][0] == "table"):
            _drop(db, kind, name)         # the triggers first, then the tables they write
        for kind, _, _, sql in schema:
            if kind != "index":
                db.execute(sql)
        for sql in (*_REFILL.values(), _RECOUNT):
            db.execute(sql)
        have = listed()
    for name, entry in have.items():
        if entry[0] == "index" and name not in base and want.get(name) != entry:
            _drop(db, "index", name)          # a step's own index is a base one, which it keeps
    for kind, name, table, sql in schema:
        if kind == "index" and have.get(name) != (kind, table, sql):
            db.execute(sql)


def _lay(db):
    """Bring the schema to this code's inside the caller's write transaction: lay version 1's base
    tables on a new store, run the steps from its version, then reconcile the rest."""
    fresh = not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='store_state'").fetchone()
    if fresh:
        for _, _, _, sql in _declared()[0]:
            db.execute(sql)
    for step in _STEPS[(1 if fresh else _version(db)) - 1:]:
        step(db)
    _reconcile(db)
    if fresh:                             # after the reconcile's refill, so a new store starts at 0
        db.execute("INSERT INTO store_state(singleton,identity) VALUES(1,?)", (uuid.uuid4().hex,))
    db.execute(f"PRAGMA user_version={_STAMPS[-1]}")


def encode(document):
    # Preserve the existing Python document semantics. SQLite may select scalar
    # fields through JSON5, but must never normalize a complete stored document.
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def filename(data_dir):
    return os.path.join(os.path.abspath(data_dir), FILENAME)


def discard_empty(data_dir):
    """Discard only an empty database marked by this layout's first start."""
    path = filename(data_dir)
    if not os.path.exists(path):
        return True
    if os.path.getsize(path) == 0 and not any(os.path.exists(path + suffix)
                                            for suffix in ('-wal', '-shm', '-journal')):
        os.unlink(path)  # A newly created file with no database bytes or sidecars.
        return True
    try:
        with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
            if db.execute("PRAGMA user_version").fetchone()[0] not in _STAMPS:
                return False
            if db.execute("SELECT 1 FROM sqlite_master").fetchone() and db.execute(
                    "SELECT EXISTS(SELECT 1 FROM kernels) OR EXISTS(SELECT 1 FROM pubs)"
                    " OR EXISTS(SELECT 1 FROM heads) OR EXISTS(SELECT 1 FROM erase_queue)").fetchone()[0]:
                return False
    except sqlite3.DatabaseError:
        return False
    for suffix in ("-wal", "-shm", "-journal", ""):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path + suffix)
    return True


@functools.lru_cache(maxsize=1)
def check_runtime():
    """Prove JSON5 scalar support before opening any authoritative database file."""
    probe = '{"key":"ok","n":[NaN,Infinity,-Infinity]}'
    try:
        with contextlib.closing(sqlite3.connect(':memory:')) as db:
            row = db.execute("SELECT json_valid(?,2),json_extract(?,'$.key'),"
                             "json_extract(?,'$.n[0]'),json_extract(?,'$.n[1]'),json_extract(?,'$.n[2]')",
                             (probe,) * 5).fetchone()
        if row != (1, 'ok', None, float('inf'), -float('inf')):
            raise ItemError('store_runtime', 'SQLite does not provide the required JSON5 scalar semantics.')
        if not hasattr(sqlite3, 'SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE'):
            raise ItemError('store_runtime', 'Python SQLite lacks supported checkpoint-on-close control.')
    except sqlite3.Error as exc:
        raise ItemError('store_runtime', 'This item store needs SQLite JSON5 and json_valid flags support.') from exc
    return sqlite3.sqlite_version


class _Rows:
    """One statement's results. It keeps its sqlite3 cursor to itself, because a cursor leads back to
    the native connection (the base ``sqlite3.Cursor.connection`` descriptor), where a statement could
    start that no block records."""
    __slots__ = ("_cur",)

    def __init__(self, cur):
        self._cur = cur

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()

    def fetchmany(self, *size):
        return self._cur.fetchmany(*size)

    def __iter__(self):                   # its rows: iter() of a cursor would hand out the cursor
        while (row := self._cur.fetchone()) is not None:
            yield row

    rowcount = property(lambda self: self._cur.rowcount)
    lastrowid = property(lambda self: self._cur.lastrowid)
    description = property(lambda self: self._cur.description)

    def close(self):
        self._cur.close()


class _Block:
    """What a block yields in place of the native connection. It offers only the calls the item
    store makes, plus the progress and trace hooks that tests measure SQL work with. Each statement's
    results come back as a :class:`_Rows`, and the handle records the cursor behind each one. When
    the outermost block on the store ends, it closes those cursors, clears both hooks and stops
    answering, so no statement started through it stays active and no hook outlives it. That matters
    because an active statement, such as a SELECT not read to its end, holds the WAL snapshot even in
    autocommit mode, where ``in_transaction`` stays false, and a kept connection would carry that
    snapshot into the next block."""

    def __init__(self, db):
        self._db, self._cursors = db, weakref.WeakSet()

    def _live(self):
        if self._db is None:
            raise sqlite3.ProgrammingError("The item-store block that made this handle has ended.")
        return self._db

    def _cursor(self):
        cur = self._live().cursor()
        self._cursors.add(cur)
        return cur

    def execute(self, sql, parameters=()):
        return _Rows(self._cursor().execute(sql, parameters))

    def executemany(self, sql, parameters):
        return _Rows(self._cursor().executemany(sql, parameters))

    def commit(self):
        self._live().commit()

    def rollback(self):
        self._live().rollback()

    @property
    def in_transaction(self):
        return self._live().in_transaction

    def set_progress_handler(self, handler, n):    # neither hook starts a statement
        self._live().set_progress_handler(handler, n)

    def set_trace_callback(self, callback):
        self._live().set_trace_callback(callback)

    def _end(self):
        db, self._db = self._db, None
        for cur in list(self._cursors):
            cur.close()
        db.set_progress_handler(None, 0)
        db.set_trace_callback(None)
        return db


def _file_ident(path):
    from ..statkey import inode_key
    try:
        return inode_key(os.stat(path))
    except OSError:
        return None


def _connect(data_dir, create=False, timeout=5, shared=False):
    """A native connection to the store. ``shared``: any thread may use it, one at a time under the
    caller's own lock (retirement_state's)."""
    check_runtime()
    path = filename(data_dir)
    if not create:
        require(data_dir)
    db = sqlite3.connect(path, timeout=timeout, isolation_level=None, check_same_thread=not shared)
    try:
        db.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA mmap_size=0")
        db.execute("PRAGMA synchronous=NORMAL")
        if create:
            # A first start, or a serve's start bringing a store's schema to this code's (_lay),
            # which its caller serializes under the layout lock.
            fresh = db.execute("SELECT 1 FROM sqlite_master").fetchone() is None
            if fresh:
                # Mark ownership before the schema transaction. A crash that rolls
                # its schema back still leaves a recognizable empty first start.
                db.execute(f"PRAGMA user_version={_STAMPS[-1]}")
                db.execute("PRAGMA journal_mode=WAL")
            if fresh or _behind(db):
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
                _lay(db)
                db.commit()
                db.execute("PRAGMA synchronous=NORMAL")
        if _version(db) != len(_STAMPS):
            raise ItemError("store_schema", _NEEDS_START)
        return db
    except BaseException:
        db.close()
        raise


def require(data_dir):
    """Refuse a data directory whose store has no database file."""
    if not os.path.isfile(filename(data_dir)):
        raise ItemError("store_missing", "The authoritative item database is missing.")


@contextlib.contextmanager
def empty():
    """A read-only connection to a store that holds nothing, for a read of a data directory no
    store was ever made in. It lives in memory, so the read leaves no file behind."""
    db = sqlite3.connect(":memory:", isolation_level=None)
    try:
        db.execute("BEGIN")
        _lay(db)
        db.commit()
        db.execute("PRAGMA query_only=ON")
        yield db
    finally:
        db.close()


@contextlib.contextmanager
def connection(data_dir, *, create=False):
    """Yield a :class:`_Block` on the store's native connection. A nested block on this thread gets
    its outer block's. An outermost block that holds the store's restore gate (items.reading and
    items.writing do) reuses the connection an :func:`operation` scope kept while the path still
    names the file it opened, and it leaves its connection to the scope when it ends cleanly outside
    a transaction. An outermost block without the gate opens its own connection and closes it at
    the end, because a restore could replace the file while it opens, so the file it holds is not
    known."""
    key = os.path.abspath(data_dir)
    active = getattr(_LOCAL, "active", None)
    if active is None:
        active = _LOCAL.active = {}
    if key in active:
        if create:                        # its block would lay or upgrade nothing
            raise ItemError("transaction_active", "Lay or upgrade a store's schema outside any open block on it.")
        yield active[key]
        return
    kept = getattr(_LOCAL, "kept", None)
    if kept is not None and not family.gate_held(key):
        kept = None
    cap = getattr(_LOCAL, "wait_cap", None)
    db, block, pid, clean = None, None, os.getpid(), False
    try:
        db, ident = kept.pop(key, (None, None)) if kept is not None else (None, None)
        if db is not None and (create or ident != _file_ident(filename(key))):
            db.close()                    # a store laid anew, or the path names another file now
            db = None
        if db is None:
            db = _connect(key, create, timeout=5 if cap is None else cap)
            if kept is not None:          # the gate keeps a restore from replacing the file meanwhile
                ident = _file_ident(filename(key))
        elif cap is not None:
            db.execute("PRAGMA busy_timeout=" + str(int(cap * 1000)))
        block = active[key] = _Block(db)
        yield block
        clean = True
    except sqlite3.DatabaseError as exc:
        code = getattr(exc, 'sqlite_errorcode', 0) & 255
        name = 'store_busy' if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) else 'store_unavailable'
        raise ItemError(name, f"The authoritative item database is unavailable: {exc}") from exc
    finally:
        if db is not None and os.getpid() == pid:
            active.pop(key, None)
            try:                          # its cursors close with it, so a kept one holds no snapshot
                if block is not None:
                    block._end()
                if cap is not None:       # a kept connection waits the 5 s again for its next block
                    db.execute("PRAGMA busy_timeout=5000")
            except sqlite3.Error:
                clean = False
            if (clean and kept is not None and kept is getattr(_LOCAL, "kept", None)
                    and ident is not None and not db.in_transaction):
                kept[key] = db, ident
            else:
                db.close()


@contextlib.contextmanager
def operation():
    """One request's or op's native connections: a connection that an outermost block opened under
    the store's restore gate is kept, outside any transaction, until the scope ends, so the
    operation's later gated blocks reuse it (:func:`connection`). Opening a connection (its files,
    the WAL index and five pragmas) costs more than a short read, and an operation makes dozens of
    them. A scope inside another is the outer one's. A kept connection still reads each later
    commit, because it holds no transaction and its blocks' cursors are closed, so no snapshot."""
    if getattr(_LOCAL, "kept", None) is not None:
        yield
        return
    kept, pid = {}, os.getpid()
    _LOCAL.kept = kept
    try:
        yield
    finally:
        if os.getpid() == pid:              # a forked child never closes its parent's connections
            if getattr(_LOCAL, "kept", None) is kept:
                _LOCAL.kept = None
            for db, _ident in kept.values():
                with contextlib.suppress(sqlite3.Error):
                    db.close()
            kept.clear()




@contextlib.contextmanager
def waiting_at_most(seconds):
    """Inside it, a block this thread opens on a store waits at most ``seconds`` (not 5 s) for
    another connection's lock, its opening included: a snapshot-only catalog's one deadline
    (items/views.py). A nested block keeps its outer block's wait."""
    before = getattr(_LOCAL, "wait_cap", None)
    _LOCAL.wait_cap = min(5.0, max(0.0, seconds))
    try:
        yield
    finally:
        _LOCAL.wait_cap = before


@contextlib.contextmanager
def _waiting(db, wait_s):
    """Bound how long one operation waits for other connections; None keeps the 5 s default."""
    previous = db.execute("PRAGMA busy_timeout").fetchone()[0]
    if wait_s is not None:
        db.execute("PRAGMA busy_timeout=" + str(max(0, int(wait_s * 1000))))
    try:
        yield db
    finally:
        if wait_s is not None:
            db.execute("PRAGMA busy_timeout=" + str(previous))


@contextlib.contextmanager
def transaction(data_dir, *, destructive=False, wait_s=None):
    """Serialize a metadata decision. Filesystem preparation precedes this context."""
    with connection(data_dir) as db, _waiting(db, wait_s), _write_transaction(db, destructive=destructive):
        yield db


def _log_slow(*steps):
    """Log each ``(what this thread did with the store's write lock, seconds)`` longer than SLOW_LOCK_S, in one
    line, so a store that was busy says who was slow. Each side logs its own line, because a waiter cannot
    see a holder in another process. A line has seconds and the code's own names, never a kernel, a project or a
    person. Call it once the lock is released, because the log may block; and it never raises, because the write it
    is about may have committed."""
    slow = [f"{did} {seconds:.1f} s" for did, seconds in steps if seconds > SLOW_LOCK_S]
    if slow:
        with contextlib.suppress(Exception):
            logging.getLogger(__name__).warning("Item store write lock: %s %s", _operation_here(), ", ".join(slow))


def _operation_here():
    """What this thread is doing, in the code's names: the op handler it runs, if any, and the nearest function
    outside the item store, as ``_op_recompile (recompile_persist._snapshot)``."""
    nearest = handler = None
    for frame, _line in traceback.walk_stack(sys._getframe()):
        module, name = frame.f_globals.get("__name__", ""), frame.f_code.co_name
        if module.startswith(__package__) or module == "contextlib":
            continue
        nearest = nearest or f"{module.rpartition('.')[2]}.{name}"
        if name.startswith(("_op_", "op_")) and not module.endswith((".op_worker", ".dispatch")):
            handler = name                # the outermost one: an op may call another's handler
    return f"{handler} ({nearest})" if handler else str(nearest)


@contextlib.contextmanager
def _write_transaction(db, *, destructive):
    if db.in_transaction:
        # An outer writer already owns the decision and its durability policy.
        # Upgrading NORMAL after BEGIN is unsupported by SQLite, so refuse it.
        if destructive and db.execute("PRAGMA synchronous").fetchone()[0] < 2:
            raise ItemError("transaction_mode", "A destructive operation needs an outer FULL transaction.")
        savepoint = "nested_" + uuid.uuid4().hex
        db.execute("SAVEPOINT " + savepoint)
        try:
            yield db
            db.execute("RELEASE " + savepoint)
        except BaseException:
            db.execute("ROLLBACK TO " + savepoint)
            db.execute("RELEASE " + savepoint)
            raise
        return
    if destructive:
        db.execute("PRAGMA synchronous=FULL")
    _LOCAL.writing = getattr(_LOCAL, "writing", 0) + 1
    asked, taken = time.monotonic(), None
    try:
        db.execute("BEGIN IMMEDIATE")
        taken = time.monotonic()
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        ended = time.monotonic()
        _LOCAL.writing -= 1
        if destructive:
            db.execute("PRAGMA synchronous=NORMAL")
        if taken is None:                 # its whole wait ran out
            taken = ended
        _log_slow(("waited", taken - asked), ("held it", ended - taken))


def writing_here() -> bool:
    """Whether this thread is inside a write transaction (items.write_block)."""
    return getattr(_LOCAL, "writing", 0) > 0


def peek(data_dir, sql, args=()):
    """One read that never waits (served_lifetimes.py): its rows, or None while a lock is held."""
    try:
        with contextlib.closing(sqlite3.connect(_uri(data_dir, "ro"), uri=True, timeout=0)) as db:
            return db.execute(sql, args).fetchall()
    except sqlite3.Error:
        return None


def state(data_dir):
    """A bounded cache token. Only erasure changes invalidate idle private bodies."""
    with connection(data_dir) as db:
        return db.execute("SELECT identity,generation,erase_generation FROM store_state WHERE singleton=1").fetchone()


def retirements(db):
    """``(store incarnation, retirement generation)`` read through ``db``."""
    return tuple(db.execute("SELECT identity,retirement_generation FROM store_state WHERE singleton=1").fetchone())


def retirement_state(data_dir):
    """The store incarnation and explicit data retirements, independent of payload replacement.
    The process reads it through one connection it keeps for the last store file it asked about
    (_WATCH), whichever thread asks, because opening one after the store's last connection closed
    rebuilds the WAL index from the WAL, about 28 ms for a 130 MB WAL, and a lane worker asks before
    every op (items.forget_retirements) and the serve before every MCP request (mcp_pages). The kept
    connection holds no transaction between reads, so it pins no snapshot and blocks no checkpoint,
    and asking about another store, or about one laid anew at the path, closes it first. A forked
    child opens its own and never closes its parent's: the child drops its copy, and forksafe.Owned
    then leaves it open."""
    key, ident = os.path.abspath(data_dir), _file_ident(filename(data_dir))
    with _WATCH_LOCK:
        kept_key, kept_ident, watch, pid = _WATCH.pop("kept", None) or (None, None, None, None)
        if watch is not None and pid != os.getpid():
            watch = None
        if watch is not None and (kept_key, kept_ident) != (key, ident):
            watch.obj.close()
            watch = None
        if ident is None:
            return None, 0
        try:
            watch = watch or forksafe.Owned(_connect(key, shared=True))
            row = retirements(watch.obj)
        except sqlite3.DatabaseError as exc:
            if watch is not None:
                watch.obj.close()
            raise ItemError("store_unavailable", f"The authoritative item database is unavailable: {exc}") from exc
        _WATCH["kept"] = key, ident, watch, os.getpid()
        return row


def note_retirement(db):
    """Record an explicit removal inside its owner's destructive metadata transaction."""
    db.execute("UPDATE store_state SET retirement_generation=retirement_generation+1 WHERE singleton=1")


def flush(data_dir, *, wait_s=None):
    """Certify this store's preceding commits, for shutdown and offline publication.

    The TRUNCATE checkpoint also retires deleted rows' bytes from the WAL file. It cannot
    finish while another connection still reads the WAL, so it then refuses with store_busy.
    Only the checkpoint takes wait_s, because while it waits for readers it holds the write
    lock and stalls every writer. In WAL mode a reader never delays the FULL commit."""
    with connection(data_dir) as db:
        if db.in_transaction:
            raise ItemError("transaction_active", "Finish the metadata transaction before flushing the store.")
        with _write_transaction(db, destructive=True):
            db.execute("UPDATE store_state SET generation=generation WHERE singleton=1")
        # The copy of the WAL's frames into the database file and its sync come first, in a PASSIVE checkpoint,
        # which takes no write lock. The TRUNCATE one below holds that lock for all it does, and a serve runs
        # this after every build, so its copy and sync stalled every writer: 56 to 115 ms (median, 320 ms at
        # most) on a loaded disk, and 0.4 to 2 ms once the frames were copied first.
        # PASSIVE never waits. What it leaves, behind a reader or another checkpoint, is the TRUNCATE's as before.
        db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        # SQLite can return busy immediately when a second publisher is
        # already checkpointing. Retry the checkpoint alone, giving SQLite
        # only the time left on the original deadline. A maintenance call
        # with wait_s=0 still makes exactly one attempt.
        budget = db.execute("PRAGMA busy_timeout").fetchone()[0] / 1000 if wait_s is None else wait_s
        deadline = time.monotonic() + budget
        delay = 0.001
        while True:
            started = time.monotonic()
            with _waiting(db, wait_s):
                blocked = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
            _log_slow(("checkpointed", time.monotonic() - started))
            if not blocked:
                return
            left = deadline - time.monotonic()
            if left <= 0:
                raise ItemError("store_busy", "An active metadata reader or checkpoint prevents "
                                "the store durability barrier.")
            time.sleep(min(delay, left))
            delay = min(delay * 2, 0.05)
            wait_s = max(0, deadline - time.monotonic())


def try_flush(data_dir):
    """Flush after committed FULL removals without waiting for readers, and say whether it finished.

    A reader that holds the old WAL frames only delays retiring their bytes, so this logs it, and
    the serve's maintenance tick and the next start retry it. It never raises, because its callers
    have already committed: a raw SQLite error, such as a busy write lock met on a connection the
    caller reuses (whose busy timeout is the caller's), is logged and answered False the same way."""
    try:
        flush(data_dir, wait_s=0)
    except (ItemError, sqlite3.Error) as exc:
        logging.getLogger(__name__).warning("Erasure certification remains pending in %s: %s", data_dir, exc)
        return False
    return True


def snapshot(data_dir):
    """Return JSON transport metadata and its token from the same read transaction."""
    with connection(data_dir) as db:
        nested = db.in_transaction
        if not nested:
            db.execute("BEGIN")
        try:
            metadata = {"schema": SCHEMA,
                    "kernels": [r[0] for r in db.execute("SELECT kernel FROM kernels ORDER BY kernel")],
                    "items": [{"name": name, "document": json.loads(document)}
                              for name, document in db.execute("SELECT name,document FROM pubs ORDER BY kind,iid")],
                    "heads": [{"kernel": kernel, "name": name, "document": json.loads(document)}
                              for kernel, name, document in db.execute("SELECT kernel,name,document FROM heads ORDER BY kernel,name")]}
            token = db.execute("SELECT identity,generation,erase_generation FROM store_state WHERE singleton=1").fetchone()
            return metadata, token
        finally:
            if not nested:
                db.rollback()


