"""Durable state for the rate limiters and the tracker: the value envelope, a
SQLite key-value store for local runs (Modal passes modal.Dict handles), and
``_Persister``, which writes off the request path."""
import asyncio
import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


log = logging.getLogger("kbox.mcp")


def _persist_pop_best_effort(persistence, key, label: str) -> None:
    if persistence is None:
        return
    try:
        persistence.pop(key)
    except KeyError:
        pass
    except Exception as exc:
        log.warning("%s persist pop failed for %s: %s", label, key, exc)


def _persistence_rows(persistence, label):
    # A failed read loses its row only.
    try:
        keys = list(persistence.keys())
    except Exception as exc:
        log.warning("%s restore: keys() failed: %s", label, exc)
        return
    for key in keys:
        try:
            raw = persistence.get(key)
        except KeyError:
            continue
        except Exception as exc:
            log.warning("%s restore: get(%s) failed: %s", label, key, exc)
            continue
        yield key, raw


class _Persister:
    """Write-through mirrors off the event loop (Modal Dict calls block), for
    state whose authority is in memory; past ``pending_max`` a write is dropped."""

    def __init__(self, threads: int = 4, pending_max: int = 256):
        self._executor = ThreadPoolExecutor(
            max_workers=max(2, threads), thread_name_prefix="kbox-mcp-persist")
        self._pending_max = max(8, pending_max)
        self._pending = 0
        self._lock = threading.Lock()

    def submit(self, label: str, fn, *args, **kwargs) -> bool:
        """-> False when the write was dropped (backlog at cap, or the executor refused it).
        Where no event loop runs (a worker thread) it runs inline."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._start(label, fn, args, kwargs, inline=True)
        return self._start(label, fn, args, kwargs, inline=False)

    def queue(self, label: str, fn, *args, handover: bool = False) -> bool:
        """``submit``, but on the executor's threads even off the event loop. With ``handover``
        the calling job ends right after and gives the new one its place in the backlog, so the
        cap never refuses it. -> False when dropped (at the cap, or once shut down)."""
        return self._start(label, fn, args, {}, inline=False, capped=not handover)

    def _start(self, label: str, fn, args, kwargs, *, inline: bool, capped: bool = True) -> bool:
        with self._lock:
            if capped and self._pending >= self._pending_max:
                log.warning("%s dropped: persistence executor backlog at cap %d",
                            label, self._pending_max)
                return False
            self._pending += 1

        def _call():
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                log.warning("%s failed: %s: %s", label, type(exc).__name__, exc)
            finally:
                with self._lock:
                    self._pending -= 1

        if inline:
            _call()
            return True
        try:
            self._executor.submit(_call)
        except Exception as exc:
            with self._lock:
                self._pending -= 1
            log.warning("%s submit failed: %s: %s", label, type(exc).__name__, exc)
            return False
        return True

    def close(self) -> None:
        self._executor.shutdown(wait=False)


def _persist_best_effort(persister, label: str, fn, *args, **kwargs) -> None:
    if persister is not None:
        persister.submit(label, fn, *args, **kwargs)
        return
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        log.warning("%s failed: %s: %s", label, type(exc).__name__, exc)


# Stored values are {"_v": version, "data": value}; bump the version whenever
# a stored shape changes: a mismatch is dropped on restore.
_PERSISTENCE_SCHEMA_VERSION = 1


def _wrap_persistence_value(data: object) -> dict:
    return {"_v": _PERSISTENCE_SCHEMA_VERSION, "data": data}


def _unwrap_persistence_value(raw: object) -> object | None:
    """The data, or None (a drop). A legacy unwrapped dict passes through."""
    if not isinstance(raw, dict):
        return None
    if "_v" in raw:
        if raw["_v"] == _PERSISTENCE_SCHEMA_VERSION:
            return raw.get("data")
        return None
    return raw


class _SQLiteKVStore:
    """modal.Dict's small key-value surface over SQLite, so local state survives a restart."""

    def __init__(self, db_path: Path, namespace: str):
        self.db_path = Path(db_path).expanduser().resolve()
        self.namespace = namespace
        self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # the tracker's rows hold callers' error text, so the database is this user's alone
        fd = os.open(self.db_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path, check_same_thread=False, timeout=30.0)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            # SQLite gives a new -wal and -shm the database's mode, but a pair an older start
            # left keeps its own
            for side in ("-wal", "-shm"):
                try:
                    os.chmod(f"{self.db_path}{side}", 0o600)
                except FileNotFoundError:
                    pass
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS kv ("
                "namespace TEXT NOT NULL, "
                "key TEXT NOT NULL, "
                "value TEXT NOT NULL, "
                "updated_ts REAL NOT NULL, "
                "PRIMARY KEY(namespace, key))")
            self._conn.commit()

    def keys(self):
        with self._lock:
            rows = self._conn.execute(
                "SELECT key FROM kv WHERE namespace = ?",
                (self.namespace,),
            ).fetchall()
        return [row[0] for row in rows]

    def _lookup(self, key, default, *, remove=False):
        key = str(key)
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM kv WHERE namespace = ? AND key = ?",
                (self.namespace, key),
            ).fetchone()
            if row is None:
                return default
            if remove:
                self._conn.execute(
                    "DELETE FROM kv WHERE namespace = ? AND key = ?",
                    (self.namespace, key),
                )
                self._conn.commit()
        return json.loads(row[0])

    def get(self, key, default=None):
        return self._lookup(key, default)

    def put(self, key, value):
        self[str(key)] = value

    def pop(self, key, default=None):
        return self._lookup(key, default, remove=True)

    def __getitem__(self, key):
        marker = object()
        value = self.get(key, marker)
        if value is marker:
            raise KeyError(key)
        return value

    def __setitem__(self, key, value):
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"))
        with self._lock:
            self._conn.execute(
                "INSERT INTO kv(namespace, key, value, updated_ts) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(namespace, key) DO UPDATE SET "
                "value = excluded.value, updated_ts = excluded.updated_ts",
                (self.namespace, str(key), raw, time.time()),
            )
            self._conn.commit()

    def __delitem__(self, key):
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM kv WHERE namespace = ? AND key = ?",
                (self.namespace, str(key)),
            )
            self._conn.commit()
        if cur.rowcount == 0:
            raise KeyError(key)

    def __contains__(self, key):
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM kv WHERE namespace = ? AND key = ?",
                (self.namespace, str(key)),
            ).fetchone()
        return row is not None


def _local_persistence_handles(path: str | os.PathLike | None):
    if not path:
        return {}
    db_path = Path(path).expanduser()
    return {
        "tracker_persistence": _SQLiteKVStore(db_path, "tracker"),
        "rate_limiter_persistence": _SQLiteKVStore(db_path, "rate_limiter"),
        # Never the GPU bucket's rows.
        "storage_rate_limiter_persistence": _SQLiteKVStore(
            db_path, "storage_rate_limiter"),
    }
