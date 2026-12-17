"""The router's half of the torch-extension build cache (:mod:`kernelbox.harness_ext_cache`):
the per-workspace store and one dispatch's session. The store is on the task-store volume, so
its file work runs inside the task-store gate and its commit outside it (volume_gate.py)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from rsi_core.io import atomic_write_bytes, atomic_write_text

from .harness_ext_cache import (
    CONFIG_FIELD, DEPS_JSON_MAX, ENTRIES_MAX, ENTRY_OVERHEAD, OUT_MAX_PER_ITEM, SHIP_MAX_ENTRIES,
    SPILL_IN, SPILL_OUT, _HEX64, _clamp_count, _deps, _read_regular, canonical,
)
from .volume_gate import GATE

def _h32(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def workspace_id(client_key: str) -> str:
    """A workspace's store directory, ``<token>/<workspace>``: the token's agent
    id and the whole key, each hashed (an agent id may be ``..``). Sub-clients of
    a token share one byte cap."""
    return f"{_h32(client_key.split('/', 1)[0])}/{_h32(client_key)}"


_WS_REL = re.compile(r"[0-9a-f]{32}(/[0-9a-f]{32})?\Z")


class ExtCacheStore:
    """``<root>/<workspace>/<key>.so`` plus ``index.json``, written by the router under a thread
    lock and an ``flock`` per workspace. Every write deletes ``.so`` files the index lacks (lost
    updates on a Modal Volume), so the caps count every file; ``commit`` follows each change."""

    def __init__(self, root, *, max_bytes: int, entry_max_bytes: int,
                 ship_bytes: int, ttl_s: float, commit=None, clock=time.time,
                 max_entries: int = ENTRIES_MAX, total_bytes: "int | None" = None):
        self.root = Path(root)
        # Workspace and token share max_bytes; total_bytes caps every tenant.
        self.total_bytes = int(total_bytes) if total_bytes is not None else 8 * int(max_bytes)
        self.max_bytes = min(int(max_bytes), self.total_bytes)
        self.entry_max_bytes = int(entry_max_bytes)
        self.ship_bytes = int(ship_bytes)
        self.ttl_s = float(ttl_s)
        self.max_entries = int(max_entries)
        self.commit = commit
        self.clock = clock
        self._locks: dict = {}
        self._locks_lock = threading.Lock()
        self._swept_at = 0.0

    @contextlib.contextmanager
    def _locked(self, ws: str, blocking: bool = True):
        """Thread lock plus flock; nonblocking False means a busy eviction victim."""
        with self._locks_lock:
            lock = self._locks.setdefault(ws, threading.Lock())
        if not lock.acquire(blocking=blocking):
            yield False
            return
        try:
            d = self._dir(ws)
            d.mkdir(parents=True, exist_ok=True)
            fd = os.open(d / ".lock", os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                try:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                except BlockingIOError:
                    yield False
                    return
                except (ImportError, OSError):
                    pass                     # a filesystem without flock: the thread lock only
                yield True
            finally:
                os.close(fd)
        finally:
            lock.release()

    def _usage(self, rel: str) -> dict:
        try:
            raw = json.loads((self._dir(rel) / "usage.json").read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {k: v for k, v in raw.items()
                if isinstance(k, str) and re.fullmatch(r"[0-9a-f]{32}", k) and isinstance(v, dict)
                and isinstance(v.get("bytes"), int) and isinstance(v.get("used_at"), (int, float))}

    def _save_usage(self, rel: str, usage: dict) -> None:
        atomic_write_text(self._dir(rel) / "usage.json", canonical(usage), fsync=False)

    def _inside(self, rel: str) -> bool:
        """``rel`` is a real directory of the store: no component a link."""
        root = os.path.realpath(self.root)
        path = self.root
        for part in rel.split("/"):
            path = path / part
            if os.path.islink(path):
                return False
        return os.path.realpath(path) == os.path.join(root, *rel.split("/"))

    def _remove(self, rel: str) -> bool:
        """Remove only unlocked workspace/token directories; hold every child lock."""
        if not _WS_REL.match(rel) or not self._inside(rel) or not self._dir(rel).is_dir():
            return False
        with contextlib.ExitStack() as stack:
            if not stack.enter_context(self._locked(rel, blocking=False)):
                return False
            if "/" not in rel:
                try:
                    children = [c.name for c in self._dir(rel).iterdir()
                                if c.is_dir() and re.fullmatch(r"[0-9a-f]{32}", c.name)]
                except OSError:
                    return False
                for c in children:
                    if not stack.enter_context(self._locked(f"{rel}/{c}", blocking=False)):
                        return False
            shutil.rmtree(self._dir(rel), ignore_errors=True)
            return True

    def _evict_lru(self, parent: str, usage: dict, keep: str, cap: int) -> int:
        """Drop ``parent``'s least recently used children (not ``keep``) until under ``cap``."""
        n = 0
        total = sum(v["bytes"] for v in usage.values())
        for child, row in sorted(usage.items(), key=lambda kv: kv[1]["used_at"]):
            if total <= cap:
                break
            if child == keep:
                continue
            rel = f"{parent}/{child}" if parent else child
            if self._remove(rel):
                total -= row["bytes"]
                usage.pop(child, None)
                n += 1
        return n

    def _account(self, ws: str, now: float) -> int:
        """Account the saved index and evict LRU under the token lock, so a slow finish
        cannot overwrite newer totals."""
        tok, wsname = ws.split("/", 1)
        evicted = 0
        with self._locked(tok):
            ws_bytes = sum(self.charge(v) for v in self._load(ws).values())
            usage = self._usage(tok)
            usage[wsname] = {"bytes": int(ws_bytes), "used_at": now}
            evicted += self._evict_lru(tok, usage, wsname, self.max_bytes)
            tok_bytes = sum(v["bytes"] for v in usage.values())
            self._save_usage(tok, usage)
        with self._locked(""):
            usage = self._usage("")
            usage[tok] = {"bytes": int(tok_bytes), "used_at": now}
            evicted += self._evict_lru("", usage, tok, self.total_bytes)
            self._save_usage("", usage)
        return evicted

    def _dir(self, ws: str) -> Path:
        return self.root / ws

    def _load(self, ws: str) -> dict:
        try:
            idx = json.loads((self._dir(ws) / "index.json").read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        rows = idx.get("entries") if isinstance(idx, dict) else None
        if not isinstance(rows, dict):
            return {}
        out = {}
        for k, v in rows.items():
            if isinstance(k, str) and _HEX64.match(k) and isinstance(v, dict) \
                    and isinstance(v.get("sha256"), str) and isinstance(v.get("bytes"), int):
                deps = _deps(v.get("deps", {}))
                if deps is not None:
                    out[k] = dict(v, deps=deps)
        return out

    def _save(self, ws: str, rows: dict) -> None:
        d = self._dir(ws)
        d.mkdir(parents=True, exist_ok=True)
        atomic_write_text(d / "index.json", canonical({"v": 1, "entries": rows}), fsync=False)

    def _drop(self, ws: str, rows: dict, key: str) -> None:
        rows.pop(key, None)
        try:
            (self._dir(ws) / f"{key}.so").unlink()
        except OSError:
            pass

    def _orphans(self, ws: str, rows: dict) -> int:
        """Delete unindexed .so and stale temporary files so caps count all bytes."""
        n = 0
        try:
            names = os.listdir(self._dir(ws))
        except OSError:
            return 0
        for f in names:
            stale_tmp = f.endswith(".tmp") and f.startswith(".")
            orphan = f.endswith(".so") and f[:-3] not in rows
            if stale_tmp or orphan:
                try:
                    os.unlink(self._dir(ws) / f)
                    n += orphan
                except OSError:
                    pass
        return n

    def _expire(self, ws: str, rows: dict) -> int:
        now = self.clock()
        old = [k for k, v in rows.items()
               if now - float(v.get("used_at") or 0) > self.ttl_s]
        for k in old:
            self._drop(ws, rows, k)
        return len(old)

    @staticmethod
    def charge(row: dict) -> int:
        return int(row["bytes"]) + len(canonical(row.get("deps") or {})) + ENTRY_OVERHEAD

    def _commit(self) -> None:
        if self.commit is not None:
            try:
                self.commit()
            except Exception:                            # noqa: BLE001 — logged by the hook
                pass

    def ship(self, client_key: str) -> dict:
        """The workspace's most recently used entries within the ship cap, each sha-checked (bad
        ones deleted): ``{entries, refused, evicted}``."""
        ws = workspace_id(client_key)
        with GATE.inside():
            got = self._ship(ws)
        if got["refused"] or got["evicted"]:
            self._commit()
        return got

    def _ship(self, ws: str) -> dict:
        if not self._dir(ws).is_dir():
            return {"entries": [], "refused": 0, "evicted": 0}
        with self._locked(ws):
            rows = self._load(ws)
            evicted = self._expire(ws, rows)
            refused = 0
            picked, total = [], 0
            for key, row in sorted(rows.items(),
                                   key=lambda kv: -float(kv[1].get("used_at") or 0)):
                if len(picked) >= SHIP_MAX_ENTRIES:
                    break
                if total + row["bytes"] > self.ship_bytes:
                    continue
                data = _read_regular(str(self._dir(ws) / f"{key}.so"), row["bytes"])
                if data is None or len(data) != row["bytes"] \
                        or hashlib.sha256(data).hexdigest() != row["sha256"]:
                    self._drop(ws, rows, key)
                    refused += 1
                    continue
                picked.append({"key": key, "sha256": row["sha256"], "bytes": row["bytes"],
                               "deps": row["deps"], "data": data})
                total += row["bytes"]
            if refused or evicted:
                self._save(ws, rows)
        return {"entries": picked, "refused": refused, "evicted": evicted}

    def _entry(self, e: dict):
        """Validate a router input once before either persistence path."""
        data, key = e.get("data"), e.get("key")
        deps = _deps(e.get("deps", {}))
        if deps is None or len(canonical(deps)) > DEPS_JSON_MAX:
            return None
        if not (isinstance(data, (bytes, bytearray)) and data
                and isinstance(key, str) and _HEX64.match(key)
                and len(data) <= self.entry_max_bytes
                and hashlib.sha256(data).hexdigest() == e.get("sha256")):
            return None
        return key, data, deps

    def _write_entry(self, ws, rows, e, entry, now):
        """Under the workspace lock, publish bytes before indexing their identity."""
        key, data, deps = entry
        atomic_write_bytes(self._dir(ws) / f"{key}.so", bytes(data), fsync=False)
        if now is None:
            now = self.clock()
        rows[key] = {"sha256": e["sha256"], "bytes": len(data),
                     "name": str(e.get("name") or "")[:128], "deps": deps,
                     "stored_at": now, "used_at": now}

    def put(self, client_key: str, e: dict, closed=None) -> bool:
        """Store one checked entry; finish applies caps and commits the dispatch."""
        ws = workspace_id(client_key)
        entry = self._entry(e)
        if entry is None:
            return False
        with GATE.inside(), self._locked(ws):
            if closed is not None and closed.is_set():
                return False
            rows = self._load(ws)
            # Preserve put's timestamp after byte publication.
            self._write_entry(ws, rows, e, entry, None)
            self._save(ws, rows)
        return True

    def finish(self, client_key: str, *, hit_keys, new: list, put: int = 0) -> dict:
        """Mark ``hit_keys`` used, store ``new`` (re-checked), evict past the caps and commit
        (also for :meth:`put` entries) -> ``{stored, evicted, bytes}``."""
        ws = workspace_id(client_key)
        with GATE.inside():
            stored, evicted, total, changed = self._finish(ws, hit_keys, new)
        if changed or evicted or put:
            self._commit()
        return {"stored": stored, "evicted": evicted, "bytes": total}

    def _finish(self, ws: str, hit_keys, new: list) -> tuple:
        stored = evicted = 0
        with self._locked(ws):
            rows = self._load(ws)
            now = self.clock()
            changed = False
            for key in hit_keys:
                if key in rows:
                    rows[key]["used_at"] = now
                    changed = True
            for e in new:
                entry = self._entry(e)
                if entry is not None:
                    self._write_entry(ws, rows, e, entry, now)
                    stored += 1
                    changed = True
            evicted += self._expire(ws, rows)
            total = sum(self.charge(v) for v in rows.values())
            for key, row in sorted(rows.items(),
                                   key=lambda kv: float(kv[1].get("used_at") or 0)):
                if total <= self.max_bytes and len(rows) <= self.max_entries:
                    break
                total -= self.charge(row)
                self._drop(ws, rows, key)
                evicted += 1
            orphans = self._orphans(ws, rows)
            if changed or evicted or orphans:
                self._save(ws, rows)
        evicted += self._account(ws, self.clock())
        self._sweep_idle()
        return stored, evicted, total, changed or orphans

    def _sweep_idle(self) -> None:
        """Bounded hourly token TTL sweep; active workspace use expires its own entries."""
        now = self.clock()
        if now - self._swept_at < 3600:
            return
        self._swept_at = now
        with self._locked(""):
            usage = self._usage("")
            old = [t for t, v in usage.items() if now - v["used_at"] > self.ttl_s][:64]
            for tok in old:
                if self._remove(tok):
                    usage.pop(tok, None)
            if old:
                self._save_usage("", usage)


def store_from_settings(settings, task_store, *, commit=None) -> "ExtCacheStore | None":
    """``<task_store>/ext_cache`` when ``harness_ext_cache`` is on and a
    task store exists, else None."""
    if getattr(settings, "harness_ext_cache", "off") != "on" or not task_store:
        return None
    root = Path(task_store).expanduser() / "ext_cache"
    with GATE.inside():
        root.mkdir(parents=True, exist_ok=True)
    return ExtCacheStore(
        root, max_bytes=settings.harness_ext_cache_max_bytes,
        entry_max_bytes=settings.harness_ext_cache_entry_max_bytes,
        ship_bytes=settings.harness_ext_cache_ship_bytes,
        ttl_s=settings.harness_ext_cache_ttl_s, commit=commit,
        total_bytes=settings.harness_ext_cache_total_bytes)


class DispatchSession:
    """One run_harness dispatch's cache work in the router."""

    def __init__(self, store: ExtCacheStore, client_key: str, *,
                 gpu_type: "str | None" = None):
        self.store = store
        self.client_key = client_key
        self.gpu_type = gpu_type
        self.shipped: list = []
        self.refused = 0
        self.evicted = 0
        self.config: "dict | None" = None

    def prepare(self) -> dict:
        """Pick the entries to ship; the payload's router config."""
        got = self.store.ship(self.client_key)
        self.shipped = got["entries"]
        self.refused += got["refused"]
        self.evicted += got["evicted"]
        import secrets
        self.config = {"role": "router", "gpu_type": self.gpu_type,
                       "nonce": secrets.token_hex(16),
                       "entry_max": self.store.entry_max_bytes,
                       "in": {e["key"]: {"sha256": e["sha256"], "bytes": e["bytes"],
                                         "deps": e["deps"]}
                              for e in self.shipped}}
        return dict(self.config)

    def upload(self, volume) -> None:
        """Put the shipped entries in the dispatch's spill volume; a failure leaves them out."""
        if not self.shipped:
            return
        import io
        try:
            with volume.batch_upload() as batch:
                for e in self.shipped:
                    batch.put_file(io.BytesIO(e["data"]), f"/{SPILL_IN}/{e['key']}.so")
        finally:
            for e in self.shipped:      # the router keeps no body past the upload
                e.pop("data", None)

    def collect(self, results: list, reader, *, run_reads=None, gate=None) -> None:
        """:meth:`_collect`, never raising: on failure results carry the router's counts only."""
        try:
            self._collect(results, reader, run_reads=run_reads, gate=gate)
        except Exception:                                # noqa: BLE001
            try:
                self.unreported(results)
            except Exception:                            # noqa: BLE001
                pass

    def _collect(self, results: list, reader, *, run_reads=None, gate=None) -> None:
        """Validate offered bytes, store them and publish router-owned counts; ``run_reads``
        owns the reading policy and ``gate`` runs before each RPC."""
        rows, hit_keys = [], []
        child = {"hits": 0, "misses": 0, "skipped": 0, "refused": 0}
        skip_why: dict = {}
        nonce = (self.config or {}).get("nonce")
        for r in results:
            ec = r.get("ext_cache") if isinstance(r, dict) else None
            if not isinstance(ec, dict):
                continue
            if not nonce or ec.get("nonce") != nonce:
                # Ignore cache claims from containers this dispatch did not configure.
                skip_why["not read: the container did not answer the cache"] = 1
                continue
            for k in child:
                child[k] += _clamp_count(ec.get(k))
            hk = ec.get("hit_keys")
            hit_keys.extend(k for k in (hk if isinstance(hk, list) else [])[:64]
                            if isinstance(k, str) and _HEX64.match(k))
            why = ec.get("skip_why")
            if isinstance(why, dict):
                for k, v in list(why.items())[:16]:
                    skip_why[str(k)[:120]] = skip_why.get(str(k)[:120], 0) + _clamp_count(v)
            out = ec.get("out")
            rows.extend(row for row in (out if isinstance(out, list) else [])[:OUT_MAX_PER_ITEM]
                        if isinstance(row, dict))
        closed = threading.Event()
        counted = []                    # one item per entry put, appended by the reader

        def read_and_put(row):
            """Fetch and store one build at once: one body per reader, and an
            abandoned reader stores nothing."""
            got = self._fetch(row, reader, gate)
            if got is None or closed.is_set():
                return False
            if gate is not None:
                gate()
            try:
                ok = self.store.put(self.client_key, got, closed=closed)
            except Exception:                            # noqa: BLE001
                return False
            if ok:
                counted.append(1)
            return ok
        thunks = [(lambda row=row: read_and_put(row)) for row in rows]
        if thunks:
            try:
                if run_reads is not None:
                    run_reads(thunks)
                else:
                    for t in thunks:
                        t()
            except Exception as exc:                     # noqa: BLE001 — busy, late, cancelled
                skip_why[f"not stored: {type(exc).__name__}"[:120]] = 1
        closed.set()
        stored = len(counted)
        try:
            # Any offered build means a commit: a put still in the workspace lock when
            # closed was set lands before finish takes that lock, after `stored`.
            done = self.store.finish(self.client_key, hit_keys=hit_keys, new=[],
                                     put=bool(thunks))
        except Exception:                                # noqa: BLE001
            done = {"stored": 0, "evicted": 0, "bytes": None}
        block = dict(child, refused=child["refused"] + self.refused,
                     stored=stored, evicted=done["evicted"] + self.evicted,
                     bytes=done["bytes"])
        if skip_why:
            block["skip_why"] = dict(list(skip_why.items())[:16])
        for r in results:
            if isinstance(r, dict):
                r["ext_cache"] = dict(block)

    def _fetch(self, row, reader, gate=None) -> "dict | None":
        if not isinstance(row, dict):
            return None
        key, sha, n = row.get("key"), row.get("sha256"), row.get("bytes")
        deps = _deps(row.get("deps", {}))
        if not (isinstance(key, str) and _HEX64.match(key) and isinstance(sha, str)
                and _HEX64.match(sha) and isinstance(n, int) and not isinstance(n, bool)
                and 0 < n <= self.store.entry_max_bytes and deps is not None):
            return None
        rel = f"{SPILL_OUT}/{key}.so"
        if gate is not None:
            gate()                          # raises: a cancelled or late caller reads nothing
        try:
            if reader.size(rel) != n:
                return None
        except Exception:                                # noqa: BLE001
            return None
        if gate is not None:
            gate()
        try:
            data = reader.fetch(rel, n)
        except Exception:                                # noqa: BLE001
            return None
        if len(data) != n or hashlib.sha256(data).hexdigest() != sha:
            return None
        return {"key": key, "sha256": sha, "name": row.get("name"), "deps": deps, "data": data}

    def unreported(self, results: list) -> None:
        """Failed before results: the router's own counts only."""
        for r in results or []:
            if isinstance(r, dict):
                r["ext_cache"] = {"hits": 0, "misses": 0, "skipped": 0,
                                  "refused": self.refused, "stored": 0,
                                  "evicted": self.evicted, "bytes": None}


def payloads_for_dispatch(items: list, session: "DispatchSession | None") -> list:
    """Payloads as sent: a caller's ``CONFIG_FIELD`` removed and this
    session's config in its place."""
    out = []
    for it in items:
        if isinstance(it, dict):
            it = {k: v for k, v in it.items() if k != CONFIG_FIELD}
            if session is not None and session.config is not None:
                it[CONFIG_FIELD] = dict(session.config)
        out.append(it)
    return out


def ext_cache_stats(results) -> dict:
    """The envelope's ``ext_cache``: the first result's block (every
    item carries the same counts)."""
    for r in results or []:
        if isinstance(r, dict) and isinstance(r.get("ext_cache"), dict):
            return dict(r["ext_cache"])
    return {}

