"""Reading an old store's data and work pair without writing to it.

The old layout is the one every release before the item store wrote: the subject-graph database
``D/store/graph.sqlite`` with its content-addressed blobs, the JSON catalogs at ``D/`` (and their
projections under ``D/store/proj/``), each kernel's files and the payload directories. This module
answers what the old release's own readers would answer, and nothing it reads is ever opened for
writing. SQLite is the one exception to reading in place: opening a database in WAL mode may
create or change its ``-wal`` and ``-shm`` files, so the database and its log are copied into the
carry-over's scratch directory first and opened there.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
from typing import Dict, Iterator, List, Optional, Tuple

from ..nofollow import open_nofollow

# What a file too large for a catalog is taken to be: damage, reported, never parsed.
_MAX_CATALOG_BYTES = 1 << 30
_SHA = frozenset("0123456789abcdef")


class SourceError(RuntimeError):
    """The old pair cannot be read as an old store; ``code`` names why."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def lstat(path: str) -> Optional[os.stat_result]:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def data_file(old, rel, under: Optional[str] = None) -> Optional[str]:
    """The old data dir's plain file at ``rel`` (a path relative to D, never leaving it, and inside
    ``under`` when given), or None when it names none, names one elsewhere, or is not there."""
    if not isinstance(rel, str) or not rel:
        return None
    norm = os.path.normpath(rel)
    if os.path.isabs(norm) or norm.startswith(".") or (under and not norm.startswith(under + os.sep)):
        return None
    path = os.path.join(old.data, norm)
    return path if is_plain_file(path) else None


def is_plain_file(path: str) -> bool:
    st = lstat(path)
    return st is not None and stat.S_ISREG(st.st_mode)


def is_plain_dir(path: str) -> bool:
    st = lstat(path)
    return st is not None and stat.S_ISDIR(st.st_mode)


def read_bytes(path: str, cap: int = _MAX_CATALOG_BYTES) -> bytes:
    """A regular file's bytes, never through a symlink (FileNotFoundError when absent)."""
    fd = open_nofollow(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise SourceError("not_a_file", f"{path} is not a regular file")
        data = f.read(cap + 1)
    if len(data) > cap:
        raise SourceError("too_large", f"{path} is larger than {cap} bytes")
    return data


def read_json(path: str):
    """A JSON file's document, None when the file is absent (SourceError when it is not JSON)."""
    try:
        data = read_bytes(path)
    except FileNotFoundError:
        return None
    try:
        return json.loads(data)
    except ValueError as e:
        raise SourceError("bad_json", f"{path} is not JSON ({e})") from e


def walk_files(top: str, *, include_dirs: bool = False, prune=None) -> Iterator[Tuple[str, os.stat_result]]:
    """(path relative to ``top`` with "/" separators, lstat) of every entry under ``top`` that is
    not a directory, sorted, never following a symlink. Directories that cannot be read raise, and
    one ``prune(parts)`` says yes to (its path split) is neither listed nor read."""
    pending = [(top, '')]
    while pending:
        directory, prefix = pending.pop()
        # is_dir() follows a link even when os.walk will not descend into it. Classify
        # with lstat instead, so an external include's target is never consulted here.
        with os.scandir(directory) as entries:
            rows = [(entry.name, entry.stat(follow_symlinks=False)) for entry in entries]
        dirs = []
        for name, info in sorted(rows):
            rel = prefix + name
            if stat.S_ISDIR(info.st_mode):
                if prune is not None and prune(rel.split('/')):
                    continue
                dirs.append((name, rel + '/'))
                if include_dirs:
                    yield rel, info
            else:
                yield rel, info
        pending.extend((os.path.join(directory, name), rel) for name, rel in reversed(dirs))


class OldPair:
    """One old store's data dir and work dir, read as the old release reads them."""

    def __init__(self, data_dir: str, workdir: str, scratch: str):
        self.data = os.path.abspath(data_dir)
        self.work = os.path.abspath(workdir)
        self.scratch = scratch
        self._db: Optional[sqlite3.Connection] = None
        self._db_loaded = False

    # ---- what kind of pair this is ----------------------------------------------------------

    def check(self) -> None:
        """Refuse a pair that is not an old store's (``not_old_store``) or not readable."""
        for top in (self.data, self.work):
            if not is_plain_dir(top):
                raise SourceError("old_pair_missing", f"{top} is not a directory")
        stamp = os.path.join(self.data, "format.json")
        if lstat(stamp) is not None:
            raise SourceError("not_old_store", f"{self.data} is stamped with a layout "
                              "(format.json): it is not an old store")
        db = os.path.join(self.data, "store", "graph.sqlite")
        if not is_plain_file(db):
            # every old serve made its store at its first start; a data dir without one holds
            # nothing the old release kept, or is not a KernelScope data dir at all
            raise SourceError("not_old_store", f"{self.data} has no store/graph.sqlite: it is "
                              "not a CUDA Explorer data dir an old release used")

    # ---- the database -----------------------------------------------------------------------

    def db(self) -> sqlite3.Connection:
        """The old graph.sqlite, read from a copy of it and its write-ahead log."""
        if self._db_loaded:
            return self._db
        self._db_loaded = True
        src = os.path.join(self.data, "store", "graph.sqlite")
        os.makedirs(self.scratch, exist_ok=True)
        dst = os.path.join(self.scratch, "graph.sqlite")
        for suffix in ("", "-wal"):
            if is_plain_file(src + suffix):
                fd = open_nofollow(src + suffix, os.O_RDONLY)
                with os.fdopen(fd, "rb") as f, open(dst + suffix, "wb") as out:
                    shutil.copyfileobj(f, out)
        self._db = sqlite3.connect(dst)
        self._db.row_factory = sqlite3.Row
        return self._db

    def tables(self) -> set:
        return {r[0] for r in self.db().execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def rows(self, table: str, columns: str = "*", order: str = "rowid") -> List[sqlite3.Row]:
        if table not in self.tables():
            return []
        return list(self.db().execute(f"SELECT {columns} FROM {table} ORDER BY {order}"))

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    # ---- catalogs ---------------------------------------------------------------------------

    def catalog_path(self, name: str) -> str:
        """The file the old release's readers read for catalog ``name``
        (store/__init__.py:migrated_projection): the store's projection once the store says it is
        migrated, unless the catalog at D is newer, else the catalog at D."""
        proj = os.path.join(self.data, "store", "proj")
        p = os.path.join(proj, name)
        legacy = os.path.join(self.data, name)
        if is_plain_file(os.path.join(proj, ".migrated")) and is_plain_file(p):
            st_l, st_p = lstat(legacy), lstat(p)
            if not (st_l is not None and stat.S_ISREG(st_l.st_mode)
                    and st_l.st_mtime > st_p.st_mtime):
                return p
        return legacy

    def catalog(self, name: str, key: str) -> list:
        """The rows under ``key`` of catalog ``name`` (empty when it is absent)."""
        doc = read_json(self.catalog_path(name))
        if doc is None:
            return []
        rows = doc.get(key) if isinstance(doc, dict) else None
        if not isinstance(rows, list):
            raise SourceError("bad_catalog", f"{self.catalog_path(name)} has no {key!r} list")
        return rows

    def catalog_doc(self, name: str) -> dict:
        doc = read_json(self.catalog_path(name))
        if doc is not None and not isinstance(doc, dict):
            raise SourceError("bad_catalog", f"{self.catalog_path(name)} is not a JSON object")
        return doc or {}

    # ---- blobs ------------------------------------------------------------------------------

    def blob_path(self, sha) -> Optional[str]:
        """The store blob of ``sha`` when it is there and not tombstoned, else None."""
        if not (isinstance(sha, str) and len(sha) == 64 and set(sha) <= _SHA):
            return None
        if sha in self.tombstones():
            return None
        p = os.path.join(self.data, "store", "blobs", sha[:2], sha[2:])
        return p if is_plain_file(p) else None

    def tombstones(self) -> set:
        if not hasattr(self, "_tombstones"):
            self._tombstones = {r[0] for r in self.rows("tombstones", "blob_sha")}
        return self._tombstones

    def run_blobs(self) -> Dict[str, dict]:
        """{run id: {payload key: blob sha}} from the store's runs table."""
        out = {}
        for r in self.rows("runs", "id, blobs"):
            try:
                blobs = json.loads(r["blobs"]) if r["blobs"] else {}
            except (TypeError, ValueError):
                blobs = {}
            if isinstance(blobs, dict):
                out[r["id"]] = blobs
        return out

    def legacy_ptrs(self, kind: str) -> Dict[str, object]:
        """{name: document} of the store's legacy pointers of one kind, in insertion order."""
        out = {}
        if "legacy_ptrs" not in self.tables():
            return out
        for r in self.db().execute("SELECT name, doc FROM legacy_ptrs WHERE kind=? ORDER BY rowid",
                                   (kind,)):
            try:
                out[r["name"]] = json.loads(r["doc"]) if r["doc"] is not None else None
            except (TypeError, ValueError):
                out[r["name"]] = None
        return out
