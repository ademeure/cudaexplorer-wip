"""A run's payloads as ``payload`` items the run owns: its .h5 files
(role ``h5``), phased interval table (``phased``) and raw power series (``power_raw``), and bench
rows (``bench``), and the buffer table the Overview draws of it (``table``, a document alone,
serve/run/records.py:table_of). Each goes with its run and is created at the run's own time, so a payload written
later never renews the run. A saved .h5 copy (``h5_export``, from the "keep a server copy" button,
which is gone) is folded into ordinary run data by :func:`fold_saved_copies`.

A run's .h5 and power files are made before its run item exists, or after it: a held phase-A run
waits for its build's verify, a pending apply is never stored, and a single run's .h5 is written
once its row is. So they are first written as scratch under the kernel's work directory
(``W/<name>/runs/<file>``, the names they always had), and :func:`attach` (or a :class:`Pending`
made before the row, for a row that names the published path) moves a scratch file into its run's
payload item once the run is stored. A run that is never stored leaves only scratch, which a
person's size rule removes once nothing can store the run any more (serve/usage.py:scratch_tier).

A payload's id is fixed by its run, role and file (:func:`payload_id`), and every publish replaces
the one under that id in one step (``replace=True``), so two writers of one payload leave one of
theirs, never neither. Rows, replies and the page hold its reference (``items.ref``:
``items/payload/<id>/<file>``), which names the payload, not one publication of it, so an upgrade
that republishes the file keeps every reference valid; a reader opens it through ``items.resolve``.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import re
import shutil
import threading
from typing import Iterable, List, Optional

from .. import items
from . import run_items

KIND = "payload"
H5, H5_EXPORT, PHASED, POWER_RAW, BENCH, TABLE = ("h5", "h5_export", "phased", "power_raw", "bench",
                                                "table")
ROLES = (H5, H5_EXPORT, PHASED, POWER_RAW, BENCH, TABLE)
# a run's files, which the size rule may take with no run around them; bench rows are its timing
FILE_ROLES = (H5, PHASED, POWER_RAW)
# a run's power payloads (serve/power_store.py) and each one's file name after its run id
POWER_ROLES = (PHASED, POWER_RAW)
POWER_SUFFIX = {PHASED: ".phased.json.gz", POWER_RAW: ".power_raw.json.gz"}
# the roles published as bulk files (``items.role`` "payload"): a run's .h5. Its power payloads are
# results, not bulk files.
BULK_ROLES = (H5,)


def item_role(role: str) -> str:
    """The item role (``items.ROLES``) a payload of ``role`` is published with."""
    return "payload" if role in BULK_ROLES else "record"


def payload_id(rid: str, role: str, file: Optional[str]) -> str:
    """The id of run ``rid``'s ``role`` payload whose file is ``file``: one per run, role and file,
    so a later publish of it replaces it."""
    if file is None:
        return f"{rid}.{role}"
    return f"{rid}.{role}.{hashlib.sha256(file.encode('utf-8')).hexdigest()[:12]}"


def _meta(rid: str, role: str, file: Optional[str], extra: dict) -> dict:
    meta = {"run_id": rid, "role": role, **extra}
    if file is not None:
        meta["file"] = file
    return meta


def of_run(data_dir: str, rid: str, role: Optional[str] = None) -> List[dict]:
    """The run's payload items (of ``role``), oldest first."""
    if not run_items._valid_id(rid):
        return []
    return [d for d in items.list_items(data_dir, KIND, owner=("run", rid))
            if role is None or d["meta"].get("role") == role]


def of_kernel(data_dir: str, name: str, roles: Optional[Iterable[str]] = None) -> List[dict]:
    """The payload items of kernel ``name`` (of ``roles``), oldest first."""
    want = None if roles is None else set(roles)
    return [d for d in items.list_items(data_dir, KIND, kernel=name)
            if want is None or d["meta"].get("role") in want]


def newest(data_dir: str, rid: str, role: str, file: Optional[str] = None) -> Optional[dict]:
    got = [d for d in of_run(data_dir, rid, role)
           if file is None or d["meta"].get("file") == file]
    return got[-1] if got else None


def file_path(data_dir: str, doc: dict, *, directory: Optional[str] = None) -> str:
    """The payload's file, optionally in its already listed immutable publication directory.
    A replacement removes that unique directory, so an interrupted listing can only miss a
    removed file; it never reads a different publication with the old document."""
    if directory is not None:
        return items.publication_file(directory, doc["meta"]["file"])
    return items.path(data_dir, KIND, doc["id"], doc["meta"]["file"])


def ref(doc: dict) -> str:
    """A payload item's file as a reference relative to the data dir (the first read root,
    launch/roots.py), valid across replacements: what rows, replies and listings hold."""
    return items.ref(KIND, doc["id"], doc["meta"]["file"])


def owning_item(data_dir: str, path: str) -> Optional[dict]:
    """The live payload item whose file ``path`` is (its live publication's path, or its reference
    under the data dir), or None for any other path, a publication since replaced among them."""
    real = os.path.realpath(path)
    base = os.path.realpath(os.path.join(items.root(data_dir), KIND))
    rel = os.path.relpath(real, base)
    if rel.startswith(os.pardir) or os.sep not in rel:
        return None
    dname, fname = rel.split(os.sep, 1)
    iid, at, _nonce = dname.rpartition("@")
    try:
        doc = items.get(data_dir, KIND, iid if at else dname)
        if doc is None or doc["meta"].get("file") != fname or (
                at and os.path.realpath(file_path(data_dir, doc)) != real):
            return None
    except items.ItemError:
        return None
    return doc


def _move(src: str, dst: str) -> None:
    """Move a scratch file into a staged item (a copy when the two are on different filesystems)."""
    try:
        os.rename(src, dst)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        shutil.copyfile(src, dst, follow_symlinks=False)
        os.unlink(src)


_scratch_lock = threading.Lock()
_scratch_held = threading.local()
# the lock file's name, beside serve/power_store.py's artifact ledger, where it began
_SCRATCH_LOCK_NAME = "power_artifacts.jsonl.runs.lock"


@contextlib.contextmanager
def scratch_locked(data_dir: Optional[str]):
    """The lock over a workspace's scratch run files, across processes: a scratch file's move into
    its item (:class:`Pending`) and back takes it, as do the size rule's removal of scratch files,
    serve/power_store.py's moves and copies (``runs_locked``) and a background .h5 fetch's replace
    (serve/run_h5.py:_fetch_full), so a fetch never writes a moved or removed file back. A lock
    file of its own, held again by the same thread at no cost."""
    if not data_dir:
        yield
        return
    key = os.path.realpath(data_dir)
    held = getattr(_scratch_held, "roots", None)
    if held is None:
        held = _scratch_held.roots = set()
    if key in held:
        yield
        return
    import fcntl
    with _scratch_lock:
        fd = os.open(os.path.join(data_dir, _SCRATCH_LOCK_NAME),
                     os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            held.add(key)
            yield
        finally:
            held.discard(key)
            os.close(fd)


class Pending:
    """A scratch file on its way into run ``rid``'s payload item. Its reference (``ref``, data-dir
    relative) is fixed when it is made, so a row persisted afterwards can name it; it is
    published by :meth:`publish` once the run is stored, or put back by :meth:`abort`."""

    def __init__(self, data_dir: str, name: str, rid: str, role: str, src: str, **extra):
        st = os.lstat(src)
        if not os.path.isfile(src) or os.path.islink(src) or st.st_nlink != 1:
            raise items.ItemError("bad_item_file", f"{src} is not a plain scratch file")
        self.data_dir, self.src = data_dir, src
        fname = os.path.basename(src)
        self.stage = items.Stage(data_dir, KIND, payload_id(rid, role, fname),
                                 _meta(rid, role, fname, extra), name, ("run", rid), None,
                                 role=item_role(role))
        try:
            with scratch_locked(data_dir):
                _move(src, self.stage.file(fname))
        except BaseException:
            self.stage.close()
            raise
        self.staged = self.stage.file(fname)
        self.ref = self.stage.ref(fname)

    def publish(self) -> Optional[str]:
        """Publish it, in place of the run's earlier one of its role and file -> its reference, or
        None (the file back in scratch) when its run is not stored."""
        run = run_items.get(self.data_dir, self.stage.meta["run_id"])
        if run is None:
            self.abort()
            return None
        self.stage.created_ns = _created_ns(self.data_dir, self.stage.id)
        try:
            self.stage.publish(replace=True)
        except items.ItemError as e:
            self.abort()
            if e.code != "owner_gone":
                raise
            return None
        except BaseException:
            self.abort()
            raise
        self.stage.close()
        return self.ref

    def abort(self) -> None:
        """Put the file back in scratch and let the stage go."""
        with scratch_locked(self.data_dir):
            if os.path.isfile(self.staged) and not os.path.lexists(self.src):
                _move(self.staged, self.src)
        self.stage.close()


def _created_ns(data_dir: str, iid: str) -> Optional[int]:
    """A payload's creation time: the earlier publication's when it replaces one of the same id,
    else None, so it takes its own op's clock (``items.current_clock``). It is never its run's, which
    for a preset base's run is the bake's and would make a session's new payload past its TTL at
    once. It still goes when its run goes, since an item lives only while its owners do."""
    old = items.get(data_dir, KIND, iid)
    return old.get("created_ns") if old is not None else None


def attach(data_dir: str, name: str, rid: Optional[str], role: str, src: str,
           **extra) -> Optional[str]:
    """Move scratch file ``src`` into stored run ``rid``'s payload item -> its reference; None,
    leaving the scratch file, when the run is not stored (yet)."""
    if not rid or not os.path.isfile(src) or run_items.get(data_dir, rid) is None:
        return None
    return Pending(data_dir, name, rid, role, src, **extra).publish()


def publish_bytes(data_dir: str, name: str, rid: str, role: str, file: Optional[str],
                  data=None, *, unstored: bool = False, **extra) -> Optional[dict]:
    """Publish a payload of stored run ``rid`` from ``data`` (bytes, or a regular file to copy;
    no ``file`` for ``meta`` alone), in place of the run's earlier one of the same role and file
    -> its item, or None when the run is not stored. With ``unstored``, a run that is not stored
    (a held phase-A run, a pending apply) still gets it, as an item of kernel ``name`` alone, which
    goes with the kernel and by its own age."""
    run = run_items.get(data_dir, rid)
    if run is None and not unstored:
        return None
    files = {file: data} if file is not None else None
    for attempt in range(3):
        try:
            return items.publish(data_dir, KIND, payload_id(rid, role, file),
                                 _meta(rid, role, file, extra), files, kernel=name,
                                 owner=("run", rid) if run is not None else None,
                                 created_ns=_created_ns(data_dir, payload_id(rid, role, file)),
                                 replace=True, role=item_role(role))
        except items.ItemError as error:
            if error.code == "owner_gone":
                return None
            if error.code != "item_busy" or attempt == 2:
                raise
            # Unlike moved scratch stages, these inputs can prepare a fresh replacement after
            # another writer wins. Its old exact-publication selection must be captured again.


def h5_of(data_dir: str, name: str, file_id: str) -> Optional[dict]:
    """The newest ``h5`` payload of kernel ``name`` whose file is ``<file_id>.h5`` (a pair's a side
    has an id of its own, serve/pair_ops.py:_side_file_id)."""
    fname = file_id + ".h5"
    got = [d for d in of_kernel(data_dir, name, (H5,)) if d["meta"].get("file") == fname]
    return got[-1] if got else None


_COPY_FILE = re.compile(r"rn_[0-9a-f]{24}\.h5$")


def fold_saved_copies(data_dir: str) -> int:
    """Make every saved .h5 copy (role ``h5_export``) ordinary run data, which the size rules then
    prune like any run file: a copy whose run still
    has that .h5 just goes, and any other becomes that .h5, of its run when the run is stored and
    of its kernel alone when it is not. -> how many copies went. A crash between the two steps
    leaves a copy beside its .h5, which the next call removes."""
    from . import summaries
    gone = 0
    for iid, *_row in summaries.payload_rows(data_dir, H5_EXPORT):
        doc = items.get(data_dir, KIND, iid)
        meta, name = (doc or {}).get("meta") or {}, (doc or {}).get("kernel")
        rid, fname = meta.get("run_id"), meta.get("file")
        if not (rid and fname and name):
            continue
        # a copy is <kernel>__<file id>.h5, where a pair's side has a file id of its own (the
        # kernel in the name may not be the one a carried copy is filed under)
        m = _COPY_FILE.search(fname)
        file = m.group(0) if m else rid + ".h5"
        try:
            if items.get(data_dir, KIND, payload_id(rid, H5, file)) is None:
                # the run as it is now: a held run copied before it was stored owns its file since
                stored = run_items.get(data_dir, rid) is not None
                items.publish(data_dir, KIND, payload_id(rid, H5, file), _meta(rid, H5, file, {}),
                              {file: file_path(data_dir, doc)}, kernel=name,
                              owner=("run", rid) if stored else None,
                              created_ns=doc.get("created_ns"), role=item_role(H5))
            gone += len(items.remove(data_dir, [(KIND, doc["id"])], retire_readers=False))
        except (OSError, items.ItemError):
            continue                        # its run went meanwhile, or the next start retries
    return gone
