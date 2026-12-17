"""Runs as items.

A stored run is a ``run`` item: its id is the run id, its ``kernel`` the row's ``artifact`` and its
``meta`` the run's rindex row. A later review or verdict on a run is a ``runnote`` the run owns, whose
``meta.fields`` the rindex view merges into the row where it stands. Every payload of a run (its .h5
files, interval table, raw power series, saved .h5 copies and bench rows) is a ``payload`` item the run
owns (items/run_payloads.py), so it goes with the run.

``D/rindex.json`` is a view (items/views.py:VIEWS): :func:`render_rindex` lays the rows out in
publication order, byte for byte as ``json.dumps({"schema", "runs"}, indent=2)`` does. A view refresh
imports this module in every process that publishes a run, so it imports little.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import threading
from typing import Dict, Iterable, List, Optional

from rsi_core import forksafe

from .. import items
from ..nofollow import open_nofollow
from ..statkey import inode_key       # at the top: _private_after_fork runs in a forked child

RINDEX_SCHEMA = "lineinfo-split/rindex@1"
FAILED_FULL_FILE = "full.json"


def _valid_id(rid) -> bool:
    try:
        items.check_id(rid)
    except items.ItemError:
        return False
    return True


def get(data_dir: str, rid) -> Optional[dict]:
    """A copy of the run item ``rid`` (its item.json), or None when no such run is stored."""
    if not _valid_id(rid):
        return None
    return items.get(data_dir, "run", rid)


def stored(data_dir: str, rid) -> bool:
    return get(data_dir, rid) is not None


def merge_notes(item: dict, notes: Dict[str, List[dict]]) -> dict:
    """The run's row with its notes' fields merged in, oldest note first."""
    row = item["meta"]
    for n in notes.get(item["id"], ()):
        fields = (n.get("meta") or {}).get("fields")
        if isinstance(fields, dict):
            row = {**row, **fields}
    return row


def notes_of(data_dir: str, rids: Iterable[str]) -> Dict[str, List[dict]]:
    """The notes of the runs ``rids`` only, as :func:`_notes` groups them: the index names a
    run's notes by their owner, so no other run's notes are read."""
    from ..items.lookups import owned_documents
    out: Dict[str, List[dict]] = {}
    for note in owned_documents(data_dir, "runnote", "run", rids):
        out.setdefault(note["owner"]["id"], []).append(note)
    return out


def row(data_dir: str, rid) -> Optional[dict]:
    """The stored row of run ``rid`` as the rindex view shows it (a copy), or None. Only that
    run and its own notes are read."""
    it = get(data_dir, rid)
    return None if it is None else merge_notes(it, notes_of(data_dir, (rid,)))


def kernel_rows(data_dir: str, kernel: str) -> List[dict]:
    """The rows of ``kernel``'s runs (the run items whose ``kernel`` is ``kernel``) exactly as the
    rindex view lays them out, in its order, read from the index by kernel, so the cost is that
    kernel's runs and notes, never the store's."""
    runs = items.list_items(data_dir, "run", kernel=kernel)
    notes = notes_of(data_dir, (it["id"] for it in runs))
    return [merge_notes(it, notes) for it in runs]


def kernel_of(entry: dict) -> Optional[str]:
    """The kernel a run belongs to: its ``artifact``, which a caller may give as the kernel's name
    or as its artifact file (``<name>.json``, a focus build's ``<name>.focus-<tok>.json``),
    normalised here, the one place, to the kernel's name, which its family hold and its delete
    know it by."""
    art = entry.get("artifact")
    if not (isinstance(art, str) and art):
        return None
    if art.endswith(".json"):
        from ..versions import alias_kernel
        return alias_kernel(art)
    return art


def publish_note(data_dir: str, rid: str, fields: dict) -> dict:
    """Attach ``fields`` (a review, a verdict) to stored run ``rid``: the rindex view merges them
    into its row in place. A run that is not stored refuses (``run_not_stored``)."""
    run = get(data_dir, rid)
    if run is None:
        raise items.ItemError("run_not_stored", f"run {rid!r} is not stored; a note never "
                                                "precedes its run")
    nid = "nt_" + os.urandom(12).hex()
    return items.publish(data_dir, "runnote", nid, {"run_id": rid, "fields": dict(fields)},
                         kernel=run.get("kernel"), owner=("run", rid),
                         created_ns=run.get("created_ns"))


_PERSIST_HELD = forksafe.fresh(threading.local())
_PERSIST_FDS = {}


@contextlib.contextmanager
def _persist_lock(data_dir: str):
    # one run persist at a time per data dir, so a keep test and the replace it guards are one step
    key = os.path.realpath(data_dir)
    held = getattr(_PERSIST_HELD, "roots", None)
    if held is None:
        held = _PERSIST_HELD.roots = set()
    if key in held:
        yield
        return
    ldir = os.path.join(data_dir, ".views")
    os.makedirs(ldir, exist_ok=True)
    fd = open_nofollow(os.path.join(ldir, "run-persist.lock"), os.O_RDWR | os.O_CREAT, 0o644)
    born = os.getpid()
    _PERSIST_FDS[fd] = inode_key(os.fstat(fd))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        held.add(key)
        yield
    finally:
        if os.getpid() == born:
            held.discard(key)
            _PERSIST_FDS.pop(fd, None)
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def publish_run(data_dir: str, entry: dict, keep=None,
                created_ns: Optional[int] = None) -> Optional[dict]:
    """Publish ``entry`` (a run row with its ``id``) as the run item -> its item.json, or None when
    ``keep``, asked of the row stored under the id now (None for none), says to leave that row.
    ``created_ns`` is the run's own time when the op storing it is a later one (a held phase-A
    run's verify); None takes the running op's clock.

    Re-persisting an id replaces the stored run, with what it owns, in one step (a failure leaves
    the old one whole), so its row moves to the end of the view."""
    rid = items.check_id(entry["id"])
    with _persist_lock(data_dir):
        cur = get(data_dir, rid)
        if keep is not None and keep(merge_notes(cur, notes_of(data_dir, (rid,)))
                                     if cur is not None else None):
            return None
        return items.publish(data_dir, "run", rid, entry, kernel=kernel_of(entry),
                             created_ns=created_ns, replace=True)


# ---- the rindex view --------------------------------------------------------------------------

_HEAD = ('{\n  "schema": ' + json.dumps(RINDEX_SCHEMA) + ',\n  "runs": [\n').encode("utf-8")
_TAIL = b"\n  ]\n}"
_SEPARATOR = b",\n"
def encode_row(row: dict) -> bytes:
    """One row as ``json.dumps(doc, indent=2)`` lays it out inside ``runs`` (four spaces deeper)."""
    text = json.dumps(row, indent=2)
    return "\n".join("    " + ln for ln in text.split("\n")).encode("utf-8")


def render_rindex(data_dir: str) -> Optional[bytes]:
    """Render one native snapshot, reusing only immutable nonce-keyed row encodings."""
    from ..items.views import encoding
    with encoding(data_dir, 'run') as encode:
        with items.reading(data_dir) as db:
            outer = db.in_transaction
            if not outer:
                db.execute('BEGIN')
            try:
                runs = db.execute("SELECT iid,name,document FROM pubs WHERE kind='run' ORDER BY published_ns,iid").fetchall()
                notes_raw = db.execute("SELECT owner_id,name,document FROM pubs WHERE kind='runnote' "
                                       "AND owner_kind='run' ORDER BY published_ns,iid").fetchall()
            finally:
                if not outer:
                    db.rollback()
        notes, signatures = {}, {}
        for rid, name, raw in notes_raw:
            notes.setdefault(rid, []).append(json.loads(raw))
            signatures.setdefault(rid, []).append(name)
        rows = [encode((name,tuple(signatures.get(rid, ()))),
                       lambda raw=raw: encode_row(merge_notes(json.loads(raw), notes)))
                for rid,name,raw in runs]
        return _HEAD + _SEPARATOR.join(rows) + _TAIL if rows else None


# ---- what retention must keep -----------------------------------------------------------------

def bookmarked_cubins(data_dir: str, states=None, shas=()) -> Dict[str, Optional[str]]:
    """Human/shared bookmark protection for only the requested version or cubin candidates.

    ``{state: its cubin sha or None}`` of the starred states among ``states`` and the versions of ``shas``, each
    answered on its own (bookmark_keys.selected: a star in any kernel's positions head), so which other candidates
    are asked never changes a candidate's answer. The positions heads themselves confirm the stars, so an idle
    cache cannot preserve a removed bookmark. A state starred in several kernels keeps the cubin sha any of them
    reads, whatever their order.
    """
    from ..items import bookmark_keys
    from ..marks import bookmarked_in
    from ..versions import descriptor_of
    out, confirmed = {}, {}
    for kernel, vid, _indexed_sha in bookmark_keys.selected(data_dir, states, shas):
        if kernel not in confirmed:
            confirmed[kernel] = bookmarked_in(data_dir, kernel, people_only=True)
        if vid not in confirmed[kernel]:
            continue
        try:
            desc = descriptor_of(data_dir, vid, kernel=kernel)
        except Exception:                       # noqa: BLE001 - an unreadable version keeps no sha
            desc = None
        sha = ((desc or {}).get("hashes") or {}).get("cubin_sha256")
        if isinstance(sha, str) or vid not in out:
            out[vid] = sha if isinstance(sha, str) else None
    return out


def bookmarked_states(data_dir: str, states=None) -> set:
    return set(bookmarked_cubins(data_dir, states))


def _measured_bookmarked(row: dict, marks: dict) -> bool:
    """Did the run measure a bookmarked state: by state, by cubin, or by unpatched version?
    Read generously: keeping one run too many is the safe side of retention."""
    if not marks:
        return False
    measured = row.get("measured_version_id")
    if isinstance(measured, str):
        return measured in marks
    sha = row.get("cubin_sha256")
    if isinstance(sha, str) and sha in {s for s in marks.values() if s}:
        return True
    return row.get("version_id") in marks and row.get("patch_id") in (None, 0) \
        and row.get("stack_version") in (None, "original", "p0")


def protection_guard(data_dir: str, run_ids: Iterable[str]):
    """Capture protection inputs before judging victims; check them in final removal metadata.

    Other kernels may publish new runs freely. Only a bookmark move, a note change or one of
    these exact runs changing invalidates the decision.
    """
    run_ids = tuple(dict.fromkeys(run_ids))
    protected = protected_run_ids(data_dir,run_ids)
    nonces = {rid:items.publication_name(data_dir,'run',rid) for rid in run_ids}
    def unchanged():
        return (all(items.publication_name(data_dir,'run',rid) == nonce for rid,nonce in nonces.items())
                and protected_run_ids(data_dir,run_ids) <= protected)
    return unchanged


def _stored_runs(data_dir: str, run_ids) -> Dict[str, dict]:
    """``{run id: its item.json}`` of the stored runs among ``run_ids``, as :func:`get` reads each, in one read of the
    store and one query for each 500 ids, so a workspace's every run costs no read of the store apiece."""
    ids = [rid for rid in run_ids if _valid_id(rid)]
    out: Dict[str, dict] = {}
    with items.reading(data_dir) as db:
        for at in range(0, len(ids), 500):
            group = ids[at:at + 500]
            out.update((iid, json.loads(document)) for iid, document in db.execute(
                "SELECT iid,document FROM pubs WHERE kind='run' AND iid IN (" + ",".join("?" * len(group)) + ")",
                group))
    return out


def protected_run_ids(data_dir: str, run_ids: Iterable[str], bookmarks: bool = True) -> set:
    """The stored runs among ``run_ids`` whose evidence retention must keep: a verdict or a review
    in its row, or (with ``bookmarks``) a run of a bookmarked state."""
    run_ids = tuple(dict.fromkeys(run_ids))
    notes = notes_of(data_dir, run_ids)
    stored = _stored_runs(data_dir, run_ids)
    out, candidates = set(), {}
    for rid in run_ids:
        it = stored.get(rid)
        if it is None:
            continue
        r = merge_notes(it, notes)
        if r.get("acceptance") is not None or r.get("review") is not None:
            out.add(rid)
            continue
        if bookmarks and any(isinstance(r.get(field), str)
                             for field in ("measured_version_id", "cubin_sha256", "version_id")):
            candidates[rid] = r
    if candidates:
        states = {r.get(field) for r in candidates.values()
                  for field in ("measured_version_id", "version_id")
                  if isinstance(r.get(field), str)}
        shas = {r["cubin_sha256"] for r in candidates.values()
                if not isinstance(r.get("measured_version_id"), str)
                and isinstance(r.get("cubin_sha256"), str)}
        marks = bookmarked_cubins(data_dir, states, shas)
        out.update(rid for rid, row in candidates.items() if _measured_bookmarked(row, marks))
    return out


def _private_after_fork():
    # at the fork, because it closes the child's copies of the persist locks' files
    for fd, identity in tuple(_PERSIST_FDS.items()):
        with contextlib.suppress(OSError):
            if inode_key(os.fstat(fd)) == identity:
                os.close(fd)
    _PERSIST_FDS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_private_after_fork)
