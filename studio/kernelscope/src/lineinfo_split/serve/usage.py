"""The size rule of retention personal.

A person's logical data bytes are measured when its supervisor requests maintenance.
Native row and payload charges come from items.logical_total. Authored files, local
derivatives and other retained files are measured outside request threads, from the
one owned store after its operation. The files a build makes again go first, outside the open kernel
(``WorkspaceUsage._free_made_again``), then old runs and captures, with the scratch files of
runs that nothing can store any more, protecting the open kernel's newest run and every head's
version. Full workspaces refuse growth while reads and deletes remain available.

A workspace in a likely person's group (section 10) shares its limit with the group's other
workspaces, so its front decides how far removal goes: the backend lists its candidates
(``plan``), removes its own candidates at or below the cutoff the front sends, and is full only
when the front says so (``set_pool``).
"""

from __future__ import annotations

import json
import os
import re
import threading
from rsi_core import forksafe
import time
from typing import Iterable, List, Optional, Tuple

from types import SimpleNamespace

MIB = 1024 * 1024
# the size rule's first tier, oldest first (section 5, item 1)
FIRST_KINDS = ("run", "runnote", "capture", "compare", "failed")
# a first-tier candidate that is no item: the scratch files of a run nothing can store any more,
# named "<kernel>/<run id>"
SCRATCH = "scratch"
# rounds of removal one pass makes before it says the workspace is full
_ROUNDS = 8
_VERSION_ID_RE = re.compile(r"v_[0-9a-f]{24}(?:\.[0-9a-f]{12})?")


# ---- measuring ----------------------------------------------------------------------------------

def _tree_bytes(path: str) -> int:
    """The bytes of every file under ``path`` (links and their targets not followed)."""
    try:
        st = os.lstat(path)
    except OSError:
        return 0
    if not os.path.isdir(path) or os.path.islink(path):
        return st.st_size
    total = 0
    for d, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(d, f)).st_size
            except OSError:                        # gone, or in a directory it cannot read
                pass
    return total


def kernel_bytes(data_dir: str, workdir: str, name: str) -> int:
    """The bytes kernel ``name``'s own files take: its work directory, its heads directory and its
    current and phase-A artifacts (ITEM_STORE.md section 1, item 3). Proportional to that one
    kernel's files. serve/space.py:report splits the same files into parts."""
    total = _tree_bytes(os.path.join(workdir, name)) + _tree_bytes(os.path.join(data_dir, "heads", name))
    for f in (name + ".json", name + ".fast.json"):
        try:
            total += os.lstat(os.path.join(data_dir, f)).st_size
        except FileNotFoundError:
            pass
    return total


def all_kernels(data_dir: str, workdir: str) -> List[str]:
    """Every kernel name with own files in a workspace: its work directories and its artifacts.
    A walk of the owned workspace's top level during maintenance."""
    from .. import items
    names = set(items.heads.kernels(data_dir))
    try:
        entries = os.listdir(workdir)
    except OSError:
        entries = []
    names.update(name for name in entries
                 if not name.startswith(".") and os.path.isdir(os.path.join(workdir, name)))
    return sorted(name for name in names if items.family.kernel_ok(name) and not name.startswith("."))


def workspace_bytes(data_dir: str, workdir: str, kernels: Iterable[str]) -> int:
    """Workspace files outside items, views and the kernels already counted: the projects' files,
    and everything else (uploads, drafts, settings, views and bounded operational directories),
    which belongs to the person too. The supervisor requests measurement outside HTTP request
    threads. serve/space.py:report splits the same files into parts. Of the pending runs' snapshots
    (serve/run_snapshots.py) only the volume returns their follow jobs keep count: the rest are
    hard links to the kernels' files, which count already, and two small pickles, and each
    snapshot goes when its run ends."""
    from .run_snapshots import STORE, returns_dirs
    names = set(kernels)
    from ..items.database import FILENAME
    data_skip = {"items", "heads", *(FILENAME + suffix for suffix in ("", "-wal", "-shm", "-journal"))}
    data_skip.update(name + suffix for name in names for suffix in (".json", ".fast.json"))
    total = 0
    for root, skip in ((data_dir, data_skip), (workdir, names | {STORE})):
        try:
            entries = os.listdir(root)
        except OSError:
            continue
        total += sum(_tree_bytes(os.path.join(root, name)) for name in entries if name not in skip)
    total += sum(_tree_bytes(where) for where in returns_dirs(workdir))
    # Older workers and direct library callers can have compiler scratch beside the workspace.
    # It has the same owner and lifetime; the current private worker keeps it beneath workdir.
    from .. import toolbox
    work = os.path.realpath(workdir)
    scratch = toolbox.workspace_tmp_path(workdir)
    for path in (scratch, scratch + ".locks"):
        if os.path.commonpath((work, os.path.realpath(path))) != work:
            total += _tree_bytes(path)
    return total


def _newest_ns(path: str) -> int:
    """When the newest file below ``path`` was last written, in ns since the epoch (0 for none), reached through no
    link."""
    newest = 0
    for d, dirs, files in os.walk(path):
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
        for f in files:
            try:
                newest = max(newest, os.lstat(os.path.join(d, f)).st_mtime_ns)
            except OSError:
                pass
    return newest


def measure_files(data_dir: str, workdir: str) -> Tuple[dict, int]:
    """The files the size rule counts beside the item store: each kernel's own bytes by name,
    and the bytes of the workspace's other files. A walk of the whole workspace but its items."""
    known = {n: kernel_bytes(data_dir, workdir, n) for n in all_kernels(data_dir, workdir)}
    return known, workspace_bytes(data_dir, workdir, known)


# ---- the size rule ------------------------------------------------------------------------------

def _doc_bytes(doc: dict) -> int:
    files = doc.get("files")
    return sum(v for v in files.values() if isinstance(v, int)) if isinstance(files, dict) else 0


def _newest_run(docs: Iterable[dict], kernel: Optional[str]) -> Optional[str]:
    """The id of the open kernel's newest run, which the size rule keeps."""
    best = None
    for d in docs:
        if d.get("kind") == "run" and kernel and d.get("kernel") == kernel:
            key = (d.get("published_ns") or 0, d.get("id") or "")
            if best is None or key > best[0]:
                best = (key, d.get("id"))
    return best[1] if best else None


def first_tier(data_dir: str, workdir: Optional[str] = None) -> List[dict]:
    """Runs, notes, captures, comparisons and failed runs, oldest first. A run file no stored run
    owns (a folded saved copy, items/run_payloads.py:fold_saved_copies) is one too, so nothing
    escapes the limit, unless another item or a head names it, and so are the scratch files in
    ``workdir`` of each run nothing can store any more (:func:`scratch_tier`). An item still being
    written has no row, so it is never listed. A run still being made has scratch files and no row,
    so it may be listed, and its removal checks again under its kernel's hold
    (:func:`_remove_scratch`). The open kernel's newest run and what it keeps are listed too, and
    the rule and the plan pass them over (``_kept``)."""
    from .. import items
    docs = [dict(d, _publication=path) for kind in FIRST_KINDS
            for d, path in items.list_located(data_dir, kind)]
    docs += [dict(d, _publication=path) for d, path in items.list_located(data_dir, "payload")
             if first_tier_doc(data_dir, d)]
    if workdir is not None:
        docs += scratch_tier(data_dir, workdir)
    return sorted(docs, key=lambda d: (d.get("created_ns") or 0, d.get("published_ns") or 0,
                                       d.get("id") or ""))


def first_tier_doc(data_dir: str, d: dict) -> bool:
    """Whether the item document ``d`` is a first-tier candidate (:func:`first_tier`): a run, a note, a capture, a
    comparison or a failed run, or a run file no stored run owns that nothing names."""
    from ..items.run_payloads import FILE_ROLES
    if d.get("kind") in FIRST_KINDS:
        return True
    return (d.get("kind") == "payload" and not d.get("owner") and (d.get("meta") or {}).get("role") in FILE_ROLES
            and not _named(data_dir, d))


def _named(data_dir: str, doc: dict, after: int = 0) -> bool:
    """Whether another item's document or a head names a loose payload, by id, reference or file.
    Only the documents published above rowid ``after`` are read, and every head."""
    from ..items import summaries
    texts = [doc["id"], (doc.get("meta") or {}).get("file") or doc["id"]]
    return bool(summaries.named_anywhere(data_dir, "payload", {doc["id"]: texts}, after=after))


# ---- scratch files of runs nothing can store ----------------------------------------------------

def _scratch_files(workdir: str, kernel: str, names=None) -> dict:
    """The scratch files in ``W/<kernel>/runs`` (a run's .h5 and power files,
    serve/power_store.py) by the run they belong to, as ``{run id: {file name: (bytes, mtime
    ns)}}``: every file there, or only those of ``names``. A pair's side .h5 belongs to the pair
    (its ``pair_id``). A linked kernel or runs directory is never this workspace's."""
    import stat
    from .power_store import payload_kind
    from .run_h5 import _written
    runs_dir = os.path.join(workdir, kernel, "runs")
    if os.path.islink(os.path.join(workdir, kernel)) or os.path.islink(runs_dir):
        return {}
    try:
        names = os.listdir(runs_dir) if names is None else names
    except OSError:
        return {}
    runs: dict = {}
    for fn in names:
        got = payload_kind(fn)
        if got is None:
            continue
        path = os.path.join(runs_dir, fn)
        try:
            st = os.lstat(path)
        except OSError:                          # gone since the listing, or never there
            continue
        if stat.S_ISREG(st.st_mode):
            run = (_written(path)[1] if got[1] == "h5" else None) or got[0]
            runs.setdefault(run, {})[fn] = (st.st_size, st.st_mtime_ns)
    return runs


def _unstorable(data_dir: str, workdir: str, kernel: str, runs: dict) -> dict:
    """Of ``runs`` (kernel ``kernel``'s scratch files by run, :func:`_scratch_files`), those that
    nothing can store any more, which the size rule may remove. A run can still be stored while it
    has a row, which its files join, and while a held phase-A record waits for its build
    (serve/phase_a_runs.py:held_runs). A request on the kernel may also be storing the run it is
    making, so a removal holds the kernel's family exclusively and asks again
    (:func:`_remove_scratch`). That hold is no proof for an early run, whose thread may hold no
    lease of the family, so a run whose op still marks its files in flight
    (serve/run_h5.py:in_flight) keeps them too. When the marks cannot be read, nothing goes."""
    from ..items import run_items
    from .phase_a_runs import held_runs
    from .power_store import payload_kind
    from .run_h5 import _in_flight
    if not runs:
        return {}
    try:
        flying = _in_flight(workdir)
    except OSError:
        return {}
    held = held_runs(workdir, kernel, runs)
    return {run: files for run, files in runs.items()
            if run not in held and not ({run, *(payload_kind(fn)[0] for fn in files)} & flying)
            and not run_items.stored(data_dir, run)}


def _scratch_doc(kernel: str, run: str, files: dict) -> dict:
    return {"kind": SCRATCH, "id": f"{kernel}/{run}", "kernel": kernel, "run": run,
            "files": sorted(files), "created_ns": min(m for _b, m in files.values()),
            "newest_ns": max(m for _b, m in files.values()), "bytes": sum(b for b, _m in files.values())}


def scratch_tier(data_dir: str, workdir: str) -> List[dict]:
    """One first-tier candidate (``kind`` SCRATCH) per run whose scratch files nothing can store
    any more, aged by its oldest file. One listing of each kernel's runs directory. Without these,
    nothing but deleting the kernel would remove them, because the two-run .h5 rule
    (serve/run_h5.py:_prune) leaves power files alone."""
    out = []
    for kernel in all_kernels(data_dir, workdir):
        out += [_scratch_doc(kernel, run, f) for run, f in
                _unstorable(data_dir, workdir, kernel, _scratch_files(workdir, kernel)).items()]
    return out


def _remove_scratch(data_dir: str, workdir: str, doc: dict, stop=None,
                    before_ns: Optional[int] = None, doubt: Optional[set] = None) -> Optional[int]:
    """Remove the scratch files of the run that candidate ``doc`` names if nothing can store it
    still, judged again for that run alone under its kernel's exclusive family hold -> the bytes
    freed, or None when they stay. With ``before_ns`` (an age rule's cutoff) they also stay, all of
    them, when one was written at or after it, as a request fetching a file of an old run writes
    one since the listing. FamilyBusy when a request holds the kernel. A KernelBox series
    the run still had to copy is deleted uncopied (serve/power_store.py:note_reaped), under the
    power store's runs lock, so a copy reading it now never writes the file back. That lock comes
    first and the family hold never waits, because a copy holds the lock while it waits for the
    family of a stored run. With ``doubt`` a set, a file whose delete is refused stays, named there
    as ``(space.UNDELETED, path)``, and the others go; without it the refusal raises. When every
    delete is refused nothing went, so the run's files are not gone and it is not noted reaped: None.
    The owner's free judges its scratch groups in batches of its own
    (serve/space.py:_free_scratch), under the same two holds."""
    from .. import items
    from .power_store import KINDS, note_reaped, payload_path, runs_locked
    kernel, run = doc["kernel"], doc["run"]
    # the files listed, and the run's own names, for a series a copy wrote since
    names = set(doc["files"]) | {run + ".h5"} | {payload_path("", run, kind) for kind in KINDS}
    with runs_locked(data_dir), \
            items.family.exclusive(data_dir, [kernel], what="the size rule", wait_s=0):
        mine = {r: f for r, f in _scratch_files(workdir, kernel, sorted(names)).items() if r == run}
        files = _unstorable(data_dir, workdir, kernel, mine).get(run)
        if not files or (stop is not None and stop()):
            return None
        if before_ns is not None and max(mtime for _size, mtime in files.values()) >= before_ns:
            return None                             # young again: the run's files go together, later
        freed, refused = 0, 0
        for fn, (size, _mtime) in files.items():
            path = os.path.join(workdir, kernel, "runs", fn)
            try:
                os.unlink(path)
            except FileNotFoundError:
                continue
            except OSError:
                if doubt is None:
                    raise
                from .space import UNDELETED     # space imports this module
                doubt.add((UNDELETED, path))
                refused += 1
                continue
            freed += size
        if refused == len(files):
            return None
        note_reaped(data_dir, [run])
    return freed


def _closure_kernels(taken: dict) -> set:
    """The kernels a removal that takes ``taken`` (``items.ref_index.removal``) reaches."""
    return {kernel for kernel, _size in taken.values()}


def _under_run(data_dir: str, taken: dict, keep: Optional[str]) -> bool:
    """True when a removal that takes ``taken`` reaches the protected newest run ``keep``: the run
    itself, or an item it owns, such as its comparison naming an older item. The size rule keeps
    such an item while that run is the newest, and the plan leaves it out."""
    from ..items import ref_index
    return keep is not None and not ref_index.owned_tree(data_dir, ("run", keep)).isdisjoint(taken)


def _named_versions(data_dir: str) -> Optional[set]:
    """Every version id any kernel's head names (current, aliases, positions, actors...), or None
    when a head cannot be read, so nothing is judged unnamed on a guess. The rule reads them under
    a version's hold and inside its removal's write, so they come from one query."""
    import sqlite3
    from .. import items
    try:
        with items.reading(data_dir) as db:
            documents = [row[0] for row in db.execute("SELECT document FROM heads")]
    except (sqlite3.Error, items.ItemError, UnicodeDecodeError):
        return None                              # a head that cannot even be fetched keeps all
    named = set()
    for document in documents:
        try:
            named.update(_VERSION_ID_RE.findall(json.dumps(json.loads(document))))
        except ValueError:                       # an unreadable head keeps all
            return None
    return named


def _names_version(named: Optional[set], doc: dict) -> bool:
    """Whether ``named`` (``_named_versions``) holds version ``doc``'s id or its content id, which
    counts only when it is text. True when the heads could not be read."""
    content = (doc.get("meta") or {}).get("id")
    return named is None or doc.get("id") in named or (isinstance(content, str) and content in named)


def _head_names(data_dir: str, doc: dict) -> bool:
    """Whether any kernel's head names version ``doc`` now, as second_tier reads them."""
    return _names_version(_named_versions(data_dir), doc)


def second_tier(data_dir: str, open_kernel: Optional[str], docs: Optional[List[dict]] = None) -> List[dict]:
    """Versions no head names, of kernels other than the open one, oldest first. None when a head
    cannot be read, so nothing is judged unnamed on a guess. ``docs`` is every version's document
    with its ``_publication`` when the caller has read them already."""
    from .. import items
    if docs is None:
        docs = [dict(d, _publication=path) for d, path in items.list_located(data_dir, "version")]
    # every kernel's heads, as remove_oldest reads them: a head may name another kernel's version
    # (an agent copy on its base's), and a plan that missed it named one the rule never removes
    named = _named_versions(data_dir)
    if named is None:
        return []
    out = [d for d in docs if d.get("kernel") != open_kernel and isinstance(d.get("kernel"), str)
           and not _names_version(named, d)]
    return sorted(out, key=lambda d: (d.get("created_ns") or 0, d.get("id") or ""))


def _root_document(data_dir: str, doc: dict) -> dict:
    from .. import items
    seen = set()
    while doc.get("owner"):
        owner = doc["owner"]
        ref = owner["kind"], owner["id"]
        if ref in seen:
            raise ValueError("a quota candidate has a cyclic owner chain")
        seen.add(ref)
        doc = items.get(data_dir, *ref)
        if doc is None:
            return {}
    return doc


def _kept(data_dir: str, open_kernel: Optional[str]) -> set:
    """Every item whose removal would reach the open kernel's newest run, found once by walking
    back from that run (``items.ref_index.reaching``), so a long chain of comparisons ending there
    is not walked again for each of its members."""
    from .. import items
    from ..items import ref_index
    keep = _newest_run(items.list_items(data_dir, "run", kernel=open_kernel), open_kernel) \
        if open_kernel else None
    return ref_index.reaching(data_dir, ref_index.owned_tree(data_dir, ("run", keep))) if keep else set()


def new_tally() -> dict:
    """An empty tally for :func:`remove_oldest` and :func:`plan_candidates`: the bytes and the
    number of items each kind took (``scratch`` for a run's scratch files), and the bytes of the
    candidates a request kept in use (``busy_bytes``)."""
    return {"bytes": {}, "counts": {}, "busy_bytes": 0}


def _tally(tally: Optional[dict], kind: str, size: int, n: int = 1) -> None:
    if tally is not None:
        tally["bytes"][kind] = tally["bytes"].get(kind, 0) + size
        tally["counts"][kind] = tally["counts"].get(kind, 0) + n


def remove_oldest(data_dir: str, workdir: str, candidates: List[dict], excess: int,
                  open_kernel=None, busy=None, stop=None, tally: Optional[dict] = None,
                  keep=frozenset(), guard=None, doubt: Optional[set] = None,
                  before_ns: Optional[int] = None) -> int:
    """Remove candidates in age order, judging each under the exclusive hold of every family its
    removal reaches, and checking it once more inside the removal's own write.

    A removal takes the item, what it owns and every comparison naming any of them, which may
    belong to other kernels, so the rule holds all of their families. A writer of a kernel the rule
    does not hold can still name the item after the judgment, so the write checks again. The
    judgment reads the whole store, and every writer of the workspace waits while the write runs,
    so the write reads only what was written since the judgment's mark (``items.ref_index.mark``).
    Count every byte a removal took before choosing any younger item. A run's scratch files go
    under their kernel's hold alone, once nothing can store the run (:func:`_remove_scratch`), and,
    with ``before_ns`` (the age rule's cutoff, which the guard does not reach for them), only while
    none of them was written at or after it.
    ``stop`` ends the removals early when it answers true. ``tally`` (:func:`new_tally`), when
    given, adds the bytes and number of every item each removal took, by kind, and the bytes of the
    candidates a busy family kept; the return value stays the number of items removed. ``keep``
    names more items to pass over, as ``_kept`` does, and ``guard``, asked with what a removal
    takes inside the removal's own write, keeps the item when it answers false. A candidate whose
    owner or kernel cannot be told is kept and, when ``doubt`` is a set, added to it.
    """
    from .. import items
    from ..items import ref_index
    kept = _kept(data_dir, open_kernel() if callable(open_kernel) else open_kernel) | set(keep)
    gone, freed = 0, 0
    for candidate in candidates:
        if freed >= excess or (stop is not None and stop()):
            break
        kind, iid = candidate["kind"], candidate["id"]
        if (kind, iid) in kept:
            continue
        if kind == SCRATCH:
            try:
                got = _remove_scratch(data_dir, workdir, candidate, stop, before_ns, doubt)
            except items.family.FamilyBusy:
                if busy is not None:
                    busy.append(candidate["kernel"])
                if tally is not None:
                    tally["busy_bytes"] += candidate.get("bytes") or 0
                continue
            if got is not None:
                gone += 1
                freed += max(got, 1)
                _tally(tally, SCRATCH, got)
            continue
        mark = ref_index.mark(data_dir)         # before everything the judgment reads
        root = _root_document(data_dir, candidate)
        kernel = root.get("kernel")
        taken = ref_index.removal(data_dir, [(kind, iid)]) if kernel else {}
        kernels = {kernel} | (_closure_kernels(taken) if kernel else set())
        if not all(kernels):
            # an item of no kernel, or whose owner cannot be read: refuse rather than guess
            if doubt is not None:
                doubt.add((kind, iid))
            continue
        if kind == "payload" and _named(data_dir, candidate):
            continue
        try:
            with items.family.exclusive(data_dir, sorted(kernels), what="the size rule", wait_s=0):
                current = items.get(data_dir, kind, iid)
                if current is None:
                    continue
                published = candidate.get("_publication")
                if published and items.item_dir(data_dir, kind, iid) != published:
                    continue
                opened = open_kernel() if callable(open_kernel) else open_kernel
                if kind == "version" and (kernel == opened or _head_names(data_dir, current)):
                    continue
                keep = _newest_run(items.list_items(data_dir, "run", kernel=opened), opened) \
                    if opened in kernels else None
                if _under_run(data_dir, taken, keep):
                    continue

                def may_go(doc=current, taken=taken, mark=mark):
                    # inside the removal's own write, so a stop asked while the item was judged
                    # keeps it, and so does a publication since the mark that changes what the
                    # removal takes (past the held families, or into the newest run) or a
                    # publication or head that names a loose payload or a version. Once the
                    # mark's row has gone (``after`` 0), nothing new can be told apart, so the
                    # item stays for a later pass to judge again.
                    if stop is not None and stop():
                        return False
                    if guard is not None and not guard(taken):
                        return False
                    after = ref_index.since(data_dir, mark)
                    if after is None:
                        return True                 # nothing at all was written since the mark
                    if not after or ref_index.touching(data_dir, after, taken):
                        return False
                    if doc["kind"] == "payload":
                        return not _named(data_dir, doc, after)
                    return doc["kind"] != "version" or not _head_names(data_dir, doc)
                # a comparison goes with its inputs, as the capture cap's removal took it, and its
                # bytes count, or the rule would remove younger data the limit never needed
                removed = items.remove(data_dir, [(kind, iid)], retire_readers=False,
                                       references=True, guard=may_go)
                if removed:
                    gone += len(removed)
                    freed += max(sum(taken[ref][1] for ref in removed if ref in taken), 1)
                    for ref in removed:
                        _tally(tally, ref[0], (taken.get(ref) or (None, 0))[1] or 0)
                elif stop is not None and stop():
                    break
        except items.family.FamilyBusy:
            if busy is not None:
                busy.append(kernel)
            if tally is not None:
                tally["busy_bytes"] += sum(size or 0 for _kernel, size in taken.values())
            continue
    return gone


def _published_since(data_dir: str, rows: set) -> bool:
    """Whether a first-tier item or an unowned payload was published after ``rows``, the
    (rowid, name) of every publication then, was read. SQLite gives a new row a rowid above every
    row present, so whatever was published since sits above the highest row of ``rows`` still
    there, and the walk down stops at that row after reading only the new ones."""
    from .. import items
    with items.reading(data_dir) as db:
        for rowid, name, kind, owner in db.execute(
                "SELECT rowid,name,kind,owner_kind FROM pubs ORDER BY rowid DESC"):
            if (rowid, name) in rows:
                return False
            if kind in FIRST_KINDS or (kind == "payload" and owner is None):
                return True
    return False


def listing_guard(data_dir: str, open_kernel, busy: list):
    """Called just before a pass lists its candidates -> (the versions it lists, as second_tier
    lists them for the open kernel, and a ``guard`` for :func:`remove_oldest`). A version goes only
    while that listing still holds: second_tier, asked again, lists no version that was not listed
    (a head that stopped naming one, or a kernel switch, adds one), and no first-tier item or
    unowned payload was published since. Otherwise a candidate the listing missed would stay while
    a younger version went, so the guard keeps the version and adds its kernel to
    ``busy``, and the next pass lists again."""
    from .. import items
    with items.reading(data_dir) as db:
        rows = set(db.execute("SELECT rowid,name FROM pubs"))
    versions = second_tier(data_dir, open_kernel())
    listed = {d["id"] for d in versions}

    def holds(taken) -> bool:
        kernels = [kernel for (kind, _iid), (kernel, _size) in taken.items() if kind == "version"]
        if not kernels or (not _published_since(data_dir, rows)
                           and {d["id"] for d in second_tier(data_dir, open_kernel())} <= listed):
            return True
        busy.append(kernels[0])
        return False
    return versions, holds


def _ns(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def made_ns(d: dict) -> Optional[int]:
    """When a candidate was last made, or None when it says no time: a run's scratch files by the
    newest of them, because they go together, and an item by its creation time, or by its newest
    take when a capture was taken again (captures.py:publish keeps the first take's ``created_ns``
    for the row's place and records the new take as ``meta.taken_ns``)."""
    if d.get("kind") == SCRATCH:
        return d.get("newest_ns") if _ns(d.get("newest_ns")) else None
    made = d.get("created_ns")
    if not _ns(made):
        return None
    taken = (d.get("meta") or {}).get("taken_ns") if isinstance(d.get("meta"), dict) else None
    return max(made, taken) if _ns(taken) else made


def older_than(docs: Iterable[dict], before_ns: int) -> List[dict]:
    """The candidates made before ``before_ns`` (:func:`made_ns`). One with no time of its own is
    kept, because nothing says how old it is. The size rule's own order (``created_ns``) is
    unchanged."""
    return [d for d in docs if made_ns(d) is not None and made_ns(d) < before_ns]


def rank(tier: int, doc: dict) -> tuple:
    """A candidate's place in section 5's order, which a group's cutoff compares
    (serve/likely.py:cutoff): its tier, then its creation time, a missing one first."""
    return tier, doc.get("created_ns") or 0


def plan_candidates(data_dir: str, open_kernel: Optional[str], want: int,
                    workdir: Optional[str] = None, *, before_ns: Optional[int] = None,
                    tiers=(1, 2), tally: Optional[dict] = None, keep=frozenset(),
                    first: Optional[List[dict]] = None, second: Optional[List[dict]] = None) -> List[list]:
    """The removal candidates of section 5's order as ``[tier, created_ns, kind, id, bytes]``, oldest
    first within each tier (:func:`rank`), until their bytes reach ``want`` and the last rank is
    listed whole, because a group's cutoff takes a rank whole. Each counts what its removal takes
    (``items.ref_index.removal``): what it owns and the comparisons naming it, less what an older
    candidate already took, and a run's scratch files count their own bytes. One the size rule
    keeps for the newest run is left out, so no cutoff counts an item that cannot go.

    The workspace free's dry run (serve/space.py:free_old) asks with ``before_ns``, which keeps
    only candidates made before then (:func:`older_than`), and ``tiers`` (1, 2), both tiers, so
    its size and the free's removal share this one judgment. ``tally``
    (:func:`new_tally`) adds the bytes and number of every item each candidate takes, by kind.
    ``keep`` names more items to leave out, as :func:`remove_oldest` passes them over. ``first`` is
    the first tier's documents when the caller has read them already (:func:`first_tier`), so a
    large workspace's items are not read and parsed twice, and ``second`` the second tier's
    (:func:`second_tier`)."""
    from ..items import ref_index
    kept = _kept(data_dir, open_kernel) | set(keep)
    out, seen, total, last = [], set(), 0, None
    tiered = {1: lambda: first_tier(data_dir, workdir) if first is None else first,
              2: lambda: second_tier(data_dir, open_kernel) if second is None else second}
    from .. import items
    for tier in tiers:
        docs = tiered[tier]()
        if before_ns is not None:
            docs = older_than(docs, before_ns)
        # one read of the store for each block of candidates, whose setup costs more than a small removal's walk
        for at in range(0, len(docs), _PLAN_BLOCK):
            with items.reading(data_dir) as db:
                for doc in docs[at:at + _PLAN_BLOCK]:
                    if total >= want and rank(tier, doc) != last:
                        return out
                    if (doc["kind"], doc["id"]) in kept:
                        continue
                    if doc["kind"] == SCRATCH:
                        amount = doc["bytes"]
                        _tally(tally, SCRATCH, amount)
                    else:
                        # an item an older candidate's removal takes goes with it, and so does all it
                        # reaches, so the walk stops at those (a cycle is walked once, not per member)
                        taken = ref_index.removal(data_dir, [(doc["kind"], doc["id"])], known=seen, db=db)
                        amount = sum(size for _kernel, size in taken.values())
                        seen.update(taken)
                        for ref, (_kernel, size) in taken.items():
                            _tally(tally, ref[0], size or 0)
                    if amount:
                        last = rank(tier, doc)
                        out.append([*last, doc["kind"], doc["id"], amount])
                        total += amount
    return out


# the candidates :func:`plan_candidates` sizes in one read of the store, which holds off only a whole-store
# restore, for some tens of milliseconds
_PLAN_BLOCK = 256


class WorkspaceUsage:
    """The fixed-root serve's current size-rule report, refreshed by its supervisor."""

    def __init__(self, srv):
        self.srv = srv
        # None: section 5's own limit. A dict: the front's directive for a grouped workspace
        # (section 10.3), {"cutoff": None or a rank, "full": None or the group's numbers}.
        self.pool = None
        self.state = SimpleNamespace(
            ns=SimpleNamespace(data_dir=srv.data_dir, workdir=srv.workdir),
            mu=threading.RLock(), kernel=None, kernel_bytes=None, usage=None, full=None, at=None)
        self._dirty = threading.Event()
        self._dirty.set()
        self._refresh_lock = threading.Lock()
        self._retry = False

    def note(self, names=()) -> None:
        self._dirty.set()
        wake = getattr(self.srv, '_maintenance_wake', None)
        if wake is not None:
            wake.set()

    def refresh(self, *, pending=False) -> None:
        if pending and not self._dirty.is_set() and not self._retry:
            return
        if not self._refresh_lock.acquire(blocking=False):
            return
        try:
            self._dirty.clear()
            self.measure(self.state)
            self.apply_rule(self.state)
        except Exception:
            self._dirty.set()
            raise
        finally:
            self._refresh_lock.release()

    def remeasure(self) -> None:
        """Measure now without applying the rule (after a free, whose page reads status next); a
        refresh under way finishes first. A workspace back under its limit is no longer full, as
        :meth:`apply_rule` would mark it; a grouped one's front decides that."""
        with self._refresh_lock:
            usage = self.measure(self.state)
            if self.pool is None and usage <= int(self.srv.personal_settings()["max_mib"]) * MIB:
                with self.state.mu:
                    self.state.full = None

    def measure(self, st) -> int:
        ns = st.ns
        known, rest = measure_files(ns.data_dir, ns.workdir)
        from .. import items
        total = items.logical_total(ns.data_dir) + rest + sum(known.values())
        with st.mu:
            st.kernel_bytes, st.usage, st.at = known, total, time.monotonic()
        return total

    def apply_rule(self, st) -> int:
        """Remove data in section 5's order while usage is above the limit, after the files a build or tool makes
        again (:meth:`_free_made_again`), outside a group; mark the workspace full
        when nothing more can go, and not full once it is under the limit again. A grouped workspace
        removes only its candidates at or below its front's cutoff and is full only when the front
        says so."""
        ns = st.ns
        with st.mu:
            pool = self.pool
            cut = pool.pop("cutoff", None) if pool is not None else None
        if pool is not None:
            if cut is not None:
                # Listed now, the versions first so that a run stored between the two listings is
                # not missed, and judged again at each delete (remove_oldest), so the cutoff meets
                # the store as it is. A version goes only while the listing still holds
                # (listing_guard). Oldest first. A busy one stops the rest, so nothing younger
                # goes in its place, and so does a new word from the front (the person left the
                # group, or a later pass spoke), so a cutoff never outlives its directive. The
                # front's next cutoff reaches what stayed, so nothing is retried here.
                cut, busy = tuple(cut), []
                versions, guard = listing_guard(ns.data_dir, lambda: st.kernel, busy)
                versions = versions if cut[0] > 1 else []
                docs = [d for tier, listed in ((1, first_tier(ns.data_dir, ns.workdir)), (2, versions))
                        for d in listed if rank(tier, d) <= cut]
                remove_oldest(ns.data_dir, ns.workdir, docs, float("inf"), open_kernel=lambda: st.kernel,
                              busy=busy, stop=lambda: bool(busy) or self.pool is not pool, guard=guard)
                self.measure(st)
            self._retry = False
            with st.mu:
                st.full = pool.get("full")
                return st.usage
        limit = int(self.srv.personal_settings()["max_mib"]) * MIB
        with st.mu:
            usage = st.usage
        rounds, busy = 0, []
        # A workspace that joins a group while this runs stops here: its front decides from then on.
        joined = lambda: self.pool is not None   # noqa: E731
        if usage is not None and usage > limit and not joined():
            usage = self._free_made_again(st, limit, stop=joined)
        while usage is not None and usage > limit and rounds < _ROUNDS and not joined():
            rounds += 1
            versions, guard = listing_guard(ns.data_dir, lambda: st.kernel, busy)
            gone = remove_oldest(ns.data_dir, ns.workdir, first_tier(ns.data_dir, ns.workdir),
                                 usage - limit, open_kernel=lambda: st.kernel, busy=busy, stop=joined)
            if not gone:
                gone = remove_oldest(ns.data_dir, ns.workdir, versions, usage - limit,
                                     open_kernel=lambda: st.kernel, busy=busy, stop=joined, guard=guard)
            usage = self.measure(st)
            if not gone:
                break
        self._retry = bool(busy)
        with st.mu:
            st.full = None if usage <= limit else {"usage_bytes": usage, "limit_bytes": limit,
                                                   "at": time.time()}
        return usage

    def _free_made_again(self, st, limit: int, stop) -> int:
        """Before any run, capture or version goes, what the workspace rules would remove of each kernel but the open
        one, whatever their idle days (space_rules.free_made_again: its caches but the build memo, and its build
        leftovers, with the rules' exclusions and holds), the kernel whose newest file is oldest first, until a
        measure is under ``limit`` -> the usage measured afresh after the step, which another pass of the rules or a
        workspace free may also have lowered meanwhile. The open kernel is asked again before each kernel's turn and
        before each of its files, since admission sets it with no hold, so one opened meanwhile keeps what is left.
        The open kernel's reference twin (``<name>__ref``) counts as open too, as a page's say marks both
        (space_rules.note_open).
        The size rule counts these files, and before this it never removed them, so a workspace over its limit lost
        what its person made while files the next build makes again stayed (a fault since the size rule began, at
        2 GiB)."""
        from ..names import kernel_of
        from . import space_rules
        ns = st.ns

        def is_open(name: str) -> bool:
            return st.kernel is not None and kernel_of(st.kernel) == kernel_of(name)
        names = [k for k in all_kernels(ns.data_dir, ns.workdir) if not is_open(k)]
        texts = space_rules._texts(ns.data_dir, ns.workdir, extra_roots=False)  # once for the whole step
        for name in sorted(names, key=lambda k: _newest_ns(os.path.join(ns.workdir, k))):
            if stop():
                break
            opened = lambda name=name: is_open(name)  # noqa: E731
            if not opened() and space_rules.free_made_again(ns.data_dir, ns.workdir, name, texts, opened):
                usage = self.measure(st)
                if usage <= limit:
                    return usage
        # measured again whatever this step freed, so no run or version goes for a usage another pass has lowered
        return self.measure(st)

    def policy_changed(self) -> None:
        self.note(())

    def plan(self, want: int, measure: bool = False) -> dict:
        """The last measured usage and, when ``want`` is above 0, the candidates that free that many
        bytes (plan_candidates). A plan with candidates measures first, so they never add up to more
        than the usage it reports, as does ``measure`` (before an idle stop, when no request waits).
        A usage-only plan answers from the last measurement, and while one is due or running it
        answers busy, so the front asks again."""
        want = int(want or 0)
        if not (measure or want > 0) and self._dirty.is_set():
            return {"busy": True}
        if not self._refresh_lock.acquire(blocking=bool(measure)):
            return {"busy": True}
        try:
            st = self.state
            if measure or want > 0:
                self.measure(st)
            with st.mu:
                usage, kernel = st.usage, st.kernel
            if usage is None:
                return {"busy": True}
            return {"usage": usage,
                    "candidates": plan_candidates(st.ns.data_dir, kernel, want, st.ns.workdir)
                    if want > 0 else []}
        finally:
            self._refresh_lock.release()

    def set_pool(self, directive) -> None:
        """The front's word for a grouped workspace (a dict), or None when it is alone again."""
        with self.state.mu:
            self.pool = None if directive is None else {"cutoff": directive.get("cutoff"),
                                                        "full": directive.get("full")}
        self.note(())

    def report(self) -> dict:
        with self.state.mu:
            st = self.state
            return {"usage_bytes": st.usage, "full": st.full is not None, "age_s": _age(st.at)}


def _age(at: Optional[float]) -> Optional[float]:
    """The seconds since monotonic time ``at``, to a tenth, or None for never."""
    return None if at is None else round(time.monotonic() - at, 1)


class SharedUsage:
    """The size of a workspace no limit governs (the owner's root workspace, an ordinary serve),
    for its status. The item store's part is its own total (items.logical_total), read on each
    report at the cost of one row, and the files' part is the walk :func:`measure_files` makes,
    which the serve's maintenance thread runs (server.py:_idle_capture_loop): once at start,
    then again when a report asked for it and the last walk is ``FRESH_S`` old. A free walks it at
    once (dispatch.py), because the page reads status right after. So no status call
    walks a directory, a serve nobody looks at walks nothing, and ``age_s`` says how old the
    files' part is."""

    FRESH_S = 60.0

    def __init__(self, data_dir: str, workdir: str):
        self.data_dir, self.workdir = data_dir, workdir
        self._mu = threading.Lock()
        self._files = self._at = self._tried = None
        self._asked = False
        self._walks = self._shown = 0         # walks started, and the newest one shown

    def refresh(self, now: bool = False) -> None:
        """Walk the workspace's files when no walk was tried yet, or when a report asked since the
        last one and it is ``FRESH_S`` old, or ``now`` (after a free, whose page reads status next).
        A walk that fails keeps the last measurement, and is tried again only as a stale one would be.
        A walk that ends after a later one started is not shown, so the size after a free stays."""
        with self._mu:
            at = time.monotonic()
            if not now and self._tried is not None and not (self._asked and at - self._tried >= self.FRESH_S):
                return
            self._tried, self._asked = at, False
            self._walks += 1
            walk = self._walks
        known, rest = measure_files(self.data_dir, self.workdir)
        with self._mu:
            if walk > self._shown:
                self._files, self._at, self._shown = rest + sum(known.values()), time.monotonic(), walk

    def report(self, ask: bool = True) -> dict:
        """``{usage_bytes, full, age_s}``: ``usage_bytes`` is None until the first walk ends, or
        when the item store cannot be read, and such a workspace is never full. ``ask`` (a status
        read) has the next walk come once this one is stale; the shell's stamp only looks."""
        from .. import items
        with self._mu:
            files, at = self._files, self._at
            self._asked = self._asked or ask
        used = None
        if files is not None:
            try:
                used = items.logical_total(self.data_dir) + files
            except Exception:                   # noqa: BLE001 - status says "unknown", never fails
                used = None
        return {"usage_bytes": used, "full": False, "age_s": _age(at) if used is not None else None}


# what makes a workspace bigger: a build, a run, a capture or an import (section 5's refusal)
def grows(op_name: str, body=None) -> bool:
    from . import exptree, gpu_ops
    body = body if isinstance(body, dict) else {}
    from .op_reads import stored_read
    if stored_read(op_name, body):
        return False
    if op_name == "sass_textedit":
        from .textedit import readonly_intent
        if readonly_intent(body):
            return False
    if op_name in ("inline_sass", "kernel_new") and body.get("dry_run") is True:
        return False
    if op_name == "gpu_queue_cancel":           # it stops GPU work and stores nothing
        return False
    if op_name == "plan":
        return any(key in body for key in ("source", "copy_from", "update"))
    if op_name == "plan_header":
        return body.get("source") is not None
    if op_name == "sweep_plan_edit":                # a save writes a plan, or rebuilds a new version
        return body.get("save") is True
    if op_name in ("plan_generate", "plan_convert"):
        return bool(body.get("write"))
    if op_name == "launch_spec":
        return any(key in body for key in ("build", "launch", "clear", "seed"))
    return (op_name in gpu_ops.GPU_OPS or op_name in gpu_ops.BODY_OPS
            or (op_name in exptree.TREE_OPS and op_name not in ("checkout", "reset"))
            or op_name in _GROWING_ALSO)


# the builds and imports outside TREE_OPS and the GPU tables
_GROWING_ALSO = frozenset({"rebuild", "project_build_upgrade", "import_ir", "import_launch",
                           "store_import", "tutorial_offer", "project_save",
                           "agent_workspace", "plan_header_clone"})


def space_full_refusal(st, op_name: str, body=None) -> Optional[Tuple[int, dict]]:
    """``space_full`` for an op that makes the workspace bigger while it is full, or None."""
    if not grows(op_name, body):
        return None
    with st.mu:
        full, kern, own = st.full, dict(st.kernel_bytes or {}), st.usage
    if full is None:
        return None
    largest = sorted(kern.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    names = ", ".join(f"{n} ({b / MIB:.0f} MiB)" for n, b in largest) or "none measured"
    # A shared limit's refusal gives only this workspace's own usage, never the others' usage or number.
    shared = bool(full.get("shared"))
    used = own if shared else full["usage_bytes"]
    held = (f"it holds {used / MIB:.0f} MiB and shares its {full['limit_bytes'] / MIB:.0f} MiB with "
            f"other workspaces that seem to be yours," if shared else
            f"it holds {used / MIB:.0f} MiB of its {full['limit_bytes'] / MIB:.0f} MiB")
    return 507, {"ok": False, "stage": "request", "code": "space_full",
                 "error": (f"your workspace is full: {held} and automatic cleanup has not "
                           f"brought it below the data limit; the largest kernels are {names}"),
                 "hint": "delete kernels you no longer need (kernel_delete), then try again; reads "
                         "and deletes still work",
                 "usage_bytes": used, "limit_bytes": full["limit_bytes"],
                 "largest_kernels": [{"name": n, "bytes": b} for n, b in largest]}


#: The free disk, in whole GiB, under which a person's serve stores nothing new; unset or 0 is no floor.
#: A self-host install sets it (kernelgod.py, install.json's growth_free_gib, 5 unless set).
FLOOR_ENV = "KSCOPE_GROWTH_FREE_GIB"
GIB = 1024 * MIB


# what the floor also holds, though the data limit does not call it growth: each can write as much as a
# build does (a working copy, a reference twin, a pack of the whole workspace)
FLOOR_ALSO = frozenset({"checkout", "reset", "ref_set", "store_export"})
DISK_LOW = 507, {"ok": False, "stage": "request", "code": "disk_low",
                 "error": "the studio's disk is nearly full, so nothing that stores new data runs for now",
                 "hint": "reads and deletes still work; try again later, or tell the studio's owner"}


def _floor_gib() -> int:
    raw = os.environ.get(FLOOR_ENV, "").strip()
    return int(raw) if raw.isascii() and raw.isdigit() else 0


def disk_low(path) -> bool:
    """Whether the disk ``path`` is on has less free than the floor: one statvfs, none without a floor.
    A disk that cannot be asked is not called low."""
    floor = _floor_gib()
    if not floor:
        return False
    try:
        disk = os.statvfs(path)
    except OSError:
        return False
    return disk.f_bavail * disk.f_frsize < floor * GIB


def disk_low_refusal(path, op_name: str, body=None) -> Optional[Tuple[int, dict]]:
    """``disk_low`` for an op that makes the workspace bigger while the disk ``path`` is on has less
    free than the floor, or None. A person's data limit is checked after an op, and people's
    workspaces share one disk with each other and with the front door's own files, so without a
    floor a burst of builds could fill the disk and stop the door for everyone. One statvfs, and
    only for an op that grows. A disk that cannot be asked is not called low. The answer gives no
    number: how much the box has free is everyone's activity, which is not one person's to watch."""
    if not _floor_gib():
        return None
    from .op_reads import stored_read
    asked = body if isinstance(body, dict) else {}
    # ref_set also reads the reference (no version) and clears it, which store nothing new. Only ref_set's
    # clear: checkout and store_export ignore a key they do not know, so clear must not let them through.
    clears = op_name == "ref_set" and asked.get("clear") is True
    also = op_name in FLOOR_ALSO and not stored_read(op_name, asked) and not clears
    if not (also or grows(op_name, body)) or not disk_low(path):
        return None
    return DISK_LOW[0], dict(DISK_LOW[1])


# ---- the workspace_usage, workspace_rules and workspace_free ops ---------------------------------

WORKSPACE_USAGE_KEYS = frozenset()
WORKSPACE_RULES_KEYS = frozenset({"limit"})
WORKSPACE_FREE_KEYS = frozenset({"older_than_days", "dry_run", "lines"})


def _op_workspace_usage(cfg, body: dict) -> Tuple[int, dict]:
    """This workspace's size, measured now, by part and by owner (serve/space.py:report), and
    ``rules``, what the workspace rules' last pass removed or, in preview, would remove now and on
    each day ahead (serve/space_rules.py:summary; null before the first pass)."""
    # The page asks only when its workspace popover opens, because the measurement walks the
    # workspace's files. It answers whoever reaches this serve, as status does: in a person's
    # backend only that person, at the root of personal workspaces only an admin
    # (people.py:PersonalFront.target), and on an ordinary serve everyone who shares its one workspace.
    from .validate import unknown_keys
    err = unknown_keys(body, WORKSPACE_USAGE_KEYS, "workspace_usage")
    if err is not None:
        return err
    from .. import retention as _ret
    from .space import report
    from .space_rules import summary
    rules = summary(cfg.data_dir)
    # a preview the serve forced, because its setting cannot be read, says why in the popover (wsdata.js autoHtml)
    why = _ret.load_and_why(cfg.data_dir)[1]
    if rules is not None and why:
        rules = dict(rules, policy_error=why)
    return 200, {"ok": True, "stage": "done", "op": "workspace_usage",
                 **report(cfg.data_dir, cfg.workdir), "rules": rules}


def _workspace_class() -> str:
    """This serve's workspace class for the rules (server.workspace_class), ``shared`` without a serve."""
    from .kernel_delete import _SERVE
    srv = _SERVE.get()
    return srv.workspace_class() if srv is not None and hasattr(srv, "workspace_class") else "shared"


def _op_workspace_rules(cfg, body: dict) -> Tuple[int, dict]:
    """A dry run of the workspace rules now (serve/space_rules.py:plan): what a pass would remove from
    each part, what falls due on each day ahead, and the ``limit`` kernels with the most due, largest
    first. It removes nothing, whatever the mode. It is a read, so it passes a release's drain
    (kernel_marks.READS), but the plan stops once a drain stands, before it reads the workspace's
    texts and between two kernels, as the hourly pass's does, and the op answers the drain's 503: a
    restart waits for the texts' read, or one kernel's walk, at most. The drain is asked of
    ``cfg.workdir``, which in a serve is the serve's own workdir, where its doors ask it."""
    from .validate import refuse, unknown_keys
    err = unknown_keys(body, WORKSPACE_RULES_KEYS, "workspace_rules")
    if err is not None:
        return err
    limit = body.get("limit", 50)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5000:
        return refuse(400, "request", "bad_request", "'limit' must be 1..5000")
    from .. import retention as _ret
    from . import drain, space_rules
    pol, why = _ret.load_and_why(cfg.data_dir)
    try:
        p = space_rules.plan(cfg.data_dir, cfg.workdir, space_rules.settings(pol, _workspace_class()),
                             listing=True, stopping=lambda: drain.draining(cfg.workdir))
    except space_rules.Stopped:
        return 503, drain.refusal()
    out = {k: v for k, v in p.items() if not k.startswith("_")}
    if len(out["kernels"]) > limit:
        out["kernels_more"] = len(out["kernels"]) - limit
        out["kernels"] = out["kernels"][:limit]
    if why:
        out["policy_error"] = why
    return 200, {"ok": True, "stage": "done", "op": "workspace_rules", **out}


def free_request(body: dict):
    """``(older_than_days, dry_run, None)`` of a workspace_free request, or ``(None, None,
    refusal)``. ``{}`` is today's free of caches (``older_than_days`` None)."""
    from .space import MAX_DAYS
    from .validate import refuse
    days, dry = body.get("older_than_days"), body.get("dry_run", False)
    if not isinstance(dry, bool):
        return None, None, refuse(400, "request", "bad_request", "'dry_run' must be true or false")
    if days is None:
        if "older_than_days" in body or dry:
            return None, None, refuse(400, "request", "bad_request",
                                      "'older_than_days' is a number of days, 0 to "
                                      f"{MAX_DAYS}; a dry run needs it")
        return None, False, None
    if isinstance(days, bool) or not isinstance(days, (int, float)) or days != days \
            or not 0 <= days <= MAX_DAYS:
        return None, None, refuse(400, "request", "bad_request",
                                  f"'older_than_days' must be a number of days from 0 to {MAX_DAYS} "
                                  "(0 frees everything that is made again)")
    return days, dry, None


def free_lines(body: dict):
    """``(lines, None)``: the optional lines (serve/space.py:LINES) a workspace_free request turns on,
    a list of their names, or None for their defaults when it names none; or ``(None, refusal)``."""
    from .space import LINES
    from .validate import refuse
    lines = body.get("lines")
    if lines is None:
        return None, None
    if not (isinstance(lines, list) and all(isinstance(x, str) and x in LINES for x in lines)):
        return None, refuse(400, "request", "bad_request",
                            "'lines' is a list of the optional lines to free: " + ", ".join(sorted(LINES)))
    return sorted(set(lines)), None


def _person_frees(cfg):
    """None when this request's principal is a person, else the refusal of a free of old data: it
    deletes runs and measurements nothing brings back as they were, so it is a person's call, as a
    deleting retention run is (serve/retention.py). A request over MCP, the agents' channel, is
    refused whatever its principal, because on a bare loopback serve it reads as human:local."""
    from .validate import refuse
    actor = str(getattr(cfg, "actor", None) or "unknown")
    if getattr(cfg, "via_mcp", False) or not actor.startswith("human:"):
        return refuse(403, "trust", "person_only",
                      "only a person frees old data; this request "
                      + ("came over MCP" if getattr(cfg, "via_mcp", False) else f"'s principal is {actor}"),
                      hint="a person frees old data in the page, from the popover of the workspace's "
                           "size in the header; {older_than_days: N, dry_run: true} shows what it "
                           "would free")
    return None


# held by this serve's real free of old data while it runs, so a second press, from another tab or after a page
# lost its answer, is told one runs rather than starting another beside it
_REAL_FREE = forksafe.fresh(threading.Lock())


def _op_workspace_free(cfg, body: dict) -> Tuple[int, dict]:
    """Free what this workspace makes again when needed, then measure it.

    ``{}`` deletes each kernel's caches, of any age (serve/space.py:free), and answers
    ``{freed_bytes, kept_bytes, usage}``: ``kept_bytes`` the caches of kernels requests were using
    and ``usage`` as workspace_usage answers. It names no kernel, so it holds no family, and each
    kernel's caches go under that kernel's.

    ``{older_than_days: N}`` deletes everything last written more than N days ago (0 is all of it)
    that can be made again or that nothing names: runs, captures, comparisons, failed runs, run
    files, the versions nothing keeps, caches and the tools' memos, the build leftovers of CUDA
    kernels, which the serve compiles again, and kernel folders nothing claims
    (serve/space.py:free_old, whose docstring says what each answer key is, and space.version_keeps
    which versions stay). Sources, plan texts, plan inputs, imported kernels' files, every version the
    retention rows protect and every result or version a verdict, a review, a bookmark, a note, a
    head or a plan keeps stay, and so does whatever a text the free cannot read might name; the
    answer's ``kept`` says per kind how much stayed for each reason. ``lines`` names the optional lines that are on
    (space.LINES, :func:`free_lines`), each at its default when the key is missing: ``ledger_h5``
    takes the .h5 files of runs only a bench ledger names and ``seed_inputs`` the plan inputs a Run draws again,
    both on by default. With ``dry_run: true`` it deletes nothing and answers ``would_free_bytes`` instead of ``freed_bytes``, without
    ``usage``. Only a person frees old data (:func:`_person_frees`); anyone may ask the dry run
    and ``{}``. A person's backend frees only the person's own workspace. At the root of personal
    workspaces, the owner's or an admin's free (:func:`_people_to_free`) also frees the workspace
    of every person whose serve is running, which frees itself (people.py:PersonalFront.free_each),
    and the answer adds them up. ``stores`` says how many workspaces the sums cover, ``own_parts``
    is this workspace's own ``parts`` (what the popover's "Can free" column shows beside this
    workspace's sizes), ``unknown`` counts people whose serve took the request and did not answer
    in time, so it may have freed (a dry run's: not measured), ``not_running`` people whose serve
    is not running, whose old data stays until their workspace's lifetime ends, and ``skipped``
    those it could not reach. ``usage`` is still this workspace's own. A serve runs one real free of old data at a
    time (a second is refused with 409 ``free_running``), and a release's drain stops it between two removals: it
    answers what it freed with ``stopped: true``, and the next free goes on from what is left. A dry run's answer says
    with ``free_running`` whether a real free runs in this serve meanwhile, such as one whose answer a front or door
    cut on its way (the door waits an hour, studio/cloud/frontdoor.py:BACKEND_TIMEOUT_S)."""
    from .space import free, free_old, report
    from .validate import unknown_keys
    err = unknown_keys(body, WORKSPACE_FREE_KEYS, "workspace_free")
    if err is not None:
        return err
    days, dry, err = free_request(body)
    if err is None:
        lines, err = free_lines(body)
    if err is not None:
        return err
    if days is not None and not dry:
        err = _person_frees(cfg)
        if err is not None:
            return err
    if days is None:
        got = free(cfg.data_dir, cfg.workdir)
        return 200, {"ok": True, "stage": "done", "op": "workspace_free", **got,
                     "usage": report(cfg.data_dir, cfg.workdir)}
    if dry:
        got = free_old(cfg.data_dir, cfg.workdir, days, dry_run=True, lines=lines)
        # asked without waiting, so a dry run beside a real free never blocks: its sizes are then what is left so far
        got["free_running"] = _REAL_FREE.locked()
        return _free_everyone(cfg, days, True, lines, got)
    if not _REAL_FREE.acquire(blocking=False):
        from .validate import refuse
        return refuse(409, "request", "free_running", "A free of old data is already running in this workspace. "
                      "Open this again after it ends to see what is left.")
    # held until the people's frees and the report are done too, so a second free never starts beside them
    try:
        # a real free of a large workspace's backlog takes long (about an hour at the host's size), so a release's drain
        # stops it between two removals, and the next free goes on from what is left (serve/drain.py)
        from . import drain
        got = free_old(cfg.data_dir, cfg.workdir, days, lines=lines, stop=lambda: drain.draining(cfg.workdir))
        return _free_everyone(cfg, days, False, lines, got)
    finally:
        _REAL_FREE.release()


def _free_everyone(cfg, days, dry: bool, lines, got: dict) -> Tuple[int, dict]:
    """The op's answer for this workspace's free of old data ``got`` (serve/space.py:free_old), with the free of
    every person's workspace that this caller reaches (:func:`_people_to_free`) added in, and after a real free
    this workspace's usage."""
    from .people import FREE_DRY_BUDGET_S
    from .space import report
    got["own_parts"] = dict(got["parts"])
    got.update(stores=1, skipped=0, unknown=0, not_running=0)
    # a free a release stopped asks no person's serve to free, because the release restarts their front too
    front = None if got.get("stopped") else _people_to_free(cfg)
    if front is not None:
        # the people's budget starts once this workspace is measured, which takes tens of seconds in
        # a large one, so a slow own measure does not leave every person unmeasured
        deadline = time.monotonic() + FREE_DRY_BUDGET_S if dry else None
        for person in front.free_each(days, dry, deadline, lines=lines).values():
            if "parts" in person:
                add_free(got, person)
            else:
                got[next((k for k in ("unknown", "not_running") if k in person), "skipped")] += 1
    out = {"ok": True, "stage": "done", "op": "workspace_free", "older_than_days": days,
           "dry_run": dry, **got}
    if not dry:
        out["usage"] = report(cfg.data_dir, cfg.workdir)
    return 200, out


def _people_to_free(cfg):
    """The personal front whose people's workspaces this caller's free also reaches, or None. Only
    the root of personal workspaces has one, and only a caller the front keeps at the root reaches
    it: the owner, an admin, the owner's console or a local loopback caller, the same rule that
    sends everyone else to their own workspace (people.py:PersonalFront.target), asked again here
    so a caller routed to the root for any other reason frees only the root's own workspace."""
    from .people_ops import _serve
    srv = _serve()
    front = getattr(srv, "people", None) if srv is not None else None
    if front is None:
        return None
    from .people import Unavailable
    try:
        at_root = front.target(getattr(cfg, "actor", None), bool(getattr(cfg, "from_loopback", False))) is None
    except Unavailable:
        return None
    return front if at_root else None


def add_free(total: dict, one: dict) -> None:
    """Add one workspace's free answer (serve/space.py:free_old) into ``total``, in place. A person's free that a
    release stopped makes the whole one ``stopped``, and a real free running in a person's serve makes a dry run's
    ``free_running``, so the owner's answer never says a free ended, or nothing runs, when one person's did not."""
    for key in ("stopped", "free_running"):
        if one.get(key) is True:
            total[key] = True
    for key in ("freed_bytes", "would_free_bytes", "kept_bytes"):
        if key in total and isinstance(one.get(key), int) and not isinstance(one.get(key), bool):
            total[key] += one[key]
    for group in ("parts", "counts", "kinds", "kept"):
        for k, v in (one.get(group) or {}).items():
            if isinstance(v, int) and not isinstance(v, bool) and k in total.get(group, {}):
                total[group][k] += v
    total["stores"] += 1

