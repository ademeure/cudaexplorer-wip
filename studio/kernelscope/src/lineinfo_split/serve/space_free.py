"""The frees of serve/space.py: :func:`free`, which deletes what the next build makes again, and
:func:`free_old`, the owner's free of old data, which removes in batches, each judged and removed
inside one store write. serve/space.py re-exports every name here.

Tests patch some of these names on serve/space.py, so the code here reads each name a test patches
(``BATCH``, ``_claimed``, ``recreatable``, ``_folder_files``, ``_results_kept``, ``version_keeps``,
``_version_scope``, ``_in_write``, ``_free_scratch``, ``_free_seeds``, ``_ledger_h5``) through :func:`_sp` when
it runs.
"""
from __future__ import annotations

import json
import os
import stat
import time
from typing import Callable, Dict, Optional, Tuple

from rsi_core.identity import stat_sig

from ..names import is_twin
from ..product_cache import SERVE_MEMOS
from .space_keep import (
    BUILD_FILES, COUNTS, DAY_NS, KEPT_WHY, KINDS, LEDGER, LINES, PLAN_HISTORY, _FREE_WHAT, _KIND_COUNT,
    _Named, _TEXT_SUFFIXES, _Texts, _closure, _protected_stored, _read_file_set, _scratch_runs,
    _still_holds, _text_why, old_cache,
)
from .space_report import (
    ITEM_PARTS, MEMO_DEPS, PRODUCTS, SHADOW, _build_dirs, _inside, _kernel_files, _kernel_name, _listdir,
    _lstat_there, _names_in, _plan_part, _real_dir, _regular, _work_part, build_dir_of, imported,
    project_targets, rebuildable, serve_memo_files,
)


def _sp():
    """serve/space.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import space
    return space


# ---- freeing what is made again ---------------------------------------------------------------

def free(data_dir: str, workdir: str) -> dict:
    """Delete what :func:`report` counts as made again -> ``{freed_bytes, kept_bytes}``: each
    kernel's caches, the very files :func:`_kernel_files` marks and the files of its memos beside the
    kernels (:func:`serve_memo_files`), under its family held exclusively
    without waiting (items/family.py), which no request on the kernel holds. Only requests on the
    kernel read its caches, and they hold its family, so nothing in use goes; a kernel in use keeps
    its caches, counted in ``kept_bytes``."""
    from .. import items
    freed = kept = 0
    for name in _sp()._claimed(data_dir):
        kdir = os.path.join(workdir, name)
        if not items.family.kernel_ok(name):
            continue
        try:
            with items.family.exclusive(data_dir, [name], what="freeing space", wait_s=0):
                # checked under the hold, which a delete of the kernel holds too: still claimed, and its
                # directory still its own
                if not (items.heads.alive(data_dir, name) and _real_dir(kdir)):
                    continue
                for rel, _size, _part, rebuilt in list(_kernel_files(kdir, workdir, True)):
                    if rebuilt:
                        freed += _unlink(os.path.join(kdir, rel))
                # and its memos beside the kernels, which the report counts as made again too
                for path, _st in list(serve_memo_files(workdir, name)):
                    freed += _unlink(path)
        except items.ItemError:                   # in use, or its lock cannot be had: kept
            kept += sum(size for _rel, size, _part, rebuilt in _kernel_files(kdir, workdir, True) if rebuilt)
            if _real_dir(kdir):
                kept += sum(st.st_size for _path, st in serve_memo_files(workdir, name))
    return {"freed_bytes": freed, "kept_bytes": kept}


# ---- freeing old data that is made again ---------------------------------------------------------
#
# The popover's "Free data older than N days" (the op workspace_free with older_than_days) is the
# owner's explicit act, so it deletes everything last written more than N days ago that can be made
# again or that nothing names, and keeps what a person wrote, uploaded or cannot get back, saying per
# kind what it kept and why (:data:`KEPT_WHY`). What it frees, and why each can go:
#
# - results: runs, their notes and files, failed runs, captures (value traces, SASS traces, ktime
#   timings, NCU reports), comparisons and the scratch files of runs nothing can store, from the
#   size rule's own first tier (serve/usage.py: first_tier, plan_candidates), removed in batches each
#   judged again inside the store write that removes them, under the families it reaches (:func:`_free_store_batch`,
#   :func:`_free_scratch`). A new
#   run makes each of them again. What stays among them (:func:`_results_kept`):
#   the runs and traces every retention rule keeps (a run with a verdict or a review, a run or trace
#   of a bookmarked state), anything whose removal would take a young item, and any run, item or run
#   scratch file a plan's text names (:class:`_Texts`), each with what owns it and the
#   comparisons naming it.
# - run .h5 files only a bench ledger names (the optional line ``ledger_h5``, :data:`LINES`): a ledger
#   row holds its own numbers, and no ledger view opens the run's .h5 (serve/ledger_ops.py,
#   serve/runs_ops.py, serve/exptree.py read only the ledger and the run's row; the two-run .h5 rule,
#   serve/run_h5.py:_plan_named_runs, already passes over a ledger's names). So the run and its notes
#   stay, and its .h5 payloads go (:func:`_free_ledger_h5`).
# - versions: the size rule's second tier (usage.py:second_tier), old versions no head
#   names, less every one :func:`version_keeps` keeps: everything the retention rows protect
#   (retention.py:protection), and what a verdict measured, is bookmarked, holds a note, is an imported
#   kernel's, a plan names, would take a result that stays with it, a kept version is derived from, or
#   holds the only copy of its source. Each batch is judged again inside the store write that removes it, with the
#   rules' scoped form (:func:`_versions_stay`, :func:`_free_store_batch`).
# - caches: the same caches :func:`free` deletes, by age, the memos a serve keeps beside the kernels among them
#   (:func:`serve_memo_files`), and every old file of the memo families :data:`MEMO_FAMILIES` names and of
#   ``build_memo_deps`` (:func:`old_cache`), which the workspace upkeep leaves. The memos beside the kernels of a
#   name no kernel claims, a deleted kernel's, go too, in the owner's free alone, as the kernel folders nothing
#   claims do (:func:`_free_unclaimed_memos`). The schedule verdicts, the shadow tree and the families
#   :data:`KEPT_FAMILIES` names stay, and so does any file no rule here names.
# - plan inputs a Run draws again from their seeds (the optional line ``seed_inputs``, on by default):
#   space_rules.regenerable_inputs lists them and space_rules.free_regenerable removes them, as the
#   workspace rules do (serve/space_rules.py, "the owner's free of plan inputs drawn again").
# - kernel folders nothing claims (:func:`_unclaimed_folders`): a folder of the work directory with a
#   kernel's name that no claim, head, item, artifact or project target names, whose every file is
#   older than N days and one a build or tool makes again (:func:`_remade`: build leftovers and caches, so
#   a folder holding a note, a notebook, a source, a plan, data or a cubin of a person's stays), and which
#   no plan or project text names a path into. Its files go one by one, through no link, under its family
#   held without waiting. While a plan text or a project document that is there cannot be read, every such
#   folder stays.
#
# Other plan inputs stay whole: a plan's evaluation (its resolved plan and inputs.h5) may be what another
# plan, a header or an older plan text reads, and which ones are safe to make again is not settled
#. So do sources, plan files, a kernel's own cubin and PTX, its current artifact, the
# item store, and every build file not named below.
#
# - builds: the build leftovers of a CUDA kernel, a kernel whose source this serve compiles
#   (:func:`rebuildable`), named in :data:`BUILD_FILES`. Every build writes them again before it reads
#   them: the proofs drop a stale ``orig.cubin`` first (verify.py:split_verified, _split_tree_verified),
#   the pipeline writes ``split.cubin`` and ``split.ptx`` (pipeline.py:build_artifact) and a phased build
#   writes ``phase_a.orig.cubin`` (pipeline.py:phase_a_cubin_path). An original-side compile keeps its PTX
#   beside its cubin, in ``orig.ptx`` or ``phase_a.orig.ptx`` (verify.py, pipeline.py), which phase B
#   moves into ``split.ptx`` or removes once its first trial is done; a build that ends before that, or a
#   phase B that does not adopt phase A's compile, leaves one. The PTX a page shows is in the
#   artifact, not in ``split.ptx``. After the build only two things read one of them: the build's own
#   save (serve/recompile_persist.py:_target copies ``split.cubin`` to ``<kernel>.cubin``), and a run of
#   a phased build that waits for its upgrade, which reads ``phase_a.orig.cubin``
#   (serve/run/gates.py:resolve_phase_a_cubin). So they go only under the kernel's family hold and its
#   build lock, and never while a phased build waits for its upgrade. tests/test_workspace_free_sides.py
#   proves each name: real builds write it (the two kept PTX files are planted there, as a build that
#   ended early leaves them), a free deletes it, and the kernel then runs, builds plainly
#   and phased, and runs again. Three other leftovers stay because no build in that test writes them,
#   so nothing proves them: ``unsplit.ptx``, ``modidwit.cubin`` and an older pipeline's
#   ``control.cubin``.
#
# An imported kernel (Triton's, an uploaded cubin, anything with no toolchain here) never loses a
# file but its derived data: its cubin, PTX, SASS, line table, IR and captured launches came from
# outside, so nothing here can make them again. Only its runs, captures and plan evaluations go.


class _Freed:
    """What a free deletes or would delete, by part, count and kind (:data:`KINDS`), and what it keeps,
    by kind and reason (:data:`KEPT_WHY`)."""

    def __init__(self):
        self.parts = {p: 0 for p in ("results", "caches", "builds", "inputs", "work")}
        self.counts = dict.fromkeys(COUNTS, 0)
        self.kinds = dict.fromkeys(KINDS, 0)
        self.kept = {"in_use_bytes": 0, "imported_kernels": 0}
        for kind, reasons in KEPT_WHY.items():
            for reason in reasons:
                self.kept[f"{kind}.{reason}"] = self.kept[f"{kind}.{reason}.n"] = 0

    def results(self, tally: dict) -> None:
        """Add what the size rule's removal took (usage.new_tally): versions and what they own to the
        builds part, the rest to results."""
        for kind, size in tally["bytes"].items():
            build = ITEM_PARTS.get(kind) == "builds"
            self.parts["builds" if build else "results"] += size
            self.kinds["versions" if build else "results"] += size
        for kind, n in tally["counts"].items():
            key = _KIND_COUNT.get(kind)
            if key is not None:
                self.counts[key] += n
        self.kept["in_use_bytes"] += tally["busy_bytes"]

    def file(self, what: str, size: int, part: Optional[str] = None) -> None:
        """Count one file freed; ``part``: the usage part that counts it, where it is not the kind's own
        (a folder's files are in the parts the report gives them, :func:`_folder_part`)."""
        own, count, kind = {"caches": ("caches", "cache_files", "caches"),
                            "build": ("builds", "build_files", "build_files"),
                            "folder": ("work", "folder_files", "folders"),
                            "ledger": ("results", "ledger_files", "ledger_h5"),
                            "seed": ("inputs", "input_files", "seed_inputs")}[what]
        self.parts[part or own] += size
        self.counts[count] += 1
        self.kinds[kind] += size

    def keep(self, kind: str, reason: str, size: int, n: int = 1) -> None:
        self.kept[f"{kind}.{reason}"] += size
        self.kept[f"{kind}.{reason}.n"] += n

    def answer(self, dry_run: bool, lines: dict) -> dict:
        return {("would_free_bytes" if dry_run else "freed_bytes"): sum(self.parts.values()),
                # the bytes a request was using: the reasons' bytes are said by kind in ``kept``
                "kept_bytes": self.kept["in_use_bytes"],
                "parts": dict(self.parts), "counts": dict(self.counts), "kinds": dict(self.kinds),
                "kept": dict(self.kept), "lines": dict(lines)}


def _kernel_old_files(data_dir: str, workdir: str, name: str, before_ns: int, facts: dict,
                      freed: Optional[_Freed] = None, memos: bool = True):
    """``[(path, lstat, what)]``: the regular files of kernel ``name``'s work directory that
    :func:`recreatable` or :func:`old_cache` names, and every file of its memos beside the kernels
    (:func:`serve_memo_files`) as a cache, with or without ``memos``, last written before ``before_ns``, reached
    through no link. A build file is listed only for a kernel :func:`rebuildable` allows, asked once into ``facts``.
    With ``freed``, the old caches that stay (the schedule verdicts, the shadow tree and the memos a free
    keeps) are added to its kept caches. Without ``memos`` (the workspace upkeep's form) no :func:`old_cache` file
    is listed, so the upkeep takes only what :func:`recreatable` names, as main's upkeep did (otherwise
    a returning person would pay for every tool memo's rebuild)."""
    from .phased import pending_path
    kdir = os.path.join(workdir, name)
    if not (_real_dir(kdir) and _inside(kdir, workdir)):
        return []
    if "build_dir" not in facts:
        facts["build_dir"] = build_dir_of(data_dir, name)
    out = []
    for d, dirs, files in os.walk(kdir):
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
        rel = os.path.relpath(d, kdir)
        for f in files:
            parts = (f,) if rel == "." else (*rel.split(os.sep), f)
            what = _sp().recreatable(parts, facts["build_dir"], name) or ("caches" if memos and old_cache(parts) else None)
            if what is None:
                if freed is not None and len(parts) > 1 and parts[0] in (PRODUCTS, SHADOW, MEMO_DEPS):
                    st = _regular(os.path.join(d, f))
                    if st is not None and st.st_mtime_ns < before_ns:
                        freed.keep("caches", "verdicts" if parts[:2] == (PRODUCTS, "verdicts") else "kept",
                                   st.st_size)
                continue
            path = os.path.join(d, f)
            st = _regular(path)
            if st is None or st.st_mtime_ns >= before_ns:
                continue
            if what == "build":
                if "rebuildable" not in facts:
                    facts["rebuildable"] = rebuildable(data_dir, workdir, name)
                # a phased build waiting for its upgrade still reads them, so a dry run counts none
                if not facts["rebuildable"][0] or os.path.lexists(pending_path(workdir, name)):
                    continue
            out.append((path, st, what))
    # its memos beside the kernels, whose every file recreatable calls a cache in .products, so the upkeep takes them
    # too
    out += [(path, st, "caches") for path, st in serve_memo_files(workdir, name) if st.st_mtime_ns < before_ns]
    return out


def _same(st, now) -> bool:
    return now is not None and (now.st_ino, now.st_dev, now.st_size, now.st_mtime_ns) == \
        (st.st_ino, st.st_dev, st.st_size, st.st_mtime_ns)


# the kind under which free_old's ``doubt`` names an old file it could not delete, by its path, so the workspace
# upkeep counts it and comes back for it (personal_upkeep.py)
UNDELETED = "undeleted"


def _delete_judged(freed: _Freed, path: str, st, what: str, doubt: set) -> None:
    """Delete the file at ``path`` if it is still the regular file judged (``st``), and count it. One that
    cannot be deleted goes to ``doubt`` as ``(UNDELETED, path)``."""
    if not _same(st, _regular(path)):
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        return                                      # gone since the look: nothing is left to delete
    except OSError:
        doubt.add((UNDELETED, path))
        return
    freed.file(what, st.st_size)


def _free_kernel_files(data_dir: str, workdir: str, name: str, before_ns: int, dry_run: bool,
                       freed: _Freed, doubt: set, memos: bool = True) -> None:
    """Free kernel ``name``'s old caches and build files (:func:`_kernel_old_files`, with its ``memos``). Both go under
    its family held exclusively without waiting, as :func:`free` deletes caches, and are listed
    again under it; the build files also under its build lock, taken without waiting
    (items/buildlock.py), and never while a phase-A build is pending (serve/phased.py:pending_path),
    whose runs read ``phase_a.orig.cubin``. What a request was using stays, counted as in use, and a
    file that cannot be deleted goes to ``doubt`` (:func:`_delete_judged`)."""
    from .. import items
    from ..items.buildlock import build_lock
    from .phased import pending_path
    facts: dict = {}
    listed = _kernel_old_files(data_dir, workdir, name, before_ns, facts, freed, memos)
    if not listed:
        return
    if dry_run:
        for _path, st, what in listed:
            freed.file(what, st.st_size)
        return
    kdir = os.path.join(workdir, name)
    try:
        with items.family.exclusive(data_dir, [name], what=_FREE_WHAT, wait_s=0):
            # checked under the hold, which a delete of the kernel holds too
            if not (items.heads.alive(data_dir, name) and _real_dir(kdir) and _inside(kdir, workdir)):
                return
            # judged again under the hold: an import can land between the first look and the hold
            facts.pop("rebuildable", None)
            listed = _kernel_old_files(data_dir, workdir, name, before_ns, facts, memos=memos)
            builds = [x for x in listed if x[2] == "build"]
            for path, st, what in listed:
                if what != "build":
                    _delete_judged(freed, path, st, what, doubt)
            if not builds:
                return
            with build_lock(data_dir, name, blocking=False) as lock:
                if lock.busy or os.path.lexists(pending_path(workdir, name)):
                    freed.kept["in_use_bytes"] += sum(st.st_size for _p, st, _w in builds)
                    return
                for path, st, what in builds:
                    _delete_judged(freed, path, st, what, doubt)
    except items.ItemError:                        # in use, or its lock cannot be had: kept
        freed.kept["in_use_bytes"] += sum(st.st_size for _p, st, _w in listed)


# ---- kernel folders nothing claims ---------------------------------------------------------------

def _named_kernels(data_dir: str) -> set:
    """Every kernel the item store knows: claimed, holding a head or holding an item."""
    from .. import items
    with items.reading(data_dir) as db:
        return {r[0] for r in db.execute("SELECT kernel FROM kernels UNION SELECT kernel FROM heads "
                                         "UNION SELECT kernel FROM pubs")}


def _unclaimed_folders(data_dir: str, workdir: str, unread: Optional[list] = None) -> list:
    """The folders of the work directory, reached through no link, with a name a kernel could have that
    nothing names: no claim, head or item of the store (:func:`_named_kernels`), no artifact
    (``D/<name>.json``), no project target and no reference twin. A kernel being made is claimed before
    its build writes a file (serve/recompile.py: ``before_write``), and a maker that writes first holds
    the kernel's family, which the free takes without waiting. Nothing when the data directory lies in
    the work directory, whose folders it would then share. Each project document that cannot be read,
    whose targets are then unknown, is added to ``unread`` when it is given (:func:`project_targets`)."""
    from .. import items
    data = os.path.realpath(data_dir)
    if os.path.commonpath((data, os.path.realpath(workdir))) == os.path.realpath(workdir):
        return []
    named = _named_kernels(data_dir)
    targets = project_targets(data_dir, unread)
    return [name for name in sorted(_listdir(workdir))
            if name not in named and name not in targets and not name.startswith(".")
            and items.family.kernel_ok(name) and _kernel_name(name) and not is_twin(name)
            and not any(os.path.lexists(os.path.join(data_dir, name + s)) for s in (".json", ".fast.json"))
            and _real_dir(os.path.join(workdir, name))]


def _free_unclaimed_memos(data_dir: str, workdir: str, name: str, before_ns: int, dry_run: bool, freed: _Freed,
                          doubt: set) -> None:
    """Free the old files of the memos a serve kept beside the kernels for ``name``, a name no kernel claims: a
    deleted kernel's, which its delete missed, or those of a folder nothing claims, whose own free
    (:func:`_free_folder`) takes only the folder. Each is a cache a miss makes again and no plan reads
    (:func:`serve_memo_files`), so each old one goes as a kernel's old caches go (:func:`_free_kernel_files`): under
    the name's family held exclusively without waiting, which a request on a kernel of that name holds, listed again
    under it, and only while it is the file judged (:func:`_delete_judged`). A kernel claimed under the name since
    loses only old caches, as its own free would. The emptied directories stay: they hold no byte the size rule
    counts, and a serve's next memo of that name uses them again."""
    from .. import items
    listed = [(path, st) for path, st in serve_memo_files(workdir, name) if st.st_mtime_ns < before_ns]
    if not listed:
        return
    if dry_run:
        for _path, st in listed:
            freed.file("caches", st.st_size)
        return
    try:
        with items.family.exclusive(data_dir, [name], what=_FREE_WHAT, wait_s=0):
            for path, st in list(serve_memo_files(workdir, name)):
                if st.st_mtime_ns < before_ns:
                    _delete_judged(freed, path, st, "caches", doubt)
    except items.ItemError:                        # in use, or its lock cannot be had: kept
        freed.kept["in_use_bytes"] += sum(st.st_size for _path, st in listed)


def _folder_files(workdir: str, name: str, before_ns: int) -> Tuple[list, bool]:
    """``([(parts below the work directory, lstat)], young)``: the regular files of folder ``name``,
    reached through no link, and whether it, or anything in it, was written at or after ``before_ns``. A
    directory the walk cannot list may hide a new write, so it makes the folder young too."""
    top = os.path.join(workdir, name)
    files, young = [], False
    try:
        young = os.lstat(top).st_mtime_ns >= before_ns
    except OSError:
        return [], True

    def unlisted(_error):
        nonlocal young
        young = True
    for d, dirs, names in os.walk(top, onerror=unlisted):
        for x in dirs + names:
            try:
                st = os.lstat(os.path.join(d, x))
            except OSError:                        # gone since the listing: something writes here
                young = True
                continue
            young = young or st.st_mtime_ns >= before_ns
            if x in names and stat.S_ISREG(st.st_mode):
                files.append(((*os.path.relpath(os.path.join(d, x), workdir).split(os.sep),), st))
        dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
    return files, young


def _folder_part(parts, builds) -> str:
    """The usage part of the file at ``parts`` (below the work directory) of a folder nothing claims, as
    the report counts it (:func:`_kernel_files`, a tree-form build's directory ``builds`` among them), so
    what its free takes leaves the row that holds it."""
    below = parts[1:]
    if below[0] == "plans" and len(below) > 1:
        return _plan_part(os.path.join(*below))
    nested = below[0] in builds and len(below) > 1
    return _work_part(below[1:] if nested else below)[0]


def _remade(below, builds) -> bool:
    """Whether the file at ``below`` (its path's parts below an unclaimed folder) is one a build or tool makes
    again, the only kinds the folder rule takes: a cache :func:`recreatable` or :func:`old_cache` names, or a build
    leftover (:data:`BUILD_FILES`) at the folder's top or in one of its tree builds' directories ``builds``. Any
    other file may be a person's (a note, a notebook, a source, a plan, data, a cubin or PTX they keep), so it keeps
    its folder whole."""
    if _sp().recreatable(below) == "caches" or old_cache(below):
        return True
    return below[-1] in BUILD_FILES and (len(below) == 1 or len(below) == 2 and below[0] in builds)


def _holds_kept(files, builds) -> bool:
    """Whether an unclaimed folder's ``files`` (:func:`_folder_files`) hold one :func:`_remade` does not name."""
    return any(not _remade(parts[1:], builds) for parts, _st in files)


def _folder_kept(name: str, named: _Named, unread: list, files, young: bool, builds) -> Optional[str]:
    """Why the folder ``name`` nothing claims stays whole (a reason of :data:`KEPT_WHY`'s folders), or None: something
    in it is young or cannot be walked, it holds a file no build or tool makes again (:func:`_remade`), the texts keep
    it (:func:`_text_why`), or a project document that cannot be read (``unread``) may claim it."""
    return ("young" if young else "files" if _holds_kept(files, builds) else
            _text_why(named, "folder", {name}) or ("unread" if unread else None))


def _free_folder(data_dir: str, workdir: str, name: str, before_ns: int, dry_run: bool, freed: _Freed,
                 texts: _Texts, named: _Named, unread: list, stopping=lambda: False) -> None:
    """Free the unclaimed folder ``name`` (:func:`_unclaimed_folders`) when nothing keeps it (:func:`_folder_kept`,
    asked with the whole judgment's ``named`` and ``unread`` for the dry run): its files one by one, each only while
    it is the file judged and reached through no link (nofollow.unlink_beneath), then its emptied directories, under
    its family held exclusively without waiting and judged afresh under it, its claim, the texts and its files as
    they are now, with the texts stat'ed again just before the first unlink."""
    from .. import items
    from ..nofollow import _dir_beneath, unlink_beneath
    files, young = _sp()._folder_files(workdir, name, before_ns)
    builds = set(_build_dirs(os.path.join(workdir, name)))
    kept_for = _folder_kept(name, named, unread, files, young, builds)
    if kept_for or dry_run:
        for parts, st in files:
            if kept_for:
                freed.keep("folders", kept_for, st.st_size)
            else:
                freed.file("folder", st.st_size, _folder_part(parts, builds))
        return
    try:
        with items.family.exclusive(data_dir, [name], what=_FREE_WHAT, wait_s=0):
            for _try in range(_TRIES):
                named, unread = texts.now(), []
                claimed = name not in _unclaimed_folders(data_dir, workdir, unread)
                files, young = _sp()._folder_files(workdir, name, before_ns)
                builds = set(_build_dirs(os.path.join(workdir, name)))
                # a folder claimed since (a kernel made with its name) stays as changed; else under its reason now
                reason = CHANGED if claimed else _folder_kept(name, named, unread, files, young, builds)
                if reason:
                    for _parts, st in files:
                        freed.keep("folders", reason, st.st_size)
                    return
                if stopping():
                    return
                if not texts.moved():
                    break
            else:                                  # the texts kept changing: judged again by the next free
                for _parts, st in files:
                    freed.keep("folders", CHANGED, st.st_size)
                return
            for parts, st in files:
                if unlink_beneath(workdir, parts, st):
                    freed.file("folder", st.st_size, _folder_part(parts, builds))
            for d, _dirs, _names in os.walk(os.path.join(workdir, name), topdown=False):
                *up, last = os.path.relpath(d, workdir).split(os.sep)
                try:
                    fd = _dir_beneath(workdir, up)
                except OSError:
                    continue
                try:
                    os.rmdir(last, dir_fd=fd)
                except OSError:                    # not empty: a link or a file that stayed
                    pass
                finally:
                    os.close(fd)
    except items.ItemError:                        # in use, or its lock cannot be had: kept
        freed.kept["in_use_bytes"] += sum(st.st_size for _p, st in files)


def _plan_tops(data_dir: str, workdir: str, kernels, unread: Optional[list] = None) -> Tuple[list, list]:
    """``(directories, files)`` of every plan scope: each kernel's ``plans/``, the workspace's
    ``plan_headers/`` and each project's ``.plans/`` and ``.programs/``, and each kernel's launch spec,
    plan history and bench ledger and each project's documents. A ``projects`` directory that is there but
    cannot be listed is added to ``unread`` when it is given."""
    tops = [os.path.join(workdir, k, "plans") for k in kernels] + [os.path.join(workdir, "plan_headers")]
    # a kernel's bench ledger names the runs its rows measured, so those runs stay with their rows
    files = [os.path.join(workdir, k, f) for k in kernels for f in ("launch_spec.json", PLAN_HISTORY, LEDGER)]
    projects = os.path.join(data_dir, "projects")
    for n in sorted(_names_in(projects, [] if unread is None else unread)):
        p = os.path.join(projects, n)
        if n.endswith((".plans", ".programs")):
            tops.append(p)
        elif n.endswith(".json"):
            files.append(p)
    return tops, files


def _plan_scope(data_dir: str, workdir: str, kernels, unread: Optional[list] = None) -> list:
    """The text files of every plan scope (:func:`_plan_tops`), reached through no link. Each directory of it
    that is there but cannot be listed is added to ``unread`` when it is given, since it may hide any text; one gone
    since the listing above it names nothing, as :func:`_names_in` says. So is each folder of the scope that is a
    link, and each link of any name inside one, as a plan behind it is unknown; a folder that does not exist holds
    no plan."""
    unread = [] if unread is None else unread
    tops, files = _plan_tops(data_dir, workdir, kernels, unread)

    def unlisted(e: OSError) -> None:
        if not isinstance(e, (FileNotFoundError, NotADirectoryError)):
            unread.append(e.filename or top)
    for top in tops:
        st = _lstat_there(top, unread)
        if st is not None and stat.S_ISLNK(st.st_mode):
            unread.append(top)                  # a plan folder that is a link
            continue
        if st is None or not stat.S_ISDIR(st.st_mode):
            continue
        for d, dirs, names in os.walk(top, onerror=unlisted):
            # a link to a folder whose target cannot be read is listed among the files, so a link is looked
            # for in both lists, whatever its name says
            links = [x for x in dirs + names if os.path.islink(os.path.join(d, x))]
            unread += [os.path.join(d, x) for x in links]
            dirs[:] = [x for x in dirs if x not in links]
            files += [os.path.join(d, n) for n in names if n.endswith(_TEXT_SUFFIXES) and n not in links]
    return files


def _old_plan_inputs(data_dir: str, workdir: str, kernels, before_ns: int) -> Tuple[int, int]:
    """``(bytes, files)`` of the plan inputs (:func:`_plan_part`) below every plan scope and in each
    project's ``.inputs/``, last written before ``before_ns``, which a free keeps whole."""
    tops, _files = _plan_tops(data_dir, workdir, kernels)
    tops.remove(os.path.join(workdir, "plan_headers"))          # headers are a person's work
    projects = os.path.join(data_dir, "projects")
    inputs = [os.path.join(projects, n) for n in sorted(_listdir(projects)) if n.endswith(".inputs")]
    size = n = 0
    for top in tops + inputs:
        if not _real_dir(top):
            continue
        for d, dirs, names in os.walk(top):
            dirs[:] = [x for x in dirs if not os.path.islink(os.path.join(d, x))]
            for f in names:
                if top in inputs or _plan_part(f) == "inputs":
                    st = _regular(os.path.join(d, f))
                    if st is not None and st.st_mtime_ns < before_ns:
                        size, n = size + st.st_size, n + 1
    return size, n


# ---- the real free: each batch judged and removed inside one store write, within a time budget --------------------
#
# The whole judgment (free_old) plans what to visit, answers the dry run and picks each batch's candidates; it never
# decides a removal. The real free removes in batches of one kind: runs and their results, BATCH at a time across
# kernels (oldest first), as retention.apply takes versions; then kernel by kernel the .h5 files of runs only a bench
# ledger names and the run scratch groups, BATCH at a time; then the versions, BATCH at a time across kernels, each
# derived one before its base; then kernel by kernel the caches and build files and the plan inputs drawn again from
# their seeds; and last each folder nothing claims.
#
# A batch of store items, or of the files the store's run rules judge (ledger .h5 payloads, run scratch groups):
# 1. takes the families of the kernels it reaches, one at a time, each exclusively without waiting; a busy kernel keeps
#    its items this time, counted as in use;
# 2. outside any store write, reads the texts (_Texts.now), and for a scratch batch its groups' files and an lstat of
#    each of their names; for a version batch it also judges once there, only to read the artifacts its judgment will
#    ask (a version's file set, a source keeper's proof), which never change once published, so the judgment inside
#    the write finds them by publication (_versions_stay's ``artifacts``);
# 3. opens one store write (items.held, _in_write) and inside it: stops when a drain began; keeps the batch, counted
#    as changed while the free ran (CHANGED), when a text moved since step 2 (_Texts.moved, one stat walk) or a
#    scratch name's lstat did; else judges the batch with the judgment's own rule functions in their scoped form,
#    which read only the batch and what its answers rest on (_results_stay through _fresh_why, _versions_stay through
#    _version_scope, version_keeps and retention.protection with a scope, _ledger_h5, usage._unstorable, _protected),
#    and removes what that judgment lets go, in that write. Nothing can change the store between the judgment and the
#    removal, since the write excludes every other writer.
# 4. The write's stat walk and the judgment share IN_WRITE_S, counted from the moment the write is had (_Budget: a
#    check after the walk and between the judgment's steps, and sqlite's progress handler on the write's connection,
#    which interrupts a statement past it); a batch past it removes nothing and is kept, counted as
#    SLOW, and so is a batch whose write could not be had within the store's wait (store_busy,
#    items/database.py:591). So another writer waits for about IN_WRITE_S and a removal of BATCH items, plus the end
#    of the one step under way when the budget passed: a statement sqlite stops at once, but the stat walk, a file
#    read (retention.protection reads the drafts, patch trees and ledgers) or a scan in Python runs to its end.
#    The scoped judgment runs inside the store write with that hard budget of about 1 s (a batch past it is kept and
#    counted), as one function with an optional scope, never a copy.
#
# Why the scoped judgment gives each of the batch the whole store's answer: _fresh_why reads everything whose removal
# overlaps the batch's (items/ref_index.py: removal, reaching), which is everything any first-tier rule of a batch item
# rests on; _version_scope closes a version batch under the versions derived from it and those holding the same
# source, which is everything version_keeps' bases, sources and protection's lineage rest on, and adds every instance
# of their content ids, so retention._resolver resolves each name as over the whole store; and where no index finds
# what names a version (captures, comparisons, a run's sides), a prefilter on the raw document text lets through every
# row the exact rule could match and maybe more, never fewer (retention._naming, retention_projection.runs).
# tests/test_workspace_free_all.py checks the scoped and the whole forms agree on generated stores, and that a
# narrowed scope is caught.
#
# The texts are read before the write and only stat-walked inside it, so a text written between that walk and the
# removal's commit can still lose what it names: that window, which bench6 measures, is the one retention.apply has
# too, wider there (it reads patch trees, ledgers and drafts in retention._judge, retention.py:954, before its
# removal's write, whose check, retention._unchanged, reads only the heads and new publications).
#
# Which lock each writer takes: every writer of the store's rows writes inside a store write (items/__init__.py:366
# writing), which the batch's write excludes; drafts and import markers are written under the kernel's family, bench
# ledgers under their own lock sidecar (serve/ledger_ops.py:26), and plan texts, launch specs, project documents and
# patch trees, and anything outside the serve (an editor, an agent's shell, KSCOPE_H5_ROOTS) under no lock the batch
# holds. A batch takes its families as retention.apply does (retention.py:905-918), each exclusively without waiting,
# then the store write, the lock order every writer keeps (family, then the store), so it cannot deadlock.
#
# The seed inputs and the folders nothing claims, which no store row decides, are judged and removed under the kernel's
# family, with the texts read through again before each group (space_rules._remove_inputs), and stop at any change but
# the free's own removals; a kernel's seed inputs go in holds of space_rules.SEED_HOLD_S plus the group under way.

# the most things one batch judges and removes
BATCH = 200
# the longest a batch's judgment may take inside its store write, in seconds
IN_WRITE_S = 1.0
# how many times the seed line's hold and a folder are judged again when a text changed under them
_TRIES = 3
# the reason of what a batch kept because a text it reads changed before its write, or of what the seed line or a
# folder kept because the workspace changed under it at every try (KEPT_WHY)
CHANGED = "changed"
# the reason of what a batch kept because its judgment inside the store write passed IN_WRITE_S, or the store was
# too busy to give it a write (KEPT_WHY): the next free judges it again
SLOW = "slow"


class _Slow(Exception):
    """A batch's judgment inside its store write passed :data:`IN_WRITE_S`."""


class _Stopped(Exception):
    """A drain began while a batch was judged inside its store write."""


class _Budget:
    """The time a batch's judgment has inside its store write (:data:`IN_WRITE_S`): :meth:`check` between its steps,
    and sqlite's progress handler on the write's connection, which interrupts a statement once it is past;
    :meth:`done` ends it before the removal, which is never cut, and asks last whether a drain began
    (``stopping()``, as retention.apply asks it)."""

    def __init__(self, stopping):
        self.until = time.monotonic() + IN_WRITE_S
        self.on = True
        self.stopping = stopping

    def passed(self) -> bool:
        return self.on and time.monotonic() > self.until

    def check(self) -> None:
        if self.passed():
            raise _Slow()

    def done(self) -> None:
        self.check()
        self.on = False
        if self.stopping():
            raise _Stopped()


def _in_write(data_dir: str, texts: _Texts, stopping, act, unchanged=lambda: True) -> Tuple[str, object]:
    """Inside one store write: ``act(budget)`` -> ``("done", its answer)``, when no drain began (``stopping()``:
    ``("stopped", None)``, asked first and again by :meth:`_Budget.done` just before the removal), no text moved
    since the batch's :meth:`_Texts.now` and ``unchanged()`` answers true (stats and names only, never a file's
    content; else ``(CHANGED, None)``). ``act`` judges with a :class:`_Budget` and removes; ``(SLOW, None)`` when its
    judgment passed the budget (nothing was removed, and the write is rolled back) or the write could not be had
    within the store's wait (store_busy, items/database.py:591)."""
    import sqlite3
    from .. import items
    from ..items import bookmark_keys
    budget = None
    try:
        with items.held(data_dir):                 # the store write every other store writer waits for
            # the budget counts from here, so the stat walk below spends it too (were it to run first,
            # it would go uncounted while every other writer waited)
            budget = _Budget(stopping)
            if stopping():
                return "stopped", None
            if texts.moved() or not unchanged():
                return CHANGED, None
            budget.check()
            with items.database.connection(data_dir) as db:     # the write's own connection (a nested block)
                db.set_progress_handler(lambda: 1 if budget.passed() else 0, 10000)
                try:
                    # the stars read once for this write, which no other writer can change while it is held
                    with bookmark_keys.read_once():
                        return "done", act(budget)
                finally:
                    db.set_progress_handler(None, 0)
    except _Slow:
        return SLOW, None
    except _Stopped:
        return "stopped", None
    except (sqlite3.OperationalError, items.ItemError) as e:
        if budget is not None and budget.passed():
            return SLOW, None                      # a statement the progress handler interrupted
        if isinstance(e, items.ItemError) and e.code == "store_busy":
            return SLOW, None
        raise


def _fresh_why(data_dir: str, refs, named: _Named, before_ns: int, ledger_h5: bool,
               scope: bool = True, doubt: Optional[set] = None) -> Tuple[set, Dict[tuple, str]]:
    """The results' judgment of a batch, now: ``(old, why)``, the first-tier items made before ``before_ns`` and
    :func:`_results_kept`'s reasons, over every item whose removal overlaps the removal of ``refs`` (items.ref_index:
    reaching, removal). Those are all the items whose keeping can keep one of ``refs``: one kept by its own reason
    keeps each item whose removal takes something its removal takes. Without ``scope``, over every item of the
    store, which gives each of ``refs`` the same answer (tests/test_workspace_free_all.py: the scoped and the whole
    forms). An item among them whose document cannot be read stays as :func:`_protected` keeps one, with every item
    whose removal would take it, and goes to ``doubt``, as main's guard over all a removal
    takes does."""
    from .. import items
    from ..items import ref_index
    from .usage import first_tier_doc, older_than
    if not scope:
        with items.reading(data_dir) as db:
            near = {tuple(r) for r in db.execute("SELECT kind,iid FROM pubs")}
    else:
        near = ref_index.reaching(data_dir, ref_index.removal(data_dir, sorted(refs))) if refs else set()
    docs, unread = [], set()
    for kind, iid in sorted(near):
        d = items.get(data_dir, kind, iid)
        if not isinstance(d, dict):
            unread.add((kind, iid))
        elif first_tier_doc(data_dir, dict(d, kind=kind, id=iid)):
            docs.append(dict(d, kind=kind, id=iid))
    old = {(d["kind"], d["id"]) for d in older_than(docs, before_ns)}
    why = _sp()._results_kept(data_dir, docs, old, named, ledger_h5, before_ns, doubt, near)
    for ref in _closure(data_dir, unread):
        why.setdefault(ref, "verdict")
    if doubt is not None:
        doubt |= unread
    return old, why


def _results_stay(data_dir: str, refs, named: _Named, before_ns: int, ledger_h5: bool,
                  check=lambda: None, scope: bool = True, doubt: Optional[set] = None) -> Dict[tuple, str]:
    """Why each of the first-tier items ``refs`` stays now -> ``{ref: reason}``; the others go. One stays while it is
    not old or a reason keeps it (:func:`_fresh_why`, the whole judgment's rules); one no longer first-tier (a loose run
    file something names now) stays as changed. ``check`` is asked between its steps (:class:`_Budget`); ``scope`` and
    ``doubt``: :func:`_fresh_why`'s."""
    from .usage import FIRST_KINDS
    old, why = _fresh_why(data_dir, refs, named, before_ns, ledger_h5, scope, doubt)
    check()
    stays = {}
    for ref in refs:
        if ref in why:
            stays[ref] = why[ref]
        elif ref not in old:
            stays[ref] = "young" if ref[0] in FIRST_KINDS else CHANGED
    return stays


def _version_scope(data_dir: str, ids) -> Tuple[set, set]:
    """``(judged, held)`` of a batch of version item ids ``ids``: ``judged``, every version a judgment of the batch
    rests on: the batch, every version derived from one of them (a lineage parent or base naming its content id, in
    any kernel), every version of the same source and every instance of the same content, closed under all three;
    ``held``, every version whose content id one of them has, which retention._resolver needs to resolve a name as
    over the whole store. Read in one query of the few fields each needs. The closure may take more than the
    judgment needs (a lineage of any kind, a name in any kernel), which only widens it."""
    from .. import items
    from ..versions import content_id
    with items.reading(data_dir) as db:
        rows = db.execute("SELECT iid,json_extract(document,'$.meta.id'),"
                          "json_extract(document,'$.meta.lineage.parent_id'),"
                          "json_extract(document,'$.meta.lineage.base_version_id'),"
                          "json_extract(document,'$.meta.hashes.source_sha256') "
                          "FROM pubs WHERE kind='version'").fetchall()
    vid_of: Dict[str, str] = {}
    by_vid: Dict[str, set] = {}
    children: Dict[str, set] = {}
    source_of: Dict[str, str] = {}
    by_source: Dict[str, set] = {}
    for iid, vid, parent, base, source in rows:
        vid = vid if isinstance(vid, str) else iid  # as retention.versions_held takes it
        vid_of[iid] = vid
        by_vid.setdefault(vid, set()).add(iid)
        for name in (parent, base):
            if content_id(name) is not None:
                children.setdefault(content_id(name), set()).add(iid)
        if isinstance(source, str):
            source_of[iid] = source
            by_source.setdefault(source, set()).add(iid)
    judged: set = set()
    todo = [i for i in ids if i in vid_of]
    while todo:
        iid = todo.pop()
        if iid in judged:
            continue
        judged.add(iid)
        todo += by_vid[vid_of[iid]]
        todo += children.get(vid_of[iid], ())
        todo += by_source.get(source_of.get(iid), ())
    return judged, {i for v in {vid_of[j] for j in judged} for i in by_vid[v]}


def _versions_stay(data_dir: str, workdir: str, refs, named: _Named, before_ns: int, ledger_h5: bool,
                   check=lambda: None, scope: bool = True, artifacts: Optional[dict] = None) -> Dict[tuple, str]:
    """Why each of the version items ``refs`` stays now -> ``{ref: reason}``; the others go. One goes while
    :func:`version_keeps` lets it go over the store as it is now, while its file set and the one of the version keeping
    its source read the same again from their artifacts (never from the memo, :func:`_still_holds`), and while no
    version staying is derived from it, the versions of ``refs`` that stay among them (retention._bases_of, as
    retention._judge asks it). With ``scope`` (a batch inside its store write) every rule reads only what the batch's
    answers rest on (:func:`_version_scope`, the section above); without it, the whole store, which gives the same
    answers. ``artifacts`` keeps what an artifact said, by version and publication, across two judgments of one batch;
    ``check`` is asked between the steps (:class:`_Budget`)."""
    from .. import items, retention
    from ..items import retention_projection
    artifacts = {} if artifacts is None else artifacts
    batch = [v for _k, v in refs]
    judged, held_ids = _sp()._version_scope(data_dir, batch) if scope else (None, None)
    check()
    versions = [dict(d, _publication=p) for d, p in items.list_located(data_dir, "version", iids=judged)]
    held = retention.versions_held(data_dir, held_ids)
    # the runs that may measure one of them, by item id or content id (version_keeps' "verdict")
    runs = retention_projection.runs(data_dir, None if judged is None else
                                     {d["id"] for d in versions} | {e["vid"] for e in held.values()})
    check()
    _old, why = _fresh_why(data_dir, [("version", d["id"]) for d in versions], named, before_ns, ledger_h5,
                           scope)
    check()
    covers: dict = {}
    stays = _sp().version_keeps(data_dir, workdir, versions, before_ns, runs, set(why), named, held, covers, scope=scope,
                          artifacts=artifacts)
    check()

    def file_set(d) -> Optional[str]:
        key = ("files", d["id"], d.get("_publication"))
        if key not in artifacts:
            artifacts[key] = _read_file_set(data_dir, d)
        return artifacts[key]

    def holds(keeper, files) -> bool:
        if keeper is None or files is not None:
            return keeper is not None and file_set(keeper) == files
        key = ("proof", keeper["id"], keeper.get("_publication"))
        if key not in artifacts:
            artifacts[key] = _still_holds(data_dir, keeper, None)
        return artifacts[key]
    go = {v for v in batch if v in covers and v in held}
    for v in sorted(go):
        d, files, keeper = covers[v]
        if file_set(d) != files or not holds(keeper, files):
            go.discard(v)
            stays[v] = "source"
        check()
    parents = retention._parents(held, retention._resolver(held))
    while kept := go & retention._bases_of(parents, [v for v in held if v not in go], held):
        go -= kept
        stays.update(dict.fromkeys(kept, "base"))
    return {("version", v): stays.get(v, CHANGED) for v in batch if v not in go}


def _keep(tally: dict, kind: str, reason: str, size: int, n: int = 1) -> None:
    """Count ``n`` things of ``size`` bytes a batch kept, by kind and reason, for free_old's answer."""
    got = tally.setdefault("kept", {}).setdefault((kind, reason), [0, 0])
    got[0] += size
    got[1] += n


def _free_store_batch(data_dir: str, refs, stay, texts: _Texts, stopping, tally: dict, prejudge=None,
                      doubt: Optional[set] = None) -> None:
    """Remove those of the store items ``refs`` that the batch's judgment lets go (the section above). First the family
    of every kernel their removals reach is taken exclusively without waiting, one at a time; an item whose removal
    reaches a busy kernel (or an item of no kernel) stays, its bytes counted as in use. With ``doubt`` (the workspace
    upkeep's, :func:`free_old`) an item whose kernel cannot be told, one of no kernel or whose owner's document cannot
    be read, stays and goes to ``doubt`` instead, as usage.remove_oldest keeps it. Then the texts are read, and
    ``prejudge(refs, named)``, when given, judges once outside the write to read what the judgment inside it will ask
    of the artifacts. Inside one store write (:func:`_in_write`) each item's removal is asked again (one that reaches a
    kernel the batch does not hold now stays, in use), ``stay(refs, named, check)`` (:func:`_results_stay`,
    :func:`_versions_stay`) says why each that stays stays, and the rest is removed (items.remove, which takes what
    they own and the comparisons naming them). What stays is counted in ``tally["kept"]``, by kind and reason: a
    batch kept whole as changed or slow under that reason."""
    import contextlib
    from .. import items
    from ..items import ref_index
    from .usage import _root_document, _tally
    root = items.family.root
    with items.reading(data_dir) as db:
        reach = {ref: ref_index.removal(data_dir, [ref], db=db) for ref in refs}
    reach = {ref: taken for ref, taken in reach.items() if taken}          # an item gone already is done
    if doubt is not None:
        for ref in sorted(reach):
            doc = items.get(data_dir, *ref)
            owner = _root_document(data_dir, doc) if isinstance(doc, dict) else {}
            if not (owner.get("kernel") and all(isinstance(k, str) and k for k, _size in reach[ref].values())):
                doubt.add(ref)
                del reach[ref]
    in_use = set()

    def kind_of(ref) -> str:
        return "versions" if ref[0] == "version" else "results"

    def size_of(taken) -> int:
        return sum(size or 0 for _k, size in taken.values())

    with contextlib.ExitStack() as families:
        holding = set()
        kernels = {k for taken in reach.values() for k, _size in taken.values() if isinstance(k, str) and k}
        for kernel in sorted(kernels):
            try:
                families.enter_context(items.family.exclusive(data_dir, [kernel], what=_FREE_WHAT, wait_s=0))
                holding.add(root(kernel))
            except items.family.FamilyBusy:
                pass

        def ours(refs, taken) -> list:
            """Those of ``refs`` whose removal (``taken``) reaches only kernels this batch holds; the bytes of each
            other one are counted as in use, once."""
            out = []
            for ref in refs:
                if all(isinstance(k, str) and k and root(k) in holding for k, _size in taken[ref].values()):
                    out.append(ref)
                elif ref not in in_use:
                    in_use.add(ref)
                    tally["busy_bytes"] += size_of(taken[ref])
            return out
        mine = ours(list(reach), reach)
        if not mine or stopping():
            return
        named = texts.now()
        if prejudge is not None:
            prejudge(mine, named)

        def act(budget: _Budget):
            taken = {ref: ref_index.removal(data_dir, [ref]) for ref in mine}
            judged = ours([ref for ref in mine if taken[ref]], taken)          # an item gone meanwhile is done
            stays = stay(judged, named, budget.check) if judged else {}
            go = [ref for ref in judged if ref not in stays]
            budget.done()
            removed = items.remove(data_dir, go, retire_readers=False, references=True) if go else []
            return taken, stays, go, removed
        state, got = _sp()._in_write(data_dir, texts, stopping, act)
    if state == "stopped":
        return
    if state != "done":                            # changed or slow: the whole batch stays for the next free
        for ref in mine:
            if ref not in in_use:
                _keep(tally, kind_of(ref), state, size_of(reach[ref]))
        return
    taken, stays, go, removed = got
    sizes = {item: size for ref in go for item, (_k, size) in taken[ref].items()}
    for item in removed:
        _tally(tally, item[0], sizes.get(item) or 0)
    for ref, reason in stays.items():
        _keep(tally, kind_of(ref), reason, size_of(taken[ref]))


# ---- the .h5 files of runs only a bench ledger names ---------------------------------------------

def _ledger_h5(data_dir: str, runs: Dict[str, str], before_ns: int) -> list:
    """``[(kernel, run id, payload id, publication, bytes)]``: the .h5 payloads (role ``h5``) the runs
    ``runs`` (``{run id: kernel}``) own, each published and made before ``before_ns``: a run's .h5
    published again since then is not old, whatever the run's age. Read through the owner index, so a batch's
    few runs read only their own payloads."""
    from .. import items
    from ..items.run_payloads import H5
    if not runs:
        return []
    with items.reading(data_dir) as db:
        rows = db.execute("SELECT iid,owner_id,name,byte_size FROM pubs WHERE kind='payload' AND owner_kind='run' "
                          "AND owner_id IN (SELECT value FROM json_each(?)) "
                          "AND json_extract(document,'$.meta.role')=? AND published_ns<? "
                          "AND json_extract(document,'$.created_ns')<?",
                          (json.dumps(sorted(runs)), H5, before_ns, before_ns)).fetchall()
    return [(runs[rid], rid, iid, name, size or 0) for iid, rid, name, size in rows if rid in runs]


def _free_ledger_h5(data_dir: str, kernel: str, rows: list, texts: _Texts, before_ns: int, freed: _Freed,
                    stopping) -> None:
    """Remove kernel ``kernel``'s .h5 payloads the plan listed (``rows``, at most :data:`BATCH` of :func:`_ledger_h5`'s,
    so no write grows with a kernel's size; their files are erased after the commit, as items.remove
    queues them), under its family held exclusively without waiting, as a store batch removes (the section above
    :data:`BATCH`): inside one store write, the judgment of each run the results' judgment still keeps for a bench
    ledger alone (:func:`_fresh_why`, which asks the retention rules too), each payload still at the publication
    judged and made before ``before_ns``, that no text keeps (:func:`_text_why`, with the line on), as the two-run .h5
    rule removes a run's .h5 (serve/run_h5.py:_prune_h5), and the removal of the payloads it lets go. The run and its
    notes stay. A planned payload that stays is counted under the results' reason that keeps it now (its run's, or a
    text's, or young when it was published again), or under the line as changed or slow when the batch was kept whole;
    one gone meanwhile is not counted."""
    from .. import items
    from ..items.run_payloads import KIND
    runs = sorted({rid for _k, rid, _i, _n, _s in rows})
    try:
        with items.family.exclusive(data_dir, [kernel], what=_FREE_WHAT, wait_s=0):
            if stopping():
                return
            named = texts.now()

            def act(budget: _Budget):
                _old, why = _fresh_why(data_dir, [("run", r) for r in runs], named, before_ns, False)
                budget.check()
                ledger = {r: kernel for r in runs if why.get(("run", r)) == "ledger"}
                now = {row[2]: row for row in _sp()._ledger_h5(data_dir, ledger, before_ns)}
                stays = {}
                for _k, rid, iid, _n, _s in rows:
                    if iid in now:
                        reason = _text_why(named, KIND, {iid, rid}, ledger_h5=True)
                    elif items.get(data_dir, KIND, iid) is None:
                        continue                   # gone meanwhile
                    elif why.get(("run", rid)) == "ledger":
                        reason = "young"           # published again since the plan
                    else:
                        reason = why.get(("run", rid)) or CHANGED     # its run kept now, or no longer the ledger's
                    if reason:
                        stays[iid] = reason
                expected = {(KIND, iid): row[3] for iid, row in now.items() if iid not in stays}
                budget.done()
                gone = items.remove(data_dir, sorted(expected), expected=expected,
                                    retire_readers=False) if expected else []
                return stays, gone
            state, got = _sp()._in_write(data_dir, texts, stopping, act)
    except items.family.FamilyBusy:                # in use: kept
        freed.kept["in_use_bytes"] += sum(s for _k, _r, _i, _n, s in rows)
        return
    if state == "stopped":
        return
    if state != "done":                            # changed or slow: every planned payload stays for the next free
        for _k, _r, _i, _n, size in rows:
            freed.keep("ledger_h5", state, size)
        return
    stays, gone = got
    gone = {tuple(ref) for ref in gone}
    for _k, _r, iid, _n, size in rows:
        if (KIND, iid) in gone:
            freed.file("ledger", size)
        elif iid in stays:
            freed.keep("ledger_h5" if stays[iid] == CHANGED else "results", stays[iid], size)


def _lstat_names(d: str, names) -> dict:
    """``{name: its lstat signature, or None when it is not there}`` of each of ``names`` in directory ``d``: stats
    only, which a scratch batch compares inside its store write."""
    out = {}
    for name in names:
        try:
            out[name] = stat_sig(os.lstat(os.path.join(d, name)))
        except OSError:
            out[name] = None
    return out


def _free_scratch(data_dir: str, workdir: str, kernel: str, planned, texts: _Texts, before_ns: int,
                  ledger_h5: bool, stopping, tally: dict, ledger_ids=frozenset(), doubt: Optional[set] = None) -> None:
    """Remove kernel ``kernel``'s run scratch groups the plan listed (``planned``, at most :data:`BATCH` of
    usage._scratch_doc's, so the unlinks and lstats inside the write never grow with a kernel's size;
    no store row stands for a group, so its files go inside the write, not after it), under the power store's runs
    lock and the kernel's family, as usage._remove_scratch holds them, and as a store batch removes (the section above
    :data:`BATCH`). Outside the write: the texts, the groups' files (usage._scratch_files, which reads a pair's .h5)
    and an lstat of each of their names. Inside one store write, when the lstats are as they were: the judgment of
    each group nothing can store still (usage._unstorable), whose newest file, a series a copy wrote since among them,
    is older than ``before_ns``, that no text keeps (:func:`_text_why`) and that names no run the retention rules keep
    (:func:`_protected`), as :func:`_results_kept` judges it, and the unlink of the files it lets go. A planned group
    that stays is counted under its reason now, or as changed when its run's row was stored since, or the batch's
    reason (changed or slow) when it was kept whole; a group the whole judgment gave the line ledger_h5 (``ledger_ids``,
    whose bytes the dry run counts as that line's) is counted as :func:`_free_ledger_h5` counts its .h5 files, as
    changed or slow under that line and under any other reason under the results; one whose files are gone is not
    counted. A KernelBox series a run still had to copy goes uncopied (power_store.note_reaped). A file whose delete
    is refused fails the free, as usage._remove_scratch does, but with ``doubt`` (the workspace upkeep's) it stays,
    named there as ``(UNDELETED, path)``, and the group's other files go; a group whose every delete was refused
    counts as nothing freed and its run is not noted reaped."""
    from .. import items
    from .power_store import KINDS, note_reaped, payload_path, runs_locked
    from .usage import SCRATCH, _scratch_doc, _scratch_files, _tally, _unstorable, made_ns
    runs = {d["run"] for d in planned}
    names = sorted({fn for d in planned for fn in d["files"]} | {run + ".h5" for run in runs}
                   | {payload_path("", run, k) for run in runs for k in KINDS})
    runs_dir = os.path.join(workdir, kernel, "runs")

    def unlink(go) -> list:
        """Delete the groups ``go``'s files -> the runs whose files are gone, but for refused ones."""
        reaped = []
        for run, files in go.items():
            freed, refused = 0, 0
            for fn, (size, _mtime) in files.items():
                path = os.path.join(runs_dir, fn)
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    continue
                except OSError:
                    if doubt is None:
                        raise
                    doubt.add((UNDELETED, path))
                    refused += 1
                    continue
                freed += size
            if refused < len(files):
                _tally(tally, SCRATCH, freed)
                reaped.append(run)
        return reaped
    try:
        with runs_locked(data_dir), items.family.exclusive(data_dir, [kernel], what=_FREE_WHAT, wait_s=0):
            if stopping():
                return
            there = _lstat_names(runs_dir, names)  # before the first look at the files
            named = texts.now()
            groups = {r: f for r, f in _scratch_files(workdir, kernel, names).items() if r in runs}

            def act(budget: _Budget):
                unstorable = _unstorable(data_dir, workdir, kernel, groups)
                stays = dict.fromkeys((r for r in groups if r not in unstorable), CHANGED)     # its row stored since
                docs = {run: _scratch_doc(kernel, run, files) for run, files in unstorable.items()}
                # the retention rules asked once for the whole batch, so the stars are read once, not once a group
                kept = _protected_stored(data_dir, {("run", r) for d in docs.values() for r in _scratch_runs(d)}) \
                    if docs else set()
                budget.check()
                go = {}
                for run, files in unstorable.items():
                    doc = docs[run]
                    of = _scratch_runs(doc)
                    reason = "young" if made_ns(doc) >= before_ns else (
                        _text_why(named, SCRATCH, of, ledger_h5)
                        or ("verdict" if {("run", r) for r in of} & kept else None))
                    if reason:
                        stays[run] = reason
                    else:
                        go[run] = files
                    budget.check()
                budget.done()
                return stays, unlink(go)
            # inside the write only an lstat of each name, never an .h5 file's attributes
            state, got = _sp()._in_write(data_dir, texts, stopping, act, lambda: _lstat_names(runs_dir, names) == there)
            if state == "done" and got[1]:
                note_reaped(data_dir, sorted(got[1]))
    except items.family.FamilyBusy:
        tally["busy_bytes"] += sum(d.get("bytes") or 0 for d in planned)
        return
    if state == "stopped":
        return
    stays = got[0] if state == "done" else dict.fromkeys((d["run"] for d in planned), state)
    for d in planned:
        reason = stays.get(d["run"])
        if reason:                                 # a ledger run's group as _free_ledger_h5 counts its .h5 files
            kind = "ledger_h5" if d["id"] in ledger_ids and reason in (CHANGED, SLOW) else "results"
            _keep(tally, kind, reason, d.get("bytes") or 0)


def _root_sizes(data_dir: str) -> Dict[tuple, int]:
    """Each item's bytes with those of everything it owns, under the item at the top of its owner
    chain, read in one statement."""
    from .. import items
    with items.reading(data_dir) as db:
        rows = db.execute("SELECT kind,iid,owner_kind,owner_id,byte_size FROM pubs").fetchall()
    owner = {(k, i): (ok, oi) for k, i, ok, oi, _s in rows if ok}
    out: Dict[tuple, int] = {}
    for kind, iid, _ok, _oi, size in rows:
        ref = (kind, iid)
        for _ in range(16):
            if ref not in owner:
                break
            ref = owner[ref]
        out[ref] = out.get(ref, 0) + (size or 0)
    return out


def lines_on(lines=None) -> dict:
    """``{line: on}`` of every optional line (:data:`LINES`): each one ``lines`` names is on and every
    other off, or each at its default when ``lines`` is None."""
    return {k: (default if lines is None else k in lines) for k, default in LINES.items()}


def free_old(data_dir: str, workdir: str, older_than_days, *, dry_run: bool = False,
             now_ns: Optional[int] = None, lines=None, stop: Optional[Callable[[], bool]] = None,
             doubt: Optional[set] = None) -> dict:
    """Delete what was last written more than ``older_than_days`` days ago (0: everything) and can
    be made again or that nothing names (the section above), or with ``dry_run`` say what would go
    and delete nothing. ``lines`` names the optional lines (:data:`LINES`) that are on, None their
    defaults. ``stop``, asked between two batches, inside each batch's store write and before each group
    of plan inputs, ends a real free early once it answers true (a release's drain,
    usage.py:_op_workspace_free): each batch is whole or not begun, and the next free judges what is left
    afresh. The answer is ``{freed_bytes
    (would_free_bytes for a dry run), kept_bytes, parts, counts, kinds, kept, lines, stopped}``:

    - ``parts``: the bytes freed from each part of the popover's breakdown (results, caches, builds,
      inputs for the plan inputs drawn again from their seeds, and work for the kernel folders nothing
      claims);
    - ``counts``: how many of each thing (:data:`COUNTS`): runs, run notes, captures (traces, ktime
      timings, NCU reports), comparisons, failed runs, run files, cache files, build files, versions,
      the .h5 files of runs only a bench ledger names, the files of folders nothing claims and the plan
      inputs drawn again from their seeds;
    - ``kinds``: the bytes freed of each kind (:data:`KINDS`);
    - ``kept``: ``in_use_bytes``, the old data a request was using (the kernel or its build), which
      stayed, ``imported_kernels``, how many imported kernels keep every file of theirs, and for each
      kind and reason of :data:`KEPT_WHY` the old bytes (``<kind>.<reason>``) and things
      (``<kind>.<reason>.n``) that stayed for it;
    - ``kept_bytes``: ``in_use_bytes``;
    - ``lines``: whether each optional line was on;
    - ``stopped``: whether ``stop`` ended a real free before it was done.

    A dry run takes no lock, so a real free can free less than it said. A run's scratch files stay
    whole when one of them was written since the cutoff, as a request fetching a file of an old run
    does (:func:`_free_scratch` ages a group by its newest file).

    With ``doubt``, a set, it is the workspace upkeep's call (personal_upkeep.py), which takes only what a new run
    or build makes again, as docs/design/PERSONAL_RETENTION.md section 5.1 says: results, caches and build
    leftovers. Versions, kernel folders nothing claims and the memos beside the kernels of a name no kernel claims
    (:func:`_free_unclaimed_memos`), the optional lines' files (both lines off) and the tools' memos only
    :func:`old_cache` names stay.

    Whatever it cannot judge it keeps: a candidate with no time, one whose document or owner cannot be
    read, and every candidate when a plan-scope text cannot be read whole (the texts' ``unread``). Each goes to
    ``doubt``, as ``(kind, id)``, which the workspace upkeep counts in its answer, and so does an old cache, build
    or run scratch file that could not be deleted, as ``(UNDELETED, path)``. When a plan-scope text cannot be read
    whole, every kernel's old cache and build files stay too, each in ``doubt`` as ``(caches or build, path)``. A
    plan that can be read protects no cache or build file, as those are files the code that writes them already
    deletes or replaces freely, and the next build makes again (:data:`MEMO_DEPS`). Without a ``doubt`` of the
    caller's, as in the owner's free, a refused delete of a run scratch file fails the free."""
    from .. import items, retention
    from . import usage
    from .usage import SCRATCH, all_kernels
    started = time.time_ns()
    now = started if now_ns is None else int(now_ns)
    before = now - int(round(float(older_than_days) * DAY_NS))
    upkeep = doubt is not None
    doubt = set() if doubt is None else doubt
    on = lines_on([] if upkeep else lines)
    freed = _Freed()
    tally = usage.new_tally()
    kernels = [k for k in _sp()._claimed(data_dir) if items.family.kernel_ok(k)]
    scope = sorted(set(kernels) | set(all_kernels(data_dir, workdir)))
    # the whole judgment, which answers the dry run and plans what the real free visits (each batch is judged again)
    docs = usage.first_tier(data_dir, workdir)
    candidates = usage.older_than(docs, before)
    old = {(d["kind"], d["id"]) for d in candidates}
    doubt |= {(d["kind"], d["id"]) for d in docs if usage.made_ns(d) is None}     # no time: kept by older_than
    # every text the free judges by, read now, and read again for each batch (what changed since)
    texts = _Texts(data_dir, workdir)
    named = texts.now()
    # a plan-scope text that cannot be read whole: what the plans name is not known, so every candidate stays
    # (_text_why's "unread"), and every old cache and build file too (below)
    plans_unknown = bool(named.unread)
    if plans_unknown:
        doubt |= old
    why = _sp()._results_kept(data_dir, docs, old, named, on["ledger_h5"], before, doubt)
    if upkeep:                                     # the upkeep removes no version (section 5.1)
        kept_versions, second, old_versions = {}, [], []
    else:
        versions = [dict(d, _publication=p) for d, p in items.list_located(data_dir, "version")]
        held = retention.versions_held(data_dir)
        kept_versions = _sp().version_keeps(data_dir, workdir, versions, before, docs, set(why), named, held)
        second = usage.second_tier(data_dir, None, docs=versions)
        # each derived version (a patch or inline-SASS state's) goes before the versions it is derived from, as
        # retention.apply takes them
        parents = retention._parents(held, retention._resolver(held))
        old_versions = usage.older_than(second, before)
        order = {iid: n for n, iid in enumerate(retention._children_first(parents, [d["id"] for d in old_versions]))}
        old_versions.sort(key=lambda d: order[d["id"]])
    keep = set(why) | {("version", v) for v in kept_versions}
    ledger = _sp()._ledger_h5(data_dir, {d["id"]: d.get("kernel") for d in candidates
                                   if d["kind"] == "run" and why.get(("run", d["id"])) == "ledger"}, before)
    # a ledger run's scratch files, which go with the line ledger_h5 and are its bytes, not the results'
    ledger_scratch = [d for d in candidates if d["kind"] == SCRATCH and (SCRATCH, d["id"]) not in why
                      and _scratch_runs(d) & named.ledger_runs] if on["ledger_h5"] else []
    # the kernel folders nothing claims, and why each stays: the texts' rule, or a project document that cannot be
    # read, whose targets may claim any of them
    unread_projects: list = []
    folders = [] if upkeep else _unclaimed_folders(data_dir, workdir, unread_projects)

    # what stays, by kind and reason: each old root item once, with all it owns
    sizes = _root_sizes(data_dir)
    in_ledger = {}
    for _k, rid, _i, _n, size in ledger:
        in_ledger[rid] = in_ledger.get(rid, 0) + size
    for d in candidates:
        reason = why.get((d["kind"], d["id"]))
        if reason and not d.get("owner"):
            size = d["bytes"] if d["kind"] == SCRATCH else sizes.get((d["kind"], d["id"]), 0)
            # a ledger run's scratch files are the line ledger_h5's bytes, which it frees when on (ledger_scratch)
            kind = "ledger_h5" if d["kind"] == SCRATCH and reason == "ledger" else "results"
            freed.keep(kind, reason, size - in_ledger.get(d["id"], 0))
    for iid, reason in kept_versions.items():
        freed.keep("versions", reason, sizes.get(("version", iid), 0))
    if not on["ledger_h5"]:
        for _k, _rid, _i, _n, size in ledger:
            freed.keep("ledger_h5", "ledger", size)
    # the plan inputs a Run draws again from their seeds, of the claimed kernels no import brought, and every
    # other old plan input, which stays; an unclaimed folder's are said with the folder's own files
    from . import space_rules
    claimed = set(kernels)
    seeds = [(p, size) for p, size in space_rules.regenerable_inputs(data_dir, workdir, before, set())
             if os.path.relpath(p, workdir).split(os.sep)[0] in claimed]
    seed_kernels = sorted({os.path.relpath(p, workdir).split(os.sep)[0] for p, _s in seeds})
    seed_kernels = [k for k in seed_kernels if not space_rules._imported(data_dir, workdir, k)]
    seeds = [(p, size) for p, size in seeds if os.path.relpath(p, workdir).split(os.sep)[0] in seed_kernels]
    # the plan inputs a Run draws again stay whole while the texts may read or name any of them (_text_why)
    seeds_kept = "seeds" if not on["seed_inputs"] else _text_why(named, "seed", ())
    if seeds_kept:
        freed.keep("seed_inputs", seeds_kept, sum(size for _p, size in seeds), len(seeds))
    size, n = _old_plan_inputs(data_dir, workdir, [k for k in scope if k not in set(folders)], before)
    freed.keep("inputs", "plan", size - sum(s for _p, s in seeds), n - len(seeds))

    stopping = stop or (lambda: False)
    if dry_run:
        usage.plan_candidates(data_dir, None, float("inf"), workdir, before_ns=before, tiers=(1, 2),
                              tally=tally, keep=keep, first=docs, second=second)
        if on["ledger_h5"]:
            for _k, _rid, _i, _n, size in ledger:
                freed.file("ledger", size)
    else:
        # the real free: what the whole judgment let go, judged again in batches, each inside the store write that
        # removes it (the section above _free_store_batch)
        results = [(d["kind"], d["id"]) for d in candidates
                   if d["kind"] != SCRATCH and (d["kind"], d["id"]) not in keep]
        for i in range(0, len(results), _sp().BATCH):
            if stopping():
                break
            _free_store_batch(data_dir, results[i:i + _sp().BATCH],
                              lambda refs, said, check: _results_stay(data_dir, refs, said, before, on["ledger_h5"],
                                                                      check, doubt=doubt),
                              texts, stopping, tally, doubt=doubt if upkeep else None)
        scratch: Dict[str, list] = {}
        for d in candidates:
            if d["kind"] == SCRATCH and (SCRATCH, d["id"]) not in keep:
                scratch.setdefault(d["kernel"], []).append(d)
        by_kernel: Dict[str, list] = {}
        for row in ledger if on["ledger_h5"] else ():
            by_kernel.setdefault(row[0], []).append(row)
        # kernel by kernel, each in batches of at most BATCH, so no store write grows with a kernel's size
        ledger_ids = {d["id"] for d in ledger_scratch}
        for name in sorted(set(scratch) | set(by_kernel)):
            rows, groups = by_kernel.get(name, []), scratch.get(name, [])
            for i in range(0, len(rows), _sp().BATCH):
                if stopping():
                    break
                _free_ledger_h5(data_dir, name, rows[i:i + _sp().BATCH], texts, before, freed, stopping)
            for i in range(0, len(groups), _sp().BATCH):
                if stopping():
                    break
                _sp()._free_scratch(data_dir, workdir, name, groups[i:i + _sp().BATCH], texts, before, on["ledger_h5"], stopping,
                              tally, ledger_ids, doubt=doubt if upkeep else None)
        ledger_scratch = [d for d in ledger_scratch if not any(
            os.path.lexists(os.path.join(workdir, d["kernel"], "runs", f)) for f in d.get("files") or ())]
        going = [d["id"] for d in old_versions if ("version", d["id"]) not in keep]
        for i in range(0, len(going), _sp().BATCH):
            if stopping():
                break
            artifacts: dict = {}               # what the batch's artifacts said, by publication, for both its judgments
            _free_store_batch(
                data_dir, [("version", v) for v in going[i:i + _sp().BATCH]],
                lambda refs, said, check: _versions_stay(data_dir, workdir, refs, said, before, on["ledger_h5"], check,
                                                         artifacts=artifacts),
                texts, stopping, tally,
                prejudge=lambda refs, said: _versions_stay(data_dir, workdir, refs, said, before, on["ledger_h5"],
                                                           artifacts=artifacts))
        # what a batch's own judgment kept that the whole judgment let go, by its reason (changed or slow: all of it)
        for (kind, reason), (size, n) in tally.get("kept", {}).items():
            freed.keep(kind, reason, size, n)
    freed.results(tally)
    moved = sum(d["bytes"] for d in ledger_scratch)
    freed.kinds["results"] -= moved
    freed.kinds["ledger_h5"] += moved
    for name in kernels:
        if imported(data_dir, workdir, name):
            freed.kept["imported_kernels"] += 1
        if plans_unknown:               # and so does every cache and build file
            doubt |= {(what, path) for path, _st, what in _kernel_old_files(data_dir, workdir, name, before, {},
                                                                            memos=not upkeep)}
        elif not stopping():
            _free_kernel_files(data_dir, workdir, name, before, dry_run, freed, doubt, memos=not upkeep)
    # the memos beside the kernels of every name no kernel claims, as the kernel folders nothing claims go: in the
    # owner's free alone, and only while every plan text can be read (_free_unclaimed_memos)
    if not (upkeep or plans_unknown):
        for name in sorted(set(_listdir(os.path.join(workdir, SERVE_MEMOS))) - set(kernels)):
            if items.family.kernel_ok(name) and not stopping():
                _free_unclaimed_memos(data_dir, workdir, name, before, dry_run, freed, doubt)
    if not seeds_kept and dry_run:
        for _p, size in seeds:
            freed.file("seed", size)
    elif not seeds_kept:
        # the seed line's own view of the texts, which no other reader refreshes: a change a dry run or the hourly
        # rules pass read first would otherwise be used up for this free's next refresh
        bound = space_rules._Texts(data_dir, workdir, extra_roots=True)
        # the files the whole free removed, which no refresh of that shared view counts as a change, so one kernel's
        # removals never use up the next kernel's tries
        removed: set = set()
        for name in seed_kernels:
            if stopping():
                break
            _sp()._free_seeds(data_dir, workdir, name, before, texts, bound, freed, stopping,
                        [(p, s) for p, s in seeds if os.path.relpath(p, workdir).split(os.sep)[0] == name], removed)
    for name in folders:
        if stopping():
            break
        _free_folder(data_dir, workdir, name, before, dry_run, freed, texts, named, unread_projects, stopping)
    return dict(freed.answer(dry_run, on), stopped=not dry_run and stopping())


def _free_seeds(data_dir: str, workdir: str, name: str, before_ns: int, texts: _Texts, bound, freed: _Freed,
                stopping, planned: list, removed: set) -> None:
    """Judge and remove kernel ``name``'s plan inputs drawn again from their seeds (``planned``, ``[(path, bytes)]``
    of the whole judgment's), in holds of its family taken exclusively without waiting, each space_rules.SEED_HOLD_S
    long from taking it plus at most the group under way: the texts' rule (:func:`_text_why`, which keeps them all
    while a plan's code reads files or a text cannot be read), then the seed line's own walk
    (space_rules.free_regenerable over ``bound``, its texts), which reads the texts through again with every H5 path
    resolved again first and before each group goes, and stops at any change but the free's own removals, or a drain.
    A hold that stopped at a change is judged again, at most :data:`_TRIES` times. What stays of what the whole
    judgment let go is counted: under the texts' reason when they keep it now, or the seed line's own view's
    (space_rules._Texts.keep_why: "reads" when a text's code may pick any input, "unread" when a text could not be
    read whole or a path cannot be judged), under the reason a group judged in a hold stayed for, and as changed
    while the free ran when the tries ran out or the kernel was imported or deleted since. ``removed``, the files the
    whole free removed, is shared by every kernel's holds, so no kernel's removals count as a change for the next."""
    from .. import items
    from . import space_rules
    # kept across the holds (space_rules.free_regenerable): the groups judged, the files removed, and what stayed
    seen = {"visited": set(), "removed": removed, "kept_by": {}, "kept_paths": set()}
    planned_bytes = sum(size for _p, size in planned)

    def keep(reason: str) -> None:
        if bound.keep_all:                         # the seed line lists no group now: what the plan listed, still there
            left = [size for path, size in planned
                    if path not in seen["removed"] and path not in seen["kept_paths"] and os.path.lexists(path)]
        else:
            left = [st.st_size for g in space_rules._unvisited(space_rules._old_groups(workdir, name, bound, before_ns),
                                                                seen["visited"]) for _p, st in g.files]
        freed.keep("seed_inputs", reason, sum(left), len(left))

    def holds() -> None:
        nonlocal planned_bytes
        tries = 0
        while True:
            try:
                with items.family.exclusive(data_dir, [name], what=_FREE_WHAT, wait_s=0):
                    until = time.monotonic() + space_rules.SEED_HOLD_S
                    if stopping():
                        return
                    reason = _text_why(texts.now(), "seed", ())
                    if reason:
                        keep(reason)
                        return
                    got = space_rules.free_regenerable(data_dir, workdir, name, before_ns, bound, stop=stopping,
                                                       seen=seen, until=until)
            except items.family.FamilyBusy:        # in use: kept
                freed.kept["in_use_bytes"] += planned_bytes
                return
            freed.parts["inputs"] += got["freed"]
            freed.kinds["seed_inputs"] += got["freed"]
            freed.counts["input_files"] += got["files"]
            freed.kept["in_use_bytes"] += got["in_use_bytes"]
            planned_bytes = max(0, planned_bytes - got["freed"])
            if got["moved"]:
                tries += 1
                if tries >= _TRIES:
                    keep(CHANGED)
                    return
            elif got["changed"]:                   # imported, or deleted, since the plan: what is left stays
                keep(CHANGED)
                return
            elif got["kept"]:                      # a text's code may pick any input, or a path cannot be judged
                keep(_text_why(texts.now(), "seed", ()) or bound.keep_why or "reads")
                return
            elif not got["more"]:
                return
    try:
        holds()
    finally:                                       # what a hold judged and kept, by reason (space_rules._remove_inputs)
        for reason, (size, n) in seen["kept_by"].items():
            freed.keep("seed_inputs", reason, size, n)


def oldest_young_ns(data_dir: str, workdir: str, before_ns: int) -> Optional[int]:
    """The oldest time, at or after ``before_ns``, at which something :func:`free_old` deletes once it
    is old enough was made or last written: a result of the size rule's first tier (usage.py:made_ns)
    or a kernel's cache or build leftover the upkeep takes (:func:`_kernel_old_files` without ``memos``). None when
    there is none, so nothing younger than ``before_ns`` waits to come of age. What is older stayed for a reason of
    its own (kept, or in use) and is left out, so it never makes the answer a time already past."""
    from .. import items
    from . import usage
    times = [t for t in map(usage.made_ns, usage.first_tier(data_dir, workdir)) if t is not None and t >= before_ns]
    for name in _sp()._claimed(data_dir):
        if items.family.kernel_ok(name):
            listed = _kernel_old_files(data_dir, workdir, name, 1 << 62, {}, memos=False)
            times += [st.st_mtime_ns for _path, st, _what in listed if st.st_mtime_ns >= before_ns]
    return min(times, default=None)


def _unlink(path: str) -> int:
    """Delete the file or link at ``path`` -> its bytes; a directory, and a file that cannot be
    deleted, stay."""
    try:
        st = os.lstat(path)
        if stat.S_ISDIR(st.st_mode):
            return 0
        os.unlink(path)
    except OSError:
        return 0
    return st.st_size
