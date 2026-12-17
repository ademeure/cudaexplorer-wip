"""The working sources a build wrote, stamped, so that a save landing during the build is never
written over nor vouched for by the build's record.

A save (the watch sync, serve/watch.py) never waits for a compile, so the build lock does not order
it with a build of the same kernel. The kernel's source lock does (items.heads.source_lock): each
writer of a working source holds it for one check-and-write only, milliseconds. A build stamps each
file it writes, its materialized source or tree and the inline-SASS pre-pass's put-back, with
``(st_dev, st_ino, st_mtime_ns, st_size)`` and, where it has the bytes at hand, their sha256. A save
renames a new inode into place, so a stamp that no longer matches means someone else wrote the file
since, an undo back to the same bytes included. A change of mtime alone counts as a save too, such as
a touch, a restore of times or a sync tool: the check stays strict and fails closed, and the refusal
asks for the file's current text (the maintainer's ruling on the reported case). The build checks its stamps under the
source lock before the pre-pass writes over a file (inline_sass_build.inline_sass_prepass), before it parks a
phased build (recompile_phased._pending_marker) and before it persists anything
(recompile_persist.persist_artifact). A stamp that moved refuses the build with
``saved_during_build`` and keeps the save.

Without a racing save every check passes and the build writes the same bytes as before: the only
cost is a stat, an fsync and a utime per file it wrote, under a lock no compile holds. The utime
writes the times a stat shows back to the file, which keeps them still under gVisor
(:func:`_settle_times`).
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import threading
from rsi_core import forksafe
from typing import Dict, Optional, Tuple

from .validate import refuse

CODE = "saved_during_build"

#: ``{path: (st_dev, st_ino, st_mtime_ns, st_size, sha256 or None)}``, kept in ``prep["source_stamps"]``
Stamps = Dict[str, Tuple]


class SavedDuringBuild(Exception):
    """A check found a stamp moved; ``reply`` is the build's refusal."""

    def __init__(self, reply):
        super().__init__(reply[1]["error"])
        self.reply = reply


def lock(cfg, name: str):
    """The source lock of ``name`` in ``cfg``'s data dir, or nothing for a config without one."""
    data_dir = getattr(cfg, "data_dir", None)
    if not data_dir:
        return contextlib.nullcontext()
    from .. import items
    return items.heads.source_lock(data_dir, name)


def _stat(path: str) -> Optional[Tuple[int, int, int, int]]:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size


def _settle_times(path: str) -> None:
    """Make the times a stat shows for ``path``, which the build just wrote, the file's own. Under
    gVisor (Modal's sandbox) a write sets the mtime a stat shows from the sandbox's clock, while
    the file on the host keeps the host's, and gVisor never writes the sandbox's back: once the
    file leaves gVisor's dentry cache (1000 entries; one compile reads more files than that), the
    next stat shows the host's mtime. That is a change of the time alone, which the guard takes for
    a save, so an image build's tutorial bake refused its first build (the reported case; gVisor's
    pkg/sentry/fsimpl/gofer, ``dentry.destroyDisconnected``). Setting the shown times explicitly
    writes them to the host as well, after an fsync, so no later write-back of the data moves the
    host's again. On Linux the times stay what they were. A file it cannot open (a symlink) is
    stamped as it is."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return
    try:
        os.fsync(fd)
        st = os.fstat(fd)
        os.utime(fd, ns=(st.st_atime_ns, st.st_mtime_ns))
    finally:
        os.close(fd)


def record(stamps: Stamps, path: str, data: Optional[bytes] = None) -> None:
    """Stamp ``path`` as the build just wrote it; ``data`` is the bytes it wrote, when at hand.
    A write this thread makes under :func:`unless_saved` is its own, not a save, so the guard
    follows it."""
    _settle_times(path)
    stamps[path] = (*_stat(path), hashlib.sha256(data).hexdigest() if data is not None else None)
    guard = getattr(_HERE, "guard", None)
    if guard is not None:
        guard.stamps[path] = stamps[path]


# The stamps of the builds this thread prepared since its op began, for an op that runs builds in
# process and puts a file back when a later step fails (reset_ops._rebuild_shipped): it may write
# only over its builds' own text, never over a save. They accumulate, so that a later build of the
# same op, such as the ``<name>__ref`` twin a reset requests explicitly, does not hide the
# first build's stamps of the main source. Each path answers by the last build that stamped it.
_HERE = forksafe.fresh(threading.local())
_KEPT_BUILDS = 32       # a worker thread that never begins an op keeps only its last builds


def _builds() -> list:
    builds = getattr(_HERE, "builds", None)
    if builds is None:
        builds = _HERE.builds = []
    return builds


def begin(stamps: Optional[Stamps]) -> None:
    """``stamps`` are the ones this thread's next build fills. None begins an op: it forgets the
    builds before it."""
    if stamps is None:
        _HERE.builds = []
        return
    _HERE.seq = getattr(_HERE, "seq", 0) + 1
    builds = _builds()
    builds.append((_HERE.seq, stamps))
    del builds[:-_KEPT_BUILDS]


def _last_stamps(path: str) -> Optional[Stamps]:
    return next((stamps for _seq, stamps in reversed(_builds()) if path in stamps), None)


def written_here(path: str) -> bool:
    """Whether ``path`` is still the file this thread's builds last wrote. The caller holds the
    source lock."""
    stamps = _last_stamps(path)
    return stamps is not None and holds(stamps, path)


def saved_here(path: str) -> bool:
    """Whether this thread's builds wrote ``path`` and something else has written it since: a
    save. The caller holds the source lock."""
    stamps = _last_stamps(path)
    return stamps is not None and not holds(stamps, path)


def mark() -> int:
    """A point in this thread's builds, for :func:`stamps_here` to start after."""
    return getattr(_HERE, "seq", 0)


def stamps_here(after: int = 0) -> Stamps:
    """A copy of the stamps of this thread's builds (since ``after``, a :func:`mark`), each path
    as its last build stamped it."""
    out: Stamps = {}
    for seq, stamps in _builds():
        if seq > after:
            out.update(stamps)
    return out


class _Guard:
    def __init__(self, name: str, stamps: Stamps):
        self.name, self.stamps, self.saved = name, stamps, None


@contextlib.contextmanager
def unless_saved(name: str, stamps: Stamps):
    """Every build of ``name`` this thread runs inside refuses with ``saved_during_build`` when a
    file of ``stamps`` moved, checked with its write under the source lock (:func:`guard_refusal`).
    For an op that builds over its own earlier build, as the tutorial reset's undo checks out the
    previous state over the text its recompile wrote. The guard's ``saved`` is then the refusal."""
    guard = _Guard(name, dict(stamps))
    outer, _HERE.guard = getattr(_HERE, "guard", None), guard
    try:
        yield guard
    finally:
        _HERE.guard = outer


def guard_refusal(name: str) -> Optional[tuple]:
    """The refusal of this thread's :func:`unless_saved` for a build of ``name``, or None. The
    caller holds the source lock."""
    guard = getattr(_HERE, "guard", None)
    if guard is None or guard.name != name:
        return None
    paths = moved(guard.stamps)
    if not paths:
        return None
    guard.saved = refusal(name, [label({}, path) for path in paths])
    return guard.saved


def holds(stamps: Stamps, path: str) -> bool:
    """Whether ``path`` is still the file the build stamped."""
    want = stamps.get(path)
    return want is not None and _stat(path) == want[:4]


def moved(stamps: Optional[Stamps]) -> list:
    """Every file, in sorted order, that is no longer the one the build stamped."""
    return [path for path in sorted(stamps or {}) if not holds(stamps, path)]


def label(prep: dict, path: str) -> str:
    """``path`` as the page names it: a tree file by its relpath, a single source by its name, and
    a ``.orig`` twin by its source's name."""
    path = path[:-len(".orig")] if path.endswith(".orig") else path
    root = prep.get("project_root") if prep.get("tree_form") else None
    return os.path.relpath(path, root) if root else os.path.basename(path)


def _once(names) -> list:
    return list(dict.fromkeys(names))


def refusal(name: str, what):
    """The build's refusal when ``what``, a file name the page shows or a list of them, changed on
    disk while it ran: a save, or a change of its time alone. ``files`` names every one, and ``file`` the first. It never says to build again:
    an agent would post its own text again, over the save. The page offers its own button, which
    reads the files first."""
    files = _once([what] if isinstance(what, str) else what)
    if len(files) == 1:
        said = (f"{files[0]} changed on disk while this build ran (a save, or a change of its time "
                "alone). The file is kept as it is: the build wrote nothing over it and kept nothing "
                "of its own. To build the saved text, send that file's current text.")
    else:
        names = ", ".join(files[:-1]) + " and " + files[-1]
        said = (f"{names} changed on disk while this build ran (saves, or a change of their times "
                "alone). The files are kept as they are: the build wrote nothing over them and kept "
                "nothing of its own. To build the saved text, send those files' current text.")
    return refuse(409, "request", CODE, said,
                  hint=("read the saved file's text (POST /api/watch {action: \"sync\", id} answers "
                        "a watched file's text) and send it as source, or in files {relpath: text} "
                        "with main"),
                  name=name, file=files[0], files=files)


def saved(cfg, prep: dict) -> Optional[tuple]:
    """None while every file the build wrote is still its own. Otherwise the build keeps nothing
    over the save: it removes each ``.orig`` twin its pre-pass wrote beside a file that now holds
    the person's save (that save is the authored text now) and drops its staged inline-SASS store,
    and this returns the refusal. The caller holds the source lock."""
    stamps = prep.get("source_stamps")
    paths = moved(stamps)
    if not paths:
        return None
    _drop_own_twins(stamps)
    from . import inline_sass_build
    inline_sass_build.drop_staged_inline_sass(cfg, prep["name"])
    return refusal(prep["name"], [label(prep, path) for path in paths])


def checked(cfg, prep: dict) -> Optional[tuple]:
    """:func:`saved` under the source lock, before anything of the build is persisted. On a pass it
    reads, still under the lock, what the persist would otherwise read from disk later: the build
    record's file digests (``prep["_record_files"]``) and the working source's sha
    (``prep["_working_source_sha256"]``), so a save that lands once the lock is released goes into
    neither."""
    if not prep.get("source_stamps"):
        return None
    with lock(cfg, prep["name"]):
        reply = saved(cfg, prep)
        if reply is None:
            _read_for_persist(cfg, prep)
        return reply


def written_digest(cfg, prep: dict) -> Dict[str, str]:
    """The tree's digest as this build left it, read under the source lock, for the posted tree's
    ``written`` (posted_tree.py): a file saved since the build wrote it is left out, so a reader
    takes the file on disk for someone's edit, which it is."""
    from . import tree_record
    root = prep["project_root"]
    with lock(cfg, prep["name"]):
        written = tree_record.digest(root)
        for path in sorted(prep.get("source_stamps") or {}):
            if not holds(prep["source_stamps"], path):
                written.pop(os.path.relpath(path, root).replace(os.sep, "/"), None)
    return written


# The page's automatic rebuild after a lost upgrade (``_fallback_of``: the phase-A build's upgrade
# token) posts the text phase A built. A file saved since, which the page may not watch, would be
# written over, so the park keeps the phase-A build's stamps in its pending marker
# (recompile_phased._pending_marker), which survives a worker recycle, and the rebuild checks them.
FALLBACK_UNVERIFIED = "fallback_unverified"


def marker_stamps(prep: dict) -> dict:
    """The build's stamps for its pending marker, which the gates read on every op, so kept small:
    ``{root, files: {relpath: [dev, ino, mtime_ns, size]}}``, with relpaths under the project
    root of a tree or the directory of a single source."""
    stamps = prep.get("source_stamps") or {}
    root = prep.get("project_root") if prep.get("tree_form") else None
    root = root or os.path.dirname(prep.get("src_path") or next(iter(sorted(stamps)), ""))
    return {"root": root, "files": {os.path.relpath(path, root): list(stamps[path][:4])
                                    for path in sorted(stamps)}}


def fallback_refusal(cfg, name: str, token) -> Optional[tuple]:
    """None while every file the phase-A build of ``token`` wrote still holds the stamps its
    pending marker keeps; else the refusal, writing nothing: ``saved_during_build`` naming the
    files that moved, or ``fallback_unverified`` when the marker is gone, names another build or
    keeps no stamps, since then nothing proves a file was not saved. A refusal also retires the
    upgrade the marker still names when no build of this process holds it any more, since nothing
    can land it, or its gate would stand until another build lands. The caller holds the source
    lock."""
    from . import phased
    marker = phased.read_pending(cfg.workdir, name) or {}
    ours = isinstance(token, str) and bool(token) and marker.get("token") == token
    kept = marker.get("source_stamps") if ours else None
    try:
        root, files = kept["root"], kept["files"]
        if not files:
            raise ValueError("no stamps")
        saved_files = [rel for rel, stamp in sorted(files.items())
                       if _stat(os.path.join(root, rel)) != tuple(stamp)]
    except (TypeError, KeyError, ValueError, AttributeError, OSError):
        reply = refuse(409, "request", FALLBACK_UNVERIFIED,
                       "The background verify of this build was lost, and the serve can no longer "
                       "tell whether a file of the kernel was saved since, so nothing was built. "
                       "Build again to build the editor's text.",
                       hint="build again without _fallback_of", name=name)
    else:
        if not saved_files:
            return None
        reply = refusal(name, [rel[:-len(".orig")] if rel.endswith(".orig") else rel
                               for rel in saved_files])
    if ours and not phased.holds(token):
        from .recompile_phased import retire_upgrade
        reply[1].update(retire_upgrade(cfg, name, token, "its upgrade was lost and a file was "
                                                         "saved since, or nothing proves otherwise"))
    return reply


def _drop_own_twins(stamps: Stamps) -> None:
    """Remove each ``.orig`` the build wrote whose source no longer holds the build's text, when the
    twin still holds exactly the bytes the build wrote. The caller holds the source lock."""
    for path in sorted(stamps):
        twin = path + ".orig"
        if path.endswith(".orig") or holds(stamps, path) or not holds(stamps, twin):
            continue
        with contextlib.suppress(OSError):
            with open(twin, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != stamps[twin][4]:
                    continue
            os.unlink(twin)


def _read_for_persist(cfg, prep: dict) -> None:
    """The persist's reads of the working sources, taken now. The caller holds the source lock."""
    from . import tree_record
    try:
        prep["_record_files"] = (tree_record.digest(prep["project_root"]) if prep.get("tree_form")
                                 else tree_record.source_files(prep["src_path"]))
    except OSError:
        prep.pop("_record_files", None)     # the record step reads the disk itself, and fails as before
    if prep.get("source_sha256"):
        from .demo_state import source_sha256
        from .staleness import working_source
        text = working_source(cfg, prep["name"])
        prep["_working_source_sha256"] = source_sha256(text) if text is not None else None
