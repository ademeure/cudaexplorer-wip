"""Drafts: unbuilt editor text, saved with the state it was typed on
(docs/ux/HISTORY_STATE_CONTRACTS.md §2.4).

Before "Work from here" replaces the editor's text, the page saves the dirty
text here and waits for the ack; later it is offered back ("Put it back",
"Dismiss"), never built. One live draft per (person, tab, target, base state,
editor), one file at ``<data_dir>/drafts/<target>/<draft_id>.json``. The person
comes from the transport, never the body, and sees only their own drafts. These
are main-process routes, not ops (an agent has no editor):
``POST /api/draft_save``, ``GET /api/drafts?name=``, ``POST /api/draft_drop``.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import time
from typing import Optional, Tuple

from rsi_core.io import atomic_write_json

from .validate import _req_name

DRAFT_SCHEMA = "kernelscope/draft@1"
DRAFTS_DIR = "drafts"
# "sass": the SASS editor's unapplied text {function: text}, saved before an arrow or checkout
EDITORS = ("source", "sass")
MAX_DRAFT_BYTES = 4 * 1024 * 1024
MAX_FILES = 64
# drafts per person per target; past it only drafts whose text a build already
# has go, else the save refuses: unbuilt text is never deleted for room
MAX_PER_TARGET = 64
_ID_RE = re.compile(r"dr_[0-9a-f]{20}")
_VID_RE = re.compile(r"v_[0-9a-f]{24}")
_TAB_RE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


def _bad(error: str, code: str = "bad_request") -> Tuple[int, dict]:
    return 400, {"ok": False, "stage": "request", "code": code,
                 "error": error}


def draft_id(actor: str, tab: str, target: str, base_state, editor: str) -> str:
    key = json.dumps([actor, tab, target, base_state, editor])
    return "dr_" + hashlib.sha256(key.encode()).hexdigest()[:20]


def _target_dir(data_dir: str, target: str) -> str:
    return os.path.join(data_dir, DRAFTS_DIR, target)


def _write_atomic(path: str, doc: dict) -> None:
    atomic_write_json(path, doc, create_mode=0o600, mkdir=True)


def _read(path: str) -> Optional[dict]:
    try:
        if os.path.islink(path):
            return None
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) and d.get("schema") == DRAFT_SCHEMA \
            else None
    except (OSError, ValueError):
        return None


def _drafts_of(data_dir: str, target: str) -> list:
    d = _target_dir(data_dir, target)
    try:
        names = os.listdir(d)
    except OSError:
        return []
    out = []
    for fn in names:
        if fn.endswith(".json") and _ID_RE.fullmatch(fn[:-5]):
            doc = _read(os.path.join(d, fn))
            if doc is not None:
                out.append(doc)
    return out


class TargetGone(Exception):
    """The target's drafts were deleted with its kernel while a save waited for their lock."""


@contextlib.contextmanager
def _target_lock(data_dir: str, target: str):
    """One writer per target's drafts (a sidecar flock). Raises :class:`TargetGone` when a
    kernel delete removed the directory while this waited (serve/kernel_delete.py:delete)."""
    d = _target_dir(data_dir, target)
    os.makedirs(d, exist_ok=True)
    lock = os.path.join(d, ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        raise TargetGone(target) from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            held = os.stat(lock, follow_symlinks=False).st_ino == os.fstat(fd).st_ino
        except FileNotFoundError:
            held = False
        if not held:
            raise TargetGone(target)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _working_source(workdir: Optional[str], target: str) -> Optional[str]:
    if not workdir:
        return None
    try:
        with open(os.path.join(workdir, target, target + ".cu"),
                  encoding="utf-8", errors="surrogateescape") as f:
            return f.read()
    except OSError:
        return None


def save(data_dir: str, actor: str, body,
         workdir: Optional[str] = None, *, person: bool = False) -> Tuple[int, dict]:
    """POST /api/draft_save -> ``{ok, id, t}`` once on disk. ``seq`` (the page's
    counter) orders saves of one draft, so a late older autosave is ``stale``.
    Past ``MAX_PER_TARGET`` only drafts equal to the source on disk go; with none,
    the save refuses 409 ``too_many_drafts``. ``person``: the page saved it, so the
    kernel is marked person_touched (serve/kernel_marks.py); a draft an op keeps (a
    reset, a rebuild) is marked by that op's request, so an agent's own reset over
    /mcp leaves its kernel the agent's."""
    if not isinstance(body, dict):
        return _bad("the body must be a JSON object")
    # req_id: the page's fetch stamps it on every JSON POST (buildprofile.js);
    # the other transport keys stay refused, a save cannot honour them
    extra = sorted(set(body) - {"name", "base_state", "editor", "files",
                                "tab", "seq", "req_id"})
    if extra:
        return _bad(f"unknown keys {extra}", "unknown_key")
    name, err = _req_name(body)
    if err is not None:
        return err
    if not name:
        return _bad("'name' is required: the target")
    base = body.get("base_state")
    if base is not None and not (isinstance(base, str)
                                 and _VID_RE.fullmatch(base)):
        return _bad("'base_state' must be the state's version id, or null")
    editor = body.get("editor", "source")
    if editor not in EDITORS:
        return _bad(f"'editor' must be one of {list(EDITORS)}")
    tab = body.get("tab") or "tab"
    if not (isinstance(tab, str) and _TAB_RE.fullmatch(tab)):
        return _bad("'tab' must be a short id (letters, digits, _.:-)")
    files = body.get("files")
    if not (isinstance(files, dict) and 0 < len(files) <= MAX_FILES
            and all(isinstance(k, str) and len(k) <= 512
                    and isinstance(v, str) for k, v in files.items())):
        return _bad(f"'files' must map up to {MAX_FILES} paths to text")
    size = sum(len(k) + len(v.encode("utf-8", "surrogatepass"))
               for k, v in files.items())
    if size > MAX_DRAFT_BYTES:
        return 413, {"ok": False, "stage": "request", "code": "too_large",
                     "error": f"the draft is {size} bytes; the cap is "
                              f"{MAX_DRAFT_BYTES}"}
    seq = body.get("seq")
    if seq is not None and (isinstance(seq, bool) or not isinstance(
            seq, (int, float)) or seq < 0):
        return _bad("'seq' must be a non-negative number")
    who = actor or "unknown"
    did = draft_id(who, tab, name, base, editor)
    path = os.path.join(_target_dir(data_dir, name), did + ".json")
    from .. import items
    from .watch import SYNC_WAIT_S
    try:
        # the kernel's family held for the save, as an op holds it (items.heads.writing), so no
        # delete, and no delete and remake, runs under it. It waits at most the watch's sync bound,
        # not a whole kernel_new, import or restore, which a release's drain would wait for too:
        # then it saves nothing and answers kernel_busy, which the page's autosave tries again
        with items.family.hold(data_dir, [name], what="draft_save", wait_s=SYNC_WAIT_S):
            if workdir and person:
                # a person's editor text: an agent's delete leaves the kernel (serve/kernel_marks.py)
                from .kernel_marks import note_person
                note_person(workdir, data_dir, [name], "draft_save", who)
            return _save_locked(data_dir, workdir, path, name, did, who, tab, base, editor,
                                files, seq)
    except TargetGone:
        return 409, {"ok": False, "stage": "drafts", "code": "target_deleted",
                     "error": f"{name} was deleted while this draft waited; nothing was saved"}
    except items.ItemError as e:
        from .op_worker import _op_refusal
        return _op_refusal(e)


def _target_exists(data_dir: str, workdir: Optional[str], name: str) -> bool:
    """A draft is of a kernel that exists: its artifact, its phase-A artifact, or the marker of a
    build still upgrading it. A bare work dir is no evidence, because many reads create one
    (validate.py:_artifact_dir). A kernel delete removes all three before the drafts, so a save
    that arrives late, from this page or another, finds none and refuses."""
    from .phased import pending_path
    from ..versions import artifact_claimed
    return (artifact_claimed(data_dir, name)
            or os.path.isfile(os.path.join(data_dir, name + ".fast.json"))
            or (workdir is not None and os.path.isfile(pending_path(workdir, name))))


def _unknown_target(name: str) -> Tuple[int, dict]:
    return 404, {"ok": False, "stage": "drafts", "code": "unknown_target",
                 "error": f"no kernel {name!r} to keep a draft of; nothing was saved"}


def remove_target(data_dir: str, target: str) -> None:
    """Delete every draft of ``target`` (a kernel delete), under the drafts' lock: a save already
    past its check writes first and goes with the rest, and a save still waiting finds the
    directory gone (``target_deleted``)."""
    if not os.path.isdir(_target_dir(data_dir, target)):
        return
    with contextlib.suppress(TargetGone):
        with _target_lock(data_dir, target):
            shutil.rmtree(_target_dir(data_dir, target))


def _drop_if_empty(data_dir: str, target: str) -> None:
    """Under the drafts' lock: the directory the lock itself made for a target that is gone."""
    d = _target_dir(data_dir, target)
    with contextlib.suppress(OSError):
        if set(os.listdir(d)) <= {".lock"}:
            shutil.rmtree(d)


def _save_locked(data_dir, workdir, path, name, did, who, tab, base, editor, files, seq):
    if not _target_exists(data_dir, workdir, name):
        return _unknown_target(name)             # and no drafts directory made for it
    with _target_lock(data_dir, name):
        # the check and the write under the lock a kernel delete takes to remove the drafts
        if not _target_exists(data_dir, workdir, name):
            _drop_if_empty(data_dir, name)
            return _unknown_target(name)
        have = _read(path)
        if (have is not None and seq is not None
                and isinstance(have.get("seq"), (int, float))
                and have["seq"] > seq):
            # a newer save already landed: keep it
            return 200, {"ok": True, "stage": "done", "id": did,
                         "t": have.get("t"), "stale": True, "name": name,
                         "base_state": base}
        if have is None:
            mine = sorted((d for d in _drafts_of(data_dir, name)
                           if d.get("actor") == who),
                          key=lambda d: d.get("t") or 0)
            if len(mine) >= MAX_PER_TARGET:
                built = _working_source(workdir, name)
                gone = [d for d in mine if built is not None
                        and set(d.get("files") or {}) == {""}
                        and (d.get("files") or {}).get("") == built]
                for d in gone[:len(mine) - MAX_PER_TARGET + 1]:
                    try:
                        os.unlink(os.path.join(_target_dir(data_dir, name),
                                               d["id"] + ".json"))
                    except OSError:
                        pass
                if len(mine) - len(gone) >= MAX_PER_TARGET:
                    return 409, {
                        "ok": False, "stage": "drafts",
                        "code": "too_many_drafts",
                        "error": f"you keep {len(mine)} unbuilt drafts of "
                                 f"{name}; put some back or dismiss them "
                                 "before another is saved"}
        t = time.time()
        doc = {"schema": DRAFT_SCHEMA, "id": did, "actor": who, "tab": tab,
               "target": name, "base_state": base, "editor": editor,
               "files": files, "t": t}
        if seq is not None:
            doc["seq"] = seq
        _write_atomic(path, doc)
    return 200, {"ok": True, "stage": "done", "id": did, "t": t,
                 "name": name, "base_state": base}


def listing(data_dir: str, actor: str, name_raw) -> Tuple[int, dict]:
    """GET /api/drafts?name= -> your drafts of the target, newest first, texts included."""
    name, err = _req_name({"name": name_raw})
    if err is not None:
        return err
    if not name:
        return _bad("'name' is required: the target")
    who = actor or "unknown"
    mine = [d for d in _drafts_of(data_dir, name) if d.get("actor") == who]
    mine.sort(key=lambda d: d.get("t") or 0, reverse=True)
    return 200, {"ok": True, "stage": "done", "name": name,
                 "drafts": [{k: d.get(k) for k in (
                     "id", "base_state", "editor", "tab", "t", "files")}
                     for d in mine]}


def drop(data_dir: str, actor: str, body, workdir: Optional[str] = None, *,
         person: bool = False) -> Tuple[int, dict]:
    """POST /api/draft_drop {id}: only your own; an unknown id is 404. ``person``: the page
    dropped it, so the draft's kernel, found by the draft's id, is marked person_touched
    (serve/kernel_marks.py), as :func:`save` marks it."""
    did = body.get("id") if isinstance(body, dict) else None
    if not (isinstance(did, str) and _ID_RE.fullmatch(did)):
        return _bad("'id' must be a draft id (dr_ and 20 hex)")
    root = os.path.join(data_dir, DRAFTS_DIR)
    try:
        targets = os.listdir(root)
    except OSError:
        targets = []
    who = actor or "unknown"
    for tgt in targets:
        p = os.path.join(root, tgt, did + ".json")
        doc = _read(p)
        if doc is None:
            continue
        if doc.get("actor") != who:
            break
        if workdir and person:
            from .kernel_marks import note_person
            note_person(workdir, data_dir, [tgt], "draft_drop", who)
        os.unlink(p)
        return 200, {"ok": True, "stage": "done", "id": did}
    return 404, {"ok": False, "stage": "request", "code": "not_found",
                 "error": f"no draft {did} of yours"}
