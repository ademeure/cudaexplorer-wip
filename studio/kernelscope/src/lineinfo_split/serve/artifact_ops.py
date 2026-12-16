"""/api/artifact_delete: ``kernel_delete`` under its older name and reply (serve/kernel_delete.py).

It removes the same things: the kernel, its family (its ``__ref`` twin and agents' copies), their
items, heads and own files. It keeps its own contract: its guard is the artifact file's identity
(:func:`artifact_fingerprint`, which the project delete's plan hands the page per built kernel), a
call with no guard still deletes (older callers), and runs that carry evidence refuse for every
caller, not only an agent. A project-owned kernel refuses by project and target; an unknown name
is a 404.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Optional, Tuple

from .run import req400
from .validate import _OpConfig, _req_name


def _project_owner(cfg: _OpConfig, name: str) -> Optional[Tuple[str, str]]:
    """The first project target claiming this name, recorded before derived."""
    from . import project_owners
    return project_owners.owner(cfg.data_dir, name)


_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


def artifact_fingerprint(data_dir: str, name: str) -> str:
    """Which current artifact a plan describes: a hash of its file's identity
    (inode, size, ns mtime; a new version is a new file) or absence. One stat, no
    read. ctime is excluded because ``cp -al`` copies share the inode and linking
    one bumps every ctime."""
    from .. import versions
    try:
        st = os.stat(versions.artifact_path(data_dir, name))
        ident = f"file {st.st_ino} {st.st_size} {st.st_mtime_ns}"
    except FileNotFoundError:
        ident = "absent"
    except OSError as e:
        ident = f"unreadable {e.errno}"
    return hashlib.sha256(
        f"artifact-delete@1\0{name}\0{ident}".encode()).hexdigest()


ARTIFACT_DELETE_KEYS = frozenset({"name", "dry_run", "expect_fingerprint"})


def op_artifact_delete(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Delete a scratch kernel and everything of it, as kernel_delete does; a project-owned kernel refuses; `dry_run` lists what would go with the kernel's `fingerprint`, and `expect_fingerprint` refuses a kernel that changed since."""
    name, err = _req_name(body)
    if err is not None:
        return err
    if not isinstance(body.get("name"), str) or not body["name"].strip():
        return req400("'name' is required: the scratch artifact to delete")
    # the parser sanitizes (`../victim` -> `victim`): right for a build, wrong for a delete
    if name != body["name"]:
        return req400(f"'name' {body['name']!r} is not an artifact name "
                      f"(the serve would read it as {name!r}); nothing "
                      "was deleted")
    # `dry_run: 1` or "true" must not run the real delete
    if body.get("dry_run") is not None and \
            not isinstance(body.get("dry_run"), bool):
        return req400("'dry_run' must be true or false")
    expect = body.get("expect_fingerprint")
    if expect is not None and (not isinstance(expect, str)
                               or not _FINGERPRINT_RE.match(expect)):
        return req400("'expect_fingerprint' must be the fingerprint a dry "
                      "run returned (64 lowercase hex digits)")
    if body.get("dry_run") is True:
        return _artifact_delete(cfg, name)
    from . import kernel_delete as kd
    # refusals first without the lock, so an unknown name leaves no lock file
    code, out = _artifact_delete(cfg, name)
    if code != 200 or not out.get("ok"):
        return code, out
    # and a fingerprint that no longer matches or a run still going, before family_locked cancels
    # the kernel's unstarted requests, so a refused delete cancels nothing (kernel_delete._refusal_before)
    changed = _changed(name, out["would_delete"]["fingerprint"], expect)
    if changed is not None:
        return changed
    going = kd._runs_refusal(cfg, name, out["would_delete"]["family"])
    if going is not None:
        return going.reply()
    # every family member's write lock, held through the removal (kernel_delete.family_locked)
    try:
        held = kd.family_locked(cfg, name)
        held.__enter__()
    except kd.Refusal as r:
        return r.reply()
    try:
        changed = _changed(name, artifact_fingerprint(cfg.data_dir, name), expect)
        if changed is not None:
            return changed
        code, out = _artifact_delete(cfg, name, execute=True)
    finally:
        from .run import ref_side
        ref_side.forget()               # the reference outputs this lane's worker kept for the kernel
        held.__exit__(None, None, None)
    return code, out


def _changed(name: str, now: str, expect: Optional[str]) -> Optional[Tuple[int, dict]]:
    """artifact_changed when the caller's ``expect`` fingerprint is not ``now``, else None."""
    if expect is None or now == expect:
        return None
    return 409, {"ok": False, "stage": "conflict", "code": "artifact_changed",
                 "error": f"kernel {name!r} changed since that plan was made (rebuilt, or "
                          "deleted and made again) — review it again; nothing was deleted",
                 "stored_fingerprint": now, "expected_fingerprint": expect}


def _artifact_delete(cfg: _OpConfig, name: str, execute: bool = False,
                     alone: bool = False) -> Tuple[int, dict]:
    """The plan (``execute`` False) or the delete, with no lock taken: the caller holds the
    name's build lock. ``alone``: only ``name``, not its family (an op taking back the kernel it
    just made, whose copies and twin are not its)."""
    from . import kernel_delete as kd
    fingerprint = artifact_fingerprint(cfg.data_dir, name)
    try:
        s = kd.resolve(cfg, name, alone=alone)
    except kd.Refusal as r:
        if r.code == "project_owned":
            owner = _project_owner(cfg, name) or ("?", "?")
            return 400, {"ok": False, "stage": "request", "code": "project_owned",
                         "error": f"artifact {name!r} is owned by project "
                                  f"{owner[0]!r} target {owner[1]!r} — delete "
                                  "it through the project, not artifact_delete",
                         "hint": "POST /api/project_delete or edit the project's targets"}
        return r.reply()
    if s.evidence_runs:
        return 400, {"ok": False, "stage": "request", "code": "evidence_runs",
                     "error": f"artifact {name!r} has runs that carry evidence (an "
                              f"acceptance or a review): {', '.join(s.evidence_runs)} — this "
                              "artifact is part of the record; delete refused",
                     "hint": "a person deletes it from the kernel list (kernel_delete)"}
    plan = {"name": name, "fingerprint": fingerprint, "family": list(s.family),
            "counts": dict(s.counts), "bytes": s.bytes}
    if not execute:
        return 200, {"ok": True, "stage": "plan", "dry_run": True, "would_delete": plan}
    srv = kd._SERVE.get()
    try:
        # what kernel_delete does first: a run still going refuses, and a phase-B upgrade and
        # early runs of the family stop (the caller's family_locked cancelled its unstarted requests)
        kd._before(cfg, s)
    except kd.Refusal as r:
        return r.reply()
    counts = kd.delete(cfg, s, srv)
    return 200, {"ok": True, "stage": "done",
                 "deleted": {"name": name, "family": list(s.family), "counts": counts}}
