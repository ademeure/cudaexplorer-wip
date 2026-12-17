"""Patch history: a DAG of immutable cubins whose stack is the active ancestry."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import time
from typing import TYPE_CHECKING, Optional, Tuple

from rsi_core.io import locked

from .. import items, stages, verifications
from ..stamps import utc_stamp
from ..patch_stack import (_PATCHES_SCHEMA, _PATCHES_SCHEMA_V1, SHA_FROM_LOAD,  # noqa: F401
                           _SHA_STAT_MEMO, _empty_patches, _generation, _load_patches,
                           _migrate_patches, _patch_id, _path_to_patch, _patches_path,
                           _sha256_file, SHARD_PATCH_KIND)
from .ktime_blocks import owed_summary as _ktime_owed_summary
from .validate import _artifact_dir, _atomic_output, _checked_dir, _req_name, refuse

if TYPE_CHECKING:
    from .validate import _OpConfig


# retained edit-record cap (0 unlimited): saves serialize the whole history
_HISTORY_CAP = int(os.environ.get("KSCOPE_PATCH_HISTORY_CAP", "64") or "0")


def _compact_patches(pj: dict, name: str) -> int:
    """Drop the oldest unreferenced records past the cap, keeping surviving
    ancestry, malformed or pending nodes, and shard records."""
    cap = _HISTORY_CAP
    patches = pj.get("patches")
    if cap <= 0 or not isinstance(patches, dict):
        return 0
    shards = {k for k, rec in patches.items()
              if isinstance(rec, dict) and rec.get("kind") == SHARD_PATCH_KIND}
    if len(patches) - len(shards) <= cap:
        return 0
    keep: set[str] = set()

    def _chain(pid) -> None:
        while pid:
            key = str(pid)
            if key not in patches or key in keep:
                return
            keep.add(key)
            rec = patches[key]
            if not isinstance(rec, dict):
                return
            pid = _patch_id(rec.get("based_on"), allow_zero=True)

    for key, rec in patches.items():
        # pending verdict writers still need their nodes
        if not isinstance(rec, dict):
            keep.add(key)
        elif rec.get("verification") == "pending":
            _chain(key)
    for pid in pj.get("stack") or []:
        _chain(pid)
    for key in shards:
        _chain(key)
    for key in sorted((int(k) for k in patches if k.isdigit()), reverse=True):
        if len(keep - shards) >= cap:
            break
        _chain(key)
    dropped = [k for k in list(patches) if k not in keep]
    if not dropped:
        return 0
    for k in dropped:
        del patches[k]
    pj["compacted"] = int(pj.get("compacted") or 0) + len(dropped)
    print(f"[patches] {name}: compacted {len(dropped)} old record(s) "
          f"past the cap of {cap} (KSCOPE_PATCH_HISTORY_CAP; their cubin "
          "files stay on disk)")
    return len(dropped)


def _save_patches(workdir: str, name: str, pj: dict, cfg=None) -> None:
    """Persist normalized history. os.replace is the activation boundary: all fallible work
    precedes it. ``patches.json`` is the kernel's own file and the only record of its history;
    each version a patch made carries the slice of it that re-adopts that patch
    (``patch_stack.version_slice``), and a verdict that lands on a record after its version was
    frozen is noted beside that version (``versions.note_verdicts``, with ``cfg``'s data dir)."""
    path, payload, normalized = _patches_payload(workdir, name, pj)
    data_dir = getattr(cfg, "data_dir", None)
    with stages.span("history.save.replace"), _atomic_output(path) as f:
        f.write(payload)
    pj.clear()
    pj.update(normalized)
    if data_dir:
        # a verdict that landed after its version was frozen goes beside that version
        with stages.span("history.save.verdicts"):
            from ..versions import note_verdicts
            note_verdicts(data_dir, name, normalized)


def _patches_payload(workdir: str, name: str, pj: dict) -> tuple:
    """``(path, text, normalized)`` for saving ``pj`` as ``name``'s history, or ValueError."""
    if pj.get("_load_error"):
        raise ValueError(
            "refusing to overwrite a corrupt patch-history store implicitly")
    _dir, err = _artifact_dir(workdir, name)
    if err is not None:
        raise ValueError(err)
    normalized = _migrate_patches(pj, name)
    if normalized is None:
        raise ValueError("refusing to persist a malformed patch-history store")
    return _patches_path(workdir, name), json.dumps(normalized, indent=2), normalized


@contextlib.contextmanager
def _patches_lock(workdir: str, name: str, *, create: bool = True):
    """Non-reentrant cross-process history lock on an O_NOFOLLOW sidecar;
    atomic replace already prevents torn reads, this prevents lost updates.
    ``create=False`` (a late writer) never makes the kernel's work dir: a missing
    one raises ``KernelGone``."""
    if create:
        dir_, err = _artifact_dir(workdir, name)
    else:
        dir_, err = _checked_dir(workdir, name, "artifact directory", "the server workdir",
                                 create=False)
        if err is None and not os.path.isdir(dir_):
            raise KernelGone(f"{name}'s work dir is gone (the kernel was deleted)")
    if err is not None:
        raise ValueError(err)
    with locked(_patches_path(workdir, name), mkdir=False):
        yield


class KernelGone(Exception):
    """A late writer's kernel is not the one it began on (deleted, or deleted and made again)."""


def _locked_patches_update(workdir: str, name: str, mutate, cfg):
    """Update one patch history under its live family's writer and history locks."""
    try:
        with items.heads.kernel_write(cfg.data_dir, name):
            with _patches_lock(workdir, name):
                return _locked_body(workdir, name, mutate, cfg)
    except KernelGone:
        return None
    except items.ItemError as exc:
        if exc.code != "kernel_gone":
            raise
        return None


def _locked_body(workdir: str, name: str, mutate, cfg):
    pj = _load_patches(workdir, name)
    if pj.get("_load_error"):
        raise ValueError(
            "refusing to update a corrupt patch-history store: "
            + str(pj["_load_error"]))
    if mutate(pj) is False:
        return None
    _save_patches(workdir, name, pj, cfg)
    return pj


# a shard patch's cubin
SHARD_CUBIN_SUFFIX = ".shard.cubin"
# hash minted at @1 load, not when the bytes were verified; an export (load_export) ships the
# bytes to run in the user's own program, so it demands the same proof
_GPU_ACTIONS = {"run": "run", "profile": "profile", "ktime": "timing run",
                "sass_trace": "SASS trace", "export": "export"}
#: how long the gate waits in all for checks of the bytes it judges (wait_patch_verification's cap)
_JOIN_S = 60.0


def _unproven_bytes_refusal(name, rec, pid, action):
    """Refuse GPU use without a digest recorded at verification (a digest
    minted while loading legacy bytes proves nothing)."""
    if action not in _GPU_ACTIONS or (
            verifications.is_sha256(rec.get("sha256")) and not rec.get(SHA_FROM_LOAD)):
        return None
    why = ("it is older than recorded hashes" if rec.get(SHA_FROM_LOAD)
           else "its sha is missing or not a sha256 digest")
    return 409, {
        "ok": False, "stage": "verification", "name": name,
        "patch_id": pid, "code": "patch_bytes_unproven",
        "error": (f"Re-apply the edit of p{pid}: its record holds no sha "
                  f"written when its bytes were verified ({why}), so this "
                  f"{_GPU_ACTIONS[action]} cannot show that the cubin on "
                  "disk is those bytes, and it did not start.")}


def _verification_state(rec: dict) -> str:
    """What a patch record says of its own check: "interrupted" when it ended without a verdict
    (such a record is invalidated too, and an older serve may have said "failed" of it:
    verifications.never_judged), else "invalidated", else its ``verification``, else
    "passed" (a record from before deferred checks names none). Whether the bytes run is never
    read from it, but from the outcomes recorded for them (verifications.judge)."""
    v = rec.get("verification")
    if v == verifications.INTERRUPTED or verifications.never_judged(rec):
        return verifications.INTERRUPTED
    if rec.get("invalidated"):
        return "invalidated"
    return str(v) if v else "passed"


def _execution_kind_refusal(name, rec, pid, action):
    if action == "inspect" or rec.get("kind") != SHARD_PATCH_KIND:
        return None
    return 409, {
        "ok": False, "stage": "artifact-kind", "name": name,
        "patch_id": pid, "blocked_patch_id": pid,
        "code": "ktime_shard_not_executable",
        "error": (f"cannot {action} p{pid}: it is a retained ktime shard, "
                  "with an added output-pointer ABI supported only by the "
                  "ktime capture runner. Inspect its SASS or start a new "
                  "capture from the source patch.")}


def _verification_gate(cfg, name: str, rec, pid, *, action: str):
    """Proof before use for patch ``pid`` of ``name``, whose record is ``rec``: its bytes may run or
    be activated only when a check of them passed and none failed, whichever patch or kernel made
    the same bytes, though an outcome the backfill recorded counts in its own kernel alone
    (verifications.judge), after joining a check of them still running in this process. The edits
    the bytes build on must then pass the same way (_ancestry_gate)."""
    if not isinstance(rec, dict):
        return 404, {"ok": False, "stage": "verification", "name": name,
                     "error": f"cannot {action} p{pid}: no such patch record"}
    kind_refusal = (_execution_kind_refusal(name, rec, pid, action)
                    or _unproven_bytes_refusal(name, rec, pid, action))
    if kind_refusal is not None:
        return kind_refusal
    judged, joined = _judged(cfg, rec.get("sha256"), name)
    live = _load_patches(cfg.workdir, name)     # read after the join: as the check left it
    if joined:
        # the check that ended stamped the record: its words, and its kind, are read again
        rec2 = (live.get("patches") or {}).get(str(pid))
        if isinstance(rec2, dict):
            rec = rec2
            kind_refusal = _execution_kind_refusal(name, rec, pid, action)
            if kind_refusal is not None:
                return kind_refusal
    failed = _failed_records(live)
    judged = _with_record_failure(judged, name, failed, rec.get("sha256"))
    if judged.state == verifications.PASSED:
        return _ancestry_gate(cfg, name, pid, action, pj=live, failed=failed)
    if judged.state == verifications.FAILED:
        return _failed_refusal(name, pid, action, judged)
    return _unverified_refusal(name, rec, pid, action, _unsettled_state(rec))


def _judged(cfg, sha, kernel: Optional[str]) -> tuple:
    """``(verifications.judge of the bytes sha names for kernel, whether a check was joined)``.
    While no outcome settles the bytes, each check of them still running in this process is
    joined, newest patch first, and the bytes are judged again, within _JOIN_S in all. A check
    running in another process cannot be joined (its events are this process's), so the gate
    refuses until it ends."""
    from ..inline_sass_bg import checks_of, wait_patch_verification
    deadline, joined = time.monotonic() + _JOIN_S, set()
    while True:
        judged = verifications.judge(cfg.data_dir, sha, kernel)
        if judged.state != verifications.UNSETTLED:
            return judged, bool(joined)
        running = [check for check in checks_of(cfg.data_dir, sha) if check not in joined]
        if not running:
            # a check that ended since the judge above recorded its outcome before it left the
            # running ones (inline_sass_apply._DeferredTail), so the bytes are judged on it
            return verifications.judge(cfg.data_dir, sha, kernel), bool(joined)
        left = deadline - time.monotonic()
        if left <= 0:
            return judged, bool(joined)
        try:
            done = wait_patch_verification(*running[0], timeout=left, data_dir=cfg.data_dir)
        except Exception:
            done = True             # judge the bytes again
        joined.add(running[0])
        if not done:
            return verifications.judge(cfg.data_dir, sha, kernel), True


def _failed_records(pj: dict) -> dict:
    """``{sha256: (patch id, record)}``: for each sha256 that a record of history ``pj`` says its
    check failed on, the newest such record. A check whose failure the store could not record says
    so on its record (inline_sass_apply: verdict_unrecorded), and only the worker that ran it
    remembers that failure (verifications._UNRECORDED_FAILURES), so every other worker reads it
    from the live history. An interrupted record's ``invalidated`` is no failure, nor is an older
    serve's "failed" of a check that never judged the bytes (verifications.never_judged), and a
    sha256 a patches@1 history minted at load names no bytes a check saw."""
    failed = {}
    for key, rec in sorted(((k, r) for k, r in (pj.get("patches") or {}).items()
                            if k.isascii() and k.isdecimal() and isinstance(r, dict)),
                           key=lambda kr: int(kr[0])):
        sha = rec.get("sha256")
        if (rec.get("verification") == verifications.FAILED and verifications.is_sha256(sha)
                and not verifications.never_judged(rec) and not rec.get(SHA_FROM_LOAD)):
            failed[sha.lower()] = (int(key), rec)
    return failed


def _with_record_failure(judged, kernel: Optional[str], failed: dict, sha):
    """``judged``, or the failure a live record holds for the bytes ``sha`` names where the outcomes
    on record pass them (``failed``: _failed_records of ``kernel``'s live history)."""
    found = (failed.get(sha.lower())
             if judged.state == verifications.PASSED and verifications.is_sha256(sha) else None)
    if found is None:
        return judged
    pid, rec = found
    return verifications.Judgement(verifications.FAILED, failed=({"kernel": kernel, "meta": {
        "cubin_sha256": sha.lower(), "outcome": verifications.FAILED, "patch_id": pid,
        "reason": rec.get("invalidated_reason")}},), passed=judged.passed)


def _unsettled_state(rec) -> str:
    """The word for bytes no outcome settles: what their record says of its check, or "unverified"
    where it says passed, since no recorded outcome backs that (a history carried in a pack, or one
    older than verification records that nothing backfilled)."""
    state = _verification_state(rec) if isinstance(rec, dict) else "unverified"
    return "unverified" if state == "passed" else state


def _failed_refusal(name: str, pid, action: str, judged, subject: Optional[str] = None):
    """The refusal of bytes a check failed on (``judged``: verifications.judge). It cites patch
    ``pid``'s own failure when there is one, else the newest, which another patch or kernel that
    made the same bytes may own. ``subject`` names what was asked for when no patch does (a
    version whose records are retired)."""
    own = [d for d in judged.failed
           if d.get("kernel") == name and str(d["meta"].get("patch_id")) == str(pid)]
    failure = (own or judged.failed)[-1]
    by, kernel = failure["meta"].get("patch_id"), failure.get("kernel")
    if own:
        who = "its background verification FAILED"
    elif kernel is None:
        who = "a check of these bytes FAILED"
    else:
        where = f"p{by}" if kernel == name else f"p{by} of {kernel}"
        who = f"a check of the same bytes ({where}) FAILED"
    reason = failure["meta"].get("reason")
    what = subject or f"p{pid}"
    return 409, {
        "ok": False, "stage": "verification", "name": name, "patch_id": pid,
        "verification": verifications.FAILED,
        "error": (f"cannot {action} {what}: {who}"
                  + (f" ({reason})" if reason else "")
                  + ". A GPU run and a history activation demand proven bytes (proof-before-use).")}


def _unverified_refusal(name: str, rec: dict, pid, action: str, state: str):
    """The gate's refusal of patch ``pid``'s bytes when no recorded outcome settles them, in the
    words of what its record says of its check (``state``)."""
    why = {
        "pending": "its background verification has not returned a verdict"
                   " — retry in a moment, or re-apply the patch",
        "failed": "its background verification FAILED",
        "superseded": "a newer patch replaced it before its verification "
                      "ran, so these bytes can never earn a verdict — "
                      "re-apply the patch to judge them",
        "interrupted": "its verification ended without a verdict (its check crashed or "
                       "timed out, or the operation that made it was killed), so nothing "
                       "shows these bytes passed — re-apply the patch to judge them",
        "invalidated": "the record is marked invalidated",
        "unverified": "no check of its bytes has a recorded outcome, so nothing shows "
                      "they passed — re-apply the patch to judge them",
    }.get(state, f"its verification state is {state!r}")
    if rec.get("verdict_unrecorded"):
        why = ("its check ended, but the outcome could not be recorded "
               f"({rec['verdict_unrecorded']}), so these bytes have none — re-apply the patch "
               "to judge them")
    reason = rec.get("invalidated_reason")
    return 409, {
        "ok": False, "stage": "verification", "name": name,
        "patch_id": pid, "verification": state,
        "error": (f"cannot {action} p{pid}: {why}"
                  + (f" ({reason})" if reason else "")
                  + ". A GPU run and a history activation demand proven "
                    "bytes (proof-before-use).")}


def _ancestry_gate(cfg, name: str, pid, action: str, pj: Optional[dict] = None,
                   failed: Optional[dict] = None):
    """Refuse proven bytes built on an edit whose own bytes are unproven: they contain it. ``pj``
    is the history whose path to ``pid`` is walked, the kernel's live one by default (a frozen
    version passes its own slice); each ancestor is judged by the outcomes recorded for its
    bytes (verifications.judge) and by the failures the live records hold (``failed``:
    _failed_records of the live history, read from ``pj`` when it is that history)."""
    if not pid:
        return None
    try:
        pid = int(pid)          # callers spell it "2" as often as 2
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    if pj is None:
        pj = _load_patches(cfg.workdir, name)
    if failed is None:
        failed = _failed_records(pj)
    path, why = _path_to_patch(pj, pid)
    if path is None:
        return 409, {"ok": False, "stage": "verification", "name": name,
                     "patch_id": pid,
                     "error": f"cannot {action} p{pid}: {why}"}
    recs = pj.get("patches") or {}
    for ancestor in path[:-1]:
        rec = recs.get(str(ancestor))
        if isinstance(rec, dict):
            kind_refusal = _execution_kind_refusal(name, rec, ancestor, action)
            if kind_refusal is not None:
                kind_refusal[1]["patch_id"] = pid
                kind_refusal[1]["blocked_ancestor"] = ancestor
                return kind_refusal
        sha = (rec or {}).get("sha256")
        judged = _with_record_failure(verifications.judge(cfg.data_dir, sha, name), name, failed, sha)
        if judged.state == verifications.PASSED:
            continue
        if judged.state == verifications.FAILED:
            state, reason = verifications.FAILED, judged.failed[-1]["meta"].get("reason")
        else:
            state = _unsettled_state(rec) if isinstance(rec, dict) else "absent"
            reason = (rec or {}).get("invalidated_reason")
        return 409, {
            "ok": False, "stage": "verification", "name": name,
            "patch_id": pid, "verification": state,
            "unproven_ancestor": ancestor,
            "error": (f"cannot {action} p{pid}: it is built on p{ancestor}, "
                      f"whose verification state is {state!r}"
                      + (f" ({reason})" if reason else "")
                      + " — these bytes contain that edit, so they are "
                        "exactly as unproven as it is. Activate a node that "
                        "does not descend from it, or re-apply the patch.")}
    return None


def _import_root(cfg, desc: dict, kernel) -> Optional[dict]:
    """The import the saved state ``desc`` is or was made from (the first state of kind "import" up its lineage, the
    parents versions.tree_of walks), else None. An ancestor that cannot be read ends the walk: a carried-over CUDA
    edit's parent may live in another kernel, so only a lineage that reaches an import counts."""
    from ..versions import descriptor_of, is_version_id
    seen = set()
    while isinstance(desc, dict) and desc.get("id") not in seen and len(seen) < 256:
        seen.add(desc.get("id"))
        lineage = desc.get("lineage") if isinstance(desc.get("lineage"), dict) else {}
        if lineage.get("kind") == "import":
            return desc
        parent = lineage.get("parent_id") or lineage.get("base_version_id")
        if not is_version_id(parent):
            return None
        try:
            desc = descriptor_of(cfg.data_dir, parent, kernel=kernel)
        except Exception:           # a store that cannot be read names no import; the verification gate follows
            return None
    return None


def public_import_state_refusal(cfg, desc: dict, action: str):
    """On a public serve, a saved state that comes from an import (the import's own versions, an edit of one, or a
    state of a kernel with an import record) is never run nor staged to run: its cubin is bytes a person uploaded,
    which a public serve never hands to a loader. The exceptions are a release starting kernel's own shipped cubin,
    by its sha256 (starting_kernels.shipped_cubins), which a public serve has always run, a state made from it or
    whose own bytes are one, which the verification gate after this one judges as before, and, where a public serve
    runs imports as our own ptxas build of their PTX (import_ops.builds_ours), the state whose cubin is that build.
    None off a public serve."""
    from .server import public_switch
    if not public_switch():
        return None
    from ..versions import holder_of
    from .import_ops import read_marker
    try:
        kernel = holder_of(cfg.data_dir, desc)
    except Exception:
        kernel = None
    marker = read_marker(cfg.workdir, kernel) if kernel else None
    root = _import_root(cfg, desc, kernel)
    if root is None and marker is None:
        return None
    from .. import starting_kernels
    shipped = starting_kernels.shipped_cubins()
    # the import it comes from, or, for a state whose lineage names none, the kernel's own import now
    came_from = verifications.cubin_sha256(root) if root is not None else (marker or {}).get("cubin_sha256")
    sha = verifications.cubin_sha256(desc)
    if came_from in shipped or sha and sha in shipped:
        return None                 # made from a starting kernel's cubin, or its own bytes are one
    if kernel and marker is not None and sha:
        # with imports run as our own ptxas build, the import's state that is that build now runs as it is;
        # judged on the record read above, so a record gone since refuses
        from .import_ops import builds_ours, our_build
        ours = our_build(marker) if builds_ours(cfg) else None
        if ours is not None and sha == ours.get("cubin_sha256"):
            return None
    return refuse(403, "run", "public_import",
                  f"cannot {action} {desc.get('id')}: it is a saved state of an imported kernel, and this public "
                  "server never runs a cubin a person uploaded")


def frozen_version_gate(cfg, desc: dict, *, action: str, looked: bool = False):
    """The verification gate for the bytes of a frozen version that something runs, or stages to
    run, by the version's id: a look-mode measure, a compare's ``v_…`` reference, a project's
    baseline, a SASS capture, get_version's cubin_ref. A version whose cubin was compiled, not
    derived, passes at once with no read. A derived one is judged by its bytes, by the rule a run
    of a patch meets (verifications.judge), live or retired: a failure on record refuses, a pass
    with none runs, and otherwise a check of the bytes still running in this process is joined,
    else the version refuses. Its kernel is the one that holds the version (versions.holder_of).
    The live records of that kernel's history that made the bytes, while there are any, only name
    the patch the words cite and the history of the edits the bytes build on; once a rebuild has
    retired them, the version's own slice holds that history. ``looked``: the version is the
    request's own subject (a look-mode measure), not a reference or baseline beside other code, so
    a checkout of it is what re-applies its edit (_no_verdict_refusal). On a public serve a saved state
    of an import meets public_import_state_refusal first."""
    refusal = public_import_state_refusal(cfg, desc, action)
    if refusal is not None:
        return refusal
    from ..versions import frozen_slice, holder_of, is_cubin_derived
    if not is_cubin_derived(desc):
        return None
    kernel = holder_of(cfg.data_dir, desc)
    sha = verifications.cubin_sha256(desc)
    judged, _joined = _judged(cfg, sha, kernel)
    live = _load_patches(cfg.workdir, kernel) if kernel else {}   # as the check left it
    named = _records_of(live, desc)
    pid, rec = named[-1] if named else (None, None)
    failed = _failed_records(live)
    if judged.state == verifications.PASSED and sha in failed:
        pid, rec = failed[sha]              # its failure, which the outcomes on record may lack
        judged = _with_record_failure(judged, kernel, failed, sha)
    if judged.state == verifications.FAILED:
        if pid is None:
            # the newest failure this kernel's own patches left names the patch the words cite
            mine = [d["meta"].get("patch_id") for d in judged.failed if d.get("kernel") == kernel]
            pid = mine[-1] if mine else None
        return _failed_refusal(kernel, pid, action, judged,
                               subject=None if pid is not None else desc.get("id"))
    if judged.state != verifications.PASSED:
        if rec is not None:
            return _unverified_refusal(kernel, rec, pid, action, _unsettled_state(rec))
        return _no_verdict_refusal(kernel, desc, action, looked)
    if rec is not None:
        return (_execution_kind_refusal(kernel, rec, pid, action)
                or _ancestry_gate(cfg, kernel, pid, action, pj=live, failed=failed))
    doc, pid = frozen_slice(cfg.data_dir, desc)
    return (_ancestry_gate(cfg, kernel, pid, action, pj=doc, failed=failed)
            if doc is not None else None)


def unknown_patch_refusal(cfg: "_OpConfig", name: str, pid: int, live_ids, word: str = "recorded"):
    """The 404 for a patch id that the live history of ``name`` does not hold (its ids are ``live_ids``).

    A rebuild retires the records of the build it replaces (recompile_persist.compile_generation_transition),
    even when its inline SASS then refuses, but never reuses an id, and the version a patch made keeps the alias
    ``patch:<name>:p<id>``. So a retired patch is named with its frozen build and the routes to it: a GPU verb
    measures it by ``version_id``, and checkout makes it the working copy again (not for an imported binary,
    which checkout refuses). The refusal says where the patch is, so no after-restart hint rides on it
    (deployment_notes._annotate)."""
    from ..versions import alias_version_id, content_id, resolve_snapshot
    live = sorted(int(i) for i in live_ids)
    error = f"unknown patch_id {pid} for {name!r} ({word}: {live})"
    if pid in live:
        # the live history holds the id (ktime_marks refuses a record with no cubin this way): it left nothing
        return refuse(404, "request", "unknown_patch", error)
    try:
        vid = content_id(alias_version_id(cfg.data_dir, f"patch:{name}:p{pid}"))
        _desc, art = resolve_snapshot(cfg.data_dir, vid, require_cubin=False, kernel=name) if vid else (None, None)
    except Exception:                   # noqa: BLE001 -- the store cannot say: the plain refusal stands
        art = None
    if not isinstance(art, dict):
        return refuse(404, "request", "unknown_patch", error)
    hint = f'run {{name: "{name}", function, version_id: "{vid}"}} measures that build'
    if art.get("origin") != "import":
        # checkout refuses an imported binary (checkout_ops: "imported"), and a person's call needs expect
        hint += (f', and checkout {{name: "{name}", version_id: "{vid}", expect: the working state you show (an '
                 "agent may leave it out)} makes it your working copy again, its patch stack with it")
    return refuse(404, "request", "unknown_patch",
                  f"{error}: patch {pid} edited an earlier build of {name!r}, which a later build replaced, so it "
                  f"left the patch stack. Its frozen build is version {vid}",
                  hint=hint, retired={"patch_id": pid, "version_id": vid})


def _records_of(live: dict, desc: dict) -> list:
    """``[(patch id, record)]`` of the records of ``live``, a kernel's live history, that made
    version ``desc``'s bytes, oldest first: each names the version and holds the sha256 of its
    cubin, written when the bytes were checked (one a patches@1 history minted at load names none)."""
    from ..versions import content_id
    vid = content_id(desc.get("id"))
    sha = verifications.cubin_sha256(desc) or ""
    # record keys are ASCII digits; anything else names no patch
    return sorted(((int(k), r) for k, r in (live.get("patches") or {}).items()
                   if k.isascii() and k.isdecimal() and isinstance(r, dict)
                   and content_id(r.get("version_id")) == vid and not r.get(SHA_FROM_LOAD)
                   and str(r.get("sha256") or "").lower() == sha), key=lambda n: n[0])


def _no_verdict_refusal(kernel: Optional[str], desc: dict, action: str, looked: bool = False):
    """The refusal of a derived version whose bytes no check has a recorded outcome for, and that
    no live record names (a rebuild retired them, or the version came from a pack). An inline
    SASS edit lives in the version's source, so a checkout of the version (Work from here)
    re-applies and checks it. Only when the version is the request's own subject (``looked``) does
    the reply offer that checkout (``reapply: "inline_sass"``, the page's Re-apply and verify): a
    reference or a baseline sits beside the code being tested, which a checkout would replace. Any
    other SASS edit is kept only as counts, so a person redoes it."""
    vid = desc.get("id")
    inline = (desc.get("lineage") or {}).get("kind") == "inline-sass"
    if not inline:
        hint = ("redo the SASS edit that made them by hand, then use the new patch: the store "
                "keeps only its counts, so it cannot be applied again for you")
    elif looked:
        hint = ("Re-apply and verify (Work from here) applies its inline SASS edit again with its "
                "check; a pass on the same bytes clears this version")
    else:
        hint = (f"open {vid} in History and press Work from here, which applies its inline SASS "
                "edit again with its check, or pick another version")
    reply = {
        "ok": False, "stage": "verification", "name": kernel, "version_id": vid,
        "code": "no_verdict", "verification": "unverified",
        "error": (f"cannot {action} {vid}: a SASS edit made these bytes, and no check of them has "
                  "a recorded outcome, so nothing shows they passed verification. A GPU run and "
                  "an export demand proven bytes (proof-before-use)."),
        "hint": hint}
    if inline and looked:
        reply["reapply"] = "inline_sass"
    return 409, reply


_INTERRUPTED = "interrupted"


_BOOT_TOKEN = None


def _boot_token() -> str:
    """Boot id or ""; a pid from another boot proves nothing."""
    global _BOOT_TOKEN
    if _BOOT_TOKEN is None:
        try:
            with open("/proc/sys/kernel/random/boot_id") as f:
                _BOOT_TOKEN = f.read().strip()
        except OSError:
            _BOOT_TOKEN = ""
    return _BOOT_TOKEN


def _proc_start(pid: int) -> str:
    """Process start ticks or "", to tell a live pid from a recycled one."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            raw = f.read()
        return raw[raw.rindex(")") + 1:].split()[19]
    except (OSError, ValueError, IndexError):
        return ""


def _own_pid_ns() -> str:
    """This process's pid-namespace inode, or "" without /proc."""
    try:
        link = os.readlink("/proc/self/ns/pid")
    except OSError:
        return ""
    return link[link.find("[") + 1:link.rfind("]")] if "[" in link else ""


def _writer_token() -> str:
    """Boot + pid namespace + pid + start ticks: proves who owes earlier
    deferred verdicts, judged only from the namespace that issued the pid."""
    pid = os.getpid()
    ns = _own_pid_ns()
    return f"{_boot_token()}{'+' + ns if ns else ''}:{pid}:{_proc_start(pid)}"


def _all_visible() -> bool:
    """Whether rsi_core.pidreclaim sees every process; a private pid namespace
    can hide live owners, and uncertainty licenses no reaping."""
    if not sys.platform.startswith("linux"):
        return True
    try:
        from rsi_core.pidreclaim import sees_all_processes
    except ImportError:
        return False
    return sees_all_processes()


def _writer_is_gone(token) -> bool:
    """True only for a provably dead writer; only True may demote another op's record."""
    if not isinstance(token, str) or token.count(":") != 2:
        return False
    boot_field, pid_s, start = token.split(":")
    boot, _, ns = boot_field.partition("+")
    if not boot or boot != _boot_token():
        return False
    if ns:
        if ns != _own_pid_ns():
            return False          # issued in another pid namespace
    elif not _all_visible():
        return False              # old token without a namespace, read from our own
    try:
        pid = int(pid_s)
    except ValueError:
        return False
    if not start:
        return False              # no start time: a recycled pid would lie
    if not os.path.isdir("/proc"):
        return False
    if not os.path.exists(f"/proc/{pid}"):
        return True
    now = _proc_start(pid)
    if not now:
        return False              # present but unreadable: alive
    return now != start           # recycled


def _patches_witness(workdir: str, name: str) -> dict:
    """Durable history before dispatch and after worker death. The fingerprint
    locates the commit boundary and nonces identify authorship: another serve can
    change the file, so changed bytes alone prove no owner."""
    import hashlib
    try:
        with open(_patches_path(workdir, name), "rb") as f:
            raw = f.read()
    except OSError:
        return {"sha256": None, "active": 0, "ids": (), "pending": ()}
    try:
        pj = json.loads(raw)
    except ValueError:
        pj = {}
    if not isinstance(pj, dict):
        pj = {}
    recs = pj.get("patches") if isinstance(pj.get("patches"), dict) else {}
    stack = pj.get("stack") if isinstance(pj.get("stack"), list) else []
    return {"sha256": hashlib.sha256(raw).hexdigest(),
            "active": stack[-1] if stack else 0,
            "ids": tuple(sorted(str(k) for k in recs)),
            "nonces": {str(k): (r.get("op_nonce")
                                if isinstance(r, dict) else None)
                       for k, r in recs.items()},
            "writers": {str(k): (r.get("op_writer")
                                 if isinstance(r, dict) else None)
                        for k, r in recs.items()},
            "pending": tuple(sorted(
                str(k) for k, r in recs.items()
                if isinstance(r, dict) and _verification_state(r) ==
                "pending"))}


def _settle_pending_verdicts(rec: dict) -> None:
    """Drop running deferred-check claims from an interrupted record; no verdict can land."""
    br = rec.get("bind_report")
    for holder in (rec, br if isinstance(br, dict) else {}):
        sv = holder.get("schedule_verdict")
        if isinstance(sv, dict) and sv.get("pending"):
            sv = {k: v for k, v in sv.items() if k != "pending"}
            sv["why"] = ("the operation that made it was killed before its check "
                         "could return, so these bytes were never judged")
            sv["next"] = "Re-apply the patch to judge these bytes."
            holder["schedule_verdict"] = sv


def _reconcile_killed_worker(cfg, name: str, before: dict, why: str):
    """Reconcile a killed op with the commit boundary: report its nonce-owned
    commits, invalidate pending records owned by it or by dead writers, and demote
    their active descendants. A live foreign writer's verdict is never ours."""
    after = _patches_witness(cfg.workdir, name)
    if after["sha256"] is None:
        # no history means no activation; do not create a typo's lock directory
        return None
    nonce = getattr(cfg, "op_nonce", None)

    def _ours(key) -> bool:
        return (after.get("nonces") or {}).get(str(key), None) == nonce

    def _unjudgeable(rec) -> bool:
        """Owed by this op or a dead writer: the worker outlives ops, so its
        death orphans earlier nonces too."""
        if not isinstance(rec, dict):
            return False
        if _verification_state(rec) != "pending":
            return False
        return (rec.get("op_nonce", None) == nonce
                or _writer_is_gone(rec.get("op_writer")))

    committed = sorted(int(i) for i in after["ids"]
                       if i not in (before.get("ids") or ())
                       and i.isdigit() and _ours(i))
    owed = [i for i in after.get("pending") or ()
            if (after.get("nonces") or {}).get(str(i), None) == nonce
            or _writer_is_gone((after.get("writers") or {}).get(str(i)))]
    if not committed and not owed:
        # nothing owned: leave the artifact and its lock sidecar untouched
        return None
    out = {"reason": why, "committed_patches": committed,
           "active_patch": after["active"], "interrupted_patches": []}
    interrupted = []            # (patch id, record) of each check this marks interrupted

    def _mutate(pj: dict):
        stale = []
        interrupted.clear()
        for key, rec in (pj.get("patches") or {}).items():
            if not _unjudgeable(rec):
                continue
            rec["verification"] = _INTERRUPTED
            rec["invalidated"] = True
            _settle_pending_verdicts(rec)
            rec["invalidated_reason"] = (
                why if rec.get("op_nonce", None) == nonce else
                "the operation that produced it is no longer running, so "
                "its deferred verification can never return a verdict")
            if str(key).isdigit():
                stale.append(int(key))
                interrupted.append((int(key), dict(rec)))
        # demote from the first unproven ancestor: descendants hold its bytes
        full = [i for i in (pj.get("stack") or [])]
        cut = next((n for n, i in enumerate(full) if i in stale), len(full))
        stack, rolled = full[:cut], cut != len(full)
        if not stale and not rolled:
            return False
        pj["stack"] = stack
        out["interrupted_patches"] = sorted(stale)
        return True

    try:
        saved = _locked_patches_update(cfg.workdir, name, _mutate, cfg)
    except Exception as exc:
        out["reconcile_error"] = f"{type(exc).__name__}: {exc}"
        return out
    if saved is not None:
        out["active_patch"] = saved["stack"][-1] if saved.get("stack") else 0
        _record_interrupted(cfg, name, interrupted, "killed op")
    if not out["committed_patches"] and not out["interrupted_patches"]:
        return None
    return out


def _killed_op_note(block: dict) -> str:
    """What the kill left on disk, in one sentence."""
    parts = []
    if block.get("committed_patches"):
        parts.append("it had already committed p"
                     + ", p".join(str(i)
                                  for i in block["committed_patches"]))
    if block.get("interrupted_patches"):
        parts.append(
            "p" + ", p".join(str(i) for i in block["interrupted_patches"])
            + " could never earn a verdict (its verification died with the "
              "worker), so it is marked interrupted and is no longer the "
              "active patch")
    else:
        parts.append(f"the active patch is now p{block.get('active_patch', 0)}"
                     if block.get("active_patch")
                     else "the original cubin is active")
    if block.get("reconcile_error"):
        parts.append("and the history could not be reconciled ("
                     + block["reconcile_error"] + ")")
    return "; ".join(parts)


def _stack_entries(pj: dict) -> list:
    return [pj["patches"][str(i)] for i in pj.get("stack", [])
            if str(i) in pj.get("patches", {})]


def _children(pj: dict) -> dict:
    """Sorted user-history edges; measurement shards are not redo branches."""
    out = {}
    for key, rec in pj.get("patches", {}).items():
        if not isinstance(rec, dict) or rec.get("kind") == SHARD_PATCH_KIND:
            continue
        try:
            pid = int(key)
        except (TypeError, ValueError):
            continue
        if _patch_id(pid) is None or str(pid) != str(key):
            continue
        parent = _patch_id(rec.get("based_on"), allow_zero=True)
        if parent is None:
            continue
        out.setdefault(str(parent), []).append(pid)
    for values in out.values():
        values.sort()
    return out


def _history_status(pj: dict) -> dict:
    """Branch controls shared by GET and every mutation reply."""
    active = pj["stack"][-1] if pj.get("stack") else 0
    children = _children(pj)
    redo = list(children.get(str(active), []))
    undo_to = None
    if active:
        rec = pj.get("patches", {}).get(str(active), {})
        undo_to = _patch_id(rec.get("based_on"), allow_zero=True)
    return {
        "branch_preserving": True,
        "endpoint": "/api/patch_history",
        "operations": ["undo", "redo", "activate"],
        "can_undo": undo_to is not None,
        "undo_to": undo_to,
        "can_redo": bool(redo),
        "redo_children": redo,
        "children": children,
    }


def _history_payload(pj: dict) -> dict:
    return {
        "active_patch": pj["stack"][-1] if pj.get("stack") else 0,
        "stack": _stack_entries(pj),
        "history": _history_status(pj),
        # mutations refresh the launch pane's owed-block summary
        "sass_blocks": _ktime_owed_summary(pj),
    }


def _history_load_refusal(pj: dict, name: str):
    why = pj.get("_load_error")
    if not why:
        return None
    return 409, {
        "ok": False, "stage": "patch-history", "name": name,
        "error": (f"{why} — refusing to assume the original cubin is active; "
                  "repair/remove the corrupt store or recompile explicitly"),
    }


def _find_cubin(cfg: "_OpConfig", name: str) -> Optional[str]:
    """The unpatched compile cubin, from cfg or the restart fallback."""
    rel = cfg.cubins.get(name) or os.path.join(name, name + ".cubin")
    path = os.path.join(cfg.workdir, rel)
    return path if os.path.exists(path) else None


def _find_source(cfg: "_OpConfig", name: str) -> Optional[str]:
    """Posted source from cfg or restart footprints; multi-file builds use
    index.json's tree source, not name.cu."""
    path = cfg.sources.get(name)
    if path is None:
        from . import tree_record
        cand = os.path.join(cfg.workdir, name, name + ".cu")
        # a tree build after a single-file one leaves that build's name.cu behind
        path = (cand if os.path.exists(cand) and not tree_record.built_as_tree(cfg.workdir, name)
                else None)
    if path is None:
        try:
            from ..catalog_heads import picker_row
            row = picker_row(cfg.data_dir, name) or {}
            path = str(row["source"]) if row.get("source") else None
        except (OSError, ValueError, TypeError):
            path = None
    return path if (path is not None and os.path.exists(path)) else None


def _artifact_known(cfg: "_OpConfig", name: str) -> bool:
    """Posted or build footprints, including a failed multi-file tree. The
    directory alone never counts: validating a typo can create it."""
    if _find_source(cfg, name) is not None:
        return True
    if name in (cfg.sources or {}) or name in (cfg.cubins or {}):
        return True
    from .. import versions
    try:
        if versions.artifact_claimed(cfg.data_dir, name):
            return True
        return os.path.isdir(os.path.join(cfg.workdir, name, "tree"))
    except (OSError, TypeError, ValueError):
        return False


def batch_twin(cfg: "_OpConfig", name: str, entries: Optional[list] = None) -> Optional[dict]:
    """Batch entries build under their name_live twin: its name and built state,
    or None. ``entries`` may pass an already-read catalog."""
    if entries is None:
        from ..catalog_heads import picker_row
        entries = [picker_row(cfg.data_dir, key) for key in (name, name + "_live")]
    for e in entries or []:
        if isinstance(e, dict) and e.get("file") == f"{name}.json":
            if e.get("live") or e.get("origin") == "import":
                return None
            twin = name + "_live"
            for t in entries:
                if isinstance(t, dict) and t.get("file") == f"{twin}.json" \
                        and (not t.get("live") or t.get("origin") == "import"):
                    what = ("an imported binary" if t.get("origin") == "import"
                            else "a batch-built listing")
                    return {"name": twin, "built": False,
                            "blocked": f"{twin!r} is itself {what}; build this "
                                       "source under another new name"}
            return {"name": twin, "built": _find_cubin(cfg, twin) is not None}
    return None


def _no_cubin_refusal(name: str,
                      cfg: "Optional[_OpConfig]" = None) -> Tuple[int, dict]:
    # known unbuilt artifacts 409, unknown names 404 when cfg is available
    if cfg is not None and not _artifact_known(cfg, name):
        return 404, {"ok": False, "stage": "request",
                     "code": "unknown_artifact",
                     "error": f"unknown artifact {name!r} — nothing has been "
                              "posted under that name on this server. (An "
                              "artifact that EXISTS but has no cubin yet is a "
                              "different answer: 409 with code 'no_cubin', "
                              "which one POST /api/recompile resolves.)",
                     "hint": ("list_kernels names the kernels on this serve; kernel_new "
                              "{name, template, gpu_type} or propose_version {name, source, "
                              "gpu_type} builds a new one")}
    twin = batch_twin(cfg, name) if cfg is not None else None
    if twin is not None and twin.get("blocked"):
        return 409, {"ok": False, "stage": "request", "code": "no_cubin",
                     "error": (f"{name!r} is a batch-built listing (cli pipeline): it has "
                               "no cubin a run can use, and a live build may not "
                               f"overwrite it; {twin['blocked']}"),
                     "detail": {"batch_artifact": True, "build_as": None}}
    if twin is not None:
        t = twin["name"]
        return 409, {"ok": False, "stage": "request", "code": "no_cubin",
                     "error": (f"{name!r} is a batch-built listing (cli pipeline): it has "
                               "no cubin a run can use, and a live build may not "
                               f"overwrite it. "
                               + (f"Its live twin {t!r} is built: use name {t!r}."
                                  if twin["built"] else
                                  f"Build its live twin: propose_version {{name: {t!r}}} "
                                  "(over /mcp it takes this listing's source; POST "
                                  f"/api/recompile needs source), then use name {t!r}.")),
                     "hint": ("its source: artifact_slice {name: %r, fields: "
                              "[\"orig_source\"]}" % name),
                     "detail": {"batch_artifact": True, "build_as": t,
                                "built": twin["built"]}}
    return 409, {"ok": False, "stage": "request", "code": "no_cubin",
                 "error": f"no compiled cubin recorded for {name!r} — build "
                          "it first: press [build] in the Execution pane "
                          "(Ctrl/⌘⏎ in the source pane), or POST "
                          "/api/recompile (the live recompile persists the "
                          "split cubin next to the artifact; artifacts built "
                          "by an older server version, or whose _live twin "
                          "came from other source, need one fresh build)"}


def _record_cubin_path(cfg: "_OpConfig", name: str, rec: dict):
    """Retained bytes: a confined regular file, no symlink, matching the recorded
    SHA-256. Never falls back to the compile cubin."""
    rel = rec.get("cubin")
    if not isinstance(rel, str) or not rel or os.path.isabs(rel):
        return None, "record has no safe artifact-relative cubin path"
    root = os.path.realpath(os.path.join(cfg.workdir, name))
    candidate = os.path.join(root, rel)
    if os.path.islink(candidate):
        return None, "recorded cubin is a symlink, not immutable bytes"
    path = os.path.realpath(candidate)
    try:
        confined = os.path.commonpath((root, path)) == root
    except ValueError:
        confined = False
    if not confined:
        return None, "recorded cubin resolves outside the artifact workdir"
    if not os.path.isfile(path):
        return None, f"recorded cubin {rel!r} is missing"
    recorded = rec.get("sha256")
    if not isinstance(recorded, str) or len(recorded) != 64:
        return None, "record has no valid cubin SHA-256"
    actual = _sha256_file(path)
    if actual != recorded.lower():
        return None, (f"recorded cubin SHA-256 mismatch "
                      f"({recorded.lower()} recorded, {actual} on disk)")
    return path, None


def _fresh_patch_id(artifact_dir: str, name: str, pj: dict) -> int:
    """A never-reused id, counting crash-orphaned pN files of either kind (a patch's
    ``.p<id>.cubin`` or a shard patch's ``.p<id>.shard.cubin``)."""
    pid = pj["next_id"]
    while (str(pid) in pj["patches"]
           or any(os.path.lexists(os.path.join(artifact_dir, f"{name}.p{pid}{suffix}"))
                  for suffix in (".cubin", SHARD_CUBIN_SUFFIX))):
        pid += 1
    return pid


def _record_prebuilt_patch(
        cfg: "_OpConfig", name: str, entry: dict, cubin_rel: str, *,
        based_on: Optional[int] = None,
        expect_active: Optional[int] = None,
        expect_generation: Optional[int] = None,
        expect_base_sha: Optional[str] = None,
        expect_source_sha: Optional[str] = None,
        expect_parent_sha: Optional[str] = None,
        expect_in_active_chain: Optional[int] = None,
        activate: bool = True):
    """Publish a complete cubin as an immutable DAG node under the history lock:
    fresh id, source bytes held and hashed once, copied before publishing, then
    optionally activated. based_on=None means the active leaf, 0 the compile.

    CAS guards, rechecked under the lock: expect_active for stack-relative edits,
    generation and base SHA across a recompile, source SHA against a reused
    scratch path, parent SHA and active-chain membership for nonzero parents.

    Bytes the kernel already holds (:func:`_state_with_bytes`) save no new
    version: the record returned is a copy with ``reused`` set, whose
    ``version_id`` the caller replies with instead of saving one. A retained
    patch, or the base build (patch 0, whose stand-in names the base cubin and
    the build's version), is that state again: nothing is published and it is
    activated (when ``activate``). Bytes only a version still holds, after a
    build retired its patch, are a new record naming that version, under its own
    ``patch:<name>:p<id>`` alias."""
    if not isinstance(entry, dict):
        raise ValueError("patch history entry must be an object")
    if not isinstance(cubin_rel, str) or not cubin_rel or os.path.isabs(cubin_rel):
        raise ValueError("cubin_rel must be artifact-relative")
    if _find_cubin(cfg, name) is None:
        raise ValueError(
            f"no compiled base cubin recorded for {name!r}")
    artifact_dir, err = _artifact_dir(cfg.workdir, name)
    if err is not None:
        raise ValueError(err)
    root = os.path.realpath(artifact_dir)
    candidate = os.path.join(root, cubin_rel)
    if os.path.islink(candidate):
        raise ValueError("prebuilt cubin must not be a symlink")
    path = os.path.realpath(candidate)
    try:
        confined = os.path.commonpath((root, path)) == root
    except ValueError:
        confined = False
    if not confined or not os.path.isfile(path):
        raise ValueError(
            "prebuilt cubin is missing or resolves outside the artifact workdir")
    source_rel = os.path.relpath(path, root)

    # a write of the kernel: its write lock first (re-entrant when the op holds it), checked
    # for the continuously held family, then the history lock
    write = items.heads.kernel_write(cfg.data_dir, name)
    write.__enter__()
    try:
        with stages.span("history.lock"):
            lock = _patches_lock(cfg.workdir, name)
            lock.__enter__()
    except BaseException:
        write.__exit__(*sys.exc_info())
        raise
    try:
        pj = _load_patches(cfg.workdir, name)
        load_refusal = _history_load_refusal(pj, name)
        if load_refusal is not None:
            raise ValueError(load_refusal[1]["error"])
        live_gen = _generation(pj)
        if expect_generation is not None and live_gen != expect_generation:
            raise ValueError(
                f"the artifact was recompiled while this edit was being "
                f"made (compile generation {expect_generation} when it "
                f"started, {live_gen} now) — these bytes were built from a "
                "cubin that is no longer the artifact's; nothing was "
                "recorded, rebuild and retry")
        if expect_base_sha is not None:
            base_now = _find_cubin(cfg, name)
            live_base = _sha256_file(base_now) if base_now else None
            if live_base != str(expect_base_sha).lower():
                raise ValueError(
                    "the artifact's base cubin changed while this edit was "
                    "being made (it was "
                    f"{str(expect_base_sha)[:12]}… when it started, "
                    f"{(live_base or 'missing')[:12]}… now) — these bytes "
                    "were built from a cubin the artifact no longer has; "
                    "nothing was recorded, rebuild and retry")
        live_active = pj["stack"][-1] if pj.get("stack") else 0
        if expect_active is not None and live_active != expect_active:
            raise ValueError(
                f"the active patch changed while this edit was being made "
                f"(p{expect_active} when it started, p{live_active} now) — "
                "nothing was recorded; re-read the active SASS and retry")
        if (expect_in_active_chain is not None
                and expect_in_active_chain not in (pj.get("stack") or [])):
            raise ValueError(
                f"the listing left p{expect_in_active_chain} while this edit "
                f"was being made (the active patch is p{live_active} now) — "
                "nothing was recorded; reopen the SASS editor on the "
                "listing and retry")
        if based_on is None:
            parent = live_active
        else:
            parent = _patch_id(based_on, allow_zero=True)
            if parent is None:
                raise ValueError("based_on must be a retained patch id or 0")
        parent_path, why = _path_to_patch(pj, parent)
        if parent_path is None:
            raise ValueError(f"cannot attach history node: {why}")
        if parent:
            _parent_path, why = _record_cubin_path(
                cfg, name, pj["patches"][str(parent)])
            if why is not None:
                raise ValueError(
                    f"cannot attach history node to p{parent}: {why}")
        if expect_parent_sha is not None:
            if not parent:
                raise ValueError("expect_parent_sha needs a non-zero parent "
                                 "(node 0's bytes: expect_base_sha)")
            rec_sha = str(pj["patches"][str(parent)].get("sha256") or "")
            if rec_sha.lower() != str(expect_parent_sha).lower():
                raise ValueError(
                    f"p{parent} is not the cubin this edit was made from "
                    f"({str(expect_parent_sha)[:12]}… was edited, "
                    f"{rec_sha[:12] or 'none'}… is recorded) — nothing was "
                    "recorded; reopen the SASS editor and retry")

        # one held read binds validation, publication and provenance
        with open(path, "rb") as source:
            cubin_bytes = source.read()
        immutable_sha = hashlib.sha256(cubin_bytes).hexdigest()
        if expect_source_sha is not None:
            live_src = immutable_sha
            if live_src != str(expect_source_sha).lower():
                raise ValueError(
                    "another operation replaced this edit's working output "
                    f"before it was recorded ({str(expect_source_sha)[:12]}… "
                    f"was written, {live_src[:12]}… is on disk) — nothing "
                    "was recorded, so no record can claim bytes it did not "
                    "make; retry the edit")
        try:
            # only bytes whose own check passed, as their record will record it, are a kept patch or the compile again:
            # bytes whose check failed get a record of their own, so the failure is recorded against them
            held = _state_with_bytes(cfg, name, pj, immutable_sha, root,
                                     checked=_checked_outcome(entry) == verifications.PASSED)
            # A build or an older patch can hold the same bytes without their schedule warning.
            warning = entry.get("unverified_schedule")
            if (held and entry.get("kind") == "kbox-reschedule" and warning
                    and held[1].get("unverified_schedule") != warning):
                held = None
        except Exception as exc:     # noqa: BLE001 - a lookup that fails saves the bytes as before
            held = None
            print(f"[patches] {name}: no look for a state with these bytes "
                  f"({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        if held is not None and held[0] is not None:
            # bytes this kernel already holds: that state again, never a new patch and version of them
            pid, rec = held
            path, _why = _path_to_patch(pj, pid)
            if activate and (pj.get("stack") or []) != path:
                pj["stack"] = path
                with stages.span("history.save"):
                    _save_patches(cfg.workdir, name, pj, cfg)
            return pj, dict(rec, reused=True)
        pid = _fresh_patch_id(root, name, pj)
        immutable_rel = f"{name}.p{pid}.cubin"
        immutable_path = os.path.join(root, immutable_rel)
        with stages.span("history.copy"), \
                _atomic_output(immutable_path, "wb") as out:
            out.write(cubin_bytes)
        record = dict(entry)
        kind = record.get("kind")
        if not isinstance(kind, str) or not kind:
            raise ValueError("patch history entry requires a non-empty 'kind'")
        record.update({
            "id": pid,
            "cubin": immutable_rel,
            "source_cubin": source_rel,
            "based_on": parent,
            "sha256": immutable_sha,
            "generation": live_gen,
            "op_nonce": getattr(cfg, "op_nonce", None),
            "op_writer": _writer_token(),
        })
        record.setdefault("time", utc_stamp())
        if held is not None:
            # a build retired the patch that held these bytes, and its version, made on today's build, still holds
            # them: the new record names that version, so none is saved again
            record.update(version_id=held[1]["version_id"], version_alias=f"patch:{name}:p{pid}")
        # on record before the patch is, so no reader finds the patch without its outcome
        _record_checked_outcome(cfg, name, record)
        pj["patches"][str(pid)] = record
        pj["next_id"] = pid + 1
        if activate:
            pj["stack"] = parent_path + [pid]
        _compact_patches(pj, name)
        with stages.span("history.save"):
            _save_patches(cfg.workdir, name, pj, cfg)
    finally:
        lock.__exit__(None, None, None)
        write.__exit__(None, None, None)
    if held is not None:
        from .. import versions
        try:
            versions.set_aliases(cfg.data_dir, {f"patch:{name}:p{pid}": held[1]["version_id"]})
            return pj, dict(pj["patches"][str(pid)], reused=True)
        except Exception as exc:     # noqa: BLE001 - the caller saves a version of the bytes as before
            print(f"[patches] {name}: p{pid} could not name {held[1]['version_id']} "
                  f"({type(exc).__name__}: {exc}), so its own version is saved", file=sys.stderr, flush=True)
    return pj, pj["patches"][str(pid)]


def _state_with_bytes(cfg: "_OpConfig", name: str, pj: dict, sha: str, root: str,
                      checked: bool) -> Optional[Tuple[Optional[int], dict]]:
    """What of ``name`` already holds exactly the cubin bytes ``sha`` names, or None:

    - ``(0, stand-in)``: the base build, when the compile cubin and the build's version are those bytes; the
      stand-in names that version.
    - ``(patch id, record)``: the oldest retained patch that holds them. Every retained patch stands on the compile
      cubin of today, because a build empties the history (recompile_persist.compile_generation_transition). One
      counts only when an activate would take it (its ancestry, its own cubin file, its verification gate) and its
      version still exists and holds them too.
    - ``(None, {"version_id"})``: no retained patch holds them, but a version of the kernel made on today's build
      does (versions.built_version): the version of a patch a build retired since, such as an inline SASS source
      built A, then B, then A again, or a SASS edit made again after the same source was rebuilt.

    Only ``checked`` bytes, whose check passed before they were recorded, are a state again: a deferred inline SASS
    apply's check runs after its record, on that record, so its bytes only find a version, and bytes whose check
    failed are never a kept patch or the compile, only a record of their own that may name their version. A match
    is never renumbered or rewritten. Called under the history lock, so it never waits for a check still running: bytes
    that are not proven yet match no retained patch."""
    from .. import versions

    def holds(vid) -> bool:
        # the version's own frozen cubin is those bytes, not only its descriptor's word for them: a version whose
        # cubin is gone or damaged is no state to return to
        desc = versions.descriptor_of(cfg.data_dir, vid, kernel=name)
        if desc is None or (desc.get("hashes") or {}).get("cubin_sha256") != sha:
            return False
        path = versions.resource_path(cfg.data_dir, desc, "cubin")
        return path is not None and os.path.isfile(path) and _sha256_file(path) == sha

    # the base build as the working state reads it (patch_stack.working_state), and the alias that names it
    alias = f"current:{name}"
    vid = versions.alias_version_id(cfg.data_dir, alias)
    if vid is None:
        alias = name + ".json"
        vid = versions.alias_version_id(cfg.data_dir, alias)
    built = versions.content_id(vid)
    if built is None:
        return None
    base = _find_cubin(cfg, name)
    if checked and base is not None and _sha256_file(base) == sha and holds(vid):
        return 0, {"id": 0, "cubin": os.path.relpath(os.path.realpath(base), root), "sha256": sha,
                   "version_id": vid, "version_alias": alias}
    held = sorted(int(k) for k, rec in (pj.get("patches") or {}).items()
                  if str(k).isdigit() and isinstance(rec, dict) and rec.get("sha256") == sha
                  and rec.get("kind") != SHARD_PATCH_KIND)
    if checked and held and verifications.judge(cfg.data_dir, sha, name).state == verifications.PASSED:
        for pid in held:
            rec = pj["patches"][str(pid)]
            if not holds(rec.get("version_id")):
                continue
            if _path_to_patch(pj, pid)[0] is None or _record_cubin_path(cfg, name, rec)[1] is not None:
                continue
            if _verification_gate(cfg, name, rec, pid, action="activate") is None:
                return pid, rec
    # a build's id hashes its whole artifact, every source file with it, so versions under one build share all of
    # their source; a header edit that left the main file and the cubin alone is still another build
    # (only the kernel's versions with these bytes are read: items.history_keys.versions_with_cubin)
    from ..items.history_keys import versions_with_cubin
    for desc in versions.catalog_versions(cfg.data_dir, vids=versions_with_cubin(cfg.data_dir, name, sha)):
        # the catalog's row may be another kernel's instance (a copy's): only one this kernel holds is its own
        if not holds(desc["id"]):
            continue
        under = versions.built_version(cfg.data_dir, desc["id"], name)
        if under is not None and versions.content_id(under.get("id")) == built:
            return None, {"version_id": desc["id"]}
    return None


def _checked_outcome(record: dict) -> Optional[str]:
    """The outcome of the check a new record's bytes met before it was made (verifications.outcome_of), except that
    a record that names no check proves nothing: None."""
    outcome = verifications.outcome_of(record)
    if outcome == verifications.PASSED and record.get("verification") != verifications.PASSED:
        return None
    return outcome


def _record_checked_outcome(cfg: "_OpConfig", name: str, record: dict) -> None:
    """Record the outcome of the check a new patch record's bytes met before it was made
    (verifications.record). Only a record that says "passed" records a pass: every producer that
    checks its bytes before it persists them says so (a text edit's oracle gate, a reschedule's
    decode-back gate, CompileIQ's validation, an inline SASS apply verified inline), and a record
    that names no check records nothing, so its bytes stay unverified. A "pending" record's check
    is still running, and records its own outcome when it ends."""
    outcome = _checked_outcome(record)
    if outcome is not None:
        verifications.record(cfg.data_dir, name, record["sha256"], outcome,
                             producer=f"{record['kind']} apply", patch_id=record["id"],
                             reason=record.get("invalidated_reason"))


def _record_interrupted(cfg: "_OpConfig", name: str, records: list, producer: str) -> None:
    """Record, for audit, that the check of each patch in ``records`` ((patch id, record) pairs)
    never returned, unless it left an outcome first. Such a check settles nothing, so a failure to
    record it is logged and nothing else changes."""
    for pid, rec in records:
        sha = rec.get("sha256")
        try:
            left = [d for d in verifications.outcomes(cfg.data_dir, sha)
                    if d.get("kernel") == name and d["meta"].get("patch_id") == pid]
            if not left and verifications.is_sha256(sha) and not rec.get(SHA_FROM_LOAD):
                verifications.record(cfg.data_dir, name, sha, verifications.INTERRUPTED,
                                     producer=producer, patch_id=pid,
                                     reason=rec.get("invalidated_reason"))
        except Exception as exc:
            print(f"[patches] {name} p{pid}: its interrupted check could not be recorded "
                  f"({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)


# closed move vocabulary; via/expect drive the undo cursor
PATCH_HISTORY_KEYS = frozenset({"name", "op", "child", "patch_id",
                                "via", "expect"})


def _extra_keys(body: dict, allowed) -> list:
    """Unknown move keys; transport and _ keys are not ours."""
    from .validate import TRANSPORT_KEYS
    return sorted(k for k in body if k not in allowed and k not in TRANSPORT_KEYS
                  and not str(k).startswith("_"))


def _op_patch_history(cfg: "_OpConfig", body: dict) -> Tuple[int, dict]:
    """Activate an immutable branch node without rewriting any cubin.

    ``undo`` activates the current node's parent.  ``redo`` activates one
    retained direct child, automatically only when it is unique.
    ``activate`` switches to an explicit id and rebuilds its ancestry.
    """
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    if _find_cubin(cfg, name) is None:
        return _no_cubin_refusal(name, cfg)
    op = body.get("op")
    if op not in ("undo", "redo", "activate"):
        return 400, {
            "ok": False, "stage": "request", "name": name,
            "error": "'op' must be \"undo\", \"redo\", or \"activate\"",
        }
    pj = _load_patches(cfg.workdir, name)
    load_refusal = _history_load_refusal(pj, name)
    if load_refusal is not None:
        return load_refusal
    active = pj["stack"][-1] if pj.get("stack") else 0
    state = _history_payload(pj)

    if op == "undo":
        if _extra_keys(body, {"name", "op"}):
            return 400, {
                "ok": False, "stage": "request", "name": name,
                "error": "undo accepts only 'name' and 'op'", **state,
            }
        if active == 0:
            return 409, {
                "ok": False, "stage": "history", "name": name,
                "error": "nothing to undo: the original cubin is active",
                **state,
            }
        target = pj["patches"][str(active)].get("based_on")
    elif op == "redo":
        extra = _extra_keys(body, {"name", "op", "child"})
        if extra:
            return 400, {
                "ok": False, "stage": "request", "name": name,
                "error": f"redo does not accept fields {sorted(extra)}",
                **state,
            }
        choices = state["history"]["redo_children"]
        raw_child = body.get("child")
        if raw_child is None:
            if not choices:
                return 409, {
                    "ok": False, "stage": "history", "name": name,
                    "error": "nothing to redo from the active patch", **state,
                }
            if len(choices) != 1:
                return 409, {
                    "ok": False, "stage": "history", "name": name,
                    "error": ("redo is ambiguous: choose one retained direct "
                              "child with the 'child' field"),
                    **state,
                }
            target = choices[0]
        else:
            target = _patch_id(raw_child)
            if target is None:
                return 400, {
                    "ok": False, "stage": "request", "name": name,
                    "error": "'child' must be a positive integer patch id",
                    **state,
                }
            if target not in choices:
                return 409, {
                    "ok": False, "stage": "history", "name": name,
                    "error": (f"p{target} is not a direct child of active "
                              f"p{active}"), **state,
                }
    else:
        extra = _extra_keys(body, {"name", "op", "patch_id", "via", "expect"})
        if extra:
            return 400, {
                "ok": False, "stage": "request", "name": name,
                "error": f"activate does not accept fields {sorted(extra)}",
                **state,
            }
        if body.get("via") not in (None, "undo", "redo"):
            return 400, {
                "ok": False, "stage": "request", "name": name,
                "error": "'via' must be \"undo\" or \"redo\" when given",
                **state,
            }
        if body.get("expect") is not None:
            from .checkout_ops import expect_guard
            bad = expect_guard(cfg, name, body.get("expect"), stage="history")
            if bad is not None:
                bad[1].update(state)
                return bad
        target = _patch_id(body.get("patch_id"), allow_zero=True)
        if target is None:
            return 400, {
                "ok": False, "stage": "request", "name": name,
                "error": "'patch_id' must be a retained patch id (int) or 0",
                **state,
            }

    path, why = _path_to_patch(pj, target)
    if path is None:
        return 404, {
            "ok": False, "stage": "history", "name": name,
            "error": f"cannot activate p{target}: {why}", **state,
        }
    if target:
        rec = pj["patches"][str(target)]
        _path, why = _record_cubin_path(cfg, name, rec)
        if why is not None:
            return 409, {
                "ok": False, "stage": "history", "name": name,
                "error": f"cannot activate p{target}: {why}", **state,
            }
        gate = _verification_gate(cfg, name, rec, target, action="activate")
        if gate is not None:
            code_, payload_ = gate
            payload_.update(state)
            return code_, payload_
    # re-derive ancestry under the lock: a stale view must not erase newer records
    box: dict = {}
    want = body.get("expect") if op == "activate" else None
    from .checkout_ops import patch_named

    def _mutate(cur: dict):
        if isinstance(want, dict):
            st = cur.get("stack") or []
            act = st[-1] if st else 0
            rec_ = (cur.get("patches") or {}).get(str(act)) or {} if act else {}
            if not patch_named(want.get("patch_version"), act, rec_.get("version_id")):
                box["expect"] = True
                return False
        p2, why2 = _path_to_patch(cur, target)
        if p2 is None:
            box["why"] = why2
            return False
        cur["stack"] = p2
        if target:
            box["version_id"] = ((cur.get("patches") or {}).get(
                str(target)) or {}).get("version_id")
        return True

    saved = _locked_patches_update(cfg.workdir, name, _mutate, cfg)
    if saved is None and box.get("expect"):
        return 409, {
            "ok": False, "stage": "history", "code": "expect_mismatch",
            "name": name, "nothing_changed": True,
            "error": f"the working copy of {name} moved while this request "
                     "ran (another patch became active). Nothing changed: "
                     "reload to see it.", **state,
        }
    if saved is None:
        return 409, {
            "ok": False, "stage": "history", "name": name,
            "error": f"cannot activate p{target}: {box.get('why')} "
                     "(the history changed while this request ran)", **state,
        }
    out = {"ok": True, "stage": "done", "op": op, "name": name,
           **_history_payload(saved)}
    out["patch_id"] = int(target)
    if box.get("version_id"):
        out["version_id"] = box["version_id"]
    return 200, out


def _stack_top_src(cfg: "_OpConfig", name: str, pj: dict, base: str):
    """(edit source, base id, refusal): the active leaf, checked, or the compile."""
    load_refusal = _history_load_refusal(pj, name)
    if load_refusal is not None:
        return None, 0, load_refusal
    base_id = pj["stack"][-1] if pj.get("stack") else 0
    if not base_id:
        return base, 0, None
    rec = pj.get("patches", {}).get(str(base_id)) or {}
    path, why = _record_cubin_path(cfg, name, rec)
    if why is not None:
        return None, base_id, (200, {
            "ok": False, "stage": "resolve-cubin", "name": name,
            "error": f"active patch p{base_id} is not an intact immutable "
                     f"history node ({why}) — activate another retained node "
                     "or the original before editing"})
    return path, base_id, None


def _active_cubin(cfg: "_OpConfig", name: str):
    """(displayed cubin, SHA, provenance target, refusal); a missing or corrupt
    active node refuses rather than verifying the compile."""
    base = _find_cubin(cfg, name)
    if base is None:
        return None, None, None, _no_cubin_refusal(name, cfg)
    pj = _load_patches(cfg.workdir, name)
    load_refusal = _history_load_refusal(pj, name)
    if load_refusal is not None:
        return None, None, None, load_refusal
    top = pj["stack"][-1] if pj.get("stack") else 0
    if not top:
        return base, _sha256_file(base), {"cubin": "base", "patch_id": 0}, None
    rec = pj.get("patches", {}).get(str(top)) or {}
    path, why = _record_cubin_path(cfg, name, rec)
    if why is not None:
        return None, None, None, (200, {
            "ok": False, "stage": "resolve-cubin", "name": name,
            "error": f"active patch p{top} is not an intact immutable history "
                     f"node ({why}) — refusing to analyze different bytes"})
    sha = _sha256_file(path)
    recorded = rec.get("sha256")
    return path, sha, {"cubin": "patched", "patch_id": top,
                       "recorded_sha256": recorded,
                       "matches_stack": True}, None
