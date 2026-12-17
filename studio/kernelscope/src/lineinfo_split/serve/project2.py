"""lineinfo-split/project@2: multi-file, multi-target CUDA projects (docs/MULTIFILE_PLAN.md).
The authored project.json is the only writable truth; each target builds as the live artifact
``<project>__<target>``, and a selector that no longer matches is reported orphaned, never rebound.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import threading
from rsi_core import forksafe
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rsi_core import serve_mode as _serve_mode

from .. import items, sasspatch, stages, versions, warp_select
from ..stamps import utc_stamp
from ..plan_eval import load_infile_state, plan_text_hash
from ..plan_infile import merge_plan_states
from ..nvtools import clip_stderr as _clip_stderr
from ..occupancy import canon_arch
from ..launch.roots import project_h5_owner
from ..items import buildlock
from . import (artifact_slice, catalog_ops, launch_spec, patches, plan_infile_layer, plan_lookup,
               plan_names, plan_wire, program_ops, project_ops, recompile, recompile_phased, run, tree_record)
from . import edit_base, phased as _phased
from .op_schema_keys import NO_PROOF_MODES
from .nvcc_policy import validate_flags
from .project2_launch import (
    _arch_conflict, _built_arch, _dims_needs_plan, _entry_override, _first_set,
    _input_layers, _named_plan_missing, _plan_ref_of, admitted_build,
    project_launch_buffers, project_launch_context, project_launch_dimensions,
    project_launch_geometry, project_launch_reply, _relabel_from, _resolve_pindex_entry, _split_fid)
from .project2_store import (
    PINDEX_SCHEMA, artifact_name, artifact_reply_keys, _ast_entries_for_tree, cancel_parked_build,
    _content_sha, doc_file_sha256, _effective_nvcc_flags, _effective_unroll, _load_pindex, _load_project2,
    _materialize_scan, _merge_catalog, _record_nvcc_flags, _req400, revision_of, _save_pindex,
    _save_pindex_scan, _save_pindex_written, _scan_key, _target_of, target_include_dirs)
from .validate import (_MAX_TRACE_TIMEOUT, _OpConfig, _artifact_dir, _check_launch_bounds, _dim,
                       _exc_payload, _materialize_files, _ms, _safe_dir_chain, _sanitize_name,
                       _stat_key, _validated_arch, refuse)


# a target row's write-back base (project2_store._save_pindex_written)
_WRITTEN_KEYS = ("written_sha256", "written_ns", "written_by")


def _file_hashes(proj: dict) -> dict:
    return doc_file_sha256(proj)


def _save_target_row(cfg: _OpConfig, pid: str, tid, row: Optional[dict],
                     revision: Optional[str] = None) -> Optional[str]:
    """Overlay one target's index row (None drops it) on the index file -> why it failed, or None."""
    try:
        _save_pindex(cfg, pid, {"targets": {} if row is None else {tid: row},
                                **({"revision": revision} if revision is not None else {})}, targets=[tid])
    except OSError as e:
        return str(e)
    return None


class _TreeEntries:
    """A target tree's entry listing, parsed on a thread beside its compile into the AST memo
    (project2_store._ast_entries_for_tree vouched by the bytes the build posted), so the listing
    after the compile, and the upgrade's, hit the memo instead of parsing. The parse may outlive the
    build's lock (a failed build never waits for it), so a vouch holds only for files nobody wrote
    or replaced since it was taken (entries.vouch), and the memo re-checks the tree under its own
    rules on every hit: nothing here is trusted beyond a warm cache."""

    # parses in flight in one worker: a burst of failing or superseded builds cannot pile them up
    _slots = threading.BoundedSemaphore(2)

    def __init__(self, tree: str, target: dict, posted: dict):
        self.tree, self.target = tree, dict(target)
        self.posted = {rel: _content_sha(text) for rel, text in posted.items() if isinstance(text, str)}
        self._done = threading.Event()
        if not self._slots.acquire(blocking=False):
            self._done.set()
            return
        try:
            threading.Thread(target=self._run, daemon=True, name="kscope-tree-entries").start()
        except Exception:
            self._slots.release()
            self._done.set()

    def _run(self):
        try:
            _ast_entries_for_tree(self.tree, self.target, self.posted)
        except Exception:
            pass                            # advisory: the listing parses for itself
        finally:
            self._slots.release()
            self._done.set()

    def wait(self, timeout: float = 120.0) -> None:
        self._done.wait(timeout)


def _entry_rows_for_cubin(cfg: _OpConfig, name: str, target: dict, cubin_abs: Optional[str],
                          missing_note: str, parsed: "Optional[_TreeEntries]" = None,
                          memo_only: bool = False):
    """Entry rows for one built cubin -> ``(rows, notes, cubin_sha)``.

    The split cubin and phase A's unsplit original define the same entry symbols (the split never
    adds or removes a ``__global__``), so either gives the same rows. ``parsed``: the listing this
    build started beside its compile, joined first so the memo holds it. ``memo_only``: None unless
    the AST memo holds the tree's listing.
    """
    if parsed is not None:
        parsed.wait()
    listed = _ast_entries_for_tree(os.path.join(cfg.workdir, name, "tree"), target, memo_only=memo_only)
    if listed is None:
        return None
    ast_entries, notes, _deps = listed
    notes = list(notes)
    catalog, cubin_sha = [], None
    if cubin_abs and os.path.isfile(cubin_abs):
        try:
            from ..entries import entry_catalog      # libclang-backed: loaded on first use
            data = open(cubin_abs, "rb").read()
            cubin_sha = hashlib.sha256(data).hexdigest()
            catalog = entry_catalog(data)
        except (OSError, ValueError) as e:
            notes.append(f"cubin entry catalog unavailable: {e}")
    else:
        notes.append(missing_note)
    return _merge_catalog(target["id"], ast_entries, catalog), notes, cubin_sha


_STAMP_NOTE = "no persisted split cubin — entries are source-only"
_PHASE_A_NOTE = "phase-A cubin unavailable — entries are source-only until the upgrade lands"


# How long a build's publisher, inside its build lock, waits for the parse beside its compile
_IN_LOCK_WAIT_S = 2.0


def _listing_in_lock(cfg: _OpConfig, target: dict, facts, note: str,
                     parsed: "Optional[_TreeEntries]" = None):
    """``_entry_rows_for_cubin`` from a build's publisher, which runs inside its build lock, so the
    rows come from this build's own tree and cubin (after the lock another build of the name may
    rewrite both) -> the rows, or None and the caller lists after the lock, as it always did.

    Only while it is cheap, because the lock also holds the target's other ops (a checkout refuses
    meanwhile): the beside parse is joined for at most _IN_LOCK_WAIT_S, and the listing comes from
    the AST memo or not at all, never from a parse (a cold megakernel parse takes 30 s)."""
    if parsed is not None:
        parsed.wait(_IN_LOCK_WAIT_S)
    try:
        return _entry_rows_for_cubin(cfg, facts.name, target, facts.cubin_path, note, memo_only=True)
    except Exception:
        return None


def _reuses_rows(facts, prev: dict, rev) -> bool:
    """A memo replay of the version the index already lists for this revision keeps its rows."""
    return bool(facts.memo == "hit" and facts.version_id
                and prev.get("version_id") == facts.version_id
                and prev.get("built_revision") == rev and isinstance(prev.get("entries"), list))


def _stamp_project_build(cfg: _OpConfig, pid: str, target: dict, build, revision, file_hashes,
                         parsed: "Optional[_TreeEntries]" = None, listed=None):
    """Publish entries and provenance from the build that actually finished. ``listed``: its rows,
    read under its build lock (_listing_in_lock)."""
    if listed is not None:
        rows, notes, _listed_sha = listed
        # the rows are this build's; the stamp still needs the cubin on disk to be its own now
        cubin_sha = _file_sha(build.cubin_path)
    else:
        rows, notes, cubin_sha = _entry_rows_for_cubin(
            cfg, build.name, target, build.cubin_path, _STAMP_NOTE, parsed)
    own = getattr(build, "cubin_sha256", None)
    own_store = getattr(build, "inline_store_sha256", None)
    if (own and cubin_sha != own) or (own_store and _store_sha(cfg, build.name) != own_store):
        # the build released its lock before this stamp read the file, and another client's
        # build replaced the cubin since: stamping would give that build this revision
        return {"entries": [], "cubin_sha256": own, "entry_notes": [
            "project-index not stamped: another build of this target replaced its cubin after "
            "this build finished, and that build stamps its own"]}
    from .. import __version__
    why = _save_target_row(cfg, pid, target["id"], {
        "artifact": f"{build.name}.json", "artifact_name": build.name,
        "built_revision": revision, "built_at": utc_stamp(),
        "pipeline_version": __version__,
        "arch": build.arch, "version_id": build.version_id, "cubin_sha256": cubin_sha,
        # the inline-SASS store this build wrote, or None for a build with no blocks: a later
        # build that keeps the marker cubin changes only this
        "inline_sass_store_sha256": own_store,
        "nvcc_flags": build.nvcc_flags, "unroll_mode": build.unroll_mode,
        "file_sha256": file_hashes, "entries": rows}, revision)
    if why is not None:
        notes.append(f"project-index persist failed: {why}")
    return {"entries": rows, "entry_notes": notes, "cubin_sha256": cubin_sha}


def _build_gpu(body: dict, proj: dict):
    """``(gpu_type, arch)`` a target build names: the request's when it names either, because a
    build runs nowhere and so nothing contradicts it, else the project's gpu_type."""
    if body.get("gpu_type") is not None or body.get("arch") is not None:
        return body.get("gpu_type"), body.get("arch")
    return proj.get("gpu_type"), None


def _build_gpu_arch(cfg: _OpConfig, proj: dict):
    """The arch a target build that names no GPU resolves to, as the listing and the target-wide
    loop resolve it; None when none resolves."""
    pgt = proj.get("gpu_type")
    arch, bad = _validated_arch({"gpu_type": pgt} if pgt is not None else {}, cfg)
    return None if bad is not None else arch


def _target_want_arch(cfg: _OpConfig, pid: str, tid: str, name: str, built: dict, want,
                      named: bool):
    """The arch a target-wide build or listing holds a target to: ``want``, unless no request named
    a GPU and the target is built for a GPU one of its entries' plans pins. A run of that entry
    builds for its plan's GPU, so holding it to ``want`` would rebuild it back and forth."""
    ba = canon_arch(_built_arch(cfg, built))
    if named or not want or not ba or ba == canon_arch(want):
        return want
    # every entry, and each plan's GPU resolved as run admission resolves it, so the listing and
    # a run never disagree about a build
    for row in built.get("entries") or []:
        fn = row.get("symbol") or row.get("qualified_name")
        gt = _plan_gpu_type_peek(cfg, pid, tid, name, fn, built, {}) if fn else None
        if gt and canon_arch(_validated_arch({"gpu_type": gt}, cfg, runs=True)[0]) == ba:
            return None
    return want


def _build_target(cfg: _OpConfig, pid: str, proj: dict, target: dict, body: dict) -> Tuple[int, dict]:
    """Build one target through the ordinary recompile op and refresh its project-index rows
    (:func:`_build_target_once`), then evaluate the plans its changed #plan blocks sit under."""
    with _target_tool_scope(cfg, pid, target["id"]):
        return _evaluate_infile_after_stamp(cfg, *_build_target_once(cfg, pid, proj, target, body))


def _target_tool_scope(cfg: _OpConfig, pid: str, tid: str):
    """The tool sandbox of one target's build: its tools read and write that target's artifact folder
    and its temp dir, as a recompile's do for the kernel it names (op_worker._op_tool_scope). A project
    op names a project and a target, never a kernel, so the op worker gives it the base roots, which
    write nothing, and under those nvcc could not open its output file. A no-op when the sandbox
    is off."""
    from .op_worker import _op_tool_scope
    return _op_tool_scope(cfg, {"name": artifact_name(pid, tid)})


def one_target_artifact(cfg: _OpConfig, op_label, body) -> Optional[str]:
    """The artifact name of the one target the project op ``op_label`` is about, chosen as the op's own
    handler chooses it, or None: a run by :func:`_launch_target` (a program step's target, else its
    ``function``, where 'target::name' wins over ``target``), a trace by :func:`_named_target`, a
    build or its upgrade by ``target``, each falling back to the document's sole target. None for any
    other op, for a whole program's run, which is about several targets, and for a request its handler
    will refuse. The op worker gives the op's tools that artifact's folder (op_worker._op_tool_scope).
    It only reads: the document's one-time migration is left to the handler, which may refuse the
    request before it loads anything."""
    from .lanes import _PROJECT_TARGET_OPS
    if op_label not in _PROJECT_TARGET_OPS or not isinstance(body, dict) or not getattr(cfg, "data_dir", None):
        return None
    pid = body.get("id")
    proj, err = _load_project2(cfg, pid, migrate=False)
    if err is not None:
        return None
    if op_label == "project_run":
        if body.get("program") is not None:
            return None
        _body, _step, target, _function, err = _launch_target(cfg, pid, proj, body, migrate=False)
    elif op_label == "project_trace":
        target, _function, err = _named_target(proj, body.get("function"), body.get("target"))
    else:
        target, err = _target_of(proj, body.get("target"))
    return None if err is not None else artifact_name(pid, target["id"])


def _evaluate_infile_after_stamp(cfg: _OpConfig, code: int, payload):
    """A project build's persist leaves its changed #plan blocks' evaluation for after the stamp
    (``_infile_changed``), because the plan its run uses is the project's, which reads the kernel's
    signature through the project index. -> ``(code, payload)`` with the evaluation's reply fields."""
    changed = payload.pop("_infile_changed", None) if isinstance(payload, dict) else None
    if changed and code == 200 and payload.get("ok") and isinstance(payload.get("name"), str):
        from .recompile_persist import evaluate_infile_plans
        payload.update(evaluate_infile_plans(cfg, payload["name"], changed))
    return code, payload


def _build_target_once(cfg: _OpConfig, pid: str, proj: dict, target: dict, body: dict) -> Tuple[int, dict]:
    """Build one target through the ordinary recompile op and refresh its project-index rows.

    ``phased: true`` replies with phase A (entries from the phase-A cubin); the caller finishes with
    /api/project_build_upgrade, which persists and stamps the index as the synchronous path does.
    """
    tid = target["id"]
    name = artifact_name(pid, tid)
    rev = revision_of(proj)
    body2 = {"name": name, "files": {p: f["content"] for p, f in proj["files"].items()},
             "main": target["main"], "include_dirs": target_include_dirs(target),
             # a phased build's marker names them from its first write (staleness._pending_reasons)
             "_project": {"project": pid, "target": tid, "revision": rev}}
    if "_if_version" in body:
        body2["_if_version"] = body["_if_version"]
    if body.get("_rebuild_existing"):
        body2["_rebuild_existing"] = True
    if body.get("_fallback_of") is not None:
        body2["_fallback_of"] = body["_fallback_of"]       # checked again with the write
    gpu_type, arch = _build_gpu(body, proj)
    if gpu_type is None and arch is None:
        # under auto, the install's default GPU, never the arch the target last built for, which
        # recompile alone would keep. The saved default goes as the GPU itself, because
        # recompile checks a bare arch against a dedicated box's own GPU, not the saved one.
        if cfg.gpu_type and not getattr(cfg, "compile_only", None):
            gpu_type = cfg.gpu_type
        else:
            arch, bad = _validated_arch({}, cfg)
            if bad is not None:
                return bad
    # recompile owns and revalidates the build flags and these options. A request that names no
    # verify mode keeps the one the target's current build was asked for (a stale target's build, a
    # program's or project_run's automatic one, one by hand), never the serve's default
    from .look_measure import kept_verify
    verify = body.get("verify") or kept_verify(cfg.data_dir, name)
    body2.update({k: v for k, v in (("split", target.get("split")),
                                    ("gpu_type", gpu_type), ("arch", arch),
                                    ("verify", verify)) if v is not None})
    if body.get("inline_artifact") is True:
        body2["inline_artifact"] = True
    if body.get("phased") is True:
        body2["phased"] = True
        if body.get("need_ptx") is not None:
            body2["need_ptx"] = body.get("need_ptx")
        if body.get("fast_function") is not None:
            body2["fast_function"] = body.get("fast_function")
    # passed whatever the mode, so a plain build answers with the slice and a misplaced key refuses
    for k in ("fast_sections", "inline_slice"):
        if body.get(k) is not None:
            body2[k] = body.get(k)
    if body.get("run_follows") is not None:
        # the Run the caller sends after the reply, whose GPU may boot while this compiles
        # (serve/run_preboot.py)
        body2["run_follows"] = body["run_follows"]
    if body.get("verify_kernels") is not None:
        body2["split"] = dict(body2.get("split") or {}, verify_kernels=body["verify_kernels"])
    publications = []
    with stages.span("patches:load"):
        applied = edit_base.inline_apply_in_chain(patches._load_patches(cfg.workdir, name))
    parsed: List[_TreeEntries] = []
    listed: list = []
    reused: list = []        # the index row the publisher found this memo hit's own, under the lock

    def _parse_beside(prep):
        # the tree is on disk and about to compile: list its entries meanwhile
        if prep.get("tree_form"):
            parsed.append(_TreeEntries(os.path.join(cfg.workdir, name, "tree"), target, body2["files"]))

    def _published(facts, reply):
        publications.append(facts)
        if len(publications) > 1:
            return
        with stages.span("reply:entries"):
            if facts.upgrade_token is not None:
                listed.append(_listing_in_lock(cfg, target, facts, _PHASE_A_NOTE,
                                               parsed[0] if parsed else None))
            else:
                row = _load_pindex(cfg, pid)["targets"].get(tid) or {}
                if _reuses_rows(facts, row, rev):
                    reused.append(row)
                else:
                    listed.append(_listing_in_lock(cfg, target, facts, _STAMP_NOTE,
                                                   parsed[0] if parsed else None))
    code, payload = recompile.build(cfg, body2, publish=_published, after_prepare=_parse_beside)
    payload = _with_dropped_apply(dict(payload), name, applied)
    payload.update({"project": pid, "target": tid, "revision": rev, **artifact_reply_keys(name)})
    if not publications:
        return code, payload
    facts = publications[0]
    pre = parsed[0] if parsed else None
    rows = listed[0] if listed else None
    if facts.upgrade_token is not None:
        return _phase_a_project_reply(cfg, pid, proj, target, rev, code, payload, facts, pre, rows)
    # reuse entries only for the same memo version and project revision, as decided under the lock
    prev = _load_pindex(cfg, pid)["targets"].get(tid) or {}
    if reused and not _reuses_rows(facts, prev, rev):
        # the row changed after the lock (another build stamped it, or a save or prune dropped its
        # stamp): this build's rows are the ones it found, and listing the tree now could list
        # another build's
        return code, dict(payload, entries=reused[0]["entries"], cubin_sha256=reused[0].get("cubin_sha256"),
                          entry_notes=["project-index not stamped: this target's index row changed "
                                       "after this build finished"])
    if not reused:
        with stages.span("project:stamp"):
            payload.update(_stamp_project_build(cfg, pid, target, facts, rev, _file_hashes(proj), pre,
                                                rows))
        return code, payload
    payload.update({"entries": prev["entries"], "entry_notes": [], "cubin_sha256": prev.get("cubin_sha256")})
    # a reused legacy row must learn this version's flags and unroll mode; the build stamp is
    # the write-back base again (the document is the built revision)
    learned = {"nvcc_flags": facts.nvcc_flags, "unroll_mode": facts.unroll_mode}
    # every build writes its inline-SASS store anew (the store carries a time), memo hits too, so
    # a reused row learns this build's: left on the old store, _needs_build would rebuild on every
    # run, and a store another build wrote since differs from this one, so it still rebuilds
    # once
    own_store = getattr(facts, "inline_store_sha256", None)
    if own_store:
        learned["inline_sass_store_sha256"] = own_store
    def _older(r):    # a parked phased build's record of a document this build superseded
        pb = r.get("pending_build")
        return isinstance(pb, dict) and pb.get("revision") != rev
    if "written_sha256" in prev or _older(prev) \
            or any(k not in prev or prev[k] != v for k, v in learned.items()):
        # re-read: a scan or a parked build may have written the row since
        row = _load_pindex(cfg, pid)["targets"].get(tid) or prev
        row = {k: v for k, v in row.items()
               if k not in _WRITTEN_KEYS and not (k == "pending_build" and _older(row))}
        why = _save_target_row(cfg, pid, tid, dict(row, **learned))
        if why is not None:
            payload["entry_notes"].append(f"project-index persist failed: {why}")
    return code, payload


def _with_dropped_apply(payload: dict, name: str, applied) -> dict:
    """``payload``, saying so when the build dropped the inline SASS apply that was active: a
    build starts a new patch history, unchanged sources too, and the target runs its marker twin
    until it is patched again."""
    if applied is not None and payload.get("patches_invalidated"):
        payload["patch_dropped"] = {
            "patch_id": applied,
            "next": f"inline_sass {{name: {name!r}, expect: "
                    f"{json.dumps({'version': payload.get('version_id'), 'patch_version': None})}}}",
            "why": (f"this build started a new patch history, so the active inline SASS apply "
                    f"p{applied} went with the old one (Work from here re-adopts it): patch the "
                    "blocks again before a run")}
    return payload


def _phase_a_project_reply(cfg: _OpConfig, pid: str, proj: dict, target: dict,
                           rev: str, code: int,
                           payload: dict, facts, parsed: "Optional[_TreeEntries]" = None,
                           listed=None) -> Tuple[int, dict]:
    """A phase-A project build reply: entries from the phase-A cubin plus a ``pending_build`` record.

    The index's built stamp describes a verified build, so it is not touched here; the pending
    record keyed by the upgrade token lets the upgrade stamp what actually compiled even if the
    document moves in between.
    """
    tid = target["id"]
    name = facts.name
    rows, notes, _cubin_sha = listed if listed is not None else _entry_rows_for_cubin(
        cfg, name, target, facts.cubin_path, _PHASE_A_NOTE, parsed)
    notes.append("entries scanned from the phase-A (unsplit) cubin — the same __global__ symbol set as "
                 "the verified build; the project index updates when project_build_upgrade commits")
    # the written record stays: if this build's upgrade is lost its pending record goes, and
    # the document and the base must still agree
    with stages.span("project:index"):
        why = _save_target_row(cfg, pid, tid, dict(
            _load_pindex(cfg, pid)["targets"].get(tid) or {},
            pending_build={"token": facts.upgrade_token, "revision": rev,
                           "file_sha256": _file_hashes(proj), "main": target["main"],
                           # the document's save stamp, against which a written record is older
                           "doc_ns": int(proj.get("updated_ns") or 0),
                           "include_dirs": target_include_dirs(target)}))
    if why is not None:
        notes.append(f"project-index pending record failed: {why} — the upgrade will not stamp "
                     "the index; the next build re-stamps it")
    payload.update({"entries": rows, "entry_notes": notes, "upgrade_op": "project_build_upgrade"})
    return code, payload


# Every key each project@2 op reads (documented in serve/op_schemas.py). project_run and
# project_trace refuse the build keys: a phased build there would run against the previous
# artifact. They take verify alone, the mode of the build an unbuilt target takes first
# (admit_project_target), which the page names as its Build does. project_trace takes no dry_run:
# it would skip the plan evaluation and still trace.
PROJECT_BUILD_KEYS = frozenset({"id", "target", "files", "base_sha256", "gpu_type", "arch", "inline_artifact",
                                "phased", "need_ptx", "verify", "verify_kernels", "preempt", "nvcc_flags",
                                "fast_function", "fast_sections", "inline_slice", "run_follows"})
PROJECT_BUILD_UPGRADE_KEYS = frozenset({"id", "target", "upgrade_token", "inline_artifact",
                                        "panes_if_changed", "inline_slice"})
PROJECT_ENTRIES_KEYS = frozenset({"id", "target"})  # target only narrows the phase gate
PROJECT_RUN_KEYS = frozenset({"id", "function", "target", "gpu_type", "arch", "plan", "shape", "dims", "grid",
                              "block", "shmem", "args", "input", "dry_run", "timeout", "patch_id", "compare",
                              "bench", "ref", "numscope", "remember", "readback", "readback_elements",
                              "readback_storage", "session", "capture", "cooperative", "program",
                              "phased_timing", "download_files", "verify"})
PROJECT_TRACE_KEYS = frozenset({
    "id", "function", "target", "timeout", "device_iter_cap", "warp", "warps", "gpu_type", "arch",
    "cooperative", "plan", "shape", "dims", "grid", "block", "shmem", "args", "input", "verify"})


def _cancelled_project_target(refusal, target):
    code, payload = refusal
    payload = dict(payload)
    payload["error"] = (f"{payload.get('error')} — this token's parked build was for target "
                        f"{target!r}, which the document no longer has; the build was cancelled, "
                        "nothing was persisted, and its pending gate was cleared")
    return code, payload


def _cancel_deleted_target_build(cfg: _OpConfig, pid: str, tok, refusal):
    """The marker survives target deletion and owns the gate: cancel only the build this token
    names, persisting nothing, and say what became of it."""
    if not (isinstance(tok, str) and tok):
        return refusal
    pindex = _load_pindex(cfg, pid)
    for name in _phased.project_names(cfg.workdir, pid, None):
        marker = _phased.read_pending(cfg.workdir, name)
        if isinstance(marker, dict) and marker.get("token") == tok:
            tid = marker.get("target")
            with contextlib.suppress(OSError):
                cancel_parked_build(cfg, name, tok)
            row = (pindex.get("targets") or {}).get(tid)
            if isinstance(row, dict) and "pending_build" in row:
                _save_target_row(cfg, pid, tid, {k: v for k, v in row.items() if k != "pending_build"})
            return _cancelled_project_target(refusal, tid)
    # already cancelled by the save (prune_pindex): the client still deserves the reason
    for rec in pindex.get("cancelled_builds") or []:
        if isinstance(rec, dict) and rec.get("token") == tok:
            return _cancelled_project_target(refusal, rec.get("target"))
    return refusal


def _op_project_build_upgrade(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """:func:`_project_build_upgrade`, then the evaluation its changed #plan blocks need. A GPU boot the
    build carried for the Run that follows stops as that Run dispatches (run_preboot.dispatching)."""
    return _evaluate_infile_after_stamp(cfg, *_project_build_upgrade(cfg, body))


def _project_build_upgrade(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """COLLECT phase B for a parked phased project build and stamp the
    project index — the project spelling of /api/recompile_upgrade.

    Its own op because the parked build lives in the ``project:<id>`` lane's worker (a plain
    upgrade would land in another process and report ``upgrade_lost``), and because the verified
    build must stamp the index from the revision it compiled (``pending_build``).
    """
    pid = body.get("id")
    # before the pending record is touched: a refused shape must leave the build collectable
    bad = artifact_slice.view_keys_error({k: body.get(k) for k in ("inline_slice", "inline_artifact")})
    if bad:
        return refuse(400, "request", "bad_request", bad)
    with stages.span("project:load"):
        proj, err = _load_project2(cfg, pid)
    if err is not None:
        return err
    tok = body.get("upgrade_token")
    target, terr = _target_of(proj, body.get("target"))
    if terr is not None:
        return _cancel_deleted_target_build(cfg, pid, tok, terr)
    tid = target["id"]
    name = artifact_name(pid, tid)
    # Refuse a superseded token before the single-use take; with no pindex record, recompile's
    # marker check decides.
    with stages.span("project:load"):
        pend0 = (_load_pindex(cfg, pid)["targets"].get(tid) or {}).get("pending_build")
    if isinstance(pend0, dict) and pend0.get("token") and isinstance(tok, str) and tok \
            and pend0["token"] != tok:
        return 409, {
            "ok": False, "stage": "upgrade_lost", "project": pid,
            "target": tid, "name": name, "upgrade_pending": True,
            "fallback": "project_build", "reason": "generation_superseded",
            "error": f"this token is not {tid!r}'s current pending build — a newer build superseded it "
                     "(or the request names the wrong target).  The token was NOT spent and the "
                     "outstanding build is untouched: re-POST /api/project_build to build the current "
                     "document."}
    publications = []
    listed: list = []
    with stages.span("patches:load"):
        applied = edit_base.inline_apply_in_chain(patches._load_patches(cfg.workdir, name))

    def _like(pend):
        return {"id": tid, "main": pend.get("main") or target["main"],
                "include_dirs": pend.get("include_dirs") or ["."]}

    def _published(facts, reply):
        publications.append(facts)
        if len(publications) > 1:
            return
        # read again under the lock: phase A records its pending build after its own lock
        pend_in = (_load_pindex(cfg, pid)["targets"].get(tid) or {}).get("pending_build")
        if isinstance(pend_in, dict) and pend_in.get("token") == tok:
            with stages.span("reply:entries"):
                listed.append((_like(pend_in), _listing_in_lock(cfg, _like(pend_in), facts, _STAMP_NOTE)))
    code, payload = recompile_phased.upgrade(
        cfg, {"name": name, "upgrade_token": tok, "inline_artifact": body.get("inline_artifact") is True,
              "panes_if_changed": body.get("panes_if_changed") is True,
              **({"inline_slice": body["inline_slice"]} if body.get("inline_slice") is not None else {})},
        publish=_published)
    payload = _with_dropped_apply(dict(payload), name, applied)
    payload.update({"project": pid, "target": tid, **artifact_reply_keys(name)})
    with stages.span("project:load"):
        row = dict(_load_pindex(cfg, pid)["targets"].get(tid) or {})
    pend = row.get("pending_build")
    mine = isinstance(pend, dict) and tok is not None and pend.get("token") == tok
    if not publications:
        # The token is spent, so drop the pending record it owns, unless the reply promises a
        # retry (a busy side build reparked the build, and its commit stamps from this record).
        # One owned by a newer token stays; that build is still coming.
        if mine and payload.get("retry") is not True:
            row.pop("pending_build")
            _save_target_row(cfg, pid, tid, row)
        # a bare recompile retry would bypass the doc write-back and the pindex stamp
        if payload.get("fallback") == "recompile":
            payload["fallback"] = "project_build"
        return code, payload
    if not mine:
        # No matching provenance: drop the built stamp, keep the scan cache and any newer pending
        _save_target_row(cfg, pid, tid, {k: v for k, v in row.items() if k in ("scan", "pending_build")})
        payload["entry_notes"] = [
            "project-index not stamped: no pending-build record matches this token (a newer build "
            "superseded it, another server interleaved, or the phase-A record write failed) — the "
            "previous built stamp was dropped so nothing stale can be served; the next build or run "
            "re-stamps it"]
        return code, payload
    # stamp exactly what compiled: phase A's revision and hashes, rows from the committed split
    target_like = _like(pend)
    hashes = pend.get("file_sha256")
    rows = listed[0][1] if listed and listed[0][0] == target_like else None
    with stages.span("project:stamp"):
        payload.update(_stamp_project_build(cfg, pid, target_like, publications[0], pend.get("revision"),
                                            hashes if isinstance(hashes, dict) else {}, listed=rows))
    payload["revision"] = pend.get("revision")
    return code, payload


# Re-judge passes after the document moved under a write-back (another target's build landing its
# own); exhausting them refuses and writes nothing.
_WRITE_BACK_TRIES = 4


def _write_back_files(cfg: _OpConfig, pid: str, proj: dict, target: dict, posted: dict, base_sha256=None):
    """Merge the source pane's edited files into the project document before the build.

    The document is the single source of truth, so what compiles and what it says never diverge
    (docs/PROJECT_WRITE_BACK.md). Each posted file is judged against its base: the pane's own
    ``base_sha256`` entry when given, else the newest record this target holds of the file: the
    bytes its last write-back put in the document (``written_sha256``, kept until a build stamp
    replaces it, so a refused build leaves document and base agreeing), a phase-A record, or the
    last good build's stamped hash:
    posted == doc: no-op; posted == base: skip (the doc moved on); doc == base: write; all differ:
    conflict, refuse the whole build; doc lacks the file: skip unedited bytes, else conflict (a
    build never resurrects a deleted file); no base: write only when the target is up to date.
    The workdir tree is never the base: a failed build leaves its attempt there, and a save by
    another writer (project_save) moves no base, so an edit over it still conflicts.
    Builds of two targets run on two lanes, so the save pins the ``updated_ns`` it read; a moved
    document re-reads and re-judges, so an edit the other build also touched now conflicts.
    -> ``(proj2, target2, (wrote, skipped), None)`` or ``(None, None, None, refusal)``.
    """
    if not isinstance(posted, dict) or not posted:
        return None, None, None, _req400("'files' must be a non-empty object {relpath: content}")
    if base_sha256 is not None and not (isinstance(base_sha256, dict) and all(
            isinstance(k, str) and isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
            for k, v in base_sha256.items())):
        return None, None, None, _req400("'base_sha256' must be an object {relpath: sha256-hex}")
    client_base = dict(base_sha256 or {})
    tid = target["id"]
    for _try in range(_WRITE_BACK_TRIES):
        out = _write_back_attempt(cfg, pid, proj, target, posted, client_base)
        err = out[3]
        moved = (isinstance(err, tuple) and err[0] == 200 and isinstance(err[1], dict)
                 and err[1].get("stage") == "conflict" and "expected_updated_ns" in err[1])
        if not moved:
            return out
        proj, lerr = _load_project2(cfg, pid)
        if lerr is not None:
            return None, None, None, lerr
        target, terr = _target_of(proj, tid)
        if terr is not None:
            return None, None, None, terr
    return None, None, None, (200, {
        "ok": False, "stage": "conflict", "project": pid, "target": tid,
        "error": f"write-back refused: another writer saved the project document {_WRITE_BACK_TRIES} "
                 "times while this build merged its edit in — NOTHING was written and your edit is "
                 "intact in the editor; press build again",
        "hint": "another target of this project is building or being saved right now; the retry "
                "lands as soon as it settles"})


def _write_back_attempt(cfg: _OpConfig, pid: str, proj: dict, target: dict, posted: dict, client_base: dict):
    """One judge-and-save pass; a conflict carrying ``expected_updated_ns`` means retry."""
    tid = target["id"]
    built = _load_pindex(cfg, pid)["targets"].get(tid) or {}
    # A phased build's pending record is newer than the verified stamp: phase A saved the pane's
    # bytes into the doc. Judging the next edit against the older base would call every second
    # build of the edit loop a conflict. A lingering record stays a valid base.
    pend = built.get("pending_build")
    pend = pend if isinstance(pend, dict) else {}
    cur_rev = revision_of(proj)
    up_to_date = cur_rev in (built.get("built_revision"), pend.get("revision"))
    base_shas = pend.get("file_sha256")
    if not isinstance(base_shas, dict):
        base_shas = built.get("file_sha256") if isinstance(built.get("file_sha256"), dict) else {}
    # this caller's own write-backs to this target since its last stamp are newer than either
    # record; another caller's are not a base it edited from
    written = built.get("written_sha256")
    by = built.get("written_by")
    w_ns = built.get("written_ns") if isinstance(built.get("written_ns"), dict) else {}
    me = str(getattr(cfg, "actor", None))
    p_ns = pend.get("doc_ns") if isinstance(pend.get("doc_ns"), int) else None

    def _newer_than_phase_a(rel):   # a phase A of a later save of the document outranks it
        return p_ns is None or not isinstance(w_ns.get(rel), int) or w_ns[rel] >= p_ns
    if isinstance(written, dict):
        base_shas = dict(base_shas, **{r: h for r, h in written.items()
                                       if isinstance(by, dict) and by.get(r) == me
                                       and _newer_than_phase_a(r)})
    files = {k: dict(v) for k, v in (proj.get("files") or {}).items()}
    wrote, skipped, conflicts = [], [], []
    base_of: Dict[str, str] = {}           # rel -> "pane" | "index" | "none"
    for rel, content in posted.items():
        if isinstance(content, dict):          # {content: str} shorthand
            content = content.get("content")
        if not isinstance(rel, str) or not isinstance(content, str):
            return None, None, None, _req400("'files' must map relpath strings to content strings")
        doc_c = (files.get(rel) or {}).get("content")
        base_sha = client_base.get(rel, base_shas.get(rel))
        base_of[rel] = "pane" if rel in client_base else "index" if base_sha is not None else "none"
        if content == doc_c:
            continue
        if base_sha is not None and _content_sha(content) == base_sha:
            skipped.append(rel)    # unedited: the doc is newer, or deleted the file (keep it so)
        elif doc_c is not None and (_content_sha(doc_c) == base_sha if base_sha is not None else up_to_date):
            files[rel] = {"content": content}
            wrote.append(rel)
        else:
            conflicts.append(rel)  # a build never resurrects a deleted file
    if conflicts:
        return None, None, None, (200, {
            "ok": False, "stage": "conflict",
            "error": f"write-back refused: {', '.join(sorted(conflicts))} changed in the project "
                     "document since this build was loaded — your edit is based on older content, and "
                     "the document is the source of truth (never clobbered)",
            "hint": "use the merge / keep mine / take document actions under the status line; or "
                    f"project_load {{id: {pid!r}}} for the current document, re-apply the edit and "
                    "post it with base_sha256 = that file's file_sha256 (this reply carries the "
                    "document's file_sha256 too)",
            "conflicts": sorted(conflicts),
            "base_of": {r: base_of.get(r, "none") for r in sorted(conflicts)},
            "file_sha256": doc_file_sha256(proj)})
    if not wrote:
        return proj, target, (wrote, skipped), None
    # One save path (it re-validates, keeps created_ns, mirrors the tracked file), guarded by the
    # updated_ns this pass judged against.
    code, saved = project_ops._op_project_save(
        cfg, {"id": pid, "project": dict(proj, files=files),
              "expect_updated_ns": int(proj.get("updated_ns") or 0)})
    if code != 200 or not saved.get("ok"):
        return None, None, None, (code, saved)
    try:
        # a caller that names its own base keeps it (the web pane): only base-less posts are
        # recorded, so a same-principal caller (tokenless loopback is one) never inherits them
        _save_pindex_written(cfg, pid, tid,
                             {rel: _content_sha(files[rel]["content"]) for rel in wrote
                              if rel not in client_base},
                             int(saved.get("updated_ns") or 0), str(getattr(cfg, "actor", None)),
                             clear=[rel for rel in wrote if rel in client_base])
    except OSError:
        pass    # the index keeps the older base; the replies' file_sha256 still let a client name it
    proj2, err = _load_project2(cfg, pid)
    if err is not None:
        return None, None, None, err
    target2, err = _target_of(proj2, tid)
    if err is not None:
        return None, None, None, err
    return proj2, target2, (wrote, skipped), None


def _check_build_flags(cfg: _OpConfig, flags):
    """project_build's ``nvcc_flags`` with the fast-math default, under the policy, as a list a build
    record can hold (no repeats)."""
    flags, why = launch_spec.request_nvcc_flags(flags)
    if why is not None:
        return None, _req400(why)
    clean, why = validate_flags(flags, policy=getattr(cfg, "nvcc_flags_policy", None))
    if why is None and launch_spec.build_edit_for_flags(clean) is None:
        why = "'nvcc_flags' repeats a flag; send each flag once"
    return (None, _req400(why)) if why is not None else (clean, None)


def _save_project_build_flags(cfg: _OpConfig, pid: str, proj: dict, flags: list) -> Tuple[list, dict]:
    """Write ``flags`` into every target's build record (one flag line for the tree) -> ``(saved, failed)``.

    An authored record is overwritten: the caller said these flags.
    """
    saved, failed = [], {}
    for t in proj["targets"]:
        name = artifact_name(pid, t["id"])
        _adir, why = _artifact_dir(cfg.workdir, name)
        if why is None:
            # refuse a malformed record as every build does; rewriting it would drop its bad half
            try:
                _record_nvcc_flags(cfg, name)
            except ValueError as e:
                why = f"{e} — fix it with launch_spec {{clear: true}} first"
        if why is None:
            _block, why = catalog_ops._save_build_flags(cfg, name, flags)
        if why is None:
            saved.append(name)
        else:
            failed[name] = why
    _unstamp_legacy_rows(cfg, pid, [t["id"] for t in proj["targets"] if artifact_name(pid, t["id"]) in saved])
    return saved, failed


def _unstamp_legacy_rows(cfg: _OpConfig, pid: str, tids: list) -> None:
    """Drop the built stamp of rows stamped before builds recorded flags.

    _needs_build grandfathers such a row, so once its record is rewritten it would run the old
    binary as fresh.
    """
    rows = _load_pindex(cfg, pid).get("targets") or {}
    legacy = {tid: {k: v for k, v in rows[tid].items() if k in ("scan", "pending_build", *_WRITTEN_KEYS)}
              for tid in tids if isinstance(rows.get(tid), dict)
              and "built_revision" in rows[tid] and "nvcc_flags" not in rows[tid]}
    if legacy:
        with contextlib.suppress(OSError):
            _save_pindex(cfg, pid, {"targets": legacy}, targets=list(legacy))


def _op_project_build(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Build a project target (compile its kernels into artifacts); nvcc_flags sets every target's
    build flags first."""
    pid = body.get("id")
    # before any record is rewritten or file written back, as the build itself checks them
    bad = artifact_slice.view_keys_error(body)
    if bad:
        return refuse(400, "request", "bad_request", bad)
    with stages.span("project:load"):
        proj, err = _load_project2(cfg, pid)
    if err is not None:
        return err
    if body.get("target") is None and len(proj.get("targets") or []) > 1:
        return _build_every_stale_target(cfg, pid, proj, body)
    target, err = _target_of(proj, body.get("target"))
    if err is not None:
        return err
    flags = None
    if body.get("nvcc_flags") is not None:
        flags, err = _check_build_flags(cfg, body["nvcc_flags"])
        if err is not None:
            return err
        # the build's arch refusals come before any record is rewritten or file written back
        gt, arch = _build_gpu(body, proj)
        _arch, bad = _validated_arch({"arch": arch, "gpu_type": gt}, cfg)
        if bad is not None:
            return bad
    if body.get("_fallback_of") is not None:
        # the page's rebuild after a lost upgrade: refused before the write-back when a file of
        # that phase-A build was saved since, or nothing proves it was not
        from . import source_stamps
        fallback_of = artifact_name(pid, target["id"])
        with source_stamps.lock(cfg, fallback_of):
            err = source_stamps.fallback_refusal(cfg, fallback_of, body["_fallback_of"])
        if err is not None:
            return err
    wb = None
    if body.get("files") is not None:
        with stages.span("project:save"):
            proj, target, wb, err = _write_back_files(
                cfg, pid, proj, target, body["files"],
                base_sha256=body.get("base_sha256"))
        if err is not None:
            return err
    # the document this build read, refused or not: a client's next base_sha256
    doc_keys = {"file_sha256": doc_file_sha256(proj),
                **({"write_back": {"wrote": sorted(wb[0]), "skipped": sorted(wb[1])}}
                   if wb is not None else {})}
    tid = target["id"]
    mine = artifact_name(pid, tid)
    saved, failed = [], {}
    if flags is not None:
        saved, failed = _save_project_build_flags(cfg, pid, proj, flags)
        if mine in failed:
            # building with the old flags would answer a question the caller did not ask
            return 200, {"ok": False, "stage": "build_settings",
                         "code": "build_settings", "project": pid, "target": tid,
                         "error": f"nvcc_flags were not saved for {mine}: {failed[mine]}; nothing was built",
                         "build_saved": saved, "build_save_failed": failed, **doc_keys}
    if body.get("gpu_type") is None and body.get("arch") is None:
        # a target built for a GPU one of its entries' plans pins keeps that arch, as the target-wide
        # loop keeps it: the project pane's Open and Build come here, and building for the project's
        # GPU had the next Run of that entry rebuild it back
        # a GPU that resolves to nothing is left to the build, which refuses it by name
        with stages.span("project:arch"):
            built = _load_pindex(cfg, pid)["targets"].get(tid) or {}
            want = _build_gpu_arch(cfg, proj)
            if want and _target_want_arch(cfg, pid, tid, mine, built, want, False) is None:
                body = dict(body, arch=canon_arch(_built_arch(cfg, built)))
    code, payload = _build_target(cfg, pid, proj, target, body)
    payload.update(doc_keys)
    if flags is None:
        return code, payload
    payload["build_saved"] = saved
    # the flags are every target's, the build is this one's: say both
    others = [t["id"] for t in proj["targets"] if t["id"] != tid and artifact_name(pid, t["id"]) in saved]
    if others:
        payload["build_saved_note"] = (
            f"nvcc_flags saved for every target; this call builds only {tid}. "
            f"{', '.join(others)} use them from their next build: project_run rebuilds every stale target")
    if failed:
        payload["build_save_failed"] = failed
    # a concurrent project_build {nvcc_flags} can rewrite the record before the compile
    want = launch_spec.resolved_nvcc_flags(launch_spec.build_edit_for_flags(flags))
    got = payload.get("nvcc_flags")
    if payload.get("ok") and isinstance(got, list) and got != want:
        payload["build_flags_note"] = (
            f"compiled with {got}, not the requested {want}: another "
            "project_build changed the build settings meanwhile")
    return code, payload


# Keys of one target's build: without 'target' they still refuse.
_ONE_TARGET_BUILD_KEYS = ("files", "base_sha256", "inline_artifact", "phased", "need_ptx", "verify_kernels",
                          "fast_sections", "inline_slice", "run_follows")


def _build_every_stale_target(cfg: _OpConfig, pid: str, proj: dict, body: dict) -> Tuple[int, dict]:
    """``project_build {id}`` on several targets: build every target project_run would rebuild, in order."""
    t0 = time.monotonic()
    one = [k for k in _ONE_TARGET_BUILD_KEYS if body.get(k) is not None]
    if one:
        return _req400(f"this project has several targets — pass 'target' (one of "
                       f"{[t['id'] for t in proj['targets']]}): {', '.join(repr(k) for k in one)} go to "
                       "one target's build. Without 'target' and those keys, project_build builds every "
                       "stale target")
    gt, arch = _build_gpu(body, proj)
    named = body.get("gpu_type") is not None or body.get("arch") is not None
    want, bad = _validated_arch({"arch": arch, "gpu_type": gt}, cfg)
    if bad is not None:
        return bad
    saved, failed = [], {}
    if body.get("nvcc_flags") is not None:
        flags, err = _check_build_flags(cfg, body["nvcc_flags"])
        if err is not None:
            return err
        saved, failed = _save_project_build_flags(cfg, pid, proj, flags)
        if failed:
            return 200, {"ok": False, "stage": "build_settings",
                         "code": "build_settings", "project": pid,
                         "error": f"nvcc_flags were not saved for {sorted(failed)}; nothing was built",
                         "build_saved": saved, "build_save_failed": failed}
    # the dispatcher pops preempt before any op sees the body
    sub = {k: body[k] for k in ("gpu_type", "arch", "verify") if body.get(k) is not None}
    builds, fresh, code = [], [], 200
    for t in proj["targets"]:
        tid = t["id"]
        name = artifact_name(pid, tid)
        built = _load_pindex(cfg, pid)["targets"].get(tid) or {}
        w = _target_want_arch(cfg, pid, tid, name, built, want, named)
        # a build its plan's GPU keeps rebuilds for that GPU's arch when it is stale otherwise
        sub_t = sub if w is not None or want is None else dict(sub, arch=canon_arch(_built_arch(cfg, built)))
        try:
            # stale against the resolved arch, never the one it was last built for, or built in
            # another verify mode than the one asked for
            why = (_needs_build(cfg, name, built, revision_of(proj), w,
                                _effective_nvcc_flags(cfg, name), _effective_unroll(cfg, name))
                   or _other_mode(cfg, name, built, body.get("verify")))
        except ValueError as e:
            why, c, bp = None, 500, {"ok": False, "stage": "launch-spec-store", "error": str(e)}
        else:
            if why is None:
                fresh.append(tid)
                continue
            c, bp = _build_target(cfg, pid, proj, t, sub_t)
        # verify_mode with verified and identical: an "off" build carries both as true, since it split
        # nothing, and only its mode says it was built as written, with no proof
        row = {"target": tid, "ok": bool(bp.get("ok")), "name": name,
               **({"build_reason": why} if why else {}),
               **{k: bp[k] for k in ("stage", "code", "error", "hint", "elapsed_ms", "memo", "verified",
                                     "identical", "verify_mode", "split_unproven", "nvcc_flags", "math",
                                     "arch", "version_id", "arch_refused")
                  if k in bp},
               **({"stderr": bp["stderr"][-4000:]}
                  if not bp.get("ok") and isinstance(bp.get("stderr"), str) else {}),
               "kernels": [k.get("function") for k in bp.get("kernels") or []
                           if isinstance(k, dict)]}
        builds.append(row)
        if not row["ok"] and code == 200:
            code = c if c != 200 else 400
    done = [r["target"] for r in builds]
    ok = all(r["ok"] for r in builds)
    note = ("no 'target': " + (f"built every stale target ({', '.join(done)})"
                               if done else "every target is up to date")
            + (f"; up to date: {', '.join(fresh)}" if done and fresh else "")
            + ". project_build {id, target} rebuilds one")
    return code, {"ok": ok, "stage": "done" if ok else "build", "project": pid,
                  "built": done, "fresh": fresh, "builds": builds, "note": note,
                  "file_sha256": doc_file_sha256(proj),
                  **({"build_saved": saved} if saved else {}),
                  "elapsed_ms": int((time.monotonic() - t0) * 1000)}


def _op_project_entries(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The kernels (entries) a built project target contains, with their artifacts."""
    pid = body.get("id")
    proj, err = _load_project2(cfg, pid)
    if err is not None:
        return err
    rev = revision_of(proj)
    pindex = _load_pindex(cfg, pid)
    out_targets: Dict[str, dict] = {}
    pgt = proj.get("gpu_type")
    want = False                     # the arch builds resolve to, read once a built target needs it
    for target in proj["targets"]:
        tid = target["id"]
        name = artifact_name(pid, tid)
        built = pindex["targets"].get(tid) or {}
        # only a real built_revision with its artifact on disk is built/stale; a deleted artifact
        # re-reports unbuilt so open/run/trace rebuild instead of 404ing
        status = "unbuilt"
        if built.get("built_revision") and versions.has_artifact(cfg.data_dir, name):
            status = "built" if built.get("built_revision") == rev else "stale"
        arch_why = None
        if status == "built":
            rows = built.get("entries") or []
            notes: List[str] = []
            if want is False and not _serve_mode.cpu_only():
                # a listing never refuses: an unresolved GPU just skips the arch check
                want = _validated_arch({"gpu_type": pgt} if pgt is not None else {}, cfg)[0]
            # cpu-only: nothing runs here, so a build for whichever GPU Build for picked is current
            w = None if _serve_mode.cpu_only() else canon_arch(
                _target_want_arch(cfg, pid, tid, name, built, want, False))
            ba = canon_arch(_built_arch(cfg, built))
            if w and ba and w != ba:
                # Open and Build all rebuild a stale target, as a run does
                arch_why = (f"built for {ba}, but this install builds it for {w}, the "
                            + ("project's GPU" if pgt is not None else "default GPU"))
        else:
            # Enumerate from the scan tree, cached on the target's own file closure (_scan_key):
            # re-listing a 22-TU project must take milliseconds, and one edit must not rescan all.
            cache = (pindex["targets"].get(tid) or {}).get("scan") or {}
            ckey = _scan_key(proj, target, cache.get("deps"))
            if ckey is not None and cache.get("key") == ckey:
                rows = cache.get("entries") or []
                notes = list(cache.get("notes") or [])
            else:
                _src, scan, merr = _materialize_scan(cfg, name, proj, target)
                if merr is not None:
                    return merr
                ast_entries, notes, deps = _ast_entries_for_tree(scan, target)
                rows = _merge_catalog(tid, ast_entries, [])
                nkey = _scan_key(proj, target, deps)
                if nkey is not None:
                    with contextlib.suppress(OSError):    # the cache is advisory
                        _save_pindex_scan(cfg, pid, tid, {"revision": rev, "key": nkey,
                                                          "deps": sorted(set(deps)),
                                                          "entries": rows, "notes": notes})
        # authored config whose selector matches no row is surfaced as orphaned, never ignored
        known = {r.get(k) for r in rows for k in ("symbol", "qualified_name", "fid")}
        orphaned = []
        for key in proj.get("entries") or {}:
            sel = key[len(tid) + 2:]
            # a mangled-symbol key can only be judged against a built catalog
            if key.startswith(f"{tid}::") and sel not in known \
                    and (status == "built" or not sel.startswith("_Z")):
                orphaned.append(key)
        from .staleness import state, project_state, target_status
        fresh = (project_state(cfg, built, rev, gpu_type=pgt, pid=pid, tid=tid)
                 if status != "unbuilt" else state())
        out_targets[tid] = {"status": target_status(fresh, status),
                            "freshness": fresh,
                            **({"stale_reason": arch_why} if arch_why else {}),
                            "artifact": f"{name}.json",
                            "artifact_name": name,
                            "built_revision": built.get("built_revision"),
                            "entries": rows, "notes": notes,
                            **({"orphaned": sorted(orphaned)}
                               if orphaned else {})}
    return 200, {"ok": True, "stage": "done", "schema": PINDEX_SCHEMA,
                 "project": pid, "revision": rev, "targets": out_targets,
                 "file_sha256": doc_file_sha256(proj)}


def _op_project_trace(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Value-trace ONE entry of a project@2 target: instrument the file that
    DEFINES it via a target-scoped shadow tree (headers included — the
    main-file-only instrumentation silently traced header kernels as
    empty), derive the launch through the general ABI binding + dim
    vocabulary, execute over the MCP boundary, and persist the trace bound
    to the target artifact's immutable version.  The device first-K cap
    (owner v1 decision) is ON by default: ``device_iter_cap`` 25, pass 0
    to disable."""
    pid = body.get("id")
    proj, err = _load_project2(cfg, pid)
    if err is not None:
        return err
    target, function, err = _named_target(proj, body.get("function"), body.get("target"))
    if err is not None:
        return err
    tid = target["id"]
    name = artifact_name(pid, tid)
    rev = revision_of(proj)
    knobs, refusal = _trace_knobs(body)
    if refusal is not None:
        return refusal
    timeout, dic, warp, warps = knobs
    admitted, refusal = admit_project_target(cfg, pid, proj, target, name, rev, function, body,
                                             tree_checked=True)
    if refusal is not None:
        return refusal
    built, arch, gt, eff_flags, auto_built = (admitted[k] for k in
                                              ("built", "arch", "gpu_type", "flags", "auto_built"))
    row, refusal = _traceable_entry(cfg, name, built, function, pid, tid)
    if refusal is None:
        # the project trace is the whole-kernel parts trace, so a long function has no section of it here
        refusal = run.long_trace_refusal(
            patches._find_cubin(cfg, name), [row["symbol"]],
            "project_trace traces every CUDA operation: trace a section with sass_trace's range, or "
            "ktime's points.sections")
    if refusal is not None:
        return refusal
    launch, refusal = _trace_request(cfg, proj, pid, tid, name, row, function, body, (built, arch, gt, warp))
    if refusal is not None:
        return refusal
    finalize, finalize_refusal, pack_notes = _trace_finalizer(cfg, launch)

    from ..mcp_trace import RUNNER_NAME, available, run_trace_mcp
    ok, kb_why = available()
    if not ok:
        from ..kbox_client import unconfigured_words
        kb_why, kb_hint = unconfigured_words(kb_why)
        return 200, {"ok": False, "stage": "mcp-config",
                     "error": "/api/project_trace executes code on a Modal GPU through the KernelBox "
                              f"MCP boundary, which is not configured: {kb_why}",
                     "hint": kb_hint}

    bound, refusal = _trace_binding(cfg, proj, target, name, row["symbol"],
                                    admitted_build(cfg, pid, tid, built, rev))
    if refusal is not None:
        return refusal
    artifact, version, tree, wdir = bound
    # the tree copy is this request's own (_trace_binding): it goes when the trace ends
    try:
        # the instrument split replays the artifact's split flags and recorded salvage
        split_builtins_flag, helpers_flag = run.trace_split_flags(artifact)
        replay_path = os.path.join(tree, *row["file"].split("/"))
        replay_keys, replay_note, replay_refusal = run.trace_split_replay(artifact, row["file"], replay_path)
        if replay_refusal is not None:
            return replay_refusal
        t0 = time.monotonic()
        try:
            trace_flags, flag_error = validate_flags(
                eff_flags, policy=cfg.nvcc_flags_policy, label="the effective NVCC flags")
            if flag_error is not None:
                return 400, {"ok": False, "stage": "request", "error": flag_error}
            # a raw -I into the tree reads the copy too, never the live tree
            trace_flags, flag_error = tree_record.flags_into_copy(
                trace_flags, os.path.join(cfg.workdir, name, "tree"), tree)
            if flag_error is not None:
                return 400, {"ok": False, "stage": "request", "error": flag_error}
            if warps is None and body.get("warp") is None and launch.plan.get("warps") is not None:
                warps = warp_select.parse(launch.plan["warps"])      # the plan's set; it checked its shape
            def traced(keys):
                """The runner's trace of the target's function, the statements ``keys`` kept whole."""
                return run_trace_mcp(
                    os.path.join(tree, *target["main"].split("/")), launch.src_name,
                    arch=launch.arch, grid=launch.grid, block=launch.block, workdir=wdir,
                    includes=[tree if d == "." else os.path.join(tree, d) for d in target_include_dirs(target)],
                    timeout=timeout, device_iter_cap=dic, warp=launch.warp, warps=warps,
                    gpu_type=launch.gt, tree_root=tree, target_rel=row["file"],
                    gpu_count=launch.plan.get("gpu_count", 1),
                    multi_gpu=launch.plan.get("multi_gpu"), cluster=launch.plan.get("cluster"),
                    symbol=row["symbol"], dims=launch.dims_raw, finalize_args=finalize,
                    verify_execution=lambda result, inputs, expects: run.verify_trace_execution(
                        cfg, result, inputs, expects, launch.gt),
                    smem=launch.smem, cooperative=launch.coop, nvcc_flags=trace_flags,
                    split_builtin_reads=split_builtins_flag, split_inline_helpers=helpers_flag,
                    **({"split_reverted": keys} if keys else {}))
            # a verbatim build whose plain split does not compile is traced again, every statement whole, as
            # /api/trace does (run.verbatim_whole_retry)
            t, whole_note = run.verbatim_whole_retry(traced(replay_keys), traced, artifact, row["file"], replay_path)
            replay_note = whole_note or replay_note
        except Exception as e:
            return 200, _exc_payload("trace", e, kernel=function)
        pack_note = {"pack_note": "; ".join(dict.fromkeys(pack_notes))} if pack_notes else {}
        failed = _trace_failure(t, finalize_refusal.get("r"), pack_note, launch.trace_from, RUNNER_NAME)
        if failed is not None:
            fcode, fpay = failed
            if isinstance(fpay, dict) and fpay.get("code") == "marker_twin_not_runnable":
                blocks_here = edit_base.build_blocks(cfg, name)
                if blocks_here > 0:
                    fpay = dict(fpay, project=pid, target=tid, name=name, blocks=blocks_here,
                                hint=run.block_kernel_trace_hint(name, function))
            return fcode, fpay
        # a verbatim build from before its artifact said so says it in its equivalence note
        from .look_measure import is_verbatim
        run.with_split_replay(t, replay_note, verbatim=is_verbatim(artifact))
        entry = run.persist_trace(cfg, name, row["symbol"], t, launch.arch, launch.grid,
                                   launch.block, version, RUNNER_NAME)
        payload = {"ok": True, "stage": "done", "name": name, "project": pid,
                   "target": tid, "fid": f"{tid}::{row['symbol']}",
                   "revision": rev, "runner": RUNNER_NAME,
                   "elapsed_ms": _ms(t0), "kernels": [entry],
                   "launch_from": launch.trace_from}
        if t.get("input") is not None:
            # /api/sassrun's reply shape; the trace artifact keeps the bare list
            payload["input"] = {"resolved": t["input"]}
        plan = launch.plan
        if plan:
            payload["plan_launch"] = sorted(k for k in plan
                                            if k in ("grid", "block", "shmem", "dims", "args", "input",
                                                     "pack", "warp", "gpu_type", "cooperative"))
        payload.update(launch.plan_info)
        if run.launch_plan_of(plan) is not None:
            payload["launch_plan"] = run.launch_plan_of(plan)
        # a plan group the request's counts broke ran unpacked: said out loud
        payload.update(pack_note)
        if auto_built:
            payload["auto_built"] = True
        return 200, payload
    finally:
        shutil.rmtree(tree, ignore_errors=True)


@dataclass(frozen=True, slots=True)
class _TraceLaunch:
    """One trace's launch, layered exactly as project_run layers it."""
    plan: dict
    plan_info: dict
    warp: int
    coop: bool
    gt: Optional[str]
    arch: str
    dims_raw: dict
    grid: tuple
    block: tuple
    smem: int
    src_name: str
    args: object
    inp: object
    layers: tuple
    trace_from: dict


def _trace_plan_refusal(function: str, plan: dict):
    if plan.get("exec") is not None:
        return 409, {"ok": False, "stage": "exec-side", "code": "exec_side_trace",
                     "error": f"the plan for {function!r} has [exec], which runs on one locality domain's "
                              "SMs, and tracing runs on the whole GPU for now: take [exec] out of the "
                              "plan to trace it"}
    if "launch_attrs" in plan:
        attrs = ", ".join(sorted(plan["launch_attrs"]))
        return 409, {"ok": False, "stage": "request", "code": "project_trace_launch_attrs",
                     "error": f"Project tracing cannot apply the saved launch attributes {attrs}, "
                              "so remove launch_attrs from the saved plan or trace with plan: false."}
    return None


def _trace_request(cfg: _OpConfig, proj: dict, pid: str, tid: str, name: str, row: dict, function: str,
                   body: dict, start: tuple):
    """The plan, dims, launch, args and input of a trace -> ``(_TraceLaunch, None)`` or a refusal.

    ``start`` is ``(built, arch, gpu_type, warp)`` before the plan layers its own. A request must
    never trace under other dims than it would run under."""
    built, arch, gt, warp = start
    override = _entry_override(proj, tid, row["symbol"], row.get("qualified_name"))
    plan, plan_info, refusal = _plan_layer(cfg, pid, tid, name, row["symbol"], body)
    if refusal is None:
        refusal = _trace_plan_refusal(function, plan)
    if refusal is not None:
        return None, refusal
    if (body.get("warp") is None and body.get("warps") is None and plan.get("warps") is None
            and plan.get("warp") is not None):
        warp = int(plan["warp"])
    if body.get("cooperative") is not None and not isinstance(body["cooperative"], bool):
        return None, _req400("'cooperative' must be a boolean (true asks for a cooperative grid "
                             "launch — what grid.sync() needs) or absent")
    # the request's key, else the plan's; an explicit false beats a plan that says true
    coop = _first_set(body.get("cooperative"), plan.get("cooperative") is True)
    if body.get("gpu_type") is None and plan.get("gpu_type") is not None:
        gt = plan["gpu_type"]
        arch, bad = _validated_arch({"arch": body.get("arch"), "gpu_type": gt}, cfg, runs=True)
        if bad is not None:
            return None, bad
    gt = _first_set(gt, cfg.gpu_type)
    # backstop for the peek's stale-index window: refuse a known contradiction before compiling
    refusal = _arch_conflict(cfg, gt, built, pid, tid)
    if refusal is not None:
        return None, refusal
    dims_raw, dims, refusal = project_launch_dimensions(proj, override, plan, body)
    if refusal is not None:
        return None, refusal
    launch, refusal = _trace_launch(proj, override, plan, body, dims, row, function, pid, tid, gt)
    if refusal is not None:
        return None, refusal
    # args and input layered as project_run does, so the entry traces under the buffers it runs under
    buffers, refusal = project_launch_buffers(proj, override, plan, body, dims,
                                                project_h5_owner(cfg.data_dir, pid))
    if refusal is not None:
        return None, refusal
    dflt_all = proj.get("defaults") or {}
    trace_from = _relabel_from(
        {"args": "default", "input": "default"}, body, plan,
        {k for k in ("args", "input")
         if dflt_all.get(k) is not None or override.get(k) is not None})
    return _TraceLaunch(plan, plan_info, warp, coop, gt, arch, dims_raw, *launch, *buffers, trace_from), None


def _trace_finalizer(cfg: _OpConfig, launch: _TraceLaunch):
    """The runner's finalize hook -> ``(finalize, refusal box, pack notes)``: pack groups, tensor
    maps, [buffers] rows and the signature check bind as the run binds them."""
    box: dict = {}
    notes: list = []

    def finalize(spec, meta):
        plan = launch.plan
        s2, eff, ferr = run.finalize_trace_inputs(
            cfg, spec, meta, args=launch.args, inp=launch.inp,
            place=plan.get("place"), gpu_type=launch.gt,
            pack=plan.get("pack"), packs=plan.get("packs"), notes=notes,
            tmaps={k: plan[k] for k in ("tensor_maps", "buffers", "signature", "plan_id")
                   if plan.get(k) is not None}, inp_layers=_input_layers(*launch.layers),
            # one launch whose result is checked, as the serve's trace is
            in_place=True)
        if ferr is not None:
            box["r"] = ferr
            return None, None, ferr[1].get("error", "bad args/input")
        return s2, eff, None
    return finalize, box, notes


def _traceable_entry(cfg: _OpConfig, name: str, built: dict, function: str, pid: str, tid: str):
    """The built entry row a trace can instrument -> ``(row, None)`` or a refusal.

    An inline-SASS target is not refused here: the trace keeps only the traced kernel's body and
    refuses any __sass__ marker loop left in the text it compiles (trace_scan), so a kernel that
    reaches no block traces as written (``_op_project_trace`` names the way to trace one that
    does)."""
    row, why = _resolve_pindex_entry(built.get("entries") or [], function)
    if row is None:
        return None, (200, {"ok": False, "stage": "run", "error": why, "project": pid, "target": tid})
    if not (row.get("symbol") and row.get("file")):
        return None, (200, {"ok": False, "stage": "run", "project": pid, "target": tid, "error": (
            f"entry {function!r} is provisional (no built symbol — an uninstantiated template?); "
            "it cannot be traced" if not row.get("symbol") else
            f"entry {function!r} has no known defining file — cannot target-instrument it")})
    return row, None


def _trace_binding(cfg: _OpConfig, proj: dict, target: dict, name: str, symbol: str, built):
    """The trace's immutable artifact generation, source tree and work dir ->
    ``((artifact, version, tree, wdir), None)`` or a refusal. Under the build lock the held cubin
    must still be ``built`` (expect_version.Built), the build this request admitted, and the trace
    gets its own copy of the tree, so no later build can change what it traces under this
    request's revision."""
    adir, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return None, (200, {"ok": False, "stage": "persist", "error": dir_err})
    troot = _safe_dir_chain(adir, ("trace",))
    wdir = _safe_dir_chain(troot, (_sanitize_name(symbol)[:80],)) if troot else None
    if wdir is None:
        return None, (200, {"ok": False, "stage": "persist",
                            "error": "refusing trace workdir: symlink or not a directory"})
    from .expect_version import check_built_file
    with buildlock.build_lock(cfg.data_dir, name):
        cubin_path = patches._find_cubin(cfg, name)
        moved = check_built_file(built, cubin_path, name, 0)
        if moved is not None:
            return None, moved
        try:
            artifact_path = versions.artifact_path(cfg.data_dir, name)
            art_stat = _stat_key(artifact_path)    # before the read: proof key
            artifact = json.loads(items.read_payload(artifact_path))
            if artifact.get("schema") != "lineinfo-split/artifact@1":
                raise ValueError("current data artifact is not artifact@1")
            version = versions.snapshot_version(
                cfg.data_dir, artifact, artifact_file=name + ".json", label=name,
                cubin_path=cubin_path, reuse_proven=True, art_stat=art_stat)
        except Exception as exc:
            return None, (200, {"ok": False, "stage": "snapshot",
                                "error": "cannot bind the trace to an immutable artifact generation: "
                                         f"{type(exc).__name__}: {exc}"})
        tree = os.path.join(cfg.workdir, name, "tree")
        if not os.path.isdir(tree):
            from . import source_stamps
            with source_stamps.lock(cfg, name):         # a writer of the working tree
                _src, tree, _r, _m, merr = _materialize_files(
                    cfg, name, {"files": {p: f["content"] for p, f in proj["files"].items()},
                                "main": target["main"], "include_dirs": target_include_dirs(target)})
            if merr is not None:
                return None, merr
        # the build's own tree (its pre-pass and forced unroll rewrite sources in place, which the
        # trace scans), copied into a directory of this request's: two traces never share a copy
        tree_record.prune_copies(troot)
        own, why = tree_record.private_copy(tree, wdir)
        if why is not None:
            return None, (200, {"ok": False, "stage": "persist", "error": why})
        # the copy must be the tree the held build compiled, which a build that failed after
        # rewriting the tree is not
        why = tree_record.moved(cfg.workdir, name, own,
                                built.sha if built is not None else _file_sha(cubin_path))
        if why is not None:
            from .expect_version import tree_not_built
            shutil.rmtree(own, ignore_errors=True)
            return None, tree_not_built(name, why, built.revision if built is not None
                                        else revision_of(proj))
    return (artifact, version, own, wdir), None


def _file_sha(path: Optional[str]) -> Optional[str]:
    """The sha256 of the file at ``path``, or None without one."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except (OSError, TypeError):
        return None


def _tree_drift(cfg: _OpConfig, name: str, built: dict, doc: Optional[dict] = None,
                sha=tree_record.content_sha) -> Optional[str]:
    """Why the target's source tree is not the one its build compiled, or None. ``sha`` reads a
    file's digest: freshness passes tree_record.stat_sha, a run's admission the bytes."""
    cubin = built.get("cubin_sha256") or _file_sha(patches._find_cubin(cfg, name))
    why = tree_record.moved(cfg.workdir, name, os.path.join(cfg.workdir, name, "tree"), cubin, doc, sha)
    return None if why is None else f"its source tree is not known to be the build's ({why})"


def _store_sha(cfg: _OpConfig, name: str) -> Optional[str]:
    """The sha256 of the target's inline-SASS store as it is now, or None without one."""
    from .inline_sass_build import inline_sass_manifest_path
    return _file_sha(inline_sass_manifest_path(cfg.workdir, name))


def _trace_failure(t, finalize_refusal, pack_note: dict, trace_from: dict, runner: str):
    """The reply for a trace that did not complete, or None."""
    if t is None:
        return 200, {"ok": False, "stage": "driver",
                     "error": "could not build a launch driver (kernel parameters not recognized)"}
    if t.get("error") == "unsupported":
        # the resolvers' own refusal first, so a bad request stays a 400 as on the run path
        return finalize_refusal or (200, {
            "ok": False, "stage": "unsupported",
            "error": t.get("reason", "request outside the trace adapter's support"),
            **({"code": t["code"]} if t.get("code") else {}),
            # one_block_per_sm_broken: which block ran on which SM
            **({"sms": t["sms"]} if t.get("sms") is not None else {}),
            **pack_note})          # a dropped group is why a buffer cap can refuse
    if t.get("error") == "mcp":
        # "launch" is the effective launch dispatched, as /api/trace reports it
        return 200, {"ok": False, "stage": t.get("stage", "mcp"),
                     "error": t.get("reason") or "MCP execution failed",
                     "runner": runner, "launch_from": trace_from,
                     **{k: t[k] for k in ("hint", "gpu", "launch") if t.get(k) is not None}}
    if "error" in t:
        # the runner's own stage when it names one (a too-big table is "capability", before any
        # launch), with its code and hint, as /api/trace answers
        return 200, {"ok": False, "stage": t.get("stage") or t["error"],
                     "error": t.get("reason") or f"the trace stopped at its {t['error']!r} stage",
                     **{key: t[key] for key in ("code", "hint") if t.get(key)},
                     "stderr": _clip_stderr(t.get("stderr", ""))}
    return None


def _named_target(proj: dict, function, tid_hint):
    """The target an entry spelling names -> ``(target, function, None)`` or ``(None, None, refusal)``."""
    if not isinstance(function, str) or not function:
        return None, None, _req400("missing 'function' (an entry name, 'target::name', or exact symbol)")
    tid_hint, function = _split_fid(proj, function, tid_hint)
    target, err = _target_of(proj, tid_hint)
    return target, function, err


def _trace_knobs(body: dict):
    """The trace-only request keys -> ``((timeout, device_iter_cap, warp, warps), None)`` or a refusal.

    Judged before the build gate: a malformed knob never costs a build.
    """
    try:
        timeout = float(body.get("timeout", 5.0))
    except (TypeError, ValueError):
        return None, _req400("bad 'timeout'")
    if not math.isfinite(timeout):
        return None, _req400("bad 'timeout': must be a finite number")
    dic = body.get("device_iter_cap", 25)
    dic = None if dic in (0, None) else dic
    if dic is not None and (isinstance(dic, bool) or not isinstance(dic, int) or not 1 <= dic <= (1 << 20)):
        return None, _req400("'device_iter_cap' must be an int 1..1048576, or 0 "
                             "to disable the device-side first-K cap")
    # 0 = first warp only, complete by construction; -1 = all warps
    warp = _first_set(body.get("warp"), 0)
    if isinstance(warp, bool) or not isinstance(warp, int) or warp < -1:
        return None, _req400("'warp' must be an int >= -1 (default 0 = first warp; -1 = all warps)")
    # a set of warps, as /api/trace takes it (warp_select.py)
    try:
        warps = warp_select.parse(body.get("warps"))
    except warp_select.WarpSelectError as e:
        return None, _req400(str(e))
    if warps is not None and body.get("warp") is not None:
        return None, _req400("give 'warp' (one global warp index, or -1 for all) or 'warps' (a set: "
                             f"{warp_select.EXAMPLE}), not both")
    return (min(max(timeout, 0.1), _MAX_TRACE_TIMEOUT), dic, warp, warps), None


def _trace_launch(proj: dict, override: dict, plan: dict, body: dict, dims: dict, row: dict,
                  function: str, pid: str, tid: str, gpu_type: Optional[str]):
    """The traced launch, layered as project_run layers it -> ``((grid, block, smem, kernel name),
    None)`` or a refusal; a grid or block no layer sets traces the built-in default."""
    dflt = (proj.get("defaults") or {}).get("launch") or {}
    launch, refusal = project_launch_geometry(dflt, override, plan, body, dims)
    if refusal is not None:
        return None, refusal
    grid, why = run.literal_grid_value(launch.get("grid"), gpu_type)
    if why is not None:
        return None, _req400(why)
    try:
        grid = _dim(grid, (1, 1, 1))
        block = _dim(launch.get("block"), (32, 1, 1))
    except (ValueError, TypeError) as e:
        return None, _req400(f"bad launch: {e}")
    why = _check_launch_bounds(grid, block)
    if why is not None:
        return None, _req400(why)
    smem = launch.get("shmem", 0)
    why = sasspatch.shmem_over_cap(smem)
    if why is not None:
        return None, _req400(why)
    # said first in the reply
    run.note_default_launch(run.default_launch_block(
        f"{pid}/{tid}", body.get("function"), {}, launch, grid, block, smem, has_plan=bool(plan),
        layers="the request, the target's launch override and plan, and the project's defaults"))
    src_name = (row.get("qualified_name") or "").split("::")[-1] or row["symbol"]
    # An extern __shared__ kernel launched with 0 bytes faults in its first shared write, which the
    # boundary can only call an illegal address: refuse first, naming the layer the zero came from.
    dfile = (proj.get("files") or {}).get(row["file"]) or {}
    from .inline_sass_build import built_text      # what the build compiles: its pre-pass's text
    if not smem and run.declares_extern_shared(run.kernel_region_text(
            built_text(str(dfile.get("content") or ""), row["file"]), src_name)):
        layers = (("this request sent 'shmem': 0", body), ("the entry's launch plan sets 'shmem' = 0", plan),
                  ("the entry's launch override sets 'shmem' = 0", override.get("launch") or {}),
                  ("the project's launch defaults set 'shmem' = 0", dflt))
        zero_from = next((w for w, lay in layers if lay.get("shmem") is not None), "no layer sets 'shmem'")
        return None, (200, {"ok": False, "stage": "request", "project": pid,
                            "target": tid,
                            "error": f"entry {function!r} declares 'extern __shared__' (dynamic shared "
                                     f"memory) but its launch carries shmem=0 ({zero_from}) — the "
                                     "launch would fault on the first shared write. Set 'shmem' "
                                     "(bytes, or a dim expression) in the request, the entry's plan, "
                                     "or the project's launch defaults, sized for this launch's dims",
                            "kernels_needing_smem": [src_name]})
    return (grid, block, smem, src_name), None


def _plan_names(built: dict, function: str) -> list:
    """The names a plan may be stored under: the entry's symbol first, then the spelling asked."""
    row, _why = _resolve_pindex_entry(built.get("entries") or [], function)
    sym = (row or {}).get("symbol")
    return [sym, function] if sym and sym != function else [function]


_UNREAD = object()
# text hash -> the GPU its TOML pins: the listing peeks every entry's plan on each refresh, and a
# plan nobody evaluates would be parsed again each time
_TEXT_GPU: "collections.OrderedDict[str, object]" = collections.OrderedDict()
_TEXT_GPU_MAX = 1024
_TEXT_GPU_LOCK = forksafe.fresh(threading.Lock())


def _toml_text_gpu(loc: dict):
    """The GPU a TOML plan's own text pins (``gpu``, else ``gpu_type``, as plan_launch reads them),
    or None when it pins none, while its evaluation is missing or older than the text; ``_UNREAD``
    when the text does not answer: the evaluation is fresh, or the plan is python (its init()
    decides), or it does not parse. A plan edited while its target needed a build has no
    evaluation, and the text still names its GPU."""
    src, doc, infile = loc.get("src"), loc.get("doc"), loc.get("infile")
    if loc.get("fmt") != "toml" or not (isinstance(src, str) or infile):
        return _UNREAD
    src = src or ""
    key = plan_text_hash(src, plan_infile_layer.infile_text(infile))
    if isinstance(doc, dict) and doc.get("hash") == key:
        return _UNREAD
    with _TEXT_GPU_LOCK:
        if key in _TEXT_GPU:
            _TEXT_GPU.move_to_end(key)
            return _TEXT_GPU[key]
    try:
        import tomllib
        state = tomllib.loads(src)
        if infile:
            # the explicit plan merges over the kernel's in-file #plan block (docs/PLAN_DEFINES.md §3)
            state = merge_plan_states(load_infile_state(infile), state)
    except Exception:
        state = None
    gt = state.get("gpu", state.get("gpu_type")) if isinstance(state, dict) else _UNREAD
    out = gt if gt is _UNREAD or (isinstance(gt, str) and gt.strip()) else None
    with _TEXT_GPU_LOCK:
        _TEXT_GPU[key] = out
        while len(_TEXT_GPU) > _TEXT_GPU_MAX:
            _TEXT_GPU.popitem(last=False)
    return out


def _plan_gpu_type_peek(cfg: _OpConfig, pid: str, tid: str, name: str,
                        function: str, built: dict, body: dict):
    """Best-effort read of the plan's gpu_type before the build gate, so the gate enforces the run's arch.

    The request's own gpu_type still outranks it and ``plan: false`` reads nothing; a stale index can
    only miss toward the old behavior, which ``_arch_conflict`` backstops. A TOML plan whose
    evaluation is missing or older than its text answers from the text (_toml_text_gpu).
    """
    if body.get("gpu_type") is not None or body.get("plan", True) is False:
        return None
    try:
        ref, _err = _plan_ref_of(body, pid, tid)
        if not isinstance(ref, dict):
            return None
        for fn in _plan_names(built, function):
            loc, _why = plan_lookup.locate(cfg, name, fn, ref)
            gt = _toml_text_gpu(loc) if isinstance(loc, dict) else _UNREAD
            if gt is not _UNREAD:
                return gt
            # the resolved plan locate just read, which is the one load_resolved finds first, so the
            # listing's peek of every entry reads the plan's directory and file once
            if isinstance(loc, dict) and isinstance(loc.get("doc"), dict) and loc.get("doc_why") is None:
                resolved, pdir, refusal = loc["doc"], loc["pdir"], None
            else:
                resolved, pdir, refusal = plan_lookup.load_resolved(cfg, name, fn, ref)
            if refusal is None and resolved is not None:
                gt = plan_wire.wire_from_resolved(resolved, pdir).get("gpu_type")
                return gt if isinstance(gt, str) and gt else None
    except Exception:               # advisory: the run path re-reads
        return None
    return None


def _other_mode(cfg: _OpConfig, name: str, built: dict, asked: Optional[str]) -> Optional[str]:
    """Why target artifact ``name`` builds again for the verify mode ``asked``, or None: its last
    build (the project index's version) has another mode, or its record does not say which. A build
    that already has the asked mode stays as it is; "manual" asks for the proof, as "full" does, and
    a proof scoped to some kernels (look_measure.stored_verify "scoped") left the others unproven."""
    if asked is None:
        return None
    from .look_measure import stored_verify
    want = asked if asked in NO_PROOF_MODES else "full"
    have = stored_verify(cfg.data_dir, built.get("version_id"), name)
    if have == want:
        return None
    last = {"off": 'verbatim (verify "off")', "quick": 'a quick split (verify "quick")', "full": "the proven split",
            "scoped": "a split proven for only some of its kernels"}.get(have, "of an unrecorded mode")
    return f"'verify' asks for {asked!r}, and its last build was {last}"


def _needs_build(cfg: _OpConfig, name: str, built: dict, rev: str,
                 want_arch: Optional[str] = None,
                 want_flags: Optional[list] = None,
                 want_unroll="__unset__") -> Optional[str]:
    """Why this target must rebuild before executing, or None.

    Arch, nvcc flags and the unroll mode are not in the revision (it hashes authored content only),
    so each is checked here; without that, a request at another arch shipped a cubin its GPU cannot
    load. The cubin must also still hash to the index's record, or a direct recompile under the
    same name would cross-bind.
    """
    cp = patches._find_cubin(cfg, name)
    if cp is None:
        return "no built cubin"
    if not built:
        return "no project-index record"
    if not versions.has_artifact(cfg.data_dir, name):
        return "built artifact json missing"
    if built.get("built_revision") != rev:
        return f"built at revision {built.get('built_revision')}, project is now {rev}"
    wa = canon_arch(want_arch)             # None for anything not an sm_ name:
    ba = canon_arch(_built_arch(cfg, built))   # an unknown spelling never forces a rebuild
    if wa and ba and wa != ba:
        return f"built for arch {ba}, this request wants {wa}"
    # rows stamped before this check carry no 'nvcc_flags' and are grandfathered; a null stamp is a
    # plain compile from before the fast-math default and compares as []
    got_flags = list(built.get("nvcc_flags") or [])
    if want_flags is not None and "nvcc_flags" in built and got_flags != list(want_flags):
        return f"built with nvcc flags {got_flags}, the effective flags are now {list(want_flags)}"
    # "__unset__": the caller could not resolve it; a null stamp means no transform
    got_u = built.get("unroll_mode") or None
    if want_unroll != "__unset__" and "unroll_mode" in built and got_u != (want_unroll or None):
        return (f"built with unroll mode {got_u or 'default'}, the "
                f"record now says {want_unroll or 'default'}")
    if want_unroll != "__unset__" and "unroll_mode" not in built and want_unroll:
        # a pre-stamp row may or may not have applied it: one rebuild (usually a memo hit) stamps
        # the truth
        return (f"built before the unroll stamp existed and the record wants unroll mode "
                f"{want_unroll} — rebuilding to stamp the truth")
    want = built.get("cubin_sha256")
    if want:
        try:
            got = hashlib.sha256(open(cp, "rb").read()).hexdigest()
        except OSError as e:
            return f"cubin unreadable: {e}"
        if got != want:
            return (f"on-disk cubin drifted from the project index ({got[:12]} != {want[:12]}) — "
                    "rebuilt from the authored sources")
    # rows stamped before the store was are grandfathered, and None is a build with no blocks
    want_store = built.get("inline_sass_store_sha256")
    if isinstance(want_store, str) and _store_sha(cfg, name) != want_store:
        return ("the inline-SASS store drifted from the project index (another build of other "
                "__sass__ blocks keeps the same marker cubin) — rebuilt from the authored sources")
    return None


def _plan_precheck(cfg: _OpConfig, pid: str, tid: str, name: str, function: str, built: dict, body: dict):
    """The plan refusal a project op can give BEFORE its build gate, or None.

    Evaluating needs the kernel's signature, so an evaluable plan is evaluated after the build in
    :func:`_plan_layer`; only a plan this request can never evaluate refuses here. Best-effort: a
    stale index can only miss toward the later check.
    """
    ref, _err = _plan_ref_of(body, pid, tid)
    if ref is False or ref is None:
        return None
    for fn in _plan_names(built, function):
        try:
            resolved, _d, refusal, info = plan_lookup.plan_for_launch(cfg, name, fn, ref, evaluate=False)
        except Exception:
            return None                # advisory: _plan_layer re-reads
        if refusal is not None:
            return refusal
        if resolved is not None or info is not None:
            return _dims_needs_plan(body, resolved or {}, pid, tid) if body.get("dims") is not None \
                else None
    why = _named_plan_missing(body, ref, function)
    return None if why is None else (why[0], {**why[1], "project": pid, "target": tid})


def _plan_layer(cfg: _OpConfig, pid: str, tid: str, name: str, function: str, body: dict):
    """The project subject's PLAN layer -> ``(wire, plan_info, None)`` or ``(None, None, refusal)``.

    ``wire`` is ``{}`` for no plan and ``plan_info`` holds the ``plan_*`` reply keys. A missing or
    stale evaluation is evaluated in place first (never on a dry run), and a plan that cannot be
    evaluated refuses: a project op never runs a stand-in launch. A request ``dims`` over the plan
    layer refuses too.
    """
    ref, err = _plan_ref_of(body, pid, tid)
    if err is not None:
        return None, None, err
    if ref is False:
        return {}, {}, None
    subject: dict = {}
    resolved, pdir, refusal, info = plan_lookup.plan_for_launch(
        cfg, name, function, ref, evaluate=body.get("dry_run") is not True,
        subject_out=subject)
    if refusal is not None:
        return None, None, plan_names.after_build(refusal)
    from .run.resolve import plan_defines_refusal
    why = plan_defines_refusal(cfg, name, resolved, phase_a=bool(body.get("phase_a")), function=function)
    if why is not None:
        return None, None, (why[0], {**why[1], "project": pid, "target": tid})
    if resolved is None and not info:
        why = _named_plan_missing(body, ref, function)
        if why is not None:
            return None, None, (why[0], {**why[1], "project": pid, "target": tid})
    wire = (plan_wire.wire_from_resolved(resolved, pdir, plan_names.ref_plan_name(ref), subject or None)
            if resolved is not None else {})
    plan_info = {"plan_" + k: [info[k]] for k in run.PLAN_INFO_KEYS if info and info.get(k)}
    if (wire or plan_info.get("plan_pending")) and body.get("dims") is not None:
        return None, None, _dims_needs_plan(body, wire, pid, tid)
    return wire, plan_info, None


def run_gpu_type(cfg: _OpConfig, pid: str, tid: str, proj: dict, name: str, function, built: dict,
                 body: dict) -> Optional[str]:
    """The GPU a project Run of ``function`` names: the request's, then the target's plan, then the project's
   . None leaves it to the install's default GPU. Admission holds the target to it, and a build whose Run
    follows boots it (:func:`follows_run_layers`)."""
    return _first_set(body.get("gpu_type"), _plan_gpu_type_peek(cfg, pid, tid, name, function, built, body),
                      proj.get("gpu_type"))


def follows_run_layers(cfg: _OpConfig, pid: str, tid: str, name: str,
                       run: dict) -> Tuple[Optional[str], Optional[dict]]:
    """``(gpu_type, plan wire)`` of the project Run ``run`` (``{function, gpu_type?, plan?}``) that follows a
    build of target ``tid``, read as project_run reads them but without evaluating a plan: the GPU by
    :func:`run_gpu_type` (None: the install's default), and the plan layer's launch keys (``{}`` with no plan).
    ``(None, None)`` when that leaves the Run's GPU unknown here (serve/run_preboot.py): no function, which
    project_run refuses and which names no plan, a project or plan that cannot be read so, or a plan still
    to be evaluated."""
    function = run.get("function")
    if not isinstance(function, str) or not function:
        return None, None
    proj, err = _load_project2(cfg, pid, migrate=False)
    if err is not None or not isinstance(proj, dict):
        return None, None
    wire, info, refusal = _plan_layer(cfg, pid, tid, name, function, dict(run, dry_run=True))
    if refusal is not None or (info or {}).get("plan_pending"):
        return None, None
    built = _load_pindex(cfg, pid)["targets"].get(tid) or {}
    return run_gpu_type(cfg, pid, tid, proj, name, function, built, run), wire


def admit_project_target(cfg, pid, proj, target, name, revision, function, body, *,
                         dry_run=False, build_stage=None, arch_gate=True, tree_checked=False):
    """Hold the target generation admitted by its GPU, flags and plan gates. ``arch_gate`` False
    holds it to no GPU's arch, for reads of its signature, which no GPU changes. ``tree_checked``
    also rebuilds a target whose source tree is not the one its build compiled, for a trace, which
    compiles that tree."""
    tid = target["id"]
    built = _load_pindex(cfg, pid)["targets"].get(tid) or {}
    gpu_type = arch = None
    if arch_gate:
        gpu_type = run_gpu_type(cfg, pid, tid, proj, name, function, built, body)
        # request, then the target's plan, then the project, then the install's default GPU; never
        # the arch the target last built for
        arch, refusal = _validated_arch({"arch": body.get("arch"), "gpu_type": gpu_type}, cfg, runs=True)
        if refusal is not None:
            return None, refusal
    try:
        flags = _effective_nvcc_flags(cfg, name)
        unroll = _effective_unroll(cfg, name)
    except ValueError as e:
        return None, (500, {"ok": False, "stage": "launch-spec-store",
                            "error": f"{e} — delete the file or POST /api/launch_spec {{'clear': true}}"})
    refusal = _plan_precheck(cfg, pid, tid, name, function, built, body)
    if refusal is not None:
        return None, refusal
    reason = _needs_build(cfg, name, built, revision, arch, flags, unroll)
    if reason is None and tree_checked:
        reason = _tree_drift(cfg, name, built)
    auto_built = reason is not None
    if auto_built and dry_run:
        return None, (200, {"ok": False, "stage": "preview",
                            "code": "needs_build", "project": pid,
                            "target": tid, "preview": True,
                            "error": f"target {tid!r} needs a build ({reason}) — a dry run compiles "
                                     "nothing; press build (or run) and the preview will answer"})
    if auto_built and built.get("built_revision"):
        return None, (409, {"ok": False, "stage": "request", "code": "stale_build",
                           "project": pid, "target": tid,
                           "error": "This build is out of date. Rebuild it before measuring."})
    if auto_built:
        request = (dict(body, gpu_type=gpu_type)
                   if gpu_type is not None and body.get("gpu_type") is None else body)
        code, result = _build_target(cfg, pid, proj, target, request)
        if not result.get("ok"):
            return None, (code, {**result,
                                 **({"stage": result.get("stage", build_stage)}
                                    if build_stage is not None else {}),
                                 "auto_built": True, "build_reason": reason})
        built = _load_pindex(cfg, pid)["targets"].get(tid) or {}
        # another client's build can land between this build and the index read, and the row
        # then names its revision or its cubin, not this build's
        own = result.get("cubin_sha256")
        own_store = result.get("inline_sass_store_sha256")
        if built.get("built_revision") != revision or (own and built.get("cubin_sha256") != own):
            from .expect_version import built_in_between
            return None, built_in_between(
                name, revision, own, built.get("cubin_sha256"),
                f"{name}'s project index no longer names the revision {revision} build this "
                "request made")
    if not built.get("cubin_sha256"):
        # a row that records no cubin sha: hold the request to the cubin admitted now
        cubin = patches._find_cubin(cfg, name)
        if cubin:
            with contextlib.suppress(OSError), open(cubin, "rb") as f:
                built = dict(built, cubin_sha256=hashlib.sha256(f.read()).hexdigest())
    # the inline-SASS store of the admitted build, which an apply it runs must have read: the
    # row's stamp, which _needs_build held the live store to; a row stamped before the store was
    # takes the store present now
    if "inline_sass_store_sha256" not in built:
        store = (own_store if auto_built else None) or _store_sha(cfg, name)
        if store:
            built = dict(built, inline_sass_store_sha256=store)
    return {"built": built, "arch": arch, "gpu_type": gpu_type,
            "flags": flags, "auto_built": auto_built}, None


def _program_step(cfg: _OpConfig, pid: str, body: dict, *, migrate=True):
    """One program step names its kernel -> ``(body, step, None)``; the target (and a missing
    function) comes from the step, and a ``target`` that disagrees is refused by name. ``migrate``
    False only reads the project document."""
    if not (isinstance(body.get("plan"), dict) and "program" in body["plan"]):
        return body, None, None
    ref, step, bad = program_ops.resolve_step_ref(cfg, pid, body["plan"], migrate=migrate)
    if bad is not None:
        return None, None, bad
    body = dict(body, plan=ref)
    st = step["doc"]["steps"][step["i"]]
    if body.get("target") is not None and body["target"] != st["tid"]:
        # the dispatcher locked the named target's lane: another target's kernel would escape it
        return None, None, _req400(f"'target' is {body['target']!r}, but step {step['i']} of program "
                                   f"{step['name']!r} runs {st['kernel']}: drop 'target', the step names it")
    if body.get("function") is None:
        body["function"] = st["kernel"]
    return body, step, None


def _launch_target(cfg: _OpConfig, pid: str, proj: dict, body: dict, *, migrate=True):
    """The target a run is about -> ``(body, step, target, function, None)``, or a refusal last and None before it:
    a program step's own (:func:`_program_step`, which also fills a missing function into ``body``),
    else the one its ``function`` and ``target`` name (:func:`_named_target`). A function in another
    target than its step's is refused. ``migrate`` False only reads the project document, for the
    tool scope, which must write nothing (:func:`one_target_artifact`)."""
    body, step, err = _program_step(cfg, pid, body, migrate=migrate)
    if err is not None:
        return None, None, None, None, err
    st = step["doc"]["steps"][step["i"]] if step is not None else None
    target, function, err = _named_target(proj, body.get("function"),
                                          _first_set(body.get("target"), (st or {}).get("tid")))
    if err is not None:
        return None, None, None, None, err
    if step is not None and target["id"] != st["tid"]:
        return None, None, None, None, _req400(
            f"'function' {body['function']!r} is in target {target['id']!r}, "
            f"but step {step['i']} of program {step['name']!r} runs "
            f"{st['kernel']}: drop 'function', the step names it")
    return body, step, target, function, None


def prepare_project_launch(cfg: _OpConfig, body: dict, *, arch_gate=True):
    """Select a fresh project target and resolve its launch layers. ``arch_gate`` False reads
    them for a build of any arch (admit_project_target), still naming the GPU they resolve for."""
    pid = body.get("id")
    proj, err = _load_project2(cfg, pid)
    if err is not None:
        return None, err
    body, step, target, function, err = _launch_target(cfg, pid, proj, body)
    if err is not None:
        return None, err
    st = step["doc"]["steps"][step["i"]] if step is not None else None
    tid = target["id"]
    name = artifact_name(pid, tid)
    rev = revision_of(proj)
    admitted, refusal = admit_project_target(
        cfg, pid, proj, target, name, rev, function, body,
        dry_run=body.get("dry_run"), build_stage="build", arch_gate=arch_gate)
    if refusal is not None:
        return None, refusal
    built = admitted["built"]
    # Resolve the entry row first, so overrides keyed by qualified name apply however the caller
    # addressed the entry; an unresolved entry must not reach the runner under its raw spelling.
    row, why = _resolve_pindex_entry(built.get("entries") or [], function)
    if row is None:
        return None, (200, {"ok": False, "stage": "run", "error": why, "project": pid, "target": tid})
    if step is not None:
        srow, _why = _resolve_pindex_entry(built.get("entries") or [], st["function"])
        if srow is None or srow.get("symbol") != row.get("symbol"):
            return None, _req400(f"'function' {body['function']!r} is not the kernel "
                                 f"step {step['i']} of program {step['name']!r} runs "
                                 f"({st['kernel']}): drop 'function', the step names it")
    qualified = row.get("qualified_name") or (function if not function.startswith("_Z") else None)
    function = row.get("symbol") or function
    # dims: project ⊕ entry override ⊕ plan ⊕ request; the plan outranks the document's layers
    override = _entry_override(proj, tid, function, qualified)
    dflt_all = proj.get("defaults") or {}
    # op_sassrun reads the plan fresh, so the reply's evaluation note comes from here
    plan, plan_info, refusal = _plan_layer(cfg, pid, tid, name, function, body)
    if refusal is not None:
        return None, refusal
    dims_raw, dims, refusal = project_launch_dimensions(proj, override, plan, body)
    if refusal is not None:
        return None, refusal
    launch, refusal = project_launch_geometry(dflt_all.get("launch"), override, plan, body, dims)
    if refusal is not None:
        return None, refusal
    # the run op reads the same plan for expected/readback/bench
    plan_ref, _err = _plan_ref_of(body, pid, tid)
    run_body = {"name": name, "function": function, "stored_launch": False, "plan": plan_ref}
    if isinstance(plan_ref, dict) and plan_ref.get("shape"):
        run_body["plan"] = {k: v for k, v in plan_ref.items() if k != "shape"}
        run_body["shape"] = plan_ref["shape"]
    project_keys = {k for lay in (dflt_all.get("launch"), override.get("launch"))
                    if isinstance(lay, dict) for k in lay if lay.get(k) is not None}
    if proj.get("dims") or override.get("dims"):
        project_keys.add("dims")
    if dflt_all.get("args") or override.get("args"):
        project_keys.add("args")
    if override.get("input") is not None or dflt_all.get("input") is not None:
        project_keys.add("input")
    if proj.get("gpu_type") is not None:
        project_keys.add("gpu_type")
    run_body.update(launch)
    if dims_raw:
        run_body["dims"] = dims_raw
    buffers, refusal = project_launch_buffers(proj, override, plan, body, dims,
                                                project_h5_owner(cfg.data_dir, pid))
    if refusal is not None:
        return None, refusal
    cooked, inp, layers = buffers
    run_body.update((k, v) for k, v in (("args", cooked), ("input", inp)) if v is not None)
    # the rank the gate used, so the run goes to the GPU it built for
    gt = _first_set(body.get("gpu_type"), plan.get("gpu_type"), proj.get("gpu_type"))
    if gt is not None:
        if arch_gate:
            refusal = _arch_conflict(cfg, gt, built, pid, tid)
            if refusal is not None:
                return None, refusal
        # a read for any build (arch_gate False) still names it: a symbolic grid resolves per GPU
        run_body["gpu_type"] = gt
    run_body.update({k: body[k] for k in (
        "timeout", "patch_id", "compare", "dry_run", "bench", "ref", "numscope", "remember",
        "readback", "readback_elements", "readback_storage", "session", "capture", "cooperative",
        "phased_timing", "download_files")
        if body.get(k) is not None})
    return {"project": pid, "target": tid, "name": name, "revision": rev,
            "function": function, "row": row, "built": built,
            "body": run_body, "plan": plan, "plan_info": plan_info,
            "project_keys": project_keys, "auto_built": admitted["auto_built"],
            "input_layers": _input_layers(*layers),
            "step": step, "request": body}, None


def project_plan_facts(cfg, project, target, function):
    """Read project launch facts directly, with no build or plan evaluation. They come from the
    target's signature, so a build for any GPU serves (as the artifact path's plan_launch_facts
    reads them): held to the project's gpu_type, a plan pinning another GPU could not be evaluated
    against the build its own Run made."""
    fields, err = prepare_project_launch(cfg, {
        "id": project, "target": target, "function": function,
        "dry_run": True, "plan": False}, arch_gate=False)
    if err is not None:
        return None, err
    facts, err = run.plan_launch_facts(cfg, fields["name"], fields["function"],
                                       body=fields["body"],
                                       context=project_launch_context(fields, cfg))
    if err is not None:
        return None, (err[0], project_launch_reply(fields, err[1]))
    facts["launch_from"] = _relabel_from(facts["launch_from"], fields["request"],
                                         fields["plan"], fields["project_keys"])
    return facts, None


# why a program's run says it ignored the Timing tab's phased-timing choice
PROGRAM_PHASED_NOTE = ("phased_timing is ignored: a program's launch chain is timed unphased "
                       "(phased timing times one kernel's launches back to back)")


def _program_run(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A program's run, which stays unphased: a ``phased_timing`` choice is checked, left out,
    and, on a timed run that it would have phased, named in the reply's ``bench_note``."""
    from .phased_timing_bench import PHASED_TIMING_KEY, choice_refusal
    if PHASED_TIMING_KEY not in body:
        return program_ops.op_program_run(cfg, body)
    bad = choice_refusal(body)
    if bad is not None:
        return bad
    choice = body[PHASED_TIMING_KEY]
    code, payload = program_ops.op_program_run(
        cfg, {k: v for k, v in body.items() if k != PHASED_TIMING_KEY})
    if (isinstance(payload, dict) and payload.get("ok") and body.get("bench")
            and choice not in (None, "off")):
        payload["bench_note"] = PROGRAM_PHASED_NOTE
    return code, payload


def project_run(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Run one kernel of a project target through the KernelBox boundary with the project's launch plan."""
    if body.get("program") is not None:
        return _program_run(cfg, body)
    fields, err = prepare_project_launch(cfg, body)
    if err is not None:
        return err
    code, payload = run.run_launch(cfg, fields["body"], context=project_launch_context(fields, cfg))
    payload = project_launch_reply(fields, payload)
    step = fields["step"]
    if step is not None and payload.get("ok"):
        note = program_ops.step_inputs_note(cfg, fields["project"], step)
        if note:
            # next to the verdict: a time or an output read without it misleads
            lead = {k: payload.pop(k) for k in ("ok", "stage", "brief") if k in payload}
            payload = {**lead, "inputs_note": note, **payload}
    return code, payload
