"""What an accepted inline-SASS engine result becomes: an activated patch.

`apply_patch` runs the phases in order: fork the run and the parallel verdict beside the persist,
join or defer the report-only mode diff, persist the patched cubin, refuse a base that moved,
record the immutable history node, freeze the version, and verify. Verification runs inline, or
on `_DeferredTail` after the reply. An inline-verified apply settles its mode diff after the reply
too, on `_start_mode_diff_tail`. The tail records the check's outcome for the bytes
(verifications.record), which the gate reads, and writes it to its sidecar and to the patch record.
Any refusal after the fork marks a dispatched run invalidated, never drops it.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

from .. import items, stages, toolbox, verifications, versions
from ..stamps import utc_stamp
from ..sasspatch import sha256_bytes
from .. import inline_sass_bg
from . import background_work, cubin_ref, edit, latency_ops, run, textedit
from .edit_base import INLINE_SASS_KIND
from .run.prepare import GuardedLaunch
from .patches import (_history_payload, _locked_patches_update, _record_prebuilt_patch,
                      _sha256_file)
from .validate import _OpConfig, _atomic_output, _ms, _sanitize_name, _symbol_part

Reply = Tuple[int, dict]

INLINE_SASS_SUBDIR = "inlinesass"

# How long the reply waits for the run it dispatched beside the persist.
_RUN_JOIN_S = 150.0

# A tail's record write gets one retry after a short pause, which outlasts a passing lock or store
# error. A version note that raised after the record's replace landed is published again by the
# retry. A rebuild's reset saves an empty history and publishes no note, so a note the store
# swallowed as busy is not healed there.
_RECORD_TRIES = 2
_RECORD_RETRY_S = 0.05


@dataclass(frozen=True)
class BaseSnapshot:
    path: str            # the artifact's live base cubin
    snap: str            # this op's private copy, which the engine read
    sha256: str
    generation: int      # the compile generation the copy belongs to


@dataclass
class ApplyInputs:
    """Everything the engine phase decided about one accepted result."""
    cfg: _OpConfig
    req: Any                    # inline_sass_ops.InlineSassRequest
    mode: str
    base: BaseSnapshot
    store: Any                  # inline_sass_ops.StampedStore
    res: Any                    # the engine's InlineSassResult (docs/INLINE_SASS_CONTRACT.md §9)
    unverified: Optional[dict]
    verdict: Optional[dict]
    common: dict                # the keys every reply carries, in wire order
    bind: dict                  # bind_report(): the dry run's product, the apply's and the record's
    is_dir: str
    op_dir: Any                 # inline_sass_ops._OpDir: handed to the deferred tail
    ledger: Any                 # inline_sass_ops._Ledger
    t0: float
    # {symbol: {NAME: value}} of the [sass_defines] the bind read: the history entry keeps them, so they
    # describe exactly this patch's bytes (docs/PLAN_DEFINES.md §4)
    sass_bound: dict = field(default_factory=dict)
    # the engine settings the history entry keeps beyond mode, function and sched, so a sweep's variant of the
    # patch patches with them again (inline_sass_ops.EngineSettings.entry: none at the engine's defaults)
    settings: dict = field(default_factory=dict)


def bind_report(res, blocks: int, mode: str, sb_scope: str,
                source: Optional[dict] = None) -> dict:
    """What the engine bound, in wire order: blocks, instances, sched, regcount and any warnings.
    ``source`` (``Sched.report`` of the op's level) fills in what ran when the engine's own report
    lacks it; the engine's, which knows a block's sched(...), wins."""
    sched = dict(getattr(res, "sched", None) or {})
    sched.setdefault("mode", mode)
    sched.setdefault("sb_scope", sb_scope)
    if source and "preset" not in sched:
        sched.update(source)
    warnings = list(getattr(res, "warnings", []) or [])
    return {"blocks": blocks, "instances": list(getattr(res, "instances", []) or []), "sched": sched,
            "regcount": dict(getattr(res, "regcount", None) or {}),
            **({"warnings": warnings} if warnings else {})}


def apply_patch(a: ApplyInputs) -> Reply:
    patched = getattr(a.res, "cubin_b", None)
    if not isinstance(patched, (bytes, bytearray)) or not patched:
        return 200, {"ok": False, "stage": "engine", "name": a.req.name,
                     "error": "the engine reported ok but returned no patched cubin bytes "
                              "(cubin_b) — refusing to persist a result that is not there",
                     **a.common, "elapsed_ms": _ms(a.t0)}
    patched = bytes(patched)
    cubin_sha = sha256_bytes(patched)
    # "pending" without the verify callback is engine drift: unverifiable bytes never activate
    status = dict(getattr(a.res, "verification", None) or {}).get("status")
    deferred = status == "pending" and callable(getattr(a.res, "verify_cb", None))
    if status == "pending" and not deferred:
        if "schedule_verdict" in a.common:      # no check will run: never "still running"
            a.common["schedule_verdict"] = settled_verdict(
                a.res, a.req.name, False, "the engine returned no verify callback")
        return 200, {"ok": False, "stage": "engine", "name": a.req.name,
                     "error": "the engine reported pending verification but returned no verify "
                              "callback — refusing to activate bytes that can never be verified",
                     **a.common, "elapsed_ms": _ms(a.t0)}

    # The fork: the bytes are final and every construction gate ran. The run dispatches now while
    # this thread persists. With verify_now the deferred verdict starts here too, beside the run
    # (proof-before-dispatch once cost the run ~500 ms); the tail reuses it, since the redump
    # destination is one-shot.
    fork = _Fork(a.cfg, a.req.name, a.req.function, patched, a.base.sha256, a.res, a.unverified, a.t0,
                 sass_bound=a.sass_bound)
    if deferred and a.req.verify_now:
        fork.start_verdict()
    if a.req.run is not None:
        fork.start_run(a.req.run)
    fname = f"{a.req.name}.{_symbol_part(a.req.function or 'all')}.inlinesass.cubin"
    a.ledger.lap("run_fork")

    mode_diff = _ModeDiff(a.res)
    if mode_diff.join(a.bind["sched"]):
        # the diff may add warnings
        warnings = list(getattr(a.res, "warnings", []) or [])
        a.bind.pop("warnings", None)
        if warnings:
            a.bind["warnings"] = warnings
    # every write of the apply (the cubin, its history record, the version, the sidecar) is under
    # the kernel's write lock, protected by the continuous family lease; the reply, which
    # joins the run and verdict threads, waits outside it
    try:
        with items.heads.kernel_write(a.cfg.data_dir, a.req.name):
            code, payload = _persist_and_record(a, fork, mode_diff, fname, patched, cubin_sha, deferred)
    except items.ItemError as e:
        if e.code != "kernel_gone":
            raise
        mode_diff.reap()
        code, payload = 200, {"ok": False, "stage": "history", "code": e.code,
                              "name": a.req.name, "error": str(e), "elapsed_ms": _ms(a.t0)}
    return fork.reply(code, payload)


def _persist_and_record(a: ApplyInputs, fork: "_Fork", mode_diff: "_ModeDiff", fname: str,
                        patched: bytes, cubin_sha: str, deferred: bool):
    """The apply's write phase, under the kernel's write lock -> ``(code, payload)``, the reply
    ``fork`` sends once the lock is let go. The tail's own writes keep that family lease and take
    the writer lock, and the reply joins the run, which must never wait on the lock."""
    from .checkout_ops import expect_guard
    # a checkout or patch activation (an Undo) that won while the engine ran: the patch was for the
    # state it left. The lock held from here to the record keeps it so.
    moved = expect_guard(a.cfg, a.req.name, a.req.expect, stage="history")
    if moved is not None:
        mode_diff.reap()                # no tail runs on an error return
        return moved
    refusal = _persist_cubin(a, os.path.join(a.is_dir, fname), patched)
    if refusal is not None:
        mode_diff.reap()                # no tail runs on an error return
        return 200, refusal
    a.ledger.lap("persist_cubin")
    try:
        with stages.span("history"):
            pj, record = _record_prebuilt_patch(
                a.cfg, a.req.name, expect_generation=a.base.generation,
                expect_base_sha=a.base.sha256,
                entry=_history_entry(a, deferred),
                cubin_rel=os.path.join(INLINE_SASS_SUBDIR, fname),
                # every apply of this function shares the scratch path: record only this op's bytes
                expect_source_sha=cubin_sha,
                based_on=0)
    except Exception as exc:
        mode_diff.reap()
        return 200, {
            "ok": False, "stage": "history", "name": a.req.name,
            "error": "the patched cubin passed its gates, but activation/immutable history persistence "
                     f"failed — it was NOT activated ({type(exc).__name__}: {exc})",
            "elapsed_ms": _ms(a.t0)}
    a.ledger.lap("history")

    pid = record["id"]
    gen = inline_sass_bg.bump_patch_generation(a.cfg.data_dir, a.req.name)
    freeze = _VersionFreeze(a, record, cubin_sha, gen)
    version = evidence = version_warning = None
    if record.get("reused"):
        # bytes this kernel already holds: the reply names their existing version, and no version is saved
        try:
            version, evidence = freeze()
        except ValueError as exc:
            version_warning = str(exc)
    elif not deferred:
        version, evidence, version_warning = _freeze_inline(a, freeze, record)
    a.ledger.lap("version_snapshot")

    # lazy: the engine package loads only once a patch lands
    from ..inline_sass.driver import verification_scope
    verification: dict = {"status": "passed", **verification_scope("passed", a.bind["sched"])}
    if deferred:
        tail = _DeferredTail(a.cfg, a.req.name, pid, gen, a.res, fork, mode_diff, freeze,
                             a.op_dir.path, os.path.join(a.is_dir, f"verify.p{pid}.json"), cubin_sha)
        sidecar = os.path.join(a.req.name, INLINE_SASS_SUBDIR, f"verify.p{pid}.json")
        verification = {"status": "pending", "sidecar": sidecar,
                        **verification_scope("pending", a.bind["sched"])}
        with stages.span("sidecar"):
            tail.write_sidecar("pending", version_id=None, started=utc_stamp())
        tail.start(a.op_dir)
        verdict = a.common.get("schedule_verdict")
        if isinstance(verdict, dict) and verdict.get("pending"):
            a.common["schedule_verdict"] = dict(verdict, why=_PENDING_WHY,
                                                next=_pending_next(a.req.name, pid))
    elif mode_diff.deferred:
        _start_mode_diff_tail(a, pid, gen, mode_diff)
    payload = _apply_payload(a, freeze, pj, record, cubin_sha, fname, verification,
                             (version, evidence, version_warning), deferred)
    if getattr(a.req, "pin_words", False):
        payload["pinned_words"] = _pin_words_for_apply(a, os.path.join(a.is_dir, fname))
    return 200, payload


def _pin_words_for_apply(a: ApplyInputs, cubin_path: str) -> dict:
    """Read the applied bytes while the writer lock still protects the cubin and source."""
    try:
        from .. import nvtools
        from ..inline_sass import words
        from .inline_sass_ops import split_line_translation_of
        art = versions.read_artifact(a.cfg.data_dir, a.req.name)
        if not isinstance(art, dict):
            return {"error": f"artifact {a.req.name!r} is missing"}
        files = [f for f in art.get("files") or [] if isinstance(f, dict)]
        built = files[0].get("orig_source") if files else art.get("orig_source")
        label = str((files[0].get("path") if files else None) or f"{a.req.name}.cu")
        if not isinstance(built, str):
            return {"error": f"artifact {a.req.name!r} keeps no source text"}
        base = os.path.basename(label)
        xlate = split_line_translation_of(art).get(base)
        if xlate is False or (files and files[0].get("line_numbers_unknown")):
            return {"error": f"no unambiguous source line mapping for {label}"}
        rev: Optional[dict] = None
        if isinstance(xlate, dict):
            rev = {}
            for orig_ln, split_lns in xlate.items():
                for sln in split_lns:
                    if rev.setdefault(int(sln), int(orig_ln)) != int(orig_ln):
                        return {"error": f"ambiguous source lines for {label} at split line {sln}"}
        by_fn = nvtools.by_function(nvtools.disasm(cubin_path, include_labels=False, encodings=True, inline_info=True))
        fn_rows = []
        for fn, insns in by_fn.items():
            if getattr(a.req, "function", None) and fn != a.req.function:
                continue
            rows = []
            for ins in insns:
                ln = ins.line
                same = os.path.basename(str(ins.file or "")) == base
                if same and isinstance(ln, int):
                    mapped = ln if rev is None else rev.get(ln)
                else:
                    mapped = None
                rows.append({"line": mapped, "sass": str(ins.sass or ""),
                             "word": int(ins.ic) if ins.ic is not None else None})
            fn_rows.append(rows)
        pin_mode = a.req.pin_words if a.req.pin_words in ("stalls_only", "scoreboards_only") else "full"
        single_only = a.req.pin_words == "single_instance"
        res = words.pin(built, fn_rows, file_label=label, single_instance_only=single_only, mode=pin_mode)
        after = res["source"]
        return {**res, "changed": after != built, "diff": words.unified_diff(built, after, label)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _apply_payload(a: ApplyInputs, freeze: "_VersionFreeze", pj: dict, record: dict, cubin_sha: str,
                   fname: str, verification: dict, frozen: tuple, deferred: bool) -> dict:
    """The apply's reply before the fork joins the run and the verdict in. ``frozen`` is the
    version, its evidence and its warning."""
    version, evidence, version_warning = frozen
    spans = getattr(a.res, "spans", None)
    return {
        "ok": True, "stage": "done", "op": "apply",
        **a.bind,
        **({"spans": dict(spans or {})} if a.req.spans and spans else {}),
        **a.common,
        "cubin_sha256": cubin_sha,
        "verification": verification,
        "new_cubin_file": os.path.join(a.req.name, INLINE_SASS_SUBDIR, fname),
        "active_cubin_file": os.path.join(a.req.name, record["cubin"]),
        "patch_id": record["id"],
        **({"reused": True} if record.get("reused") else {}),
        **_history_payload(pj),
        "version_id": version.get("id") if version else None,
        "version_alias": freeze.aliases[0] if version else None,
        **({"version_aliases": freeze.aliases} if version else {}),
        **({"version_pending": True} if deferred and version is None else {}),
        **({"version_attribution": evidence} if evidence else {}),
        **({"version_warning": version_warning} if version_warning else {}),
        # the inline snapshot's own steps (deferred: on the record instead)
        **({"snapshot_ms": dict(freeze.ms)} if (version is not None and freeze.ms) else {}),
        # where the op wall went outside the engine ledger
        "serve_ms": a.ledger.until_now("sidecar"),
        "elapsed_ms": _ms(a.t0),
    }


def _persist_cubin(a: ApplyInputs, dest: str, patched: bytes) -> Optional[dict]:
    """Write the patched bytes, then refuse if the real base moved while the engine ran on its copy:
    recording the patch as a child of the new node 0 would lie about its parent."""
    try:
        stages.progress("persisting", "patched cubin and history")
        with stages.span("persist"), _atomic_output(dest, "wb") as f:
            f.write(patched)
    except OSError as e:
        return {"ok": False, "stage": "persist", "name": a.req.name,
                "error": f"cannot persist the patched cubin: {e}",
                "elapsed_ms": _ms(a.t0)}
    try:
        with stages.span("stale_check"):
            current = _sha256_file(a.base.path)
    except OSError:
        current = None
    if current != a.base.sha256:
        return {"ok": False, "stage": "stale", "name": a.req.name,
                "base_sha256": a.base.sha256,
                "error": "the artifact's base cubin changed while this patch was being made — nothing was "
                         "recorded; rebuild and retry", "elapsed_ms": _ms(a.t0)}
    return None


def _history_entry(a: ApplyInputs, deferred: bool) -> dict:
    uv = {"unverified_schedule": a.unverified} if a.unverified else {}
    verdict = {"schedule_verdict": a.verdict} if a.verdict else {}
    sched = a.bind["sched"]
    return {
        "kind": "inline-sass",
        "function": a.req.function or "",
        **({"sass_defines": a.sass_bound} if a.sass_bound else {}),
        # the run gate reads it: a scoped apply's other kernels may still be marker loops
        **({"unpatched_functions": dict(getattr(a.res, "unpatched_functions", None) or {})}
           if a.req.function else {}),
        "addr": 0,
        "requested_sass": "<inline_sass>",
        "canonical_sass": (
            f"inline SASS: {a.bind['blocks']} block(s), {len(a.bind['instances'])} instance(s), "
            f"sched mode {sched.get('mode', a.mode)}"
            + (", UNVERIFIED schedule (" + str(a.unverified.get("reason")) + ")"
               if a.unverified else "")),
        "original_sass": "",
        "control_preserved": False,
        "mode": a.mode,
        **a.settings,
        **uv, **verdict,
        "manifest_sha256": a.store.sha256,
        "base_cubin_sha256": a.base.sha256,
        "instances": len(a.bind["instances"]),
        # pending -> passed/failed when the deferred verification lands
        "verification": "pending" if deferred else "passed",
        **({"sched": sched} if sched else {}),
        # persisted in the record so a browser reload repaints the decorations
        "bind_report": {**a.bind, **uv, **verdict},
    }


def _freeze_inline(a: ApplyInputs, freeze: "_VersionFreeze", record: dict):
    """The version snapshot before the reply -> ``(version, evidence, warning)``.

    It costs 4 s cold, 20-540 ms warm: only a run (whose record addresses the version) or inline
    verification waits for it; a deferred apply freezes on the tail.
    """
    version = evidence = None
    try:
        with stages.span("version_snapshot"):
            version, evidence = freeze()
        fields = freeze.fields(version, evidence)
        record.update(fields)
        _update_patch_record(a.cfg, a.req.name, record["id"], fields)
    except Exception as exc:
        # a failed record stamp keeps the frozen version: the reply still names it
        return version, evidence, f"immutable inline-sass snapshot failed: {type(exc).__name__}: {exc}"
    return version, evidence, None


def _update_patch_record(cfg: _OpConfig, name: str, pid, fields: dict,
                         verdict_now: Optional[dict] = None) -> None:
    """A locked field update of one record: saving this op's whole document would erase a
    concurrent writer's patches. ``verdict_now`` replaces the apply-time "check running" verdict;
    a ``mode_diff`` field is stamped on the record's sched blocks too."""
    def mutate(pj: dict):
        rec = (pj.get("patches") or {}).get(str(pid))
        if not isinstance(rec, dict):
            return False
        _stamp_fields(rec, fields, verdict_now)
        return True
    _locked_patches_update(cfg.workdir, name, mutate, cfg)


def _retried_record_update(cfg: _OpConfig, name: str, pid, fields: dict,
                           verdict_now: Optional[dict] = None) -> Optional[str]:
    """:func:`_update_patch_record` with one retry -> None, or the last error once the retry gives
    up, which is also written to stderr."""
    error = None
    for attempt in range(_RECORD_TRIES):
        if attempt:
            time.sleep(_RECORD_RETRY_S)
        try:
            _update_patch_record(cfg, name, pid, fields, verdict_now)
            return None
        except Exception as exc:
            # a write can land and then raise: its replace held, its version note did not
            error = f"{type(exc).__name__}: {exc}"
    print(f"[inline-sass] p{pid} of {name}: the patch record could not take "
          f"{', '.join(sorted(fields))} ({error})", file=sys.stderr, flush=True)
    return error


def _stamp_fields(rec: dict, fields: dict, verdict_now: Optional[dict] = None) -> None:
    rec.update(fields)
    bind_report = rec.get("bind_report") if isinstance(rec.get("bind_report"), dict) else {}
    for holder in (rec, bind_report):
        if verdict_now and "schedule_verdict" in holder:
            holder["schedule_verdict"] = verdict_now
        if "mode_diff" in fields and isinstance(holder.get("sched"), dict):
            holder["sched"]["mode_diff"] = fields["mode_diff"]


class _VersionFreeze:
    """Freeze the patched cubin as an immutable version and recertify it -> ``(version, evidence)``.

    The analysis reaches the latency_ops memo before the catalog write; the memo learns the version
    id once the write lands and forgets the tables when it does not.
    """

    def __init__(self, a: ApplyInputs, record: dict, cubin_sha: str, gen: int):
        name, fn, pid = a.req.name, a.req.function or "all", record["id"]
        self._cfg, self._name, self._pid, self._gen = a.cfg, name, pid, gen
        self._cubin_path = os.path.join(a.cfg.workdir, name, record["cubin"])
        self._cubin_sha = cubin_sha
        # bytes the kernel already holds (patches._state_with_bytes): their version is the answer, frozen again never
        self.reused = record if record.get("reused") else None
        self._label = f"{name} inline SASS {fn}"
        # one address per patch, whichever lane made it; variant: is a content-addressed second name. A reused state
        # publishes nothing, so it answers only the alias its version is under: its patch's, or the build's
        self.aliases = ([record.get("version_alias") or f"patch:{name}:p{pid}"] if self.reused is not None else
                        [f"patch:{name}:p{pid}", f"variant:{name}:isass:{_sanitize_name(fn)}:{cubin_sha[:12]}"])
        self._lineage = {"function": a.req.function or "", "mode": a.mode,
                         # a scoped apply's version: the kernels it left as marker loops
                         **({"unpatched_functions": dict(
                             getattr(a.res, "unpatched_functions", None) or {})}
                            if a.req.function else {}),
                         **({"unverified_schedule": a.unverified} if a.unverified else {}),
                         "manifest_sha256": a.store.sha256,
                         "base_cubin_sha256": a.base.sha256,
                         "instances": len(a.bind["instances"])}
        self.ms: dict = {}          # the snapshot pipeline's step ledger, stamped on the record
        # the op's start: the snapshot may publish on a thread after the op has answered
        self.created_ns = items.current_clock()


    def fields(self, version: dict, evidence, empty_ms: bool = False) -> dict:
        """The record's version fields once the snapshot landed; the background snapshot stamps its
        step ledger even when empty, the inline one only when it has steps."""
        return {"version_id": version.get("id"), "version_alias": self.aliases[0],
                "version_aliases": self.aliases, "version_attribution": evidence,
                **({"snapshot_ms": dict(self.ms)} if self.ms or empty_ms else {})}

    def __call__(self):
        if self.reused is not None:
            return edit.reused_version(self._cfg, self._name, self.reused)
        name, pid = self._name, self._pid
        self.ms.clear()
        parent_id = versions.current_version(self._cfg.data_dir, name)

        def publish(art, evidence):
            latency_ops.publish_snapshot_analysis(
                name, pid, cubin_sha256=self._cubin_sha, arch=art.get("arch"),
                functions=art.get("functions") or {}, ms=self.ms,
                calibration=(evidence or {}).get("latency_calibration"),
                code=(evidence or {}).get("analysis_code"))
            inline_sass_bg.finish_analysis(self._cfg.data_dir, name, pid)

        try:
            version, evidence = edit._snapshot_cubin_variant(
                self._cfg, name, self._cubin_path, label=self._label, alias=self.aliases,
                lineage={"kind": "inline-sass", "parent_id": parent_id, **self._lineage},
                on_analysis=publish, timings=self.ms, created_ns=self.created_ns,
                # a newer patch that replaced this leaf stops the snapshot at the next lap
                still_wanted=lambda: inline_sass_bg.patch_generation(self._cfg.data_dir, name) == self._gen)
        except BaseException:
            latency_ops.drop_snapshot_analysis(name, pid)
            raise
        latency_ops.land_snapshot_analysis(name, pid, (version or {}).get("id"))
        return version, evidence


class _Fork:
    """The run and the parallel verdict, started once the bytes are final and joined into the reply."""

    def __init__(self, cfg: _OpConfig, name: str, function: Optional[str], patched: bytes,
                 base_sha: str, res, unverified: Optional[dict], t0: float, sass_bound: Optional[dict] = None):
        self._cfg, self._name, self._function = cfg, name, function
        self._sass_bound = dict(sass_bound or {})       # the run's plan is held to these
        self._patched, self._base_sha, self._res = patched, base_sha, res
        self._unverified, self._t0 = unverified, t0
        self._verdict_thread: Optional[threading.Thread] = None
        self._verdict: dict = {}
        self._verdict_lock = threading.Lock()
        self._run_thread: Optional[threading.Thread] = None
        self._run: dict = {}

    def start_verdict(self) -> None:
        def verdict_now():
            t_v = time.monotonic()
            verdict = _call_verify(self._res)
            with self._verdict_lock:
                self._verdict.update(verdict=verdict, wall_ms=round((time.monotonic() - t_v) * 1000, 1))
                late = self._verdict.pop("late", None)
            if late is not None:
                late(verdict)                 # the tail stopped waiting for it (join_verdict)
        # carried from the op: it can outlive the op's join, and holds the family until it ends;
        # a deferred tail may join it after the op, so its tools keep the op's roots too
        self._verdict_thread = threading.Thread(target=items.heads.carried(toolbox.carry(verdict_now)),
                                                name="inline-sass-verdict-now", daemon=True)
        self._verdict_thread.start()

    def start_run(self, params: dict) -> None:
        params = dict(params)
        self._run_cancelled = threading.Event()

        def dispatch():
            try:
                # remember=False: a transient pending run must not overwrite the kernel's remembered
                # launch.
                self._run["res"] = run.run_launch(
                    self._cfg, {"name": self._name, "function": self._function,
                                **params, "remember": False},
                    context=GuardedLaunch(
                        pending=self._patched,
                        pending_cancelled=self._run_cancelled,
                        pending_patch={"kind": "inline-sass", "based_on": 0,
                                       "base_sha256": self._base_sha,
                                       **({"sass_defines": self._sass_bound} if self._sass_bound else {})}))
            except Exception as e:     # includes concurrent.futures.CancelledError after the join timed out
                self._run["res"] = (200, {"ok": False, "stage": "dispatch",
                                          "error": f"{type(e).__name__}: {e}"})
        # The helper keeps the kernel's family.
        self._run_thread = threading.Thread(
            target=items.heads.carried(toolbox.carry(dispatch)),
                                            name="pending-inline-sass-run", daemon=True)
        self._run_thread.start()

    def join_verdict(self, timeout: float = 60.0, late: Optional[Callable] = None) -> Optional[dict]:
        """The parallel check's verdict, after waiting up to ``timeout`` s for it, or None when none
        was started. One still running then reached no verdict here (interrupted). ``late`` is called
        with its verdict when it returns after all, so its real outcome is not lost; the verdict
        returned here then says ``late``."""
        if self._verdict_thread is None:
            return None
        self._verdict_thread.join(timeout=timeout)
        with self._verdict_lock:
            verdict = self._verdict.get("verdict")
            if verdict is None and late is not None:
                self._verdict["late"] = late
        if verdict is None:
            verdict = {"ok": False, "interrupted": True, **({"late": True} if late else {}),
                       "error": "the verification did not return a verdict before the apply "
                                "finished waiting for it"}
        return verdict

    def reply(self, code: int, payload: dict) -> Reply:
        if self._unverified:
            payload.setdefault("unverified_schedule", self._unverified)
        verdict = self.join_verdict()
        if verdict is not None:
            self._settle_verification(payload, verdict)
        joined = verdict is not None
        outcome = verdict_outcome(verdict) if joined else None
        failed = outcome in (verifications.FAILED, verifications.INTERRUPTED)
        fail_why = (("the oracle gate rejected the patched bytes after dispatch: "
                     if outcome == verifications.FAILED else
                     "the check of the patched bytes reached no verdict after dispatch: ")
                    + verdict_error(verdict))
        if self._run_thread is not None:
            run_payload = textedit.join_pending_run(self._run_thread, _RUN_JOIN_S, self._run, self._run_cancelled)
        if joined or self._run_thread is not None:
            payload["elapsed_ms"] = _ms(self._t0)      # the op's wall includes the joins
        if self._run_thread is None:
            return code, payload
        if failed:
            stage, why = "verification", fail_why
        elif payload.get("ok") is not True:
            stage, why = payload.get("stage"), payload.get("error")
        elif code != 200 or payload.get("op") != "apply" or "version_warning" in payload:
            stage, why = "version", payload.get("version_warning")
        else:
            # the run went out before the save gave the apply its id: label it now
            payload["run"] = textedit.label_pending_run(
                run_payload, payload.get("patch_id"), ran_sha=sha256_bytes(self._patched),
                saved_sha=textedit.saved_patch_sha(self._cfg, self._name, payload.get("patch_id")))
            return code, run.hoist_default_launch(payload, run_payload)
        payload["run"] = {**run_payload, "invalidated": True,
                          "invalidated_reason": f"the apply was rejected after dispatch (stage {stage}): "
                                                f"{why}"}
        return code, run.hoist_default_launch(payload, run_payload)

    def _settle_verification(self, payload: dict, verdict: dict) -> None:
        outcome = verdict_outcome(verdict)
        ok = outcome == verifications.PASSED
        block = dict(payload.get("verification") or {})
        block["status"] = outcome           # passed, failed, or interrupted: it reached no verdict
        block["bytes"] = {verifications.PASSED: "verified",
                          verifications.FAILED: "failed"}.get(outcome, "unverified")
        if isinstance(verdict, dict) and verdict.get("ms") is not None:
            block["verify_ms"] = verdict.get("ms")
        if self._verdict.get("wall_ms") is not None:
            block["wall_ms"] = self._verdict["wall_ms"]
        if not ok:
            block["error"] = verdict_error(verdict)
        payload["verification"] = block
        if "schedule_verdict" in payload:
            # the check ran: never say "still running" beside verification passed
            settled = settled_verdict(self._res, self._name, ok, block.get("error"),
                                      interrupted=outcome == verifications.INTERRUPTED)
            if settled:
                payload["schedule_verdict"] = settled


def _call_verify(res) -> dict:
    """The deferred check's verdict. One that raised reached no verdict on the bytes."""
    try:
        return res.verify_cb()
    except Exception as e:
        return {"ok": False, "interrupted": True, "error": f"{type(e).__name__}: {e}"}


def verdict_outcome(verdict) -> str:
    """How the deferred check that returned ``verdict`` ended (verifications): PASSED, FAILED when it
    ran and found the bytes wrong, and INTERRUPTED when it reached no verdict on them (it raised,
    timed out, or a tool it ran could not run), which no later check is barred from settling."""
    if not isinstance(verdict, dict):
        return verifications.INTERRUPTED
    if verdict.get("ok"):
        return verifications.PASSED
    return verifications.INTERRUPTED if verdict.get("interrupted") else verifications.FAILED


def verdict_error(verdict) -> str:
    """What a check that did not pass said."""
    return str((verdict if isinstance(verdict, dict) else {}).get("error")
               or "verification returned no verdict")


#: the reason an outcome that is not a pass gives, before the check's own words
_OUTCOME_WHY = {verifications.FAILED: "background verification failed: ",
                verifications.INTERRUPTED: "background verification reached no verdict: "}


#: how long a kicked tail waits for the lane to idle before it gives up the report-only mode diff
_MODE_DIFF_IDLE_S = 30.0


class _ModeDiff:
    """The driver's report-only mode diff: joined before the persist, or left to the tail when the
    idle gate is on and it has not finished (the tail finishes it and stamps the record)."""

    def __init__(self, res):
        self._res = res
        self._finish = getattr(res, "finish_mode_diff", None)
        self._peek = getattr(res, "peek_mode_diff", None)
        self._reap = getattr(res, "reap_mode_diff", None)
        self.deferred = False

    def join(self, sched: dict) -> bool:
        """Join (or defer) the diff into ``sched``; False when the result carries none."""
        if self._finish is None:
            return False
        # joined before the first early return: none may leave the diff reading work files the
        # caller's cleanup is about to delete
        stages.progress("patching", "mode diff")
        with stages.span("mode_diff_join"):
            if self._peek is not None and inline_sass_bg.idle_grace_s() > 0:
                self.deferred = not self._peek(0.05)
            else:
                self._finish()
        sched["mode_diff"] = ({"status": "computing"} if self.deferred
                              else (getattr(self._res, "sched", None) or {}).get("mode_diff"))
        return True

    def reap(self) -> None:
        """An error return runs no tail: settle a deferred diff here."""
        settle = self._reap or self._finish
        if self.deferred and settle is not None:
            settle()

    def settle_in_tail(self, idle_start: bool, still_current: Callable[[], bool]) -> Optional[dict]:
        """The record's ``mode_diff`` stamp, or None when nothing was deferred. Every path ends in
        the diff or in ``{"status": "skipped", "why"}``, which the details view shows as its final
        line.

        The diff never runs beside a live op, since it touches kernelbox globals. The tail calls
        this after the verdict is out, so a joiner that kicked the tail never waits for it; the diff
        then waits for the lane to idle (at most _MODE_DIFF_IDLE_S) instead of being dropped, which
        dropped it after every editor build (the build's reference pin joins the check at once).
        """
        if not self.deferred:
            return None
        why, stamp = self._run_in_tail(idle_start, still_current)
        if stamp is not None:
            return stamp
        if self._reap is not None:
            with contextlib.suppress(Exception):
                self._reap()
        why, detail = why
        return {"status": "skipped", "why": why, **({"detail": detail} if detail else {})}

    def _run_in_tail(self, idle_start: bool, still_current: Callable[[], bool]):
        """``((why, detail), stamp)``: the diff's stamp, or None with a short plain reason the
        details line shows, and the engine's own words for an agent (which may hold paths)."""
        superseded = ("a newer patch replaced this one", "")
        if not still_current():
            return superseded, None
        if not idle_start and not inline_sass_bg.wait_idle(_MODE_DIFF_IDLE_S):
            return ("the serve stayed busy",
                    f"no idle moment within {_MODE_DIFF_IDLE_S:.0f} s after the check"), None
        if not still_current():
            return superseded, None
        warnings = getattr(self._res, "warnings", None)
        seen = len(warnings) if isinstance(warnings, list) else 0
        try:
            starter = getattr(self._res, "start_mode_diff", None)
            if starter is not None:
                starter()
            self._finish()
        except Exception as e:      # report-only: a failure is stamped with its reason
            return ("the other scheduler failed", f"{type(e).__name__}: {e}"), None
        stamp = (getattr(self._res, "sched", None) or {}).get("mode_diff")
        if stamp is not None:
            return ("", ""), stamp
        # the diff says why in its warnings; with none, a later build claimed the scheduler first
        said = [w for w in (warnings[seen:] if isinstance(warnings, list) else [])
                if isinstance(w, str) and w.startswith("mode_diff")]
        if not said:
            return ("a later build started first", ""), None
        if "timed out" in said[-1]:
            return ("it took longer than 30 s", said[-1]), None
        return ("the other scheduler failed", said[-1]), None


def _start_mode_diff_tail(a: ApplyInputs, pid, gen: int, mode_diff: _ModeDiff) -> None:
    """After an inline-verified apply's reply: once the lane idles, settle its report-only mode diff as
    `_DeferredTail` does after a deferred apply's verify, stamp it on the record, and remove the op
    dir, whose work files the diff reads. The tail owns the op dir from here on."""
    cfg, name, op_dir = a.cfg, a.req.name, a.op_dir

    def report(idle_start: bool) -> None:
        with stages.detached():
            try:
                stamp = mode_diff.settle_in_tail(
                    idle_start, lambda: inline_sass_bg.patch_generation(cfg.data_dir, name) == gen)
                if stamp is not None and items.heads.alive(cfg.data_dir, name):
                    _retried_record_update(cfg, name, pid, {"mode_diff": stamp})
            finally:
                shutil.rmtree(op_dir.path, ignore_errors=True)

    # the idle reap keeps this worker until the diff is written
    hold = background_work.Hold()
    op_dir.handed_off = True
    try:
        inline_sass_bg.start_when_idle(name, pid, toolbox.carry(report), data_dir=cfg.data_dir,
                                       ended=hold.give_back)
    except BaseException as e:            # report-only, and the patch has landed: stamped, never raised
        op_dir.handed_off = False         # nothing owns it; the op cleans up
        hold.give_back()
        mode_diff.reap()
        if not isinstance(e, Exception) or isinstance(e, MemoryError):
            raise                         # an interrupt, an exit or no memory is not the diff's to stamp
        detail = f"{type(e).__name__}: {e}"
        print(f"[inline-sass] MODE DIFF FAILED to start for {name} p{pid}: {detail}", file=sys.stderr, flush=True)
        _retried_record_update(cfg, name, pid, {"mode_diff": {
            "status": "skipped", "why": "the diff could not be started", "detail": detail}})


class _DeferredTail:
    """After a deferred apply's reply: freeze the version at once, then, once the lane idles,
    verify the exact persisted bytes and stamp the report-only mode diff. It owns the op dir from
    `start` on."""

    def __init__(self, cfg: _OpConfig, name: str, pid, gen: int, res, fork: _Fork,
                 mode_diff: _ModeDiff, freeze: _VersionFreeze, op_dir: str, sidecar: str,
                 cubin_sha: str):
        self._cfg, self._name, self._pid, self._gen = cfg, name, pid, gen
        self._res, self._fork, self._mode_diff, self._freeze = res, fork, mode_diff, freeze
        self._op_dir, self._sidecar, self._cubin_sha = op_dir, sidecar, cubin_sha
        self._version: Optional[dict] = None
        self._snapshot_done = threading.Event()
        # the kernel was deleted under the tail (kernel_gone): it writes nothing of it back, since
        # a record or sidecar write would make the deleted kernel's work dir again
        self._gone = False
        # the fields of a record write that gave up, which the verdict's write carries
        self._unwritten: dict = {}
        # who still reads the op dir: the tail, and a parallel check it stopped waiting for
        # (_join_parallel); the last to finish removes it
        self._op_dir_users = 1
        self._op_dir_lock = threading.Lock()
        # set once the tail's own writes of the outcome are down: a late verdict writes after them
        self._tail_wrote = threading.Event()

    def start(self, op_dir) -> None:
        name, pid = self._name, self._pid
        # Armed right before the threads that settle them: an event orphaned by a failure on the
        # way would block every later consumer for the full timeout.
        inline_sass_bg.arm_pipeline(self._cfg.data_dir, name, pid, self._cubin_sha)
        # the idle reap keeps this worker until the verdict and the mode diff are written; the
        # verdict waits for the snapshot, so its thread's end is the tail's
        hold = background_work.Hold()
        try:
            # not idle-gated: the latency recompute the UI fires next waits for exactly it
            # carried from the op (items.heads.carried): the thread outlives the op, its writes
            # retain the kernel's continuous family lease through their final writes,
            # until it ends, so no delete runs under it; its tools keep the op's roots
            threading.Thread(target=items.heads.carried(toolbox.carry(self._snapshot)),
                             daemon=True, name=f"inline-sass-snapshot-{name}-p{pid}").start()
        except BaseException:
            self._snapshot_done.set()         # the verdict thread must not hang on it
            inline_sass_bg.finish_pipeline(self._cfg.data_dir, name, pid)
            hold.give_back()
            raise
        op_dir.handed_off = True
        try:
            # carried as the snapshot is: the family stays held from the op until the verdict,
            # and the tail's tools keep this op's roots (a per-op sandbox)
            # the hold goes back as the tail's thread ends, outside the family lease's wrapper, so a
            # lease that raises before the verdict runs leaks no hold
            inline_sass_bg.start_when_idle(name, pid, toolbox.carry(self._verify_then_report),
                                           data_dir=self._cfg.data_dir, ended=hold.give_back)
        except BaseException:
            op_dir.handed_off = False         # nothing owns it; the op cleans up
            inline_sass_bg.finish_pipeline(self._cfg.data_dir, name, pid)
            hold.give_back()
            raise

    def write_sidecar(self, status: str, **fields) -> None:
        # The tail retains its family and writes the advisory sidecar under the writer lock.
        if self._deleted():
            return
        try:
            with items.heads.kernel_write(self._cfg.data_dir, self._name):
                with contextlib.suppress(OSError), _atomic_output(self._sidecar, "w") as f:
                    json.dump({"schema": "lineinfo-split/inline_sass_verify@1",
                               "status": status, "patch_id": self._pid, "name": self._name,
                               "cubin_sha256": self._cubin_sha, **fields}, f, indent=1)
        except items.ItemError as e:
            if e.code != "kernel_gone":
                raise
            self._gone = True

    def _current(self) -> bool:
        return inline_sass_bg.patch_generation(self._cfg.data_dir, self._name) == self._gen

    def _deleted(self) -> bool:
        """The helper keeps its family leased continuously until this tail finishes."""
        if not self._gone:
            self._gone = not items.heads.alive(self._cfg.data_dir, self._name)
        return self._gone

    def _update_record(self, verdict_now: Optional[dict] = None, **fields) -> Optional[str]:
        """Stamp ``fields`` on the record, with one retry -> None, or the last error once the
        retry gives up. A write that gave up is kept for the verdict's write to carry, so a
        version whose fields never landed is still named by the record that holds its verdict."""
        if self._deleted():
            return None
        error = _retried_record_update(self._cfg, self._name, self._pid, fields, verdict_now)
        if error is not None:
            self._unwritten.update(fields)
        return error

    def _record_verdict(self, verdict_now: Optional[dict], **fields) -> None:
        """Stamp the check's verdict on the record, with any fields an earlier write gave up on."""
        self._update_record(verdict_now, **{**self._unwritten, **fields})

    def _record_outcome(self, outcome: str, reason: Optional[str] = None) -> Optional[str]:
        """Record how the check of these bytes ended (verifications.record), with one retry ->
        None, or the last error once the retry gives up. The outcome belongs to the bytes, so it is
        recorded whether or not the patch record is still there: a rebuild may have retired the
        record while the check ran."""
        if self._deleted():
            return None
        error = None
        for attempt in range(_RECORD_TRIES):
            if attempt:
                time.sleep(_RECORD_RETRY_S)
            try:
                verifications.record(self._cfg.data_dir, self._name, self._cubin_sha, outcome,
                                     producer="inline-sass check", patch_id=self._pid,
                                     version_id=(self._version or {}).get("id"), reason=reason)
                return None
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        held = ("this serve keeps refusing them until it restarts" if outcome == verifications.FAILED
                else "they stay unverified until the patch is applied again")
        print(f"[inline-sass] p{self._pid} of {self._name}: the {outcome} outcome of its check could "
              f"not be recorded ({error}), so nothing else knows it of its bytes (cubin "
              f"{self._cubin_sha[:12]}...): {held}", file=sys.stderr, flush=True)
        return error

    def _snapshot(self) -> None:
        # detached: this thread outlives the op, so its spans belong to no later op
        with stages.detached():
            try:
                self._freeze_version()
            finally:
                self._snapshot_done.set()
                inline_sass_bg.finish_snapshot(self._cfg.data_dir, self._name, self._pid)

    def _freeze_version(self) -> None:
        """Freeze the version and stamp the record."""
        # a reused state's record names its version already, so a newer patch leaves it nothing to say
        if not self._current() and self._freeze.reused is None:
            self._update_record(version_warning="superseded before snapshot: a newer patch replaced "
                                                "this one before its version was frozen")
            return
        try:
            version, evidence = self._freeze()
        except items.ItemError as exc:
            if exc.code == "kernel_gone":
                self._gone = True             # deleted under the tail: nothing of it comes back
                return
            self._update_record(
                version_warning=f"immutable inline-sass snapshot failed: {type(exc).__name__}: {exc}")
            return
        except Exception as exc:
            self._update_record(version_warning=(
                str(exc) if isinstance(exc, edit.Superseded) else
                f"immutable inline-sass snapshot failed: {type(exc).__name__}: {exc}"))
            return
        self._version = version
        self._update_record(**self._freeze.fields(version, evidence, empty_ms=True))

    def _verify_then_report(self, idle_start: bool) -> None:
        with stages.detached():
            try:
                self._verify()
            finally:
                self._tail_wrote.set()
                inline_sass_bg.finish_pipeline(self._cfg.data_dir, self._name, self._pid)
                # a late join never queues behind the optional mode diff; its inputs live until then
                try:
                    self._report_mode_diff(idle_start)
                finally:
                    self._release_op_dir()

    def _release_op_dir(self) -> None:
        """One reader of the op dir is done with it; the last removes it."""
        with self._op_dir_lock:
            self._op_dir_users -= 1
            last = self._op_dir_users == 0
        if last:
            shutil.rmtree(self._op_dir, ignore_errors=True)

    def _join_parallel(self) -> Optional[dict]:
        """The parallel check's verdict, if any (_Fork.join_verdict). One still running when the
        wait ends is recorded interrupted by the caller, and keeps reading the op dir: when it
        returns after all, _after_late records its own outcome and lets the op dir go."""
        with self._op_dir_lock:
            self._op_dir_users += 1
        verdict = self._fork.join_verdict(late=self._after_late)
        if not (isinstance(verdict, dict) and verdict.get("late")):
            self._release_op_dir()            # no check reads it past this point
        return verdict

    def _after_late(self, verdict) -> None:
        """Record the outcome of a parallel check that returned after this tail stopped waiting for
        it, once the tail's own writes, which say it was interrupted, are down: a late pass vouches
        for the bytes, and a late rejection fails them, by the crash rule (verdict_outcome). A
        rejection is stamped on the patch record too, with the error of a store that could not take
        it (verdict_unrecorded), as the tail stamps its own: so every worker refuses the bytes even
        then (patches._failed_records), where only this one remembers that failure."""
        try:
            self._tail_wrote.wait()
            outcome = verdict_outcome(verdict)
            if outcome == verifications.INTERRUPTED:     # that one is on record already
                return
            err = "" if outcome == verifications.PASSED else verdict_error(verdict)
            why = _OUTCOME_WHY.get(outcome, "") + err
            unrecorded = self._record_outcome(outcome, reason=why if err else None)
            if outcome == verifications.FAILED:
                lost = {"verdict_unrecorded": unrecorded} if unrecorded else {}
                self._record_verdict(settled_verdict(self._res, self._name, False, err),
                                     verification="failed", invalidated=True,
                                     invalidated_reason=why, **lost)
                self._say_failed(err)
        finally:
            self._release_op_dir()

    def _verify(self) -> None:
        """Verify the persisted bytes and record the outcome, passed, failed, interrupted (the check
        reached no verdict) or superseded, for the bytes (verifications) and on the patch record."""
        self._snapshot_done.wait()            # the sidecar needs the version id
        if self._deleted():
            self._join_parallel()             # nothing of it is recorded: the kernel went
            return
        version = self._version
        # only the active leaf's bytes must prove out; a superseded record claims no verdict
        if not self._current():
            verdict = self._join_parallel()
            self.write_sidecar("superseded", finished=utc_stamp())
            if verdict is None:
                self._record_outcome(verifications.SUPERSEDED)
            else:
                # a parallel check that ended judged these bytes all the same: its outcome is theirs
                outcome = verdict_outcome(verdict)
                why = _OUTCOME_WHY.get(outcome, "") + verdict_error(verdict)
                self._record_outcome(outcome, reason=None if outcome == verifications.PASSED else why)
                if outcome == verifications.FAILED:
                    self._say_failed(verdict_error(verdict))
            settled = settled_verdict(self._res, self._name, None, None, superseded=True)
            self._record_verdict(settled, verification="superseded")
            return
        verdict = self._join_parallel()       # the parallel verdict, if any
        if verdict is None:
            verdict = _call_verify(self._res)
        outcome = verdict_outcome(verdict)
        ok = outcome == verifications.PASSED
        err = "" if ok else verdict_error(verdict)
        verify_ms = (verdict or {}).get("ms") if isinstance(verdict, dict) else None
        self.write_sidecar(outcome,
                           version_id=version.get("id") if version else None,
                           **({"error": err} if err else {}),
                           verify_ms=verify_ms,
                           finished=utc_stamp())
        settled = settled_verdict(self._res, self._name, ok, err,
                                  interrupted=outcome == verifications.INTERRUPTED)
        why = _OUTCOME_WHY.get(outcome, "") + err
        unrecorded = self._record_outcome(outcome, reason=None if ok else why)
        lost = {"verdict_unrecorded": unrecorded} if unrecorded else {}
        if ok:
            # a pass that is not on record leaves the record pending: nothing may read it as passed
            self._record_verdict(settled, **(lost or {"verification": "passed"}))
            return
        if outcome == verifications.INTERRUPTED:
            # it settles nothing, so the bytes stay unverified until the patch is applied again,
            # as a killed operation's check leaves them (patches._settle_interrupted)
            self._record_verdict(settled, verification="interrupted", invalidated=True,
                                 invalidated_reason=why)
            print(f"[inline-sass] the verification of {self._name} p{self._pid} (cubin "
                  f"{self._cubin_sha[:12]}...) reached no verdict: {err} — its bytes stay "
                  "unverified until the patch is applied again", file=sys.stderr, flush=True)
            return
        self._record_verdict(settled, verification="failed", invalidated=True,
                             invalidated_reason=why, **lost)
        self._say_failed(err)

    def _say_failed(self, err: str) -> None:
        print(f"[inline-sass] VERIFICATION FAILED for {self._name} p{self._pid} (cubin "
              f"{self._cubin_sha[:12]}...): {err} — no patch or version that holds these bytes runs",
              file=sys.stderr, flush=True)

    def _report_mode_diff(self, idle_start: bool) -> None:
        """Stamp the record's report-only mode diff; a write that gives up leaves it bare."""
        stamp = self._mode_diff.settle_in_tail(idle_start, self._current)
        if stamp is not None:
            self._update_record(mode_diff=stamp)


# ── the schedule verdict as replies and records show it ─────────────────────

_UNVERIFIED_RUN_GATE = ('This build is unverified. Run, ktime and trace remain available.')
_UNVERIFIED_CHECK = ("trace {name, function, scope: \"block\"} (each block against its CUDA `else`), "
                     "then run {compare: true, ref: \"ref\"} against the reference each build pins when "
                     "every block has an else; a mismatch there is the signal, not this line")
_UNVERIFIED_CHECK_FORCED = ("Inspect unverified_schedule, including any dependencies and bypassed checks. "
                            "Remove force, replace raw words and correct the flagged rows. "
                            "Rebuild and check the schedule verdict before running on a GPU.")

# kernelbox's own words say only "has not finished": a bare apply-project starts no check
_PENDING_WHY = ("the check is still running in the background: the redump byte-verify and the oracle gate, "
                "on exactly these bytes; they read verified once it passes")


def unverified_guidance(verdict: dict, forced: bool = False) -> dict:
    """An ``unverified`` verdict with what to do: whether anything refuses the bytes, and what to run
    to know (the store could not vouch for them, which says nothing about wrongness)."""
    out = dict(verdict)
    out.setdefault("run_gate", _UNVERIFIED_RUN_GATE)
    if forced:
        # Even a failed verdict-store read must not suggest running these bytes.
        out["next"] = out["check"] = _UNVERIFIED_CHECK_FORCED
    else:
        out.setdefault("check", _UNVERIFIED_CHECK)
    return out


def noted_verdict(res, verdict: dict) -> dict:
    """``verdict`` with the apply-time floor note, so a later write does not bring back span advice."""
    unverified = getattr(res, "unverified_schedule", None) or None
    sched = dict(getattr(res, "sched", None) or {})
    return cubin_ref.inline_floor_note(verdict, INLINE_SASS_KIND, sched, unverified)


def _pending_next(name: str, pid) -> str:
    return ("Nothing has failed yet: the check runs in the background. Re-read with patches {name: "
            f"{json.dumps(name)}}} in a few seconds: patch {pid}'s verification moves from pending to passed "
            "or failed, and its schedule_verdict then gives the new verdict. A run of this patch waits for "
            "the check by itself. To get the verdict in the reply instead of waiting behind other work on "
            "the serve, send this inline_sass again with verify: \"inline\".")


def settled_verdict(res, name: str, ok: Optional[bool], error: Optional[str],
                    *, superseded: bool = False, interrupted: bool = False) -> Optional[dict]:
    """``res.verdict`` once its deferred check is over; None without a verdict.

    The driver re-reads the store after the check. A verdict that still says "pending" (a
    superseded check may never have run) loses the marker and says what happened.
    """
    verdict = getattr(res, "verdict", None)
    if not isinstance(verdict, dict):
        return None
    if not verdict.get("pending"):
        return noted_verdict(res, dict(verdict))
    out = {k: x for k, x in verdict.items() if k != "pending"}
    if superseded:
        out.update(why="a newer patch replaced this one before its check finished, "
                       "so these bytes have no verdict",
                   next="Re-apply the patch to judge these bytes.")
    elif interrupted:
        out.update(why="the deferred check reached no verdict: %s" % (error or "it returned none"),
                   next="Re-apply the patch to judge these bytes.")
    elif ok:
        out.update(why="the deferred check passed, but the verdict store was not read again after it",
                   next=f"Look up the verdict again: patches {{name: {json.dumps(name)}}}.")
    else:
        out.update(why="the deferred check failed: %s"
                       % (error or "it returned no verdict"),
                   next="Nothing runs bytes whose check failed: re-apply the patch to judge new bytes.")
    return noted_verdict(res, out)
