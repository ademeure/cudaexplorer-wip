"""Phased recompile: phase A (the source compiled as written) replies early while phase B (split and
identity proof) runs parked; `upgrade` collects phase B and commits it through the shared tail.

`start_phased` also serves the synchronous build as an accelerator: A beside B, replying once.
Whatever it cannot use, it abandons only after the background build has freed the tree.

A phased verify "off" build has no phase A and nothing to prove: its phase B is the verbatim
compile, whose finished artifact is the view the reply carries, and its collect only saves it.

A phased recompile's cooperative stop (serve/op_stop.py) cancels its PhasedBuild, so phase A's and
phase B's compilers die by process group; the start then answers ``stopped_reply`` instead of
abandoning to the plain build. It commits the stop before the first byte it publishes, and until
then holds the views and verdicts phase B publishes on the build's entry.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
import uuid
from typing import Optional, Tuple


from .. import items, nvrtc_path, stages, verify, versions
from ..source_text import SourceNotUtf8, refusal_fields
from . import artifact_slice, build_watch, buildmemo, early_run, inline_sass_build, launch_spec, phase_a_runs
from . import look_measure, op_stop, phased, run_preboot, source_stamps, tree_record
from .op_schema_keys import NO_PROOF_MODES
from ..items import buildlock
from ..items.buildlock import BuildLockHandle
from .plan_infile_layer import build_notes
from .recompile_persist import _inline_slice, artifact_or_error, freshness_fields, persist_artifact
from .recompile_persist import publish_build
from .unroll_view import unroll1_restore_view
from .validate import _OpConfig, _atomic_output, _exc_payload, _ms, _req_name, refuse

Reply = Tuple[int, dict]


def _prewarm_entries(prep: dict) -> None:
    """Warm ``entries.list_global_entries`` on a daemon thread; advisory.

    Parses as the run op will (run/entry.py; the includes, root and defines are in the memo key):
    a tree's include dirs and root, the build's defines. Saves the post-build run 80-100 ms of
    ``resolve``. The parse is in-process libclang, which nothing can stop once it runs, so a
    phased build starts it only once phase A's view is out (:func:`start_held_prewarm`). It is a
    cache keyed by what it read itself (entries._main_identity), so reading later cannot make
    it answer for bytes it did not read.
    """
    src_path, defines = prep["src_path"], prep.get("defines")
    tree = ({"includes": verify.search_dirs(prep.get("includes_abs"), prep.get("project_root")),
             "project_root": prep.get("project_root")} if prep.get("tree_form") else {})

    def _go():
        with contextlib.suppress(Exception):
            from .. import entries
            entries.list_global_entries(src_path, defines=defines, **tree)
    with contextlib.suppress(Exception):
        threading.Thread(target=_go, daemon=True, name="kscope-entries-prewarm").start()


def _prewarm_after_view() -> bool:
    """Whether a phased build holds its run-entries prewarm until phase A's view is out;
    ``KSCOPE_BESIDE_AFTER_A=0`` starts it with the build, as before. The build's dependency scans
    are never held: they start with the request (buildmemo.AsyncDepScan)."""
    return os.environ.get("KSCOPE_BESIDE_AFTER_A", "1").strip().lower() not in ("0", "false", "no", "off")


def start_held_prewarm(prep: Optional[dict], cfg: Optional[_OpConfig] = None) -> None:
    """Start the run-entries prewarm that a phased build held until phase A's view was out, unless
    the build was stopped or a newer edit superseded it (``cfg`` given). Safe to call more than
    once and for a build that held nothing."""
    if prep and prep.pop("entries_held", False) and not (
            cfg is not None and (op_stop.asked(op_stop.of(cfg)) or _superseded(cfg, prep["name"], prep))):
        _prewarm_entries(prep)


#: counters.first_view when no first-view compile ran: the proof's compile of the source as written
#: failed first and is the answer (webui/stagebar.js names the phase_a bucket from it)
FIRST_VIEW_PROOF_ERROR = "proof_compile_error"

#: a collect's upgrade_lost answer when the worker holds no usable parked build of the kernel for the token. It
#: names the ways a build is lost and does not say which one happened, since the worker cannot tell a token
#: it lost from one it never issued
LOST_BUILD_WORDS = (
    "this worker holds no usable phase-A build of this kernel for this token. A worker loses its parked builds "
    "when it is recycled (KERNELSCOPE_OP_FRESH), retired, killed by an op timeout or ends; a parked build is "
    "closed past its 15-minute lifetime or by a newer build of the kernel; and a collect that takes the build "
    "spends its token, unless it answers build_busy with a retry.  Nothing was persisted and nothing is lost: "
    "re-POST /api/recompile WITHOUT 'phased' to build the split + verified artifact synchronously.")


def _split_first_on() -> bool:
    """Split-first: phase A replies with the parts view phase B publishes (``KSCOPE_SPLIT_FIRST=0``)."""
    return os.environ.get("KSCOPE_SPLIT_FIRST", "1").strip().lower() \
        not in ("0", "false", "no", "off")


def _await_parts_view(entry: dict, ceiling_s: float = 3600.0, stop=None):
    """Wait for a published parts view, the original's failed compile, or a finished job without
    either -> ``("ok", view)``, ``("orig_failed", None)``, ``("none", None)`` or ``("timeout", None)``.

    A live job past the ceiling returns timeout: its proof link forbids fallback. The build's own
    ``stop`` ends the wait at once (``"none"``): the stop cancelled the job, which may be inside an
    in-process step no stop can cut short, so its caller answers the stop without it.
    """
    evt = entry.get("parts_evt")
    job = entry.get("job")
    if evt is None or job is None:
        return "none", None
    deadline = time.monotonic() + ceiling_s
    while not evt.wait(0.05):
        if (job.finished.is_set() or op_stop.asked(stop)) and not evt.is_set():
            break
        if time.monotonic() >= deadline:
            if not job.finished.is_set():
                return "timeout", None
            break
    if entry.get("orig_failed"):
        # the proof's original side cannot compile, so no view will come: answer with its error
        return "orig_failed", None
    art = entry.get("parts_art")
    if evt.is_set() and isinstance(art, dict):
        return "ok", art
    return "none", None


def _split_first_tree_record(prep: dict, pipeline):
    """The upgrade's freshness evidence without a phase-A ``-M`` closure: the materialized tree's hashes.

    Weaker (a header outside the tree slips), but every recompile of the name rewrites the tree,
    which is what the check catches; ``complete=False`` says so.
    """
    src = prep["src_path"]
    tdir = os.path.dirname(src)
    skip = (".cubin", ".ptx", ".json", ".tmp", ".o", ".lock")
    paths = [src]
    with contextlib.suppress(OSError):
        for n in sorted(os.listdir(tdir)):
            p = os.path.join(tdir, n)
            if (p != src and os.path.isfile(p) and not n.startswith(".") and not n.endswith(skip)):
                paths.append(p)
    hashes, _bad = pipeline._hash_input_set(paths)
    return pipeline.UnsplitOriginal(
        cubin=None, arch=prep.get("arch", ""), opt="-O3", flags=(),
        hashes=hashes, complete=False,
        reason="split-first: tree content at build start; no phase-A compile ran, so no -M closure exists")


def _parts_publisher(cfg: _OpConfig, prep: dict, entry: dict, verify_state: str):
    """Restore and publish the parts view under the pending build token.

    Stash before signalling; untokened views wait for the phase-A publication.
    """
    fast_path = os.path.join(cfg.data_dir, phased.fast_artifact_file(prep["name"]))

    def _publish(art_i):
        # the view is an accelerator, never a gate
        with contextlib.suppress(Exception):
            # Without the inline-SASS restore this would publish the marked twin as the user's
            # source. A partial view shares its structures with the whole view built after it, and
            # a verbatim build's view is the artifact its collect saves, so each is restored on
            # its own copies.
            own = "partial" in art_i or art_i.get("verbatim") or art_i.get("quick")
            art = inline_sass_build.inline_sass_restore_view(
                prep, _own_copies(art_i) if own else dict(art_i))
            art = unroll1_restore_view(prep, art)
            if "partial" in art:
                art = _trimmed(art, prep.get("fast_sections"))
            art.update({"phase": "parts",
                        # which view this is, so the upgrade can say which one it compared with
                        # the verified artifact and a page adopts that verdict only over that
                        # view (recompile_persist._finish panes_unchanged_view)
                        "view_id": uuid.uuid4().hex[:16],
                        # a collect is still to come: the proof's, or the save of a build that
                        # proves nothing ("off", "quick"); manual mode's side view waits for the
                        # person's verify
                        "upgrade_pending": verify_state == "pending" or verify_state in NO_PROOF_MODES,
                        "verified": False,
                        "verify_state": verify_state,
                        "verify_mode": prep.get("verify_mode", "full")})
            if prep.get("shed"):
                # a busy box made this build verbatim (recompile._shed_if_busy): its view says why, as the saved
                # artifact will (recompile_persist._decide_writes)
                art["shed"] = prep["shed"]
            with _view_lock(entry):
                prev = entry.get("parts_art")
                if "partial" in art and isinstance(prev, dict) and "partial" not in prev:
                    return          # a partial view never follows the whole one
                if art.get("preview") and isinstance(prev, dict) and not prev.get("preview"):
                    return          # nor NVRTC's preview nvcc's view (nvrtc_preview.py)
                # consumers must match it to their own token: stale views linger
                art["upgrade_token"] = entry.get("token")
                # Stash first: the phase-A fast-view write races this one and its re-publish guard
                # reads entry["parts_art"]. A view published before the token exists is stashed but
                # not written (no client could match it); the post-park re-publish delivers it.
                entry["parts_art"] = art
                # park keeps a copy of the entry, which shares this box: the upgrade reads the
                # newest view from it, never a partial one the whole view replaced, and the partial
                # one apart, because a page may hold its slice (recompile_persist._first_view)
                views = entry.setdefault("views", {})
                views["parts"] = art
                if "partial" in art:
                    views["partial"] = art
                if art.get("preview"):
                    # a page may show NVRTC's rows: the upgrade then claims no unchanged panes
                    # (recompile_persist._panes_verdict)
                    views["preview_published"] = True
                evt = entry.get("parts_evt")
                if evt is not None:
                    evt.set()           # split-first: the phase-A reply waits here
                # Before the commit a view is only stashed, even under the early run's preset
                # token: a build its stop reaches must leave the last build's view in place, and
                # the park writes the newest one (_PhasedStart.commit).
                if (art.get("upgrade_token") and not entry.get("view_closed")
                        and not entry.get("hold_views")):
                    _write_view_current(cfg, prep, fast_path, art)
    return _publish


def _write_view_current(cfg: _OpConfig, prep: dict, fast_path: str, art: dict) -> None:
    """Phase B's view, written while its build is still the current one: no newer edit of the
    kernel was admitted since (the supersede stamp). The check and the write are one step under
    the stamp's own short lock (phased.supersede_locked), which a newer edit's stamp takes too, in
    any process: so a view is written either before a newer stamp, and that newer build's view
    lands after it, or not at all. It takes no kernel lock: the upgrade that collects this build
    holds that lock from moments after phase A's reply, so a view that waited for it, or gave up
    on it, would never be shown. No delete runs under it either, since phase B
    holds the kernel's family for as long as it runs (items.heads.carried)."""
    seq = prep.get("supersede_seq")
    with phased.supersede_locked(cfg.workdir, prep["name"]):
        if isinstance(seq, int) and phased.read_supersede(cfg.workdir, prep["name"]) > seq:
            return
        _write_fast_view(fast_path, art)


def _orig_failed_signal(entry: dict):
    """The callback phase B fires once its original-side compile failed: wake the split-first wait."""
    def _signal():
        entry["orig_failed"] = True
        evt = entry.get("parts_evt")
        if evt is not None:
            evt.set()
    return _signal


def _verdict_signal(name: str, entry: dict, box: dict):
    """The callback phase B fires the moment its identity proof returns: keep the verdict on the
    build and tell a page holding build_watch now, once the build has its token (_park tells one
    that came first)."""
    def _signal(verdict: dict):
        box.update(verdict)
        if not entry.get("hold_views"):     # held until the commit, then _park tells it
            _tell_verdict(name, entry.get("token"), box)
    return _signal


def _tell_verdict(name: str, token, box) -> None:
    if box and isinstance(token, str) and token:
        build_watch.announce("verdict", dict(box, name=name, token=token))


def _view_lock(entry: dict):
    """Orders the fast-view writes of one build: the token, the stash and the file change together."""
    return entry.setdefault("view_lock", threading.Lock())


def _trimmed(view: dict, keep) -> dict:
    """The view of the shown function alone cut to the sections its client shows (``fast_sections``):
    the rest are named in ``partial.sections_omitted``, as an artifact slice names them, and the
    client reads them once the build is saved. A megakernel's view of one function was 20 MB."""
    if keep is None:
        return view
    keep = set(keep)
    v = dict(view)
    omit = set((v.get("partial") or {}).get("sections_omitted") or [])
    fns = {}
    for fn, row in (v.get("functions") or {}).items():
        if isinstance(row, dict):
            omit |= {k for k in row if k in artifact_slice.FN_SECTIONS and k not in keep}
            row = {k: x for k, x in row.items() if k not in artifact_slice.FN_SECTIONS or k in keep}
        fns[fn] = row
    v["functions"] = fns
    for k in artifact_slice.GLOBAL_SECTIONS:
        if k in v and k not in keep:
            omit.add(k)
            del v[k]
    v["partial"] = dict(v["partial"], sections_omitted=sorted(omit))
    return v


def _own_copies(view: dict) -> dict:
    """A view with its own copies of what its restores (inline SASS, unroll) rewrite in place: the
    parts, the files, the notes, and each function's SASS rows (their part links) and register-map
    bindings. A partial view shares the rest with the whole view built after it, and a verbatim
    build's view with the artifact its collect saves; the restores of those must find these
    untouched."""
    v = dict(view)
    for key in ("parts", "files"):
        if isinstance(v.get(key), list):
            v[key] = [_dict_copy(x) for x in v[key]]
    if isinstance(v.get("notes"), list):
        v["notes"] = list(v["notes"])
    if isinstance(v.get("functions"), dict):
        v["functions"] = {fn: _own_row(row) for fn, row in v["functions"].items()}
    return v


def _own_row(row):
    """A function's row with its own SASS rows and register-map bindings (:func:`_own_copies`)."""
    if not isinstance(row, dict):
        return row
    row = dict(row)
    if isinstance(row.get("split_insns"), list):
        row["split_insns"] = [_dict_copy(r) for r in row["split_insns"]]
    regmap = row.get("register_map")
    if isinstance(regmap, dict) and isinstance(regmap.get("bindings"), list):
        row["register_map"] = dict(regmap, bindings=[_dict_copy(b) for b in regmap["bindings"]])
    return row


def _dict_copy(x):
    return dict(x) if isinstance(x, dict) else x


def _parts_first(prep: dict) -> Optional[str]:
    """The function the client shows, which the first parts view may hold alone (``fast_function``).

    Never under an unroll build, whose restore also remaps the parts and was not proven against a
    partial view."""
    fn = prep.get("fast_function")
    if not isinstance(fn, str) or not fn or (prep.get("unroll1") or {}).get("enabled"):
        return None
    return fn


class _Abandon(Exception):
    """The fast path cannot be used; the start abandons it."""


class _Superseded(Exception):
    """A newer edit stopped a verbatim build's phase B before its view: the start answers so."""


def _superseded(cfg: _OpConfig, name: str, prep: dict) -> bool:
    """Whether a newer edit of ``name`` was admitted since this build read its supersede stamp."""
    seq = (prep or {}).get("supersede_seq")
    return isinstance(seq, int) and phased.read_supersede(cfg.workdir, name) > seq


def _superseded_reply(name: str) -> Reply:
    return 200, {"ok": False, "stage": "cancelled", "name": name, "reason": "superseded",
                 "error": f"a newer edit of {name!r} superseded this build before it answered, so "
                          "nothing was published: the newer build answers for the current source"}


class _PhasedStart:
    """One phased build in flight: its PhasedBuild, the entry phase B and the parked token share,
    and the way out when the fast path cannot answer. ``stop``: the op's cooperative stop, which
    cancels the build (op_stop.of; None for any op the serve does not ask)."""

    def __init__(self, cfg: _OpConfig, prep: dict, synchronous: bool,
                 stop: Optional[op_stop.OpStop] = None):
        self.cfg, self.prep, self.synchronous = cfg, prep, synchronous
        self.stop = stop
        self.name = prep["name"]
        # verify "off" or "quick": phase B is the build itself and its artifact the view (_start_phase_b)
        self.no_proof = prep.get("verify_mode") in NO_PROOF_MODES
        self.pb = None
        self.entry: Optional[dict] = None
        # what the first answer came from, for the build profile, when not the view's own compile
        self.first_view: Optional[str] = None

    def stop_asked(self) -> bool:
        return op_stop.asked(self.stop)

    def commit(self) -> bool:
        """The last checkpoint before the build publishes -> False when a stop came first. Until
        it, the views and verdicts phase B publishes are only kept on the entry (``hold_views``);
        from it they go out, the park writing the newest view."""
        if self.stop is None:
            return True
        if not self.stop.commit():
            return False
        if isinstance(self.entry, dict):
            with _view_lock(self.entry):
                self.entry["hold_views"] = False
        return True

    def stopped(self) -> Reply:
        """The answer once a stop reached this build before its commit: no view, no park and no
        fallback build. The stop cancelled the PhasedBuild, so its compilers die. The compiles
        phase A left running and prepare's scans are joined here (one that will not end makes the
        answer :func:`stuck_reply`, and the canceller kills the worker). Phase B gets a short join
        and may linger past the answer (see below), and an early run that has not filed files
        nothing. The build published nothing (``hold_views``), so the last build's fast view stays
        as it was."""
        entry = self.entry if isinstance(self.entry, dict) else None
        if entry is not None:
            er = entry.get("early_run")
            if er is not None:
                er.abort()
            with _view_lock(entry):
                entry["view_closed"] = True
        # first, since what phase A left running reads through the proof link close_entry releases
        left = _left_running(None, self.pb)
        if left is not None:
            return stuck_reply(self.stop, self.name, left)
        # Phase B's compilers died with the stop, but its thread may be inside an in-process
        # libclang parse (a toolkit PCH build) that no stop can cut short, and on a loaded box that
        # outlasted the cancel's grace, so the warm worker was killed for nothing. It ends
        # at its next checkpoint, when close_entry's close finishes (unlink_when_done) and its proof
        # link goes, and the next build's stop_name waits for it before touching the tree. One that
        # never ends gets the worker replaced (phased.stopped_overdue).
        if not phased.close_entry(entry or {"pb": self.pb}, timeout=_PHASE_B_STOP_JOIN_S):
            phased.linger(entry or {})
        return stopped_reply(self.stop, self.name, self.prep)

    def _busy(self) -> Reply:
        path = "fast error path" if self.synchronous else "fast path"
        return 409, {
            "ok": False, "stage": "build_busy", "name": self.name, "retry": True,
            "error": f"the {path} could not be used and its background split+verify of {self.name!r} did not "
                     "stop when asked, so the ordinary build cannot have the working tree yet — retry in a "
                     "moment"}

    def abandon(self) -> Optional[Reply]:
        """None: the tree is free, run the synchronous build. Otherwise the reply: falling through
        while a phase B still owns the tree is the two-builds-one-tree state. A build its stop
        reached never falls through: it answers :meth:`stopped`."""
        if self.stop_asked():
            return self.stopped()
        er = self.entry.get("early_run") if isinstance(self.entry, dict) else None
        if er is not None:
            er.abort()            # this build will not answer: file nothing
        if phased.close_entry(self.entry or {"pb": self.pb}):
            return None
        return self._busy()

    def launch(self, PhasedBuild, kw: dict, pipeline, t0: float):
        """Start phase B beside phase A and produce the first view -> ``(art, split_first)``."""
        prep, cfg = self.prep, self.cfg
        manual = prep.get("verify_mode") == "manual"
        self.pb = pb = PhasedBuild(prep["src_path"], **kw)
        if self.stop is not None:
            # a stop cancels both phases: their compilers die by process group, their checkpoints raise
            self.stop.on_stop(pb.request_cancel)
            if self.stop.is_set():
                raise _Abandon("a cancel stopped the build before it started")
        if self.synchronous or not _prewarm_after_view():
            _prewarm_entries(prep)
        else:
            prep["entries_held"] = True       # until phase A's view is out (start_held_prewarm)
        # Phase B stops at its next checkpoint once a newer edit is admitted. Not in the sync flow,
        # whose cancel would fall through to a full rebuild of the same stale source.
        seq = prep.get("supersede_seq")
        if not self.synchronous and isinstance(seq, int) and phased.supersede_enabled():
            pb.external_cancel = (lambda w=cfg.workdir, n=self.name, s=seq: phased.read_supersede(w, n) > s)
        # The scan the memo key paid for; on the deferred route a callable the pipeline's wave
        # joins inside its own pool, keeping one scan per request.
        holder = prep.get("deps_async")
        pb.deps_hint = (lambda h=holder: h.result().hint) if holder is not None \
            else prep.get("deps_hint")
        self.entry = entry = {"pb": pb, "name": self.name, "prep": prep, "workdir": cfg.workdir,
                              "view_lock": threading.Lock(), "views": {},
                              # a build a stop can reach publishes nothing before its commit
                              "hold_views": self.stop is not None}
        # the armed run starts the moment either phase compiles the original (serve/early_run.py)
        if not self.synchronous and not manual:
            er = early_run.attach(cfg, prep, entry, t0)
            if er is not None and self.stop is not None:
                self._guard_early_run(pb, er)
        split_first = self._start_phase_b(manual)
        art = None
        if split_first:
            # the tree record replaces phase A's content record as the upgrade's freshness
            # evidence; without it tree_matches_phase_a would be vacuous
            entry["tree_record"] = _split_first_tree_record(prep, pipeline)
            state, art = _await_parts_view(entry, stop=self.stop)
            if state == "timeout":
                raise _Abandon("a live phase B owns the proof link; phase A beside it would share it")
            if state == "orig_failed":
                # Phase B's original-side compile ran phase A's argv and failed: that is phase A's
                # answer, so phase A does not compile the source a second time.
                failed = getattr(pb, "original_failure", None)
                art = failed() if callable(failed) else None
                if isinstance(art, dict):
                    self.first_view = FIRST_VIEW_PROOF_ERROR
                    return art, False
        if self.no_proof:
            return self._verbatim_view(art), True
        if art is None:
            split_first = False
            if self.stop_asked():
                # phase B ended on the stop without a view: no phase A compile to start and kill
                raise _Abandon("a cancel stopped the build")
            job = entry.get("job")
            if (not self.synchronous and job is not None and job.stopped_by_cancel
                    and _superseded(cfg, self.name, prep)):
                # a newer edit's stamp stopped phase B: no phase A compiles the stale source, so the
                # newer build gets the worker and the CPUs now
                raise _Superseded()
            art = pb.phase_a()
        return art, split_first

    def _verbatim_view(self, view: Optional[dict]) -> dict:
        """A verbatim build's view, its finished artifact, once the phase B that published it has
        ended, so nothing of the build runs after the reply. With no view there is no phase A to
        fall back to: a stop answers as a stop (_Abandon, then :meth:`stopped`), a newer edit as
        a supersede (_Superseded), and anything else falls through to the plain verbatim build."""
        job = self.entry.get("job")
        if view is not None:
            job.finished.wait()         # it ends as it hands the view over
            # the build profile's words for this first view: the source as written
            self.first_view = phased.PHASE_UNSPLIT
            return view
        if self.stop_asked():
            raise _Abandon("a cancel stopped the build")
        if job is not None and job.stopped_by_cancel and _superseded(self.cfg, self.name, self.prep):
            raise _Superseded()
        raise _Abandon("the verbatim build ended without its view")

    def _guard_early_run(self, pb, er) -> None:
        """The early run is a GPU dispatch a stop cannot take back: it starts only while no stop
        was asked, and while it runs the stop is refused, so the cancel kills the worker as it
        did before cooperative stops, which also cuts the dispatch's client side."""
        fire, stop = pb.on_orig_cubin, self.stop

        def on_cubin(path, fire=fire):
            stop.hold_off(lambda: fire(path), lambda: er.started.is_set() and not er.done.is_set())
        pb.on_orig_cubin = on_cubin

    def _start_phase_b(self, manual: bool) -> bool:
        """Phase B starts first, beside phase A, and waits for A's cubin only where it would compile
        its own, so the pair costs about one build -> whether phase A is skipped (split-first)."""
        pb, entry = self.pb, self.entry
        if self.synchronous:
            if phased.start_phase_b(entry) is None:
                raise _Abandon("phase B did not start")
            return False
        if self.no_proof:
            # Verify "off" or "quick": phase B is nvcc's compile of the source as written (and
            # quick's one split compile), with nothing to prove. The reply waits for its finished
            # artifact, which it publishes as the view (PhasedBuild.phase_b), and a compile that
            # fails answers as split-first's original side does. The collect only saves it.
            entry["parts_evt"] = threading.Event()
            pb.on_parts_view = _parts_publisher(self.cfg, self.prep, entry, self.prep["verify_mode"])
            pb.on_orig_failed = _orig_failed_signal(entry)
            phased.start_phase_b(entry, expect_a=False)
            return True
        if manual:
            # Manual mode starts no phase B: a cancellable side build publishes the view badged
            # "unverified", and the real phase B joins it when the upgrade collects. Phase A runs
            # beside it, and each takes phase A's original when it passes the adoption's checks.
            # The side build compiles nothing until phase A has recorded its compile or ended, or it
            # is cancelled or superseded, then compiles its split through the proof link when the
            # link is free and the proof could take that compile (verify.LinkedSplit).
            if callable(getattr(pb, "expect_phase_a", None)):
                pb.expect_phase_a()
            with contextlib.suppress(Exception):
                if callable(getattr(pb, "phase_b_view", None)):
                    # on the entry, so whatever closes the build stops this compile first
                    entry["side"] = phased.BackgroundPhaseB(
                        pb, self.name, publish_view=_parts_publisher(
                            self.cfg, self.prep, entry, "unverified")).start()
            return False
        split_first = _split_first_on() and callable(getattr(pb, "no_phase_a", None))
        # early parts, badged "identity pending" until the proof lands
        entry["parts_evt"] = threading.Event()
        pb.on_parts_view = _parts_publisher(self.cfg, self.prep, entry, "pending")
        # the proof's verdict reaches the page as it returns, not when the upgrade collects
        pb.on_verdict = _verdict_signal(self.name, entry, entry.setdefault("verdict", {}))
        if split_first:
            # the phase-A reply waits for the first view, so it may hold the shown function alone
            pb.parts_first = _parts_first(self.prep)
            # or NVRTC's preview of the split, which nvcc's view checks and replaces (nvrtc_preview.py);
            # not in slice mode, whose page keeps the slice it drew on the verdict's word alone
            pb.preview = not self.prep.get("inline_slice")
            # and for the original's failed compile, the first proof that the source does not
            # compile, which wakes it while the parse is still running
            pb.on_orig_failed = _orig_failed_signal(entry)
        phased.start_phase_b(entry, expect_a=not split_first)
        return split_first


def start_phased(cfg: _OpConfig, prep: dict, pipeline, t0: float,
                 want_ptx: bool = True,
                 lk: Optional[BuildLockHandle] = None,
                 _synchronous: bool = False,
                 stop: Optional[op_stop.OpStop] = None
                 ) -> Optional[Tuple[int, dict]]:
    """Own A beside B through verified collection or pending publication.

    B starts first and adopts A where possible; want_ptx=False changes only A. Synchronous callers
    collect B without early-run, parts or supersede publishers. Manual verification publishes an
    independently cancellable view, then waits for the upgrade request to run proof. None permits
    the plain build only after the abandoned job freed its tree. Compile failures defer flock
    release until cleanup; publication commits the fast view, token and gate before the reply.
    ``stop`` (a phased recompile's, serve/op_stop.py) cancels the build; once it is asked the start
    answers the stopped reply, and it is committed before the first byte the start publishes.
    A verify "off" build (``prep["verify_mode"]``) replies with its finished verbatim artifact as
    the view, and its upgrade only saves it (_PhasedStart._start_phase_b).
    """
    PhasedBuild = getattr(pipeline, "PhasedBuild", None)
    if PhasedBuild is None or (_synchronous and not phased.eager_enabled()):
        return None
    try:
        return _start_phased(cfg, prep, pipeline, t0, want_ptx, lk, _synchronous, stop, PhasedBuild)
    finally:
        # phase A's view is out, or the start ended without one: the held prewarm may start
        start_held_prewarm(prep, cfg)


def _start_phased(cfg: _OpConfig, prep: dict, pipeline, t0: float, want_ptx: bool,
                  lk: Optional[BuildLockHandle], _synchronous: bool, stop: Optional[op_stop.OpStop],
                  PhasedBuild) -> Optional[Tuple[int, dict]]:
    # the idle parked entry's memo scope must not outlive its build
    phased.drop_name(prep["name"])
    kw = _phase_a_kwargs(prep, want_ptx)
    run = _PhasedStart(cfg, prep, _synchronous, stop)
    try:
        # phase A's own span: it is the compile the editor waits on (it overlaps phase_b)
        with stages.span("phase_a"):
            try:
                art, split_first = run.launch(PhasedBuild, kw, pipeline, t0)
            except _Abandon:
                return run.abandon()    # in the span: the phase B it may join belongs to this wait
            except _Superseded:
                # no phase A or plain build compiles the stale source again; a stop still wins
                return run.abandon() or _superseded_reply(run.name)
    except SourceNotUtf8 as e:
        # A compile failed on a project file that is not UTF-8 (pipeline.not_utf8_in_failure): the
        # refusal by name is the answer, not nvcc's words for the byte. It answers at once, as a
        # compile error does: phase B is cancelled without waiting, and the flock goes with the
        # cleanup (abandon would wait for phase B, and turn into build_busy past that wait).
        if run.stop_asked():
            return run.stopped()
        er = run.entry.get("early_run") if isinstance(run.entry, dict) else None
        if er is not None:
            er.abort()
        phased.close_entry_async(run.entry or ({"pb": run.pb} if run.pb is not None else None),
                                 then=(lk.defer_unlock() if lk is not None else None))
        return 200, {"ok": False, "stage": "pipeline", "error": str(e), **refusal_fields(e)}
    except Exception:
        return run.abandon()
    elapsed_ms = _ms(t0)
    # which compile phase A's view came from: the build profile's critical path cuts at it
    stages.note(first_view=run.first_view or ("split" if split_first else "unsplit"))
    if split_first:
        # the publisher already restored the view and only publishes a compiled split
        if art.get("phase") != "parts" or not art.get("compiled", False):
            return run.abandon()
    elif not isinstance(art, dict) or art.get("phase") != phased.PHASE_UNSPLIT:
        # an artifact that does not say it is unproven must not pass for a verified one
        return run.abandon()
    else:
        art = unroll1_restore_view(prep, inline_sass_build.inline_sass_restore_view(prep, art))
    if not run.commit():
        return run.stopped()        # the stop came first: this build publishes nothing
    if not art.get("compiled", False):
        # The user's source does not compile. Phase B is cancelled without waiting (the reply must
        # not queue behind it); stop_name joins it before the next build, and the flock travels
        # with the cleanup. An early run this build started files nothing: no build will answer it.
        er = run.entry.get("early_run") if isinstance(run.entry, dict) else None
        if er is not None:
            er.abort()
        phased.close_entry_async(run.entry, then=(lk.defer_unlock() if lk is not None else None))
        return artifact_or_error(art, elapsed_ms, cfg, prep)[1]
    if _synchronous:
        return _collect_now(run, t0)
    if not split_first and prep.get("verify_mode") == "manual":
        # A manual build's first view stays on screen until the person asks for the proof, so it names its mode as its
        # parts view does (_parts_publisher). The page's Split mode follow reads it (liveedit.js followSplitMode), and
        # took a view without it for a full build, so it built again. A copy, as the view may share its dicts.
        art = dict(art, verify_mode="manual")
    return _park(run, art, split_first, elapsed_ms, t0)


def _phase_a_kwargs(prep: dict, want_ptx: bool) -> dict:
    """The build keywords, all of which PhasedBuild takes: an unknown one raises TypeError there."""
    kw = dict(prep["build_kw"])
    # phase-A only and not in build_kw: it is what phase A may skip, not what to build
    if not want_ptx:
        kw["want_ptx"] = False
    if prep.get("verify_mode") in NO_PROOF_MODES:
        # phase B is the build itself (PhasedBuild.phase_b)
        kw[NO_PROOF_MODES[prep["verify_mode"]]] = True
    return kw


def _collect_now(run: _PhasedStart, t0: float) -> Reply:
    """The synchronous build: collect phase B (a collect, not a second build) and commit it."""
    try:
        return _collect_and_persist(run, t0)
    finally:
        # every path above closed the entry synchronously, so nothing reads it after this
        phased.release_entry(run.entry)


def _collect_and_persist(run: _PhasedStart, t0: float) -> Reply:
    try:
        with stages.span("phase_b"):
            art, _build_ms, _waited = run.entry["job"].collect()
    except ValueError as e:
        # deterministic: the plain build would raise the same words
        phased.close_entry(run.entry)
        return 200, {"ok": False, "stage": "pipeline", "error": str(e), **refusal_fields(e)}
    except phased.StillRunning as e:
        # only past the internal ceiling; the op timeout normally kills the worker first
        phased.close_entry(run.entry)
        return 200, {"ok": False, "stage": "upgrade_wait", "name": run.name, "error": str(e)}
    except Exception:
        # the accelerator failing, not the user's input: free the tree and build plainly
        return run.abandon()
    try:
        elapsed_ms = _ms(t0)
        art, err = artifact_or_error(art, elapsed_ms, run.cfg, run.prep)
        if err is not None:
            return err
        with stages.span(stages.PERSIST):
            return persist_artifact(run.cfg, run.prep, art, elapsed_ms)
    finally:
        # Persistence consumes the dependency readers before they can be retired.
        phased.close_entry(run.entry)


def _park(run: _PhasedStart, art: dict, split_first: bool, elapsed_ms: int, t0: float) -> Reply:
    """Publish the fast view, park the build, arm the gate, then reply with phase A.

    Order matters: a fast view shown while the gate is down is the dangerous state, and the group
    rolls back together on failure.
    """
    cfg, prep, name, entry = run.cfg, run.prep, run.name, run.entry
    fast_file = phased.fast_artifact_file(name)
    fast_path = os.path.join(cfg.data_dir, fast_file)
    tok = view_bytes = sliced = None
    t_write = time.monotonic()
    # slice mode: the reply carries the shown function's slice of the view, not the view
    want_slice = prep.get("inline_artifact") and prep.get("inline_slice")
    try:
        # The build's first write to the data dir. A kernel exists only while it holds its
        # incarnation, so a first build claims one here (items.heads.claim), under its maker's
        # lock, before its fast view lands; the upgrade's picker row binds to it later. Phase B's
        # views and a delete judge the kernel by it from now on.
        items.heads.claim(cfg.data_dir, name)
        # Split-first parks first so the view carries its real token; phase A's view is written
        # first and the token is stamped into a parts view that lands, so a client cannot apply a
        # stale one.
        if not split_first:
            with stages.span("reply:view_write"):
                _write_fast_view(fast_path, art)
            write_ms = _ms(t_write)
        entry["phase_a_ms"] = elapsed_ms
        # Minted outside the lock, because park may join evicted builds while this build's
        # publisher waits for it. A view published before the token only stashes itself, and the
        # locked write below picks it up; one published after the token writes itself.
        with stages.span("reply:park"):
            tok = entry["token"] = phased.park(entry)
        _tell_verdict(name, tok, entry.get("verdict"))
        with stages.span("reply:view_write"), _view_lock(entry):
            if split_first:
                # The newest view, since the whole one may have landed after a partial one. A copy:
                # stamping the shared dict would arm the publisher's late write against this
                # thread's rollback.
                cur = entry.get("parts_art")
                art = dict(cur if isinstance(cur, dict) else art, upgrade_token=tok)
                view_bytes = _write_fast_view(fast_path, art)
                write_ms = _ms(t_write)
            elif isinstance(entry.get("parts_art"), dict):
                # the parts view landed and the phase-A write buried it: restamp and put it back
                entry["parts_art"]["upgrade_token"] = tok
                _write_fast_view(fast_path, entry["parts_art"])
            if want_slice:
                # under the lock, so the slice's generation names the file that holds what it cut; a
                # view that replaces it later is announced on build_watch, as with fast_view
                held = art if split_first or not isinstance(entry.get("parts_art"), dict) \
                    else entry["parts_art"]
                sliced = _inline_slice(cfg, fast_file, held, prep["inline_slice"], key="fast_slice",
                                       sorted_file=False)
        with stages.span("reply:pending"):
            from ..pipeline import phase_a_cubin_path     # imported late, as the build is
            cubin = phase_a_cubin_path(prep["src_path"], prep["build_workdir"],
                                       prep.get("tree_form", False))
            phased.write_pending(cfg.workdir, name, _pending_marker(cfg, prep, name, tok, fast_file,
                                                                   cubin))
    except Exception as e:
        with _view_lock(entry):
            entry["view_closed"] = True     # a late parts view must not rewrite the file removed here
        if tok:
            phased.take(tok)
        with contextlib.suppress(OSError):
            os.unlink(fast_path)
        if isinstance(e, source_stamps.SavedDuringBuild):
            # a save landed while phase A compiled: the refusal is the answer, never a fallback
            # build, which would compile the saved text under this request's name, nor the busy or
            # stopped reply of the abandon, which would hide that the save was kept
            run.abandon()
            return e.reply
        return run.abandon()
    reply = _phase_a_reply(run, art, split_first, tok, fast_file, elapsed_ms, write_ms, t0, sliced)
    if split_first and "partial" in art:
        # the size of the partial file this reply describes: a poll whose HEAD still shows it can
        # skip the download, and any other size means the whole view replaced it
        reply["fast_view_bytes"] = view_bytes
    pb_cubin = getattr(run.pb, "_cubin", "")
    with stages.span("reply:publish"):
        publish_build(prep, reply, fast_file, prep.get("memo_state", "off"), None,
                      pb_cubin if os.path.isfile(pb_cubin) else None, upgrade_token=tok)
    return 200, reply


def _write_fast_view(path: str, art: dict) -> int:
    """Write the view -> the bytes written (json.dumps writes ASCII, so characters are bytes). A
    whole parts view under a token is announced, so a page that holds build_watch gets it now."""
    data = json.dumps(art)
    with _atomic_output(path, fsync=False) as f:
        f.write(data)
    tok = art.get("upgrade_token")
    if tok and art.get("phase") == "parts" and "partial" not in art:
        build_watch.announce("view", {"name": os.path.basename(path)[:-len(phased.FAST_SUFFIX)],
                                      "token": tok, "bytes": len(data)})
    return len(data)


def _inline_sass_blocks(prep: dict) -> int:
    """The inline-SASS blocks the build's prepass counted (serve/inline_sass_build.py), 0 with none."""
    return int((prep.get("inline_sass") or {}).get("blocks") or 0)


def _pending_marker(cfg: _OpConfig, prep: dict, name: str, tok, fast_file: str, cubin: str) -> dict:
    rec = {
        "token": tok, "fast_artifact": fast_file, "arch": prep["arch"],
        "source_path": prep["src_path"], "pid": os.getpid(),
        "verify_mode": prep.get("verify_mode", "full"),
        # /api/cancel lets an agent stop an idle lane's phase B only when this names it
        "actor": cfg.actor,
        # the live manifest store still describes the previous build
        "inline_sass_blocks": _inline_sass_blocks(prep),
        # and the version of record another build's settings: a run of this cubin reads these
        "build": buildmemo.prep_build(prep),
        # where phase A wrote its cubin, which a pending run runs
        "phase_a_cubin": cubin}
    # the build's #plan blocks, which a pending run reads in place of the committed ones (serve/run/
    # resolve._pending_blocks); kept also when there are none, so the old ones do not stand for them
    from .plan_infile_layer import pack_layers
    from .plan_names import infile_path
    if prep.get("infile_plans") or os.path.lexists(infile_path(os.path.join(cfg.workdir, name, "plans"))):
        # each block once (plan_infile_layer.pack_layers), as the sidecar keeps them
        rec["infile_plans"] = pack_layers(prep.get("infile_plans") or {})
    # Only a sha proves the published phase-A cubin is this build's: a superseding publisher can
    # replace the file while this marker stands.
    try:
        with open(cubin, "rb") as f:
            rec["cubin_sha256"] = hashlib.sha256(f.read()).hexdigest()
    except OSError:
        pass                # no cubin published: the run refuses anyway
    # what the finished build's index row will say, which freshness reads, so a run of this cubin
    # is refused once a finished build of it would be out of date (staleness.refusal)
    # The record and its tree record name one build: by its cubin's sha, or by its token when it
    # published no cubin.
    build = rec.get("cubin_sha256") or f"phase-a:{tok}"
    with source_stamps.lock(cfg, name):
        # read under the source lock while the build's sources are still its own, so a save
        # landing in the window is never taken for the text phase A compiled
        saved = source_stamps.saved(cfg, prep)
        if saved is not None:
            raise source_stamps.SavedDuringBuild(saved)
        rec["record"] = dict(freshness_fields(cfg, prep), cubin_sha256=build)
        # what a rebuild after a lost upgrade checks (_fallback_of, source_stamps.fallback_refusal)
        rec["source_stamps"] = source_stamps.marker_stamps(prep)
        proj = prep.get("project_of")
        if proj:
            # a project target's: what its finished index row will say too
            # (project2._stamp_project_build)
            rec.update(project=proj["project"], target=proj["target"])
            rec["record"].update(built_revision=proj["revision"], nvcc_flags=prep.get("nvcc_flags"),
                                 unroll_mode=(prep.get("unroll1") or {}).get("mode"))
        _tree_into_marker(prep, rec, build)
    return rec


def _tree_into_marker(prep: dict, rec: dict, build: str) -> None:
    """The source record a run of phase A's cubin is held to, in the marker ``rec``."""
    if prep.get("tree_form"):
        with contextlib.suppress(OSError):   # no tree record: the one on disk, which fails closed
            rec["record"]["tree"] = {"cubin_sha256": build,
                                     "files": tree_record.digest(prep["project_root"])}
    else:
        known = _beside_known(prep)
        if known is not None:
            # the headers phase A's compile read beside its source, which a run of its cubin is held
            # to as a finished build's is (staleness._pending_reasons)
            rec["record"]["source_record"] = {"source": os.path.basename(prep["src_path"]), **known}


def _beside_known(prep: dict) -> Optional[dict]:
    """What a run in the window is held to beyond the source, when it is known without waiting:
    ``{"beside": {relpath: sha256}}`` from the memo's rows or the record's own scan once finished,
    or ``{"refuse": why}`` when a file beside the source changed while the build ran, as a finished
    build's record says. Else None, and the run is held to the source alone, as it once always was,
    because phase A never waits for the scan."""
    scan = prep.get("beside_scan")
    if scan is not None and not scan.join(0):
        return None
    from .recompile_persist import _files_beside
    try:
        beside, why = _files_beside(prep)
    except OSError:     # a file the scan named went before it was read: as unknown, never a raise
        return None
    if why is None:
        return {"beside": beside}
    return {"refuse": why} if tree_record.about_beside(why) else None


def _phase_a_reply(run: _PhasedStart, art: dict, split_first: bool, tok, fast_file: str,
                   elapsed_ms: int, write_ms: int, t0: float, sliced: Optional[dict] = None) -> dict:
    prep, name, entry = run.prep, run.name, run.entry
    early = entry.get("early_run")
    return {
        "ok": True, "stage": phased.STAGE_PHASE_A,
        "phase": "parts" if split_first else phased.PHASE_UNSPLIT,
        "upgrade_pending": True,
        # the armed run's result if it landed; else collected with sassrun {phase_a, early_run_token}
        "early_run": (early.reply_block() if early is not None
                      else ({"state": "off", "why": entry["early_run_why"]}
                            if entry.get("early_run_why")
                            and prep.get("early_run") is not None else None)),
        # manual: the client must not auto-dispatch the upgrade
        "verify_mode": prep.get("verify_mode", "full"),
        "upgrade_auto": prep.get("verify_mode") != "manual",
        # why a busy box made a requested proof an "off" build (recompile._shed_if_busy), as the saved build says
        **({"shed": prep["shed"]} if prep.get("shed") else {}),
        # No "artifact" key: phase A produced none, and reading one would hand the client the
        # previous generation as this build.
        "fast_artifact": fast_file,
        "artifact_final": f"{name}.json",
        "upgrade_token": tok,
        # GET /api/build_watch pushes this build's whole view and its verdict (serve/build_watch.py)
        "build_watch": build_watch.PROTOCOL,
        # server-side first-paint breakdown (pipeline stages overlap, so they do not sum)
        "phase_a_stages": dict(
            (getattr(run.pb, "phase_a_stages", None) or {}),
            prepare_ms=prep.get("prepare_ms"),
            fast_write_ms=write_ms,
            build_ms=elapsed_ms,
            op_total_ms=_ms(t0)),
        "name": name, "arch": prep["arch"], "elapsed_ms": elapsed_ms,
        "math": launch_spec.math_record(prep.get("nvcc_flags")),
        "compiler": nvrtc_path.build_record(prep["src_path"]),
        # the view is NVRTC's preview, which nvcc's whole view checks and replaces (nvrtc_preview.py)
        **({"preview": art["preview"]} if art.get("preview") else {}),
        "verified": False, "identical": None,
        "parse_mode": art.get("parse_mode", ""),
        "stmts_transformed": art.get("stmts_transformed", 0),
        "notes": art.get("notes", []),
        "source_path": prep["src_path"],
        "cubin": None,       # no split cubin yet: the edit ops stay unavailable
        # the page sends its Run only after the inline patch when this is above 0 (liveinline.js
        # inlineSassBlocks), as the serve carries its boot (run_preboot.answered); said here as well as in
        # the view, because a slice the serve could not cut comes with no view (fast_slice_error)
        "inline_sass_blocks": _inline_sass_blocks(prep),
        # opt-in: spares the GET of data/<name>.fast.json (still written first for older clients);
        # with inline_slice, only the shown function's slice of it (fast_slice or fast_slice_error)
        **(sliced if sliced is not None else {"fast_view": art} if prep.get("inline_artifact") else {}),
        **prep["extra"],
        # what the build's #plan blocks say, as the finished build's reply says it
        **build_notes(prep),
    }


# ── /api/recompile_upgrade ───────────────────────────────────────────────────

def upgrade(cfg: _OpConfig, body: dict, publish=None) -> Tuple[int, dict]:
    """Collect phase B for a parked phase-A build and commit it through the same transactional tail.

    Refused, with nothing persisted, when the working tree is no longer the one phase A compiled.
    The reply adds ``phase: "verified"`` and ``upgraded: true``; failures carry
    ``fallback: "recompile"``. A verbatim (verify "off") build's phase B ended before its reply, so
    its collect only saves that artifact, and a save that fails answers here as any collect's does.
    The GPU boot its build carried for the Run that follows the op's reply renews on past this reply,
    and stops as that Run dispatches (serve/run_preboot.py:dispatching), or here when this upgrade
    spends its token without a commit (:func:`_upgrade_lost`, and a failure after the take in
    :func:`_upgrade_taken`).
    """
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    # before the single-use take: a bad shape must not spend the build
    bad = artifact_slice.view_keys_error({k: body.get(k) for k in ("inline_slice", "inline_artifact")})
    if bad:
        return refuse(400, "request", "bad_request", bad)
    with buildlock.build_lock(cfg.data_dir, name):
        try:
            code, payload = _op_recompile_upgrade_locked(cfg, body, name, publish=publish)
        except Exception as e:
            # a commit that raised part way stores none of its runs (a verdict it wrote stands)
            _retire_phase_a_runs(cfg, name, body.get("upgrade_token"),
                                 {"ok": False, "stage": "internal",
                                  "error": f"the commit raised {type(e).__name__}: {e}"})
            raise
        with stages.span("upgrade:runs"):
            _retire_phase_a_runs(cfg, name, body.get("upgrade_token"), payload)
        # where a phased build commits: the pin as it stands goes into the reply (ref_blocks_build.after_commit). A
        # collect of a build that already landed (already_landed: a dependent run collected it first) commits nothing.
        if not (isinstance(payload, dict) and payload.get("already_landed")):
            from . import ref_blocks_build
            ref_blocks_build.after_commit(cfg, name, payload)
    return code, payload


def _retire_phase_a_runs(cfg: _OpConfig, name: str, token, payload) -> None:
    """A collect that committed nothing stores none of its build's phase-A runs, and says why to a
    later ``runs {run_id}`` (serve/phase_a_runs.py). A commit settles them itself; a reply that
    promises a retry (``retry``: a busy side build, a proof not let through as a build, a very busy
    box) left the build parked under its token, so it settles nothing. A token this process holds no
    build for (``upgrade_lost`` with no reason) proves nothing: another process sharing the
    workdir may hold that build and still commit it."""
    if not isinstance(payload, dict) or payload.get("ok") is not False \
            or payload.get("retry") is True \
            or (payload.get("stage") == "upgrade_lost" and not payload.get("reason")):
        return
    superseded = payload.get("reason") in ("generation_superseded", "tree_superseded", "superseded")
    why = payload.get("error") if isinstance(payload.get("error"), str) else None
    with contextlib.suppress(Exception):
        phase_a_runs.settle(cfg, name, token,
                            phase_a_runs.SUPERSEDED if superseded else phase_a_runs.VERIFY_FAILED,
                            why=(why[:160] + "…") if why and len(why) > 160 else why)


def _op_recompile_upgrade_locked(cfg: _OpConfig, body: dict, name: str, publish=None) -> Tuple[int, dict]:
    token = body.get("upgrade_token")
    refused = proof_refusal(cfg, name, token)
    if refused is not None:
        return refused              # before the single-use take: the build stays parked under its token
    ent = phased.take(token)
    try:
        # (a cancel of this collect finds its build for the whole op, also once its phase B has ended:
        # op_worker._collect_named, phased.jobs_of)
        return _upgrade_taken(cfg, body, name, publish, token, ent)
    finally:
        # the build is spent whatever the outcome: let reference counting free it now
        with stages.span("upgrade:release"):
            phased.release_entry(ent)


def proof_refusal(cfg: _OpConfig, name: str, token) -> Optional[Reply]:
    """The refusal of a collect that would compile its build's proof here, or None to collect.

    A build parked with no phase-B job (manual mode's, and any build's while KSCOPE_EAGER_PHASE_B is off) runs
    its phase B, the split compile and the identity proof, inside its collect (:func:`_collect_phase_b`), and
    the personal front lets a collect through as no action (admission.COLLECT_OPS). So on a person's serve
    (``cfg.private_workspace``, which server._op_config sets for every op of a serve whose every request comes
    through that front) such a collect compiles only when the front let it through as a build of ``name``
    (``cfg.admitted_build``, people.ADMITTED_BUILD_HEADER), and otherwise answers 409 ``build_unadmitted``
    (phased.unadmitted_refusal), which the front sends once more as that build. A collect that may compile also
    waits for a very busy box as a heavy build does (recompile._wait_for_room): one whose kernel's last compile
    took over box_level.HEAVY_COMPILE_S waits, and is refused when the box stays very busy, and any other
    compiles at once. It never drops its proof as a busy build does (recompile._shed_if_busy), because a
    dropped proof is no proof.

    It reads the parked build without taking it, so a refused token stays parked and collectable, and each
    refusal says so (``upgrade_pending``). Its worker then says it still holds the build, so the serve's own record
    keeps it (op_worker.HOLDS_BUILD, worker_pool.note_phase_b). A token this process holds no build for, or a build
    whose phase B already runs as a job (a full or verbatim build's), answers as before."""
    ent = phased.parked(token)
    if ent is None or ent.get("job") is not None or ent.get("name") != name or ent.get("workdir") != cfg.workdir:
        return None
    if cfg.private_workspace and getattr(cfg, "admitted_build", None) != name:
        return phased.unadmitted_refusal(name)
    from .recompile import _wait_for_room       # here: recompile imports this module
    refused = _wait_for_room(cfg, ent["prep"], False, None, what=f"the proof of the build of {name!r}")
    if refused is not None:
        refused[1]["upgrade_pending"] = True    # the build stays parked under its token
    return refused


def _upgrade_taken(cfg: _OpConfig, body: dict, name: str, publish, token, ent) -> Tuple[int, dict]:
    with stages.span("upgrade:check"):
        landed = _already_landed(cfg, body, name, token) if ent is None else None
        if landed is not None:
            return landed
        refusal = _upgrade_lost(cfg, name, token, ent)
    if refusal is not None:
        return refusal
    prep = ent["prep"]
    prep["_publish"] = publish
    # the upgrade's own body decides its reply shape
    prep["inline_artifact"] = body.get("inline_artifact") is True
    prep["panes_if_changed"] = body.get("panes_if_changed") is True
    prep["inline_slice"] = artifact_slice.slice_spec(body.get("inline_slice"))[0]
    # the proof this collect lands owns the fast gate's marks
    prep["_upgrade_token"] = token
    # a verdict phase B told while no op could carry it to the serve
    _tell_verdict(name, token, ent.get("verdict"))
    t0 = time.monotonic()
    job = ent.get("job")
    kept = committed = False
    try:
        try:
            art, elapsed_ms, waited_ms = _collect_phase_b(ent, name, job, t0)
        except _SideBuildBusy:
            # the reply promises a retry, so the build waits under its token for it, open, and its
            # marker's start moves with its fresh lifetime when that write succeeds (restamp_pending),
            # as the idle reap reads the lifetime from the marker (pending_is_young)
            phased.repark(token, ent)
            phased.restamp_pending(cfg.workdir, name, token)
            kept = True
            return 409, {
                "ok": False, "stage": "build_busy", "name": name,
                "upgrade_pending": True, "retry": True,
                "error": f"the no-proof side build of {name!r} did not stop when asked (it is inside a "
                         "compile) — retry the verify in a moment"}
        except ValueError as e:
            return 200, {"ok": False, "stage": "pipeline", "error": str(e), "name": name, "fallback": "recompile",
                         **refusal_fields(e)}
        except phased.StillRunning as e:
            return 200, {"ok": False, "stage": "upgrade_wait", "name": name,
                         "fallback": "recompile", "error": str(e)}
        except verify.BuildCancelled as e:
            return 200, _cancelled(cfg, name, token, ent, e)
        except Exception as e:
            payload = _exc_payload("pipeline", e)
            payload.update({"name": name, "fallback": "recompile"})
            return 200, payload
        if job is None:
            # phase B ran here (manual mode's build), so from here it is all save, as a job's collect is
            # once its job ended: a cancel waits for its answer
            phased.past_commit(token)
        art, err = artifact_or_error(art, elapsed_ms, cfg, prep)
        if err is not None:
            return err
        # A save that landed while phase B ran refuses before the verdict goes out, so the page
        # never shows a proof for a build that keeps nothing; the persist trusts this check.
        saved = source_stamps.checked(cfg, prep)
        if saved is not None:
            return _saved_during_upgrade(cfg, name, token, saved)
        prep["_sources_checked"] = True
        if art.get("verbatim") or art.get("quick"):
            # A verbatim or quick build proved nothing, so it tells no verdict: the reply after the
            # save is its result. Its phase_b span collected a finished build (webui/stagebar.js labelIn).
            stages.note_first(verbatim=True, **({"quick": True} if art.get("quick") else {}))
        else:
            # the proof is in: a page holding build_watch shows it while the save below goes on (the
            # board keeps phase B's own, told as the proof returned), and this request's reply, after
            # the save, stays the result of record
            build_watch.announce("verdict", {
                "name": name, "token": token, "verified": art.get("verified"),
                "identical": (art.get("equivalence") or {}).get("identical"),
                "verify_scope": art.get("verify_scope", "all")})
        with stages.span(stages.PERSIST):
            views = ent.get("views") or {}
            early = views.get("parts") or ent.get("parts_art")
            if isinstance(early, dict):
                prep["_parts_art"] = early
            if isinstance(views.get("partial"), dict):
                prep["_partial_art"] = views["partial"]
            prep["_preview_published"] = bool(views.get("preview_published"))
            code, payload = persist_artifact(cfg, prep, art, elapsed_ms)
        if code == 200 and payload.get("ok"):
            committed = True
            payload["phase"] = "verified"
            payload["upgraded"] = True
            payload["phase_a_elapsed_ms"] = ent.get("phase_a_ms")
            # 0 ms means phase B had finished when the upgrade arrived
            payload["upgrade_wait_ms"] = waited_ms
            payload["eager"] = job is not None
        return code, payload
    finally:
        # Successful persistence consumes the scans; a promised retry keeps its entry open.
        if not kept:
            if not committed:
                # This collect's own take found the build, and it ends with nothing committed: a pipeline
                # error, a cancel, a phase-B compile failure, a wait given up, or a failed save. The token is
                # spent, so no Run uses this build, and the GPU boot it carried stops (serve/run_preboot.py).
                # release pops the carry, so where a save during the upgrade already released it
                # (retire_upgrade), nothing is stopped twice. It comes before close_entry, whose joins of the
                # build's compiler and scans can each wait up to 120 s, and which a raise would cut short.
                run_preboot.release(token)
            phased.close_entry(ent)


def _saved_during_upgrade(cfg: _OpConfig, name: str, token, reply: Reply) -> Reply:
    """The upgrade's refusal when a save landed while its phase B ran. The save is newer than the
    text phase A showed, and this token is spent, so nothing can land the upgrade now: it is
    retired, and the refusal says so when there was one to drop."""
    code, payload = reply
    fields = retire_upgrade(cfg, name, token, "a save landed while its phase B ran")
    if fields:
        payload.update(fields)
        payload["error"] += (" Its verify cannot land now, so it was dropped: the kernel's artifact "
                             "is its last verified build again.")
    return code, payload


def retire_upgrade(cfg: _OpConfig, name: str, token: str, why: str) -> dict:
    """Retire the upgrade of ``token``'s parked build, which can never land now (this process
    stopped its phase B or spent its token, and kept nothing of it): its phase-A runs settle as
    superseded, its marks retire, and its pending marker and fast view go, as
    project2_store.cancel_parked_build drops a cancelled one. The gated ops then answer about the
    kernel's last verified build instead of refusing until the next build lands. A marker that
    names another build stays. A Run's GPU boot the build carries past its reply stops, since no
    Run follows an upgrade that never lands (run_preboot.release). -> the reply's fields."""
    run_preboot.release(token)
    if (phased.read_pending(cfg.workdir, name) or {}).get("token") != token:
        return {}
    out = {"upgrade_pending": False, "upgrade_dropped": token}
    with contextlib.suppress(Exception):
        phase_a_runs.settle(cfg, name, token, phase_a_runs.SUPERSEDED, why=why)
    with contextlib.suppress(Exception):
        unresolved = phased.resolve_actions(cfg.workdir, name, token, ok=False)
        if unresolved:
            out["unresolved_actions"] = unresolved
    phased.clear_pending(cfg.workdir, name)
    with contextlib.suppress(OSError):
        os.unlink(os.path.join(cfg.data_dir, phased.fast_artifact_file(name)))
    return out


def _already_landed(cfg: _OpConfig, body: dict, name: str, token) -> Optional[Reply]:
    """The reply for a token whose build another collect already committed, or None.

    In manual verify mode a dependent op (a patch, run, trace or compare) collects the parked
    proof itself (dispatch._auto_verify_manual), so the person's own Verify, or that op's collect,
    can arrive second and find the token spent. It answers with that commit's verdict while no
    build is pending and the kernel's alias still names that commit's version, which is then the
    current artifact: a later build whose snapshot failed put that version's cubin back
    (versions.restore_current_cubin), so it still runs as that commit left it."""
    v = phase_a_runs.committed(cfg.workdir, name, token)
    vid = (v or {}).get("version_id")
    if not vid or phased.read_pending(cfg.workdir, name) is not None \
            or versions.alias_version_id(cfg.data_dir, f"{name}.json") != vid:
        return None
    # landed_version_id, not version_id: this reply made no state, and the dispatcher records a
    # history step and an undo entry for any upgrade reply that names one. verify_mode as its build
    # record says it, in a collect reply's words (recompile_persist): a verbatim build's commit is
    # "verified" though no proof ran, and the page reads its verdict only with a mode that is not
    # "off". A scoped proof is a "full" one there; a manual build's commit, proven
    # by then, says "full" too, as its record does not say it was asked as "manual"
    stored = look_measure.stored_verify(cfg.data_dir, vid, name)
    out = {"ok": True, "stage": "done", "phase": "verified", "upgraded": True,
           "already_landed": True, "name": name, "artifact": f"{name}.json",
           "landed_version_id": vid, "verified": v.get("outcome") == phase_a_runs.VERIFIED,
           "phase_a_outcome": v["outcome"],
           "verify_mode": stored if stored in NO_PROOF_MODES else "full"}
    if artifact_slice.slice_spec(body.get("inline_slice"))[0]:
        # the page's slice path then reads the function's slice instead of the whole artifact
        out["artifact_slice_error"] = {"code": "already_landed",
                                       "error": "the proof landed before this request"}
    return 200, out


def _upgrade_lost(cfg: _OpConfig, name: str, token, ent) -> Optional[Reply]:
    """Why this token can no longer commit, closing what it held, or None."""
    def lost(error, *, pending=True, reason=None, retire=False):
        if ent is not None:
            # this token can never land, so no Run follows it: the GPU boot its build carried stops
            # (serve/run_preboot.py), before close_entry's joins, which can wait up to 120 s. A take that
            # found nothing holds no build, and the token may be in another collect's hands right now, as
            # under another kernel's name and lock.
            run_preboot.release(token)
        phased.close_entry(ent)
        # this token's proof can never land now, so retire its marks
        unresolved = phased.resolve_actions(cfg.workdir, name, token, ok=False) if retire else None
        return 409, {"ok": False, "stage": "upgrade_lost", "name": name,
                     **({"unresolved_actions": unresolved} if unresolved else {}),
                     "phase": phased.PHASE_UNSPLIT, "upgrade_pending": pending,
                     "fallback": "recompile", **({"reason": reason} if reason else {}),
                     "error": error}
    # a closed build is, for the client, the same as a token never parked: fall back
    usable = getattr(ent.get("pb") if ent else None, "usable", None)
    if (ent is None or ent.get("name") != name or ent.get("workdir") != cfg.workdir
            or (callable(usable) and not usable())):
        return lost(LOST_BUILD_WORDS)
    # The on-disk marker names the token of record. Checked before content equality, which cannot
    # see another process building the same source for another arch.
    marker = phased.read_pending(cfg.workdir, name)
    if not isinstance(marker, dict) or marker.get("token") != token:
        # with the marker gone nothing is pending, and True would gate a client's UI for ever
        return lost(f"this token no longer owns {name!r}'s outstanding upgrade — the pending marker "
                    "is gone, unreadable, or names a newer build (another process committed this "
                    "name, or a newer recompile superseded it).  Nothing was persisted: re-POST "
                    "/api/recompile WITHOUT 'phased'.",
                    pending=marker is not None, reason="generation_superseded",
                    retire=True)
    fresh, why = phased.tree_matches_phase_a(ent)
    if not fresh:
        # refused before collecting: cancelling hands the tree back
        return lost(f"the working tree is no longer the one phase A compiled ({why}) — another "
                    "process rebuilt this name, or the files were changed outside this request.  "
                    "Committing this build would persist a program that is not the one this request "
                    "names.  Nothing was persisted: re-POST /api/recompile WITHOUT 'phased' to build the "
                    "split + verified artifact from the tree as it is now.",
                    reason="tree_superseded")
    return None


class _SideBuildBusy(Exception):
    """A manual-mode view build would not stop: the real phase B cannot take the tree."""


def _collect_phase_b(ent: dict, name: str, job, t0: float):
    """Phase B's artifact -> ``(art, elapsed_ms, waited_ms)``; timed apart from phase A, since "when
    does the user see SASS" and "when is it proven" differ."""
    with stages.span("phase_b"):
        if job is not None:
            return job.collect()
        # One build per tree: every running build of this name must stop and join before the real
        # phase B takes the shadow. The entry's own manual-mode view build may be inside its split
        # compile through the proof link, which this proof may take (verify.LinkedSplit), so that
        # compile is first let end. No clock bounds that wait but this op's deadline, which kills
        # the worker. A person's cancel of this collect stops that build and so ends the wait
        # (phased.claiming), and the build's cancel and a newer edit (with KSCOPE_SUPERSEDE on) end
        # it too. The collect then stops and joins every build of the name as below, and answers
        # cancelled once they have all stopped (build_busy when one has not stopped within the
        # build cancel wait). The claim ends on every exit.
        side = ent.get("side")
        stopped = False
        try:
            if side is not None:
                with phased.claiming(ent.get("token"), side) as cancelled:
                    stopped = not side.claim_linked_split(cancelled.is_set) or cancelled.is_set()
            for running in phased.running_jobs(name):
                if not running.cancel_and_join():
                    raise _SideBuildBusy(name)
        finally:
            if side is not None:
                side.release_linked_split()
        if stopped:
            # in the words _cancelled wraps: "the background split+verify was cancelled (...)"
            raise verify.BuildCancelled("before its proof started")
        pb = ent["pb"]
        if side is not None:
            # The view publisher the side build left on the build, which publishes the view badged
            # "unverified". This phase B's view is the verified artifact the collect saves, so it
            # builds and publishes none of its own.
            pb.on_parts_view = None
        art = pb.phase_b()
        return art, _ms(t0), None


def _cancelled(cfg: _OpConfig, name: str, token, ent: dict, exc: Exception) -> dict:
    """/api/cancel or the supersede hint stopped phase B. No ``fallback``: an auto-retry would undo the
    cancel or race the newer edit. The marks can never clear now, so retire them and say so."""
    superseded = _superseded(cfg, name, ent.get("prep"))
    unresolved = phased.resolve_actions(cfg.workdir, name, token, ok=False)
    return {"ok": False, "stage": "cancelled", "name": name,
            "upgrade_pending": True,
            **({"unresolved_actions": unresolved} if unresolved else {}),
            "reason": "superseded" if superseded else "cancelled",
            "error": ("a newer edit of %r superseded this build — the newer build's own upgrade verifies the "
                      "current source" % name) if superseded else
                     ("the background split+verify was cancelled (%s) — recompile when ready to build and "
                      "verify the current source"
                      % (str(exc) or "user request"))}


# How long a stopped build waits for what its prepare and phase A left running beside it (the
# dependency scans and an abandoned phase-A wave, which the stop kills within 50 ms). Above any
# cancel's grace (at most 30 s): a join still waiting at the grace reads as running, and the
# canceller kills the worker, whose session sweep takes what is left.
_STOP_JOIN_S = 60.0
# How long a stopped build waits for its phase B's threads and scans in all: long enough for a
# killed compile to be reaped, short of any cancel's grace; past it only an in-process step is left
# (_PhasedStart.stopped).
_PHASE_B_STOP_JOIN_S = 1.0
# How long a stopped build that cannot show its helpers ended waits for that kill before it answers
# itself: an answer first would race the kill with a reply that keeps the worker.
_STUCK_WAIT_S = 10.0


def _left_running(prep: Optional[dict], pb=None) -> Optional[str]:
    """Join what of a stopped build may still run beside it -> what would not end, or None."""
    deadline = time.monotonic() + _STOP_JOIN_S
    helpers = [((prep or {}).get("deps_async"), "its dependency scan"),
               ((prep or {}).get("beside_scan"), "its device-pass dependency scan"),
               (pb, "its abandoned phase-A compiles")]
    for holder, what in helpers:
        join = getattr(holder, "join_pending" if holder is pb else "join", None)
        if not callable(join):
            continue
        try:
            ended = join(max(0.0, deadline - time.monotonic()))
        except Exception:
            ended = False
        if not ended:
            return what
    return None


def stopped_reply(stop: Optional[op_stop.OpStop], name, prep: Optional[dict] = None,
                  pb=None) -> Reply:
    """The answer of a recompile its cooperative stop reached before the commit: ``stage:
    "cancelled"`` with nothing published (no fallback build: it would undo the cancel). The
    background scans its prepare started and the compiles its phase A abandoned (``pb``) are
    joined first, so no compiler process of this build outlives its answer (phase B's are killed
    by the stop, though its thread may still finish an in-process step, _PhasedStart.stopped);
    the op's stop then says it ended because of the stop. One that would not end makes it
    :func:`stuck_reply`."""
    left = _left_running(prep, pb)
    if left is not None:
        return stuck_reply(stop, name, left)
    if stop is not None:
        stop.stopped = True
    return 200, {"ok": False, "stage": "cancelled", "name": name, "reason": "cancelled",
                 "error": f"the build of {name!r} was stopped by a cancel before it answered: its "
                          "compiles were stopped and nothing was published, so recompile when "
                          "ready to build the current source"}


def stuck_reply(stop: Optional[op_stop.OpStop], name, what: str) -> Reply:
    """The answer of a stopped recompile whose ``what`` would not end: never ``cancelled``, which
    keeps the worker. The stop's answer reads ``running`` (op_stop.OpStop.cannot_stop), so the
    canceller kills the worker, and this waits for that kill. With no canceller to act on it (none
    asks now, and the last ask said ``finished``, so the canceller waits for this answer) it answers
    busy at once."""
    if stop is not None and stop.cannot_stop(what):
        time.sleep(_STUCK_WAIT_S)
    return 409, {"ok": False, "stage": "build_busy", "name": name, "retry": True,
                 "error": f"a cancel stopped the build of {name!r}, but {what} did not end, so "
                          "it may still use the working tree; nothing was published, so retry in "
                          "a moment"}
