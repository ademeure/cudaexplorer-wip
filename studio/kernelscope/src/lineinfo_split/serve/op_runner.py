"""One op job in its lane's warm worker, under a hard deadline, and the words of a kill."""
from __future__ import annotations

import os
import time
import uuid
from typing import Callable, Optional, Tuple

from . import build_watch, op_stop, run_pending
from .lanes import (GUEST_ARCH_LANES, GUEST_LANES, UPGRADE_OPS, WARM_UNAVAILABLE, _LaneRun, _note_sweep,
                    _SpawnRefused, _progress_view, keep_retired)
from .memnote import killed_words
from .op_table import (_KTIME_REPLY_GRACE_S, _TIMEOUT_BULK, _exec_tier_s, _hermetic_tier_s,
                       _ktime_asked_s, _ktime_tier_s, _op_tier_kind, ktime_deadline_record)
from .op_worker import (HOLDS_BUILD, OP_USAGE, RETIRE_WORKER, WORKER_PRIVATE, WORKER_SERVED, _partial_timings_path,
                        _take_partial_timings)
from .patches import _killed_op_note, _patches_witness, _reconcile_killed_worker
from .validate import PLACEMENT_WAIT_OPS, _sanitize_name, op_placement_wait
from rsi_core import mcp as _mcp

# A run's worker grants its dispatch queue credit (kbox_client.set_queue_credit); the
# parent mirrors it.  A project run runs through the same op.
_QUEUE_CREDIT_OPS = frozenset({"sassrun", "project_run", "bench_pair"})
# The ops whose good reply names a kernel built anew (its source_path), so the serve's source and cubin
# caches follow the build. A sweep_plan_edit save into the source's #plan block is one rebuild.
RECOMPILED_OPS = frozenset({"recompile", "recompile_upgrade", "project_build", "project_run", "kernel_new",
                            "sweep_plan_edit"})
# An op that dispatches several times (profile's sm_side probe then profile_cubin) gets
# the exec cap again from each new dispatch's start, for at most this many dispatches.
_MAX_DISPATCH_ALLOWANCES = 8


def _queue_credit_of(ev, tag=None) -> float:
    """Seconds a batch sat before a GPU took it, from a worker's batch signal, capped at
    kbox_client.RUN_QUEUE_CREDIT_MAX_S; 0 for anything else."""
    if not (isinstance(ev, dict) and ev.get("signal") == "batch"
            and isinstance(ev.get("data"), dict)
            and (tag is None or ev.get("tag") == tag)):
        return 0.0
    c = ev["data"].get("queue_credit_s")
    if isinstance(c, bool) or not isinstance(c, (int, float)) or not c > 0:
        return 0.0
    from .. import kbox_client as _kc
    return min(float(c), _kc.RUN_QUEUE_CREDIT_MAX_S)


def _line_wait_of(ev, tag=None) -> Optional[dict]:
    """A worker's ``line_wait`` signal (kbox_client.waiting_for_a_place): one of its GPU calls waits for a place
    in the GPU line for all people. Its data, else None."""
    if not (isinstance(ev, dict) and ev.get("signal") == "line_wait" and isinstance(ev.get("data"), dict)
            and (tag is None or ev.get("tag") == tag)):
        return None
    return ev["data"]


def _line_credit_of(line: dict) -> float:
    """Seconds a call will have waited for a place in the line at its next send, which the op's hard timeout
    grants as it grants queue time, capped at kbox_client.LINE_WAIT_MAX_S; 0 for anything else."""
    c = line.get("credit_s")
    if isinstance(c, bool) or not isinstance(c, (int, float)) or not c > 0:
        return 0.0
    from .. import kbox_client as _kc
    return min(float(c), _kc.LINE_WAIT_MAX_S)


def _add_usage(usage: Optional[dict], worker: Optional[dict], gpu_spans: dict, spawned: bool) -> None:
    """Add one job's use to its op's: the worker's CPU seconds and peak MiB (op_worker._note_usage),
    the time its KernelBox batches spent between submission and their last signal (batches that
    overlap count once), and whether it started a fresh worker. A run with no record (a test's
    stand-in) keeps nothing."""
    if usage is None:
        return
    for k, v in (worker or {}).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if k == "gpu_t0":                       # the first GPU hold's start, and the last one's end (kbox_client)
            usage[k] = min(usage.get(k, v), v)
        elif k in ("peak_mb", "gpu_t1"):
            usage[k] = max(usage.get(k, v), v)
        else:
            usage[k] = round(usage.get(k, 0) + v, 3)
    gpu, reach = 0.0, float("-inf")
    for a, b in sorted(gpu_spans.values()):
        gpu += max(0.0, b - max(a, reach))
        reach = max(reach, b)
    if gpu:
        usage["gpu_wait_s"] = round(usage.get("gpu_wait_s", 0) + gpu, 3)
    if spawned:
        usage["spawns"] = usage.get("spawns", 0) + 1


def _dispatch_id_of(ev, tag) -> Optional[str]:
    """The dispatch a worker's signal names: a batch's ``submission_id``, or a
    ``dispatch`` signal's ``id`` (profile_cubin has no batch)."""
    if not (isinstance(ev, dict) and ev.get("tag") == tag and isinstance(ev.get("data"), dict)):
        return None
    key = {"batch": "submission_id", "dispatch": "id"}.get(ev.get("signal"))
    v = ev["data"].get(key) if key else None
    return v if isinstance(v, str) and v else None


def _timeout_phase_words(prog: Optional[dict]) -> str:
    """`` while <phase> (<sub>), N s into it`` for a killed op's last progress event, so a
    504 names the step that ran out the clock."""
    if not isinstance(prog, dict) or not prog.get("stage"):
        return ""
    sub = f" ({prog['sub']})" if prog.get("sub") else ""
    return (f" while {prog['stage']}{sub}, "
            f"{int(prog.get('stage_ms') or 0) / 1000:.0f} s into that phase")


_CAP_HINT_WAITING = ("no GPU was free in time (KernelBox's GPU queue, or a Modal container still "
                     "being placed): retry in a few minutes, or try another gpu_type (gpu_catalog "
                     "lists them); status shows the GPU queue")
_CAP_HINT_RUNNING = ("it was on a GPU when the time ran out: the kernel may hang or be slow at "
                     "this size; retry, or try a smaller launch or another gpu_type")
_CAP_HINT_AFTER = ("retry; the time ran out after that KernelBox job ended, "
                   "in a later step (another KernelBox call, or this serve's "
                   "own work); if it repeats, status shows the GPU queue")
_CAP_HINT_COLLECTING = ("the GPU run had returned and KernelBox was still "
                        "reading its results back: retry; if it repeats, ask for less output")
_CAP_HINT_IMPORTING = ("KernelBox's GPU image was still importing (a fresh "
                       "install does this once): retry in a few minutes")
_CAP_HINT_UNKNOWN = ("no KernelBox job state reached this serve, so it cannot "
                     "say whether the time went to local work (a build, a "
                     "plan) or to a GPU call that reports none: retry; status shows the GPU queue")
# A build (propose_version's recompile op) killed with no KernelBox job heard of spent its time on
# this host: most often compiling and proving, else queueing behind heavy work, starting a cold
# worker or probing the boundary's GPU catalog. Agents resent it unchanged 44 times in a week of
# transcripts. The hint names each, and what makes a build cheaper (docs/VERIFY_MODES.md: "off"
# builds in about the time of one compile).
_BUILD_TIMEOUT_HINT = (
    "no GPU job was heard of, so the time went to work on this host: the build itself, its wait in "
    "the host's queue for heavy work or a cold worker's start, or a first probe of the boundary's "
    "GPU catalog; status shows what else this serve is running. If the build itself was the cost, "
    "the same build sent again will most likely run out the same clock, so make it cheaper first: "
    "verify: \"off\" compiles the source as written once and builds no split map to prove, and "
    "split: {verify_kernels: [\"<mangled kernel symbol>\"]} proves only the kernels you name (the "
    "others run unproven, and no reply warns of it yet: the build's record says verify_mode "
    "\"scoped\"); help {topic: \"keys\", tool: \"propose_version\"} documents both")


def _cap_dispatch_words(batch: Optional[dict], exec_tier: bool,
                        deadline: Optional[Tuple[float, str]] = None
                        ) -> Tuple[str, Optional[str], Optional[dict]]:
    """``(words, hint, dispatch)`` for an op killed by the hard timeout: where its
    KernelBox job was (the worker's last batch signal), how long each part took, and what
    to do.  ``words`` starts with "; " or is "".  With no batch signal only an exec-tier op
    gets the hint that says the phase is unknown."""
    from .. import kbox_client as _kc
    b = batch if isinstance(batch, dict) else {}
    status = str(b.get("status") or "")
    if not status:
        if not exec_tier:
            return "", None, None
        out = {"phase": "unknown"}
        if deadline is not None:
            out.update(deadline_s=round(deadline[0], 1), deadline_from=deadline[1])
        return "", _CAP_HINT_UNKNOWN, out
    num = (lambda v: float(v) if isinstance(v, (int, float))
           and not isinstance(v, bool) and v >= 0 else None)
    elapsed = num(b.get("elapsed_s"))
    at = num(b.get("at"))
    if elapsed is not None and at is not None and not b.get("terminal"):
        elapsed += max(0.0, time.monotonic() - at)   # since the last signal
    placed = None
    for h in b.get("history") or ():
        if isinstance(h, dict) and h.get("state") in _kc._PLACED:
            placed = num(h.get("t_s"))
            break
    sid = b.get("submission_id")
    job = f"KernelBox job {sid}" if isinstance(sid, str) and sid else "the KernelBox job"
    out = {"status": status}
    if isinstance(sid, str) and sid:
        out["submission_id"] = sid
    if b.get("terminal"):
        out["phase"] = "after_dispatch"
        hint = _CAP_HINT_AFTER
        took = f" after {elapsed:.0f} s" if elapsed is not None else ""
        named = f" ({sid})" if isinstance(sid, str) and sid else ""
        words = (f"; the last KernelBox job it heard of{named} had ended "
                 f"({status}){took}, so the time ran out in a later step")
    elif status == "collecting":
        out["phase"] = "collecting"
        hint = _CAP_HINT_COLLECTING
        took = f", {elapsed:.0f} s after it was sent" if elapsed is not None else ""
        words = (f"; {job} had run and KernelBox was collecting its results{took}")
    elif status == "gpu_importing":
        out["phase"] = "gpu_importing"
        hint = _CAP_HINT_IMPORTING
        if elapsed is not None:
            out["waited_s"] = round(elapsed, 1)
        took = f" for {elapsed:.0f} s" if elapsed is not None else ""
        words = (f"; {job} was waiting for KernelBox's GPU image to finish importing{took}")
    elif status in _kc._PLACED or placed is not None:
        out["phase"] = "running"
        hint = _CAP_HINT_RUNNING
        if placed is not None and elapsed is not None:
            out.update(waited_for_container_s=round(placed, 1),
                       ran_s=round(max(0.0, elapsed - placed), 1))
            took = (f": it waited {placed:.0f} s for a GPU container, then "
                    f"ran {max(0.0, elapsed - placed):.0f} s")
        else:
            took = f" ({elapsed:.0f} s since it was sent)" if elapsed is not None else ""
        words = f"; {job} was running on a GPU ({status}){took}"
    elif status in _kc._UNPLACED:
        out["phase"] = "waiting_for_container"
        hint = _CAP_HINT_WAITING
        if elapsed is not None:
            out["waited_for_container_s"] = round(elapsed, 1)
        took = f" for {elapsed:.0f} s" if elapsed is not None else ""
        words = (f"; {job} was still waiting for a GPU container ({status}){took}, and no "
                 "container was seen for it")
    else:
        out["phase"] = "unknown"
        hint = _CAP_HINT_UNKNOWN
        took = f", {elapsed:.0f} s after it was sent" if elapsed is not None else ""
        words = (f"; {job} was handed on ({status}) but no GPU was named yet{took}")
    if deadline is not None:
        out.update(deadline_s=round(deadline[0], 1), deadline_from=deadline[1])
    return words, hint, out


# ktime phases of its own process with no boundary call open.  "reading back" is not one:
# the boundary's collection step has the same name.
_KTIME_LOCAL_PHASES = frozenset({"planning", "instrumenting", "recording",
                                 "merging", "persisting", "encoding"})


def _ktime_deadline_words(prog: Optional[dict]) -> str:
    """ktime's 504 sentence: the phase it died in, and whether a job it sent may still
    finish on the boundary (ruled out only by a phase of its own process)."""
    stage = prog.get("stage") if isinstance(prog, dict) else None
    words = _timeout_phase_words(prog)
    if stage == "encoding":
        # it had stopped and was encoding its answer: name the work phase it ended
        last = next((p for p in reversed(prog.get("phases") or [])
                     if isinstance(p, dict) and p.get("name")
                     and p.get("name") != "encoding"), None)
        if last is not None:
            sub = f" ({last['sub']})" if last.get("sub") else ""
            words = (f" while encoding its answer, after {last['name']}{sub} ended")
    return (f"ktime exceeded its total operation deadline{words}; the local worker was stopped."
            + ("" if stage in _KTIME_LOCAL_PHASES else
               " A previously dispatched remote job may still finish on the boundary."))


class OpRunnerMixin:
    """LiveServer's op jobs."""

    def _op_timeout_for(self, op_name: str, body=None, polled: bool = False,
                        placement_wait_s: Optional[float] = None) -> float:
        """The hard timeout for one op by its tier, never above an explicit op_timeout.
        A predicate hermetic flag is judged on ``body`` (an unknown body is exec); ``polled``:
        the op sent a submit_cubin_batch job (``_exec_tier_s``), as a ktime's GPU work always
        does, so its budget, ceiling, words and kill all take the polled wait, as long as
        ``placement_wait_s`` (the op's settled wait, else the body's) lets its jobs wait."""
        polled = polled or op_name == "ktime"
        kind = _op_tier_kind(op_name, body)
        if kind == "bulk":
            tier = _TIMEOUT_BULK
            if op_name == "rebuild" and isinstance(body, dict) and isinstance(body.get("items"), list):
                tier *= max(1, min(128, len(body["items"])))
        elif kind == "hermetic":
            tier = _hermetic_tier_s(op_name, body)
        else:
            tier = _exec_tier_s(op_name, self.boundary_for(body), body, polled,
                                placement_wait_s=placement_wait_s)
            if op_name == "ktime":
                tier = _ktime_tier_s(tier, body)
        return (tier if self.op_timeout is None else min(tier, self.op_timeout))

    def ktime_budget(self, body: dict, placement_wait_s: Optional[float] = None):
        """-> ``(deadline, record, refusal)``: a ktime's absolute deadline from now and the
        reply's ``deadline`` record, or a 400 for a bad total_timeout. ``placement_wait_s``: the
        wait its jobs will ask (dispatch.request_placement_wait), a person's default included."""
        from .. import operation_budget
        srv = self
        try:
            requested = operation_budget.after(body.get("total_timeout"))
        except ValueError as exc:
            return None, None, (400, {"ok": False, "stage": "request",
                                      "code": "bad_request", "error": str(exc)})
        t_read = time.monotonic()
        limit = srv._op_timeout_for("ktime", body, placement_wait_s=placement_wait_s)
        deadline = t_read + limit
        if requested is not None:
            deadline = min(deadline, requested)
        return deadline, ktime_deadline_record(
            _ktime_asked_s(body), deadline - t_read, limit, srv.op_timeout), None

    def _run_op(self, op_name: str, fn: Callable, body: dict,
                lane: Optional[dict] = None, actor: str = "unknown", from_loopback: bool = False,
                admit: Optional[dict] = None, gpu_priority: Optional[str] = None,
                run: Optional["_LaneRun"] = None, final: bool = True,
                lane_kernels: Optional[list] = None, resume: Optional[dict] = None,
                placement_person: bool = False, follow_split: Optional[str] = None,
                via_mcp: bool = False) -> Tuple[int, dict]:
        """Run one op in the lane's warm worker under a hard timeout.

        Fail closed: on timeout, death or cancel the worker and its compiles are killed and
        the next request gets a fresh one.  Every step a cancel could race is a move of
        ``run`` (job, send, decide) and every exit leaves through _run_job_exit; when a
        cancel decided first the op answers 409 ``cancelled`` after that cancel's cleanup.
        ``final=False`` marks a prelude job.  With no ``run`` (tests, probes) the job gets
        a private run no lane shows.  ``via_mcp``: the request came over /mcp, which the
        worker's config says to the op (ref_compare keeps an MCP client's reply small)."""
        if lane is None:
            lane = self.lane_for(op_name, body)
        if run is None:
            nm0 = body.get("name") if isinstance(body, dict) else None
            run = _LaneRun(op_name, nm0 if isinstance(nm0, str) else None, actor, [], lane)
        # The commit boundary is the atomic replace of patches.json: the parent fingerprints
        # it now and reads it again after a kill, so the answer reports what the disk says.
        art = body.get("name") if isinstance(body, dict) else None
        art = _sanitize_name(art) if isinstance(art, str) and art else None
        cfg = self._op_config(actor, from_loopback, body, gpu_priority=gpu_priority, via_mcp=via_mcp)
        if op_name == "import_binary":
            from .import_ops import import_memory_max
            cfg.import_memory = self.person.import_memory if self.person is not None else (import_memory_max(), 0)
        # what the op's KernelBox jobs ask of a placement: the request's, else a person's default
        cfg.placement_wait_s, cfg.placement_wait_from = op_placement_wait(cfg.placement_wait_s,
                                                                          placement_person)
        cfg.placement_wait_key = op_name in PLACEMENT_WAIT_OPS
        if getattr(run, 'family_kernels', None) is not None:
            cfg.op_held_kernels = run.family_kernels
        # the mark the worker gives each kernel the op writes (serve/kernel_marks.py:watching)
        cfg.mark_as = getattr(run, "mark_as", None)
        # the kernel the personal front let this request through as a build of (people.ADMITTED_BUILD_HEADER),
        # which a collect that compiles its build's proof on a person's serve reads (recompile_phased.proof_refusal)
        cfg.admitted_build = getattr(run, "admitted_build", None)
        # every patch record this op publishes carries its nonce, so reconciliation acts on
        # this op's records only
        cfg.op_nonce = uuid.uuid4().hex
        cfg.op_lane_kernels = lane_kernels
        # the KernelBox runs the op collects instead of sending (kbox_client.resuming)
        cfg.resume = resume
        # a pending run's submit, whose batch its follow job collects (serve/run_follow.py): the run id its result and
        # its snapshot take, which the dispatch drew, so it removes a snapshot whose submit never answered
        cfg.follow_split = follow_split
        # whether its speculative forks may run: the serve's gate file, read at every fork
        from . import fair_forks as _fair_forks
        cfg.fork_gate = _fair_forks.op_gate(self)
        # a job that looks at its own stop, which a human's cancel asks by this nonce
        cfg.op_stops = op_stop.op_stops(op_name, body)
        # A stamped op (serve/own_gpu.py) runs in its kernel's page worker, bound to its request. A
        # prelude job of its run (``final=False``: a deferred verify, a CPU job on the lane its
        # build is parked in) is not the stamped op and runs as an ordinary one.
        page_job = getattr(run, "page_job", None) if final else None
        cfg.page_gpu = page_job is not None
        relay = None
        witness = _patches_witness(self.workdir, art) if art else None

        def _killed_block(payload: dict, why: str) -> dict:
            """Attach what the kill actually left durable, and say it."""
            if witness is None:
                return payload
            try:
                moved = _reconcile_killed_worker(cfg, art, witness, why)
            except Exception as exc:            # never lose the verdict
                payload["committed"] = {
                    "reason": why, "reconcile_error": f"{type(exc).__name__}: {exc}"}
                return payload
            if moved is None:
                return payload                  # nothing durable moved
            payload["committed"] = moved
            payload["error"] = (payload.get("error", "") or "").rstrip(". ") \
                + ". It was NOT stopped before it committed: " + _killed_op_note(moved) + "."
            return payload

        w: Optional[dict] = None
        workflow = None

        def _cancelled() -> Tuple[int, dict]:
            self._await_cleanup(run, admit)
            payload = self._run_cancelled_payload(op_name, run)
            if payload["killed"]:
                payload["progress"] = _progress_view(lane)
                if w is not None:
                    partial = _take_partial_timings(
                        _partial_timings_path(cfg.workdir, fn,
                                              w["proc"].pid))
                    if partial:
                        payload["timings"] = partial
            return 409, _killed_block(
                payload, f"the {op_name} operation was cancelled by the user after this record was "
                "committed; its background verification, if any, died with the worker")

        def _decide(outcome: str, claim: bool = False, stopped: bool = False):
            """The op's own decision; -> (won, the worker it claimed)."""
            st, claimed = self._run_step(run, "decide", outcome=outcome,
                                         claim=claim, stopped=stopped)
            if st != "finishing":
                return False, None
            self._hook("run.decided", run=run, outcome=outcome)
            return True, claimed

        # a collect's build, by its token: a person's cancel stops it there (cancel._stops_cooperatively)
        tok = (body.get("upgrade_token") if op_name in UPGRADE_OPS
               and isinstance(body, dict) else None)
        st, _ = self._run_step(run, "job", job=op_name, lane=lane,
                               final=final, token=tok if isinstance(tok, str) else None,
                               nonce=cfg.op_nonce, stops=cfg.op_stops)
        if st != "starting":                   # cancelled before it began
            return _cancelled()
        try:
            # The clock starts before the spawn: a cold worker takes ~17 s, and the clock
            # the user sees and the one enforced must be the same.
            op_timeout = self._op_timeout_for(op_name, body, placement_wait_s=cfg.placement_wait_s)
            deadline = time.monotonic() + op_timeout
            # moved by a run's queue credit, never by more than the client's cap
            base_deadline = deadline
            dispatches: set = set()
            gpu_spans: dict = {}               # submission id -> (its first, its last batch signal)
            ktime_end = (body.get("_ktime_deadline") if op_name == "ktime" else None)
            if ktime_end is not None:
                # The worker stops at ktime_end itself and answers with its phase; the kill
                # waits a grace for that answer.  --op-timeout still bounds it.
                deadline = (ktime_end + _KTIME_REPLY_GRACE_S
                            if self.op_timeout is None else
                            min(deadline, ktime_end + _KTIME_REPLY_GRACE_S))
                if time.monotonic() >= ktime_end:
                    self._hook("run.deadline", run=run, where="dispatch", deadline=ktime_end)
                    won, _ = _decide("ktime_deadline")
                    if not won:
                        return _cancelled()
                    return 504, {"ok": False, "stage": "timeout",
                                 "code": "ktime_deadline",
                                 "error": "the total ktime budget expired before worker dispatch"}
            with self._lanes_lock:
                cur = lane.get("worker")
                cold_worker = not (cur is not None and cur["proc"].is_alive()) or (
                    lane.get("key") in GUEST_ARCH_LANES and cur.get("guest_arch") != body["_arch"])
            waited = False                     # for the warm parent of the op's workflow helpers
            if cold_worker:
                # held until the job is sent: there is no readiness handshake
                self.admit_stage(admit, "starting this kernel's worker (a fresh process)")
            self._hook("run.spawn", run=run, lane=lane,
                       deadline=deadline if ktime_end is None else ktime_end)
            if self._run_state(run) != "starting":
                return _cancelled()
            startup_end = min(deadline, ktime_end) if ktime_end is not None else deadline
            run.job_deadline = startup_end

            def startup_timeout():
                code = ("ktime_deadline" if ktime_end is not None
                        and time.monotonic() >= ktime_end else "worker_start_timeout")
                self._hook("run.deadline", run=run, where="worker startup", deadline=startup_end)
                won, _ = _decide(code)
                if not won:
                    return _cancelled()
                if cold_worker and w is not None:
                    self._discard_worker_of(lane, w, reason="the worker startup budget expired")
                return 504, {"ok": False, "stage": "timeout", "code": code,
                             "cold_worker": cold_worker, "killed": cold_worker and w is not None,
                             "error": "the operation budget expired during worker startup; "
                                      "nothing was dispatched"}

            try:
                if lane.get("key") in GUEST_ARCH_LANES:
                    # inline SASS for another arch: a worker holding that arch's scheduler, which may retire the
                    # lane's idle worker of another arch first (worker_pool.guest_arch_worker)
                    w = self.guest_arch_worker(lane, body["_arch"], run=run)
                else:
                    w = self._ensure_worker(lane, run=run)
                if (page_job is not None and w.get("relay") is not None
                        and not w["relay"].serves(page_job.sid)):
                    # A page worker serves one person for its life (own_gpu.PageRelay), so on a
                    # serve with several admins a helper left over from one admin's op never
                    # reaches another's page.
                    self._discard_worker_of(lane, w, kill=False,
                                            reason="its page worker served another person")
                    w = self._ensure_worker(lane, run=run)
                    cold_worker = True
            except _SpawnRefused as exc:
                if self._run_state(run) != "starting":
                    return _cancelled()
                if time.monotonic() >= startup_end:
                    return startup_timeout()
                if lane.get("key") in GUEST_ARCH_LANES and str(exc) != WARM_UNAVAILABLE:
                    # an arch lane whose old worker would not go (guest_arch_worker, which logs why): the visitor
                    # may try again, as when every lane is busy
                    from .guest_build import GUEST_BUSY
                    won, _ = _decide("guest arch lane busy")
                    return (503, dict(GUEST_BUSY)) if won else _cancelled()
                raise
            if time.monotonic() >= startup_end:
                return startup_timeout()
            from . import workflow_workers, zygote
            from .op_worker import _launches_nothing
            if op_name in ("ktime", "sass_trace") and not _launches_nothing(op_name, body):
                from ..ktime.driver.workflow import cpu_demand

                def note_wait():
                    nonlocal waited
                    waited = True
                    self.admit_stage(admit, "waiting for the warm parent its helpers fork from")
                # at most half the start-up budget left (and 150 s) for the parent's warm-up and the
                # helpers' forks, so the op still has the rest to run in plain processes when they
                # are not done by then (a fork already under way may still end late)
                wait_s = min(150.0, max(0.0, startup_end - time.monotonic()) / 2)
                workflow = workflow_workers.start(
                    self, zygote.zygote_for(self), cpu_demand(), until=time.monotonic() + wait_s,
                    cancelled=lambda: self._run_state(run) != "starting", on_wait=note_wait)
                w['workflow'] = workflow
                if time.monotonic() >= startup_end:
                    return startup_timeout()        # the finally below retires the helpers
            relay = w.get("relay")
            if (page_job is None) != (relay is None):
                # a stamped op only on a page worker, and an unstamped one never there
                won, _ = _decide("page worker mismatch")
                if not won:
                    return _cancelled()
                return 500, {"ok": False, "stage": "internal", "code": "page_worker_mismatch",
                             "error": f"{op_name} reached a worker that "
                                      + ("has no page relay" if relay is None else "relays to a page")}
            if relay is not None:
                relay.bind(page_job)
            # Commit the job to this worker.  A cancel before this move stops it unsent; one
            # after it kills this worker once the send below has returned.
            run.job_deadline = deadline
            st, _ = self._run_step(run, "send", worker=w)
            if st != "running":
                return _cancelled()
            send_done, send_failed = run.send_done, False
            from ..items import family
            # a guest build reads no store, and its worker's reply may name no descriptor (guests.ServeEnd)
            loan = family.lend(request=True) if family.in_scope() and lane.get("key") not in GUEST_LANES else None
            try:
                self._hook("run.send", run=run, worker=w)
                information, descriptors = workflow_workers.job(workflow)
                cfg.op_parent_pid = os.getpid()
                w["conn"].send((fn, cfg, body, loan.inventory() if loan is not None else None, information))
                if loan is not None:
                    loan.send(w["conn"], w["proc"].pid)
                workflow_workers.send(w["conn"], w["proc"].pid, descriptors)
            except (OSError, ValueError):
                send_failed = True
            finally:
                if loan is not None:
                    loan.close()
                send_done.set()
            if send_failed:
                won, claimed = _decide("broken job pipe", claim=True)
                if not won:
                    return _cancelled()
                if claimed is not None:
                    self._discard_lane_worker(lane, reason="job channel broke", worker=claimed)
                return 500, {"ok": False, "stage": "internal",
                             "error": f"{op_name} worker job channel broke"}
            if cold_worker or waited:
                self.admit_stage(admit, "running", lane=lane["key"])
            lane["progress"] = None
            while True:
                run.job_deadline = deadline    # a cooperative cancel's backstop reads it
                try:
                    if w["conn"].poll(0.25):
                        msg = w["conn"].recv()
                        if (isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "progress"):
                            # then straight on to the deadline check: a chatty worker
                            # must not outlive its timeout
                            self._note_progress(lane, admit, msg[1], tag=cfg.op_nonce, cfg=cfg)
                            # only this op's signals move its deadline, never a helper
                            # of an earlier op
                            credit = (_queue_credit_of(msg[1], cfg.op_nonce)
                                      if op_name in _QUEUE_CREDIT_OPS
                                      else 0.0)
                            line = _line_wait_of(msg[1], cfg.op_nonce)
                            if line is not None:
                                # a call of any op waiting for a place in the GPU line for all people is
                                # granted that wait, never past a ktime's own end, and the job KernelBox
                                # refused is no dispatch of the op's
                                if ktime_end is None:
                                    credit = max(credit, _line_credit_of(line))
                                dispatches.discard(line.get("refused"))
                                gpu_spans.pop(line.get("refused"), None)
                            if credit:
                                deadline = max(deadline, base_deadline + credit)
                            # A cold serve sized the cap off the fallback deadline; the
                            # worker may have learnt the boundary's real one since (the
                            # caps cache is shared on disk), and a batch signal says the op
                            # sent a polled job, whose wait for a placement may be longer.
                            # A ktime's own end moves with it, never past its total_timeout.
                            if (isinstance(msg[1], dict)
                                    and msg[1].get("signal") == "batch"
                                    and msg[1].get("tag") == cfg.op_nonce):
                                grown = self._op_timeout_for(op_name, body, polled=True,
                                                             placement_wait_s=cfg.placement_wait_s)
                                more = grown - op_timeout
                                if ktime_end is not None:
                                    asked = _ktime_asked_s(body) or float("inf")
                                    more = min(grown, asked) - min(op_timeout, asked)
                                if more > 0:
                                    base_deadline += more
                                    deadline += more
                                    op_timeout = grown
                                    if ktime_end is not None:
                                        ktime_end += more
                            sid = _dispatch_id_of(msg[1], cfg.op_nonce)
                            if sid is not None and msg[1].get("signal") == "batch":
                                # a batch signals at its submission, each poll and its end, timed
                                # when the worker sent it (op_worker._sink): this loop may read
                                # several at once
                                at = msg[1].get("sent_at")
                                at = at if isinstance(at, float) else time.monotonic()
                                gpu_spans[sid] = (min(gpu_spans.get(sid, (at,))[0], at),
                                                  max(gpu_spans.get(sid, (at, at))[1], at))
                            if (op_name != "ktime" and sid is not None and sid not in dispatches):
                                dispatches.add(sid)
                                if 1 < len(dispatches) <= _MAX_DISPATCH_ALLOWANCES:
                                    fresh = time.monotonic() + op_timeout
                                    if fresh > base_deadline:
                                        base_deadline = fresh
                                        deadline = max(deadline, fresh)
                        else:
                            if isinstance(msg,tuple) and len(msg) == 3:
                                reply_code,reply_body,inventory = msg
                                family.receive(w['conn'], inventory).join()
                                msg = reply_code,reply_body
                            self._hook("run.recv", run=run)
                            with self._lanes_lock:
                                keep_retired(run, msg)
                            if op_name in UPGRADE_OPS and isinstance(msg, tuple) and len(msg) == 2 \
                                    and isinstance(msg[1], dict):
                                # what the worker that ran this collect, a Verify's or one an op runs first, says it
                                # still holds once the collect has ended, noted before a cancel may claim the reply
                                # below and answer for it instead (worker_pool.note_phase_b)
                                self.note_phase_b(w, body, msg[1], True)
                            if time.monotonic() >= deadline:
                                self._hook("run.deadline", run=run, where="running", deadline=deadline)
                                won, claimed = _decide("hard timeout", claim=True)
                                if not won:
                                    return _cancelled()
                                code, payload = 504, self._hard_timeout_payload(
                                    op_name, body, lane, admit, claimed, cold_worker,
                                    op_timeout, _killed_block)
                                break
                            if isinstance(msg, tuple) and len(msg) == 2:
                                from . import run_follow
                                # a cancel from here on stops its follow job (lanes._run_move's late cancel)
                                run.submitted = run_follow.is_submitted(msg[1])
                            won, _ = _decide("result", stopped=(
                                isinstance(msg, tuple) and len(msg) == 2
                                and isinstance(msg[1], dict)
                                and msg[1].get("stage") == "cancelled"))
                            if not won:
                                return _cancelled()   # a cancel claimed it first
                            code,payload = msg
                            break
                except (EOFError, OSError):    # worker died / pipe broke
                    self._hook("run.eof", run=run)
                    won, claimed = _decide("worker died", claim=True)
                    if not won:
                        # a dead worker still on the lane (a cooperative cancel) is swept
                        # here, before the lane frees
                        self._discard_worker_of(
                            lane, w, reason=f"{op_name}: worker died after a cooperative cancel")
                        return _cancelled()
                    w["proc"].join(1)
                    exitcode = w["proc"].exitcode
                    if claimed is not None:
                        self._discard_lane_worker(
                            lane, reason=f"{op_name}: worker died (exitcode={exitcode})",
                            worker=claimed)
                    code, payload = 500, _killed_block({
                        "ok": False, "stage": "internal", "progress": _progress_view(lane),
                        "error": (f"{op_name} process exited without a result "
                                  f"(exitcode={exitcode})" + killed_words(exitcode)
                                  if exitcode is not None
                                  else f"{op_name} worker result channel broke")},
                        f"the {op_name} operation's worker died after this record "
                        "was committed; its background verification, if any, died with it")
                    if lane.get("key") in GUEST_LANES:
                        # whether it had answered a guest build before, for dispatch's retry
                        payload[WORKER_SERVED] = bool(w.get("served"))
                    break
                if time.monotonic() >= deadline:
                    self._hook("run.deadline", run=run, where="running", deadline=deadline)
                    won, claimed = _decide("hard timeout", claim=True)
                    if not won:
                        return _cancelled()
                    code, payload = 504, self._hard_timeout_payload(
                        op_name, body, lane, admit, claimed, cold_worker, op_timeout, _killed_block)
                    break
                drained = run_pending.line_wait_drained(admit, cfg)
                if drained is not None and self.ctl_stop_line_wait(w, cfg.op_nonce, run_pending.line_wait_seq(admit)):
                    # a release's drain while the op waits for a place with its last send refused, and the worker
                    # has stopped that wait between sends: nothing of it is at KernelBox, so it ends now with its
                    # worker (whose retire still cancels any run its journal names) and the person sends it
                    # again after the restart
                    won, claimed = _decide("restarting", claim=True)
                    if not won:
                        return _cancelled()
                    if claimed is not None:
                        self._discard_lane_worker(
                            lane, reason=f"{op_name}: the serve restarts while it waits for a place", worker=claimed)
                    code, payload = 503, drained
                    break
            # a killed op's only stage breakdown; garbage after one that returned timings
            partial = _take_partial_timings(_partial_timings_path(cfg.workdir, fn, w["proc"].pid))
            if (partial and isinstance(payload, dict) and payload.get("killed")
                    and "timings" not in payload):
                payload["timings"] = partial
            lane["progress"] = None
            # a ktime's capture asks for a fresh worker, and so does a run's hang_snapshot, which is one
            if isinstance(payload, dict) and payload.pop("_ktime_retire_worker", False):
                self._discard_worker_of(lane, w, reason="ktime asked for a fresh worker")
            if op_name == "ktime" and isinstance(payload, dict) \
                    and payload.get("code") in ("ktime_deadline", "ktime_tool_timeout", "ktime_tool_failed"):
                payload = _killed_block(payload, "ktime stopped after this record was committed")
            _add_usage(getattr(run, "usage", None),
                       payload.pop(OP_USAGE, None) if isinstance(payload, dict) else None,
                       gpu_spans, cold_worker)
            if isinstance(payload, dict):
                # the worker's word for the serve alone, which its record of parked builds took as the reply came
                payload.pop(HOLDS_BUILD, None)
            held = payload.pop(WORKER_PRIVATE, None) if isinstance(payload, dict) else None
            if isinstance(held, int):
                w["private_bytes"], w["served"] = held, True       # a guest build's reply carries it
            retire = payload.pop(RETIRE_WORKER, None) if isinstance(payload, dict) else None
            if retire:
                self._discard_worker_of(lane, w, reason=(retire if isinstance(retire, str)
                                                         else "a stopped build's phase B did not end"))
            if os.environ.get("KERNELSCOPE_OP_FRESH"):
                from . import run_follow
                if run_follow.is_submitted(payload):
                    # its journal names the batch until the dispatch has taken it over (run_follow.taken_from_worker):
                    # a retire now would cancel the batch its follow job is about to wait on
                    run.retire_worker = (lane, w)
                else:
                    self._discard_worker_of(lane, w, kill=False, reason="KERNELSCOPE_OP_FRESH")
            pin = w.get("pin")
            if pin is not None:
                # what the worker may keep memos of: the version its kernel's reference pins now
                # and every other kernel the request named, such as an explicit ref
                read = getattr(run, "family_kernels", None)
                if read is None:
                    from .op_worker import op_kernels
                    read = op_kernels(fn, cfg, body, op_label=op_name)
                w["pin"] = self._lane_pin(lane, pin, read)
            if (op_name in RECOMPILED_OPS
                    and isinstance(payload, dict)
                    and payload.get("ok") and payload.get("name")
                    and payload.get("source_path")):
                self._note_recompiled(payload)
            return code, payload
        finally:
            if relay is not None:
                relay.unbind(page_job)          # a later call of this worker ends at once
            try:
                from . import workflow_workers
                workflow_workers.retire(workflow)
                if w is not None:
                    w.pop('workflow', None)
            finally:
                self._run_job_exit(run, lane)

    def _hard_timeout_payload(self, op_name: str, body, lane: dict, admit,
                              claimed: Optional[dict], cold_worker: bool,
                              op_timeout: float, killed_block) -> dict:
        """The 504 of an op the hard timeout killed: the phase it died in and where its
        KernelBox job was, read before the discard."""
        prog = _progress_view(lane)
        with self._pending_lock:
            batch = dict(admit.get("batch") or {}) if isinstance(admit, dict) else {}
        exec_tier = _op_tier_kind(op_name, body) == "exec"
        try:
            from .. import kbox_client as _kc
            with _mcp.using(self.boundary_for(body)):
                ddl = _kc.dispatch_deadline_s()
        except Exception:            # noqa: BLE001 — words only
            ddl = None
        kb_words, kb_hint, kb_dispatch = _cap_dispatch_words(batch, exec_tier, ddl)
        if op_name == "recompile" and not batch.get("status"):
            kb_hint = _BUILD_TIMEOUT_HINT
        sweep = (self._discard_lane_worker(lane, reason=f"{op_name}: hard timeout",
                                           worker=claimed)
                 if claimed is not None else ([], []))
        payload = killed_block({
            "ok": False, "stage": "timeout", "killed": True, "progress": prog,
            "cold_worker": cold_worker,
            "error": ((_ktime_deadline_words(prog) + kb_words)
                      if op_name == "ktime" else
                      f"{op_name} exceeded the {op_timeout:.0f}s hard "
                      f"timeout{_timeout_phase_words(prog)}{kb_words}; the operation process was "
                      "terminated and the server is ready for the next request")},
            f"the {op_name} operation was killed by the hard timeout after this record was "
            "committed; its background verification, if any, died with the worker")
        if op_name == "ktime":
            payload["code"] = "ktime_deadline"
        if kb_hint:
            payload["hint"] = kb_hint
        if kb_dispatch:
            payload["dispatch"] = kb_dispatch
        # a hang on a launch nobody set: the op said so before it was killed
        with self._pending_lock:
            dl = (dict(admit["default_launch"]) if isinstance(admit, dict)
                  and isinstance(admit.get("default_launch"), dict) else None)
        if dl is not None:
            from .run import warning_first
            payload = warning_first(dict(payload, default_launch=dl))
        _note_sweep(payload, sweep)      # the compiler's own session, swept apart
        return payload

    def _run_job_exit(self, run: "_LaneRun", lane: dict) -> None:
        """Every exit of a _run_op job: an undecided job is decided as an error and its
        worker killed, a prelude's run goes back to ``admitted``, and a canceller still
        cleaning up is waited for, so the lane never frees beside it."""
        while True:
            with self._lanes_lock:
                st, claimed = run.state, None
                if st in ("starting", "running", "stopping"):
                    st, claimed = self._run_move(
                        run, "decide", outcome="internal error", claim=True)
            if claimed is not None:
                self._discard_lane_worker(
                    lane, reason=f"{run.job}: the serve side raised mid-job", worker=claimed)
            with self._lanes_lock:
                st = run.state
                if st == "finishing":
                    st, _ = self._run_move(run, "job_end")
                exited = run.job_exited
            if st != "cancelling":
                if exited is not None:
                    exited.set()
                return
            self._await_cleanup(run)

    def _note_progress(self, lane: dict, admit: Optional[dict], ev: dict,
                       tag: Optional[str] = None, cfg=None) -> None:
        """Keep the worker's latest phase on the lane and the pending row.  A side signal
        of this op (``stages.signal``) goes on the pending row only."""
        if not isinstance(ev, dict):
            return
        if "signal" in ev:
            data = ev.get("data")
            if ev.get("signal") in build_watch.KINDS:
                # a build's news for the page that holds build_watch, whichever op is running
                build_watch.post(ev["signal"], data)
                if ev["signal"] == "view" and cfg is not None and isinstance(data, dict) \
                        and isinstance(data.get("name"), str):
                    # the pane's pipeline column, modelled while the view reaches the page
                    from . import pipe_ops
                    pipe_ops.prime_artifact(cfg, data["name"] + ".fast")
                return
            mine = tag is None or ev.get("tag") == tag
            if admit is not None and ev.get("signal") == "batch" \
                    and isinstance(data, dict) and mine:
                with self._pending_lock:
                    if data.get("submission_id") != (admit.get("batch") or {}).get("submission_id"):
                        # how many KernelBox runs the op has sent (run_pending._resume_of)
                        admit["batches"] = admit.get("batches", 0) + 1
                    admit["batch"] = dict(data, at=time.monotonic())
                    if isinstance(data.get("submission_id"), str):
                        # the op's dispatches the line did not refuse (run_pending.line_wait_refused)
                        admit.setdefault("gpu_sends", {})[data["submission_id"]] = True
                    # a call that waited for a place in the GPU line was let in: its batch speaks now
                    admit.pop("line_wait", None)
            elif admit is not None and ev.get("signal") in ("line_send", "line_let_in") and mine:
                with self._pending_lock:
                    if ev["signal"] == "line_let_in":
                        lw = admit.pop("line_wait", None)  # KernelBox let its call in: the wait is over
                        if isinstance(lw, dict) and lw.get("refused") is None and not lw.get("at_submit") \
                                and admit.get("dispatched") is not None:
                            # the refused send was the blocking call last dispatched, which no batch speaks for:
                            # let in, it may run, so it is one of the op's dispatches the line did not refuse
                            admit.setdefault("gpu_sends", {})[admit["dispatched"]] = True
                    elif isinstance(admit.get("line_wait"), dict):
                        # a send is out, which KernelBox may let in (run_pending.line_wait_refused)
                        admit["line_wait"] = dict(admit["line_wait"], sent=True)
            elif admit is not None and _line_wait_of(ev) is not None and mine:
                with self._pending_lock:
                    batch = admit.get("batch") or {}
                    if data.get("refused") is not None and batch.get("submission_id") == data["refused"]:
                        # KernelBox refused that job a place in the line, so it never ran: no batch of the op's
                        admit.pop("batch")
                        admit["batches"] = max(0, admit.get("batches", 1) - 1)
                    # the refused send never reached the GPU: its batch, or else the blocking call last dispatched. A
                    # batch's submit KernelBox refused before it made a job was never dispatched, so it takes back none.
                    if not data.get("at_submit"):
                        refused = data.get("refused") if data.get("refused") is not None else admit.get("dispatched")
                        (admit.get("gpu_sends") or {}).pop(refused, None)
                    # read while it is fresh (run_pending.line_wait_of)
                    admit["line_wait"] = dict(data, at=time.monotonic())
            elif admit is not None and ev.get("signal") == "default_launch" \
                    and isinstance(data, dict) and mine:
                with self._pending_lock:
                    admit["default_launch"] = dict(data)
            elif admit is not None and ev.get("signal") == "dispatch" and mine:
                # a dispatch with no batch (profile_cubin): the earlier batch state no longer
                # applies, and the row names the call that is out and since when (run_pending)
                tool = str((data or {}).get("id") or "").split(":")[0] or "a GPU call"
                with self._pending_lock:
                    admit.pop("batch", None)
                    admit["dispatch"] = {"tool": tool, "at": time.monotonic()}
                    call_id = (data or {}).get("id")
                    if isinstance(call_id, str):
                        admit["dispatched"] = call_id
                        admit.setdefault("gpu_sends", {})[call_id] = True
            if ev.get("signal") != "phase_end" or not isinstance(data, dict) or not mine:
                return
            # a phase that hands back to no outer one (stages.phase_end sends no event), such
            # as a plan evaluation: the row says it ended rather than naming it on
            ev = {"stage": f"{data.get('stage')} ended", "sub": data.get("sub")}
        rec = dict(ev)
        rec["at"] = time.monotonic()
        # an update of the same open phase keeps its start, so "N s in this step" counts on
        prev = lane.get("progress")
        if (ev.get("update") and isinstance(prev, dict) and prev.get("stage") == ev.get("stage")):
            rec["at"] = prev.get("at", rec["at"])
            rec["elapsed_ms"] = prev.get("elapsed_ms", rec.get("elapsed_ms"))
        lane["progress"] = rec
        if admit:
            stage = str(ev.get("stage") or "running")
            sub = ev.get("sub")
            self.admit_stage(admit, f"{stage}: {sub}" if sub else stage)
            with self._pending_lock:
                admit["progress"] = rec
                if not ev.get("update"):
                    # a new phase after a dispatch: its call answered
                    admit.pop("dispatch", None)
