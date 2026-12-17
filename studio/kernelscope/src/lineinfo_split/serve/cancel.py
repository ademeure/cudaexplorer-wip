"""/api/cancel: each cancel is one move of the lane run it finds, decided under _lanes_lock,
then the cleanup that move claimed."""
from __future__ import annotations

import os
import threading
import time
from typing import List, Optional, Tuple

from . import fastload_status as _fastload_status
from . import phased
from .lanes import (UPGRADE_OPS, _CLEANUP_STAGE, _LANE_SASSDUMP, _RUN_LANE_SUFFIX, _LaneRun, _coop_what,
                    _fan_out, _is_live_run, _join, _lane_artifact, _note_sweep, _start_or_run,
                    gpu_job_words)
from .op_table import _unstoppable
from .principal import one_person, person_of, resolve_role
from .run_pending import line_wait_refused, line_wait_seq
from .validate import _sanitize_name
from .worker_pool import _spawn_sassdump_worker

# How long a cancel's reply waits for the run to settle before it answers its decided
# mode with ``cleanup: "pending"``; the lane stays busy until the cleanup is over.
_CANCEL_REPLY_BOUND_S = 10.0
_KILLED_NOTE = "the operation process was killed; the next request warms a fresh worker"
# how long a live worker gets to send batch_cancel for an early run's GPU batches
_BATCH_CANCEL_S = 3.0
# A build past its commit point publishes its own result, which a kill would cut off halfway (a
# fast view without its marker), so a cooperative cancel waits for the job's own answer until the
# op's own deadline (``run.job_deadline``) plus this margin. The op's hard timeout answers first
# unless the op itself is stuck; the fallback stands in for a deadline the run does not know yet.
_PAST_COMMIT_MARGIN_S = 30.0
_PAST_COMMIT_FALLBACK_S = 900.0


def _coop_note(job) -> str:
    return f"the {_coop_what(job)} stopped at a checkpoint; the warm worker survives"


def _past_commit(ctl: dict) -> bool:
    """The control channel's answer says the job's build had answered or committed before the stop
    reached it: every build it names finished, and none stopped or still runs."""
    return (not ctl.get("failed") and not ctl["stopped"] and not ctl["running"]
            and ctl["jobs"] > 0 and ctl["finished"] >= ctl["jobs"])


def _not_yours(base: dict, actor, op) -> dict:
    return dict(base, mode="not_yours", actor=actor or "unknown", op=op,
                note="another principal's work: nothing was stopped")


def _may_stop(owner: Optional[str], actor) -> bool:
    """Whether a cancel made for ``owner`` (CancelRoutesMixin._cancel_as) may stop work that ``actor``
    started: anything when ``owner`` is None, else the owner's own work and, for a person, the work of
    the agents whose tokens name that person as their owner (principal.person_of)."""
    if owner is None or actor == owner:
        return True
    return owner.startswith("human:") and person_of(actor) == owner


def cancel_owner(srv, actor) -> Optional[str]:
    """The cancel ``owner`` for ``actor`` on ``srv``: None, who may stop anything, for an admin
    (principal.resolve_role) and for the human of a serve with one person (principal.one_person);
    the principal itself for everyone else (:func:`_may_stop`). So an agent never kills the op a
    person waits on, and on a serve several people share (a public serve, a shared self-host) one
    person never stops another's work, by a cancel or a build's preempt."""
    actor = str(actor or "unknown")
    if not actor.startswith("human:"):
        return actor
    return None if one_person(srv) or resolve_role(actor) == "admin" else actor


def _by_person(owner: Optional[str]) -> bool:
    """Whether a cancel made for ``owner`` is a person's, which first asks a build to stop at a
    checkpoint (_stops_cooperatively); an agent's cancel kills."""
    return owner is None or owner.startswith("human:")


def _stops_cooperatively(run) -> bool:
    """A running job with a worker that a human's cancel first asks to stop at a checkpoint: a
    collect (lanes.UPGRADE_OPS, a kernel's or a project target's), whose worker stops the phase B it
    collects (named by the upgrade token) or waits for its save once phase B has ended, or a job that
    looks at its own stop, a phased recompile (named by its op nonce, serve/op_stop.py)."""
    return (run.state == "running" and run.worker is not None
            and (run.job in UPGRADE_OPS or bool(getattr(run, "job_stops", False))))


class CancelMixin:
    """LiveServer's cancel moves and their cleanups."""

    def cancel_by_id(self, actor: str, cancel_id: str,
                     grace: float = 4.0, coop: bool = False) -> dict:
        """Stop every request ``actor`` sent with ``cancel_id`` and refuse later ones.

        Always the caller's own actor.  The tombstone is written and every admitted record
        of the id marked under _pending_lock (a request not yet a lane run then registers
        cancelled); then one hold of _lanes_lock decides every live run of those records.
        ``coop``: a human's cancel of a running recompile_upgrade or phased recompile asks its
        build to stop at a checkpoint, as a cancel by name does."""
        now = time.monotonic()
        key = (actor, cancel_id)
        with self._pending_lock:
            holds = self._tombstone_locked(key, now)
            recs = list((self._by_cancel_id.get(key) or {}).values())
            # one this cancel refuses at registration is its own stop, not an earlier one's
            fresh = {rec["id"] for rec in recs
                     if not rec.get("cancelled_by_id")
                     and not rec.get("cancelled_by")}
            for rec in recs:
                rec["cancelled_by_id"] = True
            unstoppable = [dict(rec) for rec in recs
                           if _unstoppable(rec)
                           and rec.get("stage") == "running"]
        decided, waiting = [], []
        with self._lanes_lock:
            ids = {rec["id"] for rec in recs}
            runs = [r for r in self._live_runs_locked()
                    if isinstance(r.admit, dict) and r.admit.get("id") in ids]
            ran = {r.admit.get("id") for r in runs}
            busy_ids = {u["id"] for u in unstoppable}
            for rec in recs:
                if rec["id"] not in ran and rec["id"] not in busy_ids and not rec.get("registered"):
                    waiting.append(rec)          # refused where it waits
            for r in runs:
                before = r.state
                stop = coop and _stops_cooperatively(r)
                after, claimed = self._run_move(r, "stop" if stop else "cancel", by=actor)
                decided.append((r, before, after, claimed, self._cancel_snap(r)))
        rows: List[Optional[dict]] = [None] * len(decided)

        def _outcome(i, r, before, after, claimed, snap):
            lane = snap.get("job_lane") or (r.lanes[0] if r.lanes else None) \
                or self.lane_by_key(r.keys[0] if r.keys else "@misc")
            try:
                res = self._cancel_outcome(lane, r.get("name"), r, before,
                                           after, claimed, snap, grace)
            except Exception as exc:
                res = {"mode": "error", "error": f"{type(exc).__name__}: {exc}"}
            res["lane"] = r.get("lane")
            if before == "queued":
                res["queued"] = True
            if (before == "cancelled" and res.get("already")
                    and isinstance(r.admit, dict)
                    and r.admit.get("id") in fresh
                    and r.admit.get("refused_by_mark")):
                # registered between this cancel's two holds, refused by its own mark
                res.pop("already", None)
                res.update(queued=True, note="read, not yet running: it "
                           "was refused when it registered")
            rows[i] = res
        _fan_out(_outcome, decided, "cancel-by-id")
        out = [r for r in rows if r is not None]
        for rec in waiting:
            out.append({"name": rec.get("name"), "cancelled_op": rec.get("op"),
                        "mode": "cancelled", "queued": True,
                        "note": "read, not yet running: it is refused where it waits"})
        for rec in unstoppable:
            out.append({"name": rec.get("name"), "cancelled_op": rec.get("op"),
                        "mode": "running_unstoppable",
                        "note": "this op runs in the server process with no "
                                "checkpoint; it finishes on its own (it is short)"})
        modes = {r.get("mode") for r in out}
        top = ("killed" if "killed" in modes else
               "cancelled" if modes & {"cancelled", "cooperative"} else
               "stopping" if "stopping" in modes else
               "running_unstoppable" if modes == {"running_unstoppable"}
               else "idle")
        reply = {"ok": True, "cancel_id": cancel_id, "mode": top,
                 "cancelled": out, "blocks_future": holds}
        if top == "idle":
            reply["note"] = ("none of this id's requests was running; "
                             + ("any that arrives later is refused"
                                if holds else "the tombstone cap is full, so "
                                "a request that arrives later is NOT refused"))
        if any(r.get("cleanup") == "pending" for r in out):
            reply["cleanup"] = "pending"
        return reply

    def ctl_cancel(self, w: dict, name: str, grace: float, token: Optional[str] = None) -> dict:
        """Ask the lane worker, on its control channel, to stop ``name``'s phase-B builds
        (with ``token``: only the one parked under it) -> ``{"stopped", "jobs", "finished",
        "running"}`` (see op_worker._control_loop).  A channel in trouble answers
        ``failed``: it cannot say nothing runs, so the caller falls back to a kill."""
        msg = {"cancel_name": name, "grace": grace}
        if token:
            msg["token"] = token
        return CancelMixin._ctl_ask(w, msg, grace)

    def ctl_stop_op(self, w: dict, nonce: Optional[str], grace: float) -> dict:
        """Ask the lane worker to stop the op it runs under ``nonce`` (serve/op_stop.py), never a
        phase-B build -> the same answer as :meth:`ctl_cancel`, ``failed`` included."""
        if not isinstance(nonce, str) or not nonce:
            return {"stopped": False, "jobs": 0, "finished": 0, "running": 0, "failed": True}
        return CancelMixin._ctl_ask(w, {"stop_op": nonce, "grace": grace}, grace)

    @staticmethod
    def ctl_stop_line_wait(w: Optional[dict], nonce: Optional[str], seq: Optional[int] = None) -> bool:
        """Whether the lane worker, asked on its control channel, stopped the wait for a place of the op it runs
        under ``nonce`` between sends (kbox_client.stop_line_wait): the wait that follows the op's refusal ``seq``,
        which the row named, with none of the op's GPU calls past the line, so no send of it is out, none will go,
        and none ran. A send that is out, a later wait, a call that got past the line, no such wait, or a channel
        in trouble answers False. A release's drain (op_runner.py) and a cancel's note (:meth:`_cancel_outcome`)
        say nothing of the run reached KernelBox only on True."""
        if w is None or not isinstance(nonce, str) or not nonce:
            return False
        return CancelMixin._ctl_ask(w, {"line_stop": nonce, "seq": seq}, 1.0, raw=True).get("line_stopped") is True

    @staticmethod
    def _ctl_ask(w: dict, msg: dict, grace: float, raw: bool = False) -> dict:
        """One request on the worker's control channel, read past a late status answer. It uses
        nothing of the server, so ctl_cancel can be called unbound. ``raw``: the reply as the
        worker sent it, else the stop answer's shape."""
        none = {"stopped": False, "jobs": 0, "finished": 0, "running": 0}
        failed = dict(none, failed=True)
        ctl = w.get("ctl")
        lock = w.get("ctl_lock")
        if ctl is None or lock is None:
            return failed
        with lock:
            try:
                ctl.send(msg)
                deadline = time.monotonic() + grace + 2.0
                reply = None
                while ctl.poll(max(0.0, deadline - time.monotonic())):
                    reply = ctl.recv()
                    from .worker_pool import _accept_status
                    if _accept_status(w, reply) and 'peak_rss' not in msg:
                        reply = None
                        continue
                    if not _fastload_status.is_answer(reply):
                        break
                    # a timed-out status query's late, tagged answer: not ours
                    w[_fastload_status.PENDING] = False
                    reply = None
                if reply is not None:
                    if isinstance(reply, dict) and raw:
                        return dict(reply)
                    if isinstance(reply, dict):
                        out = dict(none)
                        out["stopped"] = bool(reply.get("stopped"))
                        for k in ("jobs", "finished", "running"):
                            out[k] = int(reply.get(k) or 0)
                        return out
            except (OSError, EOFError, ValueError):
                pass
            # a late reply would answer a future cancel as its own: retire the channel
            try:
                ctl.close()
            except Exception:
                pass
            w["ctl"] = None
        return failed

    def cancel_lane(self, lane: dict, grace: float = 4.0,
                    owner: Optional[str] = None, expect: Optional[dict] = None, _coop: bool = True,
                    actor: Optional[str] = None, reason: Optional[str] = None) -> dict:
        """Interrupt whatever this lane is doing (docs/CONCURRENCY.md "/api/cancel").

        The lane's run is read and the cancel's move made in one hold of _lanes_lock; the
        op's completion takes the same lock, so whichever comes first decides.  A
        ``starting`` job stops unsent (the worker stays warm); a ``running`` one has its
        worker claimed, killed and swept before the op answers; a human's cancel of a
        running recompile_upgrade or phased recompile, or of an idle lane's phase B, first
        asks the build to stop cooperatively.  ``owner``: None when this may stop anything, else
        the principal whose work alone this may stop (:func:`_may_stop`; ``not_yours`` otherwise).
        ``expect``: act only while that run holds the lane (else ``raced`` or ``idle``).
        ``reason``: why, for the op's own answer (lanes.NEWER_BUILD)."""
        nm = (lane["key"].split(":", 1)[1] if lane["key"].startswith("artifact:") else lane["key"])
        idle = {"name": nm, "mode": "idle", "note": "nothing is running for this artifact"}
        raced = {"name": nm, "mode": "raced",
                 "note": "the lane changed while this cancel ran: the op it saw has ended, and the "
                         "op now running was not stopped — cancel again to stop that one"}
        ended = {"name": nm, "mode": "idle",
                 "note": "the op this cancel saw ended before it could be "
                         "stopped; nothing is running now"}
        self._hook("cancel.decide", lane=lane, expect=expect)
        run = ghost = bg = None
        before = after = claimed = None
        with self._lanes_lock:
            busy = lane.get("busy")
            if expect is not None and busy is not expect:
                return dict(raced if busy is not None else ended)
            if busy is None:
                w = lane.get("worker")
                if w is None or not w["proc"].is_alive():
                    return dict(idle)
                bg = w
            elif not _is_live_run(busy):
                # a busy record no live thread holds: its work has no one to answer, so anyone may
                # release it, or one person's dead request would keep a shared lane from everyone
                ghost = busy
            elif not _may_stop(owner, busy.get("actor")):
                return _not_yours({"name": nm}, busy.get("actor"), busy.get("op"))
            else:
                run, before = busy, busy.state
                coop = _coop and _by_person(owner) and _stops_cooperatively(run)
                after, claimed = self._run_move(run, "stop" if coop else "cancel", by=owner,
                                                reason=reason)
                snap = self._cancel_snap(run)
        if bg is not None:
            box: dict = {}

            def _bg():
                box["res"] = self._cancel_background(lane, nm, bg, grace, owner, idle, raced,
                                                     actor=actor)
            stopper = threading.Thread(target=_bg, daemon=True,
                                       name="cancel-phase-b")
            _start_or_run(stopper)
            _join(stopper, _CANCEL_REPLY_BOUND_S)
            if "res" not in box:
                with self._lanes_lock:
                    b = lane.get("busy")
                    asked = _is_live_run(b) and b.get("op") == "phase_b"
                if not asked:
                    # its lock wait is 1 s, so its answer is near; never say "stopping"
                    # before the stop was asked
                    _join(stopper, 2.0)
            if "res" in box:
                return box["res"]
            return {"name": nm, "mode": "stopping", "cleanup": "pending",
                    "note": "the background split+verify was asked to stop "
                            "and has not answered yet; the lane stays busy until it has"}
        if ghost is not None:
            return self._release_ghost(lane, nm, ghost, raced, ended,
                                       grace=grace, owner=owner, actor=actor)
        return self._cancel_outcome(lane, nm, run, before, after, claimed, snap, grace)

    @staticmethod
    def _cancel_snap(run: "_LaneRun") -> dict:
        """What a cancel's reply and cleanup need of a run, read with its decision."""
        return {"op": run.get("op"), "job": run.job, "outcome": run.outcome,
                "job_lane": run.job_lane, "send_done": run.send_done,
                "worker": run.worker, "token": run.job_token, "job_exited": run.job_exited,
                "actor": run.get("actor"),
                "nonce": getattr(run, "job_nonce", None),
                "stops": bool(getattr(run, "job_stops", False)),
                # its GPU call was waiting for a place in the GPU line for all people (kbox_client), its
                # last send refused and none out since: nothing of it was at KernelBox
                "line_wait": line_wait_refused(run.admit), "line_seq": line_wait_seq(run.admit),
                "decision": dict(run.cancel or {})}

    def _await_settled(self, run: "_LaneRun",
                       job_exited: Optional[threading.Event] = None,
                       bound: Optional[float] = None) -> bool:
        """Wait until a decided run has settled: a cooperative stop's decision, then the
        canceller's kill and sweep, then the job's own exit.  False when ``bound`` ran out:
        the caller answers ``cleanup: "pending"``."""
        deadline = time.monotonic() + (_CANCEL_REPLY_BOUND_S if bound is None else bound)

        def left():
            return max(0.0, deadline - time.monotonic())
        settled = run.stop_settled
        if settled is not None and not settled.wait(left()):
            return False
        with self._lanes_lock:
            waiting = run.state in ("cancelling", "cancelled")
        if waiting and not run.cleaned.wait(left()):
            return False
        if job_exited is not None and not job_exited.wait(left()):
            return False
        return True

    def _cancel_outcome(self, lane: dict, nm: str, run: "_LaneRun",
                        before: str, after: str, claimed: Optional[dict],
                        snap: dict, grace: float = 4.0) -> dict:
        """The reply of a cancel that found a live run, plus the cleanup its move claimed:
        kill, sweep, then ``cleaned`` in a finally, so the op answers and frees the lane
        only after.  A cancel that finds an earlier one still at work answers the same."""
        op, job, decision = snap["op"], snap["job"], snap["decision"]
        res = {"name": nm, "cancelled_op": op}
        if job and job != op:
            res["job"] = job
        if after == "stopping" and before == "running":
            return self._cancel_coop(lane, nm, run, snap, grace, res)
        if after == "cancelling" and before != "cancelling":
            self._hook("cancel.cleanup", run=run, worker=claimed)
            box: dict = {"sweep": ([], [])}

            def _cleanup():
                sweep: Tuple[list, list] = ([], [])
                try:
                    if snap.get("line_wait"):
                        # the row said the run's last send was refused; it holds only once the worker has stopped
                        # that wait before the kill, so no send of it went out in between
                        box["line_stopped"] = self.ctl_stop_line_wait(claimed, snap.get("nonce"), snap.get("line_seq"))
                    sweep = self._kill_claimed(snap, claimed, grace, job or op)
                finally:
                    box["sweep"] = sweep
                    run.batches_cancelled = list(snap.get("batches_cancelled") or [])
                    run.batches_freed = list(snap.get("batches_freed") or [])
                    self._run_step(run, "cleaned", sweep=sweep)
            # on its own thread so the reply stays bounded (a hung sweep once held it past
            # every client timeout); the lane stays busy until `cleaned`
            cleaner = threading.Thread(target=_cleanup, daemon=True,
                                       name="cancel-cleanup")
            _start_or_run(cleaner)
            _join(cleaner, _CANCEL_REPLY_BOUND_S)
            sweep = box["sweep"]
            note = _KILLED_NOTE
            if snap.get("batches_cancelled"):
                freed = list(snap.get("batches_freed") or [])
                note += gpu_job_words(snap["batches_cancelled"], freed)
                res["batches_cancelled"] = list(snap["batches_cancelled"])
                res["batches_freed"] = freed
            elif box.get("line_stopped"):
                note += (" — it was waiting for a place in the GPU line for all people, so none of it had "
                         "reached the GPU")
            elif (job or op) in ("sassrun", "trace", "profile", "project_run",
                                 "project_trace", "ref_compare", "sweep", "bench_pair"):
                note += (" — a dispatch already on the GPU boundary may "
                         "still run to completion there")
            if cleaner.is_alive():
                res.update(mode="killed", state="cancelling", note=note, cleanup="pending")
                return res
            res.update(mode="killed", state="cancelled", note=note)
            _note_sweep(res, sweep)
            return res
        mode = decision.get("mode")
        if before != after:
            res.update(mode=mode, state=after)
            if mode == "cooperative":
                res["note"] = _coop_note(job)
            elif before == "finishing":
                if not self._await_settled(run, snap.get("job_exited")):
                    res["cleanup"] = "pending"
                res["note"] = (f"{job} had ended; {op} stops before its own job")
            else:
                res["note"] = ("the op had not sent its job to a worker yet: it "
                               "stops before running, and nothing was killed")
            return res
        if before in ("cancelling", "cancelled", "stopping"):
            # an earlier cancel decided: its answer is this one's, once the run settled
            self._hook("cancel.wait", run=run)
            settled = self._await_settled(run, snap.get("job_exited"))
            if not settled:
                res["cleanup"] = "pending"
            with self._lanes_lock:
                decision = dict(run.cancel or {})
                after = run.state
            mode = decision.get("mode")
            if mode is None and not settled:
                res.update(mode="stopping", state=after, already=True,
                           note="an earlier cancel asked this op to stop; it has not answered yet, "
                                "and the op's own answer gives the outcome")
                return res
            if mode == "idle":
                res.update(mode="idle", state=after,
                           note="the op answered before the earlier cancel's "
                                "stop took; nothing was stopped")
                return res
            if mode is None:
                res.update(mode="idle", state=after,
                           note="the op ended before the earlier cancel's "
                                "stop decided; nothing was stopped")
                return res
            res.update(mode=mode, state=after,
                       already=True, note="an earlier cancel already stopped this op"
                            + (" and is still cleaning up"
                               if after == "cancelling" else ""))
            return res
        if mode == "cooperative":
            res.update(mode="cooperative", state=after,
                       note=f"the {_coop_what(job)} stopped at a checkpoint and the "
                            "op answered with that; the warm worker survives")
            return res
        if getattr(run, "following", False) and run.final:
            # the follow job decided (run_follow._collect_and_finish): the run's GPU result is in and being filed
            res.update(mode="idle", state=after,
                       note="the run's GPU result is in and it is being filed: it finishes, and the cancel stopped "
                            "nothing")
            return res
        if run.late_cancel is not None:
            # a run whose submit had just answered: its follow job begins stopped, and cancels its batch
            res.update(mode="cancelled", state=after,
                       note="the run's batch had just gone out: it stops before it waits for its GPU, and its "
                            "KernelBox GPU job is cancelled")
            return res
        res.update(mode="idle", state=after,
                   note="the op already has its answer"
                        + (f" ({snap['outcome']})" if snap["outcome"] else "")
                        + "; nothing was stopped")
        return res

    def _cancel_coop(self, lane: dict, nm: str, run: "_LaneRun", snap: dict,
                     grace: float, res: dict) -> dict:
        """A human's cancel of a running recompile_upgrade or phased recompile: ask the build to
        stop at a checkpoint.  The stop is not the decision: the job's own answer settles the
        run, unless it cannot be asked or does not answer within ``grace`` + 2 s, when the
        canceller escalates to a kill.  A build already past its commit point gets until its
        own deadline instead, so it publishes its result whole.  The reply is read from the
        settled run."""
        what = _coop_what(snap["job"])
        t0 = time.monotonic()
        box: dict = {"sweep": ([], []), "past_commit": False}
        stopper = threading.Thread(
            target=self._cancel_coop_stop, args=(nm, run, snap, grace, box),
            daemon=True, name="cancel-coop")
        _start_or_run(stopper)
        _join(stopper, _CANCEL_REPLY_BOUND_S)
        if stopper.is_alive():
            with self._lanes_lock:
                state = run.state
                mode = (run.cancel or {}).get("mode")
            if mode is not None:
                note = "decided; its cleanup is still running"
            elif box["past_commit"]:
                note = (f"the {what} had passed its commit point when the stop reached it, so it "
                        "is publishing its own result; the op's own answer gives the outcome")
            else:
                note = (f"the {what} was asked to stop at a checkpoint and has not "
                        "answered yet; the op's own answer gives the outcome")
            res.update(mode=mode or "stopping", state=state, cleanup="pending", note=note)
            return res
        left = max(0.0, _CANCEL_REPLY_BOUND_S - (time.monotonic() - t0))
        settled = self._await_settled(run, snap.get("job_exited"), bound=left)
        sweep = box["sweep"]
        if not (sweep[0] or sweep[1]):
            sweep = getattr(run, "sweep", None) or sweep   # another claimant's kill
        with self._lanes_lock:
            mode = (run.cancel or {}).get("mode")
            state, outcome = run.state, run.outcome
        if not settled:
            res["cleanup"] = "pending"
        if mode is None:
            res.update(mode="stopping", state=state, cleanup="pending",
                       note="the stop could not be asked or did not take; "
                            "the op's own answer gives the outcome")
            return res
        res.update(mode=mode, state=state)
        if mode == "cooperative":
            res["note"] = _coop_note(snap["job"])
        elif mode == "cancelled":
            res["note"] = ("the verification this op ran first had finished before the stop "
                           "reached it; the op stops before its own job, and nothing was killed")
        elif mode == "idle" and outcome != "result":
            # the op decided first, but not on its build's answer: a hard timeout, a dead worker
            res["note"] = ((f"the {what} had passed its commit point when the stop reached it, "
                            "but " if box["past_commit"] else "before the stop took, ")
                           + f"the op ended without its result ({outcome or 'no answer'}); its "
                           "own reply says what happened, and this cancel stopped nothing")
        elif mode == "idle" and box["past_commit"]:
            res["note"] = (f"the {what} had passed its commit point when the stop reached it, "
                           "so it published its own result, which stands; nothing was stopped")
        elif mode == "idle":
            res["note"] = ("the op answered before the stop took: its own "
                           "result stands, and nothing was stopped")
        elif box["past_commit"]:
            res["note"] = (f"the {what} had passed its commit point, but no answer came by the "
                           "op's own deadline, so its worker was killed; the next request warms "
                           "a fresh worker")
            _note_sweep(res, sweep)
        else:
            res["note"] = (f"the {what} did not stop at a checkpoint, "
                           "so its worker was killed; the next request warms a fresh worker")
            _note_sweep(res, sweep)
        return res

    def _kill_claimed(self, snap: dict, claimed: Optional[dict], grace: float,
                      what) -> Tuple[list, list]:
        """Kill once the send has returned, so the worker killed is one the job reached; or
        after ``grace`` (at least 1 s), since a worker that does not read its pipe is not
        worth keeping and the kill unblocks the send."""
        if snap["send_done"] is not None:
            snap["send_done"].wait(max(1.0, grace))
        # no GPU run is left waiting at Modal for nobody: for a #run collect, the early run it
        # collects, on the artifact's own worker, which lives on
        ids: List[str] = []
        freed: List[str] = []
        lane_key = (snap["job_lane"] or {}).get("key") or ""
        if lane_key.endswith(_RUN_LANE_SUFFIX) and (snap["job"] or snap["op"]) == "sassrun":
            # only those already running when the cancel decided: a newer build's is not this one
            ids += self.cancel_early_runs(_lane_artifact(lane_key),
                                          before=snap["decision"].get("at") or time.time(),
                                          actor=snap.get("actor"), freed=freed)
        if claimed is None:
            snap["batches_cancelled"], snap["batches_freed"] = ids, freed
            return [], []
        try:
            # the killed worker's own runs, cancelled from its journal once it is dead
            return self._discard_lane_worker(snap["job_lane"], kill=True,
                                             reason=f"cancelled by the user ({what})",
                                             worker=claimed)
        finally:
            snap["batches_cancelled"] = ids + list(claimed.get("batches_cancelled") or [])
            snap["batches_freed"] = freed + list(claimed.get("batches_freed") or [])

    def cancel_batches(self, w: Optional[dict], label: str,
                       grace: float = _BATCH_CANCEL_S, freed: Optional[list] = None,
                       **only) -> List[str]:
        """Ask a live worker that stays alive, on its control channel, to cancel the early runs
        ``label`` names (``early:<name>``; ``only``: their ``before`` and ``actor``) and send
        batch_cancel for their KernelBox batches -> the ids KernelBox answered. Those whose GPU
        work KernelBox said had stopped also go on ``freed``. Best effort: a worker that does
        not answer within ``grace`` plus 2 s answers nothing."""
        if not w or w.get("ctl") is None or not w["proc"].is_alive():
            return []
        reply = CancelMixin._ctl_ask(w, {"cancel_batches": label, "grace": grace, **only},
                                     grace, raw=True)
        reply = reply if isinstance(reply, dict) else {}

        def ids_of(key):
            got = reply.get(key)
            return [x for x in got if isinstance(x, str)] if isinstance(got, list) else []
        if freed is not None:
            freed += ids_of("freed_batches")
        return ids_of("cancelled_batches")

    def cancel_early_runs(self, nm: Optional[str], before: float,
                          actor: Optional[str] = None,
                          freed: Optional[list] = None) -> List[str]:
        """Cancel the early runs of ``nm`` (serve/early_run.py) that its artifact lane's warm
        worker started before ``before`` (time.time()) for ``actor``: their GPU batches, and
        their results unfiled. The ids whose GPU work KernelBox said had stopped go on
        ``freed``."""
        if not nm:
            return []
        with self._lanes_lock:
            ln = self.lane_get("artifact:" + nm)
            w = ln.get("worker") if ln is not None else None
        return self.cancel_batches(w, "early:" + nm, before=before, actor=actor, freed=freed)

    def _cancel_coop_stop(self, nm: str, run: "_LaneRun", snap: dict,
                          grace: float, box: dict) -> None:
        self._hook("cancel.cleanup", run=run, worker=snap["worker"])
        sweep: Tuple[list, list] = ([], [])
        escalated = False
        try:
            if snap.get("stops"):
                # the job's own stop, by its nonce: the build it runs, never a phase B it parked
                ctl = self.ctl_stop_op(snap["worker"], snap.get("nonce"), grace)
            else:
                subject = _lane_artifact(snap["job_lane"]["key"]) or nm
                ctl = self.ctl_cancel(snap["worker"], subject, grace, token=snap["token"])
            past = box["past_commit"] = _past_commit(ctl)
            if past:
                # the build publishes its own result: a kill now would cut it off halfway
                self._await_own_answer(run)
            elif ctl["stopped"] or (ctl["jobs"] and not ctl["running"] and not ctl.get("failed")):
                if run.stop_settled is not None:
                    run.stop_settled.wait(grace + 2.0)   # the job's answer decides
            with self._lanes_lock:
                st, claimed = run.state, None
                if st == "stopping":
                    st, claimed = self._run_move(run, "escalate", past_commit=past)
                    escalated = True
            if escalated:
                sweep = self._kill_claimed(snap, claimed, grace, snap["job"])
        finally:
            box["sweep"] = sweep
            if escalated:
                self._run_step(run, "cleaned", sweep=sweep)

    @staticmethod
    def _await_own_answer(run: "_LaneRun") -> bool:
        """Wait for the job's own answer to a stop that came after its commit point, until the
        op's own deadline plus a margin -> whether it came. The deadline is read again each
        second, because the op moves it (a queue credit, a second dispatch)."""
        settled = run.stop_settled
        if settled is None:
            return True
        t0 = time.monotonic()
        while not settled.wait(1.0):
            end = getattr(run, "job_deadline", None)
            if end is None:
                end = t0 + _PAST_COMMIT_FALLBACK_S
            if time.monotonic() >= end + _PAST_COMMIT_MARGIN_S:
                return False
        return True

    def _release_ghost(self, lane: dict, nm: str, ghost: dict, raced: dict,
                       ended: dict, grace: float = 4.0, owner: Optional[str] = None,
                       actor: Optional[str] = None) -> dict:
        """Release a ``busy`` record no live thread will end.  Only the ghost's lanes whose
        locks this can take are touched; there the ghost is replaced, in one hold, by a
        cleanup run of this thread straight in ``cancelling`` (a second cancel waits and
        answers the same), the worker it left is killed and swept, and only then is the
        run ended, before the locks are let go."""
        lanes = list(getattr(ghost, "lanes", None) or [])
        if not any(ln is lane for ln in lanes):
            lanes.append(lane)
        taken = [ln for ln in lanes if ln["lock"].acquire(timeout=0.5)]
        cleanup = None
        try:
            with self._lanes_lock:
                now = lane.get("busy")
                mine = [ln for ln in taken if ln.get("busy") is ghost]
                if now is not ghost or not any(ln is lane for ln in mine):
                    now_run = now if _is_live_run(now) else None
                    if now_run is not None and getattr(now_run, "ghost", None) is ghost:
                        # another cancel is releasing this very ghost
                        snap = self._cancel_snap(now_run)
                        before = after = now_run.state
                    else:
                        return dict(raced if now is not None else ended)
                else:
                    jl = getattr(ghost, "job_lane", None)
                    if jl is None or not any(ln is jl for ln in mine):
                        jl = lane
                    cleanup = _LaneRun(ghost.get("op") or "?",
                                       ghost.get("name") or nm,
                                       actor or owner or "unknown", mine, jl, state="cancelling")
                    cleanup.stage = _CLEANUP_STAGE
                    cleanup.cancel = {"mode": "released", "pending": True,
                                      "from": "ghost", "by": owner, "at": time.time()}
                    cleanup.ghost = ghost
                    cleanup.keys = [ln["key"] for ln in mine]
                    for ln in mine:
                        ln["busy"] = cleanup
                    reg = getattr(self, "_runs", None)
                    if reg is not None:
                        reg[id(cleanup)] = cleanup
                    if isinstance(ghost, _LaneRun):
                        ghost.state = "done"
                        ghost.cleaned.set()
                        ghost.ended.set()
                        if reg is not None:
                            reg.pop(id(ghost), None)
                    now_run = None
            if now_run is not None:
                return self._cancel_outcome(lane, nm, now_run, before, after, None, snap, grace)
            with self._lanes_lock:
                w, jl["worker"] = jl.get("worker"), None
            alive = w is not None and w["proc"].is_alive()
            self._hook("cancel.cleanup", run=cleanup, worker=w)
            if w is not None:
                self._discard_lane_worker(jl, kill=True, reason="busy record no op holds", worker=w)
            return {"name": nm, "mode": "released",
                    "cancelled_op": ghost.get("op"),
                    "note": ("the lane was marked busy by no running op; it "
                             "has been released and is ready for the next request — "
                             + ("its worker, which nothing could account for, was killed" if alive
                                else "nothing needed killing"))}
        finally:
            if cleanup is not None:
                with self._lanes_lock:
                    cleanup.cancel = dict(cleanup.cancel, pending=False)
                self._run_step(cleanup, "cleaned")
                self._run_end(cleanup)
            for ln in taken:
                ln["lock"].release()

    def cancel_queued(self, run: "_LaneRun", grace: float = 4.0,
                      owner: Optional[str] = None, actor: Optional[str] = None) -> dict:
        """Cancel one request found still waiting for its lanes; one that took a lane
        since is decided there, about this same run (``expect``)."""
        base = {"name": run.get("name"), "lane": run.get("lane"), "cancelled_op": run.get("op")}
        with self._lanes_lock:
            if not _may_stop(owner, run.get("actor")):
                return _not_yours(base, run.get("actor"), run.get("op"))
            if run.state == "queued":
                after, _ = self._run_move(run, "cancel", by=owner)
                return dict(base, mode="cancelled", state=after, queued=True,
                            note="the request was still waiting for its "
                                 "lane: it stops there, and nothing ran")
            lane = run.lanes[0] if run.lanes else None
            st = run.state
        if lane is None:
            return dict(base, mode="idle", state=st,
                        note="the request this cancel saw waiting has ended; nothing was stopped")
        res = self.cancel_lane(lane, grace=grace, owner=owner, expect=run, actor=actor)
        res.setdefault("lane", lane["key"])
        return res

    def cancel_shared_dump(self, lane: dict, nm: Optional[str],
                           grace: float = 4.0, owner: Optional[str] = None,
                           expect: Optional[dict] = None) -> dict:
        """Cancel kernel ``nm``'s dump on the shared dump lane (None: whatever it runs).
        A dump usually ends well under a second, so it first gets ``grace`` to end on its
        own; past that its run is cancelled with ``expect`` set (another request's dump
        that took the lane since is never stopped) and a fresh shared worker starts warm."""
        with self._lanes_lock:
            busy = lane.get("busy")
        subject = nm if nm is not None else (busy or {}).get("name")
        base = {"name": subject, "lane": lane["key"]}
        if expect is not None and busy is not expect:
            if busy is not None:
                return dict(base, mode="raced",
                            note="this kernel's dump ended before the cancel reached it; the dump "
                                 "now on the shared lane is another request's and was not stopped")
            return dict(base, mode="idle",
                        note="the dump this cancel saw has ended; nothing was stopped")
        if busy is None or (nm is not None and busy.get("name") != nm):
            return dict(base, mode="idle",
                        note="no dump of this kernel is running on the shared dump lane")
        if not _may_stop(owner, busy.get("actor")):
            return _not_yours(base, busy.get("actor"), busy.get("op"))
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            self._hook("dump.grace", lane=lane, seen=busy)
            with self._lanes_lock:
                now = lane.get("busy")
            if now is None:
                return dict(base, mode="idle",
                            note="the dump ended by itself within the grace "
                                 "period; nothing was stopped")
            if now is not busy:
                return dict(base, mode="raced",
                            note="this kernel's dump ended within the grace period; the dump now "
                                 "on the shared lane is another request's and was not stopped")
            time.sleep(0.05)
        res = self.cancel_lane(lane, grace=grace, owner=owner, expect=busy)
        res.update(base)
        if res.get("mode") == "raced":
            res["note"] = ("this kernel's dump ended as the cancel ran; the "
                           "dump now on the shared lane is another request's and was not stopped")
        if res.get("mode") == "killed" and not res.get("already"):
            res["note"] = ("the dump ran past the grace period, so the shared dump worker, which "
                           "ran only this dump, was recycled; a fresh one is warming, and other "
                           "kernels' dumps take their own lanes meanwhile")
            if not os.environ.get("KERNELSCOPE_NO_PREWARM"):
                try:
                    # after the cancelled dispatch lets go of the lane
                    threading.Thread(target=_spawn_sassdump_worker,
                                     args=(self,), kwargs={"wait_s": 30.0}, daemon=True,
                                     name="kscope-sassdump-respawn").start()
                except Exception:
                    pass
        return res

    def _cancel_background(self, lane: dict, nm: str, w: dict, grace: float,
                           owner: Optional[str], idle: dict, raced: dict,
                           actor: Optional[str] = None) -> dict:
        """cancel_lane on an idle lane: stop its background phase-B build, under the lane
        lock and only while the worker is still ``w``.  A caller with an ``owner`` acts only on a
        build whose pending marker names work it may stop (:func:`_may_stop`).  Meanwhile the
        lane holds a ``phase_b`` run in ``cancelling``.  The control-channel stop first; a kill
        only when it is refused."""
        if not lane["lock"].acquire(timeout=1.0):
            return dict(raced)
        run = None
        try:
            with self._lanes_lock:
                if lane.get("busy") is not None:
                    return dict(raced)
                if lane.get("worker") is not w:
                    return dict(idle)
            art = _lane_artifact(lane["key"])
            try:
                marker = phased.read_pending(self.workdir, art) if art else None
            except Exception:
                marker = {}                    # unreadable: assume a build
            if owner is not None:
                if marker is None:
                    return dict(idle)
                if not _may_stop(owner, marker.get("actor")):
                    return _not_yours({"name": nm}, marker.get("actor"),
                                      "phase B (split + verify)")
            run = self._run_register(
                [lane], "phase_b", nm, actor or owner or "unknown", lane, state="cancelling",
                stage="cleaning up after a cancel: stopping the background split+verify",
                cancel={"mode": None, "pending": True, "from": "idle",
                        "by": owner, "at": time.time()})
            ctl = self.ctl_cancel(w, _lane_artifact(lane["key"]) or nm, grace)
            cancelled_jobs = ctl["jobs"] - ctl["finished"] - ctl["running"]
            if ctl.get("failed") and marker is not None:
                # The channel cannot say what runs and a pending build may own the
                # workdir: fall back to the kill.  With no marker no phase B can run.
                ctl = dict(ctl, running=1)
            if ctl["stopped"] or (not ctl["running"] and cancelled_jobs > 0):
                res = {"name": nm, "mode": "cooperative", "note": "the background split+verify "
                       "stopped at a checkpoint; the warm worker survives"}
            elif not ctl["running"]:
                res = dict(idle)
                if ctl["jobs"]:
                    res["note"] = ("the background split+verify finished "
                                   "before the stop reached it; nothing was stopped")
            else:
                # an eager phase B refused its stop: kill rather than report "idle"
                # while the build still owns the workdir
                with self._lanes_lock:
                    mine = lane.get("worker") is w
                    if mine:
                        lane["worker"] = None
                if not mine:
                    res = dict(idle)
                else:
                    self._hook("cancel.cleanup", run=run, worker=w)
                    sweep = self._discard_lane_worker(
                        lane, kill=True, reason="cancelled by the user (phase_b)", worker=w)
                    res = {"name": nm, "mode": "killed", "cancelled_op": "phase_b",
                           "note": _KILLED_NOTE}
                    _note_sweep(res, sweep)
            with self._lanes_lock:
                run.cancel = dict(run.cancel, mode=res["mode"], pending=False)
            return res
        finally:
            if run is not None:
                with self._lanes_lock:
                    if (run.cancel or {}).get("pending"):
                        # an exception above: nothing decided, say so
                        run.cancel = dict(run.cancel, mode="idle", pending=False)
                self._run_step(run, "cleaned")
                self._run_end(run)
            lane["lock"].release()


class CancelRoutesMixin:
    """LiveHandler's POST /api/cancel (the MCP ``cancel`` tool calls cancel_payload)."""

    def _op_cancel(self) -> None:
        body, err = self._read_json_body()
        if err is not None:
            self._send_json(*err)
            return
        self._send_json(*self.cancel_payload(body))

    def _cancel_as(self) -> Optional[str]:
        """The cancel ``owner`` for this request's principal (:func:`cancel_owner`)."""
        return cancel_owner(self.server, getattr(self, "_actor", "unknown"))

    def _cancel_blocking(self, srv, nm: str, grace: float) -> dict:
        """Scope "blocking": stop everything this artifact's next op would queue behind.

        One hold of _lanes_lock lists every live run on a lane about the artifact and every
        request of it still taking its lanes, and makes each one's cancel move, so no listed
        waiter runs between the holder's cancel and its own.  Cleanups and replies come
        after, in parallel.  This kernel's dump on the shared lane and ghost records keep
        their own paths, after the hold."""
        owner = self._cancel_as()
        actor = getattr(self, "_actor", None)

        def about(key):
            return _lane_artifact(key) == nm or key.endswith("::" + nm)
        decided, dumps, ghosts, kept = [], [], [], []
        # A request read but not yet a run is invisible to the listing: mark it first, so
        # it registers cancelled whether it gets there before the hold or after.
        tag = owner or actor or "human"
        with srv._pending_lock:
            marked = []
            for rec in srv._pending.values():
                if _unstoppable(rec) or rec.get("op") == "cancel":
                    continue
                if not (rec.get("name") == nm or about(rec.get("lane") or "")):
                    continue
                if not _may_stop(owner, rec.get("actor")):
                    continue
                if not rec.get("cancelled_by"):
                    rec["cancelled_by"] = tag
                marked.append(rec)
        with srv._lanes_lock:
            listed: dict = {}
            for ln in srv.lanes_here():
                b = ln.get("busy")
                if b is None:
                    continue
                if ln["key"] == _LANE_SASSDUMP:
                    if b.get("name") == nm:
                        dumps.append((ln, b))
                    continue
                if not about(ln["key"]):
                    continue
                if not _is_live_run(b):
                    ghosts.append((ln, b))
                    continue
                listed.setdefault(id(b), (ln, b))
            for r in srv._live_runs_locked(here=True):
                if any(r is b for _, b in dumps):
                    continue                 # the dump row decides it
                if (r.state in ("queued", "admitted") and _is_live_run(r)
                        and any(about(k) for k in r.keys)):
                    listed.setdefault(id(r), (None, r))
            # a marked request not yet registered, or refused at registration between the
            # mark and this hold, is on no lane: both get a row
            refused = [rec for rec in marked
                       if not rec.get("registered")
                       or rec.get("refused_by_mark")]
            for ln, r in listed.values():
                if not _may_stop(owner, r.get("actor")):
                    kept.append({"lane": ln["key"] if ln else r.get("lane"),
                                 "actor": r.get("actor") or "unknown", "op": r.get("op"),
                                 "why": "another principal's work"})
                    continue
                before = r.state
                coop = _by_person(owner) and _stops_cooperatively(r)
                after, claimed = srv._run_move(r, "stop" if coop else "cancel", by=owner)
                decided.append((ln, r, before, after, claimed, srv._cancel_snap(r)))
        srv._hook("cancel.blocking", runs=[d[1] for d in decided])
        rows: List[Optional[dict]] = [None] * len(decided)

        def _outcome(i, ln, r, before, after, claimed, snap):
            lane = ln or snap.get("job_lane") or srv.lane_by_key(
                r.keys[0] if r.keys else "artifact:" + nm)
            try:
                res = srv._cancel_outcome(lane, nm, r, before, after, claimed, snap, grace)
            except Exception as exc:        # a row must not sink the rest
                res = {"name": nm, "mode": "error", "error": f"{type(exc).__name__}: {exc}"}
            res["lane"] = ln["key"] if ln else r.get("lane")
            if ln is None and before == "queued":
                res["queued"] = True
            rows[i] = res
        _fan_out(_outcome, decided, "cancel-blocking")
        out = [r for r in rows if r is not None]
        for rec in refused:
            out.append({"name": nm, "cancelled_op": rec.get("op"),
                        "mode": "cancelled", "queued": True, "lane": rec.get("lane"),
                        "note": "read, not yet waiting for a lane: it is "
                                "refused when it gets there"})
        for ln, rec in dumps:
            r = srv.cancel_shared_dump(ln, nm, grace=grace, owner=owner, expect=rec)
            r["lane"] = ln["key"]
            if r.get("mode") == "not_yours":
                kept.append({"lane": ln["key"], "actor": r.get("actor"),
                             "op": r.get("op"), "why": "another principal's work"})
            else:
                out.append(r)
        for ln, rec in ghosts:
            r = srv.cancel_lane(ln, grace=grace, owner=owner, expect=rec, actor=actor)
            r["lane"] = ln["key"]
            out.append(r)
        if not out and not kept:
            return {"ok": True, "name": nm, "mode": "idle", "cancelled": [],
                    "note": "nothing is running that would block this artifact"}
        for r in out:
            srv.log_op({"op": "cancel", "name": nm, "ok": True, "stage": r.get("mode")})
        modes = {r.get("mode") for r in out}
        top = ("cancelled" if modes & {"killed", "cancelled", "cooperative",
                                       "released"}
               else "stopping" if "stopping" in modes
               else "raced" if modes == {"raced"} else "idle")
        # on a public serve a row names whose work it is only to that actor (status.seen_by)
        from .status import seen_by
        reply = {"ok": True, "name": nm, "scope": "blocking", "mode": top,
                 "cancelled": [seen_by(srv, r, actor) for r in out]}
        if any(r.get("cleanup") == "pending" for r in out):
            reply["cleanup"] = "pending"
        if kept:
            reply["not_cancelled"] = [seen_by(srv, r, actor) for r in kept]
        return reply

    def _not_your_work(self, srv, res: dict, where: str, **fields) -> Tuple[int, dict]:
        """403 ``cancel_principal`` for another principal's work (``res``, a ``not_yours`` outcome) at
        ``where``. On a public serve it says what runs there but not for whom (status.seen_by)."""
        from .status import seen_by
        seen = seen_by(srv, {"actor": res.get("actor")}, getattr(self, "_actor", None))
        whose = f" for {seen['actor']}" if "actor" in seen else ""
        return 403, {"ok": False, "stage": "request", "code": "cancel_principal", **fields, **seen,
                     "error": f"{where} runs {res.get('op')}{whose}; this principal cancels only its own work"}

    def cancel_payload(self, body: dict) -> Tuple[int, dict]:
        """``(code, payload)`` of a cancel request.

        ``scope: "mine"`` (default) interrupts one lane: an exact lane key, else the plain
        artifact spelling; ``"blocking"`` every busy lane this artifact's next op would
        queue behind; ``cancel_id`` the caller's own requests carrying it.  Modes:
        cancelled / killed / cooperative (stopped), released (a ghost freed), idle,
        no_such_lane, raced (another op took the lane; not stopped), stopping (asked, not
        yet answered: ``cleanup: "pending"``).  A caller who may not stop everything
        (:meth:`_cancel_as`) stops only its own work: 403 ``cancel_principal`` for scope mine, a
        ``not_cancelled`` row for blocking."""
        srv = self.server
        raw = body.get("name")
        cancel_id = body.get("cancel_id")
        if cancel_id is not None and not (isinstance(cancel_id, str) and 0 < len(cancel_id) <= 64):
            return 400, {"ok": False, "stage": "request", "code": "bad_request",
                         "error": "'cancel_id' must be a string of 1..64 characters"}
        if cancel_id is None and (not isinstance(raw, str) or not raw.strip()):
            return 400, {"ok": False, "stage": "request",
                         "error": "'name' (the artifact to interrupt) or "
                                  "'cancel_id' (your requests to stop) is required"}
        grace = 4.0 if body.get("grace") is None else body["grace"]
        if isinstance(grace, bool) or not isinstance(grace, (int, float)) \
                or grace != grace or grace < 0:
            return 400, {
                "ok": False, "stage": "request", "code": "bad_request",
                "error": f"'grace' must be a non-negative number of seconds "
                         f"(0.1..30, default 4) or absent, got {grace!r}"}
        grace = min(max(float(grace), 0.1), 30.0)
        if cancel_id is not None:
            reply = srv.cancel_by_id(getattr(self, "_actor", "unknown"),
                                     cancel_id, grace=grace, coop=_by_person(self._cancel_as()))
            srv.log_op({"op": "cancel", "name": raw if isinstance(raw, str)
                        else "", "ok": True, "stage": reply.get("mode")})
            return 200, reply
        scope = body.get("scope", "mine")
        if scope not in ("mine", "blocking"):
            return 400, {
                "ok": False, "stage": "request",
                "error": "'scope' must be 'mine' (this lane) or 'blocking' "
                         "(every busy lane standing between you and this artifact)"}
        raw = raw.strip()
        nm = _sanitize_name(raw)
        if scope == "blocking":
            return 200, self._cancel_blocking(srv, nm, grace)
        # A lane key is never sanitized into a second lookup: "artifact:foo" would become
        # "artifact_foo", match nothing, and be reported "idle".
        looks_like_lane_key = ":" in raw
        shared = dump_of = None
        with srv._lanes_lock:
            lane = srv.lane_get(raw)
            run_ln = srv.lane_get("artifact:" + nm + _RUN_LANE_SUFFIX)
            if lane is None and not looks_like_lane_key:
                lane = srv.lane_get("artifact:" + nm)
            # The plain name reaches a busy pending run on ``#run`` even while the collect
            # holds the artifact lane: the run is what the user watches, and cancelling only
            # the proof would leave the GPU run alive. A run in its follow job holds ``#run``
            # alone: while another op holds the artifact lane (the editor's automatic
            # build, whose stale cancel sends the plain name), the name stops that op, as before
            # follow jobs, and ``artifact:<name>#run`` stops the run.
            run_busy = run_ln.get("busy") if run_ln is not None else None
            if not looks_like_lane_key and run_busy is not None and (
                    not getattr(run_busy, "following", False) or lane is None
                    or lane.get("busy") is None or lane.get("busy") is run_busy):
                lane = run_ln
            # ...then a busy project target lane of this artifact
            if not looks_like_lane_key and (lane is None or lane.get("busy") is None):
                pl = next((ln for ln in srv.lanes_here()
                           if ln["key"].startswith("project:") and "::" in ln["key"]
                           and _lane_artifact(ln["key"]) == nm
                           and ln.get("busy") is not None), None)
                if pl is not None:
                    lane = pl
            # ...then this kernel's dump on the shared dump lane
            if lane is not None and lane["key"] == _LANE_SASSDUMP:
                shared, dump_of = lane, None   # the lane key itself
            elif not looks_like_lane_key and (lane is None or lane.get("busy") is None):
                dl = srv.lane_get(_LANE_SASSDUMP)
                if dl is not None and (dl.get("busy") or {}).get("name") == nm:
                    shared, dump_of = dl, nm
        if shared is not None:
            res = srv.cancel_shared_dump(shared, dump_of, grace=grace, owner=self._cancel_as())
            if res.get("mode") == "not_yours":
                return self._not_your_work(srv, res, "the shared dump lane", name=res["name"],
                                           lane=shared["key"])
            res["ok"] = True
            srv.log_op({"op": "cancel", "name": res.get("name") or nm,
                        "ok": True, "stage": res.get("mode")})
            return 200, res
        if lane is None:
            if looks_like_lane_key:
                return 200, {"ok": True, "name": raw, "mode": "no_such_lane",
                             "note": "no lane has this key — pass the plain artifact "
                                     "name, or a key from /api/status lanes.active[].lane"}
            return 200, {"ok": True, "name": nm, "mode": "idle",
                         "note": "nothing is running for this artifact"}
        res = srv.cancel_lane(lane, grace=grace, owner=self._cancel_as(),
                              actor=getattr(self, "_actor", None))
        if res.get("mode") == "not_yours":
            return self._not_your_work(srv, res, f"lane {lane['key']}", name=nm, lane=lane["key"],
                                       hint="ask the owner, or wait: GET /api/status shows the lane")
        res["ok"] = True
        srv.log_op({"op": "cancel", "name": nm, "ok": True, "stage": res.get("mode")})
        return 200, res
