"""A pending run's follow job: it collects the GPU result of a run whose submit did not wait for it.

A pending sassrun (serve/run_pending.py) is two jobs. Its submit runs in the kernel's lane worker on the kernel's
write lane: it prepares the launch, sends the batch, writes a snapshot of what it sent (serve/run_snapshots.py) and
answers ``submitted`` (:func:`submitted`). The dispatch then lets the write lane and its capacity slot go, so
``plan_eval`` and the kernel's reads run while the run waits for a GPU, and keeps the kernel's ``#run`` slot
(lanes._RUN_LANE_SUFFIX), its family holds and its place in the release drain. The follow job (:func:`follow`) runs in
the pending run's own serve thread: it polls KernelBox as the client the batch went as, and does nothing else in the
serve. Once the batch is back it takes the kernel's write lane and a capacity slot again, and a short finish op in
the kernel's lane worker (:func:`op_sassrun_finish`) judges and files the result from the snapshot alone
(run/execute.py:finish_dispatched), so the serve's own threads never hold the GIL to decode a run (ruling A),
and a rebuild, a plan change or a new launch made during the wait never mixes into the run's result. A plan change
stands, and the reply says so.

A cancel of the run during the wait cancels its batch. A release's restart hands the run over with its snapshot
(run_pending._resume_of), and the next serve resumes straight into the follow job (dispatch.py, ``request.follow``).
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
from rsi_core import forksafe
from typing import Optional, Tuple

from . import run_snapshots

#: the stage of a submit's reply, which only the dispatch that ran it reads
SUBMITTED = "submitted"
#: the reply key that carries what the follow job needs: the snapshot, its sha256 and the run's result id
FOLLOW_KEY = "_follow"
# a follow run's words for a plan that changed while it waited (ruling 5)
PLAN_MOVED = "this run used the plan as submitted (plan {was}); the kernel's plan is now {now}"


# A serve's follow jobs keep the journal record of each batch they hold in ``srv._follow_live``, by its id: a
# release's restart hands them over with their runs, and any other stop cancels them
# (worker_pool._cancel_left_at_shutdown).
_LIVE_LOCK = forksafe.fresh(threading.Lock())


def _live(srv) -> dict:
    with _LIVE_LOCK:
        return srv.__dict__.setdefault("_follow_live", {})


def live_records(srv) -> list:
    """The journal records of the batches ``srv``'s follow jobs hold."""
    live = _live(srv)
    with _LIVE_LOCK:
        return list(live.values())


def forget(srv, recs: list) -> None:
    """The shutdown has handed over or cancelled these batches of follow jobs it stopped."""
    live = _live(srv)
    with _LIVE_LOCK:
        for rec in recs:
            live.pop(rec.get("sid"), None)


def is_submitted(payload) -> bool:
    return isinstance(payload, dict) and payload.get("stage") == SUBMITTED and FOLLOW_KEY in payload


def submitted(s, sub: dict, stamped) -> Tuple[int, dict]:
    """In the worker, once the batch is out: store what the follow job needs -> the ``submitted`` reply.
    ``stamped()`` ends the verdict stamp that ran beside the dispatch, in seconds. A snapshot that cannot be stored
    leaves the run to this worker, which collects it here as before, and any other failure cancels the batch, which
    this process's journal no longer holds (rsi_core.mcp.hand_off_run)."""
    prepared = s.prepared
    name, cfg = prepared.subject.name, prepared.cfg
    try:
        s.t0r += stamped()
        try:
            path, sha, record_sha = write_snapshot(cfg.workdir, name, s, sub)
        except Exception:                  # noqa: BLE001 - the worker still holds every fact
            return collect_here(s, sub)
    except BaseException:
        _cancel_batch({"journal": sub.get("journal")})
        raise
    return 200, {"ok": True, "stage": SUBMITTED, "name": name,
                 FOLLOW_KEY: {"path": path, "sha256": sha, "record_sha256": record_sha, "run_id": s.run_id,
                              "sid": sub["sid"], "journal": sub["journal"]}}


def collect_here(s, sub: dict) -> Tuple[int, dict]:
    """Collect and publish the submitted batch in this process, as a run that never split does: the dither's
    reference too, in a batch of its own when no remembered one matches the GPU (bench_dither.finish)."""
    from .. import kbox_client, mcp_exec
    from .run import execute
    results = mcp_exec.collect_submitted(sub, lambda: kbox_client.follow_submitted(sub), followed=False)
    return execute.with_static_audit(s, execute.finish_dispatched(s, results))


#: what the follow job polls its batch with (kbox_client.follow_submitted), which it reads before the wait: the rest
#: of the submit's ``sub`` (the batch's items, its dither plan) waits in the snapshot until the batch has come back
_RECORD_KEYS = ("sid", "digest", "t", "clock", "n_items", "echo")


def write_snapshot(workdir: str, name: str, s, sub: dict) -> Tuple[str, str, str]:
    """Store what run ``s`` was submitted with (run_snapshots.py) -> ``(snapshot dir, sha256 of its pickle, sha256 of
    its follow record)``. Every
    h5 file under a kernel's plans/ or runs/ that the run's inputs or expected arrays were read from is kept by a hard
    link, and nothing is copied whole: the inputs of a file that is not linked stay in the pickle, as the submit holds
    them, and an expected array of one rides as its values (:func:`_expected_kept`). Raises when nothing could be
    stored, and leaves nothing."""
    path = run_snapshots.begin(workdir, name, s.run_id)
    try:
        prepared = s.prepared
        links: dict = {}

        def keep(source: str) -> Optional[str]:
            if source not in links:
                links[source] = run_snapshots.link(path, source) if _linkable(workdir, source) else None
            return links[source]
        seeds = [(raw, keep(source), dataset, elem) for raw, source, dataset, elem in _plan_inputs(prepared)]
        expected = _expected_kept(prepared, keep, path)
        # without the batch's journal record, whose URL is the endpoint's: the snapshot is kept with the
        # work dir (a self-host rollback snapshot, a backup), and the finish takes the record from the
        # follow job, which holds it in memory or gets it back from a hand-over (op_sassrun_finish)
        sha = run_snapshots.seal(path, {"sent": s, "sub": {k: v for k, v in sub.items() if k != "journal"},
                                        "expected": expected},
                                 [x for x in seeds if x[1] is not None])
        record = {k: sub[k] for k in _RECORD_KEYS if k in sub}
        # the items whose outputs nobody reads, whose volume returns the follow job deletes rather than pages home
        record["discard"] = sorted((sub.get("mcp") or {}).get("discard_returns") or ())
        record_sha = run_snapshots.seal_record(path, record)
    except BaseException:
        run_snapshots.remove(workdir, path)
        raise
    return path, sha, record_sha


def _linkable(workdir: str, source: str) -> bool:
    """Whether the snapshot may keep ``source`` by a hard link: a file under a kernel's plans/ or runs/. A kernel's
    directory is an include search directory, and its names fingerprint records every file there with a second
    name, outside those two (entries._names_fingerprint), so a link to any other file made the kernel parse again
    when the snapshot came and when it went. Such a file is kept by what the run read of it instead, which is rare."""
    rel = os.path.relpath(os.path.realpath(source), os.path.realpath(workdir)).split(os.sep)
    return len(rel) >= 3 and not rel[0].startswith(".") and rel[1] in ("plans", "runs")


def _plan_inputs(prepared) -> list:
    """``[(seed bytes, h5 file, dataset, elem)]`` of the run's inputs read from an h5 file."""
    from ..launch.roots import confined
    out = []
    for row in prepared.inputs or ():
        if not isinstance(row, dict) or row.get("pattern") != "h5":
            continue
        rp, err = confined(prepared.cfg, "input", row.get("path"))
        a = prepared.args[row["param"]]
        if err is None and isinstance(rp, str) and isinstance(a.get("seed_bytes"), bytes):
            out.append((a["seed_bytes"], rp, row["dataset"], a["elem"]))
    return out


def _expected_kept(prepared, keep, path: str) -> dict:
    """``{param: {"link": link name, "sha256": its array's} | {"values": array}}`` for each expected array the run
    reads from an h5 file (the plan's inputs.h5, an expected-only file, a run's .h5): the file kept by ``keep`` in
    snapshot ``path``, with the sha256 of the array it holds now (:func:`_array_sha256`), which the finish checks when
    it reads the array (:func:`_expected_from_snapshot`), or, where it is not linked, the array as the file holds it
    now, which the follow job reads in its place (run_h5._expected_array). This runs in the kernel's worker, as the
    finish's check does, so the serve pays for neither read (fifth review, ruling U)."""
    from ..launch.roots import confined
    out = {}
    for pi, a in enumerate(prepared.args or ()):
        exp = a.get("expected") if isinstance(a, dict) else None
        if not isinstance(exp, dict) or "values" in exp or not exp.get("dataset"):
            continue
        rp, err = confined(prepared.cfg, "expected", exp.get("path"))
        if err is not None or not isinstance(rp, str):
            continue                       # as unusable to the follow job as to a run that never split
        name = keep(rp)
        if name is not None:
            arr = _read_expected(run_snapshots.linked(path, name), exp["dataset"])
            out[pi] = {"link": name, "sha256": _array_sha256(arr)}
            continue
        arr = _read_expected(rp, exp["dataset"])
        if arr is not None:
            out[pi] = {"values": arr}
    return out


def _read_expected(file: Optional[str], dataset: str):
    """The array ``dataset`` of h5 file ``file``, or None when either is missing."""
    if not file:
        return None
    import h5py
    import numpy as np
    with h5py.File(file, "r") as f:
        return np.asarray(f[dataset][()]) if dataset in f else None


def _array_sha256(arr) -> Optional[str]:
    """The sha256 of an expected array's dtype, shape and bytes, or None for no array."""
    if arr is None:
        return None
    import hashlib
    import numpy as np
    h = hashlib.sha256(f"{arr.dtype.str} {arr.shape}\n".encode())
    h.update(np.ascontiguousarray(arr).data)
    return h.hexdigest()


def begin(srv, run, desc: dict) -> bool:
    """Under ``srv._lanes_lock``, as the dispatch takes back the run whose submit answered ``desc``: from here the
    serve holds its batch, which a shutdown's one pass hands over or cancels (worker_pool._cancel_left_at_shutdown).
    False when the shutdown has begun: it may have passed this run by while its submit was finishing, so the run is
    stopped as the shutdown stops every run, and its batch stays named in the worker's journal for that pass."""
    run.following = True
    if getattr(srv, "_closing", False):
        srv._run_move(run, "cancel", by="shutdown")
        if not (run.cancel or {}).get("by"):
            # a cancel its user or deadline made first stays theirs, so its batch is cancelled (_leaves_running)
            run.cancel = dict(run.cancel or {}, by="shutdown")
        return False
    live = _live(srv)
    with _LIVE_LOCK:
        live[desc["sid"]] = desc["journal"]
    run.on_cancel = lambda by: _on_cancel(srv, run, desc, by)
    return True


def _on_cancel(srv, run, desc: dict, by: Optional[str]) -> None:
    """A cancel of a run in its follow job, from the cancel's own thread (lanes.LaneRunsMixin._run_move): kill the
    helper that keeps the run's returns (:func:`_page_aside`) by its PID, and cancel the batch, whose polls wait
    KernelBox's long poll out (kbox_client.follow_submitted), now rather than at the poll's end. The shutdown's own
    cancel leaves the batch to its one pass, which hands it over or cancels it."""
    with srv._lanes_lock:
        helper = run.helper
    if helper is not None:
        helper.kill()                       # by its PID, never once it is reaped (_Helper)
    turns = _helpers(srv)
    with turns["cond"]:
        turns["cond"].notify_all()          # a run that waits for a helper's turn ends its wait
    if by != "shutdown":
        _cancel_batch(desc)


def taken_from_worker(srv, desc: dict) -> bool:
    """The serve holds the batch now (:func:`begin`): mark it done in the journal of the worker that sent it, so that
    worker's end cancels nothing of it (rsi_core.mcp.taken_over). False when that worker is gone or its journal did not
    take the line: its journal then still names the batch, and whoever reads it cancels the batch, so the dispatch
    abandons the run (:func:`abandon`, :func:`not_taken`) rather than follow a batch that is cancelled under it.
    The caller holds ``srv._lanes_lock``, as for :func:`begin`: the lock guards the worker registry, and a shutdown,
    which sets ``_closing`` under it, then cannot retire the worker between the two."""
    from rsi_core import mcp as _mcp
    pid = (desc.get("journal") or {}).get("pid")
    for w in list(srv._worker_registry().values()):
        if w.get("journal") and getattr(w.get("proc"), "pid", None) == pid:
            return _mcp.taken_over(w["journal"], desc["sid"])
    return False


def abandon(srv, desc: dict, workdir: Optional[str]) -> None:
    """The dispatch does not follow the batch ``desc`` names after all: cancel it, as the client it went as, and drop
    its snapshot and the serve's record of it."""
    _cancel_batch(desc)
    run_snapshots.remove(workdir, desc.get("path"))
    live = _live(srv)                   # which takes _LIVE_LOCK itself
    with _LIVE_LOCK:
        live.pop(desc.get("sid"), None)


def not_taken(name) -> dict:
    """The reply of a run whose batch the serve could not take over from the worker that sent it."""
    return {"ok": False, "stage": "run", "name": name,
            "error": "this run's batch went out, but the serve could not take it over from the worker that sent it "
                     "(that worker's journal did not take the hand-over), so the batch was cancelled rather than "
                     "followed; nothing of the run was written",
            "hint": "run it again"}


def follow(srv, op_name: str, body: dict, desc: dict, run, lane: Optional[dict], admit: Optional[dict],
           cfg, begun: bool = True, slot: Optional[dict] = None, resumed: bool = False,
           finish=None) -> Tuple[int, dict]:
    """The follow job of the run whose submit answered ``desc`` (its FOLLOW_KEY), in its dispatch's thread, which
    holds the kernel's #run slot and nothing of a worker -> the run's reply. ``begun``: :func:`begin`'s answer.
    ``lane``: the kernel's write lane, which it takes again to file the result. ``slot``: how the run takes a
    capacity slot for that (srv._active_ops.acquire's key, weight, background, demand and person), which it does not
    hold while it waits for its GPU. ``finish(fn, body, job_run)``: runs op ``fn`` in the write lane's worker as the
    dispatch runs any op (op_runner._run_op); a follow job run by hand (a test's) passes no lane and its own finish.
    ``resumed``: a release's restart handed the run over, so this serve reads a snapshot the last release wrote.

    A finish files the run's row, then its .h5, its remembered launch and its ledger rows, and the snapshot's removal
    is its last step, unless a release's restart hands the run over. So a follow job a restart resumes finishes again
    whenever the snapshot is there, though an earlier serve filed the row and stopped before the rest: each step is
    idempotent (the row by its run id, the .h5 by its file, the launch by compare-and-write, the ledger by run id).
    With the snapshot gone and the row filed, the earlier serve finished it whole (ruling 7)."""
    keep_snapshot = shut_down = False
    live = _live(srv)
    try:
        if not begun:
            if _leaves_running(srv, run):
                # the shutdown's own stop: its one pass hands the batch over with the snapshot at a release's
                # restart, and cancels it otherwise
                shut_down = True
                keep_snapshot = bool(getattr(srv, "_handing_over", False))
            else:
                # a cancel its user or deadline made before the follow job began: the run ends here with its batch,
                # its snapshot goes below, and a release's restart never hands it over
                _cancel_batch(desc)
                never_handed_over(srv, admit)
            return 409, srv._run_cancelled_payload(op_name, run)
        from .run.records import run_row_persisted
        filed = bool(desc.get("run_id")) and run_row_persisted(cfg, desc["run_id"])
        try:
            # what it polls with, and nothing more: the rest waits in the snapshot until the batch has come back
            record = run_snapshots.read_record(cfg.workdir, desc["path"], desc.get("record_sha256"))
        except Exception as e:              # noqa: BLE001 - gone, planted, or another release's (its schema)
            if filed:
                return 200, _filed_before(body, desc)
            _cancel_batch(desc)
            return _unreadable(body, e, resumed, "its result was not collected and its batch was cancelled")
        code, payload = _collect_and_finish(srv, op_name, body, desc, dict(record, journal=desc["journal"]), run,
                                            lane, admit, cfg, lambda: _leaves_running(srv, run), slot, resumed,
                                            finish)
        shut_down = payload.get("cancelled_by") == "shutdown"
        # the next serve resumes from the snapshot when the shutdown hands the run over
        keep_snapshot = shut_down and bool(getattr(srv, "_handing_over", False))
        if filed and payload.get("ok") is not True and not shut_down:
            # its row stands: collecting it again failed (KernelBox no longer holds its result, say)
            return 200, _filed_before(body, desc, whole=False)
        return code, payload
    finally:
        if not keep_snapshot:
            run_snapshots.remove(cfg.workdir, desc.get("path"))
        if not shut_down:
            with _LIVE_LOCK:
                live.pop(desc["sid"], None)


#: the pending row's mark of a run a cancel not the shutdown's decided in its follow job, which no release's restart
#: hands over (run_pending._resume_of); the cancel sets it (lanes.LaneRunsMixin._run_move)
NO_HAND_OVER = "follow_ended"


def never_handed_over(srv, admit: Optional[dict]) -> None:
    """Mark the pending row of a run whose batch the shutdown's pass may still find in its worker's journal, though
    the run has ended: a release's restart then hands nothing of it over (run_pending._resume_of)."""
    if isinstance(admit, dict):
        with srv._pending_lock:
            admit[NO_HAND_OVER] = True


def _unreadable(body: dict, e: BaseException, resumed: bool, outcome: str) -> Tuple[int, dict]:
    """The reply of a run whose snapshot could not be read back (``e``): :func:`_unrecoverable`."""
    return _unrecoverable(body, f"what the run was sent with could not be read back ({type(e).__name__}: {e})",
                          resumed, outcome)


def _unrecoverable(body: dict, why: str, resumed: bool, outcome: str) -> Tuple[int, dict]:
    """The reply of a run its follow job cannot finish (``why``), whose snapshot goes and which is never handed over:
    in a serve a release's restart handed the run to, in the words of a run that restart killed (run_jobs.KILLED),
    and else a refusal of the run."""
    if resumed:
        from . import run_jobs
        return 500, {"ok": False, "stage": "restart", "code": run_jobs.KILLED, "name": body.get("name"),
                     "error": f"the serve restarted while this run was waiting for its GPU result, and in the next "
                              f"release {why}, so {outcome}",
                     "hint": "run it again"}
    return 200, {"ok": False, "stage": "run", "name": body.get("name"),
                 "error": f"this run's batch went out, but {why}, so {outcome}", "hint": "run it again"}


def _filed_before(body: dict, desc: dict, whole: bool = True) -> dict:
    """The reply of a handed-over run an earlier serve had filed before it stopped."""
    note = ("this run's result was filed before the serve restarted: history and run_result read it by its run_id"
            if whole else
            "this run's result was filed before the serve restarted, which stopped before it wrote the run's .h5, "
            "its remembered launch or its ledger rows, and collecting the run again to write them failed: history "
            "and run_result read its row by its run_id")
    return {"ok": True, "stage": "done", "name": body.get("name"), "run_id": desc["run_id"], "persisted": True,
            "note": note}


def _leaves_running(srv, run) -> bool:
    """Whether a stop of the follow job leaves its batch running: only the shutdown's own stop does, which leaves the
    batch to the shutdown's one pass, to hand over at a release's restart and cancel otherwise
    (worker_pool._cancel_left_at_shutdown). A run its user or its deadline cancelled just before the shutdown began
    is no longer the shutdown's to pass: its batch is cancelled with it."""
    return bool(getattr(srv, "_closing", False)) and (run.cancel or {}).get("by") == "shutdown"


def _collect_and_finish(srv, op_name, body, desc, record, run, lane, admit, cfg, leave_running, slot, resumed,
                        finish):
    """Wait for the batch with the follow ``record`` alone, polling KernelBox from this thread, then file the result
    in the kernel's worker (:func:`_finish_in_worker`) with what came back."""
    from rsi_core import mcp as _mcp
    from .. import kbox_client, stages
    from . import power_store
    from .op_worker import _op_client, _op_tool_scope

    def stop_if_cancelled(state) -> None:
        # each poll's state: a cancel of the run ends the wait, and its batch with it. Not at the batch's end, whose
        # results are in hand: the follow job learns the names of their volume returns, and drops them, as a cancel
        # after the poll does (fourth review, ruling Q)
        if srv._run_state(run) == "cancelled" and not (state.get("terminal") and state.get("path") == "batch_result"):
            raise kbox_client.KboxMcpError("mcp-tool", _mcp.STOPPED_WORDS)

    def heard(signal: dict) -> None:
        srv._note_progress(lane, admit, {"signal": "batch", "data": signal})

    def note(results, book) -> None:
        power_store.note_dispatch(cfg.data_dir, results, book)

    def tally(_results, book) -> None:
        # the batch's hold of the GPU slot, collected here and not in a worker, for the owner's activity log
        from .op_runner import _add_usage
        gpu = {}
        kbox_client.tally_gpu(gpu, book)
        _add_usage(getattr(run, "usage", None), gpu, {}, False)

    srv.admit_stage(admit, "waiting for its GPU result")
    # the kernel's name as the snapshot store names it (run_snapshots.begin)
    name = os.path.basename(os.path.dirname(desc["path"]))
    with contextlib.ExitStack() as scope:
        scope.enter_context(stages.detached())
        scope.enter_context(_mcp.using(getattr(cfg, "boundary", None)))
        scope.enter_context(_mcp.user_client(*_op_client(cfg)))
        scope.enter_context(_op_tool_scope(cfg, {"name": name}))
        try:
            raw, failed = kbox_client.follow_submitted(record, progress=stop_if_cancelled, heard=heard,
                                                       leave_running=leave_running, hooks=[note, tally]), None
        except kbox_client.KboxMcpError as e:
            if resumed and desc.get("sid") in ((e.detail or {}).get("lost_ids") or ()):
                # KernelBox keeps a finished batch's result KBOX_MCP_BATCH_RESULT_TTL_S (600 s) after it ends, and
                # none across its own restart: a release's restart that came later finds the batch unknown, which
                # its words for a lost run ("it may still be running") would not say (would keep the result)
                return _unrecoverable(body, f"KernelBox no longer holds its batch (id {desc['sid']}): it keeps a "
                                            "finished batch's result for 600 s after it ends, and none across its "
                                            "own restart, and this one came later", resumed,
                                      "nothing of the run was written")
            # read in the finish as the submit's own dispatch reads it: a refusal of the run
            raw, failed = None, {"stage": e.stage, "error": str(e), "hint": e.hint, "detail": e.detail}
        except Exception as e:              # noqa: BLE001 - a record this release cannot follow (its keys), say
            _cancel_batch(desc)
            return _unrecoverable(body, f"collecting its result failed ({type(e).__name__}: {e})", resumed,
                                  "its batch was cancelled and nothing of the run was written")
        page, drop = _volume_returns(raw, record.get("discard") or ()) if raw is not None else ([], [])
        if drop:
            kbox_client.drop_returns_behind(drop, in_context=True)
        from . import run_h5
        returns = _Returns(desc["path"], page, lambda: run_h5.pending_files(cfg, name, desc.get("run_id")))
        # a resumed run's: the last serve's helper may have kept one and stopped before it deleted it at KernelBox
        # (fourth review, ruling Q). A second delete is harmless.
        again = [(blob, n) for blob, _sha, n in page if returns.kept(blob)]
        if again:
            kbox_client.drop_returns_behind(again, in_context=True)
            returns.deleted.update(blob for blob, _n in again)
        handed_over = False
        try:
            code, payload = _finish_in_worker(srv, op_name, body, desc, raw, failed, run, lane, admit, cfg, slot,
                                              resumed, finish, returns)
            handed_over = (payload.get("cancelled_by") == "shutdown"
                           and bool(getattr(srv, "_handing_over", False)))
            return code, payload
        finally:
            # every end but a hand-over drops the returns not known gone from KernelBox: a cancel, a refusal or an
            # exception leaves none to KernelBox's TTL, and the next serve's finish pages them after a hand-over
            left = [] if handed_over else returns.left()
            if left:
                kbox_client.drop_returns_behind(left, in_context=True)
            if not handed_over and returns.fetch_waits():
                # a reply may name no run .h5 to the serve's fetch thread, which pages these (eighth review, CA): an
                # error reply of a finish that raised once it published the .h5 names none (round 10, DA)
                from . import h5_fetch
                h5_fetch.look(cfg.workdir)


def _volume_returns(raw, discard) -> Tuple[list, list]:
    """The volume returns the batch's results ``raw`` name -> ``([(path, sha256, bytes)] the finish reads,
    [(path, bytes)] nobody reads)``: each output's own (``encoding: volume``) and each head output's full buffer
    (``full.file``, which the run's .h5 holds whole, run_h5.maybe_fetch_full), of a result whose reading reaches its
    outputs and whose item is not in ``discard``, and the rest (mcp_exec.decode_results reads them so)."""
    from .. import mcp_result
    page, drop = [], []

    def found(ref, sha, n, reads: bool) -> None:
        if not isinstance(ref, str):
            return
        n = int(n) if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else 0
        if reads:
            page.append((ref, sha, n))
        else:
            drop.append((ref, n))
    for idx, res in enumerate(raw if isinstance(raw, list) else ()):
        if not isinstance(res, dict):
            continue
        reads = idx not in discard and mcp_result.reads_outputs(res)
        blocks = [res.get("outputs")] + [b.get("outputs") for b in res.get("per_gpu") or () if isinstance(b, dict)]
        for outs in blocks:
            for e in outs if isinstance(outs, list) else ():
                if not isinstance(e, dict):
                    continue
                if e.get("encoding") == "volume":
                    found(e.get("file"), e.get("sha256"), e.get("returned_bytes"), reads)
                full = e.get("full")
                if isinstance(full, dict):
                    found(full.get("file"), full.get("sha256"), full.get("nbytes"), reads)
    return page, drop


#: the finish op's reply key of what it did with the run's volume returns (mcp_result.noting_returns), which the
#: follow job takes off the reply (:meth:`_Returns.finished`)
RETURNS_KEY = "_returns"


class _Returns:
    """The volume returns a follow job's finish reads (``page``: ``[(returns/ name, sha256, bytes)]``), and what
    became of them: ``deleted``, those the helper that kept them in snapshot ``path`` (:func:`_page_aside`) or the
    finish op deleted at KernelBox, and ``published``, the head outputs' full buffers a run .h5 the finish published
    names, which the serve's fetch thread pages after the run (serve/h5_fetch.py). Every end of the run but a
    hand-over drops the rest (:meth:`left`), and nothing twice (fifth review, ruling Z). ``h5_pending()``: the full
    buffers the run's .h5 names now (run_h5.pending_files), which :meth:`left` reads when the finish op gave no
    report of its own; ``left_to_fetch``: those it found; ``unsure``: whether that lookup could not finish, so
    :meth:`left` drops nothing (round 10, DB). The follow job asks the fetch thread to page whatever
    :meth:`fetch_waits` says stays at KernelBox, since no reply of the finish may name the .h5 to it (eighth review,
    CA)."""

    def __init__(self, path: str, page: list, h5_pending=lambda: []):
        self.path, self.page = path, page
        self.deleted: set = set()
        self.published: set = set()
        self.reported = False
        self.h5_pending = h5_pending
        self.left_to_fetch: list = []
        self.unsure = False

    def kept(self, blob: str) -> bool:
        dest = run_snapshots.return_file(self.path, blob)
        return dest is not None and os.path.isfile(dest)

    def todo(self) -> list:
        """``[[name, sha256, bytes, file]]`` of each return snapshot ``path`` does not hold yet."""
        return [[blob, sha, n, run_snapshots.return_file(self.path, blob)] for blob, sha, n in self.page
                if run_snapshots.return_file(self.path, blob) is not None and not self.kept(blob)]

    def finished(self, payload) -> None:
        """Take the finish op's report (:data:`RETURNS_KEY`) off its reply ``payload``."""
        seen = payload.pop(RETURNS_KEY, None) if isinstance(payload, dict) else None
        if isinstance(seen, dict):
            self.reported = True
            self.deleted.update(seen.get("deleted") or ())
            self.published.update(seen.get("published") or ())

    def left(self) -> list:
        """``[(name, bytes)]`` of each return neither deleted nor published, which may still be at KernelBox. With no
        report from the finish op (it raised, its worker died after it published the run's .h5, or it never ran,
        though a serve before this one published it), the full buffers the run's published .h5 names stay for the
        fetch that pages them (sixth review, ruling AD), and when the lookup of the .h5 could not finish, every return
        does (round 10, DB)."""
        if not self.reported:
            found = self.h5_pending()
            self.unsure = found is None
            self.left_to_fetch = list(found or ())
        if self.unsure:
            return []
        published = self.published | set(self.left_to_fetch)
        return [(blob, n) for blob, _sha, n in self.page if blob not in self.deleted and blob not in published]

    def fetch_waits(self) -> bool:
        """Whether buffers stay at KernelBox for the serve's fetch thread: the full buffers a published .h5 names,
        as the finish op reported them (``published``) or as :meth:`left` found them. A finish op that raised after
        it published the run's .h5 still reports them, and its error reply names no .h5 to the fetch thread, which
        looks after a reply only when it names one (round 10, DA). When the lookup could not finish, any of them
        may (round 10, DB)."""
        return bool(self.published or self.left_to_fetch or self.unsure)


def _page_aside(srv, run, admit, returns: _Returns, take_both) -> bool:
    """Page each volume return of ``returns`` the snapshot does not hold yet into it, in a helper process of its
    own (serve/returns_pager.py), which deletes each at KernelBox once its copy is whole. The serve's thread only
    waits: paging decodes and hashes every byte, about 1.65 ms of CPU a MiB holding the GIL (fourth review, ruling
    J), which the serve's reads would wait behind. It writes the helper its spec once and blocks until the helper
    ends, with nothing polled (fifth review, ruling S): a cancel of the run kills the helper by its PID from the
    cancel's own thread (:func:`_on_cancel`), and the helper ends itself after :data:`PAGE_ASIDE_S`. A serve runs
    at most :data:`HELPERS` helpers at once, and a run waits for its turn, which a cancel ends (ruling Y), or which
    ``take_both()`` ends by taking the run's lane and a capacity slot (:func:`_take_helper_turn`) -> True then, and
    the finish starts at once and pages the returns itself. A return the helper did not keep stays at KernelBox,
    where the finish pages it, and so does every return when no helper could start."""
    import json
    from rsi_core import mcp as _mcp
    todo = returns.todo()
    if not todo:
        return False
    where = os.path.join(returns.path, run_snapshots.RETURNS)
    os.makedirs(where, mode=0o700, exist_ok=True)
    if os.path.islink(where):
        return False                        # planted: nothing is written through it
    spec = json.dumps({"boundary": _mcp.selected_boundary(), "client": list(_mcp.current_user_client()),
                       "deadline_s": PAGE_ASIDE_S, "parent": os.getpid(), "blobs": todo}).encode()
    turn = _take_helper_turn(srv, run, admit, take_both)
    if turn != TURN:
        return turn == HELD                 # its lane and slot came first, or it was cancelled while it waited
    try:
        _run_helper(srv, run, admit, returns, spec)
    finally:
        _end_helper_turn(srv)
    return False


#: how many helpers a serve runs at once (:func:`_page_aside`): each took 58 MiB at its peak (fifth review), in the
#: person's memory-capped cgroup, and a third run's helper waits for one of them to end
HELPERS = 2
#: how often a run that waits for a helper's turn tries its lane and a capacity slot (:func:`_take_helper_turn`), in
#: seconds, as a lane's waiter tries its lock (lanes._LANE_WAIT_SLICE_S)
TURN_TRY_S = 0.5
#: what a wait for a helper's turn ends with (:func:`_take_helper_turn`)
TURN, HELD = "turn", "held"


def _helpers(srv) -> dict:
    """The serve's helper turns: ``running``, how many of its HELPERS run, ``queue``, the runs that wait for a turn
    in the order they came, and ``cond``, which a helper's end, a waiter's leaving and a cancel notify."""
    with _LIVE_LOCK:
        return srv.__dict__.setdefault("_follow_helpers",
                                       {"cond": threading.Condition(), "running": 0, "queue": []})


def _take_helper_turn(srv, run, admit, take_both) -> Optional[str]:
    """Wait for one of the serve's HELPERS turns, first come first served, since notify_all wakes the waiters in no
    order -> TURN with one taken. Every TURN_TRY_S meanwhile it tries ``take_both()``, the run's lane and a capacity
    slot without waiting: HELD when it took both, so the finish starts now, within KernelBox's TTL for the returns,
    rather than after a queue of helpers, two of which took 200 s each and lost a later run's results (sixth review,
    ruling AA). None, with nothing taken, when the run was cancelled meanwhile (a cancel notifies the waiters,
    :func:`_on_cancel`)."""
    turns = _helpers(srv)
    me = object()
    with turns["cond"]:
        turns["queue"].append(me)
    try:
        while True:
            with turns["cond"]:
                if srv._run_state(run) == "cancelled":
                    return None
                if turns["queue"][0] is me and turns["running"] < HELPERS:
                    turns["running"] += 1
                    return TURN
                srv.admit_stage(admit, "waiting for a helper to keep its result's volume returns")
                turns["cond"].wait(TURN_TRY_S)
            if take_both():
                return HELD
    finally:
        with turns["cond"]:
            turns["queue"].remove(me)
            turns["cond"].notify_all()      # the next in line may take a turn now


def _end_helper_turn(srv) -> None:
    turns = _helpers(srv)
    with turns["cond"]:
        turns["running"] -= 1
        turns["cond"].notify_all()


class _Helper:
    """A follow job's helper process (:func:`_run_helper`), which a cancel kills from its own thread
    (:func:`_on_cancel`) while the follow job's thread reaps it. Popen.kill polls the process and then signals its
    PID, so a reap between the two, and a new process given that PID, took the cancel's SIGKILL. The kill and the
    reap take one lock, so no kill signals a reaped helper's PID (sixth review, ruling AB)."""

    def __init__(self, proc):
        self.proc = proc
        self._lock = threading.Lock()

    def kill(self) -> None:
        with self._lock:
            self.proc.kill()                # which signals nothing once the helper is reaped

    def reap(self) -> None:
        """Wait for the helper to end, leaving it unreaped, then reap it under the lock."""
        with contextlib.suppress(ChildProcessError):    # a kill's own poll reaped it first
            os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOWAIT)
        with self._lock:
            self.proc.wait()


def _run_helper(srv, run, admit, returns: _Returns, spec: bytes) -> None:
    """Run one helper over ``spec`` (:func:`_page_aside`), noting the returns it deleted at KernelBox."""
    import subprocess
    srv.admit_stage(admit, "keeping its result's volume returns")
    try:
        proc = subprocess.Popen(_pager_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, cwd=returns.path, env=_pager_env())
    except OSError:
        return                              # no process to be had: the finish pages the returns
    helper = _Helper(proc)
    with srv._lanes_lock:
        cancelled = run.state == "cancelled"
        if not cancelled:
            run.helper = helper             # a cancel from here kills it (_on_cancel)
    out = None
    try:
        if cancelled:
            helper.kill()                   # the cancel came before the helper did
        try:
            proc.stdin.write(spec)
            proc.stdin.close()
        except OSError:
            pass                            # killed before it read its spec
        out = proc.stdout.read()
    finally:
        with srv._lanes_lock:
            run.helper = None
        if out is None:
            helper.kill()                   # this thread was interrupted: the helper goes with it
        helper.reap()
        proc.stdout.close()
    for line in out.decode("utf-8", "replace").splitlines():
        word, _, blob = line.partition(" ")
        if word == "deleted":
            returns.deleted.add(blob)


#: how long a follow job's helper may page before it ends itself (serve/returns_pager.py): KernelBox deletes a return
#: KBOX_RETURNS_TTL_S (300 s) after it wrote it, so past that there is nothing left to keep
PAGE_ASIDE_S = 300.0


def _pager_command() -> list:
    """The helper's command line (serve/returns_pager.py), with no script directory on its module path; a test
    gives one over its fake KernelBox."""
    return [sys.executable, "-P", "-m", "lineinfo_split.serve.returns_pager"]


def _pager_env() -> dict:
    """The serve's environment, with the module path it imports from, as a spawned worker gets it: each entry
    absolute, since the helper runs in the snapshot's directory."""
    return dict(os.environ, PYTHONPATH=os.pathsep.join(os.path.abspath(p) for p in sys.path if p))


#: the finish op's request key: what the follow job hands the kernel's worker (:func:`op_sassrun_finish`)
FINISH_KEY = "_finish"


def _finish_in_worker(srv, op_name, body, desc, raw, failed, run, lane, admit, cfg, slot, resumed, finish,
                      returns: _Returns):
    """Take the kernel's write lane and a capacity slot (:func:`_lane_and_slot`), and judge and file the run in the
    lane's worker with ``raw``, the batch's results, or ``failed``, what refused them (:func:`op_sassrun_finish`) ->
    the run's reply. When both are free at once the finish starts now, and its worker pages the volume returns as a
    run that never split does; otherwise a helper process keeps them in the snapshot first (:func:`_page_aside`),
    since the wait may outlast KernelBox's TTL for them, unless both come free while the run waits for a helper's
    turn, when the finish starts then. The run is decided once it holds both, after which a cancel
    is too late (cancel.py); a cancel before then, the shutdown's included, ends it with nothing written. The serve's
    thread only waits meanwhile."""
    from .lanes import _LaneRun, _SpawnRefused
    fbody = dict(body, **{FINISH_KEY: {"desc": {k: desc.get(k) for k in ("path", "sha256", "journal", "run_id")},
                                       "raw": raw, "failed": failed, "resumed": resumed}})
    if lane is None:
        return _finish(finish, fbody, None, returns)        # a follow job run by hand: no lane to take
    from . import run_pending
    # the finish's place in the lane's queue, from its result's coming back, which it keeps through every wait
    seq = next(run_pending.ARRIVAL)
    if not _lane_and_slot(srv, run, lane, admit, slot, wait=False, seq=seq):
        held = srv._run_state(run) != "cancelled" and _page_aside(
            srv, run, admit, returns, lambda: _lane_and_slot(srv, run, lane, admit, slot, wait=False, seq=seq))
        if not held and not _lane_and_slot(srv, run, lane, admit, slot, seq=seq):
            return 409, srv._run_cancelled_payload(op_name, run)
    try:
        with srv._lanes_lock:
            st, _claimed = srv._run_move(run, "decide")
            run.final = True            # from here a cancel is too late: the result is filed
        if st != "finishing":
            # a cancel came first (its stop cancelled the batch): nothing of the run is written
            return 409, srv._run_cancelled_payload(op_name, run)
        srv.admit_stage(admit, "recording the result")
        # the finish's own job on the lane: the run is decided, so no cancel of the run reaches it
        job_run = _LaneRun(op_name, body.get("name"), run.get("actor"), [], lane)
        job_run.family_kernels, job_run.mark_as = run.family_kernels, run.mark_as
        try:
            return _finish(finish, fbody, job_run, returns)
        except _SpawnRefused as e:
            if not getattr(srv, "_closing", False):
                # the worker that files it did not start (a person's warm worker was not to be had, say), after
                # the run's decision, which no cancel words fit: the refusal's own words rather than a bare 500
                # (fourth review, ruling M). Its snapshot and its returns go, as at any other refusal: nothing would
                # read them before the serve next starts (fifth review, ruling X)
                return _unrecoverable(body, f"the kernel's worker could not start to file it ({e})", resumed,
                                      "nothing of it was filed")
            # the shutdown began after the run's decision, and no op starts in a worker once it has: the run
            # is the shutdown's to pass, so a release's restart hands it over and the next serve files it
            return 409, {"ok": False, "stage": "cancelled", "killed": False, "cancelled_by": "shutdown",
                         "error": f"{op_name} was stopped because the serve is shutting down, after its GPU "
                                  "result came back and before it was filed"}
    finally:
        if slot is not None:
            srv._active_ops.release(slot["demand"], person=slot["person"])
        _let_lane_go(srv, run, lane)


def _finish(finish, fbody: dict, job_run, returns: _Returns) -> Tuple[int, dict]:
    """Run the finish op (``finish``, :func:`_finish_in_worker`) -> its reply, whose report of the volume returns
    ``returns`` takes."""
    code, payload = finish(op_sassrun_finish, fbody, job_run)
    returns.finished(payload)
    return code, payload


def _lane_and_slot(srv, run, lane: dict, admit, slot: Optional[dict], wait: bool = True,
                   seq: Optional[int] = None) -> bool:
    """Take the kernel's write lane and then a capacity slot, in the order the dispatch takes them for every op, so
    no op ever waits for a slot this run holds while the run waits for that op's lane (fifth review, ruling T) ->
    True once the run holds both, the lane showing it, so a cancel aimed at the kernel finds the run; False, holding
    neither, when the run was cancelled meanwhile (a shutdown included), or with ``wait`` False when either was not
    free at once. The lane is taken in arrival order, as any op takes it, by the run's ticket ``seq``
    (run_pending.ARRIVAL, a new one when None), and the slot is awaited holding the lane for as long as an op may
    wait for one (``srv.lock_wait``, 60 s by default). Past that the lane goes and the run queues for it again with
    the same ticket, its place in the lane's queue held while the lane is free: an op that came before it takes its
    turn, and none that came after it, which took the lane at each budget's end while the run queued again behind
    it and lost the slot to the next op that queued (sixth review, ruling AC)."""
    import time
    from . import run_pending
    from .lanes import _lane_queue_join, _take_lane

    def cancelled() -> bool:
        return srv._run_state(run) == "cancelled"

    def waiting() -> None:
        srv.admit_stage(admit, "waiting for the kernel's write lane to record its result")
    seq = next(run_pending.ARRIVAL) if seq is None else seq
    while True:
        if not _take_lane(srv, lane, seq, float("inf") if wait else time.monotonic(), cancelled, waiting):
            return False
        srv._run_attach(run, lane)
        if slot is None or srv._active_ops.acquire(blocking=False, demand=slot["demand"], person=slot["person"]):
            return True
        if not wait:
            _let_lane_go(srv, run, lane)
            return False
        if _take_slot(srv, run, admit, slot, srv.lock_wait):
            return True
        _lane_queue_join(srv, lane, [seq])  # its place, which _take_lane takes up again
        _let_lane_go(srv, run, lane)


def _let_lane_go(srv, run, lane: dict) -> None:
    srv._run_detach(run, lane)
    lane["lock"].release()


def op_sassrun_finish(cfg, body) -> Tuple[int, dict]:
    """The finish op, in the kernel's lane worker on its write lane: judge and file the result of a run whose batch
    came back, from the run's snapshot and the results its follow job collected (``body[FINISH_KEY]``)."""
    from .. import kbox_client, mcp_exec, mcp_result
    from .run import execute
    f = body[FINISH_KEY]
    desc = f["desc"]
    try:
        state = run_snapshots.read(cfg.workdir, desc["path"], desc["sha256"])
        s, sub = state["sent"], dict(state["sub"], journal=desc["journal"])
        _expected_from_snapshot(s, state["expected"], desc["path"])
    except Exception as e:                  # noqa: BLE001 - gone, planted, or a class this release renamed
        return _unreadable(body, e, f["resumed"], "its result, which came back, was not filed")

    def collected():
        failed = f["failed"]
        if failed is not None:
            raise kbox_client.KboxMcpError(failed["stage"], failed["error"], hint=failed["hint"],
                                           detail=failed["detail"])
        return f["raw"]
    seen = {"deleted": set(), "published": set()}
    try:
        # the volume returns the follow job kept in the snapshot, read here rather than paged from KernelBox, and the
        # head outputs' whole buffers among them, which the run's .h5 is written with before it is published
        # (run_h5.write_run_h5), so no fetch of the serve's (serve/h5_fetch.py) ever looks for them at KernelBox
        kept = run_snapshots.kept_returns(desc["path"])
        with mcp_result.paged(kept), mcp_result.noting_returns(seen):
            results = mcp_exec.collect_submitted(sub, collected)
            code, payload = execute.with_static_audit(s, execute.finish_dispatched(s, results))
        code, payload = execute.reply_tail(body.get("sol"), code, payload)
    except Exception as e:                  # noqa: BLE001 - a snapshot an older release wrote (a key it lacks), say
        # the batch has ended: its results came back, or its follow job's wait was refused
        from .run.records import run_row_persisted
        filed = bool(desc.get("run_id")) and run_row_persisted(cfg, desc["run_id"])
        code, payload = _unrecoverable(body, f"filing its result failed ({type(e).__name__}: {e})", f["resumed"],
                                       "its row was filed, but not all of its .h5, remembered launch and ledger rows"
                                       if filed else "nothing of the run was written")
    else:
        if isinstance(payload, dict) and payload.get("ok") is True:
            moved = _plan_moved(cfg, s)
            if moved:
                payload["plan_moved"] = moved
    if isinstance(payload, dict):
        # what it deleted at KernelBox and what a published .h5 names, so its follow job drops only the rest
        payload[RETURNS_KEY] = {k: sorted(v) for k, v in seen.items()}
    return code, payload


def _take_slot(srv, run, admit, slot: dict, timeout: float) -> bool:
    """Wait up to ``timeout`` s, holding the run's results and its kernel's write lane, for a capacity slot to judge
    and file them in, as every op takes one (KSCOPE_MAX_PARALLEL_OPS) -> False when none freed, or when the run was
    cancelled meanwhile (a shutdown included), which holds no slot."""
    stage = "waiting for a capacity slot to record its result"
    srv.admit_stage(admit, stage)
    srv._run_set_stage(run, stage)
    got = srv._active_ops.acquire(timeout=timeout, key=slot["key"], weight=slot["weight"],
                                  background=slot["background"], demand=slot["demand"], person=slot["person"],
                                  cancelled=lambda: srv._run_state(run) == "cancelled")
    srv._run_set_stage(run, None)
    return bool(got)


def _expected_from_snapshot(s, expected: dict, path: str) -> None:
    """Give every expected array the run reads from an h5 file what the snapshot kept of it (:func:`_expected_kept`),
    so the run is judged against, and its result's .h5 holds, the arrays it was submitted with, though the files
    changed meanwhile. A linked file's array must hash as its submit recorded: raises ValueError when the file under
    the link was changed in place, or when the snapshot recorded no hash. This runs in the finish op, in the kernel's
    worker."""
    for pi, kept in expected.items():
        a = s.prepared.args[pi]
        if "values" in kept:
            a["expected"] = dict(a["expected"], values=kept["values"])
            continue
        link = run_snapshots.linked(path, kept.get("link"))
        if link is None:
            # a link that is gone reads as no expected array, never as the kernel's file now
            a["expected"] = dict(a["expected"], path=os.path.join(path, "gone.h5"))
            continue
        arr = _read_expected(link, a["expected"]["dataset"])
        if "sha256" not in kept or _array_sha256(arr) != kept["sha256"]:
            raise ValueError(f"expected array {a['expected']['dataset']!r} of the run's snapshot is not the one the "
                             "run was submitted with: its file was changed in place")
        a["expected"] = dict(a["expected"], values=arr) if arr is not None else dict(a["expected"], path=link)


def _cancel_batch(desc: dict) -> None:
    """Cancel the batch ``desc`` names, as the client it went as; best effort."""
    from rsi_core import mcp as _mcp
    rec = desc.get("journal")
    if isinstance(rec, dict):
        with contextlib.suppress(Exception):
            _mcp.cancel_handed([rec])


def _plan_moved(cfg, s) -> Optional[str]:
    """The reply's line when the kernel's plan changed while the run waited, else None."""
    was = s.plan_hash8
    if not was:
        return None
    prepared = s.prepared
    ref = prepared.resolution.body.get("plan")
    try:
        from . import plan_lookup
        doc, _pdir, refusal, _info = plan_lookup.plan_for_launch(
            cfg, prepared.subject.name, prepared.function, None if ref in (None, True) else ref,
            evaluate=False)
    except Exception:                      # noqa: BLE001 - advisory: the run's result stands
        return None
    now = str((doc or {}).get("hash") or "")[:8] if refusal is None else ""
    return PLAN_MOVED.format(was=was, now=now or "gone") if now != was else None

