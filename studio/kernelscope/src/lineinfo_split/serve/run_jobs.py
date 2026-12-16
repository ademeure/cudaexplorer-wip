"""Durable pending-run records, in each kernel's ``run_jobs`` head (docs/design/ITEM_STORE.md
section 5): ``{"jobs": {run_id: record}}``. Orphaned queued or running records become
killed_by_restart with the studio's restart facts, and shutdown cancellations are frozen before
the serve stops. A record goes with its kernel's heads. Finished records past ``KEEP_S`` are pruned
from the head being written, and from every kernel's at the startup sweep.
"""
from __future__ import annotations

import json
import math
import os
import secrets
import time
from typing import Optional, Tuple

RESTART_FILE = "kg_restart.json"
KEEP_N = 1000
KEEP_S = 7 * 86400.0
FINAL = ("finished", "failed", "cancelled")
KILLED = "killed_by_restart"
CAUSE_MAX = 300
# a bigger kg_restart.json is malformed
RESTART_MAX_BYTES = 64 * 1024
# ids a reply shows, so a reply rebuilt from the record shows the same ones
REPLY_ID_KEYS = ("id", "submission_id")
ERROR_MAX = 500
DETAIL_MAX = 200

# Minted at serve start, never import: a hosted studio may restore an imported
# process from a memory snapshot (kszygote.py), and then no restart would look like one.
OWNER: Optional[str] = None
# when this process started: the restart time used without the studio's file
STARTED_AT: Optional[float] = None


def owner() -> str:
    global OWNER, STARTED_AT
    if OWNER is None:
        OWNER = f"{os.getpid()}-{secrets.token_hex(6)}"
        STARTED_AT = time.time()
    return OWNER


from ..items.job_keys import HEAD
COLS = ("run_id", "actor", "kind", "name", "ids", "public_id", "state", "detail",
        "submitted_ns", "started_ns", "updated_ns", "ended_ns", "code", "error", "owner",
        "restart", "shown", "handover", "resume")
# ``handover``: the in-flight journal records (rsi_core.mcp.read_journal) of the KernelBox runs a
# serve left running for this record when a release restarted it, else None (hand_over), each with
# its URL as its endpoint_id (stored_runs; live_runs puts the URL back from the configuration).
# ``resume``: what the next serve needs to run the record's op again and collect those runs
# (run_pending.resume), else None; a record handed over without it has its runs cancelled. Its
# follow snapshot's journal record is stored the same way. ``error``: its words without a URL
# (saved_endpoint.redact_text).


def _kernel(name) -> str:
    """The kernel whose head holds a record: the request's name as the op reads it ("live" for
    none)."""
    from .validate import _sanitize_name
    return _sanitize_name(name if isinstance(name, str) else "")


def _kernels(data_dir: str) -> list:
    from .. import items
    return sorted(items.heads.read_all(data_dir,HEAD))


def _record(r: dict) -> dict:
    """A record as the head keeps it: every column, ``ids`` a list."""
    if r.get("state") not in FINAL + ("queued", "running"):
        raise ValueError(f"run job state {r.get('state')!r} is not one of queued, running, "
                         f"{', '.join(FINAL)}")
    if not isinstance(r.get("run_id"), str) or not r["run_id"]:
        raise ValueError("a run job record needs a run_id")
    from .. import saved_endpoint
    rec = {c: r.get(c) for c in COLS}
    rec["ids"] = list(r.get("ids") or [])
    rec["shown"] = r.get("shown") or None
    rec["error"] = saved_endpoint.redact_text(rec["error"])
    return rec


def stored_runs(recs) -> Optional[list]:
    """In-flight journal records as a run record keeps them, 7 days on disk: each run's KernelBox URL
    as its endpoint_id (saved_endpoint.py), so the record names no live host. None when a URL cannot be
    digested (no endpoint key), so nothing is handed over and the runs are cancelled as before. A run
    sent through a person's page keeps rsi_core.mcp.RELAY_URL, which names no host."""
    from rsi_core import mcp
    from .. import saved_endpoint
    out = []
    for rec in recs or ():
        if isinstance(rec, dict) and "url" in rec and rec["url"] != mcp.RELAY_URL:
            eid = saved_endpoint.endpoint_id(rec["url"])
            if eid is None:
                return None
            rec = dict({k: v for k, v in rec.items() if k != "url"}, endpoint_id=eid)
        out.append(rec)
    return out


def live_runs(recs) -> list:
    """Stored journal records (:func:`stored_runs`) with their URL back, in memory only: the
    KernelBox URL this process's configuration names whose endpoint_id each record holds. A record
    none matches stays without one, which rsi_core.mcp refuses to cancel or collect, as it refuses a
    run no configured credential matches."""
    from rsi_core import mcp
    from .. import saved_endpoint
    by_id = None
    out = []
    for rec in recs or ():
        if isinstance(rec, dict) and "url" not in rec and rec.get("endpoint_id"):
            if by_id is None:
                by_id = {saved_endpoint.endpoint_id(u): u for u in mcp.configured_urls()}
            if by_id.get(rec["endpoint_id"]):
                rec = dict(rec, url=by_id[rec["endpoint_id"]])
        out.append(rec)
    return out


def _stored_resume(how):
    """``resume`` (run_pending._resume_of) as a run record keeps it: its follow snapshot's journal
    record as :func:`stored_runs` keeps one, or none when it cannot be (run_pending._handed_follow
    takes the batch's record from ``handover`` anyway)."""
    follow = how.get("follow") if isinstance(how, dict) else None
    if not isinstance(follow, dict) or not isinstance(follow.get("journal"), dict):
        return how
    journal = (stored_runs([follow["journal"]]) or [None])[0]
    return dict(how, follow=dict(follow, journal=journal))


def _prune(jobs: dict, keep_n: int, keep_s: float) -> None:
    """Drop final records older than ``keep_s``, and past the ``keep_n`` newest final ones; a
    restart-killed record goes by age only."""
    cutoff = time.time_ns() - int(keep_s * 1e9)
    final = [r for r in jobs.values() if r.get("state") in FINAL]
    for r in final:
        if (r.get("updated_ns") or 0) < cutoff:
            jobs.pop(r["run_id"], None)
    ranked = sorted((r for r in final if r["run_id"] in jobs and r.get("code") != KILLED),
                    key=lambda r: (r.get("updated_ns") or 0, r["run_id"]), reverse=True)
    for r in ranked[max(0, int(keep_n)):]:
        jobs.pop(r["run_id"], None)


def restart_path(data_dir: str, workdir: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(data_dir)), RESTART_FILE)


def _num(x) -> bool:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(float(x))
    except OverflowError:
        return False


# restart-file times must be Unix times in 2000..2100 (1e300 overflowed the settle)
_EPOCH_MIN, _EPOCH_MAX = 946684800.0, 4102444800.0


def _epoch(x) -> bool:
    return _num(x) and _EPOCH_MIN <= float(x) <= _EPOCH_MAX


def read_restart(data_dir: str, workdir: str) -> dict:
    """The restart this serve followed: the studio's file facts, else
    ``{source: "serve", at}`` (plus ``problem`` for an unusable file). Never raises."""
    owner()
    now = STARTED_AT if STARTED_AT is not None else time.time()
    serve = {"source": "serve", "at": now}
    path = restart_path(data_dir, workdir)
    if not os.path.exists(path):
        return serve
    try:
        with open(path, "rb") as f:
            raw = f.read(RESTART_MAX_BYTES + 1)
        if len(raw) > RESTART_MAX_BYTES:
            return dict(serve, problem=f"{RESTART_FILE} is over "
                                       f"{RESTART_MAX_BYTES // 1024} KB")
        got = json.loads(raw)
    except (OSError, ValueError, RecursionError) as exc:
        return dict(serve, problem=f"{RESTART_FILE}: {type(exc).__name__}: {exc}"[:200])
    if not isinstance(got, dict) or not _epoch(got.get("at")):
        return dict(serve, problem=f"{RESTART_FILE} has no Unix time 'at'")
    out = {"source": "studio", "at": float(got["at"])}
    clean = got.get("clean")
    out["clean"] = clean if isinstance(clean, bool) else None
    cause = got.get("cause")
    out["cause"] = cause[:CAUSE_MAX] if isinstance(cause, str) and cause.strip() else None
    for k in ("predecessor_heartbeat", "restored_save_at"):
        out[k] = float(got[k]) if _epoch(got.get(k)) else None
    return out


def utc(t) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(float(t)))
    except (TypeError, ValueError, OverflowError, OSError):
        return "an unknown time"


def was(rec: dict) -> str:
    """A record's state with its own words (``running (instrumenting: ...)``)."""
    st, detail = rec.get("state") or "queued", rec.get("detail")
    if not detail or detail == st or detail.startswith(st + " "):
        return detail or st
    return f"{st} ({detail})"


def killed_words(rec: dict, facts: dict) -> str:
    who = "studio" if facts.get("source") == "studio" else "serve"
    words = f"the {who} restarted at {utc(facts.get('at'))} while this run was {was(rec)}"
    if facts.get("cause"):
        words += f"; cause: {facts['cause']}"
    return words + "; it did not finish, so run it again"


def _finalize(facts: dict):
    """End orphans at the predecessor's heartbeat, else the restart time, never before their last update."""
    def go(rec):
        hb = facts.get("predecessor_heartbeat")
        end = hb if _epoch(hb) else facts.get("at")
        end_ns = int(end * 1e9) if _epoch(end) else time.time_ns()
        ended = max(min(end_ns, time.time_ns()), rec.get("updated_ns") or 0)
        return KILLED, killed_words(rec, facts), facts, ended
    return go


def put(data_dir: str, recs: list, busy_ms: Optional[int] = None, *,
        deferred: Optional[set] = None, existing_only: Optional[set] = None) -> dict:
    """Write native pending-run heads while their scheduling family leases remain held.

    Each record is checked against kernel liveness. A bounded writer wait defers busy
    heads during shutdown; the record of a finished helper cannot be replayed later.
    ``existing_only`` names completed entries whose lease has closed: late aliases may
    amend those records, but never recreate a record removed with its kernel or by pruning.
    """
    from .. import items
    by_kernel: dict = {}
    refused: dict = {}
    for r in recs:
        try:
            rec = _record(r)
            k = _kernel(rec["name"])
            if not items.family.kernel_ok(k):
                raise ValueError('a run record needs a valid kernel name')
        except (ValueError, items.ItemError) as e:
            rid = r.get("run_id") if isinstance(r, dict) else None
            refused[rid if isinstance(rid, str) else repr(rid)] = str(e)
            continue
        by_kernel.setdefault(k, []).append(rec)
    wait_s = None if busy_ms is None else max(0, int(busy_ms)) / 1000.0
    for k, rows in by_kernel.items():
        try:
            with items.family.hold(data_dir,[k],what='the run records',blocking=deferred is None):
                refused.update(_put_rows(data_dir,k,rows,wait_s,existing_only or set()))
        except items.family.FamilyBusy:
            if deferred is not None:
                deferred.update(row['run_id'] for row in rows)
        except items.ItemError as error:
            if error.code == 'head_busy' and deferred is not None:
                deferred.update(row['run_id'] for row in rows)
            elif error.code == 'kernel_gone':
                refused.update((row['run_id'],str(error)) for row in rows)
            else:
                raise
    return refused


def _put_rows(data_dir: str, k: str, rows: list, wait_s, existing_only: set) -> dict:
    from .. import items
    refused = {}
    with items.heads.update(data_dir, k, HEAD, wait_s=wait_s) as doc:
        if not items.heads.alive(data_dir,k):
            raise items.ItemError('kernel_gone',f'kernel {k!r} is gone; its run record was not written')
        jobs = doc.setdefault("jobs", {})
        for rec in rows:
            cur = jobs.get(rec["run_id"])
            if cur is None and rec["run_id"] in existing_only:
                refused[rec["run_id"]] = "the completed run record was removed; its aliases were not saved"
                continue
            if cur is None or cur.get("state") not in FINAL or (
                    cur.get("state") == rec["state"] and cur.get("owner") == rec["owner"]):
                jobs[rec["run_id"]] = rec
        _prune(jobs, KEEP_N, KEEP_S)
        if not jobs:
            doc.clear()
    return refused


def prune_all(data_dir: str) -> int:
    """Prune every kernel's head as a write prunes its own -> how many records went. A head with
    nothing to prune is not written, nor is one of a kernel being deleted (pruned on a later pass).
    It only removes records, so it checks no incarnation."""
    from .. import items
    gone = 0
    for k in _kernels(data_dir):
        try:
            jobs = dict(items.heads.read(data_dir, k, HEAD).get("jobs") or {})
            n = len(jobs)
            _prune(jobs, KEEP_N, KEEP_S)
            if len(jobs) == n:
                continue
            with items.family.hold(data_dir, [k], what="the run records prune", blocking=False), \
                    items.heads.update(data_dir, k, HEAD) as doc:
                jobs = doc.setdefault("jobs", {})
                n = len(jobs)
                _prune(jobs, KEEP_N, KEEP_S)
                gone += n - len(jobs)
                if not jobs:
                    doc.clear()
        except items.ItemError:
            continue                                    # an unreadable head is left as it is
    return gone


def hand_over(data_dir: str, name, run_id: str, by_sid: dict, ids=(), resume=None) -> list:
    """A serve restarting for a release leaves a pending run's KernelBox runs going: store on the
    queued or running record ``run_id`` the journal records among ``by_sid`` (submission id ->
    record) that the record's ids or ``ids`` name -> the submission ids stored, none when the
    record is not there to take them, its head is busy or a URL cannot be digested. The record
    names each run's endpoint by its endpoint_id (:func:`stored_runs`). The caller cancels a run
    not stored."""
    from .. import items
    k = _kernel(name)
    with items.family.hold(data_dir, [k], what="the run hand-over", blocking=False), \
            items.heads.update(data_dir, k, HEAD, wait_s=0.5) as doc:
        rec = (doc.get("jobs") or {}).get(run_id)
        if rec is None or rec.get("state") in FINAL:
            return []
        mine = stored_runs([by_sid[sid] for sid in sorted(set(rec.get("ids") or []) | set(ids))
                            if sid in by_sid])
        if not mine:
            return []
        rec.update(handover=mine, resume=_stored_resume(resume), updated_ns=time.time_ns())
    return [r["sid"] for r in mine]


def _kill_orphans(data_dir: str, kernel: str, finalize, only: Optional[str] = None,
                  adopt: Optional[list] = None) -> list:
    """Fail every queued or running record of ``kernel`` another serve process wrote, holding its
    family shared, so no delete runs under the sweep. A killed record keeps its ``handover`` until
    the runs it names are cancelled (cancel_handed). With ``adopt``, a record handed over with
    its ``resume`` is not failed: this process becomes its owner and it goes on ``adopt``, for the
    caller to run again (run_pending.resume)."""
    from .. import items
    out = []
    me = owner()
    with items.family.hold(data_dir, [kernel], what="the run records sweep"), \
            items.heads.update(data_dir, kernel, HEAD) as doc:
        jobs = doc.get("jobs") or {}
        for rid, rec in jobs.items():
            if rec.get("state") in FINAL or rec.get("owner") == me or (only and rid != only):
                continue
            if adopt is not None and rec.get("handover") and rec.get("resume"):
                rec.update(owner=me, updated_ns=time.time_ns())
                adopt.append(dict(rec))
                continue
            code, error, restart, ended = finalize(rec)
            rec.update(state="failed", code=code, error=error, restart=restart, resume=None,
                       ended_ns=ended, updated_ns=time.time_ns())
            out.append(dict(rec))
    return out


def sweep(data_dir: str, workdir: str, adopt: Optional[list] = None) -> int:
    """Finalize orphaned queued/running records of every kernel, cancel the KernelBox runs that
    ended records were handed (these and any an earlier start could not cancel), and prune every
    kernel's head. The records handed over with what resumes them go on ``adopt`` instead."""
    from .. import items
    facts = read_restart(data_dir, workdir)
    n = 0
    for k in _kernels(data_dir):
        n += len(_kill_orphans(data_dir, k, _finalize(facts), adopt=adopt))
        jobs = items.heads.read(data_dir, k, HEAD).get("jobs") or {}
        cancel_handed(data_dir, [rec for rec in jobs.values()
                                 if rec.get("handover") and rec.get("state") in FINAL])
    prune_all(data_dir)
    return n


def cancel_handed(data_dir: str, recs: list, opening: Optional[int] = None) -> None:
    """Cancel, off this thread, the KernelBox runs the ended records ``recs`` were handed, each as
    the client it went as: nothing collects them, so they must not hold a GPU for nobody. A record
    gives up its ``handover`` once KernelBox answered for every run in it; until then each serve
    start tries again (sweep). ``opening``: the store's opening the records' runs began on
    (run_pending.RecordWriter.opening), by default its opening now."""
    recs = [r for r in recs if r.get("handover")]
    if not recs:
        return
    # the record writer gates every record write: once this serve's store has closed, this thread
    # leaves its records alone, as a stopped serve's process would
    from .run_pending import WRITER
    opening = WRITER.opening(data_dir) if opening is None else opening

    def go():
        from rsi_core import mcp
        from .. import items
        for rec in recs:
            try:
                got = mcp.cancel_handed(live_runs(rec["handover"]), timeout_s=15.0)
            except Exception as e:                 # noqa: BLE001 — a cancel never stops the serve
                got = {h.get("sid"): f"{type(e).__name__}: {e}" for h in rec["handover"]}
            for sid, how in sorted(got.items(), key=str):
                print(f"[serve] run {sid}, handed over by the last serve: "
                      + ("cancelled" if how in ("freed", "cancelled")
                         else f"not cancelled ({how}), so it may still run at KernelBox; the next "
                              "serve start tries again"), flush=True)
            if not all(how in ("freed", "cancelled") for how in got.values()):
                continue
            try:
                k = _kernel(rec["name"])
                with WRITER.writing_since(data_dir, opening) as writable:
                    if not writable:
                        print(f"[serve] run record {rec['run_id']}: its hand-over was not cleared, "
                              "because the serve stopped; the next start cancels once more", flush=True)
                        continue
                    with items.family.hold(data_dir, [k], what="the run hand-over"), \
                            items.heads.update(data_dir, k, HEAD) as doc:
                        cur = (doc.get("jobs") or {}).get(rec["run_id"])
                        if cur is not None and cur.get("handover") == rec["handover"]:
                            cur["handover"] = None
            except Exception as e:                 # noqa: BLE001 — the next start cancels once more
                print(f"[serve] run record {rec['run_id']}: its hand-over was not cleared "
                      f"({type(e).__name__}: {e})", flush=True)
    import threading
    threading.Thread(target=go, daemon=True, name="run-handover-cancel").start()


def _lookup(data_dir: str, rid: str, actor: str) -> Optional[Tuple[str, dict]]:
    """``(kernel, record)`` of ``actor``'s record named by its own id, else the newest one that
    handed out ``rid``."""
    from ..items import job_keys
    return job_keys.lookup(data_dir, rid, actor)


def find(data_dir: str, workdir: str, rid: str, actor: str) -> Optional[dict]:
    """An actor-owned record; an orphan the startup sweep missed is finalized first."""
    if not data_dir:
        return None
    got = _lookup(data_dir, rid, actor)
    if got is None:
        return None
    kernel, rec = got
    if rec["state"] in FINAL:
        return rec
    if rec["owner"] == owner():
        # this serve adopted it and its resume has not registered it yet (run_pending.resume)
        return rec if rec.get("resume") else None
    # a request thread still answering once its serve's store has closed settles nothing; the next start's
    # sweep does. Its opening is the store's now, so after a later serve's reopen it would settle the
    # orphan in that serve's store: server_close joins request threads, and the test serves assert none is left
    from .run_pending import WRITER
    with WRITER.writing_since(data_dir, WRITER.opening(data_dir)) as writable:
        if not writable:
            return rec
        cancel_handed(data_dir, _kill_orphans(data_dir, kernel, _finalize(read_restart(data_dir, workdir)),
                                              only=rec["run_id"]))
    got = _lookup(data_dir, rid, actor)
    return got[1] if got else None


def _never_received(rec: dict) -> str:
    """A restart-killed run's result never arrived; KernelBox may still have run
    (and billed) it, so resending is the caller's choice."""
    who = "studio" if (rec.get("restart") or {}).get("source") == "studio" else "serve"
    return (f"the {who} never received its result (KernelBox may still have run "
            "it); runs {name} lists the runs whose results were stored")


def _common(rec: dict) -> dict:
    out = {"id": rec.get("public_id") or rec["run_id"], "state": rec["state"],
           "kind": rec.get("kind")}
    # other ids the replies showed (submission_id)
    shown = rec.get("shown")
    if isinstance(shown, dict):
        for k in REPLY_ID_KEYS[1:]:
            if isinstance(shown.get(k), str) and shown[k]:
                out[k] = shown[k]
    if rec.get("name"):
        out["name"] = rec["name"]
    if rec.get("submitted_ns"):
        out["submitted_at"] = utc(rec["submitted_ns"] / 1e9)
        if rec.get("ended_ns"):
            out["elapsed_s"] = round((rec["ended_ns"] - rec["submitted_ns"]) / 1e9, 1)
    return out


def resuming_reply(rec: dict) -> Tuple[int, dict]:
    """run_status and run_result for a run this serve adopted and is about to run again."""
    pid = rec.get("public_id") or rec["run_id"]
    return 200, {"ok": True, "stage": "pending", "pending": True, "done": False, **_common(rec),
                 "note": "the serve restarted for a release and is picking this run up again",
                 "hint": f'run_result {{"id": "{pid}", "wait_s": 45}} waits up to 45 s for its reply'}


def status_reply(rec: dict) -> Tuple[int, dict]:
    if rec["state"] not in FINAL:
        return resuming_reply(rec)
    out = {"ok": True, "done": True, **_common(rec), "stored": True}
    if rec["state"] != "finished":
        if rec.get("code"):
            out["code"] = rec["code"]
        if rec.get("error"):
            out["error"] = rec["error"]
    if rec.get("code") == KILLED:
        out["restart"] = rec.get("restart")
        out["hint"] = _never_received(rec)
    else:
        out["hint"] = ("its reply was held in the serve's memory and is gone; "
                       "runs {name} lists the stored run")
    return 200, out


def result_reply(rec: dict) -> Tuple[int, dict]:
    """run_result from a record: a restart-killed run's failure, else "its reply is gone"."""
    if rec["state"] not in FINAL:
        return resuming_reply(rec)
    base = _common(rec)
    if rec.get("code") == KILLED:
        return 500, {"ok": False, "stage": "restart", "code": KILLED,
                     "error": rec.get("error") or "killed by a restart",
                     "done": True, **base, "restart": rec.get("restart"),
                     "hint": _never_received(rec)}
    out = {"ok": False, "stage": "request", "code": "run_reply_gone",
           "error": (f"run {base['id']} {rec['state']}"
                     + (f" at {utc(rec['ended_ns'] / 1e9)}" if rec.get("ended_ns") else "")
                     + ", but its reply was held in the serve's memory and is gone "
                       "(the serve restarted since, or the reply expired)"),
           "done": True, **base,
           "hint": "run_status {id} has its state; runs {name} lists the stored run"}
    if rec["state"] != "finished":
        out["run_code"], out["run_error"] = rec.get("code"), rec.get("error")
    return 410, out
