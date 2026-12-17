"""The op dispatch core, shared by the /api/<op> route and the /mcp binding: admission,
gates, lanes, the job, and the recording tail."""
from __future__ import annotations

import contextlib
import os
import time
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

from .. import box_level
from . import activity as _activity
from . import artifact_parse
from . import calllog
from . import checkout_ops as _checkout_ops
from . import gpu_ops as _gpu_ops
from . import build_watch, exptree, phased, reply_columns
from . import run_pending as _run_pending
from . import textedit as _textedit
from . import undo_list as _undo_list
from . import run_follow, run_snapshots
from .lanes import (GUEST_ARCH_LANES, GUEST_SLOTS, NEWER_BUILD, WARM_UNAVAILABLE, _LANE_SASSDUMP, _RUN_LANE_SUFFIX,
                    _LaneRun, _SpawnRefused, _acquire_first_lane, _lane_artifact, _lane_holder, _lane_key_for,
                    _lane_keys_for_request, _lane_wait_stage, _take_lane, _with_page_lane, lane_order)
from .lanes import UPGRADE_OPS as _UPGRADE_OPS
from .op_table import (_PARSES_ARTIFACT_OPS, _REMOTE_ONLY_OPS, _in_serve_process,
                       _op_is_hermetic, _serve_read, _resolve_version_prefixes, _unknown_key_refusal)
from .op_reads import as_read, handed_back
from .request_context import DispatchRequest
from .stage_ledger import _SKIP_OPS as _NO_LEDGER_OPS
from .stage_ledger import _record_op_stages
from .staleness import MEASUREMENT_OPS
from .validate import (PLACEMENT_WAIT_OPS, _ms, _req_name, _sanitize_name,
                       placement_wait_refusal, refuse, request_placement_wait)
from .worker_pool import _max_parallel_ops
from rsi_core import mcp as _mcp


def _after_write(srv, op_name: str, body, payload, actor, disown: bool = True) -> None:
    """After an op on a target: another principal's write ends an agent's claim on a target
    it made (again, since the claim may have landed while this op waited for its lane;
    serve/agent_copy.py), and a new state records the launch plans it was made under
    (serve/plan_versions.py). Advisory: never turns the op's reply into a failure."""
    from . import agent_copy, plan_versions
    try:
        if disown:
            agent_copy.disown(srv.workdir, op_name, body, actor)
    except Exception:                                    # noqa: BLE001
        pass
    # only an op that makes a state (a run's reply names its version too)
    if not (op_name in exptree.TREE_OPS and isinstance(payload, dict)
            and payload.get("ok") is True and payload.get("version_id")):
        return
    name = payload.get("name") if isinstance(payload.get("name"), str) else None
    if not name:
        return
    from .. import items
    try:
        # the kernel's family held for the record (re-entrant in the tail, which holds it already),
        # and no record for a kernel that is gone: the request retains its family lease
        with items.family.hold(srv.data_dir, [name], what="the plan record"):
            if not items.heads.alive(srv.data_dir, name):
                return
            plan_versions.note_state(SimpleNamespace(workdir=srv.workdir, data_dir=srv.data_dir),
                                     name)
    except Exception as e:                               # noqa: BLE001
        payload.setdefault("warnings", []).append(
            f"the launch plans this state was made under were not recorded "
            f"({type(e).__name__}), so Work from here cannot bring them back")

def _touched(srv, op_name: str, body, payload, actor) -> list:
    """The kernels an op may have grown or shrunk: the ones its request names and the one its
    reply names (op_kernels.kernels_of), for the size rule's measure."""
    from .op_kernels import kernels_of
    try:
        names = list(kernels_of(op_name, body, data_dir=srv.data_dir, workdir=srv.workdir,
                                actor=actor))
    except Exception:                         # noqa: BLE001 — the reply's name still counts
        names = []
    named = payload.get("name") if isinstance(payload, dict) else None
    if isinstance(named, str) and named:
        names.append(named)
    return names


def _kick_dump_lane(srv, op_name: str, touched: list, actor: str = "unknown",
                    from_loopback: bool = False) -> None:
    """Start a person's dump-lane worker at their first answered request on one of their kernels, not
    when their serve boots (personal_backend._bootstrap), so their first SASS editor open meets a
    warm worker (0.07-0.10 s against 2.8-4.9 s cold on the host). A page that opens a kernel
    counts as the person acting; a serve that answers nothing on a kernel of theirs (an agent's
    status read, a person with no kernels) warms nothing. The tutorial offer a fresh serve sends
    itself names every shipped tutorial, so it is not the person acting. Their first such request
    on a kernel with __sass__ blocks also readies that kernel's own lane for its first inline-SASS
    patch, as the request's ``actor`` (serve/startup.py:_prewarm_inline_sass). While the box is busy it waits
    for a later request. Advisory: it never fails the request."""
    if not srv.allow_run or op_name == "tutorial_offer":
        return
    from .. import catalog_heads
    from .startup import _prewarm_inline_sass, _prewarm_sassdump

    def has(name):
        try:
            return catalog_heads.picker_row(srv.data_dir, name) is not None
        except Exception:                     # noqa: BLE001 - a damaged head is not this kernel
            return False
    try:
        # a busy box starts no work ahead of need (box_level.holds_optional): the kick waits for a later request
        if not srv.__dict__.get("_dump_lane_kicked") and not box_level.holds_optional(box_level.current()) \
                and any(has(name) for name in touched):
            srv._dump_lane_kicked = True
            _prewarm_sassdump(srv)
        if srv.__dict__.get("_dump_lane_kicked"):
            _prewarm_inline_sass(srv, touched, actor=actor, from_loopback=from_loopback)
    except Exception:                         # noqa: BLE001 - the first dump starts it instead
        pass


def _kick_tree_walk(srv, op_name: str, touched: list) -> None:
    """Give a person's backend's walk of its tool trees ahead of their first ktime its go (the
    deploy walk, serve/startup.py:_walk_server_trees) at each answered request on one of their
    kernels, not when their serve boots, so a sign-in that runs nothing pays nothing, and a walk that
    gave up looks again at their next request. The tutorial offer a fresh serve sends itself is not
    the person acting. The walk itself waits for an idle serve and a box that is not busy; a go after
    it does nothing. It never fails the request."""
    go = srv.__dict__.get("_server_trees_go")
    if go is None or op_name == "tutorial_offer" or not touched:
        return
    from .startup import _walk_server_trees
    _walk_server_trees(go)


def _in_root(srv) -> bool:
    """Whether the request runs in the root workspace (serve/namespace.py); a dispatcher double
    with no workspaces is the root."""
    return not getattr(srv, "personal_client", lambda: False)()


def _with_refusal_code(code: int, payload: Any) -> Tuple[int, Any]:
    """Give every refusal the ``code`` GET /api/ops promises, from its status and stage
    when it names none.  A finished verdict (``stage: done``) is not a refusal."""
    if isinstance(payload, dict) and payload.get("ok") is False \
            and not payload.get("code") and payload.get("stage") != "done":
        stage = payload.get("stage")
        payload["code"] = (
            "busy" if code == 409 and stage == "busy"
            else "disabled" if stage == "disabled"
            else "not_found" if code == 404
            else "bad_request" if stage == "request"
            or (not stage and code in (400, 413, 415))
            else stage or "error")
    return code, payload


def _worker_total_ms(payload: Any) -> int:
    try:
        return int(((payload or {}).get("timings") or {}).get("total_ms") or 0)
    except Exception:
        return 0


# the host blocks in handler order; each is a tile of ``timings.host.bar``
_HOST_BLOCKS = ("accept", "admit", "queue", "history", "worker", "exptree", "ledger")


def _shared_ops(srv) -> int:
    """The capacity gate's slots for everyone: KSCOPE_MAX_PARALLEL_OPS, less the person's own slot in
    a person's own serve (worker_pool._gate_sizes)."""
    n = getattr(srv, "shared_ops", None)
    return _max_parallel_ops() if n is None else n


def _capacity_words(srv, person: bool) -> str:
    """The op limit a request met, in words: a person's counts the slots kept for people."""
    shared, people = _shared_ops(srv), getattr(srv, "person_ops", 0)
    if person and people > 0:
        return "%d ops at once for a signed person (KSCOPE_MAX_PARALLEL_OPS + KSCOPE_PERSON_OPS)" % (
            shared + people)
    return "%d ops at once (KSCOPE_MAX_PARALLEL_OPS)" % shared


#: When a request that found every op slot taken may come back. It already waited in the fair queue (its
#: lock_wait, 60 s by default, or a run's own budget) and no slot freed, so the slots are held by long
#: ops, and a retry queues as long again, so coming back sooner gains nothing. Without a number, one agent
#: resent h5_list 439 times in one session.
CAPACITY_RETRY_AFTER_S = 10


# What a person reads when their serve could not fork their op's worker from its warm parent in time
# (WARM_UNAVAILABLE): of a press, and of a run a restarted serve took up again (run_pending.resume), whose GPU work
# the last serve had sent and which ends here with its handed-over runs cancelled.
WARM_BUSY = ("The studio was too busy starting your workspace's tools to run this, so it did not run. Press it again "
             "in a few seconds.")
WARM_BUSY_RESUMED = ("The studio restarted while this ran and was too busy starting your workspace's tools to collect "
                     "its result, so the run was stopped. Press it again in a few seconds.")
# "the original call", as for an agent whose call was run_result, "the same call" read as "read it again"
WARM_HINT = ("send the original call again after retry_after_s; a run_result read of this run gives this same "
             "answer, because the run has ended")


def _failure(error: Exception, request: DispatchRequest) -> Tuple[int, dict]:
    """The answer of a worker op that raised: 429 busy with when to press again when its person's serve could not
    fork its worker from the warm parent in time, a busy box as a full op slot is; else op_worker.failed's 500.
    Never 503: a pending run keeps this answer for every run_result read (run_pending), and the page reads a 503
    as its serve restarting and reads again for minutes (webui/sassedit.js collectPress), where this answer is
    final."""
    if isinstance(error, _SpawnRefused) and str(error) == WARM_UNAVAILABLE:
        return refuse(429, "busy", WARM_UNAVAILABLE, WARM_BUSY if request.resume is None else WARM_BUSY_RESUMED,
                      hint=WARM_HINT, retry=True, retry_after_s=CAPACITY_RETRY_AFTER_S)
    from .op_worker import failed
    return failed(error)


def _capacity_busy(srv, person: bool) -> dict:
    """The refusal of a request whose wait for an op slot ran out with none free: nothing ran."""
    return {"ok": False, "stage": "busy",
            "error": "the server is at its parallel-operation limit, " + _capacity_words(srv, person)
                     + ", and no slot freed before this request's wait ran out; nothing ran",
            "retry_after_s": CAPACITY_RETRY_AFTER_S,
            "hint": "send the same call again after retry_after_s, and it queues for a slot again "
                    "(for as long as before, or for lock_wait seconds, 0 to 60, when the call names it); "
                    "status (GET /api/status) shows the "
                    "operations running now and each kernel's queue"}


PERSON_WAIT_WINDOW_S = 300.0


def note_person_wait(srv, wait_s: float, busy: bool = False) -> None:
    """A signed person's queue wait for an op, from dispatch to its op slot (the serve's gate, its
    lane and the slot), or to the busy refusal that ended it, for /api/status
    ``lanes.person_wait_s`` (status.py). Kept by time, never by count, so a busy minute stays in the
    window for an operator's probe that reads it every minute. A wait that ends at the serve's gate or
    a lane's own timeout counts as busy too; a warm read never does, because the serve answers it itself."""
    now = time.monotonic()
    waits = getattr(srv, "_person_waits", None)
    if waits is None:                   # a test's stub server keeps none
        return
    waits.append((now, wait_s, busy))
    while True:
        try:
            head = waits[0]
        except IndexError:
            return
        if now - head[0] <= PERSON_WAIT_WINDOW_S:
            return
        try:
            waits.remove(head)          # atomic, and only that old sample: another writer's prune
        except ValueError:              # took it first, never a fresh one
            pass


def _note_person_queue(srv, request, answer, elapsed_s: float) -> None:
    """One note per signed person's op that went to its lanes: the queue up to its slot, else a 409
    that ended the queue, busy when it was a busy refusal (the gate, a lane, the slot, or the family
    in use), a plain wait when the person cancelled it or the kernel went away meanwhile. A read the
    serve answered itself (None) and any other answer, which ended no wait for a slot, are not noted."""
    if request.slot_wait_s is not None:
        note_person_wait(srv, request.slot_wait_s)
        return
    reply = answer[1] if isinstance(answer[1], dict) else {}
    if answer[0] == 409:
        busy = reply.get("stage") == "busy" or reply.get("code") == "kernel_busy"
        note_person_wait(srv, elapsed_s, busy=busy)


def person_wait_status(srv) -> dict:
    """``{last, max_5min, n_5min, busy_5min}``: the latest signed person's queue wait in seconds, and
    the longest, the count and the busy refusals of those in the last 5 minutes, so a quiet 0 reads
    apart from no person at all and a refusal never reads as a quick slot."""
    now = time.monotonic()
    recent = [(w, b) for t, w, b in list(getattr(srv, "_person_waits", ())) if now - t <= PERSON_WAIT_WINDOW_S]
    return {"last": round(recent[-1][0], 3) if recent else None,
            "max_5min": round(max(w for w, _ in recent), 3) if recent else None,
            "n_5min": len(recent), "busy_5min": sum(1 for _, b in recent if b)}


def _attach_host_timings(payload: Any, *, t_start: float, blocks: dict) -> None:
    """Record the parent-side blocks of one request under ``timings.host``.

    The queue wait, the pipe round trip and the history tail are visible only here, and stay
    out of the worker's ``bar``.  ``blocks`` maps a _HOST_BLOCKS name to ``(at, ms)``; the
    ``worker`` block is the pipe round trip, and ``dispatch_ms`` its excess over the worker's
    own ``total_ms``.  ``payload.server_ms`` is the handler wall from the first request byte,
    so the client's wall minus it is network and serialization.  Idempotent, never raises."""
    try:
        if not isinstance(payload, dict):
            return
        t = payload.get("timings")
        if not isinstance(t, dict):
            t = payload["timings"] = {}
        now = time.monotonic()
        wall_ms = int(max(0.0, now - t_start) * 1000)
        worker_ms = _worker_total_ms(payload)
        host: dict = {}
        bar = []
        named = 0
        for name in _HOST_BLOCKS:
            blk = blocks.get(name)
            if not blk:
                continue
            at, ms = blk
            ms = int(max(0, ms))
            tile = {"name": name, "at": int(max(0.0, at - t_start) * 1000), "ms": ms}
            if name == "worker":
                tile["worker_ms"] = worker_ms
                host["dispatch_ms"] = max(ms - worker_ms, 0)
                named += tile["worker_ms"] + host["dispatch_ms"]
            else:
                host[name + "_ms"] = ms
                named += ms
            bar.append(tile)
        if blocks.get("capacity"):
            # inside queue_ms, not a tile of its own
            host["queue_capacity_ms"] = int(max(0, blocks["capacity"][1]))
        host["other_ms"] = max(wall_ms - named, 0)
        host["total_ms"] = max(wall_ms - worker_ms, 0)
        host["bar"] = bar
        t["host"] = host
        payload["server_ms"] = wall_ms
    except Exception:
        pass


_MAX_LOCK_WAIT = 60.0


def _lock_wait_for(body, default: float):
    """This request's lane wait -> ``(seconds, refusal_or_None)``.  A transport key, popped
    so no op sees it: an auto-triggered editor recompile sends a short one to fast-fail into
    a visible backoff.  Clamped to [0, 60]; 0 means "tell me now"."""
    if not isinstance(body, dict) or "lock_wait" not in body:
        return default, None
    raw = body.pop("lock_wait")
    if raw is None:
        return default, None
    if (isinstance(raw, bool) or not isinstance(raw, (int, float))
            or raw != raw):                       # NaN is not a wait
        return None, (400, {"ok": False, "stage": "request",
                            "error": "'lock_wait' must be a number of seconds "
                                     f"in [0, {_MAX_LOCK_WAIT:g}] or absent"})
    # clamp before float(): float(10**10000) raises OverflowError, a 500 for a field
    if raw > _MAX_LOCK_WAIT:
        return _MAX_LOCK_WAIT, None                          # +inf lands here
    if raw < 0:
        return 0.0, None                                     # -inf lands here
    return float(raw), None


def _lane_kernels(held: list) -> Optional[list]:
    """The kernels whose lanes ``held`` are (lanes._lane_artifact), for the worker's backstop
    (items.heads.op)."""
    from .lanes import _SIDE_LANE_SUFFIXES
    return sorted({nm for ln in held
                   if not any(ln["key"].endswith(suffix) for suffix in _SIDE_LANE_SUFFIXES)
                   for nm in [_lane_artifact(ln["key"])] if nm})


def _record_tail(srv, op_name, body, code, payload, rec, actor, *, tree_base, undo_cfg, undo_pre):
    """Record history before releasing the request's original family leases."""
    from .. import items
    named = payload.get('name') if isinstance(payload,dict) else None
    gone = bool(named and items.family.kernel_ok(named) and not items.heads.alive(srv.data_dir,named))
    try:
        if not gone:
            exptree.record_from_op(srv.data_dir,op_name,body,payload,base=tree_base,actor=actor)
        if not gone and isinstance(payload,dict) and ((code == 200 and payload.get('ok') is True)
                or (op_name == 'project_build' and isinstance(payload.get('builds'),list))):
            try:
                undo = _undo_list.after_op(undo_cfg,actor,op_name,body,payload,undo_pre)
                if undo:
                    payload['undo'] = undo
            except Exception as error:
                payload['undo_error'] = f'{type(error).__name__}: {error}'
        elif not gone and isinstance(payload,dict) and payload.get('ok') is False \
                and payload.get('nothing_changed') is not True:
            # a refusal that changed nothing (a stale or missing expect) leaves the person where they were
            try:
                _undo_list.after_refusal(undo_cfg,actor,op_name,body)
            except Exception as error:
                payload['undo_error'] = f'{type(error).__name__}: {error}'
    except Exception as error:
        rec['ok'],rec['stage'] = False,'history'
        code,payload = 500, {'ok':False,'stage':'history','op_effects_persisted':True,
            'error':f'the operation completed but its history could not be written: {type(error).__name__}: {error}'}
        srv.log_op_failure(rec,payload,code)
    if not gone:
        _after_write(srv,op_name,body,payload,actor)
        _checkout_ops.note_working(srv,op_name,payload)
        srv.note_failed_run(op_name,body,payload,actor,code,log_rec=rec)
    return code,payload


def kernel_marks_as(request) -> str:
    """The mark this request gives a kernel it writes (serve/kernel_marks.py:watching)."""
    from . import kernel_marks
    return kernel_marks.MCP if getattr(request, "via_mcp", False) else kernel_marks.PERSON


def _held_run(held: contextlib.ExitStack, fn, cfg, body, *,
              deadline: Optional[float] = None) -> Tuple[int, Any]:
    """``fn(cfg, body)`` under the op's holds, entered on ``held`` (op_worker.enter_op) -> its
    ``(code, reply)``, or the op's refusal when a kernel it names went while it waited to start,
    or stayed held past the request's queue ``deadline`` (time.monotonic; None waits).
    An exception is the op's 500, so the caller's journal still runs under the holds."""
    from .op_worker import enter_op
    wait_s = None if deadline is None else max(0.0, deadline - time.monotonic())
    refused = enter_op(held, fn, cfg, body, wait_s=wait_s)
    if refused is not None:
        return refused
    try:
        from .. import product_cache
        names = getattr(cfg, 'op_held_kernels', ())
        held.enter_context(product_cache.scope(cfg.data_dir,cfg.workdir,names[0] if len(names) == 1 else None))
        if getattr(cfg, "private_workspace", False):
            from rsi_core import serve_mode
            from . import private_remote
            from .op_worker import _op_client
            with private_remote.track_calls(cfg.workdir):
                client, weight = _op_client(cfg)
                with _mcp.user_client(client, weight):
                    return fn(cfg, body)
        return fn(cfg, body)
    except Exception as e:                       # noqa: BLE001 — the op's own failure
        from ..items import ItemError
        from .op_worker import _op_refusal, failed
        if isinstance(e, ItemError) and e.code in ("family_lock_unavailable", "kernel_lock_unavailable"):
            return _op_refusal(e)
        return failed(e)


def _phase_gate(srv, op_name: str, body, actor=""):
    try:
        gate = phased.gate_refusal(srv.workdir, op_name, body)
    except Exception:                      # a gate must never 500 an op
        return None
    try:
        from . import patch_wait
        return gate and patch_wait.pending_twin(srv, op_name, body, gate, actor)
    except Exception:                      # nor lift its refusal
        return gate


def _gate_names(gate) -> list:
    return list((gate[1] or {}).get("names") or [])


def _pending_marker(srv, nm: str, verify_mode: str) -> Optional[dict]:
    """``nm``'s pending-build marker when it is in ``verify_mode`` and carries a token."""
    m = phased.read_pending(srv.workdir, nm)
    if not isinstance(m, dict) or m.get("verify_mode") != verify_mode \
            or not isinstance(m.get("token"), str) or not m["token"]:
        return None
    return m


def _manual_pending_all(srv, op_name: str, gate) -> bool:
    """Every pending subject is a manual-mode marker with a token and the op depends on the
    proof: only then may dispatch fall through to the post-lock auto-verify."""
    try:
        if op_name not in phased.AUTO_VERIFY_OPS:
            return False
        names = _gate_names(gate)
        return bool(names) and all(_pending_marker(srv, nm, "manual") for nm in names)
    except Exception:
        return False


def _fast_pending_all(srv, op_name: str, gate) -> bool:
    """Every pending subject may be handled in fast mode (KSCOPE_VERIFIED_GATE): a full-mode
    marker with a token, a verdict window with no failure, and a run or NCU profile.  Any
    other gated op would race the client already collecting the same single-use token."""
    try:
        names = _gate_names(gate)
        return bool(names) and op_name in phased.PENDING_RUN_OPS and all(
            _pending_marker(srv, nm, "full") and phased.fast_mode(srv.workdir, nm) for nm in names)
    except Exception:
        return False


def _fast_run_convert(srv, op_name: str, body: dict, gate):
    """Convert a plain run into the sanctioned pending one (``phase_a: true``: it runs the
    outstanding build's own cubin, and its record is stored only once that build's verify
    passes, serve/phase_a_runs.py) and mark it against the proof's token, so a failed proof
    voids it visibly.  None when it cannot take that shape or the mark cannot be written."""
    if op_name not in phased.PENDING_RUN_OPS or not isinstance(body, dict):
        return None
    if body.get("phase_a") or body.get("patch_id") is not None \
            or body.get("compare") or body.get("ref") is not None \
            or body.get("_pending_cubin") is not None:
        return None
    names = _gate_names(gate)
    nm = body.get("name")
    if len(names) != 1 or names[0] != nm:
        return None
    m = phased.read_pending(srv.workdir, nm)
    tok = m.get("token") if isinstance(m, dict) else None
    if not tok or not phased.mark_action(srv.workdir, nm, tok, op_name):
        return None
    out = dict(body)
    out["phase_a"] = True
    # the op refuses when a different build is pending by dispatch time: the mark could
    # never void that run
    out["_phase_a_token"] = tok
    return out, {"name": nm, "token": tok, "op": op_name}


def _preempt_replaced(srv, run, lane: dict, op_name: str, actor) -> None:
    """A page build's ``preempt``, while it still queues: cancel the work on the code it replaces
    rather than wait behind it. That is the previous build's split+verify, and for a kernel's own
    build its sassrun of the working copy (on the kernel's lane or the ``#run`` side lane) with
    any early run its warm worker still runs in the background (serve/early_run.py). A run in its
    follow job is not one: its result is the version it was sent with, which the build does not
    replace. It holds no lane while its batch waits for a GPU, and once the batch is back it holds
    the kernel's write lane only for its short finish, which the build waits behind
    (serve/run_follow.py). Only the same caller's (``actor``) are stopped: another's
    queue as before, and so does a profile or a run of a saved version, which the build does not
    replace. The split+verify is stopped only where
    the caller's cancel could stop it (cancel.cancel_owner), so on a serve several people share one
    person's preempt never stops another's."""
    from .cancel import cancel_owner
    with srv._lanes_lock:
        busy = (lane.get("busy") if run.state == "queued" else None)
    if busy and busy.get("op") == "recompile_upgrade":
        srv.cancel_lane(lane, grace=3.0, owner=cancel_owner(srv, actor), expect=busy)
    nm = _lane_artifact(lane["key"]) if lane["key"].startswith("artifact:") else None
    if op_name != "recompile" or not nm:
        return
    seen = []
    for key in (lane["key"], lane["key"] + _RUN_LANE_SUFFIX):
        with srv._lanes_lock:
            ln = srv.lane_get(key)
            busy = ln.get("busy") if ln is not None and run.state == "queued" else None
        # a run holds its kernel's #run slot beside the write lane: it is cancelled once
        if busy and getattr(busy, "working_copy", False) and not getattr(busy, "following", False) \
                and not any(busy is b for b in seen):
            seen.append(busy)
            srv.cancel_lane(ln, grace=3.0, owner=actor, expect=busy, _coop=False,
                            reason=NEWER_BUILD)
    with srv._lanes_lock:
        still = run.state == "queued"      # a cancel of this build stops nothing of the last
    if still:
        srv.cancel_early_runs(nm, before=time.time(), actor=actor)


#: worker ops whose subject is the working build of a kernel that already exists, named by ``name``, and
#: whose worker refuses a name the serve does not know with patches._no_cubin_refusal
#: (run/prepare.py:acquire_capture_subject)
_KNOWN_SUBJECT_OPS = frozenset({"sass_trace"})


def _unknown_subject_refusal(op_name: str, body: dict, cfg) -> Optional[Tuple[int, dict]]:
    """The worker's own 404 unknown_artifact for an op of _KNOWN_SUBJECT_OPS whose kernel this serve does
    not know, or None. A saved state (``version_id``) and a stated one (``expect_version``, which the
    worker checks before the cubin and refuses in its own words) are the worker's to resolve."""
    if op_name not in _KNOWN_SUBJECT_OPS or not isinstance(body, dict) \
            or body.get("version_id") is not None or body.get("expect_version") is not None:
        return None
    name, bad = _req_name(body)
    if bad is not None:
        return None
    from .patches import _artifact_known, _find_cubin, _no_cubin_refusal
    if _artifact_known(cfg, name) or _find_cubin(cfg, name) is not None:
        return None
    return _no_cubin_refusal(name, cfg)


def _record_early_refusal(srv, op_name: str, body: dict, code: int, payload: dict, actor, *,
                          t_start: float, host_blocks: dict) -> Tuple[int, dict]:
    """Record a refusal _dispatch_on_lanes gives before its worker as the tail records the worker's
    own: the op log, the history tail (its undo list and failed-run journal) and the stage ledger."""
    rec = {"op": op_name, "name": payload.get("name") or _sanitize_name(body["name"]),
           "ok": bool(payload.get("ok")), "stage": payload.get("stage"),
           "elapsed_ms": _ms(host_blocks["queue"][0])}
    srv.log_op(rec, payload, code)
    code, payload = _record_tail(srv, op_name, body, code, payload, rec, actor, tree_base=None,
                                 undo_cfg=SimpleNamespace(workdir=srv.workdir, data_dir=srv.data_dir),
                                 undo_pre=None)
    _attach_host_timings(payload, t_start=t_start, blocks=host_blocks)
    rec["handler_ms"] = int((time.monotonic() - t_start) * 1000)
    _record_op_stages(srv.workdir, op_name, rec, payload)
    return code, payload


def _retract_fast_mark(srv, mark) -> None:
    """A converted run that never reached its op takes its mark back out."""
    if not mark:
        return
    try:
        phased.retract_action(srv.workdir, mark["name"], mark["token"], mark.get("op") or "sassrun")
    except Exception:
        pass


def _auto_verify_manual(srv, op_name: str, body: dict, gate, held: list,
                        actor: str, from_loopback: bool, regate, gpu_priority: Optional[str] = None,
                        run: Optional["_LaneRun"] = None, placement_person: bool = False,
                        via_mcp: bool = False):
    """Collect the manual-mode pending upgrades a gated op depends on, then re-evaluate the
    gate -> the refusal to send, or None to proceed.

    Any subject that is not a manual marker with a token keeps the refusal (a full-mode one
    is already being collected by the client).  Each collect runs on the parked build's own
    lane (its worker holds the PhasedBuild) as a prelude job of ``run``, so a cancel by
    either name stops it."""
    try:
        if op_name not in phased.AUTO_VERIFY_OPS:
            return gate           # a read-only surface: refuse, never build
        names = _gate_names(gate)
        if not names:
            return gate
        markers = {}
        for nm in names:
            markers[nm] = _pending_marker(srv, nm, "manual")
            if markers[nm] is None:
                return gate
        if op_name == "inline_sass" and body.get("name") in markers:
            # the patch is judged before its build lands, so no refusal of it lands one
            from .inline_sass_ops import early_refusal
            bad = early_refusal(SimpleNamespace(workdir=srv.workdir, data_dir=srv.data_dir, actor=actor), body)
            if bad is not None:
                return bad
        for nm, m in markers.items():
            proj, tgt = m.get("project"), m.get("target")
            if isinstance(proj, str) and proj and isinstance(tgt, str) and tgt:
                up_op = "project_build_upgrade"
                up_body = {"id": proj, "target": tgt, "upgrade_token": m["token"]}
                # the lane the build parked in, from the one resolver
                key = _lane_key_for(up_op, up_body, srv.data_dir)
            else:
                up_op = "recompile_upgrade"
                up_body = {"name": nm, "upgrade_token": m["token"]}
                key = "artifact:" + nm
            ln = srv.lane_by_key(key)
            owned = any(ln is h for h in held)
            if not owned and not ln["lock"].acquire(timeout=10.0):
                return gate
            attached = False
            try:
                fn_up = srv.op_fn(up_op)
                if fn_up is None:
                    return gate
                if run is not None and not owned:
                    srv._run_attach(run, ln)
                    attached = True
                code_u, up = srv._run_op(up_op, fn_up, up_body, ln,
                                         actor=actor, from_loopback=from_loopback,
                                         gpu_priority=gpu_priority, run=run, final=False,
                                         placement_person=placement_person, via_mcp=via_mcp)
            finally:
                if attached:
                    srv._run_detach(run, ln)
                if not owned:
                    ln["lock"].release()
            # This serve's record of parked builds took the worker's word on the build as the answer came, also when
            # a cancel answered for it (op_runner._run_op). The person's front keeps the rooms of their builds that
            # outlast their replies, and their serve, while that record holds any build of theirs, and a run's answered
            # pending while their serve still works on it (people.py:_end_lingering), so no longer than that.
            if isinstance(up, dict) and up.get("code") == phased.BUILD_UNADMITTED:
                # Its front did not let this op through as a build of nm, which the proof compiles as
                # (recompile_phased.proof_refusal): the op answers so before it runs, in words of what to do, and
                # the front sends it once more as that build. The op's own record logs it, so this collect,
                # which took nothing, is not logged as a second failure.
                return phased.unadmitted_refusal(nm, m)
            srv.log_op({"op": up_op, "name": nm,
                        "ok": bool(up.get("ok")),
                        "stage": (up.get("stage") or "") + " (auto-verify before " + op_name + ")"})
            if code_u == 200 and isinstance(up, dict) and up.get("ok"):
                # the build it lands is a state; the caller's own op (a run, say) wrote nothing.
                # Its plan record is the build's own write, so it is made under the build's holds,
                # and not for a kernel that went since (as the tail's, _record_tail)
                _after_write(srv, up_op, up_body, up, actor, disown=False)
            if run is not None and srv._run_state(run) == "cancelled":
                return gate                  # the caller answers cancelled
            if not (code_u == 200 and up.get("ok")):
                g = dict(gate[1])
                g["auto_verify"] = {
                    "name": nm, "stage": up.get("stage"), "error": str(up.get("error"))[:300]}
                # A collect that asks for a retry of a build still pending (a busy side build, a very busy box) left
                # the build parked, so the same op verifies it when sent again. Any other may
                # have ended the build, and a new build replaces it in every case: a project target's through
                # project_build.
                then = ("the build still waits for its proof, which this op verifies first when it is sent again"
                        if up.get("retry") is True and up.get("upgrade_pending")
                        else phased.build_again(nm, m) + ", then send this again")
                g["error"] = (str(g.get("error")) + " — the automatic verification this op triggered did not land ("
                              + str(up.get("stage")) + "); " + then)
                return gate[0], g
        return regate()
    except Exception:
        return gate                      # never let the trigger 500 an op


def proof_unadmitted(srv, op_name: str, body, request) -> Optional[Tuple[int, dict]]:
    """The 409 build_unadmitted that the op's first collect of a manual build's proof would answer
    (_auto_verify_manual), answered before the op answers anything else, or None to go on. A run with a
    wait answers pending (run_pending.dispatch), and a run on the person's own GPU begins its stream
    (handler._gpu_stamped), before that collect runs, so the collect's 409 would come too late for their
    personal front to send the op once more as that build (people.py:_admit_as_build).

    It is judged from what this serve already knows: it is a person's serve, the phase gate names a manual
    build's pending marker first, the request was not let through as a build of that kernel
    (DispatchRequest.admitted_build), and this serve's own record holds that build parked in a live worker
    (worker_pool.holds_parked), so the collect would compile its proof (recompile_phased.proof_refusal).
    Anything else goes on, to the collect's own answer, and so does a run a restart handed over after its
    submit (request.follow), which no gate on its kernel's state holds."""
    if op_name not in phased.AUTO_VERIFY_OPS or request.follow is not None or not srv.personal_client():
        return None
    gate = _phase_gate(srv, op_name, body, request.actor)
    if gate is None or not _manual_pending_all(srv, op_name, gate):
        return None
    name = _gate_names(gate)[0]
    marker = _pending_marker(srv, name, "manual")
    if name == request.admitted_build or marker is None or not srv.holds_parked(marker["token"]):
        return None
    return phased.unadmitted_refusal(name, marker)


_GATE_BUSY = {"ok": False, "stage": "busy", "error": "the server is briefly exclusive (the idle "
              "loop's picker warm-up) — retry in a moment"}
# A guest build (serve/guest_build.py) waits this long for one of its two slots, then answers GUEST_BUSY (a 503)
GUEST_WAIT_S = 5.0
_CANCELLED_BY_ID = {"ok": False, "stage": "cancelled", "code": "cancel_id",
                    "killed": False, "error": "cancelled by its cancel_id before it ran"}


def request_op_budget(srv, op_name: str, body, request) -> float:
    """The op's own timeout as it will run with the placement wait it settles: a wait is sent only
    with a submit_cubin_batch job of an op that takes the key, so the budget is the polled one when
    such an op has a wait to send, and the op's usual one otherwise (a
    person's run waited for its lane on the blocking budget, 600 s, while its job could wait
    1800 s to be placed)."""
    wait = request_placement_wait(body, request)
    return srv._op_timeout_for(op_name, body,
                               polled=wait is not None and op_name in PLACEMENT_WAIT_OPS,
                               placement_wait_s=wait)

class DispatchMixin:
    """LiveServer's op dispatch."""

    def internal_dispatch(self, op_name: str, actor: str):
        def go(body: dict):
            request = DispatchRequest(actor=actor, from_loopback=True)
            t0 = time.monotonic()
            code, payload = 500, None          # what a dispatch that raises is logged as
            # the serve's own surfaces (the import inbox) are the operator's, so the root workspace
            with contextlib.nullcontext():
                try:
                    code, payload = self.dispatch(op_name, dict(body), request)
                    return code, payload
                finally:
                    # the import inbox is the capture client's directory sink: its command-line
                    # surface
                    calllog.record(self.workdir, op_name, "cli", code, payload, t0=t0, actor=actor)
        return go

    def dispatch(self, op_name: str, body: dict, request: DispatchRequest) -> Tuple[int, dict]:
        """Dispatch within this process's fixed workspace, for every transport."""
        # A release's drain (serve/drain.py) waits for in_flight, which counts every dispatch until
        # it returns: a queued pending run's thread is inside its own dispatch the whole time.
        counter = self.__dict__.get("_dispatching")
        from . import drain as _drain
        person = _drain.is_person(getattr(request, "actor", None))
        if counter is not None:
            counter.enter(person)
        try:
            if counter is not None:
                # checked once counted, so a drain that began after the door's check sees this request or
                # refuses it; an MCP tool's further op runs on, because its call's own count
                # holds the drain, but an agent's only until the grace ends and then only a run's collect
                # or a cancel (drain._AGENT_PAST_GRACE); any other request is checked as its door checked it, now with its body
                if getattr(request, "via_mcp", False):
                    refused = (not person and _drain.agents_cut(self.workdir)
                               and _drain.refuses_now(self.workdir, op_name, body, person))
                else:
                    refused = _drain.refuses_now(self.workdir, op_name, body, person)
                if refused:
                    return 503, _drain.refusal()
            from ..items import database
            # a GPU request is counted as its person's while it runs, which a stop of the warm GPU reads
            gpu = _gpu_ops.gpu_use(op_name, body) is not None
            # and GPU work that could not finish before a release's announced restart is not started
            # (release_notice.py); what a drain lets through, a read, a collect or a cancel, always is
            from . import release_notice as _release_notice
            soon = _release_notice.refusal_for(self, gpu and not _drain.passes(op_name, body))
            if soon is not None:
                return 503, soon
            # The page's ask for the SASS pane's column answers in a phased build's reply (serve/reply_columns.py):
            # taken off the body here, so the op never sees it, and answered here in the serve process, where the
            # page's own reads of a posted listing run. Anywhere else (MCP, an unphased build) the op refuses the key.
            columns = None
            if (op_name == "recompile" and isinstance(body, dict) and reply_columns.KEY in body
                    and body.get("phased") is True and not getattr(request, "via_mcp", False)):
                body = dict(body)
                columns = body.pop(reply_columns.KEY)
                why = reply_columns.ask_error(columns)
                if why is not None:
                    return 400, {"ok": False, "stage": "request", "code": "bad_request", "error": why}
            with database.operation(), (_gpu_ops.in_flight(getattr(request, "actor", None)) if gpu
                                        else contextlib.nullcontext()):
                t_build = time.monotonic()
                code, payload = self._dispatch_scoped(op_name, body, request)
                if op_name == "guest_build":
                    # a worker that served earlier builds and died in this one is replaced, and the build runs once
                    # more on its successor (guest_build.retry_after_death)
                    from .guest_build import retry_after_death
                    if retry_after_death(body, code, payload, time.monotonic() - t_build):
                        code, payload = self._dispatch_scoped(op_name, body, request)
            if op_name == "guest_build":
                # a visitor reads a failure of the server's own in one plain sentence, never its words, and a whole
                # build is kept for the next build of the same content (guest_build.remember)
                from .guest_build import plain_failure, remember
                code, payload = plain_failure(code, payload)
                remember(body, code, payload)
            if columns is not None and code == 200:
                reply_columns.attach(self._op_config(request.actor, request.from_loopback, None,
                                                     via_mcp=request.via_mcp), columns, payload)
            from ..items import family
            if isinstance(payload, dict) and payload.get("code") == phased.BUILD_UNADMITTED \
                    and request.unadmitted is not None and family.kernel_ok(payload.get("name")):
                # the reply tells its personal front which kernel's build to let it through as first
                # (people.UNADMITTED_BUILD_HEADER)
                request.unadmitted(payload["name"])
            parked = getattr(request, "parked", None)
            if isinstance(payload, dict) and isinstance(body, dict) and parked is not None and self.personal_client():
                # The reply tells its personal front which kernel's build it leaves parked, whose room the collect of
                # that build's proof takes over (people.PARKED_BUILD_HEADER), as the front may not know the kernel
                # itself: a build's reply that parked it, and a collect's that left it parked. handler.end_headers
                # names the kernel this serve's record booked with the build's token, and only while the record
                # still holds that build, as a later dispatch of the same request may have collected it (an agent's
                # propose_version), and a collect may name another kernel than its
                # token's build.
                token = body.get("upgrade_token") if op_name in _UPGRADE_OPS else payload.get("upgrade_token")
                if isinstance(token, str) and token:
                    parked(token)
            return code, payload
        finally:
            if counter is not None:
                counter.leave(person)
            # on every route (a lane, the serve, a pending run's own thread): its GPU run,
            # refusal or cancel changed KernelBox's queue (status.py gpu_queue_mark_stale)
            mark = getattr(self, "gpu_queue_mark_stale", None)
            if mark is not None and _gpu_ops.gpu_use(op_name, body) is not None:
                mark()

    def _dispatch_scoped(self, op_name: str, body: dict, request: DispatchRequest) -> Tuple[int, dict]:
        keeper = self.__dict__.get("usage")
        if keeper is not None:
            from .usage import disk_low_refusal, space_full_refusal
            full = space_full_refusal(keeper.state, op_name, body)
            if full is not None:
                keeper.note(())
                return full
            low = disk_low_refusal(self.data_dir, op_name, body)
            if low is not None:
                return low
        # who touched a kernel, for an agent's delete (serve/kernel_marks.py): each kernel it
        # writes is marked where it writes it, by its transport, and each kernel it names past
        # the server gate and before its families (_dispatch_in_serve, _dispatch_on_lanes), under
        # the op's family hold once it ran, and here
        from . import kernel_marks
        kernel_marks.keep(request, marks=None, writes=None)     # a request object used again
        try:
            with kernel_marks.watching(self, kernel_marks_as(request), op_name,
                                       getattr(request, "actor", None)) as writes:
                kernel_marks.keep(request, writes=writes)
                code, payload = self._dispatch_bound(op_name, body, request)
        finally:
            kernel_marks.after(self, op_name, getattr(request, "marks", None), request)
        if op_name == "workspace_free" and code == 200 and payload.get("dry_run") is not True:
            # the page reads status right after a free, so the size it shows is measured now
            shared = self.__dict__.get("shared_usage")
            if shared is not None:
                shared.refresh(now=True)
            if keeper is not None:
                keeper.remeasure()
        if keeper is not None:
            touched = _touched(self, op_name, body, payload, request.actor)
            keeper.note(touched)
            if code == 200 and touched:
                _kick_tree_walk(self, op_name, touched)
            if code == 200 and touched and not (self.__dict__.get("_dump_lane_kicked")
                                                and self.__dict__.get("_inline_warm_kicked")):
                _kick_dump_lane(self, op_name, touched, request.actor, request.from_loopback)
        return code, payload

    def _dispatch_bound(self, op_name: str, body: dict,
                        request: DispatchRequest) -> Tuple[int, dict]:
        """The dispatch in its workspace. The request is registered (admit) before its first
        lock and left in the finally, so a status probe can name its wait throughout."""
        srv = self
        if not _in_root(srv):
            from .page_surface import personal_paths_refusal
            refusal = personal_paths_refusal(op_name, body)
            if refusal is not None:
                return refusal
        from .validate import advanced_target_refusal
        refused = advanced_target_refusal(srv, op_name, body)
        if refused is not None:
            return refused
        if request.gpu_job is not None and isinstance(body, dict):
            # A stamped op runs on the person's own GPU (serve/own_gpu.py), so the server's GPU
            # settings never refuse it. Its stream stays open until its result, so it never turns
            # into a pending run, and it never collects an early run, whose GPU work was the
            # server's.
            body = dict(body)
            body.pop("wait_s", None)
            body.pop("early_run_token", None)
        else:
            # a cpu-only server refuses GPU work before anything else reads the request
            refusal = _gpu_ops.cpu_only_refusal(op_name, body)
            if refusal is not None:
                return refusal
        # a run with a wait goes to a background thread; the caller hears its reply within
        # wait_s or a pending id for run_status/run_result. Its reads (a climb's log) answer at once.
        if op_name in _run_pending.WAIT_OPS and isinstance(body, dict) and "wait_s" in body \
                and not _in_serve_process(op_name, body):
            # a 409 its collect of a manual build's proof would answer comes before the pending answer
            unadmitted = proof_unadmitted(srv, op_name, body, request)
            if unadmitted is not None:
                return unadmitted
            return _run_pending.dispatch(self, body, op_name, context=request)
        # refused before anything (the ktime deadline, lane selection) reads a key
        refusal = _unknown_key_refusal(srv, op_name, body)
        if refusal is not None:
            return refusal
        if op_name == "guest_build":
            # a guest body's one check (guest_build.refusal), here, since every transport reaches the op through this
            # dispatch: a refused body takes no slot and forks no worker, so a stream of them cannot keep builds out.
            # The serve names the arch and the headers' fingerprint its worker's memo keys read, and answers a build
            # of the very same content from its memo, with no worker
            from . import guest_build as _guest
            refusal = _guest.refusal(body)
            if refusal is not None:
                return refusal
            # the serve's own arch from its default boundary: a body's arch picks a boundary (boundary_for), so with
            # it the own arch could follow the body and let inline SASS for another arch through
            own = _guest.arch_of(srv._op_config(request.actor, request.from_loopback, None, via_mcp=request.via_mcp))
            arch, refusal = _guest.build_arch(body, own, srv.guest_extra_arches)
            if refusal is not None:
                return refusal
            # always set here, so a body's own _other_arch never picks a lane (guest_build.lane_of)
            body["_arch"], body["_other_arch"] = arch, arch != own
            body["_headers"] = _guest.header_fingerprint()
            kept = _guest.remembered(body)
            if kept is not None:
                return 200, kept
        refusal = _resolve_version_prefixes(srv.data_dir, op_name, body)
        if refusal is not None:
            return refusal
        # Only a request for the kernel's reference builds its twin (serve/ref_blocks_build.py).
        from .ref_blocks_build import write_refusal as _twin_write_refusal
        refusal = _twin_write_refusal(srv.data_dir, srv.workdir, op_name, body)
        if refusal is not None:
            return refusal
        # an agent with its own copy of a target writes the copy (serve/agent_copy.py),
        # refused here before any side effect
        from . import agent_copy as _agent_copy
        ycp = _agent_copy.use_your_copy(srv.workdir, op_name, body, request.actor)
        if ycp is not None:
            return ycp
        # another principal's write ends an agent's sole claim on a target it made
        _agent_copy.disown(srv.workdir, op_name, body, request.actor)
        ktime_deadline = None
        deadline_rec = None
        if op_name == "ktime" and isinstance(body, dict):
            body = dict(body)
            body.pop("_ktime_deadline", None)  # transport-owned, never client-controlled
            # a pending run's budget was set when its caller sent it
            pre, request.ktime_pre = request.ktime_pre, None
            ktime_deadline, deadline_rec, refusal = pre or self.ktime_budget(
                body, placement_wait_s=request_placement_wait(body, request))
            if refusal is not None:
                return refusal
            body["_ktime_deadline"] = ktime_deadline
        # transport keys, popped so no op, memo key or event sees them; echoed in status, so
        # bounded and typed here
        req_id = body.pop("req_id", None) if isinstance(body, dict) else None
        if not (isinstance(req_id, str) and 0 < len(req_id) <= 64):
            req_id = None
        cancel_id = (body.pop("cancel_id", None) if isinstance(body, dict) else None)
        if not (isinstance(cancel_id, str) and 0 < len(cancel_id) <= 64):
            cancel_id = None
        areq = srv.admit(op_name, body, request.actor,
                         accept_ms=request.accept_ms, req_id=req_id, cancel_id=cancel_id)
        areq["activity_id"] = request.activity_id       # the front's id of it, for activity_phases
        if areq.get("cancel_refused"):
            srv.admit_done(areq)
            return 409, {"ok": False, "stage": "cancelled",
                         "code": "cancel_id", "killed": False,
                         "error": "this request's cancel_id was cancelled "
                                  "before the server read it; nothing ran"}
        # A recompile just read obsoletes a build still running for its artifact: stamp
        # before this request queues behind it, so its checkpoints can stop it.  Only a
        # name validation would accept may stamp, and never one a cancel already marked.
        if op_name == "recompile":
            try:
                _nm = phased.stampable_name(body, srv.data_dir)
                if _nm is not None:
                    with srv._pending_lock:
                        if not (areq.get("cancelled_by_id") or areq.get("cancelled_by")):
                            phased.mark_supersede(srv.workdir, _nm)
            except Exception:
                pass
        request.admission = areq
        # the request as read, for a run that waits for its inline-SASS patch and asks again
        again = dict(body) if isinstance(body, dict) else body
        # what agents do, for their person's open page (serve/activity.py)
        act = _activity.started(srv, op_name, again, request)
        answered: Tuple[int, Any] = (500, None)
        try:
            code, payload = _with_refusal_code(*self._dispatch_admitted(op_name, body, request))
            from . import patch_wait
            code, payload = patch_wait.await_patch(
                srv, areq, op_name, again, (code, payload),
                lambda b: _with_refusal_code(
                    *self._dispatch_admitted(op_name, b, request)),
                deadline=ktime_deadline,
                journal=lambda c, p: srv.note_failed_run(
                    op_name, again, p, request.actor, c))
            if (ktime_deadline is not None and time.monotonic() >= ktime_deadline
                    and payload.get("stage") == "busy"):
                code, payload = 504, {
                    "ok": False, "stage": "timeout", "code": "ktime_deadline",
                    "error": "the total ktime budget expired while queued; nothing was dispatched"}
            if deadline_rec is not None and isinstance(payload, dict):
                payload = dict(payload, deadline=deadline_rec)
            if isinstance(payload, dict) and not payload.get("diagnostics") and (
                    op_name == "inline_sass" or payload.get("code") in (
                        "marker_twin_not_runnable", "inline_sass_function_unpatched")):
                from .inline_sass_errors import for_operation
                payload = for_operation(SimpleNamespace(workdir=srv.workdir),
                                        dict(payload, name=payload.get("name") or again.get("name")))
            if op_name == "latency_recompute" and code == 200 and isinstance(payload, dict) \
                    and payload.get("ok") is True:
                # the pane draws a patch's rows with their pipeline answers: the serve models them now
                from . import pipe_ops
                pipe_ops.prime_rows(SimpleNamespace(workdir=srv.workdir, data_dir=srv.data_dir), payload)
            answered = (code, payload)
            return code, payload
        finally:
            # first: an admit_done that raises must not leave the op running on its person's page
            _activity.ended(srv, act, *answered)
            srv.admit_done(areq)

    def _dispatch_admitted(self, op_name: str,
                           body: dict, request: DispatchRequest) -> Tuple[int, dict]:
        """Dispatch with the request already registered."""
        srv = self
        actor = request.actor
        # the hermetic flag may be a predicate: /api/plan is a hermetic read without
        # `source` and a run-the-user's-python save with it
        if not srv.allow_run and not _op_is_hermetic(op_name, body):
            return 403, {
                "ok": False, "stage": "disabled",
                "error": 'Building and execution are disabled on this server; this operation is unavailable.'}
        fn = srv.op_fn(op_name)
        if fn is None:
            return 404, {"ok": False, "stage": "request", "error": f"unknown operation {op_name}"}
        bad_b = srv.boundary_refusal(body) or placement_wait_refusal(body)
        if bad_b is not None:
            return bad_b
        # A checkout that never finished leaves the target half one state, half another:
        # nothing builds, applies or runs on it until checkout_repair.
        # A run a restart handed over after its submit only collects what was sent (request.follow), so no gate on
        # the kernel's state now applies to it, here or under the lane.
        followed = request.follow is not None
        inc = None if followed else _checkout_ops.incomplete_refusal(srv.workdir, op_name, body)
        if inc is not None:
            srv.note_failed_run(op_name, body, inc[1], actor, inc[0])
            return inc
        # While a two-phase recompile's split+verify is outstanding, the persisted artifact
        # still describes the previous build, so ops about it are refused.  Checked here for
        # latency (no queueing behind the very compile it waits on) and again under the lane
        # for correctness.
        gate = None if followed else _phase_gate(srv, op_name, body, actor)
        fast_run_mark = None
        if gate is not None:
            # converted before lane selection, so the run takes its own ``#run`` lane
            # instead of waiting out the collect on the artifact lane
            if _fast_pending_all(srv, op_name, gate):
                conv = _fast_run_convert(srv, op_name, body, gate)
                if conv is not None:
                    body, fast_run_mark = conv
                    gate = None
            # a proof-dependent op on a manual-mode subject runs the auto-verify under the
            # lane instead of being refused here
            if gate is not None \
                    and not (_manual_pending_all(srv, op_name, gate)
                             or _fast_pending_all(srv, op_name, gate)):
                return gate
        # After the phase gate, because in a phased build's window the gate answers for the
        # ops it holds: a fast-mode run has become the pending build's own phase_a run, and a
        # manual-mode subject verifies under the lane before the op checks freshness itself.
        if gate is None and op_name in MEASUREMENT_OPS and not followed:
            from .staleness import refusal as stale_refusal
            cfg = srv._op_config(actor=actor, body=body)
            with _mcp.using(cfg.boundary or _mcp.UNNAMED):
                # The launch plan and cubin can choose a different GPU. The measurement's
                # own resolver checks architecture once that actual selection is known.
                stale = stale_refusal(cfg, op_name, body, architecture=False)
            if stale is not None:
                _retract_fast_mark(srv, fast_run_mark)
                return stale
        # a run with a wait waits its own budget for its lane, unless it names lock_wait
        queued_run = (op_name in _run_pending.WAIT_OPS and request.queued_run)
        wait, wait_err = _lock_wait_for(
            body, request_op_budget(srv, op_name, body, request) if queued_run
            else srv.lock_wait)
        if wait_err is not None:
            _retract_fast_mark(srv, fast_run_mark)
            return wait_err
        lane_seq = request.lane_seq
        if lane_seq is None:
            lane_seq = next(_run_pending.ARRIVAL)
        # a stamped op always runs in its page worker, the one process whose KernelBox is the page
        warm_read = False
        # no copy of body may come between as_read and _in_serve_process: the checked read type
        # (op_reads.py:_CheckedRead) survives neither dict() nor JSON
        body = as_read(op_name, body, lambda: srv._op_config(
            actor, request.from_loopback, body, via_mcp=request.via_mcp))
        if _in_serve_process(op_name, body) and gate is None and request.gpu_job is None:
            warm_read = self._parse_on_warm_lane(op_name, body, request)
            if not warm_read:
                answer = self._dispatch_in_serve(op_name, fn, body, request, wait)
                if answer is not None:
                    return answer
                # the read handed its request back (op_reads.hand_back): a plain request, so
                # the worker answers it on its lanes as before
                body = dict(body)
        # warm_read is passed only when set, so a wrapper of _dispatch_on_lanes written before it still fits
        t_lanes = time.monotonic()
        request.slot_wait_s = None          # a patch wait's retry reuses this request
        answer = self._dispatch_on_lanes(op_name, fn, body, request, wait,
                                         lane_seq, queued_run, gate, fast_run_mark,
                                         **({"warm_read": True} if warm_read else {}))
        if request.signed_person and answer is not None:
            _note_person_queue(srv, request, answer, time.monotonic() - t_lanes)
        if answer is None:
            # The worker's lane or a capacity slot was taken after the check, so the read
            # stays here rather than wait behind that op.
            answer = self._dispatch_in_serve(op_name, fn, body, request, wait)
            if answer is not None:
                return answer
            # it handed its request back too (op_reads.hand_back): the lanes answer it as a plain request. The warm
            # attempt's run has ended, so until the lanes register this one a cancel finds the request waiting.
            if isinstance(request.admission, dict):
                with self._lanes_lock:
                    request.admission["registered"] = False
            request.slot_wait_s = None
            t_lanes = time.monotonic()          # a person's noted wait is this queue's, not the serve read's
            answer = self._dispatch_on_lanes(op_name, fn, dict(body), request, wait,
                                             lane_seq, queued_run, gate, fast_run_mark)
            if request.signed_person and answer is not None:
                _note_person_queue(srv, request, answer, time.monotonic() - t_lanes)
        # a run's .h5 that holds a glimpse gets its full buffers now, off the reply path
        from .h5_fetch import after_op
        after_op(srv.workdir, answer[1])
        return answer

    def _parse_on_warm_lane(self, op_name: str, body: dict, request: DispatchRequest) -> bool:
        """Should this serve read run on its kernel's worker, because here its cold parse of a big
        artifact would stop every other request (artifact_parse.py)? Only when that worker can take
        it at once, so a page's read still never waits for a lane, a capacity slot or a worker spawn:
        else it runs here, as a small artifact's read does, and opening a kernel starts no worker.
        A worker keeps a build it parked, which a read's hard timeout would kill along with it. A
        marks read that asks a prewarm stays here too, since a lane's worker starts no helper
        (workflow.py:prewarm_workers). A lane with a queue is as busy as a held one, because a
        pending run's reservation (run_pending._reserve_lanes) goes first. The answer can go stale
        before the lanes are taken, so _dispatch_on_lanes takes them without waiting for a
        ``warm_read`` and hands the read back to the serve when one was taken meanwhile."""
        # a person may take the slots kept for people too (KSCOPE_PERSON_OPS), so their read waits on
        # neither those nor a cold parse while agents hold every shared slot
        limit = _shared_ops(self) + (getattr(self, "person_ops", 0) if request.person_slots else 0)
        if (op_name not in _PARSES_ARTIFACT_OPS or not body.get("name") or body.get("prewarm")
                or self._active_ops.in_use() >= limit):
            return False
        name, bad = _req_name(body)
        if bad is not None:
            return False
        from .. import versions
        try:
            path = versions.artifact_path(self.data_dir, name)
        except OSError:
            return False
        if not artifact_parse.parses_big(path):
            return False
        primary, keys = self._request_lanes(op_name, body, request)
        with self._lanes_lock:
            lanes = [self.lane_get(key) for key in keys]
            worker = (self.lane_get(primary) or {}).get("worker")
            if worker is None or not worker["proc"].is_alive() or any(
                    lane is not None and (lane.get("busy") is not None or lane["lock"].locked()
                                          or lane.get("queue") or lane.get("spawning")
                                          or lane.get("retiring"))
                    for lane in lanes):
                return False
        return not self._has_pending_marker(self.lane_get(primary))

    def _dispatch_in_serve(self, op_name: str, fn, body: dict,
                           request: DispatchRequest, wait: float) -> Optional[Tuple[int, dict]]:
        """An op that runs in this process under the shared server gate, with no lane. None when
        a checked read handed its request back (op_reads.hand_back): nothing was answered or
        journaled, and the request is no longer in the serve."""
        srv = self
        areq = request.admission
        t_queue = time.monotonic()
        t_recv = request.received_at or t_queue
        t_start = request.first_byte_at or t_recv
        # the project listing during the boot warm-up: "loading" for a client that asked,
        # decided before the server gate so the wait never holds it
        loading = op_name == "projects" and srv.subjects.catalog_answer_loading(
            body.get("loading_ok") is True)
        gated = op_name not in _REMOTE_ONLY_OPS
        if gated and not srv.op_lock.acquire_read(timeout=wait):
            return 409, dict(_GATE_BUSY)
        # the second phase-B check: a gated read may have queued behind a restore while a
        # recompile published its pending build
        gate = _phase_gate(srv, op_name, body, request.actor) if gated and request.follow is None else None
        if gate is not None:
            srv.op_lock.release_read()
            return gate
        if isinstance(areq, dict):
            # One hold of _pending_lock: a blocking cancel (cancel.py _cancel_blocking) either
            # marked this request while it waited for the gate, and it never runs, as on a lane,
            # or finds it in the serve, where no worker and no checkpoint stops it
            # (op_table._unstoppable).
            with srv._pending_lock:
                cancelled = bool(areq.get("cancelled_by"))
                if not cancelled:
                    areq["in_serve"] = True
            if cancelled:
                if gated:
                    srv.op_lock.release_read()
                return 409, {"ok": False, "stage": "cancelled", "killed": False,
                             "error": f"{op_name} was cancelled by the user before it ran; "
                                      "nothing ran"}
        if not srv.admit_start(areq):
            if gated:
                srv.op_lock.release_read()
            return 409, dict(_CANCELLED_BY_ID)
        if loading:
            if gated:
                srv.op_lock.release_read()
            return 200, srv.subjects.catalog_loading_payload("lineinfo-split/projects@1")
        t_run = time.monotonic()
        journaled = False
        handed = False
        try:
            # what a memo hit holds to is checked once per op, not once per hit (request_memo)
            from .. import request_memo
            icfg = srv._op_config(request.actor, request.from_loopback, body, via_mcp=request.via_mcp)
            icfg.op_lane_kernels = _lane_kernels([])         # it holds no lane
            from .kernel_delete import serving
            from . import kernel_marks
            # the kernels it names, marked past the server gate, so a request held there says so
            # at once, and before it waits for their families, so a delete already waiting sees
            # the marks (serve/kernel_marks.py)
            kernel_marks.keep(request, marks=kernel_marks.before(srv, op_name, body, request))
            # the op's family leases remain continuous through its tail, as on a lane, and the
            # failed-run journal written under the same holds; a delete stops the kernel's runs and
            # forgets this serve's records of it
            with request_memo.scope(), serving(srv), contextlib.ExitStack() as held:
                code,payload = _held_run(held,fn,icfg,body,deadline=t_queue + wait)
                handed = handed_back(payload)
                if not handed:
                    srv.note_failed_run(op_name, body, payload, request.actor, code)
                    journaled = True
                kernel_marks.after(srv, op_name, getattr(request, "marks", None), request,
                                   getattr(icfg, "op_held_kernels", None) or ())
        except Exception as e:
            from .op_worker import failed
            code, payload = failed(e)
        finally:
            if gated:
                srv.op_lock.release_read()
        if handed:
            if isinstance(areq, dict):
                with srv._pending_lock:
                    areq["in_serve"] = False
            return None
        if _serve_read(op_name):
            # A worker op's read keeps the host timings its lane form answered with (the
            # stage bar, buildprofile's server_ms). The gate wait is its queue, and with no
            # worker its own run shows as other_ms.
            _attach_host_timings(payload, t_start=t_start, blocks={
                "accept": (t_start, request.accept_ms),
                "admit": (t_recv, int(max(0.0, t_queue - t_recv) * 1000)),
                "queue": (t_queue, int(max(0.0, t_run - t_queue) * 1000))})
        rec = {"op": op_name, "name": body.get("name") or "",
               "ok": bool(payload.get("ok")), "stage": payload.get("stage")}
        tb = payload.pop("_trace", None)          # to the op log only, as on a lane
        if tb:
            rec["trace"] = tb
        srv.log_op(rec, payload, code)
        if not journaled:
            srv.note_failed_run(op_name, body, payload, request.actor, code)
        return code, payload

    def _dispatch_on_lanes(self, op_name: str, fn, body: dict, request: DispatchRequest,
                           wait: float, lane_seq: int, queued_run: bool, gate,
                           fast_run_mark, warm_read: bool = False) -> Optional[Tuple[int, dict]]:
        """An op on its lanes' warm worker: the run, the server gate, the lanes in arrival
        order, a capacity slot, the gates again, the job, then the recording tail. A
        ``warm_read`` (_parse_on_warm_lane) waits for no lane or slot, and gets None back when
        one was taken, so it reads in the serve instead."""
        srv = self

        def _or_serve(answer):
            return None if warm_read and answer[1].get("stage") == "busy" else answer
        areq = request.admission
        actor, from_loopback = request.actor, request.from_loopback
        # Host timing starts at the queue: the worker's own total_ms cannot see the queue,
        # the pipe or the tail.  The request wall starts at the first request byte, not at
        # the connection's accept (a browser preconnects and idles for seconds).
        t_queue = time.monotonic()
        if op_name == "ktime" and body.get("_ktime_deadline") is not None:
            wait = min(wait, max(0.0, body["_ktime_deadline"] - t_queue))
        t_recv = request.received_at or t_queue
        t_start = request.first_byte_at or t_recv
        host_blocks = {"accept": (t_start, request.accept_ms),
                       "admit": (t_recv, int(max(0.0, t_queue - t_recv)
                                             * 1000))}
        # The run exists before the first wait: `queued` on no lane, `admitted` with the
        # first lane it takes, and every later lane joins it, so a lane this request holds
        # is always busy with it and a cancel decides about this request from here on.
        primary_key, all_keys = self._request_lanes(op_name, body, request)
        lane = srv.lane_by_key(primary_key)
        nm0 = (body.get("name") if isinstance(body, dict)
               and isinstance(body.get("name"), str) else None)
        run = srv._run_register([], op_name, nm0 or lane["key"], actor,
                                lane, admit=areq, state="queued", keys=all_keys)
        run.page_job = request.gpu_job
        # the worker marks what the op writes in its own process by the request's transport
        # (serve/kernel_marks.py:watching)
        run.mark_as = kernel_marks_as(request)
        # the kernel its personal front let it through as a build of, which a collect of that build's proof needs
        # (recompile_phased.proof_refusal), its own and one this op makes first (_auto_verify_manual)
        run.admitted_build = request.admitted_build
        # a person's own op moves its lane's person clock, by which the reap orders what it retires; an agent's
        # never does (lanes.py:_free_lane)
        run.person = request.person_op
        # what a build's preempt may cancel: a run of the code it replaces, not of a saved state
        run.working_copy = op_name == "sassrun" and not (
            isinstance(body, dict) and body.get("version_id"))
        held: list = []

        def _hold(ln):
            """Take ``ln`` into the run; False (and ``ln`` let go) when a cancel decided
            first."""
            st, _ = srv._run_step(run, "hold", lane=ln)
            if st != "admitted":
                ln["lock"].release()
                return False
            held.append(ln)
            return True

        def _early(code_, payload_):
            """An answer before the op's job is a decide move too, so a cancel that won
            first is what it answers instead."""
            outcome = str((payload_ or {}).get("stage") or code_)
            srv._hook("run.early", run=run, outcome=outcome)
            st, _ = srv._run_step(run, "decide", outcome=outcome)
            if st in ("cancelled", "cancelling"):
                return 409, srv._run_cancelled_payload(op_name, run)
            if st == "finishing":
                srv._hook("run.decided", run=run, outcome=outcome)
            return code_, payload_

        def _cancelled_now():
            return srv._run_state(run) == "cancelled"

        # An import that discovers its kernel inside the worker takes that kernel's family and
        # build lock before writing it. Other kernels keep using the read gate.
        acquire_gate = srv.op_lock.acquire_read
        release_gate = srv.op_lock.release_read
        # Taken in slices, so a cancel of the waiting run is seen.
        srv.admit_stage(areq, "waiting for the server gate (the idle loop's picker warm-up)")
        gate_deadline = time.monotonic() + wait
        got_gate = False
        while not _cancelled_now():
            left = gate_deadline - time.monotonic()
            if acquire_gate(timeout=max(0.0, min(0.25, left))):
                got_gate = True
                break
            if left <= 0:
                break
        if not got_gate:
            _retract_fast_mark(srv, fast_run_mark)
            answer = _early(409, dict(_GATE_BUSY))
            srv._run_end(run)
            return answer
        # the keys again under the gate, where a restore cannot move the project document
        primary_key, all_keys = self._request_lanes(op_name, body, request)
        # A phase-A run may have moved onto its side lane since submission. Its
        # tentative artifact ticket must not hold builds behind that GPU run.
        _run_pending.release_lane_tickets(srv, request, keep=all_keys)
        if list(all_keys) != run.keys:
            new_lane = srv.lane_by_key(primary_key)
            with srv._lanes_lock:
                run.keys, run.job_lane = list(all_keys), new_lane
                run["lane"] = primary_key
                if nm0 is None:
                    run["name"] = primary_key
        # Lanes a request takes whichever of it gets first. Opening the SASS editor: a plain dump takes the shared dump
        # lane or its artifact's lane, so one slow dump never queues another kernel's open (a gated dump keeps
        # the artifact lane, where its refusal is decided). A guest build takes either of its two slots, or @guest1
        # alone for inline SASS, or an arch lane for another arch's (guest_build.lane_of, arch_lanes), and waits only
        # GUEST_WAIT_S for one, since a visitor would rather try again than watch a queue.
        either_lanes = None
        if (op_name == "sass_textedit" and gate is None
                and _textedit.shared_dump_body(body) and len(all_keys) == 1):
            either_lanes = [srv.lane_by_key(_LANE_SASSDUMP), srv.lane_by_key(primary_key)]
        elif op_name == "guest_build":
            if primary_key in GUEST_ARCH_LANES:
                from .guest_build import arch_lanes
                either_lanes = arch_lanes(srv, body["_arch"])
            else:
                either_lanes = [srv.lane_by_key(k) for k in GUEST_SLOTS[GUEST_SLOTS.index(primary_key):]]
            wait = min(wait, GUEST_WAIT_S)
        shared_dump = False
        lane = srv.lane_by_key(primary_key)
        srv.admit_stage(areq, srv.ADMIT_READ, lane=primary_key)
        ordered = ([] if either_lanes is not None
                   else [srv.lane_by_key(k) for k in sorted(set(all_keys), key=lane_order)])
        # a signed person's request on one lane goes before that lane's other waiters. A run's #run slot
        # beside its write lane does not count: the run waits for it first, holding no lane (lanes.lane_order)
        lane_seq = _run_pending.dispatch_seq(
            request, lane_seq, len(ordered) - (len(ordered) > 1 and any(
                ln["key"].endswith(_RUN_LANE_SUFFIX) for ln in ordered)))
        sem_acquired = False
        family_holds = contextlib.ExitStack()
        request_cfg = None
        code = payload = None
        try:
            # A fresh recompile outranks the previous build's background split+verify and the
            # kernel's GPU run, which measure code the user just replaced: `preempt` (a transport
            # key) cancels what it saw instead of queueing behind it, so the new build's panes
            # never wait out a run that is queued at Modal. The run's batch is cancelled with it.
            preempt = (bool(body.pop("preempt", False)) if isinstance(body, dict) else False)
            if preempt and op_name in ("recompile", "project_build"):
                srv._hook("dispatch.preempt", run=run, lane=lane)
                _preempt_replaced(srv, run, lane, op_name, request.actor)

            # Admit the family before taking lanes, so deletion never waits on a lane
            # whose request is itself waiting for deletion's family lease. A shared wait
            # spends the same queue budget as the gate and the lanes. Until it starts, a
            # delete may cancel this request, found by the kernels it holds
            # (kernel_delete._take_families).
            from .op_worker import enter_op
            from . import kernel_marks
            # the kernels it names, marked past the server gate and before their families
            # (serve/kernel_marks.py), as in the serve's own ops
            kernel_marks.keep(request, marks=kernel_marks.before(srv, op_name, body, request))
            request_cfg = srv._op_config(actor, from_loopback, body)
            refused = enter_op(family_holds, fn, request_cfg, body,
                               wait_s=max(0.0, gate_deadline - time.monotonic()),
                               sent=request.resume is not None or request.follow is not None)
            if refused is not None:
                return _early(*refused)
            with srv._lanes_lock:
                run.family_kernels = request_cfg.op_held_kernels
            if _cancelled_now():
                return _early(409, srv._run_cancelled_payload(op_name, run))

            blocked = None
            if either_lanes is not None:
                got = _acquire_first_lane(srv, either_lanes, wait, t_queue, areq, stop=_cancelled_now)
                if got is None:
                    # the kernel's own lane names the wait when busy: its op is what
                    # /api/cancel {"name"} stops
                    blocked = (either_lanes[-1]
                               if srv._lane_view(either_lanes[-1])["busy"]
                               else either_lanes[0])
                else:
                    lane, primary_key = got, got["key"]
                    shared_dump = got["key"] == _LANE_SASSDUMP
                    if _hold(got):
                        # a read-only dump whose client aborted (a prefetch given up on) is
                        # only a queue for the next one: drop it before it runs
                        if request.client_gone is not None and request.client_gone():
                            _retract_fast_mark(srv, fast_run_mark)
                            return _early(499, {
                                "ok": False, "stage": "cancelled",
                                "op": "dump", "client_gone": True,
                                "error": "the client closed the request before its dump ran"})
                        srv.admit_stage(areq, srv.ADMIT_READ, lane=primary_key)
            for ln in ordered:
                # Every subject lane in one global order.  The wait is re-named each slice:
                # a lane can be busy with a running op or held by a finishing op's tail, and
                # a stale description becomes the client's cancel link.
                def _name_wait(ln=ln):
                    # `lane` stays the primary: admit would adopt another subject's key as
                    # this row's name
                    view = srv._lane_view(ln)
                    srv.admit_stage(areq, _lane_wait_stage(view), blocked_by=_lane_holder(view))
                    srv._run_set_stage(run, _lane_wait_stage(view))
                if not _take_lane(srv, ln, lane_seq, t_queue + (0.0 if warm_read else wait),
                                  _cancelled_now, _name_wait):
                    blocked = ln
                    break
                if not _hold(ln):
                    break                      # cancelled first
                srv._run_set_stage(run, None)
                srv.admit_stage(areq, srv.ADMIT_READ, lane=primary_key)
            if blocked is not None or _cancelled_now():
                # the answer is decided first and the run ends before its lanes are let go:
                # a lane is never free with this run's record on it
                if blocked is None:
                    answer = _early(409, {"ok": False, "stage": "cancelled"})
                elif op_name == "guest_build":
                    from .guest_build import GUEST_BUSY
                    answer = _early(503, dict(GUEST_BUSY))
                else:
                    answer = _or_serve(_early(409, self._lane_busy_payload(blocked, queued_run,
                                                                           wait, actor)))
                srv._run_end(run)
                for ln in held:
                    ln["lock"].release()
                held = []
                _retract_fast_mark(srv, fast_run_mark)
                return answer
            # A trace of a kernel this serve does not know is refused here: under its lanes, so a build
            # queued ahead of it there has landed, and before a capacity slot and a worker spawn, which
            # on a loaded box took minutes to give the same answer.
            unknown = _unknown_subject_refusal(op_name, body, request_cfg)
            if unknown is not None:
                _retract_fast_mark(srv, fast_run_mark)
                return _record_early_refusal(srv, op_name, body, *_early(*unknown), actor,
                                             t_start=t_start, host_blocks=dict(host_blocks,
                                             queue=(t_queue, _ms(t_queue))))
            lane_kernels = _lane_kernels(held)
            remaining = max(0.0, wait - (time.monotonic() - t_queue))
            # the CPUs it keeps busy, which the serve's fork gate counts while it holds its slot
            from . import fair_forks as _fair_forks
            demand = _fair_forks.op_demand(op_name, body)
            # a signed person takes a slot kept for people and goes before agents' waiters
            person = request.person_slots
            if not srv._active_ops.acquire(blocking=False, demand=demand, person=person):
                if warm_read:                   # the serve answers it itself (_or_serve): no refusal
                    return _or_serve(_early(409, {"ok": False, "stage": "busy"}))
                cap_stage = "queued for capacity — the server runs at most " + _capacity_words(srv, person)
                srv._run_set_stage(run, cap_stage)
                srv.admit_stage(areq, cap_stage)
                t_cap = time.monotonic()
                from .principal import fair_key_of
                fkey, fweight = fair_key_of(actor, request.client_addr)
                got_slot = srv._run_wait_capacity(run, remaining, key=fkey, weight=fweight,
                                                  background=request.gpu_priority is not None,
                                                  demand=demand, person=person)
                if got_slot:
                    # the part of the queue spent waiting for a slot rather than for the lane
                    host_blocks["capacity"] = (t_cap, _ms(t_cap))
                else:
                    _retract_fast_mark(srv, fast_run_mark)
                    return _early(409, _capacity_busy(srv, person))
                srv._run_set_stage(run, None)
            sem_acquired = True
            t_slot = time.monotonic()
            request.slot_wait_s = t_slot - t_queue          # its whole queue (person_wait_status)
            srv.admit_started(areq)
            # The idle-worker sweep is not on this path: here it cost 7.16 s of queue_ms on
            # a 1.67 s build.  _ensure_worker still reaps when it spawns.
            host_blocks["queue"] = (t_queue, _ms(t_queue))
            # again under the lane: one that queued behind a checkout whose rollback failed
            # must not touch the half-changed copy
            inc = None if request.follow is not None else _checkout_ops.incomplete_refusal(srv.workdir, op_name, body)
            if inc is not None:
                return _early(*inc)
            gate = None if request.follow is not None else _phase_gate(srv, op_name, body, actor)
            if gate is not None:
                # Lazy proof-before-first-use: in manual mode nothing runs the verification,
                # so a dependent op triggers it now; any doubt keeps the refusal.
                if _fast_pending_all(srv, op_name, gate):
                    conv = _fast_run_convert(srv, op_name, body, gate)
                    if conv is not None:
                        body, fast_run_mark = conv
                        gate = None
                if gate is not None:
                    verifying = ("verifying the previous build first (deferred proof)")
                    srv.admit_stage(areq, verifying)
                    srv._run_set_stage(run, verifying)
                    gate = _auto_verify_manual(srv, op_name, body, gate, held,
                                               actor, from_loopback,
                                               lambda: _phase_gate(srv, op_name, body, actor),
                                               gpu_priority=request.gpu_priority, run=run,
                                               placement_person=request.placement_person,
                                               via_mcp=request.via_mcp)
                    srv._run_set_stage(run, None)
                    if gate is not None or _cancelled_now():
                        answer = _early(*(gate or (409, {"ok": False, "stage": "cancelled"})))
                        if srv._run_state(run) == "cancelled":
                            _retract_fast_mark(srv, fast_run_mark)
                        return answer
            t0 = time.monotonic()
            # The node this actor stands on, read under the lane before the op can move an
            # alias: it is the new node's parent edge.  A SASS dump, check or dry run never
            # creates a version, so it skips the read.
            readonly_edit = (op_name == "sass_textedit" and _textedit.readonly_intent(body))
            if op_name in exptree.TREE_OPS and not readonly_edit:
                srv.admit_stage(areq, "reading this artifact's history")
            tree_base = (None if readonly_edit else
                         exptree.pre_op_base(srv.data_dir, op_name, body,
                                             actor=actor))
            undo_cfg = SimpleNamespace(workdir=srv.workdir, data_dir=srv.data_dir)
            undo_pre = _undo_list.pre_state(undo_cfg, op_name, body, actor)
            srv.admit_stage(areq, "running", lane=lane["key"])
            t_disp = time.monotonic()
            host_blocks["history"] = (t0, int((t_disp - t0) * 1000))
            # a pending run's submit leaves its GPU wait to its follow job, under the run id drawn here
            split_id = None
            if op_name == "sassrun" and queued_run and request.resume is None and request.follow is None:
                from .run.records import new_run_id
                split_id = new_run_id()
            try:
                if request.follow is not None:
                    # a run a restart handed over after its submit: straight to its follow job
                    code, payload = 200, {"ok": True, "stage": run_follow.SUBMITTED,
                                          run_follow.FOLLOW_KEY: request.follow}
                else:
                    code, payload = srv._run_op(
                        op_name, fn, body, lane, actor=actor, from_loopback=from_loopback, admit=areq,
                        gpu_priority=request.gpu_priority, run=run, lane_kernels=lane_kernels,
                        resume=request.resume, placement_person=request.placement_person,
                        follow_split=split_id, via_mcp=request.via_mcp)
                if run_follow.is_submitted(payload):
                    split_id = None                 # the follow job, or abandon below, removes its snapshot
                    # The batch is out: the write lane and the capacity slot go, so the kernel's other ops
                    # run while it waits for a GPU, and the run keeps its #run slot, its families and its
                    # place in the drain until its follow job, here, has filed the result.
                    desc = payload[run_follow.FOLLOW_KEY]
                    try:
                        if areq is not None:
                            with srv._pending_lock:       # what a restart hands over (run_pending._resume_of)
                                areq["follow"] = {k: desc[k] for k in ("path", "sha256", "record_sha256", "run_id",
                                                                       "sid")}
                        with srv._lanes_lock:
                            run.final = False               # a cancel stops it again
                            # until the follow job's own decide, after which a cancel is too late (cancel.py)
                            run.submitted = False
                            srv._run_move(run, "job_end")
                            late, run.late_cancel = run.late_cancel, None
                            if late is not None:
                                # a cancel that came while the submit's answer stood: the follow job begins stopped
                                srv._run_move(run, "cancel", **late)
                            begun = run_follow.begin(srv, run, desc)
                            # a run the shutdown stopped, or one a restart handed over, has no worker to take it
                            # from. Under the lock begin() took: a shutdown that begins after it finds the batch both
                            # taken from the worker's journal and in the serve's follow list, so it hands the batch
                            # over or cancels it once, and never retires the worker between the two
                            taken = (not begun or request.follow is not None
                                     or run_follow.taken_from_worker(srv, desc))
                        retire, run.retire_worker = run.retire_worker, None
                        if retire is not None:
                            srv._discard_worker_of(*retire, kill=False, reason="KERNELSCOPE_OP_FRESH")
                        for ln in [ln for ln in held if not ln["key"].endswith(_RUN_LANE_SUFFIX)]:
                            srv._run_detach(run, ln)
                            held.remove(ln)
                            ln["lock"].release()
                        if sem_acquired:
                            srv._active_ops.release(demand, person=person)
                            sem_acquired = False
                    except BaseException:
                        # nothing follows the batch: it must not keep a GPU busy for nobody, nor its snapshot stay
                        run_follow.abandon(srv, desc, srv.workdir)
                        raise
                    if taken:
                        from .principal import fair_key_of
                        fkey, fweight = fair_key_of(actor, request.client_addr)
                        # the slot it takes back to judge and file its result, as it held one to submit it
                        slot = {"key": fkey, "weight": fweight, "background": request.gpu_priority is not None,
                                "demand": demand, "person": person}
                        def finish(fn, finish_body, job_run):
                            # the follow job's finish, in the write lane's worker as any op of the kernel runs
                            return srv._run_op(op_name, fn, finish_body, lane, actor=actor,
                                               from_loopback=from_loopback, admit=areq,
                                               gpu_priority=request.gpu_priority, run=job_run,
                                               lane_kernels=lane_kernels,
                                               placement_person=request.placement_person,
                                               via_mcp=request.via_mcp)
                        code, payload = run_follow.follow(srv, op_name, body, desc, run, lane, areq,
                                                          request_cfg, begun, slot=slot,
                                                          resumed=request.follow is not None, finish=finish)
                    else:
                        run_follow.abandon(srv, desc, srv.workdir)
                        code, payload = 200, run_follow.not_taken(body.get("name"))
            except Exception as e:
                code, payload = _failure(e, request)
            finally:
                if split_id is not None:
                    # a submit that may have written its snapshot and never answered one (its worker died, a cancel
                    # won first, the op raised)
                    run_snapshots.drop(srv.workdir, split_id)
                # before the history tail, and only once a cancel's cleanup is over
                srv._run_end(run)
            host_blocks["worker"] = (t_disp, _ms(t_disp))
            if isinstance(payload, dict) and op_name not in _UPGRADE_OPS:
                # what a person's serve counts as busy (worker_pool.parked_builds), booked to the worker that ran the
                # op: the lane's worker, as a build's dispatch still holds its lane, or none when _run_op retired that
                # worker, and its builds with it. A collect's answer was noted as its worker gave it (op_runner._run_op)
                srv.note_phase_b(lane.get("worker"), body, payload, False)
            if op_name in _UPGRADE_OPS and isinstance(payload, dict):
                # a page holding build_watch for this build returns now
                build_watch.end(payload.get("name") or body.get("name"), body.get("upgrade_token"),
                                str(payload.get("stage") or ""))
            if fast_run_mark and isinstance(payload, dict) and payload.get("ok"):
                # the collect voids it if the proof fails
                payload["pending_verify"] = dict(
                    fast_run_mark, note="ran the outstanding build before its identity "
                         "proof landed — a failed proof voids this result")
            # the traceback goes to the server-side op log only
            tb = payload.pop("_trace", None)
            raw_name = body.get("name", "")
            rec = {"op": op_name, "name": payload.get("name") or
                   _sanitize_name(raw_name if isinstance(raw_name, str)
                                  else repr(raw_name)),
                   "ok": bool(payload.get("ok")), "stage": payload.get("stage"),
                   "elapsed_ms": payload.get("elapsed_ms", _ms(t0))}
            # what the op used, the slot first: its wait for one, and how long it held it, which
            # the end of the recording tail sets again below (only a value changes there, so a
            # status read of the log meanwhile never sees the record change size)
            usage = rec["usage"] = dict(run.usage, slot_wait_ms=host_blocks.get("capacity", (0, 0))[1],
                                        slot_hold_ms=_ms(t_slot))
            # the GPU holds' clock times and queue waits serve the front's activity log alone, below
            gpu_marks = {k: usage.pop(k) for k in ("gpu_t0", "gpu_t1", "gpu_queue_s") if k in usage}
            if tb:
                rec["trace"] = tb
            srv.log_op(rec, payload, code)
            # The experiment record, before the response, fail closed: the store is the
            # system of record, so a history write that cannot land turns the reply into an
            # error.  The lane is still held and `busy` is clear here, so name the wait.
            t_tail = time.monotonic()
            srv.admit_stage(areq, "recording the result", lane=lane["key"])
            code, payload = _record_tail(srv, op_name, body, code, payload, rec, actor,
                                         tree_base=tree_base, undo_cfg=undo_cfg,
                                         undo_pre=undo_pre)
            if op_name not in _NO_LEDGER_OPS and _in_root(srv):
                # the idle capture warms the root workspace's picker; a person's op leaves it be
                srv._idle_hint = time.monotonic()
            host_blocks["exptree"] = (t_tail, _ms(t_tail))
            usage["slot_hold_ms"] = _ms(t_slot)
            if request.activity_id is not None:
                # what the personal front's activity log takes of this op (activity_log.py), by its id
                from .activity_log import FACTS, outcome_of
                FACTS.put(request.activity_id, start=t_slot, end=time.monotonic(), usage={**usage, **gpu_marks},
                          outcome=outcome_of(code, payload))
            _attach_host_timings(payload, t_start=t_start, blocks=host_blocks)
            # One durable stage-ledger row per op (the op log dies with the process).  A
            # phase-A sassrun has no version yet: its row would be filed under the previous
            # build.  The row's own append is the one block it cannot contain.
            if not payload.get("phase_a"):
                t_ledger = time.monotonic()
                rec["handler_ms"] = int((t_ledger - t_start) * 1000)
                _record_op_stages(srv.workdir, op_name, rec, payload)
                host_blocks["ledger"] = (t_ledger, _ms(t_ledger))
                _attach_host_timings(payload, t_start=t_start, blocks=host_blocks)
        except Exception as e:
            # an answer like any other: a move, so a cancel that won first is what it says
            if run is None:
                raise
            code, payload = _failure(e, request)
            # with the answer, so the row carries its code and error (LiveServer.log_op_failure)
            srv.log_op({"op": op_name, "name": "", "ok": False,
                        "stage": payload["stage"], "trace": payload.pop("_trace", None)}, payload, code)
            return _early(code, payload)
        finally:
            srv._run_end(run)                # a second end is a no-op
            if sem_acquired:
                srv._active_ops.release(demand, person=person)
            # who touched what it holds, before a delete waiting for the families can take them
            from . import kernel_marks
            kernel_marks.after(srv, op_name, getattr(request, "marks", None), request,
                               getattr(request_cfg, "op_held_kernels", None) or ())
            family_holds.close()
            for ln in reversed(held):
                ln["lock"].release()
            release_gate()
        if (shared_dump and not request.prefetch
                and isinstance(payload, dict)
                and payload.get("ok") is True and payload.get("op") == "dump"):
            # the editor opened on the shared lane: warm the artifact's own lane for the
            # check and apply it sends next (not for a prefetch: nobody is editing yet)
            srv.kick_edit_warm(body.get("name"), actor=actor, from_loopback=from_loopback,
                               person=request.person_op)
        return code, payload

    def _request_lanes(self, op_name: str, body, request: DispatchRequest) -> Tuple[str, List[str]]:
        """The affinity lane and every lane the request holds: a stamped op's worker lane is its
        kernel's ``#page`` lane, beside the lanes its kind holds (lanes.py:_with_page_lane)."""
        primary, keys = _lane_keys_for_request(op_name, body, self.data_dir, self.workdir,
                                               request.actor)
        if request.gpu_job is not None:
            return _with_page_lane(primary, keys)
        return primary, keys

    def _lane_busy_payload(self, blocked: dict, queued_run: bool, wait: float, actor=None) -> dict:
        """The busy refusal of a request (by ``actor``) that waited its whole ``wait`` for ``blocked``."""
        view = self._lane_view(blocked)
        busy = view["busy"] or {}
        t0b = busy.get("t0")
        subject = busy.get("name") or blocked["key"]
        # While a run waits on its kernel's #run slot, a plain name's cancel reaches either it or the op on the
        # kernel's write lane (cancel.py), so both are named by their lane's key.
        target = subject
        run_ln = self.lane_get(blocked["key"] if blocked["key"].endswith(_RUN_LANE_SUFFIX)
                               else blocked["key"] + _RUN_LANE_SUFFIX)
        if run_ln is not None and run_ln.get("busy") is not None:
            target = blocked["key"]
        out = {
            "ok": False, "stage": "busy", "busy_op": busy.get("op"), "busy_name": subject,
            "busy_lane": blocked["key"], "busy_elapsed_ms": _ms(t0b) if t0b else None,
            # both transports' words (an MCP agent was told to POST, which it cannot)
            "cancellable": True, "error": f"{subject} is busy with "
                     f"{busy.get('op') or 'an operation'} — retry in a moment, or cancel "
                     f'{{"name": "{target}"}} (POST /api/cancel) to interrupt it (other kernels are not blocked)'}
        if view.get("state"):
            out["busy_state"] = view["state"]
        if queued_run:
            # it waited its whole budget: plain words, no endpoint for a caller with none
            out["error"] = _run_pending.QUEUED_BUSY.format(
                subject=subject, op=busy.get("op") or "an operation", wait=wait)
            out["hint"] = _run_pending.QUEUED_BUSY_HINT
        # a kernel's #run slot is held by its one pending run: name it, and how to collect or stop it, to the
        # principal whose run it is; another hears only that a run waits there (run_result answers its owner alone)
        pid = (_run_pending.pending_run_of(getattr(blocked.get("busy"), "admit", None))
               if blocked["key"].endswith(_RUN_LANE_SUFFIX) else None)
        if pid is not None and busy.get("actor") == actor:
            out["busy_run_id"] = pid
            out["error"] += "; " + _run_pending.PENDING_RUN_BUSY.format(id=pid, name=blocked["key"])
        elif pid is not None:
            out["error"] += "; " + _run_pending.PENDING_RUN_BUSY_OTHER
        return out
