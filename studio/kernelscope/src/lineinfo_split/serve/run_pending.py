"""Runs with ``wait_s``: dispatched once through the server in a forked request
context. A reply within the wait comes back directly and is not recorded; a
pending reply keeps its first public id, and later batch ids resolve to the same
actor-owned run. One writer records each run before its id is handed out
(schema and restart policy: run_jobs).
"""
from __future__ import annotations

import contextlib

import contextvars
import copy
import itertools
import logging
import re
import secrets
import threading
from rsi_core import forksafe
import time
from collections import OrderedDict
from typing import Optional, Tuple

from .. import saved_endpoint
from . import run_jobs

log = logging.getLogger("kscope.run_pending")

# The default wait answers inside an MCP client's tool timeout (Claude Code:
# ~60 s unless MCP_TOOL_TIMEOUT); a 120 s wait died there as "timed out".
WAIT_DEFAULT_S = 45.0
WAIT_MAX_S = 900.0
# a longer wait may outlast the client's ~60 s tool timeout: the reply says so
WAIT_CLIENT_SAFE_S = 50.0
# ``{rel}`` is "is past" from 60 s on, else "is close to"
WAIT_NOTE = ("wait_s {w:g} {rel} most MCP clients' tool timeout (about 60 s): a "
             "reply later than that is lost, though the run goes on. If a call "
             "times out, runs {{name}} or run_status {{id}} finds the run.")
WAIT_CLIENT_TIMEOUT_S = 60.0


def wait_note(wait: float) -> Optional[str]:
    """The note a ``wait_s`` over WAIT_CLIENT_SAFE_S gets, else None."""
    if wait <= WAIT_CLIENT_SAFE_S:
        return None
    rel = "is past" if wait >= WAIT_CLIENT_TIMEOUT_S else "is close to"
    return WAIT_NOTE.format(w=wait, rel=rel)
# registry bounds: entries, oldest age, and readability after first collection
MAX_ENTRIES = 256
# The runs one person may have waiting at once on a serve several people share (Registry.admit), so one
# person cannot fill the registry and leave everyone else's run refused. An agent counts for the
# person its token names as owner.
MAX_PER_PERSON = 64
MAX_AGE_S = 24 * 3600.0
COLLECTED_KEEP_S = 3600.0
HISTORY_SHOWN = 8

RUN_ID_KEYS = frozenset({"id"})
# run_result and run_status may wait for the run to finish (wait_s, _wait), and run_status
# also takes a kernel name, which lists the caller's runs of it
RUN_RESULT_KEYS = RUN_ID_KEYS | {"wait_s"}
RUN_STATUS_KEYS = RUN_RESULT_KEYS | {"name"}
UNKNOWN_ID = "unknown id {id!r} (the server restarted?)"
UNKNOWN_HINT = ("runs {name} lists the stored runs: a run that finished is "
                "recorded there even when its id is gone")
BUSY_WORDS = "the GPU is busy or starting; your request is queued (id {id})"

# A read that waits (run_result or run_status with wait_s) holds only its own request thread, blocked
# on the run's done event a second at a time: these ops run in the serve with no gate, lane, capacity
# slot or worker (op_table: process "remote"), and a drain lets them pass (drain.py _AGENT_PAST_GRACE).
# Each second the read looks for a release's drain, its own serve's drain file or its personal front's
# note (drain.draining), and answers pending at once when one began, because a release restarts the
# serve at the end of its drain's bound (kernelgod.py DRAIN_MAX_S) and a held read must not
# hold it. The caps bound the threads
# held, in all and per person; a read past them answers at once, as one without wait_s does, and says why.
READ_WAITS_MAX = 64
READ_WAITS_PER_PERSON = 8
READ_WAIT_FULL = ("this read did not wait: {n} reads are already waiting on this serve{whose}, the most "
                  "it holds at once; it answered at once, as it does without wait_s")
_read_waits: dict = {}
_read_waits_lock = forksafe.fresh(threading.Lock())
#: how often a held read looks for a release's drain: one stat of the drain file each time
READ_WAIT_SLICE_S = 1.0
#: how often a read waiting on a run only its record holds reads that record again
READ_WAIT_STORE_LOOK_S = 10.0
READ_WAIT_RESTARTING = ("the serve is restarting, so this read stopped waiting and answers pending now; "
                        "call it again after retry_after_s. The id still answers after the restart: a run "
                        "that a release hands to the next serve goes on there, and any other run still going "
                        "ends with the restart and reads failed (killed_by_restart), to be sent again.")
WAIT_BAD_HINT = ("leave wait_s out (or send 0) to answer at once; with it the read returns as soon as "
                 "the run is done, or after wait_s with the run still pending")


def _read_wait_s(body: dict):
    """``(seconds, None)`` from a read's ``wait_s`` (absent or null is 0: answer at once), or ``(None,
    refusal)``."""
    if body.get("wait_s") is None:
        return 0.0, None
    wait, refusal = parse_wait(body)
    if refusal is not None:
        refusal[1]["hint"] = WAIT_BAD_HINT
    return wait, refusal


def _restarting(cfg) -> bool:
    """Has a release begun to restart this serve: its drain, or its personal front's?"""
    from . import drain
    workdir = getattr(cfg, "workdir", None)
    return drain.draining(workdir if isinstance(workdir, str) else None)


@contextlib.contextmanager
def _read_wait_slot(actor):
    """Yield None while ``actor``'s person may hold one more waiting read (READ_WAITS_MAX in all,
    READ_WAITS_PER_PERSON each), counting it until the block ends; else yield the note that says why not."""
    key = _cap_key(actor) or "admin"
    with _read_waits_lock:
        total, mine = sum(_read_waits.values()), _read_waits.get(key, 0)
        if total >= READ_WAITS_MAX:
            note = READ_WAIT_FULL.format(n=total, whose="")
        elif mine >= READ_WAITS_PER_PERSON:
            note = READ_WAIT_FULL.format(n=mine, whose=" of yours")
        else:
            note = None
            _read_waits[key] = mine + 1
    try:
        yield note
    finally:
        if note is None:
            with _read_waits_lock:
                left = _read_waits[key] - 1
                if left:
                    _read_waits[key] = left
                else:
                    del _read_waits[key]


def _still_pending(e) -> bool:
    """Is pending run ``e`` still going, as a read sees it? A run the serve's shutdown stopped is: a
    release hands it to the next serve, or its record says killed_by_restart there."""
    return not e.done.is_set() or e.stopped_by_shutdown


def _say_wait(payload, note) -> None:
    """Put a read's wait note on its reply, and with the restart's a pause (drain.RETRY_AFTER_S): through a
    release's drain every read answers at once, and an agent sent straight back would poll it."""
    if not note or not isinstance(payload, dict):
        return
    payload["wait_note"] = note
    if note is READ_WAIT_RESTARTING:
        from . import drain
        payload["retry_after_s"] = drain.RETRY_AFTER_S


def _wait(cfg, body: dict, e, rec, wait: float):
    """Wait up to ``wait`` s for a pending run to finish -> ``(entry, record, note, refusal)``: the run as
    it stands when the wait ended and the note its reply carries (or None), or the refusal a later look
    gave. ``e`` is the run in this serve's memory, or None for one only its ``rec`` holds: a run a restart
    handed over, waited for until this serve takes it up (resume puts it in REGISTRY, looked at each
    second, which costs nothing) and then on its entry; its stored record is read again only every
    READ_WAIT_STORE_LOOK_S, since a read parses the kernel's whole run_jobs head. A drain ends the wait at
    once (READ_WAIT_RESTARTING); a run still pending after a long wait notes most clients' tool timeout."""
    def pending():
        return _still_pending(e) if e is not None else rec["state"] not in run_jobs.FINAL
    if wait <= 0 or not pending():
        return e, rec, None, None
    with _read_wait_slot(getattr(cfg, "actor", None)) as full:
        if full is not None:
            return e, rec, full, None
        deadline = time.monotonic() + wait
        store_look = time.monotonic() + READ_WAIT_STORE_LOOK_S
        while True:
            if _restarting(cfg):
                return e, rec, READ_WAIT_RESTARTING, None
            left = deadline - time.monotonic()
            if left <= 0:
                return e, rec, wait_note(wait), None
            if e is None:
                time.sleep(min(left, READ_WAIT_SLICE_S))
                e = REGISTRY.find(body["id"], getattr(cfg, "actor", "unknown"))
                if e is None and time.monotonic() >= store_look:
                    store_look = time.monotonic() + READ_WAIT_STORE_LOOK_S
                    e, rec, refusal = _entry_for(cfg, body)
                    if refusal is not None:
                        return None, None, None, refusal
            elif e.done.wait(min(left, READ_WAIT_SLICE_S)):
                return e, rec, (READ_WAIT_RESTARTING if e.stopped_by_shutdown else None), None
            if not pending():
                return e, rec, None, None


# Arrival order of runs waiting for a lane, numbered on the request thread so
# background dispatch cannot reorder runs sent one after another.
ARRIVAL = itertools.count()
# A signed person's request goes before every other waiter of its lane, their own agent's included,
# and people keep arrival order among themselves. An agent that names a person as owner may work on
# that person's kernel, and without this the person waited out each of the agent's ops there.
# Two limits keep the single order of lanes.py ruling every wait that can block another:
#  - only a request with ONE lane goes first. A request with several holds one lane while it waits
#    for the next, and must not be passed there by a later arrival.
#  - only a request that is taking its lane right now goes first, never a pending run's reserved
#    ticket. A ticket waits in the queue while its run is elsewhere (the serve's gate, a cancel not
#    yet collected), and at the head of a free lane it kept an earlier request out until a deadline.
# One step this large keeps the number a plain int for every reader of lane_seq.
_PERSON_FIRST = 1 << 62


def dispatch_seq(request, seq: int, lanes: int) -> int:
    """The number a request takes its ``lanes`` lanes with at dispatch: below every other caller's
    when a signed person sent it (request_context.DispatchRequest.signed_person), it takes exactly
    one lane and it holds no reserved ticket. A request that reserved nothing reads as None before
    release_lane_tickets ran and as an empty list after."""
    first = (lanes == 1 and seq >= 0 and not request.lane_tickets
             and getattr(request, "signed_person", False))
    return seq - _PERSON_FIRST if first else seq


QUEUED_BUSY = ("{subject} stayed busy with {op} for this run's whole {wait:.0f} s "
               "wait: runs on one kernel go one at a time")
QUEUED_BUSY_HINT = "retry once the runs ahead of it finish (status lists them)"
# a kernel's #run slot is its one pending run's (lanes._RUN_LANE_SUFFIX): a busy refusal there names that run
PENDING_RUN_BUSY = ('the run waiting for its GPU result there is {id}: run_result {{"id": "{id}"}} collects it, '
                    'and cancel {{"name": "{name}"}} stops it')
# ...and to anyone else, whose run_result could not read that run
PENDING_RUN_BUSY_OTHER = "another principal's run is waiting there for its GPU result"
# batch statuses not yet on a GPU, and those handed on with no GPU named yet
_QUEUED = frozenset(("queued", "queued_on_modal", "starting", "gpu_importing"))
_UNKNOWN_PLACEMENT = frozenset(("admitted", "on_modal"))
# KernelBox's batch ended (run_jobs.FINAL) and the op is not done: the serve reads back and
# stores the reply, or (a ktime of several batches) sends the next batch
PERSISTING = "persisting"
PERSISTING_WORDS = ("KernelBox says the batch {status}; the serve is still reading back and "
                    "storing the reply (or sending a ktime's next batch), so run_result "
                    "{{\"id\": \"{id}\"}} answers once done is true")
STARTING_WORDS = "your request (id {id}) is starting or running on the GPU"
# a dispatch with no batch (profile_cubin is one blocking call): the client's preflight comes
# after the signal and KernelBox gives no id or state until it answers, so the state says only
# what the serve knows
DISPATCHED_WORDS = ("dispatched: the serve handed {tool} to its KernelBox client {s:.0f} s ago, "
                    "and knows nothing of its preflight, queue, placement or run until it answers")
# KernelBox's GPU app still importing its image (fresh install), in its words
GPU_IMPORTING_WORDS = ("KernelBox's {message}; your request (id {id}) runs as soon as "
                       "it is in")
# KernelBox's gpu_wait (batch_jobs.BatchJob.gpu_wait): Modal has put the run on no GPU yet; once
# KernelBox calls it slow (10 s), what to do instead
#: What a long wait for a Modal GPU can mean, for the reply beside a slow wait's note (an agent
#: waited 904 s for an L4 with nothing saying how long it might be or when it ends). The starts are
#: KernelBox's records: a cold B200 170 to 300 s (kernelbox/mcp/settings.py, placement_s), RTX PRO 6000
#: runs 191 to 430 s (batch_jobs.py, GPU_WAIT_SLOW_S), and two queued L4 boots 8 and 31 min
#: (page_gpu.py). The allowances are KernelBox's defaults, which an operator may change: a
#: profile (and a climb) sends blocking calls, under KBOX_MCP_PLACEMENT_S (300 s), and every other run a
#: submit_cubin_batch job, under KBOX_MCP_ASYNC_PLACEMENT_S (300 s since the reported case, was 1800 s), each on
#: top of the task timeout (sched.py). A request of validate.PLACEMENT_WAIT_OPS may name placement_wait_s,
#: which replaces that job's allowance, up to kbox_client.PLACEMENT_WAIT_MAX_S (1800 s), and a person's run
#: asks for that most by default (validate.op_placement_wait). The note says what the job's batch signal
#: says was sent (kbox_client._placement_plan), never what the request asked for alone.
PLACEMENT_NOTE = ("Modal can take minutes to start a GPU: a cold B200 has taken 3 to 5 min, RTX PRO 6000 "
                  "runs waited up to 7 min, and two queued L4 boots 8 and 31 min. KernelBox ends a {what} no "
                  "GPU has taken after its placement allowance ({mins} min {whose}, on top of its task "
                  "timeout)")
#: what the note adds for an op that takes placement_wait_s and waits under less than its most
PLACEMENT_LONGER_NOTE = "; to wait longer, send the request with placement_wait_s, up to {top:g} s ({top_min:g} min)"
#: what it adds when a wait was asked for but not sent, by where the wait came from
PLACEMENT_DROPPED_NOTE = {"asked": "; its placement_wait_s of {asked:g} s was not sent: {why}",
                          "person": "; a person's default of {asked:g} s was not sent: {why}"}
_PLACEMENT_DEFAULT_S = 300.0        # both routes' default allowance
_PLACEMENT_WHOSE = {"asked": "as its placement_wait_s asked", "person": "for a person's run"}


def _mins(seconds: float) -> str:
    return f"{round(seconds / 60.0, 1):g}"


def placement_note(op: str, placement=None) -> str:
    """The placement note of a slow GPU wait for ``op``, from what its job's batch signal says it
    asked of its placement (``placement``, kbox_client._placement_plan): the allowance it waits under
    and why; when a wait was asked for but not sent, that and why; and for an op that takes
    placement_wait_s, waiting under less than the most, how to wait longer."""
    from ..kbox_client import PLACEMENT_WAIT_MAX_S
    from .validate import PLACEMENT_WAIT_OPS
    what = "profile" if op == "profile" else "run"
    p = placement if isinstance(placement, dict) else {}
    sent, allowance = p.get("sent_s"), p.get("allowance_s")
    num = (int, float)
    if isinstance(sent, num) and not isinstance(sent, bool):
        note = PLACEMENT_NOTE.format(what=what, mins=_mins(sent),
                                     whose=_PLACEMENT_WHOSE.get(p.get("source"), "as asked"))
        wait = float(sent)
    else:
        wait = float(allowance) if isinstance(allowance, num) and not isinstance(allowance, bool) \
            else _PLACEMENT_DEFAULT_S
        note = PLACEMENT_NOTE.format(what=what, mins=_mins(wait), whose="by default")
        asked = p.get("asked_s")
        if isinstance(asked, num) and not isinstance(asked, bool):
            words = PLACEMENT_DROPPED_NOTE.get(p.get("source"), PLACEMENT_DROPPED_NOTE["asked"])
            note += words.format(asked=asked, why=p.get("dropped") or "unknown")
            return note
    if op in PLACEMENT_WAIT_OPS and wait < PLACEMENT_WAIT_MAX_S - 0.05:
        note += PLACEMENT_LONGER_NOTE.format(top=PLACEMENT_WAIT_MAX_S, top_min=PLACEMENT_WAIT_MAX_S / 60.0)
    return note


#: Modal's backlog count, which queue_position quotes, keeps calls cancelled before placement for minutes
#: (kernelbox/mcp/batch_jobs.py:_backlog_doubt), so it can rise while nothing else waits.
QUEUE_NOTE = ("queue_position is Modal's backlog for this GPU type, this run included (1: nothing ahead of "
              "it); it can include calls cancelled before placement that Modal has not dropped yet")

GPU_WAIT_WORDS = ("waiting {s:.0f} s for {gpu} on Modal; Modal may have none free: cancel "
                  '{{"name": "{name}"}}{other}')


def gpu_wait_of(b, now: Optional[float] = None) -> Optional[dict]:
    """KernelBox's ``gpu_wait`` of a batch signal, its wait counted on to now from the signal's
    ``at``; None when the run is not waiting on Modal for a GPU."""
    w = b.get("gpu_wait") if isinstance(b, dict) else None
    if not isinstance(w, dict) or not isinstance(w.get("waited_s"), (int, float)):
        return None
    out = {k: w[k] for k in ("gpu_type", "since", "waited_s", "slow") if k in w}
    if isinstance(b.get("at"), (int, float)):
        now = time.monotonic() if now is None else now
        out["waited_s"] = round(w["waited_s"] + max(0.0, now - b["at"]), 1)
    return out


#: A pending op whose GPU call waits for a place in the GPU line for all people (kbox_client.waiting_for_a_place):
#: its row's stage and its run's state, with how many runs fill that line, never whose. The count is the line's
#: size, never the call's number in it.
LINE_WAIT_WORDS = "waiting for a place: the GPU line for all people is full ({runs} {word})"
#: The same for a call that waits for a slot in KernelBox's table of batch submissions (kbox_client._signal_line's
#: room "table", kbox_shapes.TABLE_FULL_RE), whose count is the table's size
TABLE_WAIT_WORDS = "waiting for a place: KernelBox's table of runs is full ({runs} {word})"
#: how long a ``line_wait`` signal holds past its pause, for the call's next send to be refused again; a call
#: that signals no batch once let in (a blocking profile) stops reading as waiting this long after its send
LINE_WAIT_FRESH_S = 2.0


def line_wait_of(rec, now: Optional[float] = None) -> Optional[dict]:
    """``{runs, waited_s, words}`` while the op of pending row ``rec`` waits for a place in the GPU line for all
    people (its last ``line_wait`` signal, kept by serve/op_runner.py), its wait counted on to now; else None."""
    lw = rec.get("line_wait") if isinstance(rec, dict) else None
    if not isinstance(lw, dict) or not isinstance(lw.get("at"), float):
        return None
    num = (int, float)
    runs, waited, credit = lw.get("runs"), lw.get("waited_s"), lw.get("credit_s")
    if not all(isinstance(v, num) and not isinstance(v, bool) for v in (runs, waited, credit)):
        return None
    now = time.monotonic() if now is None else now
    if now > lw["at"] + max(0.0, credit - waited) + LINE_WAIT_FRESH_S:
        return None
    words = TABLE_WAIT_WORDS if lw.get("room") == "table" else LINE_WAIT_WORDS
    return {"runs": int(runs), "waited_s": round(waited + max(0.0, now - lw["at"]), 1),
            "words": words.format(runs=int(runs), word="run" if runs == 1 else "runs")}


def line_wait_refused(rec, now: Optional[float] = None) -> bool:
    """Whether the op of pending row ``rec`` waits for a place with nothing of it ever at KernelBox: its last send
    was refused, none is out since (serve/op_runner.py marks a send after a refusal ``sent``), and none of its
    earlier dispatches got past the line (``gpu_sends``, such as a profile's probe of the chip). The row's wait is
    read once: a cancel reads it without the pending lock, while the op's thread may drop it."""
    lw = rec.get("line_wait") if isinstance(rec, dict) else None
    return (line_wait_of({"line_wait": lw}, now) is not None and not lw.get("sent")
            and not rec.get("gpu_sends"))


#: the error of the 503 that ends a wait for a place when a release drains the serve (line_wait_drained)
LINE_WAIT_DRAINED = ("The serve is restarting for a release while this run waited for a place in the GPU line for "
                     "all people, so nothing of it reached KernelBox. Send it again in about {s} s.")


def line_wait_seq(rec) -> Optional[int]:
    """The number of the op's refusal that pending row ``rec``'s wait for a place follows (kbox_client's ``seq``),
    which a stop of that wait names (kbox_client.stop_line_wait), else None."""
    lw = rec.get("line_wait") if isinstance(rec, dict) else None
    seq = lw.get("seq") if isinstance(lw, dict) else None
    return seq if isinstance(seq, int) and not isinstance(seq, bool) else None


def line_wait_drained(rec, cfg) -> Optional[dict]:
    """The drain's 503 for the op of pending row ``rec`` when a release restarts the serve while the op waits for a
    place with nothing at KernelBox (:func:`line_wait_refused`), else None. Such a run has no place in the line to
    keep and no submission id to hand over, so serve/op_runner.py ends it at once rather than let the drain wait
    out the rest of its wait of up to 5 minutes."""
    if not (line_wait_refused(rec) and _restarting(cfg)):
        return None
    from . import drain
    return dict(drain.refusal(), error=LINE_WAIT_DRAINED.format(s=drain.RETRY_AFTER_S))


def _other_gpus(gpu: Optional[str], n: int = 3) -> Tuple[list, Optional[str]]:
    """``(types, arch)``: up to ``n`` other selectable GPU types of the cached catalog (never a probe)
    with the waited GPU's own arch, cheapest first, and that arch. the reported case: the note offered H100, H200 and
    B200 for an sm_89 build waiting on an L4, none of which loads it, at 5 to 8 times the L4's price.

    The waited GPU's arch is the build's: a run of the working build is refused as stale unless its
    arch is the one its GPU selects (serve/staleness.py:arch_reason), so a type of another arch, even
    one that could load the cubin, refuses the rerun. A frozen version or an imported cubin may load on
    more types than this offers, never on fewer. It costs no read of the kernel. ``gpu`` is read in the
    catalog's spelling (an old "H100!" is its "H100" unless it still lists "H100!")."""
    from .run.gpu import cached_gpus
    from ..launch.gpu import catalog_row
    from ..occupancy import canon_arch

    def arch_of(g):
        a = g.get("sm_arch")
        return (canon_arch(a) or a) if isinstance(a, str) and a else None
    gpus = [g for g in cached_gpus() or [] if isinstance(g, dict) and g.get("gpu_type")]
    row = catalog_row(gpus, gpu)
    arch = arch_of(row) if row else None
    if arch is None:
        return [], None

    def price(g):
        v = g.get("price_per_hour_usd")
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else float("inf")
    # an old catalog's "H100!" is the same strict pool as its "H100", so it is no way out of this wait
    pool = str((row or {}).get("gpu_type") or "").rstrip("!")
    out = [g["gpu_type"] for g in sorted(gpus, key=price)
           if g.get("selectable") is not False and g is not row and arch_of(g) == arch
           and g["gpu_type"].rstrip("!") != pool]
    return out[:n], arch


def _gpu_wait_note(w: dict, name: Optional[str]) -> str:
    gpu = w.get("gpu_type")
    alts, arch = _other_gpus(gpu)
    if alts:
        other = f", or run it again on another {arch} gpu_type ({', '.join(alts)})"
    elif arch:
        # a run on another arch's GPU refuses stale_build (serve/staleness.py): it needs a build for it first
        other = (f"; no other GPU type here is {arch}: wait, or build it for another GPU first "
                 f'(recompile {{"name": "{name or "<kernel>"}", "gpu_type": ...}}, or project_build with that '
                 "gpu_type for a project's kernel) and run it there")
    else:
        other = ", or run it again on another gpu_type"
    return GPU_WAIT_WORDS.format(
        s=w["waited_s"], name=name or "<kernel>", other=other,
        gpu=(("an " if gpu[:1].upper() in "AEFHILMNORSX" else "a ") + gpu) if gpu else "a GPU")


def parse_wait(body: dict):
    """``(seconds, None)`` from ``body["wait_s"]``, or ``(None, refusal)``."""
    v = body.get("wait_s")
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not 0 <= v <= WAIT_MAX_S:
        got = repr(v)[:40]
        return None, (400, {
            "ok": False, "stage": "request", "code": "bad_request",
            "error": f"'wait_s' must be a number of seconds, 0..{WAIT_MAX_S:g}; "
                     f"got {got}",
            "hint": f"leave it out for {WAIT_DEFAULT_S:g} s; a run not done by "
                    "then answers pending with an id for run_status / run_result"})
    return float(v), None


class _Entry:

    def __init__(self, actor: str, name, op: str = "sassrun"):
        self.writer = WRITER
        self.id = "kr-" + secrets.token_hex(8)
        self.actor = actor
        # whose share of the registry this run takes (Registry.admit), worked out once
        self.cap_key = _cap_key(actor)
        self.name = name if isinstance(name, str) else None
        self.op = op
        # the request as dispatched (no wait_s), which a hand-over stores for the next serve
        self.body: Optional[dict] = None
        # its record went to the next serve (hand_over): this serve writes it no more
        self.handed_over = False
        # the serve's shutdown cancelled it (_run_entry): its 409 is never a reader's answer
        self.stopped_by_shutdown = False
        # a run an earlier serve handed over (resume): its record's ``handover`` and ``resume``
        self.handover: Optional[list] = None
        self.resume: Optional[dict] = None
        self.t0 = time.monotonic()
        self.wall0 = time.time()
        self.t_done: Optional[float] = None
        # the record's store (its data dir), or None: no record; set by keep_records_in
        self.data_dir: Optional[str] = None
        # that store's opening when this run began on it (RecordWriter.takes)
        self.store_opening = 0
        self.family_loan = None
        self.retry_loan = None
        self.job_lock = threading.RLock()
        self.job_closed = False
        self.job_key = None
        self.job_at = 0.0
        self.started_wall: Optional[float] = None
        # ids replies showed, by key ({"id", "submission_id"}), under the writer lock
        self.shown: dict = {}
        # making its record failed (a bug): no more tries, no waits
        self.job_broken = False
        self.collected_at: Optional[float] = None
        self.done = threading.Event()
        # The submitting request decides whether it publishes a pending id before
        # the finalizer writes a record; a reply within wait_s needs no record.
        self.reply_decided = threading.Event()
        self.result: Optional[Tuple[int, dict]] = None
        self.context = None
        # pinned until the first reply: eviction never takes an unshown id
        self.pinned = True
        self.aliases: set = {self.id}
        # the first id handed out stays the job's id
        self.handed: Optional[str] = None
        # a ktime's ``deadline`` record (serve._ktime_budget)
        self.deadline: Optional[dict] = None

    def keep_records_in(self, data_dir: str) -> None:
        """This run's records go to the store ``data_dir`` while its opening now lasts."""
        self.data_dir = data_dir
        self.store_opening = self.writer.opening(data_dir)

    def admit(self) -> dict:
        rec = getattr(self.context, "admission", None)
        return rec if isinstance(rec, dict) else {}

    def batch(self) -> dict:
        b = self.admit().get("batch")
        return dict(b) if isinstance(b, dict) else {}

    def submission_id(self, b: Optional[dict] = None) -> Optional[str]:
        sid = (self.batch() if b is None else b).get("submission_id")
        return sid if isinstance(sid, str) and sid else None

    def public_id(self, b: Optional[dict] = None) -> str:
        """The first handed id; newer batch ids resolve to this job too."""
        if self.handed is not None:
            return self.handed
        return self.submission_id(b) or self.id

    def batch_ids(self, b: Optional[dict] = None) -> list:
        """Every KernelBox id of the batch (two after a resubmission)."""
        b = self.batch() if b is None else b
        return [x for x in [b.get("submission_id")] + list(b.get("lost_ids") or [])
                if isinstance(x, str) and x]

    def state(self) -> str:
        if self.done.is_set():
            code, payload = self.result or (500, {})
            if not isinstance(payload, dict):
                return "failed"
            if payload.get("ok") is True:
                return "finished"
            return "cancelled" if payload.get("stage") == "cancelled" else "failed"
        line = line_wait_of(self.admit())
        if line is not None:
            return line["words"]
        b = self.batch()
        if b.get("status") in run_jobs.FINAL:
            # KernelBox is done but this serve still reads back and stores the reply, so
            # run_result would answer pending: never a final state before done is true
            return PERSISTING
        if b.get("status"):
            return str(b["status"])
        d = self.admit().get("dispatch")
        if isinstance(d, dict) and isinstance(d.get("at"), float):
            return DISPATCHED_WORDS.format(tool=d.get("tool"), s=time.monotonic() - d["at"])
        stage = self.admit().get("stage")
        return "preparing" + (f": {stage}" if isinstance(stage, str) and stage
                              else "")


def _held(e: _Entry, now: float, within_s: float) -> bool:
    """Whether ``e`` still holds what its caller will come back for: until its final record is written, then
    while its reply waits uncollected, for at most ``within_s`` after it finished. The registry's lock is held."""
    return not e.job_closed or (e.done.is_set() and e.collected_at is None
                                and e.t_done is not None and now - e.t_done < within_s)


def handable(e: _Entry) -> bool:
    """Whether a release's restart would hand ``e`` over now: a caller holds its id, a record
    holds it, and it waits on a KernelBox run of the serve's own boundary that has not ended. A
    run on a person's own GPU goes through their page, which a new serve cannot collect from."""
    b = e.batch()
    return (not e.done.is_set() and bool(e.shown) and e.data_dir is not None
            and e.submission_id(b) is not None and b.get("status") not in run_jobs.FINAL
            and getattr(e.context, "gpu_job", None) is None and _resume_of(e, b) is not None)


# the largest request a hand-over stores for the next serve; a bigger one is cancelled as before
RESUME_BODY_MAX = 256 * 1024
# the request facts a resumed run is dispatched with again (request_context.DispatchRequest)
_RESUME_FACTS = ("from_loopback", "gpu_priority", "person_slots", "signed_person", "via_mcp", "browser",
                 "placement_person")


def _resume_of(e: _Entry, b: Optional[dict] = None) -> Optional[dict]:
    """What the next serve needs to run ``e`` again and collect its KernelBox run: the request,
    the facts it was dispatched with, and the digest of the work its current run was sent with
    (kbox_client.work_digest, from the batch signal). None when any of it is missing."""
    import json
    from . import run_follow
    if e.admit().get(run_follow.NO_HAND_OVER):
        return None                         # it ended in its follow job: its user cancelled it, say
    b = e.batch() if b is None else b
    sid, digest = e.submission_id(b), b.get("digest")
    follow = e.admit().get("follow")
    # a run in its follow job sends nothing again, so it needs no digest: a batch that left its reference to the
    # memo carries none (kbox_client.process_shaped), and is handed over all the same
    if sid is None or not (isinstance(digest, dict) or isinstance(follow, dict)) or not isinstance(e.body, dict):
        return None
    if e.admit().get("batches", 1) > 1 and follow is None:
        # a later batch of several (a ktime's): the replies of the earlier ones lived in the dead
        # worker, and running the op again would send them a second time. A run in its follow job
        # sends nothing again: the next serve collects its one batch from the snapshot
        return None
    try:
        if len(json.dumps(e.body)) > RESUME_BODY_MAX:
            return None
    except (TypeError, ValueError):
        return None
    placement = b.get("placement")
    return {"body": e.body, "digests": {sid: digest} if isinstance(digest, dict) else {},
            # what the job asked of its placement when it was sent, which its collector reports
            **({"placements": {sid: placement}} if isinstance(placement, dict) else {}),
            # its submit's snapshot, which the next serve's follow job collects from (run_follow.py)
            **({"follow": dict(follow)} if isinstance(follow, dict) else {}),
            "request": {k: getattr(e.context, k, None) for k in _RESUME_FACTS}}


class Registry:

    def __init__(self):
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, _Entry]" = OrderedDict()
        self._by_alias: dict = {}

    def add(self, e: _Entry) -> bool:
        """Register ``e``; False when MAX_ENTRIES runs are live, so a burst
        cannot pile up background dispatches."""
        with self._lock:
            return self._add_locked(e)

    def admit(self, e: _Entry, shared: bool = True) -> Optional[str]:
        """Register a new run ``e`` -> None, or why not: "full" when MAX_ENTRIES runs are live (add), or,
        on a ``shared`` serve (not principal.one_person), "yours" when ``e``'s person already has
        MAX_PER_PERSON runs waiting (_cap_key), so one person cannot fill the registry for everyone
       . A serve with one person has nobody else to keep room for. A run counts until it is
        done and its reply is out (``pinned``), because only then may eviction drop it, and expired
        runs go first, so they never count."""
        who = e.cap_key if shared else None
        with self._lock:
            if who is not None:
                self._evict_locked(time.monotonic())
                if sum((not x.done.is_set() or x.pinned) and x.cap_key == who
                       for x in self._entries.values()) >= MAX_PER_PERSON:
                    return "yours"
            return None if self._add_locked(e) else "full"

    def _add_locked(self, e: _Entry) -> bool:
        self._evict_locked(time.monotonic(), room=1)
        if len(self._entries) >= MAX_ENTRIES:
            return False
        self._entries[e.id] = e
        self._by_alias[e.id] = e
        return True

    def adopt(self, e: _Entry) -> bool:
        """Register a run an earlier serve handed over, under every id its record names."""
        if not self.add(e):
            return False
        with self._lock:
            for a in e.aliases:
                self._by_alias.setdefault(a, e)
        return True

    def drop(self, e: _Entry) -> None:
        with self._lock:
            self._forget_locked(e)

    def note_aliases(self, e: _Entry, b: Optional[dict] = None) -> None:
        """Every KernelBox id of the batch names the entry; ``b`` is the
        snapshot the caller reports from."""
        ids = e.batch_ids(b)
        added = False
        with self._lock:
            if self._entries.get(e.id) is not e:
                return
            for sid in ids:
                if isinstance(sid, str) and sid and sid not in e.aliases:
                    if sid in self._by_alias:
                        continue             # never steal another run's id
                    e.aliases.add(sid)
                    self._by_alias[sid] = e
                    added = True
        if added:
            # the record names the new id even after the run's final write
            e.writer.watch_entry(e)

    def aliases_of(self, e: _Entry) -> list:
        with self._lock:
            return sorted(e.aliases)

    def _lookup_locked(self, rid: str) -> Optional[_Entry]:
        """The entry any of whose ids is ``rid``, whoever sent it; the caller holds ``_lock``."""
        self._evict_locked(time.monotonic())
        e = self._by_alias.get(rid)
        if e is None:
            # an id taken after the last report
            e = next((x for x in self._entries.values()
                      if rid in x.batch_ids()), None)
        return e

    def find(self, rid: str, actor: str) -> Optional[_Entry]:
        with self._lock:
            e = self._lookup_locked(rid)
            return e if e is not None and e.actor == actor else None

    def of_kernel(self, actor: str, name: str) -> list:
        """``actor``'s runs of kernel ``name`` that handed out an id and were not collected."""
        with self._lock:
            self._evict_locked(time.monotonic())
            return [e for e in self._entries.values() if e.actor == actor and e.name == name
                    and e.handed is not None and e.collected_at is None]

    def mark_collected(self, e: _Entry) -> None:
        with self._lock:
            if e.collected_at is None:
                e.collected_at = time.monotonic()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def owed(self, within_s: float, people_only: bool = False) -> int:
        """Runs a restart would lose (a release's drain waits for them, serve/drain.py): each until its
        final record is written, then while its reply waits for a run_status or run_result that has
        not come, for at most ``within_s`` after it finished. ``people_only``: a person's runs alone,
        once the drain has cancelled the agents' (drain.AGENT_GRACE_S)."""
        from .drain import is_person
        now = time.monotonic()
        with self._lock:
            return sum((not people_only or is_person(e.actor)) and not handable(e) and _held(e, now, within_s)
                       for e in self._entries.values())

    def held(self, within_s: float) -> int:
        """Runs a stop of this serve would lose, which the personal front's stop for room waits for
        (personal_backend's "running"): owed()'s, the ones a restart would hand over too."""
        now = time.monotonic()
        with self._lock:
            return sum(_held(e, now, within_s) for e in self._entries.values())

    def handable_count(self, people_only: bool = False) -> int:
        """The runs a release's restart hands over instead of cutting (:func:`handable`), which
        its drain therefore does not wait for."""
        from .drain import is_person
        with self._lock:
            return sum((not people_only or is_person(e.actor)) and handable(e)
                       for e in self._entries.values())

    def running(self) -> int:
        """The runs their callers may come back for, each until its final record is written."""
        with self._lock:
            return sum(not e.job_closed for e in self._entries.values())

    def working(self) -> int:
        """The runs going whose memory the personal front keeps room for after it answered them pending
        (personal_backend's "working", admission.py): :meth:`running`'s that answered pending, less those whose GPU
        call waits for a place in the GPU line for all people (:func:`line_wait_of`). Such a run only sleeps between
        sends, so the front frees its room and its thread while it waits. A run whose request is still open is no
        such run: that request holds a reservation of its own, so counting it here kept a waiting sibling's room."""
        with self._lock:
            entries = [e for e in self._entries.values() if not e.job_closed and e.reply_decided.is_set()]
        return sum(line_wait_of(e.admit()) is None for e in entries)

    def going(self) -> int:
        """The runs going that answered pending, those waiting for a place in the GPU line for all people included:
        what the personal front's access log times them by (people.py PersonalFront._time_runs, person_usage.py)."""
        with self._lock:
            return sum(not e.job_closed and e.reply_decided.is_set() for e in self._entries.values())

    def is_going(self, rid: str) -> bool:
        """Whether the run that any of its ids ``rid`` names is still going, whoever sent it. A probe in the serve's
        own process reads it (tests/bench_pending_reads.py); a caller's lookup is :meth:`find`."""
        with self._lock:
            e = self._lookup_locked(rid)
            return e is not None and not e.done.is_set()

    def is_settled(self, rid: str) -> bool:
        """Whether the run that any of its ids ``rid`` names is unknown, or has ended and closed its final record
        (:func:`_run_entry`: written, or none to write), which ends its finish in the serve: a probe
        tests/bench_pending_reads.py reads, as it reads :meth:`is_going` (eighth review, CG). A record left to the
        writer's retry is not closed until the retry writes it (round 10, DF)."""
        with self._lock:
            e = self._lookup_locked(rid)
            return e is None or (e.done.is_set() and e.job_closed)

    def _forget_locked(self, e: _Entry) -> None:
        self._entries.pop(e.id, None)
        for a in e.aliases:
            if self._by_alias.get(a) is e:
                del self._by_alias[a]

    def _evict_locked(self, now: float, room: int = 0) -> None:
        """Drop expired entries, then the oldest finished ones to make ``room``."""
        for e in list(self._entries.values()):
            if now - e.t0 > MAX_AGE_S or (
                    e.collected_at is not None
                    and now - e.collected_at > COLLECTED_KEEP_S):
                self._forget_locked(e)
        over = len(self._entries) + room - MAX_ENTRIES
        if over <= 0:
            return
        finished = [e for e in self._entries.values()
                    if e.done.is_set() and not e.pinned]
        # a running entry is never evicted: add() refuses the newcomer instead
        for e in finished[:over]:
            self._forget_locked(e)


def _cap_key(actor) -> Optional[str]:
    """Whose share of the registry ``actor``'s runs take (Registry.admit): its person
    (principal.person_of), so an agent's count against its owner's; a caller who is nobody by its
    principal, so all such callers share one; None for an admin, held only to MAX_ENTRIES."""
    from .principal import person_of, resolve_role
    if resolve_role(actor) == "admin":
        return None
    return person_of(actor) or str(actor or "unknown")


REGISTRY = Registry()


# Run records (serve/run_jobs.py). A run is recorded once a reply hands out its
# id. One writer thread writes changes (one transaction per data dir per pass),
# polling every JOB_POLL_S while a run is live. It writes on a change of state
# or ids; words alone at most every JOB_DETAIL_EVERY_S, since each commit makes
# the hosted studio save the whole store. A reply that hands out ids waits up to
# JOB_REPLY_WAIT_S, while the store takes writes, until the record names them,
# so a restart can find every id a caller holds.

JOB_POLL_S = 1.0
JOB_DETAIL_EVERY_S = 60.0
# retry after a failed write; below the hosted save's 20 s cadence
# (studio/cloud/persist.py MAX_INTERVAL_S) so a retried record makes the next save
JOB_RETRY_S = 5.0
JOB_REPLY_WAIT_S = 2.0
# past this many watched runs (a store taking no writes) the oldest finished go
JOB_WATCH_MAX = 2 * MAX_ENTRIES
# a stopping serve waits this long for the write lock: server_close must not hang
JOB_CLOSE_BUSY_MS = 500

def _coarse(e: _Entry, b: dict, done: bool) -> str:
    if done:
        return e.state()
    adm = e.admit()
    if line_wait_of(adm) is not None:
        return "queued"
    st = b.get("status")
    if st:
        return "queued" if st in _QUEUED else "running"
    return "running" if adm.get("progress") or adm.get("stage") == "running" \
        else "queued"


def _job_record(e: _Entry, now: float) -> dict:
    """``e`` as a run_jobs record (``_RUN_JOB_COLS``)."""
    b = e.batch()
    # one snapshot: a run ending mid-read must not record running with an end code
    done = e.done.is_set()
    state = _coarse(e, b, done)
    if state == "running" and e.started_wall is None:
        e.started_wall = now
    if done:
        detail = state
    else:
        st = b.get("status")
        line = line_wait_of(e.admit())
        detail = line["words"] if line is not None else str(st) if st else _own_progress(e)
    with e.writer.lock:
        shown = dict(e.shown)
    ids = sorted(set(REGISTRY.aliases_of(e)) | set(e.batch_ids(b))
                 | set(shown.values()))
    rec = {"run_id": e.id, "actor": e.actor, "kind": e.op, "name": e.name,
           "ids": ids, "public_id": e.public_id(b), "state": state,
           "detail": detail[:run_jobs.DETAIL_MAX],
           "submitted_ns": int(e.wall0 * 1e9),
           "started_ns": (int(e.started_wall * 1e9)
                          if e.started_wall is not None else None),
           "updated_ns": int(now * 1e9), "ended_ns": None,
           "code": None, "error": None, "owner": run_jobs.owner(),
           "restart": None,
           "shown": {k: v for k, v in shown.items() if k != "id"} or None,
           # a resumed run keeps what resumes it until it ends, and the runs it was handed until
           # it collected them (a finished op whose worker signalled no batch collected none), so
           # a serve that dies meanwhile, or a cancel that fails, leaves both for the next
           "handover": (None if done and state == "finished" and e.admit().get("batches")
                        else e.handover),
           "resume": None if done else e.resume}
    if done:
        rec["ended_ns"] = int((e.wall0 + ((e.t_done or e.t0) - e.t0)) * 1e9)
        _c, payload = e.result or (500, {})
        if state != "finished" and isinstance(payload, dict):
            code = payload.get("code") or payload.get("stage")
            rec["code"] = str(code)[:64] if code else None
            err = payload.get("error")
            # kept 7 days, so without a KernelBox URL (saved_endpoint.py), cut after the redaction
            rec["error"] = saved_endpoint.redact_text(str(err))[:run_jobs.ERROR_MAX] if err else None
    return rec


def _shown_key(shown: dict) -> tuple:
    """Shown ids beside ``id``, by key, as the record keeps them."""
    return tuple(sorted((k, v) for k, v in shown.items() if k != "id"))


def _record_key(rec: dict) -> tuple:
    return (rec["state"], rec["detail"], tuple(rec["ids"]), rec["public_id"],
            _shown_key(rec["shown"] or {}))


class RecordWriter:
    """Owns records, wakeups, write acknowledgements and store lifetime. A
    closing store keeps shutdown cancellations; failed writes back off without
    extending request waits."""
    def __init__(self):
        self.watch = {}
        self.stores = {}
        self.failed = set()
        self.lock = threading.Lock()
        self.pass_lock = threading.Lock()
        self.wake = threading.Event()
        self.written = threading.Condition()
        self.thread = None
        # data_dir -> how many times that store opened again after a close (reopen), and -> its record writes
        # under way; ``idle`` is told when one of those writes ends. It is a Condition over ``lock``,
        # so ``with self.idle`` takes the same lock as ``with self.lock``
        self.openings = {}
        self.writing = {}
        self.idle = threading.Condition(self.lock)

    def opening(self, data_dir: str) -> int:
        """The store's opening now. A record write begun on it lands only while it lasts (open_since)."""
        return self.openings.get(data_dir, 0)

    def open_since(self, data_dir: str, opening: int) -> bool:
        """Whether the store ``data_dir`` takes a write begun on ``opening``: it is open, and has not
        closed since. A later serve that reopened it keeps only its own runs' records there."""
        return self.stores.get(data_dir) != "closed" and self.openings.get(data_dir, 0) == opening

    def takes(self, e: _Entry) -> bool:
        """Whether ``e``'s store takes its records: it is not closed, and ``e`` began on its opening now."""
        return self.open_since(e.data_dir, e.store_opening)

    def reopen(self, data_dir: str) -> None:
        """A serve starts on the store. One that closed, or whose close stopped partway (still
        "closing"), opens anew, so a write begun on it before never lands; an open one stays open."""
        with self.lock:
            if self.stores.pop(data_dir, None) is not None:
                self.openings[data_dir] = self.openings.get(data_dir, 0) + 1

    def writing_to(self, data_dir: str, entries: list):
        """A context that yields those of ``entries`` (runs of the store ``data_dir``) whose records
        it takes. While the caller writes them, the write is under way, and the store's close waits
        for it."""
        return self._write(data_dir, lambda: [e for e in entries if self.takes(e)])

    def writing_since(self, data_dir: str, opening: int):
        """A context that yields whether the store ``data_dir`` takes a record write of no run's own,
        begun on ``opening``: a record a resume could not resume, or a hand-over's cancel. It is
        under way like writing_to's."""
        return self._write(data_dir, lambda: self.open_since(data_dir, opening))

    @contextlib.contextmanager
    def _write(self, data_dir: str, check):
        # the check and the count under one hold of the lock, so a close sees every write it let start
        with self.lock:
            got = check()
            if got:
                self.writing[data_dir] = self.writing.get(data_dir, 0) + 1
        try:
            yield got
        finally:
            if got:
                with self.idle:
                    self.writing[data_dir] -= 1
                    if not self.writing[data_dir]:
                        del self.writing[data_dir]
                    self.idle.notify_all()

    def watch_entry(self, e: _Entry) -> None:
        """Watch a durable entry; a thread-start failure does not fail the run."""
        if (e.data_dir is None or e.job_broken or not self.takes(e)
                or time.monotonic() - e.t0 > MAX_AGE_S):
            return
        with self.lock:
            self.watch[e.id] = e
            if self.thread is None or not self.thread.is_alive():
                t = threading.Thread(target=self.loop, daemon=True, name="run-jobs")
                try:
                    t.start()
                except BaseException as exc:
                    log.warning("run records: the writer did not start (%s); this "
                                "run's record waits for the next one", exc)
                else:
                    self.thread = t
        self.wake.set()


    def covered(self, e: _Entry, key: tuple) -> bool:
        """All current aliases and shown keys are recorded (under the writer lock),
        so an id added during a final write keeps the entry watched."""
        return (set(REGISTRY.aliases_of(e)) | set(e.shown.values()) <= set(key[2])
                and _shown_key(e.shown) == key[4])


    def unwatch(self, e: _Entry) -> None:
        if self.watch.get(e.id) is e:
            del self.watch[e.id]
        if e.retry_loan is not None:
            e.retry_loan.close()
            e.retry_loan = None
            e.job_closed = True


    def pass_once(self, busy_ms: Optional[int] = None) -> Tuple[bool, bool]:
        """Write changed records once per store -> (more work, failed write). In a bounded pass
        (``busy_ms``), a record its busy kernel held back past the bound did not land either, so
        the pass reports it as a failed write."""
        with self.lock:
            for e in list(self.watch.values()):
                if time.monotonic() - e.t0 > MAX_AGE_S:
                    self.unwatch(e)
            es = list(self.watch.values())
        # A finished entry may still publish a late alias. After its scheduling lease
        # closes, those passes may only amend its existing native record.
        with contextlib.ExitStack() as entries:
            for e in sorted(es,key=lambda value:value.id):
                entries.enter_context(e.job_lock)
            return self._pass_entries(es,busy_ms)

    def _pass_entries(self, es, busy_ms):
        now, mono = time.time(), time.monotonic()
        todo: dict = {}
        more = False
        for e in es:
            if not self.takes(e) or e.handed_over:
                with self.lock:
                    self.unwatch(e)
                continue
            try:
                rec = _job_record(e, now)
                key = _record_key(rec)
            except Exception as exc:
                # one run's broken record must not stop the others' writes
                e.job_broken = True
                with self.lock:
                    self.unwatch(e)
                log.warning("run records: run %s cannot be recorded (%s: %s); "
                            "it is skipped", e.id, type(exc).__name__, saved_endpoint.redact_text(str(exc)))
                continue
            final = rec["state"] in run_jobs.FINAL
            if rec["state"] == "cancelled" and self.stores.get(e.data_dir) == "closing":
                # cancelled by shutdown: the record keeps its last state
                with self.lock:
                    self.unwatch(e)
                continue
            if key == e.job_key or (
                    e.job_key is not None and key[0] == e.job_key[0]
                    and key[2:] == e.job_key[2:]
                    and mono - e.job_at < JOB_DETAIL_EVERY_S):
                # unchanged, or only words changed since a recent write
                if final and key == e.job_key:
                    with self.lock:
                        if self.covered(e, key):
                            self.unwatch(e)
                            continue
                more = True
                continue
            todo.setdefault(e.data_dir, []).append((e, rec, key))
            more = more or not final
        failed = held_back = False
        for data_dir, items in todo.items():
            busy = JOB_CLOSE_BUSY_MS if self.stores.get(data_dir) == "closing" else busy_ms
            deferred: set = set()
            with self.writing_to(data_dir, [e for e, _rec, _key in items]) as kept:
                if not kept:
                    continue        # the store closed while this pass ran: its runs ended with their serve
                items = [item for item in items if item[0] in kept]
                try:
                    refused = run_jobs.put(data_dir, [rec for _e, rec, _k in items], busy_ms=busy,
                                           deferred=deferred,
                                           existing_only={e.id for e, _rec, _key in items if e.job_closed})
                except Exception as exc:
                    failed = more = True
                    if data_dir not in self.failed:
                        self.failed.add(data_dir)
                        log.warning("run records: a write to %s failed (%s: %s); retrying "
                                    "every %.0f s", data_dir, type(exc).__name__, exc,
                                    JOB_RETRY_S)
                    continue
            self.failed.discard(data_dir)
            with self.lock:
                for e, rec, key in items:
                    if rec["run_id"] in deferred:
                        more = held_back = True  # its kernel is being written: the next pass
                        continue
                    if rec["run_id"] in (refused or {}):
                        # a record no head can take is never written: the others were
                        e.job_broken = True
                        self.unwatch(e)
                        log.warning("run records: run %s cannot be recorded (%s); it is skipped",
                                    e.id, refused[rec["run_id"]])
                        continue
                    e.job_key, e.job_at = key, mono
                    # a final record leaves the watch list only when it names every
                    # current id under its shown key; note_aliases re-watches under
                    # self.lock, so an id added after this read puts the run back
                    if rec["state"] in run_jobs.FINAL and self.covered(e, key):
                        self.unwatch(e)
        if failed:
            self.trim()
        with self.written:
            self.written.notify_all()
        return more, failed or (held_back and busy_ms is not None)


    def trim(self) -> None:
        """Keep at most JOB_WATCH_MAX watched runs while the store takes no
        writes, dropping the oldest finished (MAX_ENTRIES bounds live ones)."""
        with self.lock:
            over = len(self.watch) - JOB_WATCH_MAX
            if over <= 0:
                return
            done = sorted((e for e in self.watch.values() if e.done.is_set()),
                          key=lambda e: e.t_done or e.t0)
            for e in done[:over]:
                self.unwatch(e)


    def loop(self) -> None:
        while True:
            self.wake.clear()
            try:
                with self.pass_lock:
                    more, failed = self.pass_once()
            except Exception as exc:
                log.warning("run records: %s: %s", type(exc).__name__, saved_endpoint.redact_text(str(exc)))
                more, failed = True, True
            if failed:
                time.sleep(JOB_RETRY_S)
                continue
            self.wake.wait(JOB_POLL_S if more else None)


    def wait_recorded(self, e: _Entry, reply: dict) -> None:
        """Wait, bounded and only while the store takes writes, until each id in
        ``reply`` is recorded under its shown key."""
        if e.data_dir is None or e.job_broken or not isinstance(reply, dict):
            return
        ids = {k: reply[k] for k in run_jobs.REPLY_ID_KEYS
               if isinstance(reply.get(k), str) and reply[k]}
        if not ids:
            return
        with self.lock:
            e.shown.update(ids)
        want = set(ids.values())

        def named():
            # the writer may have recorded a submission id before any reply showed it
            k = e.job_key
            if k is None or not want <= set(k[2]):
                return False
            with self.lock:
                return k[4] == _shown_key(e.shown)

        if named():
            return
        self.watch_entry(e)
        end = time.monotonic() + JOB_REPLY_WAIT_S
        with self.written:
            while (not named() and not e.job_broken and self.takes(e)
                   and e.data_dir not in self.failed):
                left = end - time.monotonic()
                if left <= 0:
                    return
                self.written.wait(left)


    def transition(self, data_dir=None, state=None, timeout=2.0):
        """Write what changed (a busy kernel bounds the write once ``state`` is given), then put the
        store ``data_dir`` in ``state`` -> whether every record landed. It waits ``timeout`` in all:
        for the writer's pass under way, and a close then for every record write to the store still
        under way, because none may land in it after the close returns. From the close on, a
        write finds the store closed and does not start."""
        end = time.monotonic() + timeout
        got = self.pass_lock.acquire(timeout=timeout)
        try:
            busy = JOB_CLOSE_BUSY_MS if state is not None else None
            ok = got and not self.pass_once(busy_ms=busy)[1]
            if state is None:
                return ok
            with self.idle:
                self.stores[data_dir] = state
                if state != "closed":
                    return ok
                for e in list(self.watch.values()):
                    if e.data_dir == data_dir:
                        self.unwatch(e)
                while self.writing.get(data_dir):
                    left = end - time.monotonic()
                    if left <= 0:
                        return False
                    self.idle.wait(left)
            return ok
        finally:
            if got:
                self.pass_lock.release()
            if state == "closed":
                with self.written:
                    self.written.notify_all()


WRITER = RecordWriter()


def freeze_jobs(data_dir: str, timeout: float = 2.0) -> bool:
    return WRITER.transition(data_dir, "closing", timeout)


def close_jobs(data_dir: str, timeout: float = 2.0) -> bool:
    return WRITER.transition(data_dir, "closed", timeout)


def writes_under_way(data_dir: str) -> int:
    """How many record writes to the store ``data_dir`` are under way: after its close, only one
    that outlived the close's wait."""
    with WRITER.lock:
        return WRITER.writing.get(data_dir, 0)


# how long a stopping serve spends storing hand-overs, of its stop budget (worker_pool)
HAND_OVER_S = 2.0


def hand_over(recs: list) -> set:
    """A release's restart, once the workers are dead: store each KernelBox run of ``recs`` (the
    open records of their in-flight journals) on the record of the pending run it belongs to ->
    the submission ids stored. The shutdown leaves those running for the next serve and cancels
    the rest. Only a run whose id a caller holds has a record, so only such a run is handed over;
    a record that cannot be written, or not within HAND_OVER_S in all (the stop budget also has to
    cover the cancels), hands nothing over."""
    by_sid = {r["sid"]: r for r in recs}
    kept: set = set()
    with REGISTRY._lock:
        entries = [(e, set(e.aliases)) for e in REGISTRY._entries.values()]
    end = time.monotonic() + HAND_OVER_S
    for e, aliases in entries:
        # every id the run has had: its aliases, its batch's, and those its record last named
        ids = aliases | set(e.batch_ids()) | set(e.job_key[2] if e.job_key else ())
        # only a run that holds one of these KernelBox runs costs a record write
        how = _resume_of(e)
        if (e.data_dir is None or not e.shown or not ids & set(by_sid) or how is None
                or time.monotonic() > end):
            continue                            # not handed over: its run is cancelled as before
        # under the run's own lock, which its record's writers hold: none of them writes the
        # record again once it is handed over, or the write would drop the hand-over
        if not e.job_lock.acquire(timeout=0.5):
            continue
        try:
            with e.writer.writing_to(e.data_dir, [e]) as writable:
                took = run_jobs.hand_over(e.data_dir, e.name, e.id, by_sid, ids=ids,
                                          resume=how) if writable else set()
            e.handed_over = bool(took)
            kept.update(took)
        except Exception as exc:
            log.warning("run records: run %s was not handed over (%s: %s); its KernelBox run "
                        "is cancelled", e.id, type(exc).__name__, saved_endpoint.redact_text(str(exc)))
        finally:
            e.job_lock.release()
    return kept


def resume(server, rows: list, opening: int) -> None:
    """At a serve's start: run again each pending run the last serve handed over (run_jobs.sweep's
    adopted records), under the same run id and actor, so that its op collects its KernelBox run
    by its id instead of sending it (kbox_client.resuming). A caller's run_status and run_result
    go on answering for the id it holds. A run that cannot be resumed, or whose op ends without a
    result, is recorded failed and the runs it was handed are cancelled: never sent again.
    ``opening``: the store's opening the serve started on, which its own thread takes before it starts
    this one, so a resume that starts late cannot take a later serve's."""
    for row in rows:
        try:
            # it takes the run's family on the store, on a thread of the serve's start: once that serve
            # has stopped, the record stays handed over for the next process's start to resume. A
            # later serve of this process skips it, because its owner is this process (run_jobs._kill_orphans)
            with WRITER.writing_since(server.data_dir, opening) as writable:
                if not writable:
                    return
                e, context = _adopt(server, row)
        except Exception as exc:
            _drop_follow_snapshot(server, row.get("resume"))
            log.warning("run records: run %s was not resumed (%s: %s)", row.get("run_id"),
                        type(exc).__name__, saved_endpoint.redact_text(str(exc)))
            now = time.time_ns()
            words = saved_endpoint.redact_text(
                f"the serve restarted while this run was {run_jobs.was(row)}, and it could not be "
                f"resumed ({type(exc).__name__}: {exc})")
            dead = dict(row, state="failed", code=run_jobs.KILLED, resume=None, ended_ns=now,
                        updated_ns=now, owner=run_jobs.owner(), error=words[:run_jobs.ERROR_MAX])
            try:
                with WRITER.writing_since(server.data_dir, opening) as writable:
                    if writable:
                        run_jobs.put(server.data_dir, [dead])
            except Exception as exc2:           # the next start's sweep settles it
                log.warning("run records: run %s could not be recorded failed (%s: %s)",
                            row.get("run_id"), type(exc2).__name__, saved_endpoint.redact_text(str(exc2)))
            run_jobs.cancel_handed(server.data_dir, [dead], opening)
            continue

        def go(e=e, context=context):
            _run_entry(server, e, context)
            # not while this serve stops: its shutdown cancels the run from the worker's journal,
            # or hands it over again at a release's restart, and that happens after this thread
            # sees its op end (a cancel here raced the hand-over and lost the press)
            if e.writer.stores.get(e.data_dir) is not None or not e.writer.takes(e):
                return
            # also when it finished without a batch signal: a collected run signals its id
            # (op_runner counts it in ``batches``), so the handed-over runs were never collected.
            # Either way the stored record still names them (_job_record), so a cancel KernelBox
            # does not answer is sent again at the next start (run_jobs.sweep).
            if e.state() != "finished" or not e.admit().get("batches"):
                run_jobs.cancel_handed(e.data_dir, [_job_record(e, time.time())], e.store_opening)
            # a follow job removes its snapshot itself; a dispatch that refused before it leaves it here
            _drop_follow_snapshot(server, e.resume)
        threading.Thread(target=go, daemon=True, name=f"run-resume-{e.id}").start()


def _drop_follow_snapshot(server, how) -> None:
    """Remove the snapshot a handed-over run in its follow job was to resume from (``how``: its ``resume``)."""
    from . import run_snapshots
    follow = how.get("follow") if isinstance(how, dict) else None
    if isinstance(follow, dict):
        run_snapshots.remove(getattr(server, "workdir", None), follow.get("path"))


def _handed_follow(how: dict, handover: list) -> Optional[dict]:
    """The follow job's FOLLOW_KEY of a handed-over run whose submit was done (run_follow.py), with the journal record
    of its batch, or None for a run its op runs again."""
    follow = how.get("follow")
    if not isinstance(follow, dict):
        return None
    rec = next((r for r in handover or () if isinstance(r, dict) and r.get("sid") == follow.get("sid")), None)
    if rec is None:
        raise RuntimeError("its batch was not handed over with its snapshot")
    return dict(follow, journal=rec)


def _adopt(server, row: dict):
    """``(entry, request)`` for a handed-over record: the run as its first serve held it. The entry
    keeps the record's journal records as stored, with each URL as its endpoint_id, and the op gets
    them with their URLs back from this serve's configuration, in memory only (run_jobs.live_runs)."""
    from .. import items
    from .op_kernels import kernels_of
    from .request_context import DispatchRequest
    how = row["resume"]
    runs = run_jobs.live_runs(row["handover"])
    e = _Entry(row["actor"], row.get("name"), row.get("kind") or "sassrun")
    e.id, e.body = row["run_id"], how["body"]
    e.aliases = set(row.get("ids") or []) | {e.id}
    e.handed = row.get("public_id") or e.id
    e.shown = {"id": e.handed, **(row.get("shown") or {})}
    e.handover, e.resume = row["handover"], how
    e.wall0 = (row.get("submitted_ns") or time.time_ns()) / 1e9
    e.t0 = time.monotonic() - max(0.0, time.time() - e.wall0)
    e.pinned = False
    e.reply_decided.set()                   # its caller already holds the id
    names = kernels_of(e.op, e.body, data_dir=server.data_dir, workdir=server.workdir, actor=e.actor)
    with items.family.hold(server.data_dir, names, what="resume a pending run"):
        home = run_jobs._kernel(e.name)
        if not (items.family.kernel_ok(home) and items.heads.alive(server.data_dir, home)):
            raise RuntimeError(f"its kernel {home!r} is gone")
        e.keep_records_in(server.data_dir)
        e.family_loan = items.family.lend("pending run and its final record")
    context = DispatchRequest(actor=e.actor, queued_run=True, lane_seq=next(ARRIVAL),
                              resume={"runs": runs, "digests": how["digests"],
                                      "placements": how.get("placements") or {}},
                              follow=_handed_follow(how, runs),
                              **{k: v for k, v in (how.get("request") or {}).items()
                                 if k in _RESUME_FACTS})
    e.context = context
    if not REGISTRY.adopt(e):
        e.family_loan.close()
        raise RuntimeError(f"{MAX_ENTRIES} runs are already waiting on this serve")
    try:
        e.writer.watch_entry(e)
        _reserve_lanes(server, e.op, e.body, context)
    except BaseException:
        # nothing runs: no entry is left to answer for the run or to hold a release's drain
        REGISTRY.drop(e)
        with e.writer.lock:
            e.writer.unwatch(e)
        e.family_loan.close()
        raise
    return e, context


def going(match) -> list:
    """The ids of the runs ``match(entry)`` selects that are still going."""
    with REGISTRY._lock:
        return sorted(e.id for e in REGISTRY._entries.values() if match(e) and not e.done.is_set())


def pending_run_of(admission) -> Optional[str]:
    """The id its caller holds of the pending run still going whose request ``admission`` is (its dispatch's
    admission record, which the run's lane run carries), or None for any other request."""
    if not isinstance(admission, dict):
        return None
    with REGISTRY._lock:
        for e in REGISTRY._entries.values():
            if e.admit() is admission and not e.done.is_set():
                return e.public_id()
    return None


def forget_finished(match) -> None:
    """Stop recording the runs ``match(entry)`` selects and forget the finished ones, after any
    record pass under way, so none writes a deleted kernel back or answers its old id."""
    with WRITER.pass_lock:
        with WRITER.lock:
            for e in [e for e in WRITER.watch.values() if match(e)]:
                WRITER.unwatch(e)
        with REGISTRY._lock:
            for e in [e for e in REGISTRY._entries.values() if match(e) and e.done.is_set()]:
                REGISTRY._forget_locked(e)


def reopen_jobs(data_dir: str) -> None:
    WRITER.reopen(data_dir)


def flush_jobs(timeout: float = 10.0) -> bool:
    return WRITER.transition(timeout=timeout)


# ops that take ``wait_s``: a profile outlived a client's timeout at 65 s, a
# 10K-row ktime builds for 3-8 minutes, a big kernel's check can pass 60 s, and a
# bench_pair is a run of two kernels
WAIT_OPS = ("sassrun", "profile", "ktime", "bench_pair", "climb")


def _reserve_lanes(server, op, body, request) -> None:
    """Publish a pending run's queue tickets on its submitting thread, before replying."""
    if not hasattr(server, "_request_lanes"):        # a dispatcher double owns no lanes
        return
    from .lanes import _RUN_LANE_SUFFIX, lane_order
    _, keys = server._request_lanes(op, body, request)
    keys = sorted(set(keys), key=lane_order)
    if len(keys) > 1 and keys[0].endswith(_RUN_LANE_SUFFIX):
        # a run's place is in its kernel's #run slot alone: a ticket on the write lane would stand at the
        # head of that lane's queue, and hold every other op of the kernel, while the run waits for the slot
        keys = keys[:1]
    lanes = [server.lane_by_key(k) for k in keys]
    with server._lanes_lock:
        # Numbering and publication are one transition even for concurrent submitters.
        request.lane_seq = next(ARRIVAL)
        request.lane_tickets = [(ln, [request.lane_seq]) for ln in lanes]
        for ln, entry in request.lane_tickets:
            q = ln.setdefault("queue", [])
            q.append(entry)
            q.sort(key=lambda e: e[0])


def release_lane_tickets(server, request, keep=()) -> None:
    """Drop unused reservations after routing, or every remaining ticket when dispatch ends."""
    from .lanes import _lane_queue_leave
    tickets = request.lane_tickets or []
    request.lane_tickets = [(ln, e) for ln, e in tickets if ln["key"] in keep]
    for ln, entry in tickets:
        if ln["key"] not in keep:
            _lane_queue_leave(server, ln, entry)


def _run_entry(server, e: _Entry, context) -> None:
    """A pending run's thread: dispatch its op, keep the reply, and write its final record before
    its scheduling lease is released."""
    import contextlib
    from .. import items
    lease = e.family_loan.adopted() if e.family_loan is not None else contextlib.nullcontext()
    with lease:
        try:
            # a copy: the dispatch pops its transport keys (cancel_id, req_id), and e.body is the request
            # a hand-over stores, whose resumed run must still answer to the press's cancel_id
            res = server.dispatch(e.op, dict(e.body), context)
        except BaseException as exc:
            res = (500,{'ok':False,'stage':'internal','error':f'{type(exc).__name__}: {exc}'})
        finally:
            release_lane_tickets(server, context)
        e.result = res
        # a run the shutdown cancelled is no failure of its own: a read answers it pending (_held)
        e.stopped_by_shutdown = isinstance(res[1], dict) and res[1].get("cancelled_by") == "shutdown"
        e.t_done = time.monotonic()
        e.done.set()
        e.reply_decided.wait()
        # The final record lands before the continuous scheduling lease is released.
        with e.writer.pass_lock, e.job_lock:
            recorded = False
            writing = False
            try:
                if e.data_dir is not None and e.shown and not e.handed_over:
                    rec = _job_record(e,time.time())
                    # a run its serve's shutdown cancelled keeps the record's last state
                    if not (e.writer.stores.get(e.data_dir) == "closing" and rec["state"] == "cancelled"):
                        with e.writer.writing_to(e.data_dir, [e]) as kept:
                            if kept:
                                writing = True
                                refused = run_jobs.put(e.data_dir,[rec],busy_ms=JOB_CLOSE_BUSY_MS)
                                writing = False
                                if refused:
                                    raise RuntimeError(next(iter(refused.values())))
                                recorded = True
                                with e.writer.lock:
                                    e.job_key, e.job_at = _record_key(rec), time.monotonic()
                                    if e.writer.covered(e, e.job_key):
                                        e.writer.unwatch(e)
            except Exception as exc:
                if writing and e.writer.takes(e):
                    # Keep the original family through a retry; a fresh lease on a
                    # later kernel with the same name would not authorize this record.
                    e.retry_loan = items.family.lend('retry a pending-run final record')
                    e.writer.watch_entry(e)
                else:
                    e.job_broken = True
                if isinstance(e.result[1],dict):
                    e.result[1].setdefault('warnings',[]).append(f'the pending-run record could not be saved: {type(exc).__name__}: {exc}')
            finally:
                e.job_closed = e.retry_loan is None
                if not recorded and e.retry_loan is None:
                    with e.writer.lock:
                        e.writer.unwatch(e)
        e.writer.wake.set()


def dispatch(server, body: dict, op: str = "sassrun", *, context) -> Tuple[int, dict]:
    wait, refusal = parse_wait(body)
    if refusal is not None:
        return refusal
    body = {k: v for k, v in body.items() if k != "wait_s"}
    import contextlib
    from .. import items
    from .validate import _req_name
    # the sanitized name, as the run's op and run_jobs read it and kernel_delete compares it
    raw = body.get("name")
    e = _Entry(context.actor, _req_name(body)[0] if isinstance(raw, str) and raw else None, op)
    # bare dispatcher doubles keep no record
    if isinstance(getattr(server, "data_dir", None), str) \
            and isinstance(getattr(server, "workdir", None), str):
        from .op_kernels import kernels_of
        names = kernels_of(op,body,data_dir=server.data_dir,workdir=server.workdir,actor=context.actor)
        with items.family.hold(server.data_dir,names,what='schedule a pending run'):
            # A run of a kernel that is not here keeps no record, because no kernel holds it.
            home = run_jobs._kernel(e.name)
            if items.family.kernel_ok(home) and items.heads.alive(server.data_dir, home):
                e.keep_records_in(server.data_dir)
            e.family_loan = items.family.lend('pending run and its final record')
    # arrival order is taken on the submitting thread, before spawning
    pending_context = context.fork_pending(lane_seq=next(ARRIVAL))
    e.context = pending_context
    if op == "ktime":
        from .validate import request_placement_wait
        pre = server.ktime_budget(
            {k: v for k, v in body.items() if k != "_ktime_deadline"},
            placement_wait_s=request_placement_wait(body, pending_context))
        if pre[2] is not None:
            return pre[2]
        pending_context.ktime_pre = pre
        e.deadline = pre[1]
    e.body = body
    ctx = contextvars.copy_context()

    from .principal import one_person
    refused = REGISTRY.admit(e, shared=not one_person(server))
    if refused is not None:
        if e.family_loan is not None:
            e.family_loan.close()
        if refused == "yours":
            return 429, {"ok": False, "stage": "busy", "code": "too_many_runs", "per_person": True,
                         "error": f"you already have {MAX_PER_PERSON} runs waiting on this serve, the "
                                  "most one person may have; collect some (run_result) or retry when "
                                  "they are done",
                         "hint": "run_status {id} says where each one is"}
        return 429, {"ok": False, "stage": "busy", "code": "too_many_runs",
                     "error": f"{MAX_ENTRIES} runs are already waiting on this "
                              "serve; collect some (run_result) or retry "
                              "when they are done",
                     "hint": "run_status {id} says where each one is"}
    try:
        _reserve_lanes(server, op, body, pending_context)
        threading.Thread(target=ctx.run, args=(_run_entry, server, e, pending_context), daemon=True,
                         name=f"run-wait-{e.id}").start()
    except BaseException as exc:
        # nothing runs: free the slot now, not in 24 h
        REGISTRY.drop(e)
        release_lane_tickets(server, pending_context)
        if e.family_loan is not None:
            e.family_loan.close()
        return 503, {"ok": False, "stage": "internal", "code": "run_not_started",
                     "error": f"the run could not start ({type(exc).__name__}: "
                              f"{exc}); nothing was dispatched",
                     "hint": "retry in a moment"}
    note = wait_note(wait)
    try:
        # A wait of 0 always answers pending, a run already done too, so its reply is recorded and read by its id:
        # the personal front relays a press it queued so, and keeps nothing large (queued_presses.py).
        if wait > 0 and _done_within(e, wait):
            REGISTRY.drop(e)
            code, payload = _finished(e)
            if note and isinstance(payload, dict):
                payload.setdefault("wait_note", note)
            return code, payload
        payload = _pending_payload(e)
        if note:
            payload.setdefault("wait_note", note)
        # the id goes out: from here the run is recorded
        e.writer.wait_recorded(e, payload)
        return 200, payload
    finally:
        e.reply_decided.set()
        e.pinned = False


#: how often a request waiting for its run's reply looks whether the run waits for a place (:func:`_done_within`)
LINE_LOOK_S = 0.25


def _done_within(e: _Entry, wait: float) -> bool:
    """Whether run ``e`` finished within ``wait`` s, its request waiting for it, which stops waiting as soon as the
    run waits for a place in the GPU line for all people (:func:`line_wait_of`): the request then answers pending.
    Such a run only sleeps between sends, for up to minutes, while its open request kept the personal front's room
    and thread (people.py); answered pending, it keeps them no longer (Registry.working)."""
    end = time.monotonic() + wait
    while True:
        left = end - time.monotonic()
        if left <= 0:
            return e.done.is_set()
        if e.done.wait(min(left, LINE_LOOK_S)):
            return True
        if line_wait_of(e.admit()) is not None:
            return False


def _finished(e: _Entry) -> Tuple[int, dict]:
    """A copy of the run's reply, with any resubmission said first."""
    code, payload = e.result or (500, {"ok": False, "stage": "internal",
                                       "error": "the run left no answer"})
    payload = copy.deepcopy(payload) if isinstance(payload, dict) else payload
    note = _resubmit_note(e)
    if note and isinstance(payload, dict):
        payload.setdefault("note", note)
    return code, payload


def _resubmit_note(e: _Entry) -> Optional[str]:
    lost = e.batch().get("lost_ids")
    if isinstance(lost, list) and lost:
        from ..kbox_shapes import RESUBMITTED
        return (f"{RESUBMITTED}: KernelBox lost id {lost[0]}, "
                "so the run went out again")
    return None


def _queue_of(b: dict) -> Optional[dict]:
    q = b.get("gpu_queue")
    if not isinstance(q, dict):
        return None
    out = {k: q[k] for k in ("waiting", "active_count") if k in q}
    return out or None


def _status_core(e: _Entry) -> dict:
    b = e.batch()                       # one snapshot: the id handed out
    REGISTRY.note_aliases(e, b)         # is the one registered
    pid = e.public_id(b)
    # a run the shutdown stopped is no cancel of its own: the next serve takes it up or says killed_by_restart
    state = "restarting" if e.stopped_by_shutdown else e.state()
    out = {"id": pid, "state": state,
           "elapsed_s": round(((e.t_done or time.monotonic()) - e.t0), 1)}
    sid = e.submission_id(b)
    if sid is not None and sid != pid:
        # KernelBox's current id also names the job
        out["submission_id"] = sid
    q = _queue_of(b)
    if q:
        out["queue"] = q
    m = b.get("modal")
    if isinstance(m, dict) and isinstance(m.get("backlog"), int):
        out["queue_position"] = m["backlog"]
        if m["backlog"] and not e.done.is_set():
            out["queue_note"] = QUEUE_NOTE
    if not e.done.is_set():
        line = line_wait_of(e.admit())
        if line is not None:
            # how many runs are in the GPU line for all people, never whose
            out["line_wait"] = {"runs": line["runs"], "waited_s": line["waited_s"]}
        if state == "gpu_importing":
            out["note"] = GPU_IMPORTING_WORDS.format(
                message=str(b.get("message") or "GPU image is still importing"), id=pid)
        elif state.split(":")[0] in _QUEUED:
            out["note"] = BUSY_WORDS.format(id=pid)
        elif state in _UNKNOWN_PLACEMENT:
            out["note"] = STARTING_WORDS.format(id=pid)
        elif state == PERSISTING:
            out["note"] = PERSISTING_WORDS.format(status=b.get("status"), id=pid)
        gpu_wait = gpu_wait_of(b)
        if gpu_wait is not None:
            out["gpu_wait"] = gpu_wait
            if gpu_wait.get("slow"):
                out["note"] = _gpu_wait_note(gpu_wait, e.name)
                out["placement_note"] = placement_note(e.op, b.get("placement"))
    note = _resubmit_note(e)
    if note:
        out["resubmitted"] = note
    if e.deadline is not None:
        out["deadline"] = e.deadline
    if not e.done.is_set():
        prog = _own_progress(e)
        if prog:
            out["progress"] = prog
    dl = e.admit().get("default_launch")
    if isinstance(dl, dict):
        # the op runs the built-in default launch (run.signal_default_launch)
        from .run import default_launch_warning
        out = {"warning": default_launch_warning(
                   dl, "ran" if e.done.is_set() else "pending"),
               **out, "default_launch": dl}
    return out


def _own_progress(e: _Entry) -> Optional[str]:
    """This request's own phase from its pending row (``LiveServer._note_progress``),
    or "queued" with the row's words while it waits for its lane; never the
    lane's progress, which belongs to whichever op runs there."""
    adm = e.admit()
    rec = adm.get("progress")
    if isinstance(rec, dict) and rec.get("stage"):
        sub = rec.get("sub")
        return f"{rec['stage']}: {sub}" if sub else str(rec["stage"])
    stage = adm.get("stage")
    if stage == "running":
        return "running"
    return "queued" + (f" ({stage})" if isinstance(stage, str) and stage
                       else "")


def _pending_payload(e: _Entry) -> dict:
    core = _status_core(e)
    pid = core["id"]
    if e.handed is None:
        e.handed = pid
    return {"ok": True, "stage": "pending", "pending": True, **core,
            "hint": f'run_result {{"id": "{pid}", "wait_s": 45}} waits up to 45 s and returns the '
                    "run's reply as soon as it is done; run_status "
                    f'{{"id": "{pid}"}} says where it is'}


def _entry_for(cfg, body: dict):
    """``(entry, None, None)``, ``(None, record, None)`` for a run only the store
    recorded (serve/run_jobs.py), or ``(None, None, refusal)``."""
    rid = body.get("id")
    if not isinstance(rid, str) or not rid or len(rid) > 128:
        return None, None, (400, {"ok": False, "stage": "request",
                                  "code": "bad_request",
                                  "error": "'id' (the id a pending run answered) "
                                           "is required"})
    actor = getattr(cfg, "actor", "unknown")
    e = REGISTRY.find(rid, actor)
    if e is not None:
        return e, None, None
    data_dir, workdir = getattr(cfg, "data_dir", None), getattr(cfg, "workdir", None)
    if isinstance(data_dir, str) and isinstance(workdir, str):
        try:
            rec = run_jobs.find(data_dir, workdir, rid, actor)
        except Exception as exc:
            return None, None, (503, {
                "ok": False, "stage": "store", "code": "run_record_unreadable",
                "error": f"run {rid!r} is not in this serve's memory, and its stored "
                         f"record could not be read ({type(exc).__name__}: {exc})",
                "hint": UNKNOWN_HINT})
        if rec is not None:
            return None, rec, None
    return None, None, (404, {"ok": False, "stage": "request",
                              "code": "unknown_run_id",
                              "error": UNKNOWN_ID.format(id=rid),
                              "hint": UNKNOWN_HINT})


def _runs_of_kernel(cfg, body: dict) -> Tuple[int, dict]:
    """``run_status {name}``: the caller's own runs of that kernel that answered pending and
    whose reply nobody has read yet, oldest first, so a reloaded page can show and collect its
    presses. Each row has what the page needs to show one again: its id, op, function, the
    press's cancel_id, patch_id, bench, compare and ref, and where it is."""
    from .validate import _req_name
    name, refusal = _req_name(body)
    if refusal is not None:
        return refusal
    actor = getattr(cfg, "actor", "unknown")
    runs = []
    for e in REGISTRY.of_kernel(actor, name):
        sent = e.body if isinstance(e.body, dict) else {}
        row = {"done": not _still_pending(e), **_status_core(e), "op": e.op}
        # what the press ran, which a page labels it with: the patch, the timing and what it compared against
        row.update({k: sent[k] for k in ("function", "cancel_id", "patch_id", "bench", "compare", "ref")
                    if k in sent})
        runs.append(row)
    return 200, {"ok": True, "name": name, "runs": runs}


def op_run_status(cfg, body: dict) -> Tuple[int, dict]:
    """Where a pending run is: state, elapsed, the GPU queue, the batch's
    recent states. With a kernel ``name`` and no ``id``: the caller's runs of
    that kernel still to be read (:func:`_runs_of_kernel`)."""
    wait, refusal = _read_wait_s(body)
    if refusal is not None:
        return refusal
    if "id" not in body and "name" in body:
        return _runs_of_kernel(cfg, body)
    e, rec, refusal = _entry_for(cfg, body)
    if refusal is not None:
        return refusal
    e, rec, note, refusal = _wait(cfg, body, e, rec, wait)
    if refusal is not None:
        return refusal
    if e is None:
        code, out = run_jobs.status_reply(rec)
        _say_wait(out, note)
        return code, out
    out = {"ok": True, "done": not _still_pending(e), **_status_core(e)}
    if e.stopped_by_shutdown:
        note = READ_WAIT_RESTARTING
    _say_wait(out, note)
    e.writer.wait_recorded(e, out)
    b = e.batch()
    hist = b.get("history")
    if isinstance(hist, list) and hist:
        out["history"] = [{k: h.get(k) for k in ("state", "t_s") if k in h}
                          for h in hist[-HISTORY_SHOWN:] if isinstance(h, dict)]
    if isinstance(b.get("in_state_s"), (int, float)):
        out["in_state_s"] = b["in_state_s"]
    if e.name:
        out["name"] = e.name
    pid = out["id"]
    out["hint"] = (f'run_result {{"id": "{pid}"}} returns the reply'
                   if out["done"] else
                   f'run_result {{"id": "{pid}", "wait_s": 45}} waits up to 45 s for the reply')
    return 200, out


def op_run_result(cfg, body: dict) -> Tuple[int, dict]:
    """The reply ``run`` gives when done (the same object on every call),
    or the pending reply while the run goes on."""
    wait, refusal = _read_wait_s(body)
    if refusal is not None:
        return refusal
    e, rec, refusal = _entry_for(cfg, body)
    if refusal is not None:
        return refusal
    e, rec, note, refusal = _wait(cfg, body, e, rec, wait)
    if refusal is not None:
        return refusal
    if e is None:
        code, payload = run_jobs.result_reply(rec)
        _say_wait(payload, note)
        return code, payload
    if _still_pending(e):
        payload = _pending_payload(e)
        _say_wait(payload, READ_WAIT_RESTARTING if e.stopped_by_shutdown else note)
        e.writer.wait_recorded(e, payload)
        return 200, payload
    REGISTRY.mark_collected(e)
    return _finished(e)
