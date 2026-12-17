"""The GPU calls themselves: call_throttled, which waits out KernelBox's rate limits, the wait for a place
in the GPU line for all people, run_cubin_batch and its submit-and-poll path, the hand-over of a batch to
a follow job or to a serve that restarted, run_cubin, run_harness and profile_cubin, their signals to the
serve and the dispatch hooks. kbox_client.py re-exports every name here.

Tests patch names on kbox_client.py, so the code here reads each name a test patches (among them
``call_throttled``, ``run_cubin_batch``, the line's and the polls' waits, ``_OP_LINE`` and the ``time``
module) and each name kbox_client.py keeps (``_log``, ``_KEEP_WARM_S`` and ``_GPU_TALLY``) through
:func:`_kc` when it runs.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import hashlib
import json
import random
import re
import threading
from typing import Any, List, Optional, Tuple

from rsi_core import forksafe, mcp as _mcp, serve_mode as _serve_mode, wire as _wire
from rsi_core.mcp import KboxMcpError

from . import operation_budget as budget_clock, public_gpu, saved_endpoint
from .kbox_answers import _TOOLS_RETRY_S, _probe_lock, _refuse_malformed_caps, _set_listing_error
from .kbox_blobs import _check_echo, _transform_echo, _transform_out, check_staging_capacity
from .kbox_policy import (_PLACEMENT_REFUSED_RE, _QUEUE_CREDIT, _RUN_SEND_HEARD, _RUN_SENDS, _SESSION_OPT,
                          _PlacementRefused, _drop_unsendable_advice, _inline_off, _note_storeless_refusal,
                          _placement_plan, _placement_wait_taken, _scrub_unsendable, _server_mode,
                          _with_priority, _with_whole_step, keep_warm_s_error,
                          placement_wait)
from .kbox_shapes import (DISPATCH_DEADLINE_FALLBACK_S, LINE_RAN, LINE_WAITED, _ASYNC_DEADLINE_KEY,
                          _ASYNC_PLACEMENT_KEY, _DEADLINE_KEY, _ENVELOPE_TIMING_KEYS, _NO_SUBMIT_RE,
                          _PLACEMENT_KEY, _SIGNAL_HISTORY, _SIGNAL_KEYS, _SUBMISSION_KEY, _TASK_TIMEOUT_KEY,
                          _LostSubmission, _NoSubmitTool, _is_dropped, _is_lost, _placed_after_s, _positive,
                          batch_timing, line_full_count, mode_refusal, place_refusal,
                          storeless_refusal as _says_storeless)


def _kc():
    """kbox_client.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import kbox_client
    return kbox_client


def dispatch_deadline_s(request_timeout_s=None, *, polled: bool = False,
                        placement_wait_s: Optional[float] = None) -> Tuple[float, str]:
    """``(seconds, source)``: how long KernelBox may take to answer one GPU dispatch, from
    the cached capabilities (never fetched). KernelBox's rule is ``max(submission_timeout_s,
    task) + placement_s``; in order: the dispatch's own ``request_timeout_s`` (``request``),
    the server's ``dispatch_deadline_s`` (``server``), the rule over the parts (``config``),
    else ``DISPATCH_DEADLINE_FALLBACK_S`` (``fallback``). A ``polled`` dispatch (a
    submit_cubin_batch job) takes the server's ``async_dispatch_deadline_s`` first, its own wait
    for a placement, moved by the job's ``placement_wait_s`` (``placement_wait_s``, else this
    thread's :func:`placement_wait`) where the server takes it; a server that does not say it gets
    the rule above. A caller that must outlast KernelBox's answer adds its margin."""
    try:
        caps = _kc()._caps_peek()
    except Exception:                       # noqa: BLE001 — never fatal
        caps = {}
    d = _positive(caps.get(_ASYNC_DEADLINE_KEY)) if polled else None
    if d is not None:
        asked = placement_wait() if placement_wait_s is None else placement_wait_s
        if _positive(asked) is not None and _placement_wait_taken(caps):
            # the server's deadline holds its own allowance, which the job's replaces
            d = max(0.0, d - (_positive(caps.get(_ASYNC_PLACEMENT_KEY)) or 0.0)) + float(asked)
        return d, "server"
    sub_s = _positive(caps.get(_SUBMISSION_KEY))
    place = _positive(caps.get(_PLACEMENT_KEY)) or 0.0
    req = _positive(request_timeout_s)
    if req is not None and sub_s is not None:
        return max(req, sub_s) + place, "request"
    d = _positive(caps.get(_DEADLINE_KEY))
    if d is not None:
        return d, "server"
    task = _positive(caps.get(_TASK_TIMEOUT_KEY))
    if task is not None:
        return max(task, sub_s or 0.0, req or 0.0) + place, "config"
    return DISPATCH_DEADLINE_FALLBACK_S, "fallback"


def _gpu_wait_s(request_timeout_s=None, *, polled: bool = False,
                placement_wait_s: Optional[float] = None) -> float:
    """How long this client waits for one GPU dispatch (``polled``: a submit_cubin_batch job)
    when its caller names no timeout: the server's deadline plus a margin, else
    ``call_timeout_s``. Only this client's patience, never a request arg; no round trip on the
    run path."""
    deadline, source = _kc().dispatch_deadline_s(request_timeout_s, polled=polled,
                                           placement_wait_s=placement_wait_s)
    # an unknown deadline waits the default (a cold cache never probes)
    return _mcp.call_timeout_for_task_s(None if source == "fallback" else deadline, None)


# the server's rate-limit denials, for GPU and for storage requests: one agent's or sub-client's own
# bucket, and the token-wide one that counts all of an agent's sub-clients together. Each is matched
# in full so an error merely mentioning "Rate limit" is never retried (a retry after real execution
# would double the cost).
_RATE_LIMIT_RE = re.compile(
    r"(?:Token-wide |Storage )?[Rr]ate limit exceeded for agent '[^']*'"
    r"(?: \((?:token-wide, )?all of its sub-clients together\))?\. "
    r"Retry after ([0-9.]+)s\. Limit: \d+ (?:GPU|storage) requests/min")
_THROTTLE_ATTEMPTS = 4          # total call() attempts, not extra retries
_THROTTLE_BUDGET_S = 60.0       # cumulative sleep cap across the attempts
# retry_after is printed rounded, so sleeping it alone can wake before the refill
_THROTTLE_MARGIN_S = 0.5


_RETRY_CHECK = contextvars.ContextVar("kbox_retry_check", default=None)


@contextlib.contextmanager
def check_before_retry(check):
    """Keep a caller's cancellation check local to its GPU sends, including a probe."""
    token = _RETRY_CHECK.set(check)
    try:
        yield
    finally:
        _RETRY_CHECK.reset(token)


def call_throttled(tool: str, args: dict, *, timeout_s=None, send_by: Optional[float] = None,
                   deadline: Optional[float] = None) -> dict:
    """``call`` with KernelBox's rate limits waited out (retry_after + 0.5 s, up to 4
    attempts or 60 s of sleep), then the limiter's error. ``send_by``: a send after a refusal for a place in
    the GPU line for all people (:func:`waiting_for_a_place`) goes only with LINE_SEND_MIN_S left before that
    monotonic time, after any rate-limit wait too, and raises :class:`_LineWaitOver` instead, with nothing
    sent. ``deadline``: the monotonic time no attempt runs past (``mcp.call``'s), so an attempt after a
    rate-limit wait gets only what is left. For the blob
    tools and the run/profile dispatches; admin tools stay on plain ``call``. In a private
    workspace each attempt at a run (:data:`_RUN_SENDS`) first checks the mode fact
    (:func:`_require_storeless_server`), which a send after a refusal makes only with time left, and
    asks for at most the time left. Inside a :func:`_hearing_run_send` block a run hands the block's
    hook to ``call`` as ``before_send``."""
    slept = 0.0
    attempts = 1
    while True:
        if send_by is not None and send_by - _kc().time.monotonic() < _kc().LINE_SEND_MIN_S:
            raise _LineWaitOver()
        if tool in _RUN_SENDS:
            if _handed_left():
                # every send path collects its handed-over run first (_take_handed); one that
                # reaches here would run the press a second time
                raise KboxMcpError(
                    "mcp-tool", f"the serve restarted while this run waited at KernelBox (id "
                    f"{_handed_left()[0]['sid']}), and its result could not be collected through "
                    f"{tool}, so nothing was sent again",
                    hint="Run it again.", detail={"handed_ids": [r["sid"] for r in _handed_left()]})
            # before every attempt: a retry is a send too
            _kc()._require_storeless_server(None if send_by is None else send_by - _kc().LINE_SEND_MIN_S)
            if send_by is not None and send_by - _kc().time.monotonic() < _kc().LINE_SEND_MIN_S:
                raise _LineWaitOver()
            # A rate-limit or mode wait can outlast the caller even on an admission retry.
            if (attempts > 1 or send_by is not None) and (check := _RETRY_CHECK.get()) is not None:
                check()
        sent_to = _kc()._selected_url()               # a refusal is noted only if it is still selected after
        hook = _RUN_SEND_HEARD.get() if tool in _RUN_SENDS else None
        # only a run inside a _hearing_run_send block passes before_send
        heard = {} if hook is None else {"before_send": functools.partial(hook.fire, sent_to)}
        try:
            if deadline is None:
                # every call but a send after a refusal for a place keeps the plain call it always made
                return _mcp.call(tool, args, timeout_s=timeout_s, **heard)
            return _mcp.call(tool, args, timeout_s=timeout_s, deadline=deadline, **heard)
        except KboxMcpError as e:
            text = str(e)
            words = f"{text} {getattr(e, 'hint', None) or ''}"
            if mode_refusal(words):
                # KernelBox's mode is no longer the one the cached answer named (it restarted in
                # the other mode on this endpoint): the next call asks it again
                gen = _kc().forget_caps()
                if _says_storeless(words) and not _serve_mode.remote_keep_nothing() \
                        and not _mcp.relayed():
                    # the refusal says the server is storeless: noted, so the next check goes inline
                    # without an ask, also where it would not ask (an endpoint off this host)
                    _note_storeless_refusal(sent_to, gen)
                raise
            m = _RATE_LIMIT_RE.search(text)
            if m and attempts < _THROTTLE_ATTEMPTS:
                delay = float(m.group(1)) + _kc()._THROTTLE_MARGIN_S
                if slept + delay > _THROTTLE_BUDGET_S:
                    raise
                if send_by is not None and _kc().time.monotonic() + delay > send_by - _kc().LINE_SEND_MIN_S:
                    raise _LineWaitOver() from e
                budget_clock.sleep(delay)
                slept += delay
                attempts += 1
                continue
            raise


# batch_result long-poll: the server answers at the job's end or after this wait,
# which grows each poll
_BATCH_POLL_WAIT_S = 1.0
_BATCH_POLL_WAIT_MAX_S = 3.0
_BATCH_POLL_GROWTH = 1.15
# a caller with no live progress waits longer per poll (under KernelBox's 30 s cap)
_BATCH_QUIET_WAIT_MAX_S = 15.0
# KernelBox's cap on one batch_result wait
_BATCH_RESULT_WAIT_MAX_S = 30.0
# a server that does not know batch_result's wait_s refuses the argument itself
_WAIT_REFUSED_RE = re.compile(r"wait_s\W[\s\S]{0,80}(?:[Ee]xtra inputs|[Uu]nexpected|unknown)"
                              r"|(?:[Uu]nexpected|unknown)[\s\S]{0,80}\bwait_s\b")


# statuses before a GPU: queue time, which queue credit does not charge to the deadline
_UNPLACED = frozenset(("queued", "queued_on_modal", "starting",
                       "gpu_importing"))    # the GPU app still importing its image
_PLACED = frozenset(("running", "collecting"))


# A person's GPU call that KernelBox refuses because the GPU line for all people is full (kbox_shapes.LINE_FULL_RE)
# waits for a place rather than failing (waiting_for_a_place). Nothing of it was queued, so it is sent again after a
# pause, drawn at random so the waiting calls of many people do not arrive together, until KernelBox lets it in or
# it has waited LINE_WAIT_MAX_S. The line holds 18 calls on the host (selfhost/kernelgod.py KBOX_PERSONS_GPU_CAP),
# and people's calls there hold the GPU for a median of 0.29 s, so a full line turns over in seconds: a burst of 40
# presses within 10 s waits about 10 s. KernelBox keeps a refused person's place in line while they send again
# within 15 s (kernelbox/mcp/gpu_queue.py LINE_KEEP_S), and holds a place that frees for the one who has waited
# longest while they sent within the last 8 s (LINE_HOLD_S). So every pause is LINE_RETRY_S, for the whole
# wait: a longer one leaves
# the place held for that call empty for longer, and comes nearer to losing the place, for no gain in order (an
# earlier design let the pauses grow to 10 s after 30 s, while freed places kept no order). One still
# full after 5 minutes is better told to its person than waited on. A call that KernelBox's full table of batch
# submissions refuses (kbox_shapes.TABLE_FULL_RE) waits in the same way and the same wait, as KernelBox keeps its
# number in line for a slot there too (before, it failed at once, and counted as a call past the line).
#
# Each send is one submit, which KernelBox charges to the person's own rate (120 a minute, burst 20 on the host) and
# to the persons' token's (kernelbox auth.TOKEN_RATE_MULT, 10, times that: 1,200 a minute, burst 200), which every
# person's first submit draws on too. A waiting call sends 15 to 30 a minute, well inside a person's own rate.
# KernelBox gives the token's charge back for this refusal and the full table's (kernelbox/mcp/sched.py,
# tools/batch.py), so waiting people never drain it; against a KernelBox without that, 40 people waiting would take
# 600 to 1,200 of its 1,200 a minute.
LINE_RETRY_S = (2.0, 4.0)
LINE_WAIT_MAX_S = 300.0
# A send after a refusal goes only with this much of the wait left, and takes all that is left, so no send runs
# the wait past its end. A submit answers at once, but one that timed out could leave a job KernelBox took with
# no id to collect or cancel it by (the in-flight journal's unanswered send), so a send is never given a
# timeout shorter than this.
LINE_SEND_MIN_S = 15.0


# The calls that may wait for a place in this process by (their op's tag, their thread), as an op may wait in more
# than one thread at once, each from its first send on: "send" while one is out (the first one too), "pause" between
# sends, and "stopped" once a drain or a cancel stopped it between sends (stop_line_wait)
_LINE_WAITS: dict = forksafe.fresh({})
# By the op's tag alone (a call with no tag is its own op), its own counts: "seq", its refusals so far, which each
# line_wait signal carries, and "reached", its GPU calls that got past the line, as KernelBox let them in or
# answered them with anything but the line's refusal, so they may have run, and "stopped" once a stop of its wait
# held (stop_line_wait). A worker runs one op at a time, so only the last few ops' counts are kept.
_OP_LINE: dict = forksafe.fresh({})
_OP_LINE_KEPT = 16
_LINE_WAITS_LOCK = forksafe.fresh(threading.Lock())
# The refusal of a GPU call that an op begins after a drain or a cancel stopped its wait for a place
# (stop_line_wait, which marks the op "stopped" in _OP_LINE): the call is not sent.
LINE_STOPPED = ("A drain or a cancel stopped this run while it waited for a place at KernelBox, so this GPU call "
                "of it was not sent.")


def _op_line(tag) -> dict:
    """The op ``tag``'s counts (_OP_LINE); caller holds _LINE_WAITS_LOCK."""
    if tag not in _kc()._OP_LINE:
        while len(_kc()._OP_LINE) >= _OP_LINE_KEPT:
            _kc()._OP_LINE.pop(next(iter(_kc()._OP_LINE)))
        _kc()._OP_LINE[tag] = {"seq": 0, "reached": 0}
    return _kc()._OP_LINE[tag]


def stop_line_wait(tag: Optional[str], seq: Optional[int] = None) -> dict:
    """Stop every wait for a place of the op tagged ``tag`` -> ``{"stopped": True, "reached": 0}``, and none sends
    anything more, only if each of them pauses between sends, the op's last refusal is the one numbered ``seq`` (any,
    when None), and none of the op's GPU calls got past the line. Otherwise ``{"stopped": False, "reached": n}``: a
    send of the op is out, which KernelBox may let in, a later refusal came, it waits for nothing, or n of its calls
    got past the line and may have run. A cancel and a release's drain ask (serve/cancel.py) and say none of the
    run reached the GPU only on a stop, so a stop and a send never cross and no call that ran is missed. Waits
    are keyed by the tag and the thread: with one entry for two waits of one op, a stop granted while one paused
    let the other's send go on. A call is among the waits from its first send: counted only from its first
    refusal, a stop granted while another thread's first send was out at KernelBox said nothing had reached it.
    And the whole op is stopped, not only the waits found: otherwise a GPU call that another thread of the op
    began after the stop was sent. No call of it sends anything more (:func:`waiting_for_a_place`)."""
    with _LINE_WAITS_LOCK:
        line = _op_line(tag)
        waits = [w for (t, _thread), w in _LINE_WAITS.items() if t == tag]
        if line["reached"] or not waits or any(w["state"] != "pause" for w in waits) \
                or (seq is not None and line["seq"] != seq):
            return {"stopped": False, "reached": line["reached"]}
        for w in waits:
            w["state"] = "stopped"
        line["stopped"] = True
        return {"stopped": True, "reached": 0}


def _past_the_line(tag) -> None:
    """One more of the op ``tag``'s GPU calls got past the line (_OP_LINE)."""
    with _LINE_WAITS_LOCK:
        _op_line(tag)["reached"] += 1


class _LineWaitOver(Exception):
    """A send after a refusal for a place (:func:`waiting_for_a_place`) that would go, or wait out a rate limit or a
    check of KernelBox's mode, past the wait's end (:func:`call_throttled`), or a resend whose batch KernelBox had
    not judged against the line by then (:func:`_batch_follow`, which cancels it): the wait ends as it does at its
    end. The time it waited stops where the client stopped waiting, before any cancel's round trip
    (``clock["stopped_at"]``)."""


def waiting_for_a_place(send, clock: dict):
    """``send()``'s answer, sent again while KernelBox refuses it because the GPU line for all people or its
    table of batch submissions is full (the LINE_* note above); any other refusal is raised at once. ``clock["line"]`` gathers the seconds it
    waited, which the dispatch's deadline grants as it grants queue time (:func:`_granted`), and
    ``clock["in_line"]`` marks a resend, whose states reach the serve only once KernelBox let it in
    (:func:`_batch_follow`). Each pause is told to the serve as a ``line_wait`` signal, each send after it as
    ``line_send``, and the end of a wait that a send ended as ``line_let_in``. A send after a refusal
    finds the wait's end in ``clock["send_by"]``, which bounds its timeout, its rate-limit waits, its check of
    KernelBox's mode, and a batch's polls until KernelBox has judged it (:func:`_batch_attempt`, :func:`call_throttled`,
    :func:`_batch_follow`), and none goes with less than LINE_SEND_MIN_S left. A blocking call or a profile once
    sent has the run's own timeout, since it runs once let in, so its refusal may come after that end. At
    LINE_WAIT_MAX_S, or an operation budget that ends sooner (a ktime's), the refusal is raised with how long it
    waited. A cancel kills the op's worker, which ends the wait at once with nothing at KernelBox, and a release's
    drain stops it between sends (:func:`stop_line_wait`) before it kills the worker."""
    # its op's counts (_OP_LINE) by the op's stages tag; a call outside any op (no tag, as outside a serve worker)
    # counts alone, as calls of unrelated ops shared one count otherwise, and its counts end with
    # it, since nothing else can name it, so such calls never push the counts of an op out of _OP_LINE
    op_tag = clock.get("tag") or _stages_tag()
    tag = op_tag or object()
    key = (tag, threading.get_ident())      # this call in _LINE_WAITS, from its first send on
    with _LINE_WAITS_LOCK:
        stopped = bool((_kc()._OP_LINE.get(tag) or {}).get("stopped"))
        if not stopped:
            _LINE_WAITS[key] = {"state": "send"}
    if stopped:
        # a drain or a cancel stopped the op's wait for a place, and said nothing more of it reaches KernelBox
        raise KboxMcpError("mcp-tool", LINE_STOPPED)
    waited_before = clock.get("line", 0.0)
    try:
        return _waiting_for_a_place(send, clock, tag, key)
    finally:
        waited = clock.get("line", 0.0) - waited_before
        if waited > 0:
            _tally_queue(_kc()._GPU_TALLY, waited)
        with _LINE_WAITS_LOCK:
            _LINE_WAITS.pop(key, None)
            if op_tag is None:
                _kc()._OP_LINE.pop(tag, None)


def _waiting_for_a_place(send, clock: dict, tag, key: tuple):
    first = refusal = None
    runs = 0
    while True:
        if first is not None and (check := _RETRY_CHECK.get()) is not None:
            check()
        try:
            out = send()
            _past_the_line(tag)
            if first is not None:
                _signal_line_step(clock, "line_let_in")
            return out
        except Submitted:
            # let in, and left to the op's follow job
            _past_the_line(tag)
            if first is not None:
                _signal_line_step(clock, "line_let_in")
            raise
        except _LineWaitOver:
            # the time waited stops where the client stopped waiting, before any cancel's round trip (_batch_follow)
            ended = clock.pop("stopped_at", None) or _kc().time.monotonic()
            raise _waited_for_a_place(refusal, runs, ended - first, tag) from refusal
        except KboxMcpError as e:
            refused_for = place_refusal(e)
            if refused_for is None:
                _past_the_line(tag)         # any other answer: the call may have run
                raise
            room, runs = refused_for
            refusal = e
            now = _kc().time.monotonic()
            # the refusal came where the client stopped waiting, before any cancel of its batch (_batch_follow)
            refused_at = clock.pop("stopped_at", None) or now
            first = refused_at if first is None else first
            waited = refused_at - first
            pause = random.uniform(*_kc().LINE_RETRY_S)
            end = first + _kc().LINE_WAIT_MAX_S
            budget_end = budget_clock.current()
            if budget_end is not None:
                end = min(end, budget_end)
            if now + pause > end - _kc().LINE_SEND_MIN_S:
                raise _waited_for_a_place(e, runs, waited, tag) from e
            refused = ((e.detail or {}).get("batch_state") or {}).get("submission_id")
            with _LINE_WAITS_LOCK:
                seq = _op_line(tag)["seq"] = _op_line(tag)["seq"] + 1
                _LINE_WAITS[key] = {"state": "pause"}
            _signal_line(clock, runs, waited, pause, refused, bool((e.detail or {}).get("refused_at_submit")), seq,
                         room)
            _kc().time.sleep(pause)
            clock["in_line"] = True
            clock["line"] = _kc().time.monotonic() - first
            clock["send_by"] = end
            with _LINE_WAITS_LOCK:
                stopped = _LINE_WAITS[key]["state"] == "stopped"
                if not stopped:
                    _LINE_WAITS[key]["state"] = "send"
            if stopped:
                # a drain or a cancel ended the run between sends: nothing of it is at KernelBox. Raised outside
                # the lock, which _waited_for_a_place takes to read how many of the op's calls got past the line
                raise _waited_for_a_place(e, runs, clock["line"], tag) from e
            _signal_line_step(clock, "line_send")


def _waited_for_a_place(e: KboxMcpError, runs: int, waited: float, tag) -> KboxMcpError:
    """KernelBox's refusal ``e`` of a call that waited ``waited`` s for a place as long as it may, saying so, and
    that earlier GPU calls of the op ``tag`` got past the line, when any did (the web's words, serve/boundary_words.py,
    then never say the run did not start)."""
    with _LINE_WAITS_LOCK:
        reached = _op_line(tag)["reached"]
    words = LINE_WAITED.format(s=waited) + (f" {LINE_RAN}" if reached else "")
    return KboxMcpError(e.stage, f"{e} {words}", hint=e.hint,
                        detail={**(e.detail or {}),
                                "line_wait": {"waited_s": round(waited, 1), "runs": runs, "ran_before": reached}},
                        reason=e.reason)


def _signal_line(clock: dict, runs: int, waited: float, pause: float, refused: Optional[str],
                 at_submit: bool = False, seq: Optional[int] = None, room: str = "line") -> None:
    """One pause of :func:`waiting_for_a_place` to the serve parent: the runs in the full line, the seconds waited so far,
    those it will have waited at its next send (``credit_s``, which the serve's hard op timeout grants), and the
    id of the refused job, whose state the serve drops (serve/op_runner.py). ``at_submit``: KernelBox refused a
    batch's submit before it made a job, so no dispatch the serve knows of was refused. ``seq``: the number of the
    op's refusal this pause follows, which a drain or a cancel names when it stops the wait (:func:`stop_line_wait`).
    ``room``: "table" when KernelBox's table of batch submissions refused the call (kbox_shapes.place_refusal), whose
    size ``runs`` is then, so the serve words the wait as one for a slot there (serve/run_pending.py)."""
    try:
        from . import stages
        data = {"runs": runs, "waited_s": round(waited, 1), "credit_s": round(waited + pause, 1)}
        if isinstance(refused, str) and refused:
            data["refused"] = refused
        if at_submit:
            data["at_submit"] = True
        if seq is not None:
            data["seq"] = seq
        if room != "line":
            data["room"] = room
        stages.signal("line_wait", data, tag=clock.get("tag") or _stages_tag())
    except Exception:                       # noqa: BLE001 — advisory
        pass


def _signal_line_step(clock: dict, signal: str) -> None:
    """``line_send`` (a send after a refusal goes out, which KernelBox may let in) or ``line_let_in`` (it was let
    in) of :func:`waiting_for_a_place` to the serve parent, which then no longer says none of the run reached the
    GPU (serve/cancel.py), and once let in no longer says it waits."""
    try:
        from . import stages
        stages.signal(signal, {}, tag=clock.get("tag") or _stages_tag())
    except Exception:                       # noqa: BLE001 — advisory
        pass


def _signal_batch(st: dict, sid: str, lost: list, credit: float,
                  tag: Optional[str] = None, digest: Optional[dict] = None,
                  placement: Optional[dict] = None) -> None:
    """One batch state to the serve parent (run_status; queue credit grows its hard op
    timeout). Outside a serve worker it goes nowhere, unless a follow job hears it
    (:func:`follow_submitted`). ``digest`` is the batch's :func:`work_digest`, which the serve
    stores if it hands the batch over; ``placement`` what the job asked of its placement
    (:func:`_placement_plan`)."""
    try:
        from . import stages
        out = {k: st.get(k) for k in _SIGNAL_KEYS if st.get(k) is not None}
        hist = st.get("history")
        if isinstance(hist, list):
            out["history"] = [h for h in hist[-_SIGNAL_HISTORY:] if isinstance(h, dict)]
        out["submission_id"] = sid
        if digest and not (_PROCESS_SHAPED.get() or [False])[0]:
            out["digest"] = digest
        if lost:
            out["lost_ids"] = list(lost)
        if placement:
            out["placement"] = dict(placement)
        out["queue_credit_s"] = round(credit, 3)
        heard = _BATCH_HEARD.get()
        if heard is not None:
            heard(out)
        else:
            stages.signal("batch", out, tag=tag)
    except Exception:                       # noqa: BLE001 — advisory
        pass


def signal_dispatch(what: str) -> None:
    """Tell the serve parent a dispatch with no batch signal starts, so its hard op timeout
    gives it its own allowance."""
    try:
        import uuid
        from . import stages
        stages.signal("dispatch", {"id": f"{what}:{uuid.uuid4().hex}"},
                      tag=stages.current_tag())
    except Exception:                       # noqa: BLE001 — advisory
        pass


# How a send is run, not what it runs: two sends that differ only in these ask for the same GPU
# work. Every other argument is the work (the items, a profile's cubins, launch and collection),
# so a rebuilt request collects a handed-over run only when all of them are equal.
_HOW_ARGS = frozenset(("priority", "whole_step", "wait_s", "session", "compact", "keep_warm_s",
                       "placement_wait_s"))


# past this many parts a digest is one hash: it rides every batch signal
_DIGEST_PARTS_MAX = 64


def work_digest(tool: str, args: dict) -> dict:
    """A digest of the GPU work a send asks for: a short hash of the tool and of every argument
    but :data:`_HOW_ARGS`, each item's keys apart, so a refusal can name what differs
    (:func:`_digest_diff`). A large send is one hash under ``"*"``."""
    def h(v, key=None) -> str:
        if key == "cubins" and isinstance(v, list):
            v = [_cubin_identity(c) for c in v]
        return hashlib.sha256(json.dumps(_blobs_by_content(v), sort_keys=True,
                                         default=repr).encode()).hexdigest()[:16]
    parts = {"tool": h(tool)}
    for k, v in args.items():
        if k in _HOW_ARGS:
            continue
        if k == "items" and isinstance(v, list) and all(isinstance(it, dict) for it in v):
            parts["items"] = h(len(v))
            parts.update({f"items[{n}].{ik}": h(iv, ik) for n, it in enumerate(v)
                          for ik, iv in it.items()})
        else:
            parts[k] = h(v, k)
    return parts if len(parts) <= _DIGEST_PARTS_MAX else {"*": h(parts)}


def _blobs_by_content(v):
    """``v`` with every blob it carries (a seed buffer, an expected array, a cubin) named by its
    content hash, whichever form it rides in: staged (``file`` and ``sha256``), compressed
    (``data_z64`` and ``sha256``) or inline (``data_b64``). mcp_exec picks the form by what the
    sending worker had staged, which a worker after a restart has not."""
    if isinstance(v, list):
        return [_blobs_by_content(x) for x in v]
    if not isinstance(v, dict):
        return v
    out = {k: _blobs_by_content(x) for k, x in v.items()
           if k not in ("file", "sha256", "data_z64", "data_b64", "encoding")}
    if isinstance(v.get("sha256"), str) and ("file" in v or "data_z64" in v):
        out["blob"] = v["sha256"]
    elif isinstance(v.get("data_b64"), str):
        try:
            out["blob"] = hashlib.sha256(_wire.decode_bytes(v["data_b64"],
                                                            encoding=v.get("encoding"))).hexdigest()
        except Exception:                       # noqa: BLE001 — not bytes we know: itself
            out["blob"] = v["data_b64"]
    else:
        out.update({k: v[k] for k in ("file", "sha256", "data_z64", "encoding") if k in v})
    return out


def _cubin_identity(cubin):
    """A cubin's content hash whatever form it rides in (mcp_exec.cubin_wire): a staged reference
    or a compressed one names it, and inline bytes are hashed. The form depends on what the
    sending worker had staged, which a worker after a restart has not."""
    if isinstance(cubin, dict) and isinstance(cubin.get("sha256"), str):
        return cubin["sha256"]
    if isinstance(cubin, str):
        try:
            return hashlib.sha256(_wire.decode_bytes(cubin)).hexdigest()
        except Exception:                       # noqa: BLE001 — not bytes we know: itself
            return cubin
    return cubin


def _digest_diff(was, now) -> list:
    """The parts in which two work digests differ."""
    was, now = (d if isinstance(d, dict) else {} for d in (was, now))
    return sorted(k for k in set(was) | set(now) if was.get(k) != now.get(k))


def _handed_left() -> list:
    """The handed-over runs this op has not collected yet (:func:`resuming`)."""
    handed = _HANDED.get()
    return [r for r in (handed or {}).get("runs") or [] if r["sid"] not in handed["taken"]]


# the runs an earlier serve handed this op (resuming), and which of them it has collected
_HANDED: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar("kbox_handed", default=None)
# [True] once this op's sends depend on what only this process remembers (process_shaped)
_PROCESS_SHAPED: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar(
    "kbox_process_shaped", default=None)


def process_shaped() -> None:
    """Say that what this op sends depends on something only this process remembers (a benchmark
    that leaves out its reference item because an earlier one measured it). Another process would
    build a different send, so a serve that restarts does not hand this op's runs over: their
    signals carry no digest (run_pending._resume_of)."""
    flag = _PROCESS_SHAPED.get()
    if flag is not None:
        flag[0] = True


@contextlib.contextmanager
def resuming(handover: Optional[dict]):
    """Run an op again to collect the KernelBox runs a serve that restarted for a release handed
    over (run_jobs.hand_over's ``{"runs": journal records, "digests": {sid: work digest}}``)
    instead of sending them again. Inside the block the first send of the same work collects its
    handed-over run by its id, as the client it went as. While a handed-over run is uncollected,
    a send of any other work is refused before it goes: the rebuilt request is not the one that
    was submitted, and sending it would run the press a second time."""
    tok = _HANDED.set(dict(handover, taken=set()) if handover else None)
    shaped = _PROCESS_SHAPED.set([False])
    try:
        yield
    finally:
        _PROCESS_SHAPED.reset(shaped)
        _HANDED.reset(tok)


def _take_handed(tool: str, digest: dict) -> Optional[dict]:
    """The journal record of the handed-over run this send collects instead of going out, or None
    when no handed-over run is left to collect; raises for a send that matches none of them."""
    left = _handed_left()
    if not left:
        return None
    handed = _HANDED.get()
    for rec in left:
        if rec["tool"] == tool and (handed.get("digests") or {}).get(rec["sid"]) == digest:
            handed["taken"].add(rec["sid"])
            return rec
    differs = _digest_diff((handed.get("digests") or {}).get(left[0]["sid"]), digest)
    raise KboxMcpError(
        "mcp-tool", f"the serve restarted while this run waited at KernelBox (id {left[0]['sid']}), "
        f"and the {tool} it would send now is not the one that was sent before the restart "
        f"(it differs in {', '.join(differs[:8]) or 'its tool'}), so its result was not collected "
        "and nothing was sent again",
        hint="The kernel or its launch changed meanwhile: run it again.",
        detail={"handed_ids": [r["sid"] for r in left], "differs": differs})


def _batch_cancel_quiet(sid: str) -> None:
    """Best-effort batch_cancel when the client stops waiting, on a fresh session outside
    the operation budget (usually what ran out). A serve that is restarting for a release hands
    the batch over instead (rsi_core.mcp.handing_over, or a follow job's ``leave_running``), so
    it is left running."""
    leave = _LEAVE_RUNNING.get()
    if _mcp.handing_over() or (leave is not None and leave()):
        return
    try:
        url, token = _mcp.resolve_config()
    except BaseException:                          # noqa: BLE001
        return
    _mcp.cancel_batch(sid, url=url, token=token, timeout_s=15.0)


def _run_cubin_batch_polled(args: dict, *, timeout_s: Optional[float],
                            progress, timeout_what: Optional[str] = None,
                            placement: Optional[dict] = None) -> dict:
    """``submit_cubin_batch`` + ``batch_result`` long-polls: the blocking tool's envelope,
    every state a poll sees handed to ``progress`` (None: polls wait up to 15 s). The
    deadline (``timeout_s``) covers the whole exchange plus this context's queue credit;
    on expiry the batch is cancelled. A failed job raises the blocking tool's error plus
    ``detail["batch_state"]``. A job KernelBox lost refuses without another submission, because the
    original job may still be running. ``timeout_what`` names what set the deadline; ``placement``
    (:func:`_placement_plan`) rides every batch signal."""
    t = timeout_s if timeout_s is not None else _mcp.call_timeout_s()
    clock = {"start": _kc().time.monotonic(), "credit": 0.0, "tag": _stages_tag(),
             "server_credit": False,
             "credit_max": float(_QUEUE_CREDIT.get() or 0.0), "line": 0.0,
             "what": timeout_what, "placement": placement or None}
    return waiting_for_a_place(lambda: _polled(lambda: _batch_attempt(args, t, clock, progress, [])), clock)


def _polled(attempt) -> dict:
    """``attempt()``'s envelope, its job's failure raised as the blocking tool's error, and a job
    KernelBox lost refused without another submission."""
    try:
        return attempt()
    except _JobFailed as e:
        raise e.error from e.__cause__
    except _LostSubmission as e:
        # A new router can forget a job while its old worker continues. No state,
        # including queued, proves the submission never ran, so never resend it.
        with _probe_lock:
            _server_mode["until"] = 0.0
        raise KboxMcpError(
            "mcp-tool",
            f"KernelBox lost this run (id {e.sid}). It may still be running, "
            "so it was not sent again.",
            hint="Check whether it finished before starting another run.",
            detail={"lost_ids": [e.sid]}) from e.error


def _granted(clock: dict) -> float:
    """The time this dispatch is not charged so far: what it waited for a place in the GPU line for all people
    (:func:`waiting_for_a_place`), always, and its queue time up to the cap, both together never past the larger
    of the two. A clock an older serve handed over has no ``line``."""
    line = clock.get("line", 0.0)
    return min(clock["credit"] + line, max(clock["credit_max"], line))


def _wait_ran_out(sid: str, status: str, waited: float, named: str,
                  gpu_wait=None) -> Tuple[str, str]:
    """``(words, hint)`` for a batch this client stopped waiting for, by its last status (and
    KernelBox's ``gpu_wait``, once slow: Modal had given it no GPU)."""
    if status == "gpu_importing":
        return (f"KernelBox's GPU image was still importing (a fresh install); your request "
                f"(id {sid}) exceeded this client's {waited:.0f} s wait",
                "retry in a minute: the first install imports the GPU image once; "
                "server_status gpu_app says how far it is")
    if status in _UNPLACED:
        gw = gpu_wait if isinstance(gpu_wait, dict) and gpu_wait.get("slow") else None
        hint = (f"Modal gave it no {gw.get('gpu_type') or 'GPU'} in "
                f"{float(gw.get('waited_s') or 0):.0f} s and may have none free: run it on another "
                "gpu_type (gpu_catalog lists them), or retry later" if gw
                else "retry in a minute; status shows the GPU queue")
        return (f"the GPU is busy or starting; your request is queued (id {sid}) and exceeded "
                f"this client's {waited:.0f} s wait{named} while {status}", hint)
    if status in _PLACED:
        return (f"your request (id {sid}) exceeded this client's {waited:.0f} s "
                f"wait{named} while {status} on a GPU",
                "it was on a GPU when the wait ran out: a launch may hang, or the kernel "
                "is slow at this size")
    return (f"your request (id {sid}) exceeded this client's {waited:.0f} s wait{named} "
            f"while {status} (not known to be on a GPU yet)",
            "the GPU may be busy or starting: retry in a minute; status shows the GPU queue")


def _end_times(batch: dict) -> dict:
    """``elapsed_s`` and ``in_state_s`` of an ended job from its envelope's batch block (its
    timeline's total, its history's last change), as batch_status gives them."""
    tl = batch.get("timeline") if isinstance(batch.get("timeline"), dict) else {}
    total = tl.get("total_s")
    if not isinstance(total, (int, float)) or isinstance(total, bool):
        return {}
    out = {"elapsed_s": float(total)}
    hist = batch.get("history")
    t_s = hist[-1].get("t_s") if isinstance(hist, list) and hist and \
        isinstance(hist[-1], dict) else None
    if isinstance(t_s, (int, float)) and not isinstance(t_s, bool):
        out["in_state_s"] = round(max(0.0, float(total) - float(t_s)), 3)
    return out


class _JobFailed(Exception):
    """A job KernelBox ran and failed: its error, raised as the blocking tool's, with no
    batch_cancel (nothing is left running)."""

    def __init__(self, error: "KboxMcpError"):
        super().__init__(str(error))
        self.error = error


def _verify_handed_config(sid: str, sent_with, message: str,
                          *, cancel_recs=None) -> None:
    """Verify the current config matches ``sent_with`` before collecting a handed-over batch."""
    if tuple(_mcp.resolve_config()) == tuple(sent_with):
        return
    if cancel_recs is not None:
        _mcp.cancel_handed(cancel_recs)
    raise KboxMcpError("mcp-tool", message, detail={"handed_ids": [sid]})


def _batch_attempt(args: dict, t: float, clock: dict, progress, lost: list) -> dict:
    """One submission of :func:`_run_cubin_batch_polled`; raises :class:`_LostSubmission`
    when KernelBox forgets it."""
    def _deadline() -> float:
        return clock["start"] + t + _granted(clock)
    if _mcp.journal_stopped():
        raise KboxMcpError("mcp-tool", _mcp.STOPPED_WORDS)
    digest = _kc().work_digest("submit_cubin_batch", args)
    handed = _take_handed("submit_cubin_batch", digest)
    if handed is not None:
        # the batch an earlier serve handed over: polled as the client it went as, never sent again
        with _mcp.collecting_handed(handed) as sent_with:
            _verify_handed_config(
                handed["sid"], sent_with,
                f"the serve restarted while this run waited at KernelBox (id "
                f"{handed['sid']}), and this request now goes to another KernelBox server or "
                "with another token, so its result was not collected and nothing was sent again")
            # what this job asked of its placement when it was sent, never what would be sent now
            clock["placement"] = ((_HANDED.get() or {}).get("placements") or {}).get(handed["sid"])
            return _batch_follow(args, t, clock, progress, lost, _deadline, digest,
                                 {"submission_id": handed["sid"], "status": "queued"})
    # a resubmit gets what is left of the wait, never a floor past it, and a send after a refusal for a place in
    # the GPU line for all people at most what is left of that wait (waiting_for_a_place)
    by = clock.pop("send_by", None)
    timeout = max(1.0, _deadline() - _kc().time.monotonic()) if lost else t
    try:
        sub = _kc().call_throttled("submit_cubin_batch", args, timeout_s=timeout, send_by=by, deadline=by)
    except KboxMcpError as e:
        if not lost and e.stage == "mcp-tool" and _NO_SUBMIT_RE.search(str(e)):
            raise _NoSubmitTool() from e
        if not lost and e.stage == "mcp-tool" and "placement_wait_s" in args \
                and _PLACEMENT_REFUSED_RE.search(str(e)):
            raise _PlacementRefused(e) from e
        if place_refusal(e) is not None:
            # KernelBox refused the submit itself while the GPU line for all people or its table of batch
            # submissions was full, before it made a job, so the serve takes back no dispatch of the op's for it
            # (_signal_line)
            raise KboxMcpError(e.stage, str(e), hint=e.hint, detail={**(e.detail or {}), "refused_at_submit": True},
                               reason=e.reason) from e
        raise
    return _batch_follow(args, t, clock, progress, lost, _deadline, digest, sub, line_end=by)


def _hand_off(sid: str, t: float, clock: dict, digest: dict, lost: list) -> None:
    """Inside :func:`submitting`, once a poll says the batch still waits: raise :class:`Submitted` for the op's
    follow job (serve/run_follow.py), with the batch's journal record, so this worker's end cancels nothing. A batch
    resubmitted after a loss, or one only a person's page can reach, stays with this worker."""
    if not _SUBMIT_ONLY.get() or lost:
        return
    rec = _mcp.hand_off_run(sid)
    if rec is not None:
        raise Submitted({"sid": sid, "digest": digest, "t": t, "journal": rec,
                         "clock": {k: v for k, v in clock.items() if k != "tag"}})


# Set inside submitting(): a batch this op submits is left to its follow job, not waited for here
_SUBMIT_ONLY: "contextvars.ContextVar[bool]" = contextvars.ContextVar("kbox_submit_only",
                                                                     default=False)
# What hears a follow job's batch states in place of the serve parent (follow_submitted)
_BATCH_HEARD: "contextvars.ContextVar[Optional[Any]]" = contextvars.ContextVar("kbox_batch_heard",
                                                                              default=None)
# A follow job's word that its serve hands its batch over, so a stop leaves it running
_LEAVE_RUNNING: "contextvars.ContextVar[Optional[Any]]" = contextvars.ContextVar(
    "kbox_leave_running", default=None)


class Submitted(Exception):
    """A batch an op sent inside :func:`submitting` that was still waiting for a GPU at its first poll.
    ``sub`` is what its follow job needs to collect it (:func:`follow_submitted`): the submission id,
    the work digest, the wait it was sent with and the clock it started, and its in-flight journal
    record (no token). The layers above add what they need to read the results (mcp_exec,
    serve/run/execute.py). A batch whose first poll brings its result is collected as before."""

    def __init__(self, sub: dict):
        super().__init__(f"batch {sub['sid']} was submitted for its follow job")
        self.sub = sub


@contextlib.contextmanager
def submitting():
    """Inside the block a batch whose first poll finds it still waiting raises :class:`Submitted`
    instead of waiting on, so the op can end and its follow job collect it."""
    tok = _SUBMIT_ONLY.set(True)
    try:
        yield
    finally:
        _SUBMIT_ONLY.reset(tok)


def submit_only() -> bool:
    """Whether a batch sent here is left to its follow job (:func:`submitting`)."""
    return _SUBMIT_ONLY.get()


def follow_submitted(sub: dict, *, progress=None, heard=None, leave_running=None,
                     hooks: Optional[list] = None) -> List[dict]:
    """The per-item results of the batch ``sub`` names (a :class:`Submitted`'s, as ``run_cubin_batch``
    would have returned them), collected in this process as the client it was sent as: every state
    goes to ``progress`` and, as its batch signal, to ``heard``. A stop cancels the batch unless
    ``leave_running()`` says the serve hands it over. The deadline is the one the submit set.
    ``hooks`` hear of the results in place of this process's dispatch hooks, which a serve
    process installs for no workspace in particular. Its polls wait as a caller with no live
    progress does: ``progress`` only looks for a stop, and a follow job's cancel cancels the batch
    itself (serve/run_follow.py:begin), which ends the long poll at once."""
    rec = sub["journal"]
    with _mcp.collecting_handed(rec) as sent_with:
        _verify_handed_config(
            rec["sid"], sent_with,
            f"this run's batch (id {rec['sid']}) went to another KernelBox server or "
            "with another token than this serve would now use, so its result was not collected "
            "and the batch was cancelled",
            cancel_recs=[rec])
        clock = dict(sub["clock"], tag=None)
        heard_tok, leave_tok = _BATCH_HEARD.set(heard), _LEAVE_RUNNING.set(leave_running)
        try:
            env = _polled(lambda: _batch_follow(
                None, sub["t"], clock, progress, [],
                lambda: clock["start"] + sub["t"] + _granted(clock), sub["digest"],
                {"submission_id": sub["sid"], "status": "queued"}, quiet=True))
        except KboxMcpError as e:
            cut = public_gpu.marked(e, sub.get("held_to"))
            if cut is e:
                raise
            raise cut from e
        finally:
            _BATCH_HEARD.reset(heard_tok)
            _LEAVE_RUNNING.reset(leave_tok)
    return _batch_results(env, sub["n_items"], sub.get("echo"), hooks=hooks)


def _batch_timeout_error(sid: str, last: dict, clock: dict, now: float) -> KboxMcpError:
    """Build the timeout error when a polled batch runs past its deadline."""
    named = f" ({clock['what']})" if clock.get("what") else ""
    words, hint = _wait_ran_out(
        sid, str(last.get("status") or ""), now - clock["start"], named, last.get("gpu_wait"))
    return KboxMcpError(
        "mcp-timeout", words + ", so it was cancelled", hint=hint, detail={"batch_state": last})


def _update_queue_credit(clock: dict, prev_status: str, res: dict,
                         elapsed_s: float = 0.0) -> None:
    """Update queue-credit accounting from KernelBox's placement timing or unplaced poll span."""
    placed_after = _placed_after_s(res)
    if placed_after is not None:
        clock["credit"] = placed_after
        clock["server_credit"] = True
    elif elapsed_s and not clock["server_credit"] and prev_status in _UNPLACED \
            and str(res.get("status") or "") in _UNPLACED:
        clock["credit"] += elapsed_s


def _handle_poll_error(e: KboxMcpError, sid: str, by: Optional[float],
                       waits: bool, collect_again: bool) -> tuple:
    """Classify a ``batch_result`` refusal, returning an action or raising the failure."""
    if by is not None and _kc().time.monotonic() >= by:
        raise _LineWaitOver() from e
    _drop_unsendable_advice(e)
    if _is_lost(e):
        raise _LostSubmission(sid, e) from e
    if _is_dropped(e):
        # The run ended and KernelBox dropped its result; the stop handler below still sends
        # one cancel so rsi_core's journal forgets the run.
        raise KboxMcpError("mcp-tool", str(e).replace("MCP tool batch_result failed",
                                                      "MCP tool run_cubin_batch failed", 1),
                           hint=e.hint, detail=e.detail) from e
    if e.stage != "mcp-tool":
        raise e
    if waits and _WAIT_REFUSED_RE.search(str(e)):
        return "plain_poll", None
    status_timeout = 10.0 if by is None else min(10.0, by - _kc().time.monotonic())
    if status_timeout < 0.1:
        raise e
    try:
        end = _scrub_unsendable(
            _kc().call_throttled("batch_status", {"submission_id": sid}, timeout_s=status_timeout))
    except Exception:                          # noqa: BLE001 — not known to have ended
        raise e from None
    if not _mcp.run_ended("batch_status", end):
        raise e
    if end.get("state") == "finished":
        if collect_again:
            raise e
        return "collect_again", None
    last = dict(end, path="batch_status")
    msg = str(e).replace("MCP tool batch_result failed", "MCP tool run_cubin_batch failed", 1)
    failed = KboxMcpError("mcp-tool", msg, hint=e.hint, detail={**e.detail, "batch_state": last})
    return "job_failed", (last, failed)


def _finish_batch_env(res: dict, sid: str, show, signal) -> dict:
    """Validate and emit the terminal state for a completed ``batch_result`` envelope."""
    if not _mcp.run_ended("batch_result", res):
        raise KboxMcpError(
            "mcp-tool", f"batch_result for {sid} answered neither the job's state nor its result",
            detail={"reply": res})
    end = res.get("batch") if isinstance(res.get("batch"), dict) else {}
    last = {**{k: v for k, v in end.items() if k != "timeline"},
            "submission_id": sid, "status": end.get("state") or "finished",
            "state": end.get("state") or "finished", "terminal": True, "path": "batch_result"}
    last.update(_end_times(end))
    show(last)
    signal(last)
    return last


def _batch_follow(args: dict, t: float, clock: dict, progress, lost: list, _deadline,
                  digest: dict, sub, quiet: Optional[bool] = None, line_end: Optional[float] = None) -> dict:
    """Poll the batch ``sub`` names (submit_cubin_batch's reply, or a handed-over batch's id) to
    its end -> its envelope. ``quiet``: whether each poll may wait up to the quiet cap; by default
    when nobody hears ``progress``. ``line_end``: a resend's end of its wait for a place
    (waiting_for_a_place's ``send_by``). Until KernelBox first answers a poll for the batch, while the GPU line for
    all people may still refuse it, no poll, nor the status read that confirms its failure, runs past that end,
    and once it is past, the batch is cancelled and the wait ends (:class:`_LineWaitOver`)."""
    def _signal(st: dict) -> None:
        _kc()._signal_batch(st, sid, lost, _granted(clock), clock["tag"], digest,
                      placement=clock.get("placement"))
    sid = sub.get("submission_id") if isinstance(sub, dict) else None
    if not isinstance(sid, str) or not sid:
        raise KboxMcpError("mcp-tool", "submit_cubin_batch returned no "
                           "submission_id", detail={"reply": sub})
    last: dict = dict(sub)
    last.setdefault("status", "queued")
    last["path"] = "submit_cubin_batch"
    if lost:
        last["resubmitted"] = True
    quiet = progress is None if quiet is None else quiet
    show = progress if progress is not None else (lambda _st: None)
    # A resend for a place in the GPU line says nothing until KernelBox lets it in.
    held = dict(last) if clock.get("in_line") else None

    def _let_in() -> None:
        nonlocal held
        if held is not None:
            show(held)
            _signal(held)
            held = None
        clock["in_line"] = False

    wait = _kc()._BATCH_POLL_WAIT_S
    wait_max = min(_kc()._BATCH_QUIET_WAIT_MAX_S if quiet else _BATCH_POLL_WAIT_MAX_S,
                   _BATCH_RESULT_WAIT_MAX_S)
    waits, collect_again, polled = True, False, False
    env = None
    try:
        if _mcp.journal_stopped():
            raise KboxMcpError("mcp-tool", _mcp.STOPPED_WORDS)
        if held is None:
            show(last)
            _signal(last)
        while True:
            now = _kc().time.monotonic()
            left = _deadline() - now
            if left <= 0:
                raise _batch_timeout_error(sid, last, clock, now)
            by = line_end if held is not None else None
            if by is not None and by <= now:
                raise _LineWaitOver()
            w = max(0.0, min(wait, wait_max, left, left if by is None else by - now))
            req = {"submission_id": sid}
            if waits:
                req["wait_s"] = round(w, 2)
            else:
                if polled:
                    budget_clock.sleep(w)
                polled = True
            timeout = max(5.0, min(left + 5.0, w + 30.0))
            if by is not None:
                timeout = max(0.1, min(timeout, by - _kc().time.monotonic()))
            try:
                res = _scrub_unsendable(_kc().call_throttled("batch_result", req, timeout_s=timeout))
            except KboxMcpError as e:
                action, payload = _handle_poll_error(e, sid, by, waits, collect_again)
                if action == "plain_poll":
                    waits = False
                    continue
                if action == "collect_again":
                    collect_again = True
                    continue
                last, failed = payload
                if line_full_count(failed) is None:
                    _let_in()
                    show(last)
                    _signal(last)
                raise _JobFailed(failed) from e
            if not isinstance(res, dict):
                raise KboxMcpError("mcp-tool", f"batch_result for {sid} answered "
                                   f"{type(res).__name__}", detail={"reply": res})
            _let_in()
            if not res.get("pending"):
                last = _finish_batch_env(res, sid, show, _signal)
                env = res
                break
            _update_queue_credit(clock, str(last.get("status") or ""), res,
                                 elapsed_s=_kc().time.monotonic() - now)
            last = res
            last["path"] = "batch_result"
            show(res)
            _signal(res)
            _hand_off(sid, t, clock, digest, lost)
            wait = min(wait * _kc()._BATCH_POLL_GROWTH, wait_max)
    except (_LostSubmission, _JobFailed, Submitted):
        raise
    except BaseException as e:                     # noqa: BLE001
        clock["stopped_at"] = _kc().time.monotonic()
        _kc()._batch_cancel_quiet(sid)
        if isinstance(e, KboxMcpError):
            e.detail = {**(e.detail or {}), "batch_state": last}
        raise
    _update_queue_credit(clock, "", env)
    return env


def _build_batch_args(items: List[dict], *, gpu_type: Optional[str],
                      input_transform: Optional[dict], posture: Optional[str],
                      session: Optional[bool], priority: Optional[str],
                      keep_warm_s: Optional[int]) -> Tuple[List[dict], dict]:
    """Validate batch options, apply ``input_transform``, and assemble the MCP request dict."""
    relayed = _mcp.relayed()
    if keep_warm_s is None:
        keep_warm_s = _kc()._KEEP_WARM_S
    why = keep_warm_s_error(keep_warm_s)
    if why is not None:
        raise KboxMcpError("keep_warm_out_of_range", why)
    if relayed:
        keep_warm_s = None
    items = _transform_out(items, input_transform)
    args: dict[str, Any] = {"items": items}
    if gpu_type:
        why = _kc().gpu_type_refusal(gpu_type)      # tests patch it on kbox_client
        if why is not None:
            raise KboxMcpError("gpu-type", why)
        args["gpu_type"] = gpu_type
    if posture is not None and not relayed:
        args["posture"] = posture
    if session is None:
        session = _SESSION_OPT.get()
    if session is not None:
        args["session"] = bool(session)
    _with_priority(args, priority)
    _with_whole_step(args)
    if keep_warm_s is not None:
        args["keep_warm_s"] = keep_warm_s
    return items, args


def _has_submit_tool():
    """Return whether ``submit_cubin_batch`` is listed, retrying once on a listing timeout."""
    _set_listing_error(None)
    if _handed_left():
        return True
    listed = _kc().has_tool("submit_cubin_batch")
    if listed is None and _kc()._listing_timed_out():
        names = _kc().tool_names(timeout_s=_TOOLS_RETRY_S)
        listed = None if names is None else "submit_cubin_batch" in names
        if listed is None and _kc()._listing_timed_out():
            return "assumed"
    return listed


def _run_polled_with_placement(args: dict, items: List[dict], expect_untransformed: bool,
                               timeout_s: float, wait_from_server: bool, progress,
                               timeout_what: Optional[str], placement: dict,
                               held: Optional[dict] = None) -> Optional[dict]:
    """Dispatch via ``submit_cubin_batch`` + polling, retrying once if ``placement_wait_s`` is refused. A batch left
    to its follow job carries ``held``, the public limit it was sent with (public_gpu.held), for its cut's words."""
    sent = dict(args)
    if "sent_s" in placement:
        sent["placement_wait_s"] = placement["sent_s"]
    try:
        try:
            return _kc()._run_cubin_batch_polled(
                sent, timeout_s=timeout_s, progress=progress,
                timeout_what=timeout_what, placement=placement)
        except _PlacementRefused:
            # A KernelBox rolled back past placement_wait_s refuses it at submission before any job exists.
            _kc().forget_caps()
            placement = _placement_plan(refused=True)
            sent.pop("placement_wait_s")
            if wait_from_server:
                timeout_s = _kc()._gpu_wait_s(polled=True, placement_wait_s=0.0)
            return _kc()._run_cubin_batch_polled(
                sent, timeout_s=timeout_s, progress=progress,
                timeout_what=timeout_what, placement=placement)
    except Submitted as e:
        e.sub.update(n_items=len(items), echo=_transform_echo(items, expect_untransformed), held_to=held)
        raise
    except _NoSubmitTool:
        return None


def _handle_own_session_rollback(e: KboxMcpError, items: List[dict]) -> None:
    """Forget stale capabilities and re-raise with guidance when an older server rejects ``own_session``."""
    refused = re.findall(r"unknown keys \[([^\]]*)\]", f"{e} {getattr(e, 'hint', None) or ''}")
    vouched = any(isinstance(it, dict) and it.get("own_session") is False for it in items)
    if not vouched or not any("'own_session'" in keys for keys in refused):
        raise e
    _kc().forget_caps()
    raise KboxMcpError(
        e.stage, f"{e} (the KernelBox no longer takes own_session, which its cached "
        "capabilities said it did, as after a rollback; they are forgotten, so the next run "
        "goes without it)", hint="run again", detail=e.detail, reason=e.reason) from e


def run_cubin_batch(items: List[dict], *, gpu_type: Optional[str] = None,
                    timeout_s: Optional[float] = None,
                    input_transform: Optional[dict] = None,
                    expect_untransformed: bool = False,
                    posture: Optional[str] = None,
                    session: Optional[bool] = None,
                    progress=None,
                    priority: Optional[str] = None,
                    timeout_what: Optional[str] = None,
                    keep_warm_s: Optional[int] = None) -> List[dict]:
    """N run_cubin@1 items in one GPU dispatch: the per-item results in order, each with the
    envelope bookkeeping as ``_envelope``. ``keep_warm_s`` (else the process's, set_keep_warm_s)
    asks KernelBox to keep the pool that long after the batch.

    The async form (submit + status polls + result) is used whenever the server lists it, so
    no single request lasts the whole GPU wait, and a lost job refuses without resubmission.
    ``input_transform`` rides in every payload input and its echo is verified. In a private workspace a run is sent only while its mode fact's deadline holds, checked
    before every send, a retry or resubmit included (call_throttled). A keep_warm_s that is not an
    integer from 0 to 600 is refused before anything is sent (keep_warm_out_of_range). A page worker
    sends neither keep_warm_s nor posture, which the person's own KernelBox keeps
    (RELAYED_TOOL_ARGS)."""
    items, args = _build_batch_args(
        items, gpu_type=gpu_type, input_transform=input_transform, posture=posture,
        session=session, priority=priority, keep_warm_s=keep_warm_s)
    # a public serve holds the whole call to its press's limit, which KernelBox enforces
    held = public_gpu.held(args, items)
    check_staging_capacity(items)
    wait_from_server = timeout_s is None
    if wait_from_server:
        timeout_s = _kc()._gpu_wait_s()
    listed = _has_submit_tool()
    placement = _placement_plan() if listed else {}
    if wait_from_server:
        timeout_s = _kc()._gpu_wait_s(polled=bool(listed),
                                placement_wait_s=placement.get("sent_s", 0.0))
    _refuse_malformed_caps()
    env = None
    try:
        if listed:
            env = _run_polled_with_placement(
                args, items, expect_untransformed, timeout_s, wait_from_server,
                progress, timeout_what, placement, held)
        if env is None:
            if progress is not None:
                try:
                    progress({"status": "dispatching", "state": "sync",
                              "path": "run_cubin_batch", "terminal": False,
                              "why": "the server lists no submit_cubin_batch "
                                     "tool (or the listing failed); one "
                                     "blocking call"})
                except Exception:                      # noqa: BLE001
                    pass
            _kc().signal_dispatch("run_cubin_batch")
            blocking = _never_pending(dict(args))
            blocking_wait = _kc()._gpu_wait_s() if wait_from_server else timeout_s
            line = {"tag": _stages_tag()}
            env = waiting_for_a_place(
                lambda: _kc().call_throttled("run_cubin_batch", blocking, timeout_s=blocking_wait,
                                       send_by=line.pop("send_by", None)), line)
    except KboxMcpError as e:
        e = public_gpu.marked(e, held)
        _drop_unsendable_advice(e)
        _handle_own_session_rollback(e, items)
    return _batch_results(env, len(items), _transform_echo(items, expect_untransformed))


def _batch_results(env: dict, n_items: int, echo, hooks: Optional[list] = None) -> List[dict]:
    """A batch envelope -> its per-item results, each with the envelope's bookkeeping as
    ``_envelope``; the dispatch hooks hear of them first. ``echo``: :func:`_transform_echo`."""
    results = env.get("results")
    book = {k: env.get(k) for k in ("submission_id", "duration_s",
                                    "queue_wait_s", "agent", "dispatch")}
    book.update({k: env[k] for k in ("resubmitted", "lost_ids") if k in env})
    # the server-side time split (kernelbox BATCH_ENVELOPE_TIMING), absent on older servers
    book.update({k: env[k] for k in _ENVELOPE_TIMING_KEYS
                 if isinstance(env.get(k), (int, float))
                 and not isinstance(env.get(k), bool)})
    # where it ran: two boundaries are two hardware results. The endpoint by its digest, because
    # run records keep the envelope, and a page worker's by the relay's, which the power ledger's
    # drain reaches only from such a worker (saved_endpoint.py, serve/power_store.py:_through)
    book["boundary"] = _mcp.current_boundary_name()
    book.update(saved_endpoint.fields(saved_endpoint.current_url()))
    book.update({k: env[k] for k in ("posture", "posture_downgraded",
                                     "posture_requested") if k in env})
    # the server's clamp on an llm-class caller's per-launch watchdog, present only when it
    # clamped: a kernel it stops must not read as outrunning the caller's own timeout. A person's
    # limits ride on each result instead (person_limit).
    book.update({k: env[k] for k in ("eval_timeout_cap_s",
                                     "eval_timeout_capped_items") if k in env})
    if isinstance(env.get("batch"), dict):
        book["batch"] = env["batch"]
    tally_gpu(_kc()._GPU_TALLY, book)
    # the hooks hear of every result before a check below can refuse the call, because an
    # artifact a refused result names would otherwise stay on KernelBox, which keeps it with
    # no expiry
    _after_dispatch([r for r in results if isinstance(r, dict)]
                    if isinstance(results, list) else [], book, hooks)
    if not isinstance(results, list) or len(results) != n_items:
        # the counts ride as data, so a caller can name this failure (bench_pair does)
        raise KboxMcpError(
            "mcp-tool", f"run_cubin_batch returned {len(results or [])} "
            f"results for {n_items} items", detail={
                "envelope_keys": sorted(env), "items_sent": n_items,
                "results_returned": len(results) if isinstance(results, list) else None})
    if echo is not None:
        _check_echo(results, echo, tool="run_cubin_batch")
    # Keep these totals before the timing reference is taken out of the batch.
    totals = batch_timing(env, results)
    if totals:
        book["batch_timing"] = totals
    for r in results:
        r["_envelope"] = book
    return results


def tally_gpu(tally: Optional[dict], env) -> None:
    """Add one KernelBox call's hold of the GPU slot, which ended now, to ``tally``: KernelBox's ``duration_s`` less
    its ``queue_wait_s`` (its own counts), as ``gpu_s`` summed, ``gpu_t0`` the earliest start and ``gpu_t1`` the
    latest end, on the monotonic clock every process on the box shares; and that wait, as ``gpu_queue_s`` summed. A
    call that names no duration adds nothing."""
    held = env.get("duration_s") if isinstance(env, dict) else None
    waited = env.get("queue_wait_s") if isinstance(env, dict) else None
    if tally is None or isinstance(held, bool) or not isinstance(held, (int, float)):
        return
    if isinstance(waited, (int, float)) and not isinstance(waited, bool) and 0 <= waited <= held:
        held -= waited
        _tally_queue(tally, waited)
    if not 0 <= held < 86400:
        return
    now = _kc().time.monotonic()
    tally["gpu_s"] = round(tally.get("gpu_s", 0.0) + held, 3)
    tally["gpu_t0"] = min(tally.get("gpu_t0", now - held), now - held)
    tally["gpu_t1"] = max(tally.get("gpu_t1", now), now)


def _tally_queue(tally: Optional[dict], waited: float) -> None:
    """Add ``waited`` seconds in the GPU's queue, or for a place in it (:func:`waiting_for_a_place`), to ``tally``: 0
    too, which says that the call did not wait."""
    if tally is not None and 0 <= waited < 86400:
        tally["gpu_queue_s"] = round(tally.get("gpu_queue_s", 0.0) + waited, 3)


# Callables told of each run_cubin_batch dispatch's results before any reply reads them (the
# serve's power_store notes the KernelBox artifacts they name, so none is orphaned); private,
# and a hook that raises never fails the dispatch.
_DISPATCH_HOOKS: list = []


def _after_dispatch(results, book: dict, hooks: Optional[list] = None) -> None:
    for hook in list(_kc()._DISPATCH_HOOKS if hooks is None else hooks):
        try:
            hook(results, book)
        except Exception as e:                  # noqa: BLE001 - advisory
            _kc()._log.warning("dispatch hook %r raised %s: %s", hook, type(e).__name__, e)


def run_cubin(item: dict, *, gpu_type: Optional[str] = None,
              timeout_s: Optional[float] = None,
              input_transform: Optional[dict] = None,
              expect_untransformed: bool = False,
              posture: Optional[str] = None) -> dict:
    """One run_cubin item over the batch verb: one item is the same evaluation contract as
    run_cubin, and run_provenance reads the batch shape's ``_envelope`` bookkeeping."""
    (res,) = _kc().run_cubin_batch([item], gpu_type=gpu_type, timeout_s=timeout_s,
                             input_transform=input_transform,
                             expect_untransformed=expect_untransformed,
                             posture=posture)
    return res


# how long profile_cubin answers in one request before it detaches (KernelBox's least is 1 s)
PROFILE_DETACH_S = 2.0


def _stages_tag() -> Optional[str]:
    """The serve op this context works for, which its signals carry; None outside a worker."""
    try:
        from . import stages as _stages
        return _stages.current_tag()
    except Exception:                       # noqa: BLE001
        return None


def _never_pending(args: dict) -> dict:
    """Add ``wait_s: 0`` to a blocking GPU verb's args when the server lists
    ``capabilities.sync_pending_s`` (cached caps only), so the call never answers pending:
    its request stays open, and a killed worker's disconnect cancels the run instead of
    leaving it to hold its GPU slot. Never sent to ``submit_cubin_batch``. ``profile_cubin``
    replaces the 0 with :data:`PROFILE_DETACH_S`."""
    try:
        if "sync_pending_s" in _kc()._caps_peek():
            args["wait_s"] = 0
    except Exception:                       # noqa: BLE001 — never fatal
        pass
    return args


def run_harness(payload: dict, *, gpu_type: Optional[str] = None,
                timeout_s: Optional[float] = None) -> dict:
    """One run_harness@1 evaluation inside a hardened single-use Modal GPU container: the
    posted Python never runs here. Returns the run_harness_result@1 dict; raises
    KboxMcpError on every boundary failure. Off where nothing is staged (:func:`inline_only`):
    its build cache and spills live on KernelBox's volume."""
    if _kc().inline_only():
        raise _inline_off("run_harness", "check the kernel with a run instead")
    args = dict(payload)
    if gpu_type:
        args["gpu_type"] = gpu_type
    _with_priority(args)
    _never_pending(args)
    timeout_s = _kc()._gpu_wait_s() if timeout_s is None else timeout_s
    # through the wait for a place, as every GPU call of an op goes: it is refused once a drain or a cancel stopped
    # the op's wait, and a stop is refused while it is out (when it
    # went straight to call_throttled, a stop granted while another thread of the op paused let it reach the GPU)
    line = {"tag": _stages_tag()}
    res = waiting_for_a_place(
        lambda: _kc().call_throttled("run_harness", args, timeout_s=timeout_s, send_by=line.pop("send_by", None)), line)
    tally_gpu(_kc()._GPU_TALLY, res)              # its GPU time, for the owner's activity log, as profile_cubin's
    return _stamp_where(res)


def profile_cubin(item: dict, *, gpu_type: Optional[str] = None,
                  timeout_s: Optional[float] = None) -> dict:
    """One Nsight Compute profile of a pre-built cubin (``profile_cubin``; admin-tier). Refused in
    a private workspace by a server that is not storeless, checked before every send
    (call_throttled)."""
    args = dict(item)
    if gpu_type:
        args["gpu_type"] = gpu_type
    _with_priority(args)
    if "wait_s" in _never_pending(args) and not _mcp.relayed():
        # A profile still going after this long detaches into a job with a submission_id, which
        # rsi_core.mcp.call follows to its end inside this one call. With that id a serve that
        # restarts for a release can hand the profile over as it does a batch, and run_status
        # can say where the profile is. Not on a person's own GPU: their page cancels a profile
        # whose worker died by closing its request, and no serve can collect from a page.
        args["wait_s"] = PROFILE_DETACH_S
    timeout_s = _kc()._gpu_wait_s() if timeout_s is None else timeout_s
    _refuse_malformed_caps()                    # after the probes above, as run_cubin_batch does
    tag, digest = _stages_tag(), _kc().work_digest("profile_cubin", args)
    sids: list = []

    def heard(sid, reply):
        sids.append(sid)
        _kc()._signal_batch({**reply, "status": reply.get("status") or reply.get("state")}, sid, [],
                      0.0, tag, digest)
    ended = "failed"
    try:
        with _mcp.pending_watch(heard):
            handed = _take_handed("profile_cubin", digest)
            if handed is not None:
                # the profile an earlier serve handed over: followed by its id, never sent again
                sids.append(handed["sid"])
                res = _mcp.follow_handed(handed, timeout_s=timeout_s)
            else:
                # as the blocking run: its timeout is the profile's own
                line = {"tag": tag}
                res = waiting_for_a_place(
                    lambda: _kc().call_throttled("profile_cubin", args, timeout_s=timeout_s,
                                           send_by=line.pop("send_by", None)), line)
        ended = "finished"
        tally_gpu(_kc()._GPU_TALLY, res)
        return _stamp_where(res)
    finally:
        if sids:
            # its run at KernelBox is over, so the serve stops calling it one a restart could hand
            # over: the read-back and the report's save hold a release's drain from here
            _kc()._signal_batch({"status": ended, "state": ended, "terminal": True}, sids[-1], [], 0.0,
                          tag, digest)


def _stamp_where(res):
    """Stamp a single-call tool result with the boundary name and endpoint it came from, the
    endpoint by its digest (saved_endpoint.py)."""
    if isinstance(res, dict):
        res.setdefault("boundary", _mcp.current_boundary_name())
        for k, v in saved_endpoint.fields(saved_endpoint.current_url()).items():
            res.setdefault(k, v)
    return res
