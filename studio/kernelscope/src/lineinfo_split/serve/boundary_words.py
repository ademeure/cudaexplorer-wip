"""The web pane's words for a KernelBox boundary refusal.

rsi_core.mcp words failures for operators and agents (an env var, ``modal app
list``), which a web user cannot act on. A person's GPU call that a shared machine's KernelBox cut
at its call ceiling (``person_gpu_call_limit``, kernelbox/mcp/sched.py person_call_cut) gets the
person-limit words of mcp_result.person_limit_words, with the ceiling it names. A press a public serve's
own GPU limit stopped (lineinfo_split/public_gpu.py) gets code ``public_gpu_limit``, a ``short`` note
of a few words and its limit in ``error``, which the page shows on hover. Four more get plain
words: a run its owner cancelled from
the GPU queue (drawn as cancelled, not failed), KernelBox's per-agent GPU cap and its limit per
person (the page then offers its GPU queue, where the person's own runs cancel, when they can; a
run that waited for a place in the GPU line for all people as long as kbox_client.waiting_for_a_place
waits is told how long it waited),
``mcp-timeout``
(the call waited for the shared GPU slot or the task ran long; a router
restart shows differently and is left alone) and the breaker's hold after a
failed call (``KBOX_MCP_DOWN_MEMO_S``), told as the time left. submit_cubin_batch's validation
refusal of an item keeps its reason and loses the transport's "MCP tool X failed: Error executing
tool X:" headline, with a hint; every failure that may come after a launch keeps its words.

Keyed on the boundary's ``stage`` (the reply's own, or inside the detail ktime
and sass_trace wrap) and rsi_core's ``this request was not sent`` marker, with
numbers read from rsi_core's pinned text. :func:`for_web` applies only to a
browser caller's reply (serve/__init__.py ``_run_locked``), keeping rsi_core's
words under ``operator_words``; scripts, /mcp and the CLI keep them as they are.
Pure: queue counts come from ``detail.waiting``. Setup words with no GPU server
belong to lineinfo_split/audience.py.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from .. import public_gpu
from ..kbox_shapes import LINE_RAN_RE, LINE_WAITED_RE

# rsi_core.mcp._down_hit's marker: the call never left this process
NOT_SENT_MARK = "this request was not sent"
_HELD_STAGES = ("mcp-timeout", "mcp-connect")
# rsi_core.mcp.DOWN_MEMO_S, for a text that does not state its window
_DEFAULT_WINDOW_S = 30

GPU_HINT = ("The GPU runs one job at a time for everyone. "
            "Wait and press Retry, or check the GPU queue.")
_RETRY_HINT = "Wait and press Retry. If it keeps failing, tell the operator."

# rsi_core's "exceeded 420s" and the async form's "exceeded this client's 420 s wait"
_EXCEEDED = re.compile(r"\bexceeded (?:this client's )?(\d+) ?s\b")
_TOOL = re.compile(r"\bMCP call (\w+) exceeded\b|^(?:[^:]*: )?(\w+) \(async ")
_MEASURED = re.compile(r"\(measured (\d+)s ago;")
_WINDOW = re.compile(r"\bretried (\d+)s after the failure\b")

# KernelBox's per-agent cap refusal (kernelbox/mcp/gpu_queue.py _check_queue_admission). The
# person token's names the whole line, because every person shares that token and its count.
_CAP = re.compile(r"Per-agent GPU cap exceeded for '[^']*' \(cap=(\d+)\): "
                  r"(this studio's users together have|you have|the GPU line for all people on "
                  r"this machine is full, as everyone together has) (\d+) GPU")
# KernelBox's limit per person inside the person token's caps (gpu_queue.py _check_person_share)
_PERSON_LIMIT = re.compile(r"GPU limit per person reached \(limit=(\d+)\): "
                           r"you already have (\d+) GPU jobs? running or waiting")
CAP_HINT = "Cancel one of yours in the GPU chip's queue, or wait for one to finish, then press Retry."
#: The cap's hint where this viewer cannot cancel (gpu_queue_ops.queue_client is None).
CAP_WAIT_HINT = "Wait for one to finish, then press Retry."
#: The hint for a run that waited for a place in the GPU line for all people as long as KernelScope waits
#: (kbox_client.waiting_for_a_place) and found none
LINE_WAITED_HINT = "The machine is very busy: press Retry in a few minutes."

# KernelBox's words for a call its owner cancelled (kernelbox/mcp/tools/gpu.py CANCELLED_WORDS)
_CANCELLED = re.compile(r"Cancelled by its owner with gpu_queue_cancel\b")
CANCELLED_WORDS = "You cancelled this run."
# KernelBox's words for a call a forced stop of its warm GPU cancelled (kernelbox/mcp/pool_stop.py
# CANCELLED_WORDS). The stop may be the owner's while the run is another person's, so the page
# names the stop, not the person, and draws it as cancelled too.
_POOL_STOPPED = re.compile(r"Cancelled before it finished: its GPU pool was stopped\b")
POOL_STOPPED_WORDS = "This run was cancelled because its GPU was stopped."

# KernelBox's words for a person's GPU call cut at its call ceiling (kernelbox/mcp/sched.py
# person_call_cut), which lead with this mark and name the ceiling
_PERSON_CALL = re.compile(r"person_gpu_call_limit: this KernelBox lets one GPU call of a person "
                          r"hold the GPU for (\d+(?:\.\d+)?) s\b(?:[^.]*?and this (profile) reached it)?")
# what the person may do instead, by the tool that was cut
_PERSON_CALL_FIX = {"call": "send less in one call (fewer items, a shorter benchmark)",
                    "profile": "collect less (profile 'metrics', fewer sections or a smaller launch)"}

# rsi_core.mcp's words around the MCP server's own ("Error executing tool X: ...") when
# submit_cubin_batch refused one of the request's items at validation, which names the item
# (kernelbox's prepare_run_cubin_batch labels each refusal items[i]): KernelBox refused the request
# KernelScope built before anything ran, because submit_cubin_batch only validates and queues.
# Every other failure keeps its own words: a blocking run tool's or profile_cubin's may come after
# the launch, a poll's (batch_result, renamed run_cubin_batch by kbox_client, so the two names
# differ) after the job ran, and the submit's back-pressure ("try again shortly") names no item.
_TOOL_REFUSED = re.compile(r"MCP tool (submit_cubin_batch) failed: "
                           r"Error executing tool \1: (?=items\[\d+\])")
TOOL_REFUSED_WORDS = "KernelBox refused this request, so nothing ran: "
TOOL_REFUSED_HINT = ("If the reason names a setting in your plan, change it there; otherwise "
                     "CUDA Explorer built a request KernelBox does not take, so tell the operator.")

# tools that never wait for the GPU slot: their timeout is the server not answering
_NO_SLOT_PREFIXES = ("stage_blob", "fetch_blob", "artifact_", "sass_")
_NO_SLOT_TOOLS = frozenset({
    "server_status", "gpu_catalog", "gpu_queue", "gpu_queue_cancel", "kbox_orient", "kbox_help",
    "list_tools", "precompile_kernels", "disassemble_kernel",
    # the async legs (submit, bounded status wait, result, cancel) never take
    # the slot; the async deadline names no tool and reads as a GPU wait
    "submit_cubin_batch", "batch_status", "batch_result", "batch_cancel"})
# how deep a wrapper's detail is searched for the stage (ktime: detail.batch.detail.stage)
_DETAIL_DEPTH = 3


def _int(rx: "re.Pattern", text: str) -> Optional[int]:
    m = rx.search(text)
    return int(m.group(1)) if m else None


def _waits_for_slot(text: str) -> bool:
    """Whether the timed-out call waited for the GPU slot (unknown: yes, it came from a GPU op)."""
    m = _TOOL.search(text)
    tool = (m.group(1) or m.group(2)) if m else None
    if not tool:
        return True
    return not (tool in _NO_SLOT_TOOLS or tool.startswith(_NO_SLOT_PREFIXES))


def _boundary_part(payload: dict) -> Optional[dict]:
    """The dict carrying the boundary's stage: the reply itself, else the nearest
    dict in its ``detail`` (ktime and sass_trace wrap theirs), else None."""
    if payload.get("stage") in _HELD_STAGES:
        return payload
    level = [payload.get("detail")]
    for _ in range(_DETAIL_DEPTH):
        nxt = []
        for d in level:
            if not isinstance(d, dict):
                continue
            if d.get("stage") in _HELD_STAGES:
                return d
            nxt.extend(v for v in d.values() if isinstance(v, dict))
        level = nxt
    return None


def _queue_line(detail: Any) -> str:
    """`` GPU queue when it gave up: W waiting, A running.`` from the refusal's diagnosis, else ''."""
    w = detail.get("waiting") if isinstance(detail, dict) else None
    if not isinstance(w, dict):
        return ""
    q = w.get("queue")
    if not isinstance(q, dict):
        b = w.get("batch")
        q = b.get("gpu_queue") if isinstance(b, dict) else None
    if not isinstance(q, dict):
        return ""
    n_wait, n_run = q.get("waiting"), q.get("active_count")
    if not all(isinstance(v, int) and not isinstance(v, bool)
               for v in (n_wait, n_run)):
        return ""
    return f" GPU queue when it gave up: {n_wait} waiting, {n_run} running."


def _timeout_words(text: str, detail: Any) -> tuple:
    secs = _int(_EXCEEDED, text)
    after = f" after {secs} s" if secs is not None else " in time"
    if _waits_for_slot(text):
        return (f"No result{after}: the GPU stayed busy, or the run took "
                f"too long.", GPU_HINT + _queue_line(detail))
    return f"No answer from the GPU server{after}.", _RETRY_HINT


def _held_words(text: str, stage: str) -> tuple:
    inner = text.split("  (measured", 1)[0]
    if stage == "mcp-timeout":
        secs = _int(_EXCEEDED, inner)
        cause = (f"no result after {secs} s" if secs is not None
                 else "no result in time")
        hint = GPU_HINT
    else:
        cause, hint = "the GPU server could not be reached", _RETRY_HINT
    age = _int(_MEASURED, text)
    window = _int(_WINDOW, text)
    window = _DEFAULT_WINDOW_S if window is None else window
    when = f"{age} s ago" if age is not None else "moments ago"
    left = max(0, window - age) if age is not None else window
    retry = (f"Press Retry in {left} s and it will try again." if left > 0
             else "Press Retry now and it will try again.")
    return (f"Not sent: the last GPU request failed {when} ({cause}), so "
            f"this one waits. {retry}", hint)


def _find(payload: dict, pattern: "re.Pattern") -> Optional[re.Match]:
    """``pattern`` in the reply's ``error``, or in an ``error`` of its ``detail`` (ktime and
    sass_trace wrap theirs), else None."""
    level = [payload]
    for _ in range(_DETAIL_DEPTH + 1):
        nxt = []
        for d in level:
            if not isinstance(d, dict):
                continue
            m = pattern.search(d["error"]) if isinstance(d.get("error"), str) else None
            if m:
                return m
            nxt.extend(v for v in d.values() if isinstance(v, dict))
        level = nxt
    return None


def _public_cut(payload: dict) -> Optional[dict]:
    """public_gpu.cut_fields of a press a public serve's GPU limit stopped (public_gpu.marked, or a profile's own
    words, profile_ops._in_shared_words), else None."""
    if payload.get("code") == public_gpu.CUT_CODE and isinstance(payload.get("limit_s"), (int, float)):
        return public_gpu.cut_fields(payload.get("limit_kind") or "call", float(payload["limit_s"]),
                                     payload.get("limit_words") or payload.get("error"))
    m = _find(payload, public_gpu.CUT_RE)
    return public_gpu.cut_in(m.string) if m is not None else None


def _all_people(m: re.Match) -> bool:
    """Whether the cap ``m`` matched is the person token's, whose count is every person's."""
    return m.group(2).startswith("the GPU line")


def _cap_words(m: re.Match, waited: Optional[re.Match] = None, ran: bool = False) -> str:
    """The cap's words; ``waited``: kbox_client's sentence that the run waited for a place in the GPU line for
    all people as long as it waits (kbox_shapes.LINE_WAITED_RE), and ``ran`` its sentence that earlier GPU calls of
    the run got past that line (kbox_shapes.LINE_RAN), so the run did start and only its last call did not."""
    if _all_people(m) and waited is not None:
        end = ("so its last GPU call did not start, though its earlier ones did" if ran
               else "so it did not start")
        return (f"The GPU line for all people on this machine stayed full ({m.group(3)} runs running or "
                f"waiting) for the {waited.group(1)} s this run waited for a place in it, {end}.")
    if _all_people(m):
        return (f"The GPU line for all people on this machine is full ({m.group(3)} runs running "
                f"or waiting), so this one did not start.")
    who = "This server's users together have" if m.group(2).startswith("this") else "You have"
    return (f"{who} {m.group(1)} runs on the GPU already, the most this server allows at once, "
            f"so this one did not start.")


def _person_limit_words(m: re.Match) -> str:
    """A person past their limit per person, and their own Modal GPU only where this install offers
    one (mcp_result.OWN_GPU_OFFERED_TO_PERSON, as mcp_result.person_limit_words): the host in public
    mode offers none."""
    from .. import mcp_result
    limit, mine = m.group(1), m.group(2)
    jobs = "GPU job" if mine == "1" else "GPU jobs"
    words = (f"You already have {mine} {jobs} running or waiting on this shared machine, and "
             f"{limit} is the limit per person, so this one was not queued.")
    if mcp_result.OWN_GPU_OFFERED_TO_PERSON:
        words += " Your own Modal GPU has no such limit."
    return words


def for_web(payload: Any, can_cancel: bool = True) -> Any:
    """``payload`` with a cancel's, a person's cut call's, a cap's, a timeout's or a breaker hold's ``error``/``hint`` in
    a web user's words (rsi_core's under ``operator_words``); anything else untouched.
    ``can_cancel``: whether this viewer can cancel their own runs in the GPU chip's queue, so the
    cap's words offer it. Never mutates ``payload``."""
    if not isinstance(payload, dict) or payload.get("ok") is not False:
        return payload
    text = payload.get("error")
    for pattern, words in ((_CANCELLED, CANCELLED_WORDS), (_POOL_STOPPED, POOL_STOPPED_WORDS)):
        if _find(payload, pattern) is not None:
            # code "cancelled", which the page draws as cancelled rather than failed
            out = dict(payload, code="cancelled", error=words)
            out.pop("hint", None)
            out["operator_words"] = {"error": text, "hint": payload.get("hint")}
            return out
    cut = _public_cut(payload)
    if cut is not None:
        # a press a public serve's GPU limit stopped: a note of a few words, its limit on hover, never a failure
        out = dict(payload, **cut, error=cut["limit_words"])
        out.pop("hint", None)
        out["operator_words"] = {"error": text, "hint": payload.get("hint")}
        return out
    call = _find(payload, _PERSON_CALL)
    if call is not None:
        from ..mcp_result import person_limit_words
        kind = call.group(2) or "call"
        out = dict(payload, error=person_limit_words(
            kind, float(call.group(1)), there="profile it" if kind == "profile" else "run it",
            fix=_PERSON_CALL_FIX[kind]))
        out.pop("hint", None)
        out["operator_words"] = {"error": text, "hint": payload.get("hint")}
        return out
    cap = _find(payload, _CAP)
    limit = _find(payload, _PERSON_LIMIT) if cap is None else None
    if cap is not None or limit is not None:
        waited = _find(payload, LINE_WAITED_RE) if cap is not None and _all_people(cap) else None
        ran = waited is not None and _find(payload, LINE_RAN_RE) is not None
        error = _cap_words(cap, waited, ran) if cap is not None else _person_limit_words(limit)
        # a person refused because everyone's line is full may have no run of their own to cancel
        offer = can_cancel and not (cap is not None and _all_people(cap))
        out = dict(payload, error=error,
                   hint=CAP_HINT if offer else LINE_WAITED_HINT if waited is not None else CAP_WAIT_HINT)
        if offer:
            out["offer"] = "gpu_queue"       # the page offers its queue, where their runs cancel
        out["operator_words"] = {"error": text, "hint": payload.get("hint")}
        return out
    part = _boundary_part(payload)
    # a held or timed-out call's words keep their own kind, whatever failure they quote
    refused = (_TOOL_REFUSED.search(text) if isinstance(text, str) and part is None
               and NOT_SENT_MARK not in text else None)
    if refused is not None:
        out = dict(payload, error=text[:refused.start()] + TOOL_REFUSED_WORDS
                   + text[refused.end():], hint=TOOL_REFUSED_HINT)
        out["operator_words"] = {"error": text, "hint": payload.get("hint")}
        return out
    if not isinstance(text, str) or part is None:
        return payload
    stage = part["stage"]
    if NOT_SENT_MARK in text:
        error, hint = _held_words(text, stage)
    elif stage == "mcp-timeout":
        waiting = part if part is not payload else payload.get("detail")
        error, hint = _timeout_words(text, waiting)
    else:
        return payload
    out = dict(payload, error=error, hint=hint)
    out["operator_words"] = {"error": text, "hint": payload.get("hint")}
    return out
