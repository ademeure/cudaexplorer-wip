"""What a GPU call from this process goes with, and what a private operation may send: the priority hint
and the placement wait, a page worker's relayed tools and their arguments, a private operation's mode and
form and the refusals that follow from them, the check of a storeless KernelBox before each run is sent,
the GPU catalog's reads, the lease prefetch, the session, keep-warm, whole-step and queue-credit options,
and the words of a refusal for a person or an agent. kbox_client.py re-exports every name here.

Tests patch names on kbox_client.py, so the code here reads each name a test patches (among them the
capability and probe functions, ``private_mode``, the mode asks, ``_priority_default`` and the ``time``
module), each name kbox_client.py keeps (``_person_client_reader``), and each name of kbox_batch.py,
which imports this module, through :func:`_kc` when it runs.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
import re
import threading
from typing import Any, Optional, Tuple

from rsi_core import forksafe, mcp as _mcp, serve_mode as _serve_mode
from rsi_core.mcp import KboxMcpError

from . import audience as _audience, kbox_caps
from .kbox_answers import (_LEASE_OFF_MEMO_S, _cache_gen, _flag, _lease_off_lock, _malformed_caps_error,
                           _pinned_boundary, _probe_lock, _start_daemon)
from .kbox_shapes import (MODE_FACT_TTL_S, MODE_SEND_MARGIN_S, STORELESS_KEY, TOO_MANY_RUNS, _AGENT_CAP_RE,
                          _ASYNC_PLACEMENT_KEY, _ENV_PAREN_RE, _OPERATOR_PAREN_RE, _OPERATOR_WORDS_RE,
                          _PLAIN_HINTS, _positive, _valid_catalog, status_caps_error)


def _kc():
    """kbox_client.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import kbox_client
    return kbox_client


# A serve's token is "human", so an agent or script running through it must say "background"
# or it rides ahead of the human. Sources, highest first: ``priority=``, the process default,
# KBOX_MCP_PRIORITY. Sent only when the server advertises it: older servers reject the key.
PRIORITY_ENV = "KBOX_MCP_PRIORITY"
BACKGROUND = "background"
_priority_default: list = [None, False]     # process-wide default, and whether a serve decided it


def set_default_priority(hint: Optional[str], *, decided: bool = False) -> None:
    """``"background"`` marks every call without an explicit ``priority`` as background
    work; anything else clears it. ``decided``: the serve chose this op's line from who asked,
    so the environment's KBOX_MCP_PRIORITY no longer applies. Otherwise a serve started from an
    agent's shell, which exports it, would send a person's Run as an agent's, and KernelBox
    puts every background call behind every person's work."""
    _kc()._priority_default[0] = BACKGROUND if _normalize_priority(hint) else None
    _kc()._priority_default[1] = bool(decided)


#: A thread that outlives its op (an early run) pins the line its op decided, so the next op on
#: this worker, which resets the process-wide default, cannot change it.
_priority_pinned: contextvars.ContextVar = contextvars.ContextVar("kbox_priority_pinned", default=None)


def pin_priority(hint: Optional[str]) -> None:
    """This thread's calls go on ``hint``'s line whatever the process default or environment say."""
    _priority_pinned.set((BACKGROUND if _normalize_priority(hint) else None,))


def default_priority() -> Optional[str]:
    return _kc()._priority_default[0]


def _normalize_priority(hint) -> Optional[str]:
    if hint is None:
        return None
    h = str(hint).strip().lower()
    return BACKGROUND if h in ("background", "llm", "low", "defer", "agent") \
        else None


def priority_hint(explicit: Optional[str] = None) -> Optional[str]:
    """The hint a GPU call would send, or None (the token's class rules)."""
    pinned = _priority_pinned.get()
    if pinned is not None:
        return _normalize_priority(explicit) or pinned[0]
    env = "" if _kc()._priority_default[1] else os.environ.get(PRIORITY_ENV, "")
    for cand in (explicit, _kc()._priority_default[0], env):
        h = _normalize_priority(cand)
        if h:
            return h
    return None


# How long a request's submit_cubin_batch jobs may wait for Modal to place them, set per op
# in the worker as the priority is (serve/op_worker.py) and pinned by a thread that outlives its op:
# the seconds (None: KernelBox's own allowance), where they came from ("asked": the request's
# placement_wait_s, "person": a person's default, serve/validate.py op_placement_wait), and whether
# the op takes the key, so its caller can be told to send it. Sent only to a server that lists
# capabilities.placement_wait_s, the most it takes; an older server, or one off Modal, gets none.
#: KernelBox's ceiling (kernelbox mcp/settings.py ASYNC_PLACEMENT_MAX_S), restated: KernelScope never
#: imports kernelbox.
PLACEMENT_WAIT_MAX_S = 1800.0
PLACEMENT_WAIT_CAP = "placement_wait_s"
_NO_PLACEMENT_WAIT = (None, None, False)
_placement_wait_default: list = [_NO_PLACEMENT_WAIT]
_placement_wait_pinned: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_placement_wait_pinned", default=None)
#: why an asked placement_wait_s was not sent
PLACEMENT_NOT_TAKEN = ("this KernelBox lists no placement_wait_s (an older server, one that runs its "
                       "GPU work off Modal, or its capabilities could not be read)")
PLACEMENT_REFUSED = ("this KernelBox refused placement_wait_s, which its cached capabilities had listed "
                     "(a rollback), so the batch went again without it")
#: an older KernelBox's refusal of the key at submission (app.py's strict tool arguments, which name
#: the tool), read only from the submit_cubin_batch call's own error
_PLACEMENT_REFUSED_RE = re.compile(r"submit_cubin_batch: unknown argument\(s\) \[[^\]]*'placement_wait_s'")


class _PlacementRefused(Exception):
    """submit_cubin_batch itself refused placement_wait_s, so no job exists and the batch may go
    again without the key. Never raised from a poll or a collection: the job may have run."""

    def __init__(self, error: "KboxMcpError"):
        super().__init__(str(error))
        self.error = error


def set_default_placement_wait(seconds: Optional[float], *, source: Optional[str] = None,
                               keyed: bool = False) -> None:
    """This process's placement wait for every call from now on (None: KernelBox's own)."""
    _placement_wait_default[0] = (seconds, source if seconds is not None else None, bool(keyed))


def pin_placement_wait(seconds: Optional[float], *, source: Optional[str] = None,
                       keyed: bool = False) -> None:
    """This thread's calls ask for ``seconds`` whatever the process default says."""
    _placement_wait_pinned.set((seconds, source if seconds is not None else None, bool(keyed)))


def _placement_wait_state() -> tuple:
    pinned = _placement_wait_pinned.get()
    return pinned if pinned is not None else _placement_wait_default[0]


def placement_wait() -> Optional[float]:
    """The placement_wait_s a submit_cubin_batch call from here would ask for, or None."""
    return _placement_wait_state()[0]


def _placement_wait_taken(caps: dict) -> bool:
    top = caps.get(PLACEMENT_WAIT_CAP) if isinstance(caps, dict) else None
    return isinstance(top, (int, float)) and not isinstance(top, bool) and top > 0


def _placement_plan(refused: bool = False) -> dict:
    """What a submit_cubin_batch job from here asks of its placement, read from the capabilities,
    which it fetches when none are cached, before the caller sets its wait from them: ``asked_s``
    and ``source`` when it asks; ``sent_s`` when the server takes it, else ``dropped`` (why);
    ``allowance_s``, the wait the job gets, when known. It rides the batch signal, so the serve's
    words say what was sent (run_pending.placement_note). ``refused``: the server refused the key
    (a rollback), so it is not sent whatever the capabilities say."""
    seconds, source, _keyed = _placement_wait_state()
    try:
        caps = _kc().capabilities()
    except Exception:                       # noqa: BLE001 — never fatal
        caps = None
    plan: dict = {}
    if seconds is not None:
        plan.update(asked_s=float(seconds), source=source or "asked")
        if refused:
            plan["dropped"] = PLACEMENT_REFUSED
        elif _placement_wait_taken(caps):
            plan["sent_s"] = float(seconds)
        else:
            plan["dropped"] = PLACEMENT_NOT_TAKEN
    try:
        server = _positive(_kc()._caps_peek().get(_ASYNC_PLACEMENT_KEY))
    except Exception:                       # noqa: BLE001
        server = None
    allowance = plan.get("sent_s") or server
    if allowance:
        plan["allowance_s"] = allowance
    return plan


#: KernelBox's sentence that tells a caller to send placement_wait_s (kernelbox mcp/sched.py
#: PLACEMENT_LONGER_WORDS, rendered with ``:g``, so its number may read 1800, 0.5 or 1e+06; a test
#: renders the KernelBox source's own sentence through this); an op that does not take the key drops
#: it from every text of KernelBox's it passes on.
_PLACEMENT_LONGER_RE = re.compile(
    r" ?To wait longer for this GPU type, send it again with placement_wait_s "
    r"\(up to [0-9]+(?:\.[0-9]+)?(?:e[+-][0-9]+)?\)\.")


def _scrub_unsendable(obj):
    """``obj`` (KernelBox's reply, a batch state, a refusal's detail) with KernelBox's advice to
    send placement_wait_s dropped from every string in it, when the op here cannot send the key
    (a run, ktime, bench_pair or sweep can; a sass_trace, a crossval or a CLI cannot)."""
    if _placement_wait_state()[2]:
        return obj
    if isinstance(obj, str):
        return _PLACEMENT_LONGER_RE.sub("", obj)
    if isinstance(obj, dict):
        return {k: _scrub_unsendable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_unsendable(v) for v in obj]
    return obj


def _drop_unsendable_advice(e: "KboxMcpError") -> None:
    """:func:`_scrub_unsendable` over the whole of ``e``: its words, hint, detail (the batch state
    an MCP reply's waiting.batch shows) and operator words."""
    if _placement_wait_state()[2]:
        return
    e.args = tuple(_scrub_unsendable(a) for a in e.args)
    e.hint = _scrub_unsendable(e.hint)
    e.detail = _scrub_unsendable(e.detail)
    if getattr(e, "operator_words", None) is not None:
        e.operator_words = _scrub_unsendable(e.operator_words)


def _with_priority(args: dict, explicit: Optional[str] = None) -> dict:
    """Add ``priority`` to a GPU verb's args when there is a hint and the server lists
    ``capabilities.priority_hint``; unknown capabilities get none."""
    h = priority_hint(explicit)
    if h is None:
        return args
    try:
        if _kc().capabilities().get("priority_hint") is True:
            args["priority"] = h
    except Exception:                       # noqa: BLE001 — never fatal
        pass
    return args


# A private operation's GPU work goes only to a storeless KernelBox, since an ordinary one keeps
# runs in its Volume and shares warm containers between users. Nothing rides the task-store volume
# either, so staging, volume returns and fetch_blob are off, and cubins, seeds and outputs travel
# inline.
GPU_OFF_HERE = "GPU runs aren't available on this server"
GPU_OFF_HINT = "A person's runs go to a storeless KernelBox, with a person-tier token"
# What a page worker reaches ("Your own Modal GPU", docs/OWN_GPU.md): its every KernelBox call goes
# through its serve's relay (rsi_core._mcp_relay.relay_fd) to the person's own KernelBox, which takes only the
# tools of KernelBox's PAGE_TOOLS within PAGE_TOOL_ARGS (studio/kernelbox/python/kernelbox/mcp/page_link.py).
# KernelScope never imports kernelbox, so both are restated here and must change with KernelBox's
# own. The worker lists no tools: this is its tool set, so its runs take the
# submit-and-poll path (submit_cubin_batch, batch_status, batch_result) and never the blocking call.
RELAYED_TOOLS = frozenset(("run_cubin_batch", "submit_cubin_batch", "batch_status", "batch_result",
                           "batch_cancel", "profile_cubin", "server_status", "gpu_queue",
                           "gpu_catalog", "gpu_warm"))
# For each key, the set of values it may take, the type its value must have, or ``object`` for any
# value; any other key is refused, even one sent as null. keep_warm_s and posture are not there: the
# person's KernelBox keeps the window and the posture. Nor is gpu_warm's stop: the page stops its
# person's own warm GPU through its own signed call, never through a serve's worker.
_BATCH_ARGS = {key: object for key in ("items", "numscope", "gpu_type", "gpu_task_timeout_s",
                                       "priority", "whole_step", "compact", "wait_s", "session")}
RELAYED_TOOL_ARGS = {"gpu_warm": {"action": frozenset(("boot", "status")), "gpu_type": str},
                     "run_cubin_batch": _BATCH_ARGS,
                     "submit_cubin_batch": {**_BATCH_ARGS, "placement_wait_s": object}}


def relayed_arg_refusal(tool: str, args: dict) -> Optional[str]:
    """Why ``args`` fall outside ``tool``'s rule in :data:`RELAYED_TOOL_ARGS`, or None (a tool with
    no rule passes its args as they are). A key the rule does not name is refused whatever its value,
    None included; so is a value outside a key's set (a missing one included) or of another type."""
    rule = RELAYED_TOOL_ARGS.get(tool)
    if rule is None or not isinstance(args, dict):
        return None
    bad = sorted(str(k) for k in args if k not in rule)
    if bad:
        return f"{tool} on your own GPU takes only {', '.join(sorted(rule))}, not {bad[0][:40]!r}"
    for key, allowed in rule.items():
        value = args.get(key)
        if isinstance(allowed, frozenset):
            if not isinstance(value, str) or value not in allowed:
                return f"{tool} on your own GPU takes {key} {' or '.join(sorted(allowed))} only"
        elif value is not None and not isinstance(value, allowed):
            return f"{tool} on your own GPU takes {key} as a {allowed.__name__}"
    return None


def _check_at_relay_send(tool: str) -> None:
    """rsi_core.mcp.relay_send_check's check: a relayed call can wait minutes for the page, so it is
    never made while this thread holds an item-store write (a head update or a write transaction),
    where the person's other tabs would wait for it and get store_busy."""
    from .items import write_block
    held = write_block()
    if held is not None:
        raise KboxMcpError("page_gpu_in_store_write",
                           f"{tool} was not sent to your own GPU from inside {held}: the call waits "
                           "for your page, and the store would stay busy for that long")



_MODE_STATUS_TIMEOUT_S = 30.0
# The server's mode as this process last heard it (_note_mode_locked): the endpoint that answered
# server_status, the mode it said ("storeless", "storeless-shared", or "retained" for a KernelBox that
# keeps runs), and the deadline on this process's monotonic clock until which a private run may be
# sent to it on that answer (the mode fact). The endpoint and mode outlive the deadline, because a
# private operation takes its form from them when it starts (private_mode). No wall-clock time feeds it.
_server_mode: dict = forksafe.fresh(kbox_caps.ResettableDict({"url": None, "until": 0.0, "mode": None}))
#: why a private process sends nothing to a storeless KernelBox that answers its token as another tier
#: than person: ordinary requests as an admin or standard token would show the person other callers'
#: jobs in the GPU queue and let them reach those jobs, which only a person-tier token keeps apart
PERSON_TIER_HINT = ("Its operator gives people a person-tier token for this storeless KernelBox "
                    "(\"tier\": \"person\", \"subclients\": true)")
# [(reason, hint)] once a private process found its own KernelBox storeless under a token of another
# tier (_note_mode_locked); it stays GPU-off from then on, and its forks inherit it
_PRIVATE_REFUSAL: list = []
# The form the current private operation took when it started (private_mode_scope), so what the
# process hears meanwhile never changes it: "storeless" for requests as the person's own client id,
# or a form that sends nothing (SILENT_FORMS).
_OP_MODE: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("kscope_private_mode",
                                                                         default=None)
# how long the start of a private operation waits for server_status, and how long a failed ask is
# remembered, so an unreachable KernelBox costs an operation that never needs the GPU little
_MODE_ASK_TIMEOUT_S = 10.0
_MODE_ASK_MEMO_S = 30.0
_mode_ask_failed: dict = forksafe.fresh(kbox_caps.ResettableDict({"url": None, "at": float("-inf")}))
class _EphemeralRefusal(KboxMcpError):
    """A call a person's private workspace may not make, or a KernelBox server that would keep it.
    The stage is the refusal code, so a reply built from the stage alone still carries
    ``ephemeral_mode``."""

    code = _serve_mode.EPHEMERAL_CODE

    def __init__(self, error: str, hint: str = ""):       # one positional: it unpickles
        super().__init__(self.code, error, hint=hint)

    def to_payload(self) -> dict:
        return dict(super().to_payload(), code=self.code)


class _NoClientRefusal(_EphemeralRefusal):
    """A private operation of a serve that has no KernelBox client id of its person's (NO_CLIENT)."""

    code = "person_client_missing"


def _ephemeral_off(what: str, hint: str) -> _EphemeralRefusal:
    """The refusal of ``what``, a feature a person's private workspace has off."""
    return _EphemeralRefusal(_serve_mode.refusal(what, hint)["error"], hint)


#: the refusal code of a feature a storeless KernelBox has none of, for a serve that keeps its own
#: history (the owner's): KernelBox keeps no store, while this serve keeps everything
STORELESS_CODE = "kernelbox_storeless"


class _StorelessRefusal(KboxMcpError):
    """A call that needs KernelBox's volume or stores, which a storeless KernelBox has none of."""

    code = STORELESS_CODE

    def __init__(self, error: str, hint: str = ""):       # one positional: it unpickles
        super().__init__(self.code, error, hint=hint)

    def to_payload(self) -> dict:
        return dict(super().to_payload(), code=self.code)


def storeless_refusal(what: str, hint: str = "") -> dict:
    """The refusal payload of ``what``, a feature that needs KernelBox's volume, for a serve whose
    KernelBox is storeless: ``{ok, code, error, hint?}``."""
    out = {"ok": False, "code": STORELESS_CODE,
           "error": f"{what} is off: this serve's KernelBox keeps no store, so everything travels "
                    "inline"}
    if hint:
        out["hint"] = hint
    return out


def _inline_off(what: str, hint: str) -> KboxMcpError:
    """The refusal of ``what`` where nothing is staged (:func:`inline_only`): in a private
    workspace's words, else in a storeless KernelBox's."""
    if _serve_mode.remote_keep_nothing():
        return _ephemeral_off(what, hint)
    return _StorelessRefusal(storeless_refusal(what)["error"], hint)


def _mode_fact_ttl_s() -> float:
    """How long a KernelBox answer of ``storeless: true`` holds (kbox_shapes.MODE_FACT_TTL_S)."""
    return float(MODE_FACT_TTL_S)


def _status_mode(status) -> str:
    """The mode a server_status says its KernelBox serves in: "storeless" (it keeps no store) when
    it also says ``your_tier: "person"``, the one tier that keeps each person's jobs apart;
    "storeless-shared" when it is storeless but answers another tier, which no person's work may
    use; or "retained" (it keeps runs, or did not say)."""
    if isinstance(status, dict) and status.get("storeless") is True:
        return "storeless" if status.get("your_tier") == "person" else "storeless-shared"
    return "retained"


def private_refusal() -> tuple:
    """(reason, hint) when this private process found its KernelBox storeless under a token that is
    not person-tier, so it runs nothing on a GPU, else (None, None). Each operation takes these
    words as its offline state (serve/zygote.py:person_gpu_off_words)."""
    return _PRIVATE_REFUSAL[0] if _PRIVATE_REFUSAL else (None, None)


def _note_mode_locked(url, status, asked: float) -> None:
    """Under ``_probe_lock``: record what ``status``, a server_status of ``url`` asked when this
    process's monotonic clock read ``asked``, says about the server's mode and the mode fact. Its
    deadline counts from the ask's start, so the time the answer spent in transit is spent life."""
    mode = _status_mode(status)
    if mode == "storeless":
        until = asked + _mode_fact_ttl_s()
        if _server_mode["url"] != url or _server_mode["mode"] != mode or until > _server_mode["until"]:
            _server_mode.update({"url": url, "until": until, "mode": mode})
    else:
        _server_mode.update({"url": url, "until": 0.0, "mode": mode})
    try:
        mine = _mcp.resolve_boundary()[0] == url
    except Exception:                       # noqa: BLE001 - no boundary of its own: nothing to follow
        mine = False
    if mine and mode == "storeless-shared" and _serve_mode.remote_keep_nothing() and not _mcp.relayed():
        _refuse_private_locked()


def _refuse_private_locked() -> None:
    """Under ``_probe_lock``: this private process found its KernelBox storeless under a token that is
    not person-tier, so it never sends that KernelBox anything more, its own status included."""
    _PRIVATE_REFUSAL[:] = [(GPU_OFF_HERE, PERSON_TIER_HINT)]
    _mcp.set_offline(GPU_OFF_HERE, PERSON_TIER_HINT)


def storeless_server(*, ask: bool = True, refresh: bool = True) -> bool:
    """Whether the selected KernelBox said it is storeless (kbox_shapes.STORELESS_KEY): from its
    cached capabilities, or the mode its last server_status here noted, else, with ``ask``, from one
    short ask of its mode (:func:`_ask_mode`), only of a KernelBox on this host and never in a
    GPU-off process. A storeless answer past
    _STORELESS_CAPS_TTL_S is read through :func:`capabilities` whatever ``ask`` says, which answers
    at once and refreshes it in the background, so a server that stages again is found (CompileIQ
    asks with ``ask=False``). ``refresh`` False starts nothing behind the answer either, neither
    that refresh nor a mode ask of an aged note: a dry run and the readback preview send the
    KernelBox nothing (mcp_exec._inline_only). A boundary that cannot be resolved, or a mode ask
    that went unanswered, is not one."""
    try:
        caps = _kc()._caps_peek()
        if refresh and caps.get(STORELESS_KEY) is True and _kc()._storeless_answer_aged():
            # past its _STORELESS_CAPS_TTL_S: capabilities() answers at once from the cache and
            # refreshes it in the background, so a server that stages again is found soon
            caps = _kc().capabilities() or caps
        if STORELESS_KEY in caps:
            return caps[STORELESS_KEY] is True
        url = _mcp.resolve_boundary()[0]
        with _probe_lock:
            noted = _server_mode["mode"] if _server_mode["url"] == url else None
            noted_at = _storeless_noted.get(url, float("-inf"))
        if noted is not None:
            storeless = noted in ("storeless", "storeless-shared")
            if (refresh and storeless and _kc().time.monotonic() - noted_at >= _kc()._STORELESS_CAPS_TTL_S
                    and _on_this_host(url) and _mcp.offline_reason() is None
                    and not _serve_mode.remote_keep_nothing()):
                # an aged storeless note of a KernelBox on this host answers at once, and one quick
                # ask runs behind it, so one that restarted staging is found and no caller waits
                # (a private process's operations ask their own: private_mode)
                _kc()._ask_mode_behind(url)
            return storeless
        if caps or not ask or _mcp.offline_reason() is not None or not _on_this_host(url):
            # an answer without the key is an ordinary server's, and only a KernelBox on this host
            # can be storeless (--storeless runs only the local GPU backend, and a self-host binds
            # it to loopback), so a remote endpoint such as Modal is never asked and sees the
            # same traffic as before the storeless mode
            return False
        return _kc()._ask_mode(url) in ("storeless", "storeless-shared")
    except Exception:                       # noqa: BLE001 - no boundary, no storeless server
        return False


def _note_storeless_refusal(url, gen: int) -> None:
    """Record that ``url`` refused a call as a storeless KernelBox (call_throttled), unless another
    forget came after the one at cache generation ``gen``, which the refusal's own forget made: a
    later forget may follow the server restarting staging, and the old answer must not outlive it."""
    if url is None or _kc()._selected_url() != url:
        return                              # the selection moved during the call: whose refusal?
    with _probe_lock:
        if _cache_gen[0] != gen:
            return
        _server_mode.update({"url": url, "until": 0.0, "mode": "storeless-shared"})
        _storeless_noted[url] = _kc().time.monotonic()


def _on_this_host(url) -> bool:
    """Whether ``url`` names a loopback host (127.0.0.0/8, ::1 or localhost)."""
    import ipaddress
    from urllib.parse import urlsplit
    try:
        host = urlsplit(str(url)).hostname or ""
    except ValueError:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _ask_mode(url, *, keep_open: bool = True) -> Optional[str]:
    """One server_status ask of ``url``'s mode through :func:`call`, within _MODE_ASK_TIMEOUT_S, as
    :func:`private_mode` asks; the answer is noted as the endpoint's mode, so the next caller reads
    it without asking. None when the ask failed now or in the last _MODE_ASK_MEMO_S. It is not the
    full probe (:func:`capabilities`, with gpu_catalog and a 45 s budget), because a cold serve's
    first run would wait on that before it sends anything."""
    with _probe_lock:
        if _mode_ask_failed["url"] == url \
                and _kc().time.monotonic() - _mode_ask_failed["at"] < _MODE_ASK_MEMO_S:
            return None
        gen = _cache_gen[0]
    asked = _kc().time.monotonic()
    if _kc()._selected_url() != url:
        return None                         # the selection moved: not this endpoint's answer
    try:
        status = _mcp.call("server_status", {}, timeout_s=_MODE_ASK_TIMEOUT_S, keep_open=keep_open)
    except Exception:                       # noqa: BLE001 - unanswered: not known to be storeless
        status = None
    moved = _kc()._selected_url() != url
    with _probe_lock:
        if moved:
            return None
        if not isinstance(status, dict) or status_caps_error(status) is not None:
            _mode_ask_failed.update({"url": url, "at": _kc().time.monotonic()})
            return None
        if gen == _cache_gen[0]:
            _note_mode_locked(url, status, asked)
            if _status_mode(status) in ("storeless", "storeless-shared"):
                _storeless_noted[url] = asked
    return _status_mode(status)


# the endpoints whose mode is being asked behind a caller that must not wait (_ask_mode_behind)
_asking_behind: set = forksafe.fresh(set())


def _ask_mode_behind(url) -> None:
    """Ask ``url``'s mode on a daemon thread, one ask at a time per endpoint and none while a failed
    ask is remembered. The thread runs with the caller's selection and a copy of its context, so it
    asks the endpoint the caller selected (``using``), not the process default."""
    with _probe_lock:
        if url in _asking_behind or (_mode_ask_failed["url"] == url
                                     and _kc().time.monotonic() - _mode_ask_failed["at"] < _MODE_ASK_MEMO_S):
            return
        _asking_behind.add(url)
    ctx = contextvars.copy_context()
    # the selection is thread-local (rsi_core.mcp.using): the thread takes the caller's, where None is
    # the single-boundary path, which UNNAMED forces whatever the process default
    name = _mcp.selected_boundary()

    def run():
        try:
            with _mcp.using(name if name is not None else _mcp.UNNAMED):
                # a connection of its own: nothing behind a caller such as CompileIQ, which keeps
                # no session, is left open
                ctx.run(_kc()._ask_mode, url, keep_open=False)
        finally:
            with _probe_lock:
                _asking_behind.discard(url)

    def _clear():
        with _probe_lock:
            _asking_behind.discard(url)

    _start_daemon("kbox-mode-ask", run, on_error=_clear)


# When this process last learned that an endpoint is storeless without a capabilities answer, by its
# mode ask (_ask_mode) or a storeless refusal (call_throttled): storeless_server asks again past
# _STORELESS_CAPS_TTL_S, as the capabilities answer refreshes
_storeless_noted: dict = forksafe.fresh({})


def _storeless_answer_aged() -> bool:
    """Whether the in-memory answer of this endpoint says storeless and is _STORELESS_CAPS_TTL_S
    old (the only place such an answer lives: it is never seeded from disk)."""
    try:
        url = _mcp.resolve_boundary()[0]
    except Exception:                       # noqa: BLE001 - no boundary: nothing to refresh
        return False
    with _probe_lock:
        c = _kc()._caps_cache
        return (c["url"] == url and isinstance(c["caps"], dict)
                and c["caps"].get(STORELESS_KEY) is True
                and _kc().time.monotonic() - c["at"] >= _kc()._STORELESS_CAPS_TTL_S)


def inline_only(*, ask: bool = True, refresh: bool = True) -> bool:
    """Whether nothing may ride KernelBox's volume, so cubins, seeds, outputs and NCU reports travel
    inline: this process keeps nothing remote (``serve_mode.remote_keep_nothing``), or its KernelBox
    is storeless and has no volume (:func:`storeless_server`). ``ask=False`` answers from what this
    process already knows, for work that must not wait on the server or reach it (a background
    prestage): unknown is then not storeless. ``refresh=False`` also starts no refresh behind the
    answer (a dry run, the readback preview)."""
    return _serve_mode.remote_keep_nothing() or storeless_server(ask=ask, refresh=refresh)


#: the tools that send a run (and so the user's code and data) to KernelBox: call_throttled checks
#: the mode fact before each attempt at one
_RUN_SENDS = frozenset(("submit_cubin_batch", "run_cubin_batch", "profile_cubin"))


class _RunSendHook:
    """What :func:`_hearing_run_send` holds: a call to make once, as the block's first run goes, and only
    while the block lasts. Every attempt of the batch send reaches it (a retry after KernelBox's rate limit,
    say), and only the first calls. A context copied inside the block (contextvars.copy_context) shares
    this object and outlives the block, so the block marks the hook spent as it ends (``active``), and a
    run that copy sends later calls nothing."""

    def __init__(self, heard):
        self._heard, self.active, self._lock = heard, True, threading.Lock()

    def end(self) -> None:
        with self._lock:
            self.active = False

    def fire(self, url) -> None:
        """Call ``heard(url)`` the first time only, and only while the block lasts; what it raises is dropped."""
        with self._lock:
            heard = self._heard if self.active else None
            self._heard = None if heard is not None else self._heard
        if heard is not None:
            try:
                heard(url)
            except Exception:               # noqa: BLE001 — advisory
                pass


#: the hook of the innermost _hearing_run_send() block of this context, or None
_RUN_SEND_HEARD: "contextvars.ContextVar[Optional[_RunSendHook]]" = contextvars.ContextVar(
    "kbox_run_send_heard", default=None)


@contextlib.contextmanager
def _hearing_run_send(heard):
    """Call ``heard(url)`` once, as the first run (:data:`_RUN_SENDS`) sent in the block goes, with the URL
    of the KernelBox it goes to: call_throttled, which every attempt of the batch send passes, hands it to
    rsi_core.mcp.call as ``before_send``, whose transport runs it once it has connected, initialized and
    taken its session, right before it writes the request. A run call_throttled's checks refuse calls
    nothing. What stops the call before that point, and what can leave ``heard`` called with no run
    sent, is as rsi_core.mcp.call's docstring says. A run KernelBox's rate limit refuses has called it
    already, as its first attempt went, and its retry goes up to 60 s later.
    What ``heard`` raises is dropped. With None nothing is called."""
    if heard is None:
        yield
        return
    hook = _RunSendHook(heard)
    token = _RUN_SEND_HEARD.set(hook)
    try:
        yield
    finally:
        hook.end()                          # before the reset: a context copied in the block finds it spent
        _RUN_SEND_HEARD.reset(token)


def _send_margin_s() -> float:
    """How far ahead the fact's deadline must be when a run is checked (kbox_shapes.MODE_SEND_MARGIN_S)."""
    return float(MODE_SEND_MARGIN_S)


def _storeless_fact_holds(url) -> bool:
    e = _server_mode
    return e["url"] == url and e["mode"] == "storeless" and _kc().time.monotonic() + _send_margin_s() < e["until"]


def _send_form() -> str:
    """The form a private send goes in: the current operation's, else the one an operation would
    take in this process (serve/private_remote.py:track_calls, which is where a person's id decides
    it)."""
    form = _OP_MODE.get()
    if form is not None:
        return form
    reader = _kc()._person_client_reader
    client = reader() if reader is not None else None
    return "storeless" if client is not None else "no-client"


#: why a private operation sends nothing when the GPU server did not answer its one status ask, so its
#: mode, and the tier its token has there, are unknown (private_mode: unknown state refuses)
UNANSWERED = "The GPU server did not answer, so this operation sent it nothing"
UNANSWERED_HINT = "Try again in a moment"
#: why a private operation sends nothing when its serve was given no client id of its person's (its
#: front could not keep the secret they are made from, serve/people.py:_kbox_client). The one token
#: all people share keeps each person's jobs apart only by that id, so nothing goes without it
NO_CLIENT = "This serve has no KernelBox client id for you, so it sent the GPU server nothing"
NO_CLIENT_HINT = ("The server could not read the key it makes these ids from (.kbox-client-key in its "
                  "people folder), which its operator can fix")
#: the forms in which a private operation sends nothing but status and catalog queries
SILENT_FORMS = ("refused", "retained", "unanswered", "offline", "no-client")


def private_mode() -> str:
    """The form a private operation takes when it starts (serve/private_remote.py:track_calls):

    - "storeless": the KernelBox said it is storeless and answers this token as person tier, so the
      operation sends its requests as its person's own client id;
    - "relayed": this is a page worker, whose every call goes through the page to the person's own
      KernelBox (its serve's relay, rsi_core._mcp_relay.relay_fd);
    - "refused": it is storeless under another tier, which no person's work may use, and the
      process is GPU-off from then on (:func:`private_refusal`);
    - "retained": it keeps runs, so the operation sends nothing (GPU_OFF_HERE);
    - "unanswered": its status ask failed, so its mode and the token's tier are unknown and the
      operation sends nothing (UNANSWERED), rather than guess a form;
    - "offline": the operation is GPU-off already, in its own words.

    An operation whose serve has no client id of its person's takes "no-client" over "storeless"
    (serve/private_remote.py:track_calls).

    A storeless mode this process already heard from that endpoint wins, whatever the process's
    offline state. Otherwise it asks server_status once, within _MODE_ASK_TIMEOUT_S, unless the
    process is GPU-off or an ask failed in the last _MODE_ASK_MEMO_S. A KernelBox that keeps runs is
    asked again at each operation, so one that changes mode is found. Every form's runs are still
    checked before each send (:func:`_require_storeless_server`)."""
    if _mcp.relayed():
        return "relayed"
    try:
        url, _tok, _agent = _mcp.resolve_boundary()
    except Exception:                       # noqa: BLE001 - no boundary now: what it last heard
        with _probe_lock:
            if _PRIVATE_REFUSAL:
                return "refused"
            return "storeless" if _server_mode["mode"] == "storeless" else "offline"
    with _probe_lock:
        heard = _heard_mode_locked(url)
        if heard is not None:
            return heard
        gen = _cache_gen[0]
    asked = _kc().time.monotonic()
    try:
        status = _mcp.call("server_status", {}, timeout_s=_MODE_ASK_TIMEOUT_S)
    except Exception:                       # noqa: BLE001 - an unanswered ask: nothing is sent
        status = None
    with _probe_lock:
        if not isinstance(status, dict) or status_caps_error(status) is not None:
            _mode_ask_failed.update({"url": url, "at": _kc().time.monotonic()})
            return "unanswered"
        if gen == _cache_gen[0]:
            _note_mode_locked(url, status, asked)
        form = _form_of(_status_mode(status))
        if form == "refused":
            _refuse_private_locked()        # asked for a private operation: the process is a person's
    return form


def _heard_mode_locked(url: str) -> Optional[str]:
    """:func:`private_mode`'s answer for ``url`` from what this process has already heard, or None when it
    would have to ask. Under _probe_lock."""
    if _PRIVATE_REFUSAL:
        return "refused"
    known = _server_mode["mode"] if _server_mode["url"] == url else None
    if known == "storeless":
        return known
    if known == "storeless-shared":
        return "refused"
    if _mcp.offline_reason() is not None:
        return "offline"
    if _mode_ask_failed["url"] == url and _kc().time.monotonic() - _mode_ask_failed["at"] < _MODE_ASK_MEMO_S:
        return "unanswered"
    return None


def _form_of(mode: str) -> str:
    """The form a private operation takes for a KernelBox in ``mode`` (private_mode)."""
    return {"storeless": "storeless", "storeless-shared": "refused"}.get(mode, "retained")


def form_refusal(form: str) -> Optional[KboxMcpError]:
    """The refusal of a call a private operation in ``form`` may not send, or None. An offline
    operation's calls are refused by the transport in its own words."""
    if form == "refused":
        reason, hint = private_refusal()
        return _EphemeralRefusal(reason or GPU_OFF_HERE, hint or PERSON_TIER_HINT)
    if form == "retained":
        return _EphemeralRefusal(GPU_OFF_HERE, GPU_OFF_HINT)
    if form == "unanswered":
        return KboxMcpError("mcp-connect", UNANSWERED, hint=UNANSWERED_HINT)
    if form == "no-client":
        return _NoClientRefusal(NO_CLIENT, NO_CLIENT_HINT)
    return None


def operation_form() -> str:
    """The form a private operation starting now takes (serve/private_remote.py:track_calls):
    :func:`private_mode`'s, or "no-client" over "storeless" when this serve was given no client id of its
    person's."""
    return _with_client(_kc().private_mode())


def _with_client(form: str) -> str:
    reader = _kc()._person_client_reader
    if form == "storeless" and (reader() if reader is not None else None) is None:
        return "no-client"
    return form


def private_send_stopped() -> bool:
    """Whether a send from this context must not go: it belongs to a private operation
    (:func:`private_mode_scope`), and that operation's form, or the one an operation starting now would
    take as far as this process has heard, sends nothing (SILENT_FORMS). A Run's GPU boot asks it before
    each send, since it can outlive its operation by up to a minute while the KernelBox changes its answer
    (ktime/preboot.py). It never asks the KernelBox: an ask that failed would make this person's
    operations refuse their GPU work for _MODE_ASK_MEMO_S, the Run the boot is for among them.
    So when the process has heard nothing it can use, the answer is stop: a boot only saves
    time."""
    form = _OP_MODE.get()
    if form is None:
        return False
    if form in SILENT_FORMS:
        return True
    if _mcp.relayed():
        return False                        # a page worker's calls go through the page ("relayed")
    try:
        url, _tok, _agent = _mcp.resolve_boundary()
    except Exception:                       # noqa: BLE001 - no boundary now: stop
        return True
    with _probe_lock:
        heard = _heard_mode_locked(url)
    return heard is None or _with_client(heard) in SILENT_FORMS


@contextlib.contextmanager
def private_mode_scope(mode: str):
    """Run this context's private sends in ``mode``, the form its operation took (private_mode), so
    its runs are checked against that form whatever the process hears meanwhile."""
    token = _OP_MODE.set(mode)
    try:
        yield
    finally:
        _OP_MODE.reset(token)


def _require_storeless_server(by: Optional[float] = None) -> None:
    """When this process keeps nothing remote (``serve_mode.remote_keep_nothing``: the private
    remote transport), raise unless it holds the fact that the KernelBox server is storeless and
    answers this token as person tier, with its deadline still ahead on this process's monotonic
    clock; a no-op otherwise. call_throttled runs it before every send of a run
    (:data:`_RUN_SENDS`), each retry and resubmit included, so a run is sent only while its fact's
    deadline holds, kbox_shapes.MODE_SEND_MARGIN_S ahead. Past that it asks server_status and
    recomputes. That status is checked like any probe's (a malformed one is refused by name and
    recorded as the probe's refusal). An answer whose life ran out on its way here is asked once
    more. A server that keeps runs refuses with GPU_OFF_HERE. A page worker's KernelBox is the
    person's own, in their own Modal workspace, which serves only them, so the rule is not its
    rule. ``by``: the monotonic time a send after a refusal for a place must go by (call_throttled),
    which also ends each ask, and past it the send is over (:class:`_LineWaitOver`)."""
    if not _serve_mode.remote_keep_nothing() or _mcp.relayed():
        return
    url, _tok, agent = _mcp.resolve_boundary()
    refused = _kc().form_refusal(_send_form())
    if refused is not None:
        raise refused                       # its operation sends no run in this form
    for _attempt in range(2):
        with _probe_lock:
            if _kc()._storeless_fact_holds(url):
                return
            gen = _cache_gen[0]
        from . import stages
        asked = _kc().time.monotonic()
        timeout = _MODE_STATUS_TIMEOUT_S if by is None else min(_MODE_STATUS_TIMEOUT_S, by - asked)
        if timeout <= 0:
            raise _kc()._LineWaitOver()
        with stages.span("kbox_mode_check"):    # a live ask before the send: its own span
            try:
                status = _mcp.call("server_status", {}, timeout_s=timeout)
            except KboxMcpError as e:
                if by is not None and _kc().time.monotonic() >= by:
                    raise _kc()._LineWaitOver() from e
                raise
        bad = status_caps_error(status) if isinstance(status, dict) else None
        if bad is not None:
            refusal = _malformed_caps_error(bad)
            with _probe_lock:
                if gen == _cache_gen[0]:
                    _kc()._probe_cache.update({"at": _kc().time.monotonic(), "result": refusal.to_payload(),
                                         "url": url, "agent": agent})
                    _kc()._caps_cache.update({"at": 0.0, "url": None, "caps": None})
            raise refusal
        with _probe_lock:
            if gen == _cache_gen[0]:
                _note_mode_locked(url, status, asked)
        mode = _status_mode(status)
        if mode == "storeless-shared":
            raise _EphemeralRefusal(GPU_OFF_HERE, PERSON_TIER_HINT)
        if mode != "storeless":
            raise _EphemeralRefusal(GPU_OFF_HERE, GPU_OFF_HINT)
    with _probe_lock:
        if _kc()._storeless_fact_holds(url):
            return
    raise KboxMcpError("mcp-timeout", "the KernelBox server's status took longer than its "
                       f"{_mode_fact_ttl_s() - _send_margin_s():.0f} s of usable life to arrive, "
                       "twice, so the run was not sent",
                       hint="the server or the network is slow; run it again")


GPU_LEASE_PREFETCH_OPS = frozenset(("sassrun", "trace", "profile", "ktime",
                                    "sass_trace", "ref_compare", "sweep", "bench_pair"))


# Background calls (lease prefetch, stage-behind uploads, dropped returns) use a session of
# their own: a session admits one call at a time, so on the op's session they would hold up
# its submit and polls by a Modal round trip each (~0.3 s).
_BEHIND_LANE = "behind"


def gpu_lease_prefetch_behind(seconds: float = 5.0) -> None:
    """Fire-and-forget: ask the server for its cooperative GPU lease now, so a co-tenant
    trainer has drained by the time the run asks. Interactive line only, only when the
    server has the tool; ``KSCOPE_GPU_LEASE_PREFETCH=0`` switches it off."""
    if not _flag("KSCOPE_GPU_LEASE_PREFETCH", True):
        return
    if priority_hint() == BACKGROUND:
        return
    pinned = _pinned_boundary()      # same reason as stage_blob_behind
    try:
        url = _mcp.resolve_boundary()[0]
    except KboxMcpError:
        return
    with _lease_off_lock:
        off_at = _kc()._lease_off.get(url)
    if off_at is not None and _kc().time.monotonic() - off_at < _LEASE_OFF_MEMO_S:
        return

    def _ask():
        try:
            with _mcp.using(pinned), _mcp.session_lane(_BEHIND_LANE):
                if _kc().has_tool("gpu_lease_prefetch") is True:   # may list tools: off the op's path
                    r = _mcp.call("gpu_lease_prefetch", {"seconds": seconds}, timeout_s=5.0)
                    if isinstance(r, dict) and r.get("enabled") is False:
                        with _lease_off_lock:
                            _kc()._lease_off[url] = _kc().time.monotonic()
        except Exception:
            pass
    _start_daemon("kbox-lease-prefetch", _ask)


def gpu_catalog(*, live: bool = False, fresh: bool = False) -> dict:
    """The server's GPU catalog, cache first (deployment configuration: a live fetch cost
    48 s of a failing trace with the boundary down). ``live=True`` to validate a gpu_type
    the user just chose, from a probe up to ``_PROBE_CACHE_TTL_S`` old, or ``fresh=True`` too
    for one sent now. Raises KboxMcpError when down and nothing is cached."""
    if not live:
        cached = _kc().cached_probe()
        cat = _valid_catalog((cached or {}).get("gpu_catalog"))
        if cat is not None:
            return cat
    p = _kc().probe(force=True) if fresh else _kc().probe()
    if not p.get("ok"):
        stage = p.get("stage", "mcp-connect")
        raise KboxMcpError(stage, p.get("error", "MCP probe failed"),
                           hint=p.get("hint") or _mcp.stage_hint(stage))
    return p["gpu_catalog"]


def gpu_warm(action: str, *, keep_warm_s: Optional[int] = None,
             gpu_type: Optional[str] = None,
             posture: Optional[str] = None,
             force: bool = False,
             timeout_s: float = 10.0) -> dict:
    """The boundary's ``gpu_warm`` tool: ``status`` (is a container alive), ``set`` (the
    keep-warm window, 0 = off), ``reset`` (back to the boundary's own window) or ``stop`` (end
    the pool's warm worker now; ``force`` stops it even while runs are on it or wait for it, which
    KernelBox grants only to its owner). Plain ``call``: a refusal surfaces at once. A KernelBox
    older than the stop (no ``gpu_warm_stop`` capability) fails it as an ``mcp-tool`` error.
    A stop keeps no session open, since it is rare and may go as a person's own client id."""
    args: dict[str, Any] = {"action": action}
    if keep_warm_s is not None:
        args["keep_warm_s"] = int(keep_warm_s)
    if gpu_type:
        args["gpu_type"] = gpu_type
    if posture is not None:
        args["posture"] = posture
    if action == "stop":
        if force:
            args["force"] = True
        return _mcp.call("gpu_warm", args, timeout_s=timeout_s, keep_open=False)
    return _mcp.call("gpu_warm", args, timeout_s=timeout_s)


def catalog_arch(gpu_type: Optional[str] = None) -> Optional[str]:
    """The sm_arch of ``gpu_type`` (None: the default GPU), or None when unlisted."""
    catalog = _kc().gpu_catalog()
    from .kbox_shapes import catalog_row
    row = catalog_row(catalog.get("gpus") or [], gpu_type or catalog.get("default_gpu_type"))
    return row.get("sm_arch") if row else None


def gpu_type_refusal(gpu_type: Optional[str]) -> Optional[str]:
    """Why a run on ``gpu_type`` cannot happen on this boundary, or None. A dedicated box
    lists every catalog GPU but runs only its own (``selectable: false`` on the rest); a
    cached refusal is confirmed live, so a redeploy that added the GPU is never refused.
    None when nothing is cached or the label is unlisted: the server decides those."""
    if not gpu_type:
        return None

    def _unselectable(cat) -> bool:
        return any(g.get("gpu_type") == gpu_type and g.get("selectable") is False
                   for g in cat.get("gpus") or [])
    cached = _valid_catalog((_kc().cached_probe() or {}).get("gpu_catalog"))
    if cached is None or not _unselectable(cached):
        return None
    try:
        cat = _kc().gpu_catalog(live=True)
    except KboxMcpError:
        return None
    if not _unselectable(cat):
        return None
    runs = sorted(g["gpu_type"] for g in cat.get("gpus") or []
                  if g.get("gpu_type") and g.get("selectable") is not False)
    where = _mcp.current_boundary_name()
    return (f"gpu_type {gpu_type!r} is listed but not selectable on "
            f"{'boundary ' + repr(where) if where else 'this boundary'}, which "
            f"runs {runs}: a cubin built for it would not load there. Pick one "
            f"of {runs} (the request's gpu_type, or the plan's gpu)")


def gpu_type_to_arch(gpu_type: str) -> str:
    arch = _kc().catalog_arch(gpu_type)
    if arch is None:
        raise KboxMcpError("mcp-tool", f"gpu_type {gpu_type!r} not in the server catalog")
    return arch


# per-request ``session`` flag for run_cubin: on KernelBox's local backend, True runs the
# batch in one grouped worker; None = the server's deploy default
_SESSION_OPT = contextvars.ContextVar("kscope_gpu_session_opt", default=None)


def set_session_opt(value):
    if value is not None and not isinstance(value, bool):
        raise ValueError("session must be true, false or absent")
    return _SESSION_OPT.set(value)


def session_opt():
    """The ``session`` flag this request's runs send, or None."""
    return _SESSION_OPT.get()


def reset_session_opt(token) -> None:
    try:
        _SESSION_OPT.reset(token)
    except Exception:
        pass


#: the longest window KernelBox takes (kernelbox.modal_sandbox.GPU_WARM_MAX_S)
KEEP_WARM_MAX_S = 600


def keep_warm_s_error(value) -> Optional[str]:
    """Why ``value`` is not a keep_warm_s KernelBox takes (an integer of seconds from 0 to 600; a
    bool, a float such as 600.9 or 60.0 and a string such as "60" are not), or None."""
    if value is None or (isinstance(value, int) and not isinstance(value, bool)
                         and 0 <= value <= KEEP_WARM_MAX_S):
        return None
    return (f"keep_warm_s must be an integer number of seconds from 0 to {KEEP_WARM_MAX_S}, "
            f"got {value!r}")


# ``whole_step: true``: this dispatch alone lets the caller resume, so a small background
# call takes the server's short lane (studio/kernelbox/docs/MCP_QUEUE.md). Only one-dispatch
# captures declare it, only when the server lists ``capabilities.whole_step_hint``.
_WHOLE_STEP = contextvars.ContextVar("kscope_whole_step", default=False)


@contextlib.contextmanager
def whole_step_scope():
    """Declare the dispatch made inside this block the caller's whole step."""
    token = _WHOLE_STEP.set(os.environ.get("KBOX_MCP_WHOLE_STEP", "").strip() != "0")
    try:
        yield
    finally:
        _WHOLE_STEP.reset(token)


def _with_whole_step(args: dict) -> dict:
    """Add ``whole_step: true`` inside a ``whole_step_scope`` when the server lists
    ``capabilities.whole_step_hint``."""
    if not _WHOLE_STEP.get():
        return args
    try:
        if _kc().capabilities().get("whole_step_hint") is True:
            args["whole_step"] = True
    except Exception:                       # noqa: BLE001 — never fatal
        pass
    return args


# the most queue time one dispatch is credited (the serve's run); the serve's hard op
# timeout grows by the same credit
RUN_QUEUE_CREDIT_MAX_S = 900.0
_QUEUE_CREDIT = contextvars.ContextVar("kscope_queue_credit_s", default=0.0)


def set_queue_credit(seconds: float):
    """Grant this context's dispatches up to ``seconds`` of queue credit; returns the reset
    token."""
    s = float(seconds)
    if not 0.0 <= s <= RUN_QUEUE_CREDIT_MAX_S:
        raise ValueError(f"queue credit must be 0..{RUN_QUEUE_CREDIT_MAX_S:g} s")
    return _QUEUE_CREDIT.set(s)


def reset_queue_credit(token) -> None:
    try:
        _QUEUE_CREDIT.reset(token)
    except Exception:                       # noqa: BLE001
        pass


# KernelBox's queue refusal fields, read from the text when not structured
_QUEUE_FIELD_RES = {
    "queued_id": re.compile(r"queued_id\W{0,4}([A-Za-z0-9][A-Za-z0-9_.:-]{2,95})"),
    "retry_after_s": re.compile(r"retry_after_s\W{0,4}([0-9]+(?:\.[0-9]+)?)"),
}


def queue_fields(obj) -> dict:
    """``{queued_id?, retry_after_s?}`` from a KernelBox refusal (a dict, a
    :class:`KboxMcpError` or a text); ``{}`` from an older server."""
    out: dict = {}

    def _take(d) -> None:
        if not isinstance(d, dict):
            return
        q = d.get("queued_id")
        if "queued_id" not in out and isinstance(q, str) and q.strip():
            out["queued_id"] = q.strip()[:96]
        r = d.get("retry_after_s")
        if "retry_after_s" not in out and isinstance(r, (int, float)) \
                and not isinstance(r, bool) and 0 <= r < 86400:
            out["retry_after_s"] = float(r)
        for k in ("reply", "detail", "error"):
            if isinstance(d.get(k), dict):
                _take(d[k])
    text = obj if isinstance(obj, str) else None
    if isinstance(obj, KboxMcpError):
        _take(obj.detail)
        text = str(obj)
    elif isinstance(obj, dict):
        _take(obj)
        text = obj.get("error") if isinstance(obj.get("error"), str) else None
    if isinstance(text, str):
        brace = text.find("{")
        if brace >= 0:
            try:
                _take(json.loads(text[brace:]))
            except (ValueError, TypeError):
                pass
        for k, rx in _QUEUE_FIELD_RES.items():
            if k in out:
                continue
            m = rx.search(text)
            if m:
                out[k] = (m.group(1) if k == "queued_id" else float(m.group(1)))
    return out


def _refusal_hint(e: KboxMcpError) -> str:
    """The hint for a missing-boundary refusal: compile only's own, else a hosted studio's
    (the refusal's), else the operator recipe for a missing configuration."""
    own = _mcp.offline_setting()
    if own is not None and own[1]:
        return own[1]
    if _audience.audience() == "hosted" and e.hint:
        return e.hint
    return _mcp.stage_hint("mcp-config")


def boundary_state() -> dict:
    """The boundary as one config resolution sees it (no network): ``{ok, why, hint, url,
    operator_words}``, all from that one answer so a newly published address never mixes
    with another cause's hint. No ``url`` for the two setup causes."""
    try:
        url, _token, _label = _mcp.resolve_boundary()
    except KboxMcpError as e:
        return {"ok": False, "why": str(e), "hint": _refusal_hint(e),
                "url": (None if e.reason in _mcp.SETUP_REASONS
                        else _mcp.endpoint_url()),
                "operator_words": e.operator_words}
    return {"ok": True, "why": None, "hint": None, "url": url, "operator_words": None}


def unconfigured_words(why_seen: Optional[str] = None) -> Tuple[str, str]:
    """``(why, hint)`` for a missing boundary, from one resolution, after ``configured()``
    said no; configured by now, the hint is "try again"."""
    st = boundary_state()
    if not st["ok"]:
        return st["why"], st["hint"]
    if _audience.audience() == "hosted":
        return why_seen or _audience.PENDING[0], _audience.PENDING[1]
    return why_seen or "no KernelBox MCP boundary is configured", _mcp.stage_hint("mcp-config")


def operator_words() -> Optional[dict]:
    """rsi_core's ``{error, hint}`` when a hosted studio's setup words replaced them."""
    return boundary_state()["operator_words"]


def _plain_hint(stage: str) -> str:
    """The plain hint for ``stage``; a hosted studio's own unnamed KernelBox gets the
    studio's connect words."""
    if (stage == "mcp-connect" and _audience.audience() == "hosted"
            and _mcp.current_boundary_name() is None):
        return _audience.CONNECT_HINT
    return _PLAIN_HINTS[stage]


def user_refusal(e: KboxMcpError) -> Tuple[str, Optional[str], dict]:
    """``(error, hint, queue fields)`` for a dispatch refusal a user or agent reads: no
    operator words, the busy wording when queued, and ``retry_after_s`` first."""
    text = _OPERATOR_PAREN_RE.sub("", _ENV_PAREN_RE.sub("", str(e)))
    hint = e.hint
    if e.stage in _PLAIN_HINTS and (not hint or _OPERATOR_WORDS_RE.search(hint)):
        hint = _plain_hint(e.stage)
    if _AGENT_CAP_RE.search(text):
        text = f"{TOO_MANY_RUNS} (KernelBox: {text})"
        hint = TOO_MANY_RUNS
    q = queue_fields(e)
    if q.get("queued_id") and "your request is queued" not in text:
        text += (f" (the GPU is busy or starting; your request is queued "
                 f"(id {q['queued_id']}))")
    if q.get("retry_after_s") is not None:
        hint = f"retry after {q['retry_after_s']:g} s" + (f"; {hint}" if hint else "")
    return text, hint, q
