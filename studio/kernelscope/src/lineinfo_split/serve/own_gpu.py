"""Your own Modal GPU on a person's serve: a stamped GPU op's KernelBox calls, made by the page.

A person who links their browser to a KernelBox in their own Modal workspace (docs/OWN_GPU.md) runs
their GPU ops there, and only their tab can reach it, because only the tab holds the link's key. The
tab stamps such an op's request with ``X-KScope-GPU-Job: <rid>`` (16 random bytes in base64url) and
asks for ``application/x-ndjson``. The op runs on its kernel's ``#page`` lane (lanes.py), whose
worker inherits one end of a socketpair as ``KBOX_MCP_RELAY_FD`` for its whole life, so every
KernelBox call that process makes goes over it (rsi_core._mcp_relay.relay_call) and it has no other path to
any KernelBox. This module is the serve's end of that socket:

- :class:`PageRelay`, one per page worker, reads the worker's calls and hands each to the stamped op
  running in the worker right now (:meth:`PageRelay.bind`), or fails it at once with
  ``page_gpu_ended`` when none is.
- :class:`PageJob`, one per stamped request, writes each call as a ``kbox_call`` line on that
  request's own streamed reply and waits for the tab's answer. So a call reaches only the request
  that made it. Just before the result line it sends a ``batch_cancel`` for every run the op
  submitted and never collected.
- :class:`PageCalls`, one per serve, holds the calls waiting for an answer by call id, and takes the
  tab's ``POST /api/gpu_relay/answer`` in parts of at most 4 MiB, because the person's front refuses
  a body over 8 MiB (validate.py:_MAX_BODY). It checks the id and the answering session before it
  reads a part's body, keeps the parts until the last one arrives, then parses the text once and
  hands it to the waiting call. An ended call leaves a tombstone, so a late answer is told
  ``call_ended`` (the tab then cancels what that answer started) rather than ``unknown_call``.

It is offered on a person's own backend under ``--retention personal`` (people.py), where every
request is that one person's, so each person's ops, page workers and calls live in their own
processes. Any other serve offers it only to its owner and admins (:func:`relays`), so only their
stamped ops ever run in its page workers, and each page worker serves one person for its whole life
(:meth:`PageRelay.serves`). The session an answer is checked against is the person
(principal.person_of).
"""
from __future__ import annotations

import base64
import hmac
import json
import os
import queue as _queue
import re
import secrets
import threading
from rsi_core import forksafe
import time
from typing import Callable, Dict, Optional, Tuple

from rsi_core import fdwait
from rsi_core import mcp as _mcp

JOB_HEADER = "X-KScope-GPU-Job"
CALL_HEADER = "X-KScope-Call"
PART_HEADER = "X-KScope-Part"
ANSWER_PATH = "/api/gpu_relay/answer"
NDJSON = "application/x-ndjson"
# The GPU ops a person runs on their own kernels. CompileIQ's tools are not among them, because they
# are not among the ones KernelBox lets a page call (kbox_client.RELAYED_TOOLS).
OPS = frozenset(("sassrun", "project_run", "bench_pair", "profile", "ktime", "trace", "sass_trace"))
PART_MAX_BYTES = 4 << 20
PARTS_MAX = 24
# A KernelBox answer can carry a run's outputs inline, up to 64 MiB an item (mcp_exec.py), which is
# about 85 MiB as base64 JSON.
ANSWER_MAX_BYTES = 96 << 20
ERROR_MAX_BYTES = 64 << 10
SUBMIT_MAX_BYTES = 1 << 20
TEXT_MAX = 4000
HEARTBEAT_S = 15.0                # a {} line while nothing else is written, so no proxy times out
CANCEL_TIMEOUT_S = 15.0           # the time the page gets for a cancel sent at the op's end
# A call's tombstone outlives the call's deadline by this much, so a late answer is still told
# call_ended (and the page cancels what it started) rather than unknown_call.
TOMB_KEEP_S = 60.0
PEER_CHECK_S = 1.0                # how often a waiting call checks that its page is still there
# Modal ends a web request at 150 s, and the page's call to its KernelBox is one.
MAX_CALL_TIMEOUT_S = 120.0

ARCH_CODE = "gpu_arch_not_built_here"
UNKNOWN_CALL = "unknown_call"
ALREADY_ANSWERED = "already_answered"
CALL_ENDED = "call_ended"
NO_ANSWER_STAGE = "page_gpu_no_answer"
ENDED_STAGE = "page_gpu_ended"
GONE_STAGE = "page_gpu_gone"

_RID = re.compile(r"[A-Za-z0-9_-]{22}")
_CALL_ID = re.compile(r"[A-Za-z0-9_-]{32}")
_PART = re.compile(r"(0|[1-9][0-9]?)/([1-9][0-9]?)")
_CODE = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_KIND = re.compile(rb'\s*\{\s*"(result|error)"\s*:')


def refusal(status: int, code: str, error: str, hint: Optional[str] = None) -> Tuple[int, dict]:
    out = {"ok": False, "stage": "gpu_relay", "code": code, "error": error}
    if hint:
        out["hint"] = hint
    return status, out


def relays(srv, actor=None) -> bool:
    """Whether this serve runs ``actor``'s stamped ops. A person's own backend
    (``LiveServer.person``) runs every request's, because each one is that person's. Any other
    serve, a shared serve or a personal front's root, runs only a human admin's (principal.resolve_role, from
    KSCOPE_ADMINS, where the self-host install lists its owner), so no one else's stamped op ever
    shares its page workers, and a non-admin or an agent is refused. An install that turned Your Modal GPU off
    relays nobody's, so the page shows no such entry (kbox_link.turned_off)."""
    from .kbox_link import turned_off
    if turned_off():
        return False
    if getattr(srv, "person", None) is not None:
        return True
    a = str(actor or "")
    if not a.startswith("human:"):
        return False
    from .principal import resolve_role
    return resolve_role(a) == "admin"


def pinned(srv) -> Optional[dict]:
    """``{"gpu_type", "sm_arch"}`` on a serve pinned to its GPU type (KSCOPE_PIN_GPU_TYPE=1 with a
    --gpu-type), whose builds load only on GPUs of that arch, else None."""
    if (os.environ.get("KSCOPE_PIN_GPU_TYPE") or "").strip() != "1":
        return None
    gpu_type = getattr(srv, "gpu_type", None)
    if not gpu_type:
        return None
    from ..launch.gpu import in_tree_sm_arch
    arch = in_tree_sm_arch(gpu_type) or getattr(srv, "compile_only_arch", None) or getattr(srv, "arch", None)
    return {"gpu_type": gpu_type, "sm_arch": arch} if arch else None


def status_block(srv, actor=None) -> Optional[dict]:
    """``serve_mode.own_gpu`` of GET /api/status, or None where this serve does not relay for
    ``actor``. A person's backend has its root's answer to whether setup is offered, because its
    jail cannot read the bundle's path secret; any other serve reads it here."""
    if not relays(srv, actor):
        return None
    setup = getattr(srv, "_own_gpu_setup", None)
    if setup is None:
        # the check hashes the bundle, so a root serve keeps a yes, as a person's backend keeps its
        # root's answer; a no is asked again, in case the bundle arrives after the serve started
        setup = setup_offered()
        if setup:
            srv._own_gpu_setup = True
    out = {"header": JOB_HEADER, "answer": ANSWER_PATH, "ops": sorted(OPS), "setup": bool(setup)}
    pin = pinned(srv)
    if pin is not None:
        out["pinned"] = pin
    return out


def setup_offered() -> bool:
    """Whether GET /api/kbox_link/cell has a bundle to offer, asked by the root when it starts a
    person's backend, because the backend's jail cannot read the bundle's path secret."""
    from . import kbox_link
    d = kbox_link.bundle_dir()
    return d is not None and kbox_link.path_token() is not None and kbox_link.current_sha(d) is not None


def job_rid(headers) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    """The request's ``X-KScope-GPU-Job`` rid -> ``(rid, None)``, ``(None, None)`` when there is none,
    or ``(None, refusal)`` for a value that is not 16 bytes in canonical unpadded base64url."""
    raw = headers.get(JOB_HEADER)
    if raw is None:
        return None, None
    rid = str(raw).strip()
    ok = bool(_RID.fullmatch(rid))
    if ok:
        b = base64.urlsafe_b64decode(rid + "==")
        ok = len(b) == 16 and base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii") == rid
    if not ok:
        return None, refusal(400, "bad_gpu_job",
                             f"{JOB_HEADER} names the request's GPU job as 16 random bytes in base64url.")
    return rid, None


def stamp_refusal(srv, op_name: Optional[str], headers,
                  actor=None) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    """A stamped request's rid, or its refusal before any stream: a malformed rid, a serve that does
    not relay for ``actor``, an op outside :data:`OPS`, or a request that did not ask for the stream."""
    rid, bad = job_rid(headers)
    if bad is not None:
        return None, bad
    if not relays(srv, actor):
        return None, refusal(400, "page_gpu_unsupported",
                             "This server does not run GPU work on your own Modal GPU.",
                             "Choose the Included GPU instead.")
    if op_name is not None and op_name.startswith("compileiq_"):
        # KernelBox lets a page call no CompileIQ tool yet (kbox_client.RELAYED_TOOLS)
        return None, refusal(400, "page_gpu_op", "CompileIQ does not run on your own GPU yet.",
                             "Choose the Included GPU to tune with CompileIQ.")
    if op_name not in OPS:
        return None, refusal(400, "page_gpu_op",
                             f"{op_name or 'this request'} does not run on your own GPU.",
                             "Run it on the Included GPU, or choose one of: " + ", ".join(sorted(OPS)) + ".")
    if NDJSON not in str(headers.get("Accept") or ""):
        return None, refusal(400, "page_gpu_needs_stream", "Your own GPU needs the streamed request.",
                             f"Send the request with Accept: {NDJSON}.")
    return rid, None


def arch_refusal(pin: Optional[dict], gpu_type) -> Optional[Tuple[int, dict]]:
    """Why a stamped op cannot run on ``gpu_type``, or None. A pinned serve builds only for its own
    arch, so the person's GPU must be able to load those builds; their KernelBox refuses a type it
    does not offer. An unpinned serve builds for the request's gpu_type, so nothing is checked."""
    if pin is None or gpu_type in (None, ""):
        return None
    if not isinstance(gpu_type, str):
        return refusal(400, ARCH_CODE, "gpu_type is the name of a GPU type")
    gt = gpu_type.strip()
    if gt.lower() == pin["gpu_type"].lower():
        return None
    from ..launch.gpu import arch_accepts, in_tree_sm_arch
    server_arch = pin["sm_arch"]
    arch = in_tree_sm_arch(gt)
    if arch is not None and arch_accepts(arch, server_arch):
        return None
    why = (f"gpu_type {gt[:40]!r} is not in the GPU catalog, so this server cannot tell whether it "
           f"loads this server's {server_arch} builds" if arch is None
           else f"this server builds for {server_arch}, and {gt} ({arch}) cannot load those builds")
    return refusal(400, ARCH_CODE, why,
                   f"On your own GPU, pick a GPU type that runs {server_arch}, such as {pin['gpu_type']}.")


class PageCallError(RuntimeError):
    """A page call that failed, in the KboxMcpError shape the relay passes to the worker (stage,
    message, hint), so the op reports the stage as its code."""

    def __init__(self, stage: str, message: str, hint: Optional[str] = None):
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.hint = hint


class _Call:
    """A call an op waits on. At hand-off the registry swaps in a :class:`_Tomb`, so from then on only
    the waiting op holds the call and its answer, and it takes the answer off at once."""
    __slots__ = ("sid", "tool", "event", "answer", "state", "keep_until", "parts", "taken", "buf",
                 "kind")

    def __init__(self, sid: str, tool: str, keep_until: float):
        self.sid = sid
        self.tool = tool                       # which cap its answer gets
        self.event = threading.Event()
        self.answer: Optional[dict] = None     # set only at hand-off
        self.state = "open"                    # or "reading" while a part's body is read
        self.keep_until = keep_until           # when its tombstone may go
        self.parts = 0                         # the part count the first part named; 0 before it
        self.taken = 0                         # how many parts it has taken
        self.buf = bytearray()                 # the parts taken so far
        self.kind = None                       # b"result" or b"error", from the first part


class _Tomb:
    """What is left of a call that has ended: its session and whether it was answered, never its data."""
    __slots__ = ("sid", "answered", "keep_until")

    def __init__(self, sid: str, answered: bool, keep_until: float):
        self.sid = sid
        self.answered = answered
        self.keep_until = keep_until


class _Runs:
    """The KernelBox runs an op submitted at the page's KernelBox, by submission id, so the ones it
    leaves behind are cancelled when it ends. A run opens from a submit_cubin_batch answer and closes
    on the op's own batch_cancel, a batch_result that says it finished, or an unknown-submission
    error."""

    def __init__(self):
        self.open: set = set()

    def note(self, tool: str, args, result=None, failed: Optional[str] = None) -> None:
        if tool == "submit_cubin_batch" and isinstance(result, dict):
            sub = result.get("submission_id")
            if isinstance(sub, str) and sub:
                self.open.add(sub)
        asked = args.get("submission_id") if isinstance(args, dict) else None
        if not isinstance(asked, str):
            return
        if failed is not None:
            if "unknown submission" in failed.lower():
                self.open.discard(asked)
        elif tool == "batch_cancel":
            self.open.discard(asked)
        elif tool == "batch_result" and isinstance(result, dict) and not result.get("pending"):
            self.open.discard(asked)           # it answered the job's end, so nothing runs


class PageJob:
    """The page caller of one stamped request, and that request's emit, made safe for two threads."""

    def __init__(self, calls: "PageCalls", sid: str, rid: str, emit: Callable[[dict], None],
                 peer_gone: Optional[Callable[[], bool]] = None):
        self._calls = calls
        # whether the request's connection has closed or reset; a waiting call checks it, because a
        # call line written after the page went away sits in the socket buffer and never fails
        self._peer_gone = peer_gone
        self._gone = False
        self.sid = sid
        self.rid = rid
        self._emit = emit
        self._line_lock = threading.Lock()     # one line at a time on the request's stream
        self._state_lock = threading.Lock()
        self._closed = False
        self._waiting: Dict[str, tuple] = {}   # call id -> (call, tool, args)
        self._runs = _Runs()
        self.last_line = time.monotonic()

    def emit(self, obj: dict) -> None:
        """The request's emit, for every line of its stream. The result line closes the job first, so
        no call line follows it, and cancels the KernelBox runs the op left uncollected, through the
        page."""
        with self._line_lock:
            if isinstance(obj, dict) and "result" in obj:
                self.close()
                with self._state_lock:
                    left = sorted(self._runs.open)
                    self._runs.open.clear()
                try:
                    for sub in left:
                        self._send_cancel(sub)
                except OSError:
                    pass                       # the page went away; the result line will say so
            self._emit(obj)
            self.last_line = time.monotonic()

    def heartbeat(self) -> bool:
        """Write ``{}`` when nothing was written for :data:`HEARTBEAT_S`; False once the job closed."""
        with self._line_lock:
            if self._closed:
                return False
            if time.monotonic() - self.last_line >= HEARTBEAT_S:
                self._emit({})
                self.last_line = time.monotonic()
        return True

    def close(self) -> None:
        """No more calls: a waiting one ends now with ``page_gpu_ended``, and a later answer to it is
        ``call_ended``. An answer handed over and not yet taken still counts for the runs it started,
        so the result line cancels them."""
        with self._state_lock:
            self._closed = True
            waiting = list(self._waiting.items())
            self._waiting.clear()
            for cid, (call, tool, args) in waiting:
                self._note(tool, args, self._calls.finish(cid, call))
                call.event.set()               # woken with no answer: ended

    def _note(self, tool: str, args, answer: Optional[dict]) -> None:
        """Track the runs an answer started or ended. The caller holds _state_lock."""
        if answer is None:
            return
        err = answer.get("error")
        if err is not None:
            self._runs.note(tool, args, failed=err["error"])
        else:
            self._runs.note(tool, args, answer["result"])

    def _send_cancel(self, sub: str) -> None:
        # nobody waits for a cancel's answer, so its id is a tombstone from the start: the answer is
        # call_ended and never stored
        cid = self._calls.open_ended(self.sid, CANCEL_TIMEOUT_S)
        self._emit({"kbox_call": {"id": cid, "tool": "batch_cancel", "args": {"submission_id": sub},
                                  "timeout_s": CANCEL_TIMEOUT_S, "rid": self.rid}})

    def call_tool(self, tool: str, args: dict, *, timeout_s: float) -> dict:
        """One KernelBox call through the page: a kbox_call line on the request's stream, then its
        answer. It waits a little less than the relay's own deadline, so a missing answer ends with
        this named code rather than the relay's generic timeout."""
        timeout_s = max(0.0, min(float(timeout_s), MAX_CALL_TIMEOUT_S))
        wait_s = max(0.0, timeout_s - min(2.0, timeout_s / 5))
        with self._state_lock:
            if self._closed:
                raise PageCallError(ENDED_STAGE, "the request that made this GPU op has ended")
            if self._gone:
                raise PageCallError(GONE_STAGE, "the page that made this GPU op went away")
            cid, call = self._calls.open(self.sid, tool, wait_s)
            self._waiting[cid] = (call, tool, args)
        answer, answered, mine, gone = None, False, False, False
        try:
            line = {"kbox_call": {"id": cid, "tool": tool, "args": args,
                                  "timeout_s": round(wait_s, 1), "rid": self.rid}}
            with self._line_lock:
                if self._closed:               # the result line may already be out
                    raise PageCallError(ENDED_STAGE, "the request that made this GPU op has ended")
                try:
                    self._emit(line)
                    self.last_line = time.monotonic()
                except OSError:
                    self._gone = True
                    raise PageCallError(GONE_STAGE, "the page that made this GPU op went away") from None
            deadline = time.monotonic() + wait_s
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                if call.event.wait(min(left, PEER_CHECK_S)):
                    answered = True
                    break
                if self._peer_gone is not None and self._peer_gone():
                    gone = self._gone = True   # every later call of this op ends at once too
                    break
        finally:
            # Taking the answer and ending the call happen under one lock with close(), so an answer
            # the serve accepted is either handed to the op or noted for the result line's cancels.
            with self._state_lock:
                mine = self._waiting.pop(cid, None) is not None
                if mine:
                    answer = self._calls.finish(cid, call)
                    self._note(tool, args, answer)
        if answer is None:
            if gone:
                raise PageCallError(GONE_STAGE, "the page that made this GPU op went away")
            if answered or not mine:
                raise PageCallError(ENDED_STAGE, "the request that made this GPU op has ended")
            raise PageCallError(NO_ANSWER_STAGE, f"the page did not answer {tool} within {wait_s:g} s",
                                "Keep the CUDA Explorer tab open while a GPU op runs, and check its "
                                "KernelBox link.")
        err = answer.get("error")
        if err is not None:
            raise PageCallError(err["code"], err["error"], err.get("hint"))
        return answer["result"]


_CALLS_LOCK = forksafe.fresh(threading.Lock())


def calls_of(srv) -> "PageCalls":
    """The serve's one :class:`PageCalls`, made on first use."""
    with _CALLS_LOCK:
        calls = srv.__dict__.get("_page_calls")
        if calls is None:
            calls = srv.__dict__["_page_calls"] = PageCalls()
        return calls


class PageCalls:
    """One serve's outstanding page calls and its answer route."""

    def __init__(self):
        self._lock = threading.Lock()
        self._calls: Dict[str, object] = {}     # call id -> _Call (live) or _Tomb (ended)

    def job(self, sid: str, rid: str, emit, peer_gone=None) -> PageJob:
        return PageJob(self, sid, rid, emit, peer_gone=peer_gone)

    def open(self, sid: str, tool: str, timeout_s: float) -> Tuple[str, _Call]:
        """A new call to ``tool`` for ``sid`` that an op will wait on for ``timeout_s``."""
        cid = secrets.token_urlsafe(24)
        now = time.monotonic()
        call = _Call(sid, tool, now + timeout_s + TOMB_KEEP_S)
        with self._lock:
            self._sweep_locked(now)
            self._calls[cid] = call
        return cid, call

    def open_ended(self, sid: str, timeout_s: float) -> str:
        """An id for a call nobody waits on (a cancel sent as its op ends): a tombstone from the start."""
        cid = secrets.token_urlsafe(24)
        now = time.monotonic()
        with self._lock:
            self._sweep_locked(now)
            self._calls[cid] = _Tomb(sid, False, now + timeout_s + TOMB_KEEP_S)
        return cid

    def finish(self, cid: str, call: _Call) -> Optional[dict]:
        """The op is done waiting on ``cid``: the answer handed over to it, taken off the call, or None.
        A call that got none becomes a tombstone, so its late answer is ``call_ended``."""
        with self._lock:
            if self._calls.get(cid) is call:
                self._calls[cid] = _Tomb(call.sid, False, call.keep_until)
            answer, call.answer = call.answer, None
            call.buf = bytearray()
        return answer

    def waiting(self) -> int:
        with self._lock:
            return sum(1 for e in self._calls.values() if isinstance(e, _Call))

    def _sweep_locked(self, now: float) -> None:
        for cid in [c for c, e in self._calls.items() if isinstance(e, _Tomb) and e.keep_until <= now]:
            del self._calls[cid]

    def answer(self, sid: Optional[str], headers, read: Callable[[int], bytes]) -> Tuple[int, dict]:
        """One part of ``POST /api/gpu_relay/answer`` for session ``sid``, its body read with ``read``.
        Everything the headers say is checked, and the call claimed, before the body is read."""
        if not sid:
            return refusal(400, "bad_session_key", "This answer has no session.",
                           "Sign in again in this tab.")
        cid = str(headers.get(CALL_HEADER) or "").strip()
        part = _PART.fullmatch(str(headers.get(PART_HEADER) or "").strip())
        ctype = (headers.get("Content-Type") or "").split(";")[0].strip()
        lengths = headers.get_all("Content-Length") or []
        if not _CALL_ID.fullmatch(cid):
            return _bad(f"{CALL_HEADER} names the call")
        if part is None or not int(part.group(1)) < int(part.group(2)) <= PARTS_MAX:
            return _bad(f"{PART_HEADER} is <k>/<n>, k from 0 to n-1, n from 1 to {PARTS_MAX}")
        if ctype != "application/octet-stream":
            return _bad("an answer part is application/octet-stream")
        if headers.get("Transfer-Encoding") is not None or len(lengths) != 1 \
                or not str(lengths[0]).strip().isdigit():
            return _bad("an answer part has exactly one Content-Length")
        k, n, length = int(part.group(1)), int(part.group(2)), int(lengths[0])
        with self._lock:
            self._sweep_locked(time.monotonic())
            call = self._calls.get(cid)
            if call is None or not hmac.compare_digest(call.sid, sid):
                return _unknown()
            if isinstance(call, _Tomb):
                return _already_answered() if call.answered else _call_ended()
            if call.state != "open":
                return _bad("another part of this answer is still being read")
            if k != call.taken or (call.parts and n != call.parts):
                return _bad(f"part {k}/{n} is out of order: the next is part {call.taken}")
            got = len(call.buf) + length
            big = (_too_large("An answer part", PART_MAX_BYTES, "Send parts of at most 4 MiB.")
                   if length > PART_MAX_BYTES else _too_large() if got > ANSWER_MAX_BYTES
                   else _too_large("A submit_cubin_batch answer", SUBMIT_MAX_BYTES)
                   if call.tool == "submit_cubin_batch" and got > SUBMIT_MAX_BYTES
                   else _too_large("An error answer", ERROR_MAX_BYTES, "Send a shorter error.")
                   if call.kind == b"error" and got > ERROR_MAX_BYTES else None)
            if big is not None:
                # the page answers a 413 with a short error answer for the same call, from part 0
                _restart(call)
                return big
            call.state = "reading"
        try:
            body = _read_body(read, length)
            if body is None:
                return _bad("the answer part ended before its Content-Length")
            if k == 0:
                m = _KIND.match(body)
                if m is None:
                    return _bad('an answer is {"result": ...} or {"error": {...}}')
                if m.group(1) == b"error" and (n > 1 or length > ERROR_MAX_BYTES):
                    return _too_large("An error answer", ERROR_MAX_BYTES, "Send a shorter error.")
            with self._lock:
                if self._calls.get(cid) is not call:
                    return _call_ended()       # the call ended while the part was read
                if k == 0:
                    call.kind, call.parts = m.group(1), n
                call.buf += body
                call.taken = k + 1
                if call.taken < n:
                    return 200, {"ok": True}
                text = bytes(call.buf)
                _restart(call)
            answer, problem = parse_answer(text)
            text = None
            if problem is not None:
                return _bad(problem)           # the call waits for another answer (an error, say)
            with self._lock:
                if self._calls.get(cid) is not call:
                    return _call_ended()
                # hand-off: the answer goes to the waiting op, and the registry keeps only a tombstone
                self._calls[cid] = _Tomb(call.sid, True, call.keep_until)
                call.answer = answer
                call.event.set()
            return 200, {"ok": True}
        finally:
            with self._lock:
                if call.state == "reading":
                    call.state = "open"


def _frame(msg: dict) -> Optional[bytes]:
    """``msg`` as one relay frame's body, or None when it is not UTF-8 text or is over the worker's
    frame limit (rsi_core.mcp.RELAY_MAX_FRAME_BYTES)."""
    try:
        body = json.dumps(msg, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    except (UnicodeEncodeError, ValueError, TypeError, RecursionError):
        return None
    return body if len(body) <= _mcp.RELAY_MAX_FRAME_BYTES else None


def _restart(call: _Call) -> None:
    """Drop the parts a call has taken, so its next answer starts at part 0. The caller holds
    PageCalls._lock."""
    call.buf, call.taken, call.parts, call.kind = bytearray(), 0, 0, None


def parse_answer(raw: bytes) -> Tuple[Optional[dict], Optional[str]]:
    """``{"result"}`` or ``{"error": {"code", "error", "hint"?}}`` -> (answer, None) or (None, why)."""
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, "the answer is a JSON object"
    if not isinstance(body, dict):
        return None, "the answer is a JSON object"
    if len(body) != 1 or not ({"result", "error"} & set(body)):
        return None, "an answer carries result or error, and nothing else"
    if "result" in body:
        if not isinstance(body["result"], dict):
            return None, "result is the KernelBox tool's result object"
        return body, None
    err = body["error"]
    if not isinstance(err, dict) or set(err) - {"code", "error", "hint"}:
        return None, "error is an object with code, error and hint"
    if not isinstance(err.get("code"), str) or not _CODE.fullmatch(err["code"]):
        return None, "error.code is lowercase letters, digits, _ and -, starting with a letter"
    for k in ("error", "hint"):
        v = err.get(k)
        if (k == "error" and not isinstance(v, str)) or (v is not None and not isinstance(v, str)) \
                or (isinstance(v, str) and len(v) > TEXT_MAX):
            return None, f"error.{k} is a string of at most {TEXT_MAX} characters"
    return body, None


def _read_body(read: Callable[[int], bytes], n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = read(min(n - len(buf), 1 << 20))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def _bad(why: str) -> Tuple[int, dict]:
    return refusal(400, "bad_answer", why)


def _unknown() -> Tuple[int, dict]:
    return refusal(404, UNKNOWN_CALL, "This server is not waiting for an answer to that call.",
                   "The call ended, or it belongs to another session.")


def _call_ended() -> Tuple[int, dict]:
    return refusal(409, CALL_ENDED, "That call ended before its answer came, so the answer was not used.",
                   "Cancel any KernelBox run the answer started (batch_cancel with its submission_id).")


def _already_answered() -> Tuple[int, dict]:
    return refusal(409, ALREADY_ANSWERED, "That call already has an answer.")


def _too_large(what: str = "The answer", cap: int = ANSWER_MAX_BYTES,
               hint: str = "Send an error answer for the same id instead.") -> Tuple[int, dict]:
    size = f"{cap >> 20} MiB" if cap >= 1 << 20 else f"{cap >> 10} KiB"
    return refusal(413, "answer_too_large", f"{what} is larger than {size}.", hint)


class PageRelay:
    """The serve's end of one page worker's relay socket, for the worker's whole life.

    One thread reads the worker's frames (rsi_core.mcp's relay protocol). A ``kbox`` call goes to the
    stamped op bound to this worker right now, on a thread of its own, and its answer goes back as one
    result or error frame; with no op bound it fails at once with ``page_gpu_ended``. A worker serves
    the person of its first op for its whole life (:meth:`serves`), so a helper left over from one op
    can reach the page only during the same person's next stamped op on the same kernel. A ``kbox_cancel`` (rsi_core._mcp_relay.relay_cancel) is answered out of band, beside any call in
    flight. The read thread is the only writer, and it closes the socket when the worker closes its
    end or :meth:`stop` is called."""

    def __init__(self, sock):
        from ..kbox_client import RELAYED_TOOLS
        self._sock = sock
        self._sock.setblocking(False)
        self._fd = sock.fileno()
        self._allowed = RELAYED_TOOLS
        self._stop = threading.Event()
        self._job_lock = threading.Lock()
        self._job: Optional[PageJob] = None
        self._sid: Optional[str] = None      # the person this worker serves, from its first op
        self._later: list = []               # call frames read while another call ran, in order
        self._cancels: dict = {}             # cancel id -> (deadline, answer queue)
        self._thread = threading.Thread(target=self._serve, name="own-gpu-relay", daemon=True)

    def start(self) -> "PageRelay":
        self._thread.start()
        return self

    def serves(self, sid: str) -> bool:
        """Whether this worker may run ``sid``'s stamped op: it has run none yet, or only theirs."""
        with self._job_lock:
            return self._sid in (None, sid)

    def bind(self, job: Optional[PageJob]) -> None:
        with self._job_lock:
            if job is not None and self._sid not in (None, job.sid):
                # op_runner retires a worker before another person's op reaches it (serves)
                raise RuntimeError("a page worker serves one person")
            if job is not None:
                self._sid = job.sid
            self._job = job

    def unbind(self, job: PageJob) -> None:
        with self._job_lock:
            if self._job is job:
                self._job = None

    def stop(self) -> None:
        # the read thread owns the socket and closes it; it sees the flag within half a second
        self._stop.set()

    def _call_tool(self, tool: str, args: dict, timeout_s: float) -> dict:
        with self._job_lock:
            job = self._job
        if job is None:
            raise PageCallError(ENDED_STAGE, "no GPU op of your page is running in this worker now")
        return job.call_tool(tool, args, timeout_s=timeout_s)

    def _serve(self) -> None:
        try:
            while not self._stop.is_set():
                self._flush()
                if self._later:
                    msg = self._later.pop(0)
                else:
                    try:
                        msg = self._recv()
                    except (EOFError, OSError, ValueError, TimeoutError):
                        return               # the worker closed its end, or broke the protocol
                self._handle(msg)
        finally:
            with self._job_lock:
                self._job = None
            try:
                self._sock.close()
            except OSError:
                pass

    def _handle(self, msg: dict) -> None:
        rid = msg.get("id")
        if msg.get("kind") == "kbox_cancel" and isinstance(rid, int):
            self._answer_cancel(msg)
            return
        if msg.get("kind") != "kbox" or not isinstance(rid, int):
            return                           # a frame nothing can be addressed to
        tool = msg.get("tool")
        if not isinstance(tool, str) or tool not in self._allowed:
            self._error(rid, "mcp-tool", f"{str(tool)[:40]!r} is not a tool your own GPU's KernelBox "
                        "offers a page")
            return
        args = msg.get("args")
        if not isinstance(args, dict):
            args = {}
        from ..kbox_client import relayed_arg_refusal
        why = relayed_arg_refusal(tool, args)
        if why is not None:
            self._error(rid, "mcp-tool", why)
            return
        try:
            timeout_s = float(msg.get("timeout_s") or 60.0)
        except (TypeError, ValueError):
            timeout_s = 60.0
        self._run_call(rid, tool, args, max(0.0, min(timeout_s, MAX_CALL_TIMEOUT_S)))

    def _run_call(self, rid: int, tool: str, args: dict, timeout_s: float) -> None:
        events: "_queue.Queue" = _queue.Queue()

        def _run():
            try:
                events.put(("result", self._call_tool(tool, args, timeout_s)))
            except BaseException as e:       # noqa: BLE001 - mapped to an error frame
                events.put(("error", e))

        threading.Thread(target=_run, name="own-gpu-relay-call", daemon=True).start()
        deadline = time.monotonic() + timeout_s
        while True:
            if self._stop.is_set() or not self._read_beside():
                return
            self._flush()
            left = deadline - time.monotonic()
            if left <= 0:
                self._error(rid, "mcp-timeout", f"{tool} ran past its {timeout_s:g}s deadline")
                return
            try:
                item = events.get(timeout=min(left, 0.1))
            except _queue.Empty:
                continue
            if item[0] == "result":
                res = item[1]
                self._send({"kind": "kbox", "id": rid,
                            "result": res if isinstance(res, dict) else {"value": res}})
            else:
                exc = item[1]
                stage = getattr(exc, "stage", None)
                if isinstance(stage, str) and stage:
                    self._error(rid, stage, str(getattr(exc, "message", None) or exc),
                                getattr(exc, "hint", None))
                else:
                    self._error(rid, "mcp-tool", f"{tool} failed: {type(exc).__name__}")
            return

    def _read_beside(self) -> bool:
        """Read what the worker sent while a call runs: answer each cancel now, and keep a call for
        after this one -> False once the worker closed the relay or broke it."""
        while True:
            try:
                if not fdwait.readable(self._fd, 0):
                    return True
                msg = self._recv()
            except (EOFError, OSError, ValueError, TimeoutError):
                self._stop.set()
                return False
            if msg.get("kind") == "kbox_cancel":
                self._answer_cancel(msg)
            elif msg.get("kind") == "kbox":
                self._later.append(msg)

    def _answer_cancel(self, msg: dict) -> None:
        cid, sid = msg.get("id"), msg.get("submission_id")
        if not isinstance(sid, str) or not sid or len(sid) > 256:
            self._send({"kind": "kbox_cancel", "id": cid, "answered": False,
                        "error": {"stage": "mcp-tool", "message": "a cancel names one submission_id"}})
            return
        try:
            timeout_s = max(0.0, min(float(msg.get("timeout_s") or 15.0), 30.0))
        except (TypeError, ValueError):
            timeout_s = 15.0
        done: "_queue.Queue" = _queue.Queue()

        def _run():
            try:
                self._call_tool("batch_cancel", {"submission_id": sid}, timeout_s)
                done.put(True)
            except BaseException:            # noqa: BLE001 - answered as not cancelled
                done.put(False)

        self._cancels[cid] = (time.monotonic() + timeout_s, done)
        threading.Thread(target=_run, name="own-gpu-relay-cancel", daemon=True).start()

    def _flush(self) -> None:
        now = time.monotonic()
        for cid, (deadline, done) in list(self._cancels.items()):
            try:
                answered = done.get_nowait()
            except _queue.Empty:
                if now < deadline:
                    continue
                answered = False
            del self._cancels[cid]
            self._send({"kind": "kbox_cancel", "id": cid, "answered": answered})

    def _error(self, rid: int, stage: str, message: str, hint: Optional[str] = None) -> None:
        err = {"stage": stage, "message": message}
        if hint:
            err["hint"] = hint
        self._send({"kind": "kbox", "id": rid, "error": err})

    def _send(self, msg: dict) -> None:
        if self._stop.is_set():
            return
        body = _frame(msg)
        if body is None and msg.get("kind") == "kbox" and ("result" in msg or "error" in msg):
            # an answer the worker could not read (text that is not UTF-8, such as a lone
            # surrogate, or past its frame limit) fails its own call, and the relay stays usable
            body = _frame({"kind": "kbox", "id": msg.get("id"), "error": {
                "stage": "page_gpu_bad_answer",
                "message": "the page's answer cannot be handed to the op: it is not UTF-8 text, or "
                           f"it is larger than {_mcp.RELAY_MAX_FRAME_BYTES >> 20} MiB"}})
        if body is None:
            return
        view = memoryview(len(body).to_bytes(4, "big") + body)
        try:
            while view:
                if self._stop.is_set():
                    return
                if not fdwait.writable(self._fd, 0.5):
                    continue                 # the buffer is full; look at the flag and wait again
                try:
                    view = view[os.write(self._fd, view):]
                except BlockingIOError:
                    continue
        except OSError:
            self._stop.set()

    def _recv(self) -> dict:
        n = int.from_bytes(self._read_exact(4), "big")
        if n > _mcp.RELAY_MAX_FRAME_BYTES:
            raise ValueError(f"the worker sent a {n:,}-byte frame")
        msg = json.loads(self._read_exact(n))
        if not isinstance(msg, dict):
            raise ValueError("the worker sent a frame that is not a JSON object")
        return msg

    def _read_exact(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            if self._stop.is_set():
                raise EOFError("relay stopped")
            self._flush()                    # a cancel's answer goes out while the worker is quiet
            if not fdwait.readable(self._fd, 0.1 if self._cancels else 0.5):
                continue
            try:
                chunk = os.read(self._fd, min(n - len(out), 1 << 20))
            except BlockingIOError:
                continue
            if not chunk:
                raise EOFError("the worker closed the relay socket")
            out += chunk
        return bytes(out)
