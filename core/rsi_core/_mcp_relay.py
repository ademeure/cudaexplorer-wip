"""The relay through a person's browser tab: a lane worker of their serve that runs their GPU ops
on their own KernelBox makes every KernelBox call over a socket it inherited from the serve, which
hands the call to the page. rsi_core.mcp calls it through the module and re-exports the public
names its callers use.

This module reads the transport's names it needs (RELAY_MAX_FRAME_BYTES, the frame limit the
serve's side reads there too) and the time and os modules through rsi_core.mcp when a function
runs, so a test's patch of one of them on rsi_core.mcp reaches the code here, as it did
when this code was part of mcp. A name this module owns, such as _relay_broken or
RELAY_CANCEL_GRACE_S, has this one binding, and a test patches it here."""
from __future__ import annotations

import json
import threading
from typing import Optional

from ._mcp_error import KboxMcpError


# A lane worker of a person's serve that runs their GPU ops on their own KernelBox ("Your own Modal
# GPU", studio/kernelscope/docs/OWN_GPU.md) has no network path to any KernelBox: every call it makes
# goes over a socket it inherits from its serve, which hands the call to the person's browser tab. A
# frame is a 4-byte big-endian length and one UTF-8 JSON object with a "kind"; this side sends "kbox"
# and "kbox_cancel" and reads "kbox" (a result or an error) and "kbox_cancel".
# The serve's side is studio/kernelscope/src/lineinfo_split/serve/own_gpu.py.
RELAY_FD_ENV = "KBOX_MCP_RELAY_FD"
#: What resolve_boundary returns for a relayed job, in place of a URL; the token is empty.
RELAY_URL = "relay:"
#: How long past the call's own budget a reply may take: the serve enforces the budget itself.
RELAY_GRACE_S = 30.0
#: The longest a relayed call may wait: Modal ends a web request at 150 s, and the page's call to
#: its own KernelBox is one such request.
RELAY_MAX_CALL_S = 120.0
#: The least of its deadline a call with a hook (rsi_core.mcp.call's before_send) must have left
#: before the hook runs, after it, and when its frame would be written: with less at any of these,
#: the call stops there as a timeout (_relay_call_held reads it before and after the hook, and
#: _relay_frame once the write lock is held, right before the write). The serve gives the page a
#: little less than a frame's timeout, rounded to a tenth of a second (own_gpu.py
#: PageJob.call_tool), and the page reads 0 as no timeout and waits its whole 120 s (kboxlink.js
#: callOnce). So a frame with under 0.0625 s left went to KernelBox as a 120 s call, a billed
#: batch among them, after its caller had been told it failed. At
#: 0.25 s the page gets 0.2 s, clear of that rounding, and no call through the page and KernelBox
#: could answer in less anyway. A call without a hook is still sent as main sends it, with the
#: timeout it came with, so a relayed call whose own deadline= leaves it under 0.0625 s still
#: becomes a 120 s page call, on main and here alike.
RELAY_MIN_CALL_S = 0.25
_relay_lock = threading.Lock()      # one call in flight per job; its holder reads every frame
# (tools, check): relay_send_check's, run before such a call waits for the relay's lock
_relay_send_check: list = [None]
_relay_next_id = [0]
_relay_ids_lock = threading.Lock()  # the ids calls and cancels share, so a reply names one of them
_relay_write_lock = threading.Lock()    # one whole frame at a time: a cancel goes beside a call
# A cancel's answer, by its id, for the thread that sent it: whoever reads the socket routes it here.
_relay_cancel_answers: dict = {}
_relay_cancel_cv = threading.Condition()
# relay_call threads that hold or wait for _relay_lock (read under _relay_cancel_cv): while any
# does, a call reads the relay and routes each cancel's answer, so a cancel never takes it
_relay_callers = [0]
#: How long past its own budget a relayed cancel waits for the front's answer.
RELAY_CANCEL_GRACE_S = 2.0


def relay_env() -> str:
    return mcp.os.environ.get("KBOX_MCP_RELAY_FD", "").strip()


def relay_fd() -> Optional[int]:
    """The relay socket's file descriptor when this process is a relayed lane worker, else None.
    The value is ``<fd>:<pid>``: a process the worker starts inherits the variable but not the
    socket, so in any other process it refuses, and such a process reaches no KernelBox at all."""
    raw = relay_env()
    if not raw:
        return None
    fd, _, pid = raw.partition(":")
    if not fd.isdigit() or int(fd) < 3 or (pid and not pid.isdigit()):
        raise KboxMcpError("mcp-config", f"{RELAY_FD_ENV}={raw!r} is not an inherited file "
                               "descriptor (a number of 3 or more, then :<pid>)")
    if pid and int(pid) != mcp.os.getpid():
        raise KboxMcpError("mcp-config", f"this process inherited {RELAY_FD_ENV} from process {pid}, "
                               "whose KernelBox calls go through the page, so it reaches no KernelBox")
    return int(fd)


def relay_refusal() -> Optional[str]:
    """None outside a relay and in the relayed worker itself; in a process it started, why that
    process reaches no KernelBox. Never raises."""
    try:
        relay_fd()
    except KboxMcpError as e:
        return str(e)
    return None


def relayed() -> bool:
    """Whether this process's one boundary is the relay (it never raises)."""
    try:
        return relay_fd() is not None
    except KboxMcpError:
        return False


def _relay_body(msg: dict) -> bytes:
    """``msg`` encoded as a frame carries it."""
    try:
        return json.dumps(msg, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as e:
        raise KboxMcpError("mcp-tool", f"cannot encode the {msg.get('tool')} call: {e}") from None


def _relay_send(fd: int, tool, *parts) -> None:
    """Write one frame: its 4-byte length, then ``parts``, which together are its JSON. ``tool``
    names the call in the error a frame too large for its length raises."""
    size = sum(len(part) for part in parts)
    if size >= 1 << 32:
        raise KboxMcpError("mcp-tool", f"the {tool} call is {size:,} bytes, "
                               "too large for one relay frame")
    view = memoryview(b"".join((size.to_bytes(4, "big"), *parts)))
    while view:
        view = view[mcp.os.write(fd, view):]


# Why this worker's relay is out of step with its serve, once it is: a frame read only in part (or
# refused unread) leaves the next read in the middle of it, so no later call can trust the stream.
_relay_broken: list = [None]


def relay_broken() -> Optional[str]:
    """Why this worker's relay is out of step with its serve, or None."""
    return _relay_broken[0]


def _relay_break(why: str) -> "KboxMcpError":
    _relay_broken[0] = why
    return _relay_out_of_step()


def _relay_out_of_step() -> "KboxMcpError":
    return KboxMcpError("mcp-connect", f"{_relay_broken[0]}, so this worker's relay is out of step "
                            "with its serve and it makes no more KernelBox calls",
                            hint="run the op again: this worker ends after its op, and the next op gets a fresh one")


def _relay_read(fd: int, n: int, deadline: float) -> bytes:
    import select
    out = bytearray()
    while len(out) < n:
        left = deadline - mcp.time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            if out:
                raise _relay_break("the relay stopped half way through a frame")
            raise TimeoutError("the relay sent no reply in time")
        chunk = mcp.os.read(fd, min(n - len(out), 1 << 20))
        if not chunk:
            raise KboxMcpError("mcp-connect", "the relay to the serve closed")
        out += chunk
    return bytes(out)


def _relay_recv(fd: int, deadline: float) -> dict:
    n = int.from_bytes(_relay_read(fd, 4, deadline), "big")
    if n > mcp.RELAY_MAX_FRAME_BYTES:
        raise _relay_break(f"the relay sent a {n:,}-byte frame, over the "
                           f"{mcp.RELAY_MAX_FRAME_BYTES:,}-byte limit")
    try:
        body = _relay_read(fd, n, deadline)
    except TimeoutError:
        raise _relay_break("the relay sent a frame's length but not its bytes in time") from None
    try:
        msg = json.loads(body)
    except ValueError as e:
        raise KboxMcpError("mcp-connect", f"the relay sent a frame that is not JSON: {e}") from None
    if not isinstance(msg, dict):
        raise KboxMcpError("mcp-connect", "the relay sent a frame that is not a JSON object")
    return msg


def relay_send_check(tools, check) -> None:
    """In a relayed worker, have ``check(tool)`` run before a call or cancel of one of ``tools`` waits
    for the relay; it raises a KboxMcpError to keep the call from being sent. It must not make a
    relayed call itself. None clears it. There is one check: a second, different one is refused
    rather than replace it (the same function of the same module again, as a module reload
    registers it, is taken)."""
    cur = _relay_send_check[0]
    if check is not None and cur is not None and _check_name(cur[1]) != _check_name(check):
        raise RuntimeError(f"a relay send check is already registered ({_check_name(cur[1])}); "
                           f"{_check_name(check)} would replace it")
    _relay_send_check[0] = None if check is None else (frozenset(tools), check)


def _check_name(check) -> str:
    return f"{getattr(check, '__module__', '?')}.{getattr(check, '__qualname__', repr(check))}"


def _relay_take_id() -> int:
    with _relay_ids_lock:
        _relay_next_id[0] += 1
        return _relay_next_id[0]


def _relay_frame(fd: int, msg: dict, until: Optional[float] = None) -> None:
    """Write ``msg`` whole, beside any other thread's frame.

    With ``until``, a call's deadline on mcp's clock, the frame's bytes are built first, and the
    deadline is read once the write lock is held, right before the write: one with less than
    RELAY_MIN_CALL_S left raises TimeoutError with nothing written, and otherwise the frame's
    ``timeout_s`` is what is left of it then, put at the front of the bytes built before. So neither
    the frame's encoding nor its wait for the lock carries it past the deadline, or is given to the
    call a second time."""
    if until is None:
        with _relay_write_lock:
            _relay_send(fd, msg.get("tool"), _relay_body(msg))
        return
    rest = _relay_body({k: v for k, v in msg.items() if k != "timeout_s"})     # b'{"kind":...}'
    with _relay_write_lock:
        left = until - mcp.time.monotonic()
        if left < RELAY_MIN_CALL_S:
            raise TimeoutError(f"the call had {max(0.0, left):.3f}s of its deadline left when its "
                               f"frame would be written, under {RELAY_MIN_CALL_S}s")
        _relay_send(fd, msg.get("tool"), b'{"timeout_s":' + json.dumps(left).encode() + b",",
                    memoryview(rest)[1:])


def _relay_route_cancel(msg: dict) -> None:
    """Hand a cancel's answer to the thread waiting for it (relay_cancel). An answer whose waiter
    gave up is never taken, so past 256 the oldest go first."""
    with _relay_cancel_cv:
        while len(_relay_cancel_answers) >= 256:
            del _relay_cancel_answers[next(iter(_relay_cancel_answers))]
        _relay_cancel_answers[msg.get("id")] = msg
        _relay_cancel_cv.notify_all()


def relay_cancel(sid: str, timeout_s: float = 15.0) -> bool:
    """``batch_cancel`` for ``sid`` through the serve, beside any call in flight: the serve
    answers it out of band, so it never waits for a long poll that holds the relay. -> whether
    KernelBox answered it. Its answer reaches it through whichever thread reads the relay: a call
    in flight, or one waiting to go out, reads every frame and routes the answer here, and only
    with no call holding or wanting the relay does this thread read it itself, a tenth of a second
    at a time, so a call never waits behind a cancel for longer than that."""
    import select
    fd = relay_fd()
    if _relay_broken[0]:
        return False
    timeout_s = max(0.0, min(float(timeout_s), RELAY_MAX_CALL_S))
    try:
        _relay_guard("batch_cancel")
    except KboxMcpError:
        return False                             # not sent; the run's op cancels it at its end
    cid = _relay_take_id()
    try:
        _relay_frame(fd, {"kind": "kbox_cancel", "id": cid, "submission_id": sid,
                          "timeout_s": timeout_s})
    except (OSError, KboxMcpError):
        return False
    deadline = mcp.time.monotonic() + timeout_s + RELAY_CANCEL_GRACE_S
    while True:
        left = deadline - mcp.time.monotonic()
        with _relay_cancel_cv:
            got = _relay_cancel_answers.pop(cid, None)
            if got is None and _relay_callers[0] and left > 0:
                _relay_cancel_cv.wait(min(left, 0.1))
                continue
        if got is not None:
            return got.get("answered") is True
        if left <= 0:
            return False
        # only another cancel can hold the relay here, so this wait is short
        if not _relay_lock.acquire(timeout=min(left, 0.05)):
            continue
        try:
            with _relay_cancel_cv:
                if _relay_callers[0] or cid in _relay_cancel_answers:
                    continue                     # a call came meanwhile: it reads the relay now
            if not select.select([fd], [], [], min(left, 0.1))[0]:
                continue
            msg = _relay_recv(fd, mcp.time.monotonic() + max(left, 5.0))
            if msg.get("kind") == "kbox_cancel":
                _relay_route_cancel(msg)
            # anything else is the late reply of a call that timed out: no call waits for it
        except (OSError, TimeoutError, KboxMcpError):
            return False
        finally:
            _relay_lock.release()


def _relay_guard(tool: str) -> None:
    """relay_send_check's check for ``tool``, before the call waits for the relay's lock: a call
    that may not wait for the page must not wait behind another call's answer either."""
    guard = _relay_send_check[0]
    if guard is not None and tool in guard[0]:
        guard[1](tool)


def relay_call(tool: str, args: dict, timeout_s: float, before_send=None) -> dict:
    """``tool`` over the relay. ``before_send`` (rsi_core.mcp.call's) runs after the relay's guard,
    once this call holds the relay, right before its frame is written (_relay_call_held), and only
    while at least RELAY_MIN_CALL_S of the caller's deadline, taken here before any wait for the
    relay, is left."""
    fd = relay_fd()
    if _relay_broken[0]:
        raise _relay_out_of_step()
    timeout_s = max(0.0, min(float(timeout_s), RELAY_MAX_CALL_S))
    until = mcp.time.monotonic() + timeout_s     # the caller's deadline
    _relay_guard(tool)
    with _relay_cancel_cv:
        _relay_callers[0] += 1
    try:
        return _relay_call_held(fd, tool, args, timeout_s, until, before_send)
    finally:
        with _relay_cancel_cv:
            _relay_callers[0] -= 1
            _relay_cancel_cv.notify_all()


def _relay_call_held(fd: int, tool: str, args: dict, timeout_s: float, until: float,
                     before_send=None) -> dict:
    # With a hook, the caller's deadline (until) covers its waits for the relay's two locks, the
    # hook and the frame's encoding, and at least RELAY_MIN_CALL_S of it must be left at each step:
    # before the hook runs, after it, and once the write lock is held, right before the write
    # (_relay_frame). What is left then goes with the frame and bounds the wait for the
    # reply.
    # The hook can still have run for a frame that never goes, as rsi_core.mcp.call's docstring
    # says. The relay itself never reads the journal's stop: a call over it of one of
    # _journal._RUN_TOOLS reads the stop before it starts (rsi_core.mcp.call) and again only once a
    # reply has come (_mcp_journal), never between before_send and the write. Without a hook, as
    # before.
    hooked = before_send is not None

    def expired() -> bool:                  # for the relay, under the floor is past the deadline
        return until - mcp.time.monotonic() < RELAY_MIN_CALL_S

    def refusal(ran: bool) -> str:          # worded as _relay_frame's
        return (f"the call had {max(0.0, until - mcp.time.monotonic()):.3f}s of its deadline left "
                f"{'after' if ran else 'before'} its before_send ran, under {RELAY_MIN_CALL_S}s")
    with _relay_lock:
        if hooked:
            mcp._before_sending(before_send, expired, refusal)
        rid = _relay_take_id()
        try:
            _relay_frame(fd, {"kind": "kbox", "id": rid, "tool": tool, "args": args,
                              "timeout_s": timeout_s}, until if hooked else None)
            deadline = (until if hooked else mcp.time.monotonic() + timeout_s) + RELAY_GRACE_S
            while True:
                msg = _relay_recv(fd, deadline)
                kind, mid = msg.get("kind"), msg.get("id")
                if kind == "kbox_cancel":
                    _relay_route_cancel(msg)     # a cancel's answer, for the thread that sent it
                    continue
                if kind == "kbox" and isinstance(mid, int) and mid < rid:
                    continue                     # the late reply of a call that timed out
                if kind != "kbox" or mid != rid:
                    raise KboxMcpError("mcp-connect", f"the relay sent a {kind!r} frame for call "
                                           f"{mid!r} while call {rid} waited")
                err = msg.get("error")
                if err is not None:
                    err = err if isinstance(err, dict) else {"message": str(err)}
                    raise KboxMcpError(str(err.get("stage") or "mcp-tool"),
                                           str(err.get("message") or f"{tool} failed at the serve"),
                                           hint=err.get("hint"))
                result = msg.get("result")
                if not isinstance(result, dict):
                    raise KboxMcpError("mcp-tool", f"the relay's reply to {tool} has no result object")
                return result
        except TimeoutError:
            raise                                # call() words it as mcp-timeout
        except OSError as e:
            raise KboxMcpError("mcp-connect", f"the relay to the serve failed: {e}") from None



# Last, because rsi_core.mcp imports this module at its top: bound here, mcp is in sys.modules
# whichever of the two is imported first, and every function reads it only when it runs.
from . import mcp  # noqa: E402
