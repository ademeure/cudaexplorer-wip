"""Stop a GPU call the router gave up on before Modal placed it, so its body never runs.

Modal's ``FunctionCall.cancel`` does not drop an input that is still waiting for a container. When a
container comes up, Modal hands it the input and the body starts, and the cancel reaches the
container only 1 to 3 s later, through its heartbeat. On H100 each such call started a container
and bought 25 to 40 s of GPU time (kg-speed-l). So the router tells the
container itself, and the container refuses the call on its first line, before it runs anything:

- ``start_by``, an argument of every GPU call, is the wall time after which the router no longer
  reads the result: the scheduler's own wait (``sched._run_with_gpu``), else the backend's
  timeout. A call that starts later than that, plus SKEW_MARGIN_S, is refused. It costs one
  comparison and covers every class. The router sends it, and ``spawned_at``, only to a GPU app it
  has confirmed is of its own deploy (``gpu_app_state.own_build_ready``), since an older GPU app's
  methods take neither.
- A cancel mark covers a cancel before that deadline (gpu_queue_cancel, a caller that went away, a
  placement cut). Before the router cancels a TrustedGpu call, it puts the call's id in the Modal
  Dict CANCEL_DICT, and a TrustedGpu call that starts more than LATE_S after its spawn reads that
  Dict once. A warm call starts sooner and never reads it. On a new container the read comes before
  the first call takes a worker, while the worker pool started at the container's start is still
  coming up, so the read overlaps the wait for that worker: the read and the worker wait together
  took 0.24 s at the median on 10 cold H100 calls, against 0.27 s for the worker wait alone on 10
  before the change (kg-speed-l). The single-use classes run with
  ``restrict_modal_access`` and cannot read a Dict (Modal answers 401), so their cancel asks Modal
  to terminate the container instead. That container takes no other input, so nobody else's work
  dies with it. Their body can still start before the termination lands. Each cancel RPC
  is bounded by CANCEL_WAIT_S, so a hung one never holds the thread that collects results.

The marks live in a Modal Dict, whose entries expire after 7 days without a read or a write, far
past the longest wait a call can have (the task timeout plus a submit_cubin_batch job's placement
allowance: its placement_wait_s of at most ASYNC_PLACEMENT_MAX_S, 1800 s, else
KBOX_MCP_ASYNC_PLACEMENT_S; under an hour unless an operator sets that longer), and the read that
finds a mark also removes it.

A stop of a trusted warm pool (gpu_warm stop, mcp/pool_stop.py) writes the pool's stop time, the
router's epoch, beside the pool's window record (modal_sandbox.gpu_warm_stop). A TrustedGpu call
that starts more than LATE_S after its spawn, and was sent before that time by more than
SKEW_MARGIN_S, is refused (``_stopped``): Modal hands such an input to a container booted after the
stop too, and that container then refuses it and ends at once (kernelbox._gpu_idle_stop). The
container's idle-stop thread re-reads the stop time every 2 s, so the refusal takes the value it
holds, and reads the Dict itself, under its own cap and within MARK_WAIT_S, only on a container
whose first read has not answered yet. A read that fails or is slow counts as no stop, so the call
runs. A warm call reads nothing, and a call with no ``spawned_at`` (sent to a GPU app of an older
deploy, or by an older router) cannot be judged by time, so a stop never refuses it.

A warm TrustedGpu container retired after a profile it could not show clean refuses every later
input in the same words, marked ``retired`` (``refused``; kernelbox._warm_profile_guard), and the
router sends such a call once more, since it ran nothing (``retired_refusal``). The router reads
that mark only on the TrustedGpu routes, whose replies TrustedGpu's own code builds: posted harness
code writes its child's result strings, so it could write the mark too.

Imports Modal only inside its functions, so the GPU image and the router share it.
"""
from __future__ import annotations

import json
import sys
import threading
import time

#: The Modal Dict of cancel marks: call id -> the router's epoch at the cancel.
CANCEL_DICT = "kbox-gpu-cancelled"
#: The refusal's code, on every item of a refused call.
CODE = "cancelled_before_start"
#: How far the container's clock may run ahead of the router's before a call that started in time
#: is refused. Both clocks follow NTP to within milliseconds, so 2 s covers a badly drifted host
#: many times over, and it lets a body nobody reads run at most 2 s past a deadline of 300 s or
#: more.
SKEW_MARGIN_S = 2.0
#: A call that starts sooner than this after its spawn ran on a container that was already up, so
#: it skips the mark read: a cancel that close to the spawn reaches its body through Modal's
#: heartbeat anyway.
LATE_S = 1.0
#: The longest the mark read waits. A read took 0.14 to 0.45 s from an H100 container (cprobe.py,
#: 2026-11-13); a read that has not answered by then counts as no mark, so the call runs.
MARK_WAIT_S = 2.0
#: The longest one cancel RPC may hold its caller, which can be the thread that collects results.
#: A cancel answered in about 0.12 s (kg-speed-l); one still running after this is
#: logged and left in its thread, and a terminate that did not answer is followed by a plain cancel.
CANCEL_WAIT_S = 1.0
#: The most RPC threads this process keeps waiting at once, counted apart for mark writes, for
#: pool stop-time reads and for the rest (cancel RPCs and the mark read), so a hung Dict never
#: holds back a cancel or a mark read. One RPC per call and kind runs at a time (``_bounded``), and
#: none starts past this many, so a hung Modal never piles threads up.
MAX_IN_FLIGHT = 16
_now = time.time                         # test seam: the container's clock


def _log(line: str) -> None:
    print(f"[gpu_cancel] {line}", file=sys.stderr, flush=True)


_DICT = None


_IN_FLIGHT: dict = {}   # (kind, key) -> (thread, its result, its monotonic start) of each running RPC
_IN_FLIGHT_LOCK = threading.Lock()


def _group(kind: str) -> str:
    """Which MAX_IN_FLIGHT bound an RPC of ``kind`` counts against."""
    return kind if kind in ("mark", "stop_read") else "rpc"


def _bounded(fn, wait_s: float, kind: str, key=None) -> tuple:
    """Run ``fn`` in a daemon thread and wait at most ``wait_s`` from its start. -> (its value, why
    it failed or None). A call still running at the end is left in its thread.

    While an RPC of the same kind and call is still running, a second one is not sent: the caller
    waits for the running one instead, within the same ``wait_s`` counted from that one's start,
    so a second cancel never overtakes the first one's mark write. The mark read has no key (one
    read at a time serves a container), so a read is skipped while an earlier one runs. Past
    MAX_IN_FLIGHT running RPCs of its group (``_group``), none is sent."""
    what = (kind, key)
    with _IN_FLIGHT_LOCK:
        running = _IN_FLIGHT.get(what)
        if running is None:
            if sum(_group(k) == _group(kind) for k, _ in _IN_FLIGHT) >= MAX_IN_FLIGHT:
                return None, f"{MAX_IN_FLIGHT} earlier ones have not answered yet, so none was sent"
            out: dict = {}

            def run():
                try:
                    out["value"] = fn()
                except BaseException as exc:  # noqa: BLE001 - the caller logs it
                    out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                finally:
                    with _IN_FLIGHT_LOCK:
                        if _IN_FLIGHT.get(what) is running:   # never a later entry of one key
                            _IN_FLIGHT.pop(what)
            running = _IN_FLIGHT[what] = (threading.Thread(target=run, daemon=True,
                                                           name="gpu-cancel"), out, time.monotonic())
            try:
                running[0].start()
            except RuntimeError as exc:                     # out of threads
                _IN_FLIGHT.pop(what)
                return None, f"no thread to send it on ({exc})"
        elif key is None:
            return None, "an earlier one has not answered yet, so none was sent"
    thread, out, started = running
    thread.join(max(0.0, started + wait_s - time.monotonic()))
    if thread.is_alive():
        return None, f"no answer in {wait_s:g} s"
    return out.get("value"), out.get("error")


def _cancel_dict():
    """One handle per process, so its lookup is paid once."""
    global _DICT
    if _DICT is None:
        import modal
        _DICT = modal.Dict.from_name(CANCEL_DICT, create_if_missing=True)
    return _DICT


def cancel(fc, *, single_use: bool) -> bool:
    """The router's one way to stop a GPU call it spawned. -> whether Modal took the cancel.

    ``fc`` is the FunctionCall the router's own spawn returned, so the mark is keyed by an id the
    router issued; a bare id (a str) has no ``object_id`` and is never marked. A TrustedGpu call is
    marked before it is cancelled, so the mark is in place before Modal can hand the call to a
    container; a mark write that fails or has not answered in CANCEL_WAIT_S is logged, and the
    cancel goes ahead. A single-use call is cancelled with ``terminate_containers``, and a plain
    cancel follows if that fails or does not answer. Each RPC waits at most CANCEL_WAIT_S, and a
    second cancel of the same call waits for the first one's RPCs rather than sending its own
    (``_bounded``). Never raises: a failure is logged and returns False."""
    call_id = getattr(fc, "object_id", None)
    key = call_id or id(fc)
    if not single_use and call_id:
        _, why = _bounded(lambda: _cancel_dict().put(call_id, time.time()),
                          CANCEL_WAIT_S, "mark", key)
        if why is not None:
            _log(f"the cancel mark of {call_id} was not written ({why}), so a container that "
                 "takes it later runs it")
    if single_use:
        _, why = _bounded(lambda: fc.cancel(terminate_containers=True), CANCEL_WAIT_S,
                          "terminate", key)
        if why is None:
            return True
        _log(f"cancel with terminate_containers of {call_id} failed ({why}); cancelling without it")
    _, why = _bounded(lambda: fc.cancel(), CANCEL_WAIT_S, "cancel", key)
    if why is None:
        return True
    _log(f"cancel of {call_id} failed ({why})")
    return False


def _marked(call_id: str) -> bool:
    """Whether the router marked ``call_id`` cancelled, removing the mark it finds. A read that
    fails, or has not answered within MARK_WAIT_S, counts as no mark."""
    mark, why = _bounded(lambda: _cancel_dict().pop(call_id, None), MARK_WAIT_S, "read")
    if why is not None:
        _log(f"the cancel mark read for {call_id} failed ({why}), so the call runs")
        return False
    return mark is not None


def sent_before_stop(spawned_at, stop_at) -> bool:
    """Whether a call sent at ``spawned_at`` was clearly sent before its pool's stop at
    ``stop_at`` (both the router's epochs, None when unknown): by more than SKEW_MARGIN_S, so a
    call sent around the stop, or by another router whose clock runs a little apart, is never
    taken for an old one."""
    return (_is_epoch(spawned_at) and _is_epoch(stop_at)
            and spawned_at < stop_at - SKEW_MARGIN_S)


def _is_epoch(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _stopped(call_id, spawned_at, pool_stop) -> "str | None":
    """Why a TrustedGpu call sent before its pool was stopped (gpu_warm stop) may not run, or None.
    ``pool_stop()`` says when the pool was stopped, or None; it may read the Modal Dict, so it runs
    in a thread of the stop-time reads' own cap and is waited for at most MARK_WAIT_S. A read that
    fails or has not answered by then counts as no stop, so the call runs."""
    if pool_stop is None:
        return None
    stop_at, why = _bounded(pool_stop, MARK_WAIT_S, "stop_read", call_id)
    if why is not None:
        _log(f"the pool's stop time read for {call_id} failed ({why}), so the call runs")
        return None
    if not sent_before_stop(spawned_at, stop_at):
        return None
    return f"its GPU pool was stopped {stop_at - spawned_at:.1f} s after it was sent"


def refusal(payloads_json, start_by, spawned_at, *, read_mark: bool,
            pool_stop=None) -> "list | None":
    """A GPU method's first line: one refusal per item when the router gave up on the call before
    it started, else None and the call runs. ``read_mark`` is for TrustedGpu, the class that can
    read the Dict. ``pool_stop`` is TrustedGpu's read of its pool's stop time (``_stopped``),
    which only a late call makes."""
    import modal
    call_id = modal.current_function_call_id()
    now = _now()
    late = read_mark and spawned_at is not None and now - spawned_at > LATE_S
    if start_by is not None and now > start_by + SKEW_MARGIN_S:
        why = f"it started {now - start_by:.1f} s after the router's deadline for it"
    elif late and (stopped := _stopped(call_id, spawned_at, pool_stop)) is not None:
        why = stopped
    # A warm call that waited more than LATE_S behind another input reads the mark too; it is
    # left so, since a busy pool is where a cancel before placement can happen on a warm class.
    elif late:
        if not (call_id and _marked(call_id)):
            return None
        why = "the router had cancelled it"
    else:
        return None
    _log(f"refused call {call_id or '<unknown>'}: {why}")
    return refused(payloads_json, why)


#: The most bytes one refusal's items may take together before the items after the first say only
#: their code, and the most its whole reply may take: Modal pickles a list that repeats one string
#: once, but a call whose output format is CBOR encodes each item whole, and no GPU container can
#: return past 8 KiB from a spawned call (kernelbox.result_spill), which a refusal must fit as well
#: as a SYNC call. The rest of the 8 KiB is the encoding's own framing.
REFUSAL_BUDGET_BYTES = 2048
REFUSAL_MAX_BYTES = 6144
#: The most bytes of the first item, whose error is cut until it fits, so that no reason fills the
#: reply.
REFUSAL_FIRST_MAX_BYTES = 2048
#: What an item after the first keeps: its code, and the mark the router reads.
_SHORT_KEYS = ("ok", "code", "retired")


def one_per_item(payloads_json, reply: dict) -> list:
    """``reply`` as JSON once per item of a call whose results it stands for, the first item at
    most REFUSAL_FIRST_MAX_BYTES (``_first_item``). Past REFUSAL_BUDGET_BYTES, every item after
    the first carries only its code and marks (_SHORT_KEYS), and the router, which reads the first
    item's words and every item's code and mark, reads it as before. The items never pass
    REFUSAL_MAX_BYTES together, so the reply fits the cap in any output format: a call with so
    many items that even the short ones would pass it gets the first item alone. Only a direct
    call can have that many, since the router sends at most 64."""
    n = len(payloads_json) if isinstance(payloads_json, list) else 1
    first = _first_item(reply)
    if n * len(first) <= REFUSAL_BUDGET_BYTES:
        return [first] * n
    short = json.dumps({k: reply[k] for k in _SHORT_KEYS if k in reply}, separators=(",", ":"))
    if len(first) + (n - 1) * len(short) > REFUSAL_MAX_BYTES:
        return [first]
    return [first] + [short] * (n - 1)


def _first_item(reply: dict) -> str:
    """``reply`` as JSON, its ``error`` halved until the text is at most REFUSAL_FIRST_MAX_BYTES.
    It is cut by its JSON length, not its characters, because json.dumps writes one character as
    up to 12 bytes."""
    first = json.dumps(reply)
    error = reply.get("error")
    while len(first) > REFUSAL_FIRST_MAX_BYTES and isinstance(error, str) and error:
        error = error[:len(error) // 2]
        first = json.dumps({**reply, "error": error})
    return first


def refused(payloads_json, why: str, *, retired: bool = False) -> list:
    """One refusal per item of a call that ran nothing, for ``why``, in the words and with the code
    the router reads as such (``raise_if_refused``, which quotes the first item; ``one_per_item``).
    A retired warm container refuses with it too (kernelbox._warm_profile_guard), marked
    ``retired`` so that the router sends the call once more (``retired_refusal``)."""
    error = (f"cancelled before it started: {why}, so this call ran nothing on the GPU. "
             f"Send it again if you still want it.")
    reply = {"ok": False, "code": CODE, "error": error, "timings": {}}
    if retired:
        reply["retired"] = True
    return one_per_item(payloads_json, reply)


def retired_refusal(results) -> bool:
    """Whether a call's raw replies are a retired warm container's refusal (``refused`` with
    ``retired``): every one a short JSON object with this code and that mark. Such a call ran
    nothing, so the router may send it again (_gpu_client._spawn_get_modal_call_with_retries).
    The router asks only of a TrustedGpu reply, because any other class's reply may carry text
    that posted code wrote."""
    if not isinstance(results, list) or not results:
        return False
    for r in results:
        if not isinstance(r, str) or len(r) > 4096:
            return False
        try:
            item = json.loads(r)
        except ValueError:
            return False
        if not (isinstance(item, dict) and item.get("code") == CODE
                and item.get("retired") is True):
            return False
    return True


class CancelledBeforeStart(RuntimeError):
    """What the router raises when a GPU container refused its call (``refusal``): the router
    gave up on the call first, so the job ends cancelled, in these words, and never as an error
    of the person's."""


def raise_if_refused(items: list) -> None:
    """The router's check of a call's replies, once its size, ASCII and complexity checks have
    parsed them (``_gpu_client._dispatch_batch``): a refusal on every item raises
    CancelledBeforeStart with the container's words."""
    if items and all(isinstance(i, dict) and i.get("code") == CODE for i in items):
        raise CancelledBeforeStart(str(items[0].get("error") or CODE))
