"""Client-side Modal RPC helpers for GPU execution: the caller side (backends.py, the MCP server,
tests) of the classes in modal_sandbox.py, which re-exports the dispatchers.

Each dispatcher starts one call (``_start_call``: a SYNC call that keeps its id, else ``.spawn()``),
JSON at the boundary, with timing probes that split control-plane RTT from container work. Its
``*_async`` twin runs the sync body through
:func:`to_thread_cancellable`: cancelling the awaiting task aborts the poll/retry loop at its
next boundary and cancels the in-flight FunctionCall best effort."""
from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import os
import re
import sys
import threading
import time
import uuid

import modal
from modal import Function as _ModalFunction
from modal.exception import InternalFailure as _ModalInternalFailure
from modal.exception import OutputExpiredError as _ModalOutputExpired
from modal.exception import RemoteError as _ModalRemoteError

from . import _gpu_cancel, _kernel_time, _warm_profile_guard
from ._mcp_setting import setting as _setting
from ._progress import note as _note_progress


# Local to avoid a reverse import of modal_sandbox; GPU names belong to gpu_app_state.
_APP_NAME = "kernelbox"
from . import gpu_app_state  # noqa: E402
_GPU_APP_NAME = gpu_app_state.GPU_APP_NAME

_MODAL_STALL_RETRY_S_ENV = "KBOX_MODAL_GPU_STALL_RETRY_S"
_MODAL_STALL_RETRIES_ENV = "KBOX_MODAL_GPU_STALL_RETRIES"


class _ModalCallStalled(TimeoutError):
    """A Modal FunctionCall exceeded the operator stall retry threshold."""


class _ModalCallAbandoned(Exception):
    """The awaiting async caller was cancelled: stop polling. Never user-visible."""


class _AsyncCancelScope:
    """Cancellation bridge for the to_thread twins: ``cancelled`` is set on the loop
    side and the sync loops check it at every poll and retry boundary; ``fc`` lets the
    remote call be cancelled too, and ``single_use`` says how (``_gpu_cancel.cancel``)."""

    def __init__(self):
        self.cancelled = threading.Event()
        self.fc = None
        self.single_use = False
        self._cancelled_fc = None

    def cancel_call(self, fc) -> bool:
        """An accepted stop belongs to this call, not a replacement spawned meanwhile."""
        if self._cancelled_fc is fc:
            return True
        if _gpu_cancel.cancel(fc, single_use=self.single_use):
            self._cancelled_fc = fc
        return self._cancelled_fc is fc

    def cancel(self):
        self.cancelled.set()
        fc = self.fc
        if fc is not None:
            threading.Thread(target=self.cancel_call, args=(fc,), daemon=True).start()


_CANCEL_SCOPE: "contextvars.ContextVar" = contextvars.ContextVar(
    "kbox_modal_cancel_scope", default=None)

# Set by the MCP scheduler: the router waits this plus the placement allowance, and it caps
# execution when below the class timeout (:func:`_exec_cap_s`).
_TASK_BUDGET_S: "contextvars.ContextVar" = contextvars.ContextVar(
    "kbox_task_budget_s", default=None)

#: Set by the MCP scheduler: the wall time after which it reads no result of this dispatch (its
#: own wait, ``sched._run_with_gpu``). A GPU call that starts later refuses itself (_gpu_cancel).
_GIVE_UP_AT: "contextvars.ContextVar" = contextvars.ContextVar(
    "kbox_give_up_at", default=None)

_MODAL_MIN_TIMEOUT_S = 10


def _class_cap_s() -> float:
    try:
        return float(os.environ.get("KBOX_MODAL_GPU_TIMEOUT", "300"))
    except ValueError:
        return 300.0


def _exec_cap_s() -> "int | None":
    """A per-call cap only below the deployed one and at least Modal's 10 s minimum."""
    budget = _TASK_BUDGET_S.get()
    if budget is None:
        return None
    cap = -(-float(budget) // 1)            # ceil
    if cap < _MODAL_MIN_TIMEOUT_S or cap >= _class_cap_s():
        return None
    return int(cap)


def _modal_gpu(gpu_type: str) -> str:
    """The GPU string Modal is asked for: "H100" is its strict "H100!" (gpu_arch.modal_gpu_request),
    the same spelling modal_sandbox gives every pool, so runs, boots and keep-warm meet one pool."""
    from kerneltools.gpu_arch import modal_gpu_request
    return modal_gpu_request(gpu_type)


def _single_use_cls(name: str, gpu_type: "str | None", volumes: "dict | None" = None):
    # GPU, execution cap and spill volumes in one with_options call.
    cls = modal.Cls.from_name(_GPU_APP_NAME, name)
    opts = {}
    if gpu_type:
        opts["gpu"] = _modal_gpu(gpu_type)
    cap = _exec_cap_s()
    if cap is not None:
        opts["timeout"] = cap
    if volumes:
        opts["volumes"] = volumes
    return cls.with_options(**opts) if opts else cls


def _check_abandoned(scope, fc, context: str) -> None:
    """Abort at a boundary, cancelling a replacement call the async side's snapshot missed."""
    if scope is None or not scope.cancelled.is_set():
        return
    if fc is not None and not scope.cancel_call(fc):
        # The scheduler retains this polling future's row and charge. A failed stop is
        # not evidence the remote ended; keep collecting until it ends or accepts a stop.
        return
    raise _ModalCallAbandoned(f"{context}: async caller cancelled")


async def to_thread_cancellable(fn, /, *args, **kwargs):
    """``asyncio.to_thread`` with cooperative cancellation: on CancelledError the scope
    is set and the current FunctionCall cancelled from a daemon thread (cancel is a
    blocking RPC), and the cancellation propagates at once. The scope rides contextvars,
    so the sync signatures stay."""
    scope = _CANCEL_SCOPE.get() or _AsyncCancelScope()
    token = _CANCEL_SCOPE.set(scope)
    try:
        return await asyncio.to_thread(fn, *args, **kwargs)
    except asyncio.CancelledError:
        scope.cancel()
        raise
    finally:
        _CANCEL_SCOPE.reset(token)


# Cap dumped payloads before the RPC: gRPC frames and json.dumps memory fail mid-flight otherwise.
_MAX_PAYLOAD_BYTES = 128 * 1024 * 1024


def _check_payload_size(payload_str: str, context: str) -> None:
    """Reject dumped JSON above the RPC payload cap before dispatch."""
    n = len(payload_str)
    if n > _MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"{context}: payload too large ({n} bytes, "
            f"max {_MAX_PAYLOAD_BYTES}). Split the batch or "
            f"reduce per-item code size.")


# Per-response bounds, tighter than the request cap, contain runaway results.
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
_MAX_BATCH_RESPONSE_BYTES = 128 * 1024 * 1024
# Posted harness code chooses the result shape, so its bounds are lower: 16 MiB fits the capped 12
# MiB plan bundle. KBOX_HARNESS_RESULT(S)_MAX_BYTES may raise them to ordinary caps.
_HARNESS_MAX_RESULT_BYTES = _setting("harness_result_max_bytes", 16 * 1024 * 1024)
_HARNESS_MAX_DISPATCH_BYTES = _setting("harness_results_max_bytes", 32 * 1024 * 1024)

# Bytes alone do not bound a parse (GitHub #3): "0," repeated is tiny text and many times its size
# as objects. So before json.loads each dispatch's results are counted outside strings: values
# (each ``,``, ``[`` and ``{``) and containers plus keys (``[``, ``{``, ``:``). Measured
# (tracemalloc, CPython 3.12): a scalar costs <= 54 B, a container or key <= 139 B, so these cap a
# parse near 450 MB plus 70 MB. Real results stay far below: dense repeat digests (32 items x 5
# outputs x 10,000 runs) are 3.2M values in ~37 MB; a full run_cubin@1 batch ~290k; ncu_profile@1
# ~41k values and 16k keys. One value per 16 bytes of the batch cap: 8,388,608.
_MAX_JSON_VALUES = _MAX_BATCH_RESPONSE_BYTES // 16
# Containers and keys cost ~2.5x a scalar and are few in real results: a lower bound.
_MAX_JSON_NODES = 500_000
# run_harness: posted code chose the shape (<= ~70 MB of objects).
_HARNESS_MAX_JSON_VALUES = 500_000

# With escapes removed a string is quote, no quote, quote: no backtracking.
_JSON_ESCAPE = re.compile(r"\\[\s\S]")
_JSON_STRING = re.compile(r'"[^"]*"')


def _json_marks(text: str) -> tuple[int, int]:
    """Counts over ``text`` with strings included: a fast upper bound on the exact count."""
    opens = text.count("[") + text.count("{")
    return text.count(",") + opens, opens + text.count(":")


def _json_counts_outside_strings(text: str) -> tuple[int, int]:
    """(values, containers and keys) outside JSON strings in linear time; it agrees with
    json.loads up to json's first error."""
    if '"' in text:
        text = _JSON_STRING.sub("", _JSON_ESCAPE.sub("", text))
    return _json_marks(text)


def _check_result_json(strings: list, context: str, *, max_values: int,
                       max_nodes: int | None = None, what: str = "GPU") -> None:
    """Every GPU result's bounds before json.loads: ASCII only (one non-BMP char would store the
    whole text at four bytes per char), and the dispatch's value and node counts."""
    max_nodes = _MAX_JSON_NODES if max_nodes is None else max_nodes
    texts = []
    for i, r in enumerate(strings):
        if not isinstance(r, (str, bytes, bytearray)):
            continue                                # json.loads refuses it
        if not r.isascii():
            raise ValueError(f"{context}[{i}]: the {what} result is not ASCII JSON "
                             "(GPU containers write json.dumps output, which is ASCII)")
        texts.append(r if isinstance(r, str) else bytes(r).decode("ascii"))
    counts = [_json_marks(t) for t in texts]
    values, nodes = sum(c[0] for c in counts), sum(c[1] for c in counts)
    if values > max_values or nodes > max_nodes:    # strings may hold the marks too
        counts = [_json_counts_outside_strings(t) for t in texts]
        values, nodes = sum(c[0] for c in counts), sum(c[1] for c in counts)
    why = "a bound on what parsing them costs the router; split the batch"
    if values > max_values:
        raise ValueError(f"{context}: the {what} results hold {values} JSON values, "
                         f"max {max_values} ({why}"
                         + (", or ask for fewer repeat runs with digests)"
                            if what == "GPU" else ")"))
    if nodes > max_nodes:
        raise ValueError(f"{context}: the {what} results hold {nodes} JSON containers "
                         f"and keys, max {max_nodes} ({why})")


def _check_harness_results(strings: list, context: str) -> None:
    """The harness path's bounds: per-result and per-dispatch bytes,
    ASCII, its lower value count."""
    total = 0
    for i, r in enumerate(strings):
        if not isinstance(r, str):
            continue
        if len(r) > _HARNESS_MAX_RESULT_BYTES:
            raise ValueError(f"{context}[{i}]: harness result is {len(r)} bytes, "
                             f"max {_HARNESS_MAX_RESULT_BYTES} (KBOX_HARNESS_RESULT_MAX_BYTES)")
        total += len(r)
    if total > _HARNESS_MAX_DISPATCH_BYTES:
        raise ValueError(f"{context}: harness results are {total} bytes, max "
                         f"{_HARNESS_MAX_DISPATCH_BYTES} (KBOX_HARNESS_RESULTS_MAX_BYTES)")
    _check_result_json(strings, context, max_values=_HARNESS_MAX_JSON_VALUES,
                       what="harness")


def _require_plain_results(strings, func_name: str) -> None:
    """The reply must be plain strings: Modal unpickles it in this router process, so a hostile
    container must not smuggle a live object through (docs/HARNESS_SECURITY.md)."""
    if not isinstance(strings, list):
        raise ValueError(f"{func_name}: the container returned "
                         f"{type(strings).__name__}, not a list of results")
    for i, r in enumerate(strings):
        if not isinstance(r, (str, bytes)):
            raise ValueError(f"{func_name}: result {i} is "
                             f"{type(r).__name__}, not a JSON string")


def _check_response_size(result_json: str, context: str) -> None:
    """Reject an oversized response before json.loads (the request
    side has _check_payload_size)."""
    if not isinstance(result_json, (str, bytes)):
        return  # nothing to check; json.loads will fail downstream
    n = len(result_json)
    if n > _MAX_RESPONSE_BYTES:
        raise ValueError(
            f"{context}: server response too large ({n} bytes, "
            f"max {_MAX_RESPONSE_BYTES}). GPU container may be "
            "bypassing Wave 246's reply cap or returning a "
            "pathological diagnostic dump.")


# Tiny items can pass the byte limits while serial execution wedges a server.
_MAX_BATCH_ITEMS = 64


def _env_positive_float(name: str) -> "float | None":
    raw = os.environ.get(name)
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}={raw!r} is not a valid float") from exc
    if value <= 0:
        return None
    return value


def _env_nonnegative_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}={raw!r} is not a valid int") from exc
    if value < 0:
        raise ValueError(f"{name}={value} must be >= 0")
    return value


def _modal_stall_retry_config() -> tuple["float | None", int]:
    stall_s = _env_positive_float(_MODAL_STALL_RETRY_S_ENV)
    if stall_s is None:
        return None, 0
    return stall_s, _env_nonnegative_int(_MODAL_STALL_RETRIES_ENV, 1)


def _one_off_gpu_cls(gpu_type: str | None = None):
    return _single_use_cls("OneOffGpuEvaluator", gpu_type)


def _harness_gpu_cls(gpu_type: str | None = None, volumes: dict | None = None):
    # The only class running posted Python, hardened and single-use.
    return _single_use_cls("HarnessGpuEvaluator", gpu_type, volumes=volumes)


# with_options cannot change isolation flags, so the posture picks the deployed class.

POSTURES = ("untrusted", "trusted")

# Memoize handles, not instances: a handle keeps its hydration (the class lookup, its function
# and the bound options, three control-plane round trips), so each instance made from it spawns
# with one. Every run and profile route takes its handle here; the harness route binds a volume
# of its own per call and builds a fresh one. A stale handle can pin a prior deploy, so
# KBOX_GPU_CLS_MEMO_TTL_S (45 s; <= 0 disables) bounds it inside the ~60 s drain.

_CLS_MEMO: dict = {}
_CLS_MEMO_LOCK = threading.Lock()
_CLS_MEMO_TTL_ENV = "KBOX_GPU_CLS_MEMO_TTL_S"
_cls_memo_now = time.monotonic          # test seam


def _cls_memo_ttl_s() -> float:
    try:
        return max(0.0, float(os.environ.get(_CLS_MEMO_TTL_ENV, "45")))
    except ValueError:
        return 45.0


def _cls_memo_clear() -> None:
    """Drop every memoized handle (tests; also safe to call live)."""
    with _CLS_MEMO_LOCK:
        _CLS_MEMO.clear()


def _cls_memo_get_or_build(posture: str, gpu_type, build):
    ttl = _cls_memo_ttl_s()
    if ttl <= 0:
        return build()
    key = (posture, gpu_type)
    now = _cls_memo_now()
    with _CLS_MEMO_LOCK:
        entry = _CLS_MEMO.get(key)
        if entry is not None:
            handle, expires_at = entry
            if now < expires_at:
                return handle
        for k in [k for k, (_h, exp) in _CLS_MEMO.items() if exp <= now]:
            del _CLS_MEMO[k]
    handle = build()  # from_name is lazy: hydration happens on first use and sticks to the handle
    with _CLS_MEMO_LOCK:
        _CLS_MEMO[key] = (handle, now + ttl)
    return handle


def _trusted_gpu_cls(gpu_type: str | None = None):
    # TrustedGpu is warm, off the network (so it spills a reply past 8 KiB), and keeps Modal's API:
    # for self-produced cubins.
    cls = modal.Cls.from_name(_GPU_APP_NAME, "TrustedGpu")
    if gpu_type:
        cls = cls.with_options(gpu=_modal_gpu(gpu_type))
    return cls


def _posture_cls(posture: str, gpu_type=None):
    """Resolve the posture's class, refusing unknown values before any traffic."""
    if posture == "untrusted":
        def build():
            return _one_off_gpu_cls(gpu_type)
    elif posture == "trusted":
        def build():
            return _trusted_gpu_cls(gpu_type)
    else:
        raise ValueError(
            f"unknown posture {posture!r}; expected one of {POSTURES}")
    # Untrusted handles carry a per-budget execution cap; the warm trusted class does not.
    key = (gpu_type, _exec_cap_s()) if posture == "untrusted" else gpu_type
    return _cls_memo_get_or_build(posture, key, build)


def _stamp_warm_at_submit(container, submit_epoch) -> None:
    """Say in a warm GPU's container block whether the container was up before this call's first
    spawn: ``warm_at_submit`` (its ready_epoch at or before the router's submit epoch) and
    ``ready_lead_s`` (submit minus ready; negative when the container came up after). The two
    epochs come from two machines' clocks, so a lead within their skew is a judgement call. A
    missing warm_at_submit means unknown, never false."""
    if not isinstance(container, dict):
        return
    ready = container.get("ready_epoch")
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (ready, submit_epoch)):
        container["warm_at_submit"] = ready <= submit_epoch
        container["ready_lead_s"] = round(submit_epoch - ready, 4)


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _boot_block(timings: dict) -> dict:
    container = timings.get("container")
    container = container if isinstance(container, dict) else {}
    return container.get("boot") if isinstance(container.get("boot"), dict) else {}


def _container_first_epoch(timings: dict):
    """Where Modal's part of a cold start ends and ours begins: the container process's start, or
    the first step after a restore from a memory snapshot. None without the boot block."""
    boot = _boot_block(timings)
    first = boot.get("enter_epoch" if boot.get("snapshot") == "restored" else "proc_start_epoch")
    return first if _num(first) else None


def _booted_after_send(timings: dict, spawned_epoch) -> "bool | None":
    """Whether the container that answered booted after the send (``spawned_epoch``), so the call
    paid its start: told by when our code started loading (load_start_epoch, or enter_epoch after
    a restore), which is sub-second, else by the process start, which is floored to the second, so
    a start less than a second before the send counts as after it. None when no epoch tells."""
    boot = _boot_block(timings)
    first = _container_first_epoch(timings)
    if first is None or not _num(spawned_epoch):
        return None
    loading = boot.get("enter_epoch" if boot.get("snapshot") == "restored" else "load_start_epoch")
    return loading > spawned_epoch if _num(loading) else first > spawned_epoch - 1.0


def _modal_queue_s(timings: dict, spawned_epoch, earlier_wait_s=0.0) -> "float | None":
    """Modal's own part of a dispatch's wait (docs/BATCH_ENVELOPE_TIMING.md, modal_queue_s). For
    the send that answered (``spawned_epoch``): in a container that booted after that send,
    Modal's part ends at its process start (or, restored from a snapshot, the first step after
    the restore), and the rest is our boot. In one that was up before the send, or when no boot
    epoch tells, the whole wait until the call's start is Modal's (modal_sched_s); which of the
    two it was is ``_booted_after_send``'s answer. The epochs are two machines' clocks, so the
    time is held within [0, modal_sched_s]. ``earlier_wait_s`` is the whole wait
    of the sends before it (a stall retry, a resend after a retired container or to an older GPU
    app), added whole. None without the epochs it needs."""
    sched = timings.get("modal_sched_s") if _num(timings.get("modal_sched_s")) else None
    part = sched
    first = _container_first_epoch(timings)
    if _booted_after_send(timings, spawned_epoch):
        part = first - spawned_epoch
    if part is None:
        return None
    part = max(0.0, part) if sched is None else min(max(0.0, part), sched)
    return round(part + max(0.0, float(earlier_wait_s or 0.0)), 4)


def _cpu_compiler_scaledown_s() -> int:
    import os
    try:
        v = int(os.environ.get("KBOX_CPU_COMPILER_SCALEDOWN_S", "5"))
    except ValueError:
        return 5
    return max(2, min(1200, v))


def _cpu_nvrtc_cls(dynamic_batch: bool = True):
    name = "CpuNvrtcBatchCompiler" if dynamic_batch else "CpuNvrtcCompiler"
    return modal.Cls.from_name(_APP_NAME, name)


_SYNC_STARTER: list = []            # [the starter or None], once looked up (sync_call_starter)
#: seconds this router spawns every GPU call after a GPU app refused reply_budget or accept_zlib (a
#: rollback while it drains), as before SYNC calls: long enough that a drain does not pay a failed SYNC
#: send per call, short enough that one refusal does not slow every later call until the router
#: restarts once the new build serves again. Another refusal starts the window again.
_SPAWN_ONLY_S = 600.0
_SPAWN_ONLY_UNTIL = [0.0]           # [the monotonic time the window ends]


def _spawn_only() -> bool:
    """Whether this router spawns its GPU calls now (_SPAWN_ONLY_S)."""
    return time.monotonic() < _SPAWN_ONLY_UNTIL[0]


def _spawn_only_for_a_while() -> None:
    _SPAWN_ONLY_UNTIL[0] = time.monotonic() + _SPAWN_ONLY_S


def sync_call_starter():
    """A blocking ``start(fn, args, kwargs) -> function call id`` that makes a SYNC call of
    ``fn`` without waiting for it, or None when this Modal client lacks the one private method it
    uses, ``_Function._call_function_nowait(args, kwargs, invocation_type)`` (modal 1.5.4 and
    1.5.5). Function.spawn is the same method with the ASYNC type, which caps the reply inline at
    8 KiB; a SYNC call's cap is 2 MiB, and both keep their id, so a SYNC call is polled, fetched
    again and cancelled through modal.FunctionCall.from_id like a spawned one. The deploy checks
    it is there (kernelbox.deploy), and the router falls back to spawn when it is not."""
    if not _SYNC_STARTER:
        _SYNC_STARTER.append(_look_up_sync_starter())
    return _SYNC_STARTER[0]


def _look_up_sync_starter():
    try:
        import inspect
        from modal._functions import _Function
        from modal._utils.async_utils import synchronizer
        from modal_proto import api_pb2
        names = list(inspect.signature(_Function._call_function_nowait).parameters)
        sync_type = api_pb2.FUNCTION_CALL_INVOCATION_TYPE_SYNC
    except Exception as exc:  # noqa: BLE001 - any change of the client means spawn
        print(f"[modal_gpu] SYNC calls are off ({type(exc).__name__}: {str(exc)[:160]}); GPU "
              "calls are spawned, and replies past 8 KiB go through the task store",
              file=sys.stderr, flush=True)
        return None
    if names[:4] != ["self", "args", "kwargs", "function_call_invocation_type"]:
        print(f"[modal_gpu] SYNC calls are off (modal {modal.__version__}'s "
              f"_call_function_nowait takes {names}); GPU calls are spawned",
              file=sys.stderr, flush=True)
        return None

    def start(fn, args: tuple, kwargs: dict) -> str:
        # Only the Function is translated to Modal's own object. spawn translates no input
        # (synchronizer.no_input_translation), so the arguments go as given, and a modal.Volume
        # among them reaches the container as the blocking Volume, whose commit() the harness
        # calls without awaiting it.
        @synchronizer.create_blocking
        async def go(function) -> str:
            await function.hydrate()        # spawn's live_method does the same
            invocation = await function._call_function_nowait(args, kwargs, sync_type)
            return invocation.function_call_id
        return go(fn)
    return start


def _start_call(fn, args: tuple, keywords: dict, *, sync: bool):
    """Start one GPU call -> its FunctionCall. With ``sync`` (a GPU app of this router's own
    build, whose methods take ``reply_budget``) and the starter there (``sync_call_starter``), a
    SYNC call with ``reply_budget=SYNC_SPILL_BUDGET_BYTES``: a reply within it comes inline and
    needs no task-store commit or read (kernelbox.result_spill). Else Function.spawn with no
    budget, whose container keeps its own (7,600 bytes) and spills past it. The budget goes only
    with a SYNC call, so a container never returns past the cap of the call it serves. Only a
    Modal Function has the private method (a test's stand-in spawns). A starter that fails as a
    changed client would, with an AttributeError or TypeError, spawns this call and every later
    one, since this process keeps its client (the starter is then None); a GPU app that refused the
    budget spawns them for _SPAWN_ONLY_S (``_spawn_only``)."""
    usable = sync and not _spawn_only() and isinstance(fn, _ModalFunction)
    start = sync_call_starter() if usable else None
    if start is None:
        return fn.spawn(*args, **keywords)
    from .result_spill import SYNC_SPILL_BUDGET_BYTES
    try:
        call_id = start(fn, args, {**keywords, "reply_budget": SYNC_SPILL_BUDGET_BYTES})
    except (AttributeError, TypeError) as exc:
        _SYNC_STARTER[:] = [None]
        print(f"[modal_gpu] the SYNC starter failed ({type(exc).__name__}: {str(exc)[:200]}); "
              "this router spawns its GPU calls from now on", file=sys.stderr, flush=True)
        return fn.spawn(*args, **keywords)
    # from_id's loader makes no RPC; hydrating it gives the handle its object_id at once, as
    # spawn's has (the logs, the call ids and the placement probe read it)
    return modal.FunctionCall.from_id(call_id).hydrate()


#: The longest one wait for a spawned call's result blocks while an MCP caller can cancel it
#: (a cancel scope is set). Modal's FunctionCall.get does not return when its call is cancelled:
#: on 2026-11-12 a get blocked in another thread ran out its whole 30 s timeout after
#: fc.cancel() had returned, so a cancelled, never-placed call kept its gpu_queue row (and its
#: GPU slot here) for the rest of the wait. Each wait is one Modal RPC, and a result that arrives
#: during one returns at once, so the slice costs a placed call nothing. 5 s is the trade: a
#: cancelled call frees its row within 5 s, and a 300 s wait makes 60 RPCs (2 s made 150; the
#: old 30 s made 10), a 30-minute one 360.
_CANCEL_POLL_S = 5.0


def _get_modal_call_with_progress(fc, *, context: str,
                                  timeout: "float | None",
                                  interval: float = 30.0,
                                  stall_timeout: "float | None" = None,
                                  single_use: bool = False) -> str:
    """Poll a spawned call, reporting its id, placement and elapsed time. ``single_use`` says
    how a deadline cancels it (``_gpu_cancel.cancel``)."""
    object_id = getattr(fc, "object_id", None)
    scope = _CANCEL_SCOPE.get()
    start = time.monotonic()
    print(
        f"[modal_gpu] {context}: spawned call={object_id or '<unknown>'} "
        f"timeout={timeout if timeout is not None else 'none'}s",
        file=sys.stderr, flush=True,
    )
    last_note = 0.0                     # when "still waiting" was last printed
    while True:
        _check_abandoned(scope, fc, context)
        elapsed = time.monotonic() - start
        stopping = scope is not None and scope.cancelled.is_set()
        # The caller's wait already ended. These local deadlines must not abandon its
        # unresolved remote or trigger a replacement while the scheduler still owns it.
        remaining = None if timeout is None or stopping else float(timeout) - elapsed
        stall_remaining = (
            None if stall_timeout is None or stopping else float(stall_timeout) - elapsed)
        if remaining is not None and remaining <= 0:
            _gpu_cancel.cancel(fc, single_use=single_use)
            raise TimeoutError(
                f"{context}: Modal GPU call {object_id or '<unknown>'} "
                f"exceeded {timeout}s")
        if stall_remaining is not None and stall_remaining <= 0:
            _gpu_cancel.cancel(fc, single_use=single_use)
            raise _ModalCallStalled(
                f"{context}: Modal GPU call {object_id or '<unknown>'} "
                f"stalled for {stall_timeout}s before returning")
        waits = [max(0.0, interval - (elapsed - last_note))]
        if remaining is not None:
            waits.append(remaining)
        if stall_remaining is not None:
            waits.append(stall_remaining)
        if scope is not None:
            waits.append(_CANCEL_POLL_S)
        wait_s = min(waits)
        try:
            result = fc.get(timeout=wait_s)
            print(
                f"[modal_gpu] {context}: completed call="
                f"{object_id or '<unknown>'} elapsed={time.monotonic() - start:.1f}s",
                file=sys.stderr, flush=True,
            )
            _note_progress("collecting", call_id=object_id)
            return result
        except (_ModalInternalFailure, _ModalOutputExpired) as exc:
            # "Server has lost track of input", or an output that expired (Modal's own
            # TimeoutError, not the built-in one above): a lost reply fails in words, never as an
            # empty success
            raise RuntimeError(
                f"{context}: Modal lost GPU call {object_id or '<unknown>'} or its reply "
                f"({type(exc).__name__}: {exc or 'no detail'}); no result came back, run it "
                "again") from exc
        except TimeoutError:
            elapsed = time.monotonic() - start
            if elapsed - last_note >= interval:
                last_note = elapsed
                print(
                    f"[modal_gpu] {context}: still waiting call="
                    f"{object_id or '<unknown>'} elapsed={elapsed:.1f}s",
                    file=sys.stderr, flush=True,
                )



def _spawn_get_modal_call_with_retries(spawn_fn, payload_str: str, *,
                                       context: str,
                                       timeout: "float | None",
                                       single_use: bool = False,
                                       resend_retired: bool = False,
                                       meta: "dict | None" = None,
                                       ) -> tuple[str, dict]:
    """Retry only stalls once a call id exists: a duplicated slow spawn could still
    succeed and orphan the original. With ``resend_retired`` (the TrustedGpu routes only), a
    call that a retired warm container refused ran nothing, so it goes once more
    (``_gpu_cancel.retired_refusal``). ``single_use`` says how a cancel stops the call
    (``_gpu_cancel.cancel``). ``meta``, when given, is filled in place and returned, and it may
    hold an earlier send of the same call (_dispatch_batch's retry without start_by), whose first
    ``submit_epoch``, retired call id and call ids it keeps."""
    stall_s, max_retries = _modal_stall_retry_config()
    overall_start = time.monotonic()
    meta = {} if meta is None else meta
    for key, empty in (("modal_spawn_s", 0.0), ("modal_wait_s", 0.0), ("modal_retries", 0),
                       ("modal_function_call_ids", []), ("modal_stalled_call_ids", [])):
        meta.setdefault(key, empty)
    scope = _CANCEL_SCOPE.get()
    attempt = 0
    while True:
        _check_abandoned(scope, None, context)  # retry boundary: never spawn a replacement for a cancelled caller
        _note_progress("spawning", attempt=attempt)
        t_spawn = time.monotonic()
        if "submit_epoch" not in meta:
            # the first send's epoch: a container ready before it was up for this call
            meta["submit_epoch"] = time.time()
        fc = spawn_fn(payload_str)
        meta["modal_spawn_s"] += time.monotonic() - t_spawn
        if scope is not None:
            # single_use first: a cancel from the loop in between must not meet the new call
            # with the old call's way
            scope.single_use, scope.fc = single_use, fc
        object_id = getattr(fc, "object_id", None)
        if object_id:
            meta["modal_function_call_ids"].append(object_id)
        # The batch-status probe reads this call's placement from here.
        _note_progress("spawned", call_id=object_id, fc=fc, attempt=attempt)
        remaining = None
        if timeout is not None:
            remaining = float(timeout) - (time.monotonic() - overall_start)
            if remaining <= 0:
                _gpu_cancel.cancel(fc, single_use=single_use)
                raise TimeoutError(
                    f"{context}: Modal GPU call exceeded {timeout}s "
                    "before result collection")
        t_wait = time.monotonic()
        meta["spawned_epoch"] = time.time()   # wait-leg split (below)
        meta["modal_earlier_wait_s"] = meta["modal_wait_s"]   # the sends before this one
        label = context if attempt == 0 else f"{context} retry={attempt}"
        if "modal_retired_call_id" in meta:
            label += " resent after a retired container"
        try:
            result = _get_modal_call_with_progress(
                fc,
                context=label,
                timeout=remaining,
                stall_timeout=stall_s,
                single_use=single_use,
            )
        except _ModalCallStalled:
            meta["modal_wait_s"] += time.monotonic() - t_wait
            if object_id:
                meta["modal_stalled_call_ids"].append(object_id)
            if attempt >= max_retries:
                raise
            attempt += 1
            meta["modal_retries"] = attempt
            print(
                f"[modal_gpu] {context}: retrying stalled Modal call "
                f"{attempt}/{max_retries}",
                file=sys.stderr, flush=True,
            )
            continue
        except BaseException:
            # every send's wait counts, also one that _dispatch_batch sends again without
            # start_by (an older GPU app's TypeError) and an internal failure
            meta["modal_wait_s"] += time.monotonic() - t_wait
            raise
        meta["modal_wait_s"] += time.monotonic() - t_wait
        if (resend_retired and "modal_retired_call_id" not in meta
                and _gpu_cancel.retired_refusal(result)):
            # A warm container retired after a profile ran nothing of this call
            # (kernelbox._warm_profile_guard): send it once more, to a container Modal starts
            # in its place. A second refusal goes back as the cancel it is. Only a TrustedGpu
            # reply is read so: its replies are built by its own code, while posted harness
            # code writes its child's result strings and could forge the mark.
            meta["modal_retired_call_id"] = object_id
            print(f"[modal_gpu] {context}: call {object_id or '<unknown>'} reached a warm "
                  "container retired after a profile and ran nothing; sending it once more",
                  file=sys.stderr, flush=True)
            continue
        meta["result_epoch"] = time.time()
        meta["modal_function_call_id"] = object_id
        return result, meta



def precompile_on_modal_cpu(sources: list[dict],
                            gpu_type: str = "H100",
                            *,
                            max_containers: int = 32,
                            force: bool = False,
                            chunk_size: int = 8,
                            store_async: bool = True,
                            dynamic_batch: bool = True,
                            return_cubins: bool = False,
                            return_ptx: bool = False,
                            return_sass: bool = False,
                            return_source_map: bool = False,
                            read_cache: bool = False,
                            cpu: "float | None" = None,
                            memory: "int | None" = None,
                            timeout: int = 300,
                            math_flags: "list | None" = None) -> dict:
    """Compile CUDA sources (``{"source", "defines"?, "labels"?, "func_name"?}``) on Modal CPU
    workers into the shared cubin Dict, optionally returning the cubins as base64.
    ``math_flags``: the effective NVRTC math switches (None: fast math)."""
    from .nvrtc import _math_opts
    math_flags = _math_opts(math_flags)
    from kerneltools.gpu_arch import modal_gpu_to_sm_arches

    if not isinstance(sources, list):
        raise ValueError("sources must be a list")
    unique = []
    seen = set()
    for i, item in enumerate(sources):
        if isinstance(item, str):
            item = {"source": item}
        if not isinstance(item, dict):
            raise ValueError(f"sources[{i}] must be a dict or string")
        source = item.get("source")
        if not isinstance(source, str) or not source:
            raise ValueError(f"sources[{i}].source must be non-empty str")
        key = json.dumps(
            {"source": source, "defines": item.get("defines")},
            sort_keys=True, separators=(",", ":"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    sm_arches = modal_gpu_to_sm_arches(gpu_type)
    chunk_size = max(1, min(32, int(chunk_size)))
    max_containers = max(1, min(64, int(max_containers)))
    if cpu is None:
        # KBOX_MODAL_CPU_NVRTC_CPU or precompile_cpu may raise it to 4.0.
        cpu = float(os.environ.get("KBOX_MODAL_CPU_NVRTC_CPU", "2.0"))
    if memory is None:
        memory = int(os.environ.get("KBOX_MODAL_CPU_NVRTC_MEMORY_MB", "2048"))
    cpu = max(0.125, min(4.0, float(cpu)))
    memory = max(256, min(8192, int(memory)))
    payload_chunk_size = 1 if dynamic_batch else chunk_size
    payloads = []
    request_id = 0
    for sm_arch in sm_arches:
        for offset in range(0, len(unique), payload_chunk_size):
            chunk = unique[offset:offset + payload_chunk_size]
            sources_chunk = [it["source"] for it in chunk]
            defines_chunk = [it.get("defines") for it in chunk]
            func_names = [
                it.get("func_name") or f"kernel_{offset + j}"
                for j, it in enumerate(chunk)
            ]
            labels = [
                list(it.get("labels") or [])[:8]
                for it in chunk
            ]
            payloads.append(json.dumps({
                "request_id": request_id,
                "sm_arch": sm_arch,
                "source_offset": offset,
                "kernel_source": (
                    sources_chunk[0] if len(sources_chunk) == 1
                    else sources_chunk),
                "source_labels": labels,
                "func_names": (
                    func_names[0] if len(func_names) == 1 else func_names),
                "defines": (
                    defines_chunk[0]
                    if len(defines_chunk) == 1 else defines_chunk),
                "force": force,
                "read_cache": read_cache,
                "store_async": store_async,
                "return_cubins": return_cubins,
                "return_ptx": return_ptx,
                "return_sass": return_sass,
                "return_source_map": return_source_map,
                "math_flags": math_flags,
            }))
            request_id += 1

    if not payloads:
        return {
            "ok": True,
            "enabled": True,
            "gpu_type": gpu_type,
            "sm_arches": list(sm_arches),
            "unique_sources": 0,
            "requests": 0,
            "passed": 0,
            "failed": 0,
            "results": [],
        }

    cls = _cpu_nvrtc_cls(dynamic_batch=dynamic_batch).with_options(
        cpu=cpu,
        memory=memory,
        max_containers=max_containers,
        # Native idle retention instead of a keep-warm floor; read here to avoid a circular import.
        scaledown_window=_cpu_compiler_scaledown_s(),
        timeout=timeout,
    )
    if dynamic_batch:
        cls = cls.with_batching(max_batch_size=chunk_size, wait_ms=20)
    compile_fn = cls().compile
    started = time.monotonic()
    results = []
    first_result_s = None
    for raw in compile_fn.map(
            payloads, order_outputs=False, return_exceptions=True):
        elapsed = time.monotonic() - started
        if first_result_s is None:
            first_result_s = elapsed
        if isinstance(raw, BaseException):
            item = {
                "ok": False,
                "error": f"{type(raw).__name__}: {raw}",
                "received_at_s": round(elapsed, 4),
            }
        else:
            try:
                item = json.loads(raw)
            except Exception as exc:
                item = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "received_at_s": round(elapsed, 4),
                }
        if isinstance(item, dict):
            item["received_at_s"] = round(elapsed, 4)
        results.append(item)
    elapsed_s = time.monotonic() - started
    passed = sum(1 for item in results if isinstance(item, dict)
                 and item.get("ok"))
    failed = len(results) - passed
    source_hits = sum(int(item.get("hits") or 0) for item in results
                      if isinstance(item, dict))
    source_compiled = sum(int(item.get("compiled") or 0) for item in results
                          if isinstance(item, dict))
    source_failed = sum(int(item.get("failed") or 0) for item in results
                        if isinstance(item, dict))
    cache_refs = [
        step.get("cache_ref")
        for item in results if isinstance(item, dict)
        for step in (item.get("items") or [])
        if isinstance(step, dict) and isinstance(step.get("cache_ref"), dict)
    ]
    nvrtc_s_sum = round(sum(
        float(step.get("nvrtc_s") or 0.0)
        for item in results if isinstance(item, dict)
        for step in (item.get("items") or [])), 4)
    store_s_sum = round(sum(
        float(step.get("store_s") or 0.0)
        for item in results if isinstance(item, dict)
        for step in (item.get("items") or [])), 4)
    first_item = next(
        (item for item in results if isinstance(item, dict)
         and item.get("received_at_s") is not None),
        None,
    )
    timing_breakdown = None
    if isinstance(first_item, dict) and first_result_s is not None:
        timings = first_item.get("timings") or {}
        steps = first_item.get("items") or []
        first_step = steps[0] if steps and isinstance(steps[0], dict) else {}
        worker_total_s = float(timings.get("total_s") or 0.0)
        timing_breakdown = {
            "first_result_s": round(first_result_s, 4),
            "first_worker_total_s": round(worker_total_s, 4),
            "first_worker_compile_s": round(
                float(timings.get("compile_s") or worker_total_s), 4),
            "first_worker_nvrtc_s": round(
                float(first_step.get("nvrtc_s") or 0.0), 4),
            "first_worker_store_s": round(
                float(first_step.get("store_s") or 0.0), 4),
            "first_container_enter_s": round(
                float(timings.get("container_enter_s") or 0.0), 4),
            "first_result_minus_worker_total_s": round(
                max(0.0, first_result_s - worker_total_s), 4),
            "post_first_result_s": round(
                max(0.0, elapsed_s - first_result_s), 4),
        }
    return {
        "ok": failed == 0,
        "enabled": True,
        "gpu_type": gpu_type,
        "sm_arches": list(sm_arches),
        "unique_sources": len(unique),
        "requests": len(payloads),
        "chunk_size": chunk_size,
        "dynamic_batch": dynamic_batch,
        "max_containers": max_containers,
        "cpu": cpu,
        "memory_mb": memory,
        "force": force,
        "read_cache": read_cache,
        "store_async": store_async,
        "return_cubins": return_cubins,
        "passed": passed,
        "failed": failed,
        "source_hits": source_hits,
        "source_compiled": source_compiled,
        "source_failed": source_failed,
        "cache_refs": cache_refs,
        "first_result_s": round(first_result_s, 3)
        if first_result_s is not None else None,
        "elapsed_s": round(elapsed_s, 3),
        "nvrtc_s_sum": nvrtc_s_sum,
        "store_s_sum": store_s_sum,
        "timing_breakdown": timing_breakdown,
        "results": results,
    }


# The MCP may reload its task-store mount before resolving a newly spilled result.
_result_ref_reload_hook = None
_result_ref_cleanup_hook = None  # (removed_count) -> returns TTL GC + volume commit
# The task store's Volume by its name in modal_shared, which this module does not import (it
# builds the deploy's app): a router that does not mount it reads spilled results through it.
_TASK_STORE_VOLUME_NAME = "kbox-task-store"


def _task_store_volume():
    return modal.Volume.from_name(_TASK_STORE_VOLUME_NAME)


def _unmounted_task_store_reader(reply):
    """A reader of the task store through its Volume's API when ``reply`` names a spilled file
    and this router does not mount the task store, else None, so an inline reply needs no Volume.
    Only the Modal router mounts it, and its mcp/modal.py installs the reload hook. Any other
    router (a local Mode C server, docs/MCP_OPERATOR_REFERENCE.md) reads through the API, even
    with a folder of its own at the worker's file root (KBOX_ONE_OFF_FILE_ROOT), which was taken
    for the mount: the GPU container's spilled reply never showed there, and the read waited out
    its deadline. Its reader removes the files it read once the batch is accepted, as the mounted
    path deletes them."""
    from kernelbox.result_spill import _spilled_anything, volume_reader
    if _result_ref_reload_hook is not None or not _spilled_anything(reply):
        return None
    return volume_reader(_task_store_volume(), task_store=True)


def _share_container_block(results: list) -> None:
    """A warm reply's container block on every result: TrustedGpu puts it on its first result
    alone, so that an ordinary batch stays inline (_modal_committer._trusted_batch), and here each
    other result gets a copy of its own before anything reads them, as each carried one before.
    So every reader of a result's block, the cost log and the queue split among them, reads it."""
    block = next((r["timings"]["container"] for r in results
                  if isinstance(r.get("timings"), dict)
                  and isinstance(r["timings"].get("container"), dict)), None)
    if block is None:
        return
    for r in results:
        timings = r.setdefault("timings", {})
        if not isinstance(timings.get("container"), dict):
            timings["container"] = copy.deepcopy(block)


def _cleanup_result_refs(removed: int = 0) -> None:
    if _result_ref_cleanup_hook is not None:
        try:
            _result_ref_cleanup_hook(removed)
        except Exception as exc:  # best effort cleanup must not mask acceptance
            print(f"[result_spill] cleanup failed: {exc}", file=sys.stderr, flush=True)


def _wait_gpu_app(context: str) -> None:
    """Wait for this deploy, report gpu_app progress, and honor async abandonment."""
    if gpu_app_state.ready_cached():
        return
    scope = _CANCEL_SCOPE.get()

    def cancelled():
        _check_abandoned(scope, None, context)
    gpu_app_state.wait_ready(context=context, check_cancel=cancelled,
                        note=lambda **info: _note_progress("gpu_app", **info))


#: the keywords a GPU method of this router's own build takes beyond an older build's
_NEW_KEYWORDS = ("start_by", "spawned_at", "accept_zlib", "reply_budget")


def _refused_keyword(exc: BaseException) -> "str | None":
    """The one of _NEW_KEYWORDS that an older GPU app refused when Modal bound the call's
    arguments, or None. Under Modal's pickle format the client raises that TypeError itself; under
    cbor, a RemoteError whose message is its repr (as _older_build_error reads it)."""
    text = str(exc)
    if not (isinstance(exc, TypeError)
            or (isinstance(exc, _ModalRemoteError) and text.startswith("TypeError("))):
        return None
    return next((name for name in _NEW_KEYWORDS
                 if f"unexpected keyword argument '{name}'" in text), None)


def _dispatch_batch(items: list, *, func_name: str, context_name: str,
                    validate_item, cls_factory, gpu_type: str,
                    timeout: "float | None",
                    method_name: str = "eval_batch",
                    spill_volume=None,
                    harness_bounds: bool = False,
                    single_use: bool = False,
                    resend_retired: bool = False,
                    warm_guard: "int | None" = None,
                    meta: "dict | None" = None,
                    gpus: int = 1) -> list:
    """Validate and bound the batch before the spawn, then bound, resolve and parse
    every reply before cleanup. ``gpus`` is how many GPUs the class allocates
    (``cls_factory``'s ``<type>:<count>``), which each result's container block names when it is
    more than one, for the cost log. ``single_use`` is true for the classes whose container takes
    one input, which a cancel may terminate (``_gpu_cancel.cancel``); a warm reply's container
    block goes on every result (``_share_container_block``). ``resend_retired`` is
    true for the TrustedGpu routes only: a call a retired warm container refused goes once more
    (``_spawn_get_modal_call_with_retries``). ``warm_guard``, when given, goes with every send
    as that keyword (TrustedGpu.profile_batch: the cleanup version the warm profile route asks
    for). ``meta``, when given, is filled in place with every send's record, so a caller can read
    which calls were spawned (``modal_function_call_ids``) when this raises."""
    if len(items) > _MAX_BATCH_ITEMS:
        raise ValueError(
            f"{func_name}: batch too long "
            f"({len(items)} items, max {_MAX_BATCH_ITEMS}). "
            "Split into smaller batches.")
    for i, it in enumerate(items):
        validate_item(i, it)

    payloads_json = [json.dumps(it) for it in items]
    aggregate_payload = "".join(payloads_json)
    # The MCP admission wait may already have cached it.
    _wait_gpu_app(context_name)
    # Item limits do not bound a fat batch.
    _check_payload_size(aggregate_payload, func_name)

    def _spawn(_payload):
        # The Function is reported with the call for backlog and runner probes.
        fn = getattr(cls_factory(gpu_type)(), method_name)
        # No reply is read past the deadline, so a call that starts later refuses itself, and a
        # TrustedGpu call that starts late looks for a cancel mark (_gpu_cancel.refusal). Only a
        # GPU app of this router's own deploy takes the two arguments.
        given_up = {}
        own_build = gpu_app_state.own_build_ready() and not sent["refused"]
        if own_build:
            now = time.time()
            ends = [t for t in (_GIVE_UP_AT.get(), None if timeout is None else
                                now + float(timeout) - (time.monotonic() - t_dispatch))
                    if t is not None]
            given_up = {"start_by": min(ends) if ends else None, "spawned_at": now}
            # Only a matched TrustedGpu.run_batch can send compressed inline replies, which only
            # a spawned call's reply needs. Other classes and old callers keep the original wire.
            # It goes before the SYNC call's reply_budget, so an app older than both names it.
            if (not single_use and resend_retired and method_name == "run_batch"
                    and not sent["legacy_reply"]):
                given_up["accept_zlib"] = True
        sent["given_up"] = bool(given_up)
        sent["zlib"] = "accept_zlib" in given_up
        keywords = given_up if warm_guard is None else {**given_up, "warm_guard": warm_guard}
        args = (payloads_json,) if spill_volume is None else (payloads_json, spill_volume)
        fc = _start_call(fn, args, keywords, sync=own_build and not sent["spawn_only"])
        _note_progress("spawned", call_id=getattr(fc, "object_id", None),
                       fc=fc, fn=fn)
        return fc
    t_dispatch = time.monotonic()           # the deadline below runs from here
    sent = {"given_up": False, "refused": False, "zlib": False, "legacy_reply": False,
            "spawn_only": False}
    context = f"{context_name} n={len(items)} gpu={gpu_type}"
    meta = {} if meta is None else meta     # both sends' record, when there are two (below)
    try:
        result_strings, modal_call_meta = _spawn_get_modal_call_with_retries(
            _spawn, aggregate_payload, context=context, timeout=timeout, single_use=single_use,
            resend_retired=resend_retired, meta=meta)
    except (TypeError, _ModalRemoteError) as exc:
        # A GPU app older than its ready record (a rollback while this router drains) refuses the
        # arguments before its body runs, so the call goes once more without them. It goes again
        # only on an error that names one of them, never on a TypeError the body raised. An app
        # that takes start_by but not reply_budget keeps its deadline and is spawned; one that
        # takes no accept_zlib is older than reply_budget too, so it is spawned without either.
        refused = _refused_keyword(exc) if sent["given_up"] else None
        if refused is None or (refused == "accept_zlib" and not sent["zlib"]):
            raise
        if refused in ("accept_zlib", "reply_budget"):
            sent["spawn_only"] = True
            _spawn_only_for_a_while()      # the later calls too: no failed SYNC send each time
            sent["legacy_reply"] = sent["legacy_reply"] or refused == "accept_zlib"
            what = (f"no {refused}; sent again as a spawned call, with its deadline, and this "
                    f"router spawns its GPU calls for the next {_SPAWN_ONLY_S:.0f} s")
        else:
            sent["refused"] = True
            what = f"no {refused}; sent again as a spawned call without the new arguments"
        print(f"[modal_gpu] {context}: the GPU app takes {what} ({exc})",
              file=sys.stderr, flush=True)
        left = None if timeout is None else float(timeout) - (time.monotonic() - t_dispatch)
        result_strings, modal_call_meta = _spawn_get_modal_call_with_retries(
            _spawn, aggregate_payload, context=context, timeout=left, single_use=single_use,
            resend_retired=resend_retired, meta=meta)
    # Returns past their call's inline budget come as task-store references, from every GPU class
    # (no GPU container can upload to Modal's blob storage, TrustedGpu included,
    # kernelbox.result_spill): preflight every size, read and parse the whole batch, then delete
    # the evidence. An inline reply, small or up to a SYNC call's budget, passes the same checks.
    from kernelbox.result_spill import (INLINE_KIND, resolve_results, spill_end_epoch, spill_split,
                                        unpack_inline_zlib)
    compressed_bytes = None
    if isinstance(result_strings, dict) and result_strings.get("kind") == INLINE_KIND:
        if not sent["zlib"]:
            raise ValueError(f"{func_name}: unexpected compressed GPU reply")
        wire = result_strings
        result_strings = unpack_inline_zlib(wire)
        compressed_bytes = len(wire["data"])
    # A warm reply's spill and commit came after its results were stamped (mark_spill_end). Only
    # the warm class marks it, and a single-use reply's references may be posted code's (the
    # harness), so only a warm reply's mark is read.
    spill_end = None if single_use else spill_end_epoch(result_strings)
    spill_parts = None if spill_end is None else spill_split(result_strings)
    parsed = []

    def accept(strings):
        _require_plain_results(strings, func_name)
        if len(strings) != len(items):
            raise ValueError(f"{func_name}: expected {len(items)} results, got {len(strings)}")
        for i, r in enumerate(strings):
            _check_response_size(r, f"{func_name}[{i}]")
        if harness_bounds:
            _check_harness_results(strings, func_name)
        else:
            _check_result_json(strings, func_name, max_values=_MAX_JSON_VALUES)
        for i, r in enumerate(strings):
            value = json.loads(r)
            if not isinstance(value, dict) or not isinstance(value.get("timings", {}), dict):
                raise ValueError(f"{func_name}: result {i} must be an object with optional object timings")
            parsed.append(value)

    task_store_reader = (_unmounted_task_store_reader(result_strings) if spill_volume is None
                         else None)
    scope = _CANCEL_SCOPE.get()             # the caller's cancel bounds every read and wait below
    if spill_volume is not None or task_store_reader is not None:
        # Harness spills live in this call's ephemeral volume, and a router without the task
        # store's mount reads that one the same way: through the API, with one RESOLVE_WAIT_S
        # deadline and the cancel scope bounding every read.
        from kernelbox.result_spill import volume_reader
        item_cap, total_cap = ((_HARNESS_MAX_RESULT_BYTES, _HARNESS_MAX_DISPATCH_BYTES)
                               if harness_bounds else
                               (_MAX_RESPONSE_BYTES, _MAX_BATCH_RESPONSE_BYTES))
        resolve_results(result_strings, reader=task_store_reader or volume_reader(spill_volume),
                        delete=task_store_reader is not None, max_item_bytes=item_cap,
                        max_total_bytes=total_cap, accept=accept,
                        abort=lambda: _check_abandoned(scope, None, func_name))
    else:
        try:
            resolve_results(result_strings, reload_hook=_result_ref_reload_hook,
                            max_item_bytes=_MAX_RESPONSE_BYTES,
                            max_total_bytes=_MAX_BATCH_RESPONSE_BYTES, accept=accept,
                            cleanup_hook=_cleanup_result_refs,
                            abort=lambda: _check_abandoned(scope, None, func_name))
        except Exception:
            _cleanup_result_refs()  # rejected files expire through the same owner
            raise
    # on replies the checks above have bounded and parsed
    _gpu_cancel.raise_if_refused(parsed)
    if not single_use:
        _share_container_block(parsed)
    # Per-dispatch Modal timings, repeated on every item on purpose.
    dispatch_id = uuid.uuid4().hex[:16]
    for r in parsed:
        if not isinstance(r, dict):
            continue
        t = r.setdefault("timings", {})
        if compressed_bytes is not None:
            t["modal_inline_zlib_bytes"] = compressed_bytes
        t["modal_spawn_s"] = round(
            float(modal_call_meta.get("modal_spawn_s", 0.0)), 4)
        t["modal_wait_s"] = round(
            float(modal_call_meta.get("modal_wait_s", 0.0)), 4)
        if "modal_retired_call_id" in modal_call_meta:
            # the first send reached a warm container retired after a profile and ran nothing,
            # so these results are the second send's (_spawn_get_modal_call_with_retries)
            t["modal_retired_call_id"] = modal_call_meta["modal_retired_call_id"]
        # Worker epochs split the wait into scheduling/delivery and return legs; negative skew
        # clamps to zero, raw epochs kept.
        try:
            fs = t.get("fn_start_epoch")
            fe = t.get("fn_end_epoch")
            if spill_end is not None and isinstance(fe, (int, float)) and spill_end > fe:
                # the spill, the wait for a commit before it and its own commit are the
                # function's time, not Modal's return: they get their own stamp, and the
                # function's end moves after them, where the cost log reads it too
                t["task_store_spill_s"] = round(spill_end - fe, 4)
                t["fn_end_epoch"] = fe = round(spill_end, 4)
                if spill_parts is not None:
                    # where task_store_spill_s went (the wait for a commit in flight, the
                    # writing, the commit), nested so a reader that folds every number in
                    # timings as a stage time does not count it twice
                    t["task_store_spill_split"] = dict(spill_parts)
            se = modal_call_meta.get("spawned_epoch")
            re_ = modal_call_meta.get("result_epoch")
            if all(isinstance(x, (int, float))
                   for x in (fs, fe, se, re_)):
                t["modal_sched_s"] = round(max(0.0, fs - se), 4)
                t["modal_return_s"] = round(max(0.0, re_ - fe), 4)
        except Exception:
            pass
        _stamp_warm_at_submit(t.get("container"), modal_call_meta.get("submit_epoch"))
        if isinstance(t.get("container"), dict):
            # whether this dispatch paid its container's start, and how many GPUs the container
            # holds, for the cost log (mcp/usage_log.py)
            cold = _booted_after_send(t, modal_call_meta.get("spawned_epoch"))
            if cold is not None:
                t["container"]["cold"] = cold
            if gpus > 1:
                t["container"]["gpus"] = gpus
        if _kernel_time.TIME_SPLIT_ON:
            # Modal's part of the wait, and the dispatch id by which the envelope counts it once
            # (mcp/tools/run.py, _results_modal_queue_s)
            t["modal_dispatch_id"] = dispatch_id
            queue = _modal_queue_s(t, modal_call_meta.get("spawned_epoch"),
                                   modal_call_meta.get("modal_earlier_wait_s", 0.0))
            if queue is not None:
                t["modal_queue_s"] = queue
        fid = modal_call_meta.get("modal_function_call_id")
        if fid:
            t["modal_function_call_id"] = fid
        retries = int(modal_call_meta.get("modal_retries", 0))
        if retries:
            t["modal_retries"] = retries
    return parsed


def _validate_run_item(i, item):
    if not isinstance(item, dict):
        raise ValueError(f"items[{i}] must be a dict")
    for field in ("plan", "outputs"):
        if item.get(field) is None:
            raise ValueError(f"items[{i}] missing {field}")


def _validate_profile_item(i, it):
    if not isinstance(it, dict):
        raise ValueError(f"items[{i}] must be a dict")
    if not it.get("cubins_b64"):
        raise ValueError(f"items[{i}] missing cubins_b64")
    if not it.get("func_names"):
        raise ValueError(f"items[{i}] missing func_names")


def _requested_device_count(items, *, profile=False):
    from kerneltools.launch_limits import resolve_gpu_count
    counts = set()
    for item in items:
        if not isinstance(item, dict):
            continue     # the ordinary item validator names malformed payloads
        plan = item if profile else item.get("plan")
        if isinstance(plan, dict):
            value = resolve_gpu_count(plan, modal=True)
            counts.add(value)
    if any(isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 8 for n in counts):
        raise ValueError("gpu_count must be an integer from 1 to 8")
    if len(counts) > 1:
        raise ValueError("a Modal batch must use the same gpu_count for every item")
    return next(iter(counts), 1)


def _dispatch_run_batch(items, gpu_type, timeout, *, posture=None):
    """One run_cubin validator; adapters keep routing and error context."""
    legacy = posture is None
    count = _requested_device_count(items)
    def cls_for(gpu):
        # The legacy route is the untrusted class too, so it shares that memoized handle.
        allocation = f"{gpu}:{count}" if count > 1 else gpu
        return _posture_cls("untrusted" if legacy else posture, allocation)
    return _dispatch_batch(
        items, func_name=("run_cubin_batch_on_modal_gpu" if legacy else
                          "run_batch_on_modal_gpu"),
        context_name=("run_cubin_batch" if legacy else f"run_batch posture={posture}"),
        validate_item=_validate_run_item,
        cls_factory=cls_for,
        gpu_type=gpu_type, timeout=timeout, method_name="run_batch",
        single_use=legacy or posture != "trusted",
        resend_retired=not legacy and posture == "trusted", gpus=count)


def run_cubin_batch_on_modal_gpu(
        items: list,
        gpu_type: str = "L4",
        timeout: "float | None" = 120) -> list:
    """Run run_cubin@1 on the hardened single-use OneOffGpuEvaluator."""
    return _dispatch_run_batch(items, gpu_type, timeout)


async def run_cubin_batch_on_modal_gpu_async(
        items: list,
        gpu_type: str = "L4",
        timeout: "float | None" = 120) -> list:
    """Async twin of :func:`run_cubin_batch_on_modal_gpu`."""
    return await to_thread_cancellable(
        run_cubin_batch_on_modal_gpu, items, gpu_type, timeout)


def run_batch_on_modal_gpu(
        items: list,
        *,
        posture: str = "untrusted",
        gpu_type: str = "L4",
        timeout: "float | None" = 120) -> list:
    """Run run_cubin@1 on the hardened default or the warm trusted class; unknown
    postures refuse before any traffic."""
    if posture not in POSTURES:
        raise ValueError(
            f"run_batch_on_modal_gpu: unknown posture {posture!r}; "
            f"expected one of {POSTURES}")
    return _dispatch_run_batch(items, gpu_type, timeout, posture=posture)


async def run_batch_on_modal_gpu_async(
        items: list,
        *,
        posture: str = "untrusted",
        gpu_type: str = "L4",
        timeout: "float | None" = 120) -> list:
    """Async twin of :func:`run_batch_on_modal_gpu`."""
    return await to_thread_cancellable(
        run_batch_on_modal_gpu, items, posture=posture, gpu_type=gpu_type,
        timeout=timeout)


def _ext_cache_reads(spill_volume):
    """The build cache's reads of a spill volume, bounded like spilled results: one reader slot
    without waiting, one RESOLVE_WAIT_S deadline, cancel checked before each RPC."""
    from kernelbox import result_spill as rs
    scope = _CANCEL_SCOPE.get()
    deadline = time.monotonic() + rs.RESOLVE_WAIT_S

    def check_abort():
        _check_abandoned(scope, None, "run_harness build cache")

    def gate():
        check_abort()
        if time.monotonic() >= deadline:
            raise TimeoutError("the build cache's reads passed the spill deadline")

    def run_reads(thunks):
        return rs._run_bounded(
            thunks, deadline=deadline, check_abort=check_abort, slots=rs._READER_SLOTS,
            timeout_error=lambda: TimeoutError("the build cache's reads passed the "
                                               "spill deadline"))
    return rs.volume_reader(spill_volume), {"run_reads": run_reads, "gate": gate}


def run_harness_batch_on_modal_gpu(
        items: list,
        gpu_type: str = "L4",
        timeout: "float | None" = 120,
        ext_cache=None) -> list:
    """Dispatch run_harness@1 payloads to the single-use HarnessGpuEvaluator, the only
    class that runs posted Python. With ``ext_cache`` the build cache's entries go
    into the spill volume before the spawn and the container's offered builds come
    back out before it is deleted."""
    def _validate(i, it):
        if not isinstance(it, dict):
            raise ValueError(f"items[{i}] must be a dict")
        if not isinstance(it.get("test_source"), str) \
                or not it["test_source"]:
            raise ValueError(f"items[{i}] missing test_source")

    # The build cache's config is the router's alone: a caller's is always dropped.
    from kernelbox.harness_ext_cache import CONFIG_FIELD, payloads_for_dispatch
    if ext_cache is not None or any(isinstance(it, dict) and CONFIG_FIELD in it
                                    for it in items):
        items = payloads_for_dispatch(items, ext_cache)
    # Each dispatch owns one ephemeral spill volume, shared only by its items.
    from kernelbox.result_spill import HARNESS_SPILL_ROOT
    try:
        with modal.Volume.ephemeral() as spill_volume:
            def _cls(gpu):
                return _harness_gpu_cls(
                    gpu, volumes={HARNESS_SPILL_ROOT: spill_volume})
            if ext_cache is not None:
                try:
                    ext_cache.upload(spill_volume)
                except Exception as exc:                 # noqa: BLE001 — the run builds
                    print(f"[run_harness] the build cache upload failed "
                          f"({type(exc).__name__}); its entries are not shipped",
                          file=sys.stderr, flush=True)
            results = _dispatch_batch(
                items, func_name="run_harness_batch_on_modal_gpu",
                context_name="run_harness_batch", validate_item=_validate,
                cls_factory=_cls, gpu_type=gpu_type, timeout=timeout,
                method_name="run_batch", spill_volume=spill_volume,
                harness_bounds=True, single_use=True)
            if ext_cache is not None:
                try:                    # collect never raises; the run's results must survive it
                    reader, bounds = _ext_cache_reads(spill_volume)
                    ext_cache.collect(results, reader, **bounds)
                except Exception as exc:                 # noqa: BLE001
                    print(f"[run_harness] the build cache collect failed "
                          f"({type(exc).__name__}); nothing stored", file=sys.stderr, flush=True)
            return results
    except modal.exception.NotFoundError as exc:
        # Fast packages have no harness class; keep the refusal for routers unaware of the package.
        if "HarnessGpuEvaluator" not in str(exc):
            raise
        from kernelbox.release_package import NO_HARNESS_REFUSAL
        raise RuntimeError(NO_HARNESS_REFUSAL) from exc


def profile_cubin_batch_on_modal_gpu(
        items: list,
        gpu_type: str = "L4",
        timeout: "float | None" = 180) -> list:
    """Dispatch ncu_profile@1 payloads to OneOffGpuEvaluator.profile_batch; the 180 s default
    covers NCU's replay passes."""
    count = _requested_device_count(items, profile=True)
    return _dispatch_batch(
        items, func_name="profile_cubin_batch_on_modal_gpu",
        context_name="ncu_profile_batch", validate_item=_validate_profile_item,
        cls_factory=lambda gpu: _posture_cls(
            "untrusted", f"{gpu}:{count}" if count > 1 else gpu),
        gpu_type=gpu_type, timeout=timeout, method_name="profile_batch",
        single_use=True, gpus=count)


def trusted_profile_batch_on_modal_gpu(
        items: list,
        gpu_type: str = "L4",
        timeout: "float | None" = 180) -> list:
    """Dispatch ncu_profile@1 payloads to the warm TrustedGpu.profile_batch, which cleans up after
    each batch and retires a container it cannot show clean (kernelbox._warm_profile_guard). Only
    for a caller the MCP boundary trusts (mcp/tools/run.py resolve_posture, the decision a trusted
    run takes); every other profile goes to :func:`profile_cubin_batch_on_modal_gpu`, unchanged.
    The items, the bounds on the replies and the 180 s default are that function's.

    Only a GPU app whose cleanup is this router's version may profile warm, and the container
    itself decides that before it runs anything: every warm call carries
    ``warm_guard=_warm_profile_guard.VERSION``, a keyword TrustedGpu.profile_batch requires. A GPU
    app of an older build (a rollback while this router drains, or a dropped deploy record) has
    no such keyword, so Modal's binding of the call fails with a TypeError before any of its body
    runs, and a build of another cleanup version refuses the call. Either way the profile runs
    single-use instead. gpu_app_state.own_build_ready() is only a cheap first filter, since it is
    cached for the router's life.

    A warm call that shows the serving build is the wrong one sends every later trusted profile
    of this router single-use (``_WARM_LATCH``): the binding failure (``_older_build_error``,
    which takes its exact words only), or replies without a
    verdict of this version (``security.warm_cleanup.version`` on every result), which covers a
    version refusal and an older worker's versionless verdict. The profile then runs single-use. A warm
    profile that retires its container, or ends in any other error without a verdict after its
    warm call was spawned (a cancel, a timeout, a reply the checks here reject, or an error the
    container raised; the error goes on), or that had a warm call stall and be cancelled (it may
    have been placed and run, which the router cannot tell, even when a later send was refused or
    came back clean), counts once toward its GPU
    type's breaker instead (a refusal, cancelled_before_start, ran nothing and counts nothing),
    since a container of this build still cleaned up and checked, or retired, after a profile cut
    short: BREAKER_BAD_PROFILES of them on one GPU type within BREAKER_WINDOW_S send trusted
    profiles on that type single-use for BREAKER_PAUSE_S.

    A result that ran warm carries ``security.container: "warm_trusted_modal_gpu"`` and
    ``security.warm_cleanup``; one that ran single-use carries ``security.container:
    "single_use_restricted_modal_gpu"`` (ncu_run's stamp) and no ``warm_cleanup``. The reply's
    posture is the caller's either way."""
    context = "ncu_profile_batch posture=trusted"
    _wait_gpu_app(context)           # caches this router's own ready record, if there is one
    # Like the single-use route's, the timeout starts after the GPU app's wait, and a profile
    # run single-use after a warm call gets what that call left of it.
    t0 = time.monotonic()
    if warm_profiles_off(gpu_type) or not gpu_app_state.own_build_ready():
        return profile_cubin_batch_on_modal_gpu(items, gpu_type, timeout)
    count = _requested_device_count(items, profile=True)
    sends: dict = {}                 # the warm calls' record, filled as the dispatch goes
    try:
        results = _dispatch_batch(
            items, func_name="trusted_profile_batch_on_modal_gpu",
            context_name=context, validate_item=_validate_profile_item,
            cls_factory=lambda gpu: _posture_cls(
                "trusted", f"{gpu}:{count}" if count > 1 else gpu),
            gpu_type=gpu_type, timeout=timeout, method_name="profile_batch",
            resend_retired=True, warm_guard=_warm_profile_guard.VERSION, meta=sends, gpus=count)
    except BaseException as exc:
        stalled = bool(sends.get("modal_stalled_call_ids"))
        if not _older_build_error(exc):
            # One person's cancel or a slow GPU, not the latch. Only an error after a warm call
            # was spawned counts, since only then may a container have run the profile; one before
            # it (a refused item, a payload too large, Modal's control plane, the caller's cancel)
            # says nothing about warm containers. Nor does a refusal (cancelled_before_start):
            # that call ran nothing, and when it is a retired container's second refusal, the
            # profile that retired it was counted already. A stalled call that was cancelled
            # counts all the same, since it may have been placed and run, and the router cannot
            # tell whether it was.
            if stalled or (sends.get("modal_function_call_ids")
                           and not isinstance(exc, _gpu_cancel.CancelledBeforeStart)):
                _count_bad_profile(context, gpu_type)
            raise
        _latch_warm_profiles(context, "the GPU app's TrustedGpu takes no warm_guard, so it is an "
                             "older build")
        dropped = (sends.get("modal_function_call_ids") or [None])[-1]
        return _rerun_single_use(items, gpu_type, _time_left(timeout, t0, context), dropped)
    if all(_vouched(r) for r in results):
        # The verdict is the same on every result of a batch. A warm call that stalled and was
        # cancelled before the one that answered may have been placed and run; a cancel does not
        # retire its container by itself, but a profile it cut short often leaves something that
        # does. The router cannot tell whether a stalled call was placed (Modal tells it nothing
        # until the call returns), so the profile counts once, to be safe, even when the
        # replacement came back clean.
        if (sends.get("modal_stalled_call_ids")
                or any(r["security"]["warm_cleanup"].get("ok") is False for r in results)):
            _count_bad_profile(context, gpu_type)
        return results
    _latch_warm_profiles(context, "a warm reply carried no cleanup verdict of version "
                         f"{_warm_profile_guard.VERSION}, so it is not used")
    dropped = (results[0].get("timings") or {}).get("modal_function_call_id") if results else None
    return _rerun_single_use(items, gpu_type, _time_left(timeout, t0, context), dropped)


def _rerun_single_use(items: list, gpu_type: str, timeout: "float | None",
                      dropped: "str | None") -> list:
    """A trusted profile run single-use after its warm call was not used; each result names that
    warm call in ``timings.modal_dropped_warm_call_id``."""
    rerun = profile_cubin_batch_on_modal_gpu(items, gpu_type, timeout)
    if dropped:
        for r in rerun:
            r.setdefault("timings", {})["modal_dropped_warm_call_id"] = dropped
    return rerun


#: Modal's binding failure of a warm call on a TrustedGpu.profile_batch that lacks one of these
#: keywords, word for word (Python names the method by its qualified name). Every build that takes
#: warm_guard also takes start_by and spawned_at, so a failure on any of them shows an older build.
_OLDER_BUILD_ERRORS = frozenset(
    f"TrustedGpu.profile_batch() got an unexpected keyword argument '{name}'"
    for name in ("warm_guard", "start_by", "spawned_at"))


def _older_build_error(exc: BaseException) -> bool:
    """Whether ``exc`` is Modal's binding failure of a warm call on an older build's
    TrustedGpu.profile_batch (``_OLDER_BUILD_ERRORS``). Under Modal's default pickle payload format
    the client raises the container's TypeError itself; under the cbor format it raises a
    RemoteError whose message is that TypeError's repr. Only the exact message counts, and this
    build's profile_batch turns any TypeError its body raises into a RuntimeError
    (modal_sandbox.TrustedGpu.profile_batch), so a body's error never reads as an older build."""
    if isinstance(exc, TypeError):
        return str(exc) in _OLDER_BUILD_ERRORS
    if isinstance(exc, _ModalRemoteError):
        return str(exc) in {repr(TypeError(message)) for message in _OLDER_BUILD_ERRORS}
    return False


def _vouched(result: dict) -> bool:
    """Whether a warm result carries a cleanup verdict of this router's cleanup version."""
    security = result.get("security")
    cleanup = security.get("warm_cleanup") if isinstance(security, dict) else None
    return (isinstance(cleanup, dict)
            and cleanup.get("version") == _warm_profile_guard.VERSION)


def _latch_warm_profiles(context: str, why: str) -> None:
    """Send every later trusted profile of this router single-use (``_WARM_LATCH``), and say so.
    The first reason stays."""
    with _WARM_LOCK:
        if not _WARM_LATCH:
            _WARM_LATCH.update(at=time.time(), why=why)
    print(f"[modal_gpu] {context}: {why}; every later trusted profile of this router runs "
          "single-use", file=sys.stderr, flush=True)


#: Set (``{"at": epoch, "why": words}``) once a warm profile call showed that the serving build is
#: the wrong one: from then on this router sends every trusted profile to the single-use class
#: (trusted_profile_batch_on_modal_gpu). A redeploy starts a new router, which starts it empty.
_WARM_LATCH: dict = {}

#: The breaker, one per GPU type: BREAKER_BAD_PROFILES bad warm profiles on one GPU type within
#: BREAKER_WINDOW_S send every trusted profile on that type single-use for BREAKER_PAUSE_S. A bad
#: one retired its container, ended in an error without a verdict after its warm call was spawned,
#: or had a warm call stall and be cancelled. If something on real hardware made every warm profile go bad, each would also take the
#: warm container that trusted runs reuse, while one person's cancel or a slow GPU must not end
#: warm profiles until the next deploy, as the latch would. Two cancels on one GPU type within the
#: window do pause that type's warm profiles, for everyone, for an hour.
BREAKER_BAD_PROFILES = 2
BREAKER_WINDOW_S = 600.0
BREAKER_PAUSE_S = 3600.0
#: {GPU type: {"bad_at": epochs of its recent bad warm profiles, "until": the epoch until which its
#: profiles go single-use}}
_WARM_BREAKER: dict = {}
#: held while the latch or the breaker is written or read, so a reader (server_status, another
#: profile) never sees one half-written
_WARM_LOCK = threading.Lock()


def _utc(epoch: float) -> str:
    return time.strftime("%H:%M:%SZ", time.gmtime(epoch))


def warm_profiles_off(gpu_type: "str | None" = None) -> "str | None":
    """Why this router sends trusted profiles on ``gpu_type`` (on any type, when None)
    single-use now, in words, or None while they may go warm (gpu_app_state.own_build_ready
    aside): the latch, or that type's breaker. server_status shows it to a trusted caller
    (mcp/tools/meta.py _your_posture)."""
    latch, paused = _warm_profiles_held(gpu_type)
    if latch:
        return _latch_words(latch)
    if paused:
        return _paused_words(paused)
    return None


def _warm_profiles_held(gpu_type: "str | None") -> tuple:
    """(a copy of the latch, [(GPU type, until epoch)] of the breakers open on ``gpu_type``, or
    on every type when None), read under the lock."""
    now = time.time()
    with _WARM_LOCK:
        latch = dict(_WARM_LATCH)
        paused = sorted((gpu, b["until"]) for gpu, b in _WARM_BREAKER.items()
                        if now < b["until"] and gpu_type in (None, gpu))
    return latch, paused


def _latch_words(latch: dict) -> str:
    return (f"since {_utc(latch.get('at', 0.0))}, until this router restarts: "
            f"{latch.get('why', 'no reason recorded')}")


def _paused_words(paused: list) -> str:
    where = ", ".join(f"on {gpu} until {_utc(until)}" for gpu, until in paused)
    return (f"{where}: {BREAKER_BAD_PROFILES} warm profiles on that GPU type retired their "
            f"containers or failed within {BREAKER_WINDOW_S / 60:g} min")


def warm_profiles_note() -> tuple:
    """What server_status tells a trusted caller about where its NCU profiles run, as (scope,
    words): scope "all" when every trusted profile runs single-use now (the latch, or a router
    without a GPU app build of its own), "some" when some do or may (a breaker open on some GPU
    types, which names them, or a build not yet confirmed), and (None, None) when every one goes
    warm. It never claims single-use for a profile that would go warm: before this
    router's first GPU call confirms its build, the next profile waits for that and goes warm."""
    latch, paused = _warm_profiles_held(None)
    if latch:
        return "all", f"NCU profiles run single-use {_latch_words(latch)}"
    if not gpu_app_state.router_build():
        return "all", ("NCU profiles run single-use: this server has no GPU app build of its own, "
                       "and only that build's cleanup may serve a warm profile")
    notes = []
    if not gpu_app_state.own_build_ready():
        notes.append("NCU profiles run warm once this server has confirmed that the GPU app is "
                     "its own build, which the next GPU call does; a profile it cannot confirm "
                     "runs single-use")
    if paused:
        notes.append(f"NCU profiles run single-use {_paused_words(paused)}; other GPU types "
                     "run warm")
    return ("some", "; ".join(notes)) if notes else (None, None)


def _count_bad_profile(context: str, gpu_type: str) -> None:
    """Count one bad warm profile on ``gpu_type`` (it retired its container, or ended in an
    error without a verdict) toward that type's breaker, and open it at BREAKER_BAD_PROFILES
    within BREAKER_WINDOW_S."""
    now = time.time()
    with _WARM_LOCK:
        breaker = _WARM_BREAKER.setdefault(gpu_type, {"bad_at": [], "until": 0.0})
        recent = [t for t in breaker["bad_at"] if now - t < BREAKER_WINDOW_S] + [now]
        opened = len(recent) >= BREAKER_BAD_PROFILES
        breaker["bad_at"] = [] if opened else recent
        if opened:
            breaker["until"] = now + BREAKER_PAUSE_S
    if opened:
        print(f"[modal_gpu] {context}: {len(recent)} warm profiles on {gpu_type} retired their "
              f"containers or failed within {BREAKER_WINDOW_S / 60:g} min, so every trusted "
              f"profile on {gpu_type} runs single-use until {_utc(now + BREAKER_PAUSE_S)}",
              file=sys.stderr, flush=True)


def _time_left(timeout: "float | None", t0: float, context: str) -> "float | None":
    """What is left of ``timeout`` since ``t0`` (monotonic), or None for none; raises once it is
    spent."""
    if timeout is None:
        return None
    left = float(timeout) - (time.monotonic() - t0)
    if left <= 0:
        raise TimeoutError(f"{context}: exceeded {timeout}s")
    return left
