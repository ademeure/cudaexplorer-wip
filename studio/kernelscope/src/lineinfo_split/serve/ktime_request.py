"""What a ktime request asks for, checked before anything is read or built (docs/KTIME_PLAN.md).

Pure: each check takes the request body and returns its value, or raises a 400 ``Refusal``. The
order of the checks is the order of the refusals a request with several faults sees, so callers
keep it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from ..ktime import select as _ktime_select
from ..ktime import wire as _wire
from ..ktime.model import (LATENCY_DEFAULT, LOOP_MODES, LOOP_REMOVED, LOOP_REMOVED_CODE,
                           RING_SCOPE_DEFAULT, RING_STORAGE_DEFAULT, SMEM_BASE_MEASURED,
                           KtimeError, loop_removed_text)
from .run import req400
from .validate import bool_arg, Refusal, checked, plan_only_flag, raise_bad_request, same_value

Reply = Tuple[int, dict]

_MAX_SHARDS = 32
_MAX_SETTLE_NS = 20_000_000       # 20 ms of NANOSLEEP chain, ~90 rows
_DEFAULT_TIMEOUT_S = 120.0
_MAX_TIMEOUT_S = 600.0


def _lifetime_settings() -> dict:
    """capture_mode "lifetime" times entry to exit with these fixed settings (a fresh dict each
    time: later phases rewrite ``points``)."""
    return dict(loops="last", points={"kinds": ["entry", "exit"]}, quick=True, max_shards=1,
                homes="register", timebase="on", settle_ns=0, persistent=False, ring_bytes=None,
                ring_storage=RING_STORAGE_DEFAULT, ring_scope=RING_SCOPE_DEFAULT,
                log_overflow="ring", log_k=None, store_width="128", store_cache="normal",
                exit_yield="free-warp")


@dataclass(frozen=True)
class CaptureOptions:
    """The engine knobs of one capture, each validated by the ktime driver."""
    max_registers: object
    register_mode: str
    ur_capture: str
    store_cache: str
    store_width: str
    capture_mode: str
    probe_req: Optional[dict]       # capture_mode "probe": the source-level build's request
    ring_bytes: object
    log_overflow: str
    log_k: Optional[int]            # the firing log's K, None for the budget's
    spill: Optional[bool]           # D19: None leaves it to KTIME_SPILL
    dual_copy: str                  # D18: "off" for a direct capture (serve_dual_copy), else "auto"
    schedule: Optional[str]         # the reported case: None when absent or the default (the driver's DEFAULT)
    readback_bytes: object
    latency: object
    wait_shape: str
    exit_yield: str
    homes: str
    timebase: str
    l2_start: object
    gpu_state: object               # ktime.gpu_state.GpuState
    time: object = None             # serve/ktime_timed.py: None, True or a bench wire dict
    # D4.6: the body named latency (False: the default, which direct capture honours only
    # where ktime.direct.direct_latency says). True for every options object built elsewhere.
    latency_named: bool = True
    ring_storage: str = RING_STORAGE_DEFAULT
    ring_scope: str = RING_SCOPE_DEFAULT


@dataclass(frozen=True)
class RunShape:
    """How the instrumented kernel launches and how many shards it may build."""
    cooperative: bool
    settle_ns: int
    persistent: bool
    loops: str
    max_shards: int
    duration_shard: bool


def _bounded(value, low: int, high: int, words: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise Refusal(req400(words))
    return value


def duration_default(body: dict) -> bool:
    """``duration_shard``'s default: False with ``quick: true``, which asks for one cheap build.

    The control is one more full build (454 s of a 9.6 min quick capture of the Llama megakernel).
    """
    return body.get("quick") is not True


def validate_loops(body: dict):
    """``(mode, refusal)`` for the body's ``loops`` field (D8)."""
    loops = body.get("loops", "last")
    if loops in LOOP_MODES:
        return loops, None
    if loops in LOOP_REMOVED:
        # D8: removed by the owner; a saved choice is the client's to map to 'last'.
        status, payload = req400(loop_removed_text(loops))
        return None, (status, {**payload, "code": LOOP_REMOVED_CODE, "use": "last"})
    return None, req400(
        "'loops' must be 'last' (default: a loop point's home register "
        "keeps its LAST firing, and every loop holding a point records its "
        "start clock and iteration count, so the Warp timeline can show how "
        "long the iterations before the last took), "
        "'immediate' (every firing of a loop point goes to a ring in "
        "the ktime buffer — as many points as the registers, scoreboards "
        "and buffer fit, wait pairs first, points.force first of all; it "
        "costs issue slots inside the loop), 'ring' (early + recent ring; "
        "default shared memory, or global memory via ring_storage='global', "
        "where 'ring_bytes' sizes it; smem plans only on "
        + ", ".join(tuple(SMEM_BASE_MEASURED)) + "), or 'early' (keeps early "
        "batches until full, then overwrites the last slot) — help "
        "{topic: \"keys\", tool: \"ktime\"}")


def selection_400(message: str, **extra) -> Reply:
    """A 400 coded ``ktime_selection``, so a consumer can tell a bad selection from other bad requests."""
    status, payload = req400(message)
    return status, {**payload, "code": "ktime_selection", **extra}


def validate_selection(body: dict):
    """``(selection, refusal)`` for the body's ``points``, ``quick`` and ``warps`` fields.

    The grid bound of ``warps.ctas`` is the engine's to check, under the same code.
    """
    quick = body.get("quick", False)
    if not isinstance(quick, bool):
        return None, selection_400("'quick' must be true or false: it builds ONE "
                                   "shard (entry, exits, the anchors and the "
                                   "highest-ranked waits that fit) instead of "
                                   "N — help {topic: \"keys\", tool: \"ktime\"}")
    try:
        sel = _ktime_select.parse(body.get("points"), quick, body.get("warps"))
    except KtimeError as e:
        return None, selection_400(str(e))
    return sel, None


CHECK_WORDS = ("'check' must be true, \"full\" or false (true: the fast check, every blocker the "
               "rows show in seconds, CPU only; \"full\": also the register wall, ptxas's own "
               "schedule and the planner, which take about a minute on a 17K-row kernel)")


def request_mode(body: dict) -> Tuple[bool, object, dict]:
    """``(plan_only, check, body)``: the reply flags (``check`` False, True for the fast check
    or "full"), and ``smem`` (/api/trace's spelling) as ``shmem``."""
    plan_only = checked(*plan_only_flag(body))
    check = body.get("check", False)
    if check is not False and check is not True and check != "full":
        raise_bad_request(CHECK_WORDS)
    bool_arg(body, "keep_work", "'keep_work' must be true or false")
    # a contradiction refuses rather than one spelling losing
    if "smem" in body:
        if "shmem" in body and not same_value(body["shmem"], body["smem"]):
            raise Refusal(req400("'smem' and 'shmem' both given and differ "
                                  f"({body['smem']!r} vs {body['shmem']!r}) — send one"))
        body = dict(body)
        body["shmem"] = body.pop("smem")
    _page, why = _wire.validate_warps_page(body.get("warps_page"), body.get("warp_format"))
    if why is not None:
        raise Refusal(req400(why))
    return plan_only, check, body


def _engine_refusal(e: KtimeError) -> Refusal:
    """An engine validator's refusal: ``ktime_selection`` with the validator's detail, or the
    validator's own code where it names one (D8's removed loop modes)."""
    if e.code == LOOP_REMOVED_CODE:
        status, payload = req400(str(e))
        return Refusal((status, {**payload, "code": e.code, "detail": e.detail}))
    return Refusal(selection_400(str(e), detail=e.detail))


def lifetime_request(body: dict) -> dict:
    """``capture_mode: "lifetime"`` replaces the planning keys with its fixed settings, and so
    does ``"counters"`` (D22), which keeps the caller's ``points``: they name what it counts.

    A value the caller sent is still validated first, so a bogus one refuses as in every mode.
    """
    mode = body.get("capture_mode")
    if mode not in ("lifetime", "counters"):
        return body
    from ..ktime import driver as _driver
    try:
        rs = _driver.validate_ring_storage(body.get("ring_storage", RING_STORAGE_DEFAULT))
        checks = (("loops", _driver.validate_loops),
                  ("homes", _driver.validate_homes),
                  ("timebase", _driver.validate_timebase),
                  ("ring_storage", lambda v: _driver.validate_ring_storage(v)),
                  ("ring_scope", lambda v: _driver.validate_ring_scope(v)),
                  ("ring_bytes", lambda v: _driver.validate_ring_bytes(v, ring_storage=rs)),
                  ("store_width", _driver.validate_store_width),
                  ("store_cache", _driver.validate_store_cache),
                  ("exit_yield", _driver.validate_exit_yield),
                  ("log_overflow", lambda v: _driver.validate_log_overflow(
                      v, mode, body.get("loops"))),
                  # log_k is direct + loops immediate only
                  ("log_k", lambda v: _driver.validate_log_k(v, mode, body.get("loops"))))
        for key, check in checks:
            if key in body:
                check(body[key])
    except KtimeError as e:
        raise _engine_refusal(e)
    fixed = _lifetime_settings()
    if mode == "counters":
        # D22's default kinds go on the raw points here: the serve parses them into a Selection
        # (every kind when none is named) before the driver's own points_request could see them
        from ..ktime import counters as _counters
        fixed["points"] = _counters.points_request(body.get("points"))
    return dict(body, **fixed)


# D18: the serve builds the single copy, because the dual copy's stage 2 does not yet carry a
# request's marks and sections onto the copy, and its facts are not the listing's.
SERVE_SINGLE_COPY = ("the serve builds the single copy; the dual copy is CLI-only until #1911 "
                     "(its stage 2 must first carry marks and sections onto the copy)")


# The choices that are Detailed's alone, each with the values that leave them unmade. A request that
# makes one of them asks for Detailed, though it names no capture mode.
_DETAILED_CHOICES = {"loops": ("last",), "quick": (False,), "max_shards": (), "ring_bytes": (),
                     "wait_shape": ("auto",), "homes": ("auto",), "dual_copy": ("auto", "off")}


def mode_is_open(body: dict) -> bool:
    """Whether the serve may pick the capture mode: the request names none,
    and makes no choice that only Detailed has."""
    return body.get("capture_mode") is None and all(
        body.get(key) is None or body[key] in unmade for key, unmade in _DETAILED_CHOICES.items())


# The points keys that choose which points a capture times. Marks and sections only say where (a
# mark is timed beside whatever is chosen), so a request with them alone still leaves the choice
# of points open. Anchors name waits to time, which a filter to the mbarrier waits would drop.
_SELECTING = ("kinds", "classes", "opcodes", "opcode_rule", "force", "skip", "sass_blocks",
              "anchors")


def stamps_are_open(body: dict) -> bool:
    """Whether the serve may pick what a capture stamps as well as its mode (the default on a
    kernel with mbarrier waits): the mode is open and the points choose none."""
    points = body.get("points")
    return mode_is_open(body) and (points is None or (
        isinstance(points, dict) and not any(key in points for key in _SELECTING)))


def every_point(body: dict) -> bool:
    """Whether the request names every kind of point (the page's "every point"), the one choice of
    points the mode pick counts for."""
    from ..ktime.model import POINT_KINDS
    points = body.get("points")
    kinds = points.get("kinds") if isinstance(points, dict) else None
    # a malformed list is the selection parser's to refuse in its own words
    return (isinstance(kinds, list) and all(isinstance(k, str) for k in kinds)
            and set(POINT_KINDS) <= set(kinds))


def direct_request(body: dict) -> dict:
    """``capture_mode`` "direct" or "hang" with no ``readback_bytes`` gains the budget such a
    capture runs under by default (``check.direct_budget``: the most one dispatch may bring back), so
    the check, the plan, the build memo's key and the run all read the one number. A value the
    caller sent stays as it is, and is validated as in every mode."""
    from ..ktime import check as _kcheck
    budget = _kcheck.direct_budget(body.get("capture_mode"), body.get("readback_bytes"))
    return body if budget == body.get("readback_bytes") else dict(body, readback_bytes=budget)


def serve_dual_copy(value, capture_mode: str) -> str:
    """The serve's ``dual_copy``: validated as the engine does, "off" for a direct capture (the
    whole engine then plans, sizes and checks the single copy it builds), and "on" refused."""
    from ..ktime import dual as _dual
    value = _dual.validate_dual_copy(value, capture_mode)
    if value == "on":
        raise KtimeError("ktime_selection", f'dual_copy "on": {SERVE_SINGLE_COPY}',
                         {"option": "dual_copy", "value": value})
    return "off" if capture_mode == "direct" else value


def _named_schedule(value, capture_mode: str) -> Optional[str]:
    """The request's ``schedule``, validated as the engine does; None when it is absent,
    null or the default, so only a request that names another value plans one, and None for a
    hang capture, which builds as proven whatever it says (so it shares the plain build's memo
    entry)."""
    from ..ktime import schedule as _schedule
    if value is None:
        return None
    value = _schedule.validate_schedule(value)
    return None if value == _schedule.DEFAULT or capture_mode == "hang" else value


def capture_options(body: dict) -> CaptureOptions:
    """The engine knobs, in the driver's validation order."""
    from ..ktime import driver as _driver
    from ..ktime import gpu_state as _gpu_state
    from ..regsite import spill as _spill
    from ..ktime.lifetime import validate_mode
    from ..ktime.runner import validate_l2_start
    from . import ktime_timed as _timed
    try:
        max_registers = _driver.validate_max_registers(body.get("max_registers"))
        # a hang capture needs four fresh registers: by default it may let occupancy fall
        register_mode = _driver.validate_register_mode(body.get(
            "register_mode", "lower-occupancy" if body.get("capture_mode") == "hang"
            else "same-waves"))
        ur_capture = _driver.validate_ur_capture(body.get("ur_capture", "auto"))
        store_cache = _driver.validate_store_cache(body.get("store_cache", "normal"))
        store_width = _driver.validate_store_width(body.get("store_width", "auto"))
        capture_mode = validate_mode(body.get("capture_mode", "detailed"))
        probe_req = None
        if capture_mode == "probe":
            from . import ktime_probe_op as _probe_op
            probe_req, probe_why = _probe_op.validate(body)
            if probe_why is not None:
                raise Refusal(selection_400(probe_why))
        elif "probe" in body:
            raise Refusal(selection_400("'probe' goes with capture_mode 'probe' (a "
                                        "source-level, perturbed build: help loop)"))
        ring_storage = _driver.validate_ring_storage(
            body.get("ring_storage", RING_STORAGE_DEFAULT),
            None if capture_mode in ("direct", "lifetime", "counters") else body.get("loops", "last"))
        ring_scope = _driver.validate_ring_scope(
            body.get("ring_scope", RING_SCOPE_DEFAULT),
            None if capture_mode in ("direct", "lifetime", "counters") else body.get("loops", "last"))
        opts = CaptureOptions(
            max_registers=max_registers, register_mode=register_mode, ur_capture=ur_capture,
            store_cache=store_cache, store_width=store_width, capture_mode=capture_mode,
            probe_req=probe_req,
            ring_bytes=_driver.validate_ring_bytes(body.get("ring_bytes"), ring_storage=ring_storage),
            log_overflow=_driver.validate_log_overflow(body.get("log_overflow", "ring")),
            # direct + loops immediate only, refused elsewhere by name
            log_k=_driver.validate_log_k(body.get("log_k"),
                                         capture_mode if "log_k" in body else None,
                                         body.get("loops", "last")),
            # D19: direct only, refused elsewhere by name
            spill=_spill.validate(body.get("spill"), capture_mode),
            # D18: the single copy on the serve
            dual_copy=serve_dual_copy(body.get("dual_copy"), capture_mode),
            # only a request that names another value than the default carries it, so a
            # request without it, or with "repair", plans (and memo-keys) as before
            schedule=_named_schedule(body.get("schedule"), capture_mode),
            readback_bytes=_driver.validate_readback_bytes(body.get("readback_bytes")),
            latency=_driver.validate_latency(body.get("latency", LATENCY_DEFAULT)),
            wait_shape=_driver.validate_wait_shape(body.get("wait_shape", "auto")),
            exit_yield=_driver.validate_exit_yield(body.get("exit_yield", "free-warp")),
            homes=_driver.validate_homes(body.get("homes", "auto")),
            timebase=_driver.validate_timebase(body.get("timebase", "on")),
            l2_start=validate_l2_start(body.get("l2_start"), hang=capture_mode == "hang"),
            gpu_state=_gpu_state.from_body(body),
            time=_timed.validate(body.get("time"), capture_mode),
            latency_named="latency" in body,
            ring_storage=ring_storage,
            ring_scope=ring_scope)
        if capture_mode == "hang":
            _gpu_state.hang_refusal(opts.gpu_state)
        elif capture_mode == "probe":
            _gpu_state.probe_refusal(opts.gpu_state)
    except KtimeError as e:
        raise _engine_refusal(e)
    return opts


def run_shape(body: dict, capture_mode: str) -> RunShape:
    """Launch mode, settle chain, loop mode and shard budget of the resolved request."""
    from ..ktime import driver as _driver
    # a cooperative launch applies to the base and every shard; the echo rule refuses a plain one
    cooperative = body.get("cooperative") is not None and bool_arg(
        body, "cooperative", "'cooperative' must be a boolean or absent (a cooperative grid launch, "
        "the mode grid.sync() kernels need; the plan's cooperative key: "
        "plan_generate {name, function, comments: true})")
    persistent = bool_arg(body, "persistent", "'persistent' must be a boolean or absent")
    settle_ns = body.get("settle_ns")
    if settle_ns is None:
        settle_ns = _driver.settle_default(persistent, capture_mode)
    _bounded(settle_ns, 0, _MAX_SETTLE_NS, f"'settle_ns' must be an int 0..{_MAX_SETTLE_NS} "
             "(NANOSLEEP chain before the exit stores, for persistent kernels)")
    loops = checked(*validate_loops(body))
    max_shards = _bounded(body.get("max_shards", 8), 1, _MAX_SHARDS,
                          f"'max_shards' must be an int 1..{_MAX_SHARDS}")
    # the duration shard (the overhead control) is one more full build
    duration_shard = bool_arg(body, "duration_shard", "'duration_shard' must be true (default "
                              "without quick: build the overhead control, one more full build) or "
                              "false (the default with quick: true)", default=duration_default(body))
    return RunShape(cooperative=cooperative, settle_ns=settle_ns, persistent=persistent,
                    loops=loops, max_shards=max_shards, duration_shard=duration_shard)


def dispatch_timeout(body: dict, capture_mode: str) -> float:
    """Seconds for the one dispatch of base and shards; a hang capture's watchdog is short."""
    from ..ktime import hang as _hang
    timeout_s = body.get("timeout", _hang.DEFAULT_TIMEOUT_S
                         if capture_mode == "hang" else _DEFAULT_TIMEOUT_S)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
            or not 1.0 <= float(timeout_s) <= _MAX_TIMEOUT_S:
        raise Refusal(req400(f"'timeout' must be a number 1..{_MAX_TIMEOUT_S:g} "
                              "(seconds for the ONE dispatch of base + shards)"))
    return float(timeout_s)
