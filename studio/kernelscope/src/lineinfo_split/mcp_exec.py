"""/api/sassrun execution over the KernelBox MCP boundary: the runner.

``(cubin_bytes, kernel_name, launch, args_spec)`` in, :class:`sasspatch.RunResult` out, run on
an ephemeral Modal GPU worker through the ``run_cubin``/``run_cubin_batch`` MCP tools. Every
buffer is a kernelbox output seeded with exact bytes and read back. There is no local
fallback: MCP failures surface as structured ``REFUSED_RUN`` results.

The code lives in three modules, and this one re-exports every name the other two define, so
``mcp_exec.<name>`` and ``from .mcp_exec import <name>`` work as before:

- mcp_item_build.py: one run item (:func:`build_run_item`), from its seeds, cubin and returns to its
  launch record, and the capability answers it reads;
- mcp_dispatch.py: :func:`run_cubin_batch_mcp` and :func:`run_cubin_mcp`, a dispatch's limits, the
  restage of an evicted cubin and the decoding of results;
- this module: the timeouts, the item and request budgets, and the capability probes with their
  clocks (kbox_caps.py).

Tests patch names here. So the two other modules read each name a test patches, and each name this
module keeps, through their own ``_me()``, which looks this module up when the code runs, and a patch
here reaches the code there. A new test that patches a name here needs the same for each use of that
name, or it should patch the module that reads the name. The imports below that this module's own
code does not use are re-exported too, because callers and tests reach them through it."""
from __future__ import annotations

import contextlib
import json
import os
import time
from typing import Dict, List, Optional, Tuple

from rsi_core import digest as _dg, forksafe, serve_mode as _serve_mode, tensormap, wire as _wire  # noqa: F401
from rsi_core.io import sha256_bytes  # noqa: F401 - re-exported
from rsi_core.mcp import url_pending  # noqa: F401 - re-exported
# phased timing's settings and the capability that runs them: KernelBox's one definition
# (mcp_item_build.py reads it here, since tests/test_no_bypass.py allows the import in this file only)
from kerneltools import phased as phased_timing  # noqa: F401 - re-exported

from . import cubin_cluster, input_transform as xform, kbox_caps, launch_attrs as _launch_attrs  # noqa: F401
from . import gridsym, kbox_client, mcp_result, operation_budget as budget_clock, sasspatch, stages  # noqa: F401
from rsi_core import mcp as _mcp
from . import page_side as _page_side  # noqa: F401 - re-exported
from .abi import ELEM_BYTES, readback_total_bytes  # noqa: F401 - re-exported
from .kbox_client import KboxMcpError
from rsi_core.l2_policy import resolve_l2  # noqa: F401 - re-exported
from .mcp_bench import abba_plan, round_copy, with_item_span  # noqa: F401 - re-exported
from .mcp_result import (_output_params, _worker_seed_disagreement, cubin_sm_arch,  # noqa: F401 - re-exported
                         dispatch_arch_refusal, l2_start_state, place_precheck,
                         result_to_runresult, run_provenance, sanitizer_echo, wait_diagnosis)
from .mcp_seeds import (SeedDigestRefusal, SeedRow, _ARG_NAMES, _ELEM_SPEC, _pattern_expect,  # noqa: F401
                        _recipe_understood, _seed_bytes, compile_seeds, expand_param_bytes,
                        out_slot, output_ptr, quant_spec_refusal)
from .sasspatch import RunResult, _run_refuse  # noqa: F401 - re-exported
from .mcp_item_build import (  # noqa: F401 - re-exported: mcp_exec is the seam callers and tests use
    AUTO_WHOLE_BYTES, BOUNDARY_SUBMISSION_TIMEOUT_S, BOUNDARY_WATCHDOG_CAP_S, EPHEMERAL_ITEM_BYTES,
    EXEC_CLUSTER_CAP, EXEC_SPLIT_CAP, PER_GPU_CAPABILITY, PROBE_CAPABILITY, PreLaunch,
    REFERENCE_COMPARE_CAP, RETURN_BOUNDED_CAP, STEP_PARAMS_CAP, SeedEncoder, UNKNOWN_CAPS, WarmKernel,
    _ASSUMED, _CUBIN_STAGE_MIN_BYTES, _DEFAULT_EVAL_TIMEOUT_S, _DISCOVERED, _HEAD_FULL_MAX_BYTES,
    _HEAD_WIRE_MAX_BYTES, _INLINE_PROMOTE_MAX, _KEY_FORMS, _L2_START_WIRE, _L2_WARM_KERNEL,
    _MAX_ITEM_BYTES, _RETURN_INLINE_MAX, _RunOutputs, _SCALAR_NP, _SEED_STAGE_MIN_BYTES, _STAGE_MIN_BYTES,
    _SpecError, _add_cubin, _add_pre_launch, _add_salvage, _boundary, _buffer_bytes, _cap_missing,
    _check_last_launch, _check_phased, _cluster_dispatch, _exec_split_refusal, _expansion_refusal,
    _expected_of, _hidden_row, _inline_only, _launch_item, _launch_record, _normalized_transform,
    _per_gpu_ask, _phased_spec_answer, _plain_return, _pre_capability, _pre_steps, _probe_failed,
    _promotable, _read_end, _read_whole, _readback_selected, _refuse_for_silicon, _refused,
    _seed_caps, _selects, _span_output, _span_param, _staged_path, _validate_run_request, _warm_l2,
    _wire_params, assuming, auto_whole_reason, build_run_item, caps_cached, cubin_wire, expecting_forms,
    in_l2_start_scope, kernel_param_count, l2_start_record, l2_start_request, l2_start_scope,
    l2_start_wire, l2_warm_kernel, l2_warm_record, offset_maps_refusal, phased_timing_capable,
    seed_preflight, served_phased_spec, stage_inline_cubins,
)
from .mcp_dispatch import (  # noqa: F401 - re-exported: mcp_exec is the seam callers and tests use
    DEFAULT_MAX_BATCH_ITEMS, _Batch, _ITEM_BUILD_TIMEOUT_ENV, _LIMIT_HINT, _RETURN_SIZE_REFUSALS,
    _STALE_CUBIN_RE, _STALE_STAGED_RE, _ask_repeat, _ask_whole_compare, _ask_zlib_first, _bench_samples,
    _dispatch_with_restage, _dispatched, _group_return_refusal, _note_first_container, _ref_rejected,
    _refuse_every_item, _repeat_of, _sibling_refusals, _spec_returns, _stale_cubin_shas,
    _stale_staged_shas, _still_missing, _text_of, _unsent_refusals, _whole_compare_of, collect_submitted,
    decode_results, dispatch_count_refusal, dispatch_inline_bytes, dispatch_item_cap, dispatch_limit_refusal,
    fit_inline_promotions, fold_remote, forget_caps_if_return_refused, heal_staging, item_build_timeout_s,
    prestage_cubins, release_decoded_bytes, restage_message, run_cubin_batch_mcp, run_cubin_mcp,
    spec_inline_bytes, spec_returns, staged_blob_gone,
)


RUNNER_NAME = "kernelbox-mcp"


def run_watchdog_cap_s() -> float:
    """The most seconds a run's or a bench's own ``timeout`` may ask of the selected KernelBox as
    its watchdog: 60, or an operator's raised ceiling in the serve that works for an install's
    owner (sasspatch.run_timeout_max_s) when that KernelBox names a raised one to this serve
    (``capabilities.eval_timeout_max_s``), and then the smaller of the two. A KernelBox that names
    none (another boundary, an older one) or that did not answer keeps 60, and none is asked
    where the serve's own ceiling is 60."""
    raised = sasspatch.run_timeout_max_s()
    if raised <= BOUNDARY_WATCHDOG_CAP_S:
        return BOUNDARY_WATCHDOG_CAP_S
    try:
        told = kbox_client.capabilities().get("eval_timeout_max_s")
    except Exception:
        told = None
    if isinstance(told, (int, float)) and not isinstance(told, bool) and told > BOUNDARY_WATCHDOG_CAP_S:
        return min(raised, float(told))
    return BOUNDARY_WATCHDOG_CAP_S


def run_timeout_kw(timeout_s: float, bench: bool) -> dict:
    """A run's watchdog ask, as build_run_item's keywords: its own timeout, a bench's at least 30 s.
    A raised watchdog cap is named only for an ask above 60 s, so every other item is the one it was.
    Such an ask got past the run's own check (serve/run/prepare.py:launch_timeout), which asked the
    selected KernelBox what it takes, so the cap here is this serve's own ceiling and the KernelBox
    is not asked again: one that takes less by now refuses the item and names its ceiling, where a
    second look here would shorten an accepted timeout without a word."""
    ask = max(timeout_s, 30.0) if bench else timeout_s
    if ask <= BOUNDARY_WATCHDOG_CAP_S:
        return {"eval_timeout_s": ask}
    return {"eval_timeout_s": ask, "watchdog_cap_s": sasspatch.run_timeout_max_s()}


def cap_eval_timeout(eval_timeout_s: float, watchdog_cap_s: float = BOUNDARY_WATCHDOG_CAP_S) -> float:
    """The eval timeout the boundary accepts: the ask clamped to the watchdog cap and the
    submission timeout; inf and NaN get the cap. The watchdog cap is the worker's 60 s for every
    ask but a run's or a bench's own timeout above 60 s, which passes this serve's raised ceiling
    (:func:`run_timeout_kw`)."""
    ask = float(eval_timeout_s)
    cap = watchdog_cap_s
    if BOUNDARY_SUBMISSION_TIMEOUT_S > 0:
        cap = min(cap, BOUNDARY_SUBMISSION_TIMEOUT_S)
    return ask if ask <= cap else cap


def request_budget() -> int:
    """The bytes one dispatch's request may carry, in both modes: 0.8 of KernelBox's POST body
    cap (KBOX_MCP_MAX_REQUEST_MIB, 64 MiB), leaving room for the envelope."""
    try:
        mib = float(os.environ.get("KBOX_MCP_MAX_REQUEST_MIB") or 64.0)
    except ValueError:
        mib = 64.0
    return int(mib * (1 << 20) * 0.8)


def max_item_bytes() -> int:
    """The encoded size one run item may reach: ``_MAX_ITEM_BYTES``, or where nothing is staged
    (kbox_client.inline_only: a private workspace, or a storeless KernelBox) the router's item cap, which
    is also KernelBox's request cap."""
    return EPHEMERAL_ITEM_BYTES if _inline_only() else _MAX_ITEM_BYTES


def available() -> Tuple[bool, Optional[str]]:
    """Config-level availability (no network): the boundary client resolves."""
    return _mcp.configured()


# Seconds between two forced capability probes after a "no", per process and per capability
# family (the salvage keys share one clock), so one "no" cannot hide another's upgrade.
_SALVAGE_REPROBE_S = kbox_caps.REPROBE_COOLDOWN_S

_salvage_reprobed = forksafe.fresh(kbox_caps.ResettableClock())

_capability_reprobed: Dict[str, list] = forksafe.fresh({})


def _asks(clock: list):
    """Ask the server's capabilities once from the cache, then once more with the cache
    forgotten, at most once per _SALVAGE_REPROBE_S on ``clock``."""
    return kbox_caps.asks(
        clock,
        forget_fn=lambda: kbox_client.forget_caps(),
        cooldown_s=_SALVAGE_REPROBE_S,
    )


def _caps_answer() -> Tuple[dict, Optional[str]]:
    """The selected server's capabilities -> ``(caps, None)``, or ``({}, the error's words)``
    when the probe raised."""
    return kbox_caps.caps_answer(caps_fn=lambda: kbox_client.capabilities())


def salvage_supported(cap: str = "run_cubin_salvage") -> Tuple[bool, Optional[str]]:
    """Does the selected server read hung launches' buffers (``run_cubin_salvage``; or after a
    fault, ``run_cubin_salvage_on_error``)? -> ``(yes, why not)``."""
    ok, why = capability_supported(cap)
    if ok or why:
        return ok, why
    return False, f"the KernelBox server does not advertise {cap}: redeploy it"


def capability_supported(cap: str) -> Tuple[bool, Optional[str]]:
    """Does the selected server advertise ``cap``? -> ``(yes, why the probe failed)``.
    A cached "no" is asked again (:func:`_asks`)."""
    return kbox_caps.require_capability(
        cap,
        clock_map=_capability_reprobed,
        salvage_clock=_salvage_reprobed,
        caps_fn=lambda: kbox_client.capabilities(),
        forget_fn=lambda: kbox_client.forget_caps(),
        mcp_error_cls=KboxMcpError,
    )


def step_params_cap(need: int) -> Tuple[int, str]:
    """``(cap, limit words)`` for how many params one launch step may carry through the
    selected server: its ``max_plan_step_params``, else sasspatch.FALLBACK_STEP_PARAMS (64,
    what every server takes). A cached answer below ``need`` is re-asked as in
    :func:`_asks`."""
    fallback = sasspatch.FALLBACK_STEP_PARAMS
    # one clock per endpoint: a run may name its boundary per request
    try:
        url = _mcp.resolve_boundary()[0]
    except Exception:
        url = None
    clock = _capability_reprobed.setdefault(f"{STEP_PARAMS_CAP}@{url}", [float("-inf")])
    caps: dict = {}
    err: Optional[str] = None
    cap: Optional[int] = None
    for _ in _asks(clock):
        caps, err = _caps_answer()
        cap = caps.get(STEP_PARAMS_CAP)
        cap = cap if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1 else None
        if cap is not None and cap >= need:
            break
    if cap is not None:
        return cap, (f"the selected KernelBox server takes at most {cap} per "
                     f"launch step (its capabilities.{STEP_PARAMS_CAP}), so "
                     "this launch cannot be replayed through it")
    if caps:
        return fallback, (f"the selected KernelBox server takes at most {fallback} per launch "
                          f"step: it does not advertise capabilities.{STEP_PARAMS_CAP}, so "
                          "this launch cannot be replayed until that server is redeployed")
    return fallback, (f"the selected KernelBox server's capabilities could not be read "
                      f"({err or 'the boundary did not answer'}), and every server takes "
                      f"{fallback} per launch step; run it again when the boundary answers")


def salvage_on_error_supported() -> Tuple[bool, Optional[str]]:
    """Does the selected server also read the named buffers after a faulted launch?"""
    return salvage_supported("run_cubin_salvage_on_error")


def worker_max_buffers() -> Optional[int]:
    """The most buffers one launch may carry through the worker (kbox_protocol.h MAX_BUFS,
    via kerneltools.launch_limits.WORKER_MAX_BUFFERS); None without kerneltools, and the worker
    refuses at dispatch in its own words."""
    try:
        from kerneltools.launch_limits import WORKER_MAX_BUFFERS
    except ImportError:
        return None
    return int(WORKER_MAX_BUFFERS)


# A capability-based refusal re-asks the boundary only when the cached answer is older than
# this, and at most this often per process.
_CAPS_REASK_AGE_S = 60.0

_CAPS_REASK_AT: List[Optional[float]] = [None]


def _caps_reask_due() -> bool:
    last = _CAPS_REASK_AT[0]
    if last is not None and time.monotonic() - last < _CAPS_REASK_AGE_S:
        return False
    try:
        age = kbox_client._caps_age_s()
    except Exception:           # unknown age: ask
        age = None
    return age is None or age >= _CAPS_REASK_AGE_S


def _dump_items_for_debug(items) -> None:
    """``KBOX_MCP_DUMP_ITEMS_DIR=<dir>``: write each dispatched item as JSON with data fields
    replaced by their sizes, to diagnose a transport refusal. Off by default."""
    d = os.environ.get("KBOX_MCP_DUMP_ITEMS_DIR", "").strip()
    if not d:
        return

    def _shrink(o):
        if isinstance(o, dict):
            return {k: (f"<{len(v)} chars>" if k in ("data_b64", "cubin_b64")
                        and isinstance(v, str) else _shrink(v))
                    for k, v in o.items()}
        if isinstance(o, list):
            return [_shrink(v) for v in o]
        return o
    # a debugging aid: a dump that fails never stops the dispatch
    with contextlib.suppress(Exception):
        os.makedirs(d, exist_ok=True)
        fn = os.path.join(d, f"items-{int(time.time() * 1000)}-{os.getpid()}.json")
        with open(fn, "w") as fh:
            json.dump([_shrink(i) for i in items if i is not None], fh, indent=1)
