"""Dispatching built run items over the KernelBox MCP boundary and reading their results
(mcp_exec.py:run_cubin_batch_mcp and run_cubin_mcp): a batch and its item and request limits, the restage
of a cubin KernelBox evicted, bench round copies, repeat and whole-buffer compare asks, and the decoding of
each result into a RunResult. mcp_exec.py re-exports every name here.

Tests patch names on mcp_exec.py, so the code here reads each name a test patches and each name mcp_exec.py
keeps (its capability probes, request_budget and _dump_items_for_debug) through :func:`_me` when it runs.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import math
import os
import re
import threading
from typing import Dict, List, Optional, Tuple

from rsi_core import mcp as _mcp

from . import (input_transform as xform, kbox_client, mcp_result, operation_budget as budget_clock,
               saved_endpoint, stages)
from .kbox_client import KboxMcpError
from .mcp_bench import abba_plan, round_copy, with_item_span
from .mcp_item_build import (BOUNDARY_WATCHDOG_CAP_S, COMPARE_SUMMARY_CAP, PreLaunch,
                             REFERENCE_COMPARE_CAP,
                             _DEFAULT_EVAL_TIMEOUT_S, _SpecError, _buffer_bytes, _inline_only,
                             _plain_return, _probe_failed, _read_end, _refused, _selects)
from .mcp_result import _output_params, _worker_seed_disagreement, sanitizer_echo, wait_diagnosis
from .mcp_seeds import out_slot
from .sasspatch import RunResult, _run_refuse


def _me():
    """mcp_exec.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import mcp_exec
    return mcp_exec


def fold_remote(execution: Optional[dict], mcp_span) -> None:
    """Fold one dispatch's boundary timings into the stage rollup and derive the host's
    share of the ``mcp`` span. Call it once per dispatch, where the dispatch returns: a second
    fold would double every number. ``handler_duration_s`` (worker plus server glue), else
    ``duration_s``, is subtracted once from the host span; the rest is transport. Neither is
    GPU busy time. Whether the op's first dispatch found a warm container goes to the
    counters, so the stage ledger row keeps it."""
    stages.remote(execution)
    if not isinstance(execution, dict):
        return
    stages.note_container(execution.get("worker_timings"))
    if mcp_span is None:
        return
    # advisory numbers: a malformed envelope never breaks the run
    with contextlib.suppress(Exception):
        duration = execution.get("handler_duration_s")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool):
            duration = execution.get("duration_s")
        remote_s = float(duration) if isinstance(duration, (int, float)) else 0.0
        mcp_ms = int((mcp_span.t1 - mcp_span.t0) * 1000)
        stages.note(mcp_ms=mcp_ms, mcp_transport_ms=max(mcp_ms - int(remote_s * 1000), 0))


def run_cubin_mcp(cubin_bytes: bytes, kernel_name: str, launch: dict,
                  args_spec: List[dict], *,
                  gpu_type: Optional[str] = None,
                  eval_timeout_s: float = _DEFAULT_EVAL_TIMEOUT_S,
                  input_transform: Optional[dict] = None,
                  sanitizer: Optional[dict] = None) -> RunResult:
    """Execute one kernel through the MCP boundary (single dispatch)."""
    results = _me().run_cubin_batch_mcp(
        [(cubin_bytes, kernel_name, launch, args_spec)], gpu_type=gpu_type,
        eval_timeout_s=eval_timeout_s, input_transform=input_transform,
        sanitizer=sanitizer)
    return results[0]


def _bench_samples() -> bool:
    """Does the worker return per-launch samples, which the dither's estimator fences?"""
    from . import bench_dither
    ok, _why = _me().capability_supported(bench_dither.SAMPLES_CAP)
    return ok is True


def _dispatch_with_restage(items, rebuild, gpu_type, canon, progress=None, first=None, followed=True, **wait):
    """One ``run_cubin_batch`` dispatch, retried once when the worker says a staged blob is
    missing (the staging store is an LRU/TTL cache): forget those shas, rebuild the items and
    dispatch again. ``wait``: the caller's ``timeout_s`` / ``timeout_what``. Every timed item is
    phase-dithered on the way out and its time per launch decoded on the way back
    (:mod:`bench_dither`), so the results stay one per item of ``items``. ``first``: what collects
    the ``(results, dither plan)`` of a first dispatch that a submit did not wait for
    (kbox_client.Submitted carries the plan as ``dither``), in its follow job unless ``followed`` is
    False: the worker that sent it collects it then (serve/run_follow.collect_here), and may send a
    second batch to measure the dither's reference, as a run that never split does."""
    from . import bench_dither
    plan = None
    try:
        # whose GPUs a remembered reference stands for: the endpoint and agent (never the token)
        # and the GPU type asked for; the GPU's name is matched per batch. The endpoint by its
        # digest (saved_endpoint.py), so the dither plan, which a follow run's snapshot pickles,
        # names no host (the snapshot leaves out the batch's journal record, which the follow job
        # holds itself, serve/run_follow.py:write_snapshot). No digest (no endpoint key), no memo.
        url, _tok, agent = _mcp.resolve_boundary()
        eid = saved_endpoint.endpoint_id(url)
        scope = [eid, agent, gpu_type] if eid is not None else None
    except Exception:                       # noqa: BLE001 — no memo: the reference rides along
        scope = None

    def _reference_alone(item, raw):
        """The dither alone in a dispatch of its own, when no remembered reference matched; a
        staged dither the server forgot is staged again once, as _go's items are."""
        for again in (False, True):
            budget_clock.left()
            try:
                got = kbox_client.run_cubin_batch(
                    [item], gpu_type=gpu_type, expect_untransformed=canon is not None,
                    posture=_mcp.posture(), **wait)
            except KboxMcpError as e:
                if again or not _me().heal_staging(f"{e} {getattr(e, 'hint', None) or ''}"):
                    raise
            else:
                one = got[0] if got else None
                if again or not (isinstance(one, dict) and not one.get("ok", True)
                                 and _me().heal_staging(one)):
                    return one
            item = dict(item, cubins=[_me().cubin_wire(raw)])

    def _go():
        nonlocal plan
        budget_clock.left()
        fit_inline_promotions(items)
        # every timed item phase-dithered, the reference item last; the caller's items stay
        # undithered, so a rebuild below is dithered again. The raw results come back with the
        # reference's, so a stale staging of the dither heals like any other.
        sent, plan = bench_dither.apply(items, samples=_me()._bench_samples(), wire=_me().cubin_wire,
                                        limit_refusal=_me().dispatch_limit_refusal, memo_scope=scope)
        try:
            return kbox_client.run_cubin_batch(
                sent, gpu_type=gpu_type, expect_untransformed=canon is not None,
                posture=_mcp.posture(), progress=progress, **wait)
        except kbox_client.Submitted as e:
            # what decodes the times its results bring back, from whichever send it was (a retry's too), with
            # the references this process remembers: the follow job's process remembers none
            bench_dither.carry(plan)
            e.sub["dither"] = plan
            raise
    try:
        if first is not None:
            results, plan = first()
        else:
            results = _go()
    except KboxMcpError as e:
        if not _me().heal_staging(f"{e} {getattr(e, 'hint', None) or ''}"):
            raise
    else:
        # every dispatch through here notes its first reply's container, sweeps and programs
        # (which never fold_remote) included; a retry runs on the container this reply warmed
        _note_first_container(results)
        healed = [_me().heal_staging(r) for r in results or ()
                  if isinstance(r, dict) and not r.get("ok", True)]
        if not any(healed):
            # a follow job sends no second batch for the reference (bench_dither.finish)
            return bench_dither.finish(plan, results, reference_dispatch=_reference_alone,
                                       followed=first is not None and followed)
    if first is not None:
        # A follow job holds the batch's snapshot, not its items (_Batch.__getstate__), and a second batch sent from
        # here would wait outside the run's cancel and hand-over, so the run is refused instead of sent again.
        raise KboxMcpError("mcp-tool", "a blob this run staged had expired at KernelBox by the time a GPU took the "
                                       "run, so it ran nothing; nothing was sent again",
                           hint="run it again: a new run stages its blobs afresh")
    bad = rebuild()
    if bad is not None:
        # re-staging failed: refuse rather than dispatch half-built items
        raise KboxMcpError("mcp-tool", "a staged blob was missing on the "
                           "server and re-staging it failed: "
                           f"{bad.reason}", hint=(bad.detail or {}).get("hint"))
    try:
        results = _go()
    except KboxMcpError as e:
        again = _stale_cubin_shas(str(e) + " " + str(getattr(e, "hint", None) or ""))
        if again:
            raise KboxMcpError("mcp-tool", f"{e} — " + _still_missing(again),
                               hint=getattr(e, "hint", None)) from e
        raise
    for r in results or []:
        again = (_stale_cubin_shas(r) if isinstance(r, dict)
                 and not r.get("ok", True) else set())
        err = r.get("error") if again else None
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            # fail closed: a third try would not heal it
            err["message"] += " — " + _still_missing(again)
    return bench_dither.finish(plan, results, reference_dispatch=_reference_alone)


def _note_first_container(results) -> None:
    for r in results or ():
        t = r.get("timings") if isinstance(r, dict) else None
        if isinstance(t, dict) and isinstance(t.get("container"), dict):
            stages.note_container(t)
            return


def heal_staging(failure) -> bool:
    """Forget what a failed dispatch (a result, or an error's words) says went stale: staged
    blobs the worker no longer holds (the staging store is an LRU/TTL cache), or the
    capabilities when the server stopped taking staged-cubin references, so the rebuild goes
    inline (an event-driven heal; kbox_client._CAPS_TTL_S says why polling is not) -> whether
    anything was, so the dispatch is worth sending once more."""
    # A refusal that names KernelBox's mode (kbox_shapes.mode_refusal) is not healed here: it may
    # come after the run already ran (a batch_result), and a rebuild would skip the dispatch's
    # limits, so the call fails with it, and kbox_client.call_throttled has already forgotten the
    # cached answer, so the next call asks afresh.
    stale, caps_wrong = _stale_staged_shas(failure), _ref_rejected(failure)
    if caps_wrong:
        kbox_client.forget_caps()
    for sha in stale:
        kbox_client.forget_staged(sha)
    return bool(stale or caps_wrong)


_STALE_CUBIN_RE = re.compile(
    r"cubins\[\d+\]\S*\s+'?(staging/blob-([0-9a-f]{64})\.bin)'? not found on the task-store volume")


def _text_of(obj) -> str:
    try:
        return obj if isinstance(obj, str) else json.dumps(obj, default=str)
    except Exception:
        return str(obj)


def _stale_cubin_shas(obj) -> set:
    """The shas of staged cubins (not seeds) a worker reported missing."""
    return {m.group(2) for m in _STALE_CUBIN_RE.finditer(_text_of(obj))}


def restage_message(sha256: str, boundary: Optional[str]) -> str:
    """What a staged cubin ref that is gone means, in the words an agent acts on."""
    return (f"the cubin ref {sha256} is no longer staged on {boundary or 'this KernelBox'}: "
            'call get_version {include: ["cubin_ref"]} again (or run {dry_run: "submit", '
            'cubins: "ref"}) to stage it again')


def _still_missing(shas) -> str:
    return (restage_message(sorted(shas)[0], _mcp.current_boundary_name())
            + f" (re-staging once did not hold it; {len(shas)} cubin(s) missing: the staging "
              "store evicts by size and age)")


_STALE_STAGED_RE = re.compile(
    r"(staging/blob-([0-9a-f]{64})\.bin)'? not found on the task-store volume")


def _ref_rejected(obj) -> bool:
    """Does a refusal say the server cannot take a staged-cubin reference at all (schema or
    item-validator words, together with "cubins")?"""
    text = _text_of(obj)
    return "cubins" in text and (
        "Input should be a valid string" in text
        or "must be str (base64)" in text)


def prestage_cubins(cubins: list, *, thread_name: str = "cubin-prestage"):
    """Stage freshly built cubins in a daemon thread at artifact persist, so the run's
    cubin_wire memo-hits instead of paying ~1-2 s of first-touch staging. Best effort;
    returns the thread, which in a private workspace stages nothing (cubins ride inline)."""
    blobs = [b for b in (cubins or []) if isinstance(b, (bytes, bytearray))]
    # the persist itself never asks the server its mode (a build must not wait on a best-effort hint);
    # the background staging below still warms the capabilities as it did before the storeless mode
    if kbox_client.inline_only(ask=False):
        blobs = []
    # pin the boundary, as kbox_client.stage_blob_behind does: the op worker re-selects one per op,
    # and staging that outlives this op must not land on the next op's server
    pinned = _mcp.selected_boundary() or _mcp.UNNAMED

    def _go():
        # best effort: a run stages whatever this did not
        if not blobs:
            return
        with contextlib.suppress(Exception), _mcp.using(pinned):
            caps = _me()._seed_caps()
            for b in blobs:
                _me().cubin_wire(bytes(b), caps=caps)
    # in a copy of the caller's context: KernelBox keeps each client's staged blobs apart, so the
    # uploads go as the client whose runs will name them
    t = threading.Thread(target=contextvars.copy_context().run, args=(_go,), daemon=True,
                         name=thread_name)
    t.start()
    return t


def _stale_staged_shas(obj) -> set:
    """The sha256s of staged seed/expected files a worker reported missing."""
    return {m.group(2) for m in _STALE_STAGED_RE.finditer(_text_of(obj))}


def staged_blob_gone(failure) -> bool:
    """Does a failed dispatch (a result, or an error's words) say KernelBox could not read a file it
    was sent by reference? A caller that has already sent it again says so in its own words."""
    return bool(_stale_staged_shas(failure))


_ITEM_BUILD_TIMEOUT_ENV = "KSCOPE_ITEM_BUILD_TIMEOUT_S"


def item_build_timeout_s() -> float:
    """Seconds one batch may spend building its items: 120, ``KSCOPE_ITEM_BUILD_TIMEOUT_S``
    overrides (a bad value keeps the default)."""
    try:
        v = float(os.environ.get(_ITEM_BUILD_TIMEOUT_ENV, "120"))
    except ValueError:
        return 120.0
    return v if math.isfinite(v) and v > 0 else 120.0


def _sibling_refusals(prebuilt: List[Optional[RunResult]], ctxs: list) -> List[RunResult]:
    """The batch's results when some item could not be built: its own refusal, and for every
    other item an abort carrying that error (a caller reading only the first result must
    still see the cause)."""
    bi = next(i for i, r in enumerate(prebuilt) if r is not None)
    bad = prebuilt[bi]
    bdet = dict(bad.detail or {})
    sib = {"index": bi, "kernel": ctxs[bi][0], "reason": bad.reason,
           "code": bad.code, "detail": bdet}
    out = []
    for r, (kernel_name, _args, _ctx) in zip(prebuilt, ctxs):
        if r is not None:
            out.append(r)
            continue
        extra = {k: bdet[k] for k in ("stage", "hint") if bdet.get(k)}
        out.append(_run_refuse(
            kernel_name,
            f"aborted: sibling run {bi} ({ctxs[bi][0]}) in this batch failed "
            f"request validation, so nothing was executed. Its error: {bad.reason}", sibling=sib, **extra))
    return out


# the item cap when the server does not advertise max_run_cubin_items
DEFAULT_MAX_BATCH_ITEMS = 64


def dispatch_item_cap() -> int:
    """The server's item cap per dispatch (cached capabilities), else 64."""
    cap = _me()._caps_answer()[0].get("max_run_cubin_items")
    return cap if isinstance(cap, int) and not isinstance(cap, bool) \
        and cap >= 1 else DEFAULT_MAX_BATCH_ITEMS


def dispatch_inline_bytes(items) -> int:
    """The raw bytes a dispatch's items bring back inline (head, volume and none returns
    do not count)."""
    total = 0
    for it in items:
        for o in (it or {}).get("outputs") or ():
            ret = o.get("return") if isinstance(o, dict) else None
            if isinstance(ret, dict) and ret.get("mode", "inline") == "inline":
                mb = ret.get("max_bytes")
                if isinstance(mb, int) and not isinstance(mb, bool) and mb > 0:
                    total += mb
    return total


def _group_return_refusal(enc, g: str, rb_end: int) -> Optional[str]:
    """The actual packed return's capability/staging guards, shared with the dry preview."""
    budget = _me().readback_total_bytes()
    if rb_end <= budget:
        return None
    over = (f"pack group {g!r}: the readback needs the group's first {rb_end} bytes (the "
            "farthest captured member ends there), over the ")
    if _inline_only():
        return (over + f"{budget}-byte result-leg budget (KSCOPE_READBACK_TOTAL_BYTES), "
                    "and this KernelBox returns nothing through a volume — lower "
                    "read_back on the high-offset members")
    if not enc.return_volume:
        return (over + f"{budget}-byte result-leg budget (KSCOPE_READBACK_TOTAL_BYTES), and "
                    "this worker cannot stage volume returns (capability "
                    "run_cubin_return_volume) — lower read_back on the high-offset members")
    if rb_end > _me()._HEAD_FULL_MAX_BYTES:
        return (over + f"{_me()._HEAD_FULL_MAX_BYTES}-byte volume-staging cap "
                    "(KSCOPE_HEAD_FULL_MAX_BYTES) — lower read_back on the high-offset members")
    return None


def _spec_returns(args_spec, readback_storage: str, stage_rest: bool = True):
    """``({param: return block}, {pack group: return block}, encoder, selected_only)``: the
    blocks :func:`build_run_item` picks for ``args_spec``'s buffers (under its ``stage_rest``),
    without building it."""
    try:
        enc = _me().SeedEncoder("spec_inline_bytes")
    except Exception as e:
        # no capability answer: count every return inline (the most), which are not the
        # worker's forms, so a build that counts with them is not kept (_probe_failed)
        _probe_failed(e)
        enc = _me().SeedEncoder("spec_inline_bytes", caps={"patterns": frozenset(), "file": False})
    # the build refuses selected-only readback without a bounded-return worker: count it whole
    selected_only = enc.return_bounded and _selects(readback_storage, _buffer_bytes(args_spec))
    plain, group_end = {}, {}
    for pi, a in enumerate(args_spec):
        if not isinstance(a, dict) or a.get("kind") != "buffer":
            continue
        pk = a.get("pack")
        if isinstance(pk, dict):
            group_end[pk["group"]] = max(group_end.get(pk["group"], 0), _read_end(a))
        else:
            plain[pi] = _plain_return(enc, a, selected_only, stage_rest)
    budget = _me().readback_total_bytes()
    # as build_run_item: a group past the budget rides the volume, which a private workspace never
    # uses (its build refuses such a group instead); the encoder's reading of the mode, which its
    # forms name
    volume_ok = not enc.inline_only
    groups = {g: ({"mode": "volume", "max_bytes": end} if end > budget and volume_ok
                  else enc.return_block(end, selected_only=selected_only))
              for g, end in group_end.items()}
    return plain, groups, enc, selected_only


def spec_returns(args_spec, *, readback_storage: str = "full", stage_rest: bool = True) -> dict:
    """``{param: return block}``: the ``outputs[].return`` :func:`build_run_item` gives each
    buffer of ``args_spec`` under ``readback_storage`` and ``stage_rest``, a pack member its
    group's one block. The readback preview reads from it what each buffer's .h5 will hold
    (serve/run/readback.py:saves_of)."""
    plain, groups, _enc, _sel = _spec_returns(args_spec, readback_storage, stage_rest)
    out = dict(plain)
    for pi, a in enumerate(args_spec):
        if isinstance(a, dict) and a.get("kind") == "buffer" and isinstance(a.get("pack"), dict):
            out[pi] = groups[a["pack"]["group"]]
    return out


def spec_inline_bytes(args_spec, *, readback_storage: str = "full",
                      pre_launch: Optional[PreLaunch] = None) -> int:
    """The inline readback bytes one item built from ``args_spec`` would ask for, counted as
    :func:`dispatch_limit_refusal` counts a built item, without building it (the return
    blocks :func:`build_run_item` picks, one per pack group, and the pre-launch record)."""
    plain, groups, enc, selected_only = _spec_returns(args_spec, readback_storage)
    blocks = list(plain.values()) + list(groups.values())
    if pre_launch is not None:
        w = 4 * int(pre_launch.record_words)
        blocks.append(enc.return_block(w, full_bytes=w, selected_only=selected_only))
    return dispatch_inline_bytes([{"outputs": [{"return": b} for b in blocks]}])


_LIMIT_HINT = ("split the runs over several dispatches (each at most the item "
               "cap, each within the readback budget), or lower read_back")


def dispatch_count_refusal(n: int) -> Optional[str]:
    """Why ``n`` runs cannot go out in one dispatch, or None."""
    cap = _me().dispatch_item_cap()
    if n > cap:
        return (f"{n} runs in one run_cubin_batch dispatch; the server takes "
                f"at most {cap} items per call")
    return None


def _ask_zlib_first(items, ctxs, which: dict) -> None:
    """Give the volume returns of ``which`` (``{item index: params}``) ``inline_up_to`` whatever their
    size, so the worker deflates them and sends them inline when the zlib fits, writing the volume
    only past that. For a buffer that is mostly unwritten zeros this replaces a blob write and a
    fetch_blob with a cheap deflate: an unused 16 MiB SASS trace buffer deflates to 16 KB in 27 ms
    (the host), where the volume path cost 1.1-2.2 s of task-store commit on B300 plus a
    fetch of 0.8 s for 2 MB and 2.7 s for 67 MB (docs/SASS_TRACE.md §2). The worker tries at most
    16 MiB an item (its _INLINE_COMPRESS_TRY_BYTES), so a larger buffer keeps the volume, and
    :func:`fit_inline_promotions` still drops a promotion the inline budget has no room for."""
    for idx, params in which.items():
        if not 0 <= idx < len(items) or items[idx] is None:
            continue
        outs = items[idx].get("outputs") or []
        for oi, pis in mcp_result._output_params(ctxs[idx][2]).items():
            ret = outs[oi].get("return") if 0 <= oi < len(outs) else None
            if set(pis) & set(params) and isinstance(ret, dict) and ret.get("mode") == "volume":
                ret["inline_up_to"] = _me()._RETURN_INLINE_MAX


def fit_inline_promotions(items) -> None:
    """Keep ``inline_up_to`` on a dispatch's volume returns only while its inline readback
    budget (KSCOPE_READBACK_TOTAL_BYTES) has room for each, first come first served: the worker
    may send up to that many bytes inline for each one, which :func:`dispatch_inline_bytes`
    counts as volume. A return that does not fit is a plain volume return, as before."""
    room = _me().readback_total_bytes() - dispatch_inline_bytes(items)
    for it in items:
        for o in (it or {}).get("outputs") or ():
            ret = o.get("return") if isinstance(o, dict) else None
            if not (isinstance(ret, dict) and ret.get("mode") == "volume"
                    and "inline_up_to" in ret):
                continue
            iu = ret["inline_up_to"]
            if isinstance(iu, int) and not isinstance(iu, bool) and 0 < iu <= room:
                room -= iu
            else:
                del ret["inline_up_to"]


def dispatch_limit_refusal(items) -> Optional[str]:
    """Why a built dispatch cannot go out, or None: more items than the server's cap, or more
    inline readback than KSCOPE_READBACK_TOTAL_BYTES over all items, or in a private workspace more
    encoded request than :func:`request_budget`."""
    n = sum(1 for it in items if it is not None)
    over = dispatch_count_refusal(n)
    if over is not None:
        return over
    inline = dispatch_inline_bytes(items)
    budget = _me().readback_total_bytes()
    if inline > budget:
        return (f"the dispatch asks for {inline} bytes of inline readback over "
                f"{n} runs; one call brings back at most {budget} (KSCOPE_READBACK_TOTAL_BYTES)")
    if _inline_only():
        # inline items can be large here, and a request past KernelBox's body cap gets a 413
        sent, cap = sum(len(json.dumps(it, separators=(",", ":")))
                        for it in items if it is not None), _me().request_budget()
        if sent > cap:
            return (f"the dispatch's {n} runs encode to {sent:,} bytes, over the {cap:,}-byte "
                    "request budget (KBOX_MCP_MAX_REQUEST_MIB); nothing is staged on this "
                    "KernelBox, so every seed and cubin rides inline")
    return None


def run_cubin_batch_mcp(runs, *, gpu_type: Optional[str] = None,
                        eval_timeout_s: float = _DEFAULT_EVAL_TIMEOUT_S,
                        watchdog_cap_s: float = BOUNDARY_WATCHDOG_CAP_S,
                        benchmark: Optional[dict] = None,
                        input_transform: Optional[dict] = None,
                        expected: Optional[dict] = None,
                        sanitizer: Optional[dict] = None,
                        readback_storage: str = "full",
                        stage_rest: bool = True,
                        progress=None,
                        share_identical_cubins: bool = False,
                        salvage=None,
                        discard_returns=None,
                        raw_params=None,
                        zlib_first=None,
                        call_timeout_s: Optional[float] = None,
                        timeout_what: Optional[str] = None,
                        pre_launch: Optional[PreLaunch] = None,
                        pre_launch_runs=None,
                        bench_rounds: Optional[int] = None,
                        per_run: Optional[dict] = None,
                        whole_compare: Optional[dict | list] = None) -> List[RunResult]:
    """Execute N ``(cubin_bytes, kernel_name, launch, args_spec)`` runs in one MCP dispatch
    (one worker, one GPU, so a compare's sides never mix hardware). Per-run results in order;
    every failure is a structured RunResult, never an exception.

    ``expected`` and ``input_transform`` are per dispatch, so a compare's two sides are
    judged against the same expected and see the same transformed inputs. ``progress``
    receives every boundary-side state as seen. ``salvage`` marks every item, or per run as
    a list. ``discard_returns`` (run indices) are runs whose outputs nobody reads: their
    volume returns are deleted instead of paged home. ``raw_params`` (``{run index:
    params}``): outputs that carry their read-back bytes (``raw``) instead of a ``values``
    list. ``zlib_first`` (``{run index: params}``): outputs that are mostly unwritten zeros,
    such as a SASS trace's rings, whose volume return asks the worker to try zlib first
    (:func:`_ask_zlib_first`). ``call_timeout_s`` / ``timeout_what``
    replace the client's wait. ``pre_launch`` runs before the kernels of
    ``pre_launch_runs``; every item carries its record output to keep one worker session.
    ``stage_rest`` False stages no rest of any buffer (:func:`build_run_item`'s).

    ``bench_rounds`` (two or more runs and a benchmark): time that many ABBA rounds of the
    first two here (:func:`abba_plan`); the result then has ``2 * bench_rounds - 2`` more
    entries, the copies after every run. Copies that would break the server's limits are left out, each answered
    by a ``bench-rounds`` refusal.

    ``per_run`` (``{run index: {"benchmark": {...}, "per_gpu": copy plan,
    "share_identical_cubins": bool, "require_session_scrub": bool, "own_session": bool,
    "require_own_session": bool, "repeat": {"runs", "params"}}}``, any of them):
    a ``benchmark`` is that run's alone (ktime's timed base launch), its stats coming back as
    every run's do, in ``mcp_result["benchmark"]``, with no ABBA rounds beside it; ``None``
    times nothing. A ``per_gpu`` copy plan brings every GPU's copy of each buffer home too, in
    ``RunResult.per_gpu`` (:func:`build_run_item`'s ``per_gpu``). ``share_identical_cubins``
    lets that run reuse the modules an earlier run of the batch loaded from the same bytes.
    ``require_session_scrub`` refuses that run's result when it ran in a grouped session the
    KernelBox did not clear between items (its ``group.scrub``), as one too old to do so would.
    ``own_session`` true asks the KernelBox to run that run outside any grouped session, false
    vouches that a compare may share one, and
    ``require_own_session`` refuses its result when it says it ran in a grouped one.
    ``repeat`` runs that run ``runs`` times from the same start state and judges ``params`` (args
    positions) byte for byte against its first run, leaving out a pack group that holds one of
    ``skip``: the determinism check (:func:`_ask_repeat`); ``RunResult.repeat`` holds the answer.

    ``whole_compare`` (one spec or a list, each ``{"reference": run index,
    "run": run index, "params": {param:
    (reference's param, atol, rtol, elem)}}``): KernelBox compares every element of each named buffer
    of ``run`` with the reference run's, on the GPU and whatever either reads back (its
    ``outputs[].reference``), and ``RunResult.whole_compare`` of ``run`` holds each verdict, or
    why there is none. :func:`_ask_whole_compare` says what it asks."""
    pre_runs = frozenset(pre_launch_runs or ())
    if pre_runs and pre_launch is None:
        raise ValueError("pre_launch_runs names runs but no pre_launch was given")
    if per_run is not None:
        for i, kw in per_run.items():
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(runs) \
                    or not isinstance(kw, dict) \
                    or set(kw) - {"benchmark", "per_gpu", "share_identical_cubins",
                                  "require_session_scrub", "own_session", "require_own_session",
                                  "repeat"}:
                raise ValueError(f"per_run[{i!r}] must name a run (0..{len(runs) - 1}) and "
                                 "give only its benchmark, per_gpu copy plan, "
                                 "share_identical_cubins, require_session_scrub, own_session, "
                                 "require_own_session or repeat")
            if bench_rounds is not None and kw.get("benchmark") is not None:
                raise ValueError("per_run benchmarks take no bench_rounds")
    if isinstance(salvage, list) and len(salvage) != len(runs):
        raise ValueError(f"salvage is a list of {len(salvage)} entries for "
                         f"{len(runs)} runs: give one per run (None for none)")
    if bench_rounds is not None and (
            isinstance(bench_rounds, bool) or not isinstance(bench_rounds, int)
            or bench_rounds < 1):
        raise ValueError("bench_rounds must be an int >= 1")
    # the ABBA round copies of the first two runs, after every run (a compare's further input
    # sets ride along untimed: serve/run/input_checks.py)
    run_bench, copies = (abba_plan(benchmark, bench_rounds)
                         if bench_rounds and bench_rounds >= 2 and benchmark is not None
                         and len(runs) >= 2 and pre_launch is None else (benchmark, []))
    try:
        canon = (xform.normalize(input_transform, label="input_transform")
                 if input_transform is not None else None)
    except xform.TransformRefusal as e:
        # a bad spec refuses every side and nothing is dispatched
        return _refuse_every_item(runs, copies, str(e), stage=e.stage, hint=e.hint)
    over = dispatch_count_refusal(len(runs))
    if over is not None:
        # the count alone decides it, before anything is built or staged
        return _refuse_every_item(runs, copies, over, stage="spec", hint=_LIMIT_HINT)
    batch = _Batch(runs, copies, run_bench, salvage=salvage, pre_launch=pre_launch,
                   pre_launch_runs=pre_runs,
                   options=dict(eval_timeout_s=eval_timeout_s, watchdog_cap_s=watchdog_cap_s,
                                input_transform=canon,
                                expected=expected, sanitizer=sanitizer,
                                readback_storage=readback_storage, stage_rest=stage_rest,
                                share_identical_cubins=share_identical_cubins),
                   per_run=per_run, whole_compare=whole_compare, zlib_first=zlib_first)
    with stages.span(stages.ITEM):
        batch.build()
    if any(r is not None for r in batch.prebuilt):
        return _sibling_refusals(batch.prebuilt, batch.ctxs)
    if copies:
        batch.drop_copies_past_limits(benchmark)
    why = _me().dispatch_limit_refusal(batch.items)
    if why is not None:
        # the boundary's per-call limits, before the round trip
        return [_run_refuse(kernel_name, why, backend="kernelbox-mcp",
                            stage="spec", hint=_LIMIT_HINT)
                for (kernel_name, _args, _ctx) in batch.ctxs] + batch.copies_left_out()
    stages.note(dispatch_items=len(batch.items))
    _me()._dump_items_for_debug(batch.items)
    # the seeds were quantized above, so the worker is asked for nothing and must say so
    wait = {k: v for k, v in (("timeout_s", call_timeout_s), ("timeout_what", timeout_what))
            if v is not None}
    sent = {"gpu_type": gpu_type, "canon": canon, "wait": wait,
            "discard_returns": frozenset(discard_returns or ()), "raw_params": raw_params}
    try:
        return _dispatched(batch, sent, progress)
    except kbox_client.Submitted as e:
        # what reading its results takes once a follow job has them (collect_submitted)
        e.sub["mcp"] = dict(sent, batch=batch)
        raise


def collect_submitted(sub: dict, collect, *, followed: bool = True) -> List[RunResult]:
    """The RunResults of a batch a submit did not wait for (kbox_client.Submitted's ``sub``), from
    the per-item results ``collect()`` returns (kbox_client.follow_submitted): read as
    :func:`run_cubin_batch_mcp` would have read them, its failure a refusal of every run. A staging
    that expired during the wait is a refusal too, never a second dispatch (:func:`_dispatch_with_restage`).
    ``followed``: a follow job collects it, rather than the worker that sent it."""
    m = sub["mcp"]
    return _dispatched(m["batch"], m, None, first=lambda: (collect(), sub["dither"]), followed=followed)


def _dispatched(batch, sent: dict, progress, first=None, followed: bool = True) -> List[RunResult]:
    """Dispatch ``batch``'s items and decode what comes back -> one RunResult per run, then its
    round copies' (``first`` and ``followed``: :func:`_dispatch_with_restage`'s)."""
    gpu_type, raw_params = sent["gpu_type"], sent["raw_params"]
    # only a collect names first and followed, so a dispatch reaches the dispatch seam as it always did
    wait = dict(sent["wait"], first=first, followed=followed) if first is not None else sent["wait"]
    with stages.span(stages.MCP) as mcp_span:
        try:
            results = _me()._dispatch_with_restage(batch.items, batch.build, gpu_type,
                                             sent["canon"], progress, **wait)
        except KboxMcpError as e:
            forget_caps_if_return_refused(str(e))
            return (_unsent_refusals(e, batch.ctxs, mcp_span, gpu_type)
                    + batch.copies_left_out())
    runs = batch.runs
    dropped: list = []          # (volume path, bytes) nobody will read
    with stages.span(stages.DECODE):
        out = _me().decode_results(results, batch.ctxs, sent["discard_returns"], dropped,
                             raw_params)
    if dropped:
        stages.note(returns_dropped=len(dropped),
                    returns_dropped_bytes=sum(n for _p, n in dropped))
        kbox_client.drop_returns_behind(dropped)
    # One dispatch is one worker: fold the envelope once, with the timings of the caller's
    # last run (a round copy is not a run the caller asked for).
    if results:
        _me().fold_remote(_me().run_provenance(results[min(len(runs), len(results)) - 1]), mcp_span)
    return out + batch.copies_left_out()


def _ask_whole_compare(items: list, ctxs: list, wc: dict) -> None:
    """Ask KernelBox to judge every element of ``wc["run"]``'s named buffers against the
    reference run's (``outputs[].reference``), and note in that run's ctx what was asked and,
    per buffer it could not ask for, why: decode_results turns both into
    ``RunResult.whole_compare``."""
    ref_i, run_i = wc["reference"], wc["run"]
    ctx0, ctx1 = ctxs[ref_i], ctxs[run_i]
    asked, expected, why_not, rows_not = {}, {}, {}, {}
    ok, probe_why = _me().capability_supported(REFERENCE_COMPARE_CAP)
    # each row's argmax too, where KernelBox takes argmax_row (an older one refuses the key)
    rows_ok, rows_why = (_me().capability_supported(COMPARE_SUMMARY_CAP)
                         if any(t[4] for t in wc["params"].values()) else (False, None))
    for pi, (pi0, atol, rtol, elem, argmax_row) in sorted(wc["params"].items()):
        oi1, oi0 = ctx1["out_index"].get(pi), ctx0["out_index"].get(pi0)
        if not ok:
            why_not[pi] = probe_why or ("this KernelBox cannot compare whole buffers on the "
                                        "GPU (redeploy it)")
        elif oi1 is None or oi0 is None:
            why_not[pi] = "the reference side has no buffer at its place"
        elif not isinstance(oi1, int) or not isinstance(oi0, int):
            # one output holds the whole pack group, and KernelBox compares whole outputs
            why_not[pi] = "it is packed with other buffers, so only its read-back part is compared"
        elif items[run_i]["outputs"][oi1].get("role") != "probe":
            # the declared element: bf16 travels as int16, unsigned as signed
            output = items[run_i]["outputs"][oi1]
            output["reference"] = {
                "item": ref_i, "output": oi0, "atol": float(atol), "rtol": float(rtol),
                "elem": elem, **({"argmax_row": int(argmax_row)}
                                 if argmax_row and rows_ok else {})}
            asked[pi] = oi1
            # A summary run may bring back no values at all. Keep an independent
            # record of the requested comparison, including the buffer's length.
            count = output.get("spec", "").partition(";n=")[2]
            expected[pi] = {"item": ref_i, "output": oi0, "atol": float(atol), "rtol": float(rtol),
                            "elem": elem, "numel": int(count) if count.isdecimal() else None,
                            "dtype_class": "int" if elem.startswith(("i", "u")) else "float"}
            if argmax_row and not rows_ok:
                # the row's argmax_match says why no row's argmax was compared
                rows_not[pi] = {"row": int(argmax_row), "error": rows_why or (
                    "this KernelBox cannot compare each row's argmax (redeploy it)")}
    ctx1["whole_compare"] = {"asked": asked, "expected": expected, "why_not": why_not,
                             **({"rows_not": rows_not} if rows_not else {})}


def _ask_repeat(item: dict, ctx: dict, kernel_name: str, repeat: dict) -> None:
    """Ask KernelBox to run ``item`` ``repeat["runs"]`` times from the same start state (its
    ``repeat``: every output back to its seeded bytes before each run) and count, per judged
    output, the 32-bit words (bytes for a size not a multiple of 4) of each later run that
    differ from the first: the determinism check. ``repeat["params"]`` are the args positions
    judged and ``repeat["skip"]`` the ones that must not be (an output the run does not judge,
    which may change every run). A pack group is one output, so it is judged whole, and only
    when it holds no ``skip`` member; a probe never is (it changes every launch). The ask is
    noted in ``ctx`` so :func:`_repeat_of` refuses a result that does not answer it."""
    asked, skip = set(repeat["params"]), set(repeat.get("skip") or ())
    members: Dict[int, list] = {}
    for pi, oi in ctx["out_index"].items():
        members.setdefault(out_slot(oi)[0], []).append(pi)
    outs_of: Dict[int, list] = {}
    skipped: list = []
    for bi, pis in sorted(members.items()):
        judged = sorted(pi for pi in pis if pi in asked)
        if not judged or item["outputs"][bi].get("role") == "probe":
            continue
        if skip.intersection(pis):
            skipped += judged
            continue
        outs_of[bi] = judged
    if not outs_of:
        raise _refused(kernel_name, "repeat has no buffer to judge: every buffer this run "
                       "would compare is a probe, not sent, or packed with a buffer it does not "
                       "judge", stage="repeat",
                       hint="leave repeat out, or give the plan an output buffer of its own")
    item["repeat"] = {"runs": int(repeat["runs"]), "outputs": sorted(outs_of)}
    ctx["repeat"] = {"runs": int(repeat["runs"]), "outputs": outs_of, "skipped": skipped}


def _repeat_of(res, ctx) -> Tuple[Optional[dict], Optional[str]]:
    """``(RunResult.repeat, None)`` from a result whose item asked for a repeat, ``(None, why)``
    when the result does not answer it or contradicts itself (a KernelBox that ignored the key
    must not read as deterministic), ``(None, None)`` when nothing was asked. The block is
    ``{runs, stable, first_unstable_run, params: {param: {unstable_runs, unstable_words,
    packed}}, globals: {name: {unstable_runs, unstable_words}}, skipped: [param]}``: words are
    summed over every later run, and ``globals`` are the module globals the item reads that
    moved (KernelBox judges those too)."""
    asked = (ctx or {}).get("repeat")
    if not asked:
        return None, None
    rep = res.get("repeat") if isinstance(res, dict) else None
    why = "the KernelBox did not answer the repeat it was asked for (an older worker?)"
    if not isinstance(rep, dict) or not isinstance(rep.get("stable"), bool):
        return None, why
    runs_u, words_u = rep.get("unstable_runs"), rep.get("unstable_words")
    if not isinstance(runs_u, dict) or not isinstance(words_u, dict) \
            or rep.get("runs") != asked["runs"]:
        return None, why

    judged = rep.get("judged")
    if "judged" in rep and (not isinstance(judged, list) or not all(type(i) is int for i in judged)
                            or sorted(judged) != sorted(asked["outputs"])):
        return None, "the KernelBox repeat judged different outputs than requested"
    keys = {str(i) for i in asked["outputs"]}
    if set(runs_u) != keys or set(words_u) != keys:
        return None, "the KernelBox repeat counts do not cover the requested outputs"
    later = asked["runs"] - 1

    def counts(n_runs, n_words) -> bool:
        # at most every later run differed, and each one that did changed at least one word
        return all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                   for v in (n_runs, n_words)) and n_runs <= later and n_words >= n_runs \
            and (n_runs == 0) == (n_words == 0)
    params = {}
    for bi, pis in asked["outputs"].items():
        n_runs, n_words = runs_u.get(str(bi)), words_u.get(str(bi))
        if not counts(n_runs, n_words):
            return None, f"the KernelBox's repeat answer for output {bi} does not add up " \
                         f"({n_runs!r} runs, {n_words!r} words differ)"
        for pi in pis:
            params[pi] = {"unstable_runs": n_runs, "unstable_words": n_words,
                          "packed": len(pis) > 1 or not isinstance(ctx["out_index"].get(pi), int)}
    moved_globals = {}
    if not isinstance(rep.get("globals", {}), dict):
        return None, "the KernelBox's repeat answer has a globals block that is not an object"
    for name, g in (rep.get("globals") or {}).items():
        g = g if isinstance(g, dict) else {}
        if not counts(g.get("unstable_runs"), g.get("unstable_words")):
            return None, f"the KernelBox's repeat answer for module global {name!r} does not add up"
        if g["unstable_runs"]:
            moved_globals[str(name)] = {"unstable_runs": g["unstable_runs"],
                                        "unstable_words": g["unstable_words"]}
    moved = any(v["unstable_runs"] for v in params.values()) or bool(moved_globals)
    first = rep.get("first_unstable_run")
    if rep["stable"] == moved or (first is None) == moved or not (
            first is None or (isinstance(first, int) and not isinstance(first, bool)
                              and 1 <= first <= later)):
        return None, ("the KernelBox's repeat answer contradicts itself: stable is "
                      f"{rep['stable']}, the first run that differed is {first!r}, and "
                      f"{'some' if moved else 'no'} judged bytes moved")
    return {"runs": asked["runs"], "stable": not moved,
            "first_unstable_run": rep.get("first_unstable_run"), "params": params,
            "globals": moved_globals, "skipped": list(asked.get("skipped") or ())}, None


def _whole_mismatch(answer: dict, expected: Optional[dict]) -> Optional[str]:
    """Check the worker's echo even when it had no readback window to compare locally."""
    if not expected:
        return "the request for this whole-buffer compare is missing"
    for field, value in expected.items():
        if field == "elem" and field not in answer:
            continue  # older workers echo only dtype_class
        got = answer.get(field)
        if (got != value or isinstance(got, bool)
                or (field in ("item", "output", "numel") and not isinstance(got, int))):
            return f"the KernelBox whole-buffer compare did not echo the requested {field} ({value})"
    return None


def _whole_compare_of(res, ctx) -> Optional[Dict[int, dict]]:
    """``RunResult.whole_compare`` from a result and its ctx: per param, the worker's verdict
    over every element, or ``{"error": why}``; None when nothing was asked. A verdict whose rows'
    argmax this KernelBox could not be asked for carries ``argmax_match`` ``{row, error}``."""
    wc = (ctx or {}).get("whole_compare")
    if not wc:
        return None
    out = {pi: {"error": why} for pi, why in wc["why_not"].items()}
    block = res.get("reference_compare") if isinstance(res, dict) else None
    entries = block.get("outputs") if isinstance(block, dict) else None
    rows_not = wc.get("rows_not") or {}
    for pi, oi in wc["asked"].items():
        e = entries[oi] if isinstance(entries, list) and oi < len(entries) else None
        if not isinstance(e, dict):
            e = {"error": "the KernelBox did not return the whole-buffer compare it was asked for "
                          "(an older worker?)"}
        elif not e.get("error"):
            why = _whole_mismatch(e, (wc.get("expected") or {}).get(pi))
            if why:
                e = {"error": why}
            elif pi in rows_not:
                e = {**e, "argmax_match": rows_not[pi]}
        out[pi] = e
    return out


def _refuse_every_item(runs, copies, reason: str, **detail) -> List[RunResult]:
    """The same refusal for every run and every round copy: nothing was built."""
    return [_run_refuse(kn, reason, backend="kernelbox-mcp", **detail)
            for (_cb, kn, _l, _a) in runs] + [
        _run_refuse(runs[side][1], reason, backend="kernelbox-mcp", **detail)
        for side, _b in copies]


class _Batch:
    """One dispatch's items: a run_cubin item per run, then its ABBA round copies.
    :meth:`build` is also the rebuild _dispatch_with_restage calls after a stale staging, so
    it refills the same lists."""

    def __init__(self, runs, copies, run_bench, *, salvage, pre_launch, pre_launch_runs,
                 options: dict, per_run: Optional[dict] = None,
                 whole_compare: Optional[dict | list] = None, zlib_first: Optional[dict] = None):
        self.runs, self.copies, self.run_bench = runs, copies, run_bench
        self.whole_compare, self.zlib_first = whole_compare, zlib_first
        self.salvage, self.pre_launch, self.pre_launch_runs = salvage, pre_launch, pre_launch_runs
        self.options = options          # build_run_item keywords every run shares
        self.per_run = per_run or {}    # run index -> its own benchmark, per_gpu copy plan
        self.copies_dropped: Optional[str] = None
        self.items: List[Optional[dict]] = []
        self.ctxs: list = []            # (kernel name, args_spec, ctx or None) per item
        self.prebuilt: List[Optional[RunResult]] = []   # an item's refusal, or None

    def build(self) -> Optional[RunResult]:
        """Every item, inside a time box of its own nested in any request budget (one
        sass_trace sat 240 s here before failing) -> the first refusal, or None. Validation,
        seeding, zlib and base64 of every buffer and the cubin are part of what a caller times
        as "the run"."""
        self.items.clear()
        self.ctxs.clear()
        self.prebuilt.clear()
        box_end = budget_clock.after(item_build_timeout_s())
        timed_out = False
        for i, (_cubin, kernel_name, _launch, args_spec) in enumerate(self.runs):
            budget_clock.left()
            item = ctx = refused = None
            # once the box is spent, the rest abort with the timed-out run's refusal
            if not timed_out:
                try:
                    item, ctx = self._build_run(i, box_end)
                except budget_clock.BudgetExpired:
                    # the request's own budget ran out: the caller's deadline refuses
                    budget_clock.left()
                    refused, timed_out = self._timed_out(i), True
                except _SpecError as e:
                    # every runner refuses alike, and nothing may run when one item fails
                    refused = e.args[0]
            self.prebuilt.append(refused)
            self.items.append(item)
            self.ctxs.append((kernel_name, args_spec, ctx))
        if self.whole_compare and not any(r is not None for r in self.prebuilt):
            comparisons = (self.whole_compare if isinstance(self.whole_compare, list)
                           else [self.whole_compare])
            for comparison in comparisons:
                _ask_whole_compare(self.items, [c for _k, _a, c in self.ctxs], comparison)
        if self.copies_dropped is None:
            for side, bench_k in self.copies:
                # a side that could not be built refuses already; its copy aborts
                self.prebuilt.append(None)
                self.items.append(round_copy(self.items[side], bench_k,
                                             other=self.items[1 - side] or {})
                                  if self.items[side] is not None else None)
                # decoded with its side's ctx and no readback
                kn_s, args_s, ctx_s = self.ctxs[side]
                # a copy reads nothing back, its side's per-GPU copies included
                # nor is it judged against the other side (round_copy drops the reference)
                self.ctxs.append((kn_s, [dict(a, read_back=0) if isinstance(a, dict)
                                         else a for a in args_s],
                                  dict(ctx_s, per_gpu_rb=None, whole_compare=None,
                                       repeat=None)
                                  if isinstance(ctx_s, dict) else ctx_s))
        bad = next((r for r in self.prebuilt if r is not None), None)
        if bad is None and self.zlib_first:
            _ask_zlib_first(self.items, self.ctxs, self.zlib_first)
        return bad

    def __getstate__(self) -> dict:
        # a follow job's copy (serve/run_follow.py) reads results with the ctxs; a rebuild after a
        # stale staging builds the items again from the runs, so their wire bytes stay out of it
        return dict(self.__dict__, items=[])

    def _build_run(self, i: int, box_end) -> Tuple[dict, dict]:
        cubin_bytes, kernel_name, launch, args_spec = self.runs[i]
        with budget_clock.scope(box_end):
            item, ctx = _me().build_run_item(
                cubin_bytes, kernel_name, launch, args_spec,
                benchmark=self.per_run.get(i, {}).get("benchmark", self.run_bench),
                **dict(self.options, **{k: v for k, v in self.per_run.get(i, {}).items()
                                        if k == "share_identical_cubins"}),
                salvage=(self.salvage[i] if isinstance(self.salvage, list)
                         else self.salvage),
                per_gpu=self.per_run.get(i, {}).get("per_gpu"),
                **({"pre_launch": self.pre_launch,
                    "pre_launch_step": i in self.pre_launch_runs}
                   if self.pre_launch is not None else {}))
            # seed generation checks no clock, so recheck at this boundary
            budget_clock.left()
        mine = self.per_run.get(i, {})
        if isinstance(ctx, dict):
            for key in ("require_session_scrub", "require_own_session"):
                if mine.get(key):
                    ctx[key] = True
        if "own_session" in mine and isinstance(item, dict):
            item["own_session"] = mine["own_session"]
        if mine.get("repeat") is not None and isinstance(item, dict) and isinstance(ctx, dict):
            _ask_repeat(item, ctx, kernel_name, mine["repeat"])
        return item, ctx

    def _timed_out(self, i: int) -> RunResult:
        return _run_refuse(
            self.runs[i][1], f"building the request for run {i} took longer than "
            f"{item_build_timeout_s():g} s (seed generation, staging or the KernelBox capability "
            f"probe); nothing was executed: retry, or raise {_ITEM_BUILD_TIMEOUT_ENV}",
            backend="kernelbox-mcp", stage="item-build-timeout")

    def drop_copies_past_limits(self, benchmark: dict) -> None:
        """When the round copies break this server's limits and the runs alone do not, the
        sides time the whole benchmark in one round (here and in any rebuild)."""
        n_runs = len(self.runs)
        why = _me().dispatch_limit_refusal(self.items)
        if why is None or _me().dispatch_limit_refusal(self.items[:n_runs]) is not None:
            return
        self.copies_dropped = why
        del self.items[n_runs:], self.ctxs[n_runs:], self.prebuilt[n_runs:]
        self.run_bench = benchmark
        # the copies were of the first two runs; a compare's further input sets stay untimed
        for it in self.items[:2]:
            it["benchmark"] = with_item_span(benchmark, it)

    def copies_left_out(self) -> List[RunResult]:
        """Refusals for the round copies the dispatch left out, or []."""
        if not self.copies_dropped:
            return []
        return [_run_refuse(self.runs[side][1],
                            f"timing round left out: {self.copies_dropped}; the two sides "
                            "timed the whole benchmark in one round",
                            backend="kernelbox-mcp", stage="bench-rounds")
                for side, _b in self.copies]


def _unsent_refusals(e: KboxMcpError, ctxs: list, mcp_span, gpu_type) -> List[RunResult]:
    """Every item's refusal when the dispatch itself failed, in the user's words (no operator
    env vars; the queue id and retry-after, kbox_client.user_refusal), with where the wait
    went."""
    waiting = wait_diagnosis(mcp_span, gpu_type,
                             batch_state=(e.detail or {}).get("batch_state"))
    words, hint, queue = kbox_client.user_refusal(e)
    out = []
    for kernel_name, _args, ctx in ctxs:
        r = _run_refuse(kernel_name, words, backend="kernelbox-mcp",
                        stage=e.stage, hint=hint,
                        **({"waiting": waiting} if waiting else {}),
                        **queue)
        if isinstance(getattr(e, "code", None), str):
            # a refusal with a code of its own (ephemeral_mode) keeps it in the reply
            r.code = e.code
        # ctx is None for an item the restage rebuild could not build
        r.cubin_sha256 = ctx["cubin_sha256"] if ctx else None
        r.mcp_result = None
        r.input_transform = None
        # nothing ran, but the ask stands: "no faults" must not be read into it
        r.sanitizer = (sanitizer_echo(None, ctx, dispatched=False) if ctx else None)
        out.append(r)
    return out


def release_decoded_bytes(res) -> None:
    """Drop the encoded bytes (``data``) of a decoded result's inline outputs, every GPU's copies
    included: a RunResult keeps its raw result for provenance, its echoes and its verdict, none
    of which reads them, and a 128 MiB readback's base64 is 171 MB. A later decode of such an
    output refuses (mcp_result._decode_output) rather than read it as empty."""
    if not isinstance(res, dict):
        return
    blocks = [res.get("outputs")] + [b.get("outputs") for b in (res.get("per_gpu") or ())
                                     if isinstance(b, dict)]
    for outs in blocks:
        for e in outs if isinstance(outs, list) else ():
            if isinstance(e, dict) and isinstance(e.get("data"), str) \
                    and e.get("encoding") != "volume":
                e["data_released"] = len(e.pop("data"))


# What a KernelBox says when a run's returns came out larger than it sends: the worker's inline cap
# (kernelbox _run_returns) or Modal's reply cap of an item or a batch (kernelbox result_spill,
# _gpu_client).
_RETURN_SIZE_REFUSALS = ("inline returns exceed", "server response too large",
                         "server response batch too large")


def forget_caps_if_return_refused(failure) -> bool:
    """Forget the cached capabilities when a dispatch was refused for its return size (a result, or
    an error's words) -> whether it was: the advertised max_return_total_bytes the budget read was
    wrong for this KernelBox (it restarted on another backend at the same URL), so the next run
    probes again rather than wait out the cache."""
    if isinstance(failure, dict):
        if failure.get("ok") is not False:
            return False
        failure = failure.get("error")
    text = str(failure or "")
    if not any(w in text for w in _RETURN_SIZE_REFUSALS):
        return False
    kbox_client.forget_caps()
    return True


def decode_results(results: list, ctxs: list, discard_returns=frozenset(),
                   dropped: Optional[list] = None, raw_params=None) -> List[RunResult]:
    """One dispatch's raw run_cubin@1 results -> RunResults (``ctxs``: ``(kernel_name,
    args_spec, ctx)`` per item), the one reading every dispatch gets, the sweep's included:
    result_to_runresult per item, provenance, the sanitizer echo, then the batch's
    worker-seed agreement check. ``raw_params``: ``{item index: params}`` read back as
    bytes (``raw``) rather than ``values``. The kept items' volume returns page home
    together first, each on a session of its own (kbox_client.fetch_blobs)."""
    out = []
    caps_forgotten = False
    dropping = (lambda idx: idx in discard_returns and dropped is not None)
    # what is home already (a follow job's returns, kept in its run's snapshot) is not paged again
    home = mcp_result.paged_now()
    pages = [(e["file"], e.get("sha256")) for idx, res in enumerate(results)
             if isinstance(res, dict) and not dropping(idx) and mcp_result.reads_outputs(res)
             for e in (res.get("outputs") or ()) if isinstance(e, dict)
             and e.get("encoding") == "volume" and isinstance(e.get("file"), str) and e["file"] not in home]
    fetched = kbox_client.fetch_blobs(pages, delete_after=True) if len(pages) > 1 else {}
    for path, raw in fetched.items():
        if isinstance(raw, bytes):
            mcp_result.note_return("deleted", path)
    with mcp_result.paged({**home, **fetched}):
        for idx, (res, (kernel_name, args_spec, ctx)) in enumerate(zip(results, ctxs)):
            prov = ctx.get("input_transform")
            if prov is not None and isinstance(res, dict):
                # rides the raw result into run_provenance
                res["_input_transform"] = prov
            rr = _me().result_to_runresult(
                res if isinstance(res, dict) else {"ok": False, "error":
                                                   "no result for this item"},
                kernel_name, args_spec, ctx,
                drop_volume=dropped if dropping(idx) else None,
                **({"raw_params": raw_params[idx]} if raw_params and idx in raw_params else {}))
            # the raw result rides along for run_provenance, outside the RunResult contract, without
            # the encoded bytes the RunResult now holds decoded (as many again as the readback). A
            # refused decode keeps them: a pair's vouch reads a short readback's values from them
            # (serve/pair_verdict.py _readable_wrong).
            if rr.ok:
                release_decoded_bytes(res)
            elif not caps_forgotten:
                caps_forgotten = forget_caps_if_return_refused(res)
            rr.mcp_result = res
            # output index -> its params: who a KernelBox outputs[i] warning is about
            rr.output_params = _output_params(ctx)
            # what the worker built each fill from: a kept compare side checks its inputs against
            # them (serve/run/ref_side.py)
            rr.seed_expects = ctx.get("seed_expects")
            rr.input_transform = prov
            rr.sanitizer = sanitizer_echo(res, ctx)
            if rr.ok:
                rr.whole_compare = _whole_compare_of(res, ctx)
                rr.repeat, why = _repeat_of(res, ctx)
                if why is not None:
                    keep, rr = rr, _run_refuse(kernel_name, why, backend="kernelbox-mcp",
                                               stage="repeat-echo")
                    rr.cubin_sha256, rr.mcp_result = keep.cubin_sha256, None
                    rr.sanitizer = keep.sanitizer
            out.append(rr)
    for idx, why in _worker_seed_disagreement(results, ctxs).items():
        if out[idx].ok:
            keep = out[idx]
            out[idx] = _run_refuse(keep.kernel, why,
                                   backend="kernelbox-mcp",
                                   stage="seed-echo")
            out[idx].cubin_sha256 = keep.cubin_sha256
            out[idx].mcp_result = None
            out[idx].input_transform = None
            out[idx].sanitizer = keep.sanitizer
    return out
