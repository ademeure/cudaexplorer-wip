"""POST /api/ktime (and ktime {check: true}): the measured per-warp timeline of one kernel (docs/KTIME_PLAN.md
D12). It resolves like /api/profile, then runs the instrumented shards and the base in one MCP
dispatch.

``_ktime_impl`` is the pipeline: read the request (ktime_request), prepare the capture (the
cubin, its launch, its arguments, the gated bytes and the planner's keywords), then answer in
one of three ways: a CPU-only check, a plan preview, or a GPU run persisted as a run row and a
ktime@1 document. Every phase raises its refusal (validate.Refusal) as soon as it is known, in
the order the phases run. Names taken from ``.run`` inside a function stay there: tests patch
them on the run package (tests/kshelpers.py patch_run).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

from rsi_core.arches import canonical_arch

from .. import captures, kbox_client, operation_budget as budget_clock, stages
from ..occupancy import per_sm_limits
from rsi_core import mcp as _mcp
from ..ktime import memo as _memo
from ..ktime import preboot
from ..ktime import pristine as _pristine
from ..ktime import wire as _wire
from ..ktime.model import KTIME_ARCHES, LIFETIME_RECORD_MODES, KtimeError
from ..ktime import select as _select
from ..mcp_exec import RUNNER_NAME
from . import (ktime_prefetch, ktime_request, long_function, look_measure, plan_versions, shard_patches,
               smside_ops)
from . import ktime_timed as _timed
from .capture_launch import launch_dims
from .ktime_get_ops import ktime_rows, summary_only_flag, summary_reply
from ..ktime_lens import (apply_lifetime_note, lens_summary, lifetime_note_of, note_register_wall,
                         settle_source_of, with_lens_warning)
from .ktime_refusals import (_arg_blocker, _deployment_blockers, _fill_blockers, _source_exists,
                             _user_lines, HANG_LINES_KEY, hang_lines, imported_plan_refusal, path_hint,
                             plan_blockers, plan_evaluated_note, readback_at_plan, readback_shares_of,
                             refusal_rows, short_of, user_producer_lines)
from .ktime_request import CaptureOptions, RunShape, selection_400
from .run import (artifact_version_id, cubin_arch, launch_arguments, num_sms_for, measured_build,
                  plan_reply_of, launch_plan_reply, plan_args_renamed, new_run_id,
                  persist_run_record, req400, validated_gpu_type, resolve_launch)
from .validate import keys_hint, unknown_keys as _unknown_keys
from .validate import (_OpConfig, _ms, _req_name, bool_arg, checked, raise_refusal,
                       refuse, Refusal, returns_refusals)

Reply = Tuple[int, dict]
# the ktime@1 document's name inside its capture item
KTIME_DOC = captures.KTIME_DOC


def engine_arch(elf_arch: Optional[str]) -> Optional[str]:
    """The ktime schema arch for a cubin's ELF arch (``sm_90`` -> ``sm_90a``), or None off the fleet."""
    if not elf_arch:
        return None
    a = canonical_arch(elf_arch, alias=True)
    return a if a in KTIME_ARCHES else None


# Every request key the op reads; anything else refuses (a GPU verb never guesses).
_KTIME_KEYS = frozenset({
    "name", "function", "patch_id", "grid", "block", "shmem", "smem", "cooperative",
    "args", "input", "dims", "gpu_type", "stored_launch", "plan", "shape", "points",
    "warps", "loops", "quick", "homes", "wait_shape", "exit_yield",
    "capture_mode", "store_width", "store_cache", "ring_bytes", "ring_storage", "ring_scope",
    "readback_bytes",
    "log_overflow", "log_k", "spill", "dual_copy", "schedule",
    "max_registers", "max_shards", "register_mode", "ur_capture", "latency", "timebase",
    "settle_ns", "persistent", "plan_only", "dry_run", "warp_format", "warps_page",
    "total_timeout", "timeout", "keep_work", "_ktime_deadline", "summary_only",
    "l2_start", "probe", "gpu_state", "gpu_state_ms",
    "version_id",           # a saved state's frozen build, timed alone (serve/look_measure.py)
    "expect_version",       # the state the held cubin must be (serve/expect_version.py)
    "duration_shard",
    "wait_s",               # the dispatcher's (serve/run_pending.py)
    "placement_wait_s",     # the op's KernelBox calls' (kbox_client.placement_wait_s)
    "time",                 # one timed base launch in the dispatch (serve/ktime_timed.py)
    "check"})
# SDK/CLI parameters the op does not take, and where their meaning lives
_KTIME_NOT_READ = {
    "classes": "send points.classes (the SDK's classes= is that key)",
    "num_sms": "the serve takes the SM count from the GPU catalog",
}

_PHASE_CODES = frozenset({"ktime_deadline", "ktime_tool_timeout", "ktime_tool_failed"})


def stopped_in(exc, phase, words: Optional[str] = None) -> Tuple[str, dict]:
    """``(error, fields)``: a deadline or tool failure names the phase that was running.

    ``phase`` is read before the reply encode opens a phase of its own, or every record would
    name "encoding the reply". ``words`` replaces ``str(exc)`` as the message.
    """
    words = str(exc) if words is None else words
    if getattr(exc, "code", None) not in _PHASE_CODES \
            or not (isinstance(phase, tuple) and phase and phase[0]):
        return words, {}
    stage, sub = phase[0], (phase[1] if len(phase) > 1 else None)
    where = f"{stage} ({sub})" if sub else str(stage)
    return (f"{words.rstrip('. ')}; it stopped while {where}.",
            {"phase": {"stage": stage, "sub": sub}})


def _attempt_words(parts) -> dict:
    """``{"attempt": {...}}`` naming what an attempt reused and kept (ktime/memo.py), or {}."""
    if not isinstance(parts, dict):
        return {}
    used, kept = parts.get("reused") or {}, parts.get("kept") or {}
    out = {k: v for k, v in (("reused_plan", bool(used.get("plan"))),
                             ("reused_shards", list(used.get("shards") or [])),
                             ("kept_plan", bool(kept.get("plan"))),
                             ("kept_shards", list(kept.get("shards") or [])))
           if v}
    return {"attempt": out} if out else {}


def _retry_words(exc, attempt) -> Optional[str]:
    """What a retry of the same request will not redo, for a deadline or tool timeout."""
    if getattr(exc, "code", None) not in _PHASE_CODES or not isinstance(attempt, dict):
        return None
    plan = attempt.get("kept_plan") or attempt.get("reused_plan")
    shards = sorted(set(attempt.get("kept_shards") or ())
                    | set(attempt.get("reused_shards") or ()),
                    key=lambda k: (not isinstance(k, int), k if isinstance(k, int) else 0))
    if not plan and not shards:
        return None
    parts = (["the plan"] if plan else []) + (
        [f"shard build(s) {', '.join(map(str, shards))}"] if shards else [])
    return ("A retry of this same request reuses what this attempt finished ("
            + " and ".join(parts) + "); a longer total_timeout gives the rest "
            "more time.")


# ---------------------------------------------------------------------------------------------
# The op entries


@returns_refusals
def _op_ktime(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Measured per-warp timeline: clock stamps around every scoreboard and mbarrier wait, built host-side and run on the GPU through the KernelBox boundary (kernelscope/ktime@1; docs/KTIME_PLAN.md)."""  # noqa: E501
    moved = sorted(k for k in body if k in _KTIME_NOT_READ)
    if moved:
        return refuse(400, "request", "unknown_key",
                      "/api/ktime does not read "
                      + "; ".join(f"{k!r}: {_KTIME_NOT_READ[k]}" for k in moved),
                      hint=keys_hint("ktime"),
                      detail={"unknown": moved})
    raise_refusal(_unknown_keys(body, _KTIME_KEYS, "ktime"))
    summary_only = checked(*summary_only_flag(body))
    if "summary_only" in body:
        body = {k: v for k, v in body.items() if k != "summary_only"}
    t_op = time.monotonic()
    try:
        deadline = body.get("_ktime_deadline")
        if deadline is None:
            deadline = budget_clock.after(body.get("total_timeout"))
    except ValueError as exc:
        return req400(str(exc))
    # the fresh cubins' stage-behind uploads start when this op is done, not mid-decode
    with kbox_client.deferred_staging():
        return _op_ktime_deferred(cfg, body, t_op, deadline, summary_only=summary_only)


def _op_ktime_deferred(cfg: _OpConfig, body: dict, t_op: float,
                       deadline, *, summary_only: bool = False) -> Tuple[int, dict]:
    publication: dict = {}
    cleanup = False
    try:
        from ..ktime import preflight as _kpre
        with budget_clock.scope(deadline, group_owned=body.get("_ktime_deadline") is not None), \
                _kpre.probe_state_scope(), _memo.run_toolchain():
            try:
                with ktime_prefetch.op_prefetches():
                    code, payload = _fewer_warps(cfg, body, publication)
            finally:
                cleanup = budget_clock.needs_cleanup()
    except budget_clock.ToolFailure as exc:
        error, where = stopped_in(exc, stages.current_phase())
        code, payload = 200, {"ok": False, "stage": "ktime", "code": exc.code,
                             "error": error, **where, "name": body.get("name"),
                             "function": body.get("function"), **publication}
    return code, _encoded_reply(body, payload, t_op, cleanup=cleanup, summary_only=summary_only)


# A Warp timeline whose clock record is past the read-back budget is never refused for it: it
# records the most warps whose record fits, which the refusal names (fit_ranges), and says so.
# A record cannot keep part of a warp's stamps without losing what they time, so fewer whole
# warps is the cut. The pre-plan count sizes the range with the fewest words a record holds, so
# the plan may need a second, narrower range.
FEWER_WARPS_TRIES = 2


def _fewer_warps(cfg: _OpConfig, body: dict, publication: dict) -> Tuple[int, dict]:
    """``_ktime_impl``, run again on the warps that fit where the clock record alone is past the
    read-back budget. The stored capture and the reply of a capture that ran carry
    ``readback_cut``: the warps it recorded and one sentence that says so."""
    # only a request that leaves the choice open is counted for a pick
    pick = ktime_request.stamps_are_open(body) or (
        ktime_request.mode_is_open(body) and ktime_request.every_point(body))
    code, payload = (_ktime_impl(cfg, body, publication, pick=True) if pick
                     else _ktime_impl(cfg, body, publication))
    # ``said`` is what every later run of this request is told. It is empty for a capture that
    # neither fell back nor changed its budget, so that one is called as before.
    if isinstance(payload, dict) and payload.get("code") == PICKED:
        body, said, code, payload = _picked(cfg, body, publication, payload["detail"])
    else:
        body, said, code, payload = _ring_to_direct(cfg, body, publication, code, payload)
    code, payload = _on_the_warps_that_fit(cfg, body, publication, said, code, payload)
    default, code, payload = _under_the_default(cfg, body, publication, said, code, payload)
    if default is not said:
        # the request's own warps again: those that fit the raised budget were still over it
        code, payload = _on_the_warps_that_fit(cfg, body, publication, default, code, payload)
    if said.get("fallback") and payload.get("ok") is False:
        # whichever of the direct runs refused: the request did not ask for direct capture
        payload = dict(payload, capture_fallback=said["fallback"])
    return code, payload


# The code _ktime_impl answers its own caller, _fewer_warps, with where it picked what a request
# that left the choice open runs as (D23): nothing was planned, and no reply says it.
PICKED = "ktime_picked"


def _pick(cap: _Capture, named: dict) -> Optional[dict]:
    """``capture_fallback`` of what a request that leaves the choice open runs as, or None: the
    mbarrier waits alone in Detailed's ring, where the points are open too and the kernel has any
    (``modepick.mbarrier_instead``); Direct, where the request names every point and Detailed would
    time few of them (``modepick.direct_instead``). A count that cannot be made, whatever stopped
    it (a refusal, a tool or a binary nvdisasm cannot read), picks nothing: the request runs as it
    is, as before the pick, and its plan says what is wrong in its own words. The stage notes name what
    stopped the count."""
    from ..ktime.driver import modepick
    planning = {k: v for k, v in cap.planning.items() if k != "capture_mode"}
    open_points = ktime_request.stamps_are_open(named)
    stages.progress("planning", "counting the kernel's mbarrier waits" if open_points
                    else "counting the waits each capture mode can time")
    try:
        with stages.span("mode_pick"):
            if open_points:
                return modepick.mbarrier_instead(cap.cubin.dispatched, cap.args.symbol, **planning)
            return modepick.direct_instead(cap.cubin.dispatched, cap.args.symbol, **planning)
    except budget_clock.BudgetExpired:
        raise                   # the request's deadline passed: no count, and no capture either
    except Exception as e:  # noqa: BLE001 - the request as it is is the answer, never a failure
        stages.note(mode_pick=f"no count: {type(e).__name__}: {str(e)[:160]}")
        return None


def _picked(cfg: _OpConfig, body: dict, publication: dict, note: dict):
    """The request as :func:`_pick` picked it, the plan preview included -> ``(body, said, code,
    payload)`` as :func:`_ring_to_direct` returns them. A full check never comes here: it checks
    the request the pick chose on its own resolution (:func:`_picked_capture`)."""
    if note.get("picked") == "mbarrier":
        return _picked_mbarrier(cfg, body, publication, note)
    return _picked_direct(cfg, body, publication, note)


def _picked_request(body: dict, note: dict) -> dict:
    """The request a pick runs as: the mbarrier waits alone in Detailed's early + recent ring
    (``modepick.MBARRIER_REQUEST``), or every point as direct capture with the last iteration."""
    if note.get("picked") == "mbarrier":
        from ..ktime.driver import modepick
        asked = dict(modepick.MBARRIER_REQUEST)
        kinds = asked.pop("kinds")
        return dict(body, **asked, points=dict(body.get("points") or {}, kinds=kinds))
    return dict(body, capture_mode="direct", loops="last")


def _picked_capture(cfg: _OpConfig, cap: _Capture, named: dict, note: dict,
                    default_budget: bool, check) -> _Capture:
    """The capture of the request the pick chose (:func:`_picked_request`), on ``cap``'s own
    resolution and arguments: its launch, plan, held cubin and signature are the ones the count
    read. A full check of a request that leaves the mode open checks this, so its blockers are
    those of the capture the button starts, and it resolves its launch, plan and
    arguments once: a second resolution would evaluate the plan again, under a new deadline,
    could lose a one-time answer the first took, or read a cubin rebuilt meanwhile. Limit:
    points.marks and points.sass_blocks expand again."""
    picked = _picked_request(named, note)
    if not default_budget:
        picked = ktime_request.direct_request(picked)
    changed = {k: v for k, v in picked.items() if named.get(k) != v}
    body = dict(cap.target.resolution.body, **changed)
    return _prepare(cfg, body, ktime_request.capture_options(body), False, check, base=cap)


def _picked_mbarrier(cfg: _OpConfig, body: dict, publication: dict, note: dict):
    """The mbarrier waits alone in Detailed's early + recent ring (``modepick.MBARRIER_REQUEST``).
    A ring that cannot be planned runs as Direct's log, as any ring does (:func:`_ring_to_direct`),
    on the same waits, and its note says both. A capture that only needs fewer warps keeps the
    pick (:func:`_on_the_warps_that_fit`), and one that ran is the reply, as in :func:`_as_direct`.
    Where the pick refuses before it runs and no fewer warps would do, the request runs as it is."""
    ring = _picked_request(body, note)
    code, got = _ktime_impl(cfg, ring, publication, fallback=note)
    ring, said, code, got = _ring_to_direct(cfg, ring, publication, code, got, picked=note)
    if _refused_before_it_ran(got):
        return (body, {}, *_ktime_impl(cfg, body, publication))
    return ring, said or {"fallback": note}, code, got


def _picked_direct(cfg: _OpConfig, body: dict, publication: dict, note: dict):
    """The request for every point as direct capture with the last iteration. Where direct capture
    refuses before it runs, the request runs as Detailed."""
    direct = _picked_request(body, note)
    said, code, payload, refused = _as_direct(cfg, direct, publication, note)
    if not refused:
        return direct, said, code, payload
    detailed = dict(body, capture_mode="detailed")
    return (detailed, {}, *_ktime_impl(cfg, detailed, publication))


def _as_direct(cfg: _OpConfig, direct: dict, publication: dict, note: dict):
    """The ``direct`` capture of a request that did not ask for one, whose reply and stored
    capture carry ``note`` as ``capture_fallback`` -> ``(said, code, payload, refused)``, where
    ``refused`` is :func:`_refused_before_it_ran`."""
    said = {"fallback": note}
    code, got = _ktime_impl(cfg, direct, publication, **said)
    said, code, got = _under_the_default(cfg, direct, publication, said, code, got)
    return said, code, got, _refused_before_it_ran(got)


def _refused_before_it_ran(payload) -> bool:
    """Whether a reply refused before its capture ran, and no fewer warps would do. A capture that
    was built and then failed did run. So did one whose launch read another chip's SM-side map:
    that refusal comes after the run and carries no build time, and the op runs the request again
    for it (``smside_ops.on_the_maps_chip``)."""
    if not isinstance(payload, dict) or payload.get("ok") is not False:
        return False
    ran = payload.get("build_ms") is not None or payload.get("code") in (
        smside_ops.SM_SIDE_WRONG_CHIP, smside_ops.SM_SIDE_REFUSED)
    return not ran and record_fit(payload) is None


def _on_the_warps_that_fit(cfg: _OpConfig, body: dict, publication: dict, said: dict, code: int,
                           payload) -> Tuple[int, dict]:
    """``(code, payload)`` of the request run again on the fewer warps each refusal names."""
    cut = None
    for _ in range(FEWER_WARPS_TRIES):
        fit = record_fit(payload)
        if fit is None or body.get("plan_only") or body.get("dry_run") or body.get("check"):
            break
        detail = payload.get("detail") or {}
        # the warps asked are the request's own, never a narrower try's
        asked = cut["warps_asked"] if cut else detail.get("warp_slots_asked",
                                                           detail.get("base_slots"))
        # the fit is the first of the request's own warps (direct_size._fit); the request's
        # other fields, such as its SMs, still narrow it
        warps = {k: v for k, v in (body.get("warps") or {}).items()
                 if k not in ("ctas", "warp_ranges", "cta_ranges")}
        body = dict(body, warps=dict(warps, **fit["warps"]))
        cut = warps_cut(fit, detail.get("budget_bytes"), asked)
        code, payload = _ktime_impl(cfg, body, publication, cut=cut, **said)
    # a capture that ran says its cut (_persist); a failed one claims no recorded warps
    return code, payload


def _under_the_default(cfg: _OpConfig, body: dict, publication: dict, said: dict, code: int,
                       payload) -> Tuple[dict, int, dict]:
    """A direct capture that names no budget is planned under the most one dispatch may bring
    back (``ktime_request.direct_request``). Where its read-back does not fit there and no fewer
    warps would, it is planned again under the default budget, as every such capture once
    was: there the outputs are cut to the budget and the record is sized to it, and the
    two still run together under the ceiling (``check.run_budget``). Outputs that fill most of
    the ceiling uncut would leave the record no room under it.
    -> ``(said, code, payload)`` of the capture that stands, where ``said`` is what its later
    runs are told too, and the one passed in where nothing ran again: a request whose budget
    was not raised has no other budget to run under."""
    if said.get("default_budget") or ktime_request.direct_request(body) is body \
            or body.get("check") or not _over_its_budget(payload):
        return said, code, payload
    said = dict(said, default_budget=True)
    code, payload = _ktime_impl(cfg, body, publication, **said)
    return said, code, payload


def _over_its_budget(payload) -> bool:
    """Whether a reply says the read-back is over its budget and names no fewer warps that fit: a
    run's refusal, or a plan preview whose count is over."""
    if not isinstance(payload, dict):
        return False
    if payload.get("ok") is False:
        return (payload.get("code") == "ktime_no_budget" and record_fit(payload) is None
                and (payload.get("detail") or {}).get("budget_bytes") is not None)
    readback = (payload.get("plan") or {}).get("readback")
    return isinstance(readback, dict) and bool(readback.get("over"))


def _ring_to_direct(cfg: _OpConfig, body: dict, publication: dict, code: int, payload,
                    picked: Optional[dict] = None):
    """A Warp timeline that asked for the ring is never refused because no scoreboard can serve
    it: the same request runs as direct capture, which needs none free (``driver.ring_fallback``),
    and says so. -> ``(body, said, code, payload)`` of the capture that stands, where ``said`` is
    what its later runs are told: its ``capture_fallback``, and the default budget where it took
    that (:func:`_under_the_default`), or nothing where the request did not fall back.

    The plan preview falls back as the run does, so it shows what a run would build. A check
    lists the ring's refusal among its blockers and is not run again. Where direct capture
    cannot be built either, the ring's own refusal stands, and its ``detail.direct_capture``
    names what direct capture met; its short sentence then no longer advises direct capture
    (``refusal_short.short_words``). A direct capture that ran and then failed is the reply, with
    its ``capture_fallback`` (:func:`_as_direct`). ``picked``: the note of a ring the serve picked
    for a request that left the choice open (:func:`_picked_mbarrier`), which the fallback's note
    keeps, so the reply still says what the request did not ask for."""
    from ..ktime import driver as _driver, refusal_short
    if not isinstance(payload, dict) or payload.get("ok") is not False or body.get("check"):
        return body, {}, code, payload
    fell = _driver.ring_fallback(payload.get("code"), payload.get("detail"),
                                 body.get("capture_mode"), body.get("loops"), body.get("latency"))
    if fell is None:
        return body, {}, code, payload
    direct = dict(body, **fell["request"])
    note = {k: fell[k] for k in ("asked", "words", "detail")}
    if picked:
        # the pick's count, and what ran in place of its ring: none of the ring's early firings.
        # ``asked`` names the ring, as any ring's fallback does, so the page neither keeps the ring
        # as the kernel's pick nor files Direct's cost under it (launchrules.js ktimePicked).
        count = picked["detail"].split(". ")[0]
        note = dict(picked, asked=fell["asked"], words=fell["words"],
                    detail=f"{count}. With no points chosen, the Warp timeline stamps only those "
                           f"waits. {fell['detail']}")
    said, direct_code, got, refused = _as_direct(cfg, direct, publication, note)
    if refused:
        detail = dict(payload.get("detail") or {},
                      direct_capture={"code": got.get("code"), "error": got.get("error")})
        stands = dict(payload, detail=detail)
        if stands.get("short"):
            stands["short"] = refusal_short.short_words(payload.get("code"), detail) \
                or stands["short"]
        return body, {}, code, stands
    return direct, said, direct_code, got


def record_fit(payload) -> Optional[dict]:
    """The fewer warps a run's read-back refusal names as fitting (``detail.fit_ranges``), or
    None for any other reply."""
    if not isinstance(payload, dict) or payload.get("ok") is not False \
            or payload.get("code") != "ktime_no_budget":
        return None
    fit = (payload.get("detail") or {}).get("fit_ranges")
    return fit if isinstance(fit, dict) and isinstance(fit.get("warps"), dict) else None


def warps_cut(fit: dict, budget=None, asked=None) -> dict:
    """``readback_cut`` of a capture that recorded fewer warps: the warps it recorded, how many
    of how many, and one plain sentence the Warp timeline shows."""
    from ..abi import readback_total_bytes
    from .run.base import size_text
    n = int(fit.get("warp_slots") or 0)
    of = int(asked) if isinstance(asked, int) and not isinstance(asked, bool) and asked > n else None
    b = int(budget or fit.get("budget_bytes") or readback_total_bytes())
    return {"warps": fit["warps"], "warp_slots": n, "warps_asked": of, "budget": b,
            "words": (f"Recorded {n:,}" + (f" of {of:,}" if of else "")
                      + f" warp{'' if n == 1 and not of else 's'}, the most whose clocks fit the "
                      f"{size_text(b)} a run brings back.")}


def _encoded_reply(body: dict, payload, t_op: float, *, cleanup: bool, summary_only: bool):
    """The op's reply on the wire; the encode is part of the wait and has a phase of its own.

    A reply without elapsed_ms (a refusal) keeps its shape.
    """
    # private to this op: no reply carries it
    doc_bytes = payload.pop("_ktime_doc_bytes", None) if isinstance(payload, dict) else None
    if cleanup:
        payload["_ktime_retire_worker"] = True
    page, _perr = _wire.validate_warps_page(body.get("warps_page"), body.get("warp_format"))
    warp_format = _wire.page_format(page, body.get("warp_format"))
    had_elapsed = isinstance(payload, dict) and "elapsed_ms" in payload
    if had_elapsed:
        stages.progress("encoding",
                        "one page of warps as columns" if page is not None
                        else "the reply")
    if not summary_only and page is None and isinstance(payload, dict) \
            and isinstance(payload.get("ktime"), dict):
        # a whole document over the limit goes without its warps
        payload = _wire.withhold_warps(payload, doc_bytes)
    out = (summary_reply(payload) if summary_only and isinstance(payload, dict)
           else _wire.encode_reply(payload, warp_format, page=page))
    if had_elapsed:
        stages.phase_end()
        if isinstance(out, dict):
            out["elapsed_ms"] = _ms(t_op)
    return out


# ---------------------------------------------------------------------------------------------
# What one request prepares


@dataclass(frozen=True)
class _Target:
    """The cubin a request measures and the launch it runs under."""
    name: str
    function: str
    look: object                # a saved state's frozen build (look_measure), or None
    held: object                # run.CaptureSubject: base, patches, patch_id, path, judged
    arch: str                   # the ktime schema arch of the cubin
    resolution: object          # run.LaunchResolution
    gpu_type: str
    grid: tuple
    block: tuple
    shmem: object
    prefetch: object            # the planning decode started beside resolution, or None


@dataclass(frozen=True)
class _Arguments:
    """The kernel's arguments with the plan's layers applied."""
    entry: dict
    symbol: str                 # the cubin's symbol: a C++ kernel's plain name is not in it
    args_spec: list
    meta: list
    inputs: list                # the effective input fills
    plan_wire: dict
    pack_note: Optional[str]
    blockers: list              # check mode: refusals listed with every other blocker


@dataclass(frozen=True)
class _Cubin:
    """The gated bytes and what the dispatch runs (the plan's cluster injected, if any)."""
    gated: bytes
    dispatched: bytes
    param_bytes: Optional[dict]
    cluster_info: Optional[dict]
    launch: dict                # the reply's launch block


@dataclass(frozen=True)
class _Capture:
    """Everything a check, a plan preview and a run read: one prepared request."""
    body: dict                  # the request with launch layers, sass_blocks and marks applied
    opts: CaptureOptions
    shape: RunShape
    timeout_s: float
    target: _Target
    args: _Arguments
    cubin: _Cubin
    stack_version: str
    defines: Optional[dict]     # the active define set, carried by reply, document and run row
    subject: dict               # the head of every reply this request gives
    planning: dict              # the planner's keywords, also the build memo's key material
    vouched: bool               # a source's own base build: pristine, the compiler's output
    # the read-back count made before planning (check.preplan_refusal), or None
    readback_count: Optional[dict] = None
    time_bench: Optional[dict] = None   # `time`: the timed base launch's benchmark
    time_note: Optional[str] = None     # what the plan's phases did to it (base_run.bench_note)
    readback_cut: Optional[dict] = None  # the fewer warps it records (_fewer_warps)
    capture_fallback: Optional[dict] = None     # what it runs as that was not asked (_picked)
    budget_raised: bool = False         # no budget named: direct capture's own (direct_request)
    # the arguments as _arguments read them, before this request's own blockers were added
    # (_picked_capture builds another capture on them)
    entry_args: Optional[_Arguments] = None


@_pristine.request_scoped
@returns_refusals
def _ktime_impl(cfg: _OpConfig, body: dict, publication: dict,
                cut: Optional[dict] = None, fallback: Optional[dict] = None,
                default_budget: bool = False, pick: bool = False) -> Tuple[int, dict]:
    """The capture of ``body``; ``cut`` (:func:`_fewer_warps`) is what its stored document says
    the request gave up to fit the read-back budget, and ``fallback`` (:func:`_as_direct`) what
    it says of a request that did not ask for this direct capture. ``default_budget``
    (:func:`_under_the_default`): a direct capture that names no budget keeps the default one.
    ``pick``: where the request leaves the choice open, PICKED is answered in place of a capture
    or plan preview that :func:`_pick` would run otherwise; a full check checks the picked request
    itself (:func:`_picked_capture`)."""
    t_op = time.monotonic()
    plan_only, check, body = ktime_request.request_mode(body)
    stages.progress("resolving", "launch, args and inputs")
    named = body = ktime_request.lifetime_request(body)
    if not default_budget:
        body = ktime_request.direct_request(body)
    cap = _prepare(cfg, body, ktime_request.capture_options(body), plan_only, check)
    from ..ktime import preflight as _kpre
    with _kpre.probe_known(_probe_known(cfg, cap)):
        # a full check makes the capture's count and checks what it picks, on this one resolution;
        # the fast check answers from one decode in seconds, and names no points
        t_count = time.monotonic()
        instead = _pick(cap, named) if pick and check is not True else None
        # the check's target leaves the count out, which a capture makes too, so its census and
        # planner keep their share
        counted = time.monotonic() - t_count
        if check:
            if instead is not None:
                cap = _picked_capture(cfg, cap, named, instead, default_budget, check)
            return _check_reply(cfg, cap, started=t_op + counted, full=check == "full",
                                fallback=instead)
        if instead is not None:
            return 200, {"ok": False, "code": PICKED, "detail": instead}
        run_refusal, count, outputs_cut = _readback_floor(cap, plan_only)
        cap = replace(cap, readback_count=count, readback_cut=_joined(cut, outputs_cut),
                      capture_fallback=fallback, budget_raised=body is not named)
        if plan_only:
            return _plan_preview(cfg, cap, run_refusal)
        _boundary_check(cap)
        return _run_and_persist(cfg, cap, publication, t_op)


def _probe_known(cfg: _OpConfig, cap: _Capture) -> Optional[str]:
    """What the op knows of probe mode for this request, which every probe advice of its refusals
    follows (preflight.probe_known): PROBE_RULED_OUT, PROBE_KEEPS_BLOCKS or None.

    Probe mode recompiles the working copy's source and times no saved state's frozen build
    (_look_refusal), so every request with a version_id is ruled out, whatever its source holds.
    A probe request is never marked, because its own refusals say why probe cannot run.

    For the working copy, a build that records no __sass__ blocks is left to the words that name
    every need, without a source read. That covers a __trace__ call, which no build counts.
    Where the record counts blocks, or ``compiled_out`` (set only when every block
    compiled out, with ``blocks`` then 0), probe mode's own source check decides
    (ktime_probe_op.kept_blocks), on the text and source name a probe capture would compile: a
    refusal rules probe out. A source it passes that keeps no __sass__ block (only __clk__ blocks,
    which it times as plain scopes) gets the default words. One that keeps blocks is
    PROBE_KEEPS_BLOCKS, because its probe build goes through inline SASS, which patches only the
    timed kernel's blocks and refuses a build whose timed kernel reaches none, and the record
    counts blocks per file, not per kernel. That holds where every block compiled out
    too, because the probe build adds its own -DKTP_* defines (probe.compile_probe), so a block
    an off branch removed from the kernel's build may be on in the probe build. A scan error the
    transform does not name (an InlineSassError) leaves the default words, which name every need.

    The record costs a stat and a memo lookup where the base gate has read the artifact's facts,
    else one facts read. A block working copy adds one read of its source file and its sha256,
    and one transform pass over a text the worker has not passed before (kept_blocks keeps each
    pass). A probe capture makes that pass at least twice (count_home's block count and each
    compile_probe), and the check takes none of the build lock, the build record or the cubin
    hash its source read takes (_bound_source)."""
    from ..ktime import preflight as _kpre
    if cap.opts.capture_mode == "probe":
        return None
    if cap.target.look is not None:
        return _kpre.PROBE_RULED_OUT
    from .run import inline_sass_block_count, inline_sass_compiled_out
    name = cap.target.name
    if inline_sass_block_count(cfg, name) <= 0 and inline_sass_compiled_out(cfg, name) <= 0:
        return None
    from ..inline_sass.errors import InlineSassError
    from . import ktime_probe_op as _probe_op
    try:
        kept = _probe_op.kept_blocks(
            cfg, name, _probe_op.source_name(cap.target.function, cap.args.symbol))
    except (KtimeError, OSError):          # its refusal, or a source it cannot read
        return _kpre.PROBE_RULED_OUT
    except InlineSassError:                # a rescan's error the transform does not name
        return None
    return _kpre.PROBE_KEEPS_BLOCKS if kept else None


def _prepare(cfg: _OpConfig, body: dict, opts: CaptureOptions, plan_only: bool,
             check: bool, base: Optional[_Capture] = None) -> _Capture:
    """Resolve the request into one capture, refusing in the order the phases run. ``base``:
    a capture already prepared, whose resolution (launch, plan, held cubin) and arguments this
    request shares, ``body`` being its resolved body (:func:`_picked_capture`). The arguments
    read neither the mode nor the points, and reading them again would read the cubin's
    signature again."""
    if base is None:
        target, body = _resolve_target(cfg, body, opts, plan_only, check)
    else:
        target = base.target
    shape = ktime_request.run_shape(body, opts.capture_mode)
    selection, body = _selection(cfg, target, body)
    timeout_s = ktime_request.dispatch_timeout(body, opts.capture_mode)
    entry_args = _arguments(cfg, target, body, check) if base is None else base.entry_args
    # this request's own lists: its blockers, and an import's [param_bytes] row, which
    # _gated_cubin appends to the signature in place (run/entry.py:apply_plan_param_bytes)
    args = replace(entry_args, args_spec=list(entry_args.args_spec), meta=list(entry_args.meta),
                   blockers=list(entry_args.blockers))
    cubin = _gated_cubin(cfg, target, args, shape.cooperative)
    # a probe capture recompiles the source and times only its __mark__ stores, never a SASS row's wait
    refusal = (None if opts.capture_mode == "probe" else
               long_function_refusal(cubin.gated, args.symbol, selection))
    if refusal is not None:
        if not check:
            raise Refusal(refusal)
        args.blockers.append(_arg_blocker(refusal))
    look, pid = target.look, target.held.patch_id
    stack_version = "frozen" if look is not None else f"p{pid}" if pid else "original"
    defines = look_measure.measured_defines(cfg, target.name, look)
    subject = {"name": target.name, "function": target.function, "symbol": args.symbol,
               "patch_id": pid, "stack_version": stack_version,
               "launch": cubin.launch, "launch_from": target.resolution.launch_from,
               "stored_launch": target.resolution.stored_used,
               **(defines or {}),
               **({"param_bytes": cubin.param_bytes} if cubin.param_bytes else {}),
               **({"cluster_injected": cubin.cluster_info["cluster"]}
                  if cubin.cluster_info else {}),
               **plan_reply_of(target.resolution), **launch_plan_reply(target.resolution),
               **plan_args_renamed(args.meta, args.plan_wire),
               **plan_versions.mismatch_reply(cfg, target.name, args.symbol, args.plan_wire,
                                              look, pid, cubin.launch, "ktime",
                                              launch_from=target.resolution.launch_from)}
    if not check:
        _dispatch_caps(args, opts, subject, plan_only)
    num_sms = _gpu_sm_count(target.gpu_type, subject, check, args.blockers,
                            exec_side=args.plan_wire.get("exec"), cooperative=shape.cooperative)
    planning = dict(arch=target.arch, grid=target.grid, block=target.block,
                    settle_ns=shape.settle_ns, wait_shape=opts.wait_shape, loops=shape.loops,
                    max_shards=shape.max_shards, exit_yield=opts.exit_yield, homes=opts.homes,
                    points=selection, quick=selection.quick,
                    max_registers=opts.max_registers, register_mode=opts.register_mode,
                    ur_capture=opts.ur_capture,
                    # the ring sits after the dynamic bytes
                    shmem=int(target.shmem), ring_bytes=opts.ring_bytes,
                    ring_storage=opts.ring_storage, ring_scope=opts.ring_scope,
                    cooperative=shape.cooperative,
                    # same-waves counts the grid's waves with it (D7), and it proves a
                    # cooperative grid co-resides
                    num_sms=num_sms,
                    readback_bytes=opts.readback_bytes,
                    # a body naming no latency leaves it to the default (direct.direct_latency)
                    latency=opts.latency if opts.latency_named else None,
                    timebase=opts.timebase, store_cache=opts.store_cache,
                    store_width=opts.store_width, capture_mode=opts.capture_mode,
                    log_overflow=opts.log_overflow, log_k=opts.log_k,
                    duration=shape.duration_shard)
    if opts.spill is not None:
        # D19: only a request that names it carries it; otherwise KTIME_SPILL decides
        planning["spill"] = opts.spill
    if opts.dual_copy != "auto":
        # D18: the serve's direct capture plans the single copy (ktime_request.serve_dual_copy)
        planning["dual_copy"] = opts.dual_copy
    if opts.schedule is not None:
        # only a request that names another value than the default carries it (never a
        # hang capture's, ktime_request.capture_options); otherwise the driver's schedule.DEFAULT
        planning["schedule"] = opts.schedule
    time_bench, time_note = _timed.bench_and_note(opts.time, args.plan_wire)
    return _Capture(body=body, opts=opts, shape=shape, timeout_s=timeout_s, target=target,
                    args=args, cubin=cubin, stack_version=stack_version, defines=defines,
                    subject=subject, planning=planning, vouched=_vouch(cfg, target, cubin),
                    time_bench=time_bench, time_note=time_note, entry_args=entry_args)


def _resolve_target(cfg: _OpConfig, body: dict, opts: CaptureOptions, plan_only: bool,
                    check: bool) -> Tuple[_Target, dict]:
    """``(target, body)``: the artifact, its measured cubin and the resolved launch."""
    name = checked(*_req_name(body))
    # `version_id` times a saved state's frozen cubin; the working copy stays as is
    look = checked(*look_measure.resolve(cfg, name, body))
    raise_refusal(_look_refusal(look, body, opts.capture_mode))
    from .run import acquire_capture_subject
    held = checked(*acquire_capture_subject(cfg, name, body, verb="ktime", look=look))
    elf_arch = cubin_arch(held.path)
    arch = engine_arch(elf_arch)
    if arch is None:
        raise Refusal((200, {
            "ok": False, "stage": "ktime", "code": "ktime_arch", "name": name,
            "error": f"ktime times the fleet's arches only ({', '.join(KTIME_ARCHES)}); "
                     f"this cubin is {elf_arch or 'unreadable'}. "
                     "Recompile for one of them and pick its GPU"}))
    if opts.capture_mode == "hang":
        # before the build, whose GPU boot starts beside it (_instrumented_build)
        from ..ktime.hang import kit as _hang_kit
        try:
            _hang_kit.refuse_arch(arch)
        except KtimeError as e:
            raise Refusal((200, {"ok": False, "stage": "ktime", "code": e.code, "name": name,
                                 "error": str(e), "detail": e.detail}))
    use_stored = bool_arg(body, "stored_launch", "'stored_launch' must be a boolean or absent",
                          default=True)
    prefetch = ktime_prefetch.prefetch_decode(held.path)
    with stages.span("resolve_launch"):
        # A measure from look (version_id), a check included, evaluates no plan and refuses a stale one
        # below, and a run evaluates a stale one in place. Any other check evaluates a stale TOML
        # plan alone, as a run would, so it binds what the run will launch; a plan it leaves unevaluated
        # is a plan_unevaluated blocker (plan_blockers), or for an imported kernel whose import record
        # reads a 409 in the blocker's words (imported_plan_refusal)
        from .plan_lookup import EVALUATE_TOML
        evaluate = False if look is not None else EVALUATE_TOML if check else True
        res = checked(*resolve_launch(cfg, name, body, verb="ktime", use_stored=use_stored,
                                      evaluate_plan=evaluate))
    if look is not None:
        raise_refusal(look_measure.plan_refusal(res, name, body.get("function")))
    body = res.body
    with stages.span("gpu_type"):
        gpu_type = checked(*validated_gpu_type(body, cfg, cubin_path=held.path))
    # a check and a plan_only use no GPU, and an earlier version is not this plan's
    if not look_measure.earlier(cfg, name, look) and not check and not plan_only:
        from .run.gpu import gpu_arch_lock_refusal
        raise_refusal(gpu_arch_lock_refusal(gpu_type, (res.plan or {}).get("allowed_arches")))
    from .staleness import refusal as freshness_refusal
    raise_refusal(freshness_refusal(cfg, "ktime", dict(body, name=name, gpu_type=gpu_type)))
    grid, block, shmem = launch_dims(name, body, res, gpu_type, cfg=cfg)
    function = body.get("function")
    if not isinstance(function, str) or not function:
        raise Refusal(req400("missing 'function' (the kernel symbol to time)"))
    return _Target(name=name, function=function, look=look, held=held, arch=arch,
                   resolution=res, gpu_type=gpu_type, grid=grid, block=block, shmem=shmem,
                   prefetch=prefetch), body


def _look_refusal(look, body: dict, capture_mode: str) -> Optional[Reply]:
    """What a saved state's frozen build cannot be timed with."""
    if look is None:
        return None
    if capture_mode == "probe":
        return req400("capture_mode \"probe\" recompiles the working copy's source, "
                       "so it cannot time a saved state's frozen build: omit "
                       "capture_mode (the SASS-level capture times the frozen "
                       "cubin), or " + look_measure.INSTEAD)
    pts = body.get("points") if isinstance(body.get("points"), dict) else {}
    if pts.get("marks") or pts.get("sass_blocks"):
        return req400("points.marks and points.sass_blocks are resolved on "
                       "the working copy's build: a saved state is timed "
                       "without them (" + look_measure.INSTEAD + ")")
    return None


def _selection(cfg: _OpConfig, target: _Target, body: dict):
    """``(selection, body)``: points.sass_blocks and points.marks expand to explicit spans on THIS
    build (each comes back timed or with its reason), then the points parse."""
    from .ktime_blocks import expand_served as _expand_blocks, mark_served
    from .ktime_marks import expand_request as _expand_marks
    held = target.held
    body, why, served = _expand_blocks(cfg, target.name, body, held.path,
                                       patches=held.patches, pid=held.patch_id)
    if why is None:
        body, why, _marks = _expand_marks(cfg, target.name, body, held.path,
                                          patches=held.patches, pid=held.patch_id)
    if why is not None:
        raise Refusal(selection_400(why, name=target.name))
    selection = checked(*ktime_request.validate_selection(body))
    # the spans the expansion found to be this build's own __sass__ code may earn the
    # NOP workaround; a request's own spans never do
    return mark_served(selection, served), body


def _arguments(cfg: _OpConfig, target: _Target, body: dict, check: bool) -> _Arguments:
    """The kernel's arguments, inputs and plan layers.

    A check lists an argument refusal with the rest; an argument set it cannot resolve is checked
    as no arguments (the cubin's checks do not need them).
    """
    from .run import serve_entry_args
    from . import import_verbs as _iv
    name, function, res = target.name, target.function, target.resolution
    grid, block = target.grid, target.block
    blockers: list = []
    nthreads = (grid[0] * grid[1] * grid[2] * block[0] * block[1] * block[2])
    with stages.span("entry_args"):
        entry, symbol, args_spec, meta, _dims = checked(*serve_entry_args(
            cfg, name, target.held.base, function, nthreads, body.get("dims"),
            stage="ktime"))
    plan_wire = res.plan or {}
    # an imported kernel's [param_bytes] plan (docs/IMPORT_BINARY.md §8.8)
    rows = _iv.plan_rows(cfg, name, function, entry, args_spec, meta, plan_wire, verb="ktime")
    refusal = rows[2]
    code = refusal[1].get("code") if check and res.plan_pending and refusal is not None else None
    if code == "tensor_map_unbound":
        # the plan left unevaluated binds its tensor maps only once evaluated: its plan_unevaluated blocker
        # (plan_blockers) stands for this refusal, which the signature alone gives (a check launches nothing from
        # a plan it left unevaluated), and the signature's rows are checked
        rows = (args_spec, meta, None)
    elif code == "imported_needs_launch":
        # an imported kernel has no rows but its plan's captured parameter buffer, so the plan left unevaluated
        # stops the check, with that plan's cause and fix
        rows = (None, None, imported_plan_refusal(res, name, function))
    args_spec, meta = checked(*rows)
    def before_layers(spec, params):
        if target.look is not None and not entry.get("import"):
            raise_refusal(look_measure.signature_refusal(target.look, cfg, name, entry, symbol,
                                                         function, spec, params,
                                                         plan_wire.get("expected")))
        _apply_ktime_compare(spec, plan_wire)
    # The base and every shard use the ordinary run_cubin builder: user placement holds, and the
    # appended clock buffer stays in the ordinary output arena. A check lists a refusal among its
    # blockers, and a run refuses with it.
    step = checked(*launch_arguments(
        cfg, args_spec, meta, verb="ktime", args=body.get("args"), inp=body.get("input"),
        plan=plan_wire, layers=getattr(res, "input_layers", None), after_inputs=before_layers,
        collect=(lambda err: blockers.append(_arg_blocker(err))) if check else None))
    return _Arguments(entry=entry, symbol=symbol, args_spec=step.spec, meta=step.meta,
                      inputs=step.inputs, plan_wire=plan_wire, pack_note=step.pack_note,
                      blockers=blockers)


def _apply_ktime_compare(args_spec: list, plan_wire: dict) -> None:
    """Mark the buffers the plan's ``ktime_compare`` names, refusing one that is no buffer."""
    from ..sasspatch import ktime_compare_error
    for pi, indices in (plan_wire.get("ktime_compare") or {}).items():
        try:
            i = int(pi)
        except (TypeError, ValueError):
            raise Refusal(req400(f"ktime_compare[{pi!r}]: not a buffer parameter"))
        if not 0 <= i < len(args_spec) or args_spec[i].get("kind") != "buffer":
            raise Refusal(req400(f"ktime_compare[{pi}]: not a buffer parameter"))
        why = ktime_compare_error(indices, args_spec[i]["count"], args_spec[i].get("read_back", 0))
        if why:
            raise Refusal(req400(f"args[{pi}]: {why}"))
        args_spec[i]["ktime_compare"] = list(indices)


def _gated_cubin(cfg: _OpConfig, target: _Target, args: _Arguments, cooperative: bool) -> _Cubin:
    """The gated bytes, the captured parameter buffer checked against them, and the plan's
    cluster (§8.7) applied as the dispatch would, so the ring's rank base reads it too."""
    from .run import read_capture_subject
    from . import import_verbs as _iv
    held, grid, block = target.held, target.grid, target.block
    gated = checked(*read_capture_subject(held, verb="ktime"))
    # the captured parameter buffer goes last, checked against the gated bytes, never a re-read
    err, pb_block = _iv.param_bytes_row(
        cfg, target.name, args.symbol, args.entry, args.args_spec, args.meta, args.plan_wire,
        cubin=gated, judged=held.judged, grid=grid, block=block, shmem=target.shmem,
        cooperative=cooperative)
    raise_refusal(err)
    cluster = checked(*_iv.plan_cluster(args.plan_wire, grid, cooperative))
    dispatched, cluster_info = checked(*_iv.cluster_cubin(gated, args.symbol, cluster, grid))
    launch = {"grid": list(grid), "block": list(block), "shmem": target.shmem}
    if "gpu_count" in args.plan_wire:
        launch["gpu_count"] = args.plan_wire["gpu_count"]
    if "multi_gpu" in args.plan_wire:
        launch["multi_gpu"] = args.plan_wire["multi_gpu"]
    if "exec" in args.plan_wire:
        launch["exec"] = dict(args.plan_wire["exec"])
    if cooperative:
        launch["cooperative"] = True
    if cluster is not None:
        launch["cluster"] = cluster
    if args.plan_wire.get("launch_attrs"):
        launch["launch_attrs"] = dict(args.plan_wire["launch_attrs"])
    return _Cubin(gated=gated, dispatched=dispatched, param_bytes=pb_block,
                  cluster_info=cluster_info, launch=launch)


def long_function_refusal(gated: bytes, symbol: str, selection) -> Optional[Reply]:
    """A long function's Warp timeline times sections of it, or no waits (only entry, exit and the
    request's own marks, blocks and named rows: Markers only, SASS blocks and the lifetime mode), never every
    wait of every row (serve/long_function.py). An anchor at every loop exit is a wait the whole function
    over, so it counts as waits."""
    rows, most = long_function.function_rows(gated, symbol), long_function.LONG_FUNCTION_ROWS
    no_waits = set(selection.kinds) <= set(_select.ALWAYS_KINDS) and not selection.anchors.loop_exits
    if rows is None or rows <= most or no_waits:
        return None
    subject = "this function"
    if selection.sections:
        from ..ktime import plan
        # the decode planning reads back from the nvdisasm store (ktime_prefetch warms it)
        fn = plan.function_rows(gated, symbol)
        try:
            spans = _select.resolve_sections(selection.sections, fn.addrs, fn.labels, len(fn.texts))
        except KtimeError:
            return None                 # the planner refuses a section that names no row, in its own words
        rows, subject = sum(hi - lo + 1 for lo, hi in spans), "this selection"
        if rows <= most:
            return None
    return long_function.needs_section(
        rows, subject, "the Warp timeline",
        f"send points.sections of at most {most:,} rows together, or points.kinds: [] with "
        "points.marks (entry, exits and your marks; no waits)")


def _dispatch_caps(args: _Arguments, opts: CaptureOptions, subject: dict, plan_only: bool):
    """What the dispatch would refuse, before any planning: the worker's per-launch buffer cap
    (ktime adds one buffer) and the expansion cap on a sha-less generated fill."""
    from ..ktime import runner as _runner
    names = [m.get("name") for m in args.meta or () if isinstance(m, dict)] or None
    for pre in (_runner.buffer_cap_refusal(args.args_spec, gpu_state=opts.gpu_state),
                _runner.kernel_params_cap_refusal(args.args_spec),
                _runner.expand_refusal(args.args_spec, names=names)):
        if pre is not None:
            raise Refusal((200, {**subject, "ok": False,
                                 "stage": "ktime-plan" if plan_only else "ktime",
                                 "code": pre.code, "error": str(pre),
                                 "detail": pre.detail, "elapsed_ms": 0}))


def _gpu_sm_count(gpu_type, subject: dict, check: bool, blockers: list, exec_side=None,
                  cooperative: bool = False):
    """The GPU's SM count; an unknown count refuses only for a cooperative launch under a plan's
    [exec].

    One locality domain's residency proof needs that domain's SM count: "unknown" skips the proof
    and the full GPU's count proves the wrong thing. The serve has already resolved the grid to
    numbers, so under [exec] the count feeds only the cooperative proof, and a launch that is not
    cooperative runs without it.
    """
    with stages.span("gpu_catalog"):
        num_sms, why = num_sms_for(gpu_type, exec_side=exec_side, residency=True)
    if num_sms is None and exec_side is not None and cooperative:
        refusal = (409, {**subject, "ok": False, "stage": "exec-side", "code": "exec_side_num_sms",
                         "error": why, "elapsed_ms": 0})
        if not check:
            raise Refusal(refusal)
        blockers.append(_arg_blocker(refusal))
    return num_sms


def _vouch(cfg: _OpConfig, target: _Target, cubin: _Cubin) -> bool:
    """Vouch for the bytes ktime times as the waiver's original: a source's base build, or an
    inline SASS patch whose own gates passed (``_gated_inline_chain``). Nothing vouches for
    another patch, a saved state of a patch, or an import."""
    look = getattr(target, "look", None)
    if look is not None and (getattr(look, "art", None) or {}).get("cubin_variant") is not None:
        return False
    pid = target.held.patch_id
    if pid:
        # the records as they are now, which a deferred verification may have settled since the
        # request read them; the patch's own bytes, since a plan's cluster injected after the
        # gate changes only the container
        from ..patch_stack import _load_patches
        if not _gated_inline_chain(_load_patches(cfg.workdir, target.name), pid, cubin.gated):
            return False
    from .import_ops import is_imported as _is_imported
    if _is_imported(cfg, target.name) is not None:
        return False
    _pristine.vouch(cubin.dispatched)
    return True


def _gated_inline_chain(patches: dict, top: int, gated: bytes) -> bool:
    """Is patch ``top`` of the stack ``patches``, and every patch it is based on, an inline SASS
    build whose gates passed (verification passed, no unverified schedule, a mode inside the
    timing contract), with ``top``'s bytes the ``gated`` ones? Each such patch's own waiver tied
    every pair the verifier flags in it to ptxas's build, so a pair the instrumented kernel shares
    with the patch, covered no worse, is no less safe than running the patch
    (docs/KTIME_PLAN.md D7)."""
    import hashlib
    from ..inline_sass.syntax import BELOW_CONTRACT_MODES
    records = (patches or {}).get("patches") or {}
    pid, seen = top, set()
    while pid:
        rec = records.get(str(pid))
        if pid in seen or not isinstance(rec, dict):
            return False
        seen.add(pid)
        if (rec.get("kind") != "inline-sass" or rec.get("verification") != "passed"
                or rec.get("invalidated") or rec.get("unverified_schedule")
                or rec.get("mode") in BELOW_CONTRACT_MODES):
            return False
        if pid == top and rec.get("sha256") != hashlib.sha256(gated).hexdigest():
            return False
        pid = rec.get("based_on")
    return True


# ---------------------------------------------------------------------------------------------
# A check and a plan preview: no build, no GPU


def _check_reply(cfg: _OpConfig, cap: _Capture, *, started: float,
                 full: bool = False, fallback: Optional[dict] = None) -> Tuple[int, dict]:
    """``ktime {check: true}``: the blockers one decode of the rows shows, CPU only, in seconds
    (the fast check; its ``cut`` names the rest); ``check: "full"`` adds the structural facts,
    liveness, census and the planner, bounded. ``fallback``: the mode the serve picked for a
    request that left the choice open (:func:`_picked_capture`), which the reply says as a
    capture's does.

    ``ok`` false is the op's refusal shape (code ``ktime_check_blocked``) with every blocker in
    ``blockers``; the check's target counts from the op's start, its evaluation of a stale TOML
    plan included (``plan_evaluated_note`` says it made one).
    """
    from ..ktime import check as _kcheck
    from ..ktime import preflight as _kpre
    target, args = cap.target, cap.args
    blockers = plan_blockers(target.resolution, target.name, target.function) + list(args.blockers)
    blockers += (_deployment_blockers(target.gpu_type, target.held.path,
                                      target.resolution.launch_from)
                 + _fill_blockers(cfg, args.inputs, target.gpu_type))
    t0 = time.monotonic()
    stages.progress("checking", "every blocker at once (no build, no GPU)")
    ktime_prefetch.join_prefetch(target.prefetch)
    state = _kpre.probe_capability()
    if state[0] == _kpre.PROBE_YES and not _source_exists(cfg, target.name):
        state = (_kpre.PROBE_NO, "this artifact has no source to recompile (probe mode "
                                  "builds from source)")

    def probe_plan():
        """The probe capture's own plan (no compile, no GPU): a refusal raises."""
        _probe_dry_run(cfg, cap)
    # the check's planner sizes a narrowed record beside the outputs, as the run's does
    with _kcheck.outputs_room(_check_count(cap)):
        result = _kcheck.run_check(cap.cubin.dispatched, args.symbol, planning=cap.planning,
                                   args_spec=args.args_spec, meta=args.meta,
                                   gpu_state=cap.opts.gpu_state, vouched=cap.vouched,
                                   probe_state=state, extra_blockers=blockers,
                                   probe_plan=(probe_plan if cap.opts.capture_mode == "probe"
                                               else None),
                                   line_of=_user_lines(cfg, target.name, args.symbol,
                                                       target.look),
                                   started=started, fast=not full)
    stages.phase_end()
    out = {**cap.subject, "ok": bool(result["ok"]), "stage": "ktime-check", **result,
           "elapsed_ms": _ms(t0), **({"capture_fallback": fallback} if fallback else {})}
    if not result["ok"]:
        out["code"] = "ktime_check_blocked"
        out["error"] = result["summary"]
    note = plan_evaluated_note(target.resolution)
    if note:
        out["plan_evaluated_note"] = note
    out["hint"] = ("blockers[] lists every blocker with its rows (idx and pc as "
                   "sass_deps and sass_provenance take them, and the C++ file and line); "
                   "suggest.request is a ktime request to copy; "
                   + ("estimate says what a real run would build" if full else
                      'check: "full" adds the register wall, ptxas\'s own schedule and the '
                      "planner's estimate"))
    return 200, out


def _probe_dry_run(cfg: _OpConfig, cap: _Capture):
    from . import ktime_probe_op as _probe_op
    target = cap.target
    return _probe_op.dry_plan(cfg, target.name,
                              _probe_op.source_name(target.function, cap.args.symbol),
                              target.grid, target.block, cap.opts.probe_req, target.arch,
                              cap.opts.readback_bytes, held=target.held.judged,
                              original=(cap.cubin.dispatched, cap.args.symbol,
                                        cap.cubin.launch))


def _readback_floor(cap: _Capture, plan_only: bool):
    """``(refusal, count)``: the one count of the read-back budget's two shares from the request
    alone (``check.preplan_refusal``).

    A run that cannot fit refuses before any planning, naming the share that is over, not after
    the shard builds; a preview still shows its plan, with the refusal attached.
    """
    if cap.opts.capture_mode not in _COUNTED_MODES:
        return None, None, None
    from ..ktime import check as _kcheck
    count = cut = None

    def counted():
        return _kcheck.preplan_refusal(cap.args.args_spec, cap.planning,
                                       gpu_state=cap.opts.gpu_state)
    try:
        floor, count = counted()
        if _outputs_over(count):
            cut = _outputs_cut(cap, _inline_record_floor(count))
            if cut is not None:
                floor, count = counted()
            # a refusal before planning is certain: the outputs alone, never with the record's
            # lower bound, which a larger real record riding the volume does not need
            if _outputs_over(count, with_record=False):
                floor = _whole_outputs_refusal(floor, count)
    except KtimeError as e:          # the GPU-state record's own refusal
        floor = e
    if floor is not None and not plan_only:
        raise Refusal((200, {**cap.subject, "ok": False, "stage": "ktime", "code": floor.code,
                             "error": str(floor), **short_of(floor, cap.target.arch),
                             "detail": floor.detail, "elapsed_ms": 0}))
    return floor, count, cut


# the capture modes whose runs go through runner.run_build, which the read-back count counts
_COUNTED_MODES = ("detailed", "lifetime", "direct", "counters")
# the read-back count's shares that are the kernel's own outputs (check.budget_count)
_OUTPUTS_OVER = ("largest_output", "outputs")


def _outputs_over(count: Optional[dict], with_record: bool = True) -> bool:
    """Whether the outputs need cutting before the plan: their share is over the budget, or the
    share the build will meet, with the least clock record that rides inline beside it, is over
    it (``outputs_bytes_expected``: a direct capture reads them back once more for its duration
    control, which the one instrumented cubin of the count before planning leaves out, and the
    plan was then refused for outputs nobody had cut). A record that rides its volume is weighed
    alone, so outputs that exactly fit stay whole: a cut output is compared by its head only.
    ``with_record`` False: the outputs alone, the certain test a refusal uses."""
    count = count or {}
    budget = count.get("budget_bytes")
    need = int(count.get("outputs_bytes_expected") or 0) + (
        (_inline_record_floor(count) or 0) if with_record else 0)
    return count.get("over") in _OUTPUTS_OVER or bool(budget and need > int(budget))


def _inline_record_floor(count: Optional[dict]) -> Optional[int]:
    """The fewest bytes the clock record will take beside the outputs, which the outputs cut must
    leave it: a direct capture's lower bound (``check.preplan_refusal``), where it rides inline
    (a record past the worker's inline cliff rides its volume and is weighed alone); else None,
    as for a record over the budget on its own, which no outputs cut makes fit (the record's
    refusal names fewer warps)."""
    count = count or {}
    least, cliff, budget = count.get("record_max_bytes"), count.get("record_cliff"), count.get("budget_bytes")
    if not least or (cliff is not None and int(least) > int(cliff)) or (budget and int(least) >= int(budget)):
        return None
    return int(least)


def _check_count(cap: _Capture) -> Optional[dict]:
    """The read-back count a run of ``cap`` plans with (``check.preplan_refusal``, which
    :func:`_readback_floor` calls), for ``ktime {check: true}``: never a refusal, and None where
    the run would first cut the outputs (``_outputs_cut``), which a check does not do. There the
    check's own readback blockers name the outputs, and its planner takes the whole budget."""
    if cap.opts.capture_mode not in _COUNTED_MODES:
        return None
    from ..ktime import check as _kcheck
    try:
        count = _kcheck.preplan_refusal(cap.args.args_spec, cap.planning,
                                        gpu_state=cap.opts.gpu_state)[1]
    except KtimeError:               # the GPU-state record's own refusal: a check blocker
        return None
    return None if _outputs_over(count) else count


def _outputs_cut(cap: _Capture, record_floor: Optional[int] = None) -> Optional[dict]:
    """Cut, in place, the readback of the kernel's buffers until it is half of what the read-back
    budget has left beside the outputs that stay whole, the inputs first (launch/args.py
    cut_readback) -> ``readback_cut``'s fields and words (serve/run/readback.py cut_of), or None
    when nothing was cut. The other half is the clock records': their size is the plan's to say,
    and outputs cut to the whole budget, or to leave the least record its room, left the real
    one none. ``record_floor``: the least record the count knows (:func:`_inline_record_floor`),
    which the records' half never falls below. The words say how a cut output is compared.

    The numeric gate judges what every launch brought back: equal whole-buffer digests close a
    buffer whatever its tolerance, and a tolerance-compared buffer whose digests differ is judged
    on the values that came back and named head-only (output_gate.numeric_gate), which the
    timeline's outputs chip says. So a cut window leaves no verdict wrong. A packed member, a
    ktime_compare selection and a measured page_side table keep their readback."""
    from .. import abi, page_side
    from ..ktime import check as _kcheck
    from ..launch.args import cut_readback
    from .run.readback import cut_of
    spec, meta = cap.args.args_spec, cap.args.meta
    movable = [pi for pi, a in enumerate(spec)
               if isinstance(a, dict) and a.get("kind") == "buffer"
               and not isinstance(a.get("pack"), dict) and "ktime_compare" not in a
               and not page_side.is_table(a) and int(a.get("read_back") or 0) > 0]
    if not movable:
        return None
    rb = cap.opts.readback_bytes
    # a direct capture's instrumented cubins are known before its plan: its shard and its
    # duration control (check.preplan_refusal's outputs_bytes_expected)
    cubins = 2 if cap.opts.capture_mode == "direct" and cap.planning.get("duration", True) else 1

    def counted(args: list) -> dict:
        return _kcheck.budget_count(args, arch=cap.planning["arch"],
                                    gpu_state=cap.opts.gpu_state, readback_bytes=rb,
                                    shards=cubins, dispatch=False)
    whole = counted([dict(a, read_back=0) if pi in movable else a for pi, a in enumerate(spec)])
    most = (int(whole["outputs_bytes"]) + int(whole["budget_bytes"])) // 2
    if record_floor:
        most = max(int(whole["outputs_bytes"]), min(most, int(whole["budget_bytes"]) - record_floor))

    def over() -> bool:
        count = counted(spec)
        return count["over"] in _OUTPUTS_OVER or int(count["outputs_bytes"]) > most
    with abi.readback_budget(rb):
        cut_readback(spec, meta, over, movable=movable)
        cut = cut_of(spec, meta)
    if cut and cut.get("outputs") is not None:
        cut["words"] = (cut["words"] + " A cut output is compared on the values kept and on its "
                        "whole buffer's digest, so a difference within its tolerance only in the "
                        "values not kept fails the comparison.").strip()
    return cut


def _whole_outputs_refusal(floor: Optional[KtimeError], count: dict) -> KtimeError:
    """The outputs' share still past the budget once every buffer that can be cut is (packed
    members and ktime_compare selections keep their readback), the duration control's read of
    them included. The same refusal (``floor``, None where only that read is past it), in plain
    words that name the Warp timeline's Capture buffer setting."""
    from .run.base import size_text
    outputs = max(int(count["outputs_bytes"]), int(count.get("outputs_bytes_expected") or 0))
    need = max(outputs, int(count.get("need_bytes") or 0))
    floor = floor or KtimeError("ktime_no_budget", "", dict(count, over="outputs"))
    floor.detail = dict(floor.detail or {}, need_bytes=need, fits=False)
    room = next((n for n in (8, 16, 32, 64, 128, 256) if n << 20 >= need), None)
    words = (f"The values the check must still read back, with every buffer cut that can be, "
             f"come to {size_text(outputs)}, over the "
             f"{size_text(int(count['budget_bytes']))} a run brings back. "
             + (f"Pick a Capture buffer of {room} MiB or more in the Warp timeline's settings."
                if room else "Read back fewer of their values in the launch plan."))
    return KtimeError(floor.code, words, floor.detail)


def _joined(*cuts) -> Optional[dict]:
    """One ``readback_cut`` of the warps a capture recorded and the outputs it kept, its words
    in that order."""
    cuts = [c for c in cuts if c]
    if not cuts:
        return None
    out: dict = {}
    for c in cuts:
        out.update(c)
    out["words"] = " ".join(c["words"] for c in cuts if c.get("words"))
    return out


def _outputs_counted(cap: _Capture):
    """The planner's view of the outputs' share and the record cliff the count found."""
    from ..ktime import check as _kcheck
    return _kcheck.outputs_room(cap.readback_count)


def _memo_material(cubin: bytes, cap: _Capture) -> Optional[dict]:
    """The build memo's key for this capture: the planning and the inputs of the after-plan check
    every build here runs (memo.plan_checks), one key for a preview's plan and the run's build."""
    return _memo.key_material(cubin, cap.args.symbol, cap.planning,
                              _memo.plan_checks(cap.args.args_spec, cap.target.arch,
                                                cap.opts.gpu_state, cap.opts.readback_bytes))


def _plan_preview(cfg: _OpConfig, cap: _Capture, run_refusal) -> Reply:
    """``plan_only``: the plan a run would build; the attempt memo keeps it, so the run after
    this preview does not plan again."""
    from ..ktime import driver as _driver
    target, args = cap.target, cap.args
    t0 = time.monotonic()
    if cap.opts.capture_mode == "probe":
        try:
            return 200, {**cap.subject, "ok": True, "stage": "ktime-plan",
                         "elapsed_ms": _ms(t0), "plan": _probe_dry_run(cfg, cap)}
        except KtimeError as e:
            hint = path_hint(cfg, target.name, cap.body, e)
            return 200, {**cap.subject, "ok": False, "stage": "ktime-plan", "code": e.code,
                         "error": str(e), **short_of(e, target.arch), "detail": e.detail,
                         **({"hint": hint} if hint else {}), "elapsed_ms": _ms(t0)}
    cubin = cap.cubin.dispatched
    try:
        ktime_prefetch.join_prefetch(target.prefetch)
        with _memo.attempt(_memo.memo_dir(cfg.workdir), _memo_material(cubin, cap),
                           args.symbol), _outputs_counted(cap):
            prepared = _memo.attempt_plan(
                None, lambda: _driver.plan_instrumentation(
                    cubin, args.symbol, **cap.planning), cubin=cubin)
    except (KtimeError, budget_clock.ToolFailure) as e:
        status = 400 if e.code == "ktime_selection" else 200
        hint = path_hint(cfg, target.name, cap.body, e)
        words, detail = refusal_rows(str(e), e.detail, cubin, args.symbol,
                                     _user_lines(cfg, target.name, args.symbol, target.look))
        return status, {**cap.subject, "ok": False, "stage": "ktime-plan", "code": e.code,
                        "error": words, **short_of(e, target.arch), "detail": detail,
                        **({"hint": hint} if hint else {}),
                        # a refusal of the direct capture a ring fell back to says whose it is
                        **({"capture_fallback": cap.capture_fallback}
                           if cap.capture_fallback else {}),
                        "elapsed_ms": _ms(t0)}
    payload = {**cap.subject, "ok": True, "stage": "ktime-plan", "elapsed_ms": _ms(t0),
               "plan": prepared.summary()}
    if cap.opts.capture_mode in _COUNTED_MODES:
        # the read-back budget's two shares at this plan
        payload["plan"]["readback"] = readback_shares_of(
            args.args_spec, target.arch, cap.opts.gpu_state, cap.opts.readback_bytes,
            plan=prepared, raised=cap.budget_raised)
    if run_refusal is not None:
        payload["run_refusal"] = {"code": run_refusal.code, "error": str(run_refusal),
                                  **short_of(run_refusal, target.arch),
                                  "detail": run_refusal.detail}
        payload["plan"].setdefault("warnings", []).insert(
            0, f"a run of this plan refuses before any build: {run_refusal}")
    if args.pack_note:
        payload["pack_note"] = args.pack_note
    if cap.capture_fallback:
        # what this plan keeps: the mbarrier pick whose waits the plan could not ring says so
        from ..ktime.driver import modepick
        payload["capture_fallback"] = modepick.planned_note(cap.capture_fallback, payload["plan"])
    return 200, payload


# ---------------------------------------------------------------------------------------------
# A GPU run: build (or load), dispatch, record shards, persist


def _boundary_check(cap: _Capture) -> None:
    """Before the build: no boundary, a GPU it cannot run, or a cubin that GPU cannot load."""
    ok, why = _mcp.configured()
    if not ok:
        why, hint = kbox_client.unconfigured_words(why)
        raise Refusal((200, {**cap.subject, "ok": False, "stage": "mcp-config",
                             "error": "/api/ktime runs on a GPU through the KernelBox MCP "
                                      f"boundary, which is not configured: {why}",
                             "hint": hint}))
    gpu_type = cap.target.gpu_type
    why = kbox_client.gpu_type_refusal(gpu_type)
    if why is not None:
        raise Refusal((200, {**cap.subject, "ok": False, "stage": "gpu-type",
                             "code": "gpu_type_not_selectable", "error": why}))
    from .run import name_the_pin, preflight_refusal
    pre = name_the_pin(preflight_refusal(gpu_type, cap.target.held.path),
                        cap.target.resolution.launch_from)
    if pre is not None:
        raise Refusal((200, {**cap.subject, **pre, "code": "cubin_arch_mismatch"}))


@dataclass
class _Progress:
    """What a run has done so far; a refusal part-way reports it."""
    build_memo: dict = field(default_factory=lambda: {"hit": False, "key": None})
    build_ms: Optional[int] = None


@dataclass(frozen=True)
class _Measured:
    doc: dict
    build: object               # the instrumented build; None for a probe capture
    shard_rows: list
    run_ms: int
    record_ms: int
    timed: object = None        # the timed base launch (runner.TimedBase), when `time` asked


def _run_and_persist(cfg: _OpConfig, cap: _Capture, publication: dict, t_op: float) -> Reply:
    from .run import apply_sm_side
    target, args = cap.target, cap.args
    # resolved once: the runner copies these seeds into the base, every shard and every warm-up,
    # and a worker on another chip than the map's measures its own (_verified_sides checks it)
    with stages.span("sm_side"):
        err, sm_side_uuid = apply_sm_side(cfg, args.args_spec, args.meta, args.inputs,
                                           target.gpu_type, in_place=True)
    raise_refusal(err)
    art_dir = os.path.join(cfg.workdir, target.name)
    os.makedirs(art_dir, exist_ok=True)
    workdir = shard_patches.op_workdir(art_dir, "ktime", cap.body.get("keep_work", False))
    # the run id comes first: the shard cubins' file names in the document name its capture
    run_id = new_run_id()
    progress = _Progress()
    # the deadline refusal rebuilds its reply from the publication alone
    if cap.subject.get("launch_plan_mismatch"):
        publication["launch_plan_mismatch"] = cap.subject["launch_plan_mismatch"]
    capture = _probe_capture if cap.opts.capture_mode == "probe" else _sass_capture
    try:
        measured = capture(cfg, cap, workdir, run_id, sm_side_uuid, progress, publication)
    except (KtimeError, budget_clock.ToolFailure) as e:
        return _run_refusal(cfg, cap, e, progress, publication, t_op)
    finally:
        if not cap.body.get("keep_work"):
            shutil.rmtree(workdir, ignore_errors=True)
    return _persist(cfg, cap, measured, progress, run_id, publication, t_op)


def _probe_capture(cfg: _OpConfig, cap: _Capture, workdir: str, run_id: str, sm_side_uuid,
                   progress: _Progress, publication: dict) -> _Measured:
    """The source-level build: no SASS planner and no shards."""
    from . import ktime_probe_op as _probe_op
    target, opts = cap.target, cap.opts
    launches = []
    doc, progress.build_ms, run_ms = _probe_op.capture(
        cfg, name=target.name, function=target.function, symbol=cap.args.symbol,
        arch=target.arch, cubin_bytes=cap.cubin.dispatched, launch=cap.cubin.launch,
        args_spec=cap.args.args_spec, gpu_type=target.gpu_type, req=opts.probe_req or {},
        timeout_s=cap.timeout_s, readback_bytes=opts.readback_bytes,
        l2_start=opts.l2_start, workdir=workdir,
        # an sm_side map belongs to one board, so the overhead control must run there too
        board_bound=bool(sm_side_uuid),
        # the probe's source must be the one the timed base was built from
        held=target.held.judged, launches=launches)
    _verified_sides(cfg, cap, doc, sm_side_uuid, launches)
    budget_clock.left()
    publication.update(run_id=run_id, publication_state="partial")
    return _Measured(doc=doc, build=None, shard_rows=[], run_ms=run_ms, record_ms=0)


def _sass_capture(cfg: _OpConfig, cap: _Capture, workdir: str, run_id: str, sm_side_uuid,
                  progress: _Progress, publication: dict) -> _Measured:
    """The instrumented shards built (or loaded from the build memo), run beside the base, and
    kept as shard cubins."""
    from ..ktime import runner as _runner
    target, opts = cap.target, cap.opts
    # `time`: the base once more, timed, after the shards in the same dispatch
    timed = _runner.TimedBase(cap.time_bench) if cap.time_bench is not None else None
    launches = []
    t0 = time.monotonic()
    try:
        build = _instrumented_build(cfg, cap, workdir, progress)
        progress.build_ms = _ms(t0)
        from ..ktime import check as _kcheck
        shares = None
        if isinstance(getattr(build, "plan_summary", None), dict):
            # the read-back budget's two shares this run reads (a memo hit's too: the
            # args are this request's)
            shares = build.plan_summary["readback"] = readback_shares_of(
                cap.args.args_spec, target.arch, opts.gpu_state, opts.readback_bytes,
                build=build, raised=cap.budget_raised)
            _kcheck.outputs_for_sizing(build, cap.readback_count)
        t1 = time.monotonic()
        preboot.release()                  # the capture's own batch keeps the container now
        doc = _runner.run_build(build, cap.cubin.dispatched, cap.cubin.launch,
                                cap.args.args_spec, gpu_type=target.gpu_type,
                                eval_timeout_s=cap.timeout_s,
                                texts=build.facts.texts,
                                pcs=[build.facts.origin(i)
                                     for i in range(len(build.facts.texts))],
                                # past the default budget the dispatch runs under the ceiling
                                readback_bytes=_kcheck.run_budget(build, shares,
                                                                  opts.readback_bytes),
                                l2_start=opts.l2_start, gpu_state=opts.gpu_state,
                                **({"time_base": timed} if timed is not None else {}),
                                launches=launches)
    finally:
        preboot.finish()
    _verified_sides(cfg, cap, doc, sm_side_uuid, launches)
    budget_clock.left()
    run_ms = _ms(t1)
    publication.update(run_id=run_id, publication_state="partial")
    stages.progress("recording", "shard row ledgers")
    t2 = time.monotonic()
    if target.look is not None:
        # a saved state's listing is not the page's working listing, so it opens no shard
        shard_rows = [{"shard": sh.shard, "notes": [
            "measured from look: this shard's cubin is not kept"]}
            for sh in (getattr(build, "shards", None) or [])]
    else:
        shard_rows = shard_patches.shard_rows(build, run_id=run_id)
    return _Measured(doc=doc, build=build, shard_rows=shard_rows, run_ms=run_ms,
                     record_ms=_ms(t2), timed=timed)


def _instrumented_build(cfg: _OpConfig, cap: _Capture, workdir: str, progress: _Progress):
    """The build: its shard cubins with their row ledgers, loaded from the build memo when the
    same cubin, symbol, planning and tool chain built them before (no key, no memo)."""
    from ..ktime import driver as _driver
    from ..ktime import preflight as _kpre
    cubin, symbol = cap.cubin.dispatched, cap.args.symbol
    memo_dir = _memo.memo_dir(cfg.workdir)
    material = _memo_material(cubin, cap)
    loaded = _memo.load(memo_dir, material, workdir)
    if loaded is not None:
        progress.build_memo = {"hit": True, "key": loaded.key, "built_at": loaded.built_at}
        stages.progress("instrumenting",
                        f"{len(loaded.build.shards)} shard cubin(s) from the "
                        f"build memo (built {loaded.built_at})")
        stages.note(ktime_memo_hits=1)
        budget_clock.left()
        return loaded.build
    ktime_prefetch.join_prefetch(cap.target.prefetch)
    floor_at_plan = readback_at_plan(cap.args.args_spec, cap.target.arch, cap.opts.gpu_state,
                                     cap.opts.readback_bytes)
    # the attempt memo reuses the plan and shard builds an earlier attempt finished; a build made
    # past a crashed worker or a timed-out tool, or checked with other worker forms than its key
    # names, is not kept (_memo.building)
    with _memo.building(material) as transient, \
            _memo.attempt(memo_dir, material, symbol) as attempt_parts, \
            _kpre.after_plan(floor_at_plan), _outputs_counted(cap):
        progress.build_memo["attempt"] = attempt_parts      # the raw record, for a refusal
        preboot.start(cap.target.gpu_type)                  # the GPU's boot runs beside the build
        build = _driver.build_instrumented(cubin, symbol, workdir=workdir, **cap.planning)
    with stages.span("memo_store"):
        key = _memo.store(memo_dir, material, build, transient=transient)
    progress.build_memo = {"hit": False, "key": key, "stored": key is not None,
                           "off": material is None, **_attempt_words(attempt_parts)}
    if key is not None:
        # the whole build is memoized: its parts would only crowd the attempt store
        _memo.forget_attempt(attempt_parts)
    stages.note(ktime_memo_misses=1)
    return build


def _verified_sides(cfg: _OpConfig, cap: _Capture, doc: dict, sm_side_uuid,
                    launches: list) -> None:
    """Refuse a run any of whose ``launches`` (the runner's, smside_cache.launches) did not read
    its own chip's SM-side map, as run holds them (smside_ops.checked_capture); else name the
    side tables in the document (every launch measured and verified its own tables on its own
    buffers). A map measured in place becomes the args' bytes here, before _persist hashes the
    inputs, and the document's ``sm_side`` names the chip it was measured on, whose cached map
    ktime_sides joins the warps with."""
    from .run import page_side_in_effective
    inputs = cap.args.inputs
    err, entry = smside_ops.checked_capture(getattr(cfg, "data_dir", None), cap.target.gpu_type,
                                            sm_side_uuid, launches, cap.args.args_spec)
    raise_refusal(err)
    if entry is not None:
        doc["sm_side"] = {**entry, "params": [e["param"] for e in inputs
                                              if e.get("pattern") == "sm_side"]}
    if page_side_in_effective(inputs):
        doc["page_side"] = {
            "params": [e["param"] for e in inputs
                       if e.get("pattern") in ("page_side", "side_hash")],
            "per_launch": "run_provenance.launches[i].page_side"}


def _run_refusal(cfg: _OpConfig, cap: _Capture, e, progress: _Progress, publication: dict,
                 t_op: float) -> Reply:
    """A run the engine or a tool stopped: its rows in the user's terms, the phase it stopped
    in, and what a retry of the same request reuses."""
    phase = stages.current_phase()          # before it closes
    stages.phase_end()
    build_memo = progress.build_memo
    if isinstance(build_memo.get("attempt"), dict) and "reused" in build_memo["attempt"]:
        build_memo = {**{k: v for k, v in build_memo.items() if k != "attempt"},
                      **_attempt_words(build_memo["attempt"])}
    if e.code == "ktime_selection":
        # a point this kernel lacks, or one quick mode cannot fit: a bad request
        status, payload = selection_400(str(e))
        return status, {**cap.subject, **payload, "detail": e.detail, "build_memo": build_memo}
    target, symbol = cap.target, cap.args.symbol
    hint = path_hint(cfg, target.name, cap.body, e)
    words, detail = refusal_rows(str(e), e.detail, cap.cubin.dispatched, symbol,
                                 _user_lines(cfg, target.name, symbol, target.look))
    words, where = stopped_in(e, phase, words)
    retry = _retry_words(e, build_memo.get("attempt"))
    if retry:
        hint = f"{hint} {retry}" if hint else retry
    return 200, {**cap.subject, "ok": False, "stage": "ktime", "code": e.code,
                 "error": words, **short_of(e, target.arch), "detail": detail, **where,
                 **({"hint": hint} if hint else {}),
                 **({"capture_fallback": cap.capture_fallback} if cap.capture_fallback else {}),
                 "elapsed_ms": _ms(t_op), "build_ms": progress.build_ms,
                 "build_memo": build_memo, **publication}


def run_lens(cfg: _OpConfig, doc: dict) -> dict:
    """A new capture's lens, with its per-side rows from a cached sm_side map (ktime_sides.py)."""
    from .. import ktime_sides
    return ktime_sides.apply(lens_summary(doc), cfg.data_dir, doc)


def _persist(cfg: _OpConfig, cap: _Capture, measured: _Measured, progress: _Progress,
             run_id: str, publication: dict, t_op: float) -> Reply:
    """The run row and its ktime document (the run's capture) stored -> the run's reply."""
    stages.progress("persisting", "ktime document, run record")
    t3 = time.monotonic()
    target, doc = cap.target, measured.doc
    measured_fields = _stamp_document(cfg, cap, measured)
    version_id = (target.look.vid if target.look is not None
                  else artifact_version_id(cfg, target.name))
    # `time`: the timed base launch, stored as a timed run before the document names it
    base_run = (_timed.record(cfg, cap, measured.timed, ktime_run_id=run_id,
                              version_id=version_id, doc=doc)
                if measured.timed is not None else None)
    summary = run_lens(cfg, doc)
    from .run_digests import inputs_key as _inputs_key
    run_facts = {"launch": cap.cubin.launch, "gpu_type": target.gpu_type,
                 "capture_mode": cap.opts.capture_mode,
                 "inputs_key": _inputs_key(cap.args.args_spec),
                 "quick": bool(cap.body.get("quick", False))}
    # the kernel it timed is one of the facts, as in the row it stores
    apply_lifetime_note(summary, lifetime_note_of(ktime_rows(cfg, target.name, target.function),
                                                  run_id, {**run_facts, **_schedule_fields(doc)}))
    with stages.span("doc_dumps"):
        payload_bytes = json.dumps(doc, separators=(",", ":")).encode()
    stages.note(ktime_doc_bytes=len(payload_bytes), ktime_warps=len(doc.get("warps") or []))
    budget_clock.left()
    # The document is the run's capture item, published after the run that owns it. A deadline
    # before the capture lands keeps neither (items publish nothing past the budget, and the run is
    # taken back), and a run removed meanwhile keeps no capture, so the publication and the reply
    # name the document only once it is there (st.doc).
    with captures.run_capture(cfg.data_dir, run_id, captures.KTIME, kernel=target.name) as st:
        with stages.span("doc_write"):
            st.add(KTIME_DOC, payload_bytes)
        rel_file = st.ref(KTIME_DOC)
        budget_clock.left()
        stages.progress_update("run record")
        row = _run_row(cap, measured, progress, measured_fields, summary, run_facts, rel_file,
                       version_id, t_op)
        if (base_run or {}).get("run_id"):
            row["timed_run_id"] = base_run["run_id"]
        persist_run_record(cfg, row, run_id=run_id)
    kept = st.doc is not None
    if kept:
        publication["ktime_file"] = rel_file
        if any(r.get("cubin_file") for r in measured.shard_rows):
            shard_patches.keep_run_cubins(cfg, target.name, run_id,
                                          [sh.cubin for sh in measured.build.shards])
    stages.phase_end()
    payload = {**cap.subject, "ok": True, "stage": "ktime",
               "run_id": run_id, "version_id": version_id, **measured_fields,
               "gpu_type": target.gpu_type,
               "execution": doc.get("run_provenance") or {},
               "elapsed_ms": _ms(t_op), "build_ms": progress.build_ms,
               "run_ms": measured.run_ms, "record_ms": measured.record_ms,
               "persist_ms": _ms(t3), "build_memo": progress.build_memo,
               "ktime": doc, "summary": summary,
               **({"base_run": base_run} if base_run is not None else {}),
               **({"ktime_file": rel_file} if kept else
                  {"persisted": False, "persist_note": _NOT_KEPT}),
               "shard_patches": measured.shard_rows,
               **({"readback_cut": cap.readback_cut} if cap.readback_cut else {}),
               # the stored capture's own note, numbers included (_stamp_document)
               **({"capture_fallback": doc["capture_fallback"]} if cap.capture_fallback else {}),
               # private: _encoded_reply takes it off before any reply is formed
               "_ktime_doc_bytes": len(payload_bytes)}
    if cap.args.pack_note:
        payload["pack_note"] = cap.args.pack_note
    return 200, with_lens_warning(payload)


_NOT_KEPT = ("the run was removed before its document was kept (a delete of the kernel ran "
             "meanwhile), so nothing of this capture is stored: the reply holds it whole")


def _stamp_document(cfg: _OpConfig, cap: _Capture, measured: _Measured) -> dict:
    """The request's policy and the capture's identity written into its document, so an older
    capture is never re-read under a new default; -> the measured-build fields."""
    doc, opts, target, cubin = measured.doc, cap.opts, cap.target, cap.cubin
    pid = target.held.patch_id
    doc.update(kernel=target.function, wait_shape=opts.wait_shape, exit_yield=opts.exit_yield,
               capture_mode=opts.capture_mode,
               store_cache=("normal" if opts.capture_mode in LIFETIME_RECORD_MODES
                            else opts.store_cache),
               store_width=opts.store_width, homes=opts.homes, timebase=opts.timebase,
               settle_source=settle_source_of(cap.body, cap.shape.persistent),
               max_registers=opts.max_registers, register_mode=opts.register_mode,
               ur_capture=opts.ur_capture, latency=_latency_measured(cap),
               symbol=cap.args.symbol,
               launch=cubin.launch)
    if cubin.param_bytes:
        doc["param_bytes"] = cubin.param_bytes
    if cubin.cluster_info:
        doc["cluster_injected"] = cubin.cluster_info["cluster"]
    doc.update(gpu_type=target.gpu_type, num_sms=cap.planning.get("num_sms"), patch_id=pid,
               stack_version=cap.stack_version, artifact=target.name)
    # The arch's warp and CTA limits per SM are the activity graph's capacity, and an arch the table lacks adds none.
    doc.update(per_sm_limits(target.arch))
    # The gutter joins machine instructions, not a name or a patch number (p0 is reused after
    # every source build): exact pre-probe encodings identify a stored capture's listing. A probe
    # capture has no SASS listing of its own.
    build = measured.build
    if build is not None:
        doc["sass_identity"] = {
            "arch": target.arch,
            "instructions": [[addr, f"{ic:032x}"]
                             for addr, ic in zip(build.facts.addrs, build.facts.ics)],
        }
    if cap.args.pack_note:
        doc["pack_note"] = cap.args.pack_note
    if cap.readback_cut:
        doc["readback_cut"] = cap.readback_cut
    if cap.capture_fallback:
        # with this capture's own numbers on the hover, which the reply carries too (_persist),
        # and what its plan kept (modepick.planned_note)
        from ..ktime import driver as _driver, report_counts
        from ..ktime.driver import modepick
        note = modepick.planned_note(cap.capture_fallback,
                                     getattr(measured.build, "plan_summary", None))
        doc["capture_fallback"] = _driver.fallback_counted(note, report_counts.counts_of(doc))
    # a producer's line read off the split twin's table is the split copy's: the author's instead
    line_of = _user_lines(cfg, target.name, cap.args.symbol, target.look)
    user_producer_lines(doc, cubin.dispatched, cap.args.symbol, line_of)
    if opts.capture_mode == "hang" and cap.body.get(HANG_LINES_KEY):
        # a run's hang_snapshot names each point's line (serve/hang_snapshot.py)
        hang_lines(doc, cubin.dispatched, cap.args.symbol, line_of)
    fields = measured_build(cfg, target.name, pid, cubin.gated,
                            cubin.dispatched if cubin.cluster_info else None)
    if target.look is not None:
        fields.update({k: v for k, v in target.look.record().items() if k != "version_id"})
    elif target.held.expect is not None:
        # a checked request timed its state's bytes, even if a build moved the alias since
        fields["measured_version_id"] = target.held.expect.vid
    doc.update(fields)
    if cap.defines:
        doc.update(cap.defines)
    # each measured shard names its kept cubin, inserted rows, row map and notes
    by_shard = {r["shard"]: r for r in measured.shard_rows}
    for sm in doc.get("shards") or []:
        r = by_shard.get(sm.get("id")) or {}
        sm.update({k: r[k] for k in ("cubin_file", "new_pcs", "pc_map") if r.get(k) is not None})
        if r.get("notes"):
            sm["patch_notes"] = r["notes"]
    note_register_wall(doc)
    return fields


def _mark_reach(doc: dict) -> dict:
    """``{"mark_reach": {"marks": [{name, row, fired, warps}], "lossy": bool}}`` for the run
    row, or ``{}`` with no timed mark: each timed mark's row and how many of the warps it was
    read on held its stamp, for ktime_marks' coverage. ``lossy`` is True when a
    stamp may be missing without the warp skipping the row, by the marks' rule
    (ktime/report_marks.py:mark_columns): a warp's direct log filled, or the decoder named an
    entry it could not read."""
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    reach = [{"name": m["name"], "row": m.get("row"), "fired": m.get("fired"),
              "warps": m.get("warps")}
             for m in s.get("marks") or []
             if isinstance(m, dict) and m.get("kind") == "mark" and m.get("timed")
             and isinstance(m.get("name"), str)]
    if not reach:
        return {}
    logs = [w["log"] for w in doc.get("warps") or []
            if isinstance(w, dict) and isinstance(w.get("log"), dict)]
    # A known limitation, on the safe side: any error entry in any warp's log marks the whole
    # capture lossy, where the marks' rule asks only whether one names this mark's point or none.
    # A capture with one bad entry for another point therefore shows no coverage at all.
    lossy = any(lg.get("full") for lg in logs) or any(
        isinstance(x, dict) and x.get("error")
        for lg in logs for x in lg.get("samples") or ())
    return {"mark_reach": {"marks": reach, "lossy": bool(lossy)}}


def _schedule_fields(doc: dict) -> dict:
    """The run row's schedule fields when its kernel changed or its build is unverified:
    ``schedule`` (what the timed kernel was built under), its ``schedule_label`` and the
    ``schedule_digest`` of the rows it changed and the pairs it forced (ktime_lens.schedule_digest,
    which ktime_diff compares). A run on your kernel, and a document without the block, add none,
    so its row is the one a run stored before the key."""
    from .. import ktime_lens
    label = ktime_lens.schedule_label(doc)
    if label is None:
        return {}
    block = doc["schedule"]
    return {"schedule": block.get("used"), "schedule_label": label,
            "schedule_digest": ktime_lens.schedule_digest(block)}


def _latency_measured(cap: _Capture) -> str:
    """The latency the capture measured, which its document and its run row name: a direct
    capture whose request names none measures the exposed wait, not the default
    (``direct.direct_latency``), and its build follows the same rule."""
    from ..ktime import direct
    opts = cap.opts
    if opts.capture_mode != "direct":
        return opts.latency
    return direct.direct_latency(opts.latency, opts.latency if opts.latency_named else None,
                                 log=cap.shape.loops == "immediate")[0]


def _loops_fields(asked: str, doc: dict) -> dict:
    """The run row's ``loops``: as asked, so the runs strip names it without the document. When
    the planner ran loops 'last' for a loops 'immediate' request (planner._plan_or_last: the
    kernel has no loop, or no loop point can store its firings), the row names the mode that
    ran, and ``loops_asked`` and ``loops_note`` say what changed, so the strip never names a
    'last' capture 'immediate'."""
    from ..ktime.driver.planner import LAST_INSTEAD
    sel = (doc.get("summary") or {}).get("selection")
    lp = sel.get("loops") if isinstance(sel, dict) else None
    if not isinstance(lp, dict) or not str(lp.get("note") or "").startswith(LAST_INSTEAD):
        return {"loops": asked}
    return {"loops": lp["effective"], "loops_asked": asked, "loops_note": lp["note"]}


def _run_row(cap: _Capture, measured: _Measured, progress: _Progress, measured_fields: dict,
             summary: dict, run_facts: dict, rel_file: str, version_id, t_op: float) -> dict:
    """The run catalog's row for a stored capture."""
    target, opts, doc = cap.target, cap.opts, measured.doc
    return {
        "kind": "ktime", "artifact": target.name, "function": target.function,
        "symbol": cap.args.symbol, "patch_id": target.held.patch_id,
        "stack_version": cap.stack_version, "ok": True,
        "version_id": version_id, **measured_fields, "runner": RUNNER_NAME,
        "gpu_type": target.gpu_type, "gpu": (doc.get("run_provenance") or {}).get("gpu"),
        "launch": cap.cubin.launch,
        "launch_from": target.resolution.launch_from,
        "stored_launch": target.resolution.stored_used,
        # a re-read says so too
        **({"launch_plan_mismatch": cap.subject["launch_plan_mismatch"]} if cap.subject.get("launch_plan_mismatch") else {}),
        **(cap.defines or {}),
        **({"param_bytes": cap.cubin.param_bytes} if cap.cubin.param_bytes else {}),
        **_loops_fields(cap.shape.loops, doc),
        "wait_shape": opts.wait_shape,
        "exit_yield": opts.exit_yield, "store_cache": opts.store_cache,
        "store_width": opts.store_width, "capture_mode": opts.capture_mode,
        "inputs_key": run_facts["inputs_key"], "quick": run_facts["quick"],
        "homes": opts.homes,
        "latency": _latency_measured(cap),
        "timebase": opts.timebase,
        "l2_start": doc.get("l2_start"),
        "gpu_state": opts.gpu_state.request(),
        "max_registers": opts.max_registers,
        "register_mode": opts.register_mode,
        **_schedule_fields(doc),
        "operation_timeouts": doc.get("operation_timeouts"),
        "ktime_file": rel_file,
        "headline": summary["headline"],
        # the rules a hang headline follows, so a listing may show it as written
        **({"hang_rules": doc["hang"]["rules"]}
           if isinstance(doc.get("hang"), dict) and "rules" in doc["hang"] else {}),
        "key_metrics": summary["key_metrics"],
        **_mark_reach(doc),
        "top_waits": (doc.get("summary") or {}).get("top_waits", [])[:4],
        # the record cannot time its own write; the reply's elapsed_ms covers the whole op
        "elapsed_ms": _ms(t_op), "build_ms": progress.build_ms, "run_ms": measured.run_ms,
        "record_ms": measured.record_ms, "build_memo": progress.build_memo,
    }
