"""/api/profile: Nsight Compute profiling of a live artifact's cubin through the ADMIN-only
``profile_cubin`` tool, with /api/sassrun's resolution and seed bytes so metrics stay comparable
with the matching run. The parsed ``profile-record@1`` lands on the kind="profile" run row and is
diffed against the reference version's; ``GET /api/profile_report`` serves the raw ``.ncu-rep``
(profile_read_ops reads stored profiles back).

``_op_profile_inner`` is the pipeline: resolve the target and its launch, decide what to collect
(profile_request), resolve the arguments and the gated cubin, ask the boundary's capabilities,
build the ncu_profile@1 item, dispatch, check every echo, then store the report, the page and
the run row. Every phase raises its refusal (validate.Refusal). Names taken from ``.run`` inside
a function stay there: tests patch them on the run package (tests/kshelpers.py patch_run).
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from .. import captures, items, kbox_client, mcp_exec, mcp_result, public_gpu, sasspatch, stages
from rsi_core import mcp as _mcp
from ..stamps import utc_stamp
from .. import page_side as _page_side
from rsi_core import digest as _dg
from ..kbox_client import KboxMcpError
from ..mcp_exec import RUNNER_NAME
from ..plan_eval import SM_MAP_FILLS
from ..sasspatch import sha256_bytes
from . import look_measure, profile_diff, profile_read_ops
from .capture_launch import launch_dims
from .profile_reports import (_PROFILE_CALL_TIMEOUT_S, _SOURCE_ROW_KEYS, _persist_report,
                              _persist_source, _report_bytes, page_capture_id, prune_reports,
                              report_capture_id, report_downloads, report_ext_of)
from .profile_request import (_ADMIN_HINT, _args_spec_to_ncu, _echo_refusal, _MAX_NCU_TIMEOUT_S,
                              _profile_item_extras, _profiling_unavailable, _redeploy_hint,
                              _REPORT_PAYLOAD_HINT, clock_note, collection_request, hardware_part,
                              INSTRUMENTED_REMEMBERED, INSTRUMENTED_UNFINISHED, ncu_hang_row, NCU_HANG_WHY,
                              plain_default, ProfileCollection, public_ncu_max_s, remembered_hardware_part,
                              shared_cut_words, timeout_failure)
from .run import (
    artifact_version_id, launch_arguments, new_run_id, persist_run_record, req400, measured_build,
    validated_gpu_type, plan_reply_of, launch_plan_reply, plan_args_renamed, resolve_launch)
from .run.base import bad_request
from .validate import _OpConfig, _ms, _req_name, checked, raise_refusal, Refusal, returns_refusals

Reply = Tuple[int, dict]

TMA_CAPABILITY = "profile_cubin_tma_desc"
_PROFILE_SCHEMA = "lineinfo-split/profile@1"

UNKNOWN_METRICS_NOTE = (
    "ncu gave no number for these: it drops a name it does not know for "
    "this GPU without an error, and a counter this arch lacks reads n/a. "
    "Check the spelling; profile {profile: \"sections\"} lists names this "
    "GPU has under ncu.metrics")


def _profile_wait_s() -> float:
    """The profile dispatch's wait: 330 s, or the client's task-aware wait when longer.

    A Modal server's queue wait comes before its 300 s task clock starts, so a fixed 330 s gave up
    on a dispatch the server still ran. Local profiler admission and slot waits share
    the server's dispatch deadline, so this wait covers those too, including the profile floor.
    """
    return max(_PROFILE_CALL_TIMEOUT_S, kbox_client._gpu_wait_s(),
               kbox_client._gpu_wait_s(_MAX_NCU_TIMEOUT_S))


PROFILE_KEYS = frozenset({
    "name", "function", "patch_id", "phase_a", "stored_launch", "plan", "shape", "grid", "block",
    "shmem", "dims", "args", "input", "gpu_type", "timeout", "cooperative", "profile",
    "sections", "metrics", "report", "report_sink", "report_max_bytes", "clock_control",
    "measure_clock", "cache_control", "launch_count", "setup", "source",
    # a named metric preset (profile_sides): "sides" adds the L2 fabric counters
    "preset",
    "version_id", "expect_version",
    # the page saves the .ncu-rep as it arrives; through the private remote transport it also
    # brings the report back (profile_request._validated_report)
    "download_files",
    "wait_s"})


def _op_profile(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """NCU-profile the ORIGINAL or a PATCHED cubin of a live artifact on a
    remote GPU through the KernelBox MCP boundary and return the
    SpeedOfLight/occupancy/throughput summary + raw metrics, the parsed
    version-keyed profile record, and its DIFF against the reference.

    ``phase_a: true`` profiles the outstanding phase-A build from its own snapshot while its
    split and verify still run: real numbers and the diff, but not catalogued (no version id yet),
    and patches are refused.
    """
    why = _profiling_unavailable()
    if why is not None:
        return 409, {"ok": False, "stage": "profile", "code": "profiling_unavailable",
                     "error": "NCU profiling is not available on this KernelBox "
                              "deployment: " + why,
                     "hint": "run, ktime and traces work as usual; for an NCU "
                             "profile, point CUDA Explorer at a KernelBox with "
                             "Nsight Compute",
                     "runner": RUNNER_NAME}
    from .run import phase_a_snapshot_mark, release_phase_a_snapshots
    mark = phase_a_snapshot_mark()
    try:
        return _op_profile_inner(cfg, body)
    finally:
        release_phase_a_snapshots(mark)


# ---------------------------------------------------------------------------------------------
# What one request prepares


@dataclass(frozen=True)
class _Target:
    """The cubin a profile measures and the launch it runs under."""
    name: str
    function: str
    phase_a: bool               # the outstanding phase-A build, profiled from its snapshot
    look: object                # a saved state's frozen build (look_measure), or None
    held: object                # run.CaptureSubject: base, path, patch_id, judged
    resolution: object          # run.LaunchResolution
    gpu_type: object
    grid: tuple
    block: tuple
    shmem: object

    def head(self) -> dict:
        """The name, function and patch every dispatch-side refusal carries."""
        return {"name": self.name, "function": self.function, "patch_id": self.held.patch_id}


@dataclass(frozen=True)
class _Arguments:
    entry: dict
    symbol: str
    args_spec: list
    meta: list
    inputs: list                # the effective input fills
    plan_wire: dict
    plan_reply: dict            # the plan facts every reply carries, with argument renames


@dataclass(frozen=True)
class _Cubin:
    gated: bytes                # the one gated snapshot, held through checks and dispatch
    dispatched: bytes           # with the plan's cluster dimensions injected
    param_bytes: Optional[dict]
    param_row: Optional[dict]   # the captured parameter buffer's arg row, if any
    cluster: Optional[dict]
    cluster_info: Optional[dict]


@dataclass(frozen=True)
class _Profile:
    """One prepared profile: what runs, on what, collecting what, and its ncu_profile@1 item."""
    target: _Target
    want: ProfileCollection
    args: _Arguments
    cubin: _Cubin
    sm_side_uuid: object
    item: dict
    buffers: list
    ncu_args: list
    placed: dict                # buffer index -> requested placement
    page_side: object           # the page-side request, or None
    families: frozenset         # the boundary field families the item uses
    launch: dict
    stack_version: str


@returns_refusals
def _op_profile_inner(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    target, body = _resolve_target(cfg, body)
    want = collection_request(body, target.held.path)
    if not isinstance(target.function, str) or not target.function:
        _refuse_bad("missing 'function' (the kernel symbol to profile)")
    args = _arguments(cfg, target, body)
    carveout = (args.plan_wire.get("launch_attrs") or {}).get("smem_carveout")
    if carveout is not None:
        # the plan's carveout rides the profiled launches (resolve lets no other launch key in)
        want = replace(want, smem_carveout=carveout)
    named = body.get("sections") is not None
    try:
        cubin = _gated_cubin(cfg, target, args, want.cooperative)
        _capability_check(target, args)
        if hardware_part(want, named) is not None:          # the page's default profile
            # args.symbol: the cubin's own (mangled) name, which the profile dispatches and nvdisasm keys rows by.
            # Hand-written SASS: an active patch or inline-SASS apply, or a saved state whose cubin was derived from
            # another (its patch may not be in the body). A saved source build and an imported binary are not read;
            # the fallback after a cut still covers them.
            from ..versions import is_cubin_derived
            patched = bool(getattr(target.held, "patch_id", 0)) or (
                target.look is not None and is_cubin_derived(target.look.desc))
            hang = ncu_hang_row(cubin.gated, args.symbol, patched=patched)
            if hang is not None:
                return _hardware_at_once(cfg, target, args, cubin, hardware_part(want, named, hang), want, hang)
            if body.get("timeout") is None:
                # a 'timeout' asks for the full set under it, so only a press that sends none is held to the memory
                want = _remembered_cut(cfg, target, args, cubin, want, named) or want
        prof = _prepared(cfg, target, want, args, cubin)
        res, execution, elapsed_ms = _dispatch(prof)
        try:
            ncu = _checked_result(cfg, prof, res, execution, elapsed_ms)
        except Refusal as cut:
            hardware = hardware_part(want, named) if _cut_at_own_limit(res) else None
            if hardware is None:
                raise
            return _hardware_instead(cfg, target, args, cubin, hardware, want, cut)
        return _record_and_reply(cfg, prof, res, execution, ncu, elapsed_ms)
    except Refusal as e:
        # a stop past the plan check still says the plan warning, so its journal row keeps it
        said = args.plan_reply.get("launch_plan_mismatch")
        status, payload = e.reply
        # a swapped request (_hardware_at_once) was cut as the 'hardware' profile it ran
        swapped = isinstance(payload, dict) and (payload.get("hardware_part") or {}).get("skipped") is True
        worded = _in_shared_words(payload, "hardware" if swapped else want.mode)
        if swapped and worded is not payload:
            # the shared words name only the cut; the person pressed the default profile, so say first why it changed
            worded = {**worded, "error": f"{NCU_HANG_WHY}, so the serve profiled its hardware part instead of the "
                                         f"'{want.mode}' profile asked for. {worded['error']}"}
        if said and isinstance(worded, dict) and "launch_plan_mismatch" not in worded:
            worded = {**worded, "launch_plan_mismatch": said}
        if worded is not payload:
            raise Refusal((status, worded)) from None
        raise


def _remembered_cut(cfg: _OpConfig, target: "_Target", args: "_Arguments", cubin: "_Cubin",
                    want: ProfileCollection, named: bool) -> Optional[ProfileCollection]:
    """The default profile's hardware part alone (profile_request.remembered_hardware_part), when the newest stored
    default profile of this cubin, function, workload and GPU type did not finish its instrumented passes, as the
    Warp Timeline keeps what a capture learned. The memory is the stored rows themselves: newest first, a fallen-back
    or remembered profile sets it, a stored profile holding every instrumented section (they finished, or mode
    'full', NCU's own set, which stores no section list) clears it, and any other profile leaves it.

    The workload is the launch the row keeps (grid, block, shared memory, cluster, cooperative, carveout) and the
    rest of what its record's compare_key names a workload by (arguments, input, launch count). A cut under a
    'timeout' shorter than this press's limit (the default, as the press sends none) says nothing about the default,
    so it neither sets nor clears the memory. A public serve never falls back (_cut_at_own_limit), so it never holds
    a press either."""
    from .server import public_switch
    if public_switch() or not plain_default(want, named):
        return None
    # A tensor map's descriptor is not in args_signature, so beside an SM map, whose bytes the key leaves out, two
    # descriptors would read as one workload: such a press is never held, as before.
    if any(isinstance(e, dict) and e.get("pattern") in SM_MAP_FILLS for e in args.inputs or ()) and any(
            isinstance(a, dict) and a.get("kind") == "tensor_map" for a in args.args_spec or ()):
        return None
    sha = sha256_bytes(cubin.gated)
    workload = _workload_key(_launch_of(target, cubin, want), profile_diff.args_signature(args.args_spec),
                             {"resolved": args.inputs, "applied": True}, want.launch_count)
    for row in profile_read_ops.profile_rows(cfg, target.name):
        key = (row.get("profile") or {}).get("compare_key") or {}
        same = (row.get("cubin_sha256") == sha and row.get("function") == target.function
                and row.get("gpu_type") == target.gpu_type
                and _workload_key(row.get("launch"), key.get("args"), key.get("input"),
                                  key.get("launch_count")) == workload)
        if not same:
            continue
        source = row.get("source") or {}
        if source.get("code") in (INSTRUMENTED_UNFINISHED, INSTRUMENTED_REMEMBERED):
            # a row stored before the cut's limit was kept may have been cut under a short 'timeout': unknown, so it
            # leaves the memory as it is, as a cut under a shorter limit does
            limit = (source.get("cut") or {}).get("limit_s")
            if not isinstance(limit, (int, float)) or limit < want.timeout_s:
                continue
            return remembered_hardware_part(want, named, row)
        if row.get("profile_mode") == "full" \
                or set(profile_diff.INSTRUMENTED_SECTIONS) <= set(row.get("sections") or ()):
            return None
    return None


def _workload_key(launch, args, inputs, launch_count) -> str:
    """One workload as text, the same for a request's own values and a stored row's (lists, not tuples). An SM map's
    bytes are left out: they are the chip's, not the workload's, and a press asks before _prepared fills them in
    (run.apply_sm_side), while its stored row signs them."""
    resolved = (inputs or {}).get("resolved") if isinstance(inputs, dict) else None
    maps = {e.get("param") for e in resolved or () if isinstance(e, dict) and e.get("pattern") in SM_MAP_FILLS}
    if isinstance(args, list) and maps:
        args = [{k: v for k, v in a.items() if k not in ("bytes", "bytes_sha16")}
                if isinstance(a, dict) and a.get("i") in maps else a for a in args]
    return json.dumps({"launch": launch, "args": args, "input": inputs, "launch_count": launch_count},
                      sort_keys=True, default=str)


def _cut_at_own_limit(res) -> bool:
    """Whether the worker's watchdog stopped NCU at the profile's own limit, on a serve that may profile again for
    it. Only the worker's own timeout counts: KernelBox marks it ``killed`` from the worker's error before it appends
    NCU's log (ncu_capture.py), whose words may repeat the watchdog's after another fault. Not when KernelBox's
    person-tier limit cut it: the words are the same, but the limit is KernelBox's and would cut the second part too.
    Never on a public serve, whose front charges a press one GPU dispatch (person_budget.py): there the refusal's
    advice names the 'hardware' mode instead."""
    from .server import public_switch
    if not isinstance(res, dict) or res.get("ok") is True or mcp_result.person_limit_of(res) is not None:
        return False
    report = res.get("report") or {}
    error = str(report.get("error") or "")
    return (report.get("killed") is True and error.startswith("WorkerTimeoutError: Kernel execution timed out after")
            and not public_switch())


def _hardware_at_once(cfg: _OpConfig, target: "_Target", args: "_Arguments", cubin: "_Cubin",
                      hardware: ProfileCollection, asked: ProfileCollection, hang: str) -> Reply:
    """The page's default profile of a kernel whose SASS names a uniform predicate NCU's instrumented passes
    overwrite (profile_request.NCU_HANG_ROW), sent as its hardware part at once: the whole profile would only hold
    the GPU for its limit and end with nothing. The reply's ``hardware_part`` says what was skipped and why, and a
    failure of the hardware part says that the serve swapped the request, so its words are not read as the asked
    profile's (on a public serve too, where this is still one dispatch)."""
    part = {"asked": asked.mode, "limit_s": hardware.timeout_s, "asked_limit_s": asked.timeout_s, "skipped": True,
            "why": NCU_HANG_WHY, "row": hang,
            "missing_sections": [s for s in asked.sections if s not in hardware.sections]}
    try:
        prof = _prepared(cfg, target, hardware, args, cubin)
        res, execution, elapsed_ms = _dispatch(prof)
        ncu = _checked_result(cfg, prof, res, execution, elapsed_ms)
    except Refusal as e:
        status, failed = e.reply
        if not isinstance(failed, dict):
            raise
        # an NCU that did not start at the GPU host ran no profile at all, so which one was sent is beside the point
        words = failed.get("error") if failed.get("code") == NCU_HOST_DOWN_CODE else (
            f"{NCU_HANG_WHY} ({hang!r}), so the serve sent this kernel's hardware part instead of the "
            f"'{asked.mode}' profile asked for, under a {hardware.timeout_s:g} s limit, and it did not finish: "
            f"{failed.get('error')}")
        raise Refusal((status, {**failed, "error": words, "hardware_part": {
            **part, "ok": False, "stage": failed.get("stage"), "code": failed.get("code"),
            "error": failed.get("error")}})) from None
    status, payload = _record_and_reply(cfg, prof, res, execution, ncu, elapsed_ms)
    payload["hardware_part"] = {"ok": True, **part}
    return status, payload


def _hardware_instead(cfg: _OpConfig, target: "_Target", args: "_Arguments", cubin: "_Cubin",
                      hardware: ProfileCollection, asked: ProfileCollection, cut: Refusal) -> Reply:
    """The default profile NCU did not finish, profiled again at once as its hardware part
    (profile_request.hardware_part) and stored as that, so the press ends with counters. The reply's
    ``hardware_part`` says what was asked and what is missing. It runs under half the first limit, so a kernel
    that never ends costs one and a half limits, not two. If this profile fails too, the person gets the first
    refusal, with the second's code and words beside it."""
    status, first = cut.reply
    missing = [s for s in asked.sections if s not in hardware.sections]
    try:
        prof = _prepared(cfg, target, hardware, args, cubin)
        res, execution, elapsed_ms = _dispatch(prof)
        ncu = _checked_result(cfg, prof, res, execution, elapsed_ms)
    except Refusal as e:
        again = e.reply[1] if isinstance(e.reply[1], dict) else {}
        words = (f"{first.get('error')} The serve then profiled its hardware part at once, under a "
                 f"{hardware.timeout_s:g} s limit, and that failed too: {again.get('error')}")
        raise Refusal((status, {**first, "error": words, "hardware_part": {
            "ok": False, "limit_s": hardware.timeout_s, "stage": again.get("stage"), "code": again.get("code"),
            "error": again.get("error"),
            **({"worker_error": again["worker_error"]} if again.get("worker_error") else {})}})) from None
    status, payload = _record_and_reply(cfg, prof, res, execution, ncu, elapsed_ms)
    payload["hardware_part"] = {"ok": True, "asked": asked.mode, "limit_s": hardware.timeout_s,
                                "asked_limit_s": asked.timeout_s,
                                "asked_elapsed_ms": first.get("elapsed_ms"), "missing_sections": missing,
                                "asked_error": first.get("error")}
    return status, payload


def _resolve_target(cfg: _OpConfig, body: dict) -> Tuple[_Target, dict]:
    """``(target, body)``: the artifact, its measured cubin and the resolved launch."""
    name = checked(*_req_name(body))
    phase_a = body.get("phase_a", False)
    if not isinstance(phase_a, bool):
        _refuse_bad("'phase_a' must be a boolean (true to profile the OUTSTANDING phase-A "
                    "build while its split+verify is still running) or absent")
    if phase_a and body.get("patch_id") is not None:
        _refuse_bad("'phase_a' profiles the outstanding build PLAIN — patch_id addresses the "
                    "persisted artifact, which a pending build does not have yet; re-profile "
                    "after the upgrade lands")
    look = checked(*look_measure.resolve(cfg, name, body))
    from .run import acquire_capture_subject
    held = checked(*acquire_capture_subject(cfg, name, body, verb="profile", look=look,
                                            phase_a=phase_a))
    # reuse the stored launch without writing one: only successful runs remember launches
    use_stored = body.get("stored_launch", True)
    if not isinstance(use_stored, bool):
        _refuse_bad("'stored_launch' must be a boolean (false bypasses the per-kernel "
                    "launch-spec store) or absent")
    from .run import cubin_function_names
    res = checked(*resolve_launch(
        cfg, name, body, verb="profile", use_stored=use_stored,
        art_fns=cubin_function_names(held.base) if phase_a else None,
        evaluate_plan=look is None))
    if look is not None:
        raise_refusal(look_measure.plan_refusal(res, name, body.get("function")))
    body = res.body
    gpu_type = checked(*validated_gpu_type(body, cfg, cubin_path=held.path))
    if not look_measure.earlier(cfg, name, look):        # an earlier version is not this plan's
        from .run.gpu import gpu_arch_lock_refusal
        raise_refusal(gpu_arch_lock_refusal(gpu_type, (res.plan or {}).get("allowed_arches")))
    from .staleness import refusal as freshness_refusal
    raise_refusal(freshness_refusal(cfg, "profile", dict(body, name=name, gpu_type=gpu_type)))
    grid, block, shmem = launch_dims(name, body, res, gpu_type, bad=_refuse_bad, cfg=cfg)
    return _Target(name=name, function=body.get("function"), phase_a=phase_a, look=look,
                   held=held, resolution=res, gpu_type=gpu_type, grid=grid, block=block,
                   shmem=shmem), body


def _refuse_bad(why: Optional[str]) -> None:
    """/api/profile's older 400 envelope (no ``code``) for ``why``; None passes."""
    if why is not None:
        raise Refusal(bad_request(why))


def _arguments(cfg: _OpConfig, target: _Target, body: dict) -> _Arguments:
    """The kernel's arguments with the plan's layers; profiled buffers carry run-equivalent
    bytes (inherited fill layers resolve once)."""
    from .run import serve_entry_args
    from . import import_verbs as _iv
    name, function, res = target.name, target.function, target.resolution
    grid, block = target.grid, target.block
    nthreads = (grid[0] * grid[1] * grid[2] * block[0] * block[1] * block[2])
    entry, symbol, args_spec, meta, _dims = checked(*serve_entry_args(
        cfg, name, target.held.base, function, nthreads, body.get("dims"), stage="profile"))
    plan_wire = res.plan or {}
    args_spec, meta = checked(*_iv.plan_rows(cfg, name, function, entry, args_spec, meta,
                                             plan_wire, verb="profile"))
    from . import plan_versions
    plan_reply = {**plan_reply_of(res), **launch_plan_reply(res),
                  **plan_args_renamed(meta, plan_wire),
                  **plan_versions.mismatch_reply(
                      cfg, name, symbol, plan_wire, target.look, target.held.patch_id,
                      {"grid": target.grid, "block": target.block, "shmem": target.shmem},
                      "profile", phase_a=target.phase_a, launch_from=res.launch_from)}
    step = checked(*launch_arguments(cfg, args_spec, meta, verb="profile", args=body.get("args"),
                                     inp=body.get("input"), plan=plan_wire,
                                     layers=getattr(res, "input_layers", None)))
    if target.look is not None and not entry.get("import"):
        raise_refusal(look_measure.signature_refusal(target.look, cfg, name, entry, symbol,
                                                     function, step.spec, step.meta,
                                                     plan_wire.get("expected")))
    return _Arguments(entry=entry, symbol=symbol, args_spec=step.spec, meta=step.meta,
                      inputs=step.inputs, plan_wire=plan_wire, plan_reply=plan_reply)


def _gated_cubin(cfg: _OpConfig, target: _Target, args: _Arguments, cooperative: bool) -> _Cubin:
    """The gated snapshot, its parameter image and tensor maps checked, and the plan's cluster
    dimensions injected; before the capability checks, so a bad layout wins the refusal order."""
    from .run import read_capture_subject
    from . import import_verbs as _iv
    held, grid, symbol = target.held, target.grid, args.symbol
    gated = checked(*read_capture_subject(held, verb="profile"))
    err, pb_block = _iv.param_bytes_row(
        cfg, target.name, symbol, args.entry, args.args_spec, args.meta, args.plan_wire,
        cubin=gated, judged=held.judged, grid=grid, block=target.block, shmem=target.shmem,
        cooperative=cooperative)
    raise_refusal(err)
    pb_row = next((a for a in args.args_spec if a.get("kind") == "param_bytes"), None)
    bad = (sasspatch._validate_param_bytes(args.args_spec, symbol, profile=True)
           if pb_row is not None else None)
    if bad is None and any(a.get("kind") == "tensor_map" for a in args.args_spec):
        bad = sasspatch._validate_tensor_maps(args.args_spec, symbol)
    if bad is not None:
        raise Refusal(bad_request(bad.reason))
    # NCU clusters need compile-time dimensions injected into the profiled cubin
    cluster = checked(*_iv.plan_cluster(args.plan_wire, grid, cooperative))
    dispatched, cluster_info = checked(*_iv.cluster_cubin(gated, symbol, cluster, grid))
    why = _iv.layout_error(dispatched, symbol, pb_row) if pb_row is not None else None
    if why is not None:
        raise Refusal((409, {"ok": False, "stage": "plan", "code": "param_layout_mismatch",
                             "error": why}))
    return _Cubin(gated=gated, dispatched=dispatched, param_bytes=pb_block, param_row=pb_row,
                  cluster=cluster, cluster_info=cluster_info)


def _capability_check(target: _Target, args: _Arguments) -> None:
    """The validated request meets the boundary: configured, and able to send a tensor map or
    a parameter image when the kernel needs one (a cached negative is reprobed once)."""
    from . import import_verbs as _iv
    ok, why = _mcp.configured()
    if not ok:
        why, hint = kbox_client.unconfigured_words(why)
        raise Refusal((200, {"ok": False, "stage": "mcp-config",
                             "error": "/api/profile runs Nsight Compute on a Modal GPU through "
                                      f"the KernelBox MCP boundary, which is not configured: {why}",
                             "hint": hint}))
    kinds = {a.get("kind") for a in args.args_spec}
    if (args.plan_wire.get("launch_attrs") or {}).get("smem_carveout") is not None:
        kinds.add("smem_carveout")
    for kind, capability, code, unsupported, instead in (
            ("tensor_map", TMA_CAPABILITY, "profile_tma_desc_unsupported",
             f"this KernelBox server does not advertise {TMA_CAPABILITY}: its ncu_profile@1 "
             "takes no tensor-map row, so it cannot profile a CUtensorMap kernel",
             "; a run (/api/sassrun) and ktime launch it on any server"),
            ("param_bytes", _iv.PROFILE_CAPABILITY, "profile_param_bytes_unsupported",
             _iv.profile_capability_refusal({}),
             ", or run the kernel (/api/sassrun), which replays the captured launch on any "
             "server"),
            ("smem_carveout", "profile_cubin_smem_carveout", "profile_smem_carveout_unsupported",
             "this KernelBox server does not advertise profile_cubin_smem_carveout: its "
             "ncu_profile@1 would profile with the driver's own shared-memory split",
             ", or profile a plan without smem_carveout")):
        if kind not in kinds:
            continue
        has, probe_why = mcp_exec.capability_supported(capability)
        if not has:
            raise Refusal((409, {"ok": False, "stage": "capability", "code": code,
                                 "name": target.name, "function": target.function,
                                 "error": probe_why or unsupported,
                                 "hint": "redeploy the KernelBox MCP server (studio/kernelbox "
                                         "ops/mcp)" + instead}))


def _prepared(cfg: _OpConfig, target: _Target, want: ProfileCollection, args: _Arguments,
              cubin: _Cubin) -> _Profile:
    """The SM-side seeds resolved once, the page-side tables checked, and the ncu_profile@1
    item: buffers and args with the run's seed bytes, placement and the collection's fields."""
    from .run import apply_sm_side
    from ..mcp_exec import cubin_wire as _cubin_wire
    # a KernelBox that knows measured_on measures the map of the chip the profile lands on; an
    # older one refuses the key, so it gets the map alone and the chip is checked afterwards
    # Asked only for a plan that ships a map, so every other profile makes no capabilities call.
    in_place = (any(e.get("pattern") in SM_MAP_FILLS for e in args.inputs or ())
                and kbox_client.capabilities().get("profile_cubin_measured_on") is True)
    err, sm_side_uuid = apply_sm_side(cfg, args.args_spec, args.meta, args.inputs,
                                       target.gpu_type, in_place=in_place)
    raise_refusal(err)
    if _page_side.tables(args.args_spec):
        why = (_page_side.spec_refusal(args.args_spec)
               or _page_side.arch_refusal(args.args_spec,
                                          mcp_exec.cubin_sm_arch(cubin.dispatched)))
        if why is not None:
            raise Refusal((409, {"ok": False, "stage": "page-side", "code": "page_side_refused",
                                 "error": why, "name": target.name,
                                 "function": target.function}))
    try:
        buffers, ncu_args = _args_spec_to_ncu(args.args_spec)
    except ValueError as e:
        raise Refusal(req400(str(e)))
    except KboxMcpError as e:
        raise Refusal((200, {"ok": False, "stage": e.stage, "error": str(e), "hint": e.hint,
                             **target.head(), "runner": RUNNER_NAME}))
    item = {"cubins": [_cubin_wire(cubin.dispatched)], "func_names": [args.symbol],
            "buffers": buffers, "args": ncu_args, "grid": list(target.grid),
            "block": list(target.block), "smem": target.shmem,
            "launch_count": want.launch_count, "timeout_s": want.timeout_s}
    if "gpu_count" in args.plan_wire:
        item["gpu_count"] = args.plan_wire["gpu_count"]
    if "multi_gpu" in args.plan_wire:
        item["multi_gpu"] = args.plan_wire["multi_gpu"]
    if "exec" in args.plan_wire:
        # KernelBox's profile_cubin profiles on the whole GPU; it would not describe one domain's SMs
        raise Refusal((409, {"ok": False, "stage": "exec-side", "code": "exec_side_profile",
                             "error": "this plan's [exec] runs on one locality domain's SMs, and an NCU "
                                      "profile runs on the whole GPU for now; take [exec] out to profile, "
                                      "or time the run on that domain with run",
                             "name": target.name, "function": target.function}))
    placed = {i: b["place"] for i, b in enumerate(buffers) if "place" in b}
    page_side = _page_side.request(
        _page_side_rows(args.args_spec, buffers), form="ncu",
        absolute=_page_side.needs_absolute(args.args_spec, placed=bool(placed)))
    pid = target.held.patch_id
    return _Profile(
        target=target, want=want, args=args, cubin=cubin, sm_side_uuid=sm_side_uuid, item=item,
        buffers=buffers, ncu_args=ncu_args, placed=placed, page_side=page_side,
        families=_profile_item_extras(item, want), launch=_launch_of(target, cubin, want),
        stack_version=("frozen" if target.look is not None else f"p{pid}" if pid
                       else "original"))


def _launch_of(target: "_Target", cubin: "_Cubin", want: ProfileCollection) -> dict:
    """The launch a profile's run row and record keep (and _remembered_cut matches)."""
    return {"grid": list(target.grid), "block": list(target.block), "shmem": target.shmem,
            **({"cluster": cubin.cluster} if cubin.cluster is not None else {}),
            **({"cooperative": True} if want.cooperative else {}),
            **({"smem_carveout": want.smem_carveout} if want.smem_carveout is not None else {})}


def _page_side_rows(args_spec: list, buffers: list) -> list:
    """One page-side request row per measured table, sized from the buffers it reads."""
    def dwords(name):
        return next(b["dwords"] for b in buffers if b["name"] == name)
    return [{"param": pi, "fill": a["init"], "out": f"b{pi}",
             "target": (f"b{a['page_side_of']}" if "page_side_of" in a else None),
             "bytes": 4 * dwords(f"b{pi}"),
             "target_bytes": (4 * dwords(f"b{a['page_side_of']}")
                              if "page_side_of" in a else None)}
            for pi, a in enumerate(args_spec) if _page_side.is_table(a)]


# ---------------------------------------------------------------------------------------------
# Dispatch, and what comes back


def _held_to_public_limit(item: dict) -> dict:
    """``item`` as profile_cubin's arguments. On a public serve they also name KernelBox's deadline for the whole call,
    the public limit (profile_request.public_ncu_max_s): NCU's own watchdog bounds only the kernel's passes, so NCU's
    start and its report could otherwise hold the shared GPU past it. A caller may lower that deadline."""
    shared = public_ncu_max_s()
    return item if shared is None else {**item, "gpu_task_timeout_s": shared}


def _in_shared_words(payload, mode: str):
    """A public serve's refusal of a profile its limit cut, by NCU's watchdog or by KernelBox's deadline for the whole
    call, in the plain words of profile_request.shared_cut_words, with the cut's own words kept in worker_error, and
    public_gpu's code, which the page draws as a note rather than a failure. Any other refusal, and every refusal on a
    private serve, stays as it is."""
    shared = public_ncu_max_s()
    if shared is None or not isinstance(payload, dict) or payload.get("code") == public_gpu.CUT_CODE:
        return payload
    error = str(payload.get("error") or "")
    said = error + " " + str(payload.get("worker_error") or "")
    if "Kernel execution timed out after" not in said and not public_gpu.cut(said):
        return payload
    return {**payload, "error": shared_cut_words(mode, shared), "worker_error": payload.get("worker_error") or error,
            "code": public_gpu.CUT_CODE, "limit_kind": "profile", "limit_s": shared}


def _dispatch(prof: _Profile):
    """``(result, execution, elapsed_ms)`` of the profile_cubin dispatch. KernelBox's staging store
    evicts by size and age, so the staged cubin an item names can be gone while this serve's memo still
    names it. Such a failure forgets the memo (heal_staging), and the profile goes once more with its
    cubin built again, as a run does (mcp_dispatch._dispatch_with_restage)."""
    item = prof.item
    t0 = time.monotonic()
    for again in (False, True):
        try:
            # the phase ktime and the traces name too, then the signal by which run_status says which
            # call was handed over and when (one blocking call, so no batch state comes back)
            stages.progress("dispatching", f"profile_cubin on {prof.target.gpu_type or 'the default GPU'}"
                                           f" through boundary {_mcp.current_boundary_name() or 'default'}")
            kbox_client.signal_dispatch("profile_cubin")
            with stages.span(stages.MCP) as mcp_span:
                res = kbox_client.profile_cubin(_held_to_public_limit(item), gpu_type=prof.target.gpu_type,
                                                timeout_s=_profile_wait_s())
            # a signal, so the row stops saying "dispatched" even with KERNELSCOPE_STAGES=0
            stages.signal("phase_end", {"stage": "dispatching", "sub": "profile_cubin answered"},
                          tag=stages.current_tag())
            stages.progress("reading back", "the profile's numbers and report")
            if not isinstance(res, dict) or res.get("ok") is True:
                break
            healed = mcp_exec.heal_staging(res)
            _forget_measured_on(prof, res.get("error"))
            item = None if again or not healed else _built_again(prof, item, res)
            if item is None:
                break
            # the container the stage row names is the one this first dispatch found (fold_remote
            # below sees only the last reply)
            stages.note_container(res.get("timings"))
        except KboxMcpError as e:
            healed = mcp_exec.heal_staging(str(e))
            _forget_measured_on(prof, e)
            item = None if again or not healed else _built_again(prof, item, str(e))
            if item is None:
                raise Refusal((200, {"ok": False, "stage": e.stage, **_failure_words(str(e)),
                                     # a refusal with a code of its own (ephemeral_mode) keeps it
                                     **({"code": e.code} if isinstance(getattr(e, "code", None), str)
                                        else {}),
                                     "hint": _boundary_hint(e, prof), **prof.target.head(),
                                     "runner": RUNNER_NAME, "collect": prof.want.collect(),
                                     "elapsed_ms": _ms(t0)}))
    elapsed_ms = _ms(t0)
    execution = mcp_exec.run_provenance(res)
    mcp_exec.fold_remote(execution, mcp_span)
    return res, execution, elapsed_ms


def _built_again(prof: _Profile, item: dict, failure) -> Optional[dict]:
    """``item`` with its cubin built again, now that heal_staging forgot what ``failure`` says went
    stale, or None when sending it again would only fail the same way. After a staged file KernelBox
    could not read, the item always goes again: the cubin rides inline while it stages again
    (cubin_wire), and an item that comes out the same names a file that is there once more (another
    upload of the same bytes finished, the path being the content's), or was never sent (a restarted
    serve prepared the cubin inline and collected the job its predecessor sent by reference). After a
    refused reference alone, it goes again only when the fresh capabilities change the cubin's form."""
    cubins = [mcp_exec.cubin_wire(prof.cubin.dispatched)]
    if cubins == item.get("cubins") and not mcp_exec.staged_blob_gone(failure):
        return None
    return {**item, "cubins": cubins}


# what a person reads when KernelBox still cannot read a staged file after the profile went again:
# the file was evicted, or the worker could not reload its store, and the next profile sends it afresh
STAGED_GONE = "KernelBox could not read the kernel's staged build. Profile again."

# KernelBox's words for a worker that never started (kernelbox _worker_ipc._start_error), and ncu's own line in them
# when its profiler cannot start on the GPU host, such as "==ERROR== Failed to initialize the profiler:
# LibraryNotLoaded" when the host's containers lack a driver library NCU loads (all of Modal's GPUs, 2026-12-16).
# KernelBox offers a retry in 10 s and ncu asks to check the driver library, neither of which a person can act on, so
# the reply says that NCU is down at the host and the kernel is not at fault. Both must be there: the ncu log of a
# worker that did start also holds the kernel's printf output, which could print the line.
_WORKER_DID_NOT_START = "the GPU worker process did not start"
_NCU_DID_NOT_START = re.compile(r"==ERROR== Failed to initialize the profiler(?::\s*(\w+))?")
NCU_HOST_DOWN_CODE = "ncu_host_down"
NCU_HOST_DOWN = ("NCU is down at the GPU host: its profiler did not start there{reason}. Nothing ran, so the cause "
                 "is not your kernel or its code, and there is nothing to fix in them. NCU will work again once the "
                 "GPU host is fixed.")


def _failure_words(text: str) -> dict:
    """The reply's ``error`` for a failure whose words are ``text``. KernelBox's words for a staged file
    it cannot read tell an MCP client to call stage_blob, which is no advice for a person, so the
    reply says what to do and keeps KernelBox's words beside it (``worker_error``)."""
    if mcp_exec.staged_blob_gone(text):
        return {"error": STAGED_GONE, "worker_error": text}
    return {"error": text}


def _forget_measured_on(prof: _Profile, failure) -> None:
    """A KernelBox that refuses the measured_on key this profile sent is older than the cached
    capabilities say (a rollback): forget them, so the next profile asks and sends the map alone."""
    if "measured_on" in str(failure) and any("measured_on" in b for b in prof.buffers):
        kbox_client.forget_caps()


def _boundary_hint(e: KboxMcpError, prof: _Profile) -> Optional[str]:
    """The boundary's own hint, plus the fix this request's fields point at."""
    extra = None
    if e.stage == "mcp-auth":
        extra = _ADMIN_HINT
    elif e.stage == "mcp-payload" and prof.want.wire_report:
        extra = _REPORT_PAYLOAD_HINT
    elif e.stage == "mcp-tool" and prof.families and any(
            w in str(e) for w in ("unknown argument", "unexpected keyword argument")):
        # only an older server's refusal of a field it lacks (KernelBox app.py
        # _refuse_unknown_tool_args, or the SDK's own check before it); a current
        # server's ordinary refusal needs no redeploy
        extra = _redeploy_hint(prof.families)
    if extra is None:
        return e.hint
    return f"{e.hint} — {extra}" if e.hint else extra


def _checked_result(cfg: _OpConfig, prof: _Profile, res: dict, execution,
                    elapsed_ms: int) -> dict:
    """The worker's numbers, kept only when it ran what was asked on the bytes and seeds that were
    sent. Every echo is confirmed before anything persists."""
    from . import smside_ops
    target, want = prof.target, prof.want
    worker_report = res.get("report") or {}
    ncu = {"kernel_name": res.get("kernel_name"),
           **({"summary_header": res["summary_header"]}
              if isinstance(res.get("summary_header"), str) else {}),
           "summary": res.get("summary") or {},
           "metrics": res.get("metrics") or {},
           # the raw report bytes are downloadable, never echoed
           "report": {k: v for k, v in worker_report.items()
                      if k != "data_b64"}}
    if want.metrics:
        nulls = [m for m in want.metrics if ncu["metrics"].get(m) is None]
        if nulls:
            ncu["unknown_metrics"] = nulls
            ncu["unknown_metrics_note"] = UNKNOWN_METRICS_NOTE
    if isinstance(res.get("stand_ins"), dict) and res["stand_ins"]:
        ncu["stand_ins"] = dict(res["stand_ins"])
    tail = {**target.head(), "runner": RUNNER_NAME, "ncu": ncu, "collect": want.collect(),
            "elapsed_ms": elapsed_ms, **({"execution": execution} if execution else {})}
    if res.get("ok") is not True:
        raise Refusal(_worker_failure(prof, res, tail))
    # held to the map of the chip it ran on: measured in place where KernelBox does that, else
    # the chip alone (smside_ops.launch_record), and a miss is run again by the op table
    err, remeasured = smside_ops.checked_maps(
        getattr(cfg, "data_dir", None), target.gpu_type, prof.sm_side_uuid,
        [(res, [{"measured_on": b["measured_on"]} if "measured_on" in b else None
                for b in prof.buffers])], prof.args.args_spec)
    raise_refusal(err)
    head = {"name": target.name, "function": target.function}
    for stage, why in (("profile-echo", mcp_result.check_place_echo(res, prof.placed)),
                       ("page-side", _page_side.check_result(res, prof.page_side))):
        if why:
            raise Refusal((200, {"ok": False, "stage": stage, "error": why, **head,
                                 "execution": execution}))
    if prof.sm_side_uuid:
        ncu["sm_side"] = {"uuid": (remeasured or {}).get("ran_on") or prof.sm_side_uuid,
                          "params": [e["param"] for e in prof.args.inputs
                                     if e.get("pattern") == "sm_side"],
                          **({"remeasured": remeasured} if remeasured else {})}
    if prof.page_side:
        ncu["page_side"] = _page_side.provenance(res.get("page_side"))
    why, code, hint = _echo_mismatch(prof, res, ncu)
    if why is not None:
        raise Refusal((200, {"ok": False, "stage": "profile-echo", "error": why,
                             **({"code": code} if code is not None else {}),
                             **({"hint": hint} if hint is not None else {}), **tail}))
    return ncu


def _worker_failure(prof: _Profile, res: dict, tail: dict) -> Reply:
    worker_report = res.get("report") or {}
    err_text = (_page_side.refusal_of(res) if prof.page_side else None) or (
        worker_report.get("error") or res.get("error")
        or "NCU profiling failed on the worker")
    p = {"ok": False, "stage": "profile", **_failure_words(err_text), **tail}
    host_down = _WORKER_DID_NOT_START in str(err_text) and _NCU_DID_NOT_START.search(str(err_text))
    if prof.want.cooperative and "cooperative_launch_too_large" in str(err_text).lower():
        p["hint"] = mcp_result._failure_hint(err_text, cooperative=True).lstrip(" —")
    elif "ERR_NVGPUCTRPERM" in err_text:
        p["hint"] = "This host refused access to GPU performance counters. On Modal, try again. On your own machine, allow them for this user."
    elif host_down:
        reason = host_down.group(1)
        p.update(code=NCU_HOST_DOWN_CODE, worker_error=err_text,
                 error=NCU_HOST_DOWN.format(reason=f" (NCU's reason: {reason})" if reason else ""))
    elif "Kernel execution timed out after" in err_text:
        # the worker's watchdog on the kernel's run under NCU (kernelbox dev.py) is the profile's
        # own limit: it cut NCU mid-profile, which the worker words as a fault of the kernel. A
        # person's profile is held to KernelBox's person limit, which it echoes on the result.
        code = (getattr(prof.want, "source_skip", None) or {}).get("code")
        automatic = code if code in (INSTRUMENTED_UNFINISHED, INSTRUMENTED_REMEMBERED) else None
        p["error"] = timeout_failure(prof.want.mode, prof.want.timeout_s,
                                     mcp_result.person_limit_of(res), automatic=automatic)
        p["worker_error"] = err_text
    return 200, p


def _echo_mismatch(prof: _Profile, res: dict, ncu: dict):
    """``(why, code, hint)``: the first echo that does not confirm the request, in order: seeds,
    tensor maps, parameter image, collection. A failed seed echo keeps the seed provenance out of
    the reply."""
    from . import import_verbs as _iv
    seed_expects = [(mcp_exec._pattern_expect(_dg.recipe_digest(b["seed"]))
                     if b.get("seed", {}).get("pattern") is not None else
                     {"source": b["seed"]["fill"]}
                     if b.get("seed", {}).get("fill") in _page_side.FILLS else
                     # a map KernelBox measured in place echoes its fill, which checked_maps
                     # held to the block's bytes (mcp_result.check_seed_echo)
                     {"source": "inline", "measured_on": b["measured_on"]}
                     if "measured_on" in b else
                     {"source": "inline" if "seed" in b else "zeros"}) for b in prof.buffers]
    why = mcp_result.check_seed_echo(res, seed_expects)
    if why is not None:
        return why, None, None
    for key in ("seeds", "kernels"):
        if isinstance(res.get(key), list):
            ncu[key] = res[key]
    worker_report = res.get("report") or {}
    why = _tma_map_mismatch(prof.ncu_args, worker_report)
    if why is not None:
        return why, "tma_desc_not_confirmed", None
    if prof.cubin.param_row is not None:
        why = _iv.check_param_image_echo(worker_report, prof.cubin.param_row, prof.ncu_args)
        if why is not None:
            return why, "param_image_not_confirmed", None
    if prof.families:
        why = _echo_refusal(res, prof.want)
        if why is not None:
            return ("the boundary did not run the profile this request asked for: " + why,
                    None, _redeploy_hint(prof.families))
    return None, None, None


def _tma_map_mismatch(ncu_args: list, worker_report) -> Optional[str]:
    """Why nothing confirms the worker encoded the sent tensor maps against those buffers."""
    want_maps = [{"step": 0, "kind": a["tma_desc"]["kind"],
                  "index": a["tma_desc"]["index"],
                  "offset": a["tma_desc"].get("offset", 0)}
                 for a in ncu_args if isinstance(a, dict) and "tma_desc" in a]
    got_maps = worker_report.get("tma_desc_maps") if isinstance(worker_report, dict) else None
    if not want_maps or (
            isinstance(got_maps, list) and len(got_maps) == len(want_maps)
            and all(isinstance(g, dict) and set(g) == set(w)
                    and all(type(g[k]) is type(w[k]) and g[k] == w[k] for k in w)
                    for g, w in zip(got_maps, want_maps))):
        return None
    return (f"this profile sent {len(want_maps)} tensor "
            f"map(s) {want_maps} and the worker's "
            f"report.tma_desc_maps is {got_maps!r}: "
            "nothing confirms it encoded them against those buffers")


# ---------------------------------------------------------------------------------------------
# What a profile stores, and its reply


def _record_and_reply(cfg: _OpConfig, prof: _Profile, res: dict, execution, ncu: dict,
                      elapsed_ms: int) -> Reply:
    target, want, args = prof.target, prof.want, prof.args
    pid, look = target.held.patch_id, target.look
    # a pending profile must never inherit the previous version's identity
    version_id = (None if target.phase_a else look.vid if look is not None
                  else artifact_version_id(cfg, target.name))
    run_block = _run_block(prof, version_id)
    defines = look_measure.measured_defines(cfg, target.name, look)
    run_id = new_run_id()
    created_at = utc_stamp()
    cubin_sha = sha256_bytes(prof.cubin.gated)
    # The report and its page are the run's two captures, published after the run that owns
    # them (two, because retention removes old reports and keeps their small pages). A capture
    # that cannot be published takes the run back, and the run takes the other capture with it,
    # so a profile is stored whole or not at all. A phase-A build has no run to own them, so it
    # stores neither.
    with contextlib.ExitStack() as held:
        report_stage = page_stage = None
        if not target.phase_a:
            report_stage, page_stage = (held.enter_context(c)
                                        for c in run_captures(cfg, run_id, target.name))
        report_meta, source_meta, source_page, ncu_file = _report_and_page(
            cfg, prof, res, execution, run_id, version_id, created_at, cubin_sha, report_stage,
            page_stage)
        collect = want.collect()
        record = profile_diff.build_record(
            run_id=run_id, artifact=target.name, version_id=version_id,
            stack_version=prof.stack_version, patch_id=pid,
            cubin_sha256=cubin_sha, kernel=args.symbol,
            launch=prof.launch, launch_count=want.launch_count, profile_mode=want.mode,
            sections=want.sections, metrics_requested=collect["metrics"],
            metrics=ncu["metrics"], summary=ncu["summary"],
            gpu=(execution or {}).get("gpu"),
            input_spec={"resolved": args.inputs, "applied": True},
            # the resolved counts and scalars, not request intent, are the workload's identity
            args_spec=args.args_spec,
            # the applied clock comes from the worker's evidence, never inferred from the request
            clock=(res.get("report") or {}).get("clock"),
            cache_control=(res.get("report") or {}).get("cache_control"),
            # null from a KernelBox that does not send it, never a guess
            ncu_version=res.get("ncu_version"),
            report=report_meta, created_at=created_at)
        record["gpu_type"] = target.gpu_type
        if getattr(want, "preset", None) == "sides":
            # kept with the record, so profile_get reads the preset and its block back
            from .profile_sides import sides_summary
            record.update(preset=want.preset, sides=sides_summary(ncu["metrics"]))
        if look is not None:
            record.update(measured_version_id=look.vid, measured_from="look")
        persisted = False
        if not target.phase_a:
            persisted, report_meta = _catalogue(cfg, prof, run_id, version_id, created_at,
                                                cubin_sha, defines, execution, ncu, record,
                                                report_meta, source_meta, elapsed_ms)
    if persisted and (report_meta.get("stored") and report_stage.doc is None
                      or (source_meta or {}).get("stored") and page_stage.doc is None):
        # the run went before its captures landed (a delete of the kernel ran meanwhile), so they
        # were never published: the reply says what is kept, which is nothing
        persisted = False
        report_meta = {k: v for k, v in report_meta.items() if k != "download"}
        report_meta.update(stored=False, why=_NOT_KEPT)
        record["report"] = report_meta
        if source_meta is not None:
            source_meta = dict(source_meta, stored=False, why=_NOT_KEPT)
    if persisted and report_meta.get("stored"):
        with contextlib.suppress(OSError, items.ItemError):    # retention never fails the profile
            prune_reports(cfg, keep_run=run_id)
    payload = {"ok": True, "stage": "done", "name": target.name,
               "function": target.function, "symbol": args.symbol,
               "demangled": args.entry.get("demangled"), "patch_id": pid,
               "cubin_sha256": cubin_sha,
               "launch": prof.launch, "params": args.meta, "run": run_block,
               "launch_from": target.resolution.launch_from,
               "stored_launch": target.resolution.stored_used,
               **(defines or {}),
               **args.plan_reply,
               "runner": RUNNER_NAME, "ncu": ncu, "collect": collect,
               "ncu_version": record["ncu_version"],
               "input": {"resolved": args.inputs},
               "profile_record": dict(record, report=report_downloads(report_meta, run_id)),
               "report": report_downloads(report_meta, run_id),
               "diff": profile_read_ops.diff_against_reference(cfg, target.name, record),
               "run_id": run_id, "version_id": version_id,
               **(look.record() if look is not None else {}),
               "persisted": persisted,
               "elapsed_ms": elapsed_ms}
    note = clock_note(want.clock_control, record.get("clock"))
    if note is not None:
        payload["clock_note"] = note
    if "sides" in record:
        payload["sides"] = record["sides"]
    if source_meta is not None:
        payload["source"] = source_meta
    if ncu_file is not None:
        payload["ncu_file"] = ncu_file
    # the saved state the profiled bytes are (before instrumentation), which a client echoes as
    # expect_version (serve/expect_version.py); a look run names its own
    ex = target.held.expect
    payload.setdefault("measured_version_id", ex.vid if ex else
                       measured_build(cfg, target.name, pid, prof.cubin.gated)["measured_version_id"])
    if target.phase_a:
        payload["phase_a"] = True
        # a pending page rides the reply: no durable row can own it
        if source_page is not None:
            payload["source_page"] = source_page
        payload["persist_note"] = (
            "phase-A profile: not catalogued — the build has no version id "
            "until its split+verify lands; re-profile after the upgrade for "
            "a version-keyed record")
    elif not persisted:
        payload["warning"] = (
            "the measurement is real but it was NOT catalogued: writing "
            f"{os.path.join(cfg.data_dir, 'rindex.json')} failed, so this "
            "profile will not appear in /api/profile_diff and its run id "
            "will not resolve. Check the data dir is writable.")
    if execution:
        payload["execution"] = execution
    return 200, payload


def _run_block(prof: _Profile, version_id) -> dict:
    """The reply's ``run`` block: the launch, inputs and identity this profile ran."""
    cubin, look = prof.cubin, prof.target.look
    run_rec = {"schema": _PROFILE_SCHEMA, "kernel": prof.target.function,
               "launch": prof.launch,
               **({"param_bytes": cubin.param_bytes} if cubin.param_bytes else {}),
               **({"cluster_injected": cubin.cluster_info["cluster"],
                   "dispatched_sha256": cubin.cluster_info["sha256"]}
                  if cubin.cluster_info else {}),
               "input": {"resolved": prof.args.inputs, "applied": True,
                         "note": "NCU profile buffers carry sassrun's deterministic seeds"},
               "stack_version": prof.stack_version, "runner": RUNNER_NAME}
    if prof.target.gpu_type is not None:
        run_rec["gpu_type"] = prof.target.gpu_type
    if version_id is not None:
        run_rec["version_id"] = version_id
    if look is not None:
        run_rec.update(look.record())
    return run_rec


_NOT_KEPT = ("the run was removed before its report and page were kept (a delete of the kernel "
             "ran meanwhile), so this profile is not stored")


def run_captures(cfg: _OpConfig, run_id: str, kernel: str) -> tuple:
    """The two capture stages of profile run ``run_id`` (captures.run_capture), report first. The
    report is the run's bulk file (``role="payload"``); the page is small and is the run's result."""
    return (captures.run_capture(cfg.data_dir, run_id, captures.NCU, kernel=kernel,
                                 iid=report_capture_id(run_id), role="payload"),
            captures.run_capture(cfg.data_dir, run_id, captures.NCU, kernel=kernel,
                                 iid=page_capture_id(run_id)))


def _report_and_page(cfg: _OpConfig, prof: _Profile, res: dict, execution, run_id: str,
                     version_id, created_at: str, cubin_sha: str, report_stage, page_stage):
    """``(report_meta, source_meta, source_page, ncu_file)``: the kept .ncu-rep and the
    per-instruction page read from it. A phase-A build has no catalog identity, so nothing is
    stored for it. ``ncu_file`` is None: the report stays on the server."""
    target, want = prof.target, prof.want
    worker_report = res.get("report") or {}
    fetched = (None, {})
    ncu_file = None
    # a phase-A build's report has nowhere to be stored
    if want.want_source or (want.want_report and not target.phase_a):
        with stages.span("ncu:report"):
            fetched = _report_bytes(worker_report, report_max_bytes=want.report_max_bytes,
                                    report_sink=want.report_sink, res=res)
    if target.phase_a:
        report_meta = {"requested": bool(want.want_report), "stored": False,
                       "why": ("phase-A profile: the .ncu-rep is not stored "
                               "— the build has no version id until its "
                               "split+verify lands; re-profile after the "
                               "upgrade for a stored report")}
    else:
        report_meta = _persist_report(
            cfg, stage=report_stage, run_id=run_id, name=target.name, function=target.function,
            stack_version=prof.stack_version, worker_report=worker_report,
            requested=want.want_report, report_max_bytes=want.report_max_bytes,
            report_sink=want.report_sink, fetched=fetched)
        if want.report_note and not want.want_report:
            report_meta = {"requested": True, "stored": False, "skipped": True,
                           "why": want.report_note}
        elif want.report_note:
            report_meta["note"] = want.report_note
    source_meta = dict(want.source_skip) if want.source_skip is not None else None
    source_page = None
    if want.want_source:
        from .run import cubin_arch
        with stages.span("ncu:source"):
            source_meta, source_page = _persist_source(
                cfg, run_id=run_id, name=target.name, function=target.function,
                symbol=prof.args.symbol, stack_version=prof.stack_version,
                raw=fetched[0], fetch_facts=fetched[1],
                cubin_bytes=prof.cubin.gated, arch=cubin_arch(target.held.path),
                identity={"patch_id": target.held.patch_id, "version_id": version_id,
                          "cubin_sha256": cubin_sha,
                          "profile_mode": want.mode, "created_at": created_at,
                          "gpu_type": target.gpu_type, "launch": prof.launch,
                          "gpu": (execution or {}).get("gpu")},
                stage=page_stage, report_ext=report_ext_of(worker_report.get("filename")))
    return report_meta, source_meta, source_page, ncu_file


def _catalogue(cfg: _OpConfig, prof: _Profile, run_id: str, version_id, created_at: str,
               cubin_sha: str, defines, execution, ncu: dict, record: dict, report_meta: dict,
               source_meta, elapsed_ms: int):
    """``(persisted, report_meta)``: the run row written and read back before any link is
    advertised (a write may still diverge)."""
    target, want, look = prof.target, prof.want, prof.target.look
    persist_run_record(cfg, {
        "kind": "profile", "artifact": target.name, "function": target.function,
        "patch_id": target.held.patch_id, "stack_version": prof.stack_version, "ok": True,
        "version_id": version_id, "created_at": created_at,
        "cubin_sha256": cubin_sha,
        **(look.record() if look is not None else {}),
        **(defines or {}),
        "runner": RUNNER_NAME, "gpu_type": target.gpu_type,
        "gpu": (execution or {}).get("gpu"),
        "submission_id": (execution or {}).get("submission_id"),
        "ncu_summary": ncu["summary"],
        "profile_mode": want.mode, "sections": list(want.sections),
        "report": {k: report_meta.get(k)
                   for k in ("requested", "stored", "filename", "bytes")},
        "profile": record,
        **({"source": {k: source_meta[k] for k in _SOURCE_ROW_KEYS
                       if k in source_meta}} if source_meta else {}),
        "elapsed_ms": elapsed_ms, "launch": prof.launch,
        # a re-read says so too
        **({"launch_plan_mismatch": prof.args.plan_reply["launch_plan_mismatch"]}
           if prof.args.plan_reply.get("launch_plan_mismatch") else {})}, run_id=run_id)
    persisted = any(e.get("id") == run_id
                    for e in profile_read_ops.profile_rows(cfg, target.name))
    if not persisted:
        report_meta = dict(report_meta)
        report_meta.pop("download", None)
        report_meta["why"] = (
            "the profile could not be catalogued in rindex.json, so this "
            "report cannot be looked up by run id"
            + (f" (the file is on disk as {report_meta['filename']})"
               if report_meta.get("filename") else ""))
    return persisted, report_meta
