"""Run preparation: one launch resolved and validated in run order, before any
dispatch."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

from rsi_core import launch_attrs as _rla

from ... import gridsym, sasspatch, stages, verifications
from ...abi import HEAD_ELEMS as _HEAD_ELEMS, readback_total_bytes as _rb_budget
from ...names import twin_name
from ...launch.inputs import h5_loads
from ...plan_eval import SM_MAP_FILLS as _SM_MAP_FILLS
from ...sasspatch import (_MAX_BUF_ELEMS as _RUN_MAX_BUF_ELEMS,
                          _MAX_GEN_BUF_BYTES as _RUN_MAX_GEN_BUF_BYTES,
                          _MAX_READBACK as _RUN_MAX_READBACK,
                          _validate_args_spec as _shared_validate_spec)
from .. import early_run, run_digests, sanitize_ops
from ..patches import (_failed_refusal, _find_cubin, _find_source, _history_load_refusal,
                       _load_patches, _no_cubin_refusal)
from ..validate import (_OpConfig, _artifact_dir, _check_launch_bounds, _checked_dir, _dim,
                        _req_name, refuse)
from ..verdict import schedule_warning
from .base import bad_request, codeless_refusal, req400
from .kernel_source import cubin_function_names
from .gpu import _resolve_symbolic_grid, gpu_arch_lock_refusal, validated_gpu_type, where_block
from .inputs import (apply_sm_side, resolve_inputs, run_total_cap,
                     total_alloc_refusal, normalize_arg_keys)
from .readback import (STORAGE_REFUSAL, _compare_capture_refusal, asked_storage, cut_to_budget,
                       per_gpu_copy_plan, collected_storage, early_storage_serves, resolve_args,
                       compare_side0_args, resolve_storage, storage_reply)
from .verdict import (SWEEP_COMPARE_SEAM, SWEEP_SEAM, artifact_nvcc_flags, _pinned_plan_refusal,
                      _ref_supply_refusal, _sweep_judged, _sweep_predicate)
from .launch_args import launch_inputs
from .plan_layers import (_apply_bench_pre, _apply_bench_span, _apply_plan_outputs,
                          _apply_plan_probe_roles,
                          _apply_plan_probes, _apply_plan_shape, _load_expected, _mark_plan_not_judged,
                          _probe_expected_refusal, bind_plan_tensor_maps, capture_probes,
                          mark_argmax_rows, plan_args_renamed, pre_reference_refusal,
                          span_ref_order_refusal)
from .entry import (apply_plan_param_bytes, serve_entry_args, import_run_block,
                    imported_needs_launch)
from .resolve import (_early_ran_requested_plan, _plan_override_refusal, launch_plan_reply,
                      plan_reply_of, resolve_launch)
from .default_launch import DEFAULT_BLOCK, DEFAULT_GRID, default_launch_block, signal_default_launch
from .gates import (PENDING_PATCH_KEYS, _PHASE_A_TOKEN_FROM_BODY, _dry_run_arch_refusal,
                    _early_result_deliverable, gate_base, _inline_sass_twin_refusal,
                    judged_base_bytes, _phase_a_gone,
                    _promotion_note, recorded_cubin_bytes, resolve_phase_a_cubin)


# Every key /api/sassrun reads, directly or through resolve_launch (documented in
# serve/op_schemas.py); textedit._RUN_VOCAB is the subset a SASS-edit run may carry.
SASSRUN_KEYS = frozenset({
    "name", "function", "patch_id", "compare", "ref", "expected", "phase_a", "early_run_token",
    # a saved state's frozen build, measured alone (serve/look_measure.py)
    "version_id",
    # the state the held cubin must be (serve/expect_version.py)
    "expect_version",
    "dry_run", "stored_launch", "remember", "plan", "shape", "grid", "block", "shmem", "dims",
    "args", "input", "input_checks", "gpu_type", "timeout", "cooperative", "bench", "sanitize",
    # the determinism check: the run under test N times from the same start state
    "repeat",
    # the Timing tab's phased-timing choice (serve/phased_timing_bench.py)
    "phased_timing",
    "numscope", "readback", "readback_storage", "readback_elements", "capture",
    "session", "sol", "same_as", "same_as_outputs",
    # the page saves the run's .h5 as it arrives
    "download_files",
    # compare only: side 0's own launch (_side0_launch)
    "ref_launch",
    # dry_run "submit" only: "ref" ships staged cubin refs (serve/cubin_ref.py)
    "cubins",
    # the CPU audit of the cubin the run sends, before any GPU (lineinfo_split/static_audit.py)
    "static_audit",
    # read by the dispatcher (serve/run_pending.py), never by the op
    "wait_s",
    # one ktime hang capture of the launch instead of a judged run (serve/hang_snapshot.py)
    "hang_snapshot",
    # the op's KernelBox calls' wait for a placement (kbox_client.placement_wait_s)
    "placement_wait_s"})


def _state_of_kernel(cfg, name, desc) -> bool:
    """Whether a compare's reference is a saved state of ``name`` (look_measure's rule), so its own
    plan is this kernel's ledger's to know. A state of its reference twin is not, because the twin
    launches under its kernel's plan in force (tests/test_plan_follows_twin.py), so the ledger keeps
    no row for it and owes none. Never raises."""
    from .. import look_measure
    from ..agent_copy import family
    from ...versions import alias_names
    try:
        if not (desc and look_measure.version_of(cfg.data_dir, name, desc.get("id"), desc,
                                                 cfg.workdir)):
            return False
        # the twins members adds past the kernel's own family, matched by their own artifact and
        # heads only: a family member named like a twin (solo__ref, an agent copy's) stays a member
        own = set(family(cfg.workdir, name) if cfg.workdir else [name])
        art = (desc.get("resources") or {}).get("original_artifact")
        return not any(art == t + ".json" or alias_names(cfg.data_dir, t + ".json", desc)
                       or alias_names(cfg.data_dir, "current:" + t, desc)
                       for t in look_measure.members(cfg.data_dir, cfg.workdir, name)
                       if t not in own)
    except Exception:                               # noqa: BLE001 — unknown: not this kernel's
        return False


def _file_sha(path) -> Optional[str]:
    """A cubin's sha256, or None when it cannot be read."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except (OSError, TypeError):
        return None


def _side0_launch(raw, launch_wire: dict, cluster, cooperative: bool,
                  imported: bool) -> Tuple[dict, Optional[str]]:
    """Side-0 launch: `ref_launch` plus the run's other keys -> (wire launch, None) or ({}, why).

    Two kernels of one computation often launch differently, and one launch for
    both skews the A/B. Literal dims only."""
    if not isinstance(raw, dict) or not raw or set(raw) - {"grid", "block", "shmem"}:
        return {}, ("'ref_launch' is {grid, block, shmem} (any of them): side "
                    "0's own launch; a key left out is the run's")
    nulls = sorted(k for k, v in raw.items() if v is None)
    if nulls:
        return {}, (f"ref_launch.{nulls[0]} is null: omit the key to keep the "
                    "run's, or give a value")
    if imported:
        return {}, ("'ref_launch' cannot re-launch an imported kernel: its "
                    "captured parameter buffer belongs to one launch")
    try:
        grid = (_dim(raw["grid"], (1, 1, 1)) if "grid" in raw else tuple(launch_wire["grid"]))
        block = (_dim(raw["block"], (32, 1, 1)) if "block" in raw else tuple(launch_wire["block"]))
    except (ValueError, TypeError) as e:
        return {}, f"ref_launch: {e}"
    why = _check_launch_bounds(grid, block)
    if why is not None:
        return {}, f"ref_launch: {why}"
    shmem = raw.get("shmem", launch_wire.get("shmem", 0))
    why = sasspatch.shmem_over_cap(shmem)
    if why is not None:
        return {}, f"ref_launch: {why}"
    if cluster is not None:
        why = sasspatch.cluster_launch_error(cluster, grid, cooperative)
        if why:
            return {}, f"ref_launch: the plan's cluster: {why.partition(': ')[2]}"
    pref = (launch_wire.get("launch_attrs") or {}).get("preferred_cluster")
    if pref and (why := _rla.preferred_vs_grid(pref, grid)):
        return {}, f"ref_launch: the plan's preferred_cluster: {why} (preferred_cluster_grid)"
    out = dict(launch_wire, grid=list(grid), block=list(block), shmem=shmem)
    if "grid" in raw:
        out.pop("grid_expr", None)  # side 0's grid is literal
    return out, None


def _numscope_salt(symbol, launch, pid, ref_launch=None, ref_grid_expr=None) -> str:
    """Numscope report identity: one report per side-0 launch; unchanged without ref_launch."""
    salt = "%s|%s|p%s" % (symbol, launch, pid)
    if not ref_launch:
        return salt
    return salt + "|ref%s" % (ref_launch,) + (
        "|%s" % (ref_grid_expr,) if ref_grid_expr else "")


def _side_launch_view(launch: dict, sym_view: dict, ref_launch) -> dict:
    """A side's reply launch plus symbolic-grid view keys, unless it ran ref_launch's own grid."""
    if isinstance(ref_launch, dict) and "grid" in ref_launch:
        return dict(launch)
    return dict(launch, **sym_view)


def _acquired_launch_facts(prepared):
    return {
        "params": prepared.params, "launch": prepared.launch,
        "dims": prepared.dims, "launch_from": prepared.resolution.launch_from,
        "inputs": prepared.inputs, "demangled": prepared.entry["demangled"],
        "symbol": prepared.symbol, "nthreads": prepared.nthreads,
        "where": where_block(prepared.gpu_type, prepared.subject.path),
        "limits": _launch_limits(),
        "plan_args_renamed": prepared.plan_reply.get("plan_args_renamed"),
        "tensor_maps_unbound": prepared.tensor_maps_unbound,
    }


def preview_launch_facts(cfg, name, function, *, body, context=None, arch_gate=True):
    """Read effective active-plan facts through run's hermetic preparation. ``arch_gate``
    False: facts for building a plan, which a stored launch over the GPU's shared-memory
    maximum, or a default input that the build's silicon lacks, must not block (the plan being
    built may replace it)."""
    request = dict(body, name=name, function=function, dry_run=True)
    prepared, reply = prepare_launch(cfg, request, query=True, context=context,
                                     arch_gate=arch_gate)
    if reply is not None:
        return None, reply
    reply = _preview_arch_refusal(prepared) if arch_gate else None
    if reply is not None:
        return None, reply
    return _acquired_launch_facts(prepared), None


def plan_launch_facts(cfg, name, function, *, body=None, context=None):
    """Read construction facts without evaluating the plan being constructed."""
    facts, refusal = preview_launch_facts(
        cfg, name, function, body=dict(body or {}, plan=False), context=context, arch_gate=False)
    if refusal is not None:
        return None, refusal
    return {key: facts[key] for key in
            ("params", "launch", "dims", "launch_from", "inputs", "demangled")}, None


def source_launch_facts(cfg, name, cubin, function):
    """Construction facts for an unsaved source's actually compiled cubin."""
    geometry, refusal = launch_geometry({})
    if refusal is not None:
        return None, None, refusal
    grid, block, _shmem, _mult, _raw = geometry
    entry, symbol, spec, params, dims, refusal = serve_entry_args(
        cfg, name, cubin, function, math.prod(grid) * math.prod(block), None, stage="run")
    if refusal is not None:
        return None, None, refusal
    _spec, inputs, refusal = resolve_inputs(spec, params, None, cfg)
    if refusal is not None:
        return None, None, refusal
    return {"params": params, "launch": {"grid": list(grid), "block": list(block)},
            "launch_from": {"grid": "default", "block": "default"},
            "inputs": inputs, "dims": dims, "demangled": entry.get("demangled")}, symbol, None


def _launch_limits():
    """The serve's acquisition limits, also serialized by the public dry run. The all-buffers cap
    is the one the run's boundary gets (run_total_cap), and ``max_total_bytes_from`` names its
    setting when a boundary's own cap applies, so a reply without one is the same as before."""
    total, setting = run_total_cap()
    return {"max_buffer_elems": _RUN_MAX_BUF_ELEMS, "max_gen_buffer_bytes": _RUN_MAX_GEN_BUF_BYTES,
            "max_total_bytes": total,
            **({"max_total_bytes_from": setting} if setting != "KSCOPE_RUN_MAX_TOTAL_BYTES" else {}),
            "max_read_back": _RUN_MAX_READBACK, "max_read_back_total_bytes": _rb_budget()}


def _launch_history(cfg, name, *, create=True):
    if create:
        _artifact, dir_err = _artifact_dir(cfg.workdir, name)
    else:
        _artifact, dir_err = _checked_dir(
            cfg.workdir, name, "artifact directory", "the server workdir", create=False)
    if dir_err is not None:
        return None, codeless_refusal(200, "persist", dir_err)
    pj = _load_patches(cfg.workdir, name)
    load_refusal = _history_load_refusal(pj, name)
    if load_refusal is not None:
        return None, load_refusal
    return pj, None


def _import_launch_body(cfg, name, body):
    # An imported kernel may go by its DSL name; its plan and launch spec are keyed by symbol.
    if isinstance(body.get("function"), str):
        from ..import_ops import import_symbol, read_marker
        if read_marker(cfg.workdir, name) is not None:
            _isym = import_symbol(cfg, name, body["function"])
            if _isym and _isym != body["function"]:
                body = dict(body, function=_isym)
    return body


def launch_geometry(body):
    """A launch's geometry as the Run checks it -> ((grid, block, shmem, grid multiplier, raw grid),
    None), or (None, the 400 refusal): a dimension, the thread and grid caps, the shared memory cap.
    run_preboot asks it too, so a launch the Run will refuse boots no GPU."""
    # The symbolic grid's syntax is checked here; its number needs the target GPU.
    try:
        _gmult, _graw = gridsym.split(body.get("grid"))
    except gridsym.GridSymbolError as e:
        return None, bad_request(str(e))
    try:
        grid = None if _gmult is not None else _dim(_graw, DEFAULT_GRID)
        block = _dim(body.get("block"), DEFAULT_BLOCK)
    except (ValueError, TypeError) as e:
        return None, bad_request(str(e))
    if grid is not None:
        why = _check_launch_bounds(grid, block)
        if why is not None:
            return None, bad_request(why)
    shmem = body.get("shmem", 0)
    # 233472: the opt-in dynamic smem ceiling the worker requests; the device decides below it.
    why = sasspatch.shmem_over_cap(shmem)
    if why is not None:
        return None, bad_request(why)
    return (grid, block, shmem, _gmult, _graw), None


def _static_smem_section(data, symbol, arch) -> Optional[tuple]:
    """``(arch, bytes)``: the canonical arch and the size of the kernel's .nv.shared.<symbol>
    section (0 when it has none), where that section's meaning is measured; else None. sm_90a+
    sections hold the 1 KiB system area too (analysis/reliability_step1); sm_89's are
    the user's bytes."""
    from rsi_core.arches import ARCH_ALIAS, canonical_arch
    from ...cubin_cluster import ClusterError, _sections
    from ...ktime.model import SMEM_BASE_MEASURED
    arch = canonical_arch(arch) if isinstance(arch, str) else None
    arch = ARCH_ALIAS.get(arch, arch)
    if data is None or not (arch in SMEM_BASE_MEASURED or arch == "sm_89"):
        return None
    # the section's meaning is measured per arch: a cubin built for another one is unread
    sm = ((int.from_bytes(bytes(data[48:52]), "little") >> 8) & 0xFF
          if len(data) >= 52 and bytes(data[:4]) == b"\x7fELF" else None)
    if sm is None or f"sm_{sm}" != arch.rstrip("af"):
        return None
    try:
        hit = _sections(bytes(data)).get(f".nv.shared.{symbol}")
    except ClusterError:
        return None
    return arch, (hit[1][5] if hit else 0)


def _static_smem_user_bytes(data, symbol, arch) -> int:
    """The kernel's own static shared bytes (:func:`_static_smem_section` less the system area
    where the section holds it), else 0, and only the dynamic bytes are checked."""
    from ...ktime.model import SMEM_BASE_MEASURED, SMEM_SYSTEM_BYTES
    got = _static_smem_section(data, symbol, arch)
    if got is None:
        return 0
    arch, size = got
    return max(0, size - SMEM_SYSTEM_BYTES) if arch in SMEM_BASE_MEASURED else size


def _smem_gate(gpu_type, cubin_path, symbol, shmem, pending=None, side=""):
    """``(refusal, reach)``. The refusal is ``smem_over_arch_limit`` when the target GPU's arch is
    known and the block's shared memory passes its per-block maximum (docs/RUN_CAPS.md), else
    None. ``reach`` is the reply's ``smem_reach`` warning when one of the kernel's shared rows
    reaches past the shared memory the launch gives it (run/smem_reach.py), else None.
    An unknown arch refuses and warns of nothing: the GPU decides below the worker's ceiling."""
    from ..validate import _arch_for_gpu_type
    from .gpu import in_tree_sm_arch
    from .smem_reach import shared_extent_warning
    arch = _arch_for_gpu_type(gpu_type) or in_tree_sm_arch(gpu_type)
    if arch is None:
        return None, None
    data = pending
    if data is None:
        try:
            with open(cubin_path, "rb") as f:
                data = f.read()
        except (OSError, TypeError):
            data = None
    why = sasspatch.shmem_over_arch_cap(shmem, arch, _static_smem_user_bytes(data, symbol, arch))
    if why is not None:
        return refuse(400, "request", "smem_over_arch_limit",
                      f"{side}{gpu_type} ({arch}) cannot launch this block: {why}",
                      hint="lower smem (the plan's smem or the request's shmem), or pick a GPU "
                           "with more shared memory per block (gpu_type)"), None
    section = _static_smem_section(data, symbol, arch)
    if section is None:
        return None, None
    reach = shared_extent_warning(data, symbol, section[0], section[1], shmem)
    return None, (dict(reach, warning=side + reach["warning"]) if reach and side else reach)


def _launch_cooperative(body):
    # An explicit false beats a plan's true: the plan layer only fills absent keys.
    cooperative = body.get("cooperative", False)
    if not isinstance(cooperative, bool):
        return None, bad_request("'cooperative' must be a boolean (true asks for a cooperative "
                                  "grid launch — what grid.sync() needs; the whole grid must fit "
                                  "on the GPU at once) or absent")
    return cooperative, None


def launch_timeout(body):
    run_timeout = body.get("timeout", 5.0)
    number = (not isinstance(run_timeout, bool) and isinstance(run_timeout, (int, float))
              and math.isfinite(run_timeout))
    # 60 s, or an operator's raised ceiling in the serve that works for an install's owner
    most = sasspatch.run_timeout_max_s()
    if most > sasspatch.RUN_TIMEOUT_MAX_S and not (number and 0.05 <= run_timeout <= sasspatch.RUN_TIMEOUT_MAX_S):
        # a raised serve asks the selected KernelBox whether it takes as much, so the ceiling it
        # accepts under and names in a refusal is the one that holds. A timeout up to 60 s asks
        # nothing, so a dry run and every run at the default read no capabilities here
        from ... import mcp_exec
        most = mcp_exec.run_watchdog_cap_s()
    if not number or not 0.05 <= float(run_timeout) <= most:
        return None, bad_request("bad 'timeout': per-launch seconds must be a finite number in "
                                  f"[0.05, {most:g}]")
    run_timeout = float(run_timeout)
    return run_timeout, None


def _launch_benchmark(body, *, plan_wire=None, notes=None, from_plan=False):
    """The request's benchmark block -> ``(block or None, refusal or None)``, under its
    ``phased_timing`` choice (serve/phased_timing_bench.py), whose ``bench_note`` goes on
    ``notes`` when given. An untimed request ignores the choice, without a note."""
    bench = body.get("bench")
    # false beats a plan's bench; true means the plan's bench table (swapped in by
    # resolve_launch) or DEFAULT_BENCH.
    from ...plan_eval import DEFAULT_BENCH
    from ..phased_timing_bench import choice_refusal, wire_bench
    bad = choice_refusal(body)
    if bad is not None:
        return None, bad
    if bench is False:
        bench = None
    elif bench is True:
        bench = dict(DEFAULT_BENCH)
    if bench is not None:
        if not isinstance(bench, dict):
            return None, bad_request("'bench' must be an object, true (the default benchtime "
                                      f"{DEFAULT_BENCH['benchtime']} s / warmup "
                                      f"{DEFAULT_BENCH['warmup']}), false, or absent")
        bench, note, bad = wire_bench(body, bench, plan_wire=plan_wire, from_plan=from_plan)
        if bad is not None:
            return None, bad
        if note and notes is not None:
            notes.append(note)
        left_out = pre_left_out(plan_wire, bench, note)
        if left_out and notes is not None:
            notes.append(left_out)
    return bench, None


def sweep_note(plan_wire, bench, body) -> Optional[str]:
    """The note for a timed run of a plan that declares two or more points, or None: a run per point
    pays a call's fixed cost each time, and help {topic: "speed"} says when one sweep call times them
    together (docs/SLOW_PLANS.md §4). It names no sweep call of its own, because a sweep cannot carry
    every choice a run makes (a version_id, phased_timing, the reference launch a plan gives its ref),
    and what each point reads back, which decides how many points one dispatch takes, is not known
    here. A dry run gets none, since the sweep exports each of its points as one."""
    points = (plan_wire or {}).get("sweep_points")
    if bench is None or body.get("dry_run") or not isinstance(points, int) or points < 2:
        return None
    return (f"this plan declares {points} points, and a run per point pays a call's fixed cost each time: "
            "help {topic: \"speed\"} says when one sweep call times them together")


def pre_left_out(plan_wire, bench, note=None) -> Optional[str]:
    """The note for a timed run whose plan sets bench.pre and whose bench does not carry it, or
    None: a request's own bench table replaces the plan's (else sweeps and runs
    were timed without the pre-phase the plan named, with nothing saying so). A phased run's note
    already says it left the pre-phase out."""
    from ...plan_eval import PRE_KEY
    planned = (plan_wire or {}).get("bench")
    pre = planned.get(PRE_KEY) if isinstance(planned, dict) else None
    if pre is None or not isinstance(bench, dict) or PRE_KEY in bench \
            or f"bench.{PRE_KEY}" in str(note or ""):
        return None
    fn = pre.get("function") if isinstance(pre, dict) else pre
    if bench.get("phased") is not None:
        return (f"the plan's bench.pre ({fn}) did not run: a phased run times its launches back "
                "to back, with no pre-phase between them")
    return (f"the plan's bench.pre ({fn}) did not run: this request's bench replaces the plan's "
            "bench table, so pass bench: true to time with the plan's table, or put pre in the "
            "request's bench")


def _launch_target_grid(cfg, body, cubin_path, grid, block, mult, raw, *, allow_probe, exec_side=None):
    gpu_type, gt_err = validated_gpu_type(body, cfg, cubin_path=cubin_path)
    if gt_err is not None:
        return None, None, None, gt_err
    # A dry run stays hermetic: the worker-capability hint comes from the cached probe.
    grid_sym = None
    if mult is not None:
        grid, grid_sym, _gref = _resolve_symbolic_grid(mult, raw, gpu_type, allow_probe=allow_probe,
                                                       exec_side=exec_side)
        if _gref is not None:
            return None, None, None, _gref
        why = _check_launch_bounds(grid, block)
        if why is not None:
            return None, None, None, bad_request(why)
    return gpu_type, grid, grid_sym, None


def _launch_signature(cfg, name, base, function, nthreads, body, plan_wire, *, preview,
                      signature=None):
    with stages.span("resolve"):
        # host work before the GPU: symtab decode, demangle, maybe a libclang parse
        entry, symbol, args_spec, meta, dims, err = serve_entry_args(
            cfg, name, base, function, nthreads, body.get("dims"),
            **({"signature": signature} if signature is not None else {}))
    if err is not None:
        if body.get("version_id") and isinstance(err[1], dict) \
                and err[1].get("code") == "unknown_function" \
                and "matches no entry" in str(err[1].get("error") or ""):
            # a saved state is measured with the working
            # copy's launch, so its function is looked up in the working build (look_measure)
            err = (err[0], dict(err[1], hint=(
                f"If the name is spelled right: version_id {body['version_id']} measures that "
                "saved state's cubin with the working copy's plan and launch, so the function "
                "must also exist in the working build. To time two kernels against each "
                "other, build both in one source and give each side its own function; then "
                "no side needs a version_id")))
        return None, None, None, None, None, None, err
    # An imported kernel's parameters are the captured buffer a [param_bytes] plan replays.
    imp_entry = entry.get("import") if isinstance(entry, dict) else None
    plan_pb = plan_wire.get("param_bytes")
    if plan_pb is not None and imp_entry is None:
        return None, None, None, None, None, None, refuse(
            409, "plan", "plan_stale", "the plan's evaluation replays a captured parameter buffer, "
                                       "and this kernel is not an import — re-evaluate the plan")
    # An export ships the item a run would dispatch, so it refuses what the run
    # refuses; only a preview dry run goes on.
    if imp_entry is not None and not isinstance(plan_pb, dict) and not preview:
        return None, None, None, None, None, None, imported_needs_launch(cfg, name, function)
    # Tensor maps (docs/LAUNCH_PLAN.md §1.7); a preview lists an unbound map and goes on.
    args_spec, meta, tm_unbound, err = bind_plan_tensor_maps(
        args_spec, meta, plan_wire, verb="run", dry_run=preview)
    if err is not None:
        return None, None, None, None, None, None, err
    return entry, symbol, args_spec, meta, dims, tm_unbound, None


def _launch_arguments(args_spec, meta, body, plan_wire, *, sides=1, gate=True):
    plan_readback = plan_wire.get("readback")
    # the plan's `outputs` decide every role before anything reads one
    err = _apply_plan_outputs(args_spec, meta, plan_wire.get("outputs"), plan_wire.get("signature"))
    if err is not None:
        return None, None, err
    _apply_plan_probe_roles(args_spec, meta, plan_wire)
    # names become indices here, so the plan's readback cap sees the request's entry
    args_body, why = normalize_arg_keys(body.get("args"), meta)
    if why is not None:
        return None, None, req400(why)
    # A request that names no picks (an MCP agent, an HTTP client, kbox) keeps its derived
    # captures, as before the save line's picks: each buffer brings back the plan's
    # readback, else its first READBACK_ELEMS values (abi.derive_args), and the dispatch's head
    # and outputs-only shrinks and the cut to the budget apply as to any derived capture. Reading
    # it as "plan" made each output a default window, whose reply trim_default_values cuts to the
    # 10-value glimpse. Only a request that names picks (the page) takes the save line's rules.
    # The plan's readback is a setting its author wrote, so it is kept as written.
    picks = body.get("readback_elements")
    if plan_readback is not None:
        # The plan's readback caps what the request left unsized: an int all, a table those named.
        args_body = dict(args_body) if isinstance(args_body, dict) else {}
        for _pi, _a in enumerate(args_spec):
            if _a["kind"] != "buffer":
                continue
            if isinstance(plan_readback, dict):
                _cap = plan_readback.get(meta[_pi].get("name"))
                if _cap is None:
                    continue
            else:
                _cap = plan_readback
            _ent = dict(args_body.get(str(_pi)) or {})
            if "read_back" not in _ent:
                _ent["read_back"] = min(int(_cap), _RUN_MAX_READBACK)
                args_body[str(_pi)] = _ent
    args_spec, meta, err = resolve_args(args_spec, meta, args_body, sides=sides,
                                         readback_elements=picks,
                                         returns_values=gate, gated=gate)
    if err is not None:
        return None, None, err
    return args_spec, meta, None


def _launch_inputs(cfg, args_spec, meta, body, plan_wire, *, layers=None):
    def shaped(spec, params):
        _apply_plan_shape(spec, params, plan_wire.get("shape"))
    step, err = launch_inputs(cfg, args_spec, meta, verb="run", inp=body.get("input"),
                              plan=plan_wire, layers=layers, after_inputs=shaped)
    if err is None:
        err = _apply_plan_probes(step.spec, step.meta, plan_wire.get("probes"))
    if err is not None:
        return None, None, None, None, err
    return step.spec, step.inputs, step.tol, step.pack_note, None


def _launch_expected(cfg, plan_expected, args_spec, meta, *, sides=1, gate=True):
    # The pack layout landed after resolve_args' cap: re-check the physical total.
    err = total_alloc_refusal(args_spec, meta)
    if err is not None:
        return None, None, err
    # The plan's expected outputs, compared on the worker: a plain run gets a verdict
    # without a reference kernel.
    expected_map, expected_meta, err = _load_expected(cfg, plan_expected, args_spec, meta)
    if err is None:
        err = _probe_expected_refusal(args_spec, meta, expected_map)
    if err is not None:
        return None, None, err
    # A host-judged expected raised its buffer's readback after resolve_args' cut, so the rest
    # is cut again to fit.
    if gate:
        cut_to_budget(args_spec, meta, sides=sides)
    return expected_map, expected_meta, None


def _launch_spec_refusal(args_spec, function, *, preview):
    _vr = _shared_validate_spec(args_spec, function, allow_unbound_tensor_maps=preview)
    if _vr is not None:
        return bad_request(_vr.reason)
    # The quantized fills' layout gate: sasspatch cannot run it (no kernelbox there).
    from ...mcp_exec import quant_spec_refusal as _quant_refusal
    _qr = _quant_refusal(args_spec)
    if _qr is not None:
        return bad_request(_qr)
    return None


def _launch_view(plan_wire, grid, block, shmem, cooperative, grid_sym):
    # `launch` is the view replies and records show (with grid_expr, grid_num_sms);
    # `launch_wire` is what the dispatch sends, with grid_expr only when the worker
    # advertises run_cubin_grid_symbols. The plan's cluster rides both.
    plan_cluster = plan_wire.get("cluster")
    if plan_cluster is not None:
        _cw = sasspatch.cluster_launch_error(plan_cluster, grid, cooperative)
        if _cw:
            _code, _, _words = _cw.partition(": ")
            return None, None, None, refuse(400, "request", _code, f"the plan's cluster: {_words}")
    launch = {"grid": list(grid), "block": list(block), "shmem": shmem,
              **({"multi_gpu": plan_wire["multi_gpu"]} if "multi_gpu" in plan_wire else {}),
              **({"gpu_count": plan_wire["gpu_count"]} if "gpu_count" in plan_wire else {}),
              **({"exec": dict(plan_wire["exec"])} if "exec" in plan_wire else {}),
              **({"cooperative": True} if cooperative else {}),
              **({"cluster": [int(x) for x in plan_cluster]}
                 if plan_cluster is not None else {}),
              **({"launch_attrs": dict(plan_wire["launch_attrs"])}
                 if plan_wire.get("launch_attrs") else {})}
    launch_wire = launch
    _sym_view = {}
    if grid_sym is not None:
        if grid_sym["worker"]:
            launch_wire = dict(launch, grid_expr=grid_sym["expr"])
        _sym_view = {"grid_expr": grid_sym["expr"], "grid_num_sms": grid_sym["num_sms"]}
        launch = dict(launch, **_sym_view)
    return launch, launch_wire, _sym_view, None


@dataclass
class CaptureSubject:
    name: str
    base: str
    path: str
    patches: dict
    patch_id: int
    patch_record: object
    judged: object
    phase_a: bool = False
    look: object = None
    pending: object = None
    pending_patch: object = None
    reference_sha: object = None
    reference_token: object = None
    base_read: bool = False
    # the saved state these bytes must be (serve/expect_version.py), checked where they are read
    expect: object = None
    # the build a project request admitted, checked against the base where it is read
    built: object = None
    _bytes: object = field(default=None, init=False, repr=False)


def acquire_capture_subject(cfg, name, body, *, verb, look=None,
                            base=None, patches=None, phase_a=False,
                            pending=None, pending_patch=None,
                            gate_body=None, gate_pid=None,
                            allow_dry_run=False, promote=True,
                            phase_token=_PHASE_A_TOKEN_FROM_BODY, built=None, export=False):
    """Select one capture subject in the caller's acquisition order; its bytes are read later.
    ``export``: the bytes are staged for something else to run (a pair side, a sweep or climb
    item), so a ``look`` is not the request's own subject and its refusal offers no checkout."""
    # A public serve hands no imported kernel's uploaded cubin, nor an edit made from it, to a loader: only our own
    # ptxas build of its PTX runs there (import_ops.public_run_refusal). Every run, trace, timing and profile, and
    # every export a sweep, pair or CompileIQ runs, acquires its subject here first. A signature-only dry run loads
    # nothing, so it passes as the twin rule lets it pass (gate_base).
    if not (allow_dry_run and body.get("dry_run") is True):
        from ..import_ops import public_run_refusal
        refusal = public_run_refusal(cfg, name)
        if refusal is not None:
            return None, refusal
    from .. import expect_version
    # before the gate, which may promote a patch: a bad expectation refuses with nothing changed
    expect, refusal = expect_version.resolve(cfg, name, body, pending=pending)
    if refusal is not None:
        return None, refusal
    if base is None:
        if phase_a:
            base, refusal = resolve_phase_a_cubin(
                cfg, name, body, what=verb, allow_dry_run=allow_dry_run, token=phase_token)
            if refusal is not None:
                return None, refusal
        else:
            base = _find_cubin(cfg, name)
            if base is None:
                return None, _no_cubin_refusal(name, cfg)
    if patches is None:
        if phase_a and verb == "profile":
            patches = {}
        elif verb == "run":
            patches, refusal = _launch_history(cfg, name)
            if refusal is not None:
                return None, refusal
        else:
            patches = _load_patches(cfg.workdir, name)
            refusal = _history_load_refusal(patches, name)
            if refusal is not None:
                return None, refusal
    raw_pid = body.get("patch_id")
    if raw_pid is None or (phase_a and verb == "profile"):
        pid = 0
    elif isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid < 0:
        message = ("'patch_id' must be a positive recorded patch id "
                   "(int), or 0 for the original cubin, or absent")
        if verb in ("ktime", "sass_trace"):
            return None, req400(message)
        return None, bad_request(message)
    else:
        pid = raw_pid
    requested, judged = pid, None
    if not phase_a and look is None:
        pid, refusal, judged = gate_base(
            cfg, name, patches, gate_body if gate_body is not None else body,
            gate_pid if gate_pid is not None else pid, allow_dry_run=allow_dry_run, promote=promote,
            pending=pending_patch if pending is not None else None)
        if refusal is not None:
            return None, refusal
        if judged is not None:
            # and again by the bytes the gate judged, which the read checks, so an import that puts its cubin in
            # place between the first check and here is refused too
            from ..import_ops import public_run_refusal
            refusal = public_run_refusal(cfg, name, judged=judged)
            if refusal is not None:
                return None, refusal
    record = None
    if look is not None:
        from ..patches import frozen_version_gate
        refusal = frozen_version_gate(cfg, look.desc, action=verb, looked=not export)
        if refusal is not None:
            return None, refusal
        path = look.path
    elif pid == 0:
        path = base
    else:
        record = patches.get("patches", {}).get(str(pid))
        if record is None:
            from ..patches import unknown_patch_refusal
            return None, unknown_patch_refusal(cfg, name, pid, patches.get("patches", {}))
        from ..patches import _verification_gate
        refusal = _verification_gate(cfg, name, record, pid, action=verb)
        if refusal is not None:
            return None, refusal
        path = os.path.join(cfg.workdir, name, record["cubin"])
        if not os.path.exists(path):
            return None, refuse(404, "request", "cubin_missing",
                                f"patch p{pid} cubin file is missing on disk")
    expect = expect_version.promoted(expect, requested, pid, record, patches)
    return CaptureSubject(name, base, path, patches, pid, record, judged,
                          phase_a, look, pending, pending_patch, expect=expect,
                          built=built), None


def read_capture_subject(subject, *, verb):
    if subject._bytes is not None:
        return subject._bytes, None
    if subject.pending is not None:
        blob, refusal = subject.pending, None
    elif subject.phase_a:
        with open(subject.path, "rb") as f:
            blob, refusal = f.read(), None
    elif subject.reference_token is not None:
        blob, refusal = recorded_cubin_bytes(
            subject.path, subject.reference_sha, subject.name, subject.patch_id,
            verb=verb, ref=subject.reference_token)
    elif subject.look is not None and subject.path == subject.look.path:
        from .. import look_measure
        blob, refusal = look_measure.read(subject.look, subject.name)
    elif subject.patch_id == 0 or subject.base_read:
        blob, refusal = judged_base_bytes(
            subject.base, subject.judged, subject.name, subject.patch_id, verb=verb)
    else:
        blob, refusal = recorded_cubin_bytes(
            subject.path, (subject.patch_record or {}).get("sha256"),
            subject.name, subject.patch_id, verb=verb)
    if refusal is None and subject.expect is not None:
        # this very buffer is what goes out (ktime, sass_trace and profile instrument it after),
        # so a build landing after this check cannot change what was checked
        from .. import expect_version
        refusal = expect_version.check(subject.expect, blob, subject.name, subject.patch_id)
        if refusal is not None:
            return None, refusal
    if refusal is None and subject.built is not None:
        # a project request's own build: the base that goes out, or the base a patch's history
        # belongs to, read after the patch, must still be the build it admitted
        from .. import expect_version
        refusal = (expect_version.check_built(subject.built, blob, subject.name, 0)
                   if subject.path == subject.base else
                   expect_version.check_built_file(subject.built, subject.base, subject.name,
                                                   subject.patch_id)
                   or expect_version.check_built_apply(subject.built, subject.patch_record,
                                                       subject.name, subject.patch_id,
                                                       subject.patches))
        if refusal is not None:
            return None, refusal
    if refusal is None:
        subject._bytes = blob
    return blob, refusal


@dataclass
class LaunchContext:
    """Producer-owned evidence that a public JSON request cannot assert."""
    signature: object = None
    input_layers: object = None
    export_kind: object = None
    pending: object = None
    pending_patch: object = None
    early: object = None
    phase_token: object = None
    default_capture: object = None
    judge: object = None
    reference_side: object = None
    # the build a project request admitted (expect_version.Built): what goes out must still be it
    built: object = None
    # a sweep's sm_side map, measured once for all its exports (inputs.apply_sm_side's memo)
    sm_side: object = None
    # a compare sweep's or ref_compare pair's reference is the pin (ref: "ref"), so the pin's stored
    # predicate judges it (verdict._sweep_predicate); any other reference is judged by the plan. None, not
    # False, when unset: a plain run's context is all None, which hang_snapshot reads as a request of its own
    against_pin: Optional[bool] = None


@dataclass
class GuardedLaunch(LaunchContext):
    """Process-local checks for edits and ref_compare, outside the saved run snapshot format."""
    # Set when an edit stops waiting for this helper. A batch already sent runs to completion.
    pending_cancelled: object = None
    # ref_compare checks the working build after the run has staged its bytes.
    check_build: object = None

    def check_pending(self) -> None:
        if self.pending_cancelled is not None and self.pending_cancelled.is_set():
            # Only the edit's helper can get here. Its caller has already answered the timeout.
            from concurrent.futures import CancelledError
            raise CancelledError("The edit stopped waiting for its run.")


_CONTEXT_REQUEST_FIELDS = frozenset({
    "_compileiq_export", "_pending_cubin", "_pending_patch", "_early_cubin",
    "_phase_a_token", "_default_capture", "_judge_ctx", "_reference_side"})


def _request_launch_context(body):
    return LaunchContext(
        export_kind=body.get("_compileiq_export"), pending=body.get("_pending_cubin"),
        pending_patch=body.get("_pending_patch"), early=body.get("_early_cubin"),
        phase_token=body.get("_phase_a_token"), default_capture=body.get("_default_capture"),
        judge=body.get("_judge_ctx"), reference_side=body.get("_reference_side"))


@dataclass
class LaunchPreparation:
    cfg: object
    subject: CaptureSubject
    context: LaunchContext
    default_launch: object
    reference_default_launch: object
    resolution: object
    sm_side_uuid: object
    symbolic_view: object
    args: object
    authored_for: object
    bench: object
    capture_by_default: object
    capture_mode: object
    compare: object
    dims: object
    dry_run: object
    inputs: object
    entry: object
    expected: object
    expected_meta: object
    function: object
    gpu_type: object
    grid_symbol: object
    launch: object
    reference_wire: object
    launch_wire: object
    params: object
    nthreads: object
    pack_note: object
    param_bytes: object
    plan_reply: object
    predicate: object
    promotion_note: object
    readback_mode: object
    readback_storage: object
    reference_binding: object
    reference_path: object
    reference_defines: object
    reference_launch_request: object
    reference_launch: object
    reference_meta: object
    reference_nvcc_flags: object
    reference_order: object
    reference_sha: object
    reference_symbol: object
    reference_token: object
    remember: object
    timeout: object
    sanitize: object
    symbol: object
    tensor_maps_unbound: object
    tolerances: object
    use_stored: object
    numscope: object
    # what the Timing tab's phased_timing choice did to the bench (serve/phased_timing_bench.py)
    bench_note: object = None
    # what each GPU's copy holds when the plan's h5_every_gpu acts (readback.per_gpu_copy_plan)
    per_gpu_plan: object = None
    input_checks: object = None
    # the one input set this run is on instead of its own inputs (input_checks.only)
    only_set: object = None
    # a compare's side 0's own shared extent warning (run/smem_reach.py), which a fault on that
    # side quotes (execute._run_fail): side 0 runs its own cubin at its own shmem
    reference_smem_reach: object = None
    # readback_storage is what the dispatch uses; storage_asked is what the request asked (or its
    # default), storage_whole_why why an asked "auto" reads whole on this server (or would, on a
    # dry run's hint), storage_undecided that a dry run or preview left "auto" to the run, priced
    # whole, and storage_hint what the cached capabilities would make of it ("auto" or "full")
    # (readback.resolve_storage). readback.storage_reply states them.
    storage_asked: object = None
    storage_whole_why: object = None
    storage_undecided: bool = False
    storage_hint: object = None
    # each run .h5 dataset a dry run or preview bound while its whole buffer was still on its way
    # from KernelBox, which a run waits for (launch/inputs.py h5_loads); the reply names them
    h5_pending: object = None
    # the determinism check (repeat_request): the run under test this many times from the same
    # start state, every judged buffer compared byte for byte with its first run; None for none
    repeat: object = None
    expected_skipped: bool = False


# A determinism check's runs: two shows most races, and each run costs a launch and a restore
# of every output, so the cap stays far under KernelBox's own 10000.
REPEAT_MAX_RUNS = 1000


def repeat_request(body: dict) -> Tuple[Optional[int], Optional[str]]:
    """The request's ``repeat`` -> ``(runs, None)``, ``(None, None)`` when absent or false, or
    ``(None, why)``. ``true`` is 2 runs; an int is the number of runs, the first included."""
    rep = body.get("repeat")
    if rep is None or rep is False:
        return None, None
    if rep is True:
        return 2, None
    if isinstance(rep, int) and not isinstance(rep, bool) and 2 <= rep <= REPEAT_MAX_RUNS:
        return rep, None
    return None, (f"'repeat' must be true (2 runs) or the number of runs, 2..{REPEAT_MAX_RUNS}: "
                  "the run under test that many times from the same start state, every "
                  "buffer it would judge compared byte for byte with its first run")


def compare_flag_refusal(compare) -> Optional[str]:
    """Why a sweep's or a program's ``compare`` is refused, or None. Each takes true or false:
    ``"summary"`` judges a buffer nothing reads back through a run's own compare (its whole-buffer
    ask and its rows for unread buffers, serve/run/verdict.py), which neither builds."""
    if isinstance(compare, bool):
        return None
    return ("'compare' must be a boolean" + (
        ": \"summary\" (every written buffer judged on the GPU server, read back or not) is "
        "run's alone (sassrun); here compare: true judges what is read back"
        if compare == "summary" else ""))


def _reference_version(cfg, name, ref_token, pinned_ref_vid, function=None, *,
                       query: bool = False, ref_from_plan: bool = False,
                       pinned_function: Optional[str] = None, dry_run: bool = False):
    """The frozen reference `ref` names, compare's side 0 -> ((path, sha256, meta, nvcc_flags,
    defines, descriptor, snapshot), None) or (None, refusal). A query, a dry run and a plan's ref build no
    stated twin: they read the one built for the current build. A plan's ref is the serve's to read, so the front
    charges and admits the run as a build only when the request itself names "stated" (admission.builds)."""
    if not isinstance(ref_token, str) or not ref_token:
        return None, bad_request("'ref' must be 'ref' (the pinned reference alias), 'stated' (the "
                                  "source's stated reference), an immutable version id (v_…/patch:…), "
                                  "or absent")
    from ...versions import resolve_snapshot
    tok = ref_token
    if tok == "ref":
        tok = pinned_ref_vid
        if not tok:
            return None, refuse(200, "request", "no_reference",
                                f"no reference pinned for {name!r}",
                                hint="ref: \"stated\" runs against the source's own reference "
                                     "(its __ref__ / else twin); "
                                     f"ref_set {{name: {json.dumps(name)}, version: "
                                     "\"current\"} pins the source build; version: \"v_…\" or "
                                     "\"patch:<name>:p<n>\" another (HTTP: POST /api/ref_set)")
    elif tok == "stated":
        if not (query or dry_run or ref_from_plan):
            from ..ref_blocks_build import ensure_stated_twin
            rec, err = ensure_stated_twin(cfg, name)
            if err is not None:
                return None, err
            tok = rec["version"]
        else:
            from ..ref_blocks_build import stated_twin
            got = stated_twin(cfg, name)
            if got is None:
                return None, refuse(409, "request", "no_stated_reference",
                                    f"{name!r} has no stated reference twin built for its current build yet",
                                    hint=("a dry run builds nothing; the run itself builds it first" if dry_run
                                          else "pass ref: \"stated\" on the run, which builds it first"
                                          if ref_from_plan else None))
            tok = got[0]["version"]
    lookup = 'ref:' + name if (ref_token == "ref" and tok == pinned_ref_vid) else tok
    desc, snap = resolve_snapshot(cfg.data_dir, lookup, kernel=name)
    if desc is None and (ref_token != "ref" or tok != pinned_ref_vid):
        # a version id the caller names (or stated twin): its twin's build, else the one build of those bytes
        for kernel in (twin_name(name), None):
            desc, snap = resolve_snapshot(cfg.data_dir, tok, kernel=kernel)
            if desc is not None:
                break
    if desc is None:
        return None, refuse(404, "resolve", "unknown_version",
                            f"unknown reference version {tok!r}")
    if snap is None:
        from ...versions import is_slim, slim_error
        if is_slim(desc):
            return None, refuse(409, "resolve", "slim", slim_error(desc))
        return None, codeless_refusal(409, "resolve",
                              f"reference version {tok!r} failed immutable-snapshot validation "
                              "(schema/id/hash mismatch) — refusing to execute unverifiable "
                              "bytes; re-pin the reference")
    from ..ref_stamp import marker_twin_why
    twin = marker_twin_why(cfg, desc, snap, function)
    if twin is not None:
        # decided from the frozen reference, never the live kernel's history
        kern = (desc.get("target") or {}).get("kernel") or name
        why, hint = twin
        return None, refuse(
            409, "request", "marker_twin_not_runnable",
            f"reference {ref_token!r} of {kern!r} may be the inline-SASS MARKER TWIN or built on "
            f"it ({why}), not a runnable kernel",
            hint=hint or (f"give every __sass__ block of {name!r} an else body, so its source states a "
                          f"reference (ref: \"stated\" runs against it), or pin an inline SASS apply (ref_set "
                          f"{{name: {json.dumps(name)}, version: \"patch:{name}:p<n>\"}})"))
    from ..patches import frozen_version_gate
    gate = frozen_version_gate(cfg, desc, action="run")
    if gate is not None:
        return None, gate
    from ...versions import resource_path
    rp = resource_path(cfg.data_dir, desc, "cubin")
    if not rp or not rp.startswith(os.path.realpath(cfg.data_dir) + os.sep) \
            or not os.path.isfile(rp):
        return None, codeless_refusal(409, "resolve",
                              f"reference version {tok!r} has no frozen cubin on disk — a "
                              "run-compare needs the exact executed bytes")
    # the bytes the snapshot check judged; the dispatch read is held to them
    sha = (desc.get("hashes") or {}).get("cubin_sha256")
    from ..ref_blocks_build import version_artifact
    art_name = version_artifact(desc)
    # the side the verdict names: the plan's, this source's reference, the pin, or a version the caller named
    ref_kind = ("plan" if ref_from_plan else "stated" if ref_token == "stated" else "ref" if ref_token == "ref"
                else "version")
    meta = {"version_id": desc.get("id"), "label": desc.get("label"),
            "arch": (desc.get("target") or {}).get("arch"),
            "artifact": art_name, "kind": ref_kind,
            **schedule_warning(desc.get("lineage"), brief=True),
            **({"function": pinned_function} if (ref_token == "ref" and pinned_function) else {})}
    art = resource_path(cfg.data_dir, desc, "artifact")
    nvcc_flags = artifact_nvcc_flags(art) if art else None
    # the reference's own defines: the record names them per side
    from .. import look_measure as _lm
    return (rp, sha, meta, nvcc_flags, _lm.version_defines(desc), desc, snap), None


def _launching(body: dict, pending, pending_patch, phase_a_run: bool, look):
    """The cubin this run launches, for the SASS values its plan is held to (plan_build_defines.Launching):
    a pending inline SASS apply's bytes with the values that apply bound, another pending edit's with
    those of the patch it was made on, a phase-A build or a saved state's frozen
    cubin (none bound), the patch ``patch_id`` names, else the patch in force. A compare's side 0 is the
    base or a saved state, which bound nothing, so the run side is the one held."""
    from ..plan_build_defines import Launching
    facts = pending_patch or {}
    if pending is not None and facts.get("kind") == "inline-sass":
        return Launching(bound=dict(facts.get("sass_defines") or {}))
    if pending is not None:
        # another edit's bytes keep what the patch it was made on bound
        based_on = facts.get("based_on")
        return Launching(patch_id=based_on if isinstance(based_on, int) else 0)
    if phase_a_run or look is not None:
        return Launching(patch_id=0)
    pid = body.get("patch_id")
    return Launching(patch_id=pid) if isinstance(pid, int) and not isinstance(pid, bool) else None


def prepare_launch(cfg: _OpConfig, body: dict, *, query=False, context=None, arch_gate=True,
                   readback_gates=True):
    """Resolve and validate one launch in run order, before rendering or dispatch. ``arch_gate``
    False skips the target GPU's shared-memory maximum (plan-construction facts only).
    ``readback_gates`` False skips the readback's cut to the result leg's budget and a compare's
    capture gate, never changing the args: the readback preview prepares the plan's own
    readback that way, then replays both for each pick (serve/run/readback.py:replay).

    Its run .h5 bindings (seeds, [expected]) load in one scope (launch/inputs.py h5_loads): a
    run's waits for whole buffers still on their way share one deadline, and a dry run or a
    query (the preview) fetches and waits for none, naming each in ``h5_pending``. An export
    (execute.export_launch: dry_run "submit", sweeps, bench_pair, CompileIQ) prepares as a
    dry run too, but its items run, so it loads as a run does."""
    exporting = context is not None and context.export_kind is not None
    inspect = not exporting and (bool(query) or (isinstance(body, dict)
                                                 and body.get("dry_run") is True))
    from .. import h5_fetch
    with h5_loads(inspect=inspect, fetch=h5_fetch) as loads:
        prepared, refusal = _prepare_launch(cfg, body, query=query, context=context,
                                            arch_gate=arch_gate, readback_gates=readback_gates)
    if prepared is not None and loads.pending:
        prepared.h5_pending = list(loads.pending)
    return prepared, refusal


def _prepare_launch(cfg: _OpConfig, body: dict, *, query=False, context=None, arch_gate=True,
                    readback_gates=True):
    """:func:`prepare_launch`'s steps."""
    context = context if context is not None else LaunchContext()
    export_ciq = context.export_kind
    if export_ciq is not None and export_ciq not in (b"compileiq", b"launch_request"):
        return None, req400("'_compileiq_export' is an internal seam — not accepted over HTTP")
    export_lr = export_ciq == b"launch_request"
    name, nerr = _req_name(body)
    if nerr is not None:
        return None, nerr
    from .. import expect_version
    # ahead of the phase-A gate, so a conflicting expectation reads the same on every verb
    ex_refusal = expect_version.shape_refusal(name, body, pending=context.pending)
    if ex_refusal is not None:
        return None, ex_refusal
    if not isinstance(body.get("download_files", False), bool):
        return None, bad_request("'download_files' must be a boolean: true when the page saves "
                                  "the run's .h5 as soon as it exists")
    phase_a_run = body.get("phase_a", False)
    if not isinstance(phase_a_run, bool):
        return None, bad_request("'phase_a' must be a boolean (true to run the OUTSTANDING "
                                  "phase-A build while its split+verify is still running) or "
                                  "absent")
    if phase_a_run and (body.get("patch_id") is not None or body.get("compare")
                        or body.get("ref") is not None):
        return None, bad_request("'phase_a' runs the outstanding build PLAIN — "
                                  "patch_id/compare/ref address the persisted artifact, which a "
                                  "pending build does not have yet; re-run after the upgrade lands")
    pending = context.pending
    if pending is not None and not isinstance(pending, (bytes, bytearray)):
        return None, bad_request("'_pending_cubin' is an internal seam — not accepted over HTTP")
    pending_patch = context.pending_patch
    if pending_patch is not None and (
            pending is None or not isinstance(pending_patch, dict)
            or set(pending_patch) - PENDING_PATCH_KEYS):
        return None, bad_request("'_pending_patch' is an internal seam (the facts of a "
                                  "'_pending_cubin' run) — not accepted over HTTP")
    if pending is not None:
        pending = bytes(pending)
        if phase_a_run:
            return None, bad_request("'_pending_cubin' carries a just-applied cubin — it cannot "
                                      "combine with 'phase_a' (a different pending build)")
        if body.get("patch_id") is not None:
            return None, bad_request("'_pending_cubin' runs the just-applied bytes plain (or as "
                                      "compare side 1) — patch_id addresses the persisted "
                                      "artifact, which the pending apply is not part of yet")
        # proof before use: bytes an apply just made run beside their own check, but never
        # once a check of the same bytes has failed (the apply's gate judged only their parent)
        judged = verifications.judge(cfg.data_dir, hashlib.sha256(pending).hexdigest(), name)
        if judged.state == verifications.FAILED:
            return None, _failed_refusal(name, None, "run", judged,
                                         subject="the bytes this apply made")
    early = context.early
    if early is not None and not isinstance(early, early_run.EarlyCubin):
        return None, bad_request("'_early_cubin' is an internal seam — not accepted over HTTP")
    if early is not None and not phase_a_run:
        return None, bad_request("'_early_cubin' is a pending-window run: it needs 'phase_a': "
                                  "true")
    early_tok = body.get("early_run_token")
    if early_tok is not None and not isinstance(early_tok, str):
        return None, bad_request("'early_run_token' must be the build's upgrade_token string or "
                                  "absent")
    if early_tok is not None and not phase_a_run:
        return None, bad_request("'early_run_token' collects the outstanding build's early run — "
                                  "pass 'phase_a': true")
    # `version_id` measures a saved state's frozen cubin, never the working copy's
    # (serve/look_measure.py).
    from .. import look_measure
    look, look_err = look_measure.resolve(
        cfg, name, body, pending=pending is not None, early=early is not None)
    if look_err is not None:
        return None, look_err
    if early is None and early_tok is not None and body.get("repeat") not in (None, False):
        # the early run went out once, before this request, without the determinism check
        return None, refuse(400, "request", "repeat_early_run",
                            "'repeat' cannot collect an early run, which ran once before this "
                            "request: collect it without 'repeat', or run again with 'repeat' "
                            "and no 'early_run_token'")
    if early is None and early_tok is not None:
        # a filed result ran the build's own launch: a key it did not honour refuses here
        why = _plan_override_refusal(cfg, name, body)
        if why is not None:
            return None, why
        if asked_storage(body) is None:
            # at once, not after a collect that can wait early_run.COLLECT_TIMEOUT_S
            return None, req400(STORAGE_REFUSAL)
        t_wait = time.monotonic()
        got = early_run.collect(cfg, name, early_tok, early_run.COLLECT_TIMEOUT_S)
        if got is not None and not _early_ran_requested_plan(cfg, name, body, got[1]):
            got = None
        if got is not None:
            # local state first: a result whose build is gone refuses here, asking KernelBox
            # nothing, so storage is judged only for a result this gate would deliver
            handed = _early_result_deliverable(cfg, name, early_tok, got[1])
            if handed is not None:
                return None, handed
            if not early_storage_serves(body, got[1]):
                # it kept only the selected elements where this request reads buffers whole: the
                # build runs now, as for a result of another plan
                got = None
        if got is not None:
            code, payload = got
            # adopted: this op's stage ledger row says whether the early run's GPU was warm. An
            # early run that restaged hands over only its retry's timings (its first attempt's
            # note went nowhere under stages.detached()), and the phase-A hand-over
            # (recompile_phased's reply_block) notes nothing: that run is no op's ledger row.
            stages.note_container(_worker_timings_of(payload))
            # filed before its build's verify landed: say whether its record is stored by now
            from .. import phase_a_runs
            payload = dict(phase_a_runs.refresh(cfg, payload))
            if isinstance(payload.get("readback_storage"), dict):
                # what this request asked, and what the early job's dispatch used
                payload["readback_storage"] = collected_storage(body, payload["readback_storage"])
            blk = dict(payload.get("early_run") or {})
            blk["collected"] = True
            blk["collect_wait_ms"] = int((time.monotonic() - t_wait) * 1000)
            payload["early_run"] = blk
            return None, (code, payload)
        # nothing filed (never started, withdrawn, or too slow): run the build now
    if phase_a_run and early is not None:
        base = early.path
        if not os.path.isfile(base):
            return None, _phase_a_gone(name, "the early run's cubin snapshot is gone")
    elif phase_a_run:
        base, snap_err = resolve_phase_a_cubin(cfg, name, body, allow_dry_run=True,
                                               token=context.phase_token)
        if snap_err is not None:
            return None, snap_err
    else:
        base = _find_cubin(cfg, name)
        if base is None:
            return None, _no_cubin_refusal(name, cfg)
    pj, load_refusal = _launch_history(cfg, name, create=not query)
    if load_refusal is not None:
        return None, load_refusal
    use_stored = body.get("stored_launch", True)
    if not isinstance(use_stored, bool):
        return None, bad_request("'stored_launch' must be a boolean (false bypasses the "
                                  "per-kernel launch-spec store) or absent")
    remember_ok = body.get("remember", True)
    if not isinstance(remember_ok, bool):
        return None, bad_request("'remember' must be a boolean (false runs with the remembered "
                                  "launch but does not overwrite it) or absent")
    if look is not None:
        remember_ok = False  # a measure-only run writes no launch memory
    if not phase_a_run:
        body = _import_launch_body(cfg, name, body)
    _res, refusal = resolve_launch(
        cfg, name, body, verb="run", use_stored=use_stored,
        launching=_launching(body, pending, pending_patch, phase_a_run, look),
        # a pending run keys its plan by the phase-A cubin's own symbols
        art_fns=cubin_function_names(base) if phase_a_run else None,
        # public dry queries never evaluate plans; exports evaluate the launch they ship
        evaluate_plan=(body.get("dry_run") is not True or export_ciq is not None)
        # a measure from look evaluates no plan (look_measure.plan_refusal)
        and look is None, input_layers=context.input_layers)
    if refusal is None and look is not None and body.get("dry_run") is not True:
        refusal = look_measure.plan_refusal(_res, name, body.get("function"))
    if refusal is not None:
        return None, refusal
    if export_ciq is not None and _res.plan_pending:
        # never a silent fall-back to the stored launch or the defaults
        return None, refuse(409, "plan", "plan_pending",
                            f"the launch plan's resolution is still pending ({_res.plan_pending}); "
                            "evaluate it (plan_eval) and ask again")
    body, launch_from = _res.body, _res.launch_from
    plan_wire = _res.plan or {}
    plan_reply = {**plan_reply_of(_res), **launch_plan_reply(_res)}
    plan_expected = plan_wire.get("expected") or {}
    expected_opt = body.get("expected", True)
    if not isinstance(expected_opt, bool):
        return None, bad_request("'expected' must be a boolean (false to skip checking the plan's "
                                  "[expected]) or absent")
    expected_skipped = False
    if expected_opt is False:
        expected_skipped = bool(plan_expected)
        plan_expected = {}
        # what reads the plan from here on (_mark_plan_not_judged above all) must not take an output for
        # judged by an [expected] check that never runs
        plan_wire = {k: v for k, v in plan_wire.items() if k != "expected"}
    plan_capture = plan_wire.get("capture")
    raw_pid = body.get("patch_id")
    # The plan's ref is side 0 of a run's compare that names none of its own: no ref, no
    # just-applied cubin, and nothing patched to choose between (patch_id names the original, the
    # stack holds no patch, or only an inline SASS build's applies over a marker twin that never
    # runs). The twin gate below sees it as it sees a request's ref.
    plan_ref = plan_wire.get("ref") if (
        body.get("compare") in (True, "summary") and body.get("ref") is None and pending is None
        and export_ciq is None and raw_pid in (None, 0) and isinstance(plan_wire.get("ref"), str)
        and not (raw_pid is None and (pj or {}).get("stack")
                 and _inline_sass_twin_refusal(cfg, name, pj) is None)) else None
    subject, refusal = acquire_capture_subject(
        cfg, name, body, verb="run", base=base, patches=pj,
        phase_a=phase_a_run, look=look, pending=pending,
        pending_patch=(pending_patch or {}) if pending is not None else None,
        gate_body=(dict(body, patch_id=0) if export_ciq and not export_lr
                   else dict(body, patch_id=0, compare=True)
                   if export_lr and context.reference_side is SWEEP_SEAM
                   else dict(body, ref=plan_ref) if plan_ref else body),
        gate_pid=0 if export_lr and context.reference_side is SWEEP_SEAM else None,
        allow_dry_run=export_ciq is None,
        promote=not (export_ciq and not export_lr)
                and context.reference_side is not SWEEP_SEAM,
        built=context.built, export=export_ciq is not None)
    if refusal is not None:
        return None, refusal
    pid, cubin_path, judged = subject.patch_id, subject.path, subject.judged
    promoted_note = _promotion_note(name, pid, raw_pid)
    geometry, err = launch_geometry(body)
    if err is not None:
        return None, err
    grid, block, shmem, _gmult, _graw = geometry
    _default_dl = default_launch_block(
        name, body.get("function"), launch_from, body, grid, block, shmem,
        has_plan=bool(plan_wire), plan_pending=bool(_res.plan_pending), cfg=cfg,
        plan=plan_wire or None)
    if not query:
        # A query is a read nested in another op, such as a plan evaluation's launch facts
        # (plan=False): its default would show on that op's pending row as its own.
        signal_default_launch(_default_dl)
    cooperative, err = _launch_cooperative(body)
    if err is not None:
        return None, err
    run_timeout, err = launch_timeout(body)
    if err is not None:
        return None, err
    try:
        sanitize = sanitize_ops.normalize_request(body.get("sanitize"))
    except sanitize_ops.RequestError as _serr:
        return None, bad_request(str(_serr))
    if sanitize is not None:
        # instrumented kernels run 10-100x slower; the ordinary watchdog would kill them
        run_timeout = max(run_timeout, sanitize_ops.SANITIZE_TIMEOUT_S)
    compare = body.get("compare", False)
    if not isinstance(compare, bool) and compare != "summary":
        return None, bad_request("'compare' must be a boolean (true to run original-vs-patch in "
                                  "one record), \"summary\" (the same, every written buffer judged "
                                  "on the GPU server whether or not it is read back) or absent")
    summary, compare = compare == "summary", bool(compare)
    # Two instrumented launches cannot fit the dispatch deadline.
    if sanitize is not None and compare:
        return None, refuse(400, "request", "sanitize_compare_unsupported",
                            sanitize_ops.COMPARE_REFUSAL)
    repeat, why = repeat_request(body)
    if why is not None:
        return None, bad_request(why)
    if repeat is not None and sanitize is not None:
        # every repeat is one more instrumented launch, 10-100x slower, in one dispatch's budget
        return None, refuse(400, "request", "repeat_sanitize_unsupported",
                            "'repeat' with 'sanitize' would run the kernel under the tool once "
                            "per repeat, past one dispatch's time: run the determinism check "
                            "and the sanitizer apart")
    readback_mode = body.get("readback", "head")
    # Absent, whole-buffer storage is "auto": buffers stay whole and hashed only while they total
    # under 1 MiB (mcp_exec.AUTO_WHOLE_BYTES). A same_as run compares whole-buffer digests, so it
    # takes "full". "auto" selects only where this KernelBox bounds returns (and, for a compare,
    # judges whole buffers on the GPU); elsewhere it reads whole, as before it was the default.
    # An early run's collect above is judged by this same resolution (readback.resolve_storage),
    # and readback.storage_reply states which the run used. A dry run or preview (query) leaves
    # "auto" to the run, priced whole, and only hints at it from cached capabilities.
    resolved = resolve_storage(body, compare=compare,
                               cache_only=bool(query) or body.get("dry_run") is True)
    if resolved is None:
        return None, req400(STORAGE_REFUSAL)
    readback_storage, storage_asked, storage_whole_why, storage_undecided, storage_hint = resolved
    # MCP's default capture yields to the plan's and the request's; HTTP defaults to both.
    capture_by_default = (not body.get("capture") and not plan_capture
                          and bool(context.default_capture))
    capture_mode = (body.get("capture") or plan_capture or context.default_capture or "both")
    if capture_mode not in ("both", "outputs"):
        return None, bad_request("'capture' must be \"both\" (default) or \"outputs\" (full data "
                                  "— full readback and the .h5 fetch — covers output buffers only; "
                                  "inputs keep their glimpse)")
    if readback_mode not in ("head", "all"):
        return None, bad_request("'readback' must be \"head\" (default: derived captures shrink "
                                  f"to a {_HEAD_ELEMS}-value glimpse; the full bytes stay "
                                  "fetchable for a few minutes and land in the .h5 when you open "
                                  "it) or \"all\" (full derived captures return with the run)")
    want_numscope = body.get("numscope", False)
    if not isinstance(want_numscope, bool):
        return None, bad_request("'numscope' must be a boolean (true to compute tier-2 "
                                  "ULP/exactness evidence alongside a compare) or absent")
    ref_from_plan = plan_ref is not None
    ref_token = plan_ref if ref_from_plan else body.get("ref")
    ref_cubin_path = ref_sha = ref_meta = ref_nvcc_flags = ref_defines = desc = snap = None
    # Only ref: "ref" reads ref_pin and its acceptance predicate (ref_config).
    predicate = authored_for = pinned_ref_vid = pinned_function = None
    if ref_token == "ref":
        from ...versions import ref_pin
        # the pin exactly as name's heads store it, resolved for name (never its displayed form), and the
        # function of it the pin names, if any (ref_set's `function`: another kernel's, of another name)
        pinned_ref_vid, _rc0, pinned_function = ref_pin(cfg.data_dir, name)
        _rc0 = _rc0 if isinstance(_rc0, dict) else {}
        _acc0 = _rc0.get("acceptance")
        predicate = _acc0 if isinstance(_acc0, dict) else None
        authored_for = _rc0.get("authored_for_version_id")
    if ref_token is not None:
        # the reference's runnable check judges the function it will launch: the pinned one, when the pin names one
        ref, refusal = _reference_version(
            cfg, name, ref_token, pinned_ref_vid,
            (pinned_function if ref_token == "ref" else None) or body.get("function"),
            query=query, ref_from_plan=ref_from_plan, pinned_function=pinned_function,
            dry_run=body.get("dry_run") is True)
        if refusal is not None and ref_from_plan:
            refusal = (refusal[0], {**refusal[1], "ref_from": "plan",
                                    "error": "the plan's ref: " + str(refusal[1].get("error")),
                                    "hint": refusal[1].get("hint") or (
                                        "fix ref = \"v_…\" in the plan (plan {name, function, "
                                        "source}), or pass ref on the run")})
        if refusal is not None:
            return None, refusal
        ref_cubin_path, ref_sha, ref_meta, ref_nvcc_flags, ref_defines, desc, snap = ref
        if ref_from_plan:
            ref_meta = dict(ref_meta, ref_from="plan")
            if str(ref_sha or "").lower() == _file_sha(cubin_path):
                return None, refuse(409, "request", "plan_ref_is_candidate",
                                    f"the plan's ref {ref_token} is this build's own cubin "
                                    f"({str(ref_sha)[:12]}): a comparison with itself is no "
                                    "comparison, so nothing was run",
                                    hint="edit the kernel first, or name another saved build in the "
                                         "plan's ref")
        if authored_for is not None:
            from ...versions import authored_shown
            # equal to the executed reference's id exactly when it names that very instance
            authored_for = authored_shown(cfg.data_dir, name, authored_for)
    bench_notes: list = []
    bench, err = _launch_benchmark(body, plan_wire=plan_wire, notes=bench_notes,
                                  from_plan="bench" in _res.plan_used)
    if err is not None:
        return None, err
    if (note := sweep_note(plan_wire, bench, body)) is not None:
        bench_notes.append(note)
    if compare and bench is not None:
        # a phased Compare repeats whole phased items in every ABBA round (design section 9),
        # each measuring Compare's own length where the phases are the server's (section 13.6)
        from ...mcp_bench import (PHASED_COMPARE_HINT, PHASED_COMPARE_TOO_LONG, compare_rounds,
                                  phased_compare_too_long)
        from ..timing_verdict import COMPARE_ROUNDS, compare_phased
        bench = compare_phased(bench, bench_notes)
        why = phased_compare_too_long(bench, compare_rounds(bench, COMPARE_ROUNDS))
        if why is not None:
            return None, refuse(409, "request", PHASED_COMPARE_TOO_LONG, why,
                                hint=PHASED_COMPARE_HINT)
    if compare and isinstance(bench, dict) and bench.get("readback_last_launch"):
        # KernelBox judges a compare's buffers on the GPU against the other side's first launch
        return None, refuse(400, "request", "readback_last_launch_compare",
                            "bench.readback_last_launch saves the last timed launch's outputs, "
                            "and compare: true judges each side's first launch on the GPU; "
                            "nothing was run",
                            hint="run without compare to save the timed launch's outputs, or "
                                 "leave bench.readback_last_launch out to compare")
    if compare and pid == 0 and ref_cubin_path is None and pending is None:
        return None, refuse(400, "request", "bad_request",
                            "'compare' needs a patched cubin — pass the 'patch_id' to compare "
                            "against the original (the run-compare strip uses the stack top), or "
                            "'ref' to compare against a frozen reference version",
                            hint=("the plan's ref is the reference only while nothing patched is "
                                  "on the stack: pass patch_id: 0 to judge the original against it"
                                  if isinstance(plan_wire.get("ref"), str) else
                                  "or name a saved build in the plan, ref = \"v_…\", and "
                                  "compare: true takes it (help {topic: \"plan_keys\", name: "
                                  "\"check\"})"))
    if ref_cubin_path is not None and not compare:
        # A ref that silently did nothing would pass a single run off as a reference compare.
        return None, bad_request("'ref' only has meaning with 'compare': true (the reference "
                                  "replaces compare's side 0)")
    ref_launch_raw = body.get("ref_launch")
    if ref_launch_raw is not None and not compare:
        return None, req400("'ref_launch' only has meaning with 'compare': true "
                      "(it is side 0's own launch)")
    if ref_launch_raw is None and ref_from_plan and plan_wire.get("ref_launch"):
        ref_launch_raw = plan_wire["ref_launch"]
        ref_meta["launch_from"] = {"source": "plan"}
    dry_run = body.get("dry_run", False)
    if not isinstance(dry_run, bool):
        return None, bad_request("'dry_run' must be a boolean, \"submit\" (the launch as "
                                  "KernelBox's run_cubin item), or absent")
    # Resolving a cold stated reference can outlast the edit. Stop before any GPU probe.
    check_pending = context.check_pending if isinstance(context, GuardedLaunch) and pending is not None else None
    if check_pending:
        check_pending()
    # the GPU type is checked against KernelBox's catalog, which a cold process asks for
    with stages.span("gpu_type"):
        gpu_type, grid, grid_sym, err = _launch_target_grid(
            cfg, body, cubin_path, grid, block, _gmult, _graw, allow_probe=not dry_run,
            exec_side=plan_wire.get("exec"))
    if err is not None:
        return None, err
    # a dry run with no GPU of its own sends nothing anywhere; an export is prepared as one too, but its item runs
    if dry_run is not True or export_ciq is not None or body.get("gpu_type") is not None:
        lock = gpu_arch_lock_refusal(gpu_type, plan_wire.get("allowed_arches"))
        if lock is not None:
            return None, lock
    if arch_gate:
        from ..staleness import refusal as freshness_refusal
        stale = freshness_refusal(cfg, "sassrun", dict(body, name=name, gpu_type=gpu_type))
        if stale is not None:
            return None, stale
    function = body.get("function")
    if not isinstance(function, str) or not function:
        return None, bad_request("missing 'function' (the kernel symbol to run)")
    nthreads = (grid[0] * grid[1] * grid[2] * block[0] * block[1] * block[2])
    preview = dry_run and export_ciq is None
    entry, symbol, args_spec, meta, dims, tm_unbound, err = _launch_signature(
        cfg, name, base, function, nthreads, body, plan_wire, preview=preview,
        signature=context.signature)
    if err is not None:
        return None, err
    # The steps from here to the item build each have a span, so a run's bar tiles and a slow
    # first run names its step.
    with stages.span("smem_gate"):
        err, reach = (_smem_gate(gpu_type, cubin_path, symbol, shmem, pending) if arch_gate
                      else (None, None))
    if err is not None:
        return None, err
    imp_entry = entry.get("import") if isinstance(entry, dict) else None
    plan_pb = plan_wire.get("param_bytes")
    plan_reply = {**plan_reply, **plan_args_renamed(meta, plan_wire),
                  **({"smem_reach": reach} if reach else {})}
    with stages.span("launch_args"):
        args_spec, meta, err = _launch_arguments(
            args_spec, meta, body, plan_wire, sides=2 if compare else 1, gate=readback_gates)
    if err is not None:
        return None, err
    if compare or context.judge is SWEEP_COMPARE_SEAM:
        # an unpinned compare judges only written buffers; a pin judges all writes
        _mark_plan_not_judged(args_spec, meta, plan_wire, pinned=(
            predicate if compare else _sweep_predicate(cfg, name, context)) is not None, summary=summary)
    # summary judges unread buffers on the GPU, and refuses the ones it cannot pair once the
    # reference's parameters are bound (below), except those the reference takes none of
    if compare and readback_gates and not summary:
        cerr = _compare_capture_refusal(args_spec, meta, probes=capture_probes(plan_wire, bench),
                                        pinned=predicate is not None)
        if cerr is not None:
            return None, cerr
    with stages.span("launch_inputs"):
        args_spec, eff_inputs, tol_by_param, pack_note, err = _launch_inputs(
            cfg, args_spec, meta, body, plan_wire, layers=getattr(_res, "input_layers", None))
    if err is None:
        bench, err = _apply_bench_span(bench, args_spec, meta)
    if err is None:
        bench, err = _apply_bench_pre(cfg, name, base, nthreads, body, bench, args_spec, meta)
    if err is not None:
        return None, err
    if summary:
        # after _launch_inputs, which gives the buffers the plan's shapes
        mark_argmax_rows(args_spec, meta)
    from . import input_checks
    try:
        checks = input_checks.prepare(body.get("input_checks"), args_spec,
                                      compare=compare, expected=bool(plan_expected),
                                      captured=bool(plan_pb),
                                      export=context.export_kind is not None)
    except input_checks.SetRefused as exc:
        return None, refuse(400, "request", "input_set_refused", str(exc))
    except ValueError as exc:
        return None, bad_request(str(exc))
    only_set = None
    if checks and "only" in checks:
        # the chosen set IS the run's inputs, so every side and every view downstream holds it
        only_set, checks = checks["only"], None
        args_spec = input_checks.variant(args_spec, only_set, read_back=True)
        eff_inputs = input_checks.resolved_inputs(eff_inputs, only_set)
    # what each GPU's copy holds: after the inputs settle each buffer's count and role (a
    # page_side table re-derives both), before a host-judged expected promotes GPU zero's
    # read_back; execute gates it on the result leg's budget once GPU zero's readback shrinks
    # (the wire carries h5_every_gpu only when it acts: launch/wire.py)
    per_gpu_plan = (per_gpu_copy_plan(args_spec, meta, plan_wire["gpu_count"])
                    if plan_wire.get("h5_every_gpu") else None)
    if compare and predicate is not None:
        err = _pinned_plan_refusal(args_spec, meta)
        if err is not None:
            return None, err
    # An imported kernel's run replays one captured launch of its own function on both sides, so a pin of another
    # function would never launch, and the compare would check this function against
    # itself: a named refusal, not a pass.
    if ref_cubin_path is not None and imp_entry is not None and ref_token == "ref" and pinned_function \
            and pinned_function != symbol:
        return None, refuse(409, "resolve", "ref_function_import",
                            f"the reference pin names function {pinned_function!r}, but {name!r} is an imported "
                            f"kernel, whose run replays a captured launch of {symbol!r} on both sides, so it "
                            "cannot run another function as its reference",
                            hint="pin a version without a function (ref_set {name, version}), or run without "
                                 "compare")
    # The reference's frozen signature binds by name; ref_order maps its parameters to ours.
    ref_symbol, ref_order, ref_binding = symbol, None, None
    if ref_cubin_path is not None and imp_entry is None:
        from ..ref_signature import resolve as _ref_resolve
        with stages.span("ref_resolve"):     # reads the reference cubin, parses its frozen sources
            ref_symbol, ref_order, ref_binding, err = _ref_resolve(
                ref_cubin_path, snap, (desc.get("hashes") or {}).get("artifact_sha256"),
                entry, symbol, function, args_spec, meta, plan_expected, build=desc.get("build"),
                pinned_symbol=pinned_function if ref_token == "ref" else None)
        if err is not None:
            return None, err
        err = _ref_supply_refusal(ref_binding, args_spec, meta, predicate, desc.get("id"))
        if err is not None:
            return None, err
        err = span_ref_order_refusal(bench, ref_order)
        if err is not None:
            return None, err
        err = pre_reference_refusal(bench)
        if err is not None:
            return None, err
    if compare and readback_gates and summary:
        # summary judges an unread buffer on the GPU server against side 0's. One the reference
        # takes no parameter for (a split-K workspace it never had) is not compared, as
        # in a plain compare, and the verdict names it (_name_not_sent; under a pin
        # _ref_supply_refusal refused it above). Any other judged buffer whole_compare_params
        # leaves out refuses as a plain compare's unread output does.
        from .execute import whole_compare_params
        paired = whole_compare_params(args_spec, meta, None, predicate, ref_order)
        not_sent = set((ref_binding or {}).get("not_sent") or ())
        alone = [pi for pi in range(len(args_spec))
                 if pi not in paired and meta[pi].get("name") not in not_sent]
        cerr = _compare_capture_refusal([args_spec[pi] for pi in alone], [meta[pi] for pi in alone],
                                        probes=capture_probes(plan_wire, bench),
                                        pinned=predicate is not None)
        if cerr is not None:
            return None, cerr
    if look is not None and imp_entry is None:
        err = look_measure.signature_refusal(look, cfg, name, entry, symbol, function, args_spec,
                                             meta, plan_expected)
        if err is None:
            err = pre_reference_refusal(bench, version_id=body.get("version_id"))
        if err is not None:
            return None, err

    if run_digests.asks_digests(body):
        # the buffers' sizes are settled (the steps below fill and judge them, never resize
        # them): a same_as run whose storage keeps only the selected elements would take no
        # digest to compare, so it is refused here, before the sm_side probe, the first step
        # that can reach the GPU. A dry run leaves "auto" past the threshold to the run
        # (storage_undecided): where the cached capabilities say the run would select, it is
        # refused here in the run's words, and with none cached its reply says same_as needs
        # whole buffers (readback.storage_reply)
        from ... import mcp_exec
        _nbytes = mcp_exec._buffer_bytes(args_spec)
        _runs = "auto" if storage_undecided and storage_hint == "auto" else readback_storage
        if mcp_exec._selects(_runs, _nbytes):
            return None, refuse(400, "request", "same_as_unusable",
                                run_digests.storage_refusal(
                                    "selected" if storage_asked == "selected" else _runs, _nbytes))
    # SM-side measurement needs a real dispatch: a dry query never probes or bills. A sweep
    # dispatches its exports itself, so it measures once and checks each row's chip (sweep_ops).
    _sm_side_uuid = None
    if not dry_run or (export_lr and context.sm_side is not None
                       and _sweep_judged(context.judge)):
        with stages.span("sm_side"):
            err, _sm_side_uuid = apply_sm_side(cfg, args_spec, meta, eff_inputs, gpu_type,
                                               memo=context.sm_side, in_place=True, check_pending=check_pending)
        if err is not None:
            return None, err
        if _sm_side_uuid and (plan_wire or {}).get("gpu_count", 1) not in (None, 1):
            # A run identifies GPU 0 alone, so the other boards' chips go unchecked.
            # The count may be "auto" (several GPUs, as many as the boundary has).
            return None, refuse(
                409, "request", "sm_side_multi_gpu",
                "an 'sm_side' map belongs to one chip, and this plan runs on "
                f"{plan_wire['gpu_count']} GPUs: every other GPU would read GPU 0's map, and "
                "one product ships different SM harvest splits", hint="set gpu_count = 1 in "
                "the plan, or take the 'sm_side' fill out of it")
    elif export_ciq is not None and any(
            isinstance(e, dict) and e.get("pattern") in _SM_MAP_FILLS
            for e in (eff_inputs or [])):
        return None, refuse(409, "request", "export_needs_sm_side",
                            "an 'sm_side' fill is measured on the GPU when a run dispatches, and "
                            "checked against the chip that ran; an exported item cannot carry it: "
                            "run, sweep or bench_pair the kernel instead")
    with stages.span("launch_expected"):
        expected_map, expected_meta, err = _launch_expected(
            cfg, plan_expected, args_spec, meta, sides=2 if compare else 1, gate=readback_gates)
    if err is not None:
        return None, err
    # The captured parameter buffer: the last row, once every buffer size is final.
    pb_block = None
    if imp_entry is not None and isinstance(plan_pb, dict):
        with stages.span("param_bytes"):           # reads both sides' cubins for their param info
            err, pb_block = apply_plan_param_bytes(
                cfg, name, symbol, args_spec, meta, plan_pb,
                side1=(pending if pending is not None else cubin_path),
                side0=((ref_cubin_path or base) if compare else None),
                launch=(list(grid), list(block), shmem, cooperative), judged=judged)
        if err is not None:
            return None, err
    err = _launch_spec_refusal(args_spec, function, preview=preview)
    if err is not None:
        return None, err
    launch, launch_wire, _sym_view, err = _launch_view(
        plan_wire, grid, block, shmem, cooperative, grid_sym)
    if err is not None:
        return None, err
    plan_cluster = plan_wire.get("cluster")
    launch0_wire, ref_launch_view = launch_wire, None
    if ref_launch_raw is not None:
        launch0_wire, why = _side0_launch(ref_launch_raw, launch_wire, plan_cluster, cooperative,
                                          pb_block is not None)
        if why is not None:
            return None, req400(why)
        ref_launch_view = {k: launch0_wire[k] for k in ("grid", "block", "shmem")}
    reference_reach = None
    if compare and arch_gate:
        # side 0 runs its own cubin (the reference's, else the original), whose static shared
        # bytes may be more than side 1's
        with stages.span("smem_gate"):
            # the reply's warning is side 1's (above); side 0's is kept for a fault on side 0,
            # which runs first and fails the run alone (bh09 in a
            # compare faulted on its original side with no word of shared memory)
            err, reference_reach = _smem_gate(gpu_type, ref_cubin_path or base, ref_symbol,
                                              launch0_wire["shmem"],
                                              side="ref_launch: " if ref_launch_raw is not None
                                              else "the compare's original side: ")
        if err is not None:
            return None, err
    # side 0 keeps each default dim ref_launch left out
    _ref_dl = _default_dl
    if _default_dl and ref_launch_view is not None:
        _left = [k for k in _default_dl["defaulted"] if k not in ref_launch_raw]
        _ref_dl = (dict(_default_dl, defaulted=_left, side="original",
                        grid=list(ref_launch_view["grid"]), block=list(ref_launch_view["block"]),
                        smem=ref_launch_view["shmem"])
                   if any(k in ("grid", "block") for k in _left) else None)

    with stages.span("plan_match"):
        from .. import plan_versions
        mismatch = plan_versions.launch_mismatch(
            cfg, name, symbol, plan_wire, getattr(subject, "look", None), pid,
            {"grid": grid, "block": block, "shmem": shmem},
            ref_state=(desc or {}).get("id") if ref_cubin_path is not None
            and ref_launch_raw is None else None, named=plan_versions.request_named(launch_from),
            num_sms=(grid_sym or {}).get("num_sms"),
            phase_a=bool(getattr(subject, "phase_a", False)),
            ref_ours=ref_cubin_path is not None and ref_launch_raw is None
            and _state_of_kernel(cfg, name, desc))
    if mismatch:
        plan_reply = {**plan_reply, "launch_plan_mismatch": mismatch}

    if not compare and not expected_map:
        # a single run's worker hashes its output buffers whole even where it reads back a selection,
        # so a later run's same_as can judge this one; a compare's verdict reads its digests as they
        # were, and a plan's [expected] judges its outputs whole already
        args_spec = run_digests.digest_outputs(args_spec, meta)
    return LaunchPreparation(
        cfg=cfg, context=context, default_launch=_default_dl, reference_default_launch=_ref_dl,
        reference_smem_reach=reference_reach,
        resolution=_res, sm_side_uuid=_sm_side_uuid, symbolic_view=_sym_view, args=args_spec,
        authored_for=authored_for, bench=bench, capture_by_default=capture_by_default,
        capture_mode=capture_mode, compare=compare, dims=dims, dry_run=dry_run, inputs=eff_inputs,
        entry=entry, expected=expected_map, expected_meta=expected_meta, function=function,
        gpu_type=gpu_type, grid_symbol=grid_sym, launch=launch, reference_wire=launch0_wire,
        launch_wire=launch_wire, params=meta, nthreads=nthreads, pack_note=pack_note,
        param_bytes=pb_block, plan_reply=plan_reply, predicate=predicate,
        promotion_note=promoted_note, readback_mode=readback_mode,
        readback_storage=readback_storage, reference_binding=ref_binding,
        reference_path=ref_cubin_path, reference_defines=ref_defines,
        reference_launch_request=ref_launch_raw, reference_launch=ref_launch_view,
        reference_meta=ref_meta, reference_nvcc_flags=ref_nvcc_flags, reference_order=ref_order,
        reference_sha=ref_sha, reference_symbol=ref_symbol, reference_token=ref_token,
        remember=remember_ok, timeout=run_timeout, sanitize=sanitize, symbol=symbol,
        tensor_maps_unbound=tm_unbound, tolerances=tol_by_param, use_stored=use_stored,
        numscope=want_numscope, subject=subject, per_gpu_plan=per_gpu_plan,
        bench_note="; ".join(bench_notes) or None, input_checks=checks, only_set=only_set,
        storage_asked=storage_asked, storage_whole_why=storage_whole_why,
        storage_undecided=storage_undecided, storage_hint=storage_hint, repeat=repeat,
        expected_skipped=expected_skipped), None


def _preview_arch_refusal(prepared):
    from .. import look_measure
    def _dry_bytes(path):
        # None where the dispatch would refuse the file first; the base has no judged
        # sha in a dry run, so its header is read as is.
        if not prepared.subject.phase_a and path == prepared.reference_path:
            return recorded_cubin_bytes(path, prepared.reference_sha, prepared.subject.name,
                                         prepared.subject.patch_id,
                                         ref=prepared.reference_token)[0]
        if prepared.subject.look is not None and path == prepared.subject.look.path:
            return look_measure.read(prepared.subject.look, prepared.subject.name)[0]
        if not prepared.subject.phase_a and path != prepared.subject.base:
            _prec = (prepared.subject.patches.get("patches", {}).get(str(prepared.subject.patch_id))
                     if prepared.subject.patch_id else None)
            return recorded_cubin_bytes(path, (_prec or {}).get("sha256"), prepared.subject.name,
                                         prepared.subject.patch_id)[0]
        try:
            with open(path, "rb") as f:
                return f.read(64)
        except (OSError, TypeError):
            return None
    from ...mcp_result import asks_the_silicon
    silicon = None
    if asks_the_silicon(prepared.args):
        _side1 = (prepared.subject.pending if prepared.subject.pending is not None
                  else _dry_bytes(prepared.subject.path))
        silicon = _dry_run_arch_refusal(
            prepared.args,
            [("original", _dry_bytes(prepared.reference_path or prepared.subject.base)),
             ("patched", _side1)] if prepared.compare else [(None, _side1)])
    if silicon is not None:
        why, stage, side = silicon
        return 409, {"ok": False, "stage": stage or "run",
                     "code": "REFUSED_RUN", "error": why,
                     "dry_run": True, "name": prepared.subject.name, "function": prepared.function,
                     "patch_id": prepared.subject.patch_id, **({"side": side} if side else {})}
    return None


def static_audit_block(prepared) -> Optional[dict]:
    """The run's ``static_audit`` block when its request asks for one, else None: the CPU audit of the
    cubin it sends (lineinfo_split/static_audit.py). Advice, never a refusal, so a failure is its ``error``;
    a cancel or a spent budget stops the run as it would without the audit."""
    if prepared.resolution.body.get("static_audit") is not True:
        return None
    if prepared.subject.pending is not None:
        return {"error": "a pending apply's bytes have no file to audit yet; audit its patch once applied"}
    from rsi_core import nvdisasm
    from ... import operation_budget, static_audit
    try:
        return static_audit.audit(prepared.subject.path, prepared.symbol)
    except (nvdisasm.Cancelled, operation_budget.BudgetExpired):
        raise
    except Exception as e:                  # noqa: BLE001 - advice: the run goes on
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def _dry_launch_reply(prepared):
    audit = static_audit_block(prepared)
    return 200, {"ok": True, "stage": "dry-run", "dry_run": True,
                 **({"static_audit": audit} if audit is not None else {}),
                 "name": prepared.subject.name, "function": prepared.function,
                 "launch": prepared.launch,
                 **({"ref_launch": prepared.reference_launch} if prepared.reference_launch else {}),
                 **({"reference": prepared.reference_meta} if prepared.reference_meta else {}),
                 "symbol": prepared.symbol, "demangled": prepared.entry["demangled"],
                 "stored_launch": prepared.resolution.stored_used,
                 "plan_launch": prepared.resolution.plan_used,
                 **prepared.plan_reply,
                 **({"pack_note": prepared.pack_note} if prepared.pack_note else {}),
                 **({"bench_note": prepared.bench_note} if prepared.bench_note else {}),
                 "expected": prepared.expected_meta,
                 **({"expected_skipped": True} if getattr(prepared, "expected_skipped", False) else {}),
                 # a bound run .h5 dataset whose whole buffer the run waits for (inputs.h5_loads)
                 **({"h5_pending": prepared.h5_pending} if prepared.h5_pending else {}),
                 "launch_from": prepared.resolution.launch_from,
                 **({"default_launch": prepared.default_launch} if prepared.default_launch else {}),
                 "where": where_block(prepared.gpu_type, prepared.subject.path),
                 # the dry run never probes, so no head shrink ran: this says what it may do
                 "readback": {"mode": prepared.readback_mode, "capture": prepared.capture_mode,
                              "elements": prepared.resolution.body.get("readback_elements"),
                              "head_elems": _HEAD_ELEMS},
                 # the whole-buffer storage the run would use, as its reply says it
                 "readback_storage": storage_reply(
                     prepared, compare_side0_args(prepared) if prepared.compare else None),
                 "nthreads": prepared.nthreads, "params": prepared.params,
                 **({"param_bytes": prepared.param_bytes} if prepared.param_bytes else {}),
                 **({"import": import_run_block(prepared.cfg, prepared.subject.name,
                                                prepared.symbol, prepared.param_bytes)}
                    if prepared.entry.get("import") is not None else {}),
                 **({"tensor_maps_unbound": prepared.tensor_maps_unbound}
                    if prepared.tensor_maps_unbound else {}),
                 **({"dims": prepared.dims} if prepared.dims else {}),
                 "input": {"resolved": prepared.inputs},
                 **({"input_checks": prepared.input_checks} if prepared.input_checks else {}),
                 **({"input_set": prepared.only_set} if prepared.only_set else {}),
                 "limits": _launch_limits()}


def _worker_timings_of(payload):
    """A run reply's ``execution.worker_timings``, or None when either is not a dict."""
    ex = payload.get("execution") if isinstance(payload, dict) else None
    wt = ex.get("worker_timings") if isinstance(ex, dict) else None
    return wt if isinstance(wt, dict) else None
