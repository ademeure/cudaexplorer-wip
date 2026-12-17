"""/api/trace: the CUDA value trace of one warp."""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from typing import Optional, Tuple

from ... import gridsym, items, public_gpu, source_text, stages, versions, warp_select
from ...stamps import utc_stamp
from ...nvtools import arch_refusal, clip_stderr as _clip_stderr, split_search_lists
from ...plan_eval import SM_MAP_FILLS as _SM_MAP_FILLS
from ..patches import _find_cubin, _find_source
from ..validate import (_MAX_TRACE_TIMEOUT, _OpConfig, _artifact_dir, _check_launch_bounds, _dim,
                        _exc_payload, _ms, _req_name, _safe_dir_chain, _sanitize_name,
                        _validated_arch, refuse, unknown_keys)
from .. import long_function
from .base import bad_request, codeless_refusal, _remember_launch_spec
from .kernel_source import (TemplateDefs, _needs_2d_block, needs_dynamic_smem, no_trace_source,
                            build_unit,
                            pick_trace_kernel)
from .gpu import literal_grid_value, validated_gpu_type
from .inputs import apply_sm_side
from .launch_args import launch_arguments
from .readback import resolve_args
from .plan_layers import (bind_plan_tensor_maps,
                          plan_signature_check)
from .resolve import (_MAX_TRACE_SMEM, _trace_remembered, launch_plan_reply, plan_reply_of,
                      resolve_launch, unresolved_smem_refusal)
from .default_launch import (_PRE_LAUNCH_STAGES, launch_state, note_default_launch,
                             renote_default_launch, trace_default_launch)
from .gates import inline_sass_block_count, _judge_base, _rebuilt_payload, _unfinished_payload


def _trace_backend():
    """(runner_label, run_fn, why): no run_fn, and a why, while KernelBox is unconfigured."""
    from ... import mcp_trace
    ok, why = mcp_trace.available()
    if ok:
        return mcp_trace.RUNNER_NAME, mcp_trace.run_trace_mcp, None
    return mcp_trace.RUNNER_NAME, None, why

def _plan_warps(res, k: str, body: dict, warp: int, warps):
    """The warp and the set of warps kernel ``k`` traces: the request's, else its own plan's
    ``trace.warp`` or ``trace.warps``, which are defaults. One kernel's plan never chooses another's."""
    if body.get("warp") is not None or warps is not None:
        return warp, warps
    own = res.plan_trace.get(k, (None, None))
    if own[1] is not None:
        return warp, warp_select.parse(own[1])          # the plan checked its shape
    return (int(own[0]) if own[0] is not None else warp), warps


# Every key /api/trace reads: a misspelt key refuses instead of tracing something else.
_TRACE_KEYS = frozenset({
    "name", "kernel", "function", "arch", "gpu_type", "warp", "warps", "timeout",
    "device_iter_cap", "runner", "grid", "block", "shmem", "smem", "dims", "args",
    "input", "stored_launch", "plan", "shape", "cooperative",
    "scope", "blocks", "marks", "iters", "reference", "sb_scope", "l2_start", "ops", "lines",
    "plan_only",
    "version_id"})          # a saved state's frozen source, traced alone (serve/look_measure.py)


def trace_plan_gpu(body: dict, res) -> Optional[dict]:
    """If the plan picks the GPU, the body whose gpu_type trace and preview validate; else None."""
    if body.get("gpu_type") is None and isinstance(res.plan, dict) and res.plan.get("gpu_type"):
        return {"gpu_type": res.plan["gpu_type"]}
    return None


def op_trace(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The CUDA (source-level) value trace of one warp: every probed sub-expression's per-lane values, run through the KernelBox boundary (trace@1; the launch tab's `CUDA trace`)."""
    owned: list = []        # the tree copy this request traces: gone when it ends
    try:
        return _trace(cfg, body, owned)
    finally:
        for d in owned:
            shutil.rmtree(d, ignore_errors=True)


def _trace(cfg: _OpConfig, body: dict, owned: list) -> Tuple[int, dict]:
    err = unknown_keys(body, _TRACE_KEYS, "trace")
    if err is not None:
        return err
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    # Explicit compiler arguments validate before source discovery. The plan selects an
    # omitted target later, before any architecture-dependent source guard is evaluated.
    arch = None
    if body.get("arch") is not None or body.get("gpu_type") is not None:
        arch, bad = _validated_arch(body, cfg)
        if bad is not None:
            return bad
    # scope 'block' traces only the __sass__ block boundaries against the 'else'
    # twin (docs/INLINE_SASS.md §15); validated before any tree is instrumented.
    from .. import blocktrace_ops
    bt_opts, bt_err = blocktrace_ops.validate_request(body)
    if bt_err is not None:
        return bt_err
    block_scope = bt_opts["scope"] == "block"
    # the capture's size before anything is built: the block trace plans its probes and stops
    plan_only = body.get("plan_only", False)
    if not isinstance(plan_only, bool):
        return bad_request("'plan_only' must be a boolean or absent")
    if plan_only and not block_scope:
        return bad_request("'plan_only' sizes a block-scoped trace (scope: \"block\"), whose probe "
                           "table is fixed before it runs; the whole-kernel trace records every "
                           "firing until its buffer fills")
    # `version_id` traces a saved state: its frozen source compiled as its build compiled it, and
    # nothing of the working copy is read or written (serve/look_measure.py)
    from .. import look_measure
    # the trace compiles the state's source and never runs its cubin, so a state whose cubin
    # still holds marker loops traces as the working copy does: trace_scan refuses a loop in the
    # traced kernel's text
    look, refusal = look_measure.resolve(cfg, name, body, compiles_source=True)
    if refusal is not None:
        return refusal
    if look is not None and block_scope:
        return refuse(400, "request", "look_measure_conflict",
                      "scope 'block' builds its twins from the working copy's inline-SASS build, "
                      "so it cannot trace a saved state: omit scope (the parts trace compiles the "
                      "state's own source), or " + look_measure.INSTEAD)
    # the L2 state the traced launches start from (kbox_help('l2_start'))
    l2_asked = body.get("l2_start")
    if l2_asked is not None:
        from rsi_core.l2_policy import resolve_l2
        try:
            l2_asked_state = resolve_l2({"l2_start": l2_asked}, label="trace")[0]
        except ValueError as e:
            return bad_request(str(e))
        if block_scope and l2_asked_state == "warm":
            return bad_request("l2_start 'warm' warms L2 with the kernel's normal run, and a "
                                "block trace builds only instrumented twins: ask full-clean, "
                                "full-dirty or none")
    from ..import_ops import imported_refusal, is_imported
    _imp = is_imported(cfg, name)
    if _imp is not None:
        return imported_refusal(
            name, _imp, "/api/trace (the value trace instruments the source and recompiles it)",
            hint="the SASS trace (/api/sass_trace) captures an imported "
                 "kernel's machine code once it has a launch plan")
    if look is None:
        src_path = _find_source(cfg, name)
        if src_path is None:
            return 404, no_trace_source(name)
    artifact_dir, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return codeless_refusal(200, "persist", dir_err)
    if look is not None:
        src_path, refusal = _look_source(cfg, name, look, artifact_dir, owned)
        if refusal is not None:
            return refusal
    # A multi-file tree traces each kernel's defining file: split_source probes only
    # the file it parses, so a header-defined kernel would trace silently empty.
    tree_dir = os.path.realpath(os.path.join(artifact_dir, "tree"))
    in_tree = os.path.realpath(src_path).startswith(tree_dir + os.sep)
    # An unfinished build left a cubin and source the artifact does not describe.
    # `judged` is the cubin this verdict is about; the snapshot below binds to it. A saved
    # state's files are frozen, so no build of the working copy moves them.
    generation, judged = (None, None) if look is not None else _judge_base(cfg, name)
    if generation == "unfinished":
        return _unfinished_payload(name, 0)
    # The parts trace instruments the working copy, which an inline-SASS build compiles with
    # each __sass__ block as a marker loop whose misaligned stores fault the GPU. Its split keeps
    # only the traced kernel's body, and the engine refuses any marker loop left in the exact
    # text it compiles (trace_scan), so a kernel that reaches no block traces as written. A saved
    # state compiles its blocks as its build's pre-pass did (_look_prepassed), as many as its
    # frozen artifact counts.
    blocks_here = (0 if block_scope else _look_blocks(look) if look is not None
                   else inline_sass_block_count(cfg, name))
    if blocks_here is None:
        return _look_refused(look, "look_trace_unrecorded",
                             "its frozen artifact's __sass__ block count is unreadable",
                             _LOOK_TRACE_INSTEAD)
    if blocks_here > 0 and l2_asked is not None and l2_asked_state == "warm":
        return bad_request(f"l2_start 'warm' warms L2 with the kernel's normal run, which this "
                            f"inline-SASS build compiles with its {blocks_here} __sass__ block(s) "
                            "as marker loops that fault the GPU: ask full-clean, full-dirty or "
                            "none")
    # Validate the shape now; symbolic X takes the resolved GPU's SM count below.
    try:
        grid_mult, grid_rest = gridsym.split(body.get("grid"))
        _tgrid = body.get("grid") if grid_mult is None else [1, *grid_rest]
        grid = _dim(_tgrid, (1, 1, 1))
        block = _dim(body.get("block"), (32, 1, 1))
    except (ValueError, TypeError) as e:
        return bad_request(str(e))
    why = _check_launch_bounds(grid, block)
    if why is not None:
        return bad_request(why)
    try:
        timeout = float(body.get("timeout", 5.0))
    except (TypeError, ValueError):
        return bad_request("bad 'timeout'")
    if not math.isfinite(timeout):
        return bad_request("bad 'timeout': must be a finite number")
    timeout = min(max(timeout, 0.1), _MAX_TRACE_TIMEOUT)
    device_iter_cap = body.get("device_iter_cap")
    if device_iter_cap is not None and (
            isinstance(device_iter_cap, bool)
            or not isinstance(device_iter_cap, int)
            or not 1 <= device_iter_cap <= (1 << 20)):
        return bad_request("'device_iter_cap' must be an int 1..1048576 (first-K firings kept per "
                            "(warp, sub)) or absent")
    warp = body.get("warp", 0)
    if warp is None:
        warp = 0
    if isinstance(warp, bool) or not isinstance(warp, int) or warp < -1:
        return bad_request("'warp' must be an int >= -1 (default 0 = first warp; -1 = all warps)")
    # a set of warps: some blocks crossed with some warps of each (warp_select.py)
    try:
        warps = warp_select.parse(body.get("warps"))
    except warp_select.WarpSelectError as e:
        return bad_request(str(e))
    if warps is not None and body.get("warp") is not None:
        return bad_request("give 'warp' (one global warp index, or -1 for all) or 'warps' (a set: "
                           f"{warp_select.EXAMPLE}), not both")
    # `dims` also flips the trace to the general ABI binder.
    dims = body.get("dims")
    if dims is not None and not isinstance(dims, dict):
        return bad_request("'dims' must be an object {name: int|expression} or absent")
    # 'shmem' is the run panel's spelling. The agreement test is type-sensitive:
    # True == 1 and 1.0 == 1 in Python.
    if "shmem" in body and "smem" in body and not (
            type(body["shmem"]) is type(body["smem"])
            and body["shmem"] == body["smem"]):
        return bad_request(f"'smem' and 'shmem' both given and differ ({body['smem']!r} vs "
                            f"{body['shmem']!r}) — send one")
    smem = body.get("smem", body.get("shmem", 0))
    # Absent is not 0: an explicit value, 0 included, wins over the store.
    smem_explicit = body.get("smem", body.get("shmem")) is not None
    if not (isinstance(smem, int) and not isinstance(smem, bool) and 0 <= smem <= _MAX_TRACE_SMEM):
        return bad_request("'smem' must be an int 0..233472 (dynamic shared-memory bytes) or "
                            "absent")
    # The run's 'args' and 'input', through the same resolvers (mcp_trace's
    # finalize_args). An empty object is normalized to absent so it cannot select
    # the general binder and re-key the capture of a request that changed nothing.
    args_body = body.get("args") or None
    input_body = body.get("input") or None
    runner = body.get("runner", "auto")
    if runner == "local":
        return bad_request("runner 'local' was removed: all execution goes through the KernelBox "
                            "MCP boundary; use 'auto'")
    if runner != "auto":
        return bad_request("'runner' must be 'auto' (default)")
    gpu_type = None
    # a source that is not UTF-8 is refused by name before any parse reads it
    bad = source_text.file_refusal(src_path, os.path.relpath(os.path.realpath(src_path), tree_dir) if in_tree
                                   else os.path.basename(src_path))
    if bad is not None:
        return 200, bad
    from ...gdb_validate import list_kernel_defs
    from ..buildmemo import discovery_kw
    disc = discovery_kw(cfg.workdir, cfg.data_dir, name, src_path,
                        build=_look_build(look) if look is not None else None)
    unit = None                 # prepared from the resolved GPU before the source guards
    try:
        with stages.span(stages.PARSE):
            kdefs = list_kernel_defs(src_path, **disc)
    except Exception as e:
        return 200, _exc_payload("list-kernels", e)
    available = list(dict.fromkeys(n for n, _ in kdefs))
    # each kernel's defining file, first definition winning, and every file that defines the name
    def_file: dict = {}
    def_files: dict = {}
    for _n, _f in kdefs:
        if _n not in def_file and _f:
            def_file[_n] = os.path.realpath(_f)
        if _f:
            def_files.setdefault(_n, set()).add(os.path.realpath(_f))
    # 'function' is what every other op calls this field; ignoring it would trace every kernel.
    if body.get("function") and body.get("kernel") and body["function"] != body["kernel"]:
        return bad_request(f"'function' and 'kernel' both given and differ ({body['function']!r} "
                            f"vs {body['kernel']!r}) — send one")
    if body.get("function") and not body.get("kernel"):
        body = dict(body, kernel=body["function"])
    if body.get("kernel"):
        want = body["kernel"]
        tdefs = TemplateDefs(src_path, **disc)
        kernel, refusal = pick_trace_kernel(want, available, tdefs)
        if refusal is not None:
            return refusal
        for _n, _f in (tdefs.read or ()):
            if _n == kernel and _f and kernel not in def_file:
                def_file[kernel] = os.path.realpath(_f)
        kernels = [kernel]
        # A mangled selection names one exact overload: keep the symbol, the runner requires it.
        sel_symbol = want if (want != kernel and want.startswith("_Z")) else None
        if sel_symbol and f"{len(kernel)}{kernel}I" in sel_symbol:
            # a template instance (its name is followed by template arguments, "I...E") may be one of several
            # same-named kernels: count every file that defines a template of the name, so the refusal below sees
            # one in another file too; a plain kernel's pick never counts templates (CUTLASS's Kernel, say)
            try:
                for _n, _f in tdefs():
                    if _n == kernel and _f:
                        def_files.setdefault(_n, set()).add(os.path.realpath(_f))
            except Exception:                      # noqa: BLE001 — no template walk, no extra files
                pass
    else:
        if len(available) > 1 and public_gpu.public():
            # one GPU call per kernel would hold a shared GPU as long as all of them together
            return bad_request(f"name the kernel to trace in 'kernel': this shared server traces one kernel a "
                               f"press, and this source defines {len(available)} ({', '.join(available[:6])}"
                               f"{', ...' if len(available) > 6 else ''})")
        kernels = available
        sel_symbol = None
    if not kernels:
        tnames = sorted({n for n, _f in TemplateDefs(src_path, **disc)()})
        if tnames:
            return 200, {"ok": False, "stage": "list-kernels",
                         "templates": tnames,
                         "error": "the source defines no plain __global__ kernel, only the "
                                  f"template(s) {tnames}, and a trace runs ONE instantiation: send "
                                  "its mangled cubin symbol (the name the SASS pane lists) as "
                                  "'kernel'"}
        return codeless_refusal(200, "list-kernels", "no __global__ kernels found in the source")
    # a section of a long function is the block scope with lines, or with ops false, never every operation
    if not (block_scope and (bt_opts["lines"] is not None or not bt_opts["ops"])):
        refusal = long_trace_refusal(look.path if look is not None else _find_cubin(cfg, name),
                                     [sel_symbol] if sel_symbol else kernels,
                                     'send scope: "block" with lines: [first, last], or with ops: false '
                                     "(the __sass__ blocks and __trace__ calls alone)")
        if refusal is not None:
            return refusal
    # A trace and a run of one kernel must launch it the same way, so the trace reads
    # the store /api/sassrun writes; 'stored_launch': false bypasses read and write.
    use_stored = body.get("stored_launch", True)
    if not isinstance(use_stored, bool):
        return bad_request("'stored_launch' must be a boolean (false bypasses the per-kernel "
                            "launch-spec store) or absent")
    # A key present with a null value is not a choice.
    explicit = {k for k in ("grid", "block", "args", "input", "dims") if body.get(k) is not None}
    if body.get("smem") is not None or body.get("shmem") is not None:
        explicit.add("smem")
    defaults = {"grid": grid, "block": block, "smem": smem,
                "args": args_body, "input": input_body, "dims": dims}
    # A per-parameter override is written against one signature; across kernels it
    # would trace and persist the kernels before the one that refuses it.
    multi = {k for k in ("args", "input", "dims") if k in explicit}
    if multi and len(kernels) > 1:
        return bad_request(f"{sorted(multi)} are per-kernel launch overrides but this request "
                            f"traces {len(kernels)} kernels {kernels} — send 'kernel' (or "
                            "'function') to name the one they apply to", kernels=kernels)
    def prepare_target(resolution, locks):
        nonlocal arch, gpu_type, unit, grid
        pick = trace_plan_gpu(body, resolution) or body
        # an unpicked GPU of a saved state's trace is one that loads its build's arch
        gpu_type, bad = validated_gpu_type(pick, cfg,
                                           cubin_path=look.path if look is not None else None)
        if bad is not None:
            return bad
        from .gpu import gpu_arch_lock_refusal
        # an estimate uses no GPU, and an earlier version is not this plan's (ktime_ops, sasstrace_ops, profile_ops)
        from ..look_measure import earlier
        for allowed_arches in () if plan_only or earlier(cfg, name, look) else locks:
            lock = gpu_arch_lock_refusal(gpu_type, allowed_arches)
            if lock is not None:
                return lock
        if grid_mult is not None:
            value, why = literal_grid_value(body.get("grid"), gpu_type)
            if why is not None:
                return bad_request(why)
            grid = _dim(value, (1, 1, 1))
            why = _check_launch_bounds(grid, block)
            if why is not None:
                return bad_request(why)
            defaults["grid"] = grid
            for launch in (resolution.launches or {}).values():
                launch["grid"] = grid
        from ..validate import artifact_arch
        own = look.art.get("arch") if look is not None else artifact_arch(cfg.data_dir, name)
        arch, bad = _validated_arch(dict(body, gpu_type=gpu_type), cfg, own_arch=own, runs=True)
        if bad is None and look is not None:
            arch, bad = _look_arch(look, arch, gpu_type)
        if bad is not None:
            return bad
        from ..staleness import refusal as freshness_refusal
        stale = freshness_refusal(cfg, "trace", dict(body, name=name, gpu_type=gpu_type))
        if stale is not None:
            return stale
        unit = build_unit(cfg, name, src_path, arch=arch, look=look)
        return None

    res, refusal = resolve_launch(
        cfg, name, body, verb="trace", use_stored=use_stored, kernels=kernels,
        smem=smem, smem_explicit=smem_explicit, defaults=defaults,
        explicit=explicit,
        symbols={kernels[0]: sel_symbol} if sel_symbol else None,
        prepare_target=prepare_target,
        # The defining file: an `extern __shared__` in a header is invisible in the main TU.
        needs_smem=lambda k: needs_dynamic_smem(def_file.get(k, src_path), k, unit),
        # a trace from look evaluates no plan (its evaluation files are the working copy's)
        evaluate_plan=look is None)
    if refusal is not None:
        return refusal
    if look is not None:
        refusal = look_measure.plan_refusal(res, name, kernels[0] if kernels else None)
        if refusal is not None:
            return refusal
    launches, store, store_keys = res.launches, res.store, res.store_keys
    # Symbolic request geometry is resolved after the record is read, so validate
    # each final grid together with its inherited or plan-selected block.
    for launch in launches.values():
        why = _check_launch_bounds(launch["grid"], launch["block"])
        if why is not None:
            return bad_request(why)
    def _default_of(ks):
        return trace_default_launch(
            name, launches, ks, explicit, res.launch_from,
            has_plan=getattr(res, "plan", None) is not None,
            plan_pending=bool(getattr(res, "plan_pending", None)), cfg=cfg,
            plan=getattr(res, "plan", None))

    # Kernels whose grid or block nobody set, said first in the reply.
    note_default_launch(_default_of(kernels))
    # The plan's warp, set of warps and gpu are defaults; the request's always win. Each kernel
    # takes its own plan's (_plan_warps, in the loop below).
    asked_warp, asked_warps = warp, warps
    plan_gpu = trace_plan_gpu(body, res)
    if plan_gpu is not None:
        if isinstance(res.launch_from, dict):
            res.launch_from["gpu_type"] = "plan"
    smem_refusal = unresolved_smem_refusal(res, smem_explicit=smem_explicit, use_stored=use_stored)
    if smem_refusal is not None:
        return smem_refusal
    blind = [k for k in kernels
             if launches[k]["block_defaulted"]
             and launches[k]["block"][1] == 1 == launches[k]["block"][2]
             and _needs_2d_block(def_file.get(k, src_path), k, unit)]
    if blind:
        return codeless_refusal(200, "request", f"kernel(s) {blind} index a 2-D __shared__ tile with "
                                        "threadIdx.y/.z but no 'block' was given — the trace would "
                                        f"launch the 1-D default {list(block)}, under which that "
                                        "indexing leaves the tile and the GPU reports only "
                                        "CUDA_ERROR_ILLEGAL_ADDRESS. Send 'block' (e.g. [16,16,1]) "
                                        "with any 'grid'/'args'/'dims' this kernel needs — or run "
                                        "it once through /api/sassrun with a working launch: that "
                                        "spec is remembered per kernel and inherited here.",
                        kernels_needing_block=blind)
    # The target GPU's per-block shared-memory maximum, when its arch is known here
    # (docs/RUN_CAPS.md); the trace builds its own copy, so only the dynamic bytes count.
    from ...sasspatch import shmem_over_arch_cap
    from ..validate import _arch_for_gpu_type
    from .gpu import in_tree_sm_arch
    _sm_arch = _arch_for_gpu_type(gpu_type) or in_tree_sm_arch(gpu_type)
    for k in kernels:
        why = shmem_over_arch_cap(launches[k]["smem"], _sm_arch)
        if why is not None:
            return 400, {"ok": False, "stage": "request", "code": "smem_over_arch_limit",
                         "kernel": k, "error": f"{gpu_type} ({_sm_arch}) cannot launch this "
                                               f"block: {why}",
                         "hint": "lower smem (the plan's smem or the request's), or pick a GPU "
                                 "with more shared memory per block (gpu_type)"}
    # Capability is checked only after the whole request is validated, so a bad
    # request refuses as such whether or not the boundary is up.
    kb_name, kb_fn, kb_why = _trace_backend()
    if kb_fn is None:
        from ...kbox_client import unconfigured_words
        kb_why, kb_hint = unconfigured_words(kb_why)
        return codeless_refusal(200, "mcp-config", "/api/trace executes code on a Modal GPU through the "
                                           "KernelBox MCP boundary, which is not configured: "
                                           f"{kb_why}", hint=kb_hint)
    # Every traced launch, both sides of a block trace too, starts from one L2 state.
    from ... import mcp_exec as _mx
    _l2_state, l2_wire, l2_note = _mx.l2_start_request(l2_asked, what="the CUDA trace")
    kb_fn = _mx.in_l2_start_scope(kb_fn, l2_wire)
    run_block_trace = _mx.in_l2_start_scope(blocktrace_ops.run_kernel, l2_wire)
    trace_root = _safe_dir_chain(artifact_dir, ("trace",))
    if trace_root is None:
        return codeless_refusal(200, "persist", "refusing trace workdir: 'trace' is a symlink or not a "
                                        "directory")
    from .. import tree_record
    from ...items import buildlock
    # the working copy's inline-SASS apply, whose exact preset a block trace's SASS twin takes; a
    # saved state has no block trace
    apply = None
    if look is not None:
        # A saved state's artifact, build and source are frozen, so no lock holds them and no
        # snapshot binds them: its version is the one traced, and its copy is _look_source's,
        # which holds what its build read beside its source. A raw -I into the directory its build
        # compiled in reads the copy.
        from ...versions import artifact_of
        artifact = look.art
        version = dict(look.desc, id=look.vid)
        copy, beside = os.path.dirname(src_path), ()
        live_dir = os.path.realpath(os.path.join(cfg.workdir, artifact_of(look.desc) or name))
        trace_nvcc_flags, trace_defines, refusal = _trace_flags(cfg, _look_build(look), artifact)
        if refusal is None:
            # the scan reads what the compile will: its header-search paths as they are moved
            # into the copy below, so a directory beside the source reads its frozen files; each
            # comma list of the build's is one option per path first (nvtools.split_search_lists),
            # so the copy's own path stays one path
            scan_flags, why = tree_record.flags_into_copy(split_search_lists(trace_nvcc_flags), live_dir, copy)
            refusal = (bad_request(why) if why is not None else
                       _look_reads_live_files(look, src_path, arch, scan_flags, trace_defines))
        if refusal is not None:
            return refusal
    else:
        # Under the build lock from the artifact read to the copy of the tree the runner compiles,
        # so no build lands between the checks and what the trace instruments.
        with buildlock.build_lock(cfg.data_dir, name):
            # Bind the trace to the complete artifact generation (headers and attributions too).
            try:
                from ..validate import _stat_key
                artifact_path = versions.artifact_path(cfg.data_dir, name)
                art_stat = _stat_key(artifact_path)  # before the read: proof key
                artifact = json.loads(items.read_payload(artifact_path))
                if artifact.get("schema") != "lineinfo-split/artifact@1":
                    raise ValueError("current data artifact is not artifact@1")
                from ..buildmemo import recorded_build
                trace_nvcc_flags, trace_defines, refusal = _trace_flags(
                    cfg, recorded_build(cfg.data_dir, name), artifact)
                if refusal is not None:
                    return refusal
                cubin_rel = cfg.cubins.get(name) or os.path.join(name, name + ".cubin")
                base_cubin = os.path.join(cfg.workdir, cubin_rel)
                from ...versions import snapshot_version
                # `reuse_proven`: the artifact was just read and the cubin is the one on disk (S12).
                with stages.span("snapshot"):
                    version = snapshot_version(
                        cfg.data_dir, artifact, artifact_file=name + ".json", label=name,
                        cubin_path=base_cubin if os.path.isfile(base_cubin) else None,
                        reuse_proven=True, art_stat=art_stat)
            except items.ItemError as exc:
                if exc.code == "cubin_mismatch":
                    # a build in another process swapped the cubin since the gates judged it
                    return _rebuilt_payload(name, 0, "trace")
                return codeless_refusal(200, "snapshot",
                                "cannot bind the trace to an immutable complete artifact "
                                f"generation: {type(exc).__name__}: {exc}")
            except Exception as exc:
                return codeless_refusal(200, "snapshot",
                                "cannot bind the trace to an immutable complete artifact "
                                f"generation: {type(exc).__name__}: {exc}")
            # A build in another process may have swapped the cubin since the gates judged it.
            if ((version.get("hashes") or {}).get("cubin_sha256") or None) != judged:
                return _rebuilt_payload(name, 0, "trace")
            if block_scope:
                from ..patches import _load_patches
                apply = blocktrace_ops.active_apply(_load_patches(cfg.workdir, name), judged)
            # the parts trace compiles a copy of the source of its own; the block trace builds both
            # twins from the locked artifact's text, and needs a copy of the tree only for headers
            # a raw -I finds there, which the artifact may not carry
            copy = None
            # a single source's copy holds the files its build read beside it too, and a raw -I
            # into its directory reads the copy, as into a tree
            beside = None if in_tree else tree_record.beside(cfg.workdir, name)
            live_dir = tree_dir if in_tree else os.path.dirname(os.path.abspath(src_path))
            if not block_scope or ((in_tree or beside is not None)
                                   and tree_record.reaches(trace_nvcc_flags, live_dir)):
                tree_record.prune_copies(trace_root)
                copy, why = tree_record.private_copy(tree_dir if in_tree else src_path, trace_root,
                                                     beside or ())
                if why is not None:
                    return codeless_refusal(200, "persist", why)
                owned.append(copy)
            if copy is not None:
                # the copy must be the tree or single source that build compiled, which a build
                # that failed after rewriting it is not
                why = (tree_record.moved(cfg.workdir, name, copy, judged) if in_tree else
                       tree_record.source_moved(cfg.workdir, name,
                                                os.path.join(copy, os.path.basename(src_path)),
                                                judged))
                if why is not None:
                    from ..expect_version import source_not_built
                    return source_not_built(cfg.workdir, name, why, not in_tree, hint=(
                        f"build {name} again (project_build for a project target, recompile "
                        "otherwise), which writes its source again and records what it reads"))
    live_src = src_path      # the block trace keys a tree artifact's membership on this path
    plain_includes = {}
    if block_scope:
        # a raw -I into the live tree reads the copy; a relative one refuses either way
        trace_nvcc_flags, why = (tree_record.flags_into_copy(trace_nvcc_flags, live_dir,
                                                             copy or live_dir)
                                 if in_tree or beside is not None else (trace_nvcc_flags, None))
        if why is not None:
            return bad_request(why)
    elif copy is not None and in_tree:
        # every path the parts trace compiles from now names this request's copy
        from ...verify import into_copy

        def _in_copy(p):
            return into_copy(tree_dir, copy, [p])[0]
        src_path = _in_copy(src_path)
        def_file = {k_: _in_copy(f) for k_, f in def_file.items()}
        if disc.get("includes"):
            disc = dict(disc, includes=into_copy(tree_dir, copy, disc["includes"]))
        trace_nvcc_flags, why = tree_record.flags_into_copy(trace_nvcc_flags, tree_dir, copy)
        if why is not None:
            return bad_request(why)
        tree_dir = copy
    elif copy is not None:
        # a single source compiles from its copy, its includes found in the copy, which holds
        # the files its build read beside it, or, for a record that does not list
        # them, beside the original, as the runner's default directory was
        plain_includes = {"includes": [copy if beside is not None
                                       else os.path.dirname(os.path.abspath(live_src))]}
        src_path = os.path.join(copy, os.path.basename(live_src))
        if beside is not None:
            trace_nvcc_flags, why = tree_record.flags_into_copy(trace_nvcc_flags, live_dir, copy)
            if why is not None:
                return bad_request(why)

    # Replay the artifact's split configuration, or the trace never identity-joins ("stale").
    split_builtins_flag, helpers_flag = trace_split_flags(artifact)

    t0 = time.monotonic()
    results = []
    # A count, not per-kernel stage names, so the rollup stays comparable.
    stages.note(kernels=len(kernels))
    with stages.span("plan_match"):
        plan_mismatch = _plan_mismatch(cfg, name, look, launches, kernels,
                                       {kernels[0]: sel_symbol} if sel_symbol else {},
                                       res.launch_from)

    def _stopped(reply, launched=None):
        """Kernel ``k``'s refusal, with the kernels that ran before it (their traces are stored).
        ``launched``: whether ``k`` launched before it stopped, where its site knows (else its
        stage says). The default-launch warning names only the kernels that launched, and only
        a refusal after some launch carries it."""
        code_, payload = reply
        if launched is None:
            launched = launch_state(payload) is not None
        ran = {r.get("kernel") for r in results} | ({k} if launched else set())
        renote_default_launch(_default_of([x for x in kernels if x in ran]), bool(ran))
        if results and isinstance(payload, dict):
            payload = dict(payload, kernels_done=list(results))
        said = [row for x in kernels if x in ran for row in plan_mismatch.get(x, ())]
        if said and isinstance(payload, dict):
            payload = dict(payload, launch_plan_mismatch=said)
        return code_, payload

    for k in kernels:
        warp, warps = _plan_warps(res, k, body, asked_warp, asked_warps)
        wdir = _safe_dir_chain(trace_root, (_sanitize_name(k),))
        if wdir is None:
            return _stopped((200, {"ok": False, "stage": "persist", "kernel": k,
                                   "error": "refusing kernel trace workdir: it is a "
                                            "symlink or not a directory"}), launched=False)
        runner_used = kb_name
        k_tree = {}
        if len(def_files.get(k, ())) > 1:
            # the names are unqualified, so the file to instrument for a::k or b::k is unknown, in a project tree
            # or in a single source and the headers it includes
            files = sorted(def_files[k])
            where = sorted(os.path.relpath(f, os.path.commonpath(files)) for f in files)
            code_, payload = codeless_refusal(
                200, "unsupported", f"more than one file defines a kernel named {k!r} ({', '.join(where)}), and "
                "the trace cannot tell which one defines the kernel you picked: rename one of them to trace it")
            return _stopped((code_, dict(payload, kernel=k, defined_in=where)), launched=False)
        if in_tree:
            kd = def_file.get(k, os.path.realpath(src_path))
            if kd.startswith(tree_dir + os.sep):
                k_tree = {"tree_root": tree_dir, "target_rel": os.path.relpath(kd, tree_dir),
                          "includes": disc["includes"]}
        eff = launches[k]
        # Resolver refusals keep their status and stage: a bad args/input stays a 400.
        finalize_refusal: dict = {}
        pack_notes: list = []  # plan pack groups a request override broke

        def _finalize(spec, meta, _eff=eff, _bag=finalize_refusal, _notes=pack_notes):
            s2, resolved, ferr = finalize_trace_inputs(
                cfg, spec, meta, args=_eff["args"], inp=_eff["input"],
                place=_eff.get("place"), gpu_type=gpu_type,
                pack=_eff.get("pack"), packs=_eff.get("packs"), notes=_notes,
                tmaps=_eff.get("tmaps"), inp_layers=_eff.get("input_layers"),
                # the signature as bound (a plan's hidden buffers joined it), for the write-back
                bound=_bag, in_place=True)
            if ferr is not None:
                _bag["r"] = ferr
                return None, None, ferr[1].get("error", "bad args/input")
            return s2, resolved, None

        fin = (_finalize if (eff["args"] is not None
                             or eff["input"] is not None
                             or eff.get("place") or eff.get("pack")
                             or eff.get("tmaps")) else None)
        # packed members, for the buffer-cap check the adapter runs before its compile
        pack_groups = _trace_pack_groups(eff)

        def _with_pack_note(d, _notes=pack_notes):
            # a dropped group changes the allocation; said once (a block trace finalizes twice)
            if _notes:
                d["pack_note"] = "; ".join(dict.fromkeys(_notes))
            return d

        if block_scope and warps is not None:
            # a block trace gates one warp's threads at compile time
            try:
                warp = warps.one_warp(math.prod(eff["grid"]), (math.prod(eff["block"]) + 31) // 32)
            except warp_select.WarpSelectError as e:
                # say whose set it is: a request that named none got the plan's
                whose = "" if body.get("warps") is not None else (
                    "the plan's trace.warps (a request's 'warp' outranks it): ")
                # through _stopped, as every refusal in this loop: an earlier kernel may have traced
                code_, payload = bad_request(whose + str(e))
                return _stopped((code_, dict(payload, kernel=k)), launched=False)
        if block_scope:
            try:
                bt = run_block_trace(
                    cfg, name=name, kernel=k, src_path=live_src, arch=arch,
                    artifact=artifact, build=version.get("build"), apply=apply,
                    opts=bt_opts, eff=eff, gpu_type=gpu_type,
                    timeout=timeout, warp=warp, workdir=wdir,
                    nvcc_flags=trace_nvcc_flags, defines=trace_defines,
                    symbol=(sel_symbol or None), finalize_args=fin,
                    pack_groups=pack_groups, plan_only=plan_only,
                    # a raw -I into the source's directory or the tree reads the copy, which stands for
                    # it, so a header read there is the person's own and named as such
                    copies=None if copy is None else {copy: live_dir},
                    verify_execution=lambda result, inputs, expects: verify_trace_execution(
                        cfg, result, inputs, expects, gpu_type))
            except Exception as e:
                return _stopped((200, _exc_payload("block_trace", e, kernel=k)))
            if bt.get("plan_only"):
                results.append({"kernel": k, "plan_only": True, "estimate": bt["estimate"],
                                **({"warnings": bt["warnings"]} if bt.get("warnings") else {}),
                                "launch": {"grid": list(eff["grid"]), "block": list(eff["block"])}})
                continue
            if not bt.get("ok") and finalize_refusal.get("r") is not None:
                # The block adapter reports every failure as 200/unsupported.
                return _stopped(finalize_refusal["r"], launched=False)
            if not bt.get("ok"):
                payload = {"ok": False, "kernel": k, "stage": bt.get("stage", "block_trace")}
                # a source_not_utf8 refusal's file, line and byte offset too
                for key in ("error", "code", "hint", "detail", "side", "gpu", "launch", "file", "line",
                            "offset"):
                    if bt.get(key) is not None:
                        payload[key] = bt[key]
                if eff["inherited"]:
                    payload["stored_launch"] = eff["inherited"]
                return _stopped((200, _with_pack_note(payload)))
            # its operation probes record its own split of the twins, which joins a verbatim build's
            # statements by source range, as a parts trace of that build does
            for side in ("sass", "ref"):
                with_split_replay(bt.get(side), None, verbatim=look_measure.is_verbatim(artifact))
            try:
                with stages.span(stages.PERSIST):
                    entry = blocktrace_ops.persist(
                        cfg, name, k, bt, arch, eff, version, runner_used,
                        functools.partial(persist_trace, plan_mismatch=plan_mismatch.get(k)))
            except Exception as e:
                return _stopped((200, _exc_payload("trace", e, kernel=k)), launched=True)
            if eff["inherited"]:
                entry["stored_launch"] = eff["inherited"]
            entry["elapsed_ms"] = bt.get("elapsed_ms")
            results.append(_with_pack_note(entry))
            continue
        if k_tree:
            replay_rel = k_tree["target_rel"]
            replay_path = os.path.join(tree_dir, *replay_rel.split("/"))
        else:
            replay_rel = ((artifact.get("files") or [{}])[0] or {}).get("path")
            replay_path = src_path
        replay_keys, replay_note, replay_refusal = trace_split_replay(
            artifact, replay_rel, replay_path)
        if replay_refusal is not None:
            code_, payload = replay_refusal
            return _stopped((code_, dict(payload, kernel=k)), launched=False)
        if look is not None:
            # the mangled symbol a request picked, which a templated or overloaded name needs
            refusal = _look_signature_refusal(cfg, name, look, sel_symbol or k, eff, res)
            if refusal is not None:
                return _stopped(refusal, launched=False)
        def traced(keys):
            """The runner's trace of kernel ``k``, the statements ``keys`` kept whole."""
            return kb_fn(src_path, k, arch=arch,
                         grid=eff["grid"], block=eff["block"],
                         # a saved state compiles for its own arch (_look_arch), the
                         # working copy for the GPU's
                         **({"target_arch": arch} if look is not None else {}),
                         timeout=timeout,
                         workdir=wdir, gpu_type=gpu_type,
                         device_iter_cap=device_iter_cap,
                         warp=warp, warps=warps, dims=eff["dims"], smem=eff["smem"],
                         **{key: eff[key] for key in ("gpu_count", "multi_gpu", "launch_attrs", "cluster")
                            if key in eff},
                         **({"cooperative": True}
                            if eff.get("cooperative") else {}),
                         finalize_args=fin, pack_groups=pack_groups,
                         verify_execution=lambda result, inputs, expects: verify_trace_execution(
                             cfg, result, inputs, expects, gpu_type),
                         nvcc_flags=trace_nvcc_flags,
                         **({"defines": trace_defines} if trace_defines else {}),
                         split_builtin_reads=bool(split_builtins_flag),
                         split_inline_helpers=bool(helpers_flag),
                         **({"split_reverted": keys} if keys else {}),
                         **({"symbol": sel_symbol} if sel_symbol
                            else {}),
                         **(k_tree or plain_includes))
        try:
            t, whole_note = verbatim_whole_retry(
                traced(replay_keys), traced, artifact, replay_rel, replay_path)
            replay_note = whole_note or replay_note
        except Exception as e:
            return _stopped((200, _exc_payload("trace", e, kernel=k)))
        if l2_note and isinstance(t, dict) and "error" not in t:
            t["l2_start_note"] = l2_note
        if t is None:
            return _stopped((200, {"ok": False, "stage": "driver", "kernel": k,
                                   "error": "could not build a launch driver "
                                            "(kernel parameters not recognized)"}),
                            launched=False)
        if t.get("error") == "unsupported":
            if finalize_refusal.get("r") is not None:
                code_, payload = finalize_refusal["r"]
                payload = dict(payload, kernel=k)
            else:
                code_ = 200
                payload = {"ok": False, "stage": "unsupported", "kernel": k,
                           "error": t.get("reason",
                                          "request shape outside the trace adapter's support")}
                if t.get("code"):
                    payload["code"] = t["code"]
                if t.get("sms") is not None:
                    # one_block_per_sm_broken: which block ran on which SM, so the next ask can name them
                    payload["sms"] = t["sms"]
                if t.get("code") == "marker_twin_not_runnable" and blocks_here > 0:
                    payload.update(blocks=blocks_here,
                                   hint=(block_kernel_trace_hint(name, k) if look is None
                                         else _look_block_hint(name, k)))
            if eff["inherited"]:
                payload["stored_launch"] = eff["inherited"]
                payload.setdefault(
                    "hint", f"launch keys {eff['inherited']} were inherited from the per-kernel "
                            f"launch-spec store entry {store_keys[k]!r} — fix them through "
                            "/api/sassrun, send them explicitly, or pass 'stored_launch': false to "
                            "bypass the store")
            return _stopped((code_, _with_pack_note(payload)), launched=False)
        if t.get("error") == "mcp":
            p = {"ok": False, "stage": t.get("stage", "mcp"), "kernel": k,
                 "error": t.get("reason") or t.get("error_text")
                 or "MCP execution failed", "runner": kb_name}
            for extra in ("hint", "gpu", "launch"):
                if t.get(extra) is not None:
                    p[extra] = t[extra]
            if eff["inherited"]:
                p["stored_launch"] = eff["inherited"]
            from_plan = sorted(set(eff.get("from_plan") or ()))
            if eff.get("stored_input") and "input" not in from_plan:
                p["input_note"] = res.input_note
            if from_plan:
                p["plan_launch"] = from_plan
            # A fault under a launch nobody specified is the tracer's own heuristic talking.
            if (t.get("stage") == "exec" and "hint" not in p
                    and not (explicit | set(eff["inherited"])
                             | set(from_plan))):
                p["hint"] = (
                    "this launch was derived from the kernel signature alone (see 'launch': int "
                    "scalars = total threads, buffers = max(4096, threads)) — send "
                    "'grid'/'block'/'args'/'dims' for a kernel whose indexing is not linear in the "
                    "thread count, or configure it once through /api/sassrun (the spec is "
                    "remembered per kernel and inherited here).")
            elif (t.get("stage") == "exec" and "hint" not in p and from_plan and not explicit):
                p["hint"] = (
                    f"this launch took {', '.join(from_plan)} from the kernel's launch plan (see "
                    "'launch' for what ran) — check them in the Plan tab, or send the keys to "
                    "override the plan for this trace.")
            # the runner says whether the kernel ran where it read the run's result
            return _stopped((200, _with_pack_note(p)),
                            launched=t["ran"] if isinstance(t.get("ran"), bool)
                            else t.get("stage") not in _PRE_LAUNCH_STAGES)
        if "error" in t:
            # the runner's own stage when it names one (a too-big table is "capability", before
            # any launch), with its code and hint
            out = {"ok": False, "stage": t.get("stage") or t["error"], "kernel": k,
                   "error": t.get("reason") or (
                       f"the trace stopped at its {t['error']!r} stage"),
                   **{key: t[key] for key in ("code", "hint") if t.get(key)},
                   "stderr": _clip_stderr(t.get("stderr", ""))}
            # the page offers a GPU whose arch has it, as for a build (recompile_persist.artifact_or_error)
            refused = arch_refusal(t.get("stderr"), arch) if t["error"] == "compile" else None
            if refused:
                out["arch_refused"] = refused
            return _stopped((200, out))
        with_split_replay(t, replay_note, verbatim=look_measure.is_verbatim(artifact))
        with stages.span(stages.PERSIST):
            try:
                entry = persist_trace(cfg, name, k, t, arch, eff["grid"],
                                       eff["block"], version, runner_used, look=look,
                                       plan_mismatch=plan_mismatch.get(k))
            except Exception as e:
                return _stopped((200, _exc_payload("trace", e, kernel=k)), launched=True)
            entry["launch"] = {"grid": list(eff["grid"]),
                               "block": list(eff["block"]), "smem": eff["smem"],
                               **({"cooperative": True}
                                  if eff.get("cooperative") else {}),
                               **({"cluster": list(eff["cluster"])} if eff.get("cluster") else {})}
            # Always, 0 included, and beside the launch block too: these bytes vary per kernel.
            entry["smem"] = eff["smem"]
            if eff["inherited"]:
                entry["stored_launch"] = eff["inherited"]
            if finalize_refusal.get("renamed"):
                entry["plan_args_renamed"] = finalize_refusal["renamed"]
            _with_pack_note(entry)
            # a trace from look writes nothing of the working copy, its remembered launch included
            if use_stored and look is None:
                spec_body = _trace_remembered(
                    store.get(store_keys[k]), eff, explicit, finalize_refusal.get("meta"))
                # The store is shared and /api/sassrun caps shmem at the worker's opt-in
                # ceiling, so a bigger value, even one merged from an older entry, is never stored.
                if not isinstance(spec_body.get("shmem"), int) or spec_body["shmem"] > 233472:
                    spec_body.pop("shmem", None)
                _remember_launch_spec(cfg.workdir, name, store_keys[k], spec_body, cfg)
        results.append(entry)
    if plan_only:
        return 200, {"ok": True, "stage": "plan_only", "name": name, "plan_only": True,
                     "elapsed_ms": _ms(t0), "kernels": results}
    runners = {r["runner"] for r in results}
    smems = {r["launch"]["smem"] for r in results if isinstance(
        r.get("launch"), dict) and "smem" in r["launch"]}
    inherited_any = set()
    for k in kernels:
        inherited_any.update(launches[k]["inherited"])
    launch_from = res.launch_from
    return 200, {"ok": True, "stage": "done", "name": name,
                 "runner": runners.pop() if len(runners) == 1 else "mixed",
                 # Only if all kernels agree: a whole-file trace may bind each kernel's own bytes.
                 **({"smem": smems.pop()} if len(smems) == 1 else {}),
                 **({"stored_smem": True, "smem_source": res.smem_why}
                    if "smem" in inherited_any and res.smem_why else {}),
                 "launch_from": launch_from,
                 **plan_reply_of(res), **launch_plan_reply(res),
                 **({"launch_plan_mismatch": [row for k in kernels
                                              for row in plan_mismatch.get(k, ())]}
                    if plan_mismatch else {}),
                 **({"plan_args_renamed": results[0]["plan_args_renamed"]}
                    if len(results) == 1
                    and results[0].get("plan_args_renamed") else {}),
                 **({"input_note": res.input_note} if res.input_note else {}),
                 **(_look_fields(look) if look is not None else {}),
                 "elapsed_ms": _ms(t0),
                 "kernels": results}


def long_trace_refusal(cubin_path: Optional[str], kernels, hint: str) -> Optional[Tuple[int, dict]]:
    """The refusal of a CUDA trace of every operation of a long function (serve/long_function.py), read from
    the stored base cubin: the trace compiles its own copy of the same source. A kernel's plain C++ name
    counts the symbol the trace's runner resolves it to, and one it cannot resolve is left to the runner's
    own refusal. None for a short function."""
    from ... import mcp_trace
    # no stored cubin (a path of None), or one a build replaced since: the trace's own read names it
    try:
        with open(cubin_path, "rb") as fh:
            cubin = fh.read()
    except (OSError, TypeError):
        return None
    symbols = [mcp_trace._cubin_kernel_symbol(cubin, k)[0] for k in kernels]
    rows = max((long_function.function_rows(cubin, s) or 0 for s in symbols if s), default=0)
    if rows <= long_function.LONG_FUNCTION_ROWS:
        return None
    return long_function.needs_section(rows, "this function", "the CUDA trace", hint)


def _plan_mismatch(cfg: _OpConfig, name: str, look, launches: dict, kernels: list,
                   symbols: dict, launch_from) -> dict:
    """``{kernel: [{side, kernel, warning, ...}]}`` for each kernel whose state launches otherwise
    than under the plan it was made under, as every other GPU verb says
    (``plan_versions.launch_mismatch``). A trace compiles the source, so the state is ``look``'s or
    the working copy's, and never a patch's. Each kernel is checked under its own symbol
    (``symbols``, the mangled one a request picked, else its name) and the plan that sized its
    own launch (the resolver's per-kernel ``plan_id``)."""
    from .. import plan_versions
    named = plan_versions.request_named(launch_from)
    out = {}
    for k in kernels:
        eff = launches[k]
        got = plan_versions.launch_mismatch(
            cfg, name, symbols.get(k) or k, {"plan_id": eff.get("plan_id")}, look, None,
            {"grid": eff["grid"], "block": eff["block"], "shmem": eff["smem"]},
            verb="trace", named=named)
        if got:
            out[k] = [dict(row, kernel=k) for row in got]
    return out


def _trace_flags(cfg: _OpConfig, build: dict, artifact: dict):
    """The flags and defines the trace compiles with, as ``build`` built ``artifact`` ->
    ``(nvcc flags, {NAME: value} or None, None)`` or ``(None, None, refusal)``. The artifact's flags
    (fast math, FTZ), but never past a tightened operator policy; its defines go as defines (the
    flags carry them folded as -D, which the policy refuses)."""
    from ..buildmemo import defines_of
    from ..nvcc_policy import validate_flags
    flags, defines = defines_of(build, artifact.get("nvcc_flags"))
    flags, flag_error = validate_flags(flags, policy=cfg.nvcc_flags_policy,
                                       label="artifact.nvcc_flags")
    if flag_error is not None:
        return None, None, bad_request(flag_error)
    return flags, defines, None


def _look_arch(look, arch: str, gpu_type) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    """The arch a saved state's trace compiles for -> ``(arch, None)`` or ``(None, refusal)``: its
    build's own, since a source that reads __CUDA_ARCH__ is another program for another arch. The
    GPU must load that arch, as a look run's frozen cubin must; ``arch`` is the one the request
    and its GPU resolved."""
    from ...occupancy import canon_arch
    from .gpu import arch_accepts, gpu_for_arch
    own = canon_arch((look.art or {}).get("arch"))
    if own is None:
        return None, _look_refused(look, "look_trace_unrecorded",
                                   "its frozen artifact names no arch it was built for",
                                   _LOOK_TRACE_INSTEAD)
    if canon_arch(arch) == own or arch_accepts(arch, own):
        return own, None
    alt = gpu_for_arch(own)
    return None, _look_refused(
        look, "look_trace_arch",
        f"it was built for {own}, which {gpu_type or 'the GPU'} ({arch}) cannot load, and a "
        f"trace compiled for {arch} would be another program wherever the source reads "
        "__CUDA_ARCH__",
        f"trace it on a GPU that runs {own}" + (f" (gpu_type {alt!r})" if alt else ""))


def _look_signature_refusal(cfg: _OpConfig, name: str, look, k: str, eff: dict,
                            res) -> Optional[Tuple[int, dict]]:
    """None when the saved state's kernel ``k`` (a source name or the mangled symbol the request
    picked) takes the working copy's arguments as they are,
    else the refusal: the look measures' rule for a launch that is the working copy's
    (look_measure.signature_refusal, as a look run, ktime and SASS trace apply it)."""
    from .. import look_measure
    from .entry import serve_entry_args
    g, b = eff["grid"], eff["block"]
    entry, symbol, args_spec, meta, _dims, err = serve_entry_args(
        cfg, name, _find_cubin(cfg, name), k, g[0] * g[1] * g[2] * b[0] * b[1] * b[2],
        eff.get("dims"), stage="trace")
    if err is not None:
        return err
    if (entry or {}).get("import"):
        return None
    # a trace returns no buffer, so no read-back budget applies (finalize_trace_inputs's call)
    args_spec, meta, err = resolve_args(args_spec, meta, eff.get("args"), returns_values=False)
    if err is not None:
        return err
    return look_measure.signature_refusal(look, cfg, name, entry, symbol, k, args_spec, meta,
                                          (getattr(res, "plan", None) or {}).get("expected"))


def _look_build(look) -> dict:
    """A saved state's build block (its defines, files read beside its source, split)."""
    return (look.desc or {}).get("build") or {}


def _look_blocks(look) -> Optional[int]:
    """How many __sass__ blocks a saved state's build compiled as marker loops, as its frozen
    artifact counts them (ref_stamp's count), or None when that count is unreadable."""
    from ..ref_stamp import _blocks
    return _blocks(look.art)


def _look_fields(look) -> dict:
    """What marks a trace as a saved state's, made from look: the CUDA trace compiles the state's
    frozen source, so it names the version, not a cubin it ran."""
    from ..look_measure import MEASURED_FROM
    return {"version_id": look.vid, "measured_version_id": look.vid,
            "measured_from": MEASURED_FROM}


def _look_refused(look, code: str, why: str, hint: str) -> Tuple[int, dict]:
    return refuse(409, "request", code, f"{look.vid} cannot be traced as its build compiled it: "
                                        f"{why}", hint=hint)


#: what the CUDA trace of a saved state asks instead of what it cannot put back
_LOOK_TRACE_INSTEAD = ("Work from here on it, which builds it again as the working copy, then "
                       "trace that")


def _sass_edit_refusal(look) -> Optional[Tuple[int, dict]]:
    """The refusal of a SASS edit's CUDA trace, or None. An edit (an inline SASS apply, a text
    edit, a reschedule) is snapshotted from its cubin (edit.py:_snapshot_cubin_variant) and
    changes no source, so a CUDA trace, which compiles and runs the source, would never see it;
    the working copy hides that trace while a patch is active too. The hint names the state it
    was made from, whose trace that would be."""
    from ..ref_stamp import _kind
    if not _kind(look.desc or {})[1]:
        return None
    parent = ((look.desc or {}).get("lineage") or {}).get("parent_id")
    hint = (f"open {parent}, the state it was made from, and trace that: a CUDA trace runs the "
            "source and never sees SASS edits" if isinstance(parent, str) and parent else
            "a CUDA trace runs the source and never sees SASS edits: open the source build it "
            "was made from and trace that")
    return _look_refused(look, "look_trace_sass_edit",
                         "it is a SASS edit, whose cubin no compile of its source makes", hint)


def _look_source(cfg: _OpConfig, name: str, look, artifact_dir: str,
                 owned: list) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    """A saved state's frozen single source, with the files its build read beside it, written
    into a copy of its own under the kernel's trace directory -> ``(its path, None)`` or
    ``(None, refusal)``. The copy is ``owned``, so it goes when the request ends. Only what the
    state's version records is put back: a version that cannot say how its build compiled, a text
    its build's pre-pass rewrote into other bytes than it recorded (_look_prepassed), a text the
    forced-unroll option rewrote, or a multi-file tree, refuses by name rather than tracing
    something else."""
    refusal = _sass_edit_refusal(look)
    if refusal is not None:
        return None, refusal
    art, build = look.art or {}, _look_build(look)
    if not build.get("memo_key"):
        return None, _look_refused(look, "look_trace_unrecorded",
                                   "its version keeps no record of how it was built (a build "
                                   "from before that record)", _LOOK_TRACE_INSTEAD)
    files = [f for f in (art.get("files") or []) if isinstance(f, dict)]
    main = files[0] if files else {"path": name + ".cu", "orig_source": art.get("orig_source")}
    rel = main.get("path")
    if build.get("include_dirs") is not None or not isinstance(rel, str) \
            or os.path.basename(rel) != rel or rel in ("", ".", ".."):
        return None, _look_refused(look, "look_trace_tree",
                                   "it is a multi-file tree build, and only a single source is "
                                   "put back from a saved state", _LOOK_TRACE_INSTEAD)
    beside = build.get("beside")
    if build.get("beside_unknown") or not isinstance(beside, dict):
        why = build.get("beside_unknown") or "its version does not list them"
        return None, _look_refused(look, "look_trace_unrecorded",
                                   f"which files its build read beside its source is unknown "
                                   f"({why})", _LOOK_TRACE_INSTEAD)
    # the main source, then each file its build read beside it, as the state's frozen files hold
    # them: a file read beside it must be the bytes the build read
    texts = {f.get("path"): f.get("orig_source") for f in files} or {rel: main.get("orig_source")}
    from ..tree_record import _inside
    out = {}
    for path, want in [(rel, None)] + sorted(beside.items()):
        text = texts.get(path)
        if want is None and not isinstance(text, str):
            return None, _look_refused(look, "look_trace_unrecorded",
                                       "its version keeps no source text", _LOOK_TRACE_INSTEAD)
        if want is not None and not (_inside(path) and isinstance(text, str)):
            # the frozen files hold no such path: a header found only through an -I subdirectory,
            # say, is read but never frozen
            return None, _look_refused(look, "look_trace_files_differ",
                                       f"{path}, which its build read beside its source, was never "
                                       "frozen with this state", _LOOK_TRACE_INSTEAD)
        if want is not None and hashlib.sha256(text.encode()).hexdigest() != want:
            return None, _look_refused(look, "look_trace_files_differ",
                                       f"{path}, which its build read beside its source, is frozen "
                                       "with other bytes than the build read", _LOOK_TRACE_INSTEAD)
        out[path] = text.encode()
    # a single-source build rewrites its main source only (recompile_prepare.py:_prepass), so a
    # file read beside it reached nvcc as it is
    out[rel], refusal = _look_prepassed(look, rel, out[rel])
    if refusal is not None:
        return None, refusal
    if (art.get("unroll1") or {}).get("enabled"):
        return None, _look_refused(look, "look_trace_unrolled",
                                   "it was built with the forced-unroll option, which rewrote its "
                                   "loops before it compiled", _LOOK_TRACE_INSTEAD)
    root = _safe_dir_chain(artifact_dir, ("trace",))
    if root is None:
        return None, codeless_refusal(200, "persist", "refusing trace workdir: 'trace' is a "
                                                      "symlink or not a directory")
    from .. import tree_record
    from rsi_core.io import atomic_write_bytes
    tree_record.prune_copies(root)
    copy = os.path.realpath(tempfile.mkdtemp(prefix="source_tree.", dir=root))
    owned.append(copy)
    for path, data in out.items():
        atomic_write_bytes(os.path.join(copy, path), data, fsync=False, mkdir=True)
    return os.path.join(copy, rel), None


def _look_reads_live_files(look, src_path: str, arch: str, nvcc_flags, defines
                           ) -> Optional[Tuple[int, dict]]:
    """None when the trace's compile of a saved state's copy reads nothing but that copy and the
    headers of the toolkit it compiles with and the system's, else the refusal. A file its build read from anywhere
    else (an -I or -isystem directory its flags name; include_guard refuses an absolute include at
    the build) was never frozen with the state, so a trace would compile that file as it is now
    under the state's id. The scan is the device pass's, which reads what the cubin's compile
    reads (buildmemo.device_closure)."""
    from ...clang_setup import validate_defines
    from ...trace_scan import nvcc_include_dirs
    from .. import buildmemo
    here = os.path.realpath(os.path.dirname(src_path))
    tokens, _bad = validate_defines(defines or None)
    closure, why = buildmemo.device_closure(
        src_path, arch=arch, nvcc_flags=list(nvcc_flags or []) + ["-D" + t for t in tokens or []],
        includes=[here])
    if closure is None:
        return _look_refused(look, "look_trace_unrecorded",
                             f"which files its compile reads is unknown, because {why}",
                             _LOOK_TRACE_INSTEAD)
    # Only headers that come with the compiler the trace runs are not frozen: the include directories
    # its nvcc passes itself, through a wrapper too, and the system's.
    # A prefix the environment names (CUDA_PATH, CUDA_HOME) or any other directory can hold any header,
    # so a file there is live (else a header under CUDA_PATH could change and the
    # trace compile it under the state's id). The closure's paths are real paths already.
    roots = set(nvcc_include_dirs()) | {os.path.realpath(r) for r in ("/usr/include", "/usr/lib/gcc")}
    live = sorted(p for p in closure if not (p.startswith(here + os.sep) or any(
        p == r or p.startswith(r + os.sep) for r in roots)))
    if not live:
        return None
    shown = ", ".join(os.path.basename(p) for p in live[:3]) + (
        f" and {len(live) - 3} more" if len(live) > 3 else "")
    return _look_refused(look, "look_trace_live_headers",
                         f"its build read {shown} from outside its source's directory, which "
                         "was never frozen with it, so a trace would compile that file as it is "
                         "now", _LOOK_TRACE_INSTEAD)


def _look_prepassed(look, rel: str,
                    data: bytes) -> Tuple[Optional[bytes], Optional[Tuple[int, dict]]]:
    """A saved state's main source as its build handed it to nvcc -> ``(its bytes, None)`` or
    ``(None, refusal)``. A KernelScope token sends a source through the build's pre-pass first (a
    __sass__ block becomes its marker loop, a __ref__ block its else branch, a __trace__ call
    nothing), so the pre-pass runs again on the frozen text (inline_sass_build.built_bytes), and
    its bytes must be the ones its build recorded compiling (the artifact's inline_sass.files
    marked_sha256): a rewriter that has changed since would trace another text. With no record,
    only a source with no token in code position traces, as it is."""
    rec = ((((look.art or {}).get("inline_sass") or {}).get("files") or {}).get(rel) or {})
    want = rec.get("marked_sha256") if isinstance(rec, dict) else None
    if not want:
        from ...inline_sass.rewrite import has_kscope_token
        if not has_kscope_token(data, file_label=rel):
            return data, None
        return None, _look_refused(look, "look_trace_unrecorded",
                                   f"{rel} holds CUDA Explorer blocks or calls, which its build's "
                                   "pre-pass rewrote before nvcc, and its artifact keeps no record "
                                   "of the bytes that made (inline_sass.files)",
                                   _LOOK_TRACE_INSTEAD)
    from .. import inline_sass_build
    built = inline_sass_build.built_bytes(data, rel)
    if hashlib.sha256(built).hexdigest() != want:
        return None, _look_refused(look, "look_trace_prepass_differs",
                                   f"the inline-SASS pre-pass run again on {rel} makes other bytes "
                                   "than its build compiled, so the rewriter has changed since",
                                   _LOOK_TRACE_INSTEAD)
    return built, None


def _look_block_hint(name: str, function: str) -> str:
    """Where a saved state's kernel that reaches a __sass__ block traces instead: a block trace
    builds its twins from the working copy's inline-SASS build, so it never traces a saved state."""
    return (f"a block trace works on the working copy: Work from here on it, then trace "
            f"{{name: {name!r}, function: {function!r}, scope: \"block\"}}, which traces each "
            "block's inputs and outputs against its 'else'; a kernel of this state that reaches "
            "no block traces from here")


def block_kernel_trace_hint(name: str, function: str) -> str:
    """Where a kernel that reaches a __sass__ block traces instead (artifacts and project targets)."""
    return (f"trace {{name: {name!r}, function: {function!r}, scope: \"block\"}} traces every CUDA "
            "operation and each block's inputs and outputs against its 'else'; run {compare: true, ref: "
            "\"stated\"} compares it beside the plain-CUDA reference its else bodies state, built on demand")


def trace_split_flags(artifact: dict) -> Tuple[bool, bool]:
    """(split_builtin_reads, split_inline_helpers) a parts trace replays from its artifact.

    Without them the trace never identity-joins and reads as permanently stale.
    Legacy artifacts predate both flags: builtin reads are inferred from the
    retired `kind` field, and helpers were split (None infers True)."""
    split_builtins_flag = artifact.get("split_builtin_reads")
    if split_builtins_flag is None:
        from ...splitter import _BUILTIN_VAR_READ
        split_builtins_flag = any(
            (p or {}).get("kind") == "read"
            and _BUILTIN_VAR_READ.match(((p or {}).get("text") or "").strip())
            for p in artifact.get("parts") or [])
    helpers_flag = artifact.get("split_inline_helpers")
    if helpers_flag is None:
        helpers_flag = True
    return bool(split_builtins_flag), bool(helpers_flag)


def trace_split_replay(artifact: dict, rel: str, path: str):
    """Replay of the recorded salvage for a parts trace of `path` -> (keys, note, refusal).

    No record: the plain split, with a note when verify kept anything whole. A
    record of another version, or malformed: refused. The file on disk is not the
    bytes the record's offsets index: no replay, and the note says why. A verbatim
    artifact (verify "off", look_measure.is_verbatim, one from before its ``verbatim`` field
    included) has no split to replay: its record lists every statement, and a statement kept
    whole records no value of a declaration or a call, so the trace instruments the plain
    split, whose values join the artifact's statements by source range
    (match.statement_join), and replays the record only when that split does not compile
    (:func:`verbatim_whole_retry`)."""
    from .. import look_measure
    if look_measure.is_verbatim(artifact):
        return None, None, None
    return recorded_split(artifact, rel, path)


def recorded_split(artifact: dict, rel: str, path: str):
    """The statements the artifact's ``split_reverted`` record keeps whole in ``rel``, as runner
    keys -> (keys, note, refusal); :func:`trace_split_replay` says each case."""
    from ...splitter import SPLIT_REVERTED_VERSION
    rec = artifact.get("split_reverted")
    if rec is None:
        try:
            skipped = int(artifact.get("stmts_skipped") or 0)
        except (TypeError, ValueError):
            skipped = 0
        if skipped <= 0:
            return None, None, None
        return None, (
            "this artifact predates the recorded salvage (split_reverted): its verified split kept "
            f"up to {skipped} statement(s) whole, and the trace instruments the plain split, so it "
            "may show as stale; rebuild the artifact, then trace again"), None

    def bad(why):
        return None, None, refuse(200, "snapshot", "split_reverted_unreadable",
                                  f"the artifact's split_reverted record {why}; refusing to guess "
                                  "which statements its verified split kept whole",
                                  hint="rebuild the artifact with this CUDA Explorer")

    if not isinstance(rec, dict) or type(rec.get("version")) is not int \
            or rec["version"] != SPLIT_REVERTED_VERSION:
        got = rec.get("version") if isinstance(rec, dict) else type(rec).__name__
        return bad(f"is version {got!r}, and this reader knows only "
                   f"version {SPLIT_REVERTED_VERSION}")
    stmts = rec.get("statements")
    shas = rec.get("files")
    if not isinstance(stmts, list):
        return bad("has no statements list")
    if not (isinstance(shas, dict) and all(
            isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
            for v in shas.values())):
        return bad("has no files map of sha256 digests")
    keys = []
    for s in stmts:
        if not (isinstance(s, dict) and isinstance(s.get("file"), str)
                and s["file"] in shas
                and all(type(s.get(k)) is int and s[k] >= 0
                        for k in ("start", "end", "occ"))):
            return bad(f"holds a malformed statement {s!r}")
        if s["file"] == rel:
            keys.append((s["start"], s["end"], s["occ"]))
    if not keys:
        return None, None, None
    try:
        with open(path, "rb") as fh:
            now = hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        now = None
    if now != shas[rel]:
        return None, (
            f"{rel}: the artifact's verified split kept {len(keys)} statement(s) whole, but the "
            "file traced is not the text the artifact was built from, so the trace instruments the "
            "plain split and may show as stale"), None
    return keys, None, None


#: what a verbatim build's trace says when the plain split of its source does not compile
VERBATIM_WHOLE_NOTE = (
    "the plain split of this source does not compile ({why}), so this trace kept every statement "
    "whole, as this verbatim build (verify \"off\") does: the values inside a statement are not "
    "recorded, and a declaration or a call records none")


def split_does_not_compile(t) -> bool:
    """Is ``t`` the runner's refusal of an instrumented copy that nvcc rejects?"""
    from ... import mcp_trace
    return (isinstance(t, dict) and t.get("error") == "compile"
            and str(t.get("reason") or "").startswith(mcp_trace.INSTRUMENTED_DOES_NOT_COMPILE))


def verbatim_whole_retry(t, traced, artifact: dict, rel: str, path: str):
    """``t``, the runner's trace of ``artifact``'s file ``rel`` (on disk at ``path``) -> (the
    trace, its note or None). When the build is verbatim and the runner refused because the plain
    split of the source does not compile, ``traced(keys)`` traces it again with every statement
    whole, as its record lists them and as the build itself keeps them. Otherwise, or without a
    record to replay, ``t`` stands, so a refusal says what failed."""
    from .. import look_measure
    if not (look_measure.is_verbatim(artifact) and split_does_not_compile(t)):
        return t, None
    keys, _note, refusal = recorded_split(artifact, rel, path)
    if not keys or refusal is not None:
        return t, None
    from ...nvtools import compile_error_summary
    why = compile_error_summary(t.get("stderr") or "")
    return traced(keys), VERBATIM_WHOLE_NOTE.format(why=why)


def with_split_replay(t: dict, note: Optional[str], *, verbatim: bool = False) -> None:
    """A done parts trace says how its split was chosen: ``note`` (trace_split_replay's), and
    ``verbatim``, true or false, the build mode of its artifact. A trace joins only a build of
    its mode (match.mode_switch): a verbatim build's statements by statement
    (match.statement_join), a line-split build's parts part by part. A trace that says neither
    is from before traces said their mode."""
    if not isinstance(t, dict) or "error" in t:
        return
    if note:
        t["split_replay"] = dict(t.get("split_replay") or {}, note=note)
    t["verbatim"] = bool(verbatim)


def persist_trace(cfg: _OpConfig, name: str, k: str, t: dict, arch: str,
                   grid, block, version: dict, runner_used: str, *, look=None,
                   plan_mismatch=None) -> dict:
    """Content-address and persist one trace and its tindex row -> the response entry.

    A trace belongs to an immutable artifact generation plus launch: keyed by the
    symbol alone, tracing edited source overwrote the earlier trace. ``look``: the saved
    state a trace from look traced, whose frozen artifact it describes and whose row says so.
    ``plan_mismatch``: this kernel's ``launch_plan_mismatch``, kept in the row so a re-read says it
    again."""
    from ... import json_indent, trace as trace_mod
    # The instrument build compiled the transformed text, but the trace must describe
    # the user's: swap only when re-deriving the transform reproduces it exactly, so
    # a failed swap is a rejected join, never a silent wrong bind. A saved state was built
    # without the transform (_look_source refuses one built with it).
    try:
        if look is not None:
            raise LookupError("a saved state's text is its own")
        _art = versions.read_artifact(cfg.data_dir, name)
        _u1 = _art.get("unroll1") or {}
        # a build that read the source's kernelscope: comments had no mode: they re-derive it
        _from_source = bool(_u1.get("enabled") and _u1.get("source") and not _u1.get("mode"))
        _mode = _u1.get("mode") or ("none_all" if _u1.get("enabled") and not _from_source
                                    else None)
        if ((_mode or _from_source) and isinstance(_art.get("orig_source"), str)
                and isinstance(t.get("source"), str)
                and t["source"] != _art["orig_source"]):
            from ..buildmemo import recorded_build
            from ..unroll_view import apply_unroll1
            # the build's own defines, which choose the branch its parse (and its comments) saw
            _t_text, _ = apply_unroll1(_art["orig_source"], name, arch, _mode,
                                       defines=recorded_build(cfg.data_dir, name).get("defines"))
            if _t_text == t["source"]:
                t["source"] = _art["orig_source"]
                t["unroll1"] = True
    except Exception:
        pass  # degrade to the staleness gates, never break a done trace
    source_text = t.get("source") if isinstance(t.get("source"), str) else ""
    source_sha16 = hashlib.sha256(source_text.encode()).hexdigest()[:16]
    version_id = version["id"]
    artifact_sha256 = version["hashes"]["artifact_sha256"]
    t["version_id"] = version_id
    t["artifact_sha256"] = artifact_sha256
    # One serialization: the bytes written are the bytes hashed (millions of records
    # take seconds to serialize).
    body = json.dumps(
        json_indent.json_sanitize(t), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()
    trace_content_sha = hashlib.sha256(body).hexdigest()
    trace_id = "tr_" + hashlib.sha256(json.dumps({
        "artifact": f"{name}.json", "version": version_id,
        "artifact_sha256": artifact_sha256,
        "kernel": k, "source_sha16": source_sha16,
        "arch": arch, "grid": list(grid), "block": list(block),
        "captured": t.get("captured"), "total": t.get("total"),
        "trace_sha256": trace_content_sha,
        # only when set, so every plain trace keeps the id it had
        **({"cooperative": True} if t.get("cooperative") else {}),
        **({"cluster": t["cluster"]} if t.get("cluster") else {}),
    }, sort_keys=True).encode()).hexdigest()[:20]
    from ... import trace_view
    _hang = trace_view.hang_summary(t)
    fname = f"{_sanitize_name(name)}__{_sanitize_name(k)}.{trace_id[3:13]}.trace.json"
    catalog_entry = {
        "id": trace_id, "artifact": name,
        "artifact_file": f"{name}.json", "version_id": version_id,
        "artifact_sha256": artifact_sha256,
        "kernel": k, "file": fname, "records": t.get("captured"),
        "subexprs": len(t.get("subexprs", [])),
        "source_sha16": source_sha16, "arch": arch,
        "trace_sha256": trace_content_sha,
        "grid": list(grid), "block": list(block),
        **trace_mod.capture_flags(t),
        **({"hang_verdict": _hang["verdict"]} if _hang else {}),
        "created_at": utc_stamp(),
        "cubin_arch": t.get("cubin_arch"),
        "gpu": (t.get("execution") or {}).get("gpu"),
        **({"warp": t["warp"]} if t.get("warp") else {}),
        **({"warps": t["warps"]} if t.get("warps") else {}),
        **({"cooperative": True} if t.get("cooperative") else {}),
        **({"cluster": t["cluster"]} if t.get("cluster") else {}),
        # traced on a verbatim build (verify "off"): its values join that build's statements only
        **({"verbatim": True} if t.get("verbatim") else {}),
        **(_look_fields(look) if look is not None else {}),
        **({"launch_plan_mismatch": plan_mismatch} if plan_mismatch else {}),
    }
    if t.get("source_file"):
        catalog_entry["source_file"] = t["source_file"]
    if t.get("symbol"):
        catalog_entry["symbol"] = t["symbol"]
    if isinstance(t.get("block_trace"), dict):
        # A block trace's "sass" side is a patched build; the viewer's active-patch gate reads it.
        catalog_entry["block_trace"] = dict(t["block_trace"])
    from ... import captures
    # the same trace again (its id is its content) takes the older one's place, as its row did;
    # the row names the trace's file inside its item
    doc = captures.publish(cfg.data_dir, captures.CAPTURE, trace_id, captures.TRACE,
                           {fname: body}, row=catalog_entry, row_files={"file": fname},
                           kernel=name, replace=True)
    del body
    fname = doc["meta"]["row"]["file"]
    with contextlib.suppress(OSError, items.ItemError):    # retention never fails the trace
        captures.cap(cfg.data_dir, captures.CAPTURE, captures.TRACE, ("artifact", "kernel"),
                     kernel=name)
    entry = {"kernel": k, "file": fname,
             "id": trace_id, "artifact": name,
             "artifact_file": f"{name}.json",
             "version_id": version_id, "source_sha16": source_sha16,
             "artifact_sha256": artifact_sha256,
             "records": t.get("captured"),
             # every firing counted; `records` is what was kept
             "total": t.get("total"),
             "threads": len({r["tid"] for r in t.get("records", [])}),
             **trace_mod.capture_flags(t),
             **({"hang": _hang} if _hang else {}),
             **({"nan_inf": _bad} if (_bad := trace_view.nan_inf(t)) else {}),
             **({"calls_not_recorded": _calls} if (_calls := trace_view.unrecorded_calls(t)) else {}),
             **({"warp": t["warp"]} if t.get("warp") else {}),
             **({"warps": t["warps"]} if t.get("warps") else {}),
             **({"cooperative": True} if t.get("cooperative") else {}),
             **({"cluster": t["cluster"]} if t.get("cluster") else {}),
             **({"verbatim": True} if t.get("verbatim") else {}),
             **({"source_file": t["source_file"]}
                if t.get("source_file") else {}),
             **({"symbol": t["symbol"]} if t.get("symbol") else {}),
             "runner": runner_used,
             **(_look_fields(look) if look is not None else {}),
             # always present (null when the worker echoed nothing), as /api/sassrun's `stdout`
             "stdout": t.get("stdout")}
    if t.get("execution") is not None:
        entry["execution"] = t["execution"]
    if isinstance(t.get("split_replay"), dict):
        entry["split_replay"] = t["split_replay"]
    return entry


def _trace_pack_groups(eff: dict) -> dict:
    """Param index -> pack group per packed trace buffer; read early for mcp_trace's cap check."""
    out: dict = {}
    pack, packs = eff.get("pack"), eff.get("packs") or {}
    for k, v in (pack.items() if isinstance(pack, dict) else ()):
        g = v.get("group") if isinstance(v, dict) else None
        if isinstance(g, str) and g and isinstance(packs.get(g), dict) and packs[g].get("bytes"):
            try:
                out[int(k)] = g
            except (TypeError, ValueError):
                continue
    args = eff.get("args")
    for k, v in (args.items() if isinstance(args, dict) else ()):
        pk = v.get("pack") if isinstance(v, dict) else None
        if isinstance(pk, dict) and isinstance(pk.get("group"), str) and pk["group"]:
            try:
                out[int(k)] = pk["group"]
            except (TypeError, ValueError):
                continue
    return out


def finalize_trace_inputs(cfg, spec, meta, *, args, inp, place, gpu_type,
                           pack=None, packs=None, notes=None, tmaps=None,
                           inp_layers=None, bound=None, in_place=False):
    """Resolve a capture's buffers as a run: tensor maps, args, inputs, packs, placement, sm_side.

    ``in_place`` (inputs.apply_sm_side's) is for a trace whose result is checked
    (verify_trace_execution): the serve's traces. A block trace's two sides each measure their
    own chip's map, and its diff refuses when they read different bytes (blocktrace._unlike_inputs).
    The CLI's plan-file path has no check and no map, so it keeps the default.
    """
    err = None
    if bound is not None:
        renamed, _why = plan_signature_check(meta, tmaps or {})
        if renamed:
            bound["renamed"] = renamed
    if tmaps or any(a.get("kind") == "tensor_map" for a in spec):
        spec, meta, _unbound, err = bind_plan_tensor_maps(spec, meta, tmaps or {}, verb="trace")
        if err is not None:
            return None, None, err
    step, err = launch_arguments(cfg, spec, meta, verb="trace", args=args, inp=inp,
                                 plan={"pack": pack, "packs": packs, "place": place},
                                 layers=inp_layers, notes=notes)
    if err is not None:
        return None, None, err
    if bound is not None:
        bound["meta"] = step.meta
    err, uuid = apply_sm_side(cfg, step.spec, step.meta, step.inputs, gpu_type,
                              in_place=in_place)
    if err is None and uuid:
        # Each block-trace side resolves on its own: the UUID stays with its inputs.
        for row in step.inputs:
            if row.get("pattern") in _SM_MAP_FILLS:
                row["sm_side_uuid"] = uuid
    return step.spec, step.inputs, err


def plan_trace_kwargs(pl, *, gpu_type: Optional[str]) -> dict:
    """trace / explain with ``--plan-file``: ``run_trace_mcp`` keywords that launch the plan's
    buffers. ``pl`` is the plan reader's ``plan_file.PlanLaunch``; its buffers resolve through
    :func:`finalize_trace_inputs`, as the serve's trace op resolves them."""
    from ...launch.refusal import refusal_text
    w = pl.wire
    eff = {"args": w.get("args"), "input": w.get("input"),
           "pack": w.get("pack"), "packs": w.get("packs"),
           "place": w.get("place"),
           "tmaps": {k: w[k] for k in ("tensor_maps", "buffers")
                     if w.get(k)}}
    notes = pl.notes

    def _finalize(spec, meta):
        s2, resolved, ferr = finalize_trace_inputs(
            pl.cfg, spec, meta, args=eff["args"], inp=eff["input"],
            place=eff["place"], gpu_type=gpu_type, pack=eff["pack"],
            packs=eff["packs"], notes=notes, tmaps=eff["tmaps"])
        if ferr is not None:
            return None, None, refusal_text(ferr)
        return s2, resolved, None

    kw = {"dims": w.get("dims"), "smem": int(w.get("shmem") or 0),
          "pack_groups": _trace_pack_groups(eff)}
    kw.update({key: w[key] for key in ("gpu_count", "multi_gpu", "launch_attrs", "cluster") if key in w})
    if any(eff[k] for k in ("args", "input", "place", "pack", "tmaps")):
        kw["finalize_args"] = _finalize
    if w.get("cooperative"):
        kw["cooperative"] = True
    return kw

def verify_trace_execution(cfg, result, inputs, expects, gpu_type):
    """Why the trace's launch (``result``, its seed ``expects``) did not read its own chip's
    sm_side map, as run holds a launch (smside_ops.checked_maps), else None. A map measured in
    place is cached under its chip; mcp_trace records its digest as the capture's input."""
    from .. import smside_ops
    uuids = [row.get("sm_side_uuid") for row in inputs or []
             if row.get("pattern") in _SM_MAP_FILLS]
    if not uuids:
        return None
    if not all(uuids):
        return "the trace's sm_side input has no measured GPU identity"
    err, _note = smside_ops.checked_maps(getattr(cfg, "data_dir", None), gpu_type, uuids[0],
                                         [(result, expects)], None)
    return None if err is None else err[1]["error"]
