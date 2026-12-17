"""ktime stage 1: point discovery (docs/KTIME_PLAN.md D2).

Reads one function's SASS rows and answers "where is a clock capture worth a register?",
producing ``FunctionFacts`` (rows, the CFG of record, loops, scoreboard edges) and ranked
``Point``s. Rows come from the inline-SASS matcher's decode so both see identical rows.

Yield convention: ``ctrl`` carries sassflow's decoded ``y`` (1 = the warp yields); the raw
bit is active-low, and ``his`` carries the raw words. Never let the two meet uninverted.
A missing sass-isa checkout raises KtimeUnavailable, not a refusal about the kernel.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..sasstext import own_ret_base
from .blockers import (  # noqa: F401 (re-exported: callers and tests reach them here)
    JUMP_TABLE_ADVICE, IndirectTargets, _blocker_record, _brx_overlay, call_bakes,
    _check_cfg, _cfg_row_blockers, cubin_syscall_offsets, _liveness_blockers,
    _open_transfer_rows, _proof_rows, _return_proof, _syscall_rows, attach_where,
    call_hint, callee_name, callee_words, cubin_indirect_targets, outside_callee,
    _CALL_FORM, raise_collected, structural_blockers)
from .facts import (  # noqa: F401 (re-exported)
    _BAR_ROOTS, _CALL_ROOTS, _EXIT_ROOTS, _HEX_TGT_RE, _WGMMA_SYNC_ROOTS, FunctionFacts,
    KtimeUnavailable, PointPlan, _call_target, cfg_module, _cfg_with_calls, _divergent_rows,
    _loop_facts, _pred_of, _reachable_blocks, _reaching_blocks, _split_row, loop_bodies,
    loop_body_blocks, loop_exit_rows, loop_rows, stall_modules)
from .model import (  # noqa: F401 (SHAPE_* re-exported)
    KTIME_ARCHES, LATENCY_DEFAULT, SHAPE_BRACKET, SHAPE_SINGLE, KtimeError, row_ref)
from .points import (  # noqa: F401 (re-exported)
    _CF_BRANCH_ROOTS, _FALL_KINDS, SPAN_LEAVING_ROOTS, MbarSite, _branch_pred,
    _dominates_exits, _falls_straight_into, _host_kind, _mark_record, mbar_spans,
    _nothing_falls_into, _place_marks, _pred_dests, _producer_opcode, _rank,
    _remote_spin, _retry_try_row, span_edge_why, _span_points, _span_why,
    _stamp_before_is_dead, _trywait_operands, _trywait_preds, assign_producer_stamps,
    _SLOW_BONUS, branch_pred_or_guard, _branch_target_row, _span_name, discover_points,
    kept_out_by, keeping_out, mark_stamp_side)

__all__ = [
    "KtimeUnavailable", "FunctionFacts", "PointPlan", "stall_modules",
    "IndirectTargets", "cubin_indirect_targets",
    "function_rows", "function_facts", "discover_points", "plan_function",
    "loop_exit_rows", "assign_producer_stamps",
]


def function_rows(cubin, function: Optional[str] = None):
    """Decode ``cubin`` and return one function's ``matcher.FunctionRows``; refuses by name
    when it is absent (``function`` None only for a single-function cubin)."""
    from ..inline_sass import matcher
    # one function's rows: a TransformerEngine library cubin holds ~1900, 84 MB of code
    fns, _data = matcher.decode_functions(cubin, only=function)
    if function is None:
        if len(fns) != 1:
            raise KtimeError(
                "ktime_cfg_unresolved",
                f"the cubin holds {len(fns)} functions ({sorted(fns)}) and "
                "no function was named. Fix: pass function=<name>",
                detail={"functions": sorted(fns)})
        function = next(iter(fns))
    if function not in fns:
        from .. import nvtools
        present = sorted(nvtools.text_sections(_data))
        raise KtimeError(
            "ktime_cfg_unresolved",
            f"function {function!r} is not in the cubin "
            f"(present: {present}). Fix: name one of those, or "
            "rebuild the cubin",
            detail={"function": function, "present": present})
    return fns[function]


def _check_arch(arch: Optional[str], warnings: List[str]) -> None:
    if arch is None:
        # Fail closed: every capture-primitive fact is arch-measured.
        raise KtimeError(
            "ktime_arch",
            f"arch not given. Pass arch=<{'|'.join(KTIME_ARCHES)}>; ktime "
            "refuses to plan against an unknown architecture",
            detail={"arch": None, "supported": list(KTIME_ARCHES)})
    if arch not in KTIME_ARCHES:
        raise KtimeError(
            "ktime_arch",
            f"ktime builds for the fleet's arches only; arch {arch!r} is not "
            f"one of {list(KTIME_ARCHES)}. Fix: build the cubin for one of them",
            detail={"arch": arch, "supported": list(KTIME_ARCHES)})


def function_facts(rows, *, arch: Optional[str] = None,
                   check_calls: bool = True,
                   syscall_offsets: Optional[Sequence[int]] = None,
                   branch_targets: Optional[IndirectTargets] = None,
                   where_cubin=None,
                   blockers_out: Optional[List[dict]] = None,
                   call_regions=None, restore_calls: bool = False) -> FunctionFacts:
    """Decode one function into the facts every ktime stage reads, running the D13
    refusals that need only rows and CFG.

    ``check_calls=False`` skips call_bakes for an edited read-back whose inserted CALLs
    the edit lane verified. ``syscall_offsets`` (EIATTR_SYSCALL_OFFSETS) let ptxas-form
    system calls through; None refuses every CALL.ABS. ``branch_targets`` prove jump
    tables; None refuses an indirect branch. ``where_cubin`` adds source lines to blockers.
    ``blockers_out`` collects the structural blockers instead of raising (check.py only:
    never on a path that plans or builds). ``restore_calls``: the caller's build writes a
    CALL's return address back after it where a kernel row may read it
    (``FunctionFacts.call_restores``, ``Emitter._write_returns_back``); ktime's pristine
    facts ask for it, and without it such a CALL refuses.
    """
    from ..sassflow import _sb_deps, decode_ctrl

    warnings: List[str] = []
    _check_arch(arch, warnings)

    n = len(rows.texts)
    if n == 0:
        raise KtimeError(
            "ktime_cfg_unresolved",
            f"function {rows.name!r} decoded to zero rows. Fix: check the "
            "cubin holds the function's .text section",
            detail={"function": rows.name})

    ctrl_opt = [decode_ctrl(ic) for ic in rows.ics]
    missing = [i for i, c in enumerate(ctrl_opt) if c is None]
    if missing:
        raise KtimeUnavailable(
            f"function {rows.name!r}: {len(missing)} row(s) decoded with no "
            f"128-bit encoding (first {row_ref(missing[0])}); ktime reads wait "
            "masks from the control word, so it cannot plan. Fix: decode "
            "with nvtools.disasm(..., encodings=True) against an nvdisasm "
            "that prints -hex (NVDISASM / CUDA_BIN pick the binary)")
    ctrl: List[List[int]] = [c for c in ctrl_opt if c is not None]

    texts = rows.regflow_texts()  # labels -> 0x addresses
    flow = own_ret_base(texts, rows.addrs, rows.name)  # as the BSYNC pairing reads a RET's base
    cfgm = cfg_module()
    from ..inline_sass import regflow_edge as _rfe
    try:
        # Load this arch's R/W tiers first (D175): without the load the answer was whatever
        # tier the process held (none in a fresh CLI, another arch's in a long-lived serve).
        with _rfe.TIER_LOCK:
            _rfe.load_rw_tiers(arch)
            metas = cfgm.metas_for(texts)
    except RuntimeError as e:
        # sass_rw fails closed on a ruleless opcode, the property regplan refuses as opaque.
        if type(e).__name__ != "GuessedRWError":
            raise
        opcodes = list(getattr(e, "opcodes", []) or [])
        parse = _rfe.stall_mods()["sass_rw"].parse_inst
        bad = [i for i, t in enumerate(texts) if parse(t)[1] in opcodes]
        raise KtimeError(
            "ktime_liveness_poisoned",
            f"{rows.name}: ktime's register model (sass-isa's sass_rw) does "
            f"not know which registers these opcodes read and write "
            f"({', '.join(opcodes) or '?'}"
            + (f"; first {row_ref(bad[0])}: {texts[bad[0]].strip()!r}"
               if bad else "")
            + "), so neither ktime nor the scheduler of record can prove "
            "the instrumented kernel safe, and it refuses. Fix: time a "
            "kernel without these instructions, or report the opcodes "
            "(sass-isa adds the rule in tools/stall)",
            detail={"function": rows.name, "reason": "opaque",
                    "opcodes": opcodes, "rows": bad[:16]}) from e
    roots = [m[3] for m in metas]

    cfg = cfgm.build_cfg(flow, rows.addrs, metas)
    # A proven jump table splits blocks at its case heads before any map is read off the CFG.
    brx_targets: Dict[int, Tuple[int, ...]] = {}
    brx_why: Optional[str] = None
    if cfg.stats.get("term_indirect"):
        cfg, brx_targets, brx_why = _brx_overlay(
            rows.name, flow, rows.addrs, rows.ics, arch, cfg, branch_targets,
            metas=metas)
    syscall_error: Optional[KtimeError] = None
    try:
        syscalls = _syscall_rows(rows.name, texts, rows.addrs, cfg, metas,
                                 syscall_offsets)
    except KtimeError as e:
        syscall_error, syscalls = e, {}
    # Every structural refusal at once; the first, in the order the checks always ran,
    # keeps its code and words.
    call_restores: Dict[int, tuple] = {}
    primary, blockers, local_calls = structural_blockers(
        rows.name, texts, roots, rows.addrs, metas, cfg,
        brx_targets=brx_targets, brx_why=brx_why, syscalls=syscalls,
        syscall_error=syscall_error, labels=getattr(rows, "labels", None),
        lines=getattr(rows, "lines", None), check_calls=check_calls,
        restores=call_restores if restore_calls else None)
    if primary is not None:
        attach_where(blockers, where_cubin, rows.name)
        if blockers_out is None:
            raise_collected(rows.name, primary, blockers)
        blockers_out.extend(
            {k: v for k, v in r.items() if k != "_error"} for r in blockers)
    # The planner's own view adds call edges; ``cfg`` stays the CFG regflow's liveness uses.
    cfg_calls = _cfg_with_calls(cfgm, cfg, texts, roots, rows.addrs,
                                warnings, syscalls=syscalls, regions=call_regions)
    has_calls = cfg_calls is not cfg
    if cfg.stats.get("bssy_unresolved"):
        # A dropped resume edge only adds sentinel inits here; regflow's liveness refuses
        # such a function before a free register is read off the missing edge.
        warnings.append(
            f"{cfg.stats['bssy_unresolved']} BSSY/BSYNC pairing(s) did not "
            "resolve; their resume edges are dropped, so some points get a "
            "sentinel init they may not need")

    idoms = cfgm.dominators(cfg_calls)
    ipdoms = cfgm.postdominators(cfg_calls)

    exit_rows = tuple(i for i, r in enumerate(roots) if r in _EXIT_ROOTS)
    if not exit_rows:
        raise KtimeError(
            "ktime_cfg_unresolved",
            f"function {rows.name!r} has no EXIT row; ktime stores its "
            "clocks in an exit epilogue, so it has nowhere to write. Fix: "
            "time a kernel that returns",
            detail={"function": rows.name})
    exit_reachers = {x: _reaching_blocks(cfg_calls, cfg_calls.block_of[x])
                     for x in exit_rows}

    reach_b = _reachable_blocks(cfg_calls, cfg_calls.block_of[0])
    reachable_rows = frozenset(
        i for i in range(n) if cfg_calls.block_of[i] in reach_b)

    bodies = loop_bodies(cfgm, cfg, cfg_calls if has_calls else None)
    header_row, depth = _loop_facts(cfg, n, bodies)
    addr_to_row = {a: i for i, a in enumerate(rows.addrs)}
    diverg = _divergent_rows(texts, roots, addr_to_row)

    sb_edges, sb_anom = _sb_deps(ctrl)
    if sb_anom:
        warnings.append(
            f"{len(sb_anom)} control word(s) name the RESERVED barrier "
            f"index 6; their edges are dropped: {sb_anom[:4]}")

    ics = [int(ic) for ic in rows.ics]
    return FunctionFacts(
        function=rows.name, arch=arch, texts=texts,
        raw_texts=list(rows.texts), addrs=list(rows.addrs),
        lines=list(rows.lines), ctrl=ctrl, ics=ics,
        his=[ic >> 64 for ic in ics], roots=roots, metas=metas,
        regcount=rows.regcount, cfg=cfg,
        cfg_calls=(cfg_calls if has_calls else None),
        idoms=idoms, ipdoms=ipdoms,
        exit_rows=exit_rows, exit_reachers=exit_reachers,
        reachable_rows=reachable_rows, loop_header_row=header_row,
        loop_depth=depth, divergent_rows=diverg, sb_edges=sb_edges,
        sb_anomalies=sb_anom, warnings=warnings, loop_bodies=bodies,
        syscalls=dict(syscalls),
        labels={str(k): int(v) for k, v in
                (getattr(rows, "labels", None) or {}).items()},
        brx_targets=brx_targets,
        brx_record=branch_targets if brx_targets else None,
        call_restores=call_restores,
        local_calls=local_calls if check_calls and primary is None else None)


def pristine_facts(cubin, function: Optional[str] = None, *,
                   arch: Optional[str] = None, call_regions=None) -> FunctionFacts:
    """Decode ``cubin`` and build one function's facts, whatever the request. ``call_regions``:
    facts._cfg_with_calls's ``regions`` (D20's stage 2)."""
    rows = function_rows(cubin, function)
    return function_facts(rows, arch=arch, where_cubin=cubin, call_regions=call_regions,
                          restore_calls=True,
                          syscall_offsets=cubin_syscall_offsets(cubin,
                                                                 rows.name),
                          branch_targets=cubin_indirect_targets(cubin,
                                                                rows.name))


def plan_function(cubin, function: Optional[str] = None, *,
                  arch: Optional[str] = None,
                  attribute_producers: bool = True,
                  selection=None,
                  latency: str = LATENCY_DEFAULT,
                  not_timed=None,
                  stamp_rule=None,
                  cubin_bytes: Optional[bytes] = None,
                  timed_rows: Optional[tuple] = None,
                  producer_block: bool = False, stamp_dropped=None) -> PointPlan:
    """Decode ``cubin``, build the facts (cached when ``cubin_bytes`` is given) and discover
    the points (``stamp_rule``, ``producer_block``, ``stamp_dropped``: discover_points').
    ``timed_rows`` (D20 stage 2): ``(lo, hi)``, the block range's copy from its entry NOP on.
    The facts are then built with each body's RETs returning into that body only
    (``call_regions``, uncached), keep the copy's EXITs alone (blocks.timed_view), and the
    points keep to the rows (discover_points ``window``); a ring plan's ``stamp_rule`` holds
    there too, since a block range may ask for loops 'ring'."""
    if timed_rows is not None:
        from .blocks import call_regions, timed_view
        lo, hi = int(timed_rows[0]), int(timed_rows[1])
        facts = timed_view(pristine_facts(cubin, function, arch=arch,
                                          call_regions=call_regions(timed_rows)), lo, hi)
        return discover_points(facts, attribute_producers=attribute_producers,
                               selection=selection, latency=latency, not_timed=not_timed,
                               stamp_rule=stamp_rule, window=(lo, hi),
                               producer_block=producer_block, stamp_dropped=stamp_dropped)
    if cubin_bytes is None:
        facts = pristine_facts(cubin, function, arch=arch)
    else:
        facts = cached_pristine_facts(cubin, function, arch=arch,
                                      cubin_bytes=cubin_bytes)
    return discover_points(facts, attribute_producers=attribute_producers,
                           selection=selection, latency=latency,
                           not_timed=not_timed, stamp_rule=stamp_rule,
                           producer_block=producer_block, stamp_dropped=stamp_dropped)


def cached_pristine_facts(cubin, function: Optional[str] = None, *,
                          arch: Optional[str] = None,
                          cubin_bytes: bytes) -> FunctionFacts:
    """pristine_facts through the pristine-function cache, so a check's decode is the plan's
    cache hit (a cold check decoded the Llama megakernel twice and timed out). A
    refusal raises and is never kept."""
    from . import pristine_cache

    def compute():
        got = pristine_facts(cubin, function, arch=arch)
        # Fill the facts' once-per-function caches before the record is kept.
        from . import driver
        driver.named_ports(got)
        driver.reuse_successors(got)
        return got

    def kept(got):
        # A port map the schema could not give is this plan's, never the record's.
        if got.reuse_ports is not None and got.reuse_ports[1]:
            import dataclasses
            return dataclasses.replace(got, reuse_ports=None)
        return got
    return pristine_cache.cached(cubin_bytes, function, arch, "facts",
                                 compute, snapshot=kept)
