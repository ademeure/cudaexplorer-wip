"""A hang capture end to end: build the shards, dispatch with live reads, document what came back."""
from __future__ import annotations

import os
import struct
import time
from typing import List, Optional, Tuple

from ... import operation_budget as budget_clock
from .. import maxnreg as maxnreg_mod
from .. import regcount as regcount_mod
from ..model import FILE_HEADER, KtimeError, KtimePlan, WarpFilter
from .kit import (ENTRY_SLOT, FLAG_ENTERED, GT_SLOT, HangLayout, LAUNCHED_WORD, RULES,
                  WAIT_KINDS, _root, choose_kit, emit_exits, emit_points, entry_rows,
                  plan_layout, raise_note, record_words, section_spans, section_untimed,
                  slot_width, warps_per_cta)
from .analysis import _fault_states, _rel, analyze, decode, headline, section_texts, untimed_texts


#: three live reads, so a warp that moved once and then stopped reads as stuck (the verdict
#: judges the last interval)
DEFAULT_SNAPSHOTS = 3
DEFAULT_INTERVAL_S = 0.25
#: long enough for a kernel that finishes, short enough to wait for a hang
DEFAULT_TIMEOUT_S = 5.0


def _selection(points, warps, register_mode: str, max_registers):
    """The parsed selection; a hang capture refuses a warp filter."""
    from .. import driver as drv
    from .. import select as select_mod
    drv.validate_register_mode(register_mode)
    drv.validate_max_registers(max_registers)
    sel = select_mod.parse(points, True, warps)
    if sel.warps.request():
        raise KtimeError("ktime_selection",
                         "hang capture stores a record for every warp (dense slots by global warp "
                         "index): a warp filter is not supported. Fix: drop 'warps', or use a "
                         "smaller grid", {"warps": sel.warps.request()})
    return sel


def _every_warp_fix(nbytes: int) -> str:
    """What captures every warp: readback_bytes, unless the whole buffer is past the most a
    request may ask for (``driver.validate_readback_bytes``)."""
    from .. import driver as drv
    try:
        drv.validate_readback_bytes(nbytes)
    except KtimeError:
        return (f"every warp needs {nbytes} B, past the most readback_bytes takes "
                f"(KSCOPE_HEAD_FULL_MAX_BYTES), so fewer points (points.kinds / points.classes) "
                f"or a smaller grid captures them all")
    return f"readback_bytes of at least {nbytes} B captures every warp"


def not_captured(grid, block, warps: WarpFilter, words_per_warp: int) -> Optional[dict]:
    """The CTAs a build narrowed to the first ones that fit did not capture, or None when
    it captures every warp. ``readback_bytes_all`` is the budget the whole grid needs,
    ``readback_bytes_max`` the largest a request may name and get here
    (``refusal_short.named_budget_cap``), and ``fix`` says what captures every warp."""
    if warps.ctas is None:
        return None
    from .. import driver as drv
    from ..refusal_short import named_budget_cap
    gx, gy, gz = (list(grid) + [1, 1, 1])[:3]
    total = drv.warp_slot_count(grid, block)
    kept = drv.warp_slot_count(grid, block, warps)
    nbytes = FILE_HEADER + 4 * words_per_warp * total
    return {"ctas": [warps.ctas[1] + 1, gx * gy * gz - 1], "warps": total - kept,
            "captured_ctas": list(warps.ctas), "captured_warps": kept, "total_warps": total,
            "why": "the hang buffer for every warp is over the read-back budget",
            "readback_bytes_all": nbytes, "readback_bytes_max": named_budget_cap(),
            "fix": _every_warp_fix(nbytes)}


def _captured_slots(build) -> int:
    """The records the decode reads: every slot, or a narrowed build's CTAs'."""
    wf = getattr(build, "warps", None)
    if wf is None or wf.ctas is None:
        return build.warp_slots
    from .. import driver as drv
    return drv.warp_slot_count(build.grid, build.block, wf)


def _narrow(grid, block, words_per_warp: int, nbytes: int, budget: int):
    """A buffer for every warp over the budget keeps the first K CTAs that fit, as the
    detailed mode narrows (``sizelaw._resolve_warp_mode``), else refuses. A warp past them stores
    into the direct mode's discard slot and its spread (``kit.entry_rows``), so the buffer holds
    K CTAs' records and that area. -> ``(WarpFilter(ctas=(0, K-1)), the buffer's slots, the
    warning)``."""
    from .. import direct_size
    from .. import driver as drv
    wpb = warps_per_cta(block)
    total = drv.warp_slot_count(grid, block)
    discard = 1 + direct_size.discard_extra_slots(words_per_warp)
    stride = 4 * words_per_warp
    k = max(0, ((budget - FILE_HEADER) // stride - discard) // wpb)
    if k < 1:
        one = FILE_HEADER + stride * (wpb + discard)
        raise KtimeError("ktime_no_budget",
                         f"the hang buffer is {nbytes} bytes ({total} warps x "
                         f"{words_per_warp} words), past the result-leg budget of {budget} "
                         f"bytes, and not even one CTA fits it beside the discard area "
                         f"({one} bytes). Fix: readback_bytes, a smaller grid, or fewer points "
                         f"(points.kinds / points.classes)",
                         {"buffer_bytes": nbytes, "budget_bytes": budget, "ctas_fit": 0,
                          "one_cta_bytes": one})
    warps = WarpFilter(ctas=(0, k - 1))
    nc = not_captured(grid, block, warps, words_per_warp)
    lo, hi, n = nc["ctas"][0], nc["ctas"][1], nc["warps"]
    ctas = f"CTA {lo}" if lo == hi else f"CTAs {lo}..{hi}"
    left = f"{n} warp of {ctas} is" if n == 1 else f"{n} warps of {ctas} are"
    # no words between "read-back budget" and "the build captures CTAs", which warning_codes'
    # hang_buffer_budget pattern reads
    warning = (f"the hang buffer for the grid's {total} warps x {words_per_warp} words x 4 B = "
               f"{nbytes / (1 << 20):.1f} MiB is over the {drv.sizelaw.mib_text(budget)} "
               f"read-back budget: the build captures CTAs 0..{k - 1} ({k * wpb} "
               f"{'warp' if k * wpb == 1 else 'warps'}), and "
               f"{left} not recorded. "
               f"Fix: {nc['fix']}")
    return warps, k * wpb + discard, warning


#: The order a hang capture keeps its points in when a slot for every point of every warp does not
#: fit: first the points the caller named (:func:`keep_rank`), then the waits a warp can stand in for
#: ever (an mbarrier wait, a barrier), then the other waits, then the rest, each kind in row order.
#: A detailed plan leaves points out in the same order, read backwards (driver/planner.py
#: _points_to_leave_out).
KEEP_FIRST = {"mbar_wait": 0, "bar": 0, "sb_wait": 1}


def keep_rank(q) -> int:
    """A point's place in :data:`KEEP_FIRST` order: -1 for one the caller named (forced, pinned, a
    bracket, a mark or the point a mark rides on), which a hunt for the hang chose."""
    from ..model import NAMED_KINDS
    named = (getattr(q, "forced", False) or getattr(q, "pinned", False) or q.kind in NAMED_KINDS
             or getattr(q, "marks", ()) or getattr(q, "mark_host", False))
    return -1 if named else KEEP_FIRST.get(q.kind, 2)


def _fit_points(points, facts, block, sections, untimed, room_words: int):
    """-> ``(layout, the body points left out)``: a record of ``room_words`` or fewer that keeps the
    entry and every EXIT, then the longest run of body points in :data:`KEEP_FIRST` order, then any
    later point that still fits (a one-slot point can sit in the padding a pair would overrun).
    None when not even the entry and the EXITs fit. The layout names the points left out
    (``HangLayout.omitted``), so the analysis never reads a record that stopped as a deadlock."""
    fixed = [q for q in points if q.kind in ("entry", "exit")]
    body = sorted((q for q in points if q.kind not in ("entry", "exit")),
                  key=lambda q: (keep_rank(q), q.row, q.pid))
    # A record's words depend on its slot count alone (kit.record_words), so one pass in keep
    # order counts the fit: it keeps the longest run that fits, then any later point that still
    # does. Laying out a record per point was quadratic, 23 s for 16,384 points.
    n_exits = len(facts.exit_rows)
    if record_words(0, n_exits) > room_words:
        return None
    used, kept, left_out = 0, [], []
    for q in body:
        if record_words(used + slot_width(q), n_exits) <= room_words:
            kept.append(q)
            used += slot_width(q)
        else:
            left_out.append(q)
    return plan_layout(fixed + kept, facts, block=block, sections=sections,
                       sections_untimed=untimed), left_out


def _points_note(full: HangLayout, small: HangLayout, left_out, warp_slots: int, nbytes: int,
                 budget: int) -> str:
    """The warning for a record that kept every warp and fewer points (``_fit_points``)."""
    from .. import driver as drv
    n_all, n_kept = len(full.points), len(small.points)
    try:
        drv.validate_readback_bytes(nbytes)
        fix = f"readback_bytes of at least {nbytes} B stamps every point"
    except KtimeError:
        fix = "fewer points (points.kinds / points.classes) or a smaller grid stamps every point"
    return (f"a hang record of every point for each of the grid's {warp_slots} warps is "
            f"{nbytes / (1 << 20):.1f} MiB, over the {drv.sizelaw.mib_text(budget)} read-back budget: "
            f"every warp is recorded, with {n_kept} of the {n_all} points (the named points, then the "
            f"mbarrier waits and barriers first), so {len(left_out)} "
            f"{'point is' if len(left_out) == 1 else 'points are'} "
            f"not stamped. Fix: {fix}")


def _plan(pp, cubin: bytes, function: str, *, arch: str, grid, block, register_mode: str,
          max_registers, readback_bytes) -> tuple:
    """-> ``(kit, layout, warps, warp_slots, buffer bytes, register cap note, narrowing
    warning, sites)`` for a decoded function. A buffer for every warp past the result-leg
    budget narrows to the first CTAs that fit (``_narrow``): ``warps`` then holds them,
    ``warp_slots`` counts the buffer's slots with the discard area, and the warning says so.
    ``sites`` is ``(liveness, forbid)`` for a per-site kit (a USETMAXREG function),
    else ``(None, None)``."""
    from ... import abi
    from ...regsite import sites as rsites
    from .. import driver as drv
    from .. import runner as runner_mod
    facts = pp.facts
    threads = drv.reglimits.threads_of_block(block)
    lv = forbid = None
    if any("USETMAXREG" in t for t in facts.texts):
        lv = drv.planner.function_liveness(cubin, function, arch, facts)
        forbid = rsites.retaddr_busy(lv, rsites.retaddr_proofs(facts))
    kit = choose_kit(facts, arch, register_mode, max_registers,
                     drv.cfgfacts.kernel_desc_bank(facts, arch),
                     block_threads=threads, lv=lv, forbid=forbid)
    # On path 2 the SASS editor's check judges the count this capture declares
    refused = maxnreg_mod.editor_refusal(facts.texts, kit.declared, function)
    if refused is not None:
        raise refused
    sections, untimed = section_spans(pp.selection), section_untimed(pp.selection)
    layout = plan_layout(pp.points, facts, block=block, sections=sections, sections_untimed=untimed)
    warp_slots = drv.warp_slot_count(grid, block)
    nbytes = FILE_HEADER + 4 * layout.words_per_warp * warp_slots
    with abi.readback_budget(readback_bytes):
        budget = runner_mod.readback_budget_bytes()
    warps, narrowed = WarpFilter(), None
    if nbytes > budget:
        # A hang can be in any warp, so every warp keeps its record and the record keeps fewer points
        # (on a 2,368-warp megakernel the first CTAs alone held 1,056 warps). Only a budget
        # too small for the entry, the exits and the record's fixed words narrows to the first CTAs.
        fit = _fit_points(pp.points, facts, block, sections, untimed,
                          (budget - FILE_HEADER) // (4 * warp_slots))
        if fit is not None:
            small, left_out = fit
            narrowed = _points_note(layout, small, left_out, warp_slots, nbytes, budget)
            small.omitted = tuple(facts.origin(q.row) for q in left_out)
            layout = small
        else:
            warps, warp_slots, narrowed = _narrow(grid, block, layout.words_per_warp, nbytes, budget)
        nbytes = FILE_HEADER + 4 * layout.words_per_warp * warp_slots
    cap = drv.reglimits.register_cap_note(max_registers, facts.regcount, threads, arch)
    return kit, layout, warps, warp_slots, nbytes, cap, narrowed, (lv, forbid)


def build(cubin: bytes, function: str, *, arch: str, grid, block, workdir: str, points=None,
          warps=None, register_mode: str = "same-occupancy", max_registers: Optional[int] = None,
          shmem: int = 0, readback_bytes: Optional[int] = None, deadline=None):
    """The host-side build of a hang capture: one instrumented cubin through the same pipeline
    as every ktime shard (dump, edit, apply-project under the scheduler of record, read-back,
    identity gate) -> a one-shard KtimeBuild with ``capture_mode == "hang"``."""
    from ... import stages
    from .. import driver as drv
    from .. import emit as emit_mod
    from .. import plan as plan_mod
    from .. import pristine as pristine_mod
    from ..model import LATENCY_EXPOSED
    sel = _selection(points, warps, register_mode, max_registers)
    os.makedirs(workdir, exist_ok=True)
    stages.progress("planning", "hang capture: decoding the function")
    pp = plan_mod.plan_function(drv.write_file(workdir, "plan.cubin", cubin), function, arch=arch,
                                selection=sel, latency=LATENCY_EXPOSED,
                                stamp_rule=maxnreg_mod.retry_loop_stamp_rule)
    facts = pp.facts
    warnings = list(pp.warnings)
    kit, layout, warps, warp_slots, _nbytes, cap, narrowed, (lv, forbid) = _plan(
        pp, cubin, function, arch=arch, grid=grid, block=block, register_mode=register_mode,
        max_registers=max_registers, readback_bytes=readback_bytes)
    if narrowed:
        warnings.append(narrowed)
    budget_clock.left()
    appended, param_off = drv.param_append(cubin, function, workdir)
    if kit.declared != facts.regcount:
        appended = drv.set_regcount(appended, function, kit.declared, workdir)
        warnings.append(raise_note(kit, arch))
    if cap:
        warnings.append(cap)
    appended_path = drv.write_file(workdir, "appended.cubin", appended)
    n_rows = len(facts.texts)
    pcs = [facts.origin(i) for i in range(n_rows)]
    kplan = KtimePlan(arch=arch, kernel=function, function=function, points=[], shards=1,
                      warp_slots=warp_slots, words_per_warp=layout.words_per_warp,
                      param_slot=param_off, warps=warps, table_words=0)
    stages.progress("instrumenting", "hang capture: emitting the stores")
    em = emit_mod.Emitter(facts.texts, pcs, facts.his, function,
                          branch_targets=facts.branch_target_rows(), arch=arch,
                          shape_by_cost=False, reuse_ports=drv.named_ports(facts),
                          reuse_succ=drv.reuse_successors(facts),
                          brx_targets=getattr(facts, "brx_targets", None),
                          call_restores=facts.call_restores)
    em.emit_ring_entry(entry_rows(kit, kplan, grid, block, param_off, layout))
    placed = emit_points(em, kit, layout, facts, lv=lv, forbid=forbid)
    exits = emit_exits(em, kit, layout, facts, lv=lv, forbid=forbid)
    # a jump table or a system call: nothing of ours in flight there
    em.emit_jump_table_drains()
    em.emit_syscall_drains(facts.syscalls or ())
    for pid, rec in placed.items():
        for n in rec["notes"]:
            warnings.append(f"point {pid}: {n}")
    for x, rec in exits.items():
        for n in rec["notes"]:
            warnings.append(f"EXIT at {pcs[x]}: {n}")
    sdir = os.path.join(workdir, "shard0")
    os.makedirs(sdir, exist_ok=True)
    dump_dir = os.path.join(sdir, "dump")
    out_path = os.path.join(sdir, "applied.cubin")
    redump_dir = os.path.join(sdir, "redump")
    recipe = em.recipe()
    for op in recipe["operations"]:
        op.pop("kernel", None)
        op["target"] = f"cubin0:{function}"
    recipe_path = os.path.join(sdir, "recipe.json")
    import json
    with open(recipe_path, "w") as f:
        json.dump(recipe, f, indent=1)
    # Pristine pairs: armed for the exact cubin bytes the caller vouched
    waive_pristine = pristine_mod.armed_for(cubin)
    job = {"shard": 0, "duration": False, "sdir": sdir, "dump_dir": dump_dir,
           "out_path": out_path, "redump_dir": redump_dir, "em": em,
           "apply_out": "", "waive_pristine": waive_pristine,
           # the flag apply-project judges with; the restore and the recheck read it back
           "stores_private": bool(waive_pristine
                                  and pristine_mod.STORES_PRIVATE),
           "steps": [
               ("hang shard dump", ["dump", appended_path, dump_dir]),
               ("hang shard edit",
                ["edit", dump_dir, recipe_path, "--json", "--no-report"]),
               ("hang shard apply-project",
                ["apply-project", dump_dir, out_path, redump_dir,
                 *drv.sched_apply_args(
                     waive_pristine=waive_pristine,
                     stores_private=bool(waive_pristine
                                         and pristine_mod.STORES_PRIVATE))]),
           ]}
    stages.progress("instrumenting", "hang capture: dump, edit, schedule, apply")
    root = os.getcwd()
    drv.workflow.build_pending([job], root, rows=n_rows)
    drv.workflow.read_back_pending([job], function, arch)
    pf = job["facts"]
    if isinstance(pf, BaseException):
        raise pf
    if pf.regcount != kit.declared:
        raise KtimeError("ktime_identity_gate",
                         f"the applied cubin declares {pf.regcount} registers, the build declared "
                         f"{kit.declared}: the metadata did not survive the dump/edit/apply "
                         f"pipeline")
    stages.progress("instrumenting", "identity gate")
    ledger: dict = {}
    identity = drv.identity_gate(job, facts, pf, em, pcs, n_rows, function,
                                 dump_dir, out_path, warnings, 0, ledger_out=ledger)
    identity["regcount"] = {"base": facts.regcount, "declared": kit.declared}
    with open(out_path, "rb") as f:
        cubin_out = f.read()
    slot_of_pid = {pid: sl[-1] for pid, sl in layout.slots.items()}
    for x, pid in layout.exit_pids.items():
        slot_of_pid[pid] = layout.exit_slot[x]
    if layout.entry_pid is not None:
        slot_of_pid[layout.entry_pid] = ENTRY_SLOT
    art = drv.ShardArtifact(shard=0, cubin=cubin_out, cubin_path=out_path, slot_of_pid=slot_of_pid,
                            entry_slot=ENTRY_SLOT, planned=[], identity=identity,
                            sched={"apply_tail": job["apply_out"][-2000:],
                                   "words_per_warp": layout.words_per_warp,
                                   "store_path": "stg.32 immediate", "capture_mode": "hang",
                                   "regcount": kit.declared, "kit": kit.record()},
                            notes=list(em.notes), gt_slot=GT_SLOT, row_ledger=ledger)
    summary = {"schema": "ktime_plan@1", "status": "built_verified",
               "request": {"capture_mode": "hang", "register_mode": register_mode,
                           "max_registers": max_registers},
               "hang": {"layout": {"words_per_warp": layout.words_per_warp,
                                   "meta_words": layout.meta_words, "launched_word": LAUNCHED_WORD,
                                   "left_word": {pcs[x]: w for x, w in layout.left_word.items()},
                                   "slots": {str(k): list(v) for k, v in layout.slots.items()},
                                   "exit_slot": {pcs[x]: s for x, s in layout.exit_slot.items()},
                                   "exit_rows": [pcs[x] for x in layout.exit_rows],
                                   "entry_pid": layout.entry_pid,
                                   "exit_pids": {pcs[x]: p for x, p in layout.exit_pids.items()},
                                   "uncounted": {pcs[x]: w for x, w in layout.uncounted.items()}},
                        "points": {str(pid): rec for pid, rec in placed.items()},
                        "exits": {pcs[x]: rec for x, rec in exits.items()}, "kit": kit.record()},
               **({"not_timed": [dict(r) for r in pp.not_timed]} if pp.not_timed else {}),
               "warnings": list(warnings)}
    budget_clock.left()
    b = drv.KtimeBuild(arch=arch, function=function, param_offset=param_off,
                       words_per_warp=layout.words_per_warp, warp_slots=warp_slots,
                       grid=tuple(grid), block=tuple(block), shards=[art],
                       # the points the record holds: a budget may have left some out (_fit_points)
                       points=[q for q in pp.points if q.kind in ("entry", "exit") or q.pid in layout.slots],
                       facts=facts, warnings=warnings, selection=dict(pp.selection or {}),
                       warps=warps, table_words=0, plan_summary=summary, shmem=int(shmem),
                       readback_bytes=readback_bytes, hang_layout=layout)
    return b


#: past the live reads: the kill, the after-kill read and the result's way back
SALVAGE_MARGIN_S = 60.0
#: how far before the caller's total deadline the dispatch stops waiting, so the batch cancel
#: (up to 15 s) and its own refusal fit before the caller's hard timeout
BUDGET_MARGIN_S = 20.0


class DispatchDeadline(budget_clock.BudgetExpired):
    """The caller's total deadline ran out during the hang dispatch (``ktime_deadline``)."""

    def __init__(self, text: str):
        budget_clock.ToolTimeout.__init__(self, text)


# the async form's states: the client holds a submission id it can cancel
_POLLED_PATHS = ("submit_cubin_batch", "batch_status", "batch_result")


def _cancel_words(watch) -> str:
    """What became of the batch when the client stopped waiting (``BoundaryProgress.last``)."""
    last = getattr(watch, "last", None) or {}
    if last.get("path") in _POLLED_PATHS:
        return "the client asked KernelBox to cancel the batch"
    if last:
        return ("it went out as one blocking call, which the client cannot "
                "cancel: the batch may still run on the server")
    return "no batch status came back, so it may never have been submitted"


def dispatch_wait(eval_timeout_s: float, snapshots: int = DEFAULT_SNAPSHOTS,
                  interval_s: float = DEFAULT_INTERVAL_S) -> Tuple[float, str]:
    """How long the client waits for the hang dispatch, queue included -> ``(seconds, what)``.

    A busy queue may outlast the flat call timeout (B200: past 420 s). The caller's total
    deadline less BUDGET_MARGIN_S when set, else the client's wait for one GPU task, never less
    than this capture's own GPU time; an explicit KBOX_MCP_CALL_TIMEOUT_S stays the ceiling."""
    from ... import kbox_client
    from rsi_core import mcp as _mcp
    gpu_s = float(eval_timeout_s) + int(snapshots) * float(interval_s) + SALVAGE_MARGIN_S
    explicit = bool(os.environ.get("KBOX_MCP_CALL_TIMEOUT_S", "").strip())
    # the capture goes out as a submit_cubin_batch job, which may wait the router's longer
    # placement allowance
    wait = max(kbox_client._gpu_wait_s(polled=True), _mcp.call_timeout_for_task_s(gpu_s))
    what = ("KBOX_MCP_CALL_TIMEOUT_S" if explicit else
            "the client's wait for one GPU task: the server's GPU task "
            "deadline plus a margin for the queue")
    left = budget_clock.left()
    if left is not None:
        room = max(1.0, left - BUDGET_MARGIN_S)
        if not explicit or room < wait:
            wait, what = room, (f"the capture's total deadline, less "
                                f"{BUDGET_MARGIN_S:g} s to cancel")
    return wait, what


def run(build, launch: dict, args_spec: List[dict], *, gpu_type: str, eval_timeout_s: float,
        snapshots: int = DEFAULT_SNAPSHOTS, interval_s: float = DEFAULT_INTERVAL_S,
        launches: Optional[list] = None) -> dict:
    """One launch of the instrumented cubin with KernelBox's salvage on the ktime buffer (no
    base run or warm-up: a hanging kernel would hang them too) -> ktime@1 with a ``hang``
    section."""
    from .. import runner as runner_mod
    from ... import mcp_exec, mcp_result, smside_cache, stages
    layout = getattr(build, "hang_layout", None)
    if layout is None:
        raise KtimeError("ktime_identity_gate",
                         "a hang run needs a hang build (no layout on this one)")
    # the slot math bakes the grid and block: another shape stores past the buffer
    runner_mod._check_launch(build, launch)
    # the hang buffer is one more kernel parameter (kernelParams cap)
    pre = runner_mod.kernel_params_cap_refusal(args_spec, own="the hang buffer")
    if pre is not None:
        raise pre
    ok, why = mcp_exec.salvage_supported()
    if not ok:
        raise KtimeError("ktime_run_failed",
                         f"hang capture needs a KernelBox server that reads a hung launch's "
                         f"buffers (kbox_help('salvage')): {why}")
    # a launch that faults hands its buffer back too (salvage on_error): the record says where
    # each warp was
    on_error, _why = mcp_exec.salvage_on_error_supported()
    sh = build.shards[0]
    # docs/IMPORT_BINARY.md §8.8: the hang buffer's pointer lands where param-append put it
    from .. import driver as drv
    drv.check_param_bytes_slot(args_spec, sh.cubin, build.function,
                               getattr(build, "param_offset", None))
    # the buffer's slots, a narrowed build's discard area included; the decode reads the
    # captured records only
    words = FILE_HEADER // 4 + layout.words_per_warp * build.warp_slots
    captured = _captured_slots(build)
    kt = len(args_spec)
    shard_launch = runner_mod._shard_launch(sh, launch)

    # guard words in front of the record (runner.GUARD_BYTES), as many as the budget leaves
    def item_of(guard):
        return (sh.cubin, build.function, shard_launch,
                list(args_spec) + [runner_mod._buf_arg(words, guard_words=guard)])
    item = item_of(runner_mod.fit_guard_words(
        lambda g: runner_mod.dispatch_readback_bytes([item_of(g)])))
    gb = int(item[3][-1].get("ptr_offset", 0))
    where = runner_mod.Where.current()
    stages.progress("dispatching",
                    f"1 launch on {gpu_type}: a {eval_timeout_s:g} s watchdog, "
                    f"then {snapshots} live reads of the buffer if it hangs")
    # the async form holds no HTTP request open while the batch queues (one blocking call came
    # back HTTP 408 on B200)
    wait_s, wait_what = dispatch_wait(eval_timeout_s, snapshots, interval_s)
    watch = runner_mod.BoundaryProgress(1, gpu_type, where)
    t0 = time.monotonic()
    try:
        results = mcp_exec.run_cubin_batch_mcp(
            [item], gpu_type=gpu_type, eval_timeout_s=eval_timeout_s,
            readback_storage="auto", progress=watch,
            call_timeout_s=wait_s, timeout_what=wait_what,
            salvage={"params": [kt], "snapshots": int(snapshots),
                     "interval_s": float(interval_s),
                     **({"on_error": True} if on_error else {})})
    except budget_clock.BudgetExpired as e:
        # the total deadline hit first: named, never "no GPU work was started"
        raise DispatchDeadline(f"the capture's total deadline ran out after the hang capture "
                               f"waited {time.monotonic() - t0:.0f} s for KernelBox; "
                               f"{_cancel_words(watch)}; no hang record came back") from e
    stages.progress("reading back", "the hang buffer")
    if launches is not None:
        launches.extend(smside_cache.launches(results))
    r = results[0]
    reads = []
    if r.ok:
        vals = r.outputs[kt]["values"]
        raw = struct.pack(f"<{len(vals)}I", *[int(v) & 0xFFFFFFFF for v in vals])
        guard, raw = runner_mod.split_guard(raw, gb)
        final = decode(raw, captured, layout)
        live: List[List[dict]] = []
        outcome = "completed"
    elif (r.salvage and r.salvage.get("trigger") == "error"
          and any(s.get("phase") == "after_error" and kt in s.get("buffers", {})
                  for s in r.salvage.get("snapshots") or [])):
        # the launch faulted: one read after the failure, the final record
        fin = next(s for s in r.salvage["snapshots"]
                   if s.get("phase") == "after_error" and kt in s.get("buffers", {}))
        guard, raw = runner_mod.split_guard(fin["buffers"][kt], gb)
        final = decode(raw, captured, layout)
        live = []
        reads = [{"phase": "after_error", "t_s": fin.get("t_s")}]
        outcome = "fault"
    elif r.salvage and r.salvage.get("snapshots"):
        snaps = [s for s in r.salvage["snapshots"] if kt in s.get("buffers", {})]
        if not snaps:
            raise KtimeError("ktime_run_failed",
                             "the launch hung and the watchdog's reads carry no ktime buffer",
                             detail={"salvage": {k: v for k, v in r.salvage.items()
                                                 if k != "snapshots"}})
        fin = next((s for s in snaps if s["phase"] == "after_kill"), snaps[-1])
        # the salvage reads see the guard too, a live one while the kernel still runs: a write
        # any read saw counts, the final read's first
        split = {id(s): runner_mod.split_guard(s["buffers"][kt], gb) for s in snaps}
        guard = next((split[id(s)][0] for s in [fin] + snaps if split[id(s)][0]), None)
        final = decode(split[id(fin)][1], captured, layout)
        live = [decode(split[id(s)][1], captured, layout)
                for s in snaps if s["phase"] == "live"]
        reads = [{"phase": s["phase"], "t_s": s.get("t_s")} for s in snaps]
        outcome = "hang"
    elif mcp_result.not_sent(r.reason) is not None:
        # rsi_core's breaker hold: the request never left this client
        held = mcp_result.not_sent_text(mcp_result.not_sent(r.reason))
        if (getattr(watch, "last", None) or {}).get("path") in _POLLED_PATHS:
            # submitted; a later call (a status poll) was held
            raise KtimeError("ktime_run_failed",
                             f"the hang capture's batch was submitted, then a later call to "
                             f"KernelBox was held on this client and not sent: {held}; "
                             f"{_cancel_words(watch)}; no hang record came back. MCP said: "
                             f"{r.reason}", detail=r.detail)
        raise KtimeError("ktime_run_failed",
                         f"the hang capture was not sent: {held}. MCP said: {r.reason}",
                         detail=r.detail)
    elif (r.detail or {}).get("stage") == "mcp-timeout":
        # the client stopped waiting (the batch is cancelled): the refusal names the deadline
        raise KtimeError("ktime_run_failed",
                         f"the hang capture's dispatch timed out after "
                         f"{time.monotonic() - t0:.0f} s (its wait: {wait_s:.0f} s, {wait_what}); "
                         f"{_cancel_words(watch)}; no hang record came back. Fix: retry when the "
                         f"queue is shorter, or give the capture a longer total deadline: "
                         f"{r.reason}", detail=r.detail)
    else:
        raise KtimeError("ktime_run_failed",
                         f"the hang capture's launch failed, and not by the watchdog: {r.reason}",
                         detail=r.detail)
    overrun = runner_mod.guard_overrun([("the hang capture's launch", gb, guard)], args_spec,
                                       launch, "the hang buffer")
    if overrun is not None and outcome == "completed":
        raise overrun
    an = analyze(final, live, layout, build.facts, finished=outcome == "completed")
    if outcome == "fault":
        # no live reads after a fault: a warp that has not left is where it was, never "stuck"
        an["verdict"] = "fault"
        _fault_states(an)
    doc = document(build, layout, final, an)
    # the watchdog that fired, from KernelBox's echo: a person's limit may have clamped the one asked
    fired = (r.salvage or {}).get("timeout_s") if outcome == "hang" else None
    doc["hang"].update(outcome=outcome, timeout_s=float(fired or eval_timeout_s), reads=reads,
                       watchdog=(None if r.ok or outcome == "fault" else str(r.reason)[:600]),
                       salvage_errors=list((r.salvage or {}).get("errors") or []))
    # a shared machine's person limit stopped it: its words, which no longer timeout can lift
    at = str(r.reason).find(mcp_result.PERSON_LIMIT_LEAD) if outcome == "hang" else -1
    if at >= 0:
        doc["hang"]["limit"] = str(r.reason)[at:]
    # A fault or hang read keeps its partial record and warns of an overrun
    # (runner.guard_overrun), and a guard the read-back budget cut, or left out, says so
    # (runner.guard_notes).
    extra = ([str(overrun)] if overrun is not None else []) + runner_mod.guard_notes(
        [("the hang capture's launch", gb)], "the hang buffer")
    if extra:
        from ..model import coded_warnings
        doc.setdefault("warnings", []).extend(extra)
        doc["warnings_coded"] = coded_warnings(doc["warnings"])
    if outcome == "fault":
        from ..probe import FAULT_HEADLINE, fault_code
        doc["hang"]["error"] = str(r.reason)[:600]
        doc["fault"] = {"headline": FAULT_HEADLINE, "trigger": "error",
                        "run": "the hang capture's launch",
                        "error": str(r.reason)[:600], **fault_code(r.reason),
                        "where": "the hang section's groups: each warp's last stamp"}
    # what the kernel printed (printf), read beside the stamps
    out = getattr(r, "stdout", None)
    if isinstance(out, dict):
        from ..output_gate import PRINTED_TEXT_CHARS
        text = str(out.get("text") or "")
        doc["hang"]["printed"] = {"text": text[:PRINTED_TEXT_CHARS],
                                  "truncated": bool(out.get("truncated"))
                                  or len(text) > PRINTED_TEXT_CHARS}
    prov = mcp_exec.run_provenance(getattr(r, "mcp_result", None) or {})
    for k, v in where.record().items():
        prov.setdefault(k, v)
    doc["run_provenance"] = prov
    return doc


def document(build, layout: HangLayout, final: List[dict], an: dict) -> dict:
    """The ktime@1 document of a hang capture in the detailed mode's shape, so the timeline
    draws it, plus the ``hang`` section the pane leads with."""
    from ..model import SCHEMA, coded_warnings, dedupe_warnings
    facts = build.facts
    warnings = dedupe_warnings(list(build.warnings))
    placed = (build.plan_summary.get("hang") or {}).get("points") or {}
    pts = []
    if layout.entry_pid is not None:
        pts.append({"id": layout.entry_pid, "kind": "entry", "row": 0, "pc": facts.origin(0),
                    "shape": "single", "slots": [ENTRY_SLOT], "pair": None, "loop": None,
                    "text": facts.texts[0], "label": f"entry {_root(facts.texts[0])}",
                    "storage": "stg", "anchor": True})
    for q in layout.points:
        sl = list(layout.slots[q.pid])
        rec = placed.get(str(q.pid)) or {}
        pts.append({"id": q.pid, "kind": q.kind, "row": q.row, "pc": facts.origin(q.row),
                    "shape": "bracket" if len(sl) == 2 else "single", "slots": sl,
                    "pair": ["pre", "post"] if len(sl) == 2 else None,
                    "loop": q.loop_header, "wait_bits": list(q.wait_bits),
                    "classes": list(q.classes), "text": facts.texts[q.row],
                    # A mark or a bracket is named by the user
                    "label": (q.label if getattr(q, "label", None)
                              else f"{q.kind} {_root(facts.texts[q.row])}"),
                    "storage": "stg", "stored": rec.get("stored"),
                    "lost": rec.get("lost"), "note": "; ".join(rec.get("notes") or []) or None,
                    "perturbation": rec.get("perturbation"),
                    **({"marks": list(q.marks)} if getattr(q, "marks", ())
                       else {}),
                    # a point kept only for the mark on it
                    **({"mark_host": True} if getattr(q, "mark_host", False)
                       else {})})
    for x in layout.exit_rows:
        pid = layout.exit_pids.get(x)
        pts.append({"id": pid if pid is not None else -1 - x, "kind": "exit", "row": x,
                    "pc": facts.origin(x), "shape": "single", "slots": [layout.exit_slot[x]],
                    "pair": None, "loop": None, "text": facts.texts[x],
                    "label": f"exit {_root(facts.texts[x])}", "storage": "stg"})
    # id order, like every ktime document (the reader contract)
    pts.sort(key=lambda p: p["id"])
    n_slots = (layout.words_per_warp - layout.meta_words) // 2
    warps = []
    state_of = {w["slot"]: w for w in an["warps"]}
    for w, rec in enumerate(final):
        if not rec["flags"] & FLAG_ENTERED:
            continue
        e = rec["clocks"][ENTRY_SLOT]
        clocks, fired = [], []
        for s in range(n_slots):
            v = rec["clocks"][s]
            if s == GT_SLOT:
                clocks.append(v)
                fired.append(True)
            elif s == ENTRY_SLOT:
                clocks.append(0)
                fired.append(True)
            else:
                clocks.append(_rel(v, e) if v else 0)
                fired.append(bool(v))
        info = state_of.get(w, {})
        warps.append({"slot": w, "smid": rec["smid"], "exit_id": rec["exit_id"],
                      "flags": rec["flags"], "warp": rec["warp"], "rel_to_entry": True,
                      "clocks": clocks, "fired": fired, "gt_entry": rec["clocks"][GT_SLOT],
                      "hang_state": info.get("state"),
                      **({"last": info["last"]} if "last" in info else {}),
                      **({"waiting_in": info["waiting_in"]} if "waiting_in" in info else {}),
                      **({"lanes": info["lanes"]} if "lanes" in info else {})})
    per_point = []
    for p in pts:
        sl = p["slots"]
        per_point.append({"id": p["id"], "kind": p["kind"],
                          "fired": sum(1 for w in warps if any(w["fired"][s] for s in sl)),
                          "warps": len(warps)})
    sh = build.shards[0]
    # a narrowed build names the warps it did not capture, which no state counts
    wf = getattr(build, "warps", None)
    nc = (not_captured(build.grid, build.block, wf, layout.words_per_warp)
          if wf is not None else None)
    # the points the plan did not time, with its reasons, where the page lists them
    left = [dict(r) for r in (build.plan_summary.get("not_timed") or ())]
    return {
        "schema": SCHEMA, "arch": build.arch, "kernel": build.function,
        "capture_mode": "hang",
        "clock": {"sr": "SR_CLOCKLO", "domain": "per-SM, entry-relative",
                  "wrap": "none: 64-bit stamps", "sentinel": "0 = never stored"},
        "points": pts, "warps": warps,
        "warps_total": nc["total_warps"] if nc else build.warp_slots,
        "summary": {"headline": headline(an, not_captured=nc), "points_planned": len(pts),
                    "waits_planned": sum(1 for p in pts if p["kind"] in WAIT_KINDS),
                    "points_measured": 0, "per_point": per_point,
                    "top_waits": [], "overhead_text": None,
                    "provenance": "hang capture: every stamp stored as it is taken"},
        "overhead": {"inserted_rows": (sh.identity or {}).get("inserted")},
        "shards": [{"id": 0, "cubin_sha": _sha(sh.cubin), "identity": sh.identity,
                    "notes": list(sh.notes), "points": [p["id"] for p in pts],
                    "store_path": sh.sched.get("store_path"),
                    "words_per_warp": layout.words_per_warp,
                    "kit": sh.sched.get("kit")}],
        "hang": {"verdict": an["verdict"], "states": an["states"],
                 "groups": an["groups"], "live_reads": an["live_reads"],
                 "uncounted_exits": an.get("uncounted_exits") or [],
                 # The sections, so recheck names a group outside them as analyze did
                 **({"sections": section_texts(layout),
                     "sections_untimed": untimed_texts(
                         layout, {q.pid: facts.origin(q.row) for q in layout.points})}
                    if section_texts(layout) else {}),
                 # the CTAs a narrowed build left out, which recheck's headline keeps
                 **({"not_captured": nc} if nc else {}),
                 # the points the read-back budget left out, which recheck's headline keeps too
                 **({"omitted": list(an["omitted"])} if an.get("omitted") else {}),
                 # a later engine re-reads a document of older rules (recheck)
                 "rules": RULES},
        **({"instrumentation_plan": {"not_timed": left}} if left else {}),
        "warnings": warnings,
        # Coded warnings, as the detailed report writes them
        "warnings_coded": coded_warnings(warnings),
    }


def _sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


class HangPreview:
    """``driver.plan_instrumentation``'s answer in hang mode: the CPU half of the build, with
    the same refusals."""

    def __init__(self, summary: dict):
        self._summary = summary

    def summary(self, *, status: str = "planned") -> dict:
        out = dict(self._summary)
        out["status"] = status
        return out


def preview(cubin: bytes, function: str, *, arch: str, grid, block, workdir=None, points=None,
            warps=None, register_mode: str = "same-occupancy", max_registers: Optional[int] = None,
            readback_bytes: Optional[int] = None) -> HangPreview:
    """Plan a hang capture without building it."""
    import tempfile
    from .. import driver as drv
    from .. import plan as plan_mod
    from ..model import LATENCY_EXPOSED
    sel = _selection(points, warps, register_mode, max_registers)
    with tempfile.TemporaryDirectory(prefix="ktime-hang-plan-", dir=workdir) as d:
        pp = plan_mod.plan_function(drv.write_file(d, "plan.cubin", cubin), function, arch=arch,
                                    selection=sel, latency=LATENCY_EXPOSED,
                                    stamp_rule=maxnreg_mod.retry_loop_stamp_rule)
    facts = pp.facts
    kit, layout, kept, warp_slots, nbytes, cap, narrowed, _sites = _plan(
        pp, cubin, function, arch=arch, grid=grid, block=block, register_mode=register_mode,
        max_registers=max_registers, readback_bytes=readback_bytes)
    warnings = list(pp.warnings)
    # the narrowing and the raise, said as the build says them
    if narrowed:
        warnings.append(narrowed)
    nc = not_captured(grid, block, kept, layout.words_per_warp)
    note = raise_note(kit, arch)
    if note:
        warnings.append(note)
    if cap:
        warnings.append(cap)
    wl = regcount_mod.register_warp_limit
    stamped = {q.pid for q in layout.points} | set(layout.exit_pids.values())
    if layout.entry_pid is not None:
        stamped.add(layout.entry_pid)
    return HangPreview({
        "schema": "ktime_plan@1", "status": "planned",
        "request": {"capture_mode": "hang", "register_mode": register_mode,
                    "max_registers": max_registers},
        "registers": {"mode": register_mode, "base": facts.regcount,
                      "declared": kit.declared,
                      "base_register_warp_limit": wl(facts.regcount, arch),
                      "register_warp_limit": wl(kit.declared, arch),
                      "note": note},
        "capture": {"selected_points": len(pp.points), "planned_points": len(stamped),
                    "planned_pids": sorted(stamped),
                    # a point the read-back budget left out (_fit_points) is "omitted", never "planned"
                    "dispositions": [dict(pid=q.pid, row=q.row, pc=q.pc, kind=q.kind,
                                          classes=list(q.classes),
                                          forced=bool(q.forced), pinned=bool(q.pinned),
                                          **(dict(disposition="planned", reason=None)
                                             if q.kind in ("entry", "exit") or q.pid in layout.slots
                                             else dict(disposition="omitted",
                                                       reason="hang_points_budget")))
                                     for q in pp.points],
                    "omissions": [], "selection": dict(pp.selection or {})},
        "work": {"measurement_shards": 1, "duration_shards": 0,
                 "initial_batch_launches": {"total": 1},
                 "words_per_warp": layout.words_per_warp, "warp_slots": warp_slots,
                 "buffer_bytes": nbytes},
        "confidence": {"stage": "planned",
                       "pending_gates": ["emission", "native_scheduler", "oracle",
                                         "identity", "hardware"],
                       "perturbation": ("every stamp copies the record base into its own "
                                        "two registers, then a CS2R and an STG.E.64 at the "
                                        "capture, and waits for the store to read them"
                                        if kit.sites else
                                        "every stamp is a CS2R and an STG.E.64 at "
                                        "the capture, plus a scoreboard wait")},
        "hang": {"kit": kit.record(),
                 "layout": {"words_per_warp": layout.words_per_warp,
                            "meta_words": layout.meta_words,
                            "launched_word": LAUNCHED_WORD,
                            "left_word": {facts.origin(x): w
                                          for x, w in layout.left_word.items()},
                            "slots": {str(k): list(v) for k, v in layout.slots.items()},
                            "exit_rows": [facts.origin(x) for x in layout.exit_rows],
                            **({"omitted": list(layout.omitted)} if layout.omitted else {})},
                 **({"not_captured": nc} if nc else {})},
        **({"not_timed": [dict(r) for r in pp.not_timed]} if pp.not_timed else {}),
        "warnings": warnings})
