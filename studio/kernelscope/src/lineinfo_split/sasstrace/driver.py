"""The host-side SASS Trace build, GPU-free; refusals are SasstraceError.

plan -> slots -> register kit -> emit -> cuda-edit param-append and regcount -> kernelbox dump/edit/apply
(exact mode, minimal-pin, oracle gate) -> restore the compiler's instruction bits in the copy -> identity
gate. Every kernelbox step runs through ktime's batch runner; GPU execution lives in runner.py.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace as _replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rsi_core.elf_sections import sections as elf_sections

from .. import operation_budget as budget_clock
from .. import cubin_cluster, stages
from ..ktime import driver as _kdriver
from ..ktime import emit as _kemit
from ..ktime import liveness as _kliveness
from ..ktime import plan as _kplan
from ..ktime import regcount as regcount_mod
from ..ktime import regplan as _kregplan
from ..ktime import spell as _spell
from ..ktime import verify as _kverify
from ..ktime.driver import cubin_io as _kcubin_io
from ..ktime.model import KtimeError, row_ref, schema_ins_keys
from .. import regsite
from ..regsite import spill as _spill
from . import addrmap as _addrmap
from . import emit as _emit
from . import regs as _regs
from . import sites as _sites
from . import slots as _slots
from . import tensormap as _tensormap
from .liveness import _function_liveness, _live_in_at_entry, _prologue_scratch
from .model import (DEAD_ARCHES, DEAD_ARCHES_WORDS, TABLE_WARPS_MAX, FENCE_NONE, FENCE_ROWS, KIND_AR, KIND_MAP,
                    KIND_NAMES, PROFILE_AUTO,
                    KEEP_FIRST, KEEP_NEWEST, LANES, PROFILE_DEAD, PROFILE_USTGR, PROFILE_VECTOR, READS_ADDRESS,
                    READS_NONE,
                    LOOP_FREE_PASSES, LOOP_PASSES, RING_ASKED, RING_LARGEST, RING_MIN_BYTES, ROWS_MAX, Kit,
                    Layout, SasstraceError, Slot, slot_bytes as _slot_bytes, validate_fence, validate_keep,
                    validate_profile, validate_reads, validate_ring_bytes)
from .refusals import (_Body, _call_refusal, _is_jump_table_refusal, _jump_table_refusal,
                       dead_untraced_refusal, ktime_to_sasstrace)
from .refusals import _scheduler_deps  # noqa: F401 (tests read it here)

__all__ = ["SasstraceBuild", "Prepared", "trace_cluster", "plan_instrumentation", "function_texts",
           "build_instrumented", "ktime_to_sasstrace"]

# Load-time hardware workarounds the driver applies to the rows on their offset lists
# (cudaparsers/EDITING.md §5b); the copy's rows join no list.
EIATTR_SW_WAR = 0x36
EIATTR_NVSAL_SW_WAR = 0x6b
EIATTR_SYSCALL_OFFSETS = _kdriver.EIATTR_SYSCALL_OFFSETS


def _syscall_offsets(cubin: bytes, function: str) -> List[int]:
    return _kdriver.syscall_offsets(cubin, function)


@dataclass
class Prepared:
    """Everything the build knows before any tool runs (the CPU-only preview)."""
    arch: str
    function: str
    facts: Any
    rows: List[int]
    slots: List[Slot]
    kit: Kit
    layout: Layout
    program: _emit.Program
    grid: tuple
    block: tuple
    profile: str
    warnings: List[str] = field(default_factory=list)
    ur_ceiling: int = 0
    live_in_note: str = ""
    syscalls: Dict[int, int] = field(default_factory=dict)
    profile_note: Optional[str] = None
    fence: str = FENCE_NONE
    async_dests: Dict[str, Any] = field(default_factory=dict)
    jump_tables: Dict[int, Any] = field(default_factory=dict)
    # the dead profile: the records no place had the dead registers for, {row, kind, reg, why} each
    untraced: List[dict] = field(default_factory=list)
    # the dead profile's spill (regsite.spill.SpillPlan.summary): the places that spilled, the registers,
    # frame slots and bytes, and the frame before and after; None when no place spilled
    spill: Optional[dict] = None
    # what the read records hold (§3b): {asked, mode, rows, records, why?}; mode is what the build records,
    # which differs from asked only where the plan fell back to none and says why
    reads: Dict[str, Any] = field(default_factory=dict)
    # how the ring was chosen, in words (model.RING_ASKED, "N passes", RING_LARGEST), and why
    ring_why: str = RING_ASKED
    ring_note: str = ""
    # an address map (§3e): the map the copy fills, its probes' rows and the memory rows it does not follow
    addrmap: Optional[_addrmap.AddrMap] = None
    addrmap_rows: Dict[str, Any] = field(default_factory=dict)

    def cost(self, n_warps: int, readback_bytes: Optional[int]) -> dict:
        """What the capture costs, known before it runs (docs/SASS_TRACE.md §7): each record's bytes, the
        records a warp's ring keeps, the buffer and the read-back budget it fits, and the copy's rows
        against the original's. ``static_slowdown`` is the rows a traced warp runs for each row of the
        original, every row counted once: not weighted by how often a row runs, and not cycles."""
        lay = _replace(self.layout, n_warps=n_warps, profile=self.profile)
        copied = max(len(self.rows), 1)
        runs = self.program.n_prologue + len(self.program.copy)
        recorded = len({s.row for s in self.slots})
        return {"bytes_per_record": lay.slot_bytes, "ring_bytes": lay.ring_bytes,
                "records_kept_per_warp": lay.kept, "keep": lay.keep, "warps": n_warps,
                "buffer_bytes": lay.buf_bytes, "readback_bytes": readback_bytes,
                "records_per_pass": len(self.slots),
                "rows": {"original": len(self.facts.texts), "copied": len(self.rows),
                         "recorded": recorded, "copy": runs},
                "static_slowdown": round(runs / copied, 2),
                "inserted_per_recorded_row": round((runs - len(self.rows)) / max(recorded, 1), 1)}

    def summary(self) -> dict:
        """The ``sasstrace_plan@1`` record: what the build will do."""
        kinds: Dict[str, int] = {}
        for s in self.slots:
            k = KIND_NAMES.get(s.kind, "?")
            kinds[k] = kinds.get(k, 0) + 1
        rows_with = len({s.row for s in self.slots})
        return {
            "schema": "kernelscope/sasstrace_plan@1",
            "arch": self.arch, "function": self.function,
            "profile": self.profile,
            "rows": {"function": len(self.facts.texts),
                     "copied": len(self.rows), "recorded": rows_with,
                     "prologue": self.program.n_prologue,
                     "copy": len(self.program.copy)},
            "slots": {"total": len(self.slots), "by_kind": kinds},
            "ring": {"bytes": self.layout.ring_bytes, "slots": self.layout.slots,
                     "slot_bytes": self.layout.slot_bytes, "keep": self.layout.keep,
                     "kept_per_warp": self.layout.kept, "why": self.ring_why, "note": self.ring_note},
            "registers": self.kit.record(),
            "warp_limits": _regs.warp_limits(self.kit.base_regcount,
                                             self.kit.declared_regcount,
                                             self.arch),
            "ur_ceiling": self.ur_ceiling,
            "notes": [s.note for s in self.slots if s.note and s.kind != KIND_AR][:32],
            "async_dests": {"captured": list(self.async_dests.get("captured") or []),
                            "refused": list(self.async_dests.get("refused") or [])},
            "jump_tables": [jt.record() for _b, jt in sorted(self.jump_tables.items())],
            **({"reads": dict(self.reads)} if self.reads else {}),
            **({"addrmap": {**self.addrmap.record(), "rows": dict(self.addrmap_rows)}}
               if self.addrmap is not None else {}),
            **(untraced_head(self.untraced) if self.untraced else {}),
            **({"spill": dict(self.spill)} if self.spill else {}),
            "warnings": list(self.warnings),
            # a plan has run no gate
            "passed_gates": [],
            "pending_gates": list(BUILD_GATES + RUN_GATES),
        }


# gates a build runs, and the ones only the traced GPU run can
BUILD_GATES = ("assembly", "scheduler", "oracle", "identity")
RUN_GATES = ("numeric", "silicon")
BUILT_GATES_NOTE = ("built_verified: the instrumented copy passed the build's gates "
                    "(passed_gates). pending_gates run only with the traced launch on "
                    "a GPU; the run's numeric field holds the numeric compare.")


def _copy_metadata(cubin: bytes, function: str):
    """Read the attributes and both relocation sections in one pass."""
    try:
        sections = elf_sections(cubin)
    except ValueError as e:
        raise SasstraceError("sasstrace_relocation",
                             f"cannot check relocations for {function!r}: {e}") from e
    copies = (".nv.info." + function, ".nv.merc.nv.info." + function)
    attrs = {a for s in sections if s.name in copies
             for _, a, _ in cubin_cluster.nvinfo_records(cubin[s.offset:s.offset + s.size])}
    names = (f".rel.text.{function}", f".rela.text.{function}")
    rel = next((s.name for s in sections if s.size and s.name in names), None)
    return attrs, rel


def _schema_has(arch: str, ins_key_prefix: str) -> bool:
    """Does ``arch``'s schema carry an instruction key with this prefix?"""
    keys = schema_ins_keys(arch)
    if not keys:
        return False
    return any(str(k).startswith(ins_key_prefix) for k in keys)


def _ustgr_rule(classify) -> bool:
    """Does this R/W tier have a rule for the copy's USTGR row? The scheduler classifies with the same
    tier, so a ruleless answer here is its refusal, known before a whole ustgr build."""
    try:
        classify(f"{_emit.USTGR} [UR4+0x80], UR8")
    except Exception as e:                            # noqa: BLE001
        return type(e).__name__ != "GuessedRWError"
    return True


# the untraced rows a plan's warnings and summary name one by one
UNTRACED_NAMED = 16


def untraced_head(untraced: Sequence[dict]) -> Dict[str, Any]:
    """The plan record's part of the dead profile's ``untraced`` list: the same ``{row, kind, reg, why}``
    entries as the document's, for the first UNTRACED_NAMED rows only, and the whole list's size, since the
    document and both replies carry every entry."""
    rows = _sites.untraced_rows(untraced)
    named = set(rows[:UNTRACED_NAMED])
    return {"untraced": [dict(u) for u in untraced if int(u["row"]) in named],
            "untraced_count": {"records": len(untraced), "rows": len(rows)}}


def dead_arch_refusal(arch: str) -> Optional[SasstraceError]:
    """Why the dead profile is not built for ``arch``, or None where it is (model.DEAD_ARCHES)."""
    if arch in DEAD_ARCHES:
        return None
    if _kregplan.hidden_desc_arch(arch):
        return SasstraceError(
            "sasstrace_arch",
            f"the dead profile is not built for {arch}: there every global memory op reads a "
            f"descriptor pair its text does not print, and the profile's stores are "
            f"spelled for {DEAD_ARCHES_WORDS} only. Fix: profile 'vector'")
    return SasstraceError(
        "sasstrace_arch",
        f"the dead profile is built for {DEAD_ARCHES_WORDS} only (got {arch}). "
        f"Fix: profile 'vector'")


def pick_profile(arch: str, requested: str) -> str:
    """The profile a request starts from: ``auto`` starts from ``vector`` (per-lane STG). USTGR is a
    release store that waits for the warp's earlier memory operations (STG.E beats it 16x at eight
    warps), so the plan falls back to it only where vector cannot get its registers, and to ``dead`` (no
    fresh register) only where neither can."""
    if requested in (PROFILE_AUTO, PROFILE_VECTOR):
        return PROFILE_VECTOR
    if requested == PROFILE_DEAD:
        why = dead_arch_refusal(arch)
        if why is not None:
            raise why
        return PROFILE_DEAD
    if requested == PROFILE_USTGR:
        if not _schema_has(arch, "USTGR"):
            raise SasstraceError(
                "sasstrace_form",
                f"the {arch} schema has no USTGR form (the nvdisasm oracle refuses the "
                "encoding there, sass-isa/schemas/xarch_verdicts.json); use profile 'vector'")
        return PROFILE_USTGR
    raise SasstraceError("sasstrace_selection", f"unknown profile {requested!r}")


def _launch_refusal(kit: Kit, grid, block, arch: str, cooperative: bool,
                    num_sms: Optional[int]) -> Tuple[Optional[str], Optional[str]]:
    """``(why the launch cannot run at the kit's declared count, why it may not)``: certain when no block
    fits an SM or a cooperative grid cannot be resident on ``num_sms``; uncertain for a cooperative grid
    on an unknown SM count."""
    why = _regs.block_room_words(kit.base_regcount, kit.declared_regcount, block, arch)
    if why is not None or not cooperative:
        return why, None
    launch = {"grid": list(grid), "block": list(block), "cooperative": True}
    why = _regs.residency_words(kit, launch, arch, num_sms, certain=True)
    if why is not None or num_sms is not None:
        return why, None
    return None, _regs.residency_words(kit, launch, arch)


_USTGR_COST = ("its USTGR stores are slower and each waits for the warp's earlier "
               "memory operations, which orders the kernel's own memory traffic")


def _pick_kit(facts, *, arch: str, requested: str, classify, syscalls: bool,
              grid, block, cooperative: bool = False, num_sms: Optional[int] = None,
              entry_live: Optional[Sequence[str]] = None,
              ways: Sequence[str] = (PROFILE_USTGR, PROFILE_DEAD)
              ) -> Tuple[Kit, Optional[str], Optional[str]]:
    """``(kit, note, warning)``. ``auto`` takes the vector kit whenever its declaration fits 255 and the
    launch runs; otherwise, where the ISA and R/W tier have USTGR, the ustgr kit (4 fresh registers
    instead of 7), and ``note`` says why. A cooperative grid on an unknown SM count takes ustgr only when
    vector costs blocks per SM and ustgr does not. ``ways``: the profiles the capture may take instead of an
    explicit one (an address map takes vector alone, an address log no dead), which its register refusal
    may offer."""
    def attempt(profile: str):
        try:
            kit = _regs.choose_kit(facts.texts, arch=arch, regcount=int(facts.regcount),
                                   profile=profile, classify=classify, ctrl=facts.ctrl,
                                   syscalls=syscalls, ics=getattr(facts, "ics", None),
                                   entry_live=entry_live)
        except SasstraceError as e:
            if e.code != "sasstrace_regcount" or "declared" not in e.detail:
                raise
            held = (" (the held kit's 8, as the kernel leaves too few uniform registers unnamed for the full set)"
                    if e.detail.get("held") else "")
            return None, e, (f"its fresh registers{held} need a declaration of "
                             f"{e.detail['declared']}, over {regcount_mod.REG_MAX}"), None
        why, maybe = _launch_refusal(kit, grid, block, arch, cooperative, num_sms)
        if why is None:
            return kit, None, None, maybe
        reason = (f"its fresh registers raise the declared count "
                  f"{kit.base_regcount} -> {kit.declared_regcount}, and then {why}")
        return None, SasstraceError(
            "sasstrace_regcount", f"the {profile} profile: {reason}",
            detail={"profile": profile, "base": kit.base_regcount,
                    "declared": kit.declared_regcount}), reason, None

    def ways_out(failed: str) -> List[str]:
        """The profiles with fewer fresh registers than ``failed`` that build this launch: ustgr where the
        ISA and the R/W tier have it, dead where it is built, each only once its own kit fits and the launch
        runs, among the capture's ``ways``."""
        offered = []
        for p in (PROFILE_USTGR, PROFILE_DEAD):
            if p == failed or p not in ways:
                continue
            if p == PROFILE_USTGR and not (_schema_has(arch, "USTGR") and _ustgr_rule(classify)):
                continue
            if p == PROFILE_DEAD and dead_arch_refusal(arch) is not None:
                continue
            try:
                fits = attempt(p)[0] is not None
            except SasstraceError:                       # refused on other grounds: no way out either
                fits = False
            if fits:
                offered.append(p)
        return offered

    unknown_sms = "the GPU's SM count is unknown here, so the plan cannot tell"
    first = pick_profile(arch, requested)
    kit, err, why_v, maybe_v = attempt(first)
    # Reading the whole schema only pays when a fallback could change the launch.
    if kit is not None and not maybe_v:
        return kit, None, None
    ustgr_ok = requested == PROFILE_AUTO and _schema_has(arch, "USTGR")
    if kit is not None:
        warning = (f"{unknown_sms} whether this cooperative grid stays resident at "
                   f"once: {maybe_v}")
        if not (ustgr_ok and _ustgr_rule(classify)):
            return kit, None, warning
        try:
            kit_u, _e, _w, maybe_u = attempt(PROFILE_USTGR)
        except SasstraceError:
            kit_u = None
        if kit_u is None or maybe_u is not None:
            return kit, None, warning
        return kit_u, (f"auto: the ustgr profile is used because {unknown_sms} whether "
                       f"the vector profile's registers keep this cooperative grid "
                       f"resident at once ({maybe_v}), and ustgr's (declared "
                       f"{kit_u.base_regcount} -> {kit_u.declared_regcount}) keep the "
                       f"kernel's own blocks per SM. But {_USTGR_COST}"), None
    if requested != PROFILE_AUTO:
        if (err.detail or {}).get("held"):
            # choose_kit's own words for a held kit past 255 name the one fix that works there: leave the full
            # set its uniform registers (the other profiles need more still)
            raise err
        raise SasstraceError(err.code, f"the {first} profile cannot get its registers: {why_v}. "
                                       f"Fix: {_regs.regcount_fix(ways_out(first))}", detail=err.detail)
    lead = f"the vector profile cannot get its registers: {why_v}"
    fix = "Fix: a kernel with fewer live registers"
    # ustgr takes 4 fresh registers, the vector kit 7, or 8 where it fell back to the held kit
    n_vector = 8 if (err.detail or {}).get("held") else 7
    fewer = f"{n_vector - 4} fewer"

    def dead_or_refuse(why: str):
        """auto's last resort: the dead profile, which takes no fresh register, where it is built;
        else the refusal ``why`` says."""
        if dead_arch_refusal(arch) is not None:
            raise SasstraceError(err.code, f"{why} (the dead profile, which takes no fresh register, "
                                           f"is built for {DEAD_ARCHES_WORDS} only). {fix}",
                                 detail=err.detail)
        try:
            kit_d, _e, why_d, _m = attempt(PROFILE_DEAD)
        except SasstraceError as e:
            raise SasstraceError(err.code, f"{why}; the dead profile is refused too ({e.code}): {e}",
                                 detail=err.detail) from e
        if kit_d is None:                                  # unreachable: it takes no fresh register
            raise SasstraceError(err.code, f"{why}; nor can the dead profile: {why_d}. {fix}",
                                 detail=err.detail)
        return kit_d, (f"auto: the dead profile is used because {why}. It takes no fresh register "
                       f"(the declared count stays {kit_d.base_regcount}) and writes each record "
                       f"through registers dead at its row; where too few are dead, it saves live "
                       f"ones to the thread's stack around the record (STL/LDL), and a row even that "
                       f"cannot cover is not traced (the trace's untraced list names each)"), None
    if not ustgr_ok:
        # say "the one profile with fewer" only when its fewer registers would have fit: at 512 threads on
        # sm_120a (127 registers, 128 the ceiling) its 4 fresh registers are refused as well
        try:
            kit_u, _e, why_u, _m = attempt(PROFILE_USTGR)
        except SasstraceError:
            kit_u, why_u = True, None
        if kit_u is None:
            return dead_or_refuse(f"{lead}; {arch} has no USTGR, and the ustgr profile's fewer fresh "
                                  f"registers would not fit either ({why_u})")
        return dead_or_refuse(f"{lead}; {arch} has no USTGR, the one profile with fewer fresh "
                              f"registers")
    if not _ustgr_rule(classify):
        return dead_or_refuse(f"{lead}; the ustgr profile needs {fewer}, but the R/W tier here has no "
                              f"rule for USTGR (a sass-isa older than the sm_100a/103a USTGR synth "
                              f"specs)")
    try:
        kit, _err_u, why_u, maybe_u = attempt(PROFILE_USTGR)
    except SasstraceError as e:
        raise SasstraceError(err.code, f"{lead}; the ustgr profile, {fewer}, is refused "
                                       f"too ({e.code}): {e}", detail=err.detail) from e
    if kit is None:
        return dead_or_refuse(f"{lead}; nor can the ustgr profile, {fewer}: {why_u}")
    warning = (f"{unknown_sms} whether this cooperative grid stays resident at once: "
               f"{maybe_u}" if maybe_u else None)
    return kit, (f"auto: the ustgr profile is used because {lead}. ustgr takes 4 fresh "
                 f"registers instead of {n_vector} (declared {kit.base_regcount} -> "
                 f"{kit.declared_regcount}), but {_USTGR_COST}"), warning


@dataclass
class CopyPrep:
    """What a copy of ``function`` needs before any row is emitted (SASS Trace and ktime's dual copy)."""
    facts: Any
    calls: Dict[int, int]
    syscalls: Dict[int, int]
    reach: List[int]
    brx: Dict[int, tuple]
    lv: Any
    live: List[str]
    jump_tables: Dict[int, Any]
    pclass: str
    warnings: List[str]
    clustered: bool = False

    def prologue_scratch(self, kit: Optional[Kit] = None) -> Tuple[int, int, int]:
        """Pick setup registers once the trace profile is known. A dual copy has no trace kit."""
        scratch = _prologue_scratch(self.live, int(self.facts.regcount), self.pclass)
        if scratch is None and kit is not None and kit.r_addr is not None:
            # The status store drains before the copy sets its lane offset and address.
            # Setup can therefore borrow the copy's registers without growing the launch.
            # A descriptor-form address needs its own pair even during setup.
            busy = self.live
            if kit.ur_desc is not None:
                busy = [*busy, f"R{kit.r_addr}", f"R{kit.r_addr + 1}"]
            scratch = _prologue_scratch(busy, max(kit.fresh_r) + 1, self.pclass)
        if scratch is None:
            why = (f" Registers live on entry include {self.live[:8]}." if self.live else "")
            hint = (" Try profile 'vector'." if kit is not None and kit.profile != PROFILE_VECTOR else "")
            raise SasstraceError(
                "sasstrace_live_in",
                f"The prologue of {self.facts.function!r} needs a free register quad, another register "
                f"and a {self.pclass} predicate on entry.{why}{hint}")
        if self.live:
            q, a, up = scratch
            self.warnings.append(
                f"{self.live[:8]} may be read before they are written (live into row 0 on a path the liveness "
                f"cannot rule out); the prologue's scratch R{q}..R{q + 3}, R{a}, {self.pclass}{up} "
                "leaves them untouched")
        return scratch


# Roots that may run a row again or go where the CFG cannot follow; a reachable one means it may loop.
_LOOPING_ROOTS = frozenset({"CALL", "RET", "BRX", "BRXU", "JMX", "JMXU", "RTT"})
# The CFG's counts of control flow it could not resolve (sass_sched/cfg.py); any of them means it may loop.
_UNRESOLVED_CFG = ("term_indirect", "bra_unresolved", "bssy_unresolved")
# A per-lane predicate anywhere on a branch row: a guard @P0..@!P6 or a predicate operand, never PT or UPn.
_LANE_PRED_RE = re.compile(r"(?<![A-Za-z0-9_])!?P[0-6](?![0-9])")


def runs_bound(facts, reach: Sequence[int], *, calls=None, syscalls=None,
               jump_tables=None) -> Tuple[Optional[int], str]:
    """``(runs, why)``: at most how many times one warp can run any one row of ``reach``, or ``(None,
    why)`` when the plan cannot prove a bound (docs/SASS_TRACE.md §2).

    A bound needs every edge of the reachable CFG to go forward (a target that starts after the
    source's last row), which no cycle can, and no CALL, return, indirect branch or control flow the
    CFG left unresolved. Then each lane runs each row at most once, and a warp runs it once for each
    group of lanes that reaches it apart: a branch on a per-lane predicate may split every group in
    two, so k such branches allow at most 2^k groups, and never more than 32."""
    if calls or syscalls or getattr(facts, "cfg_calls", None) is not None:
        return None, "it makes a CALL, so a row may run more than once"
    if jump_tables or getattr(facts, "brx_targets", None):
        return None, "it branches through a register or a jump table"
    cfg = facts.cfg
    stats = getattr(cfg, "stats", None) or {}
    unresolved = [k for k in _UNRESOLVED_CFG if stats.get(k)]
    if unresolved:
        # the CFG's own counter names stay out of the words the page shows
        return None, "the plan cannot follow all of its control flow"
    rows = sorted(reach)
    for i in rows:
        if facts.roots[i] in _LOOPING_ROOTS:
            return None, f"row {i} ({facts.texts[i].strip()}) may run rows again"
    live = set(rows)
    for b, (lo, hi) in enumerate(cfg.blocks):
        if lo not in live:
            continue
        for t, _kind in cfg.raw_succ.get(b, ()):
            if cfg.blocks[t][0] <= hi - 1:
                return None, (f"row {hi - 1} ({facts.texts[hi - 1].strip()}) goes back to row "
                              f"{cfg.blocks[t][0]}, so rows may run again")
    splits = [i for i in rows if facts.roots[i] in ("BRA", "JMP")
              and _LANE_PRED_RE.search(facts.texts[i])]
    if not splits:
        return 1, "every branch goes forward and none splits the warp, so no row can run twice"
    k = len(splits)
    runs = min(LANES, 1 << min(k, 5))
    return runs, (f"every branch goes forward, but {k} branch{'' if k == 1 else 'es'} on a per-lane "
                  f"predicate (row {splits[0]}{' and more' if k > 1 else ''}) can split the warp, so a "
                  f"row runs at most {runs} times")


def _passes(runs: Optional[int]) -> int:
    """The passes an automatic ring holds: LOOP_PASSES when the program may loop (``runs`` None), else
    LOOP_FREE_PASSES, which is never fewer than the at most 32 runs ``runs`` bounds."""
    return LOOP_PASSES if runs is None else max(LOOP_FREE_PASSES, runs)


def ring_words(ring_why: str, runs: Optional[int], reason: str) -> str:
    """``ring_note``: one plain sentence for the page saying how many records each warp keeps and why
    (docs/SASS_TRACE.md §2). ``reason`` is :func:`runs_bound`'s, a clause after "because"."""
    if ring_why == RING_ASKED:
        return "Each warp keeps what the ring size you set holds."
    if ring_why == RING_LARGEST:
        if runs is not None:
            return f"Each warp keeps as many records as the read-back budget holds, and {reason}."
        return (f"Each warp keeps as many records as the read-back budget holds, less than the room for every "
                f"recorded row to run {LOOP_PASSES} times, because {reason}.")
    passes = int(ring_why.split()[0])
    # a program that cannot loop may get more room than it can use; say so rather than seem short
    enough = ", more than enough," if runs is not None and passes > runs else ","
    return f"Each warp keeps room for every recorded row to run {passes} times{enough} because {reason}."


def auto_ring(cap: int, records: int, runs: Optional[int], *, profile: str, keep: str,
              inline: Optional[int] = None) -> Tuple[int, str]:
    """``(ring, ring_why)`` for a request that names no ``ring_bytes`` (docs/SASS_TRACE.md §2): the
    smallest power-of-two ring of at least RING_MIN_BYTES that holds ``records`` x :func:`_passes`
    records, plus keep "first"'s counting slot; never more than ``cap``, the largest ring the read-back
    budget holds. ``inline``: the largest ring whose buffer comes back inline (runner.inline_ring); a
    loop-free program takes no more than that, so fewer than 32 passes, but never fewer than its ``runs``."""
    first = 1 if keep == KEEP_FIRST else 0

    def ring_for(passes: int) -> int:
        need = max(records * passes + first, 1) * _slot_bytes(profile)
        ring = RING_MIN_BYTES
        while ring < need:
            ring <<= 1
        return ring
    passes = _passes(runs)
    ring = ring_for(passes)
    if runs is not None and inline is not None and ring > inline:
        ring = max(ring_for(runs), inline)
        passes = min(passes, (ring // _slot_bytes(profile) - first) // max(records, 1))
    if ring > cap:
        return cap, RING_LARGEST
    return ring, f"{passes} passes"


def copy_prep(cubin: bytes, function: str, *, arch: str, carry=frozenset(),
              clusters: bool = False) -> CopyPrep:
    """The facts, reach, liveness and jump-table dispatch a copy of ``function`` needs. ``carry``: roots
    of :data:`slots.UNSUPPORTED_ROOTS` this copy can carry verbatim.
    With ``clusters`` the caller validates the cluster for its own launch. The trace uses a fixed
    grid and global warp indices. A ktime block range must keep clusters whole."""
    warnings: List[str] = []
    try:
        rows_obj = _kplan.function_rows(cubin, function)
        # Classify both kinds before walking the graph. An unknown absolute call
        # prevents the call graph from reaching even a proven local callee.
        facts = _kplan.function_facts(
            rows_obj, arch=arch, syscall_offsets=_syscall_offsets(cubin, function),
            branch_targets=_kplan.cubin_indirect_targets(cubin, function))
    except KtimeError as e:
        if e.code == "ktime_call_rel":
            raise _call_refusal(function, e) from e
        if _is_jump_table_refusal(e):
            raise _jump_table_refusal(function, e) from e
        raise ktime_to_sasstrace(e) from e
    calls, syscalls = facts.local_calls, facts.syscalls
    warnings.extend(facts.warnings)
    n = len(facts.texts)
    if n > ROWS_MAX:
        raise SasstraceError(
            "sasstrace_rows_cap",
            f"function {function!r} has {n} rows; the record id names at most {ROWS_MAX}")
    if facts.regcount is None:
        raise SasstraceError(
            "sasstrace_regcount",
            f"function {function!r}: the cubin carries no EIATTR_REGCOUNT "
            "for it, so no fresh register can be placed")
    reach = sorted(facts.reachable_rows)
    if not reach or reach[0] != 0:
        raise SasstraceError(
            "sasstrace_cfg_unresolved",
            f"function {function!r}: row 0 is not the entry of the reachable rows (CFG of record)")
    dropped = n - len(reach)
    if dropped:
        warnings.append(f"{dropped} unreachable row(s) (the padding after "
                        f"the last EXIT, or dead code) are not copied")
    brx = {int(b): tuple(ts) for b, ts in (getattr(facts, "brx_targets", None) or {}).items()}
    _slots.refuse_rows(function, facts.texts, reach, facts.addrs, syscalls, jump_tables=brx,
                       carry=carry)
    attrs, rel = _copy_metadata(cubin, function)
    for code, name in ((EIATTR_SW_WAR, "EIATTR_SW_WAR"),
                       (EIATTR_NVSAL_SW_WAR, "EIATTR_NVSAL_SW_WAR")):
        if code in attrs:
            # every sm_100a/103a/120a kernel nvcc 13.4 emits carries EIATTR_SW_WAR, and ktime's inserted
            # rows run on B200, B300 and RTX PRO 6000 outside every list
            warnings.append(
                f"{name} is set on {function!r}: the copy's rows are on no "
                "instruction-offset list; measured harmless for inserted rows on Blackwell")
    clustered = not attrs.isdisjoint((cubin_cluster.EIATTR_CTA_PER_CLUSTER,
                                      cubin_cluster.EIATTR_EXPLICIT_CLUSTER))
    if not clusters and _kdriver.cluster_dims(cubin, function) is not None:
        raise SasstraceError(
            "sasstrace_unsupported_row",
            f"function {function!r} is compiled for a cluster; the trace's "
            f"global stores and warp index are not cluster-aware yet")
    if rel:
        raise SasstraceError(
            "sasstrace_relocation",
            f"function {function!r} has relocations in its text ({rel}); a copied row would carry "
            "none, so its relocated immediate would be wrong. Fix: trace a build without them")
    try:
        lv = _function_liveness(facts, arch, syscalls)
        live = _live_in_at_entry(facts, arch, syscalls, lv=lv)
    except KtimeError as e:
        raise ktime_to_sasstrace(e) from e
    except RuntimeError as e:
        # sass_rw fails closed on a ruleless opcode; the liveness scan meets it first
        if type(e).__name__ != "GuessedRWError":
            raise
        raise SasstraceError(
            "sasstrace_unsupported_row",
            f"{function}: a row's register read/write sets have no rule in sass_rw (opcodes "
            f"{list(getattr(e, 'opcodes', []))}); the copy cannot prove its fresh registers. "
            f"Fix: an evidenced rule or a regenerated rw_synth.json.gz for {arch}",
            detail={"opcodes": list(getattr(e, "opcodes", []))}) from e
    reach_set = set(reach)
    jump_tables = _slots.jump_table_dispatch(
        function, facts.texts, facts.addrs,
        {b: ts for b, ts in brx.items() if b in reach_set},
        lambda r: lv._prog_mod.names_of(int(lv.liveness.live_in[r])),
        uniform_branch=_spell.has_uniform_branch(arch))
    if jump_tables:
        warnings.append(
            f"{len(jump_tables)} jump table(s) (BRX row(s) {sorted(jump_tables)[:8]}): the "
            "copy compares each loaded entry against the compiler-proven targets' "
            "(EIATTR_INDIRECT_BRANCH_TARGETS) and branches to that case's copy, so it carries "
            "no BRX of its own; the original body keeps its BRX and its table unchanged")
    pclass = "UP" if _spell.has_uniform_branch(arch) else "P"
    return CopyPrep(facts=facts, calls=calls, syscalls=syscalls, reach=reach,
                    brx=brx, lv=lv, live=live, jump_tables=jump_tables,
                    pclass=pclass, warnings=warnings, clustered=clustered)


def trace_cluster(cubin: bytes, function: str, grid) -> Optional[tuple]:
    """The fixed cluster ``cubin`` requires for ``function``, or None. A trace indexes global memory by the
    CTA's position in the grid, so the grid must hold whole clusters. A plan's cluster is already in these
    bytes: the callers put it there as a run's dispatch does (cubin_cluster.for_dispatch).
    """
    try:
        dims = cubin_cluster.compiled_cluster(cubin, function, (list(grid) + [1, 1, 1])[:3])
    except cubin_cluster.ClusterError as e:
        raise SasstraceError("sasstrace_unsupported_row", str(e)) from e
    return tuple(dims) if dims else None


def grid_warps(grid, block) -> int:
    """Every warp of the launch, a block's partial last warp counted."""
    g, b = (list(grid) + [1, 1, 1])[:3], (list(block) + [1, 1, 1])[:3]
    return g[0] * g[1] * g[2] * ((b[0] * b[1] * b[2] + 31) // 32)


def table_warps_of(grid, block) -> int:
    """The grid's warp count for a set's header table; a grid past ``TABLE_WARPS_MAX`` refuses."""
    total = grid_warps(grid, block)
    if total > TABLE_WARPS_MAX:
        raise SasstraceError(
            "sasstrace_selection",
            f"a set of warps (warps {{blocks, in_block}}) takes a launch of at most "
            f"{TABLE_WARPS_MAX:,} warps, and this one has {total:,}: trace a range instead "
            "(warps {cta, warp, count} or {first, count})")
    return total


def _planning_step(step: str) -> None:
    """Start one step of the plan: stop first if the request's total_timeout has run out, then name
    the step. A plan reads the whole function whatever rows it records, so on a long function each
    step can take minutes. Without these checks a plan of 34,168 rows ran 212 s past a 105 s budget
    and held its artifact lane all that time. The phases the reply carries then show which
    step took the time."""
    budget_clock.left()
    stages.progress("planning", step)


@stages.span("sasstrace_plan")
def plan_instrumentation(cubin: bytes, function: str, *, arch: str, grid, block,
                         ring_bytes: Optional[int] = None,
                         profile: str = PROFILE_AUTO,
                         rows_range: Optional[Tuple[int, int]] = None,
                         param_slot: int = 0, cooperative: bool = False,
                         num_sms: Optional[int] = None,
                         fence: str = FENCE_NONE, crash: bool = False,
                         reads: Optional[str] = None, keep: Optional[str] = None,
                         row_spans: Optional[Sequence[Tuple[int, int]]] = None,
                         ring_auto: bool = False, ring_inline: Optional[int] = None,
                         warp_table=False, addrmap: Optional[dict] = None,
                         address_log: bool = False) -> Prepared:
    """The CPU-only plan. ``addrmap``: an address map instead of a trace (§3e), ``{"buffers":
    [addrmap.MapBuffer], "shared_bytes", "room"}`` (``room``: the read-back bytes the buffer may take), whose
    copy every warp runs and which records nothing. ``address_log``: the address log (§3f), whose records
    are the memory rows' address registers alone (``reads`` is then "address"), with no destination
    write. ``warp_table``: the run traces a set of warps, not a range, so the prologue
    loads a header entry of the warp's own (model.Layout.header); "sm": a set by SM, whose prologue
    reads the SM id and the header's tables (model.Layout.sm_header). ``param_slot`` is the appended parameter's ``c[0x0]`` offset (a preview may pass
    0). ``crash``: a ustgr plan gets fence "gpu", because ustgr's records do not survive a fault without
    one (docs/SASS_TRACE.md §9). ``reads``: which source registers each recorded row records before it runs
    (§3b; None is "memory"). ``keep``: which records a full ring keeps (§2; None is "first", or "newest"
    for a crash capture). ``row_spans``: ``[lo, hi)`` row ranges the recorded rows must also lie in (the
    request's ``ranges``, the rows of its ``__sass__`` blocks (§3c), or the rows both share), beside
    ``rows_range``. ``ring_auto``: the request named
    no ring, so ``ring_bytes`` is the largest the budget holds and the plan may build a smaller one
    (:func:`auto_ring`, §2)."""
    ring_bytes = validate_ring_bytes(ring_bytes)
    fence = validate_fence(fence)
    keep = validate_keep(keep, "crash" if crash else "checked")
    asked_reads = READS_ADDRESS if address_log else validate_reads(reads)
    requested = validate_profile(profile)
    if addrmap is not None:
        # the probes take the vector kit's quad, pair and lane register (emit._probe_rows)
        _addrmap.check_arch(arch)
        requested = PROFILE_VECTOR
    profile = pick_profile(arch, requested)
    _planning_step("control flow and liveness")
    cp = copy_prep(cubin, function, arch=arch, clusters=True, carry=("USETMAXREG",))
    if cp.lv.maxnreg.active:
        # Only the dead profile uses the register ceiling at each row and
        # keeps the original CTA pool size. The others grow the declaration.
        if arch not in DEAD_ARCHES or requested not in (PROFILE_AUTO, PROFILE_DEAD) or address_log:
            hint = ("use the dead profile for a trace of destination writes"
                    if arch in DEAD_ARCHES else "compile without setmaxnreg")
            raise SasstraceError(
                "sasstrace_unsupported_row",
                f"{function!r} changes the register allocation with USETMAXREG. On {arch}, {hint}.")
        if requested == PROFILE_AUTO:
            cp.warnings.append("USETMAXREG changes the register limit within the kernel. "
                               "The dead profile borrows registers below the limit at each row.")
            requested = PROFILE_DEAD
    if cp.clustered:
        trace_cluster(cubin, function, grid)
        # The cooperative residency proof counts individual CTAs, so it goes first: no setting lifts it, while the
        # address map's refusal names the setting to change. The map interprets shared addresses,
        # which can name another CTA of the cluster.
        if cooperative:
            raise SasstraceError(
                "sasstrace_unsupported_row",
                f"{function!r} runs in clusters, and SASS Trace cannot yet trace a cooperative launch of "
                f"it: its check that every block is resident at once counts single blocks, not clusters.")
        if addrmap is not None:
            raise SasstraceError(
                "sasstrace_unsupported_row",
                f"{function!r} runs in clusters, and the address map cannot follow it: a shared-memory "
                f"address there can name another block of the cluster. Set Memory addresses to Every access "
                f"(address_log), which does not interpret shared addresses, or to Off.")
    facts, calls, syscalls, rows = cp.facts, cp.calls, cp.syscalls, cp.reach
    brx, jump_tables, warnings = cp.brx, cp.jump_tables, cp.warnings
    if rows_range is not None:
        lo, hi = rows_range
        if not (isinstance(lo, int) and isinstance(hi, int) and 0 <= lo < hi):
            raise SasstraceError("sasstrace_selection",
                                 f"range must be [lo, hi) with 0 <= lo < hi, got {rows_range!r}")
        recorded = {i for i in rows if lo <= i < hi}
        if not recorded:
            # a capture of nothing still costs a build and a dispatch
            raise SasstraceError(
                "sasstrace_selection",
                f"range [{lo}, {hi}) selects none of {function!r}'s rows (it has "
                f"{len(facts.texts)}, indices 0..{len(facts.texts) - 1}"
                + (f"; the reachable ones span {min(rows)}..{max(rows)}" if rows else "")
                + ")")
    else:
        recorded = set(rows)
    if row_spans is not None:
        spans = [(int(lo), int(hi)) for lo, hi in row_spans]
        if not spans or any(not 0 <= lo < hi for lo, hi in spans):
            raise SasstraceError("sasstrace_selection",
                                 f"row spans must be [lo, hi) ranges with 0 <= lo < hi, got {row_spans!r}")
        recorded = {i for i in recorded if any(lo <= i < hi for lo, hi in spans)}
        if not recorded:
            raise SasstraceError(
                "sasstrace_selection",
                f"the row spans {spans[:8]} (the request's ranges or __sass__ blocks) hold no row of {function!r} "
                "the copy reaches"
                + (f" inside range {list(rows_range)}" if rows_range is not None else ""))
    _planning_step("slots")
    with _slots.rw_classifier(arch) as (classify, _parse, tier_report):
        for w in tier_report.get("warnings") or []:
            warnings.append(f"R/W tiers: {w}")
        slot_notes: List[str] = []
        async_dests: Dict[str, Any] = {}
        if addrmap is not None:
            probes, unmapped = _addrmap.probes(facts.texts, [i for i in rows if i in recorded], classify, arch)
        slots = [] if addrmap is not None or address_log else _slots.slot_plan(
            facts.texts, [i for i in rows if i in recorded], classify, notes=slot_notes, ctrl=facts.ctrl,
            block_of=facts.cfg.block_of, cfg=facts.cfg, pairing=async_dests, jump_tables=brx)
        _planning_step("registers")
        kit, profile_note, residency_note = _pick_kit(
            facts, arch=arch, requested=requested, classify=classify,
            syscalls=bool(syscalls), grid=grid, block=block, cooperative=cooperative,
            # Address map probes keep both setup temporaries through the copy.
            num_sms=num_sms, entry_live=cp.live if addrmap is None else None,
            ways=() if addrmap is not None else (PROFILE_USTGR,) if address_log else (PROFILE_USTGR, PROFILE_DEAD))
        scratch = cp.prologue_scratch(kit)
        if kit.held:
            warnings.append(_held_note(kit))
        reads_mode, reads_why = asked_reads, None
        if address_log and kit.profile == PROFILE_DEAD:
            raise SasstraceError(
                "sasstrace_no_budget",
                "the address log records each memory row's address registers before the row, and this kernel "
                f"left no fresh register for a record ({profile_note or 'the dead profile'}), whose places are "
                "after a row only")
        if reads_mode != READS_NONE and kit.profile == PROFILE_DEAD:
            # A dead-profile record writes through registers dead at its place; a read record's place is
            # before its row, where the row's own sources are live, and no plan of those places exists
            reads_mode, reads_why = READS_NONE, (
                "the dead profile (no fresh register) writes each record through registers dead at its "
                "place, and it plans no place before a row, so this trace records destination writes "
                "only.")
            if not cp.lv.maxnreg.active:
                reads_why += " Fix: a kernel with registers to spare, or profile 'vector' where the launch allows"
            warnings.append(f"reads {asked_reads!r} fell back to 'none': {reads_why}")
        rslots = _slots.read_slots(facts.texts, [i for i in rows if i in recorded], classify,
                                   reads_mode, skip=jump_tables, arch=arch)
        if address_log and not rslots:
            raise SasstraceError(
                "sasstrace_selection",
                f"the address log records memory rows' addresses, and none of the {len(recorded)} recorded rows "
                "of this function is a memory row whose registers the trace can read")
    if addrmap is not None:
        return _plan_addrmap(cp, kit, addrmap, probes, unmapped, function=function, arch=arch, grid=grid,
                             block=block, scratch=scratch,
                             param_slot=param_slot, keep=keep, warnings=warnings,
                             notes=[n for n in (profile_note, residency_note) if n])
    # a TMA row's map, read beside its coordinates (§3d); an arch with no learned layout reads none
    mslots, map_notes = _slots.map_slots(facts.texts, rslots, kit.profile)
    unread = _map_unread(arch) if mslots else None
    if mslots and kit.held:
        unread = HELD_MAP_UNREAD
    if unread:
        map_notes.update({s.row: unread for s in mslots})
        mslots = []
    if mslots:
        # the map's loads name the kernel's memory descriptor (emit._map_rows)
        desc_off = _map_desc(facts, arch)
        if desc_off is None:
            map_notes.update({s.row: f"the kernel's memory descriptor slot on {arch} is unknown"
                              for s in mslots})
            mslots = []
        else:
            kit = _replace(kit, mem_desc=desc_off)
    slots = slots + rslots + mslots
    reads_info: Dict[str, Any] = {
        "asked": asked_reads, "mode": reads_mode,
        "rows": len({s.row for s in rslots}), "records": len(rslots),
        **({"why": reads_why} if reads_why else {}),
        **({"maps": len(mslots)} if mslots else {}),
        **({"map_notes": {str(r): why for r, why in sorted(map_notes.items())}} if map_notes else {})}
    if rslots:
        by_row: Dict[int, List[Slot]] = {}
        for s in rslots:
            by_row.setdefault(s.row, []).append(s)
        # the rows whose reads give an exact address, counted as the document's rows show them
        reads_info["addresses"] = sum(1 for r, rs in by_row.items()
                                      if "address" in address_entry(facts.texts[r], rs, arch))
    if reads_mode == READS_ADDRESS:
        unlogged = unlogged_rows(facts.texts, [i for i in rows if i in recorded], rslots, arch)
        if unlogged:
            i, why = unlogged[0]
            reads_info["unlogged"] = {"rows": len(unlogged), "first": f"row {i} ({facts.raw_texts[i]}): {why}"}
    if kit.ur_desc is not None:
        # sm_80/sm_89: the kit's global ops name the kernel's own descriptor, at the offset
        # ktime's builds read off the words
        try:
            desc_off = _kdriver.kernel_desc_bank(facts, arch)
        except KtimeError as e:
            raise ktime_to_sasstrace(e) from e
        if desc_off is None:
            raise SasstraceError(
                "sasstrace_arch",
                f"on {arch} every global memory op reads a descriptor pair its text does not print, and "
                "the kernel's descriptor offset is unknown here (driver bug: the facts carry no "
                "instruction words)")
        kit = _replace(kit, mem_desc=desc_off)
    profile = kit.profile
    untraced: List[dict] = []
    sites: Dict[Tuple[int, str], _sites.DeadSite] = {}
    spill = None
    if profile == PROFILE_DEAD:
        _planning_step("dead registers and spills")
        slots, sites, untraced, spill = _dead_sites(cp, cubin, slots, function, profile_note, warnings)
    if profile_note:
        warnings.insert(0, profile_note)
    if residency_note:
        warnings.append(residency_note)
    if async_dests.get("captured"):
        cap = async_dests["captured"]
        arrows = ", ".join("%d -> %d" % (c["row"], c["wait"]) for c in cap[:8])
        warnings.append(
            f"{len(cap)} asynchronous row(s) record their destination registers at their wait (row -> "
            f"wait: {arrows}{', ...' if len(cap) > 8 else ''}): the value as of that wait, kind AR")
    warnings.extend(slot_notes[:16])
    if len(slot_notes) > 16:
        warnings.append(f"{len(slot_notes) - 16} more rows recorded as notes only")
    if ring_auto:
        runs, reason = runs_bound(facts, rows, calls=calls, syscalls=syscalls, jump_tables=jump_tables)
        ring_bytes, ring_why = auto_ring(ring_bytes, len(slots), runs, profile=profile, keep=keep,
                                         inline=ring_inline)
        ring_note = ring_words(ring_why, runs, reason)
    else:
        ring_why, ring_note = RING_ASKED, ring_words(RING_ASKED, None, "")
    layout = Layout(ring_bytes=ring_bytes, n_warps=1, profile=profile, keep=keep,
                    table_warps=table_warps_of(grid, block) if warp_table else 0,
                    sm_table=warp_table == "sm")
    if calls:
        warnings.append(
            f"{len(calls)} CALL(s) into a local subroutine: the copy carries its own copy of each "
            "callee, and a row that bakes a CALL's return pc (row(s) "
            f"{sorted(set(calls.values()))[:8]}) records the copy's return pc, not the original's")
    if syscalls:
        warnings.append(
            f"{len(syscalls)} call(s) to a system routine (row(s) {sorted(syscalls)[:8]}: "
            "vprintf from a printf, __assertfail from an assert). Nothing inside the routine is "
            "recorded, nor what it leaves in the registers it may overwrite (every predicate, "
            "and every register but R1, R2, R16..R19, R22 and up, UR36..UR63; vprintf returns "
            f"in R4). The copy's LEPC (row(s) {sorted(syscalls.values())[:8]}) forms the copy's "
            "own return address, so its R20/R21 records hold that address, not the original's")
    if crash and profile in (PROFILE_USTGR, PROFILE_DEAD) and fence == FENCE_NONE:
        # on the B300 a crash kept 1 of 19 ustgr records without a fence, all 19 behind one. A dead
        # record is four separate stores (the lane words, then mask, id and count), so a fault that
        # loses some of them leaves a slot with this record's values under an older lap's id
        fence = "gpu"
        warnings.insert(0, ("crash mode: the ustgr profile's records survive a fault only behind a fence"
                            if profile == PROFILE_USTGR else
                            "crash mode: a dead-profile record is four separate stores, and a fault "
                            "that lost some of them would show its values under an older record's id")
                        + ", so this build fences each record (fence gpu)")
    _planning_step("the copy's rows")
    program = _emit.build_program(facts, kit, layout, slots, arch=arch, grid=grid,
                                  block=block, param_slot=param_slot, rows=rows,
                                  scratch=scratch, calls=calls, syscalls=syscalls,
                                  fence=fence, jump_tables=jump_tables, sites=sites,
                                  spill_bytes=(_spill.frame_bytes(spill.book.slots) if spill else 0))
    budget_clock.left()
    if fence != FENCE_NONE:
        warnings.append(
            f"fence {fence}: each recorded row's records are followed by {'; '.join(FENCE_ROWS[fence])} "
            f"(what nvcc emits for {'__threadfence()' if fence == 'gpu' else '__threadfence_system()'}), "
            "so every record is in memory before the kernel's next instruction runs and a faulting store "
            "stops its warp at the next fence. It also orders the kernel's own memory traffic, which can "
            "hide a race, and the traced warp runs slower")
    if kit.declared_regcount != kit.base_regcount:
        wl = _regs.warp_limits(kit.base_regcount, kit.declared_regcount, arch)
        warnings.append(
            f"the declared register count grows {kit.base_regcount} -> {kit.declared_regcount} "
            f"for {len(kit.fresh_r)} fresh register(s); register-limited warps per SM "
            f"{wl['before']} -> {wl['after']} (both paths pay it)")
    return Prepared(arch=arch, function=function, facts=facts, rows=rows,
                    slots=slots, kit=kit, layout=layout, program=program,
                    grid=tuple(grid), block=tuple(block), profile=profile,
                    warnings=warnings, ur_ceiling=_regs.ur_ceiling(arch),
                    syscalls=dict(syscalls), profile_note=profile_note, fence=fence,
                    async_dests=async_dests, jump_tables=jump_tables, untraced=untraced,
                    spill=(spill.summary() if spill is not None and spill.book.sites else None),
                    reads=reads_info, ring_why=ring_why, ring_note=ring_note)


def _plan_addrmap(cp: CopyPrep, kit: Kit, spec: dict, probes: dict, unmapped: dict, *, function: str,
                  scratch: Tuple[int, int, int],
                  arch: str, grid, block, param_slot: int, keep: str, warnings: List[str],
                  notes: List[str]) -> Prepared:
    """An address map's plan (§3e): the map's granularity from the room the read-back leaves after the
    guard, the header and a status record a warp of the whole grid; the copy, with each probe before its row
    and no record."""
    facts = cp.facts
    if kit.profile != PROFILE_VECTOR:
        raise SasstraceError(
            "sasstrace_no_budget",
            f"an address map's probes take the vector kit's seven fresh registers, and this kernel left the "
            f"{kit.profile} profile ({'; '.join(notes) or 'no register to spare'})")
    desc_off = _map_desc(facts, arch)
    if desc_off is None:
        raise SasstraceError(
            "sasstrace_form",
            f"an address map's probes load and set their bits through the kernel's memory descriptor, and "
            f"this kernel loads none on {arch} (no LDCU.64 URn, c[0x0][off] that a desc[URn] memory op uses)")
    kit = _replace(kit, mem_desc=desc_off)
    buffers = list(spec.get("buffers") or ())
    shared = int(spec.get("shared_bytes") or 0)
    n_warps = grid_warps(grid, block)
    probe = Layout(ring_bytes=RING_MIN_BYTES, n_warps=n_warps, profile=PROFILE_VECTOR)
    room = int(spec["room"]) - probe.rings_off_min
    tma_cap = _addrmap.TMA_CAP if any(p.form.get("tma") for ps in probes.values() for p in ps) else 0
    log2k = _addrmap.choose_log2k(buffers, shared, room, tma_cap=tma_cap)
    amap = _addrmap.AddrMap(tuple(buffers), shared, log2k, tma_cap=tma_cap, arch=arch)
    layout = Layout(ring_bytes=RING_MIN_BYTES, n_warps=n_warps, profile=PROFILE_VECTOR, keep=keep,
                    addrmap_bytes=amap.region_bytes)
    warnings = list(warnings) + list(notes) + list(spec.get("notes") or ())
    if log2k:
        warnings.append(f"the address map's bits each cover k = {amap.k} bytes of a buffer (the read-back "
                        f"budget holds no finer map of these buffers): a range is exact to {amap.k} bytes")
    if any(b.bytes >= 1 << 32 for b in buffers):
        raise SasstraceError("sasstrace_selection", "an address map follows buffers under 4 GiB each")
    _planning_step("the copy's rows")
    program = _emit.build_program(facts, kit, layout, [], arch=arch, grid=grid, block=block,
                                  param_slot=param_slot, rows=cp.reach, scratch=scratch, calls=cp.calls,
                                  syscalls=cp.syscalls, jump_tables=cp.jump_tables, amap=amap, probes=probes)
    budget_clock.left()
    rows_info = {"probed": len(probes), "probes": sum(len(v) for v in probes.values()),
                 "unmapped": {str(r): why for r, why in sorted(unmapped.items())}}
    return Prepared(arch=arch, function=function, facts=facts,
                    rows=cp.reach, slots=[], kit=kit, layout=layout, program=program, grid=tuple(grid),
                    block=tuple(block), profile=PROFILE_VECTOR, warnings=warnings,
                    ur_ceiling=_regs.ur_ceiling(arch), syscalls=dict(cp.syscalls), fence=FENCE_NONE,
                    jump_tables=cp.jump_tables, addrmap=amap, addrmap_rows=rows_info)


def _dead_sites(cp: CopyPrep, cubin: bytes, slots: List[Slot], function: str,
                profile_note: Optional[str], warnings: List[str]):
    """``(slots kept, sites, untraced, spill)`` for the dead profile: each place's scratch from the original
    function's liveness, kept off its subroutines' return addresses; a place with too few dead registers spills live
    ones (``spill``, the plan's ``regsite.spill.SpillPlan``), and the records of a place the spill cannot
    help either are dropped and named. Every recorded row untraced refuses."""
    forbid: List[int] = []
    if cp.calls:
        # a local subroutine's return address is busy wherever it is live, dead or not, as in ktime; the
        # copy never carries a local call beside a system call (_calls_of)
        try:
            forbid = regsite.retaddr_busy(cp.lv, regsite.retaddr_proofs(cp.facts))
        except KtimeError as e:
            raise ktime_to_sasstrace(e) from e
    spill = spill_plan(cubin, function, cp, forbid)
    # Keep the allocation and its retry branch together. The vote before
    # TRY_ALLOC would still be in flight when the register file resizes.
    cfg = cp.facts.cfg
    retry = {r for s in cp.lv.maxnreg.sites if s.op == "TRY_ALLOC"
             for r in range(s.row, cfg.blocks[cfg.block_of[s.row]][1])}
    sites, untraced = _sites.pick(cp.lv, slots, forbid=forbid, spill=spill, retry=retry)
    if spill is not None and spill.book.sites:
        sp = spill.summary()
        warnings.append(
            f"the dead profile spills {sp['registers']} live register(s) at {sp['sites']} place(s) short "
            f"of dead ones: an STL saves each to the thread's stack before the place's records and an LDL "
            f"restores it after them, in the copy only the traced warps run; the stack frame grows "
            f"{sp['frame_before']} -> {sp['frame_after']} bytes for every thread")
        stack = _spill.min_stack_size(cubin, function)
        if stack + sp["bytes"] > _spill.DEFAULT_STACK_BYTES:
            warnings.append(
                f"the spill grows the stack the kernel declares {stack} -> {stack + sp['bytes']} bytes a "
                f"thread, past the {_spill.DEFAULT_STACK_BYTES} bytes a thread's stack gets by default "
                f"(cudaLimitStackSize): the CUDA driver must enlarge it for the launch, and no run here has "
                f"measured that, so a launch that fails, or a trace whose values look wrong, may come from it")
    if not untraced:
        return slots, sites, untraced, spill
    kept = [s for s in slots if _sites.place_of(s) in sites]
    recorded = sorted({s.row for s in slots})
    gone = _sites.untraced_rows(untraced)
    if not kept:
        if retry and all(_sites.place_of(s)[0] in retry for s in slots):
            raise SasstraceError(
                "sasstrace_selection",
                "The selection records only a USETMAXREG.TRY_ALLOC retry loop. "
                "Include a row outside the loop to record its values.")
        raise dead_untraced_refusal(function, len(recorded), untraced, profile_note)
    first_why: Dict[int, str] = {}
    for u in untraced:
        first_why.setdefault(int(u["row"]), u["why"])
    warnings.append(
        f"the dead profile does not trace {len(gone)} of the {len(recorded)} recorded row(s) "
        f"({len(untraced)} record(s)). The untraced list gives each reason.")
    warnings.extend(f"{row_ref(r)} (row {r}) is not traced: {first_why[r]}"
                    for r in gone[:UNTRACED_NAMED])
    if len(gone) > UNTRACED_NAMED:
        warnings.append(f"{len(gone) - UNTRACED_NAMED} more rows not traced")
    return kept, sites, untraced, spill


def spill_plan(cubin: bytes, function: str, cp: CopyPrep, forbid) -> _spill.SpillPlan:
    """The dead profile's spill fallback (``regsite.spill``): ktime's own spill facts
    (``spill_facts_of``: F, the kernel's frame read off the cubin, and the rows only a CALL reaches; an
    unreadable frame spills nowhere, and each short place says why), and the keep-outs of a scheduled
    caller, made the first time a place runs short. The waived pairs' windows are read only where a waiver
    may arm, and SASS trace's own builds arm none (``build_planned``'s ``waive_pristine`` is ktime's dual
    stage), so none is kept out."""
    facts = cp.facts
    try:
        sf = _kdriver.shardplan.spill_facts_of(cubin, function, facts, facts.arch, on=True)
    except KtimeError as e:
        sf = _spill.SpillFacts(frame=0, windows_read=False, why_off=str(e).split(". Fix")[0])
    succ = _kdriver.reuse_successors(facts)

    def keep_out():
        return _spill.keep_out(cp.lv, sf, ctrl=facts.ctrl, live=regsite.sb_live(facts.texts, facts.ctrl, succ),
                               banned=regsite.depbar_indices(facts.texts), succ=succ, forbid=forbid,
                               scheduled=True)
    return _spill.SpillPlan(keep_out, _spill.Book(), on=True, frame=sf.frame)


def function_texts(cubin: bytes, function: str) -> Optional[List[str]]:
    """The function's rows, for a request-time check; None when the decode refuses."""
    from ..nvtools import DisasmError
    try:
        return list(_kplan.function_rows(cubin, function).texts)
    except (KtimeError, DisasmError):
        return None


@dataclass
class SasstraceBuild:
    arch: str
    function: str
    cubin: bytes
    cubin_path: str
    param_offset: int
    kit: Kit
    ring_bytes: int
    profile: str
    slots: List[Slot]
    facts: Any
    grid: tuple
    block: tuple
    identity: dict
    pc_map: Dict[int, int]
    new_pcs: List[int]
    n_prologue: int
    warnings: List[str] = field(default_factory=list)
    fence: str = FENCE_NONE
    plan_summary: Dict[str, Any] = field(default_factory=dict)
    waived_pristine: List[dict] = field(default_factory=list)
    origins: List[str] = field(default_factory=list)
    # the applied function's row of each copy row, in program.copy_origin's order (pads left out)
    copy_at: List[int] = field(default_factory=list)
    # the dead profile's untraced records, {row, kind, reg, why} (Prepared.untraced)
    untraced: List[dict] = field(default_factory=list)
    # the dead profile's spill (Prepared.spill), None when no place spilled
    spill: Optional[dict] = None
    # what the read records hold (Prepared.reads)
    reads: Dict[str, Any] = field(default_factory=dict)
    # which records a full ring keeps (model.KEEPS); a build stored before keep existed rolled over
    keep: str = KEEP_NEWEST
    # how the ring was chosen (Prepared.ring_why, ring_note)
    ring_why: str = RING_ASKED
    ring_note: str = ""
    # the grid's warps when the prologue reads a header entry a warp (a set of warps), else 0
    table_warps: int = 0
    # the prologue of a set by SM (model.Layout.sm_header)
    sm_table: bool = False
    # {shipped row: slot mask} of the .reuse flags apply-project's own check cleared (ktime
    # driver.stated_reuse), which an untimed block's original rows may lack (blocks.original_body_gate)
    reuse_stated: Dict[int, int] = field(default_factory=dict)
    # an address map's build (Prepared.addrmap, addrmap_rows): every warp runs it, and it records no slot
    addrmap: Optional[_addrmap.AddrMap] = None
    addrmap_rows: Dict[str, Any] = field(default_factory=dict)

    def rows_table(self) -> List[dict]:
        """The static row table: one entry per recorded original row, its read slots first (they run
        before the row, §3b). A row with read records and an exact address form carries ``address``, the
        recipe the page computes each lane's address from; one without carries ``address_note``."""
        by_row: Dict[int, List[Slot]] = {}
        for s in self.slots:
            by_row.setdefault(s.row, []).append(s)
        out = []
        for i in sorted(by_row):
            ss = sorted(by_row[i], key=lambda s: not s.is_read)
            entry = {"idx": i, "pc": int(self.facts.addrs[i]),
                     "sass": self.facts.raw_texts[i],
                     "line": self.facts.lines[i],
                     "slots": [{"kind": KIND_NAMES[s.kind], "reg": s.reg,
                                "id": s.id, **({"when": "before"} if s.is_read else {}),
                                **({"note": s.note} if s.note else {}),
                                **({"wait": s.at[0], "at": s.at[1],
                                    "wait_pc": int(self.facts.addrs[s.at[0]])}
                                   if s.at else {})}
                               for s in ss]}
            entry.update(address_entry(self.facts.texts[i], [s for s in ss if s.is_read], self.arch))
            entry.update(self.tma_entry(i, ss))
            out.append(entry)
        return out

    def tma_entry(self, i: int, ss: Sequence[Slot]) -> Dict[str, Any]:
        """A TMA row's ``{"tma": form}`` when its map is recorded (slots.tma_form: the page decodes the map
        and the bytes moved from it), ``{"tma_note": why}`` when it is not, else ``{}`` (§3d)."""
        if any(s.kind == KIND_MAP for s in ss):
            form, _why = _slots.tma_form(self.facts.texts[i], [s.name for s in ss if s.is_read])
            if form is not None:
                return {"tma": form}
        why = ((self.reads or {}).get("map_notes") or {}).get(str(i))
        return {"tma_note": why} if why else {}


# The arches where a traced run carried map records and decoded every copy exactly (docs/SASS_TRACE.md §3d):
# tma_ring's 16 loads on an RTX PRO 6000 (sm_120a), an H100 (sm_90a), a B200 (sm_100a) and a B300 (sm_103a).
# An arch whose layout is learned later reads no map until a run checks its record there, so a
# trace that ran before still runs.
MAP_RECORD_CHECKED = frozenset({"sm_90a", "sm_100a", "sm_103a", "sm_120a"})


# The map's loads name the kernel's memory descriptor in a uniform pair (emit._map_rows), and the held kit's
# copy writes no UR but its count.
HELD_MAP_UNREAD = ("the map is not read: its loads take the kernel's memory descriptor in a pair of uniform "
                   "registers, and the kernel leaves too few unnamed for the trace's full set, which reads maps "
                   "(two even pairs and one more)")


def _held_note(kit: Kit) -> str:
    """What the held kit costs and leaves out, in the plan's warnings."""
    return (f"the kernel leaves too few uniform registers unnamed for the vector profile's full set (two even "
            f"pairs and one more), so the trace holds one, UR{kit.ur_count}, which no kernel row names, for its "
            f"record count, and writes no other in the copy: a uniform register is the whole warp's, so a path "
            f"the warp diverged onto may hold a value in any the kernel names. The ring base, each slot's "
            f"address and each lane mask live in {len(kit.fresh_r)} fresh vector registers (the full set takes "
            f"7), a row under a uniform predicate votes through P0, saved and given back, and no tensor map is "
            f"read")


def _map_unread(arch: str) -> Optional[str]:
    """Why no TMA row's map is read on ``arch``, else None."""
    if not _tensormap.words_read(arch):
        return f"no tensor-map layout was learned for {arch}"
    if arch not in MAP_RECORD_CHECKED:
        return f"the map is not read on {arch}: no GPU run has checked its record there"
    return None


# ptxas's default memory descriptor slot on sm_90a, for a kernel whose own rows load none: `ULDC.64 UR4,
# c[0x0][0x208]` before a generic load of a tensor map's address (nvcc 13.5, the lane's param_generic probe),
# the slot Inline SASS's measured table holds. ktime's default table has no sm_90a entry (cfgfacts.py).
_MAP_DESC_SM90A = 0x208


def _map_desc(facts, arch: str) -> Optional[int]:
    """The c[0x0] offset of the descriptor a TMA row's map record loads under: the kernel's own, else the
    arch's default slot, else None."""
    try:
        got = _kdriver.kernel_desc_bank(facts, arch)
    except KtimeError:
        return None
    if got is None and arch == "sm_90a":
        return _MAP_DESC_SM90A
    return got


def unlogged_rows(texts: Sequence[str], rows: Sequence[int], rslots: Sequence[Slot],
                  arch: Optional[str]) -> List[Tuple[int, str]]:
    """The address log's memory rows that record nothing, each with why, in row order (§3f): the log has a
    line only for an execution whose address registers a record holds, so these rows' executions have none
    and the document names them. A row whose
    address reads no register (``STS [RZ+0x400], R0``) has nothing to record; another the trace records none
    of the registers of (an asynchronous row, or one whose reads it cannot read)."""
    held = {s.row for s in rslots}
    out: List[Tuple[int, str]] = []
    for i in rows:
        text = texts[i]
        if i in held or _slots.root_of(text) not in _slots.MEMORY_ROOTS or _slots.guard_of(text).kind == "never":
            continue
        form, _why = _slots.address_form(text, set(), arch)
        forms = [form, *(form.get("more") or ())] if form is not None else []
        if forms and not any(f.get("regs") for f in forms) and "size" not in form:
            out.append((i, f"its address {form['operand']} reads no register, so the log has nothing to record"))
        else:
            out.append((i, "the trace records none of its address registers"))
    return out


def address_entry(text: str, reads: Sequence[Slot], arch: Optional[str]) -> Dict[str, Any]:
    """``{"address": form}`` when the row's read records hold every register its exact address form reads,
    ``{"address_note": why}`` for a memory row they do not, else ``{}`` (§3b). A row with a second address
    (``form["more"]``) keeps each address whose registers are held, and notes the one that is not."""
    if not reads:
        return {}
    held = {s.name for s in reads}
    form, why = _slots.address_form(text, held, arch)
    if form is None:
        return {"address_note": why} if why else {}
    kept, notes = [], list(form.get("notes", ()))
    for f in [form, *form.get("more", ())]:
        missing = [r for r in f["regs"] if r not in held]
        if missing:
            notes.append(f"the address {f['operand']} reads {', '.join(missing)}, which no read record holds"
                         + (" (reads 'all' records a predicate)" if any(m.startswith("P") for m in missing) else "")
                         + ": its registers are shown, no address")
        else:
            kept.append({k: v for k, v in f.items() if k not in ("more", "notes")})
    if not kept:
        return {"address_note": "; ".join(notes)}
    return {"address": {**kept[0], **({"more": kept[1:]} if kept[1:] else {})},
            **({"address_note": "; ".join(notes)} if notes else {})}


# apply-project's pad line (kernelbox sassedit/noppad.report_line)
NOP_PADS_TAG = "sched-nop-pads@1"


def nop_pads(apply_out: str, function: str) -> List[int]:
    """The rows apply-project added as NOP pads to ``function`` (for a floor the free rows
    cannot hold, such as a copied HMMA read 28 cycles after issue). A malformed or repeated line refuses:
    the copy's rows are accounted for from this list, never guessed from texts."""
    found = None
    for line in (apply_out or "").splitlines():
        if not line.startswith(NOP_PADS_TAG + " "):
            continue
        try:
            rec = json.loads(line[len(NOP_PADS_TAG) + 1:])
            kernel, rows = rec["kernel"], rec["rows"]
            if not isinstance(kernel, str) or not isinstance(rows, list) or any(
                    type(r) is not int or r < 0 for r in rows) or len(set(rows)) != len(rows):
                raise ValueError("kernel must be a string and rows distinct "
                                 "non-negative integers")
        except (ValueError, KeyError, TypeError) as e:
            raise SasstraceError(
                "sasstrace_identity_gate",
                f"apply-project printed a malformed {NOP_PADS_TAG} line ({e}): "
                f"{line[:200]!r}") from e
        if kernel != function:
            continue
        if found is not None:
            raise SasstraceError(
                "sasstrace_identity_gate",
                f"apply-project printed two {NOP_PADS_TAG} lines for {function}")
        found = rows
    return sorted(set(found or ()))


AUDIT_TAG = "sched-audit@1"


def audit_findings(apply_out: str, function: str) -> Optional[dict]:
    """``{"findings", "rows"}`` of apply-project's exact-audit line for ``function``, or None. Read for a
    warning only, so an unreadable line is None."""
    for line in (apply_out or "").splitlines():
        if not line.startswith(AUDIT_TAG + " "):
            continue
        try:
            rec = json.loads(line[len(AUDIT_TAG) + 1:])
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("kernel") == function \
                and isinstance(rec.get("findings"), int):
            if rec.get("error"):
                return {"findings": rec["findings"],
                        "rows": list(rec.get("rows") or []),
                        "error": str(rec["error"])}
            if rec["findings"]:
                return {"findings": rec["findings"], "rows": list(rec.get("rows") or [])}
    return None


def copy_rows_at(origins: Sequence[str], pads, n_prologue: int) -> List[int]:
    """The applied function's row of each copy row, in the program's copy order: the rows the
    build inserted ("new") but the scheduler's NOP pads (check_nop_pads), past the prologue's."""
    return [i for i, o in enumerate(origins) if o == "new" and i not in pads][n_prologue:]


def check_nop_pads(pads: Sequence[int], origins: List[str],
                   texts: Optional[Sequence[str]], n_prologue: int) -> frozenset:
    """The pads as a set, after checking each is an inserted ``NOP`` row after the prologue."""
    new_rank = {j: k for k, j in enumerate(i for i, o in enumerate(origins) if o == "new")}
    for r in pads:
        if not 0 <= r < len(origins) or origins[r] != "new":
            raise SasstraceError(
                "sasstrace_identity_gate",
                f"apply-project lists row {r} as a NOP pad, but it is not a row the build "
                f"inserted (origin {origins[r] if 0 <= r < len(origins) else 'out of range'})")
        if texts is not None and " ".join(str(texts[r]).split()).rstrip(" ;") != "NOP":
            raise SasstraceError(
                "sasstrace_identity_gate",
                f"apply-project lists row {r} as a NOP pad, but it reads {str(texts[r]).strip()!r}")
        if new_rank[r] < n_prologue:
            raise SasstraceError(
                "sasstrace_identity_gate",
                f"apply-project lists row {r} as a NOP pad inside the prologue, whose rows are pinned")
    return frozenset(pads)


def _check_pinned(got, want: dict, row: str) -> None:
    if (got[0], got[2], got[3], got[4]) != (want["stall"], want["wr_barrier"],
                                            want["rd_barrier"], want["wait_mask"]):
        raise SasstraceError("sasstrace_control_law",
                             f"{row} came back with control {got[:5]}, pinned {want}")


def _control_law_gate(prepared: Prepared, pf,
                      origins: Optional[List[str]],
                      pads: frozenset = frozenset()) -> None:
    """The pinned prologue and copy rows came back pinned (the scheduler does not touch a row inserted
    with a control word); without row origins they cannot be found, so the build refuses."""
    n_pro = prepared.program.n_prologue
    if origins is None:
        raise SasstraceError(
            "sasstrace_control_law",
            "the applied program carries no row origins (see the warnings), "
            "so the pinned control words cannot be checked")
    new_rows = [i for i, o in enumerate(origins) if o == "new" and i not in pads]
    pro = new_rows[:n_pro]
    if len(pro) != n_pro or pro != list(range(n_pro)):
        raise SasstraceError(
            "sasstrace_control_law",
            f"the prologue's {n_pro} rows are not the first {n_pro} inserted "
            f"rows of the applied program (got {pro[:4]}...)")
    ctrl = pf.ctrl
    ob = prepared.program.orig_branch
    if ctrl[ob - 1][4] != 0x3f or ctrl[n_pro - 2][4] != 0x3f:
        raise SasstraceError(
            "sasstrace_control_law",
            f"a prologue drain lost its wait mask: row {ob - 1} waits {ctrl[ob - 1][4]:#x}, "
            f"row {n_pro - 2} waits {ctrl[n_pro - 2][4]:#x} (both must be 0x3f)")
    for k in range(n_pro):
        want = prepared.program.prologue[k].control
        if want is None:
            continue
        got = ctrl[k]
        _check_pinned(got, want, f"prologue row {k} ({pf.texts[k].strip()!r})")
    copy_rows = new_rows[n_pro:]
    if len(copy_rows) != len(prepared.program.copy):
        raise SasstraceError(
            "sasstrace_control_law",
            f"the copy has {len(prepared.program.copy)} rows, the applied program "
            f"{len(copy_rows)} inserted rows after the prologue")
    _ur_address_gate(prepared, pf, copy_rows)
    for k, row in enumerate(prepared.program.copy):
        want = row.control
        if want is None:
            continue
        i = copy_rows[k]
        got = ctrl[i]
        if getattr(row, "floor", False):
            if got[0] < want["stall"]:
                raise SasstraceError(
                    "sasstrace_control_law",
                    f"copy row {k} ({pf.texts[i].strip()!r}) came back with stall "
                    f"{got[0]}, below its floor {want['stall']}")
            continue
        _check_pinned(got, want, f"copy row {k} ({pf.texts[i].strip()!r})")
    # read from the artifact: the pin is the request, this is what shipped
    for k, i in enumerate(copy_rows):
        text = pf.texts[i].strip()
        if text.startswith("WARPGROUP.DEPBAR") and ctrl[i][0] < _emit.WG_WAIT_STALL_FLOOR:
            raise SasstraceError(
                "sasstrace_control_law",
                f"copy row {k} ({text!r}) came back with stall {ctrl[i][0]}, below the "
                f"{_emit.WG_WAIT_STALL_FLOOR} ptxas never goes under after a warpgroup "
                "wait (emit.WG_WAIT_STALL_FLOOR): the value read after it could be stale")
    # a uniform store reads its operands late, so it arms a read barrier the next overwriting row waits on;
    # its immediate offset needs bit 5 (the encoding the oracle accepts)
    for k, i in enumerate(copy_rows):
        text = pf.texts[i].strip()
        if not text.startswith("USTGR"):
            continue
        got = ctrl[i]
        if not 0 <= got[3] < 6:
            raise SasstraceError(
                "sasstrace_control_law",
                f"copy row {k} ({text!r}) arms no read barrier (rd {got[3]}): "
                f"its late uniform reads could see the next record's values")
        m = re.search(r"\+(0x[0-9a-f]+)\]", text)
        if m and not int(m.group(1), 16) & 0x20:
            raise SasstraceError(
                "sasstrace_control_law",
                f"copy row {k} ({text!r}): the USTGR immediate lacks bit 5")
        nxt = pf.texts[i + 1].strip() if i + 1 < len(pf.texts) else ""
        if not nxt.startswith("USTGR") and not (ctrl[i + 1][4] >> got[3]) & 1:
            raise SasstraceError(
                "sasstrace_control_law",
                f"copy row {k + 1} ({nxt!r}) after the last USTGR does not wait "
                f"on its read barrier {got[3]} (wait {ctrl[i + 1][4]:#x})")


# memory roots whose bracketed operand is an address (docs/SASS_TRACE.md §5)
_MEM_ROOTS = frozenset({"LDG", "STG", "LD", "ST", "LDS", "STS", "LDL", "STL", "ATOM", "ATOMG",
                        "ATOMS", "RED", "REDG", "LDGSTS"})
_DESC_OPERAND = re.compile(r"\bdesc\[[^\]]*\]")
_UR_IN_ADDRESS = re.compile(r"\[[^\]]*\bUR(\d+)\b[^\]]*\]")


def ur_address(text: str) -> Optional[int]:
    """The uniform register a memory row reads as (part of) its address, else None. USTGR is a uniform
    store (its UR address is paced by its own pinned law, §5), and sm_103a's and sm_8x's ``desc[URx]`` is
    the memory descriptor, not an address."""
    body = text.split(None, 1)[1] if text.lstrip().startswith("@") else text
    root = (body.split(None, 1) or [""])[0].split(".")[0]
    if root not in _MEM_ROOTS:
        return None
    m = _UR_IN_ADDRESS.search(_DESC_OPERAND.sub("", body))
    return int(m.group(1)) if m else None


def _ur_address_gate(prepared: Prepared, pf, copy_rows: List[int]) -> None:
    """No memory row the copy inserts reads a uniform register as its address: on B300 such a store read
    the register stale 7 cycles after a uniform ALU write, and the scheduler's floor is 6."""
    for k, i in enumerate(copy_rows):
        if prepared.program.copy_origin[k] is not None:
            continue
        ur = ur_address(pf.texts[i])
        if ur is not None:
            raise SasstraceError(
                "sasstrace_control_law",
                f"copy row {k} ({pf.texts[i].strip()!r}) is an inserted memory row whose address "
                f"reads UR{ur}: a vector memory row reads a uniform address fresh only 8 cycles "
                f"after its write, above the scheduler's floor of 6, so the copy's rows "
                f"address through R registers only")


def _dead_gate(prepared: Prepared, pf, origins: List[str], pads: frozenset, arch: str) -> dict:
    """The dead profile's scratch is dead in the program that ships: the applied function's liveness,
    rebuilt, has none of a place's scratch registers live after its last record row, so no path reads
    one before writing it again. A spilled victim, live there by design, is saved before the place's
    records and restored after them with no read of the saved value in between (``_spill_gate``).
    Returns the identity's ``dead_gate`` record."""
    program, facts = prepared.program, prepared.facts
    if prepared.profile != PROFILE_DEAD:
        return {}
    new_rows = [j for j, o in enumerate(origins) if o == "new" and j not in pads]
    copy_rows = new_rows[program.n_prologue:]
    if len(copy_rows) != len(program.copy):
        raise SasstraceError(
            "sasstrace_dead_gate",
            f"the copy has {len(program.copy)} rows, the applied program {len(copy_rows)} "
            "inserted rows after the prologue, so the records' scratch cannot be found")
    # the system calls of the applied program (both bodies'), which the liveness reads through the ABI
    sys_rows = set(prepared.syscalls or ())
    base_of = {int(a): i for i, a in enumerate(facts.addrs)}
    abi = {j for j, o in enumerate(origins) if o != "new" and base_of.get(int(o, 16)) in sys_rows}
    abi |= {j for k, j in enumerate(copy_rows) if program.copy_origin[k] in sys_rows}
    try:
        lv = _function_liveness(pf, arch, dict.fromkeys(sorted(abi)))
    except (KtimeError, RuntimeError) as e:
        raise SasstraceError(
            "sasstrace_dead_gate",
            f"the applied function's liveness could not be rebuilt ({type(e).__name__}: {e}), so "
            "the dead profile's scratch cannot be shown dead where it ships") from e
    pm, live_out = lv._prog_mod, lv.liveness.live_out
    spilled = _spill_gate(program, pf, lv, copy_rows, pads)
    for place, (_k0, k1, regs) in sorted(program.dead_spans.items()):
        j = copy_rows[k1]
        if lv.maxnreg.active:
            # The allocation is constant throughout one record. Recheck the
            # limit on the applied CFG, including any spilled registers.
            top = lv.maxnreg.r_top(lv.maxnreg.row_cap[j])
            if top is not None and any(r > top for r in regs):
                raise SasstraceError(
                    "sasstrace_dead_gate",
                    f"the record at {row_ref(place[0])} uses a register above R{top}, "
                    f"the setmaxnreg limit at applied row {j}")
        live = [r for r in regs if (int(live_out[j]) >> pm.unit_of(f"R{r}")) & 1]
        if live:
            raise SasstraceError(
                "sasstrace_dead_gate",
                f"the records the copy writes at {row_ref(place[0])} ({place[1]}) leave "
                f"{', '.join(f'R{r}' for r in live)} live after their last row (applied row {j}, "
                f"{pf.texts[j].strip()!r}): a later row reads the value a record wrote there, so "
                "the trace would change what the kernel computes (the dead-register pick is wrong)",
                detail={"row": place[0], "pos": place[1], "live": live, "applied_row": j})
    return {"places": len(program.dead_spans),
            "registers": sum(len(v[2]) for v in program.dead_spans.values()),
            **({"spilled": spilled} if spilled else {})}


# nvdisasm's spelling of the spill's rows (regsite.spill.stl_text, ldl_text), its address read with
# regsite.spill.ADDRESS_RE: [R1+-0x10]
_STL_ROW = re.compile(rf"^STL\s+{_spill.ADDRESS_RE}\s*,\s*R(\d+)\s*;?$")
_LDL_ROW = re.compile(rf"^LDL\s+R(\d+)\s*,\s*{_spill.ADDRESS_RE}\s*;?$")
# any store to local memory, guarded or not: its width modifiers and its address
_LOCAL_STORE = re.compile(r"^(?:@!?U?P(?:T|\d)\s+)?STL((?:\.[A-Z0-9]+)*)\s+(\[[^\]]*\])")
_LOCAL_STORE_BYTES = {"": 4, ".U8": 1, ".S8": 1, ".U16": 2, ".S16": 2, ".32": 4, ".64": 8, ".128": 16}
# The rows that can transfer control: a branch, an exit, a call, a return, a trap, and the convergence
# rows (BSSY, BSYNC, WARPSYNC). None may sit in a spill's window, so its LDL runs on every path its STL does.
_CONTROL_ROOTS = _kliveness.CF_ROOTS | {"BRXU", "JMXU", "JCAL", "BSSY", "WARPSYNC", "BPT", "RTT"}


def _spill_gate(program: _emit.Program, pf, lv, copy_rows: List[int], pads: frozenset) -> int:
    """Each spilled victim of the program that ships keeps its value (ktime's spill, in the dead profile): the
    applied row at its STL saves it to its frame slot ``[R1 - S + 4k]``, the one at its LDL loads that slot
    back into it, the STL comes before the place's first record row and the LDL after its last, every row
    between them is a row of ours (a scheduler NOP pad included), none writes R1 or stores to local memory
    over the slot's 4 bytes, and the victim is dead right after the STL, so no row reads the saved value
    before a record writes it. The restore runs on every path the save does: no row from the STL to the LDL
    transfers control, and no branch lands after the STL, up to the LDL. The control words that ship order
    the rows around them (``_spill_bars``). Returns how many victims it checked."""
    spills = getattr(program, "spills", None) or {}
    if not spills:
        return 0
    pm, live_out = lv._prog_mod, lv.liveness.live_out
    index = {j: k for k, j in enumerate(copy_rows)}
    r1 = 1 << pm.unit_of("R1")
    nbytes = int(getattr(program, "spill_bytes", 0))
    entered = _entered_rows(lv, pf)
    checked = 0
    for place, victims in sorted(spills.items()):
        k0, k1, _regs = program.dead_spans[place]
        at = f"{row_ref(place[0])} ({place[1]})"
        for reg, slot, ks, kl in victims:
            def refuse(why: str, j: Optional[int] = None) -> SasstraceError:
                return SasstraceError(
                    "sasstrace_dead_gate",
                    f"the records the copy writes at {at} spill R{reg}, and {why}"
                    + (f" (applied row {j}, {pf.texts[j].strip()!r})" if j is not None else "")
                    + ": the kernel would read a value a record wrote there, so the trace would change "
                    "what it computes", detail={"row": place[0], "pos": place[1], "spill": reg,
                                                "applied_row": j})
            try:
                off = _spill.offset(nbytes, slot)
            except KtimeError as e:
                raise refuse(f"its frame slot lies outside the {nbytes} bytes the frame grows by ({e})") \
                    from e
            if not ks < k0 <= k1 < kl:
                raise refuse("its STL and LDL do not enclose the place's records")
            js, jl = copy_rows[ks], copy_rows[kl]
            m = _STL_ROW.match(pf.texts[js].strip())
            if not m or int(m.group(2)) != reg or int(m.group(1) or "0", 16) != off:
                raise refuse(f"no STL saves it to [R1{off:+#x}] before them", js)
            m = _LDL_ROW.match(pf.texts[jl].strip())
            if not m or int(m.group(1)) != reg or int(m.group(2) or "0", 16) != off:
                raise refuse(f"no LDL loads it back from [R1{off:+#x}] after them", jl)
            for j in range(js, jl + 1):
                if lv.program.insts[j].root in _CONTROL_ROOTS:
                    raise refuse("a row from its STL to its LDL can transfer control, so a path may "
                                 "skip the LDL", j)
                if j > js and j in entered:
                    raise refuse("a branch lands between its STL and its LDL, so a path may reach the "
                                 "LDL without the STL", j)
                if j in (js, jl) or j in pads:
                    continue
                if j not in index or program.copy_origin[index[j]] is not None:
                    raise refuse("a row of the kernel sits between its STL and its LDL", j)
                if lv.writes_at(j) & r1:
                    raise refuse("a row between its STL and its LDL writes R1, the slot's base", j)
                why = _overwrites(pf.texts[j], off)
                if why:
                    raise refuse(f"a row between its STL and its LDL {why}", j)
            if (int(live_out[js]) >> pm.unit_of(f"R{reg}")) & 1:
                raise refuse("a row reads the saved value between its STL and its LDL", js)
            bad = _spill_bars(pf, lv, js, jl, reg)
            if bad is not None:
                raise refuse(*bad)
            checked += 1
    return checked


def _entered_rows(lv, pf) -> frozenset:
    """The applied rows a control transfer lands on: the branch targets of the liveness's CFG and, with a
    local call, each callee's entry and each return row (``pf.cfg_calls``, which carries those edges)."""
    rows = set(lv.branch_targets)
    calls = getattr(pf, "cfg_calls", None)
    if calls is not None:
        for b, preds in calls.pred.items():
            if any(not (p == b - 1 and k in ("ft", "brft", "sys")) for p, k in preds):
                rows.add(calls.blocks[b][0])
    return frozenset(rows)


def _overwrites(text: str, off: int) -> Optional[str]:
    """Why ``text`` may overwrite the 4 bytes of the slot at ``[R1 + off]``, or None: a store to local memory
    whose bytes overlap them, or one whose width or address the gate cannot bound."""
    m = _LOCAL_STORE.match(text.strip())
    if not m:
        return None
    width = _LOCAL_STORE_BYTES.get(m.group(1))
    a = re.fullmatch(_spill.ADDRESS_RE, m.group(2))
    if width is None or a is None:
        return "stores to local memory at a width or an address the gate cannot bound"
    lo = int(a.group(1) or "0", 16)
    if lo < off + _spill.SLOT_BYTES and off < lo + width:
        return f"stores {width} byte(s) to [R1{lo:+#x}], over its slot [R1{off:+#x}]"
    return None


def _spill_bars(pf, lv, js: int, jl: int, reg: int) -> Optional[Tuple[str, int]]:
    """An independent check of the control words the scheduler of record set on a victim's STL and LDL:
    the STL arms a read barrier that the next write of the register waits on (at the latest the LDL, which
    writes it), and the LDL arms a write barrier that every path waits on by the next row that reads or
    writes the register. ``(why, applied row)`` when one does not hold, else None."""
    ctrl, bit = pf.ctrl, 1 << lv._prog_mod.unit_of(f"R{reg}")
    rb, wb = int(ctrl[js][3]), int(ctrl[jl][2])
    if not 0 <= rb < 6:
        return "its STL arms no read barrier, so a later write may land before the store reads it", js
    waited, j = 0, js + 1
    while True:
        waited |= int(ctrl[j][4])
        if j == jl or lv.writes_at(j) & bit:
            break
        j += 1
    if not waited >> rb & 1:
        return f"the next write of it does not wait on its STL's read barrier SB{rb}", j
    if not 0 <= wb < 6:
        return "its LDL arms no write barrier, so a later row may read it before the load lands", jl
    cfg, seen, todo = lv.cfg, set(), [jl + 1]
    while todo:
        j = todo.pop()
        while j < lv.n and j not in seen:
            seen.add(j)
            if int(ctrl[j][4]) >> wb & 1:
                break
            if (lv.reads_at(j) | lv.writes_at(j)) & bit:
                return f"a row reads or writes it before waiting on its LDL's write barrier SB{wb}", j
            b = cfg.block_of[j]
            if j == cfg.blocks[b][1] - 1:
                todo.extend(cfg.blocks[t][0] for t, _k in cfg.succ.get(b, ()))
                break
            j += 1
    return None


# bits 105..127 are the control word the scheduler writes
INSN_MASK = (1 << 105) - 1
# Where a row keeps the one field the copy may change: ((lsb, width) spans, low first), signed, unit.
# Read off nvcc 13.4 words on sm_100a/103a/120a: branches keep (target - pc - 16) / 4 over 16..23 and
# 34..81, BSSY over 34..62, MOV a baked return pc in 32..63, LEPC a signed byte displacement over 24..81.
# The assembler's field is taken only when the layout reads the right value out of both words.
_PCREL = (((16, 8), (34, 48)), True, 4)
_FIELDS = {"BRA": _PCREL, "CALL": _PCREL, "RET": _PCREL, "WARPSYNC": _PCREL,
           "BSSY": (((34, 29),), False, 4),
           "MOV": (((32, 32),), False, 1), "IMAD": (((32, 32),), False, 1),
           "LEPC": (((24, 58),), True, 1)}


# Before sm_90, branches keep (target - pc - 16) in signed bytes over 32..81; sm_90a matches Blackwell.
_PCREL_PRE_HOPPER = (((32, 50),), True, 1)
_FIELDS_PRE_HOPPER = dict(_FIELDS, BRA=_PCREL_PRE_HOPPER, CALL=_PCREL_PRE_HOPPER,
                          RET=_PCREL_PRE_HOPPER, WARPSYNC=_PCREL_PRE_HOPPER)


def _fields(arch: Optional[str]) -> dict:
    n = _spell.sm_number(arch)
    return _FIELDS_PRE_HOPPER if n is not None and n < 90 else _FIELDS


def _field_mask(spans) -> int:
    m = 0
    for lsb, width in spans:
        m |= ((1 << width) - 1) << lsb
    return m


def _field_holds(word: int, spans, signed: bool, value: int, unit: int = 4) -> bool:
    if value % unit:
        return False
    v = shift = 0
    for lsb, width in spans:
        v |= ((word >> lsb) & ((1 << width) - 1)) << shift
        shift += width
    if signed and (v >> (shift - 1)) & 1:
        v -= 1 << shift
    return v == value // unit


def copy_word(orig: int, applied: int, root: str,
              retarget: Optional[Tuple[int, int]] = None,
              arch: Optional[str] = None) -> Tuple[int, str]:
    """``(word, how)``: the compiler's instruction bits under the scheduler's control bits, with ``how``
    one of ``same``, ``restored`` or ``unverified``.

    The copy is assembled from text, and words nvdisasm prints alike can differ in hidden bits: a
    re-encoded ``HMMA.16816.F32.BF16`` came back with bits 40..47 and 81 set and the B300 refused it (CUDA
    715). With ``retarget = (orig_value, copy_value)`` the one changed field comes from the assembler;
    when no known layout reads both values the word is ``unverified`` and its caller refuses."""
    if retarget is None:
        word = (orig & INSN_MASK) | (applied & ~INSN_MASK)
        return word, ("same" if word == applied else "restored")
    layout = _fields(arch).get(root)
    d_orig, d_copy = retarget
    if layout is None or not (
            _field_holds(orig, layout[0], layout[1], d_orig, layout[2])
            and _field_holds(applied, layout[0], layout[1], d_copy, layout[2])):
        same = d_orig == d_copy and not (orig ^ applied) & INSN_MASK
        return applied, ("same" if same else "unverified")
    spans, signed, unit = layout
    m = _field_mask(spans)
    word = (orig & INSN_MASK & ~m) | (applied & m) | (applied & ~INSN_MASK)
    return word, ("same" if word == applied else "restored")


def field_moved(orig: int, applied: int, root: str, values: Tuple[int, int],
                arch: Optional[str] = None) -> bool:
    """Do the words differ in nothing but ``root``'s one relocatable field (:data:`_FIELDS`),
    which holds ``values[0]`` in ``orig`` and ``values[1]`` in ``applied``? Every other bit counts,
    the control word's too (ktime/blocks.py's original-body gate)."""
    layout = _fields(arch).get(root)
    if layout is None:
        return False
    spans, signed, unit = layout
    return (not (orig ^ applied) & ~_field_mask(spans)
            and _field_holds(orig, spans, signed, values[0], unit)
            and _field_holds(applied, spans, signed, values[1], unit))


def check_tables_after_restore(dump_dir: str, out_path: str, function: str, origins: List[str]) -> None:
    """Refuse when the words :func:`restore_copy_words` put back leave a .nv.info table of code
    offsets wrong (rsi_core.nvinfo_tables): the apply's own gate judged the assembler's words, and a
    copied row that now holds the compiler's bits may copy an instruction a table lists."""
    from rsi_core import nvinfo_tables as _tables
    try:
        with open(os.path.join(dump_dir, "manifest.json")) as f:
            manifest = json.load(f)
        cdir, stem = next((c["dir"], k["bin"][:-len(".bin")]) for c in manifest.get("cubins", [])
                          for k in c.get("kernels", []) if k.get("name") == function)
        with open(os.path.join(dump_dir, cdir, "cubin.cubin"), "rb") as f:
            before = f.read()
        with open(out_path, "rb") as f:
            after = f.read()
        # the verbatim copies the apply listed with their originals (COPYOF, ktime's dual copy); with
        # no .map there are none to know, and a listed copy then reads as unmarked and refuses
        map_path = os.path.join(dump_dir, cdir, stem + ".map")
        copies = {}
        if os.path.exists(map_path):
            with open(map_path) as f:
                copies = _tables.map_copies(f.read())
        rows = [None if o == "new" else int(o, 16) for o in origins]
        problems = _tables.check_cubin(before, after, {function: rows}, copies_of={function: copies})
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        problems = ["the tables cannot be judged (%s: %s)" % (type(exc).__name__, exc)]
    if problems:
        raise SasstraceError(
            "sasstrace_identity_gate",
            "nvinfo_tables: the copy's restored words would leave the .nv.info tables of code "
            "offsets wrong, so nothing was written: " + "; ".join(problems[:6]))


def restore_copy_words(out_path: str, function: str, facts, program: _emit.Program,
                       origins: List[str], pads: frozenset = frozenset()) -> dict:
    """Rewrite the applied cubin so every copied row carries the compiler's bits; refuse when an original
    row lost any of its own or a copied row moved an unknown field. Runs before the redump, so later gates
    read the final bytes. Returns the identity's ``copy_words`` record."""
    with open(out_path, "rb") as f:
        blob = bytearray(f.read())
    found = _kdriver.elf_section(bytes(blob), f".text.{function}")
    if not found or found[1] != 16 * len(origins):
        raise SasstraceError(
            "sasstrace_identity_gate",
            f"the applied cubin's .text.{function} does not hold the {len(origins)} rows its "
            "workspace lists, so the copy's words cannot be checked against the original rows")
    off = found[0]

    def word(j: int) -> int:
        return int.from_bytes(blob[off + 16 * j:off + 16 * j + 16], "little")

    def put(j: int, w: int) -> None:
        blob[off + 16 * j:off + 16 * j + 16] = w.to_bytes(16, "little")

    row_of_pc = {int(a): i for i, a in enumerate(facts.addrs)}
    pc_of_origin = {int(o, 16): 16 * j for j, o in enumerate(origins) if o != "new"}
    # the body's two relocations: a re-baked return pc, and a moved RET.REL's base
    relocated: Dict[int, Tuple[str, int, int]] = {}
    for k, (old, _new, _kc) in program.rebaked.items():
        b = program.copy_origin[k]
        if old in pc_of_origin:
            relocated[b] = (facts.roots[b], old, pc_of_origin[old])
    for i, t in enumerate(facts.texts):
        base = _slots.ret_rel_base(t, function) if facts.roots[i] == "RET" else None
        pc = pc_of_origin.get(int(facts.addrs[i]))
        if base is not None and pc is not None:
            relocated[i] = ("RET", base - (int(facts.addrs[i]) + 16), base - (pc + 16))
    changed = []
    moved: Dict[str, int] = {}
    dirty = False
    for j, o in enumerate(origins):
        if o == "new":
            continue
        i = row_of_pc.get(int(o, 16))
        if i is None:
            changed.append((j, o))
            continue
        if not (word(j) ^ facts.ics[i]) & INSN_MASK:
            continue
        if i in relocated:
            root, v0, v1 = relocated[i]
            w, how = copy_word(facts.ics[i], word(j), root, (v0, v1), arch=facts.arch)
            if how != "unverified":
                if how == "restored":
                    put(j, w)
                    dirty = True
                moved[root] = moved.get(root, 0) + 1
                continue
        changed.append((j, o))
    if changed:
        j, o = changed[0]
        raise SasstraceError(
            "sasstrace_identity_gate",
            f"{len(changed)} row(s) of the original body do not carry the compiler's instruction bits after "
            f"the edit (first: applied row {j}, origin {o}); the untraced warps must run the original code "
            "byte for byte (a re-baked return pc and a RET.REL's base are the only relocations)")
    new_rows = [j for j, o in enumerate(origins) if o == "new" and j not in pads]
    copy_rows = new_rows[program.n_prologue:]
    if len(copy_rows) != len(program.copy):
        raise SasstraceError(
            "sasstrace_identity_gate",
            f"the copy has {len(program.copy)} rows, the applied program "
            f"{len(copy_rows)} inserted rows after the prologue"
            + (f" and {len(pads)} NOP pad(s)" if pads else ""))
    addr_to_row = {int(a): i for i, a in enumerate(facts.addrs)}
    restored: Dict[str, int] = {}
    unverified: List[str] = []
    n_rows = 0
    for k, j in enumerate(copy_rows):
        i = program.copy_origin[k]
        if i is None:
            continue
        n_rows += 1
        retarget = None
        a = _emit._target_addr(facts.texts[i])
        if a is not None:
            t = program.copy_first[addr_to_row[a]]
            retarget = (a - (int(facts.addrs[i]) + 16), (copy_rows[t] - j - 1) * 16)
        elif k in program.ret_bases:
            b = program.ret_bases[k]
            retarget = (b - (int(facts.addrs[i]) + 16), b - (16 * j + 16))
        elif k in program.rebaked:
            old, new, kc = program.rebaked[k]
            if 16 * (copy_rows[kc] + 1) != new:
                raise SasstraceError(
                    "sasstrace_identity_gate",
                    f"copy row {k} ({facts.texts[i].strip()!r}) bakes the return pc 0x{new:x}, but the "
                    f"copied CALL it returns from sits at pc 0x{16 * copy_rows[kc]:x} in the applied program")
            retarget = (old, new)
        root = facts.roots[i]
        w, how = copy_word(facts.ics[i], word(j), root, retarget, arch=facts.arch)
        if how == "restored":
            put(j, w)
            dirty = True
            restored[root] = restored.get(root, 0) + 1
        elif how == "unverified":
            unverified.append(f"row {i} ({facts.texts[i].strip()!r})")
    if unverified:
        raise SasstraceError(
            "sasstrace_identity_gate",
            f"{len(unverified)} copied row(s) moved a field that no known layout reads in both the "
            f"compiler's word and the assembler's (first: {'; '.join(unverified[:3])}), so their other "
            "instruction bits cannot be checked against the compiler's, and the copy would run bits the "
            "base kernel never ran. Fix: teach sasstrace.driver._FIELDS where this root keeps the field",
            detail={"rows": unverified[:16]})
    if dirty:
        with open(out_path, "wb") as f:
            f.write(bytes(blob))
    return {"rows": n_rows, "restored": sum(restored.values()),
            "restored_roots": dict(sorted(restored.items())),
            "relocated": dict(sorted(moved.items()))}


@budget_clock.bounded
@stages.span("sasstrace_build")
def build_instrumented(cubin: bytes, function: str, *, arch: str, grid, block,
                       workdir: str, ring_bytes: Optional[int] = None,
                       profile: str = PROFILE_AUTO,
                       rows_range: Optional[Tuple[int, int]] = None,
                       keep_work: bool = False, deadline=None,
                       cooperative: bool = False,
                       num_sms: Optional[int] = None,
                       fence: str = FENCE_NONE, crash: bool = False,
                       reads: Optional[str] = None, keep: Optional[str] = None,
                       row_spans: Optional[Sequence[Tuple[int, int]]] = None,
                       ring_auto: bool = False, ring_inline: Optional[int] = None,
                       warp_table=False, addrmap: Optional[dict] = None,
                       address_log: bool = False) -> SasstraceBuild:
    """The whole host-side build. A refusal of a build ``auto`` moved to ustgr carries why it moved.
    ``addrmap``: build an address map, ``address_log`` the address log (plan_instrumentation), instead of a
    trace."""
    root = os.getcwd()
    os.makedirs(workdir, exist_ok=True)
    try:
        appended, param_off = _kdriver.param_append(cubin, function, workdir)
    except KtimeError as e:
        raise ktime_to_sasstrace(e) from e
    prepared = plan_instrumentation(appended, function, arch=arch, grid=grid,
                                    block=block, ring_bytes=ring_bytes,
                                    profile=profile, rows_range=rows_range,
                                    param_slot=param_off, cooperative=cooperative,
                                    num_sms=num_sms, fence=fence, crash=crash, reads=reads, keep=keep,
                                    row_spans=row_spans, ring_auto=ring_auto, ring_inline=ring_inline,
                                    warp_table=warp_table, addrmap=addrmap, address_log=address_log)
    try:
        built = build_planned(prepared, appended, param_off, function, arch=arch,
                              grid=grid, block=block, workdir=workdir, root=root,
                              keep_work=keep_work, fence=prepared.fence)
        # Check both the parameter append and the edit against the original cubin.
        before = trace_cluster(cubin, function, grid)
        after = trace_cluster(built.cubin, function, grid)
        if before != after:
            raise SasstraceError(
                "sasstrace_identity_gate",
                f"the trace changed the required cluster of {function!r} from {before} to {after}")
        return built
    except SasstraceError as e:
        if prepared.profile_note is None:
            raise
        raise SasstraceError(e.code, f"{e} ({prepared.profile_note})", detail=e.detail) from e


def _jump_tables_gate(prepared: Prepared, pf, origins: List[str]) -> dict:
    """The original body's jump tables jump where the base's did (ktime's ``jump_table_gate``), and the
    table bytes are the base's, since the copy's compares were written from them. Returns the identity's
    ``jump_tables`` record, ``{}`` without a table."""
    facts = prepared.facts
    if not (getattr(facts, "brx_targets", None) or getattr(pf, "brx_targets", None)):
        return {}
    try:
        tables = _kdriver.jump_table_gate(facts, pf, origins)
    except KtimeError as e:
        raise ktime_to_sasstrace(e) from e
    base = getattr(getattr(facts, "brx_record", None), "const2", b"") or b""
    got = getattr(getattr(pf, "brx_record", None), "const2", b"") or b""
    if base != got:
        raise SasstraceError(
            "sasstrace_identity_gate",
            f"jump table: the applied cubin's .nv.constant2.{prepared.function} differs from the base's "
            f"({len(base)} -> {len(got)} bytes), but the copy's dispatch compares against the base's "
            "entries (the prologue moves every BRX and its targets alike, so nothing needed rewriting)",
            detail={"reason": "jump_table"})
    tables["dispatch"] = [jt.record() for _b, jt in sorted(prepared.jump_tables.items())]
    return tables


def _edit_lane(prepared: Prepared, appended: bytes, function: str, *, workdir: str, root: str,
               waive_pristine: bool) -> Tuple[List[str], str, str]:
    """dump -> edit -> apply-project (exact, minimal-pin, oracle gate) through ktime's batch runner.
    Returns (the steps' outputs, the applied cubin's path, the dump dir)."""
    facts, kit, program = prepared.facts, prepared.kit, prepared.program
    if kit.declared_regcount != int(facts.regcount):
        try:
            appended = _kdriver.set_regcount(appended, function, kit.declared_regcount, workdir)
        except KtimeError as e:
            raise ktime_to_sasstrace(e) from e
    if program.spill_bytes:
        # THE FRAME: the spilled victims' slots lie in [R1 - S, R1), so the frame and the declared
        # stack grow by S before the dump, as the declared count does
        try:
            appended = _kcubin_io.grow_frame(appended, function, program.spill_bytes, workdir)
        except KtimeError as e:
            raise ktime_to_sasstrace(e) from e
    appended_path = _kdriver.write_file(workdir, "appended.cubin", appended)
    recipe = {"format": "qrc-sass-recipe-v1",
              "description": "sasstrace instrumentation",
              "operations": _emit.recipe_ops(program, facts, function)}
    recipe_path = os.path.join(workdir, "recipe.json")
    with open(recipe_path, "w") as f:
        json.dump(recipe, f, indent=1)
    dump_dir = os.path.join(workdir, "dump")
    out_path = os.path.join(workdir, "applied.cubin")
    redump_dir = os.path.join(workdir, "redump")
    steps = [
        ("sasstrace dump", ["dump", appended_path, dump_dir]),
        ("sasstrace edit", ["edit", dump_dir, recipe_path, "--json", "--no-report"]),
        ("sasstrace apply-project",
         ["apply-project", dump_dir, out_path, redump_dir,
          "--sched-min-tier", "minimal-pin", "--sched-max-tier", "minimal-pin",
          "--sched-mode", "exact", "--oracle-gate",
          # today's record with its waiver notes, never a person's kept-words record
          "--no-sched-kept-words"]
         + (["--sched-waive-pristine"] if waive_pristine else [])),
    ]
    stages.progress("instrumenting",
                    f"{len(program.copy)} copy rows, {program.n_prologue} "
                    f"prologue rows: dump, edit, schedule, apply")
    try:
        step_outs = _kdriver.workflow_batch(steps, root, os.path.join(workdir, "batch.json"),
                                       rows=len(facts.texts))
    except KtimeError as e:
        raise ktime_to_sasstrace(e, _Body(
            program.n_prologue, program.n_prologue + len(facts.texts),
            sum(r in ("CALL", "RET") for r in facts.roots),
            len(prepared.syscalls))) from e
    return step_outs, out_path, dump_dir


def _identity_gate(prepared: Prepared, pf, origins: List[str], pads: frozenset, tables: dict, *,
                   arch: str, root: str, workdir: str, warnings: List[str],
                   reuse_stated: Optional[Dict[int, int]] = None) -> dict:
    """ktime's identity gate on the applied program, the checked pads read out (every other row keeps its
    address). A user row that gained a wait bit passes only as scheduler drift on the untouched function or
    a provably idle scoreboard, as ktime's identity gate allows. A .reuse flag apply-project's own check says it
    cleared (``reuse_stated``: ktime driver.stated_reuse, {applied row: slot mask}) may go from its
    word, and nothing else may change."""
    facts, program = prepared.facts, prepared.program
    base_ctrl = [_kemit.decode_his(h) for h in facts.his]
    patched_ctrl = [_kemit.decode_his(h) for h in pf.his]
    ins_texts, ins_labels, base_labels = program.ledger(len(facts.texts))
    keep = [i for i in range(len(pf.texts)) if i not in pads]
    gate_kw = dict(patched_origins=[origins[i] for i in keep], base_addrs=facts.addrs,
                   patched_addrs=[pf.addrs[i] for i in keep], inserted_labels=ins_labels,
                   base_labels=base_labels, function=facts.function,
                   syscalls=frozenset(prepared.syscalls or ()),
                   jump_table_rows=frozenset(tables.get("rows", ())),
                   base_indirect=getattr(facts, "brx_targets", None) or None)
    stated = reuse_stated or {}
    if stated:
        at = {p: k for k, p in enumerate(keep)}
        stray = sorted(p for p in stated if p not in at)
        if stray:   # a pad or no row at all: the gate would hold no row to the clear
            raise ktime_to_sasstrace(KtimeError(
                "ktime_identity_gate",
                f"apply-project's .reuse check stated clears at applied row(s) {stray[:8]}, which are pads "
                f"or outside the applied program ({len(pf.texts)} rows), so no row of the identity gate "
                f"holds them — an undeclared mutation"))
        ics = getattr(pf, "ics", None)
        gate_kw["reuse_stated"] = {at[p]: m for p, m in stated.items()}
        gate_kw["arch"] = arch
        gate_kw["words"] = None if ics is None else (facts.ics, [ics[i] for i in keep])
    gate_texts = [pf.texts[i] for i in keep]
    gate_ctrl = [patched_ctrl[i] for i in keep]

    def gate(baseline):
        return _kverify.check_identity(facts.texts, base_ctrl, gate_texts,
                                       gate_ctrl, ins_texts, {},
                                       baseline_gain=baseline, **gate_kw)
    try:
        try:
            return gate(None)
        except KtimeError as e:
            if e.detail.get("reason") != "wait_gain":
                raise
            baseline = _kdriver.baseline_gain(facts, arch, root, warnings, workdir)
            allow = _kdriver.idle_wait_allowance(
                facts, pf, origins, warnings,
                why="the prologue's rows sit in front of the user's first rows")
            for r, b in allow.items():
                baseline[r] = baseline.get(r, 0) | b
            return gate(baseline)
    except KtimeError as e:
        raise ktime_to_sasstrace(e) from e


def build_planned(prepared: Prepared, appended: bytes, param_off: int,
                   function: str, *, arch: str, grid, block, workdir: str,
                   root: str, keep_work: bool = False,
                   fence: str = FENCE_NONE, waive_pristine: bool = False,
                   pristine_recheck=None, copy_audit=None) -> SasstraceBuild:
    """The build of one plan: the edit lane, the gates, the record.

    ``waive_pristine`` (ktime's dual stage 1, for vouched compiler output) passes
    ``--sched-waive-pristine``; every waived pair is rechecked on the shipped words by
    ``pristine_recheck``. ``copy_audit`` refuses exact-audit findings in the copy, where SASS Trace's own
    builds only warn."""
    if waive_pristine and pristine_recheck is None:
        raise SasstraceError(
            "sasstrace_identity_gate",
            "the pristine waiver needs its recheck on the words that ship (caller bug)")
    warnings: List[str] = list(prepared.warnings)
    facts, kit, program = prepared.facts, prepared.kit, prepared.program
    step_outs, out_path, dump_dir = _edit_lane(prepared, appended, function, workdir=workdir,
                                               root=root, waive_pristine=waive_pristine)
    apply_out = step_outs[-1] if step_outs else ""
    stages.progress("instrumenting", "the copy's words")
    with open(out_path, "rb") as f:
        text = _kdriver.elf_section(f.read(), f".text.{function}")
    origins = _kdriver.read_origins(dump_dir, function, (text[1] // 16) if text else 0, warnings)
    if origins is None:
        raise SasstraceError(
            "sasstrace_identity_gate",
            "the applied program carries no row origins (see the warnings), so "
            "neither the copy's words nor the pinned control words can be checked",
            detail={"warnings": warnings[-2:]})
    pads = check_nop_pads(nop_pads(apply_out, function), origins, None, program.n_prologue)
    copy_words = restore_copy_words(out_path, function, facts, program, origins, pads=pads)
    if copy_words["restored"]:
        check_tables_after_restore(dump_dir, out_path, function, origins)
        roots = ", ".join(f"{r} {n}" for r, n in copy_words["restored_roots"].items())
        warnings.append(
            f"the assembler here encoded {copy_words['restored']} copied row(s) with instruction "
            f"bits the compiler did not write ({roots}); the copy carries the compiler's bits")
    stages.progress("instrumenting", "reading back")
    try:
        # the applied cubin's own jump-table record: cuda-edit moves each BRX's record with its rows
        pf = _kplan.function_facts(
            _kplan.function_rows(out_path, function), arch=arch, check_calls=False,
            branch_targets=_kplan.cubin_indirect_targets(out_path, function))
    except KtimeError as e:
        if _is_jump_table_refusal(e):
            raise SasstraceError(
                "sasstrace_identity_gate",
                f"the applied cubin's jump tables do not survive the edit: "
                f"{_jump_table_refusal(function, e)}", detail=dict(e.detail or {})) from e
        raise ktime_to_sasstrace(e) from e
    if pf.regcount != kit.declared_regcount:
        raise SasstraceError(
            "sasstrace_identity_gate",
            f"the applied cubin declares {pf.regcount} registers, the build declared {kit.declared_regcount} "
            f"(kernel's own {facts.regcount}); the metadata did not survive the dump/edit/apply pipeline")
    if program.spill_bytes:
        # the shipped bytes declare the frame and the stack the spill's slots were planned in
        try:
            _kcubin_io.check_spill_stack(out_path, appended, function, program.spill_bytes)
        except KtimeError as e:
            raise ktime_to_sasstrace(e) from e
    if len(origins) != len(pf.texts):
        raise SasstraceError(
            "sasstrace_identity_gate",
            f"the redump has {len(pf.texts)} rows, the workspace {len(origins)}")
    check_nop_pads(sorted(pads), origins, pf.texts, program.n_prologue)
    if copy_audit is not None:
        copy_audit(apply_out, origins, program.n_prologue)
    waived_pristine: List[dict] = []
    if waive_pristine:
        waived_pristine = list(pristine_recheck(apply_out, facts, pf, origins, warnings) or [])
    stages.progress("instrumenting", "identity gate")
    tables = _jump_tables_gate(prepared, pf, origins)
    stated = _kdriver.stated_reuse(apply_out, dump_dir, function)
    identity = _identity_gate(prepared, pf, origins, pads, tables, arch=arch, root=root,
                              workdir=workdir, warnings=warnings, reuse_stated=stated)
    _control_law_gate(prepared, pf, origins, pads)
    dead = _dead_gate(prepared, pf, origins, frozenset(pads), arch)
    if dead:
        identity["dead_gate"] = dead
    identity["regcount"] = {"base": int(facts.regcount), "declared": kit.declared_regcount}
    identity["copy_words"] = copy_words
    identity["nop_pads"] = len(pads)
    if tables:
        identity["jump_tables"] = tables
    audit = audit_findings(apply_out, function)
    if audit and audit.get("error"):
        identity["exact_audit"] = audit
        warnings.append(
            f"the exact build's floor audit could not run ({audit['error'][:200]}), so no window "
            "of the copy was checked against the nvidia_mimicry floors")
    elif audit:
        identity["exact_audit"] = audit
        warnings.append(
            f"the exact build's floor audit found {audit['findings']} window(s) below the nvidia_mimicry "
            f"floors (probe builds fill in exact on purpose; rows {audit['rows'][:8]} of the applied "
            "program): the scheduler trusts exact's own floor there")
    if pads:
        warnings.append(
            f"the scheduler added {len(pads)} NOP row(s) inside the copy: a copied "
            f"row's record reads a result later than one row's stall can wait "
            f"(a floor the free rows cannot hold); the copy's other rows are unchanged")
    with open(out_path, "rb") as f:
        cubin_out = f.read()
    new_rows = [i for i, o in enumerate(origins) if o == "new"]
    pc_map: Dict[int, int] = {}
    copy_at = copy_rows_at(origins, pads, program.n_prologue)
    for k, pi in enumerate(copy_at):
        orig = program.copy_origin[k] if k < len(program.copy_origin) else None
        if orig is not None:
            pc_map[int(pf.addrs[pi])] = int(orig)
    summary = prepared.summary()
    summary["status"] = "built_verified"
    summary["passed_gates"] = list(BUILD_GATES)
    summary["pending_gates"] = list(RUN_GATES)
    summary["gates_note"] = BUILT_GATES_NOTE
    summary["identity"] = {k: v for k, v in identity.items()
                           if k in ("kept", "inserted", "gained_waits", "copy_words",
                                    "nop_pads", "exact_audit", "jump_tables", "dead_gate")}
    summary["warnings"] = list(warnings)
    budget_clock.left()
    return SasstraceBuild(arch=arch, function=function, cubin=cubin_out,
                          cubin_path=out_path, param_offset=param_off, kit=kit,
                          ring_bytes=prepared.layout.ring_bytes,
                          profile=prepared.profile, slots=prepared.slots,
                          facts=facts, grid=tuple(grid), block=tuple(block),
                          identity=identity, pc_map=pc_map,
                          new_pcs=[int(pf.addrs[i]) for i in new_rows],
                          n_prologue=program.n_prologue, warnings=warnings,
                          plan_summary=summary, fence=fence,
                          waived_pristine=waived_pristine,
                          origins=list(origins), copy_at=list(copy_at),
                          untraced=list(prepared.untraced),
                          spill=(dict(prepared.spill) if prepared.spill else None),
                          reads=dict(prepared.reads), keep=prepared.layout.keep,
                          ring_why=prepared.ring_why, ring_note=prepared.ring_note,
                          table_warps=prepared.layout.table_warps,
                          sm_table=prepared.layout.sm_table, reuse_stated=dict(stated),
                          addrmap=prepared.addrmap, addrmap_rows=dict(prepared.addrmap_rows))
