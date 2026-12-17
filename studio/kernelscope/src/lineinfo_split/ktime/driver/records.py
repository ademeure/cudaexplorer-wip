"""The driver's records: planned shards, built shards, the instrumentation plan and its summary."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import pkgutil
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rsi_core import identity as rsi_identity

from ... import abi as _abi_mod
from .. import epilogue as epi_mod
from .. import plan as plan_mod
from .. import pristine as pristine_mod
from .. import regplan as regplan_mod
from .. import regcount as regcount_mod
from .. import select as select_mod
from .. import shard as shard_mod
from .. import waits as waits_mod
from ..model import (BRANCH_LOST_CAUSES, LIFETIME_RECORD_MODES, SmemRingPlan, KtimeError,
                     KtimePlan, PlannedPoint, RingPlan, WarpFilter, initial_batch_launches,
                     slot0_offset)
from .reglimits import _planned_ids, _maxnreg_ceiling, threads_of_block, _block_ceiling
from .cfgfacts import kernel_desc_bank
from .sizelaw import warp_slot_count
from .exitkit import _d8_ring_units, _held_user, _shard_kit_inputs, _shard_kit


@dataclass
class ShardArtifact:
    shard: int
    cubin: bytes
    cubin_path: str
    slot_of_pid: Dict[int, int]
    entry_slot: Optional[int]
    planned: List[PlannedPoint]
    identity: Dict[str, int]
    sched: Dict[str, Any]
    notes: List[str] = field(default_factory=list)
    rings: List[Dict[str, Any]] = field(default_factory=list)
    gt_slot: Optional[int] = None
    block_slots: Optional[tuple] = None
    timer_slots: Optional[tuple] = None
    entry_timer_slot: Optional[int] = None
    # A build pickled before this field existed reads as ktime-detailed@1.
    record_layout: str = "ktime-detailed@1"
    # The tail rank is the next word; two different ranks mean two warps wrote the record (D11).
    rank_slot: Optional[int] = None
    loops: List[Dict[str, Any]] = field(default_factory=list)
    smem_ring: Optional[Dict[str, Any]] = None
    # The DURATION variant (D7): entry and exit only. Never merged, never numbered as a shard.
    duration: bool = False
    # D11's row ledger {"led", "notes"}, made by the identity gate (gates.row_ledger).
    row_ledger: Optional[Dict[str, Any]] = None
    # D22: counters.CountersPlan.record() of a counters capture, which the runner decodes by.
    counters: Optional[Dict[str, Any]] = None


@dataclass
class PlannedShard:
    """One final allocation/layout consumed by the emitter, without a binary."""
    shard: int
    duration: bool
    points: List[Any]
    allocation: regplan_mod.RegPlan
    reserved: tuple
    planned: List[PlannedPoint]
    exit_slot0: int
    exits: Dict[int, PlannedPoint]
    rings: List[RingPlan]
    words_per_warp: int
    gt_slot: Optional[int] = None
    block_slots: tuple = (0, 0)
    timer_slots: Optional[tuple] = None
    entry_timer_slot: Optional[int] = None
    rank_slot: Optional[int] = None
    loops: List[Any] = field(default_factory=list)
    smem_ring: Optional[SmemRingPlan] = None
    counters: Optional[Any] = None  # D22: counters.CountersPlan


def ktime_closure(roots) -> list:
    """roots plus every ktime module they reach: through their globals (imported modules, and the
    modules that define imported names) and, for a package, its submodules. Derived, not listed:
    code split out of a planner module stays in the hash whatever the new module is called.
    regsite/ counts as ktime: it holds direct capture's dead-register query and D19's spill.
    So does the bare package ``regsite``, whose ``__init__`` names what it shares."""
    ktime = __package__.rpartition(".")[0]
    regsite = ktime.rpartition(".")[0] + ".regsite"
    bare = (regsite,)
    ktime = (ktime + ".", regsite + ".")
    found, stack = {}, [m for m in roots if m is not None]      # callers pass None for a module not loaded
    while stack:
        module = stack.pop()
        if module.__name__ in found:
            continue
        found[module.__name__] = module
        if not (module.__name__ in bare or module.__name__.startswith(ktime)):
            continue
        deps = [importlib.import_module(f"{module.__name__}.{sub.name}")
                for sub in pkgutil.iter_modules(getattr(module, "__path__", []))]
        for value in vars(module).values():
            name = value.__name__ if isinstance(value, types.ModuleType) else getattr(value, "__module__", None)
            dep = sys.modules.get(name) if isinstance(name, str) else None
            if dep is not None and (dep.__name__ in bare or dep.__name__.startswith(ktime)):
                deps.append(dep)
        stack += [d for d in deps if d.__name__ not in found]
    return list(found.values())


def planner_source_identity() -> dict:
    """The sha256 of every engine source the planner runs, as its files hold them now: the plan
    document's identity (``ktime_plan@1``). No cache keys on it, since the memos name the code
    that made a record by everything the process loaded (``code_identity``)."""
    modules = [regplan_mod, plan_mod, epi_mod, select_mod, shard_mod, waits_mod,
               pristine_mod, sys.modules[KtimePlan.__module__], sys.modules[__package__]]
    if "rsi_core.pristine_waiver" in sys.modules:
        modules.append(sys.modules["rsi_core.pristine_waiver"])
    modules += [m for name, m in list(sys.modules.items())
                if name in ("sass_rw", "verify_barriers")
                or name.startswith(("regflow.", "rsi_core.pristine_waiver."))]
    sources = {}
    for module in ktime_closure(modules):
        path = getattr(module, "__file__", None)
        if path is None:
            continue
        sources[module.__name__] = rsi_identity.digest(path)
    return {"planner_sources": sources,
            "planner_sha256": hashlib.sha256(
                json.dumps(sources, sort_keys=True).encode()).hexdigest()}


@dataclass
class InstrumentationPlan:
    """One request's final planning decisions; executable gates remain pending."""
    arch: str
    function: str
    grid: tuple
    block: tuple
    facts: Any
    points: List[Any]
    all_points: List[Any]
    shards: List[PlannedShard]
    budget: dict
    warnings: List[str]
    selection: dict
    selection_policy: Any
    warp_slots: int
    request: dict
    cubin_sha256: str
    table_words: int = 0
    readback_bytes: Optional[int] = None
    static_checks: dict = field(default_factory=dict)
    # Points left out because an earlier build's refusal named them (D7 NOT TIMED).
    not_timed: List[dict] = field(default_factory=list)
    # D7 THE SAME WAVES: the launch facts the plan counted waves with (regcount.Waves), or None.
    waves: Any = None
    identity: dict = field(init=False)
    token: str = field(init=False)

    def __post_init__(self):
        identity = dict(cubin_sha256=self.cubin_sha256, function=self.function,
                        arch=self.arch, grid=list(self.grid), block=list(self.block))
        # A snapshot of the sources at planning time, not of the code this process imported.
        identity["source_identity_kind"] = "planning-time filesystem snapshot"
        identity.update(planner_source_identity())
        tiers = self.budget["rp_all"].report.get("rw_tiers", {})
        synth = tiers.get("synth")
        if synth and os.path.isfile(synth):
            with open(synth, "rb") as f:
                identity["rw_schema_sha256"] = hashlib.sha256(f.read()).hexdigest()
        self.token = hashlib.sha256(json.dumps(dict(identity=identity, request=self.request),
                                          sort_keys=True).encode()).hexdigest()
        self.identity = identity

    def summary(self, *, status="planned") -> dict:
        measured = [sh for sh in self.shards if not sh.duration]
        covered = _planned_ids(measured)
        n_duration = len(self.shards) - len(measured)
        reasons = {r["pid"]: r["why"] for r in self.budget["left_out"]}
        dispositions = capture_dispositions(self.all_points, self.points, covered, reasons)
        declaration = self.budget["lv"].budget_units.r_declared
        base = self.facts.regcount
        mode = self.request["register_mode"]
        threads = threads_of_block(self.block)
        allowed = _block_ceiling(_maxnreg_ceiling(regcount_mod.register_ceiling(
            base, self.arch, mode, self.request["max_registers"], waves=self.waves),
            self.budget["lv"], base), base, threads, self.arch)
        allocation = max(regcount_mod.REG_FLOOR,
                         -(-declaration // regcount_mod.REG_ALLOC_STEP)
                         * regcount_mod.REG_ALLOC_STEP)
        words = max((sh.words_per_warp for sh in self.shards), default=0)
        counters = next((sh.counters for sh in measured if sh.counters is not None), None)
        out = dict(schema="ktime_plan@1", status=status, identity=copy.deepcopy(self.identity),
            token=self.token, request=copy.deepcopy(self.request),
            registers=dict(mode=mode, base=base, usable_count=declaration - 2, requested_max=self.request["max_registers"],
                allowed_max=allowed, declared=declaration,
                block_max_registers=(regcount_mod.max_block_registers(
                    threads, self.arch) if threads else None),
                usable_max_index=declaration - 3,
                reserved_indices=[declaration - 2, declaration - 1],
                modeled_allocation=allocation,
                allocation_evidence="4 SMSPs, 64 chunks per SMSP, 8 registers per thread per chunk",
                max_warps_per_sm=regcount_mod.max_warps_per_sm(self.arch),
                base_register_warp_limit=regcount_mod.register_warp_limit(base, self.arch),
                register_warp_limit=regcount_mod.register_warp_limit(declaration, self.arch),
                # D7 THE SAME WAVES: the launch's waves at the kernel's own count and as declared
                waves=(self.waves.record(base, declaration, self.arch)
                       if self.waves is not None else None),
                occupancy=None, occupancy_reason="register count alone does not establish occupancy",
                # D8 THE LOOP CLOCK: every loop's start clock and counter, within the declaration
                loop_clocks=sorted({u for sh in measured for lp in (getattr(sh, "loops", ()) or ())
                                    for u in lp.names()})),
            loops=loops_summary(self),
            static_checks=copy.deepcopy(self.static_checks),
            **({"not_timed": copy.deepcopy(self.not_timed)}
               if self.not_timed else {}),
            capture=dict(selected_points=len(self.all_points), planned_points=len(covered),
                planned_pids=sorted(covered), dispositions=dispositions,
                omissions=copy.deepcopy(self.budget["left_out"]), selection=copy.deepcopy(self.selection)),
            work=dict(measurement_shards=len(measured),
                duration_shards=n_duration,
                initial_batch_launches=initial_batch_launches(len(measured), n_duration),
                words_per_warp=words, warp_slots=self.warp_slots,
                buffer_bytes=slot0_offset(self.table_words) + 4 * words * self.warp_slots,
                candidate_search=copy.deepcopy(self.budget["search"]),
                entry_timer=dict(
                    unit=getattr(self.budget.get("kit"), "gt_entry", None),
                    why=getattr(self.budget.get("kit"), "gt_entry_why", None))),
            confidence=dict(stage=status,
                source_identity="filesystem snapshot; not loaded-code attestation",
                duration_control="not_requested" if (self.request.get("capture_mode")
                                                     in LIFETIME_RECORD_MODES
                                                     or self.request.get("duration") is False) else "planned" if n_duration
                    else "unavailable" if {"entry", "exit"} <= {q.kind for q in self.all_points}
                    else "not_requested",
                pending_gates=(["emission", "native_scheduler", "oracle", "identity"]
                               if status == "planned" else []) + ["numeric", "hardware"],
                perturbation="pending emission" if status == "planned" else
                    "declared instrumentation cost; total runtime perturbation unmeasured"),
            warnings=list(self.warnings))
        if counters is not None:
            # D22: what each counted point holds and where, and the area in shared memory
            out["counters"] = counters.record()
        return out


# NANOSLEEP chain (~1 ms) before the exit block's stores, so a warp storing its record does
# not perturb warps still running.
PERSISTENT_SETTLE_NS = 1_000_000


def capture_dispositions(all_points, points, covered, reasons: dict) -> list:
    """``capture.dispositions``: one record per selected point of ``all_points``, the plan's
    pristine copies, in their order. A point's settled facts come from ``points``, the trial's
    copies, which the build settles after emission (builder: _settle_shard_facts)."""
    settled = {q.pid: q for q in points}
    return [disposition(q, q.pid in covered, reasons.get(q.pid), settled.get(q.pid))
            for q in all_points]


def disposition(q, planned: bool, reason: Optional[str], settled=None) -> dict:
    """One selected point's record in the plan's ``capture.dispositions``: "planned" when a
    measuring shard plans it, else "omitted" with the budget's reason. A planned wait that kept
    one stamp adds ``wait_measured`` false, ``wait_lost`` (a model.WAIT_LOST_CAUSES
    key) and ``wait_stamp`` ("before", "after" or None), read from ``settled``: the plan's own
    copy of the point, which driver._settle_shard_facts wrote after emission (``q`` itself when
    None). A branch cause adds ``nop_fix`` true where a NOP fixes it, and ``producer`` true where
    the point holds its producer stamp (D4.6, D17), so its total may be measured; each key is
    absent otherwise."""
    settled = q if settled is None else settled
    out = dict(pid=q.pid, row=q.row, pc=q.pc, kind=q.kind, classes=list(q.classes),
               forced=bool(q.forced), pinned=bool(q.pinned),
               disposition="planned" if planned else "omitted", reason=reason)
    if getattr(q, "label", None):
        out["label"] = q.label
    if getattr(q, "marks", ()):
        out["marks"] = list(q.marks)
    if planned and getattr(settled, "wait_lost", None):
        out.update(wait_measured=False, wait_lost=settled.wait_lost,
                   wait_stamp=settled.wait_stamp)
        if settled.wait_lost in BRANCH_LOST_CAUSES:
            if getattr(q, "nop_fix", False):
                out["nop_fix"] = True  # a NOP after its label in the person's block fixes it
            if getattr(settled, "wait_producer", False):
                out["producer"] = True  # it holds its producer stamp (D4.6, D17)
    return out


def settle_default(persistent: bool, capture_mode: str) -> int:
    """Only a persistent detailed capture stores the whole record in its exit block.

    Direct captures store stamps as taken; hang and lifetime drop settle. The Llama
    megakernel's ~1 ms exit block was this chain on a direct capture."""
    if persistent and capture_mode in ("detailed", None, ""):
        return PERSISTENT_SETTLE_NS
    return 0


def loops_summary(plan) -> dict:
    """The ``ktime_plan@1.loops`` facts the capture settings show before any GPU run (D8)."""
    facts = plan.facts
    # The BRA-to-itself padding after the last EXIT is a one-row loop no path reaches.
    live = getattr(facts, "reachable_rows", None)
    heads = {h for h in (getattr(facts, "loop_header_row", None) or ())
             if h is not None and (live is None or h in live)}
    inside = [q for q in plan.all_points if q.loop_header is not None]
    try:
        outside = loops_outside(plan) if heads else None
    except Exception:  # noqa: BLE001 - a preview fact never costs the plan
        outside = None
    return dict(keep=plan.request.get("loops"), loops=len(heads), points=len(plan.all_points),
                in_loops=len(inside), loops_with_points=len({q.loop_header for q in inside}),
                outside=outside, clocks=loop_clocks_of(plan))


def loop_clocks_of(plan) -> list:
    """D8 THE LOOP CLOCK as planned: per loop, its header, its two registers, its points and
    those that run in every iteration (over the shards), and the measured shards that carry
    it."""
    out: Dict[int, dict] = {}
    for sh in plan.shards:
        if sh.duration:
            continue
        for lp in getattr(sh, "loops", ()) or ():
            c = out.setdefault(lp.header, {"header_row": lp.header, "registers": list(lp.names()),
                                           "points": [], "every": [], "shards": []})
            c["points"] = sorted(set(c["points"]) | set(lp.pids))
            c["every"] = sorted(set(c["every"]) | set(lp.every))
            c["shards"].append(sh.shard)
    return [out[h] for h in sorted(out)]


def loops_outside(plan) -> Optional[dict]:
    """What the request's loop mode changes outside loops; None when nothing or unknown. Under
    ``last`` that is THE LOOP CLOCK's two registers per loop (D8), the most one shard holds.

    ``ctas_captured`` appears only when a ring mode's bigger record narrowed the capture and
    the ``last`` record would have fitted every CTA (D11 THE SIZE LAW)."""
    keep = plan.request.get("loops")
    measured = [sh for sh in plan.shards if not sh.duration]
    out: Dict[str, int] = {}
    extra_words = 0
    regs_most = (0, 0)  # (all, uniform)
    for sh in measured:
        units = {u for lp in (getattr(sh, "loops", ()) or ()) for u in lp.names()}
        sr = sh.smem_ring
        if sr is not None:
            if sr.is_global:
                out["global_bytes_per_warp"] = max(out.get("global_bytes_per_warp", 0), int(sr.bytes))
            else:
                out["smem_bytes_per_warp"] = max(out.get("smem_bytes_per_warp", 0), int(sr.bytes))
            units |= set(sr.unit_names())
            rows = _ring_exit_rows(plan, sh)
            if rows is not None:
                out["exit_rows"] = max(out.get("exit_rows", 0), rows)
            extra_words = max(extra_words, len(sr.raw_word_offsets()))
        for r in sh.rings:
            units |= _d8_ring_units(r)
        regs_most = max(regs_most, (len(units), sum(1 for u in units if u.startswith("UR"))))
    if regs_most[0]:
        out["extra_registers"] = regs_most[0]
        out["extra_uniform_registers"] = regs_most[1]
    if keep in (None, "last"):
        return out or None
    wf = getattr(plan.selection_policy, "warps", None)
    asked = (plan.request.get("warps") or {})
    # a block range (D20) asked for its ctas by name, as blocks
    if wf is not None and wf.ctas is not None and not asked.get("ctas") \
            and not plan.request.get("blocks"):
        gx, gy, gz = (list(plan.grid) + [1, 1, 1])[:3]
        n_ctas = gx * gy * gz
        words = max((sh.words_per_warp for sh in measured), default=0)
        from .. import runner as runner_mod
        full = warp_slot_count(plan.grid, plan.block)
        need_last = (slot0_offset(plan.table_words) + 4 * max(0, words - extra_words) * full)
        with _abi_mod.readback_budget(plan.readback_bytes):
            fits_last = runner_mod.buffer_fits(need_last)
        if fits_last:
            out["ctas_captured"] = wf.ctas[1] - wf.ctas[0] + 1
            out["ctas"] = n_ctas
    return out or None


def _ring_exit_rows(plan, sh) -> Optional[int]:
    """D14.5: exit-block rows that copy the ring, on the kit the build derives; None if unknown."""
    b = plan.budget
    sr = sh.smem_ring
    if sr is not None and sr.is_global:
        return 0
    if sr is None or not all(k in b for k in ("kit", "free", "lv")):
        return None
    try:
        reserved, r_homes = _shard_kit_inputs(sh)
        counted = bool(getattr(plan.selection_policy.warps, "counted", False))
        # The build's own inputs (builder.py), so the copy gets the build's spares: the kernel's
        # last stores' registers are never spares, and the block's temporaries come first.
        skit = _shard_kit(b["kit"], b["free"], reserved, [], sh.shard, arch=plan.arch,
                          desc_bank=kernel_desc_bank(plan.facts, plan.arch),
                          fresh=b["lv"].budget_units.r_fresh, counted=counted,
                          ring_copy=sr.exit_spares, home_regs=r_homes,
                          n_exits=len(plan.facts.exit_rows), held_user=_held_user(b),
                          timer=plan.request.get("timebase", "on") == "on")
        if sr.drain is not None:
            return len(epi_mod.ring_drain_exit_rows(skit, sr, plan.arch))
        # The copy build_exit_block emits. A counted filter keeps the lanes copy there, because
        # the build broadcasts the slot, so the copy mode is settled as uncounted.
        def copy_rows(used_256: bool) -> int:
            ur_dst_ready = epi_mod.ring_copy_ur_dst_ready(skit, plan.arch, counted=counted,
                                                          used_256=used_256)
            # A copy: settling the copy mode must not change what the build reads.
            return len(epi_mod.smem_ring_copy_rows(
                skit, copy.deepcopy(sr), filtered=bool(plan.selection_policy.warps),
                ur_dst_ready=ur_dst_ready, arch=plan.arch))
        rows = copy_rows(False)
        # A 256-bit slot store moves the copy off [R.U32+UR_base], and the build knows whether
        # one went out only from the slot it emits: a store_width "256" request with a
        # descriptor bank may join (builder: join_banks, epilogue.allow_256), and while
        # epilogue.GATHER_FRAGMENTS holds (its default; only tests clear it) nothing else does.
        # Where the two copies differ the preview cannot know which one the build emits.
        if (plan.request.get("store_width") == "256" and skit.desc_bank is not None
                and copy_rows(True) != rows):
            return None
        return rows
    except KtimeError:
        return None


@dataclass
class KtimeBuild:
    arch: str
    function: str
    param_offset: int
    words_per_warp: int
    warp_slots: int
    grid: tuple
    block: tuple
    shards: List[ShardArtifact]
    points: List[Any]
    facts: Any
    warnings: List[str] = field(default_factory=list)
    duration_shard: Optional[ShardArtifact] = None
    selection: Dict[str, Any] = field(default_factory=dict)
    # The warp filter as resolved by the build (the request's or its counted fallback).
    warps: WarpFilter = field(default_factory=WarpFilter)
    table_words: int = 0
    plan_summary: Dict[str, Any] = field(default_factory=dict)
    readback_bytes: Optional[int] = None
    shmem: int = 0
    # A field, not an attribute: the build memo rebuilds a loaded build with dataclasses.replace.
    hang_layout: Optional[Any] = None

    def buf_bytes(self) -> int:
        from .. import runner as runner_mod
        sr = next((getattr(sh, "smem_ring", None) for sh in self.shards
                   if getattr(sh, "smem_ring", None) is not None), None)
        return 4 * runner_mod.launch_words(
            self.table_words, self.warp_slots, self.words_per_warp, smem_ring=sr)


RING_OFF_NOTE = "ring: no timed point in a loop; nothing to record"
