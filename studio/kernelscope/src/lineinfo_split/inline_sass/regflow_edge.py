"""regflow adapter for inline SASS: register facts about one region (docs/INLINE_SASS_CONTRACT.md §5).

Live-in and live-after units, the free set a block may use, defining rows and dominance, all from
``regflow`` in sass-isa/tools/stall (via ``_extern.stall_dir()``). The R/W tiers load as ``regflow/cli.py``
loads them, so the in-process model equals the CLI's. ``KernelAnalysis`` is not used: its webs cost 8x.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

from kerneltools import vsass_rw as _rw
from rsi_core import ctrl
from rsi_core.arches import ur_max_index

from .. import vsass
from ..sasstext import own_ret_base
from .errors import InlineSassError
from .matcher import label_texts

__all__ = [
    "RegionFacts", "region_facts", "is_hidden_desc_arch", "row_desc_urs", "is_compare_and_swap",
    "call_edge_cfg", "dominates_row",
    "rows_defining",
    "defs_at", "load_rw_tiers", "rows_from_insns", "uniform_writes_pending",
    "call_return_proofs",
]

# the tier loader is kerneltools.vsass_rw's, so vsass in kbox and inline SASS here share one lock and one
# tier state; SASS_RW_LEARNED overrides the bundle's learned table ("" or "0" = no learned tier)
DEFAULT_LEARNED = _rw.DEFAULT_LEARNED
LEARNED_ENV = _rw.LEARNED_ENV

_SENTINELS = {"RZ", "URZ", "PT", "UPT"}


def _unavailable(msg: str) -> InlineSassError:
    return InlineSassError(
        "unavailable",
        f"{msg}. Fix: point SASS_ISA_STALL at a sass-isa checkout's "
        "tools/stall (or run from the monorepo so the sibling resolves)")


#: what this adapter reads from tools/stall, by the name it reads it under
_STALL = {"sass_rw": "sass_rw", "program": "regflow.program", "budget": "regflow.budget",
          "liveness": "regflow.liveness", "syscall": "regflow.syscall", "rename": "regflow.rename",
          "brtargets": "regflow.brtargets",  # EIATTR_INDIRECT_BRANCH_TARGETS
          "cfg": "sass_sched.cfg", "barrier_rules": "barrier_rules",
          "retaddr": "sass_sched.retaddr"}   # the return proof (INLINE_SASS_CALLS.md §2)


def stall_mods() -> Dict[str, Any]:
    """regflow, sass_rw and sass_sched's cfg and retaddr through the one seam (schedule.stall_modules,
    which refuses a stray copy on ``sys.path``)."""
    from ..schedule import stall_modules
    got = stall_modules(*_STALL.values(), unavailable=_unavailable)
    return {k: got[v] for k, v in _STALL.items()}


TIERS: Dict[str, Any] = _rw.TIERS
TIER_LOCK = _rw.LOCK
_live_synth_path = _rw.live_synth_path


def load_rw_tiers(arch: str) -> Dict[str, Any]:
    """Load the learned and synth R/W tiers into the solver's ``sass_rw`` for ``arch``
    (``kerneltools.vsass_rw.load_tiers``); a table that refuses to load is a named refusal."""
    sass_rw = stall_mods()["sass_rw"]
    try:
        return _rw.load_tiers(arch, sass_rw)
    except _rw.TierError as e:
        raise InlineSassError(e.kind, str(e)) from None


def rw_owner(arch: str, sources: bool = False) -> Any:
    """A private owner of ``arch``'s R/W tiers (``kerneltools.vsass_rw.owner``): classifies inside
    ``with rw_owner(arch).activate():`` without ``TIER_LOCK``, leaving the loaded tiers as they are.
    ``sources``: only the (learned, synth) tables it would load (``vsass_rw.sources``)."""
    try:
        return (_rw.sources if sources else _rw.owner)(arch, stall_mods()["sass_rw"])
    except _rw.TierError as e:
        raise InlineSassError(e.kind, str(e)) from None


def rw_tiers_live(arch: str) -> bool:
    """Lock-free peek: are both R/W tiers live for ``arch``? Never blocks behind ``TIER_LOCK``; an env
    override answers False so its refusal path stays reachable."""
    try:
        return _rw.tiers_live(arch, stall_mods()["sass_rw"])
    except Exception:
        return False


@dataclass
class RegionFacts:
    """Register facts for one region ``[lo, hi]``: regflow unit names (``"R4"``, ``"UP0"``); ``free_*``
    hold indices."""
    live_in_lo: Set[str]
    live_in_after: Set[str]
    free_r: List[int]
    free_ur: List[int]
    free_p: List[int]
    free_up: List[int]
    budget: Dict[str, Any]
    max_r_index: int
    arch: str
    regcount: int
    grow_allowed: bool
    liveness: Any
    program: Any
    lo: int = 0
    hi: int = 0
    reserve: Set[int] = field(default_factory=set)
    bound_units: Set[str] = field(default_factory=set)
    ur_max_index: int = 62
    timings_ms: Dict[str, float] = field(default_factory=dict)
    rw_tiers: Dict[str, Any] = field(default_factory=dict)
    # reachable rows the R/W model cannot read: regflow gens every unit there, so live_in_after says
    # "everything", which no refusal may be built on
    opaque_rows: List[int] = field(default_factory=list)
    # reachable CALLs regflow cannot summarise (only a leaf CALL.REL.NOINC is): they read every unit, and a
    # refusal must name the CALL (INLINE_SASS_CALLS.md §1)
    call_fence_rows: List[int] = field(default_factory=list)
    #: every CALL row of the function (summarised or not), for messages
    call_rows: List[int] = field(default_factory=list)
    # sm_80/86/87/89: URs the global-memory ops read as their hidden descriptor; never free or nameable
    hidden_desc_units: Set[str] = field(default_factory=set)
    #: units an earlier row may still read late at the region's entry, each with a row that reads it
    #: (_late_held); never free
    late_held: Dict[str, int] = field(default_factory=dict)
    #: uniform units a diverged group of the warp may read beside the region, each with the branch row
    #: that may split it so (_diverged_uniform); never free
    diverged_uniform: Dict[str, int] = field(default_factory=dict)
    #: the part of diverged_uniform a group on another way of the branch than the block's own may use, each with
    #: (branch row, a row on that way that uses the unit or None when only the block's own rows do, "reads",
    #: "writes" or "may use") (_other_way_uniform): what a write to a uniform binder keeps off
    other_way_uniform: Dict[str, Tuple[int, Optional[int], str]] = field(default_factory=dict)
    #: uniform units a row reachable from the region's exits writes, each with such a row (_exit_uniform). A block
    #: that may split the warp itself never uses one: its lanes may leave it at different times
    exit_uniform: Dict[str, int] = field(default_factory=dict)
    #: uniform units an earlier-bound block of the function that may run beside this one uses, each with why (the
    #: driver sets them; regions_beside); never free
    beside_held: Dict[str, str] = field(default_factory=dict)
    #: whether the region lies on a cycle, and a branch above it that may split the warp with two ways back to it,
    #: or None (_loop_split): two groups of the warp may then run the block in different passes at once (loop_reason)
    on_cycle: bool = False
    loop_split: Optional[int] = None
    #: why a block of the function that splits the warp itself sends two groups through this one in different passes
    #: of its loop (the driver sets it; bind.hold_beside), or ""
    self_beside: str = ""
    _idoms: Optional[Dict[int, Optional[int]]] = field(default=None, repr=False, compare=False)

    @property
    def grow_floor(self) -> int:
        """The highest R index a raw register or a modelled read may use without raising the declared count N: R(N-3),
        or the highest one the function names."""
        return max(self.regcount - 3, self.max_r_index)

    def free_names(self) -> Set[str]:
        out = {f"R{u}" for u in self.free_r}
        out |= {f"UR{u}" for u in self.free_ur}
        out |= {f"P{u}" for u in self.free_p}
        out |= {f"UP{u}" for u in self.free_up}
        return out

    def report(self) -> Dict[str, Any]:
        """Wire shape (no regflow objects)."""
        return {
            "arch": self.arch, "regcount": self.regcount,
            "region": [self.lo, self.hi],
            "live_in_lo": sorted(self.live_in_lo, key=_name_key),
            "live_in_after": sorted(self.live_in_after, key=_name_key),
            "free_r": list(self.free_r), "free_ur": list(self.free_ur),
            "free_p": list(self.free_p), "free_up": list(self.free_up),
            "budget": dict(self.budget), "max_r_index": self.max_r_index,
            "reserve": sorted(self.reserve),
            "bound_units": sorted(self.bound_units, key=_name_key),
            "ur_max_index": self.ur_max_index,
            "grow_allowed": self.grow_allowed,
            "timings_ms": dict(self.timings_ms),
            "rw_tiers": dict(self.rw_tiers),
            "opaque_rows": list(self.opaque_rows),
            "call_fence_rows": list(self.call_fence_rows),
            "late_held": dict(self.late_held),
            "diverged_uniform": dict(self.diverged_uniform),
            "other_way_uniform": {u: list(v) for u, v in self.other_way_uniform.items()},
            "exit_uniform": dict(self.exit_uniform),
            "beside_held": dict(self.beside_held),
            "on_cycle": self.on_cycle,
            "loop_split": self.loop_split,
            "self_beside": self.self_beside,
        }


def _late_reach(m: Dict[str, Any], prog: Any, liv: Any, gen: Dict[int, int], lo: int) -> int:
    """The bits of ``gen`` (row -> units it reads late) that reach row ``lo`` on the hazard check's paths
    (``call_edge_cfg``) without a sure write of them."""
    cfg = call_edge_cfg(liv.cfg, prog)
    # the sure writes are liveness's: each row's kill and its proven ELECT waterfall writes (an R2UR under
    # the ELECT's predicate writes the UR on every path)
    elect = getattr(liv, "_elect_kill", {})
    kill = [x.kill | elect.get(i, 0) for i, x in enumerate(prog.insts)]

    def step(value: int, i: int) -> int:
        return (value & ~kill[i]) | gen.get(i, 0)

    # each block composed once, as (what it generates, what it kills), as liveness._backward does
    summaries = []
    for start, end in cfg.blocks:
        generated = killed = 0
        for i in range(start, end):
            generated = step(generated, i)
            killed |= kill[i]
        summaries.append((generated, killed))

    def transfer(b: int, value: int) -> int:
        generated, killed = summaries[b]
        return (value & ~killed) | generated

    def join(incoming) -> int:
        value = 0
        for _src, _kind, bits in incoming:
            value |= bits
        return value

    block_in, _out = m["cfg"].run_dataflow(cfg, transfer, join, 0, direction="forward")
    b = cfg.block_of[lo]
    held = block_in.get(b, 0)
    for i in range(cfg.blocks[b][0], lo):
        held = step(held, i)
    return held


def _late_held(m: Dict[str, Any], prog: Any, liv: Any, ics: Optional[Sequence[Optional[int]]],
               lo: int) -> Tuple[int, Dict[str, int]]:
    """The units an earlier row may still read late at row ``lo``, as bits, and for each the last row
    above ``lo`` that reads it so (else the last below). Such a row reads late with no read barrier
    (``barrier_rules.reads_late`` with readb 7, the scheduler's S5 missing-readb record, such as a UTCCP's
    descriptor and tmem registers), so no wait can cover the read, and the hazard check refuses any
    inserted row that overwrites one of its sources before the compiler's own next write. A unit
    is held on every path from the row to ``lo`` that does not overwrite it. The paths are the hazard
    check's: a CALL enters its callee (``call_edge_cfg``) and a RET goes back to every call site, so a
    hold can reach the block through a callee that another call site shares. A row without its word
    counts as having no read barrier."""
    reads_late = m["barrier_rules"].reads_late
    gen: Dict[int, int] = {}
    for i, x in enumerate(prog.insts):
        if x.reads and reads_late(x.root, x.text):
            ic = ics[i] if ics is not None and i < len(ics) else None
            if ic is None or ctrl.get(int(ic), "rbar") == ctrl.BARRIER_NONE:
                gen[i] = x.reads
    if not gen:
        return 0, {}
    rows = {int(a) for a in prog.addrs}
    calls = [_CALL_REL_TGT.match((x.text or "").strip()) for x in prog.insts if x.root == "CALL"]
    if calls and (_cfg_rederive() is None
                  or not all(c and int(c.group(1), 16) in rows for c in calls)):
        # call_edge_cfg cannot add a callee edge the hazard check walks (an older sass-isa without
        # cfg.rederive, or a CALL whose target it cannot read), so no path can be ruled out: every unit
        # a late reader reads is held
        held = 0
        for bits in gen.values():
            held |= bits
    else:
        held = _late_reach(m, prog, liv, gen, lo)
    names = m["program"].names_of
    by_unit: Dict[str, int] = {}
    for i in sorted(gen, key=lambda i: (i < lo, i)):
        for u in names(gen[i] & held):
            by_unit[u] = i
    return held, by_unit


#: a guard on a per-lane predicate: physical (`@!P0`), virtual (`@VP1`) or bound (`@$p`, which may be either, so
#: it counts as per-lane); PT, UPT, UP0..UP6 and a virtual UVP hold one value for the whole warp
_LANE_GUARD = re.compile(r"^@!?(?:P[0-6]|VP\d+|\$\w+)\s")
#: a per-lane predicate operand (`BRA !P1, ...`, `BRA !VP0, ...`)
_LANE_PRED_OPERAND = re.compile(r"(?<![\w.$])!?(?:P[0-6]|VP\d+)\b")
#: any guard, to find the root behind it
_ANY_GUARD = re.compile(r"^@\S+\s+")
#: the rows that may send a warp's lanes different ways: branches, calls and returns (an EXIT's lanes run no more)
_SPLIT_ROOTS = frozenset({"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET"})
#: indirect branches through a per-lane register: each lane may jump to its own target
_LANE_TARGET_ROOTS = frozenset({"BRX", "JMX"})


def may_split_lanes(text: str) -> bool:
    """May this row send the lanes that reach it different ways? Only a branch, call or return may, and it
    may unless every lane must decide alike: no guard or a warp-wide one (PT, UPT, UP0..UP6, UVP), no
    per-lane predicate operand, and no per-lane register target (a BRX or JMX reads one; BRXU and JMXU read
    a uniform one). ``BRA.DIV`` tests the warp's own mask, the same in every lane. Reads compiled rows and
    a block's own text, whose virtual predicates (VP, UVP) are not yet registers."""
    t = (text or "").split("//")[0].strip()
    words = _ANY_GUARD.sub("", t).split(None, 1)
    if not words or words[0].split(".")[0] not in _SPLIT_ROOTS:
        return False
    if _LANE_GUARD.match(t):
        return True
    return words[0].split(".")[0] in _LANE_TARGET_ROOTS or bool(
        len(words) > 1 and _LANE_PRED_OPERAND.search(words[1]))


#: an unguarded trap (PTX `trap` or `brkpt`, both `BPT.TRAP 0x1`; `@PT` and `@UPT` always run it)
_TRAP = re.compile(r"^(?:@U?PT\s+)?BPT\.TRAP\b")


def _runs_into_trap(prog: Any, cfg: Any, b: int) -> bool:
    """Whether every lane that enters block ``b`` reaches an unguarded trap: a row of ``b`` is one, and no row
    before it may leave the block. Outside a debugger a trap ends the launch (PTX `trap`, and sass_sched/cfg.py's
    reachable-row walk reads an unguarded trap so), so the lanes on such a way run nothing that a finished launch
    shows. That is why ptxas's own branch around a bounds-check trap (`@!P0 BRA past` with `BPT.TRAP` on the other
    way, which falls through to `past`) splits nothing a block must keep apart. A debugger that resumes the trap is
    outside this (INLINE_SASS_CONTRACT.md)."""
    for r in range(*cfg.blocks[b]):
        text = (prog.insts[r].text or "").split("//")[0].strip()
        if _TRAP.match(text):
            return True
        if prog.insts[r].root in _SPLIT_ROOTS or prog.insts[r].root == "EXIT":
            return False
    return False


class _UniformWalk(NamedTuple):
    """What a walk over rows that may run beside a block needs: regflow's CFG; the edge from each block that ends in
    a CALL into its callee's block, which regflow makes a root of its own; the CALL rows whose callee cannot be
    found; the uniform units' bits; the system-call rows with what they may clobber; and the blocks that run into
    a trap (``_runs_into_trap``), which the walk leaves by no edge. It finds callees itself, so it needs no
    sass_sched.cfg.rederive."""
    cfg: Any
    calls: Dict[int, List[int]]
    blind_rows: Set[int]
    uniform: int
    sys_rows: Set[int]
    sys_clobber: int
    traps: FrozenSet[int] = frozenset()

    def succ(self, b: int) -> List[int]:
        if b in self.traps:
            return []
        return [s for s, _kind in self.cfg.succ.get(b, ())] + self.calls.get(b, [])

    def reach(self, seeds: Iterable[int]) -> Set[int]:
        """The ``seeds`` blocks and every block reachable from them, callees included."""
        seen: Set[int] = set()
        stack = list(seeds)
        while stack:
            b = stack.pop()
            if b not in seen:
                seen.add(b)
                stack.extend(s for s in self.succ(b) if s not in seen)
        return seen


def _uniform_walk(m: Dict[str, Any], prog: Any, liv: Any, arch: str) -> _UniformWalk:
    cfg = liv.cfg
    a2i = {int(a): i for i, a in enumerate(prog.addrs)}
    sys_rows = set(getattr(liv, "syscalls", ()) or ())
    calls: Dict[int, List[int]] = {}
    blind: Set[int] = set()
    for i, x in enumerate(prog.insts):
        if x.root not in _CALL_ROOTS or i in sys_rows:
            continue
        mt = _CALL_REL_TGT.match((x.text or "").strip())
        t = a2i.get(int(mt.group(1), 16)) if mt else None
        if t is None:
            blind.add(i)
        else:
            calls.setdefault(cfg.block_of[i], []).append(cfg.block_of[t])
    rprog = m["program"]
    uniform = 0
    for cls in ("UR", "UP"):
        uniform |= ((1 << rprog.CLASS_SIZE[cls]) - 1) << rprog.CLASS_BASE[cls]
    traps = frozenset(b for b in range(len(cfg.blocks)) if _runs_into_trap(prog, cfg, b))
    return _UniformWalk(cfg, calls, blind, uniform, sys_rows, m["syscall"].clobber_mask(arch) if sys_rows else 0,
                        traps)


def _uniform_touch(prog: Any, walk: _UniformWalk, rows: Iterable[int], writes_only: bool = False) -> Dict[int, int]:
    """The uniform units ``rows`` write (and, unless ``writes_only``, read), as {bit: first such row}. A system
    call writes every unit its ABI may clobber; a row regflow cannot read (poison, unknown) and a CALL whose
    callee the walk cannot find touch every uniform unit."""
    out: Dict[int, int] = {}
    for r in rows:
        x = prog.insts[r]
        if x.poison or x.unknown or r in walk.blind_rows:
            bits = walk.uniform
        else:
            bits = x.writes if writes_only else (x.reads | x.writes)
            if r in walk.sys_rows:
                bits |= walk.sys_clobber
        bits &= walk.uniform
        while bits:
            low = bits & -bits
            out.setdefault(low.bit_length() - 1, r)
            bits ^= low
    return out


def _rows_outside(cfg: Any, blocks: Iterable[int], lo: int, hi: int) -> List[int]:
    return [r for b in sorted(blocks) for r in range(*cfg.blocks[b]) if not lo <= r <= hi]


def _diverged_uniform(m: Dict[str, Any], prog: Any, walk: _UniformWalk, liv: Any, lo: int,
                      hi: int) -> Tuple[int, Dict[str, int]]:
    """The uniform units (UR, UP) a diverged group of the warp may use while another group runs the region
    ``[lo, hi]``, as bits, and for each the branch row that may split the warp so.

    A uniform register is one for the whole warp. Where a branch the region is reachable from sends some lanes
    one way and some another (``may_split_lanes``), the other group may run any row its successors reach while
    this group runs the block, and the two groups may interleave anywhere (two groups that hand off through a
    flag in memory do). So a uniform register the other group reads can see the block's write, and one it
    writes can overwrite a value the block still needs, and thread liveness sees neither: ptxas kept
    `S2UR UR8, SR_CTAID.X` for the `else` arm alone, and a block in the `then` arm that took UR8 changed
    what the `else` arm read. Every uniform unit live into a successor of such a branch, or touched by any row
    those successors reach outside the region (``_uniform_touch``, entering leaf callees), is held. No
    reconvergence is assumed (a BSYNC regroups only the lanes its BSSY armed), so a split that regrouped
    long before the block still holds what its paths use; that can refuse a block, never accept a wrong
    one."""
    cfg = walk.cfg
    rprog = m["program"]
    held, by_unit = 0, {}
    for last, succs in _splits_above(prog, walk, lo):
        bits = 0
        for s in succs:
            bits |= liv.live_in[cfg.blocks[s][0]]
        for bit in _uniform_touch(prog, walk, _rows_outside(cfg, walk.reach(succs), lo, hi)):
            bits |= 1 << bit
        bits &= walk.uniform & ~held
        held |= bits
        for u in rprog.names_of(bits):
            by_unit[u] = last
    return held, by_unit


def _other_way_uniform(m: Dict[str, Any], prog: Any, walk: _UniformWalk, liv: Any, lo: int,
                       hi: int) -> Dict[str, Tuple[int, Optional[int], str]]:
    """The uniform units a group of the warp on another way than the block's own may use while the block runs
    the region ``[lo, hi]``: {unit: (branch row, a row on that way that uses it or None, "reads", "writes" or
    "may use")}. This is what a write to a uniform binder must keep off.

    It is _diverged_uniform without the way the block's own group takes. A way of a branch is another group's
    way when a different way of the same branch reaches the block: the group that left a loop by its per-lane
    exit while another still loops, or the `else` arm beside a block in the `then` arm. If exactly one way
    reaches the block, that way is the block's own group's, and what only that way uses is the group's own.
    If two ways reach it, both are held, because no reconvergence is assumed and each group may run the
    block. The row named is the first on that way, outside the block, that reads or writes the unit. It is
    None when only the block's own rows use the unit, on a way that reaches the block too."""
    cfg = walk.cfg
    rprog = m["program"]
    start = cfg.block_of[lo]
    out: Dict[str, Tuple[int, Optional[int], str]] = {}
    for last, succs in _splits_above(prog, walk, lo):
        ways = {s: walk.reach([s]) for s in succs}
        for s in succs:
            if not any(start in ways[a] for a in succs if a != s):
                continue
            touch = _uniform_touch(prog, walk, _rows_outside(cfg, ways[s], lo, hi))
            bits = liv.live_in[cfg.blocks[s][0]] & walk.uniform
            for bit in touch:
                bits |= 1 << bit
            while bits:
                low = bits & -bits
                bits ^= low
                (u,) = rprog.names_of(low)
                if u in out:
                    continue
                r = touch.get(low.bit_length() - 1)
                x = prog.insts[r] if r is not None else None
                verb = ("may use" if x is None or x.poison or x.unknown or r in walk.blind_rows
                        else "reads" if x.reads & low else "writes")
                out[u] = (last, r, verb)
    return out


def _blocks_above(walk: _UniformWalk, lo: int) -> Set[int]:
    """Every block from which row ``lo`` is reachable, its own included."""
    preds: Dict[int, List[int]] = {}
    for b in walk.cfg.succ:
        for s in walk.succ(b):
            preds.setdefault(s, []).append(b)
    start = walk.cfg.block_of[lo]
    above, todo = {start}, [start]
    while todo:
        for p in preds.get(todo.pop(), ()):
            if p not in above:
                above.add(p)
                todo.append(p)
    return above


def _splits_above(prog: Any, walk: _UniformWalk, lo: int,
                  above: Optional[Set[int]] = None) -> List[Tuple[int, List[int]]]:
    """(branch row, its successor blocks) of every branch that may split the warp (``may_split_lanes``) and from
    which row ``lo`` is reachable. A way into a block that runs into a trap (``_UniformWalk.traps``) is no way, so
    a branch with one other way splits nothing."""
    cfg = walk.cfg
    out = []
    for b in sorted(_blocks_above(walk, lo) if above is None else above):
        succs = sorted({s for s, _kind in cfg.succ.get(b, ()) if s not in walk.traps})
        last = cfg.blocks[b][1] - 1
        if len(succs) >= 2 and may_split_lanes(prog.insts[last].text):
            out.append((last, succs))
    return out


def _loop_split(prog: Any, walk: _UniformWalk, lo: int, hi: int) -> Tuple[bool, Optional[int]]:
    """Whether the region ``[lo, hi]`` lies on a cycle, and if so the row of a branch that may split the warp with
    two ways that both lead back to the region, or None.

    Two groups of the warp run one block in different passes of a loop at once only where something split them
    and both come back to it, and then the block's write of a uniform register in one pass overwrites the value the
    other group still reads from its pass (for example `R2UR UV0, $i` in a loop). A branch
    with one way back, such as a loop's own back edge whose other way leaves the loop, sends only one group round,
    so it alone holds nothing. A block whose own branch splits the warp, or one after a block that does, is bind's
    and the driver's to judge (``loop_reason``).

    The marker code a block replaces is a loop of its own, its last row branching back to its first
    (`BRA.U UP0` on sm_120a), so where the region ends its block, that edge is not a way back."""
    cfg = walk.cfg
    b_lo, b_hi = cfg.block_of[lo], cfg.block_of[hi]
    tail = hi + 1 < cfg.blocks[b_hi][1]
    if b_lo not in walk.reach([s for s in walk.succ(b_hi) if tail or s != b_lo]):
        return False, None
    above = _blocks_above(walk, lo)
    for last, succs in _splits_above(prog, walk, lo, above):
        if sum(s in above for s in succs) >= 2:
            return True, last
    return True, None


def _exit_rows(walk: _UniformWalk, lo: int, hi: int) -> List[int]:
    """Every row outside ``[lo, hi]`` reachable from the region's exits, loop back around included."""
    cfg = walk.cfg
    b_hi = cfg.block_of[hi]
    tail = list(range(hi + 1, cfg.blocks[b_hi][1]))        # the region's last block may run on past it
    return tail + _rows_outside(cfg, walk.reach(walk.succ(b_hi)), lo, hi)


def _exit_uniform(m: Dict[str, Any], prog: Any, walk: _UniformWalk, lo: int, hi: int) -> Dict[str, int]:
    """The uniform units a row reachable from the region's exits writes outside it, each with such a row.

    A block whose own branch may split the warp lets its lanes leave at different times, so the lanes out first
    may run these rows, loop back around included, while the rest still use the block's uniform registers (for
    example, the block's UV4 took UR5, and the code after it ran `LDCU UR5` while the other
    lanes had yet to read it). bind keeps such a block's scratch off these units and refuses one it names or is
    bound to. Units the code after only reads are live there, so not free anyway, and a bound input both read
    is shared safely."""
    names = m["program"].names_of
    touched = _uniform_touch(prog, walk, _exit_rows(walk, lo, hi), writes_only=True)
    return {next(iter(names(1 << bit))): r for bit, r in sorted(touched.items(), key=lambda kv: kv[1])}


def regions_beside(facts: Any, others: Sequence[Tuple[int, int]]) -> Tuple[Dict[Tuple[int, int], int],
                                                                          Set[Tuple[int, int]]]:
    """Which of ``others``, the row ranges of the function's other blocks, may run beside this block:
    those a diverged group of the warp may reach, as {range: the branch row that may split the warp}, and those
    reachable from this block's exits, where a block that splits the warp itself sends its early lanes. Each block
    is matched and bound against the compiled function, where another block is marker code, so the driver uses
    this to keep a later block off the uniform units an earlier one beside it took."""
    if not others:
        return {}, set()
    with TIER_LOCK:
        m = stall_mods()
        prog, lo, hi = facts.program, facts.lo, facts.hi
        walk = _uniform_walk(m, prog, facts.liveness, facts.arch)
        row_of = {r: rng for rng in others for r in range(rng[0], rng[1] + 1)}
        diverged: Dict[Tuple[int, int], int] = {}
        for last, succs in _splits_above(prog, walk, lo):
            for r in _rows_outside(walk.cfg, walk.reach(succs), lo, hi):
                if r in row_of:
                    diverged.setdefault(row_of[r], last)
        exits = {row_of[r] for r in _exit_rows(walk, lo, hi) if r in row_of}
    return diverged, exits


def diverged_reason(facts: Any, unit: str) -> Optional[str]:
    """Why a diverged group of the warp holds ``unit`` (``RegionFacts.beside_held`` or ``diverged_uniform``), or
    None."""
    beside = (getattr(facts, "beside_held", None) or {}).get(unit)
    if beside is not None:
        return beside
    row = (getattr(facts, "diverged_uniform", None) or {}).get(unit)
    if row is None:
        return None
    return (f"the branch at {_row_at(facts, row)} may split the warp, and a uniform register is the whole warp's, so "
            "lanes on another path from it may read or overwrite it while this block runs")


def other_way_reason(facts: Any, unit: str) -> Optional[str]:
    """Why a group of the warp other than the block's own may use ``unit`` while the block writes it
    (``RegionFacts.beside_held`` or ``other_way_uniform``), or None. It is narrower than diverged_reason, which
    also holds what the block's own way uses."""
    beside = (getattr(facts, "beside_held", None) or {}).get(unit)
    if beside is not None:
        return beside
    hit = (getattr(facts, "other_way_uniform", None) or {}).get(unit)
    if hit is None:
        return None
    branch, row, verb = hit
    other = (f"{_row_at(facts, row)}, which lanes on another of its ways may run, {verb} {unit}" if row is not None
             else f"lanes on another of its ways may run this block too, so each group writes {unit}")
    return f"the branch at {_row_at(facts, branch)} may split the warp, and {other}"


def _row_at(facts: Any, row: int) -> str:
    try:
        return f"{int(facts.program.addrs[row]):#x} {facts.program.texts[row].strip().rstrip(';')!r}"
    except Exception:                                    # noqa: BLE001
        return f"row {row}"


def loop_reason(facts: Any, splits: bool) -> Optional[str]:
    """Why two groups of the warp may run this block in different passes of its loop at once, or None (the reported case;
    ``RegionFacts.on_cycle``, ``loop_split``, ``self_beside``). Then no uniform register may hold a value of the
    block's own: the other pass writes the same register. ``splits``: the block's own branch may split the warp."""
    if not getattr(facts, "on_cycle", False):
        return None
    if splits:
        return ("this block's own branch may split the warp and the block runs in a loop, so the lanes that leave it "
                "first may come round and run it again while the rest are still in it, and a uniform register is "
                "the whole warp's")
    row = getattr(facts, "loop_split", None)
    if row is not None:
        return (f"the branch at {_row_at(facts, row)} may split the warp and two of its ways lead back to this block, "
                "which runs in a loop, so two groups of lanes may run it in different passes at once, and a uniform "
                "register is the whole warp's")
    return getattr(facts, "self_beside", "") or None


def exit_reason(facts: Any, unit: str) -> Optional[str]:
    """Why a block that may split the warp itself cannot use ``unit`` (``RegionFacts.exit_uniform``), or None."""
    row = (getattr(facts, "exit_uniform", None) or {}).get(unit)
    if row is None:
        return None
    try:
        at = f"{int(facts.program.addrs[row]):#x} {facts.program.texts[row].strip().rstrip(';')!r}"
    except Exception:                                    # noqa: BLE001
        at = f"row {row}"
    return (f"this block's own branch may split the warp, and a uniform register is the whole warp's, so lanes "
            f"that leave the block first may run {at}, which writes {unit}, while the rest still use it")


def reach_blocks(cfg: Any, seeds: Iterable[int]) -> Set[int]:
    """The ``seeds`` blocks and every block reachable from them."""
    seen: Set[int] = set()
    stack = list(seeds)
    while stack:
        b = stack.pop()
        if b in seen:
            continue
        seen.add(b)
        for s, _kind in cfg.succ[b]:
            if s not in seen:
                stack.append(s)
    return seen


#: regflow's call roots: all-units gen unless a summary replaces it
_CALL_ROOTS = ("CALL", "CALLU", "CALLA")


def _call_fence_reachable(prog: Any, liv: Any, cfg: Any,
                          seeds: Iterable[int]) -> List[int]:
    """CALL rows reachable from ``seeds`` that regflow keeps as a full fence (no leaf summary, no system
    call)."""
    if getattr(liv, "callret_qualifies", False):
        return []
    sys_rows = set(getattr(liv, "syscalls", ()) or ())
    reach = reach_blocks(cfg, seeds)
    return [i for i, x in enumerate(prog.insts)
            if x.root in _CALL_ROOTS and i not in sys_rows
            and cfg.block_of[i] in reach]


def opaque_reachable(prog: Any, cfg: Any, seeds: Iterable[int]) -> List[int]:
    """Poisoned rows (no R/W rule) reachable from ``seeds``: regflow gens every unit there, which travels
    backward and makes everything look live at the region exit."""
    out: List[int] = []
    for b in sorted(reach_blocks(cfg, seeds)):
        lo_b, hi_b = cfg.blocks[b]
        for i in range(lo_b, hi_b):
            if getattr(prog.insts[i], "poison", False):
                out.append(i)
    return out


_CLASS_RANK = {"R": 0, "UR": 1, "P": 2, "UP": 3}


def _name_key(name: str) -> Tuple[int, int]:
    m = re.match(r"^(UR|UP|R|P)(\d+)$", name)
    if not m:
        return (9, 0)
    return (_CLASS_RANK[m.group(1)], int(m.group(2)))


def bits_of_names(names: Iterable[str], what: str) -> int:
    """Bitset of ``names``; sentinels drop out, any other unknown name refuses."""
    prog = stall_mods()["program"]
    bits = 0
    for n in names:
        if n in _SENTINELS:
            continue
        u = prog.unit_of(n)
        if u is None:
            raise InlineSassError(
                "bad_unit",
                f"{what} names {n!r}, which is not a register unit regflow models (want "
                "R0..R254, UR0..UR254, P0..P6, UP0..UP6, or a sentinel RZ/URZ/PT/UPT). "
                "Fix: pass the unit names the matcher learned from the marker rows")
        bits |= 1 << u
    return bits


def _refine_call_gens(prog: Any, liv: Any, rprog: Any) -> float:
    """Tighten regflow's leaf-callee summary at each CALL, in place -> ms spent (INLINE_SASS_CALLS.md §1).

    regflow gens the callee's whole footprint F (every unit it reads or writes, plus R1), which keeps a
    unit the callee only overwrites live back into the marker loop and refuses the region. The call needs
    G = live_in[entry] | the CALL's reads | R1. Sound: the first solution over-approximates liveness
    everywhere, since each RET flows to every continuation. One round; when it cannot run, F stays."""
    t0 = time.perf_counter()
    gens = getattr(liv, "_callret_gen", None)
    solve = getattr(liv, "_solve", None)
    if (not getattr(liv, "callret_qualifies", False) or not gens
            or solve is None or getattr(liv, "unresolved", False)):
        return 0.0
    a2i = {int(a): i for i, a in enumerate(prog.addrs)}
    r1 = 1 << rprog.R1_UNIT
    refined = dict(gens)
    changed = False
    for i, g in gens.items():
        x = prog.insts[i]
        if x.root != "CALL":
            continue                         # a RET's gen is its reads already
        m = _CALL_REL_TGT.match((x.text or "").strip())
        t = a2i.get(int(m.group(1), 16)) if m else None
        if t is None:
            return 0.0                       # keep F everywhere
        new = (liv.live_in[t] | x.reads | r1) & g
        if new != g:
            refined[i] = new
            changed = True
    if not changed:
        return round((time.perf_counter() - t0) * 1e3, 2)
    saved = (liv._callret_gen, liv.block_in, liv.block_out, liv.live_in, liv.live_out)
    try:
        liv._callret_gen = refined
        (liv.block_in, liv.block_out, liv.live_in, liv.live_out) = solve(getattr(liv, "_sys_gen", {}) or {})
    except Exception:                                    # noqa: BLE001
        (liv._callret_gen, liv.block_in, liv.block_out, liv.live_in, liv.live_out) = saved
    return round((time.perf_counter() - t0) * 1e3, 2)


def is_hidden_desc_arch(arch: str) -> bool:
    """Does ``arch`` keep its global-memory descriptor in a UR pair the text never prints (sm_80/86/87/89)?
    regflow's own answer."""
    return bool(stall_mods()["program"].is_hidden_desc_arch(arch))


def region_facts(*args, **kwargs):
    """Tier selection and consumption under one lock: liveness must run on the R/W model it selected
    (``LDCU.64 UR4, c[UR6][0x358]`` reads UR6:UR7 on sm_100a but only UR6 on sm_120a). RLock, so the
    nested load is fine; one process analyses one arch at a time."""
    with TIER_LOCK:
        return _region_facts_locked(*args, **kwargs)


def _check_region_args(texts: List[str], addrs: List[int], arch: str, regcount: int,
                       lo: int, hi: int) -> None:
    if not arch or not isinstance(arch, str):
        raise InlineSassError(
            "arch_unsupported",
            "region facts need the function's arch (e.g. 'sm_120a'); none "
            "was given. Fix: pass arch= from the cubin's .target line")
    if not isinstance(regcount, int) or regcount < 1:
        raise InlineSassError(
            "regcount_unknown",
            f"region facts need the function's declared regcount (got {regcount!r}): the budget ceiling "
            "and the reserve come from it. Fix: read EIATTR_REGCOUNT / cuobjdump for this function")
    n = len(texts)
    if n == 0 or len(addrs) != n:
        raise InlineSassError(
            "region_bounds",
            f"texts ({n}) and addrs ({len(addrs)}) must be the same "
            "non-empty length. Fix: pass one function's rows")
    if not (0 <= lo <= hi < n):
        raise InlineSassError(
            "region_bounds",
            f"region [{lo}, {hi}] is not inside the function's {n} rows. "
            "Fix: the region is [loop label row, back-edge BRA row]")


def _hidden_units(prog: Any, encodings: Optional[List[Any]], rprog: Any, arch: str) -> Set[str]:
    """The hidden descriptor units, decoded from each row's word (``row_desc_urs``). An older regflow
    misses the store-field roots, counted as reads here (mutating ``prog``), and over-reads
    compare-and-swap, which stays in liveness (the sound direction) but names no descriptor unit."""
    hidden_units: Set[str] = set()
    if encodings is None:
        return hidden_units
    for inst, enc in zip(prog.insts, encodings):
        urs = _row_desc_urs(rprog, arch, inst.text, enc)
        if urs and not rprog.hidden_desc_urs(arch, inst.root, enc):
            for u in urs:
                b = 1 << (rprog.CLASS_BASE["UR"] + u)
                inst.reads |= b
                inst.gen |= b
        hidden_units.update(f"UR{u}" for u in urs)
    return hidden_units


def _unresolved_refusal(name: str, texts: List[str], addrs: List[int], prog: Any, liv: Any,
                        call_rows: List[int], branch_targets) -> InlineSassError:
    calls = ""
    if call_rows:
        # a RET no return proof ties to its CALLs leaves the CFG unresolved too: name the CALLs
        i = call_rows[0]
        calls = (f" The function has {len(call_rows)} CALL row(s), first "
                 f"{addrs[i]:#x} {texts[i]!r}: a callee whose RET the "
                 "scheduler's return proof cannot tie to its CALLs also "
                 "leaves the control flow unresolved (help {topic: \"inline_sass\"}).")
    return InlineSassError(
        "cfg_unresolved",
        f"{name}: the control flow is not fully resolved (an indirect branch without "
        "compiler-proven targets, a branch to an address that is not a row, or a return that no "
        "proof ties to its CALL), so regflow makes every register live and no free set exists"
        + (f" (the jump-table record given was not accepted: "
           f"{prog.brx_refusal or 'a target is no block leader'})"
           if branch_targets and not liv.brx_resolved else "")
        + f".{calls} Fix: keep the __sass__ kernel free of "
        "jump tables without a record and of calls other than a leaf CALL.REL.NOINC to a "
        "local subroutine, or give the matcher the whole function with correct byte offsets",
        detail={"stats": dict(liv.cfg.stats), "brx_resolved": bool(liv.brx_resolved),
                "brx_refusal": getattr(prog, "brx_refusal", None),
                "call_rows": call_rows[:16]})


def _function_flow(m: Dict[str, Any], texts: List[str], addrs: List[int], *, arch: str, name: str,
                   branch_targets: Optional[Dict[int, Tuple[int, ...]]], ics: Optional[Sequence[Optional[int]]],
                   glue_reads: Optional[Dict[int, Set[str]]], syscalls: Sequence[int]
                   ) -> Tuple[Any, Any, Any, Set[str], List[int], Dict[str, float]]:
    """The whole function's program and liveness -> ``(program, liveness, tiers, hidden descriptor units,
    CALL rows, timings)``; refuses as region facts does when the control flow or liveness cannot be trusted."""
    rprog, rliv = m["program"], m["liveness"]
    encodings = _hidden_desc_encodings(rprog, texts, ics, arch, name)
    timings: Dict[str, float] = {}
    t0 = time.perf_counter()
    tiers = load_rw_tiers(arch)
    t1 = time.perf_counter()
    timings["rw_tiers"] = round((t1 - t0) * 1e3, 2)
    prog = rprog.Program(list(texts), list(addrs), name=name, arch=arch,
                         branch_targets=dict(branch_targets) if branch_targets else None,
                         encodings=encodings)
    hidden_units = _hidden_units(prog, encodings, rprog, arch)
    for row, units in (glue_reads or {}).items():
        prog.insts[row].gen &= ~bits_of_names(units, "glue_reads")
    t2 = time.perf_counter()
    timings["program"] = round((t2 - t1) * 1e3, 2)
    # the scheduler's CFG reads a BRX's landings only inside jump_table_landings (else a switch beside a
    # CALL leaves the return proof open)
    import contextlib
    landing_ctx: Any = contextlib.nullcontext()
    if branch_targets and m.get("cfg") is not None:
        landing_ctx = m["cfg"].jump_table_landings(
            {int(k): tuple(int(x) for x in v) for k, v in dict(branch_targets).items()},
            list(getattr(prog, "texts", None) or texts))
    with landing_ctx:
        liv = rliv.Liveness(prog, syscalls=syscalls, elect_waterfall=True)
    t3 = time.perf_counter()
    timings["liveness"] = round((t3 - t2) * 1e3, 2)
    call_rows = [i for i, x in enumerate(prog.insts) if x.root in _CALL_ROOTS]
    if liv.unresolved:
        raise _unresolved_refusal(name, texts, addrs, prog, liv, call_rows, branch_targets)
    timings["call_refine"] = _refine_call_gens(prog, liv, rprog)
    bad = liv.check_structural()
    if bad:
        raise InlineSassError(
            "liveness_structural",
            f"{name}: regflow's liveness broke its own invariant (live_out must cover the successors' "
            f"live_in) at {len(bad)} row(s), first row {bad[0][0]} ({texts[bad[0][0]]!r}). The free "
            "set cannot be trusted. Fix: report this function to the regflow owner; do not patch it",
            detail={"rows": [i for i, _b in bad[:16]]})
    return prog, liv, tiers, hidden_units, call_rows, timings


def _region_facts_locked(texts: List[str], addrs: List[int], *, arch: str,
                         regcount: int, lo: int, hi: int, bound_units: Set[str],
                         name: str = "kernel",
                         branch_targets: Optional[Dict[int, Tuple[int, ...]]] = None,
                         ics: Optional[Sequence[Optional[int]]] = None,
                         glue_reads: Optional[Dict[int, Set[str]]] = None,
                         syscalls: Sequence[int] = (),
                         flow: Optional[RegionFacts] = None
                         ) -> RegionFacts:
    """Liveness-precise register facts for the region ``[lo, hi]`` of one function.

    ``texts``/``addrs``: rows in regflow form (labels as addresses, :func:`rows_from_insns`) and their byte
    offsets; ``bound_units``: the units the matcher bound. A unit is free when it is live neither into the
    region nor after it, is not bound, not R1, not in the reserve ``{regcount-1, regcount-2}``, no earlier
    row may still read it late (``_late_held``) and it is under the budget ceiling.

    ``ics``: on the hidden-descriptor arches regflow decodes each global-memory op's descriptor pair from
    the word, so liveness counts it and the pair leaves every free set; without words it refuses.
    ``branch_targets``: the jump tables (jumptables.regflow_records); regflow resolves the CFG only when
    they cover every indirect site. ``glue_reads``: rows the patch deletes with the function's marker loops, and
    the units each reads only as glue (the lane guard and mask). Liveness ignores those reads, so a unit
    only glue reads is free to the block. ``syscalls``: the rows of calls to system routines the matcher
    follows (calls.call_sites), which liveness summarises by the routine's ABI (regflow.syscall). ``flow``: the
    facts of another region of this same function, whose program and liveness this region reuses instead of
    building them again; their build times stay in that region's ``timings_ms``."""
    m = stall_mods()
    rprog, rbudget = m["program"], m["budget"]
    _check_region_args(texts, addrs, arch, regcount, lo, hi)
    n = len(texts)
    if flow is None:
        prog, liv, tiers, hidden_units, call_rows, timings = _function_flow(
            m, texts, addrs, arch=arch, name=name, branch_targets=branch_targets, ics=ics,
            glue_reads=glue_reads, syscalls=syscalls)
    else:
        prog, liv, tiers, call_rows = flow.program, flow.liveness, flow.rw_tiers, list(flow.call_rows)
        hidden_units, timings = flow.hidden_desc_units, {}
    max_r = prog.max_r_index
    budget = rbudget.compute(max_r, regcount=regcount, arch=arch)
    reserve = vsass.reserved_r(regcount)
    bound_bits = bits_of_names(bound_units, "bound_units")
    in_lo = liv.live_in[lo]
    after = liv.live_in[hi + 1] if hi + 1 < n else 0
    # every successor of the region's last block but the loop head counts as "after" too
    cfg = liv.cfg
    b_hi, b_lo = cfg.block_of[hi], cfg.block_of[lo]
    exits: Set[int] = set()
    if hi + 1 < n:
        exits.add(cfg.block_of[hi + 1])
    for s, _kind in cfg.succ[b_hi]:
        if s != b_lo:
            exits.add(s)
            after |= liv.live_in[cfg.blocks[s][0]]
    # an opcode regflow cannot read gens every unit, making `after` meaningless
    opaque_rows = opaque_reachable(prog, cfg, exits)
    # likewise an unsummarised CALL, the region's own block included
    call_fence = _call_fence_reachable(prog, liv, cfg, exits | {b_lo})
    r1 = 1 << rprog.R1_UNIT
    # hidden descriptor URs are never free anywhere in the function
    hidden_bits = bits_of_names(hidden_units, "hidden_desc_units")
    # an earlier row's late read with no read barrier holds its sources past their last read
    late_bits, late_held = _late_held(m, prog, liv, ics, lo)
    # a uniform unit another group of the warp may read beside the block, past a branch that split it; and the
    # ones the code after the region writes, which a block that splits the warp itself must not use (bind)
    walk = _uniform_walk(m, prog, liv, arch)
    diverged_bits, diverged_uniform = _diverged_uniform(m, prog, walk, liv, lo, hi)
    other_way_uniform = _other_way_uniform(m, prog, walk, liv, lo, hi)
    exit_uniform = _exit_uniform(m, prog, walk, lo, hi)
    on_cycle, loop_split = _loop_split(prog, walk, lo, hi)
    busy =in_lo | after | bound_bits | r1 | hidden_bits | late_bits | diverged_bits
    cb = rprog.CLASS_BASE

    def free(kind: str, ceiling: int, skip: Set[int] = frozenset()) -> List[int]:
        top = min(ceiling, rprog.CLASS_SIZE[kind] - 1)
        base = cb[kind]
        return [u for u in range(0, top + 1) if u not in skip and not (busy >> (base + u)) & 1]

    ur_max = ur_max_index(arch)
    facts = RegionFacts(
        live_in_lo=set(rprog.names_of(in_lo)),
        live_in_after=set(rprog.names_of(after)),
        free_r=free("R", budget["max_index"], reserve),
        free_ur=free("UR", ur_max),
        free_p=free("P", 6),
        free_up=free("UP", 6),
        budget=budget,
        max_r_index=max_r,
        arch=arch,
        regcount=regcount,
        # growth is allowed on every arch; it costs occupancy, so the report says when
        grow_allowed=True,
        liveness=liv,
        program=prog,
        lo=lo, hi=hi,
        reserve=set(reserve),
        bound_units=set(bound_units),
        ur_max_index=ur_max,
        timings_ms=timings,
        rw_tiers=tiers,
        opaque_rows=opaque_rows,
        call_fence_rows=call_fence,
        call_rows=call_rows,
        hidden_desc_units=set(hidden_units),
        late_held=late_held,
        diverged_uniform=diverged_uniform,
        other_way_uniform=other_way_uniform,
        exit_uniform=exit_uniform,
        on_cycle=on_cycle,
        loop_split=loop_split,
    )
    return facts


# Global-memory roots that read the hidden descriptor in the store field (word bits [64:70)). LDGSTS: nvdisasm
# -plr marks UR4:UR5 read on an sm_89 cp.async.cg. a newer regflow's hidden_desc_urs lists it; kept for an
# older sass-isa (SASS_ISA_TOOLS).
_HIDDEN_DESC_STORE_FIELD = frozenset({"LDGSTS"})
# Compare-and-swap reads no descriptor: ATOMG.E.CAS / ATOM.E.CAS hold the swap register where the other
# stores and atomics hold the field (nvcc 13.4, sm_80 and sm_89: `nvdisasm -plr` marks no UR read on the CAS
# row, and ptxas loads the descriptor only for the kernel's other global ops). An older regflow
# reads that register number as a pair; the rule is kept for one.
_CAS_RE = re.compile(r"^(?:ATOMG|ATOM)(?:\.\w+)*\.CAS(?:\.|$)")
_ROW_GUARD = re.compile(r"^@!?U?P(?:\d|T)\s+")


def _row_opcode(text: str) -> str:
    body = _ROW_GUARD.sub("", (text or "").strip())
    return body.split()[0] if body.split() else ""


def _row_desc_urs(rprog: Any, arch: str, text: str, enc: Optional[Tuple[int, int]]) -> Tuple[int, ...]:
    if enc is None:
        return ()
    op = _row_opcode(text)
    if _CAS_RE.match(op):
        return ()
    urs = tuple(rprog.hidden_desc_urs(arch, op, enc))
    if not urs and op.split(".")[0] in _HIDDEN_DESC_STORE_FIELD:
        urs = tuple(rprog.hidden_desc_urs(arch, "STG", enc))
    return urs


def is_compare_and_swap(text: str) -> bool:
    """ATOMG.E.CAS / ATOM.E.CAS: a global-memory op that reads no descriptor on sm_80/sm_89."""
    return bool(_CAS_RE.match(_row_opcode(text)))


def row_desc_urs(arch: str, text: str, ic: Optional[int]) -> Tuple[int, ...]:
    """The descriptor UR units one row's 128-bit word ``ic`` reads on a hidden-descriptor arch
    (docs/INLINE_SASS.md §22): regflow ``program.hidden_desc_urs``, plus LDGSTS (the store field), less
    compare-and-swap (no field). () off those arches, without a word, or with field 63 (none)."""
    if ic is None or not is_hidden_desc_arch(arch):
        return ()
    mask = (1 << 64) - 1
    return _row_desc_urs(stall_mods()["program"], arch, text, (int(ic) & mask, int(ic) >> 64))


def _hidden_desc_encodings(rprog: Any, texts: Sequence[str],
                           ics: Optional[Sequence[Optional[int]]], arch: str,
                           name: str) -> Optional[List[Tuple[int, int]]]:
    """``Program``'s ``encodings=`` (each row's ``(lo64, hi64)``), None off the hidden-descriptor arches.
    There a missing word, or a regflow without ``hidden_desc_urs``, refuses: liveness blind to the hidden
    reads could hand the descriptor out as scratch (the ktime FunctionLiveness and sasstrace regs rule)."""
    hidden = getattr(rprog, "is_hidden_desc_arch", None)
    decode = getattr(rprog, "hidden_desc_urs", None)
    if hidden is not None and not hidden(arch):
        from rsi_core.arches import canonical_arch
        canon = canonical_arch(arch) if isinstance(arch, str) else None
        if canon and hidden(canon):
            # SM89 / sm89: Program would not decode under this spelling, so the descriptor would look free
            raise InlineSassError(
                "inline_sass_hidden_desc",
                f"{name}: arch {arch!r} is {canon}, a hidden-descriptor arch, but regflow "
                f"decodes the descriptor only under {canon!r}. Fix: pass arch={canon!r}")
        return None
    n = len(texts)
    if hidden is None or decode is None:
        raise InlineSassError(
            "inline_sass_hidden_desc",
            f"{name}: the regflow loaded predates program.hidden_desc_urs, so it cannot see the hidden "
            f"global-memory descriptor {arch} reads. Fix: update sass-isa (SASS_ISA_TOOLS) to the tree's own")
    missing = ([] if ics is not None and len(ics) == n else list(range(n)))
    if not missing:
        missing = [i for i, ic in enumerate(ics) if ic is None]
    if missing:
        raise InlineSassError(
            "inline_sass_hidden_desc",
            f"{name}: on {arch} every global-memory op reads a uniform descriptor pair its "
            f"text never prints, and only the instruction word names it; {len(missing)} of "
            f"{n} row(s) came without a word (first row {missing[0]}), so the free set "
            "cannot be proven. Fix: match from the cubin (match_cubin / decode_functions), "
            "which keeps every row's 128-bit word, or pass ics= to match_rows",
            detail={"rows_without_word": missing[:16], "arch": arch})
    mask = (1 << 64) - 1
    return [(int(ic) & mask, int(ic) >> 64) for ic in ics]



def call_return_proofs(texts: List[str], addrs: List[int],
                       pairs: Iterable[Tuple[int, int]], *, arch: str,
                       function: str,
                       indirect_targets: Optional[Dict[int, Iterable[int]]] = None
                       ) -> Dict[int, Tuple[bool, Any]]:
    """``{call_row: (True, carrier registers) | (False, why)}`` per ``(bake_row, call_row)``: sass-isa's
    return-address proof, the licence kernelbox asks before it re-bakes a moved CALL's return pc.

    ``texts`` are regflow-form rows; a ``RET.REL`` based on the function's own symbol is rewritten to its
    first pc, as the proof reads it. ``indirect_targets`` names jump-table landings (else a BRX makes the
    proof refuse). A missing or raising proof reads as unproven, never a pass."""
    pairs = list(pairs)
    if not pairs:
        return {}
    try:
        ra = stall_mods()["retaddr"]
    except InlineSassError as e:
        return {c: (False, f"the return-address proof is unavailable ({e})") for _d, c in pairs}
    rtexts = own_ret_base(texts, addrs, function)
    kw: Dict[str, Any] = {}
    if indirect_targets:
        kw["indirect_targets"] = {int(k): tuple(int(x) for x in v) for k, v in dict(indirect_targets).items()}
    out: Dict[int, Tuple[bool, Any]] = {}
    # the scheduler's CFG reads a BRX's landings only inside jump_table_landings
    import contextlib
    landing_ctx: Any = contextlib.nullcontext()
    if indirect_targets:
        try:
            cfg_mod = stall_mods().get("cfg")
            by_addr = {int(addrs[int(k)]): tuple(int(addrs[int(t)]) for t in v)
                       for k, v in dict(indirect_targets).items()}
            landing_ctx = cfg_mod.jump_table_landings(by_addr, list(rtexts))
        except Exception:                                # noqa: BLE001
            landing_ctx = contextlib.nullcontext()       # unproven, never a pass
    shared: dict = {}  # one classification and walk of these rows for every CALL
    with TIER_LOCK, landing_ctx:
        load_rw_tiers(arch)
        for d, c in pairs:
            if d is None:
                out[c] = (False, "no row bakes its return pc")
                continue
            try:
                out[c] = ra.proven_return_address(list(rtexts), [int(a) for a in addrs], int(d), int(c),
                                                  shared=shared, **kw)
            except Exception as e:                       # noqa: BLE001
                out[c] = (False, f"the proof raised {type(e).__name__}: {e}")
    return out


def _row_ok(facts: RegionFacts, row: int, what: str) -> None:
    if not (0 <= row < facts.program.n):
        raise InlineSassError(
            "region_bounds",
            f"{what} row {row} is outside the function's {facts.program.n} rows")


_CALL_REL_TGT = re.compile(r"^CALL\.REL\.NOINC\s+(?:PT\s*,\s*)?(0x[0-9a-fA-F]+)\s*;?\s*$")


def _with_call_edges(facts: RegionFacts) -> Any:
    """regflow's CFG plus an edge from each ``CALL.REL.NOINC`` into its callee, for dominance only
    (``call_edge_cfg``)."""
    return call_edge_cfg(facts.liveness.cfg, facts.program)


def _cfg_rederive() -> Any:
    """sass_sched.cfg's edge re-derivation, or None on an older sass-isa."""
    return getattr(stall_mods()["cfg"], "rederive", None)


def call_edge_cfg(cfg: Any, prog: Any, *, strict: bool = False) -> Any:
    """``cfg`` (regflow's, over ``prog``) plus an edge from each ``CALL.REL.NOINC`` into its callee.

    regflow makes a callee a root of its own, so nothing dominates a call continuation and a descriptor
    load above the first CALL never dominated a marker loop below it, and a walk from the entry never
    reached the callee. The callee is entered only by its CALLs, so with these edges dominance is sound
    (ktime FunctionLiveness.adopt_call_edges). Without ``rederive`` (an older sass-isa) the plain CFG stays:
    the conservative answer for dominance; ``strict`` (a walk that must reach every callee) refuses
    ``cfg_call_edges`` instead when the program holds a CALL."""
    rederive = _cfg_rederive()
    if rederive is None or not hasattr(cfg, "_replace"):
        calls = [i for i, x in enumerate(prog.insts) if x.root == "CALL"]
        if strict and calls:
            raise InlineSassError(
                "cfg_call_edges",
                f"row {calls[0]} is a CALL, and the loaded sass-isa CFG cannot add its callee edge "
                "(sass_sched.cfg.rederive). Fix: update sass-isa (SASS_ISA_STALL) to the tree's own")
        return cfg
    a2i = {int(a): i for i, a in enumerate(prog.addrs)}
    added = []
    for i, x in enumerate(prog.insts):
        if x.root != "CALL":
            continue
        m = _CALL_REL_TGT.match((x.text or "").strip())
        t = a2i.get(int(m.group(1), 16)) if m else None
        if t is not None:
            added.append((cfg.block_of[i], cfg.block_of[t], "call"))
    return _with_edges(cfg, added)


def _call_flow(g: Any, texts: List[str], addrs: List[int], metas: List[Any], cfgm: Any,
               landings: Dict[int, Tuple[int, ...]]) -> Any:
    """``g`` (sass_sched.cfg's CFG) with the flow a may-analysis follows across calls. build_cfg gives a
    CALL only its continuation and makes its callee a root of its own, so a write pending at the CALL
    never reached the callee's rows, one of which may be a BSYNC that resumes in the caller, and one
    pending at the callee's RET never reached the row after the CALL. Each live CALL
    whose callee is a row gains an edge into it, and each RET its callee reaches gains one to the row after
    each of its CALLs.

    Those edges are the only returns there are when every RET returns below a CALL of its callee, so any RET
    sass_sched.cfg.unknown_transfers leaves open refuses: one ReturnProof does not tie to its callee's CALLs,
    and every RET when a CALL's target is a register, a path from the entry meets a RET, or a proven jump
    table (``landings``, row-keyed) lands inside a callee.

    Returns the graph and the CALLs whose target is a register: no edge says where those go, so
    :func:`uniform_writes_pending` refuses one that may issue with a write pending."""
    old = InlineSassError(
        "cfg_call_edges",
        f"row {next(i for i, m in enumerate(metas) if m[3] == 'CALL')} is a CALL, and the loaded sass-isa CFG "
        "cannot follow it (sass_sched.cfg.rederive, unknown_transfers with landings, dead_transfer, call_target). "
        "Fix: update sass-isa (SASS_ISA_STALL) to the tree's own")
    if _cfg_rederive() is None or not all(hasattr(cfgm, a) for a in
                                          ("unknown_transfers", "dead_transfer", "call_target")):
        raise old
    try:
        u = cfgm.unknown_transfers(texts, addrs, metas, cfg=g, landings=landings)
    except TypeError:       # an unknown_transfers that takes no landings
        raise old from None
    if u.rets:
        k = min(u.rets)
        why = ("a CALL's target is a register, so any RET may be where it returns from" if u.calls else
               "ReturnProof does not tie it to its callee's CALLs" if k in u.unproven else
               "a path from the entry, or a proven jump table into a callee, reaches it")
        raise InlineSassError(
            "cfg_unresolved",
            f"row {k} {texts[k]!r} returns, and no proof ties its return to the row after a CALL of its "
            f"callee ({why}), so which uniform-register writes are pending at an EXIT is unknown; refusing "
            "rather than guessing", detail={"row": k, "open_returns": sorted(u.rets),
                                            "unproven_returns": sorted(u.unproven),
                                            "register_calls": sorted(u.calls)})
    a2i = {int(a): i for i, a in enumerate(addrs)}
    callers: Dict[int, List[int]] = {}
    for i, m in enumerate(metas):
        # a CALL that never transfers (its guard is false) names no callee, as unknown_transfers reads it
        if m[3] != "CALL" or cfgm.dead_transfer(m[3], texts[i]):
            continue
        t = cfgm.call_target(texts[i], a2i.get)
        if t is not None:
            callers.setdefault(t, []).append(i)
    added = []
    for f, cs in callers.items():
        fb = g.block_of[f]
        added += [(g.block_of[c], fb, "call") for c in cs]
        seen: Set[int] = set()
        todo = [fb]
        while todo:
            b = todo.pop()
            if b in seen:
                continue
            seen.add(b)
            if metas[g.blocks[b][1] - 1][3] == "RET":
                # a return edge is a "call" edge too, as liveness.apply_cfg_overlay names it (cfg.EDGE_KINDS)
                added += [(b, g.block_of[c + 1], "call") for c in cs if c + 1 < len(texts)]
            todo.extend(v for v, _k in g.raw_succ[b])
    return _with_edges(g, added), sorted(u.calls)


def _with_edges(cfg: Any, added: Iterable[Tuple[int, int, str]]) -> Any:
    """``cfg`` (sass_sched.cfg's CFG) with the block edges ``added`` (from, to, kind) and its order derived
    again; ``cfg`` itself when every edge is already there (an edge to the same block counts, whatever its
    kind)."""
    nb = len(cfg.blocks)
    edges = [list(cfg.raw_succ[b]) for b in range(nb)]
    new = 0
    for b, tb, kind in added:
        if all(v != tb for v, _k in edges[b]):
            edges[b].append((tb, kind))
            new += 1
    if not new:
        return cfg
    edges = [sorted(set(es)) for es in edges]
    raw_succ, rpo, entries, succ, pred, back = _cfg_rederive()(nb, edges)
    return cfg._replace(succ=succ, pred=pred, rpo=rpo, entries=entries,
                        raw_succ=raw_succ, back_edges=back,
                        loop_headers={v for _u, v in back})


def dominates_row(facts: RegionFacts, def_row: int, region_lo: int) -> bool:
    """True when every path from the entry to ``region_lo`` passes ``def_row`` (block dominance over the
    call-edge CFG, program order inside a block; multi-root joins give False)."""
    _row_ok(facts, def_row, "def")
    _row_ok(facts, region_lo, "region")
    cfg = _with_call_edges(facts)
    if facts._idoms is None:
        facts._idoms = stall_mods()["cfg"].dominators(cfg)
    db, rb = cfg.block_of[def_row], cfg.block_of[region_lo]
    if not stall_mods()["cfg"].dominates(facts._idoms, db, rb):
        return False
    return db != rb or def_row < region_lo


def rows_defining(facts: RegionFacts, unit: str) -> List[int]:
    """Rows that write ``unit``, predicated writes included."""
    bit = bits_of_names([unit], "rows_defining")
    if not bit:
        return []
    return [i for i, inst in enumerate(facts.program.insts) if inst.writes & bit]


def defs_at(facts: RegionFacts, row: int) -> Set[str]:
    """Unit names row ``row`` writes, per the loaded R/W tiers."""
    _row_ok(facts, row, "defs_at")
    return set(stall_mods()["program"].names_of(facts.program.insts[row].writes))


def outside_reader(facts: RegionFacts, def_row: int, units: Set[str],
                   deleted: Set[int],
                   calls: Optional[Dict[int, FrozenSet[int]]] = None
                   ) -> Tuple[Optional[int], bool]:
    """``(outside_row, saw_deleted_reader)`` for the D20 sweep: the first row outside ``deleted`` that may
    read ``units`` on a path from ``def_row`` before all of them are unconditionally redefined, and whether
    a deleted reader was reached (a def no deleted row reads is dead code, not marker residue).

    Fail-closed: a poison/unknown row reads everything, a predicated write never kills, a kill must cover
    every unit. A followed CALL (``calls``: CALL row -> callee body rows) reads what its body reads; any
    other CALL reads everything."""
    _row_ok(facts, def_row, "outside_reader")
    W = bits_of_names(units, "outside_reader")
    if not W:
        return None, False
    insts = facts.program.insts
    cfg = facts.liveness.cfg
    n = facts.program.n

    def succs(r: int) -> List[int]:
        b = cfg.block_of[r]
        if r + 1 < n and cfg.block_of[r + 1] == b:
            return [r + 1]
        return [cfg.blocks[sb][0] for sb, _k in cfg.succ.get(b, ())]

    saw_deleted = False
    seen: Set[int] = set()
    stack = succs(def_row)
    while stack:
        r = stack.pop()
        if r in seen:
            continue
        seen.add(r)
        inst = insts[r]
        if r not in deleted and inst.root in _CALL_ROOTS and calls \
                and r in calls:
            hit = next((k for k in sorted(calls[r])
                        if insts[k].poison or insts[k].unknown
                        or insts[k].reads & W), None)
            if hit is not None:
                return hit, saw_deleted
            stack.extend(succs(r))
            continue
        if r not in deleted and (inst.poison or inst.unknown
                                 or inst.root in _CALL_ROOTS):
            # regflow's CFG does not enter a callee, so an unfollowed CALL reads it all (INLINE_SASS_CALLS.md §1)
            return r, saw_deleted
        if inst.reads & W:
            if r not in deleted:
                return r, saw_deleted
            saw_deleted = True
        if inst.kills and (inst.kill & W) == W:
            continue
        stack.extend(succs(r))
    return None, saw_deleted


def uniform_sibling_reader(facts: RegionFacts, def_row: int, units: Set[str],
                           deleted: Set[int],
                           calls: Optional[Dict[int, FrozenSet[int]]] = None
                           ) -> Optional[int]:
    """A row outside ``deleted`` that may read the uniform ``units`` ``def_row`` writes on a path a diverged
    warp runs beside it, or None. A UR is one per warp, so the other side of a branch that reaches
    ``def_row`` may read the write, which ``outside_reader``'s one-lane walk cannot see.

    Assumed, not proven: a side that redefines every unit before reading reads its own value; two sides
    handing a uniform register to each other (spin-waits on uniform flags) defeat the walk."""
    _row_ok(facts, def_row, "uniform_sibling_reader")
    uni = {u for u in units if u.startswith("UR") or u.startswith("UP")}
    W = bits_of_names(uni, "uniform_sibling_reader") if uni else 0
    if not W:
        return None
    insts = facts.program.insts
    cfg = facts.liveness.cfg
    n = facts.program.n

    def succs(r: int) -> List[int]:
        b = cfg.block_of[r]
        if r + 1 < n and cfg.block_of[r + 1] == b:
            return [r + 1]
        return [cfg.blocks[sb][0] for sb, _k in cfg.succ.get(b, ())]

    nexts = [succs(r) for r in range(n)]
    preds: List[List[int]] = [[] for _ in range(n)]
    for r, ss in enumerate(nexts):
        for x in ss:
            preds[x].append(r)
    back, todo = {def_row}, [def_row]
    while todo:
        for x in preds[todo.pop()]:
            if x not in back:
                back.add(x)
                todo.append(x)
    stack = [x for d in back if len(set(nexts[d])) > 1 for x in nexts[d]]
    seen: Set[int] = set()
    while stack:
        r = stack.pop()
        if r in seen:
            continue
        seen.add(r)
        if r == def_row:
            continue                    # its own path: outside_reader's walk
        inst = insts[r]
        if r not in deleted:
            if inst.root in _CALL_ROOTS and calls and r in calls:
                hit = next((k for k in sorted(calls[r])
                            if insts[k].poison or insts[k].unknown
                            or insts[k].reads & W), None)
                if hit is not None:
                    return hit
            elif inst.poison or inst.unknown or inst.root in _CALL_ROOTS:
                return r
            elif inst.reads & W:
                return r
        if inst.kills and (inst.kill & W) == W:
            continue
        stack.extend(nexts[r])
    return None


def rows_from_insns(insns: Iterable[Any]) -> Tuple[List[str], List[int]]:
    """``(texts, addrs)`` in regflow form from one function's ``nvtools.Insn`` records: labels bind the next
    row's address and references become hex addresses (:func:`matcher.label_texts`). A local label the records
    lack refuses, ptxas's internal subroutine's as much as a ``.L_`` one; a symbol stays as text, such as the
    function's own name in a RET.REL.NODEC or another function's in a CALL.ABS."""
    rows: List[Tuple[int, str]] = []
    pending: List[str] = []
    label_addr: Dict[str, int] = {}
    funcs: Set[str] = set()
    for ins in insns:
        if getattr(ins, "label", None) and ins.idx < 0:
            pending.append(ins.label)
            continue
        funcs.add(ins.func)
        for lbl in pending:
            label_addr[lbl] = ins.addr
        pending = []
        rows.append((ins.addr, ins.sass.strip().rstrip(";").strip()))
    if len(funcs) > 1:
        raise InlineSassError(
            "region_bounds",
            f"rows_from_insns got rows of {len(funcs)} functions "
            f"({sorted(funcs)}); pass one function at a time")

    def unknown(lbl: str) -> None:
        if lbl.startswith((".L_", "$__internal_")):
            raise InlineSassError(
                "cfg_unresolved",
                f"branch or call target {lbl} is not a label of this function; regflow cannot "
                "place the edge. Fix: pass the whole function including its label records")

    return label_texts([t for _a, t in rows], label_addr, unknown), [a for a, _t in rows]


#: A uniform-register destination (UR/UP; URZ/UPT are no destination).
_UNIFORM_UNIT_RE = re.compile(r"^U(?:R|P)\d+$")
#: An unguarded full drain of one scoreboard (``DEPBAR.LE SBn, 0x0``).
_DEPBAR_DRAIN_RE = re.compile(
    r"^DEPBAR(?:\.LE)?\s+SB(\d)\s*,\s*(?:0x0+|0)\s*;?$")


def uniform_writes_pending(texts: List[str], addrs: List[int],
                           controls: List[Dict[str, int]],
                           rows: Iterable[int], *, arch: str,
                           branch_targets: Optional[Dict[int, Tuple[int, ...]]] = None
                           ) -> Dict[int, int]:
    """Per row of ``rows``: the scoreboards on which a uniform-register write may still be pending when it
    issues, after its own wait bits.

    ptxas never lets an EXIT issue with one pending (sm_120a corpus: 0 against 1,793 waited; sm_100a 0
    against 2,086) though it leaves vector writes pending freely, so a block's EXIT does the same (D21, §7.2).
    A may-analysis over sass_sched's CFG: a setter that may run sets its bit, any wait bit retires its index
    (verify_barriers' counter semantics), an unguarded ``DEPBAR.LE SBn, 0x0`` drains n, and an unknown row
    counts as a uniform write. A callee runs with what is pending at its CALL and hands what is pending at its
    RET to the row after the CALL (:func:`_call_flow`). Unresolved control flow refuses unless
    ``branch_targets`` proves the BRX, and so do a RET no proof ties to the row after a CALL of its callee
    and a CALL whose target is a register that may issue with a write pending."""
    mods = stall_mods()
    cfgm, rw = mods["cfg"], mods["sass_rw"]
    n = len(texts)
    if not (len(addrs) == len(controls) == n):
        raise InlineSassError(
            "cfg_unresolved", f"uniform_writes_pending: {n} texts, "
            f"{len(addrs)} addrs and {len(controls)} controls")
    with TIER_LOCK:
        load_rw_tiers(arch)
        metas = cfgm.metas_for(texts)
        g = cfgm.build_cfg(texts, addrs, metas)
        proven_sites = 0
        landings: Dict[int, Tuple[int, ...]] = {}   # the proven jump tables, row-keyed, for _call_flow
        if g.stats.get("term_indirect") and branch_targets:
            # the jump tables' proven edges; every indirect transfer must be one of them
            prog = mods["program"].Program(list(texts), list(addrs), arch=arch,
                                            branch_targets=dict(branch_targets))
            if prog.brx_targets:
                g2, ok = mods["liveness"].apply_brx_overlay(g, prog)
                if ok:
                    g, proven_sites = g2, len(prog.brx_targets)
                    a2i = {int(a): i for i, a in enumerate(addrs)}
                    landings = {a2i[int(a)]: tuple(a2i.get(int(t), -1) for t in ts)
                                for a, ts in branch_targets.items() if int(a) in a2i}
        bad = {k: v for k, v in g.stats.items()
               if k in ("bra_unresolved", "term_indirect", "bssy_unresolved")
               and v and not (k == "term_indirect" and v == proven_sites)}
        if bad:
            raise InlineSassError(
                "cfg_unresolved",
                f"the patched function has control flow the scheduler's CFG cannot resolve ({bad}), so which "
                "uniform-register writes are pending at an EXIT is unknown; refusing rather than guessing")
        sets = [0] * n
        drains = [0] * n
        for i, t in enumerate(texts):
            c = controls[i]
            drains[i] = int(c.get("wait_mask", 0)) & 0x3F
            body = t.strip()
            if not body.startswith("@"):
                m = _DEPBAR_DRAIN_RE.match(body)
                if m:
                    drains[i] |= 1 << int(m.group(1))
            w = int(c.get("wr_barrier", 7))
            if not 0 <= w < 6:
                continue
            try:
                cls = rw.classify(body)
            except Exception:
                cls = None
            # metas[i][1] adds the scheduler's refined writes (a UR2UP's mask-selected UPs)
            if cls is None or getattr(cls, "unknown", False) or any(
                    _UNIFORM_UNIT_RE.match(str(u))
                    for u in set(cls.writes) | set(metas[i][1])):
                sets[i] = 1 << w
        call_rows = [i for i in range(n) if metas[i][3] == "CALL"]
        register_calls: List[int] = []
        if call_rows:
            # a row no path from the entry reaches, such as a callee of a CALL whose target is a register,
            # may run at any CALL: the CALL sets whatever such a row sets (INLINE_SASS_CALLS.md §3). Read
            # before the call edges, which reach every callee a CALL names: a register CALL may enter one
            # too, and kept that charge only this way
            reach: Set[int] = set()
            todo = [0] if g.blocks else []
            while todo:
                b = todo.pop()
                if b in reach:
                    continue
                reach.add(b)
                todo.extend(v for v, _k in g.succ.get(b, ()))
            callee_sets = 0
            for i in range(n):
                if g.block_of[i] not in reach:
                    callee_sets |= sets[i]
            for i in call_rows:
                sets[i] |= callee_sets
            # a CALL.ABS names another function, which returns below it: no edge and no proof to read
            if any(".ABS" not in texts[i].split("`")[0] for i in call_rows):
                g, register_calls = _call_flow(g, texts, addrs, metas, cfgm, landings)

    def step(i: int, v: int) -> int:
        return (v & ~drains[i]) | sets[i]

    def transfer(b: int, v: int) -> int:
        lo, hi = g.blocks[b]
        for i in range(lo, hi):
            v = step(i, v)
        return v

    def join(incoming) -> int:
        v = 0
        for _src, _kind, x in incoming:
            v |= x
        return v

    ins, _outs = cfgm.run_dataflow(g, transfer, join, 0)

    def at(r: int) -> int:
        b = g.block_of[r]
        v = ins.get(b, 0)
        for i in range(g.blocks[b][0], r):
            v = step(i, v)
        return v & ~drains[r]

    # a CALL whose target is a register may enter any row and carry what is pending there to a BSYNC that
    # resumes past a drain, or to an EXIT. With nothing pending it carries nothing the walk from that row
    # lacks, and a RET it may reach has refused already (_call_flow); otherwise refuse
    for k in register_calls:
        bits = at(k)
        if bits:
            sbs = ", ".join(f"SB{b}" for b in range(6) if bits >> b & 1)
            raise InlineSassError(
                "cfg_unresolved",
                f"row {k} {texts[k]!r} is a CALL whose target is a register, and a uniform-register write may "
                f"still be pending on {sbs} when it issues; it may enter any row, so which writes are pending at "
                "an EXIT is unknown; refusing rather than guessing", detail={"row": k, "pending_mask": bits})
    return {r: at(r) for r in rows}
