"""One regflow Program + Liveness per function, and the free-set queries ktime plans on."""
from __future__ import annotations

import re
from collections import deque
from copy import copy
from dataclasses import dataclass
from functools import reduce
from operator import or_
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rsi_core.arches import ur_max_index
from rsi_core.sass_text import depbar_drains, depbar_form, guard_may_skip, may_skip

from ..inline_sass import regflow_edge as _rfe
from ..sasstext import own_ret_base
from ..schedule import hi_fields
from . import maxnreg as _maxnreg
from .model import (PROBE_POINTER, KTIME_ARCHES, KtimeError, UR_SILICON_MAX,
                    plain_bar_release_keep, reuse_windows, row_ref)
from .facts import _EXIT_ROOTS
from .regcount import REG_ALLOC_STEP, REG_FLOOR, _declared_count

# ptxas keeps the global-memory descriptor here. It is ours only if dead at every row.
UR_DESCRIPTOR_PAIR = (4, 5)

# regflow gens the whole file at these unless it summarises the callee (a leaf
# CALL.REL.NOINC, or a declared system call).
_CALL_ROOTS = frozenset({"CALL", "CALLU", "CALLA", "RET", "RETU", "LONGJMP"})


@dataclass
class UnitBudget:
    """The unit indices a home may occupy. ``r_max`` is declared - 3 (the top two are
    reserved); ``r_fresh`` are indices growth added, free at every row."""
    r_max: int
    r_bound: str
    r_reserve: frozenset
    ur_max: int  # min(regflow's ceiling, UR79)
    ur_max_regflow: int
    ur_descriptor_free: bool
    r_declared: int
    r_fresh: frozenset


def sum_bits(events) -> int:
    """The bits of the holds every allocation respects. A kernel's own UR write still in flight
    (``_UR_LANDS``) is kept apart: it binds only a UR lent across a firing's rows."""
    return reduce(or_, (e[2] for e in events if e[4] != _UR_LANDS), 0)


def _ur_landing_bits(events) -> int:
    return reduce(or_, (e[2] for e in events if e[4] == _UR_LANDS), 0)


# Warpgroup MMAs read their registers and write accumulators after they issue, until a
# WARPGROUP.DEPBAR retires their group.
_WGMMA_ROOTS = frozenset({"HGMMA", "IGMMA", "QGMMA", "BGMMA"})

_WGMMA_TAG = "wgmma"

# THE BORROWED RING: a kernel row's write to a UR that lands after the row issues (a write
# barrier, or a variable-latency root whose barrier ptxas elided). Until the kernel waits for it
# or touches the register, a firing's own write to that UR could land first and be lost.
_UR_LANDS = "ur-lands"

_NONE: frozenset = frozenset()

_WGMMA_RETIRE_ALL = re.compile(r"^WARPGROUP\.DEPBAR\.LE\s+gsb0\s*,\s*0x0\s*;?$")


class FunctionLiveness:
    """One regflow Program + Liveness for one function, plus free-set queries.

    Queries return unit indices. ``abi_calls`` are system-routine CALL rows (printf,
    assert) the caller proved to be ptxas's idiom; regflow reads them through the ABI, and
    what the routine may clobber counts as written at the CALL row, so a home lives across
    the call only in a register the routine keeps.
    """

    def __init__(self, texts: Sequence[str], addrs: Sequence[int], *,
                 arch: str, regcount: int, function: str = "kernel",
                 bound_units: Iterable[str] = (),
                 his: Optional[Sequence[int]] = None,
                 grow: bool = False,
                 declared_regcount: Optional[int] = None,
                 branch_targets: Optional[Iterable[int]] = None,
                 reuse_ports: Optional[Sequence] = None,
                 reuse_succ: Optional[Sequence] = None,
                 abi_calls: Iterable[int] = (),
                 ics: Optional[Sequence[int]] = None,
                 labels: Optional[Dict[str, int]] = None,
                 indirect_targets: Optional[Dict[int, Sequence[int]]] = None,
                 exit_rows: Optional[Iterable[int]] = None,
                 call_regions: Optional[Sequence[Tuple[int, int]]] = None,
                 return_holds: Sequence[Tuple[Sequence[str], Sequence[int]]] = ()):
        """``indirect_targets``: {BRX row: target rows}, the cubin's compiler-proven jump
        targets. ``ics``: the 128-bit words, required on sm_80/sm_89 where global ops read a
        UR descriptor their text does not print. ``labels`` only word refusals.
        ``exit_rows``: the EXITs a timed warp leaves by (a block range's copy, whose
        original's EXITs no timed warp reaches); None: every EXIT. ``call_regions``: row ranges of
        bodies that call only themselves (blocks.call_regions), so dominance takes a RET's
        return edges into its own range only. ``return_holds``: ``[(registers, live rows)]`` per
        local CALL (``regsite.sites.retaddr_proofs``), the return-address registers busy on
        those rows (_hold_return_addresses)."""
        self._timed_exits = (None if exit_rows is None
                             else tuple(sorted(int(x) for x in exit_rows)))
        self._call_regions = (None if call_regions is None
                              else tuple((int(a), int(b)) for a, b in call_regions))
        self.abi_calls = frozenset(int(i) for i in abi_calls)
        self.labels = dict(labels) if labels else None
        self.indirect_targets = (
            {int(k): tuple(int(t) for t in v) for k, v in indirect_targets.items()}
            if indirect_targets else None)
        _check_rows(texts, addrs, arch=arch, regcount=regcount, his=his)
        # Snapshot: callers may later edit the lists they supplied.
        self._inputs = (tuple(texts), tuple(addrs),
                        tuple(his) if his is not None else None)
        texts, addrs, his = self._inputs
        self._stalls = tuple(_stalls_from_his(his)) if his is not None else None
        self._yields = (tuple((int(h) >> 45) & 1 for h in his)
                        if his is not None else None)
        self.arch = arch
        self.function = function
        self.regcount = regcount
        self.declared_regcount = _declared_count(regcount, grow,
                                                  declared_regcount)
        self.grow = self.declared_regcount > regcount
        self.n = len(texts)
        self.bound_units = tuple(bound_units)
        m = _rfe.stall_mods()
        self._build_regflow(m, ics)
        self.cfg = self.liveness.cfg
        self._dom_cfg = self.cfg
        self._dom_src = None
        self._dom_reach: Dict[int, frozenset] = {}
        # Union graphs adopt_call_edges built, keyed by caller graph identity; budget views
        # share them through a shallow copy.
        self._adopted: Dict[int, tuple] = {}
        self._cfg_extra: Dict[int, tuple] = {}
        self.bound_bits = _rfe.bits_of_names(self.bound_units, "bound_units")
        self._check_trustworthy()
        self._busy_sets(m, his)
        self._hold_return_addresses(return_holds)
        self._cap_registers(texts)
        self._reuse_model(texts, his, branch_targets, reuse_ports, reuse_succ)
        self._suffix: Dict[int, List[int]] = {}
        self._reach_blocks: Dict[int, frozenset] = {}
        self._ranges: Dict[tuple, "_Range"] = {}
        self._reach_busy: Dict[int, int] = {}
        self._to_exit: Dict[int, int] = {}
        self._idoms: Dict[int, Optional[int]] = {}
        self._all_busy = reduce(or_, self._row_busy, 0)
        self.budget_units = self._unit_budget()

    def _build_regflow(self, m: dict, ics: Optional[Sequence[int]]) -> None:
        """regflow's Program, Liveness and register budget for these rows."""
        texts, addrs, _his = self._inputs
        arch, function, n = self.arch, self.function, self.n
        hidden = getattr(m["program"], "is_hidden_desc_arch", None)
        if hidden is None or hidden(arch):
            if ics is None or len(ics) != n or hidden is None:
                raise KtimeError(
                    "ktime_arch",
                    f"{function}: on {arch} global memory ops read a UR "
                    f"descriptor their text does not print, so the liveness "
                    f"needs the instruction words (FunctionLiveness ics=)"
                    + ("" if hidden else "; the regflow loaded predates "
                       "program.hidden_desc_urs: update sass-isa"))
        encodings = ([(int(ic) & ((1 << 64) - 1), int(ic) >> 64) for ic in ics]
                     if ics is not None and len(ics) == n else None)
        self._prog_mod = m["program"]
        self._cfg_mod = m["cfg"]
        # One lock for tier selection and use: sass_rw keeps one R/W tier in module
        # globals, and another thread could swap the arch in between.
        with _rfe.TIER_LOCK:
            self.rw_tiers = _rfe.load_rw_tiers(arch)
            brx_raw = ({int(addrs[k]): tuple(sorted(int(addrs[t]) for t in v))
                        for k, v in self.indirect_targets.items()}
                       if self.indirect_targets else None)
            self.program = m["program"].Program(
                own_ret_base(texts, addrs, function), list(addrs), name=function, arch=arch,
                encodings=encodings, branch_targets=brx_raw)
            try:
                self.liveness = (
                    m["liveness"].Liveness(self.program, syscalls=self.abi_calls)
                    if self.abi_calls else m["liveness"].Liveness(self.program))
            except ValueError as e:
                # The caller's syscall proof and these rows disagree.
                raise KtimeError(
                    "ktime_call_rel",
                    f"{function}: {e}. Fix: time a build without this "
                    f"call", {"rows": sorted(self.abi_calls)[:16]}) from e
            self.budget = m["budget"].compute(
                self.program.max_r_index, regcount=self.regcount, arch=arch)
            self._ur_max_regflow = ur_max_index(arch)

    def _busy_sets(self, m: dict, his: Optional[Sequence[int]]) -> None:
        """Per row, the units busy there: live in | live out | written here (a write nothing
        reads is dead to regflow but still lands on top of a stamp), plus the source holds."""
        li, lo_ = self.liveness.live_in, self.liveness.live_out
        insts = self.program.insts
        self._reads = [x.reads for x in insts]
        self._writes = [x.writes for x in insts]
        # A system call writes whatever the routine may clobber on this arch.
        if self.abi_calls:
            clobber = m["syscall"].clobber_mask(self.program.arch)
            for i in self.abi_calls:
                self._writes[i] |= clobber
        n = self.n
        self._row_busy = [li[i] | lo_[i] | self._writes[i] for i in range(n)]
        # Source hold (verifier S4 war-nosb): a memory op with no read barrier holds its R
        # sources until collected; a stamp there would need the user row re-pinned. Without
        # control words the hold is unknown and nothing is excluded.
        self.held_before: List[int] = [0] * n
        self.held_after: List[int] = [0] * n
        # Holds no wait can release (no barrier at all); the exit block's SCHED rows can
        # wait on every other hold.
        self.held_nosb_before: List[int] = [0] * n
        self.held_nosb_after: List[int] = [0] * n
        # THE BORROWED RING: the URs a kernel write in flight may still land on, before or
        # behind each row (``lend_busy``).
        self.ur_landing: List[int] = [0] * n
        if his is not None:
            self._source_hold(list(his))
            for i in range(n):
                self._row_busy[i] |= self.held_before[i] | self.held_after[i]

    def _hold_return_addresses(self, holds) -> None:
        """Every register that may carry a CALL's return address is busy on each row the
        proof follows it through, and on the row before (an after-insert there runs into the
        live row). The identity gate and KernelBox's edit refuse an inserted row that touches
        one there, dead to regflow or not (a clock read into the callee's RET register before
        the callee copies the address into it), so no home, courier or scratch may take one.
        Names that are not registers (a stack slot ``L...``) drop out."""
        unit_of = self._prog_mod.unit_of
        for regs, live in holds:
            units = {unit_of(str(r)) for r in regs} - {None}
            bits = reduce(or_, (1 << u for u in units), 0)
            if not bits:
                continue
            for r in live:
                for k in (r - 1, r):
                    if 0 <= k < self.n:
                        self._row_busy[k] |= bits

    def _cap_registers(self, texts: Sequence[str]) -> None:
        """The registers no row may name. After USETMAXREG.DEALLOC a row naming an R
        above its ceiling faults, so every R above a row's ceiling is busy there;
        exit_cap_bits keeps homes and the block's registers under the lowest EXIT ceiling."""
        self.maxnreg = _maxnreg.ceilings(
            list(texts), self.cfg, exit_rows=self.exit_rows,
            function=self.function, editor=True, declared=self.declared_regcount)
        # No row names an R at or above the allocation (that faults), so even an
        # opaque row's full fence cannot keep one live. A system call runs code outside the
        # allocation, so it keeps the fence whole. Before the ceilings below: a grown
        # declaration hands those registers out, and a row's ceiling still forbids them.
        if self.opaque_rows and not self.abi_calls:
            fresh = self._fresh_r_bits()
            if fresh:
                keep = ~fresh
                self._row_busy = [b & keep for b in self._row_busy]
        self.exit_cap_bits = 0
        if self.maxnreg.active:
            r_base = self._prog_mod.CLASS_BASE["R"]
            r_size = self._prog_mod.CLASS_SIZE["R"]
            bits_of = {cap: self.maxnreg.bits_over(cap, r_base, r_size)
                       for cap in set(self.maxnreg.row_cap)}
            for i, cap in enumerate(self.maxnreg.row_cap):
                self._row_busy[i] |= bits_of[cap]
            self.exit_cap_bits = self.maxnreg.bits_over(
                self.maxnreg.exit_cap, r_base, r_size)

    def _reuse_model(self, texts: Sequence[str], his: Optional[Sequence[int]],
                     branch_targets, reuse_ports, reuse_succ) -> None:
        """The reuse windows a courier's R2UR must never land in (between a reuse producer
        and its reuser), and the branch targets they end at."""
        n = self.n
        # Reuse nibble per row (bit k = port k).
        self.reuse: List = ([(int(h) >> 58) & 15 for h in his]
                            if his is not None else [True] * n)
        # Call-aware branch targets from the driver; this CFG has no call edges, so its own
        # answer is only the fallback (a post home at a callee entry was never captured).
        self.branch_targets: frozenset = (
            frozenset(int(r) for r in branch_targets)
            if branch_targets is not None else
            frozenset(self.cfg.blocks[b][0] for b in range(len(self.cfg.blocks))
                      if self._entered(self.cfg, b)))
        # Reuse windows end at control-flow rows and branch targets, as in
        # emit._reuse_behind; ``reuse_ports`` are the schema-named reads.
        self.reuse_inside: List[bool] = reuse_windows(
            list(texts), self.reuse,
            [self.program.insts[i].root in _CF_ROOTS
             or i in self.branch_targets for i in range(n)],
            named=list(reuse_ports) if reuse_ports is not None else None,
            succ=list(reuse_succ) if reuse_succ is not None else None)

    # Left out of snapshot_state; restored from regflow_edge.stall_mods.
    _MODULE_ATTRS = ("_prog_mod", "_cfg_mod")

    def snapshot_state(self) -> dict:
        """This analysis's attributes without its module references (pristine_cache)."""
        return {k: v for k, v in self.__dict__.items()
                if k not in self._MODULE_ATTRS}

    @classmethod
    def from_state(cls, state: dict) -> "FunctionLiveness":
        """Rebuild a ``snapshot_state`` analysis, reloading this process's R/W tier."""
        m = _rfe.stall_mods()
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        obj._prog_mod = m["program"]
        obj._cfg_mod = m["cfg"]
        with _rfe.TIER_LOCK:
            _rfe.load_rw_tiers(obj.arch)
        return obj

    def for_budget(self, *, grow: bool = False,
                   bound_units: Iterable[str] = (),
                   declared_regcount: Optional[int] = None) -> FunctionLiveness:
        """A request-local budget view: only the declaration and reserved units differ;
        analysis bitsets and CFG caches are shared."""
        units = tuple(bound_units)
        declared = _declared_count(self.regcount, grow, declared_regcount)
        if self.declared_regcount == declared and self.bound_units == units:
            return self
        self.__dict__.setdefault("_rows_checked", [])  # shared by every view (_check_inputs)
        view = copy(self)
        view.declared_regcount = declared
        view.grow = declared > self.regcount
        view.bound_units = units
        view.bound_bits = _rfe.bits_of_names(units, "bound_units")
        view.budget_units = view._unit_budget()
        view._free_cache = {}
        return view

    def _check_inputs(self, texts, addrs, his, *, arch, regcount, function,
                      bound_units, grow, declared_regcount) -> None:
        """Refuse a reused analysis of different rows, controls or policy.

        One plan's trials hand every view the same row tuples (TrialContext.register_plan): a
        tuple cannot change, so its rows are compared once, not once a call (O(rows) a call was
        O(rows^2) a plan). Lists, which a caller may edit in place, are compared every call."""
        declared = _declared_count(regcount, grow, declared_regcount)
        checked = self.__dict__.setdefault("_rows_checked", [])
        rows = (texts, addrs, his)
        immutable = all(type(x) is tuple for x in rows)
        same = immutable and any(t is texts and a is addrs and h is his for t, a, h in checked)
        if ((not same and (tuple(texts), tuple(addrs), tuple(his)) != self._inputs)
                or (arch, regcount, function, tuple(bound_units), declared)
                != (self.arch, self.regcount, self.function,
                    self.bound_units, self.declared_regcount)):
            raise ValueError(
                "FunctionLiveness does not match the requested texts, addresses, "
                "control words, architecture, regcount, function, bound units "
                "or growth policy; build a matching analysis or budget view")
        if immutable and not same:
            checked.append(rows)

    def _check_trustworthy(self) -> None:
        liv, prog = self.liveness, self.program
        bad_call = [i for i, x in enumerate(prog.insts)
                    if x.root in _CALL_ROOTS and i not in self.abi_calls]
        # A leaf CALL.REL.NOINC callee regflow can summarise reads and writes only its
        # footprint. Otherwise the call reads every register and nothing is free anywhere.
        if bad_call and not getattr(liv, "callret_qualifies", False):
            from .plan import call_hint, callee_name, callee_words
            i = bad_call[0]
            is_call = prog.insts[i].root == "CALL"
            callee = (callee_name(self._inputs[0][i], self._inputs[1], self.labels)
                      if is_call else None)
            hint = call_hint(callee)
            named = (callee_words(callee, hint, bool(self.labels), self._inputs[0][i],
                                  self._inputs[1]) if is_call else "")
            raise KtimeError(
                "ktime_call_rel",
                f"{self.function}: {row_ref(i)} is a {prog.insts[i].root} "
                f"({self._inputs[0][i]!r}){named} "
                "whose callee regflow cannot summarise (not a leaf "
                "CALL.REL.NOINC subroutine with one in-section RET, nor a call "
                "to a system routine in ptxas's printf / assert form), so every "
                "register is live before the call and no free unit can be "
                "proven. "
                + (f"{hint}. If a rebuild still calls the helper, time a build "
                   "without this call form" if hint else
                   "Fix: time a build without this call form")
                + f" ({PROBE_POINTER})",
                {"rows": bad_call[:16], "callee": callee})
        if liv.unresolved:
            what, fix = self._unresolved_words()
            raise KtimeError(
                "ktime_cfg_unresolved",
                f"{self.function}: the control flow is not fully resolved ({what}; cfg "
                f"stats {dict(liv.cfg.stats)}), so regflow makes every register live "
                f"everywhere and no free unit exists. Fix: {fix}",
                {"stats": dict(liv.cfg.stats)})
        bad = liv.check_structural()
        if bad:
            raise KtimeError(
                "ktime_liveness_poisoned",
                f"{self.function}: regflow's liveness broke its own "
                f"invariant (live_out must cover the successors' live_in) "
                f"at {len(bad)} row(s), first {row_ref(bad[0][0])} "
                f"({self._inputs[0][bad[0][0]]!r}). The free sets cannot be "
                "trusted, so no home may be planned. Fix: report this "
                "function to the regflow owner; do not patch it",
                {"reason": "structural", "rows": [i for i, _b in bad[:16]]})
        # An opaque row gens every unit, so a stamp captured upstream of one has no
        # home and is left out by name; elsewhere points plan as ever.
        entry_blocks = [self.cfg.block_of[0]]
        self.opaque_rows = _rfe.opaque_reachable(prog, self.cfg, entry_blocks)
        self._opaque_cache: Dict[int, Optional[int]] = {}
        self.exit_rows = ([i for i, x in enumerate(prog.insts) if x.root in _EXIT_ROOTS]
                          if self._timed_exits is None else list(self._timed_exits))
        if not self.exit_rows:
            raise KtimeError(
                "ktime_cfg_unresolved",
                f"{self.function}: no EXIT row, so the epilogue has nowhere "
                "to store the stamps and no stamp has an end of life. Fix: "
                "pass a complete function (its rows end at EXIT)")

    def _unresolved_words(self):
        """What regflow could not resolve, and the fix for that kind (an unpaired
        BSYNC was once reported as an indirect branch)."""
        liv, prog = self.liveness, self.program
        st = liv.cfg.stats
        what, fix = [], []
        jump = bool((st["term_indirect"] or prog.indirect_roots) and not liv.brx_resolved)
        roots = sorted({x.root for x in prog.insts if x.root == "ENDCOLLECTIVE"
                        or x.root.startswith(("BRX", "JMX", "JCAL"))})
        if st["bssy_unresolved"]:
            rows = sorted(r for r, (_res, unres) in self._cfg_mod.bsync_resume(
                prog.texts, prog.addrs, prog.metas(),
                landings=prog.brx_targets or None).items() if unres)
            what.append(f"{len(rows) or st['bssy_unresolved']} BSYNC row(s) sass-isa's "
                        "control model cannot pair with one BSSY"
                        + (f", first {row_ref(rows[0])}" if rows else "")
                        + (" (the transfer named next may land on them)" if jump else ""))
            if not jump:
                fix.append("this is a gap in sass-isa's control model "
                           "(sass_sched/cfg.py:bsync_resume), not in the kernel: report the "
                           "function and that row to sass-isa")
        if jump:
            what.append("a transfer without compiler-proven targets ("
                        + (", ".join(roots) or "a JMP through a register or constant bank")
                        + ")")
            if "ENDCOLLECTIVE" in roots:
                fix.append("an ENDCOLLECTIVE outside every WARPSYNC.COLLECTIVE region is a "
                           "gap in sass-isa's control model: report the function to sass-isa")
            if set(roots) - {"ENDCOLLECTIVE"} or not roots:
                fix.append("keep the function free of indirect branches without "
                           "compiler-proven targets")
        if st["bra_unresolved"]:
            what.append(f"{st['bra_unresolved']} branch(es) to no row of the function")
        if not what:
            what.append("a RET or other transfer whose landing no proof ties down")
        if st["bra_unresolved"] or not fix:
            fix.append("pass the WHOLE function with real byte offsets")
        return "; ".join(what), ", and ".join(fix)

    def _source_hold(self, his: List[int]) -> None:
        """Fill the source-hold bitsets, mirroring verify_barriers with its own tables
        (_HoldModel has the rules).

        No flow break releases a hold: holds follow every edge, into callees and back, to the
        fixpoint. Skipping the verifier's 600-row aging is a safe superset. ``held_nosb_*``
        keep only holds no barrier releases: capture rows are pinned and cannot carry a wait,
        but the exit block's SCHED rows can.
        """
        model = _HoldModel(self, his)
        landing = [0] * self.n     # a list of its own: a view planned on other words shares none
        cfg = self.cfg
        in_state = self._hold_fixpoint(model)
        for b in range(len(cfg.blocks)):
            st = in_state[b]
            lo, end = cfg.blocks[b]
            for i in range(lo, end):
                before, st = st, model.step(st, i)
                self.held_before[i] = sum_bits(before)
                self.held_after[i] = sum_bits(st)
                self.held_nosb_before[i] = _nosb_bits(before)
                self.held_nosb_after[i] = _nosb_bits(st)
                landing[i] = _ur_landing_bits(before) | _ur_landing_bits(st)
        self.ur_landing = landing

    def _hold_fixpoint(self, model: "_HoldModel") -> List[Dict]:
        """Each block's entry state, by a worklist to the fixpoint (a pass cap once left a
        67-block chain half spread): holds only grow and covers only shrink, so it settles;
        the budget refuses by name."""
        cfg, n = self.cfg, self.n
        nb = len(cfg.blocks)
        in_state: List[Dict] = [{} for _b in range(nb)]
        order = list(cfg.rpo) if getattr(cfg, "rpo", None) else list(range(nb))
        in_order = set(order)
        order += [b for b in range(nb) if b not in in_order]
        succ = self._hold_succ()
        work, queued = deque(order), set(order)
        budget = nb * (32 * n + 16) + 64
        while work:
            budget -= 1
            if budget < 0:
                raise KtimeError(
                    "ktime_liveness_poisoned",
                    f"{self.function}: the source-hold walk did not settle "
                    "(a CFG the model cannot read); ktime refuses rather than "
                    "plan on partial holds", {"reason": "source_hold"})
            b = work.popleft()
            queued.discard(b)
            st = in_state[b]
            lo, end = cfg.blocks[b]
            for i in range(lo, end):
                st = model.step(st, i)
            for s in succ[b]:
                merged = _join_holds(in_state[s], st)
                if merged != in_state[s]:
                    in_state[s] = merged
                    if s not in queued:
                        work.append(s)
                        queued.add(s)
        return in_state

    def _hold_succ(self) -> Dict[int, List[int]]:
        """Successors the hold flows along: ours plus an edge into each CALL.REL callee
        (a wgmma hold live at a CALL looked free inside the helper)."""
        from .plan import _call_target
        cfg = self.cfg
        succ = {b: [s for s, _k in cfg.succ.get(b, ())]
                for b in range(len(cfg.blocks))}
        a2i = {int(a): k for k, a in enumerate(self._inputs[1])}
        for i, x in enumerate(self.program.insts):
            if x.root != "CALL" or i in self.abi_calls:
                continue
            tgt = _call_target(x.text)
            row = a2i.get(tgt) if tgt is not None else None
            if row is None:
                raise KtimeError(
                    "ktime_call_rel",
                    f"{self.function}: {row_ref(i)} ({x.text.strip()!r}) is "
                    "a CALL whose target names no row of the function, so "
                    "the registers an in-flight operation still holds cannot "
                    "be followed into its callee. Fix: time a build without "
                    "this call form", {"rows": [i]})
            cb, tb = cfg.block_of[i], cfg.block_of[row]
            if tb not in succ[cb]:
                succ[cb].append(tb)
        return succ

    def busy_at(self, row: int) -> int:
        """Units one row keeps busy; never allocate on this alone (free here, live later)."""
        return self._row_busy[row]

    def reads_at(self, row: int) -> int:
        return self._reads[row]

    def writes_at(self, row: int) -> int:
        return self._writes[row]

    def busy_rows(self, rows) -> int:
        return reduce(or_, (self._row_busy[r] for r in rows), 0)

    def lend_busy(self, lo: int, hi: int) -> int:
        """THE BORROWED RING: the units a firing may not borrow across rows ``lo..hi``:
        those busy at any of the rows, and each UR a kernel write in flight may still land on
        there."""
        return self.busy_rows(range(lo, hi + 1)) | reduce(or_, self.ur_landing[lo:hi + 1], 0)

    def busy_span(self, lo: int, hi: int) -> int:
        """Units live in straight-line rows ``lo..hi`` (one basic block: a courier's range)."""
        return self.busy_rows(range(lo, hi + 1))

    def busy_to_exit(self, row: int) -> int:
        """Units live at ``row`` or any row reachable from it, plus every R above the lowest
        EXIT setmaxnreg ceiling: the range a stamp captured at ``row`` must survive."""
        got = self._to_exit.get(row)
        if got is None:
            b = self.cfg.block_of[row]
            got = (self._suffix_busy(row) | self._reach_busy_of(b)
                   | self.exit_cap_bits)
            self._to_exit[row] = got
        return got

    def _suffix_busy(self, row: int) -> int:
        b = self.cfg.block_of[row]
        suf = self._suffix.get(b)
        if suf is None:
            s, e = self.cfg.blocks[b]
            suf = [0] * (e - s + 1)
            for i in range(e - 1, s - 1, -1):
                suf[i - s] = suf[i - s + 1] | self._row_busy[i]
            self._suffix[b] = suf
        return suf[row - self.cfg.blocks[b][0]]

    def reachable_blocks(self, b: int) -> frozenset:
        """Blocks reachable from ``b`` over one or more edges (``b`` only via a cycle)."""
        got = self._reach_blocks.get(b)
        if got is None:
            got = self._reach_blocks[b] = _reach(self.cfg.succ, b)
        return got

    def reaches(self, b: int, x: int) -> bool:
        """``x in reachable_blocks(b)``, read off one pass over the graph."""
        return bool(self._reach_bits(b) >> x & 1)

    def _reach_bits(self, b: int) -> int:
        """``reachable_blocks(b)`` as a bitset (bit k: block k)."""
        return _bits(self._reach_blocks, self.cfg, b)

    def _dom_bits(self, b: int) -> int:
        """``_dom_reachable(b)`` as a bitset, over the dominance graph."""
        if self._dom_cfg is self.cfg:
            return self._reach_bits(b)
        return _bits(self._dom_reach, self._dom_cfg, b)

    def capture_skipped_by_branch(self, row: int) -> bool:
        """True when a before-insert at ``row`` runs on the fall-through entry only (a
        branch-entered control-flow leader); such a stamp needs a zero init."""
        cfg = self._dom_cfg
        b = cfg.block_of[row]
        return (cfg.blocks[b][0] == row and self.program.insts[row].root in _CF_ROOTS
                and self._entered(cfg, b))

    def _entered(self, cfg, b: int) -> bool:
        """Does a non-fall-through edge land on ``b``? A syscall's return counts as a
        fall-through; an 'ft' edge from a non-adjacent block is a jump."""
        for p, kind in cfg.pred.get(b, ()):
            if kind in ("ft", "brft") and p == b - 1:
                continue
            if (kind in ("call", "sys") and p == b - 1 and self.abi_calls
                    and cfg.blocks[p][1] - 1 in self.abi_calls):
                continue
            return True
        return False

    def _dom_reachable(self, b: int) -> frozenset:
        if self._dom_cfg is self.cfg:
            return self.reachable_blocks(b)
        # Memo bound to _dom_cfg and rebound with it by adopt_call_edges.
        got = self._dom_reach.get(b)
        if got is None:
            got = self._dom_reach[b] = _reach(self._dom_cfg.succ, b)
        return got

    def adopt_call_edges(self, cfg) -> None:
        """Read dominance off the union of our graph and the caller's call-aware ``cfg``.

        Ours models a CALL.REL callee as a root of its own (return edges, no call edge), so
        nothing dominates a return block, not even the entry, and every point paid a zero
        init at row 0 (dsv4_mhc). The union keeps every edge of ours and adds the caller's,
        but a return edge into another call region (``call_regions``).
        Register bitsets and reachable_blocks stay on ours."""
        theirs = getattr(cfg, "succ", None)
        if not theirs or self._dom_src is cfg:
            return
        store = self.__dict__.setdefault("_adopted", {})
        got = store.get(id(cfg))
        if got is not None and got[0] is cfg:
            # This caller graph's union, shared by every view of the analysis.
            _c, self._dom_cfg, self._idoms, self._dom_reach = got
            self._dom_src = cfg
            return
        nb = len(self.cfg.blocks)
        raw = getattr(self.cfg, "raw_succ", None) or self.cfg.succ
        edges = {b: list(raw.get(b, ())) for b in range(nb)}
        changed = 0
        for b, es in theirs.items():
            if not 0 <= b < nb:
                continue
            have = {s for s, _k in edges[b]}
            for s, k in es:
                if s not in have:
                    edges[b].append((s, k))
                    have.add(s)
                    changed += 1
        changed += self._keep_returns_home(edges)
        self._dom_src, self._idoms, self._dom_reach, self._dom_cfg = cfg, {}, {}, self.cfg
        if changed:
            _raw, rpo, entries, succ, pred, back = self._cfg_mod.rederive(nb, edges)
            self._dom_cfg = SimpleNamespace(
                blocks=self.cfg.blocks, block_of=self.cfg.block_of, succ=succ, pred=pred,
                rpo=rpo, entries=entries, back_edges=back)
        store[id(cfg)] = (cfg, self._dom_cfg, self._idoms, self._dom_reach)

    def _keep_returns_home(self, edges) -> int:
        """Drop each return edge from a RET block into another call region (``call_regions``):
        regflow's graph joins every RET to every call's next row. -> the edges dropped."""
        if not self._call_regions:
            return 0

        def region(row: int):
            return next((k for k, (lo, hi) in enumerate(self._call_regions) if lo <= row < hi),
                        None)
        dropped = 0
        for b, es in edges.items():
            lo, end = self.cfg.blocks[b]
            if end <= lo or self.program.insts[end - 1].root != "RET":
                continue
            home = region(end - 1)
            kept = [(s, k) for s, k in es if region(self.cfg.blocks[s][0]) == home]
            dropped += len(es) - len(kept)
            edges[b] = kept
        return dropped

    def _reach_busy_of(self, b: int) -> int:
        """Units busy in any block reachable from ``b`` (every block at once)."""
        if not self._reach_busy:
            self._reach_busy.update(self._all_reach_busy())
        return self._reach_busy[b]

    def _all_reach_busy(self) -> Dict[int, int]:
        """{block: OR of the busy sets of blocks reachable over one or more edges}: the least
        fixpoint of reach(b) = OR over successors s of busy(s) | reach(s), by a worklist that
        starts at the last block (most edges run forward, so it settles in a few passes)."""
        cfg = self.cfg
        nb = len(cfg.blocks)
        busy = [reduce(or_, self._row_busy[s:e], 0) for s, e in cfg.blocks]
        succ = [[t for t, _k in cfg.succ.get(x, ()) if 0 <= t < nb] for x in range(nb)]
        pred: List[List[int]] = [[] for _x in range(nb)]
        for x in range(nb):
            for t in succ[x]:
                pred[t].append(x)
        reach = [0] * nb
        work, queued = deque(range(nb - 1, -1, -1)), set(range(nb))
        while work:
            x = work.popleft()
            queued.discard(x)
            new = reduce(or_, (busy[t] | reach[t] for t in succ[x]), 0)
            if new != reach[x]:
                reach[x] = new
                work.extend(p for p in pred[x] if p not in queued)
                queued.update(pred[x])
        return dict(enumerate(reach))

    def _unit_budget(self) -> UnitBudget:
        base_ur = self._prog_mod.CLASS_BASE["UR"]
        desc_bits = sum(1 << (base_ur + u) for u in UR_DESCRIPTOR_PAIR)
        # The R ceiling is silicon: usable = R0..R(declared-3) on all five census arches,
        # following the declaration, not the usage. Growth adds fresh registers.
        declared = self.declared_regcount
        reserve = frozenset({declared - 1, declared - 2})
        r_max = (declared - 3 if self.regcount
                 else self.budget["max_index"])
        r_bound = ("declared regcount - 3" if self.regcount
                   else self.budget["bound"])
        fresh = frozenset(range(self.regcount - 2, r_max + 1)) \
            if declared > self.regcount else frozenset()
        # B200/B300 fault at decode above UR79 though regflow allows UR254.
        return UnitBudget(
            r_max=r_max, r_bound=r_bound, r_reserve=reserve, r_declared=declared, r_fresh=fresh,
            ur_max=min(self._ur_max_regflow, UR_SILICON_MAX), ur_max_regflow=self._ur_max_regflow,
            ur_descriptor_free=not ((self._all_busy | self.bound_bits) & desc_bits))

    def read_bits(self) -> int:
        return reduce(or_, self._reads, 0)

    def free_units(self, kind: str, busy: int, *,
                   skip_r1: bool = True) -> List[int]:
        """Free indices of class ``kind`` ("R", "UR", "P", "UP") given a busy set.

        R drops R1 (the ABI stack pointer, unless ``skip_r1`` is False: the exit block runs
        as the warp leaves), the reserve and everything above the ceiling. UR drops
        everything above UR79 and the ptxas descriptor pair unless it is dead everywhere.
        """
        busy |= self.bound_bits
        # Asked hundreds of times per trial; the memo is per budget view and hands out copies.
        memo = self.__dict__.setdefault("_free_cache", {})
        key = (kind, busy, skip_r1)
        got = memo.get(key)
        if got is not None:
            return list(got)
        bud = self.budget_units
        base = self._prog_mod.CLASS_BASE[kind]
        if kind == "R":
            top = min(bud.r_max, self._prog_mod.CLASS_SIZE["R"] - 1)
            skip = set(bud.r_reserve) | ({1} if skip_r1 else set())
        elif kind == "UR":
            top = min(bud.ur_max, self._prog_mod.CLASS_SIZE["UR"] - 1)
            skip = set() if bud.ur_descriptor_free else set(UR_DESCRIPTOR_PAIR)
        elif kind in ("UP", "P"):
            top = min(6, self._prog_mod.CLASS_SIZE[kind] - 1)
            skip = set()
        else:
            raise ValueError(
                f"free_units takes 'R', 'UR', 'P' or 'UP', not {kind!r}")
        out = [u for u in range(0, top + 1)
               if u not in skip and not (busy >> (base + u)) & 1]
        memo[key] = tuple(out)
        return out

    def fresh_last(self, cands: Iterable[int]) -> List[int]:
        """``cands`` with fresh (growth) registers last. A fresh register is free at every
        row, so it is spent only when nothing else serves; banning fresh couriers outright
        lost a point on k_ldg."""
        return self._ordered("last", cands)

    def courier_order(self, cands: Iterable[int]) -> List[int]:
        """``cands`` in courier order: own registers lowest first, then fresh ones highest
        first, so couriers leave the bottom of the fresh run to homes, which the exit block
        stores in place with wide stores."""
        return self._ordered("courier", cands)

    def fresh_first(self, cands: Iterable[int]) -> List[int]:
        """``cands`` with fresh registers first, lowest first: packs R homes into windows."""
        return self._ordered("first", cands)

    def _ordered(self, order: str, cands: Iterable[int]) -> List[int]:
        cands = tuple(cands)  # callers pass generators
        memo = self.__dict__.setdefault("_free_cache", {})
        got = memo.get((order, cands))
        if got is None:
            fresh = self.budget_units.r_fresh
            # A courier takes fresh registers outside every all-fresh aligned quad first: it
            # splits no quad the homes could fill.
            quads = ({u for u in fresh if all(u - u % 4 + k in fresh for k in range(4))}
                     if order == "courier" else ())
            keys = {"last": lambda u: (u in fresh, u), "first": lambda u: (u not in fresh, u),
                    "courier": lambda u: (u in fresh, u in quads, -u if u in fresh else u)}
            got = memo[(order, cands)] = tuple(sorted(cands, key=keys[order]))
        return list(got)

    def free_to_exit(self, kind: str, row: int) -> List[int]:
        return self.free_units(kind, self.busy_to_exit(row))

    def _fresh_r_bits(self) -> int:
        """R units no row can name: at or above the allocation, every setmaxnreg.inc count,
        and past the highest R a row names."""
        base = self._prog_mod.CLASS_BASE["R"]
        size = self._prog_mod.CLASS_SIZE["R"]
        raised = [s.count for s in self.maxnreg.sites if s.op == "TRY_ALLOC"]
        named = getattr(self.program, "max_r_index", None)
        # Declared 12 still runs R12..R15: the allocation is whole steps.
        alloc = REG_ALLOC_STEP * -(-max(REG_FLOOR, int(self.regcount or 0))
                                   // REG_ALLOC_STEP)
        lo = max([alloc] + raised
                 + ([int(named) + 1] if named is not None else [size]))
        hi = min(size, 255)
        return sum(1 << (base + u) for u in range(lo, hi))

    def opaque_words(self, row: int) -> Optional[str]:
        """Why a value captured at ``row`` has no home: the first opaque row it may live
        across, or None."""
        if not self.opaque_rows:
            return None
        if row not in self._opaque_cache:
            cfg = self.cfg
            b0 = cfg.block_of[row]
            later = _rfe.reach_blocks(cfg, [s for s, _k in cfg.succ[b0]])
            self._opaque_cache[row] = next(
                (o for o in self.opaque_rows
                 if (cfg.block_of[o] == b0 and o >= row) or cfg.block_of[o] in later), None)
        o = self._opaque_cache[row]
        if o is None:
            return None
        return (f"its stamp would live across {row_ref(o)} "
                f"({self._inputs[0][o].strip()!r}), a row ktime's register "
                "model cannot read, so every register counts as in use there")

    def dominates_all_exits(self, row: int) -> bool:
        """Does a stamp written at ``row`` reach every exit's store? False means the store
        may read a register the stamp never wrote: the point needs a zero init."""
        key = ("all_exits", self._dom_cfg.block_of[row])
        got = self._dom_reach.get(key)
        if got is None:
            got = self._dom_reach[key] = not self._missed_exits(key[1])
        return got

    def _missed_exits(self, rb: int) -> list:
        """The EXITs the entry reaches that block ``rb`` does not dominate."""
        cfg = self._dom_cfg
        idoms = self._dominators()
        entry_reach = self._dom_bits(cfg.block_of[0]) | 1 << cfg.block_of[0]
        return [x for x in self.exit_rows if entry_reach >> cfg.block_of[x] & 1
                and not self._cfg_mod.dominates(idoms, rb, cfg.block_of[x])]

    def _dominators(self) -> dict:
        if not self._idoms:
            self._idoms.update(self._cfg_mod.dominators(self._dom_cfg))
        return self._idoms

    # Zero ladder: EXITs whose site reaches the block through zeroing rows (set by the
    # driver), and per EXIT the units a ladder row may not write. Empty: hot-path inits.
    ladder_exits: frozenset = frozenset()
    ladder_busy: Dict[int, int] = {}

    def ladder_for(self, dom_row: int, rows) -> tuple:
        """The EXITs whose ladder zeroes a stamp captured at ``rows``: every missed EXIT must
        be a warp-uniform ladder EXIT that no capture row can reach, else () and the
        hot-path init stays."""
        if not self.ladder_exits:
            return ()
        cfg = self._dom_cfg
        missed = self._missed_exits(cfg.block_of[dom_row])
        if not missed or any(x not in self.ladder_exits for x in missed):
            return ()
        for r in rows:
            b = cfg.block_of[r]
            reach = self._dom_bits(b)
            for x in missed:
                xb = cfg.block_of[x]
                if reach >> xb & 1 or (xb == b and x >= r):
                    return ()
        return tuple(missed)

    def init_row(self, row: int) -> int:
        """Where the zero init for a stamp captured at ``row`` goes: the last row of the
        deepest block dominating ``row``'s block and every reachable EXIT, outside any loop
        back to ``row``, never a branch-entered one-row block. Row 0 otherwise."""
        cfg = self._dom_cfg
        rb = cfg.block_of[row]
        got = self._dom_reach.get(("init_row", rb))
        if got is not None:
            return got
        idoms, back = self._dominators(), self._dom_bits(rb)
        d, got = idoms.get(rb), 0
        while isinstance(d, int) and 0 <= d < len(cfg.blocks):
            s, e = cfg.blocks[d]
            if (not back >> d & 1 and self.dominates_all_exits(s)
                    and not (e - s == 1 and self._entered(cfg, d))):
                got = e - 1
                break
            d = idoms.get(d)
        self._dom_reach[("init_row", rb)] = got
        return got


class _HoldModel:
    """The source-hold transfer over one function's rows, by verify_barriers' rules and tables.

    - A read-barrier setter holds its R sources until a wait on that barrier or on its own
      write barrier (the verifier's sibling rule).
    - A write-barrier setter holds its R destinations: a stamp there is a WAW (dsv4_mhc put
      one in the 4th R of an in-flight LDS.128). A variable-latency write whose barrier ptxas
      elided holds them until a kernel row reads them (an overwrite frees only what it writes)
      or, on an in-order write queue (the verifier's ``_cover_w_ok``, in its strict groups),
      until a wait on a later setter of that queue.
    - A row the verifier holds with no read barrier (``_unsb_read``: an S4 root, an indexed
      LDC, a SYNCS.PHASECHK, ...) holds its sources until its own write barrier.
    - In-order queues (COVER_R_OK): a later unguarded setter's barriers join the cover of
      every hold already queued; a wait releases holds on its barrier or cover. A join keeps
      the intersection of covers, a loop the cover both instances prove.
    - A DEPBAR's full drain (DEPBAR.LE SBn, 0x0, or a bare DEPBAR {..}) is a wait. An
      unguarded plain BAR.SYNC releases STS holds only where the verifier's
      bar_sync_completes_sts says it waits for the stores' source reads (sm_80 and sm_89 at
      a stall of 6 or more; an H100 does not). Any other BAR.SYNC, and
      BAR.SYNC.DEFER_BLOCKING, releases nothing: a store may still read its sources after
      the next LDS issues, so only a wait on that LDS's result does, by the in-order
      queue rule above.
    - The UR hold: rows whose UR sources the verifier holds (TMA, bulk, uniform stores).
    - A warpgroup MMA holds every R and UR it touches, including gdesc URs, until an
      unguarded WARPGROUP.DEPBAR.LE gsb0, 0x0.

    - A UR write in flight (``_UR_LANDS``): a kernel row's UR destination, held as an R write is
      (its write barrier, or its queue where the barrier is elided). It joins no busy set
      (``sum_bits``) and binds only a lent UR (``FunctionLiveness.lend_busy``).

    An event is (row, queue, held bits, releasing barrier or None, sets a read barrier or
    a tag: _WGMMA_TAG, _UR_LANDS); a state maps each event to its cover."""

    def __init__(self, fl: "FunctionLiveness", his: List[int]):
        from .plan import stall_modules
        self.vb = stall_modules("verify_barriers")["verify_barriers"]
        self.arch = fl.arch
        canon, self.vl_w, _s3, self.s4_unsb, _fna = self.vb.arch_rule_sets(fl.arch)
        self.insts = fl.program.insts
        # The strict verifier's write-queue groups (XU split by width or form, tensor ops by
        # root), with the fp64 group as its scan maps it: a later setter covers an elided write
        # only in the same group.
        fg = self.vb._fp64_grp(canon)
        self.w_grps = [fg if g == "fp64" else g for g in self.vb._strict_grps(
            [x.text for x in self.insts], [x.root for x in self.insts], fl.arch)]
        cb, cs = fl._prog_mod.CLASS_BASE, fl._prog_mod.CLASS_SIZE
        self.r_mask = (1 << cs["R"]) - 1
        self.ur_mask = ((1 << cs["UR"]) - 1) << cb["UR"]
        self.ctl = [hi_fields(h) for h in his]

    def step(self, state: dict, i: int) -> dict:
        """The state after row ``i``; ``state`` is what an insert before it faces."""
        st = dict(state)
        c, x = self.ctl[i], self.insts[i]
        for k in c["wait"]:
            st = _release_holds(st, k)
        for k in self._drained(x):
            st = _release_holds(st, k)
        st = self._block_sync(st, x, c["stall"])
        if (x.reads | x.writes) & self.r_mask:
            st = self._touch(st, x.reads & self.r_mask, x.writes & self.r_mask)
        if ((x.reads | x.writes) & self.ur_mask and not guard_may_skip(x.text)
                and any(e[4] == _UR_LANDS for e in st)):
            # A UR write in flight dies at the kernel's touch as an R write does, but only at a
            # row no guard can skip: a guarded read proves nothing landed on the path that
            # skips it. No other hold is touched by a UR.
            landing = self._touch({e: cv for e, cv in st.items() if e[4] == _UR_LANDS},
                                  x.reads & self.ur_mask, x.writes & self.ur_mask)
            st = {**{e: cv for e, cv in st.items() if e[4] != _UR_LANDS}, **landing}
        rb = 7 if c["rbar"] is None else c["rbar"]
        wb = 7 if c["wbar"] is None else c["wbar"]
        q = self.vb._rq(self.vb.GRP.get(x.root, x.root))
        setter = frozenset(b for b in (rb, wb) if b != 7)
        if setter and q in self.vb.COVER_R_OK and not may_skip(x.text):
            # B2: a guarded setter covers no other read.
            self._add_cover(st, q, setter)
        wq = self._w_queue(i)
        if wb != 7 and self.vb._cover_w_ok(wq[1]):
            # A guarded setter covers an earlier write as an unguarded one does.
            self._add_cover(st, wq, frozenset((wb,)))
        new, st = self._new_holds(st, x, i, q, rb, wb)
        for e, cv in new:
            # A loop: the cover is what both instances prove.
            st[e] = st[e] & cv if e in st else cv
        # No flow break clears holds: an in-flight write lands wherever control goes (an
        # unguarded BRA once freed an LDS.128 destination), and a RET returns a callee's
        # holds to the caller (k_u16's I2F.U16 on sm_100a).
        return st

    @staticmethod
    def _drained(x) -> frozenset:
        """The barriers a DEPBAR drains like a wait (rsi_core.sass_text.depbar_drains); a counted
        or guarded one, and a spelling the parser does not read, retire nothing."""
        return depbar_drains(depbar_form(x.text)) if x.root == "DEPBAR" else frozenset()

    def _block_sync(self, st: dict, x, stall: int) -> dict:
        """An unguarded plain BAR.SYNC releases STS holds where the verifier's
        _shared_store_sync completes them: on a measured arch at a measured gap. The
        emitter keeps that gap behind the barrier (model.plain_bar_release_keep)."""
        if x.root == "BAR" and not may_skip(x.text) \
                and self.vb.opcode_tok(x.text) == "BAR.SYNC" \
                and plain_bar_release_keep(x.text, self.arch, stall):
            return {e: cv for e, cv in st.items()
                    if e[4] == _WGMMA_TAG or self.insts[e[0]].root != "STS"}
        return st

    def _add_cover(self, state: dict, q, ks: frozenset) -> None:
        """An unguarded setter of queue ``q`` issued now is after every hold of ``q`` already
        queued, so a wait on its barriers covers them."""
        for e, c in list(state.items()):
            if e[1] == q:
                state[e] = c | ks

    @staticmethod
    def _touch(st: dict, reads: int, writes: int) -> dict:
        """The holds left after a kernel row reads ``reads`` and writes ``writes``, as the
        verifier's unscoreboarded events die at a touch: a correct kernel reads or overwrites a
        register only once its value has landed or been read. A held elided-barrier write dies at
        a read of any of its registers, and an overwrite frees only the registers it writes.
        A read hold is kept: the verifier keeps a source read past an overwrite after a
        deferred sync or under the opposite predicate."""
        out: dict = {}
        for e, cv in st.items():
            if isinstance(e[1], tuple) and e[2] & (reads | writes):
                if e[2] & reads or not e[2] & ~writes:
                    continue
                e = (e[0], e[1], e[2] & ~writes, e[3], e[4])
            out[e] = out[e] & cv if e in out else cv
        return out

    def _w_queue(self, i: int) -> tuple:
        """Row ``i``'s write-queue hold key in the strict verifier's groups. Only on a queue the
        verifier takes as completing in order (``_cover_w_ok``) does a later setter's waited
        write barrier cover an earlier write whose own barrier ptxas elided; on any other queue
        (gmemq, a TQX tensor group) that write stays held until a kernel row touches it."""
        return ("W", self.vb._wq(self.w_grps[i]))

    def _unsb_read(self, root: str, text: str, wb: int) -> bool:
        """A row whose sources the verifier holds with no read barrier (its S4 unscoreboarded
        reads, by its own predicates): an S4 root (the fp64 converts are XU roots, so among them),
        a register-indexed LDC's index and a SYNCS.PHASECHK's registers."""
        vb = self.vb
        return (root in self.s4_unsb or vb.indexed_ldc(root, text)
                or vb.syncs_phase_read(root, text, wb))

    def _new_holds(self, st: dict, x, i: int, q, rb: int, wb: int) -> tuple:
        """(the holds row ``i`` starts, the state after a warpgroup retire-all)."""
        root = x.root
        bits = x.reads & self.r_mask
        if self.vb.ur_war_sources(root, x.text, ("UR0",)):
            # A readb-less UBLKPF reads its address pair after issue.
            bits |= x.reads & self.ur_mask
        new = []
        if rb != 7:
            new.append(((i, q, bits, rb, True), frozenset((wb,)) if wb != 7 else _NONE))
        elif bits and self._unsb_read(root, x.text, wb):
            new.append(((i, q, bits, wb if wb != 7 else None, False), _NONE))
        if root in _WGMMA_ROOTS:
            # No queue and no barrier: no wait releases it.
            wg = (x.reads | x.writes) & (self.r_mask | self.ur_mask)
            if wg:
                new.append(((i, None, wg, None, _WGMMA_TAG), _NONE))
        elif root == "WARPGROUP" and _WGMMA_RETIRE_ALL.match(x.text.strip()):
            st = {e: cv for e, cv in st.items() if e[4] != _WGMMA_TAG}
        wbits = x.writes & self.r_mask
        if wb != 7 and wbits:
            # No queue: an in-order read barrier says nothing about when this data lands.
            new.append(((i, None, wbits, wb, False), _NONE))
        elif wbits and root in self.vl_w:
            # its write barrier elided, it still lands after issue, as the verifier's
            # unscoreboarded write event holds it.
            new.append(((i, self._w_queue(i), wbits, None, False), _NONE))
        ubits = x.writes & self.ur_mask
        if wb != 7 and ubits:
            new.append(((i, None, ubits, wb, _UR_LANDS), _NONE))
        elif ubits and root in self.vl_w:
            new.append(((i, self._w_queue(i), ubits, None, _UR_LANDS), _NONE))
        return new, st


def _release_holds(state: dict, k: int) -> dict:
    """A wait or full drain retires every hold on barrier ``k`` or with it in the cover."""
    return {e: c for e, c in state.items() if e[3] != k and k not in c}


def _join_holds(old: dict, new: dict) -> dict:
    """A hold on several arms keeps only the cover every arm proves."""
    out = dict(old)
    for e, cv in new.items():
        out[e] = out[e] & cv if e in out else cv
    return out


def _nosb_bits(events) -> int:
    """The bits of the holds no barrier releases."""
    return sum_bits(e for e in events if e[3] is None)


def _check_rows(texts: Sequence[str], addrs: Sequence[int], *, arch: str, regcount: int,
                his: Optional[Sequence[int]]) -> None:
    """Refuse an arch outside the fleet and rows that are not one function's."""
    if arch not in KTIME_ARCHES:
        raise KtimeError(
            "ktime_arch",
            f"ktime times the fleet's arches only (got {arch!r}): "
            f"{', '.join(KTIME_ARCHES)}. Fix: build the kernel for one "
            "of those arches")
    n = len(texts)
    if n == 0 or len(addrs) != n:
        raise ValueError(
            f"texts ({n}) and addrs ({len(addrs)}) must be the same "
            "non-empty length: pass ONE function's rows")
    if not isinstance(regcount, int) or regcount < 3:
        raise ValueError(
            f"regcount must be the function's declared count (got "
            f"{regcount!r}); the no-grow ceiling and the reserve "
            "{regcount-1, regcount-2} come from it")
    if his is not None and len(his) != n:
        raise ValueError(
            f"his ({len(his)}) must have one control word per row ({n})")


def _reach(succ, b: int) -> frozenset:
    """Blocks reachable from ``b`` over one or more edges of ``succ`` ({block: [(to, kind)]})."""
    seen: Set[int] = set()
    stack = [s for s, _k in succ.get(b, ())]
    while stack:
        x = stack.pop()
        if x not in seen:
            seen.add(x)
            stack.extend(s for s, _k in succ.get(x, ()) if s not in seen)
    return frozenset(seen)


def _bits(memo: dict, cfg, b) -> int:
    """``_reach(cfg.succ, b)`` as a bitset, from the graph's ``_reach_index`` kept in ``memo``."""
    got = memo.get(_BITS)
    if got is None:
        got = memo[_BITS] = _reach_index(cfg.succ, len(cfg.blocks))
    return got.get(b, 0)


_BITS = "reach_bits"  # (the reach memos' key for their graph's index; theirs are blocks)


def _reach_index(succ, nb: int) -> Dict:
    """{node: bitset of the nodes it reaches over one or more edges of ``succ``} for every node
    at once, so a reach is a lookup, not a walk of the blocks after it: the least fixpoint of
    reach(x) = OR over successors t of bit(t) | reach(t), by a worklist that starts at the
    last block, as ``_all_reach_busy``. Bit k is block k; a node outside 0..nb-1 takes a bit
    past them."""
    nodes = list(range(nb)) + [x for x in dict.fromkeys(
        y for b, es in succ.items() for y in (b, *(t for t, _k in es)))
        if not (isinstance(x, int) and 0 <= x < nb)]
    pos = {x: k for k, x in enumerate(nodes)}
    outs = {x: [t for t, _k in succ.get(x, ())] for x in nodes}
    preds: Dict = {x: [] for x in nodes}
    for x in nodes:
        for t in outs[x]:
            preds[t].append(x)
    reach = dict.fromkeys(nodes, 0)
    work, queued = deque(reversed(nodes)), set(nodes)
    while work:
        x = work.popleft()
        queued.discard(x)
        new = 0
        for t in outs[x]:
            new |= 1 << pos[t] | reach[t]
        if new != reach[x]:
            reach[x] = new
            for p in preds[x]:
                if p not in queued:
                    queued.add(p)
                    work.append(p)
    return reach


class _Range:
    """The rows a home living to the exit occupies: everything reachable from its start
    rows (captures and zero init), as busy_to_exit reads them."""
    __slots__ = ("full", "partial")

    def __init__(self, fl: "FunctionLiveness", starts: Iterable[int]):
        full = 0                # (a bitset of blocks: bit k, block k)
        partial: Dict[int, int] = {}
        cfg = fl.cfg
        for s in starts:
            b = cfg.block_of[s]
            full |= fl._reach_bits(b)
            partial[b] = min(partial.get(b, s), s)
        self.full = full
        self.partial = {b: s for b, s in partial.items() if not full >> b & 1}

    def covers(self, fl: "FunctionLiveness", lo: int, hi: int) -> bool:
        block_of = fl.cfg.block_of
        for x in range(lo, hi + 1):
            b = block_of[x]
            if self.full >> b & 1 or (b in self.partial and x >= self.partial[b]):
                return True
        return False


def _range_of(fl: "FunctionLiveness", starts: Iterable[int]) -> _Range:
    """``_Range(fl, starts)`` memoized per start rows; every budget view shares it."""
    key = tuple(starts)
    memo = fl.__dict__.get("_ranges")
    if memo is None:
        return _Range(fl, key)
    got = memo.get(key)
    if got is None:
        got = memo[key] = _Range(fl, key)
    return got


def _stalls_from_his(his: Sequence[int]) -> List[int]:
    return [hi_fields(int(h))["stall"] for h in his]


_CF_ROOTS = frozenset({"BRA", "BRX", "JMP", "JMX", "CAL", "CALL", "RET",
                       "EXIT", "BSYNC", "KILL", "BREAK"})
# Public for regsite/spill.py, which reads it from outside ktime/.
CF_ROOTS = _CF_ROOTS
