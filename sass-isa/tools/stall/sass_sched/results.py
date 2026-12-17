"""Result types of the scheduling API."""

from __future__ import annotations

import collections
import dataclasses
from typing import Iterable, Optional

from . import suspended as _suspended
from .words import pack_rows, reference_free_inputs


@dataclasses.dataclass(frozen=True)
class Hazard:
    """A dependency spaced tighter than its evidence floor."""
    kind: str        # raw | waw | war | raw-loop | raw-law | waw-law
    #                  | alloc-drain (the TRY_ALLOC drain)
    addr: int        # consumer byte offset
    producer: str    # producer opcode signature
    consumer: str    # consumer opcode signature
    reg: str         # the register carrying the dependency
    spacing: int     # cycles in the emitted schedule
    floor: int       # tightest spacing NVIDIA has ever emitted


@dataclasses.dataclass
class KernelSchedule:
    """Generated control fields for one kernel."""
    stalls: list
    yields: list
    reuse_conflicts: int    # sites where stall>=12 forced y=0 under set reuse flags
    hazards: list           # list[Hazard]; empty in a verified schedule
    # Barrier fields, only with want_barriers=True: wrtdb/readb 0-5 or 7, watdb a mask.
    wrtdb: Optional[list] = None
    readb: Optional[list] = None
    watdb: Optional[list] = None
    barrier_hazards: list = dataclasses.field(default_factory=list)
    barrier_cflow: Optional[str] = None     # 'cfg' | 'v1' | 'v1-fallback'
    # Partial fill only: a pinned field makes a dependency uncoverable, so the
    # schedule is not safe to ship.
    infeasibilities: list = dataclasses.field(default_factory=list)
    reasons: object = None  # predict_stall.ReasonLog with want_reasons=True
    # Opcodes scheduled on a guessed R/W model; always empty unless SASS_RW_ALLOW_GUESS=1.
    guessed_rw: list = dataclasses.field(default_factory=list)
    # Packs into the neutral words, so no input field reaches the output; needs texts.
    reference_free: bool = False
    texts: Optional[list] = None
    edit_refusal: Optional[str] = None      # suspended arch
    # The scheduling mode asked for ("hardware", "nvidia_safe", "ultraslow", ...).
    variant: Optional[str] = None
    # Rows whose operand-reuse bits packed_his clears (ultraslow): a raw-yield-0 row with
    # several reuse flags is an undefined encoding on some forms (an FFMA with three).
    # Reuse is a cache hint, so clearing it never changes what the row computes.
    clear_reuse_rows: Optional[tuple] = None
    # With schedule_kernel(compiled_own=True): the verifier records (surface.Spacing) taken out
    # of ``hazards`` because they sit on ptxas's own untouched spacing (compiled_own.py).
    own_accepted: list = dataclasses.field(default_factory=list)
    # Exact per-row 4-bit operand-reuse masks (0..15) when the backend synthesized or pruned reuse.
    reuse_masks: Optional[tuple] = None
    # Rust's scheduler only: its records that are no scheduling refusal (a decode failure, a cap, an internal
    # limit; rs_backend.not_scheduling), named by provenance or reason. A refusal with any never reruns on Python.
    not_scheduling: tuple = ()

    def packed_his(self, his: Iterable[int],
                   allow_hazards: bool = False) -> list:
        """New high words with the generated fields replaced. Raises ValueError
        rather than truncate an out-of-range field, or when the schedule carries
        a hazard or infeasibility unless ``allow_hazards``."""
        refused = bool(self.hazards or self.barrier_hazards or self.infeasibilities)
        if not allow_hazards and refused:
            first = (self.hazards or self.barrier_hazards
                     or self.infeasibilities)[0]
            raise ValueError(
                "refusing to pack a schedule with %d stall hazard(s), %d "
                "barrier hazard(s) and %d infeasibilit(ies) (first: %s); "
                "pass allow_hazards=True to pack it anyway"
                % (len(self.hazards), len(self.barrier_hazards),
                   len(self.infeasibilities), first))
        his = list(his)
        given = his
        if self.reference_free:
            if self.texts is None or len(self.texts) != len(his):
                raise ValueError("a reference-free schedule packs only "
                                 "with the texts it was scheduled on")
            _, his = reference_free_inputs(self.texts, his)
        bars = (self.wrtdb, self.readb, self.watdb)
        out = pack_rows(his, timing=(self.stalls, self.yields),
                        barriers=None if all(v is None for v in bars) else bars,
                        refused=refused,
                        reuse_masks=self.reuse_masks, clear_reuse_rows=self.clear_reuse_rows)
        _suspended.refuse_if_changed(self.edit_refusal, given, out,
                                     "packed_his")
        return out


@dataclasses.dataclass
class InstrModeDiff:
    """One instruction the risky (lift off) and conservative (lift on) schedules
    assign differently."""
    i: int
    text: str
    risky_stall: int
    cons_stall: int
    risky_yield: int
    cons_yield: int
    risky_wait: Optional[int] = None
    cons_wait: Optional[int] = None
    risky_set: Optional[tuple] = None    # (wrtdb, readb)
    cons_set: Optional[tuple] = None

    @property
    def stall_delta(self) -> int:
        """Extra issue spacing conservative adds here (never negative)."""
        return self.cons_stall - self.risky_stall

    def render(self) -> str:
        flags = []
        if self.risky_stall != self.cons_stall:
            flags.append("stall %d->%d (%+d)" % (
                self.risky_stall, self.cons_stall, self.stall_delta))
        if self.risky_yield != self.cons_yield:
            flags.append("yield %d->%d" % (self.risky_yield, self.cons_yield))
        if self.risky_wait != self.cons_wait and self.risky_wait is not None:
            flags.append("wait 0x%02x->0x%02x" % (self.risky_wait, self.cons_wait))
        if self.risky_set != self.cons_set and self.risky_set is not None:
            flags.append("set %s->%s" % (self.risky_set, self.cons_set))
        return "[%4d] %-40s %s" % (self.i, ", ".join(flags), self.text.strip())


@dataclasses.dataclass
class ModeDiff:
    """Risky vs conservative schedules of one kernel and the instructions that
    differ; ``schedule`` is the one you would ship."""
    primary: str
    risky: "KernelSchedule"
    conservative: "KernelSchedule"
    diffs: list

    @property
    def schedule(self) -> "KernelSchedule":
        return self.risky if self.primary == "risky" else self.conservative

    @property
    def other(self) -> "KernelSchedule":
        return self.conservative if self.primary == "risky" else self.risky

    @property
    def n_diff(self) -> int:
        return len(self.diffs)

    @property
    def risky_cycles(self) -> int:
        return sum(self.risky.stalls)

    @property
    def cons_cycles(self) -> int:
        return sum(self.conservative.stalls)

    @property
    def stall_cycle_delta(self) -> int:
        """Issue cycles conservative spends beyond risky."""
        return self.cons_cycles - self.risky_cycles

    def summary(self) -> str:
        n = len(self.risky.stalls)
        infl = 100 * self.stall_cycle_delta / max(self.risky_cycles, 1)
        return ("%d/%d instructions differ (risky vs conservative); "
                "risky %d cyc, conservative %d cyc (+%d, %.1f%% more); "
                "shipping %s" % (self.n_diff, n, self.risky_cycles,
                                 self.cons_cycles, self.stall_cycle_delta,
                                 infl, self.primary))

    def render(self, limit: Optional[int] = None) -> str:
        rows = self.diffs if limit is None else self.diffs[:limit]
        body = "\n".join(d.render() for d in rows)
        if limit is not None and len(self.diffs) > limit:
            body += "\n  ... and %d more" % (len(self.diffs) - limit)
        return self.summary() + ("\n" + body if body else "")




UNPROVEN_REACH = "unproven-reach"


@dataclasses.dataclass
class PartialFillResult:
    """Result of ``Scheduler.fill_partial``: ``ok`` only when hazard-free with
    every pin honored; otherwise ``warnings()`` says which sites cannot be fixed (a fill with a
    free stall whose barrier plan refuses names only the plan's records, see fill_partial)."""
    stalls: list
    yields: list
    wrtdb: list
    readb: list
    watdb: list
    ok: bool
    infeasibilities: list
    pin_violations: list = dataclasses.field(default_factory=list)
    # (row, pinned stall, shipped stall) of each raise-only pinned row the fill raised
    raised: list = dataclasses.field(default_factory=list)
    texts: Optional[list] = None
    # "none" in exact mode, which has no floor tables: only encoding and scoreboard gates ran.
    floor_layer: str = "conservative"
    guessed_rw: list = dataclasses.field(default_factory=list)
    # (row, index) wait bits the opt-in stale prune dropped
    stale_pruned: list = dataclasses.field(default_factory=list)
    edit_refusal: Optional[str] = None
    # (consumer row, producer row) of ptxas's own lint records an additive fill left to its caller
    left_records: list = dataclasses.field(default_factory=list)
    # compiler words below the timing law kept as NVIDIA wrote them: each a dict with the producer
    # and consumer rows, the register, the spacing, the law's value and a note. Some name a
    # possible law bug (the reference's identical window holds them); those whose "rule" is
    # UNPROVEN_REACH are pairs only the reach proof stood against, kept because no raise fit
    law_kept: list = dataclasses.field(default_factory=list)
    clear_reuse_rows: Optional[tuple] = None
    reuse_masks: Optional[tuple] = None

    def packed_his(self, his: Iterable[int]) -> list:
        """Raises ValueError rather than truncate a field; pinned values come from the caller."""
        his = list(his)
        # Some failed fills can still ship after a waiver. Only show an illegal
        # input timing when the encoding gate or an earlier plan refusal blocks
        # that path. The baseline report still needs to compare the wait bits.
        diagnostic = not self.ok and any(
            inf.rule in ("encoding", "ControlLegality", "pin-plan", "foreign-wait")
            for inf in self.infeasibilities)
        out = pack_rows(his, timing=(self.stalls, self.yields),
                        barriers=(self.wrtdb, self.readb, self.watdb),
                        refused=not self.ok, keep_input_timing=diagnostic,
                        reuse_masks=self.reuse_masks, clear_reuse_rows=self.clear_reuse_rows)
        _suspended.refuse_if_changed(self.edit_refusal, his, out,
                                     "partial-fill packed_his")
        return out

    def warnings(self) -> list:
        """Every recorded illegal site and pin violation, rendered (a fill with a free stall whose
        barrier plan refuses records only the plan's sites). A pair kept below the timing law is
        not one (``law_notes``)."""
        return [inf.render(self.texts) for inf in self.infeasibilities] \
            + list(self.pin_violations)

    def law_notes(self) -> list:
        """Each compiler word kept below the timing law (``law_kept``), rendered."""
        return ["[LAW] dep %d->%d%s at %s cycles, the law says %s: %s" % (
            x["producer"], x["consumer"], " on %s" % x["reg"] if x.get("reg") else "",
            x["spacing"], x["law"], x["note"]) for x in self.law_kept]

    def summary(self) -> str:
        if self.ok:
            reach = sum(1 for x in self.law_kept if x.get("rule") == UNPROVEN_REACH)
            law = len(self.law_kept) - reach
            kept = ((", %d compiler word(s) kept below the timing law (possible law bugs)" % law
                     if law else "")
                    + (", %d pair(s) kept at NVIDIA's spacing that the scheduler could not prove "
                       "NVIDIA's own and could not raise to the law" % reach if reach else ""))
            return "partial-fill OK: %d instructions filled, all pins honored, " \
                   "hazard-free%s" % (len(self.stalls), kept)
        return ("partial-fill INFEASIBLE: %d site(s) cannot be made legal "
                "without changing a pin (%d pin violation(s))" % (
                    len(self.infeasibilities), len(self.pin_violations)))

    def report(self) -> str:
        w = self.warnings() + self.law_notes()
        return self.summary() + ("\n  " + "\n  ".join(w) if w else "")


@dataclasses.dataclass
class FillReport:
    """Result of a whole-cubin fill."""
    kernels: dict
    n_instructions: int
    n_patched: int
    hazards: list
    # Agreement with the input's control bits (meaningful only when it still has them):
    stall_exact: float
    stall_under: float
    yield_match: float
    barrier_hazards: list = dataclasses.field(default_factory=list)
    # Kernel name -> 'keep' (NVIDIA's bits ride), 'repaired' (NVIDIA's plan plus
    # the asked waits) or 'regenerated'.
    barrier_flavors: dict = dataclasses.field(default_factory=dict)
    # Kernel name -> the keep-leg refusals that triggered repair or regeneration.
    ladder_fallbacks: dict = dataclasses.field(default_factory=dict)
    # 'ladder' | 'keep' | 'regen'; None when the caller asked for a flavor outright.
    barrier_policy: Optional[str] = None
    guessed_rw: dict = dataclasses.field(default_factory=dict)
    def summary(self) -> str:
        s = (f"{self.n_instructions} instructions, "
             f"{self.n_patched} patched; stall exact "
             f"{100*self.stall_exact:.2f}% / under "
             f"{100*self.stall_under:.3f}%, yield match "
             f"{100*self.yield_match:.2f}%, "
             f"hazards {len(self.hazards)}")
        # The keep flavor generates no barrier fields yet still verifies the input
        # plan, so a refusal must print even when wrtdb is None.
        if self.barrier_hazards or \
                any(ks.wrtdb is not None for ks in self.kernels.values()):
            s += f", barrier hazards {len(self.barrier_hazards)}"
        if self.barrier_flavors:
            n = collections.Counter(self.barrier_flavors.values())
            n_rep = n.get("repaired", 0)
            s += (f"; barrier flavor keep {n.get('keep', 0)}/"
                  + (f"repaired {n_rep}/" if n_rep else "")
                  + f"regenerated "
                  f"{len(self.barrier_flavors) - n.get('keep', 0) - n_rep}"
                  + (f" (policy {self.barrier_policy})"
                     if self.barrier_policy else ""))
            if self.ladder_fallbacks:
                s += (f", ladder fallback on {len(self.ladder_fallbacks)} "
                      f"kernel(s)")
        return s


@dataclasses.dataclass
class PreserveResult:
    """Result of ``Scheduler.preserve_reschedule``. ``ok=False`` is the
    fail-safe refusal: the caller falls through to full regeneration.
    ``cycle_delta`` is against NVIDIA's input, the baseline a cost model prices."""
    ok: bool
    tier: Optional[str]                 # 'identity' | 'window' | None
    words: Optional[list]
    window: Optional[tuple] = None      # (lo, hi) regenerated span
    cycle_delta: int = 0
    reason: str = ""
    n_hoist: int = 0                    # add-only wait bits added at the seam
    n_pad: int = 0                      # raise-only stall pads at the seam
    residual_changed: int = 0           # preserved rows whose word the seam changed
    texts: Optional[list] = None        # permuted texts (parallel to words)
    new_order: Optional[list] = None    # the emitted permutation

    def summary(self) -> str:
        if not self.ok:
            return "preserve REFUSED (%s) — caller falls through to full regen" \
                % self.reason
        if self.tier == "identity":
            return "preserve tier(i) identity: NVIDIA control words verbatim, " \
                   "0 reschedule tax (byte-identical)"
        return ("preserve tier(ii) window %s: %d hoist / %d pad, %d preserved "
                "row(s) changed at the seam, cycle_delta %+d vs NVIDIA" % (
                    self.window, self.n_hoist, self.n_pad,
                    self.residual_changed, self.cycle_delta))
