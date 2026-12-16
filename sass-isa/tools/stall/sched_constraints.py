"""sched_constraints: the pin specification and fail-closed reporting of the
constrained partial fill.

The from-scratch flow (repair_schedule -> generate_barriers ->
Scheduler.schedule_kernel) takes an optional ``constraints``; None is
byte-identical to the unconstrained path. A leaf module, so predict_stall can
import it without a cycle.

  * ``stall_fixed[i]``: the stall is exact (O1).
  * ``set_fixed[i]``: the wrtdb/readb SETs are exact (O2).
  * ``stall_raise[i]``: a pinned stall that may rise, never fall (the
    compiler's own rows at minimal-pin); a longer stall only delays issue.
  * waits are add-only on every row (O3).
"""
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import rsi_ctrl  # noqa: F401  (find rsi_core when the tools run without an installation)
from rsi_core.sched_records import dependency_rows  # noqa: E402


@dataclass
class Infeasibility:
    """One site the pins make impossible, collected so every such site is
    reported at once; ``render`` words it against the kernel text."""
    # 'raw' | 'waw' | 'war' (fixed-latency floor), 'scoreboard', 'encoding',
    # 'pin-plan' (a pin-blind barrier plan), 'guard' (KNOWN_DEFECTS D166), a 'keep-*'
    # record of the realloc wait guard (sass_sched.wait_keep) or 'foreign-wait' (a wait the
    # additive tier would add on an index an event that may wait for other warps holds,
    # sass_sched.foreign_wait) or 'alloc-drain' (the TRY_ALLOC drain, tryalloc_drain)
    rule: str
    i: int  # producer for floor rules; offender/consumer (h.i) for 'scoreboard'
    j: int  # consumer for floor rules; producer (h.j) for 'scoreboard'
    floor: Optional[int] = None  # the spacing the dependency requires
    achieved: Optional[int] = None  # the largest spacing the free slots allow
    reg: Optional[str] = None
    note: str = ""  # why no pin-respecting move exists
    dep: Optional[str] = None  # 'raw_or_dep' class: 'RAW' / 'WAW' / 'WAR'
    # A 'scoreboard' record's barrier-walk fields (scoreboard_record): the walk's rule id
    # ('S1' to 'S10', 'X3'), its hazard kind ('war-nosb', ...) and the tokens of its note
    # ('nosb', 'floor-met', 'held', 'unsb-overflow', ...). Readers such as the reference vouch
    # (sass_sched.vouch) match a record by these and by ``rule``, never by how ``note`` is
    # worded. Left out of repr, so rendered and logged records read as before. The tokens are
    # a sorted tuple, not a set, so a record pickles to the same bytes in every process (a set's
    # order follows string hashes, and kerneltools compares fill answers by their pickles).
    walk_rule: Optional[str] = field(default=None, repr=False)
    walk_kind: Optional[str] = field(default=None, repr=False)
    walk_tokens: Tuple[str, ...] = field(default=(), repr=False)

    def render(self, texts: Optional[Sequence[str]] = None) -> str:
        producer, consumer = dependency_rows(self.rule, self.i, self.j, self.walk_rule, self.note)
        p = c = ""
        if texts is not None and 0 <= producer < len(texts):
            p = "  producer [%d]: %s" % (producer, texts[producer].strip())
        if texts is not None and 0 <= consumer < len(texts) and consumer != producer:
            c = "  consumer [%d]: %s" % (consumer, texts[consumer].strip())
        head = "[%s] " % self.rule.upper()
        if self.rule == "encoding":
            head += "pinned control word at instr %d is illegal" % self.i
        elif self.rule.startswith("keep-"):
            # the realloc wait guard's records (sass_sched.wait_keep) carry their whole reason
            return "\n".join(x for x in (head + self.note, p, c) if x)
        elif self.rule == "pin-plan":
            head += ("the barrier plan does not honour the pinned SET bits "
                     "at instr %d" % self.i)
        elif self.floor is not None and self.achieved is not None:
            head += ("dep %s%d->%d needs spacing >= %d but pinned stalls cap it "
                     "at %d (short by %d)" % (
                         (self.reg + " ") if self.reg else "", producer, consumer,
                         self.floor, self.achieved, self.floor - self.achieved))
        elif producer < 0 <= consumer:
            # a one-row record (S2/S3/S5/S6 without a producer); readers still
            # accept the old "dep -1->C" spelling of cached logs
            head += ("row %d cannot be covered without changing a pin "
                     "(a rule on this row alone, no producer row)" % consumer)
        else:
            head += "dep %d->%d cannot be covered without changing a pin" % (
                producer, consumer)
        if self.note:
            head += " — " + self.note
        return "\n".join(x for x in (head, p, c) if x)


def scoreboard_record(h) -> Infeasibility:
    """The 'scoreboard' record of a blocking ``verify_barriers.Hazard`` ``h``: its rows,
    register and note, and its walk fields. Both barrier walks (the Python one and its Rust
    twin) build a hazard's note as comma-joined tokens, so the tokens are the walk's own
    fields; the record's ``note`` is only their rendering."""
    return Infeasibility(
        rule="scoreboard", i=h.i if h.i is not None else -1,
        j=h.j if h.j is not None else -1, reg=h.reg,
        note="uncovered scoreboard dep (verify_barriers %s): %s" % (h.rule, h.note),
        walk_rule=h.rule, walk_kind=h.kind,
        walk_tokens=tuple(sorted({t for t in (h.note or "").split(",") if t})))


@dataclass
class Constraints:
    """Which degrees of freedom are frozen; None masks are free, so an all-None
    Constraints equals ``constraints=None``."""
    stall_fixed: Optional[Tuple[bool, ...]] = None
    set_fixed: Optional[Tuple[bool, ...]] = None
    stall_raise: Optional[Tuple[bool, ...]] = None
    # the input's pinned values: the final O1/O2/O3 guards check against these,
    # never the stripped or regenerated bits (None: a mask-only Constraints)
    pinned_stall: Optional[Tuple[Optional[int], ...]] = None
    pinned_wrtdb: Optional[Tuple[Optional[int], ...]] = None
    pinned_readb: Optional[Tuple[Optional[int], ...]] = None
    input_watdb: Optional[Tuple[int, ...]] = None  # the add-only O3 baseline
    # filled by the solver layers for the fill's warning report
    infeasibilities: List[Infeasibility] = field(default_factory=list)

    def stall_pinned(self, i: int) -> bool:
        return self.stall_fixed is not None and self.stall_fixed[i]

    def stall_raisable(self, i: int) -> bool:
        """A pinned stall the fill may raise (never lower)."""
        return (self.stall_raise is not None and self.stall_raise[i]
                and self.stall_pinned(i))

    def stall_movable(self, i: int) -> bool:
        """Free, or pinned but raisable: may absorb a floor deficit."""
        return not self.stall_pinned(i) or self.stall_raisable(i)

    def set_pinned(self, i: int) -> bool:
        return self.set_fixed is not None and self.set_fixed[i]

    # high control word: stall@41(4b), wrtdb@46(3b), readb@49(3b), watdb@52(6b)
    _STALL_SHIFT, _WRTDB_SHIFT, _READB_SHIFT, _WATDB_SHIFT = 41, 46, 49, 52

    @classmethod
    def from_his(cls, his, stall_pin=None, bar_pin=None,
                 stall_raise=None) -> "Constraints":
        """The canonical constructor: pin masks plus the pinned values and every
        row's input wait mask, read from ``his``."""
        n = len(his)
        c = cls.from_masks(n, stall_pin, bar_pin)
        if stall_raise is not None:
            c.stall_raise = cls.from_masks(n, stall_raise).stall_fixed
        c.pinned_stall = tuple(
            ((his[i] >> cls._STALL_SHIFT) & 0xF) if c.stall_pinned(i) else None
            for i in range(n))
        c.pinned_wrtdb = tuple(
            ((his[i] >> cls._WRTDB_SHIFT) & 7) if c.set_pinned(i) else None
            for i in range(n))
        c.pinned_readb = tuple(
            ((his[i] >> cls._READB_SHIFT) & 7) if c.set_pinned(i) else None
            for i in range(n))
        c.input_watdb = tuple((his[i] >> cls._WATDB_SHIFT) & 0x3F
                              for i in range(n))
        return c

    def check(self, stalls, wrtdb=None, readb=None, watdb=None) -> list:
        """Pin violations (O1 stall, O2 SET, O3 removed wait); empty when honored."""
        v = []
        for i in range(len(stalls)):
            if (self.stall_pinned(i) and self.pinned_stall is not None
                    and self.pinned_stall[i] is not None):
                if self.stall_raisable(i):
                    if stalls[i] < self.pinned_stall[i]:
                        v.append("O1 stall[%d]=%d < raise-only pin %d"
                                 % (i, stalls[i], self.pinned_stall[i]))
                elif stalls[i] != self.pinned_stall[i]:
                    v.append("O1 stall[%d]=%d != pinned %d"
                             % (i, stalls[i], self.pinned_stall[i]))
            if (self.set_pinned(i) and self.pinned_wrtdb is not None
                    and self.pinned_wrtdb[i] is not None):
                if wrtdb is not None and wrtdb[i] != self.pinned_wrtdb[i]:
                    v.append("O2 wrtdb[%d]=%d != pinned %d"
                             % (i, wrtdb[i], self.pinned_wrtdb[i]))
                if readb is not None and readb[i] != self.pinned_readb[i]:
                    v.append("O2 readb[%d]=%d != pinned %d"
                             % (i, readb[i], self.pinned_readb[i]))
            if (watdb is not None and self.input_watdb is not None
                    and (watdb[i] & self.input_watdb[i]) != self.input_watdb[i]):
                v.append("O3 watdb[%d]=0x%02x drops input wait 0x%02x"
                         % (i, watdb[i], self.input_watdb[i]))
        return v

    @classmethod
    def from_masks(cls, n: int, stall_pin=None, bar_pin=None) -> "Constraints":
        """Build from per-row bool masks or index iterables. An int sequence is
        always indices: [0, 1] for a 2-row kernel would be ambiguous."""
        def norm(m):
            if m is None:
                return None
            m = list(m)
            if m and all(isinstance(x, bool) for x in m):
                if len(m) != n:
                    raise ValueError(
                        "bool pin mask must have length n=%d (got %d)"
                        % (n, len(m)))
                return tuple(m)
            if any(isinstance(x, bool) for x in m):
                raise ValueError("pin specs must not mix bool masks and "
                                 "index values")
            s = set(m)
            bad_type = sorted((k for k in s if not isinstance(k, int)),
                              key=repr)
            if bad_type:
                raise ValueError("pin indices must be ints: %r" % bad_type)
            bad = sorted(k for k in s if not (0 <= k < n))
            if bad:
                raise ValueError("pin indices out of range 0..%d: %r"
                                 % (n - 1, bad))
            return tuple(k in s for k in range(n))
        return cls(stall_fixed=norm(stall_pin), set_fixed=norm(bar_pin))
