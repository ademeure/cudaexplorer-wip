"""The emitter's row-level laws and helpers: control words, opcode roots, register reads.

The issue law (sm_100a, E0460/E0541/E0555): an inserted vector row (CS2R, R2UR, MOV) takes
VECTOR_GAP = 2 cycles before a row of the pacing class (model.paced_roots) and
UNPACED_GAP = 1 before anything else; a paced row before ours keeps >= 2, any other keeps
1 at yield 1 and 2 at yield 0. A UMOV at yield 1 takes UNIFORM_GAP = 1. Rows are pinned at
the cycles they really take; an arch without tables counts every row as paced.

The gift: the row before an insertion gives up stall for the inserted rows, so every user
row keeps its ptxas issue slot. What it cannot give is paid: ``perturbation``.

The yield law: inserted rows run yield 1 (E0528: never slower) unless the stall is outside
1..11 (unencodable), or a bracket's post stamp whose waiter was yield 0: the waiter turns
yield 1 and the post stamp yields in its place at stall >= 2 (D4.4).
"""
from __future__ import annotations

import re
from typing import Optional

from ..sasstext import base_opcode as _base_opcode
from .model import CS2R_TO_R2UR_FLOOR, KtimeError, Point, STORAGE_RING

# Issue cycles of an inserted row (see the issue law above).
VECTOR_GAP = 2
UNPACED_GAP = 1
UNIFORM_GAP = 1
YIELD_MAX_STALL = 11
# An immediate ring store rides a UR courier written right at the capture.
R2UR_STALL = 2


def _floor(home) -> int:
    """Least stall a capture carries: 1, or the R2UR feed floor when the courier move follows."""
    return CS2R_TO_R2UR_FLOOR if (home is not None and
                                  home.courier_immediate) else 1


CLOCK = "SR_CLOCKLO"

# Roots with no usable fall-through slot after them. BAR, WARPSYNC, NANOSLEEP and BSSY fall
# through: listing them made every __syncthreads() bracket unemittable.
_DIRECT_BRANCH_ROOTS = frozenset({"BRA", "JMP"})
_HEX_TGT_RE = re.compile(r"\b0x([0-9a-fA-F]+)\s*;?\s*$")
CF_ROOTS = ("BRA", "BRX", "JMP", "JMX", "CAL", "CALL", "RET", "EXIT",
            "BSYNC", "KILL", "BREAK")
# Uniform-datapath roots beside the U* opcodes: a UMOV next to one gets no 1-cycle credit
# (E0528). R2UR counts as vector-side: 2 cycles beside an IADD3 or a CS2R.
UNIFORM_ROOTS = ("S2UR", "LDCU", "R2UR")
# Least distance from a fixed-latency write to our next write of the register: the scheduler's
# WAW floor (5 for IMAD -> CS2R) plus the writer's own issue gap, which is not ours to pin.
WAW_FLOOR = 6


def decode_his(hi: int) -> list:
    """Raw control fields of a 128-bit word's high half: [stall, yield, wr, rd, wait, reuse]."""
    return [(hi >> 41) & 15, (hi >> 45) & 1, (hi >> 46) & 7,
            (hi >> 49) & 7, (hi >> 52) & 63, (hi >> 58) & 15]


def _breaks_chain(r, cyc: int) -> bool:
    """The chain rule for one row between two reads: yield 1, stall <= 2, no wait. A waiting
    row would put its wait into the next point's span."""
    return (r.ctrl is None or r.y0_now or cyc > 2
            or int(r.ctrl.get("wait_mask", 0)) != 0)


def _ctrl(stall, yld=None, wr=7, rd=7, wait=0):
    """A pinned control word. ``yld`` None takes the yield law; yield 1 with an unencodable
    stall refuses (apply-project would refuse the word)."""
    stall = int(stall)
    if yld is None:
        yld = 1 if 1 <= stall <= YIELD_MAX_STALL else 0
    elif yld and not 1 <= stall <= YIELD_MAX_STALL:
        raise KtimeError(
            "ktime_sched_verify",
            f"yield 1 with stall {stall} is not an encodable control word "
            f"(yield 1 needs stall 1..{YIELD_MAX_STALL})")
    return {"stall": stall, "yield": int(yld), "wr_barrier": int(wr),
            "rd_barrier": int(rd), "wait_mask": int(wait)}


def _expect_root(text: str) -> str:
    """The row's written opcode root, guard and modifiers cut: what a recipe ``expect`` matches
    against the decoded text. Never the classifier's NOP for a row that cannot transfer."""
    t = text.strip().rstrip(";").strip()
    if t.startswith("@"):
        t = t.split(None, 1)[1] if " " in t else ""
    return t.split(None, 1)[0].split(".", 1)[0] if t else ""


def _root(text: str) -> str:
    """The opcode root as KernelScope classifies it: a never-taken control row
    (``BRA.U !UPT``) reads NOP, so a stamp goes where a NOP's would."""
    return _base_opcode(text.rstrip().rstrip(";"))


# Our uniform rows that do not start with "U" (E0556: CS2UR issues 1 cycle from anything).
UNIFORM_STAMP_ROOTS = ("CS2UR",)


def _is_uniform(text: str) -> bool:
    """An inserted uniform-datapath row: UNIFORM_GAP cycles at yield 1."""
    root = _root(text)
    return root.startswith("U") or root in UNIFORM_STAMP_ROOTS


def _no_credit(text: str) -> bool:
    """A neighbour that denies a UMOV its 1-cycle credit."""
    return _is_uniform(text) or _root(text) in UNIFORM_ROOTS


_UNIT_RE = re.compile(r"^(U?R)(\d+)$")


def _reads_gpr(text: str) -> bool:
    """Does our row read a GPR? R2UR and MOV from a register do; CS2R, UMOV and MOV RZ do not."""
    t = text.strip()
    if t.startswith("@"):
        t = t.split(None, 1)[1] if " " in t else ""
    parts = t.split(None, 1)
    if len(parts) < 2:
        return False
    ops = [o.strip().rstrip(";") for o in parts[1].split(",")]
    return any(re.fullmatch(r"-?\|?R\d+\|?(\.reuse)?", o) for o in ops[1:])


def _first_dest(text: str) -> str:
    """The first operand as written (``R5``, ``UR9``, ``RZ``), "" when there is none."""
    t = text.strip()
    if t.startswith("@"):
        t = t.split(None, 1)[1] if " " in t else ""
    parts = t.split(None, 1)
    if len(parts) < 2:
        return ""
    return parts[1].split(",")[0].strip().rstrip(";")


def _dest_units(text: str) -> frozenset:
    """The register a row writes, over-approximated: an R or UR first operand plus the next
    index (64-bit results). Stores and predicate-only rows write none."""
    op0 = _first_dest(text)
    m = _UNIT_RE.match(op0)
    if m is None:
        return frozenset()
    kind, n = m.group(1), int(m.group(2))
    return frozenset({f"{kind}{n}", f"{kind}{n + 1}"})


def waitmove_why(pt: Point) -> str:
    """Why the wait may not move onto a CS2R before ``pt.row`` ("" = it may). A producer before
    the waiter is far enough: the pre stamp's 2 cycles plus its stall of >= 1 beat S7's 2.
    A producer after the waiter (a loop-carried arm) is unproven, and a barrier waits after
    it issues, so moved stamps would time the scoreboard wait instead."""
    if pt.kind == "bar":
        return ("a barrier's wait comes after it issues: the post stamp "
                "must follow it")
    for pr in pt.producers:
        if pr.barrier in pt.wait_bits and pr.row >= pt.row:
            return (f"producer {pr.pc} sits after the waiter (loop-carried "
                    f"arm): its distance is not proven")
    return ""


def _cs2r(reg: str) -> str:
    return f"CS2R.32 {reg}, {CLOCK}"


def _prod_row(pp) -> Optional[int]:
    """The row a point's producer stamp follows: the ring's own row for a ring-homed stamp
    (D14), else ``producer_row`` (D4.6)."""
    home = pp.home_prod
    if home is not None and home.storage == STORAGE_RING:
        return getattr(pp.point, "producer_ring_row", None)
    return pp.point.producer_row


def _stamp(home) -> str:
    """The capture row: ``CS2UR.32 URk`` into a direct UR home (D3), else ``CS2R.32 Rk``."""
    if home.direct:
        return f"CS2UR.32 {home.regs[0]}, {CLOCK}"
    return _cs2r(home.regs[0])


def _r2ur(home) -> str:
    return f"R2UR {home.regs[-1]}, {home.regs[0]}"


class _Row:
    """One row of the final layout for the cost ledger: inserted (``user`` None) or a user row.
    ``ctrl`` is the op's live control dict (a later insertion may take cycles from it down to
    ``floor``); None = SCHED."""
    __slots__ = ("text", "ctrl", "floor", "uniform", "user", "yld0")

    def __init__(self, text, ctrl, floor, user=None):
        self.text = text
        self.ctrl = ctrl
        self.floor = floor
        self.uniform = _is_uniform(text)
        self.user = user
        self.yld0 = False              # a user row's ORIGINAL yield 0

    @property
    def stall(self) -> int:
        return VECTOR_GAP if self.ctrl is None else int(self.ctrl["stall"])

    @property
    def y0_now(self) -> bool:
        """Yield 0 as the row will run (a waiter may now be yield 1, a post stamp yield 0)."""
        return self.ctrl is not None and int(self.ctrl["yield"]) == 0

    @property
    def cycles(self) -> int:
        """Issue cycles the row takes in the final layout."""
        return max(self.stall, VECTOR_GAP) if self.y0_now else self.stall


# The stall a hang store keeps after arming its read barrier: the next capture waits on it,
# and S7 ignores a wait less than 2 cycles after the setter.
STORE_RD_FLOOR = 2
