"""The LDGSTS guard: ptxas's three never-executed ``@!PT LDS RZ, [RZ]`` rows before the first LDGSTS of a
run (docs/INLINE_SASS.md §21).

On sm_120a an STS followed by an LDGSTS to the same shared address sometimes left the STS's value (162 wrong
in 19,250 noisy launches); with ptxas's rows the same layout gave 0 in 8,250. They work as MIO entries, not
time: three NOPs in the same slots did not protect (analysis/sm120/o_predctrl/ldgsts_noise). ptxas 13.4 emits
them from sm_80 to sm_120a and they never run, so the guard applies everywhere.

Placement is ptxas's: before an LDGSTS whose nearest earlier shared-memory row is not an LDGSTS (or is
unseen: block entry, a label), unless three fillers already sit there. The rows are pinned to ptxas's
control so the scheduler neither moves nor re-controls them.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, List, Sequence, Tuple

from rsi_core.sass_memory import SHARED_MEMORY_ROOTS

__all__ = ["FILLER_TEXT", "FILLER_SPAN", "FILLER_WORD", "FILLER_CONTROL",
           "COUNT", "NOTE", "SHARED_ROOTS", "is_filler", "is_shared",
           "is_ldgsts", "insert"]

FILLER_TEXT = "@!PT LDS RZ, [RZ]"
# stall 1, yield bit 1 (no Y), no barriers, no waits
FILLER_SPAN = "{S1 W- R- B-}"
FILLER_CONTROL = {"stall": 1, "yield": 1, "wr_barrier": 7, "rd_barrier": 7, "wait_mask": 0}
# the whole word as ptxas 13.4 emits it on sm_80 .. sm_120a
FILLER_WORD = (0x000fe20000000800 << 64) | 0x00000000fffff984
COUNT = 3
NOTE = "ldgsts guard"

# Shared barriers also end a run, even when they transfer no data.
SHARED_ROOTS = SHARED_MEMORY_ROOTS | {"ARRIVES", "SYNCS", "USYNCS", "UTCBAR", "UTCATOMSWS"}


def _insn(row: Any) -> bool:
    return getattr(row, "kind", "insn") == "insn" and not getattr(row, "opaque", False)


def is_filler(row: Any) -> bool:
    """``@!PT LDS RZ, [RZ]`` whatever its span (a raw word decoding to it too)."""
    return (_insn(row) and row.guard == "@!PT" and row.opcode == "LDS"
            and [o.replace(" ", "") for o in row.operands] == ["RZ", "[RZ]"])


def is_ldgsts(row: Any) -> bool:
    return _insn(row) and row.base_opcode == "LDGSTS"


def is_shared(row: Any) -> bool:
    """A row that may touch shared memory (a filler does not count)."""
    return _insn(row) and row.base_opcode in SHARED_ROOTS and not is_filler(row)


def _filler(line: int) -> Any:
    from . import syntax
    row = syntax.parse_body([(line, f"{FILLER_SPAN} {FILLER_TEXT}")])[0]
    assert row.control == FILLER_CONTROL, row.control
    return row


def insert(rows: Sequence[Any]) -> Tuple[List[Any], List[Any]]:
    """``rows`` with the guard inserted where the rule needs it -> ``(rows, added)``. Each inserted row
    carries the LDGSTS's source line; an authored filler without a span is pinned like an inserted one."""
    out: List[Any] = []
    added: List[Any] = []
    run = False          # the nearest shared-memory row so far is an LDGSTS
    fill = 0             # fillers since that row or the boundary
    for r in rows:
        if getattr(r, "kind", "insn") == "label":
            run, fill = False, 0          # a join: predecessors unseen
        elif is_ldgsts(r):
            if not run and fill < COUNT:
                new = [_filler(r.line) for _ in range(COUNT)]
                out.extend(new)
                added.extend(new)
            run, fill = True, 0
        elif is_filler(r):
            fill += 1
            if r.control is None:
                r = replace(r, control=dict(FILLER_CONTROL), span=FILLER_SPAN, span_norm=FILLER_SPAN)
        elif is_shared(r):
            run, fill = False, 0
        out.append(r)
    return out, added
