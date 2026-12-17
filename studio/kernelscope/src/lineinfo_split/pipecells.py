"""Read issue blockers, flags and bank cycles from the SM Latency Model. Every
``sass_pipe`` reply carries ``bcy`` (``bank_cells``), which the page reads, and the agent's text and
range sums call ``bank_cycles``.

pipemodel.py pads an unfillable column with 0 (``conf`` on an unsettled row, or every row without
bank data); a padded 0 is no measurement, so ``bank_cycles`` reads it as None and every reader
prints ``?`` or counts the row apart.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union

from rsi_core.sass_text import depbar_drains, depbar_form

FLAG_WORDS = (
    (2, "est"), (8, "unit?"), (128, "rel?"), (256, "waits-rel?"),
    (1024, "lb"), (2048, "class-est"), (4096, "wait-too-soon"), (8192, "never-runs"),
    (65536, "below-contract"), (131072, "below-observed"), (524288, "guard-off"),
)
BIND = {0: "start", 1: "gap", 2: "sb", 3: "unit", 4: "bank", 5: "ctl"}


def cell(res: dict, key: str, i: int, default=-1):
    col = res.get(key)
    return col[i] if isinstance(col, list) and 0 <= i < len(col) else default


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def bank_cycles(res: dict, i: int) -> Optional[Union[int, float]]:
    """Row i's register-file read cycles (``conf``), or None when unknown (no bank data, an
    unsettled ``btip[i].unknown`` row, or no number)."""
    if not isinstance(res, dict) or res.get("bank") is None:
        return None
    bt = cell(res, "btip", i, None)

    def cnt(k: str) -> bool:
        v = cell(res, k, i, None)
        return _num(v) and v >= 0
    # a tip that names an unknown: any value but null / false
    u = bt.get("unknown") if isinstance(bt, dict) else None
    if u is not None and u is not False and not cnt("be") and not cnt("bo"):
        return None
    c = cell(res, "conf", i, None)
    return c if _num(c) else None


def bank_cells(res: dict) -> List[Optional[Union[int, float]]]:
    """``bank_cycles`` of every row of the reply: its ``bcy`` column."""
    n = res.get("n") if isinstance(res, dict) else None
    return [bank_cycles(res, i) for i in range(n if isinstance(n, int) and n > 0 else 0)]


def setters(res: dict, sass: Sequence[Optional[str]],
            guard_on: Sequence[int] = ()) -> List[Optional[Tuple[int, Optional[int]]]]:
    """Per row, what held its issue cycle: ``(row, scoreboard)`` for a wait,
    ``(row, None)`` for the unit, else None, by replaying pipemodel in one pass. ``guard_on`` is
    the request's rows whose guard is on for every lane, which the walk read too."""
    n = res.get("n") or 0
    gon = frozenset(guard_on)
    best: List[Optional[Tuple[int, int]]] = [None] * 6     # (release or -1, row)
    pre: List[Optional[Tuple[int, int]]] = [None] * 6
    unit_last: dict = {}                                   # unit -> (free, row)
    out: List[Optional[Tuple[int, Optional[int]]]] = [None] * n
    for i in range(n):
        t = cell(res, "t", i)
        b = cell(res, "bind", i)
        if b == 2 and t is not None and t >= 0:
            mask = cell(res, "wait", i, 0) or 0
            # the indices a DEPBAR drains wait like wait-mask bits, as the walk reads them; what
            # else it waits for is untimed, and the walk flags that row
            for k in depbar_drains(depbar_form(sass[i] if i < len(sass) else None), guard_on=i in gon):
                mask |= 1 << k
            cands = []
            for k in range(6):
                if (mask >> k) & 1:
                    cands += [(c, k) for c in (best[k], pre[k]) if c is not None]
            exact = [c for c in cands if c[0][0] == t]
            pick = max(exact or cands, default=None)
            out[i] = (pick[0][1], pick[1]) if pick else None
        elif b == 3 and t is not None and t >= 0:
            us = [x for x in (cell(res, "u", i), cell(res, "u2", i)) if isinstance(x, int) and x >= 0]
            cands = [unit_last[x] for x in us if x in unit_last]
            exact = [c for c in cands if c[0] == t]
            pick = max(exact or cands, default=None)
            out[i] = (pick[1], None) if pick else None
        if t is None or t < 0:
            continue
        for bar, off in ((cell(res, "wb", i), cell(res, "bw", i)), (cell(res, "rb", i), cell(res, "br", i))):
            if isinstance(bar, int) and 0 <= bar < 6:
                rel = t + off if isinstance(off, int) and off >= 0 else -1
                pre[bar] = best[bar]
                if best[bar] is None or (rel, i) >= best[bar]:
                    best[bar] = (rel, i)
        busy = cell(res, "busy", i, 0) or 0
        if busy > 0:
            for x in (cell(res, "u", i), cell(res, "u2", i)):
                if isinstance(x, int) and x >= 0:
                    unit_last[x] = (t + busy, i)
    return out


def _prev_issued(res: dict, i: int) -> Optional[int]:
    for j in range(i - 1, -1, -1):
        t = cell(res, "t", j)
        if t is not None and t >= 0:
            return j
    return None


def why_of(res: dict, i: int, sass=None, held=None) -> Tuple[str, Optional[int]]:
    """``(word, setter row)`` of row i's issue cycle."""
    b = cell(res, "bind", i)
    word = BIND.get(b, f"bind{b}")
    if b in (2, 3):
        if held is None:
            texts = sass if isinstance(sass, list) else \
                [None] * i + [sass] + [None] * max(0, (res.get("n") or 0) - i - 1)
            held = setters(res, texts)
        h = held[i] if i < len(held) else None
        if b == 2:
            return (f"sb{h[1]}", h[0]) if h else ("sb", None)
        return word, h[0] if h else None
    if b == 4:
        tip = cell(res, "btip", i, None)
        second = tip.get("blocked_by_second") if isinstance(tip, dict) else None
        if isinstance(second, list) and second:
            h = second[0].get("row") if isinstance(second[0], dict) else None
            if isinstance(h, int) and h >= 0:
                return word, h
        h = cell(res, "bhold", i)
        # no collector queue: the gap is the previous row's own reads
        return word, h if isinstance(h, int) and h >= 0 else _prev_issued(res, i)
    if b in (1, 5):
        return word, _prev_issued(res, i)
    return word, None
