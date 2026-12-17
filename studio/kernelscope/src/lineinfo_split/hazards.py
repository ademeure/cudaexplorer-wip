"""Scoreboard wait coverage: how a consumer is protected against a producer (the surviving part of
the old patch hazard analysis, used by ktime/attribute.py over sassflow facts)."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .sassflow import Cfg


def _wait_index_between(sb: Sequence[Sequence[int]], p: int, c: int,
                        b: int) -> Optional[int]:
    """Idx of a wait retiring producer p's barrier b at or before c in program order, else None."""
    for pp, w, kk in sb:
        if pp == p and kk == b and w <= c:
            return w
    return None


def _wait_covering(sb: Sequence[Sequence[int]],
                   ctrl: Sequence[Optional[List[int]]], cfg: Cfg,
                   p: int, c: int, b: int
                   ) -> Tuple[Optional[str], Optional[int]]:
    """How consumer ``c`` is protected against producer ``p``'s barrier ``b``: ``("exact", w)``
    when its own wait mask holds b or a retiring wait sits between them in one straight-line
    block; ``("program-order", w)`` when a retiring wait precedes c only in program order
    (evidence, not proof); ``(None, None)`` when none does."""
    cw = ctrl[c] if 0 <= c < len(ctrl) else None
    if cw is not None and (cw[4] >> b) & 1:
        return "exact", c
    w = _wait_index_between(sb, p, c, b)
    if w is None:
        return None, None
    if p < c and cfg.block_of[p] == cfg.block_of[c]:
        return "exact", w                # w lies in (p, c] of the same block
    return "program-order", w
