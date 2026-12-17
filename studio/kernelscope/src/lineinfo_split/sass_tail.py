"""The dead rows every kernel ends with: the Python twin of ``find`` in ``webui/sasstail.js``.

ptxas closes every function with a self-branch trap and NOP alignment padding that nothing
reaches; the web UI hides them by default (docs/SASS_VIEWER.md §2.10). ``find`` copies sasstail.js
line for line with JavaScript's reading (jsvalue.py), so provenance omits the same rows
(tests/test_sass_tail.py compares under node). Where the JavaScript would throw on a malformed
flow, ``find`` refuses, hiding nothing. Pure stdlib, no I/O.
"""
from __future__ import annotations

import re
from typing import Optional

from .jsvalue import (UNDEF, _WS, _at, _ge, _get, _js_str, _lt, _nullish, _or,
                      _trim, _truthy)

__all__ = ["find", "reads"]

#: /^NOP$/: a predicated or modified NOP is not padding
_NOP = "NOP"
#: the self-branch trap; modifiers allowed, not a predicate (a guarded branch falls through)
_TRAP = re.compile(r"BRA(?:\.[A-Z0-9_]+)*" + _WS + r"+`\(([^)]+)\)")
#: the row above the padding must be one of these, or the padding is reachable (\b is ASCII in JS)
_NOFALL = re.compile(r"(?:EXIT|RET|RETURN|BRA|BRX|BRXU|JMP|JMX|JMXU|TRAP|KILL"
                     r"|BPT|RTT)\b", re.ASCII)
_TARGET = re.compile(r"`\(([^)]+)\)")
_SEMI = re.compile(";" + _WS + r"*\Z")


class _Throws(Exception):
    """Where sasstail.js would throw on a malformed flow."""


def _text(r) -> str:
    sass = _get(r, "sass") if _truthy(r) else UNDEF
    s = _js_str(sass if not _nullish(sass) else "")
    return _trim(_SEMI.sub("", s, count=1))


def _is_label(r) -> bool:
    return _truthy(r) and not _nullish(_get(r, "label"))


def _label(r) -> str:
    return _js_str(_get(r, "label"))


def reads(rows) -> list:
    """What ``find`` reads of each row (label name or instruction text): equal reads, equal answers."""
    return [("label", _label(r)) if _is_label(r) else ("insn", _text(r))
            for r in rows]


def _nothing_branches_in(rows: list, arr: int) -> bool:
    """No row outside the region names a label inside it (branch targets always carry labels)."""
    inside = {_label(rows[k]) for k in range(arr, len(rows)) if _is_label(rows[k])}
    if not inside:
        return True
    for k in range(arr):
        for m in _TARGET.finditer(_text(rows[k])):
            if m.group(1) in inside:
                return False
    return True


def _flow_says_dead(flow, idx: int) -> bool:
    """No edge enters the hidden region and no block straddles the cut (flow-idx space)."""
    blocks = _get(flow, "blocks") if _truthy(flow) else flow
    if not isinstance(blocks, list) or not blocks:
        return True                                        # no proof asked
    for b in blocks:
        if _nullish(b):
            raise _Throws("a block is null")
        if _lt(_get(b, "first"), idx) and _ge(_get(b, "last"), idx):
            return False                                   # straddles the cut

    def inside(id_) -> bool:
        b = _at(blocks, id_)
        return _truthy(b) and _ge(_get(b, "first"), idx)

    edges = _or(_get(flow, "edges"), [])
    if not isinstance(edges, (list, str)):
        raise _Throws("edges is not iterable")
    for e in edges:
        if _nullish(e):
            raise _Throws("an edge is null")
        u, v = _at(e, 0), _at(e, 1)
        if inside(v) and not inside(u):
            return False                                   # something jumps in
    return True


def find(rows, flow=None) -> Optional[dict]:
    """The trailing trap and NOP pad of a split_insns-shaped listing, or None -> ``{arr, idx,
    insns}``: the first hidden row's array position, the first hidden instruction's flow idx, and
    the hidden instruction count. With ``flow``, the region must also be proved dead on the CFG."""
    if not isinstance(rows, list) or len(rows) < 2:
        return None
    i = len(rows) - 1

    # 1. the label that closes the function
    while i >= 0 and _is_label(rows[i]):
        i -= 1

    # 2. the NOP pad
    nops = 0
    while i >= 0 and not _is_label(rows[i]) and _text(rows[i]) == _NOP:
        nops += 1
        i -= 1

    # 3. the trap and the label above it; a label-less stream keeps a bare trap only before a pad
    trap = bare = False
    if i >= 1 and not _is_label(rows[i]):
        m = _TRAP.fullmatch(_text(rows[i]))
        if m and _is_label(rows[i - 1]) and _label(rows[i - 1]) == m.group(1):
            trap = True
            i -= 2
        elif m and nops > 0 and not _is_label(rows[i - 1]):
            trap = bare = True
            i -= 1
    if not trap and nops == 0:
        return None

    # 4. the last kept row must be an unguarded non-falling transfer, and something must stay
    if i < 0 or _is_label(rows[i]):
        return None
    last = _text(rows[i])
    if last[:1] == "@" or not _NOFALL.match(last):
        return None

    arr = i + 1
    insns = sum(1 for k in range(arr, len(rows)) if not _is_label(rows[k]))
    if not insns:
        return None
    idx = sum(1 for k in range(arr) if not _is_label(rows[k]))

    # 5. prove the region dead: a user's `while (1);` has the same shape
    blocks = _get(flow, "blocks") if _truthy(flow) else UNDEF
    cfg = isinstance(blocks, list) and len(blocks) > 0
    try:
        if cfg and not _flow_says_dead(flow, idx):
            return None
    except _Throws:
        return None
    # a bare trap has no label row for the textual proof: the CFG is the only evidence
    if not cfg and bare:
        return None
    if not _nothing_branches_in(rows, arr):
        return None
    return {"arr": arr, "idx": idx, "insns": insns}
