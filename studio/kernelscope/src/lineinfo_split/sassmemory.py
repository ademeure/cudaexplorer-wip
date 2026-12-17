"""The SASS pane's "B in flight" column. The serve owns it: the page asks it once per listing
through ``/api/sass_pane``, and the agent's ``sass_textedit`` dump reads ``faces_by_idx``.

After-instruction LDG payload accounting along the listing: each load counts once and completes
on its write scoreboard (a read-barrier wait only frees address operands). Two passes run in the
same walk.

The exact pass gives up (None) where the rows above may not be what ran before: at the first row
of a block that does not continue the block before it (bankmodel.join_rows, the bank model's own
rule: a branch target, a loop header, a call's return, a local subroutine's entry), for every
scoreboard an LDG of the listing completes on (all six after a call, whose callee's loads the
listing does not show), and after a guarded load, since its lanes are not known. A wait on the
scoreboard, or a DEPBAR draining it, makes it known again. An unresolved indirect branch leaves
the flow's edges incomplete, so no row is exact. A non-zero DEPBAR over a pending scoreboard or a
load with no completion scoreboard makes every later row inexact.

The estimate pass assumes the whole warp takes every branch the same way and every lane loads.
Per scoreboard it keeps the queue of per-thread sizes of the loads on it, in issue order: a wait
clears the queue, ``DEPBAR.LE SBn, k`` keeps its newest k entries (loads on one scoreboard
complete in issue order), a guarded LDG pushes like any other, and an LDG with no completion
scoreboard is not counted. At a join each scoreboard takes the fullest queue among the end states
of the predecessor blocks above the row (forward edges of any kind, call edges included). The
flow's ``calls`` name every call row and its callee's block, so a callee's first row also merges
the states at the calls above that name it. With neither, the entry of a region the entry block
(row 0's) cannot reach by any edge, which no call names, takes the fullest merge of the states at
every call above it. Otherwise the state of the row above carries on; with no join rows known (an
unresolved indirect branch) the listing order simply continues. A flow with no ``calls`` (an
older serve) takes the call rows from its "call" edges. Only a missing control word leaves
nothing to go on: from there on a row is unknown, the column's bare ``?``.

``analyze(insns, flow)`` walks the pane's rows (labels answer None) with the flow's ``ctrl`` in
non-label order and its ``blocks`` and ``edges``; a row's answer is ``{"bytes" (per warp), "perThread", "scoreboards" (per sb 0..5), "estimate"}``:
the exact count when known (``estimate`` False), else the estimate (True), else unknown (``bytes``
None). ``face`` is the cell's text.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

from .bankmodel import join_rows

# Spaces and tabs only, ASCII digits and ASCII case folding (re.ASCII: "ſ" is not "S"), and \Z
# rather than $ (which matches before a trailing newline), so odd text reads as no load. A
# DEPBAR count is a whole ASCII hex or decimal token, ending the operand.
_LOAD = re.compile(r"^(?:@[^ \t]+[ \t]+)?(LDG(?:\.[A-Z0-9_]+)*)(?:[ \t]|\Z)", re.ASCII)
_DEPBAR = re.compile(r"^(?:@[^ \t]+[ \t]+)?DEPBAR(?:\.LE)?[ \t]+SB([0-5]),[ \t]*(0x[0-9a-f]+|[0-9]+)"
                     r"(?=[ \t,;{}]|\Z)", re.I | re.ASCII)
_HEX32 = re.compile(r"(?:0x)?[0-9a-f]{32}", re.I)    # fullmatch: no trailing newline


def load_bytes(sass) -> int:
    """Bytes per thread one LDG row loads (0: not an LDG)."""
    m = _LOAD.match(sass) if isinstance(sass, str) else None
    if not m:
        return 0
    mods = m.group(1).split(".")[1:]
    if "U8" in mods or "S8" in mods:
        return 1
    if "U16" in mods or "S16" in mods:
        return 2
    for bits in (256, 128, 64, 32):
        if str(bits) in mods:
            return bits // 8
    return 4


def control(ins: dict, fallback) -> Optional[list]:
    """The row's control word: the flow's, else decoded from its encoding (an entry that is not a
    non-empty list, such as [] or {}, is a missing one)."""
    if isinstance(fallback, (list, tuple)) and fallback:
        return fallback
    ic = (ins or {}).get("ic")
    ic = ic if isinstance(ic, str) else ""            # only a string encoding
    if not _HEX32.fullmatch(ic):
        return None
    w = int(ic[2:] if ic.lower().startswith("0x") else ic, 16)
    return [(w >> 105) & 15, 1 - ((w >> 109) & 1), (w >> 110) & 7, (w >> 113) & 7,
            (w >> 116) & 63, (w >> 122) & 15]


def _is_int(x) -> bool:
    """An integer as JSON carries it (2.0 counts, as JavaScript's Number.isInteger reads it), never a bool."""
    return (isinstance(x, int) and not isinstance(x, bool)) or (isinstance(x, float) and x.is_integer())


def _write_sb(c) -> Optional[int]:
    """A row's completion (write) scoreboard, None for none: 7, or anything that is not an
    integer 0-5 (a malformed control word never raises)."""
    v = c[2] if isinstance(c, (list, tuple)) and len(c) > 2 else None
    return int(v) if _is_int(v) and 0 <= v <= 5 else None


def _wait_mask(c) -> int:
    """A row's wait mask, 0 when it is not an integer."""
    v = c[4] if isinstance(c, (list, tuple)) and len(c) > 4 else None
    return int(v) if _is_int(v) else 0


def _dep_value(text: str) -> int:
    return int(text, 16) if text.lower().startswith("0x") else int(text)


def _joins(flow, n: int) -> Optional[List[bool]]:
    """Per row, whether the rows above it may not be what ran before it (None: the flow does
    not say, as when an unresolved indirect branch leaves its edges incomplete). Row 0 is the
    function's entry, where nothing is in flight, unless an edge enters its block."""
    blocks = flow.get("blocks") if isinstance(flow, dict) else None
    edges = flow.get("edges") if isinstance(flow, dict) else None
    flags = flow.get("flags") if isinstance(flow, dict) else None
    flags = flags if isinstance(flags, dict) else {}
    # the serve sends the unresolved branches' addresses: a non-empty list (or True) sets it
    ind = flags.get("indirect_branch_unresolved")
    if not isinstance(blocks, list) or not blocks or not isinstance(edges, list) \
            or ind is True or (isinstance(ind, list) and len(ind) > 0):
        return None
    try:
        out = join_rows(n, blocks, edges)
    except (ValueError, TypeError, AttributeError):
        return None
    if n:
        b0 = next((k for k, b in enumerate(blocks) if b.get("first") == 0), None)
        out[0] = b0 is None or any(e[1] == b0 for e in edges)
    return out


def _flow_calls(flow) -> Optional[list]:
    """The flow's ``calls``: (row, callee block or None) for every row its CFG reads as a call.
    None when the flow has no such field (an older serve), so the caller falls back to the call
    edges; malformed entries are left out."""
    v = flow.get("calls") if isinstance(flow, dict) else None
    if not isinstance(v, list):
        return None
    return [(int(c[0]), None if c[1] is None else int(c[1])) for c in v
            if isinstance(c, (list, tuple)) and len(c) == 2 and _is_int(c[0])
            and (c[1] is None or _is_int(c[1]))]


def _join_state(insns: Sequence[dict], flow, ctrl, calls) -> List[Optional[int]]:
    """What the scoreboards hold at a join: unknown for each one an LDG of the listing completes on,
    and nothing for the rest, since only an LDG puts bytes on a scoreboard here. Every one is
    unknown when the function makes a call (the callee's loads are not counted), read from the
    flow's ``calls`` or, from an older serve, its "call" edges, or when an LDG's control word is
    missing."""
    edges = flow.get("edges") if isinstance(flow, dict) else None
    if calls is not None:
        if calls:
            return [None] * 6
    elif any(isinstance(e, (list, tuple)) and len(e) == 3 and e[2] == "call" for e in edges or ()):
        return [None] * 6
    out: List[Optional[int]] = [0] * 6
    k = 0
    for ins in insns:
        if ins.get("label") is not None:
            continue
        c = control(ins, ctrl[k] if k < len(ctrl) else None)
        k += 1
        if load_bytes(ins.get("sass")):
            if not c or _write_sb(c) is None:
                return [None] * 6
            out[_write_sb(c)] = None
    return out


#: the newest loads a scoreboard's estimate keeps one by one (a DEPBAR threshold is at most 63)
_KEEP = 63


class _Sb:
    """The estimate's state of one scoreboard: the per-thread sizes of its newest ``_KEEP`` loads
    in issue order, how many older ones it folded away, and the bytes of all of them, so a listing
    with no waits stays linear."""
    __slots__ = ("q", "older", "sum")

    def __init__(self, q=None, older=0, total=0):
        self.q = q if q is not None else []
        self.older = older
        self.sum = total

    def copy(self) -> "_Sb":
        return _Sb(list(self.q), self.older, self.sum)

    def push(self, nb: int) -> None:
        self.q.append(nb)
        self.sum += nb
        if len(self.q) > _KEEP:
            self.q.pop(0)                     # its bytes stay in the sum
            self.older += 1

    def keep_newest(self, k: int) -> "_Sb":
        """DEPBAR.LE SBn, k: the newest k loads stay (loads on one scoreboard complete in issue
        order). A threshold above 63 cannot be encoded, so hand-edited text with one changes
        nothing."""
        if k > _KEEP or k >= self.older + len(self.q):
            return self                       # unencodable, or the queue holds every load k counts
        q = self.q[len(self.q) - k:]
        return _Sb(q, 0, sum(q))


def _copy_state(st):
    return [s.copy() for s in st]


def _fullest(states):
    """Per scoreboard, the fullest of the states (the first such on a tie)."""
    out = []
    for sb in range(6):
        best = states[0][sb]
        for st in states[1:]:
            if st[sb].sum > best.sum:
                best = st[sb]
        out.append(best.copy())
    return out


def _join_estimate(k: int, preds, ends: dict, blocks, above, calls, region_entry: bool,
                   callers):
    """The estimate's state at join row k: the fullest merge of the end states of the predecessor
    blocks above k. At a call target (``callers``: the call rows that name its block, and every
    call with no label target) the states at those calls above join that merge. With neither, the entry of a region the entry block
    (row 0's) cannot reach that no call names takes the fullest merge of the states at every call
    above it (``calls``). Otherwise the state of the row above carries on, as it does inside a
    subroutine."""
    got = [ends[b] for b in preds if blocks[b]["last"] < k and b in ends]
    if callers is not None:
        got += [calls[r] for r in callers if r in calls]
        return _fullest(got) if got else above
    if got:
        return _fullest(got)
    if region_entry and calls:
        return _fullest(list(calls.values()))
    return above


def _region_entries(blocks, edges) -> set:
    """The first rows of the regions' entries: in order of their first row, an unreached block
    that no earlier unreached block reaches. Each walk adds what it reaches to ``seen``, so every
    block is walked once."""
    nxt: dict = {}
    for e in edges:
        nxt.setdefault(e[0], []).append(e[1])
    seen: set = set()
    entries: set = set()

    def walk(b0: int) -> None:
        todo = [b0]
        seen.add(b0)
        while todo:
            for b in nxt.get(todo.pop(), ()):
                if b not in seen:
                    seen.add(b)
                    todo.append(b)
    b0 = next((k for k, b in enumerate(blocks) if b.get("first") == 0), None)
    if b0 is not None:
        walk(b0)                              # the entry block's reach
    for bid in sorted(range(len(blocks)), key=lambda x: blocks[x]["first"]):
        if bid not in seen:
            entries.add(blocks[bid]["first"])
            walk(bid)
    return entries


def _passes(insns: Sequence[dict], flow) -> list:
    """Per row, the exact pass's and the estimate pass's per-scoreboard bytes per thread (None:
    that pass does not know; a label row is None)."""
    ctrl = flow.get("ctrl") if isinstance(flow, dict) else None
    ctrl = ctrl if isinstance(ctrl, list) else []
    rw = flow.get("rw") if isinstance(flow, dict) else None
    # the flow's rows: the listing may stop short of them (the hidden dead tail, sass_tail.find)
    n = max(sum(1 for ins in insns if ins.get("label") is None), len(ctrl),
            len(rw) if isinstance(rw, list) else 0)
    joins = _joins(flow, n)
    fcalls = _flow_calls(flow)
    at_join = _join_state(insns, flow, ctrl, fcalls)
    # _joins validated blocks and edges when it answered: the predecessors of each block's first
    # row, and the blocks that end at each row
    blocks = flow["blocks"] if joins is not None else []
    preds_at: dict = {}
    ends_at: dict = {}
    for e in flow["edges"] if joins is not None else ():
        preds_at.setdefault(blocks[e[1]]["first"], []).append(e[0])
    # region entries, the call rows and, per callee's first row, the calls that name it. The
    # flow's calls list every row its CFG reads as a call; an older serve's flow has only the
    # "call" edges, which miss a call whose continuation edge the CFG relabels "back"
    entry_at = _region_entries(blocks, flow["edges"]) if joins is not None else set()
    callers_at: dict = {}
    if joins is None:
        call_rows: set = set()
    elif fcalls is None:
        call_rows = {blocks[e[0]]["last"] for e in flow["edges"] if e[2] == "call"}
    else:
        call_rows = {r for r, _b in fcalls}
        named = {r: blocks[b]["first"] for r, b in fcalls if b is not None and 0 <= b < len(blocks)}
        # a callee's callers: the calls that name it, and every call with no label target (an
        # absolute or register call may reach any subroutine), in the flow's order
        for at in set(named.values()):
            callers_at[at] = [r for r, _b in fcalls if named.get(r, at) == at]
            joins[at] = True                  # a callee's entry: never exact with a caller
    for bid, b in enumerate(blocks):
        ends_at.setdefault(b["last"], []).append(bid)
    ends: dict = {}
    calls: dict = {}                          # call row -> the state at it
    pending: List[Optional[int]] = [0] * 6
    est = [_Sb() for _ in range(6)]
    out: list = []
    idx = 0
    unknown = joins is None
    lost = False
    for ins in insns:
        if ins.get("label") is not None:
            out.append(None)
            continue
        k = idx
        idx += 1
        if joins is not None and joins[k]:
            pending = list(at_join)
            est = _join_estimate(k, preds_at.get(k, []), ends, blocks, est, calls,
                                 k in entry_at, callers_at.get(k))
        c = control(ins, ctrl[k] if k < len(ctrl) else None)
        sass = ins.get("sass")
        sass = sass if isinstance(sass, str) else ""
        if not c:
            unknown = lost = True             # a missing wait/set cannot be reconstructed
        else:
            wait, wsb = _wait_mask(c), _write_sb(c)
            for sb in range(6):
                if wait & (1 << sb):
                    pending[sb] = 0
                    est[sb] = _Sb()
            dep = _DEPBAR.match(sass)
            if dep:
                d, keep = int(dep.group(1)), _dep_value(dep.group(2))
                if keep == 0:
                    pending[d] = 0
                elif pending[d]:
                    unknown = True
                est[d] = _Sb() if keep == 0 else est[d].keep_newest(keep)
            nb = load_bytes(sass)
            if nb:
                if wsb is None:
                    unknown = True
                else:
                    est[wsb].push(nb)             # every lane is assumed active, guarded or not
                    if sass.startswith("@"):
                        pending[wsb] = None       # a guarded load: its lanes are not known
                    elif pending[wsb] is not None:
                        pending[wsb] += nb
        if not lost:
            for bid in ends_at.get(k, ()):
                ends[bid] = _copy_state(est)
            if k in call_rows:
                calls[k] = _copy_state(est)
        exact = list(pending) if not unknown and None not in pending else None
        out.append((exact, None if lost else [s.sum for s in est]))
    return out


def _answer(sbs: Optional[list], estimate: bool) -> dict:
    per = sum(sbs) if sbs is not None else None
    return {"bytes": None if per is None else per * 32, "perThread": per,
            "scoreboards": list(sbs) if sbs is not None else [None] * 6, "estimate": estimate}


def analyze(insns: Sequence[dict], flow) -> List[Optional[dict]]:
    out: List[Optional[dict]] = []
    for r in _passes(insns, flow):
        if r is None:
            out.append(None)
        elif r[0] is not None:
            out.append(_answer(r[0], False))
        else:
            out.append(_answer(r[1], r[1] is not None))
    return out


def face(row: Optional[dict], zero: str = "") -> str:
    """The cell's text: "512" exact, "512?" an estimate, ``zero`` for no bytes (the pane's empty
    cell; "0" for an agent's TSV, "0?" when estimated), "?" unknown, "" for a label row."""
    if not row:
        return ""
    if row["bytes"] is None:
        return "?"
    mark = "?" if row["estimate"] else ""
    if row["bytes"] == 0:
        return zero + mark if zero else ""
    return f"{row['bytes']}{mark}"


def by_idx(insns: Sequence[dict], flow, n: int) -> List[Optional[int]]:
    """Exact bytes in flight per warp after each flow idx (None: not exactly known, so an
    estimate or unknown)."""
    res = analyze(insns, flow)
    out: List[Optional[int]] = [None] * n
    for ins, r in zip(insns, res):
        i = ins.get("idx")
        if r is not None and not r["estimate"] and isinstance(i, int) \
                and not isinstance(i, bool) and 0 <= i < n:
            out[i] = r["bytes"]
    return out


def faces_by_idx(insns: Sequence[dict], flow, n: int, zero: str = "0",
                 hidden: str = "-") -> List[str]:
    """The column's text after each flow idx, as ``face`` gives it; an agent's TSV keeps "0" for no
    bytes, where the pane draws an empty cell. An idx with no row in ``insns`` (the hidden dead
    tail, the trap branch and NOP pad that sass_tail.find cuts, which the pane does not show)
    reads ``hidden``."""
    res = analyze(insns, flow)
    out = [hidden] * n
    for ins, r in zip(insns, res):
        i = ins.get("idx")
        if r is not None and isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n:
            out[i] = face(r, zero)
    return out
