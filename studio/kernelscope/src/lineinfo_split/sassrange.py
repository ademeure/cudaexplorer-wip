"""The SASS footer's range readout. The serve owns it: the page sums ``row_facts`` (asked once per
listing through ``/api/sass_pane``) and the agent's ``sass_range`` sums ``range_stats``.

With one row selected and another hovered, the footer sums the rows between them: instructions,
the stall field (a floor, not a time), scoreboard waits classed by their arming rows (global load
or other), DEPBAR rows and, with the pipeline model's bank column, bank-conflict cycles.
``row_facts`` is each row's share of those sums, and ``range_stats`` adds them up over a range.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from . import sass_tail
from .pipecells import bank_cycles as _bank_cell

_OP = re.compile(r"^\s*(?:@\S+\s+)?([A-Z][A-Z0-9_]*)")
_MEM = re.compile(r"^U?(LD|ST|ATOM|RED)(?!UX)([A-Z]*)$")
_HEX32 = re.compile(r"^(?:0x)?[0-9a-f]{32}$", re.I)
_PRED = re.compile(r"^@!?U?P\w+\s+")


def op_root(sass) -> str:
    m = _OP.match("" if sass is None else str(sass))
    return m.group(1) if m else ""


def global_load_root(root) -> bool:
    """ktime/classes.py root_class, reduced to: is this producer a global load?"""
    root = str(root or "")
    if not root:
        return False
    if root.startswith("UTMA") or root.startswith("UBLK"):
        return "STG" not in root
    m = _MEM.match(root)
    if not m or m.group(1) != "LD":
        return False
    rest = m.group(2)
    if rest.startswith("TM"):
        return False
    return rest == "" or rest[0] == "G"


def opcode_counts(sasses) -> dict:
    """``{mnemonic: rows}`` (first word with modifiers, guard dropped), most first then by name:
    the one counter behind sass_range, the textedit dump and sass_provenance ``opcodes``, so all
    three agree. Agent-side only (no sassrange.js twin)."""
    got: dict = {}
    for sass in sasses:
        words = _PRED.sub("", str(sass or "").strip()).split()
        op = words[0].rstrip(";") if words else "?"
        got[op] = got.get(op, 0) + 1
    return dict(sorted(got.items(), key=lambda kv: (-kv[1], kv[0])))


def census(rows, flow=None) -> Optional[dict]:
    """A function's ``{"insns": n, "opcodes": opcode_counts}`` over every listed row, as
    ``sass_range {opcodes: true}`` counts them with ``rows`` absent: the trailing trap and NOP pad
    the pane hides are left out (sass_tail.find), and the window runs from the first row with a
    flow idx to the last, labels not counted. None when the listing lists no instruction."""
    if not isinstance(rows, list):
        return None
    cut = sass_tail.find(rows, flow)
    if cut is not None:
        rows = rows[:cut["arr"]]
    listed = [i for i, r in enumerate(rows)
              if isinstance(r, dict) and r.get("label") is None
              and isinstance(r.get("idx"), int) and not isinstance(r.get("idx"), bool)]
    if not listed:
        return None
    ops = opcode_counts(r.get("sass") for r in rows[listed[0]:listed[-1] + 1]
                        if isinstance(r, dict) and r.get("label") is None)
    return {"insns": sum(ops.values()), "opcodes": ops}


def control_of(ins: Optional[dict], flow: Optional[dict]) -> Optional[list]:
    """[stall, yield, wb, rb, wait] of a row: the flow's, else its encoding's."""
    if ins is None:
        return None
    ctrl = flow.get("ctrl") if isinstance(flow, dict) else None
    i = ins.get("idx")
    c = ctrl[i] if (isinstance(ctrl, list) and isinstance(i, int) and not isinstance(i, bool)
                    and 0 <= i < len(ctrl)) else None
    if isinstance(c, list) and len(c) >= 5:
        return c
    ic = str(ins.get("ic") or "")
    if not _HEX32.match(ic):
        return None
    w = int(ic[2:] if ic.lower().startswith("0x") else ic, 16)
    return [(w >> 105) & 15, 1 - ((w >> 109) & 1), (w >> 110) & 7, (w >> 113) & 7, (w >> 116) & 63]


def deps_of(insns: Sequence, flow: Optional[dict]) -> Dict[int, List[Tuple[Optional[int], int]]]:
    """consumer array index -> [(producer array index or None, scoreboard)], from the flow's
    sb_deps, else a program-order scan."""
    by: Dict[int, List[Tuple[Optional[int], int]]] = {}

    def add(c, p, k):
        by.setdefault(c, []).append((p, k))

    sbd = flow.get("sb_deps") if isinstance(flow, dict) else None
    if isinstance(sbd, list):
        at = {}
        for i, ins in enumerate(insns):
            if ins and ins.get("label") is None and isinstance(ins.get("idx"), int):
                at[ins["idx"]] = i
        for d in sbd:
            if not isinstance(d, list):
                continue
            p, c = at.get(d[0]), at.get(d[1])
            if c is not None:
                add(c, p, d[2])
    else:
        open_: List[List[int]] = [[] for _ in range(6)]
        for i, ins in enumerate(insns):
            if not ins or ins.get("label") is not None:
                continue
            c = control_of(ins, flow)
            if not c:
                continue
            for k in range(6):
                if (c[4] >> k) & 1 and open_[k]:
                    for p in open_[k]:
                        add(i, p, k)
                    open_[k] = []
            for bar in (c[2], c[3]):
                if 0 <= bar < 6:
                    open_[bar].append(i)
    return by


def _r2(v: float) -> float:
    import math
    out = math.floor(v * 100 + 0.5) / 100          # half up, as the page rounds its own sums
    return int(out) if out == int(out) else out


def row_facts(insns: Sequence, flow: Optional[dict]) -> List[Optional[list]]:
    """Per row of the listing, its share of the readout's sums: None for a label (or a missing
    row), else ``[stall, depbar, global, other, orphan]``: the control word's stall field (None:
    the row has no control word), 1 for a DEPBAR row, and its wait-mask bits on a scoreboard a
    global load armed, on any other (those no earlier row armed included), and on one no earlier
    row armed."""
    insns = list(insns or [])
    deps = deps_of(insns, flow)
    roots = [op_root((ins or {}).get("sass")) for ins in insns]   # each row's text read once, not once a dependency
    loads = [global_load_root(r) for r in roots]
    out: List[Optional[list]] = []
    for i, ins in enumerate(insns):
        if ins is None or ins.get("label") is not None:
            out.append(None)
            continue
        f = [None, 1 if roots[i] == "DEPBAR" else 0, 0, 0, 0]
        c = control_of(ins, flow)
        if c:
            f[0] = c[0]
            for k in range(6):
                if not (c[4] >> k) & 1:
                    continue
                frm = [d for d in deps.get(i, []) if d[1] == k and d[0] is not None]
                if not frm:
                    f[4] += 1
                    f[3] += 1
                elif any(loads[d[0]] for d in frm):
                    f[2] += 1
                else:
                    f[3] += 1
        out.append(f)
    return out


def range_stats(insns: Sequence, flow: Optional[dict], a: int, b: int,
                pipe: Optional[dict] = None) -> dict:
    """The readout over array indexes a..b (either order, inclusive): ``row_facts`` summed, and with
    ``pipe`` (a ``sass_pipe@1`` reply) its bank-conflict cycles, an unknown row counted apart and
    never summed as 0."""
    insns = list(insns or [])
    lo, hi = max(0, min(a, b)), min(len(insns) - 1, max(a, b))
    st = {"lo": lo, "hi": hi, "insns": 0, "labels": 0, "stall": 0, "noCtrl": 0,
          "lastStall": None, "waits": {"global": 0, "other": 0, "orphan": 0},
          "depbar": 0, "bank": None}
    facts = row_facts(insns, flow)
    # a reply with ``bank`` null has no bank column: every row's cycles are unknown, never 0
    P = pipe if (isinstance(pipe, dict) and pipe.get("schema") == "kernelscope/sass_pipe@1"
                 and isinstance(pipe.get("conf"), list)
                 and (isinstance(pipe.get("be"), list) or ("bank" in pipe and pipe["bank"] is None))) else None
    if P:
        st["bank"] = {"stall": 0, "rows": 0, "unknown": 0}
        if P.get("bank", 0) is None:
            st["bank"]["absent"] = P.get("bank_absent") or "no bank data for this listing"
    for i in range(lo, hi + 1):
        ins, f = insns[i], facts[i]
        if ins is None:
            continue
        if f is None:
            st["labels"] += 1
            continue
        st["insns"] += 1
        st["depbar"] += f[1]
        idx = ins.get("idx")
        if P and isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < P.get("n", 0):
            s = _bank_cell(P, idx)
            if s is None:
                st["bank"]["unknown"] += 1
            else:
                st["bank"]["stall"] += s
                if s:
                    st["bank"]["rows"] += 1
        if f[0] is None:
            st["noCtrl"] += 1
            st["lastStall"] = None
            continue
        st["stall"] += f[0]
        st["lastStall"] = f[0]
        for key, n in zip(("global", "other", "orphan"), f[2:]):
            st["waits"][key] += n
    if st["bank"]:
        st["bank"]["stall"] = _r2(st["bank"]["stall"])
    return st
