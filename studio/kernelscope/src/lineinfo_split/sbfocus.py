"""The SASS pane's scoreboard focus. The serve owns it: the page asks it per click through
``/api/sass_pane`` (webui/sbfocus.js marks the answer), and the agent's ``sass_deps`` reads it too.

``wait_focus(flow, at, sbs, q)``: the rows a wait retires, walking the CFG back from it (setters
reaching it with no other wait between, back edges included) plus rows covered indirectly through
an in-order queue (``q``, ``queues_of`` over the scheduler of record's tokens, serve/sbqueue_ops.py).
``set_focus(flow, at, sbs)``: the waits retiring what a row set, forward on every path. What the
graph cannot say goes in ``notes`` ("nocfg", "incomplete", "call", "noctrl").
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence

_GUARD = re.compile(r"^\s*@!?U?P\w+\s+")


def form_of(sass) -> str:
    """A row's form: the mnemonic with its modifiers, the guard dropped."""
    s = _GUARD.sub("", str(sass or ""), count=1).strip()
    word = s.split()[0] if s.split() else ""
    return word[:-1] if word.endswith(";") else word


def guarded_of(sass) -> bool:
    return bool(re.match(r"^\s*@", str(sass or "")))


def _ctrl(flow: dict, i: int):
    c = flow.get("ctrl") if isinstance(flow, dict) else None
    return (c[i] if isinstance(c, list) and 0 <= i < len(c) else None) or None


def _ix(arr, i):
    """``arr[i]``, None for a missing cell."""
    return arr[i] if isinstance(arr, list) and 0 <= i < len(arr) else None


def _waits(c, k: int) -> bool:
    return ((c[4] >> k) & 1) == 1


class _Cfg:
    def __init__(self, flow: dict):
        n = len(flow.get("ctrl") or [])
        by_id = {}
        self.block_of: List[Optional[dict]] = [None] * n
        for b in flow["blocks"]:
            by_id[b["id"]] = b
            for i in range(b["first"], min(b["last"], n - 1) + 1):
                self.block_of[i] = b
        self.in_e: Dict[int, list] = {}
        self.out_e: Dict[int, list] = {}
        for e in flow.get("edges") or []:
            if not isinstance(e, list) or e[0] not in by_id or e[1] not in by_id:
                continue
            self.in_e.setdefault(e[1], []).append([by_id[e[0]]["last"], e[2]])
            self.out_e.setdefault(e[0], []).append([by_id[e[1]]["first"], e[2]])
        notes, flags = flow.get("cfg_notes") or {}, flow.get("flags") or {}
        ind = flags.get("indirect_branch_unresolved")
        self.incomplete = bool(notes.get("term_indirect") or notes.get("bra_unresolved")
                               or (isinstance(ind, list) and ind))

    def preds(self, i):
        b = self.block_of[i] if 0 <= i < len(self.block_of) else None
        if not b:
            return []
        return [[i - 1, "ft"]] if i > b["first"] else self.in_e.get(b["id"], [])

    def succs(self, i):
        b = self.block_of[i] if 0 <= i < len(self.block_of) else None
        if not b:
            return []
        return [[i + 1, "ft"]] if i < b["last"] else self.out_e.get(b["id"], [])


def cfg_of(flow) -> Optional[_Cfg]:
    if not isinstance(flow, dict) or not isinstance(flow.get("blocks"), list) or not flow["blocks"]:
        return None
    return _Cfg(flow)


class FocusTooBig(Exception):
    """A walk that would push more rows than its share of ``max_steps``, the guest serve's bound on one click's work,
    which the click's walks, one per scoreboard, share: a row may be walked once per in-order queue state and push every
    edge into its block each time."""


def _walk(G: _Cfg, flow: dict, frm: int, direction: str, state0: int,
          visit: Callable, notes, max_steps: Optional[int] = None) -> int:
    seen = set()
    nxt = G.preds if direction == "preds" else G.succs
    first = nxt(frm)
    pushed = len(first)
    if max_steps is not None and pushed > max_steps:
        raise FocusTooBig(f"the walk pushed more than {max_steps} rows")
    stack = [[r, kind, state0] for r, kind in first]
    while stack:
        r, kind, st = stack.pop()
        if kind == "call":
            notes.add("call")
            continue
        key = (r, st)
        if key in seen:
            continue
        seen.add(key)
        if not _ctrl(flow, r):
            notes.add("noctrl")
            continue
        n = visit(r, st)
        if n is None:
            continue
        for s in (n if isinstance(n, list) else [n]):
            more = nxt(r)
            pushed += len(more)
            if max_steps is not None and pushed > max_steps:
                raise FocusTooBig(f"the walk pushed more than {max_steps} rows")
            for x, kd in more:
                stack.append([x, kd, s])
    return len(seen)


class _Notes(dict):
    """An insertion-ordered set: the notes in the order the walk met them."""
    def add(self, x):
        self[x] = True


def _uniq(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def wait_focus(flow: dict, at: int, sbs: Sequence[int], q: Optional[dict], max_steps: Optional[int] = None) -> dict:
    want = _uniq(sbs)
    per = None if max_steps is None else max_steps // max(1, len(want))   # one click's bound, shared by its walks
    notes = _Notes()
    out = {"kind": "wait", "at": at, "sbs": want, "setters": [], "inorder": [],
           "guarded": [], "noQueue": [], "notes": [], "steps": 0}
    G = cfg_of(flow)
    if not G:
        out["notes"] = ["nocfg"]
        return out
    if G.incomplete:
        notes.add("incomplete")
    set_at: Dict[str, dict] = {}
    lit: Dict[int, dict] = {}
    guarded, no_queue = set(), set()
    stages: List[Optional[dict]] = [None]
    stage_of: Dict[str, int] = {}

    def stage(kind, tok, by):
        key = f"{kind}\u0001{tok}"
        if key not in stage_of:
            stage_of[key] = len(stages)
            stages.append({"kind": kind, "tok": tok, "by": by})
        return stage_of[key]

    for k in want:
        def visit(r, st, k=k):
            c = _ctrl(flow, r)
            m, sg = st & 63, st >> 6
            mm = m | (c[4] & 63)
            if sg == 0:
                how = ("w" if c[2] == k else "") + ("r" if c[3] == k else "")
                nx = [] if _waits(c, k) else [mm]
                if how:
                    key = f"{r}:{k}"
                    if key not in set_at:
                        set_at[key] = {"i": r, "k": k, "how": how}
                    if q and q.get("guarded") and _ix(q["guarded"], r):
                        guarded.add(r)
                    elif q:
                        wtok = _ix(q["w"], r) if "w" in how else None
                        rtok = _ix(q["r"], r)
                        if wtok is None and rtok is None:
                            no_queue.add(r)
                        if wtok is not None:
                            nx.append((stage("w", wtok, r) << 6) | mm)
                        if rtok is not None:
                            nx.append((stage("r", rtok, r) << 6) | mm)
                return nx
            S = stages[sg]
            arr = q["w"] if S["kind"] == "w" else q["r"]
            if _ix(arr, r) == S["tok"]:
                done = (c[2] != 7 and ((m >> c[2]) & 1)) or \
                    (S["kind"] == "r" and c[3] != 7 and ((m >> c[3]) & 1))
                if done:
                    return None
                if r not in lit:
                    lit[r] = {"i": r, "by": S["by"], "q": S["kind"], "token": S["tok"]}
            return (sg << 6) | mm
        out["steps"] += _walk(G, flow, at, "preds", 0, visit, notes, per)
    out["setters"] = sorted(set_at.values(), key=lambda s: (s["i"], s["k"]))
    direct = {s["i"] for s in out["setters"]}
    out["inorder"] = sorted((o for o in lit.values() if o["i"] not in direct), key=lambda o: o["i"])
    out["guarded"] = sorted(guarded)
    out["noQueue"] = sorted(no_queue)
    out["notes"] = list(notes)
    return out


def set_focus(flow: dict, at: int, sbs: Sequence[int], max_steps: Optional[int] = None) -> dict:
    want = _uniq(sbs)
    per = None if max_steps is None else max_steps // max(1, len(want))   # one click's bound, shared by its walks
    notes = _Notes()
    out = {"kind": "set", "at": at, "sbs": want, "waits": [], "notes": [], "steps": 0}
    G = cfg_of(flow)
    if not G:
        out["notes"] = ["nocfg"]
        return out
    if G.incomplete:
        notes.add("incomplete")
    got = set()
    for k in want:
        def visit(r, st, k=k):
            if not _waits(_ctrl(flow, r), k):
                return 0
            if (r, k) not in got:
                got.add((r, k))
                out["waits"].append({"i": r, "k": k})
            return None
        out["steps"] += _walk(G, flow, at, "succs", 0, visit, notes, per)
    out["waits"].sort(key=lambda w: (w["i"], w["k"]))
    out["notes"] = list(notes)
    return out


def queues_of(rows: Sequence[dict], ans: dict) -> dict:
    """Per flow idx, the queues of the non-label rows from the serve's per-form answer."""
    at = {o: k for k, o in enumerate(ans.get("ops") or [])}

    def pick(arr, f):
        k = at.get(f)
        return None if k is None or k >= len(arr) else arr[k]
    w, r, g = [], [], []
    for ins in rows:
        f = form_of((ins or {}).get("sass"))
        w.append(pick(ans.get("w") or [], f))
        r.append(pick(ans.get("r") or [], f))
        g.append(guarded_of((ins or {}).get("sass")))
    return {"w": w, "r": r, "guarded": g}
