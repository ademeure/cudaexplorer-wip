"""D7 not timed: when the scheduler refuses a shard, find the points whose stamps sit in the
refused pairs' windows (KernelBox's ``sched_waiver_kept`` verdicts) so the driver can plan
again without them and prove the build from scratch. This only removes instrumentation; it
never waives a check. Entry, exits, ktime's frame and caller-named points are never dropped.
D7.3: a fast wait between two kernel rows gets a NOP in front of its waiter instead. D17: a
direct wait's held producer stamp may be dropped alone, and the wait keeps its exposed time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .emit_law import CF_ROOTS, _root
from .model import (BRACKET, MARK, SASS_BLOCK, SPAN_KINDS, S7_NOP_OWNER, producer_owner_pid,
                    row_ref, rows_ref)

# Rebuilds after the first refusal (each one plan and one shard build, ~2 min on a megakernel).
MAX_ROUNDS = 3

# Point kinds no round drops: the record's frame and spans the caller names.
_KEEP_KINDS = frozenset(("entry", "exit", SASS_BLOCK, MARK, BRACKET))

# A fast wait (S7: a wait under 2 cycles after its set) as the waiver's verdict names it, and as
# the scheduler's scoreboard record words it (kernelbox reads the note back the same way,
# sassedit/sched_waiver._scoreboard_hazards).
_FAST_WAIT = ("S7", "fast-wait")
_FAST_WAIT_NOTE = "uncovered scoreboard dep (verify_barriers S7):"


@dataclass
class Attribution:
    """``drops``: {point row: record} to plan without; ``nops``: {kernel row: record} to put a
    NOP in front of (D7.3); ``unattributed``: refused pairs neither explains, each {"why",
    "pair"}; ``stamp_drops``: {point row: record, shaped as in ``drops``} of direct waits to
    plan without their held producer stamp (D17), the wait kept."""
    drops: Dict[int, dict] = field(default_factory=dict)
    nops: Dict[int, dict] = field(default_factory=dict)
    unattributed: List[dict] = field(default_factory=list)
    stamp_drops: Dict[int, dict] = field(default_factory=dict)


def _norm(text: str) -> str:
    return " ".join(str(text or "").replace(";", " ").split())


def droppable(point) -> bool:
    """May a round leave ``point`` untimed?"""
    return not (point.kind in _KEEP_KINDS or getattr(point, "forced", False)
                or getattr(point, "pinned", False)
                or getattr(point, "marks", ()))


def _pc_of(o) -> Optional[int]:
    """A row's pc as compiled; None for an inserted row."""
    if o in (None, "new", False):
        return None
    return o if isinstance(o, int) else int(str(o), 16)


def _gap(rows: Sequence[tuple], k: int) -> Tuple[Optional[int], Optional[int]]:
    """The kernel rows (pc as compiled) around the inserted row ``k``."""
    lo = next((_pc_of(rows[j][1]) for j in range(k - 1, -1, -1)
               if _pc_of(rows[j][1]) is not None), None)
    hi = next((_pc_of(rows[j][1]) for j in range(k + 1, len(rows))
               if _pc_of(rows[j][1]) is not None), None)
    return lo, hi


def _op_gaps(ops: Sequence[dict], pcs: Sequence[str]) -> List[tuple]:
    """Each insert op's landing gap (kernel pc before, after; None at an end), None for an op
    that inserts nothing."""
    pcs = [_pc_of(pc) for pc in pcs]
    at = {pc: k for k, pc in enumerate(pcs)}
    out = []
    for op in ops:
        if op.get("op") != "insert":
            out.append(None)
            continue
        k = at.get(_pc_of(op.get("origin")))
        if k is None:
            out.append(None)
            continue
        if op.get("position", "before") == "after":
            out.append((pcs[k], pcs[k + 1] if k + 1 < len(pcs) else None))
        else:
            out.append((pcs[k - 1] if k > 0 else None, pcs[k]))
    return out


def _row_word(rows, k) -> Optional[dict]:
    if k is None or k < 0 or k >= len(rows):
        return None
    pc = _pc_of(rows[k][1])
    return {"pc": "new" if pc is None else "0x%x" % pc, "text": _norm(rows[k][0])}


def _pair(v: dict, rows) -> dict:
    return {"rule": v.get("rule"), "kind": v.get("kind"), "reg": v.get("reg") or "",
            "producer": _row_word(rows, v.get("producer")),
            "consumer": _row_word(rows, v.get("consumer"))}


def _culprits(v: dict, rows) -> Optional[List[int]]:
    """The inserted rows a refused pair rests on, or None (ptxas's own structure: it refuses)."""
    d = v.get("detail") or {}
    if d.get("rows"):
        got = list(d["rows"])
    elif d.get("row") is not None:
        got = [d["row"]]
    elif d.get("cause") == "new":
        # A pair the original lacks: the rows ktime put in its window.
        p, c = v.get("producer"), v.get("consumer")
        if p is None or c is None or p < 0 or c < 0:
            return None
        lo, hi = min(p, c), max(p, c)
        got = [k for k in range(lo, hi + 1) if k < len(rows)
               and _pc_of(rows[k][1]) is None]
    else:
        return None
    # A row named by text, or anything not a row index: no stamp.
    if not all(isinstance(k, int) and not isinstance(k, bool) for k in got):
        return None
    got = [k for k in got if 0 <= k < len(rows) and _pc_of(rows[k][1]) is None]
    return got or None


def _index(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def nop_pc(v: dict, rows) -> Optional[int]:
    """D7.3: the pc (as compiled) of the kernel row a NOP goes in front of to answer refused pair
    ``v``, else None. ``v`` is a fast wait whose setter and waiter are kernel rows next to each
    other in the scheduled program, the setter one that falls through: a NOP between them runs
    on the way from one to the other and gives the wait its second cycle."""
    fast = ((v.get("rule"), v.get("kind")) == _FAST_WAIT
            or (v.get("rule") == "scoreboard"
                and str(v.get("kind") or "").startswith(_FAST_WAIT_NOTE)))
    p, c = v.get("producer"), v.get("consumer")
    if not (fast and _index(p) and _index(c) and c == p + 1 < len(rows)):
        return None
    if _pc_of(rows[p][1]) is None or _root(str(rows[p][0])) in CF_ROOTS:
        return None
    return _pc_of(rows[c][1])


def _owners(k: int, rows, ops, gaps, owners) -> set:
    """The owners (Emitter.op_owner: pids, None for ktime's frame, a D7.3 NOP's, a held
    producer stamp's) of ops that may have placed inserted row ``k``."""
    g, t = _gap(rows, k), _norm(rows[k][0])
    out = set()
    for op, og, who in zip(ops, gaps, owners):
        if og == g and any(_norm(x) == t for x in op.get("instructions") or ()):
            out.add(who)
    return out


def _holds_producer_stamp(point) -> bool:
    """Does ``point`` hold a producer stamp a round may drop alone? Only a direct wait's CS2R
    carries a producer tag (Emitter.emit_direct_point), and only a wait discovery named a
    producer row for holds one (points.assign_producer_stamps)."""
    return point is not None and getattr(point, "producer_row", None) is not None


def _split_owners(whos: set, points: dict) -> Tuple[set, set]:
    """``(own, held)``: the owners of a refused pair whose whole point it rests on, and the pids
    whose held producer stamp alone it rests on (D17). A producer tag of a point that holds no
    producer stamp counts as that point's own op, and a point the pair also rests on by its own
    ops is dropped whole."""
    own, held = set(), set()
    for w in whos:
        pid = producer_owner_pid(w)
        if pid is None:
            own.add(w)
        elif _holds_producer_stamp(points.get(pid)):
            held.add(pid)
        else:
            own.add(pid)
    return own, held - own


def _window(pair: dict, row_of: dict) -> Optional[List[int]]:
    """``[a, b]``, the kernel rows a refused pair of two kernel rows spans, or None when an end
    is an inserted row. A stamp drop records it (D17): any held producer stamp the rebuild would
    put in that gap is refused alike, so discovery stamps no wait whose producer row is there
    (points.assign_producer_stamps)."""
    a, b = (row_of.get(_pc_of((pair.get(e) or {}).get("pc")))
            for e in ("producer", "consumer"))
    if a is None or b is None:
        return None
    return [min(a, b), max(a, b)]


def refused_tiers(step: dict) -> List[List[dict]]:
    """Every failed tier's refused pairs from one failed apply-project step: the waiver's
    verdicts on the refusal's own fill, else the blocking records with their inserted end as
    culprit. A tier kept for a reason naming no pair is one pair marked ``detail.tier``.
    Empty without a scheduler refusal."""
    rec = step.get("sched_refusal")
    if not isinstance(rec, dict) or not str(step.get("what") or "").endswith(
            "apply-project"):
        return []
    tiers: List[List[dict]] = []
    for t in rec.get("waiver_kept") or ():
        if isinstance(t, dict):
            if t.get("refused"):
                tiers.append(list(t["refused"]))
            else:
                tiers.append([{"why": t.get("why") or "the waiver kept the tier",
                               "rule": t.get("rule"), "kind": t.get("kind"),
                               "producer": t.get("producer"),
                               "consumer": t.get("consumer"),
                               "detail": {"tier": 1}}])
    if tiers:
        return tiers
    out = []
    for inf in rec.get("infeasibilities") or ():
        # A scoreboard record stores consumer i, producer j.
        i, j = int(inf.get("i", -1)), int(inf.get("j", -1))
        prod, cons = (j, i) if inf.get("rule") == "scoreboard" else (i, j)
        out.append({"why": "the scheduler of record cannot cover it",
                    "rule": inf.get("rule"), "kind": inf.get("note") or "",
                    "reg": inf.get("reg") or "", "producer": prod,
                    "consumer": cons, "detail": {"rows": [prod, cons]}})
    return [out] if out else []


def attribute(step: dict, rows: Sequence[tuple], ops: Sequence[dict],
              owners: Sequence[Optional[int]], pcs: Sequence[str],
              points: dict) -> Attribution:
    """Which points' stamps to drop, and in front of which kernel rows to put a NOP (D7.3), for
    one failed shard build. ``step``: the failed batch step; ``rows``: the scheduled program's
    (text, origin) rows; ``ops`` / ``owners``: the recipe ops and Emitter.op_owner; ``pcs``:
    kernel rows' pcs; ``points``: {pid: Point}.

    A tier is fixable when every refused pair is a fast wait a NOP answers (``nop_pc``) or rests
    on inserted rows whose every possible owner is droppable or is a direct wait's held
    producer stamp. A pair resting only on such a stamp drops that stamp and keeps the wait
    (``stamp_drops``); one resting on the wait's own ops too drops the wait, stamp and all, and
    one resting on another droppable point's ops too drops that point and the stamp. The
    fixable tier dropping the fewest points, then the fewest producer stamps, then adding the
    fewest NOPs, wins (the rebuild proves it, and the round bound stops a fix that does not
    converge). Otherwise all three are empty and ``unattributed`` names the pairs."""
    record = step.get("sched_refusal")
    n = record.get("n") if isinstance(record, dict) else None
    if isinstance(n, int) and n != len(rows):
        # A refusal from one of KernelBox's own NOP-pad rounds indexes its padded program
        # (sassedit/plan.py), not the workspace's rows: no pair can be read on them.
        return Attribution(unattributed=[{
            "why": f"the refusal's program has {n} rows and the workspace {len(rows)}",
            "pair": None, "rests_on": "unknown"}])
    gaps = _op_gaps(ops, pcs)
    row_of = {_pc_of(pc): k for k, pc in enumerate(pcs)}
    best: Optional[Tuple[Dict[int, dict], Dict[int, dict], Dict[int, dict]]] = None
    stuck: List[dict] = []
    seen = set()
    for refused in refused_tiers(step):
        drops: Dict[int, dict] = {}
        stamps: Dict[int, dict] = {}
        nops: Dict[int, dict] = {}
        fixable = True
        for v in refused:
            pair = _pair(v, rows)
            at = row_of.get(nop_pc(v, rows))
            if at is not None:
                nops.setdefault(at, {"why": v.get("why") or "",
                                     "pair": dict(pair, rule="S7", kind="fast-wait")})
                continue
            ks = _culprits(v, rows)
            # Every culprit row must be placed by an op landing in its gap. A D7.3 NOP writes
            # and waits nothing, so no pair rests on it.
            per = [_owners(k, rows, ops, gaps, owners) for k in ks or ()]
            kept = [(k, w) for k, w in zip(ks or (), per) if w != {S7_NOP_OWNER}]
            ks, per = [k for k, _w in kept] or None, [w for _k, w in kept]
            whos = set().union(*per) if per and all(per) else set()
            own, held = _split_owners(whos, points)
            pts = [points.get(w) for w in own]
            # ktime's frame has owner None, which ``points`` never names.
            if not ks or not whos or any(
                    p is None or not droppable(p) for p in pts):
                fixable = False
                key = (v.get("why"), str(pair))
                if key not in seen:
                    seen.add(key)
                    stuck.append({"why": v.get("why") or "", "pair": pair,
                                  "rests_on": _rests_on(ks, whos, pts, v)})
                continue
            for p, out in ([(p, drops) for p in pts]
                           + [(points[pid], stamps) for pid in sorted(held)]):
                rec = out.setdefault(p.row, {"why": v.get("why") or "",
                                             "pair": pair, "kind": p.kind,
                                             "stamps": []})
                for k in ks:
                    w = _norm(rows[k][0])
                    if w not in rec["stamps"]:
                        rec["stamps"].append(w)
                if out is stamps:
                    rec.setdefault("window", _window(pair, row_of))
        for row in drops:
            stamps.pop(row, None)   # a wait dropped whole takes its producer stamp with it
        if fixable and (drops or stamps or nops) and (
                best is None
                or (len(drops), len(stamps), len(nops)) < tuple(len(x) for x in best)):
            best = (drops, stamps, nops)
    if best is not None:
        return Attribution(drops=best[0], stamp_drops=best[1], nops=best[2])
    return Attribution(unattributed=stuck)


def nop_records(nops: Dict[int, dict], pcs: Sequence[str], texts: Sequence[str]) -> List[dict]:
    """The build's D7.3 and D7.4 NOPs for ``plan_summary.s7_nops``: each kernel row a NOP sits
    in front of, with the refused pair (D7.3) or the wait it carries (D7.4, ``carrier``) and the
    round that put it there."""
    return [dict(rec, row=row, pc=pcs[row], text=_norm(texts[row]))
            for row, rec in sorted(nops.items())]


def nop_in_span_loop(points, heads, rows) -> Optional[str]:
    """Why a D7.3 NOP in front of a kernel row in ``rows`` cannot go in, or None. A span the
    caller named (a SASS block, a bracket) counts our rows in its window once per firing; a NOP
    inside a loop of the span runs on every pass. A span holds no CALL and no branch out but
    its latch (D2.3), so ``heads`` (each row's innermost loop header, facts.loop_header_row)
    tell it: a header inside the span."""
    for p in points or ():
        if p.kind not in SPAN_KINDS or not getattr(p, "span", None):
            continue
        first, last = p.span
        for b in sorted(rows):
            if not first < b <= last:
                continue
            known = heads is not None and b < len(heads)
            h = heads[b] if known else None
            if known and (h is None or h < first):
                continue        # in no loop, or in one that holds the span: once per firing
            where = f"the loop at {row_ref(h)}" if known else "rows whose loops are not known"
            return (f"a NOP in front of {row_ref(b)} would sit inside {where} in "
                    f"{p.label or p.kind} ({rows_ref(first, last)}): the span counts it once "
                    f"and a loop runs it on every pass. Narrow the span to the loop's body, "
                    f"or leave it out")
    return None


def nop_line(rec: dict) -> str:
    """One D7.3 NOP, or one D7.4 NOP that carries a wait (``rec["carrier"]``), as a
    warning line."""
    carrier = rec.get("carrier")
    if carrier:
        setter = (carrier.get("pair") or {}).get("producer") or {}
        return (f"a NOP in front of {rec['text']} ({row_ref(rec['row'])}, {rec['pc']}) in every "
                f"shard: the scheduler of record put a wait on SB{carrier['bar']} on that row for "
                f"{setter.get('text') or 'its setter'} ({setter.get('pc')}), and no other row ktime "
                f"added ran on every path from the setter to the row, so the wait goes on the NOP, "
                f"or on a row of ktime's between the NOP and the row, and the kernel row ships its "
                f"own wait mask (D7.4). Its cycles are ktime's (a span around it counts them out)")
    setter = ((rec.get("pair") or {}).get("producer") or {})
    return (f"a NOP in front of {rec['text']} ({row_ref(rec['row'])}, {rec['pc']}) in every "
            f"shard: the scheduler of record waits there on a scoreboard "
            f"{setter.get('text') or 'the row before'} sets one cycle before, and a wait needs "
            f"two (S7, D7.3). Its cycles are ktime's (a span around it counts them out) and the "
            f"kernel row ships its own wait mask")


def _rests_on(ks, whos, pts, v) -> str:
    """Why a refused pair is not ktime's to drop, in a few words."""
    if (v.get("detail") or {}).get("tier"):
        return "a record the waiver does not judge as a pair (the whole tier)"
    if not ks:
        return "ptxas's own rows (no row ktime inserted)"
    if not whos:
        return "a row ktime inserted that no stamp op names"
    if None in whos:
        return "ktime's frame (entry rows, exit block or sites, drains)"
    if any(p is None for p in pts):
        return "a stamp of a point this shard does not plan"
    return "a stamp the caller named, the entry or an exit"


def coverage(planned, timed, not_timed: Sequence[dict],
             pcs: Sequence[str], rounds: int, seconds: float) -> dict:
    """The build's ``plan_summary.coverage``. ``planned`` / ``timed``: stable (row, kind)
    identities of the first plan's and the final build's points; ``points_timed`` never
    exceeds ``points_planned``, and points the freed budget brought in are ``points_added``.
    Also every untimed point with its reason and pair, the kernel rows their windows span,
    and what the rounds cost."""
    planned, timed = set(planned), set(timed)
    kept = len(planned & timed)
    row_of = {_pc_of(pc): k for k, pc in enumerate(pcs)}
    windows = set()
    for rec in not_timed:
        pair = rec.get("pair") or {}
        ends = [(pair.get(e) or {}).get("pc") for e in ("producer", "consumer")]
        a, b = (row_of.get(_pc_of(x)) if x not in (None, "new") else None
                for x in ends)
        if a is not None and b is not None:
            windows.update(range(min(a, b), max(a, b) + 1))
    return {
        "points_planned": len(planned), "points_timed": kept,
        "points_added": len(timed - planned),
        "percent": round(100.0 * kept / len(planned), 1) if planned else None,
        "not_timed": list(not_timed),
        "rows": {"total": len(pcs), "in_not_timed_windows": len(windows)},
        "rounds": rounds, "rebuild_seconds": round(seconds, 1)}


def _stamps_dropped_words(n: int) -> str:
    if n <= 0:
        return ""
    if n == 1:
        return " (1 producer stamp dropped, its wait kept)"
    return f" ({n} producer stamps dropped, their waits kept)"


def coverage_line(cov: dict, stamps_dropped: int = 0) -> str:
    """The coverage figure in one warning line. ``stamps_dropped``: how many waits the build
    times without the held producer stamp a round dropped (D17); no clause at zero."""
    nt = cov.get("not_timed") or ()
    pairs = sorted({"%s %s %s->%s" % (
        (r.get("pair") or {}).get("rule"), (r.get("pair") or {}).get("kind"),
        ((r.get("pair") or {}).get("producer") or {}).get("pc"),
        ((r.get("pair") or {}).get("consumer") or {}).get("pc")) for r in nt})
    return (f"not timed: {len(nt)} point(s) whose stamps the scheduler of "
            f"record could not prove safe beside ptxas's own pairs "
            f"({', '.join(pairs[:3])}{', ...' if len(pairs) > 3 else ''}); "
            f"{cov['points_timed']} of {cov['points_planned']} points timed"
            + (f" ({cov['percent']}%)" if cov.get("percent") is not None else "")
            + _stamps_dropped_words(stamps_dropped)
            + f" after {cov['rounds']} rebuild(s), {cov['rebuild_seconds']} s "
            f"(plan_summary.coverage)")
