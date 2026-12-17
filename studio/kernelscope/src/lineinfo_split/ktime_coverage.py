"""What a ktime capture did not measure: loop iterations it kept no firing of, planned
waits it left out, the register wall, and the population of warps inside them."""
from __future__ import annotations

import bisect
import re
from typing import Dict, List, Optional

from . import ktime_activity as A


# loop modes whose points keep only some firings, so other iterations' waits are not in the
# population's wait curves
_PARTIAL_LOOP_MODES = ("last", "stats", "totals")

# The loops "last" headline warning (KTIME_FEEDBACK 2.1): at this share of the timed warps'
# life in unrecorded loop iterations, most of what they did is in no number kept.
LOOP_WARN_SHARE = 0.5
# The summary names the UNMEASURED_SHOWN largest unmeasured regions when the plan left out at
# least this share of its selected wait points, and at least UNMEASURED_MIN of them.
UNMEASURED_SHARE = 0.2
UNMEASURED_MIN = 4
UNMEASURED_SHOWN = 3

# why a planned wait point kept one stamp (the disposition's ``wait_lost``, a
# ktime.model.WAIT_LOST_CAUSES key), so its exposed wait is not measured.
WAIT_LOST_WHY = {
    "branch_target": "a branch lands on its row, so only the end of its wait is timed",
    "branch_target_release": "a branch lands on its row, so only the barrier's release is timed",
    "control_flow": "its row is control flow, so only the stamp before it is taken",
    # "reuse" has no words of its own yet and reads WAIT_LOST_OTHER: the emitter keeps the
    # row's reuse flags by choice (emit._clear_reuse could clear them), so no sentence that
    # says the stamp behind the row "would break" anything is true.
    "chain_broken": ("its first stamp was to be the previous wait's, which it could not use, so "
                     "only one stamp is taken"),
    "ring_arrival": "the shared-memory ring keeps only one of its two stamps",
}
WAIT_LOST_OTHER = ("ktime could place only one of its two stamps, so the wait has no start or "
                   "no end")
# A branch cause on a point that holds its producer stamp (the disposition's ``producer``):
# that stamp times the producer as well and a total can end at the lone stamp, so the
# words do not say what alone is timed (model.branch_target_note's own).
WAIT_LOST_WHY_PRODUCER = "a branch lands on its row, where a stamp before it would be skipped"


def wait_lost_why(cause, producer: bool = False) -> str:
    from .ktime.model import BRANCH_LOST_CAUSES
    if producer and cause in BRANCH_LOST_CAUSES:
        return WAIT_LOST_WHY_PRODUCER
    return WAIT_LOST_WHY.get(str(cause), WAIT_LOST_OTHER)


def _nop_fix_clause(n: int) -> str:
    """The unmeasured sentence's last clause: the fix for its ``n`` wait points a branch lands
    on inside a __sass__ block of the person's (the disposition's ``nop_fix``)."""
    return (f"; for the {n} wait point{'' if n == 1 else 's'} a branch lands on in your "
            f"__sass__ block, put a NOP right after each one's label, so that the branch lands "
            f"on the NOP")


_NOP_FIX_RE = re.compile(r"; for the \d+ wait points? a branch lands on in your __sass__ "
                         r"block, put a NOP right after each one's label, so that the branch "
                         r"lands on the NOP$")


def cut_unmeasured(text: str, n: int) -> str:
    """``text`` (unmeasured_view's sentence) cut to ``n`` characters, as the brief cuts, but
    keeping its NOP clause whole when it fits: it is the only fix for those points, and it comes
    last. A clause of ``n`` characters or more gets the plain cut."""
    if len(text) <= n:
        return text
    m = _NOP_FIX_RE.search(text)
    tail = m.group(0) if m else ""
    head = n - 1 - len(tail)
    if head < 0:
        return text[:max(n - 1, 0)] + "…"
    return text[:head] + "…" + tail


def _partial_pids(specs) -> set:
    return {sp.pid for sp in specs
            if (sp.pt.get("loop_mode") or sp.pt.get("loop")) in _PARTIAL_LOOP_MODES
            and not (sp.rg or sp.sr)}


def _warp_marks(w: dict, specs) -> tuple:
    """``(marks, unknown)`` of one warp in its own clock. ``marks``: ``(c0, c1, row, pid,
    first, ring)`` for each point's home mark (and a stats point's first-iteration mark),
    every firing a ring holds, and every firing the direct log kept. ``unknown``: rows of
    ring or logged points whose firings this record does not carry."""
    from . import ktime_warps as KW
    out, unknown = [], []
    index = None
    for sp in specs:
        row = A.num(sp.pt.get("row"))
        if KW.log_of(sp.pt) is not None:
            # Each kept firing is a recorded mark
            if not isinstance(w.get("log"), dict):
                if row is not None:
                    unknown.append(int(row))
                continue
            if index is None:
                index = KW.log_index(w)
            for _seq, c0, c1, _wait in index.get(sp.pid) or ():
                if c0 is not None and c1 is not None:
                    out.append((min(c0, c1), max(c0, c1), row, sp.pid, False, False))
            continue
        if sp.rg or sp.sr:
            if sp.sr and not isinstance(A._field(w.get("ring"), "samples"), list):
                if row is not None:
                    unknown.append(int(row))
                continue
            if sp.rg:
                # a register ring point's home stamps are a recorded firing too
                home = A.mark_of(w, sp.pt, sp.pl)
                if home.get("fired"):
                    out.append((home["c0"], home["c1"], row, sp.pid, False, True))
            for e in A.ring_entries(w, sp.pt):
                m = A.mark_of(w, sp.pt, e["pl"], e if e.get("vals") else None)
                if m.get("fired"):
                    out.append((m["c0"], m["c1"], row, sp.pid, False, True))
            continue
        home = A.mark_of(w, sp.pt, sp.pl)
        if home.get("fired"):
            out.append((home["c0"], home["c1"], row, sp.pid, False, False))
        if sp.fs:
            first = A.mark_of(w, sp.pt, sp.fs)
            if first.get("fired"):
                out.append((first["c0"], first["c1"], row, sp.pid, True, False))
    return out, sorted(set(unknown))


def _loop_spans(marks: List[tuple], partial: set) -> List[tuple]:
    """One warp's spans inside a loop's uncaptured iterations: each partial point's
    last-firing mark back to the latest recorded non-ring mark before it."""
    anchors = [m[1] for m in marks if not m[5] and (m[3] not in partial or m[4])]
    spans = []
    for m in marks:
        if m[5] or m[3] not in partial or m[4]:
            continue
        x = m[0]
        before = [a for a in anchors if a <= x]
        if before and max(before) < x:
            spans.append((max(before), x))
    return spans


def _between(rows: List[int], a, b) -> bool:
    """Does a row of the sorted ``rows`` lie strictly between a and b?"""
    i = bisect.bisect_right(rows, a)
    return i < len(rows) and rows[i] < b


def _unmeasured_spans(marks: List[tuple], omitted_rows: List[int],
                      unknown: List[int] = (), one_stamp: Optional[Dict[int, str]] = None
                      ) -> List[tuple]:
    """One warp's spans between consecutive recorded stamps whose path may pass a selected,
    unmeasured wait point: an omitted wait strictly between their rows, or any one after a
    back edge (the record does not say which rows the loop holds). A span that may hold a
    ring point whose firings the record lacks (``unknown``) is not counted. ``one_stamp``
    (``{pid: side}``): the span that starts at such a point's stamp before its row, or
    ends at its stamp behind it, holds that point's wait when its other end is a stamp of
    another row (another stamp of the same row may sit on the same side of the wait)."""
    if not omitted_rows:
        return []
    one_stamp = one_stamp or {}
    seq = sorted((m for m in marks if m[2] is not None), key=lambda m: (m[0], m[1]))
    spans = []
    for a, b in zip(seq, seq[1:]):
        lo, hi = a[1], b[0]
        if hi <= lo:
            continue
        ra, rb = a[2], b[2]
        if ra != rb and (one_stamp.get(a[3]) == "before" or one_stamp.get(b[3]) == "after"):
            hit = (not _between(list(unknown), ra, rb)) if rb > ra else not unknown
        elif rb > ra:
            hit = _between(omitted_rows, ra, rb) and not _between(list(unknown), ra, rb)
        else:
            hit = not unknown
        if hit:
            spans.append((lo, hi))
    return spans


def _union_len(spans: List[tuple]) -> float:
    total, end = 0, None
    for a, b in sorted(spans):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def omitted_waits(doc: dict) -> Optional[tuple]:
    """``(selected, omitted)``: how many wait points the plan selected and the records of those
    it did not measure, from the plan's dispositions, else ``summary.selection.left_out``.
    None for an older capture recording neither. A planned point that kept one stamp
    (``wait_measured`` false) is not measured either: its record carries
    ``wait_lost`` and ``wait_stamp``, and it was built, unlike an omitted one."""
    cap = (doc.get("instrumentation_plan") or {}).get("capture")
    disp = cap.get("dispositions") if isinstance(cap, dict) else None
    if isinstance(disp, list) and disp:
        waits = [d for d in disp if isinstance(d, dict) and d.get("kind") in A.WAIT_KINDS]
        gone = []
        for d in waits:
            rec = {"pid": d.get("pid"), "row": d.get("row"), "pc": d.get("pc"),
                   "kind": d.get("kind"), "why": d.get("reason")}
            if d.get("disposition") == "omitted":
                gone.append(rec)
            elif d.get("wait_measured") is False:
                gone.append(dict(rec, why=wait_lost_why(d.get("wait_lost"),
                                                        producer=d.get("producer") is True),
                                 wait_lost=d.get("wait_lost"), wait_stamp=d.get("wait_stamp"),
                                 nop_fix=d.get("nop_fix") is True))
        return len(waits), gone
    sel = (doc.get("summary") or {}).get("selection")
    left = sel.get("left_out") if isinstance(sel, dict) else None
    if isinstance(left, list):
        gone = [dict(r) for r in left if isinstance(r, dict) and r.get("kind") in A.WAIT_KINDS]
        planned = sum(1 for p in A.points_of(doc) if p.get("kind") in A.WAIT_KINDS)
        return planned + len(gone), gone
    return None


def _omitted_rows(doc: dict) -> List[int]:
    got = omitted_waits(doc)
    if not got:
        return []
    return sorted({int(r["row"]) for r in got[1] if A.num(r.get("row")) is not None})


def _one_stamp_sides(doc: dict) -> Dict[int, str]:
    """``{pid: "before" | "after"}`` for the planned waits that kept one stamp: the
    wait sits right after a stamp before its row and right before a stamp behind it. A point
    whose side the plan did not record is left out."""
    got = omitted_waits(doc)
    if not got:
        return {}
    return {int(r["pid"]): r["wait_stamp"] for r in got[1]
            if r.get("wait_lost") and r.get("wait_stamp") in ("before", "after")
            and A.num(r.get("pid")) is not None}


def _rows_text(a: int, b: int) -> str:
    """0-based rows as the SASS pane's # column shows them."""
    return f"#{a + 1}" if a == b else f"#{a + 1}–#{b + 1}"


def _whys(recs: List[dict]) -> str:
    n: Dict[str, int] = {}
    for r in recs:
        k = str(r.get("why") or "no reason recorded")
        n[k] = n.get(k, 0) + 1
    return "; ".join(k if v == len(recs) else f"{k} x{v}"
                     for k, v in sorted(n.items(), key=lambda kv: (-kv[1], kv[0])))


def unmeasured_view(doc: dict) -> Optional[dict]:
    """The planned waits the capture did not measure, grouped into regions (runs in row order
    with no point of the capture's own between them). ``named`` (and ``text``, the sentence
    the summary and brief carry) lists the largest when the plan left out at least
    UNMEASURED_SHARE of its selected waits, and UNMEASURED_MIN. None when nothing was left out."""
    got = omitted_waits(doc)
    if not got or not got[1]:
        return None
    selected, gone = got
    rowless = sum(1 for r in gone if A.num(r.get("row")) is None)
    gone = sorted((r for r in gone if A.num(r.get("row")) is not None),
                  key=lambda r: int(r["row"]))
    own = sorted({int(p["row"]) for p in A.points_of(doc) if A.num(p.get("row")) is not None})
    regions: List[List[dict]] = []
    for r in gone:
        row = int(r["row"])
        if regions:
            prev = int(regions[-1][-1]["row"])
            i = bisect.bisect_right(own, prev)
            if not (i < len(own) and own[i] < row):
                regions[-1].append(r)
                continue
        regions.append([r])
    out_regions = []
    # the regions holding a point the plan left out, which timing the rows alone can
    # serve. A point that kept one stamp does not earn points.sections: timing the rows alone
    # changes neither a branch landing nor a control-flow row, and the rule stays for the other
    # causes too, though a broken chain might come out whole there
    left_out, kept_one = set(), set()
    for g in regions:
        a, b = int(g[0]["row"]), int(g[-1]["row"])
        out_regions.append({"first_row": a, "last_row": b, "rows": _rows_text(a, b),
                            "first_pc": g[0].get("pc"), "last_pc": g[-1].get("pc"),
                            "waits": len(g), "why": _whys(g)})
        if any(not r.get("wait_lost") for r in g):
            left_out.add(id(out_regions[-1]))
        if any(r.get("wait_lost") for r in g):
            kept_one.add(id(out_regions[-1]))
    out_regions.sort(key=lambda x: (-x["waits"], x["first_row"]))
    n = len(got[1])
    out = {"selected": selected, "waits": n, "why": _whys(got[1]),
           "regions": out_regions, "named": [], "rowless": rowless, "text": None}
    if n < max(UNMEASURED_MIN, UNMEASURED_SHARE * selected):
        return out
    named = out_regions[:UNMEASURED_SHOWN]
    rest = out_regions[UNMEASURED_SHOWN:]
    out["named"] = named

    def pcs(r, dash):
        if r["first_pc"] is None or r["last_pc"] is None:
            return None
        return (str(r["first_pc"]) if r["first_row"] == r["last_row"]
                else f"{r['first_pc']}{dash}{r['last_pc']}")

    def at(r):
        p = pcs(r, "–")
        return (f"rows {r['rows']} ({p + ', ' if p else ''}{r['waits']} wait "
                f"point{'' if r['waits'] == 1 else 's'})")
    # an older document's left_out may carry no row: counted, never placed
    unplaced = (f"; {rowless} carry no row, so no region is named for them"
                if rowless and named else
                f"; {rowless} carry no row, so no region is named" if rowless else "")
    # a point that kept one stamp may still have its total latency measured
    what = ("no measurement of their exposed wait"
            if any(r.get("wait_lost") for r in got[1]) else "no measurement")
    head = (f"unmeasured: {n} of {selected} selected wait points got {what} "
            f"({out['why']})")
    if named:
        head += (f"; the largest unmeasured region{'' if len(named) == 1 else 's'}: "
                 + "; ".join(at(r) for r in named)
                 + (f"; {len(rest)} more region(s) hold {sum(r['waits'] for r in rest)} more"
                    if rest else ""))
    head += unplaced
    fix = ("Fix: put `__mark__(\"name\");` statements around that code and run with "
           "points: {marks: true, kinds: [entry, exit]}, ask for the kinds you need with "
           "points.kinds")
    if named:
        top = named[0]
        sec = pcs(top, "-") if id(top) in left_out else None
        fix += (f", or time those rows alone with points.sections: [\"{sec}\"]" if sec else "")
        fix += (f"; sass_provenance {{rows: [{top['first_row']}, {top['last_row'] + 1}]}} "
                "gives their source lines")
    if _probe_hint(doc):
        fix += f"; or {_probe_hint(doc)}"
    # last, so that cut_unmeasured can keep it whole
    from .ktime.model import BRANCH_LOST_CAUSES
    n_nop = sum(1 for r in got[1]
                if r.get("wait_lost") in BRANCH_LOST_CAUSES and r.get("nop_fix"))
    if n_nop:
        fix += _nop_fix_clause(n_nop)
    # a point that kept one stamp may still have its total latency measured
    # (report._latency needs no pre stamp), so where a named region holds one the sentence says
    # only that the wait was not timed; main's sentence stays everywhere else
    nothing = ("how long the warps waited there" if any(id(r) in kept_one for r in named)
               else "what the warps waited on there")
    out["text"] = (head + f". No number of this capture says {nothing} "
                   "(ktime_report prints n/c). " + fix)
    return out


# the reasons a detailed capture's register plan gives a selected point it found no
# home for (driver._selection_out / _unhomable_why prefixes; tests/test_ktime_kreport.py
# holds them to the driver)
REGISTER_WALL_REASONS = ("no room in quick mode", "the register budget did not reach it",
                         "no free register window", "homes='uniform' and no uniform register",
                         "homes='register' and no ordinary register")
# the wall is said when the plan left out more than this share (and UNMEASURED_MIN)
REGISTER_WALL_SHARE = 0.5
# what to send instead (the default first step once measured 6 of 1682 waits; direct timed 1006)
DIRECT_CLAUSE = ('capture_mode "direct" needs no free register (it stores each stamp as it '
                 'is taken): send the same request with capture_mode: "direct" (a big '
                 'kernel: send it with check: true first)')
PROBE_WALL_CLAUSE = ('capture_mode "probe": every firing of the source\'s __mark__s, '
                     'recompiled (probe {warps_per_cta, ctas}; no points, no persistent)')
# quick's single-shard reason: a plan whose every omitted wait says this has no register wall
QUICK_ROOM = "no room in quick mode"


def _wall_reason(why) -> Optional[str]:
    w = str(why or "")
    return next((r for r in REGISTER_WALL_REASONS if w.startswith(r)), None)


def _direct_arches() -> tuple:
    from .ktime.direct import DIRECT_ARCHES
    return tuple(DIRECT_ARCHES)


def register_wall_view(doc: dict, probe_yes: bool = False) -> Optional[dict]:
    """``{selected, walled, measured, why, quick_only, direct, probe, text}`` when a
    detailed capture's register plan found no home for most selected waits, else None.
    ``text`` leads the reply and names only fixes true for this capture: dropping quick when
    quick's one shard is the only cause, ``direct`` on the arches it builds for, ``probe``
    when the caller says the deployment runs it, else freeing registers at the source."""
    if (doc.get("capture_mode") or "detailed") != "detailed":
        return None
    got = omitted_waits(doc)
    if not got:
        return None
    selected, gone = got
    walled: Dict[str, int] = {}
    for r in gone:
        hit = _wall_reason(r.get("why"))
        if hit is not None:
            walled[hit] = walled.get(hit, 0) + 1
    n = sum(walled.values())
    if n < UNMEASURED_MIN or n <= REGISTER_WALL_SHARE * selected:
        return None
    why = "; ".join(k if v == 1 else f"{k} x{v}"
                    for k, v in sorted(walled.items(), key=lambda kv: (-kv[1], kv[0])))
    measured = (doc.get("summary") or {}).get("points_measured")
    got_words = (f"; {measured} measured"
                 if isinstance(measured, int) and not isinstance(measured, bool) else "")
    quick = walled.get(QUICK_ROOM, 0)
    quick_only = quick == n
    arch = doc.get("arch") if isinstance(doc.get("arch"), str) else None
    direct = arch in _direct_arches()
    fixes = []
    if quick_only:
        head = (f"quick's one shard: no home for {n} of {selected} selected wait points "
                f"({why}){got_words}")
        fixes.append("drop quick: more shards (a full build each) give them homes")
    else:
        head = (f"register wall: no register home for {n} of {selected} selected wait "
                f"points ({why}){got_words}")
        if quick:
            fixes.append(f"dropping quick (more shards) homes some of the {quick} quick "
                         "left out, never the others")
    if direct:
        fixes.append(DIRECT_CLAUSE)
    elif not quick_only:
        fixes.append(f'capture_mode "direct" (no free register needed) builds for '
                     f'{", ".join(_direct_arches())} only, not {arch or "this arch"}')
    if probe_yes:
        fixes.append(PROBE_WALL_CLAUSE)
    if not quick_only and not direct and not probe_yes:
        fixes.append("free registers at the source: the register budget is what "
                     "dropped them")
    text = head + ". " + "; or ".join(fixes) + "."
    return {"selected": selected, "walled": n, "measured": measured, "why": why,
            "quick_only": quick_only, "direct": direct, "probe": bool(probe_yes),
            "text": text}


def gpu_identity(doc: dict) -> Optional[dict]:
    """``{device_name, uuid, tag}`` of the board a capture ran on, or None: two boards of one
    GPU type differ by a few percent, so a number read across runs must say which."""
    prov = doc.get("run_provenance") if isinstance(doc.get("run_provenance"), dict) else {}
    gpu = prov.get("gpu") if isinstance(prov.get("gpu"), dict) else {}
    name = gpu.get("device_name") if isinstance(gpu.get("device_name"), str) else None
    uuid = gpu.get("uuid") if isinstance(gpu.get("uuid"), str) and gpu.get("uuid") else None
    if not name and not uuid:
        return None
    label = name or doc.get("gpu_type") or "GPU"
    tag = f"{label} {uuid.split('-')[0] if uuid else '(board uuid not reported)'}"
    return {"device_name": name, "uuid": uuid, "tag": tag}


PROBE_CLAUSE = ('capture_mode "probe" records every firing of the source\'s __mark__ '
                'statements in a perturbed, recompiled build')


def _probe_hint(doc: dict) -> str:
    """The probe mode's sentence when this non-probe capture timed source marks (SASS-level
    capture keeps a loop's first and last firing only), else ""."""
    if doc.get("capture_mode") == "probe":
        return ""
    marks = (doc.get("summary") or {}).get("marks")
    if isinstance(marks, list) and any(isinstance(m, dict) and m.get("source") == "cuda"
                                       for m in marks):
        return PROBE_CLAUSE
    return ""


def loop_uncaptured_view(doc: dict) -> Optional[dict]:
    """The share of the timed warps' summed life inside loop iterations the capture did not
    record (:func:`_loop_uncaptured`'s spans, each warp's own clock). ``warn`` and ``text``
    when every partial point runs "last", no loop point keeps every firing, and the share is
    LOOP_WARN_SHARE or more. None when no point keeps only some firings or no warp lived."""
    specs = A.compile_points(doc)
    partial = _partial_pids(specs)
    if not partial:
        return None
    life = held = 0
    for w in A.warps_of(doc):
        lo, hi, _w, _p = A.warp_life(w, specs)
        if lo is None or hi is None or hi <= lo:
            continue
        spans = [(max(a, lo), min(b, hi))
                 for a, b in _loop_spans(_warp_marks(w, specs)[0], partial)]
        held += _union_len([s for s in spans if s[1] > s[0]])
        life += hi - lo
    if not life:
        return None
    modes = sorted({str(sp.pt.get("loop_mode") or sp.pt.get("loop")) for sp in specs
                    if sp.pid in partial})
    share = round(held / life, 4)
    pct = f"{100 * share:.1f}%"
    from . import ktime_warps as KW
    # where other loop points keep every firing, only the points that kept their last are
    # named: "each loop point" and the loops advice would be false there
    full = any(sp.rg or sp.sr or KW.log_of(sp.pt) is not None for sp in specs)
    warn = modes == ["last"] and share >= LOOP_WARN_SHARE
    pts = sorted(partial, key=str)
    if full:
        text = (f"loops \"last\": {pct} of warp life is in loop iterations this capture "
                f"did not record: loop point(s) {', '.join(map(str, pts[:8]))}"
                + (" ..." if len(pts) > 8 else "") + " kept only their last firing "
                "(the other loop points record theirs in a ring or the direct log, "
                "whose own notes say if it overflowed)")
    else:
        text = (f"loops \"last\": {pct} of warp life is in loop iterations this capture "
                "did not record (each loop point kept its last firing); loops "
                "\"immediate\" or \"ring\" record every firing" + (f"; {_probe_hint(doc)}" if _probe_hint(doc) else ""))
    return {"share": share, "pct": pct, "mode": ",".join(modes), "warn": warn,
            "points": pts, "threshold": LOOP_WARN_SHARE,
            "text": text if warn else None}


def _loop_uncaptured(doc: dict, smid=None):
    """The population of warps inside a loop's uncaptured iterations, as a step curve on the
    population's axis, or None. A ``loops=last`` point stores its last firing (stats/totals
    add the first), so elsewhere the population would read "waiting 0" while the warps may
    wait all along. Spans run from the latest recorded mark before a point's last-firing mark
    to that mark, united per warp; no time is modelled."""
    return _not_captured(doc, smid)["loop"]


def _not_captured(doc: dict, smid=None) -> dict:
    """The populations the wait columns cannot speak for, as step curves or None: ``loop``,
    ``unmeasured`` (stamps whose path may pass an unmeasured selected wait) and ``any`` (a
    warp counts once); ``omitted`` is the omitted waits' count."""
    specs = A.compile_points(doc)
    partial = _partial_pids(specs)
    got = omitted_waits(doc)
    rows = _omitted_rows(doc)
    sides = _one_stamp_sides(doc)
    out = {"loop": None, "unmeasured": None, "any": None,
           "omitted": None if got is None else len(got[1])}
    if not partial and not rows:
        return out
    org = A.time_origins(doc)
    if org is None:
        return out
    ev = {"loop": A.Events(), "unmeasured": A.Events(), "any": A.Events()}
    for w in A.warps_of(doc):
        shift = A.shift_of(w, org)
        if shift is None or (smid is not None and A.num(w.get("smid")) != smid):
            continue
        marks, unknown = _warp_marks(w, specs)
        loop = _loop_spans(marks, partial) if partial else []
        unm = _unmeasured_spans(marks, rows, unknown, sides)
        for name, spans in (("loop", loop), ("unmeasured", unm), ("any", loop + unm)):
            if spans:
                A._merge_into(ev[name], [(shift + a, shift + b) for a, b in spans])
    for name, e in ev.items():
        out[name] = A.population_curve(e) if len(e.t) else None
    return out
