"""Reading a hang record: each warp's state, the groups, the headline and older documents' re-reads."""
from __future__ import annotations

import re
import struct
from typing import Dict, List, Optional, Sequence, Tuple

from ..model import FILE_HEADER, KtimeError, SPAN_KINDS, add_note, row_ref
from .kit import (ENTRY_SLOT, FLAG_ENTERED, HangLayout, LAUNCHED_WORD, RULES, _CF_ROOTS,
                  WAIT_KINDS, _root, launched_lanes)


def decode(raw: bytes, warp_slots: int, layout: HangLayout) -> List[dict]:
    """-> one ``{smid, exit_id, flags, warp, launched, left, clocks}`` per slot, ``left`` in
    ``layout.exit_rows`` order."""
    words, meta_n = layout.words_per_warp, layout.meta_words
    need = FILE_HEADER + 4 * words * warp_slots
    if len(raw) < need:
        raise KtimeError("ktime_identity_gate",
                         f"hang buffer short: {len(raw)} bytes, need {need}")
    n_slots = (words - meta_n) // 2
    out = []
    for w in range(warp_slots):
        base = FILE_HEADER + 4 * words * w
        meta = struct.unpack_from(f"<{meta_n}I", raw, base)
        clocks = struct.unpack_from(f"<{n_slots}Q", raw, base + 4 * meta_n)
        out.append({"smid": meta[0], "exit_id": meta[1], "flags": meta[2],
                    "warp": meta[3], "launched": meta[LAUNCHED_WORD],
                    "left": [meta[layout.left_word[x]] for x in layout.exit_rows],
                    "clocks": list(clocks)})
    return out


def _rel(c: int, e: int) -> int:
    """Cycles from the entry clock ``e`` to ``c`` (64-bit: no wrap)."""
    return c - e


def _n(mask: int) -> int:
    return bin(mask & 0xFFFFFFFF).count("1")


def _exits_text(pcs: Sequence[str]) -> str:
    return (f"EXIT at {pcs[0]}" if len(pcs) == 1
            else f"EXITs at {', '.join(pcs)}" if pcs else "an EXIT")


def _need(rec: dict, slot: int, layout: HangLayout) -> int:
    """The lanes a warp must see leave: its block shape's, else its entry vote's."""
    exp = launched_lanes(slot, layout)
    return rec["launched"] if exp is None else exp


def lanes(rec: dict, layout: HangLayout, facts, slot: int) -> dict:
    """Launched and leaving lanes of warp ``slot``, per EXIT. ``vote_mask``: the entry vote when
    it disagrees with the block shape; ``stray_mask``: lanes that left but were never launched."""
    need = _need(rec, slot, layout)
    by_exit = [(x, m) for x, m in zip(layout.exit_rows, rec["left"]) if m]
    left = 0
    for _x, m in by_exit:
        left |= m
    out = {"launched": _n(need), "left": _n(left & need),
           "launched_mask": f"{need:#010x}", "left_mask": f"{left:#010x}",
           "exits": [{"pc": facts.origin(x), "lanes": _n(m), "mask": f"{m:#010x}"}
                     for x, m in by_exit]}
    if rec["launched"] != need:
        out["vote_mask"] = f"{rec['launched']:#010x}"
    if left & ~need:
        out["stray_mask"] = f"{left & ~need:#010x}"
    return out


def _all_left(rec: dict, need: int) -> bool:
    """Every launched lane is in a lanes word; no launched lanes prove nothing."""
    left = 0
    for m in rec["left"]:
        left |= m
    return bool(need) and (left & need) == need


def _posts_placed(layout: HangLayout, q, post_fired: bool, text: str) -> Optional[bool]:
    """Is ``q``'s post stamp placed at every site? The build's word when the layout carries it,
    else True when a post fired at a single-post point, False when the plan places none (a
    control-flow waiter), else None. Only True is proof: callers treat None as not placed."""
    if q.pid in layout.stored:
        return ("post" in layout.stored[q.pid] and "post" not in layout.lost.get(q.pid, ()))
    if post_fired and len(getattr(q, "post_rows", ()) or ()) <= 1:
        return True
    if not q.span and _root(text) in _CF_ROOTS:
        return False
    return None


def _no_post_note(kind, text, row, pc, placed: Optional[bool], many: bool) -> str:
    """The note for a warp whose wait no post stamp proves; ``analyze`` and ``recheck`` share
    it."""
    what = (kind if kind in SPAN_KINDS else _root(text or "")) or kind or "point"
    at = f"{what} at {row_ref(row)} ({pc})" if row is not None else f"{what} at {pc}"
    if placed is False:
        return (f"last stamp: reached the {at}, which has no post stamp"
                f"{' on every way out' if many else ''}, so the warp may be past it")
    return (f"last stamp: reached the {at}; no record says its post stamp is "
            f"placed, so the warp may be past it")


#: the headline's words for a group with no stamp past the entry in a sectioned capture
OUTSIDE_SECTIONS = "outside every profiled section"
#: what such a record cannot rule out: a pure ALU spin inside a section takes no stamp either
UNTIMED_INSIDE = "or inside one at a row no timed point covers"


def _outside_note(spans: Sequence[str], entry_pc, untimed: Sequence[str]) -> str:
    at = f" at {entry_pc}" if entry_pc else ""
    there = (f" The selection left points inside a section untimed ({', '.join(untimed)}): a warp "
             f"waiting at one takes no stamp either." if untimed else "")
    return (f"no stamp after the entry{at}: these warps are where no stamp sees them, outside the "
            f"profiled sections ({', '.join(spans)}) or inside one at a row no timed point covers, "
            f"such as a loop with no wait in it; the capture recorded no pc.{there} A capture "
            f"without points.sections names the row")


def _groups(warps, pcs: dict, kinds: dict, texts: dict, sections: Sequence[str] = (),
            entry_pc=None, untimed: Sequence[str] = ()) -> List[dict]:
    """The stuck and spinning warps by where they are, largest group first.

    One location per group: in the wait, at or after it (``past_unknown``), or last seen at a
    stamp; keyed by pid alone, a warp in a wait and one past its post would share a group. The
    order never depends on the warps' order. With ``sections`` (B1, D2.5) a group with no stamp
    past the entry is ``outside_sections`` with no pc: rows outside every section take no stamp, and
    neither do rows inside one that no timed point covers, so the label names both."""
    pcs, kinds, texts = dict(pcs), dict(kinds), dict(texts)
    spans = [str(x) for x in sections or ()]
    at: Dict[Tuple, dict] = {}
    for info in warps:
        state = info.get("state")
        if state not in ("stuck", "progressing"):
            continue
        wi, last = info.get("waiting_in"), info.get("last")
        unsure = bool(wi and wi.get("past_unknown"))
        if wi is not None:
            key = (state, wi.get("pid"), "at_or_after" if unsure else "in")
        elif last is not None:
            key = (state, last.get("pid"), "last")
        else:
            # no stamp past the entry: its own key, never sharing an EXIT stamp's label
            key = (state, None, "none")
        if key[1] is not None and key[1] not in pcs:
            # a group keyed by an EXIT: name it by its row
            pcs[key[1]] = (last or {}).get("pc")
            kinds[key[1]] = "exit"
            texts[key[1]] = "EXIT"
        grp = at.setdefault(key, {"state": state, "pid": key[1],
                                  "pc": pcs.get(key[1]),
                                  "kind": kinds.get(key[1]),
                                  "text": texts.get(key[1]),
                                  "in_wait": wi is not None,
                                  # the headline says "at or after"
                                  **({"past_unknown": True} if unsure else {}),
                                  "warps": 0, "lanes_launched": 0,
                                  "lanes_left": 0, "left_exits": [],
                                  **(_outside(spans, entry_pc, untimed)
                                     if spans and key[2] == "none" else {})})
        grp["warps"] += 1
        # the lanes that left, and where: the rest hang
        ln = info.get("lanes") or {}
        grp["lanes_launched"] += ln.get("launched") or 0
        grp["lanes_left"] += ln.get("left") or 0
        for x in ln.get("exits") or ():
            if x.get("pc") not in grp["left_exits"]:
                grp["left_exits"].append(x.get("pc"))
    return sorted(at.values(),
                  key=lambda g: (-g["warps"], g["pc"] or "", g["state"], 0 if g["in_wait"]
                                 and not g.get("past_unknown") else 1 if g["in_wait"] else 2, -1
                                 if g["pid"] is None else g["pid"]))


def _outside(spans: List[str], entry_pc, untimed: Sequence[str] = ()) -> dict:
    """The group words for warps with no stamp past the entry in a sectioned capture. The record
    cannot tell them from warps inside a section at rows no timed point covers, so the words say
    both, and name the untimed points when the selection left some."""
    where = f"{OUTSIDE_SECTIONS} ({', '.join(spans)}), {UNTIMED_INSIDE}"
    if untimed:
        where += f" (untimed points: {', '.join(untimed)})"
    return {"outside_sections": True, "where": where, "sections": list(spans),
            **({"untimed": list(untimed)} if untimed else {}),
            "last_stamp": {"kind": "entry", "pc": entry_pc},
            "note": _outside_note(spans, entry_pc, untimed)}


def _host_wait(rec: dict, layout: HangLayout, host: int, waiting, e: int,
               pcs: dict, kinds: dict, texts: dict):
    """D2.4: the newest pending pre is span ``waiting[0]``'s, which starts on wait ``host``'s
    row -> ``((pid, since_cy), note)``.

    The warp is in the wait only when the wait's post is placed at every site (proof, not plan:
    a peeled mbarrier wait has a post per exit), so a warp past it would have stored it; else it
    stays in the span and the note says why. Its arrival is the wait's pre only when that pre is
    this pass's (no post after it): in a loop an earlier pass's pre would misdate it."""
    span, s_at = waiting
    pre_slot, post_slot = layout.slots[host]
    h_pre, h_post = rec["clocks"][pre_slot], rec["clocks"][post_slot]
    q = next(p for p in layout.points if p.pid == host)
    # naming a point the newest stamp is not needs proof, not the plan's intent
    if _posts_placed(layout, q, bool(h_post), texts[host]) is not True:
        return waiting, (f"the {kinds[host]} at {pcs[host]} this {kinds[span]} starts on has no "
                         f"post stamp on every way out of it, so the record cannot tell a warp "
                         f"blocked in it from one past it")
    if h_pre and not (h_post and _rel(h_post, e) > _rel(h_pre, e)):
        return (host, _rel(h_pre, e)), None
    if not h_pre:
        why = "the wait has no pre stamp of its own there"
    else:
        why = (f"not the wait's own pre ({_rel(h_pre, e)} cy), which is from an earlier pass (the "
               f"wait's post, {_rel(h_post, e)} cy, came after it)")
    return (host, s_at), f"since the {kinds[span]}'s pre stamp: {why}"


def _held_in_a_wait(warp: dict) -> bool:
    """Is a stuck warp proven to stand in a wait? Its pending pre is a wait's own (a bracket or a
    SASS block's pre is not: a loop inside one, its points left out by the budget, stores nothing
    while the warp spins), and the warp cannot be past or away from it (``past_unknown``: a post
    not placed everywhere, or :func:`_leaves_before_its_try`)."""
    wi = warp.get("waiting_in")
    return bool(wi) and wi.get("kind") in WAIT_KINDS and not wi.get("past_unknown")


def _leaves_before_its_try(q, facts) -> bool:
    """Can a warp leave mbarrier wait ``q``'s span before its TRYWAIT, past the wait's pre and with
    no post? An inline spin loop's pre sits at the loop's head (its back edge's target), and a
    branch in the rows before the try that tests the back edge's predicate (the span's last
    TRYWAIT) may leave the span, so the warp is elsewhere with the pre pending. With every point
    stamped, the point it reached says so; one the budget left out says nothing. A peeled try's post sits on both its ways out, which
    ``_posts_placed`` proves. True where the rows cannot be read."""
    if q.kind != "mbar_wait" or not q.span or getattr(q, "post_rows", ()):
        return False
    head, back = q.span
    tries = [r for r in range(head, back + 1) if ".TRYWAIT" in facts.texts[r]]
    if tries and tries[-1] == head:
        return False                    # the loop starts on its try, or a lone try
    cfg, roots = getattr(facts, "cfg", None), getattr(facts, "roots", None)
    if not tries or getattr(cfg, "raw_succ", None) is None or roots is None:
        return True
    from ..points import _falls_straight_into
    return not _falls_straight_into(cfg, head, tries[-1], roots)


def analyze(final: List[dict], live: List[List[dict]], layout: HangLayout,
            facts, finished: bool = False) -> dict:
    """The verdict per warp and for the launch. ``final``: the records after the kill (or of a
    finished run); ``live``: each live read's records, oldest first; ``finished``: the launch
    returned, so every warp that entered is done.

    A warp left when every lane it launched is in its lanes words (its exit id cannot say so:
    lanes that diverged away are not in the EXIT's vote). Otherwise the last interval between
    live reads decides: a warp still storing is running, one that stopped is stuck."""
    pcs = {q.pid: facts.origin(q.row) for q in layout.points}
    texts = {q.pid: facts.texts[q.row] for q in layout.points}
    kinds = {q.pid: q.kind for q in layout.points}
    point_at = {q.pid: q for q in layout.points}
    # D2.4: a span starting on a wait's row keeps its own pre beside the wait's; a warp blocked
    # at the row fired both, in either order, and is in the wait. host_of[span] = wait
    wait_at = {q.row: q.pid for q in layout.points if q.kind in WAIT_KINDS}
    host_of = {q.pid: wait_at[q.span[0]] for q in layout.points
               if q.kind in SPAN_KINDS and q.span and q.span[0] in wait_at}
    omitted = tuple(getattr(layout, "omitted", ()) or ())
    leaky = ({q.pid for q in layout.points if _leaves_before_its_try(q, facts)} if omitted
             else set())
    states: Dict[str, int] = {}
    warps = []
    for w, rec in enumerate(final):
        moved = (len(live) >= 2 and live[-2][w] != live[-1][w])
        entered = bool(rec["flags"] & FLAG_ENTERED)
        if not entered:
            state = "never_started"
        elif finished or _all_left(rec, _need(rec, w, layout)):
            state = "exited"
        elif moved:
            state = "progressing"
        else:
            state = "stuck"
        states[state] = states.get(state, 0) + 1
        info = {"slot": w, "state": state}
        ln = lanes(rec, layout, facts, w) if entered else None
        if ln is not None:
            info["lanes"] = ln
        if state in ("stuck", "progressing"):
            if ln["left"]:
                ln["text"] = (f"{ln['left']} of {ln['launched']} lanes left through "
                              f"{_exits_text([x['pc'] for x in ln['exits']])}")
            e = rec["clocks"][ENTRY_SLOT]
            last, last_at = None, -1
            waiting = None
            for q in layout.points:
                sl = layout.slots[q.pid]
                vals = [rec["clocks"][s] for s in sl]
                for s, v in zip(sl, vals):
                    if v and _rel(v, e) > last_at:
                        last, last_at = (q.pid, "pre" if len(sl) == 2 and s == sl[0]
                                         else "post" if len(sl) == 2 else "one"), _rel(v, e)
                if len(sl) == 2:
                    pre, post = vals
                    if pre and (not post or _rel(pre, e) > _rel(post, e)):
                        if waiting is None or _rel(pre, e) > waiting[1]:
                            waiting = (q.pid, _rel(pre, e))
            for x, sl in layout.exit_slot.items():
                v = rec["clocks"][sl]
                if v and _rel(v, e) > last_at:
                    # some lanes left through this EXIT (a non-uniform one)
                    last, last_at = (("exit", x), "exit"), _rel(v, e)
            if waiting is not None and last != (waiting[0], "pre"):
                # the warp stamped something after this pre, so it left that wait: a blocked
                # warp takes no stamp
                waiting = None
            note = None
            if waiting is not None and waiting[0] in host_of:
                # the newest pending pre is a span's starting on a wait (_host_wait)
                waiting, note = _host_wait(rec, layout, host_of[waiting[0]],
                                           waiting, e, pcs, kinds, texts)
            unsure = False
            if waiting is not None:
                # A wait with no post (a lone BSYNC, or one a reuse window refused) is where the
                # warp was last seen, not where it is: only proof (the build's word, or a post
                # that fired) asserts the wait.
                q = point_at[waiting[0]]
                sl = layout.slots[q.pid]
                fired = len(sl) == 2 and bool(rec["clocks"][sl[1]])
                placed = _posts_placed(layout, q, fired, texts[q.pid])
                if placed is not True:
                    unsure = True
                    note = add_note(note, _no_post_note(
                        kinds[q.pid], texts[q.pid], q.row, pcs[q.pid], placed,
                        len(getattr(q, "post_rows", ()) or ()) > 1))
                if q.pid in leaky:
                    unsure = True
                    note = add_note(note, f"the spin loop at {pcs[q.pid]} has a way out before its "
                                          f"try, so with points the read-back budget left out the "
                                          f"warp may have left it with the wait's pre pending")
            if last is not None and last[1] == "exit":
                x = last[0][1]
                info["last"] = {"pid": layout.exit_pids.get(x), "stamp": "exit",
                                "at_cy": last_at, "pc": facts.origin(x), "kind": "exit",
                                # 0 at a conditional EXIT whose operand kept them in
                                "lanes": _n(rec["left"][layout.exit_rows.index(x)])}
                last = (layout.exit_pids.get(x), "exit")
            elif last is not None:
                info["last"] = {"pid": last[0], "stamp": last[1], "at_cy": last_at,
                                "pc": pcs[last[0]], "kind": kinds[last[0]]}
            if waiting is not None:
                info["waiting_in"] = {"pid": waiting[0], "since_cy": waiting[1],
                                      "pc": pcs[waiting[0]], "kind": kinds[waiting[0]],
                                      "text": texts[waiting[0]],
                                      **({"past_unknown": True} if unsure else {}),
                                      **({"note": note} if note else {})}
        warps.append(info)
    groups = _groups(warps, pcs, kinds, texts, sections=section_texts(layout),
                     entry_pc=facts.origin(0) if layout.entry_pid is not None
                     else None, untimed=untimed_texts(layout, pcs))
    live_n = len(live)
    if states.get("stuck") and not states.get("progressing"):
        verdict = "deadlock"
    elif states.get("progressing") and not states.get("stuck"):
        verdict = "livelock"
    elif states.get("progressing") and states.get("stuck"):
        verdict = "deadlock+livelock"
    elif states.get("stuck") or states.get("progressing"):
        verdict = "hang"
    elif not final:
        verdict = "empty"
    else:
        # every started warp left, lane by lane: complete only if the launch returned
        verdict = "completed" if finished else "hang"
    if verdict in ("deadlock", "livelock", "deadlock+livelock") and live_n < 2:
        verdict = "hang"
    if omitted and verdict in ("deadlock", "deadlock+livelock") and any(
            w["state"] == "stuck" and (not _held_in_a_wait(w)
                                       or final[w["slot"]] != live[-1][w["slot"]])
            for w in warps):
        # a stuck warp not proven in a wait may be spinning through a point the budget left out,
        # which stores nothing: no proof of a deadlock. Nor
        # is one whose record after the kill is not the last live read's: it stamped after the
        # reads, so their sameness only says it took no kept point
        verdict = "hang"
    return {"verdict": verdict, "states": states, "groups": groups,
            "warps": warps, "live_reads": live_n,
            "uncounted_exits": [{"pc": facts.origin(x), "why": why}
                                for x, why in sorted(layout.uncounted.items())],
            **({"omitted": list(omitted)} if omitted else {})}


def untimed_texts(layout: HangLayout, pcs: dict) -> List[str]:
    """The pcs inside the sections where a waiting warp takes no stamp: untimed points, and
    points whose first stamp could not be placed."""
    if not getattr(layout, "sections", ()):
        return []
    out = list(getattr(layout, "sections_untimed", ()) or ())
    for q in layout.points:
        if {"pre", "one"} & set(layout.lost.get(q.pid, ())) and pcs.get(q.pid) not in out:
            out.append(pcs.get(q.pid))
    return [str(x) for x in out if x]


def section_texts(layout: HangLayout) -> List[str]:
    """``layout.sections`` as ``first-last`` pc texts (``0x120-0x180``)."""
    return [f"{a}-{b}" for a, b in getattr(layout, "sections", ()) or ()]


def _fault_states(an: dict) -> None:
    """A fault is read once, so no live read told stuck apart: "stuck" becomes "in_flight"."""
    st = an.get("states") or {}
    if "stuck" in st:
        st["in_flight"] = st.get("in_flight", 0) + st.pop("stuck")
    for g in list(an.get("groups") or []) + list(an.get("warps") or []):
        if isinstance(g, dict) and g.get("state") == "stuck":
            g["state"] = "in_flight"


def not_captured_text(nc: dict) -> str:
    """The warps a narrowed build did not record, as the headline and the views say it: never
    in words that read as "did not finish"."""
    lo, hi = nc["ctas"]
    w = nc["warps"]
    ctas = f"CTA {lo}" if lo == hi else f"CTAs {lo}..{hi}"
    return (f"the {w} {'warp' if w == 1 else 'warps'} of {ctas} "
            f"{'was' if w == 1 else 'were'} not recorded (the read-back budget)")


def headline(an: dict, not_captured: Optional[dict] = None) -> str:
    """One sentence for the pane and the run strip. ``not_captured``: the CTAs a narrowed build
    did not capture, whose warps no state here counts."""
    v, st = an["verdict"], an["states"]
    some = "recorded " if not_captured else ""
    tail = f"; {not_captured_text(not_captured)}" if not_captured else ""
    if v == "completed":
        x = st.get("exited", 0)
        if not_captured:
            # the launch returned, so every warp of the grid exited, the unrecorded ones too
            return (f"hang capture: the kernel finished, so all {not_captured['total_warps']} warps "
                    f"exited; {x} {'was' if x == 1 else 'were'} recorded{tail}")
        return f"hang capture: the kernel finished — {x} {'warp' if x == 1 else 'warps'} exited"
    if v == "empty":
        return "HANG: the launch ran past its watchdog, and the capture holds no record" + tail
    if v == "fault" and not an["groups"]:
        x, ns = st.get("exited", 0), st.get("never_started", 0)
        return (f"FAULTED: where each warp was when the kernel faulted: no {some}warp "
                f"was still running ({x} exited, {ns} never started){tail}")
    if not an["groups"] and not_captured:
        # every recorded warp left, so the hang is not in them: never "every warp has left"
        x, ns = st.get("exited", 0), st.get("never_started", 0)
        return (f"HANG: the launch ran past its watchdog, yet every recorded warp that started "
                f"has left, lane by lane ({x} exited"
                + (f", {ns} never started" if ns else "")
                + f"); {not_captured_text(not_captured)}, so the hang may be among them. Fix: "
                  f"{not_captured['fix']}")
    if not an["groups"]:
        x, ns = st.get("exited", 0), st.get("never_started", 0)
        if ns:
            return (f"HANG: the launch ran past its watchdog, yet every warp that "
                    f"started has left, lane by lane ({x} exited); {ns} never "
                    f"started: a kernel that needs more time than the watchdog")
        return (f"HANG: the launch ran past its watchdog, yet every warp has left, "
                f"lane by lane ({x} exited): it ended as the watchdog fired")
    parts = []
    for g in an["groups"][:3]:
        where = (f"{g['kind']} at {g['pc']}" if g["pc"] else "before any stamp")
        if v == "fault" and not g["pc"]:
            verb = "last"
            where = (str(g.get("where") or OUTSIDE_SECTIONS) if g.get("outside_sections")
                     else "before any stamp")
        elif g.get("outside_sections"):
            # no stamp past the entry in a sectioned capture: named plainly, no pc invented
            verb = "spinning" if g["state"] == "progressing" else "stuck"
            where = str(g.get("where") or OUTSIDE_SECTIONS)
        elif v == "fault":
            # no live reads after a fault: where the warp was, never "stuck"
            verb = ("at or after" if g.get("past_unknown")
                    else "in" if g["in_wait"] else "last at")
        elif g.get("past_unknown"):
            # a wait with no post stamp: the warp is at it or past it
            verb = ("spinning at or after" if g["state"] == "progressing" else "stuck at or after")
        else:
            verb = ("stuck in" if g["in_wait"] and g["state"] == "stuck"
                    else "spinning at" if g["state"] == "progressing" else "last at")
        s = f"{g['warps']} {'warp' if g['warps'] == 1 else 'warps'} {verb} {where}"
        if g.get("lanes_left"):
            s += (f", {g['lanes_left']} of their {g['lanes_launched']} lanes left "
                  f"through {_exits_text(g.get('left_exits') or [])}")
        parts.append(s)
    extra = []
    for k in ("exited", "never_started"):
        if st.get(k):
            extra.append(f"{st[k]} {k.replace('_', ' ')}")
    unc = [u["pc"] for u in an.get("uncounted_exits") or []]
    om = an.get("omitted") or []
    lead = ("FAULTED (where each warp was when the kernel faulted)" if v == "fault" else v.upper())
    return (f"{lead}: " + "; ".join(parts) + (f" ({', '.join(extra)})" if extra else "")
            + (f"; lanes that leave through {_exits_text(unc)} are not counted" if unc else "")
            # the points the budget left out (a fault's too: the warp may have been far past its
            # last stamp); the entry is a stamp, so a group "before any stamp" is past it too
            + ((f"; {len(om)} {'point was' if len(om) == 1 else 'points were'} not stamped (the "
                f"read-back budget), so "
                + ("a warp may have been well past the last stamp it took" if v == "fault"
                   else "a warp may be stuck or spinning past the last stamp it took"))
               if om else "")
            + tail)


#: the group note of a document too thin to re-read (``recheck``)
_THIN_NOTE = ("stored under older hang rules, with too few warp records to "
              "re-check this group: its warps are at this point or past it")


def _stored_word(p) -> Optional[bool]:
    """``_posts_placed`` for a stored point: its ``stored`` / ``lost`` roles, else False for a
    control-flow waiter, else None (a fired post proves nothing without the number of ways
    out)."""
    if not isinstance(p, dict):
        return None
    st = p.get("stored")
    if isinstance(st, list):
        return "post" in st and "post" not in (p.get("lost") or [])
    if p.get("kind") not in SPAN_KINDS and _root(p.get("text") or "") in _CF_ROOTS:
        return False
    return None


def recheck(doc: dict) -> dict:
    """A stored hang document re-read under today's ``RULES``, in place.

    A document keeps each warp's words and each point's placement, not the live reads, so the
    analysis's two rules are re-applied on what it holds: a warp is in a wait only on the
    build's word that the wait's post is placed, and the groups and headline are rebuilt from
    the warps. A document too thin or malformed to re-read claims no more than "at or after"
    (``hedge_text``) and still loads; ``hang.reread`` says what changed."""
    hs = doc.get("hang") if isinstance(doc, dict) else None
    if not isinstance(hs, dict):
        return doc
    if isinstance(hs.get("rules"), int) and hs["rules"] >= RULES:
        return doc
    try:
        parts = _reread(doc, hs)
    except (AttributeError, KeyError, TypeError, ValueError):
        # malformed past reading: it still loads and claims nothing
        parts = _hedge_groups(doc, hs)
    if parts:
        hs["reread"] = ("This capture was stored under older hang rules: "
                        + "; ".join(parts) + ".")
    hs["rules"] = RULES
    return doc


def _reread(doc: dict, hs: dict) -> List[str]:
    """``recheck`` on a document of older rules. -> what changed."""
    body = {p.get("id"): p for p in doc.get("points") or []
            if isinstance(p, dict) and p.get("kind") not in ("entry", "exit")}
    warps = [w for w in doc.get("warps") or [] if isinstance(w, dict)]
    hedged = _hedge_warps(warps, body)
    states = hs.get("states") if isinstance(hs.get("states"), dict) else {}
    stored = hs.get("groups") if isinstance(hs.get("groups"), list) else []
    counts = {s: sum(1 for w in warps if w.get("hang_state") == s)
              for s in ("stuck", "progressing")}
    grouped = [g.get("warps") if isinstance(g, dict) else None for g in stored]
    full = (isinstance(hs.get("verdict"), str)
            and all(counts[s] == states.get(s, 0) for s in counts)
            and all(isinstance(n, int) for n in grouped) and sum(counts.values()) == sum(grouped))
    if not full:
        parts = _hedge_groups(doc, hs)
    else:
        groups = _groups([{"state": w.get("hang_state"), "waiting_in": w.get("waiting_in"),
                           "last": w.get("last"), "lanes": w.get("lanes")} for w in warps],
                         {i: p.get("pc") for i, p in body.items()},
                         {i: p.get("kind") for i, p in body.items()},
                         {i: p.get("text") for i, p in body.items()},
                         sections=[s for s in hs.get("sections") or () if isinstance(s, str)],
                         entry_pc=next((p.get("pc") for p in doc.get("points") or []
                                        if isinstance(p, dict) and p.get("kind") == "entry"),
                                       None),
                         untimed=[s for s in hs.get("sections_untimed") or ()
                                  if isinstance(s, str)])
        nc = hs.get("not_captured")
        omitted = [s for s in hs.get("omitted") or () if isinstance(s, str)]
        head = headline({"verdict": hs["verdict"], "states": states, "groups": groups,
                         "uncounted_exits": hs.get("uncounted_exits") or [],
                         **({"omitted": omitted} if omitted else {})},
                        not_captured=nc if isinstance(nc, dict) else None)
        parts = (["its groups are rebuilt from each warp's record, one "
                  "location each"] if groups != stored else [])
        hs["groups"] = groups
        _set_headline(doc, head)
    if hedged:
        parts.append(f"{hedged} {'warp' if hedged == 1 else 'warps'} at a wait no post stamp is "
                     f"proven for {'reads' if hedged == 1 else 'read'} at or after it")
    return parts


def _hedge_groups(doc: dict, hs: dict) -> List[str]:
    """A document too thin to re-read: no group claims more than at or after, with a note, and
    the headline is hedged the same way -> what changed."""
    thin = 0
    for g in hs.get("groups") if isinstance(hs.get("groups"), list) else ():
        if isinstance(g, dict) and g.get("in_wait") and not g.get("past_unknown"):
            g["past_unknown"] = True
            note = g.get("note")
            g["note"] = add_note(note if isinstance(note, str) else None, _THIN_NOTE)
            thin += 1
    s = doc.get("summary")
    _set_headline(doc, hedge_text(str((s.get("headline") if isinstance(s, dict) else None) or "")))
    return (["it keeps too few warp records to re-check its groups, so none "
             "claims more than at or after"] if thin else [])


def _set_headline(doc: dict, head: str) -> None:
    if isinstance(doc.get("summary"), dict):
        doc["summary"]["headline"] = head
    else:
        doc["summary"] = {"headline": head}


def _hedge_warps(warps: List[dict], body: dict) -> int:
    """``recheck``'s first rule: a stored warp is in a wait only on the build's word that its
    post is placed -> how many warps it hedged."""
    hedged = 0
    for w in warps:
        wi = w.get("waiting_in")
        if not isinstance(wi, dict) or wi.get("past_unknown"):
            continue
        p = body.get(wi.get("pid"))
        placed = _stored_word(p)
        if placed is True:
            continue
        q = p or wi
        posts = (list(p.get("stored") or []) + list(p.get("lost") or [])) if p else []
        wi["past_unknown"] = True
        wi["note"] = add_note(wi.get("note"), _no_post_note(
            q.get("kind"), q.get("text"), p.get("row") if p else None, q.get("pc"),
            placed, posts.count("post") > 1))
        hedged += 1
    return hedged


_STUCK_IN = re.compile(r"\b(\d+ warps?) stuck in ")
_SPINNING_AT = re.compile(r"\b(\d+ warps?) spinning at (?!or after )")


def hedge_text(text: str) -> str:
    """A hang headline with every asserted location read as "at or after"."""
    text = _STUCK_IN.sub(r"\1 stuck at or after ", text)
    return _SPINNING_AT.sub(r"\1 spinning at or after ", text)


def listed_headline(row: dict):
    """A run record's headline; a hang run of older ``RULES`` has no document here to re-read,
    so its claims are hedged."""
    h = row.get("headline")
    if (row.get("capture_mode") == "hang" and isinstance(h, str)
        and not (isinstance(row.get("hang_rules"), int) and row["hang_rules"] >= RULES)):
        return hedge_text(h)
    return h
