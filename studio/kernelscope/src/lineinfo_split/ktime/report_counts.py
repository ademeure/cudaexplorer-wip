"""A capture's counts (fired, unread, unfired, measured, timed), defined once and read
by the headline, the lens, the brief and the text report alike."""
from __future__ import annotations

from typing import Optional

# a capture's counts, defined once (the reply, the database and the headline used to
# disagree). Over the build's planned points (``summary.per_point``):
#   fired     some captured warp recorded a stamp: its word, a ring's or the log's kept firing
#   unread    a direct-log point with no kept firing that may still have fired (an overflowed
#             log, or an entry naming it or no point); never "never fired"
#   unfired   no warp recorded it ("never fired")
#   measured  a wait point with ``wait_cycles``
#   timed     a mark, bracket or SASS block with its number
# ``summary.counts`` (run_counts) is written in assemble and read by the headline, lens, brief
# and text report; older documents derive it (counts_of). ktime_db applies the same rules.
COUNT_KEYS = ("points_planned", "points_fired", "points_unread", "points_unfired",
              "waits_planned", "points_measured", "marks_named", "marks_timed",
              "blocks_named", "blocks_timed", "points_left_out", "log_unattributed")


def log_unattributed(logs) -> int:
    """Direct-log entries the decoder could give no point, over the warps' decoded logs."""
    return sum(1 for lg in logs or () if isinstance(lg, dict)
               for x in lg.get("samples") or ()
               if isinstance(x, dict) and x.get("error") and x.get("pid") is None)


def _unread(r: dict, anon: bool) -> bool:
    return (not r.get("fired") and r.get("loop_capture") == "log"
            and bool(r.get("ring_wrapped") or r.get("log_unpaired") or anon))


def unread_ids(per_point, anon: bool = False) -> list:
    """Direct-log points with no kept firing that may have fired (``anon``: an entry has no
    point)."""
    return [r.get("id") for r in per_point or () if isinstance(r, dict) and _unread(r, anon)]


def unfired_ids(per_point, anon: bool = False) -> list:
    """The points no captured warp recorded ("never fired")."""
    return [r.get("id") for r in per_point or ()
            if isinstance(r, dict) and not r.get("fired") and not _unread(r, anon)]


def run_counts(per_point, marks=None, blocks=None, left_out=None,
               unattributed: Optional[int] = None) -> dict:
    """``summary.counts`` by the rules above, from per-point rows, named marks and blocks, the
    left-out points and the log's unattributed entries (0 on a clean log, None without a log,
    so the key is left out only when unknowable)."""
    rows = [r for r in per_point or () if isinstance(r, dict)]
    anon = bool(unattributed)
    out = {"points_planned": len(rows),
           "points_fired": sum(1 for r in rows if r.get("fired")),
           "points_unread": len(unread_ids(rows, anon)),
           "points_unfired": len(unfired_ids(rows, anon)),
           "waits_planned": sum(1 for r in rows if r.get("kind") in WAIT_KINDS),
           "points_measured": sum(1 for r in rows if "wait_cycles" in r)}
    if marks:
        out["marks_named"] = len(marks)
        out["marks_timed"] = sum(1 for m in marks if isinstance(m, dict) and m.get("timed"))
    if blocks:
        out["blocks_named"] = len(blocks)
        out["blocks_timed"] = sum(1 for b in blocks if isinstance(b, dict) and b.get("cycles"))
    if left_out is not None:
        out["points_left_out"] = len(left_out)
    if unattributed is not None:
        out["log_unattributed"] = int(unattributed)
    return out


def _warp_states(doc: dict) -> Optional[tuple]:
    """``(fired, unread, unfired)`` point ids of a document without per-point rows, from its
    warps (ktime_activity.warp_life; ktime_warps.log_unread's rule for unread). None without
    points or warps."""
    from .. import ktime_activity as A, ktime_warps as KW
    specs = A.compile_points(doc)
    warps = A.warps_of(doc)
    if not specs or not warps:
        return None
    fired = set()
    for w in warps:
        _lo, _hi, _w, pos = A.warp_life(w, specs, positions=True)
        fired.update(p[0] for p in pos)
    unread = KW.log_unread(doc, specs, fired)
    gone = fired | set(unread)
    return ([sp.pid for sp in specs if sp.pid in fired], unread,
            [sp.pid for sp in specs if sp.pid not in gone])


def point_states(doc: dict) -> tuple:
    """``(unfired, unread)`` as every surface names them: from ``summary.per_point``, else from
    the warps."""
    s = doc.get("summary") if isinstance(doc, dict) else None
    per = s.get("per_point") if isinstance(s, dict) else None
    if isinstance(per, list) and per:
        anon = bool((counts_of(doc) or {}).get("log_unattributed"))
        return unfired_ids(per, anon), unread_ids(per, anon)
    st = _warp_states(doc) if isinstance(doc, dict) else None
    return (st[2], st[1]) if st else ([], [])


def counts_of(doc: dict) -> Optional[dict]:
    """``summary.counts``, or for an older document the same record derived by the same rules
    (from warps when it has no per-point rows); None when it has neither."""
    s = doc.get("summary") if isinstance(doc, dict) else None
    if not isinstance(s, dict):
        return None
    c = s.get("counts")
    if isinstance(c, dict) and "points_planned" in c:
        return c
    per = s.get("per_point")
    st = None
    if not (isinstance(per, list) and per):
        st = _warp_states(doc)
        if st is None and not isinstance(per, list):
            return None
        per = []
    sel = s.get("selection") if isinstance(s.get("selection"), dict) else {}
    left = sel.get("left_out")
    logs = [w.get("log") for w in doc.get("warps") or () if isinstance(w, dict)]
    out = run_counts(per, s.get("marks") or None, s.get("sass_blocks") or None,
                     left if isinstance(left, list) else None,
                     log_unattributed(logs) if any(isinstance(lg, dict) for lg in logs)
                     else None)
    if st is not None:
        fired, unread, unfired = st
        out.update(points_planned=len(fired) + len(unread) + len(unfired),
                   points_fired=len(fired), points_unread=len(unread),
                   points_unfired=len(unfired))
    # A capture from an older build says every mark on a direct-log point "never fired", so its
    # timed count is not derivable: None, never a wrong number.
    logged = {r.get("id") for r in per if isinstance(r, dict)
              and r.get("loop_capture") == "log"}
    if st is not None:
        from .. import ktime_warps as KW
        logged |= {p.get("id") for p in doc.get("points") or ()
                   if isinstance(p, dict) and KW.log_of(p) is not None}
    if "marks_timed" in out and any(isinstance(m, dict) and not m.get("timed")
                                    and m.get("point") in logged
                                    for m in s.get("marks") or ()):
        out["marks_timed"] = None
    return out


def _n(c: dict, k: str) -> int:
    v = c.get(k)
    return v if isinstance(v, int) and not isinstance(v, bool) else 0


def counts_text(c) -> Optional[str]:
    """The counts in one line ("4 of 5 points fired; 1 of 1 wait point measured; 3 of 4 marks
    timed", empty parts left out); None without counts."""
    if not isinstance(c, dict) or "points_planned" not in c:
        return None
    parts = [f"{_n(c, 'points_fired')} of {_n(c, 'points_planned')} points fired"]
    if _n(c, "points_unread"):
        parts.append(f"{_n(c, 'points_unread')} more logged point(s) kept no firing "
                     "but may have fired")
    w = _n(c, "waits_planned")
    if w:
        parts.append(f"{_n(c, 'points_measured')} of {w} wait point"
                     f"{'' if w == 1 else 's'} measured")
    if "marks_named" in c and c.get("marks_timed") is None:
        parts.append(f"{_n(c, 'marks_named')} mark(s), marks timed: not derivable for "
                     "this older run (its logged marks predate their reader: ktime_query's "
                     "marks table has them)")
    elif "marks_named" in c:
        parts.append(f"{_n(c, 'marks_timed')} of {_n(c, 'marks_named')} mark"
                     f"{'' if _n(c, 'marks_named') == 1 else 's'} timed")
    if "blocks_named" in c:
        parts.append(f"{_n(c, 'blocks_timed')} of {_n(c, 'blocks_named')} SASS block"
                     f"{'' if _n(c, 'blocks_named') == 1 else 's'} timed")
    if _n(c, "points_left_out"):
        parts.append(f"{_n(c, 'points_left_out')} selected point(s) left out of the build")
    return "; ".join(parts)


def empty_headline(c: dict) -> str:
    """The headline when nothing leads: what it did capture, and "no measurable waits
    captured" only when no point fired."""
    fired, planned = _n(c, "points_fired"), _n(c, "points_planned")
    if not fired:
        return "no measurable waits captured"
    w = _n(c, "waits_planned")
    head = f"{fired} of {planned} points fired"
    if not w:
        return f"{head}; no wait point was planned"
    return (f"{head}; no wait measured ({_n(c, 'points_measured')} of {w} wait "
            f"point{'' if w == 1 else 's'})")


# a note naming only points this capture did not capture becomes a count (runs had
# hundreds of caveats about producers never captured).
def split_warnings(doc: dict) -> tuple:
    """``(kept, dropped)``: a warning is dropped (counted, not listed) when it names a left-out
    point and no captured one; anything naming nothing, a captured point or a forced point
    is kept, as is everything when no left-out points are recorded. ``dropped``:
    [(text, code)]."""
    from .model import code_warning
    warnings = [w for w in (doc.get("warnings") or []) if w]
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    sel = s.get("selection") if isinstance(s.get("selection"), dict) else {}
    left = [r for r in (sel.get("left_out") or []) if isinstance(r, dict)]
    cap = (doc.get("instrumentation_plan") or {}).get("capture") if isinstance(
        doc.get("instrumentation_plan"), dict) else None
    disp = cap.get("dispositions") if isinstance(cap, dict) else None
    if isinstance(disp, list):
        left += [d for d in disp if isinstance(d, dict) and d.get("disposition") == "omitted"]
    if not left:
        return list(warnings), []
    forced = {r.get("pid") for r in (sel.get("forced") or []) if isinstance(r, dict)}
    if isinstance(disp, list):
        forced |= {d.get("pid") for d in disp if isinstance(d, dict) and d.get("forced")}
    forced_rows = {r.get("row") for r in left if r.get("pid") in forced}
    per = [r for r in (s.get("per_point") or []) if isinstance(r, dict)]
    got_pids = {r.get("id") for r in per}
    got_rows = {p.get("row") for p in (doc.get("points") or [])
                if isinstance(p, dict) and p.get("id") in got_pids}
    off_pids = {r.get("pid") for r in left} - got_pids
    off_rows = {r.get("row") for r in left if r.get("row") is not None} - got_rows
    kept, dropped = [], []
    for w in warnings:
        text = w.get("text") if isinstance(w, dict) else str(w)
        cw = code_warning(text, **({k: w.get(k) for k in ("pids", "rows")
                                    if isinstance(w, dict) and w.get(k)}))
        pids, rows = set(cw.pids or ()), set(cw.rows or ())
        if (pids & forced) or (rows & forced_rows):
            off = False
        elif pids:
            off = bool(pids & off_pids) and not (pids & got_pids) and not (rows & got_rows)
        elif rows:
            off = bool(rows & off_rows) and not (rows & got_rows)
        else:
            off = False
        if off:
            dropped.append((text, cw.code))
        else:
            kept.append(w)
    return kept, dropped


def dropped_note(dropped: list) -> Optional[str]:
    """The one caveat counting :func:`split_warnings`' dropped warnings by code."""
    if not dropped:
        return None
    by: dict = {}
    for _t, code in dropped:
        by[code] = by.get(code, 0) + 1
    codes = ", ".join(f"{k} x{v}" for k, v in sorted(by.items(), key=lambda kv: (-kv[1], kv[0])))
    return (f"{len(dropped)} note(s) name only points this run did not capture "
            f"({codes}): the left-out points are counted above, and ktime_get's "
            "ktime.warnings has every note")


# Kinds that can measure a wait (ktimeline.js WAIT_KINDS): the coverage denominator.
WAIT_KINDS = ("sb_wait", "mbar_wait", "bar")
