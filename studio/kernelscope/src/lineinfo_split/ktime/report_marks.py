"""Marks and brackets in the ktime report: each named instant's arrival, each bracket's
cycles, and the intervals between marks in one consistent frame."""
from __future__ import annotations

from typing import Optional

from .merge import rel
from .model import BRACKET, MARK, pre_pid
from .report_counts import log_unattributed
from .report_stats import _const, _stats, block_stats

# The request fields a mark echoes into ``summary.marks[]`` unchanged.
MARK_ECHO = ("source", "id", "status", "note", "origin")


def mark_stats(vals: list) -> dict:
    """A mark's arrival (or an interval) over the warps: {n, med, p5, p95, min, max}."""
    out = _stats(vals)
    out["min"] = min(vals)
    return out


def mark_summary(recs: list, cols: dict, info: dict) -> tuple:
    """``(summary.marks, summary.mark_intervals)``.

    ``recs``: the plan's per-mark records (``selection["marks"]``) in request order, with the
    echo fields. A mark's ``host`` is the kind of point whose stamp it names; a bracket's is
    the wait on its first row, and ``shares_arrival`` says its entry stamp is that wait's.
    ``cols[pid]``: per-warp words, entry-relative in their launch (``first``: the stamp a mark
    names; ``post``: a pair's post; ``first_aligned``: ``first`` in shard 0's frame), built
    by ``mark_columns``. ``info[pid]``: {"shard", "const", "scope"}.

    Every requested mark gets an entry, timed or ``timed: false`` with ``why``. A mark's
    number is ``arrival`` (stamp minus the warp's entry stamp, always its own launch's); a
    bracket's is ``cycles`` (post - pre - const, as for a SASS block).

    ``mark_intervals``: timed marks ordered by median arrival in one frame (their launch if
    all share one, else shard 0's aligned frame), one entry per consecutive pair: {from, to,
    cycles, n, same_launch}, each value one warp's difference. Across launches the value
    carries the anchor drift (``same_launch: false``). A pair whose median difference is
    negative is reported reversed, so no interval is negative; one with a loop mark says
    ``scope: "last_firing"``."""
    out, arrivals = [], []
    for rec in recs or ():
        m = {"name": rec["name"], "kind": rec["kind"],
             "source": rec.get("source") or "request"}
        for key in MARK_ECHO[1:]:
            if rec.get(key) is not None:
                m[key] = rec[key]
        for key in (("pc", "row", "host", "stamp") if rec["kind"] == MARK
                    else ("first_pc", "last_pc", "first_row", "last_row",
                          "rows", "same_as", "host", "shares_arrival")):
            if rec.get(key) is not None:
                m[key] = rec[key]
        pid = rec.get("pid")
        m["point"] = pid
        c = cols.get(pid) if pid is not None else None
        inf = info.get(pid) or {}
        if not rec.get("timed"):
            m["timed"] = False
            m["why"] = rec.get("why") or "not timed"
        elif rec.get("counted"):
            # capture_mode counters: no shard times it; its sum and count are in counters
            m["counted"] = True
            m["slot"] = rec.get("slot")
        elif c is None:
            m["timed"] = False
            m["why"] = "no shard holds its point"
        elif rec["kind"] == MARK:
            first = c.get("first") or []
            vals = [v for v in first if v is not None]
            if vals:
                m["timed"] = True
                m["arrival"] = mark_stats(vals)
                arrivals.append((m, first, inf.get("shard")))
            else:
                m["timed"] = False
                m["why"] = _unread_why(inf) or "it never fired"
        else:
            pre, post = c.get("first") or [], c.get("post") or []
            const = inf.get("const") or 0
            vals = [max(0, rel(b, a) - const) for a, b in zip(pre, post)
                    if a is not None and b is not None]
            if vals:
                m["timed"] = True
                m["cycles"] = block_stats(vals)
                m["const"] = const
            else:
                m["timed"] = False
                m["why"] = (_unread_why(inf) or
                            (LOG_BAD_CLOCKS_WHY if inf.get("log_bad_clocks") else
                             "no warp fired both of its stamps"
                             if any(v is not None for v in post) else
                             "it never fired"))
        if m.get("timed"):
            ref = c.get("first") or []
            m["fired"] = sum(1 for v in ref if v is not None)
            m["warps"] = len(ref)
            m["shard"] = inf.get("shard")
            if inf.get("scope"):
                m["scope"] = inf["scope"]
        out.append(m)
    def aligned(m, own):
        # The mark's words in shard 0's frame (the merge's alignment).
        return (cols.get(m["point"]) or {}).get("first_aligned") or own

    # One frame orders the marks; ordering by own-launch arrivals while differencing in the
    # aligned frame once gave "B -> A: -50 cy" for A -> B.
    one_launch = len({s for _m, _c, s in arrivals}) <= 1

    def order_key(t):
        m, own, _s = t
        vals = [v for v in (own if one_launch else aligned(m, own))
                if v is not None]
        return mark_stats(vals)["med"]
    arrivals.sort(key=order_key)
    intervals = []
    for (ma, ca, sa), (mb, cb, sb) in zip(arrivals, arrivals[1:]):
        if sa != sb:
            # Two launches: each arrival is exact in its own, but the difference needs one
            # frame: shard 0's, where the merge aligned both.
            ca, cb = aligned(ma, ca), aligned(mb, cb)
        diffs = [b - a for a, b in zip(ca, cb)
                 if a is not None and b is not None]
        if diffs and mark_stats(diffs)["med"] < 0:
            # The median difference can disagree with the medians' order: take the direction
            # the differences give, so no interval is negative.
            ma, mb = mb, ma
            diffs = [-d for d in diffs]
        rec = {"from": ma["name"], "to": mb["name"], "n": len(diffs),
               "same_launch": sa == sb}
        if "last_firing" in (ma.get("scope"), mb.get("scope")):
            # A mark in a loop is its last firing, so the interval is too.
            rec["scope"] = "last_firing"
        if diffs:
            rec["cycles"] = mark_stats(diffs)
        intervals.append(rec)
    return out, intervals


# A logged mark with no kept firing that may have fired (worded as ktime_db's marks row).
LOG_UNREAD_WHY = ("the direct log kept none of its firings (a warp's log overflowed or "
                  "its entries did not pair): it may have fired")

# A logged bracket whose newest kept post reads before its pre: fired, but no cycles.
LOG_BAD_CLOCKS_WHY = ("its kept firings' post stamp reads before its pre (the decoder kept "
                      "them as firings with no cycles): warps[].log.samples has them")


def _unread_why(inf: dict) -> Optional[str]:
    """Why a logged mark has no number, never "it never fired" when it may have."""
    if not inf.get("log_unread"):
        return None
    err = inf.get("log_error")
    return LOG_UNREAD_WHY + (f" (first: {err})" if err else "")


def mark_raw_keys(shard_planned: list) -> tuple:
    """``(keys, index)`` for ``merge.merge_shards``: the slot-map keys of every point a
    mark names, and the measured shard holding most of those points outside the anchors
    (lowest on a tie, 0 if none), where an anchor mark takes its same-launch word."""
    keys, count = set(), {}
    for k, planned in enumerate(shard_planned):
        for pp in planned:
            pt = pp.point
            if not getattr(pt, "marks", ()):
                continue
            keys.update((pt.pid, pre_pid(pt.pid)))
            if not pt.anchor:
                count[k] = count.get(k, 0) + 1
    index = min(count, key=lambda k: (-count[k], k)) if count else 0
    return keys, index


def mark_columns(planned: list, merged: dict, ring_samples: dict,
                 n_warps: int, log_logs=None, log_logged=()) -> tuple:
    """``(cols, info)`` for :func:`mark_summary`, one entry per planned point.

    ``cols[pid]["first"]``: the stamp a mark names (a pair's pre, a single's only one) per
    warp, in the same launch as the warp's entry stamp (``merged["raw"]`` where kept).
    ``first_aligned``: the same in shard 0's frame. A loop point living only in a ring
    has no column: its last stored firing stands in. ``info[pid]``: {"shard", "const",
    "scope"}; an anchor's shard is the one the merge took its same-launch column from.

    A point the direct log holds writes no word of its own, so its newest kept
    firing stands in as a ring's does (``first``: its stamp, or the earlier of a pair whose
    post reads before its pre; ``post``: a good pair's post), matching ktime_db's rule.
    ``info[pid]["log_errors"]`` counts entries the decoder named; ``log_error`` words the
    first."""
    raw = merged.get("raw") or {}
    pts = merged.get("points") or {}
    rings = merged.get("rings") or {}
    raw_shard = merged.get("raw_shard")
    log_set = set(log_logged or ())
    log_full = any(isinstance(lg, dict) and lg.get("full") for lg in log_logs or ())
    log_anon = bool(log_unattributed(log_logs))
    cols, info = {}, {}
    for pp in planned:
        pt = pp.point
        pid = pt.pid
        pair = pp.home_pre is not None
        fk = pre_pid(pid) if pair else pid
        aligned = pts.get(fk)
        first = raw.get(fk)
        if first is None:
            first = aligned
        post = (raw.get(pid) if raw.get(pid) is not None
                else pts.get(pid)) if pair else None
        shard = (raw_shard if (pt.anchor and fk in raw
                               and raw_shard is not None) else pp.shard)
        if first is None and pp.smem_ring is not None:
            # The ring rides shard 0, whose frame is the aligned one.
            by_warp = ring_samples.get(pid) or {}
            first, post = [], ([] if pair else None)
            for w in range(n_warps):
                recs = by_warp.get(w) or []
                last = recs[-1] if recs else {}
                first.append(last.get("pre", last.get("stamp")))
                if pair:
                    post.append(last.get("post"))
            aligned, shard = first, 0
        elif first is None and pid in rings:
            # Immediate: the last stored firing is entry (count - 1) % entries. The merge
            # aligned ring words to shard 0; the arrival is the launch's own word
            # (``raw_words``), so an interval never mixes two frames.
            r = rings[pid]
            ent, words = int(r["entries"]), r["words"]
            own = r.get("raw_words")
            src = own if own is not None else words
            two = r["layout"] == "pre-post"
            first, post, aligned = [], ([] if two else None), []
            for w, c in enumerate(r["count"]):
                k = (int(c) - 1) % ent if c else None
                j = None if k is None else (2 * k if two else k)
                aligned.append(None if j is None else words[j][w])
                first.append(None if j is None else src[j][w])
                if two:
                    post.append(None if j is None else src[j + 1][w])
            shard = r.get("raw_shard", 0) if own is not None else 0
        log_errors, log_error, kept_any, bad_clocks = 0, None, False, 0
        if first is None and pid in log_set and log_logs:
            from .direct_log import _TIMING_ERRORS
            first, post = [], ([] if pair else None)
            for w in range(n_warps):
                lg = log_logs[w] if w < len(log_logs) else None
                mine = [x for x in (lg or {}).get("samples") or ()
                        if x.get("pid") == pid]
                kept = [x for x in mine
                        if "error" not in x or x["error"] in _TIMING_ERRORS]
                bad = [x for x in mine if x not in kept]
                log_errors += len(bad)
                if bad and log_error is None:
                    log_error = str(bad[0].get("error"))
                last = kept[-1] if kept else {}
                kept_any = kept_any or bool(kept)
                bad_clocks += bool(last) and "error" in last
                if "stamp" in last:
                    first.append(last["stamp"])
                elif "pre" in last:
                    timing = "error" in last
                    first.append(min(last["pre"], last["post"]) if timing
                                 else last["pre"])
                else:
                    first.append(None)
                if pair:
                    post.append(last.get("post") if last and "error" not in last
                                else None)
            # One shard: the log's frame is the launch's own.
            aligned, shard = first, pp.shard
        cols[pid] = {"first": first, "post": post,
                     "first_aligned": aligned}
        # No kept firing, and a warp's log overflowed or the decoder named an entry of this
        # point or of none: it may have fired.
        unread = (pid in log_set and not kept_any
                  and bool(log_full or log_errors or log_anon))
        info[pid] = {"shard": shard, "const": _const(pp) if pair else None,
                     "scope": ("last_firing" if pt.loop_header is not None
                               else None),
                     **({"log_unread": True} if unread else {}),
                     **({"log_errors": log_errors, "log_error": log_error}
                        if log_errors else {}),
                     **({"log_bad_clocks": bad_clocks} if bad_clocks else {})}
    return cols, info


def marks_headline(marks: list) -> str:
    """The headline of a marks-only capture: the largest bracket, else first -> last."""
    timed = [m for m in marks if m.get("timed")]
    if not timed:
        return "no mark was measured"
    brackets = [m for m in timed if m["kind"] == BRACKET]
    untimed = len(marks) - len(timed)
    tail = f" ({untimed} not timed)" if untimed else ""
    if brackets:
        b = max(brackets, key=lambda m: m["cycles"]["med"])
        c = b["cycles"]
        more = len(timed) - 1
        return (f"bracket \"{b['name']}\": median {c['med']} cy, min "
                f"{c['min']}, max {c['max']} over {c['n']} warps"
                + (f"; {more} more mark(s)" if more else "") + tail)
    ms = sorted(timed, key=lambda m: m["arrival"]["med"])
    a, z = ms[0], ms[-1]
    if a is z:
        return (f"mark \"{a['name']}\": median arrival "
                f"{a['arrival']['med']} cy after entry over "
                f"{a['arrival']['n']} warps" + tail)
    return (f"mark \"{a['name']}\" → \"{z['name']}\": "
            f"{z['arrival']['med'] - a['arrival']['med']} cy between the "
            f"median arrivals over {len(ms)} marks" + tail)
