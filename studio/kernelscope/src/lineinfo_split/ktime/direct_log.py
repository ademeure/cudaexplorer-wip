"""Direct capture phase 2: the per-warp firing log (docs/KTIME_PLAN.md D17).

With ``loops: "immediate"`` each warp keeps one counter shared by its loop points; every stamp
stores one u64 entry and bumps it, so a single's firing takes one entry, a pair's two, and three
with its producer stamp. This module reads the log back. The plan's
``direct.log`` record::

    {"K": int, "count_word": int, "base_word": int,
     "overflow": "ring" | "cap",            optional, default "ring"
     "points": [pid, ...],                  optional: the logged loop points
     "fallback": [{"pid": int, "why": str}] optional: loop points kept 'last'}

Word indices count into the warp's ``clocks`` list (record word META_WORDS + index).
``clocks[count_word]`` is how many entries the warp wrote, unclamped. Entry j is
``clocks[base_word + 2j]`` (lo32: the stamp) and the next word (hi32: the tag
``(point id + 1) | (role << 31)``, role 1 a pair's post; 0 empty; bit 30 instead marks a
wait's producer stamp, below). K is a power of two in
[16, 4096]. "ring" stores entry n at ``n & (K - 1)`` (the last K kept); "cap" at
``min(n, K - 1)`` (the first K-1 plus the last). With ``count`` > K, ``count - K`` entries are
lost in a gap: before the first kept entry (ring) or before the last (cap).

Pairs: a pair logs a pre and a post per firing in store order, not stamp order (a
deferred pre is stored after its post), but among the point's own entries a firing's two sit
side by side. SR_CLOCKLO never runs backwards, so the nearest adjacent pre-then-post by clock
pairs first over the whole run, and neither a gap nor one bad clock shifts other firings. A
pre whose neighbours both read before it takes one only when exactly one is left ("post
before pre"). Nothing pairs across the gap or within one role; what cannot pair is named. A
lone post is a re-entry that skipped the pre site, never a retry (the planner keeps waits
that can re-run without their pre out of the log). Per firing, wait = (post - pre) mod 2^32 -
const, floored at 0.

Producer entries (THE HELD PRODUCER STAMP, D17): a wait whose producer is stamped logs the
producer's clock as an entry tagged ``(point id + 1) | 1 << 30``, which its post site writes
right before the post's own entry, so the post (or a single's stamp) is the very next entry. A
producer entry is no sample. It gives the firing it precedes ``prod``, ``total = (post - prod)
mod 2^32 - total_const`` and, for a pair, ``hidden = total - wait`` (both floored at 0), as the
smem ring's samples carry them (report_stats.decode_smem_ring). One whose next entry is not
its point's post is named: its post was lost to the full log, or it has none.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

from .model import KtimeError

LOG_K_MIN = 16
LOG_K_MAX = 4096
OVERFLOW_RING, OVERFLOW_CAP = "ring", "cap"
# hi32 bit 31: set on a pair's post stamp, clear on a pre or a single. Bit 30: a wait's
# producer stamp (direct_rows.LOG_PROD_BIT).
POST_BIT = 1 << 31
PROD_BIT = 1 << 30
ROLE_PRE, ROLE_POST, ROLE_PROD = 0, 1, 2
OVERFLOWS = (OVERFLOW_RING, OVERFLOW_CAP)
# decode_warp's mark for a producer entry: no sample of its own.
_PROD = object()
_U32 = 1 << 32
_HALF = 1 << 31


def _rel(clock: int, base: int) -> int:
    return (clock - base) % _U32


def check_log(log: dict, n_clock_words: Optional[int] = None) -> dict:
    """The ``direct.log`` record validated -> {"K", "count_word", "base_word"} as ints. A
    malformed record refuses: an unreadable log is never read as zeros."""
    try:
        k = int(log["K"])
        cw = int(log["count_word"])
        bw = int(log["base_word"])
    except (KeyError, TypeError, ValueError) as exc:
        raise KtimeError("ktime_identity_gate",
                         f"direct.log record unreadable ({exc!r}): needs "
                         f"K, count_word and base_word") from None
    if k < LOG_K_MIN or k > LOG_K_MAX or k & (k - 1):
        raise KtimeError("ktime_identity_gate",
                         f"direct.log K={k}: must be a power of two in "
                         f"[{LOG_K_MIN}, {LOG_K_MAX}]")
    if cw < 0 or bw < 0:
        raise KtimeError("ktime_identity_gate",
                         f"direct.log words must be >= 0 (count_word={cw}, "
                         f"base_word={bw})")
    if bw <= cw < bw + 2 * k:
        raise KtimeError("ktime_identity_gate",
                         f"direct.log count_word {cw} lies inside the entries "
                         f"[{bw}, {bw + 2 * k})")
    if n_clock_words is not None:
        top = max(cw + 1, bw + 2 * k)
        if top > n_clock_words:
            raise KtimeError("ktime_identity_gate",
                             f"direct.log needs clock words up to {top}, the "
                             f"record holds {n_clock_words}")
    ov = log.get("overflow", OVERFLOW_RING)
    if ov is None:
        ov = OVERFLOW_RING
    if ov not in OVERFLOWS:
        raise KtimeError("ktime_identity_gate",
                         f"direct.log overflow {ov!r}: must be one of "
                         f"{', '.join(OVERFLOWS)}")
    return {"K": k, "count_word": cw, "base_word": bw, "overflow": ov}


def kept_entries(clocks: List[int], log: dict) -> Tuple[int, List[tuple]]:
    """-> ``(count, [(n, tag, clock), ...])``: the counter and the kept entries in time order
    (``n`` the 0-based firing index, raw tag and clock words)."""
    lg = check_log(log, len(clocks))
    k, bw = lg["K"], lg["base_word"]
    count = int(clocks[lg["count_word"]])
    out = []
    if count <= k:
        firings = [(n, n) for n in range(count)]
    elif lg["overflow"] == OVERFLOW_CAP:
        firings = [(n, n) for n in range(k - 1)] + [(count - 1, k - 1)]
    else:
        firings = [(n, n & (k - 1)) for n in range(count - k, count)]
    for n, j in firings:
        out.append((n, int(clocks[bw + 2 * j + 1]), int(clocks[bw + 2 * j])))
    return count, out


def decode_warp(clocks: List[int], log: dict, *, pairs: Iterable[int] = (),
                spans: Iterable[int] = (),
                known: Optional[Iterable[int]] = None,
                const_of: Optional[Dict[int, int]] = None,
                total_const_of: Optional[Dict[int, int]] = None,
                entry: Optional[int] = None, end: Optional[int] = None) -> dict:
    """One warp's log -> {"events", "dropped", "kept", "full", "samples"}. ``samples``: kept
    firings in time order, in the smem ring's sample shape (D14.7): a single
    ``{"seq", "pid", "stamp"}``, a pair ``{"seq", "seq_post", "pid", "pre", "post", "wait"}``,
    either with ``prod``, ``total`` (and a pair's ``hidden``) behind its producer's entry,
    and what the decoder will not guess with ``"error"`` (an empty entry, an unknown point,
    an unpaired pre, post or producer entry with its ``at`` clock, a post before its pre).

    ``seq`` counts over all the warp's loop points. Clocks are entry-relative when ``entry``
    is given and non-zero; then a sample past ``end`` (the warp's last exit stamp) is
    outside_lifetime's. ``pairs``: pair pids; ``known``: every logged pid (None: any);
    ``const_of``: wait constants; ``total_const_of``: producer-stamp constants (a point
    without one gets no total); ``spans``: pairs bracketing a row range (D2.3/D2.4)."""
    lg = check_log(log, len(clocks))
    k = lg["K"]
    spans = set(spans)
    pairs = set(pairs) | spans
    known = None if known is None else set(known)
    const_of = const_of or {}
    total_const_of = total_const_of or {}
    count, ents = kept_entries(clocks, log)
    full = count > k
    # The kept entries as segments (lo, hi, gap_before, gap_after): no pair crosses a gap.
    if not full:
        segs = [(0, len(ents), False, False)]
    elif lg["overflow"] == OVERFLOW_CAP:
        segs = [(0, k - 1, False, True), (k - 1, k, True, False)]
    else:
        segs = [(0, k, True, False)]

    def t_of(raw: int) -> int:
        return _rel(raw, entry) if entry else raw

    rows: List[tuple] = []  # (n, pid, role, raw clock)
    fixed: List[Optional[dict]] = []  # a sample settled by the tag alone
    for n, tag, clk in ents:
        v = tag & ~(POST_BIT | PROD_BIT)
        role = (ROLE_POST if tag & POST_BIT else ROLE_PROD if tag & PROD_BIT
                else ROLE_PRE)
        pid = v - 1 if v else None
        if pid is None:
            fixed.append({"seq": n, "tag": tag, "error": "empty entry"}
                         if tag else {"seq": n, "error": "empty entry"})
        elif known is not None and pid not in known:
            fixed.append({"seq": n, "tag": tag, "at": t_of(clk),
                          "error": "unknown point"})
        elif role == ROLE_PROD:
            fixed.append(_PROD)  # no sample: it joins the firing behind it (below)
        elif pid not in pairs:
            fixed.append({"seq": n, "pid": pid, "stamp": t_of(clk)}
                         if role == ROLE_PRE else
                         {"seq": n, "pid": pid, "at": t_of(clk), "role": "post",
                          "error": "a post stamp of a single point"})
        else:
            fixed.append(None)
        rows.append((n, pid, role, clk))

    def pair_rec(a: int, b: int) -> dict:
        """Pre entry ``a`` with post entry ``b`` (either order: a deferred pre follows)."""
        (na, pid, _ra, ca), (nb, _p, _rb, cb) = rows[a], rows[b]
        d = _rel(cb, ca)
        rec = {"seq": na, "seq_post": nb, "pid": pid,
               "pre": t_of(ca), "post": t_of(cb)}
        if d >= _HALF:
            rec["error"] = "post before pre"
        else:
            rec["wait"] = max(0, d - int(const_of.get(pid, 0)))
        return rec

    def lone(i: int, why: str) -> dict:
        n, pid, role, clk = rows[i]
        return {"seq": n, "pid": pid, "at": t_of(clk),
                "role": "post" if role == ROLE_POST else "pre", "error": why}

    def pair_own(own: List[int], gap_lo: bool, gap_hi: bool) -> Dict[int, Optional[dict]]:
        """One pair point's own entries in a segment, log order -> {index: sample} (None where
        the pair's sample sits at its earlier entry). Adjacent pre-then-post candidates pair
        nearest by clock first; a pre with only earlier-reading neighbours takes the one left
        if exactly one is ("post before pre"); the rest is named."""
        got: Dict[int, Optional[dict]] = {}
        used = set()

        def cands(x: int) -> List[int]:
            return [y for y in (x + 1, x - 1) if 0 <= y < len(own)
                    and own[y] not in used and rows[own[y]][2] == ROLE_POST]

        def take(x: int, y: int) -> None:
            a, b = own[x], own[y]
            got[min(a, b)], got[max(a, b)] = pair_rec(a, b), None
            used.update((a, b))
        edges = []
        for x, a in enumerate(own):
            if rows[a][2] != ROLE_PRE:
                continue
            for y in cands(x):
                d = _rel(rows[own[y]][3], rows[a][3])
                if d < _HALF:
                    edges.append((d, min(x, y), x, y))
        for _d, _lo, x, y in sorted(edges):
            if own[x] not in used and own[y] not in used:
                take(x, y)
        more = True
        while more:
            more = False
            for x, a in enumerate(own):
                if a not in used and rows[a][2] == ROLE_PRE and len(cands(x)) == 1:
                    take(x, cands(x)[0])
                    more = True
        for x, i in enumerate(own):
            if i in used:
                continue
            if rows[i][2] == ROLE_POST:
                why = ("unpaired: its pre was dropped (the log was full)"
                       if gap_lo and x == 0 else "unpaired: no adjacent pre")
            else:
                why = ("unpaired: its post was dropped (the log was full)"
                       if gap_hi and x == len(own) - 1 else
                       "unpaired: no adjacent post")
            got[i] = lone(i, why)
        return got

    def with_prod(rec: dict, x: int) -> dict:
        """Firing ``rec`` with the producer entry ``x`` in front of its post: prod, total and
        a pair's hidden; as it is without a producer constant or with a timing error. A
        producer clock that reads after the post gives no total (never a wrapped
        4-billion-cycle one): the firing keeps its producer clock, which outside_lifetime checks,
        and is marked ``producer_after_wait``."""
        pid = rows[x][1]
        tc = total_const_of.get(pid)
        if tc is None or "error" in rec:
            return rec
        prod = t_of(rows[x][3])
        d = _rel(rec["post"] if "post" in rec else rec["stamp"], prod)
        if d >= _HALF:
            return dict(rec, prod=prod, producer_after_wait=True)
        total = max(0, d - int(tc))
        rec = dict(rec, prod=prod, total=total)
        if "wait" in rec:
            rec["hidden"] = max(0, total - rec["wait"])
        return rec

    out: List[dict] = []
    for lo, hi, gap_lo, gap_hi in segs:
        done: Dict[int, Optional[dict]] = {}
        by_pid: Dict[int, List[int]] = {}
        for x in range(lo, hi):
            if fixed[x] is None:
                by_pid.setdefault(rows[x][1], []).append(x)
        for pid in sorted(by_pid):
            done.update(pair_own(by_pid[pid], gap_lo, gap_hi))
        # A producer entry belongs to the entry right behind it when that is its point's post
        # (a pair's) or stamp (a single's), at the next counter value: keyed by that entry's n.
        prod_at: Dict[int, int] = {}
        for x in range(lo, hi):
            if fixed[x] is not _PROD:
                continue
            n, pid = rows[x][0], rows[x][1]
            want = ROLE_POST if pid in pairs else ROLE_PRE
            if (x + 1 < hi and rows[x + 1][0] == n + 1 and rows[x + 1][1] == pid
                    and rows[x + 1][2] == want and fixed[x + 1] is not _PROD):
                prod_at[n + 1] = x
            else:
                done[x] = {"seq": n, "pid": pid, "at": t_of(rows[x][3]), "role": "prod",
                           "error": ("unpaired: its post was dropped (the log was full)"
                                     if gap_hi and x == hi - 1 else
                                     "unpaired: no post behind it")}
        for x in range(lo, hi):
            rec = done.get(x) if fixed[x] is None or fixed[x] is _PROD else fixed[x]
            if rec is None:
                continue
            p = prod_at.get(rec.get("seq_post", rec.get("seq")))
            if p is not None and rec.get("pid") == rows[p][1]:
                rec = with_prod(rec, p)
            out.append(outside_lifetime(rec, end if entry else None))
    return {"events": count, "dropped": max(0, count - k), "kept": len(ents),
            "full": full, "overflow": lg["overflow"], "samples": out}


OUTSIDE = "outside its warp's lifetime"


def outside_lifetime(rec: dict, end: Optional[int]) -> dict:
    """A log or smem ring sample (report_stats.decode_smem_ring) with a stamp past ``end``, its
    warp's entry-relative lifetime (one before the entry wraps past it too), as the error
    sample ``{seq, pid, at, error}``: a stray store, never a firing. Any other sample,
    or one already named, is returned as it is."""
    if (end is None or rec.get("error") not in (None, *_TIMING_ERRORS)
            or not any(rec.get(k, 0) > end for k in ("stamp", "pre", "post", "prod"))):
        return rec
    keep = {k: rec[k] for k in ("seq", "seq_post", "tag", "pid", "segment") if k in rec}
    return dict(keep, at=rec.get("stamp", rec.get("pre", rec.get("post"))), error=OUTSIDE)


def point_samples(samples: List[dict], pid: int) -> List[dict]:
    """One point's good samples of one warp, in time order."""
    return [s for s in samples if s.get("pid") == pid and "error" not in s]


# The report.

def logged_points(log: dict, marked: Iterable[int],
                  loop_pids: Iterable[int]) -> Tuple[set, dict]:
    """-> ``(logged pids, {pid: why} kept 'last')``. The planner's marks are the logged set
    when present, else a ``points`` list, else every loop point not in ``fallback``; a loop
    point neither logged nor in ``fallback`` is 'last' for an unstated reason."""
    loop_pids = set(loop_pids)
    marked = set(marked)
    fb = {}
    for rec in log.get("fallback") or ():
        fb[int(rec["pid"])] = str(rec.get("why") or "the plan kept it 'last'")
    if marked:
        logged = marked
    elif isinstance(log.get("points"), (list, tuple)):
        logged = {int(p) for p in log["points"]}
    else:
        logged = loop_pids - set(fb)
    for pid in loop_pids - logged:
        fb.setdefault(pid, "the plan kept it 'last' (no reason given)")
    return logged, fb


def decode_warps(log: dict, warps: List[dict], *, pairs: Iterable[int],
                 spans: Iterable[int] = (),
                 known: Iterable[int], const_of: Dict[int, int],
                 entry_slot: Optional[int],
                 ends: Optional[List[Optional[int]]] = None,
                 total_const_of: Optional[Dict[int, int]] = None) -> List[Optional[dict]]:
    """Every warp record's log; None for a record the shard does not hold (all zero).
    ``ends``: per warp, its entry-relative lifetime (decode_warp's ``end``);
    ``total_const_of``: the producer-stamp constants (decode_warp's)."""
    out = []
    pairs, known, spans = set(pairs), set(known), set(spans)
    for w, wm in enumerate(warps):
        clocks = wm["clocks"]
        if not any(clocks):
            out.append(None)
            continue
        e = clocks[entry_slot] if entry_slot is not None else None
        out.append(decode_warp(clocks, log, pairs=pairs, spans=spans,
                               known=known,
                               const_of=const_of, total_const_of=total_const_of,
                               entry=e or None,
                               end=ends[w] if ends and w < len(ends) else None))
    return out


def _median(v: list):
    """The median of a sorted list (mean of the middle two on an even count; an int stays an
    int), computed as ktimeline.js does so the artifact and the widget agree (8 warps: 95.5).
    report_stats uses this one too."""
    n = len(v)
    if n % 2:
        return v[n // 2]
    m = (v[n // 2 - 1] + v[n // 2]) / 2
    return int(m) if m == int(m) else m


# A kept pair with bad clocks still fired: it counts as recorded.
_TIMING_ERRORS = ("post before pre",)


def point_stats(row: dict, pid: int, logs: List[Optional[dict]], k: int,
                pair: bool, stats, span_stats=None) -> None:
    """Fill one summary row from the warps' logs with the D8 immediate names (``ring_entries``,
    ``ring_wrapped``, ``wait_cycles`` / ``stamp_cycles``, ``iterations_last_ring``) and
    ``firings = {recorded, total, dropped}``. Per warp, ``recorded`` is this point's kept
    firings (a pair is one; unpaired entries are not); ``total`` and ``dropped`` are unknown
    where the warp overflowed (the counter says how many the warp lost, not whose). Medians
    over warps, with ``*_sum`` beside them (None if any overflowed). ``span_stats`` makes a
    span's numbers ``block_cycles`` (D2.3). With producer entries, ``latency`` as the smem
    ring's (report_stats.smem_ring_stats): total, exposed and hidden over the kept firings that
    carry a total, ``n`` of them and ``without_producer`` the kept firings without one."""
    got = [lg for lg in logs if lg is not None]
    rec_w, tot_w = [], []
    vals: list = []
    per_iter: List[list] = []
    unpaired = 0
    fired = 0
    n_good = 0
    totals, exps, hids, late = [], [], [], 0
    for lg in got:
        mine = [s for s in lg["samples"] if s.get("pid") == pid]
        good = [s for s in mine if "error" not in s]
        n_good += len(good)
        late += sum(1 for s in good if s.get("producer_after_wait"))
        for s in good:
            if "total" in s:
                totals.append(s["total"])
                if "wait" in s:
                    exps.append(s["wait"])
                if "hidden" in s:
                    hids.append(s["hidden"])
        n_rec = len(good) + sum(1 for s in mine
                                if s.get("error") in _TIMING_ERRORS)
        unpaired += len(mine) - n_rec
        fired += bool(n_rec)
        rec_w.append(n_rec)
        tot_w.append(None if lg["full"] else n_rec)
        for t, s in enumerate(good):
            v = s["wait"] if pair else s["stamp"]
            vals.append(v)
            while len(per_iter) <= t:
                per_iter.append([])
            per_iter[t].append(v)
    row["fired"] = fired
    row["warps"] = len(logs)
    row["loop_capture"] = "log"
    exact = all(t is not None for t in tot_w)
    if got:
        row["firings"] = {
            "recorded": _median(sorted(rec_w)),
            "total": _median(sorted(tot_w)) if exact else None,
            "dropped": 0 if exact else None,
            "n": len(got),
            "recorded_sum": sum(rec_w),
            "total_sum": sum(tot_w) if exact else None,
            "warps_overflowed": sum(1 for lg in got if lg["full"])}
    row["ring_entries"] = k
    row["ring_wrapped"] = any(lg["full"] for lg in got)
    if unpaired:
        row["log_unpaired"] = unpaired
    if vals and pair and span_stats is not None:
        row["block_cycles"] = span_stats(vals)
        row["iterations_last_ring"] = [_median(sorted(v)) for v in per_iter if v]
    elif vals:
        row["wait_cycles" if pair else "stamp_cycles"] = stats(vals)
        row["iterations_last_ring"] = [_median(sorted(v)) for v in per_iter if v]
    if totals or late:
        # A producer clock after its post gives no total; those firings are counted apart, as
        # report._latency counts them in loops 'last'.
        row["latency"] = {"total": stats(totals) if totals else None,
                          "exposed": stats(exps) if exps else None,
                          "hidden": stats(hids) if hids else None,
                          "scope": "retained_firings",
                          "n": len(totals),
                          "without_producer": n_good - len(totals) - late,
                          "producer_after_wait": late}


def summary(log: dict, logs: List[Optional[dict]], logged: set,
            fallback: dict) -> dict:
    """The run summary's ``direct_log``: loop points logged and kept 'last', and overflow."""
    got = [lg for lg in logs if lg is not None]
    over = [lg for lg in got if lg["full"]]
    errs = sum(1 for lg in got for s in lg["samples"] if "error" in s)
    out = {"K": int(log["K"]), "overflow": log.get("overflow") or OVERFLOW_RING,
           "points_logged": len(logged),
           "points_last_firing": len(fallback),
           "last_firing": [{"pid": p, "why": w}
                           for p, w in sorted(fallback.items())],
           "warps": len(got),
           "warps_overflowed": len(over),
           "overflowed": bool(over),
           "events_max": max((lg["events"] for lg in got), default=0),
           "dropped_max": max((lg["dropped"] for lg in got), default=0),
           "entries_named": errs}
    if over:
        # the range whose K holds the most firings a warp logged.
        out["remedy"] = remedy(log, out["events_max"])
    return out


def remedy(log: dict, firings: int) -> Optional[dict]:
    """The fix for an overflowed log, sized by ``direct.size_record`` from the build's
    ``log["sizing"]``: the widest warp range whose log keeps all ``firings``
    ({"warps", "log_k", "warp_slots", "record_bytes"}); on the per-point rebuild, which takes no
    range, the smallest read-back budget that does ({"warps": None, "readback_bytes",
    "log_k", "why"}); {"warps": None, "why"} when nothing does; None without a readable
    sizing."""
    sz = log.get("sizing")
    if not isinstance(sz, dict):
        return None
    from . import dual
    try:
        with dual.copy_mode(sz.get("dual_copy")):
            return _remedy(sz, int(firings))
    except KtimeError:          # an unreadable dual_copy, or a sizing the law refuses
        return None


def _remedy(sz: dict, firings: int) -> Optional[dict]:
    from . import direct as direct_mod
    if sz.get("log_k"):
        return _pinned_remedy(sz, int(firings))
    try:
        # Every sizing read stays inside the handler: unreadable is no remedy, never an error.
        dw = sz.get("dual_words_per_warp")
        kw = {"basis": str(sz.get("basis") or "estimate"),
              "exits": int(sz.get("exits") or 0),
              "dual_words_per_warp": None if dw is None else int(dw)}
        budget, words = int(sz["budget_bytes"]), int(sz["words_per_warp"])
        if sz.get("record") == direct_mod.ADDR_REBUILD:
            from .. import mcp_exec
            cap = int(mcp_exec._HEAD_FULL_MAX_BYTES)
            need = direct_mod.budget_for_log_k(
                words, int(firings), grid=sz["grid"], block=sz["block"],
                warps=sz.get("warps"), cap=cap, **kw)
            rebuild = ("this plan rebuilds the record address at every "
                       "point, and the per-point rebuild takes no warp range")
            if need is None:
                return {"warps": None, "readback_bytes": None,
                        "why": (f"{rebuild}; no read-back budget up to the "
                                f"transport's {cap} B cap keeps {firings} "
                                f"log entries")}
            got = direct_mod.size_record(
                need, words, grid=sz["grid"], block=sz["block"],
                warps=sz.get("warps"), loops="immediate", **kw)
            return {"warps": None, "readback_bytes": int(need),
                    "log_k": got["log_k"], "why": rebuild}
        got = direct_mod.size_record(
            budget, words, grid=sz["grid"], block=sz["block"],
            warps=sz.get("warps"), loops="immediate",
            want_log_k=int(firings), **kw)
    except (KtimeError, KeyError, TypeError, ValueError):
        return None
    fit = got["fit_ranges"]
    if fit:
        return {"warps": fit["warps"], "log_k": fit["log_k"],
                "warp_slots": fit["warp_slots"],
                "record_bytes": fit["record_bytes"]}
    if got["fits"] and (got["log_k"] or 0) >= int(firings):
        # The sizing says these warps already log that many: it disagrees with the run's K.
        return None
    if int(firings) > direct_mod.LOG_K_MAX:
        why = (f"K is at most {direct_mod.LOG_K_MAX} entries per warp, so no "
               f"warp range keeps {firings} log entries")
    else:
        why = (f"no warp range's record keeps {firings} log entries under the "
               f"{budget} B read-back budget, a range's discard area and "
               f"the dual copy's region L (16 B per grid warp) beside it "
               f"(readback_bytes on the request)")
    return {"warps": None, "why": why}


def log_k_raise(firings: int) -> int:
    """The log_k a pinned request raises to so its log holds ``firings`` entries a
    warp: the next power of two, at least LOG_K_MIN (the caller keeps firings <= LOG_K_MAX)."""
    from . import direct as direct_mod
    return max(direct_mod.LOG_K_MIN, 1 << max(0, int(firings) - 1).bit_length())


def pinned_size(sz: dict, budget: int, log_k: int, *,
                alone: bool = False) -> dict:
    """direct.size_record of a build's sizing ``sz`` at K fixed to ``log_k`` under
    ``budget`` bytes. An inline record shares the budget with the numeric gate's outputs;
    past the worker's volume cliff it is weighed alone. ``alone``: weigh the record alone and
    leave the outputs to the caller (the per-point rebuild's remedy). Raises what
    size_record raises, and KeyError/TypeError/ValueError on an unreadable sizing."""
    from . import direct as direct_mod
    dw = sz.get("dual_words_per_warp")

    def sized(b):
        return direct_mod.size_record(
            int(b), int(sz["words_per_warp"]), grid=sz["grid"],
            block=sz["block"], warps=sz.get("warps"), loops="immediate",
            basis=str(sz.get("basis") or "estimate"),
            exits=int(sz.get("exits") or 0),
            dual_words_per_warp=None if dw is None else int(dw), log_k=int(log_k))
    got = sized(budget)
    out, cliff = int(sz.get("outputs_bytes") or 0), sz.get("inline_cliff")
    rec = ((got["fit_ranges"] or {}).get("record_bytes") if not got["fits"]
           else got["record_bytes"])
    if out and not alone and not (cliff is not None and rec is not None
                                  and rec > int(cliff)):
        got = sized(max(0, int(budget) - out))
    return got


def _pinned_remedy(sz: dict, firings: int) -> Optional[dict]:
    """The run pinned K, which a range alone keeps, so the remedy raises it: the K
    holding ``firings`` over these warps ({"log_k_raise", "record_bytes", "warps": None}),
    else the widest range whose record holds it ("warps" set too), else {"warps": None,
    "why"}."""
    from . import direct as direct_mod
    if firings > direct_mod.LOG_K_MAX:
        return {"warps": None,
                "why": (f"K is at most {direct_mod.LOG_K_MAX} entries per warp, so "
                        f"no log_k keeps {firings} log entries")}
    want = log_k_raise(firings)
    try:
        got = pinned_size(sz, sz["budget_bytes"], want)
        if sz.get("record") == direct_mod.ADDR_REBUILD and not got["fits"]:
            # The per-point rebuild takes no warp range: the budget that holds the record at
            # that K over these warps, plus the outputs beside an inline one.
            from .. import mcp_exec
            cap = int(mcp_exec._HEAD_FULL_MAX_BYTES)
            rec = int(pinned_size(sz, cap, want, alone=True)["record_bytes"])
            out, cliff = int(sz.get("outputs_bytes") or 0), sz.get("inline_cliff")
            need = rec + (out if out and not (cliff is not None
                                              and rec > int(cliff)) else 0)
            rebuild = ("this plan rebuilds the record address at every point, "
                       "and the per-point rebuild takes no warp range")
            if need > cap:
                return {"warps": None,
                        "why": (f"{rebuild}; no read-back budget up to the "
                                f"transport's {cap} B cap holds log_k {want}")}
            return {"warps": None, "log_k_raise": want, "readback_bytes": need,
                    "record_bytes": rec, "why": rebuild}
    except (KtimeError, KeyError, TypeError, ValueError):
        return None
    if got["fits"]:
        return {"warps": None, "log_k_raise": want,
                "record_bytes": got["record_bytes"]}
    fit = got["fit_ranges"]
    if fit:
        return {"warps": fit["warps"], "log_k": want, "log_k_raise": want,
                "warp_slots": fit["warp_slots"], "record_bytes": fit["record_bytes"]}
    return {"warps": None,
            "why": (f"no warp range's record holds log_k {want} under the "
                    f"{int(sz['budget_bytes'])} B read-back budget (readback_bytes "
                    f"on the request)")}


def overflow_note(s: dict) -> Optional[str]:
    """The one warning an overflowed log earns: what was kept and lost, then the fixes (the
    pasteable warp range, or the other overflow mode). None otherwise."""
    if not s["overflowed"]:
        return None
    k = int(s["K"])
    keep = ("the last K" if s["overflow"] == OVERFLOW_RING
            else "the first K-1 and the last")
    head = (f"direct log overflowed on {s['warps_overflowed']} of "
            f"{s['warps']} warp(s): up to {s['events_max']} log entries, "
            f"K={k} entries per warp ({s['overflow']}: keeps {keep}), "
            f"so up to {s['dropped_max']} entries per warp were dropped and "
            f"firings.total is unknown there")
    other = (f'log_overflow: "cap" keeps the first {k - 1} log entries and the '
             f"last instead" if s["overflow"] == OVERFLOW_RING else
             f'log_overflow: "ring" keeps the last {k} log entries instead')
    rem = s.get("remedy")
    if rem and rem.get("log_k_raise") and rem.get("readback_bytes"):
        mib = int(rem["record_bytes"]) / (1 << 20)
        return (f"{head}. Fix: log_k {rem['log_k_raise']} with readback_bytes of "
                f"at least {rem['readback_bytes']} on the request ({mib:.1f} MiB "
                f"record: no overflow at {s['events_max']} log entries; the request "
                f"pinned log_k {k}; {rem['why']}), or {other}")
    if rem and rem.get("log_k_raise"):
        import json
        mib = int(rem["record_bytes"]) / (1 << 20)
        where = (f" with warps: {json.dumps(rem['warps'])} ({rem['warp_slots']} "
                 f"warp(s))" if rem.get("warps") else " over these warps")
        return (f"{head}. Fix: log_k {rem['log_k_raise']}{where} ({mib:.1f} MiB: "
                f"no overflow at {s['events_max']} log entries; the request pinned "
                f"log_k {k}), or {other}")
    if rem and rem.get("readback_bytes"):
        # The per-point rebuild takes no range: the budget does.
        return (f"{head}. Fix: readback_bytes of at least "
                f"{rem['readback_bytes']} on the request keeps every firing "
                f"(K={rem['log_k']}; {rem['why']}), or {other}")
    if rem and rem.get("warps"):
        import json
        mib = int(rem["record_bytes"]) / (1 << 20)
        return (f"{head}. Fix: warps: {json.dumps(rem['warps'])} gives "
                f"K={rem['log_k']} ({rem['warp_slots']} warp(s), {mib:.1f} "
                f"MiB: no overflow at {s['events_max']} log entries), or {other}")
    if rem and rem.get("why"):
        return f"{head}. Fix: {other} ({rem['why']})"
    return (f"{head}. Fix: fewer warps (warps.cta_ranges / warp_ranges) "
            f"raise K, or {other}")
