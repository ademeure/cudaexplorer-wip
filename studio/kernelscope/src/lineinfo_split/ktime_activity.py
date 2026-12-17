"""The Timeline's activity model in Python: the twin of the pure KTMODEL functions of
``webui/ktmodel.js`` and ``webui/ktlayout.js``. ``ktime-report`` prints the numbers the graph
draws, so each function mirrors one JavaScript function (named in its docstring) and
``tests/test_ktime_activity_parity.py`` requires equal answers on the same captures.

Mirrored exactly: rules 1-7 of the ktmodel.js header; a warp's life (entry to exit mark,
plus the exit store block only with ``include_exit``); stall intervals
``[post - min(wait, span), post]`` clipped to the life, united per warp and wait type, other
shards' waits left out; populations as half-open step curves. Unlike the browser, :func:`scan`
drops each warp's marks as it goes (50k warps x 20 points is a million marks); curves are
numpy step functions over float64. ``by="point"`` is the one extension the UI does not draw.
:func:`load_returns` and :func:`rolling_bandwidth` feed the "load bandwidth" series.
"""
from __future__ import annotations

import ctypes
import math
from array import array
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import re

from . import _kscope_native
from .jsvalue import _JS_WS, _get, _js_str, _strict_eq, _to_number, _trim, _truthy

__all__ = ["WAIT_KINDS", "MAX_POINTS", "num", "slot_plan", "fired_at",
           "clock_at", "wait_of", "mark_of", "compile_points", "warp_life",
           "exit_block_of",
           "exit_block_cost", "median", "clock_ghz", "time_origins",
           "shift_of", "points_of", "warps_of", "population_curve",
           "population_at", "population_stats", "scan", "activity_profile",
           "slot_of", "shard_residual", "global_load_bytes", "load_returns",
           "rolling_bandwidth"]

#: the point kinds that were planned to measure a wait (ktmodel.js WAIT_KINDS)
WAIT_KINDS = ("sb_wait", "mbar_wait", "bar")
#: points held per artifact: all of them (the page's MAX_POINTS cap is gone); the old 512 cap cut a
#: 2101-point Llama capture
MAX_POINTS = math.inf


def num(v):
    """``num``: a finite number, else None; a bool is not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _item(seq, k):
    """``seq[k]``; None where JavaScript reads undefined (fraction, negative, far index)."""
    if not isinstance(seq, list) or k is None:
        return None
    if isinstance(k, float):
        if not k.is_integer():
            return None
        k = int(k)
    return seq[k] if 0 <= k < len(seq) else None


def _field(obj, key):
    return obj.get(key) if isinstance(obj, dict) else None


def _js_round(x: float) -> int:
    """``Math.round``: to nearest, ties toward +infinity."""
    r = math.floor(x)
    return int(r + 1 if x - r >= 0.5 else r)


def _js_mod(a, b):
    """``a % b``: the remainder takes the dividend's sign."""
    if isinstance(a, int) and isinstance(b, int) and a >= 0 and b > 0:
        return a % b
    return math.fmod(a, b)


def map_key(v):
    """A JavaScript Map key: numbers by value (1 and 1.0 are one key), bools apart, objects by identity."""
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (dict, list)):
        return ("object", id(v))
    return v


def points_of(doc: dict) -> List[dict]:
    """``pointsOf``: points with an id, at most MAX_POINTS."""
    ps = doc.get("points") if isinstance(doc, dict) else None
    ps = ps if isinstance(ps, list) else []
    if MAX_POINTS != math.inf:
        ps = ps[:int(MAX_POINTS)]
    return [p for p in ps if isinstance(p, dict) and p.get("id") is not None]


def warps_of(doc: dict) -> List[dict]:
    """``warpsOf``: every warp record; an array reads as ``{}`` (no fields)."""
    ws = doc.get("warps") if isinstance(doc, dict) else None
    ws = ws if isinstance(ws, list) else []
    return [w if isinstance(w, dict) else {} for w in ws if isinstance(w, (dict, list))]


def point_classes(pt: dict) -> List[str]:
    """``pointClasses``."""
    c = pt.get("classes") if isinstance(pt, dict) else None
    return [_js_str(x) for x in c] if isinstance(c, list) else []


def slot_plan(points) -> Dict[Any, Tuple[Optional[Any], Any]]:
    """``slotPlan`` (rule 1): point id -> ``(pre, post)`` words; ``pre`` None for a single capture."""
    plan: Dict[Any, Tuple[Optional[Any], Any]] = {}
    nxt = 0
    for pt in points or []:
        if not isinstance(pt, dict) or pt.get("id") is None:
            continue
        pair = isinstance(pt.get("pair"), list) and len(pt["pair"]) >= 2
        s = pt.get("slots")
        s = [k for k in s if num(k) is not None] if isinstance(s, list) and s else None
        if not s:
            s = [nxt, nxt + 1] if pair else [nxt]
        nxt = max(nxt, s[-1] + 1)
        plan[pt["id"]] = (s[0], s[-1]) if pair else (None, s[0])
    return plan


def fired_at(warp: dict, slot, pt: Optional[dict]) -> bool:
    """``firedAt`` (rule 3): ``fired[k]`` when present; else a sentinel at clock 0 did not fire."""
    if slot is None:
        return False
    f = warp.get("fired")
    if isinstance(f, list) and slot < len(f):
        return _truthy(_item(f, slot))
    c = num(_item(warp.get("clocks"), slot))
    if c is None:
        return False
    return not (isinstance(pt, dict) and pt.get("init") == "sentinel" and c == 0)


def clock_at(warp: dict, slot, pt: Optional[dict]):
    """``clockAt``."""
    return num(_item(warp.get("clocks"), slot)) if fired_at(warp, slot, pt) else None


def wait_of(warp: dict, pl, pt: dict) -> Optional[dict]:
    """``waitOf`` (rule 2): ``span - wait_const`` floored at 0; ``raw`` without a constant,
    ``wrapped`` on a negative span."""
    if pl is None or pl[0] is None:
        return None
    a = clock_at(warp, pl[0], pt)
    b = clock_at(warp, pl[1], pt)
    if a is None or b is None:
        return None
    k = num(pt.get("wait_const"))
    span = b - a
    return {"pre": a, "post": b, "span": span, "wait": max(0, span - (k or 0)),
            "konst": k, "raw": k is None, "wrapped": span < 0}


def ring_of(pt: dict) -> Optional[dict]:
    """``ringOf`` (rule 4)."""
    r = pt.get("ring")
    if not isinstance(r, dict):
        return None
    start, size, count = num(r.get("start")), num(r.get("size")), num(r.get("count"))
    if start is None or size is None or count is None or size <= 0:
        return None
    layout = "pre-post" if r.get("layout") == "pre-post" else "single"
    per = 2 if layout == "pre-post" else 1
    words = num(r.get("words"))
    return {"start": start, "size": size, "count": count, "layout": layout, "per": per,
            "words": words if words is not None else size * per}


def smem_ring_of(pt: dict) -> Optional[dict]:
    """``smemRingOf`` (D14)."""
    r = pt.get("smem_ring")
    if not isinstance(r, dict):
        return None
    tag = num(r.get("tag"))
    if tag is None:
        return None
    return {"tag": tag, "word": num(r.get("word")), "words": num(r.get("words")) or 1}


def smem_samples(warp: dict, pt: dict) -> List[dict]:
    """``smemSamples``."""
    if not smem_ring_of(pt):
        return []
    samples = _field(warp.get("ring"), "samples")
    if not isinstance(samples, list):
        return []
    return [x for x in samples if isinstance(x, dict) and num(x.get("pid")) == pt["id"]
            and not _truthy(x.get("error"))]


def first_slots(pt: dict):
    """``firstSlots`` (rule 5): the first full iteration's ``(pre, post)``, or None."""
    st = pt.get("stats")
    f = st.get("first") if isinstance(st, dict) else None
    if not isinstance(f, list):
        return None
    f = [v for v in (num(x) for x in f) if v is not None]
    if not f:
        return None
    return (f[0], f[-1]) if len(f) >= 2 else (None, f[0])


def ring_entries(warp: dict, pt: dict) -> List[dict]:
    """``ringEntries``: held firings oldest first, ``{t, pl}`` or ``{t, vals}`` (smem ring)."""
    rg = ring_of(pt)
    sr = smem_ring_of(pt)
    if not rg and not sr:
        return []
    if sr:
        return [{"t": t, "pl": None, "vals": {
                    "pre": num(x.get("pre")), "post": num(x.get("post")),
                    "stamp": num(x.get("stamp")), "wait": num(x.get("wait"))}}
                for t, x in enumerate(smem_samples(warp, pt))]
    cnt = num(_item(warp.get("clocks"), rg["count"])) or 0
    valid = min(cnt, rg["size"])
    out = []
    t = 0
    while t < valid:
        k = _js_mod(cnt - valid + t, rg["size"])
        pl = ((rg["start"] + 2 * k, rg["start"] + 2 * k + 1) if rg["per"] == 2
              else (None, rg["start"] + k))
        out.append({"t": t, "pl": pl, "vals": None})
        t += 1
    return out


def mark_of(warp: dict, pt: dict, pl, ring: Optional[dict] = None) -> dict:
    """``markOf``: ``{pid, pt, fired, c0, c1, w}`` in entry-relative cycles."""
    base = {"pid": pt["id"], "pt": pt}
    vals = ring.get("vals") if ring else None
    if vals is not None:
        post = vals["post"] if vals["post"] is not None else vals["stamp"]
        if post is None:
            return dict(base, fired=False)
        if vals["pre"] is None:
            return dict(base, fired=True, c0=post, c1=post, w=None)
        k = num(pt.get("wait_const"))
        span = post - vals["pre"]
        w = {"pre": vals["pre"], "post": post, "span": span,
             "wait": vals["wait"] if vals["wait"] is not None else max(0, span - (k or 0)),
             "konst": k, "raw": vals["wait"] is None and k is None,
             "wrapped": vals["wait"] is None and span < 0}
        return dict(base, fired=True, c0=min(vals["pre"], post), c1=max(vals["pre"], post), w=w)
    if pl is None:
        return dict(base, fired=False)
    fired = fired_at(warp, pl[1], pt) and (pl[0] is None or fired_at(warp, pl[0], pt))
    if not fired:
        return dict(base, fired=False)
    w = wait_of(warp, pl, pt)
    c0 = min(w["pre"], w["post"]) if w else num(_item(warp.get("clocks"), pl[1]))
    if c0 is None:
        return dict(base, fired=False)
    c1 = max(w["pre"], w["post"]) if w else c0
    return dict(base, fired=True, c0=c0, c1=c1, w=w)


_NEVER = -1


def _slot_index(k):
    if isinstance(k, float):
        if not k.is_integer():
            return _NEVER
        k = int(k)
    return k if k >= 0 else _NEVER


class PointSpec:
    __slots__ = ("pt", "pid", "pl", "pre", "post", "sentinel", "k", "fs", "sr", "rg",
                 "log", "plain", "kind", "entry", "exit", "wait_kind", "shard", "types")


def compile_points(doc: dict, by: str = "class") -> List[PointSpec]:
    """Every point's slots, rules and wait types in ``pointsOf`` order; ``by`` keys wait types
    by class (``activityStalls``) or by point id."""
    points = points_of(doc)
    plan = slot_plan(points)
    specs = []
    for pt in points:
        sp = PointSpec()
        sp.pt, sp.pid = pt, pt["id"]
        sp.pl = plan[pt["id"]]
        sp.pre = None if sp.pl[0] is None else _slot_index(sp.pl[0])
        sp.post = _slot_index(sp.pl[1])
        sp.sentinel = pt.get("init") == "sentinel"
        sp.k = num(pt.get("wait_const"))
        sp.fs, sp.sr, sp.rg = first_slots(pt), smem_ring_of(pt), ring_of(pt)
        # D17 phase 2: the direct log holds this point's firings; a ring point still reads
        # its ring (ktlayout.js warpMarks)
        sp.log = None if (sp.sr or sp.rg) else _log_of(pt)
        sp.plain = not (sp.fs or sp.sr or sp.rg or sp.log)
        sp.kind = pt.get("kind")
        sp.entry, sp.exit = sp.kind == "entry", sp.kind == "exit"
        sp.wait_kind = sp.kind in WAIT_KINDS
        sh = pt.get("shard")
        sp.shard = 0 if sh is None else sh
        if by == "point":
            sp.types = ("all", sp.pid)
        else:
            types = point_classes(pt) or ["mbarrier" if sp.kind == "mbar_wait" else "barsync"
                                          if sp.kind == "bar" else "unclassified"]
            sp.types = tuple(dict.fromkeys(["all", *types]))
        specs.append(sp)
    return specs


def _log_of(pt: dict) -> Optional[dict]:
    """``logOf`` (imported lazily: ktime_warps imports this module)."""
    from . import ktime_warps
    return ktime_warps.log_of(pt)


def _log_marks(sp: PointSpec, firings) -> List[tuple]:
    """``ringEntries`` + ``markOf`` of a logged point -> ``(spec, True, c0, c1, w)`` per kept
    firing, ``w`` None when the log measured no wait."""
    out = []
    for _seq, c0, c1, wait in firings:
        w = None if wait is None else (c1, wait, c1 - c0, False, False)
        out.append((sp, True, c0, c1, w))
    return out


def _fired_fast(fl, cl, slot, sentinel) -> bool:
    if slot < 0:
        return False
    if fl is not None and slot < len(fl):
        v = fl[slot]
        if v is True:
            return True
        return False if v is False else _truthy(v)
    if cl is None or slot >= len(cl):
        return False
    c = cl[slot]
    if type(c) is not int:
        c = num(c)
        if c is None:
            return False
    return not (sentinel and c == 0)


def _clock_fast(cl, slot):
    if cl is None or not 0 <= slot < len(cl):
        return None
    c = cl[slot]
    return c if type(c) is int else num(c)


def _mark_tuple(sp: PointSpec, m: dict) -> tuple:
    if not m["fired"]:
        return (sp, False, None, None, None)
    w = m["w"]
    return (sp, True, m["c0"], m["c1"],
            None if w is None else (w["post"], w["wait"], w["span"], w["raw"], w["wrapped"]))


def warp_life(warp: dict, specs: List[PointSpec], *, waits: bool = False,
              positions: bool = False, log_index: Optional[dict] = None):
    """``warpMarks`` without keeping marks -> ``(lo, hi, waits, positions)``.

    The life runs from the first fired entry mark to the first fired exit mark, else the
    extreme home marks. ``waits``: ``(spec, w)`` of fired wait-kind marks with a positive,
    unwrapped wait; ``positions``: ``(pid, c0, c1, w)`` of fired home marks. ``log_index``
    avoids a second scan of the warp's direct log."""
    cl = warp.get("clocks")
    cl = cl if isinstance(cl, list) else None
    fl = warp.get("fired")
    fl = fl if isinstance(fl, list) else None
    lo = hi = en = ex = None
    out_w: List[tuple] = []
    out_p: List[tuple] = []
    log_ix = log_index
    for sp in specs:
        extra = ()
        if sp.log is not None:
            # D17 phase 2: every kept log firing is a mark; the home is the newest
            if log_ix is None:
                from . import ktime_warps
                log_ix = ktime_warps.log_index(warp)
            extra = _log_marks(sp, log_ix.get(num(sp.pid)) or [])
            home = extra[-1] if extra else (sp, False, None, None, None)
        elif sp.plain:
            post = sp.post
            if sp.pre is None:
                c = _clock_fast(cl, post) if _fired_fast(fl, cl, post, sp.sentinel) else None
                home = (sp, True, c, c, None) if c is not None else (sp, False, None, None, None)
            elif _fired_fast(fl, cl, post, sp.sentinel) and _fired_fast(fl, cl, sp.pre, sp.sentinel):
                a, b = _clock_fast(cl, sp.pre), _clock_fast(cl, post)
                if a is None or b is None:
                    home = (sp, True, b, b, None) if b is not None else (sp, False, None, None, None)
                else:
                    span = b - a
                    home = (sp, True, min(a, b), max(a, b),
                            (b, max(0, span - (sp.k or 0)), span, sp.k is None, span < 0))
            else:
                home = (sp, False, None, None, None)
        else:
            entries = ring_entries(warp, sp.pt) if (sp.rg or sp.sr) else []
            newest = entries[-1] if sp.sr and entries else None
            home = _mark_tuple(sp, mark_of(warp, sp.pt, None, newest) if newest
                               else mark_of(warp, sp.pt, sp.pl))
            extra = ([_mark_tuple(sp, mark_of(warp, sp.pt, sp.fs))] if sp.fs else []) \
                + [_mark_tuple(sp, mark_of(warp, sp.pt, e["pl"], e)) for e in entries]
        if home[1]:
            if lo is None or home[2] < lo:
                lo = home[2]
            if hi is None or home[3] > hi:
                hi = home[3]
            if positions:
                out_p.append((sp.pid, home[2], home[3], home[4]))
        for m in (home, *extra) if extra else (home,):
            if not m[1]:
                continue
            if sp.entry and en is None:
                en = m[2]
            if sp.exit and ex is None:
                ex = m[3]
            if waits and sp.wait_kind:
                wt = m[4]
                if wt is not None and not wt[4] and wt[1] is not None and wt[1] > 0:
                    out_w.append((sp, wt))
    if en is not None:
        lo = en
    if ex is not None:
        hi = ex
    return lo, hi, out_w, out_p


def exit_block_of(warp: dict) -> Optional[dict]:
    """``exitBlockOf``: ``{c0, c1, cy}`` in entry-relative cycles, or None."""
    b = warp.get("exit_block")
    if not isinstance(b, dict):
        return None
    c0, c1 = num(b.get("start")), num(b.get("end"))
    if c0 is None or c1 is None or c1 < c0:
        return None
    return {"c0": c0, "c1": c1, "cy": c1 - c0}


def _median_py(xs):
    a = sorted(v for v in xs if num(v) is not None)
    if not a:
        return None
    h = len(a) >> 1
    return a[h] if len(a) % 2 else (a[h - 1] + a[h]) / 2


def _median_native(xs):
    clean = [v for v in xs if num(v) is not None]
    if not clean:
        return None
    lib = _kscope_native.library()
    arr = array("d", clean)
    out = ctypes.c_double()
    ptr = (ctypes.c_double * len(arr)).from_buffer(arr)
    rc = lib.ks_ktime_median(ptr, len(arr), ctypes.byref(out))
    if rc == 2:
        return None
    if rc != 0:
        raise RuntimeError(f"libtracedec: ks_ktime_median failed (rc {rc})")
    val = float(out.value)
    if len(clean) % 2 == 1 and val.is_integer() and type(clean[0]) is int:
        return int(val)
    return val


def median(xs):
    return _kscope_native.run(
        "ktime_activity.median",
        lambda: _median_py(xs),
        lambda: _median_native(xs),
        lambda a, b: None if a == b else f"median differs: py={a!r} vs nat={b!r}",
    )


def exit_block_cost(doc: dict) -> Optional[dict]:
    """``exitBlockCost``: the report's median, else the median over warps with both stamps."""
    xb = _field(doc.get("overhead"), "exit_block_cost")
    rep = num(xb.get("med")) if isinstance(xb, dict) else None
    if rep is not None:
        return {"med": rep, "source": "artifact", "n": num(xb.get("n"))}
    cys = [b["cy"] for b in (exit_block_of(w) for w in warps_of(doc)) if b]
    if not cys:
        return None
    return {"med": median(cys), "source": "computed", "n": len(cys)}


def clock_ghz(doc: dict):
    c = _field(doc.get("summary"), "clock_ghz")
    if not isinstance(c, dict):
        return None
    g = num(c.get("body"))
    if g is None:
        g = num(c.get("mean"))
    return g if g is not None and g > 0 else None


def time_origins(doc: dict) -> Optional[dict]:
    """``timeOrigins``: the earliest entry in ns and in cycles (``t0_cy``)."""
    ghz = clock_ghz(doc)
    if ghz is None:
        return None
    t_abs = cy_abs = None
    for w in warps_of(doc):
        t = num(w.get("t0_ns"))
        if t is None:
            continue
        if t_abs is None or t < t_abs:
            t_abs = t
        tc = num(w.get("t0_cy"))
        if tc is not None and (cy_abs is None or tc < cy_abs):
            cy_abs = tc
    return None if t_abs is None else {"abs": t_abs, "cy_abs": cy_abs, "ghz": ghz}


def shift_of(warp: dict, org: Optional[dict]):
    """``shiftOf(K, w, "absolute")``: cycles to add to entry-relative stamps, or None."""
    tc = num(warp.get("t0_cy"))
    if org and tc is not None and org["cy_abs"] is not None:
        return tc - org["cy_abs"]
    t = num(warp.get("t0_ns"))
    if not org or t is None:
        return None
    return _js_round((t - org["abs"]) * org["ghz"])


class Events:
    """``[t, +1] / [t, -1]`` events of one population as two arrays of doubles."""
    __slots__ = ("t", "d")

    def __init__(self):
        self.t = array("d")
        self.d = array("b")

    def interval(self, a, b) -> None:
        self.t.append(a)
        self.d.append(1)
        self.t.append(b)
        self.d.append(-1)


def _diff_curve(a: dict, b: dict) -> Optional[str]:
    if not (np.array_equal(a["ts"], b["ts"]) and np.array_equal(a["act"], b["act"])
            and a["peak"] == b["peak"] and a["end"] == b["end"]):
        return f"curve differs: py(len={len(a['ts'])}, peak={a['peak']}, end={a['end']}) vs nat(len={len(b['ts'])}, peak={b['peak']}, end={b['end']})"
    return None


def _population_curve_py(events: Events) -> dict:
    t = np.frombuffer(events.t, dtype=np.float64) if len(events.t) else np.zeros(0)
    if not t.size:
        return {"ts": t, "act": np.zeros(0, np.int64), "peak": 0, "end": 0}
    return _step_curve_py(t, np.frombuffer(events.d, dtype=np.int8).astype(np.int64))


def _population_curve_native(events: Events) -> dict:
    n = len(events.t)
    if not n:
        return {"ts": np.zeros(0, dtype=np.float64), "act": np.zeros(0, dtype=np.int64), "peak": 0, "end": 0}
    lib = _kscope_native.library()
    t_ptr = (ctypes.c_double * n).from_buffer(events.t)
    d_ptr = (ctypes.c_int8 * n).from_buffer(events.d)
    h = _kscope_native.Handle(lib.ks_ktime_curve_free)
    try:
        lib.ks_ktime_step_curve(t_ptr, d_ptr, n, h.ref)
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_ktime_step_curve returned no handle")
        s = lib.ks_ktime_curve_summary(h.ptr).contents
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_ktime_step_curve failed (status {s.status})")
        ts = np.empty(s.len, dtype=np.float64)
        act = np.empty(s.len, dtype=np.int64)
        if s.len:
            ctypes.memmove(ts.ctypes.data, s.ts_ptr, s.len * 8)
            ctypes.memmove(act.ctypes.data, s.act_ptr, s.len * 8)
        end = float(s.end)
        return {"ts": ts, "act": act, "peak": max(0, int(s.peak)),
                "end": int(end) if end.is_integer() else end}
    finally:
        h.free()


def population_curve(events: Events) -> dict:
    """``populationCurve``: half-open step curve ``ts``/``act`` with ``peak`` and ``end``;
    simultaneous events apply at once."""
    return _kscope_native.run(
        "ktime_activity.population_curve",
        lambda: _population_curve_py(events),
        lambda: _population_curve_native(events),
        _diff_curve,
    )


def _step_curve_py(t: np.ndarray, d: np.ndarray) -> dict:
    order = np.argsort(t, kind="stable")
    t, d = t[order], d[order]
    cum = np.cumsum(d)
    last = np.empty(t.size, dtype=bool)
    last[:-1] = t[1:] != t[:-1]
    last[-1] = True
    ts, act = t[last], cum[last]
    end = float(ts[-1])
    return {"ts": ts, "act": act, "peak": max(0, int(act.max())),
            "end": int(end) if end.is_integer() else end}


def _step_curve(t: np.ndarray, d: np.ndarray) -> dict:
    if d.dtype == np.int8 and t.size > 0 and _kscope_native.is_enabled():
        t_c = np.ascontiguousarray(t, dtype=np.float64)
        d_c = np.ascontiguousarray(d, dtype=np.int8)

        def _nat():
            lib = _kscope_native.library()
            h = _kscope_native.Handle(lib.ks_ktime_curve_free)
            try:
                lib.ks_ktime_step_curve(
                    t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    t_c.size,
                    h.ref,
                )
                s = lib.ks_ktime_curve_summary(h.ptr).contents
                ts = np.empty(s.len, dtype=np.float64)
                act = np.empty(s.len, dtype=np.int64)
                if s.len:
                    ctypes.memmove(ts.ctypes.data, s.ts_ptr, s.len * 8)
                    ctypes.memmove(act.ctypes.data, s.act_ptr, s.len * 8)
                end = float(s.end)
                return {"ts": ts, "act": act, "peak": max(0, int(s.peak)),
                        "end": int(end) if end.is_integer() else end}
            finally:
                h.free()

        return _kscope_native.run(
            "ktime_activity._step_curve",
            lambda: _step_curve_py(t, d),
            _nat,
            _diff_curve,
        )
    return _step_curve_py(t, d)


def _num_out(x: float):
    return int(x) if float(x).is_integer() else float(x)


def population_at(curve: dict, t) -> int:
    """``populationAt``: the population just after ``t``."""
    i = int(np.searchsorted(curve["ts"], t, side="right"))
    return int(curve["act"][i - 1]) if i else 0


def population_stats(curve: dict, lo, hi, start, end) -> Optional[dict]:
    """``populationStats``: exact time-weighted ``{min, max, avg}`` on ``[lo, hi)`` clipped to
    ``[start, end)``, summed in the browser's order."""
    lo = max(lo, start)
    hi = min(hi, end)
    if not hi > lo:
        return None
    ts, act = curve["ts"], curve["act"]
    i0 = int(np.searchsorted(ts, lo, side="right"))
    i1 = int(np.searchsorted(ts, hi, side="left"))
    at, value = lo, population_at(curve, lo)
    mn = mx = value
    area = 0
    for t, a in zip(ts[i0:i1].tolist(), act[i0:i1].tolist()):
        area += (t - at) * value
        at, value = t, a
        if value < mn:
            mn = value
        if value > mx:
            mx = value
    area += (hi - at) * value
    return {"min": mn, "max": mx, "avg": area / (hi - lo), "lo": lo, "hi": hi,
            "cycles": hi - lo, "area": area}


def _merge_into(ev: Events, intervals: list) -> None:
    """``activityStalls``'s ``append``: unite one warp's sorted intervals of one type into ``ev``."""
    intervals.sort(key=lambda iv: iv[0])
    lo = hi = None
    for a, b in intervals:
        if lo is None:
            lo, hi = a, b
        elif a <= hi:
            if b > hi:
                hi = b
        else:
            ev.interval(lo, hi)
            lo, hi = a, b
    if lo is not None:
        ev.interval(lo, hi)


def scan(doc: dict, *, include_exit: bool = False, stalls: Optional[str] = None,
         stall_scopes: str = "sm", positions: bool = False) -> dict:
    """One pass over the warps, dropping marks as it goes:

    * ``records``: per timed warp ``[start, end, smid, cta_key, body_end, block_end,
      block_start, shift, warp]`` on the absolute axis (``end`` includes the exit block only
      under ``include_exit``); ``skipped`` counts warps without a time or life;
    * ``lead_ins``: cycles from the exit stamp to the exit block's start;
    * ``stalls`` ("class" | "point" | None): ``activityStalls`` events, over the grid and per SM;
    * ``positions``: per point id, each warp's home-mark ``c0``.

    Without a time base there are no records; ``positions`` still works."""
    if stalls not in (None, "class", "point"):
        raise ValueError("stalls must be None, 'class' or 'point'")
    org = time_origins(doc)
    specs = compile_points(doc, by=stalls or "class")
    points = [sp.pt for sp in specs]
    records: List[list] = []
    skipped = missing_exit = missing_cta = 0
    stall_ev: Dict[Any, Dict[Any, Events]] = {"global": {}}
    omitted = raw = 0
    pos: Dict[Any, array] = {sp.pid: array("d") for sp in specs} if positions else {}
    lead_ins = array("d")
    for w in warps_of(doc):
        lo, hi, waits, fired_pos = warp_life(w, specs, waits=bool(stalls), positions=positions)
        for pid, c0, _c1, _w in fired_pos:
            pos[pid].append(c0)
        xb = exit_block_of(w)
        if xb and hi is not None:
            lead_ins.append(xb["c0"] - hi)
        shift = shift_of(w, org) if org else None
        if shift is None or lo is None or hi is None or hi < lo:
            skipped += 1
            continue
        if include_exit and not xb:
            missing_exit += 1
        cta = w.get("cta")
        if cta is None:
            missing_cta += 1
        smid = num(w.get("smid"))
        end_c = max(hi, xb["c1"] if include_exit and xb else hi)
        start, end = shift + lo, shift + end_c
        records.append([start, end, smid, None if cta is None else map_key(cta),
                        shift + hi, shift + xb["c1"] if xb else None,
                        shift + xb["c0"] if xb else None, shift, w])
        if not waits:
            continue
        intervals: Dict[Any, list] = {}
        wshard = w.get("shard")
        wshard = 0 if wshard is None else wshard
        for sp, (post, wait, span, is_raw, _wrapped) in waits:
            if sp.shard != wshard:
                omitted += 1
                continue
            b = min(end, shift + post)
            a = max(start, shift + post - min(wait, span))
            if not b > a:
                continue
            if is_raw:
                raw += 1
            for typ in sp.types:
                intervals.setdefault(typ, []).append((a, b))
        for typ, v in intervals.items():
            _merge_into(stall_ev["global"].setdefault(typ, Events()), v)
            if stall_scopes == "sm" and smid is not None:
                _merge_into(stall_ev.setdefault(smid, {}).setdefault(typ, Events()), list(v))
    out = {"records": records, "skipped": skipped, "missing_exit": missing_exit,
           "missing_cta": missing_cta, "ghz": org["ghz"] if org else None,
           "include_exit": include_exit, "points": points, "lead_ins": lead_ins}
    if positions:
        out["positions"] = pos
    if stalls:
        curves = {k: {typ: population_curve(ev) for typ, ev in v.items()}
                  for k, v in stall_ev.items()}
        types = [t for t in curves["global"] if t != "all"]
        types.sort(key=(_js_str if stalls == "class" else (lambda t: t)))
        out["stalls"] = {"scopes": curves, "types": types, "omitted_shards": omitted,
                         "raw": raw, "by": stalls}
    return out


def _scope(recs: List[list]) -> dict:
    """``activityProfile``'s ``scope``: warp and CTA populations (a CTA spans its warps)."""
    we, ce = Events(), Events()
    ctas: Dict[Any, list] = {}
    start, end = math.inf, 0
    for r in recs:
        we.interval(r[0], r[1])
        if r[0] < start:
            start = r[0]
        if r[1] > end:
            end = r[1]
        if r[3] is None:
            continue
        c = ctas.get(r[3])
        if c:
            c[0] = min(c[0], r[0])
            c[1] = max(c[1], r[1])
        else:
            ctas[r[3]] = [r[0], r[1]]
    for c in ctas.values():
        ce.interval(c[0], c[1])
    return {"warp": population_curve(we), "cta": population_curve(ce),
            "start": start, "end": end, "warps": len(recs), "ctas": len(ctas)}


def _profile_scopes_py(records: List[list], per_sm: bool) -> Tuple[dict, Dict[Any, dict]]:
    glob = _scope(records)
    sms: Dict[Any, dict] = {}
    if per_sm:
        by_sm: Dict[Any, List[list]] = {}
        for r in records:
            if r[2] is not None:
                by_sm.setdefault(r[2], []).append(r)
        sms = {k: _scope(v) for k, v in by_sm.items()}
    return glob, sms


def _profile_scopes_native(records: List[list], per_sm: bool) -> Tuple[dict, Dict[Any, dict]]:
    lib = _kscope_native.library()
    nw = len(records)
    w_t0 = array("d")
    w_t1 = array("d")
    w_sm = array("q")
    w_cta = array("q")
    sm_list: List[Any] = []
    sm_map: Dict[Any, int] = {}
    cta_map: Dict[Any, int] = {}

    for r in records:
        w_t0.append(r[0])
        w_t1.append(r[1])
        sm = r[2]
        if sm is None:
            w_sm.append(-1)
        else:
            si = sm_map.get(sm)
            if si is None:
                si = len(sm_list)
                sm_list.append(sm)
                sm_map[sm] = si
            w_sm.append(si)
        ck = r[3]
        if ck is None:
            w_cta.append(-1)
        else:
            ci = cta_map.get(ck)
            if ci is None:
                ci = len(cta_map)
                cta_map[ck] = ci
            w_cta.append(ci)

    f64p = lambda a: (ctypes.c_double * len(a)).from_buffer(a) if a else ctypes.POINTER(ctypes.c_double)()
    i64p = lambda a: (ctypes.c_int64 * len(a)).from_buffer(a) if a else ctypes.POINTER(ctypes.c_int64)()
    empty_u32 = ctypes.POINTER(ctypes.c_uint32)()
    empty_f64 = ctypes.POINTER(ctypes.c_double)()

    h = _kscope_native.Handle(lib.ks_ktime_scan_free)
    try:
        lib.ks_ktime_scan(
            f64p(w_t0), f64p(w_t1), i64p(w_sm), i64p(w_cta), nw,
            empty_u32, empty_u32, empty_f64, empty_f64, 0,
            1 if per_sm else 0, 0, h.ref,
        )
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_ktime_scan returned no handle")
        s = lib.ks_ktime_scan_summary(h.ptr).contents
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_ktime_scan failed (status {s.status})")

        ts_all = np.empty(s.ts_len, dtype=np.float64)
        act_all = np.empty(s.act_len, dtype=np.int64)
        if s.ts_len:
            ctypes.memmove(ts_all.ctypes.data, s.ts_ptr, s.ts_len * 8)
            ctypes.memmove(act_all.ctypes.data, s.act_ptr, s.act_len * 8)

        def mk_curve(off: int, length: int, peak: int, end_v: float) -> dict:
            if not length:
                return {"ts": np.zeros(0, dtype=np.float64), "act": np.zeros(0, dtype=np.int64),
                        "peak": 0, "end": 0}
            return {
                "ts": ts_all[off:off + length].copy(),
                "act": act_all[off:off + length].copy(),
                "peak": max(0, int(peak)),
                "end": int(end_v) if end_v.is_integer() else end_v,
            }

        def mk_scope(sc) -> dict:
            return {
                "warp": mk_curve(sc.warp_off, sc.warp_len, sc.warp_peak, float(sc.warp_end)),
                "cta": mk_curve(sc.cta_off, sc.cta_len, sc.cta_peak, float(sc.cta_end)),
                "start": int(sc.start) if math.isfinite(sc.start) and sc.start.is_integer() else sc.start,
                "end": int(sc.end) if math.isfinite(sc.end) and sc.end.is_integer() else sc.end,
                "warps": int(sc.n_warps),
                "ctas": int(sc.n_ctas),
            }

        glob = mk_scope(s.scopes_ptr[0])
        sms: Dict[Any, dict] = {}
        for k in range(1, s.scopes_len):
            sc = s.scopes_ptr[k]
            sms[sm_list[sc.scope_id]] = mk_scope(sc)
        return glob, sms
    finally:
        h.free()


def _diff_scopes(a: Tuple[dict, Dict[Any, dict]], b: Tuple[dict, Dict[Any, dict]]) -> Optional[str]:
    ga, sa = a
    gb, sb = b
    if set(sa) != set(sb):
        return f"sm keys differ: {sorted(sa)} vs {sorted(sb)}"
    for label, x, y in [("global", ga, gb)] + [(f"sm {k}", sa[k], sb[k]) for k in sa]:
        for field in ("start", "end", "warps", "ctas"):
            if x[field] != y[field]:
                return f"{label}.{field} differs: {x[field]} vs {y[field]}"
        for cname in ("warp", "cta"):
            err = _diff_curve(x[cname], y[cname])
            if err:
                return f"{label}.{cname}: {err}"
    return None


def activity_profile(doc: dict, include_exit: bool = False, *,
                     stalls: Optional[str] = None, stall_scopes: str = "sm",
                     positions: bool = False, scanned: Optional[dict] = None,
                     per_sm: bool = True) -> Optional[dict]:
    """``activityProfile`` (+ ``activityStalls``): timed warps on the absolute axis, warp and
    CTA populations of the grid and (``per_sm``) each SM, first and last SMs to finish. None
    without a time base or timed warp; ``scanned`` reuses a :func:`scan`."""
    s = scanned if scanned is not None else scan(
        doc, include_exit=include_exit, stalls=stalls, stall_scopes=stall_scopes,
        positions=positions)
    if not s["records"]:
        return None
    glob, sms = _kscope_native.run(
        "ktime_activity.profile_scopes",
        lambda: _profile_scopes_py(s["records"], per_sm),
        lambda: _profile_scopes_native(s["records"], per_sm),
        _diff_scopes,
    )
    finish = sorted(sms, key=lambda k: (sms[k]["end"], k))
    return {"global": glob, "sms": sms,
            "first": finish[0] if finish else None,
            "last": finish[-1] if finish else None,
            "end": glob["end"], "scan": s, "records": s["records"],
            "skipped": s["skipped"], "missing_exit": s["missing_exit"],
            "missing_cta": s["missing_cta"], "ghz": s["ghz"],
            "include_exit": s["include_exit"], "stalls": s.get("stalls")}


def slot_of(w) -> Any:
    """``slotOf``."""
    if not isinstance(w, dict):
        return None
    return num(w.get("warp") if w.get("warp") is not None else w.get("slot"))


def shard_residual(doc: dict, sid) -> Any:
    """``shardResidual``: cycles shard ``sid`` carries against shard 0."""
    if num(sid) is None:
        return 0
    sh = doc.get("shards") if isinstance(doc, dict) else None
    row = next((s for s in (sh if isinstance(sh, list) else ())
                if _truthy(s) and num(_field(s, "id")) == num(sid)), None)
    if row is None:
        return 0
    r = num(_field(row, "residual_cycles"))
    if r is not None:
        return r
    d = num(_field(_field(row, "anchor_drift"), "max_cycles"))
    return d if _truthy(d) else 0


_PRED = re.compile(f"@[^{_JS_WS}]+[{_JS_WS}]+")
_WS_RUN = re.compile(f"[{_JS_WS}]+")
_LDG = re.compile(r"LDG(?:\.|\Z)")
_WIDTH = re.compile(r"[USB]?(?:8|16|32|64|128|256)")


def global_load_bytes(text) -> Optional[int]:
    """``globalLoadBytes``: one warp's LDG bytes assuming 32 lanes, 1:1 coalescing (``.128`` =
    512 B); None for anything else (LDGSTS, TMA, generic LD need more than the text)."""
    s = _trim(_js_str(text) if _truthy(text) else "")
    m = _PRED.match(s)
    if m:
        s = s[m.end():]
    op = _WS_RUN.split(s)[0]
    if not _LDG.match(op):
        return None
    width = next((p for p in op.split(".") if _WIDTH.fullmatch(p)), None)
    bits = int(width[1:] if width[0] in "USB" else width) if width else 32
    return 32 * bits // 8


_NO_PC = object()


class _LoadPoint:
    __slots__ = ("sp", "key", "shard", "loop", "has_ring", "global_class", "candidates",
                 "completed", "ambiguous", "throws", "trips", "legacy", "reset")


def _load_point(sp: PointSpec, noreset_pids=frozenset()) -> Optional[_LoadPoint]:
    """The point's global-load producers, or None. ``noreset_pids``: loops whose record says
    they do not reset, the only ones a trip count proves one trip of."""
    pt = sp.pt
    prods = pt.get("producers")
    lp = _LoadPoint()
    lp.sp, lp.key = sp, map_key(sp.pid)
    lp.trips = num(_field(pt.get("stats"), "count"))
    # a nested loop zeroes its words at every entry, so only a non-resetting loop's count proves
    lp.reset = map_key(sp.pid) not in noreset_pids
    # the JavaScript's filter throws on a non-list or a null in it, at the first fired mark
    lp.throws = ((_truthy(prods) and not isinstance(prods, list))
                 or (isinstance(prods, list) and any(p is None for p in prods)))
    lp.legacy = False
    if lp.throws:
        lp.candidates, lp.completed, lp.global_class = [], [], True
        return lp
    prods = prods if isinstance(prods, list) else []
    lp.candidates = [p for p in prods if global_load_bytes(_field(p, "text")) is not None]
    lp.global_class = "global-load" in point_classes(pt)
    if not lp.candidates and not lp.global_class:
        return None
    # new captures prove which loads completed; legacy ones keep the single-producer approximation
    proven = [p for p in lp.candidates if p.get("write_completion") is True]
    legacy = (len(prods) == 1 and bool(lp.candidates)
              and lp.candidates[0].get("write_completion") is None)
    done = proven if proven else lp.candidates if legacy else []
    lp.legacy = not proven and legacy
    lp.ambiguous = len(done) < len(lp.candidates)
    lp.completed = []
    for p in done:
        pc = p.get("pc")
        if pc is None:
            row = p.get("row")
            pc = None if row is None else "row:" + _js_str(row)
        lp.completed.append((_NO_PC, None, None) if pc is None
                            else (map_key(pc), _js_str(pc), global_load_bytes(p.get("text"))))
    sh = pt.get("shard")
    lp.shard = 0 if sh is None else sh
    lp.loop = _truthy(pt.get("loop"))
    lp.has_ring = bool(sp.rg or sp.sr or sp.log)
    return lp


def _fired_c1(warp: dict, sp: PointSpec, log_ix: Optional[dict] = None) -> list:
    """``c1`` of every fired mark of one point in one warp, in ``warpMarks`` order; a logged
    point (D17 phase 2) reads its log, never its words."""
    if sp.log is not None:
        if log_ix is None:
            from . import ktime_warps
            log_ix = ktime_warps.log_index(warp)
        fs = log_ix.get(num(sp.pid)) or []
        return [fs[-1][2]] + [f[2] for f in fs] if fs else []
    if sp.plain:                        # warp_life's home mark, the same fast path
        cl = warp.get("clocks")
        cl = cl if isinstance(cl, list) else None
        fl = warp.get("fired")
        fl = fl if isinstance(fl, list) else None
        if not _fired_fast(fl, cl, sp.post, sp.sentinel):
            return []
        b = _clock_fast(cl, sp.post)
        if sp.pre is None or not _fired_fast(fl, cl, sp.pre, sp.sentinel):
            return [b] if b is not None and sp.pre is None else []
        a = _clock_fast(cl, sp.pre)
        return [] if b is None else [b if a is None else max(a, b)]
    entries = ring_entries(warp, sp.pt) if (sp.rg or sp.sr) else []
    newest = entries[-1] if sp.sr and entries else None
    marks = [mark_of(warp, sp.pt, None, newest) if newest else mark_of(warp, sp.pt, sp.pl)]
    if sp.fs:
        marks.append(mark_of(warp, sp.pt, sp.fs))
    marks += [mark_of(warp, sp.pt, e["pl"], e) for e in entries]
    return [m["c1"] for m in marks if m["fired"]]


def _rings_wrapped(warp: dict, rings: list, logged: bool = False) -> bool:
    """``warpMarks``' ``rWrapped``: a ring point fired more often than its ring holds."""
    if logged and _truthy(_field(warp.get("log"), "full")):
        return True
    for rg, sr in rings:
        if rg is None:
            if sr is not None and _truthy(_field(warp.get("ring"), "wrapped")):
                return True
            continue
        if (num(_item(warp.get("clocks"), rg["count"])) or 0) > rg["size"]:
            return True
    return False


def _num_key(v):
    """``(a, b) => a - b`` as a key: ``Number(v)``, so "2" sorts before "10"."""
    return _to_number(v)


def load_returns(doc: dict, profile: dict, warp_id=None, timing: str = "aligned") -> dict:
    """``loadReturns``: bytes each captured global load returned, on the profile's axis.

    A sample is one producer pc in one warp, ``{t, bytes, loop, shard, aligned}`` with ``t``
    its consumer wait's end. Only a load proven complete at the wait counts
    (``write_completion``, or a legacy lone producer); else the wait is ``ambiguous``. In a
    loop the consumer with the most distinct firings counts. Other shards' waits go on the
    aligned axis, or are left out under ``timing="reference"``. ``scopes``: grid and per SM.
    Where the JavaScript throws, this raises ValueError."""
    specs = compile_points(doc)
    loops = doc.get("loops")
    noreset_pids = {map_key(pid) for lo in (loops if isinstance(loops, list) else [])
                  if isinstance(lo, dict) and lo.get("reset") is False   # null: unknown
                  and isinstance(lo.get("points"), list)
                  for pid in lo["points"] if pid is not None}
    points = [lp for lp in (_load_point(sp, noreset_pids) for sp in specs
                            if sp.kind == "sb_wait") if lp]
    rings = [(sp.rg, sp.sr) for sp in specs if sp.rg or sp.sr]
    logged = any(sp.log is not None for sp in specs)
    scopes: Dict[Any, List[dict]] = {"global": []}
    sites = set()
    shards: Dict[Any, Any] = {}
    ambiguous = other = partial = unknown = samples = nbytes = aligned_n = captured = 0
    loop_ambiguous = one_trip = amb_dropped = 0
    amb_at: List[list] = []                 # [t, smid] of each ambiguous wait in a life
    legacy_ids: Dict[int, dict] = {}        # the samples a legacy lone producer gave, by id()
    legacy_n = 0
    by_sm: Dict[Any, dict] = {}
    residual = 0
    recs = sorted(profile["records"], key=lambda r: 1e9 if r[2] is None else r[2])
    for rec in recs:
        start, end, smid, shift, w = rec[0], rec[1], rec[2], rec[7], rec[8]
        if warp_id is not None and not _strict_eq(slot_of(w), warp_id):
            continue                        # `rec.row.slot !== warpId`
        captured += 1
        before = (ambiguous, other, partial, unknown, samples, loop_ambiguous, one_trip,
                  legacy_n, amb_dropped)
        rec_sites = set()
        loads: Dict[Any, Dict[Any, list]] = {}
        names: Dict[Any, str] = {}
        wshard = w.get("shard")
        wshard = 0 if wshard is None else wshard
        wrapped = None
        log_ix = None
        for lp in points:
            if lp.sp.log is not None and log_ix is None:
                from . import ktime_warps
                log_ix = ktime_warps.log_index(w)      # one scan of the warp's log
            for c1 in _fired_c1(w, lp.sp, log_ix):
                if lp.throws:
                    raise ValueError(
                        f"point {lp.sp.pid}'s producers hold a null or are not a list: the "
                        "Timeline's loadReturns throws there and draws no load returns")
                if not lp.candidates:
                    unknown += 1                  # a global-load wait, no LDG to size
                    continue
                if lp.ambiguous:
                    ambiguous += 1                # the JavaScript's count, every launch
                    # reference timing leaves other launches' waits out
                    if timing == "reference" and not _strict_eq(lp.shard, wshard):
                        amb_dropped += 1
                    else:
                        if lp.loop:
                            loop_ambiguous += 1
                        if start <= shift + c1 <= end:
                            amb_at.append([shift + c1, smid])
                if not lp.completed:
                    continue
                aligned = not _strict_eq(lp.shard, wshard)
                if aligned and timing == "reference":
                    other += 1
                    continue
                if lp.loop:
                    if wrapped is None:
                        wrapped = _rings_wrapped(w, rings, logged)
                    if not lp.has_ring or wrapped:
                        partial += 1
                        # Not in the JavaScript: a stats point run once kept every firing,
                        # proven only by a fired, non-resetting trip count of 1.
                        if lp.trips is not None and not lp.reset and \
                                fired_at(w, int(lp.trips), None) and \
                                num(_item(w.get("clocks"), lp.trips)) == 1:
                            one_trip += 1
                t = shift + c1
                for key, name, nb in lp.completed:
                    if key is _NO_PC:
                        ambiguous += 1
                        if start <= t <= end:
                            amb_at.append([t, smid])
                        continue
                    names[key] = name
                    got = loads.setdefault(key, {}).setdefault(lp.key, [])
                    if start <= t <= end:
                        got.append({"t": t, "bytes": nb, "loop": lp.loop, "shard": lp.shard,
                                    "aligned": aligned})
                        if lp.legacy:
                            legacy_ids[id(got[-1])] = got[-1]   # held: no id reuse
        for key, by_point in loads.items():
            choices = []
            for v in by_point.values():
                one: Dict[Any, dict] = {}
                for e in v:
                    one[e["t"]] = e                 # a Map by t: the last wins, first place
                choices.append(list(one.values()))
            if not any(e["loop"] for v in choices for e in v):
                events = sorted((e for v in choices for e in v), key=lambda e: e["t"])[:1]
            else:
                choices.sort(key=lambda v: -len(v))
                events = choices[0]
                if len(choices) > 1:
                    partial += 1
            for e in events:
                sites.add(names[key])
                rec_sites.add(names[key])
                samples += 1
                nbytes += e["bytes"]
                legacy_n += id(e) in legacy_ids
                if e["aligned"]:
                    aligned_n += 1
                    shards.setdefault(map_key(e["shard"]), e["shard"])
                    residual = max(residual, shard_residual(doc, e["shard"]))
                scopes["global"].append(e)
                if smid is not None:
                    scopes.setdefault(smid, []).append(e)
        if smid is not None:
            after = (ambiguous, other, partial, unknown, samples, loop_ambiguous, one_trip,
                     legacy_n, amb_dropped)
            got = by_sm.setdefault(smid, {"counts": [0] * 9, "sites": set()})
            got["counts"] = [c + a - b for c, a, b in zip(got["counts"], after, before)]
            got["sites"] |= rec_sites
    census = doc.get("load_instructions")
    census = census if isinstance(census, list) else None
    missing = (None if census is None else
               sum(1 for p in census if _js_str(_get(p, "pc")) not in sites))
    return {"scopes": scopes, "sites": len(sites),
            "static_sites": None if census is None else len(census),
            "missing_sites": missing, "samples": samples, "bytes": nbytes,
            "ambiguous": ambiguous, "other_shards": other, "partial_loops": partial,
            "unknown_widths": unknown, "aligned_samples": aligned_n,
            "aligned_shards": sorted(shards.values(), key=_num_key),
            "alignment_residual": residual, "timing": timing, "captured_warps": captured,
            "total_warps": num(doc.get("warps_total")),
            # not in the JavaScript, for the report's completeness
            "ambiguous_loop_waits": loop_ambiguous, "one_trip_loop_marks": one_trip,
            "ambiguous_at": amb_at,
            "ambiguous_dropped": amb_dropped,
            "legacy_samples": legacy_n,
            "by_sm": {k: dict(zip(("ambiguous", "other_shards", "partial_loops",
                                   "unknown_widths", "samples", "ambiguous_loop_waits",
                                   "one_trip_loop_marks", "legacy_samples",
                                   "ambiguous_dropped"), v["counts"]),
                                   site_names=v["sites"])
                      for k, v in by_sm.items()}}


def rolling_bandwidth(returns: dict, window_cycles) -> Dict[Any, dict]:
    """``rollingBandwidth``: per scope, bytes returned in the last ``window_cycles`` as a step
    curve; bytes x GHz / window = GB/s."""
    out: Dict[Any, dict] = {}
    for key, ss in returns["scopes"].items():
        if not ss:
            out[key] = {"ts": np.zeros(0), "act": np.zeros(0, np.int64), "peak": 0, "end": 0}
            continue
        t = np.fromiter((e["t"] for e in ss), dtype=np.float64, count=len(ss))
        b = np.fromiter((e["bytes"] for e in ss), dtype=np.int64, count=len(ss))
        out[key] = _step_curve(np.concatenate([t, t + window_cycles]), np.concatenate([b, -b]))
    return out
