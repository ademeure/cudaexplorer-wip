"""Individual stored ktime warps as JSON/TSV (docs/HEADLESS.md, --warp-table).

Rows show recorded entry/exit stamps, lifetime, point cells and waits per class; p50 is each
column's median and missing stamps stay empty. A cell is ``gap`` (since the previous column's
last stamp in the same shard), ``at`` (first stamp) or ``wait`` (the home firing's post - pre -
constant). Counts and totals appear only when recorded or every firing was kept; long rows
number firings only where the evidence allows. No time is modelled; SQL answers the rest."""
from __future__ import annotations

from kerneltools.gpu_catalog import result_gpu_name

import array
import bisect
import ctypes
import re
import struct
from typing import Any, Dict, List, Optional, Tuple

from . import _kscope_native
from . import ktime_activity as A
from . import ktime_digest as D

#: the report's own knobs: refused beside the warp table rather than dropped
REPORT_ONLY = ("buckets", "top", "by", "exit_block", "cap_warps", "bytes", "roof_gbs")

__all__ = ["SCHEMA", "COLS", "REPORT_ONLY", "DEFAULT_SELECT", "ROWS_MAX", "POINTS_DEFAULT",
           "LONG_ROWS_MAX", "LONG_COLUMNS", "SQL_ROUTE", "validate_options", "parse_select",
           "build", "render"]

SCHEMA = "kernelscope/ktime_warps@1"
COLS = ("gap", "at", "wait")
DEFAULT_SELECT = "slowest:6,median:6,fastest:6"
ROWS_MAX = 256
POINTS_DEFAULT = 10
TEXT_MAX = 48
LONG_ROWS_MAX = 2048
LONG_COLUMNS = ["warp", "point", "fire", "iter", "mark", "c0", "c1", "wait"]
SQL_ROUTE = (f"past {ROWS_MAX} rows, or any other question: lineinfo-split ktime-sql DOC "
             "\"SELECT ...\" or /mcp ktime_query {run_id, sql}")

_RANKED = ("slowest", "fastest", "median", "sample", "latest")
_TAG = {"slowest": "slow", "fastest": "fast", "median": "med", "sample": "samp",
        "latest": "late", "sm": "sm", "cta": "cta", "all": "all", "page": "all", "id": "id"}
_CLASS_COL = {"global-load": "gld", "shared-load": "sld", "constant-load": "cld",
              "local-load": "lld", "texture": "tex", "mma": "mma", "mbarrier": "mbar",
              "barsync": "bar", "branch": "br", "store": "st", "other": "oth",
              "unclassified": "unc"}
_SEL_HELP = ("slowest:N, fastest:N, median:N (by cycles), sample:N (evenly in entry time), "
             "latest:N (the last exits), sm:K or sm:A-B, cta:A or cta:A-B, all, or warp "
             f"ids, joined by commas (N 1..{ROWS_MAX}); or all@OFFSET alone (a page of all); "
             f"default {DEFAULT_SELECT}")


def parse_select(sel) -> List[Tuple[str, Any]]:
    """``[(kind, arg)]`` of a selector string (None / True / "default": DEFAULT_SELECT)."""
    if sel is None or sel is True or sel == "default":
        sel = DEFAULT_SELECT
    if not isinstance(sel, str):
        raise ValueError(f"the warp selection must be a string: {_SEL_HELP}")
    out: List[Tuple[str, Any]] = []
    for tok in sel.replace(" ", "").split(","):
        if not tok:
            continue
        m = re.fullmatch(r"(slowest|fastest|median|sample|latest):(\d+)", tok)
        if m:
            n = int(m[2])
            if not 1 <= n <= ROWS_MAX:
                raise ValueError(f"warp selector {tok!r}: N must be 1..{ROWS_MAX}")
            out.append((m[1], n))
            continue
        m = re.fullmatch(r"(sm|cta):(\d+)(?:-(\d+))?", tok)
        if m:
            a = int(m[2])
            b = int(m[3]) if m[3] is not None else a
            if b < a:
                raise ValueError(f"warp selector {tok!r}: the range runs low-high")
            out.append((m[1], (a, b)))
            continue
        if tok == "all":
            out.append(("all", None))
            continue
        if tok.startswith("all@"):
            off = tok[4:]
            if not re.fullmatch(r"\d+", off):
                raise ValueError(f"warp selector {tok!r}: OFFSET must be a whole number >= 0 "
                                 f"(all@0, all@{ROWS_MAX}, ...: the rows of all from OFFSET)")
            out.append(("page", int(off)))
            continue
        if tok.isdigit():
            out.append(("id", int(tok)))
            continue
        raise ValueError(f"warp selector {tok!r}: use {_SEL_HELP}")
    if not out:
        raise ValueError(f"the warp selection names no warps: {_SEL_HELP}")
    if len(out) > 1 and any(k == "page" for k, _a in out):
        raise ValueError("all@OFFSET is one page of every warp in entry-time order: send it "
                         "alone (no other selector beside it)")
    return out


def _parse_points(points):
    if points is None or points == "default":
        return None
    if points == "all":
        return "all"
    if isinstance(points, str):
        try:
            points = [int(x) for x in points.replace(" ", "").split(",") if x]
        except ValueError:
            points = None
    if (not isinstance(points, (list, tuple)) or not points
            or any(isinstance(p, bool) or not isinstance(p, int) or p < 0 for p in points)):
        raise ValueError("the warp table's points must be 'all' or point ids "
                         "(ints, as ktime-report's per-point table numbers them)")
    return tuple(dict.fromkeys(points))


def validate_options(warp_table=None, cols=None, points=None, by_sm=False,
                     long=False) -> dict:
    """Check the table's knobs once for the CLI and the serve op; ``warp_table`` None with
    ``by_sm`` gives SM rows alone, ``long`` adds per-firing rows. ValueError names the fix."""
    if warp_table is False:
        warp_table = None
    if not isinstance(by_sm, bool):
        raise ValueError("'by_sm' must be true or false (true adds one row per SM)")
    if long is None:
        long = False
    if not isinstance(long, bool):
        raise ValueError("'warp_long' must be true or false (true adds one row per kept "
                         "firing of each loop point column)")
    if warp_table is None and not by_sm:
        raise ValueError("ask for warp rows (warp_table) or SM rows (by_sm)")
    if warp_table is None and (cols is not None or points is not None or long):
        raise ValueError("the warp columns (warp_cols, warp_points, warp_long) shape the warp "
                         "rows: add warp_table (--warp-table)")
    cols = "gap" if cols is None else cols
    if cols not in COLS:
        raise ValueError("the warp table's columns must be 'gap' (cycles since the previous "
                         "point column, the default), 'at' (cycles from the warp's entry) or "
                         "'wait' (the home firing's wait: post - pre - its clock constant)")
    return {"select": None if warp_table is None else parse_select(warp_table),
            "select_text": None if warp_table is None else (
                DEFAULT_SELECT if warp_table in (True, "default") else
                ",".join(t for t in str(warp_table).replace(" ", "").split(",") if t)),
            "cols": cols, "points": _parse_points(points), "by_sm": by_sm, "long": long}


def _out(x):
    if x is None:
        return None
    if isinstance(x, float):
        return int(x) if x.is_integer() else round(x, 1)
    return x


def _cell(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return str(int(x)) if x.is_integer() else f"{x:.1f}"
    if isinstance(x, (list, tuple)):
        return ".".join(str(v) for v in x)
    return str(x)


def _median_py(xs):
    """``ktime_activity.median`` without its per-value check: detailed captures feed millions."""
    a = sorted(xs)
    if not a:
        return None
    h = len(a) >> 1
    return a[h] if len(a) % 2 else (a[h - 1] + a[h]) / 2


def _median_native(xs):
    if not xs:
        return None
    lib = _kscope_native.library()
    arr = array.array("d", xs)
    out = ctypes.c_double()
    ptr = (ctypes.c_double * len(arr)).from_buffer(arr)
    rc = lib.ks_ktime_median(ptr, len(arr), ctypes.byref(out))
    if rc == 2:
        return None
    if rc != 0:
        raise RuntimeError(f"libtracedec: ks_ktime_median failed (rc {rc})")
    val = float(out.value)
    if len(arr) % 2 == 1 and val.is_integer() and type(xs[0]) is int:
        return int(val)
    return val


#: Below this many values the Python median is the faster one: one native call has a fixed cost that a small list
#: never earns back (the host, 2026-12-06: native 2.2 times slower at 1,024 values, 2 times faster at 4,096).
_NATIVE_MEDIAN_MIN = 2048


def _median(xs):
    """``ktime_activity.median`` without its per-value check: detailed captures feed millions."""
    if len(xs) < _NATIVE_MEDIAN_MIN:
        return _median_py(xs)
    return _kscope_native.run(
        "ktime_warps._median",
        lambda: _median_py(xs),
        lambda: _median_native(xs),
        lambda a, b: None if a == b else f"median differs: py={a!r} vs nat={b!r}",
    )


def _class_col(c: str) -> str:
    return "w_" + (_CLASS_COL.get(c) or re.sub(r"[^a-z0-9]", "", str(c).lower()) or "x")


def _loop_mode(pt: dict) -> Optional[str]:
    return pt.get("loop_mode") or pt.get("loop") or None


# D17 phase 2 (docs/KTIME_PLAN.md): a point the direct log holds writes no word of its own; the
# engine decodes the warp's log into ``warps[].log.samples`` (entry-relative, oldest first) and
# marks the point ``log: {tag, K, overflow}``. This is the one reader of those samples for the
# warp table and ktime_db.py; a logged point's home is its last kept firing.

#: a kept pair with bad clocks still fired (direct_log._TIMING_ERRORS): one firing, no wait
LOG_TIMING_ERRORS = ("post before pre",)


def log_of(pt: dict) -> Optional[dict]:
    """``{tag, K, overflow}`` when the direct log holds the point's firings, else None."""
    lg = pt.get("log") if isinstance(pt, dict) else None
    return lg if isinstance(lg, dict) and A.num(lg.get("tag")) is not None else None


def _log_scan(warp: dict) -> Tuple[Dict[Any, list], Dict[Any, int], Dict[Any, Any]]:
    """One pass over a warp's log samples -> ``(index, named, first)``: kept firings by point
    id, entries the decoder named but could not pair (key None: no point), and the seq of each
    id's first named entry (-1 if none)."""
    lg = warp.get("log") if isinstance(warp, dict) else None
    samples = lg.get("samples") if isinstance(lg, dict) else None
    out: Dict[Any, list] = {}
    named: Dict[Any, int] = {}
    first: Dict[Any, Any] = {}
    if not isinstance(samples, list):
        return out, named, first
    for s in samples:
        if not isinstance(s, dict):
            continue
        err = s.get("error")
        bad = bool(err) and A._truthy(err)
        pid = A.num(s.get("pid"))
        if bad and err not in LOG_TIMING_ERRORS:
            named[pid] = named.get(pid, 0) + 1
            sq = A.num(s.get("seq"))
            sq = -1 if sq is None else sq
            first[pid] = sq if pid not in first else min(first[pid], sq)
            continue
        if pid is None:
            continue
        seq = A.num(s.get("seq"))
        if "stamp" in s:
            c = A.num(s.get("stamp"))
            if c is not None:
                out.setdefault(pid, []).append((seq, c, c, None))
            continue
        a, b = A.num(s.get("pre")), A.num(s.get("post"))
        if a is None or b is None:
            continue
        wt = None if bad else A.num(s.get("wait"))
        out.setdefault(pid, []).append((seq, min(a, b), max(a, b), wt))
    return out, named, first


def log_index(warp: dict) -> Dict[Any, List[Tuple[Any, Any, Any, Any]]]:
    """Every kept firing of the warp's log by point id, oldest first:
    ``{pid: [(seq, c0, c1, wait), ...]}``. ``seq`` is the warp's firing count over all logged
    points; ``c0``/``c1`` the first and last stamp from entry; ``wait`` None for a single stamp
    or a post before its pre. Named-but-unpaired entries are not firings."""
    return _log_scan(warp)[0]


def log_named(warp: dict) -> Dict[Any, int]:
    """Log entries the decoder named per point id (None: no point)."""
    return _log_scan(warp)[1]


def log_firings(warp: dict, pt: dict, index: Optional[dict] = None
                ) -> List[Tuple[Any, Any, Any, Any]]:
    """Kept firings of logged point ``pt`` in ``warp``, oldest first; [] when not logged."""
    if log_of(pt) is None:
        return []
    if index is None:
        index = log_index(warp)
    return index.get(A.num(pt.get("id"))) or []


def _log_exact(warp: dict, pt: dict, named: Optional[dict]) -> bool:
    """The log kept every entry of ``pt`` as a firing: no overflow, no named entry of ``pt``
    or of no point."""
    lg = warp.get("log") if isinstance(warp.get("log"), dict) else None
    if lg is None or A._truthy(lg.get("full")):
        return False
    if named is None:
        named = log_named(warp)
    return not named.get(A.num(pt.get("id"))) and not named.get(None)


def log_iters(warp: dict, pt: dict, firings: list, named: Optional[dict] = None,
              first: Optional[dict] = None) -> List[Optional[int]]:
    """Each kept firing's 0-based number among the point's own firings, where the log proves it
    (every earlier firing kept and no earlier named entry of this point or of none), else None.
    An overflowed ring dropped firings without saying whose."""
    lg = warp.get("log") if isinstance(warp.get("log"), dict) else None
    rec = log_of(pt)
    if lg is None or rec is None or not firings:
        return [None] * len(firings)
    if first is None:
        first = _log_scan(warp)[2]
    pid = A.num(pt.get("id"))
    cut = min((first[k] for k in (pid, None) if k in first), default=None)
    full = A._truthy(lg.get("full"))
    k = A.num(rec.get("K"))
    if full and (rec.get("overflow") != "cap" or k is None):
        return [None] * len(firings)
    return [i if seq is not None and (cut is None or seq < cut)
            and (not full or seq < k - 1) else None
            for i, (seq, *_r) in enumerate(firings)]


def log_unread(doc: dict, specs, fired) -> List[Any]:
    """Logged points with no kept firing that may still have fired (an overflowed log, or a
    named entry of the point or of no point): not "never fired"."""
    logged = [sp.pid for sp in specs if log_of(sp.pt) is not None and sp.pid not in fired]
    if not logged:
        return []
    full, named = False, set()
    for w in A.warps_of(doc):
        lg = w.get("log") if isinstance(w.get("log"), dict) else None
        if lg is None:
            continue
        full = full or A._truthy(lg.get("full"))
        for x in lg.get("samples") or ():
            if (isinstance(x, dict) and A._truthy(x.get("error"))
                    and x.get("error") not in LOG_TIMING_ERRORS):
                named.add(A.num(x.get("pid")))
    anon = None in named
    return [pid for pid in logged if full or anon or A.num(pid) in named]


def _log_cells(warp: dict, sp, index: Optional[dict] = None,
               named: Optional[dict] = None) -> Tuple[Optional[float], Optional[float]]:
    """:func:`_loop_cells` of a logged point: (n, wait) when :func:`_log_exact`, else
    (None, None); the wait is None for single stamps or bad clocks."""
    if not _log_exact(warp, sp.pt, named):
        return None, None
    f = log_firings(warp, sp.pt, index)
    n = len(f)
    if not n or sp.pl[0] is None or any(x[3] is None for x in f):
        return (n or None), None
    return n, sum(x[3] for x in f)


def _word(warp: dict, idx):
    k = A.num(idx)
    if k is None:
        return None
    k = int(k)
    fl = warp.get("fired")
    if isinstance(fl, list) and 0 <= k < len(fl) and not A._truthy(fl[k]):
        return None
    return A.num(A._item(warp.get("clocks"), k))


def _loop_cells(warp: dict, sp, log_ix: Optional[dict] = None,
                log_nm: Optional[dict] = None) -> Tuple[Optional[float], Optional[float]]:
    """``(n, total wait)`` of one loop point in one warp, None where not every firing is had."""
    pt = sp.pt
    if log_of(pt) is not None:
        return _log_cells(warp, sp, log_ix, log_nm)
    if sp.rg or sp.sr:
        entries = A.ring_entries(warp, pt)
        if sp.sr:
            # a wrapped ring dropped batches, and an unreadable batch may hold this point
            ring = warp.get("ring") if isinstance(warp.get("ring"), dict) else {}
            samples = ring.get("samples") if isinstance(ring.get("samples"), list) else []
            if (ring.get("wrapped") or not entries
                    or any(isinstance(x, dict) and A._truthy(x.get("error")) for x in samples)):
                return None, None
            n = len(entries)
        else:
            n = _word(warp, sp.rg["count"])
            if n is None or len(entries) < n:
                return n, None
        tot = 0
        for e in entries:
            m = A.mark_of(warp, pt, e["pl"], e)
            w = m.get("w") if m.get("fired") else None
            if w is None or w["wrapped"]:
                # single stamps measure no wait; a firing missing a stamp leaves the total unknown
                return n, None
            tot += w["wait"]
        return n, tot
    st = pt.get("stats") if isinstance(pt.get("stats"), dict) else None
    if not st:
        return None, None
    count = _word(warp, st.get("count"))
    fires = _word(warp, st.get("fires")) if st.get("fires") is not None else count
    if st.get("sum") is None:
        return count, None
    s = _word(warp, st.get("sum"))
    if fires is None or s is None:
        return fires, None
    return fires, max(0, s - fires * (sp.k or 0))


def _shard_residual(doc: dict, sid):
    """A shard's residual into shard 0's frame (``ktimeline.js`` ``shardResidual``), or None."""
    for sh in doc.get("shards") or ():
        if isinstance(sh, dict) and A.num(sh.get("id")) == A.num(sid):
            r = A.num(sh.get("residual_cycles"))
            if r is not None:
                return r
            d = sh.get("anchor_drift")
            return A.num(d.get("max_cycles")) if isinstance(d, dict) else None
    return None


def _timeline_key(at, kind, pid):
    return (at, 0 if kind == "entry" else 2 if kind == "exit" else 1, pid)


class _Warp:
    __slots__ = ("i", "wid", "cta", "sm", "smsp", "lo", "hi", "shift", "homes", "loops",
                 "cls", "xl", "entry", "exit", "shard")


def _collect(doc: dict, specs) -> Tuple[List[_Warp], dict]:
    org = A.time_origins(doc)
    loop_specs = [sp for sp in specs if (sp.rg or sp.sr or isinstance(sp.pt.get("stats"), dict)
                                         or log_of(sp.pt) is not None)]
    log_specs = [sp for sp in specs if log_of(sp.pt) is not None]
    by_id = {sp.pid: sp for sp in specs}
    out = []
    for i, w in enumerate(A.warps_of(doc)):
        # one log scan feeds the Timeline marks and this table's homes and cells
        log_ix, log_nm, _first = _log_scan(w) if log_specs else (None, None, None)
        lo, hi, _waits, pos = A.warp_life(w, specs, positions=True, log_index=log_ix)
        r = _Warp()
        r.i = i
        wid = w.get("warp", w.get("slot"))
        r.wid = wid if A.num(wid) is not None else i
        r.cta, r.smsp = w.get("cta"), A.num(w.get("smsp"))
        r.sm = A.num(w.get("smid"))
        r.lo, r.hi = lo, hi
        r.shift = A.shift_of(w, org) if org else None
        r.homes = {}
        for pid, c0, c1, wt in pos:
            hw = wt[1] if wt is not None and not wt[4] else None
            r.homes[pid] = (c0, c1, hw)
        for sp in log_specs:
            f = log_firings(w, sp.pt, log_ix)
            if f:
                r.homes[sp.pid] = f[-1][1:]
        # entry/exit stamps: unlike warp_life's extreme-mark fallback, missing cells stay empty
        r.entry = next((r.homes[sp.pid][0] for sp in specs
                        if sp.entry and sp.pid in r.homes), None)
        r.exit = next((r.homes[sp.pid][1] for sp in specs
                       if sp.exit and sp.pid in r.homes), None)
        r.shard = w.get("shard") if w.get("shard") is not None else 0
        r.loops = {sp.pid: _loop_cells(w, sp, log_ix, log_nm) for sp in loop_specs}
        # Waits per class from the warp's own launch (other shards left out); a loop point adds
        # its wait over every firing when known, else its kept firing; a wrapped clock makes
        # its classes unknown.
        cls: Dict[str, Optional[float]] = {}
        for pid, (_c0, _c1, hw) in r.homes.items():
            sp = by_id[pid]
            if not sp.wait_kind or sp.shard != r.shard or sp.pl[0] is None:
                continue
            tw = r.loops.get(pid, (None, None))[1]
            v = tw if tw is not None else hw
            for t in sp.types:
                if t == "all":
                    continue
                if v is None or (t in cls and cls[t] is None):
                    cls[t] = None
                else:
                    cls[t] = cls.get(t, 0) + v
        r.cls = cls
        xb = A.exit_block_of(w)
        r.xl = xb["c0"] - hi if xb and hi is not None else None
        out.append(r)
    return out, {"org": org}


def _cy(r: _Warp):
    if r.entry is None or r.exit is None or r.exit < r.entry:
        return None
    return r.exit - r.entry


_ORIG_CY = _cy


def _t0(r: _Warp):
    return None if r.entry is None or r.shift is None else r.shift + r.entry


def _end(r: _Warp):
    if r.exit is None or r.shift is None or _cy(r) is None and r.entry is not None:
        return None
    return r.shift + r.exit


def _gaps(r: _Warp, order: List[Any], shard_of: Dict[Any, Any]) -> Dict[Any, float]:
    """Gap cells over ``order``: each fired column's last stamp minus the previous fired
    column's in the same shard, starting at the entry stamp (empty without one)."""
    prev: Dict[Any, Any] = {}
    out = {}
    for pid in order:
        h = r.homes.get(pid)
        if h is None:
            continue
        sh = shard_of.get(pid, 0)
        base = prev.get(sh, r.entry)
        out[pid] = None if base is None else h[1] - base
        prev[sh] = h[1]
    return out


def _select_py(recs: List[_Warp], sel) -> Tuple[List[Tuple[str, _Warp]], List[str], int]:
    """``[(tag, warp)]`` the selectors choose (each warp once, at most ROWS_MAX), notes on
    what was missing, and how many warps they chose."""
    # a lone page needs only entry order: ranking 100k warps costs ~0.5 s a page
    page = [k for k, _a in sel] == ["page"]
    by_cy = [] if page else sorted((r for r in recs if _cy(r) is not None),
                                   key=lambda r: (_cy(r), r.i))
    by_t0 = sorted((r for r in recs if _t0(r) is not None), key=lambda r: (_t0(r), r.i))
    by_end = [] if page else sorted((r for r in recs if _end(r) is not None),
                                    key=lambda r: (-_end(r), r.i))
    rows: List[Tuple[str, _Warp]] = []
    seen = set()
    notes: List[str] = []
    selected = 0

    def add(tag, rs):
        nonlocal selected
        for r in rs:
            if r.i in seen:
                continue
            seen.add(r.i)
            selected += 1
            if len(rows) < ROWS_MAX:
                rows.append((tag, r))
    for kind, arg in sel:
        tag = _TAG[kind]
        if (kind == "sample" and not by_t0) or (kind == "latest" and not by_end):
            raise ValueError(f"{kind}:{arg} needs {'entry' if kind == 'sample' else 'exit'} "
                             "times: warps[].t0_ns and summary.clock_ghz (run ktime with "
                             "timebase on) and a fired "
                             f"{'entry' if kind == 'sample' else 'exit'} stamp")
        if kind == "slowest":
            add(tag, by_cy[::-1][:arg])
        elif kind == "fastest":
            add(tag, by_cy[:arg][::-1])
        elif kind == "median":
            c = (len(by_cy) - 1) // 2
            a = max(0, min(c - (arg - 1) // 2, len(by_cy) - arg))
            add(tag, by_cy[a:a + arg][::-1])
        elif kind == "sample":
            # evenly spaced in time: a burst of entries is one sample, not many
            ts = [_t0(r) for r in by_t0]
            lo_t, hi_t = ts[0], ts[-1]
            idx = []
            for k in range(arg):
                at = lo_t + (hi_t - lo_t) * (k / (arg - 1) if arg > 1 else 0.5)
                j = min(bisect.bisect_left(ts, at), len(ts) - 1)
                if j not in idx:
                    idx.append(j)
            add(tag, [by_t0[j] for j in idx])
        elif kind == "latest":
            add(tag, by_end[:arg])
        elif kind in ("sm", "cta"):
            lo, hi = arg
            key = (lambda r: r.sm) if kind == "sm" else (lambda r: r.cta)
            got = [r for r in recs if isinstance(key(r), (int, float))
                   and not isinstance(key(r), bool) and lo <= key(r) <= hi]
            if not got:
                notes.append(f"{kind}:{lo}" + (f"-{hi}" if hi != lo else "")
                             + ": no warp of this capture")
            got.sort(key=lambda r: (_t0(r) if _t0(r) is not None else float("inf"), r.i))
            add(tag, got)
        elif kind in ("all", "page"):
            # entry order, then warps without an entry time in document order: what all@OFFSET pages
            placed_i = {r.i for r in by_t0}
            order = by_t0 + [r for r in recs if r.i not in placed_i]
            if kind == "all":
                add(tag, order)
                continue
            n = len(order)
            part = order[arg:arg + ROWS_MAX]
            if part:
                notes.append(f"all@{arg}: rows {arg}..{arg + len(part) - 1} (entry-time "
                             f"order) of {n} warps; " + (
                                 f"next page: all@{arg + ROWS_MAX}" if arg + ROWS_MAX < n
                                 else "the last page"))
            else:
                notes.append(f"all@{arg}: past the end: {n} warps" + (
                    f" (the last page is all@{(n - 1) // ROWS_MAX * ROWS_MAX})" if n else ""))
            add(tag, part)
        else:
            got = [r for r in recs if r.wid == arg]
            if not got:
                ids = sorted(r.wid for r in recs if isinstance(r.wid, int))
                notes.append(f"warp {arg}: not in this capture"
                             + (f" ({len(ids)} warps, ids {ids[0]}..{ids[-1]})" if ids else ""))
            add(tag, got)
    if selected > len(rows):
        notes.append(f"the first {ROWS_MAX} of {selected} selected warps are listed")
        notes.append(f"next page: all@{ROWS_MAX} ({len(recs)} warps in entry-time order)"
                     if [k for k, _a in sel] == ["all"] else
                     f"all@OFFSET pages every warp in entry-time order ({len(recs)} warps)")
    return rows, notes, selected


_SEL_KIND_CODE = {"slowest": 0, "fastest": 1, "median": 2, "sample": 3, "latest": 4}


def _select_native(recs: List[_Warp], sel) -> Tuple[List[Tuple[str, _Warp]], List[str], int]:
    lib = _kscope_native.library()
    n = len(recs)
    ranked_reqs = [(idx, _SEL_KIND_CODE[k], arg) for idx, (k, arg) in enumerate(sel) if k in _SEL_KIND_CODE]
    ranked_results: Dict[int, List[_Warp]] = {}

    if ranked_reqs:
        cy_arr = array.array("d", (0.0 if _cy(r) is None else float(_cy(r)) for r in recs))
        has_cy = bytes(0 if _cy(r) is None else 1 for r in recs)
        t0_arr = array.array("d", (0.0 if _t0(r) is None else float(_t0(r)) for r in recs))
        has_t0 = bytes(0 if _t0(r) is None else 1 for r in recs)
        end_arr = array.array("d", (0.0 if _end(r) is None else float(_end(r)) for r in recs))
        has_end = bytes(0 if _end(r) is None else 1 for r in recs)

        reqs_buf = bytearray(len(ranked_reqs) * 8)
        for ri, (_sidx, kc, arg) in enumerate(ranked_reqs):
            struct.pack_into("<II", reqs_buf, ri * 8, kc, arg)

        f64p = lambda a: (ctypes.c_double * len(a)).from_buffer(a) if a else ctypes.POINTER(ctypes.c_double)()
        u8p = lambda b: (ctypes.c_uint8 * len(b)).from_buffer_copy(b) if b else ctypes.POINTER(ctypes.c_uint8)()
        reqs_c = (_kscope_native.CKsWarpSelectReq * len(ranked_reqs)).from_buffer(reqs_buf)

        h = _kscope_native.Handle(lib.ks_ktime_warp_select_free)
        try:
            lib.ks_ktime_warp_select(
                f64p(cy_arr), u8p(has_cy),
                f64p(t0_arr), u8p(has_t0),
                f64p(end_arr), u8p(has_end),
                n, reqs_c, len(ranked_reqs), h.ref,
            )
            if not h.ptr:
                raise RuntimeError("libtracedec: ks_ktime_warp_select returned no handle")
            s = lib.ks_ktime_warp_select_summary(h.ptr).contents
            if s.status == 2:
                arg = next(arg for _, kc, arg in ranked_reqs if kc == 3)
                raise ValueError(
                    f"sample:{arg} needs entry times: warps[].t0_ns and summary.clock_ghz "
                    "(run ktime with timebase on) and a fired entry stamp"
                )
            if s.status == 3:
                arg = next(arg for _, kc, arg in ranked_reqs if kc == 4)
                raise ValueError(
                    f"latest:{arg} needs exit times: warps[].t0_ns and summary.clock_ghz "
                    "(run ktime with timebase on) and a fired exit stamp"
                )
            if s.status != 0:
                raise RuntimeError(f"libtracedec: ks_ktime_warp_select failed (status {s.status})")
            offs = struct.unpack(f"<{s.offs_len}I", ctypes.string_at(s.offs_ptr, s.offs_len * 4))
            idxs = struct.unpack(f"<{s.idx_len}I", ctypes.string_at(s.idx_ptr, s.idx_len * 4)) if s.idx_len else ()
            for ri, (sidx, _kc, _arg) in enumerate(ranked_reqs):
                ranked_results[sidx] = [recs[j] for j in idxs[offs[ri]:offs[ri + 1]]]
        finally:
            h.free()

    need_all_order = any(k in ("all", "page") for k, _ in sel)
    by_t0 = sorted((r for r in recs if _t0(r) is not None), key=lambda r: (_t0(r), r.i)) if need_all_order else None

    rows: List[Tuple[str, _Warp]] = []
    seen = set()
    notes: List[str] = []
    selected = 0

    def add(tag, rs):
        nonlocal selected
        for r in rs:
            if r.i in seen:
                continue
            seen.add(r.i)
            selected += 1
            if len(rows) < ROWS_MAX:
                rows.append((tag, r))

    for sidx, (kind, arg) in enumerate(sel):
        tag = _TAG[kind]
        if sidx in ranked_results:
            add(tag, ranked_results[sidx])
        elif kind in ("sm", "cta"):
            lo, hi = arg
            key = (lambda r: r.sm) if kind == "sm" else (lambda r: r.cta)
            got = [r for r in recs if isinstance(key(r), (int, float))
                   and not isinstance(key(r), bool) and lo <= key(r) <= hi]
            if not got:
                notes.append(f"{kind}:{lo}" + (f"-{hi}" if hi != lo else "")
                             + ": no warp of this capture")
            got.sort(key=lambda r: (_t0(r) if _t0(r) is not None else float("inf"), r.i))
            add(tag, got)
        elif kind in ("all", "page"):
            placed_i = {r.i for r in by_t0}
            order = by_t0 + [r for r in recs if r.i not in placed_i]
            if kind == "all":
                add(tag, order)
                continue
            nn = len(order)
            part = order[arg:arg + ROWS_MAX]
            if part:
                notes.append(f"all@{arg}: rows {arg}..{arg + len(part) - 1} (entry-time "
                             f"order) of {nn} warps; " + (
                                 f"next page: all@{arg + ROWS_MAX}" if arg + ROWS_MAX < nn
                                 else "the last page"))
            else:
                notes.append(f"all@{arg}: past the end: {nn} warps" + (
                    f" (the last page is all@{(nn - 1) // ROWS_MAX * ROWS_MAX})" if nn else ""))
            add(tag, part)
        else:
            got = [r for r in recs if r.wid == arg]
            if not got:
                ids = sorted(r.wid for r in recs if isinstance(r.wid, int))
                notes.append(f"warp {arg}: not in this capture"
                             + (f" ({len(ids)} warps, ids {ids[0]}..{ids[-1]})" if ids else ""))
            add(tag, got)
    if selected > len(rows):
        notes.append(f"the first {ROWS_MAX} of {selected} selected warps are listed")
        notes.append(f"next page: all@{ROWS_MAX} ({len(recs)} warps in entry-time order)"
                     if [k for k, _a in sel] == ["all"] else
                     f"all@OFFSET pages every warp in entry-time order ({len(recs)} warps)")
    return rows, notes, selected


def _diff_select(a, b) -> Optional[str]:
    ra, na, sa = a
    rb, nb, sb = b
    if (na, sa) != (nb, sb):
        return f"notes/selected differ: py=({na}, {sa}) vs nat=({nb}, {sb})"
    if [(t, r.i) for t, r in ra] != [(t, r.i) for t, r in rb]:
        return "selected rows differ"
    return None


def _select(recs: List[_Warp], sel) -> Tuple[List[Tuple[str, _Warp]], List[str], int]:
    """``[(tag, warp)]`` the selectors choose (each warp once, at most ROWS_MAX), notes on
    what was missing, and how many warps they chose."""
    if _cy is not _ORIG_CY:
        return _select_py(recs, sel)
    return _kscope_native.run(
        "ktime_warps._select",
        lambda: _select_py(recs, sel),
        lambda: _select_native(recs, sel),
        _diff_select,
    )


def build(doc: dict, *, select=None, select_text: Optional[str] = None, cols: str = "gap",
          points=None, by_sm: bool = False, long: bool = False) -> dict:
    """The ``kernelscope/ktime_warps@1`` table of one capture; ValueError names the fix."""
    if cols not in COLS:
        raise ValueError(f"cols must be one of {list(COLS)}")
    if long and select is None:
        raise ValueError("the long form lists the firings of the warp rows: add warp_table")
    specs = A.compile_points(doc, by="class")
    by_id = {sp.pid: sp for sp in specs}
    recs, ctx = _collect(doc, specs)
    org = ctx["org"]
    g0 = min((_t0(r) for r in recs if _t0(r) is not None), default=None)
    placed = [r for r in recs if _t0(r) is not None]
    ghz = A.clock_ghz(doc)
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    timed = sum(1 for r in recs if _cy(r) is not None)
    out: Dict[str, Any] = {
        "schema": SCHEMA, "kernel": doc.get("kernel") or doc.get("symbol"),
        "arch": doc.get("arch"), "gpu_type": doc.get("gpu_type"), "launch": doc.get("launch"),
        "capture_mode": doc.get("capture_mode") or "detailed",
        "warps_total": doc.get("warps_total"), "warps_captured": doc.get("warps_captured"),
        "warps": len(recs), "timed": timed, "placed": len(placed),
        "clock_ghz": ghz, "frame": _frame(doc, recs, org, ghz), "cols": cols}
    notes: List[str] = []
    if select is not None:
        out.update(_warp_rows(doc, recs, specs, by_id, select, select_text, cols, points,
                              g0, ctx, notes, long))
    if by_sm:
        out["by_sm"] = _by_sm(recs, g0)
    out["notes"] = notes
    xb_info = D._exit_block_info(doc, [r.xl for r in recs if r.xl is not None])
    out["exit_block"] = xb_info
    # a run with no label may still lead with a schedule warning, as it would with a label
    out["legend"] = _not_rescheduled(doc) + _legend(out, doc, s, xb_info)
    from .ktime_lens import with_schedule_label
    return with_schedule_label(doc, out)       # the reported case: render prints it first, too


def _not_rescheduled(doc: dict) -> List[str]:
    """The warning of a dual copy built as proven although the request asked to reschedule
    (warning code schedule_not_rescheduled). That run has no label, so the table leads with
    this warning where a label would stand."""
    from .ktime.warning_codes import code_warning
    return [w for w in doc.get("warnings") or []
            if isinstance(w, str) and code_warning(w).code == "schedule_not_rescheduled"]


def _frame(doc, recs, org, ghz) -> Optional[str]:
    if org is None:
        return None
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    cg = s.get("clock_ghz") if isinstance(s.get("clock_ghz"), dict) else {}
    if org.get("cy_abs") is not None:
        rms = A.num(cg.get("residual_rms_ns"))
        return ("each SM's clock, one fitted offset per SM vs the globaltimer"
                + (f", rms {rms:.0f} ns" if rms is not None else ""))
    tick = cg.get("tick_ns")
    return "globaltimer x clock" + (f", {tick} ns tick" if tick else "") + " across SMs"


def _point_cols(doc, recs, specs, by_id, points, cols, notes):
    """Shown point ids in timeline order, the timeline positions, and how they were chosen."""
    fired: Dict[Any, List[float]] = {}
    lasts: Dict[Any, List[float]] = {}
    for r in recs:
        for pid, h in r.homes.items():
            fired.setdefault(pid, []).append(h[0])
            lasts.setdefault(pid, []).append(h[1])
    at = {pid: _median(xs) for pid, xs in fired.items()}
    last = {pid: _median(xs) for pid, xs in lasts.items()}
    # `gap` columns follow median last stamps (its cells difference last stamps, so an
    # enclosing bracket comes after what it encloses); `at` and `wait` follow first stamps.
    # Exits go last either way.
    key = last if cols == "gap" else at
    order = sorted((pid for pid in at if by_id[pid].kind != "entry"),
                   key=lambda pid: (by_id[pid].exit,
                                    _timeline_key(key[pid], by_id[pid].kind, pid)))
    unread = set(log_unread(doc, specs, fired))
    unfired = [sp.pid for sp in specs if sp.pid not in fired and sp.pid not in unread]
    shard_of = {sp.pid: sp.shard for sp in specs}
    how = None
    if points == "all" or (points is None and len(order) <= POINTS_DEFAULT):
        shown = order
        how = f"every fired point ({len(order)})"
    elif points is None and cols == "wait":
        waits: Dict[Any, List[float]] = {}
        for r in recs:
            for pid, h in r.homes.items():
                if h[2] is not None:
                    waits.setdefault(pid, []).append(h[2])
        med = {pid: _median(v) for pid, v in waits.items() if pid in key}
        keep = set(sorted(med, key=lambda pid: (-med[pid], str(pid)))[:POINTS_DEFAULT])
        shown = [pid for pid in order if pid in keep]
        how = (f"{len(shown)} of {len(order)} points, the largest median waits "
               "(--warp-points all|ids)")
    elif points is None:
        fine: Dict[Any, List[float]] = {}
        for r in recs:
            for pid, g in _gaps(r, order, shard_of).items():
                if g is not None:
                    fine.setdefault(pid, []).append(g)
        med = {pid: _median(v) for pid, v in fine.items()}
        exits = [pid for pid in order if by_id[pid].exit]
        rest = sorted((pid for pid in order if not by_id[pid].exit),
                      key=lambda pid: (-(med.get(pid) or 0), pid))
        keep = set(exits) | set(rest[:max(0, POINTS_DEFAULT - len(exits))])
        shown = [pid for pid in order if pid in keep]
        how = (f"{len(shown)} of {len(order)} points, the exits + largest median gaps "
               "(--warp-points all|ids)")
    else:
        known = {sp.pid for sp in specs}
        bad = [p for p in points if p not in known]
        if bad:
            raise ValueError(f"no point {bad} in this capture (points "
                             f"{sorted(known, key=str)[:40]})")
        # a point asked for by id keeps its column, empty where it never fired
        want = set(points)
        shown = [pid for pid in order if pid in want] + [
            p for p in points if p not in fired and by_id[p].kind != "entry"]
        how = f"points {list(points)}" + (" (entry is t0)" if any(
            by_id[p].kind == "entry" for p in points) else "")
    return shown, at, order, unfired, how


def _warp_rows(doc, recs, specs, by_id, select, select_text, cols, points, g0, ctx, notes,
               long=False):
    shown, at, _order, unfired, how = _point_cols(doc, recs, specs, by_id, points, cols, notes)
    rows_sel, sel_notes, n_selected = _select(recs, select)
    notes.extend(sel_notes)
    shard_of = {sp.pid: sp.shard for sp in specs}
    n_word_seen = set()
    pcols: List[Tuple[str, Any, str]] = []      # (name, pid, what)
    for pid in shown:
        sp = by_id[pid]
        pcols.append((f"p{pid}", pid, "cell"))
        logged = log_of(sp.pt) is not None
        if not (sp.rg or sp.sr or logged or isinstance(sp.pt.get("stats"), dict)):
            continue
        st = sp.pt.get("stats") if isinstance(sp.pt.get("stats"), dict) else {}
        n_key = (("fires", pid) if st.get("fires") is not None
                 else ("count", A.num(st.get("count"))) if st else ("ring", pid))
        if n_key not in n_word_seen:
            n_word_seen.add(n_key)
            pcols.append((f"p{pid}n", pid, "n"))
        if sp.rg or sp.sr or logged or st.get("sum") is not None:
            pcols.append((f"p{pid}w", pid, "w"))
    classes = []
    own = {r.shard for r in recs}
    for sp in specs:
        if sp.wait_kind and sp.pid in at and sp.shard in own:
            for t in sp.types:
                if t != "all" and t not in classes:
                    classes.append(t)
    classes.sort(key=lambda c: (list(_CLASS_COL).index(c) if c in _CLASS_COL else 99, c))
    smsp = any(r.smsp is not None for r in recs)
    columns = (["sel", "warp", "cta", "sm"] + (["smsp"] if smsp else [])
               + ["t0", "end", "cy"] + [c[0] for c in pcols]
               + [_class_col(c) for c in classes])

    def cells(r: _Warp) -> Dict[str, Any]:
        v: Dict[str, Any] = {}
        v["t0"] = None if _t0(r) is None or g0 is None else _t0(r) - g0
        v["end"] = None if _end(r) is None or g0 is None else _end(r) - g0
        v["cy"] = _cy(r)
        gaps = _gaps(r, shown, shard_of) if cols == "gap" else None
        for name, pid, what in pcols:
            h = r.homes.get(pid)
            if what == "cell":
                # at: the home's first stamp from entry (what the median timeline reads);
                # wait: post - pre - const
                v[name] = None if h is None else (gaps.get(pid) if gaps is not None
                                                  else h[2] if cols == "wait" else h[0])
            else:
                lp = r.loops.get(pid)
                v[name] = None if lp is None else lp[0 if what == "n" else 1]
        for c in classes:
            v[_class_col(c)] = r.cls.get(c)
        return v
    per = [cells(r) for r in recs]
    p50 = {"sel": "p50"}
    for c in columns[1:]:
        if c in ("warp", "cta", "sm", "smsp", "t0", "end"):
            p50[c] = None
            continue
        p50[c] = _median([v[c] for v in per if v.get(c) is not None])
    table = [[_out(p50.get(c)) for c in columns]]
    for tag, r in rows_sel:
        v = per[r.i]
        ident = {"sel": tag, "warp": r.wid, "cta": r.cta, "sm": _out(r.sm), "smsp": _out(r.smsp)}
        table.append([ident[c] if c in ident else _out(v.get(c)) for c in columns])
    legend_pts = []
    for name, pid, what in pcols:
        if what != "cell":
            continue
        sp = by_id[pid]
        pt = sp.pt
        legend_pts.append({"col": name, "id": pid, "row": pt.get("row"), "pc": pt.get("pc"),
                           "kind": pt.get("kind"), "text": pt.get("text"),
                           "classes": [t for t in sp.types if t != "all"]
                           if sp.wait_kind else None,
                           "loop": _loop_mode(pt), "shard": sp.shard or None,
                           "residual": _shard_residual(doc, sp.shard) if sp.shard else None,
                           "at_med": _out(at.get(pid))})
    own = {r.shard for r in recs}
    other = any(sp.wait_kind and sp.shard not in own and sp.pid in at for sp in specs)
    # loop waits held only in part: loops=last, stats without a sum word, a lossy ring
    partial = [sp.pid for sp in specs
               if sp.wait_kind and sp.shard in own and sp.pid in at and _loop_mode(sp.pt)
               and any(r.loops.get(sp.pid, (None, None))[1] is None
                       for r in recs if sp.pid in r.homes)]
    raw = [sp.pid for sp in specs if sp.wait_kind and sp.pid in at and sp.pl[0] is not None
           and sp.k is None]
    out = {"select": select_text, "selected": n_selected, "listed": len(rows_sel),
           "other_shard_waits": other, "partial_loops": partial, "raw_waits": raw,
           "points_shown": how,
           "unfired": unfired, "log_unread": log_unread(doc, specs, at),
           "points": legend_pts, "classes": classes,
           "columns": columns, "rows": table}
    if long:
        out["long"] = _long(doc, [r for _tag, r in rows_sel], [by_id[pid] for pid in shown])
    return out


def _is_loop(sp) -> bool:
    return bool(sp.rg or sp.sr or isinstance(sp.pt.get("stats"), dict) or _loop_mode(sp.pt)
                or log_of(sp.pt) is not None)


def _firings(w: dict, sp, r: _Warp, one_tag: bool = False,
             log_scan: Optional[tuple] = None) -> List[list]:
    """Kept loop firings oldest first as [iter, mark, c0, c1, wait]; iteration numbers only
    where the evidence proves them, and a one-trip loop's first and home rows dedupe."""
    pt = sp.pt
    home = r.homes.get(sp.pid)
    st = pt.get("stats") if isinstance(pt.get("stats"), dict) else None

    def row(it, mark, m):
        wt = m.get("w")
        return [it, mark, m["c0"], m["c1"],
                wt["wait"] if wt is not None and not wt["wrapped"] else None]
    if log_of(pt) is not None:
        ix, nm, first = log_scan if log_scan is not None else _log_scan(w)
        f = log_firings(w, pt, ix)
        return [[it, "log", c0, c1, wt]
                for it, (_seq, c0, c1, wt) in zip(log_iters(w, pt, f, nm, first), f)]
    first: Optional[list] = None
    if sp.fs:
        m = A.mark_of(w, pt, sp.fs)
        if m.get("fired"):
            first = row(None, "first", m)
    ring: List[list] = []
    if sp.rg or sp.sr:
        entries = A.ring_entries(w, pt)
        held = len(entries)
        count = A.num(A._item(w.get("clocks"), sp.rg["count"])) if sp.rg else None
        samples = A.smem_samples(w, pt) if sp.sr else None
        if sp.sr:
            rg = w.get("ring") if isinstance(w.get("ring"), dict) else {}
            every = rg.get("samples") if isinstance(rg.get("samples"), list) else []
            every = [x for x in every if isinstance(x, dict)]
            bad = any(A._truthy(x.get("error")) for x in every)
            one_tag = one_tag and not bad
            whole = not bad and not A._truthy(rg.get("wrapped"))
        for e in entries:
            m = A.mark_of(w, pt, e["pl"], e)
            if not m.get("fired"):
                continue
            if samples is not None:
                seq = A.num(samples[e["t"]].get("seq"))
                it = (int(seq) if one_tag and seq is not None and float(seq).is_integer()
                      else e["t"] if whole else None)
            else:
                it = int(count) - held + e["t"] if count is not None else None
            ring.append(row(it, "ring", m))
    out = ring
    # the home is the ring's newest entry when held, else its own row
    if home is not None and not (ring and (ring[-1][2], ring[-1][3]) == (home[0], home[1])):
        it = None
        if st:
            n = _word(w, st.get("fires")) if st.get("fires") is not None else None
            it = int(n) - 1 if n is not None and n >= 1 else None
        out = out + [[it, "last", home[0], home[1], home[2]]]
    # a loop that ran once holds one firing in both its first-iteration words and its home
    if first is not None and not any((x[2], x[3]) == (first[2], first[3]) for x in out):
        out = [first] + out
    return out


def _long(doc: dict, warps: List[_Warp], sps: list) -> dict:
    """One row per (listed warp, loop point column, kept firing), at most LONG_ROWS_MAX."""
    loops = [sp for sp in sps if _is_loop(sp)]
    docw = A.warps_of(doc)
    tags = {r["tag"] for r in (A.smem_ring_of(pt) for pt in A.points_of(doc)) if r}
    one_tag = len(tags) == 1
    rows: List[list] = []
    total = 0
    logged = any(log_of(sp.pt) is not None for sp in loops)
    for r in warps:
        w = docw[r.i]
        ix = _log_scan(w) if logged else None
        for sp in loops:
            for k, (it, mark, c0, c1, wt) in enumerate(_firings(w, sp, r, one_tag, ix)):
                total += 1
                if len(rows) < LONG_ROWS_MAX:
                    rows.append([r.wid, sp.pid, k, it, mark, _out(c0), _out(c1), _out(wt)])
    return {"columns": list(LONG_COLUMNS), "rows": rows, "total": total, "listed": len(rows),
            "points": [sp.pid for sp in loops]}


def _cta_key(cta):
    if isinstance(cta, (list, tuple)):
        return ("list",) + tuple(_cta_key(v) for v in cta)
    if isinstance(cta, dict):
        return ("dict",) + tuple(sorted((str(k), _cta_key(v)) for k, v in cta.items()))
    return A.map_key(cta)


def _by_sm(recs: List[_Warp], g0) -> dict:
    """One row per SM over warps with both stamps: warps, CTAs, first entry, last exit, busy
    share and mean live warps over the grid span (first entry to last exit), slowest warp."""
    per: Dict[Any, dict] = {}
    left_out = no_sm = 0
    for r in recs:
        if r.sm is None:
            no_sm += 1
            continue
        if _cy(r) is None:
            left_out += 1
            continue
        s = per.setdefault(r.sm, {"warps": 0, "ctas": set(), "iv": [], "slow": None})
        s["warps"] += 1
        if r.cta is not None:
            s["ctas"].add(_cta_key(r.cta))
        if s["slow"] is None or _cy(r) > s["slow"][0]:
            s["slow"] = (_cy(r), r.wid)
        if _t0(r) is not None and g0 is not None:
            s["iv"].append((_t0(r) - g0, _end(r) - g0))
    ends = [_end(r) - g0 for r in recs if g0 is not None and _t0(r) is not None
            and _end(r) is not None]
    span = max(ends) if ends else None
    columns = ["sm", "warps", "ctas", "t0", "end", "busy", "live", "slow", "slowcy"]
    rows = []
    for sm, s in per.items():
        iv = sorted(s["iv"])
        t0 = iv[0][0] if iv else None
        end = max(b for _a, b in iv) if iv else None
        busy = live = None
        if iv and span:
            union, lo, hi = 0, None, None
            for a, b in iv:
                if lo is None:
                    lo, hi = a, b
                elif a <= hi:
                    hi = max(hi, b)
                else:
                    union += hi - lo
                    lo, hi = a, b
            union += hi - lo
            busy = round(100.0 * union / span)
            live = round(sum(b - a for a, b in iv) / span, 1)
        rows.append([_out(sm), s["warps"], len(s["ctas"]), _out(t0), _out(end), busy, live,
                     s["slow"][1], _out(s["slow"][0])])
    rows.sort(key=lambda x: (-(x[4] if x[4] is not None else -1), x[0]))
    return {"columns": columns, "rows": rows, "span": _out(span), "sms": len(rows),
            "left_out": left_out, "no_sm": no_sm}


def _legend(t: dict, doc: dict, s: dict, xb: dict) -> List[str]:
    """The ``#`` lines above the table; kept short, since an agent pays for every byte."""
    L = []
    have = f"{t['warps']} warps ({t['timed']} timed)"
    if t.get("warps_captured") not in (None, t["warps"]):
        have += f", {t['warps_captured']} captured"
    L.append(f"{t['kernel']} {result_gpu_name(t.get('gpu_type'), (D.gpu_identity(doc) or {}).get('device_name')) or '?'} {t.get('arch')} "
             f"{D._launch_text(t.get('launch'))}, {t['capture_mode']}: {have} of "
             f"{t['warps_total']}")
    ghz = t.get("clock_ghz")
    unit = f"cycles @{ghz:.3f} GHz" if ghz else "cycles"
    L.append(f"{unit}; t0,end = entry/exit stamp from the grid's first entry stamp ("
             + (t["frame"] or "blank: no time base") + "); cy = exit - entry; blank = none")
    if "columns" in t:
        shards = any(p.get("shard") for p in t["points"])
        if t["cols"] == "gap":
            exit_shown = any(p.get("kind") == "exit" for p in t["points"])
            L.append("p<id> = gap: the previous p column's last stamp (entry first) to this "
                     "point's last stamp, its wait inside; columns by median last stamp, "
                     "exits last"
                     + (", so a row sums to its exit stamp" if exit_shown and not shards
                        else "")
                     + (" (one chain per launch: a shard-N point's gap runs from the previous "
                        "shard-N column, so each launch's cells sum to its own last stamp)"
                        if shards else "")
                     + "; <0: this warp got there first. p50 = column medians (need not sum)")
        elif t["cols"] == "wait":
            L.append("p<id> = wait: the home firing's post - pre - its clock constant, never "
                     "below 0 (the Timeline's wait); blank: a single stamp or a wrapped span; "
                     "columns in the median timeline's order. p50 = column medians")
        else:
            L.append("p<id> = at: the warp's entry to the point's first stamp (the median "
                     "timeline's frame: p50 is the report's timeline; exits last)")
        if any(p.get("loop") for p in t["points"]):
            L.append("a loop point's cell is its LAST firing (every loop mode)"
                     + ("; the earlier iterations fall in the gap of the loop's first column"
                        if t["cols"] == "gap" else "")
                     + ". p<id>n = firings (stats: the loop's trips); p<id>w = wait over "
                       "every firing: the capture's sum word (totals) or a ring that kept "
                       "every firing; blank otherwise"
                     + ("; a direct log point (loop log): n/w over its warp's kept "
                        "firings, blank where that log overflowed"
                        if any(p.get("loop") == "log" for p in t["points"]) else "")
                     + ("" if "long" in t else "; every kept firing: --warp-long"))
        parts = []
        if t.get("classes"):
            parts.append("w_<class> = the warp's recorded waits summed (post - pre - const; "
                         "a point of several classes counts in each: do not add them"
                         + ("; own launch only, as the report's population" if t.get(
                             "other_shard_waits") else "") + ")"
                         + (f"; PARTIAL: loop points {t['partial_loops'][:8]} add only "
                            "their kept firing" if t.get("partial_loops") else "")
                         + (f"; points {t['raw_waits'][:8]} have no clock constant (raw "
                            "spans)" if t.get("raw_waits") else ""))
        rows_txt = f"{xb['rows']} rows, " if xb.get("rows") else ""
        if xb.get("lifetime"):
            parts.append(f"the exit store block ({rows_txt}instrumentation) is not measured: "
                         "the end clock is its first row")
        elif (xb.get("cost") or {}).get("med") is not None:
            parts.append(f"after the exit stamp runs the exit store block ({rows_txt}"
                         "instrumentation, in no column); report medians: exit stamp->block "
                         f"start {D._cy(xb.get('lead_in_med'))}, block start->end stamp "
                         f"{D._cy(xb['cost']['med'])}")
        if parts:
            L.append("; ".join(parts))
        for p in t["points"]:
            text = str(p.get("text") or "")
            if len(text) > TEXT_MAX:
                text = text[:TEXT_MAX - 1] + "~"
            extra = ([",".join(p["classes"])] if p.get("classes") else []) \
                + ([f"loop {p['loop']}"] if p.get("loop") else []) \
                + ([f"shard {p['shard']}: another launch, aligned into shard 0's frame"
                    + (f" +-{D._cy(p['residual'])} cy" if p.get("residual") else "")]
                   if p.get("shard") else [])
            L.append(f"{p['col']} r{p.get('row')} {p.get('pc')} {p.get('kind')} {text}"
                     + (f" [{'; '.join(extra)}]" if extra else ""))
        L.append(f"cols: {t['points_shown']}"
                 + (f"; never fired: {t['unfired'][:12]}" if t.get("unfired") else "")
                 + (f"; no kept firing, may have fired (direct log overflowed or its "
                    f"entries unpaired): {t['log_unread'][:12]}" if t.get("log_unread")
                    else "")
                 + f". rows: {t['select']} = {t['selected']}"
                 + (f" ({t['listed']} listed)" if t["listed"] < t["selected"] else "")
                 + " (sel: slow med fast samp late sm cta all id"
                 + ("; smsp = SM sub-partition" if "smsp" in t["columns"] else "")
                 + "); more: --warp-table sample:N|latest:N|sm:K|cta:A-B|all|all@OFFSET|ids, "
                   "--by-sm")
        lg = t.get("long")
        if lg is not None and not lg["points"]:
            L.append("long form: no loop point among the columns (--warp-points all|ids)")
        elif lg is not None:
            L.append(f"long form (after the table): one row per kept firing of loop points "
                     f"{lg['points'][:12]}"
                     + (f" +{len(lg['points']) - 12} more" if len(lg["points"]) > 12 else "")
                     + ", oldest first: fire = kept ordinal; iter = the "
                     "point's firing number, 0 first, where known (register ring: count - held "
                     "+ k; smem ring: seq if one tag, else k if no batch dropped; stats: last = "
                     "fires - 1, first blank); mark = ring|first|last; c0,c1 = "
                     "its stamps from the warp's entry; wait = post - pre - const (blank: one "
                     "stamp or wrapped); a ring that kept every firing sums to p<id>w"
                     + ("; mark log = the direct log (iter blank after a log overflow)"
                        if any(p.get("loop") == "log" for p in t["points"]) else "")
                     + (f"; {lg['listed']} of {lg['total']} firing rows listed, "
                        f"{lg['total'] - lg['listed']} left out (fewer warps or points)"
                        if lg["listed"] < lg["total"] else ""))
    if "by_sm" in t:
        b = t["by_sm"]
        part = (t.get("warps_total") is not None and t["warps"] < t["warps_total"])
        L.append(f"by SM ({b['sms']}, latest end first), over the "
                 + (f"{t['warps']} captured warps of {t['warps_total']}: " if part
                    else "captured warps: ")
                 + f"busy = % of the grid span ({D._cy(b.get('span'))} cy) with a warp "
                   "alive, live = mean warps alive, slow = its slowest warp"
                 + ("; a partial capture: not the SM's whole load" if part else "")
                 + (f"; {b['left_out']} warp(s) without an entry and an exit stamp left out"
                    if b.get("left_out") else "")
                 + (f"; {b['no_sm']} warp(s) carry no SM id: in the span, in no row"
                    if b.get("no_sm") else ""))
    return L + [f"note: {n}" for n in t.get("notes") or []] + [SQL_ROUTE]


def render(t: dict) -> str:
    """``#`` legend lines, then TSV (header, ``p50``, one row per warp), then SM rows and the
    long form's rows, each after a blank line. A run whose kernel changed or whose build is
    unverified has its schedule label as the first legend line."""
    out = [f"# {x}" for x in ([t["schedule_label"]] if t.get("schedule_label") else [])
           + list(t.get("legend") or [])]
    if "columns" in t:
        out.append("\t".join(t["columns"]))
        out += ["\t".join(_cell(v) for v in row) for row in t["rows"]]
    if "by_sm" in t:
        if "columns" in t:
            out.append("")
        b = t["by_sm"]
        out.append("\t".join(b["columns"]))
        out += ["\t".join(_cell(v) for v in row) for row in b["rows"]]
    lg = t.get("long")
    if lg and lg.get("rows"):
        out.append("")
        out.append("\t".join(lg["columns"]))
        out += ["\t".join(_cell(v) for v in row) for row in lg["rows"]]
    return "\n".join(out) + "\n"
