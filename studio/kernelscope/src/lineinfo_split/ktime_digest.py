"""Stored kernelscope/ktime@1 reports (docs/HEADLESS.md, ktime-report): the numbers and words
the CLI and the serve share. Every quantity is read from the document; modelled pred columns
are labelled. The exit block is instrumentation: detailed captures charge its lead-in and
slice separately. Unstamped rows after the last clock count as idle, never as measured."""
from __future__ import annotations

from kerneltools.gpu_catalog import result_gpu_name

import json
from typing import Any, Dict, List, Optional

from . import ktime_activity as A
from .ktime_views import (SLACK_HINT_SHARE, _cy, _num_out, _us, edges_view, fault_view,  # noqa: F401
    hang_view, render_edges, render_fault, render_hang, render_rings, render_shards,
    render_warnings, ring_view, shards_view, warnings_view)
from .ktime_coverage import (LOOP_WARN_SHARE, _not_captured, _probe_hint, _wall_reason,  # noqa: F401
    _warp_marks, gpu_identity, loop_uncaptured_view, omitted_waits, register_wall_view,
    unmeasured_view)
from .ktime_loads import (LOAD_RULE, _load_returns, _load_warp_record, _reference, _speed,  # noqa: F401
    render_load_returns)

__all__ = ["SCHEMA", "SUMMARY_SCHEMA", "BY_MODES", "LOAD_TIMINGS", "VIEW_KEYS",
           "validate_options", "point_table", "render_load_returns",
           "summary_view", "SCHEDULE_LINES_MAX", "schedule_lines",
           "build", "render", "render_lens", "render_points", "render_loops",
           "render_speed", "render_pred", "loop_rows", "group_view",
           "render_group", "dumps"]

SCHEMA = "kernelscope/ktime_report@1"
SUMMARY_SCHEMA = "kernelscope/ktime_summary@1"
BY_MODES = ("class", "point")
BUCKETS_DEFAULT, BUCKETS_MAX = 24, 200
TOP_DEFAULT, TOP_MAX = 4, 16
# the Timeline's "load timing": every launch's waits on the aligned timeline, or the reference's
LOAD_TIMINGS = ("aligned", "reference")
LOAD_WINDOW_MAX = 10_000_000
# the report's view knobs besides ktime_warps.REPORT_ONLY
VIEW_KEYS = ("sm", "load_window", "load_warp", "load_timing")
GROUP_WARPS_MAX = 256


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False, default=str)


def validate_options(buckets=None, top=None, by=None, cap_warps=None,
                     bytes_moved=None, roof_gbs=None, sm=None, load_window=None,
                     load_warp=None, load_timing=None) -> dict:
    """The report's knobs, checked once for the CLI and the serve op; ValueError names the fix.
    ``bytes_moved`` and ``roof_gbs`` feed the speed section; ``sm`` prints one SM's curves;
    the ``load_*`` keys are the Timeline's load-return graph options."""
    def int_in(name, v, lo, hi, default):
        if v is None:
            return default
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise ValueError(f"'{name}' must be an int {lo}..{hi}")
        return v
    out = {"buckets": int_in("buckets", buckets, 1, BUCKETS_MAX, BUCKETS_DEFAULT),
           "top": int_in("top", top, 1, TOP_MAX, TOP_DEFAULT),
           "cap_warps": int_in("cap_warps", cap_warps, 1, 1024, None)}
    by = "class" if by is None else by
    if by not in BY_MODES:
        raise ValueError("'by' must be 'class' (the waits by what they wait on, as the "
                         "Timeline's activity graph draws them) or 'point' (one series "
                         "per wait point)")
    out["by"] = by
    if bytes_moved is not None and (isinstance(bytes_moved, bool)
                                    or not isinstance(bytes_moved, int)
                                    or bytes_moved <= 0):
        raise ValueError("'bytes' must be a positive int: the bytes the kernel reads "
                         "from and writes to DRAM in one launch, as you count them")
    if roof_gbs is not None and (isinstance(roof_gbs, bool)
                                 or not isinstance(roof_gbs, (int, float))
                                 or not 0 < roof_gbs < 1e6):
        raise ValueError("'roof_gbs' must be a positive number: the device's DRAM "
                         "bandwidth roof in GB/s (1e9 bytes/s)")
    out["bytes_moved"] = bytes_moved
    out["roof_gbs"] = None if roof_gbs is None else float(roof_gbs)
    out["sm"] = int_in("sm", sm, 0, 65535, None)
    if load_window is not None and (isinstance(load_window, bool)
                                    or not isinstance(load_window, (int, float))
                                    or not 1 <= load_window <= LOAD_WINDOW_MAX):
        raise ValueError(f"'load_window' must be a number 1..{LOAD_WINDOW_MAX}: the cycles of "
                         "the rolling bandwidth window (the Timeline's 'rolling cycles'; "
                         "default: the bucket width)")
    out["load_window"] = load_window
    out["load_warp"] = int_in("load_warp", load_warp, 0, 2 ** 31 - 1, None)
    load_timing = "aligned" if load_timing is None else load_timing
    if load_timing not in LOAD_TIMINGS:
        raise ValueError("'load_timing' must be 'aligned' (every launch's waits on the aligned "
                         "timeline, the Timeline's default) or 'reference' (the reference "
                         "launch's waits only)")
    out["load_timing"] = load_timing
    return out


def _pctl(xs: list, q: float):
    """Nearest-rank percentile of a sorted list."""
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))] if xs else None


def _plan_capacity(doc: dict) -> Optional[dict]:
    """Warps per SM the instrumented build could hold by the plan's register accounting."""
    regs = ((doc.get("instrumentation_plan") or {}).get("registers") or {})
    for key in ("register_warp_limit", "max_warps_per_sm"):
        v = A.num(regs.get(key))
        if v is not None and v > 0:
            return {"warps": int(v), "source": f"the plan's register limit ({key})"}
    return None


def _exit_block_rows(doc: dict) -> Optional[int]:
    v = A.num((doc.get("overhead") or {}).get("exit_block_rows"))
    return int(v) if v is not None else None


def _lifetime(doc: dict) -> bool:
    return doc.get("capture_mode") == "lifetime" \
        or (doc.get("record_layout") or {}).get("exit_block_measured") is False


def _launch_text(launch) -> str:
    if not isinstance(launch, dict):
        return "launch unknown"
    g = "x".join(str(v) for v in (launch.get("grid") or [])) or "?"
    b = "x".join(str(v) for v in (launch.get("block") or [])) or "?"
    return f"grid {g} block {b}"


# ktime's p99, element (n*99)//100 of the sorted samples, is the largest one for n <= 100.
P99_IS_MAX_UP_TO = 100


def p99_note(st: dict) -> Optional[str]:
    """The plain words a figure's ``p99`` needs when it is only the largest of its ``n``
    samples, or None when it is a percentile of its own (or the figure has no p99)."""
    n = st.get("n")
    if st.get("p99") is None or not isinstance(n, int) or n > P99_IS_MAX_UP_TO:
        return None
    if n == 1:
        return "p99 rests on 1 sample, so it is that sample, the same as max"
    return (f"p99 rests on {n} samples, so it is the largest of them, the same as max: with "
            f"{P99_IS_MAX_UP_TO} samples or fewer ktime's p99 is the largest sample")


def point_table(doc: dict, stored: Optional[dict] = None,
                pred: Optional[dict] = None) -> List[dict]:
    """One compact row per point of the engine's numbers (absent fields left out). ``mean``,
    ``sd`` and ``p99`` are the engine's over the row's ``n`` samples, with
    ``p99_note`` where p99 is only the largest of them; a wait figure stored before them takes
    ``mean``, as a wait's ``min`` always, from ``stored`` (:func:`stored_wait_stats`) only where
    that is the engine's whole population. ``total_n`` and ``hidden_n`` are the counts
    ``total`` and ``hidden`` rest on, which differ when a warp lacks the pre stamp exposed and
    hidden need.
    A bracket's or SASS block's ``span`` is its own cycles, never a wait. ``pred``
    (``ktime_pred.view(...)["points"]``) adds the one modelled number, labelled."""
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    per = {}
    for r in s.get("per_point") or []:
        if isinstance(r, dict):
            per.setdefault(r.get("id", r.get("point")), r)
    rows = []
    for p in A.points_of(doc):
        r = per.get(p["id"]) or {}
        wc = r.get("wait_cycles") if isinstance(r.get("wait_cycles"), dict) else {}
        prods = [x for x in (p.get("producers") or []) if isinstance(x, dict)]
        prod = prods[0] if prods else {}
        lat = r.get("latency") if isinstance(r.get("latency"), dict) else {}
        st = (stored or {}).get(p["id"])
        same = bool(st) and wc.get("n") is not None and st["n"] == wc.get("n")
        bc = r.get("block_cycles") if isinstance(r.get("block_cycles"), dict) else None
        row = {"id": p["id"], "kind": p.get("kind"), "row": p.get("row"), "pc": p.get("pc"),
               "text": p.get("text"),
               "n": wc.get("n"), "min": st["min"] if same else None, "med": wc.get("med"),
               "mean": wc["mean"] if "mean" in wc else (st["mean"] if same else None),
               "sd": wc.get("sd"), "p95": wc.get("p95"), "p99": wc.get("p99"),
               "p99_note": p99_note(wc),
               "max": wc.get("max"), "share": r.get("share"), "scope": r.get("wait_scope"),
               "span": (_span_row(bc) if bc else None),
               "producer": prod.get("text"), "producer_pc": prod.get("pc"),
               "producer_line": prod.get("line"),
               # the file of that line, and the header line an inlined row came from
               **{f"producer_{k}": prod[k] for k in ("file", "inlined_from")
                  if prod.get(k) is not None},
               "producer_class": prod.get("class") or prod.get("lat_class"),
               "producers": len(prods) if len(prods) > 1 else None,
               "producer_texts": ([x.get("text") for x in prods]
                                  if len(prods) > 1 else None),
               "classes": p.get("classes") or None,
               "selected_by": p.get("selected_by") or None,
               "loop": p.get("loop_mode") or p.get("loop") or None,
               "firings": (r.get("firings") or {}).get("med")
               if isinstance(r.get("firings"), dict) else None,
               "iterations": _iterations(r.get("iterations")),
               "fired": r.get("fired"), "warps": r.get("warps"),
               "total": (lat.get("total") or {}).get("med") if lat else None,
               "hidden": (lat.get("hidden") or {}).get("med") if lat else None,
               "total_n": (lat.get("total") or {}).get("n") if lat else None,
               "hidden_n": (lat.get("hidden") or {}).get("n") if lat else None,
               "note": p.get("note") if not wc else None}
        row.update((pred or {}).get(p["id"]) or {})
        rows.append({k: v for k, v in row.items() if v is not None})
    return rows


def _span_row(bc: dict) -> dict:
    """A bracket's or SASS block's cycles for its row, with ``p99_note`` as a wait's."""
    out = {k: bc.get(k) for k in ("n", "med", "mean", "sd", "p5", "p95", "p99", "min", "max")
           if bc.get(k) is not None}
    note = p99_note(bc)
    if note:
        out["p99_note"] = note
    return out


def stored_wait_stats(doc: dict) -> Dict[Any, dict]:
    """``{point id: {n, min, mean}}`` of every two-stamp point's waits over the stored warps,
    by the Timeline's rules (``ktime_activity``); a wrapped span is left out."""
    specs = [sp for sp in A.compile_points(doc)
             if (sp.rg["per"] == 2 if sp.rg else sp.pl[0] is not None)]
    if not specs:
        return {}
    homes = [sp for sp in specs if not (sp.rg or sp.sr)]
    rings = [sp for sp in specs if sp.rg or sp.sr]
    vals: Dict[Any, list] = {sp.pid: [] for sp in specs}
    for w in A.warps_of(doc):
        if homes:
            for pid, _c0, _c1, wt in A.warp_life(w, homes, positions=True)[3]:
                if wt is not None and not wt[4]:
                    vals[pid].append(wt[1])
        for sp in rings:
            for e in A.ring_entries(w, sp.pt):
                m = A.mark_of(w, sp.pt, e["pl"], e)
                wt = m.get("w") if m.get("fired") else None
                if wt is not None and not wt["wrapped"]:
                    vals[sp.pid].append(wt["wait"])
    return {pid: {"n": len(v), "min": min(v), "mean": round(sum(v) / len(v), 1)}
            for pid, v in vals.items() if v}


def _iterations(it) -> Optional[dict]:
    """A loop point's per-iteration numbers (a capture stored under the removed ``stats`` /
    ``totals`` modes, D8), or None."""
    if not isinstance(it, dict):
        return None
    keep = ("n", "first_fired", "first", "first_stamp", "last", "mean_wait",
            "max_wait", "sum_raw", "inconsistent")
    out = {k: it[k] for k in keep if it.get(k) is not None}
    return out or None


def loop_rows(table: List[dict]) -> List[dict]:
    """The rows of a per-point table that carry loop statistics."""
    return [r for r in table if r.get("iterations")]


def ring_offer_text(doc: dict) -> Optional[str]:
    """``summary.selection.loops.ring_offer.text``, or None."""
    from .ktime.report import ring_offer_of
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    return ring_offer_of(s.get("selection"))


# The issue cycles of a loop's counter alone. A loop whose ``cost`` is above it also stores its
# words in every pass (D17), so its iteration time includes that store.
LOOP_COUNT_CYCLES = 2


def loop_clock_line(lp) -> Optional[str]:
    """One loop's D8 THE LOOP CLOCK summary as a sentence; None without one. A record without
    ``every`` (a capture from before round 4) ended its X on any loop point's stamp, which a
    conditional point can hold from an earlier iteration, so its summary is not read."""
    summ = lp.get("summary") if isinstance(lp, dict) else None
    if not isinstance(summ, dict) or not isinstance(summ.get("before_last_cycles"), dict):
        return None
    if not isinstance(lp.get("every"), list):
        return None
    n = (summ.get("iterations") or {}).get("med")
    warps = summ.get("warps")
    cost = lp.get("cost")
    ours = (f", at least {cost} of them the capture's own rows"
            if isinstance(cost, int) and cost > LOOP_COUNT_CYCLES else "")
    return (f"loop at row {lp.get('header_row')} ({lp.get('header_pc')}): {_cy(n)} iterations; "
            f"the first {_cy(n - 1) if isinstance(n, (int, float)) else '?'} took "
            f"{_cy(summ['before_last_cycles'].get('med'))} cy, "
            f"{_cy(summ.get('per_iteration_cycles'))} cy each{ours} (median over {warps} "
            f"warp{'' if warps == 1 else 's'})")


def render_loops(table: List[dict], loops: Optional[list] = None,
                 rings: Optional[List[dict]] = None,
                 ring_offer: Optional[str] = None) -> List[str]:
    """A loop point's per-iteration numbers as text: a ring capture is digested by iteration
    (:func:`ring_view`); the ``iterations`` rows are those of a capture stored under the removed
    ``stats`` / ``totals`` modes (D8), still read."""
    rows = loop_rows(table)
    if not rows and rings:
        return render_rings(rings)[1:]
    if not rows:
        modes = sorted({str(r["loop"]) for r in table if r.get("loop")})
        if not modes:
            return ["(no loop point in this capture)"]
        clock = [line for line in map(loop_clock_line, loops or ()) if line]
        if ring_offer:
            return clock + [f"(no per-iteration numbers: the loop points ran as "
                            f"loops={'/'.join(modes)}; {ring_offer})"]
        return clock + [f"(no per-iteration numbers: the loop points ran as "
                        f"loops={'/'.join(modes)}; rerun ktime with --loops immediate or ring "
                        f"to record every firing)"]
    out = []
    for lp in loops or []:
        if isinstance(lp, dict):
            out.append(f"loop at row {lp.get('header_row')} ({lp.get('header_pc')}): "
                       f"points {lp.get('points')}")
    out.append(f"{'id':>3} {'row':>4} {'trips':>5}  {'first med/p95/max':>20}  "
               f"{'last med/p95/max':>20}  {'mean':>6} {'max':>6}  waiting instruction")

    def trio(st):
        if not isinstance(st, dict):
            return "-"
        return f"{_cy(st.get('med'))}/{_cy(st.get('p95'))}/{_cy(st.get('max'))}"
    for r in rows:
        it = r["iterations"]
        first = it.get("first") or it.get("first_stamp")
        out.append(f"{r['id']:>3} {str(r.get('row', '')):>4} {_cy(it.get('n')):>5}  "
                   f"{trio(first):>20}  {trio(it.get('last')):>20}  "
                   f"{_cy(it.get('mean_wait')):>6} {_cy(it.get('max_wait')):>6}  "
                   f"{r.get('kind')}: {r.get('text') or ''}"
                   + ("  [INCONSISTENT timing: see the warnings]" if it.get("inconsistent")
                      else ""))
    out.append("(trips = firings per warp, median over the warps; first = the first full "
               "iteration's wait, last = the last firing's, each median/p95/max over the "
               "warps in cycles; mean / max = per-warp mean and max over every firing "
               "(loops=totals only), medians over the warps)")
    return out


def opcode_dropped(doc: dict) -> list:
    """The run's summary.selection.opcode_dropped (item 5): the waits points.opcode_rule
    "own" left out that "any" keeps, which a summary_only reading carries beside its points
    because it leaves summary.selection out; [] when there are none."""
    summary = doc.get("summary")
    sel = summary.get("selection") if isinstance(summary, dict) else None
    got = sel.get("opcode_dropped") if isinstance(sel, dict) else None
    return list(got) if isinstance(got, list) else []


def summary_view(doc: dict, lens: dict) -> dict:
    """The compact reading every ``summary_only`` surface returns: lens and points, no warps,
    led by the run's ``schedule_label`` when its kernel changed or its build is unverified."""
    from .ktime_lens import with_schedule_label
    view = {"schema": SUMMARY_SCHEMA, "summary": lens, "points": point_table(doc),
            **{k: doc[k] for k in ("cubin_sha256", "measured_version_id",
                                   "dispatched_cubin_sha256") if k in doc}}
    dropped = opcode_dropped(doc)
    if dropped:
        view["opcode_dropped"] = dropped
    counted = counters_view(doc)
    if counted is not None:
        view["counters"] = counted
    return with_schedule_label(doc, view)


def counters_view(doc: dict) -> Optional[dict]:
    """A counters capture's sums and counts per point and per SM (D22), without its per-warp
    list, which the document keeps; None for any other capture."""
    c = doc.get("counters")
    if not isinstance(c, dict):
        return None
    return {k: v for k, v in c.items() if k != "warps"}


def render_counters(c: dict) -> List[str]:
    """The sums and counts per point, in the words D22 holds every surface to."""
    L = [f"## sums and counts per point ({c.get('what')}; µs at each warp's SM clock; own = "
         f"ktime's own cycles inside every pass)",
         f"{'count':>9} {'sum cy':>12} {'mean cy':>9} {'mean us':>9} {'own':>4} {'warps':>6}"
         f"  {'pc':>7}  point"]
    for p in c.get("points") or []:
        mean_us = f"{p['mean_us']:.3f}" if p.get("mean_us") is not None else "-"
        mean_cy = f"{p['mean_cycles']:.1f}" if p.get("mean_cycles") is not None else "-"
        own = str(p["own_cycles"]) if p.get("own_cycles") is not None else "-"
        L.append(f"{p.get('count', 0):>9} {p.get('sum_cycles', 0):>12} {mean_cy:>9} "
                 f"{mean_us:>9} {own:>4} {p.get('warps', 0):>6}  {str(p.get('pc', '')):>7}  "
                 f"{p.get('kind')}: {p.get('name')}"
                 # D22.3: its lane groups may mix stamps, so its sum may be wrong
                 + (" (lane varying)" if p.get("lane_varying") else ""))
    gone = c.get("not_counted") or []
    if gone:
        more = f"; +{len(gone) - 12} more" if len(gone) > 12 else ""
        L.append(f"not counted: {len(gone)} point(s): "
                 + "; ".join(f"{g.get('name')} ({g.get('code')})" for g in gone[:12])
                 + f"{more} (counters.not_counted says why)")
    if c.get("per_sm"):
        L.append(f"per SM: {len(c['per_sm'])} SM(s) in counters.per_sm; per warp: "
                 f"counters.warps in the document")
    if c.get("cost"):
        L.append(f"cost: {c['cost']}")
    return L


# The changed rows or forced pairs a text summary lists; the rest are counted, and the run
# document's schedule block keeps every one.
SCHEDULE_LINES_MAX = 12


def schedule_lines(block, color: bool = False) -> List[str]:
    """The lines a run's text summary starts with when its kernel changed or its build is
    unverified (ktime/schedule.py): the label on its own line, bold red (unverified) or
    bold yellow (changed) when ``color``, then the changed rows, the forced pairs and the forced
    single rows, at most SCHEDULE_LINES_MAX of each and a count of the rest. [] when the
    label is None."""
    if not isinstance(block, dict) or not block.get("label"):
        return []
    from .ktime_lens import schedule_counts
    label = str(block["label"])
    if color:
        label = ("\033[1;31m" if block.get("verified") is False else "\033[1;33m") + label + "\033[0m"
    n_rows, n_pairs, n_one_row = schedule_counts(block)
    rows = [r for r in block.get("changed_rows") or () if isinstance(r, dict)]
    pairs = [p for p in block.get("forced_pairs") or () if isinstance(p, dict)]

    def control(c) -> str:
        return ", ".join(f"{k} {v}" for k, v in c.items()) if isinstance(c, dict) else str(c)

    def counted(n: int, entries: int, what: str) -> str:
        # a row or pair of several shards is one, listed once per shard (a pair also once per register)
        return f"   {n} {what}" + (f" over {entries} shard entries" if entries != n else "")

    def more(entries: int, key: str) -> List[str]:
        left = entries - SCHEDULE_LINES_MAX
        return [f"   +{left} more (doc[\"schedule\"][\"{key}\"])"] if left > 0 else []

    out = [label]
    if rows:
        out.append(counted(n_rows, len(rows), "changed row(s)") + ", shard pc sass: before -> after")
        out += [f"   shard {r.get('shard')} {r.get('pc')} {r.get('sass')}: "
                f"{control(r.get('before'))} -> {control(r.get('after'))}"
                for r in rows[:SCHEDULE_LINES_MAX]] + more(len(rows), "changed_rows")
    # a forced record of one row names its row as both pcs: it is listed and counted as a
    # row, apart from the pairs, as the label counts it
    one_row = [p for p in pairs if p.get("producer_pc") == p.get("consumer_pc")]
    pairs = [p for p in pairs if p.get("producer_pc") != p.get("consumer_pc")]
    if pairs:
        out.append(counted(n_pairs, len(pairs), "forced pair(s)")
                   + ", shard producer -> consumer: rule register")
        out += [f"   shard {p.get('shard')} {p.get('producer_pc')} -> {p.get('consumer_pc')}: "
                f"{p.get('rule')} {p.get('reg')}"
                for p in pairs[:SCHEDULE_LINES_MAX]] + more(len(pairs), "forced_pairs")
    if one_row:
        out.append(counted(n_one_row, len(one_row), "forced row(s)") + ", shard pc: rule")
        out += [f"   shard {p.get('shard')} {p.get('producer_pc')}: {p.get('rule')}"
                for p in one_row[:SCHEDULE_LINES_MAX]] + more(len(one_row), "forced_pairs")
    return out


def _log_positions(doc: dict) -> Dict[Any, list]:
    """The direct log's points at their newest kept firing per warp (ktime_warps.log_index):
    a logged point writes no word, so the scan's positions miss it."""
    from . import ktime_warps as KW
    logged = {p["id"] for p in A.points_of(doc) if KW.log_of(p) is not None}
    out: Dict[Any, list] = {}
    if not logged:
        return out
    for w in A.warps_of(doc):
        for pid, fires in KW.log_index(w).items():
            if pid in logged and fires:
                out.setdefault(pid, []).append(fires[-1][1])
    return out


def _timeline(doc: dict, scanned: dict, table: List[dict]) -> dict:
    pos = dict(scanned.get("positions") or {})
    for pid, xs in _log_positions(doc).items():
        if not pos.get(pid):
            pos[pid] = xs
    by_id = {r["id"]: r for r in table}
    rows = []
    for p in A.points_of(doc):
        xs = pos.get(p["id"])
        if not xs:
            continue
        r = by_id.get(p["id"]) or {}
        rows.append({"id": p["id"], "kind": p.get("kind"),
                     **{k: r[k] for k in ("id", "kind", "row", "pc", "text", "med", "p95",
                                         "share", "scope", "producer", "producer_line",
                                         "producer_file", "producer_inlined_from",
                                         "producers", "loop") if k in r},
                     "at": _num_out(A.median(list(xs))), "fired": len(xs)})
    rows.sort(key=lambda r: (r["at"], 0 if r.get("kind") == "entry" else
                             2 if r.get("kind") == "exit" else 1, r["id"]))
    # never fired follows the run record's rule (report.point_states)
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    per = s.get("per_point")
    from .ktime.report import point_states
    unfired, unread = point_states(doc)
    total = s.get("total_cycles") if isinstance(s.get("total_cycles"), dict) else None
    # a point that fired but that no stamp here can place is listed, not silently absent
    placed = {r["id"] for r in rows}
    shown = {p["id"] for p in A.points_of(doc)}
    unplaced = [r.get("id") for r in (per if isinstance(per, list) else ())
                if isinstance(r, dict) and r.get("fired") and r.get("id") in shown
                and r.get("id") not in placed]
    return {"rows": rows, "unfired": unfired, "unread": unread, "unplaced": unplaced,
            "total_cycles": total,
            "warps": len(A.warps_of(doc)),
            "exit_block": _exit_block_info(doc, scanned.get("lead_ins") or ())}


def _exit_block_info(doc: dict, lead_ins=()) -> dict:
    """The exit block as the timeline states it: rows, measured slice and lead-in (exit stamp
    to block start, median over the warps carrying both)."""
    cost = A.exit_block_cost(doc)
    lead = A.median(list(lead_ins)) if len(lead_ins) else None
    from .ktime.report import settle_text
    settle = settle_text(doc.get("overhead"), doc.get("settle_source"))
    return {"rows": _exit_block_rows(doc), "measured": cost is not None and not _lifetime(doc),
            "cost": cost, "lead_in_med": _num_out(lead), "lead_in_n": len(lead_ins),
            "lifetime": _lifetime(doc),
            # the settle the block runs before its stores
            **({"settle": settle} if settle else {})}



def _stats5(v) -> Optional[dict]:
    if not isinstance(v, dict) or A.num(v.get("med")) is None:
        return None
    return {k: A.num(v[k]) for k in ("n", "med", "p5", "p95", "min", "max", "mean")
            if A.num(v.get(k)) is not None}


def marks_view(doc: dict) -> Optional[dict]:
    """The capture's marks, brackets and SASS blocks as the engine summarized them, and the
    first -> last mark span over the warps (the Timeline's ``markSpan``); None without any."""
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    recs = [m for m in s.get("marks") or [] if isinstance(m, dict) and m.get("name") is not None]
    blocks = [b for b in s.get("sass_blocks") or [] if isinstance(b, dict)]
    if not recs and not blocks:
        return None
    marks = []
    for m in recs:
        kind = "bracket" if m.get("kind") == "bracket" else "mark"
        v = _stats5(m.get("cycles") if kind == "bracket" else m.get("arrival"))
        row = {"name": str(m["name"]), "kind": kind, "source": m.get("source"),
               "point": m.get("point"), "status": m.get("status"),
               "pc": m.get("pc"), "row": m.get("row"),
               "first_row": m.get("first_row"), "last_row": m.get("last_row"),
               "rows": m.get("rows"), "shard": m.get("shard"), "scope": m.get("scope"),
               "where": (str(m["origin"]["file"])
                         + (f":{m['origin']['line']}" if m["origin"].get("line") is not None
                            else "")
                         if isinstance(m.get("origin"), dict)
                         and m["origin"].get("file") is not None else None),
               "note": m.get("note")}
        if v is None:
            row["why"] = m.get("why") or "not timed"
        else:
            row["cycles" if kind == "bracket" else "arrival"] = v
        marks.append({k: x for k, x in row.items() if x is not None})
    out_blocks = []
    for b in blocks:
        v = _stats5(b.get("cycles"))
        row = {"label": b.get("label") or f"SASS block {b.get('block', '?')}",
               "point": b.get("point"), "lines": b.get("lines"),
               "scope": b.get("scope")}
        if v is None:
            row["why"] = b.get("why") or "not timed"
        else:
            row["cycles"] = v
        out_blocks.append({k: x for k, x in row.items() if x is not None})
    intervals = [dict(iv, cycles=_stats5(iv.get("cycles")) or {})
                 for iv in s.get("mark_intervals") or []
                 if isinstance(iv, dict) and iv.get("from") is not None
                 and iv.get("to") is not None]
    return {"marks": marks, "sass_blocks": out_blocks, "intervals": intervals,
            "span": _mark_span(doc, marks)}


def _mark_span(doc: dict, marks: List[dict]) -> Optional[dict]:
    """``markSpanOf``: each warp's last-mark stamp minus its first, over the timed marks by
    median arrival; never negative. None with fewer than two timed marks."""
    timed = [m for m in marks if m["kind"] == "mark" and m.get("arrival")
             and m.get("point") is not None]
    if len(timed) < 2:
        return None
    specs = {sp.pid: sp for sp in A.compile_points(doc)}
    want = [specs[m["point"]] for m in timed if m["point"] in specs]
    if len(want) != len(timed):
        return None
    # each warp's first stamp of every mark's point, and its life start
    per_warp, los = [], []
    for w in A.warps_of(doc):
        lo, _hi, _w, fired = A.warp_life(w, list(specs.values()), positions=True)
        per_warp.append({pid: c0 for pid, c0, _c1, _x in fired if pid in {s.pid for s in want}})
        los.append(lo)

    def shard(m):
        return m.get("shard") if m.get("shard") is not None else specs[m["point"]].shard
    one = len({shard(m) or 0 for m in timed}) <= 1

    def at(m):
        if one:
            return m["arrival"]["med"]
        return A.median([p[m["point"]] - lo for p, lo in zip(per_warp, los)
                         if m["point"] in p and lo is not None])
    order = sorted((m for m in timed if at(m) is not None), key=lambda m: (at(m), m["name"]))
    if len(order) < 2:
        return None
    a, b = order[0], order[-1]
    vals = [p[b["point"]] - p[a["point"]] for p in per_warp
            if a["point"] in p and b["point"] in p]
    if not vals:
        return None
    if A.median(vals) < 0:
        a, b = b, a
        vals = [-v for v in vals]
    vals.sort()
    return {"from": a["name"], "to": b["name"], "n": len(vals),
            "med": _num_out(A.median(vals)), "min": _num_out(vals[0]),
            "max": _num_out(vals[-1]), "same_launch": (shard(a) or 0) == (shard(b) or 0)}


def render_marks(mk: dict) -> List[str]:
    """The marks section, with what was not timed and why."""
    L = ["## marks (arrival = cycles from the warp's entry to the mark; a bracket's or a "
         "SASS block's cycles = its last stamp - first - its clock constant; "
         "med/p5/p95/min/max over the warps)"]

    def stats(v, with_mean=False):
        return (f"med {_cy(v.get('med'))} p5 {_cy(v.get('p5'))} p95 {_cy(v.get('p95'))} "
                f"min {_cy(v.get('min'))} max {_cy(v.get('max'))}"
                + (f" mean {_cy(v.get('mean'))}" if with_mean and v.get("mean") is not None
                   else "")
                + f" (n {v.get('n')})")
    untimed = []
    for m in mk.get("marks") or []:
        if m.get("why"):
            untimed.append(f"{m['name']}: {m['why']}")
            continue
        if m["kind"] == "bracket":
            where = (f"rows {m.get('first_row')}-{m.get('last_row')}"
                     + (f" ({m['rows']})" if m.get("rows") else ""))
            L.append(f"bracket {m['name']:<10} {where:<18} cycles {stats(m['cycles'], True)}"
                     + (f"  [{m['where']}]" if m.get("where") else "")
                     + ("  (its last firing)"
                        if m.get("scope") == "last_firing" else ""))
        else:
            where = f"row {m.get('row')} {m.get('pc') or ''}".strip()
            L.append(f"mark    {m['name']:<10} {where:<18} arrival {stats(m['arrival'])}"
                     + (f"  [{m['where']}]" if m.get("where") else "")
                     + ("  (its last firing)"
                        if m.get("scope") == "last_firing" else ""))
    for b in mk.get("sass_blocks") or []:
        if b.get("why"):
            untimed.append(f"{b.get('label')}: {b['why']}")
            continue
        L.append(f"{b.get('label')}: cycles {stats(b['cycles'], True)}")
    for iv in mk.get("intervals") or []:
        c = iv.get("cycles") or {}
        L.append(f"{iv['from']} -> {iv['to']}: med {_cy(c.get('med'))} (p5 {_cy(c.get('p5'))}, "
                 f"p95 {_cy(c.get('p95'))}, min {_cy(c.get('min'))}, max {_cy(c.get('max'))}) "
                 f"over {iv.get('n')} warp{'' if iv.get('n') == 1 else 's'}"
                 + ("" if iv.get("same_launch", True) else
                    " (two launches: shard 0's aligned frame, carries the anchor drift)")
                 + (" (from a mark's last firing)"
                    if iv.get("scope") == "last_firing" else ""))
    sp = mk.get("span")
    if sp:
        L.append(f"first -> last: {sp['from']} -> {sp['to']}: med {_cy(sp['med'])} "
                 f"(min {_cy(sp['min'])}, max {_cy(sp['max'])}) over {sp['n']} "
                 f"warp{'' if sp['n'] == 1 else 's'}"
                 + ("" if sp.get("same_launch", True) else " (two launches)"))
    if untimed:
        L.append("not timed: " + "; ".join(untimed))
    return L


def _population(doc: dict, prof: dict, opts: dict, include_exit: bool,
                uncaptured=None) -> dict:
    """``uncaptured``: :func:`_not_captured`'s curves, or None."""
    nc = uncaptured or {"loop": None, "unmeasured": None, "any": None, "omitted": None}
    g = prof["global"]
    start, end = g["start"], g["end"]
    nb = opts["buckets"]
    width = (end - start) / nb
    bounds = [start + i * width for i in range(nb)] + [end]
    sms = {r[2] for r in prof["records"] if r[2] is not None}
    nsm = len(sms) or 1
    ghz = prof["ghz"]
    stalls = prof.get("stalls") or {"scopes": {"global": {}}, "types": []}
    gs = stalls["scopes"]["global"]
    # one SM: its own curves on the grid's buckets, clipped to its life
    one = opts.get("sm")
    sc = g
    if one is not None:
        sc, nsm = prof["sms"][one], 1
        gs = stalls["scopes"].get(one) or {}
    ranked = []
    for typ in stalls["types"]:
        if typ not in gs:
            continue
        st = A.population_stats(gs[typ], start, end, sc["start"], sc["end"])
        ranked.append((-(st["area"] if st else 0), str(typ), typ))
    ranked.sort(key=lambda x: (x[0], str(x[1])))
    shown = [t for _a, _k, t in ranked[:opts["top"]]]
    series = [("alive", sc["warp"]), ("ctas", sc["cta"])]
    if "all" in gs:
        series.append(("waiting", gs["all"]))
    series += [(t, gs[t]) for t in shown]
    if nc["loop"] is not None:
        series.append(("loop_nc", nc["loop"]))
    if nc["unmeasured"] is not None:
        series.append(("unmeas_nc", nc["unmeasured"]))
    blind = nc["loop"] is not None or nc["unmeasured"] is not None
    rows = []
    for i in range(nb):
        row = {"i": i, "t_us": round(_us(bounds[i] - start, ghz), 3)}
        alive_exact = 0
        for name, curve in series:
            st = A.population_stats(curve, bounds[i], bounds[i + 1], sc["start"], sc["end"])
            row[str(name)] = None if st is None else round(st["avg"] / nsm, 2)
            if name == "alive":
                alive_exact = 0 if st is None else st["avg"] / nsm
                # the window readout's min and max, per SM like the average
                row["alive_min"] = None if st is None else round(st["min"] / nsm, 2)
                row["alive_max"] = None if st is None else round(st["max"] / nsm, 2)
        if blind:
            # Most live warps sit where the wait columns do not know what they waited on: the
            # numbers stay for schema readers, the flag and reasons say n/c.
            st = A.population_stats(nc["any"], bounds[i], bounds[i + 1], sc["start"],
                                    sc["end"]) if nc["any"] is not None else None
            gone = 0 if st is None else st["avg"] / nsm
            # exact against exact: a false n/c would hide measured waits
            row["waits_captured"] = not (alive_exact > 0 and gone >= 0.5 * alive_exact)
            if not row["waits_captured"]:
                row["nc_why"] = [why for why, col in (("loop", "loop_nc"),
                                                      ("unmeasured", "unmeas_nc"))
                                 if (row.get(col) or 0) > 0]
        rows.append(row)
    labels = {}
    if stalls.get("by") == "point":
        by_id = {p["id"]: p for p in A.points_of(doc)}
        labels = {str(t): f"row {by_id.get(t, {}).get('row')} {by_id.get(t, {}).get('kind')}"
                  for t in shown}
    peak = {"alive": g["warp"]["peak"], "ctas": g["cta"]["peak"]}
    return {"buckets": nb, "bucket_us": round(_us(width, ghz), 4),
            "span_us": round(_us(end - start, ghz), 3), "span_cycles": _num_out(end - start),
            "sms": nsm, "warps": len(prof["records"]), "skipped": prof["skipped"],
            # "warps" is every timed warp; the SM's own apart
            "sm": one, "sm_warps": None if one is None else sc["warps"],
            "per": ("SM (time-weighted average in the bucket, over the SMs the capture saw)"
                    if one is None else f"SM {one} (its own time-weighted average in the "
                    "bucket, clipped to its first entry and last end)"),
            "series": [str(n) for n, _c in series], "labels": labels,
            "types": [str(t) for t in stalls["types"]], "shown": [str(t) for t in shown],
            "by": stalls.get("by"), "rows": rows, "peak_gpu": peak,
            "first_sm": prof["first"], "last_sm": prof["last"],
            "exit_block_included": include_exit,
            "missing_exit": prof["missing_exit"] if include_exit else None,
            "missing_cta": prof["missing_cta"],
            "omitted_shards": stalls.get("omitted_shards", 0), "raw": stalls.get("raw", 0),
            "loop_uncaptured": nc["loop"] is not None,
            # None: no plan dispositions recorded
            "unmeasured_uncaptured": nc["unmeasured"] is not None,
            "unmeasured_waits": nc["omitted"],
            "ghz": ghz}


def _occupancy(doc: dict, prof: dict, cap_warps: Optional[int]) -> dict:
    total = A.num(doc.get("warps_total"))
    recs = prof["records"]
    if prof["skipped"] or total is None or len(recs) != int(total):
        have = len(recs)
        why = (f"it needs every warp of the grid, and this capture times {have} of "
               f"{int(total) if total is not None else 'an unknown number of'} warps"
               + (f" ({prof['skipped']} without usable times)" if prof["skipped"] else ""))
        sel = ((doc.get("summary") or {}).get("selection") or {}).get("warps") or {}
        if sel.get("filter"):
            why += f"; the build's warp filter was {dumps(sel['filter'])}"
        return {"skipped": why + ". A lifetime capture (capture_mode lifetime) records "
                                 "every warp in one 16-byte store."}
    if any(r[2] is None for r in recs):
        return {"skipped": f"{sum(1 for r in recs if r[2] is None)} warp(s) carry no SM id"}
    ghz = prof["ghz"]
    lifetime = _lifetime(doc)
    measured_block = 0 if lifetime else sum(1 for r in recs if r[5] is not None)
    per: Dict[Any, dict] = {}
    for r in recs:
        start, body_end = r[0], r[4]
        # A slot is held to the exit block's end stamp when measured, else to the exit stamp:
        # the block's lead-in (exit -> block start) then its slice (start -> end).
        if r[5] is not None and not lifetime:
            slot_end = max(body_end, r[5])
            b_start = min(max(body_end, r[6]), slot_end)
        else:
            slot_end = b_start = body_end
        s = per.get(r[2])
        if s is None:
            s = per[r[2]] = {"first": start, "last": slot_end, "finish": body_end,
                             "live": 0, "lead": 0, "block": 0, "warps": 0, "ctas": {},
                             "ev": []}
        s["first"] = min(s["first"], start)
        s["last"] = max(s["last"], slot_end)
        s["finish"] = max(s["finish"], body_end)
        s["live"] += body_end - start
        s["lead"] += b_start - body_end
        s["block"] += slot_end - b_start
        s["warps"] += 1
        if r[3] is not None:
            c = s["ctas"].get(r[3])
            s["ctas"][r[3]] = slot_end if c is None else max(c, slot_end)
        s["ev"].append((start, slot_end, r[3]))
    lo = min(s["first"] for s in per.values())
    hi = max(s["last"] for s in per.values())
    span = hi - lo
    nsm = len(per)
    peak_obs, reuse_sms, frag = 0, 0, 0
    for s in per.values():
        ev = sorted([(a, 1) for a, _b, _c in s["ev"]] + [(b, -1) for _a, b, _c in s["ev"]],
                    key=lambda e: (e[0], e[1]))
        cur = peak = 0
        for _t, d in ev:
            cur += d
            peak = max(peak, cur)
        s["peak"] = peak
        peak_obs = max(peak_obs, peak)
    plan_cap = _plan_capacity(doc)
    if cap_warps:
        cap, cap_src = cap_warps, "given"
    elif plan_cap:
        cap, cap_src = plan_cap["warps"], plan_cap["source"]
    else:
        cap, cap_src = peak_obs, "the most warps seen on one SM at once"
    for s in per.values():
        # A CTA holds its slots until its last captured warp ends: an SM running more warps
        # than that allows handed an exited warp's slot on early.
        cev = []
        for a, b, c in s["ev"]:
            ce = s["ctas"].get(c, b) if c is not None else b
            frag += ce - b
            cev.append((a, 1))
            cev.append((ce, -1))
        cev.sort(key=lambda e: (e[0], e[1]))
        cur = cpeak = 0
        for _t, d in cev:
            cur += d
            cpeak = max(cpeak, cur)
        reuse_sms += cpeak > cap
    slot_total = cap * nsm * span
    if slot_total <= 0:
        return {"skipped": "the capture spans no time"}
    live = sum(s["live"] for s in per.values())
    lead = sum(s["lead"] for s in per.values())
    block = sum(s["block"] for s in per.values())
    ramp = sum(s["first"] - lo for s in per.values()) * cap
    tail = sum(hi - s["last"] for s in per.values()) * cap
    inside = sum(s["last"] - s["first"] for s in per.values()) * cap
    turnover = inside - live - lead - block

    def pct(x):
        return round(100.0 * x / slot_total, 2)
    finishes = sorted(s["finish"] - lo for s in per.values())
    starts = sorted(s["first"] - lo for s in per.values())
    ctas = sorted(len(s["ctas"]) for s in per.values())
    rate = {sm: len(s["ctas"]) / max(1e-9, _us(s["last"] - s["first"], ghz))
            for sm, s in per.items()}
    order = sorted(rate, key=lambda k: (rate[k], k))
    even = [rate[k] for k in rate if isinstance(k, int) and k % 2 == 0]
    odd = [rate[k] for k in rate if isinstance(k, int) and k % 2 == 1]
    rows = _exit_block_rows(doc)
    # The unmeasured exit rows hold the slot with no stamp, so they count as idle.
    unmeasured = ("counted as idle: in turnover up to its SM's last {m}, in tail after "
                  "it, and outside the span (which ends at the grid's last {m}) after that")
    if lifetime:
        block_note = ("a lifetime capture reads each warp's end clock at the first of its "
                      "exit block's " + (f"{rows} rows" if rows else "rows")
                      + ": the rest of the block (the timer read, the record's address math "
                        "and store) and the EXIT hold the slot after that clock unmeasured, "
                      + unmeasured.format(m="end clock"))
    elif measured_block:
        block_note = ("the exit block is measured per warp as two terms: its lead-in, from "
                      "the exit stamp to the block's start stamp (the block's first rows: "
                      "the slot address math), and its slice, from the start stamp to the "
                      "end stamp (the Timeline's hatched slice); the rows after the end "
                      "stamp (the last stores and the EXIT) are "
                      + unmeasured.format(m="block end stamp")
                      + (f"; {len(recs) - measured_block} warp(s) carry no exit block "
                         "stamps and count to their exit stamp"
                         if measured_block < len(recs) else ""))
    else:
        block_note = ("this capture measured no exit block: each warp's instrumentation "
                      "rows after its exit stamp are " + unmeasured.format(m="exit stamp"))
    return {
        "warps": len(recs), "sms": nsm, "span_us": round(_us(span, ghz), 3),
        "span_cycles": _num_out(span), "capacity": cap, "capacity_source": cap_src,
        "peak_observed": peak_obs,
        "achieved_pct": pct(live),
        "idle_pct": {"ramp": pct(ramp), "tail": pct(tail), "turnover": pct(turnover),
                     "exit_lead_in": pct(lead) if measured_block else None,
                     "exit_block": pct(block) if measured_block else None},
        "cta_fragment_pct": pct(frag), "slot_reuse_sms": reuse_sms,
        "exit_block_note": block_note, "lifetime": lifetime,
        "sm_finish_us": {"first": round(_us(finishes[0], ghz), 3),
                         "p10": round(_us(_pctl(finishes, .1), ghz), 3),
                         "median": round(_us(_pctl(finishes, .5), ghz), 3),
                         "p90": round(_us(_pctl(finishes, .9), ghz), 3),
                         "last": round(_us(finishes[-1], ghz), 3),
                         "spread": round(_us(finishes[-1] - finishes[0], ghz), 3)},
        "sm_start_us": {"median": round(_us(_pctl(starts, .5), ghz), 3),
                        "last": round(_us(starts[-1], ghz), 3)},
        "ctas_per_sm": {"min": ctas[0], "median": _pctl(ctas, .5), "max": ctas[-1],
                        "total": sum(ctas)},
        "cta_rate_per_us": {"min": round(rate[order[0]], 3),
                            "median": round(_pctl(sorted(rate.values()), .5), 3),
                            "max": round(rate[order[-1]], 3),
                            "slowest_sms": order[:6], "fastest_sms": order[-6:],
                            "even_mean": round(sum(even) / len(even), 3) if even else None,
                            "odd_mean": round(sum(odd) / len(odd), 3) if odd else None},
        "ghz": ghz,
    }


def build(doc: dict, *, lens: dict, buckets: int = BUCKETS_DEFAULT,
          top: int = TOP_DEFAULT, by: str = "class", include_exit: bool = False,
          cap_warps: Optional[int] = None, bytes_moved: Optional[int] = None,
          roof_gbs: Optional[float] = None, sm: Optional[int] = None,
          load_window=None, load_warp: Optional[int] = None,
          load_timing: Optional[str] = None, pred_listing: Any = None) -> dict:
    """The ``kernelscope/ktime_report@1`` of one stored capture. ``pred_listing``
    (``ktime_pred.listing_of``) adds the modelled ``pred`` column; ``include_exit`` puts the
    exit store block inside each warp's life; ``sm`` narrows the population and load returns
    to one SM (ValueError when none of its warps were timed)."""
    opts = validate_options(buckets, top, by, cap_warps, bytes_moved, roof_gbs, sm,
                            load_window, load_warp, load_timing)
    table = point_table(doc, stored_wait_stats(doc))
    scanned = A.scan(doc, include_exit=include_exit, stalls=opts["by"],
                     stall_scopes="global" if opts["sm"] is None else "sm", positions=True)
    prof = A.activity_profile(doc, scanned=scanned, per_sm=True)
    if prof is None:                        # no scope exists: refuse one
        why = ("no time base" if A.time_origins(doc) is None
               else "no warp has both an entry and an exit stamp")
        for name, v in (("SM", opts["sm"]), ("warp", opts["load_warp"])):
            if v is not None:
                raise ValueError(f"{name} {v} is not in the timed capture: it times no warp "
                                 f"({why})")
    if prof is not None and opts["sm"] is not None and opts["sm"] not in prof["sms"]:
        seen = sorted(prof["sms"])
        raise ValueError(f"SM {opts['sm']} is not in the timed capture: it saw SMs "
                         + ", ".join(map(str, seen[:16])) + (" ..." if len(seen) > 16 else ""))
    if prof is not None and opts["load_warp"] is not None:
        rec = _load_warp_record(prof, opts["load_warp"])
        if rec is None:
            raise ValueError(f"warp {opts['load_warp']} is not in the timed capture "
                             "(ktime-report --warp-table all lists its warps)")
        if opts["sm"] is not None and rec[2] != opts["sm"]:
            raise ValueError(f"warp {opts['load_warp']} ran on SM {rec[2]}, not SM "
                             f"{opts['sm']}: drop --sm or pick a warp on it")
    pred_head = None
    if pred_listing is not None:
        from . import ktime_pred
        pv = ktime_pred.view(doc, pred_listing, prof, table)
        pred_head = pv["head"]
        for r in table:
            r.update(pv["points"].get(r["id"]) or {})
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    out = {"schema": SCHEMA, "kernel": doc.get("kernel") or doc.get("symbol"),
           "arch": doc.get("arch"), "gpu_type": doc.get("gpu_type"),
           **({"gpu": gpu_identity(doc)} if gpu_identity(doc) else {}),
           "launch": doc.get("launch"), "capture_mode": doc.get("capture_mode") or "detailed",
           "l2_start": doc.get("l2_start"),
           "l2_warm": doc.get("l2_warm"),
           "gpu_state": _gpu_state_words(doc.get("gpu_state")),
           "warps_total": doc.get("warps_total"), "warps_captured": doc.get("warps_captured"),
           "warps": len(A.warps_of(doc)),
           # the fewer warps a capture recorded, in the document's own words (_fewer_warps)
           **({"readback_cut": doc["readback_cut"]} if doc.get("readback_cut") else {}),
           # the ring a capture asked for and ran as direct capture instead (_ring_to_direct)
           **({"capture_fallback": doc["capture_fallback"]} if doc.get("capture_fallback")
              else {}),
           "clock_ghz": A.clock_ghz(doc),
           "clock_source": (s.get("clock_ghz") or {}).get("body_source")
           if isinstance(s.get("clock_ghz"), dict) else None,
           "lens": lens, "points": table,
           "timeline": _timeline(doc, scanned, table)}
    if prof is None:
        why = ("the capture has no time base (warps[].t0_ns and summary.clock_ghz: "
               "timebase on)" if A.time_origins(doc) is None
               else "no warp has both an entry and an exit stamp")
        out["population"] = {"skipped": why}
        out["occupancy"] = {"skipped": why}
    else:
        out["population"] = _population(doc, prof, opts, include_exit,
                                        _not_captured(doc, opts["sm"]))
        out["occupancy"] = _occupancy(doc, prof, opts["cap_warps"])
    speed_pop = out["population"]
    if include_exit and prof is not None and opts.get("bytes_moved"):
        # the speed's span ends at the last exit stamp whatever the population drew: the exit
        # store block is ktime's own record write (it moved exit_block 80.5% -> 79.8%)
        sc0 = A.scan(doc, include_exit=False, stalls=opts["by"],
                     stall_scopes="global", positions=True)
        prof0 = A.activity_profile(doc, scanned=sc0, per_sm=True)
        speed_pop = (_population(doc, prof0, opts, False) if prof0 is not None
                     else {"skipped": "no warp has both an entry and an exit stamp"})
    out["speed"] = _speed(doc, speed_pop, opts)
    out["reference"] = _reference(doc, table)
    out["load_returns"] = _load_returns(doc, prof, out["population"], opts, out["speed"])
    out["marks"] = marks_view(doc)
    out["edges"] = edges_view(doc)
    out["rings"] = ring_view(doc)
    out["hang"] = hang_view(doc)
    out["fault"] = fault_view(doc)
    out["shards"] = shards_view(doc)
    out["warnings"] = warnings_view(doc)
    out["ring_offer"] = ring_offer_text(doc)
    counted = counters_view(doc)
    if counted is not None:
        out["counters"] = counted
    if pred_head is not None:
        out["pred"] = pred_head
    # a wait point that never fired and carries no number is counted, not listed (dozens
    # of such rows made a quick capture's report 25 KB); ktime_query's points table keeps each.
    # A fired one stays for its note (a demoted single, a loop's firings, a ring's samples), and
    # so does an unread one, whose firing a full direct log may have evicted (point_states).
    from .ktime.report import point_states
    unfired = set(point_states(doc)[0])
    gone = {r["id"] for r in table if r.get("kind") in A.WAIT_KINDS and r["id"] in unfired
            and not any(k in r for k in ("med", "span", "firings", "iterations", "total"))}
    if gone:
        out["points"] = [r for r in table if r["id"] not in gone]
        out["points_unmeasured"] = [r["id"] for r in table if r["id"] in gone]
    from .ktime_lens import with_schedule_label
    return with_schedule_label(doc, out)       # the reported case: render prints it first, too


def _pct_text(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def render_lens(lens: dict, *, caveats: int = 3, coverage_shown: bool = False) -> List[str]:
    """The lens as the ``ktime`` verb prints it after a capture. ``coverage_shown``: the
    caller already printed the warp coverage, so the headline drops it."""
    from .ktime_lens import coverage_suffix, wait_source_text
    km = lens.get("key_metrics") or {}
    head = str(lens.get("headline"))
    tail = coverage_suffix(km.get("coverage") or {}) if coverage_shown else ""
    if tail and head.endswith(tail):
        head = head[:-len(tail)]
    out = [f"headline: {head}"]
    rw = (km.get("register_wall") or {}).get("text") if isinstance(km.get("register_wall"),
                                                                   dict) else None
    if rw:
        out.append(f"warning: {rw}")
    um = (km.get("unmeasured") or {}).get("text") if isinstance(km.get("unmeasured"),
                                                              dict) else None
    if um:
        out.append(str(um))
    if km.get("dependency_hint"):
        out.append(f"dependency: {km['dependency_hint']}")
    from .ktime.report import counts_text
    out.append(f"points: {counts_text(km) or '?'}; on "
               f"{km.get('warps')} warp(s); {km.get('shards')} shard(s)"
               + (f"; {km.get('points_free')} free / {km.get('points_paid')} paid capture(s)"
                  if km.get("points_free") is not None and km.get("points_paid") is not None
                  else "")
               + (f"; warp lifetime median {km['kernel_cycles_median']} cy"
                  if km.get("kernel_cycles_median") is not None else ""))
    if (km.get("previous_ktime") or {}).get("comparable") is not True \
            and str(km.get("kernel_cycles_note") or "").startswith(("NOT directly", "can't tell")):
        out.append("median: " + str(km["kernel_cycles_note"]).split(" kernel_cycles_median")[0])
    mks = [m for m in km.get("marks") or [] if m.get("med") is not None]
    if mks:
        arr = [m for m in mks if m["kind"] == "mark"]
        spans = [m for m in mks if m["kind"] != "mark"]
        out.append("marks: " + "; ".join(
            x for x in (", ".join(f"{m['name']} {_cy(m['med'])} cy" for m in arr)
                        + (" (median arrival)" if arr else ""),
                        ", ".join(f"{m['name']} {_cy(m['med'])} cy" for m in spans)
                        + (" (bracket)" if spans else "")) if x))
    if km.get("overhead"):
        out.append(f"overhead: {km['overhead']}")
    for ev in lens.get("evidence") or []:
        scope = ev.get("wait_scope")
        suffix = (f" ({scope.replace('_', ' ')})" if scope else
                  f" ({100 * ev['share']:.1f}%)" if ev.get("share") is not None else "")
        out.append(f"wait point {ev.get('point')}: median {ev.get('median_cycles')} cy"
                   f"{suffix} <- {wait_source_text(ev)}")
    from .ktime_sides import text_line
    sides = text_line(lens)          # per die side, with a cached sm_side map (or why not)
    if sides:
        out.append(sides)
    cav = [c for c in dict.fromkeys(lens.get("caveats") or []) if c not in (um, rw)]
    for c in cav[:caveats]:
        out.append(f"note: {c}")
    if len(cav) > caveats:
        out.append(f"{len(cav) - caveats} more note(s): the JSON form has them all (ktime-report --json; "
                   "over MCP, ktime_report {format: \"json\"}: report.lens.caveats)")
    return out


def render_points(table: List[dict]) -> List[str]:
    """The per-point table as text lines, the largest share first. ``n`` is the count each row's
    numbers rest on, so a mean is never shown without it."""
    from .ktime.where import line_words
    waits = [r for r in table if r.get("med") is not None]
    rest = [r for r in table if r.get("med") is None]
    waits.sort(key=lambda r: (-(r.get("share") or 0), -(r.get("med") or 0), r["id"]))
    out = [f"{'id':>3} {'row':>4} {'pc':>7} {'n':>6} {'min':>6} {'med':>6} {'mean':>7} "
           f"{'p95':>6} {'max':>6} {'share':>6}  waiting instruction  <-  producer"]
    for r in waits + rest:
        sp = r.get("span")
        if sp and r.get("med") is None:
            out.append(f"{r['id']:>3} {str(r.get('row', '')):>4} {str(r.get('pc', '')):>7} "
                       f"{_cy(sp.get('n')):>6} {_cy(sp.get('min')):>6} {_cy(sp.get('med')):>6} "
                       f"{_cy(sp.get('mean')):>7} {_cy(sp.get('p95')):>6} "
                       f"{_cy(sp.get('max')):>6} {'span':>6}  {r.get('kind')}: "
                       f"{r.get('text') or ''}{_pred_text(r)}")
            continue
        prod = r.get("producer")
        where = line_words(r.get("producer_line") or None, r.get("producer_file"),
                           r.get("producer_inlined_from"))
        prod_text = ("" if not prod else f"  <-  {prod}"
                     + (f" ({where})" if where else "")
                     + (f" +{r['producers'] - 1} more" if r.get("producers") else ""))
        share = (r["scope"].replace("_", " ") if r.get("scope") else _pct_text(r.get("share")))
        out.append(f"{r['id']:>3} {str(r.get('row', '')):>4} {str(r.get('pc', '')):>7} "
                   f"{_cy(r.get('n')):>6} {_cy(r.get('min')):>6} {_cy(r.get('med')):>6} "
                   f"{_cy(r.get('mean')):>7} "
                   f"{_cy(r.get('p95')):>6} {_cy(r.get('max')):>6} "
                   f"{share:>6}  {r.get('kind')}: {r.get('text') or ''}{prod_text}"
                   + (f"  [{r['note']}]" if r.get("note") and r.get("med") is None
                      and r.get("kind") not in ("entry", "exit") else "")
                   + _pred_text(r))
    return out


def _pred_text(r: dict) -> str:
    """A point's model column: ``pred N cy (err) at p warps per SMSP``, or why not."""
    if r.get("pred") is not None:
        err = f", {r['pred_err']:+.1f}%" if r.get("pred_err") is not None else ""
        win = (f", {r['pred_kind']}; span {_cy(r['pred_span'])} / one-shot window "
               f"{_cy(r['pred_window'])}" if r.get("pred_kind") else "")
        return (f"  | pred {_cy(r['pred'])}{err} at {r.get('pred_p')} warp(s)/SMSP "
                f"(alive {r.get('pred_alive')} per SMSP{win})")
    if r.get("pred_why"):
        return f"  | pred: {r['pred_why']}"
    return ""


def _validation_text(v) -> str:
    if v is None:
        return "none stated by the model"
    if isinstance(v, dict):
        return str(v.get("label") or v.get("text") or dumps(v))
    if isinstance(v, list):
        return "; ".join(_validation_text(x) for x in v)
    return str(v)


def render_pred(head: dict) -> List[str]:
    if head.get("refused"):
        return [f"pred (model) column: refused: {head['refused']}"]
    mw = head.get("mw_model")
    return [f"pred (model) column: {head.get('model')}: {head.get('definition')}"
            + (f"; model {mw if isinstance(mw, str) else dumps(mw)}" if mw else "")
            + f"; validation: {_validation_text(head.get('validation'))}"
            + (f"; this column: {head['column_validation']}" if head.get("column_validation") else "")
            + f"; {head.get('points', 0)} point(s) predicted; err = (pred - med) / med"]


def render_speed(sp: dict, ref: dict) -> List[str]:
    L = ["## speed"]
    if sp.get("achieved_gbs") is not None:
        L.append(f"achieved {sp['achieved_gbs']:.1f} GB/s: {sp['bytes']} bytes over the "
                 f"capture's grid span {sp['span_us']} us (first entry to last exit, the "
                 "instrumented launch"
                 + (f", overhead x{sp['overhead_ratio']}" if sp.get("overhead_ratio") else "")
                 + ")")
    if sp.get("pct_of_roof") is not None:
        L.append(f"{sp['pct_of_roof']:.1f}% of the roof {sp['roof_gbs']:g} GB/s "
                 f"({sp['roof_source']}): {sp['verdict']}")
    if sp.get("skipped"):
        L.append(f"bandwidth: {sp['skipped']}")
    if ref.get("skipped"):
        L.append(f"reference latency: {ref['skipped']}")
    elif ref.get("rows"):
        L.append(f"reference latency per load wait ({ref['rule']}):")
        for r in ref["rows"]:
            refs = ", ".join(f"{lv} {v['cy']} cy ({v['status']})"
                             for lv, v in r["ref"].items())
            L.append(f"  point {r['point']} (row {r.get('row')}, {r['form']}): median wait "
                     f"{_cy(r['med'])} cy, p95 {_cy(r.get('p95'))}; {refs}: {r['reading']}")
    return L


def _gpu_state_words(block):
    """The document's ``gpu_state`` in one phrase, or None (off, absent)."""
    from .ktime.gpu_state import summary_words
    return summary_words(block)


def render(rep: dict) -> str:
    """The report as text for a terminal or an agent (~2-8 KB), led by the run's schedule label
    when its kernel changed or its build is unverified."""
    L: List[str] = [rep["schedule_label"]] if rep.get("schedule_label") else []
    mode = rep.get("capture_mode") or "detailed"
    L.append(f"# {rep.get('kernel')} on {result_gpu_name(rep.get('gpu_type'), (rep.get('gpu') or {}).get('device_name')) or '?'}"
             + (f" [{rep['gpu']['uuid']}]" if (rep.get("gpu") or {}).get("uuid") else "")
             + f" ({rep.get('arch')}), "
             f"{_launch_text(rep.get('launch'))}, {mode} capture"
             + (f", L2 start {rep['l2_start']}" if rep.get("l2_start") else "")
             + (" (warmed by the uninstrumented kernel)"
                if (rep.get("l2_warm") or {}).get("by") == "uninstrumented" else ""))
    if rep.get("gpu_state"):
        L.append(f"GPU state before each measured launch: {rep['gpu_state']}")
    ghz = rep.get("clock_ghz")
    have = (f"captured {rep.get('warps_captured')} of {rep.get('warps_total')} warps"
            if rep.get("warps_captured") is not None and rep.get("warps_total") is not None
            else f"{rep.get('warps')} warp record(s)"
            + (f" of {rep['warps_total']}" if rep.get("warps_total") is not None else ""))
    L.append(f"{have}; SM clock "
             + (f"{ghz:.3f} GHz" if ghz else "unknown")
             + (f" ({rep['clock_source']})" if rep.get("clock_source") else ""))
    # the counts above are of the warps recorded, so the sentence that says fewer were follows them
    if (rep.get("readback_cut") or {}).get("words"):
        L.append(rep["readback_cut"]["words"])
    # a report has no hover, so the short sentence is followed by what a hover would say
    fell = rep.get("capture_fallback") or {}
    if fell.get("words"):
        L.append(" ".join(w for w in (fell["words"], fell.get("detail")) if w))
    L += render_lens(rep.get("lens") or {}, coverage_shown=True)
    if rep.get("fault"):
        L.append("")
        L += render_fault(rep["fault"])
    if rep.get("hang"):
        L.append("")
        L += render_hang(rep["hang"])
    if rep.get("counters"):
        L.append("")
        L += render_counters(rep["counters"])
    L.append("")
    L.append("## per-point waits (the engine's numbers over the captured warps; n = the samples "
             "a row's numbers rest on; share = median wait / median warp time; a wait's min is "
             "over the stored warps when they are all the engine measured, and its mean is the "
             "engine's, or for a wait figure that carries no mean the stored warps' as min; "
             "span = a bracket's or block's own cycles, min and mean included, all the engine's)")
    L += render_points(rep.get("points") or [])
    gone = rep.get("points_unmeasured") or []
    if gone:
        L.append(f"{len(gone)} wait point(s) never fired and are left out (ids {gone[:12]}"
                 f"{' ...' if len(gone) > 12 else ''}): ktime_query's points table lists each "
                 "with its note")
    if rep.get("pred"):
        L += render_pred(rep["pred"])
    if rep.get("marks"):
        L.append("")
        L += render_marks(rep["marks"])
    if rep.get("edges"):
        L.append("")
        L += render_edges(rep["edges"])
    tl = rep.get("timeline") or {}
    L.append("")
    L.append("## median warp timeline (cycles from the warp's entry; each point at the "
             "median of its first stamp over the warps that fired it)")
    L.append(f"{'at':>7} {'wait':>6} {'p95':>6} {'share':>6}  {'row':>4} {'pc':>7}  point")
    for r in tl.get("rows") or []:
        share = (r["scope"].replace("_", " ") if r.get("scope")
                 else _pct_text(r.get("share")) if r.get("med") is not None else "")
        loop = f" (loop {r['loop']}: the last firing)" if r.get("loop") else ""
        prod = f"  <- {r['producer']}" if r.get("producer") else ""
        L.append(f"{_cy(r['at']):>7} {_cy(r.get('med')) if r.get('med') is not None else '':>6} "
                 f"{_cy(r.get('p95')) if r.get('p95') is not None else '':>6} {share:>6}  "
                 f"{str(r.get('row', '')):>4} {str(r.get('pc', '')):>7}  "
                 f"{r.get('kind')}: {r.get('text') or ''}{loop}{prod}")
    tc = tl.get("total_cycles") or {}
    if tc:
        L.append(f"warp time entry->exit: median {tc.get('med')} cy, p5 {tc.get('p5')}, "
                 f"p95 {tc.get('p95')}, max {tc.get('max')} (n {tc.get('n')})")
    xb = tl.get("exit_block") or {}
    rows_txt = f"{xb['rows']} rows" if xb.get("rows") else "rows"
    if xb.get("lifetime"):
        L.append(f"exit block ({rows_txt}): not measured; this lifetime capture reads its end "
                 "clock at the block's first row, so each warp's time above ends there")
    elif xb.get("cost"):
        c = xb["cost"]
        lead = (f"its first rows run from the exit stamp to the block's start stamp (median "
                f"{_cy(xb['lead_in_med'])} cy), then " if xb.get("lead_in_med") is not None
                else "")
        src = ("the report's exit_block_cost" if c.get("source") == "artifact"
               else f"computed over {c.get('n')} warps")
        L.append(f"then the exit store block ({rows_txt}; instrumentation, not the kernel): "
                 f"{lead}its slice from the start stamp to the end stamp (median "
                 f"{_cy(c.get('med'))} cy, {src})"
                 + (f": {xb['settle']}" if xb.get("settle") else ""))
    if tl.get("unfired"):
        L.append(f"never fired on any warp: points {tl['unfired'][:12]}")
    if tl.get("unplaced"):
        L.append(f"fired, but no stamp this timeline can place: points {tl['unplaced'][:12]} "
                 "(their numbers are in the per-point table)")
    if tl.get("unread"):
        L.append(f"no kept firing, though they may have fired (the direct log overflowed "
                 f"or did not decode them): points {tl['unread'][:12]}")
    L.append("")
    pop = rep.get("population") or {}
    if pop.get("skipped"):
        L.append(f"## warps over time: skipped ({pop['skipped']})")
    else:
        L.append(f"## warps over time: {pop['buckets']} buckets of {pop['bucket_us']} us over "
                 f"{pop['span_us']} us; "
                 + (f"per-SM average over {pop['sms']} SM{'' if pop['sms'] == 1 else 's'} "
                    f"({pop['warps']} timed warps)" if pop.get("sm") is None else
                    f"SM {pop['sm']}'s own counts ({pop['sm_warps']} timed warps on it; a cell "
                    "outside its first entry and last end is -)"))
        heads = list(pop["series"])
        if "alive" in heads:
            heads[heads.index("alive") + 1:heads.index("alive") + 1] = ["alive_min", "alive_max"]
        wid = [max(7, len(h)) for h in heads]
        L.append("   #    t_us  " + " ".join(f"{h:>{n}}" for h, n in zip(heads, wid)))
        blind = [h for h in heads if h not in ("alive", "alive_min", "alive_max", "ctas",
                                                "loop_nc", "unmeas_nc")]

        def cell(row, h):
            if row.get(h) is None:
                return "-"
            if h in blind and row.get("waits_captured") is False:
                return "n/c"
            return format(row[h], ".2f")
        for row in pop["rows"]:
            L.append(f"{row['i']:>4} {row['t_us']:>7.2f}  " + " ".join(
                f"{cell(row, h):>{n}}" for h, n in zip(heads, wid)))
        notes = ["alive = warps between their entry and exit stamps"
                 + ("; each warp's exit store block IS included (the Timeline's 'include "
                    "exit store block')" if pop.get("exit_block_included")
                    else "; the exit store block is NOT included (--exit-block, exit_block: "
                         "true, includes it)"),
                 ("alive_min / alive_max = the fewest and the most warps alive on SM "
                  f"{pop['sm']} at any instant of the bucket (the Timeline window readout's "
                  "min and max)" if pop.get("sm") is not None else
                  "alive_min / alive_max = the fewest and the most warps alive on the whole "
                  "grid at any instant of the bucket (the Timeline window readout's min and "
                  "max), divided by the SM count like alive, so an edge bucket's min can "
                  "read about 1 / SMs"),
                 "ctas = CTAs from their first captured warp's entry to their last "
                 "captured warp's end"]
        if "waiting" in heads:
            notes.append("waiting = warps inside a measured wait (the clock constant taken "
                         "off its start; one warp counts once per type)"
                         + (f"; by {'wait class' if pop.get('by') == 'class' else 'point'}, "
                            f"the {len(pop['shown'])} largest of {len(pop['types'])}"
                            if pop.get("types") else ""))
        if pop.get("loop_uncaptured"):
            notes.append("loop_nc = warps inside a loop's iterations whose waits this capture "
                         "did not record (a loops=last point, as --quick runs every loop, keeps "
                         "its last firing); n/c = "
                         "not captured: at least half the live warps are there, so the wait "
                         "columns cannot say what they waited on. --loops immediate or ring "
                         "records every firing")
        if pop.get("unmeasured_uncaptured"):
            notes.append(f"unmeas_nc = warps between two recorded stamps that may pass one of "
                         f"the {pop.get('unmeasured_waits')} wait point(s) the plan selected and "
                         "did not measure; n/c = at least half the live warps are in loop_nc "
                         "or unmeas_nc, so the wait columns cannot say what they waited on. "
                         "The summary names the regions and the fix")
        if pop.get("labels"):
            notes.append("points: " + "; ".join(f"{k} = {v}" for k, v in pop["labels"].items()))
        if pop.get("omitted_shards"):
            notes.append(f"{pop['omitted_shards']} wait(s) measured in another launch (shard) "
                         "are left out")
        if pop.get("raw"):
            notes.append(f"{pop['raw']} wait(s) carry no calibrated constant (raw spans)")
        if pop.get("missing_exit"):
            notes.append(f"{pop['missing_exit']} warp(s) carry no exit block stamps")
        if pop.get("skipped"):
            notes.append(f"{pop['skipped']} warp(s) without usable times are left out")
        notes.append(f"GPU-wide peaks: {pop['peak_gpu']['alive']} warps, "
                     f"{pop['peak_gpu']['ctas']} CTAs; first SM to finish {pop['first_sm']}, "
                     f"last {pop['last_sm']}")
        L += [f"({n})" for n in notes]
    L.append("")
    if rep.get("load_returns"):
        L += render_load_returns(rep["load_returns"])
        L.append("")
    loops = render_loops(rep.get("points") or [], ring_offer=rep.get("ring_offer"))
    if loop_rows(rep.get("points") or []) or rep.get("ring_offer"):
        L.append("## loop points (per iteration)")
        L += loops
        L.append("")
    if rep.get("rings"):
        L += render_rings(rep["rings"])
        L.append("")
    L += render_speed(rep.get("speed") or {}, rep.get("reference") or {})
    L.append("")
    occ = rep.get("occupancy") or {}
    if occ.get("skipped"):
        L.append(f"## occupancy accounting: skipped: {occ['skipped']}")
    else:
        L.append(f"## occupancy accounting ({occ['warps']} warps on {occ['sms']} SMs over "
                 f"{occ['span_us']} us; capacity {occ['capacity']} warps/SM, "
                 f"{occ['capacity_source']}; peak seen {occ['peak_observed']})")
        if occ["peak_observed"] > occ["capacity"]:
            L.append(f"WARNING: an SM held {occ['peak_observed']} warps at once, more than the "
                     f"capacity {occ['capacity']}: pass --cap-warps (cap_warps)")
        L.append(f"achieved occupancy {occ['achieved_pct']:.1f}% (warp-live time between entry "
                 "and exit stamps / capacity x span)")
        idle = occ["idle_pct"]
        L.append("idle warp-slot time, % of capacity x span:")
        L.append(f"  ramp        {idle['ramp']:5.1f}%  SMs waiting for their first warp")
        L.append(f"  tail        {idle['tail']:5.1f}%  SMs done while others still run")
        L.append(f"  turnover    {idle['turnover']:5.1f}%  empty slots inside each SM's busy "
                 "span: CTA turnover and wave edges, plus unmeasured exit rows (below)")
        if idle.get("exit_block") is not None:
            L.append(f"  exit lead   {idle['exit_lead_in']:5.1f}%  the exit block's first rows, "
                     "exit stamp to block start stamp (instrumentation, not the kernel)")
            L.append(f"  exit block  {idle['exit_block']:5.1f}%  the exit block's slice, start "
                     "stamp to end stamp (instrumentation, not the kernel)")
        L.append(f"  ({occ['exit_block_note']})")
        L.append(f"CTA fragmentation {occ['cta_fragment_pct']:.1f}% of capacity x span: exited "
                 f"warps whose CTA still runs; an SM that hands such a slot on before the CTA "
                 f"ends does not lose it (proven on {occ['slot_reuse_sms']} of {occ['sms']} SMs: "
                 f"holding each CTA's slots to its last exit would need more than "
                 f"{occ['capacity']} warps at once)")
        f = occ["sm_finish_us"]
        L.append(f"SM finish (last exit stamp, us from the first entry): first {f['first']}  "
                 f"p10 {f['p10']}  median {f['median']}  p90 {f['p90']}  last {f['last']}  "
                 f"(spread {f['spread']})")
        s0 = occ["sm_start_us"]
        L.append(f"SM start (first entry, us): median {s0['median']}  last {s0['last']}")
        c = occ["ctas_per_sm"]
        L.append(f"CTAs per SM: min {c['min']}  median {c['median']}  max {c['max']}  "
                 f"(total {c['total']})")
        r = occ["cta_rate_per_us"]
        L.append(f"per-SM CTA rate (CTAs/us over its busy span): min {r['min']}  median "
                 f"{r['median']}  max {r['max']}; slowest SMs {r['slowest_sms']}, fastest "
                 f"{r['fastest_sms']}"
                 + (f"; even-SM mean {r['even_mean']} vs odd {r['odd_mean']}"
                    if r.get("even_mean") is not None and r.get("odd_mean") is not None else ""))
    if rep.get("shards"):
        L.append("")
        L += render_shards(rep["shards"])
    if rep.get("warnings"):
        L.append("")
        L += render_warnings(rep["warnings"])
    L.append("")
    L.append("(any other question, warp by warp and firing by firing: lineinfo-split ktime-sql "
             "DOC \"SELECT ...\" or /mcp ktime_query {run_id, sql})")
    return "\n".join(L) + "\n"


def group_view(doc: dict, tag: str) -> dict:
    """The early or late warp group of a capture that chose them (D11): per-point medians,
    warp time and warps. ValueError when the run chose none."""
    if tag not in ("early", "late"):
        raise ValueError("--warps takes early or late")
    warps = A.warps_of(doc)
    mine = [w for w in warps if w.get("group") in (tag, "both")]
    if not any(w.get("group") for w in warps):
        raise ValueError("this capture chose no early/late warp groups: run "
                         "ktime {name, function, warps: {\"early\": M, \"late\": "
                         "N}} (CLI: --warps '{\"early\": M, \"late\": N}')")
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    per = {r.get("id"): r for r in s.get("per_point") or [] if isinstance(r, dict)}
    table = {r["id"]: r for r in point_table(doc)}
    rows = []
    for pid, r in per.items():
        st = (r.get("groups") or {}).get(tag) if isinstance(r.get("groups"), dict) else None
        if not isinstance(st, dict):
            continue
        t = table.get(pid) or {}
        rows.append({"id": pid, "kind": t.get("kind"), "row": t.get("row"), "pc": t.get("pc"),
                     "text": t.get("text"), "n": st.get("n"), "med": st.get("med"),
                     "p95": st.get("p95"), "max": st.get("max"),
                     "all_med": t.get("med")})
    rows.sort(key=lambda r: -(r.get("med") or 0))
    specs = A.compile_points(doc)
    listed = []
    for w in mine[:GROUP_WARPS_MAX]:
        lo, hi, _w, _p = A.warp_life(w, specs)
        listed.append({k: v for k, v in (("warp", w.get("warp", w.get("slot"))),
                                          ("cta", w.get("cta")), ("smid", w.get("smid")),
                                          ("group", w.get("group")),
                                          ("cycles", None if lo is None or hi is None
                                           else hi - lo),
                                          ("t0_ns", w.get("t0_ns"))) if v is not None})
    total = (s.get("total_cycles_groups") or {}).get(tag) \
        if isinstance(s.get("total_cycles_groups"), dict) else None
    sel = (s.get("selection") or {}).get("warps") or {}
    return {"group": tag, "warps": len(mine), "listed": listed,
            "listed_all": len(mine) <= GROUP_WARPS_MAX, "total_cycles": total,
            "points": rows, "by": sel.get("by"), "unit": sel.get("unit")}


def render_group(g: dict) -> str:
    L = [f"## {g['group']} warps: {g['warps']}"
         + (f" (by {g['by']}, unit {g['unit']})" if g.get("by") else "")]
    tc = g.get("total_cycles") or {}
    if tc:
        L.append(f"warp time entry->exit: median {tc.get('med')} cy, p95 {tc.get('p95')}, "
                 f"max {tc.get('max')}")
    L.append(f"{'id':>3} {'row':>4} {'pc':>7} {'med':>6} {'p95':>6} {'max':>6} {'all':>6}  point")
    for r in g["points"]:
        L.append(f"{r['id']:>3} {str(r.get('row', '')):>4} {str(r.get('pc', '')):>7} "
                 f"{_cy(r.get('med')):>6} {_cy(r.get('p95')):>6} {_cy(r.get('max')):>6} "
                 f"{_cy(r.get('all_med')):>6}  {r.get('kind')}: {r.get('text') or ''}")
    L.append(f"{'warp':>7} {'cta':>6} {'sm':>4} {'cycles':>7}  group")
    for w in g["listed"]:
        L.append(f"{str(w.get('warp', '')):>7} {str(w.get('cta', '')):>6} "
                 f"{str(w.get('smid', '')):>4} {_cy(w.get('cycles')):>7}  {w.get('group')}")
    if not g["listed_all"]:
        L.append(f"(the first {GROUP_WARPS_MAX} of {g['warps']} warps are listed)")
    return "\n".join(L) + "\n"
