"""ktime-report's load returns, speed against the roof, and the timing law's reference
latency for load waits."""
from __future__ import annotations

import bisect
import re
import statistics
from typing import Any, Dict, List, Optional

import numpy as np

from . import ktime_activity as A
from .jsvalue import _get, _js_str
from .ktime_views import (_cy, _num_out, _us)


LOAD_RULE = ("bytes = 32 lanes x the load's width per warp (1:1 coalescing: LDG.E.128 returns "
             "512 B, no width modifier 32 bits), counted once per warp for a load outside "
             "loops and once per kept firing inside one, at its consumer wait's end (not the "
             "memory's completion); only loads the capture proves complete at that wait "
             "count; nothing is scaled up for uncaptured warps or loads; GB/s = 1e9 B/s = "
             "bytes x GHz / cycles")
LOAD_RULE_LEGACY = ("; BUT {n} sample(s) (legacy_samples) come from a capture older than the "
                    "completion proofs, whose wait's lone LDG producer counts as complete "
                    "unproven")


def _gbs(x: float) -> float:
    """GB/s to 4 significant digits: a small kernel's 0.0551 stays."""
    return float(f"{x:.4g}")


def _load_reading(rows: List[dict], spans: List[tuple], ghz: float, lo_s, hi_s,
                  start) -> Optional[dict]:
    """Ramp, body and tail of the bucket GB/s against the steady rate, the median GB/s of
    the buckets with returns. The ramp ends at the first bucket at 80% of it, the tail starts
    after the last. ``spans``: each row's clipped ``(lo, hi)``, None outside the scope. None
    with returns in fewer than 3 buckets."""
    live = [i for i, r in enumerate(rows) if spans[i] is not None and r["gbs"] is not None]
    full = [i for i in live if rows[i]["bytes"] > 0]
    if len(full) < 3:
        return None
    steady = statistics.median(rows[i]["gbs"] for i in full)
    hot = [i for i in live if rows[i]["gbs"] >= 0.8 * steady]
    first, last = hot[0], hot[-1]
    total = sum(rows[i]["bytes"] for i in live)

    def part(ix, a, b):
        n = sum(rows[i]["bytes"] for i in ix)
        return (round(100.0 * n / total, 1), _gbs(n * ghz / (b - a)) if b > a else None)
    peak = max(full, key=lambda i: rows[i]["gbs"])
    ramp_pct, _ = part([i for i in live if i < first], lo_s, spans[first][0])
    body_pct, body_gbs = part([i for i in live if first <= i <= last],
                              spans[first][0], spans[last][1])
    tail_pct, tail_gbs = part([i for i in live if i > last], spans[last][1], hi_s)
    return {"steady_gbs": _gbs(steady), "buckets_with_returns": len(full),
            "peak_bucket": peak, "peak_gbs": rows[peak]["gbs"],
            "peak_x_steady": round(rows[peak]["gbs"] / steady, 1),
            "first_bucket": first, "ramp_us": round(_us(spans[first][0] - lo_s, ghz), 3),
            "ramp_bytes_pct": ramp_pct,
            "last_bucket": last, "body_from_us": round(_us(spans[first][0] - start, ghz), 3),
            "body_to_us": round(_us(spans[last][1] - start, ghz), 3),
            "body_bytes_pct": body_pct, "body_gbs": body_gbs,
            "dips": sum(1 for i in live if first < i < last and i not in hot),
            "tail_us": round(_us(hi_s - spans[last][1], ghz), 3),
            "tail_bytes_pct": tail_pct, "tail_gbs": tail_gbs}


def _load_withheld(r: dict, where: str = "") -> List[str]:
    """Why the capture proves too little for a ramp / body / tail reading (an ambiguous
    capture's bytes all fell in bucket 0 and read as a 120 us tail)."""
    out = []
    amb = r["ambiguous"] - (r.get("ambiguous_dropped") or 0)   # the waits the timing keeps
    if amb > r["samples"]:
        out.append(f"{amb} waits could not prove their load complete, more than "
                   f"the {r['samples']} that count")
    if r["missing_sites"]:
        # cp.async / TMA sites have no width rule: never counted, so always missing
        unsized = r.get("unsized_sites") or 0
        if r["missing_sites"] > unsized:
            out.append(f"{r['missing_sites'] - unsized} of {r['static_sites']} load sites "
                       f"returned nothing{where}"
                       + (f" ({r['other_shards']} waits measured in other launches are left "
                          "out by reference timing)" if r["other_shards"] else ""))
        if unsized:
            out.append(f"{unsized} of {r['static_sites']} load sites are LDGSTS / UTMALDG "
                       "(cp.async / TMA), which the load returns do not count")
    loops = _loop_gaps(r)
    if loops:
        out.append(f"{loops} loop waits keep only some firings or prove no load (loops=last / "
                   "stats keep the first and last; ring and immediate keep every one)")
    if r["unknown_widths"]:
        out.append(f"{r['unknown_widths']} global-load waits have no LDG to size")
    return out


def _loop_gaps(r: dict) -> int:
    """Loop waits whose firings are not all counted: partial loops, less the marks of
    stats points run once, plus loop waits no proven load completes."""
    return (r["partial_loops"] - (r.get("one_trip_loop_marks") or 0)
            + (r.get("ambiguous_loop_waits") or 0))


def _scope_evidence(doc: dict, r: dict, one) -> dict:
    """The completeness counts of SM ``one`` alone: another SM's waits neither withhold
    its reading nor count as its sites."""
    got = dict((r.get("by_sm") or {}).get(one) or {})
    names = got.pop("site_names", set())
    out = {k: got.get(k, 0) for k in ("ambiguous", "other_shards", "partial_loops",
                                      "unknown_widths", "samples", "ambiguous_loop_waits",
                                      "one_trip_loop_marks", "legacy_samples",
                                      "ambiguous_dropped")}
    census = doc.get("load_instructions")
    census = census if isinstance(census, list) else None
    out["static_sites"] = None if census is None else len(census)
    out["missing_sites"] = (None if census is None else sum(   # as load_returns counts them
        1 for p in census if _js_str(_get(p, "pc")) not in names))
    out["unsized_sites"] = min(_unsized_sites(doc), out["missing_sites"] or 0)
    return out


def _unsized_sites(doc: dict) -> int:
    """The census's load sites no width rule sizes: always among the missing."""
    census = doc.get("load_instructions")
    return sum(1 for p in census if _UNSIZED_LOAD.match(str(_get(p, "text") or "").strip())) \
        if isinstance(census, list) else 0


_UNSIZED_LOAD = re.compile(r"(?:@\S+\s+)?(?:LDGSTS|UTMALDG)(?:\.|\s|$)")


def _load_returns(doc: dict, prof: Optional[dict], pop: dict, opts: dict, speed: dict) -> dict:
    """``load_returns``: the Timeline's "load bandwidth" on the population's buckets, over
    the scope (grid or ``sm``, or ``load_warp``). Per bucket: bytes, GB/s over the part the
    scope lived, and the rolling bandwidth's max there; then a ramp / body / tail reading,
    withheld with the reasons when the capture proves too little."""
    if prof is None:
        return {"skipped": pop.get("skipped")}
    specs = [sp for sp in A.compile_points(doc) if sp.kind == "sb_wait"]
    loads = [sp for sp in specs
             if any(A.global_load_bytes(p.get("text")) is not None
                    for p in (sp.pt.get("producers") or []) if isinstance(p, dict))
             or "global-load" in A.point_classes(sp.pt)]
    if not loads:
        return {"skipped": "no wait point waits on a global load (LDG) in this capture: the "
                           "load returns are the bytes of each LDG at the wait that consumes it"}
    one, warp, timing = opts["sm"], opts["load_warp"], opts["load_timing"]
    g = prof["global"]
    sc = g if one is None else prof["sms"][one]
    lo_s, hi_s = sc["start"], sc["end"]
    if warp is not None:                    # build refused a warp it does not time
        rec = _load_warp_record(prof, warp)
        lo_s, hi_s = rec[0], rec[1]
    try:
        r = A.load_returns(doc, prof, warp, timing)
    except ValueError as e:                 # where the Timeline's graph throws
        return {"skipped": str(e)}
    # never more than the missing sites (a census row can share a pc)
    r["unsized_sites"] = min(_unsized_sites(doc), r["missing_sites"] or 0)
    key = "global" if one is None else one
    samples = r["scopes"].get(key) or []
    counts = {k: r[k] for k in ("sites", "static_sites", "missing_sites", "samples", "bytes",
                                "ambiguous", "other_shards", "partial_loops", "unknown_widths",
                                "aligned_samples", "aligned_shards", "alignment_residual",
                                "captured_warps", "total_warps", "ambiguous_loop_waits",
                                "one_trip_loop_marks", "unsized_sites", "legacy_samples",
                                "ambiguous_dropped")}
    where = ("the grid" if one is None else f"SM {one}") + (f", warp {warp}" if warp is not None
                                                            else "")
    ev = _scope_evidence(doc, r, one) if one is not None and warp is None else r
    # the counts above are the whole capture's (or the warp's): label them, and give an SM's own
    counts.update(scope="grid" if one is None else f"SM {one}", warp=warp, timing=timing,
                  totals_scope="grid" if warp is None else f"warp {warp}",
                  scope_warps=pop.get("sm_warps") if one is not None and warp is None else None,
                  scope_samples=len(samples), scope_bytes=sum(e["bytes"] for e in samples))
    if ev is not r:
        counts["sm_evidence"] = {k: ev[k] for k in (
            "samples", "ambiguous", "other_shards", "partial_loops", "unknown_widths",
            "ambiguous_loop_waits", "one_trip_loop_marks", "static_sites", "missing_sites",
            "unsized_sites", "legacy_samples", "ambiguous_dropped")}
    if not samples:
        # an ambiguous wait reference timing dropped is another launch's
        kept = {"ambiguous": ev["ambiguous"] - (ev.get("ambiguous_dropped") or 0),
                "other_shards": ev["other_shards"] + (ev.get("ambiguous_dropped") or 0),
                "unknown_widths": ev["unknown_widths"]}
        why = [f"{kept[k]} {w}" for k, w in (("ambiguous", "ambiguous (no load proven complete "
                                                           "at the wait)"),
                                             ("other_shards", "from another launch (reference "
                                                              "timing)"),
                                             ("unknown_widths", "of unknown width"))
               if kept[k]]
        n = len(loads)
        return {"skipped": f"no load returns: {n} global-load wait point{'' if n == 1 else 's'}"
                           f", 0 samples on {where}" + ("; excluded: " + ", ".join(why)
                                                       if why else ""), **counts}
    ghz = prof["ghz"]
    start, end, nb = g["start"], g["end"], opts["buckets"]
    if not hi_s > lo_s:                     # the scope's own life, not the grid's
        return {"skipped": f"the timed warps of {where} span 0 cycles: no time to spread "
                           "the returns over", **counts}
    width = (end - start) / nb
    bounds = [start + i * width for i in range(nb)] + [end]
    window = opts["load_window"] or width
    curve = A.rolling_bandwidth({"scopes": {key: samples}}, window)[key]

    def bucket(t):
        # a return on the scope's last instant belongs to the bucket holding that instant
        i = min(nb - 1, max(0, bisect.bisect_right(bounds, t) - 1))
        return i - 1 if i and bounds[i] >= hi_s else i
    per = [0] * nb
    for e in samples:
        per[bucket(e["t"])] += e["bytes"]
    # the readout is half-open, so the bucket holding the scope's last instant also reads the
    # curve there
    at_end = (bucket(hi_s), A.population_at(curve, hi_s))
    rows, spans = [], []
    for i in range(nb):
        a, b = max(bounds[i], lo_s), min(bounds[i + 1], hi_s)
        row = {"i": i, "t_us": round(_us(bounds[i] - start, ghz), 3)}
        if not (b > a or (per[i] and i == at_end[0])):
            rows.append(dict(row, bytes=None, gbs=None, roll_max_gbs=None))
            spans.append(None)
            continue
        st = A.population_stats(curve, bounds[i], bounds[i + 1], lo_s, hi_s)
        mx = None if st is None else st["max"]
        if i == at_end[0]:
            mx = at_end[1] if mx is None else max(mx, at_end[1])
        rows.append(dict(row, bytes=per[i], gbs=_gbs(per[i] * ghz / (b - a)) if b > a else None,
                         roll_max_gbs=None if mx is None else _gbs(mx * ghz / window)))
        spans.append((a, b))
    peak_at = (curve["ts"][int(np.argmax(curve["act"]))] if curve["act"].size else start)
    roll = {"gbs": _gbs(curve["peak"] * ghz / window),
            "t_us": round(_us(float(peak_at) - start, ghz), 3)}
    roof = speed.get("roof_gbs") if isinstance(speed, dict) else None
    withheld = (_load_withheld(ev, f" on SM {one}") if ev is not r else _load_withheld(r))
    reading = None if withheld else _load_reading(rows, spans, ghz, lo_s, hi_s, start)
    if not withheld and reading is None:
        withheld = ["returns fall in fewer than 3 buckets: too few for a ramp, body and tail"]
    if reading is not None:
        # one unproved load in the ramp or the tail can flip "no returns there"
        a0 = spans[reading["first_bucket"]][0]
        a1 = spans[reading["last_bucket"]][1]
        edge = sum(1 for t, sm in r["ambiguous_at"]
                   if (one is None or sm == one) and lo_s <= t <= hi_s
                   and not (a0 <= t < a1 or t == a1 == hi_s))
        if edge:
            withheld = [f"{edge} ambiguous wait{'' if edge == 1 else 's'} (no load proven "
                        "complete) end in the ramp or the tail, where one load changes the "
                        "reading"]
            reading = None
    bucket_us = _us(width, ghz)
    rule = LOAD_RULE + (LOAD_RULE_LEGACY.format(n=ev["legacy_samples"])   # the scope's own
                        if ev["legacy_samples"] else "")
    return {**counts, "window_cycles": _num_out(window),
            "window_source": "given" if opts["load_window"] else "the bucket width",
            "window_over_bucket": window > width * (1 + 1e-12),
            "buckets": nb, "bucket_us": round(bucket_us, 4), "rule": rule,
            "rows": rows, "rolling_peak": roll, "roof_gbs": roof,
            "over_roof": None if roof is None else roll["gbs"] > roof,
            "buckets_over_roof": (None if roof is None else
                                  sum(1 for x in rows if (x["gbs"] or 0) > roof)),
            "withheld": withheld, "reading": reading}


def _load_warp_record(prof: dict, warp):
    """The profile record of warp ``warp``, the first in the graph's record order, or None."""
    return next((r for r in sorted(prof["records"], key=lambda r: 1e9 if r[2] is None else r[2])
                 if A.slot_of(r[8]) == warp), None)


def render_load_returns(lr: dict) -> List[str]:
    """The ``## load returns`` section."""
    if lr.get("skipped"):
        return [f"## load returns: skipped ({lr['skipped']})"]
    wsrc = ("the bucket width" if lr["window_source"] != "given" else "given")
    tot = lr["total_warps"] if lr["total_warps"] is not None else "?"
    who = (f"from warp {lr['warp']} only" if lr.get("warp") is not None else
           f"from its {lr['scope_warps']} captured warps (the grid's {lr['captured_warps']} of "
           f"{tot})" if lr.get("scope_warps") is not None else
           f"from the captured warps ({lr['captured_warps']} of {tot})")
    scope = "the grid" if lr["scope"] == "grid" else lr["scope"]
    L = [f"## load returns: LDG bytes per bucket {who}, summed over {scope}, {lr['timing']} "
         f"timing ({lr['buckets']} buckets of {lr['bucket_us']} us; roll max = the rolling "
         f"bandwidth over {_cy(lr['window_cycles'])} cycles at its highest in the bucket, "
         f"{wsrc})"]
    L.append(f"{'#':>4} {'t_us':>7} {'bytes':>10} {'GB/s':>8} {'roll max':>9}")
    for r in lr["rows"]:
        def c(v, fmt="g"):
            return "-" if v is None else format(v, fmt)
        L.append(f"{r['i']:>4} {r['t_us']:>7.2f} {c(r['bytes'], 'd'):>10} {c(r['gbs']):>8} "
                 f"{c(r['roll_max_gbs']):>9}")
    rd = lr.get("reading")
    rp = lr["rolling_peak"]
    notes = []
    if rd:
        notes.append(f"steady rate {rd['steady_gbs']:g} GB/s: the median of the "
                     f"{rd['buckets_with_returns']} buckets with returns; "
                     f"peak {rd['peak_gbs']:g} GB/s in bucket {rd['peak_bucket']}, "
                     f"{rd['peak_x_steady']:g}x it")
        notes.append("ramp: none, the scope's first bucket already runs at 80% of the steady "
                     "rate or more" if not rd["ramp_us"] else
                     f"ramp: {rd['ramp_us']} us from the scope's first entry to bucket "
                     f"{rd['first_bucket']}, the first at 80% of the steady rate or more; "
                     f"{rd['ramp_bytes_pct']}% of the bytes return before it")
        notes.append(f"body: {rd['body_from_us']} to {rd['body_to_us']} us (buckets "
                     f"{rd['first_bucket']}-{rd['last_bucket']}), {rd['body_bytes_pct']}% of "
                     f"the bytes at a mean {rd['body_gbs']:g} GB/s over that whole span"
                     + (f"; {rd['dips']} bucket(s) inside fall below 80% of the steady rate"
                        if rd["dips"] else ""))
        notes.append("tail: none, the last bucket at 80% of the steady rate reaches the "
                     "scope's last end" if not rd["tail_us"] else
                     f"tail: {rd['tail_us']} us from the end of bucket {rd['last_bucket']} to "
                     f"the scope's last end, {rd['tail_bytes_pct']}% of the bytes at a mean "
                     f"{rd['tail_gbs']:g} GB/s")
    elif lr.get("withheld"):
        notes.append("no ramp / body / tail reading: " + "; ".join(lr["withheld"])
                     + " (the table holds only what the capture proves)")
    over = [x for x in (
        "the window" if lr.get("over_roof") else None,
        f"{lr['buckets_over_roof']} bucket(s)" if lr.get("buckets_over_roof") else None) if x]
    # name only what is above the roof
    notes.append(f"the busiest {_cy(lr['window_cycles'])}-cycle window ending at {rp['t_us']} "
                 f"us: {rp['gbs']:g} GB/s (captured warps only)"
                 + (f"; above the roof {lr['roof_gbs']:g} GB/s: " + " and ".join(over)
                    + "; wait ends bunch the returns and L1/L2 hits count too, so this is no "
                    "DRAM rate" if over else ""))
    if lr.get("window_over_bucket"):
        notes.append("the window is wider than a bucket: roll max spreads it and can read "
                     "below GB/s")
    notes.append(lr["rule"])
    left = [f"{lr[k]} {w}" for k, w in (("ambiguous", "ambiguous"),
                                        ("other_shards", "other-launch"),
                                        ("unknown_widths", "unknown-width")) if lr[k]]
    loops = _loop_gaps(lr)
    if loops:
        left.append(f"{loops} incomplete-loop")
    unsized = lr.get("unsized_sites") or 0
    if (lr["missing_sites"] or 0) > unsized:
        left.append(f"{lr['missing_sites'] - unsized} load site(s) with no returns")
    if unsized:
        left.append(f"{unsized} LDGSTS / UTMALDG site(s)")
    notes.append(("" if lr["scope"] == "grid" else
                  f"{lr['scope']}: {lr['scope_samples']} samples, {lr['scope_bytes']} B; the "
                  "grid: ")
                 + f"{lr['samples']} samples, {lr['bytes']} B from {lr['captured_warps']} of "
                 f"{tot} warps, {lr['sites']} of "
                 f"{lr['static_sites'] if lr['static_sites'] is not None else '?'} load sites; "
                 + ("not counted: " + ", ".join(left) if left else "nothing left out"))
    if lr["aligned_samples"]:
        notes.append(f"{lr['aligned_samples']} samples come from aligning other launches "
                     f"(shards {lr['aligned_shards']}; worst residual "
                     f"{_cy(lr['alignment_residual'])} cy): their times are estimates")
    return L + [f"({n})" for n in notes]


ROOF_FACTS = ("copy_roof_gbps", "dram_read_gbps", "dram_peak_gbps")


def _catalog_roof(doc: dict) -> tuple:
    """``({gbs, source}, None)`` from the GPU catalog's device facts for the board the capture
    ran on; ``(None, None)`` when the catalog has no roof for it; ``(None, why)`` when the
    catalog cannot answer here (no KernelBox, or a catalog that does not load)."""
    gpu = ((doc.get("run_provenance") or {}).get("gpu") or {})
    name = gpu.get("device_name")
    if not isinstance(name, str) or not name:
        return None, None
    try:
        from kerneltools import gpu_catalog
    except ImportError as e:
        return None, f"the GPU catalog does not import here ({e})"
    facts_of = getattr(gpu_catalog, "device_facts", None)
    try:
        facts = facts_of(device_name=name) if facts_of else None
    except gpu_catalog.GpuCatalogError as e:
        return None, f"the GPU catalog does not load ({e})"
    for key in ROOF_FACTS:
        f = (facts or {}).get(key)
        v = f.get("value") if isinstance(f, dict) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return {"gbs": float(v),
                    "source": f"gpu_catalog {key} ({f.get('kind')}) for {name}"}, None
    return None, None


def _speed(doc: dict, pop: dict, opts: dict) -> dict:
    """Achieved bandwidth against the device's roof. The time is the grid span without the
    exit store block (ktime's own record write), so it is the instrumented launch and counts
    only when every warp was captured. The bytes are the caller's; the roof is ``roof_gbs``,
    else the GPU catalog's device facts."""
    out: Dict[str, Any] = {"bytes": opts.get("bytes_moved")}
    roof, no_roof_why = (({"gbs": opts["roof_gbs"], "source": "roof_gbs (given)"}, None)
                         if opts.get("roof_gbs") else _catalog_roof(doc))
    if roof:
        out["roof_gbs"], out["roof_source"] = roof["gbs"], roof["source"]
    span = pop.get("span_us") if isinstance(pop, dict) else None
    total, got = A.num(doc.get("warps_total")), (pop.get("warps") if isinstance(pop, dict)
                                                 else None)
    ratio = None
    for sh in (((doc.get("overhead") or {}).get("measured") or {}).get("shards") or []):
        r = A.num((sh or {}).get("ratio"))
        if r is not None and (ratio is None or r > ratio):
            ratio = r
    out["overhead_ratio"] = ratio
    if not span:
        out["skipped"] = "the capture has no grid span (no time base or no timed warp)"
        return out
    out["span_us"] = span
    if total is None or got is None or got < total:
        out["skipped"] = (f"the capture times {got} of {total} warps, so its span is not "
                          "the kernel's: capture every warp (a lifetime capture, or a "
                          "larger --readback-bytes)")
        return out
    if not out["bytes"]:
        out["skipped"] = ("no bytes given: pass --bytes (bytes: N), the bytes the kernel "
                          "reads from and writes to DRAM in one launch")
        return out
    gbs = out["bytes"] / (span * 1e3)          # bytes per us / 1e3 = GB/s
    out["achieved_gbs"] = round(gbs, 1)
    if not roof:
        out["skipped"] = ("no roof: pass --roof-gbs (roof_gbs), or add the board's "
                          "device facts to the GPU catalog"
                          + (f" ({no_roof_why})" if no_roof_why else ""))
        return out
    pct = 100.0 * gbs / roof["gbs"]
    out["pct_of_roof"] = round(pct, 1)
    out["verdict"] = ("bandwidth-bound" if pct >= 80 else
                      "partly bandwidth-bound" if pct >= 50 else "not bandwidth-bound")
    return out


REF_LEVELS = ("L2", "DRAM")


def _load_form(text: Optional[str]) -> Optional[str]:
    """``@P0 LDG.E.128 R4, ...`` -> ``LDG.E.128``; None for anything but a global load."""
    if not isinstance(text, str):
        return None
    toks = text.strip().split()
    if toks and toks[0].startswith("@"):
        toks = toks[1:]
    if not toks:
        return None
    op = toks[0]
    return op if op.split(".")[0] in ("LDG", "LD") else None


def _reference(doc: dict, table: List[dict], top: int = 6) -> dict:
    """The timing law's L2 and DRAM release of each large measured wait's global-load
    producer (one warp, nothing queued), beside the wait's median: a median at or above the
    DRAM release means the loads queued."""
    arch = doc.get("arch")

    def load_forms(r):
        return list(dict.fromkeys(
            f for f in (_load_form(t) for t in (r.get("producer_texts")
                                                or [r.get("producer")]))
            if f))
    waits = [r for r in table if r.get("med") is not None and load_forms(r)]
    waits.sort(key=lambda r: (-(r.get("med") or 0), r["id"]))
    try:
        from . import pipemodel
        T = pipemodel.timing()
    except Exception as e:      # no sass-isa checkout: say so, never guess
        return {"skipped": f"the timing law is unavailable: {e}"}
    rows = []
    for r in waits[:top]:
        # several loads: "queued" only past the slowest lone DRAM access, "past an L2 hit"
        # from the fastest
        forms = load_forms(r)
        form = _load_form(r.get("producer")) or forms[0]
        per_form = {}
        for fm in forms:
            fr = {}
            for lv in REF_LEVELS:
                f = T.load_level(arch, fm, lv) if arch else {}
                if isinstance(f, dict) and isinstance(f.get("value"), (int, float)):
                    fr[lv] = {"cy": f["value"], "status": f.get("status")}
            if fr:
                per_form[fm] = fr
        refs = per_form.get(form) or next(iter(per_form.values()), {})
        if not refs:
            continue
        med = r["med"]
        drams = [v["DRAM"]["cy"] for v in per_form.values() if "DRAM" in v]
        l2s = [v["L2"]["cy"] for v in per_form.values() if "L2" in v]
        dram, l2 = (max(drams) if drams else None), (min(l2s) if l2s else None)
        if dram is not None and med >= dram:
            reading = "at or above one lone DRAM access: the loads queued"
        elif l2 is not None and med >= l2:
            reading = "between one L2 hit and one lone DRAM access"
        else:
            reading = "below one L2 hit: most of the latency is hidden"
        rows.append({"point": r["id"], "row": r.get("row"), "form": form,
                     "med": med, "p95": r.get("p95"), "ref": refs, "reading": reading,
                     **({"ref_by_form": per_form} if len(per_form) > 1 else {})})
    return {"arch": arch, "rows": rows,
            "rule": "one warp, nothing queued, issue to write-barrier clear "
                    "(sass-isa/timing/law.json load_level)"}
