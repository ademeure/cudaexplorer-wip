"""ktime-report's per-section views and their text: dependency edges, hang, fault,
shards, warnings and rings."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import ktime_activity as A


def _num_out(x):
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def _us(cycles, ghz) -> Optional[float]:
    return None if cycles is None or not ghz else cycles / ghz / 1000.0


# Edges and consumers listed, largest first (SQL holds every one).
EDGES_SHOWN = 8
# critical-chain segments listed: the largest shares, in time order
CHAIN_SEGMENTS_SHOWN = 12
# lens hint: a consumer whose median slack is at least this share of the median chain
SLACK_HINT_SHARE = 0.05
EDGES_RULE = ("'label >edge' produces an edge, 'label <edge' needs it; iteration k = each "
              "warp's k-th kept firing of a mark; inputs ready = the last producer tick of "
              "every needed edge in the iteration; slack = entered - inputs ready (< 0 places "
              "entry earlier on the reconstructed timeline); busy = the last mark the warp "
              "passed in between; the critical chain "
              "walks back from the iteration's latest consumer through each ready edge's last "
              "producer; help {topic: \"loop\"})")


def _common(xs: List[str]):
    if not xs:
        return None
    n: Dict[str, int] = {}
    for x in xs:
        n[x] = n.get(x, 0) + 1
    best = min(n, key=lambda x: (-n[x], x))
    return {"name": best, "n": n[best], "of": len(xs)}


def _chain_view(ch: dict, warps: dict) -> dict:
    segs = ch["segments"]
    keep = set(sorted(range(len(segs)), key=lambda j: (-(segs[j]["cycles"]), j))
               [:CHAIN_SEGMENTS_SHOWN])
    shown = []
    for j, sg in enumerate(segs):
        if j not in keep:
            continue
        cta, sm = warps.get(sg["warp"], (None, None))
        shown.append({k: v for k, v in dict(sg, seg=j, cta=cta, sm=sm).items()
                      if v is not None})
    left = [segs[j] for j in range(len(segs)) if j not in keep]
    out = {k: ch[k] for k in ("iter", "start", "end", "cycles", "first_mark", "first_warp")}
    out["segments"] = shown
    if left:
        out["more"] = {"segments": len(left), "cycles": sum(s["cycles"] for s in left)}
    return out


def _clock_alignment(doc, an):
    """Measure ordering on the reconstructed grid clock, once per edge and iteration.

    A mark may precede a real wait. Only the kernel author knows if it was downstream
    of a join. Never move timestamps or silently clip a negative interval to zero.
    """
    pairs, early, affected = set(), set(), set()
    worst = None
    for c in an["consumers"]:
        sm = an["warps"].get(c["warp"], (None, None))[1]
        if sm is None:
            continue
        for edge in an["needs"].get(c["consumer"], ()):
            key = edge, c["iter"]
            last = an["last"].get(key)
            if not last:
                continue
            other = an["warps"].get(last["last_warp"], (None, None))[1]
            if other is None or other == sm:
                continue
            pairs.add(key)
            delta = c["entered"] - last["last_t"]
            if delta >= 0:
                continue
            early.add(key)
            affected.add(c["consumer"])
            if worst is None or delta < worst["cycles"]:
                worst = dict(edge=edge, iter=c["iter"], cycles=delta,
                             consumer=c["consumer"], consumer_sm=sm, consumer_warp=c["warp"],
                             producer=last["last_mark"], producer_sm=other,
                             producer_warp=last["last_warp"])
    if not pairs:
        return None, affected
    fit = (doc.get("summary") or {}).get("clock_ghz")
    body = fit.get("body_fit") if isinstance(fit, dict) else None
    rates = [r["ghz"] for r in (body or {}).get("per_sm") or []
             if isinstance(r, dict) and isinstance(r.get("ghz"), (int, float))]
    result = dict(cross_sm_iterations=len(pairs), early_iterations=len(early), worst=worst)
    if len(rates) > 1:
        result["rate_range_ghz"] = [min(rates), max(rates)]
    return result, affected


def edges_view(doc: dict, an: Optional[dict] = None) -> Optional[dict]:
    """``## dependency edges`` (``ktime_edges``; ``an`` from ``ktime_db.edge_analysis``): per
    edge the consumers' entry after its last producer and that producer's lateness, per
    consumer its slack and what it was busy in, the median and worst critical chains, and the
    lens ``hint``. None when no timed arrival mark is tagged."""
    if an is None:
        from . import ktime_db as KD            # ktime_db imports this module
        an = KD.edge_analysis(doc)
    if an is None:
        return None
    from . import ktime_edges as E
    warps = an["warps"]

    def who(w):
        cta, sm = warps.get(w, (None, None))
        return {"warp": w, "cta": cta, "sm": sm}
    iters: Dict[str, List[dict]] = {}
    for r in an["edge_iters"]:
        iters.setdefault(r["edge"], []).append(r)
    edges = []
    for e in an["edges"]:
        its = iters.get(e["edge"], [])
        lat = [c["entered"] - an["last"][(e["edge"], c["iter"])]["last_t"]
               for c in an["consumers"]
               if e["edge"] in an["needs"].get(c["consumer"], ())
               and (e["edge"], c["iter"]) in an["last"]]
        row = {"edge": e["edge"], "producers": e["producers"], "consumers": e["consumers"],
               "iters": e["iters"], "producer_firings": e["producer_firings"],
               "consumer_firings": e["consumer_firings"]}
        if lat:
            row["latency"] = {"n": len(lat), "med": _num_out(E.median(lat)),
                              "p95": _num_out(E.p95(lat))}
        if its:
            row["lateness_med"] = _num_out(E.median([r["lateness"] for r in its]))
            w = min(its, key=lambda r: (-r["lateness"], r["iter"]))
            row["worst"] = {"iter": w["iter"], "last_mark": w["last_mark"], **who(w["last_warp"]),
                            "last_t": w["last_t"], "med_t": _num_out(w["med_t"]),
                            "lateness": _num_out(w["lateness"])}
        if e["note"]:
            row["note"] = e["note"]
        edges.append(row)
    rows: Dict[str, List[dict]] = {}
    for c in an["consumers"]:
        rows.setdefault(c["consumer"], []).append(c)
    consumers = []
    for name in sorted(rows):
        rs = rows[name]
        ready = [c for c in rs if c["slack"] is not None]
        sl = [c["slack"] for c in ready]
        row = {"consumer": name, "needs": list(an["needs"].get(name, ())), "firings": len(rs),
               "ready": len(ready)}
        if sl:
            row["slack"] = {"n": len(sl), "med": _num_out(E.median(sl)),
                            "p95": _num_out(E.p95(sl))}
            row["waited"] = sum(1 for x in sl if x < 0)
            row["ready_edge"] = _common([c["ready_edge"] for c in ready])
            row["busy"] = _common([c["busy"] for c in ready if c["slack"] > 0 and c["busy"]])
            w = min(ready, key=lambda c: (-c["slack"], c["iter"], str(c["warp"])))
            row["worst"] = {"iter": w["iter"], **who(w["warp"]),
                            "inputs_ready": w["inputs_ready"], "entered": w["entered"],
                            "slack": w["slack"], "ready_edge": w["ready_edge"],
                            "busy": w["busy"]}
        miss = sorted({e for c in rs if c["missing"] for e in c["missing"].split(",")})
        if miss:
            row["missing"] = {"edges": miss, "firings": sum(1 for c in rs if c["missing"])}
        consumers.append({k: v for k, v in row.items() if v is not None})
    edges.sort(key=lambda e: (e.get("latency") is None,
                              -(e.get("latency") or {}).get("med", 0), e["edge"]))
    consumers.sort(key=lambda c: ("missing" not in c, -(c.get("slack") or {}).get("med", 0),
                                  c["consumer"]))
    chains = [ch for _k, ch in sorted(an["chains"].items()) if ch]
    by_len = sorted(chains, key=lambda ch: (ch["cycles"], ch["iter"]))
    out = {"rule": EDGES_RULE, "ghz": A.clock_ghz(doc), "edges": edges[:EDGES_SHOWN],
           "consumers": consumers[:EDGES_SHOWN], "chains": {}, "iterations": len(chains)}
    alignment, affected = _clock_alignment(doc, an)
    if alignment is not None:
        out["clock_alignment"] = alignment
    if len(edges) > EDGES_SHOWN:
        out["edges_more"] = len(edges) - EDGES_SHOWN
    if len(consumers) > EDGES_SHOWN:
        out["consumers_more"] = len(consumers) - EDGES_SHOWN
    if by_len:
        med = by_len[(len(by_len) - 1) // 2]
        worst = max(chains, key=lambda ch: (ch["cycles"], -ch["iter"]))
        out["chains"]["median"] = _chain_view(med, warps)
        if worst["iter"] != med["iter"]:
            out["chains"]["worst"] = _chain_view(worst, warps)
        base = med["cycles"]
        best = None
        for c in consumers:
            if c["consumer"] in affected:
                continue
            m = (c.get("slack") or {}).get("med")
            if m is not None and m > 0 and base and m / base >= SLACK_HINT_SHARE \
                    and (best is None or m > best[0]):
                best = (m, c)
        if best:
            out["hint"] = _edge_hint(best[1], best[0] / base, out["ghz"])
    return out


def _t(cy, ghz, unit=True) -> str:
    """Cycles as us when the clock is known, else cycles."""
    if cy is None:
        return "-"
    if ghz:
        return f"{cy / ghz / 1000:.2f}" + (" us" if unit else "")
    return _cy(cy) + (" cy" if unit else "")


def _edge_hint(c: dict, share: float, ghz) -> str:
    b = c.get("busy")
    return (f"'{c['consumer']}' entered a median {_t(c['slack']['med'], ghz)} after its inputs "
            f"were ready ({100 * share:.0f}% of the median iteration's critical chain)"
            + (f", busy in '{b['name']}' ({b['n']} of {b['of']})" if b else "")
            + " (ktime-report: ## dependency edges)")


def render_edges(ev: dict) -> List[str]:
    """``## dependency edges`` as text (:func:`edges_view`)."""
    g = ev.get("ghz")
    unit = "us" if g else "cycles"
    L = [f"## dependency edges ({unit}, t from the grid's first entry; 'x >e' produces edge "
         "e, 'x <e' needs it; iteration k = each warp's k-th kept firing; slack = entered - "
         "inputs ready (the last producer of every needed edge), < 0 places entry earlier "
         "on the reconstructed timeline; busy = the "
         "last mark passed in between; help {topic: \"loop\"})"]

    alignment = ev.get("clock_alignment")
    if alignment and alignment["early_iterations"]:
        first = alignment["worst"]
        rates = alignment.get("rate_range_ghz")
        L.append(f"In {alignment['early_iterations']} of {alignment['cross_sm_iterations']} "
                 f"cross-SM edge iterations a consumer appears before the last producer. "
                 f"The largest lead was {_t(-first['cycles'], g, False)} on {first['edge']} "
                 f"iteration {first['iter']} (consumer SM {first['consumer_sm']}, "
                 f"producer SM {first['producer_sm']}). "
                 + (f"SM rates span {rates[0]:.5g} to {rates[1]:.5g} GHz. " if rates else "")
                 + "A mark before a wait can lead. For a mark after a join, check firing "
                 "alignment and clock drift before trusting cross-SM delays or chains. "
                 "Compare intervals on the same warp.")

    def blk(x):
        return (f"CTA {x.get('cta')} (warp {x.get('warp')}"
                + (f", SM {x['sm']}" if x.get("sm") is not None else "") + ")")
    for e in ev["edges"]:
        prods = ", ".join(f"'{p}'" for p in e["producers"]) or "none"
        cons = ", ".join(f"'{c}'" for c in e["consumers"]) or "none"
        line = (f"edge {e['edge']}: {e['iters']} iteration{'' if e['iters'] == 1 else 's'}; "
                f"producers {prods} ({e['producer_firings']} firings); consumers {cons}")
        if e.get("latency"):
            la = e["latency"]
            line += (f"; consumer entered - last producer: med {_t(la['med'], g, False)} p95 "
                     f"{_t(la['p95'], g, False)} (n {la['n']})")
        w = e.get("worst")
        if w:
            line += (f"; last producer late by med {_t(e['lateness_med'], g, False)} against "
                     f"the median producer; worst iteration {w['iter']}: '{w['last_mark']}' on "
                     f"{blk(w)} at {_t(w['last_t'], g, False)}, {_t(w['lateness'], g, False)} "
                     f"after the median {_t(w['med_t'], g, False)}")
        if e.get("note"):
            line += f" [{e['note']}]"
        L.append(line)
    if ev.get("edges_more"):
        L.append(f"{ev['edges_more']} more edge(s): ktime-sql DOC \"SELECT * FROM edges\"")
    for c in ev["consumers"]:
        line = (f"consumer '{c['consumer']}': {c['firings']} firing"
                f"{'' if c['firings'] == 1 else 's'}, inputs ready in {c['ready']}")
        if c.get("slack"):
            s = c["slack"]
            line += (f"; slack med {_t(s['med'], g, False)} p95 {_t(s['p95'], g, False)}"
                     f"; negative slack in {c['waited']}")
            re_ = c.get("ready_edge")
            if re_:
                line += f"; last ready edge {re_['name']} ({re_['n']} of {re_['of']})"
            b = c.get("busy")
            if b:
                line += f"; busy in '{b['name']}' ({b['n']} of {b['of']} late entries)"
            w = c.get("worst")
            if w:
                line += (f"; largest slack: {blk(w)} iteration {w['iter']}: ready "
                         f"{_t(w['inputs_ready'], g, False)}, entered {_t(w['entered'], g, False)}"
                         + (f", busy in '{w['busy']}'" if w.get("busy") else ""))
        if c.get("missing"):
            m = c["missing"]
            line += (f"; inputs never ready in {m['firings']}: no producer firing of "
                     + ", ".join(m["edges"]))
        L.append(line)
    if ev.get("consumers_more"):
        L.append(f"{ev['consumers_more']} more consumer(s): ktime-sql DOC \"SELECT consumer, "
                 "median(slack) FROM consumer_slack GROUP BY consumer\"")
    for tag, ch in ev["chains"].items():
        what = (f"the median of {ev['iterations']}" if tag == "median" else "the worst")
        if tag == "median" and "worst" not in ev["chains"]:
            what = ("the only one" if ev["iterations"] == 1
                    else f"the median and the worst of {ev['iterations']}")
        L.append(f"critical chain, iteration {ch['iter']} ({what}): {_t(ch['cycles'], g)} from "
                 f"'{ch['first_mark']}' (warp {ch['first_warp']}) at {_t(ch['start'], g, False)} "
                 f"to {_t(ch['end'], g, False)}")
        for sg in ch["segments"]:
            share = f"{100 * sg['share']:5.1f}%" if sg.get("share") is not None else "    -"
            span = f"{_t(sg['t0'], g, False)}-{_t(sg['t1'], g, False)}"
            if sg["kind"] == "head":
                what = f"the iteration's first tagged tick -> '{sg['to']}'"
            elif sg["kind"] == "stage":
                what = f"'{sg['from']}' -> '{sg['to']}'"
            else:
                what = (f"'{sg['to']}' entered after '{sg['from']}' made {sg['edge']} ready"
                        + (f"; busy in '{sg['busy']}'" if sg.get("busy") else ""))
            L.append(f"  {share} {_t(sg['cycles'], g, False):>7} {sg['kind']:<5} {span:<13} "
                     f"{blk(sg)}: {what}")
        if ch.get("more"):
            L.append(f"  ({ch['more']['segments']} more segment(s), "
                     f"{_t(ch['more']['cycles'], g)} in all: ktime-sql DOC \"SELECT * FROM "
                     f"critical_chain WHERE iter = {ch['iter']}\")")
    return L



def hang_view(doc: dict) -> Optional[dict]:
    """A hang capture's verdict and warp groups (``doc.hang``), else None."""
    h = doc.get("hang")
    if not isinstance(h, dict):
        return None
    keep = ("verdict", "outcome", "timeout_s", "states", "live_reads", "uncounted_exits",
            "watchdog", "limit", "reread", "salvage_errors")
    out = {k: h[k] for k in keep if h.get(k) not in (None, [], {})}
    out["groups"] = [{k: v for k, v in g.items() if v is not None}
                     for g in h.get("groups") or [] if isinstance(g, dict)]
    return out


def fault_view(doc: dict) -> Optional[dict]:
    """A faulted or hung probe capture's ``fault`` section without the per-warp event lists,
    else None."""
    f = doc.get("fault")
    if not isinstance(f, dict):
        return None
    keep = ("headline", "trigger", "run", "error", "name", "code", "recorded_warps",
            "no_record", "in_flight", "exited", "last_positions", "base_ok", "note",
            "where", "damaged_slices", "timer_warning")
    out = {k: f[k] for k in keep if f.get(k) not in (None, [], {})}
    out["marks"] = [{k: v for k, v in m.items() if k != "no_record_warps" or v}
                    for m in f.get("marks") or [] if isinstance(m, dict)]
    return out


def render_fault(f: dict) -> List[str]:
    code = (f"CUDA {f['code']}" if f.get("code") else "") + (
        f" {f['name']}" if f.get("name") else "")
    what = "HUNG" if f.get("trigger") == "watchdog" else "FAULTED"
    L = [f"## {what}: {f.get('headline') or 'where each warp was when the kernel faulted'}"
         + (f" ({code.strip()}, {f.get('run')})" if code.strip() else f" ({f.get('run')})")]
    if f.get("recorded_warps") is not None:
        L.append(f"{f['recorded_warps']} recorded warps: {f.get('in_flight', 0)} in flight, "
                 f"{f.get('exited', 0)} exited, {f.get('no_record', 0)} with no record "
                 f"(did not start, or their stores were lost)")
    if f.get("where"):
        L.append(f"where: {f['where']}")
    for g in f.get("last_positions") or []:
        at = g.get("event") + (f" (line {g['line']})" if g.get("line") else "")
        verb = "exited" if g.get("state") == "exited" else (
            "last recorded at" if g.get("state") == "capped" else "last at")
        n = g.get("warps")
        L.append(f"{n} warp{'' if n == 1 else 's'} {verb}"
                 + ("" if g.get("state") == "exited" else f" {at}"))
    for m in f.get("marks") or []:
        if m.get("no_record"):
            who = ", ".join(f"cta {w['cta']} warp {w['warp']}"
                            for w in (m.get("no_record_warps") or [])[:8])
            more = m["no_record"] - min(8, len(m.get("no_record_warps") or []))
            L.append(f"mark {m['name']}" + (f" (line {m['line']})" if m.get("line") else "")
                     + f": no record for {m['no_record']} warp(s)"
                     + (f": {who}" + (f", +{more} more" if more > 0 else "") if who else ""))
    if f.get("damaged_slices"):
        L.append(f"{f['damaged_slices']['count']} damaged slice(s) left out: "
                 + "; ".join(f["damaged_slices"].get("first") or []))
    if f.get("timer_warning"):
        L.append(f["timer_warning"])
    if f.get("note"):
        L.append(f"({f['note']})")
    return L


def render_hang(h: dict) -> List[str]:
    st = h.get("states") if isinstance(h.get("states"), dict) else {}
    states = ", ".join(f"{k} {v}" for k, v in st.items())
    how = []
    if h.get("outcome"):
        how.append(f"outcome {h['outcome']}")
    if h.get("timeout_s") is not None and h.get("outcome") == "hang":
        how.append(f"the watchdog stopped it after {h['timeout_s']} s")
    L = [f"## hang: {str(h.get('verdict') or '?').upper()}"
         + (f" ({', '.join(how)})" if how else "") + (f"; warps: {states}" if states else "")]
    if h.get("limit"):
        L.append(str(h["limit"]))         # a shared machine's person limit stopped it (capture.py)
    for g in h.get("groups") or []:
        # the engine's verbs (ktime/hang.py): "at or after" when a wait has no post stamp
        state = g.get("state")
        if h.get("outcome") == "fault":
            # read once after the fault: where each warp was, never "stuck"
            verb = ("at or after" if g.get("past_unknown")
                    else "in" if g.get("in_wait") else "last at")
        elif g.get("past_unknown"):
            verb = ("spinning at or after" if state == "progressing" else "stuck at or after")
        else:
            verb = ("stuck in" if g.get("in_wait") and state == "stuck"
                    else "spinning at" if state == "progressing" else "last at")
        where = (f"{g.get('kind') or 'point'} at {g['pc']}"
                 + (f" ({g['text']})" if g.get("text") else "") if g.get("pc")
                 else "before any stamp")
        if g.get("outside_sections"):
            # with sections there is no stamp past the entry: name where the record leaves them
            verb = "spinning" if state == "progressing" else "stuck"
            where = str(g.get("where") or "outside every profiled section")
        left, launched = g.get("lanes_left"), g.get("lanes_launched")
        lanes = ""
        if launched is not None:
            exits = ", ".join(str(x) for x in g.get("left_exits") or []) or "an EXIT"
            lanes = (f", {left} of their {launched} lanes left through {exits}" if left
                     else f", none of their {launched} lanes left")
        n = g.get("warps")
        L.append(f"{n} warp{'' if n == 1 else 's'} {verb} {where}{lanes}")
    tail = []
    if h.get("live_reads") is not None:
        tail.append(f"live reads {h['live_reads']}")
    unc = [u.get("pc") if isinstance(u, dict) else u for u in h.get("uncounted_exits") or []]
    if unc:
        tail.append(f"exits not counted: {', '.join(str(x) for x in unc)}")
    if tail:
        L.append("; ".join(tail))
    if h.get("reread"):
        L.append(f"re-read under today's rules: {h['reread']}")
    return L


def shards_view(doc: dict) -> Optional[dict]:
    """One row per measurement launch (points, alignment residual, anchor drift, overhead), and
    the capture's anchor-drift verdict."""
    ov = doc.get("overhead") if isinstance(doc.get("overhead"), dict) else {}
    meas = {A.num(x.get("shard")): x for x in
            ((ov.get("measured") or {}).get("shards") or []) if isinstance(x, dict)}
    rows = []
    for sh in doc.get("shards") or []:
        if not isinstance(sh, dict) or A.num(sh.get("id")) is None:
            continue
        dr = sh.get("anchor_drift") if isinstance(sh.get("anchor_drift"), dict) else {}
        m = meas.get(A.num(sh.get("id"))) or {}
        rows.append({"id": sh["id"],
                     "points": len(sh["points"]) if isinstance(sh.get("points"), list) else None,
                     "residual": A.num(sh.get("residual_cycles")),
                     "drift": A.num(dr.get("max_cycles")), "tolerance": A.num(dr.get("tolerance")),
                     "ok": dr.get("ok") if isinstance(dr.get("ok"), bool) else None,
                     "ratio": A.num(m.get("ratio")), "warps": A.num(m.get("warps"))})
    if not rows:
        return None
    ad = doc.get("anchor_drift") if isinstance(doc.get("anchor_drift"), dict) else None
    return {"shards": rows, "anchor_drift": ad}


def render_shards(sv: dict) -> List[str]:
    L = ["## shards (the launches that measured the points: anchor drift = the anchors' "
         "shift against shard 0, residual = the alignment error into shard 0's frame)"]
    for r in sv["shards"]:
        parts = [f"{r['points']} points" if r.get("points") is not None else None]
        if r.get("drift") is not None:
            parts.append(f"anchor drift {_cy(r['drift'])} cy"
                         + (f" (tolerance {_cy(r['tolerance'])}"
                            + (", ok" if r.get("ok") else ", OVER" if r.get("ok") is False
                               else "") + ")" if r.get("tolerance") is not None else ""))
        if r.get("residual") is not None:
            parts.append(f"residual {_cy(r['residual'])} cy")
        if r.get("ratio") is not None:
            parts.append(f"overhead x{r['ratio']}"
                         + (f" over {r['warps']} warp{'' if r['warps'] == 1 else 's'}"
                            if r.get("warps") is not None else ""))
        L.append(f"shard {r['id']}: " + "; ".join(p for p in parts if p))
    return L


def warnings_view(doc: dict) -> List[dict]:
    """The engine's coded warnings grouped by code in order of first appearance, rows and points
    de-duplicated."""
    groups: Dict[Any, dict] = {}
    for w in doc.get("warnings_coded") or []:
        if not isinstance(w, dict):
            continue
        code = w.get("code") if isinstance(w.get("code"), str) and w.get("code") else "other"
        if not (w.get("text") or w.get("title")):
            continue
        g = groups.get(code)
        if g is None:
            g = groups[code] = {"code": code, "severity": w.get("severity"),
                                        "title": w.get("title"), "action": w.get("action"),
                                        # an unclassified note has no title: keep its text
                                        "text": w.get("text") if code == "other" else None,
                                        "n": 0, "rows": [], "points": []}
        g["n"] += 1
        for key, src in (("rows", w.get("rows")), ("points", w.get("points") or w.get("pids"))):
            for x in src if isinstance(src, list) else []:
                if isinstance(x, (int, str)) and x not in g[key]:
                    g[key].append(x)
    return [{k: v for k, v in g.items() if v not in (None, [])} for g in groups.values()]


def _cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n - 1] + "\u2026"


def render_warnings(groups: List[dict]) -> List[str]:
    L = ["## warnings (the engine's codes; the lens notes carry each text)"]
    for g in groups:
        L.append(f"{g.get('code')} x{g['n']} ({g.get('severity') or '?'}): {g.get('title') or ''}"
                 + (f" (first: {_cut(str(g['text']), 300)})" if g.get("text") else "")
                 + (f"; rows {', '.join(str(r) for r in g['rows'][:12])}"
                    + (f" +{len(g['rows']) - 12} more" if len(g["rows"]) > 12 else "")
                    if g.get("rows") else "")
                 + (f"; points {g['points'][:12]}" if g.get("points") else "")
                 + (f". {g['action']}" if g.get("action") and not g.get("text") else ""))
    return L



# iterations a ring's text line shows (the first and last half of them)
RING_ITERS_SHOWN = 12


def _p95(v: list):
    """The engine's p95 (``ktime/report.py _stats``) of sorted values."""
    return v[min(len(v) - 1, (len(v) * 19) // 20)]


def _istats(v: list) -> dict:
    """Median and p95 over the numbers; a None is a firing kept with no number (a saturated
    packed wait, D14.6), counted as ``saturated``."""
    nums = sorted(x for x in v if x is not None)
    out = {"n": len(nums), "med": _num_out(A.median(nums)) if nums else None,
           "p95": _num_out(_p95(nums)) if nums else None}
    if len(nums) < len(v):
        out["saturated"] = len(v) - len(nums)
    return out


def ring_view(doc: dict) -> List[dict]:
    """Every ring point (``loops: immediate`` or ``ring``) by iteration over every kept firing:
    median and p95 over the warps per iteration, and the first iteration against the pooled
    steady state. An iteration is the firing's own number where known, else its position
    among the kept firings, newest last. A wrapped ring has no first iteration."""
    s = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    per = {r.get("id"): r for r in s.get("per_point") or [] if isinstance(r, dict)}
    warps = A.warps_of(doc)
    out = []
    specs = A.compile_points(doc)
    smem_tags = {A.num((sp.pt.get("smem_ring") or {}).get("tag")) for sp in specs if sp.sr}
    for sp in specs:
        if not (sp.rg or sp.sr):
            continue
        pt, own = sp.pt, per.get(sp.pid) or {}
        pair = sp.rg["per"] == 2 if sp.rg else sp.pl[0] is not None
        # Per warp, (firing number or None, value) of every kept firing, oldest first. A smem
        # sample's seq counts batches of every tag (ktimeline.js D14), so it numbers this
        # point's firings only when the ring holds one tag. Unless every warp numbers its
        # firings, they are positions, newest last, tail-aligned across warps.
        per_warp = []
        for w in warps:
            entries = A.ring_entries(w, pt)
            if sp.rg:
                cnt = int(A.num(A._item(w.get("clocks"), sp.rg["count"])) or 0)
                first = cnt - len(entries)
            else:
                samples = A.smem_samples(w, pt)
                rec = w.get("ring") if isinstance(w.get("ring"), dict) else {}
                every = [x for x in (rec.get("samples") or []) if isinstance(x, dict)]
                bad = any(A._truthy(x.get("error")) for x in every)
                # one tag in the capture: a wrap may have dropped another tag's batches
                one_tag = not bad and len(smem_tags) == 1
                whole = not bad and not A._truthy(rec.get("wrapped"))
            got = []
            for e in entries:
                m = A.mark_of(w, pt, e["pl"], e)
                if not m.get("fired"):
                    continue
                wt = m.get("w")
                if pair:
                    if (wt is None and sp.sr
                            and A._truthy(samples[e["t"]].get("wait_saturated"))):
                        v = None    # fired and kept; its wait passed the packed field (D14.6)
                    elif wt is None or wt["wrapped"]:
                        continue
                    else:
                        v = wt["wait"]
                else:
                    v = m["c1"]
                if sp.rg:
                    it = first + e["t"]
                else:
                    seq = A.num(samples[e["t"]].get("seq"))
                    it = (int(seq) if one_tag and seq is not None and float(seq).is_integer()
                          else e["t"] if whole else None)
                got.append((it, e["t"] - len(entries), v))
            per_warp.append(got)
        numbered = all(it is not None for got in per_warp for it, _k, _v in got)
        by_it: Dict[Any, list] = {}
        for got in per_warp:
            for it, back, v in got:
                by_it.setdefault(it if numbered else back, []).append(v)
        wrapped = bool(own.get("ring_wrapped")) or any(
            isinstance(w.get("ring"), dict) and w["ring"].get("wrapped") for w in warps
            if sp.sr)
        iters = [{"it": it, **_istats(v)} for it, v in sorted(by_it.items())]
        fir = own.get("firings") if isinstance(own.get("firings"), dict) else {}
        row = {"id": sp.pid, "row": pt.get("row"), "kind": pt.get("kind"), "text": pt.get("text"),
               "ring": "smem" if sp.sr else "register", "value": "wait" if pair else "stamp",
               "entries": own.get("ring_entries"),
               "firings": next((fir[k] for k in ("med", "total")
                                if fir.get(k) is not None), None),
               "kept": max((len(g) for g in per_warp), default=0),
               "wrapped": wrapped, "numbered": numbered, "iterations": iters,
               "engine": own.get("iterations_last_ring"), "first": None, "steady": None}
        if pair and iters:
            if numbered and iters[0]["it"] == 0:
                row["first"] = iters[0]
                rest = [v for it, vs in by_it.items() if it != 0 for v in vs]
            else:
                rest = [v for vs in by_it.values() for v in vs]
            if any(v is not None for v in rest):
                row["steady"] = _istats(rest)
            if (row["first"] and row["first"]["med"] is not None and row["steady"]
                    and row["steady"]["med"]):
                row["first_over_steady"] = round(row["first"]["med"] / row["steady"]["med"], 2)
        out.append(row)
    return out


def render_rings(rings: List[dict]) -> List[str]:
    L = ["## loop rings (every firing the ring kept; per firing med/p95 over the warps, "
         "cycles; firing k = the point's k-th firing in the warp, the loop trip when it fires "
         "every trip)"]
    for r in rings:
        slots = ("?" if r.get("entries") is None else _cy(r["entries"]))
        fired = (f"{_cy(r['firings'])} firings" if r.get("firings") is not None
                 else "firings: total unknown")
        L.append(f"point {r['id']} row {r.get('row')} {r.get('kind')}: {r.get('text') or ''} "
                 f"({r['ring']} ring of {slots} slots, {r['kept']} kept per warp at most, "
                 f"{fired}"
                 f"{'; wrapped: it kept only the last firings' if r['wrapped'] else ''};"
                 f" {'waits' if r['value'] == 'wait' else 'arrival stamps from the entry'})")
        if not r["iterations"]:
            L.append("  it never fired")
            continue
        its = r["iterations"]
        shown = its if len(its) <= RING_ITERS_SHOWN else (
            its[:RING_ITERS_SHOWN // 2] + [None] + its[-RING_ITERS_SHOWN // 2:])
        L.append(("  by firing: " if r["numbered"] else
                  "  by kept firing (-1 = the newest; the firing numbers are not known): ")
                 + "  ".join(
            "..." if it is None else f"{it['it']}: {_cy(it['med'])}/{_cy(it['p95'])}"
            + (f" ({it['saturated']} saturated)" if it.get("saturated") else "")
            for it in shown))
        if r["value"] != "wait":
            continue
        st = r.get("steady")
        if r.get("first") and st:
            f = r["first"]
            L.append(f"  first {_cy(f['med'])} cy vs steady {_cy(st['med'])} cy (firings "
                     f"1+, p95 {_cy(st['p95'])}, n {st['n']})"
                     + (f": x{r['first_over_steady']}" if r.get("first_over_steady") else ""))
        elif st:
            L.append(f"  no first iteration ({'the ring wrapped' if r['wrapped'] else 'not kept'})"
                     f"; over every kept firing: med {_cy(st['med'])} p95 {_cy(st['p95'])} "
                     f"(n {st['n']})")
    return L


def _cy(x) -> str:
    if A.num(x) is None:            # None, or a value that is not a number
        return "-"
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"
