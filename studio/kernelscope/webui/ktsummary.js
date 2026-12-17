"use strict";
// The Warp timeline model's summary half: coverage, rankings, warnings, the
// headline card, plain-text copies and the Perfetto export.
// ==== KTMODEL-BEGIN =======================================================
Object.assign(KtModel, (function () {
  const { BRACKET_KIND, LAT_CLASSES, MARK_KIND, TIME_BASE_TEXT, WAIT_KINDS, blockName,
    classLabel, classOf, classOk, crossDelta, domains, exitBlockCost, firedAt,
    fmtCy, fmtPct, hasTimeBase, isBlock, isMark, isSpan, iterShows, logFirings, logNamed,
    logOf, logUnread, loopOf, loopText, markOf, median, memoOn, num, perPointRow,
    pointClass, pointClasses, pointLabel, pointMarks, pointsOf, ringEntries, ringOf, ringSlots,
    ringValue, rowRef, shapeText, shardResidual, shiftOf, slotOf, slotPlan, smemRingOf, smemSamples,
    timeBaseOf, timeOrigins, waitOf, waitScope, warpMarks, warpsOf } = KtModel;

  // A point that never fired anywhere is a planning miss, not a fast kernel: it is named.
  function coverage(K) {
    const points = pointsOf(K), plan = slotPlan(points), warps = warpsOf(K);
    let fired = 0, total = 0;
    const dead = [];
    const firedPids = new Set();
    points.forEach((pt) => {
      const pl = plan.get(pt.id);
      let n = 0;
      warps.forEach((w) => {
        total++;
        if (smemRingOf(pt) ? smemSamples(w, pt).length > 0
            : logOf(pt) ? logFirings(w, pt).length > 0
            : pl && firedAt(w, pl.post, pt)
              && (pl.pre == null || firedAt(w, pl.pre, pt))) { fired++; n++; }
      });
      if (n) firedPids.add(pt.id);
    });
    // A logged point with no kept firing may still have fired: not "never fired".
    const unread = warps.length ? logUnread(K, firedPids) : [];
    const unreadSet = new Set(unread);
    points.forEach((pt) => {
      if (!firedPids.has(pt.id) && warps.length && !unreadSet.has(pt.id)) dead.push(pt.id);
    });
    // One pass over the warps, not one per point: thousands of each are common.
    const unreadWhy = {};
    if (unread.length) {
      const byId = new Map(points.map((p) => [p.id, p]));
      let anyFull = false;
      const namedNF = new Set(), anonNF = [];
      warps.forEach((w) => {
        const lg = w && w.log;
        if (!lg || typeof lg !== "object") return;
        if (lg.full) { anyFull = true; return; }
        const nm = logNamed(w);
        nm.forEach((v, k) => { if (v && k != null) namedNF.add(k); });
        if (nm.get(null)) anonNF.push(nm);
      });
      unread.forEach((pid) => {
        const pt = byId.get(pid), id = num(pid), kinds = [];
        const rec = logOf(pt);
        if (anyFull && rec) kinds.push(rec.overflow === "ring" ? "ring"
          : rec.overflow === "cap" && num(rec.K) != null ? "cap" : "overflow");
        if (namedNF.has(id)) kinds.push("named");
        if (anonNF.some((nm) => !nm.get(id))) kinds.push("anon");
        unreadWhy[pid] = kinds;
      });
    }
    const shipped = (K && num(K.warps_total)) || warps.length;
    const shippedPoints = (K && Array.isArray(K.points)) ? K.points.length : 0;
    return { fired, total, points: points.length, warps: warps.length,
             warps_total: shipped, points_total: Math.max(shippedPoints, points.length), dead,
             unread, unreadWhy, pct: total ? fired / total : 0 };
  }

  function unreadText(cov) {
    const ids = (cov && cov.unread) || [];
    if (!ids.length) return "";
    const SHORT = { ring: "a warp's direct log overflowed", overflow: "a warp's direct log overflowed",
                    cap: "a warp's direct log filled up and dropped entries",
                    named: "the decoder could not pair an entry of it",
                    anon: "a warp's direct log holds an entry the decoder could not give a point" };
    const groups = new Map();
    ids.forEach((pid) => {
      const why = [...new Set(((cov.unreadWhy || {})[pid] || []).map((k) => SHORT[k]))]
        .filter(Boolean).join("; ");
      if (!groups.has(why)) groups.set(why, []);
      groups.get(why).push(pid);
    });
    return "no firing kept, it may have fired: " + [...groups].map(([why, pids]) =>
      (pids.length > 1 ? "points " : "point ") + pids.slice(0, 8).join(", ")
      + (pids.length > 8 ? " and " + (pids.length - 8) + " more" : "")
      + (why ? " (" + why + ")" : "")).join("; ");
  }

  // Wait coverage counts points that could measure a wait, not captures: a wait
  // demoted to one stamp must not read as covered.
  function waitCoverage(K, rows) {
    const per = rows || perPoint(K);
    let planned = 0, measured = 0;
    const missing = [];
    per.forEach((r) => {
      if (WAIT_KINDS.indexOf(r.pt.kind) < 0) return;
      planned++;
      if (r.median != null && r.n > 0) { measured++; return; }
      missing.push({ pid: r.pid, label: pointLabel(r.pt),
                     pc: r.pt.pc || null, note: r.pt.note || null });
    });
    return { planned, measured, missing };
  }

  // Marks and brackets: the report's own numbers for each one the request named (D2.4).
  const stats5 = (s) => (s && typeof s === "object" && num(s.med) != null
    ? { n: num(s.n), med: num(s.med), p5: num(s.p5), p95: num(s.p95),
        min: num(s.min), max: num(s.max), mean: num(s.mean) } : null);
  // One entry per requested mark or bracket, request order. No statistic means not timed.
  function summaryMarks(K) {
    const rows = K && K.summary && Array.isArray(K.summary.marks) ? K.summary.marks : [];
    const s = (v) => (v == null ? null : String(v));
    return rows.filter((r) => r && typeof r === "object" && r.name != null).map((r) => {
      const arrival = stats5(r.arrival), cycles = stats5(r.cycles);
      const bracket = r.kind === BRACKET_KIND;
      return { name: String(r.name), kind: bracket ? BRACKET_KIND : MARK_KIND,
               source: s(r.source), id: s(r.id), status: s(r.status), note: s(r.note),
               origin: r.origin && typeof r.origin === "object" && r.origin.file != null
                 ? { file: String(r.origin.file), line: num(r.origin.line) } : null,
               point: num(r.point), timed: r.timed !== false && !!(bracket ? cycles : arrival),
               why: s(r.why), pc: s(r.pc), row: num(r.row), host: s(r.host),
               stamp: s(r.stamp), first_pc: s(r.first_pc), last_pc: s(r.last_pc),
               first_row: num(r.first_row), last_row: num(r.last_row), rows: num(r.rows),
               fired: num(r.fired), warps: num(r.warps), shard: num(r.shard),
               scope: s(r.scope), arrival, cycles };
    });
  }
  function markIntervals(K) {
    const rows = K && K.summary && Array.isArray(K.summary.mark_intervals)
      ? K.summary.mark_intervals : [];
    return rows.filter((r) => r && r.from != null && r.to != null).map((r) => {
      const cycles = stats5(r.cycles);
      return { from: String(r.from), to: String(r.to), cycles,
               n: num(r.n) != null ? num(r.n) : cycles ? cycles.n : null,
               same_launch: r.same_launch !== false };
    });
  }
  function marksOf(K) {
    const recs = new Map(summaryMarks(K).filter((r) => r.kind === MARK_KIND)
      .map((r) => [r.name, r]));
    const out = [];
    pointsOf(K).forEach((pt) => pointMarks(pt).forEach((name) => out.push({
      name, pid: pt.id, host: !isMark(pt), pt, rec: recs.get(name) || null })));
    return out;
  }
  // Null when the capture named no mark.
  function marksCard(K) {
    const recs = summaryMarks(K);
    if (!recs.length) return null;
    const intervals = markIntervals(K);
    const held = new Set();
    intervals.forEach((iv) => { held.add(iv.from); held.add(iv.to); });
    return { intervals,
             lone: recs.filter((r) => r.kind === MARK_KIND && r.timed && !held.has(r.name)),
             brackets: recs.filter((r) => r.kind === BRACKET_KIND && r.timed),
             untimed: recs.filter((r) => !r.timed),
             marks: recs.filter((r) => r.kind === MARK_KIND).length,
             bracketsN: recs.filter((r) => r.kind === BRACKET_KIND).length };
  }
  // The first-to-last mark span per warp, over the warps that fired both (the report
  // ships only consecutive intervals). One walk of the warps per capture.
  const MARKSPAN = typeof WeakMap === "function" ? new WeakMap() : null;
  function markSpan(K, d) {
    if (!d && MARKSPAN && K && typeof K === "object") {
      if (!MARKSPAN.has(K)) MARKSPAN.set(K, markSpanOf(K, null));
      return MARKSPAN.get(K);
    }
    return markSpanOf(K, d);
  }
  function markSpanOf(K, d) {
    const dom = d || domains(K);
    const shardOf = (r) => (r.shard != null ? r.shard
      : (pointsOf(K).find((p) => p.id === r.point) || {}).shard);
    const timed = summaryMarks(K).filter((r) => r.kind === MARK_KIND && r.timed);
    if (timed.length < 2) return null;
    // Order in one frame: each mark's own launch when every timed mark is in one,
    // else shard 0's aligned frame. Own-launch arrivals of two launches are two
    // frames: B at 90 cy in shard 1 can be after A at 100 cy in shard 0.
    const oneLaunch = new Set(timed.map((r) => num(shardOf(r)) || 0)).size <= 1;
    const aligned = (name) => {
      const v = [];
      dom.groups.forEach((g) => g.rows.forEach((r) => {
        const t = (r.ticks || []).find((x) => x.name === name && x.fired);
        if (t && num(r.lo) != null) v.push(t.c0 - r.lo);
      }));
      return v.length ? median(v.sort((p, q) => p - q)) : null;
    };
    const at = new Map(timed.map((r) => [r.name, oneLaunch ? num(r.arrival && r.arrival.med)
                                                             : aligned(r.name)]));
    const order = timed.filter((r) => at.get(r.name) != null)
      .sort((a, b) => at.get(a.name) - at.get(b.name) || (a.name < b.name ? -1 : 1));
    if (order.length < 2) return null;
    let ra = order[0], rb = order[order.length - 1];
    let vals = [];
    dom.groups.forEach((g) => g.rows.forEach((r) => {
      const a = (r.ticks || []).find((t) => t.name === ra.name && t.fired);
      const b = (r.ticks || []).find((t) => t.name === rb.name && t.fired);
      if (a && b) vals.push(b.c0 - a.c0);
    }));
    if (!vals.length) return null;
    // A median of differences can disagree with the order of the medians.
    if (median(vals.slice().sort((p, q) => p - q)) < 0) {
      [ra, rb] = [rb, ra];
      vals = vals.map((v) => -v);
    }
    const a = vals.slice().sort((p, q) => p - q);
    // D6: shards sit in shard 0's frame, so the per-warp difference is aligned; a
    // pair from two launches carries the merge's residual.
    const dl = crossDelta(K, { shard: shardOf(ra) }, { shard: shardOf(rb) }, median(a));
    return { from: ra.name, to: rb.name, n: a.length, med: median(a), min: a[0],
             max: a[a.length - 1], same_launch: !dl.cross, residual: dl.residual,
             reliable: dl.reliable, delta: dl };
  }
  function markLabel(name, kind) {
    return (kind === BRACKET_KIND ? "┏ " : "⚑ ") + String(name);
  }
  function markWhere(rec) {
    if (!rec) return "";
    const src = rec.source === "cuda" ? "CUDA" : rec.source === "block" ? "block"
      : rec.source === "sass" ? "SASS" : null;
    const at = rec.origin ? rec.origin.file + (rec.origin.line != null ? ":" + rec.origin.line : "") : null;
    if (rec.kind === BRACKET_KIND)
      return [src && src !== "SASS" ? src + " bracket" : null,
              rec.first_pc && rec.last_pc
                ? "SASS " + sassRef(rec.first_row, rec.first_pc) + "–" + sassRef(rec.last_row, rec.last_pc) : null,
              rec.rows != null ? rec.rows + " row" + (rec.rows === 1 ? "" : "s") : null, at]
        .filter(Boolean).join(" · ");
    return [(src || "") + (src ? " mark" : "mark"), at, sassRef(rec.row, rec.pc)].filter(Boolean).join(" · ");
  }

  // Per colour the canvas paints, the capture classes (D2.2) of the waits drawn
  // in it and how many: one vocabulary with the capture's "time" menu.
  function legendClasses(K) {
    const by = new Map(LAT_CLASSES.map((c) =>
      [c, { cls: c, label: classLabel(c), classes: [], waits: 0 }]));
    pointsOf(K).forEach((pt) => {
      if (WAIT_KINDS.indexOf(pt.kind) < 0) return;
      const e = by.get(classOk(pointClass(pt)));
      e.waits++;
      pointClasses(pt).forEach((x) => { if (e.classes.indexOf(x) < 0) e.classes.push(x); });
    });
    return [...by.values()];
  }

  // Blocks, brackets and marks in the order a warp reaches them (median first
  // stamp after entry). Shift+N/P step through this list; N/P through waits only.
  function namedOrder(K, d) {
    d = d || domains(K);
    const at = new Map();
    const add = (key, pid, mark, v) => {
      if (!at.has(key)) at.set(key, { pid, mark, xs: [] });
      at.get(key).xs.push(v);
    };
    d.groups.forEach((g) => g.rows.forEach((r) => {
      if (r.lo == null) return;
      r.marks.forEach((mk) => {
        if (!mk.fired || (mk.it && mk.it !== "last") || !isSpan(mk.pt)) return;
        add("p" + mk.pid, mk.pid, null, mk.c0 - r.lo);
      });
      (r.ticks || []).forEach((t) => {
        if (t.fired) add("m" + t.name, t.pid, t.name, t.c0 - r.lo);
      });
    }));
    return [...at.values()].map((e) => ({ pid: e.pid, mark: e.mark, med: median(e.xs) }))
      .sort((a, b) => a.med - b.med || a.pid - b.pid
        || (a.mark == null ? 0 : 1) - (b.mark == null ? 0 : 1))
      .map((e) => ({ pid: e.pid, mark: e.mark }));
  }

  // The band whose centre is nearest, within its reach; ties go to the narrower band.
  // Hit rects in paint order let a later rect cover an earlier band.
  function nearestBand(bands, px) {
    let best = null, bestD = null, bestW = null;
    (bands || []).forEach((b) => {
      if (b == null || num(b.x0) == null || num(b.x1) == null) return;
      const x0 = Math.min(b.x0, b.x1), x1 = Math.max(b.x0, b.x1);
      const c = (x0 + x1) / 2, w = x1 - x0;
      const reach = Math.max(w / 2, HIT_MIN / 2);
      const d = Math.abs(px - c);
      if (d > reach) return;
      if (bestD == null || d < bestD - 0.001
          || (Math.abs(d - bestD) <= 0.001 && w < bestW)) {
        best = b; bestD = d; bestW = w;
      }
    });
    return best;
  }
  const HIT_MIN = 10;
  // A span's true cycles before the window clamps them: zoomed in, nested spans tie on width.
  function spanLength(b) {
    return num(b.c0) != null && num(b.c1) != null ? Math.abs(b.c1 - b.c0)
      : Math.abs(b.x1 - b.x0);
  }
  // The innermost span under the pointer (shortest by true cycles), or null; with `py`, a
  // frame: the pointer inside its box.
  function innermost(bands, px, py) {
    let best = null;
    (bands || []).forEach((b) => {
      const box = py == null ? [b?.x0, b?.x1] : [b?.x0, b?.x1, b?.y0, b?.y1];
      if (b == null || box.some((v) => num(v) == null)) return;
      if (px < Math.min(b.x0, b.x1) || px > Math.max(b.x0, b.x1) || (py != null && (py < b.y0 || py > b.y1)))
        return;
      if (!best || spanLength(b) < spanLength(best)) best = b;
    });
    return best;
  }
  const frameAt = (bands, px, py) => innermost(bands, px, py);
  const spanAt = (bands, px) => innermost(bands, px) || nearestBand(bands, px);
  // D15: "⊘ bar 0x50" stuck in a wait, "⊘ last at exit 0x4e0" stuck where no stamp
  // sees it, "↻ spinning at 0x50" when its stamps still moved. A wait with no post
  // stamp is where the warp was last seen: "⊘ at or after bar 0x30". With the capture
  // `K`, a row reads as the hang card's group rows name it (hangPc: "bar the reported case").
  function hangLabel(hw, K) {
    if (!hw) return "";
    const wi = hw.waiting_in, past = !!(wi && wi.past_unknown);
    const at = (x) => (K ? hangPc(K, x) : x.pc);
    if (hw.hang_state === "stuck")
      // ⊘, not ⛔: the emoji has no glyph in the mono fonts and drew a box on Linux.
      return "\u2298 " + (wi ? (past ? "at or after " : "") + wi.kind + " " + at(wi)
        : hw.last ? "last at " + (hw.last.kind ? hw.last.kind + " " : "") + at(hw.last) : "stuck");
    if (hw.hang_state === "progressing")
      return "\u21BB spinning" + (past ? " at or after " + wi.kind + " " + at(wi)
        : hw.last ? " at " + at(hw.last) : "");
    return "";
  }
  // A row draws its spans as frames only when it also draws a wait whose bar
  // would lie over a span's band; a span alone keeps its band.
  function rowFramesSpans(marks, drawn) {
    return (marks || []).some((m) => m && m.fired && m.band && m.pt
      && !isSpan(m.pt) && !isMark(m.pt) && (!drawn || drawn(m)));
  }

  // The engine's stats for an immediate point cover every stored firing, so this
  // must too. Null when the point has no pre-post ring.
  function ringWaits(K, pt) {
    const rg = ringOf(pt), sr = smemRingOf(pt);
    const all = (fn) => warpsOf(K).flatMap(fn).filter((v) => v != null);
    if (!rg && !sr && logOf(pt)) return all((w) => logFirings(w, pt).map((f) => f[3]));
    if (!rg && sr) {
      const vals = all((w) => smemSamples(w, pt).map((x) => num(x.wait)));
      return vals.length ? vals : null;
    }
    if (!rg || rg.per !== 2) return null;
    const konst = num(pt.wait_const) || 0;
    return all((w) => ringSlots(w, rg).ks.map((k) => ringValue(w, rg, k, pt, konst)));
  }

  // Shared per capture; each caller gets its own row copies (topWaits annotates them).
  function perPoint(K) {
    return memoOn("perPoint", K, () => perPointOf(K)).map((r) => Object.assign({}, r));
  }
  function perPointOf(K) {
    const points = pointsOf(K), plan = slotPlan(points), warps = warpsOf(K);
    return points.map((pt) => statRow(pt, ringWaits(K, pt)
      || warps.map((w) => waitOf(w, plan.get(pt.id), pt)).filter(Boolean).map((x) => x.wait)));
  }
  // One point's wait statistics over `vals`, the row perPoint and pointStats share.
  function statRow(pt, vals, extra) {
    const a = vals.slice().sort((p, q) => p - q);
    return Object.assign({ pid: pt.id, pt, n: vals.length, median: median(vals),
                           min: a.length ? a[0] : null, max: a.length ? a[a.length - 1] : null },
                         extra, spread(vals));
  }

  const STATS = ["avg", "median", "max", "both"];
  // the median by default: the SASS wait cells read it alone
  function statOf(v) { return STATS.indexOf(String(v)) >= 0 ? String(v) : "median"; }

  // Idle points measure 0-2 cycles after ktime's constant and a dependent wait starts
  // near 4 (docs/SASS_COLUMNS.md "The wait column").
  const ZERO_CY = 2;
  function spread(vals) {
    let sum = 0, zero = 0, n = 0;
    for (const v of vals) {
      if (num(v) == null) continue;
      sum += v; n++;
      if (v <= ZERO_CY) zero++;
    }
    return { mean: n ? sum / n : null, zero };
  }

  // Per-point wait stats over every warp, or opts.warp's firings the iteration control
  // shows: rows {pid, pt, n, median, max, min, warp, mean, zero}.
  function pointStats(K, opts) {
    opts = opts || {};
    const warp = opts.warp == null ? null : num(opts.warp);
    if (warp == null)
      return perPoint(K).map((r) => Object.assign(r, { warp: null }));
    const points = pointsOf(K), plan = slotPlan(points);
    const w = warpsOf(K).find((x) => slotOf(x) === warp) || null;
    const marks = w ? warpMarks(w, points, plan).marks : [];
    const waits = (pt) => marks.filter((m) => m.pid === pt.id && m.fired && m.w && iterShows(m, opts.iter))
      .map((m) => m.w.wait);
    return points.map((pt) => statRow(pt, waits(pt), { warp }));
  }

  // The median warp span per SM domain, medianed: the denominator of a wait's share.
  function medianTotal(K) { return memoOn("medianTotal", K, () => medianTotalOf(K)); }
  function medianTotalOf(K) {
    return median(domains(K).groups.flatMap((g) => g.rows.map((r) => r.total)));
  }

  // The artifact's ranking wins (the engine ranked over every shard); ours says `computed`.
  function topWaits(K, limit, opts) {
    limit = limit || 5;
    const points = pointsOf(K);
    const byId = new Map(points.map((p) => [p.id, p]));
    const declared = (K && K.summary && Array.isArray(K.summary.top_waits))
      ? K.summary.top_waits : null;
    const tot = medianTotal(K);
    // By max, the artifact's top-by-median list could miss a point with a small
    // median and the largest worst-warp wait, so rank every point again.
    const byMax = !!(opts && opts.by === "max");
    // `opts.computed`: our own ranking even beside the artifact's (leadWait reads past its few).
    const source = declared && declared.length && !byMax && !(opts && opts.computed)
      ? "artifact" : "computed";
    let rows;
    if (byMax) {
      rows = perPoint(K).filter((r) => r.max != null && r.n > 0 && !isSpan(r.pt))
        .sort((a, b) => b.max - a.max).slice(0, limit);
    } else if (source === "artifact") {
      rows = declared.slice(0, limit).map((t) => {
        const pid = num(t.point) != null ? t.point : t.pid;
        const pt = byId.get(pid) || null;
        const med = num(t.median) != null ? t.median : num(t.median_cycles);
        return { pid, pt, median: med, max: num(t.max), share: num(t.share),
                 wait_scope: t.wait_scope, n: num(t.warps) || num(t.n) };
      }).filter((r) => r.pt);
    } else {
      rows = perPoint(K).filter((r) => r.median != null && r.n > 0 && !isSpan(r.pt))
        .sort((a, b) => b.median - a.median).slice(0, limit);
    }
    // An older ranking ships no max; read it off the warp table as perPoint does.
    let pp = null;
    rows.forEach((r) => {
      if (num(r.max) != null) return;
      pp = pp || perPoint(K);
      const q = pp.find((x) => x.pid === r.pid);
      r.max = q ? q.max : null;
    });
    rows.forEach((r) => {
      r.wait_scope = r.wait_scope || waitScope(r.pt, perPointRow(K, r.pid));
      r.share = r.wait_scope ? null : num(r.share) != null ? r.share
        : r.median != null && tot ? share4(r.median / tot) : null;
    });
    return { source, total: tot, rows };
  }

  // Rounds like report.py's round(median / total, 4) (half-even), so a computed share
  // prints the engine's digit.
  function share4(v) {
    if (num(v) == null) return null;
    // toFixed rounds the exact double, a tie to the larger digit
    const s = Number(v.toFixed(4));
    // the exact ties at 4 decimals are the odd multiples of 1/32
    // (10^4 j/32 ends in .5; v * 32 is exact): Python keeps the even digit
    const j = v * 32;
    if (Number.isInteger(j) && Math.abs(j % 2) === 1) {
      const n = Math.round(Math.abs(s) * 1e4);
      if (n % 2 === 1) return Math.sign(v) * (n - 1) / 1e4;
    }
    return s;
  }

  // A wait kept only to host a mark (the planner keeps every point a mark landed on).
  // The engine's `mark_host` answers when any point carries it; otherwise the keep
  // rules are replayed off the request echo, and without an echo nothing is host-only.
  function hostOnly(K, pt) {
    if (!pt || WAIT_KINDS.indexOf(pt.kind) < 0 || !pointMarks(pt).length) return false;
    if (typeof pt.mark_host === "boolean") return pt.mark_host;
    if (pointsOf(K).some((p) => p && p.mark_host === true)) return false;
    const sel = K && K.selection;
    if (!sel || typeof sel !== "object" || pt.forced) return false;
    const anc = sel.anchors && typeof sel.anchors === "object" ? sel.anchors : {};
    const pcs = Array.isArray(anc.pcs) ? anc.pcs : [];
    const at = (a) => (typeof a === "number" ? a === num(pt.row)
      : typeof a === "string" && pt.pc != null && parseInt(a, 16) === parseInt(pt.pc, 16));
    if (pcs.some(at)) return false;
    // A loop exit anchor is a request too; the planner's note is the only place that says so.
    if (anc.loop_exits && /\bloop exit anchor\b/.test(String(pt.note || ""))) return false;
    if (Array.isArray(sel.kinds) && sel.kinds.indexOf(pt.kind) < 0) return true;
    const want = Array.isArray(sel.classes) ? sel.classes : [];
    const globs = Array.isArray(sel.opcodes) ? sel.opcodes : [];
    if (!want.length && !globs.length) return false;
    if ((pt.classes || []).some((c) => want.indexOf(c) >= 0)) return false;
    // select.opcode_matches: fnmatchcase over the printed opcode (parse_opcodes).
    const res = globs.map((g) => new RegExp("^" + String(g).replace(/[.+^${}()|[\]\\]/g, "\\$&")
      .replace(/\*/g, ".*").replace(/\?/g, ".") + "$"));
    return !(pt.producers || []).some((q) => res.some((r) => r.test(opOf(q && q.text))));
  }
  // The wait a headline may lead with, or null: the first ranked wait that is
  // the capture's own, above ZERO_CY and not printing as 0.0%. The artifact ranks
  // only its top eight, so past those the capture's waits are ranked here.
  function leadWait(K) {
    const tw = topWaits(K, Infinity), zero = fmtPct(0);
    const leads = (r) => !hostOnly(K, r.pt) && num(r.median) != null && r.median > ZERO_CY
      && (r.share == null || fmtPct(r.share) !== zero);
    let passed = 0;
    for (const r of tw.rows) {
      if (leads(r)) return { row: r, source: tw.source, total: tw.total, passed };
      passed++;
    }
    if (tw.source !== "artifact") return null;
    const seen = new Set(tw.rows.map((r) => r.pid));
    for (const r of topWaits(K, Infinity, { computed: true }).rows) {
      if (seen.has(r.pid) || WAIT_KINDS.indexOf(r.pt.kind) < 0) continue;
      if (leads(r)) return { row: r, source: "computed", total: tw.total, passed };
      passed++;
    }
    return null;
  }
  // Null when the capture measured no wait of its own, else {n, max} over its own waits.
  function ownWaits(K) {
    const rows = perPoint(K).filter((r) => WAIT_KINDS.indexOf(r.pt.kind) >= 0
      && !hostOnly(K, r.pt) && num(r.median) != null && r.n > 0);
    if (!rows.length) return null;
    return { n: rows.length, max: Math.max(...rows.map((r) => r.median)) };
  }

  function overheadOf(K) {
    const o = (K && K.overhead) || null;
    if (!o) return null;
    const m = (o.measured && typeof o.measured === "object") ? o.measured : null;
    let withExitRatio = num(o.measured_with_exit_ratio);
    let withExitAdded = num(m && m.with_exit_added_cycles_med);
    let withExitApprox = false;
    // Only older captures lack per-warp end matching. Zero matches in a
    // current capture cannot be repaired with an unrelated block median.
    if (withExitRatio == null && m && Array.isArray(m.shards) && o.exit_block_cost
        && !m.shards.some((s) => s && s.with_exit_warps != null)) {
      const xbMed = num(o.exit_block_cost.med);
      if (xbMed != null) {
        const ws = m.worst_shard;
        const sh = m.shards.find((s) => s && s.shard === ws
          && num(s.duration_med) > 0 && num(s.total_med) != null)
          || m.shards.find((s) => s && num(s.duration_med) > 0 && num(s.total_med) != null);
        if (sh) {
          withExitRatio = (sh.total_med + xbMed) / sh.duration_med;
          withExitAdded = (sh.total_med - sh.duration_med) + xbMed;
          withExitApprox = true;
        }
      }
    }
    const hasSettle = Boolean((num(o.exit_block_settle_ns) || 0) > 0
      || (num(o.exit_block_nanosleeps) || 0) > 0);
    return { free: num(o.points_free), paid: num(o.points_paid),
             added: num(o.added_cycles),
             measuredAdded: num(m && m.added_cycles_med),
             ratio: num(o.measured_ratio),
             withExitRatio, withExitAdded, withExitApprox, hasSettle,
             blockRows: num(o.exit_block_rows) };
  }

  // Drift past tolerance means the shards saw different dynamic behaviour (D6). Each shard's residual has its own
  // tolerance (5% of its span, floor 32 cy), so ``max`` and ``tolerance`` are one shard's pair: a failed shard before
  // any other, then the worst by its own tolerance, as the merge ranks them (merge.py _drift), a residual with no
  // tolerance or a 0 one counting worst. A failed shard that gives no residual ranks above every other failed one, so
  // the chip says "unknown" with its tolerance rather than a smaller known number; a passing one ranks below all.
  function shardHealth(K) {
    const sh = (K && Array.isArray(K.shards)) ? K.shards : [];
    if (sh.length < 2) return { shards: sh.length, ok: true, max: null,
                                tolerance: null };
    let max = null, tol = null, ok = true, worst = null;
    sh.forEach((s) => {
      const d = s && s.anchor_drift;
      if (!d) return;
      const m = num(d.max_cycles), t = num(d.tolerance);
      const failed = d.ok === false || (m != null && t != null && m > t);
      if (failed) ok = false;
      const ratio = m == null ? (failed ? Infinity : -1) : !t ? (m > 0 ? Infinity : 0) : m / t;
      const key = [failed, ratio, failed && m == null];
      const above = worst == null || key[0] > worst[0]
        || (key[0] === worst[0] && (key[1] > worst[1] || (key[1] === worst[1] && key[2] > worst[2])));
      if (above) { worst = key; max = m; tol = t; }
    });
    return { shards: sh.length, ok, max, tolerance: tol };
  }

  // A shard is a separate launch (D6). A wait inside one shard is exact; a delta
  // across shards is only as good as the merge's residual, which every surface
  // shows beside it. A delta smaller than its residual is marked unreliable.

  // Engine warnings grouped by code (D11 warnings_coded), worst severity first. A
  // capture from before the coding has only `warnings`: one group, never a guess.
  const SEVERITIES = ["blocks precision", "costs cycles", "informational"];
  const SEV_KEY = { "blocks precision": "precision", "costs cycles": "cycles",
                    "informational": "info" };
  const showWarning = w => w && w.code !== "paid_slots" && !/pays \+\d+ cy/.test(typeof w === "string" ? w : w.text || "");
  function warningGroups(K) {
    const coded = (K && Array.isArray(K.warnings_coded)) ? K.warnings_coded : null;
    const plain = (K && Array.isArray(K.warnings)) ? K.warnings.filter(showWarning) : [];
    const rows = coded ? coded.filter((w) => w && w.text && showWarning(w)) : plain.map((t) => ({
      code: "uncoded", text: String(t), severity: "informational",
      title: "Engine warnings (not classified: an older capture)",
      action: "Capture the Warp timeline again to get each warning coded and explained." }));
    const by = new Map();
    rows.forEach((w) => {
      const code = String(w.code || "other");
      if (!by.has(code)) {
        const sev = SEVERITIES.includes(w.severity) ? w.severity : "informational";
        by.set(code, { code, severity: sev, sevKey: SEV_KEY[sev], title: String(w.title || code),
                       action: String(w.action || ""), texts: [], count: 0, items: [] });
      }
      const g = by.get(code);
      g.texts.push(String(w.text));
      g.count++;
      // Each group keeps the warning objects too, so the panel can pin and light what one is about.
      g.items.push(Object.assign({ text: String(w.text) }, warnProv(w), { pids: warnPids(K, w) }));
    });
    const groups = [...by.values()].sort((a, b) => SEVERITIES.indexOf(a.severity)
      - SEVERITIES.indexOf(b.severity) || b.count - a.count || (a.title < b.title ? -1 : 1));
    const bySev = Object.fromEntries(SEVERITIES.map((s) => [s, 0]));
    groups.forEach((g) => { bySev[g.severity] += g.count; });
    return { groups, total: rows.length, bySev, coded: !!coded };
  }

  function warnProv(w) {
    const ints = (a) => (Array.isArray(a) ? a.map(num).filter((v) => v != null) : []);
    const strs = (a) => (Array.isArray(a) ? a.map(String) : []);
    const shard = num(w && w.shard);
    const shards = ints(w && w.shards);
    return { pids: ints(w && w.pids), rows: ints(w && w.rows),
             pcs: strs(w && w.pcs), shard,
             shards: shards.length ? shards : (shard == null ? [] : [shard]),
             warps: ints(w && w.warps),
             point_pcs: strs(w && w.point_pcs) };
  }

  // A warning's points: its pids plus every point at a pc it names (a join on
  // points[].pc, not a parse). One pc can hold a bracket beside a wait (D2.4).
  function warnPids(K, w) {
    const p = warnProv(w);
    const out = p.pids.slice();
    if (p.point_pcs.length) {
      const byPc = new Map();
      pointsOf(K).forEach((q) => {
        if (q.pc == null || q.id == null) return;
        const k = String(q.pc).toLowerCase();
        if (!byPc.has(k)) byPc.set(k, []);
        byPc.get(k).push(q.id);
      });
      p.point_pcs.forEach((pc) => {
        (byPc.get(String(pc).toLowerCase()) || []).forEach((id) => {
          if (out.indexOf(id) < 0) out.push(id);
        });
      });
    }
    return out;
  }

  // Map(pid -> coded warnings): the one join between a capture and its warnings.
  function pointWarnings(K) {
    const out = new Map();
    const coded = (K && Array.isArray(K.warnings_coded)) ? K.warnings_coded : [];
    coded.forEach((w) => {
      if (!w || !w.text || !showWarning(w)) return;
      warnPids(K, w).forEach((pid) => {
        if (!out.has(pid)) out.set(pid, []);
        out.get(pid).push(w);
      });
    });
    return out;
  }

  function pointWarnText(list) {
    const ws = Array.isArray(list) ? list : [];
    if (!ws.length) return "";
    const codes = [];
    ws.forEach((w) => { const c = String(w.code || "other"); if (codes.indexOf(c) < 0) codes.push(c); });
    return ws.length + " warning" + (ws.length === 1 ? "" : "s") + ": " + codes.join(", ");
  }

  function opOf(text) {
    const p = String(text == null ? "" : text).trim().split(/\s+/);
    if (!p.length) return "";
    const op = (p[0].charAt(0) === "@" && p.length > 1) ? p[1] : p[0];
    return op.replace(/[,;]+$/, "");
  }

  // An older artifact carries only `label` ("sb_wait STS"), whose tail is the opcode.
  function waiterOp(pt) {
    if (!pt) return "";
    if (pt.text) return opOf(pt.text);
    // Match the space too: "barrier 0" starts with the kind "bar".
    const lb = String(pt.label || ""), kind = String(pt.kind || "");
    const tail = lb.indexOf(kind + " ") === 0 ? lb.slice(kind.length + 1).trim() : lb;
    return tail || kind;
  }

  // One naming for a wait on every surface (report.py wait_name writes the same):
  // "wait at STS (0x160) for LDG.E.CONSTANT (0x50)".
  function instructionRef(pt) { return sassRef(pt.row, pt.pc); }
  function sassRef(row, pc) {
    // Capture rows count instructions from zero; the SASS gutter starts at 1.
    if (typeof KSettings !== "undefined" && KSettings.get("sass.instructionNumbers")
        && num(row) != null) return rowRef(row);
    return pc || "";
  }

  // A producer's source line in words, as the lens says it (ktime_lens.py:wait_source_text):
  // "line 7", "line 7 of k.cu", or "line 7 of k.cu, inlined from sm_30_intrinsics.hpp:439" for a row a
  // CUDA header inlined. A capture stored before the serve named files reads "line 7", as before.
  // Only a non-empty string is a file and only a finite number or a digit string a line, as the Python
  // readers take them (ktime_db.py's producers); anything else a stored file holds is left out, never
  // printed or converted (an object without toString threw here).
  const fileWord = (f) => (typeof f === "string" && f ? f : null);
  const lineWord = (n) => (typeof n === "number" && isFinite(n) ? String(n)
    : typeof n === "string" && /^\d+$/.test(n) ? n : null);
  function producerLine(q) {
    if (!q || typeof q !== "object") return "";
    const ln = lineWord(q.line), f = fileWord(q.file);
    const head = ln == null ? "" : "line " + ln + (f ? " of " + f : "");
    const h = q.inlined_from && typeof q.inlined_from === "object" && !Array.isArray(q.inlined_from)
      ? q.inlined_from : null;
    const hf = h ? fileWord(h.file) : null, hl = h ? lineWord(h.line) : null;
    const tail = hf && hl != null ? "inlined from " + hf + ":" + hl : "";
    return head && tail ? head + ", " + tail : head || tail;
  }

  function waitName(pt) {
    if (!pt) return "?";
    if (pt.kind === "sb_wait" && (pt.producers || []).length > 1)
      return "scoreboard join at " + (instructionRef(pt) || "an unnamed row")
        + " (" + pt.producers.length + " candidate producers)";
    const prod = (pt.producers || [])[0];
    let s = "wait at " + (waiterOp(pt) || "an unnamed row");
    if (instructionRef(pt)) s += " (" + instructionRef(pt) + ")";
    if (prod) {
      s += " for " + (opOf(prod.text) || "an unattributed producer");
      if (instructionRef(prod)) s += " (" + instructionRef(prod) + ")";
    }
    return s;
  }

  const MAX_TARGETS = 6;

  // The rows a surface lights for a point: the waiter and, lighter, every producer.
  // Addressed by pc, never row number: points[].row counts no labels and the SASS
  // pane's rows do.
  function hoverTargets(pt) {
    if (!pt) return { cls: "other", waiter: null, producers: [], i: null };
    const cls = pointClass(pt);
    const waiter = pt.pc == null ? null
      : { pc: String(pt.pc), op: waiterOp(pt), cls };
    const producers = (pt.producers || [])
      .filter((q) => q && q.pc != null)
      .slice(0, MAX_TARGETS)
      .map((q) => ({ pc: String(q.pc), op: opOf(q.text), cls: classOf(q),
                     line: num(q.line), text: q.text == null ? null
                                              : String(q.text) }));
    const out = { cls, waiter, producers, i: num(pt.row) };
    // A span lights every row from its first to its last.
    const sp = spanPcs(pt);
    if (sp) out.span = sp;
    return out;
  }

  // A block names its rows in `sass_block` (D2.3), a bracket in its own record; never counted from `span`.
  function spanPcs(pt) {
    if (!isSpan(pt)) return null;
    const recs = [pt.sass_block, pt.bracket, pt];
    for (const r of recs) {
      if (!r || typeof r !== "object") continue;
      const a = r.first_pc != null ? r.first_pc : null;
      const b = r.last_pc != null ? r.last_pc : null;
      if (a != null && b != null) return { first: String(a), last: String(b) };
    }
    return null;
  }

  // The capture as a Chrome trace, one-to-one with the canvas: process = SM domain,
  // thread = warp slot, a pair point an "X" event, a single point an "i" event, a ring
  // or logged point one event per kept firing. ts is SR_CLOCKLO cycles written 1:1 into
  // the microsecond field (otherData.time_unit), relative to its own SM's origin.
  const PERF_MAX_EVENTS = 200000;

  function perfettoTrace(K, opts) {
    opts = opts || {};
    const d = domains(K);
    const ev = [];
    const push = (e) => { if (ev.length < PERF_MAX_EVENTS) ev.push(e); };
    let dropped = 0;
    const tbase = hasTimeBase(K) ? timeBaseOf(opts.base) : "warp";
    const org = tbase === "warp" ? null : timeOrigins(K);
    d.groups.forEach((g) => {
      const pid = g.smid == null ? -1 : g.smid;
      push({ ph: "M", name: "process_name", pid, tid: 0,
             args: { name: "SM " + (g.smid == null ? "?" : g.smid) } });
      push({ ph: "M", name: "process_sort_index", pid, tid: 0,
             args: { sort_index: pid } });
      g.rows.forEach((r) => { dropped += warpEvents(K, d, g, r, pid, tbase, org, push); });
    });
    // One thread's events in time order, as a viewer expects of an "X"/"i" stream.
    ev.sort((a, b) => (a.pid - b.pid) || (a.tid - b.tid)
      || ((a.ts == null ? -1 : a.ts) - (b.ts == null ? -1 : b.ts)));
    return { traceEvents: ev, displayTimeUnit: "ns",
             otherData: traceMeta(K, d, tbase, org, dropped, ev.length >= PERF_MAX_EVENTS) };
  }
  // One warp's thread: its name, every planned point's events, and the exit block.
  // Returns how many points it skipped as unfired.
  function warpEvents(K, d, g, r, pid, tbase, org, push) {
    const tid = r.slot == null ? 0 : r.slot;
    // Rule 7: shifted like the canvas; a warp with no entry time stays relative and says so.
    const sh = tbase === "warp" ? 0 : shiftOf(K, r.warp, tbase, org);
    const o = g.origin - (sh || 0);
    const unplaced = tbase !== "warp" && sh == null;
    push({ ph: "M", name: "thread_name", pid, tid,
           args: { name: "warp " + tid
                   + (r.exit_id != null ? " (exit " + r.exit_id + ")" : "")
                   + (unplaced ? " (no entry time: own entry = 0)" : ""),
                   time_base: unplaced ? "warp (unplaced)" : tbase } });
    let dropped = 0;
    d.points.forEach((pt) => {
      const pl = d.plan.get(pt.id);
      if (pl && !pointEvents(K, pt, r, pid, tid, o, push)) dropped++;
    });
    if (r.xb)
      push({ pid, tid, cat: "other", ph: "X", name: "exit store block",
             ts: r.xb.c0 - o, dur: r.xb.cy,
             args: { kind: "exit_block", warp: r.slot, sm: r.smid,
                     note: "the exit epilogue that stores every "
                       + "word: instrumentation, not the kernel" } });
    return dropped;
  }
  // One point's events on one warp: a ring (register D8 or smem D14) or a log exports
  // every firing it kept, oldest first; else the home firing and, in an older first + last
  // capture, the first full iteration; then the D2.4 marks riding its first stamp. False when
  // the point never fired here.
  function pointEvents(K, pt, r, pid, tid, o, push) {
    const cls = pointClass(pt);
    const base = { pid, tid, cat: eventCat(pt, cls), args: eventArgs(K, pt, r, cls) };
    const one = (m, extra) => {
      const args = extra ? Object.assign({}, extra, base.args) : base.args;
      if (m.band && m.w)
        push(Object.assign({}, base, { ph: "X", name: eventName(pt),
          ts: Math.min(m.w.pre, m.w.post) - o, dur: m.wait, args }));
      else
        push(Object.assign({}, base, { ph: "i", s: "t", name: pointLabel(pt), ts: m.c0 - o, args }));
    };
    if (ringOf(pt) || smemRingOf(pt)) {
      ringEntries(r.warp, pt).forEach((e) => {
        const m = markOf(r.warp, pt, e.pl, cls, "r:" + e.t, e);
        const batch = e.batch && e.batch.seq != null ? { batch: e.batch.seq } : {};
        if (m.fired) one(m, Object.assign({ iteration: e.t }, batch));
      });
      return true;
    }
    const logged = logOf(pt) ? ringEntries(r.warp, pt) : null;
    const own = logged ? null : (r.marks || []).filter((m) => m.pid === pt.id);
    const mk = logged
      ? (logged.length ? markOf(r.warp, pt, null, cls, "last", logged[logged.length - 1]) : null)
      : own.find((m) => m.it !== "first") || null;
    if (!mk || !mk.fired) return false;
    if (logged) logged.forEach((e) => {
      const extra = { kept: e.t, log_seq: e.log.seq };
      if (e.iteration != null) extra.firing = e.iteration;
      if (e.n != null) extra.firings = e.n;
      one(markOf(r.warp, pt, null, cls, "r:" + e.t, e), extra);
    });
    else {
      one(mk, mk.it === "last" ? { firing: "last" } : null);
      const fm = own.find((m) => m.it === "first");
      if (fm && fm.fired) one(fm, { firing: "first full iteration" });
    }
    pointMarks(pt).forEach((name) => {
      if (isMark(pt) && name === pointLabel(pt)) return;   // the instant above
      const a = { point: pt.id, kind: MARK_KIND, name, host: pt.kind || null,
                  pc: base.args.pc, warp: base.args.warp, sm: base.args.sm };
      if (base.args.shard != null) a.shard = base.args.shard;
      push({ pid, tid, cat: MARK_KIND, ph: "i", s: "t", name, ts: mk.c0 - o, args: a });
    });
    return true;
  }
  // The trace's own description: units, the time base, the shards and what was left out.
  function traceMeta(K, d, tbase, org, dropped, truncated) {
    return {
      schema: (K && K.schema) || null,
      arch: (K && K.arch) || null,
      kernel: (K && K.kernel) || null,
      gpu: (K && K.gpu) || null,
      clock: (K && K.clock && K.clock.sr) || "SR_CLOCKLO",
      time_unit: "SR_CLOCKLO cycles written 1:1 into the trace's "
        + "microsecond field: one 'us' in the viewer is one cycle",
      origin: tbase === "warp"
        ? "every ts is relative to its own warp's entry; "
          + "SR_CLOCKLO is per-SM and free-running, so a "
          + "position in one process does not compare with a "
          + "position in another"
        : "time base " + tbase + ": " + TIME_BASE_TEXT[tbase]
          + ", every ts shifted by the warp's entry time "
          + "(warps[].t0_ns, the global timer) at "
          + org.ghz + " GHz",
      time_base: tbase,
      warps: d.groups.reduce((a, g) => a + g.rows.length, 0),
      points: d.points.length,
      shards: ((K && K.shards) || []).map((x) => ({
        id: x.id, rows: x.rows || null,
        residual_cy: shardResidual(K, x.id) })),
      shard_rule: "a shard is a separate LAUNCH: an event's own "
        + "dur (the wait) is exact, but a gap between two events "
        + "of DIFFERENT shards carries the sum of their "
        + "residual_cy and is not a measurement below it",
      unfired_skipped: dropped,
      truncated };
  }

  // Only a wait is named as one; spans and marks keep their own names.
  function eventName(pt) {
    return WAIT_KINDS.indexOf(pt && pt.kind) >= 0 ? waitName(pt) : pointLabel(pt);
  }
  // Spans and marks use their kind, so a trace viewer can filter "mark" the way it filters "vmem".
  function eventCat(pt, cls) {
    return isSpan(pt) || isMark(pt) ? String(pt.kind) : cls;
  }

  function eventArgs(K, pt, row, cls) {
    const prod = (pt.producers || [])[0] || null;
    const a = { point: pt.id, kind: pt.kind || null,
                pc: pt.pc == null ? null : String(pt.pc) };
    if (isSpan(pt) || isMark(pt)) {
      a.name = pointLabel(pt);
      const sp = spanPcs(pt);
      if (sp) { a.first_pc = sp.first; a.last_pc = sp.last; }
      const b = pt.sass_block;
      if (b && Array.isArray(b.lines) && b.lines.length === 2) a.lines = b.lines.slice();
    } else {
      a.latency_class = cls;
      a.class_name = classLabel(cls);
    }
    if (pt.kind === "sb_wait" && (pt.producers || []).length > 1) {
      a.producer_candidates = pt.producers;
    } else if (prod) {
      a.producer = prod.text == null ? null : String(prod.text);
      a.producer_pc = prod.pc == null ? null : String(prod.pc);
      a.producer_class = classOf(prod);
      if (num(prod.line) != null) a.producer_line = prod.line;
    }
    if (row) {
      a.warp = row.slot; a.sm = row.smid;
    }
    // D6: the shard is the point's. `dur` is exact (one launch made both stamps)
    // but `ts` sits in shard 0's frame and carries that shard's residual.
    if (pt.shard != null) {
      a.shard = pt.shard;
      const res = shardResidual(K, pt.shard);
      if (res) {
        a.position_residual_cy = res;
        a.position_note = "ts placed in shard 0's frame; a delta against "
          + "an event of another shard carries both shards' residuals, "
          + "and means nothing when it is smaller than their sum";
      }
    } else if (row && row.shard != null) { a.shard = row.shard; }
    if (pt.loop) a.loop = String(pt.loop);
    if (pt.storage) a.storage = String(pt.storage);
    if (pt.perturbation) a.perturbation = String(pt.perturbation);
    if (pt.note) a.note = String(pt.note);
    return a;
  }

  // The headline card: every field is optional, and a row whose number the
  // artifact lacks is left out, never printed as "undefined".

  // summary.total_cycles wins; without it, the median warp span computed here,
  // with min and max in the p5/p95 slots and `spread` saying so.
  function kernelTime(K) {
    const t = K && K.summary && K.summary.total_cycles;
    if (t && typeof t === "object" && num(t.med) != null)
      return { med: t.med, p5: num(t.p5), p95: num(t.p95), max: num(t.max),
               n: num(t.n), source: "artifact", spread: "p5–p95" };
    const a = domains(K).groups.flatMap((g) => g.rows.map((r) => r.total)).filter((v) => v != null)
      .sort((p, q) => p - q);
    if (!a.length) return null;
    return { med: median(a), p5: a[0], p95: a[a.length - 1],
             max: a[a.length - 1], n: a.length, source: "computed",
             spread: "min–max" };
  }

  function waitStats(K, pid, per) {
    const row = perPointRow(K, pid);
    const wc = row && row.wait_cycles;
    if (wc && typeof wc === "object" && num(wc.med) != null)
      return { n: num(wc.n), med: wc.med, p5: num(wc.p5), p95: num(wc.p95),
               max: num(wc.max), source: "artifact", spread: "p5–p95" };
    const r = (per || perPoint(K)).find((x) => x.pid === pid);
    if (!r || r.median == null || !r.n) return null;
    return { n: r.n, med: r.median, p5: r.min, p95: r.max, max: r.max,
             source: "computed", spread: "min–max" };
  }

  // points[].latency {exposed, total, hidden}: exposed is the drawn wait, total is
  // producer issue to wait end, hidden = total - exposed (what the schedule covered).
  function latencyOf(pt) {
    const l = pt && pt.latency;
    if (!l || typeof l !== "object") return null;
    const e = num(l.exposed), t = num(l.total);
    if (e == null && t == null) return null;
    const h = num(l.hidden) != null ? l.hidden
      : (e != null && t != null ? t - e : null);
    return { exposed: e, total: t, hidden: h };
  }

  function pointTag(pt) {
    const c = pointClasses(pt).filter((x) => x !== "");
    return c.length ? c.join("+") : null;
  }

  // 0 under 1 %, 1 under 5 %, 2 under 20 %, 3 from 20 % up; every surface shares it.
  function shareTier(share) {
    const s = num(share);
    if (s == null) return null;
    return s < 0.01 ? 0 : s < 0.05 ? 1 : s < 0.2 ? 2 : 3;
  }

  // The report's summary.sass_blocks when shipped (an untimed block keeps its
  // reason), else each block point's warps computed here.
  function sassBlocks(K, per) {
    const pts = pointsOf(K).filter(isBlock);
    const byId = new Map(pts.map((p) => [p.id, p]));
    const rep = K && K.summary && Array.isArray(K.summary.sass_blocks)
      ? K.summary.sass_blocks : null;
    const lines = (b) => (Array.isArray(b.lines) && b.lines.length === 2
      ? " (lines " + b.lines[0] + "–" + b.lines[1] + ")" : "");
    if (rep) return rep.filter((b) => b && typeof b === "object").map((b) => {
      const c = b.cycles && typeof b.cycles === "object" ? b.cycles : null;
      const pid = num(b.point);
      return { pid, pt: pid != null ? byId.get(pid) || null : null,
               name: "SASS " + String(b.label || "block") + lines(b),
               med: c ? num(c.med) : null, min: c ? num(c.min) : null,
               max: c ? num(c.max) : null, n: c ? num(c.n) : null,
               scope: b.scope ? String(b.scope) : null,
               why: c ? null : String(b.why || "not measured"),
               source: "artifact" };
    });
    if (!pts.length) return [];
    per = per || perPoint(K);
    return pts.map((pt) => {
      const r = per.find((x) => x.pid === pt.id) || {};
      const ok = r.n > 0 && r.median != null;
      return { pid: pt.id, pt, name: blockName(pt),
               med: ok ? r.median : null, min: ok ? r.min : null,
               max: ok ? r.max : null, n: ok ? r.n : null, scope: null,
               why: ok ? null : "no warp fired both of its stamps",
               source: "computed" };
    });
  }

  function cardModel(K, o) {
    o = o || {};
    const tw = o.topWaits || topWaits(K, 5);
    const per = o.perPoint || perPoint(K);
    const top = tw.rows.slice(0, 3).map((r, i) => {
      const st = waitStats(K, r.pid, per);
      return { rank: i + 1, pid: r.pid, pt: r.pt, name: waitName(r.pt),
               med: r.median, share: r.share, scope: r.wait_scope || null,
               n: r.n != null ? r.n : (st ? st.n : null),
               cls: pointClass(r.pt), tag: pointTag(r.pt),
               latency: latencyOf(r.pt), stats: st };
    });
    const ov = overheadOf(K);
    const W = warningGroups(K);
    const wc = waitCoverage(K, per);
    return { top, time: kernelTime(K), blocks: sassBlocks(K, per),
             marks: marksCard(K),
             overhead: ov && (ov.ratio != null || ov.added != null) ? ov : null,
             exitBlock: exitBlockCost(K),
             warnings: W.total ? W : null,
             measured: wc.planned ? wc : null,
             coverage: coverage(K), source: tw.source,
             arch: (K && K.arch) || null, kernel: (K && K.kernel) || null };
  }

  // "1 warp", "2 warps" (pluralNoun alone for "3/1 warp" ratios).
  function pluralNoun(n, noun) { return noun + (n === 1 ? "" : "s"); }
  function plural(n, noun) { return n + " " + pluralNoun(n, noun); }
  // A ring point's n counts firings, not warps.
  function nUnit(scope, n) {
    const one = n === 1;
    return scope === "retained_firings" ? (one ? "firing" : "firings")
      : (one ? "warp" : "warps");
  }

  function scopeShort(scope) {
    return scope === "last_firing" ? "last firing"
      : scope === "retained_firings" ? "retained firings" : "";
  }

  function cardText(c) {
    if (!c) return "";
    const cov = c.coverage || {};
    const L = ["ktime " + (c.kernel || "?") + (c.arch ? " " + c.arch : "")
      + " — " + (cov.warps != null ? cov.warps + " warp" + (cov.warps === 1 ? "" : "s") : "")
      + (cov.points != null ? ", " + plural(cov.points, "point") : "")];
    const mc = c.marks;
    if (mc) {
      const st = (x) => (x ? "median " + fmtCy(x.med) + " cy"
        + (x.p5 != null && x.p95 != null ? ", p5–p95 " + fmtCy(x.p5) + "–" + fmtCy(x.p95) : "")
        + (x.n != null ? ", n=" + x.n : "") : "not timed");
      L.push("marks:");
      mc.intervals.forEach((iv) => L.push("  " + markLabel(iv.from) + " → " + markLabel(iv.to)
        + ": " + st(iv.cycles) + (iv.same_launch ? "" : " (two launches: the anchor drift is in it)")));
      mc.lone.forEach((r) => L.push("  " + markLabel(r.name) + ": arrival after the "
        + "warp's entry, " + st(r.arrival)));
      mc.brackets.forEach((r) => L.push("  " + markLabel(r.name, BRACKET_KIND)
        + " (" + markWhere(r) + "): " + st(r.cycles)
        + (r.scope === "last_firing" ? ", last iteration" : "")));
      mc.untimed.forEach((r) => L.push("  " + markLabel(r.name, r.kind) + ": not timed — "
        + (r.why || "no reason given")));
    }
    if (c.top.length) {
      L.push("top waits:");
      c.top.forEach((t) => {
        const bits = [fmtCy(t.med) + " cy median"];
        if (t.share != null) bits.push(fmtPct(t.share) + " of kernel time");
        else if (t.scope) bits.push(scopeShort(t.scope));
        if (t.n != null) bits.push("n=" + t.n + " " + nUnit(t.scope, t.n));
        if (t.stats && t.stats.p5 != null && t.stats.p95 != null)
          bits.push(t.stats.spread + " " + fmtCy(t.stats.p5) + "–" + fmtCy(t.stats.p95));
        if (t.latency) bits.push("latency exposed " + fmtCy(t.latency.exposed)
          + " / total " + fmtCy(t.latency.total) + " / hidden " + fmtCy(t.latency.hidden));
        bits.push("class " + classLabel(t.cls));
        if (t.tag) bits.push("waits on " + t.tag);
        L.push("  " + t.rank + ". " + t.name + ": " + bits.join(", "));
      });
    } else if (!(c.blocks && c.blocks.length) && !(mc && (mc.intervals.length
        || mc.lone.length || mc.brackets.length))) L.push("top waits: none measured");
    if (c.blocks && c.blocks.length) {
      L.push("SASS blocks:");
      c.blocks.forEach((b) => L.push("  " + b.name + ": " + (b.med == null
        ? "not timed — " + b.why
        : "median " + fmtCy(b.med) + " cy, min " + fmtCy(b.min) + ", max "
          + fmtCy(b.max) + (b.n != null ? ", n=" + b.n + " " + nUnit(null, b.n) : "")
          + (b.scope ? ", " + scopeShort(b.scope) : ""))));
    }
    if (c.time)
      L.push("kernel time: median " + fmtCy(c.time.med) + " cy"
        + (c.time.p5 != null && c.time.p95 != null
          ? " (" + c.time.spread + " " + fmtCy(c.time.p5) + "–" + fmtCy(c.time.p95)
            + (c.time.max != null ? ", max " + fmtCy(c.time.max) : "")
            + (c.time.n != null ? ", n " + c.time.n : "") + ")" : ""));
    if (c.overhead) {
      const fmtSignedCy = (v) => (v >= 0 ? "+" : "-") + fmtCy(Math.abs(v)) + " cy";
      if (c.overhead.withExitRatio != null) {
        const inR = c.overhead.ratio != null ? "x" + c.overhead.ratio.toFixed(3) : "not measured";
        const inD = c.overhead.measuredAdded != null ? " (" + fmtSignedCy(c.overhead.measuredAdded) + ")" : "";
        const exR = (c.overhead.withExitApprox ? "~x" : "x") + c.overhead.withExitRatio.toFixed(3);
        const exD = c.overhead.withExitAdded != null ? " (" + fmtSignedCy(c.overhead.withExitAdded) + ")" : "";
        L.push("overhead: " + inR + inD + " in-body, " + exR + exD + " with exit block");
      } else {
        const cy = c.overhead.measuredAdded != null ? c.overhead.measuredAdded : c.overhead.added;
        L.push("overhead: " + (c.overhead.ratio != null
          ? "x" + c.overhead.ratio.toFixed(3) : "not measured")
          + (cy != null ? ", " + fmtSignedCy(cy) : ""));
      }
    }
    if (c.exitBlock) L.push("exit block: " + fmtCy(c.exitBlock.med) + " cy median");
    if (c.warnings)
      L.push("warnings: " + c.warnings.total + " ("
        + SEVERITIES.filter((s) => c.warnings.bySev[s])
          .map((s) => c.warnings.bySev[s] + " " + s).join(", ") + ")");
    if (c.measured)
      L.push("measured: " + c.measured.measured + " of "
        + plural(c.measured.planned, "wait point") + (cov.total ? ", fired "
          + cov.fired + "/" + cov.total + " " + pluralNoun(cov.total, "capture") : ""));
    return L.join("\n");
  }

  function pointText(K, pt, x) {
    x = x || {};
    if (!pt) return "";
    const isWait = WAIT_KINDS.indexOf(pt.kind) >= 0;
    const L = [(isWait ? waitName(pt) : pointLabel(pt))];
    L.push("point " + pt.id + " · " + (pt.kind || "?")
      + (instructionRef(pt) ? " · " + instructionRef(pt) : ""));
    if (pt.text) L.push("sass: " + String(pt.text));
    // where, on what, how long, context, warps: the hover card's order
    const prods = pt.producers || [];
    prods.slice(0, MAX_TARGETS).forEach((q) => L.push(
      (prods.length > 1 ? "candidate producer: " : "producer: ")
      + (instructionRef(q) || "?") + " " + (q.text || "")
      + (producerLine(q) ? " (" + producerLine(q) + ")" : "")
      + " · " + classLabel(classOf(q))));
    if (prods.length > MAX_TARGETS) L.push("+" + (prods.length - MAX_TARGETS) + " more producers");
    if (x.at != null)
      L.push("at " + fmtCy(x.at) + " cy after this warp's entry"
        + (x.abs != null ? " = " + Math.round(x.abs) + " cy after the first warp's "
            + "entry (global timer, absolute)" : ""));
    if (x.wait != null)
      L.push("this warp: " + fmtCy(x.wait) + " cy"
        + (x.iteration ? " (" + x.iteration + ")" : "")
        + (x.raw ? " (raw stamp difference: the point shipped no wait_const, "
            + "so the bracket's own issue cost is still in it)" : "")
        + (x.wrapped ? " (WRAPPED: the post stamp is below the pre stamp; "
            + "clamped to 0)" : ""));
    if (x.total != null)
      L.push("this firing: " + fmtCy(x.total) + " cy total from the producer's issue"
        + (x.hidden != null ? ", " + fmtCy(x.hidden) + " cy hidden under other work" : ""));
    if (num(pt.wait_const) == null && WAIT_KINDS.indexOf(pt.kind) >= 0)
      L.push("note: every cycle number of this point is a raw stamp difference "
        + "(no wait_const)");
    const shapeLine = shapeText(pt);
    if (shapeLine) L.push(shapeLine);
    const st = waitStats(K, pt.id, x.per);
    const row = perPointRow(K, pt.id);
    const scope = waitScope(pt, row);
    const ctx = [];
    if (x.sm != null) ctx.push("SM " + x.sm);
    if (x.warp != null) ctx.push("warp " + x.warp);
    if (pt.shard != null) ctx.push("shard " + pt.shard);
    const lp = loopOf(pt, row);
    if (lp) ctx.push(loopText(lp));
    if (!isSpan(pt) && !isMark(pt)) ctx.push("class " + classLabel(pointClass(pt)));
    const tag = pointTag(pt);
    if (tag) ctx.push("waits on " + tag);
    if (pt.storage) ctx.push("stored in " + pt.storage);
    if (pt.perturbation) ctx.push("perturbation " + pt.perturbation);
    if (pt.lane_varying) ctx.push("lane-varying");
    L.push(ctx.join(" · "));
    if (String(pt.note || "").trim()) L.push("note: " + String(pt.note).trim());
    (pointWarnings(K).get(pt.id) || []).forEach((w) =>
      L.push("warning " + String(w.code || "other") + ": " + String(w.text)));
    if (st)
      L.push("cycles: median " + fmtCy(st.med)
        + (st.p5 != null ? " · p5 " + fmtCy(st.p5) : "")
        + (st.p95 != null ? " · p95 " + fmtCy(st.p95) : "")
        + (st.max != null ? " · max " + fmtCy(st.max) : "")
        + (st.n != null ? " · n " + st.n + " " + nUnit(scope, st.n) : "")
        + (scope ? " · " + scopeShort(scope) : "")
        + (st.source === "computed" ? " (p5/p95 are min/max)" : ""));
    const tot = medianTotal(K);
    if (st && tot && !scope)
      L.push("share: " + fmtPct(st.med / tot) + " of the median warp ("
        + fmtCy(tot) + " cy)");
    const lat = latencyOf(pt);
    if (lat)
      L.push("latency: exposed " + fmtCy(lat.exposed) + " · total "
        + fmtCy(lat.total) + " · hidden " + fmtCy(lat.hidden) + " cy");
    return L.join("\n");
  }

  // D15: "stuck in bar 0x130", "spinning at sb_wait 0xf0", "stuck at or after bar
  // 0x30", "stuck outside every profiled section (0xd0-0x100)", else "stuck
  // before any stamp". Never a pc the record does not hold.
  // A hang group's row as the SASS # column names it (instructionRef: "#20" by default, its pc when the setting asks
  // for addresses), when the group's point is that pc; else the engine's pc.
  function hangPc(K, g) {
    const pt = g && g.pid != null ? pointsOf(K).find((p) => p && p.id === g.pid) : null;
    return (pt && pt.pc === g.pc && instructionRef(pt)) || (g && g.pc) || "";
  }
  function hangWhere(g, h, pcText) {
    const spin = g.state === "progressing";
    const pc = pcText || g.pc;
    // Read after a fault: where each warp was, never "stuck".
    if (h && h.verdict === "fault") {
      if (g.pc) return (g.past_unknown ? "at or after " : g.in_wait ? "in " : "last at ")
        + (g.kind ? g.kind + " " : "") + pc;
      if (typeof g.where === "string" && g.where) return "last " + g.where;
      return g.outside_sections ? "last outside every profiled section" : "before any stamp";
    }
    if (g.pc) return (g.past_unknown ? (spin ? "spinning at or after " : "stuck at or after ")
      : spin ? "spinning at " : g.in_wait ? "stuck in " : "last seen at ")
      + (g.kind ? g.kind + " " : "") + pc;
    const verb = spin ? "spinning " : "stuck ";
    if (typeof g.where === "string" && g.where) return verb + g.where;
    if (g.outside_sections) {
      const secs = (Array.isArray(g.sections) ? g.sections
        : Array.isArray(g.outside_sections) ? g.outside_sections : []).map(String);
      return verb + "outside every profiled section" + (secs.length ? " (" + secs.join(", ") + ")" : "");
    }
    return verb + "before any stamp";
  }
  // A faulted probe capture: where each warp was when the kernel faulted (probe.py fault_section).
  function faultLead(K) {
    const f = K && K.fault;
    if (!f || typeof f !== "object") return null;
    const code = [f.code ? "CUDA " + f.code : "", f.name || ""].filter(Boolean).join(" ");
    const gs = (Array.isArray(f.last_positions) ? f.last_positions : [])
      .filter((g) => g && typeof g === "object" && g.state !== "exited");
    const parts = gs.slice(0, 2).map((g) => plural(g.warps || 0, "warp") + " last at "
      + g.event + (g.line ? " (line " + g.line + ")" : ""));
    if (gs.length > 2) parts.push("+" + plural(gs.length - 2, "group"));
    if (!parts.length && f.where) parts.push(String(f.where));
    const hung = f.trigger === "watchdog";
    const head = K.summary && typeof K.summary.headline === "string" ? K.summary.headline : "";
    return { verdict: hung ? "HUNG" : "FAULTED", where: parts.join(" · "),
             tip: (head || (f.headline || "where each warp was when the kernel faulted"))
               + (hung ? "" : ". The kernel faulted" + (code ? " (" + code + ")" : "")
                 + ": these are the warps' last marks, read from the probe buffer after the fault.")
               + (f.note ? " " + f.note + "." : "") };
  }
  // A hang capture whose kernel never finished leads with its verdict and where the
  // warps are, never its top wait. Null otherwise.
  function hangLead(K) {
    if (K && K.fault && K.capture_mode !== "hang") return faultLead(K);
    const h = K && K.capture_mode === "hang" && K.hang;
    if (!h || !h.verdict || h.verdict === "completed") return null;
    const gs = Array.isArray(h.groups) ? h.groups.filter((g) => g && typeof g === "object") : [];
    const parts = gs.slice(0, 2).map((g) => plural(g.warps || 0, "warp") + " " + hangWhere(g, h, hangPc(K, g)));
    if (gs.length > 2) parts.push("+" + plural(gs.length - 2, "group"));
    const head = K.summary && typeof K.summary.headline === "string" ? K.summary.headline : "";
    if (h.verdict === "fault")
      return { verdict: "FAULTED", where: parts.join(" · "),
               tip: (head || "where each warp was when the kernel faulted")
                 + ". The kernel faulted; the stamps were read once, after the fault." };
    const verdict = String(h.verdict).toUpperCase();
    return { verdict, where: parts.join(" · "),
             tip: (head || verdict) + ". The kernel never finished: it ran past its "
               + (h.timeout_s != null ? h.timeout_s + " s " : "") + "watchdog and was stopped."
               + (h.live_reads ? " " + plural(h.live_reads, "live read") + " told stuck warps from spinning ones." : "") };
  }

  return { MAX_TARGETS, hoverTargets, perfettoTrace, PERF_MAX_EVENTS, ringWaits, coverage,
           unreadText, perPoint, medianTotal, pointStats, STATS, statOf, ZERO_CY, spread,
           plural, pluralNoun, topWaits, hostOnly, leadWait, ownWaits, overheadOf,
           shardHealth, HIT_MIN, waitCoverage, nearestBand, frameAt, spanAt, share4,
           rowFramesSpans, hangLabel, namedOrder, legendClasses, opOf, waiterOp, waitName,
           instructionRef, producerLine, SEVERITIES, warningGroups, kernelTime, waitStats, latencyOf,
           pointTag, shareTier, cardModel, cardText, pointText, scopeShort, nUnit,
           sassBlocks, spanPcs, eventName, summaryMarks, markIntervals, marksOf, marksCard,
           markLabel, markWhere, markSpan, warnProv, warnPids, pointWarnings,
           pointWarnText, hangPc, hangWhere, hangLead, faultLead };
})());
// ==== KTMODEL-END =========================================================
