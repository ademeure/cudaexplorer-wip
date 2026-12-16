"use strict";
// The Warp timeline's reads of the capture on screen: the per-capture rankings and
// coverage the panel and the drawing share, and the info record every hover, pin and
// callback is built from (ktimeline.js wires one per widget).
//
// Each ranking is computed on first use and kept until adopt(), which setData calls
// for every capture: a cache never outlives the capture it was read from.
const KtQuery = {};
KtQuery.create = function (S) {
  const M = KtModel;
  let COV = null, TOPW = null, TOPWMAX = null, PERP = null, WCOV = null, PWARN = null;
  let CARD = null, NAMED = null, MARKRECS = null;
  // Keyed by what they index, so they need no reset: a 2101-point capture made a scan per lookup slow.
  let PTBYID = null, DATAPTS = null;

  function adopt() {
    COV = TOPW = TOPWMAX = PERP = WCOV = PWARN = null;
    CARD = NAMED = MARKRECS = null;
  }

  // Every control is a view setting re-rendered from the artifact in hand; a lifetime
  // capture has no waits to rank.
  const lifetimeOnly = () => S.DATA && S.DATA.capture_mode === "lifetime";
  const coverageOf = () => (COV || (COV = M.coverage(S.DATA)));
  const topWaitsOf = () => (S.STAT === "max"
    ? (TOPWMAX || (TOPWMAX = M.topWaits(S.DATA, 5, { by: "max" })))
    : (TOPW || (TOPW = M.topWaits(S.DATA, 5))));
  const perPointOf = () => (PERP || (PERP = M.perPoint(S.DATA)));
  const waitCovOf = () => (WCOV || (WCOV = M.waitCoverage(S.DATA, perPointOf())));
  const pointWarningsOf = () => (PWARN || (PWARN = M.pointWarnings(S.DATA)));
  // The headline card, as first drawn: a later statistic change keeps its ranking.
  const cardOf = () => (CARD || (CARD = M.cardModel(S.DATA, { topWaits: topWaitsOf(),
                                                             perPoint: perPointOf() })));
  const drawnCard = () => CARD;
  // Blocks, brackets and marks in reach order: what Shift+N/P steps through.
  const namedSteps = () => NAMED || (NAMED = S.DATA ? M.namedOrder(S.DATA, S.DOMS) : []);

  function pointById(pid) {
    const ps = S.MODEL ? S.MODEL.points : null;
    if (!ps) return null;
    if (!PTBYID || PTBYID.ps !== ps) PTBYID = { ps, m: new Map(ps.map((p) => [p.id, p])) };
    return PTBYID.m.get(pid) || null;
  }
  function dataPoints() {
    if (!DATAPTS || DATAPTS.data !== S.DATA)
      DATAPTS = { data: S.DATA, m: new Map((S.DATA ? M.pointsOf(S.DATA) : []).map((p) => [p.id, p])) };
    return DATAPTS.m;
  }
  // The drawn row of warp slot `warp`, or null.
  function rowOf(warp) {
    for (const g of S.MODEL.groups || []) {
      const row = g.rows.find((r) => r.slot === warp);
      if (row) return row;
    }
    return null;
  }
  // The first warp that fired `pid`, home firing preferred: the one every view draws.
  function homeMarkOf(pid) {
    for (const g of S.MODEL ? S.MODEL.groups : []) for (const r of g.rows) {
      const own = r.marks.filter((m) => m.pid === pid && m.fired);
      const mk = own.find((m) => m.it !== "first") || own[0];
      if (mk) return { warp: r.slot, it: mk.it };
    }
    return null;
  }

  // Every callback and detail line is built from this. `it` null takes the home firing.
  function infoOf(pid, warp, it, mark) {
    const pt = pointById(pid);
    if (!pt) return null;
    if (mark) return markInfo(pt, pid, warp, it, mark, markRec(mark));
    const row = rowOf(warp);
    const own = row ? row.marks.filter((m) => m.pid === pid) : [];
    // A named firing is that firing or nothing, never another of the same point.
    const mk = it != null ? (own.find((m) => (m.it || "") === String(it)) || null) : (own[0] || null);
    return { point: pt, pid, warp, row, mark: mk,
             pc: pt.pc == null ? null : String(pt.pc), i: pt.row == null ? null : pt.row,
             wait: mk && mk.w ? mk.w.wait : null, unfired: !!(mk && !mk.fired), it: mk ? (mk.it || "") : null,
             iteration: mk ? M.iterText(mk) : null, wi: wiOf(row), targets: M.hoverTargets(pt) };
  }
  const wiOf = (row) => (row && S.DATA && Array.isArray(S.DATA.warps)
    ? S.DATA.warps.indexOf(row.warp) : null);
  // A mark's info names its one SASS row, never the host point's producers; a mark has no
  // wait. A marks-lane flag (no warp, no row) is the mark over every drawn warp. `it` names
  // the firing as infoOf's does: that firing or nothing; null takes the row's first drawn one.
  function markInfo(pt, pid, warp, it, name, rec, flag) {
    const row = flag ? null : rowOf(warp);
    const tick = row ? M.shownTicks(row).find((t) => t.name === name
      && (it == null || t.it === String(it))) || null : null;
    const pc = rec && rec.pc ? rec.pc : pt.pc == null ? null : String(pt.pc);
    const i = rec && rec.row != null ? rec.row : pt.row == null ? null : pt.row;
    return { point: pt, pid, warp, row, mark: null, markName: name, tick, ...(flag ? { flag: true } : {}),
             markRec: rec, pc, i, wait: null,
             unfired: !flag && !(tick && tick.fired), it: tick ? tick.it : null, iteration: null,
             wi: wiOf(row),
             targets: { cls: "other", waiter: pc ? { pc, op: null, cls: "other" } : null, producers: [],
                        i: Number.isFinite(i) ? i : null } };
  }
  function flagInfo(name) {
    const m = M.marksOf(S.DATA).find((x) => x.name === name);
    return m ? markInfo(m.pt, m.pid, null, null, name, m.rec, true) : null;
  }
  function markRec(name) {
    if (!MARKRECS) MARKRECS = new Map(M.summaryMarks(S.DATA).map((r) => [r.kind + ":" + r.name, r]));
    return MARKRECS.get("mark:" + name) || null;
  }
  // The first known point's info with every known point's SASS targets merged, so each named row lights.
  function multiInfo(pids) {
    const known = pids.filter((p) => pointById(p));
    if (!known.length) return null;
    const info = infoOf(known[0], null, null);
    if (!info || known.length === 1) return info;
    const first = info.targets, seen = new Set(first.waiter ? [first.waiter.pc] : []), prods = [];
    const add = (q) => { if (q && q.pc != null && !seen.has(q.pc)) { seen.add(q.pc); prods.push(q); } };
    known.slice(1).map((p) => M.hoverTargets(pointById(p)))
      .forEach((t) => [t.waiter, ...t.producers].forEach(add));
    first.producers.forEach(add);
    info.targets = { cls: first.cls, waiter: first.waiter, producers: prods, i: first.i };
    info.pids = known;
    return info;
  }

  return { adopt, lifetimeOnly, coverageOf, topWaitsOf, perPointOf, waitCovOf, pointWarningsOf,
           cardOf, drawnCard, namedSteps, pointById, dataPoints, rowOf, homeMarkOf, infoOf, flagInfo,
           multiInfo };
};
