"use strict";
// The pipeline view's SVG: the frame of sections built once per layout, then each cycle's chips placed into it.
(function () {
  const { F_CLASSB, F_WAIT_UNKNOWN, F_RREL_BOUND, F_LOWER, F_T_EST, F_WAIT_UNSEEN, F_UNREACHABLE,
    F_BELOW_CONTRACT, F_BELOW_OBSERVED, F_SWITCH, F_GUARD_OFF, guardOffWords, swCost, switchWords, HALVES,
    BUSY_BOXES_MAX, HALF_WORDS, partWords, CF_HIT, CF_ANYWAY, FILL_WORDS, neverWords, BF_FLAG, BF_HIT,
    BF_ANYWAY, BF_LATE, BF_SECOND, NO_BAR, FIXED_LANES, PORTS, UCOL, SHORT, subLabel, NO_PIPE, clamp, plural,
    sgn, fit, mk, txt, at, tip, lawTip, isHalf, occOf, colLayout, lowerBound, unitId, unit2Id,
    pipeShort, tbl, relNote, opName, regName, destsOf, colOf, isEst, rowNo, argsOf, guardOf,
    markOf, statusWords, tWords, contractEdges, edgeWords, belowWords, stat, col, wbRelease, rbRelease, sbIntervals,
    unitLabel, rowTip, unknownWaits, bankUnknown, bankCyc, bankWhyUnknown, bankTip, bankCls,
    lawsCut, pipeClassName } = window.SassPipeModel;
  // A server law note in plain words (sasspipe_model.js plainNote, through lawTip): "" when nothing but its source is left.
  const plain = (note) => lawTip("", null, note);
  // class B's words: the law's domains note in plain words, else what class B means
  function classBWords(R) {
    const n = plain(R.domains_note);
    return !n ? "class B: steered to the FMA side" : /^class B\b/i.test(n) ? n : "class B: " + n;
  }
  // the serve's reason for no bank model, without its list of the laws on hand
  const bankAbsent = (R) => lawsCut(R.bank_absent) || "";
  let E = null, svg = null, host = null;
  const WANT = { fe: 104, iss: 184, oc: 138, ex: 400, rs: 156 };
  const COMPACT_WANT = { fe: 104, iss: 168, oc: 130, ex: 358, rs: 148 };
  const COMPACT_GAP = 4;
  const STRIP = 22;
  const TL_PX = 7;                     // its user units per cycle
  const GAP = 16, PADX = 6;
  // The sections left to right. A pane too narrow for all of them drops RESULTS, the rightmost (rs = false).
  const SECTIONS = ["fe", "iss", "oc", "ex", "rs"];
  const sectionsOf = (rs) => rs === false ? SECTIONS.slice(0, -1) : SECTIONS;
  // The execute lanes' label column fits the longest lane label (.sp-lane-l: 9.5 units of a monospace font, 0.6 em a
  // character, fit's rule); EXECUTE widens by what it takes past 62, so the stage columns keep their width.
  const LAB_MIN = 62;
  // A lane's name on the drawing is the law's label without its parenthetical ("FMA heavy (sub-pipe A)" on sm_90a and
  // sm_100a is "FMA heavy"), whole in the 62-unit column at every arch, so EXECUTE never widens past the pane for
  // it; the whole label is the name's tip.
  const laneName = (m, id) => unitLabel(m, id).replace(/\s*\([^)]*\)\s*$/, "") || unitLabel(m, id);
  const laneLabW = () => LAB_MIN;
  const needWidth = (dense = false, more = 0, rs = true) => sectionsOf(rs).reduce((a, k) => a + (dense ? COMPACT_WANT : WANT)[k], 0) +
    more + (dense ? COMPACT_GAP : GAP) * (sectionsOf(rs).length - 1) + 2 * (dense ? 4 : PADX);
  function layout(W, H, dense = false, more = 0, rs = true) {
    const on = sectionsOf(rs).slice(), gap = dense ? COMPACT_GAP : GAP, pad = dense ? 4 : PADX;
    const extra = Math.max(0, W - needWidth(dense, more, rs));
    const w = Object.assign({}, dense ? COMPACT_WANT : WANT);
    w.ex += more;
    const gIss = Math.min(extra * 0.14, 60), gRs = rs ? Math.min(extra * 0.12, 50) : 0, gOc = Math.min(extra * 0.08, 30);
    w.iss += gIss; w.rs += gRs; w.oc += gOc;
    w.ex += extra - gIss - gRs - gOc;
    const x = {};
    let cx = pad;
    for (const k of on) { x[k] = cx; cx += w[k] + gap; }
    return { on, x, w, H, dense, pad, top: 20, bot: H - 6 - STRIP };
  }

  const sbText = (s) => (s.pending ? (s.unknown ? "?" : (s.bound ? "≤" : "") + s.until) : "free");
  // The scoreboard chips' grid and names hold for the whole frame, so moving the cycle never changes them and no
  // cycle draws a name over its value. They are chosen from the widest value this listing can show ("free", "?" or a
  // release cycle), measured in the drawing's own font, where a saved proportional font draws "1103" wider than
  // "free": three across named "SB0", else three across named "0" (the scoreboards heading says what they are), else
  // three rows of two named "SB0", else of two named "0".
  function sbGrid(m, w) {
    const values = new Set(["free"]);
    for (const ivs of sbIntervals(m)) for (const v of ivs)
      values.add(sbText({ pending: true, unknown: v.unknown, bound: v.bound, until: v.e }));
    // the widest of `texts`, measured, in user units; a hidden drawing measures 0, so it falls back to the monospace
    // advance
    const len = (texts, cls, em) => {
      const t = txt(svg, 0, -100, "", cls);
      let n = 0;
      for (const s of texts) { t.textContent = s; n = Math.max(n, t.getComputedTextLength() || s.length * em * 0.6); }
      t.remove();
      return n;
    };
    const vw = len(values, "sp-sb-v", 9);
    for (const [cols, long] of [[3, true], [3, false], [2, true], [2, false]]) {
      const name = (b) => (long ? "SB" + b : String(b));
      // a chip's room runs from its name's start to its value's end, with 3 units between them
      if (cols === 2 && !long || len([name(5)], "sp-sb-n", 8.5) + 3 + vw <= Math.floor((w - 16) / cols) - 13)
        return { cols, rows: 6 / cols, name };
    }
  }

  function buildFrame(m, L, W, H) {
    svg.textContent = "";
    const R = m.R;
    E = { kind: "full", L, cells: {} };
    const bg = mk("g", { class: "sp-frame" }, svg);
    const wires = mk("g", { class: "sp-wires" }, svg);
    const dyn = mk("g", { class: "sp-dyn" }, svg);
    E.dyn = dyn;
    E.layers = {};
    for (const k of ["fe", "ex", "xu", "fl", "wb", "iss", "ops"]) E.layers[k] = mk("g", { class: "sp-layer sp-layer-" + k }, dyn);
    E.chips = new Map();
    const box = (k, title, note) => {
      const x = L.x[k], w = L.w[k];
      mk("rect", { x: x + 0.5, y: 3.5, width: w - 1, height: H - 7, rx: 7, class: "sp-sec" }, bg);
      const t = txt(bg, x + 8, 15, title, "sp-sec-t");
      if (note) {
        const tw = title.length * 8.5 * 0.66 + 14;
        infoDot(bg, x + 8 + tw, 12, note);
      }
      return t;
    };
    const y0 = L.top + 4;
    if (L.on.includes("fe")) {
      box("fe", "COMING UP");
      const x = L.x.fe, sh = clamp(Math.floor((L.bot - y0 - 4) / m.D), 14, L.dense ? 22 : 24);
      // The label column fits +10 while each chip keeps room for its opcode and guard.
      const inset = 24, cw = L.w.fe - inset - (L.dense ? 18 : 12);
      E.fe = { x: x + inset, y: y0, sh, cw };
      for (let d = 1; d <= m.D; d++) {
        const yy = y0 + (d - 1) * sh;
        const lab = txt(bg, x + inset - 4, yy + sh / 2 + 3, "+" + d, "sp-slot-n" + (d === m.sample ? " sp-slot-g" : ""), { "text-anchor": "end" });
        tip(lab, `issues in ${plural(d, "cycle")}`);
        mk("rect", { x: x + inset + 0.5, y: yy + 1.5, width: cw - 1, height: sh - 3, rx: 3, class: "sp-slot" + (d === m.sample ? " sp-slot-gs" : "") }, bg);
      }
      if (m.sample != null && m.sample <= m.D) {
        // the guard is read here: the rows at +1 .. +sample have theirs sampled
        const bx = x + inset + cw + 5, ya = y0 + 2, yb = y0 + m.sample * sh - 2;
        mk("path", { d: `M${bx - 3} ${ya + 0.5}H${bx + 0.5}V${yb - 0.5}H${bx - 3}`, class: "sp-gbracket" }, bg);
        const P = R.predicate || {};
        infoDot(bg, L.dense ? x + L.w.fe - 9 : bx + 1, yb + 7, lawTip("Guard sampled here: " + P.sample_before_issue + " cycles before issue",
          P, (P.notes && P.notes.sample_before_issue) || P.sample_note), "sp-info-g");
        E.fe.gy = yb;
      }
    }
    if (L.on.includes("iss")) {
      box("iss", "ISSUE", lawTip("Issue", R.issue));
      const x = L.x.iss, w = L.w.iss;
      const cardH = L.dense ? 102 : 106;
      const card = mk("g", { class: "sp-card" }, svg);
      E.iss = { x, y: y0, w, h: cardH, g: card };
      mk("rect", { x: x + 6.5, y: y0 + 0.5, width: w - 13, height: cardH, rx: 6, class: "sp-card-bg" }, card);
      E.iss.bar = mk("rect", { x: x + 6.5, y: y0 + 0.5, width: 4, height: cardH, rx: 2, class: "sp-card-bar" }, card);
      E.iss.num = txt(card, x + 16, y0 + 17, "", "sp-card-num");
      E.iss.op = txt(card, x + 16, y0 + 18, "", "sp-card-op");
      E.iss.unit = txt(card, x + w - 12, y0 + 15, "", "sp-card-unit", { "text-anchor": "end" });
      E.iss.args = txt(card, x + 16, y0 + 34, "", "sp-card-args");
      E.iss.pills = mk("g", { class: "sp-pills" }, card);
      E.iss.dotsLab = txt(card, x + 16, y0 + 70, "wait", "sp-card-lab");
      E.iss.dots = [];
      for (let b = 0; b < 6; b++) {
        const g = mk("g", { class: "sp-sbd" }, card);
        mk("rect", { x: x + 44.5 + b * 16, y: y0 + 61.5, width: 12, height: 12, rx: 3 }, g);
        txt(g, x + 50.5 + b * 16, y0 + 70.5, String(b), "", { "text-anchor": "middle" });
        E.iss.dots.push(g);
      }
      E.iss.whyIcon = txt(card, x + 16, y0 + 92, "", "sp-card-whyk");
      E.iss.why = txt(card, x + 16, y0 + 92, "", "sp-card-why");
      E.iss.whyHit = mk("rect", { x: x + 12, y: y0 + 77, width: w - 24, height: cardH - 77, class: "sp-hitbox" }, card);
      E.iss.opsY = y0 + cardH + 14;
      E.iss.opsHead = txt(bg, x + 10, y0 + cardH + 13, "", "sp-sub sp-ops-h");
      E.iss.opsN = Math.max(0, Math.floor((L.bot - (y0 + cardH + 18)) / 15));
    }
    if (L.on.includes("oc")) {
      const B = R.bank;
      // the model's rules only: where a rule was measured is the law file's and the docs' (owner)
      const note = B ? "Register banks and the reuse cache"
        : (bankAbsent(R) ? "The bank model did not run: " + bankAbsent(R) : `No bank law for ${R.arch}`);
      box("oc", "COLLECTOR", note + (B && Array.isArray(R.bank_classes) ? "\n\nthe counts under even and odd (the bank column's 2+1): " +
        ((R.bank_notes || {}).column || "the register-file reads per bank parity, after the reuse cache") +
        "\n" + R.bank_classes.map((c) => `  ${c.colour || "uncoloured"}: ${c.case}`).join("\n") : ""));
      const x = L.x.oc, w = L.w.oc;
      const nb = B ? B.banks : 2;
      const colW = Math.floor((w - 30) / Math.min(nb, 2));
      E.oc = { x, y: y0, colW, nb, cells: [], cache: [], none: !B };
      const portStep = L.dense ? 19 : 21, portH = L.dense ? 16 : 18;
      const names = nb === 2 ? ["even", "odd"] : Array.from({ length: nb }, (_, b) => "bank " + b);
      const shown = Math.min(nb, 2);
      E.oc.cnt = [];
      for (let b = 0; b < shown; b++) {
        const cx = x + 22 + b * colW;
        txt(bg, cx + (colW - 4) / 2, y0 + 8, names[b], "sp-sub", { "text-anchor": "middle" });
        E.oc.cnt.push(txt(bg, cx + (colW - 4) / 2, y0 + 3 * portStep + 23, "", "sp-bk-n", { "text-anchor": "middle" }));
      }
      for (let p = 0; p < 3; p++) {
        txt(bg, x + 12, y0 + 25 + p * portStep + (L.dense ? 0 : 1), PORTS[p], "sp-port-l", { "text-anchor": "middle" });
        const row = [];
        for (let b = 0; b < shown; b++) {
          const cx = x + 22 + b * colW, cy = y0 + 13 + p * portStep;
          const g = mk("g", { class: "sp-cell" + (B ? "" : " sp-off") }, svg);
          mk("rect", { x: cx + 0.5, y: cy + 0.5, width: colW - 5, height: portH, rx: 3 }, g);
          const t = txt(g, cx + (colW - 4) / 2, cy + (L.dense ? 12 : 13), "", "", { "text-anchor": "middle" });
          row.push({ g, t });
        }
        E.oc.cells.push(row);
      }
      E.oc.conf = txt(svg, x + 12, y0 + 3 * portStep + 38, "", "sp-oc-conf");
      E.oc.noport = txt(svg, x + 12, y0 + 3 * portStep + 61, "", "sp-oc-np");
      const cy0 = y0 + (L.dense ? 130 : 139);
      if (!L.dense) {
        txt(bg, x + 10, cy0 - 4, "reuse cache", "sp-sub");
        for (let p = 0; p < 3; p++) {
          txt(bg, x + 12, cy0 + 12 + p * 18, PORTS[p], "sp-port-l", { "text-anchor": "middle" });
          const row = [];
          for (let b = 0; b < shown; b++) {
            const cx = x + 22 + b * colW, cy = cy0 + p * 18;
            const g = mk("g", { class: "sp-rc" + (B ? "" : " sp-off") }, svg);
            mk("rect", { x: cx + 0.5, y: cy + 0.5, width: colW - 5, height: 15, rx: 3 }, g);
            const t = txt(g, cx + (colW - 4) / 2, cy + 11.5, "", "", { "text-anchor": "middle" });
            row.push({ g, t });
          }
          E.oc.cache.push(row);
        }
      }
      if (!B) {
        const t = txt(bg, x + w / 2, cy0 + (L.dense ? 9 : 66), "", "sp-oc-none", { "text-anchor": "middle" });
        const words = bankAbsent(R) || `no bank law for ${R.arch}`;
        const cut = words.length * 5.4 > w - 12 ? words.lastIndexOf(" ", Math.floor((w - 12) / 5.4)) : -1;
        (cut > 0 ? [words.slice(0, cut), words.slice(cut + 1)] : [words]).forEach((part, k) => {
          const ts = mk("tspan", k ? { x: x + w / 2, dy: 11 } : null, t);
          ts.textContent = fit(part, w - 12, 9);
        });
        tip(t, bankAbsent(R) ? "The bank model did not run: " + bankAbsent(R) : `No bank law for ${R.arch}`);
      }
      else if (m.fill) {
        const fy = cy0 + (L.dense ? 0 : 57), lh = 11;
        E.oc.fill = { x: x + 8, y: fy, w: w - 16, lh, n: Math.max(1, Math.floor((L.bot - fy + 2) / lh)),
                      g: mk("g", { class: "sp-fill" }, svg) };
      }
    }
    if (L.on.includes("ex")) {
      const PM = R.pipe_map;
      box("ex", "EXECUTE", PM ? lawTip("Pipe map: which unit(s) each opcode takes and for how long" +
        (Array.isArray(PM.rules) && PM.rules.length ? "\n" + PM.rules.map((r) => `  ${pipeClassName(r.class)} · ${r.busy != null ? r.busy + " cy" : "cycles unknown"}` +
          (r.slots > 1 ? ` · ${r.slots} slots` : "")).join("\n") : ""), PM) : null);
      const x = L.x.ex, w = L.w.ex;
      const labW = laneLabW(m), gateW = 10;
      const sx = x + labW + gateW + 8;
      const laneH = L.dense ? 19 : 21, laneGap = L.dense ? 3 : 4;
      const cols = colLayout(m.xc, w - labW - gateW - 8 - 12).map((c) => Object.assign(c, { x: sx + c.off }));
      E.ex = { x, w, sx, laneH, laneGap, y: y0, lanes: {}, cols };
      const F = R.forward || {};
      for (const c of cols) {
        const h = txt(bg, c.x + (c.w - 3) / 2, 15, fit(c.label, c.w + 2, 8.5),
          "sp-stage-h" + (c.fwd || c.cross ? " sp-stage-hf" : ""), { "text-anchor": "middle", "data-col": c.k });
        tip(h, c.tip);
      }
      const U0 = R.units.find((u) => u && FIXED_LANES.includes(u.id) && (u.statuses || u.notes)) || {};
      const stn = plain(U0.notes && U0.notes.stages);
      const stTip = "Stage boxes = cycles after issue" + (stn ? ": " + stn : "");
      const lc0 = cols[cols.length - 1];
      infoDot(bg, lc0.x + lc0.w + 3, 12, lawTip(stTip + (F.same != null
        ? `\n\nForwarding: a result is usable in its own domain at +${F.same} (fwd), on the other pipe at +${F.cross} (cross-pipe).` : "") +
        (m.anyHalf ? "\n\n+0 / +1 on a 2-cycle per-SMSP row: " + HALF_WORDS : ""), F));
      FIXED_LANES.forEach((id, li) => {
        const yy = y0 + li * (laneH + laneGap);
        const k = m.uix[id], u = k != null ? R.units[k] : null;
        const lab = txt(bg, x + 8, yy + 14, fit(laneName(m, id), labW - 8, 9.5), "sp-lane-l", { style: `--u:var(${UCOL[id]})` });
        // a hover that only repeats the label it sits on says nothing, so a lane with no note and a whole name has none
        const words = lawTip(unitLabel(m, id), u);
        tip(lab, words === lab.textContent ? "" : words);
        const gate = mk("g", { class: "sp-gate" }, svg);
        mk("rect", { x: x + labW + 0.5, y: yy + 0.5, width: gateW, height: laneH - 1, rx: 2 }, gate);
        const fill = mk("rect", { x: x + labW + 0.5, y: yy + 0.5, width: gateW, height: laneH - 1, rx: 2, class: "sp-gate-f", style: `--u:var(${UCOL[id]})` }, gate);
        for (const c of cols)
          mk("rect", { x: c.x + 0.5, y: yy + 0.5, width: c.w - 3, height: laneH - 1, rx: 3, "data-col": c.k,
                       class: "sp-stage" + (c.fwd ? " sp-fwd" : "") + (c.cross ? " sp-cross" : "") }, bg);
        E.ex.lanes[id] = { y: yy, gate, fill };
        const lc = cols[cols.length - 1];
        if (id === "uniform" && R.fixed_overrides)
          infoDot(bg, lc.x + lc.w + 3, yy + laneH / 2, lawTip("Fixed-latency overrides: for a uniform consumer, then for every other consumer", R.fixed_overrides));
      });
      const xy = y0 + 4 * (laneH + laneGap) + 6;
      const xk = m.uix.xu, xu = xk != null ? R.units[xk] : null;
      const xl = txt(bg, x + 8, xy + 15, "XU", "sp-lane-l", { style: `--u:var(${UCOL.xu})` });
      tip(xl, lawTip(xu ? xu.label : "XU", xu));
      mk("rect", { x: x + labW + 0.5, y: xy + 0.5, width: w - labW - 10, height: 23, rx: 4, class: "sp-xu-lane" }, bg);
      E.ex.xu = { x: x + labW + 4, y: xy + 3, w: w - labW - 18, h: 18 };
      E.ex.xuIdle = txt(bg, x + labW + (w - labW - 10) / 2, xy + 15.5, "", "sp-idle-t", { "text-anchor": "middle" });
      const fy = xy + (L.dense ? 33 : 36);
      txt(bg, x + 8, fy, "IN FLIGHT", "sp-sec-t2");
      E.ex.flCount = txt(bg, x + 66, fy, "", "sp-sub");
      const rn = relNote(R);
      if (rn) infoDot(bg, x + w - 14, fy - 3, lawTip("Release times (issue to barrier release)", R.release || null, rn));
      E.ex.fl = { x: x + 6, y: fy + 6, w: w - 12, rowH: 16, n: Math.max(1, Math.floor((L.bot - fy - 8) / 16)) };
      // on the title line, left of the information mark: the rows fill the box to its bottom line
      E.ex.flMore = txt(bg, x + w - (rn ? 24 : 10), fy, "", "sp-sub sp-flmore", { "text-anchor": "end" });
    }
    if (L.on.includes("rs")) {
      box("rs", "RESULTS");
      const x = L.x.rs, w = L.w.rs;
      E.rs = { x, w, y: y0 };
      txt(bg, x + 10, y0 + 6, "writeback", "sp-sub");
      E.rs.wb = { x: x + 8, y: y0 + 11, w: w - 16, h: 18 };
      E.rs.wbNone = txt(bg, x + w / 2, y0 + 24, "", "sp-idle-t", { "text-anchor": "middle" });
      // the row holds two results; the heading line counts the rest, as IN FLIGHT counts its older rows
      E.rs.wbMore = txt(bg, x + w - 10, y0 + 6, "", "sp-sub sp-wbmore", { "text-anchor": "end" });
      // Compact omits the predicate file; its model still drives issue and writeback.
      E.rs.pred = [];
      const sb = sbGrid(m, w), sbRow = 21, sbTop = L.bot - sb.rows * sbRow + 2, sy = sbTop - 5;
      if (!L.dense) {
        const py = y0 + 46;
        const P = R.predicate || {};
        txt(bg, x + 10, py, "predicates", "sp-sub");
        if (R.predicate) infoDot(bg, x + 70, py - 3, lawTip(`Guard RAW ${P.guard} cycles, data ${P.data}; readable = producer issue + its latency; ` +
          `guard-readable = readable + ${P.sample_before_issue} (the guard is sampled before issue)`, P));
        // Nothing is ever drawn below the scoreboards' floor; the predicate file takes what is left.
        const pTop = py + 5, pAvail = Math.max(0, sy - 13 - pTop);
        const n = m.preds.length;
        let cols = 1, rows = n, ph = n ? Math.floor(pAvail / n) : 14;
        if (ph < 11 && n > 1) { cols = 2; rows = Math.ceil(n / 2); ph = Math.floor(pAvail / rows); }
        ph = Math.min(14, ph);
        const fitRows = ph >= 9 ? rows : Math.max(0, Math.floor(pAvail / 9));
        if (ph < 9) ph = 9;
        const nu = m.preds.filter((p) => p.u).length, np = n - nu;
        const split = cols === 2 && np <= fitRows && nu <= fitRows && np && nu;
        const colW = Math.floor((w - 16 - (cols - 1) * 6) / cols);
        E.rs.pred = [];
        let shown = 0;
        m.preds.forEach((p, k) => {
          const c = cols === 1 ? 0 : split ? (p.u ? 1 : 0) : Math.floor(k / rows);
          const r = cols === 1 ? k : split ? (p.u ? k - np : k) : k % rows;
          if (r >= fitRows) { E.rs.pred.push(null); return; }
          shown++;
          const cx = x + 8 + c * (colW + 6), yy = pTop + r * ph;
          const g = mk("g", { class: "sp-pr" }, svg);
          mk("rect", { x: cx, y: yy, width: colW, height: ph - 1, rx: 2, class: "sp-pr-bg" }, g);
          mk("circle", { cx: cx + 6, cy: yy + ph / 2 - 0.5, r: 2.6, class: "sp-pr-dot" }, g);
          txt(g, cx + 12, yy + ph - 3.5, p.name, "sp-pr-n");
          const nameW = p.name.length * 5.4 + 16;
          const t = txt(g, cx + colW - 3, yy + ph - 3.5, "", "sp-pr-v", { "text-anchor": "end" });
          E.rs.pred.push({ g, t, maxW: colW - nameW - 4 });
        });
        if (shown < n) txt(bg, x + w - 10, py, `+${n - shown}`, "sp-sub", { "text-anchor": "end" });
      }
      txt(bg, x + 10, sy, "scoreboards", "sp-sub");
      E.rs.sb = [];
      const cw = Math.floor((w - 16) / sb.cols);
      for (let b = 0; b < 6; b++) {
        const cx = x + 8 + (b % sb.cols) * cw, cy = sbTop + Math.floor(b / sb.cols) * sbRow;
        const g = mk("g", { class: "sp-sb" }, svg);
        mk("rect", { x: cx + 0.5, y: cy + 0.5, width: cw - 4, height: 18, rx: 3 }, g);
        txt(g, cx + 5, cy + 12.5, sb.name(b), "sp-sb-n");
        const t = txt(g, cx + cw - 8, cy + 12.5, "", "sp-sb-v", { "text-anchor": "end" });
        E.rs.sb.push({ g, t });
      }
    }
    const wy = y0 + 18;
    const seq = L.on.filter((k) => k !== "rs");
    for (let a = 0; a + 1 < seq.length; a++) {
      const x1 = L.x[seq[a]] + L.w[seq[a]] - 2, x2 = L.x[seq[a + 1]] + 2;
      const yy = seq[a] === "fe" && E.fe ? E.fe.y + E.fe.sh / 2 : wy;
      const yy2 = seq[a + 1] === "ex" ? y0 + 10 : wy;
      mk("path", { d: `M${x1} ${yy}C${x1 + 8} ${yy} ${x2 - 8} ${yy2} ${x2 - 3} ${yy2}`, class: "sp-wire" }, wires);
      mk("path", { d: `M${x2 - 6} ${yy2 - 3}l4 3l-4 3`, class: "sp-wire-h" }, wires);
    }
    if (L.on.includes("rs") && L.on.includes("ex")) {
      const x1 = L.x.ex + L.w.ex - 2, x2 = L.x.rs + 2, yy = y0 + 10;
      mk("path", { d: `M${x1} ${yy}H${x2 - 3}`, class: "sp-wire" }, wires);
      mk("path", { d: `M${x2 - 6} ${yy - 3}l4 3l-4 3`, class: "sp-wire-h" }, wires);
    }
    {
      const x0 = L.pad, x1 = W - L.pad, y = H - STRIP + 1, h = STRIP - 5, cx = Math.round((x0 + x1) / 2);
      mk("rect", { x: x0 + 0.5, y: y + 0.5, width: x1 - x0 - 1, height: h, rx: 5, class: "sp-tl-bg" }, bg);
      const clip = mk("clipPath", { id: "sp-tl-clip" }, bg);
      mk("rect", { x: x0 + 1, y, width: x1 - x0 - 2, height: h + 1, rx: 5 }, clip);
      const port = mk("g", { "clip-path": "url(#sp-tl-clip)", class: "sp-tl-port" }, dyn);
      const move = mk("g", { class: "sp-tl-move" }, port);
      mk("path", { d: `M${cx + 0.5} ${y - 1}v${h + 3}`, class: "sp-tl-cur" }, dyn);
      mk("path", { d: `M${cx - 3.5} ${y - 1}h8l-4 4z`, class: "sp-tl-curh" }, dyn);
      E.tl = { x0, x1, y, h, cx, move, half: Math.ceil((x1 - x0) / 2 / TL_PX) + 4 };
      E.tlHit = mk("rect", { x: x0, y, width: x1 - x0, height: h, class: "sp-tl-hit" }, bg);
    }
    svg.appendChild(dyn);
  }
  function infoDot(parent, x, y, tipText, cls) {
    // Named by its words: a screen reader said "i".
    const g = mk("g", { class: "sp-info" + (cls ? " " + cls : ""), tabindex: "0", role: "img",
                        "aria-label": String(tipText || "").split("\n")[0] || "about this section" }, parent);
    mk("circle", { cx: x, cy: y, r: 5.5 }, g);
    txt(g, x, y + 3, "i", "", { "text-anchor": "middle" });
    tip(g, tipText);
    return g;
  }

  function chip(layer, key, x, y, build, upd) {
    let g = E.chips.get(key);
    if (!g || g.parentNode !== layer) {
      if (g) g.remove();
      g = mk("g", { class: "sp-chip sp-new" }, layer);
      g.style.transform = at(x, y);
      build(g);
      E.chips.set(key, g);
      g.addEventListener("animationend", () => g.classList.remove("sp-new"), { once: true });
    } else {
      g.style.transform = at(x, y);
    }
    g.__seen = PASS;
    if (upd) upd(g);
    return g;
  }
  let PASS = 0;
  function sweep() {
    for (const [k, g] of E.chips) {
      if (g.__seen === PASS) continue;
      E.chips.delete(k);
      g.classList.add("sp-leave");
      g.removeAttribute("data-idx");
      setTimeout(() => g.remove(), 170);
    }
  }
  function setChip(g, m, i, T, zone, extra) {
    g.setAttribute("data-idx", i);
    g.setAttribute("data-zone", zone);
    if (extra) for (const k in extra) {
      if (extra[k] == null) g.removeAttribute("data-" + k); else g.setAttribute("data-" + k, extra[k]);
    }
    g.style.setProperty("--u", colOf(m, i));
    g.classList.toggle("sp-est", isEst(m, i));
    g.classList.toggle("sp-unreach", !!(m.R.flags[i] & F_UNREACHABLE));
    tip(g, rowTip(m, i, T));
  }
  function smallChip(g, w, h) {
    g.__w = w; g.__h = h;
    mk("rect", { class: "sp-c-bg", x: 0.5, y: 0.5, width: w - 1, height: h - 1, rx: 3 }, g);
    mk("rect", { class: "sp-c-bar", x: 0.5, y: 0.5, width: 3, height: h - 1, rx: 1.5 }, g);
    txt(g, 7, h / 2 + 3.5, "", "sp-c-op");
    txt(g, w - 4, h / 2 + 3.5, "", "sp-c-d", { "text-anchor": "end" });
  }
  function sizeChip(g, w) {
    if (g.__w === w) return;
    g.__w = w;
    const bg = g.querySelector(".sp-c-bg"), d = g.querySelector(".sp-c-d");
    if (bg) bg.setAttribute("width", w - 1);
    if (d) d.setAttribute("x", w - 4);
    if (g.__badge) { g.__badge.remove(); g.__badge = null; }
  }
  function halfMark(g, h) {
    if (h == null) {
      if (g.__hm) { g.__hm.remove(); g.__hm = null; }
      if (g.__hb) { g.__hb.remove(); g.__hb = null; }
      g.classList.remove("sp-half");
      g.removeAttribute("data-half");
      return;
    }
    const H = g.__h || 18;
    if (!g.__hm) {
      const bg = g.querySelector(".sp-c-bg");
      g.__hb = mk("rect", { class: "sp-hb", x: 1, width: Math.max(1, (g.__w || 40) - 2), height: H / 2 - 1, rx: 2 });
      if (bg && bg.nextSibling) g.insertBefore(g.__hb, bg.nextSibling); else g.appendChild(g.__hb);
      g.__hm = mk("g", { class: "sp-hm" }, g);
      mk("rect", { x: 0.5, y: H / 2 + 0.5, width: 3.5, height: H / 2 - 1, rx: 1 }, g.__hm);
      mk("rect", { x: 0.5, y: 0.5, width: 3.5, height: H / 2 - 1, rx: 1 }, g.__hm);
    }
    g.__hb.setAttribute("y", h === 0 ? H / 2 : 1);
    g.__hb.setAttribute("width", Math.max(1, (g.__w || 40) - 2));
    const r = g.__hm.querySelectorAll("rect");
    r[0].classList.toggle("sp-on", h === 0);
    r[1].classList.toggle("sp-on", h === 1);
    g.classList.add("sp-half");
    g.setAttribute("data-half", HALVES[h]);
  }
  function partMark(g, m, i, p) {
    g.classList.toggle("sp-part", p != null);
    if (p == null) { g.removeAttribute("data-part"); g.removeAttribute("data-parts"); return; }
    g.setAttribute("data-part", p);
    g.setAttribute("data-parts", occOf(m, i));
  }
  function fillSmall(g, m, i, w, right, soft, fs) {
    const ts = g.querySelectorAll("text"), cw = (fs || 9.5) * 0.6;
    let r = right != null ? right : destsOf(m, i).slice(0, 1).map((k) => regName(m, k)).join("");
    const op = opName(m, i), need = Math.min(op.length, 7) * cw;
    if (r && w - 11 - (r.length * 5.4 + 6) < need && right == null) r = "";
    if (r && soft && w - 11 - (r.length * 5.4 + 6) < op.split(".")[0].length * cw) r = "";
    const rw = r ? r.length * 5.4 + 6 : 0;
    const room = w - 11 - rw, root = op.split(".")[0];
    ts[0].textContent = fit(op.length * cw > room && root.length * cw <= room ? root : op, room, fs || 9.5);
    ts[1].textContent = r;
  }

  function update(m, S, L) {
    PASS++;
    const R = m.R, T = S.T;
    if (E.fe) {
      const { x, y, sh, cw } = E.fe;
      for (const f of S.fe) {
        const guard = S.guard && S.guard.idx === f.idx ? S.guard : null;
        const g = chip(E.layers.fe, "f" + f.idx, x, y + (f.d - 1) * sh + 1, (g) => smallChip(g, cw, sh - 2), (g) => {
          setChip(g, m, f.idx, T, "fe", { slot: f.d });
          let right = null;
          if (guard) right = guardOf(m, f.idx) + (guard.ok === true ? " ✓" : guard.ok === false ? " ✗" : " ?");
          else if (R.pg[f.idx] >= 0) right = guardOf(m, f.idx);
          fillSmall(g, m, f.idx, cw, right);
          g.classList.toggle("sp-g-ok", !!(guard && guard.ok === true));
          g.classList.toggle("sp-g-no", !!(guard && guard.ok === false));
          if (guard) {
            const gw = guard.producer >= 0
              ? `guard ${guard.neg ? "!" : ""}${guard.reg} sampled now: ${rowNo(guard.producer)} ${opName(m, guard.producer)} ` +
                (guard.ready != null ? `makes it guard-ready for this row at cycle ${guard.ready}` +
                  (statusWords(guard.status) ? ` (${statusWords(guard.status)})` : "") + `, so it must be there by ${guard.need}: ` +
                  (guard.ok ? "it is" : "NOT yet") : "(readiness unknown)")
              : `guard ${guard.reg} sampled now: no earlier row writes it in this listing`;
            tip(g, gw + "\n\n" + rowTip(m, f.idx, T));
          }
        });
        g.classList.toggle("sp-guarded", R.pg[f.idx] >= 0);
      }
    }
    if (E.iss) paintIssue(m, S);
    if (E.oc) { paintCollector(m, S); paintFill(m, S); }
    if (E.ex) paintExecute(m, S);
    if (E.rs) paintResults(m, S);
    if (E.tl) paintStrip(m, S);
    sweep();
    if (host.crossKey() != null) host.paintCross();
  }

  function paintStrip(m, S) {
    const R = m.R, Tl = E.tl, T = S.T;
    Tl.move.style.transform = `translateX(${Tl.cx - T * TL_PX}px)`;
    const lo = lowerBound(m.tOrd, T - Tl.half), hi = lowerBound(m.tOrd, T + Tl.half + 1);
    for (let a = lo; a < hi; a++) {
      const j = m.ord[a];
      chip(Tl.move, "k" + j, R.t[j] * TL_PX, Tl.y + 2, (g) => {
        mk("rect", { class: "sp-tk", x: -1.5, y: 0, width: Math.max(3, Math.min(TL_PX - 1, 5)), height: 6, rx: 1.5 }, g);
      }, (g) => {
        setChip(g, m, j, T, "tick");
        g.classList.toggle("sp-now", j === S.issue);
        g.classList.toggle("sp-past", R.t[j] < T);
        g.classList.toggle("sp-lower", !!(R.flags[j] & F_LOWER));
        g.classList.toggle("sp-test", !!(R.flags[j] & F_T_EST));
        g.classList.toggle("sp-bc", !!(R.flags[j] & F_BELOW_CONTRACT));
        g.classList.toggle("sp-bo", !!(R.flags[j] & F_BELOW_OBSERVED));
      });
    }
    const c0 = Math.ceil((T - Tl.half) / 10) * 10;
    for (let c = c0; c <= T + Tl.half; c += 10) {
      chip(Tl.move, "c" + c, c * TL_PX, Tl.y, (g) => {
        mk("path", { class: "sp-tl-tick", d: `M0 ${Tl.h - 8}v6` }, g);
        txt(g, 2.5, Tl.h - 2, String(c), "sp-tl-n");
      });
    }
  }
  // The bound word first (the chip's ≥ ≤ ~ mark), then the law's reason for it in plain words when any is left.
  function boundNote(m, o, i) {
    const R = m.R, FN = (R.forward || {}).notes || {};
    const j = o.idx, words = [];
    const head = "ℹ " + (statusWords(o.status) || "an estimate");
    if (o.status !== "inferred") return head;
    const why = o.why != null && o.why >= 0 && Array.isArray(R.reasons) ? R.reasons[o.why] : null;
    // the predicate pairs note is the law's whole table, named by its fields: this edge's row is the cycle shown
    if (why === "pred_data_pairs") return head;
    if (why) words.push(plain((R.reason_notes || {})[why]));
    else {
      if ((R.flags[j] & F_CLASSB) || (R.flags[i] & F_CLASSB)) words.push(plain(FN.class_b_bound));
      if (/\.(64|WIDE|HI)\b/.test(opName(m, j) + " " + opName(m, i))) words.push(plain(FN.wide_bound));
      if (unitId(m, i) === "xu") words.push(plain(FN.to_xu));
    }
    const kept = words.filter(Boolean);
    return head + (kept.length ? "\n" + kept.join("\n\n") : "");
  }
  function paintIssue(m, S) {
    const R = m.R, I = E.iss, i = S.issue, T = S.T;
    const has = i != null;
    I.g.classList.toggle("sp-bubble", !has);
    I.g.classList.toggle("sp-unreach", has && !!(R.flags[i] & F_UNREACHABLE));
    I.g.style.setProperty("--u", has ? colOf(m, i) : "var(--muted)");
    if (has) {
      I.g.setAttribute("data-idx", i);
      I.g.setAttribute("data-zone", "issue");
    } else { I.g.removeAttribute("data-idx"); I.g.setAttribute("data-zone", "issue"); }
    const w = I.w;
    if (has) {
      I.num.textContent = rowNo(i);
      const nw = rowNo(i).length * 9 * 0.6 + 6;
      I.op.setAttribute("x", I.x + 16 + nw);
      const ul = pipeShort(m, i);
      I.unit.textContent = ul;
      I.unit.classList.toggle("sp-nopipe", ul === NO_PIPE);
      I.unit.classList.toggle("sp-fma-dual", ul.startsWith("fma-dual"));
      I.op.textContent = fit(guardOf(m, i) ? guardOf(m, i) + " " + opName(m, i) : opName(m, i), w - 32 - nw - ul.length * 5.5, 13.5);
      I.args.textContent = fit(argsOf(m, i), w - 30, 10);
      tip(I.g, rowTip(m, i, T));
    } else {
      I.num.textContent = "";
      I.op.setAttribute("x", I.x + 16);
      I.op.textContent = "no issue";
      I.unit.textContent = "";
      I.args.textContent = S.next != null ? fit(`next ${rowNo(S.next)} ${opName(m, S.next)} in ${R.t[S.next] - T}`, w - 30, 10) : "the walk has ended";
      tip(I.g, S.next != null ? `No row issues at cycle ${T}.\n\nNext:\n` + rowTip(m, S.next, T) : `No row issues at cycle ${T}.`);
    }
    I.pills.textContent = "";
    if (has) {
      const pills = [];
      if (R.flags[i] & F_UNREACHABLE) pills.push(["never runs", neverWords(m), "sp-pill-never"]);
      if (R.flags[i] & F_BELOW_OBSERVED) pills.push(["stale read", belowWords(m, i, "bo"), "sp-pill-bad"]);
      if (R.flags[i] & F_BELOW_CONTRACT) pills.push(["below NVIDIA", belowWords(m, i, "bc"), "sp-pill-warn"]);
      if (R.flags[i] & F_SWITCH) pills.push([swCost(R, i) >= 0 ? `switch ${swCost(R, i)} cy` : "switch ?",
        switchWords(m, i), swCost(R, i) >= 0 ? "sp-pill-warn" : "sp-pill-bad"]);
      if (R.flags[i] & F_GUARD_OFF) pills.push(["guard off", guardOffWords(m, i),
        (R.wb[i] !== NO_BAR && R.bw[i] < 0) || (R.rb[i] !== NO_BAR && R.br[i] < 0) ? "sp-pill-bad" : "sp-pill-warn"]);
      pills.push([`stall ${R.stall[i]}`, `stall ${R.stall[i]}: cycles before the next row may issue` + (R.stall[i] === 0 ? " (0: the next row may not issue before 1)" : ""), ""]);
      pills.push([`y${R.y[i]}`, R.y[i] ? "raw yield bit 1: keeps issuing this warp" : `raw yield bit 0` + (R.stall[i] === 1 && R.issue ? `: a stall-1 row costs ${R.issue.gap_stall1_y0} cycles` : ""), ""]);
      const rel = (v) => (v == null ? "at an unknown cycle" : `at cycle ${v}`);
      if (R.wb[i] !== NO_BAR) pills.push([`W:SB${R.wb[i]}`, `sets SB${R.wb[i]} (write barrier), clears ${rel(wbRelease(m, i))}`, "sp-pill-sb"]);
      if (R.rb[i] !== NO_BAR) pills.push([`R:SB${R.rb[i]}`, `sets SB${R.rb[i]} (read barrier), clears ` +
        ((R.flags[i] & F_RREL_BOUND) && rbRelease(m, i) != null ? `by cycle ${rbRelease(m, i)} at the latest (bounded by its write release)`
          : rel(rbRelease(m, i))), "sp-pill-sb"]);
      if (R.flags[i] & (F_WAIT_UNKNOWN | F_LOWER)) pills.push(["t ≥", tWords(m, i).find((w) => w.startsWith("≥")) ||
        "waits on a scoreboard with an unknown release: this issue cycle is a lower bound", "sp-pill-bad"]);
      if (R.flags[i] & F_T_EST) pills.push(["t ~", tWords(m, i).find((w) => w.startsWith("~")), "sp-pill-est"]);
      if (R.flags[i] & F_WAIT_UNSEEN) pills.push(["wait unseen", "issued too soon after its barrier's setter: " +
        "the wait does not see that barrier", "sp-pill-bad"]);
      const bc = bankCyc(R, i);
      if (bc == null) pills.push(["bank ?", `bank cycles unknown: ${bankWhyUnknown(R, i)}. Not 0: the walk ` +
        "charges these reads nothing it does not know, so the real cycles can only be later", "sp-pill-bad sp-pill-unk"]);
      else if (bc) pills.push([`+${bc} bank`, `${plural(bc, "bank-conflict cycle")} on its register reads`, "sp-pill-bad"]);
      if (R.flags[i] & F_CLASSB) pills.push(["steered", classBWords(R), "sp-pill-b"]);
      const sub = tbl(m, "sub", "subpipes", i), pmn = plain(R.pipe_map && R.pipe_map.note);
      if (sub) pills.push([subLabel(sub), `sub-pipe ${subLabel(sub)} of ${unitLabel(m, unitId(m, i))}` + (pmn ? "\n\n" + pmn : ""), "sp-pill-sub"]);
      if (unit2Id(m, i)) pills.push([`+${SHORT[unit2Id(m, i)] || unit2Id(m, i)}`, `holds ${unitLabel(m, unitId(m, i))} and ${unitLabel(m, unit2Id(m, i))} together`, "sp-pill-sub"]);
      let px = I.x + 16;
      for (const [label, t, cls] of pills) {
        const pw = label.length * 5.6 + 10;
        if (px + pw > I.x + w - 10) break;
        const g = mk("g", { class: "sp-pill " + cls }, I.pills);
        mk("rect", { x: px + 0.5, y: I.y + 42.5, width: pw, height: 13, rx: 6.5 }, g);
        txt(g, px + pw / 2 + 0.5, I.y + 52, label, "", { "text-anchor": "middle" });
        tip(g, t);
        px += pw + 4;
      }
    }
    const waitSb = S.why && S.why.kind === "barrier" ? S.why.sb : null;
    const unk = has ? unknownWaits(m, i) : [];
    for (let b = 0; b < 6; b++) {
      const on = has && !!(R.wait[i] >> b & 1);
      const g = I.dots[b];
      g.classList.toggle("sp-on", on);
      g.classList.toggle("sp-bind", on && waitSb === b);
      g.classList.toggle("sp-unk", on && unk.includes(b));
      tip(g, !has ? `SB${b}` : on ? `waits on SB${b}` + (unk.includes(b) ? ": release unknown" : "") +
        (waitSb === b ? " — the one that set this row's cycle" : "") : `does not wait on SB${b}`);
    }
    I.dotsLab.style.opacity = has ? "" : ".35";
    let why = has ? S.why : null;
    if (has && unk.length)
      why = { kind: "barrier", idx: null, text: unk.map((b) => `SB${b}`).join(", ") + ": release unknown (t ≥ " + T + ")" };
    if (has && (R.flags[i] & F_UNREACHABLE)) why = { kind: "never", idx: null, text: "never runs: placed one cycle a row, at no cost" };
    const icon = !why ? "" : { start: "▸", gap: "→", barrier: "◆", unit: "■", bank: "≡", never: "∅" }[why.kind] || "·";
    I.whyIcon.textContent = icon;
    // A reason longer than the card's line breaks at a space onto a second line, so a row number is never cut
    // ('held by #7…' for the reported case). Line 1 keeps its space, so the text reads whole.
    const wx = I.x + 16 + (icon ? 13 : 0), fs = parseFloat(getComputedStyle(I.why).fontSize) || 9.5;
    const n = Math.max(1, Math.floor((I.x + w - 12 - wx) / (fs * 0.6)));
    const brk = why && why.text.length > n ? why.text.lastIndexOf(" ", n - 1) : -1;
    const lines = !why ? [] : brk > 0 ? [why.text.slice(0, brk + 1), fit(why.text.slice(brk + 1), n * fs * 0.6, fs)]
      : [fit(why.text, n * fs * 0.6, fs)];
    const wy = I.y + (lines.length > 1 ? I.h - 16 : 92);
    I.whyIcon.setAttribute("y", wy);
    I.why.setAttribute("x", wx);
    I.why.setAttribute("y", wy);
    I.why.textContent = "";
    lines.forEach((t, k) => { mk("tspan", { x: wx, dy: k ? 11 : null }, I.why).textContent = t; });
    I.why.setAttribute("class", "sp-card-why sp-why-" + (why ? why.kind : "none"));
    tip(I.whyHit, why ? "Why it issued at cycle " + T + ": " + (why.long || why.text) + (why.idx != null ? "\n\n" + rowTip(m, why.idx, T) : "") : "");
    if (why && why.idx != null) I.whyHit.setAttribute("data-idx", why.idx); else I.whyHit.removeAttribute("data-idx");
    const L = E.layers.ops;
    // A docked box holds fewer rows than a row may read (one at 1440x900), so it keeps the reads that were ready last,
    // the ones that held the issue, in read order, and the heading counts the rest; with no reads it says nothing.
    const late = S.ops.map((o, k) => [o.ready == null ? -Infinity : o.ready, k]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const keep = new Set(late.slice(0, I.opsN).map(([, k]) => k));
    const rows = S.ops.filter((_, k) => keep.has(k)), rest = S.ops.filter((_, k) => !keep.has(k));
    if (I.opsHead) {
      I.opsHead.textContent = !S.ops.length ? "" : rest.length ? `operands · +${rest.length} more` : "operands";
      tip(I.opsHead, rest.map((o) => `${o.name} ← ` + (o.idx != null ? `${rowNo(o.idx)} ${opName(m, o.idx)}, ready at ` +
        (o.ready != null ? markOf(o.status) + o.ready : "?") : "before this listing")).join("\n"));
    }
    const CE = new Map(has ? contractEdges(m, i).map((e) => [e.k, e]) : []);
    rows.forEach((o, k) => {
      const key = "o" + k;
      const y = I.opsY + k * 15;
      chip(L, key, I.x + 8, y, (g) => {
        mk("rect", { class: "sp-o-bg", x: 0.5, y: 0.5, width: I.w - 17, height: 13, rx: 3 }, g);
        txt(g, 5, 10, "", "sp-o-r");
        txt(g, 34, 10, "", "sp-o-p");
        txt(g, I.w - 30, 10, "", "sp-o-t", { "text-anchor": "end" });
        const inf = mk("g", { class: "sp-o-inf" }, g);
        mk("circle", { cx: I.w - 23, cy: 6.5, r: 4 }, inf);
        txt(inf, I.w - 23, 9, "i", "", { "text-anchor": "middle" });
      }, (g) => {
        const ts = g.querySelectorAll("text");
        ts[0].textContent = o.name;
        if (o.idx != null) {
          g.setAttribute("data-idx", o.idx);
          g.style.setProperty("--u", colOf(m, o.idx));
          const mark = markOf(o.status), soft = !!mark;
          ts[2].textContent = mark + (o.ready == null ? "?" : o.ready === T ? `${o.ready} now` : `${o.ready} (${sgn(o.ready - T)})`);
          // the producer takes the room the ready cycle leaves (both 9 units, 0.6 of that a character), never over it;
          // a cut that keeps under three letters of the opcode shows the row alone
          const who = `← ${rowNo(o.idx)}`, cut = fit(`${who} ${opName(m, o.idx)}`, I.w - 70 - ts[2].textContent.length * 5.4, 9);
          ts[1].textContent = cut.endsWith(/* not a wait: the cut's own end mark. */ "…") && cut.length < who.length + 5 ? who : cut;
          g.classList.toggle("sp-late", o.ready != null && o.ready > T);
          g.classList.toggle("sp-inf", soft);
          const ce = CE.get(o.k);
          g.classList.toggle("sp-bc", !!(ce && ce.bc));
          tip(g, `${o.name}: written by ${rowNo(o.idx)}; ready for this row at cycle ${o.ready != null ? o.ready : "?"}` +
            (ce ? "\n" + edgeWords(m, ce).join("\n") : "") +
            (soft ? "\n\n" + boundNote(m, o, i) : "") + "\n\n" + rowTip(m, o.idx, T));
        } else {
          g.removeAttribute("data-idx");
          g.style.setProperty("--u", "var(--muted)");
          ts[1].textContent = "← before this listing";
          ts[2].textContent = "";
          g.classList.remove("sp-late");
          g.classList.remove("sp-bc");
          tip(g, `${o.name}: no earlier row in this listing writes it`);
        }
        g.setAttribute("data-zone", "operand");
        g.setAttribute("data-reg", o.name);
      });
    });
  }

  function paintCollector(m, S) {
    const O = E.oc, R = m.R, oc = S.oc;
    const regN = (r) => "R" + r;
    for (const row of O.cells) for (const c of row) { c.t.textContent = ""; c.g.setAttribute("class", "sp-cell" + (O.none ? " sp-off" : "")); tip(c.g, ""); }
    for (const row of O.cache) for (const c of row) { c.t.textContent = ""; c.g.setAttribute("class", "sp-rc" + (O.none ? " sp-off" : "")); tip(c.g, ""); }
    O.conf.textContent = ""; O.noport.textContent = "";
    for (const t of O.cnt) t.textContent = "";
    if (!oc || oc.none) {
      if (O.none) O.conf.textContent = "";
      return;
    }
    const shown = Math.min(oc.nb, 2);
    for (let p = 0; p < 3; p++) for (let b = 0; b < shown; b++) {
      const v = oc.cache[p][b], c = O.cache[p] && O.cache[p][b];
      if (!c) continue;
      c.t.textContent = !oc.held ? "?" : v == null ? "" : regN(v.reg);
      if (v != null) c.g.classList.add("sp-held");
      tip(c.g, `reuse entry port ${PORTS[p]}, ${b === 0 && shown === 2 ? "even" : shown === 2 ? "odd" : "bank " + b} bank: ` +
        (!oc.held ? "unknown (the reply has no reuse entries)" : v == null ? "holds nothing for sure"
          : `holds ${regN(v.reg)}, set by ${rowNo(v.set)}` +
            (v.stale >= 0 ? `: the value from before ${rowNo(v.stale)} wrote ${regN(v.reg)}` : "")));
    }
    const noport = [];
    const off = Array.isArray(R.be) && S.issue != null && R.be[S.issue] < 0 && R.bo[S.issue] < 0;
    for (const o of off ? [] : oc.reads) {
      if (o.port < 0 || o.port > 2 || o.bank >= shown) {
        noport.push(regN(o.reg) + (o.flags & BF_LATE ? "·late" : ""));
        continue;
      }
      const c = O.cells[o.port][o.bank];
      const hit = !!(o.flags & BF_HIT);
      c.t.textContent = c.t.textContent ? c.t.textContent + " " + regN(o.reg) : regN(o.reg);
      c.g.classList.add(hit ? "sp-hit" : "sp-read");
      if (o.flags & BF_FLAG) c.g.classList.add("sp-flag");
      const words = [`${regN(o.reg)} through port ${PORTS[o.port]}, ${o.bank ? "odd" : "even"} bank`];
      if (hit && (o.flags & BF_ANYWAY)) words.push("a reuse hit on a yield row: the file is read anyway (the reuse value came too)");
      else if (hit) words.push("served by the reuse cache (no file read)");
      else words.push("read from the register file");
      if (o.flags & BF_FLAG) words.push(`.reuse: asks the reuse cache to keep ${regN(o.reg)}; the next row's cache shows whether it does`);
      if (o.flags & BF_SECOND) words.push("IMAD.WIDE's second half-row");
      tip(c.g, words.join("\n"));
      const rc = O.cache[o.port] && O.cache[o.port][o.bank];
      if (hit && rc) rc.g.classList.add("sp-hitc");
      if ((o.flags & BF_FLAG) && rc) {
        rc.g.classList.add("sp-set");
        rc.t.textContent = regN(o.reg);
        // whether the flag takes (a guard, a yield, a wide operand) is the model's: the next row's entries say
        tip(rc.g, rc.g.getAttribute("data-kstip") +
          `\nthis row's ${regN(o.reg)}.reuse asks to keep ${regN(o.reg)} here; the next row shows what the entry holds`);
      }
    }
    const i = S.issue, hasCol = Array.isArray(R.be) && i != null;
    const ev = hasCol ? R.bfe[i] : -1, ov = hasCol ? R.bfo[i] : -1;
    const words = hasCol ? bankTip(R, i) : "";
    if (shown === 2 && (ev >= 0 || ov >= 0))
      [[ev, R.bce[i]], [ov, R.bco[i]]].forEach(([v, c], b) => {
        O.cnt[b].textContent = v >= 0 ? String(v) : "";
        O.cnt[b].setAttribute("class", "sp-bk-n" + bankCls(R, c));
        tip(O.cnt[b], words);
      });
    const cost = oc.conf ? `the walk charges these reads ${plural(oc.conf, "cycle")}` +
      (Array.isArray(R.bhold) ? " (the operand collectors: what later rows waited for them)" : " (added to the gap)") : "";
    O.conf.textContent = "";
    let cls = "sp-oc-conf";
    if (hasCol && ev < 0 && ov < 0 && bankUnknown(R, i)) {
      O.conf.textContent = "bank reads unknown";
      cls += " sp-bad";
      tip(O.conf, words);
    } else if (hasCol && oc.reads.length && ev < 0 && ov < 0) {
      // two lines, as a bank class's case is: the collector column holds about 20 characters, and one line ran on
      // into EXECUTE
      mk("tspan", null, O.conf).textContent = "no bank column:";
      mk("tspan", { x: O.conf.getAttribute("x"), dy: 11 }, O.conf).textContent = "another read path";
      tip(O.conf, (R.bank_notes || {}).column || "");
    } else if (!hasCol || (ev < 0 && ov < 0)) {
      O.conf.textContent = !oc.reads.length ? "no register reads" : oc.conf ? `+${oc.conf} cy bank conflict` : "";
      tip(O.conf, cost);
    } else {
      const C = R.bank_classes[R.bcl[i]] || {};
      const x = O.conf.getAttribute("x");
      const head = mk("tspan", null, O.conf);
      head.textContent = C.id === "none" || !C.id ? "no conflict" : fit(C.colour || C.id, E.L.w.oc - 70, 9);
      if (oc.conf) {
        const c = mk("tspan", { class: "sp-bad" }, O.conf);
        c.textContent = ` · +${oc.conf} cy`;
      }
      if (C.id && C.id !== "none") {
        const ts = mk("tspan", { x, dy: 11 }, O.conf);
        ts.textContent = fit(C.case || "", E.L.w.oc - 20, 9);
      }
      cls += bankCls(R, R.bcl[i]);
      tip(O.conf, words + (cost ? "\n\n" + cost : ""));
    }
    O.conf.setAttribute("class", cls);
    O.noport.textContent = noport.length ? fit("no port: " + noport.join(" "), E.L.w.oc - 20, 9) : "";
    tip(O.noport, noport.length ? "Reads the schema puts on no reuse port (memory, XU, control forms): they read the file and never hit" : "");
  }

  // The cycles are the model's, as sent: nothing here derives one.
  function paintFill(m, S) {
    const F = E.oc && E.oc.fill;
    if (!F) return;
    F.g.textContent = "";
    const lines = [];
    for (const f of S.fill || []) for (const r of f.regs) lines.push({ f, r });
    if (!lines.length) {
      // the long words only where they fit the box (8.5 px text): at the full layout's width they ran past its edge
      const long = "collector fill: none at this cycle";
      const say = !E.L.dense && long.length * 8.5 * 0.6 <= F.w - 4 ? long : "no collector fill";
      const t = txt(F.g, F.x + 2, F.y + 8, say, "sp-fill-none");
      tip(t, FILL_WORDS);
      return;
    }
    const over = lines.length > F.n;
    const shown = lines.slice(0, over ? Math.max(1, F.n - 1) : F.n);
    const labW = 46;
    const avail = F.w - labW - 2;
    shown.forEach(({ f, r }, n) => {
      const y = F.y + n * F.lh, span = f.hi - f.lo + 1;
      const hit = r.src === CF_HIT;
      const g = mk("g", { class: "sp-fill-l" + (hit ? " sp-fill-hitl" : ""), "data-idx": f.idx,
                          "data-reg": regName(m, r.reg), "data-src": r.src }, F.g);
      const lab = txt(g, F.x + 2, y + 8, fit(`${regName(m, r.reg)} ${rowNo(f.idx)}`, labW - 4, 8.5), "sp-fill-n");
      const who = `${rowNo(f.idx)} ${opName(m, f.idx)}`;
      const how = hit ? "a reuse hit: no file read" : r.src === CF_ANYWAY
        ? "read from the file on a yield row (the reuse value came too)" : "read from the register file";
      tip(lab, `${regName(m, r.reg)} for ${who}: ` + (hit ? `needed at cycle ${r.b}, ${how}`
        : `collected at cycle ${r.a}, needed at cycle ${r.b} (${how})`) + "\n\n" + FILL_WORDS);
      const needTip = `${regName(m, r.reg)}: needed by ${who} at cycle ${r.b}` + (hit ? ` (${how})`
        : r.a < r.b ? ` (collected at ${r.a}, ${plural(r.b - r.a, "cycle")} early)` : "") +
        (r.src === CF_ANYWAY ? "; read from the file on a yield row, the reuse value came too" : "");
      const heldTip = (c) => `${regName(m, r.reg)}: in the operand collector at cycle ${c}, read at ${r.a} for ${who}, ` +
        `which needs it at ${r.b}`;
      const needCls = "sp-fill-b sp-fill-need" + (hit ? " sp-fill-hit" : "");
      if (span <= Math.floor(avail / 3)) {
        const bw = Math.min(10, avail / span);
        for (let c = r.a; c <= r.b; c++) {
          const need = c === r.b;
          const b = mk("rect", { x: F.x + labW + (c - f.lo) * bw + 0.5, y: y + 0.5, width: Math.max(1, bw - 1.5), height: 8, rx: 1.5,
                                 class: (need ? needCls : "sp-fill-b sp-fill-held") + (c === S.T ? " sp-now" : ""),
                                 "data-cycle": c }, g);
          tip(b, need ? needTip : heldTip(c));
        }
        return;
      }
      const sc = avail / span, x0 = F.x + labW;
      if (r.b > r.a) {
        const b = mk("rect", { x: x0 + (r.a - f.lo) * sc, y: y + 0.5, width: Math.max(1, (r.b - r.a) * sc), height: 8,
                               class: "sp-fill-b sp-fill-held sp-fill-run", "data-cycle": r.a, "data-until": r.b - 1 }, g);
        tip(b, heldTip(`${r.a}-${r.b - 1}`));
      }
      const b = mk("rect", { x: x0 + (r.b - f.lo) * sc, y: y + 0.5, width: Math.max(2, sc), height: 8,
                             class: needCls + (S.T === r.b ? " sp-now" : ""), "data-cycle": r.b }, g);
      tip(b, needTip);
      if (S.T >= r.a && S.T < r.b)
        mk("path", { class: "sp-fill-tick", d: `M${x0 + (S.T - f.lo + 0.5) * sc} ${y - 1}v11` }, g);
    });
    if (over) {
      const rest = lines.slice(shown.length);
      const t = txt(F.g, F.x + 2, F.y + shown.length * F.lh + 8, `+${rest.length} more`, "sp-fill-more");
      tip(t, rest.map(({ f, r }) => `${regName(m, r.reg)} ${rowNo(f.idx)}: ` +
        (r.src === CF_HIT ? `a reuse hit, needed at ${r.b}` : `${r.a} -> ${r.b}`)).join("\n"));
    }
  }

  function paintExecute(m, S) {
    const X = E.ex, R = m.R, T = S.T, C = X.cols, lastC = C[C.length - 1];
    const classB = classBWords(R);
    for (const id of FIXED_LANES) {
      const ln = S.lanes[id], el = X.lanes[id];
      const g = ln.gate;
      el.gate.classList.toggle("sp-busy", !!g);
      el.fill.style.transform = g ? `scaleY(${((g.k + 1) / R.busy[g.idx]).toFixed(3)})` : "scaleY(0)";
      tip(el.gate, g ? `${unitLabel(m, id)} input busy: ${rowNo(g.idx)} ${opName(m, g.idx)} holds it until cycle ${g.until} ` +
        `(${R.busy[g.idx]} cycles per warp-instruction; cycle ${g.k + 1} of ${R.busy[g.idx]})` +
        (isHalf(m, g.idx) ? `: lanes ${HALVES[Math.min(g.k, 1)]}\n${HALF_WORDS}` : "") : `${unitLabel(m, id)} input free`);
      if (g) el.gate.setAttribute("data-idx", g.idx); else el.gate.removeAttribute("data-idx");
      for (const s of ln.stages) {
        const i = s.idx, c = C[s.col];
        const key = "x" + i + (s.half === 1 ? "h" : s.part > 0 ? "p" + s.part : "") + (s.also ? "b" : "");
        chip(E.layers.ex, key, c.x + 1, el.y + 1, (g) => smallChip(g, c.w - 5, X.laneH - 3), (g) => {
          sizeChip(g, c.w - 5);
          setChip(g, m, i, T, "stage", { lane: id, stage: s.col, cycle: s.k, also: s.also ? 1 : 0, more: null });
          g.classList.toggle("sp-also", !!s.also);
          g.classList.remove("sp-narrow");
          halfMark(g, s.half);
          partMark(g, m, i, s.part);
          const sub = tbl(m, "sub", "subpipes", i);
          if (s.half != null) fillSmall(g, m, i, c.w - 5, HALVES[s.half], true);
          else if (s.part != null) fillSmall(g, m, i, c.w - 5, `${s.part + 1}/${occOf(m, i)}`, true);
          else fillSmall(g, m, i, c.w - 5, sub && c.w >= 62 ? sub : null);
          if (s.part != null) tip(g, `cycle ${s.part + 1} of ${occOf(m, i)} in +${s.col}` + (s.part > 0
            ? `, ${plural(s.part, "stage")} behind cycle 1 (in +${s.k})` : s.k >= 1 ? "" : `; cycle 2 enters next cycle`) +
            `: ${partWords(occOf(m, i), stat(m, col(m, "bst", i)))}\n\n` + rowTip(m, i, T));
          if (s.half != null) tip(g, `lanes ${HALVES[s.half]} in +${s.col}` + (s.half === 1
            ? `, one stage behind lanes 0-15 (in +${s.k})` : s.k >= 1 ? `, lanes 16-31 one stage behind (in +${s.k - 1})`
              : `; lanes 16-31 issue next cycle`) + `: ${HALF_WORDS}\n\n` + rowTip(m, i, T));
          // a stage's readiness is its own: lanes 16-31 reach +lat a cycle after lanes 0-15
          g.classList.toggle("sp-ready", R.lat[i] >= 0 && s.col >= R.lat[i]);
          g.classList.toggle("sp-xready", R.latx[i] >= 0 && s.col >= R.latx[i]);
          g.classList.toggle("sp-classb", !!(R.flags[i] & F_CLASSB));
          badge(g, R.flags[i] & F_CLASSB ? "B" : "", c.w - 5, classB);
        });
      }
      if (ln.cross.length) {
        // Several rows in the cross-pipe column at once are drawn side by side (the older on the right) so none vanishes
        // while it waits; more than two: the one crossing now (else the oldest) and the newest.
        const byRow = new Map();
        for (const o of ln.cross) {
          const rk = o.idx + (o.also ? "b" : "");
          if (!byRow.has(rk)) byRow.set(rk, []);
          byRow.get(rk).push(o);
        }
        const groups = [...byRow.values()].map((es) => ({ es, i: es[0].idx, now: es.some((o) => o.k === R.latx[o.idx]) }))
          .sort((a, b) => R.t[a.i] - R.t[b.i] || a.i - b.i);
        let shown = groups;
        if (groups.length > 2) {
          const cr = groups.find((G) => G.now) || groups[0];
          const nw = groups[groups.length - 1] !== cr ? groups[groups.length - 1] : groups[groups.length - 2];
          shown = groups.filter((G) => G === cr || G === nw);
        }
        const hidden = groups.filter((G) => !shown.includes(G));
        const W = lastC.w - 5, two = shown.length > 1, cw = two ? Math.floor((W - 2) / 2) : W;
        shown.forEach((G, si) => {
          const es = G.es.slice().sort((a, b) =>
            ((b.k === R.latx[b.idx]) - (a.k === R.latx[a.idx])) || a.k - b.k);
          const s = es[0], i = s.idx, k = s.k;
          const both = s.half != null && es.some((o) => o.half !== s.half);
          const parts = s.part != null ? es.map((o) => o.part) : [];
          const others = groups.filter((O) => O !== G && O.i !== i);
          const hkey = s.half === 1 && !both ? "h" : s.part > 0 && parts.length === 1 ? "p" + s.part : "";
          const x = lastC.x + 1 + (two && si === 0 ? cw + 2 : 0);
          chip(E.layers.ex, "x" + i + hkey + (s.also ? "b" : ""), x, el.y + 1, (g) => smallChip(g, cw, X.laneH - 3), (g) => {
            sizeChip(g, cw);
            setChip(g, m, i, T, "cross", { lane: id, stage: k, also: s.also ? 1 : 0, more: hidden.length || null });
            g.classList.toggle("sp-also", !!s.also);
            halfMark(g, s.half == null || both ? null : s.half);
            partMark(g, m, i, parts.length ? Math.min(...parts) : null);
            const pn = parts.length ? `${Math.min(...parts) + 1}${parts.length > 1 ? "-" + (Math.max(...parts) + 1) : ""}/${occOf(m, i)}` : "";
            const count = hidden.length && si === shown.length - 1 ? `+${hidden.length}` : "";
            const tag = count || [both ? "pair" : s.half != null ? HALVES[s.half] : pn || (k !== lastC.k ? "+" + k : "")]
              .filter(Boolean).join(" ");
            g.classList.toggle("sp-narrow", two);
            fillSmall(g, m, i, cw, tag || null, two && !count, two ? 8 : 9.5);
            g.classList.toggle("sp-ready", R.lat[i] >= 0 && k >= R.lat[i]);
            g.classList.toggle("sp-xready", R.latx[i] >= 0 && k >= R.latx[i]);
            if (others.length) tip(g, rowTip(m, i, T) + "\n\nalso in this column: " + others.map((O) => {
              const o = O.es.reduce((a, b) => (b.k > a.k ? b : a));
              return `${rowNo(O.i)} ${opName(m, O.i)} (+${o.k}; crosses at +${R.latx[O.i]})` + (shown.includes(O) ? "" : ", not drawn");
            }).join("; "));
            badge(g, R.flags[i] & F_CLASSB ? "B" : "", cw, classB);
          });
        });
      }
    }
    const XU = X.xu;
    X.xuIdle.textContent = S.xu.length ? "" : "idle";
    const xs = S.xu.slice(-2);
    const rowH = xs.length > 1 ? 8 : XU.h;
    xs.forEach((r, n) => {
      const span = Math.max(r.lat, r.busy, 1);
      const cw = XU.w / span;
      const y = XU.y + n * (rowH + 2);
      chip(E.layers.xu, "u" + r.idx + "_" + rowH, XU.x, y, (g) => {
        g.__segs = [];
        for (let s = 0; s < r.busy; s++) g.__segs.push(mk("rect", { class: "sp-xu-seg", x: s * cw + 0.5, y: 0.5, width: Math.max(1, cw - 1.5), height: rowH - 1, rx: 1.5 }, g));
        mk("rect", { class: "sp-xu-fl", x: r.busy * cw, y: rowH / 2 - 1, width: Math.max(0, (span - r.busy) * cw), height: 2 }, g);
        if (r.rrel >= 0) mk("path", { class: "sp-rr", d: `M${r.rrel * cw} -1v${rowH + 2}` }, g);
        mk("path", { class: "sp-rel", d: `M${span * cw - 1} -1v${rowH + 2}` }, g);
        g.__head = mk("rect", { class: "sp-phead", x: -1, y: -2, width: 2, height: rowH + 4, rx: 1 }, g);
        g.__lab = txt(g, 3, rowH / 2 + 3.5, "", "sp-xu-op");
      }, (g) => {
        setChip(g, m, r.idx, T, "xu", { k: r.k, phase: r.k < r.busy ? "dispatch" : "flight" });
        g.__segs.forEach((s, k) => s.classList.toggle("sp-on", k <= r.k));
        g.__head.style.transform = `translateX(${Math.round(Math.min(r.k + 1, span) * cw)}px)`;
        g.__lab.textContent = rowH >= 12 ? opName(m, r.idx) : "";
        g.__lab.setAttribute("x", r.busy * cw + 4);
        g.classList.toggle("sp-rrdone", r.rrel >= 0 && r.k >= r.rrel);
      });
    });
    const F = X.fl;
    const list = S.flight;
    const show = list.length > F.n ? list.slice(list.length - F.n) : list;
    X.flCount.textContent = list.length ? String(list.length) : "";
    X.flMore.textContent = list.length > show.length ? `+${list.length - show.length} older` : "";
    const tagW = 46, opW = Math.min(96, Math.max(64, Math.floor(F.w * 0.24))), remW = 34;
    const barX = tagW + opW + 6, barW = Math.max(30, F.w - barX - remW);
    show.forEach((r, n) => {
      const i = r.idx, span = Math.max(r.end, r.held || 0, 1);
      const sc = barW / span;
      chip(E.layers.fl, "l" + i, F.x, F.y + n * F.rowH, (g) => {
        mk("rect", { class: "sp-f-bg", x: 0.5, y: 0.5, width: F.w - 1, height: F.rowH - 2, rx: 3 }, g);
        mk("rect", { class: "sp-f-tag", x: 2.5, y: 2.5, width: tagW - 4, height: F.rowH - 6, rx: 2 }, g);
        txt(g, tagW / 2, F.rowH / 2 + 2.5, "", "sp-f-tagt", { "text-anchor": "middle" });
        txt(g, tagW + 3, F.rowH / 2 + 3, "", "sp-f-op");
        mk("rect", { class: "sp-f-track", x: barX, y: F.rowH / 2 - 3, width: barW, height: 5, rx: 2.5 }, g);
        if (r.pair) {
          g.__fill = mk("rect", { class: "sp-f-fill", x: barX, y: F.rowH / 2, width: barW, height: 2.5, rx: 1.2 }, g);
          g.__fill2 = mk("rect", { class: "sp-f-fill sp-f-hi", x: barX, y: F.rowH / 2 - 3, width: barW, height: 2.5, rx: 1.2 }, g);
        } else
          g.__fill = mk("rect", { class: "sp-f-fill", x: barX, y: F.rowH / 2 - 3, width: barW, height: 5, rx: 2.5 }, g);
        if (r.rrel >= 0 && r.rrel <= span) mk("path", { class: "sp-rr", d: `M${barX + r.rrel * sc} ${F.rowH / 2 - 5}v9` }, g);
        const b = R.busy[i] > 0 ? R.busy[i] : 0, bs = Math.min(b, span);
        g.__bsegs = [];
        g.__bper = b > 0 && b <= BUSY_BOXES_MAX && sc >= 3;
        if (g.__bper)
          for (let c = 0; c < bs; c++)
            g.__bsegs.push(mk("rect", { class: "sp-f-busy", x: barX + c * sc + 0.25, y: F.rowH / 2 + 3, width: Math.max(1, sc - 0.75), height: 2.5, rx: 0.8 }, g));
        else if (b > 0)
          g.__bsegs.push(mk("rect", { class: "sp-f-busy sp-f-bspan", x: barX, y: F.rowH / 2 + 3, width: Math.max(1, bs * sc), height: 2.5, rx: 1.2 }, g));
        if (r.mma) {
          mk("path", { class: "sp-land", d: `M${barX + r.lat * sc} ${F.rowH / 2 - 5}v9` }, g);
          mk("path", { class: "sp-land", d: `M${barX + r.latx * sc - 1} ${F.rowH / 2 - 5}v9` }, g);
        }
        txt(g, F.w - 4, F.rowH / 2 + 3, "", "sp-f-rem", { "text-anchor": "end" });
      }, (g) => {
        setChip(g, m, i, T, "flight", { unit: r.unit || "none", k: r.k, end: r.end, progress: (r.k / span).toFixed(4),
                                        issue: r.issue ? "1" : "0", busy: R.busy[i] > 0 ? R.busy[i] : null,
                                        bboxes: g.__bsegs.length ? (g.__bper ? g.__bsegs.length : "span") : null });
        g.__bsegs.forEach((x, c) => x.classList.toggle("sp-on", g.__bper ? c <= r.k : r.k < R.busy[i]));
        const ts = g.querySelectorAll("text");
        const tag = pipeShort(m, i);
        ts[0].textContent = tag === NO_PIPE || tag.startsWith("no pipe") ? "none" : fit(tag, tagW - 4, 7.5);
        ts[1].textContent = fit(opName(m, i), opW - 6, 9.5);
        ts[2].textContent = r.pair && r.k === 0 ? HALVES[0] : r.issue ? (r.k === 0 ? "issue" : "held") :
          r.k >= r.end ? "held" : `${r.end - r.k} cy`;
        g.classList.toggle("sp-half", !!r.pair);
        if (r.pair) g.setAttribute("data-half", "pair"); else g.removeAttribute("data-half");
        g.__fill.style.transform = `scaleX(${(r.k / span).toFixed(4)})`;
        if (g.__fill2) g.__fill2.style.transform = `scaleX(${(Math.max(0, r.k - 1) / span).toFixed(4)})`;
        g.classList.toggle("sp-rrdone", r.rrel >= 0 && r.k >= r.rrel);
        tip(g, (r.pair ? (r.k === 0 ? `lanes 0-15 issue this cycle (+0), 16-31 the next: ${HALF_WORDS}\n\n`
          : `lanes 0-15 at +${r.k}, lanes 16-31 a cycle behind at +${r.k - 1}: ${HALF_WORDS}\n\n`) : "") +
          rowTip(m, i, T) + (r.issue ? `\nissues on ${tag === NO_PIPE ? "no known pipe (" + NO_PIPE + ")" : tag}: no result and no barrier to wait for` :
          r.k >= r.end ? `\n${R.lat[i] >= 0 ? "its write barrier" : "its read barrier"} cleared; it still holds its unit` :
          `\n${r.end - r.k} cycles to ${R.lat[i] >= 0 ? "its write barrier" : "its read barrier"}`) +
          (r.rrel >= 0 ? `; read barrier ${r.k >= r.rrel ? "cleared" : "at +" + r.rrel}` : "") +
          (r.mma ? `\nrow-half 0 lands at +${r.lat}, row-half 1 at +${r.latx}` : "") +
          (R.busy[i] > 0 ? `\nholds its unit ${plural(R.busy[i], "cycle")} (the boxes under the bar` +
            (g.__bper ? "" : ": one span, too many cycles for a box each") + `)` +
            (r.k < R.busy[i] ? `: cycle ${r.k + 1} of ${R.busy[i]}` : ": free again") : ""));
      });
    });
  }
  function badge(g, s, w, t) {
    let b = g.__badge;
    if (!s) { if (b) { b.remove(); g.__badge = null; } return; }
    if (!b) {
      b = g.__badge = mk("g", { class: "sp-badge" }, g);
      mk("rect", { x: w - 11, y: -4, width: 12, height: 10, rx: 3 }, b);
      txt(b, w - 5, 4, s, "", { "text-anchor": "middle" });
    }
    tip(b, t);
  }

  function paintResults(m, S) {
    const Q = E.rs, R = m.R, T = S.T;
    const wb = S.wb.slice(0, 2);
    Q.wbNone.textContent = S.wb.length ? "" : "—";
    const rest = S.wb.slice(2);
    Q.wbMore.textContent = rest.length ? `+${rest.length} more` : "";
    tip(Q.wbMore, rest.map((r) => `${r.regs.map((k) => regName(m, k)).join(" ")} ← ${rowNo(r.idx)} ${opName(m, r.idx)}`).join("\n"));
    // Two results share the row; one alone takes the room its registers need, up to the row, so 'R28 R29 R30 R31'
    // reads whole rather than cut at half the row beside empty room.
    const half = Math.floor((Q.wb.w - 4) / 2);
    const cw = wb.length !== 1 ? half
      : Math.min(Q.wb.w, Math.max(half, Math.ceil(wb[0].regs.map((k) => regName(m, k)).join(" ").length * 5.7) + 30));
    wb.forEach((r, n) => {
      chip(E.layers.wb, "w" + r.idx + r.kind, Q.wb.x + n * (cw + 4), Q.wb.y, (g) => smallChip(g, cw, Q.wb.h), (g) => {
        sizeChip(g, cw);
        setChip(g, m, r.idx, T, "wb", { kind: r.kind });
        const regs = r.regs.map((k) => regName(m, k));
        const ts = g.querySelectorAll("text");
        ts[0].textContent = fit(regs.join(" "), cw - 26, 9.5);
        ts[1].textContent = { same: "dom", cross: "x-dom", release: "SB", lo: "D0/1", hi: "D2/3",
                              pdata: "data", pguard: "guard" }[r.kind] || "";
        g.classList.add("sp-ready");
        tip(g, `${regs.join(", ")} usable from cycle ${T}: ` + ({ same: "in its forwarding domain", cross: "across forwarding domains",
          release: "the write barrier clears", lo: "row-half 0", hi: "row-half 1",
          pdata: "a predicate read as data", pguard: "a predicate read as a guard" }[r.kind]) +
          "\n\n" + rowTip(m, r.idx, T));
      });
    });
    S.pred.forEach((p, k) => {
      const c = Q.pred[k];
      if (!c) return;
      c.g.setAttribute("class", "sp-pr sp-pr-" + (p.idx == null ? "none" : p.state) + (p.mark ? " sp-bound" : ""));
      if (p.idx != null) {
        c.g.setAttribute("data-idx", p.idx);
        const full = `${rowNo(p.idx)} ${p.ready != null ? p.mark + p.ready : "?"}` + (p.guard != null ? ` g${p.guard}` : "");
        c.t.textContent = full.length * 5.1 <= c.maxW ? full : fit(full.replace(/^#\d+ /, ""), c.maxW, 8.5);
        const dataWhen = p.ready == null ? "?" : p.mark === "≥" ? `${p.ready} at the earliest`
          : p.mark === "≤" ? `${p.ready} at the latest` : p.mark ? `${p.ready}, an estimate` : String(p.ready);
        tip(c.g, `${p.name}: last written by ${rowNo(p.idx)} ${opName(m, p.idx)} (issue ${R.t[p.idx]})\n` +
          `readable as data from cycle ${dataWhen}` +
          (p.guard != null ? `\nas a guard from cycle ${p.guard} ` +
          `(sampled ${m.sample} cycles before issue)` : "") + `\nat cycle ${T}: ` +
          (p.state === "readable" && p.mark === "≥" ? "past the minimum for a data read (not a guarantee), too late for a guard sampled now"
            : { pending: "not written yet", readable: "readable as data, too late for a guard sampled now",
                guard: "readable, also as a guard", unknown: "latency unknown" }[p.state]));
      } else {
        c.g.removeAttribute("data-idx");
        c.t.textContent = "—";
        tip(c.g, `${p.name}: no row in this listing has written it by cycle ${T}`);
      }
    });
    S.sb.forEach((s, b) => {
      const c = Q.sb[b];
      const bind = S.issue != null && S.why && S.why.kind === "barrier" && S.why.sb === b;
      c.g.setAttribute("class", "sp-sb" + (s.pending ? " sp-pend" : "") + (bind ? " sp-bind" : "") +
        (s.pending && s.bound ? " sp-bound" : ""));
      c.t.textContent = sbText(s);
      if (s.pending) {
        c.g.setAttribute("data-idx", s.idx);
        tip(c.g, s.unknown
          ? `SB${b} pending: ${rowNo(s.idx)} ${opName(m, s.idx)}'s ${s.kind} barrier has no known release` +
            (s.until != null ? ` (cleared by cycle ${s.until}, when a row waiting on it issues)` : "")
          : s.bound
            ? `SB${b} pending: ${rowNo(s.idx)} ${opName(m, s.idx)}'s read barrier clears by cycle ${s.until} at the latest ` +
              `(${sgn(s.until - T)}), bounded by its write release`
            : `SB${b} pending: ${rowNo(s.idx)} ${opName(m, s.idx)}'s ${s.kind} barrier clears at cycle ${s.until} (${sgn(s.until - T)})`);
      } else {
        c.g.removeAttribute("data-idx");
        tip(c.g, `SB${b} free at cycle ${T}`);
      }
    });
  }

  window.SassPipeDraw = {
    TL_PX, LAB_MIN, laneLabW, needWidth, layout, buildFrame, update,
    attach(h) { host = h; svg = h.svg; },
    frame: () => E,
    setFrame(v) { E = v; },
  };
})();
