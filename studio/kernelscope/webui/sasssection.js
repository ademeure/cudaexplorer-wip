"use strict";
// window.SassSection: on a long function, one with more SASS rows than /api/status long_function_rows
// (serve/long_function.py), the SASS pane selection is the section that the SM Latency Model, the Warp timeline and the SASS
// trace work on, because the serve refuses them on the whole function. A view-strip group, shown only on a long
// function, gives its row count, the selection, and a menu that selects the rows of one callee or, on a composed
// kernel, of one component. The pure half runs in node (tests/test_sasssection_ui.py).
(function () {
  const n = (x) => x.toLocaleString("en-US");
  // The serve's refusal (long_function.needs_section), built on the page so both say the same sentence.
  const needsSection = (subject, rows, most, feature) =>
    `${subject} has ${n(rows)} rows, more than ${n(most)}, so ${feature} needs a section of it`;
  // The flow idx of row i of a listing, null on a label: the row's own idx, else the flow's index map (sassflow.js).
  function idxOf(insns, i, M) {
    const ins = insns[i];
    if (!ins || ins.label != null) return null;
    if (Number.isInteger(ins.idx)) return ins.idx;
    return M && M.idxOf && M.idxOf[i] != null ? M.idxOf[i] : null;
  }
  // Rows r0..r1 of a listing, labels included as SassPick counts them -> [lo, hi) in flow idx, or null without an
  // instruction among them.
  function rangeOf(insns, [r0, r1], M) {
    let lo = null, hi = null;
    for (let i = r0; i <= r1; i++) {
      const k = idxOf(insns, i, M);
      if (k == null) continue;
      if (lo == null) lo = k;
      hi = k + 1;
    }
    return lo == null ? null : [lo, hi];
  }
  // The inverse: the listing's first and last rows inside [lo, hi) of flow idx, or null without one. A range's last
  // rows may be hidden padding (SassTail), so its ends need not be on screen.
  function rowsOf(insns, [lo, hi], M) {
    const inside = (ins, i) => { const k = idxOf(insns, i, M); return k != null && lo <= k && k < hi; };
    const first = insns.findIndex(inside);
    return first < 0 ? null : [first, insns.findLastIndex(inside)];
  }
  // [lo, hi) widened to whole blocks, as the SM Latency Model's section must be (listing_src.cut_section).
  function wholeBlocks(blocks, [lo, hi]) {
    const at = (k) => blocks.find((b) => b.first <= k && k <= b.last);
    const a = at(lo), b = at(hi - 1);
    return a && b ? [a.first, b.last + 1] : null;
  }
  // The main body, then one range per callee of flow.calls, each from its entry to the next callee's entry.
  function callees(flow) {
    const blocks = flow.blocks || [], rows = flow.rw.length;
    const firsts = [...new Set((flow.calls || []).map(([, b]) => (blocks[b] ? blocks[b].first : 0)))]
      .filter((k) => k > 0).sort((a, b) => a - b);
    const ends = firsts.concat([rows]);
    const name = (lo) => (blocks.find((b) => b.first === lo) || {}).label || "#" + (lo + 1);
    return [{ name: "main body", lo: 0, hi: ends[0] }]
      .concat(firsts.map((lo, k) => ({ name: name(lo), lo, hi: ends[k + 1] })));
  }
  // The callees grouped into the components of a composed kernel: kerneltools' composer names each function it copies
  // $<kernel>$<component>.<function> (compose/emit.py symbol) and copies a component's functions side by side, so the
  // callees in a row that name one component are that component, from its first callee's entry to the next one's.
  // A component is named by its cubin's file stem, which may hold dots, and a function by its symbol, which holds none,
  // so the component is everything before the last dot.
  // -> [{name, lo, hi, parts}], parts being its callees named by their own function. Any other callee is its own.
  function components(parts) {
    const out = [];
    for (const r of parts) {
      const m = /^\$[^$]+\$([^$]+)\.([^.$]+)$/.exec(r.name), last = out[out.length - 1];
      const part = { name: m ? m[2] : r.name, lo: r.lo, hi: r.hi };
      if (m && last && last.name === m[1] && last.hi === r.lo) {
        last.hi = r.hi;
        last.parts.push(part);
      } else out.push({ name: m ? m[1] : r.name, lo: r.lo, hi: r.hi, parts: [part] });
    }
    return out;
  }

  const logic = { needsSection, idxOf, rangeOf, rowsOf, wholeBlocks, callees, components };
  if (typeof module === "object" && module.exports) module.exports = logic;
  if (typeof window === "undefined") return;

  // ================================================================== the page
  // {rows, most, range, why} on a long function, else null. range is the selection in flow idx, [lo, hi), and null
  // with why saying so when the selection is not one range of instructions.
  function state() {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    const st = window.PanesBase && PanesBase.statusSync ? PanesBase.statusSync() : null;
    const most = st && Number.isInteger(st.long_function_rows) ? st.long_function_rows : 0;
    const flow = c && c.flow;
    if (!most || !flow || !Array.isArray(flow.rw) || flow.rw.length <= most) return null;
    const pick = window.SassPick && SassPick.picked ? SassPick.picked() : { ranges: [], insns: [] };
    // one row is a range too: a plain click pins it, and the SM Latency Model models its block (launchrules.js
    // captureRange keeps a capture from timing that row alone)
    const range = pick.ranges.length === 1 ? rangeOf(pick.insns, pick.ranges[0], c.insns === pick.insns ? c.M : null)
      : null;
    const why = range ? "" : pick.ranges.length > 1 ? "select one range of rows" : "no rows selected";
    return { rows: flow.rw.length, most, range, why };
  }

  const esc = (x) => PanesBase.esc(x);
  const rowsWord = (k) => n(k) + (k === 1 ? " row" : " rows");
  const span = ([lo, hi]) => `#${n(lo + 1)}..#${n(hi)} (${rowsWord(hi - lo)})`;
  let PAINTED = { key: "", flow: null };
  function paint() {
    const el = window.SassViewStrip && SassViewStrip.host("section");
    if (!el) return;
    const s = state(), c = s ? SassFlow.current() : null, flow = c && c.flow;
    const key = s ? [s.rows, s.most, s.range, s.why].join("|") : "";
    if (PAINTED.key === key && PAINTED.flow === flow) return;
    PAINTED = { key, flow };
    el.hidden = !s;
    el.innerHTML = "";
    if (s) {
      const over = s.range && s.range[1] - s.range[0] > s.most;
      const title = `This function has ${n(s.rows)} rows, more than ${n(s.most)}, so the SM Latency Model, the Warp ` +
        "timeline and the SASS trace work on the rows selected in the SASS pane, at most " + n(s.most) +
        " of them. The CUDA trace works on its own lines.";
      // a component of several callees is a group whose first item selects all of it; an item's value is its
      // range's index in ranges, so a kernel without components lists its callees as it always did
      const parts = callees(flow), groups = components(parts), grouped = groups.length < parts.length;
      const what = grouped ? "component" : "callee", ranges = [];
      const hint = grouped ? /* not a wait: the menu's placeholder. */ "component…"
        : /* not a wait: the menu's placeholder. */ "callee…";
      const item = (r, name) =>
        `<option value="${ranges.push(r) - 1}">${esc(name)} (${rowsWord(r.hi - r.lo)})</option>`;
      el.innerHTML = `<span class="svs-note${over ? " svs-note-bad" : ""}" title="${esc(title)}">${n(s.rows)} rows · ` +
        `section ${esc(s.range ? span(s.range) : s.why)}</span>` + (parts.length < 2 ? "" :
        `<select class="svs-callee" aria-label="select the rows of a ${what}">` +
        `<option value="">${hint}</option>` +
        groups.map((g) => g.parts.length < 2 ? item(g, g.name) :
          `<optgroup label="${esc(g.name)}">${item(g, "all of " + g.name)}` +
          g.parts.map((r) => item(r, r.name)).join("") + "</optgroup>").join("") +
        "</select>");
      const menu = el.querySelector(".svs-callee");
      if (menu) menu.onchange = () => {
        if (menu.value === "") return;
        const r = ranges[+menu.value], insns = SassPick.picked().insns, M = insns === c.insns ? c.M : null;
        menu.value = "";
        const rows = rowsOf(insns, [r.lo, r.hi], M);
        if (!rows) return;
        SassPick.select([rows]);
        // the callee's first row in view: rowFor paints it (a windowed list or a block card holds only the rows near
        // the view) and scrollIntoBand scrolls the pane to it, as ncusource.js does
        const row = window.Panes && Panes.rowFor ? Panes.rowFor("#sass", rows[0]) : null;
        if (row && Panes.scrollIntoBand) Panes.scrollIntoBand(document.getElementById("sassPane"), [row]);
      };
    }
    SassViewStrip.refresh();
  }
  document.addEventListener("kscope:sass-pick", paint);
  document.addEventListener("kscope:status", paint);
  if (window.RowWin && RowWin.onPaint) RowWin.onPaint((h) => { if (h && h.id === "sass") paint(); });

  window.SassSection = Object.assign({ state, paint }, logic);
})();
