"use strict";
// window.SassPick: the SASS lines the person selects for the agent (docs/PAIR_LOOP.md "The person's SASS
// selection"): one row, a range
// or several ranges. A click selects its row (and pins it, as before), Shift+click extends the selection from the row
// clicked last to this one, and Ctrl+click (Cmd+click on a Mac) adds the row as a range of its own or takes it out.
// Escape in the SASS pane clears it. The rows are marked on every windowed paint (RowWin.onPaint), so a repaint keeps
// them, and the agent reads them in kscope-state.json (pairloop.js human_selection). A rebuild keeps each selected
// line the new listing still has at its place (the alignment SassDiff draws its diff with) and names the others as
// gone, so the agent knows which lines no longer exist. The pure half runs in node (tests/js_sasspick_logic.mjs).
(function () {
  // ------------------------------------------------------------------ ranges of row indices, sorted and merged
  function norm(ranges) {
    const rs = ranges.filter(r => r && r[0] <= r[1]).map(r => [r[0], r[1]]).sort((a, b) => a[0] - b[0]);
    const out = [];
    for (const r of rs) {
      const last = out[out.length - 1];
      if (last && r[0] <= last[1] + 1) last[1] = Math.max(last[1], r[1]);
      else out.push(r);
    }
    return out;
  }
  const has = (ranges, i) => ranges.some(r => r[0] <= i && i <= r[1]);
  function without(ranges, i) {
    const out = [];
    for (const [lo, hi] of ranges) {
      if (i < lo || i > hi) { out.push([lo, hi]); continue; }
      if (lo < i) out.push([lo, i - 1]);
      if (i < hi) out.push([i + 1, hi]);
    }
    return out;
  }
  // A click: {ranges, anchor, base} -> the next one. base is the selection a Shift+click extends from: the ranges as
  // they were at the last plain or Ctrl click, so a second Shift+click moves the range's end instead of adding one.
  function click(sel, i, mods) {
    sel = sel || { ranges: [], anchor: null, base: [] };
    mods = mods || {};
    if (mods.shift && sel.anchor != null) {
      const a = sel.anchor;
      return { ranges: norm(sel.base.concat([[Math.min(a, i), Math.max(a, i)]])), anchor: a, base: sel.base };
    }
    if (mods.add) {
      const ranges = has(sel.ranges, i) ? without(sel.ranges, i) : norm(sel.ranges.concat([[i, i]]));
      return { ranges, anchor: i, base: ranges };
    }
    return { ranges: [[i, i]], anchor: i, base: [] };
  }
  const rowsOf = (ranges) => ranges.flatMap(([lo, hi]) => Array.from({ length: hi - lo + 1 }, (_, k) => lo + k));

  // ------------------------------------------------------------------ what the agent reads
  const hex = (n) => "0x" + (n >>> 0).toString(16).padStart(4, "0");
  const isInsn = (ins) => !!ins && ins.label == null && ins.sass != null;
  // A line's facts: its address, its text and the source line it maps to, and the innermost inlined line where the
  // compiler inlined it. o.where and o.inlined name them as the SASS pane does ("file:line", app_lines.js rowSource
  // and inlineFrames), since an artifact's own line is the split build's; o.fileName names a file as the agent does.
  const named = (w, o) => { const k = w.lastIndexOf(":");
                            return (o.fileName ? o.fileName(w.slice(0, k)) : w.slice(0, k)) + w.slice(k); };
  function lineOf(ins, o) {
    o = o || {};
    const out = { pc: hex(ins.addr || 0), sass: String(ins.sass) };
    const w = o.where ? o.where(ins) : (ins.file != null && ins.line != null ? ins.file + ":" + ins.line : null);
    if (w && !/:\?$/.test(w)) out.src = named(w, o);
    const d = o.inlined ? o.inlined(ins)
      : (ins.deep_file != null && ins.deep_line != null ? ins.deep_file + ":" + ins.deep_line : null);
    if (d && !/:\?$/.test(d)) out.inlined_from = named(d, o);
    return out;
  }
  const LINES_MAX = 256;
  // The selection as the agent reads it: each range's first and last address and its lines, in order; past LINES_MAX
  // lines the rest are counted (lines_omitted) and get ["selection"] writes them whole. null when nothing is selected.
  function describe(insns, sel, opts) {
    opts = opts || {};
    const max = opts.max == null ? LINES_MAX : opts.max;
    const ranges = [];
    let n = 0, omitted = 0;
    for (const [lo, hi] of (sel && sel.ranges) || []) {
      const lines = [];
      let first = null, last = null;
      for (let i = lo; i <= hi; i++) {
        const ins = insns[i];
        if (!isInsn(ins)) continue;
        if (!first) first = ins;
        last = ins;
        if (n < max) lines.push(lineOf(ins, opts)); else omitted++;
        n++;
      }
      if (first) ranges.push({ from: hex(first.addr || 0), to: hex(last.addr || 0), lines });
    }
    const gone = (sel && sel.gone) || [];
    if (!ranges.length && !gone.length) return null;
    const out = { function: opts.function || null, ranges, lines: n };
    if (omitted) out.lines_omitted = omitted;
    if (gone.length) out.gone = gone.slice();
    return out;
  }

  // ------------------------------------------------------------------ a rebuild
  // The selected lines of the old listing in the new one: a line stays where the alignment of the two listings' texts
  // pairs it (lcs: SassDiff.lcsPairs, a Myers diff), and every other selected line is gone, with its old facts. So a
  // line the rebuild left as it was stays selected wherever it moved, and a line whose text changed is gone, with
  // the facts the agent last read for it (sel.facts, by old row), since the new build names its source lines anew.
  function carry(oldInsns, newInsns, sel, lcs, opts) {
    const idxA = [], idxB = [], a = [], b = [];
    oldInsns.forEach((ins, i) => { if (isInsn(ins)) { idxA.push(i); a.push(String(ins.sass)); } });
    newInsns.forEach((ins, i) => { if (isInsn(ins)) { idxB.push(i); b.push(String(ins.sass)); } });
    const to = new Map();
    for (const [x, y] of lcs(a, b)) to.set(idxA[x], idxB[y]);
    const kept = [], gone = ((sel && sel.gone) || []).slice();
    for (const i of rowsOf((sel && sel.ranges) || [])) {
      if (!isInsn(oldInsns[i])) continue;
      if (to.has(i)) kept.push(to.get(i));
      else gone.push((sel.facts && sel.facts[i]) || lineOf(oldInsns[i], opts));
    }
    // Kept rows with only labels between them stay one range. Carry the Shift base separately so the next
    // Shift+click can still move the range's end backwards after a rebuild.
    function rangesOf(rows) {
      rows.sort((x, y) => x - y);
      const ranges = [];
      for (const i of rows) {
        const last = ranges[ranges.length - 1];
        let joins = !!last;
        for (let j = last ? last[1] + 1 : i; joins && j < i; j++) if (isInsn(newInsns[j])) joins = false;
        if (joins) last[1] = i; else ranges.push([i, i]);
      }
      return ranges;
    }
    const ranges = rangesOf(kept);
    const base = rangesOf(rowsOf((sel && sel.base) || []).filter(i => to.has(i)).map(i => to.get(i)));
    const anchor = sel && sel.anchor != null && to.has(sel.anchor) ? to.get(sel.anchor) : null;
    return { ranges, anchor, base, gone };
  }

  const logic = { norm, click, rowsOf, describe, carry, LINES_MAX };
  if (typeof module === "object" && module.exports) module.exports = { logic };
  if (typeof window === "undefined") return;

  // ================================================================== the page
  // SEL indexes INSNS, the listing it was made on (app.js sassInsns). DRAWN is the listing the SASS pane's rows show,
  // set at each windowed paint: a click or a mark goes through rows only while they show the listing SEL indexes.
  let SEL = { ranges: [], anchor: null, base: [], gone: [] };
  let INSNS = null, OWNER = null, DRAWN = null;
  const insnsNow = () => { try { return typeof sassInsns !== "undefined" && Array.isArray(sassInsns) ? sassInsns : null; }
                           catch (e) { return null; } };
  // the kernel and function on screen: a selection is one function's
  const ownerNow = () => { try { return (typeof DATA !== "undefined" && DATA ? DATA.kernel || "" : "") + "/" +
                                        (typeof FUNC !== "undefined" ? FUNC || "" : ""); } catch (e) { return null; } };
  const empty = () => !SEL.ranges.length && !SEL.gone.length;
  // The listing changed under the selection: a rebuild of the same function carries it, another function starts empty.
  const none = () => ({ ranges: [], anchor: null, base: [], gone: [] });
  // true when that changed the selection
  function sync() {
    const now = insnsNow();
    if (now === INSNS) return false;
    const owner = ownerNow(), had = !empty();
    // without the alignment every selected line is named gone, never kept at an index of another listing
    const lcs = window.SassDiff && SassDiff.lcsPairs ? SassDiff.lcsPairs : () => [];
    if (owner !== OWNER) SEL = none();
    else if (had) SEL = carry(INSNS || [], now || [], SEL, lcs);
    INSNS = now; OWNER = owner;
    return had;
  }
  function changed() {
    paint();
    document.dispatchEvent(new CustomEvent("kscope:sass-pick"));
  }
  const host = () => document.getElementById("sass");
  // A held or waiting pane (app_sass.js holdSass) still shows the listing before a rebuild: its rows are not the
  // listing sassInsns names, so nothing is marked on them until the draw that ends the hold.
  const held = () => { const p = document.getElementById("sassPane");
                       return !!p && (p.classList.contains("sass-held") || p.classList.contains("sass-wait")); };
  function paint() {
    sync();
    const h = host();
    if (!h || held()) return;
    const on = DRAWN === INSNS ? SEL.ranges : [];
    h.querySelectorAll(".row[data-i]").forEach((r) => {
      const i = +r.dataset.i, want = on.some(([lo, hi]) => lo <= i && i <= hi);
      if (r.classList.contains("sass-pick") !== want) r.classList.toggle("sass-pick", want);
    });
  }
  if (window.RowWin && RowWin.onPaint)
    RowWin.onPaint((h) => {
      if (!h || h.id !== "sass") return;
      const moved = sync();
      if (!held()) DRAWN = insnsNow();
      paint();
      if (moved) document.dispatchEvent(new CustomEvent("kscope:sass-pick"));
    });
  // An instruction row of the listing SEL indexes, or null; controls and links in a row stay theirs.
  function rowOf(target) {
    const t = target instanceof Element ? target : null;
    if (!t || t.closest("button, select, input, textarea, a, summary")) return null;
    // a scoreboard chip (sbfocus.js) and a timeline-mark cell (sassmarks.js, its cut tag aside) take their own
    // clicks and never pin the row, so they leave the selection with the pinned row as well
    if (t.closest(".cg > [data-sbt]") || (t.closest(".sc-mark[data-mk]") && !t.closest(".mk-tag"))) return null;
    const r = t.closest("#sass .row[data-i]");
    if (!r) return null;
    sync();
    const i = +r.dataset.i;
    return DRAWN === INSNS && INSNS && isInsn(INSNS[i]) ? i : null;
  }
  // Resolve source lines as the SASS pane does, retaining the full tab path for the watcher's folder mapping.
  const sourceLabel = (f) => frameLabel(f.source ? Object.assign({}, f, { file: f.source.path }) : f);
  const whereOf = (ins) => {
    try {
      if (ins.file == null || ins.line == null || typeof sourceFrame !== "function") return null;
      return sourceLabel(sourceFrame({ file: ins.file, line: ins.line, src_line: ins.src_line, part: ins.part }));
    } catch (e) { return null; }
  };
  const inlinedOf = (ins) => { try { const f = typeof inlineFrames === "function" ? inlineFrames(ins) : [];
                                     return f.length && typeof frameLabel === "function" ? sourceLabel(f[0]) : null; }
                               catch (e) { return null; } };
  const addKey = (e) => (/Mac|iPhone|iPad/.test(navigator.platform || "") ? e.metaKey : e.ctrlKey);
  // Shift+click would extend the page's text selection too: the row selection is the one that moves.
  document.addEventListener("mousedown", (e) => {
    if (e.button === 0 && e.shiftKey && rowOf(e.target) != null) e.preventDefault();
  }, true);
  // In the capture phase, before the pin's own click (panes_highlight.js): a Shift or Ctrl click changes the
  // selection only, so the pinned row and its highlights stay; a plain click selects its row and pins it as before.
  document.addEventListener("click", (e) => {
    const i = rowOf(e.target);
    if (i == null) return;
    const shift = e.shiftKey, add = addKey(e);
    if (shift || add) {
      e.stopPropagation(); e.preventDefault();
      SEL = Object.assign(click(SEL, i, { shift, add }), { gone: [] });
    } else {
      // a drag that selected text is no click on a row (the pin skips it too)
      const ts = window.getSelection && window.getSelection();
      if (ts && ts.type === "Range") return;
      // the pinned row clicked again unpins it, and takes the selection with it
      const only = SEL.ranges.length === 1 && SEL.ranges[0][0] === i && SEL.ranges[0][1] === i;
      SEL = only ? none() : Object.assign(click(null, i), { gone: [] });
    }
    changed();
  }, true);
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || empty() || e.defaultPrevented) return;
    const t = e.target instanceof Element ? e.target : null;
    if (t && t.closest("input, textarea, select, [contenteditable=true], .monaco-editor, dialog")) return;
    SEL = none();
    changed();
  });

  window.SassPick = {
    logic,
    // What the agent reads (pairloop.js human_selection): null when nothing is selected. opts: {max, fileName}.
    view: (opts) => {
      sync();
      const insns = INSNS || [];
      let fn = null;
      try { fn = typeof FUNC !== "undefined" ? FUNC || null : null; } catch (e) { fn = null; }
      const o = Object.assign({ function: fn, where: whereOf, inlined: inlinedOf }, opts || {});
      // the facts a rebuild names for a line it removes are the ones the agent read
      SEL.facts = {};
      for (const i of rowsOf(SEL.ranges)) if (isInsn(insns[i])) SEL.facts[i] = lineOf(insns[i], o);
      return describe(insns, SEL, o);
    },
    // Every row of the listing on screen as the agent reads it (pairloop.js get ["sass"]): each instruction's facts as a
    // selection names them, with its control word when opts.control(ins, k) gives one (k: its place among the
    // listing's instructions, which is flow.ctrl's index), and each label, in order. opts: {fileName, control}.
    listing: (opts) => {
      sync();
      const o = Object.assign({ where: whereOf, inlined: inlinedOf }, opts || {});
      const out = [];
      let k = 0;
      for (const ins of INSNS || []) {
        if (!ins) continue;
        if (ins.label != null) { out.push({ label: String(ins.label) }); continue; }
        const at = k++;
        if (!isInsn(ins)) continue;
        const line = lineOf(ins, o);
        const c = o.control ? o.control(ins, at) : null;
        if (Array.isArray(c)) line.ctrl = c.slice();
        out.push(line);
      }
      return out;
    },
    // the selected row ranges and the listing they index (sasssection.js reads them as a long function's section)
    picked: () => { sync(); return { ranges: SEL.ranges, insns: INSNS || [] }; },
    // tests and the agent's own pointing: select these row indices of the listing on screen
    select: (ranges) => { sync(); SEL = { ranges: norm(ranges || []), anchor: null, base: [], gone: [] }; changed(); },
    clear: () => { SEL = none(); changed(); },
  };
})();
