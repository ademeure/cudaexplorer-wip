"use strict";
// window.SrcLevels: the source pane's "all lineinfo levels" layer (src.allLevels, docs/LINEINFO_ATTRIBUTION.md). A row
// inside inlined calls carries a stack of source lines; every other join uses one line per row. This adds the rest:
// hovering any stack line lights the row, hovering a row lights its whole stack graded by level, and heat counts a row
// once per stack line. It also owns the heat lane's line totals in every mode (docs/SASS_HEAT.md). The reverse index is
// built once per row array and capped (CAP): past it a row still counts on its own line, only inlined frames drop, and
// every surface says so (truncated). app.js hands over its frame resolver through init(); editor marks go through
// SrcView's public decoration calls.
(function () {
  // Index entries, all files, all levels. A 190,152-row composed megakernel wants 720,828, which
  // took 36 MB of heap and 0.9 s in Node 24, so this cap holds about three of it.
  // Tests shrink it: _setCap.
  let CAP = 2000000;
  const SETTING = "src.allLevels";
  let H = null;                       // hooks from app.js (init)
  let on = false;
  let index = null;                   // {key, byLine, rows, entries, truncated, max}
  let direct = null;                  // {key, byLine, max}: primary lines only
  let curRow = null;                  // SASS row whose stack the editor shows
  let curLine = null;                 // editor line whose rows the SASS pane shows
  let curLineMode = null;             // "hover" (owns the highlight) | "augment"
  let curGutter = false;              // the current "hover" came from the heat lane
  let marks = null;                   // Panes.marks("levels")
  let sassRow = null;                 // Panes.rowIndex over #sass

  const lineKey = (path, line) => path + "\u0000" + line;
  const gradeCls = (level) => level <= 0 ? "l0" : level === 1 ? "l1" : "l2";

  // ------------------------------------------------------------ the index
  function build() {
    const rows = H.rows();
    if (index && index.key === rows) return index;
    const byLine = new Map(), rmap = new Map();
    let entries = 0, truncated = false, past = 0;
    for (let i = 0; i < rows.length; i++) {
      const ins = rows[i];
      if (!ins || ins.label != null) continue;
      const prim = (ins.file != null && ins.line != null) ? H.primary(ins) : null;
      const pk = (prim && prim.source && prim.shown != null)
        ? lineKey(prim.source.path, prim.shown) : null;
      const seen = new Map();         // line key -> deepest level that names it
      const stack = [];
      H.frames(ins).forEach((f, level) => {
        if (!f.source || f.shown == null) return;
        const k = lineKey(f.source.path, f.shown);
        if (seen.has(k)) return;
        seen.set(k, level);
        stack.push({ path: f.source.path, line: f.shown, level });
      });
      if (pk && !seen.has(pk)) {      // no chain: the primary line is the stack
        seen.set(pk, 0);
        stack.push({ path: prim.source.path, line: prim.shown, level: 0 });
      }
      if (!seen.size) continue;
      if (truncated || entries + seen.size > CAP) {
        // Past the cap the row keeps its own line, as with the levels off.
        truncated = true;
        if (pk) {
          let e = byLine.get(pk);
          if (!e) { e = { direct: [], via: [] }; byLine.set(pk, e); }
          e.direct.push(i);
          past += 1;
        }
        continue;
      }
      entries += seen.size;
      rmap.set(i, { stack, pk });
      seen.forEach((level, k) => {
        let e = byLine.get(k);
        if (!e) { e = { direct: [], via: [] }; byLine.set(k, e); }
        if (k === pk) e.direct.push(i); else e.via.push({ i, level });
      });
    }
    let max = 0;
    byLine.forEach(e => { max = Math.max(max, e.direct.length + e.via.length); });
    index = { key: rows, byLine, rows: rmap, entries, truncated, past, max };
    syncCapNote();
    return index;
  }
  // Shown only while the levels are on and the index on screen hit the cap.
  function syncCapNote() {
    const host = document.getElementById("srcNotes");
    let note = document.getElementById("srcLevelsCap");
    const show = !!(on && H && index && index.truncated && index.key === H.rows());
    if (!show) { if (note) note.remove(); return; }
    if (!host) return;
    if (!note) {
      note = document.createElement("div");
      note.id = "srcLevelsCap";
      note.className = "ll-filenote lvl-capnote";
      note.setAttribute("role", "note");
      host.appendChild(note);
    }
    const n = index.past, cap = CAP.toLocaleString("en-US");
    note.innerHTML = `<b>all levels</b> &mdash; the inline index stopped at ${cap} entries: ` +
      (n === 1 ? "the last SASS row counts on its own line only, not on the lines it is inlined through"
        : `the last ${n.toLocaleString("en-US")} SASS rows count on their own line only, ` +
          "not on the lines they are inlined through");
    note.title = "SASS heat's line totals and the hover joins use every inlined frame of a row " +
      "until the index holds " + cap + " (line, row) entries. Past that, a row counts on the " +
      "line it is attributed to, as with all levels off.";
  }
  // One frame per row (the row's own attribution), so it stays cheap on huge kernels.
  function buildDirect() {
    const rows = H.rows();
    if (direct && direct.key === rows) return direct;
    const byLine = new Map();
    for (let i = 0; i < rows.length; i++) {
      const ins = rows[i];
      if (!ins || ins.label != null || ins.file == null || ins.line == null) continue;
      const prim = H.primary(ins);
      if (!prim || !prim.source || prim.shown == null) continue;
      const k = lineKey(prim.source.path, prim.shown);
      let e = byLine.get(k);
      if (!e) { e = { direct: [], via: [] }; byLine.set(k, e); }
      e.direct.push(i);
    }
    let max = 0;
    byLine.forEach(e => { max = Math.max(max, e.direct.length); });
    direct = { key: rows, byLine, max };
    return direct;
  }
  // The lines of `path` that a row of the SASS listing on screen names, at any inlining level, whatever the setting
  // (the Source pane's "Fold functions without SASS"), or why that cannot be told: no listing is on screen, or no row
  // of it carries line info (a build without lineinfo), when every function would read as without SASS. The listing
  // is the one function picked in the function list, as the heat lane and the line highlights are, so another
  // kernel of the file has no line here (before, the verbs could not tell which functions these are).
  function shownLines(path) {
    const rows = H ? H.rows() : null;
    if (!rows || !rows.length) return "no SASS listing on screen";
    path = path || H.activeFile();
    const lines = new Set();
    let attributed = false;
    const add = (f) => { if (f && f.source && f.source.path === path && f.shown != null) lines.add(f.shown); };
    rows.forEach(ins => {
      if (!ins || ins.label != null) return;
      if (ins.file != null && ins.line != null) { attributed = true; add(H.primary(ins)); }
      const fr = H.frames(ins);
      if (fr.length) attributed = true;
      fr.forEach(add);
    });
    return attributed ? lines : "no line info for this build";
  }
  const hasRows = () => !!H && H.rows().length > 0;
  // the index the heat lane counts from: every level when on, else owned rows
  const lineIndex = () => hasRows() ? (active() ? build() : buildDirect()) : null;
  function entryFor(path, line) {
    const ix = lineIndex();
    const e = ix ? ix.byLine.get(lineKey(path, line)) : null;
    return e ? { direct: e.direct, via: e.via, truncated: !!ix.truncated } : null;
  }
  // [{line, direct, via}] for one file: what its heat lane shows
  function totals(path) {
    const ix = lineIndex();
    if (!ix || !path) return [];
    const prefix = path + "\u0000", out = [];
    ix.byLine.forEach((e, k) => {
      if (!k.startsWith(prefix)) return;
      if (!e.direct.length && !e.via.length) return;
      out.push({ line: +k.slice(prefix.length), direct: e.direct.length, via: e.via.length });
    });
    return out;
  }
  // the function's hottest line total, over EVERY file (the relative scale)
  const maxTotal = () => { const ix = lineIndex(); return ix ? ix.max : 0; };
  const capped = () => { const ix = lineIndex(); return !!(ix && ix.truncated); };
  function active() { return on && !!H && H.rows().length > 0; }
  function at(path, line) {
    if (!active()) return null;
    const e = build().byLine.get(lineKey(path, line));
    return e ? { direct: e.direct, via: e.via, truncated: index.truncated } : null;
  }
  // ---------------------------------------- source line -> SASS rows (marks)
  function clearLine() {
    if (marks) marks.clear();
    // A "hover" owned the editor's own line highlight too.
    if (curLineMode === "hover" && window.SrcView) SrcView.setLineHl(null);
    curLine = null; curLineMode = null; curGutter = false;
  }
  // mark the rows; rows of the `via` list wear a level grade
  function paintRows(direct, via, follow) {
    const host = document.getElementById("sass");
    if (!host) return;
    const first = direct.length ? direct[0] : (via.length ? via[0].i : null);
    // A windowed pane may not hold the row yet: paint its band first, only when following.
    if (follow && first != null && window.Panes && Panes.rowFor) Panes.rowFor(host, first);
    const lit = [];
    direct.forEach(i => { const r = sassRow(i); if (r) { marks.add(r, "ll-hi", "ll-l0"); lit.push(r); } });
    via.forEach(v => { const r = sassRow(v.i); if (r) { marks.add(r, "ll-hi", "ll-" + gradeCls(v.level)); lit.push(r); } });
    if (follow && lit.length && Panes.scrollIntoBand) {
      const pane = host.closest(".lp-follow") || host.parentElement;
      Panes.scrollIntoBand(pane, lit);
    }
  }
  // A line no part or line key owns: light the rows that carry it anywhere in their stack. follow defaults to sass.follow
  // (a pinned repaint passes false). gutter: every row the heat cell counts, whatever the setting.
  function hoverLine(line, follow, gutter) {
    if (line == null || (gutter ? !hasRows() : !active())) return false;
    const e = gutter ? entryFor(H.activeFile(), line) : at(H.activeFile(), line);
    if (!e || (!e.direct.length && !e.via.length)) return false;
    if (curLine === line && curLineMode === "hover" && curGutter === !!gutter) return true;
    clearLine();
    Panes.highlightPart(null, { force: true, scroll: false });
    if (H.clearLineHl) H.clearLineHl();
    curLine = line; curLineMode = "hover"; curGutter = !!gutter;
    if (follow == null) follow = Panes.sassFollowEnabled ? Panes.sassFollowEnabled() : true;
    // a source line hover: with no jump in the Source pane (nav.jumpSource) the rows light where they are
    paintRows(e.direct, e.via, follow && !(Panes.jumpFollows && !Panes.jumpFollows("source")));
    if (window.SrcView) SrcView.setLineHl(line);
    return true;
  }
  // A line another join already lit: add the rows that reach it only through inlining. gutter: the heat lane's cell,
  // after the line key's own join, adds every row the cell counts, whatever the setting.
  // `still`: a pin's re-apply (app_source.js), which lights the rows where they are and moves no pane.
  function augment(line, gutter, still) {
    if (line == null || (gutter ? !hasRows() : !active())) return;
    if (curLine === line && curLineMode === "augment" && curGutter === !!gutter) return;
    if (marks) marks.clear();
    curLine = line; curLineMode = "augment"; curGutter = !!gutter;
    const e = gutter ? entryFor(H.activeFile(), line) : at(H.activeFile(), line);
    const follow = !still && (Panes.sassFollowEnabled ? Panes.sassFollowEnabled() : true)
      && !(Panes.jumpFollows && !Panes.jumpFollows("source"));   // a source line's join: nav.jumpSource
    if (gutter) {
      if (!e || (!e.direct.length && !e.via.length)) return;
      paintRows(e.direct, e.via, follow);
      return;
    }
    if (!e || !e.via.length) return;
    paintRows([], e.via, follow);
  }
  // a windowed repaint replaced the row elements: mark the new ones again
  function remark() {
    if (curLine == null || (curGutter ? !hasRows() : !active())) return;
    const e = curGutter ? entryFor(H.activeFile(), curLine) : at(H.activeFile(), curLine);
    if (!e) return;
    marks.clear();
    paintRows(curLineMode === "hover" || curGutter ? e.direct : [], e.via, false);
  }
  // app.js hands it to Panes.pinAnchor.
  function pinHit(line, gutter) {
    if (line == null || (gutter ? !hasRows() : !active())) return null;
    const e = gutter ? entryFor(H.activeFile(), line) : at(H.activeFile(), line);
    if (!e || (!e.direct.length && !e.via.length)) return null;
    let first = true;               // follow-scroll once; repaints hold still
    return {
      apply: () => { curLine = null; hoverLine(line, first, gutter); first = false; },
      mark: () => H.pinMark(H.lineRange(line), line),
      unmark: () => { if (window.SrcView) SrcView.setPinDeco(null); },
    };
  }

  // ---------------------------------------- SASS row -> source lines (editor)
  // The row whose stack the editor paints. Returns true when it changed.
  function setRow(i) {
    if (!active()) i = null;
    if (i === curRow) return false;
    if (i != null) clearLine();     // a SASS hover ends any source-line marks
    curRow = i;
    if (H.repaintLineDecos) H.repaintLineDecos();
    tabMarks();
    return true;
  }
  // editor line marks for the ACTIVE file: [{line, cls, whole}], deepest strongest. Whole-line bands under the text, so
  // the row's own sub-expression (the part highlight) is what stands out on the line.
  function lineItems() {
    if (!active() || curRow == null || (H.dirty && H.dirty())) return [];
    const r = build().rows.get(curRow);
    if (!r) return [];
    const file = H.activeFile();
    return r.stack.filter(s => s.path === file)
      .map(s => ({ line: s.line, cls: "mn-lvl" + gradeCls(s.level).slice(1), whole: true }));
  }
  // The editor shows one model at a time: other tabs the stack reaches wear a dot.
  function tabMarks() {
    const files = new Set();
    if (active() && curRow != null) {
      const r = build().rows.get(curRow);
      if (r) r.stack.forEach(s => files.add(s.path));
    }
    document.querySelectorAll(".file-tabs:not(#epTabs) .file-tab[data-file]").forEach(t => {
      t.classList.toggle("ft-lvl", files.has(t.dataset.file) && t.dataset.file !== H.activeFile());
    });
  }

  // Panes that cannot join by level say why.
  function paneTitles() {
    const split = document.querySelector("#splitPane h2 .pane-title");
    if (split) split.title = on
      ? "All levels is on, but split rows link only to their own line, not to inlined frames."
      : "";
    if (split && !on) split.removeAttribute("data-kstip");   // tooltips.js stash
    // The title, not the whole header: a header title shows natively beside every header button's own tip.
    const regs = document.querySelector("#regPane h2 .pane-title");
    if (regs) regs.title = on
      ? "All levels is on, but bindings link by expression and register, not by source line."
      : "";
    if (regs && !on) regs.removeAttribute("data-kstip");
  }

  function setEnabled(v) {
    on = !!v;
    if (!on) { clearLine(); curRow = null; if (H && H.repaintLineDecos) H.repaintLineDecos(); tabMarks(); }
    paneTitles();
  }

  // hooks: rows, frames(ins), primary(ins), activeFile(), lineRange(line),
  // pinMark(range, line) (the pin's box, none inside an inline SASS block), repaintLineDecos(), repaintHeat(),
  // clearLineHl()
  function init(hooks) {
    H = hooks;
    marks = Panes.marks("levels");
    sassRow = Panes.rowIndex("#sass", ".row[data-i]", "data-i");
    // A highlight change owns the SASS marks now (app.js re-adds the inlined rows); the same part painted again is a
    // windowed repaint, where remark() restores them.
    let lastP = null;
    Panes.onHighlight((p) => {
      if (p === lastP) return;
      lastP = p;
      if (curLineMode === "hover" || curLineMode === "augment") clearLine();
    });
    // A pin released without a pointer move (Escape) leaves no hover to clear the stack marks.
    document.addEventListener("kscope:pin-changed", () => {
      if (!Panes.pinActive()) { setRow(null); clearLine(); }
    });
    // leaving the SASS pane, or hovering anything outside it, ends the row
    const sp = document.getElementById("sassPane");
    if (sp) sp.addEventListener("mouseleave", () => { if (!Panes.pinActive()) setRow(null); });
    document.addEventListener("mouseover", (e) => {
      if (curRow == null || Panes.pinActive()) return;
      if (!e.target.closest("#sass")) setRow(null);
    });
    if (window.RowWin) RowWin.onPaint((host) => { if (host.id === "sass") remark(); });
    KSettings.on(SETTING, (v) => { setEnabled(v); if (H.repaintHeat) H.repaintHeat(); syncCapNote(); });
    // another kernel or function: the note belongs to the index it came from
    document.addEventListener("kscope:subject", () => syncCapNote());
    setEnabled(KSettings.get(SETTING));
  }

  window.SrcLevels = {
    init, active, at, hoverLine, augment, clearLine, pinHit, setRow, lineItems,
    totals, maxTotal, capped, setEnabled, shownLines,
    get CAP() { return CAP; },
    // tests: the index this page built; a smaller cap (the next build uses it)
    _index: () => build(),
    _setCap: (n) => { CAP = n; index = null; },
    _row: () => curRow,
  };
})();
