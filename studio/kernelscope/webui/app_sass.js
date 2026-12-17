"use strict";
// Source line marks, the SASS and PTX listings, and the bindings and register views.

// Source-editor line marks: llOrigMap[line] -> line key for every anchored line, parts included, because an
// enclosing multi-line part covers continuation lines only this map reaches (without it 1405 of 1417 dsv4
// statement rows were hover-dead). srcTargetAt decides char precision at hover time.
let llOrigMap = {};
let llOrigLine = {};       // and back again, for every key
// One original line can own several keys (a `__sass__` header's binder loads on glue lines); lighting one lights all.
let llOrigKeys = {};
let llBaseLines = [];
// The one writer of the editor's line decorations: base marks plus the levels layer's stack marks.
function paintLineDecos() {
  if (!window.SrcView) return;
  SrcView.setLineDecos(llBaseLines.concat(window.SrcLevels ? SrcLevels.lineItems() : []));
}
function annotateOrigLL() {
  llOrigMap = {}; llOrigLine = {}; llOrigKeys = {};
  // the line keys join while the artifact on screen maps the text (sourceJoins), and the marks hold while a new mapping
  // is coming (sourceMarksPending): the marks drawn stay, never a provisional mapping's
  const hold = sourceMarksPending();
  if (!sourceJoins()) { if (!hold) { llBaseLines = []; window.SrcView?.setLineDecos([]); } return; }
  const fd = activeFileDef();
  const lines = [];
  // the SASS rows' keys, then the PTX pane's (renderPtx): a line whose PTX ptxas gave no SASS row of its own still
  // joins, so a click on it says so (applyLineHl) rather than lighting nothing
  for (const key of new Set([...Object.keys(lineAttr), ...Object.keys(livePtxLineRows())])) {
    const ci = key.lastIndexOf(":");
    const file = key.slice(0, ci), line = +key.slice(ci + 1);
    if (basenameAmbiguous(file)) continue;   // unknowable owner: annotate nothing
    let tline = null;
    if (fd.library) { if (file === fd.path) tline = line; }
    else if (file === fileKeyOf(fd.path)) tline = classifyLineKey(file, line).origLine;
    if (tline == null) continue;
    if (!llOrigKeys[tline]) {
      llOrigKeys[tline] = [];
      lines.push({ line: tline, cls: "mn-llsrc" });
    }
    llOrigKeys[tline].push(key);
    // the primary key has the most rows; every key keeps the inverse so any sibling's row reaches the line
    const cur = llOrigMap[tline];
    if (cur == null || (lineAttr[key] || []).length > (lineAttr[cur] || []).length)
      llOrigMap[tline] = key;
    llOrigLine[key] = tline;
  }
  if (hold) return;
  llBaseLines = lines;
  paintLineDecos();
}

function annotateSplitLL() {
  const fd = activeFileDef();
  if (!fd || fd.library) return;
  if (plainActive()) return;   // keys are original lines here: no split-row match
  if (fd.line_numbers_unknown) return;   // the producer's stamp: no number places a split row
  const rows = $("split").querySelectorAll(":scope > .row");
  for (const key in lineAttr) {
    const ci = key.lastIndexOf(":");
    const file = key.slice(0, ci), line = +key.slice(ci + 1);
    if (basenameAmbiguous(file)) continue;   // unknowable owner: annotate nothing
    if (file !== fileKeyOf(fd.path)) continue;
    // split rows are 1:1 with physical lines; split_line resolves a #line logical number
    const r = rows[splitLineForKey(key, line) - 1];
    if (r && r.dataset.part == null) {
      r.dataset.lk = key;
      r.classList.add("ll-src");
    }
  }
}

function refreshOrigAnnotations() {
  annotateOrigLL();
  renderFileNote();
}

// The active file has no SASS for the function: name where its code is instead of a hover-dead pane.
function renderFileNote() {
  document.querySelectorAll("#srcNotes > .ll-filenote, #split > .ll-filenote").forEach(e => e.remove());
  if (!FUNC || !DATA) return;
  const fd = activeFileDef();
  if (!fd) return;
  const base = fd.library ? fd.path : fileKeyOf(fd.path);
  const owners = Object.entries(fnFileCounts).sort((a, b) => b[1] - a[1]);
  // a header holds the function's code when rows inline from it, as most of a library's rows do
  if ((fnFileCounts[base] || 0) > 0 || !owners.length || (fd.library && rowsThrough(fd.path))) return;
  const top = owners.slice(0, 2).map(([f]) => `<b>${esc(f)}</b>`).join(", ");
  const more = owners.length > 2 ? ` (+${owners.length - 2} more)` : "";
  const fb = esc(fnBaseName(FUNC) || FUNC);
  const html = `no SASS from <b>${fb}</b> in ${esc(fd.path)} &mdash; ` +
    `its code is in ${top}${more}`;
  const title = `the selected function (${FUNC}) has no SASS instruction ` +
    `attributed to ${fd.path}; this file is shown for reading. Its SASS ` +
    `attributes to: ` + owners.map(([f, n]) => `${f} (${n})`).join(", ");
  const mk = () => {
    const d = document.createElement("div");
    d.className = "ll-filenote"; d.innerHTML = html; d.title = title;
    return d;
  };
  $("srcNotes").appendChild(mk());
  if (!fd.library) $("split").insertAdjacentElement("afterbegin", mk());
}

// The build's facts (its line and what it means, the split search, the attribution partition) ride the proof badge's
// tip, after the badge's own verdict sentence, whatever the verdict, because the header's info build icon is gone
// and its words are part of what the identical tick says. The face stays one short word; the tip has the rest.
// paintEquiv draws a new badge and calls this; a new build line or attribution calls it on the badge that is there.
// The badge takes the focus, so the tip shows from the keyboard too, as the icon's did.
let STATUS_BUILD = "";
let STATUS_ATTRIB = "";
function renderProofTip() {
  const badge = document.querySelector("#equiv > .badge:not(.eq-room)");
  if (!badge) return;
  if (!badge.hasAttribute("data-eq-own")) badge.setAttribute("data-eq-own", badge.getAttribute("title") || "");
  const text = [
    badge.getAttribute("data-eq-own"),
    STATUS_BUILD ? "build: " + STATUS_BUILD : "",
    STATUS_ATTRIB ? "attribution: " + STATUS_ATTRIB : "",
  ].filter(Boolean).join("\n");
  // a tip on screen keeps its text in tooltips.js's stash, so a change while it shows goes there
  if (badge.hasAttribute("data-kstip")) badge.setAttribute("data-kstip", text);
  else badge.title = text;
  if (text && !badge.hasAttribute("tabindex")) badge.tabIndex = 0;
}

// The artifact's counts, with each row that library headers off moved (deriveSassRows) counted where it now is, as the
// same source built with them off counts it (pipeline_rows._attribution_stats).
function attributionShown(F) {
  const A = Object.assign({}, F.attribution), raw = F.split_insns || [], rows = splitRowsOf(F), keep = rowKeep();
  const kind = (r) => r.line == null ? "none" : r.part != null ? "part_mapped"
    : keep && keep(r.file) ? "line_only_project" : "line_only_library";
  if (rows !== raw) raw.forEach((r, i) => {
    if (!r || r.label != null || rows[i] === r) return;
    A[kind(r)] = (A[kind(r)] || 0) - 1;
    A[kind(rows[i])] = (A[kind(rows[i])] || 0) + 1;
  });
  return A;
}
function renderAttribution() {
  const F = FUNC && DATA && functionSection(FUNC);
  const A = F && F.attribution && attributionShown(F);
  if (!A || !A.insns) { STATUS_ATTRIB = ""; renderProofTip(); return; }
  const listed = sassHidden ? `\n${A.insns - sassHidden} listed; ${sassHidden} padding rows hidden.` : "";
  if (plainActive()) {
    STATUS_ATTRIB = `${A.insns} instructions · plain -lineinfo: original source lines only.` +
      listed;
    renderProofTip();
    return;
  }
  const segs = [];
  if (A.part_mapped) segs.push(`${A.part_mapped} sub-expr`);
  // With zero part-mapped rows never imply sub-expression coverage (the CUTLASS shape).
  if (A.line_only_library)
    segs.push(`${A.line_only_library} ` +
      (A.part_mapped ? "library" : "line-level (library)"));
  if (A.line_only_project) segs.push(`${A.line_only_project} line-level (project)`);
  // ambiguous: the lineinfo basename matches more than one loaded file
  if (A.line_only_ambiguous) segs.push(`${A.line_only_ambiguous} ambiguous`);
  if (A.none) segs.push(`${A.none} unattributed`);
  const segsText = segs.join(" · ");
  // Past 10% library-header code the machine code lives in the lib tabs, which the tip says too.
  const lib = A.line_only_library || 0;
  const libNote = lib / A.insns > 0.10
    ? `\n${lib} of them are library-header code: their source is in the lib tabs.` : "";
  STATUS_ATTRIB = `${A.insns} instructions: ${segsText}.` + listed + libNote;
  renderProofTip();
}

// Plain-lineinfo joins: overlay rows carry no parts, so these use the split build's parts and the proven 1:1 pairing.
let plainMarks = [];              // elements this layer marked (ll-hi)
function clearPlainMarks() {
  plainMarks.forEach(e => e.classList.remove("ll-hi", "ll-cur"));
  plainMarks = [];
}
let plainPartCache = null;
function plainPartSassRows(p) {
  const F = DATA && FUNC ? functionSection(FUNC) : null;
  if (!F || p == null) return [];
  const split = splitRowsOf(F);
  const tail = !!(window.SassTail && SassTail.show && SassTail.show());
  if (!plainPartCache || plainPartCache.fn !== F || plainPartCache.split !== split
      || plainPartCache.flow !== F.flow || plainPartCache.tail !== tail) {
    const byPart = new Map();
    SassTail.rows(split, F.flow).forEach((ins, i) => {
      if (ins && ins.label == null && ins.part != null) {
        let a = byPart.get(ins.part);
        if (!a) byPart.set(ins.part, (a = []));
        a.push(i);
      }
    });
    plainPartCache = { fn: F, split, flow: F.flow, tail, byPart };
  }
  const { byPart } = plainPartCache;
  const same = Panes.sameSpanParts ? Panes.sameSpanParts(p) : [];
  if (!same.length) return (byPart.get(p) || []).slice();
  const seen = new Set([p]);
  const out = (byPart.get(p) || []).slice();
  for (const q of same) {
    if (seen.has(q)) continue;
    seen.add(q);
    const rows = byPart.get(q);
    if (rows) for (const i of rows) out.push(i);
  }
  out.sort((a, b) => a - b);
  return out;
}
let plainLinePartsCache = null;
function plainLinePartsAt(tline) {
  const fd = activeFileDef();
  if (!fd || fd.library || tline == null) return [];
  const src = fd.orig_source || "";
  const parts = DATA && DATA.parts;
  if (!plainLinePartsCache || plainLinePartsCache.data !== DATA || plainLinePartsCache.file !== activeFile
      || plainLinePartsCache.src !== src || plainLinePartsCache.parts !== parts) {
    const starts = [0];
    for (let pos = src.indexOf("\n"); pos >= 0; pos = src.indexOf("\n", pos + 1)) starts.push(pos + 1);
    const activeParts = [];
    (parts || []).forEach((q, i) => {
      if (fileOf(i) === activeFile && q.end_off > q.start_off) activeParts.push([i, q.start_off, q.end_off]);
    });
    plainLinePartsCache = { data: DATA, file: activeFile, src, parts, starts, activeParts, byLine: new Map() };
  }
  const cache = plainLinePartsCache;
  if (tline < 1 || tline > cache.starts.length) return [];
  const hit = cache.byLine.get(tline);
  if (hit) return hit;                  // the cache's own array: a caller reads it and never changes it
  const start = cache.starts[tline - 1];
  const end = tline < cache.starts.length ? cache.starts[tline] - 1 : src.length;
  const out = [];
  for (const [i, s, e] of cache.activeParts) {
    if (s < end && e > start) out.push(i);
  }
  cache.byLine.set(tline, out);
  return out;
}
// From an index the pane rebuilds only when it re-renders: these lookups run inside hover loops.
const sassRow = Panes.rowIndex("#sass", ".row[data-i]", "data-i");
// every element that carries a line key, by the key (a line hover lights them in each pane)
const lineKeyEls = Panes.attrIndex("data-lk");

function markPlainJoins(parts) {
  clearPlainMarks();
  if (!plainActive() || !parts || !parts.length) return;
  const rows = new Set();
  parts.forEach(p => plainPartSassRows(p).forEach(i => rows.add(i)));
  rows.forEach(i => {
    const r = sassRow(i);
    if (r) { r.classList.add("ll-hi"); plainMarks.push(r); }
  });
  parts.forEach(p => {
    Panes.partEls(p).forEach(r => {                 // the part's PTX rows, from the page's part index
      if (!r.matches("#ptx .row")) return;
      r.classList.add("ll-hi"); plainMarks.push(r);
    });
  });
}

const llMarks = Panes.marks("line");     // what applyLineHl lit, so clearing never queries the whole document
function clearLineHl() {
  clearPlainMarks();
  if (window.SrcLevels) SrcLevels.clearLine();
  // Before the guard: a re-render can null curLK while marks are held, keeping detached rows alive.
  llMarks.clear();
  if (curLK == null) return;
  if (window.SrcView) SrcView.setLineHl(null);
  curLK = null; curLKKeys = null; curLKFrom = null;
  if (window.KImport && KImport.active()) KImport.onLineKey(null, null);
}

// `o` as Panes.highlightPart's: `scroll: false` (a SASS trace hover) keeps the row panes still while the source still
// follows; `jump` (a link) moves the panes whatever the jump settings say. A caller's `o` that may move panes (a SASS
// trace pick or link) re-applies a line already lit, which a hover may have lit without moving them. `from`: the pane
// whose jump choice applies. The Source pane passes "source"; a row element names its own pane (Panes.jumpPaneOf:
// Split Source, PTX and the IR ladder's rows are source-side, the SASS pane's rows "sass"); with neither, the caller
// is a SASS-side view (the SASS trace through AppLive.lightLine, a selected line key) and nav.jumpSass applies.
// `o.still`: a re-run of a line already lit (a pin re-applied over repainted rows, a pin restored after a reload),
// which lights the rows and moves no pane. The same line from another pane is applied again, since that pane's
// jump choice may move what the first one left still.
function applyLineHl(key, srcEl, o, from) {
  from = from || Panes.jumpPaneOf(srcEl) || "sass";
  const still = !!(o && o.still);
  if (key === curLK && from === curLKFrom && !(o && o.scroll !== false && !still)) {
    // the same Python line from another row: the ladder's PTX / Tile IR join is per row
    if (window.KImport && KImport.active()) KImport.onLineKey(key, srcEl, from, still);
    return;
  }
  // highlightPart(null) fires onPart(null), which also clears the old line marks. Skip this on a
  // header retry (`o.again`) so a pin made while the header loaded stays in place.
  if (!(o && o.again)) Panes.highlightPart(null, { force: true, scroll: false });
  curLK = key; curLKFrom = from;
  const ci = key.lastIndexOf(":");
  const file = key.slice(0, ci), line = +key.slice(ci + 1);
  // no jump: the rows light where they are, and no pane moves
  const follows = !still && (Panes.jumpFollows(from) || !!(o && o.jump));
  const rowsMove = follows && !(o && o.scroll === false);
  // Reveal the file that owns this line, unless the basename is ambiguous (that would be a guess) or there is no jump.
  if (!basenameAmbiguous(file) && follows) {
    const tab = LIBFILES.find(l => l.path === file)
      || FILES.find(f => fileKeyOf(f.path) === file);
    // a listed header opens on a click, once its text is here (app_load.js libraryText); a hover asks for nothing
    if (tab && tab.library && tab.orig_source == null) {
      if (o && (o.pick || o.jump)) libraryText(tab).then(r => {
        if (r.ok && curLK === key) { curLK = null; applyLineHl(key, srcEl, { ...o, again: true }, from); }
      });
    } else if (tab && tab.path !== activeFile) setActiveFile(tab.path);
  }
  // The editor-side line (after the auto-switch) and the sibling keys of the same original line.
  let tl = llOrigLine[key] != null ? llOrigLine[key] : null;
  // an imported Python line that owns no SASS row here is still a line of the file on screen
  if (tl == null && isImportedArtifact(DATA) && activeFileDef() &&
      file === fileKeyOf(activeFileDef().path) && line > 0) tl = line;
  // a key only PTX rows carry (ptxas gave the line no SASS row of its own) maps as annotateOrigLL maps a SASS key
  const ptxRows = livePtxLineRows();
  if (tl == null && ptxRows[key] && activeFileDef() && !activeFileDef().library && !basenameAmbiguous(file) &&
      file === fileKeyOf(activeFileDef().path)) tl = classifyLineKey(file, line).origLine;
  const sibs = tl != null ? (llOrigKeys[tl] || []).filter(k => k !== key) : [];
  curLKKeys = new Set([key, ...sibs]);
  const home = srcEl ? srcEl.closest(".lp-follow") : null;
  // A windowed SASS pane holds only rows near its scrollport, so paint the band of the key's first row first (it
  // stamps data-lk); never the pane under the pointer, and only when it will follow, or a held viewport goes blank.
  const sassHome = home && home.closest("#sassPane");
  const first = (lineAttr[key] || [])[0];
  if (!sassHome && first != null && rowsMove
      && !(Panes.sassFollowEnabled && !Panes.sassFollowEnabled()))
    Panes.rowFor($("sass"), first);
  // the PTX pane is windowed too: paint the band of the key's first PTX row, unless the pointer is in that pane
  const ptxFirst = (ptxRows[key] || [])[0];
  if (!(home && home.closest("#ptxPane")) && ptxFirst != null && rowsMove) Panes.rowFor($("ptx"), ptxFirst);
  const marks = lineKeyEls(key);
  sibs.forEach(k => marks.push(...lineKeyEls(k)));
  marks.forEach(e => llMarks.add(e, "ll-hi"));
  // the row under the pointer keeps full strength; rows merely sharing its lineinfo stay subtler
  if (srcEl && srcEl.classList.contains("ll-hi")) llMarks.add(srcEl, "ll-cur");
  // grouped by pane, so the band rule places a whole run of rows
  const byPane = new Map();
  marks.forEach(e => {
    const c = e.closest(".lp-follow");
    if (!c || c === home) return;
    // the "sass follow" pill gates line-level follows too
    if (Panes.sassFollowEnabled && !Panes.sassFollowEnabled()
        && c.closest("#sassPane")) return;
    if (!byPane.has(c)) byPane.set(c, []);
    byPane.get(c).push(e);
  });
  if (rowsMove) byPane.forEach((list, c) => Panes.scrollIntoBand(c, list));
  if (window.SrcView && !(window.LiveEdit && LiveEdit.isDirty())) {
    SrcView.setLineHl(tl);
    // never under the editor's own pointer (app_source.js fromEditorPointer)
    if (tl != null && !fromEditorPointer && follows) SrcView.revealLine(tl, { keepFolds: !(o && (o.jump || o.pick)) });
  }
  // Plain mode: the line's parts light their PTX rows and the statement's other SASS rows.
  if (plainActive()) markPlainJoins(plainLinePartsAt(tl));
  if (first != null) footKey(stackIndex().primaryKey(first));
  if (window.KImport && KImport.active()) KImport.onLineKey(key, srcEl, from, still);
}

// Delegated: the annotated rows live in panes whose hover framework only reacts to [data-part].
// The rows are the SASS pane's and the source-side views' (Split Source, PTX, the IR ladder): each follows its own
// pane's jump choice (Panes.jumpPaneOf), so a source-side row's hover is gated by nav.jumpSource.
document.addEventListener("mouseover", e => {
  if (Panes.pinActive()) return;          // pinned: highlights stay frozen
  if (e.target.closest(".reg[data-reg], #rf tr[data-reg]")) return;  // register hover wins
  const t = e.target.closest("[data-lk]");
  if (t) {
    const from = Panes.jumpPaneOf(t) || "sass";
    // that pane's select or no jump: only a click joins the panes
    if (Panes.jumpOnHover(from) && !e.target.closest("[data-part]")) applyLineHl(t.dataset.lk, t, null, from);
    return;
  }
  // A row with no line key ends a line a hover lit. Whether a hover could have lit it is the lighting pane's
  // choice (curLKFrom), not the pane under the pointer: a line a SASS click or trace pick lit under the SASS pane's
  // select jump stays while the pointer crosses source-side rows.
  if (curLK != null && e.target.closest(".row") && !e.target.closest("[data-part]")
      && Panes.jumpOnHover(curLKFrom || "sass"))
    clearLineHl();
});
["splitPane", "sassPane", "ptxPane"].forEach(id => {
  const p = $(id);
  if (p) p.addEventListener("mouseleave", () => {
    if (!Panes.pinActive()) clearLineHl();
  });
});
// the source pane clears through SrcView's mouseleave -> onHover(null)

// The windowed SASS pane repaints rows on scroll, so the row annotation passes run on every paint; the windowed PTX
// pane's new rows of a lit line take its marks too.
if (window.RowWin) RowWin.onPaint((host) => {
  if (host.id === "ptx" && DATA && FUNC) { remarkLineHl(); return; }
  if (host.id !== "sass" || !DATA || !FUNC) return;
  annotateSassLL();
  annotateInlineInfo();
  remarkLineHl();        // a repaint makes new row elements
});

// A repaint replaces the rows, so the line key's marks are rebuilt from the live index (as panes.js repaintMarks).
function remarkLineHl() {
  if (curLK == null || !curLKKeys) return;
  llMarks.clear();
  curLKKeys.forEach(k => lineKeyEls(k).forEach(e => llMarks.add(e, "ll-hi")));
}

// With library headers off, every artifact's rows read as a build with them off has them (SrcStack.withoutLibraries):
// the split rows, kept here for the joins and counts that read them (splitRowsOf), and the original rows the plain
// overlay reads.
let SASS_SPLIT = { of: null, rows: [] };
function splitRowsOf(F) { return SASS_SPLIT.of === F.split_insns ? SASS_SPLIT.rows : (F.split_insns || []); }
// The listing the SASS pane draws names itself to the serve's analyses ({name, function, patch_id, generation},
// serve/listing_src.py) rather than posting its rows, which pass the request limit at 190,000 rows. Only
// when the serve holds the same rows: the loaded build's base rows and flow, from a slice that names its build, with
// the tail hidden as the serve hides it (sass_tail.py is sasstail.js's twin). The overlay and library-header views
// change only a row's source line, which no analysis reads. The serve refuses another build as stale_listing. Null
// for any other listing, which is posted.
function storedListing(flow, insns) {
  const F = COMPILE_FUNCTIONS[FUNC], s = DATA && DATA.slice;
  if (!s || !s.generation || s.read_from || DATA.partial || LOOK || !F || functionSection(FUNC) !== F ||
      flow !== F.flow || insns !== sassInsns || SassTail.show()) return null;
  return { name: nameOfFile(loadedFile), function: FUNC, patch_id: 0, generation: s.generation };
}
// Every SASS surface's rows come from one record: the plain overlay when on, minus the dead branch trap and NOP
// pad (sasstail.js), positions and flow idx kept. sassCounts uses the same rows, so counts match hover lights.
function deriveSassRows(F) {
  const keep = rowKeep(), own = (rows) => keep ? SrcStack.withoutLibraries(rows, keep) : rows;
  const split = own(F.split_insns || []);
  SASS_SPLIT = { of: F.split_insns, rows: split };
  sassFull = !plainActive() ? split
    : plainOverlay(keep ? Object.assign({}, F, { orig_insns: own(F.orig_insns || []) }) : F);
  sassInsns = SassTail.rows(sassFull, F.flow);
  sassHidden = SassTail.hidden(sassFull, F.flow);
  sassCounts = {};
  SassTail.rows(split, F.flow).forEach(ins => {
    if (ins.part != null) sassCounts[ins.part] = (sassCounts[ins.part] || 0) + 1; });
  // asked now, so the serve models the listing while the page draws its other panes (renderSass waits: holdSass)
  if (F.flow && !(typeof activeSassUnknown === "function" && activeSassUnknown())) {
    takeSassSeed(F);
    askSassColumns(F, sassInsns);
  }
}
// A build's reply can carry the column answers for the listing it shows (serve/reply_columns.py), so the listing
// draws without another round trip. They wait here for that view's function, and go to each column's cache only
// for the rows the serve read them from: the function's split rows as they arrived, with the tail hidden as the
// serve hides it (sass_tail.py is sasstail.js's twin), which is storedListing's rule. Each cache keeps an
// answer under the request it would send itself, so one it would not ask for is never read.
let SASS_SEED = null;          // {F, fn, columns, asked}
let SASS_SEEDED = null;        // what the last seed handed over, for tests and the console (AppLive.sassSeeded)
// `asked` is the build request's own `columns` (sassColumnsAsk then): a column whose request changed since, a setting
// turned or the arch switched, takes no answer.
function seedSassColumns(view, columns, asked) {
  const fn = columns && columns.function;
  const F = fn && view && view.functions ? view.functions[fn] : null;
  SASS_SEED = F && asked ? { F, fn, columns, asked: JSON.stringify(asked) } : null;
}
function takeSassSeed(F) {
  const seed = SASS_SEED;
  if (!seed || seed.F !== F) return;
  SASS_SEED = null;
  if (FUNC !== seed.fn || functionSection(FUNC) !== F || LOOK || SassTail.show() ||
      JSON.stringify(sassColumnsAsk()) !== seed.asked) return;
  const c = seed.columns;
  SASS_SEEDED = {
    fn: seed.fn,
    sass_pane: !!(c.sass_pane && window.SassPane?.seed && SassPane.seed(F.flow, sassInsns, c.sass_pane)),
    sass_pipe: !!(c.sass_pipe && window.SassBank?.seed && SassBank.seed(F.flow, sassInsns, c.sass_pipe)),
    profile_source: !!(c.profile_source && window.NcuSource?.seed && NcuSource.seed(F.flow, c.profile_source)),
  };
}
// What the next build's reply should carry for the pane (livebuild.js): the function on screen and each column's
// request as its cache would send it, or null when the pane draws no listing.
function sassColumnsAsk() {
  if (!DATA || !FUNC || LOOK) return null;
  return {
    function: FUNC,
    sass_pane: !!(window.SassPane && SassPane.wanted()),
    sass_pipe: window.SassBank?.askNext ? SassBank.askNext() : null,
    profile_source: !!(window.NcuSource?.wanted && NcuSource.wanted()),
  };
}

let sassRenderKey = null;         // architecture, kernel and function last painted into #sass
function sassRenderIdentity() { return [DATA.arch, DATA.kernel, FUNC].join("\n"); }
if (window.SassSearch) SassSearch.setProvider({
  rows: () => sassInsns,
  key: () => (DATA && FUNC ? (DATA.kernel || "") + "/" + FUNC : ""),
  // empty when the file is not embedded, never a placeholder a search could match
  srcText: (ins) => {
    const s = rowSource(ins);
    return s ? s.where + " " + s.code : "";
  },
});

// A listing is drawn once, with its pipe, bank, ncu and bytes cells (docs/LOADING.md "The SASS pane draws a listing
// once").
// While they are asked, a rebuild of the function on screen keeps its rows, inert, for up to SASS_HOLD_KEEP_MS; another
// function hides them at once. Its loading line and clock appear immediately and keep counting from the artifact
// fetch through the column reads. SASS_HOLD_MAX_MS is the way out when an answer never comes.
const SASS_HOLD_KEEP_MS = 1000, SASS_HOLD_MAX_MS = 10000;
// the listing last drawn, and whether its rows are NVRTC's preview (lineinfo_split/nvrtc_preview.py)
let sassDrawn = { key: null, insns: null, preview: false };
let sassHold = null;              // {key, insns, tok, since, timers}
let sassHoldTok = 0;
// Asks each column's answer for the listing (pipe, bank, ncu, and the serve's bytes in flight and range sums); the
// promises of those still out.
function askSassColumns(F, insns) {
  const waits = [];
  const p = Panes.pipesPending ? Panes.pipesPending(insns) : null;
  if (p) waits.push(p);
  const a = window.SassPane && F.flow ? SassPane.pending(F.flow, insns) : null;
  if (a) waits.push(a);
  const pane = $("sassPane"), fnKey = sassRenderIdentity();
  // A rebuild keeps its scroll position, so the first rows alone may not cover the rows it will show.
  const scrolled = fnKey === sassRenderKey && pane && pane.scrollTop > 0;
  const b = window.SassBank && SassBank.pending && F.flow ? SassBank.pending(F.flow, insns, scrolled) : null;
  if (b) waits.push(b);
  const n = window.NcuSource && NcuSource.pending && F.flow ? NcuSource.pending(F.flow) : null;
  if (n) waits.push(n);
  return waits;
}
function sassColumnsPending(F, insns) {
  // the cubin on screen first: a live inline-SASS kernel would draw its marker rows, then the patched ones
  const a = typeof activeSassPending === "function" ? activeSassPending() : null;
  if (a) return a;
  const waits = askSassColumns(F, insns);
  return waits.length ? Promise.race(waits) : null;
}
function endSassHold(keepProgress = false) {
  if (sassHold) sassHold.timers.forEach(clearTimeout);
  sassHold = null;
  const pane = $("sassPane");
  if (pane) pane.classList.remove("sass-held", "sass-wait", "sass-wait-quiet", "sass-preview-held");
  if (!keepProgress && !document.body.classList.contains("ks-loading-kernel"))
    window.KElapsed?.loading(pane, false);
}
// The listing goes from the pane until the new one draws: what it showed names rows that are gone. An unpatched
// build's note showed no rows, and the next build of the same function keeps it until its patch history answers
// (app.js prePatchVeiled), so the SM Latency Model keeps saying so too rather than flash its controls back for that wait.
function hideHeldSass(pane, quiet) {
  pane.classList.add("sass-wait");
  pane.classList.remove("sass-preview-held");
  const unpatched = pane.dataset.unpatched === insassKey() && SassFlow?.bare?.() === "unpatched";
  if (window.SassFlow && SassFlow.clearCurrent) SassFlow.clearCurrent(unpatched ? "unpatched" : undefined);
  window.KElapsed?.loading(pane, true, "loading SASS");
  pane.classList.toggle("sass-wait-quiet", quiet);
}
// The page's first listing on screen. The reads off its path wait for it (kssession.js AFTER_SASS): on a cold
// serve they waited over 10 s for the lane worker, each holding one of the six connections a browser opens to the
// serve, so the listing's columns queued behind them until the hold gave up. Open once the pane draws (rows, a note,
// or nothing left to draw), a kernel with no function loads, or the person presses, types or clicks anything (a
// screen reader's click comes with no press), since what they ask for themselves goes at once, whatever comes first.
// The first wait opens it SASS_FIRST_MAX_MS later at the latest, so no page waits for good.
const SASS_FIRST_MAX_MS = 12000;
const SassFirst = (() => {
  let done = false, deadline = null;
  const waiting = [];
  const OPENERS = ["pointerdown", "keydown", "click"];
  const open = () => {
    if (done) return;
    done = true;
    clearTimeout(deadline);
    waiting.splice(0).forEach((go) => go());
    for (const type of OPENERS) document.removeEventListener(type, open, true);
  };
  for (const type of OPENERS) document.addEventListener(type, open, true);
  const wait = () => {
    if (done) return Promise.resolve();
    if (deadline === null) deadline = setTimeout(open, SASS_FIRST_MAX_MS);
    return new Promise((go) => waiting.push(go));
  };
  return { open, done: () => done, wait };
})();
window.SassFirst = SassFirst;
// True while the listing waits for its columns; each answer (or the way out) renders again.
function holdSass(F, insns) {
  const key = F.flow || F;
  if (sassDrawn.key === key && sassDrawn.insns === insns) {     // the listing on screen redraws
    // the bytes column drawn here asks for its answer: turned on, widened into view, or a failed answer asked again
    // as SassPane.ask's RETRY_MS rule allows; the answer draws it (sassflow.js MEM_DRAWN)
    if (window.SassPane && F.flow && SassPane.wanted()) SassPane.ask(F.flow, insns);
    endSassHold();
    return false;
  }
  const same = sassHold && sassHold.key === key && sassHold.insns === insns;
  const wait = same && sassHold.expired ? null : sassColumnsPending(F, insns);
  if (!wait) {
    endSassHold();
    sassDrawn = { key, insns, preview: !!(DATA && DATA.preview) };
    return false;
  }
  if (!same) {
    const pane = $("sassPane");
    const hidden = !!(pane && pane.classList.contains("sass-wait"));
    endSassHold(true);
    const tok = ++sassHoldTok, live = () => sassHold && sassHold.tok === tok;
    sassHold = { key, insns, tok, timers: [], expired: false };
    if (pane) {
      window.KElapsed?.loading(pane, true, "loading SASS");
      const fnKey = sassRenderIdentity();
      if (fnKey !== sassRenderKey) {
        // A hidden link to the old SM would still point at its instruction bits.
        const el = $("sass");
        window.RowWin?.release(el);
        el.replaceChildren();
        $("sassCount").textContent = "";
      }
      // NVRTC's preview rows give way to nvcc's (lineinfo_split/nvrtc_preview.py): held with the preview's mark, which
      // the load of nvcc's view took off the page (loadKernel's markArtifactPartial ran first), and hidden at once
      // under a verified artifact, which they must never stand beside
      const overPreview = sassDrawn.preview && !(DATA && DATA.preview);
      // rows already hidden stay hidden: shown again they would be old rows for a moment
      if (hidden || (previewVerifiedBeside() && (overPreview || unmarkedOtherRows(pane, insns))))
        hideHeldSass(pane, false);
      else if (fnKey === sassRenderKey && $("sass").firstElementChild) {
        pane.classList.add("sass-held");
        pane.classList.toggle("sass-preview-held", overPreview);
        sassHold.timers.push(setTimeout(() => { if (live()) hideHeldSass(pane, false); }, SASS_HOLD_KEEP_MS));
      } else {
        hideHeldSass(pane, false);
      }
    }
    sassHold.timers.push(setTimeout(() => { if (live()) { sassHold.expired = true; heldAgain(); } },
                                    SASS_HOLD_MAX_MS));
  }
  heldBesideVerdict();
  const tok = sassHold.tok;
  wait.then(() => { if (sassHold && sassHold.tok === tok) heldAgain(); });
  return true;
}
// Is the artifact on screen verified (its proof passed), so that no row of NVRTC's preview may be shown beside it?
function previewVerifiedBeside() { return !!DATA && DATA.verified === true; }
// Do two listings show the same instructions, labels and encodings (`ic`, which holds the control bits a
// scheduling-only edit changes), row for row?
function sameRowsText(a, b) {
  if (a === b) return true;
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  return a.every((r, i) => !!r && !!b[i] && r.sass === b[i].sass && r.label === b[i].label &&
                           (r.ic ?? null) === (b[i].ic ?? null));
}
// Are the rows the pane holds another listing than `insns`, with nothing on screen that says so? An artifact whose
// inline SASS is not applied yet shows none of its own rows (its marker loops): the pre-patch veil (app.js
// applyPrePatchVeil, which runs after this hold begins) keeps the previous build's patched listing on screen, dimmed,
// inert and marked insass-prev, with the build chip saying this build's inline SASS is not applied yet, until the patch
// lands or fails. Those rows are held as before this rule, so the pane never goes blank through an inline-SASS edit.
function unmarkedOtherRows(pane, insns) {
  if (pane.classList.contains("insass-prev") || (typeof inlineSassBuild === "function" && inlineSassBuild())) return false;
  return !sameRowsText(sassDrawn.insns, insns);
}
// Held rows never stand beside a verified artifact unless they are its rows, or marked as the previous build's patched
// listing: NVRTC's preview, or another build's listing that differs from the one waiting for its columns, is hidden at
// once, whenever the verdict lands (app.js adoptVerdict and adoptSlice call this too). Rows equal to the verified listing
// keep their hold.
function heldBesideVerdict() {
  const pane = $("sassPane");
  if (!pane || !sassHold || !pane.classList.contains("sass-held") || pane.classList.contains("sass-wait") ||
      !previewVerifiedBeside())
    return;
  if (pane.classList.contains("sass-preview-held") || unmarkedOtherRows(pane, sassHold.insns))
    hideHeldSass(pane, false);
}
// An answer (or the way out) came: draw, or end the hold when no function is left to draw.
function heldAgain() {
  if (DATA && FUNC && functionSection(FUNC)) renderSass();
  else { endSassHold(); SassFirst.open(); }
}

function renderSass() {
  window.SassSearch?.subjectChanged?.();
  const F = functionSection(FUNC);
  const insns = sassInsns;
  if (window.SassTransfer) SassTransfer.setContext(F, loadedFile, FUNC);
  // Phase A still holds the marker loops. Keep this function's last patched listing until the patch can replace
  // it, and retire its virtual window so a deferred paint cannot write those marker rows over the snapshot.
  const prev = INSASS_LAST_PATCHED;
  if (F && isPreVerifyArtifact(DATA) && inlineSassBuild() && !isPrePatchSassView() && prev &&
      prev.key === insassKey()) {
    endSassHold();
    const el = $("sass"), pane = $("sassPane");
    window.RowWin?.release(el);
    window.SassFlow?.clearCurrent("held");
    el.innerHTML = prev.html;
    $("sassCount").textContent = prev.count;
    pane.classList.add("sass-held", "insass-veiled", "insass-prev");
    SassFirst.open();
    return;
  }
  if (F && holdSass(F, insns)) return;
  SassFirst.open();
  const cnt = $("sassCount");
  // "267x": the instruction count, short, so the header keeps its room; the hover says it in words
  const nInsn = insns.filter(x => x.label == null).length;
  cnt.textContent = `${nInsn}x`;
  // The hidden rows are named on hover too: the count never claims rows the pane does not list.
  cnt.title = (nInsn === 1 ? "1 instruction" : nInsn + " instructions") + " listed" +
    (sassHidden ? "\n" + SassTail.note(sassHidden).trim() : "");
  if (window.KSassArch) KSassArch.paint();
  // A re-render of the same function keeps the scroll; a different function starts at the top.
  const key = sassRenderIdentity();
  const keepScroll = key === sassRenderKey;
  sassRenderKey = key;
  if (!keepScroll) {
    closeSourceStack(); FOOT = null;
    // a selection in the old listing names nothing in the new one (same index, another function)
    const pe = Panes.pinnedElement();
    if (pe && pe.closest && pe.closest("#sass, #livebar")) Panes.unpin();
  }
  paintFoot();
  if (window.SassFlow && SassFlow.hasFlow(F)) {
    SassFlow.setRenderer(renderSass);
    SassFlow.wireLayers();
    const sd = $("sdCtl"); if (sd) sd.style.display = "";
    // the blocks view fills cards later by chunk and runs the same paint subscribers (RowWin.painted)
    const opts = { parts: DATA.parts, wrap: wrapRegs, keep: keepScroll,
                   kernelKey: (DATA.kernel || "") + "/" + (FUNC || "") };
    if (SassFlow.layers().view === "blocks" && SassFlow.renderBlocks)
      SassFlow.renderBlocks($("sass"), insns, F.flow, opts);
    else
      SassFlow.renderList($("sass"), insns, F.flow, opts);
  } else {
    if (window.SassFlow) SassFlow.wireLayers();
    const sd = $("sdCtl"); if (sd) sd.style.display = "none";   // diff mode needs the flow renderers
    if (window.SassFlow) SassFlow.clearCurrent("noflow");   // hover layers must not use stale flow
    if (window.SassDiff && SassDiff.noFlow) SassDiff.noFlow();   // no diff here: no stale counts
    Panes.renderInsns($("sass"), insns, { parts: DATA.parts, gutter: "addr",
                                          wrap: wrapRegs, keep: keepScroll });
  }
  // Untracked rows dim as the exception; with no part-carrying row on screen dimming distinguishes nothing and
  // would make the pane "pop" when the split lands.
  $("sass").classList.toggle("lp-nopartlayer",
    !insns.some(x => x.part != null));
  // a new listing: row indexes readers hold name other rows now
  if (listingKey() !== ROWEV.listing) emitRowHover(null, instructionRowAt(pinnedRowIndex()));
  placeRowStack();
  // Last, and the veil after the find bar: an inline-SASS build must not show its marker loops as output.
  window.SassSearch?.rendered();
  applyPrePatchVeil();
  keepPatchedSassSnapshot();
  window.OutputPane?.sassRendered?.();
  window.LaunchPanel?.paintLoopsLegend?.();
  if (insns?.length) window.KBootMark?.("sass");
  window.SrcView?.sassDrawn?.();          // Monaco's first run waits for these rows' paint (srcview.js letMonacoRun)
}

// The padding toggle only changes which rows draw, so it skips the full rebuild (pins, trace refetch).
function refreshTailHiding() {
  const F = DATA && FUNC ? functionSection(FUNC) : null;
  if (!F) return;
  deriveSassRows(F);
  buildLineAttr();
  renderSass();
  if (srcHeat || (Panes.origHoverMode && Panes.origHoverMode() !== "hover"))
    paintSrcParts();
  if (window.LatView && LatView.setFunction) LatView.setFunction(artifactData(), FUNC);
}
if (window.SassTail && SassTail.onChange) SassTail.onChange(refreshTailHiding);

let ptxStartedAt = performance.now(), ptxOwner = null;
function renderPtx() {
  ptxLineRows = {}; ptxLineSrc = {};
  if (ptxOwner !== DATA) { ptxOwner = DATA; ptxStartedAt = performance.now(); }
  // The PTX section may not have travelled yet (SECTION_LIMIT): say so rather than "0 insns".
  if (sectionDeferred("ptx_insns")) {
    $("ptxCount").innerHTML = KElapsed.wait("loading…", ptxStartedAt);
    $("ptx").innerHTML = '<div class="ll-filenote">' + KElapsed.wait("fetching this function\'s PTX…", ptxStartedAt) + '</div>';
    return;
  }
  // a view that lives only in this page (browserkernel.js) carries no PTX
  if (window.KBrowserKernel && KBrowserKernel.active()) {
    $("ptxCount").textContent = "";
    $("ptx").innerHTML = '<div class="ll-filenote">' + esc(KBrowserKernel.NO_PTX) + ".</div>";
    return;
  }
  // PTX belongs to the compile, also while SASS shows an active patch.
  const insns = (COMPILE_FUNCTIONS[FUNC] || {}).ptx_insns || [];
  // Phase A builds PTX only while this pane is open (liveedit.js need_ptx). `ptx_source: null`: no `nvcc -ptx`
  // ran; "": one ran and produced nothing.
  if (!insns.length && isPartialArtifact(DATA) && DATA.ptx_source === null) {
    $("ptxCount").textContent = "not built yet";
    $("ptx").innerHTML = '<div class="ll-filenote">PTX is built with the full artifact, so ' +
      'this pane fills when that build lands; <b>the machine code already on ' +
      'screen is unaffected</b>.</div>';
    return;
  }
  $("ptxCount").textContent = `${insns.filter(x => x.label == null).length} inst`;
  insns.forEach((x, i) => {
    const k = ptxRowKey(x);
    if (!k) return;
    (ptxLineRows[k] || (ptxLineRows[k] = [])).push(i);
    if (x.src_line > 0 && ptxLineSrc[k] == null) ptxLineSrc[k] = x.src_line;
  });
  ptxLineOwner = { data: DATA, func: FUNC, plain: plainActive() };
  forgetPtxLineClasses(Object.keys(ptxLineRows));
  Panes.renderInsns($("ptx"), insns, { parts: DATA.parts, gutter: "idx", lineKeyOf: ptxRowKey });
  // a line only the PTX names joins the editor too (annotateOrigLL)
  if (Object.keys(ptxLineRows).some(k => !lineAttr[k])) annotateOrigLL();
}
// line key -> the PTX pane's rows (data-i) that join it, as lineAttr holds the SASS rows (app_lines.js), for the
// build, function and mode renderPtx drew them for: a hidden PTX pane is not redrawn on a switch, so its rows of
// another function never join this one's lines (livePtxLineRows)
let ptxLineRows = {}, ptxLineSrc = {}, ptxLineOwner = null;
function livePtxLineRows() {
  const o = ptxLineOwner;
  return o && o.data === DATA && o.func === FUNC && o.plain === plainActive() ? ptxLineRows : {};
}
// The original line of a key the live PTX rows carry, from the rows' own src_line: a line ptxas gave no SASS row
// (an Inline SASS block's generated lines, a statement merged into another line's SASS) has no SASS src_line, and
// without this one it lit no source line (classifyLineKey, app_lines.js).
function ptxSrcLine(key) {
  return livePtxLineRows()[key] ? ptxLineSrc[key] ?? null : null;
}
// A PTX row with no part joins its source line by the key a SASS row of this mode carries: the build's line, or
// with plain lineinfo on the original line, as the plain overlay's SASS rows are keyed (deriveSassRows).
function ptxRowKey(x) {
  if (x.label != null || x.part != null || !x.file || !(x.line > 0)) return null;
  return x.file + ":" + (plainActive() && x.src_line > 0 ? x.src_line : x.line);
}

// A part's label is its FIRST binding's, as partForBinding.indexOf(p) gave it (bindingForPart keeps the last one).
// The map is built once per partForBinding, which app_load.js replaces whole on every load.
let firstBindingOf = null;            // { list: partForBinding, map: part -> its first binding's index }
function bindingLabelForPart(p) {
  if (!firstBindingOf || firstBindingOf.list !== partForBinding) {
    const map = new Map();
    partForBinding.forEach((q, i) => { if (!map.has(q)) map.set(q, i); });
    firstBindingOf = { list: partForBinding, map };
  }
  const bi = firstBindingOf.map.get(p);
  if (bi != null) return bindings[bi].label;
  const part = DATA.parts[p];
  return part ? (part.temp || part.text) : `#${p}`;
}

// A binding earns a row only when it defines a value; the SASS pane already maps control bindings' lines.
function isValueBinding(b) {
  return /^t\d+$/.test(b.label || "") || !!b.decl || !!b.assign;
}

// fused/CSE is a guess about where a vanished value went; no_register_output is a fact.
function isSpecBinding(b) {
  return b.classification === "fused"
    || (!b.home && b.classification !== "register" && b.classification !== "shared_memory");
}

// The speculative ↩ target lives in the tail cell so the register/status tokens stay aligned.
function regStatusHtml(b) {
  let tok;
  if (b.store_value)
    // a store shows its value register and its address register(s) distinctly
    tok = `<span class="r" title="Register holding the value the ST writes to ${esc(b.label)}" data-tip="help">value ${esc(b.store_value)}</span>` +
      ((b.store_addr || []).length
        ? ` <span class="addr" title="Address register(s) of the store: they hold the memory address, not the value" data-tip="help">addr ${b.store_addr.map(esc).join(" ")}</span>` : "");
  else if (b.classification === "no_register_output")
    tok = `<span class="nro" title="has attributed SASS but no writable register dest (stores/branches/EXIT)" data-tip="help">no output</span>`;
  else if (b.classification === "shared_memory")
    tok = `<span class="shared" title="A __shared__ declaration: a shared-memory allocation with no SASS of its own" data-tip="help">shared</span>`;
  else if (b.classification === "contracted")
    // Contracted into a later consumer: only operand setup is attributed, no home register (docs/REGISTER_MAPPING.md).
    tok = `<span class="fusedspec" title="The op was contracted into a later instruction, so it has no home register here" data-tip="help">contracted</span>`;
  else if (isSpecBinding(b)) {
    if (b.cse_of != null)
      tok = `<span class="fusedspec" title="A guess: no SASS here. Most likely an earlier identical load was reused (CSE).">CSE&#39;d(?)</span>`;
    else
      tok = `<span class="fusedspec" title="A guess: no SASS is attributed here.">fused(?)</span>`;
  }
  else tok = b.home ? `<span class="r">${esc(b.home)}</span>` : `<span class="none">—</span>`;
  return `<span class="b-arrow">&rarr;</span> ${tok}`;
}

function regStatusTail(b) {
  const bits = [];
  if ((b.connected || []).length)
    bits.push(`<span class="c" title="Registers written while computing this line: the variable or an intermediate" data-tip="help">${b.connected.map(r => "+" + esc(r)).join(" ")}</span>`);
  const tgt = b.cse_of != null ? b.cse_of : b.fused_into;
  if (isSpecBinding(b) && tgt != null)
    bits.push(`<span class="b-spec" title="A guessed target">&#8617; ${esc(bindingLabelForPart(tgt))}</span>`);
  if (b.unrolled_suspect)
    bits.push(`<span class="flag" title="multiple instruction clusters (loop unrolling?) — home is ambiguous">⚠unrolled?</span>`);
  return bits.join(" ");
}

// The expression column shows the split-form statement ptxas saw (from parts[p].out_line), not the
// original subexpr, which becomes the row tooltip. Multi-file: the part's own file's split source.
// The last source's lines: the register pane asks once per binding, and re-splitting 200 KB each time was 430 ms.
let splitLinesMemo = { src: null, lines: [] };
function splitLinesForPart(part) {
  const f = (part && part.file) || MAIN;
  const fd = FILES.find(x => x.path === f) || FILES.find(x => x.path === MAIN) || FILES[0];
  const src = (fd && fd.split_source) || (DATA && DATA.split_source) || "";
  if (splitLinesMemo.src !== src) splitLinesMemo = { src, lines: src.split("\n") };
  return splitLinesMemo.lines;
}
// joins continuation lines until ';' or '{' (mirrors regmap._statement_text)
function splitStatementText(part) {
  const lines = splitLinesForPart(part), ol = part && part.out_line;
  if (!ol) return "";
  const buf = [];
  for (let i = ol - 1; i < Math.min(ol - 1 + 8, lines.length); i++) {
    const s = (lines[i] || "").split("//")[0];
    buf.push(s);
    if (s.indexOf(";") >= 0 || s.indexOf("{") >= 0) break;
  }
  return buf.join(" ").trim();
}
// The first top-level assignment '=' (mirrors regmap._find_assign): skips ==, <=, >=, != but keeps <<= / >>=.
function assignPos(s) {
  for (let i = 0; i < s.length; i++) {
    if (s[i] !== "=") continue;
    if (s[i + 1] === "=") { i++; continue; }
    const prev = s[i - 1] || "";
    if ("<>!=".indexOf(prev) >= 0) {
      const prev2 = s[i - 2] || "";
      if (!("<>".indexOf(prev) >= 0 && prev2 === prev)) continue;
    }
    return i;
  }
  return -1;
}
function exprRhs(part) {
  const stmt = splitStatementText(part).replace(/;\s*$/, "").trim();
  const eq = assignPos(stmt);
  return eq >= 0 ? stmt.slice(eq + 1).trim() : "";
}
// name -> defining part, so an RHS temp renders as a token linking to its row
function buildNameToPart() {
  const m = {};
  bindings.forEach((b, i) => {
    const p = partForBinding[i];
    if (p == null) return;
    const nm = b.label;
    if (nm && !(nm in m)) m[nm] = p;      // first definition wins (shadowing is rare)
  });
  return m;
}
// Gaps between identifiers are escaped verbatim, so `<`, `>`, `&&` never break the markup.
function renderExprTokens(rhs, nameToPart, selfPart) {
  let out = "", last = 0, m;
  const re = /[A-Za-z_]\w*/g;
  while ((m = re.exec(rhs))) {
    out += esc(rhs.slice(last, m.index));
    const id = m[0], p = nameToPart[id];
    out += (p != null && p !== selfPart)
      ? `<span class="b-tok" data-part="${esc(p)}">${esc(id)}</span>`
      : esc(id);
    last = m.index + id.length;
  }
  return out + esc(rhs.slice(last));
}

// One CSS subgrid keeps NAME | EXPRESSION | REG/STATUS | TAIL aligned across rows.
function renderVars() {
  const nameToPart = buildNameToPart();
  // An import's map is line-level (regmap.build_line_register_map): a row per source line its SASS names, with
  // the line's text as its expression and the line's key, so a hover joins the line as a SASS row's does.
  const lineLevel = RM.level === "line";
  const rows = lineLevel ? ['<div class="vrow-empty">Line-level: an import has no split sub-expressions, so ' +
    "each source line binds the register its last SASS row writes.</div>"] : [];
  bindings.forEach((b, i) => {
    if (!lineLevel && !isValueBinding(b)) return;
    const p = partForBinding[i];
    const part = p != null ? DATA.parts[p] : null;
    const label = b.label || "";
    const isTemp = /^t\d+$/.test(label);
    // Clip the name so a long one cannot starve the expression column; a part `alias` shows first.
    const alias = part && part.alias;
    const shown = alias || label;
    const clipped = shown.length > 17 ? shown.slice(0, 16) + /* not a wait: an abbreviated value or static text. */ "…" : shown;
    const nameHtml = esc(clipped) +
      (alias && label && alias !== label
        ? ` <span class="b-alias2" title="split-form temp for ${esc(alias)}" data-tip="help">${esc(label)}</span>` : "");
    const nameTitle = clipped === shown ? "" : alias ? `${alias} (temp ${label})` : label;
    const dtypeHtml = (part && part.dtype != null)
      ? `<span class="dtype b-dtype" title="C++ type of this value" data-tip="help">${esc(part.dtype)}</span> ` : "";
    const rhs = part ? exprRhs(part) : "";
    const exprHtml = rhs ? renderExprTokens(rhs, nameToPart, p) : lineLevel ? esc(lineTextFor(b.file, b.line)) : "";
    rows.push(
      `<div class="vrow${isSpecBinding(b) ? " spec" : ""}" data-binding="${i}"` +
        `${p != null ? ` data-part="${esc(p)}"` : ""}${lineLevel ? ` data-lk="${escAttr(b.file + ":" + b.line)}"` : ""}>` +
        `<span class="b-name ${isTemp && !alias ? "b-temp" : "b-var"}"${nameTitle ? ` title="${escAttr(nameTitle)}"` : ""}>${nameHtml}</span>` +
        // The full expression's title sits on its text, not around the type chip, so the chip's tip shows alone.
        `<span class="b-expr">${dtypeHtml}<span title="${escAttr(b.subexpr || "")}">${exprHtml}</span></span>` +
        `<span class="b-reg">${regStatusHtml(b)}</span>` +
        `<span class="b-tail">${regStatusTail(b)}</span>` +
      `</div>`);
  });
  // an import made before its map was line-level has none
  const why = !isImportedArtifact(DATA) ? "."
    : lineLevel ? ": none of its SASS rows names a source line."
    : ": it was imported before CUDA Explorer mapped an import's registers by line, so import it again.";
  $("vars").innerHTML = (bindings.length ? rows.join("") : "") ||
    `<div class="vrow-empty">This function has no register map${why}</div>`;
  Panes.wireHover($("vars"));
}

function renderRF() {
  const regs = Object.keys(byReg).sort((a, b) => regSortKey(a) - regSortKey(b));
  let html = '<tr><th>reg</th>' +
    '<th title="Destination of the last SASS instruction on this line: almost always the variable" data-tip="help">value of</th>' +
    '<th title="Written while computing this line; (addr) is a store&#39;s address register, not the value" data-tip="help">used computing</th></tr>';
  for (const r of regs) {
    const uses = byReg[r];
    const home = uses.filter(u => u.role === "home").map(u =>
      `<span class="varchip home">${esc(u.label)}</span>`).join("");
    // store address registers go under "used computing", never "value of"
    const conn = uses.filter(u => u.role === "connected").map(u =>
      `<span class="varchip conn">${esc(u.label)}</span>`).join("") +
      uses.filter(u => u.role === "addr").map(u =>
        `<span class="varchip addr" title="Address register of a store to this variable: it holds the address, not the value" data-tip="help">${esc(u.label)} (addr)</span>`).join("");
    html += `<tr class="linkable" data-reg="${esc(r)}"><td class="regname">${esc(r)}</td><td>${home || "—"}</td><td>${conn || "—"}</td></tr>`;
  }
  $("rf").querySelector("tbody").innerHTML = html;
  // no register: the section would be a bare header under "no register map", so it steps out
  $("rf").style.display = regs.length ? "" : "none";
  if ($("rfHead")) $("rfHead").style.display = regs.length ? "" : "none";
}

function hasCseData() {
  if (!DATA) return false;
  if ((DATA.parts || []).some(p => p && p.cse_of != null)) return true;
  return Object.values(artifactData().functions).some(F =>
    ((F.register_map && F.register_map.bindings) || []).some(b => b.cse_of != null));
}

function renderLegend() {
  // nothing split: the role legend would be noise
  if (!(DATA.parts || []).length) {
    $("legend").innerHTML = '<span class="lgroles">no sub-expression parts — nothing was split in this kernel</span>';
    return;
  }
  let roles = '<span class="lgr lgr-hi">hovered</span>';
  if (Panes.depHighlightEnabled())
    roles += '<span class="lgr lgr-read">reads</span>' +
      '<span class="lgr lgr-readby">read by</span>';
  if (Panes.fusedHighlightEnabled()) {
    roles += '<span class="lgr lgr-fi">fused into(?) — speculative guess</span>' +
      '<span class="lgr lgr-ff">fused from(?) — speculative guess</span>';
    if (hasCseData())
      roles += '<span class="lgr lgr-cse" title="Value likely reused from an earlier identical load (CSE); not proven" data-tip="help">CSE reuse(?) — speculative guess</span>';
  }
  $("legend").innerHTML =
    '<details class="lg-fold"><summary>legend</summary>' +
    '<span class="lgroles">hover roles: ' + roles + '</span></details>';
}

// Register roles plus, with register dataflow on, the SASS def-use roles.
function ensureRegLegend() {
  if ($("reglegend")) return;
  const pane = $("regPane");
  if (!pane) return;
  const div = document.createElement("div");
  div.className = "legend reg-legend"; div.id = "reglegend";
  const head = pane.querySelector(":scope > h2");
  if (head) head.insertAdjacentElement("afterend", div);
  else pane.insertBefore(div, pane.firstChild);
}
function renderRegLegend() {
  ensureRegLegend();
  const el = $("reglegend");
  if (!el) return;
  if (!bindings.length && !Object.keys(byReg).length) { el.innerHTML = ""; return; }
  let html = '<span class="rl-title">register roles:</span>' +
    '<span class="rlr rlr-home" title="Destination of the last SASS instruction on this line: almost always the variable" data-tip="help">value of</span>' +
    '<span class="rlr rlr-conn" title="written while computing this line — the variable or an internal intermediary" data-tip="help">used computing</span>';
  if (regDataflow)
    html += '<span class="rlr rlr-prod" title="producer: nearest preceding write to the hovered register (its dest token is ringed)" data-tip="help">producer (def)</span>' +
      '<span class="rlr rlr-cons" title="consumer: a read of the hovered register up to the next write" data-tip="help">consumer (use)</span>';
  el.innerHTML = '<details class="lg-fold"><summary>legend</summary>' +
    html + '</details>';
}

// Painted here and by sassflow.js def-use, cleared from both: one named paint set, no document sweep.
const regMarks = Panes.marks("reg");
function clearRegHl() {
  regMarks.clear();
  if (window.SassFlow) SassFlow.clearFlowHl();
}

// Register def-use by linear scan over sassInsns: the producer (nearest earlier write, or i when it only writes R)
// and consumers up to the next write. Labels make it approximate and only GPR reads count.
function applyDefUse(i, R, role) {
  const insns = sassInsns;
  const cur = insns[i];
  if (!cur || cur.label != null) return;
  const has = (a) => Array.isArray(a) && a.indexOf(R) >= 0;
  const reads = role ? role !== "write" : has(cur.srcs);
  let producer = null;
  for (let k = reads ? i - 1 : i; k >= 0; k--) {
    const ins = insns[k];
    if (!ins) break;
    if (ins.label != null) continue;
    if (has(ins.dests)) { producer = k; break; }
  }
  // An RMW is the last consumer of the old value, then ends the live range.
  const consumers = [];
  for (let k = (producer == null ? 0 : producer + 1); k < insns.length; k++) {
    const ins = insns[k];
    if (!ins) break;
    if (ins.label != null) continue;
    if (has(ins.srcs)) consumers.push(k);
    if (has(ins.dests)) break;
  }
  if (producer != null) {
    const pr = sassRow(producer);
    if (pr) {
      regMarks.add(pr, "dfx-prod");
      regMarks.add(pr.querySelector(`.reg[data-reg="${R}"][data-role="write"], .reg[data-reg="${R}"][data-role="readwrite"]`), "dfx-def");  // dest leads
    }
  }
  consumers.forEach(k => {
    const cr = sassRow(k);
    if (!cr) return;
    regMarks.add(cr, "dfx-cons");
    cr.querySelectorAll(`.reg[data-reg="${R}"][data-role="read"], .reg[data-reg="${R}"][data-role="readwrite"]`)
      .forEach(t => regMarks.add(t, "dfx-use"));
  });
}

const insnsPartIndex = new WeakMap();
const flowPartIndex = new WeakMap();
const linearDepsCache = new WeakMap();
function getInsnsPartMap(insns) {
  let m = insnsPartIndex.get(insns);
  if (!m) {
    m = new Map();
    insns.forEach((ins, i) => {
      if (!ins || ins.label != null || ins.part == null) return;
      let a = m.get(ins.part);
      if (!a) m.set(ins.part, (a = []));
      a.push(i);
    });
    insnsPartIndex.set(insns, m);
  }
  return m;
}
function getFlowPartMap(M, insns) {
  let m = flowPartIndex.get(M);
  if (!m) {
    m = new Map();
    insns.forEach((ins, i) => {
      if (!ins || ins.label != null || ins.part == null || M.idxOf[i] == null) return;
      let a = m.get(ins.part);
      if (!a) m.set(ins.part, (a = []));
      a.push(M.idxOf[i]);
    });
    flowPartIndex.set(M, m);
  }
  return m;
}
function getLinearDeps(insns) {
  let g = linearDepsCache.get(insns);
  if (!g) {
    const lastDef = new Map(), depsByUse = new Map(), depsByDef = new Map();
    for (let i = 0; i < insns.length; i++) {
      const ins = insns[i];
      if (!ins || ins.label != null) continue;
      for (const R of (ins.srcs || [])) {
        const d = lastDef.get(R);
        if (d == null) continue;
        let uList = depsByUse.get(i); if (!uList) depsByUse.set(i, (uList = []));
        let dList = depsByDef.get(d); if (!dList) depsByDef.set(d, (dList = []));
        uList.push(d); dList.push(i);
      }
      for (const R of (ins.dests || [])) lastDef.set(R, i);
    }
    g = { depsByUse, depsByDef };
    linearDepsCache.set(insns, g);
  }
  return g;
}

// "sass dependencies": real SASS def-use for a hovered part, never split-semantics reads (panes.js skips them for
// the sass group); exact with flow data (CFG reaching-defs), else a linear scan labelled approx.
function applySassPartDeps(p) {
  if (!Panes.depHighlightEnabled("sass")) return;
  if (!DATA || !FUNC) return;
  const mark = (arrI, cls, title) => {
    const r = sassRow(arrI);
    if (!r || r.classList.contains("lp-hi")) return;
    Panes.markRole(r, cls, title);       // panes.js clears role and title together
  };
  const F = functionSection(FUNC);
  const flowCur = (window.SassFlow && SassFlow.hasFlow(F)) ? SassFlow.current() : null;
  if (flowCur && flowCur.flow === F.flow) {
    const M = flowCur.M, insns = flowCur.insns;
    const mineList = getFlowPartMap(M, insns).get(p);
    if (!mineList || !mineList.length) return;
    const mine = new Set(mineList);
    const prod = new Set(), cons = new Set();
    mine.forEach(idx => {
      (M.depsByUse.get(idx) || []).forEach(([d]) => { if (!mine.has(d)) prod.add(d); });
      (M.depsByDef.get(idx) || []).forEach(([u]) => { if (!mine.has(u)) cons.add(u); });
    });
    prod.forEach(d => mark(M.arrOf[d], "lp-read",
      "produces a register value this part reads (exact def-use)"));
    cons.forEach(u => mark(M.arrOf[u], "lp-readby",
      "consumes a register value this part writes (exact def-use)"));
  } else {
    const insns = sassInsns;
    const mineIdx = getInsnsPartMap(insns).get(p);
    if (!mineIdx || !mineIdx.length) return;
    const mine = new Set(mineIdx);
    const { depsByUse, depsByDef } = getLinearDeps(insns);
    const prod = new Set(), cons = new Set();
    for (const i of mineIdx) {
      for (const k of (depsByUse.get(i) || [])) if (!mine.has(k)) prod.add(k);
      for (const k of (depsByDef.get(i) || [])) if (!mine.has(k)) cons.add(k);
    }
    prod.forEach(k => mark(k, "lp-read",
      "produces a register value this part reads (approximate)"));
    cons.forEach(k => mark(k, "lp-readby",
      "consumes a register value this part writes (approximate)"));
  }
}

// `how.repaint`: the same part re-marked over rows a windowed pane just painted. `how.still`: the same highlight
// re-run when a pin is reapplied, which moves no pane and switches no tab.
function onPart(p, part, how) {
  clearLineHl();
  // A part in another file switches the tabs and re-applies the highlight, so the link never dead-ends; with no jump
  // for the pane the highlight came from (how.from) the tab stays, unless the caller asked for the jump (how.jump).
  if (!switchingFile && p != null && part && FILES.length > 1 && fileOf(p) !== activeFile && !(how && how.still)
      && (Panes.jumpFollows(how && how.from) || (how && how.jump))) {
    switchingFile = true;
    try {
      setActiveFile(fileOf(p));
      // the re-issue keeps the pane the click or hover landed in (how.stay) where it is
      Panes.highlightPart(p, { force: true, scroll: true, jump: !!(how && how.jump), pick: !!(how && how.pick),
                               origin: how && how.origin, from: how && how.from, stay: how && how.stay });
    } finally { switchingFile = false; }
    return;
  }
  clearRegHl();
  if (!(how && how.repaint)) paintSrcHover(p, how);
  // plain mode: a part-origin hover joins its SASS rows through the split attribution
  if (plainActive()) markPlainJoins(p != null ? [p] : []);
  if (p == null || !part) return;
  footKey(partKey(p));
  const bi = bindingForPart[p];
  if (bi != null) {
    // a Source-pane hover or pin lights the part's SASS rows only: its binding's registers lit across the listing read
    // as a second, unrelated highlight
    if (!(how && how.origin === "source")) applyBindingRegs(bi);
  }
  applySassPartDeps(p);
}

// The hover's lookups, indexed (SRCSASS-1): a document query per register cost 1.1-2.7 s a hover on 8k
// instructions. A MutationObserver drops the maps when register tokens or binding rows change.
const hoverIndex = (() => {
  const SEL = ".reg[data-reg], .vrow[data-binding]";
  let regs = null, rows = null, obs = null;
  const touches = (n) => n.nodeType === 1 && (n.matches(SEL) || !!n.querySelector(SEL));
  const stale = (recs) => recs.some(r => r.type === "attributes"
    || [...r.addedNodes].some(touches) || [...r.removedNodes].some(touches));
  function fresh() {
    if (!obs && typeof MutationObserver === "function" && document.body) {
      obs = new MutationObserver((recs) => { if (regs && stale(recs)) regs = rows = null; });
      obs.observe(document.body, { childList: true, subtree: true, attributes: true,
                                   attributeFilter: ["data-reg", "data-binding"] });
    }
    if (obs && regs && stale(obs.takeRecords())) regs = rows = null;
    if (regs && obs) return;
    regs = new Map(); rows = new Map();
    document.querySelectorAll(SEL).forEach(e => {
      const reg = e.classList.contains("reg") ? e.getAttribute("data-reg") : null;
      if (reg != null) {
        const a = regs.get(reg) || regs.set(reg, []).get(reg);
        a.push({ e, inSass: !!e.closest("#sass") });
      }
      if (e.classList.contains("vrow") && e.hasAttribute("data-binding")) {
        const k = e.getAttribute("data-binding");
        (rows.get(k) || rows.set(k, []).get(k)).push(e);
      }
    });
  }
  return {
    regs(R) { fresh(); return regs.get(String(R)) || []; },
    rows(b) { fresh(); return rows.get(String(b)) || []; },
  };
})();

function applyBindingRegs(idx) {
  const b = bindings[idx];
  const regsAs = (R, cls) => hoverIndex.regs(R).forEach(t => regMarks.add(t.e, cls));
  hoverIndex.rows(idx).forEach(e => regMarks.add(e, "active"));
  if (b.home) {
    regsAs(b.home, "home");
    regMarks.add(document.querySelector(`#rf tr[data-reg="${b.home}"]`), "active");
  }
  (b.connected || []).forEach(c => regsAs(c, "conn"));
  // a store's address registers get their own (dashed) mark: not the value
  (b.store_addr || []).forEach(a => regsAs(a, "addrreg"));
}

function activateReg(R, instructionToken) {
  clearRegHl();
  hoverIndex.regs(R).forEach(t => {
    if (!instructionToken || !t.inSass) regMarks.add(t.e, "active");
  });
  regMarks.add(document.querySelector(`#rf tr[data-reg="${R}"]`), "active");
  const uses = byReg[R] || [];
  uses.forEach(u => {
    if (u.role !== "home") return;
    hoverIndex.rows(u.binding).forEach(e => regMarks.add(e, "active"));
  });
}

// Shared by hover and click-to-pin; register dataflow gates def-use on SASS tokens, the `deps` pill only part deps.
function hoverReg(reg, arrI) {
  activateReg(reg.dataset.reg, arrI != null || !!reg.closest("#sass"));
  regMarks.add(reg, "active");
  const tokenRow = reg.closest("#sass .row[data-i]");
  if (arrI != null || tokenRow) sassRowShown(arrI ?? +tokenRow.dataset.i);
  // Def-use only for SASS instruction tokens: exact with flow data (sassflow.js), else the linear scan.
  if (regDataflow && reg.classList.contains("reg")) {
    const row = reg.closest("#sass .row[data-i]");
    const i = arrI ?? (row ? +row.dataset.i : null);
    if (i != null) {
      const flowOn = window.SassFlow && SassFlow.active();
      if (flowOn) SassFlow.applyDefUseExact(i, reg.dataset.reg, reg.dataset.role);
      else applyDefUse(i, reg.dataset.reg, reg.dataset.role);
    }
  }
}

// The selected instruction owns register paint; its source still lights, but bindings do not expand it.
function applySassInstruction(i, hover) {
  clearRegHl();
  if (window.SassFlow) SassFlow.applyInstructionDeps(i, sassInsns);
  // the row's source frames are a join: a SASS row hover makes it only with nav.jumpSass = hover
  if (window.SrcLevels && !(hover && !Panes.jumpOnHover("sass"))) SrcLevels.setRow(i);
  sassRowShown(i);
}
// The row the SASS footer describes; a selection's paint calls it too, since a pin freezes hovers.
function sassRowShown(i) {
  if (window.SassFlow) SassFlow.appendLiveInfo(i);
  footRow(i);
}
// A SASS row, always: a pin re-applies this with a row a windowed repaint may have detached, so the pane is named.
// pick: the click itself (apply(true) in panes_highlight.js pinAnchor), which opens a folded line and may jump; the
// pin's re-run (a repaint, a settings change) is still and moves no pane.
function selectSassInstruction(row, pick) {
  if (row.dataset.part != null)
    Panes.highlightPart(+row.dataset.part, {srcEl: row, force: true, scroll: false, from: "sass", pick: !!pick,
                                            still: !pick, stay: row.closest(".lp-follow")});
  else if (row.dataset.lk) applyLineHl(row.dataset.lk, row, pick ? { pick: true } : { still: true }, "sass");
  applySassInstruction(+row.dataset.i);
  if (pick) revealPickedRow(+row.dataset.i);
}

function hoverBinding(bi) {
  clearRegHl();
  applyBindingRegs(bi);
}

document.addEventListener("mouseover", e => {
  if (Panes.pinActive()) return;
  const reg = e.target.closest(".reg[data-reg], #rf tr[data-reg]");
  if (reg) { hoverReg(reg); return; }
  const instruction = e.target.closest("#sass .row[data-i]");
  if (instruction) { applySassInstruction(+instruction.dataset.i, true); return; }
  const bind = e.target.closest(".vrow[data-binding]:not([data-part])");
  if (bind) hoverBinding(+bind.dataset.binding);
});
// An opcode the arrows reach describes its row in the footer and REGS, as the pointer over it does.
document.addEventListener("focusin", e => {
  if (Panes.pinActive()) return;
  const op = e.target.closest && e.target.closest("#sass .row[data-i] .op-isa");
  if (op) applySassInstruction(+op.closest(".row[data-i]").dataset.i, true);
});
["regPane", "sassPane"].forEach(id => $(id).addEventListener("mouseleave", () => {
  if (Panes.pinActive()) return;
  clearRegHl();
}));

// Click-to-pin anchors beyond [data-part]; a register token inside a part row pins the register, as hover does.
Panes.registerPinResolver(t => {
  const reg = t.closest(".reg[data-reg], #rf tr[data-reg]");
  if (reg) {
    const row = reg.closest("#sass .row[data-i]");
    const i = row ? +row.dataset.i : null;
    const token = row ? [...row.querySelectorAll(".reg")].indexOf(reg) : null;
    const resolveEl = () => i == null ? reg : sassRow(i)?.querySelectorAll(".reg")[token];
    // local: a register's def-use lights SASS and the register file only, so a maximise of the Source or PTX view
    // releases it (Panes.pinIsLocal)
    return {el: reg, resolveEl, local: true, apply: () => hoverReg(resolveEl() || reg, i)};
  }
  const instruction = t.closest("#sass .row[data-i]");
  // local when the row has neither a part nor a line: selectSassInstruction then lights SASS only
  if (instruction) return {el: instruction, resolveEl: () => sassRow(+instruction.dataset.i),
                           local: instruction.dataset.part == null && !instruction.dataset.lk,
                           apply: (pick) => selectSassInstruction(instruction, pick)};
  const bind = t.closest(".vrow[data-binding]:not([data-part])");
  // a line-level binding (an import's) is also its source line, which lights first, its registers after
  if (bind) return { el: bind, apply: (pick) => {
    if (bind.dataset.lk) applyLineHl(bind.dataset.lk, bind, pick ? { pick: true } : { still: true }, "source");
    hoverBinding(+bind.dataset.binding);
  } };
  const lk = t.closest("[data-lk]");
  if (lk && !t.closest("[data-part]")) {
    const from = Panes.jumpPaneOf(lk) || "sass";   // decided at the pin: a re-apply may hold a detached row
    // the click's apply is a pick, so it never takes applyLineHl's early return for a line already lit
    return { el: lk, apply: (pick) => applyLineHl(lk.dataset.lk, lk, pick ? { pick: true } : { still: true }, from) };
  }
  return null;
});
