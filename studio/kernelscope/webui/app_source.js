"use strict";
// Pane registration, the source view, its inline-SASS decorations and view preferences,
// the compile-time advisor and CUDA trace status badges.

function registerPanes() {
  // First use shows Source and SASS only. "orig" is the unified Monaco source pane; its id stays so saved layouts carry over.
  Panes.registerPane("diff", { title: "Diff", el: $("diffPane"), weight: 1, order: -1, zone: "main", defaultVisible: false,
    depGroup: "diff", settings: "diff" });
  Panes.registerPane("orig",  { title: "Source",    el: $("srcPane"),   weight: 1,   order: 0, zone: "main", defaultVisible: true, depGroup: "orig", settings: "source" });
  // minBeside: the gutter columns take ~400 px, so beside the ISA atlas the SASS pane keeps 560 px.
  Panes.registerPane("sass",  { title: "SASS",      el: $("sassPane"),  weight: 1,   order: 1, zone: "main", defaultVisible: true, depGroup: "sass", settings: "sass",
    settingsTitle: "SASS pane settings", minBeside: { atlas: 560 } });
  Panes.registerPane("regs",  { title: "Bindings",  el: $("regPane"),   weight: 1,   order: 2, zone: "main", defaultVisible: false, advanced: true });
  Panes.registerPane("split", { title: "Split Source", el: $("splitPane"), weight: 1.1,  order: 3, zone: "main", defaultVisible: false, settings: "source", advanced: true });
  Panes.registerPane("ptx",   { title: "PTX",       el: $("ptxPane"),   weight: 1,    order: 4, zone: "main", defaultVisible: false });
  // the plain editor beside Source (editorpane.js): off by default, and in no pane group, so no hover reaches it
  Panes.registerPane("editor", { title: "Editor", el: $("editorPane"), weight: 1, order: 0.5, zone: "main", defaultVisible: false,
    depGroup: "editor" });
  if (window.KToolbar) {
    // settings: the Settings section behind the drawer's "All … settings…" door (panes.js mounts no gear of its own
    // in a pane whose header has a toolbar)
    KToolbar.attach($("srcPane"), { key: "src", title: "Source", settings: "source", twoLines: true });
    KToolbar.attach($("sassPane"), { key: "sass", title: "SASS", settings: "sass" });
  }
  if (window.SassEditor) SassEditor.register();
  if (window.LatView) LatView.register();
  if (window.LiveEdit) LiveEdit.register();
  if (window.SrcIde) SrcIde.register();
  if (window.OutputPane) OutputPane.register();
  if (window.CrossVal) CrossVal.register();
  // Last on purpose: the launch panel's first paint reads LiveEdit's artifact name and SassEdit's patch stack.
  if (window.LaunchPanel) LaunchPanel.register();
  Panes.onHighlight(onPart);
  Panes.onSettingsChange(() => { if (DATA) renderLegend(); });
  wireSrcView();
}

// The editor's hovers and presses go through Panes.highlightPart and applyLineHl, as every other pane's do, and the
// other panes follow them as their jump settings say. The editor itself never scrolls under its own pointer: while one
// runs, fromEditorPointer is true, and paintSrcHover and applyLineHl reveal nothing in the editor. A press there once
// brought a line outside the editor's middle half to the middle under a pointer that had not moved, so a
// double-click's second press landed on another line and selected nothing.
let fromEditorPointer = false;
const byEditorPointer = (fn) => (...args) => {
  fromEditorPointer = true;
  try { return fn(...args); } finally { fromEditorPointer = false; }
};

// Keep the drawn decorations through a queued automatic build and until its active cubin's mapping is known.
// Unbuilt manual edits clear them, so that wait keeps an empty gutter until the replacement is ready.
function sourceMarksPending() {
  const L = window.LiveEdit;
  const building = !!L?.isBuildingCurrent?.();
  const queued = !!(L?.isDirty() && L?.isAutoBuildPending?.());
  if (L?.isDirty() && !building && !queued) return false;
  return !!(DATA && (building || queued ||
    isPartialArtifact(DATA) || isPreVerifyArtifact(DATA) ||
    (typeof activeSassUnknown === "function" && activeSassUnknown()) ||
    (typeof INSASS_ACTIVE_LOADING !== "undefined" && INSASS_ACTIVE_LOADING) ||
    (typeof INSASS_PATCHING !== "undefined" && INSASS_PATCHING &&
      INSASS_PATCHING.name === String(loadedFile || "").replace(/\.json$/, ""))));
}
// Whether the Source pane shows the very text of its file in the artifact on screen, and the SASS pane that
// artifact's own rows, so a SASS row's hover or click lights its source span there and a Source hover or click its
// SASS rows. A build of that same text (the Build button again, the split refine's rebuild, an automatic build), the
// parts view before a build's proof, and an active-SASS ask leave it true: the artifact on screen maps the text until
// a new one lands. sourceMarksPending, which also holds the marks steady through those, turned every join off until
// they settled, so hover and select stopped lighting the Source and came back by themselves. It is false
// for any other text (an edit, built or not, or a sweep save that rebased the editor's text while this artifact
// stayed), for a function's unsplit view, and while the SASS pane holds an earlier build's rows under the
// inline-SASS veil, whose parts and line keys are not this artifact's.
function sourceJoins() {
  const fd = DATA && !isPartialArtifact(DATA) && !window.LiveEdit?.isDirty() &&
    !$("sassPane")?.classList.contains("insass-veiled") && activeFileDef();
  return !!fd && !!window.SrcView && SrcView.getText() === (fd.orig_source || "");
}
// The Source pane, the host of a pin a click there made, so hiding the pane releases it (panes.js setVisible): such a
// pin has no element of its own, and inside an inline __sass__ block no box either.
const srcPaneHost = () => document.getElementById("srcPane");
function refreshSourceMarks() {
  document.body.classList.toggle("src-building", !!window.LiveEdit?.isBuildingCurrent?.());
  if (!DATA || sourceMarksPending()) return;
  paintSrcParts();
  paintInlineSassDecos();
  annotateOrigLL();
}
document.addEventListener("kscope:inline-sass-patching", (e) => {
  if (e.detail && e.detail.phase === "end") queueMicrotask(refreshSourceMarks);
});
document.addEventListener("kscope:source-mapping-ready", refreshSourceMarks);
document.addEventListener("kscope:active-sass-settled", refreshSourceMarks);

function wireSrcView() {
  if (!window.SrcView) return;
  // Monaco loads async, so the first artifact can arrive before the editor exists.
  SrcView.onReady(() => { if (DATA) renderActiveOrig(); });
  // A build hands off to an inline patch in this task, so paint after that handoff is known.
  if (window.LiveEdit) LiveEdit.onDirty(() => {
    if (!DATA) return;
    queueMicrotask(refreshSourceMarks);
    syncTabStrips();
  });
  KSettings.on("edit.autoRecompile", () => queueMicrotask(refreshSourceMarks));
  SrcView.onHover(byEditorPointer((off, line, zone) => {
    if (!DATA) return;
    // A pinned highlight freezes hover input; the editor's hover-null must not release the pin.
    if (Panes.pinActive()) return;
    if (!sourceJoins()) return;
    if (!Panes.origHoverEnabled()) return;
    if (!Panes.jumpOnHover("source")) return;   // nav.jumpSource select or no jump: only a click joins the panes
    // The editor is no hover container: a stale hoverBox would exempt the last pane from follow-scroll.
    if (Panes.clearHoverBox) Panes.clearHoverBox();
    const L = window.SrcLevels;
    if (L) L.setRow(null);
    if (off == null) {
      Panes.highlightPart(null, { force: true });
      if (L) L.clearLine();
      return;
    }
    if (zone === "gutter") {
      // the whole line's join (wholeLineByGutterOnly): a line key lights the line wherever it is attributed (SASS,
      // Split Source, the IR ladder) with the rows inlined there; a line no key owns, the rows its stack names
      const key = editorLineKey(line);
      if (key) { applyLineHl(key, null, null, "source"); if (L) L.augment(line, true); return; }
      if (L && L.hoverLine(line, undefined, true)) footKey("l:" + activeFile + ":" + line);
      return;
    }
    const t = srcTargetAt(off, line);
    if (t && t.part != null) {
      if (curLK != null) clearLineHl();
      Panes.highlightPart(t.part, { origin: "source" });
      if (L) L.augment(line);
      return;
    }
    if (wholeLineByGutterOnly(off, line)) {
      if (curLK != null) clearLineHl();
      Panes.highlightPart(null, { force: true });
      if (L) L.clearLine();
      return;
    }
    if (t && t.key) { applyLineHl(t.key, null, null, "source"); if (L) L.augment(line); return; }
    if (L && L.hoverLine(line)) { footKey("l:" + activeFile + ":" + line); return; }
    // __sass__ body fallback: before the patch a body line delegates to the block's marker-loop part.
    const fb = inlineSassBodyPart(line);
    if (fb != null) {
      if (curLK != null) clearLineHl();
      Panes.highlightPart(fb, { origin: "source" });
    }
  }));
  // Monaco's DOM targets carry no data-part, so the editor pins programmatically. A press pins and lights as a click in
  // any other pane does, and like a hover it reveals nothing in the editor (fromEditorPointer).
  SrcView.onMouseDown(byEditorPointer((off, line, zone) => {
    if (!sourceJoins()) return;
    if (zone === "gutter") {
      const key = editorLineKey(line);
      if (key) { pinLineKey(key, line, true); return; }
      const hit = window.SrcLevels ? SrcLevels.pinHit(line, true) : null;
      if (hit) Panes.pinAnchor({ host: srcPaneHost(), ...hit }); else Panes.unpin();
      return;
    }
    const t = srcTargetAt(off, line);
    if ((!t || t.key) && wholeLineByGutterOnly(off, line)) { Panes.unpin(); return; }
    if (!t) {
      const hit = window.SrcLevels ? SrcLevels.pinHit(line) : null;
      if (hit) Panes.pinAnchor({ host: srcPaneHost(), ...hit }); else Panes.unpin();
      return;
    }
    if (t.key) { pinLineKey(t.key, line); return; }
    const p = t.part;
    const part = DATA.parts[p];
    // Follow-scroll only on the first apply: the pin engine re-applies on every paint of a windowed list.
    let first = true;
    Panes.pinAnchor({
      isPart: true,
      host: srcPaneHost(),
      apply: () => {
        if (curLK != null) clearLineHl();
        Panes.highlightPart(p, { force: true, scroll: first, origin: "source", still: !first });
        if (window.SrcLevels) SrcLevels.augment(line, false, !first);
        first = false;
      },
      mark: () => pinMark({ start: part.start_off, end: part.end_off }, line),
      unmark: () => SrcView.setPinDeco(null),
    });
  }));
}
// The pin's box over what a click pinned, and inside an inline __sass__ block a bar in the gutter beside its line
// instead, since the box over a block's lines hid them. A pin there with no mark at all held every hover
// with nothing to say why, as if something was still selected.
function pinMark(range, line) {
  SrcView.setPinDeco(!range ? null : inInlineSassBlock(line) ? { line } : range);
}
function inInlineSassBlock(line) {
  return inlineSassBlockSpans().some(s => line >= s.header && line <= s.close);
}

// Source-origin part targeting, gated by src.hoverHighlight; joins from other panes have SASS by construction.
function srcHoverPart(off) {
  const p = Panes.smallestPartAt(off);
  if (p == null) return null;
  const mode = Panes.origHoverMode ? Panes.origHoverMode() : "hover";
  if (mode === "off") return null;
  if (plainActive()) return null;
  // `plain` where the plain overlay is unavailable behaves as sass-only, as the select's title says.
  if ((mode === "sass-only" || mode === "plain") && !heatCount(p)) return null;
  return p;
}

// A part that begins on another line (a wrapped call) does not own this line's rows; continuation lines stay hoverable.
let partLineMemo = { src: null, fn: null };
function partStartLine(p) {
  const fd = activeFileDef();
  const src = (fd && fd.orig_source) || "";
  if (partLineMemo.src !== src) partLineMemo = { src, fn: srcLineOfOffFn(src) };
  return partLineMemo.fn(DATA.parts[p].start_off);
}
function srcTargetAt(off, line) {
  const p = off != null ? srcHoverPart(off) : null;
  const key = line != null ? llOrigMap[line] : null;
  if (p != null && !(key && partStartLine(p) !== line)) return { part: p };
  if (key) return { key };
  // Imported: a Python line with no SASS row may still own IR lines.
  if (line != null && isImportedArtifact(DATA)) {
    const fd = activeFileDef();
    if (fd && !fd.placeholder) return { key: fileKeyOf(fd.path) + ":" + line };
  }
  return null;
}
// The pointer is on line's text but off every sub-expression the hover lights, and the line's heat-lane number is the
// way to light the whole line: then neither hover nor click joins it, because a line lit from anywhere on it lit far
// too eagerly. The number does what the text did (the hover and mousedown gutter paths). The line still
// joins from its text where the lane shows it no number, under the `plain` hover mode (lines are what it hovers), in a
// __sass__ block (one instruction a line; its header owns the binder's loads), and in a build that was not split,
// where lines are all there is to hover (unsplitBuild). So no join is lost.
function wholeLineByGutterOnly(off, line) {
  if (off == null || line == null || srcHoverPart(off) != null || plainActive()) return false;
  if (!(window.SrcView && SrcView.gutterAt && SrcView.gutterAt(line))) return false;
  return !inInlineSassBlock(line) && !unsplitBuild();
}
// A build that was not split has no sub-expression on any line: it shows statement lines, as a visitor's Build of a
// kernel with a __sass__ block does, and the visitor's example kernel tells a visitor to click a line there. A
// build with any sub-expression keeps the rule on every line. An imported file has none either and keeps the
// rule too, because its number also lights the IR ladder (tests/test_import_ui.py, the review of 2026-10-19).
function unsplitBuild() {
  return !!DATA && !(DATA.parts && DATA.parts.length) && !isImportedArtifact(DATA);
}
// The line key of an editor line, as a hover off every part would take it: the line's own anchor, or an imported
// file's line.
function editorLineKey(line) {
  const t = srcTargetAt(null, line);
  return t && t.key ? t.key : null;
}
// Pins a whole line by its key: lit wherever it is attributed, with the rows inlined there (gutter: every row the
// line's heat-lane cell counts).
function pinLineKey(key, line, gutter) {
  const range = origLineRange(line);
  Panes.pinAnchor({
    host: srcPaneHost(),
    // apply(true) is the click, a pick: it lights the line again even where a still restore lit it; a re-run is still
    apply: (pick) => {
      applyLineHl(key, null, pick ? { pick: true } : { still: true }, "source");
      if (window.SrcLevels) SrcLevels.augment(line, gutter, !pick);
    },
    mark: () => pinMark(range, line),
    unmark: () => SrcView.setPinDeco(null),
  });
}
function origLineRange(line) {
  const fd = activeFileDef();
  const src = (fd && fd.orig_source) || "";
  let off = 0;
  for (let l = 1; l < line; l++) {
    const nl = src.indexOf("\n", off);
    if (nl < 0) return null;
    off = nl + 1;
  }
  const end = src.indexOf("\n", off);
  return { start: off, end: end < 0 ? src.length : end };
}

// A part's temp, alias and text are its kernel's source (a stranger's, in a share link), shown in a Markdown hover as
// text: every ASCII punctuation character is escaped, as CommonMark lets a backslash do, so no link, autolink or
// emphasis forms.
const mdText = (s) => String(s).replace(/[!-/:-@[-`{-~]/g, "\\$&");

function paintSrcParts() {
  if (!window.SrcView) return;
  if (sourceMarksPending()) return;
  paintHeatLane();
  const fd = activeFileDef();
  if (!fd || fd.library || plainActive()
      || (window.LiveEdit && LiveEdit.isDirty())) {
    SrcView.setPartDecos([]);
    return;
  }
  const m = Panes.origHoverMode ? Panes.origHoverMode() : "hover";
  const sassOnly = m === "sass-only" || m === "plain";
  const items = [];
  (DATA.parts || []).forEach((p, i) => {
    if (fileOf(i) !== activeFile || !(p.end_off > p.start_off)) return;
    if (sassOnly && !heatCount(i)) return;
    const n = srcHeat ? heatCount(i) : 0;
    items.push({
      start: p.start_off, end: p.end_off,
      cls: "mn-part",
      hover: !srcTips ? undefined :
        (p.temp ? "**" + mdText(p.temp) + "**" +
          (p.alias ? " (" + mdText(p.alias) + ")" : "") + " — " : "") + mdText(p.text || "") +
        (n ? "  \u2022 " + n + " SASS instruction" + (n === 1 ? "" : "s") : ""),
    });
  });
  // SASS heat: tint each smallest part by its instruction count, so a nested part colours its own characters.
  const pal = srcHeat && window.HeatPalette ? HeatPalette.get() : null;
  if (pal && pal.inline) {
    const max = pal.scale === "relative" ? maxPartHeat() : 0;
    const src = fd.orig_source || "";
    let runStart = 0, runPart = null;
    const seg = (start, end, q) => {
      const cls = heatCls(heatCount(q), max, pal);
      if (cls) items.push({ start, end, cls });
    };
    for (let off = 0; off <= src.length; off++) {
      const q = off < src.length ? Panes.smallestPartAt(off) : null;
      if (q === runPart) continue;
      if (runPart != null) seg(runStart, off, runPart);
      runPart = q; runStart = off;
    }
  }
  SrcView.setPartDecos(items);
}

// SASS heat's line layer (docs/SASS_HEAT.md): one cell per line with every row the line owns.
function paintHeatLane() {
  if (!window.SrcView || !SrcView.setGutter || !window.HeatPalette) return;
  if (sourceMarksPending()) return;
  const pal = srcHeat ? HeatPalette.get() : null;
  const on = !!(pal && pal.gutter);
  SrcView.setGutter(on);
  const fd = DATA ? activeFileDef() : null;
  const L = window.SrcLevels;
  const part = pal && DATA ? maxPartHeat() : 0;
  if (!on || !fd || !L || window.LiveEdit?.isDirty()) {
    SrcView.setGutterDecos([]);
    HeatPalette.setStats({ line: 0, part });
    return;
  }
  const max = L.maxTotal(), levels = L.active(), capped = L.capped();
  const items = L.totals(fd.path).map(t => {
    const n = t.direct + t.via;
    return { line: t.line, n, cls: HeatPalette.gutterClass(n, max, pal),
             title: HeatPalette.gutterTitle(n, t.direct, t.via, levels, capped) };
  });
  HeatPalette.flushLabels();
  SrcView.setGutterDecos(items);
  HeatPalette.setStats({ line: max, part });
}
let maxPartMemo = { counts: null, v: 0 };
function maxPartHeat() {
  if (maxPartMemo.counts === sassCounts) return maxPartMemo.v;
  let v = 0;
  if (DATA && DATA.parts) for (let i = 0; i < DATA.parts.length; i++) v = Math.max(v, heatCount(i));
  maxPartMemo = { counts: sassCounts, v };
  return v;
}

// Span twins are the same source text, so their counts pool (panes.js sameSpanParts).
function heatCount(i) {
  let n = sassCounts[i] || 0;
  (Panes.sameSpanParts ? Panes.sameSpanParts(i) : [])
    .forEach(j => { n += sassCounts[j] || 0; });
  return n;
}

// Inline-SASS register decorations (docs/INLINE_SASS_CONTRACT.md §10): a patched block's variable -> register
// map, drawn on the first body line only when the build marked exactly one file and it is the one on screen.
let INLINE_SASS = null;

// The artifact's inline_sass.files map (stamped by serve/recompile.py) is the source of truth.
function inlineSassPaintable() {
  const b = DATA && DATA.inline_sass;
  if (!b || typeof b !== "object") return false;
  const labels = (b.files && typeof b.files === "object")
    ? Object.keys(b.files) : [];
  if (labels.length !== 1) return false;
  if (FILES.length === 1) return true;
  const base = (x) => String(x).split("/").pop();
  const path = String(activeFile || ""), label = String(labels[0]);
  return path === label || path.endsWith("/" + label) ||
         base(path) === base(label);
}

// Block spans in the active file (1-based lines of `__sass__`, its `{` and its `}`), for display only.
let _isBlocks = { src: null, spans: [] };
function inlineSassBlockSpans() {
  const fd = activeFileDef ? activeFileDef() : null;
  const src = (fd && fd.orig_source) || "";
  if (!src || !(DATA && DATA.inline_sass)) return [];
  if (_isBlocks.src === src) return _isBlocks.spans;
  _isBlocks = { src, spans: scanSassBlocks(src) };
  return _isBlocks.spans;
}

// Takes UTF-16 char offsets, the space the serve's part offsets use.
function srcLineOfOffFn(src) {
  const starts = [0];
  for (let i = 0; i < src.length; i++) if (src[i] === "\n") starts.push(i + 1);
  return (off) => {
    let lo = 0, hi = starts.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (starts[mid] <= off) lo = mid; else hi = mid - 1; }
    return lo + 1;
  };
}

// A body line that resolved to nothing delegates to the header's part with the most SASS rows (the marker loop).
function inlineSassBodyPart(line) {
  if (!(DATA && DATA.inline_sass)) return null;
  const blk = inlineSassBlockSpans().find(s => line > s.open && line <= s.close);
  if (!blk) return null;
  const fd = activeFileDef();
  const src = (fd && fd.orig_source) || "";
  if (!src) return null;
  const lineOfOff = srcLineOfOffFn(src);
  let best = null, bestN = 0;
  (DATA.parts || []).forEach((p, i) => {
    if (fileOf(i) !== activeFile || !(p.end_off > p.start_off)) return;
    const a = lineOfOff(p.start_off);
    if (a < blk.header || a > blk.open) return;
    const n = sassCounts[i] || 0;
    if (n > bestN) { best = i; bestN = n; }
  });
  return best;
}

// Comments and strings blanked, offsets and newlines kept: a `__sass__` in a comment is not a block.
function srcCodeMask(src) {
  if (typeof src !== "string" || !src) return "";
  const out = src.split("");
  const n = src.length;
  const blank = (a, b) => { for (let k = a; k < b; k++) if (out[k] !== "\n") out[k] = " "; };
  let i = 0;
  while (i < n) {
    const c = src[i], d = src[i + 1];
    let e = -1;
    if (c === "/" && d === "/") { e = src.indexOf("\n", i); if (e < 0) e = n; }
    else if (c === "/" && d === "*") { e = src.indexOf("*/", i + 2); e = e < 0 ? n : e + 2; }
    else if (c === '"' || c === "'") {
      e = i + 1;
      while (e < n && src[e] !== c && src[e] !== "\n") e += src[e] === "\\" ? 2 : 1;
      e = Math.min(n, e + 1);
    }
    if (e < 0) { i++; continue; }
    blank(i, e); i = e;
  }
  return out.join("");
}

// Each block's span, and `hasElse` when an `else {` body follows its closing brace. `token` is the block's opening
// word: `__sass__`, or `__trace_diff__`, whose else is required.
function scanSassBlocks(src, token = "__sass__") {
  const spans = [];
  if (typeof src !== "string" || !src) return spans;
  // Braces via escapes: the test harness lifts this function by raw brace counting.
  const OB = "\x7b", CB = "\x7d";
  const lineOfOff = srcLineOfOffFn(src);
  const code = srcCodeMask(src);
  const skipSpace = (j) => { while (j < code.length && /\s/.test(code[j])) j++; return j; };
  let i = 0;
  for (;;) {
    const at = code.indexOf(token, i);
    if (at < 0) break;
    i = at + token.length;
    const op = code.indexOf("(", i);
    if (op < 0) break;
    if (code.slice(i, op).trim()) continue;
    let depth = 0, k = op;
    for (; k < code.length; k++) {
      if (code[k] === "(") depth++;
      else if (code[k] === ")" && --depth === 0) break;
    }
    if (depth !== 0) continue;
    const ob = code.indexOf(OB, k);
    if (ob < 0) continue;
    let d2 = 0, e = ob;
    for (; e < code.length; e++) {
      if (code[e] === OB) d2++;
      else if (code[e] === CB && --d2 === 0) break;
    }
    if (d2 !== 0) continue;
    const el = skipSpace(e + 1);
    const hasElse = code.startsWith("else", el) && !/[\w$]/.test(code[el + 4] || "") &&
      code[skipSpace(el + 4)] === OB;
    spans.push({ header: lineOfOff(at), open: lineOfOff(ob),
                 close: lineOfOff(e), headerOff: at, closeParen: k, hasElse });
    i = e + 1;
  }
  return spans;
}

// The plain CUDA reference a loaded artifact's source states (docs/INLINE_SASS.md sections 14 and 25), read the way
// the serve's ref_blocks_build.py _stated_in reads it, for the page's words only: the serve decides when it builds
// one. {state, missing}: state "else" when every __sass__ block has an else body, "uncovered" when some lack one
// (`missing` lists each as {file, line}), "ref_blocks" for __ref__ blocks, and null when the source has no block.
// `data` is AppLive.artifact().data; the answer is kept per artifact.
const _refCoverage = new WeakMap();
function inlineSassRefCoverage(data) {
  if (!data || typeof data !== "object") return { state: null, missing: [] };
  if (_refCoverage.has(data)) return _refCoverage.get(data);
  const rows = Array.isArray(data.files) ? data.files : [];
  const files = rows.length
    ? rows.map((f, i) => ({ path: String((f && f.path) || ""), text: i === 0 ? data.orig_source : f && f.orig_source }))
    : [{ path: "", text: data.orig_source }];
  let blocks = 0, refBlocks = false;
  const missing = [];
  for (const f of files) {
    if (typeof f.text !== "string") continue;
    if (/\b__ref__\b/.test(srcCodeMask(f.text))) refBlocks = true;
    for (const s of scanSassBlocks(f.text)) {
      blocks++;
      if (!s.hasElse) missing.push({ file: f.path, line: s.header });
    }
    blocks += scanSassBlocks(f.text, "__trace_diff__").length;
  }
  const state = refBlocks ? "ref_blocks" : !blocks ? null : missing.length ? "uncovered" : "else";
  const out = { state, missing };
  _refCoverage.set(data, out);
  return out;
}

function inlineSassInstMd(inst, payload) {
  const bs = (inst.binders && typeof inst.binders === "object") ? inst.binders : {};
  const rows = [];
  Object.keys(bs).forEach((n) => {
    const b = bs[n] || {};
    const regs = inlineSassBinderRegs(b).join(",");
    rows.push("- `" + n + "` → `" + (regs || "?") + "`" +
      (b.role ? " (" + b.role + (b.width ? " " + b.width + "-bit" : "") + ")" : ""));
  });
  const mapping = (inst.mapping && typeof inst.mapping === "object") ? inst.mapping : {};
  const sc = inlineSassScratchNames(bs, mapping).map((k) =>
    "- `" + k + "` → `" + (inlineSassScratchReg(mapping[k]) || "?") + "`");
  const rel = (inst.released && typeof inst.released === "object") ? inst.released : {};
  const rl = Object.keys(rel).map((k) => "`" + k + "` from row " + String(rel[k]));
  const rc = payload && payload.regcount && payload.regcount[inst.function];
  const md = ["**" + String(inst.function || "?") + "** · block " +
              String(inst.block) + " · instance " + String(inst.index)];
  if (rows.length) md.push("binders:\n" + rows.join("\n"));
  if (sc.length) md.push("scratch:\n" + sc.join("\n"));
  if (rl.length) md.push("released: " + rl.join(", "));
  if (rc && rc.before != null) {
    md.push("regcount " + String(rc.before) + " → " +
            String(rc.after != null ? rc.after : rc.before));
  } else if (inst.regcount_after != null) {
    md.push("regcount → " + String(inst.regcount_after));
  }
  return md.join("\n\n");
}

// The names an instance's hover lists: its binders, then the mapping's other names (its scratch registers). Own
// keys only, so a name such as "constructor" is never taken for a binder.
function inlineSassScratchNames(bs, mapping) {
  return Object.keys(mapping).filter((k) => !Object.prototype.hasOwnProperty.call(bs, k));
}

// What the hover shows for a binder (its regs that are non-empty strings) and for a scratch name (a string value),
// so the count and the hover read the same registers; anything else, a literal "?" included, reads "?".
const inlineSassBinderRegs = (b) => (Array.isArray((b || {}).regs)
  ? b.regs.filter((r) => typeof r === "string" && r && r !== "?") : []);
const inlineSassScratchReg = (v) => (typeof v === "string" && v !== "?" ? v : "");

// The general registers (R<n>, the kind the register count counts) an instance's names hold, as its hover lists them:
// each binder's regs and each scratch name's register. A wide binder holds several, and a predicate, a uniform
// register or RZ is none, so a block bound only to those reads 0. n is null (the face's "?") while any binder or
// scratch name has no register yet (its hover reads ?), since the block's count is then not known. names: whether the instance names anything at all.
function inlineSassInstRegs(inst) {
  const regs = new Set();
  const take = (vs) => vs.forEach((v) => v.split(/[\s,]+/)
    .forEach((r) => { if (/^R\d+$/.test(r)) regs.add(r); }));
  const bs = (inst.binders && typeof inst.binders === "object") ? inst.binders : {};
  const mapping = (inst.mapping && typeof inst.mapping === "object") ? inst.mapping : {};
  const binders = Object.keys(bs), scratch = inlineSassScratchNames(bs, mapping);
  const unplaced = binders.some((n) => !inlineSassBinderRegs(bs[n]).length)
    || scratch.some((k) => !inlineSassScratchReg(mapping[k]));
  binders.forEach((n) => take(inlineSassBinderRegs(bs[n])));
  take(scratch.map((k) => inlineSassScratchReg(mapping[k])));
  return { n: unplaced ? null : regs.size, names: binders.length + scratch.length > 0 };
}

// One line per block on its __sass__ header, since the per-binder "a → R12" text was distracting:
// "Allocated N registers", the general registers its binders and scratch names hold; the hover keeps every detail.
// Inlined call sites that got different counts read as a range, and one whose count is not known (a binder with no
// register yet) makes it "?". Without a header (no source text) the line is the block's first body row. A malformed
// instance skips only itself.
function inlineSassDecoItems(payload, src) {
  const insts = (payload && payload.ok === true && Array.isArray(payload.instances))
    ? payload.instances : [];
  const blocks = scanSassBlocks(typeof src === "string" ? src : "");
  const byLine = new Map();
  insts.forEach((inst) => {
    try {
      if (!inst || typeof inst !== "object") return;
      const { n, names } = inlineSassInstRegs(inst);
      if (!names) return;
      const bodyLines = (Array.isArray(inst.rows) ? inst.rows : [])
        .map((r) => r && r.source_line)
        .filter((x) => typeof x === "number" && x >= 1);
      const firstBody = bodyLines.length ? Math.min.apply(null, bodyLines) : null;
      const blk = blocks[inst.block] || (firstBody != null
        ? blocks.find((s) => firstBody > s.open && firstBody <= s.close)
        : null) || null;
      const line = blk ? blk.header : firstBody;
      if (line == null) return;
      const md = inlineSassInstMd(inst, payload);    // before the line is claimed, so a throw leaves nothing behind
      if (!byLine.has(line)) byLine.set(line, []);
      byLine.get(line).push({ n, md });
    } catch (e) {}
  });
  const items = [];
  byLine.forEach((list, line) => {
    // one call site whose count is not known makes the line's count unknown; its hover says which binder
    const ns = list.map((x) => x.n), unknown = ns.some((x) => x == null);
    const lo = unknown ? "?" : Math.min(...ns), hi = unknown ? "?" : Math.max(...ns);
    const mds = [];
    list.forEach((x) => { if (mds.indexOf(x.md) < 0) mds.push(x.md); });
    items.push({
      line,
      text: "   Allocated " + (lo === hi ? lo : lo + "–" + hi) + (lo === 1 && hi === 1 ? " register" : " registers"),
      className: "mn-after",
      title: mds.join("\n\n---\n\n"),
    });
  });
  return items;
}

function paintInlineSassDecos() {
  if (!window.SrcView || !SrcView.setAfterDecorations) return;
  if (sourceMarksPending()) return;
  const clear = () => SrcView.setAfterDecorations([]);
  if (window.LiveEdit?.isDirty()) { clear(); return; }
  if (!DATA || !INLINE_SASS) { clear(); return; }
  if (String(INLINE_SASS.file || "") !== String(loadedFile || "")) { clear(); return; }
  // The map describes the cubin this patch produced; another active node has other registers.
  if (INLINE_SASS.patch_id != null && ACTIVE_SASS_TARGET !== INLINE_SASS.patch_id) {
    clear(); return;
  }
  if (!inlineSassPaintable()) { clear(); return; }
  const fd = activeFileDef();
  SrcView.setAfterDecorations(inlineSassDecoItems(
    INLINE_SASS.payload, fd && fd.orig_source));
}

document.addEventListener("kscope:inline-sass", (e) => {
  const d = (e && e.detail) || {};
  const pl = d.payload;
  INLINE_SASS = (d.ok === true && pl)
    ? { name: d.name || "", file: d.file || "",
        // the id refreshActiveSass adopts; the record id is the fallback
        patch_id: (pl.active_patch != null ? pl.active_patch
                   : (pl.patch_id == null ? null : pl.patch_id)),
        payload: pl }
    : null;
  paintInlineSassDecos();
});
window.addEventListener("kernelscope:active-sass", () => paintInlineSassDecos());

// The Monaco half of Panes.highlightPart's class toggling, same precedence: fused > deps > CSE.
// `how` is Panes.highlightPart's: a join from the SASS side (how.from) moves the editor only as nav.jumpSass allows,
// and with no jump only an explicit link (how.jump) moves it.
function paintSrcHover(p, how) {
  if (!window.SrcView) return;
  if (!sourceJoins()) { SrcView.setRoleDecos([]); return; }
  if (p == null) {
    SrcView.setRoleDecos([]);
    return;
  }
  const fd = activeFileDef();
  if (!fd || fd.library) { SrcView.setRoleDecos([]); return; }
  const part = DATA.parts[p];
  const inFile = (i) => {
    const q = DATA.parts[i];
    return q && fileOf(i) === activeFile && q.end_off > q.start_off;
  };
  const { fused: fusedRoles, deps: depRoles, cse: cseRoles } = Panes.partRoles(p, "mn");
  const useDep = Panes.depHighlightEnabled("orig");
  // Paint the flat smallest-part segmentation so an enclosing part never bleeds over the hovered inner range.
  const src = fd.orig_source || "";
  const items = [];
  const pushSeg = (start, end, cls) => {
    // No role, no decoration: emphasis is added to the match, never subtracted from the rest.
    if (!cls) return;
    const last = items[items.length - 1];
    if (last && last.cls === cls && last.end === start) last.end = end;
    else items.push({ start, end, cls });
  };
  let runStart = 0, runPart = null;
  // Span twins own the same chars as p, so the char-precise owner may be a twin.
  const twins = new Set(Panes.sameSpanParts ? Panes.sameSpanParts(p) : []);
  for (let off = 0; off <= src.length; off++) {
    const s = off < src.length ? Panes.smallestPartAt(off) : null;
    if (s === runPart) continue;
    if (runPart != null)
      pushSeg(runStart, off,
        (runPart === p || twins.has(runPart)) ? "mn-hi"
          : (fusedRoles[runPart] || (useDep && depRoles[runPart]) ||
             cseRoles[runPart] || null));
    runPart = s; runStart = off;
  }
  SrcView.setRoleDecos(items);
  // Never reveal under the editor's own pointer (fromEditorPointer); a multi-line part is placed as a whole.
  if (part && inFile(p) && !fromEditorPointer && !(how && how.still)
      && (Panes.jumpFollows(how && how.from) || (how && how.jump)))
    SrcView.revealOff(part.start_off, part.end_off, { keepFolds: !(how && (how.jump || how.pick)) });
}

// Each header's jump button is its own pane's setting: #edJump nav.jumpSource, #sassJump
// nav.jumpSass. It reads "hover", and a click steps hover -> select -> no jump -> hover. The words sit in one grid
// cell (toolbar.css .jump-v), so the button keeps its width as the word changes. "never" is the stored no jump.
// The face is short, since its tooltip says what jumps where; its name for a screen reader, which
// has no tooltip, keeps the whole words.
const JUMP_MODES = ["hover", "select", "never"];
const JUMP_WORDS = { hover: "hover", select: "select", never: "no jump" };
const JUMP_NAMES = { hover: "hover jump", select: "select jump", never: "no jump" };
// The same button where a view draws its own (the SASS trace's toolbar, sasstrace.js, trace.jumpSource): its face
// with `v` showing, and the choice a click steps to.
window.JumpButton = {
  MODES: JUMP_MODES, WORDS: JUMP_WORDS, NAMES: JUMP_NAMES,
  next: (v) => JUMP_MODES[(JUMP_MODES.indexOf(v) + 1) % JUMP_MODES.length],
  faceHtml: (v) => `<span class="jump-v">` + JUMP_MODES.map((m) =>
    `<span data-v="${m}"${m === v ? ` class="on"` : ""}>${JUMP_WORDS[m]}</span>`).join("") + `</span>`,
};
const JUMP_BUTTONS = [
  { id: "edJump", setting: "nav.jumpSource", tips: {
    hover: "Hovering a source part moves the SASS pane to its rows; click for select jump",
    select: "Only a click on a source part moves the SASS pane; click for no jump",
    never: "A click on a source part lights its SASS rows without moving the pane; click for hover jump" } },
  { id: "sassJump", setting: "nav.jumpSass", tips: {
    hover: "Hovering a SASS row moves the Source pane to its part; click for select jump",
    select: "Only a click on a SASS row moves the Source pane; click for no jump",
    never: "A click on a SASS row lights its source without moving the pane; click for hover jump" } },
];
function wireJumpButtons() {
  JUMP_BUTTONS.forEach(({ id, setting, tips }) => {
    const b = $(id);
    if (!b) return;
    const paint = (v) => {
      b.dataset.v = v;
      b.querySelectorAll(".jump-v > span").forEach((w) => w.classList.toggle("on", w.dataset.v === v));
      b.title = tips[v] || "";
      b.setAttribute("aria-label", (id === "edJump" ? "Source pane: " : "SASS pane: ") + (JUMP_NAMES[v] || v)
        + ". Click to change.");
    };
    b.addEventListener("click", () => KSettings.set(setting, JumpButton.next(KSettings.get(setting))));
    KSettings.on(setting, paint);
    paint(KSettings.get(setting));
  });
}

let srcTints = KSettings.get("src.partColors");
function wireViewPreferences() {
  document.body.classList.toggle("src-tints", srcTints);
  wireJumpButtons();
  KSettings.on("sass.regDataflow", (v) => {
    regDataflow = !!v;
    if (!regDataflow) clearRegHl();
    renderRegLegend();
  });
  KSettings.on("src.partColors", (v) => {
    srcTints = !!v;
    document.body.classList.toggle("src-tints", srcTints);
  });
  KSettings.on("src.partTooltips", (v) => { srcTips = !!v; paintSrcParts(); });
}

// Part tooltips are off by default: the popup covers the source being read.
let srcTips = KSettings.get("src.partTooltips");
let srcHeat = KSettings.get("src.heat");
function heatCls(n, max, pal) {
  return window.HeatPalette ? HeatPalette.inlineClass(n, max || 0, pal) : null;
}
function wireSrcHeat() {
  KSettings.bind("src.heat", $("edHeat"));
  // The no-unroll toggle moved to the compiler pane; this link keeps it from reading as removed.
  const eco = $("edCompileOpen");
  if (eco) eco.onclick = () => window.CompilePane && CompilePane.open();
  KSettings.on("src.heat", (v) => { srcHeat = !!v; paintSrcParts(); });
  // Colours are CSS; only a change of bucket boundaries repaints.
  let heatShape = window.HeatPalette ? HeatPalette.structureKey(HeatPalette.get()) : null;
  KSettings.on("src.heatPalette", (v) => {
    const k = window.HeatPalette ? HeatPalette.structureKey(v) : null;
    if (k === heatShape) return;
    heatShape = k;
    if (DATA) paintSrcParts();
  });
}
function wireSrcLevels() {
  if (!window.SrcLevels) return;
  KSettings.bind("src.allLevels", $("edAllLevels"));
  SrcLevels.init({
    rows: () => sassInsns,
    frames: inlineFrames,
    primary: (ins) => sourceFrame({ file: ins.file, line: ins.line, src_line: ins.src_line, part: ins.part }),
    activeFile: () => activeFile,
    lineRange: origLineRange,
    pinMark,
    repaintLineDecos: paintLineDecos,
    repaintHeat: () => { if (DATA) paintSrcParts(); },
    clearLineHl,
    dirty: () => !!(window.LiveEdit && LiveEdit.isDirty()),
  });
}

// Plain lineinfo: attribute rows by the original compile's -lineinfo instead of the split. Offered
// only with the machine-code identity proof, which makes the row-for-row pairing honest.
let plainLI = KSettings.get("src.hoverHighlight") === "plain";
let _plainLineDir = { data: null, v: false };
function _hasUserLineDir() {
  if (_plainLineDir.data !== DATA) {
    _plainLineDir = { data: DATA, v: (FILES || []).some(f =>
      /^[ \t]*#[ \t]*line\b/m.test(f.orig_source || "")) };
  }
  return _plainLineDir.v;
}
function plainAvailable() {
  if (!DATA || !FUNC || isPartialArtifact(DATA)) return false;
  const F = functionSection(FUNC) || {};
  // active derived SASS is rewritten/reordered, so pairing by index would lie
  if (F.active_binary) return false;
  // a scoped identity proof covers only the functions it names
  const vs = DATA.verify_scope;
  if (vs != null && vs !== "all" &&
      !(Array.isArray(vs) ? vs.indexOf(FUNC) >= 0 : vs === FUNC)) return false;
  // own #line directives make the original compile report logical lines the editor cannot anchor, and a file the
  // producer stamped places no row by line in any mode
  if (_hasUserLineDir() || (FILES || []).some(f => f.line_numbers_unknown)) return false;
  const o = F.orig_insns || [], s = F.split_insns || [];
  return !!(DATA.verified && o.length && o.length === s.length);
}
function plainActive() { return plainLI && plainAvailable(); }
// The split build's rows (proven identical) re-attributed to the original compile's lines, no parts.
function plainOverlay(F) {
  return F.split_insns.map((ins, i) => {
    if (ins.label != null) return ins;
    const o = F.orig_insns[i] || {};
    const r = Object.assign({}, ins);
    r.part = null;
    r.file = o.file != null ? o.file : null;
    r.line = o.line != null ? o.line : null;
    if (o.line != null) r.src_line = o.line; else delete r.src_line;
    delete r.split_line;
    if (o.inline) r.inline = o.inline; else delete r.inline;
    if (o.inline_frames) r.inline_frames = o.inline_frames; else delete r.inline_frames;
    if (o.deep_file != null) { r.deep_file = o.deep_file; r.deep_line = o.deep_line; }
    else { delete r.deep_file; delete r.deep_line; }
    return r;
  });
}
const SRC_HOVER_TITLE =
  "Which source parts light up on hover; plain lineinfo needs an identical split";
function syncPlainLI() {
  const sel = $("srcHoverSel");
  if (!sel) return;
  const partial = !!(DATA && isPartialArtifact(DATA));
  const avail = plainAvailable();
  const mode = KSettings.get("src.hoverHighlight");
  if (String(sel.value) !== mode) sel.value = mode;
  sel.title = SRC_HOVER_TITLE +
    (mode === "plain" && !avail
      ? "\n\nplain lineinfo is NOT available " +
        (partial ? "yet (phase A IS the plain view — the split layer has " +
                   "not arrived)" :
                   "on this artifact/function (needs a verified " +
                   "machine-code-identical split)") +
        " — showing SASS-only highlights meanwhile"
      : "");
  if (mode === "plain" && !avail) delete sel.dataset.tip; else sel.dataset.tip = "help";
}
function wireSrcHoverCtl() {
  const host = $("srcCtl");
  if (!host || $("srcHoverSel")) return;
  const sel = document.createElement("select");
  sel.id = "srcHoverSel";
  sel.className = "src-hover-sel";
  sel.setAttribute("aria-label", "Source pane highlighting mode");
  KSettings.optionsOf(KSettings.spec("src.hoverHighlight")).forEach(o => {
    const op = document.createElement("option");
    op.value = o.v; op.textContent = o.l;
    sel.appendChild(op);
  });
  host.appendChild(sel);
  KSettings.bind("src.hoverHighlight", sel);
  KSettings.on("src.hoverHighlight", (v) => {
    const wasPlain = plainLI;
    plainLI = v === "plain";
    // the overlay needs orig_insns, which a section-sliced load leaves behind
    if (plainLI && sectionDeferred("orig_insns")) ensureSections(["orig_insns"]);
    else if (plainLI !== wasPlain && FUNC)
      selectFunc(FUNC);
    else if (DATA) {
      paintSrcParts();
      Panes.highlightPart(null, { force: true });
    }
    syncPlainLI();
  });
  syncPlainLI();
}

// Forced unroll injects `#pragma unroll 1` into device loops at compile time; the source is never touched.
// In auto a function's `// kernelscope: unroll=<mode>` comment does the same for its own loops.
const UNROLL_SELECT_IDS = ["edUnrollSrc"];
// A compile-only preview has no build record, so the visitor's choice stays in this browser, as the arch's does
// (liveedit.js paintGuestArch), and each Build sends it (liveedit.js guestBuild, serve/guest_build.py _unrolled).
const GUEST_UNROLL_KEY = "ks:guest-unroll";
let GUEST_UNROLL = null;
// The visitor's choice in a compile-only preview, "" for auto (the source as written), else null.
function guestUnroll() {
  if (!(window.KPreview && KPreview.builds && KPreview.builds())) return null;
  if (GUEST_UNROLL === null) {
    const sel = $("edUnrollSrc");
    let kept = null;
    try { kept = localStorage.getItem(GUEST_UNROLL_KEY); } catch (e) { /* storage off: auto */ }
    GUEST_UNROLL = sel && sel.options && [...sel.options].some((o) => o.value === kept) ? kept : "";
  }
  return GUEST_UNROLL;
}
function syncUnroll1() {
  // The control states the next build, so the build record wins over the artifact's own stamp: they
  // differ while a mode is stored but not built, and reading the stamp reset the record on every switch.
  const nm = (window.LiveEdit && LiveEdit.artifactName)
    ? LiveEdit.artifactName() : null;
  const rec = (nm && window.CompilePane && CompilePane.record)
    ? CompilePane.record(nm) : null;
  const rb = rec && rec.build;
  const st = DATA && DATA.unroll1;
  // a build that read the source's kernelscope: comments had no mode of its own: auto
  const fromSource = !!(st && st.source && st.source.length && !st.mode);
  const guest = guestUnroll();
  const v = guest !== null ? guest
          : rb ? (rb.unroll || (rb.unroll1 ? "none_all" : ""))
               : (!st || !st.enabled || fromSource ? "" : (st.mode || "none_all"));
  const src = unrollSourceOf(st);
  for (const id of UNROLL_SELECT_IDS) {
    const el = $(id);
    if (!el) continue;
    if (el !== document.activeElement) el.value = v;
    el.disabled = !DATA || !!unrollTwinOf();
    paintUnrollSource(el, src);
  }
}
// The kernel whose reference twin is on screen, else null: the twin builds with that kernel's settings, so the serve
// refuses a change of its own (part_of_kernel), and the select stays off (compilepane.js does the same).
function unrollTwinOf() {
  const nm = (window.LiveEdit && LiveEdit.artifactName) ? LiveEdit.artifactName() : null;
  return window.AppLive && AppLive.twinKernel ? AppLive.twinKernel(nm) : null;
}
// The shown function's `// kernelscope: unroll=` comment in the build on screen, or null. A visitor's auto compiles
// the source as written (serve/guest_build.py), so no comment applies there.
function unrollSourceOf(st) {
  if (guestUnroll() !== null) return null;
  const fn = typeof FUNC === "undefined" ? null : FUNC;
  const i = st && st.functions && fn != null ? st.functions[fn] : undefined;
  return (i != null && st.source && st.source[i]) || null;
}
// The tip follows the value, which a record reload sets without a sync (compilepane.js).
function repaintUnrollSource() {
  const src = unrollSourceOf(DATA && DATA.unroll1);
  for (const id of UNROLL_SELECT_IDS) {
    const el = $(id);
    if (el) paintUnrollSource(el, src);
  }
}
// Auto follows the function's comment when it has one, so auto's face names it ("source: none
// (all loops)") and the tip says where it is; a chosen mode overrides it, and the tip says so.
function paintUnrollSource(el, src) {
  const opts = el.options ? [...el.options] : [];
  const auto = opts.find(o => o.value === ""), face = src && opts.find(o => o.value === src.mode);
  const text = src ? "source: " + (face ? face.textContent : src.mode) : "auto";
  if (auto && auto.textContent !== text) auto.textContent = text;
  const wrap = el.closest ? el.closest("label") : null;
  if (!wrap) return;
  const where = src ? "// kernelscope: unroll=" + src.mode + " (" + src.file + ":" + src.line + ")" : "";
  // where the setting comes from is information, so it shows with the help tips off too
  wrap.dataset.tip = src ? "info" : "help";
  const twin = unrollTwinOf();
  wrap.title = twin ? "This is " + twin + "'s reference. Each build of " + twin + " rebuilds it with the same " +
      "settings, so change the unroll on " + twin + "."
    : !src ? "Force or forbid loop unrolling on the next build"
    : el.value === "" ? src.function + "'s own loops follow its " + where + "; choose a mode to override it"
    : "This mode overrides " + src.function + "'s " + where;
}
function wireSrcUnroll1() {
  for (const id of UNROLL_SELECT_IDS) {
    const el = $(id);
    if (!el) continue;
    el.onchange = async () => {
      const v = el.value;
      if (guestUnroll() !== null) {           // a visitor's: the next Build sends it, nothing is saved
        GUEST_UNROLL = v;
        try { localStorage.setItem(GUEST_UNROLL_KEY, v); } catch (e) { /* storage off: kept for this page */ }
        return;
      }
      const name = ($("kernel").value || "").replace(/\.json$/, "");
      if (!name || unrollTwinOf()) { syncUnroll1(); return; }
      for (const did of UNROLL_SELECT_IDS) {   // both freeze: overlapping edits raced
        const d = $(did);
        if (d) d.disabled = true;
      }
      const r = (await Panes.httpPost("api/launch_spec",
        { name, build: { unroll: v || null } })).json;
      for (const did of UNROLL_SELECT_IDS) {
        const d = $(did);
        if (d) d.disabled = false;
      }
      if (!r || !r.ok) {
        syncUnroll1();
        KStateBar.toast("Could not save unroll. " + ((r && r.error) || "Server unreachable."), { kind: "bad" });
        return;
      }
      for (const oid of UNROLL_SELECT_IDS) {
        const o = $(oid);
        if (o && o !== el) o.value = v;
      }
      repaintUnrollSource();
      // The compiler pane holds a copy of the same record.
      if (window.CompilePane && CompilePane.reload) CompilePane.reload();
      // Recompile through the engine, not the button: the compiler tab works with the source pane closed.
      if (window.LiveEdit && LiveEdit.recompile) LiveEdit.recompile();
      else {
        const go = $("edGo");
        if (go && go.offsetParent !== null) go.click();
        else KStateBar.toast("Saved the unroll setting for the next build.");
      }
    };
  }
}

// "compile time": one extra traced nvcc plus ctadvisor, shown per tool and offered to ui.perfetto.dev.
let CTADV_TRACE = null;
function openPerfetto(traceStr, title) {
  const w = window.open("https://ui.perfetto.dev");
  if (!w) return;
  const buf = new TextEncoder().encode(traceStr).buffer;
  const onMsg = (e) => {
    if (e.origin !== "https://ui.perfetto.dev" || e.data !== "PONG") return;
    clearInterval(iv);
    window.removeEventListener("message", onMsg);
    w.postMessage({ perfetto: { buffer: buf, title: title } },
                  "https://ui.perfetto.dev");
  };
  window.addEventListener("message", onMsg);
  const iv = setInterval(() => {
    try { w.postMessage("PING", "https://ui.perfetto.dev"); } catch (e) {}
  }, 300);
  setTimeout(() => { clearInterval(iv); window.removeEventListener("message", onMsg); }, 30000);
}
// The analysis lives in the Compiler card under its button; cp-foreign keeps compilepane.js from toggling it.
function ctAdvHost() {
  let d = $("ctAdvOut");
  if (!d) {
    const b = $("edCtAdv");
    const row = b && b.closest ? b.closest(".cp-actions") : null;
    if (!row || !row.parentNode) return null;
    d = document.createElement("div");
    d.id = "ctAdvOut";
    d.className = "cp-sec cp-foreign";
    d.setAttribute("role", "region");
    d.setAttribute("aria-label", "compile time analysis");
    row.parentNode.insertBefore(d, row.nextSibling);
  }
  return d;
}
// The analysis's close button names the button that makes it again by that button's own words.
const CTADV_X = '<button type="button" class="ctadv-x" id="ctAdvClose" title="Close this analysis (Analyze ' +
  'compile time makes it again)" data-tip="help" aria-label="Close">&#10005;</button>';
// the analysis goes away under the focus, so focus goes back to the button that made it
function wireCtAdvClose(host, b) {
  const xb = $("ctAdvClose");
  if (xb) xb.onclick = () => { CTADV_TRACE = null; host.remove(); if (b) b.focus(); };
}
// A reply that redraws the analysis keeps a focus elsewhere in the tab where it was: the analysis grows above the
// controls after it (CompileIQ's Re-check), and pushed one the person had tabbed to out of the box.
// Only a focus the person can see is held: one they scrolled away from stays away, and so does what they read now
//.
function keepFocusPlace(host, paint) {
  const box = host.closest(".op-tab"), a = document.activeElement;
  let held = box && a && box.contains(a) && !host.contains(a) ? a : null;
  if (held) {
    const r = held.getBoundingClientRect(), b = box.getBoundingClientRect();
    if (r.bottom <= b.top || r.top >= b.bottom) held = null;
  }
  const before = held ? held.getBoundingClientRect().top : 0;
  paint();
  if (!held || !held.isConnected) return;
  const d = held.getBoundingClientRect().top - before;
  if (Math.abs(d) >= 1) box.scrollTop += d / (parseFloat(document.documentElement.style.zoom) || 1);
}
let ctAdvBusy = false;
async function runCtAdv() {
  const name = ($("kernel").value || "").replace(/\.json$/, "");
  const host = ctAdvHost();
  const b = $("edCtAdv");
  if (!name || !host || ctAdvBusy) return;
  ctAdvBusy = true;
  // Not disabled while it runs: a press then does nothing, and a disabled button would lose the focus to the Compiler
  // tab at the top of the pane.
  if (b) b.setAttribute("aria-disabled", "true");
  host.innerHTML = KElapsed.wait("Analyzing compilation…");
  const r = (await Panes.httpPost("api/compile_advisor", { name })).json;
  ctAdvBusy = false;
  if (b) b.removeAttribute("aria-disabled");
  if (!r || !r.ok) {
    keepFocusPlace(host, () => {
      host.innerHTML = '<div class="ctadv-head">compile time analysis' + CTADV_X + '</div>' +
        '<span class="lpinfo">compile time: ' +
        esc((r && (r.error || r.stderr)) || "server unreachable") + "</span>";
    });
    wireCtAdvClose(host, b);
    return;
  }
  CTADV_TRACE = r.trace || null;
  const total = (r.phases || []).reduce((s, p) => s + (p.ms || 0), 0);
  const rows = (r.phases || []).map(p =>
    "<tr><td>" + esc(p.tool) + "</td><td style=\"text-align:right\">" +
    p.ms.toFixed(1) + " ms</td><td style=\"text-align:right\">" +
    (total ? (100 * p.ms / total).toFixed(0) : "0") + "%</td></tr>").join("");
  const traceBtn = CTADV_TRACE
    ? ' <button type="button" id="ctAdvOpen" title="Opens ui.perfetto.dev ' +
      'in a new tab and sends it this trace" data-tip="help">open trace ' +
      'in Perfetto</button>' : "";
  // This table times one plain compile; showing the whole pipeline too keeps a 2 s row beside a 50 s rebuild sane.
  // Its line says its total once, in the table's ms under a second: a 42 ms memo hit read "0.0s" beside six "0.0s"
  // stages, and the head said the same total again. A narrow column wraps the line between stages, never inside one
  // ('persist 9 / ms'), so each stage and the total keep their words together.
  const dur = (ms) => ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(1) + " s";
  const whole = (html) => '<span class="ctadv-stage">' + html + "</span>";
  let pipe = "";
  if (r.pipeline_last && r.pipeline_last.total_ms) {
    const pl = r.pipeline_last;
    const tops = Object.entries(pl.ms || {})
      .filter(([, v]) => Math.round(v) > 0)
      .sort((x, y) => y[1] - x[1]).slice(0, 6)
      .map(([k, v]) => whole(esc(k) + " " + dur(v)))
      .join(" &middot; ");
    pipe = '<div class="lpinfo" title="A full rebuild compiles several ' +
      "times and maps SASS; the table times one plain compile" +
      '" data-tip="help">full ' + esc(pl.op) +
      " pipeline (last run): " + whole(dur(pl.total_ms)) +
      (tops ? " &mdash; " + tops : "") + "</div>";
  }
  keepFocusPlace(host, () => {
    host.innerHTML =
      '<div class="ctadv-head">compile time analysis &middot; one plain compile ' +
      total.toFixed(0) + " ms" + CTADV_X + "</div>" +
      '<div class="lpinfo">NVCC device compile of the saved source, ' +
      esc(r.arch || "") + " " + esc(r.opt || "") + traceBtn + "</div>" + pipe +
      '<table class="ctadv-phases"><tbody>' + rows + "</tbody></table>" +
      (r.advisor
        ? "<details><summary>compile-time advisor (expensive headers / " +
          "templates)</summary><pre class=\"ctadv-advice\">" +
          esc(r.advisor) + "</pre></details>" : "") +
      (r.advisor_error
        ? '<div class="lpinfo">advisor: ' + esc(r.advisor_error) + "</div>"
        : "");
  });
  wireCtAdvClose(host, b);
  const ob = $("ctAdvOpen");
  if (ob) ob.onclick = () => {
    if (CTADV_TRACE) openPerfetto(CTADV_TRACE, name + " NVCC compile");
  };
}
// The Source footer's link opens the Compiler tab at its top, where a short docked pane showed none of the analysis it
// started. Only the tab's own box scrolls (scrollIntoView moves every ancestor, the page too), so the button sits at
// its top with the analysis under it. Rects count screen px and scrollTop the page's, so the UI scale divides.
function revealCtAdv() {
  const b = $("edCtAdv"), host = $("ctAdvOut");
  const box = b && b.closest(".op-tab");
  if (!box || !host || !b.getClientRects().length) return null;
  const r = box.getBoundingClientRect(), br = b.getBoundingClientRect(), top = br.top - 8;
  const z = parseFloat(document.documentElement.style.zoom) || 1;
  if (top < r.top || host.getBoundingClientRect().bottom > r.bottom) box.scrollTop += (top - r.top) / z;
  // a box scrolled sideways (a large UI scale in a narrow window) brings the button back from the side too, since the
  // focus that follows does not scroll
  if (br.left < r.left || br.right > r.right) box.scrollLeft += (br.left - 8 - r.left) / z;
  return { top: box.scrollTop, left: box.scrollLeft };
}
function wireSrcCtAdv() {
  const b = $("edCtAdv");
  if (b) b.onclick = () => runCtAdv();
  window.KScopeCtAdv = function () {
    if (window.CompilePane && CompilePane.open) CompilePane.open();
    const run = runCtAdv();   // draws its wait line at once
    const at = revealCtAdv();
    // The focus goes with the person to the button, whose next Enter asks for the same analysis again.
    if (at != null) $("edCtAdv").focus({ preventScroll: true });
    // The reply moves the box again only while the person has neither scrolled it, either way, nor moved the focus on
    // since: a Tab to a control further down scrolls nothing, and the reveal would then push that control out of view
    //.
    run.then(() => {
      const btn = $("edCtAdv"), box = btn && btn.closest(".op-tab");
      if (at != null && box && Math.abs(box.scrollTop - at.top) < 1 && Math.abs(box.scrollLeft - at.left) < 1 &&
          document.activeElement === btn) revealCtAdv();
    });
    return false;
  };
}

// The SrcView model key of a project file: `<doc>::<path>`, or `<doc>::` for a single main file.
function srcDocKey(path) {
  const mk = window.LiveEdit && LiveEdit.mainDocKey ? LiveEdit.mainDocKey() : null;
  if (!mk) return null;
  const multi = !!(DATA && DATA.files && DATA.files.length > 1);
  if (!multi && FILES.length && path === FILES[0].path) return mk;
  return mk.slice(0, mk.indexOf("::")) + "::" + path;
}

function traceSurfaceVisible() {
  const OP = window.OutputPane;
  if (!OP || typeof OP.tab !== "function" || OP.tab() !== "waveform") return false;
  const pane = document.getElementById("outputPane");
  if (!pane) return false;
  return !!(pane.offsetParent || pane.getClientRects().length);
}

// Shown while a trace exists but fails to validate; it floats out of flow so staleness never moves panes.
function renderTraceStaleNote() {
  let el = $("pb-valstale");
  if (!traceSurfaceVisible()) { if (el) el.remove(); return; }
  const bar = document.querySelector(".pane-bar");
  if (!bar) return;
  if (!el) {
    el = document.createElement("span");
    el.id = "pb-valstale"; el.className = "pane-note valstale";
    bar.appendChild(el);
  }
  el.classList.toggle("valstale-on", !!traceStale);
  // no title: drop the tooltip layer's stash too, or it restores the old one
  if (!traceStale) { el.textContent = ""; el.removeAttribute("title"); el.removeAttribute("data-kstip"); return; }
  el.textContent = "⚠ CUDA trace is stale";
  el.title = "This trace no longer matches the code on screen. Take a new trace to see its waveform again.";
}

document.addEventListener("kscope:output-tab", () => renderTraceStaleNote());
document.addEventListener("kscope:panes-applied", () => renderTraceStaleNote());

function onTraceReady() {
  renderTraceStaleNote();
  renderDeadlockBadge();
  renderLivelockBadge();
  renderCapChip();
}

// Where most of the trace's threads were last seen, and a jump to its part.
// A deadlock names where most threads stopped. A livelock names the spinning thread's place: its last
// record is the latest one, while the threads that wait on it stopped recording long before.
function frontierStuck() {
  const fr = (TRACE.frontier || []).filter(f => f.sub_id != null);
  let stuck;
  if (TRACE.hang && TRACE.hang.verdict === "livelock" && fr.some(f => f.seq != null)) {
    stuck = String(fr.reduce((a, b) => ((b.seq ?? -1) > (a.seq ?? -1) ? b : a)).sub_id);
  } else {
    const cnt = {};
    fr.forEach(f => { cnt[f.sub_id] = (cnt[f.sub_id] || 0) + 1; });
    stuck = Object.keys(cnt).sort((a, b) => cnt[b] - cnt[a])[0];
  }
  const sub = (stuck != null && TRACE.subexprs) ? TRACE.subexprs[stuck] : null;
  const jump = () => {
    const p = stuck != null ? partForSub(+stuck) : null;
    if (p != null) Panes.highlightPart(p, { force: true, scroll: true, jump: true });
  };
  return { sub, line: sub ? sub.line : null, jump };
}

function renderDeadlockBadge() {
  let el = $("dlbadge");
  if (!TRACE || !TRACE.deadlock) { if (el) el.remove(); return; }
  const { sub, line, jump } = frontierStuck();
  if (!el) {
    el = document.createElement("button");
    el.id = "dlbadge"; el.type = "button"; el.className = "badge bad dlbadge";
    $("equiv").insertAdjacentElement("afterend", el);
  }
  // A watchdog-salvaged hang (docs/LIVE_LOOP.md G2) says whether the probe still moved: a livelock spins.
  const spin = TRACE.hang && TRACE.hang.verdict === "livelock";
  el.innerHTML = spin
    ? `⊘ livelock &mdash; spinning at ${line != null ? "line " + esc(line) : "frontier"}`
    : `⊘ deadlock &mdash; stuck at ${line != null ? "line " + esc(line) : "frontier"}`;
  el.title = (spin
    ? "the CUDA trace never completed and its threads were still recording when the watchdog read them: they spin at "
    : "the CUDA trace never completed: threads are stuck at ") +
    (sub ? sub.text : "the frontier") + ". Click to jump to the stuck line." +
    (TRACE.hang ? ` (the ${TRACE.hang.timeout_s}s watchdog fired; the records were read while the kernel still ran)` : "");
  el.onclick = jump;
}

// Capture cap hit while the kernel still ran, with no deadlock verdict: a labelled livelock guess.
function renderLivelockBadge() {
  let el = $("llbadge");
  const capped = TRACE && !TRACE.deadlock && (TRACE.status === 3 || TRACE.cap_reached);
  if (!capped) { if (el) el.remove(); return; }
  const { sub, line, jump } = frontierStuck();
  if (!el) {
    el = document.createElement("button");
    el.id = "llbadge"; el.type = "button"; el.className = "badge warn dlbadge";
    ($("dlbadge") || $("equiv")).insertAdjacentElement("afterend", el);
  }
  el.innerHTML = `⚠ LIVELOCK? trace capped while spinning${line != null ? " at line " + esc(line) : ""}`;
  el.title = "Capture cap hit while the kernel still ran; threads last seen at " +
    (sub ? sub.text : "the frontier") +
    ". Maybe a long or endless loop (a guess). Click to jump there.";
  el.onclick = jump;
}

// Sorted indices in words, runs folded: [0, 1, 2, 5] reads "0-2, 5".
function indexRuns(list) {
  const out = [];
  for (let i = 0; i < list.length; i++) {
    let j = i;
    while (j + 1 < list.length && list[j + 1] === list[j] + 1) j++;
    out.push(j > i + 1 ? `${list[i]}-${list[j]}` : list.slice(i, j + 1).join(", "));
    i = j;
  }
  return out.join(", ");
}

function renderCapChip() {
  let el = $("pb-valcap");
  // device_cap.truncated: the first-K cap suppressed firings without setting overflow/cap_reached.
  const dcapT = TRACE && TRACE.device_cap && TRACE.device_cap.truncated;
  // truncated_values: values wider than their probe's slots kept only their first bytes.
  const capped = TRACE && (TRACE.cap_reached || TRACE.overflow || dcapT || TRACE.truncated_values);
  const w = TRACE && TRACE.warp && TRACE.warp.selected != null ? TRACE.warp : null;
  // a set of warps (the trace's `warps`): `selected` is null, as every warp's is
  // a set by SM (`smids`) holds the warps of the blocks the run found there (`sms`, `traced`)
  const set = !w && TRACE && TRACE.warps && (TRACE.warps.smids || TRACE.warps.count > 1) ? TRACE.warps : null;
  const setN = set ? (set.traced != null ? set.traced : set.count) : 0;
  const setWhere = !set ? "" : !set.smids ? `blocks ${indexRuns(set.blocks)}`
    : `the blocks on SMs ${indexRuns(set.smids)}` +
      (set.sms ? `: blocks ${indexRuns(set.sms.flatMap(s => s.blocks).sort((a, b) => a - b)) || "none"}` : "");
  if (!capped && !w && !set) { if (el) el.remove(); return; }
  const bar = document.querySelector(".pane-bar");
  if (!bar) return;
  if (!el) {
    el = document.createElement("span");
    el.id = "pb-valcap"; el.className = "pane-note valcap";
    bar.appendChild(el);
  }
  const total = TRACE && TRACE.warp ? TRACE.warp.total : null;
  const scope = w ? `warp ${w.selected} of ${w.total}`
    : set ? `${setN} warps of ${total} (warps ${indexRuns(set.in_block)} of ${setWhere})` : null;
  const shortScope = w ? `${w.selected}/${w.total} ` : set ? `${setN}/${total} ` : "";
  // A sentence plus a short face for bars under 1700 px (chrome.css #pb-valcap); screen readers keep the sentence.
  const faces = (long, short) => {
    el.textContent = "";
    const a = document.createElement("span"); a.className = "vc-long"; a.textContent = long;
    const b = document.createElement("span"); b.className = "vc-short"; b.textContent = short;
    b.setAttribute("aria-hidden", "true");
    el.append(a, b);
  };
  if (capped) {
    el.className = "pane-note valcap vc-partial";   // its box and colours: chrome.css #pb-valcap
    const bits = [];
    if (TRACE.cap_reached) bits.push("capped");
    if (TRACE.overflow) bits.push("overflow");
    if (dcapT) bits.push("first-K capped");
    if (TRACE.truncated_values) bits.push("cut values");
    faces("CUDA trace: " + (scope ? scope + " — " : "") + `⚠ partial (${bits.join(" + ")})`,
          "trace " + shortScope + "⚠");
    el.title = `the capture stopped early — values are real but INCOMPLETE: ` +
      `${(TRACE.captured != null ? TRACE.captured.toLocaleString() : "?")} of ` +
      `${(TRACE.total != null ? TRACE.total.toLocaleString() : "?")} records captured` +
      (scope ? ` (scope: ${scope}; other warps were not instrumented)` : "") +
      (TRACE.overflow ? "; the device buffer overflowed (later records dropped)" : "") +
      (TRACE.cap_reached ? "; the record cap was reached" : "") +
      (dcapT ? "; the device first-K cap suppressed later firings per " +
               "(warp, sub-expression) — loops show only their first " +
               "iterations" : "") +
      (TRACE.truncated_values ? `; ${TRACE.truncated_values} value(s) wider than their ` +
               "probe's slots kept only their first bytes" : "");
  } else {
    el.className = "pane-note valcap vc-whole";
    faces(`CUDA trace: ${scope} — complete`, `trace ${shortScope}✓`);
    el.title = `warp-scoped capture: every record from ${w ? "warp " + w.selected : "these " + setN + " warps"} was ` +
      `kept (${(TRACE.captured != null ? TRACE.captured.toLocaleString() : "?")} ` +
      `records). The launch has ${total} warps; other warps were not ` +
      `instrumented — re-trace with a different warp, a set or 'all' to inspect them.`;
  }
}
