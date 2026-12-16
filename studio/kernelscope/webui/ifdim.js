"use strict";
// window.IfDim: dims the source lines the current define set makes dead. The serve's /api/source_preprocessed returns
// excluded_lines (from the real C preprocessor) as ranges over the original source; only those reach the browser.
// compilepane.js owns the define set, SrcView how a dimmed line looks, this file the toggle (#lxDimIfdef) and which
// lines. Repaints on kscope:subject, kscope:build-record and the source editor's model change (a file-tab switch),
// guarded against stale replies.
(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.IfDim = api;
})(typeof window !== "undefined" ? window : globalThis, function (root) {

  // Pure: [start, end] ranges -> sorted unique 1-based lines, clamped to the model.
  function linesFromRanges(ranges, maxLine) {
    const out = new Set();
    for (const r of ranges || []) {
      if (!Array.isArray(r) || r.length < 2) continue;
      let s = r[0] | 0;
      let e = r[1] | 0;
      if (s < 1) s = 1;
      if (maxLine && maxLine > 0 && e > maxLine) e = maxLine;
      for (let l = s; l <= e; l++) out.add(l);
    }
    return Array.from(out).sort((a, b) => a - b);
  }

  // Under node every entry point below is a no-op.
  const doc = root.document;
  const $ = (id) => (doc && doc.getElementById) ? doc.getElementById(id) : null;
  const LSKEY = "ifdim.on";
  const DIM = Panes.latest();   // the latest repaint wins: a superseded reply never paints

  function on() {
    return !!(root.Panes && Panes.lsGet && Panes.lsGet(LSKEY, false));
  }
  function setOn(v) { if (root.Panes && Panes.lsSet) Panes.lsSet(LSKEY, !!v); }
  function srcReady() {
    return !!(root.SrcView && SrcView.isReady && SrcView.isReady());
  }
  function clear() { if (srcReady()) SrcView.setDimDecos([]); }
  function setStatus(t, busy = false) { const el = $("lxDimStatus"); if (el) KElapsed.show(el, KElapsed.escape(t || ""), busy); }
  function curName() {
    return (root.LiveEdit && LiveEdit.artifactName) ? LiveEdit.artifactName() : null;
  }
  function curKey() {
    return (root.SrcView && SrcView.currentKey) ? SrcView.currentKey() : null;
  }
  // The main source model's key: excluded_lines are its line numbers, so never dim another tab.
  function mainKey() {
    return (root.LiveEdit && LiveEdit.mainDocKey) ? LiveEdit.mainDocKey() : null;
  }
  function onMainSource() {
    const mk = mainKey();
    return mk != null && curKey() === mk;
  }
  // The preprocessed view is of the saved source: an unsaved edit or a look would dim the wrong text.
  function dirtyOrLooking() {
    try {
      if (root.KSubject && KSubject.looking && KSubject.looking()) return true;
      if (root.LiveEdit && LiveEdit.isDirty && LiveEdit.isDirty()) return true;
    } catch (e) { /* unknown state: treat as safe-to-paint */ }
    return false;
  }

  async function repaint() {
    // Begin first: any repaint supersedes a reply in flight, and aborts its read.
    const ask = DIM.begin();
    const box = $("lxDimIfdef");
    if (box) box.checked = on();
    if (!on()) { clear(); setStatus(""); return; }
    if (!srcReady()) { clear(); return; }
    if (dirtyOrLooking()) {
      clear();
      setStatus("dimming paused: save or return to the working source to dim");
      return;
    }
    // the excluded_lines are the MAIN source's; on any other tab they would land
    // on the wrong text, so only dim when the main source model is on screen
    if (!onMainSource()) { clear(); setStatus(""); return; }
    const name = curName();
    const key = curKey();
    if (!name || !root.Panes || !Panes.statusSync || !Panes.statusSync() || !Panes.httpPost) { clear(); return; }
    setStatus("finding dead #if branches…", true);
    const t = await Panes.httpPost("api/source_preprocessed", { name: name }, { signal: ask.signal });   // never throws
    // Paint only if nothing moved underneath this reply, or its line numbers land on the wrong text.
    if (!ask.live() || !on() || curName() !== name || curKey() !== key
        || !onMainSource() || dirtyOrLooking()) return;
    const j = (t && t.parsed) ? t.json : null;
    if (!j || !j.ok || !Array.isArray(j.excluded_lines)) {
      clear();
      // Say so: never a silent half-dim.
      setStatus(j && j.error ? "no dimming: " + j.error : "no dimming here");
      return;
    }
    const ed = (SrcView._editor) ? SrcView._editor() : null;
    const model = ed && ed.getModel ? ed.getModel() : null;
    const maxLine = model ? model.getLineCount() : 0;
    const lines = linesFromRanges(j.excluded_lines, maxLine);
    SrcView.setDimDecos(lines);
    setStatus(lines.length
      ? (lines.length + " line" + (lines.length === 1 ? "" : "s") +
         " excluded by the current defines")
      : "no code is excluded by the current defines");
  }

  function wire() {
    if (!doc || !doc.addEventListener) return;
    const box = $("lxDimIfdef");
    if (box) {
      if (box.dataset) box.dataset.setting = ROW;
      box.checked = on();
      box.onchange = () => { setOn(box.checked); repaint(); if (root.KSettings && KSettings.paneChanged) KSettings.paneChanged(ROW); };
    }
    // the artifact changed, or its build record (its defines) was saved
    doc.addEventListener("kscope:subject", (e) => {
      if (e && e.detail && e.detail.phase === "prepare") return;
      repaint();
    });
    doc.addEventListener("kscope:build-record", () => repaint());
    // An edit diverges from the saved source: a dirty flip repaints (clearing while dirty).
    if (root.LiveEdit && LiveEdit.onDirty) LiveEdit.onDirty(() => repaint());
    if (root.SrcView && SrcView.onReady) SrcView.onReady(() => {
      // a source tab switch (SrcView.open) swaps the model and drops its decorations without any
      // kscope event, so back on the main source the dimming must come again
      const ed = SrcView._editor ? SrcView._editor() : null;
      if (ed && ed.onDidChangeModel) ed.onDidChangeModel(() => repaint());
      repaint();
    });
    // the first status with a serve (a late one too, after a failed first read) dims what it can
    if (root.Panes && Panes.onStatus) Panes.onStatus((st, came) => { if (came) repaint(); });
  }

  // The toggle as a KSettings pane row (docs/SETTINGS.md "Adding a setting"): its own key stays its storage, and a
  // set does what the box's change does.
  const ROW = "compiler.dimIfdef";
  if (root.KSettings && KSettings.define)
    KSettings.define({ id: ROW, cat: "compiler", label: "Dim inactive #if", type: "bool", default: false, page: "index",
      help: "Dims the source lines the current defines exclude",
      pane: { get: () => on(), set: (v) => { setOn(v); repaint(); return undefined; } } });

  if (doc) {
    if (doc.readyState === "loading")
      doc.addEventListener("DOMContentLoaded", wire);
    else wire();
  }

  return { linesFromRanges, repaint, isOn: on };
});
