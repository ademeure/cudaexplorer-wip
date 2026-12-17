"use strict";
// window.EditorPane: the Editor pane, a plain editor beside Source. It shows the Source pane's models
// (SrcView keeps one per file), so an edit in either pane shows in the other at once, with one undo history. It is
// linked to nothing: no heat, lineinfo, hover links, tints, jumps or SASS-driven scrolls reach it. Its tab strip
// (#epTabs, built with the Source tabs by app_load.js buildTabs) picks its own file. Builds follow the Source header's
// auto build and watch, because liveedit.js and filewatch.js watch the models whichever pane typed, and Ctrl/⌘-Enter
// builds here as it does in Source.
(function () {
  let ed = null;             // the Monaco editor, made when the pane first shows
  // The file picked on this pane's tabs (a buildTabs path), null until one is: kept while the document lacks it, because
  // a reload lists the project-only files a moment after the rest, and a later document may have it again.
  let want = null;
  let shown = null;          // the file on screen: `want`, else the Source pane's
  let list = [];             // the document's files, as the Source tabs list them

  // The file def to show: the picked one, else the Source pane's (app_load.js activeFileDef), else the first.
  function fileDef() {
    // a listed library header whose text has not come for this kernel waits for a click on its tab (app_load.js
    // libraryText)
    const own = want != null ? list.find((f) => f.path === want && !(f.listed && f.orig_source == null)) : null;
    if (own) return own;
    const src = typeof activeFileDef === "function" ? activeFileDef() : null;
    return (src && list.indexOf(src) >= 0 ? src : null) || list[0] || null;
  }
  // Opens the file's model, as the Source pane opens it: a document switch, a rebuild or a change of editability
  // (liveedit.js openFile calls this) reach the file shown here too.
  function refresh() {
    if (!ed || !window.LiveEdit || !LiveEdit.fileModel) return;
    const fd = fileDef();
    const f = fd ? LiveEdit.fileModel(fd) : null;
    if (!f) return;
    // the first show takes the Source pane's file, and keeps it from then on
    if (want == null) want = fd.path;
    shown = fd.path;
    SrcView.showPlain(ed, f.key, f.text, f.opts);
    // a header this pane kept from another kernel brings up that kernel's strips as it appears (app_load.js)
    if (typeof showLibraryStrips === "function" && showLibraryStrips(fd)) return;
    if (typeof syncTabStrips === "function") syncTabStrips();
  }
  function show(p) { want = p; refresh(); }
  function files(fs) {
    list = Array.isArray(fs) ? fs.filter(Boolean) : [];
    refresh();
  }
  // Ctrl/⌘-S builds, as in Source (srcide.js pressBuild), never the browser's save dialog.
  function pressBuild() {
    const b = document.getElementById("edGo");
    if (b && !b.disabled && b.offsetParent !== null) { b.click(); return; }
    if (window.LiveEdit && LiveEdit.recompile && LiveEdit.editable && LiveEdit.editable()) LiveEdit.recompile();
  }
  function boot() {
    if (ed || !window.SrcView || !SrcView.createPlain) return;
    ed = SrcView.createPlain(document.getElementById("epMon"));
    if (!ed) return;
    const MO = SrcView._monaco();
    ed.onKeyDown((e) => {
      if (!(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey || e.keyCode !== MO.KeyCode.KeyS) return;
      e.preventDefault(); e.stopPropagation(); pressBuild();
    });
    refresh();
  }

  window.EditorPane = {
    files, show, refresh,
    file: () => shown,
    // test hook: the Monaco editor, null until the pane first shows
    _editor: () => ed,
  };

  // Monaco only for a pane someone opened (it is off by default). Its first showing asks for Monaco at once, since the
  // pane has no early view (srcview.js letMonacoRun), and makes the editor once Monaco is ready. Watched from when the
  // page's scripts have run, after app.js has registered the pane, so a hidden pane reads as hidden.
  const pane = document.getElementById("editorPane");
  if (pane && window.Panes && Panes.onFirstReveal && window.SrcView) {
    const watch = () => Panes.onFirstReveal(pane, () => {
      if (SrcView.want) SrcView.want();
      SrcView.onReady(boot);
    });
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", watch, { once: true });
    else watch();
  }
})();
