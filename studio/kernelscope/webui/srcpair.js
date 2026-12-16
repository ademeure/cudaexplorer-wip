"use strict";
// The source pane under the state pair (docs/ux/HISTORY_STATE_CONTRACTS.md §1.2, §1.7): with a B picked (KPair) the
// pane shows A against B's frozen source in a Monaco diff editor, side by side or inline (Δ) with a hunk list. A is the
// pane's own editor model (SrcView's registry), shared, so the working copy stays editable; B's text comes from B's
// frozen artifact, matched to A's tab by path. No B: the diff comes down and the pane is exactly as before.
(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // Its shortest unique prefix (vname.js); the full id in titles.
  const short = (v) => (v ? (typeof KVName !== "undefined" ? KVName.short(v)
    : String(v).slice(0, 10)) : "?");
  const HUNKS_SHOWN = 24;

  let DIFF = null;              // the Monaco diff editor: made once, shown while B is
  let DIFF_MODEL = null;        // our view model, cancelled before either text model can go
  let ORIG = null;              // B's text model (ours; disposed with the view)
  let SHOWN = null;             // {vid, key, mode, ro, missing, path}
  let TOK = 0;                  // a newer refresh voids an older one's await
  const BART = new Map();       // B's vid -> {p: Promise<{files, main, mainPath} | {why}>, at, done}
  // A read still out after this long no longer holds back later askers: they read again, and the old read may still
  // finish. Nothing times a fetch out, so a hung transport kept every later comparison of that version waiting.
  const READ_STALE_MS = 30000;
  let edHooked = false;
  let SEEN_DIFF = false;
  let WATCH = null;             // A's model's onWillDispose hook        // a diff editor was made on this page

  // Kept for the page's life: a saved state never changes.
  function textsOf(art) {
    const files = {};
    (art.files || []).forEach((f) => { if (f && f.path) files[f.path] = String(f.orig_source || ""); });
    (art.library_files || []).forEach((f) => { if (f && f.path) files["lib::" + f.path] = String(f.source || ""); });
    const multi = Array.isArray(art.files) && art.files.length > 0;
    return { files, multi,
             main: multi ? String(art.files[0].orig_source || "") : String(art.orig_source || ""),
             mainPath: multi ? art.files[0].path : (art.kernel || "source") + ".cu" };
  }
  function loadB(vid) {
    const hit = BART.get(vid);
    if (hit && (hit.done || performance.now() - hit.at < READ_STALE_MS)) return hit.p;
    const p = (async () => {
      const A = window.AppLive;
      const desc = A && A.versionById ? A.versionById(vid) : null;
      const st = window.Panes && Panes.probeStatus ? await Panes.probeStatus() : null;
      let t;
      // the texts only (sections= keeps no heavy section): B's whole artifact is 50 MB on a megakernel
      if (st) t = await Panes.httpJson("api/version/" + encodeURIComponent(vid) + "/artifact?sections=", { cache: "no-cache" });
      else {
        const rel = desc && desc.resources && desc.resources.artifact;
        if (!rel) return { why: "B's build is not on this server" };
        t = await Panes.httpJson("data/" + rel, { cache: "no-cache" });
      }
      if (Panes.preview() && KPreview.refused(t)) return { why: KPreview.QUIET };   // not in a visitor's preview
      if (st && t && t.json && t.json.code === "slim") {
        // a version kept slim has no listing until it is built again, but its source route still answers
        const r = await fetch("api/version/" + encodeURIComponent(vid) + "/source", { cache: "no-cache" });
        if (r.ok) return textsOf({ orig_source: await r.text(), kernel: desc && desc.target && desc.target.kernel });
      }
      if (!t || !t.ok || !t.json || t.json.ok === false)
        return { why: "B's source cannot be read: " + ((t && t.json && t.json.error) || ("HTTP " + (t && t.status))) };
      return textsOf(t.json);
    })().catch((e) => ({ why: "B's source cannot be read: " + ((e && e.message) || e) }));
    const ent = { p, at: performance.now(), done: false };
    BART.set(vid, ent);
    // A failed read is not kept: the next pick asks again. A read a newer one replaced touches only its own entry.
    p.then((r) => { ent.done = true; if (r && r.why && BART.get(vid) === ent) BART.delete(vid); });
    return p;
  }
  // key is SrcView's "<artifact>::<path>" ("" for single-file, "lib::<path>" for a header). Only A's main file maps to
  // B's main source; any other path B lacks is "not in B".
  function bTextFor(B, key, aMain) {
    const i = String(key || "").indexOf("::");
    const p = i < 0 ? "" : key.slice(i + 2);
    if (p.startsWith("lib::")) return B.files[p] != null ? { text: B.files[p], path: p.slice(5) } : null;
    if (B.files[p] != null) return { text: B.files[p], path: p };
    if (p === "" || p === B.mainPath || (aMain && p === aMain)) return { text: B.main, path: B.mainPath };
    return null;
  }
  function aMainPath() {
    const a = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
    const d = a && a.data;
    if (!d) return null;
    return (d.files && d.files.length) ? d.files[0].path : (d.kernel || "source") + ".cu";
  }

  function aVid() {
    const S = window.KSubject, A = window.AppLive;
    return (S && S.looking && S.looking()) || (A && A.workingVersion ? A.workingVersion() : null);
  }

  // ---- the DOM: a strip and a host beside the pane's editor (#mon) -------
  function hosts() {
    const mon = $("mon");
    if (!mon) return null;
    let bar = $("srcPairBar"), host = $("srcPairDiff");
    if (!bar) {
      bar = document.createElement("div");
      bar.id = "srcPairBar";
      bar.className = "src-pair-bar";
      bar.setAttribute("role", "note");
      mon.parentNode.insertBefore(bar, mon);
    }
    if (!host) {
      host = document.createElement("div");
      host.id = "srcPairDiff";
      host.className = "src-pair-diff";
      mon.parentNode.insertBefore(host, mon.nextSibling);
    }
    return { mon, bar, host };
  }

  // Made once and only hidden: disposing it with diff or layout work queued threw.
  function teardown() {
    TOK++;
    // the keys A's side held go back to the source editor, at the same cursor
    const mod = DIFF && document.body.classList.contains("src-pair-on") ? DIFF.getModifiedEditor() : null;
    const sel = mod && mod.hasTextFocus() ? mod.getSelections() : null, selOf = sel ? mod.getModel() : null;
    if (DIFF) {
      try { DIFF.setModel(null); } catch (e) { /* none */ }
    }
    // setModel releases Monaco's reference on a later task. Cancel our view model now, while its
    // text models are still alive, so pending worker results cannot outlive this comparison.
    if (DIFF_MODEL) { DIFF_MODEL.dispose(); DIFF_MODEL = null; }
    if (ORIG) { ORIG.dispose(); ORIG = null; }
    if (WATCH) { WATCH.dispose(); WATCH = null; }
    SHOWN = null;
    const bar = $("srcPairBar"), host = $("srcPairDiff");
    if (bar) { bar.hidden = true; bar.innerHTML = ""; }
    if (host) host.hidden = true;
    if (document.body.classList.contains("src-pair-on")) {
      document.body.classList.remove("src-pair-on");
      if (window.SrcIde && SrcIde._paintStatus) SrcIde._paintStatus();
      const ed = window.SrcView && SrcView._editor ? SrcView._editor() : null;
      if (ed) {
        ed.layout();
        if (sel) { if (ed.getModel() === selOf) ed.setSelections(sel); ed.focus(); }
      }
    }
  }

  function hunks() {
    const ch = DIFF && DIFF.getLineChanges ? (DIFF.getLineChanges() || []) : [];
    return ch.map((c) => {
      const add = c.modifiedEndLineNumber ? c.modifiedEndLineNumber - c.modifiedStartLineNumber + 1 : 0;
      const del = c.originalEndLineNumber ? c.originalEndLineNumber - c.originalStartLineNumber + 1 : 0;
      return { line: Math.max(1, c.modifiedStartLineNumber || 1), add, del };
    });
  }

  function barHtml(p, extra) {
    const head = `<span class="spb-ab"><b class="spb-a">A</b> ${esc(short(aVid()))}` +
      `${(window.KSubject && KSubject.looking && KSubject.looking()) ? "" : " (working)"} vs ` +
      `<b class="spb-b">B</b> <span data-vid="${esc(p.b || "")}">${esc(p.label === "previous write" ? p.label : short(p.b))}</span>${p.implicit ? " (working)" : ""}</span>` +
      ` <span class="spb-note">· Δ = A − B</span>`;
    return head + (extra || "");
  }
  function paintBar() {
    const bar = $("srcPairBar");
    if (!bar || !SHOWN) return;
    const p = window.KPair ? (KPair.sourcePair ? KPair.sourcePair() : KPair.get()) : null;
    if (!p || !p.b) return;
    let extra = "";
    if (SHOWN.missing) extra = ` · <span class="spb-warn">${esc(SHOWN.missing)}</span>`;
    else if (DIFF && DIFF.getModel()) {          // a hidden, model-less editor says nothing
      const hs = hunks();
      const add = hs.reduce((n, h) => n + h.add, 0), del = hs.reduce((n, h) => n + h.del, 0);
      extra = ` · <span class="spb-path">${esc(SHOWN.path || "")}</span> · ` + (hs.length
        ? `<span class="spb-n">${hs.length} hunk${hs.length > 1 ? "s" : ""}</span> ` +
          `<span class="spb-add">+${add}</span> <span class="spb-del">−${del}</span>`
        : `<span class="spb-same">same as B</span>`);
      if (SHOWN.mode === "delta" && hs.length)
        extra += `<span class="spb-hunks" role="list" aria-label="hunks">` + hs.slice(0, HUNKS_SHOWN).map((h) =>
          `<button type="button" class="spb-hunk" role="listitem" data-line="${h.line}" ` +
          `title="go to line ${h.line} of A">L${h.line} ` +
          `${h.add ? `<span class="spb-add">+${h.add}</span>` : ""}${h.del ? `<span class="spb-del">−${h.del}</span>` : ""}</button>`
        ).join("") + (hs.length > HUNKS_SHOWN ? `<span class="spb-more">+${hs.length - HUNKS_SHOWN} more</span>` : "") +
          `</span>`;
      if (!SHOWN.ro) extra += ` <span class="spb-ro" title="B is a saved state: read-only. A is your working copy: type and build as usual">B read-only</span>`;
    } else extra = ` · <span class="spb-note">${KElapsed.wait("loading B's source…", SHOWN.startedAt)}</span>`;
    const h = barHtml(p, extra);
    if (bar.innerHTML !== h) bar.innerHTML = h;
    bar.hidden = false;
  }

  async function refresh() {
    const p = window.KPair ? (KPair.sourcePair ? KPair.sourcePair() : KPair.get()) : null;
    const SV = window.SrcView;
    if (!p || !p.b || !SV || !SV.isReady || !SV.isReady()) { teardown(); return; }
    const key = SV.currentKey ? SV.currentKey() : null;
    const model = key && SV.modelOf ? SV.modelOf(key) : null;
    if (!model) { teardown(); return; }
    const ro = !!SV.isReadOnly();
    const mode = p.mode === "delta" ? "delta" : "side";
    // The same B, tab and mode on screen: only the edit lock may move.
    if (SHOWN && DIFF && SHOWN.vid === p.b && SHOWN.key === key && SHOWN.model === model) {
      if (SHOWN.mode !== mode) { SHOWN.mode = mode; DIFF.updateOptions({ renderSideBySide: mode === "side" }); }
      if (SHOWN.ro !== ro) { SHOWN.ro = ro; DIFF.getModifiedEditor().updateOptions({ readOnly: ro }); }
      paintBar();
      return;
    }
    const tok = ++TOK;
    const H = hosts();
    if (!H) return;
    if (!SHOWN || SHOWN.vid !== p.b) {
      SHOWN = { vid: p.b, key, model, mode, ro, missing: null, path: null, startedAt: performance.now() };
      H.bar.hidden = false;
      H.bar.innerHTML = barHtml(p, ` · <span class="spb-note">${KElapsed.wait("loading B's source…", SHOWN.startedAt)}</span>`);
    }
    const B = p.source ? { files: p.source, main: p.source[""] ?? Object.values(p.source)[0] ?? "",
      mainPath: aMainPath(), multi: Object.keys(p.source).length > 1 } : await loadB(p.b);
    if (tok !== TOK) return;
    const MO = SV._monaco();
    const got = B && !B.why ? bTextFor(B, key, aMainPath()) : null;
    SHOWN = { vid: p.b, key, model, mode, ro, path: got ? got.path : null,
              missing: B && B.why ? B.why : got ? null : "this file is not in B" };
    if (!got) {
      // no B text to diff: the pane's own editor stays, the strip says why
      if (DIFF) { const keep = SHOWN; teardown(); SHOWN = keep; }
      paintBar();
      return;
    }
    // The old B model goes only once the diff has let go of it.
    const oldOrig = ORIG;
    ORIG = MO.editor.createModel(got.text, model.getLanguageId());
    if (!DIFF) {
      DIFF = MO.editor.createDiffEditor(H.host, {
        theme: KSettings.monaco.themeName(),
        fontSize: KSettings.monaco.fontSize(0, "orig"),
        fontFamily: KSettings.monaco.fontFamily(),
        automaticLayout: true,
        originalEditable: false,
        readOnly: ro,
        renderSideBySide: mode === "side",
        useInlineViewWhenSpaceIsLimited: false,
        enableSplitViewResizing: true,
        minimap: { enabled: false },
        scrollBeyondLastLine: false,
        stickyScroll: { enabled: false },
        ignoreTrimWhitespace: false,
        renderIndicators: true,
        renderOverviewRuler: true,
        // B is read-only, and that menu's action bar outlives the editor on a fast ✕ (Monaco throws).
        renderGutterMenu: false,
        padding: { top: 6 },
      });
      SEEN_DIFF = true;
      KSettings.monaco.register(DIFF, { role: "source", pane: "orig" });
      DIFF.onDidUpdateDiff(() => paintBar());
      // A takes the source editor's keys and footer (SrcIde reads SrcPair.visibleA).
      const mod = DIFF.getModifiedEditor();
      mod.onKeyDown((e) => {
        if (!(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey) return;
        if (e.keyCode !== MO.KeyCode.Enter && e.keyCode !== MO.KeyCode.KeyS) return;
        e.preventDefault(); e.stopPropagation();
        if (window.SrcIde && SrcIde.pressBuild) SrcIde.pressBuild();
      });
      const foot = () => { if (window.SrcIde && SrcIde._paintStatus) SrcIde._paintStatus(); };
      mod.onDidChangeCursorSelection(foot);
      mod.onDidFocusEditorText(foot);
    } else DIFF.updateOptions({ renderSideBySide: mode === "side" });
    const oldDiffModel = DIFF_MODEL;
    DIFF_MODEL = DIFF.createViewModel({ original: ORIG, modified: model });
    DIFF.setModel(DIFF_MODEL);
    if (oldDiffModel) oldDiffModel.dispose();
    if (oldOrig) oldOrig.dispose();
    // A's model is the registry's: when it goes (eviction, rename) the diff lets go first.
    if (WATCH) WATCH.dispose();
    WATCH = model.onWillDispose(() => {
      if (DIFF && DIFF.getModel() && DIFF.getModel().modified === model) {
        DIFF.setModel(null);
        if (DIFF_MODEL) { DIFF_MODEL.dispose(); DIFF_MODEL = null; }
      }
      SHOWN = null;
      schedule();
    });
    DIFF.getModifiedEditor().updateOptions({ readOnly: ro });
    // A diff that opens while the person types in the source editor (a file write's diff): the keys go on in A's
    // side, which edits the same model, so the typing and its undo steps carry on where they were
    const src = SV._editor ? SV._editor() : null;
    const sel = !document.body.classList.contains("src-pair-on") && src && src.hasTextFocus()
      ? src.getSelections() : null;
    H.host.hidden = false;
    document.body.classList.add("src-pair-on");
    if (sel) { const mod = DIFF.getModifiedEditor(); mod.setSelections(sel); mod.focus(); }
    if (window.SrcIde && SrcIde._paintStatus) SrcIde._paintStatus();
    paintBar();
  }

  let QUEUED = false;
  function schedule() {
    if (QUEUED) return;
    QUEUED = true;
    // One refresh per burst: a subject change fires several events.
    setTimeout(() => { QUEUED = false; refresh(); }, 0);
  }

  function hookEditor() {
    if (edHooked || !window.SrcView || !SrcView._editor) return;
    const ed = SrcView._editor();
    if (!ed) return;
    edHooked = true;
    // B follows A's tab.
    ed.onDidChangeModel(() => { if (window.KPair && (KPair.sourcePair ? KPair.sourcePair() : KPair.get()).b) schedule(); });
    ed.onDidChangeConfiguration(() => { if (DIFF) schedule(); });
  }

  document.addEventListener("click", (e) => {
    const b = e.target && e.target.closest ? e.target.closest("#srcPairBar .spb-hunk") : null;
    if (!b || !DIFF) return;
    const line = Number(b.dataset.line) || 1;
    const m = DIFF.getModifiedEditor();
    m.revealLineInCenter(line);
    m.setPosition({ lineNumber: line, column: 1 });
    m.focus();
  });
  // Monaco rejects a cancelled diff with "Canceled": an expected end, kept out of the console. That holds for
  // every diff editor on the page, this pane's and the version preview's (a quick layout change cancels one).
  window.addEventListener("unhandledrejection", (e) => {
    const r = e && e.reason;
    const diffs = SEEN_DIFF || (window.monaco && monaco.editor.getDiffEditors().length > 0);
    if (r && r.name === "Canceled" && r.message === "Canceled" && diffs) e.preventDefault();
  });
  document.addEventListener("kscope:pair", schedule);
  if (window.SrcView && SrcView.onReady) SrcView.onReady(() => { hookEditor(); schedule(); });

  window.SrcPair = {
    // test hooks: what the pane shows
    shown: () => (SHOWN ? { vid: SHOWN.vid, key: SHOWN.key, mode: SHOWN.mode, ro: SHOWN.ro,
                            missing: SHOWN.missing, path: SHOWN.path, diff: !!(DIFF && DIFF.getModel()) } : null),
    bText: () => (ORIG ? ORIG.getValue() : null),
    aText: () => (DIFF && DIFF.getModel() ? DIFF.getModel().modified.getValue() : null),
    hunks: () => (DIFF ? hunks() : []),
    diffEditor: () => DIFF,
    // The source IDE's footer, problems and jumps go there.
    visibleA: () => (DIFF && document.body.classList.contains("src-pair-on") ? DIFF.getModifiedEditor() : null),
    refresh,
    // Text-only readers shared with the independent CUDA Diff pane.
    loadSource: loadB, textForFile: bTextFor,
    _textsOf: textsOf, _bTextFor: bTextFor,
  };
})();
