"use strict";
// window.SrcView: the reusable Monaco source-pane core, with no fetch and no app state: the vendored AMD load, the CUDA
// Monarch mode, a model registry per (artifact, file) so a kernel switch keeps edits and undo stacks, and the
// decoration collections. A consumer decides what to paint. Without the AMD loader every entry point is a no-op.

(function () {

  // ========================================================== SrcView (Monaco)
  let editor = null, MO = null;          // editor + the monaco namespace
  let ready = false;
  const readyCbs = [];
  const MODELS = new Map();              // "artifact.json::path" -> ITextModel
  let curKey = null;
  let hoverCb = null, changeCb = null, ctrlEnterCb = null, mouseDownCb = null;
  // An edited model is kept forever (the per-artifact stash); clean models beyond the LRU are disposed. Never the active one.
  const MODEL_LRU_ARTIFACTS = 8;
  const lruOrder = [];                   // artifact keys, most-recently-used LAST
  const artifactOf = (k) => { const i = k.indexOf("::"); return i < 0 ? k : k.slice(0, i); };
  const isModelDirty = (m) => m.getValue() !== m.__lisBase;
  let partCol = null, roleCol = null, llCol = null, llHiCol = null, pinCol = null;
  // ifdim.js's dead preprocessor lines: its own collection, cleared on a model switch.
  let dimCol = null;
  // The pair protocol (pairloop.js): the person's cursor moves, and the agent's focus as a brief flash.
  let flashCol = null, flashTimer = 0;
  let jumpCol = null, jumpTimer = 0;
  const cursorCbs = [];
  let lastDimLines = [];                 // test hook: the lines last dimmed
  // SASS heat's line layer (app.js paints, heatpalette.js styles); the lane exists only while heat shows it.
  let gutCol = null, gutterOn = false, lastGutterItems = [];
  // Past the end of a line. Kept apart because a stale after-text reads as a fact about the current text.
  let afterCol = null;
  let lastAfterItems = [];               // test hook: the items last accepted
  const AFTER_LIMIT = 4000;              // Monaco slows past a few thousand

  // Ctrl/⌘-Enter in any of this module's editors; the 80 ms gate fires once for the two hooks that catch it.
  let lastCtrlEnter = 0;
  function fireCtrlEnter() {
    const now = Date.now();
    if (now - lastCtrlEnter < 80) return;
    lastCtrlEnter = now;
    if (ctrlEnterCb) ctrlEnterCb();
  }

  function waitCpp() {                   // the vendored esm cpp grammar module
    return window.__cppLang ? Promise.resolve()
      : new Promise(r => { window.addEventListener("cpp-ready", r, { once: true }); });
  }

  // The chevrons need tokenizer state, so `>>>` only closes a launch opened by `<<<` and A<B<C<int>>> is never mis-coloured.
  // The C, C++ and CUDA file extensions: the files Monaco reads as cuda, and the ones Go to Definition searches
  // (srcide.js), so a README's code fence is never an answer.
  const CUDA_EXTENSIONS = [".cu", ".cuh", ".c", ".h", ".cc", ".cpp", ".cxx", ".c++", ".hh", ".hpp", ".hxx", ".h++",
    ".inl", ".inc", ".ipp", ".tpp", ".tcc", ".cppm", ".ixx"];
  // The CUDA Monarch grammar: a deep copy of Monaco's C++ one with CUDA's words and the __sass__ states. Monaco runs it
  // (defineCuda), and so does the Source pane's early view (srcearly.js) before Monaco has loaded.
  function cudaLanguage() {
    const cuda = JSON.parse(JSON.stringify(window.__cppLang, (k, v) =>
        v instanceof RegExp ? { __re: v.source, __fl: v.flags } : v),
      (k, v) => v && v.__re !== undefined ? new RegExp(v.__re, v.__fl) : v);
    cuda.tokenPostfix = ".cu";
    for (const kw of ["abstract", "amp", "array", "cpu", "delegate", "each", "event",
                      "finally", "gcnew", "generic", "initonly", "interface",
                      "interior_ptr", "internal", "literal", "partial", "pascal",
                      "pin_ptr", "property", "ref", "restrict", "safe_cast",
                      "sealed", "tile_static", "where"]) {
      const i = cuda.keywords.indexOf(kw);
      if (i > -1) cuda.keywords.splice(i, 1);
    }
    cuda.tokenizer.root.unshift(
      [/\b__(?:global|device|host|shared|constant|managed|forceinline|noinline|restrict|grid_constant|cluster_dims)__\b|\b__launch_bounds__\b/, "keyword.cuda"],
      [/\b(?:threadIdx|blockIdx|blockDim|gridDim|warpSize)\b/, "variable.cuda"],
      [/\b(?:dim3|(?:u?(?:char|short|int|long)|longlong|ulonglong|float|double)[1-4]|__half2?|half2|__nv_bfloat162?|cudaError_t|cudaStream_t|cudaEvent_t)\b/, "type.cuda"],
      [/<<</, { token: "delimiter.cuda-launch", next: "@cudalaunch" }],
    );
    cuda.tokenizer.cudalaunch = [
      [/>>>/, { token: "delimiter.cuda-launch", next: "@pop" }],
      { include: "root" },
    ];
    // sasslang.js colours __sass__ bodies like the SASS editor: an embedded region would end at the first `}` on the
    // line, cutting a control span in half.
    if (window.SassLang) window.SassLang.extendCuda(cuda);
    else console.error("srcview: window.SassLang is missing, so SASS inside "
      + "__sass__ blocks shows as plain C++. "
      + "Fix: load webui/sasslang.js before webui/srcview.js in the page.");
    return cuda;
  }
  function defineCuda() {
    const cuda = cudaLanguage();
    // Monaco guesses a file's language from its model URI's extension, as Ctrl-hover's preview of a definition does;
    // its own guess for .h or .cpp is c or cpp, whose module the page does not ship, so the load failed. A language
    // registered later wins the guess.
    MO.languages.register({ id: "cuda", extensions: CUDA_EXTENSIONS });
    MO.languages.setLanguageConfiguration("cuda", window.__cppConf);
    MO.languages.setMonarchTokensProvider("cuda", cuda);
  }

  // One superset per colour theme (settings.js): a Monaco theme is global per page.
  function defineTheme() { KSettings.monaco.ensureThemes(MO); }
  // minimap: the setting decides; `auto` = large sources only
  function minimapOn(m) {
    const mm = KSettings.get("ui.editorMinimap");
    return mm === "on" || (mm === "auto" && !!m && m.getValueLength() > 100000);
  }

  // editor.main appends Monaco's stylesheet and does not wait for it, so an editor made at once painted unstyled
  // for about a second on a first load (a bare input box, the text with no gutter): it waits for that sheet,
  // and for 5 s at most, so a sheet that never answers costs the styling, never the editor
  function monacoCss() {
    const link = [...document.querySelectorAll("link[rel=stylesheet]")]
      .find((l) => new URL(l.href).pathname.endsWith("/vs/editor/editor.main.css"));    // asked for under ?v=
    if (!link || link.sheet) return Promise.resolve();
    return new Promise((done) => {
      link.addEventListener("load", done, { once: true });
      link.addEventListener("error", done, { once: true });     // a failed sheet is Monaco's to report
      setTimeout(done, 5000);
    });
  }

  // Monaco's version: a hash of its vendored files (tests/test_source_first_paint_ui.py holds it to them, so a
  // Monaco update must change it). The loader asks for every Monaco file under it (urlArgs, the stylesheet too), and
  // the visitor preview's door keeps a reply asked for under a version for a day without asking again. A returning
  // visitor then reads Monaco from their browser's cache instead of asking for each file again in three waves of
  // round trips, about 0.6 s on a far link. A person's serve answers these files as before.
  const MONACO_V = "9c6faeacb253";

  // The files a first load of Monaco asks for, which came in three waves of round trips: editor.main.js, then the
  // modules it names (its define), then the stylesheet it appends as it runs. Asked for at once as preloads, under
  // the same URLs the loader then asks for, they come in one wave, about 0.4 s sooner on a far link. The
  // preloads go out when this file boots, in the body's second pack, as the last pack is nearly in, so they take
  // little from it. tests/test_source_first_paint_ui.py holds this list to what a first load asks for.
  const MONACO_FIRST = [
    "editor/editor.main.js", "nls.messages-loader.js", "monaco.contribution-DO3azKX8.js",
    "monaco.contribution-qLAYrEOP.js", "monaco.contribution-EcChJV6a.js", "monaco.contribution-D2OdxNBt.js",
    "basic-languages/monaco.contribution.js", "editor.api-CalNCsUg.js", "workers-DcJshg-q.js",
    "editor/editor.main.css",
  ];
  function preloadMonaco() {
    for (const name of MONACO_FIRST) {
      const link = document.createElement("link");
      link.rel = "preload";
      link.as = name.endsWith(".css") ? "style" : "script";
      link.href = "vendor/monaco/vs/" + name + "?v=" + MONACO_V;
      document.head.appendChild(link);
    }
  }

  // Monaco's first run is one task of about half a second on the page's main thread (editor.api's top level, its styles
  // and its first layout), so it waits for the boot, and on a visitor's first visit for the SASS rows too (lane
  // PAGE-SCRIPTS-GB). Its
  // files are asked for when this file boots (preloadMonaco), while the early view shows the Source pane's text
  // (srcearly.js), and the loader runs them:
  // - on a visitor preview page (the door stamps data-kg-preview="1") where Monaco has not run yet (MONACO_RAN), once
  //   the SASS pane has painted its rows (sassDrawn, from app_sass.js). There its files come over the network about
  //   when the rows are drawn, and run first they held the rows back by that long (the panes were shown 0.8-1.1 s
  //   after the boot instead of 0.24 s), while waiting made Monaco no later.
  // - on every other load, once the page has booted and painted (afterBoot). Its files are cached there, or come
  //   later, and since the body's scripts came in ordered packs (serve/shellpack.py CUT) cached files ran between two
  //   packs and held the loading line by 0.15-0.6 s on a return visit; waiting for the SASS rows instead made Monaco
  //   ready 0.3-1.0 s later.
  // Either way it runs at once when the early view steps aside from the Source pane's text or refuses a key meant for
  // the editor (want, from srcearly.js), when a pane with no early view shows (want, from editorpane.js) or when the
  // page has no kernel, and START_MS after this file boots at the latest, booted or not.
  const START_MS = 3000;
  // localStorage: the MONACO_V of the Monaco that last ran on this origin, so its files are cached under that version
  const MONACO_RAN = "ks-monaco-ran";
  let startMonaco = null;               // asks the loader for Monaco; boot sets it, and it runs once
  function letMonacoRun() {
    const start = startMonaco;
    startMonaco = null;
    if (start) start();
  }
  function monacoWaitsForRows() {
    if (document.documentElement.getAttribute("data-kg-preview") !== "1") return false;
    try { return localStorage.getItem(MONACO_RAN) !== MONACO_V; } catch (e) { return false; }
  }
  // fn once the page has booted (app.js reveal sets body.ks-booted) and painted that: a task queued from an animation
  // frame runs after that frame's paint
  function afterBoot(fn) {
    const later = () => requestAnimationFrame(() => setTimeout(fn, 0));
    const booted = () => document.body.classList.contains("ks-booted");
    if (booted()) { later(); return; }
    const watch = new MutationObserver(() => { if (booted()) { watch.disconnect(); later(); } });
    watch.observe(document.body, { attributes: true, attributeFilter: ["class"] });
  }

  function boot() {
    const host = $("mon");
    if (!host || !window.require || !window.require.config) return;  // loader missing
    preloadMonaco();
    window.require.config({ paths: { vs: "vendor/monaco/vs" }, urlArgs: "v=" + MONACO_V });
    startMonaco = () => window.require(["vs/editor/editor.main"], async function () {
      const css = monacoCss();             // listening now, so a sheet that settles meanwhile is not missed
      await waitCpp();
      await css;
      MO = monaco;
      defineCuda();
      defineTheme();
      editor = MO.editor.create(host, {
        value: "", language: "cuda", theme: KSettings.monaco.themeName(),
        // src.fontDelta rides on the code font size (KSettings.PANE_TEXT, pane "orig").
        fontSize: KSettings.monaco.fontSize(0, "orig"),
        fontFamily: KSettings.monaco.fontFamily(),
        minimap: { enabled: false }, scrollBeyondLastLine: false,
        renderLineHighlight: "none", stickyScroll: { enabled: false },
        automaticLayout: true, wordWrap: KSettings.get("ui.editorWrap") ? "on" : "off", wrappingIndent: "same", readOnly: true,
        occurrencesHighlight: "off", selectionHighlight: false,
        contextmenu: false, links: false,
        unicodeHighlight: { ambiguousCharacters: false },
        padding: { top: 6 },
        // a hover card near the pane's edge is drawn over the page, not cut at the pane border
        fixedOverflowWidgets: true,
      });
      // font, theme, wrap and minimap follow the settings; the Source text
      // size re-applies through the pane's text setting (settings.js)
      KSettings.monaco.register(editor, {
        role: "source", pane: "orig",
        minimapAuto: () => minimapOn(editor.getModel()) });
      partCol = editor.createDecorationsCollection([]);
      roleCol = editor.createDecorationsCollection([]);
      llCol = editor.createDecorationsCollection([]);
      llHiCol = editor.createDecorationsCollection([]);
      pinCol = editor.createDecorationsCollection([]);
      afterCol = editor.createDecorationsCollection([]);
      gutCol = editor.createDecorationsCollection([]);
      dimCol = editor.createDecorationsCollection([]);
      flashCol = editor.createDecorationsCollection([]);
      jumpCol = editor.createDecorationsCollection([]);
      // a click or a key moved the cursor: the person points at this line (an api move is not theirs)
      editor.onDidChangeCursorPosition((e) => {
        if (e.source !== "mouse" && e.source !== "keyboard") return;
        cursorCbs.forEach((cb) => { try { cb(e.position.lineNumber); } catch (err) { /* the listener's own */ } });
      });
      // Opacity only, so no theme token is needed; ifdim.js owns which lines.
      if (window.Panes && Panes.injectCss)
        Panes.injectCss("srcview-dim-css",
          ".monaco-editor .mn-dim { opacity: .42; font-style: italic; }");
      if (gutterOn) editor.updateOptions({ glyphMargin: true });
      // A caller wanting another look passes its own className; colours go through theme tokens.
      if (window.Panes && Panes.injectCss)
        Panes.injectCss("srcview-after-css",
          ".mn-after { opacity: .6; font-style: italic; color: var(--cyan); }");
      // "gutter": the heat lane, where a hover or click means the whole line.
      const zoneOf = (t) => (t && t.type === MO.editor.MouseTargetType.GUTTER_GLYPH_MARGIN) ? "gutter" : null;
      // The shared delay-then-skip clock (hoverintent.js); KSettings.monaco.register put its Monaco cards on it.
      const HI = window.KHoverIntent;
      if (HI) host.dataset.hoverSurface = "";
      editor.onMouseMove(e => {
        if (!hoverCb) return;
        const pos = e.target && e.target.position;
        // off the text (a scrollbar, a widget): off every target, as a leave
        if (!pos) { if (HI) HI.leave(); hoverCb(null, null); return; }
        const m = editor.getModel();
        const off = m ? m.getOffsetAt(pos) : null, zone = zoneOf(e.target);
        // A file switch or rebuild during the wait makes the offset another text's.
        const go = () => { if (hoverCb && editor.getModel() === m) hoverCb(off, pos.lineNumber, zone); };
        // a target per line and zone (text, the heat-lane gutter): a new one
        // restarts a cold clock
        if (!HI || HI.pass("src:" + pos.lineNumber + (zone ? ":" + zone : ""), go, "src")) go();
      });
      editor.onMouseLeave(() => { if (HI) HI.leave(); if (hoverCb) hoverCb(null, null); });
      // app.js decides whether the offset pins a part; null for a non-text target.
      const pressed = (target) => {
        if (!mouseDownCb) return;
        const pos = target && target.position;
        const m = editor.getModel();
        mouseDownCb(pos && m ? m.getOffsetAt(pos) : null, pos ? pos.lineNumber : null, zoneOf(target));
      };
      editor.onMouseDown(e => {
        // The context menu (srcide.js) opens on the right button.
        if (e.event && e.event.leftButton === false) return;
        pressed(e.target);
      });
      // A tap is a phone's click. Monaco moves the cursor for a tap and tells no mouse-down listener (it cancels the
      // touchend, so the browser makes no mouse event of the tap, and its pointer handler drops a touch's
      // pointerdown), so a tap on a source line lit no SASS row (GUEST-KERNEL-GB). Monaco's own tap
      // event, caught on its way to the editor's lines, presses where Monaco last saw the finger: where it landed,
      // or where its last move was, which is within 30 px of there each way. It is caught at the host, because
      // Monaco makes the editor a new root node for each model it is given.
      host.addEventListener("-monaco-gesturetap", (e) => {
        pressed(editor.getTargetAtClientPoint(e.pageX - window.scrollX, e.pageY - window.scrollY));
      }, true);
      // Two hooks: addCommand's keybinding is global per page, so another Monaco can steal it after a reload, while the
      // instance onKeyDown survives. addCommand still outranks Monaco's default Ctrl+Enter.
      editor.addCommand(MO.KeyMod.CtrlCmd | MO.KeyCode.Enter, fireCtrlEnter);
      editor.onKeyDown(e => {
        if (e.keyCode === MO.KeyCode.Enter && (e.ctrlKey || e.metaKey)) {
          e.preventDefault(); e.stopPropagation();
          fireCtrlEnter();
        }
      });
      ready = true;
      window.KBootMark?.("monaco");
      // a store that refuses the write leaves the next visit waiting for the rows again; one that refuses the read
      // never waits (monacoWaitsForRows)
      try { localStorage.setItem(MONACO_RAN, MONACO_V); } catch (e) { /* no storage */ }
      readyCbs.splice(0).forEach(f => { try { f(); } catch (e) { /* cb error */ } });
      // the callbacks opened the file and set the editor's options: the early view hands over once Monaco has drawn
      if (window.SrcEarly) SrcEarly.handOver(editor, MO);
    });
    setTimeout(letMonacoRun, START_MS);
    document.addEventListener("kscope:nokernel", (e) => { if (e.detail && e.detail.none) letMonacoRun(); });
    if (!monacoWaitsForRows()) afterBoot(letMonacoRun);
  }

  // The Source pane's text before Monaco is ready, painted as Monaco will paint it (srcearly.js). opts as for open.
  function showEarly(text, opts) {
    if (ready || !window.SrcEarly) return;
    SrcEarly.show($("mon"), text, { language: (opts && opts.language) || "cuda", readOnly: !!(opts && opts.readOnly),
                                    grammar: cudaLanguage });
    if (SrcEarly.shown?.()) window.KBootMark?.("source");
  }

  // Plain editors on the same models (the Editor pane, editorpane.js): the source editor's theme, font and Ctrl/⌘-Enter
  // build, and nothing else, so no hover, decoration or reveal reaches them. One model per file serves every editor, so an
  // edit in one shows in the others at once, with one undo history. Never disposed (as srcpair.js: disposing an editor
  // with work queued threw).
  const plain = [];
  function createPlain(host, opts) {
    if (!ready || !host) return null;
    const e = MO.editor.create(host, {
      model: null, language: "cuda", theme: KSettings.monaco.themeName(), readOnly: true,
      fontSize: KSettings.monaco.fontSize(0, (opts && opts.pane) || "orig"), fontFamily: KSettings.monaco.fontFamily(),
      minimap: { enabled: false }, scrollBeyondLastLine: false, stickyScroll: { enabled: false },
      automaticLayout: true, wordWrap: KSettings.get("ui.editorWrap") ? "on" : "off", wrappingIndent: "same",
      links: false, unicodeHighlight: { ambiguousCharacters: false }, padding: { top: 6 },
      codeLens: false,            // the kernel lenses (fnlens.js) are the Source pane's
    });
    KSettings.monaco.register(e, { role: "source", pane: (opts && opts.pane) || "orig",
      minimapAuto: () => minimapOn(e.getModel()) });
    // Not e.addCommand: that binding is global, and the last one made wins in every editor without a key hook of its
    // own, so the SASS editor's Apply would build the source instead (as launchedit.js).
    e.onKeyDown(ev => {
      if (ev.keyCode === MO.KeyCode.Enter && (ev.ctrlKey || ev.metaKey)) {
        ev.preventDefault(); ev.stopPropagation();
        fireCtrlEnter();
      }
    });
    plain.push(e);
    return e;
  }
  // Shows key's model in a plain editor, made from text when new (as open does for the source editor).
  function showPlain(e, key, text, opts) {
    if (!ready || !e) return null;
    const m = ensure(key, text);
    const lang = (opts && opts.language) || "cuda";
    if (m.getLanguageId() !== lang) MO.editor.setModelLanguage(m, lang);
    if (e.getModel() !== m) e.setModel(m);
    e.updateOptions({ readOnly: !!(opts && opts.readOnly) });
    return m;
  }

  // A file's model has a URI ending in the file's path, which Monaco's Peek lists its results by; a single file's key
  // names no path, so its model keeps Monaco's own URI. The number keeps the URI of a document renameDoc moved apart
  // from a new model's.
  let modelSeq = 0;
  function mkModel(key, text) {
    const i = key.indexOf("::"), file = i < 0 ? "" : key.slice(i + 2).replace(/^lib::/, "");
    const uri = file ? MO.Uri.from({ scheme: "inmemory", authority: "kernelscope-src", path: "/" + file, query: String(++modelSeq) })
      : undefined;
    const m = MO.editor.createModel(text || "", "cuda", uri);
    m.__lisKey = key;
    m.__lisBase = text || "";           // artifact content at fill: != value -> edited
    m.__lisWrites = 0;                  // writeIf's writes around the editors, which carry no caret (holdView)
    m.__lisListener = m.onDidChangeContent(() => {
      if (changeCb) changeCb(m.__lisKey);
      // minimap `auto` follows the size threshold as the text grows/shrinks
      if (editor && editor.getModel() === m && KSettings.get("ui.editorMinimap") === "auto") {
        const on = minimapOn(m);
        if (on !== editor.getOption(MO.editor.EditorOption.minimap).enabled)
          editor.updateOptions({ minimap: { enabled: on } });
      }
    });
    MODELS.set(key, m);
    return m;
  }
  // Never the active or a dirty model.
  function touchLru(key) {
    const a = artifactOf(key);
    const i = lruOrder.indexOf(a);
    if (i >= 0) lruOrder.splice(i, 1);
    lruOrder.push(a);
    const active = curKey ? artifactOf(curKey) : null;
    while (lruOrder.length > MODEL_LRU_ARTIFACTS) {
      const old = lruOrder.shift();
      if (old === active) { lruOrder.unshift(old); break; }  // MRU-protected; safety
      MODELS.forEach((m, k) => {
        if (artifactOf(k) !== old) return;
        if (k === curKey || (editor && editor.getModel() === m)) return;  // active model
        if (plain.some(e => e.getModel() === m)) return;                  // a plain editor's file
        if (isModelDirty(m)) return;                                      // keep the stash
        if (m.__lisListener) { try { m.__lisListener.dispose(); } catch (e) { /* */ } }
        m.dispose();
        MODELS.delete(k);
      });
    }
  }
  function ensure(key, text) {
    if (!ready) return null;
    const m = MODELS.get(key) || mkModel(key, text);
    touchLru(key);
    return m;
  }
  // opts.language defaults to "cuda"; an imported DSL kernel's tabs are "python" or "plaintext".
  function open(key, text, opts) {
    if (!ready) return null;
    const m = ensure(key, text);
    const lang = (opts && opts.language) || "cuda";
    if (m.getLanguageId() !== lang) MO.editor.setModelLanguage(m, lang);
    // Before setModel: a synchronous onDidChangeModel listener asks currentKey() for the new artifact.
    curKey = key;
    if (editor.getModel() !== m) {
      editor.setModel(m);
      // decorations are per-model: drop stale collections; app.js repaints
      partCol.clear(); roleCol.clear(); llCol.clear(); llHiCol.clear();
      pinCol.clear(); afterCol.clear(); lastAfterItems = [];
      gutCol.clear(); lastGutterItems = [];
      dimCol.clear(); lastDimLines = [];
    }
    editor.updateOptions({
      readOnly: !!(opts && opts.readOnly),
      minimap: { enabled: minimapOn(m) },
    });
    window.KBootMark?.("source");
    if (!opts?.readOnly) window.KBootMark?.("editable");
    touchLru(key);                       // curKey set above: active-artifact protection
    return m;
  }
  function textOf(key) { const m = MODELS.get(key); return m ? m.getValue() : null; }
  // Does the model still read what its writer read? A writer that states nothing has read nothing, so it is refused.
  function unchanged(m, when) {
    if (!when) return false;
    if (when.now === true) return true;
    if ("text" in when) return m.getValue() === when.text;
    if ("version" in when) return m.getVersionId() === when.version;
    return false;
  }
  // The one way code changes a Source model, so a person's typing is only replaced when a writer means to.
  // `when` is what the writer read before an await: {text} the whole file or {version} the model's version. {now: true}
  // compares nothing, so it is only for a press that asks for exactly this text and for a writer that read the model in
  // this same turn.
  // o.range: what to replace, else the whole file. o.step: the write is one undo step of its own. o.source: as o.step,
  // and on screen through the editor under that name, so the cursor follows and a read-only editor refuses.
  // o.moveMarkers keeps a decoration at the edit's end after the new text.
  // A write that does not go through the editor carries no editor's caret, so the model counts it (__lisWrites).
  // Returns {ok: true}, or {ok: false, reason} with the model untouched.
  function writeIf(key, when, text, o) {
    o = o || {};
    if (!ready) return { ok: false, reason: "The source editor is not ready." };
    const m = key != null ? MODELS.get(key) : editor.getModel();
    if (!m) return { ok: false, reason: "That file is no longer open." };
    if (!unchanged(m, when)) return { ok: false, reason: "The text changed since it was read." };
    const op = { range: o.range || m.getFullModelRange(), text, forceMoveMarkers: !!o.moveMarkers };
    if (o.source && editor.getModel() === m) {
      if (editor.getOption(MO.editor.EditorOption.readOnly))
        return { ok: false, reason: "This source is read-only here." };
      editor.pushUndoStop();
      editor.executeEdits(o.source, [op]);
      editor.pushUndoStop();
      return { ok: true };
    }
    const step = o.step || o.source;
    if (step) m.pushStackElement();
    m.pushEditOperations([], [op], () => null);
    m.__lisWrites = (m.__lisWrites || 0) + 1;    // the editor's first, empty model is not one of mkModel's
    if (step) m.pushStackElement();
    return { ok: true };
  }
  // Full replace, keeps the undo stack (an EDIT). For a press that asks for this text and for tests standing in for
  // typing: code that writes on its own goes through writeIf and says what it read.
  function setTextFor(key, text) { return writeIf(key, { now: true }, text); }
  // Clean-file sync to new artifact content: the new value is the new BASE (not an edit). `when` as for writeIf.
  function syncClean(key, text, when) {
    const r = writeIf(key, when, text);
    if (r.ok) MODELS.get(key).__lisBase = text;
    return r;
  }
  // A post-recompile reload is the same document: edits and undo stacks survive the rename.
  function renameDoc(oldFile, newFile) {
    if (oldFile === newFile) return;
    const moves = [];
    MODELS.forEach((m, k) => {
      if (k === oldFile || k.indexOf(oldFile + "::") === 0) moves.push([k, m]);
    });
    moves.forEach(([k, m]) => {
      const nk = newFile + k.slice(oldFile.length);
      MODELS.delete(k);
      m.__lisKey = nk;
      MODELS.set(nk, m);
      if (curKey === k) curKey = nk;
    });
  }

  // Offsets reaching this API are UTF-16 char offsets already (the serve converts byte extents): converting again would shift highlights.
  const offRange = (m, s, e) =>
    MO.Range.fromPositions(m.getPositionAt(s), m.getPositionAt(e));

  function setPartDecos(items) {         // [{start, end, cls, hover?}]
    if (!ready) return;
    const m = editor.getModel();
    if (!m || !items || !items.length) { partCol.set([]); return; }
    partCol.set(items.map(it => ({
      range: offRange(m, it.start, it.end),
      options: {
        inlineClassName: it.cls,
        hoverMessage: it.hover ? { value: it.hover } : undefined,
      },
    })));
  }
  let lastRoleItems = [];                // test hook: the items last painted
  function setRoleDecos(items) {         // hover roles — same item shape
    if (!ready) return;
    lastRoleItems = items || [];
    const m = editor.getModel();
    if (!m || !items || !items.length) { roleCol.set([]); return; }
    roleCol.set(items.map(it => ({
      range: offRange(m, it.start, it.end),
      options: { inlineClassName: it.cls },
    })));
  }
  // [{line, cls, whole?}]: inline over the line text, or with `whole` one band under the whole line, which Monaco never
  // splits per syntax token and which leaves the text's own tints on top
  function setLineDecos(lines) {
    if (!ready) return;
    const m = editor.getModel();
    if (!m || !lines || !lines.length) { llCol.set([]); return; }
    llCol.set(lines.filter(l => l.line >= 1 && l.line <= m.getLineCount())
      .map(l => ({
        range: new MO.Range(l.line, 1, l.line, m.getLineMaxColumn(l.line)),
        options: l.whole ? { className: l.cls, isWholeLine: true } : { inlineClassName: l.cls },
      })));
  }
  // setGutterDecos paints [{line, cls, title?, n?}]; an item outside the model is dropped. Changes announce kscope:heatlane.
  let gutterByLine = new Map();
  function gutterItems(kept) {
    lastGutterItems = kept;
    gutterByLine = new Map(kept.map(it => [it.line, it]));
    document.dispatchEvent(new CustomEvent("kscope:heatlane"));
  }
  function setGutter(on) {
    gutterOn = !!on;
    if (!ready) return;
    if (editor.getOption(MO.editor.EditorOption.glyphMargin) !== gutterOn)
      editor.updateOptions({ glyphMargin: gutterOn });
    if (!gutterOn) { gutCol.clear(); gutterItems([]); }
  }
  function setGutterDecos(items) {
    if (!ready) return;
    const m = editor.getModel();
    if (!m || !gutterOn || !items || !items.length) { gutCol.set([]); gutterItems([]); return; }
    const lane = (MO.editor.GlyphMarginLane && MO.editor.GlyphMarginLane.Left) || 1;
    const n = m.getLineCount();
    const kept = items.filter(it => it && it.line >= 1 && it.line <= n);
    gutterItems(kept);
    gutCol.set(kept.map(it => ({
      range: new MO.Range(it.line, 1, it.line, 1),
      options: {
        description: "src-heat-lane",
        glyphMarginClassName: it.cls,
        // The status bar shows the count. A popup here would cover the source line.
        glyphMargin: { position: lane },
        stickiness: 1,
      },
    })));
  }
  function setPinDeco(range) {           // {start, end}: the pinned anchor's ring; {line}: a gutter bar; null: none
    if (!ready) return;
    const m = editor.getModel();
    if (!m || !range) { pinCol.set([]); return; }
    pinCol.set([range.line != null
      ? { range: new MO.Range(range.line, 1, range.line, 1), options: { linesDecorationsClassName: "mn-pin-line" } }
      : { range: offRange(m, range.start, range.end), options: { inlineClassName: "mn-pin" } }]);
  }
  // [{line, column?, text, className?, title?}]; empty clears. An item outside the model is dropped: a claim that no longer
  // fits the text is not painted elsewhere. Existing marks stay until the next build supplies their replacement.
  function setAfterDecorations(items) {
    if (!ready) return;
    const m = editor.getModel();
    if (!m || !items || !items.length) { afterCol.set([]); lastAfterItems = []; return; }
    const kept = [], decos = [];
    for (const it of items) {
      if (!it || it.line == null) continue;
      const line = it.line | 0;
      if (line < 1 || line > m.getLineCount()) continue;
      const maxCol = m.getLineMaxColumn(line);
      let col = (it.column == null) ? maxCol : (it.column | 0);
      if (col < 1 || col > maxCol) continue;
      const text = it.text == null ? "" : String(it.text);
      if (!text) continue;
      kept.push(it);
      decos.push({
        range: new MO.Range(line, col, line, col),
        options: {
          description: "src-after",
          showIfCollapsed: true,
          hoverMessage: it.title ? { value: it.title } : undefined,
          after: { content: text, inlineClassName: it.className || "mn-after" },
        },
      });
      if (decos.length >= AFTER_LIMIT) break;
    }
    if (items.length > AFTER_LIMIT)
      console.warn("srcview: " + items.length + " after-decorations asked for, "
        + AFTER_LIMIT + " painted. Send fewer items.");
    lastAfterItems = kept;
    afterCol.set(decos);
  }
  // {key?, line, expect, text} -> {ok: true, line}
  // {ok: false, reason}. Refuses when the line no longer reads expect,
  // so an edit made since is never overwritten. One edit between two undo stops.
  function replaceSassLine(o) {
    o = o || {};
    if (!ready) return { ok: false, reason: "The source editor is not ready." };
    const m = o.key != null ? MODELS.get(o.key) : editor.getModel();
    if (!m) return { ok: false, reason: "That file is no longer open; reopen the line." };
    const line = o.line | 0;
    if (line < 1 || line > m.getLineCount()) return { ok: false, reason: "The line is gone; reopen it." };
    const text = String(o.text == null ? "" : o.text);
    if (/[\r\n]/.test(text)) return { ok: false, reason: "The new text is more than one line." };
    if (m.getLineContent(line) !== String(o.expect == null ? "" : o.expect))
      return { ok: false, reason: "The line changed since you opened it; reopen it in the atlas." };
    const r = writeIf(o.key, { now: true }, text, {
      range: new MO.Range(line, 1, line, m.getLineMaxColumn(line)), source: "isa-atlas", moveMarkers: true,
    });
    if (!r.ok) return r;
    if (editor.getModel() === m) editor.revealLineInCenterIfOutsideViewport(line);
    return { ok: true, line: text };
  }
  // 1-based lines; empty clears; a line outside the model is dropped.
  function setDimDecos(lines) {
    if (!ready) return;
    const m = editor.getModel();
    if (!m || !lines || !lines.length) { dimCol.set([]); lastDimLines = []; return; }
    const n = m.getLineCount();
    const kept = Array.from(new Set(lines.map(l => l | 0)))
      .filter(l => l >= 1 && l <= n).sort((a, b) => a - b);
    lastDimLines = kept;
    // isWholeLine carries the look to the row's end so an excluded line reads as one dead band.
    dimCol.set(kept.map(l => ({
      range: new MO.Range(l, 1, l, m.getLineMaxColumn(l)),
      options: { description: "src-ifdim", isWholeLine: true,
                 className: "mn-dim", inlineClassName: "mn-dim" },
    })));
  }
  function setLineHl(line) {             // the active line-level highlight
    if (!ready) return;
    const m = editor.getModel();
    if (!m || line == null || line < 1 || line > m.getLineCount()) { llHiCol.set([]); return; }
    llHiCol.set([{
      range: new MO.Range(line, 1, line, 1),
      options: { className: "mn-llhi", isWholeLine: true },
    }]);
  }
  // The band rule (panes.js scrollIntoBand): the target lands in the middle 50 %, and one already inside does not scroll.
  // Monaco's InCenterIfOutsideViewport let a line sit on the first or last row. A cluster that fits is centred; a taller
  // one puts its first line at the band's top.
  const BAND_LO = 0.25, BAND_HI = 0.75;
  // A target inside a folded region: unfold every region that hides part of it, as Monaco does when the cursor moves
  // there (a region's first line stays visible, so it hides lines start + 1 to end). Only for a jump someone asked
  // for (a click, a selected row, a link); a hover leaves the folds as they are and reveals the fold's first line.
  function unfoldTo(l0, l1) {
    const fc = editor.getContribution("editor.contrib.folding");
    const fm = fc && fc.foldingModel;
    if (!fm || !fm.regions) return;
    const r = fm.regions, flip = [];
    for (let i = 0; i < r.length; i++)
      if (r.isCollapsed(i) && r.getStartLineNumber(i) < l1 && r.getEndLineNumber(i) >= l0) flip.push(r.toRegion(i));
    if (flip.length) fm.toggleCollapseState(flip);
  }
  function revealBand(l0, l1, a, b, keepFolds) {
    if (!ready) return;
    const m = editor.getModel();
    if (!m) return;
    const n = m.getLineCount();
    l0 = Math.min(Math.max(1, l0 | 0), n);
    l1 = Math.min(Math.max(l0, l1 | 0), n);
    if (!keepFolds) unfoldTo(l0, l1);
    const H = editor.getLayoutInfo().height;
    if (!(H > 0)) return;
    let top0 = editor.getTopForLineNumber(l0);
    // The fallback floors at one pixel rather than a zero-high line.
    const botOf = (l) => (editor.getBottomForLineNumber
      ? editor.getBottomForLineNumber(l)
      : Math.max(editor.getTopForLineNumber(l + 1),
                 editor.getTopForLineNumber(l) + 1));
    let lh = Math.max(1, botOf(l0) - top0);
    let bot1 = botOf(l1);
    // With word wrap the band holds the range's rows, or the end of a long wrapped expression stays below the view.
    let rows = false;
    if (a && b && KSettings.get("ui.editorWrap") && editor.getTopForPosition) {
      const row = editor.getOption(MO.editor.EditorOption.lineHeight);
      top0 = editor.getTopForPosition(a.lineNumber, a.column);
      bot1 = editor.getTopForPosition(b.lineNumber, b.column) + row;
      lh = Math.max(1, row);
      rows = true;
    }
    const st = editor.getScrollTop();
    const y0 = top0 - st;                       // viewport-relative
    const bandTop = H * BAND_LO, bandBot = H * BAND_HI;
    const span = Math.max(lh, bot1 - top0);
    // already comfortable: the first row in the band, and (by rows) the
    // whole range on screen when it fits, or its start when it cannot
    if (rows ? (y0 >= bandTop && y0 + lh <= bandBot && (span > H || bot1 - st <= H))
             : (y0 >= bandTop && y0 + lh <= bandBot)) return;
    const want = span <= H ? (H - span) / 2 : bandTop;
    // By rows a range that fits is centred whole (the band's clamp could push its end below).
    const place = rows ? (span <= H ? want : bandTop)
                       : Math.max(bandTop, Math.min(want, bandBot - lh));
    editor.setScrollTop(Math.max(0, top0 - place));
  }
  // whether a collapsed region hides line l (its first line stays visible)
  function folded(l) {
    const fc = editor.getContribution("editor.contrib.folding");
    const r = fc && fc.foldingModel && fc.foldingModel.regions;
    if (!r) return false;
    for (let i = 0; i < r.length; i++)
      if (r.isCollapsed(i) && r.getStartLineNumber(i) < l && r.getEndLineNumber(i) >= l) return true;
    return false;
  }
  // opts.keepFolds: a hover's reveal, which opens no fold
  function revealOff(off, endOff, opts) {
    if (!ready) return;
    const m = editor.getModel();
    if (!m) return;
    const a = m.getPositionAt(off);
    const b = endOff != null ? m.getPositionAt(endOff) : a;
    const keep = !!(opts && opts.keepFolds);
    revealBand(a.lineNumber, b.lineNumber, a, b, keep);
    // Wrap off: a part can sit past the right edge. Wrap on: revealPosition would scroll vertically and undo the placement.
    // A hidden position: Monaco would take the end of the fold's first line and scroll sideways to it.
    if (!KSettings.get("ui.editorWrap") && !(keep && folded(a.lineNumber))) editor.revealPosition(a);
  }
  function revealLine(l, opts) { revealBand(l, l, null, null, !!(opts && opts.keepFolds)); }
  // What an agent points at (filewatch.css): the line flashes once, and a bar at its left stays a few seconds.
  function flashLine(line) {
    if (!ready || !flashCol) return;
    const m = editor.getModel();
    if (!m || !(line >= 1 && line <= m.getLineCount())) return;
    // two decorations: the flash goes when its animation ends (a line Monaco redraws later must not flash again), the
    // bar stays, with the hover over the whole line
    const bar = { range: new MO.Range(line, 1, line, m.getLineMaxColumn(line)),
                  options: { description: "pair-at", linesDecorationsClassName: "mn-agent-at",
                             hoverMessage: { value: "The agent points here" } } };
    flashCol.set([]);
    flashCol.set([bar, { range: new MO.Range(line, 1, line, 1),
                         options: { description: "pair-flash", className: "mn-flash", isWholeLine: true } }]);
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => {
      if (!flashCol) return;
      // another file shown since: the collection paints on the editor's current model, so the bar must not follow
      if (editor.getModel() !== m) { flashCol.set([]); return; }
      flashCol.set([bar]);
      flashTimer = setTimeout(() => { if (flashCol) flashCol.set([]); }, 3600);
    }, 2400);
  }
  // The person's own jump to a line (fnlens.js, a kernel picked in a menu): one flash in the accent, then nothing stays,
  // so it never reads as the agent's purple mark.
  function markLine(line) {
    if (!ready || !jumpCol) return;
    const m = editor.getModel();
    if (!m || !(line >= 1 && line <= m.getLineCount())) return;
    jumpCol.set([]);
    jumpCol.set([{ range: new MO.Range(line, 1, line, 1),
                   options: { description: "jump-mark", className: "mn-jump", isWholeLine: true } }]);
    clearTimeout(jumpTimer);
    jumpTimer = setTimeout(() => { if (jumpCol) jumpCol.set([]); }, 1600);
  }
  // Keeps line l where the reader sees it across a coming layout change. Call before; call the result after.
  function holdLine(l) {
    if (!ready || !editor.getModel()) return () => {};
    const m = editor.getModel();
    l = Math.min(Math.max(1, l | 0), m.getLineCount());
    const y = editor.getTopForLineNumber(l) - editor.getScrollTop();
    const shown = y >= 0 && y < editor.getLayoutInfo().height;
    return () => {
      if (!ready || editor.getModel() !== m || l > m.getLineCount()) return;
      if (shown) {
        const H = editor.getLayoutInfo().height;
        const lh = editor.getOption(MO.editor.EditorOption.lineHeight);
        const at = Math.max(0, Math.min(y, H - 2 * lh));
        editor.setScrollTop(Math.max(0, editor.getTopForLineNumber(l) - at));
      }
      editor.revealLineInCenterIfOutsideViewport(l);
    };
  }
  // Keeps the caret, the selection and the scroll of the source editor and of each plain editor (the Editor pane)
  // across a coming change that leaves them showing the same text (a visitor's build, liveedit.js guestBuild): Monaco
  // opens a model it is given at line 1, column 1, scrolled to the top, and a write of the whole file does not keep
  // them either. Call before; call the result after. It puts an editor's view back only when code reset it: the editor
  // now shows another model, or its model took a write from writeIf around the editors (__lisWrites), and it still
  // shows the text it showed before. An editor whose model only the person changed meanwhile, by typing or undo, or
  // nobody changed, keeps its view, with whatever the person did to it.
  function holdView() {
    if (!ready) return () => {};
    const held = [editor, ...plain].filter((e) => e.getModel()).map((e) => {
      const model = e.getModel();
      return { e, model, writes: model.__lisWrites, text: model.getValue(), view: e.saveViewState() };
    });
    return () => held.forEach(({ e, model, writes, text, view }) => {
      const m = e.getModel();
      const reset = !!m && (m !== model || m.__lisWrites !== writes);
      if (reset && m.getValue() === text) e.restoreViewState(view);
    });
  }
  function pixelAt(off) {                // viewport pixel of an offset (tests/shots)
    if (!ready) return null;
    const m = editor.getModel();
    if (!m) return null;
    const pos = m.getPositionAt(off);
    editor.revealPositionInCenterIfOutsideViewport(pos);
    editor.render(true);
    const v = editor.getScrolledVisiblePosition(pos);
    const r = $("mon").getBoundingClientRect();
    return { x: r.left + v.left, y: r.top + v.top + v.height / 2 };
  }
  // {modelKey: [{line, sev, msg, ref?}]} | null; ref {code, href} names the refusal's entry on the inline SASS
  // reference page, which the marker's hover shows as a link
  function setMarkers(byKey) {
    if (!ready) return;
    MODELS.forEach((m, key) => {
      const ms = (byKey && byKey[key]) || [];
      MO.editor.setModelMarkers(m, "nvcc", ms.map(x => {
        const ln = Math.min(Math.max(1, x.line | 0), m.getLineCount());
        return {
          severity: x.sev === "warning" ? MO.MarkerSeverity.Warning
                                        : MO.MarkerSeverity.Error,
          ...(x.ref ? { code: { value: x.ref.code, target: MO.Uri.parse(new URL(x.ref.href, document.baseURI).href) } } : {}),
          message: x.msg,
          startLineNumber: ln, startColumn: 1,
          endLineNumber: ln, endColumn: Math.max(2, m.getLineMaxColumn(ln)),
        };
      }));
    });
  }

  // Clear the nvcc markers of the models whose key starts with `prefix` (one document's, "<file>::"), and no other's:
  // setMarkers(null) clears every cached model, another kernel's current error included.
  function clearMarkersOf(prefix) {
    if (!ready) return;
    MODELS.forEach((m, key) => { if (key.indexOf(prefix) === 0) MO.editor.setModelMarkers(m, "nvcc", []); });
  }

  window.SrcView = {
    clearMarkersOf,
    onReady: (cb) => { if (ready) cb(); else readyCbs.push(cb); },
    isReady: () => ready,
    // the text shows, in Monaco or in the early view before it (srcearly.js)
    isShown: () => ready || !!(window.SrcEarly && SrcEarly.shown()),
    showEarly,
    // app_sass.js: the SASS rows are drawn, so Monaco's first run may come once they are painted (letMonacoRun):
    // a task queued from an animation frame runs after that frame's paint
    sassDrawn: () => { if (startMonaco) requestAnimationFrame(() => setTimeout(letMonacoRun, 0)); },
    // Monaco is needed now: the early view stepped aside (srcearly.js), or a pane with none shows (editorpane.js)
    want: letMonacoRun,
    open, ensure, textOf, writeIf, setTextFor, syncClean, renameDoc, CUDA_EXTENSIONS,
    // the Editor pane's plain editors (editorpane.js)
    createPlain, showPlain,
    // Proves adjacent same-class segments coalesce into one decoration per run.
    _roleDecos: () => lastRoleItems,
    // test hook: model registry stats
    _modelStats: () => {
      const arts = new Set(); let dirty = 0;
      MODELS.forEach((m, k) => { arts.add(artifactOf(k)); if (isModelDirty(m)) dirty++; });
      return { models: MODELS.size, artifacts: arts.size, dirty, lru: lruOrder.slice() };
    },
    getText: () => (ready && editor.getModel()) ? editor.getModel().getValue() : "",
    setText: (text) => { if (ready && curKey) setTextFor(curKey, text); },
    setPartDecos, setRoleDecos, setLineDecos, setLineHl, setPinDeco,
    setAfterDecorations, setGutter, setGutterDecos, setDimDecos,
    // test hook: the lines last dimmed by the #if-dimming layer (ifdim.js)
    _dimDecos: () => lastDimLines.slice(),
    // test hook: the heat-lane items last painted, and whether the lane shows
    _gutterDecos: () => lastGutterItems.slice(),
    gutterAt: (line) => gutterByLine.get(line) || null,
    gutterShown: () => ready && !!editor.getOption(MO.editor.EditorOption.glyphMargin),
    // test hook: the after-text items last painted
    _afterDecos: () => lastAfterItems.slice(),
    revealOff, revealLine, holdLine, holdView, pixelAt, setMarkers, flashLine, markLine,
    // the person's cursor line, on a click or a key (pairloop.js human_focus)
    onCursor: (cb) => { if (typeof cb === "function") cursorCbs.push(cb); },
    // the ISA atlas pane's Apply to line (inlineatlas.js)
    replaceSassLine,
    onHover: (cb) => { hoverCb = cb; },
    onMouseDown: (cb) => { mouseDownCb = cb; },
    onChange: (cb) => { changeCb = cb; },
    onCtrlEnter: (cb) => { ctrlEnterCb = cb; },
    focus: () => { if (ready) editor.focus(); },
    // The IDE layer's seam (srcide.js, docs/SOURCE_IDE.md), read-only.
    _editor: () => editor,
    _monaco: () => MO,
    // test hook: the CUDA grammar the early view runs (srcearly.js)
    _cudaLanguage: cudaLanguage,
    modelOf: (key) => MODELS.get(key) || null,
    keys: () => Array.from(MODELS.keys()),
    isReadOnly: () => ready ? editor.getOption(MO.editor.EditorOption.readOnly) : true,
    currentKey: () => curKey,
  };

  // ================================================================ touches
  // Monaco's touch handler (vendor/monaco, the Gesture class of base/browser/touch.ts) listens on the document and
  // cancels every touchstart, touchmove and touchend of a touch that starts on one of its gesture targets (among
  // them an editor's text, a list, a sash, a minimap). A cancelled touchstart ends the browser's own pinch and pan
  // for that whole touch, so on a phone a page zoomed in over an editor could be neither panned nor zoomed back
  // out without a reload. This gate sees each touch event first (capture, on the window) and
  // cancels nothing itself:
  // - no script cancels a touchstart, so the browser may still pinch or pan that touch later;
  // - a touch that has had two fingers down is the browser's until every finger lifts, so a pinch zooms the page
  //   from anywhere, an editor included;
  // - while the page is zoomed in, a one-finger drag in an editor that the editor cannot scroll any further that way
  //   is the browser's too, which pans the page, the way a box scrolled to its end hands a drag on to its page.
  // No script cancels any event of a touch that is the browser's. Monaco still sees every one of them, so its own
  // count of the fingers stays right (a finger it never saw lift would end its fling for good where a browser never
  // reuses a touch's number, as on an iPhone), but what it makes of such a touch stops here: its gesture events (a
  // scroll step, a fling's steps, a tap, a context menu) never reach an editor. Monaco listens for no touchcancel,
  // so the gate also gives it the end of a touch that the browser takes away (a long press that selects text, a
  // system gesture), as a touch that is the browser's.
  // A one-finger drag in an editor is otherwise Monaco's, which scrolls its text, and a tap is Monaco's: Chromium
  // reports no move for a finger that stays within its slop once the touchstart went uncancelled, so a tap is never
  // judged as a drag there. Whether Safari reports such moves was not checked on an iPhone. A stylus that
  // sends touch events is treated as a finger. Mouse, wheel and keyboard events never come through here.
  function gateTouches() {
    const editorAt = (t) => {
      if (!MO || !(t instanceof Element) || !t.closest(".monaco-editor")) return null;
      return MO.editor.getEditors().find((ed) => { const node = ed.getDomNode(); return node && node.contains(t); }) || null;
    };
    // Can the editor still scroll the way a finger that moved by (dx, dy) asks?
    const hasRoom = (ed, dx, dy) => {
      const info = ed.getLayoutInfo(), top = ed.getScrollTop(), left = ed.getScrollLeft();
      if (Math.abs(dy) >= Math.abs(dx)) return dy < 0 ? top < ed.getScrollHeight() - info.height - 1 : top > 1;
      return dx < 0 ? left < ed.getScrollWidth() - info.contentWidth - 1 : left > 1;
    };
    let browsers = false;              // the last touch to start is the browser's, until the next one starts
    let first = null;                  // where the touch's first finger landed, until its drag is judged
    const gate = (e) => {
      const fingers = e.touches.length;
      if (e.type === "touchstart" && fingers === 1) {
        browsers = false;
        first = { x: e.touches[0].clientX, y: e.touches[0].clientY };
      }
      if (fingers > 1) browsers = true;
      // The drag is judged at its first move: a move that a script cancels there costs the browser the whole drag.
      if (!browsers && first && e.type === "touchmove") {
        const t = e.touches[0], ed = window.visualViewport && visualViewport.scale > 1.01 ? editorAt(t.target) : null;
        if (ed && !hasRoom(ed, t.clientX - first.x, t.clientY - first.y)) browsers = true;
        first = null;
      }
      if (browsers || e.type === "touchstart") e.preventDefault = () => {};
      // Monaco's handler reads the lifted fingers from a touchend on the document. Beyond them it only calls the
      // event's preventDefault and stopPropagation, which any event has.
      if (e.type === "touchcancel") {
        browsers = true;
        const end = new Event("touchend");
        end.touches = e.touches;
        end.changedTouches = e.changedTouches;
        document.dispatchEvent(end);
      }
    };
    for (const type of ["touchstart", "touchmove", "touchend", "touchcancel"])
      window.addEventListener(type, gate, { capture: true, passive: true });
    // Monaco's gesture events that act (vendor/monaco, EventType of base/browser/touch.ts), which it sends to an
    // editor, a list, a sash or a minimap. Its start and end events pass, so a sash or a minimap that saw a
    // finger land also sees it lift. A fling's steps come after the last finger lifts, so the touch stays the
    // browser's until the next one starts.
    for (const kind of ["change", "tap", "contextmenu"])
      window.addEventListener("-monaco-gesture" + kind, (e) => { if (browsers) e.stopImmediatePropagation(); }, true);
  }

  gateTouches();
  boot();
})();
