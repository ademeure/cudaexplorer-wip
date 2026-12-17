"use strict";
// window.SrcIde: the IDE layer of the source pane (docs/SOURCE_IDE.md) over srcview.js's editor core: occurrence
// highlighting in its own decoration collection, the src.* Monaco options, cuda language providers (help,
// completion, outline, rename, #include links), the status bar and problems list, and F1 / Ctrl+S. Alt = − 0
// (⌃ on macOS) stay the page's UI scale (uisize.js). Pure CUDA C++ indexing lives in srcide_index.js.
(function () {
  const root = typeof window !== "undefined" ? window : globalThis;
  const IDX = root.KSrcIdeIndex || (typeof require === "function" ? require("./srcide_index.js") : null);
  if (!IDX) throw new Error("SrcIde: srcide_index.js must load before srcide.js");
  const { wordAt, occurrences, selectionMatches, outline, declarations, definitionsAt, projectSymbols, foldRanges, indentRanges, enclosingSymbol, includeAt, resolveInclude, dottedAt, isKeyword, blankNonCode, SHORTCUTS, shortcutGroups, shortcutColumns, sassContextAt, inlineHelpAt, inlineCompletions, binderNames, markOffText, fileOfOrigin, lineIndex, noDirectives, outlineScan, localsOf, localDeclAt, indexAsync } = IDX;
  const PURE = { wordAt, occurrences, selectionMatches, outline, declarations, definitionsAt, projectSymbols, foldRanges, indentRanges, enclosingSymbol,
                 includeAt, resolveInclude, dottedAt, isKeyword, blankNonCode, SHORTCUTS, shortcutGroups, shortcutColumns,
                 sassContextAt, inlineHelpAt, inlineCompletions, binderNames, markOffText, fileOfOrigin };
  if (typeof document === "undefined") {
    if (typeof module === "object" && module.exports) module.exports = PURE;
    return;
  }

  const $ = (id) => document.getElementById(id);
  const get = (id) => KSettings.get(id);
  let editor = null, MO = null;
  let occCol = null;                     // the occurrence decorations, OWN collection
  let occTimer = null;
  let lastOcc = { kind: "none", symbol: "", count: 0 };   // test hook
  const OCC_LIMIT = 2000;

  // settings.js's Monaco bridge applies font, wrap and minimap; this applies the rest, so they never write the same key.
  const OPTION_IDS = ["src.contextMenu", "src.stickyScroll", "src.indentGuides",
    "src.whitespace", "src.cursorLine", "src.bracketColors", "src.folding",
    "src.completions"];
  function applyOptions() {
    if (!editor) return;
    const bp = !!get("src.bracketColors"), guides = !!get("src.indentGuides");
    editor.updateOptions({
      contextmenu: !!get("src.contextMenu"),
      stickyScroll: { enabled: !!get("src.stickyScroll"), maxLineCount: 3 },
      // Nothing marks the block around the cursor: the active bracket guide drew a half box over every block.
      guides: { indentation: guides, highlightActiveIndentation: false,
                bracketPairs: false, bracketPairsHorizontal: false },
      bracketPairColorization: { enabled: bp },
      renderWhitespace: String(get("src.whitespace") || "selection"),
      renderLineHighlight: String(get("src.cursorLine") || "gutter"),
      folding: !!get("src.folding"),
      quickSuggestions: get("src.completions") ? { other: true, comments: false, strings: false } : false,
      suggestOnTriggerCharacters: !!get("src.completions"),
      find: { seedSearchStringFromSelection: "selection", addExtraSpaceOnTop: false },
    });
  }

  // Overlay decorations, not inline: an inline class drowned under the heat tint and split per token, boxing
  // threadIdx, . and x apart.
  function scheduleOcc() {
    if (occTimer) clearTimeout(occTimer);
    occTimer = setTimeout(paintOcc, 50);
  }
  function paintOcc() {
    occTimer = null;
    if (!editor || !occCol) return;
    const m = editor.getModel();
    if (!m) { occCol.set([]); lastOcc = { kind: "none", symbol: "", count: 0 }; return; }
    const sel = editor.getSelection();
    const text = m.getValue();
    let items = [], kind = "none", symbol = "", curOff = -1;
    if (sel && !sel.isEmpty()) {
      if (get("src.selectionMatches")) {
        symbol = m.getValueInRange(sel);
        items = selectionMatches(text, symbol, OCC_LIMIT);
        kind = "selection";
        const s0 = m.getOffsetAt(sel.getStartPosition());
        items = items.filter(it => it.start !== s0);
      }
    } else if (sel && get("src.occurrences")) {
      const off = m.getOffsetAt(sel.getPosition());
      const w = wordAt(text, off);
      if (w && !isKeyword(w.word)) {
        symbol = w.word; curOff = w.start;
        items = occurrences(text, symbol, OCC_LIMIT);
        kind = "word";
      }
    }
    if (kind === "word" && items.length < 2) { items = []; }
    lastOcc = { kind: items.length ? kind : "none", symbol: items.length ? symbol : "", count: items.length };
    occCol.set(items.map(it => ({
      range: MO.Range.fromPositions(m.getPositionAt(it.start), m.getPositionAt(it.end)),
      options: { className: kind === "selection" ? "mn-occ-sel"
                 : (it.start === curOff ? "mn-occ-cur" : "mn-occ"),
                 description: "src-occurrence", stickiness: 1 },
    })));
  }

  // Ctrl+S builds: the only save this pane knows is a build (the project write-back rides it).
  function pressBuild() {
    const b = $("edGo");
    if (b && !b.disabled && b.offsetParent !== null) { b.click(); return true; }
    if (window.LiveEdit && LiveEdit.recompile && LiveEdit.editable && LiveEdit.editable()) {
      LiveEdit.recompile(); return true;
    }
    return false;
  }
  function zoom(delta) {
    const spec = KSettings.spec("src.fontDelta") || {};
    let v = delta == null ? 0 : (Number(get("src.fontDelta")) || 0) + delta;
    if (spec.min != null) v = Math.max(spec.min, v);
    if (spec.max != null) v = Math.min(spec.max, v);
    KSettings.set("src.fontDelta", v);
  }
  function view() {
    const a = window.SrcPair && SrcPair.visibleA ? SrcPair.visibleA() : null;
    return a || editor;
  }
  function wireKeys() {
    editor.onKeyDown(e => {
      const k = e.browserEvent && e.browserEvent.key;
      if (/^(Control|Meta|Shift|Alt)$/.test(k || "")) return;   // a bare modifier
      if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
      if (e.keyCode === MO.KeyCode.KeyS && !e.shiftKey) {
        e.preventDefault(); e.stopPropagation(); pressBuild();
      }
    });
  }

  // One registration per page; providers read settings at call time, so a toggle applies without a reload.
  let providersDone = false;
  const artifactFiles = () => {
    const a = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
    const d = a && a.data ? a.data : null;
    const out = [];
    if (d) {
      // liveedit's rule: a single file keys its one model "".
      const single = !d.files || d.files.length <= 1;
      (d.files || []).forEach(f => out.push({ path: f.path, text: f.orig_source || "", lib: false, single }));
      if (!d.files || !d.files.length)
        out.push({ path: (d.kernel || "source") + ".cu", text: d.orig_source || "", lib: false, single: true });
      (d.library_files || []).forEach(f => out.push({ path: f.path, text: f.source || "", lib: true }));
    }
    document.querySelectorAll("#origTabs .file-tab.ft-extra[data-file]").forEach(b => {
      if (!out.some(f => f.path === b.dataset.file)) out.push({ path: b.dataset.file, text: null, lib: false, extra: true });
    });
    return { file: a ? a.file : null, files: out };
  };
  const keyFor = (file, f) => {
    const sub = window.LiveEdit && LiveEdit.subject ? LiveEdit.subject() : null;
    const F = (sub && sub.file) || file;
    if (!F) return null;
    if (f.lib) return F + "::lib::" + f.path;
    if (f.single) return F + "::";
    return F + "::" + f.path;
  };
  function pathOfKey(key) {
    const i = key.indexOf("::");
    if (i < 0) return null;
    let p = key.slice(i + 2);
    if (p.indexOf("lib::") === 0) p = p.slice(5);
    if (!p) { const { files } = artifactFiles(); p = files.length ? files[0].path : null; }
    return p;
  }
  function keyOfUri(uri) {
    const want = String(uri);
    for (const k of SrcView.keys()) {
      const m = SrcView.modelOf(k);
      if (m && String(m.uri) === want) return k;
    }
    return null;
  }
  const artifactOfKey = (k) => { const i = String(k).indexOf("::"); return i < 0 ? k : k.slice(0, i); };
  const currentArtifact = () => { const k = SrcView.currentKey(); return k ? artifactOfKey(k) : null; };
  const md = (s) => String(s).replace(/[\\`*_{}[\]()#+\-.!|<>]/g, "\\$&");

  // Hover help covers KernelScope's own syntax only: its constructs anywhere, and the inline SASS words where they
  // mean something (binder roles, options, body directives, operands, control spans); CUDA rows still feed completion.
  const hoverRow = (h) => (h && h.kind === "kernelscope") ? h : null;
  // `code` spans in a doc stay code; the rest is escaped.
  const mdDoc = (s) => String(s).split("`").map((p, i) => (i % 2 ? "`" + p + "`" : md(p))).join("");
  // The row's entry on the inline SASS reference page, as an absolute address with its anchor escaped (an anchor
  // such as operand-desc[AUTO] holds brackets), which the hover opens as an ordinary link in a new tab.
  function refHref(url) {
    const at = String(url).indexOf("#");
    const rel = at < 0 ? String(url) : url.slice(0, at + 1) + encodeURIComponent(url.slice(at + 1));
    try { return new URL(rel, document.baseURI).href; } catch (_) { return rel; }
  }
  const helpMarkdown = (hit) => "**" + md(hit.name) + "** · " + md(hit.ctx ? "inline SASS" : "CUDA Explorer syntax")
    + "\n\n`" + hit.sig.replace(/`/g, "'") + "`\n\n" + mdDoc(hit.doc)
    + (hit.example ? "\n\n```cuda\n" + hit.example + "\n```" : "")
    + "\n\n[Inline SASS reference](" + refHref(hit.url) + ")";
  const helpHover = (hit, range) => ({ range, contents: [{ value: helpMarkdown(hit), isTrusted: false, supportHtml: false }] });
  // The card of the virtual register under `pos` of a SASS text, for the SASS pane's Edit mode (sasseditui.js).
  function registerHover(model, pos) {
    if (!MO || !get("src.hoverHelp") || !window.CudaHelp) return null;
    const line = model.getLineContent(pos.lineNumber), col = pos.column - 1, dot = line.lastIndexOf(".", col);
    // over a member (the x of Q0.x) the card is its register's
    const member = dot > 0 && /^\.\w*$/.test(line.slice(dot, col + 1));
    const reg = VregNames.regAt(line, member ? dot - 1 : col);
    if (!reg || (member && reg.end !== dot) || (reg.named && VregNames.isLabel(model.getValue(), line, reg))) return null;
    const row = CudaHelp.inline("body", reg.cls);
    return row && helpHover(row, new MO.Range(pos.lineNumber, reg.start + 1, pos.lineNumber, reg.end + 1));
  }
  function hoverFor(model, pos) {
    if (!get("src.hoverHelp") || !window.CudaHelp) return null;
    const text = model.getValue(), off = model.getOffsetAt(pos);
    // The Tooltips box's "Inline SASS tooltips" (ui.inlineSassTips) off: no card over a __sass__ block's words or its
    // __sass__ keyword (which sassContextAt leaves to the table's own row), its CUDA fallback after `else` aside.
    if (get("ui.inlineSassTips") === false) {
      const ctx = sassContextAt(text, off), w = wordAt(text, off);
      if ((ctx && ctx.token === "__sass__" && ctx.where !== "elsebody") || (w && w.word === "__sass__")) return null;
    }
    const inl = inlineHelpAt(text, off, CudaHelp);
    if (inl) return helpHover(inl.row, MO.Range.fromPositions(model.getPositionAt(inl.start), model.getPositionAt(inl.end)));
    const line = model.getLineContent(pos.lineNumber);
    const col = pos.column - 1;
    const dot = dottedAt(line, col);
    let hit = dot ? hoverRow(CudaHelp.lookup(dot.token)) : null, range = dot;
    if (!hit) {
      const w = wordAt(text, off);
      if (!w) return null;
      hit = hoverRow(CudaHelp.lookup(w.word));
      if (!hit) return null;
      const a = model.getPositionAt(w.start), b = model.getPositionAt(w.end);
      range = { start: a.column - 1, end: b.column - 1 };
    }
    return helpHover(hit, new MO.Range(pos.lineNumber, range.start + 1, pos.lineNumber, range.end + 1));
  }
  const KIND_MAP = () => ({ builtin: MO.languages.CompletionItemKind.Variable,
    qualifier: MO.languages.CompletionItemKind.Keyword, type: MO.languages.CompletionItemKind.Struct,
    ptx: MO.languages.CompletionItemKind.Text, kernelscope: MO.languages.CompletionItemKind.Keyword });
  const INLINE_WINDOW = 600;                 // lines each side of the cursor that completion reads
  function completionsFor(model, pos) {
    if (!get("src.completions") || !window.CudaHelp) return { suggestions: [] };
    const w = model.getWordUntilPosition(pos);
    const range = new MO.Range(pos.lineNumber, w.startColumn, pos.lineNumber, w.endColumn);
    // Inside an inline SASS construct, the words that fit there. A window of lines around the cursor holds any block.
    const ln = pos.lineNumber, first = Math.max(1, ln - INLINE_WINDOW), last = Math.min(model.getLineCount(), ln + INLINE_WINDOW);
    const base = model.getOffsetAt({ lineNumber: first, column: 1 });
    const inl = inlineCompletions(model.getValueInRange(new MO.Range(first, 1, last, model.getLineMaxColumn(last))),
                                  model.getOffsetAt(pos) - base, CudaHelp);
    if (inl) return { suggestions: inl.map(it => ({
      label: it.label, detail: it.detail, documentation: it.doc, insertText: it.insert, sortText: it.sort + it.label,
      kind: it.snippet ? MO.languages.CompletionItemKind.Snippet : MO.languages.CompletionItemKind.Keyword,
      insertTextRules: it.snippet ? MO.languages.CompletionItemInsertTextRule.InsertAsSnippet : undefined,
      range: new MO.Range(ln, model.getPositionAt(base + it.from).column, ln, w.endColumn),
    })) };
    const K = KIND_MAP();
    const items = [];
    for (const e of CudaHelp.TABLE) {
      if (/[.%]/.test(e.name) && e.kind !== "ptx") continue;   // threadIdx.x: the member completes itself
      items.push({ label: e.name, kind: K[e.kind] || MO.languages.CompletionItemKind.Function,
        detail: e.sig, documentation: e.doc, insertText: e.name, range, sortText: "1" + e.name });
    }
    for (const sn of CudaHelp.SNIPPETS) {
      items.push({ label: sn.label, kind: MO.languages.CompletionItemKind.Snippet, detail: "snippet: " + sn.detail,
        insertText: sn.body, insertTextRules: MO.languages.CompletionItemInsertTextRule.InsertAsSnippet,
        range, sortText: "0" + sn.label });
    }
    return { suggestions: items };
  }
  const SYM_KIND = (k) => ({ kernel: MO.languages.SymbolKind.Function, function: MO.languages.SymbolKind.Function,
    struct: MO.languages.SymbolKind.Struct, namespace: MO.languages.SymbolKind.Namespace,
    macro: MO.languages.SymbolKind.Constant, sass: MO.languages.SymbolKind.Object })[k] || MO.languages.SymbolKind.Variable;
  // Nested DocumentSymbols: sticky scroll and Ctrl+Shift+O both read them.
  function symbolsFor(model) {
    const syms = outlineOf(model);
    const n = model.getLineCount();
    // Every inline SASS block has the one name, so the outline's row says its line: a kernel's blocks read apart. The
    // footer keeps the short name for the block the cursor is in (paintStatus), whose hover gives its lines.
    const mk = (s) => ({
      name: s.kind === "sass" ? s.name + ", line " + s.line : s.name,
      detail: s.kind === "kernel" ? "kernel · " + s.detail : s.detail || s.kind,
      kind: SYM_KIND(s.kind), tags: [], children: [],
      range: new MO.Range(s.line, 1, Math.min(n, s.endLine), model.getLineMaxColumn(Math.min(n, s.endLine))),
      selectionRange: new MO.Range(s.line, 1, s.line, model.getLineMaxColumn(s.line)),
      _s: s,
    });
    const roots = [], stack = [];
    for (const s of syms) {
      const d = mk(s);
      while (stack.length && !(s.line >= stack[stack.length - 1]._s.line && s.endLine <= stack[stack.length - 1]._s.endLine
                               && s.kind !== "macro")) stack.pop();
      if (stack.length) stack[stack.length - 1].children.push(d); else roots.push(d);
      if (s.kind !== "macro") stack.push(d);
    }
    const strip = (d) => { delete d._s; d.children.forEach(strip); return d; };
    return roots.map(strip);
  }
  function renameLocation(model, pos) {
    const w = wordAt(model.getValue(), model.getOffsetAt(pos));
    if (!w) return { rejectReason: "no symbol under the cursor" };
    if (/\./.test(w.word)) return { rejectReason: "a built-in dimension cannot be renamed" };
    if (isKeyword(w.word)) return { rejectReason: "a keyword cannot be renamed" };
    const h = window.CudaHelp ? CudaHelp.lookup(w.word) : null;
    if (h && h.kind !== "ptx") return { rejectReason: h.name + (h.kind === "kernelscope" ? " is CUDA Explorer syntax"
      : " is a CUDA " + h.kind) + "; not renamed" };
    return { range: MO.Range.fromPositions(model.getPositionAt(w.start), model.getPositionAt(w.end)), text: w.word };
  }
  function renameEdits(model, pos, newName) {
    const loc = renameLocation(model, pos);
    if (loc.rejectReason) return { edits: [], rejectReason: loc.rejectReason };
    if (!/^[A-Za-z_]\w*$/.test(newName)) return { edits: [], rejectReason: "not a valid identifier" };
    // Code only: a name in a comment, string or #include path is not a use. #define bodies and macro names are renamed.
    const text = model.getValue();
    const RENAME_CAP = 20000;
    const occ = occurrences(blankNonCode(text), loc.text, RENAME_CAP + 1)
      .filter(o => !includeAt(model.getLineContent(model.getPositionAt(o.start).lineNumber)));
    if (occ.length > RENAME_CAP) return { edits: [], rejectReason: "more than " + RENAME_CAP + " uses; use find and replace" };
    const edits = occ.map(o => ({
      resource: model.uri, versionId: model.getVersionId(),
      textEdit: { range: MO.Range.fromPositions(model.getPositionAt(o.start), model.getPositionAt(o.end)), text: newName },
    }));
    return { edits };
  }
  // Each file's declarations index (definitionsAt), read from the text on screen: an open file's model, unsaved edits
  // included, keyed by its version; a file with no model yet, from the artifact's text, for the artifact on screen.
  const declsOfModel = new WeakMap();        // model -> {ver, index}
  let declsOfText = { file: null, byKey: new Map() };     // key -> {text, index}
  function modelDecls(m) {
    const ver = m.getVersionId(), c = declsOfModel.get(m);
    if (c && c.ver === ver) return c.index;
    const index = declarations(m.getValue());
    declsOfModel.set(m, { ver, index });
    return index;
  }
  function textDecls(file, key, text) {
    if (declsOfText.file !== file) declsOfText = { file, byKey: new Map() };
    const c = declsOfText.byKey.get(key);
    if (c && c.text === text) return c.index;
    const index = declarations(text);
    declsOfText.byKey.set(key, { text, index });
    return index;
  }
  // The model of the artifact's file f, made from its text when it has none yet: null when the page has no text.
  function modelOfFile(file, f) {
    const key = keyFor(file, f);
    if (!key) return null;
    return SrcView.modelOf(key) || (f.text == null ? null : SrcView.ensure(key, f.text));
  }
  // The person's own C, C++ and CUDA files, each with its declarations index: a README's code fence, a script and a
  // library header declare nothing here, and a file with neither a model nor text is left out. [{f, key, index}]
  function ownIndexes(file, files) {
    const cudaFile = (path) => SrcView.CUDA_EXTENSIONS.includes(String(path).replace(/^.*?(\.[^./]*)?$/, "$1").toLowerCase());
    const out = [];
    for (const f of files) {
      const key = !f.lib && cudaFile(f.path) ? keyFor(file, f) : null, m = key ? SrcView.modelOf(key) : null;
      if (m) out.push({ f, key, index: modelDecls(m) });
      else if (key && f.text != null) out.push({ f, key, index: textDecls(file, key, f.text) });
    }
    return out;
  }
  // An #include line opens its file; any other name goes to its declaration in the person's own files, and with
  // src.libraryDefinitions on, in a library header the build read when they declare none.
  function definitionFor(model, pos) {
    const { file, files } = artifactFiles();
    const inc = includeAt(model.getLineContent(pos.lineNumber));
    if (inc) {
      const target = resolveInclude(inc.target, files.map(f => f.path), pathOfKey(model.__lisKey || ""));
      const m = target ? modelOfFile(file, files.find(x => x.path === target)) : null;
      if (!m) return libraryInclude(model, inc.target);
      return { uri: m.uri, range: new MO.Range(1, 1, 1, 1) };
    }
    const own = ownIndexes(file, files), hereKey = model.__lisKey;
    if (!own.some(o => o.key === hereKey)) return null;
    const others = own.filter(o => o.key !== hereKey);
    const hits = definitionsAt(modelDecls(model), model.getOffsetAt(pos), others.map(o => o.index));
    if (!hits) return libraryDefinition(model, pos);
    const out = [];
    for (const h of hits) {
      const m = h.file < 0 ? model : modelOfFile(file, others[h.file].f);
      // a link: the jump lands on the name, and Ctrl-hover previews the declaration's whole line
      if (m) out.push({ uri: m.uri, range: new MO.Range(h.line, 1, h.line, m.getLineMaxColumn(h.line)),
                        targetSelectionRange: new MO.Range(h.line, h.col, h.line, h.col + h.name.length) });
    }
    return out.length ? out : null;
  }
  // Go to Definition into the library headers the kernel's build on screen read (docs/SOURCE_IDE.md): the serve names the
  // headers that declare a name (library_symbol), the page reads their text one at a time (AppLive.librarySource,
  // library_source), and its own declarations scan finds the line. Nothing is asked with the setting or the library
  // headers off, or in a look at an older version, whose headers the build on screen need not have read. A Ctrl-hover
  // asks what F12 asks and changes nothing on the page: a header joins the tab strips only when a jump opens it
  // (openByUri), and only a jump writes in the status bar.
  const libraryOn = () => get("src.libraryDefinitions") === true && get("src.libraryDepth") !== false &&
    !!(window.AppLive && AppLive.librarySource && AppLive.artifact && AppLive.artifact() && !AppLive.look());
  const HIDDEN = "Defined in a library header that cannot be shown here. ";
  let libraryAsked = { build: null, map: new Map() };   // the build's answers: question -> the answer's promise
  // A definition asked within this long of F12, Alt+F12, a Ctrl/⌘-click or the editor's menu is a jump's.
  let jumpAt = -Infinity;
  const jumping = () => performance.now() - jumpAt < 1500;
  function wireJumps() {
    const mark = () => { jumpAt = performance.now(); };
    document.addEventListener("keydown", e => { if (e.key === "F12") mark(); }, true);
    document.addEventListener("mousedown", e => {
      if (e.ctrlKey || e.metaKey || (e.target && e.target.closest && e.target.closest(".context-view"))) mark();
    }, true);
  }
  // The answer for the build on screen (AppLive.buildIdentity), from the model's text as it was asked: a reply that
  // lands after another build came on screen (another kernel, a build of other code), during a look, or after an edit,
  // answers nothing and makes no model, because its list and its line belong to what was on screen when it asked. A
  // function's slice or the full load after a parts view is the same build, and keeps it.
  function libraryAnswer(model, ask, show) {
    const ver = model.getVersionId(), build = AppLive.buildIdentity();
    return ask.then(a => (model.isDisposed() || model.getVersionId() !== ver || !build
      || AppLive.buildIdentity() !== build ? null : show(a)), () => null);
  }
  // The read-only model of header `path` with the text the serve gave, which a model of another copy takes on.
  function libraryModel(path, text, sha256) {
    const { file } = artifactFiles(), key = keyFor(file, { path, lib: true });
    if (!key) return null;
    const had = SrcView.textOf(key);
    if (had != null && had !== text) SrcView.syncClean(key, text, { now: true });
    const m = SrcView.modelOf(key) || SrcView.ensure(key, text);
    if (m) m.__libSha = sha256;
    return m;
  }
  // X in X::name, X<...>::name, X.name and X->name, or null.
  function qualifierOf(before) {
    const m = /([A-Za-z_]\w*)\s*(?:<(?:[^<>;{}]|<[^<>;{}]*>)*>)?\s*(?:::|\.|->)\s*$/.exec(before);
    return m ? m[1] : null;
  }
  // The class qualifier X names in one step: the class a typedef or using alias X in the person's own files names
  // (its target's last name before any <), else X itself.
  function classOf(x) {
    const { file, files } = artifactFiles();
    const alias = new RegExp("\\busing\\s+" + x + "\\s*=\\s*([^;{}]+);|\\btypedef\\s+([^;{}]*?)\\b" + x + "\\s*;");
    for (const o of ownIndexes(file, files)) {
      const m = alias.exec(o.index.scan.code);
      const t = m ? /([A-Za-z_]\w*)\s*$/.exec((m[1] || m[2]).split("<")[0]) : null;
      if (t) return t[1];
    }
    return x;
  }
  function libraryDefinition(model, pos) {
    if (!libraryOn()) return null;
    const code = modelDecls(model).scan.code, w = wordAt(code, model.getOffsetAt(pos));
    if (!w || isKeyword(w.word) || !/^[A-Za-z_]\w*$/.test(w.word)) return null;
    const before = code.slice(Math.max(0, w.start - 200), w.start), q = qualifierOf(before);
    const member = /(?:\.|->)\s*$/.test(before), cls = q ? classOf(q) : null, loud = jumping();
    const build = AppLive.buildIdentity(), key = (member ? "." : "") + (cls ? cls + "::" : "") + w.word;
    if (libraryAsked.build !== build) libraryAsked = { build, map: new Map() };
    const asked = libraryAsked.map;
    let ask = asked.get(key);
    if (!ask) {
      ask = libraryLookup(LiveEdit.artifactName(), w.word, member, cls);
      asked.set(key, ask);
      // only an answer is kept: a refusal, an error or a header that did not come is asked again
      const drop = () => { if (asked.get(key) === ask) asked.delete(key); };
      ask.then(a => { if (!a.sure) drop(); }, drop);
    }
    return libraryAnswer(model, ask, a => {
      const out = [];
      for (const h of a.hits) {
        const m = libraryModel(h.path, h.text, h.sha256);
        if (m) out.push({ uri: m.uri, range: new MO.Range(h.line, 1, h.line, m.getLineMaxColumn(h.line)),
                          targetSelectionRange: new MO.Range(h.line, h.col, h.line, h.col + w.word.length) });
      }
      if (!out.length && a.hidden && loud) note(HIDDEN + a.hidden);
      return out.length ? out : null;
    });
  }
  // The declarations of `symbol` in the headers the serve names, read one at a time in its order ->
  // {hits: [{path, sha256, text, line, col}], hidden, sure}. With the class a qualifier names, the first header that
  // declares the name inside that class's braces answers alone. Otherwise each header's best declaration counts (a
  // member after . or ->, else not one, and a definition before a declaration), and when the best tie, every one
  // answers, so Monaco shows its Peek list instead of a guess. sure is false when a header did not come or the serve
  // knows no list for the build (known: false, a build from before builds kept one), and then the answer is not kept,
  // so the next F12 asks again. A refusal throws.
  async function libraryLookup(name, symbol, member, cls) {
    const r = await Panes.op("library_symbol", cls ? { name, symbol, class: cls } : { name, symbol });
    if (!r || r.ok !== true) throw new Error((r && r.error) || "library_symbol failed");
    const score = (d) => (d.member === member ? 0 : 2) + (d.body ? 0 : 1);
    const best = (ds) => ds.reduce((a, d) => (score(d) < score(a) ? d : a));
    const found = [];
    let sure = r.known !== false;
    for (const h of r.headers || []) {
      if (LiveEdit.artifactName() !== name) return { hits: [], hidden: null, sure: false };   // another kernel came
      const t = await AppLive.librarySource(h.path, h.sha256);
      if (!t.ok) { sure = false; continue; }
      const ds = declarations(t.text).byName.get(symbol) || [];
      const hit = (d) => ({ path: h.path, sha256: t.sha256, text: t.text, line: d.line, col: d.col, score: score(d) });
      const inside = cls ? ds.filter(d => d.within.includes(cls)) : [];
      if (inside.length) return { hits: [hit(best(inside))], hidden: null, sure };
      if (ds.length) found.push(hit(best(ds)));
    }
    const top = Math.min(...found.map(f => f.score));
    return { hits: found.filter(f => f.score === top), hidden: found.length ? null : r.hidden || null, sure };
  }
  // An #include line naming a library header the build read opens it, read-only.
  function libraryInclude(model, target) {
    if (!libraryOn()) return null;
    const loud = jumping();
    return libraryAnswer(model, AppLive.librarySource(target, null), r => {
      if (!r.ok) { if (loud) note(r.said); return null; }
      const m = libraryModel(target, r.text, r.sha256);
      return m ? { uri: m.uri, range: new MO.Range(1, 1, 1, 1) } : null;
    });
  }
  // `src`: the editor that asked. The Editor pane (editorpane.js) opens the file in itself and leaves Source alone, and
  // when it cannot show the file, no cursor moves: a jump never lands in the person's own file instead.
  function openByUri(resource, selOrPos, src) {
    const key = keyOfUri(resource);
    if (!key) return false;
    // Opening its path on the current artifact would move the wrong cursor.
    if (artifactOfKey(key) !== currentArtifact()) return false;
    const path = pathOfKey(key);
    const { file } = artifactFiles();
    const plain = !!(src && window.EditorPane && EditorPane._editor && src === EditorPane._editor());
    // a library header Go to Definition read joins the kernel's tab strips as it opens (app_load.js libraryOpened)
    if (path && key.indexOf("::lib::") >= 0 && window.AppLive && AppLive.libraryOpened) {
      const m = SrcView.modelOf(key);
      if (m) AppLive.libraryOpened(path, m.getValue(), m.__libSha);
    }
    if (path && plain) {
      EditorPane.show(path);
      if (EditorPane.file() !== path) return false;
    } else if (path && window.AppLive && AppLive.openSourceFile) AppLive.openSourceFile(file, path);
    if (selOrPos) setTimeout(() => {
      const ln = selOrPos.startLineNumber || selOrPos.lineNumber || 1;
      const col = selOrPos.startColumn || selOrPos.column || 1;
      const ed = plain ? src : view();
      try { ed.setPosition({ lineNumber: ln, column: col }); ed.revealLineInCenter(ln); ed.focus(); }
      catch (e) { /* model switched underneath */ }
    }, 0);
    return true;
  }
  // Go to Symbol in the project (the palette's "$" rows, cmdk.js): the symbols of the person's own files on screen,
  // [{name, kind, path, line, col, open}], read when the palette asks. open() shows the Source pane and goes to the
  // name as a cross-file F12 does.
  function symbolsOnScreen() {
    const { file, files } = artifactFiles(), own = ownIndexes(file, files);
    return projectSymbols(own.map(o => o.index)).map(s => {
      const f = own[s.file].f;
      return { name: s.name, kind: s.kind, path: f.path, line: s.line, col: s.col, open: () => {
        const m = modelOfFile(file, f), PN = window.Panes;
        if (!m) return;
        const pane = PN && PN.paneList ? PN.paneList().find(p => p.id === "orig") : null;
        if (pane && !pane.visible) PN.setPaneVisible("orig", true);
        openByUri(m.uri, { lineNumber: s.line, column: s.col }, null);
      } };
    });
  }
  function initProviders() {
    if (providersDone) return;
    providersDone = true;
    MO.languages.registerHoverProvider("cuda", { provideHover: (m, p) => hoverFor(m, p) });
    MO.languages.registerCompletionItemProvider("cuda", {
      provideCompletionItems: (m, p) => completionsFor(m, p),
    });
    MO.languages.registerDocumentSymbolProvider("cuda", {
      displayName: "CUDA outline",
      provideDocumentSymbols: (m) => symbolsFor(m),
    });
    MO.languages.registerRenameProvider("cuda", {
      resolveRenameLocation: (m, p) => renameLocation(m, p),
      provideRenameEdits: (m, p, name) => renameEdits(m, p, name),
    });
    MO.languages.registerDefinitionProvider("cuda", { provideDefinition: (m, p) => definitionFor(m, p) });
    wireJumps();
    MO.languages.registerFoldingRangeProvider("cuda", { provideFoldingRanges: (m) => foldingFor(m) });
    if (MO.editor.registerEditorOpener)
      MO.editor.registerEditorOpener({ openCodeEditor: (src, resource, sel) => openByUri(resource, sel, src) });
  }

  let statusEl = null, probEl = null, keysDlg = null;
  let outlineCache = { key: null, ver: -1, syms: [] };
  function outlineOf(model) {
    const key = model.__lisKey || String(model.uri), ver = model.getVersionId();
    if (outlineCache.key !== key || outlineCache.ver !== ver)
      outlineCache = { key, ver, syms: outline(model.getValue()) };
    return outlineCache.syms;
  }
  let foldCache = { key: null, ver: -1, tab: 0, ranges: [] };
  function foldsOf(model) {
    const key = model.__lisKey || String(model.uri), ver = model.getVersionId(), tab = model.getOptions().tabSize;
    if (foldCache.key !== key || foldCache.ver !== ver || foldCache.tab !== tab)
      foldCache = { key, ver, tab, ranges: foldRanges(model.getValue(), outlineOf(model), tab) };
    return foldCache.ranges;
  }
  // No range at all: null, which leaves Monaco's own indentation folding (the same empty set).
  function foldingFor(model) {
    const K = MO.languages.FoldingRangeKind;
    const rs = foldsOf(model).map(r =>
      r.kind ? { start: r.start, end: r.end, kind: r.kind === "comment" ? K.Comment : K.Region }
             : { start: r.start, end: r.end });
    return rs.length ? rs : null;
  }

  // The fold verbs: the rows of the Source header's fold menu (#srcFoldAll) and of the Ctrl+K palette.
  // Monaco's own action where it has one; the rest set regions in its folding model, as its own Fold All Regions does
  // by kind.
  function setFolds(ed, collapse, pick) {
    const fc = ed && ed.getContribution("editor.contrib.folding");
    const p = fc && fc.getFoldingModel ? fc.getFoldingModel() : null;
    return Promise.resolve(p).then(fm => {
      if (!fm) return 0;
      const r = fm.regions, flip = [];
      for (let i = 0; i < r.length; i++) if (!!r.isCollapsed(i) !== collapse && pick(r, i)) flip.push(r.toRegion(i));
      if (flip.length) fm.toggleCollapseState(flip);
      return flip.length;
    });
  }
  // The start lines of the folds that hold a function's whole body: a shorter fold on its name line would leave the
  // rest of the body open.
  const wholeFunctions = (m) => new Set(foldsOf(m).filter(r => r.fn).map(r => r.start));
  // The open file's functions, sorted by whether they have SASS (docs/SOURCE_IDE.md "Folding"): a function has SASS
  // when a row of the SASS listing on screen names one of its lines at any inlining level. Resolves to {withSass,
  // without, partial, short, where}: the [first, last] lines of each function with SASS, the fold start lines of
  // those without, how many without have no fold that holds their whole body or a one-line body, and the listing's
  // name for the status bar (" in k"). Resolves to null, after saying why in the status bar, when it cannot tell.
  function sassFunctions(ed) {
    const m = ed.getModel();
    // the rows name the built source's lines, which an edit moves
    if (window.LiveEdit && LiveEdit.isDirty && LiveEdit.isDirty()) {
      note("source changed since the build: build first"); return Promise.resolve(null);
    }
    const has = m && window.SrcLevels && SrcLevels.shownLines ? SrcLevels.shownLines(pathOfKey(m.__lisKey || ""))
      : "no SASS listing on screen";
    if (typeof has === "string") { note(has); return Promise.resolve(null); }
    // the listing's name as the function picker shows it: its option's text, since its value is the mangled symbol
    const opt = $("func") && $("func").selectedOptions[0], picked = opt ? opt.textContent : "";
    const whole = wholeFunctions(m);
    const out = { withSass: [], without: new Map(), partial: 0, short: 0, where: " in " + (picked || "the SASS shown") };
    let codeLines = null, functions = 0;
    outlineOf(m).forEach(f => {
      if (f.kind !== "function" && f.kind !== "kernel") return;
      functions++;
      const first = Math.min(f.headLine || f.line, f.line);
      for (let l = first; l <= f.endLine; l++) if (has.has(l)) { out.withSass.push([first, f.endLine]); return; }
      // a one-line or empty body has nothing to fold: foldRanges' own end, where a line that starts with the closing
      // brace once comments are blanked stays visible
      if (!codeLines) codeLines = blankNonCode(m.getValue()).split("\n");
      const end = f.endLine > f.line && /^\s*\}/.test(codeLines[f.endLine - 1] || "") ? f.endLine - 1 : f.endLine;
      if (end <= f.line) { out.short++; return; }
      if (whole.has(f.line)) out.without.set(f.line, f.name); else out.partial++;
    });
    // a header of structs or macros: "every function in this file has SASS in k" claimed something of k
    if (!functions) { note("no function in this file"); return Promise.resolve(null); }
    return Promise.resolve(out);
  }
  const fns = (n) => n + (n === 1 ? " function" : " functions");
  const named = (names) => names.length <= 4 ? names.join(", ")
    : names.slice(0, 3).join(", ") + " and " + (names.length - 3) + " more";
  // A fold off screen looked like a verb that did nothing and seemed broken (as with functions without SASS that sat
  // below the lines in view): when none of the lines a verb changed is in view, the first
  // comes to the top of the editor.
  function showFirst(ed, lines) {
    if (!lines.length) return;
    const seen = ed.getVisibleRanges().some(v => lines.some(l => v.startLineNumber <= l && l <= v.endLineNumber));
    if (!seen) ed.revealLineNearTop(Math.min(...lines));
  }
  // The folds a verb flips, by start line: setFolds with a pick that records what it picks.
  function flipFolds(ed, collapse, wants) {
    const lines = [];
    return setFolds(ed, collapse, (r, i) => {
      const l = r.getStartLineNumber(i);
      if (!wants(l, r, i)) return false;
      lines.push(l);
      return true;
    }).then(() => { showFirst(ed, lines); return lines; });
  }
  // Each verb says what it did, since a fold of nothing looks like a verb that does not work (as
  // "Collapse functions without SASS" did on kernels where every function has SASS). It names the listing
  // it sorted by ("in k"), because another kernel of the file folds as a function without SASS in k.
  function foldInactive(ed) {
    return sassFunctions(ed).then(s => !s ? 0 : flipFolds(ed, true, (l) => s.without.has(l)).then(lines => {
      const { without, partial, short, where } = s, n = lines.length;
      const said = n ? "collapsed " + fns(n) + " without SASS" + where + ": " + named(lines.map(l => without.get(l)))
        : without.size ? (partial || short ? "the ones it can fold are already collapsed"
                                           : "the functions without SASS" + where + " are already collapsed")
        : partial ? ""
        : short ? "nothing to collapse: " + (short === 1 ? "the function" : "each function") + " without SASS" +
                  where + " is one line"
        : "nothing to collapse: every function in this file has SASS" + where;
      const open = partial ? fns(partial) + " without SASS" + where + " left open: no fold holds the whole body" : "";
      note([said, open].filter(Boolean).join("; "));
      return n;
    }));
  }
  // The functions with SASS open whole, with every fold inside them, so the code that made SASS reads after a
  // Collapse all.
  function unfoldActive(ed) {
    return sassFunctions(ed).then(s => {
      if (!s) return 0;
      // the folds inside such a function, and those around it (a namespace, a #pragma region) that hide it
      const wants = (l, r, i) => s.withSass.some(([a, b]) => (a <= l && l <= b) || (l < a && a <= r.getEndLineNumber(i)));
      return flipFolds(ed, false, wants).then(({ length: n }) => {
        note(n ? "expanded " + n + (n === 1 ? " fold" : " folds") + " in the functions with SASS" + s.where
          : s.withSass.length ? "the functions with SASS" + s.where + " are already expanded"
          : "nothing to expand: no function in this file has SASS" + s.where);
        return n;
      });
    });
  }
  // Each function's whole body, so the file reads as its list of functions.
  function foldFunctions(ed) {
    const whole = wholeFunctions(ed.getModel());
    return flipFolds(ed, true, (l) => whole.has(l)).then(({ length: n }) => {
      note(n ? "collapsed " + fns(n) : whole.size ? "every function is already collapsed"
        : "nothing to collapse: no fold holds a whole function here");
      return n;
    });
  }
  // Every region or every comment, as Monaco's Fold All, Unfold All and Fold All Block Comments do, but through
  // flipFolds, so these verbs too bring what they changed into view and say what they did (else
  // comments folded below the lines in view look like a verb that did nothing).
  const flipEvery = (collapse, comments) => (ed) =>
    flipFolds(ed, collapse, (l, r, i) => !comments || r.getType(i) === "comment").then(({ length: n }) => {
      const what = comments ? (n === 1 ? " comment" : " comments") : (n === 1 ? " fold" : " folds");
      note(n ? (collapse ? "collapsed " : "expanded ") + n + what
        : "no" + (comments ? " comment" : " fold") + (collapse ? " left to collapse" : " is collapsed"));
      return n;
    });
  // [id, palette title, menu, the menu row's word, what it covers (the palette row's meta and the menu row's hover,
  // which never repeats the row's words), run]
  const FOLDS = [
    ["kscope.foldAll", "Collapse all", "fold", "every region", "every brace block, function and comment",
     flipEvery(true, false)],
    ["kscope.foldFunctions", "Collapse every function", "fold", "every function",
     "each function's whole body, so the file reads as its list of functions", foldFunctions],
    ["kscope.foldInactive", "Collapse functions without SASS", "fold", "functions without SASS",
     "each function that no row of the SASS shown maps to", foldInactive],
    ["kscope.foldComments", "Collapse comments", "fold", "comments", "every comment block and run of // lines",
     flipEvery(true, true)],
    ["kscope.unfoldAll", "Expand all", "unfold", "every region", "every brace block, function and comment",
     flipEvery(false, false)],
    ["kscope.unfoldActive", "Expand functions with SASS", "unfold", "functions with SASS",
     "each function a row of the SASS shown maps to, with every fold inside it", unfoldActive],
    ["kscope.unfoldComments", "Expand comments", "unfold", "comments", "every comment block and run of // lines",
     flipEvery(false, true)],
  ];
  // Why a fold verb cannot run now, or "".
  function foldWhyNot() {
    const ed = editor ? view() : null;
    if (!ed || !ed.getModel()) return "no source open";
    return get("src.folding") ? "" : "folding is off (Settings › Source editor)";
  }
  function runFold(id) {
    const f = FOLDS.find(x => x[0] === id), why = foldWhyNot();
    if (!f) return Promise.resolve(0);
    if (why) { note(why); return Promise.resolve(0); }
    return Promise.resolve()
      .then(() => f[5](view()))
      .catch(e => { console.error("srcide fold " + id, e); return 0; });
  }
  // The fold button in the header row (#srcFoldAll), the same as the SASS header's, opens a menu of what
  // to fold or unfold, so that each column offers a choice of several different sets of things. A pick runs the verb
  // and closes the menu, and the status bar says what it did. An icon moved into the drawer by a narrow pane says its
  // word there (data-word, toolbar.css).
  function wireFoldMenu() {
    const slot = $("srcFoldAll");
    if (!slot || slot.firstElementChild || !window.KChrome) return;
    const rows = (label) => FOLDS.filter(f => f[2] === label.toLowerCase()).map(([key, , , word, what]) => ({
      key, text: label + " " + word, tip: what[0].toUpperCase() + what.slice(1),
    }));
    KChrome.foldMenu(slot, "srcFoldMenu", "Choose what to fold or unfold in the source",
      rows("Fold"), rows("Unfold"), runFold);
  }

  const esc = (typeof escHtml === "function") ? escHtml
    : (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  function buildChrome() {
    const mon = $("mon");
    if (!mon || statusEl) return;
    probEl = document.createElement("div");
    probEl.className = "src-problems"; probEl.id = "srcProblems"; probEl.hidden = true;
    statusEl = document.createElement("div");
    statusEl.className = "src-status"; statusEl.id = "srcStatus";
    statusEl.innerHTML =
      '<button type="button" id="srcStatPos" title="Go to line (Ctrl/⌘+G)" data-tip="help">Ln 1, Col 1</button>' +
      '<span id="srcStatNote" class="src-st-note" role="status" aria-live="polite" hidden></span>' +
      '<button type="button" id="srcStatHeat" class="src-st-heat" hidden></button>' +
      '<button type="button" id="srcStatSym" class="src-st-outline" title="Go to symbol (Ctrl+Shift+O)" data-tip="help">outline</button>' +
      '<button type="button" id="srcStatProb" title="Problems from the last build (click for the list; F8 = next)" data-tip="help">no problems</button>' +
      '<span class="src-st-sp"></span>' +
      '<button type="button" id="srcStatZoomOut" data-key-repeats aria-label="Source text smaller" title="Source text smaller (Alt − scales the whole UI; ⌃ on macOS)" data-tip="help">A−</button>' +
      '<button type="button" id="srcStatZoomIn" data-key-repeats aria-label="Source text bigger" title="Source text bigger (Alt = scales the whole UI; ⌃ on macOS)" data-tip="help">A+</button>' +
      '<button type="button" id="srcStatPal" title="Editor commands and their keys; Ctrl/⌘+K searches the whole page" data-tip="help"><span class="src-st-kbd">F1</span> commands</button>' +
      '<button type="button" id="srcStatKeys" aria-label="Keyboard shortcuts" title="Keyboard shortcuts" data-tip="help">?</button>';
    const foot = $("srcFoot");
    if (foot) { foot.appendChild(statusEl); foot.insertAdjacentElement("afterend", probEl); }
    else {
      mon.insertAdjacentElement("afterend", statusEl);
      statusEl.insertAdjacentElement("afterend", probEl);
    }
    $("srcStatPos").onclick = () => picker("srcStatPos", "editor.action.gotoLine");
    $("srcStatSym").onclick = () => picker("srcStatSym", "editor.action.quickOutline");
    $("srcStatProb").onclick = () => toggleProblems();
    // Escape closes the list from inside it or from its chip, before it restores a maximised pane.
    const escapeProblems = (e) => {
      if (e.key !== "Escape" || probEl.hidden || e.defaultPrevented) return;
      e.preventDefault(); e.stopPropagation();
      closeProblems();
    };
    probEl.addEventListener("keydown", escapeProblems);
    $("srcStatProb").addEventListener("keydown", escapeProblems);
    $("srcStatZoomOut").onclick = () => zoom(-1);
    $("srcStatZoomIn").onclick = () => zoom(+1);
    $("srcStatPal").onclick = () => picker("srcStatPal", "editor.action.quickCommand");
    $("srcStatKeys").onclick = () => showShortcuts();
    $("srcStatHeat").onclick = () => {
      const p = editor.getPosition();
      const hit = p && window.SrcLevels ? SrcLevels.pinHit(p.lineNumber, true) : null;
      if (hit && window.Panes) Panes.pinAnchor(hit);
    };
    document.addEventListener("kscope:heatlane", () => paintStatus());
    wireNoSassNote();
    wireFootFit();
    statusEl.hidden = !get("src.statusBar");
    KSettings.on("src.statusBar", v => { statusEl.hidden = !v; if (!v) { probEl.hidden = true; hideNote(); } });
  }
  // Monaco's pickers (go to line, outline, commands) need the editor focused and give it the focus when Escape cancels
  // them, so a keyboard reader lost their place in the footer and their next Tab typed into the source. A cancel
  // returns the focus to the footer button; a pick still lands in the editor.
  function picker(id, action) {
    const ed = view();
    ed.focus();
    ed.trigger("status", action, null);
    const box = ed.getContainerDomNode().querySelector(".quick-input-widget");
    if (!box) return;
    const done = () => { document.removeEventListener("keydown", key, true); document.removeEventListener("focusin", away, true); };
    const key = (e) => {
      if (e.key !== "Escape" || !box.contains(e.target)) return;
      done();
      setTimeout(() => { const b = $(id); if (b && b.checkVisibility()) b.focus(); }, 0);
    };
    const away = (e) => { if (!box.contains(e.target)) done(); };
    document.addEventListener("keydown", key, true);
    document.addEventListener("focusin", away, true);
  }
  function paintStatus() {
    if (!statusEl || statusEl.hidden) return;
    const ed = view();
    const m = ed.getModel(), sel = ed.getSelection();
    const pos = $("srcStatPos"), sym = $("srcStatSym");
    if (!m || !sel) { pos.textContent = "—"; sym.textContent = "outline"; sym.classList.add("src-st-outline"); return; }
    const p = sel.getPosition();
    let t = "Ln " + p.lineNumber + ", Col " + p.column;
    if (!sel.isEmpty()) {
      const n = m.getValueLengthInRange(sel);
      const lines = sel.endLineNumber - sel.startLineNumber + 1;
      t += " (" + n + " selected" + (lines > 1 ? ", " + lines + " lines" : "") + ")";
    }
    pos.textContent = t;
    paintHeatCount(p.lineNumber);
    if (sym.classList.contains("src-st-warn")) return;      // a note() holds the symbol's place until it ends
    const enc = enclosingSymbol(outlineOf(m), p.lineNumber);
    // A bare "—" button read as nothing at all.
    sym.textContent = enc ? (enc.kind === "kernel" ? "◆ " : "") + enc.name : "outline";
    sym.classList.toggle("src-st-outline", !enc);
    sym.title = enc ? enc.kind + " " + enc.name + " (lines " + enc.line + "–" + enc.endLine + ") · Ctrl+Shift+O for the outline"
                    : "Go to symbol (Ctrl+Shift+O)";
    if (enc) delete sym.dataset.tip; else sym.dataset.tip = "help";   // the symbol is info
  }
  // A click on a line that made no SASS says so in the status bar and offers the nearest counted line (only while the
  // heat lane shows and the text is the built one). It never expires under focus or the pointer.
  let noteTimer = 0, noteLine = 0, noteGo = 0;
  const NOTE_MS = 8000;
  function hideNote() {
    const el = $("srcStatNote");
    clearTimeout(noteTimer); noteTimer = 0;
    if (el && !el.hidden) { el.hidden = true; el.textContent = ""; }
    if (statusEl) statusEl.classList.remove("src-st-noting");
    noteLine = 0; noteGo = 0;
  }
  const laneOn = () => !!(SrcView.gutterShown && SrcView.gutterShown() &&
                          SrcView._gutterDecos && SrcView._gutterDecos().length);
  const hasSass = (n) => { const g = SrcView.gutterAt(n); return !!(g && g.n != null); };
  function nextSassLine(line) {
    const m = editor.getModel();
    const last = m ? m.getLineCount() : 0;
    for (let n = line + 1; n <= last; n++) if (hasSass(n)) return n;
    for (let n = line - 1; n >= 1; n--) if (hasSass(n)) return n;
    return 0;
  }
  function renderNote() {
    const el = $("srcStatNote");
    if (!el || !noteLine) return;
    const go = nextSassLine(noteLine);
    if (el.firstChild && go === noteGo) return;          // nothing moved
    noteGo = go;
    el.innerHTML = '<span class="src-st-note-long">line ' + noteLine + ": no SASS in this function</span>" +
      '<span class="src-st-note-short">no SASS in this function</span>' + (go
      // no-break spaces: the button is a flex box, which drops a space at an item's edge ("line 73has some›")
      ? ' · <button type="button" title="Go to line ' + go + ' and light its SASS rows">line ' + go +
        '<span class="src-st-note-long">&nbsp;has some</span>&nbsp;›</button>'
      : "");
    const b = el.querySelector("button");
    if (b) b.onclick = () => {
      const to = noteGo;
      hideNote();
      editor.setPosition({ lineNumber: to, column: 1 });
      editor.revealLineInCenterIfOutsideViewport(to);
      editor.focus();
      const hit = window.SrcLevels ? SrcLevels.pinHit(to, true) : null;
      if (hit && window.Panes) Panes.pinAnchor(hit);
    };
  }
  function armNoteTimer() {
    clearTimeout(noteTimer);
    noteTimer = setTimeout(() => {
      const el = $("srcStatNote");
      if (el && (el.contains(document.activeElement) || el.matches(":hover"))) armNoteTimer();
      else hideNote();
    }, NOTE_MS);
  }
  function showNoSass(line) {
    const el = $("srcStatNote");
    if (!el) return;
    noteLine = line; noteGo = -1;
    el.textContent = "";
    renderNote();
    el.hidden = false;
    statusEl.classList.add("src-st-noting");
    armNoteTimer();
  }
  function recheckNote() {
    if (!noteLine) return;
    if (!laneOn() || hasSass(noteLine)) { hideNote(); return; }
    renderNote();
  }
  function wireNoSassNote() {
    const T = MO.editor.MouseTargetType;
    const ON_LINE = new Set([T.CONTENT_TEXT, T.CONTENT_EMPTY, T.GUTTER_GLYPH_MARGIN,
                             T.GUTTER_LINE_NUMBERS, T.GUTTER_LINE_DECORATIONS]);
    editor.onMouseDown((e) => {
      hideNote();
      if (!e.event.leftButton || !e.target || !ON_LINE.has(e.target.type)) return;
      const line = e.target.position && e.target.position.lineNumber;
      if (!line || !laneOn()) return;                    // no counts on screen
      if (!statusEl || statusEl.hidden) return;          // no bar to say it in
      if (window.LiveEdit && LiveEdit.isDirty && LiveEdit.isDirty()) return;
      if (hasSass(line)) return;
      if (!editor.getModel().getLineContent(line).trim()) return;
      showNoSass(line);
    });
    editor.onDidChangeCursorPosition((e) => {
      if (noteLine && e.position.lineNumber !== noteLine) hideNote();
    });
    editor.onDidChangeModelContent(() => hideNote());
    document.addEventListener("kscope:heatlane", recheckNote);
    document.addEventListener("kscope:subject", () => hideNote());
  }
  // The editor controls keep their room while the build face ellipsizes.
  let footRaf = 0, footRo = null, footHead = null;
  // While a tip is open tooltips.js parks the title in data-kstip; writing only title would bring a stale face back.
  function setFaceTip(head, t) {
    if (head.hasAttribute("data-kstip")) {
      if (head.getAttribute("data-kstip") === t) return;
      if (t) head.setAttribute("data-kstip", t); else head.removeAttribute("data-kstip");
      if (window.KTooltips && KTooltips.hide) KTooltips.hide();
    } else if (head.title !== t) head.title = t;
  }
  // The bar may take 65 % of a wide footer (srcpane.css). When its items wrap, the box kept that width with its first
  // row at the right end, so the build status was cut beside empty bar: the box takes the width of the row it shows.
  // It is measured again only when the footer's width or the bar's items change, so its own write settles at once.
  function fitBar(foot) {
    const bar = statusEl;
    if (!bar || bar.parentElement !== foot) return;
    const items = [...bar.children].filter((e) => e.getClientRects().length && getComputedStyle(e).position !== "absolute");
    const key = foot.clientWidth + "|" + foot.className + "|" + items.map((e) => e.id + e.className + e.offsetWidth).join();
    if (bar.dataset.fitKey === key) return;
    bar.dataset.fitKey = key;
    bar.style.maxWidth = "";
    let want = "";
    if (!foot.classList.contains("ks-foot-narrow") && items.length) {
      // the bar clips at its one row's height, so a wrapped item ends below it
      const box = bar.getBoundingClientRect();
      const row = items.filter((e) => e.getBoundingClientRect().bottom <= box.bottom + 0.5);
      if (row.length && row.length < items.length)
        want = Math.ceil(box.right - Math.min(...row.map((e) => e.getBoundingClientRect().left))) + "px";
    }
    if (want) bar.style.maxWidth = want;
  }
  function fitFoot() {
    footRaf = 0;
    const foot = $("srcFoot"), st = $("edStatus"), head = $("edStatusHead");
    if (!foot || !st || !head) return;
    fitBar(foot);
    // A UI-size change can clip the face with the footer's box unchanged.
    if (footRo && head !== footHead) {
      if (footHead) footRo.unobserve(footHead);
      footRo.observe(head); footHead = head;
    }
    const shown = (e) => !!(e && !e.hidden && e.getClientRects().length);
    const faceOn = shown(st) && shown(head);
    // A tick's prefix parts and its note ellipsize inside the head (chrome.css .ed-tick-pre), so their cuts count too.
    const over = (e) => !!e && e.scrollWidth > e.clientWidth + 1;
    const cut = () => faceOn && (over(head) || [...head.querySelectorAll(
      ":scope > .ed-tick-pre > *, :scope > .ed-tick-note")].some(over));
    // A first error hidden in place (chrome.css: the open fold or problems list holds it) is no cut: the hover would
    // only repeat the face.
    const held = head.querySelector(":scope > .ed-firsterr");
    const heldOnly = !!held && getComputedStyle(held).visibility === "hidden";
    // A first error with its own hover (the whole error line) needs no face tip: around it, the face's title showed
    // natively beside the error's own tip.
    const ownTip = !!held && !heldOnly && !!(held.getAttribute("title") || held.getAttribute("data-kstip"));
    // A running tick's parts carry their own hovers (each timing, its plain words, the sched words, the label, the
    // note), so the head takes none:
    // a face tip that held the ticking seconds was rewritten every 100 ms, and over a part's open tip it showed as
    // a second, native one.
    const ticking = !!head.querySelector(":scope > .ed-tick-run");
    const face = String(head.innerText || "").replace(/\s+/g, " ").trim();
    setFaceTip(head, cut() && !heldOnly && !ownTip && !ticking ? face : "");
  }
  function wireFootFit() {
    const st = $("edStatus"), foot = $("srcFoot");
    if (!st || !foot) return;
    const sched = () => { if (!footRaf) footRaf = requestAnimationFrame(fitFoot); };
    // LiveEdit replaces the status element when documents change; the footer keeps the observer alive.
    new MutationObserver(sched).observe(foot, { childList: true, subtree: true, characterData: true });
    new MutationObserver(sched).observe(foot, { attributes: true, subtree: true, attributeFilter: ["style", "hidden", "class"] });
    if (window.ResizeObserver) {
      footRo = new ResizeObserver(sched);
      footRo.observe(foot); if (statusEl) footRo.observe(statusEl);
    }
    if (statusEl) statusEl.addEventListener("focusout", sched);
    sched();
  }
  function paintHeatCount(line) {
    const el = $("srcStatHeat");
    if (!el) return;
    const g = window.SrcView && SrcView.gutterAt ? SrcView.gutterAt(line) : null;
    const n = g && g.n != null ? g.n : null;
    el.hidden = n == null;
    if (n == null) return;
    const face = n + " SASS";
    if (el.textContent !== face) el.textContent = face;
    const why = g.title ? String(g.title).replace(/\*\*/g, "") : face;
    el.title = /click/.test(why) ? why : why + " · click to pin its rows";
    el.dataset.tip = "info";
  }
  function markerRows() {
    const rows = [];
    const all = MO.editor.getModelMarkers({});
    const cur = currentArtifact();
    for (const mk of all) {
      if (mk.severity === MO.MarkerSeverity.Hint) continue;   // quiet hints (the ISA Atlas) are not problems
      const key = keyOfUri(mk.resource);
      if (!key || artifactOfKey(key) !== cur) continue;
      rows.push({ key, path: pathOfKey(key) || "", line: mk.startLineNumber, col: mk.startColumn,
                  sev: mk.severity === MO.MarkerSeverity.Error ? "error"
                     : mk.severity === MO.MarkerSeverity.Warning ? "warning" : "info",
                  // the marker starts at the compiler's words (livestatus.js markersFromStderr), and the row's own
                  // column names file:line
                  msg: String(mk.message).replace(/(^|[\s"'(])\/\S*\/([^/\s"']+)/g, "$1$2"),
                  uri: mk.resource });
    }
    const rank = { error: 0, warning: 1, info: 2 };
    rows.sort((a, b) => rank[a.sev] - rank[b.sev] || a.path.localeCompare(b.path) || a.line - b.line);
    return rows;
  }
  let lastProblems = [];                 // test hook
  function paintProblems() {
    if (!statusEl) return;
    const rows = markerRows();
    lastProblems = rows;
    const ne = rows.filter(r => r.sev === "error").length, nw = rows.filter(r => r.sev === "warning").length;
    const chip = $("srcStatProb");
    chip.className = ne ? "src-st-bad" : nw ? "src-st-warn" : "";
    // A build with problems puts its count first in the bar, so a long first error line ellipsizes and Ln/Col drops
    // before the count does. It moves in the page's order, not by CSS order, so Tab visits it first too.
    const at = ne || nw ? statusEl.firstElementChild : $("srcStatSym").nextElementSibling;
    if (chip !== at && chip.nextElementSibling !== at) {
      const had = document.activeElement === chip;
      statusEl.insertBefore(chip, at);
      if (had) chip.focus({ preventScroll: true });
    }
    chip.textContent = !rows.length ? "no problems"
      : (ne ? "✕ " + ne + " error" + (ne === 1 ? "" : "s") : "") + (ne && nw ? "  " : "")
        + (nw ? "⚠ " + nw + " warning" + (nw === 1 ? "" : "s") : "");
    if (probEl.hidden) return;
    renderProblems(rows);
  }
  function renderProblems(rows) {
    // A plain label: the footer chip right under it already counts the problems.
    const hd = '<div class="src-prob-hd"><span>Problems from the last build</span>'
      + '<button type="button" data-act="stderr">compiler output</button>'
      + '<button type="button" data-act="compiler">compiler settings</button>'
      + '<button type="button" class="src-prob-x" data-act="close" aria-label="Close" title="Close" data-tip="help">×</button></div>';
    const body = rows.length ? rows.map((r, i) =>
      // a button, so Tab reaches each row and Enter goes to its line
      '<button type="button" class="src-prob-row" data-i="' + i + '"'
      + (r.path && r.path.includes("/") ? ' title="' + esc(r.path) + ":" + r.line + '"' : "") + '>'
      + '<span class="src-prob-sev sev-' + r.sev + '">' + (r.sev === "error" ? "✕" : r.sev === "warning" ? "⚠" : "i") + "</span>"
      + '<span class="src-prob-at">' + esc((r.path ? r.path.split("/").pop() + ":" : "") + r.line) + "</span>"
      + "<span>" + esc(r.msg) + "</span></button>").join("")
      // what the list holds, not a guess at why it is empty: only diagnostics at a line of this file
      // land here (a ptxas error with no line, or one in an included header, does not), so the sentence never says
      // the build had no errors
      : '<div class="src-prob-empty">No errors or warnings at a line of this file.</div>';
    probEl.innerHTML = hd + body;
    probEl.onclick = (e) => {
      const b = e.target.closest("button[data-act]");
      if (b) {
        if (b.dataset.act === "close") { closeProblems(); return; }
        if (b.dataset.act === "compiler") { if (window.CompilePane) CompilePane.open(); return; }
        if (b.dataset.act === "stderr") {
          const d = document.querySelector("#edStatusBody details.ed-stderr, #edStatus details.ed-stderr");
          if (d) { d.open = true; d.scrollIntoView({ block: "nearest" }); }
          else if ($("edStatus")) $("edStatus").scrollIntoView({ block: "nearest" });
          return;
        }
      }
      const row = e.target.closest(".src-prob-row");
      if (!row) return;
      const r = lastProblems[+row.dataset.i];
      if (r) gotoProblem(r);
    };
  }
  function gotoProblem(r) {
    const ed = view();
    const cur = ed.getModel();
    if (cur && String(cur.uri) === String(r.uri)) {
      ed.setPosition({ lineNumber: r.line, column: r.col || 1 });
      ed.revealLineInCenter(r.line); ed.focus();
    } else openByUri(r.uri, { lineNumber: r.line, column: r.col || 1 });
  }
  // the list goes away under the focus, so focus goes back to the chip that opened it
  function closeProblems() {
    probEl.hidden = true;
    $("srcStatProb").focus();
  }
  function toggleProblems(force) {
    if (!probEl) return;
    probEl.hidden = force == null ? !probEl.hidden : !force;
    if (!probEl.hidden) renderProblems(markerRows());
  }
  function armAndLaunch(verb) {
    if (!window.LaunchPanel || !LaunchPanel.launch) { note("no Execution pane on this page"); return; }
    // a visitor's preview runs nothing: the press asks them to sign in before the panel aims at anything
    if (Panes.preview()) { KPreview.ask(); return; }
    // a measurement, so a read-only reference twin runs it too (LiveEdit.runnable, not editable)
    const LE = window.LiveEdit, can = LE && (LE.runnable || LE.editable);
    if (can && !can()) { note("viewer mode: this page has no serve to run on"); return; }
    if (LaunchPanel.arm && window.LiveEdit && LiveEdit.artifactName) {
      const fn = $("func") ? $("func").value : null;
      LaunchPanel.arm({ kind: "artifact", name: LiveEdit.artifactName(), fn: fn || null }, verb, { reveal: false });
    }
    LaunchPanel.launch(verb);
  }
  function note(text) {                   // a short message in the status bar
    const el = $("srcStatSym");
    if (!el) return;
    el.textContent = text; el.classList.add("src-st-warn");
    clearTimeout(note.timer);
    note.timer = setTimeout(() => { el.classList.remove("src-st-warn"); paintStatus(); }, 2500);
  }
  const toggle = (id) => KSettings.set(id, !get(id));
  const ACTIONS = [
    ["kscope.build", "CUDA Explorer: Build (Ctrl+Enter / Ctrl+S)",
      () => pressBuild() || note("viewer mode: nothing to build here"), 1],
    ["kscope.run", "CUDA Explorer: Run", () => armAndLaunch("run"), 2],
    ["kscope.time", "CUDA Explorer: Time (benchmark)", () => armAndLaunch("time"), 3],
    ["kscope.ktime", "CUDA Explorer: Warp timeline", () => armAndLaunch("ktime"), 4],
    ["kscope.trace", "CUDA Explorer: CUDA trace (values)", () => armAndLaunch("trace"), 5],
    ["kscope.profile", "CUDA Explorer: NCU profile", () => armAndLaunch("profile"), 6],
    ["kscope.markLine", "CUDA Explorer: Warp timeline mark before this line", () => markBeforeLine(), 7],
    ["kscope.toggleHeat", "CUDA Explorer: Toggle SASS heat", () => toggle("src.heat"), 10],
    ["kscope.toggleFollow", "CUDA Explorer: Toggle SASS follow-scroll", () => toggle("sass.follow")],
    ["kscope.toggleOccurrences", "Editor: Toggle symbol occurrence highlight", () => toggle("src.occurrences")],
    ["kscope.toggleWrap", "Editor: Toggle word wrap", () => toggle("ui.editorWrap")],
    ["kscope.toggleMinimap", "Editor: Toggle minimap", () => KSettings.set("ui.editorMinimap", get("ui.editorMinimap") === "on" ? "off" : "on")],
    ["kscope.toggleSticky", "Editor: Toggle sticky scroll", () => toggle("src.stickyScroll")],
    ["kscope.toggleGuides", "Editor: Toggle indentation guides", () => toggle("src.indentGuides")],
    ["kscope.cycleWhitespace", "Editor: Cycle render whitespace", () => {
      const o = ["none", "selection", "boundary", "trailing", "all"];
      KSettings.set("src.whitespace", o[(o.indexOf(get("src.whitespace")) + 1) % o.length]); }],
    ["kscope.zoomIn", "Editor: Source text bigger (A+)", () => zoom(+1)],
    ["kscope.zoomOut", "Editor: Source text smaller (A−)", () => zoom(-1)],
    ["kscope.zoomReset", "Editor: Source text back to the code font size", () => zoom(null)],
    ["kscope.uiBigger", "View: UI scale bigger (Alt =, ⌃ on macOS)", () => { if (window.KSize) KSize.step(1, "key"); }],
    ["kscope.uiSmaller", "View: UI scale smaller (Alt −, ⌃ on macOS)", () => { if (window.KSize) KSize.step(-1, "key"); }],
    ["kscope.uiReset", "View: UI scale 100% (Alt 0, ⌃ on macOS)", () => { if (window.KSize) KSize.step(0, "key"); }],
    ["kscope.problems", "Editor: Show problems from the last build", () => toggleProblems(true)],
    ["kscope.symbols", "Editor: Go to symbol in this file (Ctrl+Shift+O)", () => editor.trigger("palette", "editor.action.quickOutline", null)],
    ["kscope.projectSymbols", "Editor: Go to symbol in project (Ctrl+Alt+O, ⌥⌘O on macOS)", () => window.KCmdk && KCmdk.openSymbols()],
    ["kscope.nextFile", "CUDA Explorer: Next file tab", () => stepFile(+1)],
    ["kscope.prevFile", "CUDA Explorer: Previous file tab", () => stepFile(-1)],
    ["kscope.compilerSettings", "CUDA Explorer: Compiler settings (Execution → Compiler)", () => { if (window.CompilePane) CompilePane.open(); }],
    ["kscope.editorSettings", "CUDA Explorer: Source editor settings", () => { if (window.KSettingsDialog) KSettingsDialog.open("srceditor"); }],
    ["kscope.shortcuts", "Help: Keyboard shortcuts", () => showShortcuts()],
  ];
  function stepFile(dir) {
    const tabs = [...document.querySelectorAll("#origTabs .file-tab[data-file]")]
      .filter(t => t.offsetParent !== null);
    if (tabs.length < 2) { note("one file only"); return; }
    const i = tabs.findIndex(t => t.classList.contains("ft-on"));
    tabs[(i + dir + tabs.length) % tabs.length].click();
  }
  // What a cpu-only server never offers: the GPU verbs and the marks a Warp timeline capture stamps.
  const GPU_ACTIONS = new Set(["kscope.run", "kscope.time", "kscope.trace", "kscope.profile", "kscope.ktime",
                               "kscope.markLine"]);
  function initActions() {
    // Monaco's F1 already lists its own fold actions; these are the ones it lacks, named as Monaco names its own.
    [["kscope.foldFunctions", "Fold All Functions"], ["kscope.foldInactive", "Fold All Functions Without SASS"],
     ["kscope.unfoldActive", "Unfold All Functions With SASS"], ["kscope.unfoldComments", "Unfold All Block Comments"]]
      .forEach(([id, label]) => editor.addAction({ id, label, run: () => runFold(id) }));
    const cpu = !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
    ACTIONS.forEach(([id, label, run, order]) => {
      if (cpu && GPU_ACTIONS.has(id)) return;
      editor.addAction({ id, label, run: () => { try { run(); } catch (e) { console.error("srcide action " + id, e); } },
        contextMenuGroupId: order ? "kscope" : undefined, contextMenuOrder: order });
    });
  }
  function showShortcuts() {
    if (!keysDlg) {
      const mac = /Mac|iPhone|iPad/.test((navigator.platform || "") + " " + (navigator.userAgent || ""));
      keysDlg = document.createElement("dialog");
      keysDlg.className = "src-keys"; keysDlg.id = "srcKeys";
      keysDlg.setAttribute("aria-labelledby", "srcKeysTitle");
      keysDlg.innerHTML = "<h3><span id=\"srcKeysTitle\">Keyboard shortcuts</span> <button type=\"button\" class=\"ks-wn-x\" data-close aria-label=\"Close\" title=\"Close\" data-tip=\"help\">×</button></h3>"
        + "<div class=\"src-keys-body\" tabindex=\"0\" role=\"region\" aria-label=\"Keyboard shortcuts, scrollable\">"
        + shortcutColumns(shortcutGroups(mac))
            .map(col => "<div class=\"src-keys-col\">" + col.map(g => "<section><h4>" + esc(g.title) + "</h4><table>"
              + g.rows.map(([k, w]) => "<tr><td>" + esc(k) + "</td><td>" + esc(w) + "</td></tr>").join("")
              + "</table></section>").join("") + "</div>").join("")
        + "</div>"
        + "<p class=\"src-keys-note\">The source editor's own keys can differ a little on a Mac: F1 in the editor lists every command with its keys.</p>";
      keysDlg.addEventListener("click", e => { if (e.target.closest("[data-close]") || e.target === keysDlg) keysDlg.close(); });
      document.body.appendChild(keysDlg);
    }
    if (!keysDlg.open) keysDlg.showModal();
  }
  function initChrome() {
    buildChrome();
    initActions();
    if (!statusEl) return;
    const sched = (() => { let t = null; return () => { if (t) clearTimeout(t); t = setTimeout(() => { t = null; paintStatus(); }, 40); }; })();
    editor.onDidChangeCursorSelection(sched);
    editor.onDidChangeModel(() => { sched(); paintProblems(); });
    editor.onDidChangeModelContent(sched);
    MO.editor.onDidChangeMarkers(() => paintProblems());
    paintStatus(); paintProblems();
  }

  // Timeline marks (docs/INLINE_SASS.md): the action that writes a mark, and each mark's resolution as after-line text
  // in its own collection (sassmarks.js holds the serve's answer).
  let markCol = null;
  const MARK_NAMES = /(?:__mark__\s*\(\s*|^\s*\.(?:mark|begin)\s+)"((?:[^"\\]|\\.)*)"/gm;
  function nextMarkName(text) {
    const taken = new Set();
    MARK_NAMES.lastIndex = 0;
    for (let m; (m = MARK_NAMES.exec(text));) taken.add(m[1]);
    const L = window.SassMarks && SassMarks.list ? SassMarks.list() : null;
    for (const e of (L && L.marks) || []) taken.add(e.name);
    let k = 1;
    while (taken.has("mark " + k)) k++;
    return "mark " + k;
  }
  function inSassBody(text, off) {
    const at = text.lastIndexOf("__sass__", off);
    if (at < 0) return false;
    let i = text.indexOf("(", at), d = 0;
    if (i < 0 || i >= off) return false;
    for (; i < text.length; i++) {
      if (text[i] === "(") d++;
      else if (text[i] === ")" && --d === 0) break;
    }
    const open = text.indexOf("{", i);
    if (open < 0 || open >= off || /\S/.test(text.slice(i + 1, open))) return false;
    d = 0;
    for (let j = open; j < text.length; j++) {
      if (text[j] === "{") d++;
      else if (text[j] === "}" && --d === 0) return off <= j;
    }
    return true;                                  // unclosed: still inside
  }
  function markBeforeLine() {
    const m = editor && editor.getModel();
    if (!m) return;
    if (Panes.preview()) { KPreview.ask(); return; }       // a visitor's mark is an edit: sign in first
    if (window.LiveEdit && LiveEdit.editable && !LiveEdit.editable()) {
      note("viewer mode: marks need a live serve");
      return;
    }
    const pos = editor.getPosition();
    const ln = pos ? pos.lineNumber : 1;
    const indent = (m.getLineContent(ln).match(/^\s*/) || [""])[0];
    const name = nextMarkName(m.getValue());
    const block = inSassBody(m.getValue(), m.getOffsetAt({ lineNumber: ln, column: 1 }));
    const head = block ? '.mark "' : '__mark__("';
    const text = indent + head + name + (block ? '"' : '");') + "\n";
    editor.pushUndoStop();
    const ok = editor.executeEdits("kscope.markLine",
      [{ range: new MO.Range(ln, 1, ln, 1), text, forceMoveMarkers: true }]);
    editor.pushUndoStop();
    if (ok === false) { note("this file is read-only here"); return; }
    const c0 = indent.length + head.length + 1;
    editor.setSelection(new MO.Selection(ln, c0, ln, c0 + name.length));
    editor.revealLineInCenterIfOutsideViewport(ln);
    editor.focus();
    note(block ? "a .mark row: build, then capture a Warp timeline" : "a __mark__: build, then capture a Warp timeline");
  }
  function openFileOf(file, files) {
    const key = SrcView.currentKey ? SrcView.currentKey() : null;
    return key ? files.find(f => !f.extra && keyFor(file, f) === key) || null : null;
  }
  function markEntriesHere() {
    const L = window.SassMarks && SassMarks.list ? SassMarks.list() : null;
    if (!L || !Array.isArray(L.marks)) return [];
    const { file, files } = artifactFiles();
    const here = openFileOf(file, files);
    if (!here) return [];
    return L.marks.filter(e => e.source !== "sass" && e.origin && e.origin.line
      && fileOfOrigin(files, e.origin.file) === here);
  }
  // the capture on screen's {label, bad, words} when ktime changed its kernel or its build is unverified, else
  // null (Ktimeline.scheduleOnScreen, OutputPaneKtime.ktimeScheduleOf)
  function markSchedule() {
    const block = window.Ktimeline && Ktimeline.scheduleOnScreen ? Ktimeline.scheduleOnScreen() : null;
    return block && window.OutputPaneKtime && OutputPaneKtime.ktimeScheduleOf
      ? OutputPaneKtime.ktimeScheduleOf({ schedule: block }) : null;
  }
  // A mark's time on its line: " · 120 cy" (and, measured on a changed kernel or an unverified build, `sc`'s words),
  // " · not timed", or "" when the capture on screen holds no such mark.
  function markMeasured(e, sc) {
    try {
      const pc = e.kind === "bracket" ? e.first : e.at;
      const v = window.Ktimeline && Ktimeline.marksAt ? Ktimeline.marksAt(pc) : null;
      const m = Array.isArray(v) ? v.find(x => x && x.name === e.name) : null;
      if (!m) return "";
      if (m.timed === false || m.med == null) return " · not timed";
      return " · " + Ktimeline.fmtCy(m.med) + " cy" + (sc ? " · " + sc.words : "");
    } catch (err) { return ""; }
  }
  // The marks' lines are the built text's: none is drawn while the file holds another text.
  function builtTextHere(m) {
    const { file, files } = artifactFiles();
    const f = openFileOf(file, files);
    if (!f || typeof f.text !== "string") return false;
    const LF = MO.editor && MO.editor.EndOfLinePreference ? MO.editor.EndOfLinePreference.LF : 1;
    return m.getValue(LF) === f.text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  }
  // The marks' hover is a listing row's tip (helptips.js data-tip="row"): it shows only while ui.rowTips is on, or
  // where a mark on the line is not timed, since the hover says why.
  const rowTips = () => KSettings.get("ui.rowTips") === true;
  // A long note shows its lead on the line, cut at the last clause break that fits and is outside brackets (else at a
  // word), never inside a token: cut at a fixed length, "before 0x360" read "before 0x3…", another address.
  function noteLead(s) {
    if (s.length <= 60) return s;
    let at = -1, word = -1, depth = 0;
    for (let i = 0; i < 60; i++) {
      const c = s[i];
      if (c === "(") depth++;
      else if (c === ")") depth = Math.max(0, depth - 1);
      else if (c === " ") {
        word = i;
        if (!depth && i >= 20 && /[,;:]/.test(s[i - 1])) at = i - 1;
      }
    }
    if (at < 0) at = word;
    return s.slice(0, at > 0 ? at : 59).replace(/[,;:]$/, "") + /* not a wait: an abbreviated value or static text. */ "…";
  }
  function paintMarks() {
    if (!editor || !MO) return;
    if (!markCol) markCol = editor.createDecorationsCollection([]);
    const m = editor.getModel();
    if (!m) { markCol.clear(); return; }
    const entries = markEntriesHere();
    if (entries.length && !builtTextHere(m)) { markCol.clear(); return; }
    const TIMED = new Set(["placed", "moved", "check"]);
    // a line whose time is a labelled run's leads its hover with the whole label, shown whatever ui.rowTips says
    const sc = markSchedule();
    const timedHover = (measured, hover) => (sc && measured.endsWith(" · " + sc.words)
      ? "**" + md(sc.label) + "**\n\n" + hover : hover);
    const by = new Map();                         // line -> {texts, hover, off, why}
    const put = (ln, text, hover, off, why) => {
      if (!(ln >= 1 && ln <= m.getLineCount())) return;
      const v = by.get(ln) || { texts: [], hover: [], off: true, why: false };
      if (!v.texts.includes(text)) v.texts.push(text);
      v.hover.push(hover);
      v.off = v.off && off;
      v.why = v.why || !!off || !!why;
      by.set(ln, v);
    };
    for (const e of entries) {
      const placed = TIMED.has(e.status);
      const o = e.origin;
      const sass = String(e.text || "").replace(/\s*;\s*$/, "");
      const cut = sass.length > 34 ? sass.slice(0, 33) + /* not a wait: an abbreviated value or static text. */ "…" : sass;
      const hover = "**" + md(e.name) + "** — " + (e.source === "cuda" ? "`__mark__`" : "`." + (e.kind === "bracket" ? "begin`/`.end" : "mark") + "`")
        + ", " + e.status.replace("_", " ")
        + (placed ? (e.kind === "bracket" ? " at " + e.first + "–" + e.last : " before " + e.at + " `" + md(sass) + "`") : "")
        + (e.why ? "\n\n" + md(e.why) : "") + (e.note ? "\n\n" + md(e.note) : "")
        + (e.at_why || e.span_why ? "\n\na capture will not time it here: " + md(e.at_why || e.span_why) : "");
      if (!placed) { put(o.line, markOffText(e.name, e.why || e.status), hover, true); continue; }
      const hollow = !!(e.at_why || e.span_why), check = e.status === "check";
      const measured = markMeasured(e, sc), tip = timedHover(measured, hover), told = tip !== hover;
      if (e.kind === "bracket") {
        put(o.line, "┌ " + e.name + " → " + e.first + "–" + e.last + measured, tip, hollow, check || told);
        if (o.end_line) put(o.end_line, "└ " + e.name, hover, hollow, check);
      } else put(o.line, "⚑ " + e.name + " → " + e.at + " "
        + (e.note ? "· " + noteLead(e.note) : cut)
        + measured, tip, hollow, check || told);
    }
    const decs = [];
    for (const [ln, v] of by) {
      const col = m.getLineMaxColumn(ln);
      decs.push({ range: new MO.Range(ln, col, ln, col), options: {
        description: "kscope-marks", showIfCollapsed: true,
        hoverMessage: rowTips() || v.why ? { value: v.hover.join("\n\n---\n\n") } : undefined,
        after: { content: "   " + v.texts.join("   "), inlineClassName: v.off ? "mn-mark-off" : "mn-mark-after" } } });
    }
    markCol.set(decs);
  }
  // The cursor moves only in the origin's own file; a queued open moves it when that document arrives, unless a newer reveal came.
  let revealWait = null;
  function revealMarkLine(origin, line) {
    if (revealWait) revealWait();                  // a newer reveal: the last one's wait ends
    if (!editor || !(line >= 1)) return false;
    const { file, files } = artifactFiles();
    const f = fileOfOrigin(files, origin);
    const key = f ? keyFor(file, f) : null;
    if (!key) return false;
    const go = () => {
      if (!SrcView.currentKey || SrcView.currentKey() !== key) return false;
      const ed = view();
      try { ed.setPosition({ lineNumber: line, column: 1 }); ed.revealLineInCenter(line); ed.focus(); }
      catch (e) { return false; }                  // model switched underneath
      return true;
    };
    if (go()) return true;
    if (!window.AppLive || !AppLive.openSourceFile) return false;
    AppLive.openSourceFile(file, f.path);          // false: queued until its tab loads
    if (go()) return true;
    const sub = editor.onDidChangeModel(() => { if (go()) done(); });
    const t = setTimeout(() => done(), 10000);
    const done = () => { sub.dispose(); clearTimeout(t); if (revealWait === done) revealWait = null; };
    revealWait = done;
    return true;
  }
  function markFile(origin) {
    const f = fileOfOrigin(artifactFiles().files, origin);
    return f ? f.path : null;
  }
  function initMarks() {
    markCol = editor.createDecorationsCollection([]);
    editor.onDidChangeModel(() => paintMarks());
    let again = null;
    editor.onDidChangeModelContent((e) => {
      if (e && e.isFlush) { setTimeout(paintMarks, 0); return; }
      markCol.clear();
      clearTimeout(again); again = setTimeout(paintMarks, 300);
    });
    // Every measured value is the capture's on screen; a capture of another listing shows none.
    document.addEventListener("kscope:ktime-shown", () => paintMarks());
    KSettings.on("ui.rowTips", () => paintMarks());
    paintMarks();
  }

  function init() {
    editor = SrcView._editor(); MO = SrcView._monaco();
    if (!editor || !MO) return;
    occCol = editor.createDecorationsCollection([]);
    applyOptions();
    OPTION_IDS.forEach(id => KSettings.on(id, applyOptions));
    ["src.occurrences", "src.selectionMatches"].forEach(id => KSettings.on(id, scheduleOcc));
    editor.onDidChangeCursorSelection(scheduleOcc);
    let warmTimer = null;
    const scheduleWarm = () => {
      clearTimeout(warmTimer);
      const m = editor.getModel();
      if (!m || !window.SrcIde || !SrcIde._warmIndex) return;
      warmTimer = setTimeout(() => { if (editor.getModel() === m) SrcIde._warmIndex(m); }, 60);
    };
    editor.onDidChangeModel(() => { occCol.set([]); scheduleOcc(); scheduleWarm(); });
    editor.onDidChangeModelContent(() => { scheduleOcc(); scheduleWarm(); });
    scheduleWarm();
    wireKeys();
    if (typeof initProviders === "function") initProviders();
    if (typeof initChrome === "function") initChrome();
    initMarks();
  }
  function register() {
    if (!window.SrcView || !window.KSettings) return;
    SrcView.onReady(init);
  }
  // The fold button is in the header row from the first layout, not from the editor's arrival about half a second
  // later: a slot that fills after the page is revealed changes which items the row holds (watch left it and the
  // reference came in at 1440 px). Until the editor arrives a pick in its menu does nothing and says nothing:
  // foldWhyNot answers "no source open", and note() has no status bar to write it in yet (buildChrome).
  wireFoldMenu();

  window.SrcIde = Object.assign({ register, zoom, pressBuild, applyOptions, toggleProblems, showShortcuts,
    ACTIONS: () => ACTIONS.map(a => a[0]),
    FOLDS: () => FOLDS.map(([id, title, , , meta]) => ({ id, title, meta })), runFold, foldWhyNot,
    paintMarks, revealMarkLine, markFile, markBeforeLine, symbolsOnScreen,
    _occ: () => lastOcc, _paintOcc: () => { if (occTimer) clearTimeout(occTimer); occTimer = null; paintOcc(); },
    registerHover, _hover: (m, p) => hoverFor(m, p), _complete: (m, p) => completionsFor(m, p), _symbols: (m) => symbolsFor(m), _rename: (m, p, n) => renameEdits(m, p, n),
    _definition: (m, p) => definitionFor(m, p), _problems: () => lastProblems, _paintStatus: paintStatus,
  }, PURE);
  window.SrcIde.indexAsync = indexAsync;
  window.SrcIde._warmIndex = function (model) {
    if (!model) return Promise.resolve(null);
    const key = model.__lisKey || String(model.uri), ver = model.getVersionId(), tab = model.getOptions().tabSize;
    const text = model.getValue();
    return indexAsync("indexAll", { text, tabSize: tab }).then((res) => {
      // The source view may have dropped the model while its index ran (srcview.js touchLru drops an old artifact's
      // models): its index is then of no use, and reading the model would throw "Model is disposed!".
      if (res && !model.isDisposed() && model.getVersionId() === ver) {
        outlineCache = { key, ver, syms: res.syms };
        foldCache = { key, ver, tab, ranges: res.folds };
        // the worker sends no declarations (srcide_index.js workerEntry); the in-page fallback sends the full index
        if (res.decls) declsOfModel.set(model, { ver, index: res.decls });
      }
      return res;
    });
  };
})();
