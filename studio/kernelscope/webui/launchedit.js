"use strict";
// The launch pane's editor: Monaco and its two plan grammars, the plan header,
// and the TOML/Python format switch (launchpane.js assembles the parts).
globalThis.LaunchParts = globalThis.LaunchParts || {};
// Tab in the textarea indents the caret's lines by four spaces and Shift+Tab takes up to four back, as Monaco does
// Tab in an editor always indents, and that includes this textarea before Monaco loads.
LaunchParts.INDENT = "    ";
LaunchParts.indentLines = function (ta, out) {
  const v = ta.value, a = ta.selectionStart, b = ta.selectionEnd;
  if (!out && a === b) { ta.setRangeText(LaunchParts.INDENT, a, b, "end"); return; }
  const start = v.lastIndexOf("\n", a - 1) + 1;
  const last = b > a && v[b - 1] === "\n" ? b - 1 : b;      // a selection ending at a line's start leaves that line
  const stop = v.indexOf("\n", last), end = stop < 0 ? v.length : stop;
  const lines = v.slice(start, end).split("\n");
  const moved = lines.map((l) => (out ? l.replace(/^( {1,4}|\t)/, "") : LaunchParts.INDENT + l));
  const first = moved[0].length - lines[0].length;
  const total = moved.join("\n").length - lines.join("\n").length;
  ta.setRangeText(moved.join("\n"), start, end, "preserve");
  ta.setSelectionRange(Math.max(start, a + first), Math.max(start, b + total));
};
LaunchParts.edit = function (S, T) {
  const { FORMATS, formatLabel, formatOf, headerOf, headerWarn, langFor, planBody, writtenPlan } = LaunchRules;
  const { $, HDR_DRAFT_MAX, ctrlEnter, evalPlan, flushSave, loadPlan,
    paintKtimePreview, postJson, scheduleSave, setPlanNote } = T;

  // One editor, two documents (HDR says which). The header never saves on idle:
  // a shared file changes every plan that imports it, so writing needs a confirm.
  const headerNow = () => headerOf(S.PLAN);
  async function planRequest(label, op, body) {
    const work = {label, startedAt: performance.now()};
    S.planWait = work; T.paintStatus();
    try { return await postJson(op, body); }
    finally {
      if (S.planWait === work) { S.planWait = null; T.paintStatus(); }
    }
  }
  function stashDraft() {
    if (!S.HDR || !S.HDR_DIRTY || !S.HDR_NAME) return;
    const keys = Object.keys(S.HDR_DRAFT);
    if (keys.length >= HDR_DRAFT_MAX && !(S.HDR_NAME in S.HDR_DRAFT))
      delete S.HDR_DRAFT[keys[0]];
    S.HDR_DRAFT[S.HDR_NAME] = S.ED ? S.ED.getValue() : S.HDR_TEXT;
  }
  function leaveHeader() {
    stashDraft();
    S.HDR = false; S.HDR_DIRTY = false; S.HDR_NAME = ""; S.HDR_KIND = "";
    S.HDR_TEXT = "";
    if (S.ED) { S.ED.setValue(S.TEXT, true); S.ED.setLanguage(langFor(S.FMT)); }
  }
  function backToPlan() { leaveHeader(); T.paint(); }
  async function openHeader() {
    const body = planBody(S.SUB);
    const h = headerNow();
    if (!body || !h || S.HDR_OPENING) return;
    // The plan's unsaved text goes to disk first: the editor is about to hold another file.
    const gen = S.SGEN;
    if (S.DIRTY || S.SAVE_TIMER || S.SAVING) {
      let last = null;
      try { last = await flushSave(); } catch (e) { last = null; }
      if (gen !== S.SGEN) return;
      if (S.DIRTY || S.SAVING || (last && last.ok === false)) {
        S.SAVE_ERR = "the header stays closed: " + (last && last.ok === false
          ? "the plan save was refused (" + (last.error || "?") + ")"
          : "the plan is still saving — press the header again");
        T.paint(); return;
      }
    }
    S.HDR_OPENING = true;
    let r;
    try { r = await planRequest("reading " + h.name + ".py…", "plan_header", body); }
    finally { S.HDR_OPENING = false; }
    if (gen !== S.SGEN) return;
    if (!(r && r.ok)) {
      S.SAVE_ERR = "header not read: " + ((r && r.error) || "refused");
      T.paint(); return;
    }
    if (S.DIRTY) {          // typed into the PLAN while the read was in flight
      S.SAVE_ERR = "the header stays closed: you typed in the plan — it saves "
        + "in a moment, then press the header again";
      T.paint(); return;
    }
    S.HDR = true; S.HDR_NAME = r.name; S.HDR_KIND = r.path_kind;
    S.HDR_TEXT = String(r.source || "");
    const draft = S.HDR_DRAFT[S.HDR_NAME];
    const shown = draft === undefined ? S.HDR_TEXT : draft;
    S.HDR_DIRTY = shown !== S.HDR_TEXT;
    S.SAVE_ERR = "";
    if (S.ED) { S.ED.setValue(shown, true); S.ED.setLanguage(langFor("python")); }
    if (S.HDR_DIRTY)
      setPlanNote("unsaved draft of " + S.HDR_NAME + ".py",
              "the text you left behind when you moved away; save it or " +
              "press [back to plan] and open it again to keep editing");
    T.paint();
  }
  async function saveHeader() {
    const body = planBody(S.SUB);
    const h = headerNow();
    if (!S.HDR || !body || !h) return;
    // Warn about the file the editor loaded, not what the plan points at now.
    const loaded = h.name === S.HDR_NAME ? h
      : { name: S.HDR_NAME, kind: S.HDR_KIND || "shared", used_by: 0 };
    const warn = headerWarn(loaded);
    if (warn && !confirm(warn)) return;
    const text = S.ED ? S.ED.getValue() : S.HDR_TEXT;
    const gen = S.SGEN;
    // The server refuses a name the plan no longer declares, which beats writing the wrong file.
    const sent = { source: text, header: S.HDR_NAME };
    if (S.HDR_KIND === "local" || S.HDR_KIND === "shared") sent.scope = S.HDR_KIND;
    const r = await planRequest("saving " + S.HDR_NAME + ".py…", "plan_header", Object.assign(sent, body));
    if (gen !== S.SGEN) return;
    if (!(r && r.ok)) {
      S.SAVE_ERR = "header not saved: " + ((r && r.error) || "refused");
      T.paint(); return;
    }
    S.HDR_TEXT = text; S.SAVE_ERR = "";
    S.HDR_DIRTY = (S.ED ? S.ED.getValue() : text) !== text;
    if (!S.HDR_DIRTY) delete S.HDR_DRAFT[S.HDR_NAME];
    setPlanNote("saved " + S.HDR_NAME + ".py" +
            (r.path_kind === "local" ? " (this plan's own copy)" : " (shared)"),
            (r.notes && r.notes.length) ? r.notes.join(" · ") :
              "the plan is evaluated again with it");
    T.paint();
    await loadPlan();
    await evalPlan("save");
  }
  async function cloneHeader() {
    const body = planBody(S.SUB);
    const h = headerNow();
    if (!body || !h) return;
    const gen = S.SGEN;
    const name = S.HDR ? S.HDR_NAME : h.name;
    const r = await planRequest("cloning " + name + ".py…", "plan_header_clone",
                             Object.assign({ header: name }, body));
    if (gen !== S.SGEN) return;
    if (!(r && r.ok)) {
      S.SAVE_ERR = "header not cloned: " + ((r && r.error) || "refused");
      T.paint(); return;
    }
    S.SAVE_ERR = "";
    setPlanNote(name + ".py is now this plan's own copy",
            "edits here stop reaching the other plans; delete the file on " +
            "the server to follow the shared header again");
    S.HDR_KIND = "local";
    if (!S.HDR_DIRTY) S.HDR_TEXT = String(r.source || S.HDR_TEXT);
    T.paint();
    await loadPlan();
  }
  function selFormatValue() {
    return S.FMT + (S.PLANCOMMENTS ? "+comments" : "");
  }
  function setFormat(f) {
    if (FORMATS.indexOf(f) < 0) f = FORMATS[0];
    if (f === S.FMT) return;
    S.FMT = f;
    if (S.ED && S.ED.setLanguage) S.ED.setLanguage(langFor(f));
    const sel = $("lxFormat");
    if (sel) sel.value = selFormatValue();
  }
  function noteRetired(r) {
    const now = formatOf(r);
    const was = FORMATS.filter((f) => f !== now)[0];
    setPlanNote("now a " + formatLabel(now) + " plan — the " + formatLabel(was) +
            " file is kept as " + String(r.retired || "").split("/").pop(),
            "switch the format back to convert again; the .prev file is the " +
            "old text, untouched");
  }
  // A plan the serve just wrote (converted or regenerated) becomes the saved text on screen (LaunchRules.writtenPlan).
  function adoptWrittenPlan(r) {
    S.PLAN = writtenPlan(S.PLAN, r);
    setFormat(formatOf(r));
    S.TEXT = String(r.source || ""); S.DIRTY = false;
    if (S.ED) S.ED.setValue(S.TEXT, true);
    S.SAVE_ERR = "";
  }
  // The plan op's `update` (GPU settings, the bench's Perf and power settings) written into the TOML plan on screen
  // -> {ok, error}. GPU_SAVING holds the editor and the GPU fold while it runs (launchpaint.js holdGpuControl), so what
  // the fold shows is what is saved, and a settings change made meanwhile is refused. GPU_SAVING_GEN is the plan
  // generation the save belongs to, because another kernel's fold paints at once and only keeps the hold.
  // `madeOn`, the plan generation (planGen) the change was made on: another kernel's change is refused
  async function updatePlan(update, madeOn) {
    const what = update && update.bench ? "Perf and power settings" : "GPU settings";
    if (madeOn != null && madeOn !== S.SGEN) return { ok: false, error: "the kernel changed before the plan was saved" };
    if (S.GPU_SAVING || S.BUSY || S.HDR) return { ok: false, error: "the plan is busy; try again" };
    if (S.FMT !== "toml") return { ok: false, error: "a Python plan is edited as text" };
    const gen = S.SGEN, body = planBody(S.SUB);
    if (!body) return { ok: false, error: "no kernel is open" };
    S.GPU_SAVING = true;
    S.GPU_SAVING_GEN = gen;
    T.paint();
    let out = { ok: false, error: "the kernel changed before the plan was saved" };
    try {
      await flushSave();
      if (gen !== S.SGEN || S.DIRTY || S.SAVING) return out;
      const source = S.ED ? S.ED.getValue() : S.TEXT;
      const r = await postJson("plan", Object.assign({}, body, { format: "toml", source, update }));
      if (gen !== S.SGEN) return out;
      if (r && r.ok) {
        adoptWrittenPlan(r);
        out = { ok: true };
        // the saved line must not replace the word about a change this save kept out
        if (S.GPU_REFUSED) S.SAVE_ERR = S.GPU_REFUSED;
      } else {
        out = { ok: false, error: (r && r.error) || "refused" };
        S.SAVE_ERR = what + " were not saved: " + out.error;
      }
    } catch (e) {
      out = { ok: false, error: String(e.message || e) };
      if (gen === S.SGEN) S.SAVE_ERR = what + " were not saved: " + out.error;
    } finally {
      if (!out.ok && !update.bench && gen === S.SGEN) S.GPU_ERR = S.SAVE_ERR;
      S.GPU_SAVING = false;
      S.GPU_REFUSED = "";
      T.paint();
    }
    return out;
  }
  // A never-saved default is regenerated in the other format; a saved plan is
  // converted on the server (the old file kept as .prev). A refused conversion
  // leaves a fresh unsaved default of the new format and says why.
  async function switchFormat(to) {
    if (FORMATS.indexOf(to) < 0 || to === S.FMT) return;
    const sub = S.SUB, gen = S.SGEN, body = planBody(sub);
    if (!body) return;
    if (S.HDR) leaveHeader();
    const sel = $("lxFormat");
    if (!S.PLAN || S.PLAN.generated || !S.PLAN.exists) {
      if (S.DIRTY && !confirm("Drop your unsaved edits and show a fresh " +
                            formatLabel(to) + " default?")) {
        if (sel) sel.value = selFormatValue();
        return;
      }
      S.FMT_PICK = to;
      S.DIRTY = false; S.SAVE_ERR = "";
      await loadPlan({ format: to });
      return;
    }
    let last = null;
    for (let i = 0; i < 6 && (S.DIRTY || S.SAVING || S.SAVE_TIMER); i++) {
      try { last = await flushSave(); } catch (e) { last = null; break; }
      if (gen !== S.SGEN) return;
    }
    if (S.DIRTY || S.SAVING || (last && !last.ok)) {
      S.SAVE_ERR = "not converted: " + (last && !last.ok
        ? "the save was refused (" + (last.error || "?") + ")"
        : "the plan is still saving — try again");
      if (sel) sel.value = selFormatValue();
      T.paint(); return;
    }
    const r = await planRequest("converting to " + formatLabel(to) + "…", "plan_convert", Object.assign({ to: to, write: true }, body));
    if (gen !== S.SGEN) return;
    if (r && r.ok) {
      adoptWrittenPlan(r);
      noteRetired(r);
      if (r.notes && r.notes.length) S.NOTE_WHY = r.notes.join(" · ");
      T.paint();
      loadPlan();
      return;
    }
    const g = await postJson("plan_generate", Object.assign(
      { format: to, comments: S.PLANCOMMENTS }, body));
    if (gen !== S.SGEN) return;
    if (!(g && g.ok)) {
      S.SAVE_ERR = "not converted: " + ((r && r.error) || "refused");
      if (sel) sel.value = selFormatValue();
      T.paint(); return;
    }
    S.PLAN = Object.assign({}, S.PLAN || {}, { generated: true, source: g.source,
                                           format: to, resolved: null, summary: {} });
    setFormat(to);
    S.TEXT = String(g.source || ""); S.DIRTY = false; S.SAVE_ERR = "";
    if (S.ED) S.ED.setValue(S.TEXT, true);
    setPlanNote("could not convert the saved plan: " + ((r && r.error) || "refused"),
            "this is a fresh " + formatLabel(to) + " default, NOT saved — edit it " +
            "or press a verb to save it (the saved plan stays until then); " +
            "switch the format back to return to it");
    T.paint();
  }
  // A textarea until Monaco is ready; the vendored Monaco ships no python or toml grammar.
  function mountEditor() {
    const host = $("lxEd");
    if (!host) return;
    if (window.monaco) { mountMonaco(host); return; }
    const ta = document.createElement("textarea");
    ta.id = "lxPlanText"; ta.spellcheck = false;
    ta.value = S.TEXT;
    ta.setAttribute("aria-label", "launch plan");
    host.appendChild(ta);
    ta.addEventListener("input", () => onEdit(ta.value));
    ta.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); ctrlEnter(); return; }
      if (e.key !== "Tab" || e.ctrlKey || e.altKey || e.metaKey) return;
      // read-only only while a GPU setting saves: Tab stays and types nothing; read-only for good: it moves on
      if (ta.readOnly) { if (S.GPU_SAVING) e.preventDefault(); return; }
      e.preventDefault();
      LaunchParts.indentLines(ta, e.shiftKey);
      onEdit(ta.value);
    });
    S.ED = { getValue: () => ta.value,
           setValue: (v) => { ta.value = v; },
           setReadOnly: (ro) => { ta.readOnly = !!ro; },
           setLanguage: () => {},
           focus: () => ta.focus(), kind: "textarea" };
    if (window.SrcView && SrcView.onReady)
      SrcView.onReady(() => { if (S.ED && S.ED.kind === "textarea" && window.monaco) upgrade(host); });
  }
  function upgrade(host) {
    const v = S.ED.getValue();
    host.innerHTML = "";
    mountMonaco(host);
    S.ED.setValue(v, true);
  }
  // The TOML and Python grammars below follow the string, comment and number rules of Monaco's own Monarch
  // grammars (vendor/monaco/esm/vs/basic-languages/cpp/cpp.js; Copyright (c) Microsoft Corporation, MIT licence).
  function defineToml(MO) {
    if (MO.languages.getLanguages().some((l) => l.id === "kplan-toml")) return;
    MO.languages.register({ id: "kplan-toml" });
    MO.languages.setLanguageConfiguration("kplan-toml", {
      comments: { lineComment: "#" },
      brackets: [["{", "}"], ["[", "]"]],
      autoClosingPairs: [{ open: "{", close: "}" }, { open: "[", close: "]" },
        { open: '"', close: '"' }, { open: "'", close: "'" }],
    });
    MO.languages.setMonarchTokensProvider("kplan-toml", {
      tokenizer: {
        root: [
          [/#.*$/, "comment"],
          [/^\s*\[\[?[^\]]*\]\]?/, "type"],                  // [table] / [[array]]
          [/^\s*[A-Za-z0-9_\-]+(?=\s*=)/, "variable"],        // bare key
          [/^\s*"[^"]*"(?=\s*=)/, "variable"],                // quoted key
          [/\b(true|false|inf|nan)\b/, "keyword"],
          [/"""/, "string", "@tdq"], [/'''/, "string", "@tsq"],
          [/"/, "string", "@dq"], [/'/, "string", "@sq"],
          [/[+-]?\d[\d_]*\.\d[\d_]*([eE][-+]?\d+)?|[+-]?\d[\d_]*[eE][-+]?\d+/, "number.float"],
          [/0x[0-9a-fA-F_]+|0o[0-7_]+|0b[01_]+|[+-]?\d[\d_]*/, "number"],
          [/[{}\[\]]/, "@brackets"],
          [/[=,.]/, "delimiter"],
          [/[A-Za-z0-9_\-]+(?=\s*=)/, "variable"],            // inline-table key
        ],
        dq: [[/[^\\"]+/, "string"], [/\\./, "string.escape"], [/"/, "string", "@pop"]],
        sq: [[/[^']+/, "string"], [/'/, "string", "@pop"]],
        tdq: [[/[^"]+/, "string"], [/"""/, "string", "@pop"], [/"/, "string"]],
        tsq: [[/[^']+/, "string"], [/'''/, "string", "@pop"], [/'/, "string"]],
      },
    });
  }
  function defineLangs(MO) {
    if (S.LANGS) return;
    S.LANGS = true;
    defineToml(MO);
    if (MO.languages.getLanguages().some((l) => l.id === "kplan-python")) return;
    MO.languages.register({ id: "kplan-python" });
    MO.languages.setLanguageConfiguration("kplan-python", {
      comments: { lineComment: "#" },
      brackets: [["{", "}"], ["[", "]"], ["(", ")"]],
      autoClosingPairs: [{ open: "{", close: "}" }, { open: "[", close: "]" },
        { open: "(", close: ")" }, { open: '"', close: '"' }, { open: "'", close: "'" }],
    });
    MO.languages.setMonarchTokensProvider("kplan-python", {
      keywords: ["and", "as", "assert", "async", "await", "break", "class",
        "continue", "def", "del", "elif", "else", "except", "finally", "for",
        "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
        "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
        "True", "False", "None"],
      builtins: ["print", "len", "range", "dict", "list", "float", "int",
        "str", "abs", "min", "max", "sum", "zip", "enumerate", "np", "torch"],
      tokenizer: {
        root: [
          [/#.*$/, "comment"],
          [/"""/, "string", "@tdq"], [/'''/, "string", "@tsq"],
          [/"([^"\\]|\\.)*$/, "string.invalid"],
          [/"/, "string", "@dq"], [/'/, "string", "@sq"],
          [/[A-Za-z_]\w*/, { cases: { "@keywords": "keyword", "@builtins": "type", "@default": "identifier" } }],
          [/\d+\.\d*([eE][-+]?\d+)?|\.\d+([eE][-+]?\d+)?|\d+[eE][-+]?\d+/, "number.float"],
          [/0[xX][0-9a-fA-F]+|\d+/, "number"],
          [/[{}()\[\]]/, "@brackets"],
          [/[=<>!+\-*\/%&|^~:,.]/, "delimiter"],
        ],
        dq: [[/[^\\"]+/, "string"], [/\\./, "string.escape"], [/"/, "string", "@pop"]],
        sq: [[/[^\\']+/, "string"], [/\\./, "string.escape"], [/'/, "string", "@pop"]],
        tdq: [[/[^"]+/, "string"], [/"""/, "string", "@pop"], [/"/, "string"]],
        tsq: [[/[^']+/, "string"], [/'''/, "string", "@pop"], [/'/, "string"]],
      },
    });
  }
  function mountMonaco(host) {
    const MO = window.monaco;
    defineLangs(MO);
    if (window.KPlanHelpEditor) KPlanHelpEditor.register(MO);   // hover and completion for plan keys (planhelp_editor.js)
    let quiet = false;
    // The plan's keys and values open as you type unless the person turned that off; Ctrl+Space opens them
    // either way. Words of the document are never offered: only what the plan takes.
    const suggest = () => {
      const on = KSettings.get("launch.planSuggest") !== false;
      return { quickSuggestions: on ? { other: true, strings: true, comments: false } : false,
        suggestOnTriggerCharacters: on, wordBasedSuggestions: "off" };
    };
    const editor = MO.editor.create(host, {
      value: S.TEXT, language: langFor(S.FMT), theme: KSettings.monaco.ensureThemes(MO),
      fontSize: KSettings.monaco.fontSize(-1),
      fontFamily: KSettings.monaco.fontFamily(),
      minimap: { enabled: false }, scrollBeyondLastLine: false,
      lineNumbersMinChars: 3, folding: false, tabSize: 4, insertSpaces: true,
      renderLineHighlight: "line", stickyScroll: { enabled: false },
      automaticLayout: true, wordWrap: "off",
      occurrencesHighlight: "off", contextmenu: false, links: false,
      unicodeHighlight: { ambiguousCharacters: false },
      padding: { top: 4 },
      // the plan help's hover and suggest boxes may grow past the short Plan tab
      fixedOverflowWidgets: true,
      ...suggest(),
    });
    // one listener for the page, which updates whichever editor the pane holds now
    if (!S.SUGGEST_WIRED) {
      S.SUGGEST_WIRED = true;
      KSettings.on("launch.planSuggest", () => { if (S.ED && S.ED.editor) S.ED.editor.updateOptions(suggest()); });
    }
    // + the Execution text size; Tab stays while a GPU setting's save holds the plan read-only for a moment
    KSettings.monaco.register(editor, { delta: -1, pane: "output", keepTab: () => !!S.GPU_SAVING });
    editor.onDidChangeModelContent(() => { if (!quiet) onEdit(editor.getValue()); });
    // Not editor.addCommand: that binding is global and would take Ctrl/⌘-Enter from the source pane.
    editor.onKeyDown(e => {
      if (!(e.ctrlKey || e.metaKey) || e.keyCode !== MO.KeyCode.Enter) return;
      e.preventDefault(); e.stopPropagation();
      ctrlEnter();
    });
    S.ED = { getValue: () => editor.getValue(),
           setValue: (v, silent) => {
             if (editor.getValue() === v) return;
             quiet = !!silent;
             const pos = editor.getPosition();
             editor.setValue(v);
             if (pos) editor.setPosition(pos);
             quiet = false;
           },
           setReadOnly: (ro) => editor.updateOptions({ readOnly: !!ro }),
           setLanguage: (lang) => {
             const m = editor.getModel();
             if (m && m.getLanguageId && m.getLanguageId() !== lang)
               MO.editor.setModelLanguage(m, lang);
           },
           focus: () => editor.focus(), kind: "monaco", editor };
    window.__lxEditor = editor;      // tests read the model through it
  }
  function onEdit(v) {
    if (!planBody(S.SUB)) return;
    if (S.HDR) {                       // the header document: no idle save
      S.HDR_DIRTY = v !== S.HDR_TEXT;
      S.SAVE_ERR = "";
      T.paintStatus(); T.paintHeader();
      return;
    }
    if (v === S.TEXT && !S.DIRTY) return;
    S.DIRTY = v !== S.TEXT;
    if (S.PLAN && S.PLAN.generated) S.DIRTY = true;    // the default is not saved yet
    S.KTPREVIEW = null; S.KTCONTEXT = null;
    paintKtimePreview();
    S.SAVE_ERR = "";
    T.paintStatus();
    if (S.DIRTY) scheduleSave();
  }
  return { adoptWrittenPlan, updatePlan, planGen: () => S.SGEN, headerNow, leaveHeader, backToPlan, openHeader, saveHeader,
    cloneHeader, selFormatValue, setFormat, noteRetired, switchFormat, mountEditor, upgrade,
    onEdit };
};
