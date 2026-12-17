// Inline SASS control words and the block optimizer in the Source editor (docs/INLINE_SASS.md §5, "Pin and strip" and
// "Optimize a block"). Inside a __sass__ block the Ctrl+. menu offers to pin stalls only ({S<n> [Y]} while leaving
// scoreboards to the scheduler) or full control words ({S W R B}), to strip every span so the scheduler decides again
// (each for that block or for every block), to optimize the block's order and registers with the switches set in the
// SASS pane's optimize dialog (sassedit.js), and to open the settings every inline SASS build reads (the Compiler tab's
// card). A pinned build does not yet always ship the bytes of the build before it (docs/INLINE_SASS.md §5). The serve's inline_sass_words and
// inline_sass_optimize ops do the rewrite; this file lands a reply as one edit, so one undo reverts it and diff on
// write shows it, and marks each row the pin left alone, or each optimizer note, with why.
(function () {
  "use strict";
  const OWNER = "inline-words";
  let editor = null, MO = null, busy = false;

  const curName = () => ((document.getElementById("kernel") || {}).value || "").replace(/\.json$/, "");
  // a line with detail on hover stays up long enough to hover it
  const say = (text, kind, title) => window.KStateBar && KStateBar.toast(text, { kind, title, ms: title ? 15000 : 0 });

  // the [open, close] lines of the __sass__ block whose braces hold `line` (app_source.js scanSassBlocks)
  function blockAt(text, line) {
    if (typeof scanSassBlocks !== "function" || text.indexOf("__sass__") < 0) return null;
    const b = scanSassBlocks(text).find((s) => s.open <= line && line <= s.close);
    return b ? [b.open, b.close] : null;
  }

  function optimizeDisabled() {
    const status = window.UICaps?.status?.();
    if (!status) return "Waiting for server status.";
    return status.public ? SassEdit.publicOptimizeTip : undefined;
  }

  function provideCodeActions(model, range) {
    const none = { actions: [], dispose() {} };
    const line = range.startLineNumber;
    if (!blockAt(model.getValue(), line)) return none;
    const act = (title, action, all, extra) => ({ title, kind: "refactor.rewrite",
      command: { id: "kscope.words.run", title,
        arguments: [{ action, line: all ? null : line, ...(extra || {}) }] } });
    // Pin stalls only ({S<n> [Y]}), scoreboards only ({S- W R B}) or full control words ({S W R B}), strip spans,
    // optimize, or open inline SASS build settings (the Compiler tab's card, compilepane.js).
    return { actions: [act("Pin stalls only: this block", "pin", false, { mode: "stalls_only" }),
                       act("Pin stalls only: all blocks", "pin", true, { mode: "stalls_only" }),
                       act("Pin scoreboards only: this block", "pin", false, { mode: "scoreboards_only" }),
                       act("Pin scoreboards only: all blocks", "pin", true, { mode: "scoreboards_only" }),
                       act("Pin control words: this block", "pin", false, { mode: "full" }),
                       act("Pin control words: all blocks", "pin", true, { mode: "full" }),
                       act("Strip words: this block", "strip"),
                       act("Strip words: all blocks", "strip", true),
                       { ...act("Optimize this block", "optimize"), disabled: optimizeDisabled() },
                       act("Inline SASS settings", "settings")], dispose() {} };
  }

  // POST one of the two ops with the editor's text; its reply, or null when no answer came
  async function ask(op, body) {
    try {
      const resp = await fetch("api/" + op, { method: "POST",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      return await resp.json();
    } catch (e) { return null; }
  }

  // land a reply's source as one edit: one undo reverts it, and diff on write shows it. Only the changed middle is
  // replaced, so the cursor and the scroll stay where they were (filewatch.js writeDisk). False when the text moved.
  function land(m, ver, before, after) {
    // writeIf(null, …) writes the open model, so a reply for a file the person has since left lands nowhere
    if (editor.getModel() !== m) return false;
    const ed = FileWatchLogic.logic.minimalEdit(before, after);
    const a = m.getPositionAt(ed.start), z = m.getPositionAt(ed.end);
    const range = { startLineNumber: a.lineNumber, startColumn: a.column, endLineNumber: z.lineNumber, endColumn: z.column };
    if (window.KPair && KPair.beforeWrite && window.LiveEdit && LiveEdit.workingTexts)
      KPair.beforeWrite((LiveEdit.workingTexts() || {}).files);
    return SrcView.writeIf(null, { version: ver }, ed.text, { range, source: OWNER }).ok;
  }

  async function run(arg) {
    if (arg && arg.action === "settings") { if (window.CompilePane && CompilePane.openEveryBuild) CompilePane.openEveryBuild(); return; }
    const m = editor && editor.getModel();
    const name = curName();
    if (busy || !m || !name || !arg) return;
    const ver = m.getVersionId(), before = m.getValue();
    const optimize = arg.action === "optimize";
    const disabled = optimize && optimizeDisabled();
    if (disabled) return say(disabled, "bad");
    const body = optimize ? { name, line: arg.line, source: before } : { name, action: arg.action, source: before };
    if (!optimize && arg.line != null) body.line = arg.line;
    if (!optimize && arg.mode) body.mode = arg.mode;
    if (!optimize && arg.single_instance_only != null) body.single_instance_only = !!arg.single_instance_only;
    const features = optimize && window.SassEdit && SassEdit.optAsked ? SassEdit.optAsked() : {};
    if (Object.keys(features).length) body.features = features;
    busy = true;
    if (optimize && window.KStateBar) KStateBar.toast("Optimizing the block's order and registers…", { busy: performance.now() });
    const r = await ask(optimize ? "inline_sass_optimize" : "inline_sass_words", body);
    busy = false;
    if (!r || r.ok !== true)
      return say((r && r.error) || (optimize ? "The optimizer gave no answer." : "The control words could not be read: no answer."), "bad");
    // the file was closed while the op ran (its model disposed): nothing to mark or land, and the busy line must go
    if (m.isDisposed()) return say("The file was closed before the answer came; nothing was written.", "bad");
    // "pad" marks a note about the pads after a row, which is not a row left unpinned (words.py pin)
    const skipped = r.skipped || [];
    const skipLine = (s) => Math.max(1, Math.min(s.line || s.open_line || arg.line || 1, m.getLineCount()));
    const notes = optimize ? (r.notes || []).map((n) => ({ line: skipLine({}), why: n }))
                           : skipped.map((s) => ({ line: skipLine(s), why: (s.pad ? "" : "Not pinned: ") + s.why }));
    MO.editor.setModelMarkers(m, OWNER, notes.map((s) => ({ severity: MO.MarkerSeverity.Info,
      message: s.why, startLineNumber: s.line, startColumn: 1,
      endLineNumber: s.line, endColumn: m.getLineMaxColumn(s.line) })));
    // a pin that left rows alone says so in a few words, and lists them, with why, on hover
    const left = new Set(skipped.filter((s) => !s.pad).map((s) => s.line || s.open_line)).size;
    const leftNote = left ? `; ${left} not pinned` : "";
    const pinDetail = [r.pads ? `${r.pads} scheduler pads pinned as NOP rows` : "",
                       ...skipped.map((s) => `line ${s.line || s.open_line || "?"}${s.pad ? "" : " not pinned"}: ${s.why}`)]
      .filter(Boolean).join("\n");
    if (!r.changed) {
      if (optimize) return say(r.applied === false ? "No gain found: " + (r.reason || "the block stays") : "The block stays as written.");
      if (arg.action !== "pin") return say("No control word to strip.");
      return say(r.unchanged ? "Already pinned" + leftNote : `Nothing pinned; ${left} rows left`, "", pinDetail);
    }
    if (!land(m, ver, before, r.source))
      return say("The source changed, or another file is open; try again.", "bad");
    // nothing compares the optimized block's outputs, so the line says so and the hover says how
    if (optimize) return say(`Moved ${r.moved} rows; outputs not compared`, "",
      `Renamed ${r.renamed} register uses. To compare outputs, pin the version you start from before you ` +
      `optimize (the header's ref chip: Pin this version), then build and press Compare vs ref.`);
    if (arg.action === "pin") {
      const what = arg.mode === "stalls_only" ? `Pinned stalls on ${r.pinned} rows`
        : arg.mode === "scoreboards_only" ? `Pinned scoreboards on ${r.pinned} rows` : `Pinned ${r.pinned} rows`;
      return say(what + (r.pads ? `, ${r.pads} pads` : "") + leftNote, "", pinDetail);
    }
    say(`Stripped ${r.stripped} spans` + (r.pads ? ` and ${r.pads} pads` : ""));
  }

  function attach() {
    editor = window.SrcView && SrcView._editor ? SrcView._editor() : null;
    MO = window.SrcView && SrcView._monaco ? SrcView._monaco() : null;
    if (!editor || !MO || attach.done) return;
    attach.done = true;
    MO.languages.registerCodeActionProvider("cuda", { provideCodeActions: (mm, rr) => provideCodeActions(mm, rr) },
                                            { providedCodeActionKinds: ["refactor.rewrite"] });
    MO.editor.registerCommand("kscope.words.run", (_acc, arg) => run(arg));
  }
  if (window.SrcView && SrcView.onReady) SrcView.onReady(attach);
  window.InlineWords = { run, blockAt, _actions: (m, r) => provideCodeActions(m, r) };
})();
