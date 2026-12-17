"use strict";
// CUDA source comparisons. SrcPair owns history text reads; Source owns the active file and its live model.
// Each refresh computes on private snapshots, then admits one ready view model. Typing never mutates a visible diff.
(function () {
  const $ = id => document.getElementById(id);
  let diff = null, shown = null, queued = false, cursor = null, target = null, entries = [], rangeStart = 0, rangeEnd = -1, mapper = null;
  let owned = null, jumpWait = null, running = false, requested = false;
  // The latest refresh and the latest jump win (Panes.latest): schedule() supersedes the computation under way, whose
  // reads stop waiting at once, and cancelJump() the jump.
  const REFRESHES = Panes.latest(), JUMPS = Panes.latest();
  let localRequest = false, pendingHuman = false;
  const historyMode = () => pendingHuman ? "human" : KSettings.get("diff.mode");
  let navigationEpoch = 0, mappingQueue = Promise.resolve();
  const buildTimes = new WeakMap();
  const sourceHashes = new WeakMap();
  // A frozen version that cannot be read stays unavailable in this pane until reload.
  const failedSources = new Map();
  function cancelJump() {
    JUMPS.cancel();
    if (jumpWait) { jumpWait.dispose(); jumpWait = null; }
  }
  const pane = $("diffPane"), host = $("diffMon"), status = $("diffStatus");
  // Monaco itself scrolls for several milliseconds after a context change, so only input says that the person moved.
  let viewInputs = 0;
  for (const type of ["wheel", "pointerdown", "touchstart"])
    host.addEventListener(type, () => { viewInputs++; }, { capture: true, passive: true });
  // A key counts unless it only reads. A modifier alone or a copy must not keep Monaco's own scroll, and any
  // other key may move the view or the selection.
  host.addEventListener("keydown", e => {
    const copies = (e.ctrlKey || e.metaKey) && /^(c|Insert)$/i.test(e.key);
    if (!copies && !/^(Control|Shift|Alt|AltGraph|Meta)$/.test(e.key)) viewInputs++;
  }, { capture: true, passive: true });

  let runRows = null, runEpoch = 0;
  const buildIdentity = a => AppLive.artifactIdentity?.() || a.data;
  async function history(a, key) {
    const mode = historyMode();
    if (mode === "versions") return DiffHistory.versions(a, AppLive.versions(), AppLive.workingVersion(),
      window.FileWatch?.sourceWrites(a.file) || [], buildTimes.get(buildIdentity(a)) || 0);
    if (mode === "human") return window.PairLoop?.attached() ? [{ id: "human", human: true, label: "Your edits" }] : [];
    if (mode === "agent") return (window.PairLoop?.sourceChanges() || [])
      .map((c, i) => ({ ...c, label: "Agent change " + (i + 1) }));
    if (!runRows || runRows.file !== a.file || runRows.epoch !== runEpoch) {
      const epoch = runEpoch;
      const r = await Panes.httpJson("data/rindex.json", { cache: "no-store" });
      if (!r.ok || !Array.isArray(r.json?.runs)) throw new Error("Run history could not be read.");
      runRows = { file: a.file, epoch, rows: r.json.runs };
    }
    return DiffHistory.runs(a, runRows.rows);
  }
  async function textOf(entry, a, fd, key, side) {
    if (entry.human) {
      if (side !== "before") return { text: SrcView.getText() };
      const baseline = window.PairLoop?.humanBase(key.slice(key.indexOf("::") + 2));
      return baseline == null ? { why: "This file has no editable source in the agent folder." } : { text: baseline };
    }
    if (entry.now) return { text: SrcView.getText() };
    if (entry.build || (a.look && entry.version === a.look)) return { text: fd.orig_source || "" };
    // The source hash proves a single main file's text, including comment-only edits with the same cubin.
    const hash = entry.version && AppLive.versionById(entry.version)?.hashes?.source_sha256;
    if (hash && key.endsWith("::") && !a.data.files?.length && a.data.origin !== "import" && window.crypto?.subtle) {
      const identity = buildIdentity(a), source = fd.orig_source || "";
      let saved = sourceHashes.get(identity);
      if (!saved || saved.source !== source) {
        const digest = crypto.subtle.digest("SHA-256", new TextEncoder().encode(source)).then(bytes =>
          Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, "0")).join(""));
        sourceHashes.set(identity, saved = { source, digest });
      }
      if (await saved.digest === hash) return { text: source };
    }
    const main = a.data.files?.[0]?.path || (a.data.kernel || "source") + ".cu";
    let B;
    if (entry.after) {
      const files = entry[side || "after"];
      if (!files) return { why: "No earlier agent change is recorded in this session." };
      B = { files, main: files[""] ?? files[main] ?? "", mainPath: main };
    } else {
      B = failedSources.get(entry.version) || await SrcPair.loadSource(entry.version);
      if (B?.why) {
        failedSources.set(entry.version, B);
        if (failedSources.size > 300) failedSources.delete(failedSources.keys().next().value);
      }
    }
    return B && !B.why ? SrcPair.textForFile(B, key, main) || { why: "This file is not in that version." }
      : { why: B?.why || "This source could not be read." };
  }
  function controls(mode, style, count, index, left, right) {
    arrows(index);
    const word = mode === "runs" ? "run" : mode === "versions" ? "version" : "change";
    const after = mode !== "agent" && mode !== "human" && style === "step" && index === count ? "after " : "";
    $("diffPosition").textContent = mode === "human" ? "Your edits" : after + word + " " + (count ? Math.min(index + 1, count) : 0) + " of " + count;
    $("diffPosition").title = left && right ? left + " against " + right : "";
    // With nothing to step through, the status line says so, and "0 of 0" between two dead arrows would repeat it.
    $("diffPosition").parentElement.hidden = !count && mode !== "human";
    $("diffMode").value = mode === "human" ? "agent" : mode; $("diffCompare").value = style;
    $("diffCompare").disabled = mode === "human";
    $("diffAgentBase").value = KSettings.get("diff.agentBase");
    $("diffAgentBase").hidden = mode !== "agent" && mode !== "human";
    $("diffAgentBase").disabled = mode === "human" || style === "now";
    $("diffHuman").hidden = mode !== "agent" && mode !== "human";
    $("diffHuman").disabled = !window.PairLoop?.attached();
    $("diffHuman").setAttribute("aria-pressed", String(mode === "human"));
  }
  function arrows(index) {
    const focused = document.activeElement;
    $("diffPrev").disabled = rangeEnd < rangeStart || index <= rangeStart;
    $("diffNext").disabled = rangeEnd < rangeStart || index >= rangeEnd;
    if ([ $("diffPrev"), $("diffNext") ].includes(focused) && focused.disabled)
      pane.focus({ preventScroll: true });
  }
  function empty(message) {
    entries = []; rangeStart = 0; rangeEnd = -1; cursor = null;
    delete pane.dataset.entry;
    controls(historyMode(), KSettings.get("diff.compare"), 0, -1);
    unavailable(message);
  }
  function step(direction) {
    const i = entries.findIndex(e => e.id === (cursor || pane.dataset.entry));
    const next = i + direction;
    if (next < rangeStart || next > rangeEnd) return;
    cursor = next === rangeEnd ? null : entries[next].id;
    ++navigationEpoch;
    arrows(next);
    schedule("history");
  }
  function context() {
    const v = KSettings.get("diff.contextLines").trim().toLowerCase();
    if (v === "all") return { enabled: false, contextLineCount: 3 };
    const n = Number(v);
    return /^\d+$/.test(v) && Number.isSafeInteger(n)
      ? { enabled: true, contextLineCount: n, minimumLineCount: 1, revealLineCount: Math.max(1, n) } : null;
  }
  function options() {
    const ed = SrcView._editor(), MO = SrcView._monaco(), opt = {};
    // The Source IDE's display settings apply here too. Editing assistance remains the Source editor's.
    for (const id of ["fontSize", "fontFamily", "wordWrap", "wrappingIndent", "minimap",
      "renderWhitespace", "renderLineHighlight", "guides", "bracketPairColorization", "folding", "contextmenu",
      "stickyScroll", "occurrencesHighlight", "selectionHighlight"])
      opt[id] = ed.getOption(MO.editor.EditorOption[id]);
    return Object.assign(opt, { lineNumbers: "on", readOnly: true, originalEditable: false,
      renderSideBySide: KSettings.get("diff.sideBySide"), useInlineViewWhenSpaceIsLimited: false,
      hideUnchangedRegions: context(), ignoreTrimWhitespace: false, maxComputationTime: 5000,
      renderGutterMenu: false, renderOverviewRuler: false, scrollBeyondLastLine: false,
      // Monaco's inline view turns the original side's wrap off and side by side never turns it back on, so a diff
      // opened inline and then split wrapped only its modified side.
      wordWrapOverride2: "inherit",
      automaticLayout: true, padding: { top: 6 } });
  }
  function release(o) {
    if (!o) return;
    o.vm.dispose(); o.original.dispose(); o.modified.dispose();
  }
  async function waitForDiff(vm) {
    let timer;
    try {
      await Promise.race([vm.waitForDiff(), new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("Diff timed out. Change the source or comparison to try again.")), 6000);
      })]);
    } finally { clearTimeout(timer); }
  }
  // Monaco's line changes use 0 as the end of an empty range; its start then names the preceding line.
  function currentLine(line, changes) {
    let delta = 0;
    for (const c of changes || []) {
      if (!c.originalEndLineNumber) {
        if (line > c.originalStartLineNumber)
          delta += c.modifiedEndLineNumber - c.modifiedStartLineNumber + 1;
      } else if (line < c.originalStartLineNumber) break;
      else if (line <= c.originalEndLineNumber) {
        return c.modifiedEndLineNumber
          ? c.modifiedStartLineNumber + Math.min(line - c.originalStartLineNumber,
              c.modifiedEndLineNumber - c.modifiedStartLineNumber)
          : c.modifiedStartLineNumber + 1;
      } else {
        delta += (c.modifiedEndLineNumber ? c.modifiedEndLineNumber - c.modifiedStartLineNumber + 1 : 0) -
          (c.originalEndLineNumber - c.originalStartLineNumber + 1);
      }
    }
    return line + delta;
  }
  async function jump(line, original) {
    cancelJump();
    if (!shown || shown.key !== SrcView.currentKey()) return;
    const snapshot = shown, src = SrcView._editor(), m = src.getModel(), text = SrcView.getText(), request = JUMPS.now();
    const past = snapshot.compared !== text;
    let mapping = null;
    if (past) {
      // Typing does not change a displayed historical pair. Map only the side the person clicks, on demand.
      const side = original ? "original" : "modified";
      mappingQueue = mappingQueue.then(async () => {
        if (!request.live() || shown !== snapshot) return null;
        if (snapshot.mappingText !== text) { snapshot.mappingText = text; snapshot.maps = {}; }
        if (snapshot.maps[side]) return snapshot.maps[side];
        const MO = SrcView._monaco(), lang = m.getLanguageId();
        if (!mapper) mapper = MO.editor.createDiffEditor(document.createElement("div"), {
          automaticLayout: false, maxComputationTime: 5000, ignoreTrimWhitespace: false,
          stickyScroll: { enabled: false } });
        const models = { original: MO.editor.createModel(original ? snapshot.baseline : snapshot.compared, lang),
          modified: MO.editor.createModel(text, lang) };
        models.vm = mapper.createViewModel(models);
        try {
          await waitForDiff(models.vm);
          if (!request.live() || shown !== snapshot) return null;
          mapper.setModel(models.vm);
          if (mapper.getDiffComputationResult()?.quitEarly) throw new Error("Line mapping exceeded 5 seconds.");
          return snapshot.maps[side] = mapper.getLineChanges() || [];
        } finally { mapper.setModel(null); release(models); }
      });
      try { mapping = await mappingQueue; }
      catch (e) {
        mappingQueue = Promise.resolve();
        if (request.live()) status.textContent = "Source navigation unavailable: " + (e.message || e);
        return;
      }
      if (!request.live() || shown !== snapshot || SrcView.getText() !== text) return;
    }
    const rightLine = original && !past ? currentLine(line, diff.getLineChanges()) : line;
    if (DiffHistory.deleted(rightLine, mapping)) {
      status.textContent = "This line no longer exists in Source.";
      return;
    }
    const n = Math.max(1, Math.min(m.getLineCount(), currentLine(rightLine, mapping)));
    const layout = Panes.layout();
    AppLive.revealPane("orig", !!(layout.focused && layout.focused !== "orig"));
    const reveal = () => {
      if (!request.live()) return;
      if (src.getModel() !== m || SrcView.getText() !== text) { cancelJump(); return; }
      const ed = (window.SrcPair && SrcPair.visibleA()) || src;
      if (ed.getModel() !== m) return;
      cancelJump();
      ed.revealLineInCenter(n);
      ed.setSelection(new (SrcView._monaco().Range)(n, 1, n, m.getLineMaxColumn(n)));
      ed.focus();
    };
    const linked = window.SrcPair && SrcPair.visibleA();
    if (linked && linked.getModel() !== m) {
      // The comparison can still show the previous file while its new baseline loads. Wait for its model,
      // and let the switching owner's synchronous visibility changes finish before revealing the held line.
      jumpWait = linked.onDidChangeModel(() => queueMicrotask(reveal));
    } else reveal();
  }
  function click(e, original) {
    if (e.event && !e.event.leftButton) return;
    // Hidden-region controls expand context rather than navigating the source.
    if (e.target.element && e.target.element.closest(".diff-hidden-lines-widget, .diff-hidden-lines")) return;
    const d = e.target.detail;
    const MO = SrcView._monaco();
    const zone = e.target.type === MO.editor.MouseTargetType.CONTENT_VIEW_ZONE ||
      e.target.type === MO.editor.MouseTargetType.GUTTER_VIEW_ZONE;
    // Inline removed text occupies a view zone in the modified editor. Its following model position is the
    // insertion point of the deletion, including when the preceding line's number differs in the old file.
    const pos = !original && zone && d ? (d.positionAfter || d.positionBefore) : e.target.position;
    if (pos) jump(pos.lineNumber, original);
  }
  function navigation(ed, original) {
    let down = null;
    ed.onMouseDown(e => {
      const b = e.event;
      down = b && b.leftButton && !b.ctrlKey && !b.metaKey && !b.altKey && !b.shiftKey && b.detail === 1 ? e : null;
    });
    ed.onMouseUp(e => {
      const start = down; down = null;
      if (!start) return;
      if (Math.abs(e.event.posx - start.event.posx) > 4 || Math.abs(e.event.posy - start.event.posy) > 4) return;
      const types = SrcView._monaco().editor.MouseTargetType;
      const lineTarget = [types.GUTTER_LINE_NUMBERS, types.CONTENT_VIEW_ZONE, types.GUTTER_VIEW_ZONE].includes(start.target.type);
      if (!lineTarget && !ed.getSelection()?.isEmpty()) return;
      click(start, original);
    });
    // Monaco's phone handler does not emit onMouseDown for touch. Track taps at its DOM boundary too.
    let touch = null;
    const node = host;
    node.addEventListener("pointerdown", e => {
      if (e.pointerType === "touch") touch = ed.getDomNode()?.contains(e.target) && e.target.closest(".lines-content") &&
        !e.target.closest(".diff-hidden-lines-widget, .diff-hidden-lines") && e.isPrimary && !e.ctrlKey && !e.metaKey && !e.altKey && !e.shiftKey
        ? { id: e.pointerId, x: e.clientX, y: e.clientY, at: e.timeStamp, target: e.target } : null;
    }, true);
    node.addEventListener("pointermove", e => {
      if (touch && (Math.abs(e.clientX - touch.x) > 4 || Math.abs(e.clientY - touch.y) > 4)) touch = null;
    }, true);
    node.addEventListener("pointercancel", () => { touch = null; }, true);
    node.addEventListener("pointerup", e => {
      const start = touch; touch = null;
      if (!start || start.id !== e.pointerId || !start.target || e.timeStamp - start.at > 500 ||
          Math.abs(e.clientX - start.x) > 4 || Math.abs(e.clientY - start.y) > 4) return;
      // Keep the real DOM target. Monaco's coordinate-only query can confuse an overlay control with
      // the following line's view zone. Its mouse path resolves widgets, deleted zones and lines alike.
      queueMicrotask(() => {
        if (!start.target.isConnected) return;
        const event = { bubbles: true, cancelable: true, view: window, clientX: start.x, clientY: start.y,
          button: 0, detail: 1 };
        start.target.dispatchEvent(new MouseEvent("mousedown", { ...event, buttons: 1 }));
        start.target.dispatchEvent(new MouseEvent("mouseup", { ...event, buttons: 0 }));
      });
    }, true);
  }
  function boot() {
    if (diff) return;
    diff = SrcView._monaco().editor.createDiffEditor(host, Object.assign(options(), { model: null,
      theme: KSettings.monaco.themeName() }));
    KSettings.monaco.register(diff, { role: "source", pane: "orig" });
    navigation(diff.getOriginalEditor(), true);
    navigation(diff.getModifiedEditor(), false);
    tabStops();
    realignWhenLinesOpen();
  }
  // Monaco aligns wrapped lines when it draws a comparison, not when hidden lines open later, which leaves the old
  // side's line numbers beside the wrong lines. It has no call to align again, but a change of wrap does it.
  function realignWhenLinesOpen() {
    const modified = diff.getModifiedEditor();
    let queued = false;
    modified.onDidChangeHiddenAreas(() => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        const top = modified.getScrollTop();
        diff.updateOptions({ wordWrapOverride2: "off" });
        diff.updateOptions({ wordWrapOverride2: "inherit" });
        modified.setScrollTop(top);
      });
    });
  }
  // The inline view hides the original editor in a 0 px box: Tab skips it there, so the focus never vanishes.
  function tabStops() {
    diff.getOriginalEditor().updateOptions({ tabIndex: KSettings.get("diff.sideBySide") ? 0 : -1 });
  }
  function unavailable(message) {
    // Monaco sets its editors visible inline, so the hidden host alone left the last comparison drawn under the message.
    if (diff) diff.setModel(null);
    host.style.visibility = "hidden"; shown = null; pane.classList.add("diff-none"); pane.classList.remove("diff-same");
    status.textContent = message; status.style.visibility = "visible";
    host.style.opacity = ""; host.style.pointerEvents = "";
    pane.removeAttribute("aria-busy");
  }
  function ready() {
    host.style.visibility = "visible"; status.style.visibility = "visible"; pane.classList.remove("diff-none");
    host.style.opacity = ""; host.style.pointerEvents = "";
    pane.removeAttribute("aria-busy");
    const same = !(diff.getLineChanges() || []).length;
    // "No changes." leads, over the whole file it compares, rather than under it at the pane's bottom edge
    pane.classList.toggle("diff-same", same);
    status.textContent = same ? "No changes." : "Click a line to jump to Source.";
  }
  async function refresh(ticket) {
    if (!window.SrcView || !SrcView.isReady() || !window.AppLive || pane.style.display === "none") {
      host.style.opacity = ""; host.style.pointerEvents = "";
    pane.removeAttribute("aria-busy"); status.textContent = ""; return;
    }
    const a = AppLive.artifact(), key = SrcView.currentKey();
    const fd = typeof activeFileDef === "function" && activeFileDef();
    if (document.activeElement !== $("diffContext")) $("diffContext").value = KSettings.get("diff.contextLines");
    $("diffSide").checked = KSettings.get("diff.sideBySide");
    if (!a || !fd || !key) {
      empty(window.KSubject?.none?.() ? "Open or create a kernel to compare its versions." : "Select a source file.");
      return;
    }
    const mode = historyMode(), style = mode === "human" ? "step" : KSettings.get("diff.compare"), ctx = context();
    const snapshotMode = mode === "agent" || mode === "human";
    const scope = [a.file, key, mode, style].join("|");
    if (target !== scope) {
      target = scope; cursor = null;
      if (!shown || shown.sourceModel !== SrcView._editor().getModel() || shown.mode !== mode || shown.style !== style)
        ++navigationEpoch;
    }
    $("diffMode").value = mode === "human" ? "agent" : mode; $("diffCompare").value = style; $("diffCompare").disabled = mode === "human";
    $("diffAgentBase").value = KSettings.get("diff.agentBase");
    $("diffAgentBase").hidden = mode !== "agent" && mode !== "human";
    $("diffAgentBase").disabled = mode === "human" || style === "now";
    $("diffHuman").hidden = mode !== "agent" && mode !== "human";
    $("diffHuman").disabled = !window.PairLoop?.attached();
    $("diffHuman").setAttribute("aria-pressed", String(mode === "human"));
    if (!ctx) {
      empty("Context needs a whole number or all.");
      return;
    }
    boot();
    const text = SrcView.getText(), lang = SrcView._editor().getModel().getLanguageId();
    // A superseded history read must not block a new mode or source file.
    const cancelled = new Promise(resolve => ticket.signal.addEventListener("abort", resolve, { once: true }));
    let items = await Promise.race([history(a, key), cancelled]);
    if (!ticket.live()) return;
    items = DiffHistory.forFile(a, key.slice(key.indexOf("::") + 2), items);
    const reads = new Map();
    const read = async (entry, side) => {
      const id = entry.id + ":" + (side || "");
      const pending = reads.get(id) || textOf(entry, a, fd, key, side);
      reads.set(id, pending);
      return Promise.race([pending, cancelled]);
    };
    if (items.some(e => e.watched)) {
      // Only neighbours of folder snapshots need source reads for grouping. Bound their parallel I/O: each refresh
      // reads at most 4 at once. A superseded refresh stops starting reads, but those it started keep running in
      // SrcPair's cache, never aborted, so the next refresh and the Source pane's pair join them rather than
      // read again (aborting them cost a pair its read, and typing re-sent every read and showed no diff).
      const neighbours = items.filter((item, i) => item.watched || items[i - 1]?.watched || items[i + 1]?.watched);
      const pending = neighbours.values();
      await Promise.all(Array.from({ length: Math.min(4, neighbours.length) }, async () => {
        while (ticket.live()) {
          const next = pending.next();
          if (next.done) return;
          await read(next.value);
        }
      }));
      if (!ticket.live()) return;
      const grouped = [];
      for (const item of items) {
        const last = grouped.at(-1);
        if (last && (item.watched || last.watched)) {
          const [previous, result] = await Promise.all([read(last), read(item)]);
          if (!ticket.live()) return;
          if (!result.why && !previous.why && result.text === previous.text) {
            grouped[grouped.length - 1] = item;
            continue;
          }
        }
        grouped.push(item);
      }
      items = grouped;
    }
    if (!items.length) { empty(mode === "human" ? "No agent folder is attached." : mode === "agent"
      ? "No agent changes to this file in this session." : "No run sources recorded."); return; }
    const count = items.length, last = items[items.length - 1];
    const latest = await read(last);
    if (!ticket.live()) return;
    if (latest.why) { empty(latest.why); return; }
    // Runs default to the preceding run when Source still equals the latest run, otherwise to latest versus Source.
    if (!snapshotMode && style === "step" && latest.text !== text)
      items = [...items, { id: "now", now: true, label: "Source now" }];
    entries = items;
    rangeStart = snapshotMode || style === "now" || items.length === 1 ? 0 : 1;
    rangeEnd = items.length - 1;
    if (mode === "runs" && style === "now" && latest.text === text && items.length > 1) rangeEnd--;
    let index = cursor == null ? rangeEnd : items.findIndex(e => e.id === cursor);
    if (index < rangeStart || index > rangeEnd) { cursor = null; index = rangeEnd; }
    const chosen = items[index];
    if (cursor != null) cursor = chosen.id;
    const left = style === "now" ? chosen : mode === "agent" || mode === "human" ? chosen : items[Math.max(0, index - 1)];
    const right = style === "now" ? { now: true, label: "Source now" } : chosen;
    const baselineResult = await read(left, chosen.human ? "before" : mode === "agent" && style === "step"
      ? KSettings.get("diff.agentBase") === "agent" ? "previous" : "before" : null);
    if (!ticket.live()) return;
    const rightResult = right.now ? { text } : right === last ? latest : await read(right);
    if (!ticket.live()) return;
    const paintControls = () => {
      pane.dataset.entry = chosen.id;
      controls(mode, style, count, index, chosen.human ? "Source read by the agent" : mode === "agent" && style === "step"
        ? KSettings.get("diff.agentBase") === "agent" ? "Previous agent change" : "Replaced source" : left.label, right.label);
    };
    if (baselineResult.why || rightResult.why) { paintControls(); unavailable(baselineResult.why || rightResult.why); return; }
    const baseline = baselineResult.text, compared = rightResult.text;
    const sig = JSON.stringify([key, baseline, compared, lang, ctx, options()]);
    if (shown && shown.signature === sig && shown.navigationEpoch === navigationEpoch) {
      shown.entry = chosen.id; paintControls(); ready(); return;
    }
    const MO = SrcView._monaco();
    const next = { original: MO.editor.createModel(baseline, lang), modified: MO.editor.createModel(compared, lang) };
    // An explicit context choice replaces local expansions, while other refreshes retain them. The new model must
    // compute under the new context: Monaco keeps the alignment zones of lines that a later, narrower context hides,
    // which leaves one side far taller than the other and its line numbers beside the wrong lines.
    const contextChanged = shown && JSON.stringify(shown.context) !== JSON.stringify(ctx);
    const scrolled = contextChanged && diff.saveViewState(), inputsBefore = viewInputs;
    if (contextChanged) diff.updateOptions(options());
    next.vm = diff.createViewModel(next);
    try { await waitForDiff(next.vm); }
    catch (e) { release(next); throw e; }
    if (!ticket.live()) { release(next); return; }
    const old = owned;
    // Monaco's complete state includes both editors and the locally expanded unchanged regions.
    const sourceModel = SrcView._editor().getModel();
    // The first build renames a document but retains its source model.
    const view = shown && shown.navigationEpoch === navigationEpoch &&
      (shown.key === key || shown.sourceModel === sourceModel)
      ? (viewInputs === inputsBefore && scrolled) || diff.saveViewState() : null;
    if (view && contextChanged) delete view.modelState;
    const previousChanges = diff.getLineChanges() || [];
    diff.updateOptions(options());
    tabStops();
    paintControls();
    diff.setModel(next.vm);
    if (contextChanged) diff.collapseAllUnchangedRegions();
    const regions = diff.saveViewState()?.modelState?.collapsedRegions || [];
    owned = next;
    if (diff.getDiffComputationResult()?.quitEarly) {
      unavailable("Diff exceeded 5 seconds. Try a smaller comparison.");
      release(old); return;
    }
    if (view) {
      if (old.original.getValue() === baseline && !contextChanged) {
        // Saved hidden ranges name the previous current text. Use the shared baseline to carry their
        // boundaries through insertions and deletions before restoring locally expanded context.
        const backward = previousChanges.map(c => ({
          originalStartLineNumber: c.modifiedStartLineNumber, originalEndLineNumber: c.modifiedEndLineNumber,
          modifiedStartLineNumber: c.originalStartLineNumber, modifiedEndLineNumber: c.originalEndLineNumber }));
        const forward = diff.getLineChanges();
        const remap = line => currentLine(currentLine(line, backward), forward);
        const mappedRegions = (shown.regions || []).map(r => ({range: r.range.map(remap)}));
        // Monaco restores a range into the first intersecting region. Splits and merges therefore need
        // fresh default regions; only an unchanged set of boundaries can keep local expansions safely.
        if (JSON.stringify(mappedRegions) !== JSON.stringify(regions)) delete view.modelState;
        for (const region of view.modelState?.collapsedRegions || [])
          region.range = region.range.map(remap);
      } else delete view.modelState;
      diff.restoreViewState(view);
      // Restoring hidden regions changes line positions, so apply scroll offsets after that layout too.
      diff.getOriginalEditor().restoreViewState(view.original);
      diff.getModifiedEditor().restoreViewState(view.modified);
    } else {
      const first = diff.getLineChanges()?.[0];
      if (first) diff.getModifiedEditor().revealLineInCenter(
        first.modifiedStartLineNumber + (first.modifiedEndLineNumber ? 0 : 1), MO.editor.ScrollType.Immediate);
    }
    diff.getOriginalEditor().render(true);
    diff.getModifiedEditor().render(true);
    shown = { key, mode, style, baseline, compared, signature: sig, sourceModel, context: ctx, regions, navigationEpoch, entry: chosen.id };
    ready();
    release(old);
  }
  function schedule(kind) {
    if (!window.PairLoop?.attached()) pendingHuman = false;
    localRequest = kind !== "history" && (!requested || localRequest);
    // Finish at most one computation, drop its result if superseded, then read the latest inputs.
    REFRESHES.cancel();
    const a = window.AppLive?.artifact();
    if (a?.data && !buildTimes.has(buildIdentity(a))) buildTimes.set(buildIdentity(a), Date.now());
    requested = true;
    if (pane.style.display === "none") {
      host.style.visibility = "hidden"; status.style.visibility = "hidden";
    } else {
      if (shown) host.style.visibility = "visible";
      pane.setAttribute("aria-busy", "true");
      if (!localRequest) {
        host.style.opacity = ".35"; host.style.pointerEvents = "none";
        KElapsed.show(status, "Updating diff…", true, performance.now());
        status.style.visibility = "visible";
      }
    }
    if (queued || running) return;
    queued = true;
    setTimeout(async () => {
      queued = false; running = true;
      try {
        while (requested) {
          requested = false;
          const ticket = REFRESHES.now();
          localRequest = false;
          try { await refresh(ticket); }
          catch (e) { if (ticket.live()) empty("Diff unavailable: " + (e.message || e)); }
        }
      } finally { running = false; }
    }, 0);
  }
  $("diffPrev").onclick = () => step(-1);
  $("diffNext").onclick = () => step(1);
  pane.addEventListener("keydown", e => {
    if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault(); e.stopPropagation(); step(e.key === "ArrowLeft" ? -1 : 1);
  }, true);
  for (const [id, setting] of [["diffMode", "diff.mode"], ["diffCompare", "diff.compare"], ["diffAgentBase", "diff.agentBase"]])
    $(id).onchange = e => {
      if (setting === "diff.mode") pendingHuman = false;
      if (!KSettings.set(setting, e.target.value)) schedule("history");
    };
  $("diffHuman").onclick = () => {
    if (!pendingHuman) showHumanEdits();
    else { pendingHuman = false; target = null; cursor = null; schedule("history"); }
  };
  $("diffContext").onchange = e => {
    const why = KSettings.spec("diff.contextLines").validate(e.target.value);
    e.target.setCustomValidity(why ? "Context needs " + why + "." : "");
    if (why) e.target.reportValidity();
    else KSettings.set("diff.contextLines", e.target.value);
  };
  $("diffContext").oninput = e => e.target.setCustomValidity("");
  // A refused value keeps the focus once, with its reason (reportValidity above). When the focus leaves it anyway,
  // the box shows the value in use again (rule 5). The check waits a tick, because the reason's own refocus is a blur.
  $("diffContext").onblur = e => setTimeout(() => {
    const f = e.target;
    if (document.activeElement === f || !f.validationMessage) return;
    f.setCustomValidity("");
    f.value = KSettings.get("diff.contextLines");
  });
  $("diffSide").onchange = e => KSettings.set("diff.sideBySide", e.target.checked);
  KSettings.on("diff.mode", () => { pendingHuman = false; schedule("history"); });
  ["diff.compare", "diff.agentBase"].forEach(id => KSettings.on(id, () => schedule("history")));
  ["diff.contextLines", "diff.sideBySide"].forEach(id => KSettings.on(id, () => schedule("local")));
  ["kscope:subject", "kscope:vnames", "kscope:pair", "kscope:agent-source", "kscope:watched-source"]
    .forEach(id => document.addEventListener(id, () => schedule("history")));
  document.addEventListener("kscope:compile-state", () => schedule("local"));
  document.addEventListener("kscope:human-edits", () => {
    if (pendingHuman) schedule("local");
  });
  ["kscope:result", "kscope:loop", "kscope:working"].forEach(id => document.addEventListener(id, () => {
    runEpoch++; schedule("history");
  }));
  SrcView.onReady(() => {
    const ed = SrcView._editor();
    ed.onDidChangeModel(() => { cancelJump(); schedule("history"); });
    ed.onDidChangeModelContent(() => { cancelJump(); schedule("local"); });
    ed.onDidChangeConfiguration(() => schedule("local"));
    Panes.onFirstReveal(pane, () => schedule("history"));
    // Width changes only relayout the editor. Reopening refreshes the comparison.
    let display = pane.style.display;
    new MutationObserver(() => {
      if (display === pane.style.display) return;
      display = pane.style.display;
      schedule(display === "none" ? "local" : "history");
    }).observe(pane, { attributes: true, attributeFilter: ["style"] });
  });
  function showHumanEdits() {
      const key = SrcView.currentKey(), path = key?.slice(key.indexOf("::") + 2);
      const baseline = path != null ? window.PairLoop?.humanBase(path) : null;
      const first = window.PairLoop?.humanEdits()?.files[0];
      if (first && (baseline == null || baseline === SrcView.getText()) && typeof setActiveFile === "function")
        setActiveFile(window.FileWatch?.tabOfName(first) || first);
      pendingHuman = !!window.PairLoop?.attached();
      target = null; cursor = null;
      AppLive.revealPane("diff"); schedule("history");
  }
  window.DiffPane = { refresh: () => schedule("history"), editor: () => diff, showHumanEdits };
})();
