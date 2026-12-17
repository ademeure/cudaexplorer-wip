"use strict";
// The SASS editor's checks on a draft: the dry run and its VSASS ghosts, lint
// markers, and the control-word check (sasseditor.js assembles the parts).
globalThis.SassEditorParts = globalThis.SassEditorParts || {};
SassEditorParts.checks = function (S, T) {
  const { DRY_DEBOUNCE_MS, GHOST_CLS, capsFresh, checkDecorations, checkListRows,
    changedPinLines, checkSummaryLine, ctrlSummary, dryCapable, dryRunAccepts, dryRunSuccess, dryUnsupportedRefusal,
    formatDryRun, ghostDecorations, ghostMapping, gutterNumbers, hasVsassSyntax, lintMarkers, lintRowsToSend,
    lintSummaryLine, lintableRow, looksApplied, mayNameRegister, occupancyTitle, originalRows, presetHint,
    refusalWords,
    renamedCount, renamedListRows, renamedNote, renamedSummaryLine, rowLineNumbers }
    = typeof SassDraft === "object" ? SassDraft : require("./sassdraft.js");
  const { $, CAPS_DROPPED, autoApplyAfterLint, checkCapable, clearDryNote, clearRenamed, edEditor, editable,
    esc, gutterTexts, lintCapable, offerForce, paintControls, paintStatus, paneOpen, refreshCaps, refusalGutter,
    schedState, setStatus, unexpectedApply } = T;
  // The latest lint, check and dry run win: a newer one, or a cancel, aborts the request in flight (Panes.latest).
  const lintAsk = Panes.latest(), checkAsk = Panes.latest(), dryAsk = Panes.latest();

  function clearGhosts() {
    if (S.ghostCol && S.ghostOn) S.ghostCol.clear();
    S.ghostOn = false;
    S.lastGhostMapping = S.lastGhostSpans = null;
  }
  // `spans`: the dry run's vsass.named_spans (ghostDecorations), or none after an Apply.
  function paintGhosts(mapping, spans) {
    const ed = edEditor();
    if (!ed || !S.current) return;
    S.lastGhostMapping = mapping;
    S.lastGhostSpans = spans || null;
    const model = S.current.draft;
    const decos = ghostDecorations(model.getLinesContent(), mapping,
      (line, col) => new S.MO.Range(line, col, line, col), GHOST_CLS, spans);
    if (!S.ghostCol) S.ghostCol = ed.createDecorationsCollection([]);
    S.ghostCol.set(decos);
    S.ghostOn = decos.length > 0;
  }
  function paintRenamed(out, opts) {
    clearRenamed();
    if (!renamedCount(out)) return;
    S.renameNote = renamedNote(out, opts);
    S.renameTitle = "vsass rename: the allocator rewrote these rows, not the " +
      "draft. Line numbers are in the expanded text.";
    paintStatus();
    const box = $("smeRenamed");
    if (!box) return;
    box.innerHTML =
      `<details class="sme-renamed"><summary>` +
      `${esc(renamedSummaryLine(out, opts))} — review them</summary>` +
      `<div class="sme-renamed-list">` +
      renamedListRows(out).map(r =>
        `<div class="sme-renamed-row" title="${esc(r.text)}">` +
        `<span class="n">${esc(r.line == null ? "row ?" : "line " + r.line)}</span> ` +
        `<span class="old">${esc(r.old)}</span> → ` +
        `<span class="new">${esc(r.new)}</span></div>`).join("") +
      `</div></details>`;
  }
  function cancelDryRun() {
    if (S.dryTimer) clearTimeout(S.dryTimer);
    S.dryTimer = null;
    dryAsk.cancel();                // drops and aborts anything already in flight
  }
  // The Set of 1-based rows that the dry run says hold a named register (vsass.named_spans), while the draft is still
  // the text it read (else null). They stay out of the per-row lint, as other vsass rows do.
  function namedRows(rec) {
    return S.namedText != null && rec.draft.getValue() === S.namedText ? S.namedRows : null;
  }
  // The Set of 1-based lines that a dry run's `named_spans` ([line, start, end] each) name a register on, or null when
  // they name none.
  function spanRows(spans) {
    const rows = new Set();
    for (const s of Array.isArray(spans) ? spans : []) if (Array.isArray(s) && Number.isInteger(s[0])) rows.add(s[0]);
    return rows.size ? rows : null;
  }
  function scheduleDryRun(rec) {
    cancelDryRun();
    clearGhosts();                // any edit makes the painted mapping a lie
    S.namedText = S.namedRows = null;   // ...and the dry run's verdict on names
    if (S.dryNote) clearDryNote();
    if (S.renameNote) clearRenamed();   // ...and the rewritten-row line numbers
    if (!rec || rec !== S.current || S.dryOff || S.busy || !editable()) return;
    if (!paneOpen()) return;      // a closed pane previews nothing
    if (!dryCapable(S.PATCHES)) return;
    const text = rec.draft.getValue();
    if (!hasVsassSyntax(text) && !mayNameRegister(text)) return;
    S.dryTimer = setTimeout(() => { S.dryTimer = null; runDryRun(rec); },
                          DRY_DEBOUNCE_MS);
  }
  async function runDryRun(rec) {
    if (!rec || rec !== S.current || S.dryOff || S.busy || !editable()) return;
    if (!paneOpen()) return;      // the pane closed during the debounce
    if (!dryCapable(S.PATCHES)) return;
    // An edit cancels this run (scheduleDryRun), so the text stays this one. A draft sent only because a word may
    // name a register (nameOnly) changes nothing unless Python reads a named register in it.
    const text = rec.draft.getValue();
    const nameOnly = !hasVsassSyntax(text);
    if (nameOnly && !mayNameRegister(text)) return;
    if (!capsFresh(S.capsAt, Date.now())) {
      // Stale caps: re-read with the plain GET (a probe POST on such a serve is an apply), then re-check. For a word
      // that may be no name, the read is for this dry run alone, so the page's caps and controls stay as main keeps
      // them for such a draft.
      const ask = dryAsk.now();
      let caps;
      if (nameOnly) caps = await Panes.fetchPatches(S.NAME);
      // a read that a reload dropped: the reload's own read and the record it loads take over (refreshCaps)
      else if (await refreshCaps() === CAPS_DROPPED) return;
      else caps = S.PATCHES;
      if (!ask.live() || rec !== S.current || S.dryOff || S.busy ||
          !editable() || !paneOpen()) return;
      if (!dryCapable(caps) || (!nameOnly && !capsFresh(S.capsAt, Date.now()))) return;
    }
    const sent = { gen: dryAsk.begin(), name: S.NAME, fn: rec.fn, epoch: S.epoch, key: rec.key, text };
    const t = await Panes.httpPost("api/sass_textedit", {
      name: sent.name, function: sent.fn, text,
      base_sha256: rec.baseSha, vsass: { dry_run: true },
    }, { signal: sent.gen.signal });
    const status = t.status, out = t.json;
    const now = {
      gen: dryAsk.now(), name: S.NAME, fn: S.current ? S.current.fn : null, epoch: S.epoch,
      key: S.current ? S.current.key : null,
      text: S.current ? S.current.draft.getValue() : null,
    };
    if (!dryRunAccepts(sent, now)) return;
    if (dryRunSuccess(out)) {
      const vs = out.vsass || {};
      const rows = vs.syntax === true ? spanRows(vs.named_spans) : null;
      if (nameOnly && !rows) return;     // Python read no named register: as before names
      if (rows) { S.namedText = text; S.namedRows = rows; }
      paintGhosts(ghostMapping(vs), rows ? vs.named_spans : []);
      S.dryNote = " · " + formatDryRun(vs);
      S.dryKind = "";
      const occNote = occupancyTitle(vs.occupancy);
      S.dryTitle = "vsass dry-run: nothing was written. Apply re-runs it for real." +
        (occNote ? "\n" + occNote : "");
      paintStatus();
      // A `.pressure rename` draft previews its rewrites before any apply.
      paintRenamed(out, { applied: false });
      // A named row's lint mark goes, and an auto-apply it held asks again.
      if (S.namedText === text) lintReady(rec);
      return;
    }
    if (out && out.ok === true && looksApplied(out)) {
      unexpectedApply(out, rec, text);
      return;
    }
    // Such a draft shows only the vsass step's refusal of a text that Python reads a named register in; any other reply
    // changes nothing.
    if (nameOnly && !(out && out.ok === false && out.stage === "vsass" && spanRows(out.named_spans))) return;
    if (out && out.ok === true) {          // ok, but neither a preview nor a
      clearGhosts();                       // write: unknown dialect, stay quiet
      clearDryNote();
      return;
    }
    if (dryUnsupportedRefusal(out, status)) {
      S.dryOff = true;
      clearGhosts();
      clearDryNote();
      return;
    }
    if (!out) { clearGhosts(); clearDryNote(); return; }
    clearGhosts();
    const line = out.vsass_line != null ? ` (line ${out.vsass_line})` : "";
    S.dryNote = ` · vsass: ${out.error || "dry-run refused"}${line}`;
    S.dryKind = "bad";
    S.dryTitle = `dry-run refusal, stage ${out.stage || "?"} — nothing was written`;
    paintStatus();
  }
  // The live per-row check (POST /api/sass_lint): only changed rows are sent, cached
  // by row text. It writes nothing; green is necessary, never sufficient.
  const LINT_MAX_ROWS = 512;            // the endpoint's cap per request
  const LINT_CACHE_MAX = 6000;
  const lintCache = new Map();          // row text -> the serve's result
  function lintStatus(rec) {
    const lines = rec.draft.getLinesContent();
    const orig = originalRows(rec), named = namedRows(rec);
    let errors = 0, checked = 0, unchecked = 0;
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      if (!lintableRow(ln) || (named && named.has(i + 1))) continue;
      const r = lintCache.get(ln) || (orig.has(ln) ? { ok: true, origin: true } : null);
      if (!r) unchecked++;
      else { checked++; if (r.ok === false) errors++; }
    }
    return { errors, checked, unchecked };
  }
  function cancelLint() {
    if (S.lintTimer) clearTimeout(S.lintTimer);
    S.lintTimer = null;
    lintAsk.cancel();
    S.lintBusy = false;
  }
  function clearLintPaint(rec) {
    if (S.lintCol) S.lintCol.clear();
    if (S.MO && rec) S.MO.editor.setModelMarkers(rec.draft, "sasslint", []);
    S.lintNote = S.lintTitle = S.lintKind = "";
    paintStatus();
  }
  function scheduleLint(rec) {
    cancelLint();
    if (!rec || rec !== S.current) return;
    if (!S.lintOn || !lintCapable() || !editable() || !paneOpen()) { clearLintPaint(rec); return; }
    S.lintTimer = setTimeout(() => { S.lintTimer = null; runLint(rec); },
                           Math.max(300, S.lintSecs * 1000));
  }
  async function runLint(rec) {
    if (!rec || rec !== S.current || !S.lintOn || !lintCapable() || !editable() || !paneOpen()) return;
    const lines = rec.draft.getLinesContent();
    const want = lintRowsToSend(lines, lintCache, originalRows(rec), namedRows(rec)).slice(0, LINT_MAX_ROWS);
    if (!want.length) { lintReady(rec); return; }
    const ask = lintAsk.begin(), name = S.NAME, atEpoch = S.epoch;
    S.lintBusy = true;
    paintLint(rec);
    // lock_wait 0: a check queued behind an Apply is a 409; the next idle pause asks again.
    const t = await Panes.httpPost("api/sass_lint", {
      name, function: rec.fn, lines: want, base_sha256: rec.baseSha, lock_wait: 0 }, { signal: ask.signal });
    if (!ask.live() || rec !== S.current || name !== S.NAME || atEpoch !== S.epoch) return;
    S.lintBusy = false;
    const out = t.json;
    if (t.status === 409) {
      S.lintTimer = setTimeout(() => { S.lintTimer = null; runLint(rec); }, 1000);
      paintLint(rec);
      return;
    }
    if (!out || out.ok !== true || !Array.isArray(out.results)) {
      S.lintUnavailable = (out && out.error) || `HTTP ${t.status || "?"}`;
      lintReady(rec, true);
      return;
    }
    S.lintUnavailable = "";
    if (lintCache.size + out.results.length > LINT_CACHE_MAX) {
      // The current draft's own rows must stay, or a draft bigger than the cache never finishes.
      const keep = new Set(rec.draft.getLinesContent());
      for (const k of lintCache.keys()) if (!keep.has(k)) lintCache.delete(k);
    }
    const sent = new Map(want.map(w => [w.n, w.text]));
    for (const r of out.results) {
      const text = r && sent.get(r.n);
      if (text != null) lintCache.set(text, r);
    }
    lintReady(rec, out.results.some(r => r?.ok === false));
    if (want.length === LINT_MAX_ROWS &&
        lintRowsToSend(rec.draft.getLinesContent(), lintCache, originalRows(rec), namedRows(rec)).length)
      S.lintTimer = setTimeout(() => { S.lintTimer = null; runLint(rec); }, 50);
  }
  // Only a completed check can release or renew an auto-apply hold. Diff just repaints the markers.
  function lintReady(rec, newWarning) {
    paintLint(rec, newWarning);
    if (S.lintOn && lintCapable() && !S.lintBusy && !S.lintTimer) autoApplyAfterLint(rec);
  }
  function paintLint(rec, newWarning = false) {
    if (!S.MO || !rec || rec !== S.current) return;
    // A diff flip repaints through here too.
    if (!S.lintOn || !lintCapable()) { clearLintPaint(rec); return; }
    const lines = rec.draft.getLinesContent();
    const markers = lintMarkers(lines, lintCache, S.MO.MarkerSeverity.Error, namedRows(rec));
    S.MO.editor.setModelMarkers(rec.draft, "sasslint", markers);
    const ed = edEditor();
    if (ed) {
      if (!S.lintCol) S.lintCol = ed.createDecorationsCollection([]);
      S.lintCol.set(markers.map(m => ({
        range: new S.MO.Range(m.startLineNumber, 1, m.startLineNumber, 1),
        options: { isWholeLine: true, description: "sme-lint",
                   className: "sme-line-lint", glyphMarginClassName: "sme-glyph-lint",
                   glyphMarginHoverMessage: { value: m.message } },
      })));
    }
    const st = lintStatus(rec);
    S.lintNote = lintSummaryLine(st, S.lintBusy || !!S.lintTimer, S.lintUnavailable);
    S.lintKind = st.errors || S.lintUnavailable ? "bad" : "";
    S.lintTitle = S.lintUnavailable
      ? "the per-row check could not run; Apply still checks everything"
      : st.errors
        ? "errors are marked in the editor. " +
          "Auto-apply waits while any row is in error; Apply by hand still runs."
        : st.checked
          ? `${st.checked} row${st.checked === 1 ? "" : "s"} checked, nothing written. ` +
            "A green lint is necessary, never sufficient — Apply reconciles the whole function."
          : "";
    if (newWarning || !S.lintKind) S.lintDismissed = false;
    paintStatus();
  }
  function clearCheck() {
    checkAsk.cancel();
    if (S.checkCol) S.checkCol.clear();
    const list = $("smeCheckList");
    if (list) list.innerHTML = "";
  }
  // The other-presets button and its answer sit under the list, apart from it: they are about the applied patch, not
  // the draft, so an edit (clearCheck) and a refused Apply keep them. A new applied patch or another record clears
  // them (sasseditor.js), which also detaches the note a late answer would write to.
  function clearPresets() {
    const box = $("smePresets");
    if (box) box.innerHTML = "";
  }
  function paintCheck(rec, rep) {
    const ed0 = edEditor();
    if (!ed0 || !rec || rec !== S.current) return;
    const model = rec.draft;
    const lines = model.getLinesContent(), gutter = gutterTexts(lines);
    const lineNos = rowLineNumbers(lines);
    const decos = checkDecorations(rep.rows, lineNos,
      ln => new S.MO.Range(ln, 1, ln, 1), gutter);
    if (!S.checkCol) S.checkCol = ed0.createDecorationsCollection([]);
    S.checkCol.set(decos);
    const list = $("smeCheckList");
    if (list) {
      const rows = checkListRows(rep, gutter);
      const rowHtml = (r, i) =>
        `<div class="sme-check-row v-${esc(r.verdict)}" data-i="${i}" ` +
        `data-idx="${r.idx == null ? "" : r.idx}" title="${esc(r.text)}">` +
        `<span class="v">${esc(r.verdict)}</span>${esc(r.text.replace(/^\[[^\]]*\]\s*/, ""))}</div>`;
      // The rows kerneltools proved to lie between rows this edit did not touch (`untouched`, on the check of
      // a text that changes the kernel and on an apply's floor check) fold into one line with their count,
      // which opens to every one of them. Every other row comes first, in full. An untouched kernel's check
      // carries no such mark, so none of its rows folds.
      const carried = rows.map((r, i) => r.untouched ? rowHtml(r, i) : "").filter(Boolean);
      const n = carried.length;
      // a repaint keeps the group open if the person had opened it
      const open = list.querySelector(".sme-check-untouched[open]") ? " open" : "";
      list.innerHTML = rows.map((r, i) => r.untouched ? "" : rowHtml(r, i)).join("") + (n
        ? `<details class="sme-check-untouched"${open}><summary>${n} finding${n === 1 ? "" : "s"} between rows this ` +
          `edit did not touch (the input kernel already carries ${n === 1 ? "it" : "them"})</summary>` +
          `${carried.join("")}</details>`
        : "");
      // an applied patch's findings (rep.presets, from apply()) can ask which other preset flags no row
      const p = rep.presets, box = $("smePresets");
      if (p && box && (rep.rows || []).some(r => r && r.verdict !== "ok")) {
        box.innerHTML = `<button type="button" class="sme-btn" id="smePresetsAsk">check other presets (about a minute)` +
          `</button> <span id="smePresetsNote"></span>`;
        $("smePresetsAsk").onclick = () => askPresets(p, rep.rows);
      }
      list.onclick = e => {
        const row = e.target.closest(".sme-check-row");
        if (!row || row.dataset.idx === "") return;
        const ln = lineNos[Number(row.dataset.idx)];
        if (!ln) return;
        const ed = edEditor();
        if (!ed) return;
        ed.revealLineInCenter(ln);
        ed.setPosition({ lineNumber: ln, column: 1 });
        ed.focus();
      };
    }
  }
  // The other presets' floor checks of an applied patch (sched_presets), only when the person presses for them,
  // because the serve loads each preset's engine on the kernel's own worker, one after another, about
  // 15 s each when cold. Nothing here holds an Apply: one pressed meanwhile is sent at once, and if it comes back busy
  // from that kernel's lane while its ask has not answered (S.presetsAsking, every ask in flight on any kernel), its
  // status line names the ask (sasseditor.js apply) and the note here still shows the answer when it comes. A new
  // applied patch clears the button and note (clearPresets), so an answer that comes after that lands in the old,
  // detached note and shows nowhere. A refused or lost ask leaves the button to press again.
  // `applied`: the apply's own flagged rows, so the answer counts the input's proven pairs apart (presetHint).
  async function askPresets(p, applied) {
    const btn = $("smePresetsAsk"), note = $("smePresetsNote");
    if (!btn || !note || S.busy) return;
    btn.disabled = true;
    btn.dataset.asking = "1";       // paintControls keeps it off until the answer
    note.textContent = "checking the other presets: this can take about a minute";
    const asking = { name: p.name, fn: p.fn };
    S.presetsAsking.add(asking);
    let t;
    try {
      t = await Panes.httpPost("api/sass_textedit",
        { name: p.name, function: p.fn, sched_presets: true, cubin_sha256: p.sha });
    } finally {
      S.presetsAsking.delete(asking);
    }
    const reply = t.json || { ok: false, error: `HTTP ${t.status || "?"}` };
    // the strip's select names a preset it can pick only once it has read the stored one, on a serve that lets this
    // person change it (sasseditui.js schedState), as the select itself is enabled then
    const sched = schedState();
    note.textContent = presetHint(reply, p.ran, sched.known && !sched.fixed, applied);
    btn.hidden = reply.ok === true;
    delete btn.dataset.asking;
    btn.disabled = S.busy;
  }
  async function runCheck() {
    if (!S.current || S.busy || S.checkBusy || !editable() || !checkCapable()) return;
    const rec = S.current, name = S.NAME, fn = rec.fn, atEpoch = S.epoch;
    const text = rec.draft.getValue();
    if (!text.trim()) { setStatus("Draft is empty; nothing to check.", "bad"); return; }
    S.checkBusy = true;
    const ask = checkAsk.begin();
    paintControls();
    setStatus("check: asking the scheduler (nothing is written)…", "busy");
    const seen = S.schedSeen;
    const body = { name, function: fn, text, base_sha256: rec.baseSha,
      check_only: true, ctrl: { mode: S.ctrlMode } };
    const t = await Panes.httpPost("api/sass_textedit", body, { signal: ask.signal });
    const status = t.status, out = t.json;
    S.checkBusy = false;
    paintControls();
    if (!ask.live() || name !== S.NAME || atEpoch !== S.epoch || rec !== S.current || S.busy ||
        rec.draft.getValue() !== text || rec.baseSha !== body.base_sha256 || S.ctrlMode !== body.ctrl.mode) return;
    if (seen !== S.schedSeen || S.schedSaving) {
      setStatus("Scheduling preset changed. Check again.");
      return;
    }
    const changes = changedPinLines(out);
    const controls = ctrlSummary(out, changes) || (out?.ctrl_mode ? ` · ctrl ${out.ctrl_mode}` : "");
    const controlTip = [controls, ...changes.slice(1)].join("\n");
    function showCheck(...message) {
      setStatus(...message);
      if (out?.op === "check" && out.force_words_available === true)
        offerForce({ rec, body, seen, exact: true });
    }
    // A `hazard` reply is ok:false by design and still carries the per-row report.
    if (!out || out.op !== "check" || !out.check ||
        (!out.ok && out.code !== "hazard")) {
      const why = refusalWords((out && out.error) || `HTTP ${status || "?"}`, refusalGutter(text));
      showCheck(`check refused: ${why}${controls}`, "bad", why + controlTip);
      return;
    }
    const rep = out.check;
    if (rep.ok !== true) {
      // The LDGSTS fill rule refuses with no scheduler report (kbox check_gate).
      if (out.code === "hazard") {
        const why = refusalWords(out.error, refusalGutter(text));
        showCheck(`check ${why}${controls}`, "bad", why + controlTip);
      } else showCheck(`check unavailable: ${rep.error || "engine refused"}${controls}`, "bad");
      return;
    }
    paintCheck(rec, rep);
    // `ok` is the apply's hazard gate for this ctrl mode (auto ignores edited spans).
    const gutter = gutterTexts(rec.draft.getLinesContent());
    const note = out.as_written === "refuse"
      ? " · auto schedules the changed rows, so the apply takes this text; " +
        `as written: ${gutterNumbers(out.fix, gutter)}`
      : (!out.ok && out.detail && out.detail.fix ? ` · refused: ${gutterNumbers(out.detail.fix, gutter)}` : "");
    // Unverified findings are never green. The input kernel's own findings, which the apply keeps, are one warning
    // with their count after an edit (the reply's input_findings holds each of them).
    const warns = Array.isArray(out.warnings) ? out.warnings.map((w) => gutterNumbers(w, gutter)) : [];
    const warn = warns.length
      ? ` · WARNING: ${warns[0]}` + (warns.length > 1 ? ` (+${warns.length - 1} more)` : "")
      : "";
    // the input's pairs left out of the warnings as the compiled kernel's own schedule: say how many
    const own = out.input_own_accepted
      ? ` · ${out.input_own_accepted} of the input's dependencies accepted as the compiler's own schedule`
      : "";
    showCheck(checkSummaryLine(rep, { controls }) + note + warn + own,
      !out.ok || out.unverified ? "bad" : warns.length ? "warn" : "ok",
      ["barrier findings are advisory", ...changes, ...warns].join("\n"));
  }
  return { clearGhosts, paintGhosts, paintRenamed, cancelDryRun, scheduleDryRun, lintCache,
    lintStatus, cancelLint, scheduleLint, runLint, paintLint, clearCheck, clearPresets, paintCheck, runCheck };
};
