"use strict";
// The SASS pane's edit mode: a Monaco editor for the whole function, as a
// side-by-side diff against the original compile or a plain draft (sme.diff).
// Apply assembles the draft, repairs control words through sass_sched,
// oracle-checks the cubin and activates a new binary history node. Monaco undo
// is independent of history Undo/Redo. The draft's base is the compile, or for
// an inline SASS build its apply (serve/edit_base.py); see docs/SASS_EDIT.md,
// studio/kernelscope/docs/SASS_EDIT.md and docs/VSASS.md.

(function () {
  const S = {}, T = {};
  const $ = id => document.getElementById(id);
  // node loads this file without Panes; the pure halves never call esc.
  const esc = (typeof Panes !== "undefined" && Panes.esc) ? Panes.esc
    : (x => String(x == null ? "" : x));

  let registered = false;
  const API = () => Panes.statusSync();   // the page's one status (panes_base.js)
  // Why the SASS cannot be edited, in a visitor's preview and in the same demo for a signed-in person who waits for a
  // seat (line.js KLine), whose editing opens once they have one
  const PREVIEW_STATE = "a preview: log in to edit";
  const LINE_STATE = "an example: editing opens once you have a seat";
  const PREVIEW_PRESS = "this is a preview, so log in or register to edit";
  // where sign-up needs an invite (preview.js byInvite), the press offers no registration
  const INVITE_PRESS = "this is a preview, so log in to edit";
  const LINE_PRESS = "this is an example, and editing opens once you have a seat";
  let FILE = null, LIVE = false;
  S.NAME = null;
  Object.assign(S, { FUNC: null, PATCHES: null });
  let capsPromise = null;
  // What refreshCaps answers for a read that lands after another kernel or a reload of this one: its caller then does
  // nothing either, because the newer read and its own caller do that work.
  const CAPS_DROPPED = Symbol("a read of the patches that a newer one replaced");
  S.capsAt = 0;   // Date.now() of the payload in PATCHES
  Object.assign(S, { editor: null, plain: null, MO: null, ready: false, openRequested: false });
  const LOADS = Panes.latest();   // the latest dump load wins; another kernel supersedes it
  Object.assign(S, { busy: false, epoch: 0 });
  // The dump in flight: {docKey, name, epoch, tok, landing}, where landing settles once it has landed. A first open
  // asks twice (boot and show).
  let loading = null;
  let prefetch = null;
  const PREFETCH_WAIT_MS = 1500;
  // A typed draft whose base moved under it keeps rec.stale {t, want} and rec.baseWarn together.
  S.current = null;           // {key,fn,baseSha,original,draft,...}
  const records = new Map();  // base-sha content-addressed models
  const latest = new Map();   // file::fn -> record key for this epoch

  Object.assign(S, { dryTimer: null, dryOff: false });
  // The draft text that the dry run says names registers, and the Set of its 1-based rows that hold one
  // (sasseditchecks.js runDryRun).
  Object.assign(S, { namedText: null, namedRows: null });
  Object.assign(S, { ghostCol: null, ghostOn: false });
  const BENCH = Panes.latest();  // the bench chip's latest Apply wins: an older one's slow answer never repaints

  const { CTRL_MODES, AFTER_MODES, inlineBase, ctrlSpanAt, describeCtrlSpan, lineNumberTexts,
    sameLoad, dumpBody, baseWords, prefetchMatches, ghostDecorations, GHOST_CLS, renamedCount,
    renamedNote, renamedSummaryLine, renamedListRows, dryCapable, hasVsassSyntax, mayNameRegister,
    DRY_DEBOUNCE_MS, capsFresh, dryRunAccepts, dryRunSuccess, ghostMapping, formatDryRun,
    occupancyTitle, looksApplied, dryUnsupportedRefusal, benchAccepts, formatLedgerDelta,
    refusalWords, scheduleSummary, acceptedPairs, changedPinLines, ctrlSummary, lintableRow, lintRowsToSend, lintMarkers,
    lintSummaryLine, rowLineNumbers, checkDecorations, checkListRows, checkSummaryLine, schedUnsentLine,
    presetsBusyLine, busyBehindPresets, FORCE_OFFER, forceOffered, forcedLabel, editCounts, refusalDetail, baseOffer,
    findDraftRow, splitDraftRow, normRow, spliceDraftRow, vregScanner, stripComments,
    scanLineVregs, occupancyText, preciseChip, renamedRows, ledgerMs, isPatchedEntry,
    GHOST_LIMIT, CAPS_MAX_AGE_MS, parseCtrlSpan, VERDICT_RANK, chainBase }
    = typeof SassDraft === "object" ? SassDraft : require("./sassdraft.js");
  // KSettings owns the "sme.*" values; controls write through it and ensureControls' listeners apply.
  S.ctrlMode = KSettings.get("sme.ctrlMode");
  if (CTRL_MODES.indexOf(S.ctrlMode) < 0) S.ctrlMode = "auto";
  S.showCtrl = KSettings.get("sme.showCtrl");    // spans in the dump: default ON
  S.autoApply = KSettings.get("sme.autoApply");  // idle auto-apply: default ON
  S.autoSecs = KSettings.get("sme.autoSecs");
  let autoTimer = null;   // one timer: a cancel or re-arm clears it, so a fired one is always the newest
  S.diffOn = KSettings.get("sme.diff") !== false;   // unified diff: default ON
  S.lintOn = KSettings.get("sme.lint") !== false;
  S.lintSecs = Number(KSettings.get("sme.lintSecs")) || 1;
  S.afterApply = String(KSettings.get("sme.afterApply") || "");
  // schedSaving and schedPick: the strip's newest scheduling-preset save while it is in flight, and the value it saves;
  // schedRead: one of the strip's own reads or saves came back with the stored value; schedUnsure: { error, pick } of a
  // save that failed, until a read or save tells which preset the serve holds (sasseditui.js saveSched, refreshSched);
  // presetsAsking: the other-presets checks in flight, one { name, fn } each, on any kernel (sasseditchecks.js
  // askPresets); forced: { patch, reply } while the kernel's active patch is a forced one, with the reply of its
  // apply or one made from the serve's record of it (forcedOf), kept across functions and shown on the record whose
  // draft was applied as it (forcedOn, paintForced); historyMoves: how many history moves of this kernel the editor
  // has seen, so a read of the patches sent before one says nothing about the forced patch (refreshCaps, and an
  // overtaken reply that applied a patch counts as one); schedSeen: how many changes of the
  // stored preset the page has seen, so a refusal offers Apply anyway only when none came after its request was sent
  // (apply)
  Object.assign(S, { checkCol: null, checkBusy: false, schedSaving: null, schedPick: null,
    schedRead: false, schedUnsure: null, presetsAsking: new Set(), forced: null, historyMoves: 0, schedSeen: 0 });

  const pane = () => $("sassPane");
  const edEditor = () => (S.diffOn ? (S.editor && S.editor.getModifiedEditor()) : S.plain);
  const importedNow = () => !!(window.KImport && KImport.active && KImport.active());
  // An imported kernel takes no after-apply verb until a launch of its current build is stored (IMPORT_BINARY.md §8.8).
  const importAfterModes = () => {
    if (!importedNow()) return null;
    const runs = !!(KImport.canRun && KImport.canRun(S.FUNC || undefined));
    const iv = runs && KImport.verbs ? KImport.verbs() : [];
    return [""].concat(AFTER_MODES.filter((m) => m && iv.indexOf(m) >= 0));
  };
  const compilerOnly = () => window.Boundary?.cudaOnlyReason?.(window.AppLive?.arch?.());
  const editable = () => !!(
    !compilerOnly() && Panes.allowRun() && LIVE && S.PATCHES && S.PATCHES.cubin &&
    S.PATCHES.sass_textedit_available);

  // Each writer owns its own slot of the status line, so setStatus() never erases another's text.
  let statusBase = { text: "", kind: "", title: "", aggr: null, forced: null };
  Object.assign(S, { dryNote: "", dryTitle: "", dryKind: "" });
  let benchNote = "", benchTitle = "";
  // The vsass rename report keeps its own slot: the allocator rewrote rows nobody edited.
  Object.assign(S, { renameNote: "", renameTitle: "" });
  Object.assign(S, { lintNote: "", lintTitle: "", lintKind: "", lintDismissed: false });

  let baseChip = null;
  // True while the line is the reset's message and rec.resetFrom holds the replaced draft.
  let statusUndo = false;

  function paintStatus() {
    const host = $("smeStatus");
    if (!host) return;
    // After dismissal a new warning can stand alone until setStatus supplies a new base.
    const showBase = !statusBase.dismissed;
    const showLint = !S.lintDismissed && (showBase || S.lintKind);
    const showDry = showBase || S.dryKind;
    const heldDismiss = typeof document !== "undefined" && host.querySelector(".pane-dismiss") === document.activeElement;
    const heldUndo = typeof document !== "undefined" && document.activeElement?.id === "smeUndoReset";
    const kind = S.dryKind || (showLint && S.lintKind) || (showBase && statusBase.kind);
    host.className = "sme-status" + (kind ? " sme-" + kind : "");
    const text = (showBase ? statusBase.text + S.renameNote : "") + (showDry ? S.dryNote : "") +
      (showBase ? benchNote : "") + (showLint ? S.lintNote : "");
    KElapsed.show(host, esc(showBase ? text : text.replace(/^ · /, "")),
      !!(loading || S.busy || S.checkBusy), loading?.startedAt ?? S.progressStartedAt);
    const el = host.querySelector(":scope > .ks-wait > .ks-wait-label") || host;
    if (showBase && baseChip && typeof document !== "undefined") {
      const chip = document.createElement("span");
      chip.id = "smeBase";
      chip.className = "sme-base";
      chip.dataset.tip = "help";
      chip.textContent = baseChip.text;
      chip.title = baseChip.title;
      // A real space: the live region reads the chip and the status as two phrases.
      el.insertBefore(document.createTextNode(" "), el.firstChild);
      el.insertBefore(chip, el.firstChild);
    }
    // An apply that went below NVIDIA's spacing: a chip with the label on its slow-hover tip, never more words. It
    // sits right after the schedule summary it qualifies, so notes that land later (bench, lint) never move it.
    const OP = typeof window !== "undefined" ? window.OutputPane : null;
    if (showBase && statusBase.aggr && OP && OP.insassAggrLabel && typeof document !== "undefined") {
      const all = el.textContent, at = Math.min(statusBase.aggr.at, statusBase.text.length);
      const chip = document.createElement("span");
      chip.id = "smeAggrChip";
      chip.className = "badge warn is-aggr-chip";
      chip.textContent = "aggressive";
      chip.title = OP.insassAggrLabel();
      el.textContent = all.slice(0, at);
      el.appendChild(document.createTextNode(" "));
      el.appendChild(chip);
      el.appendChild(document.createTextNode(all.slice(at)));
    }
    // A forced patch's apply line leads with a red UNVERIFIED label in place of PASS (forcedLabel)
    if (showBase && statusBase.forced && typeof document !== "undefined") {
      const chip = document.createElement("span");
      chip.id = "smeForcedChip";
      chip.className = "badge bad";
      chip.textContent = statusBase.forced.text;
      chip.title = statusBase.forced.title;
      el.insertBefore(document.createTextNode(" "), el.firstChild);
      el.insertBefore(chip, el.firstChild);
    }
    if (showBase && statusUndo && S.current && S.current.resetFrom != null &&
        typeof document !== "undefined") {
      const undo = document.createElement("button");
      undo.type = "button";
      undo.id = "smeUndoReset";
      undo.className = "sme-undo";
      undo.textContent = "Undo";
      undo.title = "Put back the draft the reset replaced";
      undo.onclick = undoReset;
      el.appendChild(document.createTextNode(" "));
      el.appendChild(undo);
    }
    // This line is rebuilt on every note, so the new Undo takes the focus. Once used, Undo leaves the line and the focus
    // rests on the strip, because reset draft's next Enter would discard what Undo put back.
    if (heldUndo) { const undo = $("smeUndoReset"); if (undo) undo.focus(); else KFocus.rest($("sassEditStrip")); }
    // the line clamps at three lines and its tip is read in place of it, so the tip leads with the forced label too
    const line = statusBase.title || statusBase.text;
    host.title = [showBase && (statusBase.forced ? `${statusBase.forced.text} · ${line}` : line),
      showBase && S.renameTitle, showDry && S.dryTitle, showBase && benchTitle, showLint && S.lintTitle]
      .filter(Boolean).join("\n");
    if (kind === "bad" || kind === "warn") {
      const close = PanesBase.addDismiss(host, () => {
        statusBase.dismissed = true;
        S.dryNote = S.dryTitle = S.dryKind = "";
        S.lintDismissed = !!S.lintKind;
        host.replaceChildren();
        host.title = "";
        dropForce();
      });
      if (heldDismiss) close.focus({ preventScroll: true });
    }
  }

  // `aggr` is a passing apply's {reply, at}: the chip goes at offset `at` of `text`, after the schedule summary. The
  // chip and the rows table (the reply's sched_aggressive) live and die with this line, as do a forced patch's
  // UNVERIFIED label (from `forced`, a forced apply's reply: by default the apply's own) and the Apply anyway beside
  // a refusal (offerForce).
  function setStatus(text, kind, title, aggr, forced = aggr && aggr.reply) {
    const OP = typeof window !== "undefined" ? window.OutputPane : null;
    const on = !!(aggr && OP && OP.insassAggressive && OP.insassAggressive(aggr.reply));
    statusBase = { text: text || "", kind: kind || "", title: title || text || "", aggr: on ? aggr : null,
                   forced: forcedLabel(forced) };
    statusUndo = false;
    dropForce();
    paintStatus();
    const box = $("smeAggr");
    if (box) box.innerHTML = on && OP.insassAggrRowsHtml ? OP.insassAggrRowsHtml(aggr.reply.sched_aggressive) : "";
  }

  // Apply anyway, beside an Apply the hazard gate refused only with findings sched_force writes (forceOffered): one
  // press sends that refused request `sent` once more with sched_force (apply). It lives with the refusal's status
  // line, so the next status (an edit, any Apply, a check, a ctrl mode) removes it, and nothing stores it: not the
  // draft, the settings or the next Apply. A change of the stored preset the page sees (a save from the strip,
  // Settings or the palette that landed, or a read: sasseditui.js) puts withdrawForce's sentence in its place, as the
  // request names no preset and the serve would judge it under the new one. A press the serve sends back busy offers
  // it again (forceOffered). `sent` carries the count of preset changes seen when it was drawn (S.schedSeen), so a
  // press that a change overtook, also one that waited for the strip's save, sends nothing (apply).
  const exactOffer = {
    label: "Apply exact words once",
    title: "Keep every slot and use controls as written. The patch stays unverified and will not run automatically.",
    note: "Unverified. The kernel may hang or give wrong results.",
  };
  function offerForce(sent) {
    const box = $("smeForce");
    if (!box || typeof document === "undefined") return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "smeForceApply";
    btn.className = "sme-btn sme-force-btn";
    const offer = sent.exact ? exactOffer : FORCE_OFFER;
    btn.textContent = offer.label;
    btn.title = offer.title;
    btn.onclick = () => apply({ again: sent });
    const note = document.createElement("span");
    note.id = "smeForceNote";
    note.textContent = offer.note;
    box.replaceChildren(btn, document.createTextNode(" "), note);
  }
  function dropForce() {
    const box = $("smeForce");
    if (box) box.replaceChildren();
  }
  // A draft the oracle could not read can still be tried in KernelBox.
  // Stamp the exact text sent to the serve with its base for the CLI.
  function offerTrialDraft(sent, out) {
    const box = $("smeForce");
    if (!box || !window.FileWatch?.downloadTexts || !out.trial_command ||
        out.base_sha256 !== sent.body.base_sha256) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "smeTrialDraft";
    btn.className = "sme-btn";
    btn.textContent = "Download trial.hsass";
    btn.onclick = () => FileWatch.downloadTexts({
      "trial.hsass": `# base_sha256: ${out.base_sha256}\n${sent.body.text}`,
    });
    const command = document.createElement("code");
    command.textContent = out.trial_command;
    box.replaceChildren(btn, document.createTextNode(" Use the same base.cubin and run "), command);
  }
  // Go back to the base, beside a same_as_base refusal whose base is the page's next Undo, an instant one (baseOffer,
  // the reported case): a press takes that Undo (app_state.js undoStep, the patch_history activate path) once the Undo is still
  // to that base, and nothing takes it by itself. The step is bound to the state the refusal left and to the base, so
  // work that moved the working copy before the press (a build undoStep waits for, or moves away and back) is not
  // what it undoes: undoStep refuses instead. It lives in Apply anyway's place and goes with the status line.
  function offerBase(out) {
    const box = $("smeForce"), A = typeof window !== "undefined" ? window.AppLive : null;
    const undo = () => (A && A.undoInfo ? (A.undoInfo() || {}).undo : null);
    const at = A && A.undoInfo ? A.undoInfo() : null;
    const o = at && at.working ? baseOffer(out, at.undo) : null;
    if (!box || !o || !A || !A.undoStep || typeof document === "undefined") return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "smeBaseBack";
    btn.className = "sme-btn";
    btn.textContent = o.label;
    btn.title = o.title;
    btn.onclick = () => {
      dropForce();
      if (baseOffer(out, undo())) A.undoStep("undo", { file: at.file, from: at.working, to: at.undo.state });
      else setStatus("Nothing changed: the next Undo is no longer to that base.", "bad");
    };
    box.replaceChildren(btn);
  }
  // One sentence where Apply anyway was or would have been: a change of the stored preset ended the offer
  // (sasseditui.js), or came while its Apply was in flight (apply). It goes with the status line, as the offer does.
  function withdrawForce() {
    const box = $("smeForce");
    if (!box || typeof document === "undefined") return;
    const note = document.createElement("span");
    note.id = "smeForceWithdrawn";
    note.textContent = FORCE_OFFER.withdrawn;
    box.replaceChildren(note);
  }
  // A forced patch's banner under the apply line, from S.forced's reply through the one banner of an unverified
  // schedule (outputpane_insass.js insassUnverifiedHtml), shown while the editor shows the record whose draft was
  // applied as it. S.forced lasts while that patch is the kernel's active one: an edit, a refused Apply, closing and
  // reopening Edit and another function keep it, and a reload of this kernel keeps it only while its read of the
  // kernel's patches names that same patch as active (refreshCaps; a read sent before a history move or before an
  // overtaken reply that applied a patch says nothing, and the next read decides). The next applied patch (apply),
  // another kernel
  // (setKernel), a history move to another patch and the editor's own read of the patches when it names another
  // active patch (another tab's undo, a rebuild that started the stack again) end it (followForced). A history move or
  // a read that names a forced patch active gives it back (followForced).
  function paintForced() {
    const box = $("smeForced"), OP = typeof window !== "undefined" ? window.OutputPane : null;
    const f = forcedOn(S.current) && !S.forced.dismissed ? S.forced.reply : null;
    if (box) box.innerHTML = f && OP && OP.insassUnverifiedHtml
      ? OP.insassUnverifiedHtml(f.unverified_schedule || { reason: f.verdict?.why }, null, f.sched?.mode) : "";
    if (box?.firstElementChild) PanesBase.addDismiss(box.firstElementChild, () => {
      S.forced.dismissed = true;
      paintForced();
    });
  }
  // Whether record rec's draft was applied as the forced patch S.forced, with the bytes that patch holds.
  function forcedOn(rec) {
    return !!(S.forced && rec && rec.appliedPatch === S.forced.patch &&
              rec.appliedSha === S.forced.reply.cubin_sha256);
  }
  // History can omit the verdict that Apply returned for these bytes.
  function forcedOf(entry) {
    if (!entry?.sha256 || !Number.isInteger(entry.id)) return null;
    const verdict = entry.verdict ?? [...records.values()].find(r =>
      r.appliedPatch === entry.id && r.appliedSha === entry.sha256 && r.key.startsWith(FILE + "::"))?.appliedVerdict;
    if (entry.sched_forced !== true && verdict == null) return null;
    const reply = { ...entry, ok: true, verdict, cubin_sha256: entry.sha256 };
    return forcedLabel(reply) ? { patch: entry.id, reply } : null;
  }
  // The serve named patch `active` the kernel's active one, with `entry` its record when the news carried it (a read
  // of the patches, a history move). Another patch, or other bytes under the forced patch's id, ends the forced
  // state, and a forced record gives it back, so a move back to the forced patch (a Redo) or a reload shows its label
  // and banner again.
  function followForced(active, entry) {
    const f = S.forced;
    if (f && (active !== f.patch || (entry && entry.sha256 && entry.sha256 !== f.reply.cubin_sha256))) endForced();
    const next = forcedOf(entry);
    if (!S.forced && next && next.patch === active) startForced(next);
  }
  function startForced(next) {
    S.forced = next;
    paintForced();
    // the line about the record on screen leads with the label again when its draft is the forced patch's text; an
    // Apply in flight keeps its own line
    const rec = S.current;
    if (forcedOn(rec) && rec.draft.getValue() === rec.appliedText && !S.busy) paintRecordLine(rec);
  }
  // Another active patch ends a forced patch's state (followForced). Its banner goes, and a status line that leads
  // with its UNVERIFIED label (a reopen's, the forced apply's) is about it, so that line gives way to the one about
  // the record on screen as it is now, or, with no record on screen (a bulk replacement discarded the draft), to one
  // that says the forced patch is no longer active.
  function endForced() {
    S.forced = null;
    paintForced();
    if (!statusBase.forced) return;
    if (S.current) paintRecordLine(S.current);
    else setStatus("The patch applied anyway is no longer the kernel's active patch.", "");
  }

  function clearDryNote() { S.dryNote = S.dryTitle = S.dryKind = ""; paintStatus(); }
  // Note and fold die together: the rows are line-indexed into one text.
  function clearRenamed() {
    S.renameNote = S.renameTitle = "";
    const box = $("smeRenamed");
    if (box) box.innerHTML = "";
    paintStatus();
  }
  // Supersede the bench read so a slow answer to an older apply cannot repaint.
  function clearBenchNote() {
    BENCH.cancel();
    benchNote = benchTitle = "";
    paintStatus();
  }

  const ctrlCapable = () => !!(S.PATCHES && S.PATCHES.sass_textedit_ctrl === true);
  const lintCapable = () => !!(S.PATCHES && S.PATCHES.sass_lint_available === true);
  const checkCapable = () => !!(S.PATCHES && S.PATCHES.sass_textedit_check === true);

  // On the status line: a chip on the edit strip would push Apply off its end.
  function paintBase() {
    const rec = S.current;
    baseChip = inlineBase(rec) ? {
      text: `base p${rec.basePatch} · inline SASS`,
      title: `The draft is p${rec.basePatch}, this kernel's inline SASS build: ` +
        "its rows carry your __sass__ blocks, and Apply builds a new version on it. " +
        "The compile (p0) is the marker twin, which the editor never edits.",
    } : null;
    paintStatus();
  }
  // Records stay, keyed by base; only which one each function showed is forgotten.
  function forgetLatest() {
    const head = `${FILE}::`;
    for (const k of Array.from(latest.keys())) if (k.startsWith(head)) latest.delete(k);
  }
  let moveNote = "";      // why installRecord shows a new base
  let twinShown = false;  // the open editor shows the twin refusal

  S.lastGhostMapping = S.lastGhostSpans = null;   // the last painted ghosts, repainted at a diff flip

  // Rows are counted over `[origin]` lines like the listing: labels, blanks,
  // comments and directives take no number. The editor follows the listing's sass.instructionNumbers.
  function lineNumberMode() {
    return KSettings.get("sass.instructionNumbers") ? "int" : "hex";
  }
  // Per model at (version, mode): Monaco asks per visible line, and each diff side reads its own model.
  const lnCaches = new WeakMap();
  function lineNumberFn(side) {
    return (ln) => {
      const model = S.current && (side === "original" ? S.current.original : S.current.draft);
      if (!model) return String(ln);
      const mode = lineNumberMode();
      let c = lnCaches.get(model);
      if (!c || c.version !== model.getVersionId() || c.mode !== mode) {
        c = { version: model.getVersionId(), mode, texts: lineNumberTexts(model.getLinesContent(), mode) };
        lnCaches.set(model, c);
      }
      return c.texts[ln - 1] || "";
    };
  }
  const gutterTexts = (lines) => lineNumberTexts(lines, lineNumberMode());
  // The gutter of the text a refusal answers. The tools read a vsass draft's expanded text, whose lines no gutter
  // shows, and a draft that the dry run read named registers in is one.
  const refusalGutter = (text) =>
    (hasVsassSyntax(text) || text === S.namedText ? [] : gutterTexts(text.split("\n")));
  function paintLineNumbers() {
    // Re-setting the option makes Monaco re-ask every visible line.
    const minChars = lineNumberMode() === "hex" ? 6 : 4;
    const opt = { lineNumbers: lineNumberFn("draft"), lineNumbersMinChars: minChars };
    if (S.editor) {
      S.editor.getModifiedEditor().updateOptions(opt);
      S.editor.getOriginalEditor().updateOptions({ lineNumbers: lineNumberFn("original"), lineNumbersMinChars: minChars });
    }
    if (S.plain) S.plain.updateOptions(opt);
  }
  KSettings.on("sass.instructionNumbers", paintLineNumbers);

  function register() {
    if (registered) return;
    registered = true;
    $("smeApply").onclick = () => apply();
    $("smeReload").onclick = resetDraft;
    ensureControls();
    // Ghost text must read as annotation, never as SASS the assembler sees.
    if (Panes.injectCss) Panes.injectCss("sme-vsass-ghost-css",
      ".vsass-ghost { opacity: .55; font-style: italic; color: var(--cyan); }");
    if (window.SrcView) SrcView.onReady(boot);
    if (window.monaco) boot();
    Panes.onStatus(statusLanded);
    setStatus("Press the SASS header's “edit” to load this function's SASS.", "");
    paintControls();
  }

  // An active-SASS install that rendered the listing while the editor covered it
  // laid the rows out hidden; nothing else repaints them when it comes back.
  let listingPaintedHidden = false;
  if (typeof window !== "undefined" && window.addEventListener)
    window.addEventListener("kernelscope:active-sass", () => {
      if (S.openRequested) listingPaintedHidden = true;
    });
  function setEditMode(on) {
    on = !!on;
    if (S.openRequested === on && (pane() && pane().classList.contains("sass-editing")) === on) return;
    const leaving = S.openRequested && !on;
    S.openRequested = on;
    const p = pane();
    if (p) p.classList.toggle("sass-editing", on);
    const strip = $("sassEditStrip"), mon = $("sassMon"), st = $("smeStatus");
    if (strip) strip.hidden = !on;
    if (mon) mon.hidden = !on;
    if (st) st.hidden = !on;
    ["smeForce", "smeForced", "smeCheckList", "smePresets", "smeRenamed", "smeAggr"]
      .forEach(id => { const el = $(id); if (el) el.hidden = !on; });
    // The editor covers the listing and the SM Latency Model under it, so the header's SM Latency Model button has nothing to
    // act on: its slot leaves (toolbar.js counts a hidden slot as no item) and comes back when the editor closes.
    // The fold button leaves too, by sassblocks.js syncFold on the event below.
    const perf = $("sassPipeChip");
    if (perf) perf.hidden = on;
    try {
      document.dispatchEvent(new CustomEvent("kscope:sass-edit-mode", { detail: { on } }));
    } catch (e) { /* a listener threw; not this pane's business */ }
    if (leaving && listingPaintedHidden) {
      listingPaintedHidden = false;
      try { if (typeof window.renderSass === "function") window.renderSass(); }
      catch (e) { console.error("sasseditor: listing repaint", e); }
    }
  }
  const isOpen = () => S.openRequested;

  // each status as it lands repaints the controls, and the first one with a serve reads the edit capabilities
  async function statusLanded(st, came) {
    if (came && S.NAME && LIVE && await refreshCaps() === CAPS_DROPPED) return;
    paintControls();
    if (came) schedulePrefetch();
  }

  function refreshCaps() {
    if (capsPromise) return capsPromise;
    // The early view's /api/patches is refused (409) until the upgrade lands; the verified paint asks again.
    if (window.AppLive && AppLive.isPreVerify && AppLive.isPreVerify())
      return Promise.resolve(null);
    const name = S.NAME, epoch = S.epoch, forced = S.forced, moves = S.historyMoves;
    const read = (async () => {
      const p = await Panes.fetchPatches(name);   // a GET; never a probe POST
      // another kernel, or a reload of this one (setKernel bumps the epoch and reads again): this read lands nowhere,
      // and what waited on it does nothing
      if (name !== S.NAME || epoch !== S.epoch) return CAPS_DROPPED;
      S.PATCHES = p;
      S.capsAt = p ? Date.now() : 0;   // stamp: the dry-run gate refuses stale caps
      // A forced patch's state lasts only while the kernel's patches name its patch active (serve/status.py
      // patches_status active_patch, 0 once a rebuild has started the stack again) with the bytes its apply wrote, as
      // after a rebuild a later apply can take that id with other bytes, and a forced record named active gives it
      // back (followForced). A read that failed tells nothing about it. After a forced apply, a history move or an
      // overtaken reply that applied a patch, landed while this read was out, this read says nothing about the forced
      // patch, and a later read decides.
      if (p && forced === S.forced && moves === S.historyMoves)
        followForced(p.active_patch, p.patches ? p.patches[String(p.active_patch)] : null);
      if (!p || !p.sass_textedit_available) {
        const why = (p && p.sass_textedit_unavailable_why) ||
          (!API() ? "API unavailable" : Panes.preview() ? (window.KLine && KLine.on() ? LINE_STATE : PREVIEW_STATE)
            : !Panes.allowRun() ? "server is UI-only" :
           "whole-function SASS editor unavailable");
        setStatus(why, "bad", why);
      }
      paintControls();
      return p;
    })().finally(() => {
      if (capsPromise === read) capsPromise = null;     // a newer read is not this one's to clear
    });
    capsPromise = read;
    return read;
  }
  // The patches of the kernel on screen, for a caller that must have them: a read that a reload dropped hands over to
  // the reload's own read (editRow).
  async function currentCaps() {
    let p = await refreshCaps();
    while (p === CAPS_DROPPED) p = await refreshCaps();
    return p;
  }
  // A read of the patches sent from now on, for news the page got after a read already out was sent (an overtaken
  // Apply's reply): that read goes first, then this one asks again.
  async function readCapsAgain() {
    if (capsPromise) await capsPromise;
    return refreshCaps();
  }

  function setKernel(data, file, meta) {
    const another = file !== FILE;
    FILE = file;
    S.NAME = String(file || "").replace(/\.json$/, "");
    LIVE = window.AppLive && AppLive.isLive
      ? AppLive.isLive(meta, file) : !!(meta && meta.live);
    S.FUNC = $("func") ? $("func").value : S.FUNC;
    S.PATCHES = null;
    S.capsAt = 0;
    capsPromise = null;
    if (S.openRequested && compilerOnly()) hide();
    abortPrefetch();               // another kernel: its dump is stale
    // A moved-base answer belongs to its kernel and epoch: its warning goes with it.
    records.forEach((r) => { if (r.stale) { r.stale = null; r.baseWarn = ""; } });
    S.current = null;
    baseChip = null;               // another kernel: another base
    twinShown = false;
    S.epoch++;
    LOADS.cancel();
    stopDraftWork();
    lintCache.clear();             // another artifact: another arch, maybe
    S.lintUnavailable = S.lintNote = S.lintTitle = S.lintKind = "";
    // a reload of this kernel keeps a forced patch's state until refreshCaps below reads the kernel's patches, which
    // ends it unless they name that patch active, and takes it from the record of a forced patch they name active; no
    // record installs before that read, as loadFunction waits for it
    if (another) { S.forced = null; clearDraftNotes(); }
    else { clearDraftNotes(true); clearPresets(); paintForced(); }
    if (S.editor) S.editor.setModel(null);
    if (S.plain) S.plain.setModel(null);
    setStatus(LIVE
      ? "Choose a function; original and draft load on demand."
      : "This artifact is read-only. Recompile it as a live artifact to edit SASS.",
      LIVE ? "" : "bad");
    paintControls();
    if (API() && LIVE) refreshCaps().then((p) => {
      if (p === CAPS_DROPPED) return;
      if (S.openRequested && S.FUNC) loadFunction(S.FUNC);
      else schedulePrefetch();
    });
  }

  // A preview, idle apply or lint of another kernel, record or text would be a lie.
  function stopDraftWork() { cancelDryRun(); cancelAutoApply(); cancelLint(); }
  // keepPatchNotes: an Apply keeps the notes about the applied patch until its reply (clearPatchNotes)
  function clearDraftNotes(keepPatchNotes) {
    clearGhosts(); clearCheck(); clearDryNote(); clearRenamed(); clearBenchNote();
    if (!keepPatchNotes) clearPatchNotes();
  }
  // The notes about the applied patch, not the draft: its other-presets check (sasseditchecks.js clearPresets), and
  // the forced patch's banner, which shows only on the record applied as it (paintForced). An edit, a refused Apply
  // and closing and reopening Edit keep them; the next applied patch and a history move to another patch clear them,
  // and another function's or kernel's record shows no banner. The forced patch's state itself (S.forced) is the
  // kernel's, so a return to its
  // function shows it again: only another kernel (setKernel), the next applied patch (apply) and news of another
  // active patch (followForced) end it.
  function clearPatchNotes() { clearPresets(); paintForced(); }
  function setFunction(fn) {
    if (fn !== S.FUNC) {
      abortPrefetch();             // another function: its dump is stale
      stopDraftWork();
      clearDraftNotes();
    }
    S.FUNC = fn || null;
    if (S.openRequested && S.FUNC) loadFunction(S.FUNC);
    else schedulePrefetch();
  }

  // Panes has no visibility callback, so the pane is checked at schedule and at fire time.
  function paneOpen() {
    if (!S.openRequested) return false;
    const lay = Panes && Panes.layout ? Panes.layout() : null;
    const rows = lay && Array.isArray(lay.panes) ? lay.panes : null;
    if (!rows) return true;      // no layout API: openRequested is all there is
    const row = rows.find(p => p && p.id === "sass");
    return row ? !!row.visible : true;
  }

  function show() {
    const reason = compilerOnly();
    if (reason) {
      window.KStateBar?.toast?.(reason, { kind: "bad", title: reason, ms: 12000 });
      return;
    }
    setEditMode(true);
    Panes.setPaneVisible("sass", true);
    if (!S.ready && window.monaco) boot();
    if (!S.PATCHES && API() && LIVE) {
      refreshCaps().then((p) => { if (p !== CAPS_DROPPED) loadFunction(S.FUNC); });
    } else {
      loadFunction(S.FUNC);
    }
    setTimeout(() => {
      const ed = edEditor();
      if (ed) ed.focus();
    }, 0);
  }

  function hide() {
    setEditMode(false);
    cancelDryRun();
    cancelAutoApply();             // a closed pane never applies on its own
    cancelLint();
    clearGhosts();
    clearDryNote();
  }

  // Per (file, function, base sha, spans): each keeps its own draft and undo stack.
  function recordKey(baseSha, fn, spans) {
    return `${FILE}::${fn}::${baseSha}${spans ? "::ctrl" : ""}`;
  }

  function installRecord(rec) {
    // Decorations are per model: drop the old ghosts before the swap. Closing and reopening Edit installs the same
    // record, which keeps the notes about its applied patch.
    stopDraftWork();
    clearDraftNotes(true);
    if (rec !== S.current) clearPresets();
    S.current = rec;
    if (!S.diffOn) bootPlain();
    if (S.diffOn) S.editor.setModel({ original: rec.original, modified: rec.draft });
    else S.plain.setModel(rec.draft);
    S.editor.updateOptions({ readOnly: !editable() || S.busy });
    S.editor.getOriginalEditor().updateOptions({ readOnly: true });
    S.editor.getModifiedEditor().updateOptions({ readOnly: !editable() || S.busy });
    if (S.plain) S.plain.updateOptions({ readOnly: !editable() || S.busy });
    paintLineNumbers();
    paintControls();
    paintBase();
    const note = moveNote;
    moveNote = "";
    paintRecordLine(rec, note);
    paintForced();
    if (rec.baseWarn) paintBaseWarn(rec); else paintRebase();
    scheduleDryRun(rec);        // a restored vsass draft previews on re-open
    scheduleLint(rec);          // ...its rows are checked again
    scheduleAutoApply(rec);     // ...and a restored dirty draft applies on idle
  }
  function appliedLine(rec) {
    return rec.appliedPatch ? `Draft is applied as p${rec.appliedPatch}.` : "Draft is applied: its bytes are the original's.";
  }
  // The status line about record rec as it is shown: an install's, the one that replaces a forced patch's line once
  // its state ends (endForced), and the one a move back to the forced patch gives (startForced).
  function paintRecordLine(rec, note = "") {
    const dirty = rec.draft.getValue() !== rec.original.getValue();
    // the record's forced patch is still active and the draft is its text: the line is about it, so it leads with
    // its UNVERIFIED label again
    const forced = forcedOn(rec) && rec.draft.getValue() === rec.appliedText ? S.forced : null;
    setStatus(note + (forced
      ? appliedLine(rec)
      : dirty
      ? "Draft has unapplied changes. Ctrl/⌘+Enter or Apply."
      : inlineBase(rec)
        // the base chip ahead of this text names p<N> and the inline SASS build: said once
        // the diff is one column (sasseditui.js renderSideBySide false): it has no side to name
        ? "Base and draft match. Edit the draft, then Apply."
        : "Original and draft match. Edit the draft, then Apply."),
      forced ? "bad" : dirty ? "busy" : "", undefined, undefined, forced && forced.reply);
  }

  async function loadFunction(fn) {
    if (!fn || !S.ready || !S.openRequested || S.busy) return;
    if (!LIVE) {
      setStatus("This artifact is not live/editable.", "bad");
      return;
    }
    if (!S.PATCHES) {
      if (API() && await refreshCaps() === CAPS_DROPPED) return;
      if (!S.PATCHES) return;
    }
    if (!editable()) {
      setStatus(S.PATCHES.sass_textedit_unavailable_why ||
        "whole-function SASS editing is unavailable", "bad");
      return;
    }
    const spans = S.showCtrl && ctrlCapable();
    const docKey = `${FILE}::${fn}${spans ? "::ctrl" : ""}`;
    const newest = latest.get(docKey);
    const known = newest && records.get(newest);
    if (known && known.epoch === S.epoch) {
      installRecord(known);
      return;
    }
    // an open of the dump already on its way waits for it to land, as editRow does during a reload
    if (sameLoad(loading, { docKey, name: S.NAME, epoch: S.epoch, tok: LOADS.now() })) return loading.landing;
    const pre = takePrefetch({ docKey, name: S.NAME, epoch: S.epoch });
    const tok = LOADS.begin(), want = { tok, name: S.NAME, fn, atEpoch: S.epoch, spans, docKey };
    const load = loading = { docKey, name: want.name, epoch: want.atEpoch, tok, startedAt: performance.now() };
    load.landing = loadDump(pre, want);
    return load.landing;
  }
  // loadFunction's dump, from its prefetch when that answered or else asked for now, landed as the editor's record.
  async function loadDump(pre, want) {
    const { tok, name, fn, atEpoch, spans, docKey } = want;
    let t = null, prefetched = false;
    try {
      if (pre) {
        t = pre.t;
        if (!t) {
          // A stalled prefetch must not hold the open: wait a bounded time, then ask directly.
          setStatus(`Loading SASS for ${fn}…`, "busy");
          t = await Promise.race([pre.promise, new Promise(res =>
            setTimeout(() => res(null), PREFETCH_WAIT_MS))]);
          if (!t) pre.ctl.abort();
        }
        if (!(t && t.json && t.json.ok === true)) t = null;
        prefetched = !!t;
      }
      if (!t) {
        setStatus(`Loading SASS for ${fn}…`, "busy");
        t = await Panes.httpPost("api/sass_textedit", dumpBody(name, fn, spans), { signal: tok.signal });
      }
    } finally {
      if (loading && loading.tok === tok) { loading = null; paintStatus(); }
    }
    const rec = landDump(t, want);
    // An open from a prefetched answer still asks the serve once in the background:
    // that confirms the base and warms this kernel's lane (LiveServer.kick_edit_warm).
    if (prefetched && rec) revalidate(rec, { name, fn, atEpoch, spans, docKey });
  }

  // `keep` (the background revalidation) never re-installs the record on screen under a user who started typing.
  function landDump(t, want) {
    const { tok, name, fn, atEpoch, spans, docKey, keep } = want;
    const status = t && t.status, out = t && t.json;
    if (!tok.live() || name !== S.NAME || fn !== S.FUNC || atEpoch !== S.epoch) return null;
    const sha = out && typeof out.base_sha256 === "string" &&
      /^[0-9a-f]{64}$/.test(out.base_sha256) ? out.base_sha256 : null;
    if (!out || !out.ok || typeof out.text !== "string" || !sha) {
      const why = (out && out.error) || `HTTP ${status || "?"}`;
      if (out && out.code === "inline_sass_twin" && S.current && S.current.fn === fn) {
        // No inline SASS apply to edit: a draft of another base must not stay as this listing's.
        S.current = null;
        if (S.editor) S.editor.setModel(null);
        if (S.plain) S.plain.setModel(null);
        paintBase();
        paintControls();
      }
      moveNote = "";
      twinShown = !!(out && out.code === "inline_sass_twin");
      // The instruction first: a narrow pane clips the reason after it.
      const fix = out && typeof out.fix === "string" && out.fix ? out.fix : "";
      const rest = fix && why.endsWith(fix) ? why.slice(0, -fix.length).trim() : why;
      setStatus(fix ? `Cannot edit this listing. ${fix} ${rest}`
                    : `Cannot edit this listing: ${why}`, "bad", why);
      return null;
    }
    twinShown = false;
    const basePatch = Number.isInteger(out.base_patch_id) ? out.base_patch_id : 0;
    const key = recordKey(sha, fn, spans);
    let rec = records.get(key);
    if (!rec) {
      const original = S.MO.editor.createModel(
        out.text, "kernelscope-sass",
        S.MO.Uri.parse(`inmemory://kernelscope-sass/${encodeURIComponent(key)}/original.sass`));
      const draft = S.MO.editor.createModel(
        out.text, "kernelscope-sass",
        S.MO.Uri.parse(`inmemory://kernelscope-sass/${encodeURIComponent(key)}/draft.sass`));
      rec = {
        key, fn, baseSha: sha, original, draft, spans,
        nInstructions: out.n_instructions, epoch: atEpoch,
        appliedText: null, appliedPatch: null, appliedSha: null, basePatch,
      };
      draft.onDidChangeContent(() => {
        if (S.current !== rec) return;
        // Typing after a reset: Undo would now throw it away.
        if (!replacing) rec.resetFrom = null;
        paintControls();
        clearCheck();                 // an edit makes the painted report a lie
        dropForce();                  // ...and an Apply anyway would send the text it refused, not this one
        const unchanged = draft.getValue() === original.getValue();
        const applied = rec.appliedText != null &&
                        draft.getValue() === rec.appliedText;
        if (rec.baseWarn) { paintBaseWarn(rec); scheduleDryRun(rec);
                            scheduleLint(rec); scheduleAutoApply(rec); return; }
        if (applied && forcedOn(rec)) paintRecordLine(rec);
        else setStatus(unchanged
            ? `Draft matches ${baseWords(rec)}.`
          : applied ? appliedLine(rec)
          : S.autoApply
            ? `Draft has unapplied changes — auto-apply in ${S.autoSecs} s idle (Ctrl/⌘+Enter applies now).`
            : "Draft has unapplied changes. Ctrl/⌘+Enter or Apply.",
          unchanged ? "" : applied ? "ok" : "busy");
        scheduleDryRun(rec);
        scheduleLint(rec);
        scheduleAutoApply(rec);
      });
      records.set(key, rec);
    }
    rec.epoch = atEpoch;
    // Two byte-identical inline SASS applies are one record; the serve names the node.
    const moved = rec.basePatch !== basePatch;
    rec.basePatch = basePatch;
    latest.set(docKey, key);
    if (keep && S.current === rec) {
      if (moved) { paintBase(); paintControls(); }
    } else {
      installRecord(rec);
    }
    return rec;
  }

  // The background half of a prefetched open; any newer load supersedes it. A moved
  // base under an untouched draft loads with a note; under a typed draft the draft
  // stays, Apply will refuse, and `reload on the new base` copies the typing to the
  // clipboard. No answer: the prefetched view stays with a warning. Apply re-checks.
  async function revalidate(rec, want) {
    const tok = LOADS.now();
    const t = await Panes.httpPost("api/sass_textedit",
      dumpBody(want.name, want.fn, want.spans));     // never throws
    if (!tok.live() || want.name !== S.NAME || want.fn !== S.FUNC ||
        want.atEpoch !== S.epoch) return;               // superseded
    const out = t && t.json;
    const sha = out && out.ok === true && typeof out.base_sha256 === "string" &&
      /^[0-9a-f]{64}$/.test(out.base_sha256) ? out.base_sha256 : null;
    if (!sha) {
      const why = (out && out.error) ||
        (t && t.sent ? `HTTP ${t.status || "?"}` : "no answer from the serve");
      rec.baseWarn = `Could not confirm this listing's base with the serve (${why}); ` +
        "it was fetched when the kernel was shown. Apply re-checks the base and " +
        "refuses a moved one.";
      if (S.current === rec) paintBaseWarn(rec);
      return;
    }
    if (sha === rec.baseSha) {
      rec.stale = null;
      if (rec.baseWarn) { rec.baseWarn = ""; if (S.current === rec) installRecord(rec); }
      return;
    }
    const dirty = rec.draft.getValue() !== rec.original.getValue();
    if (dirty && S.current === rec) {
      rec.baseWarn = "The kernel's base changed since this listing was fetched: " +
        "Apply will refuse this draft. “reload on the new base” loads it and " +
        "copies your draft to the clipboard.";
      rec.stale = { t, want: Object.assign({}, want) };
      paintBaseWarn(rec);
      return;
    }
    moveNote = "The kernel's base changed since it was shown; the editor edits the new one. ";
    if (!landDump(t, Object.assign({}, want, { tok, keep: true }))) moveNote = "";
  }

  function paintBaseWarn(rec) {
    if (S.current !== rec) return;
    if (rec.baseWarn) setStatus(rec.baseWarn, "bad");
    paintRebase();
  }

  function paintRebase() {
    const b = $("smeRebase");
    if (!b) return;
    const pressed = document.activeElement === b;
    b.hidden = !(S.current && S.current.stale);
    if (pressed && b.hidden) KFocus.rest($("sassEditStrip"));
  }

  // The typed draft goes to the clipboard (best effort; its record keeps it too).
  async function rebase() {
    const rec = S.current, sb = rec && rec.stale;
    if (!sb || S.busy) return;
    // KChrome.copyText falls back to a selection copy where the async clipboard is refused (off loopback)
    const copied = await KChrome.copyText(rec.draft.getValue());
    if (rec.stale !== sb || S.current !== rec) return;
    const warn = rec.baseWarn;
    rec.stale = null;
    rec.baseWarn = "";
    moveNote = copied
      ? "Loaded the new base; your draft of the old one is on the clipboard. "
      : "Loaded the new base; your draft of the old one stays with that base. ";
    if (!landDump(sb.t, Object.assign({}, sb.want, { tok: LOADS.now() }))) {
      moveNote = "";
      rec.stale = sb;
      rec.baseWarn = warn;
      paintBaseWarn(rec);
    }
  }

  // Prefetch the dump of the kernel on screen so an open installs at once. It leaves
  // in the task that selects the function, ahead of the pane requests that queue on the
  // kernel's lane (a function over PREFETCH_IDLE_ROWS waits for an idle page instead).
  // X-KScope-Prefetch keeps it from warming the kernel's edit lane.
  function sassPaneShown() {
    const lay = Panes && Panes.layout ? Panes.layout() : null;
    const rows = lay && Array.isArray(lay.panes) ? lay.panes : null;
    if (!rows) return true;      // no layout API: assume shown
    const row = rows.find(p => p && p.id === "sass");
    return row ? !!row.visible : true;
  }

  function takePrefetch(want) {
    const p = prefetchMatches(prefetch, want) ? prefetch : null;
    if (p) prefetch = null;
    return p;
  }

  // Abort a prefetch still on its way: flipping through N kernels must not hold
  // the browser's connections. The serve drops a dump whose client is gone
  // (serve/__init__.py _client_gone).
  function abortPrefetch() {
    const p = prefetch;
    prefetch = null;
    if (p && !p.t) { try { p.ctl.abort(); } catch (e) { /* gone */ } }
  }

  // A function longer than this is prefetched once the page is idle instead: its dump holds the serve for seconds
  // (4.3 s at 108k rows), so the reads and paints that follow a build go first, and every check below runs when it
  // leaves. Its rows are read from the artifact on screen when the prefetch is asked for.
  const PREFETCH_IDLE_ROWS = 20000;
  function rowsOnScreen(fn) {
    const a = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
    const f = a && a.data && a.data.functions && a.data.functions[fn];
    return f && Array.isArray(f.split_insns) ? f.split_insns.length : 0;
  }
  let prefetchRetry = null, prefetchIdle = false;
  function schedulePrefetch() {
    if (rowsOnScreen(S.FUNC) <= PREFETCH_IDLE_ROWS) return prefetchNow();
    if (prefetchIdle) return;
    prefetchIdle = true;
    const run = () => { prefetchIdle = false; prefetchNow(); };
    if (typeof requestIdleCallback === "function") requestIdleCallback(run, { timeout: 2000 });
    else setTimeout(run, 0);
  }
  function prefetchNow() {
    if (compilerOnly() || window.AppLive?.prePatchOnScreen?.()) return;
    if (S.openRequested || !S.FUNC || !S.NAME || !LIVE || !Panes.allowRun()) return;
    // The serve refuses every edit op until the verified artifact lands; its paint asks again.
    if (window.AppLive && AppLive.isPreVerify && AppLive.isPreVerify()) return;
    // A build in flight: the phased gate refuses edit ops (a 409 on every inline-SASS build).
    if (window.LiveEdit && LiveEdit.isBusy && LiveEdit.isBusy()) {
      // A build landing while another kernel is shown repaints nothing here, so ask again after it.
      clearTimeout(prefetchRetry);
      prefetchRetry = setTimeout(schedulePrefetch, 2000);
      return;
    }
    // A patch on its way replaces the listing this would read, and its landing leaves no repaint that asks again.
    if (window.LiveEdit && LiveEdit.inlineSassBusy && LiveEdit.inlineSassBusy()) {
      clearTimeout(prefetchRetry);
      prefetchRetry = setTimeout(schedulePrefetch, 300);
      return;
    }
    // Patches or status: the serve advertises the same edit capabilities in both.
    const caps = S.PATCHES || API().sass_textedit;
    if (!caps || caps.sass_textedit_available !== true) return;
    if (S.PATCHES && !editable()) return;
    if (!sassPaneShown()) return;
    const fn = S.FUNC, name = S.NAME, atEpoch = S.epoch;
    const spans = !!(S.showCtrl && caps.sass_textedit_ctrl === true);
    const docKey = `${FILE}::${fn}${spans ? "::ctrl" : ""}`;
    const newest = latest.get(docKey);
    const known = newest && records.get(newest);
    if (known && known.epoch === atEpoch) return;
    if (prefetchMatches(prefetch, { docKey, name, epoch: atEpoch })) return;
    abortPrefetch();                  // another document's: stale
    const p = { docKey, name, epoch: atEpoch, t: null, promise: null,
                ctl: new AbortController() };
    p.promise = Panes.httpPost("api/sass_textedit", dumpBody(name, fn, spans), {
      headers: { "Content-Type": "application/json", "X-KScope-Prefetch": "1" },
      signal: p.ctl.signal,
    }).then(t => { p.t = t; return t; }, () => null);
    prefetch = p;
  }

  // The whole draft is replaced as one undo step of its own.
  let replacing = false;          // the draft's change listener: not a user edit
  function replaceDraft(model, text) {
    if (model.pushStackElement) model.pushStackElement();
    replacing = true;
    try {
      model.pushEditOperations([], [{ range: model.getFullModelRange(), text }], () => null);
    } finally { replacing = false; }
    if (model.pushStackElement) model.pushStackElement();
  }
  // A reset keeps the replaced draft on the record for Undo; null when the draft already is the base.
  function resetDraftIn(rec) {
    const prior = rec.draft.getValue();
    const base = rec.original.getValue();
    if (prior === base) return null;
    replaceDraft(rec.draft, base);
    rec.resetFrom = prior;
    return `Draft reset to ${baseWords(rec)}.`;
  }
  function undoResetIn(rec) {
    if (!rec || rec.resetFrom == null) return null;
    const prior = rec.resetFrom;
    rec.resetFrom = null;
    replaceDraft(rec.draft, prior);
    return "Reset undone: your draft is back (not applied).";
  }
  function resetDraft() {
    if (!S.current || S.busy) return;
    const said = resetDraftIn(S.current);
    if (said == null) {
      setStatus(`Nothing to reset: the draft matches ${baseWords(S.current)}.`, "");
      return;
    }
    setStatus(said, "");
    statusUndo = true;           // after setStatus, which retires it
    paintStatus();
  }
  // The restored draft is an edit like any other: its change listener's line replaces the reset's.
  function undoReset() {
    if (!S.current || S.busy) return;
    const said = undoResetIn(S.current);
    // A listener that kept its own line left the reset's words up.
    if (said != null && statusUndo) setStatus(said, "busy");
  }

  // A serve that answered a dry-run with a real apply mutated the artifact: kill the feature, record the patch.
  function unexpectedApply(out, rec, text) {
    S.dryOff = true;
    cancelDryRun();
    clearGhosts();
    const pid = out.active_patch != null ? out.active_patch : out.patch_id;
    if (rec && rec === S.current) recordApplied(rec, text, out);
    if (window.SassEdit && SassEdit.historyChanged) SassEdit.historyChanged(out);
    S.dryNote = "";
    S.dryTitle = "";
    S.dryKind = "";
    setStatus(`This server executed the vsass DRY-RUN as a real apply` +
      (pid != null ? ` (now active p${pid})` : "") +
      " — preview disabled; check SASS history and Undo if unwanted.", "bad");
    if (window.AppLive && AppLive.refreshActiveSass)
      AppLive.refreshActiveSass({ name: S.NAME, target: out });
  }

  let benchHeld = null;           // a decoration read the verify upgrade held, asked again on kscope:ledger-ready
  if (typeof document !== "undefined" && document.addEventListener)
    document.addEventListener("kscope:ledger-ready", (e) => {
      const h = benchHeld;
      if (!h || !e || !e.detail || e.detail.name !== h.name) return;
      benchHeld = null;
      if (benchAccepts(h.sent, { gen: BENCH.now(), name: S.NAME, epoch: S.epoch, rec: S.current }))
        benchDelta(h.name, h.fn, h.atEpoch, h.rec);
    });
  async function benchDelta(name, fn, atEpoch, rec) {
    const sent = { gen: BENCH.now(), name, epoch: atEpoch, rec };
    // The ledger is decoration: an older or unreachable serve stays silent.
    // a read the verify upgrade holds (Panes.benchLedger) answers pending, never ok: decoration skipped
    const t = await Panes.benchLedger({ name, function: fn });
    // an older Apply's reply, held or not, never stands in for the current one (it overwrote benchHeld)
    if (!benchAccepts(sent, { gen: BENCH.now(), name: S.NAME, epoch: S.epoch, rec: S.current }))
      return;
    if (t.pending) { benchHeld = { name, fn, atEpoch, rec, sent }; return; }
    if (!t.ok) return;
    const out = t.json;
    const note = formatLedgerDelta(out);
    if (!note) return;
    benchNote = note;
    benchTitle = "bench ledger: median of the latest patched run vs the " +
      "original-compile baseline (same dispatch, same GPU)";
    paintStatus();
  }

  // An Apply's request for `text` on `rec`, and the after-Apply verb that rides it (ranPending) or follows it.
  function applyRequest(rec, name, fn, text) {
    const body = { name, function: fn, text, base_sha256: rec.baseSha };
    // The mode travels only on a serve that advertises it; `auto` is the server default.
    if (ctrlCapable() && S.ctrlMode !== "auto") body.ctrl = { mode: S.ctrlMode };
    // With `run` or `time` after-apply and the seam advertised, the apply carries the
    // launch bag and the server runs it in parallel with its oracle gate. A `ref`
    // compare cannot ride it. An imported kernel runs only by replaying a stored launch. On Your Modal GPU the apply
    // goes alone and the run follows it (fireAfterApply), because only the relayed ops run there.
    const impModes = importAfterModes();
    const armedMode = impModes && impModes.indexOf(S.afterApply) < 0 ? "" : S.afterApply;
    const armed = armedMode === "run" || armedMode === "time";
    let ranPending = false;
    // A compare the chooser cannot use now never rides alone: the run follows the Apply and is refused there in
    // #lxCmpWarn's words (fireAfterApply). Nor does one against a pin the page has not read yet, which would ride
    // with no compare at all: it follows the Apply too, and waits there for the read.
    const timed = { timed: armedMode === "time" };
    if (armed && S.PATCHES && S.PATCHES.sass_textedit_pending_run === true && !window.KboxLink?.view?.().on &&
        window.LaunchPanel && window.SassEdit && SassEdit.pendingRunParams &&
        !LaunchPanel.blocked("run") &&
        !(LaunchPanel.comparePinUnread && LaunchPanel.comparePinUnread(timed)) &&
        !(LaunchPanel.compareRefusal && LaunchPanel.compareRefusal(timed))) {
      let runBody = null;
      try {
        runBody = SassEdit.pendingRunParams(LaunchPanel.paramsOf("run", { timed: armedMode === "time" }));
      } catch (e) { runBody = null; }
      if (runBody && !runBody.ref) { body.run = runBody; ranPending = true; }
    }
    return { rec, body, armedMode, ranPending };
  }

  // Record rec's draft `text` as applied by the passing apply reply `out`: as which patch, and with which bytes.
  function recordApplied(rec, text, out) {
    rec.appliedText = text;
    rec.appliedPatch = out.active_patch != null ? out.active_patch : out.patch_id;
    rec.appliedSha = out.cubin_sha256;
    rec.appliedVerdict = out.verdict;
  }

  // opts.auto: the idle timer's Apply. opts.again: a press of Apply anyway (offerForce), which sends the request the
  // hazard gate refused, as it was, once more with sched_force; only that press ever sends sched_force.
  async function apply(opts) {
    const auto = !!(opts && opts.auto), again = (opts && opts.again) || null;
    dropForce();                  // any Apply, the press of Apply anyway too, ends the offer
    // the offer goes with an edit or another record (offerForce), but a press already on its way says why it sent
    // nothing rather than vanish
    const presetMoved = "the saved preset changed after that refusal";
    const unsent = !again ? "" : !S.current || again.rec !== S.current ? "the editor shows another draft now"
      : S.busy ? "the editor is still applying another change"
      : !editable() ? "this kernel cannot be edited here now"
      : again.body.text !== S.current.draft.getValue() ? "the draft changed after that refusal"
      : again.seen !== S.schedSeen ? presetMoved : "";
    if (unsent) {
      setStatus(`Apply anyway not sent: ${unsent}.`, "bad");
      return;
    }
    if (!S.current || S.busy || !editable()) return;
    const rec = S.current, name = S.NAME, fn = rec.fn, atEpoch = S.epoch;
    const text = rec.draft.getValue();
    if (!text.trim()) {
      setStatus("Draft is empty; refusing to Apply.", "bad");
      return;
    }
    if (text === rec.original.getValue()) {
      setStatus(`No changes: draft matches ${baseWords(rec)}.`, "");
      return;
    }
    if (auto && rec.appliedText != null && text === rec.appliedText) return;
    S.progressStartedAt = performance.now(); S.busy = true;
    cancelDryRun();               // never a preview round-trip during an apply
    cancelAutoApply();
    clearDraftNotes(true);        // the notes about the applied patch stay until a new patch lands
    paintControls();
    const sent = again || applyRequest(rec, name, fn, text);
    // A word trial is one explicit save. Drop both kinds of automatic run,
    // the launch inside the apply and the action after its reply.
    const exact = again && again.exact;
    const body = exact ? { name, function: fn, text, base_sha256: again.body.base_sha256,
      ctrl: { mode: "manual" }, force_words: true }
      : again ? { ...again.body, sched_force: true } : sent.body;
    const { armedMode, ranPending } = exact ? { armedMode: "", ranPending: false } : sent;
    setStatus((auto ? "Auto-apply: " : "") + (again ? "applying the edit anyway…" : ranPending
      ? "applying + dispatching auto-run…"
      : "applying the edit…"),
      "busy");
    // a scheduling preset picked just before Apply lands first, so the reply names the preset the strip shows; a save
    // that failed leaves which preset the serve holds unknown until a read lands, so nothing is sent before that
    if (S.schedSaving) await S.schedSaving;
    // a press made while the strip's save was out: the preset it lands changes what the refused request would run
    if (again && again.seen !== S.schedSeen) {
      S.busy = false;
      paintControls();
      setStatus(`Apply anyway not sent: ${presetMoved}.`, "bad");
      return;
    }
    if (S.schedUnsure) {
      S.busy = false;
      paintControls();
      setStatus(schedUnsentLine(S.schedUnsure.pick, S.schedUnsure.error, auto), "bad");
      refreshSched();
      return;
    }
    // the serve judges this request under the preset it stores when the request arrives, so after a change the page
    // sees from here on (Settings stays usable meanwhile, and the read below) it cannot tell which preset judged it,
    // and the refusal offers no Apply anyway
    const seen = S.schedSeen;
    const t = await Panes.httpPost("api/sass_textedit", body);
    const status = t.status, out = t.json;
    // the reply ran the serve's preset, which another tab or browser may have changed since the last read
    refreshSched();
    const applied = !!(out && out.ok && out.op === "apply");
    if (name !== S.NAME || atEpoch !== S.epoch || rec !== S.current) {
      // The record's draft is applied as this patch even when a reload or a switch overtook the reply. Recording it
      // keeps the idle timer from applying that text again, and lets the record show a forced patch's label and
      // banner once a read names that patch active (forcedOn); an install still calls an ordinary applied draft
      // unapplied.
      if (applied) recordApplied(rec, text, out);
      if (applied && name === S.NAME) {
        // The page cannot tell whether this apply came before or after what a read of the patches already told it
        // (another tab's Undo or rebuild), so the reply sets no forced state: it only ends one for another patch, or
        // for other bytes under its id, as the next applied patch does. It counts as a history move, so a read sent
        // before it changes nothing, and a read sent from here, which the serve answers after the apply's own write,
        // decides from the serve's record (followForced).
        followForced(rec.appliedPatch, { sha256: rec.appliedSha });
        S.historyMoves++;
        readCapsAgain();
      }
      S.busy = false;
      paintControls();
      // a reload or another kernel that came meanwhile loaded nothing while the Apply was out (loadFunction): load now
      if (!S.current && S.openRequested && S.FUNC) loadFunction(S.FUNC);
      return;
    }
    if (!applied) {
      S.busy = false;
      paintControls();
      const why = refusalWords((out && out.error) || `HTTP ${status || "?"}`, refusalGutter(text));
      const who = auto ? "Auto-apply refused" : "Apply refused";
      // the hazard gate would write these findings with sched_force: offered beside the refusal; after a press of
      // Apply anyway, offered again only when the serve was busy. A preset change seen since the request went
      // withdraws it, as the page cannot tell which preset judged the request.
      const schedOffer = forceOffered(out, !!again);
      const words = schedOffer ? !!exact : !exact && out && out.force_words_available === true;
      const offer = schedOffer || words;
      const withdrawn = offer && seen !== S.schedSeen;
      // The listing's base moved: the next open asks the serve again.
      if (out && (out.stage === "stale" || out.code === "inline_sass_twin")) forgetLatest();
      // A run beside a rejected apply shows the badge and reason, never its numbers.
      if (out && out.run && window.SassEdit && SassEdit.renderPendingRun) {
        SassEdit.renderPendingRun(out.run,
          { invalidated: !out.ok, verb: armedMode, reason: refusalWords(out.error, refusalGutter(text)), fn });
        setStatus(`${who}: ${why} · auto-run result invalidated`,
                  "bad", why);
      } else if (busyBehindPresets(out, name, S.presetsAsking)) {
        // it waited out the kernel's lane while this page's other-presets check of it had not answered; nothing is
        // sent again by itself, and the serve's own words stay in the tip
        setStatus(presetsBusyLine(auto, !!again), "bad", why);
      } else {
        // No patch was saved (an import's own check or a verdict may have been stored); the timer waits for the next
        // draft change. The line never names Apply anyway, since a read of the stored preset can withdraw the offer
        // under it (sasseditui.js). A same_as_base refusal's counts and hint follow its error.
        const tail = auto ? " · no patch saved; edit to retry" : again && offer ? " · no patch saved" : "";
        const detail = refusalDetail(out);
        setStatus(`${who}: ${why}${detail}${tail}`, "bad", why + detail);
      }
      if (withdrawn) withdrawForce();
      else if (offer) offerForce({ ...sent, seen, exact: words });
      else if (exact && out?.code === "force_words_oracle") offerTrialDraft(sent, out);
      else offerBase(out);
      return;
    }
    recordApplied(rec, text, out);
    clearPatchNotes();            // about the patch before this one: a late answer to its ask now shows nowhere
    // Keep the warning with these bytes even when an ordinary apply reproduced them.
    const unverified = forcedLabel(out);
    S.forced = unverified ? { patch: rec.appliedPatch, reply: out } : null;
    if (window.SassEdit && SassEdit.historyChanged)
      SassEdit.historyChanged(out);
    const refreshed = window.AppLive && AppLive.refreshActiveSass
      ? await AppLive.refreshActiveSass({ name, target: out })
      : { ok: false, error: "active-pane refresh hook unavailable" };
    S.busy = false;
    paintControls();
    // only bytes the kernel already held are the original again; for them the reply names their existing version,
    // and none was saved
    const active = rec.appliedPatch ? `active p${rec.appliedPatch}` : "the original is active";
    // The line can be clipped. Put changed or ignored controls ahead of the schedule and
    // keep PASS for an ordinary apply that honored the written spans.
    const changes = changedPinLines(out), controls = ctrlSummary(out, changes);
    const differs = changes.length || out.spans_ignored;
    const result = unverified || differs ? "" : "PASS · ";
    const sched = `${auto ? (differs ? "auto-apply · " : "auto-apply ") : ""}${result}${active}` +
      `${inlineBase(rec) && rec.appliedPatch ? ` on p${rec.basePatch}` : ""}` +
      (differs ? controls : "") +
      `${out.reused ? " · the same bytes as before, no new version" : ""} · ${editCounts(out)} · ` + scheduleSummary(out);
    const base = differs ? sched : sched + controls;
    const sv = out.sched_verify;
    // Only findings the edit introduced are bad; baseline rows were in the input cubin.
    const svBad = sv && sv.ok === true && sv.summary && sv.summary.verdict !== "ok" &&
      !(Number.isInteger(sv.new_findings) && sv.new_findings === 0);
    // A hazard gate warning (a finding it could not verify) is never a green PASS.
    const hw = Array.isArray(out.hazard_warnings) ? out.hazard_warnings : [];
    const own = acceptedPairs(out);
    const details = hw.length ? hw.join("\n") : own.length
      ? "accepted as the compiler's own, at ptxas's spacing, not proven by the verifier:\n" + own.join("\n") : "";
    const hwNote = hw.length
      ? ` · WARNING: ${hw[0]}` + (hw.length > 1 ? ` (+${hw.length - 1} more)` : "") : "";
    setStatus((refreshed && refreshed.ok
      ? `${base} · SASS/flow panes refreshed exactly`
      : `${base} · active pane refresh failed: ${(refreshed && refreshed.error) || "unknown"}`) +
      hwNote,
      unverified || svBad || hw.length ? "bad" : (refreshed && refreshed.ok ? "ok" : "bad"),
      // The line names the first changed pin. Its title includes every changed pin.
      [changes.join("\n"), details].filter(Boolean).join("\n") || undefined,
      { reply: out, at: sched.length });
    paintForced();
    if (sv && sv.ok === true && Array.isArray(sv.rows) && sv.rows.length && rec === S.current) {
      // pins/manual: the advisory floor check on pinned words, painted like a check report.
      // a serve that names the check's preset also answers the other presets' ask about this patch
      const presets = typeof sv.preset === "string" && typeof out.cubin_sha256 === "string"
        ? { name, fn: out.function || fn, sha: out.cubin_sha256, ran: sv.preset } : null;
      paintCheck(rec, { rows: sv.rows, summary: sv.summary, barriers: sv.barriers || [],
                        advisory: true, presets });
    }
    if (out.vsass && rec === S.current) {
      paintGhosts(ghostMapping(out.vsass));
      paintRenamed(out, { applied: true });
    }
    benchDelta(name, fn, atEpoch, rec);          // appends when a ledger exists
    if (out.run && window.SassEdit && SassEdit.renderPendingRun) {
      SassEdit.renderPendingRun(out.run, {
        invalidated: !out.ok, reason: out.error, fn, verb: armedMode,
        topId: rec.appliedPatch });
    } else if (armedMode && !ranPending) {
      // Without the seam, for `ref` and other verbs, the fire comes after the apply returns.
      fireAfterApply(armedMode);
    }
  }

  // As liveedit.js fireArmed: the launch pane's bag and refusals; a blocked verb is a status-line fact.
  async function fireAfterApply(mode) {
    if (AFTER_MODES.indexOf(mode) < 0 || !mode) return;
    if (!window.LaunchPanel || !window.SassEdit) return;
    const verb = mode === "time" ? "run" : mode;
    const timed = { timed: mode === "time" };
    // A Run or Perf against a pin the page has not read yet waits for the read, as a press and an armed run do, so its
    // compare is decided on the pin rather than dropped. Another kernel, a reload, another Apply or a move through the
    // patch history (an Undo to a patch on the same base changes neither the record nor its applied patch, but the run
    // fires the stack's top) meanwhile ends it.
    if (verb === "run" && LaunchPanel.comparePinUnread && LaunchPanel.comparePinUnread(timed) &&
        window.RefCompare && RefCompare.whenKnown) {
      const name = S.NAME, epoch = S.epoch, rec = S.current, patch = rec && rec.appliedPatch, moves = S.historyMoves;
      const moved = () => name !== S.NAME || epoch !== S.epoch || rec !== S.current ||
        (rec && rec.appliedPatch) !== patch || moves !== S.historyMoves;
      const known = await RefCompare.whenKnown(60000, moved);
      if (moved()) return;
      if (!known) {
        S.dryNote = ` · after apply: ${mode} skipped — the reference pin was not read in time`;
        S.dryKind = "bad"; S.dryTitle = "";
        paintStatus();
        return;
      }
    }
    const blocked = LaunchPanel.blocked ? LaunchPanel.blocked(verb) : "";
    if (blocked) {
      S.dryNote = ` · after apply: ${mode} skipped — needs ${blocked}`;
      S.dryKind = "bad"; S.dryTitle = "needs " + blocked;
      paintStatus();
      return;
    }
    // a Run or Perf refuses a compare its chooser cannot use now, as a press does, never running alone in silence, and
    // #lxCmpWarn's Run alone then repeats this verb
    const cmpWhy = verb === "run" && LaunchPanel.compareRefusal ? LaunchPanel.compareRefusal(timed) : "";
    if (cmpWhy) {
      S.dryNote = ` · after apply: ${mode} skipped — ${cmpWhy}`;
      S.dryKind = "bad"; S.dryTitle = cmpWhy;
      paintStatus();
      if (LaunchPanel.noteCompareRefused) LaunchPanel.noteCompareRefused(timed);
      return;
    }
    let bag;
    try {
      bag = { launch: LaunchPanel.paramsOf(verb,
        mode === "time" ? { timed: true } : mode === "run" ? { timed: false } : null) };
    } catch (e) {
      S.dryNote = ` · after apply: ${mode} skipped — ${e.message || e}`;
      S.dryKind = "bad"; S.dryTitle = "";
      paintStatus();
      return;
    }
    try {
      if (verb === "run" && SassEdit.runCompare) SassEdit.runCompare(bag);
      else if (verb === "ktime" && SassEdit.runKtime) {
        // As an automatic capture (livearmed.js): the capture holds the launch row, so the busy line asks the server
        // for its stage ("waiting for a GPU slot"), which the Warp timeline tab no longer polls for itself.
        const release = LaunchPanel.holdBusy ? LaunchPanel.holdBusy("after apply · ktime",
          { verb: "ktime", name: S.NAME || null }) : undefined;     // the name matches the server's pending row
        if (release === null) {
          S.dryNote = " · after apply: ktime skipped — another operation from the Execution pane is still running";
          S.dryKind = "bad"; S.dryTitle = "";
          paintStatus();
          return;
        }
        Promise.resolve(SassEdit.runKtime(bag)).finally(() => { if (release) release(); });
      }
      else if (verb === "profile" && SassEdit.runProfile) SassEdit.runProfile(bag);
    } catch (e) {
    }
  }

  // The timer only calls apply(); everything that makes an apply wrong is re-checked when it fires.
  function cancelAutoApply() {
    if (autoTimer) clearTimeout(autoTimer);
    autoTimer = null;
  }

  function autoApplyWanted(rec) {
    if (!S.autoApply || !rec || rec !== S.current || S.busy || !editable()) return false;
    if (!paneOpen()) return false;
    const text = rec.draft.getValue();
    if (!text.trim() || text === rec.original.getValue()) return false;
    if (rec.appliedText != null && text === rec.appliedText) return false;
    // Text put back from a draft is never applied by itself; only a later edit re-arms.
    if (rec.heldText != null && text === rec.heldText) return false;
    return true;
  }

  // A saved draft goes back only into a clean editor on that function.
  function putDraft(fn, text) {
    if (!S.current || S.current.fn !== fn || typeof text !== "string" || !editable()) return false;
    if (S.current.draft.getValue() !== S.current.original.getValue()) return false;
    S.current.heldText = text;
    S.current.draft.setValue(text);
    cancelAutoApply();
    return true;
  }

  // The idle apply never fires over a row the lint marked, and waits for a check in
  // flight; the lint's completion re-asks (autoApplyAfterLint).
  let autoWaitingLint = false;
  function lintBlocksApply(rec) {
    if (!S.lintOn || !lintCapable()) return "";
    const st = lintStatus(rec);
    // A known-bad row holds even if the checker has since gone away. The count is said once: by the lint's own slot
    // after this text ("auto-apply held · lint: 2 rows do not assemble"), or here when that slot says it is unavailable.
    if (st.errors) return S.lintUnavailable
      ? `held: ${st.errors} row${st.errors === 1 ? "" : "s"} do${st.errors === 1 ? "es" : ""} not assemble` : "held";
    if (S.lintUnavailable) return "";        // the check cannot run: Apply is the authority
    if (st.unchecked || S.lintBusy || S.lintTimer) return "waiting for the lint";
    return "";
  }

  function scheduleAutoApply(rec) {
    cancelAutoApply();
    autoWaitingLint = false;
    if (!autoApplyWanted(rec)) return;
    const text = rec.draft.getValue();
    autoTimer = setTimeout(() => {
      autoTimer = null;
      if (!autoApplyWanted(rec)) return;
      if (rec.draft.getValue() !== text) return; // moved: a newer timer owns it
      const why = lintBlocksApply(rec);
      if (why) {
        autoWaitingLint = true;                  // the lint's completion re-asks
        setStatus(`auto-apply ${why}`, why.startsWith("held") ? "bad" : "busy");
        return;
      }
      apply({ auto: true });
    }, Math.max(500, S.autoSecs * 1000));
  }

  function autoApplyAfterLint(rec) {
    if (!autoWaitingLint || rec !== S.current) return;
    if (!autoApplyWanted(rec)) { autoWaitingLint = false; return; }
    const why = lintBlocksApply(rec);
    if (why) { setStatus(`auto-apply ${why}`, why.startsWith("held") ? "bad" : "busy"); return; }
    autoWaitingLint = false;
    apply({ auto: true });
  }

  Object.assign(S, { lintTimer: null, lintBusy: false, lintCol: null });
  S.lintUnavailable = "";             // the serve's fail-closed words, or ""

  // editRow({artifact?, fn, addr, text, expect?, base_sha256?, from?}) puts `text`
  // in the draft row whose origin is [addr] as one undoable edit; Apply stays the
  // gate. It refuses, leaving the draft as it was, for another kernel or build (also
  // when the page moved to another kernel or function while it waited), a missing
  // row, or a compile row that does not read `expect` (a stale listing).
  let atlasCol = null, atlasColEditor = null;
  async function editRow(o) {
    o = o || {};
    const refuse = (reason) => ({ ok: false, reason });
    const reason = compilerOnly();
    if (reason) return refuse(reason);
    const addr = Number(o.addr), fn = o.fn || null;
    const text = String(o.text == null ? "" : o.text).trim();
    if (!text || /[\r\n]/.test(text)) return refuse("There is no line to write.");
    if (!Number.isInteger(addr) || addr < 0) return refuse("This row has no address in the listing, so the draft has no place for it.");
    const otherKernel = "This row belongs to another kernel; reopen it from the listing.";
    const otherFunction = "This row belongs to another function; reopen it from the listing.";
    if (o.artifact != null && String(o.artifact) !== String(S.NAME || "")) return refuse(otherKernel);
    if (!fn || fn !== S.FUNC) return refuse(otherFunction);
    // The waits below can outlast a switch to another kernel or function, and currentCaps follows a read that a
    // switch dropped into the new kernel's read, so after each wait the row goes only where it was sent.
    const name = S.NAME;
    const elsewhere = () => (S.NAME !== name ? otherKernel : fn !== S.FUNC ? otherFunction : "");
    if (!API()) await Panes.probeStatus();
    // during a reload of the kernel this waits for the reload's own read of the patches
    if (API() && LIVE && !S.PATCHES) await currentCaps();
    if (elsewhere()) return refuse(elsewhere());
    if (!editable()) {
      return refuse("SASS editing is not available here: " + ((S.PATCHES && S.PATCHES.sass_textedit_unavailable_why) ||
        (!API() ? "no live serve" : Panes.preview() ? (window.KLine && KLine.on() ? LINE_PRESS
          : window.KPreview && KPreview.byInvite() ? INVITE_PRESS : PREVIEW_PRESS)
          : !Panes.allowRun() ? "the serve is view-only" : !LIVE ? "this artifact is read-only"
          // a read of the patches that failed, or an early view that reads none yet
          : !S.PATCHES ? "the serve has not told this page whether this kernel can be edited"
          : "no editable cubin")) + ".");
    }
    if (S.busy) return refuse("The SASS editor is applying a change; try again when it finishes.");
    setEditMode(true);
    Panes.setPaneVisible("sass", true);
    if (!S.ready && window.monaco) boot();
    if (!S.ready) return refuse("The SASS editor is still loading; try again in a moment.");
    if (!S.current || S.current.fn !== fn || S.current.epoch !== S.epoch) await loadFunction(fn);
    if (elsewhere()) return refuse(elsewhere());
    if (!S.current || S.current.fn !== fn) return refuse("The SASS editor could not load " + fn + ".");
    const rec = S.current;
    if (o.base_sha256 && rec.baseSha !== o.base_sha256)
      return refuse("This row belongs to another build; reopen it from the listing.");
    const hexAddr = "0x" + addr.toString(16);
    const at = findDraftRow(rec.draft.getLinesContent(), addr);
    if (at < 0) return refuse(`Row ${hexAddr} is not in the draft (deleted there?).`);
    if (o.expect != null) {
      const oi = findDraftRow(rec.original.getLinesContent(), addr);
      const was = oi >= 0 ? splitDraftRow(rec.original.getLineContent(oi + 1)).instr : null;
      if (was == null || normRow(was) !== normRow(o.expect))
        return refuse(`Row ${hexAddr} of this build reads “${was == null ? "nothing" : was}”, not “${o.expect}”; reopen it from the listing.`);
    }
    const n = at + 1, line = rec.draft.getLineContent(n);
    const next = spliceDraftRow(line, text);
    if (next == null) return refuse("The new line is not one SASS instruction.");
    if (next !== line) {
      rec.draft.pushStackElement();
      rec.draft.pushEditOperations([], [{ range: new S.MO.Range(n, 1, n, rec.draft.getLineMaxColumn(n)), text: next }], () => null);
      rec.draft.pushStackElement();
    }
    const ed = edEditor();
    if (ed) {
      if (atlasColEditor !== ed) { if (atlasCol) atlasCol.clear(); atlasCol = ed.createDecorationsCollection([]); atlasColEditor = ed; }
      const from = String(o.from || "the ISA Atlas");
      atlasCol.set([{ range: new S.MO.Range(n, 1, n, rec.draft.getLineMaxColumn(n)), options: {
        description: "sme-from-atlas", stickiness: 1,
        after: { content: "  ◂ " + from, inlineClassName: "sme-from-atlas" },
        hoverMessage: { value: "From " + from + (o.expect != null ? "; the compile had `" + String(o.expect).replace(/`/g, "'") + "`" : "") },
      } }]);
      ed.revealLineInCenter(n);
      ed.setPosition({ lineNumber: n, column: 1 });
    }
    return { ok: true, line: next, n };
  }

  Object.assign(T, { $, CAPS_DROPPED, apply, autoApplyAfterLint, cancelAutoApply, checkCapable, clearDryNote,
    clearRenamed, ctrlCapable, edEditor, editable, esc, gutterTexts, importAfterModes, lineNumberFn,
    lintCapable, loadFunction, offerForce, paintLineNumbers, paintStatus, paneOpen, rebase, refreshCaps, refusalGutter,
    scheduleAutoApply, setStatus, unexpectedApply, withdrawForce });
  // node requires this file alone; a page loaded the parts before it.
  if (typeof SassEditorParts === "undefined") ["./sasseditui.js", "./sasseditchecks.js"].forEach((f) => require(f));
  Object.assign(T, SassEditorParts.ui(S, T));
  Object.assign(T, SassEditorParts.checks(S, T));
  const { boot, bootPlain, cancelDryRun, cancelLint, clearCheck, clearGhosts, clearPresets, ensureControls, refreshSched,
    lintCache, lintStatus, paintCheck, paintControls, paintGhosts, paintRenamed, runCheck,
    scheduleDryRun, scheduleLint } = T;
  const TESTAPI = {
    splitDraftRow, findDraftRow, spliceDraftRow, normRow, refusalWords,
    hasVsassSyntax, mayNameRegister, dryCapable, capsFresh, vregScanner, stripComments,
    lineNumberTexts,
    scanLineVregs, ghostDecorations, ghostMapping,
    occupancyText, occupancyTitle, preciseChip,
    renamedRows, renamedCount, renamedListRows, renamedSummaryLine, renamedNote,
    formatDryRun, dryRunAccepts, dryRunSuccess, looksApplied,
    dryUnsupportedRefusal, ledgerMs, benchAccepts,
    isPatchedEntry, formatLedgerDelta, GHOST_CLS, GHOST_LIMIT, DRY_DEBOUNCE_MS,
    CAPS_MAX_AGE_MS,
    ctrlSpanAt, parseCtrlSpan, describeCtrlSpan, rowLineNumbers,
    lintableRow, lintRowsToSend, lintMarkers, lintSummaryLine, AFTER_MODES,
    checkDecorations, checkListRows, checkSummaryLine, ctrlSummary,
    scheduleSummary, acceptedPairs, CTRL_MODES, VERDICT_RANK,
    chainBase,
    resetDraftIn, undoResetIn,
    sameLoad, prefetchMatches, dumpBody,
  };

  // A bulk replacement activated a new binary for `fn`: the draft was written
  // against the old rows and must never auto-apply over it.
  function discardDraft(fn, reload) {
    if (!fn) return;
    abortPrefetch();
    try { discardDraftInner(fn, reload); } finally { schedulePrefetch(); }
  }
  function discardDraftInner(fn, reload) {
    if (autoTimer) { clearTimeout(autoTimer); autoTimer = null; }
    if (S.current && S.current.fn === fn) {
      if (S.editor) S.editor.setModel(null);
      if (S.plain) S.plain.setModel(null);
      S.current = null;
      baseChip = null;
    }
    for (const [k, rk] of Array.from(latest)) {
      // The span dump's latest key ends in "::ctrl"; its record must not survive the discard.
      const doc = k.endsWith("::ctrl") ? k.slice(0, -"::ctrl".length) : k;
      if (doc !== `${FILE}::${fn}`) continue;
      const rec = records.get(rk);
      if (rec) { try { rec.draft.dispose(); rec.original.dispose(); } catch (e) { /* gone */ } }
      records.delete(rk); latest.delete(k);
    }
    if (reload !== false && S.openRequested && S.FUNC === fn) loadFunction(fn);
  }

  const SassEditorAPI = {
    register, setKernel, setFunction, show, hide, apply, check: runCheck,
    discardDraft,
    cancelAutoApply, putDraft,
    draftText: () => (S.current ? S.current.draft.getValue() : null),
    editRow,
    isOpen, toggle: () => (S.openRequested ? hide() : show()),
    diff: () => S.diffOn,
    subject: () => ({ file: FILE, func: S.FUNC }),
    isReady: () => S.ready,
    isBusy: () => S.busy,           // an Apply is out: an Undo waits for it (app_state.js undoStep)
    ctrlMode: () => S.ctrlMode,
    setCtrlMode: m => { if (CTRL_MODES.indexOf(m) >= 0) KSettings.set("sme.ctrlMode", m); },
    autoApply: () => ({ on: S.autoApply, secs: S.autoSecs }),
    setAutoApply: (on, secs) => {
      if (secs >= 0.5 && secs <= 60) KSettings.set("sme.autoSecs", secs);
      KSettings.set("sme.autoApply", !!on);
    },
    showCtrl: () => S.showCtrl,
    lint: () => ({ on: S.lintOn, secs: S.lintSecs, capable: lintCapable(),
                   cached: lintCache.size,
                   errors: S.current ? lintStatus(S.current).errors : 0 }),
    afterApply: () => S.afterApply,
    hasUnappliedChanges: () => !!(S.current && S.current.draft.getValue() !==
      (S.current.appliedText == null ? S.current.original.getValue() : S.current.appliedText)),
    current: () => S.current && ({
      function: S.current.fn, base_sha256: S.current.baseSha, base_patch: S.current.basePatch,
      dirty: S.current.draft.getValue() !== S.current.original.getValue(),
      applied_patch: S.current.appliedPatch,
    }),
    __test: TESTAPI,
  };
  // A history move can move an inline SASS build's base, so the serve is asked
  // again. A prefetched dump of the replaced base is dropped first and fetched
  // again last, after the move forgot the old record.
  function historyMoved(d) {
    if (!d || !S.NAME || d.name !== S.NAME) return;
    abortPrefetch();
    try { historyMovedInner(d); } finally { schedulePrefetch(); }
  }
  function historyMovedInner(d) {
    const want = chainBase(d.stack);
    S.historyMoves++;
    // another patch active ends a forced patch's state, and a move back to a forced patch (a Redo, or an Undo of a
    // patch on top of it) gives it back from the patch's record in the stack, also while a reload of this kernel holds
    // no record yet
    if (Number.isInteger(d.active_patch))
      followForced(d.active_patch, (d.stack || []).find((e) => e && e.id === d.active_patch));
    if (!S.current) {
      // The open editor showed the twin refusal and an apply just landed: it has a base now.
      if (twinShown && want > 0 && S.openRequested && S.FUNC && !S.busy) loadFunction(S.FUNC);
      return;
    }
    // an Undo, a redo or another tab made another patch active: the notes about this editor's applied patch go
    if (Number.isInteger(d.active_patch) && d.active_patch !== S.current.appliedPatch) clearPatchNotes();
    if (want == null || want === S.current.basePatch) return;
    forgetLatest();
    if (!S.openRequested || !S.FUNC || S.busy) return;
    const was = S.current.basePatch;
    const dirty = S.current.draft.getValue() !== S.current.original.getValue();
    moveNote = want > 0
      ? `The listing moved to p${want}, a new inline SASS build; the editor edits it now.` +
        (dirty ? ` Your draft of ${was > 0 ? "p" + was : "the compile"} stays with that base.` : "") + " "
      : "";
    loadFunction(S.FUNC);
  }
  // The function scope comes on the subject bus's "ready"; the document through SassTextEdit.setKernel.
  if (typeof document !== "undefined")
    document.addEventListener("sass-history-changed", (e) => historyMoved(e && e.detail));
  if (typeof document !== "undefined")
    document.addEventListener("kscope:subject", (e) => {
      const d = e && e.detail;
      if (!d || d.phase === "prepare") return;
      setFunction(d.func || null);
    });
  if (typeof window !== "undefined" && window.addEventListener)
    window.addEventListener("kscope:import-changed", () => paintControls());
  if (typeof window !== "undefined") window.SassEditor = SassEditorAPI;
  if (typeof module === "object" && module.exports) module.exports = TESTAPI;
})();
