"use strict";
// The SASS editor's chrome: the controls row, the SASS language, and booting the
// Monaco diff and plain editors (sasseditor.js assembles the parts).
globalThis.SassEditorParts = globalThis.SassEditorParts || {};
SassEditorParts.ui = function (S, T) {
  const { AFTER_MODES, CTRL_MODES, ctrlSpanAt, describeCtrlSpan }
    = typeof SassDraft === "object" ? SassDraft : require("./sassdraft.js");
  const { $, apply, cancelAutoApply, checkCapable, ctrlCapable, edEditor, editable,
    importAfterModes, lineNumberFn, lintCapable, loadFunction, paintLineNumbers, rebase,
    scheduleAutoApply, setStatus, withdrawForce } = T;

  // A control that disables itself while the edit works would drop a keyboard reader's focus to the page, so through the
  // wait the focus rests on the strip. It gets the focus back when the wait ends, unless the person has moved on,
  // because its next Enter asks for the same thing again. The focus stays resting on the strip instead if the control
  // stays off or the editor closed meanwhile, and for reset draft, which an Apply disables without being pressed and
  // whose next Enter would discard the draft.
  function giveFocusBack(held) {
    const strip = $("sassEditStrip");
    if (held && held.disabled && strip && strip.contains(held)) {
      S.focusBack = held;
      const at = document.activeElement;
      if ((S.busy || S.checkBusy) && (at === held || at === document.body)) KFocus.rest(strip);
    }
    if (!S.focusBack || S.busy || S.checkBusy) return;
    const to = S.focusBack;
    S.focusBack = null;
    const at = document.activeElement;
    if (at !== document.body && !(at === strip && strip.hasAttribute("data-focus-rest"))) return;
    if (to.disabled || strip.hidden || to.id === "smeReload") KFocus.rest(strip);
    else to.focus();
  }
  function paintControls() {
    const held = typeof document !== "undefined" ? document.activeElement : null;
    // every apply and check flips here: the page's busy chip (busy.js) follows; its hover is the status line
    if (typeof KBusy !== "undefined") {
      const on = () => !!(S.busy || S.checkBusy);
      KBusy.sync("sassedit", on() && { op: S.busy ? "apply" : "check", host: "#smeStatus", pane: "sass",
        alive: on, title: () => ($("smeStatus") ? $("smeStatus").textContent : "") });
    }
    const apply = $("smeApply"), reset = $("smeReload");
    if (apply) {
      apply.disabled = S.busy || !editable() || !S.current;
      apply.textContent = "Apply";
    }
    if (reset) reset.disabled = S.busy || !S.current;
    const chk = $("smeCheck");
    if (chk) {
      chk.disabled = S.busy || S.checkBusy || !editable() || !S.current || !checkCapable();
      chk.textContent = "check";
      chk.title = checkCapable()
        ? "Check draft control words with the scheduler; read-only."
        : "the serve does not advertise the scheduler check (sass_sched bundle needed)";
      if (checkCapable()) chk.dataset.tip = "help"; else delete chk.dataset.tip;
    }
    const sel = $("smeCtrlMode");
    if (sel) {
      sel.value = S.ctrlMode;
      sel.disabled = S.busy || !ctrlCapable();
      sel.title = ctrlCapable()
        ? "An edited {control span} on Apply: auto ignores it, pins keeps it, manual pins every row"
        : "this serve does not carry control spans (older textedit)";
      if (ctrlCapable()) sel.dataset.tip = "help"; else delete sel.dataset.tip;
    }
    const sc = $("smeShowCtrl");
    if (sc) { sc.checked = S.showCtrl && ctrlCapable(); sc.disabled = S.busy || !ctrlCapable(); }
    const aa = $("smeAutoApply");
    if (aa) { aa.checked = S.autoApply; aa.disabled = !editable(); }
    const as = $("smeAutoSecs");
    if (as) { if (document.activeElement !== as) as.value = String(S.autoSecs); as.disabled = !S.autoApply || !editable(); }
    const df = $("smeDiff");
    if (df) df.checked = S.diffOn;
    const li = $("smeLint");
    if (li) {
      li.checked = S.lintOn && lintCapable();
      li.disabled = !lintCapable();
      li.parentElement.title = lintCapable()
        ? "Check changed rows after idle; mark assembly errors."
        : "this serve does not offer the per-row check" +
          (S.PATCHES && S.PATCHES.sass_lint_unavailable_why ? ": " + S.PATCHES.sass_lint_unavailable_why : "");
      if (lintCapable()) li.parentElement.dataset.tip = "help";
      else delete li.parentElement.dataset.tip;
    }
    const ls = $("smeLintSecs");
    if (ls) { if (document.activeElement !== ls) ls.value = String(S.lintSecs); ls.disabled = !S.lintOn || !lintCapable(); }
    // the other-presets check waits out an Apply in flight, whose reply replaces the patch it would ask about
    const ask = $("smePresetsAsk");
    if (ask) ask.disabled = S.busy || ask.dataset.asking === "1";
    const af = $("smeAfterApply");
    if (af) {
      const allowed = importAfterModes();
      Array.from(af.options).forEach((o) => { o.disabled = !!allowed && allowed.indexOf(o.value) < 0; });
      af.value = !allowed || allowed.indexOf(S.afterApply) >= 0 ? S.afterApply : "";
      af.disabled = !editable() || (!!allowed && allowed.length < 2);
      if (allowed && allowed.length < 2)
        af.title = "No captured launch for this build. Apply patches the cubin, then stops.";
      else if (allowed)
        af.title = "After apply: " + allowed.filter(Boolean).join(" or ") +
          " replays the captured launch on the original and patched cubin.";
      else af.removeAttribute("title");
    }
    paintSched();
    const ro = !editable() || S.busy;
    if (S.editor) S.editor.updateOptions({ readOnly: ro });
    if (S.plain) S.plain.updateOptions({ readOnly: ro });
    giveFocusBack(held);
  }
  // The strip's scheduling preset is the serve's sched_default (settings.js edit.schedPreset, a person's own on a
  // serve of their own), drawn with the Settings row's choices. It shows the stored choice only once a read of it
  // has come back, saves on change and applies nothing; apply() waits for a save still in flight (S.schedSaving).
  const SCHED_ID = "edit.schedPreset";
  // The select's state: shut (the serve shows this person no settings), known (one of this strip's own reads or saves
  // came back with the stored value, S.schedRead: a read that failed lands nothing, and a read of other settings says
  // nothing of this one) and fixed (known, but this server does not let this person change it). It can pick a preset
  // when it is known and not fixed (sasseditchecks.js presetHint's pickable).
  function schedState() {
    const srv = KSettings.server;
    const shut = srv.known() && !srv.offered();
    const known = !shut && S.schedRead;
    return { shut, known, fixed: known && !srv.editable(SCHED_ID) };
  }
  function paintSched() {
    const sel = $("smeSched");
    if (!sel) return;
    const { shut, known, fixed } = schedState();
    // a pick whose save is still in flight shows as picked; after a save that fails it shows the last value read or
    // saved, until the read that follows the failure brings the stored one
    const pick = S.schedSaving ? S.schedPick : null;
    const cur = known ? String(pick != null ? pick : (KSettings.get(SCHED_ID) || "")) : "";
    let opts = [{ v: "", l: shut ? "not shown by this server" : "not read yet" }];
    if (known) {
      opts = KSettings.optionsOf(KSettings.spec(SCHED_ID)).slice();
      if (!opts.some(o => o.v === cur)) opts.push({ v: cur, l: cur });
    }
    const drawn = JSON.stringify(opts);
    if (sel.dataset.drawn !== drawn) {
      sel.replaceChildren(...opts.map(o => new Option(o.l, o.v)));
      sel.dataset.drawn = drawn;
    }
    sel.value = cur;
    // a save in flight leaves it enabled, so a keyboard reader keeps the focus; a newer pick supersedes it
    sel.disabled = !known || fixed || S.busy;
    // a disabled select alone looks much like an enabled one, so a fixed one says so in the Settings dialog's words
    const fixedWords = $("smeSchedFixed");
    if (fixedWords) fixedWords.hidden = !fixed;
    const tip = shut ? "This server does not show you its settings"
      : !known ? "The server's setting has not been read; the editor reads it each time it opens"
      : fixed ? "Fixed on this server, so it cannot be changed here" : "";
    // no tip of its own leaves the label's help to show over the select
    if (tip) sel.title = tip; else sel.removeAttribute("title");
  }
  // a pick as the select names it ("NVIDIA mimicry (default)" for ""), for the lines that report its save
  const schedLabel = (v) => (KSettings.optionsOf(KSettings.spec(SCHED_ID)).find(o => o.v === v) || { l: v }).l;
  // Each save starts once the one before it has answered, because two in flight could reach the serve in either order
  // and leave it on the older pick. S.schedSaving is the newest, so apply() waits for them all. Each records its
  // outcome before anything waiting on it runs: a failed one leaves which preset the serve holds unknown
  // (S.schedUnsure, so apply() sends nothing) until a read that started after it lands, and a saved one ends that.
  // An Apply anyway on screen stays until the saved value lands (the listener below withdraws it then); a press
  // meanwhile waits for the save and sends nothing if the preset changed (apply).
  async function saveSched(v) {
    const saving = Promise.resolve(S.schedSaving)
      .then(() => KSettings.server.save(SCHED_ID, v))
      .catch((e) => ({ ok: false, error: String((e && e.message) || e) }))      // so the next save still runs
      .then((r) => {
        if (r && r.ok) { S.schedRead = true; S.schedUnsure = null; }
        if (r && !r.ok && !r.stale) S.schedUnsure = { error: r.error, pick: schedLabel(v) };
        return r;
      });
    S.schedSaving = saving;
    S.schedPick = v;
    paintControls();
    const r = await saving;
    if (S.schedSaving === saving) S.schedSaving = null;
    if (r && !r.ok && !r.stale) {
      // no new preset landed, so an Apply anyway on screen stays beside this line (a press is not sent until a read
      // tells which preset the serve holds, and a read that brings a change withdraws it)
      const offer = $("smeForceApply") ? Array.from($("smeForce").childNodes) : null;
      setStatus(`The server did not confirm your pick of ${schedLabel(v)}: ${r.error}`, "bad");
      if (offer) $("smeForce").replaceChildren(...offer);
      refreshSched();        // a reply lost after the serve saved it leaves the stored choice unknown here
    }
    paintControls();
  }
  // Read the stored preset again: when the editor opens, after each apply (whose reply may name a preset another tab
  // or browser chose since the last read), and after a failed save. A failed read keeps what an earlier one read.
  function refreshSched() {
    const unsure = S.schedUnsure;
    return KSettings.server.load({ only: [SCHED_ID] }).then((p) => {
      // a read that a newer read or a save overtook returns its reply without landing it, so it counts only when the
      // value it brought is the one the page now holds
      const held = String(KSettings.get(SCHED_ID) || "");
      if (p && String(p.sched_default == null ? "" : p.sched_default) === held) {
        S.schedRead = true;
        if (S.schedUnsure === unsure) S.schedUnsure = null;     // only a failure from before this read began
      }
      paintControls();
    });
  }
  // Built here, idempotently, so the SASS-editor block stays in one file.
  function ensureControls() {
    const box = document.querySelector("#sassEditStrip .sme-controls");
    if (!box || $("smeCtrlMode")) return;
    const wrap = document.createElement("span");
    wrap.className = "sme-ctrlbar";
    wrap.innerHTML =
      `<label class="sme-opt sme-sched" title="Choose each row’s stall count and scoreboard (barrier) waits ` +
      `in its control word." data-tip="help">Stall &amp; Scoreboard Scheduling ` +
      `<select id="smeSched" data-setting="edit.schedPreset"></select></label>` +
      `<span class="sme-sched-fixed" id="smeSchedFixed" hidden>fixed on this server</span>` +
      `<span class="sme-sched-note" id="smeSchedNote">hardware and nvidia_mimicry+rows: per block as ` +
      `sched(hardware) in __sass__, per edit as sass_textedit's sched</span>` +
      `<label class="sme-opt" title="Compare the base ` +
      `and your draft" data-tip="help">` +
      `<input type="checkbox" id="smeDiff" data-setting="sme.diff"> diff</label>` +
      `<label class="sme-opt">` +
      `<input type="checkbox" id="smeShowCtrl" data-setting="sme.showCtrl"> show control</label>` +
      `<label class="sme-opt">ctrl <select id="smeCtrlMode" data-setting="sme.ctrlMode">` +
      CTRL_MODES.map(m => `<option value="${m}">${m}</option>`).join("") +
      `</select></label>` +
      `<button type="button" class="sme-btn" id="smeCheck">check</button>` +
      `<label class="sme-opt">` +
      `<input type="checkbox" id="smeLint" data-setting="sme.lint"> lint after ` +
      `<input type="number" id="smeLintSecs" data-setting="sme.lintSecs" min="0.3" max="30" step="0.1" size="3"> s</label>` +
      `<label class="sme-opt" title="Apply after idle; waits for lint errors to clear" data-tip="help">` +
      `<input type="checkbox" id="smeAutoApply" data-setting="sme.autoApply"> auto-apply after ` +
      `<input type="number" id="smeAutoSecs" data-setting="sme.autoSecs" min="0.5" max="60" step="0.5" size="3"> s</label>` +
      `<label class="sme-opt" title="What runs when an Apply passes" data-tip="help">` +
      `after Apply <select id="smeAfterApply" data-setting="sme.afterApply">` +
      AFTER_MODES.map(m => `<option value="${m}">${m || "stop"}</option>`).join("") +
      `</select></label>`;
    box.insertBefore(wrap, box.firstChild);
    const rb = document.createElement("button");
    rb.type = "button";
    rb.className = "sme-btn";
    rb.id = "smeRebase";
    rb.hidden = true;
    rb.textContent = "reload on the new base";
    rb.title = "Load the kernel's new base; your draft goes to the clipboard";
    rb.dataset.tip = "help";
    rb.onclick = () => rebase();
    // First on the strip: this is the control the warning points at.
    box.insertBefore(rb, box.firstChild);
    if (Panes.injectCss) Panes.injectCss("sme-ctrlbar-css", `
/* contents: its options wrap in one flow with Apply and reset draft (sasseditor.css .sme-strip) */
.sme-ctrlbar { display:contents;
  font:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))/1.35 var(--mono); color:var(--muted); }
.sme-ctrlbar .sme-opt { display:inline-flex; gap:3px; align-items:center; white-space:nowrap; }
.sme-ctrlbar .sme-sched { color:var(--fg); flex-wrap:wrap; white-space:normal; }
.sme-ctrlbar .sme-sched select { border-color:color-mix(in srgb, var(--purple) 55%, var(--border)); }
/* its own item in the strip, so in a narrow pane it wraps to a line of its own rather than run past the edge */
.sme-ctrlbar .sme-sched-fixed { color:var(--muted2); white-space:normal; }
/* it wraps inside the strip rather than run past a narrow pane's edge */
.sme-sched-note { color:var(--muted2); white-space:normal; overflow-wrap:anywhere; margin-right:6px; }
#smeRebase { margin-right:8px; white-space:nowrap; border-color:var(--bad); color:var(--fg); }
.sme-status .sme-base { white-space:nowrap; color:var(--fg); padding:0 5px;
  border-radius:4px; border:1px solid color-mix(in srgb, var(--purple) 45%, var(--border));
  background:color-mix(in srgb, var(--purple) 12%, transparent); }
.sme-ctrlbar select, .sme-ctrlbar input[type=number] { font-size:var(--control-font-size); background:var(--bg); color:var(--fg);
  border:1px solid var(--border); border-radius:4px; padding:0 3px; }
.sme-ctrlbar input[type=number] { width:3.2em; }
.sme-check-list { max-height: 9em; overflow:auto; margin:2px 0 0; padding:0 6px;
  font:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))/1.4 var(--mono); border-top:1px solid var(--chip); }
.sme-check-list:empty { display:none; }
.sme-check-row { cursor:pointer; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.sme-check-row:hover { background:var(--panel); }
.sme-check-row .v { display:inline-block; min-width:5.5em; font-weight:bold; }
.sme-check-row.v-short .v, .sme-check-row.v-illegal .v { color:var(--bad2); }
.sme-check-row.v-over .v { color:var(--warn); }
.sme-check-row.v-unset .v { color:var(--info); }
.sme-check-row.v-advisory .v { color:var(--muted2); }
.sme-check-untouched > summary { cursor:pointer; color:var(--muted2); }
.sme-check-presets { white-space:normal; overflow-wrap:anywhere; padding:2px 6px;
  font:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))/1.4 var(--mono); }
.sme-check-presets:empty { display:none; }
/* Apply anyway beside a refusal, and a forced patch's banner (sasseditor.js offerForce, paintForced) */
#smeForce { padding:2px 10px 4px; white-space:normal; overflow-wrap:anywhere; color:var(--bad);
  font:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))/1.5 var(--mono); }
#smeForce .sme-force-btn { border-color:var(--bad); color:var(--fg); white-space:normal; text-align:left; }
#smeForced { padding:0 6px; max-height:14em; overflow:auto; }
#smeForce:empty, #smeForced:empty { display:none; }
.sme-line-short, .sme-line-illegal { background:color-mix(in srgb, var(--bad) 13%, transparent) !important; }
.sme-line-over { background:color-mix(in srgb, var(--warn) 9%, transparent) !important; }
.sme-line-unset { background:color-mix(in srgb, var(--info) 8%, transparent) !important; }
.sme-glyph-short::before, .sme-glyph-illegal::before { content:"●"; color:var(--bad2); }
.sme-glyph-over::before { content:"●"; color:var(--warn); }
.sme-glyph-unset::before { content:"○"; color:var(--info); }
.sme-glyph-lint::before { content:"✕"; color:var(--bad2); font-weight:bold; }
.sme-line-lint { background:color-mix(in srgb, var(--bad) 10%, transparent) !important; }
#smeRenamed:empty, #smeAggr:empty { display:none; }
#smeAggr { padding:0 6px; }
.sme-renamed { margin:2px 0 0; padding:0 6px; font:11px/1.4 var(--mono); }
.sme-renamed > summary { cursor:pointer; color:var(--warn); }
.sme-renamed-list { max-height: 9em; overflow:auto; color:var(--muted); }
.sme-renamed-row { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.sme-renamed-row .n { display:inline-block; min-width:5.5em; color:var(--muted2); }
.sme-renamed-row .old { color:var(--bad2); }
.sme-renamed-row .new { color:var(--ok); }
`);
    $("smeSched").onchange = e => saveSched(e.target.value);
    // a save here or in Settings, a read, or a status that changes what this person may set repaints it. A stored
    // preset that changed (it tells only then) is counted, so an Apply in flight offers no Apply anyway (apply), and
    // an offer on screen gives way to a sentence saying why, since its request names no preset
    KSettings.on(SCHED_ID, () => {
      S.schedSeen++;
      if ($("smeForceApply")) withdrawForce();
      paintControls();
    });
    document.addEventListener("kscope:server-settings", paintControls);
    // read each time the editor opens, as Settings reads on each open, so another tab's change shows
    document.addEventListener("kscope:sass-edit-mode", (e) => { if (e.detail && e.detail.on) refreshSched(); });
    $("smeDiff").onchange = e => KSettings.set("sme.diff", !!e.target.checked);
    KSettings.on("sme.diff", (v) => { S.diffOn = v !== false; applyDiffMode(); paintControls(); });
    $("smeShowCtrl").onchange = e => KSettings.set("sme.showCtrl", !!e.target.checked);
    KSettings.on("sme.showCtrl", (v) => {
      S.showCtrl = !!v;
      paintControls();
      // Records are kept per (base, spans), so switching back restores the other draft.
      if (S.openRequested && S.FUNC) loadFunction(S.FUNC);
    });
    $("smeCtrlMode").onchange = e => KSettings.set("sme.ctrlMode", e.target.value);
    KSettings.on("sme.ctrlMode", (v) => {
      S.ctrlMode = CTRL_MODES.indexOf(v) >= 0 ? v : "auto";
      paintControls();
      setStatus(`ctrl mode: ${S.ctrlMode} — ` + (S.ctrlMode === "auto"
        ? "edited control spans are ignored; the scheduler fills changed rows"
        : S.ctrlMode === "pins"
          ? "a changed or !-marked span pins its row; the scheduler solves the rest"
          : "every row is pinned as written; no scheduling (oracle gate still runs)"), "");
    });
    $("smeCheck").onclick = () => T.runCheck();
    $("smeLint").onchange = e => KSettings.set("sme.lint", !!e.target.checked);
    KSettings.on("sme.lint", (v) => {
      S.lintOn = v !== false;
      paintControls();
      if (S.current) { T.scheduleLint(S.current); scheduleAutoApply(S.current); }
    });
    $("smeLintSecs").onchange = e => {
      KSettings.set("sme.lintSecs", Number(e.target.value));
      e.target.value = String(KSettings.get("sme.lintSecs"));   // clamp echo
    };
    KSettings.on("sme.lintSecs", (v) => { S.lintSecs = Number(v) || 1; paintControls(); });
    $("smeAfterApply").onchange = e => KSettings.set("sme.afterApply", e.target.value);
    KSettings.on("sme.afterApply", (v) => {
      S.afterApply = AFTER_MODES.indexOf(v) >= 0 ? v : "";
      paintControls();
    });
    $("smeAutoApply").onchange = e => KSettings.set("sme.autoApply", !!e.target.checked);
    KSettings.on("sme.autoApply", (v) => {
      S.autoApply = !!v;
      if (!S.autoApply) cancelAutoApply(); else if (S.current) scheduleAutoApply(S.current);
      paintControls();
    });
    $("smeAutoSecs").onchange = e => {
      KSettings.set("sme.autoSecs", Number(e.target.value));
      e.target.value = String(KSettings.get("sme.autoSecs"));   // clamp echo
    };
    KSettings.on("sme.autoSecs", (v) => {
      S.autoSecs = v;
      paintControls();
      if (S.current) scheduleAutoApply(S.current);
    });
    if (!$("smeCheckList")) {
      const list = document.createElement("div");
      list.id = "smeCheckList";
      list.className = "sme-check-list";
      const status = $("smeStatus");
      if (status && status.parentElement) status.parentElement.insertBefore(list, status.nextSibling);
    }
    // the other-presets button and its answer, under the list and outside its scrolled height (sasseditchecks.js)
    if (!$("smePresets") && $("smeCheckList")) {
      const box = document.createElement("div");
      box.id = "smePresets";
      box.className = "sme-check-presets";
      $("smeCheckList").after(box);
    }
    if (!$("smeRenamed")) {
      const box = document.createElement("div");
      box.id = "smeRenamed";
      const status = $("smeStatus");
      if (status && status.parentElement) status.parentElement.insertBefore(box, status.nextSibling);
    }
    // the aggressive preset's rows table under the apply line (setStatus fills it)
    if (!$("smeAggr")) {
      const box = document.createElement("div");
      box.id = "smeAggr";
      const status = $("smeStatus");
      if (status && status.parentElement) status.parentElement.insertBefore(box, status.nextSibling);
    }
    // right under the apply line: a forced patch's banner, and above it the Apply anyway beside a refusal
    // (sasseditor.js paintForced, offerForce)
    for (const id of ["smeForced", "smeForce"]) {
      if ($(id)) continue;
      const box = document.createElement("div");
      box.id = id;
      const status = $("smeStatus");
      if (status && status.parentElement) status.parentElement.insertBefore(box, status.nextSibling);
    }
  }
  function defineLanguage() {
    // The SASS token rules live in sasslang.js (the CUDA pane colours SASS too), loaded before this file.
    if (!window.SassLang) {
      console.error("sasseditor: window.SassLang is missing, so SASS rows "
        + "would show as plain text. "
        + "Fix: load webui/sasslang.js before webui/sasseditor.js in the page.");
      return;
    }
    if (!S.MO.languages.getLanguages().some(x => x.id === "kernelscope-sass")) {
      S.MO.languages.register({ id: "kernelscope-sass" });
      S.MO.languages.setLanguageConfiguration("kernelscope-sass", {
        comments: { lineComment: "//", blockComment: ["/*", "*/"] },
        brackets: [["[", "]"], ["(", ")"], ["{", "}"]],
        autoClosingPairs: [
          { open: "[", close: "]" }, { open: "(", close: ")" },
          { open: "{", close: "}" }, { open: "`(", close: ")" },
        ],
      });
      S.MO.languages.setMonarchTokensProvider("kernelscope-sass",
                                            window.SassLang.sassLanguage());
    }
    if (!defineLanguage.hoverDone) {
      defineLanguage.hoverDone = true;
      S.MO.languages.registerHoverProvider("kernelscope-sass", {
        provideHover(model, position) {
          const line = model.getLineContent(position.lineNumber);
          const span = ctrlSpanAt(line, position.column - 1);
          if (!span) return window.SrcIde ? SrcIde.registerHover(model, position) : null;   // Q_b_slice, V0
          const desc = describeCtrlSpan(span.text);
          if (!desc) return null;
          return {
            range: new S.MO.Range(position.lineNumber, span.start + 1,
                                position.lineNumber, span.end + 1),
            contents: [{ value: "**control span** `" + span.text + "`" },
                       { value: desc }],
          };
        },
      });
    }
    // Monaco themes are global per page: settings.js defines one superset theme per colour theme.
    KSettings.monaco.ensureThemes(S.MO);
  }
  // One host, two editors sharing the draft model, so text, undo and markers survive a `diff` flip.
  function hosts() {
    const root = $("sassMon");
    if (!root) return null;
    let d = $("sassMonDiff"), p = $("sassMonPlain");
    if (!d) {
      d = document.createElement("div"); d.id = "sassMonDiff"; d.className = "sme-host";
      p = document.createElement("div"); p.id = "sassMonPlain"; p.className = "sme-host";
      root.appendChild(d); root.appendChild(p);
    }
    return { root, diff: d, plain: p };
  }
  function bootPlain() {
    if (S.plain || !S.MO) return;
    const h = hosts();
    S.plain = S.MO.editor.create(h.plain, {
      theme: KSettings.monaco.themeName(),
      fontSize: KSettings.monaco.fontSize(-1),
      fontFamily: KSettings.monaco.fontFamily(),
      automaticLayout: true,
      readOnly: true,
      minimap: { enabled: false },
      scrollBeyondLastLine: false,
      renderLineHighlight: "line",
      stickyScroll: { enabled: false },
      wordWrap: "off",
      glyphMargin: true,
      lineNumbers: lineNumberFn(),
      padding: { top: 6 },
    });
    KSettings.monaco.register(S.plain, { delta: -1, pane: "sass", keepTab: () => S.busy && editable() });
    S.plain.addCommand(S.MO.KeyMod.CtrlCmd | S.MO.KeyCode.Enter, () => apply());
  }
  // Decorations are per editor, so they are rebuilt.
  function applyDiffMode() {
    if (!S.ready) return;
    const h = hosts();
    if (!h) return;
    if (!S.diffOn) bootPlain();
    h.diff.hidden = !S.diffOn;
    h.plain.hidden = S.diffOn;
    if (S.ghostCol) { S.ghostCol.clear(); S.ghostCol = null; S.ghostOn = false; }
    if (S.checkCol) { S.checkCol.clear(); S.checkCol = null; }
    if (S.lintCol) { S.lintCol.clear(); S.lintCol = null; }
    if (S.current) {
      if (S.diffOn) S.editor.setModel({ original: S.current.original, modified: S.current.draft });
      else S.plain.setModel(S.current.draft);
      if (S.lastGhostMapping) T.paintGhosts(S.lastGhostMapping, S.lastGhostSpans);
      T.paintLint(S.current);
    }
    paintLineNumbers();
    const ed = edEditor();
    if (ed && S.openRequested) setTimeout(() => ed.focus(), 0);
  }
  function boot() {
    if (S.ready || !window.monaco || !$("sassMon")) return;
    S.MO = window.monaco;
    defineLanguage();
    const h = hosts();
    S.editor = S.MO.editor.createDiffEditor(h.diff, {
      theme: KSettings.monaco.themeName(),
      fontSize: KSettings.monaco.fontSize(-1),
      fontFamily: KSettings.monaco.fontFamily(),
      automaticLayout: true,
      originalEditable: false,
      readOnly: true,
      renderSideBySide: false,
      useInlineViewWhenSpaceIsLimited: true,
      enableSplitViewResizing: true,
      minimap: { enabled: false },
      scrollBeyondLastLine: false,
      renderLineHighlight: "line",
      stickyScroll: { enabled: false },
      wordWrap: "off",
      diffWordWrap: "off",
      ignoreTrimWhitespace: false,
      renderIndicators: true,
      glyphMargin: true,
      lineNumbers: lineNumberFn(),
      padding: { top: 6 },
    });
    // font (+ the SASS text size) and theme follow the settings; Tab stays while Apply holds the draft read-only
    KSettings.monaco.register(S.editor, { delta: -1, pane: "sass", keepTab: () => S.busy && editable() });
    S.editor.getModifiedEditor().addCommand(
      S.MO.KeyMod.CtrlCmd | S.MO.KeyCode.Enter, () => apply());
    S.ready = true;
    applyDiffMode();
    if (S.openRequested || S.FUNC) loadFunction(S.FUNC);
  }
  return { paintControls, ensureControls, hosts, bootPlain, boot, refreshSched, schedState };
};
