"use strict";
// The SASS pane's bulk dialog and copy button (docs/SASS_TRANSFER.md). One dialog for both directions: its box starts as
// the complete listing (padding included) under explained options, and Replace SASS sends the same box back through the
// verified textedit history. Options persist as sass.bulkOpts; copy reuses them. The pure half is tested by
// tests/js_sass_transfer.mjs.
(function () {
  // nvdisasm vs cuobjdump style differ only in how a branch names its target and whether label lines exist; the rest are
  // independent switches.
  const PRESETS = {
    inline: {
      label: "inline __sass__ body",
      opts: { targets: "bare", labelLines: true, addresses: false, controls: true, encodings: false },
      what: "One instruction per line, labels as bare names (BRA .L_x_1), control spans on, " +
            "no addresses, no encodings. Paste it into a __sass__ { } block, or back into this dialog.",
    },
    nvdisasm: {
      label: "nvdisasm listing",
      opts: { targets: "label", labelLines: true, addresses: true, controls: false, encodings: false },
      what: "Labels as nvdisasm spells them (BRA `(.L_x_1)) plus label lines, with /*addr*/ " +
            "comments. Reads back into CUDA Explorer, nvdisasm-based diff tools and the SASS ISA Viewer.",
    },
    cuobjdump: {
      label: "cuobjdump listing",
      opts: { targets: "absolute", labelLines: false, addresses: true, controls: false, encodings: false },
      what: "Branch targets as absolute addresses (BRA 0x1a0), no label lines, /*addr*/ comments. " +
            "Reads back into CUDA Explorer and cuobjdump-based tools (sassbench, corpus scripts).",
    },
  };
  const DEFAULT_OPTS = Object.assign({ newlines: "lf", encoding: "utf8" }, PRESETS.inline.opts);
  const TARGETS = {
    label: "label with backticks — `(.L_x_1) — nvdisasm style",
    bare: "bare label — .L_x_1 — inline __sass__ style",
    absolute: "absolute address — 0x1a0 — cuobjdump style",
  };

  // A clean option bag: unknown keys dropped, missing keys defaulted.
  function normalizeOpts(o) {
    const src = (o && typeof o === "object") ? o : {};
    const out = {};
    for (const k of Object.keys(DEFAULT_OPTS)) out[k] = k in src ? src[k] : DEFAULT_OPTS[k];
    if (!(out.targets in TARGETS)) out.targets = DEFAULT_OPTS.targets;
    for (const k of ["labelLines", "addresses", "controls", "encodings"]) out[k] = !!out[k];
    if (out.newlines !== "crlf") out.newlines = "lf";
    if (!["utf8", "utf8bom", "utf16le"].includes(out.encoding)) out.encoding = "utf8";
    return out;
  }
  // The preset whose listing switches these options equal, or "custom".
  function presetOf(opts) {
    const o = normalizeOpts(opts);
    for (const [name, p] of Object.entries(PRESETS))
      if (Object.keys(p.opts).every(k => p.opts[k] === o[k])) return name;
    return "custom";
  }
  // The legacy `format` word (kept for callers and the node test) is a preset.
  function resolveOpts(opts) {
    const o = opts || {};
    const base = o.format && PRESETS[o.format] ? PRESETS[o.format].opts
      : { targets: "label", labelLines: true, addresses: true, controls: false, encodings: false };
    const out = Object.assign({}, DEFAULT_OPTS, base);
    for (const k of Object.keys(DEFAULT_OPTS)) if (k in o && o[k] !== undefined) out[k] = o[k];
    return normalizeOpts(out);
  }

  function ctrlSpan(c) {
    if (!c) throw new Error("Control words are unavailable for one or more instructions.");
    if (c[2] === 6 || c[3] === 6) throw new Error("Reserved scoreboard 6 cannot be represented by an explicit control span.");
    const bars = [];
    for (let b = 0; b < 6; b++) if (c[4] & (1 << b)) bars.push(b);
    return `{S${c[0]}${c[1] ? " Y" : ""} W${c[2] < 6 ? c[2] : "-"} R${c[3] < 6 ? c[3] : "-"} B${bars.length ? bars.join(",") : "-"}}`;
  }

  function exportText(insns, flow, opts = {}) {
    const o = resolveOpts(opts), lines = [];
    const labels = new Map();
    let pending = [];
    for (const ins of insns) {
      if (ins.label != null) pending.push(ins.label);
      else { pending.forEach(l => labels.set(l, ins.addr)); pending = []; }
    }
    const real = insns.filter(i => i.label == null);
    pending.forEach(l => labels.set(l, real.length ? real[real.length - 1].addr + 16 : 0));
    let idx = 0;
    for (const ins of insns) {
      if (ins.label != null) {
        if (o.labelLines) lines.push(`${ins.label}:`);
        continue;
      }
      let sass = String(ins.sass || ins.text || "").trim().replace(/;\s*$/, "");
      sass = sass.replace(/`\(([\w.$]+)\)/g, (all, label) => {
        if (o.targets === "label") return all;
        if (o.targets === "bare") return label;
        if (!labels.has(label)) throw new Error(`Cannot resolve branch label ${label}.`);
        return "0x" + labels.get(label).toString(16);
      });
      const addr = o.addresses ? `/*${Number(ins.addr).toString(16).padStart(4, "0")}*/ ` : "";
      const ctrl = o.controls ? ctrlSpan(CtrlWait.control(ins, flow?.ctrl?.[idx])) + " " : "";
      let row = `${addr}${ctrl}${sass} ;`;
      if (o.encodings) {
        const hex = String(ins.ic || "").replace(/^0x/, "");
        if (!/^[\da-f]{32}$/i.test(hex)) throw new Error("Instruction encodings are unavailable for this listing.");
        row += ` /* 0x${hex.slice(16)} */\n${" ".repeat(addr.length)}  /* 0x${hex.slice(0, 16)} */`;
      }
      lines.push(row);
      idx++;
    }
    return (lines.join("\n") + "\n").replace(/\n/g, o.newlines === "crlf" ? "\r\n" : "\n");
  }

  // "hsass" is the editor's own text (the banner, or [0x..]/[NEW] origin tokens); anything else is a listing.
  function sniffImportFormat(text) {
    const t = String(text || "").replace(/^\ufeff/, "");
    if (/^\s*# qrc-human-sass/m.test(t)) return "hsass";
    let rows = 0, origin = 0;
    for (const raw of t.split(/\r?\n/)) {
      const s = raw.replace(/\/\*.*?\*\//g, "").split("//")[0].trim();
      if (!s || s.startsWith("#") || /^[\w.$]+:$/.test(s) || s.startsWith(".")) continue;
      rows++;
      if (/^\[(0x[0-9a-fA-F]+|\d+|NEW)\]/i.test(s)) origin++;
    }
    return rows && origin === rows ? "hsass" : "listing";
  }

  function encodeText(text, encoding = "utf8") {
    if (encoding === "utf16le") {
      const out = new Uint8Array(2 + text.length * 2);
      out.set([255, 254]);
      for (let i = 0; i < text.length; i++) { const c = text.charCodeAt(i); out[2 + i * 2] = c & 255; out[3 + i * 2] = c >> 8; }
      return out;
    }
    return new TextEncoder().encode((encoding === "utf8bom" ? "\ufeff" : "") + text);
  }
  function decodeText(buffer) {
    const b = new Uint8Array(buffer);
    const encoding = b[0] === 255 && b[1] === 254 ? "utf-16le"
      : b[0] === 254 && b[1] === 255 ? "utf-16be" : "utf-8";
    const text = new TextDecoder(encoding, { fatal: true }).decode(b);
    if (text.includes("\0")) throw new Error("This does not look like a SASS text file.");
    return text;
  }
  const api = { exportText, encodeText, decodeText, ctrlSpan, sniffImportFormat,
                normalizeOpts, presetOf, resolveOpts, PRESETS, DEFAULT_OPTS, TARGETS };
  if (typeof module !== "undefined") module.exports = api;
  if (typeof window === "undefined") return;

  // ---- the DOM half ---------------------------------------------------------
  let context = null, dialog = null, busy = false;
  const SESSIONS = Panes.latest(), READS = Panes.latest();   // the latest dialog session and file read win
  let generated = "";          // the text the options last produced
  let importReady = null;      // {sha} once the serve can take a replacement
  const $ = id => document.getElementById(id);
  const esc = x => Panes.esc(x);
  const bulkOpts = () => normalizeOpts(KSettings.get("sass.bulkOpts"));
  const saveOpts = (o) => KSettings.set("sass.bulkOpts", normalizeOpts(o));

  function currentText(opts) {
    if (!context) throw new Error("No function is on screen.");
    return exportText(context.F.split_insns || [], context.F.flow, opts || bulkOpts());
  }
  // aria-disabled, not disabled: a disabled button loses the focus, and Esc then misses the ⋯ drawer copy keeps open.
  function flash(btn, word, ms = 1200) {
    if (!btn) return;
    const was = btn.textContent;
    btn.textContent = word;
    btn.setAttribute("aria-disabled", "true");
    setTimeout(() => { btn.textContent = was; btn.removeAttribute("aria-disabled"); }, ms);
  }
  const flashing = (btn) => !!btn && btn.getAttribute("aria-disabled") === "true";
  // A clipboard the browser refuses (or lacks) is named by what still works, never by the browser's own exception.
  async function toClipboard(text) {
    try { await navigator.clipboard.writeText(text); }
    catch (e) { throw new Error("The browser did not allow copying to the clipboard. Select the text in the box and copy it."); }
  }

  function setContext(F, file, fn) {
    context = { F, file, fn, name: String(file || "").replace(/\.json$/, "") };
    const host = Panes.ensureEl("sassTransfer", "#sassPane h2", "span");
    if (!host || host.dataset.wired) return;
    host.dataset.wired = "1";
    // The host's layout rule lands with the buttons, or the flex header shrinks it and the next chip paints over copy.
    Panes.injectCss("sass-transfer-header-css",
      "#sassTransfer { flex:none; display:inline-flex; }\n" +
      "#sassTransfer button[hidden] { display:none; }\n");
    // One split button, as in the Source header: the copy icon copies the whole listing
    // with the options the dialog used last, and the caret beside it opens the export and import dialog ("bulk").
    // copy keeps the drawer open when it spills there (docs/TOOLBAR.md); bulk opens a dialog, which closes it.
    const icon = (name, size) => KIcons.svg(name, { size });
    const copyTip = () => {
      const p = presetOf(bulkOpts());
      return "Copy (last options: " + (PRESETS[p] ? PRESETS[p].label : "custom") + ")";
    };
    host.classList.add("tb-split");
    host.innerHTML =
      '<button type="button" class="ste-btn tb-icon" id="sassCopy" data-word="copy" aria-label="Copy the whole listing" ' +
      'data-tip="help">' + icon("copy", 14) + '</button>' +
      '<button type="button" class="ste-btn tb-caret" id="sassBulk" data-word="bulk" aria-label="Export or import the listing" ' +
      'title="Export or import the whole listing as text" data-tip="help">' + icon("chevron", 11) + '</button>';
    $("sassBulk").onclick = () => show();
    $("sassCopy").onclick = async () => {
      if ($("sassCopy").dataset.said) return;
      try { await toClipboard(currentText()); KToolbar.said($("sassCopy"), "copied", true, copyTip); }
      catch (e) { show(); status(e.message, true); }
    };
    const paintCopy = () => {
      const b = $("sassCopy");
      if (!b) return;
      if (!b.dataset.said) b.title = copyTip();
    };
    paintCopy();
    KSettings.on("sass.bulkOpts", paintCopy);
    const pane = $("sassPane");
    pane.addEventListener("dragover", e => {
      if ([...(e.dataTransfer?.types || [])].includes("Files")) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; }
    });
    pane.addEventListener("drop", e => {
      if (!e.dataTransfer?.files.length) return;
      e.preventDefault(); e.stopPropagation();
      if (e.dataTransfer.files.length !== 1) { show(); status("Choose one SASS file.", true); return; }
      show(e.dataTransfer.files[0]);
    });
  }
  function status(text, error = false, busy = false) {
    const el = $("stStatus");
    if (el) { KElapsed.show(el, esc(text), busy); el.classList.toggle("st-bad", !!error); }
  }
  function close() { if (!busy) { SESSIONS.cancel(); dialog?.close(); } }

  async function readFile(file, token) {
    const read = READS.begin();
    try {
      if (file.size > 16 * 1024 * 1024) throw new Error("SASS upload is limited to 16 MiB.");
      const text = decodeText(await file.arrayBuffer());
      if (!token.live() || !read.live()) return;
      setText(text);
      status(`Loaded ${file.name} (${sniffImportFormat(text) === "hsass" ? "editor rows" : "listing"}). Replace SASS applies this complete function.`);
    } catch (e) { if (token.live() && read.live()) status(e.message, true); }
  }
  function setText(text) {
    $("stText").value = text;
    paintImportFormat();
    paintActions();
  }
  function paintImportFormat() {
    const sel = $("stImportFormat");
    if (!sel) return;
    const auto = sel.querySelector("option[value='auto']");
    if (auto) auto.textContent = `auto (${sniffImportFormat($("stText").value) === "hsass" ? "editor rows" : "listing"})`;
  }
  function paintActions() {
    const text = $("stText").value;
    const edited = text !== generated;
    $("stRevert").disabled = !edited || busy;
    $("stRevert").title = edited
      ? "Discard the edits and regenerate from the listing on screen"
      : "the text box already equals the listing on screen with these options";
    if (edited) $("stRevert").dataset.tip = "help"; else delete $("stRevert").dataset.tip;
    // a visitor's preview keeps Replace pressable: its press asks them to sign in (apply)
    $("stAction").disabled = busy || (!importReady && !Panes.preview()) || !text.trim();
  }

  function readOpts() {
    return normalizeOpts({
      targets: $("stTargets").value, labelLines: $("stLabels").checked,
      addresses: $("stAddr").checked, controls: $("stCtrl").checked, encodings: $("stHex").checked,
      newlines: $("stNewlines").value, encoding: $("stEncoding").value,
    });
  }
  function paintOpts(o) {
    $("stTargets").value = o.targets; $("stLabels").checked = o.labelLines;
    $("stAddr").checked = o.addresses; $("stCtrl").checked = o.controls; $("stHex").checked = o.encodings;
    $("stNewlines").value = o.newlines; $("stEncoding").value = o.encoding;
    const preset = presetOf(o);
    $("stPreset").value = preset;
    $("stPresetWhat").textContent = preset === "custom"
      ? "Your own mix of the switches below."
      : PRESETS[preset].what;
  }
  // false (and why) when the options cannot be honoured for this listing.
  function regenerate() {
    try {
      // The box holds LF (a textarea normalizes CRLF); download restores the chosen line endings.
      generated = currentText(readOpts()).replace(/\r\n/g, "\n");
      $("stText").value = generated;
      paintImportFormat();
      paintActions();
      status(`${generated.split(/\r?\n/).filter(Boolean).length} lines: the complete function, including any padding hidden in the pane.`);
      return true;
    } catch (e) { status(e.message, true); paintActions(); return false; }
  }

  function build() {
    Panes.injectCss("sass-transfer-css", `
#sassTransferDialog { color:var(--fg); background:var(--bg); border:1px solid var(--border); border-radius:10px; width:min(860px,92vw); max-height:88vh; padding:16px 20px; box-sizing:border-box; }
#sassTransferDialog::backdrop { background:color-mix(in srgb, var(--bg) 65%, transparent); }
#sassTransferDialog h3 { margin:0 0 8px; font-size:max(min(14px, var(--chrome-floor, 10px)), calc(14px * var(--chrome-scale, 1))); }
#sassTransferDialog .st-row { display:flex; gap:10px 14px; flex-wrap:wrap; align-items:center; margin:6px 0; font-size:max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); }
#sassTransferDialog label { display:inline-flex; gap:5px; align-items:center; white-space:nowrap; max-width:100%; }
#sassTransferDialog label > select { min-width:0; }   /* a narrow window shrinks a select to its row, not past the dialog */
#sassTransferDialog .st-what { color:var(--muted); font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); margin:0 0 4px; white-space:normal; }
#sassTransferDialog details { font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); color:var(--muted); }
#sassTransferDialog details > summary { cursor:pointer; }
#sassTransferDialog textarea { box-sizing:border-box; width:100%; height:36vh; font-family:var(--mono); font-size:var(--code-font-size); line-height:1.5; color:var(--fg); background:var(--bg); border:1px solid var(--border); padding:10px; white-space:pre; }
#sassTransferDialog button, #sassTransferDialog select { color:var(--fg); background:var(--bg); border:1px solid var(--border); border-radius:5px; padding:3px 9px; font-size:var(--control-font-size); }
#sassTransferDialog button:disabled, #sassTransferDialog button[aria-disabled="true"] { opacity:.45; cursor:default; }
#sassTransferDialog .st-actions { display:flex; justify-content:flex-end; gap:8px; margin-top:8px; }
#sassTransferDialog .st-apply { border-color:var(--ok); color:var(--ok); }
#stStatus { white-space:pre-wrap; overflow-wrap:anywhere; margin:6px 0 0; min-height:1.4em; font-size:max(min(11.5px, var(--chrome-floor, 10px)), calc(11.5px * var(--chrome-scale, 1))); }
#stStatus.st-bad { color:var(--bad); }
`);
    dialog = document.createElement("dialog"); dialog.id = "sassTransferDialog";
    dialog.setAttribute("aria-label", "bulk SASS");
    document.body.append(dialog);
    // only the dialog's own cancel (Escape) closes it: a dismissed file picker's cancel bubbles up from #stFile
    dialog.addEventListener("cancel", e => { if (e.target !== dialog) return; e.preventDefault(); close(); });
    const opt = (v, l) => `<option value="${v}">${esc(l)}</option>`;
    dialog.innerHTML =  `<h3 id="stTitle"></h3>
<div class="st-row">
<label title="A preset sets the four switches below; changing one makes it custom" data-tip="help">style <select id="stPreset" aria-label="listing style">${Object.entries(PRESETS).map(([k, p]) => opt(k, p.label)).join("")}${opt("custom", "custom")}</select></label>
<label>branch targets <select id="stTargets" aria-label="branch target spelling">${Object.entries(TARGETS).map(([k, l]) => opt(k, l)).join("")}</select></label>
</div>
<div class="st-row">
<label title="A .L_x_1: line before the row it names (cuobjdump has none)" data-tip="help"><input type="checkbox" id="stLabels"> label lines</label>
<label title="A /*0010*/ comment before each row; without it, keep the row count on import" data-tip="help"><input type="checkbox" id="stAddr"> addresses</label>
<label title="The 128-bit instruction words as /* 0x${/* not a wait: an action label, input hint or layout measurement. */ "..."} */ comments, as nvdisasm prints them" data-tip="help"><input type="checkbox" id="stHex"> encodings</label>
<label title="A {S.. Y W. R. B..} span before each row, so the schedule survives the round trip" data-tip="help"><input type="checkbox" id="stCtrl"> control spans</label>
<details><summary>advanced</summary><div class="st-row">
<label>file encoding <select id="stEncoding">${opt("utf8", "UTF-8")}${opt("utf8bom", "UTF-8 with BOM")}${opt("utf16le", "UTF-16 LE with BOM")}</select></label>
<label>line endings <select id="stNewlines">${opt("lf", "LF")}${opt("crlf", "CRLF")}</select></label>
</div></details>
</div>
<p class="st-what" id="stPresetWhat"></p>
<div class="st-row">
<button type="button" id="stCopy">copy</button>
<button type="button" id="stPaste" title="Replace the text box with the clipboard" data-tip="help">paste</button>
<button type="button" id="stRevert" title="Discard the edits and regenerate from the listing on screen" data-tip="help">revert</button>
<button type="button" id="stDownload" title="Saves the text box; encoding and line endings are under advanced" data-tip="help">download</button>
<button type="button" id="stFileBtn" title="Load a text file into the text box (or drop one on the SASS pane)" data-tip="help">file${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button><input type="file" id="stFile" hidden accept=".sass,.txt,.hsass,text/plain">
</div>
<textarea id="stText" aria-label="SASS text" spellcheck="false" placeholder="the listing on screen; paste or load a replacement here"></textarea>
<div class="st-row">
<label>input <select id="stImportFormat">${opt("auto", "auto")}${opt("listing", "listing (labels or absolute targets)")}${opt("hsass", "editor rows ([0x..] origins)")}</select></label>
<label title="What an explicit control span means on Replace" data-tip="help">controls <select id="stControlMode">${opt("pins", "honour explicit spans; schedule the rest")}${opt("auto", "schedule everything")}${opt("manual", "every row as written")}</select></label>
<span id="stImportWhy" class="st-what"></span>
</div>
<p id="stStatus" role="status"></p>
<div class="st-actions"><button type="button" id="stCancel">Close</button><button type="button" class="st-apply" id="stAction" title="Assemble the text box as the whole function and activate it as a new history node" data-tip="help">Replace SASS</button></div>`;
    $("stCancel").onclick = close;
    $("stPreset").onchange = () => {
      const p = PRESETS[$("stPreset").value];
      if (!p) return;
      const o = Object.assign(readOpts(), p.opts);
      paintOpts(o); saveOpts(o); onOptsChanged();
    };
    dialog.querySelectorAll("#stTargets,#stLabels,#stAddr,#stHex,#stCtrl,#stEncoding,#stNewlines").forEach(el => {
      el.onchange = () => { const o = readOpts(); paintOpts(o); saveOpts(o); onOptsChanged(); };
    });
    $("stText").oninput = () => { paintImportFormat(); paintActions(); };
    $("stCopy").onclick = async () => {
      if (flashing($("stCopy"))) return;
      try { await toClipboard($("stText").value); flash($("stCopy"), "copied"); status("Copied to the clipboard."); }
      catch (e) { status(e.message, true); }
    };
    $("stPaste").onclick = async () => {
      try {
        let text;
        try { text = await navigator.clipboard.readText(); }
        catch (e) { throw new Error("The browser did not allow reading the clipboard. Paste into the text box with Ctrl+V (⌘V on a Mac)."); }
        if (!text) { status("The clipboard is empty.", true); return; }
        setText(text);
        status(`Pasted ${text.split(/\r?\n/).filter(Boolean).length} lines (${sniffImportFormat(text) === "hsass" ? "editor rows" : "listing"}).`);
      } catch (e) { status(e.message, true); }
    };
    $("stRevert").onclick = () => { if (regenerate()) status("Text box regenerated from the listing on screen."); };
    $("stDownload").onclick = () => {
      // Textareas normalize CRLF to LF; restore the selected line endings.
      const o = readOpts();
      const text = $("stText").value.replace(/\r?\n/g, o.newlines === "crlf" ? "\r\n" : "\n");
      const url = URL.createObjectURL(new Blob([encodeText(text, o.encoding)], { type: "text/plain" }));
      const a = document.createElement("a"); a.href = url;
      a.download = `${context.name}-${context.fn}-${presetOf(o)}.sass.txt`.replace(/[^\w.\-]/g, "_");
      a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    // the button opens the hidden picker, so file… is one Tab stop with its own ring and tip
    $("stFileBtn").onclick = () => $("stFile").click();
    $("stFile").onchange = e => { if (e.target.files[0]) readFile(e.target.files[0], SESSIONS.now()); e.target.value = ""; };
    dialog.ondragover = e => { e.preventDefault(); };
    dialog.ondrop = e => { e.preventDefault(); if (e.dataTransfer.files.length === 1) readFile(e.dataTransfer.files[0], SESSIONS.now()); };
    $("stAction").onclick = () => apply();
  }
  function onOptsChanged() {
    if ($("stText").value === generated) regenerate();
    else { paintActions(); status("The text box has edits. Press revert to regenerate it with these options.", false); }
  }

  function show(file) {
    if (!context || busy) return;
    const ctx = context, token = SESSIONS.begin();
    if (!dialog) build();
    $("stTitle").textContent = `bulk SASS · ${ctx.fn}`;
    importReady = null;
    paintOpts(bulkOpts());
    $("stControlMode").value = "pins";
    $("stImportFormat").value = "auto";
    if (!dialog.open) dialog.showModal();
    regenerate();
    if (file) readFile(file, token);
    prepareImport(ctx, token);
  }

  // Why the SASS cannot be replaced, in a visitor's preview and in the same demo for a signed-in person who waits for a
  // seat (line.js KLine), whose own workspace takes a replacement
  const PREVIEW_IMPORT_WHY = "This is a preview, so replacing the SASS needs an account. Sign in or register to " +
    "replace it.";
  // ...and where sign-up needs an invite (preview.js byInvite), which offers no registration but says why
  const INVITE_IMPORT_WHY = "This is a preview, so replacing the SASS needs an account. Sign in to replace it.";
  const LINE_IMPORT_WHY = "This is an example, so replacing the SASS waits for your own workspace, which opens " +
    "once you have a seat.";
  async function prepareImport(ctx, token) {
    const why = $("stImportWhy");
    if (Panes.preview()) {
      why.textContent = window.KLine && KLine.on() ? LINE_IMPORT_WHY
        : window.KPreview && KPreview.byInvite() ? INVITE_IMPORT_WHY + " " + KPreview.NOT_PUBLIC : PREVIEW_IMPORT_WHY;
      return;
    }
    KElapsed.show(why, "checking whether this serve can take a replacement…", true, performance.now());
    try {
      const caps = await Panes.fetchPatches(ctx.name);
      const apiStatus = await Panes.probeStatus();
      if (!token.live()) return;
      // Look mode: a replacement would rewrite the working copy's cubin.
      if (window.KSubject?.looking?.())
        throw new Error("an earlier state is on screen, read-only (Back to working, in the state bar).");
      // A kernel's reference twin (AppLive.twinKernel): each build of its kernel rebuilds it, dropping a replacement.
      const twin = window.AppLive?.twinKernel?.(ctx.name);
      if (twin)
        throw new Error("this is " + twin + "'s reference. Each build of " + twin + " rebuilds it, so replace the " +
                        "SASS of " + twin + " instead.");
      if (!apiStatus?.allow_run || !caps?.sass_import_available || !caps?.cubin)
        throw new Error(caps?.sass_textedit_unavailable_why || "Replace SASS needs a live serve with SASS import support and a compiled cubin.");
      const dump = await Panes.httpPost("api/sass_textedit", { name: ctx.name, function: ctx.fn, dump_only: true, base: true },
                                        { signal: token.signal });
      if (!token.live()) return;
      if (!dump.json?.ok || !dump.json.base_sha256) throw new Error(dump.json?.error || "Could not load the original binary stamp.");
      importReady = { sha: dump.json.base_sha256 };
      why.textContent = "Replace SASS assembles the text box as the whole function. Address-free text must keep the instruction count; run, time, timeline and profile then use the replacement, and binary history can undo it.";
      paintActions();
    } catch (e) {
      if (!token.live()) return;
      importReady = null;
      why.textContent = `Replace SASS is unavailable: ${e.message}`;
      paintActions();
    }
  }

  async function apply() {
    if (Panes.preview()) { KPreview.ask(); return; }
    if (busy || !importReady || !context) return;
    const ctx = context, token = SESSIONS.now(), sha = importReady.sha;
    const text = $("stText").value;
    if (!text.trim()) { status("Paste, load or generate SASS first.", true); return; }
    let format = $("stImportFormat").value;
    if (format === "auto") format = sniffImportFormat(text);
    const mode = $("stControlMode").value;
    busy = true;
    dialog.querySelectorAll("input,select,button,textarea").forEach(el => el.disabled = true);
    status("Assembling the replacement, checking the binary and activating SASS history…", false, true);
    try {
      // The edit-mode draft targets the rows this replacement retires: stop its idle apply and forget it.
      window.SassEditor?.discardDraft?.(ctx.fn, false);
      const result = await Panes.httpPost("api/sass_textedit", { name: ctx.name, function: ctx.fn,
        text, base_sha256: sha, import_format: format, ctrl: { mode } });
      const out = result.json;
      if (!out?.ok || out.op !== "apply") throw new Error(out?.error || `Replace failed (HTTP ${result.status}).`);
      if (context.file === ctx.file) {
        window.SassEdit?.historyChanged?.(out);
        const refreshed = await window.AppLive?.refreshActiveSass?.({ name: ctx.name, target: out });
        if (!refreshed?.ok) throw new Error(`Replacement applied, but refreshing the pane failed: ${refreshed?.error || "reload the artifact"}`);
        window.SassEditor?.discardDraft?.(ctx.fn);
      }
      const verdict = out.sched_verify?.summary?.verdict;
      const advisory = verdict && verdict !== "ok" ? ` Scheduler advisory: ${verdict}; inspect the control words in edit mode.` : "";
      status(`Replacement applied (p${out.active_patch ?? out.patch_id}). Run, time, timeline and profile now use this SASS.${advisory}`, !!advisory);
      generated = "";                       // the box is now a replacement, not the listing
    } catch (e) { status(e.message, true); }
    finally {
      busy = false;
      dialog.querySelectorAll("input,select,button,textarea").forEach(el => el.disabled = false);
      if (token.live()) paintActions();
    }
  }
  window.SassTransfer = { ...api, setContext, show, currentText };
})();
