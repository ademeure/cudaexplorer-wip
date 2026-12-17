"use strict";
// window.SrcTransfer: the source pane's copy / bulk / revert strip. bulk exports this file or every project file as one
// bundle (clipboard or download) and imports pasted, uploaded or dropped text (a bundle splits back into tabs), optionally
// building at once; copy reuses bulk's last options (src.bulkOpts); revert puts the last built text back as an edit.
// Bundles mark each file with a `// ==== file: <path>` line; the format has no escape on purpose (readable, greppable)
// and the dialog says so. joinBundle/splitBundle are pure (tests/js_srctransfer.mjs). It owns only the
// Panes.ensureEl("srcTransfer") span; app.js hands over files and model keys through init().
(function () {
  const SEP = "// ==== file: ";
  const HEADER = /^\/\/ ==== file: (.+?)\r?$/;

  function joinBundle(files) {           // [{path, text}] -> string
    return (files || []).map(f => {
      const t = f.text == null ? "" : String(f.text);
      return SEP + f.path + "\n" + t + (t.endsWith("\n") || !t.length ? "" : "\n");
    }).join("");
  }
  // No header line: one entry with path null (the current file); non-blank text before the first header is one too.
  function splitBundle(text) {
    const lines = String(text == null ? "" : text).split("\n");
    const out = [];
    let cur = null, buf = [];
    // The newline before a header was the previous file's own final newline (join wrote it).
    const flush = (atHeader) => {
      if (cur === null) {
        const pre = buf.join("\n");
        if (pre.trim()) out.push({ path: null, text: pre });
      } else out.push({ path: cur, text: buf.join("\n") + (atHeader && buf.length ? "\n" : "") });
      buf = [];
    };
    let any = false;
    for (const ln of lines) {
      const m = HEADER.exec(ln);
      if (m) { flush(true); cur = m[1].trim(); any = true; continue; }
      buf.push(ln);
    }
    if (!any) return [{ path: null, text: String(text == null ? "" : text) }];
    flush(false);
    return out;
  }

  const API = { joinBundle, splitBundle, SEP };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof window === "undefined") return;

  // ------------------------------------------------------------- browser
  const $ = (id) => document.getElementById(id);
  const esc = (typeof escHtml === "function") ? escHtml
    : (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  let H = null, strip = null, dlg = null, status = null;
  const opts = () => Object.assign({ scope: "file", build: false }, KSettings.get("src.bulkOpts") || {});
  const setOpts = (o) => KSettings.set("src.bulkOpts", Object.assign(opts(), o));
  const editable = () => !!(window.LiveEdit && LiveEdit.editable && LiveEdit.editable());
  const projectFiles = () => (H.files() || []).filter(f => f && !f.library);
  const activeDef = () => projectFiles().find(f => f.path === H.active()) || null;
  const baseOf = (p) => String(p).slice(String(p).lastIndexOf("/") + 1);

  function textOf(path) {
    const k = H.docKey(path);
    const t = (k && window.SrcView && SrcView.isReady()) ? SrcView.textOf(k) : null;
    if (t != null) return t;
    const fd = projectFiles().find(f => f.path === path);
    return fd ? (fd.orig_source || "") : "";
  }
  function setText(path, text) {
    const k = H.docKey(path);
    if (!k || !window.SrcView || !SrcView.isReady()) return false;
    // A never-opened file's model starts from its built text, so undo returns to it.
    if (SrcView.textOf(k) == null) {
      const fd = projectFiles().find(f => f.path === path);
      SrcView.ensure(k, fd ? (fd.orig_source || "") : "");
    }
    SrcView.setTextFor(k, text);
    return true;
  }
  // what an export holds, for the given scope
  function exportText(scope) {
    const fd = activeDef();
    if (scope === "all") {
      return joinBundle(projectFiles().map(f => ({ path: f.path, text: textOf(f.path) })));
    }
    return fd ? textOf(fd.path) : "";
  }
  function exportName(scope) {
    const fd = activeDef();
    if (scope === "all") {
      const main = projectFiles()[0];
      return (main ? baseOf(main.path).replace(/\.[^.]*$/, "") : "sources") + ".bundle.cu";
    }
    return fd ? baseOf(fd.path) : "source.cu";
  }

  async function toClipboard(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (e) { /* fall through to the selection path */ }
    try {
      const ta = document.createElement("textarea");
      ta.value = text; ta.setAttribute("readonly", "");
      ta.style.position = "fixed"; ta.style.left = "-9999px";
      // Inside the open modal dialog (elements outside it are inert), else beside the copy button when it shows: the
      // select takes the focus, and out of a drawer that copy keeps open it would close it. The focus then goes
      // back. The button is found where it is now, because a narrow header moves it into the drawer without the
      // rest of the strip. From the command palette with the button hidden: the body then.
      const back = document.activeElement, btn = $("srcCopyBtn");
      ((dlg && dlg.open) ? dlg : (btn && btn.getClientRects().length ? btn.parentElement : document.body)).appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      if (back && back !== document.body && back.isConnected && back.focus) back.focus({ preventScroll: true });
      return ok;
    } catch (e) { return false; }
  }
  function download(text, name) {
    const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
    const a = document.createElement("a");
    a.href = url; a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // Returns {applied: [paths], skipped: [{path, why}], note}.
  function importText(text) {
    const entries = splitBundle(text);
    const files = projectFiles();
    const res = { applied: [], skipped: [], note: "" };
    const fd = activeDef();
    if (!fd) { res.note = "no source file is open"; return res; }
    const named = entries.filter(e => e.path != null);
    if (!named.length) {                  // plain text: the current file
      if (setText(fd.path, entries[0].text)) res.applied.push(fd.path);
      else res.skipped.push({ path: fd.path, why: "editor not ready" });
      return res;
    }
    if (entries.some(e => e.path == null)) res.note = "text before the first file line was ignored";
    named.forEach(e => {
      let f = files.find(x => x.path === e.path);
      if (!f) {
        const same = files.filter(x => baseOf(x.path) === baseOf(e.path));
        if (same.length === 1) f = same[0];
        else if (same.length > 1) { res.skipped.push({ path: e.path, why: "several project files share that name" }); return; }
      }
      if (!f) { res.skipped.push({ path: e.path, why: "not a file of this project (add files in the Project pane)" }); return; }
      if (setText(f.path, e.text)) res.applied.push(f.path);
      else res.skipped.push({ path: f.path, why: "editor not ready" });
    });
    return res;
  }
  // The step after the build this dialog starts, a Build press: the one a press arms (liveedit.js armedNow), so
  // nothing with auto off, or with "also on manual builds" off.
  const stepAfter = () => LiveEdit.armedMode(false);
  function buildNow() {
    const go = $("edGo");
    if (!editable() || !go) return false;
    go.click();
    return true;
  }
  // A project-only file reverts to its doc text.
  function revert() {
    const fd = activeDef();
    if (!fd) return say("no source file is open");
    const built = fd.orig_source || "";
    if (textOf(fd.path) === built) {
      answer("srcRevertBtn", "no edits", false);
      return say("already the built text");
    }
    if (!setText(fd.path, built)) return say("editor not ready");
    answer("srcRevertBtn", "reverted", true);
    say("reverted " + baseOf(fd.path) + " to the last built text (undo restores the edit)");
  }
  async function copy() {
    const o = opts();
    const t = exportText(o.scope);
    const ok = await toClipboard(t);
    answer("srcCopyBtn", ok ? "copied" : "failed", ok);
    const msg = ok
      ? `copied ${o.scope === "all" ? projectFiles().length + " files as one bundle" : baseOf(activeDef()?.path || "")} to the clipboard`
      : "The browser refused the clipboard. Use the menu beside Copy in Source to download the text.";
    say(msg);
    if (!ok && !$("srcCopyBtn")?.getClientRects().length) KStateBar.toast(msg, { kind: "bad" });
  }
  // The button briefly shows a tick or cross and the result in its tooltip, even inside the drawer.
  const COPY_TIP = () => "Copy (last options: " + (opts().scope === "all" ? "the whole project" : "this file") + ")";
  const REVERT_TIP = "Revert: put the last built text back into this file (undo restores the edit)";
  function answer(id, word, ok) {
    KToolbar.said($(id), word, ok, id === "srcCopyBtn" ? COPY_TIP : () => REVERT_TIP);
  }
  // the bulk button's own (help) title; say() lends the button a message
  const BULK_TIP = "Export or import the source: this file or the whole project";
  let sayTimer = null;
  function say(msg) {
    if (status && dlg && dlg.open) { status.textContent = msg; return; }
    const b = $("srcBulkBtn");
    if (!b) return;
    // The message is info while it shows; the help title comes back from the constant after (a second message inside 4 s
    // must not restore the first).
    b.dataset.say = msg; b.title = msg; delete b.dataset.tip;
    clearTimeout(sayTimer);
    sayTimer = setTimeout(() => { delete b.dataset.say; b.title = BULK_TIP; b.dataset.tip = "help"; }, 4000);
  }

  // ------------------------------------------------------------- dialog
  function ensureDialog() {
    if (dlg) return dlg;
    dlg = document.createElement("dialog");
    dlg.className = "srct";
    dlg.setAttribute("aria-label", "Source copy and bulk transfer");
    dlg.innerHTML =  `
      <div class="srct-head"><h3>source · copy / bulk</h3>
        <button type="button" class="se-btn srct-x" id="srctClose" aria-label="Close" title="Close (Esc)" data-tip="help">✕</button></div>
      <section class="srct-sec" aria-label="export">
        <h4>export</h4>
        <div class="srct-row">
          <label><input type="radio" name="srctScope" value="file"> current file <span id="srctFileName"></span></label>
          <label><input type="radio" name="srctScope" value="all"> all project files as one bundle <span id="srctFileCount"></span></label>
        </div>
        <textarea id="srctOut" class="srct-text" readonly spellcheck="false" aria-label="export text"></textarea>
        <div class="srct-row">
          <button type="button" class="se-btn" id="srctCopy">copy to clipboard</button>
          <button type="button" class="se-btn" id="srctDownload">download</button>
          <span class="srct-note">A bundle is every file after a <code>${esc(SEP)}&lt;path&gt;</code> line. Paste one back and each file returns to its tab. A file whose text holds such a line splits there.</span>
        </div>
      </section>
      <section class="srct-sec" aria-label="import">
        <h4>import</h4>
        <textarea id="srctIn" class="srct-text" spellcheck="false" placeholder="paste a file or a bundle here, or drop files on this box" aria-label="import text"></textarea>
        <div class="srct-row">
          <button type="button" class="se-btn" id="srctUpload">upload file${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button>
          <input type="file" id="srctFile" multiple hidden>
          <label><input type="checkbox" id="srctBuild"> build right after import <span id="srctAfter"></span></label>
          <button type="button" class="se-btn srct-go" id="srctApply">replace editor text</button>
        </div>
        <div class="srct-status" id="srctStatus" role="status" aria-live="polite"></div>
      </section>`;
    document.body.appendChild(dlg);
    status = dlg.querySelector("#srctStatus");
    dlg.querySelector("#srctClose").onclick = () => dlg.close();
    dlg.querySelectorAll("input[name=srctScope]").forEach(r => {
      r.onchange = () => { setOpts({ scope: r.value }); paintExport(); };
    });
    dlg.querySelector("#srctBuild").onchange = (e) => setOpts({ build: !!e.target.checked });
    dlg.querySelector("#srctCopy").onclick = async () => {
      const ok = await toClipboard(dlg.querySelector("#srctOut").value);
      say(ok ? "copied to the clipboard" : "the browser refused the clipboard; select the text and copy it by hand, or download");
    };
    dlg.querySelector("#srctDownload").onclick = () => {
      const o = opts();
      download(dlg.querySelector("#srctOut").value, exportName(o.scope));
      say("downloaded " + exportName(o.scope));
    };
    const fileInput = dlg.querySelector("#srctFile");
    dlg.querySelector("#srctUpload").onclick = () => fileInput.click();
    fileInput.onchange = () => { takeFiles(fileInput.files); fileInput.value = ""; };
    const ta = dlg.querySelector("#srctIn");
    ta.addEventListener("dragover", (e) => { e.preventDefault(); ta.classList.add("srct-drop"); });
    ta.addEventListener("dragleave", () => ta.classList.remove("srct-drop"));
    ta.addEventListener("drop", (e) => {
      e.preventDefault(); ta.classList.remove("srct-drop");
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) takeFiles(e.dataTransfer.files);
    });
    dlg.querySelector("#srctApply").onclick = () => apply(ta.value);
    // Escape closes the dialog and nothing else.
    dlg.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); } });
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
    return dlg;
  }
  // several files land as a bundle named after each file; one lands as is. A file that is not UTF-8 lands none of them:
  // its words (pairfolder.js utf8FileText) say so and to save it as UTF-8, and the box keeps what it held.
  async function takeFiles(list) {
    const files = [...list];
    let texts;
    try { texts = await Promise.all(files.map(f => window.PairFolder.logic.utf8FileText(f))); }
    catch (err) { return say(String((err && err.message) || err)); }
    const ta = dlg.querySelector("#srctIn");
    ta.value = files.length === 1 ? texts[0]
      : joinBundle(files.map((f, i) => ({ path: f.name, text: texts[i] })));
    say(files.length + " file" + (files.length === 1 ? "" : "s") + " loaded; press replace editor text");
  }
  function apply(text) {
    if (!String(text || "").trim()) return say("nothing to import");
    const r = importText(text);
    let msg = r.applied.length
      ? "replaced " + r.applied.map(baseOf).join(", ")
      : "nothing replaced";
    if (r.skipped.length) msg += " · skipped " + r.skipped.map(s => `${s.path} (${s.why})`).join("; ");
    if (r.note) msg += " · " + r.note;
    if (r.applied.length && opts().build) {
      const ok = buildNow();
      msg += ok ? (stepAfter() ? " · building (the strip's After build step follows)" : " · building")
                : " · not built: the serve does not build here";
    }
    say(msg);
    if (r.applied.length && !r.skipped.length) dlg.close();
  }
  function paintExport() {
    const o = opts(), fd = activeDef(), n = projectFiles().length;
    dlg.querySelectorAll("input[name=srctScope]").forEach(r => { r.checked = r.value === o.scope; });
    dlg.querySelector("#srctFileName").textContent = fd ? "(" + baseOf(fd.path) + ")" : "(none)";
    dlg.querySelector("#srctFileCount").textContent = "(" + n + ")";
    dlg.querySelector("#srctOut").value = exportText(o.scope);
    dlg.querySelector("#srctBuild").checked = !!o.build;
    const after = stepAfter();
    // The build loop's own words for its step.
    const opt = document.querySelector('#edAutoRun option[value="' + after + '"]');
    dlg.querySelector("#srctAfter").textContent = editable()
      ? "(then: " + ((opt && opt.value === after ? opt.textContent : after) || "build only") + ")"
      : "(no build on this host)";
    dlg.querySelector("#srctApply").disabled = !fd;
  }
  function open() {
    ensureDialog();
    paintExport();
    status.textContent = "";
    if (!dlg.open) dlg.showModal();
  }

  // -------------------------------------------------------------- strip
  // One split button and one icon in the header row: the copy icon copies with the
  // options the dialog used last, the caret beside it opens the export and import dialog ("bulk"), and revert is an
  // icon of its own. Each is a toolbar item, so a narrow header moves revert into the drawer before copy. There,
  // copy and revert keep the drawer open (docs/TOOLBAR.md), and bulk's dialog closes it.
  function init(hooks) {
    H = hooks;
    strip = Panes.ensureEl("srcTransfer", "#srcPane h2", "span");
    if (!strip) return;
    const icon = (name, size) => KIcons.svg(name, { size: size || 14 });
    strip.innerHTML =
      `<span class="tb-split" data-tb-id="copy" data-tb-prio="55">` +
      `<button type="button" class="se-btn tb-icon" id="srcCopyBtn" data-word="copy" aria-label="Copy the source" data-tip="help">${icon("copy")}</button>` +
      `<button type="button" class="se-btn tb-caret" id="srcBulkBtn" data-word="bulk" aria-label="Export or import the source" title="${esc(BULK_TIP)}" data-tip="help">${icon("chevron", 11)}</button>` +
      `</span>` +
      `<button type="button" class="se-btn tb-icon" id="srcRevertBtn" data-tb-id="revert" data-tb-prio="35" data-word="revert" ` +
      `aria-label="Revert to the last built text" title="${esc(REVERT_TIP)}" data-tip="help">${icon("undo")}</button>`;
    $("srcCopyBtn").onclick = copy;
    $("srcBulkBtn").onclick = open;
    $("srcRevertBtn").onclick = revert;
    const paintCopy = () => {
      const b = $("srcCopyBtn");
      if (!b.dataset.said) b.title = COPY_TIP();
    };
    KSettings.on("src.bulkOpts", paintCopy);
    paintCopy();
  }

  window.SrcTransfer = Object.assign(API, { init, open, copy, revert, importText, exportText });
})();
