"use strict";
// SASS-header `edit` toggle for the whole-function SASS editor (edit mode of
// the SASS pane, sasseditor.js). There is no inline editing card by design:
// the toggle swaps the listing for the Monaco editor.

(function () {
  let NAME = null, LIVE = false, PATCHES = null;
  const READS = Panes.latest();   // the latest patches read wins; a new kernel supersedes it
  let PROBED = false;     // /api/patches has answered (or failed) for NAME
  // The Edit button's tip in a visitor's preview, and in the same demo for a signed-in person who waits for a seat
  // (line.js KLine), whose editing opens once they have one
  const PREVIEW_TIP = "Edit this function's SASS. In this preview, editing asks you to sign in or register first.";
  // ...and where sign-up needs an invite (preview.js byInvite), which offers no registration but says why
  const INVITE_TIP = "Edit this function's SASS. In this preview, editing asks you to sign in first.";
  const LINE_TIP = "Edit this function's SASS. Editing opens in your own workspace once you have a seat.";

  const canEdit = () => !!(
    Panes.allowRun() && LIVE && PATCHES && PATCHES.cubin &&
    PATCHES.sass_textedit_available && window.SassEditor);

  const chipEl = () => Panes.ensureEl("steChip", "#sassPane h2", "span");
  // The kernel whose reference twin is on screen (app_nav.js twinOfFile), else "": its SASS is rebuilt with that
  // kernel's every build, so it is not edited here.
  const twinOf = () => (NAME && window.AppLive && AppLive.twinKernel && AppLive.twinKernel(NAME)) || "";

  function paint() {
    const el = chipEl();
    if (!el) return;
    const preview = Panes.preview() && !!NAME;
    if (!canEdit() && !preview) {
      el.innerHTML = "";
      // no toggle, so nothing could bring the listing back: leave edit mode
      // once the capability probe has settled (a read-only or non-live
      // artifact, a serve without the text editor). During the probe the
      // mode stays, so a switch between two editable kernels keeps it.
      const settled = !!Panes.statusSync() && (!Panes.allowRun() || !LIVE || PROBED);
      if (settled && window.SassEditor && SassEditor.isOpen && SassEditor.isOpen()) SassEditor.hide();
      return;
    }
    Panes.injectCss("ste-launcher-css", `
#steChip, #nsdChip { flex: none; }
#steChip { margin-left: 8px; }
.ste-btn { background:none; border:1px solid var(--cb48ef0); color:var(--ccbb4ef);
  border-radius:6px; padding:1px 8px; cursor:pointer;
  font:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))/1.35 ui-monospace,SFMono-Regular,Menlo,monospace; }
.ste-btn:hover:not(:disabled) { background:var(--cb48ef018); color:var(--ceadcff); }
.ste-btn:disabled { opacity:.55; cursor:not-allowed; }
.ste-btn[aria-pressed="true"] { background:var(--cb48ef018); color:var(--ceadcff); border-color:var(--ceadcff); }
`);
    if (preview) {
      // the preview: the toggle stays where a person finds it, and its press asks a visitor to sign in (preview.js
      // ask, which opens the line's box for a person in line)
      if (!el.querySelector("#steToggle")) el.innerHTML = `<button type="button" class="ste-btn" id="steToggle" data-tip="help">edit</button>`;
      const btn = el.querySelector("#steToggle");
      btn.onclick = () => KPreview.ask();
      btn.title = window.KLine && KLine.on() ? LINE_TIP
        : window.KPreview && KPreview.byInvite() ? INVITE_TIP + " " + KPreview.NOT_PUBLIC : PREVIEW_TIP;
      return;
    }
    const twin = twinOf();
    if (twin) {
      if (window.SassEditor && SassEditor.isOpen && SassEditor.isOpen()) SassEditor.hide();
      el.innerHTML = `<button type="button" class="ste-btn" id="steToggle" disabled title="${Panes.esc(
        "This is " + twin + "'s reference. Each build of " + twin + " rebuilds it, so edit the SASS of " + twin +
        " instead.")}">edit</button>`;
      return;
    }
    const on = !!(window.SassEditor && SassEditor.isOpen && SassEditor.isOpen());
    // the live toggle is updated in place, so a press that opens or closes the editor keeps the focus on it
    let btn = el.querySelector("#steToggle:not(:disabled)");
    if (!btn) {
      el.innerHTML = `<button type="button" class="ste-btn" id="steToggle" data-tip="help">edit</button>`;
      btn = $("steToggle");
      btn.onclick = (e) => SassEditor.toggle(e);
    }
    btn.setAttribute("aria-pressed", String(on));
    btn.title = on ? "Back to the listing; the draft is kept"
      : window.Boundary?.cudaOnlyReason?.(window.AppLive?.arch?.()) ||
        "Edit this function's SASS in place; Apply repairs control words and activates it";
  }
  if (typeof document !== "undefined")
    document.addEventListener("kscope:sass-edit-mode", () => paint());

  async function refresh() {
    const name = NAME, ask = READS.begin();
    const patches = await Panes.fetchPatches(name);
    if (!ask.live() || name !== NAME) return;
    // A rebuild's pre-verify view has no patch stack yet (null without a trip): the kernel's last answer stands
    // until the verdict re-asks (kscope:verdict-adopted), so the toggle does not leave the header meanwhile.
    if (!patches && PATCHES && window.AppLive && AppLive.isPreVerify && AppLive.isPreVerify()) return;
    PATCHES = patches;
    PROBED = true;
    paint();
  }

  // each status as it lands repaints the toggle, and the first one with a serve asks for the kernel's patches
  Panes.onStatus((st, came) => {
    paint();
    if (came && Panes.allowRun() && LIVE && NAME) refresh();
  });

  function setKernel(data, file, meta) {
    const name = String(file || "").replace(/\.json$/, "");
    const live = window.AppLive && AppLive.isLive
      ? AppLive.isLive(meta, file) : !!(meta && meta.live);
    // A rebuild of the kernel on screen keeps its last answer until /api/patches answers again; another kernel,
    // or the same one turned read-only (a look), starts unprobed.
    if (name !== NAME || live !== LIVE) { PATCHES = null; PROBED = false; }
    NAME = name;
    LIVE = live;
    READS.cancel();
    if (window.SassEditor) SassEditor.setKernel(data, file, meta);
    paint();
    if (Panes.allowRun() && LIVE) refresh();
  }

  // The document arrives on the subject bus; the payload comes from
  // AppLive.artifact().
  if (typeof document !== "undefined") {
    document.addEventListener("kscope:subject", (e) => {
      const d = e && e.detail;
      if (!d || d.phase !== "prepare") return;
      const a = window.AppLive && AppLive.artifact && AppLive.artifact();
      if (a) setKernel(a.data, a.file, a.entry);
    });
    // the verified artifact replaced the early view in place: re-ask
    document.addEventListener("kscope:verdict-adopted", (e) => {
      const f = e && e.detail && e.detail.file;
      if (f && String(f).replace(/\.json$/, "") === NAME && Panes.allowRun() && LIVE)
        refresh();
    });
  }

  window.SassTextEdit = { setKernel,
    // observation seam for the subject-bus deletion gate
    subject: () => NAME };
})();
