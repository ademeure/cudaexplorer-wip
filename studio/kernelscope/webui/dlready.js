"use strict";
// window.DlReady: "Auto-download .ncu-rep" (docs/OUTPUT_PANE.md "Auto-download .ncu-rep"). With the option on, a new
// NCU profile's .ncu-rep is saved through the browser once, as soon as the reply names it; the card's own download
// button stays where it is, so a download the browser blocked is one click away. The option is the setting
// launch.profileAutoDownload, and its one control sits beside that button (outputpane_profile.js). A run's .h5 is
// never saved by itself: "after run" opens it in the H5 pane instead.
(function (root) {
  const SETTING = "launch.profileAutoDownload";
  // key -> {state: pending|done|failed, name, error}. Never trimmed: a forgotten key downloads again when its result
  // is admitted again, and an entry is a few short strings, so a page holds thousands without notice.
  const STARTED = new Map();
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function on() {
    try { return !!(root.KSettings && root.KSettings.get(SETTING) === true); } catch (e) { return false; }
  }
  // A profile asks for the raw report when this option will save it, or when the "next profile keeps .ncu-rep" box
  // is ticked.
  function wantReportOf(keep, dl) { return !!dl || !!keep; }
  function wantReport(keep) { return wantReportOf(keep, on()); }

  // One key per report: a profile's report is named by its download route (its run id).
  function ncuKey(rep) {
    return rep && rep.stored && rep.download ? "ncu:" + (rep.plain_download || rep.download) : "";
  }
  // True the first time a key is seen: each report downloads at most once, however often a pane repaints.
  // `file` names the file in a page notice when its mark is gone (settle).
  function claim(key, file) {
    if (!key || STARTED.has(key)) return false;
    STARTED.set(key, { state: "pending", file: file || "", startedAt: performance.now() });
    return true;
  }
  function stateOf(key) { return (key && STARTED.get(key)) || null; }
  function settle(key, st) {
    const was = STARTED.get(key) || {};
    STARTED.set(key, Object.assign({ file: was.file }, st));
    // the mark repaints in place; a pane painted since the start already carries the newest state
    const shown = repaintMarks(key);
    // A newer result replaced the card that showed this mark: a failure is never left unsaid.
    if (shown || st.state !== "failed" || !root.KStateBar || !root.KStateBar.toast) return;
    notice("Automatic download of " + (st.name || was.file || "the .ncu-rep") + " failed: " + (st.error || ""));
  }
  // The state bar has one notice slot. These lines never replace a notice that holds an action (an Undo): they wait
  // for it to close. Lines that arrive meanwhile, or while an earlier download notice still shows, show together.
  const NOTICES = [];
  let SHOWN = null, noticeTimer = null;
  function notice(line) {
    NOTICES.push(line);
    if (!noticeTimer) noticeTimer = setTimeout(flushNotices, 0);
  }
  function flushNotices() {
    noticeTimer = null;
    const SB = root.KStateBar;
    if (!NOTICES.length || !SB || !SB.toast) return;
    const st = SB.toastState ? SB.toastState() : { open: false, action: false, text: "" };
    if (st.action) { noticeTimer = setTimeout(flushNotices, 1000); return; }
    const lines = (st.open && SHOWN && st.text === SHOWN.text ? SHOWN.lines : []).concat(NOTICES.splice(0));
    const text = lines.join(" · ");
    SB.toast(text, { kind: "bad", ms: 15000 });
    SHOWN = { text, lines };
  }

  // Repaints the marks on the page from their downloads' state, of one key or of all: a card held aside while history
  // was on screen missed its settle (outputpane_profile.js syncAutoDl calls this when it comes back).
  function repaintMarks(key) {
    const doc = root.document;
    let shown = 0;
    if (!doc || !doc.querySelectorAll) return 0;
    doc.querySelectorAll(".op-autodl").forEach((el) => {
      const k = el.dataset.dlkey;
      if (k && (key === undefined || k === key)) { el.outerHTML = markHtml(k); shown++; }
    });
    return shown;
  }
  // The mark beside the download button: nothing until this page started that report's download. Its words are short
  // so the card's title keeps the kernel's name; the file and the reason are in its tip.
  function markHtml(key) {
    const st = stateOf(key);
    if (!st) return "";
    const k = ` data-dlkey="${esc(key)}"`;
    // Status tips, not help: they show while help tips are off. The mark takes focus, so a keyboard reaches its tip
    // (tooltips.js opens a tip on focus). Its word goes before its sign does: a line too narrow for "✓ saved" wraps
    // the word onto a hidden second row (style.css .op-autodl), leaving the bare sign.
    const mark = (cls, tip, sign, word) => `<span class="op-autodl${cls}"${k} tabindex="0" role="note" ` +
      `title="${esc(tip)}" aria-label="${esc(tip)}"><span class="op-autodl-g">${sign}</span>` +
      `<span class="op-autodl-w">${word}</span></span>`;
    if (st.state === "pending")
      return mark("", "Saving " + (st.file || "the .ncu-rep") + " to your computer", "",
        root.KElapsed.wait("saving…", st.startedAt));
    if (st.state === "failed")
      return mark(" op-autodl-bad", "Automatic download of " + (st.name || st.file || "the .ncu-rep") + " failed: " +
        (st.error || "no reason given") + ". The download button saves the same file.", "&#10007;", "failed");
    return mark(" op-autodl-ok", "Saved automatically as " + (st.name || "") +
      "; if the browser blocked it, the download button saves the same file", "&#10003;", "saved");
  }
  // The serve unpacks a stored .ncu-repz, so the file saved is the plain .ncu-rep Nsight Compute opens.
  function savedName(rep) {
    return String((rep && rep.filename) || "profile.ncu-rep").replace(/\.ncu-repz$/, ".ncu-rep");
  }
  // Fetched, not linked: a refusal reads as a failure, never a file named .ncu-rep.
  async function saveNcu(key, rep) {
    const url = rep.plain_download || rep.download;
    const href = String(url).charAt(0) === "/" && String(url).charAt(1) !== "/"
      ? String(url).slice(1) : String(url);       // relative, so a gateway mount resolves it
    const name = savedName(rep);
    let res, blob;
    try { res = await fetch(href, { cache: "no-store" }); }
    catch (e) { return settle(key, { state: "failed", error: "server unreachable" }); }
    if (!res.ok) {
      let msg = "HTTP " + res.status;
      try { msg = (await res.json()).error || msg; } catch (e) { /* not JSON */ }
      return settle(key, { state: "failed", error: msg });
    }
    // the body can still fail mid-read (a dropped connection): that is a failed download, never a pending one
    try { blob = await res.blob(); }
    catch (e) { return settle(key, { state: "failed", error: "the download broke off: " + (e && e.message || e) }); }
    saveBlob(blob, name);
    settle(key, { state: "done", name });
  }
  function saveBlob(blob, name) {
    const url = URL.createObjectURL(blob);
    const a = root.document.createElement("a");
    a.href = url;
    a.download = name;
    root.document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  }
  // OutputPane.acceptResult hands every admitted new result here; only a new profile's stored report downloads, and
  // a stored result (history) never does.
  function offer(kind, r, ctx) {
    const c = ctx || {};
    if (kind !== "profile" || !on() || c.stored || c.invalidated || !r || r.ok !== true) return false;
    const key = ncuKey(r.report);
    if (!claim(key, savedName(r.report))) return false;
    saveNcu(key, r.report);
    return true;
  }
  const API = { SETTING, on, wantReport, wantReportOf, ncuKey, claim, stateOf, markHtml, repaintMarks, offer, saveBlob };
  root.DlReady = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})(typeof window !== "undefined" ? window : globalThis);
