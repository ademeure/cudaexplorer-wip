"use strict";
// aboutbox.js — window.KAbout: what build is running (docs/CHROME.md, "About").
//
// The help menu's "About KernelScope" row opens a small dialog: its title and the owner's own text,
// from the About of webui/first_words.md (first_words.js), then the status op's `build` block
// (lineinfo_split/build_info.py): the commit, linked when the deploy named its repo, the
// release, when it was built and deployed, the host, and the kerneltools and KernelBox it runs
// with. The deploy stamps every value; the page computes none of them. An unstamped serve (a dev
// checkout) says so once, and a value the deploy set wrongly is named, never shown.
(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => escHtml(s == null ? "" : s);   // fmt.js
  const words = (k) => (window.KFirstWords ? KFirstWords.get("about", k) : "");
  // "2026-10-17T15:04:00Z" reads as "2026-10-17 15:04 UTC"; its age rides on hover
  const when = (iso) => String(iso).replace("T", " ").replace(/:\d\dZ$/, " UTC");
  function ago(iso) {
    const s = (Date.now() - Date.parse(iso)) / 1000;
    if (!Number.isFinite(s) || s < 0) return "";
    const d = Math.floor(s / 86400), h = Math.floor(s / 3600) % 24, m = Math.floor(s / 60) % 60;
    return (d ? d + " d " : "") + (d || h ? h + " h " : "") + m + " min ago";
  }

  function rows(b) {
    const out = [];
    const row = (k, v, tip) => out.push('<div class="ks-about-row"' + (tip ? ' title="' + esc(tip) + '"' : "") +
      '><dt>' + esc(k) + '</dt><dd>' + v + '</dd></div>');
    if (b.commit) {
      const sha = '<code>' + esc(b.commit_short) + '</code>';
      row("Commit", b.commit_url ? '<a href="' + esc(b.commit_url) + '" target="_blank" rel="noopener">' + sha + '</a>' : sha,
          b.commit);
    }
    if (b.release) row("Release", esc(b.release));
    if (b.built_at) row("Built", esc(when(b.built_at)), ago(b.built_at));
    if (b.deployed_at) row("Deployed", esc(when(b.deployed_at)), ago(b.deployed_at));
    if (b.host) row("Host", esc(b.host));
    const c = b.components || {}, kt = c.kerneltools || {}, kb = c.kernelbox || {};
    if (kt.found) row("kerneltools", esc(kt.version || "found") + (kt.same_build ? " · this build" : ""),
                      kt.same_build ? "" : "loaded from " + (kt.path || "another tree"));
    else row("kerneltools", "not found");
    row("KernelBox", kb.commit ? '<code>' + esc(kb.commit_short) + '</code>' + (kb.dirty ? " · dirty" : "")
        : kb.version ? esc(kb.version) : kb.probed ? "names no build" : "not probed yet",
        kb.probed ? "the GPU server's own build, from its last probe" : "the GPU server names its build at its first probe");
    return out.join("");
  }
  function body(st) {
    // every serve's status carries its build (build_info.py:build_info), so no build means no serve answered
    const b = st && st.build;
    if (!b) return '<p class="ks-about-note">No CUDA Explorer serve answered, so its build is unknown.</p>';
    let html = '<dl class="ks-about-grid">' + rows(b) + '</dl>';
    // unstamped says why once; a malformed sha is named under the facts instead
    if (b.why) html += '<p class="ks-about-note"' + (b.why_env ? ' title="' + esc("The deploy stamps the build by setting " +
      b.why_env + "; this serve has none.") + '"' : "") + '>' + esc(b.why) + '</p>';
    if ((b.problems || []).length)
      html += '<ul class="ks-about-bad">' + b.problems.map((p) => '<li>' + esc(p) + '</li>').join("") + '</ul>';
    return html;
  }
  // the dialog's facts as plain lines, for a bug report
  function text(b) {
    if (!b) return "CUDA Explorer: no serve answered";
    const c = b.components || {}, kb = c.kernelbox || {}, kt = c.kerneltools || {};
    return [
      "CUDA Explorer " + (b.commit || "unstamped") + (b.release ? " (release " + b.release + ")" : ""),
      b.built_at && "built " + b.built_at, b.deployed_at && "deployed " + b.deployed_at, b.host && "host " + b.host,
      "kerneltools " + (kt.version || (kt.found ? "found" : "not found")) + (kt.same_build ? " (this build)" : ""),
      // the dialog's own order: the commit it names, then a version, then why there is neither
      "KernelBox " + (kb.commit ? kb.commit + (kb.dirty ? " (dirty)" : "")
        : kb.version || (kb.probed ? "names no build" : "not probed yet")),
    ].filter(Boolean).join("\n");
  }

  let dlg = null, last = null;
  function build() {
    dlg = document.createElement("dialog");
    dlg.id = "ksAbout";
    dlg.className = "ks-wn ks-about";
    dlg.setAttribute("aria-labelledby", "ksAboutTitle");
    dlg.innerHTML =
      '<div class="ks-wn-head"><h2 id="ksAboutTitle">' + esc(words("title")) + '</h2>' +
      '<button type="button" class="ks-wn-x" aria-label="Close">×</button></div>' +
      // the owner's text, HTML the serve made from the file with all of it escaped (first_words.py html)
      (words("html") ? '<div class="ks-about-text">' + words("html") + '</div>' : "") +
      '<div class="ks-about-body"></div>' +
      '<div class="ks-wn-foot ks-about-foot"><button type="button" class="ks-wn-go ks-about-copy">Copy</button></div>';
    document.body.appendChild(dlg);
    dlg.querySelector(".ks-wn-x").addEventListener("click", close);
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
    const copy = dlg.querySelector(".ks-about-copy");
    copy.title = "Copy these facts as text, for a bug report";
    // KChrome.copyText: the clipboard, else a textarea copy, and "copied" or "failed" on the button
    copy.addEventListener("click", () => { if (window.KChrome && KChrome.copyText) KChrome.copyText(text(last), copy); });
  }
  function paint(st) {
    last = st && st.build ? st.build : null;
    if (dlg) dlg.querySelector(".ks-about-body").innerHTML = body(st);
  }
  // Its own read, never the shared status: that one merges each answer into the last, so after a
  // rollback to a serve with no build block the replaced build would stay on screen.
  async function fresh() {
    try {
      const r = await fetch("api/status", { cache: "no-store" });
      const st = r.ok ? await r.json() : null;
      return st && st.schema === "lineinfo-split/serve-status@1" ? st : null;
    } catch (e) { return null; }
  }
  function open() {
    if (!dlg) build();
    // the status already read paints at once, then the serve's own answer replaces it
    paint(window.Panes && Panes.statusSync ? Panes.statusSync() : null);
    if (!dlg.open) dlg.showModal();
    dlg.querySelector(".ks-wn-x").focus();
    return fresh().then((st) => { if (dlg.open) paint(st); });
  }
  function close() { if (dlg && dlg.open) dlg.close(); }

  function init() {
    const row = $("ksHelpAbout");
    if (row) row.addEventListener("click", () => {
      if (window.KChrome && KChrome.closeAll) KChrome.closeAll(true);
      open();
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();

  window.KAbout = { open, close, isOpen: () => !!(dlg && dlg.open), text: () => text(last) };
})();
