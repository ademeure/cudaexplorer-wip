"use strict";
// sassref.html's own script (a file, so the page's CSP runs no inline script). It fills the example kernels
// and the reference tables from window.KSassRef, the data the server builds from the inline SASS engine's
// own tables (GET /api/inline_sass_reference.js, inline_sass/reference.py), colours the code and filters the
// entries. The page loads it with blocking="render", so all of this happens before the first paint.
(function () {
  const R = window.KSassRef;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;",
  })[c]);

  // ------------------------------------------------------------ code
  // One line of CUDA with SASS rows as HTML: comments, strings, the KernelScope words, binders ($x, !x),
  // control spans and directives.
  const WORDS = /^(?:__sass__|__trace_diff__|__trace__|__mark__|__clk__|__print_cycles__|__ref__|else)\b/;
  function lineHtml(line) {
    let out = "", i = 0;
    while (i < line.length) {
      const rest = line.slice(i);
      if (rest.startsWith("//")) { out += `<span class="c">${esc(rest)}</span>`; break; }
      const c = line[i];
      if (c === "\"") {
        let j = i + 1;
        while (j < line.length && line[j] !== "\"") j += line[j] === "\\" ? 2 : 1;
        out += `<span class="s">${esc(line.slice(i, j + 1))}</span>`;
        i = j + 1;
        continue;
      }
      const prev = line[i - 1] || "";
      let m = !/[A-Za-z0-9_]/.test(prev) && WORDS.exec(rest);
      if (m) { out += `<span class="h">${esc(m[0])}</span>`; i += m[0].length; continue; }
      m = !/[A-Za-z0-9_$!]/.test(prev) && /^(?:!\$?|\$)[A-Za-z_]\w*(?:\.(?:[0-7xyzw]|lo|hi|d[0-3xyzw]|q[01]|64))?/.exec(rest);
      if (m) { out += `<span class="y">${esc(m[0])}</span>`; i += m[0].length; continue; }
      m = /^\{S(?:\d+|-)[^{}]*\}/.exec(rest);     // a span, a scoreboards-only {S- ...} one too
      if (m) { out += `<span class="b">${esc(m[0])}</span>`; i += m[0].length; continue; }
      m = !/\S/.test(line.slice(0, i)) && /^\.(?:mark|begin|end|word)\b/.exec(rest);
      if (m) { out += `<span class="b">${esc(m[0])}</span>`; i += m[0].length; continue; }
      out += esc(c);
      i++;
    }
    return out;
  }
  const codeHtml = (text) => String(text).split("\n").map(lineHtml).join("\n");

  // ------------------------------------------------------------ examples
  // A figure with data-example="<id>" gets that kernel, what it shows and what a build does with it.
  function fillExamples() {
    document.querySelectorAll("figure.ex[data-example]").forEach((fig) => {
      const ex = R && R.examples && R.examples[fig.dataset.example];
      if (!ex) { fig.remove(); return; }
      const refused = ex.expect && ex.expect !== "ok";
      const tag = refused
        ? `<span class="tag no">refuses: ${esc(ex.expect)}</span>`
        : `<span class="tag ok">builds</span>`;
      fig.innerHTML = `<figcaption>${tag}<span>${esc(ex.title)}</span>` +
        (ex.arches && ex.arches.length === 1 ? `<span>${esc(ex.arches[0])} only</span>` : "") +
        `</figcaption><pre><code>${codeHtml(ex.source.replace(/\n$/, ""))}</code></pre>`;
    });
  }

  // ------------------------------------------------------------ the arches
  // The arches inline SASS builds for, from the server, in the guide's sentence; the page's own words stand in
  // without data.
  function fillArches() {
    const list = (a) => a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1];
    const set = (key, arches) => {
      const el = document.querySelector(`[data-ref="${key}"]`);
      if (el && Array.isArray(arches) && arches.length) el.textContent = list(arches);
    };
    if (!R || !R.arches) return;
    set("arches-full", R.arches.full);
    set("arches-desc", R.arches.hidden_desc);
  }

  // ------------------------------------------------------------ the tables
  function entryHtml(e) {
    const facts = (e.facts || []).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
    const sig = e.syntax && e.syntax !== e.name ? `<span class="sig">${esc(e.syntax)}</span>` : "";
    return `<article class="key" id="${esc(e.id)}">` +
      `<h4><a href="#${esc(e.id)}">${esc(e.name)}</a>${sig}</h4>` +
      `<p>${esc(e.what)}</p>` +
      (facts ? `<dl>${facts}</dl>` : "") +
      (e.example ? `<pre><code>${codeHtml(e.example)}</code></pre>` : "") + `</article>`;
  }
  const ROWS = [];          // {el, text, sec}
  function renderTables() {
    const host = $("keyRef");
    if (!host) return;
    if (!R || !Array.isArray(R.entries)) {
      host.innerHTML = `<p class="kmissing">The lists come from the CUDA Explorer server, which did not answer. ` +
        `Open this page from CUDA Explorer to see them.</p>`;
      $("keyFilter").disabled = true;
      return;
    }
    const parts = [], jump = [];
    for (const s of R.sections) {
      const list = R.entries.filter((e) => e.section === s.id);
      if (!list.length) continue;
      parts.push(`<div class="ksec" id="sec-${esc(s.id)}"><h3>${esc(s.title)}</h3><p>${esc(s.blurb)}</p>` +
        list.map(entryHtml).join("") + "</div>");
      jump.push(`<a href="#sec-${esc(s.id)}">${esc(s.title)}</a>`);
    }
    host.innerHTML = parts.join("");
    $("keyJump").innerHTML = jump.join("");
    const byId = new Map(R.entries.map((e) => [e.id, e]));
    host.querySelectorAll("article.key").forEach((el) => {
      const e = byId.get(el.id);
      ROWS.push({ el, sec: el.parentElement,
        text: [e.id, e.name, e.syntax, e.what, e.example || ""].concat((e.facts || []).flat()).join("\n").toLowerCase() });
    });
  }

  // ------------------------------------------------------------ the filter
  function count(shown) {
    const total = ROWS.length;
    $("keyCount").textContent = shown === total ? `${total} entries` : `${shown} of ${total} entries`;
  }
  function applyFilter() {
    const terms = $("keyFilter").value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    const live = new Set();
    for (const r of ROWS) {
      const ok = terms.every((t) => r.text.includes(t));
      r.el.hidden = !ok;
      if (ok) { shown++; live.add(r.sec); }
    }
    document.querySelectorAll("#keyRef .ksec").forEach((sec) => {
      sec.hidden = !live.has(sec);
      const a = $("keyJump").querySelector(`a[href="#${sec.id}"]`);
      if (a) a.hidden = sec.hidden;
    });
    $("keyNone").hidden = shown > 0 || !ROWS.length;
    if (ROWS.length) count(shown);
  }
  // The entry the address names, shown even when the filter hid it.
  function showTarget() {
    let want = "";
    try { want = decodeURIComponent(location.hash.slice(1)); } catch (_) { want = location.hash.slice(1); }
    let t = want && document.getElementById(want);
    // a refusal or stage the server named but this page does not list: its list, so the reader lands near it
    if (!t && /^(?:refusal|stage)-/.test(want)) t = document.getElementById("sec-" + want.split("-")[0]);
    if (!t) return;
    if (t.hidden || (t.parentElement && t.parentElement.hidden)) { $("keyFilter").value = ""; applyFilter(); }
    t.scrollIntoView();
  }

  fillExamples();
  fillArches();
  renderTables();
  if ($("keyFilter")) {
    $("keyFilter").addEventListener("input", applyFilter);
    applyFilter();
  }
  showTarget();
  window.addEventListener("hashchange", showTarget);
})();
