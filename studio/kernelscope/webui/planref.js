"use strict";
// planref.html's own script (a file, so the page's CSP runs no inline script). It builds the list of
// every key from KPlanHelp (planhelp.js), colours the examples and filters the keys. The page loads it
// with blocking="render", so all of this happens before the first paint.
(function () {
  const K = window.KPlanHelp;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[c]);

  // ------------------------------------------------------------ examples
  // One line of TOML or Python as HTML: comments, strings, [table] headers and the keys before `=`
  // (TOML) or the keys of a dict (Python).
  function lineHtml(line, lang) {
    if (lang === "toml" && /^\s*\[/.test(line)) {
      const hash = line.indexOf("#");
      const head = hash < 0 ? line : line.slice(0, hash);
      return `<span class="h">${esc(head)}</span>` + (hash < 0 ? "" : `<span class="c">${esc(line.slice(hash))}</span>`);
    }
    let out = "", i = 0;
    while (i < line.length) {
      const c = line[i];
      if (c === "#") { out += `<span class="c">${esc(line.slice(i))}</span>`; break; }
      if (c === "\"" || c === "'") {
        let j = i + 1;
        while (j < line.length && line[j] !== c) j += line[j] === "\\" ? 2 : 1;
        const s = line.slice(i, j + 1);
        const isKey = lang === "python" && /^\s*:/.test(line.slice(j + 1));
        out += `<span class="${isKey ? "y" : "s"}">${esc(s)}</span>`;
        i = j + 1;
        continue;
      }
      const m = lang === "toml" && /^[A-Za-z0-9_][A-Za-z0-9_.\-]*(?=\s*=(?!=))/.exec(line.slice(i));
      if (m && !/[A-Za-z0-9_.]/.test(line[i - 1] || "")) {
        out += `<span class="y">${esc(m[0])}</span>`;
        i += m[0].length;
        continue;
      }
      out += esc(c);
      i++;
    }
    return out;
  }
  const codeHtml = (text, lang) => String(text).split("\n").map((l) => lineHtml(l, lang)).join("\n");
  function colourExamples() {
    document.querySelectorAll("pre[data-plan] > code, pre[data-file] > code").forEach((code) => {
      const pre = code.parentElement;
      const lang = pre.dataset.plan === "python" || /\.py$/.test(pre.dataset.file || "") ? "python" : "toml";
      code.innerHTML = codeHtml(code.textContent, lang);
    });
  }

  // ------------------------------------------------------------ the key list
  // A section's entries in table order, except that a fill's own keys come right after that fill.
  function sectionEntries(id) {
    const all = Object.values(K.ENTRIES).filter((e) => e.section === id);
    if (id !== "fills") return all;
    const kinds = all.filter((e) => !e.id.includes("."));
    return kinds.flatMap((k) => [k].concat(all.filter((e) => e.id.startsWith(k.id + "."))));
  }
  function entryHtml(e) {
    return `<article class="key" id="${esc(e.id)}">` +
      `<h4><a href="#${esc(e.id)}">${esc(K.title(e))}</a></h4>` +
      `<p>${esc(e.what)}</p>` +
      `<dl><dt>Values</dt><dd>${esc(e.values)}</dd><dt>Default</dt><dd>${esc(e.default)}</dd></dl>` +
      `<pre><code>${codeHtml(e.example, "toml")}</code></pre></article>`;
  }
  const ROWS = [];          // {el, text, sec}
  function renderKeys() {
    const host = $("keyRef");
    if (!K || !host) return;
    const parts = [], jump = [];
    for (const s of K.SECTIONS) {
      const list = sectionEntries(s.id);
      if (!list.length) continue;
      parts.push(`<div class="ksec" id="sec-${esc(s.id)}"><h3>${esc(s.title)}</h3><p>${esc(s.blurb)}</p>` +
        list.map(entryHtml).join("") + "</div>");
      jump.push(`<a href="#sec-${esc(s.id)}">${esc(s.title)}</a>`);
    }
    host.innerHTML = parts.join("");
    $("keyJump").innerHTML = jump.join("");
    host.querySelectorAll("article.key").forEach((el) => {
      const e = K.ENTRIES[el.id];
      ROWS.push({ el, sec: el.parentElement,
        text: [e.id, K.title(e), e.what, e.values, e.default, e.example].join("\n").toLowerCase() });
    });
  }

  // ------------------------------------------------------------ the filter
  function count(shown) {
    const total = ROWS.length;
    $("keyCount").textContent = shown === total ? `${total} keys` : `${shown} of ${total} keys`;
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
    $("keyNone").hidden = shown > 0;
    count(shown);
  }
  // The key the address names, shown even when the filter hid it.
  function showTarget() {
    let want = "";
    try { want = decodeURIComponent(location.hash.slice(1)); } catch (_) { want = location.hash.slice(1); }
    const t = want && document.getElementById(want);
    if (!t) return;
    if (t.hidden || (t.parentElement && t.parentElement.hidden)) { $("keyFilter").value = ""; applyFilter(); }
    t.scrollIntoView();
  }

  try {
    colourExamples();
    renderKeys();
    if ($("keyFilter")) {
      $("keyFilter").addEventListener("input", applyFilter);
      applyFilter();
    }
    showTarget();
    window.addEventListener("hashchange", showTarget);
  } finally {
    // a browser that ignores blocking="render" keeps the page hidden until here, so it too draws it once
    document.documentElement.classList.add("pr-ready");
  }
})();
