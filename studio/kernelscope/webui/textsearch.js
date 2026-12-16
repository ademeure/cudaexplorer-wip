"use strict";
// textsearch.js — window.KTextSearch: the kernel search's second half, the kernels whose source text holds what was
// typed (docs/KERNEL_TEXT_SEARCH.md). picker.js lists the name matches at once and hands each query here with the
// list it searched. Content search is off until the panel's "file contents" toggle turns it on (KSettings
// "picker.contents"), and while it is off this file asks nothing and the Contents section is empty and takes no room.
// While it is on, the section below the name matches is there from the panel's first paint, headed "Contents": a
// quiet line while the query is shorter than MIN_CHARS, then, after a pause in the typing, the serve's
// kernel_text_search op says which of those kernels have a source file holding the query, and the section lists them,
// each with its matching lines. A line opens its kernel with the Source pane at that line. A visitor's preview has no
// serve behind it, so it asks nothing there and the section stays empty (Panes.preview; picker.js hides the toggle).

(function () {
  const MIN_CHARS = 3;              // the op's own minimum (lineinfo_split/textsearch.py QUERY_MIN)
  const NAMES_MAX = 5000;           // kernels one query may name (textsearch.py NAMES_MAX): the list's first ones
  const PAUSE_MS = 300;             // the typing pause before a search starts
  const ASK = typeof window !== "undefined" && window.Panes ? Panes.latest() : null;   // a newer query aborts the older one's request

  // Pure: the kernels the list shows, in its order with the archive last, each once, as
  // [{name, coords, label, archived, stamp}]. ``sectionize`` is picker.js's, ``fileOf(coords)`` names a project
  // target's artifact (a scratch row carries its own ``name``). ``stamp`` changes when the kernel is rebuilt.
  function listed(groups, sectionize, fileOf) {
    const out = [], seen = new Set();
    sectionize(groups || [], { archiveOpen: true, query: "x" }).forEach((it) => {
      if (it.type !== "group") return;
      const g = it.g;
      (g.rows || []).forEach((r) => {
        const c = r.coords || {};
        const name = r.name || fileOf(c);
        if (!name || seen.has(name)) return;
        seen.add(name);
        out.push({ name, coords: c, archived: !!(it.archived || g.archived),
                   label: g.kind === "project" ? `${g.label} › ${r.label}` : r.label,
                   stamp: `${r.version_id || ""}@${r.modified_ns || ""}` });
      });
    });
    return out;
  }

  // Pure: the line the answer gives, escaped, with the query's first occurrence marked.
  function marked(text, q, esc) {
    const s = String(text || "");
    const at = s.toLowerCase().indexOf(String(q || "").toLowerCase());
    if (!q || at < 0) return esc(s);
    return esc(s.slice(0, at)) + "<mark>" + esc(s.slice(at, at + q.length)) + "</mark>" + esc(s.slice(at + q.length));
  }

  // Pure: the line under the matches that says what the answer left out, or "" when it left nothing out.
  // ``listed`` is how many kernels the list shows, when the query named only its first NAMES_MAX.
  function footnote(r, listed) {
    if (r.timed_out)
      return `Searched ${r.searched} of ${listed || r.of} kernels before the time ran out, because the box is busy.`;
    if (r.cut) return `Showing the first ${r.kernels.length} kernels whose contents match. Type more to narrow it.`;
    if (listed > r.of) return `Searched the first ${r.of} of ${listed} kernels.`;
    return "";
  }

  const API = { listed, marked, footnote, MIN_CHARS, PAUSE_MS, NAMES_MAX };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof document === "undefined" || typeof window === "undefined" || !window.Panes) return;

  const esc = Panes.esc;
  Panes.injectCss("ks-textsearch-css", `
#ksPickText:empty{display:none}
#ksPickText .ks-text-kernel{display:flex;gap:.6em;align-items:baseline;padding:4px 8px 0;opacity:.85;
  font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))}
#ksPickText .ks-text-hit{display:flex;gap:.8em;align-items:baseline;padding-left:1.6em;font-family:var(--mono, monospace);
  font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))}
#ksPickText .ks-text-loc{flex:0 0 auto;opacity:.6;font-variant-numeric:tabular-nums}
#ksPickText .ks-text-line{flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:pre}
#ksPickText mark{background:color-mix(in srgb, var(--accent) 30%, transparent);color:inherit;border-radius:2px}`);

  let host = null;                  // the panel's Contents section (picker.js makes it)
  let shown = null;                 // the query and the list the section shows or waits for
  let timer = 0;
  let HITS = [];                    // the lines behind the current paint: {name, coords, file, line}

  const preview = () => !!(Panes.preview && Panes.preview());
  // The person's choice in the panel's toggle; a page with no settings never searches contents.
  const wanted = () => !!(window.KSettings && KSettings.get("picker.contents"));
  const fileOf = (c) => {
    if (!c.project || !c.target || !window.KSubject) return null;
    const f = KSubject.fileForCoords(KSubject.subjects(), null, c.project, c.target).file;
    return f ? f.replace(/\.json$/, "") : null;
  };

  function paint(html) {
    if (host) host.innerHTML = html ? `<div class="ks-pick-group">Contents</div>${html}` : "";
  }
  const note = (text) => `<div class="ks-pick-cut">${esc(text)}</div>`;

  function paintAnswer(r, q, kernels) {
    HITS = [];
    if (!r || r.ok !== true) {
      const why = r && r.code === "search_timeout" ? "The box is busy, so the search got no time. Type again to retry."
        : r && r.code === "superseded" ? "Another search took the searcher's turn. Type again to retry."
        : `Contents could not be searched: ${(r && r.error) || "no answer"}`;
      paint(note(why));
      return;
    }
    const by = new Map(kernels.map((k) => [k.name, k]));
    const parts = [];
    r.kernels.forEach((k) => {
      const row = by.get(k.name);
      if (!row) return;
      parts.push(`<div class="ks-text-kernel">${esc(row.label)}` +
        (row.archived ? '<span class="ks-pick-info">archived</span>' : "") + "</div>");
      k.hits.forEach((h) => {
        const i = HITS.push({ name: k.name, coords: row.coords, file: h.file, line: h.line }) - 1;
        parts.push(`<div class="ks-pick-rowwrap"><button type="button" class="ks-pick-row ks-text-hit" data-h="${i}" ` +
          `title="${esc(`${h.file || row.label}, line ${h.line}`)}">` +
          `<span class="ks-text-loc">${esc(h.file || "")}:${h.line}</span>` +
          `<span class="ks-text-line">${marked(h.text, q, esc)}</span></button></div>`);
      });
      if (k.more) parts.push(note(`${k.more}${k.more >= 99 ? "+" : ""} more matching line${k.more === 1 ? "" : "s"}`));
    });
    if (!r.kernels.length) parts.push(note(r.timed_out ? "No contents match in the kernels searched so far."
      : "No kernel's contents match."));
    const foot = footnote(r, kernels.length);
    if (foot) parts.push(note(foot));
    paint(parts.join(""));
  }

  async function run(q, kernels) {
    const t = ASK.begin();
    const r = await Panes.op("kernel_text_search", { q, kernels: kernels.slice(0, NAMES_MAX).map((k) => k.name) },
                             { signal: t.signal });
    if (!t.live()) return;
    paintAnswer(r, q, kernels);
  }

  // picker.js, on every paint, which a turn of the "file contents" toggle makes too: the query typed and the list's
  // groups before the search narrowed them. While content search is off, nothing is asked and the section is empty.
  // While it is on, a query shorter than MIN_CHARS shows the quiet line, and a longer one the wait line until its
  // answer replaces it. The same query over the same list, with content search on or off as before, is left alone, so
  // a repaint for another reason asks nothing again. A new query, a list that changed under it (a kernel made, deleted
  // or rebuilt) or a turn of the toggle aborts the request in flight and clears the old lines at once, and while
  // content search is on, it asks again after the pause.
  function update(q, groups) {
    const query = String(q || "");
    if (!host) return;
    const on = wanted() && !preview() && !!window.Picker;
    const long = query.trim().length >= MIN_CHARS;
    const kernels = on && long ? listed(groups, Picker.sectionize, fileOf) : [];
    const key = !on ? "off" : !long ? "short"
      : "on\n" + query + "\n" + kernels.map((k) => `${k.name} ${k.stamp}`).join("\n");
    if (key === shown) return;
    shown = key;
    clearTimeout(timer);
    timer = 0;
    ASK.cancel();
    HITS = [];
    if (!on) { paint(""); return; }
    if (!long) { paint(note(`Type ${MIN_CHARS} or more characters to search file contents.`)); return; }
    if (!kernels.length) { paint(note("No kernel's contents match.")); return; }
    paint(`<div class="ks-pick-cut">${KElapsed.wait("Searching file contents…")}</div>`);
    timer = setTimeout(() => { timer = 0; run(query, kernels); }, PAUSE_MS);
  }

  // Open the kernel and put the Source pane at the line: at once when it is the kernel on screen as its working copy,
  // else once its load says it is ready (subject.js publish, phase "ready"). The search read the working copy, so an
  // older version on screen (look mode) is navigated away from first, never shown at the working copy's line.
  function openAt(h) {
    const file = h.name + ".json";
    const reveal = () => {
      if (Panes.setPaneVisible) Panes.setPaneVisible("orig", true);
      if (window.SrcIde && SrcIde.revealMarkLine) SrcIde.revealMarkLine(h.file, h.line);
    };
    if (window.Picker && Picker.close) Picker.close();
    if (!window.KSubject) return;
    const cur = KSubject.current();
    if (cur.file === file && !cur.look) { reveal(); return; }
    let t = 0;
    const off = () => { document.removeEventListener("kscope:subject", on); clearTimeout(t); };
    // the next kernel on screen decides: this one at its working copy gets the line, any other ends the wait
    const on = (e) => {
      const d = e.detail || {};
      if (d.phase !== "ready") return;
      off();
      if (d.file === file && !d.look) setTimeout(reveal, 0);     // after the paint that announced it
    };
    document.addEventListener("kscope:subject", on);
    t = setTimeout(off, 30000);
    if (KSubject.navigate(h.coords) === false) off();
  }

  window.KTextSearch = Object.assign(API, {
    /** picker.js hands over its Contents section once. */
    attach: (el) => {
      host = el;
      host.addEventListener("click", (e) => {
        const b = e.target.closest(".ks-text-hit");
        if (!b) return;
        e.stopPropagation();         // the picker's own row handler reads its name rows only
        const h = HITS[+b.dataset.h];
        if (h) openAt(h);
      });
    },
    update,
    /** The bound-observation seam for the UI tests: the lines painted, and whether a search waits out the typing
     *  pause, which is the only place a search request starts. */
    stats: () => ({ hits: HITS.length, waiting: !!timer }),
  });
})();
