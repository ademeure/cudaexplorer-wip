"use strict";
// The command palette (docs/COMMAND_PALETTE.md): Ctrl/⌘+K outside a code editor, or Ctrl/⌘+Shift+P anywhere.
// It owns no state: every entry calls the owning module the way that module's own control does, so a palette run and a
// click never disagree. Prefixes narrow the scope: ">" commands, "@" functions, "#" settings, "/" kernels, "$" the
// symbols of the project on screen (Ctrl/⌘+Alt+O).
// The pure half runs in node (tests/js_cmdk_logic.mjs).
(function () {
  const SEP = /[\s\-_.:/()[\],>|·›]/;

  // After a separator, at a lower-to-upper camel step, or where digits begin.
  function wordStart(text, i) {
    if (i <= 0) return true;
    const p = text[i - 1], c = text[i];
    if (SEP.test(p)) return true;
    if (p >= "a" && p <= "z" && c >= "A" && c <= "Z") return true;
    return !(p >= "0" && p <= "9") && c >= "0" && c <= "9";
  }

  function finishes(q, k, t, from) {
    for (; k < q.length; k++) {
      const j = t.indexOf(q[k], from);
      if (j < 0) return false;
      from = j + 1;
    }
    return true;
  }

  // null on no match, else {score, hits}. Contiguous beats scattered, a word start beats inside a word, the text's
  // start beats both. A scattered match must read as word prefixes ("sh" finds "SASS heat").
  function scoreToken(tok, text) {
    text = String(text || "");
    const t = text.toLowerCase(), q = String(tok || "").toLowerCase();
    if (!q) return { score: 0, hits: [] };
    let at = t.indexOf(q);
    if (at >= 0) {
      for (let i = at; i >= 0; i = t.indexOf(q, i + 1))
        if (wordStart(text, i)) { at = i; break; }
      let s = 60 + q.length * 6 - Math.min(20, at * 0.4);
      if (at === 0) s += 40; else if (wordStart(text, at)) s += 25;
      if (q.length === t.length) s += 30;
      const hits = [];
      for (let i = 0; i < q.length; i++) hits.push(at + i);
      return { score: s, hits };
    }
    return prefixMatch(q, text, t, 0, -2, 0);
  }

  // Depth-first with the consecutive choice first; the first complete path keeps runs together.
  function prefixMatch(q, text, t, k, prev, from) {
    if (k === q.length) return { score: 0, hits: [] };
    if (prev >= 0 && t[prev + 1] === q[k]) {
      const r = prefixMatch(q, text, t, k + 1, prev + 1, prev + 2);
      if (r) return { score: r.score + 6, hits: [prev + 1].concat(r.hits) };
    }
    for (let j = t.indexOf(q[k], from); j >= 0; j = t.indexOf(q[k], j + 1)) {
      if (!wordStart(text, j) || j === prev + 1) continue;
      if (!finishes(q, k + 1, t, j + 1)) return null;
      const r = prefixMatch(q, text, t, k + 1, j, j + 1);
      if (r) {
        const gap = prev >= 0 ? Math.min(6, (j - prev - 1) * 0.3) : 0;
        return { score: r.score + 10 - gap, hits: [j].concat(r.hits) };
      }
    }
    return null;
  }

  // Every token must match the title, a name, the meta line or keywords; title and name matches weigh most and only
  // they are highlighted. strong: every token matched the title or a name.
  function match(query, e) {
    const toks = String(query || "").trim().split(/\s+/).filter(Boolean);
    let score = 0, strong = true;
    const hits = new Set();
    for (const tok of toks) {
      const a = scoreToken(tok, e.title);
      let n = -1;
      for (const name of e.names || []) {
        const r = scoreToken(tok, name);
        if (r && r.score > n) n = r.score;
      }
      const b = e.meta ? scoreToken(tok, e.meta) : null;
      const c = e.kw ? scoreToken(tok, e.kw) : null;
      const best = Math.max(a ? a.score : -1, n, b ? b.score * 0.55 : -1,
                            c ? c.score * 0.5 : -1);
      if (best < 0) return null;
      score += best;
      if (a && a.score >= best) a.hits.forEach(h => hits.add(h));
      if (!(a && a.score >= best) && n < best) strong = false;
    }
    return { score, hits: [...hits].sort((x, y) => x - y), strong };
  }

  function normTitle(s) {
    return String(s == null ? "" : s).toLowerCase().replace(/\s+/g, " ")
      .replace(/\s*(…|\.\.\.)\s*$/, "").trim();
  }

  const KINDS = ["Action", "Toggle", "Pane", "Execution", "Kernel", "Function", "Symbol",
                 "Setting", "Value", "Help"];
  const kindRank = (k) => { const i = KINDS.indexOf(k); return i < 0 ? 99 : i; };

  const isDisabled = (e) => !!(typeof e.disabled === "function" ? e.disabled() : e.disabled);

  // Disabled entries rank after every enabled one (still listed, with their reason); a tail entry matched only by
  // meta or keywords comes after the rest; ties go to order, kind, recency, then the shorter title.
  function rank(entries, query, opts) {
    const limit = (opts && opts.limit) || 60;
    const recent = (opts && opts.recent) || [];
    const nq = normTitle(query);
    const out = [];
    for (const e of entries) {
      // The typed title is the intent, so an exact match leads even when it cannot run (docs/ux/CMDK_EXACT_MATCH.md).
      const exact = !!nq && (normTitle(e.title) === nq ||
                             (e.names || []).some(n => normTitle(n) === nq));
      const m = match(query, e) || (exact ? { score: 0, hits: [], strong: true } : null);
      if (!m) continue;
      const r = recent.indexOf(e.id);
      out.push({ e, score: m.score + (r >= 0 ? 12 - r : 0), hits: m.hits, dis: isDisabled(e),
                 tail: !!e.tail && !m.strong, exact });
    }
    const ord = (x, y) => (typeof x.e.order === "number" && typeof y.e.order === "number")
      ? x.e.order - y.e.order : 0;
    out.sort((x, y) => (y.exact - x.exact) || (x.dis - y.dis) || (x.tail - y.tail) || (y.score - x.score)
      || ord(x, y)
      || (kindRank(x.e.kind) - kindRank(y.e.kind))
      || (x.e.title.length - y.e.title.length)
      || (x.e.title < y.e.title ? -1 : x.e.title > y.e.title ? 1 : 0));
    return { rows: out.slice(0, limit), total: out.length };
  }

  // Kernel rows of the picker's tree, found by label and by names (file stem, target, project); a derived row is titled
  // by its own name and is a tail.
  function kernelEntries(tree) {
    const out = [];
    (tree || []).forEach(g => (g.rows || []).forEach(r => {
      const raw = String(r.label || "");
      const child = /^└/.test(raw);
      const label = raw.replace(/^└\s*/, "");
      const c = r.coords || {};
      const names = [];
      const addName = (s) => { s = s == null ? "" : String(s);
                               if (s && names.indexOf(s) < 0) names.push(s); };
      addName(r.name);
      addName(c.target);
      if (c.project && c.project !== "scratch") addName(c.project);
      const title = child && r.name ? String(r.name) : label;
      const meta = [child && title !== label ? label : "", g.label || "",
                    r.info || ""].filter(Boolean).join(" · ");
      const t = r.tutorial && typeof r.tutorial === "object" ? r.tutorial : null;
      const e = { id: "k:" + JSON.stringify(c), kind: "Kernel", title, meta, names,
                  coords: c, current: !!r.current };
      if (t) { e.order = Number(t.order) || 0; e.kw = "tutorial"; }
      if (child) e.tail = true;
      out.push(e);
    }));
    return out;
  }

  // A tutorial's functions carry its order and the "tutorial" keyword, so a search lists them 1-2-3-4.
  function functionEntries(tree) {
    const out = [];
    (tree || []).forEach(g => (g.rows || []).forEach(r => {
      const label = String(r.label || "").replace(/^└\s*/, "");
      const t = r.tutorial && typeof r.tutorial === "object" ? r.tutorial : null;
      (r.fns || []).forEach(f => {
        const e = { id: "f:" + JSON.stringify(r.coords) + ":" + f.sym, kind: "Function",
                    title: f.label, meta: label, kw: f.sym + (t ? " tutorial" : ""),
                    coords: r.coords, sym: f.sym };
        if (t) e.order = Number(t.order) || 0;
        out.push(e);
      });
    }));
    return out;
  }

  // The project's symbols (srcide.js symbolsOnScreen: [{name, kind, path, line, col, open}]) as entries: the name is
  // the title, the C kind shows where an entry's kind does, and the file and line are the meta, which a query matches
  // only after the names (tail).
  function symbolEntries(syms) {
    return (syms || []).map(s => ({
      id: "sym:" + s.path + ":" + s.line + ":" + s.col, kind: "Symbol", kindLabel: s.kind, title: s.name,
      meta: s.path + ":" + s.line, tail: true, icon: s.kind === "kernel" ? "kernel" : s.kind === "function" ? "fn" : "sym",
      run: s.open }));
  }

  const SCOPES = {
    ">": { label: "commands", kinds: ["Action", "Toggle", "Pane", "Execution", "Help"] },
    "@": { label: "functions", kinds: ["Function"] },
    "#": { label: "settings", kinds: ["Setting", "Toggle"] },
    "/": { label: "kernels", kinds: ["Kernel"] },
    "$": { label: "symbols", kinds: ["Symbol"] },
  };
  function parseQuery(raw) {
    const s = String(raw || "");
    const c = s.charAt(0);
    if (SCOPES[c]) return { scope: c, q: s.slice(1).trim() };
    return { scope: "", q: s.trim() };
  }

  // A reason's face: the reason up to its first dash or sentence end ("needs a GPU"), so six GPU verbs do not
  // print the same long sentence six times. The whole reason is the row's hover and the status line's on Enter.
  function whyFace(why) {
    const w = String(why || "");
    const cut = w.search(/ \u2014 |\. /);
    return cut > 0 ? w.slice(0, cut) : w;
  }

  const API = { scoreToken, match, rank, parseQuery, kernelEntries, functionEntries, symbolEntries, SCOPES, KINDS,
                wordStart, normTitle, whyFace };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof document === "undefined" || typeof window === "undefined")
    return;                          // node lift-and-run: the pure half only

  const $ = (id) => document.getElementById(id);
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || "");
  const MOD = MAC ? "⌘" : "Ctrl";
  const MAX_ROWS = 60;
  const RECENT_KEY = "ks:cmdk:recent", RECENT_N = 6;

  let CHOICES = null;          // app.js crumbChoices (level, cur) — the picker's tree
  let dlg = null, input = null, list = null, scopeEl = null, countEl = null;
  let ENTRIES = [];            // the current level's entries
  let serverRead = false;      // the palette's own read of the serve's settings has answered (open)
  let ROWS = [];               // what the list shows: [{e, hits}] (rows only)
  let ACTIVE = -1;
  let STACK = [];              // nested levels: [{title, entries, placeholder}]
  let opener = null;

  const P = {
    action: '<path d="M5 3.5v9l7-4.5z"/>',
    build: '<path d="M3 13l5.5-5.5M9.5 2.5l4 4-2 2-4-4z"/>',
    toggle: '<rect x="1.5" y="4.5" width="13" height="7" rx="3.5"/><circle cx="11" cy="8" r="1.8"/>',
    pane: '<rect x="2" y="2.5" width="12" height="11" rx="1.5"/><path d="M8 2.5v11"/>',
    output: '<rect x="2" y="2.5" width="12" height="11" rx="1.5"/><path d="M2 6h12"/>',
    kernel: '<path d="M5.5 4L2 8l3.5 4M10.5 4L14 8l-3.5 4"/>',
    fn: '<path d="M10.5 2.5c-2 0-2.5 1-2.8 3L6.5 13c-.3 1.5-1 1.5-2 1.5M5 7h5"/>',
    setting: '<circle cx="8" cy="8" r="2.2"/><path d="M8 1.5v2M8 12.5v2M1.5 8h2M12.5 8h2M3.4 3.4l1.4 1.4M11.2 11.2l1.4 1.4M3.4 12.6l1.4-1.4M11.2 4.8l1.4-1.4"/>',
    value: '<circle cx="8" cy="8" r="2.5"/>',
    help: '<circle cx="8" cy="8" r="6"/><path d="M6.3 6.2a1.8 1.8 0 1 1 2.4 1.7c-.5.2-.7.6-.7 1.1v.3M8 11.3v.2"/>',
    search: '<circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5L14 14"/>',
    copy: '<rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/><path d="M10.5 3.5v-.5a1 1 0 0 0-1-1H3.5a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h.5"/>',
    plus: '<path d="M8 3v10M3 8h10"/>',
    stop: '<rect x="4" y="4" width="8" height="8" rx="1.2"/>',
    compare: '<path d="M2.5 5h9M9 2.5L11.5 5 9 7.5M13.5 11h-9M7 8.5L4.5 11 7 13.5"/>',
    eye: '<path d="M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8z"/><circle cx="8" cy="8" r="1.8"/>',
    zoom: '<circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5L14 14M5 7h4M7 5v4"/>',
    flag: '<path d="M4 14V2.5M4 3h8l-2 2.5 2 2.5H4"/>',
    sym: '<path d="M6 2.5c-1.5 0-2 .5-2 2v1.5c0 1-.5 2-1.5 2 1 0 1.5 1 1.5 2v1.5c0 1.5.5 2 2 2M10 2.5c1.5 0 2 .5 2 2v1.5c0 1 .5 2 1.5 2-1 0-1.5 1-1.5 2v1.5c0 1.5-.5 2-2 2"/>',
    book: '<path d="M3 3.5c2-1 3.5-1 5 .5 1.5-1.5 3-1.5 5-.5v8.5c-2-1-3.5-1-5 .5-1.5-1.5-3-1.5-5-.5z M8 4v8.5"/>',
  };
  const ICON_OF = { Action: "action", Toggle: "toggle", Pane: "pane", Execution: "output",
                    Kernel: "kernel", Function: "fn", Symbol: "sym", Setting: "setting", Value: "value",
                    Help: "help" };
  const svg = (name) => `<svg class="cmdk-svg" viewBox="0 0 16 16" width="16" height="16" ` +
    `aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.4" ` +
    `stroke-linecap="round" stroke-linejoin="round">${P[name] || ""}</svg>`;
  const keys = (...k) => k.map(x => `<kbd>${esc(x)}</kbd>`).join("");

  function recentIds() {
    try {
      const v = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]");
      return Array.isArray(v) ? v.filter(x => typeof x === "string").slice(0, RECENT_N) : [];
    } catch (e) { return []; }
  }
  function remember(id) {
    if (!id) return;
    const ids = [id].concat(recentIds().filter(x => x !== id)).slice(0, RECENT_N);
    try { localStorage.setItem(RECENT_KEY, JSON.stringify(ids)); } catch (e) { /* private window */ }
  }

  // "" when the source can be built here, else why not
  const readOnlyWhy = () => !(window.LiveEdit && LiveEdit.readOnlyWhy) ? "the editor has not loaded"
    : LiveEdit.readOnlyWhy();
  const clickEl = (el) => { if (el && !el.disabled) el.click(); };

  // Tab in a writable code editor always indents, so these rows are the keyboard's way out of one
  //: the focus moves to the next Tab stop after the editor, or the one before it. They show only when the
  // palette was opened from an editor: a Monaco editor (a diff editor's two sides count as one) or the plan's
  // textarea before Monaco loads, which indents the same way (launchedit.js).
  const TAB_STOPS = "a[href], button:not([disabled]), input:not([disabled]):not([type=hidden]), " +
    "select:not([disabled]), textarea:not([disabled]), summary, [tabindex]";
  const editorOf = (el) => !!el && el.isConnected && !!el.closest
    && (el.closest(".monaco-editor") || (el.id === "lxPlanText" ? el : null));
  function leaveEditor(from, back) {
    const ed = editorOf(from);
    if (!ed) return;
    const outer = ed.closest(".monaco-diff-editor") || ed;
    const shown = (e) => {
      const r = e.getBoundingClientRect();
      // checkVisibility also leaves out what a closed <details> holds, whatever its box says
      return r.width > 0 && r.height > 0 && !e.closest("[inert]") && (e.checkVisibility
        ? e.checkVisibility({ visibilityProperty: true }) : getComputedStyle(e).visibility !== "hidden");
    };
    const stops = [...document.querySelectorAll(TAB_STOPS)].filter(e => e.tabIndex >= 0
      && !e.closest(".monaco-editor") && !outer.contains(e) && shown(e));
    const after = (e) => !!(outer.compareDocumentPosition(e) & Node.DOCUMENT_POSITION_FOLLOWING);
    // the nearest stop that takes the focus: a control can refuse it
    for (const e of back ? stops.filter(e => !after(e)).reverse() : stops.filter(after)) {
      e.focus();
      if (document.activeElement === e) return;
    }
    const a = document.activeElement;
    (a && outer.contains(a) ? a : from).blur();
  }
  function leaveRows(add) {
    const from = opener;
    if (!editorOf(from)) return;
    add({ id: "act:leave", kind: "Action", icon: "action", title: "Leave the editor",
          meta: "move the focus to the next control after it", kw: "tab focus exit keyboard next", recent: false,
          run: () => leaveEditor(from, false) });
    add({ id: "act:leaveback", kind: "Action", icon: "action", title: "Leave the editor backwards",
          meta: "move the focus to the control before it", kw: "tab focus exit keyboard previous shift", recent: false,
          run: () => leaveEditor(from, true) });
  }

  function actions(add) {
    add({ id: "act:build", kind: "Action", icon: "build", title: "Build",
          meta: "compile the kernel and refresh every pane",
          kw: "compile recompile nvcc", side: keys(MOD, "⏎"),
          disabled: () => {
            if (readOnlyWhy()) return readOnlyWhy();
            const b = $("edGo");
            if (window.KSubject && KSubject.none && KSubject.none())
              return "needs a kernel: open or create one first";
            return !b ? "not on this page" : b.disabled ? "a build is already running" : "";
          },
          run: () => clickEl($("edGo")) });
    // The header select's own options and change handler, so the palette and the header never disagree.
    const unrollSel = () => $("edUnrollSrc");
    add({ id: "act:unroll", kind: "Action", icon: "build", title: "Build unroll",
          meta: "force or forbid loop unrolling on the next build",
          kw: "unroll pragma loops forced none force build option",
          value: () => { const u = unrollSel(), o = u && u.selectedOptions[0];
                         return o ? o.textContent : ""; },
          disabled: () => {
            if (readOnlyWhy()) return readOnlyWhy();
            const u = unrollSel();
            return !u ? "not on this page" : u.disabled ? "no kernel loaded, or a change is saving" : "";
          },
          sub: () => ({
            title: "Build unroll", placeholder: /* not a wait: an action label, input hint or layout measurement. */ "Choose a mode…",
            entries: [...(unrollSel() ? unrollSel().options : [])].map(o => ({
              id: "val:unroll=" + o.value, kind: "Value", title: o.textContent,
              radio: () => !!unrollSel() && unrollSel().value === o.value,
              run: () => {
                const u = unrollSel();
                if (!u || u.disabled || u.value === o.value) return;
                u.value = o.value;
                u.dispatchEvent(new Event("change", { bubbles: true }));
              } })),
          }) });
    const LP = window.LaunchPanel;
    // A cpu-only server runs nothing on a GPU: its palette lists no GPU verb at all.
    const cpu = !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
    const VERB = [["run", "Run", "run the kernel with the plan's inputs"],
                  ["time", "Time", "run and benchmark with GPU events"],
                  ["ktime", "Warp timeline", "measure where warps wait"],
                  ["trace", "CUDA trace", "capture sub-expression values"],
                  ["sass_trace", "SASS trace", "record every SASS destination write"],
                  ["profile", "NCU profile", "Nsight Compute metrics"]];
    if (LP && LP.launch && !cpu)
      VERB.forEach(([v, title, meta]) => add({
        id: "act:" + v, kind: "Action", title, meta, kw: "launch gpu " + v,
        disabled: () => {
          if (LP.isBusy && LP.isBusy()) return "a launch is already running";
          const why = LP.blocked ? LP.blocked(v) : "";
          return why ? "needs " + why : "";
        },
        run: () => LP.launch(v) }));
    if (LP && LP.cancel)
      add({ id: "act:cancel", kind: "Action", icon: "stop", title: "Stop the running launch",
            kw: "cancel abort interrupt kill",
            disabled: () => (LP.isBusy && LP.isBusy()) ? "" : "nothing is running",
            run: () => LP.cancel() });
    if (window.KPair)
      add({ id: "act:pair", kind: "Action", icon: "compare", title: /* not a wait: an action label, input hint or layout measurement. */ "Compare with a state…",
            meta: "pick B: every pane shows its Δ against it",
            kw: "compare diff versions values b state",
            disabled: () => (KPair.canPick ? KPair.canPick() : false) ? ""
              : window.Panes && Panes.preview && Panes.preview() ? "not part of the preview" : "open a kernel first",
            // After the palette's own click settles, or it would close the menu.
            run: () => setTimeout(() => KPair.pick(), 0) });
    if (window.RefCompare && RefCompare.run && !cpu)
      add({ id: "act:vsref", kind: "Action", icon: "compare", title: "Compare against the reference",
            meta: "outputs, performance, SASS and values in one verdict",
            kw: "vs ref reference diff verdict",
            // what Compare vs ref runs against: the pin, or with nothing pinned this source's reference
            disabled: () => RefCompare.side && !RefCompare.side()
              ? "needs a pinned reference (the header's ref chip: Pin this version), or a source that states one" : "",
            // Stays enabled with a note: a disabled row ranks under every enabled match, so Enter on the typed title would run another.
            note: () => { const w = RefCompare.blocked ? RefCompare.blocked() : "";
                          return w ? "needs " + w : ""; },
            run: () => {
              const w = RefCompare.blocked ? RefCompare.blocked() : "";
              if (w) { toast("Compare against the reference: needs " + w, 6000); return; }
              return RefCompare.run();
            } });
    if (window.KCatalog && KCatalog.newKernel) {
      // Before the status answers (or when it failed), New kernel waits for it and says itself what is wrong.
      const noServe = () => (KCatalog.canCreate && !KCatalog.canCreate()
                             && window.UICaps && UICaps.status && UICaps.status())
        ? "this serve offers no kernel templates" : "";
      add({ id: "act:newkernel", kind: "Action", icon: "plus", title: /* not a wait: an action label, input hint or layout measurement. */ "New kernel…",
            meta: "a kernel in the default project, from a template or a copy",
            kw: "create add scratch default project template gallery copy",
            side: keys(MAC ? "⌥" : "Alt", "N"),
            disabled: noServe, run: () => KCatalog.newKernel() });
      // One per template: the gallery opens on that card, so Enter twice creates it.
      (KCatalog.templates ? KCatalog.templates() : []).forEach(t => add({
        id: "act:newkernel:" + t.id, kind: "Action", icon: "plus",
        title: "New kernel: " + t.label, meta: t.doc || "",
        kw: "create add scratch template " + t.id,
        disabled: noServe, run: () => KCatalog.newKernel({ template: t.id }) }));
    }
    if (window.Panes && Panes.focusPane)
      add({ id: "act:projects", kind: "Action", icon: "pane", title: "Open projects",
            meta: "the Project pane: add your CUDA source and build it",
            kw: "project pane start first kernel add source", run: () => Panes.focusPane("proj") });
    add({ id: "act:search", kind: "Action", icon: "search", title: /* not a wait: an action label, input hint or layout measurement. */ "Search kernels…", meta: "select projects & search kernels",
          kw: "open find kernel picker project", side: "",
          disabled: () => window.Picker ? "" : "not on this page",
          run: () => Picker.open() });
    add({ id: "act:symbols", kind: "Action", icon: "sym", title: /* not a wait: an action label, input hint or layout measurement. */ "Go to symbol in project…",
          meta: "every name your C, C++ and CUDA files declare", kw: "definition declaration outline struct macro",
          side: MAC ? keys("⌥", "⌘", "O") : keys("Ctrl", "Alt", "O"), run: () => openSymbols() });
    add({ id: "act:settings", kind: "Action", icon: "setting", title: /* not a wait: an action label, input hint or layout measurement. */ "Settings…",
          kw: "preferences options configure", side: keys(MOD, ","),
          disabled: () => window.KSettingsDialog ? "" : "not on this page",
          run: () => KSettingsDialog.open() });
    add({ id: "act:compiler", kind: "Action", icon: "setting", title: /* not a wait: an action label, input hint or layout measurement. */ "Compiler settings…",
          meta: "NVCC flags for this kernel", kw: "nvcc flags fast math maxrregcount compile options",
          disabled: () => window.CompilePane ? "" : "not on this page",
          run: () => CompilePane.open() });
    add({ id: "act:watch", kind: "Action", icon: "eye", title: /* not a wait: an action label, input hint or layout measurement. */ "Watch files…",
          meta: "follow files you edit in another editor", kw: "file watch disk sync external editor",
          disabled: () => ($("srcWatch") && $("srcWatch").querySelector("button"))
            ? "" : "not on this page",
          run: () => clickEl($("srcWatch").querySelector("button")) });
    // Pairing's own button sits in the watch popover's Agent section, which a person who wants their agent here has no
    // reason to open (PAIR_EXPERIENCE.md at tag archive-tier1-20261129): this row starts the pick, with the popover open so its progress
    // shows. The palette's Enter or click is the gesture the folder picker needs.
    add({ id: "act:pairfolder", kind: "Action", icon: "eye", title: /* not a wait: an action label, input hint or layout measurement. */ "Pair with an agent in a folder…",
          meta: "your coding agent edits the kernel there and asks CUDA Explorer for builds and timings",
          // a name starting "agent" ties the Agent settings' titles, and an Action outranks a Setting on a tie, so
          // a stranger who types "agent" meets the pairing first (lane PAIR-EXP-the host's walk 2: it was fifth)
          names: ["agent pairing"],
          kw: "agent claude codex cursor pair folder go kscope-state coding assistant",
          disabled: () => !(window.FileWatch && FileWatch.pairFolder && $("srcWatch")) ? "not on this page"
            : typeof window.showDirectoryPicker !== "function" ? "needs Chrome, Edge or Arc, which can watch a folder"
            : window.KSubject && KSubject.none && KSubject.none() ? "needs a kernel: open or create one first"
            // as the popover's own button does, which shows only while no folder is paired: Stop goes first, and it
            // writes the person's typing back to the folder or asks before it leaves it behind
            : FileWatch.state?.().pair ? `paired with ${FileWatch.state().pair.name}/ already: Stop it in Watch files first`
            : "",
          run: () => { FileWatch.open(); FileWatch.pairFolder(); } });
    if (window.KShare && (KShare.canShare ? KShare.canShare() : KShare.on()))
      add({ id: "act:share", kind: "Action", icon: "copy", title: /* not a wait: an action label, input hint or layout measurement. */ "Share public link…", kw: "share url link public",
            // a guest's link builds the editor's code as it is now (share.js make), a person's is the latest build
            meta: window.KPreview && KPreview.builds && KPreview.builds() && window.Panes && Panes.preview &&
              Panes.preview() ? "a 7-day link to the code in the editor, built now"
              : "a 7-day link to this kernel's latest build", run: () => KShare.make(),
            disabled: () => KShare.whyNot() });
    if (window.KShare && KShare.guests())
      add({ id: "act:sharelist", kind: "Action", icon: "copy",
            title: /* not a wait: an action label, input hint or layout measurement. */ "Shared links…",
            kw: "share url link revoke",
            meta: "your share links: copy or revoke them", run: () => KShare.list() });
    add({ id: "act:copysrc", kind: "Action", icon: "copy", title: "Copy the source",
          kw: "clipboard export text", meta: "this file, as it is in the editor",
          disabled: () => (window.SrcTransfer && SrcTransfer.copy) ? "" : "not on this page",
          run: () => SrcTransfer.copy() });
    add({ id: "act:copysass", kind: "Action", icon: "copy", title: "Copy the SASS",
          kw: "clipboard export assembly listing",
          disabled: () => $("sassCopy") ? "" : "not on this page",
          run: () => clickEl($("sassCopy")) });
    if (window.SrcIde && SrcIde.FOLDS)
      SrcIde.FOLDS().forEach(f => add({ id: "act:" + f.id, kind: "Action",
            title: "Source: " + f.title, meta: f.meta, kw: "fold unfold collapse expand folding region",
            disabled: () => SrcIde.foldWhyNot(), run: () => SrcIde.runFold(f.id) }));
    [["src", "Source"], ["sass", "SASS"]].forEach(([k, name]) => add({
      id: "act:more:" + k, kind: "Action", icon: "pane", title: `All ${name} header options`,
      meta: "open and pin the drawer behind the gear", kw: "more options drawer toolbar header gear settings",
      disabled: () => (window.KToolbar && KToolbar.get(k)) ? "" : "not on this page",
      run: () => { const t = KToolbar.get(k); if (t) t.open({ focus: true }); } }));   // focus in the drawer: Tab walks it, Esc closes it
  }

  // The header switches, named as Settings names them (one name for one thing), and found by the header's own
  // words too; the Setting list skips these ids.
  const PROMOTED = [
    ["src.heat", "color the source by SASS instruction count", ""],
    ["src.allLevels", "count and link every inlined frame", "all lineinfo levels"],
    ["src.partColors", "a faint tint on every part, not only on hover", "tints at rest sub-expression"],
    ["src.partTooltips", "a tooltip on a hovered part", "sub-expression"],
    ["edit.autoRecompile", "build once the editor is idle", "auto-build after idle"],
    ["ui.editorWrap", "wrap long lines in the source editor", "word wrap"],
  ];
  function toggles(add) {
    const KS = window.KSettings;
    if (!KS) return;
    PROMOTED.forEach(([id, meta, words]) => {
      const spec = KS.spec(id);
      if (!spec || (KS.visible && !KS.visible(spec))) return;
      add({ id: "set:" + id, kind: "Toggle", title: spec.label, meta, kw: words + " " + id,
            state: () => !!KS.get(id), run: () => KS.set(id, !KS.get(id)) });
    });
    const sd = $("sdToggle");
    if (sd) add({ id: "tgl:sassdiff", kind: "Toggle", title: "SASS diff against the reference",
                  meta: "mark what changed since the pinned reference", kw: "diff vs ref compare",
                  state: () => !!($("sdToggle") && $("sdToggle").checked),
                  run: () => clickEl($("sdToggle")) });
  }

  function panes(add) {
    const PN = window.Panes;
    if (!PN || !PN.paneList) return;
    PN.paneList().forEach(p => add({
      id: "pane:" + p.id, kind: "Pane", title: `${p.title} pane`,
      meta: p.advanced ? "show or hide · Advanced menu" : "show or hide",
      kw: "pane view window " + p.id + (p.advanced ? " advanced" : "")
        + (p.id === "h5" ? " H5 Explorer HDF5 results" : ""),
      state: () => !!(PN.paneList().find(x => x.id === p.id) || {}).visible,
      run: () => {
        const cur = PN.paneList().find(x => x.id === p.id);
        PN.setPaneVisible(p.id, !(cur && cur.visible));
      } }));
    (PN.layouts ? PN.layouts() : []).forEach((L, i) => add({
      id: "layout:" + L.name, kind: "Pane", title: `Layout: ${L.name}`,
      meta: "restore this saved layout", kw: "workspace preset arrangement",
      run: () => PN.restoreLayout(i) }));
    if (PN.resetLayout)
      add({ id: "layout:reset", kind: "Pane", title: "Reset the layout",
            meta: "every pane back to its default place and size",
            kw: "default workspace restore", run: () => PN.resetLayout() });
  }

  function outputTabs(add) {
    const btns = [...document.querySelectorAll("#opTabs .op-tabbtn[data-tab]")];
    btns.forEach(b => {
      const tab = b.dataset.tab, label = (b.textContent || tab).trim();
      add({ id: "out:" + tab, kind: "Execution", title: `Execution: ${label}`,
            meta: b.classList.contains("op-empty") ? "nothing open yet" : "",
            kw: "tab results output execution " + tab,
            run: () => {
              const PN = window.Panes;
              if (PN && PN.setPaneVisible) {
                const p = PN.paneList ? PN.paneList().find(x => x.id === "output") : null;
                if (p && !p.visible) PN.setPaneVisible("output", true);
              }
              const live = $("opTab-" + tab);
              if (live) live.click();
              else if (window.OutputPane) OutputPane.selectTab(tab);
            } });
    });
  }

  function kernels(add, fnPool) {
    if (!CHOICES || !window.KSubject) return;
    const cur = KSubject.current() || {};
    let tree = [];
    try { tree = CHOICES("tree", cur) || []; } catch (e) { tree = []; }
    // a kernel or function picked here jumps Source to its declaration once it paints (fnlens.js)
    const go = (c) => (window.FnLens ? FnLens.pick(c, () => KSubject.navigate(c)) : KSubject.navigate(c));
    kernelEntries(tree).forEach(e => add(Object.assign(e, {
      side: e.current ? '<span class="cmdk-cur">on screen</span>' : "",
      run: () => go(e.coords) })));
    functionEntries(tree).forEach(e => fnPool.push(Object.assign(e, {
      run: () => go(Object.assign({}, e.coords, { kernel: e.sym })) })));
    let fns = [];
    try { fns = CHOICES("function", cur) || []; } catch (e) { fns = []; }
    fns.forEach(f => add({
      id: "fn:" + JSON.stringify(f.coords), kind: "Function", title: f.label,
      meta: "this kernel", kw: f.title || "",
      side: f.current ? '<span class="cmdk-cur">on screen</span>' : "",
      run: () => go(f.coords) }));
  }

  function openSettingRow(spec) {
    if (!window.KSettingsDialog) return;
    if (spec.paneTab) { KSettingsDialog.open(null, { focus: spec.id }); return; }   // the pane's options
    KSettingsDialog.open(spec.cat);
    const row = document.getElementById("kss-" + spec.id.replace(/\./g, "-"));
    if (row) {
      row.scrollIntoView({ block: "center" });
      const ctl = row.matches("input,select,textarea,button") ? row
        : row.querySelector("input,select,textarea,button");
      if (ctl) ctl.focus();
    }
  }

  // A server-owned setting is saved on the serve as the dialog does; KSettings.set would change only this page's copy.
  let settingSave = 0;
  function setSetting(spec, v, label) {
    const KS = window.KSettings;
    if (!spec.server) { KS.set(spec.id, v); return undefined; }
    const save = ++settingSave;
    toast(`${spec.label}: saving…`, 60000, true, performance.now());
    return KS.server.save(spec.id, v).then((r) => {
      if (save !== settingSave || !r || r.stale) return;
      if (!r.ok) { toast(`${spec.label}: not saved — ${r.error}`); return; }
      toast(`${spec.label}: ${label != null ? label : String(r.value)} · saved on the serve`);
      if (spec.id === "server.defaultGpu" && window.Boundary && Boundary.refresh) Boundary.refresh(false);
    });
  }

  // More words that find a setting's row. Theme's choices find its one row, so the palette needs no separate
  // light/dark switch beside it.
  const SETTING_WORDS = { "ui.theme": "dark light paper dusk ember high contrast colors appearance" };
  function settings(add) {
    const KS = window.KSettings;
    if (!KS) return;
    const promoted = new Set(PROMOTED.map(p => p[0]));
    const sized = sizeIds();
    const catLabel = (id) => ((KS.CATEGORIES || []).find(c => c.id === id) || {}).label || id;
    (KS.SPECS || []).forEach(spec => {
      if (promoted.has(spec.id) || sized.has(spec.id) || spec.type === "json") return;
      if (KS.visible && !KS.visible(spec)) return;
      // a server-kept setting only once the palette's own read has returned the serve's values (open): after a
      // failed read the store still offers it, but with this page's default, and a partial read or a save lands
      // only some values
      if (spec.server && !serverRead) return;
      // a run pane's own setting lives in that pane's Advanced options
      const where = spec.paneTab && window.UICaps ? UICaps.outputLabel(spec.paneTab) + " › Advanced options"
        : "Settings › " + catLabel(spec.cat);
      const base = { id: "set:" + spec.id, kind: "Setting", title: spec.label, meta: where,
                     kw: spec.id + (SETTING_WORDS[spec.id] ? " " + SETTING_WORDS[spec.id] : "") };
      if (spec.type === "bool") {
        // `live` (sass.pipeView): the entry shows and flips what is open now, as the thing's own button does
        if (spec.live) add(Object.assign(base, { state: () => !!spec.live.get(), run: () => {
          const why = spec.live.set(!spec.live.get());
          if (why) toast(`${spec.label}: ${why}`);
        } }));
        else add(Object.assign(base, { state: () => !!KS.get(spec.id),
                                       run: () => setSetting(spec, !KS.get(spec.id)) }));
      } else if (spec.type === "select") {
        const opts = () => (KS.optionsOf ? KS.optionsOf(spec) : spec.options || [])
          .map(o => (o && typeof o === "object")
            ? { value: o.v !== undefined ? o.v : o.value,
                label: o.l !== undefined ? o.l : (o.label !== undefined ? o.label : String(o.v)) }
            : { value: o, label: String(o) });
        const curLabel = () => {
          const v = KS.get(spec.id), o = opts().find(x => x.value === v);
          return o ? (o.label != null ? o.label : String(o.value)) : String(v);
        };
        add(Object.assign(base, {
          value: curLabel,
          sub: () => ({
            title: spec.label, placeholder: /* not a wait: an action label, input hint or layout measurement. */ "Choose a value…",
            entries: opts().map(o => ({
              id: "val:" + spec.id + "=" + o.value, kind: "Value",
              title: String(o.label),
              meta: (o.value === spec.default && !/default/i.test(String(o.label))) ? "default" : "",
              radio: () => KS.get(spec.id) === o.value,
              // a custom choice (server.keepWarm's seconds box) is typed in its row, not saved from here
              run: () => (spec.custom && o.value === spec.custom.v ? openSettingRow(spec)
                : setSetting(spec, o.value, String(o.label))) })),
          }) }));
      } else {
        add(Object.assign(base, { value: () => {
                                    const v = KS.get(spec.id);
                                    if (v == null || typeof v === "object") return "";
                                    // A bare 0 reads as "off".
                                    return String(v) + (spec.type === "number" && v === spec.default ? " (default)" : "");
                                  },
                                  side: '<span class="cmdk-go">edit ›</span>',
                                  run: () => openSettingRow(spec) }));
      }
    });
  }

  // The size doors (uisize.js, docs/SETTINGS.md "Sizes and presets"); the Setting list skips these ids.
  const sizeIds = () => new Set(["ui.scale"].concat(
    ((window.KSettings && KSettings.PANE_TEXT) || []).map(t => t.id)));
  function sizes(add) {
    const KS = window.KSettings, KZ = window.KSize;
    if (!KS || !KZ) return;
    add({ id: "size:ui", kind: "Action", icon: "setting", title: "UI scale",
          meta: "every pane and the header, together",
          kw: "zoom size bigger smaller font scale ui.scale",
          value: () => KS.get("ui.scale") + "%",
          sub: () => ({
            title: "UI scale", placeholder: /* not a wait: an action label, input hint or layout measurement. */ "Choose a scale…",
            // the short list, plus the scale on screen when it is off it
            entries: [...new Set((KZ.PICKS || KZ.LADDER).concat([KS.get("ui.scale")]))].sort((a, b) => a - b).map(v => ({
              id: "val:ui.scale=" + v, kind: "Value", title: v + "%",
              meta: v === (KZ.home ? KZ.home() : 100) ? "default" : "",
              radio: () => KS.get("ui.scale") === v,
              run: () => { KS.set("ui.scale", v); } })),
          }) });
    add({ id: "size:ui+", kind: "Action", icon: "zoom", title: "UI scale: bigger", meta: "every pane and the header",
          kw: "zoom in size font larger", side: keys(KZ.KEY_MOD || "Alt", "="), run: () => { KZ.step(1, "key"); } });
    add({ id: "size:ui-", kind: "Action", icon: "zoom", title: "UI scale: smaller", meta: "every pane and the header",
          kw: "zoom out size font", side: keys(KZ.KEY_MOD || "Alt", "−"), run: () => { KZ.step(-1, "key"); } });
    // the default: 100, or auto's scale for this window (KSize.home)
    const home = KZ.home ? KZ.home() : 100;
    add({ id: "size:ui0", kind: "Action", icon: "zoom", title: `UI scale: ${home}%`,
          meta: home === 100 ? "back to the designed size" : "back to auto's scale for this window",
          kw: "zoom reset size font default", side: keys(KZ.KEY_MOD || "Alt", "0"),
          disabled: () => KS.get("ui.scale") === home ? `the UI scale is already ${home}%` : "",
          run: () => { KZ.step(0, "key"); } });
    (KS.PANE_TEXT || []).forEach(t => {
      const spec = KS.spec(t.id);
      if (!spec || (KS.visible && !KS.visible(spec))) return;
      const base = () => KS.get(t.base === "code" ? "ui.codeFontSize" : "ui.fontSize");
      const ds = [];
      for (let d = spec.min; d <= spec.max; d++) ds.push(d);
      add({ id: "size:" + t.id, kind: "Action", icon: "setting", title: "Text size: " + t.label,
            meta: "this pane's text only; the rest of the page stays",
            kw: "font size zoom bigger smaller pane " + t.pane + " " + t.id,
            value: () => KZ.textPx(t.pane) + " px",
            sub: () => ({
              title: t.label + " text size", placeholder: /* not a wait: an action label, input hint or layout measurement. */ "Choose a size…",
              entries: ds.map(d => ({
                id: "val:" + t.id + "=" + d, kind: "Value", title: (base() + d) + " px",
                meta: d === 0 ? "default: the " + (t.base === "code" ? "code" : "base") + " font size"
                              : (d > 0 ? "+" : "") + d + " px",
                radio: () => (Number(KS.get(t.id)) || 0) === d,
                run: () => { KS.set(t.id, d); } })),
            }) });
    });
  }

  function help(add) {
    add({ id: "help:guide", kind: "Help", title: "Guide", meta: "illustrated quickstart and workflows",
          kw: "docs documentation tutorial tutorials quickstart", run: () => window.open("guide.html#tutorials", "_blank", "noopener") });
    // the header's build icon opened this section; its counts now ride the proof badge's tip (app_sass.js renderProofTip)
    add({ id: "help:attribution", kind: "Help", title: "Attribution counts explained", meta: "the guide on the build tip's counts",
          kw: "attribution sub-expr mapped build status split proof docs", run: () => window.open("guide.html#attribution", "_blank", "noopener") });
    add({ id: "help:pair", kind: "Help", title: "Pair with an agent", meta: "a coding agent asks for builds and timings through a folder",
          kw: "agent claude codex cursor folder watch collaborate pair kscope-state", run: () => window.open("pair.html", "_blank", "noopener") });
    add({ id: "help:dsl", kind: "Help", title: "Bring a Triton or CuTe DSL kernel", meta: "import the cubin your Python built, by hand or with an agent",
          kw: "import cubin triton cute cutlass cutile dsl python ir upload", run: () => window.open("dsl.html", "_blank", "noopener") });
    if (window.SrcIde && SrcIde.showShortcuts)
      add({ id: "help:keys", kind: "Help", title: "Keyboard shortcuts", meta: "every key, by where it works",
            kw: "keys bindings hotkeys",
            run: () => SrcIde.showShortcuts() });
    if (window.KWelcome)
      add({ id: "help:welcome", kind: "Help", title: "Welcome", meta: "links, and where the tooltips switch is",
            kw: "intro start first getting started", run: () => KWelcome.open() });
    if (window.KWhatsNew)
      add({ id: "help:new", kind: "Help", title: "What's new", meta: "this release's changes, each one click away",
            kw: "release notes changelog features", run: () => KWhatsNew.open() });
    if (window.KAbout)
      add({ id: "help:about", kind: "Help", title: "About CUDA Explorer", meta: "the commit, release, build and deploy running",
            kw: "version build commit sha release deployed host", run: () => KAbout.open() });
  }

  function markActions(add) {
    const SM = window.SassMarks;
    if (!SM || !SM.whyNot) return;
    // the marks are where a Warp timeline capture stamps the clock, and a cpu-only server captures nothing
    if (window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow()) return;
    const open = SM.bracketOpen ? SM.bracketOpen() : null;
    add({ id: "act:mark", kind: "Action", icon: "flag", title: "Warp timeline: mark pinned row",
          meta: "a named instant before the pinned SASS row; a capture times it",
          kw: "ktime mark marker flag instant timeline sass row",
          disabled: () => SM.whyNot(), run: () => SM.markPinned() });
    add({ id: "act:mark-begin", kind: "Action", icon: "flag", title: "Warp timeline: begin bracket at pinned row",
          meta: "a named span of rows; then pin its last row and end it",
          kw: "ktime bracket span region begin timeline sass row",
          disabled: () => SM.whyNot() || (SM.bracketOpen() ? "a bracket is open: end it first, or Esc" : ""),
          run: () => SM.beginPinned() });
    add({ id: "act:mark-end", kind: "Action", icon: "flag",
          title: open ? `Warp timeline: end bracket "${open.name}" at pinned row` : "Warp timeline: end bracket at pinned row",
          meta: open ? "it began at " + open.pc : "",
          kw: "ktime bracket span region end close timeline sass row",
          disabled: () => SM.whyNot() || (SM.bracketOpen() ? "" : "no bracket is open: begin one first"),
          run: () => SM.endPinned() });
    add({ id: "act:mark-menu", kind: "Action", icon: "flag", title: /* not a wait: an action label, input hint or layout measurement. */ "Warp timeline: marks of pinned row…",
          meta: "the ⚑ menu: rename, remove, confirm, move, show in the Warp timeline",
          kw: "ktime mark bracket rename remove confirm move menu timeline sass row",
          disabled: () => SM.whyNot(), run: () => SM.menuPinned() });
  }

  let FN_POOL = [];           // every kernel's functions: searched on demand
  let SYM_POOL = null;        // the project's symbols: read when "$" first asks after the entries are built
  function symbolPool() {
    if (!SYM_POOL) {
      let syms = [];
      try { syms = window.SrcIde && SrcIde.symbolsOnScreen ? SrcIde.symbolsOnScreen() : []; }
      catch (err) { console.warn("cmdk:", err); }
      SYM_POOL = symbolEntries(syms);
    }
    return SYM_POOL;
  }
  function atlas(add) {
    const AP = window.AtlasPane;
    if (!AP || !AP.why) return;
    const side = keys(MAC ? "⌥" : "Alt", "I");
    add({ id: "act:atlas:row", kind: "Action", icon: "book", title: "ISA Atlas: open the selected SASS row",
          meta: "how the atlas reads it, its form, and what else the opcode takes",
          kw: "isa atlas opcode encoding form modifiers sass row viewer", side,
          disabled: () => AP.why("row"), run: () => AP.openPinnedRow() });
    add({ id: "act:atlas:line", kind: "Action", icon: "book", title: "ISA Atlas: open the inline SASS line at the cursor",
          meta: "a line inside a __sass__ block of the source",
          kw: "isa atlas inline sass __sass__ opcode encoding line", side,
          disabled: () => AP.why("line"), run: () => AP.openCursorLine() });
  }

  function buildEntries() {
    const out = [];
    const add = (e) => { out.push(e); };
    FN_POOL = []; SYM_POOL = null;
    const safe = (f) => { try { f(); } catch (err) { console.warn("cmdk:", err); } };
    safe(() => actions(add));
    safe(() => leaveRows(add));
    safe(() => atlas(add));
    safe(() => markActions(add));
    safe(() => toggles(add));
    safe(() => panes(add));
    safe(() => outputTabs(add));
    safe(() => kernels(add, FN_POOL));
    safe(() => sizes(add));
    safe(() => settings(add));
    safe(() => help(add));
    return out;
  }

  function ensure() {
    if (dlg) return dlg;
    dlg = document.createElement("dialog");
    dlg.id = "ksCmdk"; dlg.className = "cmdk";
    dlg.setAttribute("aria-label", "Command palette");
    dlg.innerHTML =
      `<div class="cmdk-box">` +
        `<div class="cmdk-top">${svg("search")}` +
          `<span class="cmdk-scope" id="cmdkScope" hidden></span>` +
          `<input id="cmdkInput" class="cmdk-q" type="text" role="combobox" ` +
            `aria-expanded="true" aria-controls="cmdkList" aria-autocomplete="list" ` +
            `autocomplete="off" spellcheck="false" aria-label="Search commands">` +
          `<span class="cmdk-count" id="cmdkCount" aria-hidden="true"></span>` +
        `</div>` +
        `<div class="cmdk-list" id="cmdkList" role="listbox" aria-label="Results"></div>` +
        `<div class="cmdk-why" id="cmdkWhy" role="status" aria-live="polite"></div>` +
        `<div class="cmdk-foot" aria-hidden="true">` +
          `<span>${keys("↑", "↓")} move</span><span>${keys("↵")} choose</span>` +
          `<span>${keys("Esc")} ${"close"}</span>` +
          `<span class="cmdk-scopes"><b>&gt;</b> commands <b>@</b> functions ` +
          `<b>#</b> settings <b>/</b> kernels <b>$</b> symbols</span>` +
        `</div>` +
      `</div>`;
    document.body.appendChild(dlg);
    input = $("cmdkInput"); list = $("cmdkList");
    scopeEl = $("cmdkScope"); countEl = $("cmdkCount");
    // A new search (and a step into or out of a value list) starts its list at the top, so its first heading shows.
    input.addEventListener("input", () => { ACTIVE = 0; sayWhy(""); list.scrollTop = 0; paint(); });
    list.addEventListener("scroll", moreCue, { passive: true });
    if (typeof ResizeObserver === "function") {
      new ResizeObserver(moreCue).observe(list);
      // a window resized while the palette is open picks the hint that fits again (whole or "Search…")
      new ResizeObserver(() => { input.placeholder = placeholder(); }).observe(input);
    }
    input.addEventListener("keydown", onKey);
    // Mousemove, not mouseover: a list scrolled by the keyboard under a resting pointer must not steal the selection.
    list.addEventListener("mousemove", (e) => {
      const r = e.target.closest(".cmdk-row");
      if (r && +r.dataset.i !== ACTIVE) setActive(+r.dataset.i, false);
    });
    list.addEventListener("click", (e) => {
      const r = e.target.closest(".cmdk-row");
      if (r) runAt(+r.dataset.i);
    });
    dlg.addEventListener("mousedown", (e) => { if (e.target === dlg) close(); });
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); back(); });
    dlg.addEventListener("close", () => { STACK = []; });
    return dlg;
  }

  function level() {
    return STACK.length ? STACK[STACK.length - 1] : null;
  }

  // The whole hint where the box holds it; a narrower box (a phone) says "Search…" whole rather than cut the hint at
  // "…kernels, set".
  let hintCtx = null;
  function fits(text) {
    if (!input.clientWidth) return true;
    hintCtx = hintCtx || document.createElement("canvas").getContext("2d");
    hintCtx.font = getComputedStyle(input).font;
    return hintCtx.measureText(text).width <= input.clientWidth;
  }
  function placeholder() {
    const L = level();
    if (L) return L.placeholder || /* not a wait: an action label, input hint or layout measurement. */ "Filter…";
    const all = /* not a wait: an action label, input hint or layout measurement. */ "Search actions, panes, kernels, settings…";
    return fits(all) ? all : /* not a wait: an action label, input hint or layout measurement. */ "Search…";
  }

  function paintScope(scope) {
    const L = level();
    const text = L ? L.title : scope ? SCOPES[scope].label : "";
    scopeEl.hidden = !text;
    scopeEl.textContent = text ? text + " ›" : "";
  }

  function sideHtml(e) {
    if (e.state) {
      const on = !!e.state();
      return `<span class="cmdk-switch${on ? " on" : ""}" aria-hidden="true"></span>`;
    }
    if (e.radio) return e.radio() ? `<span class="cmdk-check" aria-hidden="true">✓</span>` : "";
    if (e.sub) return `<span class="cmdk-val">${esc(e.value ? e.value() : "")}</span><span class="cmdk-go">›</span>`;
    if (e.value && e.value()) return `<span class="cmdk-val">${esc(e.value())}</span>` + (e.side || "");
    return e.side || "";
  }

  function titleHtml(title, hits) {
    if (!hits || !hits.length) return esc(title);
    let out = "", on = false;
    const H = new Set(hits);
    for (let i = 0; i < title.length; i++) {
      const h = H.has(i);
      if (h && !on) { out += "<mark>"; on = true; }
      if (!h && on) { out += "</mark>"; on = false; }
      out += esc(title[i]);
    }
    return out + (on ? "</mark>" : "");
  }

  function rowHtml(i, e, hits) {
    const why = e.disabled ? e.disabled() : "";
    // note: the reason an enabled entry will answer with when run.
    const note = !why && e.note ? e.note() : "";
    // a reason, the dimmed row's or an enabled row's note, shows its head; the hover has all of it
    const tip = why || note;
    const meta = (tip && whyFace(tip)) || e.meta || "";
    const on = e.state ? e.state() : e.radio ? e.radio() : null;
    const state = on == null ? "" : ` aria-checked="${!!on}"`;
    // A tutorial's detail goes under its title whatever its length, so the list of tutorials reads as even rows.
    const stack = e.kind === "Kernel" && e.order > 0 ? " stack" : "";
    // A value lists only under the chip that names its setting, where every row is one, so it names no kind.
    const val = e.kind === "Value";
    return `<div class="cmdk-row${why ? " dis" : ""}${stack}${val ? " val" : ""}" role="option" id="cmdk-o-${i}" ` +
      `data-i="${i}" aria-selected="false"${why ? ' aria-disabled="true"' : ""}${state}>` +
      `<span class="cmdk-ico">${svg(e.icon || ICON_OF[e.kind] || "action")}</span>` +
      `<span class="cmdk-main"><span class="cmdk-title">${titleHtml(e.title, hits)}</span>` +
      (meta ? `<span class="cmdk-meta${tip ? " why" : ""}"${tip && tip !== meta ? ` title="${esc(tip)}"` : ""}>${esc(meta)}</span>` : "") +
      `</span>` +
      `<span class="cmdk-side">${sideHtml(e)}</span>` +
      (val ? "" : `<span class="cmdk-kind">${esc(e.kindLabel || e.kind)}</span>`) +
      `</div>`;
  }

  function paint() {
    const L = level();
    const raw = input.value;
    const { scope, q } = L ? { scope: "", q: raw.trim() } : parseQuery(raw);
    paintScope(scope);
    input.placeholder = placeholder();
    let pool = L ? L.entries : scope === "$" ? symbolPool() : ENTRIES;
    if (!L) {
      const kinds = scope ? SCOPES[scope].kinds : null;
      if ((scope === "@" && q) || (!scope && q.length >= 3)) pool = pool.concat(FN_POOL);
      if (kinds) pool = pool.filter(e => kinds.indexOf(e.kind) >= 0);
    }
    const parts = [];
    ROWS = [];
    let total = 0;
    if (!q && !L) {
      const byId = new Map(pool.map(e => [e.id, e]));
      const recent = recentIds().map(id => byId.get(id)).filter(e => e && !isDisabled(e));
      const tutorials = pool.filter(e => e.kind === "Kernel" && e.order > 0 && !e.tail)
        .sort((a, b) => a.order - b.order);
      // No kernel: lead with the ways to get one; what cannot run is never suggested.
      const SUGGEST = (window.KSubject && KSubject.none && KSubject.none())
        ? ["act:newkernel", "act:projects", "help:guide", "act:search", "act:settings",
           "help:keys", "help:welcome"]
        : ["act:build", "act:run", "act:profile", "set:src.heat",
           "act:unroll", "act:search", "act:settings", "help:keys"];
      const sugg = scope ? pool.slice(0, MAX_ROWS)
        : SUGGEST.map(id => byId.get(id)).filter(e => e && recent.indexOf(e) < 0 && !isDisabled(e));
      const section = (label, es) => {
        if (!es.length) return;
        parts.push(`<div class="cmdk-group" role="presentation">${esc(label)}</div>`);
        es.forEach(e => { parts.push(rowHtml(ROWS.length, e, null)); ROWS.push({ e }); });
      };
      if (!scope) section("Recent", recent.filter(e => tutorials.indexOf(e) < 0));
      section(scope ? SCOPES[scope].label : "Suggested", sugg);
      if (!scope) section("Tutorials", tutorials.slice(0, Math.max(0, MAX_ROWS - ROWS.length)));
      total = scope ? pool.length : ROWS.length;
    } else if (!q && L) {
      L.entries.forEach(e => { parts.push(rowHtml(ROWS.length, e, null)); ROWS.push({ e }); });
      total = ROWS.length;
    } else {
      const r = rank(pool, q, { limit: MAX_ROWS, recent: recentIds() });
      r.rows.forEach(x => { parts.push(rowHtml(ROWS.length, x.e, x.hits)); ROWS.push(x); });
      total = r.total;
    }
    if (!ROWS.length && !q && scope)
      parts.push(`<div class="cmdk-empty">No ${esc(SCOPES[scope].label)} here</div>`);
    else if (!ROWS.length)
      parts.push(`<div class="cmdk-empty">Nothing matches <b>${esc(q)}</b>` +
        (scope || L ? "" : ` — try <b>&gt;</b> for commands or <b>#</b> for settings`) + `</div>`);
    else if (total > ROWS.length)
      parts.push(`<div class="cmdk-more">${total - ROWS.length} more — keep typing</div>`);
    list.innerHTML = parts.join("");
    moreCue();
    countEl.textContent = q ? String(total) : "";
    if (ACTIVE >= ROWS.length) ACTIVE = ROWS.length - 1;
    if (ACTIVE < 0 && ROWS.length) ACTIVE = 0;
    setActive(ACTIVE, true);
  }

  function setActive(i, scroll) {
    const prev = list.querySelector(".cmdk-row.act");
    if (prev) { prev.classList.remove("act"); prev.setAttribute("aria-selected", "false"); }
    ACTIVE = i;
    const row = i >= 0 ? $("cmdk-o-" + i) : null;
    if (!row) { input.removeAttribute("aria-activedescendant"); return; }
    row.classList.add("act"); row.setAttribute("aria-selected", "true");
    input.setAttribute("aria-activedescendant", row.id);
    if (scroll) row.scrollIntoView({ block: "nearest" });
  }

  function move(d) {
    if (!ROWS.length) return;
    const n = ROWS.length;
    let i = ACTIVE < 0 ? 0 : ACTIVE + d;
    if (Math.abs(d) === 1) i = (i + n) % n;          // arrows wrap
    else i = Math.max(0, Math.min(n - 1, i));         // page keys clamp
    setActive(i, true);
  }

  function flash(row) {
    if (!row) return;
    row.classList.remove("nope"); void row.offsetWidth; row.classList.add("nope");
  }

  function runAt(i) {
    const x = ROWS[i];
    if (!x) return;
    const e = x.e;
    const why = e.disabled ? e.disabled() : "";
    if (why) {
      sayWhy(`${e.title}: ${why}`);
      setActive(i, true); flash($("cmdk-o-" + i));
      return;
    }
    sayWhy("");
    if (e.sub) {
      const L = e.sub();
      remember(e.id);
      STACK.push(L);
      input.value = ""; ACTIVE = 0; list.scrollTop = 0;
      const cur = L.entries.findIndex(v => v.radio && v.radio());
      paint();
      if (cur >= 0) setActive(cur, true);
      return;
    }
    const parent = level();
    // a symbol would push the commands out of Recent, and so would a row listed only in an editor (recent: false)
    remember(STACK.length || e.kind === "Symbol" || e.recent === false ? null : e.id);
    close(true);
    // After the palette has left the top layer: a command may open its own modal or move focus.
    setTimeout(() => {
      let ret;
      try { ret = e.run(); } catch (err) { console.error("cmdk:", err); return; }
      if (ret && typeof ret.then === "function" && (e.state || e.radio)) return;
      if (e.state) toast(`${e.title}: ${e.state() ? "on" : "off"}`);
      else if (e.radio && parent) toast(`${parent.title}: ${e.title}`);
    }, 0);
  }

  // Fade the bottom edge: a row cut by the footer otherwise reads as the last one.
  function moreCue() {
    if (!list) return;
    list.classList.toggle("cmdk-more-below",
      list.scrollTop + list.clientHeight < list.scrollHeight - 2);
  }
  function sayWhy(text) {
    const el = $("cmdkWhy");
    if (!el) return;
    el.textContent = text || "";
    moreCue();                       // the line took (or gave back) the list's room
  }

  let toastEl = null, toastTimer = null;
  function toast(text, ms, busy = false, startedAt) {
    if (!toastEl) {
      toastEl = document.createElement("div");
      toastEl.className = "cmdk-toast"; toastEl.id = "cmdkToast";
      toastEl.setAttribute("role", "status"); toastEl.setAttribute("aria-live", "polite");
      document.body.appendChild(toastEl);
    }
    KElapsed.show(toastEl, KElapsed.escape(text), busy, busy ? startedAt ?? performance.now() : undefined);
    toastEl.classList.add("on");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("on"), ms || 1600);
  }

  function back() {
    sayWhy("");
    if (STACK.length) { STACK.pop(); input.value = ""; ACTIVE = 0; list.scrollTop = 0; paint(); return; }
    close();
  }

  function onKey(e) {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "PageDown") { e.preventDefault(); move(8); }
    else if (e.key === "PageUp") { e.preventDefault(); move(-8); }
    else if (e.key === "Enter") { e.preventDefault(); runAt(ACTIVE); }
    else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); back(); }
    else if (e.key === "Backspace" && !input.value && STACK.length) { e.preventDefault(); back(); }
    else if (e.key === "Tab") { e.preventDefault(); move(e.shiftKey ? -1 : 1); }
  }

  function open(query) {
    ensure();
    if (dlg.open) { input.focus(); input.select(); return; }
    // First, so a menu that held the focus hands it back to its own button, which Escape then returns to.
    try { document.dispatchEvent(new CustomEvent("kscope:palette-open")); } catch (e) { /* a listener threw */ }
    opener = document.activeElement;
    STACK = [];
    ENTRIES = buildEntries();
    input.value = query || "";
    ACTIVE = 0;
    dlg.showModal();
    list.scrollTop = 0;
    paint();
    input.focus();
    if (query) input.setSelectionRange(input.value.length, input.value.length);
    // Server-kept settings show only once the palette's own read has returned the serve's values (settings above):
    // a fresh page reads them only when Settings or the GPU chip opens, so the palette asks until one read answers.
    // A refused read (403) is final; a failed one is asked again at the next open.
    const KS = window.KSettings;
    if (!serverRead && KS && KS.server && KS.server.load && !KS.server.refused()) {
      KS.server.load().then((p) => {
        if (!p || serverRead) return;
        serverRead = true;
        ENTRIES = buildEntries();              // the root list, which a nested level returns to
        // repaint only while the first row is highlighted, as typing does: a row the user moved to stays where it
        // is until the next keystroke
        if (dlg.open && !STACK.length && ACTIVE <= 0) paint();
      }, () => { /* the store answers null rather than throwing; a throw here leaves the list as it was */ });
    }
    // The rows the serve's status decides (Share public link…, KShare.on) come with its first read: a palette opened
    // before that lands builds its root list again when it does, and repaints as above.
    const P = window.Panes;
    if (P && P.statusSync && P.probeStatus && P.statusSync() === undefined) {
      P.probeStatus().then(() => {
        if (!dlg.open) return;
        ENTRIES = buildEntries();
        if (!STACK.length && ACTIVE <= 0) paint();
      }, () => { /* a failed read leaves the list as it was */ });
    }
  }

  function close(keepFocus) {
    if (!dlg || !dlg.open) return;
    dlg.close();
    sayWhy("");
    STACK = [];
    const back = opener;
    opener = null;
    if (!keepFocus && back && back.isConnected && back.focus) {
      try { back.focus({ preventScroll: true }); } catch (err) { /* gone */ }
    }
  }

  // The palette on the project's symbols, its query "$": a second press while it is open starts the symbol search
  // again.
  function openSymbols() {
    if (!dlg || !dlg.open) { open("$"); return; }
    STACK = []; input.value = "$"; ACTIVE = 0; sayWhy(""); list.scrollTop = 0;
    paint(); input.focus();
  }
  // Ctrl+Alt+O, ⌥⌘O on a Mac. Where Ctrl+Alt is AltGr (Windows) and types a character, the key types it.
  const symbolKey = (e) => e.altKey && !e.shiftKey && (MAC ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey)
    && !(e.getModifierState && e.getModifierState("AltGraph"))
    && (MAC ? e.code === "KeyO" : (e.key || "").toLowerCase() === "o");

  document.addEventListener("keydown", (e) => {
    if (symbolKey(e)) { e.preventDefault(); e.stopPropagation(); openSymbols(); return; }
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    // A layout whose letters are not Latin (Cyrillic, Greek) names the key by where P sits, as Ctrl+Shift+P is the way
    // out of a code editor; a Latin layout keeps its own letter, so Dvorak's Ctrl+Shift+L stays Monaco's.
    const k = /^[a-z]$/i.test(e.key || "") || e.code !== "KeyP" ? (e.key || "").toLowerCase() : "p";
    // the Source pane's early view (srcearly.js) stands in for the editor until Monaco has loaded
    const inEditor = !!(e.target && e.target.closest && e.target.closest(".monaco-editor, .src-early"));
    const palette = (k === "p" && e.shiftKey) || (k === "k" && !e.shiftKey && !inEditor);
    if (!palette) return;
    e.preventDefault(); e.stopPropagation();
    if (dlg && dlg.open) close(); else open();
  }, true);

  window.KCmdk = Object.assign(API, {
    init: (opts) => { CHOICES = (opts && opts.choices) || null; },
    open, close, openSymbols,
    leaveEditor,                 // an editor's own F1 rows leave it the same way (settings.js editorWayOut)
    isOpen: () => !!(dlg && dlg.open),
    entries: () => buildEntries(),
  });
})();
