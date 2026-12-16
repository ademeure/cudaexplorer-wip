"use strict";
// window.KVPreview: a read-only look at a saved version's source or SASS (WEBUI_MAP.md "Version preview"), diffed
// against the working build or the previous version in the step list, in Monaco's diff editor. ←/→ step versions, `show`
// filters them; choices persist per viewer. The pure half runs in node (tests/js_vpreview_logic.mjs).
(function () {
  // =========================================================== pure half
  const OPT_KEY = "ks:vpreview@1";
  const FILTERS = [
    ["all", "all versions"],
    ["run", "ran on a GPU"],
    ["build", "built only"],
    ["agent", "made by an agent"],
    ["star", "★ bookmarked"],
  ];
  const DEFAULTS = { layout: "inline", scope: "changes", context: 3,
                     ws: false, against: "current", filter: "all",
                     part: "source" };
  const ONE_OF = { layout: ["side", "inline"], scope: ["changes", "whole"],
                   against: ["current", "previous"],
                   filter: FILTERS.map((f) => f[0]), part: ["source", "sass"] };

  /** Any stored or partial options -> a full, valid set. */
  function normOpts(o) {
    const out = Object.assign({}, DEFAULTS);
    if (!o || typeof o !== "object") return out;
    Object.keys(ONE_OF).forEach((k) => {
      if (ONE_OF[k].indexOf(o[k]) >= 0) out[k] = o[k];
    });
    const c = Number(o.context);
    if (Number.isInteger(c) && c >= 0 && c <= 50) out.context = c;
    if (typeof o.ws === "boolean") out.ws = o.ws;
    return out;
  }
  function loadOpts(storage) {
    try { return normOpts(JSON.parse(storage.getItem(OPT_KEY) || "null")); }
    catch (e) { return normOpts(null); }
  }
  function saveOpts(storage, o) {
    try { storage.setItem(OPT_KEY, JSON.stringify(normOpts(o))); return true; }
    catch (e) { return false; }
  }

  const COPY_RE = /^(.+)--agent-([A-Za-z0-9_]{1,32})$/;
  const stem = (f) => String(f || "").replace(/\.json$/, "");
  /** The agent whose copy `file` is, of target `base` (both artifact file
   *  names or stems), or null. */
  function agentOf(file, base) {
    const m = COPY_RE.exec(stem(file));
    return m && (!base || m[1] === stem(base)) ? m[2] : null;
  }

  // Newest first: the version crumb's own rows plus every agent copy's.
  function kernelVersions(versions, file, aliases) {
    const want = stem(file);
    const wvid = aliases ? aliases[file] || null : null;
    const out = [];
    (versions || []).forEach((v, i) => {
      if (!v || !v.id) return;
      const art = (v.resources && v.resources.original_artifact) || "";
      if (v.id === wvid || stem(art) === want || agentOf(art, want))
        out.push({ v, i });
    });
    // The catalog is in creation order; a stamp breaks ties the same way, by the moment it names.
    out.sort((a, b) => (whenMs(b.v.created_at) - whenMs(a.v.created_at)) || (b.i - a.i));
    return out.map((x) => x.v);
  }

  /** The runs of target `file` (and its copies): the states they measured
   *  and the bytes they ran. `runs` = rindex rows. */
  function runIndex(runs, file) {
    const want = stem(file);
    const vids = new Set(), shas = new Set();
    (runs || []).forEach((r) => {
      if (!r) return;
      const a = stem(r.artifact);
      if (a && a !== want && !agentOf(a, want)) return;
      if (r.measured_version_id) vids.add(r.measured_version_id);
      else if (r.version_id && !r.cubin_sha256) vids.add(r.version_id);
      if (r.cubin_sha256) shas.add(r.cubin_sha256);
    });
    return { vids, shas };
  }

  // runs null (history unreadable): run and build are null (unknown), never "built only".
  function kindsOf(v, file, runs, starred) {
    const sha = v && v.hashes ? v.hashes.cubin_sha256 : null;
    const run = runs ? !!(v && (runs.vids.has(v.id) || (sha && runs.shas.has(sha)))) : null;
    const art = (v && v.resources && v.resources.original_artifact) || "";
    return { run, build: run === null ? null : !run, agent: !!agentOf(art, file),
             star: !!(v && starred && starred(v.id)) };
  }

  // Keeps the version on screen wherever it sits, and every version of unknown kind.
  function stepList(all, filter, kinds, keep) {
    if (!filter || filter === "all") return all.slice();
    return all.filter((v) => {
      const k = (kinds(v) || {})[filter];
      return v.id === keep || k === null || k;
    });
  }

  // dir -1 = older (←), +1 = newer (→); null at either end.
  function step(list, vid, dir) {
    const i = list.findIndex((v) => v.id === vid);
    if (i < 0) return list.length ? list[0].id : null;
    const j = dir < 0 ? i + 1 : i - 1;
    return j >= 0 && j < list.length ? list[j].id : null;
  }

  /** The texts the preview diffs, from a frozen or live artifact:
   *  `source` = the main file (a multi-file artifact's first file). */
  function sourceOf(art) {
    if (!art || typeof art !== "object") return null;
    if (Array.isArray(art.files) && art.files.length && art.files[0] &&
        typeof art.files[0].orig_source === "string")
      return art.files[0].orig_source;
    return typeof art.orig_source === "string" ? art.orig_source : null;
  }

  // The kernel on screen, else the viewed version's first. Never a per-side fallback: a side without it says so.
  function pickFunc(screenFn, viewedFns) {
    if (typeof screenFn === "string" && screenFn) return screenFn;
    return (viewedFns && viewedFns.length) ? viewedFns[0] : null;
  }

  // null when the key is someone else's. ctx: {inPreview, editable, monaco, widget, modal}.
  function keyAction(key, shift, ctx) {
    const c = ctx || {};
    if (!c.inPreview || c.modal) return null;
    if (c.widget) return null;
    if (key === "Escape") return "close";
    if (c.editable || c.monaco) return null;       // the diff's own keys (arrows select text)
    if (key === "ArrowLeft") return "older";
    if (key === "ArrowRight") return "newer";
    if (key === "n" || (key === "F7" && !shift)) return "next";
    if (key === "p" || (key === "F7" && shift)) return "prev";
    return null;
  }

  const API = { OPT_KEY, FILTERS, DEFAULTS, normOpts, loadOpts, saveOpts,
                agentOf, kernelVersions, runIndex, kindsOf, stepList, step,
                sourceOf, pickFunc, keyAction };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof document === "undefined" || typeof window === "undefined") return;

  // ============================================================ the page
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  let HOST = null;          // app.js's hooks (init)
  let OPTS = loadOpts(window.localStorage);
  let VID = null;           // the version on screen
  let TOK = 0;              // a newer paint voids an older one's awaits
  let DIFF = null, MODELS = [];
  let RUNS = null;          // {t, rows}: data/rindex.json, re-read after 30 s
  const ARTS = new Map();   // vid -> Promise<artifact | null>, immutable
  const READ = new Set();   // vids whose snapshot read has landed, so a paint of them never waits
  let FRAME = null;         // the question (kernel, part, against) the drawn diff or note answers; null: none yet
  let ASKED = null;         // the question the paint under way answers

  function init(host) { HOST = host || null; }
  const versions = () => (HOST && HOST.versions ? HOST.versions() : []) || [];
  const aliases = () => (HOST && HOST.aliases ? HOST.aliases() : {}) || {};
  const subjectFile = () => (HOST && HOST.file ? HOST.file() : null);
  const nameOf = (vid) => {
    const A = window.AppLive;
    const n = A && A.stateName ? A.stateName(vid) : null;
    return n || (window.KVName ? KVName.short(vid) : String(vid || "").slice(0, 12));
  };
  const starred = (vid) => !!(window.KBookmarks && KBookmarks.of && KBookmarks.of(vid));

  function store(o) { OPTS = normOpts(Object.assign({}, OPTS, o)); saveOpts(window.localStorage, OPTS); }

  function css() {
    if (!window.Panes || document.getElementById("ks-vpreview-css")) return;
    Panes.injectCss("ks-vpreview-css", `
#ksPreview{position:fixed;inset:0;z-index:120;background:color-mix(in srgb, var(--c000000) 40%, transparent);
  display:flex;align-items:center;justify-content:center}
#ksPreview[hidden]{display:none}
#ksPreview .kspv-box{background:var(--panel);color:var(--fg);
  border:1px solid var(--border);border-radius:6px;
  box-shadow:var(--ch-shadow);width:min(120em,96vw);height:min(88vh,60em);
  display:flex;flex-direction:column;min-width:0;
  font-size:max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1)))}
#ksPreview .kspv-head,#ksPreview .kspv-tools{display:flex;flex-wrap:wrap;gap:.35em .7em;
  align-items:center;padding:6px 10px;border-bottom:1px solid var(--border)}
#ksPreview .kspv-title{font-family:var(--mono);font-weight:600;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:min(40em,60vw)}
#ksPreview .kspv-note{color:var(--muted)}
#ksPreview .kspv-chip{border:1px solid var(--border);border-radius:9px;
  padding:0 6px;color:var(--muted)}
#ksPreview button,#ksPreview select,#ksPreview input[type=number]{font:inherit;
  color:inherit;background:var(--bg);border:1px solid var(--border);
  border-radius:4px;padding:1px 6px;min-height:22px}
#ksPreview button{cursor:pointer}
#ksPreview button[disabled]{opacity:.4;cursor:default}
#ksPreview .kspv-x{margin-left:auto}
#ksPreview label:not([hidden]){display:inline-flex;gap:.3em;align-items:center;white-space:nowrap}
#ksPreview .kspv-steps{display:inline-flex;gap:.7em;align-items:center;white-space:nowrap}
#ksPreview input[type=number]{width:3.6em}
#ksPreview .kspv-sides{padding:3px 10px;color:var(--muted);flex:none;
  border-bottom:1px solid var(--border);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#ksPreview .kspv-sides:empty{display:none}
#ksPreview .kspv-body{flex:1 1 auto;min-height:0;position:relative;overflow:auto}
#ksPreview .kspv-mon{position:absolute;inset:0}
#ksPreview .kspv-mon[hidden]{display:none}
#ksPreview .kspv-still{position:absolute;inset:0;overflow:hidden}
#ksPreview .kspv-msg{padding:10px 12px}
#ksPreview .kspv-plain{font-family:var(--mono);white-space:pre;line-height:1.35;padding:6px 0}
#ksPreview .kspv-l{padding:0 12px}
#ksPreview .kspv-add{background:color-mix(in srgb, var(--ok) 15%, transparent)}
#ksPreview .kspv-del{background:color-mix(in srgb, var(--bad) 15%, transparent)}`);
  }

  function box() {
    let el = document.getElementById("ksPreview");
    if (el) return el;
    css();
    el = document.createElement("div");
    el.id = "ksPreview";
    el.hidden = true;
    el.setAttribute("role", "dialog");
    el.setAttribute("aria-label", "Version preview");
    const sel = (id, label, opts, title) => `<label title="${esc(title)}">${label} <select id="${id}">` +
      opts.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("") + `</select></label>`;
    el.innerHTML = `<div class="kspv-box">
      <div class="kspv-head">
        <button type="button" id="kspvOlder" title="The older version (←)">← older</button>
        <span class="kspv-title" id="kspvVid"></span>
        <button type="button" id="kspvNewer" title="The newer version (→)">newer →</button>
        <span class="kspv-note" id="kspvPos"></span>
        <span id="kspvKinds"></span>
        <span class="kspv-chip" title="Nothing here builds or writes">read-only</span>
        <button type="button" class="kspv-x" id="kspvClose" title="Close (Esc)">close</button>
      </div>
      <div class="kspv-tools">` +
      sel("kspvFilter", "show", FILTERS, "Which versions ← and → step through") +
      sel("kspvAgainst", "against", [["current", "the working build"], ["previous", "the previous version"]],
          "Diff this version against the working build, or against the version before it in the list") +
      sel("kspvPart", "", [["source", "source"], ["sass", "SASS"]], "The frozen source, or the frozen SASS of the function on screen") +
      sel("kspvLayout", "", [["side", "side by side"], ["inline", "unified"]], "Two columns, or one") +
      sel("kspvScope", "", [["changes", "changes only"], ["whole", "whole file"]], "Fold the unchanged lines, or show every line") +
      `<label id="kspvCtxL" title="Unchanged lines kept around each change">context <input type="number" id="kspvCtx" min="0" max="50" step="1"></label>` +
      `<label title="Lines that differ only in leading or trailing whitespace count as equal"><input type="checkbox" id="kspvWs"> ignore whitespace</label>` +
      // one group, so a wrapping bar never splits the two steps or parts them from the count
      `<span class="kspv-steps"><button type="button" id="kspvPrevCh" title="The previous change (p)">↑ change</button>` +
      `<button type="button" id="kspvNextCh" title="The next change (n)">↓ change</button>` +
      `<span class="kspv-note" id="kspvCount"></span></span>
      </div>
      <div class="kspv-sides" id="kspvSides"></div>
      <div class="kspv-body" id="kspvBody"></div></div>`;
    document.body.appendChild(el);
    const $ = (id) => el.querySelector("#" + id);
    $("kspvClose").onclick = close;
    el.addEventListener("click", (e) => { if (e.target === el) close(); });
    $("kspvOlder").onclick = () => go(-1);
    $("kspvNewer").onclick = () => go(1);
    $("kspvPrevCh").onclick = () => jump(-1);
    $("kspvNextCh").onclick = () => jump(1);
    $("kspvFilter").onchange = (e) => { store({ filter: e.target.value }); paint(); };
    $("kspvAgainst").onchange = (e) => { store({ against: e.target.value }); paint(); };
    $("kspvPart").onchange = (e) => { store({ part: e.target.value }); paint(); };
    $("kspvLayout").onchange = (e) => { store({ layout: e.target.value }); applyView(); };
    $("kspvScope").onchange = (e) => { store({ scope: e.target.value }); applyView(); };
    // the field then shows the count the diff uses (999 is 50, a blank is 0)
    $("kspvCtx").onchange = (e) => { store({ context: Math.max(0, Math.min(50, parseInt(e.target.value, 10) || 0)) });
      e.target.value = String(OPTS.context); applyView(); };
    // The diff on screen is Monaco's answer under the old option until its next one lands, so the frame waits.
    $("kspvWs").onchange = (e) => { store({ ws: !!e.target.checked }); if (DIFF && MODELS.length === 2) await_(); applyView(); };
    // On the window, capturing: ahead of the source stack's Esc.
    window.addEventListener("keydown", onKey, true);
    return el;
  }

  function modalOpen() {
    try { return !!document.querySelector("dialog:modal"); }
    catch (err) { return !!document.querySelector("dialog[open]"); }
  }
  // The preview is modal: Tab and Shift+Tab walk its own controls and the diff, and wrap at either end rather than
  // leave for the page behind the backdrop. The still copy of the last diff is inert, so its copied text areas are not
  // stops.
  function trapTab(e, el) {
    const stops = [...el.querySelectorAll("button, select, input, textarea, [tabindex]")].filter((c) =>
      !c.disabled && c.tabIndex >= 0 && !c.closest("[inert]") && c.getClientRects().length
      && getComputedStyle(c).visibility !== "hidden");
    if (!stops.length) return;
    const at = stops.indexOf(document.activeElement);
    const next = e.shiftKey ? (at <= 0 ? stops[stops.length - 1] : null)
      : (at < 0 || at === stops.length - 1 ? stops[0] : null);
    if (!next) return;
    e.preventDefault(); e.stopPropagation();
    next.focus();
  }
  function onKey(e) {
    const el = document.getElementById("ksPreview");
    if (!el || el.hidden || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Tab" && !modalOpen()) { trapTab(e, el); return; }
    const t = e.target instanceof Element ? e.target : null;
    const inPreview = !t || t === document.body || t === document.documentElement
      || el.contains(t);
    const monaco = !!(t && t.closest(".monaco-editor"));
    const widget = !!(t && t.closest(".monaco-editor .editor-widget, .monaco-editor .find-widget"));
    // Monaco's own text area is the read-only diff: Esc there still closes.
    const editable = !!(t && !monaco && (t.closest("input, textarea, select, [contenteditable]:not([contenteditable=false])")));
    const act = keyAction(e.key, e.shiftKey, { inPreview, modal: modalOpen(),
                                               editable, monaco, widget });
    if (!act) return;
    if (act === "close") close();
    else if (act === "older") go(-1);
    else if (act === "newer") go(1);
    else if (act === "next") jump(1);
    else if (act === "prev") jump(-1);
    e.preventDefault(); e.stopPropagation();
  }

  // What had focus when the preview opened: closing hands focus back to it, or to its replacement when a list (History)
  // repainted its rows meanwhile, found by its action and version inside the same host.
  let OPENER = null, AGAIN = null;
  function opened(from) {
    OPENER = from;
    const host = from.parentElement && from.parentElement.closest("[id]");
    AGAIN = host && from.dataset.act ? { host: host.id, sel: `[data-act="${CSS.escape(from.dataset.act)}"]` +
      (from.dataset.vid ? `[data-vid="${CSS.escape(from.dataset.vid)}"]` : "") } : null;
  }
  function opener() {
    if (OPENER && OPENER.isConnected) return OPENER;
    const host = AGAIN && document.getElementById(AGAIN.host);
    return host ? host.querySelector(AGAIN.sel) : null;
  }
  function close() {
    const el = document.getElementById("ksPreview");
    const had = !!el && !el.hidden && (el.contains(document.activeElement) || document.activeElement === document.body);
    if (el) el.hidden = true;
    const back = had ? opener() : null;
    if (back) back.focus({ preventScroll: true });
    OPENER = AGAIN = null;
    TOK++;
    // Kept for the next open: disposing it while its worker answers throws.
    clearView();
  }
  // Disposing a pair while Monaco computes its diff throws: dispose after the next diff or 2 s.
  function retire(models) {
    if (!models || !models.length) return;
    let done = false, sub = null, timer = null;
    const go = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      try { if (sub) sub.dispose(); } catch (e) { /* gone */ }
      models.forEach((m) => { try { m.dispose(); } catch (e) { /* gone */ } });
    };
    timer = setTimeout(go, 2000);
    try { if (DIFF) sub = DIFF.onDidUpdateDiff(go); } catch (e) { /* timer only */ }
  }
  // mid-session (a message, one side alone): the editor stays, its models go
  function clearView() {
    clearTimeout(WAIT);
    WAIT = null;
    if (DIFF) { try { DIFF.setModel(null); } catch (e) { /* disposed */ } }
    const old = MODELS;
    MODELS = [];
    retire(old);
  }
  // Detach the models first (srcpair.js), then dispose; only when the host is rebuilt, never on close.
  function teardown() {
    const old = MODELS;
    MODELS = [];
    if (DIFF) {
      try { if (window.KSettings && KSettings.monaco) KSettings.monaco.unregister(DIFF); } catch (e) { /* none */ }
      try { DIFF.setModel(null); } catch (e) { /* disposed */ }
      try { DIFF.dispose(); } catch (e) { /* gone */ }
      DIFF = null;
    }
    retire(old);
  }
  // the body: the diff editor's host (kept for the session) and the
  // message / plain view beside it
  function views() {
    const body = box().querySelector("#kspvBody");
    let mon = body.querySelector(":scope > .kspv-mon"), alt = body.querySelector(":scope > .kspv-alt");
    if (!mon || !alt) {
      teardown();
      body.innerHTML = `<div class="kspv-mon" hidden></div><div class="kspv-alt"></div>`;
      mon = body.querySelector(".kspv-mon");
      alt = body.querySelector(".kspv-alt");
    }
    return { mon, alt };
  }
  function altView(html) {
    clearView();
    FRAME = ASKED;
    const { mon, alt } = views();
    mon.hidden = true;
    alt.innerHTML = html;
    const n = box().querySelector("#kspvCount");
    n.textContent = "";
    n.hidden = false;         // fit() hid it under the "same" note
    steps(false);             // a message or plain text has no diff to step through
  }
  // ↑ change / ↓ change step through the diff on screen
  function steps(on) {
    for (const id of ["kspvPrevCh", "kspvNextCh"]) box().querySelector("#" + id).disabled = !on;
  }

  // A refusal, network error or malformed file is "unavailable" and not cached.
  async function runs() {
    if (RUNS && Date.now() - RUNS.t < 30000) return RUNS.rows;
    if (!window.Panes) return null;
    const t = await Panes.httpJson("data/rindex.json", { cache: "no-store" });
    if (!(t.ok && t.json && Array.isArray(t.json.runs))) return null;
    RUNS = { t: Date.now(), rows: t.json.runs };
    return RUNS.rows;
  }
  function artifact(desc) {
    const vid = desc && desc.id;
    if (!vid) return Promise.resolve(null);
    if (ARTS.has(vid)) return ARTS.get(vid);
    const rel = desc.resources && desc.resources.artifact;
    const p = rel && window.Panes
      ? Panes.httpJson("data/" + rel, { cache: "no-cache" }).then((t) => (t.ok ? t.json : null), () => null)
      : Promise.resolve(null);
    p.then((a) => { if (a) READ.add(vid); else ARTS.delete(vid); });    // a failed read retries
    ARTS.set(vid, p);
    return p;
  }
  // why: "source" (no source text), "nofn" (no such function), "rows" (no SASS rows).
  function sideOf(art, part, fn) {
    if (!art) return { text: null, why: part === "source" ? "source" : "rows" };
    if (part === "source") {
      const t = sourceOf(art);
      return t == null ? { text: null, why: "source" } : { text: t };
    }
    if (!fn || !Object.prototype.hasOwnProperty.call(art.functions || {}, fn))
      return { text: null, why: "nofn" };
    const rows = HOST && HOST.sassRows ? HOST.sassRows(art, fn) : null;
    return rows && rows.length ? { text: rows.join("\n") } : { text: null, why: "rows" };
  }

  // ---- the list
  function lists() {
    const file = subjectFile();
    const all = kernelVersions(versions(), file, aliases());
    return { file, all };
  }

  /** Open the preview on version `vid` of the kernel on screen. */
  let OPEN_FILE = null;     // the kernel the preview was opened on
  function open(vid) {
    VID = vid;
    OPEN_FILE = subjectFile();
    FRAME = null;             // the last open's frame answers nothing asked now
    const el = box();
    const from = document.activeElement;
    if (el.hidden && from && from !== document.body && !el.contains(from)) opened(from);
    el.hidden = false;
    // Keys go to the preview, not the control that opened it.
    const bx = el.querySelector(".kspv-box");
    if (bx) { bx.tabIndex = -1; try { bx.focus({ preventScroll: true }); } catch (err) { /* none */ } }
    paint();
  }
  function go(dir) {
    const L = CURRENT;
    if (!L) return;
    const n = step(L.list, VID, dir);
    if (n) { VID = n; paint(); }
  }
  let CURRENT = null;       // {list, all, kinds} of the last paint

  async function paint() {
    const tok = ++TOK;
    const el = box();
    const $ = (id) => el.querySelector("#" + id);
    $("kspvFilter").value = OPTS.filter;
    $("kspvAgainst").value = OPTS.against;
    $("kspvPart").value = OPTS.part;
    $("kspvLayout").value = OPTS.layout;
    $("kspvScope").value = OPTS.scope;
    $("kspvCtx").value = String(OPTS.context);
    $("kspvCtxL").hidden = OPTS.scope !== "changes";
    $("kspvWs").checked = OPTS.ws;
    const { file, all } = lists();
    const rows = await runs();
    if (tok !== TOK) return;
    const ri = rows ? runIndex(rows, file) : null;
    const kinds = (v) => kindsOf(v, file, ri, starred);
    const list = stepList(all, OPTS.filter, kinds, VID);
    CURRENT = { list, all, kinds };
    const i = list.findIndex((v) => v.id === VID);
    const desc = all.find((v) => v.id === VID) || versions().find((v) => v && v.id === VID) || null;
    $("kspvVid").textContent = nameOf(VID) + (desc && desc.label ? " · " + desc.label : "");
    $("kspvVid").title = VID || "";
    // the list is newest first, but the count runs oldest first, as the version menu's v1, v2... and the ← older
    // button on its left do. The version on screen stays in the list when the filter leaves it out, so the count then
    // names the others rather than calling it one of them.
    const k = desc ? kinds(desc) : null;
    const filterName = OPTS.filter !== "all" ? FILTERS.find((f) => f[0] === OPTS.filter)[1] : "";
    const others = filterName && k && k[OPTS.filter] === false ? list.length - 1 : -1;
    $("kspvPos").textContent = i < 0 ? ""
      : others >= 0 ? (others ? `${others} ${filterName}, not this one` : `none ${filterName}`)
      : `${list.length - i} of ${list.length}` + (filterName ? ` (${filterName})` : "");
    if (!ri) $("kspvPos").textContent += ($("kspvPos").textContent ? " · " : "") + "run history unavailable";
    $("kspvOlder").disabled = !step(list, VID, -1);
    $("kspvNewer").disabled = !step(list, VID, 1);
    // A step to the end of the list disables the button under the focus, and the next Enter on the other one would step
    // straight back.
    const at = document.activeElement;
    if (at && at.disabled && (at.id === "kspvOlder" || at.id === "kspvNewer"))
      KFocus.rest(document.getElementById("ksPreview"));
    $("kspvKinds").innerHTML = k ? [k.run === null ? "" : k.run ? "ran" : "built only",
      k.agent ? "agent" : "", k.star ? "★" : ""]
      .filter(Boolean).map((s) => `<span class="kspv-chip">${esc(s)}</span>`).join(" ") : "";
    const body = $("kspvBody"), sides = $("kspvSides");
    const say = (html) => altView(`<div class="kspv-msg">${html}</div>`);
    ASKED = `${file}\n${OPTS.part}\n${OPTS.against}`;
    // A snapshot read can take a second or more (a working build's is about 500 KB). A frame that answers another
    // question (another part, another side to diff against, a preview just opened) would stand under the new
    // choice meanwhile, so a wait replaces it. A step to another version keeps its frame until the next one lands
    //.
    let waitAt = null;
    const read = (d, who) => {
      const rel = d && d.resources && d.resources.artifact;
      if (rel && !READ.has(d.id) && (FRAME !== ASKED || waitAt !== null)) {
        if (waitAt === null) waitAt = performance.now();
        SIDES = null; sides.textContent = "";
        say(KElapsed.wait(`Reading the saved snapshot of ${esc(who)}…`, waitAt));
        FRAME = null;
      }
      return artifact(d);
    };
    if (!desc) { SIDES = null; sides.textContent = ""; say(`Version ${esc(VID)} is not in this server's catalog.`); return; }
    // left = the older side, right = the newer
    let left = null, right = null, lName = "", rName = "";
    const part = OPTS.part;
    const partWord = part === "source" ? "source" : "SASS";
    const art = await read(desc, nameOf(VID));
    if (tok !== TOK) return;
    if (!art) {
      SIDES = null; sides.textContent = "";
      say(desc.resources && desc.resources.artifact
        ? `The saved snapshot of ${esc(nameOf(VID))} cannot be read.`
        : `There is no saved snapshot of ${esc(nameOf(VID))} to show.`);
      return;
    }
    // One function for both SASS sides (pickFunc).
    const fn = part === "sass" ? pickFunc(HOST && HOST.screenFunc ? HOST.screenFunc() : null,
                                          Object.keys(art.functions || {})) : null;
    const mine = sideOf(art, part, fn);
    let lSide, rSide;
    if (OPTS.against === "previous") {
      const prevId = step(list, VID, -1);
      const prev = prevId ? all.find((v) => v.id === prevId) : null;
      const pa = prev ? await read(prev, nameOf(prev.id)) : null;
      if (tok !== TOK) return;
      lSide = sideOf(pa, part, fn);
      lName = prev ? nameOf(prev.id) : "nothing before it";
      rSide = mine; rName = nameOf(VID);
      if (!prev) { SIDES = null; sides.textContent = ""; say(`This is the oldest version in the list, so there is nothing before it to diff against. ` +
        `Pick <b>against: the working build</b>, or show more versions.`); return; }
    } else {
      lSide = mine; lName = nameOf(VID);
      rName = "the working build";
      const cur = HOST && HOST.current ? HOST.current(part) : null;
      if (cur) rSide = sideOf(cur, part, fn);
      else {
        // In look mode, and for the SASS of an active patch, the working build's text is its own version's snapshot.
        const wv = HOST && HOST.workingVid ? HOST.workingVid() : null;
        const wd = wv ? versions().find((v) => v && v.id === wv) : null;
        const wa = wd ? await read(wd, "the working build") : null;
        if (tok !== TOK) return;
        rSide = wa ? sideOf(wa, part, fn) : { text: null, why: "working" };
      }
    }
    left = lSide.text; right = rSide.text;
    const what = part === "sass" && fn ? `SASS of ${fn}` : partWord;
    SIDES = [`${what} of ${lName}`, `${what} of ${rName}`];
    sidesText();
    // each note starts with its own words, since a side's name may be 'the working build'
    const why = (s, who) => (s.why === "working" ? `The saved snapshot of ${who} cannot be read.`
      : s.why === "nofn" ? `There is no function ${fn || "of that name"} in ${who}.`
      : s.why === "source" ? `There is no source text saved with ${who}.`
      : `There are no SASS rows of ${fn || "the function on screen"} saved with ${who}.`);
    if (left == null && right == null) { say(esc(why(lSide, lName)) + "<br>" + esc(why(rSide, rName))); return; }
    if (left == null || right == null) {
      // the side that has it, alone; the note names the other side's version and why it is empty
      alone(left == null ? right : left, left == null ? why(lSide, lName) : why(rSide, rName));
      return;
    }
    show(left, right, part, tok);
  }

  // ---- the diff
  function monacoReady() {
    if (window.monaco && window.monaco.editor) return Promise.resolve(window.monaco);
    if (!window.require) return Promise.resolve(null);
    return new Promise((res) => {
      try { window.require(["vs/editor/editor.main"], () => res(window.monaco || null), () => res(null)); }
      catch (e) { res(null); }
    });
  }
  function viewOpts() {
    return {
      renderSideBySide: OPTS.layout === "side",
      ignoreTrimWhitespace: OPTS.ws,
      hideUnchangedRegions: { enabled: OPTS.scope === "changes", contextLineCount: OPTS.context,
                              minimumLineCount: 3, revealLineCount: 20 },
    };
  }
  // Side by side names the columns; the unified diff marks the old side's lines − and the new side's +.
  let SIDES = null;
  function sidesText() {
    const el = document.getElementById("kspvSides");
    if (!el || !SIDES) return;
    el.textContent = OPTS.layout === "side" ? `left: ${SIDES[0]}   ·   right: ${SIDES[1]}`
      : `− ${SIDES[0]}   ·   + ${SIDES[1]}`;
  }
  function applyView() {
    const el = box();
    sidesText();
    el.querySelector("#kspvCtxL").hidden = OPTS.scope !== "changes";
    if (DIFF) { DIFF.updateOptions(viewOpts()); if (!WAIT) fit(); }
    else if (!el.hidden) paint();     // the plain fallback repaints
  }
  // Until Monaco's diff for the pair and options on screen lands, the editor would draw the whole text unfolded
  // (or the last answer), so the frame waits for that answer, which alone decides between the diff and the note. A
  // worker that never answers falls back after WAIT_MS to the text.
  let WAIT = null;
  const WAIT_MS = 1500;
  function await_() {
    clearTimeout(WAIT);
    WAIT = setTimeout(() => { WAIT = null; fit(); }, WAIT_MS);
  }
  // "changes only" with no change says so in one line instead of folding nothing away from the whole file
  function fit() {
    if (!DIFF || MODELS.length !== 2 || WAIT) return;
    const ch = DIFF.getLineChanges();
    const same = ch ? !ch.length : MODELS[0].getValue() === MODELS[1].getValue();
    const note = same && OPTS.scope === "changes";
    const { mon, alt } = views();
    box().querySelector("#kspvCount").hidden = note;
    const html = !note ? ""
      : OPTS.ws && MODELS[0].getValue() !== MODELS[1].getValue()
        ? `<div class="kspv-msg" id="kspvSame">The two sides differ only in whitespace, which <b>ignore whitespace</b> ` +
          `hides. Untick it to see those changes, or pick <b>whole file</b> to read the text.</div>`
        : `<div class="kspv-msg" id="kspvSame">Both sides are the same, so there are no changes to show. ` +
          `Pick <b>whole file</b> to read the text.</div>`;
    if (alt.innerHTML !== html) alt.innerHTML = html;     // the same note stays put, never drawn twice
    if (mon.hidden === note) return;
    mon.hidden = note;
    if (!note) { try { DIFF.layout(); } catch (e) { /* none */ } }
  }
  async function show(left, right, part, tok) {
    const MO = await monacoReady();
    if (tok !== TOK) return;
    if (!MO) { plain(left, right); return; }
    FRAME = ASKED;
    const lang = (id) => (MO.languages.getLanguages().some((l) => l.id === id) ? id : "plaintext");
    const L = lang(part === "source" ? "cuda" : "kernelscope-sass");
    const a = MO.editor.createModel(left, L), b = MO.editor.createModel(right, L);
    const { mon, alt } = views();
    const drawn = !mon.hidden;
    mon.hidden = false;
    if (!DIFF) {
      const K = window.KSettings && KSettings.monaco;
      DIFF = MO.editor.createDiffEditor(mon, Object.assign({
        theme: K ? K.themeName() : undefined,
        fontSize: K ? K.fontSize(0, "orig") : undefined,
        fontFamily: K ? K.fontFamily() : undefined,
        automaticLayout: true, readOnly: true, originalEditable: false,
        enableSplitViewResizing: true, minimap: { enabled: false },
        scrollBeyondLastLine: false, stickyScroll: { enabled: false },
        renderGutterMenu: false, renderOverviewRuler: true,
        padding: { top: 4 },
      }, viewOpts()));
      try { if (K) K.register(DIFF, { role: "source", pane: "orig" }); } catch (e) { /* none */ }
      DIFF.onDidUpdateDiff(() => count());
    }
    const old = MODELS;
    // The last pair's frame stays until Monaco's diff of this pair lands and fit() draws it: its note or message as it
    // is, and its diff as a still copy, since the editor would draw this pair's text unfolded meanwhile.
    if (drawn) {
      const still = mon.cloneNode(true);
      still.className = "kspv-still";
      still.inert = true;
      alt.replaceChildren(still);
    }
    await_();
    DIFF.setModel({ original: a, modified: b });
    MODELS = [a, b];
    retire(old);
    mon.hidden = true;        // fit() shows it, and lays it out, unless both sides are the same
  }
  function count() {
    const el = document.getElementById("ksPreview");
    if (!el || !DIFF) return;
    if (WAIT && !DIFF.getLineChanges()) return;     // a model swap, not this pair's answer
    clearTimeout(WAIT);
    WAIT = null;
    const ch = DIFF.getLineChanges() || [];
    el.querySelector("#kspvCount").textContent = ch.length
      ? ch.length + (ch.length === 1 ? " change" : " changes") : "identical";
    steps(!!ch.length);
    fit();
  }
  function jump(dir) {
    if (DIFF && DIFF.goToDiff) DIFF.goToDiff(dir < 0 ? "previous" : "next");
  }
  // one side only: its text, plain, under a note naming the empty side
  function alone(text, note) {
    const lines = String(text).split("\n");
    const MAX = 2000;
    const out = lines.slice(0, MAX).map((l) => `<div class="kspv-l">${esc(l)}</div>`);
    if (lines.length > MAX) out.push( `<div class="kspv-l">${/* not a wait: truncated text or a range. */ "…"}and ${lines.length - MAX} more lines not shown</div>`);
    altView(`<div class="kspv-msg" id="kspvAloneNote">${esc(note)}</div>` +
      `<div class="kspv-plain">${out.join("")}</div>`);
  }
  // no Monaco (a page without the loader): the plain line diff
  function plain(left, right) {
    const d = window.Breadcrumb && Breadcrumb.diffLines ? Breadcrumb.diffLines(left, right)
      : { rows: [].concat(left.split("\n").map((l) => ["-", l]), right.split("\n").map((l) => ["+", l])) };
    const MAX = 2000;
    const out = d.rows.slice(0, MAX).map(([op, l]) =>
      `<div class="kspv-l${op === "+" ? " kspv-add" : op === "-" ? " kspv-del" : ""}">${esc(op + " " + l)}</div>`);
    if (d.rows.length > MAX) out.push( `<div class="kspv-l">${/* not a wait: truncated text or a range. */ "…"}and ${d.rows.length - MAX} more lines not shown</div>`);
    altView(`<div class="kspv-plain">${out.join("")}</div>`);
    box().querySelector("#kspvCount").textContent = d.rows.some((r) => r[0] !== " ") ? "" : "identical";
  }

  // another kernel on screen: its versions are another list
  document.addEventListener("kscope:subject", (e) => {
    const d = e && e.detail;
    const el = document.getElementById("ksPreview");
    if (el && !el.hidden && d && d.file && d.file !== OPEN_FILE) close();
  });

  window.KVPreview = Object.assign({ init, open, close,
    // the two texts on screen (left, right), for the tests
    texts: () => (MODELS.length === 2 ? MODELS.map((m) => m.getValue()) : null),
    isOpen: () => { const el = document.getElementById("ksPreview"); return !!el && !el.hidden; },
    current: () => VID, options: () => Object.assign({}, OPTS) }, API);
})();
