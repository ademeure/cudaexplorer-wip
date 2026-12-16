"use strict";
// The kernel search: one panel over every project, tutorial, scratch kernel and function, opened from the crumb's
// first segment (#ksPickBtn, which breadcrumb.js draws as the magnifier and the project's name). Its rows come from
// app.js crumbChoices "tree", which the command palette reads too. By default the list is grouped: one row per project
// (under category headings once any project has one), Tutorials, scratch and a collapsed Archive, each folded until its
// chevron (or → on the row) unfolds it, and a typed name unfolds every group that matches. The "newest first" toggle
// (KSettings "picker.newest") lists every target and scratch kernel in one list instead, newest change first, with its
// group's name beside it. The "file contents" toggle ("picker.contents") turns on textsearch.js's Contents section.
// Picking navigates through KSubject.navigate: a kernel row opens that kernel, a project's row that project. A query
// matching a row's fns shows them as indented child rows. Row info, ages and badges are sibling spans and group counts
// ride data-info via ::after, so a button's textContent stays exactly its label (tests pin this). The ⋯ menus only
// report picks to act(); catalog.js runs the flows (docs/CATALOG.md). The native <select id="kernel"> stays the state
// carrier and the phone picker.
// Bounds: chrome built once, at most MAX_PICK_ROWS kernel and function rows per paint, plus the kernel on screen, which
// is never cut, and it says where it cut: every group row and the Archive row are still drawn, a group or list the cap
// cut ends with its own note, and the kernel on screen drawn past the cap follows a note of the rows cut before it.
// Listeners, all installed once: six constant DOM listeners (marked 1/6 to 6/6) and one KSettings.on for each toggle. A
// paint installs none: its rows' buttons are served by listener 3. The Contents section's own click listener is
// textsearch.js's.

(function () {
  const MAX_PICK_ROWS = 400;       // rows PAINTED per open/filter, then it says so
  const OTHER_PROJECTS = "Other projects";   // the uncategorized heading

  // Substring match on the label or group label, plus function matches (fnHits). Pure.
  function filterTree(groups, query) {
    const q = String(query || "").trim().toLowerCase();
    if (!q) return groups;
    const has = (s) => String(s || "").toLowerCase().indexOf(q) >= 0;
    const out = [];
    groups.forEach((g) => {
      // A group whose own name matches stays whole, even with no rows (its header carries its ⋯ menu).
      if (has(g.label) || has(g.category)) { out.push(g); return; }
      const rows = (g.rows || []).map((r) => {
        // A tutorial row's label is its title; a chapter's name finds its targets.
        if (has(r.label) || has(r.name) || has(r.group)) return r;
        const hits = (r.fns || []).filter(
          (f) => f && (has(f.label) || has(f.sym)));
        return hits.length ? Object.assign({}, r, { fnHits: hits }) : null;
      }).filter(Boolean);
      // a cut group that shows a count counts the rows that match ("1 of 10 matches"), not its whole list: its own info
      // mixes kernels, variants, targets and lines, which no prefix keeps true, and the paint's row cap says what it
      // leaves out
      if (rows.length) out.push(Object.assign({}, g, { rows },
        g.info && rows.length < g.rows.length ? { info: `${rows.length} of ${g.rows.length} ${rows.length === 1 ? "matches" : "match"}` } : {}));
    });
    return out;
  }

  const _COLL = (typeof Intl !== "undefined")
    ? new Intl.Collator(undefined, { numeric: true, sensitivity: "base" })
    : null;
  const cmp = (a, b) => (_COLL ? _COLL.compare(a, b)
    : String(a).localeCompare(String(b)));

  // Flat paint items: cat headings, groups, the archive toggle. Categories sort by name with uncategorized last; no
  // headings while no project has a category. The archive opens for a search, on request, or when it holds the current
  // row, so the kernel on screen is never behind a folded Archive. A search and the current row hold it open (`fixed`),
  // and then a press on it does nothing. Pure.
  function sectionize(groups, opts) {
    const o = opts || {};
    const live = [], arch = [];
    (groups || []).forEach((g) => (g.archived ? arch : live).push(g));
    const projs = live.filter((g) => g.kind === "project");
    const tuts = live.filter((g) => g.kind === "tutorial");
    const rest = live.filter((g) => g.kind !== "project" &&
                                    g.kind !== "tutorial");
    const out = [];
    // Tutorials first, above every project: a new user's first pick.
    tuts.forEach((g) => out.push({ type: "group", g }));
    if (projs.some((g) => g.category)) {
      const by = new Map();
      projs.forEach((g) => {
        const c = g.category || "";
        if (!by.has(c)) by.set(c, []);
        by.get(c).push(g);
      });
      const names = [...by.keys()].filter(Boolean).sort(cmp);
      if (by.has("")) names.push("");
      names.forEach((c) => {
        out.push({ type: "cat", label: c || OTHER_PROJECTS,
                   n: by.get(c).length });
        by.get(c).forEach((g) => out.push({ type: "group", g }));
      });
    } else projs.forEach((g) => out.push({ type: "group", g }));
    rest.forEach((g) => out.push({ type: "group", g }));
    if (arch.length) {
      const n = arch.reduce((s, g) =>
        s + (g.kind === "project" ? 1 : (g.rows || []).length), 0);
      const fixed = !!(String(o.query || "").trim() ||
                       arch.some((g) => (g.rows || []).some((r) => r.current)));
      const open = !!o.archiveOpen || fixed;
      out.push({ type: "archive", n, open, fixed });
      if (open) arch.forEach((g) => out.push({ type: "group", g,
                                               archived: true }));
    }
    return out;
  }

  // The "newest first" list (KSettings "picker.newest"): every row of the groups in one list, the newest last change
  // (modified_ns) on top, each row carrying its group's label as `where`. A variant row (child) stays under the row
  // above it, and the two or more go by the newest change among them, while each row still shows its own
  // age. A base and variants with no date go after every dated row, in name order; a tutorial's label starts with its
  // place ("Tutorial 2 of 3 - Warps"), so tutorials with no date keep their reading order. The list is sorted before
  // the query narrows it, and the query keeps a row as filterTree keeps it in its group (the group's own name or
  // category, the row's names, or a function), so a variant whose base the query drops keeps its base's place.
  // Archived groups' rows make a second list, sorted the same way. Both come back as groups of kind "flat", the second
  // marked archived, so sectionize puts it behind the Archive row and it never mixes into the dated list. Pure.
  function newestFirst(groups, query) {
    const when = (unit) => Math.max(...unit.map(({ r }) =>
      Number.isFinite(r.modified_ns) && r.modified_ns > 0 ? r.modified_ns : 0));
    const newer = (a, b) => when(b) - when(a) || (when(a) ? 0 : cmp(String(a[0].r.label), String(b[0].r.label)));
    const live = [], archived = [];
    (groups || []).forEach((g) => {
      const units = g.archived ? archived : live;
      (g.rows || []).forEach((r, i) => {
        if (r.child && i > 0) units[units.length - 1].push({ g, r });
        else units.push([{ g, r }]);
      });
    });
    const list = (units, archivedList) => {
      const one = units.sort(newer).flat().map(({ g, r }) => Object.assign({}, g, { rows: [r] }));
      const rows = filterTree(one, query).map((g) => Object.assign({}, g.rows[0], { where: g.label }));
      return rows.length ? [Object.assign({ kind: "flat", label: "", rows }, archivedList ? { archived: true } : {})] : [];
    };
    return list(live, false).concat(list(archived, true));
  }

  // A time as a short age: "5 min", "3 h", "12 d", "4 mo", "2 y". Pure; "" for no time.
  function shortAge(ns, nowMs) {
    if (!(Number.isFinite(ns) && ns > 0)) return "";
    const s = Math.max(0, ((nowMs != null ? nowMs : Date.now()) - ns / 1e6) / 1000);
    if (s < 3600) return Math.max(1, Math.floor(s / 60)) + " min";
    if (s < 86400) return Math.floor(s / 3600) + " h";
    // each unit starts at 2 of it, so an age never reads smaller as it grows ("60 d", then "2 mo")
    if (s < 61 * 86400) return Math.floor(s / 86400) + " d";
    if (s < 2 * 365.25 * 86400) return Math.max(2, Math.floor(s / (30.44 * 86400))) + " mo";
    return Math.floor(s / (365.25 * 86400)) + " y";
  }

  const API = { filterTree, sectionize, newestFirst, shortAge, MAX_PICK_ROWS, OTHER_PROJECTS };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof document === "undefined" || typeof window === "undefined")
    return;                        // node lift-and-run: the pure half only

  const btn = document.getElementById("ksPickBtn");
  if (!btn || !window.Panes) return;   // not the index chrome

  const esc = Panes.esc;
  // Colours are theme tokens; the catalog additions' look lives in catalog.css.
  Panes.injectCss("ks-pick-css",  `
/* The panel sits in the crumb right after its button, so Tab goes from the button into it. It is fixed (placed by
   Panes.placePop, which keeps it inside the window and places it again on a resize), because the crumb clips its
   children, and it sets its own font and wrapping instead of taking the crumb's. One width in every view and while
   typing: long names ellipsize and tutorial titles wrap. 70em was chosen to hold a top row that also had a
   26ch "Rebuild all" button on one line, so the row of today (the search box, the two toggles and + New kernel)
   has that much room to spare; the width is unchanged. Where the row is short of room, the search box narrows, down
   to 20ch, instead of the row taking a second line. test_search_unify_ui.py checks the row in a browser in eight
   setups, 50 % UI scales among them. With file contents on, a box narrowed far enough cuts the end of the longer
   placeholder. 70em also holds a flat row's name beside its project, age, badge and ⋯. A window narrower than that
   gets the panel across its whole width less 8 px a side, and in a window narrow enough the top row's controls wrap
   onto a second line rather than being cut. No toggle changes a control's width, so the top row is the same in
   every view. The scrollbar's gutter is always kept, so a list that grows past the panel's height moves nothing
   sideways. */
#ksPickPanel{position:fixed;z-index:60;box-sizing:border-box;width:min(70em, calc(100vw - 16px));
  max-height:70vh;overflow-y:auto;overscroll-behavior:contain;scrollbar-gutter:stable;
  font:var(--ui-font-size)/var(--line-height) var(--mono);white-space:normal;text-align:left;
  background:var(--panel);border:1px solid var(--border);
  border-radius:8px;box-shadow:0 10px 28px color-mix(in srgb, var(--c000000) 45%, transparent);
  padding:0 4px 4px;--pick-fold:1.4em}
#ksPickTop{position:sticky;top:0;z-index:2;display:flex;flex-wrap:wrap;gap:6px;
  align-items:center;padding:6px 2px 5px;background:var(--panel)}
/* As wide as its longer placeholder where the row has the room, and never sized by its text, so turning content search
   on or off moves nothing. A wrapping row breaks its lines by each item's flex basis held between its min-width and
   max-width. The box's basis is nothing, so its 20ch floor is what counts there, and on its line it then grows back
   towards its full width. So a row short of room narrows the box first, and + New kernel takes a line of its own
   only where even a 20ch box leaves it none. A box narrowed far enough cuts the end
   of the longer placeholder, and the pressed "file contents" toggle still shows that content search is on. */
#ksPickSearch{flex:1 1 0;min-width:20ch;max-width:calc(37ch + 20px);box-sizing:border-box;
  font-size:var(--control-font-size);color:var(--fg);
  background:var(--bg);border:1px solid var(--border);
  border-radius:6px;padding:3px 8px;height:26px}
#ksPickSearch:focus{outline:none;border-color:var(--accent);
  box-shadow:0 0 0 2px color-mix(in srgb, var(--accent) 22%, transparent)}
/* The two toggles ("newest first", "file contents") are quiet and take the accent colour while pressed. Their border is
   always 1 px wide, so pressing one changes no size. */
.ks-pick-toggle{flex:0 0 auto;font:inherit;font-size:var(--control-font-size);color:inherit;opacity:.7;white-space:nowrap;
  background:none;border:1px solid transparent;border-radius:6px;height:26px;padding:0 6px;cursor:pointer}
.ks-pick-toggle[hidden]{display:none}
.ks-pick-toggle:hover,.ks-pick-toggle:focus-visible{opacity:1;border-color:var(--border)}
.ks-pick-toggle[aria-pressed="true"]{opacity:1;color:var(--accent);border-color:var(--accent);
  background:color-mix(in srgb, var(--accent) 12%, transparent)}
@media (forced-colors: active){.ks-pick-toggle[aria-pressed="true"]:not(:focus-visible){border-color:Highlight;
  outline:1px solid Highlight;outline-offset:-2px}}
/* the Contents section's heading (textsearch.js) */
#ksPickText .ks-pick-group{opacity:.6;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));
  text-transform:uppercase;letter-spacing:.04em;padding:4px 6px 1px}
/* A group row: its disclosure slot, its name, its count (data-info) and its ⋯. */
#ksPickRows .ks-pick-group{display:flex;align-items:baseline;gap:.35em;border-radius:4px;padding-right:2px}
#ksPickRows .ks-pick-group[data-info]::after{content:attr(data-info);flex:0 0 auto;opacity:.5;white-space:nowrap;
  font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)))}
/* The disclosure slot comes first on every group row and on the Archive row, at the list's left edge, so the marks
   share one column and the names the next. Only a row that unfolds shows its mark, a chevron in the main text colour
   (--fg) that points right while the row is folded and down while it is open. The slot keeps its width when it is
   empty (a typed query unfolds every group; a group with nothing built has nothing to unfold), so a name never
   shifts. The chevron is two borders of a small square, turned, so it is drawn alike in every font. */
.ks-pick-fold{flex:0 0 var(--pick-fold);width:var(--pick-fold);align-self:center;padding:0;margin:0;background:none;border:0;
  color:var(--fg);font:inherit;line-height:1;text-align:center;cursor:pointer}
.ks-pick-fold::before{content:"";display:inline-block;box-sizing:border-box;width:.5em;height:.5em;
  border:solid currentColor;border-width:0 .18em .18em 0;transform:translateX(-.1em) rotate(-45deg)}
.ks-pick-fold.ks-open::before{transform:translateY(-.1em) rotate(45deg)}
.ks-pick-fold:not(:disabled):hover{color:var(--accent)}
.ks-pick-fold:disabled,.ks-pick-archrow.ks-pick-held > .ks-pick-fold{visibility:hidden}
.ks-pick-rowwrap{display:flex;align-items:baseline;gap:.35em;
  border-radius:4px;padding-right:2px}
.ks-pick-rowwrap:hover,#ksPickRows .ks-pick-group:hover{background:color-mix(in srgb, var(--accent) 9%, transparent)}
/* a row under a group row starts where the group's name does */
#ksPickRows .ks-pick-rowwrap.ks-pick-in{padding-left:calc(var(--pick-fold) + .35em)}
.ks-pick-row,.ks-pick-grow{display:block;flex:1 1 auto;min-width:0;text-align:left;
  background:none;border:0;color:inherit;cursor:pointer;font:inherit;
  padding:2px 8px;border-radius:4px;overflow:hidden;text-overflow:ellipsis;
  white-space:nowrap}
.ks-pick-row:focus-visible,.ks-pick-grow:focus-visible{outline:1px solid var(--accent);outline-offset:-1px}
.ks-pick-row.ks-cur,.ks-pick-grow.ks-cur{box-shadow:inset 2px 0 0 var(--accent)}
/* a tutorial row's title is the lesson: it wraps onto a second line, never
   cut ("Tutorial 1 of 3 - The whole tool i${/* not a wait: an action label, input hint or layout measurement. */ "…"}" at 1366 px) */
.ks-pick-row.ks-pick-wrap{white-space:normal;text-overflow:clip}
/* Beside its kernel's name and size (the grouped view), a tutorial title does not grow, and the info fills the rest
   of the line, cut at its end and kept at 12ch at least. A click on the info still picks the row (the panel's click
   handler takes the row of the line). */
#ksPickRows .ks-pick-row.ks-pick-wrap:has(+ .ks-pick-info){flex:0 1 auto}
#ksPickRows .ks-pick-wrap + .ks-pick-info{flex:1 1 0;min-width:12ch;overflow:hidden;text-overflow:ellipsis;
  text-align:right}
.ks-pick-fn{padding-left:1.6em;font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))}
.ks-pick-sub{opacity:.7;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));
  padding:4px 8px 1px calc(var(--pick-fold) + .35em + 10px)}
/* the newest-first list: the row's group in a column of its own, then its age. The age's box has one fixed width,
   shortAge's longest string, "59 min" (6ch), plus its padding, because the cell is border-box (style.css). A minimum
   width let a six-character age widen the box by a fraction of a pixel, which moved that row's group column. */
.ks-pick-where{flex:0 0 16ch;width:16ch;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;opacity:.6;
  font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))}
.ks-pick-when{flex:0 0 calc(6ch + .6em);width:calc(6ch + .6em);padding-left:.6em;text-align:right;opacity:.5;font-variant-numeric:tabular-nums;
  font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));white-space:nowrap}
.ks-pick-info{flex:0 0 auto;opacity:.5;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));white-space:nowrap}
.ks-pick-badge{flex:0 0 auto;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));white-space:nowrap;
  color:var(--warn);border:1px solid color-mix(in srgb, var(--warn) 55%, transparent);
  border-radius:8px;padding:0 6px;cursor:help}
#ksPickFoot{border-top:1px solid var(--border);margin-top:3px;
  padding-top:4px;display:flex;gap:.6em;align-items:center;flex-wrap:wrap}
#ksPickFoot[hidden]{display:none}
.ks-pick-chip{font:inherit;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));color:inherit;background:none;
  border:1px solid var(--border);border-radius:8px;cursor:pointer;
  padding:0 7px;opacity:.7}
.ks-pick-chip:hover{background:color-mix(in srgb, var(--accent) 10%, transparent);opacity:1}
.ks-pick-cut{opacity:.6;padding:2px 8px;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)))}
/* a cut note starts where the names of the rows above it do: its line is indented as a row is, and the note inside
   is padded as a row's button is (chrome.css) */
#ksPickRows .ks-pick-cutline.ks-pick-in{padding-left:calc(var(--pick-fold) + .35em)}
#ksPickRows .ks-pick-cutline > .ks-pick-cut{display:block;padding:2px 9px}
/* ux-projects-picker: the Tutorials group is set apart from what follows */
.ks-pick-gtutorial{opacity:.9;color:var(--accent)}
.ks-pick-rowwrap + .ks-pick-group,.ks-pick-cutline + .ks-pick-group{margin-top:6px;border-top:1px solid var(--border);
  padding-top:6px}
/* N7a: the probe/smoke toggle demotes into this panel's footer on desktop;
   the header button stays the PHONE control (the picker is phone-hidden) */
body:not(.ks-mobile) #kernelHidden{display:none}`);

  // ---------------------------------------------------- chrome, built once
  // The button is the crumb's project segment: breadcrumb.js draws its face, and this file owns what it opens. The
  // native select is hidden on desktop, so the button carries the disclosure semantics.
  btn.setAttribute("aria-haspopup", "dialog");
  btn.setAttribute("aria-expanded", "false");
  btn.setAttribute("aria-controls", "ksPickPanel");
  const panel = document.createElement("div");
  panel.id = "ksPickPanel";
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-label", "Select projects & search kernels");
  panel.hidden = true;
  const top = document.createElement("div");
  top.id = "ksPickTop";
  const search = document.createElement("input");
  search.id = "ksPickSearch";
  search.type = "text";
  if (search.dataset) search.dataset.notSetting = "a search box";
  // A toggle of the top row shows one setting and sets it (listener 3). A page without settings shows neither: it keeps
  // the grouped list and searches names only.
  function toggle(id, text, title, setting) {
    const b = document.createElement("button");
    b.type = "button";
    b.id = id;
    b.className = "ks-pick-toggle";
    b.textContent = text;
    b.title = title;
    b.dataset.tip = "help";
    b.dataset.setting = setting;
    b.setAttribute("aria-pressed", "false");
    b.hidden = !window.KSettings;
    return b;
  }
  const newestBtn = toggle("ksPickNewest", "newest first", "One list of every kernel, newest change first",
                           "picker.newest");
  // Content search is off until this toggle turns it on (docs/KERNEL_TEXT_SEARCH.md).
  const contentsBtn = toggle("ksPickContents", "file contents",
                             "Also search the source files' text, for 3 or more characters", "picker.contents");
  // No "+ New kernel" here: the header's "+ new kernel" is the one door to a new kernel
  [search, newestBtn, contentsBtn].forEach((el) => top.appendChild(el));
  const rowsEl = document.createElement("div");
  rowsEl.id = "ksPickRows";
  // Below the name matches: the kernels whose source text holds the query (textsearch.js owns it)
  const textEl = document.createElement("div");
  textEl.id = "ksPickText";
  if (window.KTextSearch) KTextSearch.attach(textEl);
  // One element inside the panel so its delegated listeners serve it; position:fixed escapes the scroller.
  const menu = document.createElement("div");
  menu.id = "ksPickMenu";
  menu.className = "ks-pick-menu";
  menu.setAttribute("role", "menu");
  menu.hidden = true;
  const foot = document.createElement("div");
  foot.id = "ksPickFoot";
  foot.hidden = true;
  [top, rowsEl, textEl, menu, foot].forEach((el) => panel.appendChild(el));
  btn.after(panel);

  // -------------------------------------------------------------- behavior
  let CHOICES = null;              // app.js: (level, cur) => the grouped tree
  let HIDDEN = null;               // app.js: {info: () => ({n, shown}), toggle}
  let BULK = null;                 // app.js: {info: () => ({n}), run}
  let ACT = null;                  // app.js: (action, payload) => void
  let NEWK = null;                 // app.js: {can: () => bool, open: () => void}
  let CATS = null;                 // app.js: () => [category names]
  let LOADING = null;              // app.js: () => since when the whole kernel list is on its way, else null
  let ROWS = [];                   // the kernel rows behind the CURRENT paint
  let GROUPS = [];                 // the group rows behind the CURRENT paint
  let archiveOpen = false;         // the Archive row (per page session)
  let archHeld = false;            // the last paint's Archive row was held open (sectionize's `fixed`)
  const UNFOLDED = new Set();      // the groups unfolded, by groupId (per page session)
  let MENU = null;                 // {anchor, kind: "row"|"group", i}
  // A repaint asked for while a row menu or its category form was open (refreshWhenIdle): made once that menu closes,
  // so a late status never takes a menu or a half-typed category from under the person. True until a paint.
  let paintOwed = false;

  const setting = (id) => !!(window.KSettings && KSettings.get(id));
  // A visitor's preview has no serve to search contents with (preview.js), so it hides that toggle.
  const preview = () => !!(Panes.preview && Panes.preview());
  const contentsOn = () => setting("picker.contents") && !preview();

  // Each toggle's pressed state and the box's words follow the settings, whoever changed them (a toggle, the Settings
  // dialog, another tab).
  function syncToggles() {
    newestBtn.setAttribute("aria-pressed", String(setting("picker.newest")));
    contentsBtn.setAttribute("aria-pressed", String(setting("picker.contents")));
    contentsBtn.hidden = !window.KSettings || preview();
    const words = contentsOn() ? "filter by name, search file contents" : "filter by name";
    search.placeholder = words;
    search.setAttribute("aria-label", words);
  }

  function paintFoot() {
    const h = HIDDEN && HIDDEN.info ? HIDDEN.info() : null;
    const b = BULK && BULK.info ? BULK.info() : null;
    const parts = [];
    if (h && h.n > 0) {
      parts.push(`<button type="button" class="ks-pick-chip" ` +
        `id="ksPickHiddenChip" title="${esc(h.title || "")}">` +
        (h.shown ? `hide ${h.n} probe/smoke` : `show hidden (${h.n})`) +
        `</button>`);
    }
    if (b && b.n > 0) {
      parts.push(`<button type="button" class="ks-pick-chip" ` +
        `id="ksPickBulkDel" title="${esc(b.title || "")}" data-tip="help">` +
         `delete all ${b.n} probe/smoke${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button>`);
    }
    foot.innerHTML = parts.join("");
    foot.hidden = !parts.length;
  }

  function moreBtn(kind, i, label, inGroup) {
    // The group's textContent must stay exactly its label.
    return `<button type="button" class="ks-pick-more${inGroup
      ? " ks-pick-gmore" : ""}" data-${kind}="${i}" aria-haspopup="menu" ` +
      `aria-expanded="false" aria-label="${esc("actions for " + label)}">` +
      (inGroup ? "" : "⋯") + `</button>`;
  }

  // A paint replaces the rows and a menu action removes its item: remember what had focus by identity and find it
  // again. A control the paint hid counts as gone, because the browser drops its focus to <body>, so focus goes to
  // the nearest shown control before it, else it rests on the list. Focus moved out of the panel meanwhile is left
  // alone.
  const rowId = (r) => r ? JSON.stringify([r.coords || null, r.label]) : "";
  // A project's pid names it whether it is archived or not, so its fold and the focus on its ⋯ outlast Archive project
  // and Restore project. The archived scratch group has the live one's kind and label, so archived tells those apart.
  const groupId = (g) => g ? JSON.stringify([g.kind, g.pid || g.label, !g.pid && !!g.archived]) : "";
  // An archived group that holds the kernel on screen is unfolded, as the Archive row opened for it, so that kernel is
  // never behind a fold there, and nothing folds it.
  const heldOpen = (g) => !!g.archived && (g.rows || []).some((r) => r.current);
  // A project's row and the live scratch row open what they name; every other group row (Tutorials, an archived
  // scratch group) unfolds on a press, so only those say aria-expanded.
  const rowOpens = (g) => g.kind === "project" || (g.kind === "scratch" && !g.archived);

  function focusKey() {
    const a = document.activeElement;
    if (!a || a === search || !panel.contains(a)) return null;
    if (MENU && menu.contains(a)) {          // a menu item: its anchor's row
      const m = MENU;
      return m.kind === "group" ? { el: "gmore", id: groupId(GROUPS[m.i]) }
        : { el: "row", id: rowId(ROWS[m.i]) };
    }
    if (a.classList.contains("ks-pick-row"))
      return { el: "row", id: rowId(ROWS[+a.dataset.i]) };
    // a group's ▸ hands the focus to its row, which the keyboard goes on from
    if (a.classList.contains("ks-pick-grow") || a.classList.contains("ks-pick-fold"))
      return { el: "grow", id: groupId(GROUPS[+a.dataset.g]) };
    if (a.classList.contains("ks-pick-more"))
      return a.dataset.g != null
        ? { el: "gmore", id: groupId(GROUPS[+a.dataset.g]) }
        : { el: "more", id: rowId(ROWS[+a.dataset.i]) };
    if (a.id) return { el: "id", id: a.id };
    return { el: "other" };
  }

  // Laid out and visible: a disabled ▸ keeps its box but not its visibility. (No checkVisibility option, which
  // browsers before 2024 ignore.)
  const shown = (el) => el.isConnected && el.getClientRects().length > 0
    && getComputedStyle(el).visibility === "visible";
  // The nearest shown control before el that the keyboard can go on from: never a toggle, which a stray Space would
  // flip, nor a ▸, which Tab skips. So a hidden + New kernel hands the focus to the search box.
  function shownBefore(el) {
    const all = [...panel.querySelectorAll("button, input")];
    for (let i = all.indexOf(el) - 1; i >= 0; i--) {
      const c = all[i];
      if (shown(c) && !c.disabled && !c.matches(".ks-pick-toggle, .ks-pick-fold")) return c;
    }
    return null;
  }

  // The control a focusKey names among the rows painted now, or null.
  function controlOf(k) {
    if (k.el === "row" || k.el === "more") {
      const i = ROWS.findIndex((r) => rowId(r) === k.id);
      return i < 0 ? null : rowsEl.querySelector(k.el === "row"
        ? `.ks-pick-row[data-i="${i}"]` : `.ks-pick-more[data-i="${i}"]`);
    }
    if (k.el === "gmore" || k.el === "grow") {
      const gi = GROUPS.findIndex((g) => groupId(g) === k.id);
      return gi < 0 ? null : rowsEl.querySelector(k.el === "grow"
        ? `.ks-pick-grow[data-g="${gi}"]` : `.ks-pick-more[data-g="${gi}"]`);
    }
    return k.el === "id" ? document.getElementById(k.id) : null;
  }

  function restoreFocus(k) {
    if (!k || panel.hidden) return;
    const a = document.activeElement;
    if (a && a !== document.body && shown(a)) return;   // not lost
    let el = controlOf(k);
    if (el && !shown(el)) el = shownBefore(el);
    // An action that took its row away (Archive, Delete) rests on the list: the search box is a text field whose
    // Enter opens the first kernel, and the arrows go on from the list as from the search box.
    if (el && panel.contains(el)) el.focus();
    else KFocus.rest(rowsEl);
  }

  function paintRows() {
    const keep = focusKey();
    paintOwed = false;
    closeMenu();
    // The page opened before the whole list (app_nav.js bootSubjects): the panel says the list is on its way and offers
    // no row and no footer action until it lands (app_nav.js wholeListLanded paints the panel again), since the rows
    // held so far cannot say which other kernels are archived or a project's.
    const loadingSince = LOADING ? LOADING() : null;
    if (loadingSince != null) {
      ROWS = [];
      GROUPS = [];
      rowsEl.innerHTML = `<div class="ks-pick-cut" id="ksPickLoading">${KElapsed.wait("loading the kernel list…", loadingSince)}</div>`;
      foot.innerHTML = "";
      foot.hidden = true;
      restoreFocus(keep);
      return;
    }
    const cur = window.KSubject ? KSubject.current() : {};
    const all = (CHOICES && CHOICES("tree", cur)) || [];
    const query = search.value, typed = !!query.trim();
    const flat = setting("picker.newest");
    const items = sectionize(flat ? newestFirst(all, query) : filterTree(all, query), { archiveOpen, query });
    const nowMs = Date.now();
    ROWS = [];
    GROUPS = [];
    const parts = [];
    // The groups that hold the kernel on screen, read before a query narrows their rows, so a group keeps its accent
    // bar while the query hides the current row.
    const holdsCur = new Set(all.filter((g) => (g.rows || []).some((r) => r.current)).map(groupId));
    // The cap's note goes where it cut: at the end of the group or list whose rows it left out, so a group row or the
    // Archive row after it is still drawn, and the note never reads as rows of the next group.
    let cut = 0;                     // rows the cap left out since the last note
    // `indent` sets the note's line in as far as the rows it follows; the line has the rows' font, so the indent is
    // theirs, and only the note inside it is small
    const cutNote = (indent) => {
      if (cut) parts.push(`<div class="ks-pick-cutline${indent}"><span class="ks-pick-cut">` +
        `${/* not a wait: truncated text or a range. */ "…"}and ${cut} more — refine the search</span></div>`);
      cut = 0;
    };
    archHeld = false;
    // A kernel row: its name, then its info (grouped) or its group's name and its age (newest first), its badge slot
    // and its ⋯. `indent` is the class that sets it under its group row, if it has one.
    const push = (r, indent, fn) => {
      // The kernel on screen is drawn past the cap, so an Archive or a group that opened for it shows it. A note of the
      // rows cut before it comes first, so it never reads as the last drawn row's neighbour or variant.
      if (ROWS.length >= MAX_PICK_ROWS) {
        if (!r.current) { cut++; return; }
        cutNote(indent);
      }
      const i = ROWS.push(r) - 1;
      parts.push(`<div class="ks-pick-rowwrap${r.archived ? " ks-pick-arch" : ""}${indent}">` +
        `<button type="button" class="ks-pick-row${fn ? " ks-pick-fn" : ""}` +
        `${r.current ? " ks-cur" : ""}${r.tutorial ? " ks-pick-wrap" : ""}" data-i="${i}" ` +
        `title="${esc((r.title || r.label) + datesTip(r))}">${esc(r.label)}</button>` +
        (fn ? "" : flat ? whereAndAge(r, nowMs)
          : r.info ? `<span class="ks-pick-info">${esc(r.info)}</span>` : "") +
        '<span class="ks-pick-badge-slot">' +
        (r.badge && r.badge.text ? `<span class="ks-pick-badge` +
          `${r.badge.kind ? " ks-pick-" + esc(r.badge.kind) : ""}" ` +
          `title="${esc(r.badge.title || r.badge.text)}">` +
          `${esc(r.badge.text)}</span>` : '') + '</span>' +
        // in the newest-first list a row with no actions keeps the ⋯'s room
        (r.acts && r.acts.length && ACT ? moreBtn("i", i, r.label)
          : flat && !fn ? '<span class="ks-pick-nomore" aria-hidden="true"></span>' : "") +
        `</div>`);
    };
    // A row and the function rows a query found in it.
    const pushWithFns = (r, indent) => {
      push(r, indent);
      (r.fnHits || []).forEach((f) => push({
        label: "↳ " + f.label,
        title: f.sym,
        coords: Object.assign({}, r.coords, { kernel: f.sym }),
      }, indent, true));
    };
    items.forEach((it) => {
      if (it.type === "cat") {
        parts.push(`<div class="ks-pick-cat" data-n="${it.n}">` +
          `${esc(it.label)}</div>`);
        return;
      }
      if (it.type === "archive") {
        // The whole row toggles (listener 3); its ▸ is drawn, not a control of its own, and is hidden while the row is
        // held open.
        archHeld = !!it.fixed;
        parts.push(`<div class="ks-pick-archrow${archHeld ? " ks-pick-held" : ""}">` +
          `<span class="ks-pick-fold${it.open ? " ks-open" : ""}" ` +
          `aria-hidden="true"></span><button type="button" class="ks-pick-archtoggle" id="ksPickArch" ` +
          `aria-expanded="${it.open}">Archive <span class="ks-pick-archn">${it.n}</span></button></div>`);
        return;
      }
      const g = it.g;
      const archived = (r) => (it.archived ? Object.assign({ archived: true }, r) : r);
      // The newest-first list has no group rows: its rows go straight in, under the Archive row when archived.
      if (g.kind === "flat") {
        const indent = it.archived ? " ks-pick-in" : "";
        g.rows.forEach((r) => pushWithFns(archived(r), indent));
        cutNote(indent);
        return;
      }
      const gi = GROUPS.push(g) - 1;
      const id = groupId(g);
      const rows = g.rows || [];
      const held = heldOpen(g);
      const open = typed || held || UNFOLDED.has(id);
      // The group that holds the kernel on screen carries the accent bar, folded, unfolded or narrowed by a query. That
      // is its project, or the group whose rows hold it: an unclaimed variant of a project's target rides in that
      // project's rows.
      const current = holdsCur.has(id) || (g.kind === "project" && cur.project === g.pid);
      // Counts ride data-info, so the group's text stays its name.
      parts.push(`<div class="ks-pick-group${g.kind === "project"
          ? " ks-pick-gproj" : g.kind === "tutorial"
          ? " ks-pick-gtutorial" : " ks-pick-gscratch"}${it.archived
          ? " ks-pick-arch" : ""}"` +
        (g.info ? ` data-info="${esc(g.info)}"` : "") + `>` +
        `<button type="button" class="ks-pick-fold${open ? " ks-open" : ""}" data-g="${gi}" tabindex="-1" ` +
        `aria-expanded="${open}" aria-label="${esc(g.label + " rows")}"${typed || held || !rows.length ? " disabled" : ""}>` +
        `</button>` +
        // a row whose press unfolds it says whether it is folded, as its ▸ does
        `<button type="button" class="ks-pick-grow${current ? " ks-cur" : ""}" data-g="${gi}"` +
        (rows.length && !rowOpens(g) ? ` aria-expanded="${open}"` : "") +
        (g.title ? ` title="${esc(g.title + datesTip(g))}"` + (g.help ? ' data-tip="help"' : "") : "") +
        `>${esc(g.label)}</button>` +
        (g.acts && g.acts.length && ACT ? moreBtn("g", gi, g.label, true)
          : "") + `</div>`);
      if (!open) return;
      // A project's targets that carry a group (a lesson's chapter) are listed under its name.
      const indent = " ks-pick-in";
      let sub = "";
      rows.forEach((r) => {
        const late = !!r.current && ROWS.length >= MAX_PICK_ROWS;
        if (late) cutNote(indent);     // the rows cut before the kernel on screen, above its chapter's heading
        // a chapter's heading shows over every row drawn, the kernel on screen past the cap included
        if (r.group && r.group !== sub && (ROWS.length < MAX_PICK_ROWS || late)) {
          sub = r.group;
          parts.push(`<div class="ks-pick-sub">${esc(sub)}</div>`);
        }
        pushWithFns(archived(r), indent);
      });
      cutNote(indent);
    });
    if (!items.length)
      // with no query typed the list is empty, not unmatched (a fresh install); name the header's + new kernel only
      // where this serve can make one
      parts.push(`<div class="ks-pick-cut">${typed ? "Nothing matches."
        : NEWK && NEWK.can && NEWK.can() ? "No kernels yet. + new kernel in the top bar starts one."
        : "No kernels yet."}</div>`);
    rowsEl.innerHTML = parts.join("");
    paintFoot();
    if (window.KTextSearch) KTextSearch.update(search.value, all);
    restoreFocus(keep);
  }
  const exact = (ns) => (Number.isFinite(ns) && ns > 0 && typeof fmtWhenFull === "function"
    ? fmtWhenFull(new Date(ns / 1e6)) : "");
  // Both dates on hover, in every view: the row's title, under what it already says.
  function datesTip(o) {
    const lines = [["modified", o.modified_ns], ["created", o.created_ns]]
      .filter(([, ns]) => exact(ns)).map(([w, ns]) => `${w} ${exact(ns)} (${shortAge(ns)} ago)`);
    return lines.length ? "\n" + lines.join("\n") : "";
  }
  // The newest-first list's two columns: the row's group (a project's name, "default project" or "Tutorials"), the age of
  // its last change, empty for a row with no date.
  function whereAndAge(r, nowMs) {
    const age = shortAge(r.modified_ns, nowMs);
    return `<span class="ks-pick-where" title="${esc(r.where || "")}">${esc(r.where || "")}</span>` +
      `<span class="ks-pick-when"${age ? ` title="${esc("modified " + exact(r.modified_ns))}"` : ""}>${esc(age)}</span>`;
  }

  // ---- folding ----------------------------------------------------------------
  // Unfold or fold a group row in place (its ▸, → and ←), with the focus on its row. A typed query unfolds every group
  // that matches, so nothing folds while one is typed.
  function setFold(gi, open) {
    const g = GROUPS[gi];
    if (!g || search.value.trim() || heldOpen(g) || !(g.rows || []).length) return;
    const id = groupId(g);
    if (open === UNFOLDED.has(id)) return;
    if (open) UNFOLDED.add(id); else UNFOLDED.delete(id);
    paintRows();
    const at = GROUPS.findIndex((x) => groupId(x) === id);
    const row = rowsEl.querySelector(`.ks-pick-grow[data-g="${at}"]`);
    if (row) row.focus();
  }

  // A press on the Archive row while it is held open does nothing, so it never changes what a later paint shows.
  function setArchive(open) {
    if (archHeld) return;
    archiveOpen = open;
    paintRows();
    const t = document.getElementById("ksPickArch");
    if (t) t.focus();
  }

  // → unfolds a folded group row and ← folds it; ← on a row inside a group goes to that group's row (an archived
  // group's own row is inside the Archive).
  function sideKey(el, right) {
    if (el.id === "ksPickArch") {
      if (right !== (el.getAttribute("aria-expanded") === "true")) setArchive(right);
      return;
    }
    if (el.classList.contains("ks-pick-grow")) {
      const gi = +el.dataset.g, g = GROUPS[gi];
      if (!g) return;
      const fixed = !!search.value.trim() || heldOpen(g), open = fixed || UNFOLDED.has(groupId(g));
      if (!fixed && right !== open) setFold(gi, right);
      else if (!right && g.archived) document.getElementById("ksPickArch")?.focus();
      return;
    }
    if (right) return;
    let up = el.closest(".ks-pick-rowwrap")?.previousElementSibling;
    while (up && !up.matches(".ks-pick-group, .ks-pick-archrow")) up = up.previousElementSibling;
    if (up) up.querySelector(".ks-pick-grow, #ksPickArch").focus();
  }

  // ---- the row ⋯ menu -------------------------------------------------------
  const MENU_LABELS = {
    "share": /* not a wait: an action label, input hint or layout measurement. */ "Share public link…", "archive": "Archive", "unarchive": "Restore from archive",
    "restore-original": "Restore original",
    "delete": /* not a wait: an action label, input hint or layout measurement. */ "Delete kernel…", "category": /* not a wait: an action label, input hint or layout measurement. */ "Category…",
    "project-archive": "Archive project",
    "project-unarchive": "Restore project",
    "project-delete": /* not a wait: an action label, input hint or layout measurement. */ "Delete project…",
  };
  const DANGER = new Set(["delete", "project-delete"]);

  function menuTarget() {
    if (!MENU) return null;
    return MENU.kind === "row" ? ROWS[MENU.i] : GROUPS[MENU.i];
  }

  function openMenu(anchor) {
    // a repaint owed while the menu open now stood comes first, and this ⋯ is found again on its rows
    if (paintOwed) {
      const k = anchor.dataset.g != null ? { el: "gmore", id: groupId(GROUPS[+anchor.dataset.g]) }
        : { el: "more", id: rowId(ROWS[+anchor.dataset.i]) };
      paintRows();
      anchor = controlOf(k);
      if (!anchor) return;
    }
    const kind = anchor.dataset.g != null ? "group" : "row";
    const i = +(kind === "group" ? anchor.dataset.g : anchor.dataset.i);
    const t = kind === "group" ? GROUPS[i] : ROWS[i];
    if (!t || !t.acts || !t.acts.length) return;
    closeMenu();
    MENU = { anchor, kind, i };
    menu.innerHTML = t.acts.map((a) =>
      `<button type="button" role="menuitem" class="ks-pick-mi${DANGER.has(a)
        ? " ks-pick-danger" : ""}" data-act="${esc(a)}">` +
      `${esc(MENU_LABELS[a] || a)}</button>`).join("");
    menu.hidden = false;
    anchor.setAttribute("aria-expanded", "true");
    Panes.placePop(anchor, menu, { align: "end", gap: 2 });
    const first = menu.querySelector("button");
    if (first) first.focus();
  }

  function paintCategoryForm() {
    const t = menuTarget();
    if (!t) return;
    const names = (CATS ? CATS() : []) || [];
    menu.innerHTML = `<div class="ks-pick-catform">` +
      `<label class="ks-pick-catlbl" for="ksPickCatIn">Category of ` +
      `${esc(t.label)}</label>` +
      `<input id="ksPickCatIn" class="ks-pick-catin" list="ksPickCats" data-not-setting="a name typed for an action" ` +
      `maxlength="64" autocomplete="off" spellcheck="false" ` +
      `placeholder="e.g. llm.c, DeepSeek-V4, Experiments" ` +
      `value="${esc(t.category || "")}">` +
      `<datalist id="ksPickCats">${names.map((n) =>
        `<option value="${esc(n)}"></option>`).join("")}</datalist>` +
      `<div class="ks-pick-catbtns">` +
      (t.category ? `<button type="button" class="ks-pick-mi" ` +
        `data-act="category-clear">No category</button>` : "") +
      `<button type="button" class="ks-pick-mi ks-pick-primary" ` +
      `data-act="category-save">Save</button></div></div>`;
    Panes.placePop(MENU.anchor, menu, { align: "end", gap: 2 });
    const inp = menu.querySelector("#ksPickCatIn");
    inp.focus();
    inp.select();
  }

  function closeMenu(restoreFocus) {
    if (menu.hidden) return;
    const a = MENU && MENU.anchor;
    menu.hidden = true;
    menu.innerHTML = "";
    MENU = null;
    if (a) {
      a.setAttribute("aria-expanded", "false");
      if (restoreFocus && a.isConnected) a.focus();
    }
    // The owed repaint, after the event that closed the menu has used the rows it was on (a click on a row picks
    // the row it saw). A paint before then, or openMenu's, makes it and this one does nothing.
    if (paintOwed) setTimeout(() => { if (paintOwed && !panel.hidden) paintRows(); }, 0);
  }

  function runAct(action, extra) {
    const t = menuTarget();
    if (!t || !ACT) { closeMenu(true); return; }
    const payload = Object.assign({ label: t.label, name: t.name,
                                    pid: t.pid, category: t.category,
                                    acts: (t.acts || []).slice() },
                                  extra || {});
    // Back to the row (or the group's ⋯) the menu came from, and after a repaint to that row if still listed.
    const origin = focusKey();
    const anchor = MENU && MENU.anchor;
    closeMenu();
    const home = anchor && anchor.dataset.g == null && anchor.parentElement
      ? anchor.parentElement.querySelector(".ks-pick-row") : anchor;
    (home && home.isConnected ? home : search).focus();
    Promise.resolve(ACT(action, payload)).catch(() => {})
      .then(() => restoreFocus(origin));
  }

  function open() {
    // A phone hides the picker: its control there is the native kernel select (the palette and link notice call this).
    if (document.body.classList.contains("ks-mobile")) {
      const sel = document.getElementById("kernel");
      if (sel) { sel.scrollIntoView({ block: "nearest" }); sel.focus(); }
      return;
    }
    openSubject = subjectKey();
    search.value = "";
    syncToggles();                 // preview.js may say it is a preview only after this file ran
    paintRows();
    panel.hidden = false;
    Panes.placePop(btn, panel, { gap: 0 });
    btn.setAttribute("aria-expanded", "true");
    search.focus();
  }
  function close(restoreFocus) {
    closeMenu();
    panel.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    ROWS = [];
    GROUPS = [];
    if (window.KTextSearch) KTextSearch.update("", []);
    if (restoreFocus) btn.focus();
  }

  // The person's pick: Source jumps to the kernel's declaration once it paints (fnlens.js).
  function go(coords) {
    close(true);
    if (!coords || !window.KSubject) return;
    const nav = () => KSubject.navigate(coords);
    if (window.FnLens) FnLens.pick(coords, nav); else nav();
  }
  const pick = (row) => go((ROWS[+row.dataset.i] || {}).coords);
  // A project's row opens that project and the scratch row opens scratch; the Tutorials row, and an archived scratch
  // group's, only unfolds.
  function pickGroup(gi) {
    const g = GROUPS[gi];
    if (!g) return;
    if (rowOpens(g)) go({ project: g.kind === "project" ? g.pid : "scratch" });
    else setFold(gi, !UNFOLDED.has(groupId(g)));
  }

  // Replacing the build of the same item refreshes the rows in place. Navigation closes it.
  let openSubject = null;
  const subjectKey = () => {
    const c = window.KSubject?.current() || {};
    return JSON.stringify([c.file, c.project, c.target, c.look]);
  };
  // listener 1/6
  document.addEventListener("kscope:subject", () => {
    if (!panel.hidden && subjectKey() === openSubject) paintRows();
    else close();
  });
  // listener 2/6
  btn.addEventListener("click", () => (panel.hidden ? open() : close()));
  // listener 3/6: one delegated click for rows, group rows and their ▸, menus, the Archive row, the toggles, New and the
  // footer chips
  panel.addEventListener("click", (e) => {
    const mi = e.target.closest(".ks-pick-mi");
    if (mi && menu.contains(mi)) {
      const a = mi.dataset.act;
      if (a === "category") { paintCategoryForm(); return; }
      if (a === "category-save" || a === "category-clear") {
        const inp = menu.querySelector("#ksPickCatIn");
        runAct("category", { category: a === "category-clear" ? ""
          : (inp ? inp.value : "") });
        return;
      }
      runAct(a);
      return;
    }
    if (menu.contains(e.target)) return;     // a click inside the form
    const more = e.target.closest(".ks-pick-more");
    if (more) {
      if (MENU && MENU.anchor === more) closeMenu(true);
      else openMenu(more);
      return;
    }
    closeMenu();
    const toggled = e.target.closest(".ks-pick-toggle");
    if (toggled) {
      // its KSettings.on below repaints
      if (window.KSettings) KSettings.set(toggled.dataset.setting, !KSettings.get(toggled.dataset.setting));
      return;
    }
    if (e.target.closest(".ks-pick-archrow")) {
      setArchive(!archiveOpen);
      return;
    }
    const fold = e.target.closest(".ks-pick-fold");
    if (fold) {
      const g = GROUPS[+fold.dataset.g];
      if (g) setFold(+fold.dataset.g, !UNFOLDED.has(groupId(g)));
      return;
    }
    // A click anywhere on a group row or a kernel row, outside its own buttons, is a click on the row: the whole row
    // lights up under the pointer (its count, its age, its group's name, its badge).
    const line = rowsEl.contains(e.target) ? e.target.closest(".ks-pick-group, .ks-pick-rowwrap") : null;
    const grow = e.target.closest(".ks-pick-grow") || line?.querySelector(".ks-pick-grow");
    if (grow) {
      pickGroup(+grow.dataset.g);
      return;
    }
    if (e.target.closest("#ksPickHiddenChip")) {
      if (HIDDEN && HIDDEN.toggle) HIDDEN.toggle();
      paintRows();                 // the tree choices read the setting live
      return;
    }
    if (e.target.closest("#ksPickBulkDel")) {
      if (BULK && BULK.run) BULK.run();
      return;
    }
    const row = e.target.closest(".ks-pick-row") || line?.querySelector(".ks-pick-row");
    if (row) pick(row);
  });
  // listener 4/6: the filter
  search.addEventListener("input", paintRows);
  // A toggle's setting changed (its click in listener 3, the Settings dialog, another tab): the toggles follow it, and
  // an open panel repaints, which switches the view, or starts or clears the content search (textsearch.js update).
  if (window.KSettings) {
    const settingChanged = () => { syncToggles(); if (!panel.hidden) paintRows(); };
    KSettings.on("picker.newest", settingChanged);
    KSettings.on("picker.contents", settingChanged);
  }
  syncToggles();
  // The rows the arrows walk, in the order they show: group rows, the Archive row, kernel and function rows, then the
  // Contents section's lines.
  const ROW_SEL = ".ks-pick-row, .ks-pick-grow, #ksPickArch";
  const isRow = (el) => !!(el && el.matches && el.matches(ROW_SEL));
  // listener 5/6: arrows through results and menus; Escape closes the innermost thing open
  panel.addEventListener("keydown", (e) => {
    if (!menu.hidden && menu.contains(e.target)) {
      if (e.key === "Escape") {
        e.preventDefault(); e.stopPropagation(); closeMenu(true); return;
      }
      if (e.key === "Enter" && e.target.id === "ksPickCatIn") {
        e.preventDefault();
        runAct("category", { category: e.target.value });
        return;
      }
      const items = Array.from(menu.querySelectorAll(".ks-pick-mi"));
      if (e.target.id === "ksPickCatIn" || !items.length) return;
      if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
      const i = items.indexOf(e.target);
      const next = e.key === "Home" ? 0 : e.key === "End" ? items.length - 1
        : (i + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      e.preventDefault(); items[next].focus();
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault(); e.stopPropagation(); close(true); return;
    }
    const t = e.target;
    // the row's menu from the keyboard: the context-menu key or Shift+F10
    if ((e.key === "ContextMenu" || (e.key === "F10" && e.shiftKey)) && isRow(t)) {
      const more = t.parentElement && t.parentElement.querySelector(".ks-pick-more");
      if (more) { e.preventDefault(); openMenu(more); }
      return;
    }
    // The box's neighbours: a toggle takes the keyboard as the box does, except Space and Enter, which press it.
    const nearBox = t === search || t.classList.contains("ks-pick-toggle");
    // A letter typed on a row, the list or a toggle goes on into the search box, which takes the key's character. Space
    // stays the row's or the toggle's press.
    if (e.key.length === 1 && e.key !== " " && !e.ctrlKey && !e.metaKey && !e.altKey &&
        (t === rowsEl || isRow(t) || (nearBox && t !== search))) { search.focus(); return; }
    if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && isRow(t) && rowsEl.contains(t)) {
      e.preventDefault(); sideKey(t, e.key === "ArrowRight"); return;
    }
    const rows = [...rowsEl.querySelectorAll(ROW_SEL), ...textEl.querySelectorAll(".ks-pick-row")];
    if (e.key === "Enter" && t === search) {
      // the first kernel, target, function or Contents line, else the first group row
      const first = rows.find((r) => r.classList.contains("ks-pick-row")) || rows[0];
      e.preventDefault(); if (first) first.click(); return;
    }
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    if (!nearBox && t !== rowsEl && !isRow(t)) return;
    if (nearBox && (e.key === "Home" || e.key === "End")) return;
    if (!rows.length) return;
    const i = rows.indexOf(t);
    const next = e.key === "Home" ? 0 : e.key === "End" ? rows.length - 1
      : e.key === "ArrowDown" ? (i + 1) % rows.length
      : (i < 0 ? rows.length - 1 : (i - 1 + rows.length) % rows.length);
    e.preventDefault(); rows[next].focus();
  });
  // listener 6/6: a click elsewhere dismisses. Judged on the dispatch-time path: a repaint in listener 3 already
  // detached the clicked node. A click in a dialog or catalog toast the panel led to is not elsewhere.
  document.addEventListener("click", (e) => {
    if (panel.hidden) return;
    const path = e.composedPath ? e.composedPath() : [e.target];
    if (path.some((n) => n === panel || n === btn || n.tagName === "DIALOG" ||
                         n.id === "kcToast")) return;
    close();
  });

  window.Picker = Object.assign(API, {
    init: (opts) => {
      CHOICES = (opts && opts.choices) || null;
      HIDDEN = (opts && opts.hidden) || null;
      BULK = (opts && opts.bulk) || null;
      ACT = (opts && opts.act) || null;
      NEWK = (opts && opts.newKernel) || null;
      CATS = (opts && opts.categories) || null;
      LOADING = (opts && opts.loading) || null;
    },
    /** Repaint an OPEN panel (app.js calls it after a delete/refill). */
    refresh: () => { if (!panel.hidden) paintRows(); },
    /** Repaint an OPEN panel, but only once an open row menu or category form closes (app_nav.js, when a late status
     *  changes what a row's menu offers). */
    refreshWhenIdle: () => {
      if (panel.hidden) return;
      if (menu.hidden) paintRows(); else paintOwed = true;
    },
    /** Open the panel from outside: the palette's "Search kernels…", a deep-link notice's "search kernels" and
     *  whatsnew.js use the same door as the crumb's search button. */
    open: () => { if (panel.hidden) open(); },
    /** Close the panel (a Contents line opens its kernel: textsearch.js). */
    close: () => { if (!panel.hidden) close(); },
    /** The bound-observation seam for the UI tests. */
    stats: () => ({ open: !panel.hidden, rows: ROWS.length,
                    groups: GROUPS.length, maxRows: MAX_PICK_ROWS,
                    menuOpen: !menu.hidden, archiveOpen }),
  });
})();
