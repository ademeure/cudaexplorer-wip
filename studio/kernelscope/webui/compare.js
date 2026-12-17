"use strict";
// The A/B compare chooser in front of every "pick two things and compare them" surface (the H5 diff pair, the reference
// pin chip). A host supplies a choices provider per slot in picker.js's "tree" shape; `current` marks a slot's default.
// It never fabricates a selection: a value the provider does not list cannot be set, and a broken provider paints its
// refusal. Bounds: chrome built once per create(), exactly four constant listeners (marked), at most MAX_CMP_ROWS rows
// per paint (and it says when it cut). No Panes dependency. Pure helpers export through CJS.

(function () {
  const MAX_CMP_ROWS = 400;        // rows PAINTED per open/filter, then it says so

  // Case-insensitive substring on the label or group label, picker.js's one rule. Pure.
  function filterGroups(groups, query) {
    const q = String(query || "").trim().toLowerCase();
    if (!q) return groups;
    return (groups || []).map((g) => ({
      label: g.label,
      rows: String(g.label || "").toLowerCase().indexOf(q) >= 0
        ? g.rows
        : (g.rows || []).filter((r) =>
            String((r && r.label) || "").toLowerCase().indexOf(q) >= 0),
    })).filter((g) => (g.rows || []).length);
  }

  // A slot with no marked row stays unset. Pure.
  function defaultPick(groups) {
    for (const g of groups || [])
      for (const r of (g && g.rows) || [])
        if (r && r.current) return r.value;
    return null;
  }

  /** The row behind a value, or null when the provider does not list it. */
  function findRow(groups, value) {
    for (const g of groups || [])
      for (const r of (g && g.rows) || [])
        if (r && r.value === value) return r;
    return null;
  }

  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const API = { filterGroups, defaultPick, findRow, MAX_CMP_ROWS };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof document === "undefined" || typeof window === "undefined")
    return;                        // node lift-and-run: the pure half only

  const CSS = `
.ks-cmp{display:inline-flex;align-items:center;gap:4px;position:relative;
  flex-wrap:wrap;font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))}
.ks-cmp-lab{opacity:.6;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));text-transform:uppercase;
  letter-spacing:.04em}
.ks-cmp button{font:inherit;font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));color:inherit;background:none;
  border:1px solid var(--border);border-radius:3px;
  cursor:pointer;padding:1px 7px}
.ks-cmp button:hover{background:var(--ch-hover)}
.ks-cmp-slot{max-width:26em;overflow:hidden;text-overflow:ellipsis;
  white-space:nowrap}
.ks-cmp-slot.ks-cmp-unset{color:var(--ce3b341);border-color:color-mix(in srgb, var(--ce3b341) 53%, transparent)}
.ks-cmp-panel{position:absolute;top:100%;left:0;z-index:70;min-width:18em;
  max-width:34em;max-height:60vh;overflow-y:auto;
  background:var(--panel);border:1px solid var(--border);
  border-radius:4px;box-shadow:0 4px 14px #0006;padding:4px;text-align:left}
.ks-cmp-search{width:100%;box-sizing:border-box;font:inherit;color:inherit;
  background:var(--ch-hover);border:1px solid var(--border);
  border-radius:3px;padding:2px 6px;margin-bottom:3px}
.ks-cmp-group{opacity:.6;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));text-transform:uppercase;
  letter-spacing:.04em;padding:4px 6px 1px}
.ks-cmp-row{display:block;width:100%;text-align:left;background:none;
  border:0 !important;color:inherit;cursor:pointer;font:inherit;
  padding:2px 8px;border-radius:3px;overflow:hidden;text-overflow:ellipsis;
  white-space:nowrap}
.ks-cmp-row:hover{background:var(--ch-hover)}
.ks-cmp-row.ks-cur{box-shadow:inset 2px 0 0 var(--accent,#6cf)}
.ks-cmp-cut{opacity:.6;padding:2px 8px;font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)))}`;

  function injectCss() {
    if (document.getElementById("ks-cmp-css")) return;
    const st = document.createElement("style");
    st.id = "ks-cmp-css";
    st.textContent = CSS;
    document.head.appendChild(st);
  }

  function create(opts) {
    injectCss();
    const slots = opts.slots;      // [{key, label, title, unset}] in display order
    const SEL = {};                // key -> picked value (null = unset)
    slots.forEach((s) => { SEL[s.key] = null; });
    let OPENSLOT = null;           // the slot the panel is aimed at
    let ROWS = [];                 // values behind the CURRENT paint's rows

    // A throw yields null and the panel says the provider broke.
    function groupsOf(key) {
      try { return opts.choices(key) || []; }
      catch (e) { return null; }
    }

    // ------------------------------------------------- chrome, built once
    const el = document.createElement("span");
    el.className = "ks-cmp";
    if (opts.id) el.id = opts.id;
    const parts = [];
    slots.forEach((s, i) => {
      if (i === 1 && slots.length > 1)
        parts.push(`<button type="button" class="ks-cmp-swap" data-act="swap"
          title="Swap A and B" data-tip="help" aria-label="Swap A and B">&#8646;</button>`);
      parts.push(`<span class="ks-cmp-lab">${esc(s.label)}</span>` +
        `<button type="button" class="ks-cmp-slot" data-slot="${esc(s.key)}"
          aria-haspopup="listbox" title="${esc(s.title || "")}"${s.title ? ' data-tip="help"' : ""}></button>`);
    });
    if (opts.pin)
      parts.push(`<button type="button" class="ks-cmp-pin" data-act="pin"
        title="${esc(opts.pin.title || "")}"${opts.pin.title ? ' data-tip="help"' : ""}>${esc(opts.pin.label)}</button>`);
    parts.push(`<span class="ks-cmp-panel" hidden>` +
       `<input class="ks-cmp-search" type="text" placeholder="search${/* not a wait: an action label, input hint or layout measurement. */ "…"}" ` +
      `aria-label="search choices"><span class="ks-cmp-rows"></span></span>`);
    el.innerHTML = parts.join("");
    const panel = el.querySelector(".ks-cmp-panel");
    const search = el.querySelector(".ks-cmp-search");
    const rowsEl = el.querySelector(".ks-cmp-rows");

    // ----------------------------------------------------------- behavior
    function slotBtn(key) {
      return el.querySelector(`.ks-cmp-slot[data-slot="${key}"]`);
    }
    function paint() {
      slots.forEach((s) => {
        const b = slotBtn(s.key);
        const row = SEL[s.key] != null
          ? findRow(groupsOf(s.key), SEL[s.key]) : null;
        b.classList.toggle("ks-cmp-unset", !row);
        // an unset slot says what to pick: its own words (s.unset), else "pick <label>…"
        b.textContent = row ? row.label
          : s.unset || "pick " + s.label + /* not a wait: an abbreviated value or static text. */ "…";
        b.title = row ? (row.title || row.label) : (s.title || "");
        // The picked row's title is info; the slot's own is help.
        if (row) delete b.dataset.tip; else if (s.title) b.dataset.tip = "help";
      });
    }
    function paintRows() {
      const all = groupsOf(OPENSLOT);
      ROWS = [];
      if (all === null) {          // the provider threw: refuse, never guess
        rowsEl.innerHTML = `<span class="ks-cmp-cut">choices unavailable — ` +
          `the provider failed; nothing to offer</span>`;
        return;
      }
      const groups = filterGroups(all, search.value);
      const out = [];
      let cut = 0;
      groups.forEach((g) => {
        if (ROWS.length >= MAX_CMP_ROWS) { cut += (g.rows || []).length; return; }
        if (g.label) out.push(`<span class="ks-cmp-group">${esc(g.label)}</span>`);
        (g.rows || []).forEach((r) => {
          if (ROWS.length >= MAX_CMP_ROWS) { cut++; return; }
          const i = ROWS.push(r.value) - 1;
          out.push(`<button type="button" class="ks-cmp-row` +
            `${r.value === SEL[OPENSLOT] || r.current ? " ks-cur" : ""}"` +
            ` data-i="${i}" title="${esc(r.title || r.label)}">` +
            `${esc(r.label)}</button>`);
        });
      });
      if (cut) out.push( `<span class="ks-cmp-cut">${/* not a wait: truncated text or a range. */ "…"}and ${cut} more — ` +
        `refine the search</span>`);
      if (!ROWS.length && !cut)
        out.push(`<span class="ks-cmp-cut">${esc((opts.empty &&
          opts.empty(OPENSLOT)) || "nothing to choose from")}</span>`);
      rowsEl.innerHTML = out.join("");
    }
    function close() { panel.hidden = true; OPENSLOT = null; ROWS = []; }
    function open(key) {
      OPENSLOT = key;
      search.value = "";
      paintRows();
      const b = slotBtn(key);
      panel.style.left = Math.max(0, b ? b.offsetLeft - 4 : 0) + "px";
      panel.hidden = false;
      search.focus();
    }
    function changed(what) {
      paint();
      if (opts.onChange) opts.onChange(sel(), what);
    }
    function pickRow(row) {
      const v = ROWS[+row.dataset.i];
      const key = OPENSLOT;
      close();
      if (v === undefined) return;
      SEL[key] = v;
      changed(key);
    }

    // listener 1/4: everything the chrome offers, delegated on the root
    el.addEventListener("click", (e) => {
      const row = e.target.closest(".ks-cmp-row");
      if (row) { pickRow(row); return; }
      const act = e.target.closest("[data-act]");
      if (act) {
        if (act.dataset.act === "swap") {
          // Per-slot validation: with distinct providers a half-swap would fabricate a selection the other never listed.
          const aOk = SEL.b == null || !!findRow(groupsOf("a"), SEL.b);
          const bOk = SEL.a == null || !!findRow(groupsOf("b"), SEL.a);
          if (aOk && bOk) {
            const t = SEL.a; SEL.a = SEL.b; SEL.b = t;
            changed("swap");
          }
        } else if (opts.pin) opts.pin.run();
        return;
      }
      const slot = e.target.closest(".ks-cmp-slot");
      if (slot) {
        if (!panel.hidden && OPENSLOT === slot.dataset.slot) close();
        else open(slot.dataset.slot);
      }
    });
    // listener 2/4: the filter
    search.addEventListener("input", paintRows);
    // listener 3/4: Enter = the first visible row; Escape = close
    search.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { close(); return; }
      if (e.key !== "Enter") return;
      const row = rowsEl.querySelector(".ks-cmp-row");
      if (row) pickRow(row);
    });
    // listener 4/4: a click anywhere else dismisses
    document.addEventListener("click", (e) => {
      if (!panel.hidden && !el.contains(e.target)) close();
    });

    // ---------------------------------------------------------------- API
    function sel() { return Object.assign({}, SEL); }
    // A value the provider does not list is refused (false) and the selection kept.
    function set(key, value) {
      if (value == null) { SEL[key] = null; paint(); return true; }
      if (!findRow(groupsOf(key), value)) return false;
      SEL[key] = value;
      paint();
      return true;
    }
    // Prune what is no longer listed, default the unset from current marks, repaint. No onChange.
    function refresh() {
      close();
      slots.forEach((s) => {
        const groups = groupsOf(s.key);
        if (SEL[s.key] != null && !findRow(groups, SEL[s.key]))
          SEL[s.key] = null;
        if (SEL[s.key] == null) {
          const d = defaultPick(groups);
          if (d != null) SEL[s.key] = d;
        }
      });
      paint();
    }
    const has = (key, value) => !!findRow(groupsOf(key), value);
    paint();
    return { el, sel, set, has, refresh, close,
             /** The bound-observation seam for the UI tests. */
             stats: () => ({ open: OPENSLOT, rows: ROWS.length,
                             maxRows: MAX_CMP_ROWS, listeners: 4 }) };
  }

  // Rendered from what the host knows.
  // `o.stated`: nothing is pinned and the source states a reference, which Compare vs ref then compares against
  // (refcompare.js compareSide). `o.canUseStated`: that reference can be pinned (ref_set version "stated").
  function pinChip(el, o) {
    const p = o.pinned;            // {id, differs, function} | null
    // The node tests have no KIcons.
    const K = typeof KIcons !== "undefined" ? KIcons : null;
    const ico = (n) => (K ? K.svg(n, { size: 14 }) : "");
    const same = !!(p && p.differs === false && (!p.function || !o.curFunc || p.function === o.curFunc));
    const side = !!p || !!o.stated;
    const stateText = p ? "pinned" : o.cpuOnly ? "no version pinned"
      : o.stated ? "no pin: Compare vs ref uses the source's reference" : "no ref";
    el.innerHTML = (p
      ? `<span class="rp-state rp-on${same ? " rp-same" : ""}" ` +
        `title="pinned reference for ${esc(o.name)}: version ` +
        `${esc(p.id || "?")}${same
          ? " (IS the current version — a compare would diff nothing)"
          : ""}">${esc(stateText)}</span>`
      : `<span class="rp-state rp-off">${esc(stateText)}</span>`) +
      `<button type="button" data-pin="pin" title="Pin the version on ` +
      `screen (the active patch, else the source build) as the reference" ` +
      `data-tip="help">` +
      `${ico("pin")}Pin this version</button>` +
      (o.cpuOnly ? "" : `<button type="button" data-pin="go" ${side && !o.busy ? "" : "disabled"} ` +
      `title="${p ? "Run current vs the pinned reference: outputs, perf, SASS diff and values"
        : o.stated ? "Run current vs this source's reference: outputs, perf, SASS diff and values"
          : "pin a reference first"}"${side ? ' data-tip="help"' : ""}>${ico("compare")}Compare vs ref</button>`) +
      (o.canUseStated
        ? `<button type="button" data-pin="stated" title="Pin the reference built from this source's else/__ref__ blocks" data-tip="help">Pin source's ref</button>`
        : "") +
      (p ? `<button type="button" data-pin="clear" title="Clear the reference: nothing is pinned until a version is pinned again">Unpin</button>` : "") +
      // what the last press could not do (o.fail), under the buttons
      (o.fail ? `<p class="rp-fail" role="alert">${esc(o.fail)}</p>` : "");
    el.querySelectorAll("[data-pin]").forEach((b) => {
      const fn = { pin: o.onPin, clear: o.onClear, go: o.onGo, stated: o.onUseStated }[b.dataset.pin];
      if (fn) b.onclick = () => fn(b);
    });
  }

  // One definition shared by refcompare.js and sassdiff.js, so both pins address the same version: the active SASS
  // patch when shown, else the source build.
  function currentSelector(name) {
    const A = window.AppLive;
    const act = A && A.activeSass ? A.activeSass() : null;
    const showingActive = !A || !A.isActiveSassView || A.isActiveSassView();
    if (act && showingActive && Number(act.patch_id) > 0)
      return { version: `patch:${name}:p${act.patch_id}`,
               what: `SASS patch p${act.patch_id}` };
    return { version: "current", what: "the current source build" };
  }

  window.Compare = Object.assign(API, { create, pinChip, currentSelector });
})();
