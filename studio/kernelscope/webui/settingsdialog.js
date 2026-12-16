"use strict";
// window.KSettingsDialog: the one settings surface, a native <dialog> over the KSettings schema (docs/SETTINGS.md).
// Rows write through set() and repaint from onAny(), so a pane control and the dialog never disagree. A `?` expands a
// help longer than the hint; hovering it shows the same text as a tooltip unless expanded. Spec types the dialog does
// not draw render through ROW_TYPES (registerRowType).
(function () {
  const KS = window.KSettings;
  if (!KS) return;
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const help = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>");
  const HOVER_MS = 500;
  // a server row this serve keeps fixed says this beside its value; why is in its tip and its help (paintControl)
  const FIXED_FACE = "Set by this server's owner";

  let dlg = null, tip = null, shownTip = null, openGeneration = 0;
  let cat = "most", query = "", helpOpen = false;
  const serverWait = new Map();
  const serverState = new Map();     // id -> status text
  // the rows the body last drew, so a change in what the serve offers redraws it only when its rows change and a row
  // the open flashed or focused keeps that (bodySig runs only once this file has loaded)
  let drawnSig = "";
  const bodySig = () => (query ? "?" + query : cat) + ":" +
    (query ? visibleSpecs().filter(s => matches(s, query)) : specsOf(cat)).map(s => s.id).join(",");

  // a run pane's own setting (spec.paneTab) is drawn under that pane's Advanced options instead (mountRows)
  const listed = (s) => KS.visible(s) && !s.paneTab;
  const visibleSpecs = () => KS.SPECS.filter(listed);
  const changed = (s) => !s.server && s.type !== "action" && KS.isModified(s.id);
  const catOf = (id) => KS.CATEGORIES.find(c => c.id === id) || null;
  const isView = (c) => !!(c && c.view);
  // also: {<section>: <sub-group>} mirrors a setting into a second section (docs/SETTINGS.md); search lists it once.
  function specsOf(c, mirrors) {
    if (c === "most") return KS.most().filter(listed);
    if (c === "modified") return visibleSpecs().filter(changed);
    const own = visibleSpecs().filter(s => s.cat === c);
    if (mirrors === false) return own;
    const cat = catOf(c), grouped = !!(cat && cat.groups && cat.groups.length);
    return own.concat(visibleSpecs()
      .filter(s => s.cat !== c && s.also && Object.prototype.hasOwnProperty.call(s.also, c))
      .map(s => Object.assign(Object.create(s), { group: grouped ? s.also[c] : null })));
  }
  function matches(spec, q) {
    if (!q) return true;
    const hay = (spec.label + " " + spec.id + " " + (spec.hint || "") + " " + (spec.help || "") + " " +
                 spec.cat + " " + ((catOf(spec.cat) || {}).label || "") + " " + (spec.group || "")).toLowerCase();
    return q.split(/\s+/).filter(Boolean).every(w => hay.indexOf(w) >= 0);
  }
  // Keep cost and fault information visible; explanations stay behind the row's ?.
  function visibleHint(spec) {
    if (spec.id === "server.keepWarm") return "Idle GPU time is billed.";
    return "";
  }
  const norm = (s) => String(s || "").replace(/[`.\s]+/g, " ").trim().toLowerCase();
  const saysMore = (spec) => !!spec.help && norm(spec.help) !== norm(visibleHint(spec));

  // Declared sub-groups first, then undeclared ones, then the ungrouped; schema order inside a group.
  function ordered(c, specs) {
    const declared = (c && c.groups) || [];
    const grouped = declared.length || specs.some(s => s.group);
    const names = declared.slice();
    specs.forEach(s => { if (s.group && names.indexOf(s.group) < 0) names.push(s.group); });
    const key = (s) => s.group ? names.indexOf(s.group) : names.length;
    const idx = new Map(KS.SPECS.map((s, i) => [s.id, i]));
    const out = specs.slice().sort((a, b) => (key(a) - key(b)) || (idx.get(a.id) - idx.get(b.id)));
    return { specs: out, groupOf: (s) => grouped ? (s.group || "Other") : null };
  }

  function ensure() {
    if (dlg) return dlg;
    dlg = document.createElement("dialog");
    dlg.className = "kss"; dlg.id = "ksSettings";
    dlg.setAttribute("aria-label", "settings");
    dlg.innerHTML =
       `<div class="kss-frame">
        <div class="kss-head">
          <h2>Settings</h2>
          <input type="search" class="kss-search" id="kssSearch" placeholder="Search settings" aria-label="search settings" data-not-setting="a search of the settings">
          <button type="button" class="kss-x" id="kssHelpAll" aria-pressed="${helpOpen}" data-not-setting="shows every row's help in this dialog">Help</button>
          <button type="button" class="kss-x kss-close" id="kssClose" title="Close (Esc)" data-tip="help" aria-label="Close settings">✕</button>
        </div>
        <div class="kss-main">
          <nav class="kss-nav" id="kssNav" aria-label="settings sections"></nav>
          <div class="kss-body" id="kssBody"></div>
        </div>
        <div class="kss-foot">
          <button type="button" id="kssReset" title="Every setting on this page back to its default; server settings stay" data-tip="help">reset all</button>
          <button type="button" id="kssExport" title="Download every changed setting as one JSON file" data-tip="help">export</button>
          <button type="button" id="kssImport">import${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button>
          <input type="file" id="kssFile" accept=".json,application/json">
          <a class="kss-link" id="kssConsole" href="/_kg/console" target="_blank" rel="noopener" data-owner-only hidden
             title="This deployment's console: GPU choice, warm time, tokens (owner only)">owner console ↗</a>
          <span class="kss-note" id="kssNote"></span>
        </div>
      </div>`;
    document.body.appendChild(dlg);
    if (window.OwnerLink) OwnerLink.apply(dlg);       // the owner-console link: owner only
    tip = document.createElement("div");
    tip.className = "kss-tip"; tip.id = "kssTip"; tip.setAttribute("role", "tooltip"); tip.hidden = true;
    dlg.appendChild(tip);
    dlg.querySelector("#kssClose").onclick = close;
    dlg.querySelector("#kssSearch").oninput = (e) => { query = e.target.value.trim().toLowerCase(); renderBody(); };
    dlg.querySelector("#kssHelpAll").onclick = (e) => {
      helpOpen = !helpOpen;
      e.currentTarget.setAttribute("aria-pressed", String(helpOpen));
      dlg.querySelectorAll(".kss-row").forEach(r => setExpanded(r, helpOpen));
    };
    dlg.querySelector("#kssReset").onclick = () => {
      if (!window.confirm("Reset every setting on this page to its default?")) return;
      const n = KS.resetAll();
      note(!n ? "Every setting this browser keeps was already at its default."
        : n === 1 ? "Reset 1 setting to its default." : "Reset " + n + " settings to their defaults.");
      renderBody();
    };
    dlg.querySelector("#kssExport").onclick = () => {
      const doc = KS.exportAll();
      const blob = new Blob([JSON.stringify(doc, null, 1)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob); a.download = "kernelscope-settings.json";
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      const n = Object.keys(doc.values).length;
      note(!n ? "Exported the file: every setting this browser keeps is at its default."
        : n === 1 ? "Exported the 1 setting that differs from its default."
        : "Exported the " + n + " settings that differ from their defaults.");
    };
    const file = dlg.querySelector("#kssFile");
    dlg.querySelector("#kssImport").onclick = () => { file.value = ""; file.click(); };
    file.onchange = async () => {
      const f = file.files && file.files[0];
      if (!f) return;
      try {
        const n = KS.importAll(JSON.parse(await f.text()));
        note("Imported the file: " + (!n ? "no setting" : n + " setting" + (n === 1 ? "" : "s")) + " changed.");
        renderBody();
      } catch (e) { note("This file is not a CUDA Explorer settings export, so nothing changed.", true); }
    };
    // chrome.js owns dialog focus restoration and respects focus moved after close.
    dlg.addEventListener("close", hideTip);
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });   // backdrop click
    dlg.querySelector("#kssBody").addEventListener("scroll", hideTip);
    KS.onAny((id) => { if (dlg.open) syncRow(id); syncHosts(id); });
    if (window.Boundary && Boundary.onCatalog) Boundary.onCatalog(() => { if (dlg.open) syncRow("server.defaultGpu"); });
    // a row whose note follows something outside the store (server.keepWarm's cost line: the boundary's answer)
    (KS.SPECS || []).forEach(sp => {
      if (sp.repaintEvent) document.addEventListener(sp.repaintEvent, () => { if (dlg.open) syncRow(sp.id); });
    });
    return dlg;
  }

  function note(text, bad) {
    const n = dlg && dlg.querySelector("#kssNote");
    if (!n) return;
    n.textContent = text || ""; n.className = "kss-note" + (bad ? " kss-bad" : "");
  }

  function navButton(c, n) {
    const b = document.createElement("button");
    b.type = "button"; b.dataset.cat = c.id;
    b.className = (c.id === cat && !query) ? "on" : "";
    if (b.className) b.setAttribute("aria-current", "page");
    b.innerHTML = `<span class="kss-navlabel">${esc(c.label)}</span>` +
      (n ? `<span class="n" title="${n} changed">${n}</span>` : "");
    b.onclick = () => {
      cat = c.id; query = ""; dlg.querySelector("#kssSearch").value = "";
      renderBody(); dlg.querySelector("#kssBody").scrollTop = 0;
    };
    return b;
  }
  function renderNav() {
    if (!dlg || !dlg.open) return;
    const nav = dlg.querySelector("#kssNav");
    // a section keeps the keyboard through a redraw, its own click's or the serve's settings landing
    const held = nav.contains(document.activeElement) ? document.activeElement.dataset.cat : "";
    nav.innerHTML = "";
    const views = document.createElement("div");
    views.className = "kss-navviews";
    KS.CATEGORIES.filter(isView).forEach(c => {
      const n = c.id === "modified" ? specsOf("modified").length : 0;
      if (c.id !== "modified" && !specsOf(c.id).length) return;
      views.appendChild(navButton(c, n));
    });
    nav.appendChild(views);
    (KS.NAV || []).forEach(g => {
      const cats = KS.CATEGORIES.filter(c => c.nav === g.id && specsOf(c.id).length);
      if (!cats.length) return;
      const box = document.createElement("div");
      box.className = "kss-navgroup"; box.dataset.nav = g.id;
      const h = document.createElement("div");
      h.className = "kss-navhead"; h.textContent = g.label;
      box.appendChild(h);
      cats.forEach(c => box.appendChild(navButton(c, specsOf(c.id).filter(changed).length)));
      nav.appendChild(box);
    });
    const back = held && nav.querySelector(`button[data-cat="${CSS.escape(held)}"]`);
    if (back) back.focus();
  }

  // The tip hangs in the row's frame: the dialog, or a pane's options host (mountRows), which gets its own.
  function tipFor(row) {
    const frame = row.isConnected && (row.closest("dialog.kss") || row.closest(".kss-host"));
    if (!frame || frame === dlg) return frame ? [frame, tip] : [null, null];
    let t = frame.querySelector(":scope > .kss-tip");
    if (!t) {
      t = document.createElement("div");
      t.className = "kss-tip"; t.setAttribute("role", "tooltip"); t.hidden = true;
      frame.appendChild(t);
    }
    return [frame, t];
  }
  function showTip(row) {
    const [frame, t] = tipFor(row);
    if (!t) return;
    // Tooltips off: the ? still expands on click, it never pops.
    const KT = window.KTooltips;
    if (KT && KT.enabled && !KT.enabled()) return;
    const body = row.querySelector(".kss-helpbody");
    if (!body) return;
    if (shownTip && shownTip !== t) hideTip();
    t.innerHTML = body.innerHTML;
    t.hidden = false; shownTip = t;
    const why = row.querySelector(".kss-why") || row;
    const a = why.getBoundingClientRect(), d = frame.getBoundingClientRect();
    const w = Math.min(520, d.width - 32);
    t.style.width = w + "px";
    const left = Math.max(d.left + 8, Math.min(a.right - w, d.right - w - 8));
    const h = t.offsetHeight, fits = (top) => top >= d.top + 8 && top + h <= d.bottom - 8;
    // Clear of the whole row where it fits: a narrow dialog stacks the control under the label, and a tip hung from
    // the ? would cover the control it explains.
    const rr = row.getBoundingClientRect();
    const top = [rr.bottom + 6, rr.top - h - 6].find(fits) ??
      (a.bottom + 6 + h <= d.bottom - 8 ? a.bottom + 6 : a.top - h - 6);
    t.style.left = (left - d.left) + "px";
    t.style.top = (top - d.top) + "px";
    if (window.KTooltips) window.KTooltips.markOpened();
  }
  function hideTip() {
    if (!shownTip || shownTip.hidden) return;
    shownTip.hidden = true; shownTip = null;
    if (window.KTooltips) window.KTooltips.markClosed();
  }
  // A warm page skips the wait, so ?-to-? hops are instant.
  function wireHover(row) {
    let timer = null, suppressed = false;
    const why = row.querySelector(".kss-why");
    if (!why) return;
    const clear = () => { if (timer) { clearTimeout(timer); timer = null; } };
    why.addEventListener("mouseenter", () => {
      clear();
      if (row.classList.contains("kss-open") || suppressed) return;
      const KT = window.KTooltips;
      if (KT && KT.isWarm()) { showTip(row); return; }
      timer = setTimeout(() => { timer = null; if (!row.classList.contains("kss-open") && !suppressed) showTip(row); }, HOVER_MS);
    });
    why.addEventListener("mouseleave", () => { clear(); hideTip(); suppressed = false; });
    row._onToggle = (open) => { clear(); hideTip(); if (!open) suppressed = true; };
  }
  function setExpanded(row, open) {
    const body = row.querySelector(".kss-helpbody");
    if (!body) return;
    row.classList.toggle("kss-open", !!open);
    body.hidden = !open;
    const why = row.querySelector(".kss-why");
    if (why) why.setAttribute("aria-expanded", String(!!open));
    if (row._onToggle) row._onToggle(!!open);
  }
  function whyButton(row, spec) {
    if (!saysMore(spec)) {
      const gap = document.createElement("span");
      gap.className = "kss-why kss-why-none"; gap.setAttribute("aria-hidden", "true");
      return [gap, null];
    }
    const why = document.createElement("button");
    why.type = "button"; why.className = "kss-why";
    why.textContent = "?"; why.setAttribute("aria-label", "why / what: " + spec.label);
    why.setAttribute("aria-expanded", "false");
    why.onclick = () => setExpanded(row, !row.classList.contains("kss-open"));
    const body = document.createElement("div");
    body.className = "kss-helpbody"; body.hidden = true;
    body.innerHTML = `<p>${help(spec.help || "")}</p>`;
    return [why, body];
  }
  // strip: a pane's name its options leave off the front of a label ("CUDA trace lines" is "Lines" in that pane)
  function textCell(spec, forId, strip) {
    const cell = document.createElement("div");
    cell.className = "kss-text";
    const lab = document.createElement(forId ? "label" : "span");
    lab.className = "kss-label";
    const short = strip && spec.label.toLowerCase().startsWith(strip.toLowerCase() + " ")
      ? spec.label.slice(strip.length + 1) : "";
    lab.textContent = short ? short.charAt(0).toUpperCase() + short.slice(1) : spec.label;
    // what the setting does, on hover, a basic help tip; the row's ? holds the whole help
    const tip = KS.tipOf ? KS.tipOf(spec) : "";
    if (tip) { lab.title = tip; lab.dataset.tip = "help"; }
    if (forId) lab.htmlFor = forId;
    cell.appendChild(lab);
    const h = visibleHint(spec);
    if (spec.note) {
      // the spec's own line (server.keepWarm's cost), painted by paintControl; the hint when it has none
      const p = document.createElement("div");
      p.className = "kss-hint kss-note";
      p.setAttribute("aria-live", "polite");
      cell.appendChild(p);
    } else if (h) {
      const p = document.createElement("div");
      p.className = "kss-hint";
      p.innerHTML = help(h);
      cell.appendChild(p);
    }
    return cell;
  }

  function controlFor(spec, idPrefix) {
    let el;
    if (spec.type === "bool") {
      el = document.createElement("input"); el.type = "checkbox";
      el.className = "ks-switch"; el.setAttribute("role", "switch");
    }
    else if (spec.type === "select") { el = document.createElement("select"); fillSelect(el, spec); }
    else if (spec.type === "number") {
      el = document.createElement("input"); el.type = "number";
      if (spec.min != null) el.min = spec.min;
      if (spec.max != null) el.max = spec.max;
      if (spec.step != null) el.step = spec.step;
      if (spec.zero) el.placeholder = spec.zero;
    } else { el = document.createElement("input"); el.type = "text"; el.spellcheck = false; }
    el.id = (idPrefix || "kss-") + spec.id.replace(/\./g, "-");
    el.setAttribute("aria-label", spec.label);
    el.dataset.setting = spec.id;
    return el;
  }
  function fillSelect(el, spec) {
    const cur = KS.get(spec.id);
    let opts = KS.optionsOf(spec).slice();
    // spec.offered: only the choices this server offers now; a saved one it does not offer shows as spec.fallback
    if (spec.offered) opts = opts.filter(o => spec.offered(o.v));
    if (typeof spec.options === "function" && cur && !opts.some(o => o.v === cur))
      opts.push({ v: cur, l: cur + " (not in the current catalog)" });
    // a person's serve offers no choice dearer than the server's own (KS.server.allows): it shows, disabled
    const off = (o) => (spec.server && KS.server.allows && !KS.server.allows(spec.id, o.v) ? " disabled" : "");
    el.innerHTML = opts.map(o => `<option value="${esc(o.v)}"${off(o)}>${esc(o.l)}</option>`).join("");
  }
  // The server's own value of a row a person's serve caps (KS.server.ceiling), or null for any other row.
  function ceilingValue(spec) {
    const c = spec.server && KS.server.ceiling ? KS.server.ceiling(spec.id) : null;
    return c && c.value != null && typeof c.value !== "object" ? c.value : null;
  }
  // What a server row's reset saves: null where a person's serve caps the row, which follows the server's own
  // value and is never refused, else the spec's default.
  function resetValue(spec) {
    return ceilingValue(spec) != null ? null : spec.default;
  }
  // What a control's box holds for value v. A number whose 0 means automatic (spec.zero, the box's placeholder, such as
  // "auto") leaves the box empty at 0, so it reads that word rather than "0"; an empty box saves 0, as it always did
  // (coerce: Number("") is 0).
  const boxText = (spec, v) => (spec.type === "number" && spec.zero && Number(v) === 0 ? "" : String(v));
  function paintControl(row, spec) {
    const el = row.querySelector(".kss-in");
    if (spec.type === "colors") row.classList.toggle("kss-changed", KS.isModified(spec.id));
    if (!el || spec.type === "action") return;
    const v = KS.get(spec.id);
    const box = spec.custom ? row.querySelector(".kss-custom-s") : null;
    const typing = !!(box && !box.hidden);
    // a spec with `live` (sass.pipeView) shows what is open now, which its stored choice may not say
    // a bool another setting holds on (spec.held) shows ticked and greyed, its stored value left as it is
    const held = spec.type === "bool" && spec.held ? spec.held() : "";
    if (spec.type === "bool") el.checked = held ? true : spec.live ? !!spec.live.get() : !!v;
    else if (document.activeElement !== el || spec.type === "select") {
      // a server row's choices follow the serve too: a ceiling the status sends later disables the dearer ones
      if (spec.type === "select" && (typeof spec.options === "function" || spec.offered || spec.server)) fillSelect(el, spec);
      el.value = typing ? spec.custom.v
        : spec.offered && spec.fallback != null && !spec.offered(String(v)) ? spec.fallback : boxText(spec, v);
    }
    if (spec.held) {
      el.disabled = !!held;
      if (held) el.title = held; else el.removeAttribute("title");
    }
    const noteEl = spec.note ? row.querySelector(".kss-note") : null;
    if (noteEl) {
      // while the seconds box is open, the line prices what is typed there, or says it is not saved
      const bad = typing && spec.custom.parse(box.value) == null;
      noteEl.textContent = (typing && spec.custom.note ? spec.custom.note(box.value) : spec.note(v))
        || visibleHint(spec);
      noteEl.classList.toggle("bad", bad);
    }
    row.classList.toggle("kss-changed", KS.isModified(spec.id));
    // the agent changed it last (go's set): marked until someone else changes it
    const byAgent = !!(KS.byAgent && KS.byAgent(spec.id));
    row.classList.toggle("kss-agent", byAgent);
    if (byAgent) row.title = "Set by the agent"; else if (row.title === "Set by the agent") row.removeAttribute("title");
    // a pointer on the label gets the label's own tip (textCell), so it says the mark too, as a tip that basic help
    // tips off does not hide. The layer follows a hovered label's new title.
    const lab = row.querySelector(".kss-label"), tip = KS.tipOf ? KS.tipOf(spec) : "";
    if (lab && tip) {
      // written only when it changes: a hovered label's title waits in data-kstip, and each write redraws its tip
      const want = byAgent ? "Set by the agent. " + tip : tip;
      if (lab.getAttribute("title") !== want && lab.getAttribute("data-kstip") !== want) lab.title = want;
      if (byAgent) delete lab.dataset.tip; else lab.dataset.tip = "help";
    }
    const st = row.querySelector(".kss-status");
    if (st) {
      // a server setting this serve keeps fixed shows its value and "Set by this server's owner"; why, in the spec's
      // own sentence where it has one (fixedWhy), is the control's and the words' tip and the last paragraph of the
      // row's help (on the face, the sentence was 20 to 30 words). It has no control that would post.
      // One a person may set no dearer than the server's own says that while nothing else is said.
      const fixed = !!spec.server && KS.server.known() && !KS.server.editable(spec.id);
      const said = serverState.get(spec.id) || "";
      const idle = !said || said === /* not a wait: the loading-state comparison. */ "loading…";
      const why = spec.server && KS.server.fixedWhy ? KS.server.fixedWhy(spec.id) : "";
      const capped = !fixed && !said && KS.server.ceilingWords ? KS.server.ceilingWords(spec.id) : "";
      const text = fixed && idle ? FIXED_FACE : capped || said;
      el.disabled = fixed || !serverState.has(spec.id) || text === /* not a wait: the loading-state comparison. */ "loading…" || text === "no serve";
      // a signed-in person meets this, so the words fit a serve that fixes a setting for them
      const tip = why || "Fixed on this server, so it cannot be changed here";
      for (const t of [el, st]) {
        if (fixed) t.title = tip;
        else if (t.title === tip) t.removeAttribute("title");
      }
      const helpBody = row.querySelector(".kss-helpbody");
      let fixedHelp = helpBody && helpBody.querySelector(".kss-fixedwhy");
      if (helpBody && fixed && why) {
        if (!fixedHelp) {
          fixedHelp = document.createElement("p");
          fixedHelp.className = "kss-fixedwhy";
          helpBody.appendChild(fixedHelp);
        }
        fixedHelp.textContent = why;
      } else if (fixedHelp) fixedHelp.remove();
      const reset = row.querySelector(".kss-reset");
      if (reset) { reset.disabled = el.disabled; reset.title = "Back to the default: " + defaultText(spec); }
      KElapsed.show(st, esc(text), !fixed && serverWait.has(spec.id), serverWait.get(spec.id));
      st.className = "kss-status" + (/failed|unreachable|no serve/.test(text) ? " bad" : (/^saved/.test(text) ? " ok" : ""));
    }
  }
  const ACTION_FMT = {
    "server.warmCheck": (p) => {
      if (!p || p.ok === false) return { text: "error: " + ((p && p.error) || "no reply"), bad: true };
      if (p.supported === false) return { text: "n/a — " + (p.why || "not supported here"), bad: false };
      const win = p.window_s != null ? p.window_s + " s window" + (p.window_source ? " (" + p.window_source + ")" : "") : "";
      const load = p.warm ? (p.runners + " runner" + (p.runners === 1 ? "" : "s") +
        (p.running_inputs ? ", " + p.running_inputs + " running" : ", idle") +
        (p.backlog ? ", backlog " + p.backlog : "")) : "no container alive";
      return { text: (p.warm ? "WARM — " : "cold — ") + load + " · " + (p.gpu_type || "") + (win ? " · " + win : ""), ok: !!p.warm };
    },
  };
  function defaultText(spec) {
    const own = ceilingValue(spec);
    if (own != null) return "this server's " + own;
    const d = spec.default;
    if (spec.type === "bool") return d ? "on" : "off";
    if (spec.type === "select") {
      const o = KS.optionsOf(spec).find(x => x.v === d);
      // the option's own "(default)" mark would say it twice: "Back to the default: dark (default)"
      if (o) return o.l.replace(/ \(default\)$/, "");
    }
    // a number whose 0 has a word says that word, as its empty box does (boxText)
    if (spec.type === "number" && spec.zero && Number(d) === 0) return spec.zero;
    return d === "" ? "blank" : String(d);
  }
  // opts.idPrefix: the controls' ids in a pane's options, apart from the dialog's own (mountRows)
  function rowFor(spec, opts) {
    opts = opts || {};
    const row = document.createElement("div");
    row.className = "kss-row"; row.dataset.id = spec.id; row.dataset.setting = spec.id;
    const ctl = document.createElement("span");
    ctl.className = "kss-ctl";
    const [why, body] = whyButton(row, spec);
    const reset = document.createElement("button");
    reset.type = "button"; reset.className = "kss-reset"; reset.textContent = "↺";
    reset.setAttribute("aria-label", "Reset " + spec.label);
    let forId = null;
    if (spec.type === "action") {
      const b = document.createElement("button");
      b.type = "button"; b.className = "kss-in kss-action"; b.textContent = spec.button || "run";
      b.id = (opts.idPrefix || "kss-") + spec.id.replace(/\./g, "-");
      ctl.appendChild(b);
      if (typeof spec.action === "function") {
        b.onclick = () => spec.action();
      } else {
        const st = document.createElement("span"); st.className = "kss-status";
        ctl.insertBefore(st, b);
        b.onclick = async () => {
          if (Panes.preview()) { KPreview.ask(); return; }     // a visitor's preview checks nothing on a serve
          b.disabled = true; KElapsed.show(st, "checking…", true, performance.now()); st.className = "kss-status";
          let p = null;
          try { const r = await fetch(spec.action, { cache: "no-store" }); p = await r.json(); }
          catch (e) { p = { ok: false, error: "serve unreachable" }; }
          const f = (ACTION_FMT[spec.id] || ((x) => ({ text: JSON.stringify(x) })))(p);
          st.textContent = f.text; st.className = "kss-status" + (f.bad ? " bad" : (f.ok ? " ok" : ""));
          st.title = p ? JSON.stringify(p, null, 1) : "";
          b.disabled = false;
        };
      }
      reset.style.visibility = "hidden";
    } else {
      const el = controlFor(spec, opts.idPrefix);
      el.classList.add("kss-in");
      forId = el.id;
      if (spec.server) { const st = document.createElement("span"); st.className = "kss-status"; ctl.appendChild(st); }
      ctl.appendChild(el);
      // A select with a custom choice (server.keepWarm): picking it opens a seconds box beside the select, and the
      // box's value is what is saved, once it is in range.
      let box = null;
      if (spec.custom && spec.type === "select") {
        box = document.createElement("input");
        box.type = "number"; box.className = "kss-custom-s"; box.hidden = true;
        box.min = spec.custom.min; box.max = spec.custom.max; box.step = 1;
        box.id = el.id + "-custom";
        box.setAttribute("aria-label", spec.label + ", custom value in seconds");
        box.title = spec.custom.why;
        ctl.appendChild(box);
        box.addEventListener("input", () => paintControl(row, spec));
        box.addEventListener("keydown", (e) => {
          if (e.key !== "Escape") return;
          e.preventDefault(); e.stopPropagation();
          box.hidden = true; paintControl(row, spec); el.focus();
        });
        box.addEventListener("change", () => {
          const n = spec.custom.parse(box.value);
          if (n == null) {
            serverState.set(spec.id, "not saved: " + spec.custom.why); paintControl(row, spec);
            return;
          }
          box.hidden = true;
          commit(String(n));
        });
      }
      reset.title = "Back to the default: " + defaultText(spec);
      const commit = async (value) => {
        const v = value === undefined ? (spec.type === "bool" ? el.checked : el.value) : value;
        if (spec.validate) {
          const why = spec.validate(v);
          el.setCustomValidity(why ? "Needs " + why + "." : "");
          if (why) { el.reportValidity(); return; }
        }
        if (box && v === spec.custom.v) {             // open the seconds box, saving nothing yet
          const cur = KS.get(spec.id);
          box.value = spec.custom.parse(cur) != null ? String(cur) : "";
          box.hidden = false; paintControl(row, spec); box.focus();
          return;
        }
        if (box) box.hidden = true;
        if (spec.server) {
          serverWait.set(spec.id, performance.now()); serverState.set(spec.id, "saving…"); paintControl(row, spec);
          const r = await KS.server.save(spec.id, spec.type === "number" ? Number(v) : v);
          if (r.stale) return;
          let text = r.ok ? "saved" : ("failed: " + r.error);
          const ap = r.ok && r.reply && r.reply.gpu_warm_apply;   // the window must also LAND
          if (ap) text += ap.ok
            ? (ap.supported === false ? " · boundary: " + (ap.why || "not supported") : " · applied to the boundary")
            : " · boundary apply failed: " + (ap.error || "?");
          serverWait.delete(spec.id); serverState.set(spec.id, text);
          if (r.ok && spec.type === "number" && el.isConnected) el.value = boxText(spec, r.value);   // clamp echo
          if (r.ok && spec.id === "server.defaultGpu" && window.Boundary && Boundary.refresh) Boundary.refresh(false);
          syncRow(spec.id);      // a close/reopen may have replaced this row
          syncHosts(spec.id);    // and a host's row (the Compiler card) shows the outcome too, not "saving…"
          return;
        }
        // `live` opens or closes the thing itself, as its own button does; its note says why where it cannot
        if (spec.live && spec.type === "bool") { spec.live.set(!!v); paintControl(row, spec); renderNav(); return; }
        KS.set(spec.id, v, "dialog");
        if (spec.type === "number") el.value = boxText(spec, KS.get(spec.id));   // clamp echo
        paintControl(row, spec);
        renderNav();
      };
      reset.onclick = (e) => {
        if (spec.server) commit(resetValue(spec));
        else { KS.reset(spec.id); paintControl(row, spec); renderNav(); }
        // by key: the reset hides with the change it undid, so the keyboard goes to the control it reset, or rests on
        // the row before a text box, which would take the next keys as typing
        if (!e.detail) el.matches("input[type=checkbox], select") ? el.focus() : KFocus.rest(row);
      };
      el.addEventListener(spec.type === "text" && !spec.validate ? "input" : "change", () => commit());
      if (spec.validate) el.addEventListener("input", () => el.setCustomValidity(""));
    }
    row.appendChild(textCell(spec, forId, opts.strip)); row.appendChild(ctl); row.appendChild(reset); row.appendChild(why);
    if (body) row.appendChild(body);
    wireHover(row);
    if (helpOpen && !opts.idPrefix) setExpanded(row, true);
    paintControl(row, spec);
    return row;
  }
  // rows under root whose note follows this setting (server.keepWarm's cost line follows the default GPU)
  function paintFollowers(root, spec) {
    (KS.SPECS || []).forEach(sp => {
      if (sp !== spec && Array.isArray(sp.repaintOn) && sp.repaintOn.indexOf(spec.id) >= 0)
        root.querySelectorAll(`.kss-row[data-id="${CSS.escape(sp.id)}"]`).forEach(row => paintControl(row, sp));
    });
  }
  function syncRow(id) {
    const spec = KS.spec(id);
    if (!spec) return;
    paintFollowers(dlg, spec);
    // A reset stays put until the view is left, so nothing moves under the pointer.
    if (cat === "modified" && !query && changed(spec) && KS.visible(spec) &&
        !dlg.querySelector(`#kssBody .kss-row[data-id="${CSS.escape(id)}"]`)) {
      keepPlace(renderBody);
      return;
    }
    const colors = dlg.querySelector("#kssColors");
    if (colors && id === "ui.theme") renderColors(colors);
    else if (colors && id === "ui.colors") syncColors(colors);   // in place: a live picker must survive
    dlg.querySelectorAll(`.kss-row[data-id="${CSS.escape(id)}"]`).forEach(row => paintControl(row, spec));
    // A row type's own block (.kss-custom) repaints itself, told the server status ("loading…", "no serve", "").
    dlg.querySelectorAll(`.kss-custom[data-id="${CSS.escape(id)}"]`).forEach(el => {
      if (typeof el._paint === "function") el._paint(serverState.get(id));
    });
    // The size preset decides whether each size knob counts as modified.
    if (id === "ui.sizePreset" || KS.SIZE_IDS.indexOf(id) >= 0) {
      const group = KS.SIZE_IDS.concat("ui.sizePreset").map(k => KS.spec(k)).filter(Boolean);
      group.forEach(sp => {
        if (sp.id !== id) dlg.querySelectorAll(`.kss-row[data-id="${CSS.escape(sp.id)}"]`).forEach(row => paintControl(row, sp));
      });
      if (cat === "modified" && !query &&
          group.some(sp => changed(sp) && KS.visible(sp) &&
                           !dlg.querySelector(`#kssBody .kss-row[data-id="${CSS.escape(sp.id)}"]`))) {
        keepPlace(renderBody);
        return;
      }
    }
    renderNav();
  }

  // type -> (spec, ctx) => Element; ctx.textCell and ctx.whyButton build the standard parts. A server spec's block is a
  // .kss-custom with data-id and _paint(status): syncRow calls it, and ctx.serverStatus(id) reads the status at render.
  // headRow's opts.reset: a whole-setting reset.
  function headRow(spec, opts) {
    const row = document.createElement("div");
    row.className = "kss-row kss-row-colors"; row.dataset.id = spec.id;
    const [why, hb] = whyButton(row, spec);
    row.appendChild(textCell(spec, null));
    row.appendChild(document.createElement("span"));
    let reset = document.createElement("span");
    if (opts && opts.reset) {
      reset = document.createElement("button");
      reset.type = "button"; reset.className = "kss-reset"; reset.textContent = "↺";
      reset.setAttribute("aria-label", "Reset " + spec.label);
      reset.title = opts.reset;
      reset.onclick = () => { KS.reset(spec.id); renderNav(); };
      row.classList.toggle("kss-changed", KS.isModified(spec.id));
    }
    row.appendChild(reset);
    row.appendChild(why);
    if (hb) row.appendChild(hb);
    wireHover(row);
    if (helpOpen) setExpanded(row, true);
    return row;
  }
  const ROW_TYPES = {
    colors(spec) {
      const frag = document.createDocumentFragment();
      frag.appendChild(headRow(spec, { reset: "Drop every custom color, in every theme" }));
      const wrap = document.createElement("div"); wrap.id = "kssColors";
      renderColors(wrap); frag.appendChild(wrap);
      return frag;
    },
    // heatpalette.js owns the editor, the twin of the source header's palette popover.
    heatpalette(spec) {
      const frag = document.createDocumentFragment();
      const row = headRow(spec);
      frag.appendChild(row);
      const wrap = document.createElement("div");
      if (window.HeatPalette && HeatPalette.mountEditor) HeatPalette.mountEditor(wrap, { row });
      frag.appendChild(wrap);
      return frag;
    },
  };
  function registerRowType(type, render) { ROW_TYPES[type] = render; if (dlg && dlg.open) renderBody(); }
  const rowCtx = { textCell, whyButton, wireHover, setExpanded, esc, serverStatus: (id) => serverState.get(id), serverWait: (id) => serverWait.get(id) };

  function renderColors(host) {
    const t = KS.effectiveTheme();
    const defs = KS.themeTokenDefaults(t);
    const ov = KS.customColors(t);
    host.innerHTML = "";
    const head = document.createElement("div");
    head.className = "kss-tools";
    head.innerHTML = `<span class="kss-blurb">custom colors for the <b>${esc(t)}</b> theme — each token also recolors every tint derived from it</span>`;
    const rb = document.createElement("button");
    rb.type = "button"; rb.textContent = "reset colors";
    rb.onclick = () => { KS.set("ui.colors", Object.assign({}, KS.get("ui.colors"), { [t]: undefined }), "dialog"); };
    head.appendChild(rb);
    host.appendChild(head);
    const grid = document.createElement("div");
    grid.className = "kss-colors";
    KS.TOKENS.forEach(k => {
      const cur = ov[k] || defs[k] || "#000000";
      const c = document.createElement("div");
      c.className = "kss-color" + (ov[k] ? " kss-changed" : "");
      c.dataset.token = k;
      c.innerHTML = `<input type="color" value="${esc(cur)}" aria-label="${esc(k)}">` +
        `<span><span class="kss-cname">--${esc(k)}</span><span class="kss-cdesc">${esc((window.KS_THEME_TOKENS && KS_THEME_TOKENS.desc[k]) || "")}</span></span>` +
        `<button type="button" class="kss-reset" title="Back to the theme's ${esc(defs[k] || "")}" aria-label="Reset --${esc(k)}">↺</button>`;
      const inp = c.querySelector("input");
      inp.oninput = () => KS.setCustomColor(k, inp.value, t);
      c.querySelector("button").onclick = (e) => {
        KS.setCustomColor(k, null, t);
        if (!e.detail) inp.focus();        // by key: the reset hides with the change it undid
      };
      grid.appendChild(c);
    });
    host.appendChild(grid);
  }
  function syncColors(host) {
    const t = KS.effectiveTheme();
    const defs = KS.themeTokenDefaults(t);
    const ov = KS.customColors(t);
    host.querySelectorAll(".kss-color").forEach(c => {
      const k = c.dataset.token;
      const inp = c.querySelector("input");
      const cur = ov[k] || defs[k] || "#000000";
      if (inp && document.activeElement !== inp && inp.value.toLowerCase() !== cur.toLowerCase()) inp.value = cur;
      c.classList.toggle("kss-changed", !!ov[k]);
    });
  }

  function appendSpec(body, s, opts) {
    const custom = ROW_TYPES[s.type];
    if (custom) {
      let out = null;
      try { out = custom(s, rowCtx); } catch (e) { console.error("settings row", s.id, e); }
      if (out) {
        // the row type's controls all hold this one setting
        (out.nodeType === 11 ? Array.from(out.children) : [out]).forEach(el => { el.dataset.setting = s.id; });
        body.appendChild(out);
        return;
      }
    }
    body.appendChild(rowFor(s, opts));
  }
  function heading(tag, cls, text) {
    const h = document.createElement(tag); h.className = cls; h.textContent = text; return h;
  }
  // Before rows are drawn over: a row type's element that keeps a listener (kttypes.js's editor) says how to drop it.
  function disposeRows(root) {
    for (const el of root.children) if (typeof el._dispose === "function") { el._dispose(); el._dispose = null; }
  }
  // opts.headings false: no sub-group headings (a pane's options of one group, which the pane names)
  function appendSection(body, c, specs, opts) {
    const { specs: list, groupOf } = ordered(c, specs);
    let group;
    list.forEach(s => {
      const g = groupOf(s);
      if (g && g !== group && !(opts && opts.headings === false)) body.appendChild(heading("h4", "kss-group", g));
      group = g;
      appendSpec(body, s, opts);
    });
  }

  // A run pane's Advanced options (outputpane.js): these rows, drawn as the dialog draws them, into a host on the page
  // and kept in step with the store. One sub-group draws no heading, since the pane names it, and opts.strip (the
  // pane's name) comes off the front of a label that starts with it.
  const hosts = new Set();
  function mountRows(host, specs, opts) {
    ensure();
    if (shownTip && host.contains(shownTip)) hideTip();
    disposeRows(host);
    host.textContent = "";
    host.classList.add("kss-host");
    const c = specs.length ? catOf(specs[0].cat) : null;
    const one = new Set(specs.map(s => s.group || "")).size < 2;
    appendSection(host, c, specs, { idPrefix: "kssp-", headings: !one, strip: opts && opts.strip });
    hosts.add(host);
    // A server-owned row (the Compiler tab's Stall & Scoreboard Scheduling) is off until the serve's values load. The dialog loads
    // them when it opens; a host that comes first loads its own rows itself, and only those: a read of every server row
    // lands the serve's other values too (history.retention, history.mergeBuilds), which then read as a fresh profile's
    // changes before Settings is ever opened (test_header_settings_polish_ui.py).
    const waiting = specs.filter(s => s.server && !serverState.has(s.id));
    if (waiting.length) {
      const load = serverLoading(waiting);
      KS.server.load({ only: waiting.map(s => s.id) }).then(p => serverLoaded(waiting, p, load));
    }
  }
  // Each load of the serve's values has a number, and a row waits on the newest that asked for it, so an older load
  // that answers late (a failure included) never settles a row a newer load has taken over.
  let serverLoads = 0;
  const serverLoad = new Map();       // id -> the load it waits on
  function serverLoading(specs) {
    const load = ++serverLoads;
    specs.forEach(s => {
      serverWait.set(s.id, performance.now()); serverState.set(s.id, "loading…"); serverLoad.set(s.id, load);
    });
    return load;
  }
  // The rows still waiting on this load take the serve's answer: settled, or "no serve". The dialog repaints only while
  // it is open.
  function serverLoaded(specs, p, load) {
    specs.forEach(s => {
      if (serverLoad.get(s.id) !== load ||
          serverState.get(s.id) !== /* not a wait: the loading-state comparison. */ "loading…") return;
      serverLoad.delete(s.id); serverWait.delete(s.id); serverState.set(s.id, p ? "" : "no serve");
      if (dlg.open) syncRow(s.id);
      syncHosts(s.id);
    });
  }
  function syncHosts(id) {
    const spec = KS.spec(id);
    if (!spec) return;
    hosts.forEach(h => {
      if (!h.isConnected) { hosts.delete(h); return; }
      paintFollowers(h, spec);
      h.querySelectorAll(`.kss-row[data-id="${CSS.escape(id)}"]`).forEach(row => paintControl(row, spec));
    });
  }
  function renderBody() {
    drawnSig = bodySig();
    hideTip();
    const body = dlg.querySelector("#kssBody");
    disposeRows(body);
    body.innerHTML = "";
    body.classList.toggle("kss-searching", !!query);
    let n = 0;
    if (query) {
      KS.CATEGORIES.filter(c => !isView(c)).forEach(c => {
        const specs = specsOf(c.id, false).filter(s => matches(s, query));
        if (!specs.length) return;
        n += specs.length;
        body.appendChild(heading("h3", "kss-cat", c.label));
        appendSection(body, c, specs);
      });
      if (!n) {
        // a sentence, as the Modified view's empty line, quoting the search as it was typed
        const typed = (dlg.querySelector("#kssSearch")?.value || query).trim();
        const p = document.createElement("p"); p.className = "kss-empty";
        p.textContent = "No setting matches “" + typed + "”."; body.appendChild(p);
      }
      renderNav();
      return;
    }
    const c = catOf(cat) || catOf("most");
    body.appendChild(heading("h3", "kss-cat", c.label));
    const specs = specsOf(c.id);
    // A heading says enough on its own: no blurb that restates it, nor one over Modified's "Nothing changed". A section
    // this serve leaves empty (the Server one, on a serve that keeps no shared settings) says so in place of rows.
    const bare = !isView(c) && !specs.length;
    if (c.blurb && !(c.id === "modified" && !specs.length) && !bare) {
      const st = window.UICaps && UICaps.status ? UICaps.status() : null;
      const keys = c.fixedBlurb && st && Array.isArray(st.session_settings) ? st.session_settings : null;
      const blurb = document.createElement("p"); blurb.className = "kss-blurb";
      blurb.textContent = !keys || keys.length ? c.blurb : c.fixedBlurb;
      body.appendChild(blurb);
    }
    if (bare && KS.server.known()) {
      const p = document.createElement("p"); p.className = "kss-empty";
      p.textContent = KS.server.refused() && KS.SPECS.some(x => x.server && x.cat === c.id) ? "Not on this server: it keeps no shared settings." : "Nothing to set here on this server.";
      body.appendChild(p);
    }
    if (c.id === "most") specs.forEach(s => appendSpec(body, s));
    else if (c.id === "modified") {
      KS.CATEGORIES.filter(x => !isView(x)).forEach(x => {
        const mine = specs.filter(s => s.cat === x.id);
        if (!mine.length) return;
        body.appendChild(heading("h4", "kss-sec", x.label));
        ordered(x, mine).specs.forEach(s => appendSpec(body, s));
      });
      if (!specs.length) { const p = document.createElement("p"); p.className = "kss-empty"; p.textContent = "Nothing changed: every setting is at its default."; body.appendChild(p); }
    }
    else appendSection(body, c, specs);
    renderNav();
  }

  // Keep the scroll, the focus and an uncommitted number (it commits, as a blur would).
  // A redraw keeps the reader's place: the scroll, the focus, and a control in the middle of an edit keeps what was
  // typed (uncommitted), its caret and selection, and whether it was open (a custom seconds box), for every kind of
  // control. A probe or a serve's answer can redraw while someone types.
  function keepPlace(render) {
    const body = dlg.querySelector("#kssBody"), top = body.scrollTop;
    const a = document.activeElement;
    const id = a && dlg.contains(a) ? a.id : "";
    if (a && a.classList && a.classList.contains("kss-in") && a.type === "number")
      a.dispatchEvent(new Event("change"));
    const sel = (el, k) => { try { return el[k]; } catch (e) { return null; } };
    const editing = id && /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName) && a.type !== "checkbox"
      ? { tag: a.tagName, value: a.value, open: !a.hidden, start: sel(a, "selectionStart"),
          end: sel(a, "selectionEnd"), dir: sel(a, "selectionDirection") } : null;
    // A row resting the keyboard after its reset has no id: find its redrawn self by the setting it holds.
    const restRow = a && dlg.contains(a) && a.classList.contains("kss-row") && "focusRest" in a.dataset
      ? a.dataset.id : null;
    const rows = [...body.querySelectorAll(".kss-row[data-id]")].map(r => [r.dataset.id, r.classList.contains("kss-open")]);
    render();
    // each row's help stays as the person left it (Help all draws every row open), before the scroll goes back
    // because the help changes the height
    rows.forEach(([rowId, open]) => {
      const r = dlg.querySelector(`#kssBody .kss-row[data-id="${CSS.escape(rowId)}"]`);
      if (r && r.classList.contains("kss-open") !== open) setExpanded(r, open);
    });
    body.scrollTop = top;
    if (restRow) {
      // The row may be gone (Modified drops a setting once it is reset) or scrolled away since; resting there would
      // scroll the reader back, so the focus then rests on the body around it.
      const r = dlg.querySelector(`.kss-row[data-id="${CSS.escape(restRow)}"]`);
      const b = body.getBoundingClientRect(), rr = r && r.getBoundingClientRect();
      const seen = rr && rr.bottom > b.top && rr.top < b.bottom;
      const at = seen ? r : body;
      if (at !== document.activeElement) KFocus.rest(at);
    }
    const f = id && document.getElementById(id);
    if (f && editing && f.tagName === editing.tag) {
      if (f.hidden && editing.open) f.hidden = false;
      f.value = editing.value;
    }
    if (f && f !== document.activeElement) f.focus({ preventScroll: true });
    if (f && editing && editing.start != null) {
      try { f.setSelectionRange(editing.start, editing.end, editing.dir || "none"); } catch (e) { /* no caret */ }
    }
  }

  function reveal(opts) {
    const body = dlg.querySelector("#kssBody");
    let target = null;
    if (opts.focus) target = body.querySelector(`.kss-row[data-id="${CSS.escape(opts.focus)}"], ` +
                                                `.kss-custom[data-id="${CSS.escape(opts.focus)}"]`);
    else if (opts.group) target = [...body.querySelectorAll(".kss-group")].find(h => h.textContent === opts.group) || null;
    if (!target) return false;
    target.scrollIntoView({ block: opts.focus ? "center" : "start" });
    if (!opts.focus) return true;
    target.classList.add("kss-flash");
    setTimeout(() => target.classList.remove("kss-flash"), 1600);
    const ctl = target.querySelector(".kss-in");
    if (ctl && !document.body.classList.contains("ks-mobile")) ctl.focus();
    return true;
  }

  // opts: {focus: settingId} flashes and focuses one row, {group} scrolls a sub-group; a focus id alone picks its section.
  function open(catId, opts) {
    opts = opts || {};
    const focusSpec = opts.focus ? KS.spec(opts.focus) : null;
    // a run pane's own settings open in that pane's Advanced options
    const tab = focusSpec ? focusSpec.paneTab : catId && KS.paneTabOf ? KS.paneTabOf(catId, opts.group) : null;
    if (tab && window.OutputPane && OutputPane.openOptions) {
      // Close the dialog before focusing the pane.
      if (dlg && dlg.open) dlg.close();
      OutputPane.openOptions(tab, opts);
      return;
    }
    ensure();
    const gen = ++openGeneration;
    if (!catId && focusSpec) catId = focusSpec.cat;
    cat = (catId && catOf(catId)) ? catId : "most";
    query = ""; const q = dlg.querySelector("#kssSearch"); if (q) q.value = "";
    if (!dlg.open) dlg.showModal();
    note("");
    const served = KS.SPECS.filter(s => s.server);
    const load = serverLoading(served);
    renderBody();
    dlg.querySelector("#kssBody").scrollTop = 0;
    KS.server.load().then(p => {          // server-owned values: honest load on every open
      // Closed, the rows still settle, for a host that shows them; a newer open's rows wait on its own load.
      serverLoaded(served, p, load);
      // A server row asked for was off while it loaded, so the focus could not land on it: it lands now, unless the
      // person has moved it or started typing in the search box, where the dialog put it. Keys meant for the search
      // must never reach the row's select, which saves on change.
      if (!dlg.open || gen !== openGeneration || !focusSpec || !focusSpec.server ||
          document.body.classList.contains("ks-mobile")) return;
      const ctl = dlg.querySelector(`#kssBody .kss-row[data-id="${CSS.escape(focusSpec.id)}"] .kss-in`);
      const at = document.activeElement;
      if (ctl && !ctl.disabled && (!at || at === document.body || (at.id === "kssSearch" && !at.value))) ctl.focus();
    });
    const shown = (opts.focus || opts.group) ? reveal(opts) : true;
    if (!(opts.focus || opts.group) && q && !document.body.classList.contains("ks-mobile")) q.focus();
    // Opened before the status probe, capability-gated rows are hidden (UICaps); re-render once it lands if rows appeared.
    if (window.Panes && Panes.probeStatus && window.UICaps
        && UICaps.status() === undefined) {
      const before = visibleSpecs().length;
      Panes.probeStatus().then(() => {
        if (!dlg.open || gen !== openGeneration || visibleSpecs().length === before) return;
        keepPlace(renderBody);
        if (!shown) reveal(opts);
      });
    }
  }
  // The server rows are drawn once a read of the serve's settings has answered, and go while it refuses them
  // (KSettings.server.known, refused): an open dialog redraws in place when that changes.
  // the nav always follows
  document.addEventListener("kscope:server-settings", () => {
    if (!dlg || !dlg.open) return;
    if (bodySig() !== drawnSig) keepPlace(renderBody);
    else { renderNav(); KS.SPECS.filter(x => x.server).forEach(x => syncRow(x.id)); }
  });
  // A shared GPU offers fewer build-loop steps (settings.js edit.then `offered`): an open dialog's row follows it.
  document.addEventListener("kscope:gpu-shared", () => { if (dlg && dlg.open) syncRow("edit.then"); });
  // A boundary probe can change which rows show (a spec's `ncu` gate): an open dialog redraws in place when it does.
  document.addEventListener("kscope:boundary-probe", () => {
    if (dlg && dlg.open && bodySig() !== drawnSig) keepPlace(renderBody);
  });
  function close() { if (dlg && dlg.open) dlg.close(); }
  function toggle() { if (dlg && dlg.open) close(); else open(); }

  function wire() {
    const b = document.getElementById("ksSettingsBtn");
    if (b) b.onclick = () => open();
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key === ",") { e.preventDefault(); toggle(); }
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wire); else wire();

  window.KSettingsDialog = { open, close, toggle, isOpen: () => !!(dlg && dlg.open), render: () => { if (dlg) renderBody(); },
                             registerRowType, mountRows, HOVER_MS };
})();
