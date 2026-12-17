"use strict";
// window.KPair: "compare with a state" (docs/ux/HISTORY_STATE_CONTRACTS.md §1.2, §1.7, §2.6), the one owner of B for
// every pane. B is one state of the target picked on the header chip, and every pane shows its own kind of B at that
// state; the per-tab "vs previous" default lives in outputpane.js and the two never mix. Δ is always A − B. In look mode
// with nothing picked, B is the working state (§1.6, not saved). B is kept per target for this page (sessionStorage).
// get() -> {target, b, label, mode: "side"
// "delta", implicit}; set(vid, label); clear({unsaved}); setMode(mode); pick();
// face(p); runAt(kind, vid, fn?) -> Promise<{run, match, unmatched}
// null>, exact before probable.
// Event "kscope:pair" on document, detail = get(), on every change.

(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // Its shortest unique prefix (vname.js); the full id in titles.
  const shortId = (v) => (v ? (window.KVName ? KVName.short(v) : String(v).slice(0, 10)) : "");
  const KEY = "kscope.pair.";
  let TARGET = null;            // the subject's file (the target) B belongs to
  let B = null, LABEL = "";     // the picked state
  let MODE = "delta";
  let PREVIOUS = null;
  // The target's working state was announced (kscope:working) since it opened: only a state after that is a new one.
  // A load starts from the base version and settles on its active patch a moment later (app_state.js).
  let WORK_SETTLED = false;
  let SOURCE_BEFORE = null;
  let WRITE_SEQ = 0;
  const autoDiff = () => !!(window.KSettings && KSettings.get("src.autoDiff"));
  let LOOKV = null;             // the looked state, when looking
  let WORKV = null;             // the working state (kscope:working / AppLive)
  let MENU = false;
  let NOB = null;               // a look whose implicit B was unticked: that look alone

  function store() {
    try {
      if (!TARGET) return;
      if (B) sessionStorage.setItem(KEY + TARGET, JSON.stringify({ b: B, label: LABEL, mode: MODE }));
      else sessionStorage.removeItem(KEY + TARGET);
    } catch (e) { /* private window: this page only */ }
  }
  function restore(target) {
    B = null; LABEL = ""; MODE = "delta";
    try {
      const v = JSON.parse(sessionStorage.getItem(KEY + target) || "null");
      if (v && typeof v.b === "string") {
        B = v.b;
        // A session saved before ★ meant only bookmarks.
        LABEL = v.label === "★ reference" ? "reference" : String(v.label || "");
      }
      if (v && (v.mode === "side" || v.mode === "delta")) MODE = v.mode;
    } catch (e) { /* none */ }
  }
  function workingVid() {
    const A = window.AppLive;
    if (WORKV) return WORKV;
    if (!LOOKV && A && A.workingVersion) return A.workingVersion();
    // A cold look link: the page's true working state (base + active patch).
    const ws = A && A.workingState ? A.workingState(TARGET) : null;
    if (ws) return ws;
    // A page opened on a look link never saw the working copy: the catalog alias names it.
    const al = A && A.aliases ? A.aliases() : {};
    const base = String(TARGET || "").replace(/\.json$/, "");
    return al[TARGET] || al["current:" + base] || null;
  }
  function get() {
    // look mode with nothing picked: the working copy is B (not saved)
    const implicit = !B && !!LOOKV && NOB !== LOOKV && !!workingVid();
    const previous = !B && !LOOKV && autoDiff() ? PREVIOUS : null;
    return { target: TARGET, b: B || (implicit ? workingVid() : previous),
             label: B ? LABEL : (implicit ? "working" : previous ? "previous" : ""), mode: MODE, implicit };
  }
  function fire() {
    paintChip();
    document.dispatchEvent(new CustomEvent("kscope:pair", { detail: get() }));
  }
  function set(vid, label) {
    if (typeof vid !== "string" || !vid) return;
    B = vid; LABEL = String(label || ""); closeMenu(false); store(); fire();
  }
  // In a look with nothing picked, unticking clears the implicit B too, until the look ends. A compare card's ✕
  // (o.unsaved) also ends the previous write's B until the next write, and writes no setting: no comparison is left.
  function clear(o) {
    if (LOOKV && (!B || o?.unsaved)) NOB = LOOKV;
    if (o?.unsaved) PREVIOUS = SOURCE_BEFORE = null;
    else if (!B && !LOOKV && autoDiff() && window.KSettings) KSettings.set("src.autoDiff", false);
    B = null; LABEL = ""; closeMenu(false); store(); fire();
  }
  function setMode(m) {
    if (m !== "side" && m !== "delta") return;
    MODE = m; store(); fire();
  }

  /** The newest run of `kind` of the current target at state `vid`. */
  async function runAt(kind, vid, fn) {
    if (!TARGET || !vid || !window.Panes || !Panes.httpPost) return null;
    const name = String(TARGET).replace(/\.json$/, "");
    const body = { name, kind, version_id: vid, format: "json", limit: 20 };
    if (fn) body.function = fn;
    const t = await Panes.httpPost("api/runs", body);
    const j = t && t.json;
    if (!j || j.ok === false || !Array.isArray(j.rows)) return null;
    const rows = j.rows;
    const pick = rows.find((r) => r && r.state_match === "exact") ||
                 rows.find((r) => r && r.state_match === "probable") || null;
    return pick ? { run: pick, match: pick.state_match, unmatched: j.unmatched || 0 } : null;
  }

  // Descriptors keep their first original_artifact, as the version menu reads them.
  function versions() {
    const A = window.AppLive;
    const all = A && A.versions ? A.versions() : [];
    return all.filter((v) => v && v.id && (v.resources || {}).original_artifact === TARGET)
      .reverse().slice(0, 30);
  }
  // The pin the reference popover last read or set (refcompare.js pinOf), which follows a pin, an Unpin or a build's
  // new twin at once; the aliases the page loaded say it only until then.
  function refVid() {
    const name = String(TARGET || "").replace(/\.json$/, "");
    const pin = window.RefCompare && RefCompare.pinOf ? RefCompare.pinOf(name) : undefined;
    if (pin !== undefined) return pin;
    const A = window.AppLive;
    const al = A && A.aliases ? A.aliases() : {};
    return al["ref:" + name] || null;
  }
  // Your bookmarks first (bookmarks.js); a click picks one, its "look" opens it read-only, its "reset" makes it
  // your working copy (serve/reset_ops.py: where you are is bookmarked "before reset", Undo goes back).
  function bookmarkItems() {
    const K = window.KBookmarks;
    const marks = K && TARGET ? K.list(TARGET) : [];
    if (!marks.length) return "";
    const A = window.AppLive;
    const nm = (v) => (A && A.stateName ? A.stateName(v) : shortId(v));
    const canReset = !!(A && A.canWork && A.canWork() && A.resetTo);
    // the one face (bookmarks.js): its name and the state, else the
    // state's short name and time
    const shown = (m) => (m.label ? m.label + " · " + nm(m.state) : (K.face ? K.face(m) : shortId(m.state)));
    // the state's full saved stamp in the hover, as its version row below has
    const saved = (m) => {
      const v = A && A.versions ? (A.versions() || []).find((x) => x && x.id === m.state) : null;
      const full = fmtWhenFull(v && v.created_at);
      return full ? " · saved " + full : "";
    };
    return `<span class="kp-group" role="presentation">Bookmarks</span>` +
      marks.map((m) => `<span class="kp-bm" role="presentation">` +
        `<button type="button" role="menuitem" class="kp-item" data-kp="pick" ` +
        `data-v="${esc(m.state)}" data-vid="${esc(m.state)}" data-l="${esc(m.label || "")}" title="${esc("Compare with " +
          m.state + (m.label ? " (" + m.label + ")" : "") + saved(m))}">★ ${esc(shown(m))}</button>` +
        `<button type="button" role="menuitem" class="kp-item kp-look" data-kp="look" ` +
        `data-v="${esc(m.state)}" title="${esc("Look at " + m.state + " read-only")}">look</button>` +
        (canReset ? `<button type="button" role="menuitem" class="kp-item kp-look" data-kp="reset" ` +
          `data-v="${esc(m.state)}" data-l="${esc(m.label || "")}" title="${esc("Reset to " +
            (m.label ? "\u201c" + m.label + "\u201d" : m.state) + ": it becomes your working copy; where you " +
            "are now is bookmarked \u201cbefore reset\u201d, and Undo goes back")}">reset</button>` : "") +
        `</span>`).join("") + `<span class="kp-sep" role="presentation"></span>`;
  }
  // ★ means a bookmark and nothing else; the reference is "reference v_…".
  function face(p) {
    if (!p || !p.b) return "—";
    // the working copy's id rides the chip's hover: the face stays short beside the compare toggle
    if (p.implicit) return "working";
    if (p.label === "reference") return "reference " + shortId(p.b);
    const K = window.KBookmarks;
    const m = K && p.target ? K.of(p.b, p.target) : null;
    return m ? "★ " + (m.label || (K.face ? K.face(m) : shortId(p.b))) : shortId(p.b);
  }
  function chipHtml() {
    const p = get();
    const face_ = face(p);
    // A compare reads as a toggle you untick, like the SASS pane's diff, because a bare ✕ was hard to find.
    // Unticking (or Esc on these controls) ends it: each tab goes back to vs previous.
    // "Diff on write" is an item of the compare menu (menuHtml), not a header control, where it stood
    // out far too much; once a write happens it shows here as the compare with "previous".
    let h = p.b ? `<label class="kp-tog" title="${esc(p.implicit
        ? "Untick to show this state alone (no compare with your working copy) · Esc"
        : "Untick to stop comparing: each tab goes back to vs previous · Esc")}">` +
      `<input type="checkbox" checked data-kp="clear" data-not-setting="ends this compare" aria-label="compare (untick to stop)"><span class="kp-tw">compare</span></label>` : "";
    // The face ellipsizes so a long name never pushes the controls off screen; its title keeps it whole.
    h += `<button type="button" class="kp-chip${p.b ? " kp-on" : ""}" data-kp="menu" ` +
      `${p.b ? `data-vid="${esc(p.b)}" ` : ""}aria-haspopup="menu" aria-expanded="${MENU}" ` +
      `aria-label="${esc(p.b ? "compare with: B " + face_ : "compare with a state")}" title="${esc(p.b
        ? "Compare with: B is " + face_ + " (" + p.b + ")" + (p.implicit ? ", your working copy, while you look" : "") +
          ". Every pane shows its difference (Δ = A − B)"
        : "Compare with a state: every pane then shows its difference. Each result tab otherwise compares with its previous run")}">` +
      (p.b ? `<b>B</b> <span class="kp-face">${esc(face_)}</span> ▾` : `<span class="kp-empty-label">compare</span> ▾`) + `</button>`;
    if (p.b) {
      h += `<span class="kp-mode" role="group" aria-label="how panes show B" data-not-setting="part of this compare">` +
        [["side", "side by side", "A and B side by side"],
         ["delta", "Δ", "Δ = A − B: A is the state on screen, B the one you compare with"]]
          .map(([m, l, t]) =>
          `<button type="button" class="kp-btn${MODE === m ? " on" : ""}" data-kp="mode" data-m="${m}" ` +
          `aria-pressed="${MODE === m}" aria-label="${esc(l)}" title="${esc(t)}">` +
          // a tight one-line header shows "A|B" for side by side (chrome.css), as the Tooltips pill shortens
          (m === "side" ? `<span class="kp-ml">${esc(l)}</span><span class="kp-ms">A|B</span>` : esc(l)) +
          `</button>`).join("") + `</span>`;
    }
    return h;
  }
  // Its own node on <body>: inside the repainting bar it sat off screen and dropped the focused chip.
  function menuHtml() {
    const ref = refVid();
    const rows = versions();
    // B may be the working version itself (useful after an edit): its row says so
    const w = workingVid();
    const stem = String(TARGET || "").replace(/\.json$/, "");
    // the menu is this kernel's: a label that starts with its name drops it ("softmax_rows inline SASS" -> "inline SASS")
    const lab = (l) => (!l || l === stem ? "" : l.startsWith(stem + " ") ? l.slice(stem.length + 1) : l);
    // the setting Diff on write (src.autoDiff), first: it acts only while no state is picked and no look is open (get)
    const auto = B || LOOKV ? "" : `<button type="button" role="menuitemcheckbox" class="kp-item kp-auto" ` +
      `data-kp="auto" aria-checked="${autoDiff()}" title="After each write of the source, compare every pane with ` +
      `the state before it">${autoDiff() ? "☑" : "☐"} Diff on write</button><span class="kp-sep" role="presentation"></span>`;
    return auto + bookmarkItems() + (ref ? `<button type="button" role="menuitem" class="kp-item" data-kp="pick" data-v="${esc(ref)}" data-vid="${esc(ref)}" data-l="reference" title="${esc("Compare with the reference " + ref)}">reference · ${esc(shortId(ref))}</button>` : "") +
      rows.map((v) => `<button type="button" role="menuitem" class="kp-item" data-kp="pick" ` +
        `data-v="${esc(v.id)}" data-vid="${esc(v.id)}" data-l="${esc(v.label || "")}" ` +
        `title="${esc("Compare with " + v.id + (v.label ? " (" + v.label + ")" : "") +
          (fmtWhenFull(v.created_at) ? " · saved " + fmtWhenFull(v.created_at) : ""))}">` +
        // one line: "working" before the label, so a cut (statebar.css) takes the label's tail, never the mark
        `${esc(shortId(v.id))}${fmtWhenShort(v.created_at) ? " · " + esc(fmtWhenShort(v.created_at)) : ""}` +
        `${v.id === w ? " · working" : ""}${lab(v.label) ? " · " + esc(lab(v.label)) : ""}</button>`).join("") +
      (rows.length ? "" : `<span class="kp-empty">no saved state yet</span>`) +
      // a door, not a sign: it opens History, where every state of the target is listed
      `<button type="button" role="menuitem" class="kp-item kp-foot" data-kp="history" ` +
      `title="Open History: every state of this kernel">More states in History ▸</button>`;
  }
  // One node, hidden when closed: Panes keeps every placed popover in a set, so a node per open would pile up.
  let menuEl = null;
  function chipEl() { return document.querySelector("#ksPairSlot .kp-chip"); }
  function menuNode() {
    if (menuEl && menuEl.isConnected) return menuEl;
    menuEl = document.createElement("div");
    menuEl.id = "ksPairMenu";
    menuEl.className = "kp-menu";
    menuEl.hidden = true;
    menuEl.setAttribute("role", "menu");
    menuEl.setAttribute("aria-label", "compare with");
    document.body.appendChild(menuEl);
    if (window.KChrome && KChrome.menuKeys) KChrome.menuKeys(menuEl, chipEl, () => closeMenu(false));
    // Tab out of the menu closes it; a click inside does not
    menuEl.addEventListener("focusout", (e) => {
      const to = e.relatedTarget;
      if (MENU && to && !menuEl.contains(to) && !(to.closest && to.closest("#ksPairSlot")))
        closeMenu(false);
    });
    return menuEl;
  }
  function placeMenu() {
    const chip = chipEl();
    if (chip && MENU && menuEl && window.Panes && Panes.placePop)
      Panes.placePop(chip, menuEl, { align: "start" });
  }
  function openMenu() {
    const chip = chipEl();
    if (!chip) return;
    const m = menuNode();
    MENU = true;
    m.innerHTML = menuHtml();
    m.hidden = false;
    placeMenu();
    chip.setAttribute("aria-expanded", "true");
    // the first state to compare with, not the Diff on write switch above them, so Enter picks a state as before
    const first = m.querySelector(".kp-item:not(.kp-auto)") || m.querySelector(".kp-item");
    if (first) first.focus();
  }
  function closeMenu(refocus) {
    const had = !!(menuEl && !menuEl.hidden && menuEl.contains(document.activeElement));
    if (menuEl) { menuEl.hidden = true; menuEl.innerHTML = ""; }
    MENU = false;
    const chip = chipEl();
    if (chip) chip.setAttribute("aria-expanded", "false");
    if (refocus && had && chip) chip.focus();
    return had;
  }
  // Right after the steps nav (statebar.js) or the version crumb, made once; hidden with no target.
  function slotEl() {
    let slot = document.getElementById("ksPairSlot");
    if (slot) return slot;
    const header = document.querySelector("header");
    if (!header) return null;
    slot = document.createElement("span");
    slot.id = "ksPairSlot";
    slot.className = "sb-pair";
    slot.setAttribute("role", "group");
    slot.setAttribute("aria-label", "compare with a state");
    const after = document.getElementById("ksStepsNav") || document.getElementById("ksCrumb");
    if (after && after.parentNode === header) after.after(slot); else header.appendChild(slot);
    return slot;
  }
  function paintChip() {
    const slot = TARGET ? slotEl() : document.getElementById("ksPairSlot");
    if (!slot) { if (MENU) closeMenu(false); return; }
    slot.hidden = !TARGET;
    const h = TARGET ? chipHtml() : "";
    if (slot.innerHTML !== h) {
      const a = slot.contains(document.activeElement) ? document.activeElement : null;
      slot.innerHTML = h;
      // A repaint swaps the controls: the open menu follows the new chip, and the keyboard stays on the control it was
      // on, or rests here when that control is gone.
      if (MENU) placeMenu();
      if (a && a !== slot) {
        const same = slot.querySelector(`[data-kp="${a.dataset.kp}"]${a.dataset.m ? `[data-m="${a.dataset.m}"]` : ""}`);
        if (same) same.focus(); else KFocus.rest(slot);
      }
    }
  }

  document.addEventListener("click", (e) => {
    const t = e.target && e.target.closest
      ? e.target.closest("#ksPairSlot [data-kp], #ksPairMenu [data-kp]") : null;
    if (!t) { if (MENU) closeMenu(false); return; }
    const k = t.dataset.kp;
    if (k === "menu") { if (MENU) closeMenu(true); else openMenu(); }
    else if (k === "pick") {
      // the keyboard stays on the chip after a pick
      const had = closeMenu(false);
      set(t.dataset.v, t.dataset.l);
      if (had && chipEl()) chipEl().focus();
    }
    else if (k === "look") {
      closeMenu(true);
      if (window.KSubject && TARGET) KSubject.navigate({ file: TARGET, look: t.dataset.v });
    }
    else if (k === "reset") {
      closeMenu(true);
      if (window.AppLive && AppLive.resetTo && TARGET)
        AppLive.resetTo(TARGET, t.dataset.v, t.dataset.l || null);
    }
    else if (k === "history") {
      closeMenu(true);
      if (window.AppLive && AppLive.revealPane) AppLive.revealPane("history", true);
    }
    else if (k === "auto") {
      // the menu stays open on the item, which now says the new state (the setting's listener below fires)
      if (window.KSettings) KSettings.set("src.autoDiff", !autoDiff());
      if (MENU && menuEl) { menuEl.innerHTML = menuHtml(); menuEl.querySelector('[data-kp="auto"]')?.focus(); }
    }
    else if (k === "clear") clear();
    else if (k === "mode") setMode(t.dataset.m);
  });
  // Esc on the compare controls (no menu open) ends the compare, as unticking does, in one press: on the window,
  // before tooltips.js would spend it closing the chip's focus tip. The keyboard stays on the chip.
  window.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || MENU || !get().b) return;
    const a = document.activeElement;
    if (!(a && a.closest && a.closest("#ksPairSlot"))) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (window.KTooltips && KTooltips.hide) KTooltips.hide();
    clear();
    if (chipEl()) chipEl().focus();
  }, true);
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || !MENU) return;
    const a = document.activeElement;
    // Only while the keyboard is in the menu or on its chip: a palette or dialog over it keeps its own Esc.
    if ((menuEl && menuEl.contains(a)) || (a && a.closest && a.closest("#ksPairSlot"))) {
      e.preventDefault(); e.stopImmediatePropagation(); closeMenu(true);
    } else closeMenu(false);
  }, true);
  // The menu closes first and hands focus to its chip, the opener the palette's Esc returns to.
  document.addEventListener("kscope:palette-open", () => { if (MENU) closeMenu(true); });
  // the target and look mode follow the subject; a new target has its own B
  document.addEventListener("kscope:subject", (e) => {
    const d = e && e.detail;
    if (!d || d.phase === "prepare") return;
    // a visitor's preview has no saved states of its own to compare with, so there the compare takes no kernel, and
    // its chip, the steps menu's item and the palette's offer nothing (hiding the chip
    // alone left a compare that the menu could start and nothing could end)
    const target = window.Panes && Panes.preview && Panes.preview() ? null : d.file || null;
    const look = d.look || null;
    // Learned while on screen (a look hides it).
    if (!look) {
      const A = window.AppLive;
      const w = A && A.workingVersion ? A.workingVersion() : null;
      if (target === TARGET && w && w !== WORKV && WORKV && WORK_SETTLED) PREVIOUS = WORKV;
      if (w || target !== TARGET) { if (target !== TARGET) WORK_SETTLED = false; WORKV = w; }
    }
    if (target !== TARGET) { PREVIOUS = null; SOURCE_BEFORE = null; TARGET = target; restore(target); LOOKV = look; closeMenu(false); fire(); return; }
    if (look !== LOOKV) { LOOKV = look; if (!look) NOB = null; fire(); }
  });
  document.addEventListener("kscope:working", (e) => {
    const d = e && e.detail;
    const v = d && (d.state || d.version_id || d.vid || d.working) || null;
    if (d?.file && d.file !== TARGET) return;
    if (v !== WORKV) { if (WORKV && WORK_SETTLED) PREVIOUS = WORKV; WORKV = v; fire(); }
    if (v) WORK_SETTLED = true;
  });
  // A new catalog can lengthen a name (vname.js).
  document.addEventListener("kscope:vnames", () => { paintChip(); refreshMenu(); });
  // A star or rename while open: items follow, and the item that had the keyboard gets it back.
  document.addEventListener("kscope:bookmarks", () => {
    paintChip();                      // a picked bookmark's name, on the chip
    refreshMenu();
  });
  // A pin or an Unpin while the menu is open: its reference row follows (refVid), once the reference pane has taken
  // the answer it announces (refcompare.js pinVersion announces first)
  window.addEventListener("kernelscope:ref-changed", () => setTimeout(refreshMenu, 0));
  // an open menu's rows painted again, the keyboard kept on its item
  function refreshMenu() {
    if (!(MENU && menuEl && !menuEl.hidden)) return;
    const a = document.activeElement;
    const had = a && menuEl.contains(a) && a.dataset ? [a.dataset.kp, a.dataset.v] : null;
    menuEl.innerHTML = menuHtml();
    placeMenu();
    if (!had) return;
    const items = [...menuEl.querySelectorAll(".kp-item")];
    const n = items.find((x) => x.dataset.kp === had[0] && x.dataset.v === had[1]) || items[0];
    if (n) n.focus();
  }

  // Turning diff on write off forgets the source kept before a write, so turning it on again shows no
  // "previous write" from before the writes it was off for (the next write is B again)
  if (window.KSettings) KSettings.on("src.autoDiff", () => { if (!autoDiff()) SOURCE_BEFORE = null; fire(); });
  window.KPair = { get, set, clear, setMode, runAt, face,
    beforeWrite: (files) => {
      if (!autoDiff() || LOOKV || !files) return;
      SOURCE_BEFORE = { files: Object.assign({}, files), id: "before-write-" + (++WRITE_SEQ) };
      PREVIOUS = workingVid(); fire();
    },
    sourcePair: () => {
      const p = get();
      return !B && !LOOKV && autoDiff() && SOURCE_BEFORE
        ? Object.assign({}, p, { b: SOURCE_BEFORE.id, source: SOURCE_BEFORE.files, label: "previous write" }) : p;
    },
                   // the target's saved states, newest first, as the menu lists them (benchpair.js's picker)
                   states: versions,
                   // Ctrl+K and the steps menu's "Compare with a state…".
                   pick: () => { if (!MENU) openMenu(); },
                   // The page learned the true working state (a cold look).
                   refresh: () => { if (LOOKV && !B) fire(); },
                   canPick: () => !!TARGET,
                   // for tests: the chip's model
                   _chipHtml: chipHtml, _menuHtml: menuHtml };
})();
