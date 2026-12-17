"use strict";
// window.KHelpTips: the tooltip tiers (docs/SETTINGS.md "Help tips"). A title is info (always shown) unless its
// element has data-tip="help": help tips show only while ui.helpTips is on. data-tip="row" marks a listing row's own
// tip, shown only while ui.rowTips is on, and data-tip="cut" a title that spells out cut-off text, shown only while the
// text is cut. Rides tooltips.js's hooks: skip() applies the tiers, and decorate() adds a one-click "Hide basic help
// tips" footer until one was read this session.
// It sets body.ks-nohelp (hiding .ks-helptext) and toasts an Undo. Above both tiers, ui.tooltips (KTooltips.setMode:
// "ask", "fade", "on" or "off") is the master switch, its door the header pill #ksTipsBtn (pill(), which the welcome
// dialog's copy of the pill uses too). The header pill opens the Tooltips box (#ksTipsBox, fillBox()): the mode, the
// fade wait (ui.tipFadeS, KTooltips.setFade), the switches for basic help tips, the Inline SASS cards
// (ui.inlineSassTips, read by inlineatlas.js and srcide.js), row tips and the speed gate (ui.tipIntent), and how soon
// a tip opens (ui.tipOpenMs, ui.tipWarmMs, ui.tipSlowPxS, ui.tipRestMs, KTooltips.setTiming).
(function () {
  const KT = window.KTooltips, KS = window.KSettings;
  if (!KT || !KS || !KS.spec("ui.helpTips")) return;
  const ID = "ui.helpTips";
  const ROWS = "ui.rowTips";
  const SEEN_KEY = "ks:helptips:footerSeen";
  const FOOTER_SEEN_MS = 1500;
  const NOTE_MS = 9000;

  const tierOf = (el) => (el && el.getAttribute("data-tip")) || "";
  const isHelp = (el) => tierOf(el) === "help";
  const isOn = () => KS.get(ID) !== false;
  const rowsOn = () => KS.get(ROWS) === true;
  // A line clamp cuts below the box, an ellipsis beside it. A label inside can be cut while the box itself fits (the
  // plan line's elapsed.js wait label shrinks in its row), so every element inside must fit too. An inline element
  // has no box of its own to cut it, and Firefox gives one a scrollWidth beside a clientWidth of 0, so it counts as
  // fitting.
  const fits1 = (el) => getComputedStyle(el).display === "inline" ||
    (el.scrollWidth <= el.clientWidth + 1 && el.scrollHeight <= el.clientHeight + 1);
  const fits = (el) => fits1(el) && Array.prototype.every.call(el.querySelectorAll("*"), fits1);
  // sessionStorage, else the page itself where storage throws, so the footer still stops.
  let seenHere = false;
  const seen = () => {
    if (seenHere) return true;
    try { return !!sessionStorage.getItem(SEEN_KEY); } catch (e) { return false; }
  };
  const markSeen = () => { try { sessionStorage.setItem(SEEN_KEY, "1"); } catch (e) { seenHere = true; } };

  // ---------------------------------------------------------------- tiers
  // An icon in a pane's row has no word on its face (it says its data-word only in the drawer, toolbar.css), so
  // its help tip is its name and shows with basic help tips off too.
  const bareIcon = (el) => el.hasAttribute("data-word") && !el.closest(".tb-drawer");
  KT.skip = (el) => {
    const t = tierOf(el);
    return t === "help" ? !isOn() && !bareIcon(el) : t === "row" ? !rowsOn() : t === "cut" ? fits(el) : false;
  };

  // ------------------------------------------------------ a toggle's state
  // A toggle in the Source or SASS pane's header or drawer ends its tip with its state, because
  // a filled dot or a tint says on or off only to someone who already knows the control's two looks. A checkbox (or
  // the label around it) and a button with aria-pressed are toggles; a control whose face says its state in words
  // (the jump button, the build loop) writes its own tip.
  function stateOf(el) {
    if (!el.closest || !el.closest("#srcPane, #sassPane") || !el.closest("h2, .tb-drawer")) return "";
    if (el.dataset.tipState === "own") return "";   // its own tip says its state (the auto-build switch)
    const box = el.matches("input[type=checkbox]") ? el
      : el.matches("label") ? el.querySelector("input[type=checkbox]") : null;
    const on = box ? box.checked : { true: true, false: false }[el.getAttribute("aria-pressed")];
    return on == null ? "" : on ? "Now on." : "Now off.";
  }

  // ------------------------------------------------------ one-click footer
  let seenTimer = 0, openEl = null;
  KT.decorate = (tip, el) => {
    clearTimeout(seenTimer);
    openEl = el;                          // the tip now on screen belongs to it
    const state = stateOf(el);
    if (state) tip.append((/[.!?]$/.test(tip.textContent) ? " " : ". ") + state);
    if (!isHelp(el) || !isOn() || seen()) return;   // off: only a bare icon's tip shows, and it needs no footer
    const foot = document.createElement("div");
    foot.className = "kt-foot";
    const b = document.createElement("button");
    b.type = "button";
    b.className = "kt-foot-btn";
    b.textContent = "Hide basic help tips";
    // A focus change closes the tip, so the button must not take focus; keyboards have the same switch elsewhere.
    b.tabIndex = -1;
    b.addEventListener("mousedown", (e) => e.preventDefault());
    b.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); turnOff(); });
    foot.appendChild(b);
    tip.appendChild(foot);
    // Only the button takes the pointer: a layout-bar card opens over the pane headers, and a move down onto their
    // controls must reach them.
    tip.dataset.through = "true";
    foot.addEventListener("pointerenter", markSeen);
    // The next tip rebuilds the content, disconnecting this footer.
    seenTimer = setTimeout(() => { if (foot.isConnected && !tip.hidden) markSeen(); }, FOOTER_SEEN_MS);
  };

  function turnOff() {
    markSeen();
    KS.set(ID, false, "tip");
    if (KT.hide) KT.hide();
    toast();
  }

  // Fixed at the bottom, so nothing moves.
  let note = null, noteTimer = 0;
  function arm() { clearTimeout(noteTimer); noteTimer = setTimeout(dismiss, NOTE_MS); }
  function dismiss() { clearTimeout(noteTimer); if (note) note.hidden = true; }
  function toast() {
    if (!note) {
      note = document.createElement("div");
      note.className = "kht-note";
      note.id = "khtNote";
      note.setAttribute("role", "status");
      note.innerHTML =
        '<span class="kht-note-txt">Basic help tips off. Enable in ' +
        '<button type="button" class="kht-link" data-act="settings">Settings › Appearance</button>.</span>' +
        '<button type="button" class="kht-btn" data-act="undo">Undo</button>' +
        '<button type="button" class="kht-x" data-act="close" aria-label="Dismiss">✕</button>';
      note.addEventListener("click", (e) => {
        const act = e.target.closest("[data-act]");
        if (!act) return;
        dismiss();
        if (act.dataset.act === "undo") KS.set(ID, true, "undo");
        else if (act.dataset.act === "settings" && window.KSettingsDialog)
          KSettingsDialog.open("appearance", { focus: ID });
      });
      // the pointer or the keyboard on it holds it open
      note.addEventListener("pointerenter", () => clearTimeout(noteTimer));
      note.addEventListener("pointerleave", () => { if (!note.contains(document.activeElement)) arm(); });
      note.addEventListener("focusin", () => clearTimeout(noteTimer));
      note.addEventListener("focusout", (e) => { if (!note.contains(e.relatedTarget) && !note.matches(":hover")) arm(); });
      document.body.appendChild(note);
    }
    note.hidden = false;
    arm();
  }

  // ------------------------------------------------------- the master switch
  // The pill's name stays "Tooltips"; aria-pressed carries the state (mixed for "?", true for fade and on, false), and
  // settings.css tints them yellow, green and red; the state word tells fade from on. One listener redraws every pill
  // on the page (the header's, the welcome dialog's copy), so a pill taken off the page holds nothing.
  // The header's pill names its box (aria-controls="ksTipsBox") and a click opens it, through
  // chrome.js's header popover, so a press elsewhere, Escape or a Tab out closes it. A pill with no box (the welcome
  // dialog's copy), or the header's on a page without chrome.js, steps ? (ask) -> fade -> on -> off -> ? instead.
  const MASTER = "ui.tooltips", MODES = ["ask", "fade", "on", "off"];
  const ico = (n) => (window.KIcons && KIcons.svg ? KIcons.svg(n, { size: 14 }) : "");
  function sync(btn, m) {
    btn.setAttribute("aria-pressed", m === "ask" ? "mixed" : String(m !== "off"));
    btn.innerHTML = ico(m === "ask" ? "tipsAsk" : m === "off" ? "tipsOff" : "tips") +
      '<span class="kts-txt"><span class="kts-long">Tooltips</span><span class="kts-short">Tips</span></span>' +
      '<span class="kts-state">' + (m === "ask" ? "?" : m) + "</span>";
  }
  // fn once the page's scripts have run: chrome.js loads after this file
  const whenParsed = (fn) => document.readyState === "loading"
    ? document.addEventListener("DOMContentLoaded", fn, { once: true }) : fn();
  function pill(btn) {
    if (!btn || btn._kts) return;
    btn._kts = true;
    if (btn.dataset) btn.dataset.setting = MASTER;
    sync(btn, KS.get(MASTER));
    btn.hidden = false;
    const next = () => MODES[(MODES.indexOf(KS.get(MASTER)) + 1) % MODES.length];
    const steps = () => btn.addEventListener("click", () => KS.set(MASTER, next(), "header"));
    const box = document.getElementById(btn.getAttribute("aria-controls") || "");
    if (!box) { steps(); return; }
    whenParsed(() => {
      // a keyboard open puts the focus on the mode in use, where the arrow keys pick another
      const pop = window.KChrome && KChrome.pop &&
        KChrome.pop(btn, box, { align: "start", focus: "input[name=ktsMode]:checked" });
      if (!pop) { steps(); return; }
      fillBox(box);
      // The popover closes on a Tab out of the box only. Shift+Tab from the first mode lands on the pill, so a Tab
      // from the pill to anywhere but the box closes it too, or it stayed open behind the focus.
      btn.addEventListener("keydown", (e) => {
        if (e.key !== "Tab") return;
        requestAnimationFrame(() => {
          const a = document.activeElement;
          if (pop.isOpen() && a && a !== document.body && !box.contains(a) && a !== btn) pop.close();
        });
      });
    });
  }

  // ------------------------------------------------------------ the box
  // Every tooltip setting in one small box beside the pill: the mode, On first, each with a line on
  // what it does, how long a "?" or a fading tip waits before it fades (only those two modes fade, so the wait is
  // greyed out in the others), the switches for basic help tips (moved here from the "?" menu), the Inline SASS
  // cards, row tips and the speed gate, and how soon a tip opens (the speed gate's two numbers are greyed out while it
  // is off). Every row but a mode's, whose line says it, tells what it does on hover (KSettings.tipOf, a basic help
  // tip). Each control writes its setting, and a change from anywhere else (Settings, the palette, another tab) shows
  // in it.
  const FADE = "ui.tipFadeS", INTENT = "ui.tipIntent";
  const BOX_MODES = ["on", "ask", "fade", "off"];
  // tooltips.js KTooltips.setTiming's names for the settings of how soon a tip opens
  const TIMING = { openMs: "ui.tipOpenMs", warmMs: "ui.tipWarmMs", slowPxS: "ui.tipSlowPxS", restMs: "ui.tipRestMs" };
  const SAY = {
    ask: "A small ? shows by the pointer first. Move onto it for the tip.",
    fade: "Tips open as in On, then fade unless the pointer moves onto them.",
    on: "Tips open and stay while the pointer rests on what they explain.",
    off: "No tips or hover cards. Clicks and highlights still work.",
  };
  const tipped = (el, id) => {
    const t = KS.tipOf ? KS.tipOf(KS.spec(id)) : "";
    if (t) { el.title = t; el.dataset.tip = "help"; }
    return el;
  };
  function switchRow(id) {
    const el = document.createElement("label");
    el.className = "kht-toggle";
    el.innerHTML = '<input type="checkbox" role="switch" class="ks-switch"><span class="kht-toggle-txt"></span>';
    el.lastChild.textContent = KS.spec(id).label;
    KS.bind(id, el.firstChild);
    return tipped(el, id);
  }
  // A number setting as one line, "Fade after [1.5] s": its label's words, the field, and the unit its label puts in
  // brackets.
  function numberRow(id) {
    const spec = KS.spec(id);
    const [, words, unit] = /^(.*?)(?: \((.*)\))?$/.exec(spec.label);
    const row = document.createElement("label");
    row.className = "kts-numrow";
    row.innerHTML = '<span></span><input type="number" class="kts-num"><span></span>';
    row.children[0].textContent = words;
    row.children[2].textContent = unit || "";
    const field = row.children[1];
    Object.assign(field, { min: spec.min, max: spec.max, step: spec.step });
    field.setAttribute("aria-label", spec.label);
    // an emptied field keeps the value it had: Number("") is 0, which would store the minimum
    field.addEventListener("change", (e) => {
      if (field.value.trim() === "") { e.stopImmediatePropagation(); field.value = String(KS.get(id)); }
    });
    KS.bind(id, field);
    return tipped(row, id);
  }
  function fillBox(box) {
    const name = Object.fromEntries(KS.spec(MASTER).options.map((o) => [o.v, o.l]));
    box.innerHTML = '<fieldset class="kts-modes"><legend class="kts-head">Tooltips</legend></fieldset>';
    const modes = box.firstChild;
    for (const m of BOX_MODES) {
      const row = document.createElement("label");
      row.className = "kts-mode";
      row.innerHTML = '<input type="radio" name="ktsMode"><span class="kts-mode-name"></span>' +
        '<span class="kts-mode-say"></span>';
      row.firstChild.value = m;
      // each mode writes the pill's own setting, so it names that row as the pill does (docs/PAIR_LOOP.md "Settings")
      row.firstChild.dataset.setting = MASTER;
      row.children[1].textContent = name[m][0].toUpperCase() + name[m].slice(1);
      row.children[2].textContent = SAY[m];
      row.firstChild.addEventListener("change", () => KS.set(MASTER, m, "box"));
      modes.appendChild(row);
    }
    let wait = null;
    if (KS.spec(FADE)) {
      const row = modes.appendChild(numberRow(FADE));
      row.classList.add("kts-fade");
      wait = row.querySelector(".kts-num");
    }
    for (const id of [ID, "ui.inlineSassTips", ROWS, INTENT]) if (KS.spec(id)) box.appendChild(switchRow(id));
    const field = {};
    for (const id of Object.values(TIMING)) if (KS.spec(id)) field[id] = box.appendChild(numberRow(id)).querySelector(".kts-num");
    const paint = (m) => {
      for (const r of modes.querySelectorAll("input[type=radio]")) r.checked = r.value === m;
      if (wait) wait.disabled = m !== "ask" && m !== "fade";
    };
    KS.on(MASTER, paint);
    paint(KS.get(MASTER));
    // the speed gate's two numbers count only while it is on
    const gate = (v) => {
      for (const id of [TIMING.slowPxS, TIMING.restMs]) if (field[id]) field[id].disabled = v === false;
    };
    KS.on(INTENT, gate);
    gate(KS.get(INTENT));
  }

  if (KS.spec(MASTER)) {
    KS.on(MASTER, (m) => {
      if (KT.setMode) KT.setMode(m);
      for (const btn of document.querySelectorAll(".hdr-tips")) if (btn._kts) sync(btn, m);
    });
    if (KT.setMode) KT.setMode(KS.get(MASTER));
    document.querySelectorAll("#ksTipsBtn").forEach(pill);
  }
  // tips wait for a slow pointer (tooltips.js speed intent)
  if (KS.spec("ui.tipIntent") && KT.setIntent) {
    KS.on("ui.tipIntent", (v) => KT.setIntent(v !== false));
    KT.setIntent(KS.get("ui.tipIntent") !== false);
  }
  // how long a "?" or a fading tip waits before it fades
  if (KS.spec(FADE) && KT.setFade) {
    KS.on(FADE, (s) => KT.setFade(s));
    KT.setFade(KS.get(FADE));
  }
  // how soon a tip opens
  if (KT.setTiming) {
    const timing = () => KT.setTiming(Object.fromEntries(
      Object.entries(TIMING).map(([k, id]) => [k, KS.spec(id) ? KS.get(id) : undefined])));
    for (const id of Object.values(TIMING)) if (KS.spec(id)) KS.on(id, timing);
    timing();
  }

  // ------------------------------------------------------------ the effect
  function apply(v) {
    document.body.classList.toggle("ks-nohelp", v === false);
    if (v !== false) dismiss();
    // skip() only stops new ones.
    else if (isHelp(openEl) && KT.hide) KT.hide();
  }
  KS.on(ID, apply);
  apply(KS.get(ID));
  KS.on(ROWS, (v) => { if (v !== true && tierOf(openEl) === "row" && KT.hide) KT.hide(); });

  window.KHelpTips = { isOn, rowsOn, turnOff, pill, FOOTER_SEEN_MS, NOTE_MS, SEEN_KEY };
})();
