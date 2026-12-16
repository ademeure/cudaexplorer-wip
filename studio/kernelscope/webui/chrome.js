"use strict";
// window.KChrome: the page chrome's behaviour (docs/CHROME.md): header popovers (pop), user-movable floating boxes
// (float), copyText, the header's help/settings/palette doors, the build loop group's face (#edLoop; liveedit.js binds
// its controls) and the Execution tabs' ⋯ spill menu (outputpane.js paints the tabs; this hides what does not fit).
(function () {
  const $ = (id) => document.getElementById(id);
  const icon = (n, o) => (window.KIcons ? KIcons.svg(n, o) : "");
  const isMac = /Mac|iPhone|iPad/.test((navigator.platform || "") + " " + (navigator.userAgent || ""));

  // ------------------------------------------------------------- popovers
  const POPS = [];
  // Esc inside a modal dialog belongs to it, even with a header popover open behind it.
  const inDialog = (e) => !!(e.target && e.target.closest && e.target.closest("dialog[open]"));
  let lastKey = 0;                     // last keydown time: keyboard opens focus the first item
  document.addEventListener("keydown", () => { lastKey = Date.now(); }, true);

  // opts: {align, below, focus, onOpen(api), onClose(api), anchor() -> the element the popover hangs from and gives the focus
  // back to while `btn` is not on screen, or null for `btn` (the storage breakdown hangs from the account button where
  // the storage item is folded into the account box, wsdata.js and account.js)}
  function pop(btn, el, opts) {
    if (!btn || !el) return null;
    const o = opts || {};
    let open = false;
    btn.setAttribute("aria-expanded", "false");
    if (el.id) btn.setAttribute("aria-controls", el.id);
    const at = () => (o.anchor && o.anchor()) || btn;
    const api = {
      btn, el,
      isOpen: () => open,
      place() {
        if (!open || !window.Panes || !Panes.placePop) return;
        Panes.placePop(at(), el, { align: o.align || "end", below: o.below, gap: 6 });
      },
      open() {
        if (open) return;
        POPS.forEach((p) => { if (p !== api) p.close(); });
        open = true;
        el.hidden = false;
        btn.setAttribute("aria-expanded", "true");
        btn.classList.add("ks-open");
        try { if (o.onOpen) o.onOpen(api); } catch (e) { console.error("KChrome pop", e); }
        api.place();
        requestAnimationFrame(() => api.place());     // content that grew on open
        if (Date.now() - lastKey < 600) {
          // the first control on screen: one in a hidden part takes no focus (the account box's Breakdown before the
          // storage is measured)
          const first = [...el.querySelectorAll(o.focus || "[role=menuitem]:not([hidden]), select, button, input, a[href]")]
            .find((c) => c.getClientRects().length);
          if (first) first.focus({ preventScroll: true });
        }
      },
      close(refocus) {
        if (!open) return;
        open = false;
        el.hidden = true;
        btn.setAttribute("aria-expanded", "false");
        btn.classList.remove("ks-open");
        try { if (o.onClose) o.onClose(api); } catch (e) { console.error("KChrome pop", e); }
        const back = at();
        if (refocus && back.isConnected) back.focus({ preventScroll: true });
      },
      toggle() { if (open) api.close(); else api.open(); },
    };
    btn.addEventListener("click", (e) => { e.preventDefault(); api.toggle(); });
    // Tab past the last control (or Shift+Tab past the first, away from the button) closes it, as a press elsewhere
    // does: it stayed open behind the focus. Only Tab: a dialog that takes the focus (the palette) keeps it open.
    el.addEventListener("keydown", (e) => {
      if (e.key !== "Tab") return;
      requestAnimationFrame(() => {
        const a = document.activeElement;
        if (open && a && a !== document.body && !el.contains(a) && !btn.contains(a)) api.close();
      });
    });
    POPS.push(api);
    return api;
  }
  // a press anywhere else closes; the button's own click toggles
  document.addEventListener("pointerdown", (e) => {
    POPS.forEach((p) => {
      if (p.isOpen() && !p.el.contains(e.target) && !p.btn.contains(e.target)) p.close();
    });
  }, true);
  // Swallowed here, so it never also unpins a highlight or restores a maximised pane.
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || e.defaultPrevented || inDialog(e)) return;
    const p = POPS.filter((x) => x.isOpen()).pop();
    if (!p) return;
    e.preventDefault(); e.stopPropagation();
    p.close(p.el.contains(document.activeElement) || document.activeElement === p.btn);
  }, true);
  addEventListener("resize", () => POPS.forEach((p) => p.place()));

  // A box that floats over the page and the user moves (docs/CHROME.md "Floating boxes"). The handle drags it (pointer
  // capture; under 3 px is a click); the optional grip moves it by keys (16 px, Shift 64, Home back). Always fully on
  // screen, the height capped so content scrolls inside. A resize keeps the spot the box was put at, clamped, and returns
  // there when the window grows. opts.setting remembers only the user's own moves. keepAt(ctrl, y0) keeps a control at
  // screen y after the content changed.
  // opts: {handle, grip, setting, start(size) -> {left, top}, margin: 8, minVisible: 160, maxHeight() -> px, onMove(how, pos)}
  // returns {place, fit, keepAt -> drift px, moveTo (not remembered), reset, pos, stored, destroy}
  function float(el, opts) {
    const o = Object.assign({ margin: 8, minVisible: 160, step: 16, bigStep: 64 }, opts || {});
    const handle = o.handle || null, grip = o.grip || null, scroller = o.scroller || el;
    const S = o.setting && window.KSettings && KSettings.spec && KSettings.spec(o.setting)
      ? window.KSettings : null;
    const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), Math.max(lo, hi));
    // want: where it was put, so a window that grows back returns it there.
    let cur = null, want = null, drag = null, selfWrite = false, alive = true;
    el.classList.add("kf-float");
    if (handle) handle.classList.add("kf-handle");
    if (grip) grip.classList.add("kf-grip");

    function stored() {
      if (!S) return null;
      let v = null;
      try { v = S.get(o.setting); } catch (e) { return null; }
      return v && Number.isFinite(v.left) && Number.isFinite(v.top) ? { left: v.left, top: v.top } : null;
    }
    // Measured at the left margin: a width:auto fixed box at the right edge is squeezed, and clamping with that width keeps it squeezed.
    function natural(uncapped) {
      el.style.left = o.margin + "px"; el.style.right = "auto";
      if (uncapped) el.style.maxHeight = "";
      const r = el.getBoundingClientRect();
      return { width: r.width, height: r.height };
    }
    // the spot, clamped; the height capped at the bottom margin
    function apply(left, top) {
      const m = o.margin, w = natural(false).width;
      want = { left, top };
      const l = clamp(left, m, innerWidth - m - w);
      const t = clamp(top, m, innerHeight - m - o.minVisible);
      el.style.left = l + "px"; el.style.top = t + "px";
      el.style.right = "auto"; el.style.bottom = "auto";
      const cap = Math.max(0, innerHeight - m - t);
      el.style.maxHeight = Math.min(cap, o.maxHeight ? o.maxHeight() : Infinity) + "px";
      cur = { left: l, top: t };
      return cur;
    }
    // the start spot is asked with the box's natural size (no height cap)
    function startSpot() {
      const r = natural(true);
      const s = o.start ? o.start({ width: r.width, height: r.height }) : null;
      return s && Number.isFinite(s.left) && Number.isFinite(s.top) ? s
        : { left: (innerWidth - r.width) / 2, top: o.margin * 4 };
    }
    function place() { const p = stored() || startSpot(); return apply(p.left, p.top); }
    function fit() { return want ? apply(want.left, want.top) : place(); }
    function save() {
      if (!S || !cur) return;
      selfWrite = true;
      try { S.set(o.setting, { left: cur.left, top: cur.top }); } finally { selfWrite = false; }
    }
    // A page move: clamped, never remembered.
    function moveTo(left, top) { return apply(left, top); }
    // how: "drag", "keys" or "reset".
    function told(how) {
      try { if (o.onMove) o.onMove(how, cur && { left: cur.left, top: cur.top }); }
      catch (e) { console.error("KChrome float", e); }
    }
    function reset() {
      if (S) {
        selfWrite = true;
        try { S.reset(o.setting); } finally { selfWrite = false; }
      }
      const p = startSpot();
      apply(p.left, p.top);
      told("reset");
      return cur;
    }
    // dy < 0: the box moves up, then the inner scroll takes the rest. dy > 0: the inner scroll gives back first, so a
    // scrolled box never walks down under a still pointer. The rest is the drift.
    function keepAt(ctrl, y0) {
      fit();                                        // the content changed: re-cap first
      if (!ctrl || !ctrl.isConnected || !Number.isFinite(y0)) return 0;
      const at = () => ctrl.getBoundingClientRect().top;
      const byBox = (d) => { const t0 = cur.top; apply(want.left, cur.top + d); return cur.top - t0; };
      const byScroll = (d) => {
        const s0 = scroller.scrollTop, max = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
        scroller.scrollTop = clamp(s0 - d, 0, max);
        return s0 - scroller.scrollTop;
      };
      let dy = y0 - at();
      if (Math.abs(dy) >= 0.25) {
        if (dy < 0) { byBox(dy); dy = y0 - at(); if (Math.abs(dy) >= 0.25) byScroll(dy); }
        else { byScroll(dy); dy = y0 - at(); if (Math.abs(dy) >= 0.25) byBox(dy); }
      }
      // never leave it hidden under a sticky handle or past the bottom edge
      const r = ctrl.getBoundingClientRect(), sb = scroller.getBoundingClientRect();
      const hb = handle && scroller.contains(handle) ? handle.getBoundingClientRect().bottom : sb.top;
      const top = Math.max(sb.top, hb), bottom = sb.bottom;
      if (r.top < top) byScroll(top - r.top);
      else if (r.bottom > bottom && r.height <= bottom - top) byScroll(bottom - r.bottom);
      return at() - y0;
    }

    // ---- the drag
    const NOT_HANDLE = "button, a[href], input, select, textarea, label, [contenteditable]";
    function onDown(e) {
      if (e.button !== 0 || !e.isPrimary || drag) return;
      const t = e.target;
      if (t.closest && t.closest(NOT_HANDLE) && !(grip && grip.contains(t))) return;
      const r = el.getBoundingClientRect();
      drag = { id: e.pointerId, x0: e.clientX, y0: e.clientY, dx: e.clientX - r.left, dy: e.clientY - r.top, moved: false };
      try { handle.setPointerCapture(e.pointerId); } catch (err) { /* synthetic event */ }
      e.preventDefault();                          // no text selection, no scroll
    }
    function onMove(e) {
      if (!drag || e.pointerId !== drag.id) return;
      if (!drag.moved && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 3) return;
      if (!drag.moved) { drag.moved = true; el.classList.add("kf-drag"); }
      apply(e.clientX - drag.dx, e.clientY - drag.dy);
    }
    function onUp(e) {
      if (!drag || (e && e.pointerId !== drag.id)) return;
      const moved = drag.moved, id = drag.id;
      drag = null;
      el.classList.remove("kf-drag");
      try { if (handle.hasPointerCapture(id)) handle.releasePointerCapture(id); } catch (err) { /* gone */ }
      // Where the user let go is the spot, not the pointer's path past an edge.
      if (moved) { want = { left: cur.left, top: cur.top }; save(); told("drag"); }
    }
    function onDbl(e) {
      if (e.target.closest && e.target.closest(NOT_HANDLE) && !(grip && grip.contains(e.target))) return;
      reset();
    }
    function onGripKey(e) {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const d = e.shiftKey ? o.bigStep : o.step;
      const mv = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, -d], ArrowDown: [0, d] }[e.key];
      if (!mv && e.key !== "Home") return;
      e.preventDefault(); e.stopPropagation();     // the box's own keys never see it
      if (e.key === "Home") { reset(); return; }
      if (!cur) place();
      apply(cur.left + mv[0], cur.top + mv[1]);
      want = { left: cur.left, top: cur.top };
      save();
      told("keys");
    }
    if (handle) {
      handle.addEventListener("pointerdown", onDown);
      handle.addEventListener("pointermove", onMove);
      handle.addEventListener("pointerup", onUp);
      handle.addEventListener("pointercancel", onUp);
      handle.addEventListener("lostpointercapture", onUp);
      handle.addEventListener("dblclick", onDbl);
    }
    if (grip) grip.addEventListener("keydown", onGripKey);
    // a resize keeps the spot, clamped to the new window (see above)
    const onResize = () => { if (alive) fit(); };
    addEventListener("resize", onResize);
    // A reset from the settings dialog or another tab moves it now.
    const off = S ? S.on(o.setting, () => { if (!selfWrite && alive) place(); }) : null;
    function destroy() {
      alive = false;
      removeEventListener("resize", onResize);
      if (off) off();
      if (handle) {
        handle.removeEventListener("pointerdown", onDown);
        handle.removeEventListener("pointermove", onMove);
        handle.removeEventListener("pointerup", onUp);
        handle.removeEventListener("pointercancel", onUp);
        handle.removeEventListener("lostpointercapture", onUp);
        handle.removeEventListener("dblclick", onDbl);
      }
      if (grip) grip.removeEventListener("keydown", onGripKey);
      drag = null;
    }
    return { el, place, fit, keepAt, moveTo, reset, destroy, stored,
             pos: () => (cur ? { left: cur.left, top: cur.top } : null),
             dragging: () => !!(drag && drag.moved) };
  }

  // The async clipboard first, else a hidden textarea + execCommand. chrome.css reserves the longer word's width.
  function copyText(text, btn) {
    const done = (ok) => {
      if (!btn) return;
      if (btn.dataset.kfLabel == null) btn.dataset.kfLabel = btn.textContent;
      btn.textContent = ok ? "copied" : "failed";
      btn.classList.toggle("kf-copied", ok);
      btn.classList.toggle("kf-copyfail", !ok);
      clearTimeout(btn._kfTimer);
      btn._kfTimer = setTimeout(() => {
        btn.textContent = btn.dataset.kfLabel;
        btn.classList.remove("kf-copied", "kf-copyfail");
      }, 1400);
    };
    const legacy = () => {
      const was = document.activeElement, ta = document.createElement("textarea");
      ta.value = text; ta.setAttribute("readonly", "");
      ta.style.position = "fixed"; ta.style.opacity = "0"; ta.style.top = "0";
      // inside an open modal, beside the button: everything outside it is inert and cannot be selected
      ((btn && btn.closest && btn.closest("dialog[open]")) || document.body).appendChild(ta);
      ta.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      ta.remove();
      if (was && was.focus) was.focus({ preventScroll: true });
      return ok;
    };
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        return navigator.clipboard.writeText(text).then(() => { done(true); return true; },
          () => { const ok = legacy(); done(ok); return ok; });
      }
    } catch (e) { /* fall through */ }
    const ok = legacy();
    done(ok);
    return Promise.resolve(ok);
  }

  // checkVisibility drops the rows of a closed <details> (a pane's layout menu), which keep their boxes but take no focus
  const tabStops = (root) => [...root.querySelectorAll("a[href], button, input, select, textarea, summary, [tabindex]")]
    .filter((t) => t.tabIndex >= 0 && !t.disabled && t.getClientRects().length && getComputedStyle(t).visibility === "visible" &&
      (!t.checkVisibility || t.checkVisibility()));
  // Arrow keys walk a menu's items. A menu placed at the page's end (opener: the button that opened it, or a function
  // that returns it) also takes Tab as if it sat right after that button, or the keyboard fell to <body> with the menu
  // still open: Tab past its last control goes to the first control after the button, Shift+Tab past its first goes
  // back to the button, and close() runs. With columns, Up and Down stay in one column and Left and Right cross.
  // Source has more folds than unfolds, so Right from the last fold goes to the last unfold.
  function menuKeys(menu, opener, close, columnSelector) {
    menu.addEventListener("keydown", (e) => {
      if (e.key === "Tab" && opener && !e.defaultPrevented) {
        const btn = typeof opener === "function" ? opener() : opener, own = tabStops(menu);
        if (!btn || !own.length || e.target !== (e.shiftKey ? own[0] : own[own.length - 1])) return;
        const to = e.shiftKey ? btn : tabStops(document).find((t) => !menu.contains(t) && !btn.contains(t) &&
          (btn.compareDocumentPosition(t) & Node.DOCUMENT_POSITION_FOLLOWING));
        if (!to) return;
        e.preventDefault();
        to.focus();
        if (close) close();
        return;
      }
      const column = columnSelector && e.target.closest(columnSelector);
      const across = column && (e.key === "ArrowLeft" || e.key === "ArrowRight");
      if (!across && !["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
      const rows = (root) => [...root.querySelectorAll("[role=menuitem], [role=menuitemcheckbox]")]
        .filter((x) => !x.hidden && x.offsetParent !== null);
      const items = rows(column || menu);
      if (!items.length) return;
      const at = items.indexOf(document.activeElement);
      if (across) {
        const next = e.key === "ArrowLeft" ? column.previousElementSibling : column.nextElementSibling;
        const other = next && rows(next);
        if (other && other.length && at >= 0) other[Math.min(at, other.length - 1)].focus();
        e.preventDefault();
        return;
      }
      const n = e.key === "Home" ? 0 : e.key === "End" ? items.length - 1
        : (at + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items[n].focus();
      e.preventDefault();
    });
  }

  // Fold and Unfold share one button to save room in both headers. The two columns put both sets of choices
  // one click away. The menu lives on the body so the header cannot clip it, and follows
  // the same button when toolbar.js moves the slot into the drawer.
  function foldMenu(slot, id, title, fold, unfold, run) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tb-icon";
    // data-word: what the icon says in the drawer, where a narrow pane moves it (toolbar.css)
    btn.dataset.word = "Fold or unfold";
    btn.dataset.tip = "help";
    btn.setAttribute("aria-haspopup", "menu");
    btn.setAttribute("aria-label", btn.dataset.word);
    btn.title = title;
    btn.innerHTML = icon("unfoldAll", { size: 13 });
    slot.appendChild(btn);

    const menu = document.createElement("div");
    menu.id = id;
    menu.className = "ks-pop ks-menu tb-fold-menu";
    menu.setAttribute("role", "menu");
    menu.setAttribute("aria-label", btn.dataset.word);
    menu.hidden = true;
    for (const [label, rows] of [["Fold", fold], ["Unfold", unfold]]) {
      const column = document.createElement("div");
      column.setAttribute("role", "group");
      column.setAttribute("aria-label", label);
      column.innerHTML = `<strong>${label}</strong>`;
      for (const { key, text, tip } of rows) {
        const item = document.createElement("button");
        item.type = "button";
        item.className = "ks-mi";
        item.setAttribute("role", "menuitem");
        item.dataset.fold = key;
        item.textContent = text;
        if (tip) item.title = tip;
        column.appendChild(item);
      }
      menu.appendChild(column);
    }
    document.body.appendChild(menu);
    const popup = pop(btn, menu, {
      align: "center", below: true,
      onOpen: () => menu.querySelector("button").focus({ preventScroll: true }),
    });
    menuKeys(menu, btn, () => popup.close(), "[role=group]");
    menu.addEventListener("click", (e) => {
      const item = e.target.closest("[data-fold]");
      if (!item) return;
      popup.close(true);
      run(item.dataset.fold);
    });
    return popup;
  }

  // --------------------------------------------------------------- header
  function kbdFace(key) { return isMac ? "⌘" + key : "Ctrl " + key; }

  function cmdkReady() { return !!(window.KCmdk && typeof KCmdk.open === "function"); }
  function syncCmdk() {
    const on = cmdkReady();
    const b = $("ksCmdkBtn"), mi = $("ksHelpCmdk");
    if (b) b.hidden = !on;
    if (mi) mi.hidden = !on;
  }

  function header() {
    const head = document.querySelector("body > header");
    if (!head) return;
    // DOM order is visual order (the brand, then the crumb, whose first segment is the kernel search, its steps nav,
    // the compare chip, + New), so Tab walks the header as it reads. Any module may mount first: + New goes after the
    // last of the crumb's group that is there (catalog.js places it by the same rule). Putting it straight after the
    // crumb put it between the crumb and a steps nav statebar.js had already painted, and the header's order then hung
    // on which script ran first (test_catalog_ui and test_version_names_ui, 27 reds).
    const newBtn = $("ksNewBtn");
    const group = ["ksPairSlot", "ksStepsNav", "ksCrumb"].map($).find((e) => e && e.parentNode === head);
    if (newBtn && group && newBtn.parentNode === head && group.nextElementSibling !== newBtn)
      group.after(newBtn);
    const help = $("ksHelpBtn"), gear = $("ksSettingsBtn"), menu = $("ksHelpMenu");
    if (help && !help.firstChild) {
      // A bare bold ? in a ring: the thin circle-help drawing read as a spinner at 16 px.
      help.innerHTML = '<span class="hdr-q" aria-hidden="true">?</span>';
      if (!help.title) help.title = "Help & shortcuts";
    }
    if (gear && !gear.firstChild) gear.innerHTML = icon("gear", { size: 16 });
    // The key for this OS ("Ctrl+," or "⌘,"); the markup's "Ctrl/⌘+," read as two keys.
    if (gear) { gear.title = "Settings (" + (isMac ? "⌘," : "Ctrl+,") + ")"; gear.setAttribute("aria-label", gear.title); }
    if (menu) {
      menu.querySelectorAll(".ks-mi[data-ico]").forEach((mi) => {
        if (!mi.querySelector(".ki")) mi.insertAdjacentHTML("afterbegin", icon(mi.dataset.ico, { size: 15 }));
      });
      menu.querySelectorAll("a.ks-mi[target=_blank]").forEach((a) => {
        if (!a.querySelector(".ki-external")) a.insertAdjacentHTML("beforeend", icon("external", { size: 12, cls: "ks-mi-ext" }));
      });
      const key = $("ksHelpCmdkKey");
      if (key) key.textContent = kbdFace("K");
      menuKeys(menu);
      const hp = pop(help, menu, { align: "end", onOpen: syncCmdk });
      // Close with focus back on the ? first, so a dialog the row opens has a real opener to return to, and a link row
      // (a page in a new tab) leaves the keyboard on the ? rather than on the page body.
      const done = (fn) => () => { if (hp) hp.close(true); try { fn(); } catch (e) { console.error(e); } };
      const on = (id, fn) => { const b = $(id); if (b) b.addEventListener("click", done(fn)); };
      on("ksHelpCmdk", () => { if (cmdkReady()) KCmdk.open(); });
      on("ksHelpKeys", () => { if (window.SrcIde && SrcIde.showShortcuts) SrcIde.showShortcuts(); });
      on("ksHelpEditorCmds", () => {
        const ed = window.SrcView && SrcView._editor && SrcView._editor();
        if (ed) { ed.focus(); ed.trigger("help", "editor.action.quickCommand", null); }
      });
      menu.querySelectorAll("a.ks-mi").forEach((a) => a.addEventListener("click", done(() => {})));
    }
    const ck = $("ksCmdkBtn");
    if (ck) {
      // The command icon gives the keycaps a visible action.
      ck.innerHTML = '<span class="ks-cmdk-word">' + icon("command", { size: 14 }) + '</span>' + (isMac
        ? '<kbd class="ks-kbd">⌘</kbd><kbd class="ks-kbd">K</kbd>'
        : '<kbd class="ks-kbd">Ctrl</kbd><kbd class="ks-kbd">K</kbd>');
      // One short sentence (test_helptips_ui).
      ck.title = "Command palette (" + kbdFace("K") + "): actions, panes, settings";
      ck.dataset.tip = "help";
      ck.addEventListener("click", () => { if (cmdkReady()) KCmdk.open(); });
    }
    syncCmdk();
    // Follows the reader's text size only: async badge or subject text must not change the row count and move the editors.
    // The UI scale moves the whole header and its @media breakpoints (uisize.js), so the break moves with it; a larger
    // chrome text widens it further.
    const sizeHeader = () => {
      const K = window.KSettings;
      const scale = K ? K.get("ui.scale") / 100 * Math.max(1, K.get("ui.chromeScale") / 100) : 1;
      // 1260: the two-row band's top (chrome.css), where a compare beside a long badge last fits one line
      head.classList.toggle("ks-header-rows", innerWidth > 700 && innerWidth <= 1260 * scale);
      head.classList.toggle("ks-header-compact", innerWidth > 700 && innerWidth <= 2000 * scale);
      head.classList.toggle("ks-header-narrow", innerWidth > 700 && innerWidth <= 900 * scale);
      fitRow();
    };
    // The header draws every word, "CUDA Explorer", "Tooltips" and "+ new kernel" included (they give way only
    // when the line truly lacks room, the title last), and gives up its least needed ones one step at a
    // time (chrome.css data-tight: 1 the GPU chip's where word, 2 the Tooltips pill's state, 3 "new kernel" beside its
    // +, 4 the pill's name, 5 the brand's name) only while a crumb name is squeezed. The two-row header starts at step
    // 2, because the GPU chip is on its second row and the crumb on its first. A name is squeezed when it is narrower
    // than it draws with room, which is its whole text, or its own cap (.ks-crumb-seg max-width) when the text is
    // longer. A name its cap cuts at any width does not count, because no word given up shows more of it. It is
    // measured from the full look at every resize, size or header change, before the frame paints, so it follows the
    // real room: the window, the text size, the subject's names and the chips' words. (A fixed 1261-1439 px band left
    // 110 px empty at its top and still cut a name at 1440 or at a larger text.)
    // A box any narrower than its text is cut: Chromium draws the ellipsis for a 0.03 px shortfall, which scrollWidth and
    // clientWidth (whole pixels) do not show.
    const squeezed = (b) => {
      const w = b.getBoundingClientRect().width;
      if (!w) return false;
      const cs = getComputedStyle(b), r = document.createRange();
      r.selectNodeContents(b);
      const pads = ["paddingLeft", "paddingRight", "borderLeftWidth", "borderRightWidth"]
        .reduce((a, k) => a + (parseFloat(cs[k]) || 0), 0);
      const need = r.getBoundingClientRect().width + pads, cap = parseFloat(cs.maxWidth) || Infinity;
      return need <= cap ? w + 0.005 < need : w + 0.5 < cap;
    };
    const crumbCut = () => [...head.querySelectorAll("#ksCrumb > .ks-crumb-seg")].some(squeezed);
    // While a face is still on its way (the crumb before the serve names the subject and its working version, the GPU
    // chip's "probing…"), the row keeps the words it has, so a load changes them once, when the faces land, rather than
    // at each step (Tips ON, then Tips, then Tips ON again when the chip named its GPU).
    const landing = () => !!head.querySelector("#ksCrumb[data-settling], #bndChip.bnd-off:not(:has(.bnd-name))");
    // A hang chip (app_source.js renderDeadlockBadge, renderLivelockBadge) on a two-row header opens the second row
    // when that row has room for it, so the first row, the crumb's, is the same with or without it. Where the second
    // row has no room (a narrow window whose GPU chip names its GPU), the chip stays beside the crumb,
    // which takes the room first. Measured, never guessed: the header must keep its height with the chip there.
    const placeHang = () => {
      head.classList.remove("ks-hang-row2");
      if (!head.classList.contains("ks-header-rows") || !head.querySelector(":scope > :is(#dlbadge, #llbadge)")) return;
      const h0 = head.offsetHeight;
      head.classList.add("ks-hang-row2");
      if (head.offsetHeight > h0) head.classList.remove("ks-hang-row2");
    };
    // The hang chip is placed before the words are fitted, so a chip bound for the second row never squeezes the crumb
    // and costs the first row a word (the brand's name at 701 px). Placing it once is enough: on the two-row header
    // every step's word is on the first row, so no step frees room on the second.
    const TIGHT_STEPS = 5;
    const fitRow = () => {
      placeHang();
      if (innerWidth > 700 && landing()) return;
      if (head.dataset.tight) delete head.dataset.tight;
      if (innerWidth <= 700) return;        // a phone's header wraps, and its own rules pick its words
      const first = head.classList.contains("ks-header-rows") ? 2 : 1;
      for (let n = first; n <= TIGHT_STEPS && crumbCut(); n++) head.dataset.tight = String(n);
    };
    sizeHeader();
    addEventListener("resize", sizeHeader);
    // The chips come and go, the window and the scale change, and the second row's own chips arrive late. One look
    // per frame, outside the observers' callbacks, so a move never re-enters a ResizeObserver delivery.
    let placing = 0;
    const placeSoon = () => { if (!placing) placing = requestAnimationFrame(() => { placing = 0; fitRow(); }); };
    // Text inside the header changes too (the GPU chip's name shortening frees second-row room without resizing it).
    // The row is fitted at once, in the observer's microtask before the paint; a ticking clock moves nothing.
    const clockTick = (r) => { const t = r.target.nodeType === 1 ? r.target : r.target.parentElement;
      return !!(t && t.closest(".ks-elapsed")); };
    new MutationObserver((recs) => { if (!recs.every(clockTick)) { fitRow(); placeSoon(); } })
      .observe(head, { childList: true, subtree: true, characterData: true, attributes: true,
        attributeFilter: ["data-settling"] });
    if (window.ResizeObserver) new ResizeObserver(placeSoon).observe(head);
    if (window.KSettings) {
      KSettings.on("ui.scale", sizeHeader);
      KSettings.on("ui.chromeScale", sizeHeader);
    }
    // a web font landing changes every name's width
    if (document.fonts && document.fonts.addEventListener) document.fonts.addEventListener("loadingdone", fitRow);
    // cmdk.js may load after this module: look again once everything ran
    if (document.readyState !== "complete") addEventListener("load", syncCmdk, { once: true });
    setTimeout(syncCmdk, 1500);
  }

  // Inline in the source header; this paints only the group's state and title. A short header spills it whole into
  // the ⋯ drawer (toolbar.js data-tb-prio 65).
  const THEN_SAY = { run: "runs the kernel", time: "times the kernel", trace: "takes a CUDA trace",
                     sass_trace: "takes a SASS trace", profile: "profiles the kernel",
                     ktime: "records a Warp timeline", last: "repeats the last GPU action you started",
                     perf: "runs multi-perf", all: "runs everything" };
  function loopFace() {
    const item = $("edLoop"), auto = $("edAuto"), n = $("edAutoN"), then = $("edAutoRun");
    if (!item || !auto) return;
    const on = !!auto.checked;
    const secs = n && n.value !== "" ? String(+n.value) : "?";
    // a hidden choice (a cpu-only server, liveinline.js statusLanded) runs nothing
    // and with auto off nothing runs after a build (liveedit.js armedNow)
    const step = on && then && !then.hidden ? (then.value || "") : "";
    item.classList.toggle("ed-loop-on", on);
    item.classList.toggle("ed-loop-then", !!step);
    // The switch has no word beside it under 1800 px, so its name and its tooltip say what it is and its state.
    // A hovered control's title waits in data-kstip (tooltips.js).
    const wrap = $("edAutoWrap"), say = "Auto-build, " + (on ? "on" : "off");
    auto.setAttribute("aria-label", say);
    if (wrap && (wrap.getAttribute("title") || wrap.getAttribute("data-kstip")) !== say + ": builds after typing stops")
      wrap.title = say + ": builds after typing stops";
    // exactly that long after the last edit (liveedit.js autoDelayMs adds nothing), and never under the setting's minimum
    item.title = "Build loop: " + (on ? "builds by itself " + secs + " s after you stop typing (" +
                                        KSettings.spec("edit.idleSeconds").min + " s at least)"
                                      : "builds when you press Build (Ctrl/⌘+Enter)") +
      (step ? "; after every clean automatic build" + (KSettings.get("edit.thenManual") ? " and every build you start" : "") +
              " it " + (THEN_SAY[step] || "runs " + step) + "."
            : "; nothing runs after it.");
  }
  function loopInline() {
    ["edAuto", "edAutoN", "edAutoRun"].forEach((id) => {
      const el = $(id);
      if (el) { el.addEventListener("change", loopFace); el.addEventListener("input", loopFace); }
    });
    if (window.KSettings)
      ["edit.autoRecompile", "edit.idleSeconds", "edit.then", "edit.thenManual"].forEach((id) => {
        try { KSettings.on(id, () => setTimeout(loopFace, 0)); } catch (e) { /* unknown id */ }
      });
    loopFace();
    setTimeout(loopFace, 0);
  }

  // After each repaint of #opTabs, tabs that do not fit hide into a ⋯ N menu: the H5 shortcut first, then empty tabs,
  // then the rest last-first. If that is not enough the pane's title gives up its room, then Plan spills, and last
  // Overview, which go only where nothing else is left (a phone's width with another tab selected). The selected tab
  // and ⋯ always stay.
  function tabSpill() {
    const host = $("opTabs");
    const head = host && host.closest("h2");
    if (!host || !head) return;
    const more = document.createElement("button");
    more.type = "button"; more.className = "op-more"; more.id = "opTabMore";
    more.setAttribute("aria-haspopup", "menu");
    more.setAttribute("aria-label", "more tabs");
    more.innerHTML = icon("more", { size: 14 }) + '<span class="op-more-n"></span>';
    const menu = document.createElement("div");
    menu.className = "ks-pop ks-menu op-more-menu"; menu.id = "opTabMenu";
    menu.setAttribute("role", "menu"); menu.setAttribute("aria-label", "More Execution tabs");
    menu.hidden = true;
    document.body.appendChild(menu);
    // Tab past the last row goes on after ⋯ and closes the menu; it fell to <body> with the menu open (the menu sits
    // at the page's end).
    menuKeys(menu, more, () => mp.close());
    const mp = pop(more, menu, { align: "end" });
    let busy = false, raf = 0, menuHtml = null;
    // Rebuild only on change: a rebuild while open would drop the item under the pointer or the focus.
    const setHtml = (h) => { if (h !== menuHtml) { menuHtml = h; menu.innerHTML = h; } };
    function tabs() { return [...host.querySelectorAll(".op-tabbtn")]; }
    function fits() { return host.scrollWidth <= host.clientWidth + 1; }
    // Hiding ⋯ to measure and rebuilding the menu both drop focus: restore it to the same row, else the first, else ⋯,
    // else the selected tab. A focused tab that spills hands the focus to the selected tab (a result selected it).
    function refocus(was) {
      const on = host.querySelector(".op-tabbtn.op-on:not(.op-spilled)");
      if (was.tab && on) { on.focus({ preventScroll: true }); return; }
      if (was.row !== undefined && mp && mp.isOpen()) {
        const row = (was.row && menu.querySelector(`[data-tab="${was.row}"]`)) ||
                    menu.querySelector("[role=menuitem]");
        if (row) { row.focus({ preventScroll: true }); return; }
        mp.close();
      }
      if (!more.hidden) { more.focus({ preventScroll: true }); return; }
      if (on) on.focus({ preventScroll: true });
    }
    function layout() {
      raf = 0;
      if (busy || !host.isConnected) return;
      busy = true;
      const ae = document.activeElement;
      const was = menu.contains(ae) ? { row: (ae.dataset && ae.dataset.tab) || "" }
        : ae === more ? {} : null;
      const tab = !was && host.contains(ae) ? ae : null;
      try {
        const all = tabs();
        const title = $("opTitle");
        title.style.display = "";
        all.forEach((b) => b.classList.remove("op-spilled"));
        if (!host.contains(more)) host.appendChild(more);
        more.hidden = true;
        if (fits() || !all.length) {
          if (mp && mp.isOpen()) mp.close();   // nothing spills: no menu without its ⋯
          setHtml("");
          return;
        }
        more.hidden = false;
        const rank = (b) => {                 // lower spills first
          const t = b.dataset.tab;
          if (b.classList.contains("op-on")) return 99;
          if (t === "h5") return 0;
          if (t === "launch" || t === "overview") return t === "launch" ? 3 : 4;
          return b.classList.contains("op-empty") ? 1 : 2;
        };
        const order = all.map((b, i) => ({ b, i, r: rank(b) }))
          .filter((x) => x.r < 99)
          .sort((a, b) => a.r - b.r || b.i - a.i);
        const spilled = [];
        const n = more.querySelector(".op-more-n");
        // The count's box keeps one tabular digit's width even while empty (chrome.css .op-more-n), and each step
        // measures with the count it would draw, so ⋯ is as wide while this pass measures as with its count: ten
        // tabs in the menu (a phone's width) make it a digit wider, and a count left from the last pass made the
        // next one spill a tab too many. The count is written only when it changes, and its change is no news to
        // the observer below.
        const count = (k) => { if (n.textContent !== String(k)) n.textContent = String(k); };
        for (const x of order) {
          count(spilled.length || "");
          if (fits()) break;
          if (x.r >= 3) {
            title.style.display = "none";
            if (fits()) break;
          }
          x.b.classList.add("op-spilled");
          spilled.push(x.b);
        }
        count(spilled.length);
        const list = all.filter((b) => spilled.includes(b));
        // a tab's result mark (outputpane.js: a dot, its reason in the hover) says itself in the row: a word, the hover
        const mark = (b) => [["op-tab-stale", "other build"], ["op-tab-probable", "probable"], ["op-tab-unknown", "state unknown"]]
          .reduce((w, [c, word]) => w || (b.classList.contains(c) ? word : ""), "");
        setHtml(list.map((b) =>
          `<button type="button" class="ks-mi${b.classList.contains("op-empty") ? " ks-mi-dim" : ""}" ` +
          `role="menuitem" data-tab="${b.dataset.tab}">${b.textContent}` +
          (mark(b) ? `<span class="ks-mi-note">${mark(b)}</span>`
            : b.classList.contains("op-empty") ? '<span class="ks-mi-note">nothing open yet</span>' : "") +
          `</button>`).join(""));
        list.forEach((b) => {
          const row = menu.querySelector(`[data-tab="${b.dataset.tab}"]`);
          if (row && mark(b) && row.title !== b.title) row.title = b.title;
        });
        more.title = list.map((b) => b.textContent).join(" · ");
      } finally {
        busy = false;
        const now = document.activeElement;
        if (was && !menu.contains(now) && now !== more) refocus(was);
        else if (tab && tab.classList.contains("op-spilled")) refocus({ tab: true });
      }
    }
    menu.addEventListener("click", (e) => {
      const b = e.target.closest("[data-tab]");
      if (!b) return;
      mp.close();
      const t = b.dataset.tab;
      const real = host.querySelector(`.op-tabbtn[data-tab="${t}"]`);
      if (real) real.click();
      else if (window.OutputPane && OutputPane.selectTab) OutputPane.selectTab(t);
      // outputpane.js repaints the strip, so look the tab up again.
      requestAnimationFrame(() => {
        const nb = host.querySelector(`.op-tabbtn[data-tab="${t}"]`);
        if (nb && !nb.classList.contains("op-spilled")) nb.focus({ preventScroll: true });
      });
    });
    const schedule = () => { if (!raf) raf = requestAnimationFrame(layout); };
    if (window.MutationObserver)
      new MutationObserver((recs) => {
        // The ⋯ count changing is not news: re-laying out on it would run every frame.
        if (recs.some((r) => r.type === "childList" && r.target !== more && !more.contains(r.target) &&
            [...r.addedNodes, ...r.removedNodes].some((n) => n !== more))) schedule();
      }).observe(host, { childList: true, subtree: true });
    // The strip itself too: the header's chip after an edit (style.css src-dirty) narrows it inside a header that keeps
    // its size. Its width never follows its tabs (execpane.css flex-basis 0), so a spill cannot resize it again.
    if (window.ResizeObserver) { const ro = new ResizeObserver(schedule); ro.observe(head); ro.observe(host); }
    // A font or chrome-scale change widens the tabs without resizing the header.
    if (window.MutationObserver)
      new MutationObserver(schedule).observe(document.documentElement,
        { attributes: true, attributeFilter: ["style"] });
    schedule();
  }

  // The footer is one clipped row, so unfolded build details float above it (position: fixed escapes the clip).
  function footFold() {
    const foot = $("srcFoot");
    if (!foot || !window.MutationObserver) return;
    let open = null;
    const set = (el, k, v) => { if (el.style[k] !== v) el.style[k] = v; };
    function place(f) {
      const r = foot.getBoundingClientRect();
      set(f, "left", Math.max(8, Math.round(r.left + 6)) + "px");
      set(f, "bottom", Math.max(8, Math.round(innerHeight - r.top + 6)) + "px");
      set(f, "maxWidth", Math.max(280, Math.min(720, Math.round(r.width - 12))) + "px");
    }
    // The status head is one ellipsized line: its actions move into a sibling that never shrinks, so a long verdict cuts
    // its text, not its buttons. Each toggle travels with its fold (its onclick opens nextElementSibling).
    function hoistActs() {
      const st = $("edStatus"), head = $("edStatusHead");
      if (!st || !head || head.parentNode !== st) return;
      let acts = st.querySelector(":scope > .ed-acts");
      if (acts && acts.__for !== head.__html) {
        // The focus of a link going with its row would fall to the page body, so it rests on the status line.
        const held = acts.contains(document.activeElement);
        acts.remove(); acts = null;
        if (held) KFocus.rest(head);
      }
      const found = [...head.querySelectorAll(':scope > a.ed-fold-toggle, :scope > a.ed-verify, :scope > button[data-ks-act^="source-"]')];
      if (!found.length) return;
      if (!acts) {
        acts = document.createElement("span");
        acts.className = "ed-acts";
        head.insertAdjacentElement("afterend", acts);
      }
      acts.__for = head.__html;
      found.forEach((a) => {
        const prev = a.previousSibling, next = a.nextElementSibling;
        // The " · " joining it to the text would dangle.
        if (prev && prev.nodeType === 3 && /^\s*·?\s*$/.test(prev.textContent)) prev.remove();
        acts.appendChild(a);
        if (next && next.classList.contains("ed-fold")) acts.appendChild(next);
      });
    }
    function sync() {
      hoistActs();
      const f = foot.querySelector(".ed-fold");
      const shown = !!f && f.style.display !== "none";
      if (open && open !== f) open.classList.remove("ks-foot-pop");
      if (shown) {
        if (!f.classList.contains("ks-foot-pop")) f.classList.add("ks-foot-pop");
        place(f);
        open = f;
      } else {
        if (f) f.classList.remove("ks-foot-pop");
        open = null;
      }
    }
    new MutationObserver(sync).observe(foot, { subtree: true, childList: true,
      attributes: true, attributeFilter: ["style"] });
    function fold() {
      if (!open) return;
      const t = open.previousElementSibling;
      open.style.display = "none";
      if (t && t.classList.contains("ed-fold-toggle")) t.setAttribute("aria-expanded", "false");
    }
    document.addEventListener("pointerdown", (e) => {
      if (!open || open.contains(e.target)) return;
      if (e.target.closest && e.target.closest(".ed-fold-toggle")) return;
      fold();
    }, true);
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || !open || inDialog(e)) return;
      e.preventDefault(); e.stopPropagation();
      fold();
    }, true);
    addEventListener("resize", () => { if (open) place(open); });
  }

  // ----------------------------------------------------------------- boot
  function boot() {
    header();
    loopInline();
    tabSpill();
    footFold();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();

  // refocus: the open popover hands focus back to its button, so a dialog opened next has an opener.
  function closeAll(refocus) { POPS.forEach((p) => p.close(refocus === true)); }

  const skip = $("ksSkip");
  if (skip) skip.addEventListener("click", () => {
    const m = $("ksMain");
    if (m) m.focus({ preventScroll: true });
  });

  // Every modal <dialog> gets Tab wrapping (a modal Tab could walk out to the browser chrome) and, on close, focus back
  // to its opener when still on screen and focus was not placed on purpose.
  // <body> for a key pressed with nothing focused, where there is nothing to
  const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]):not([type=hidden]), '
    + 'select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
  function dialogTabbables(dlg) {
    const all = [...dlg.querySelectorAll(FOCUSABLE)].filter((el) => !el.closest("[hidden]") && el.offsetParent !== null
      && getComputedStyle(el).visibility !== "hidden");
    // A radio group is one Tab stop: its checked radio, else its first.
    const group = (r) => all.filter((x) => x.type === "radio" && x.name === r.name && x.form === r.form);
    return all.filter((el) => {
      if (el.type !== "radio" || !el.name) return true;
      const g = group(el), on = g.find((x) => x.checked);
      return on ? el === on : el === g[0];
    });
  }
  function onDialogTab(e) {
    if (e.key !== "Tab" || e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey) return;
    const dlg = e.currentTarget;
    // Another modal on top keeps its own Tab. A Monaco editor that typed the Tab already called preventDefault.
    if (dlg.querySelector("dialog[open]")) return;
    const t = dialogTabbables(dlg);
    if (!t.length) { e.preventDefault(); return; }
    const first = t[0], last = t[t.length - 1], cur = document.activeElement;
    if (e.shiftKey && (cur === first || cur === dlg || !dlg.contains(cur))) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && (cur === last || !dlg.contains(cur))) { e.preventDefault(); first.focus(); }
  }
  function visibleEl(el) {
    return !!(el && el.isConnected && el.focus && el !== document.body && el.offsetParent !== null
      && getComputedStyle(el).visibility !== "hidden");
  }
  function onDialogClose(e) {
    const dlg = e.currentTarget, op = dlg.__ksOpener;
    dlg.__ksOpener = null;
    const cur = document.activeElement;
    if (cur && cur !== document.body && !dlg.contains(cur)) return;   // focus went somewhere on purpose
    if (visibleEl(op)) { try { op.focus({ preventScroll: true }); } catch (err) { /* gone */ } }
  }
  if (window.HTMLDialogElement && !HTMLDialogElement.prototype.__ksFocus) {
    const show = HTMLDialogElement.prototype.showModal;
    HTMLDialogElement.prototype.__ksFocus = true;
    HTMLDialogElement.prototype.showModal = function () {
      const op = document.activeElement;
      const r = show.apply(this, arguments);
      if (!this.__ksWired) {
        this.__ksWired = true;
        this.addEventListener("keydown", onDialogTab);
        this.addEventListener("close", onDialogClose);
      }
      if (!this.__ksOpener) this.__ksOpener = op;
      return r;
    };
  }

  window.KChrome = { pop, float, copyText, closeAll, menuKeys, foldMenu, loopFace, isMac, kbdFace };
})();
