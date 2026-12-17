"use strict";
// window.KHoverIntent: the delay-then-skip rule for what a hover lights, on the title tips' clock (tooltips.js).
// Nothing lights until the pointer rests OPEN_MS on a surface; then it follows at once until the pointer has been off
// every surface for WARM_MS. Only a tip or card that opened warms the page for titles (warms:false).
// A capture-phase mouseover gate on the document stops cold mouseovers inside a surface before the hover hubs see them,
// then replays one on the element under the pointer when the latch applies. Only mouseover is gated, and the title
// layer's own listener always runs. Opt-outs: data-hover-now (answers at once) and data-hover-surface (gates itself via
// pass()/leave(), as srcview.js and sasscols.js do).
(function () {
  const KT = window.KTooltips;
  if (!KT || !KT.latch) return;
  // The hover surfaces: containers whose mouseover drives a highlight hub.
  const SURFACES = [
    "#sass",                       // the SASS listing (rows, registers, line keys)
    ".lp-follow",                  // every Panes.wireHover container (source, split, PTX, blocks, vars, output grid)
    "#rf",                         // the register file
    "#livebar",                    // the live-register chips under the SASS pane
    "#lat .lat-svg",               // latency.js timeline rows (block, path, wave): detail bar, SASS row, part
    ".kt-warns",                   // ktimeline.js warnings panel: a line lights its points' bands and SASS rows
    ".kt-card",                    // ktimeline.js headline card: a row lights its band or its mark's ticks
    ".st-tab tbody",               // sasstrace.js record table: a record lights its SASS row
  ].join(", ");
  // A new target restarts the cold clock, as a new title's does.
  const TARGETS = "[data-part], [data-reg], [data-lk], .row, tr, .lvchip, .sbedge, .sb-chip"
    + ", .latrow, .lat-prow, .lat-wrow, .kt-wi, .kt-cardtop";
  function keyOf(el) {
    const surface = el && el.closest && el.closest(SURFACES);
    if (!surface) return null;
    const k = el.closest(TARGETS);
    return k && surface.contains(k) ? k : surface;
  }

  let pendKey = null, replaying = false, lastX = 0, lastY = 0;
  let seenKey = null;              // the target the hubs last RECEIVED (not one still queued)
  const pending = new Map();       // slot -> what runs when the latch applies
  const latch = KT.latch((v) => {
    const fns = v != null && v === pendKey ? [...pending.values()] : [];
    pending.clear(); pendKey = null;
    for (const f of fns) {
      try { f(); } catch (e) { console.error(e); }
    }
  }, 0, { warms: false });

  // key: the target under the pointer; fn: what runs once it may light (latest per slot wins). True: paint now.
  function pass(key, fn, slot = "dom") {
    // A tap is a click, not a hover.
    if (KT.byTouch && KT.byTouch()) { pending.clear(); pendKey = null; latch.set(key); return false; }
    if (pendKey !== key) { pending.clear(); pendKey = key; }
    pending.delete(slot);          // this call supersedes the slot's older fn
    latch.set(key);                // lit or warm: applies now
    if (latch.value === key) return true;
    if (fn) pending.set(slot, fn);
    return false;
  }
  function drop(slot) { pending.delete(slot); }
  function leave() { pending.clear(); pendKey = null; latch.set(null); }

  // The SASS row's hover target is its instruction text and right of it: the gutter cells never hover or move another
  // pane (a pointer resting on "uniform" jumped the source). Their titles and clicks still work.
  function sassGutter(t, x) {
    const row = t.closest && t.closest("#sass .row[data-i]");
    if (!row || t.closest(".code")) return false;
    const code = row.querySelector(":scope > .code");
    return !code || x < code.getBoundingClientRect().left;
  }
  // Entering the gutter is leaving the instruction: send both a mouseout and a mouseover on the pane, since hubs clear on either.
  let inGutter = false;
  let swallow = false;
  function leaveSass(row, target) {
    replaying = true;
    try {
      if (row) row.dispatchEvent(new MouseEvent("mouseout", { bubbles: true, relatedTarget: null }));
      for (const id of ["sass", "sassPane"]) {
        const el = document.getElementById(id);
        if (el) el.dispatchEvent(new MouseEvent("mouseleave", { bubbles: false }));
      }
      const pane = document.getElementById("sassPane");
      if (pane) pane.dispatchEvent(new MouseEvent("mouseover", { bubbles: true, cancelable: true, view: window,
                                                                clientX: lastX, clientY: lastY }));
    } finally { replaying = false; }
    // The title layer read that mouseover as leaving the gutter cell: resend the cell's own, for it alone.
    if (target) {
      swallow = true;
      try {
        target.dispatchEvent(new MouseEvent("mouseover", { bubbles: true, cancelable: true, view: window,
                                                           clientX: lastX, clientY: lastY }));
      } finally { swallow = false; }
    }
  }
  // The measured-wait cell (.ktc) keeps one hover: marking its producer rows, via its own event on the same clock.
  let waitOn = null;
  function waitHover(i) {
    if (i === waitOn) return;
    waitOn = i;
    try { document.dispatchEvent(new CustomEvent("kscope:ktime-wait-hover", { detail: { i } })); }
    catch (e) { /* no listener */ }
  }

  function replay() {
    // what is under the pointer past an "?" box, which sits over the target it was offered for
    const el = document.elementsFromPoint(lastX, lastY).find((e) => !e.closest(".kt-ask"));
    // not at all once the pointer is off the surfaces
    if (!el || !el.closest(SURFACES) || el.closest("[data-hover-now], [data-hover-surface]")) return;
    if (sassGutter(el, lastX)) return;
    replaying = true;
    try {
      el.dispatchEvent(new MouseEvent("mouseover", {
        bubbles: true, cancelable: true, view: window, clientX: lastX, clientY: lastY }));
    } finally { replaying = false; }
    seenKey = keyOf(el);                         // what the hubs have now
  }

  // A scroll is not a hover (SRCSASS-2): rows sliding under a parked pointer re-ran the cross-pane highlight (7-16 fps).
  // After a reader's scroll, mouseovers at the parked position stop here until the pointer moves; a page scroll parks nothing.
  const USER_SCROLL_MS = 600;            // a wheel's smooth scroll lands within it
  let ptrX = 0, ptrY = 0, parked = null, userAt = -1e9;
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
  const park = () => {
    parked = [ptrX, ptrY];
    pending.clear(); pendKey = null;             // a cold hover queued before it: dropped
  };
  // A wheel, scroll key or touch drag parks at once: the browser sends the mouseovers before the scroll event.
  const SCROLL_KEYS = new Set(["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "]);
  // A wheel parks only where it will move something.
  const roomFor = (el, d, pos, size, full, axis) => {
    if (!d || full <= size + 1) return false;
    const o = getComputedStyle(el)[axis];
    if (o !== "auto" && o !== "scroll" && el !== document.scrollingElement) return false;
    return d < 0 ? pos > 0 : pos + size < full - 1;
  };
  const wheelScrolls = (e) => {
    for (let el = e.target; el && el.nodeType === 1; el = el.parentElement)
      if (roomFor(el, e.deltaY, el.scrollTop, el.clientHeight, el.scrollHeight, "overflowY")
          || roomFor(el, e.deltaX, el.scrollLeft, el.clientWidth, el.scrollWidth, "overflowX")) return true;
    return false;
  };
  document.addEventListener("wheel", (e) => {
    userAt = now();
    if (wheelScrolls(e)) park();
  }, { capture: true, passive: true });
  document.addEventListener("touchmove", () => { userAt = now(); park(); }, { capture: true, passive: true });
  // A key parks only where it scrolls, not in a field, editor, menu or list box.
  const NO_SCROLL_KEYS = 'input, textarea, select, [contenteditable]:not([contenteditable="false"]), '
    + '[role="textbox"], [role="menu"], [role="menubar"], [role="listbox"], [role="combobox"], .monaco-editor';
  document.addEventListener("keydown", (e) => {
    userAt = now();
    const t = e.target;
    if (SCROLL_KEYS.has(e.key) && !(t && t.closest && t.closest(NO_SCROLL_KEYS))) park();
  }, { capture: true, passive: true });
  document.addEventListener("pointerdown", () => { userAt = now(); }, { capture: true, passive: true });
  document.addEventListener("scroll", () => {
    if (now() - userAt <= USER_SCROLL_MS) park();
  }, { capture: true, passive: true });
  // A self-gated surface runs its own clock.
  const held = (e, t) => !!parked && e.clientX === parked[0] && e.clientY === parked[1]
    && !!keyOf(t) && !t.closest("[data-hover-surface], [data-hover-now]");
  document.addEventListener("mousemove", (e) => {
    ptrX = e.clientX; ptrY = e.clientY;
    // Onto the row's room right of the text: the target is still the row, so no mouseover says so.
    if (inGutter && e.isTrusted && e.target instanceof Element && !sassGutter(e.target, ptrX)) {
      inGutter = false;
      const k = keyOf(e.target);
      if (k) { lastX = ptrX; lastY = ptrY; if (pass(k, replay)) replay(); }
    }
    if (!parked || !e.isTrusted || (e.clientX === parked[0] && e.clientY === parked[1])) return;
    parked = null;                               // no mouseover came: the target did not change
    const t = document.elementFromPoint(ptrX, ptrY);
    if (!t || t.closest("[data-hover-surface], [data-hover-now]") || sassGutter(t, ptrX)) return;
    const key = keyOf(t);
    if (!key || key === seenKey) return;         // the hubs already have it
    lastX = ptrX; lastY = ptrY;
    if (pass(key, replay)) replay();
  }, { capture: true, passive: true });

  document.addEventListener("mouseover", (e) => {
    // Only the user's pointer is held: a script's dispatch (and the replay) is the page's intent.
    if (swallow) { e.stopPropagation(); return; }    // the title layer's copy (leaveSass)
    if (replaying || !e.isTrusted) return;
    const t = e.target;
    if (!(t instanceof Element)) return;
    if (sassGutter(t, e.clientX)) {
      e.stopPropagation();
      // Rows a scroll slides under a parked pointer wake no wait hover.
      if (parked && e.clientX === parked[0] && e.clientY === parked[1]) return;
      lastX = e.clientX; lastY = e.clientY;
      if (!inGutter) { inGutter = true; seenKey = null; waitOn = null; leave(); leaveSass(t.closest(".row"), t); }
      const cell = t.closest(".ktc[data-pid]");
      if (!cell) { drop("ktwait"); waitHover(null); return; }   // an abandoned wait hover never paints
      const i = +cell.closest(".row").dataset.i;
      if (pass(cell, () => waitHover(i), "ktwait")) waitHover(i);
      return;
    }
    inGutter = false;
    waitHover(null);
    if (held(e, t)) { e.stopPropagation(); return; }
    if (parked && (e.clientX !== parked[0] || e.clientY !== parked[1])) parked = null;   // a real hover
    lastX = e.clientX; lastY = e.clientY;
    if (t.closest("[data-hover-surface]")) return;   // gates itself
    const key = keyOf(t);
    if (!key || t.closest("[data-hover-now]")) { seenKey = null; leave(); return; }
    if (pass(key, replay)) seenKey = key;        // delivered now; a queued one is set by replay
    else e.stopPropagation();
  }, true);
  // A blur is not a leave: the hubs clear on the next mouseover.
  document.addEventListener("mouseout", (e) => {
    if (e.relatedTarget) return;
    leave();
    waitOn = null;               // the pane's leave cleared it: a return paints it again
  }, true);
  // A press is a click: drop what a cold hover queued, so no replay repaints under the click. A press on a surface
  // also lights the page for what it landed on, with nothing painted: the reader is plainly there, so what the
  // pointer crosses next answers at once. A press used to stop the cold clock instead, and nothing started it again
  // while the pointer stayed put (or sat in a SASS row's gutter, which never hovers), so after a row was selected and
  // unselected the rows the pointer crossed lit only once it rested again. A tap is no hover, and a
  // script's press says nothing about the pointer: for those the clock just runs on.
  document.addEventListener("pointerdown", (e) => {
    pending.clear();
    const t = e.target;
    if (!e.isTrusted || e.pointerType === "touch" || !(t instanceof Element)) return;
    const key = keyOf(t) || t.closest("[data-hover-surface]");   // a self-gated surface (the Source editor) too
    if (key) latch.light(key);
  }, true);

  // Monaco's own hover cards on the same clock: OPEN_MS while cold, at once while warm; a shown card warms the page.
  // Off while KTooltips is disabled. In "ask" a content card that would open cold offers the "?" first, as every tip
  // does: Monaco finds it while the editor is held (kt-held hides it, style.css, and it is not sticky, so
  // its hidden box keeps no other word's card away), and the "?" is offered as soon as Monaco draws it. Touching the
  // "?" shows the card above its word (the "?" sits beside the pointer, on the word's line), kept open while the
  // pointer is on the "?" (the hover controller's keep-open flag). When the touched "?" goes, the card stays for
  // GRACE_MS, the time a hand takes from the "?" to the card's links, and Monaco keeps it once the pointer
  // is on it; otherwise Monaco then answers for where the pointer rests, the moves it did not see. A key other than a
  // modifier (the hover
  // command) shows its card at once. A gutter glyph's card has no call to show it at a point, so it opens as in "on";
  // its text also shows in its line's content card.
  // In "fade" a content card fades as a title's tip does (the Inline SASS cards used to stay up): while the
  // pointer is off the card it fades from KTooltips.fadeMs() and is gone FADE_OUT_MS later; on the card it stays, and
  // back on the text it fades again. One that faded out stays shut while the pointer is on its word: the hover is off
  // until the pointer reaches another word or leaves the editor. A card the keyboard opened does not fade, as a title's
  // keyboard tip does not. Call once per editor.
  const GRACE_MS = 500;
  function monaco(editor) {
    // The container: Monaco has no DOM node until its view is up.
    const dom = editor && editor.getContainerDomNode ? editor.getContainerDomNode()
      : editor && editor.getDomNode && editor.getDomNode();
    if (!dom || dom._khi) return;
    dom._khi = true;
    const owner = {};
    let delay = null, open = false, cool = 0;
    // keyed: a key went to the editor since the pointer last moved; touched: its "?" is touched; offered: the card up
    // now offered its "?"; at: the text the pointer is on
    let keyed = false, touched = false, offered = false, at = null, grace = 0;
    // the hover options set last, so each change is one updateOptions
    const set = {};
    const options = (o) => {
      if (Object.keys(o).every((k) => set[k] === o[k])) return;
      Object.assign(set, o);
      editor.updateOptions({ hover: { ...set } });
    };
    const hover = () => editor.getContribution && editor.getContribution("editor.contrib.contentHover");
    const card = () => dom.querySelector(".monaco-resizable-hover .monaco-hover:not(.hidden)");
    const keep = (on) => { const h = hover(); if (h) h.shouldKeepOpenOnEditorMouseMoveOrLeave = on; };
    const offer = () => {
      offered = true;
      const range = at;
      KT.offer(owner, "monaco", () => {
        clearTimeout(grace);
        touched = true;
        keep(true);
        sync();
        const h = hover();
        if (!h || !range) return;
        h.hideContentHover();
        h.showContentHover(range, 1, 0, false);       // at once (HoverStartMode.Immediate), as the mouse's
      }, () => {
        touched = false;
        sync();
        clearTimeout(grace);
        grace = setTimeout(() => {
          keep(false);
          const h = hover();
          if (h && !dom.querySelector(".monaco-hover:hover")) {
            if (dom.matches(":hover") && at) h.showContentHover(at, 1, 0, false); else h.hideContentHover();
          }
          sync();
        }, GRACE_MS);
      });
    };
    // "fade": the word under the pointer (its line and first column), the word whose card faded out (shut), the card
    // fading now (its timers, its box and its word), and whether the card up now came from the keyboard (byKey: kept
    // until the card goes, since `keyed` clears at the next mouse move while the card stays)
    let word = null, shut = null, fadeT = [], fadeBox = null, fadeWord = null, byKey = false;
    // a character outside any word (the `$` of `$x`, the `.` of `.begin`) stands for itself
    const wordAt = (pos) => {
      const m = editor.getModel(), w = pos && m && m.getWordAtPosition(pos);
      return w ? pos.lineNumber + ":" + w.startColumn : pos ? pos.lineNumber + "@" + pos.column : null;
    };
    const fadeStop = () => {
      fadeT.forEach(clearTimeout);
      fadeT = [];
      if (fadeBox) { fadeBox.style.transition = ""; fadeBox.style.opacity = ""; fadeBox = null; }
    };
    const fadeSync = (c) => {
      byKey = !!c && (byKey || keyed);
      if (!c || byKey || KT.mode() !== "fade" || dom.querySelector(".monaco-hover:hover")) { fadeStop(); return; }
      if (fadeT.length && fadeWord === word) return;
      fadeStop();
      const box = c.closest(".monaco-resizable-hover") || c;
      const ms = KT.fadeMs(), out = KT.FADE_OUT_MS;
      fadeBox = box;
      fadeWord = word;
      fadeT = [setTimeout(() => KT.fadeOut(box), ms), setTimeout(() => {
        // hidden first, then its look restored for the next card: the other way round it flashes back for a frame
        const h = hover();
        if (h) h.hideContentHover();
        fadeStop();
        shut = fadeWord;                  // the faded card's word, not one the pointer reached meanwhile
        sync();
      }, ms + out)];
    };
    const sync = () => {
      const hold = !!KT.offer && KT.mode() === "ask" && !KT.isWarm() && !keyed && !touched;
      dom.classList.toggle("kt-held", hold);
      const c = card(), held = !!c && hold;
      if (!c) offered = false;
      else if (held && !offered) offer();
      const now = !!dom.querySelector(".monaco-hover:not(.hidden)") && !held;
      if (now !== open) {
        open = now;
        if (open) KT.markOpened(owner); else KT.markClosed(owner);
      }
      if (KT.mode() !== "fade") shut = null;
      fadeSync(held ? null : c);
      // warm and slow: at once; a fast pointer gets the cold delay (tooltips.js speed intent)
      delay = open || (KT.isWarm() && !(KT.fast && KT.fast())) ? 0 : KT.OPEN_MS;
      const enabled = (!KT.enabled || KT.enabled()) && !(shut && shut === word && !keyed);
      options({ enabled, delay, sticky: !hold, ...(c || touched ? {} : { above: true }) });
      // The pointer can keep moving inside one span with no mouseover. Only a warm page cools: a cold one's delay is
      // OPEN_MS already, so with ui.tipOpenMs at 0 the look again would come back forever (the review of
      // fc36430472).
      clearTimeout(cool);
      if (delay === 0 && !open && KT.isWarm()) cool = setTimeout(sync, KT.WARM_MS + 20);
    };
    // Look again after the delay and while a card is open, so the page warms and cools with it.
    let trail = 0;
    const watch = () => {
      clearTimeout(trail);
      trail = setTimeout(() => { sync(); if (open) watch(); }, (delay || 0) + 150);
    };
    sync();
    // a held card's "?" as soon as Monaco draws the card, and a card's fade from the moment it shows
    new MutationObserver(() => {
      const c = card();
      if (!c) offered = false;
      else if (!offered && dom.classList.contains("kt-held")) sync();
      if (KT.mode() === "fade") fadeSync(dom.classList.contains("kt-held") ? null : c);
    }).observe(dom, { subtree: true, childList: true, attributes: true, attributeFilter: ["class"] });
    // Change the delay on the DOM mouseover, before Monaco's mousemove: changing it inside loses that move.
    dom.addEventListener("mouseover", sync, true);
    // A shut word opens again once the pointer is on another, before Monaco's mousemove, so that move opens its card.
    dom.addEventListener("mousemove", (e) => {
      if (!shut || !editor.getTargetAtClientPoint) return;
      const t = editor.getTargetAtClientPoint(e.clientX, e.clientY);
      word = wordAt(t && t.position);
      if (word !== shut) { shut = null; sync(); }
    }, true);
    editor.onMouseMove((e) => {
      keyed = false;
      at = e.target && e.target.range ? e.target.range : null;
      word = wordAt(e.target && e.target.position);
      watch();
    });
    editor.onMouseLeave(() => { shut = null; word = null; watch(); });
    editor.onKeyDown((e) => {
      if (["Shift", "Control", "Alt", "Meta"].includes(e.browserEvent && e.browserEvent.key)) return;
      keyed = true;
      sync();
    });
  }

  window.KHoverIntent = {
    pass, drop, leave, keyOf, monaco, SURFACES,
    // A pin was set or released (Panes' hover reset): what a cold hover queued is dropped, so it never paints under
    // the pin. The latch keeps its warmth, so the next hover after the release answers at once.
    reset() { pending.clear(); pendKey = null; },
    isLit: () => latch.value != null,
    // a cold hover still waiting for the clock (tests: kshelpers.settle_hover)
    pending: () => latch.pending,
  };
})();
