"use strict";
// One title layer for hover and focus: 200ms cold opening, 300ms warm reuse, Escape dismisses.
// A plain tip never takes the pointer (a press over it is a press on what it covers) and closes the moment the pointer
// leaves its target. A card, a tip with something to do on it (a control, or more text than its box shows), takes
// the pointer: the reader can cross onto it, select its text and press its controls; leaving it, Escape or a press
// outside closes it. A card a hook marks data-through takes the pointer only on its controls, so a move onto what it
// covers reaches that, and a titled control under it takes over once the pointer stays on it. Such a card opens only
// once the pointer rests on its target, even on a warm page, so a pointer passing over the target opens none.
// While a target is current its title waits in data-kstip, and so does each titled ancestor's (that one keeps an empty
// title), so no native bubble opens beside ours. An owner clearing the target's title must also clear data-kstip; an
// owner's change to an ancestor's title is watched, so it needs nothing. setMode() is the master switch: "on", "ask"
// (a "?" offers each cold tip first, the section "the ?" below), "fade" (a title's tip touches its target and fades
// away unless the pointer goes onto it, the section "fade" below) or "off" (highlights still light). KernelScope's
// helptips.js and the viewer's tipswitch.js keep the reader's choice, and helptips.js also skips data-tip="help"
// titles while ui.helpTips is off.
// Focus the page moves while it handles a press, at any time after a key that does not walk, or hands back after a
// repaint, opens no tip.
// One file for the ISA viewer and KernelScope (studio/kernelscope/webui/tooltips.js is a symlink to it), so its names
// are KernelScope's: window.KTooltips, the tip #ktTip.kt-tip and the stash attribute data-kstip.
(function () {
  // How soon a tip opens: after OPEN_MS of rest on a cold page, at once while the page is warm, which it stays for
  // WARM_MS after the last tip closed. let: a person may set them (KernelScope's ui.tipOpenMs and ui.tipWarmMs,
  // through setTiming), and each is read when it is next needed, so a new value counts at once.
  let OPEN_MS = 200, WARM_MS = 300;
  const TOUCH_MS = 800;
  // A "?" and a fading tip (and an editor's card in "fade", hoverintent.js) wait fadeMs, then take FADE_OUT_MS to fade
  // out. fadeMs starts at 1.5 s, a quarter sooner than the 2 s it once had, and the wait is a person's choice
  // (ui.tipFadeS in the Tooltips box, through setFade). let: read at each "?" and each fading tip, so a new value counts
  // at once.
  let fadeMs = 1500;
  const FADE_OUT_MS = 750;
  // the longest wait setFade and setTiming take: a minute, far past any setting's range
  const MAX_WAIT_MS = 60000;
  // A card's neighbour, entered while the card is open, opens after this short rest: moving from card to card feels
  // instant, and a pointer sweeping past the neighbours opens none of them.
  const NEIGHBOUR_MS = 80;
  let warm = false, cooldown = null, touchedAt = -Infinity;
  // Speed intent: a tip or card that would open while the mouse moves faster than SLOW_PX_MS px/ms waits until it
  // slows or rests REST_MS. Not a longer dwell: a slow pass opens tips as before. The first move after a rest counts
  // as slow (a jump says nothing about speed). Highlights never wait. setIntent(false) turns it off. let: setTiming
  // sets the two (KernelScope's ui.tipSlowPxS, in px a second, and ui.tipRestMs).
  let SLOW_PX_MS = 0.3, REST_MS = 80;
  const CHECK_MS = 40;
  let intent = true, moveAt = -Infinity, mx = 0, my = 0, speed = 0;
  // rightward: the pointer's last stride of 3 px or more, from (sx, sy), went right more than it went up or down;
  // the "?" then sits left of it, behind the move, and right of it after any other move
  let rightward = false, sx = 0, sy = 0;
  // parked: blur, a resize or Escape dropped a "?" and the pointer has not moved since, so the row the drop uncovered
  // (which the browser hovers anew) offers none
  let parked = false;
  document.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    const t = Date.now(), dt = t - moveAt, d = Math.hypot(e.clientX - mx, e.clientY - my);
    speed = dt > REST_MS ? 0 : 0.5 * (speed + d * Math.max(dt, 4) ** -1);
    if (d > 0) parked = false;
    moveAt = t; mx = e.clientX; my = e.clientY;
    if (Math.hypot(mx - sx, my - sy) >= 3) { rightward = mx - sx > Math.abs(my - sy); sx = mx; sy = my; }
  }, true);
  const fast = () => intent && Date.now() - moveAt < REST_MS && speed > SLOW_PX_MS;
  // fn now, or once a check finds the pointer slow; returns the cancel.
  function whenSlow(fn) {
    if (!fast()) { fn(); return null; }
    let t = setTimeout(function check() { t = fast() ? setTimeout(check, CHECK_MS) : (fn(), null); }, CHECK_MS);
    return () => clearTimeout(t);
  }
  // The page cools only once nothing is open, so one closing cannot cool another.
  const holders = new Set();
  // the master switch ("on", "ask" or "off"), and the tip cards lit now (each closes when it goes off)
  let mode = "on";
  const litTips = new Set();
  // The latch cards up in "fade" (latch's { card }), each with what a new mode does to it. Between a card and its
  // target the pointer may cross a gap of up to BRIDGE_PX (the column key sits 3 px and the SASS block card 4 px under
  // what they describe): an owner's null that comes while the pointer is that near the card waits BRIDGE_MS for the
  // pointer to arrive on the card, or back on the target.
  const fadingCards = new Map();
  const BRIDGE_PX = 8, BRIDGE_MS = 160;
  // where the pointer is: an owner hears its mouseleave before the pointermove that would update mx and my, so the
  // pointer's own boundary events (which come before any mouse event) say it too
  let px = 0, py = 0;
  const at = (e) => { px = e.clientX; py = e.clientY; };
  for (const type of ["pointerover", "pointerout", "pointermove"]) document.addEventListener(type, at, true);
  const nearCard = (el) => {
    const r = el.getBoundingClientRect();
    return px >= r.left - BRIDGE_PX && px < r.right + BRIDGE_PX && py >= r.top - BRIDGE_PX && py < r.bottom + BRIDGE_PX;
  };
  const KT = window.KTooltips = {
    // getters, since setTiming changes them (hoverintent.js reads OPEN_MS and WARM_MS at each use)
    get OPEN_MS() { return OPEN_MS; },
    get WARM_MS() { return WARM_MS; },
    get SLOW_PX_MS() { return SLOW_PX_MS; },
    get REST_MS() { return REST_MS; },
    NEIGHBOUR_MS, FADE_OUT_MS,
    isWarm: () => warm,
    // the "?" for a tip its owner times and shows itself (hoverintent.js's Monaco cards): open() when it is touched,
    // left() when a touched one goes, gone() when it faded out untouched
    offer,
    // the speed gate (ui.tipIntent); fast(): the pointer moves too fast for a tip now
    setIntent(v) { intent = v !== false; },
    // how long a "?" or a fading tip waits before it fades, in seconds (ui.tipFadeS); a bad value keeps the last
    setFade(s) { if (Number.isFinite(+s) && +s > 0 && +s * 1000 <= MAX_WAIT_MS) fadeMs = Math.round(+s * 1000); },
    fadeMs: () => fadeMs,
    // el fades out over FADE_OUT_MS, under reduced motion too (an editor's card, hoverintent.js)
    fadeOut: (el) => fadeOut(el),
    // how soon a tip opens: { openMs, warmMs, slowPxS, restMs } (KernelScope's ui.tipOpenMs, ui.tipWarmMs,
    // ui.tipSlowPxS in px a second, ui.tipRestMs); a missing or bad value keeps the last, and so does a wait over
    // MAX_WAIT_MS (past 2^31 - 1 ms a timer fires at once)
    setTiming({ openMs, warmMs, slowPxS, restMs } = {}) {
      const num = (v, least, most) => {
        const n = v == null || v === "" ? NaN : +v;
        return Number.isFinite(n) && n >= least && n <= most ? n : null;
      };
      const open = num(openMs, 0, MAX_WAIT_MS), warmFor = num(warmMs, 0, MAX_WAIT_MS);
      const slow = num(slowPxS, 1, Infinity), rest = num(restMs, 1, MAX_WAIT_MS);
      if (open != null) OPEN_MS = open;
      if (warmFor != null) WARM_MS = warmFor;
      if (slow != null) SLOW_PX_MS = slow / 1000;
      if (rest != null) REST_MS = rest;
    },
    fast: () => fast(),
    markOpened(owner = "page") { holders.add(owner); warm = true; clearTimeout(cooldown); },
    markClosed(owner = "page") {
      holders.delete(owner);
      if (holders.size) return;
      clearTimeout(cooldown);
      cooldown = setTimeout(() => { warm = false; }, WARM_MS);
    },
    // skip(el) keeps a title from opening (its native bubble stays suppressed); decorate(tip, el) adds to a tip before
    // it is measured (data-through on the tip: the card takes the pointer only on its controls); hide() closes it.
    skip: null,
    decorate: null,
    hide: () => hide(),
    enabled: () => mode !== "off",
    mode: () => mode,
    // "ask", "fade", "on" or "off"; false is "off" and any other value "on" (the viewer's two-state switch passes
    // booleans)
    setMode(m) {
      m = m === false || m === "off" ? "off" : m === "ask" || m === "fade" ? m : "on";
      if (m === mode) return;
      const was = mode;
      mode = m;
      dropAsk();
      fadeOff();                          // a tip that was fading stays, as the new mode's tips do
      for (const stop of [...fadingCards.values()]) stop();   // and so does a latch card
      document.documentElement.classList.toggle("tips-off", m === "off");
      if (m !== "off") {
        if (was !== "off") return;
        unmute();
        // a target still current (leaving it clears cur) is entered again: its ancestors' titles are parked, and
        // its tip opens
        const el = cur, key = byKey;
        if (el && el.isConnected) { hide(); enter(el, lastX, key); }
        return;
      }
      // the open tip goes; a target still under the pointer keeps its title parked
      const el = cur;
      hide();
      if (el && el.isConnected && el.matches(":hover")) mute(el);
      for (const l of [...litTips]) l.now();
    },
    // A tap on a hybrid touch screen fires a compatibility mouseover: ignore what comes within TOUCH_MS of one.
    byTouch: () => Date.now() - touchedAt < TOUCH_MS,
    // Hover intent for a card or a lit row, on the tip's clock. set(v): cold, after OPEN_MS; lit or warm, at once. set(null)
    // clears after grace, then the page stays warm. { warms: false } (a highlight) warms only itself, so titles under a
    // lit row keep their delay. { tip } items open nothing while the master switch is off. { direct } cards open
    // in "ask" mode as they do in "on", with no "?" first (the Warp timeline's hover card).
    // { card }: a function that returns the card's element. In "fade" such a card, lit by a hover, fades as a title's
    // tip does, and like that tip it fades away unless the pointer reaches it, then stays under the pointer. It waits
    // fadeMs, fades over FADE_OUT_MS and closes, and is not shown again for the same v until
    // the owner asks for something else. While it is up it takes the pointer. The pointer on it stops the fade, and
    // what the owner asks meanwhile (null, as the pointer left its target) waits until the pointer leaves the card:
    // then the owner's last ask goes through, and if that is the card's own v the card waits and fades again. A press
    // on the card, or the owner's light(), pins it: it stops fading and closes as in "on". `kept` says the latch keeps
    // the card although its owner asked for something else, so an owner that also hides its card itself waits.
    // { follows }: the card sits beside the pointer and follows it (the CUDA Trace cell card, the Warp timeline's), so
    // the pointer meets it only by chance, clamped at the window's edge: it fades, and never takes the pointer.
    latch(apply, grace = 0, { warms = true, tip = warms, direct = false, card = null, follows = false } = {}) {
      // last: what the owner asked for last, applied once its touched "?" goes; spent: what a "?" offered and saw fade
      // out untouched while the owner still asked for it, or what faded out, which shows nothing more until the owner
      // asks for something else (an owner that asks on every move inside one target gets one "?" per entry, as a title
      // does)
      let lit = null, want = null, openT = null, closeT = null, selfWarmUntil = 0, slow = null, last = null, spent = null;
      // the card in "fade": taken, the card while it is up (it takes the pointer); its fade's timers; onCard, the
      // pointer is on it; bridgeT, the wait for a pointer crossing the gap to it; pinned, a press stopped its fade;
      // settling, the owner's last ask is going through, so it is not held at the gap again
      let taken = null, fadeT = [], onCard = false, bridgeT = null, pinned = false, settling = false;
      const owner = {};
      const keeps = () => onCard || bridgeT !== null;
      // the fade stops, and the card's look comes back
      const stopFade = () => {
        fadeT.forEach(clearTimeout);
        fadeT = [];
        if (taken) { taken.style.transition = ""; taken.style.opacity = ""; }
      };
      const fadeWait = () => {
        stopFade();
        if (!taken || pinned || onCard) return;
        const el = taken;
        fadeT = [setTimeout(() => {
          fadeOut(el);
          fadeT = [setTimeout(() => {
            const v = lit;
            clearTimeout(closeT);
            clear();                                // hidden first, its look restored after, so it does not flash
            spent = v;
          }, FADE_OUT_MS)];
        }, fadeMs)];
      };
      const bridge = () => { bridgeT = setTimeout(() => { bridgeT = null; settle(); }, BRIDGE_MS); };
      // nothing keeps the card now: the owner's last ask goes through, and the card's own v waits again. Just off the
      // card, a null waits BRIDGE_MS for the pointer to reach the target, so the card does not blink on the way back;
      // the pointer leaves the card near its edge whichever way it goes, so a card left the other way closes that late.
      const settle = (gap = false) => {
        if (!taken || keeps()) return;
        if (last === lit) { fadeWait(); return; }
        if (gap && last == null && nearCard(taken)) { bridge(); return; }
        settling = true;
        try { api.set(last); } finally { settling = false; }
      };
      const onEnter = () => { onCard = true; clearTimeout(bridgeT); bridgeT = null; stopFade(); };
      // after this move's other events, so an owner that hears the pointer come back on its target has asked again
      const onLeave = () => { onCard = false; setTimeout(() => settle(true), 0); };
      const onPress = () => { pinned = true; stopFade(); };
      const release = () => {
        stopFade();
        clearTimeout(bridgeT); bridgeT = null; onCard = false;
        if (!taken) return;
        taken.style.pointerEvents = "";
        taken.removeEventListener("pointerenter", onEnter);
        taken.removeEventListener("pointerleave", onLeave);
        taken.removeEventListener("pointerdown", onPress);
        fadingCards.delete(taken);
        taken = null;
      };
      // a new mode: the card stays as that mode's cards do, and an ask it held back goes through
      const leaveFade = () => { const held = keeps(); release(); if (held) queueMicrotask(() => api.set(last)); };
      const takeCard = () => {
        release();
        const el = card && mode === "fade" && lit !== null ? card() : null;
        if (!el || !el.isConnected || !el.getClientRects().length) return;     // none, or the owner showed nothing
        taken = el;
        if (!follows) {
          el.style.pointerEvents = "auto";
          el.addEventListener("pointerenter", onEnter);
          el.addEventListener("pointerleave", onLeave);
          el.addEventListener("pointerdown", onPress);
        }
        fadingCards.set(el, leaveFade);
        fadeWait();
      };
      const show = (v, press = false) => {
        lit = v; pinned = press;
        if (tip) litTips.add(api);
        if (warms) KT.markOpened(owner);
        apply(v);
        takeCard();
      };
      // "ask": touching the "?" shows v at once. While the touched "?" is up the card stays, and however the "?"
      // goes (left, a press, Escape, a scroll, a newer "?") the owner's last ask is applied: null closes v.
      const offerFor = v => offer(owner, v, () => { drop(); show(v); }, () => api.set(last),
                                  () => { if (last === v) spent = v; });
      const mine = () => !!ask && ask.owner === owner;
      // A tip waits for a slow pointer; what it showed goes meanwhile, so a sweep leaves no stale card. One that
      // waited out OPEN_MS (cold) offers the "?" instead in "ask" mode.
      const open = (v, cold) => {
        const go = () => (cold && tip && !direct && mode === "ask" && !warm ? offerFor(v) : show(v));
        if (!tip || !fast()) { go(); return; }
        if (lit !== null) { clearTimeout(closeT); clear(); }
        want = v;
        slow = whenSlow(() => { slow = null; want = null; if (mode !== "off") go(); });
      };
      const clear = () => {
        closeT = null;
        if (lit === null) return;
        lit = null; litTips.delete(api); apply(null);
        release();
        pinned = false;
        if (warms) KT.markClosed(owner); else selfWarmUntil = Date.now() + WARM_MS;
      };
      const drop = () => { clearTimeout(openT); openT = null; want = null; if (slow) { slow(); slow = null; } };
      const api = {
        set(v) {
          if (v != null && tip && mode === "off") v = null;
          last = v;
          // "fade": the pointer is on the card, or on its way across the gap to it (a null with the pointer that near):
          // the ask waits until the pointer leaves the card (settle)
          // back on its target across the gap: the bridge is over, and a card that left the pointer waits and fades again
          if (taken && v === lit && bridgeT !== null) {
            clearTimeout(bridgeT); bridgeT = null;
            if (!fadeT.length) fadeWait();
          }
          if (taken && v !== lit) {
            if (onCard) return;
            if (bridgeT !== null) {
              if (v == null) return;                       // still crossing
              clearTimeout(bridgeT); bridgeT = null;        // on to another target, which goes through
            } else if (v == null && !follows && !settling && nearCard(taken)) { bridge(); return; }
          }
          // the pointer is on its touched "?" (an owner listening to the whole page hears the pointer leave its
          // target for it): the card stays until the "?" goes
          if (mine() && ask.touched) return;
          // its "?" offers something else: the pointer moved on to another target (the way to the "?" is the "?"'s
          // own, so not on that way), whose card the owner may have written already, so the "?" would open that
          if (v != null && mine() && ask.key !== v) dropAsk();
          if (v != null && v === spent) return;
          spent = null;
          if (v != null) {
            // a tap is no hover, and what a hover lit before it goes
            if (KT.byTouch()) { drop(); clearTimeout(closeT); clear(); return; }
            // back on what is lit before its grace ran out: it stays lit
            if (v === lit) { clearTimeout(closeT); closeT = null; return; }
            // its "?" is up: it stays where it is, on its own clock
            if (mine() && ask.key === v) { drop(); return; }
            // the pending one again keeps its clock, unless the page warmed meanwhile
            if (v === want && !warm && Date.now() >= selfWarmUntil) return;
          }
          if (v == null) {
            drop();
            if (lit !== null && closeT === null) {
              if (grace > 0) closeT = setTimeout(clear, grace); else clear();
            }
            return;
          }
          clearTimeout(closeT); closeT = null;
          if (lit !== null || warm || Date.now() < selfWarmUntil) { drop(); open(v); return; }
          drop();                          // a card still waiting for a slow pointer is for an older target
          want = v;
          // A wait ending after the switch went off opens nothing.
          openT = setTimeout(() => { const w = want; openT = null; want = null; if (w != null && (mode !== "off" || !tip)) open(w, true); }, OPEN_MS);
        },
        // its "?" goes too: the target it offered is gone (a redraw, a press)
        now() { last = spent = null; drop(); if (mine()) dropAsk(); clearTimeout(closeT); clear(); },
        // v is lit at once, with no rest, however cold the page is: the reader pressed on it (hoverintent.js). For a
        // highlight's latch ({ tip: false }), which has no "?" to drop.
        light(v) {
          last = v; drop(); clearTimeout(closeT); closeT = null;
          if (v !== lit) show(v, true); else { pinned = true; stopFade(); }
        },
        get value() { return lit; },
        get kept() { return taken !== null && keeps(); },
        get pending() { return openT !== null || closeT !== null || slow !== null || (mine() && !ask.touched); },
      };
      return api;
    },
    // Every hover box fits the window (the section "inside the window" below): fit(el, at, o) sizes and places a
    // shown, fixed box; fitSize(el) and fitAt(w, h, at, o) are its two halves, for a card that follows the pointer
    // and measures once per content.
    fit: (el, at, o) => fit(el, at, o),
    fitSize: (el) => fitSize(el),
    fitAt: (w, h, at, o) => fitAt(w, h, at, o),
  };
  const hoverMedia = window.matchMedia?.("(any-hover: hover)");

  let tip = null, cur = null, timer = null, lastX = 0, described = false, closeTimer = null, slowShow = null;
  // when the pointer (or focus) reached the current target, and how long it must rest there before a through card
  // opens: OPEN_MS, NEIGHBOUR_MS beside an open card, 0 for a control that already waited to take over
  let enteredAt = 0, needRest = OPEN_MS;
  let clickedAt = null;
  // where the target sat when it was entered or shown (the scroll rule below)
  let curAt = null;
  const atOf = (el) => { const r = el.getBoundingClientRect(); return [r.left, r.top]; };
  // card: the open tip takes the pointer; pressedIn: a press that began on it is still down (a selection drag);
  // ownClick: the click to come is that press's; byKey: the keyboard opened it, so it stays wherever the pointer goes;
  // through: a hook marked the card data-through, so only its controls take the pointer and the rest of its box
  // passes it to what it covers
  let card = false, pressedIn = false, ownClick = false, byKey = false, through = false;
  const CONTROL = "a[href], button, input, select, textarea, summary, [tabindex]";
  // The press that began on the card is still down (a selection running past its edge). The button decides, not a
  // mouseup: a native drag ends with none. A script's event says nothing about the button.
  const pressing = (e) => {
    if (pressedIn && e.isTrusted && !(e.buttons & 1)) press(false);
    return pressedIn;
  };
  // While it is down the page around the card takes no selection, so a drag past the card's edge selects the
  // card's text to its end, not the page's.
  function press(on) {
    pressedIn = on;
    document.body.style.userSelect = on ? "none" : "";
    if (tip) tip.style.userSelect = on ? "text" : "";
  }

  // A modal <dialog> paints in the top layer: a tip must live inside it to show over it.
  const homeOf = (el) => (el && el.closest("dialog[open]")) || document.body;
  // CSS zoom: rects and the pointer are in screen px, lengths in the page's.
  const pageK = () => (parseFloat(document.documentElement.style.zoom) || 1) ** -1;
  function ensureTip(host) {
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "kt-tip"; tip.id = "ktTip";
      tip.setAttribute("role", "tooltip");
      tip.hidden = true;
    }
    const home = homeOf(host);
    if (tip.parentNode !== home) home.appendChild(tip);
    return tip;
  }

  // ---- inside the window: no tip or card, the CUDA Trace's included, opens where the window's edge would cut it
  // off. One rule for this layer's tips and for
  // the cards the panes place themselves (the CUDA Trace cell card, the Warp timeline's hover card, the SASS pane's
  // block card and column key). A box wider or taller than the window less FIT_M at each edge is capped to it and
  // scrolls inside itself. At a point (the pointer) it opens below and right of it, and above or left of it where
  // that side has no room; at a box (its target) it opens under it, else above it. It is then shifted to lie inside
  // the window, FIT_M from each edge. A box opened by a target that fits neither under nor above it is capped to the
  // roomier of the two, so it never covers its target (a tip so capped scrolls, which makes it a card that would take
  // the pointer from under the reader), unless that room is under a third of the window (a target nearly as tall as
  // the window). One opened at the pointer lets the pointer through, so it is capped to the window only, and where it
  // fits on neither side it is shifted over the pointer.
  const FIT_M = 8;
  // Caps el (shown, position: fixed) to the window, or to maxH px of height, after putting back what an earlier fit
  // capped, so that its stylesheet sizes it whenever it fits. It is measured at the window's top left, where nothing
  // squeezes it. The caps are whole px, since offsetWidth and offsetHeight round: under a fractional cap a box could
  // measure half a px over its room and be moved off its side. -> [w, h], its size in the page's px.
  function fitSize(el, k = pageK(), maxH = window.innerHeight * k - 2 * FIT_M) {
    if (el._ktFit) { Object.assign(el.style, el._ktFit); el._ktFit = null; }
    el.style.left = "0px"; el.style.top = "0px";
    const W = Math.floor(window.innerWidth * k - 2 * FIT_M), H = Math.floor(maxH);
    // a cap beats the stylesheet's least size too (the SASS block card's min-width), or a narrow window would not
    // hold the box
    const cap = (most, least, px) => {
      if (!el._ktFit) {
        const s = el.style;
        el._ktFit = { maxWidth: s.maxWidth, maxHeight: s.maxHeight, minWidth: s.minWidth, minHeight: s.minHeight,
                      overflow: s.overflow, boxSizing: s.boxSizing };
        s.boxSizing = "border-box"; s.overflow = "auto";
      }
      el.style[most] = px + "px"; el.style[least] = "0px";
    };
    if (el.offsetWidth > W) cap("maxWidth", "minWidth", W);      // first, since a narrower box wraps taller
    if (el.offsetHeight > H) cap("maxHeight", "minHeight", H);
    return [el.offsetWidth, el.offsetHeight];
  }
  // A box has a bottom; a point {x, y} has none (a DOMRect has an x too, so x tells nothing).
  const isPoint = (at) => at.bottom == null;
  // -> [left, top] in the page's px for a w by h box. at is a point {x, y} or a box {left, top, bottom} (a DOMRect),
  // and o.left a box's left (its own left when none), all in screen px. A point's box opens o.dx right of it and
  // o.dy below it (14 and 16 px); a box's opens o.gap under it (6 px).
  function fitAt(w, h, at, o = {}, k = pageK()) {
    const m = FIT_M, W = window.innerWidth * k, H = window.innerHeight * k;
    let left, top;
    if (isPoint(at)) {
      const x = at.x * k, y = at.y * k, dx = o.dx ?? 14, dy = o.dy ?? 16;
      left = x + dx + w <= W - m ? x + dx : x - dx - w;
      top = y + dy + h <= H - m ? y + dy : y - dy - h;
    } else {
      const gap = o.gap ?? 6, under = at.bottom * k + gap;
      left = (o.left ?? at.left) * k;
      top = under + h <= H - m ? under : at.top * k - gap - h;
    }
    return [Math.max(m, Math.min(left, W - w - m)), Math.max(m, Math.min(top, H - h - m))];
  }
  // fitSize for a box opened by the box `at` (its target), with fitAt's o: one too tall for either side of its
  // target is capped to the roomier side.
  function fitSizeBy(el, at, o = {}, k = pageK()) {
    const size = fitSize(el, k), H = window.innerHeight * k, gap = o.gap ?? 6;
    const room = Math.max(H - FIT_M - (at.bottom * k + gap), at.top * k - gap - FIT_M);
    return size[1] > room && room >= H / 3 ? fitSize(el, k, room) : size;
  }
  function fit(el, at, o) {
    const k = pageK(), [w, h] = isPoint(at) ? fitSize(el, k) : fitSizeBy(el, at, o, k);
    const [left, top] = fitAt(w, h, at, o, k);
    el.style.left = left + "px"; el.style.top = top + "px";
    return [left, top];
  }

  // touched: the reader moved onto the target's "?", so the tip opens now
  function show(touched) {
    if (!cur || !cur.isConnected) return;
    const text = cur.getAttribute("data-kstip") || "";
    if (!text.trim() || mode === "off" || (KT.skip && KT.skip(cur))) return;
    const r = cur.getBoundingClientRect(), m = 8;
    if (r.width === 0 && r.height === 0) return;   // hidden by a modal/re-render
    curAt = [r.left, r.top];
    // "ask": a cold hover offers the "?" (the keyboard and a warm page open the tip); one up for this target stays
    if (mode === "ask" && !touched && !byKey && !warm) {
      // a touched one that the pointer left the page from takes its tip along: no mouseover follows to close it, and
      // the page's mouseout hears the "?", not the target
      if (!ask || ask.key !== cur) {
        const el = cur, x = lastX;
        offer("title", el, () => reveal(el, x), () => {
          if (cur === el && !document.documentElement.matches(":hover")) hide();
        });
      }
      return;
    }
    const k = pageK();
    const t = ensureTip(cur);
    t.textContent = text;
    delete t.dataset.through;
    if (KT.decorate) KT.decorate(t, cur);
    // A through card waits for a pointer that rests on its target, warm page or not: OPEN_MS there, then a slow
    // pointer. A pointer that only passes over the target on its way to a control beyond it opens none; beside an
    // open card the rest is NEIGHBOUR_MS, so the next card opens almost at once but a sweep past it opens nothing.
    const rest = needRest - (Date.now() - enteredAt);
    if (t.dataset.through === "true" && !byKey && rest > 0) {
      if (!t.hidden) { t.hidden = true; KT.markClosed("title"); }
      timer = setTimeout(() => { timer = null; slowShow = whenSlow(() => { slowShow = null; show(); }); }, rest);
      return;
    }
    t.dataset.instant = warm ? "true" : "false";
    // A file's comment block gets the wide, code-shaped box.
    t.dataset.block = text.indexOf("\n") >= 0 ? "true" : "false";
    t.hidden = false;
    // "fade": the pointer's tip is a card whatever it holds, so the reader can go onto it. A help card that would
    // let the pointer through takes it here too, since going onto the tip is what keeps it. The keyboard's tip stays
    // as in "on": it has no pointer to go onto it.
    const fades = mode === "fade" && !byKey;
    // A menu item the keyboard walked to: under the item its tip covered the next rows, where the arrow keys go
    // next, so it sits beside the menu, level with the item (right of it, else left; under it when neither fits).
    // Every tip inside a floating box marked data-tip-beside (the Warp timeline's pinned tip, the source stack) sits
    // beside it the same way, rather than over the box's next lines, and above the box (else below it) when neither
    // side fits.
    const beside = cur.closest(byKey ? "[role=menu], [data-tip-beside]" : "[data-tip-beside]");
    // Under the target, else above it, at the pointer's x. A touched "?" stays as the tip's handle, beside the target,
    // so the tip opens clear of both.
    const a = ask && ask.touched && ask.key === cur ? ask.node.getBoundingClientRect() : null;
    const box = a ? { left: r.left, top: Math.min(r.top, a.top), bottom: Math.max(r.bottom, a.bottom) } : r;
    // capped to the window ("inside the window"); one that then scrolls is a card the reader can scroll (setCard)
    const [w, h] = fades || beside ? fitSize(t, k) : fitSizeBy(t, box, {}, k);
    setCard(t, fades);
    let [left, top] = fitAt(w, h, box, { left: lastX }, k);
    if (fades) [left, top] = touching(r, w, h, k, m);
    else if (beside) {
      const b = beside.getBoundingClientRect(), after = b.right * k + 6, before = b.left * k - w - 6;
      const side = after + w <= window.innerWidth * k - m ? after : before >= m ? before : null;
      if (side !== null) { left = side; top = Math.max(m, Math.min(r.top * k, window.innerHeight * k - h - m)); }
      else if (beside.matches("[data-tip-beside]")) {
        const above = b.top * k - h - 6;
        top = above >= m ? above : Math.min(b.bottom * k + 6, window.innerHeight * k - h - m);
      }
    }
    t.style.left = left + "px"; t.style.top = top + "px";
    fading = fades;
    if (fades) fadeFrom(); else fadeStop();
    // Keep the accessible description the removed title provided.
    const ids = (cur.getAttribute("aria-describedby") || "").split(new RegExp("\\s+")).filter(Boolean);
    if (!ids.includes(t.id)) {
      cur.setAttribute("aria-describedby", [...ids, t.id].join(" "));
      described = true;
    }
    KT.markOpened("title");
  }

  // What the open tip takes of the pointer: a card all of it (a fading tip is always one), a through card only on its
  // controls, a plain tip nothing.
  function setCard(t, fades) {
    const scrolls = t.scrollHeight > t.clientHeight + 1;
    card = fades || !!t.querySelector(CONTROL) || scrolls;
    t.dataset.card = card ? "true" : "false";
    through = card && !fades && t.dataset.through === "true";
    // A through card that scrolls (capped to the window, "inside the window") takes the pointer on its whole box,
    // since only a pointer on it can scroll it to the rest of its text and its controls. It stays a through card
    // otherwise: the way to it and the box around it and its target hold it as they hold any through card.
    const passes = through && !scrolls;
    t.style.pointerEvents = card && !passes ? "auto" : "none";
    if (passes) for (const c of t.querySelectorAll(CONTROL)) c.style.pointerEvents = "auto";
  }

  // The current target stops naming the tip as its description.
  function undescribe() {
    if (!described) return;
    const ids = (cur.getAttribute("aria-describedby") || "").split(new RegExp("\\s+")).filter(id => id && id !== tip.id);
    if (ids.length) cur.setAttribute("aria-describedby", ids.join(" "));
    else cur.removeAttribute("aria-describedby");
    described = false;
  }

  function hide() {
    clearTimeout(closeTimer);
    clearTimeout(timer); timer = null;
    if (pressedIn) press(false);
    card = byKey = through = fading = false;
    fadeStop();
    dropTake();
    if (slowShow) { slowShow(); slowShow = null; }
    if (watch) { retitled(watch.takeRecords(), true); watch.disconnect(); }
    unparkAbove();
    if (cur) {
      undescribe();
      const saved = cur.getAttribute("data-kstip");
      if (saved != null) {
        if (!cur.getAttribute("title")) cur.setAttribute("title", saved);
        cur.removeAttribute("data-kstip");
      }
      cur = null;
    }
    if (tip && !tip.hidden) { tip.hidden = true; KT.markClosed("title"); }
  }

  function enter(el, x, key, restMs = OPEN_MS) {
    cur = el; lastX = x; curAt = atOf(el); byKey = !!key; enteredAt = Date.now(); needRest = restMs;
    const title = el.getAttribute("title");
    if (title != null) {
      el.setAttribute("data-kstip", title);
      el.removeAttribute("title");
    }
    parkAbove(el);
    watchTitles(el);
    const go = () => { slowShow = whenSlow(() => { slowShow = null; show(); }); };
    if (warm) { go(); return; }
    timer = setTimeout(() => { timer = null; go(); }, OPEN_MS);
  }
  // The reader moved onto el's "?": its tip opens now, el entered again (with no rest to wait out) if the pointer
  // left it on the way.
  function reveal(el, x) {
    if (cur !== el) { hide(); enter(el, x, false, 0); }
    clearTimeout(timer); timer = null;
    if (slowShow) { slowShow(); slowShow = null; }
    show(true);
  }

  // ---- the "?" ("ask" mode), one on the page at a time. A tip or card that would open cold offers it instead, level
  // with the pointer and left or right of its target, never above or below it: left after a move to
  // the right, so the move does not run onto it, and right after any other. It sits just past the target's edge on
  // that side, or, when that edge is more than ASK_NEAR_PX from the pointer (a wide row), over the target, and its
  // near edge is never less than ASK_GAP_PX from the pointer. Moving onto it
  // opens the tip at once (open), which warms the page, so a neighbour then opens at once as in "on". Left alone it
  // fades from fadeMs and is gone FADE_OUT_MS later. A press, Escape, a scroll that moves its target (or, for a key
  // that is no element, what was under the pointer), blur, resize, a mode change or a newer "?" drops it, and so does
  // the pointer leaving it once touched. It takes the pointer, as a card does: the pointer resting on it is past the
  // target's edge, often over the next row, and only a node of its own keeps that row's hover (its tip, its owner's
  // card, its native title bubble) from replacing the tip the reader asked for. A click on it is for the target whose
  // tip it shows, so the "?" takes no click meant for the page and needs no shield over it: the "?" and its tip
  // go, and the click lands on the target at the point the "?" was offered from, so reading a band's tip and clicking
  // pins that band, not the next row's under the "?". The way to it is its own too: a transparent strip of its height
  // (its reach) spans the gap between it and the target's edge when it sits past that edge (for a key that is no
  // element, the pointer's point), so a pointer on its way to the "?" crosses nothing the page could hover (the next
  // control, the frame of the bracket around a timeline band), which could neither offer its own "?" nor rewrite the
  // card the "?" opens. The reach takes the pointer without touching the "?", and leaving the reach or the "?"
  // untouched drops it; once the "?" goes, the browser hovers whatever is under the pointer as ever.
  // The wait before it fades and the fade itself are fadeMs and FADE_OUT_MS, at the top of this file.
  // its size and its distance from the pointer, one for every kind of tip (noticeably larger than before, and a bit
  // further away, so the pointer meets it less by mistake), in a tip's own em: a box 2.25 of it whose "?" is 1.4 of it
  // (27 px and 17 px beside a 12 px tip, where they were 18 px and 12 px), its near edge 12 px from the pointer or
  // more; a target's edge further than ASK_NEAR_PX from the pointer is too far to put the "?" past
  const ASK_BOX_EM = 2.25, ASK_FONT_EM = 1.4, ASK_GAP_PX = 12, ASK_NEAR_PX = 80;
  // A fade takes FADE_OUT_MS under reduced motion too, since it moves nothing (a fade was smooth in Chrome but
  // not in a Firefox that asked for reduced motion, where a tip stepped to .3 and then went). The transition is
  // important, so the stylesheets' rule that drops every transition under reduced motion (style.css) leaves it be.
  function fadeOut(el) {
    el.style.setProperty("transition", `opacity ${FADE_OUT_MS}ms linear`, "important");
    el.style.opacity = "0";
  }
  let ask = null;
  // the mouse buttons held now: a drag (a selection, a splitter) gets no "?", which would take it over (a press drops
  // one already up)
  let buttons = 0;
  for (const type of ["pointerdown", "pointermove", "pointerup"])
    document.addEventListener(type, (e) => {
      buttons = e.buttons;
      // a press drops the "?" here, since an owner that cancels pointerdown (a floating box's handle) sends no
      // mousedown; a press on the "?" itself is its own (mousedown)
      if (type === "pointerdown" && ask && !ask.node.contains(e.target)) dropAsk();
    }, true);
  // open(): it was touched; left(): a touched one went; gone(): it faded out untouched
  function dismissAsk() { if (ask) parked = true; dropAsk(); }
  // -> the "?" it offered, or null
  function offer(owner, key, open, left, gone) {
    dropAsk();
    if (buttons || parked) return null;
    const el = key instanceof Element ? key : null;
    // what the scroll rule watches: the target, or for a key that is no element (a timeline band) what is under the
    // pointer, so another pane's scroll (the SASS listing following the hover) leaves the "?" alone
    const anchor = el || document.elementFromPoint(mx, my);
    const node = document.createElement("div");
    node.className = "kt-tip kt-ask";      // the surface's tip colours; its own size, and it takes the pointer
    const glyph = node.appendChild(document.createElement("span"));
    glyph.textContent = "?";
    glyph.style.fontSize = ASK_FONT_EM + "em";
    // the box is the one thing the pointer meets: a pointer that came in over the box's side and went on onto the
    // glyph was a new arrival on no target, which closed the tip the box had just opened
    glyph.style.pointerEvents = "none";
    node.setAttribute("aria-hidden", "true");
    node.style.cssText = `padding:0;width:${ASK_BOX_EM}em;height:${ASK_BOX_EM}em;display:flex;align-items:center;` +
      "justify-content:center;font-weight:700;cursor:help;pointer-events:auto;opacity:.7";
    homeOf(anchor).appendChild(node);
    const k = pageK(), nb = node.getBoundingClientRect(), w = nb.width, h = nb.height;
    const r = el ? el.getBoundingClientRect() : { left: mx, right: mx };
    // its near edge when it sits right of the pointer, and when left: on the target's edge on that side while that
    // edge is within ASK_NEAR_PX of the pointer, else over the target; ASK_GAP_PX from the pointer at the least
    const onRight = Math.max(r.right - mx <= ASK_NEAR_PX ? r.right : mx, mx + ASK_GAP_PX);
    const onLeft = Math.min(mx - r.left <= ASK_NEAR_PX ? r.left : mx, mx - ASK_GAP_PX);
    const toLeft = rightward ? onLeft - w >= 0 : onRight + w > window.innerWidth;
    const x = Math.max(0, Math.min(toLeft ? onLeft - w : onRight, window.innerWidth - w));
    const y = Math.max(0, Math.min(my - h / 2, window.innerHeight - h));
    node.style.left = x * k + "px";
    node.style.top = y * k + "px";
    // its reach: a fixed strip of its height from 1 px inside its own edge to the target's edge (for a key that is no
    // element, the pointer), never over the pointer: 1 px short of it, since a mouse event's clientX is a whole pixel
    // while the pointer may sit up to a pixel past it (a strip 1/16 px from the pointer's pixel covered a pointer half
    // a pixel on, whose editor then heard it leave and closed the card the "?" waited for), and past any layout
    // rounding, so neither page zoom nor a UI scale leaves an overlap; the pixel between is the
    // pointer's own target
    const edge = toLeft ? Math.min(el ? r.left : mx, mx - 1) : Math.max(el ? r.right : mx, mx + 1);
    const from = toLeft ? x + w - 1 : edge, to = toLeft ? edge : x + 1;
    const reach = to - from > 1 ? node.appendChild(document.createElement("span")) : null;
    if (reach) reach.style.cssText = `position:fixed;top:${y * k}px;height:${h * k}px;left:${from * k}px;width:${(to - from) * k}px`;
    const a = { node, reach, owner, key, anchor, at: anchor && atOf(anchor), from: [mx, my], touched: false, open, left,
                timers: [setTimeout(() => fadeOut(node), fadeMs),
                         setTimeout(() => { dropAsk(); if (gone) gone(); }, fadeMs + FADE_OUT_MS)] };
    node.addEventListener("mouseleave", () => { if (ask === a) dropAsk(); });
    // a wheel over it is for its target's pane, which it sits outside of, so the turn would scroll nothing: it goes,
    // and the turn goes to its target as the browser would send it there: first to the target's own handlers (Monaco
    // and the timeline scroll themselves), then, unless one took it, to the box that holds the target.
    // A zoom (ctrl or a pinch) that no handler takes stays the browser's, and the copy keeps the turn's modifier
    // keys, so an Alt or a ctrl turn zooms the timeline as it
    // would.
    node.addEventListener("wheel", (e) => {
      if (ask !== a) return;
      dropAsk();
      if (!anchor || !anchor.isConnected) return;
      const turn = { deltaX: e.deltaX, deltaY: e.deltaY, deltaMode: e.deltaMode, clientX: e.clientX, clientY: e.clientY,
                     shiftKey: e.shiftKey, altKey: e.altKey, ctrlKey: e.ctrlKey, metaKey: e.metaKey,
                     bubbles: true, cancelable: true };
      const copy = new WheelEvent("wheel", turn);
      // Monaco reads the legacy deltas, which Chrome gives a made event with the wrong sign: the real event's go along
      for (const k of ["wheelDelta", "wheelDeltaX", "wheelDeltaY"]) if (k in e) Object.defineProperty(copy, k, { value: e[k] });
      if (!anchor.dispatchEvent(copy)) { e.preventDefault(); return; }
      if (e.ctrlKey || e.metaKey) return;
      const box = scrollBoxOf(anchor, e.deltaX, e.deltaY);
      if (!box) return;
      e.preventDefault();
      const px = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? box.clientHeight : 1;
      box.scrollBy(e.deltaX * px, e.deltaY * px);
    }, { passive: false });
    // the pointer on it is its own: an owner whose pane holds it (a box, a grid that finds its cell by the pointer's
    // place) never hears it there; on the "?" proper, past its reach, it is touched
    for (const type of ["pointerover", "pointermove", "pointerout", "mouseover", "mousemove", "mouseout"])
      node.addEventListener(type, (e) => {
        e.stopPropagation();
        if (type === "mouseover" && e.target !== reach && ask === a) touchAsk();
      });
    ask = a;
    return a;
  }
  // The nearest box at or around el that a turn of (dx, dy) still moves, or null.
  function scrollBoxOf(el, dx, dy) {
    for (let e = el; e; e = e.parentElement) {
      const s = getComputedStyle(e), scrolls = (o) => o === "auto" || o === "scroll";
      if (dy && scrolls(s.overflowY) && (dy > 0 ? e.scrollTop + e.clientHeight < e.scrollHeight : e.scrollTop > 0)) return e;
      if (dx && scrolls(s.overflowX) && (dx > 0 ? e.scrollLeft + e.clientWidth < e.scrollWidth : e.scrollLeft > 0)) return e;
    }
    return null;
  }
  function touchAsk() {
    if (ask.touched) return;
    ask.touched = true;
    ask.timers.forEach(clearTimeout);
    ask.node.style.transition = "none"; ask.node.style.opacity = "1";
    ask.open();
  }
  // A touched "?" hands its card back to its owner however it goes. left() runs after the event that dropped it, so
  // an owner that hears the pointer land back on the target first keeps its card.
  function dropAsk() {
    const a = ask;
    if (!a) return;
    ask = null;
    a.timers.forEach(clearTimeout);
    a.node.remove();
    if (a.touched && a.left) setTimeout(a.left, 0);
  }

  // ---- "fade" mode: a title's tip opens on the clock of "on", fades as the "?" does (from
  // fadeMs, gone FADE_OUT_MS later) and stays for as long as the pointer is on it. It is a card whatever it holds,
  // so its text can be selected, and it closes as a card does: when the pointer leaves it, on Escape, on a press
  // elsewhere. Back on its target from the tip, it fades again. One that faded out is not shown again until the
  // pointer leaves its target. Its near edge lies on the target's edge nearest the pointer, 1 px over it, so the
  // pointer reaches it without leaving the target, and never under the pointer; where that edge is more than
  // FADE_REACH_PX from the pointer (a tall target) the tip sits over the target, that far from the pointer. A side
  // with no room in the window gives way to the next nearest. A latch card that names its element fades too (latch's
  // { card }), and so does an editor's card (hoverintent.js), each on its own terms.
  const FADE_REACH_PX = 16;
  let fading = false, fadeT = [];
  // -> [left, top] of a w by h tip against the target's box r, in the page's px
  function touching(r, w, h, k, m) {
    const W = window.innerWidth * k, H = window.innerHeight * k;
    const x = Math.max(r.left, Math.min(mx, r.right)) * k, y = Math.max(r.top, Math.min(my, r.bottom)) * k;
    // the tip's near edge on one axis: the target's edge at `edge`, kept 2 px to FADE_REACH_PX from the pointer at p
    const near = (edge, p, dir) => p + dir * Math.max(2, Math.min(dir * (edge - p) - 1, FADE_REACH_PX));
    // along the edge it starts a little before the pointer, so a straight move across the edge lands on it
    const along = (p, size, max) => Math.max(m, Math.min(p - 12, max - size - m));
    const below = near(r.bottom * k, y, 1), above = near(r.top * k, y, -1) - h;
    const right = near(r.right * k, x, 1), leftOf = near(r.left * k, x, -1) - w;
    // each side: how far the target's edge is from the pointer, whether the tip fits there, and its place
    const sides = [
      [r.bottom * k - y, below + h <= H - m, along(x, w, W), below],
      [y - r.top * k, above >= m, along(x, w, W), above],
      [r.right * k - x, right + w <= W - m, right, along(y, h, H)],
      [x - r.left * k, leftOf >= m, leftOf, along(y, h, H)],
    ].sort((a, b) => a[0] - b[0]);
    // An edge less than 3 px from the pointer is too near: 1 px over it the tip would be under the pointer, and
    // 2 px from the pointer it would lie past the edge, across a gap that belongs to the next row.
    // The next nearest edge takes it, which puts the tip over the target, in the pointer's reach.
    const s = sides.find((s) => s[1] && s[0] >= 3) || sides.find((s) => s[1]) || sides[0];
    return [Math.max(0, Math.min(s[2], W - w)), Math.max(0, Math.min(s[3], H - h))];
  }
  function fadeStop() {
    fadeT.forEach(clearTimeout);
    fadeT = [];
    if (tip) { tip.style.transition = ""; tip.style.opacity = ""; }
  }
  function fadeFrom() {
    fadeStop();
    fadeT = [setTimeout(() => fadeOut(tip), fadeMs), setTimeout(fadedOut, fadeMs + FADE_OUT_MS)];
  }
  // The tip up now fades no more: the keyboard took it over, or the mode changed under it.
  // It was a card only so that the pointer could go onto it, so it is one no more unless what it holds makes it one.
  function fadeOff() {
    if (fading && tip && !tip.hidden) setCard(tip, false);
    fading = false;
    fadeStop();
  }
  // The tip goes and its target stays current, so the same hover shows it no second time, and the target no longer
  // names the hidden tip as its description. A tip that holds the focus (its link, its footer button) stays: hidden,
  // it would drop the focus to <body>. It closes as a card does, and fades again once the pointer is back on its
  // target with the focus elsewhere.
  function fadedOut() {
    if (tip.contains(document.activeElement)) { fadeStop(); return; }
    fadeOff();
    card = false;
    if (pressedIn) press(false);
    undescribe();
    if (!tip.hidden) { tip.hidden = true; KT.markClosed("title"); }
  }

  // While a target is current, the titles above it are parked too: the browser shows the nearest title up the chain,
  // so an ancestor's would open natively beside ours. Each keeps an empty title (an empty title stops the browser's
  // fallback, and an owner's change to it is a mutation the watch sees) with its text in data-kstip; hide() puts it back.
  let above = [];
  function parkAbove(el) {
    for (let a = el.parentElement; a; a = a.parentElement) {
      const t = a.getAttribute("title");
      if (!t) continue;
      a.setAttribute("data-kstip", t);
      a.setAttribute("title", "");
      above.push(a);
    }
  }
  function unparkAbove() {
    const was = above;
    above = [];
    for (const a of was) {
      const saved = a.getAttribute("data-kstip");
      if (saved == null) continue;
      if (a.getAttribute("title") === "") a.setAttribute("title", saved);
      a.removeAttribute("data-kstip");
    }
  }
  // An owner that writes a title while it is parked (a repaint, a state change) is heard. On the target a new text
  // is parked too, and an open tip shows it. On an ancestor a new text becomes what hide() puts back, and an emptied or
  // removed title stays the owner's: nothing is put back.
  let watch = null;
  function retitled(recs, closing) {
    const seen = new Set();
    for (const r of recs) {
      const el = r.target;
      if (seen.has(el)) continue;
      seen.add(el);
      const t = el.getAttribute("title");
      if (el === cur) {
        if (t == null) continue;
        el.setAttribute("data-kstip", t);
        el.removeAttribute("title");
        // a fading tip is a card only so the pointer can go onto it: it follows its target's title as a plain tip does
        if (!closing && tip && !tip.hidden && (!card || fading)) {
          if (!t.trim()) { hide(); return; }
          // One the pointer holds takes the new text where it is: placed again, it would move from under the pointer.
          // A text that makes its box smaller could leave the pointer outside it, so the box then moves just far
          // enough to keep the pointer 4 px inside.
          if (fading && !fadeT.length) {
            tip.textContent = t;
            if (KT.decorate) KT.decorate(tip, cur);
            const r = tip.getBoundingClientRect(), k = pageK();
            const dx = Math.min(0, mx - 4 - r.left) + Math.max(0, mx + 4 - r.right);
            const dy = Math.min(0, my - 4 - r.top) + Math.max(0, my + 4 - r.bottom);
            if (dx) tip.style.left = (r.left + dx) * k + "px";
            if (dy) tip.style.top = (r.top + dy) * k + "px";
          } else show();
        }
      } else if (above.includes(el)) {
        if (t) { el.setAttribute("data-kstip", t); el.setAttribute("title", ""); }
        else { el.removeAttribute("data-kstip"); above = above.filter((a) => a !== el); }
      }
    }
    // what this wrote is no owner's change
    if (watch) watch.takeRecords();
  }
  function watchTitles(el) {
    if (typeof MutationObserver !== "function") return;
    if (!watch) watch = new MutationObserver((recs) => retitled(recs, false));
    for (const e of [el, ...above]) watch.observe(e, { attributes: true, attributeFilter: ["title"] });
  }
  // An SVG <title> child shows natively, and the layer reads only title attributes: on hover it becomes its
  // element's title attribute, so ours shows instead.
  function liftSvgTitles(node) {
    for (let el = node; el instanceof SVGElement; el = el.parentElement) {
      for (const c of [...el.children]) {
        if (!(c instanceof SVGTitleElement)) continue;
        const t = c.textContent;
        if (t.trim() && !el.hasAttribute("title") && !el.hasAttribute("data-kstip")) el.setAttribute("title", t);
        c.remove();
      }
    }
  }
  // Off, every title up the chain and every SVG <title> is muted too (parked in data-kstip) until the next hover or on.
  let muted = [];
  function mute(node) {
    unmute();
    for (let el = node; el instanceof Element; el = el.parentElement) {
      const t = el.getAttribute("title");
      if (t != null) {
        el.setAttribute("data-kstip", t);
        el.removeAttribute("title");
        muted.push([el, null, null]);
      }
      // Only SVG elements have one; a listing's rows are not walked.
      if (el instanceof SVGElement) {
        for (const c of [...el.children]) {
          if (c instanceof SVGTitleElement) { muted.push([el, c, c.nextSibling]); c.remove(); }
        }
      }
    }
  }
  function unmute() {
    const was = muted;
    muted = [];
    for (const [el, node, next] of was) {
      if (node) el.insertBefore(node, next && next.parentNode === el ? next : null);
      else if (el !== cur && !el.getAttribute("title")) {
        const saved = el.getAttribute("data-kstip");
        if (saved != null) { el.setAttribute("title", saved); el.removeAttribute("data-kstip"); }
      }
    }
  }

  function targetOf(node) {
    if (!(node instanceof Element)) return null;
    const el = node.closest("[title], [data-kstip]");
    if (!el || el.closest(".monaco-editor, [data-native-tip]")) return null;
    return el;
  }

  document.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch") touchedAt = Date.now();
  }, true);
  document.addEventListener("mouseover", (e) => {
    if ((hoverMedia && !hoverMedia.matches) || KT.byTouch()) return;
    if (mode === "off") mute(e.target);
    else {
      if (muted.length) unmute();
      liftSvgTitles(e.target);
    }
    if (clickedAt && e.clientX === clickedAt[0] && e.clientY === clickedAt[1]) return;
    clickedAt = null;
    if (pressing(e)) return;
    clearTimeout(closeTimer);
    // on the card: one that was fading stays
    if (card && tip.contains(e.target)) { fadeStop(); dropTake(); return; }
    const el = targetOf(e.target);
    // back on the target from a fading tip that the pointer held: it fades again
    if (el === cur) { lastX = e.clientX; if (fading && !fadeT.length) fadeFrom(); dropTake(); return; }
    // Under a through card, or between it and its target, a control takes over once the pointer stays on it, so a
    // way across it to the card's button keeps the card. A control on the target's own row is a neighbour: its own
    // card needs only NEIGHBOUR_MS of rest (the rest rule in show()), a plain tip opens at once, warm.
    if (el && through && !byKey && onWay(e.clientX, e.clientY)) { takeOver(el, e.clientX); return; }
    // A fading tip lies on its target's edge, or, where no other place fits the window, a pixel or two past it. A
    // neighbour in that gap takes over only once the pointer stays on it, so a move across it reaches the tip.
    if (el && fading && !byKey && !tip.hidden && byTip(e.clientX, e.clientY)) { takeOver(el, e.clientX); return; }
    if (el) { const beside = card && !tip.hidden; hide(); enter(el, e.clientX, false, beside ? NEIGHBOUR_MS : OPEN_MS); }
    else if (!byKey) {
      if (through && onBox(e.clientX, e.clientY)) { dropTake(); return; }
      // a card waits a moment for the pointer crossing the gap onto it
      if (card) closeTimer = setTimeout(hide, 100);
      else hide();
    }
  }, true);
  // A through card holds while the pointer is within the box that spans its target and it (a diagonal way out of
  // the target's side included), and goes once the pointer is out. Its box takes no events, so a move tells.
  // within 4 px of the tip's box
  const byTip = (x, y) => {
    const r = tip.getBoundingClientRect();
    return x > r.left - 4 && x < r.right + 4 && y > r.top - 4 && y < r.bottom + 4;
  };
  const onBox = (x, y) => {
    const r = tip.getBoundingClientRect(), c = cur.getBoundingClientRect();
    return x > Math.min(r.left, c.left) - 8 && x < Math.max(r.right, c.right) + 8 &&
      y > Math.min(r.top, c.top) - 8 && y < Math.max(r.bottom, c.bottom) + 8;
  };
  // The way to the card: the box that spans the target and the card, from the target's edge that faces the card to
  // the card's far edge. A control there waits to take over; one level with the target (a neighbour) does not.
  const onWay = (x, y) => {
    const r = tip.getBoundingClientRect(), c = cur.getBoundingClientRect();
    if (x <= Math.min(r.left, c.left) - 8 || x >= Math.max(r.right, c.right) + 8) return false;
    return r.top + r.bottom >= c.top + c.bottom ? y >= c.bottom && y < r.bottom + 8 : y > r.top - 8 && y <= c.top;
  };
  // the pending takeover's cancel, and its control: one on the way to a through card the pointer is on now
  let takeover = null, takeEl = null;
  function dropTake() { if (takeover) { takeover(); takeover = null; } takeEl = null; }
  function takeOver(el, x) {
    dropTake();
    takeEl = el;
    let wait = null, slow = null;
    wait = setTimeout(() => {
      wait = null;
      slow = whenSlow(() => {
        slow = null; takeover = null; takeEl = null;
        if (el.isConnected && el.matches(":hover")) { hide(); enter(el, x, false, 0); }   // it rested already
      });
    }, OPEN_MS);
    takeover = () => { clearTimeout(wait); if (slow) slow(); };
  }
  document.addEventListener("pointermove", (e) => {
    if (!through || byKey || e.pointerType === "touch" || cur.contains(e.target) || tip.contains(e.target)) return;
    // a press that began on the card is a selection drag running past its edge, as mouseout and mouseover allow
    // (a through card that scrolls takes presses on its whole box)
    if (pressing(e)) return;
    // its touched "?" is the card's handle, and it sits beside the target, which may be the side away from the card
    if (ask && ask.touched && ask.node.contains(e.target)) return;
    // Still on the control a takeover waits for, but off the way to the card (no mouseover says so): that control
    // is a neighbour now, so it opens as a neighbour does rather than the card going with nothing in its place: a
    // plain tip at once (the page is warm), a help card of its own after NEIGHBOUR_MS of rest.
    if (takeEl && takeEl.contains(e.target) && !onWay(e.clientX, e.clientY)) {
      const el = takeEl;
      hide(); enter(el, e.clientX, false, NEIGHBOUR_MS);
      return;
    }
    if (!onBox(e.clientX, e.clientY)) hide();
  }, true);
  document.addEventListener("mouseout", (e) => {
    if (pressing(e) || !cur || byKey || !(cur.contains(e.target) || card && tip.contains(e.target))) return;
    const next = e.relatedTarget;
    if (next && (cur.contains(next) || card && tip.contains(next))) return;
    clearTimeout(closeTimer);
    if (card && next) closeTimer = setTimeout(hide, 100);
    else hide();
  }, true);
  // The reader's own action being handled now: a press, or a key that does
  // not walk the page (Enter or Space on an opener, a shortcut). Focus the
  // page moves meanwhile (a menu focusing its first item as it opens, a
  // dialog its first control) opens no tip: that tip sat 6 px under the
  // item, over the next one, and took the click meant for it. A key that
  // walks (Tab, an arrow, Home, End, Page Up/Down) still opens one, and so
  // does focus that comes with no input at all. The mark lasts until the
  // key is up or the task is over.
  const WALK_KEYS = new Set(["Tab", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
                             "Home", "End", "PageUp", "PageDown"]);
  let acting = false, walking = false;
  // Until the next walk, focus the page moves after such a key opens no tip either, however late it comes: an answer
  // handing the focus back is no reader walking there, and that tip sat over the rows they were reading.
  let keyed = false;
  const mark = (a, w) => {
    acting = a; walking = w;
    if (a || w) setTimeout(() => { acting = walking = false; }, 0);
  };
  window.addEventListener("keydown", (e) => { keyed = !WALK_KEYS.has(e.key); mark(keyed, !keyed); }, true);
  // Enter or Space on the target acts on it, as a press does (the mousedown below): its tip goes, or it stayed over
  // what the key opened (a <details> menu keeps the focus on its summary, under the tip).
  window.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && cur && cur.contains(e.target) && !(tip && tip.contains(e.target))) hide();
  }, true);
  // Space clicks on keyup: the click itself marks that action
  window.addEventListener("keyup", () => mark(false, false), true);
  window.addEventListener("mousedown", () => mark(true, false), true);
  window.addEventListener("click", () => mark(true, false), true);
  // Focus a repaint hands back opens none either: the focused control was
  // replaced (its node gone, the part of the page around it still there)
  // and code focused the new one, as the B menu does when a name or a
  // bookmark lands while it is open. The reader did nothing, unless a
  // walking key is being handled. A tip that showed, or was about to, for
  // the old node does so for the new one.
  let held = null;          // the last focused node, its ancestors, its tip
  function repainted(target) {
    const h = held, up = [];
    for (let a = target.parentElement; a && a !== document.body; a = a.parentElement) up.push(a);
    held = { node: target, up, tip: false, key: false };
    if (!h || h.node.isConnected || walking) return null;
    const home = h.up.find((a) => a.isConnected);
    return home && home.contains(target) ? h : null;
  }
  // The held node lets focus go as it is removed (the browser blurs it
  // while it is still in place) or as it stays (a blur, a move elsewhere).
  // One still on the page once the script is done hands nothing back, and
  // neither does one gone before the reader pressed or typed.
  function letGo(e) {
    const h = held;
    if (!h || h.node !== e.target) return;
    h.tip = !!cur && cur.contains(e.target) && (timer !== null || !!tip && !tip.hidden);
    h.key = h.tip && byKey;
    Promise.resolve().then(() => { if (held === h && h.node.isConnected) held = null; });
  }
  const forgetGone = () => { if (held && !held.node.isConnected) held = null; };
  window.addEventListener("keydown", forgetGone, true);
  window.addEventListener("pointerdown", forgetGone, true);
  document.addEventListener("focusin", (e) => {
    const gone = repainted(e.target);
    // Focus handed back by a popup Escape closed: no tip on the opener, or it would take the next Escape.
    const pe = popupEsc;
    popupEsc = null;
    const handed = !!pe && Date.now() - pe.at < 1000 && (!pe.el.isConnected ||
      !!pe.el.closest("details:not([open])") ||
      (pe.el.checkVisibility ? !pe.el.checkVisibility() : !pe.el.getClientRects().length));
    // a press on a card (its link, or its text, which hands the focus to what holds the card) is the reader using it
    if (card && (pressedIn || tip.contains(e.target))) return;
    const el = targetOf(e.target);
    // the reader walked onto the target its pointer opened: the keyboard holds the tip now, and one still behind its
    // "?" opens (the keyboard gets no "?")
    if (el && el === cur) {
      // in "fade" the tip opens again as the keyboard's: one that was fading stops, and one that had faded out
      // comes back, with the description its target lost
      if (!acting) {
        byKey = true;
        if (mode === "fade") { fadeOff(); dropTake(); show(); }
        else if (ask && ask.key === cur) { dropAsk(); show(); }
      }
      return;
    }
    if (el === cur || (el && !el.matches(":focus-visible"))) return;
    if (handed) { hide(); return; }
    hide();
    if (el && !acting && (gone ? gone.tip : !keyed)) enter(el, el.getBoundingClientRect().left, !gone || gone.key);
  }, true);
  document.addEventListener("focusout", (e) => {
    letGo(e);
    if (cur?.contains(e.target) && !cur.contains(e.relatedTarget) && !cur.matches(":hover")
        && !(card && (pressedIn || tip.contains(e.relatedTarget) || tip.matches(":hover")))) hide();
  }, true);
  // A card that holds the focus (a scrolling card, or its link) would drop it to <body> as it closes: the focus goes
  // back to its target first. The focusin above sees the target is current, so no tip opens on it. False when the
  // target takes no focus and the focus is still in the card.
  function handBack() {
    if (!tip || tip.hidden || !cur || !tip.contains(document.activeElement)) return true;
    cur.focus({ preventScroll: true });
    return !tip.contains(document.activeElement);
  }
  // Escape dismisses a focus-opened tip and is spent there; inside an open popup the same press also closes the popup.
  const POPUP = "dialog[open], [role=dialog], [role=alertdialog], [role=menu], [role=listbox], [aria-modal=true]";
  let popupEsc = null;
  const floats = (e) => !!e && ["absolute", "fixed"].includes(getComputedStyle(e).position);
  function inPopup(el) {
    if (!el || !el.closest) return false;
    if (el.closest(POPUP)) return true;
    const d = el.closest("details[open]");
    if (d && [...d.children].some(c => c.tagName !== "SUMMARY" && floats(c))) return true;
    for (const o of document.querySelectorAll("[aria-expanded=true][aria-controls]")) {
      const p = document.getElementById(o.getAttribute("aria-controls"));
      if (p && floats(p) && (p.contains(el) || o === el)) return true;
    }
    return false;
  }
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    dismissAsk();
    const a = document.activeElement;
    // focus on a card's own link counts as focus on its target: in a menu, the menu closes too
    const f = cur && tip && !tip.hidden && tip.contains(a) ? cur : a, popup = inPopup(f);
    // the card's own focus goes back to its target first, so the press closes the card without dropping it
    if (cur) handBack();
    if (popup) popupEsc = { el: a, at: Date.now() };
    if (cur) {
      const ownsFocus = tip && !tip.hidden && cur.contains(f) && !popup;
      hide();
      if (ownsFocus) { e.preventDefault(); e.stopImmediatePropagation(); }
    }
  }, true);
  // A press outside the tip closes it.
  document.addEventListener("mousedown", e => {
    if (card && tip.contains(e.target)) return;
    clickedAt = [e.clientX, e.clientY];  // a replaced host must not reopen under a parked pointer
    hide();
    dropAsk();
  }, true);
  // A press on a card stays there. On its text it is the card's own: the page's press-outside listeners (an open
  // popover, a pinned row) never hear it, nor its click, even one a drag past the card's edge lands on what holds
  // both (a dialog that closes on a click on itself). Its links and buttons take their presses as usual.
  const ownPress = (e) => card && tip.contains(e.target) && !e.target.closest(CONTROL);
  // pointerdown, not mousedown: a page that cancels a pointerdown (a drag handle) gets no mousedown, only its click
  window.addEventListener("pointerdown", e => {
    ownClick = card && tip.contains(e.target);
    if (ownPress(e)) e.stopPropagation();
  }, true);
  window.addEventListener("mousedown", e => {
    if (!card || !tip.contains(e.target)) return;
    press(e.button === 0);
    if (ownPress(e)) e.stopPropagation();
  }, true);
  window.addEventListener("mouseup", () => { if (pressedIn) press(false); }, true);
  // A native drag of the card's selected words ends with no mouseup (pointercancel as it starts, dragend at the
  // drop), nor a mouseover to say the pointer left: dropped off the card, the card goes.
  window.addEventListener("pointercancel", () => { if (pressedIn) press(false); }, true);
  window.addEventListener("dragend", e => {
    if (pressedIn) press(false);
    const at = card && document.elementFromPoint(e.clientX, e.clientY);
    if (card && !(at && (tip.contains(at) || cur.contains(at)))) hide();
  }, true);
  window.addEventListener("click", e => {
    if (!ownClick || !e.isTrusted || e.detail === 0) return;
    ownClick = false;
    if (!(tip.contains(e.target) && e.target.closest(CONTROL))) e.stopImmediatePropagation();
  }, true);
  // A press on the "?" (or its reach) is the layer's own too, so no page listener hears it: a menu that closes on a
  // press outside itself would otherwise close before the click reaches its item. A primary press closes
  // the tip and keeps the "?" for its click, and selects nothing (a drag or a shift+click on it); any other press drops
  // it, as a press elsewhere does. The click then drops it and lands on the target at the point the "?" was offered
  // from (at the click's own point it pinned the next warp's band). Only the click goes on, so a text field
  // or a list there needs a second click.
  const onAsk = (e) => !!ask && ask.node.contains(e.target);
  window.addEventListener("pointerdown", e => { if (onAsk(e)) e.stopImmediatePropagation(); }, true);
  window.addEventListener("mousedown", e => {
    if (!onAsk(e)) return;
    e.stopImmediatePropagation();
    e.preventDefault();
    clickedAt = [e.clientX, e.clientY];
    hide();
    if (e.button !== 0) dropAsk();
  }, true);
  window.addEventListener("click", e => {
    if (!onAsk(e) || !e.isTrusted) return;
    e.stopImmediatePropagation();
    const [x, y] = ask.from;
    dropAsk();
    document.elementFromPoint(x, y)?.dispatchEvent(new MouseEvent("click", {
      bubbles: true, cancelable: true, composed: true, view: window, detail: e.detail, button: e.button,
      clientX: x, clientY: y, screenX: e.screenX + x - e.clientX, screenY: e.screenY + y - e.clientY,
      ctrlKey: e.ctrlKey, shiftKey: e.shiftKey, altKey: e.altKey, metaKey: e.metaKey }));
  }, true);
  // Hide only when the scroll moved the tip's target (or the "?"'s anchor): a pane follow-scrolling elsewhere leaves it.
  const moved = (el, at) => {
    if (!el || !at || !el.isConnected) return true;
    const [x, y] = atOf(el);
    return Math.abs(x - at[0]) >= 0.5 || Math.abs(y - at[1]) >= 0.5;
  };
  document.addEventListener("scroll", e => {
    if (tip?.contains(e.target)) return;
    if (ask && moved(ask.anchor, ask.at)) dropAsk();
    if (cur && !moved(cur, curAt)) return;
    hide();
  }, true);
  window.addEventListener("blur", () => { hide(); dismissAsk(); });
  // The tip was placed against the window it opened in, so a resize closes it rather than leave it past the new
  // edge or beside a menu that moved; the next hover or focus opens it measured afresh. A card that holds the focus
  // hands it to its target first, and stays open when the target takes none.
  window.addEventListener("resize", () => { dismissAsk(); if (tip && !tip.hidden && handBack()) hide(); });
})();
