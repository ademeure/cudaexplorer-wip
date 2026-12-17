"use strict";
// window.KToolbar: a pane header's core controls plus a ⋯ drawer (docs/TOOLBAR.md). Hovering ⋯ peeks the drawer as an
// inert overlay (a sweep never flips a setting); a click pins it in flow. A pinned drawer stays open while you use the
// things in it, so a person can fold, then Expand all at once. It closes on Esc, on a press
// outside (a moment after it ends), on focus leaving, or when a control opens something else. A pin is never stored: a stored pin reopened the drawer over the listing at every load on small
// screens. When the header is too narrow, the lowest data-tb-prio core items move into the drawer and back as room
// returns, as DOM nodes so their listeners and ids come along.
(function () {
  const PEEK_MS = 110;       // hover delay before the peek opens
  const LEAVE_MS = 220;      // grace for crossing from the button to the peek
  const bars = new Map();    // key -> state
  // A press in a pinned drawer leaves it open with the focus on what was pressed, while its effect stays in the pane.
  // It closes when the press opened something else: it took the focus there (a dialog), or it showed a pane or an
  // Execution tab (run arms the launch on Execution's Overview). A popover of the pressed
  // control's own (aria-haspopup, aria-expanded) or a surface beside the drawer (data-tb-keep) works beside it.
  const COMMAND = "button, a[href], [role=button]";
  const OWN = "[aria-haspopup]:not([aria-haspopup=dialog]), [aria-expanded], [data-tb-keep]";
  // What the page shows: its panes (and the one maximised) and the Execution tab. A press that changed it opened
  // something else; a pane or tab announced again unchanged (a result landing on Overview) did not.
  const showing = () => {
    const L = window.Panes && Panes.layout ? Panes.layout() : null;
    return JSON.stringify([L && L.focused, L && L.panes.filter((p) => p.visible).map((p) => p.id),
                           window.OutputPane && OutputPane.tab ? OutputPane.tab() : null]);
  };
  // The SASS find bar works beside its own pane's drawer: a press or focus there is not outside it.
  const KEEP = "[data-tb-keep]";
  const kept = (st, el) => {
    const k = el && el.closest ? el.closest(KEEP) : null;
    return !!k && !!st.drawer.parentElement && st.drawer.parentElement.contains(k);
  };
  // A popover or dialog a drawer control opened lives elsewhere in the DOM.
  const POPUP = "dialog, [popover], [role=dialog], [role=menu], [role=listbox], .ks-pop";
  const inPopup = (el) => !!(el && el.closest && el.closest(POPUP));
  // A press on the drawer's own empty space focuses its pane (an ancestor): that is not leaving it.
  const holds = (st, el) => !!(el && el.contains && el.contains(st.drawer));
  // Older pages stored the pin and reopened the drawer at every load; the key is dropped, never read.
  const lsDrop = (k) => { try { localStorage.removeItem("ks:tb:pinned:" + k); } catch (e) { /* private mode */ } };

  const prio = (el) => {
    // On a serve with no kernel (subject.js setNone), keep the reference ahead of the unused editing controls. Not
    // "until a kernel lands": the page reveals before that, and the swap moved the header once it was on screen.
    if (el.id === "srcHelp" && document.body.classList.contains("ks-nokernel")) return 101;
    const n = Number(el.getAttribute("data-tb-prio"));
    return Number.isFinite(n) ? n : 50;
  };
  const shown = (el) => !!el && el.getClientRects().length > 0;
  // A slot a module fills later (the SASS drawer's Active cubin tools) is no item while empty: not counted, and its
  // group shows no heading.
  const filled = (el) => el.childElementCount > 0 || el.textContent.trim() !== "";
  const wouldShow = (el) => !el.hidden && el.style.display !== "none" && filled(el);
  const outer = (el) => !el.parentElement.closest("[data-tb-id]");

  function attach(pane, opts) {
    const o = opts || {};
    if (!pane) return null;
    const key = o.key || pane.id;
    if (bars.has(key)) return bars.get(key);
    const head = pane.querySelector(":scope > h2");
    const core = head && head.querySelector(".tb-core");
    let drawer = pane.querySelector(":scope > .tb-drawer");
    if (!head || !core) return null;
    // The reference door yields before the Source workflow controls, and stays reachable in the drawer.
    const reference = pane.id === "srcPane" && head.querySelector(":scope > .pane-help");
    if (reference) {
      reference.dataset.tbId = "reference";
      reference.dataset.tbPrio = "40";
      reference.dataset.tbFill = "";
    }
    if (!drawer) {
      drawer = document.createElement("div");
      drawer.className = "tb-drawer";
      head.insertAdjacentElement("afterend", drawer);
    }
    drawer.id = drawer.id || (pane.id + "Drawer");
    drawer.setAttribute("role", "region");
    drawer.setAttribute("aria-label", (o.title || key) + " options");
    // the overflow group: header items that do not fit land here, first
    let spill = drawer.querySelector(':scope > .tb-group[data-tb-group="spill"]');
    if (!spill) {
      spill = document.createElement("div");
      spill.className = "tb-group tb-spill";
      spill.dataset.tbGroup = "spill";
      // "More", since "Header" read as the page's header (its tip says where these come from)
      spill.dataset.tbLabel = o.spillLabel || "More";
      spill.dataset.tbTip = "From the header row, which has no room for them at this width";
      drawer.insertBefore(spill, drawer.firstChild);
    }
    // A two-line drawer (the Source drawer, so that it fits on two lines and its settings door is slightly easier
    // to reach) shows no group headings: each group's word, with data-tb-tip's, is its tip and
    // its name for a screen reader. Its door is a plain button at the right end of the first line (paintCount).
    if (o.twoLines) drawer.classList.add("tb-two-lines");
    drawer.querySelectorAll(":scope > .tb-group").forEach(o.twoLines ? nameGroup : labelGroup);

    // The drawer's last control is the door to every setting of the pane: the Settings dialog at the pane's section
    // (Ctrl+, opens the dialog too). It replaces the gear that panes.js mounted after the title, so a pane has one
    // settings door. It ends the last group's line, never a line of its own, except in
    // a two-line drawer.
    let allBtn = null;
    if (o.settings) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tb-allbtn";
      b.dataset.tbId = "all";
      b.dataset.tip = "help";
      b.textContent = "All " + (o.title || key) + /* not a wait: an action label. */ " settings…";
      b.title = "Open Settings at " + (o.title || key) + ": every option of this pane, with its help";
      b.addEventListener("click", () => { if (window.KSettingsDialog) KSettingsDialog.open(o.settings); });
      const groups = drawer.querySelectorAll(":scope > .tb-group");
      if (o.twoLines) drawer.appendChild(b); else groups[groups.length - 1].appendChild(b);
      allBtn = b;
    }

    // The door is ⋯, since it only expands the header with a few more options (2026-12-14: a gear, from
    // 2026-12-03 to then, over-promised). Its name and its tooltip say what it opens and how many of the row's
    // controls are behind it (paintCount).
    const more = document.createElement("button");
    more.type = "button";
    more.className = "tb-more";
    more.setAttribute("aria-controls", drawer.id);
    more.setAttribute("aria-expanded", "false");
    more.dataset.tip = "info";
    more.innerHTML = (window.KIcons ? KIcons.svg("more", { size: 16 }) : '<span aria-hidden="true">&#8943;</span>') +
      '<span class="tb-n"></span>';
    // before the window buttons, which panes.js appends last
    const win = head.querySelector(":scope > .pane-winbtns");
    if (win) head.insertBefore(more, win); else head.appendChild(more);

    const st = { key, pane, head, core, drawer, spill, more, allBtn, twoLines: !!o.twoLines, title: o.title || key,
                 mode: "closed", row: new Set(), spilled: [], peekT: 0, peekArmed: false, leaveT: 0, busy: false, raf: 0 };
    bars.set(key, st);

    // The peek waits for the pointer to move on ⋯, once per entry. A scroll that brings ⋯ under a still pointer fires
    // pointerenter with no move, and the peek then opened over the row the person was about to click.
    more.addEventListener("pointerenter", () => { clearTimeout(st.leaveT); st.peekArmed = true; });
    more.addEventListener("pointermove", () => {
      if (!st.peekArmed) return;
      st.peekArmed = false;
      if (st.mode !== "closed") return;
      st.peekT = setTimeout(() => { if (st.mode === "closed") setMode(st, "peek"); }, PEEK_MS);
    });
    more.addEventListener("pointerleave", () => { clearTimeout(st.peekT); st.peekArmed = false; scheduleLeave(st); });
    drawer.addEventListener("pointerenter", () => clearTimeout(st.leaveT));
    drawer.addEventListener("pointerleave", () => scheduleLeave(st));
    more.addEventListener("click", (e) => {
      clearTimeout(st.peekT);
      setMode(st, st.mode === "pinned" ? "closed" : "pinned");
      // Opened from the keyboard (a click with no pointer press), the drawer's first control takes the focus: the
      // next Tab from ⋯ reaches the window buttons first, and the focus leaving for them closed the drawer.
      if (e.detail === 0 && st.mode === "pinned") focusFirst(st);
    });
    // A press in the peek pins it and lands on its control: a first press that only pinned left the checkbox
    // unflipped and the select shut. Pinned before the list opens, so its pointer leaving
    // the drawer for the list does not close it.
    drawer.addEventListener("pointerdown", () => {
      if (st.mode === "peek") setMode(st, "pinned");
    }, true);
    // An open drawer sits after the whole header in the DOM, so the browser's Tab order went from ⋯ to the window
    // buttons, then into the drawer (Shift+Tab from its first control reached Close). Tab follows the screen instead:
    // ⋯, the drawer's controls, the header's controls after ⋯ (Maximise, Close), then the pane's content, and
    // Shift+Tab walks it back, from that first control after it too (the SASS find bar keeps the drawer open). Before
    // ⋯ and past the last one, the browser's own order holds.
    const onKey = (e) => {
      if (e.key === "Tab" && st.mode === "pinned" && !e.altKey && !e.ctrlKey && !e.metaKey && !e.defaultPrevented) {
        const r = route(st), i = r.indexOf(e.target);
        const to = i >= 0 ? (e.shiftKey ? r[i - 1] : (r[i + 1] || after(st)))
          : e.shiftKey && e.target === after(st) ? r[r.length - 1] : null;
        if (to) { e.preventDefault(); to.focus(); }
        return;
      }
      if (e.key !== "Escape" || st.mode === "closed" || !owns(st, document.activeElement)) return;
      // the drawer is the topmost thing open: this Esc closes it, not the maximised pane or the pin (panes.js)
      e.stopPropagation();
      setMode(st, "closed");
      more.focus();
    };
    // on the pane: its header, the drawer and a kept surface beside it (the find bar)
    pane.addEventListener("keydown", onKey);
    // Deferred so the control's handlers run first.
    const used = (el) => {
      if (st.mode !== "pinned" || !el || !drawer.contains(el)) return;
      const seq = st.seq, was = showing();
      setTimeout(() => {
        // A mode change by the control's own handler wins.
        if (st.mode !== "pinned" || st.seq !== seq || el.closest(OWN)) return;
        // the focus is still the drawer's: on it, on ⋯ (where a rescue put it), or dropped on <body>
        const a = document.activeElement, here = !a || a === document.body || a === more || drawer.contains(a);
        if (here && showing() === was) { rescue(st); return; }
        setMode(st, "closed");
        if (here) more.focus({ preventScroll: true });
        // A dialog it opened gives the focus back to its opener when it closes, but the opener went with the drawer,
        // so the focus dropped to <body> (All sizes…, bulk): it comes back to ⋯ instead.
        const dlg = a && a.closest && a.closest("dialog[open]");
        if (dlg) dlg.addEventListener("close", () => setTimeout(() => {
          const now = document.activeElement;
          if ((!now || now === document.body || !shown(now)) && shown(more)) more.focus({ preventScroll: true });
        }, 0), { once: true });
      }, 0);
    };
    drawer.addEventListener("focusin", (e) => { st.held = { el: e.target, id: e.target.id }; });
    // In the capture phase, before the command's own handler: optimize repaints its button, which then is in no drawer.
    drawer.addEventListener("click", (e) => {
      const b = e.target.closest && e.target.closest(COMMAND);
      if (b) used(b);
    }, true);
    // the focus leaving for somewhere else on the page (Tab out, another
    // pane) closes it; a popover a drawer control opened does not
    drawer.addEventListener("focusout", (e) => {
      const to = e.relatedTarget;
      if (st.mode !== "pinned" || !to || owns(st, to) || inPopup(to) || kept(st, to) || holds(st, to)) return;
      closeOutside(st);
    });
    // A move skipped because an item held focus.
    const retry = () => {
      if (!st.heldByFocus) return;
      st.heldByFocus = false;
      schedule(st);
    };
    drawer.addEventListener("focusout", retry);
    head.addEventListener("focusout", retry);   // the row, and the header's own items (the build chip, the reference)

    // relayout when the header's width changes or its items change
    if (window.ResizeObserver) new ResizeObserver(() => schedule(st)).observe(head);
    // the pinned drawer's height, at once (not a frame later), so what sticks under it is measured with it in place
    if (window.ResizeObserver) new ResizeObserver(() => drawerHeight(st)).observe(drawer);
    if (window.MutationObserver) {
      const mo = new MutationObserver(() => { rescue(st); schedule(st); });
      st.mo = mo;
      mo.observe(core, { childList: true, subtree: true, attributes: true,
                         attributeFilter: ["style", "hidden", "class"] });
      mo.observe(drawer, { childList: true, subtree: true, attributes: true,
                           attributeFilter: ["style", "hidden", "disabled"] });
      if (reference) document.addEventListener("kscope:nokernel", () => schedule(st));
    }
    window.addEventListener("resize", () => { if (st.mode === "peek") place(st); });
    lsDrop(key);
    schedule(st);
    return api(st);
  }

  function labelGroup(g) {
    if (g.querySelector(":scope > .tb-glabel") || !g.dataset.tbLabel) return;
    const l = document.createElement("span");
    l.className = "tb-glabel";
    l.textContent = g.dataset.tbLabel;
    g.insertBefore(l, g.firstChild);
  }
  function nameGroup(g) {
    if (!g.dataset.tbLabel) return;
    g.setAttribute("role", "group");
    g.setAttribute("aria-label", g.dataset.tbLabel);
    g.title = g.dataset.tbLabel + (g.dataset.tbTip ? ": " + g.dataset.tbTip : "");
  }

  function scheduleLeave(st) {
    if (st.mode !== "peek") return;
    clearTimeout(st.leaveT);
    st.leaveT = setTimeout(() => { if (st.mode === "peek") setMode(st, "closed"); }, LEAVE_MS);
  }

  // An open drawer never leaves the focus on <body> or on a control that can no longer take it. The control that held
  // it repainted itself (optimize does at the press and again when its reply lands), went away, or turned disabled or
  // hidden (A+ at its limit, reset at the default): the focus goes to its new self, else to ⋯, so Esc still works. A
  // close on its way (a press outside) is the person leaving, so the focus stays where they put it.
  const usable = (el) => !!el && el.isConnected && !el.disabled && shown(el);
  function rescue(st) {
    const a = document.activeElement, h = st.held;
    if (st.mode !== "pinned" || st.closeT || st.closeAfter || !h ||
        (a && a !== document.body && a !== h.el) || usable(h.el)) return;
    const again = h.id && document.getElementById(h.id);
    (usable(again) && st.drawer.contains(again) ? again : st.more).focus({ preventScroll: true });
  }

  function setMode(st, mode) {
    clearPending(st);                      // any mode change (Esc, ⋯, a reveal) wins over a press's pending close
    st.mode = mode;
    st.seq = (st.seq || 0) + 1;
    const d = st.drawer;
    d.classList.toggle("tb-open", mode !== "closed");
    d.classList.toggle("tb-peek", mode === "peek");
    d.classList.toggle("tb-pinned", mode === "pinned");
    st.more.classList.toggle("tb-on", mode === "pinned");
    st.more.setAttribute("aria-expanded", String(mode === "pinned"));
    if (mode === "peek") place(st);
    else { d.style.left = d.style.top = d.style.width = ""; }
    drawerHeight(st);
    paintCount(st);
  }

  // What sticks under the header (the SASS view strip) sticks under a pinned drawer too: --tb-drawer-h is its height.
  function drawerHeight(st) {
    const px = st.mode === "pinned" ? st.drawer.offsetHeight + "px" : "0px";
    if (st.pane.style.getPropertyValue("--tb-drawer-h") !== px) st.pane.style.setProperty("--tb-drawer-h", px);
  }

  // Fixed-position: anchored to the header, no scroll container clips it.
  function place(st) {
    const r = st.head.getBoundingClientRect();
    const d = st.drawer;
    const vw = window.innerWidth, vh = window.innerHeight;
    const w = Math.min(Math.max(220, r.width), vw - 8);
    d.style.width = w + "px";
    d.style.left = Math.max(0, Math.min(r.left, vw - w - 4)) + "px";
    d.style.top = r.bottom + "px";
    // Near the window's bottom it peeks upward: its options must be on screen.
    const h = d.offsetHeight;
    if (r.bottom + h > vh - 4)
      d.style.top = (r.top - h >= 4 ? r.top - h : Math.max(4, vh - h - 4)) + "px";
  }

  function schedule(st) {
    if (st.raf) return;
    st.raf = requestAnimationFrame(() => { st.raf = 0; layout(st); });
  }

  // Each move is measured, so no width table can go stale.
  function overflowing(st) { return st.head.scrollWidth > st.head.clientWidth + 1; }
  // The row's items, and the header's own that can leave it: the Source reference door and the SASS build chip.
  // Even the last item can move into the drawer. Share must stay in the header at every width,
  // so data-tb-fixed keeps it out of the spill order and the header can wrap around it.
  function coreItems(st) {
    return [...st.core.querySelectorAll("[data-tb-id]"),
      ...st.head.querySelectorAll(":scope > [data-tb-id]")].filter((el) =>
      !el.hasAttribute("data-tb-fixed") && outer(el) && shown(el));
  }
  // Words go before controls. A short face takes one step at the priority data-tb-short gives.
  // The SASS build chip loses its time (10), then its place (20), before SM Latency Model leaves (30).
  // The steps undo in reverse.
  const shortAt = (el) => Number(el.getAttribute("data-tb-short"));
  const best = (els, key, low) => els.reduce((b, el) => (!b || (low ? key(el) < key(b) : key(el) > key(b)) ? el : b), null);
  const shortable = (st, isShort) => coreItems(st).filter((el) =>
    el.hasAttribute("data-tb-short") && el.classList.contains("tb-short") === isShort);
  function spillOne(st, candidates = coreItems(st)) {
    // An item the user is in stays (a move would blur it); the next lowest goes, and the focusout retry settles the order.
    const items = candidates.filter((el) => {
      if (!el.contains(document.activeElement)) return true;
      st.heldByFocus = true;
      return false;
    });
    if (!items.length) return false;
    let low = items[0];
    items.forEach((el) => { if (prio(el) <= prio(low)) low = el; });
    // An item with a short face leaves wearing it, so it comes back short first, the reverse of how it left (the
    // drawer shows it whole all the same). wasShort is for a failed trade's undo.
    const hasShort = low.hasAttribute("data-tb-short");
    st.spilled.push({ el: low, parent: low.parentElement, next: low.nextSibling,
                      wasShort: !hasShort || low.classList.contains("tb-short") });
    if (hasShort) low.classList.add("tb-short");
    low.classList.add("tb-spilled");
    st.spill.appendChild(low);
    return true;
  }
  function unspillOne(st, pick) {
    if (!st.spilled.length) return false;
    // the highest-priority spilled item comes back first, unless the caller picks one
    let bi = pick ? st.spilled.indexOf(pick) : 0;
    if (!pick) st.spilled.forEach((s, i) => { if (prio(s.el) > prio(st.spilled[bi].el)) bi = i; });
    const s = st.spilled[bi];
    if (!s.parent.isConnected) { st.spilled.splice(bi, 1); return true; }
    // A trial move would blur a focused control: retry once focus leaves.
    if (s.el.contains(document.activeElement)) { st.heldByFocus = true; return false; }
    const next = s.next && s.next.parentElement === s.parent ? s.next : null;
    s.parent.insertBefore(s.el, next);
    s.el.classList.remove("tb-spilled");
    if (overflowing(st)) {                 // no room after all: put it back
      st.spill.appendChild(s.el);
      s.el.classList.add("tb-spilled");
      return false;
    }
    st.spilled.splice(bi, 1);
    return true;
  }
  // Priority is a promise: a spilled item never outranks one in the header. Priorities change at run time, so trade
  // places, lowest first; if it cannot fit even then, nothing moves.
  function rebalance(st) {
    let moved = false;
    for (let guard = 8; guard-- > 0 && st.spilled.length;) {
      const hi = st.spilled.reduce((b, s) => (prio(s.el) > prio(b.el) ? s : b));
      const lower = coreItems(st).filter((el) => prio(el) < prio(hi.el));
      if (!lower.length) break;
      if ([hi.el, ...lower].some((el) => el.contains(document.activeElement))) {
        st.heldByFocus = true;
        break;
      }
      const mark = st.spilled.length;
      let placed = false;
      for (let i = 0; i < lower.length && !placed; i++) {
        spillOne(st);                      // the lowest core item leaves
        placed = unspillOne(st);           // the highest spilled one tries
      }
      if (!placed) { unspillTo(st, mark); break; }   // it does not fit: undo
      moved = true;
    }
    return moved;
  }
  // Puts back, unmeasured, the items a failed trade moved out.
  function unspillTo(st, mark) {
    while (st.spilled.length > mark) {
      const s = st.spilled.pop();
      const next = s.next && s.next.parentElement === s.parent ? s.next : null;
      s.parent.insertBefore(s.el, next);
      s.el.classList.remove("tb-spilled");
      if (!s.wasShort) s.el.classList.remove("tb-short");
    }
  }
  // The same promise for a short face: it never stands while an item that leaves before it is still in the header.
  // The lower items leave, lowest first, until the long face fits. If it still cannot fit, nothing moves.
  function relong(st) {
    const short = best(shortable(st, true), shortAt, false);
    const lower = short ? coreItems(st).filter((el) => prio(el) < shortAt(short)) : [];
    // An item out that leaves after the short step keeps the face short, as the rule at the start of layout does.
    if (!lower.length || st.spilled.some((s) => prio(s.el) > shortAt(short))) return false;
    if ([short, ...lower].some((el) => el.contains(document.activeElement))) { st.heldByFocus = true; return false; }
    const mark = st.spilled.length;
    for (let i = 0; i < lower.length; i++) {
      spillOne(st);
      short.classList.remove("tb-short");
      if (!overflowing(st)) return true;
      short.classList.add("tb-short");
    }
    unspillTo(st, mark);
    return false;
  }
  function layout(st) {
    if (st.busy || !st.head.isConnected) return;
    st.busy = true;
    try {
      st.head.classList.remove("tb-wrap");   // measured on one line; wraps again below if spilling cannot make it fit
      // A late item with a short face takes each step (short, then out) below the highest item already out.
      // Other items, including Fold when it reappears, get the usual trade and refill.
      const outMax = Math.max(-1, ...st.spilled.map((s) => prio(s.el)));
      shortable(st, false).forEach((el) => { if (shortAt(el) < outMax) el.classList.add("tb-short"); });
      if (st.spilled.length) {
        const late = (el) => el.hasAttribute("data-tb-short") && prio(el) < outMax && !st.row.has(el);
        while (spillOne(st, coreItems(st).filter(late))) { /* lowest first */ }
      }
      let guard = 64;
      while (guard-- > 0 && overflowing(st)) {
        // the next step of the spill order: a short face, or the lowest item out
        const long = best(shortable(st, false), shortAt, true), low = best(coreItems(st), prio, true);
        if (long && (!low || shortAt(long) <= prio(low))) long.classList.add("tb-short");
        else if (!spillOne(st)) break;
      }
      const refill = () => {
        guard = 64;
        while (guard-- > 0 && !overflowing(st)) {
          // the last step taken comes back first: the highest item, or a long face that outranks it
          const short = best(shortable(st, true), shortAt, false);
          const out = best(st.spilled.map((s) => s.el), prio, false);
          if (short && (!out || shortAt(short) > prio(out))) {
            short.classList.remove("tb-short");
            if (overflowing(st)) { short.classList.add("tb-short"); break; }
          } else if (!out || !unspillOne(st)) break;
        }
      };
      refill();
      if (rebalance(st)) refill();
      if (relong(st)) refill();
      // A filler (the Source reference door, the SASS row's copy and find icons) also takes room that the next item
      // by priority is too wide for. A wider item that later fits trades places with it in rebalance, as with any
      // lower item. The filler with the highest priority tries first.
      st.spilled.filter((s) => s.el.hasAttribute("data-tb-fill"))
        .sort((a, b) => prio(b.el) - prio(a.el)).forEach((s) => unspillOne(st, s));
      // The Source reference door spills only to keep the header on one line: where the header wraps all the same, it stays.
      for (let i = st.spilled.length; overflowing(st) && i-- > 0;) {
        const s = st.spilled[i];
        if (s.el.id !== "srcHelp" || !s.parent.isConnected) continue;
        // a move would blur it: the focusout retry brings it back once the focus leaves
        if (s.el.contains(document.activeElement)) { st.heldByFocus = true; continue; }
        s.parent.insertBefore(s.el, s.next && s.next.parentElement === s.parent ? s.next : null);
        s.el.classList.remove("tb-spilled");
        st.spilled.splice(i, 1);
      }
      // Keep a focused arrival eligible for the same check when focus leaves.
      st.row = new Set(coreItems(st).filter((el) => st.row.has(el) || !el.contains(document.activeElement)));
      // What never spills (the title, the window buttons, ⋯ and the pane's right-end chips) can still run past a very
      // narrow pane's edge: the header wraps onto a second line rather than clip them. Its end padding may go.
      const padR = parseFloat(getComputedStyle(st.head).paddingRight) || 0;
      st.head.classList.toggle("tb-wrap", st.head.scrollWidth - padR > st.head.clientWidth + 1);
      // A thin line stands before each group of the row but the first that shows anything (tb-div). A group whose
      // controls are all in the drawer, hidden or not yet filled draws none, so no two lines ever meet.
      let first = true;
      for (const g of st.core.querySelectorAll(":scope > .tb-grp")) {
        const any = getComputedStyle(g).visibility !== "hidden" &&
          [...g.querySelectorAll("[data-tb-id]")].some((el) => shown(el) && filled(el));
        g.classList.toggle("tb-div", any && !first);
        if (any) first = false;
      }
      // what sticks under the header (the SASS view strip) sticks under its real height, wrapped lines included
      const hh = st.head.offsetHeight + "px";
      if (st.pane.style.getPropertyValue("--tb-head-h") !== hh) {
        st.pane.style.setProperty("--tb-head-h", hh);
        // what places itself under that by measure (the SASS find bar) measures again: a style change fires no
        // ResizeObserver
        st.pane.dispatchEvent(new CustomEvent("tb:head-height"));
      }
      paintCount(st);
    } finally {
      st.busy = false;
      // Our own moves are not news: their records caused a relayout every frame while idle.
      if (st.mo) st.mo.takeRecords();
    }
  }

  function paintCount(st) {
    // a group with nothing that would show hides, heading and all (the overflow group too); first, so an open
    // drawer's count measures the groups as they now are
    st.drawer.querySelectorAll(":scope > .tb-group").forEach((g) => {
      const hide = ![...g.querySelectorAll("[data-tb-id]")]
        .some((el) => el !== st.allBtn && outer(el) && wouldShow(el));
      if (g.hidden !== hide) g.hidden = hide;
    });
    // A two-line drawer's door ends the first line: the header's controls when it moved any here (the group takes a
    // whole line, toolbar.css), else the groups' one line. A move blurs it, so a door that held the focus takes it
    // back (a blur to nowhere keeps the drawer open); left in place it would hide with the emptied group.
    const door = st.twoLines && st.allBtn;
    const at = door && (st.spill.hidden ? st.drawer : st.spill);
    if (at && at.lastElementChild !== door) {
      const focused = door === document.activeElement;
      at.appendChild(door);
      if (focused) door.focus({ preventScroll: true });
    }
    // The door's small number is how many of the row's own controls a narrow header has moved into the drawer, so
    // a control that left the row is known to be here. A header with room for all of them shows ⋯ alone.
    const k = st.spilled.filter((s) => wouldShow(s.el)).length, more = st.more;
    more.querySelector(".tb-n").textContent = k ? String(k) : "";
    const name = st.title + " pane settings" + (k ? ", " + k + " more control" + (k === 1 ? "" : "s") : "");
    more.setAttribute("aria-label", name);
    // The tooltip says the same while the drawer is shut. Hovering ⋯ opens the drawer, and a tip would then
    // cover its right end, so an open drawer takes the tip away. A hovered control's title waits in data-kstip,
    // which its owner clears with it (tooltips.js).
    const has = more.getAttribute("title") || more.getAttribute("data-kstip") || "";
    if (st.mode === "closed") { if (has !== name) more.title = name; }
    else if (has) {
      // only the door's own open tip is closed: its title is in data-kstip while the tip layer holds the door
      if (more.hasAttribute("data-kstip") && window.KTooltips && KTooltips.hide) KTooltips.hide();
      more.removeAttribute("title");
      more.removeAttribute("data-kstip");
    }
  }

  const TABBABLE = "button, select, input, textarea, a[href], [tabindex]";
  // What Tab can reach. The closed pane menu's buttons sit in a closed <details>, which getClientRects does not see.
  // checkVisibility does, but is recent (Safari 17.4), so a browser without it looks for the closed <details> itself;
  // the computed visibility is read in every browser, as checkVisibility's own option for it is newer still.
  const folded = (el) => {
    for (let d = el.closest("details:not([open])"); d; d = d.parentElement && d.parentElement.closest("details:not([open])")) {
      const sum = d.querySelector(":scope > summary");
      if (!sum || !sum.contains(el)) return true;
    }
    return false;
  };
  const visible = (el) => getComputedStyle(el).visibility === "visible" &&
    (el.checkVisibility ? el.checkVisibility() : el.getClientRects().length > 0 && !folded(el));
  const tabbables = (root) => [...root.querySelectorAll(TABBABLE)]
    .filter((el) => el.tabIndex >= 0 && !el.disabled && visible(el));
  const follows = (a, b) => !!(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) && !a.contains(b);
  // the header's controls after ⋯: the window buttons
  const tail = (st) => tabbables(st.head).filter((el) => follows(st.more, el));
  // the open drawer's Tab order: ⋯, its controls, the window buttons
  const route = (st) => [st.more, ...tabbables(st.drawer), ...tail(st)];
  // where Tab goes past the window buttons: the first control after the drawer
  const after = (st) => tabbables(document).find((el) => follows(st.drawer, el)) || null;
  // the focus on one of these is still with the open drawer
  const owns = (st, el) => !!el && (st.drawer.contains(el) || st.more.contains(el) ||
    (st.head.contains(el) && follows(st.more, el)));

  function focusFirst(st) {
    (tabbables(st.drawer)[0] || st.more).focus({ preventScroll: true });
  }

  function api(st) {
    return {
      // {focus: true}: the drawer's first control takes the focus, as for Enter on ⋯, so Tab walks the drawer and Esc
      // closes it (the command palette's way in)
      open: (o) => { setMode(st, "pinned"); if (o && o.focus) focusFirst(st); },
      close: () => setMode(st, "closed"),
      peek: () => setMode(st, "peek"),
      mode: () => st.mode,
      relayout: () => layout(st),
      spilled: () => st.spilled.map((s) => s.el.getAttribute("data-tb-id")),
    };
  }

  // A press outside closes a pinned drawer SETTLE_MS after the press ends, and another press puts it off. The drawer sits
  // in flow above the listing and the editor: closed at the press, it moved what was under the pointer, so the release,
  // a double-click's second press, a tap's late click or a context menu landed rows lower (the double-click window of
  // atlaspane.js DOUBLE_MS).
  const SETTLE_MS = 500;
  let pressing = false;
  function clearPending(st) { clearTimeout(st.closeT); st.closeT = 0; st.closeAfter = false; }
  function closeOutside(st) {
    if (pressing) { clearPending(st); st.closeAfter = true; return; }
    // A press's close is on its way: a tap's mousedown moves the focus only after the touch has ended.
    if (!st.closeT) setMode(st, "closed");
  }
  function pressEnded() {
    pressing = false;
    for (const st of bars.values()) {
      if (!st.closeAfter) continue;
      st.closeAfter = false;
      st.closeT = setTimeout(() => { st.closeT = 0; if (st.mode === "pinned") setMode(st, "closed"); }, SETTLE_MS);
    }
  }
  // Its own ⋯ toggles it, and a popover a drawer control opened is not outside.
  document.addEventListener("pointerdown", (e) => {
    // A press on a select closes now: its list takes the release.
    pressing = !(e.target.closest && e.target.closest("select"));
    for (const st of bars.values()) {
      if (st.mode !== "pinned") continue;
      if (st.drawer.contains(e.target) || st.more.contains(e.target) || inPopup(e.target) || kept(st, e.target))
        clearPending(st);                  // a press inside keeps it
      else if (pressing) closeOutside(st);
      else setMode(st, "closed");          // a select, even while an earlier press's close waits
    }
  }, true);
  // A press ends at its release, or at its context menu (a right press, a Mac's Ctrl press), which takes the release.
  for (const type of ["pointerup", "pointercancel", "contextmenu"]) document.addEventListener(type, pressEnded, true);
  window.addEventListener("blur", () => { if (pressing) pressEnded(); });

  // The drawer's own focusout misses a move out of a surface it keeps (Tab through the SASS find bar).
  document.addEventListener("focusin", (e) => {
    const t = e.target;
    for (const st of bars.values()) {
      if (st.mode !== "pinned") continue;
      // back in the drawer, on ⋯ or a window button after it, or in the find bar (Tab, Ctrl+F) before an earlier press's close: it stays
      if (owns(st, t) || kept(st, t)) { clearPending(st); continue; }
      if (inPopup(t) || holds(st, t)) continue;
      closeOutside(st);
    }
  }, true);

  // An icon-only button answers a press on its own face: for SAID_MS its icon is a tick (or a cross, when nothing
  // was done) and its tooltip and data-said say the word. Then the icon and the resting tooltip come back. Its
  // width never changes, so no control beside it moves. The word is an answer, not help, so it shows with basic
  // help tips off too: the button's help tier (data-tip) steps aside while the word shows. restTitle is a function,
  // read when the word goes, because what the resting tooltip names (copy's last options) can change meanwhile.
  const SAID_MS = 1400;
  function said(btn, word, ok, restTitle) {
    if (!btn || !window.KIcons) return;
    clearTimeout(btn._tbSaidT);
    if (btn._tbFace == null) { btn._tbFace = btn.innerHTML; btn._tbTier = btn.dataset.tip; }
    btn.innerHTML = KIcons.svg(ok ? "check" : "xCircle", { size: 14 });
    btn.dataset.said = word;
    delete btn.dataset.tip;
    btn.title = word;
    btn._tbSaidT = setTimeout(() => {
      btn.innerHTML = btn._tbFace;
      btn._tbFace = null;
      delete btn.dataset.said;
      if (btn._tbTier) btn.dataset.tip = btn._tbTier;
      btn.title = restTitle();
    }, SAID_MS);
  }

  window.KToolbar = {
    attach, said, SAID_MS,
    get: (key) => (bars.has(key) ? api(bars.get(key)) : null),
    // reveal an item wherever it lives: pin the drawer that holds it
    reveal(el) {
      for (const st of bars.values()) {
        if (st.drawer.contains(el)) { setMode(st, "pinned"); return true; }
      }
      return false;
    },
    PEEK_MS, LEAVE_MS,
  };
})();
