"use strict";
// The Warp timeline's input: pointer, wheel and keyboard on the canvas and its bar,
// the zoom (KtWire.zoom), and the hover light and follow sent to the other panes
// (KtWire.link). ktimeline.js wires one of each per widget.
const KtWire = {
  // The narrowest zoom, as a fraction of the axis.
  ZMIN: 1e-4,
  // The page's hover intent (hoverintent.js), when loaded: a cross-pane light waits for
  // the pointer to rest on a target, so a cold sweep asks the SASS pane for nothing.
  hoverIntent: () => (typeof window !== "undefined" && window.KHoverIntent) || null,
};

// The zoom is a fraction of the view's one span (S.MODEL.span, which every axis
// shares), so a zoom shows the same cycle window on every SM. It changes only the
// map, never the model: the folds, chips and strip describe the whole capture.
// null is the whole axis.
KtWire.zoom = function (S, render) {
  const { ZMIN } = KtWire;
  function winFor(span) {
    if (!S.ZOOM || !(span > 0)) return null;
    return { c0: S.ZOOM.f0 * span, c1: S.ZOOM.f1 * span };
  }
  function setZoom(f0, f1) {
    let a = Math.max(0, Math.min(1, f0));
    let b = Math.max(0, Math.min(1, f1));
    if (b < a) { const t = a; a = b; b = t; }
    if (b - a < ZMIN) {               // a click, not a drag: keep the view
      const mid = (a + b) / 2;
      a = Math.max(0, mid - ZMIN / 2);
      b = Math.min(1, a + ZMIN);
    }
    S.ZOOM = (a <= 0 && b >= 1) ? null : { f0: a, f1: b };
    render();
  }
  function resetZoom() { if (S.ZOOM) { S.ZOOM = null; render(); } }
  function zoomAbout(at, factor) {
    const a = S.ZOOM ? S.ZOOM.f0 : 0, b = S.ZOOM ? S.ZOOM.f1 : 1;
    const w = Math.max((b - a) * factor, ZMIN);
    const p = Math.max(0, Math.min(1, at == null ? (a + b) / 2 : at));
    let f0 = p - (p - a) * (w / (b - a));
    let f1 = f0 + w;
    if (f0 < 0) { f1 -= f0; f0 = 0; }
    if (f1 > 1) { f0 -= f1 - 1; f1 = 1; }
    setZoom(Math.max(0, f0), Math.min(1, f1));
  }
  function panBy(dfrac) {
    if (!S.ZOOM) return;
    const w = S.ZOOM.f1 - S.ZOOM.f0;
    let f0 = Math.max(0, Math.min(1 - w, S.ZOOM.f0 + dfrac));
    setZoom(f0, f0 + w);
  }
  return { winFor, setZoom, resetZoom, zoomAbout, panBy };
};

// The light and follow sent to the other panes: onHover lights the hovered band's SASS
// rows, onFollow scrolls the listing to it. Both wait for the pointer to rest on a
// target; each is sent once per change, and a null goes out on leave.
KtWire.link = function (S, { opts, Q }) {
  const { hoverIntent } = KtWire;
  const { lifetimeOnly } = Q;
  // The last light and follow sent; `followed`: a follow moved the listing, so a leave gives it back.
  let hoverSent = null, followSent = null, followed = false, followT = null;
  function sendHover(info) {
    if (!opts.onHover) return;
    const key = info ? info.pid + ":" + info.warp : "";
    if (key === hoverSent) return;
    hoverSent = key;
    opts.onHover(info, { highlight: S.HOVERHL && !lifetimeOnly() });
  }
  function queueHover(info, key) {
    const hi = hoverIntent();
    // Leaving clears at once: a light on a row nobody points at is worse than a late one.
    if (!info) { if (hi) hi.drop("kthover"); sendHover(null); return; }
    if (key == null || !hi || hi.pass(key, () => sendHover(info), "kthover")) sendHover(info);
  }
  function sendFollow(info) {
    if (!opts.onFollow) return;
    const key = info ? info.pid + ":" + info.warp + ":" + (info.it || "") : "";
    if (key === followSent) return;
    followSent = key;
    followed = !!info;
    opts.onFollow(info);
  }
  // Once lit, a follow settles briefly before scrolling, and a gap between bands
  // before scrolling back, so a lit sweep does not jerk the listing band by band.
  const FOLLOW_SETTLE_MS = 45;
  function followLater(info) {
    clearTimeout(followT);
    followT = setTimeout(() => {
      followT = null;
      if (info) sendFollow(info); else if (followed) sendFollow(null); else followSent = null;
    }, FOLLOW_SETTLE_MS);
  }
  function queueFollow(info, key) {
    const hi = hoverIntent();
    if (hi) hi.drop("ktfollow");
    clearTimeout(followT); followT = null;
    if ((!S.FOLLOW || lifetimeOnly()) && info) return;
    if (!info) { if (followed) sendFollow(null); else followSent = null; return; }
    if (key == null || !hi) { sendFollow(info); return; }
    if (hi.pass(key, () => sendFollow(info), "ktfollow")) followLater(info);
  }
  function queueFollowGap() {
    const hi = hoverIntent();
    if (hi) hi.drop("ktfollow");
    if (!S.FOLLOW && !followed) return;
    if (!hi) { queueFollow(null); return; }
    followLater(null);
  }
  return { queueHover, queueFollow, queueFollowGap,
           // A pin re-sends the light on the next hover of the same band.
           forgetHover() { hoverSent = null; },
           dispose() { clearTimeout(followT); } };
};

// One delegated listener set on the canvas, not one per mark (wire(), after each
// render). The detail line follows the pointer at once; the cross-pane light, the
// follow and a flag's ticks wait for the pointer to rest (KtWire.link).
KtWire.create = function (S, { hostEl, opts, TIPP, listen, Q, tip, panel, answer, detail, zoom, link,
                               select, rove, canvas, screen, core, held, activity }) {
  const M = KtModel;
  const { closePinTip, pinTip, hasDom } = KtTips;
  const { HINT } = KtPanel;
  const { ZMIN, hoverIntent } = KtWire;
  const { infoOf, flagInfo, homeMarkOf, multiInfo } = Q;
  const { legendKeyKnown, copySummary } = panel;
  const { detailHtml, boxHtml, boxText, copyPinned } = answer;
  const { setDetail, clear: clearDetail } = detail;
  const { setZoom, resetZoom, zoomAbout, panBy } = zoom;
  const { queueHover, queueFollow, queueFollowGap, forgetHover } = link;
  const { lightPoints, paintIssueHover, selectMark, selectPoint, setMarkLit, stepPin, stepPinned, togglePin } = select;
  const { ROW_STOPS, roveKey, fixRove } = rove;
  const { toggleExpanded } = canvas;
  const { setFullWindow, setTimelineOnly } = screen;
  const { exportPerfetto, render, savePref, setDense, setFollow, setIter, setStat, setTimeBase, showTail,
          toggleFocus } = core;

  // held(): the page's pin holds (Ktimeline.setHeld, docs/SOURCE_IDE.md "Jump"). A hover then lights nothing and only
  // its tip follows the pointer; a clear still runs, so whatever a hover lit before the pin goes.
  // Keys act on the plot under a still pointer, and on this widget's pinned tips, which lie outside the host but
  // belong to the timeline: the tip under the pointer (it may open under one that has not moved since the click) or
  // the one holding the focus (its arrows keep it). The pointer is kept only while it is over the host or one of
  // those tips (zoom replaces the canvas, so the host is the stable target), and hovering must not steal focus from
  // an editor.
  const ownTip = (el) => el?.closest?.(".kt-pintip")?._ktOwner === S;
  let keyPointer = null;
  if (hasDom()) listen(document, "pointermove", e => {
    keyPointer = hostEl?.contains(e.target) || ownTip(e.target) ? {x: e.clientX, y: e.clientY} : null;
  }, true);
  hostEl?.addEventListener("pointerleave", () => { keyPointer = null; });
  // Focus leaving the detail line ends its keyboard answer, unless it goes back to the answer's
  // reader. The check waits a task, because a redraw removes the focused button (Chromium fires
  // focusout then) and puts focus back on the new one. A click on the line's focus button leaves
  // focus where it is (some browsers would drop it to the page and end the answer first).
  if (hostEl) listen(hostEl, "focusout", (e) => {
    if (!detail.holds(e.target) || readsAnswer(e.relatedTarget)) return;
    setTimeout(() => {
      if (hostEl.isConnected && KtTips.cardOn() && !readsAnswer(document.activeElement)) dropAnswer();
    }, 0);
  });
  if (hostEl) listen(hostEl, "mousedown", (e) => {
    if (e.target.closest?.(".kt-focusbtn, .kt-goto") && detail.holds(e.target)) e.preventDefault();
  });
  if (hasDom()) listen(window, "keydown", e => {
    if (!hostEl?.isConnected || !S.DATA) return;
    const hit = keyPointer && document.elementFromPoint(keyPointer.x, keyPointer.y);
    // Reset-zoom chrome can wrap the toolbar and move an SM header under a still
    // pointer; the header belongs to the plot after it.
    const next = hit?.closest?.(".kt-gh")?.nextElementSibling;
    const svg = hit?.closest?.(".kt-svg, .kt-activity-plot")
      || (next?.matches(".kt-svg") ? next : next?.querySelector(".kt-svg"));
    const plot = svg && hostEl.contains(svg) ? svg : null;
    if (!plot && !ownTip(hit) && !ownTip(e.target)) return;
    if (timelineKey(e, plot)) e.stopPropagation();
  }, true);
  // A drag on a plot zooms (Shift: pans); DRAGGED eats the click that ends it, so a
  // zoom never also pins a band. SELEL is the drag's selection box.
  let DRAG = null, DRAGGED = false, SELEL = null;

  function timelineKey(e, svg = null) {
    // A key typed into a field, or into a floating box that is not this widget's tip, is that element's.
    const t = e.target;
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey
        || t.closest?.('input, textarea, select, [contenteditable]:not([contenteditable="false"]), [role="textbox"]')
        || (!ownTip(t) && t.closest?.(".kt-pintip, .kf-float"))) return false;
    const key = e.key.toLowerCase();
    // With a tip open, ← and → take its white arrows' step (the tip holding the focus, else the pin's), except on a
    // tip's grip, whose arrows move the tip; A and D always pan.
    const arrow = key === "arrowleft" ? -1 : key === "arrowright" ? 1 : 0;
    if (arrow && t.closest?.(".kf-grip")) return false;
    if (arrow && stepPinned(arrow, t.closest?.(".kt-pintip"))) { e.preventDefault(); return true; }
    let at = null;
    if (svg && keyPointer) {
      if (svg.classList.contains("kt-activity-plot")) {
        // The activity graph always uses the absolute cycle axis.
        const d = svg.dataset;
        const f = Math.max(0, Math.min(1, (keyPointer.x-svg.getBoundingClientRect().left-d.x0)/(d.x1-d.x0)));
        const zoomKeys = ["w", "s", "+", "=", "-", "_", "a", "d", "arrowleft", "arrowright"];
        if (S.TBASE !== "absolute" && zoomKeys.includes(key))
          setTimeBase("absolute", {persist: false});
        at = (+d.lo + f*(d.hi-d.lo))/activity.zoomSpan();
      } else at = fracAt(svg, keyPointer.x-svg.getBoundingClientRect().left);
    }
    const zoomIn = () => zoomAbout(at, 0.6), zoomOut = () => zoomAbout(at, 1 / 0.6);
    const pan = (dir) => () => { if (S.ZOOM) panBy(dir * (S.ZOOM.f1 - S.ZOOM.f0) * 0.25); };
    const act = { w: zoomIn, "+": zoomIn, "=": zoomIn, s: zoomOut, "-": zoomOut, _: zoomOut, 0: resetZoom,
                  a: pan(-1), arrowleft: pan(-1), d: pan(1), arrowright: pan(1), f: fitSelection,
                  n: () => stepPin(1, e.shiftKey), p: () => stepPin(-1, e.shiftKey), c: S.PIN && copyPinned,
                  escape: !e.ktTipsClosed && !e.ktTlExit && !e.ktFullExit && S.FOCUS != null && (() => toggleFocus(null)),
                }[key];
    if (!act) return false;
    act();
    e.preventDefault();
    return true;
  }
  function wireViewControls(el) {
    if (!el) return;
    const change = (sel, fn) => { const c = el.querySelector(sel); if (c) c.onchange = () => fn(c); };
    el.querySelector(".kt-footer > summary")?.addEventListener("click", (e) => {
      if (e.target.closest(".kt-displaynote")) e.preventDefault();
    });
    change(".kt-sm", (c) => {
      const value = c.value.trim();
      if (value === S.SM) return;
      S.SM = value;
      render();
    });
    const plain = [[".kt-descending", "DESCENDING", "checked"], [".kt-fullid", "FULLID", "checked"],
                   [".kt-group", "GROUP", "value"], [".kt-order", "ORDER", "value"]];
    for (const [sel, field, prop] of plain)
      change(sel, (c) => { S[field] = c[prop]; render(); });
    change(".kt-foldbox", (c) => {
      S.FOLD = !!c.checked;
      savePref("FOLD");
      render();
    });
    change(".kt-hovbox", (c) => {
      S.HOVERHL = !!c.checked;
      savePref("HOVERHL");
      // Turning it off must clear whatever the last hover lit.
      if (!S.HOVERHL && opts.onHover) opts.onHover(null, { highlight: false });
    });
    const ex = el.querySelector(".kt-export");
    if (ex) ex.onclick = () => exportPerfetto();
    el.querySelectorAll(".kt-lgtog[data-lgkey]").forEach((b) => {
      b.onclick = (e) => { e.preventDefault(); e.stopPropagation(); toggleHidden(b.dataset.lgkey); };
    });
    const all = el.querySelector(".kt-lgshowall");
    if (all) all.onclick = (e) => {
      e.preventDefault(); e.stopPropagation();
      S.HIDE.clear();
      render();
      // The button went with the list it named: the legend's own fold keeps the focus.
      S.canvasEl?.querySelector(".kt-footer > summary")?.focus?.({ preventScroll: true });
    };
  }
  // A view setting, drawn from the capture in hand: no new run.
  function toggleHidden(key, on) {
    if (!legendKeyKnown(key)) return false;
    const hide = on == null ? !S.HIDE.has(key) : !on;
    if (hide === S.HIDE.has(key)) return false;
    if (hide) S.HIDE.add(key); else S.HIDE.delete(key);
    render();
    const b = S.canvasEl && S.canvasEl.querySelector(`.kt-lgtog[data-lgkey="${key}"]`);
    if (b && b.focus && typeof document !== "undefined") b.focus({ preventScroll: true });
    return true;
  }
  // The map that drew a timeline axis's marks (S.FRAME, every axis's one map; M.unmapX
  // reads it back), or null off a timeline axis.
  function axisOfSvg(svg) {
    return svg && svg.classList && svg.classList.contains("kt-svg") && S.FRAME ? S.FRAME : null;
  }
  function fracAt(svg, px) {
    const a = axisOfSvg(svg);
    if (!a) return null;
    return Math.max(0, Math.min(1, M.unmapX(a.ax, px) / S.MODEL.span));
  }
  // After each render: the listeners die with the nodes render() replaces.
  function wire() {
    if (!S.canvasEl) return;
    hoverKey = "";
    forgetHover();
    S.canvasEl.setAttribute("tabindex", "0");
    // The canvas gates its own hover (KHoverIntent.pass): the document gate leaves it be.
    S.canvasEl.dataset.hoverSurface = "";
    wireBar();
    wireWarnings();
    S.canvasEl.addEventListener("mousemove", hoverCanvas);
    S.canvasEl.addEventListener("mouseleave", leaveCanvas);
    S.canvasEl.addEventListener("click", clickCanvas);
    const uf = hostEl.querySelector(".kt-unfocus");
    if (uf) uf.onclick = (e) => { e.stopPropagation(); toggleFocus(null); };
    wireDrag();
    wireKeys();
    wireStripAndCard();
  }
  // The diagram bar's controls. A press on one must not start a zoom drag under it, and a
  // click on a menu must not reach the canvas.
  function bar(sel, ev, fn, stopClick) {
    const el = S.canvasEl.querySelector(sel);
    if (!el) return;
    el.addEventListener("mousedown", (e) => e.stopPropagation());
    if (stopClick) el.addEventListener("click", (e) => e.stopPropagation());
    el[ev] = (e) => { if (ev === "onclick") e.stopPropagation(); fn(el); };
  }
  // The first drawn row that shows a loop box, in row order, or null.
  function firstBoxedRow() {
    const { multi, compact } = M.splitAxes(S.MODEL.groups);
    return multi.concat(compact).flatMap((g) => g.rows)
      .find((q) => q.loops && q.loops.length && (!S.DENSE || S.EXPANDED.has(q.slot))) || null;
  }
  // The line above the rows undoes what hides the loop boxes (ultra dense mode, rows in zoom, the SM filter
  // or warp group, the warps limit), or goes to the first box. A dense row's toggle redraws the line alone, so it wires it again.
  function wireLoopLine() {
    bar(".kt-loopbox-dense", "onclick", () => setDense(false), true);
    bar(".kt-loopbox-all", "onclick", () => { S.SM = "all"; S.GROUP = "all"; render(); }, true);
    bar(".kt-loopbox-zoom", "onclick", () => resetZoom(), true);
    bar(".kt-loopbox-rows", "onclick", () => { S.ROWS = S.USER_ROWS = Infinity; render(); }, true);
    bar(".kt-loopbox-every", "onclick", () => {
      S.SM = "all"; S.GROUP = "all"; S.ROWS = S.USER_ROWS = Infinity; S.ZOOM = null; render();
    }, true);
    // Out of the zoom, the zoom resets first, and the target is picked again from the rows that leaves
    // (rows in zoom can change them); on a virtual page not yet painted, that page is painted first.
    bar(".kt-loopbox-go", "onclick", () => {
      const boxOf = (r) => `.kt-loopbox[data-warp="${r.slot}"] .kt-loopboxbg`;
      let r = firstBoxedRow(), b = r && S.canvasEl.querySelector(boxOf(r));
      if (!b && S.ZOOM) { resetZoom(); r = firstBoxedRow(); b = r && S.canvasEl.querySelector(boxOf(r)); }
      if (!b && r && S.VIRTUAL.length) b = canvas.paintVirtualPinned(boxOf(r));
      if (b && b.scrollIntoView) b.scrollIntoView({ block: "center", inline: "nearest" });
    }, true);
  }
  // A dense row's expand or collapse, and the loop line it may redraw.
  function toggleRow(slot, el) {
    toggleExpanded(slot, el);
    wireLoopLine();
  }
  function wireBar() {
    const dense = S.canvasEl.querySelector(".kt-dense-toggle");
    if (dense) dense.onchange = () => setDense(dense.checked);
    wireLoopLine();
    const tail = S.canvasEl.querySelector(".kt-tail");
    if (tail) tail.onclick = showTail;
    const tr = S.canvasEl.querySelector(".kt-tailrows");
    if (tr) tr.onchange = () => { S.TAILROWS = tr.checked; render(); };
    bar(".kt-rows", "onchange", (el) => { S.ROWS = S.USER_ROWS = +el.value; render(); });
    bar(".kt-zreset", "onclick", resetZoom);
    bar(".kt-tlonly-btn", "onclick", () => setTimelineOnly(!S.TLONLY));
    // A press that cannot start a capture greys the button with the reason, until the next draw.
    bar(".kt-capture-btn", "onclick", (el) => {
      const why = opts.onCapture();
      if (why) { el.disabled = true; el.title = why; }
    });
    bar(".kt-full-btn", "onclick", () => setFullWindow(!S.FULL));
    hostEl.querySelector(".kt-cardfold")?.addEventListener("toggle", (e) => {
      S.CARDOPEN = !!e.currentTarget.open;
      savePref("CARDOPEN");
    });
    bar(".kt-iter", "onchange", (el) => setIter(el.value), true);
    bar(".kt-stat", "onchange", (el) => setStat(el.value), true);
    bar(".kt-tbase", "onchange", (el) => setTimeBase(el.value), true);
    bar(".kt-followbox", "onchange", (el) => setFollow(!!el.checked), true);
  }
  // A warning's point chip pins the point; hovering a warning lights its bands and SASS rows.
  function wireWarnings() {
    const wp = hostEl.querySelector(".kt-warns");
    if (!wp) return;
    wp.addEventListener("click", (e) => {
      const b = e.target.closest?.(".kt-wpt[data-pid]");
      if (!b) return;
      e.preventDefault(); e.stopPropagation();
      const r = b.getBoundingClientRect ? b.getBoundingClientRect() : null;
      selectPoint(+b.dataset.pid, r ? { x: r.left, y: r.bottom } : null);
    });
    const litOf = (li) => (li.dataset.pids || "").split(",").filter(Boolean).map(Number);
    wp.addEventListener("mouseover", (e) => {
      const li = e.target.closest?.(".kt-wi");
      if (!li || (e.relatedTarget && li.contains(e.relatedTarget)) || held()) return;
      const pids = litOf(li);
      if (!pids.length) return;
      lightPoints(pids);
      const info = multiInfo(pids);
      if (info) queueHover(info);
    });
    wp.addEventListener("mouseout", (e) => {
      const li = e.target.closest?.(".kt-wi");
      if (!li || (e.relatedTarget && li.contains(e.relatedTarget))) return;
      if (!litOf(li).length) return;
      lightPoints(null);
      queueHover(null);
    });
  }
  // The hovered target, so a move across one band does not rebuild the detail line on
  // every pixel; wire() starts it over with each render.
  let hoverKey = "";
  // The tip follows the pointer at once; the cross-pane light, the follow and a flag's
  // ticks wait for the pointer to rest.
  function hoverCanvas(e) {
    if (DRAG) { dragMove(e); return; }
    const t = hitAt(e);
    if (held()) { heldHover(t, e); return; }
    if (S.MARKLIT && !(t && t.flag === S.MARKLIT)) setMarkLit(null);
    if (!(t && t.flag) && hoverIntent()) hoverIntent().drop("ktmark");
    if (!t) {
      leaveLoopBox();
      if (hoverKey) { hoverKey = ""; queueHover(null); queueFollowGap(); }
      tip.hide();
      paintIssueHover(null);
      if (hoverIntent()) hoverIntent().leave();
      return;
    }
    const key = hitKey(t);
    if (key !== hoverKey) {
      leaveLoopBox();
      hoverKey = key;
      if (t.flag) hoverFlag(t.flag, key);
      else if (t.box) hoverBox(t.warp, t.loop, key);
      else {
        paintIssueHover(t);
        answerHover(key, infoOf(t.pid, t.warp, t.it, t.mark));
      }
    }
    tip.move(e);
  }
  // Under a pin: the tip alone. Its key is kept apart from a lighting hover's, so the same target lights once the pin
  // is released and the pointer moves.
  function heldHover(t, e) {
    if (S.MARKLIT) setMarkLit(null);
    paintIssueHover(null);
    if (!t) { hoverKey = ""; tip.hide(); return; }
    const key = "held:" + hitKey(t);
    if (key !== hoverKey) {
      hoverKey = key;
      if (t.flag) fillTip(flagInfo(t.flag), key);
      else if (t.box) tip.show(boxHtml(t.warp, t.loop), key);
      else fillTip(infoOf(t.pid, t.warp, t.it, t.mark), key);
    }
    tip.move(e);
  }
  // A marks-lane flag: each warp's tick lit, a guide down the axis, its SASS row lit.
  function hoverFlag(fl, key) {
    if (!hoverIntent() || hoverIntent().pass(key, () => setMarkLit(fl), "ktmark")) setMarkLit(fl);
    paintIssueHover(null);
    answerHover(key, flagInfo(fl));
  }
  // The card at the pointer answers in full; the detail line answers only while the tooltips switch
  // keeps the card closed (a pin is its tip's, not the line's). The light follows the pointer to compare.
  function answerHover(key, info) {
    fillTip(info, key);
    if (!KtTips.cardOn()) setDetail(detailHtml(info, true));
    queueHover(info, key);
    queueFollow(info, key);
  }
  // One hover target's key, so a move inside one target does not answer again.
  // A box's key: the exit store block (loop null) or a loop box.
  const boxKey = (warp, loop) => TIPP + (loop == null ? "xb:" + warp : "lb:" + warp + ":" + loop);
  function hitKey(t) {
    return t.flag ? "flag:" + t.flag : t.box ? boxKey(t.warp, t.loop)
      : t.pid + ":" + t.warp + ":" + (t.it || "") + (t.mark ? ":" + t.mark : "");
  }
  // A box answers with its own sentence, no point, no cross-pane light; a loop box also lights its
  // warp's last iteration of the loop (its CSS hover draws the bracket over it).
  function hoverBox(warp, loop, key) {
    paintIssueHover(null);
    if (loop != null) {
      const row = Q.rowOf(warp), b = row && (row.loops || []).find((x) => x.loop === loop);
      lightPoints(b ? b.pids : null, warp);
      loopLit = true;
    }
    const html = boxHtml(warp, loop);
    tip.show(html, key);
    if (!KtTips.cardOn()) setDetail(html);
    queueHover(null);
    queueFollowGap();
  }
  // Leaving a loop box puts out the last iteration it lit. A flag, not the hover key, says a box lit it,
  // because a redraw (a zoom) forgets the key but keeps the light.
  let loopLit = false;
  function leaveLoopBox() {
    if (loopLit) { loopLit = false; lightPoints(null); }
  }
  function leaveCanvas() {
    if (S.MARKLIT) setMarkLit(null);
    leaveLoopBox();
    hoverKey = "";
    paintIssueHover(null);
    tip.hide();
    queueHover(null);
    queueFollow(null);
    if (hoverIntent()) hoverIntent().leave();
    // With the card on, the line holds only a keyboard focus's answer, which outlasts the pointer
    // while its reader (the row or flag, or the line itself) still has focus. With it off, the line
    // keeps the last hover's answer.
    if (!KtTips.cardOn()) setDetail(HINT);
    else if (!readsAnswer(typeof document !== "undefined" ? document.activeElement : null)) dropAnswer();
  }
  // A click pins what it hits (the pinned tip opens where the hover tip stands: one box,
  // not two); a warp label focuses the warp; a dense row expands.
  function clickCanvas(e) {
    // A click the timeline acts on is its own, never a click elsewhere: the page's click-to-pin leaves it, so a pin
    // the timeline holds as the page's pin (onPick) stays (panes_highlight.js). An empty click still unpins.
    const own = () => { e.kscopeOwnClick = true; };
    if (DRAGGED) { DRAGGED = false; own(); return; }
    const dense = e.target.closest("[data-dense-warp], [data-dense-collapse]");
    if (dense) {
      own();
      toggleRow(+(dense.dataset.denseWarp ?? dense.dataset.denseCollapse), dense);
      return;
    }
    // A warp label toggles the focus; it never pins.
    const lb = e.target.closest?.("[data-lbl]");
    if (lb) { own(); toggleFocus(+lb.dataset.lbl); return; }
    const t = hitAt(e);
    if (!t) {
      const row = e.target.closest(".kt-wrow");
      if (S.DENSE && row && S.EXPANDED.has(+row.dataset.warp) && !e.target.closest("[data-wb]")) {
        own();
        toggleRow(+row.dataset.warp, row);
      }
      return;
    }
    own();
    const at = { x: e.clientX, y: e.clientY };
    if (t.flag) { selectMark(t.flag, at); if (S.PIN) tip.hide(); return; }
    if (t.box) {
      const key = boxKey(t.warp, t.loop);
      if (!closePinTip(key)) {
        pinTip({ key, title: (t.loop == null ? "exit store block" : "loop") + ", warp " + t.warp,
                 html: boxHtml(t.warp, t.loop), text: boxText(t.warp, t.loop), x: at.x, y: at.y });
        tip.hide();
      }
      return;
    }
    togglePin(t.pid, t.warp, t.it, Object.assign({ band: true }, at), t.mark);
    if (S.PIN) tip.hide();
  }
  // Drag zooms the plot under it (Shift: pans); Ctrl/⌘/Alt+wheel zooms about the
  // pointer; a horizontal wheel pans; a plain wheel scrolls.
  function wireDrag() {
    S.canvasEl.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      const svg = e.target.closest?.("svg");
      const a = svg ? axisOfSvg(svg) : null;
      if (!a) return;
      const box = svg.getBoundingClientRect();
      DRAG = { svg, box, x0: e.clientX - box.left, pan: !!e.shiftKey,
               z0: S.ZOOM ? S.ZOOM.f0 : 0, z1: S.ZOOM ? S.ZOOM.f1 : 1,
               width: a.x1 - a.x0 };
      DRAGGED = false;
      e.preventDefault();
    });
    S.canvasEl.addEventListener("mouseup", (e) => {
      if (!DRAG) return;
      const d = DRAG;
      DRAG = null;
      clearSel();
      const x = e.clientX - d.box.left;
      if (Math.abs(x - d.x0) < 4) return;
      DRAGGED = true;
      if (d.pan) return;
      const f0 = fracAt(d.svg, Math.min(d.x0, x));
      const f1 = fracAt(d.svg, Math.max(d.x0, x));
      if (f0 == null || f1 == null) return;
      setZoom(f0, f1);
    });
    S.canvasEl.addEventListener("wheel", (e) => {
      const svg = e.target.closest?.(".kt-svg");
      if (!svg) return;
      const horizontal=e.shiftKey ? e.deltaY || e.deltaX
        : Math.abs(e.deltaX)>Math.abs(e.deltaY) ? e.deltaX : 0;
      if (!(e.ctrlKey || e.metaKey || e.altKey)) {
        if (!horizontal) return;  // native vertical scrolling, first gesture
        e.preventDefault();
        const a=axisOfSvg(svg);
        if (a && S.ZOOM) panBy(horizontal*(e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? a.x1-a.x0 : 1)
          / Math.max(1,a.x1-a.x0)*(S.ZOOM.f1-S.ZOOM.f0));
        return;
      }
      e.preventDefault();
      const box = svg.getBoundingClientRect();
      const at = fracAt(svg, e.clientX - box.left);
      zoomAbout(at, e.deltaY > 0 ? 1 / 0.8 : 0.8);
    }, { passive: false });
  }
  // Keys on the canvas: Enter/space on a row, label or flag; the arrows, Home and End
  // move between warp rows; the rest are the timeline's keys (timelineKey).
  function wireKeys() {
    S.canvasEl.addEventListener("keydown", (e) => {
      // Shortcuts must not eat digits or cursor keys typed into the controls.
      if (e.target.closest('input, textarea, select, [contenteditable="true"], [role="textbox"]')) return;
      const enter = e.key === "Enter" || e.key === " ";
      const dense = e.target.closest("[data-dense-warp], [data-dense-collapse]");
      if (dense && enter) {
        e.preventDefault();
        toggleRow(+(dense.dataset.denseWarp ?? dense.dataset.denseCollapse), dense);
        return;
      }
      const row = e.target.closest?.(ROW_STOPS);
      if (row && ["ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) {
        const all = [...S.canvasEl.querySelectorAll(ROW_STOPS)];
        const k = all.indexOf(row), last = all.length - 1;
        const to = all[e.key === "Home" ? 0 : e.key === "End" ? last
          : Math.max(0, Math.min(last, k + (e.key === "ArrowDown" ? 1 : -1)))];
        e.preventDefault(); e.stopPropagation();
        if (!to || to === row) return;
        S.ROVE = roveKey(to); fixRove();
        to.focus({ preventScroll: true });
        if (to.scrollIntoView) to.scrollIntoView({ block: "nearest" });
        return;
      }
      const lb = e.target.closest?.("[data-lbl]");
      if (lb && enter) {
        e.preventDefault(); toggleFocus(+lb.dataset.lbl); return;
      }
      const fl = e.target.closest?.("[data-flag]");
      if (fl && enter) {
        e.preventDefault();
        const b = fl.getBoundingClientRect();
        selectMark(fl.dataset.flag, { x: b.left, y: b.bottom + 4 });
        return;
      }
      if (timelineKey(e)) e.stopPropagation();
    });
    // Keyboard readers: a focused flag is a hover of its mark.
    S.canvasEl.addEventListener("focusin", (e) => {
      const rs = e.target.closest?.(ROW_STOPS);
      if (rs && roveKey(rs) !== S.ROVE) { S.ROVE = roveKey(rs); fixRove(); }
      const fl = e.target.closest?.("[data-flag]");
      if (!fl) return;
      setMarkLit(fl.dataset.flag);
      focusHover(flagInfo(fl.dataset.flag), false, e.target);
    });
    S.canvasEl.addEventListener("focusout", (e) => {
      if (!e.target.closest?.("[data-flag]")) return;
      setMarkLit(null);
      focusLeave(false, e.relatedTarget);
    });
  }
  // Keyboard readers: a focused flag or strip row is a hover of its mark or point, answered on the
  // line (kbd: a keyboard focus; a click's focus is the pin's, which its tip answers).
  // The element whose keyboard focus the line answers: the answer stays while it, or the line
  // (its focus button), has focus.
  let answerOwner = null;
  const readsAnswer = (el) => !!el && (el === answerOwner || detail.holds(el));
  // A redraw replaces the reader; its new element (the same strip row or flag) keeps the answer.
  const attrQ = (v) => String(v).replace(/["\\]/g, "\\$&");
  const readerSel = (el) => el?.dataset?.flag != null ? `[data-flag="${attrQ(el.dataset.flag)}"]`
    : el?.classList?.contains("kt-twrow") && el.dataset.pid != null ? `.kt-twrow[data-pid="${attrQ(el.dataset.pid)}"]`
    : null;
  const sameReader = (a, b) => !!a && !!b && !a.isConnected && !!readerSel(a) && !!b.matches?.(readerSel(a));
  function dropAnswer() {
    answerOwner = null;
    clearDetail();
  }
  // After a redraw: an answer whose reader is gone (a zoom dropped its flag) goes too.
  function afterRender() {
    if (!answerOwner || answerOwner.isConnected || !KtTips.cardOn()) return;
    const a = typeof document !== "undefined" ? document.activeElement : null;
    if (sameReader(answerOwner, a)) answerOwner = a;
    // focus is in the line (its button): the owner is the reader's new element, if the redraw kept one
    else if (detail.holds(a)) answerOwner = readerSel(answerOwner) && hostEl.querySelector(readerSel(answerOwner)) || null;
    else dropAnswer();
  }
  function focusHover(info, follow, el) {
    if (!info) return;
    const kbd = !!el?.matches?.(":focus-visible") || sameReader(answerOwner, el);
    if (kbd || !KtTips.cardOn()) setDetail(detailHtml(info, true));
    answerOwner = kbd ? el : null;
    if (!kbd && KtTips.cardOn()) clearDetail();   // a click's focus: the pin's tip answers, not an older keyboard answer
    queueHover(info);
    if (follow) queueFollow(info);
  }
  function focusLeave(follow, to) {
    queueHover(null);
    if (follow) queueFollow(null);
    if (readsAnswer(to)) return;
    if (KtTips.cardOn()) dropAnswer(); else setDetail(HINT);
  }
  // The ranked-wait strip and the card: a row pins its point or mark (the tip opens
  // beside the row); the card's copy button and warnings row act; a card row lights
  // what it names, as the warnings do. The card is drawn whenever the strip is.
  function wireStripAndCard() {
    const rowAt = (r) => {
      const b = r && r.getBoundingClientRect ? r.getBoundingClientRect() : null;
      return b ? { x: b.left + 40, y: b.bottom } : null;
    };
    const tw = hostEl.querySelector('[data-kt="tw"]');
    if (tw) {
      tw.addEventListener("click", (e) => {
        const r = e.target.closest
          && e.target.closest(".kt-twrow, .kt-iters");
        if (!r) return;
        e.kscopeOwnClick = true;            // the pin is the page's: its click-to-pin leaves it (clickCanvas)
        // A bar of the per-iteration strip scrubs to that firing, then pins it.
        const bar = e.target.closest?.("rect[data-t]");
        if (bar && r.classList.contains("kt-iters")) setIter("k:" + bar.dataset.t);
        selectPoint(+r.dataset.pid, rowAt(r));
      });
      tw.addEventListener("keydown", (e) => {
        if (e.key !== "Enter" && e.key !== " ") return;
        const r = e.target.closest?.(".kt-twrow");
        if (r) { e.preventDefault(); selectPoint(+r.dataset.pid, rowAt(r)); }
      });
    }
    // The copy button sits on the card's fold line: its press copies and leaves the fold as it was.
    const copyBtn = hostEl.querySelector(".kt-cardfold > summary .kt-cardcopy");
    if (copyBtn) copyBtn.addEventListener("click", (e) => { e.preventDefault(); copySummary(copyBtn); e.kscopeOwnClick = true; });
    const card = hostEl.querySelector('[data-kt="card"]');
    if (!card) return;
    const act = (e) => {
      const t = e.target.closest?.(".kt-cardtop");
      if (!t) return false;
      if (t.dataset.mark) { selectMark(t.dataset.mark, rowAt(t)); return true; }
      selectPoint(+t.dataset.pid, rowAt(t));
      return true;
    };
    card.addEventListener("click", (e) => { if (act(e)) e.kscopeOwnClick = true; });
    const lightRow = (e, on) => {
      const t = e.target.closest?.(".kt-cardtop");
      if (!t || (e.relatedTarget && t.contains(e.relatedTarget)) || (on && held())) return;
      if (t.dataset.mark) setMarkLit(on ? t.dataset.mark : null);
      else if (t.dataset.pid != null) lightPoints(on ? [+t.dataset.pid] : null);
    };
    card.addEventListener("mouseover", (e) => lightRow(e, true));
    card.addEventListener("mouseout", (e) => lightRow(e, false));
    card.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      if (act(e)) e.preventDefault();
    });
    if (!tw) return;
    // Keyboard readers: a focused strip row is a hover of its point's home firing.
    tw.addEventListener("focusin", (e) => {
      const r = e.target.closest?.(".kt-twrow");
      const home = r && homeMarkOf(+r.dataset.pid);
      if (home) focusHover(infoOf(+r.dataset.pid, home.warp, home.it), true, e.target);
    });
    tw.addEventListener("focusout", (e) => {
      if (!e.relatedTarget?.closest?.(".kt-twrow")) focusLeave(true, e.relatedTarget);
    });
  }
  function dragMove(e) {
    const d = DRAG;
    const x = e.clientX - d.box.left;
    if (d.pan) {
      const w = d.z1 - d.z0;
      const df = -((x - d.x0) / Math.max(d.width, 1)) * w;
      let f0 = Math.max(0, Math.min(1 - w, d.z0 + df));
      if (Math.abs(x - d.x0) >= 4) DRAGGED = true;
      setZoom(f0, f0 + w);
      // render() replaced the canvas mid-drag: follow the new element, or a pan stops after one frame.
      const svg = S.canvasEl && S.canvasEl.querySelector("svg.kt-svg");
      if (svg) { d.svg = svg; d.box = svg.getBoundingClientRect(); }
      d.x0 = x; d.z0 = f0; d.z1 = f0 + w;
      return;
    }
    showSel(Math.min(d.x0, x) + d.box.left - (S.canvasEl ? S.canvasEl.getBoundingClientRect().left : 0),
            Math.abs(x - d.x0));
  }
  function showSel(left, width) {
    if (!S.canvasEl || typeof document === "undefined") return;
    if (!SELEL || SELEL.parentNode !== S.canvasEl) {
      SELEL = document.createElement("div");
      SELEL.className = "kt-sel";
      S.canvasEl.appendChild(SELEL);
    }
    SELEL.style.left = (left + S.canvasEl.scrollLeft) + "px";
    SELEL.style.width = Math.max(width, 1) + "px";
    SELEL.style.height = S.canvasEl.scrollHeight + "px";
  }
  function clearSel() {
    if (SELEL && SELEL.parentNode) SELEL.parentNode.removeChild(SELEL);
    SELEL = null;
  }
  // An unfired marker answers for itself in its tray; on the axis the nearest
  // centre in the row wins, so a wide band never swallows a narrow one.
  function hitAt(e) {
    const t = e.target;
    if (!t || !t.closest) return null;
    const unf = t.closest("[data-unf]");
    if (unf) return { pid: +unf.dataset.pid, warp: +unf.dataset.warp,
                      it: unf.dataset.it || "" };
    const xb = t.closest("[data-xb]");
    if (xb) return { box: true, warp: +xb.dataset.warp, loop: null };
    const lb = t.closest("[data-loopbox]");
    if (lb) return { box: true, warp: +lb.dataset.warp, loop: +lb.dataset.loopbox };
    if (t.closest("[data-wb]")) return null;
    const fl = t.closest("[data-flag]");
    if (fl) return { flag: fl.dataset.flag, pid: +fl.dataset.pid };
    const g = t.closest(".kt-wrow");
    if (!g) return null;
    const svg = g.ownerSVGElement || g.closest("svg");
    if (!svg) return null;
    const box = svg.getBoundingClientRect();
    // A wait or mark inside a SASS block wins; the block answers only where nothing
    // else is in reach (D2.3), or on its own frame above or below the waits' bar.
    const hits = S.HITS.get(+g.dataset.warp) || [], px = e.clientX - box.left;
    const py = e.clientY - box.top, bar = hits.bar;
    const frame = bar && (py < bar[0] || py > bar[1])
      ? M.frameAt(hits.filter((h) => h.block), px, py) : null;
    const b = frame || M.nearestBand(hits.filter((h) => !h.block), px)
      || M.spanAt(hits.filter((h) => h.block), px);
    return b ? { pid: b.pid, warp: +g.dataset.warp, it: b.it || "",
                 mark: b.mark || null } : null;
  }
  function fitSelection() {
    for (const g of S.MODEL?.groups || []) {
      for (const r of g.rows) {
        if (S.PIN ? r.slot !== S.PIN.warp : S.FOCUS != null && r.slot !== S.FOCUS) continue;
        const mark = r.marks.find(m => m.fired && M.iterShows(m, S.ITER)
          && (S.PIN ? m.pid === S.PIN.pid && (S.PIN.it == null || m.it === S.PIN.it)
                  : select.selected()?.has(m.pid)));
        const range = mark || (!S.PIN && S.FOCUS != null ? r : null);
        if (!range) continue;
        const origin = g.origin - (r.shift || 0);
        const lo = (mark ? mark.c0 : r.lo) - origin;
        const hi = (mark ? mark.c1 : Math.max(r.hi, r.xb?.c1 || r.hi)) - origin;
        if (!Number.isFinite(lo) || !Number.isFinite(hi)) continue;
        const span = S.MODEL.span, pad = Math.max((hi-lo)*0.1, span*ZMIN);
        setZoom((lo-pad)/span, (hi+pad)/span);
        return;
      }
    }
  }
  // A pin was set or released (Ktimeline.resetHovers): every light a hover made goes, and the follow gives the listing
  // back unless the pin took it. The tip and the detail line stay with the pointer.
  function resetHover() {
    hoverKey = "";
    if (S.MARKLIT) setMarkLit(null);
    paintIssueHover(null);
    loopLit = false;
    lightPoints(null);
    const hi = hoverIntent();
    if (hi) ["ktmark", "kthover", "ktfollow"].forEach((slot) => hi.drop(slot));
    queueHover(null);
    queueFollow(null);
  }
  // The whole answer, as a pinned tip shows it.
  function fillTip(info, key) {
    if (!tip.has()) return;
    if (!info) { tip.hide(); return; }
    tip.show(detailHtml(info), key);
  }
  return { wire, wireViewControls, toggleHidden, afterRender, resetHover };
};
