"use strict";
// The Warp timeline's detail line under the canvas: the help line, and the sticky answer
// for a band focused from the keyboard, or hovered while the tooltips switch keeps the
// hover card closed (the card answers a hover, a pinned tip a pin). It never shrinks
// under the pointer: while it answers hovers it keeps the tallest answer for this
// capture and width, capped at a third of a short pane, then scrolls. ktimeline.js wires one per widget.
const KtDetail = {};
KtDetail.create = function (S, { hostEl, opts, Q, answer }) {
  const { hasDom } = KtTips;
  const { HINT } = KtPanel;
  const { AX, ROWH } = KtCanvas;
  const { infoOf, flagInfo } = Q;
  const { detailHtml, boxHtml, restLine, wireActs } = answer;
  // The reserve waits until ROWS_FIRST rows (or every row) fit above it: in a short
  // pane it sat where the first rows enter.
  const ROWS_FIRST = 10;
  // The rows a short scroller keeps between the sticky toolbar and the sticky line before the toolbar lets go.
  const ROWS_KEPT = 3;

  let detailEl = opts.detailEl || null;
  // The last answer shown, which a redraw shows again, and the floor the line keeps.
  let lastDetail = null, detailFloor = null, restShown = false;
  // A message (an error) outlasts the reader's leaving: only the next answer or capture replaces it.
  let lastIsMsg = false;
  // The scroller that caps the line, watched for height changes (a dragged dock divider).
  let capObs = null, capEl = null, capLast = null;
  let capBar = null, barLast = null;   // the toolbar the observer also watches, and its height at the last check
  let roomFor = 0, roomLast = null;
  let detailReserve = null;

  function setDetail(html, msg = false) {
    if (!detailEl) return;
    if (html === HINT && lastDetail) return;
    // The help already shown stays, so an open help fold stays open.
    if (html === HINT && restShown && detailEl.querySelector?.(":scope > details")) return;
    if (html !== HINT) { lastDetail = html; lastIsMsg = !!msg; }
    restShown = html === HINT;
    detailEl.innerHTML = html === HINT
      ? `<details><summary>timeline help</summary>${HINT}</details>${restLine()}` : html;
    wireActs(detailEl);
    KtTips.labelFocus(detailEl, S.FOCUS);
    holdDetailHeight();
  }
  // With the hover card on, an answer the line holds (a keyboard focus) goes when its reader
  // leaves, and the room it took with it. The help, and an open help fold, stay as they are.
  function clear() {
    if (!lastDetail || lastIsMsg) return;
    lastDetail = null;
    if (detailFloor) detailFloor.h = 0;
    setDetail(HINT);
  }
  // A redraw: the widget's own line is new (unless the host gave one), and shows the
  // last answer again at the reserved height.
  function redraw() {
    if (!opts.detailEl) detailEl = hostEl.querySelector('[data-kt="detail"]');
    reserveDetailHeight();
    setDetail(lastDetail || HINT, lastIsMsg);
  }
  // A retried action takes its earlier error message away.
  function dropMsg() {
    if (!lastIsMsg) return;
    lastDetail = null;
    lastIsMsg = false;
    setDetail(HINT);
  }
  // A new capture: its answers and their heights start over.
  function reset() {
    lastDetail = null;
    lastIsMsg = false;
    detailFloor = null;
  }
  function detailCap() {
    // Full window makes the host the scroller; docked, the dock's scroller caps.
    let el = hostEl;
    while (el && el !== document.body) {
      const oy = getComputedStyle(el).overflowY;
      if ((oy === "auto" || oy === "scroll") && el.clientHeight > 0) {
        watchCapScroller(el);
        return Math.max(40, Math.round(el.clientHeight / 3));
      }
      el = el.parentElement;
    }
    watchCapScroller(null);
    return Infinity;
  }
  // A dragged dock divider changes the pane's height, not its width: watch the
  // scroller and re-cap the line without a re-render.
  function watchCapScroller(el) {
    if (el === capEl || typeof ResizeObserver !== "function") return;
    if (capEl && capEl.removeEventListener) capEl.removeEventListener("scroll", onCapScroll);
    capEl = el;
    if (el && el.addEventListener) el.addEventListener("scroll", onCapScroll, { passive: true });
    try {
      if (!capObs) capObs = new ResizeObserver(() => {
        if (!capEl || !capEl.clientHeight) return;          // hidden: keep the cap
        const c = Math.max(40, Math.round(capEl.clientHeight / 3));
        if (c !== capLast || rowsRoom(roomFor) !== roomLast || capBar && capBar.offsetHeight !== barLast)
          holdDetailHeight();
      });
      capObs.disconnect();
      capBar = null;
      if (el) capObs.observe(el);
    } catch (e) { /* a scroller that cannot be observed keeps its cap until the next render */ }
  }
  function rowsRoom(line) {
    if (!capEl || !S.canvasEl || !S.canvasEl.querySelector || !capEl.getBoundingClientRect) return true;
    // A virtual canvas's page is there and sized from the start, else the first diagram.
    const first = S.canvasEl.querySelector(".kt-vpage, svg.kt-svg");
    if (!first) return true;
    const top = first.getBoundingClientRect().top;
    const rows = Math.min(AX + ROWS_FIRST * ROWH, S.canvasEl.getBoundingClientRect().bottom - top);
    return capEl.getBoundingClientRect().bottom - top >= line + rows;
  }
  function onCapScroll() {
    if (roomLast != null && rowsRoom(roomFor) !== roomLast) holdDetailHeight();
  }
  function holdDetailHeight() {
    if (!detailEl || !detailEl.getBoundingClientRect || !detailEl.style) return;
    // A hidden pane measures nothing: its cap and watch stay as they were.
    if (!detailEl.getBoundingClientRect().width) return;
    // A scroller at its end stays there: the reserve grows content under the last rows, never over them.
    const sc = capEl, atEnd = !!(sc && sc.clientHeight
      && sc.scrollHeight - sc.scrollTop - sc.clientHeight <= 1);
    const cap = hasDom() ? detailCap() : Infinity;
    capLast = cap;
    detailEl.style.maxHeight = Number.isFinite(cap) ? `min(132px, ${cap}px)` : "";
    detailEl.style.minHeight = "";
    detailEl.style.height = "";
    let r = detailEl.getBoundingClientRect();
    if (!r.width) return;
    if (!detailFloor || Math.abs(detailFloor.w - r.width) > 1) detailFloor = { w: r.width, h: 0, rest: 0 };
    const rest = detailEl.querySelector && detailEl.querySelector(":scope > .kt-restline");
    // While the line answers hovers, the sentence must fit inside the reserve, so a taller
    // one goes. With the hover card on there is no reserve and no hover answer to make
    // room for, so the sentence keeps its own line.
    if (rest && !KtTips.cardOn() && r.height > detailFloor.h + 0.5) {
      rest.remove(); r = detailEl.getBoundingClientRect();
    }
    detailFloor.h = Math.max(detailFloor.h, r.height);
    if (restShown) detailFloor.rest = Math.max(detailFloor.rest || 0, r.height);
    roomFor = Math.min(detailFloor.h, cap);
    roomLast = rowsRoom(roomFor);
    // A scroller too short for both sticky layers and a few rows lets the toolbar, the larger layer, scroll with
    // the rows, so the line never covers View options. roomFor, unlike the held height, stays put while
    // the rows scroll, so the toolbar never flips mid-scroll, and unsticking it moves nothing in the flow. The class
    // is the canvas's, so the scroll margins follow it with a plain class rule (kttips.js): a :has() rule there made
    // every DOM change on the page restyle the whole page.
    const bar = capEl && S.canvasEl && S.canvasEl.querySelector && S.canvasEl.querySelector(".kt-canvasbar");
    if (bar && S.canvasEl.classList) S.canvasEl.classList.toggle("kt-bar-scrolls",
      bar.offsetHeight + roomFor + AX + ROWS_KEPT * ROWH > capEl.clientHeight);
    // The toolbar's own height feeds the same check: opening View options grows it, and a render replaces it.
    if (bar !== capBar && capObs) {
      if (capBar) capObs.unobserve(capBar);
      capBar = bar || null;
      if (capBar) capObs.observe(capBar);
    }
    barLast = bar ? bar.offsetHeight : null;
    const held = roomLast ? roomFor : Math.min(detailFloor.rest || Math.min(r.height, 40), cap);
    detailEl.style.minHeight = held + "px";
    if (!roomLast) detailEl.style.height = held + "px";   // an answer scrolls inside
    KtTips.holdVar(S, hostEl, "--kt-detail-h", held + "px");
    if (atEnd && sc === capEl) sc.scrollTop = sc.scrollHeight;
  }
  // The tallest answer, measured in one hidden pass so the first hover near the
  // bottom cannot grow the line over the rows. Cached per capture, width, base, iteration.
  function reserveDetailHeight() {
    if (!detailEl || !S.DATA || !S.MODEL || !hasDom() || !detailEl.getBoundingClientRect) return;
    // With the hover card on, the line answers no hover: no room is held for one.
    if (KtTips.cardOn()) return;
    const w = detailEl.getBoundingClientRect().width;
    if (!w) return;
    const R = detailReserve;
    if (!(R && R.data === S.DATA && Math.abs(R.w - w) <= 1 && R.tb === S.TBASE && R.it === S.ITER))
      detailReserve = { data: S.DATA, w, tb: S.TBASE, it: S.ITER, h: tallestAnswer(w) };
    if (!detailFloor || Math.abs(detailFloor.w - w) > 1) detailFloor = { w, h: 0, rest: 0 };
    detailFloor.h = Math.max(detailFloor.h, detailReserve.h);
  }
  // Every point's, mark's and flag's answer (up to 256) laid out hidden at width w.
  function tallestAnswer(w) {
    const html = [], seen = new Set();
    S.MODEL.groups.forEach((g) => g.rows.forEach((r) => {
      (r.marks || []).forEach((m) => {
        if (!m.fired || seen.has("p" + m.pid) || html.length >= 256) return;
        seen.add("p" + m.pid);
        const info = infoOf(m.pid, r.slot, m.it, null);
        if (info) html.push(detailHtml(info, true));
      });
      KtModel.shownTicks(r).forEach((t) => {
        if (!t.fired || seen.has("m" + t.name) || html.length >= 256) return;
        seen.add("m" + t.name);
        const info = infoOf(t.pid, r.slot, t.it, t.name);
        if (info) html.push(detailHtml(info, true));
        const fl = flagInfo(t.name);
        if (fl) html.push(detailHtml(fl, true));
      });
      if (r.xb && !seen.has("xb")) { seen.add("xb"); html.push(boxHtml(r.slot)); }
      if (S.MODEL.loopBox) (r.loops || []).forEach((b) => {
        if (!seen.has("lb" + b.loop)) { seen.add("lb" + b.loop); html.push(boxHtml(r.slot, b.loop)); }
      });
    }));
    if (!html.length) return 0;
    const box = document.createElement("div");
    box.setAttribute("aria-hidden", "true");
    box.style.cssText = "position:absolute;left:0;top:0;visibility:hidden;pointer-events:none;"
      + "contain:layout paint;width:" + w + "px";
    box.innerHTML = html.map((x) => '<div class="kt-detail" style="position:static;max-height:none">'
      + x + "</div>").join("");
    (detailEl.parentNode || hostEl).appendChild(box);
    const cap = parseFloat(getComputedStyle(detailEl).maxHeight) || Infinity;
    let h = 0;
    [...box.children].forEach((c) => { h = Math.max(h, c.getBoundingClientRect().height); });
    box.remove();
    return Math.min(h, cap);
  }
  function dispose() {
    capObs?.disconnect();
    capEl?.removeEventListener?.("scroll", onCapScroll);
  }

  return { setDetail, clear, dropMsg, redraw, reset, has: () => !!detailEl,
           holds: (el) => !!(detailEl && el && detailEl.contains(el)),
           relink: () => detailEl && wireActs(detailEl), dispose };
};
