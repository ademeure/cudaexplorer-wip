"use strict";
// The Warp timeline's selection: the pin (one point or mark, its tip kept open), the
// points the SASS pane lights (hovered there, or selected), and the mark a flag hover
// lights. Each is state plus classes painted on the drawn canvas; a redraw paints them
// again (repaint). ktimeline.js wires one per widget.
const KtSelect = {};
KtSelect.create = function (S, { hostEl, opts, TIPP, Q, answer, detail, link, revealPinned, drawn, rowFrame }) {
  const M = KtModel;
  const { esc, pinTip, closePinTip, tipPlan } = KtTips;
  const { HINT } = KtPanel;
  const { diamondD } = KtCanvas;
  const { infoOf, homeMarkOf, perPointOf, namedSteps, rowOf } = Q;
  // A tip's arrows act later, after a render may be owed: they read the drawn model.
  const viaDrawn = typeof drawn === "function" ? drawn : (fn) => fn;
  const { detailHtml, pointTextOf, wireActs } = answer;
  const { setDetail } = detail;
  const { forgetHover } = link;

  // The reverse light: the points a hovered SASS row waits for, and the points selected
  // there. A class only; survives a re-render.
  // A loop box's hover lights through LIT too, with LIT_WARP its warp: then only that warp's last
  // firings light (never a first-iteration band or a ring entry), i.e. the loop's last iteration.
  let LIT = null, SELECTED_LIT = null;          // Set(pid) | null
  let LIT_WARP = null;

  const asSet = (pids) => (Array.isArray(pids) && pids.length ? new Set(pids.map(Number)) : null);
  function lightPoints(pids, warp) {
    const next = asSet(pids);
    if (next === null && LIT === null) return;   // a clear of nothing repaints nothing (a hover under a pin clears)
    LIT = next;
    LIT_WARP = next && warp != null ? warp : null;
    paintLit();
  }
  function lightSelectedPoints(pids) {
    SELECTED_LIT = asSet(pids);
    paintLit();
  }
  function paintLit() {
    if (!S.canvasEl) return;
    S.canvasEl.querySelectorAll(".kt-ovl-kt-lit").forEach((e) => e.remove());
    S.canvasEl.querySelectorAll(".kt-lit").forEach((e) => e.classList.remove("kt-lit"));
    hostEl.querySelectorAll(".kt-twrow.kt-lit").forEach((e) => e.classList.remove("kt-lit"));
    // A loop box's light dims the rest of the canvas (kttips.js .kt-loopdim), so its last iteration stands out.
    S.canvasEl.classList.toggle("kt-loopdim", !!LIT && LIT_WARP != null);
    if (!LIT && !SELECTED_LIT) return;
    const lit = pid => LIT?.has(pid) || SELECTED_LIT?.has(pid);
    // A light named for one warp (a loop box's last iteration) shows on that warp even when another is focused.
    const focused = warp => S.FOCUS == null || warp === S.FOCUS;
    const drawn = (pid, warp, it) => (SELECTED_LIT?.has(pid) && focused(warp))
      || (LIT?.has(pid) && (LIT_WARP == null ? focused(warp)
        : warp === LIT_WARP && it !== "first" && !/^r:/.test(it || "")));
    // markOverlays' own overlays carry their class already; a loop's light leaves the issue lines dark.
    S.canvasEl.querySelectorAll("[data-pid]").forEach((e) => {
      if (drawn(+e.dataset.pid, +e.dataset.warp, e.dataset.it) && !e.classList.contains("kt-ovl")
          && !(LIT_WARP != null && e.classList.contains("kt-issue"))) e.classList.add("kt-lit");
    });
    hostEl.querySelectorAll(".kt-twrow[data-pid]").forEach((e) => {
      if (lit(+e.dataset.pid)) e.classList.add("kt-lit");
    });
    markOverlays("kt-lit", (b, slot) => drawn(b.pid, slot, b.it));
  }

  function selectPoint(pid, at) {
    const home = homeMarkOf(pid);
    togglePin(pid, home ? home.warp : null, home ? home.it : null, at);
  }

  const tipKey = (pid, warp, it, mark) => "pt:" + pid + ":" + warp + ":" + (it == null ? "" : it)
    + (mark ? ":m:" + mark : "");

  // A drawn element of the point (or of its mark's tick) on `warp`, firing `it`; null for "any".
  // A flag is no warp's element, and a point's band is never its marks' ticks.
  function isBand(e, warp, it, mark) {
    if (e.classList.contains("kt-flag")) return false;
    const tick = e.classList.contains("kt-tick");
    if (mark ? (!tick || e.dataset.mark !== mark) : tick) return false;
    return (warp == null || +e.dataset.warp === warp) && (it == null || (e.dataset.it || "") === String(it));
  }
  // `reveal`: paint its virtual page and scroll it into view (a keyboard pin needs it).
  function bandOf(pid, warp, it, mark, reveal) {
    if (!S.canvasEl || !S.canvasEl.isConnected) return null;
    const pick = () => [...S.canvasEl.querySelectorAll(`[data-pid="${pid}"]`)]
      .find((e) => isBand(e, warp, it, mark)) || null;
    let el = pick();
    if (!el && reveal && S.VIRTUAL.length && revealPinned()) el = pick();
    if (el && reveal && el.scrollIntoView) el.scrollIntoView({ block: "nearest", inline: "nearest" });
    return el;
  }
  // The host clipped by every scrolling ancestor and the window.
  function paneRect() {
    const vw = typeof innerWidth === "number" ? innerWidth : 1200;
    const vh = typeof innerHeight === "number" ? innerHeight : 800;
    const R = { left: 0, top: 0, right: vw, bottom: vh };
    const cut = (q) => {
      R.left = Math.max(R.left, q.left); R.top = Math.max(R.top, q.top);
      R.right = Math.min(R.right, q.right); R.bottom = Math.min(R.bottom, q.bottom);
    };
    if (!hostEl || !hostEl.getBoundingClientRect) return R;
    cut(hostEl.getBoundingClientRect());
    for (let p = hostEl.parentElement; p && p !== document.body; p = p.parentElement) {
      const cs = typeof getComputedStyle === "function" ? getComputedStyle(p) : null;
      if (cs && /auto|scroll|hidden|clip/.test(cs.overflowX + cs.overflowY)) cut(p.getBoundingClientRect());
    }
    // A pane too small for any tip: the window, rather than a sliver.
    return R.right - R.left < 120 || R.bottom - R.top < 60
      ? { left: 0, top: 0, right: vw, bottom: vh } : R;
  }
  // A click pins the point with its tip beside the click; a click on the pin releases
  // it. Earlier tips stay until Escape or their close button, so two waits sit side by side.
  // `spot`: a step from a tip's arrows opens the new tip at {right, top}, that tip's corner.
  function togglePin(pid, warp, it, at, mark, spot) {
    mark = mark || null;
    const key = TIPP + tipKey(pid, warp, it, mark);
    if (S.PIN && S.PIN.pid === pid && S.PIN.warp === warp && (S.PIN.mark || null) === mark
        && (S.PIN.it == null || it == null || S.PIN.it === it)) {
      S.PIN = null;
      paintPin();
      setDetail(HINT);
      closePinTip(key);
      if (opts.onPick) opts.onPick(null);
      return;
    }
    S.PIN = Object.assign({ pid, warp, it: it == null ? null : String(it) }, mark ? { mark } : {});
    paintPin();
    forgetHover();
    const info = infoOf(pid, warp, it, mark);
    if (info) {
      // A pin made without a click (N/P, a strip row) opens beside the band, scrolled
      // into view first, and stays in the pane following the band.
      const own = !at || !!at.band;
      const band = own ? bandOf(pid, warp, it, mark, !at) : null;
      const br = band ? band.getBoundingClientRect() : null;
      const box = !at && !br && S.canvasEl && S.canvasEl.getBoundingClientRect
        ? S.canvasEl.getBoundingClientRect() : null;
      const plan = tipPlan(at, br, box);
      const what = mark ? "mark" : M.WAIT_KINDS.includes(info.point.kind) ? "wait" : "point";
      const step = tipSteps({ pid, warp, it: S.PIN.it, mark }, what);
      const tipEl = pinTip({ key, spot, step,
               title: (mark ? M.markLabel(mark) : what === "wait" ? "Wait" : M.pointLabel(info.point))
                 + (warp != null ? " · warp " + warp : ""),
               html: detailHtml(info, true), text: pointTextOf(info), x: plan.x, y: plan.y,
               within: plan.own ? paneRect() : null,
               anchor: plan.follow ? () => {
                 const b = bandOf(pid, warp, it, mark, false), R = paneRect();
                 const r = b && b.getBoundingClientRect();
                 if (!r || !(r.width || r.height) || r.bottom < R.top || r.top > R.bottom
                     || r.right < R.left || r.left > R.right) return { within: R };   // out of view: the pane
                 return { x: r.left + plan.fx * r.width, y: r.top + plan.dy, within: R };
               } : null });
      if (tipEl) { tipEl._ktOwner = S; tipEl._ktStep = step; }
      wireActs(tipEl);
    }
    if (opts.onPick) opts.onPick(info);
  }

  // A flag, a card's mark row and Shift+N/P pin the firing the flag stands for: on the first warp that draws a firing
  // of the mark, its home firing (its last, r.ticks), drawn as itself or as the ring entry of the same firing. Only
  // where the iteration view leaves that firing out does the latest firing the row draws stand in, and only where no
  // warp draws one does the first warp's home firing.
  function selectMark(name, at) {
    let first = null;
    for (const g of S.MODEL ? S.MODEL.groups : []) for (const r of g.rows) {
      const home = (r.ticks || []).find((x) => x.name === name && x.fired);
      if (!home) continue;
      const drawn = M.shownTicks(r).filter((x) => x.name === name && x.fired);
      const t = drawn.find((x) => x.c0 === home.c0) || drawn.sort((a, b) => a.c0 - b.c0).at(-1);
      if (t) return togglePin(t.pid, r.slot, t.it, at, name);
      first = first || { t: home, r };
    }
    if (first) return togglePin(first.t.pid, first.r.slot, first.t.it, at, name);
  }

  // N/P step through waits only, +1 to the next smaller; Shift+N/P (`named`) takes
  // blocks, brackets and marks in reach order.
  function rankedPids() {
    return (perPointOf() || []).filter((r) => r.median != null && r.n > 0
        && M.WAIT_KINDS.indexOf(r.pt.kind) >= 0)
      .slice().sort((a, b) => b.median - a.median).map((r) => r.pid);
  }
  function stepPin(dir, named) {
    const steps = named ? namedSteps() : rankedPids().map((pid) => ({ pid, mark: null }));
    if (!steps.length) return;
    const at = !S.PIN ? -1
      : steps.findIndex((x) => x.pid === S.PIN.pid && (x.mark || null) === (S.PIN.mark || null));
    const last = steps.length - 1;
    const next = at < 0 ? (dir > 0 ? 0 : last) : Math.max(0, Math.min(last, at + dir));
    if (next === at) return;
    if (steps[next].mark) selectMark(steps[next].mark); else selectPoint(steps[next].pid);
  }

  // The items a warp's row draws in the current view, in time order: its fired waits,
  // spans and stamps, then a mark's tick (one per firing the view keeps) after the point it
  // sits on. Hidden classes and items outside the zoom window are not drawn.
  function warpItems(warp) {
    const row = warp == null || !S.MODEL ? null : rowOf(warp);
    if (!row) return [];
    const fr = typeof rowFrame === "function" ? rowFrame(warp) : null;
    const inView = (c0, c1) => !fr || M.inWindow(fr.ax, c0 - fr.o, c1 - fr.o);
    const items = [];
    (row.marks || []).forEach((mk) => {
      if (mk.fired && !M.isMark(mk.pt) && !S.HIDE.has(mk.cls) && inView(mk.c0, mk.c1))
        items.push({ pid: mk.pid, it: mk.it || "", mark: null, c0: mk.c0, c1: mk.c1, k: 0 });
    });
    if (!S.HIDE.has("mark"))
      M.shownTicks(row).forEach((t) => {
        if (t.fired && inView(t.c0, t.c0))
          items.push({ pid: t.pid, it: t.it || "", mark: t.name, c0: t.c0, c1: t.c0, k: 1 });
      });
    // An outer span before the waits it holds; a stable sort keeps the drawn order on ties.
    return items.sort((a, b) => a.c0 - b.c0 || b.c1 - a.c1 || a.k - b.k);
  }
  const sameItem = (x, p) => x.pid === p.pid && (x.mark || null) === (p.mark || null)
    && (p.it == null || x.it === String(p.it));
  // The items before and after `p` ({pid, it, mark}) on its warp, and (`same`) the firings of the same
  // point (the same mark, for a mark) before and after it there; null when p is not one of them.
  function warpNeighbours(warp, p) {
    const items = warpItems(warp);
    const at = items.findIndex((x) => sameItem(x, p));
    if (at < 0) return null;
    const own = items.filter((x) => x.pid === items[at].pid && x.mark === items[at].mark);
    const k = own.indexOf(items[at]);
    return { prev: items[at - 1] || null, next: items[at + 1] || null,
             same: { prev: own[k - 1] || null, next: own[k + 1] || null } };
  }
  // A tip's arrows: which neighbours they reach (`near`), and the step an arrow takes: `dir` -1 or 1, `same`
  // for the amber pair, which walks the point's own firings. Null off any warp; an item the view no longer
  // draws reaches none. `what` names the point in the amber arrows' titles: wait, mark or point.
  function tipSteps(self, what) {
    if (self.warp == null) return null;
    const go = (dir, el, same) => {
      const near = warpNeighbours(self.warp, self), pair = near && (same ? near.same : near);
      stepItem(self, pair && pair[dir < 0 ? "prev" : "next"], el,
               `.${same ? "kt-pinsame" : "kt-pinstep"}[data-dir="${dir}"]`);
    };
    return { near: warpNeighbours(self.warp, self), self, what, go: viaDrawn(go) };
  }
  // A redraw (a class shown or hidden, a zoom, another iteration) changes what each
  // open tip's arrows reach.
  function refreshSteps() {
    for (const el of KtTips.PINNED.values()) {
      const step = el._ktOwner === S ? el._ktStep : null;
      if (step) KtTips.paintSteps(el, warpNeighbours(step.self.warp, step.self));
    }
  }
  // The ← and → keys while a tip is open take its white arrows' step: `el`'s (the tip holding the focus), else the
  // pin's own tip's; false when neither is open (the keys then pan).
  function stepPinned(dir, el) {
    el = el || (S.PIN && KtTips.PINNED.get(TIPP + tipKey(S.PIN.pid, S.PIN.warp, S.PIN.it, S.PIN.mark)));
    if (!el || !el._ktStep) return false;
    el._ktStep.go(dir, el, false);
    return true;
  }
  // An arrow on `from`'s tip pins `to`, an item of the same warp; its tip opens at `fromEl`'s top right
  // corner, or a stagger lower when that tip is kept open. `arrow` selects the pressed arrow, which stays
  // under the pointer and keeps the keyboard focus.
  function stepItem(from, to, fromEl, arrow) {
    if (!to || (S.PIN && S.PIN.warp === from.warp && sameItem(to, S.PIN))) return;
    const r = fromEl && fromEl.getBoundingClientRect ? fromEl.getBoundingClientRect() : null;
    const kept = !!fromEl && fromEl.dataset.keepOpen === "true";
    // `room`: the widest the new tip may be and still reach this arrow from the left margin. The
    // pin bar ends left of the old tip's scrollbar, if it has one (classic scrollbars).
    const bar = fromEl && fromEl.querySelector(".kt-pinbar");
    const spot = r ? { right: r.right, top: r.top + (kept ? 18 : 0),
                       room: (bar ? bar.getBoundingClientRect().right : r.right) - 8 } : null;
    const pressed = !kept && fromEl ? fromEl.querySelector(arrow) : null;
    const was = pressed ? pressed.getBoundingClientRect() : null;
    const held = !!fromEl && typeof document !== "undefined" && fromEl.contains(document.activeElement);
    // Closing a tip that holds the focus hands it to the canvas, whose focus scrolls the page.
    if (held && document.activeElement.blur) document.activeElement.blur();
    togglePin(to.pid, from.warp, to.it, null, to.mark, spot);
    // A keyboard user keeps stepping on the new tip's same arrow. At the warp's end the tip
    // itself takes the focus, so the next Enter does not walk back.
    const el = KtTips.PINNED.get(TIPP + tipKey(to.pid, from.warp, to.it, to.mark));
    // The pressed arrow stays under the pointer: a tip that scrolls loses its scrollbar's width
    // from the bar, so the right edge alone does not hold the arrow still.
    const now = was && el ? el.querySelector(arrow) : null;
    if (now) {
      const nb = now.getBoundingClientRect(), tb = el.getBoundingClientRect();
      const dx = was.left - nb.left, dy = was.top - nb.top;
      if (Math.abs(dx) >= 0.25 || Math.abs(dy) >= 0.25) {
        if (el._ktFloat && el._ktFloat.moveTo) el._ktFloat.moveTo(tb.left + dx, tb.top + dy);
        else { el.style.left = (tb.left + dx) + "px"; el.style.top = (tb.top + dy) + "px"; }
      }
    }
    if (held && el) {
      const b = el.querySelector(`${arrow}:not(:disabled)`);
      if (!b) el.tabIndex = -1;
      (b || el).focus({ preventScroll: true });
    }
  }

  function setMarkLit(name) {
    name = name || null;
    if (name === S.MARKLIT) return;
    S.MARKLIT = name;
    paintMarkLit();
  }
  const attrQ = (v) => String(v).replace(/["\\]/g, "\\$&");
  // The lit mark's ticks, its flag, and a guide from the flag down the rows.
  function paintMarkLit() {
    if (!S.canvasEl) return;
    S.canvasEl.querySelectorAll(".kt-mlit").forEach((e) => e.classList.remove("kt-mlit"));
    let guide = S.canvasEl.querySelector(".kt-flagguide");
    const fl = S.MARKLIT && S.canvasEl.querySelector(`.kt-flag[data-flag="${attrQ(S.MARKLIT)}"]`);
    if (S.MARKLIT)
      S.canvasEl.querySelectorAll(`[data-mark="${attrQ(S.MARKLIT)}"]`)
        .forEach((e) => e.classList.add("kt-mlit"));
    if (fl) fl.classList.add("kt-mlit");
    const lane = fl && fl.ownerSVGElement;
    const rows = lane && lane.nextElementSibling;
    if (!fl || !rows || !rows.getBoundingClientRect) { if (guide) guide.remove(); return; }
    const cb = S.canvasEl.getBoundingClientRect(), lb = lane.getBoundingClientRect();
    const xb = fl.querySelector("line").getBoundingClientRect(), rb = rows.getBoundingClientRect();
    if (!guide) {
      guide = document.createElement("div");
      guide.className = "kt-flagguide";
      S.canvasEl.appendChild(guide);
    }
    guide.style.left = (xb.left - cb.left + S.canvasEl.scrollLeft) + "px";
    guide.style.top = (lb.bottom - cb.top + S.canvasEl.scrollTop) + "px";
    guide.style.height = Math.max(0, rb.bottom - lb.bottom) + "px";
  }

  function paintIssueHover(hit) {
    if (!S.canvasEl) return;
    S.canvasEl.querySelectorAll(".kt-issue").forEach(e => {
      e.classList.toggle("kt-hover", !!hit && +e.dataset.pid === hit.pid
        && +e.dataset.warp === hit.warp && (e.dataset.it || "") === (hit.it || ""));
    });
  }

  function paintPin() {
    if (!S.canvasEl) return;
    S.canvasEl.querySelectorAll(".kt-ovl-kt-pinned").forEach((e) => e.remove());
    S.canvasEl.querySelectorAll(".kt-pinned").forEach((e) => e.classList.remove("kt-pinned"));
    hostEl.querySelectorAll(".kt-twrow.kt-pin, .kt-cardtop.kt-pin")
      .forEach((e) => e.classList.remove("kt-pin"));
    if (!S.PIN) return;
    if (!S.PIN.mark)
      markOverlays("kt-pinned", (b, slot) => b.pid === S.PIN.pid
        && (S.PIN.warp == null || slot === S.PIN.warp) && (S.PIN.it == null || (b.it || "") === S.PIN.it));
    // A pinned mark is its tick, flag and card row; a pinned point never lights its marks' ticks.
    const mark = S.PIN.mark || null;
    const cr = mark ? hostEl.querySelector(`.kt-cardtop[data-mark="${attrQ(mark)}"]`)
      : hostEl.querySelector(`.kt-cardtop[data-pid="${S.PIN.pid}"]`);
    if (cr) cr.classList.add("kt-pin");
    S.canvasEl.querySelectorAll(`[data-pid="${S.PIN.pid}"]`).forEach((e) => {
      if (!e.classList.contains("kt-ovl") && isBand(e, S.PIN.warp, S.PIN.it, mark))
        e.classList.add("kt-pinned");
    });
    if (mark) {
      const fl = S.canvasEl.querySelector(`.kt-flag[data-flag="${attrQ(mark)}"]`);
      if (fl) fl.classList.add("kt-pinned");
      return;
    }
    const r = hostEl.querySelector(`.kt-twrow[data-pid="${S.PIN.pid}"]`);
    if (r) r.classList.add("kt-pin");
  }

  // Pins and lights over a row painted by class, whose marks have no elements:
  // drawn as overlays carrying `cls`. Old overlays go by their own `kt-ovl-<cls>`
  // class, so a light's repaint never takes the pin's overlay with it.
  function markOverlays(cls, want) {
    if (!S.canvasEl) return;
    S.canvasEl.querySelectorAll(`.kt-ovl-${cls}`).forEach((e) => e.remove());
    S.canvasEl.querySelectorAll('.kt-wrow[data-merged="1"]').forEach((g) => {
      const slot = +g.dataset.warp;
      const hits = S.HITS.get(slot);
      if (!hits) return;
      let h = "";
      hits.forEach((b) => {
        if (!b.set || !want(b, slot)) return;
        const ids = `data-pid="${esc(b.pid)}" data-warp="${slot}" data-it="${esc(b.it || "")}"`;
        h += b.by != null
          ? `<rect class="kt-band ${b.cc} ${cls} kt-ovl kt-ovl-${cls}" x="${b.x0}" y="${b.by}" `
            + `width="${b.x1 - b.x0}" height="${b.bh}" rx="1.5" ${ids}/>`
          : `<path class="kt-mark ${b.cc} ${cls} kt-ovl kt-ovl-${cls}" d="${diamondD(b.x0, hits.bar[0])}" `
            + `${ids}/>`;
      });
      if (!h) return;
      const sets = g.querySelectorAll(":scope > path.kt-set");
      if (sets.length) sets[sets.length - 1].insertAdjacentHTML("afterend", h);
      else g.insertAdjacentHTML("beforeend", h);
    });
  }

  // Rows painted again (a virtual page, an expanded warp): their pin and lights come back.
  function repaintRows() {
    if (S.PIN) paintPin();
    if (LIT || SELECTED_LIT) paintLit();
  }
  // A whole redraw: the rows, and the lit mark's flag and guide.
  function repaint() {
    repaintRows();
    refreshSteps();
    if (S.MARKLIT) paintMarkLit();
  }
  // A new capture: no pin, no light carried over.
  function reset() {
    S.PIN = null; S.MARKLIT = null;
    LIT = null; SELECTED_LIT = null; LIT_WARP = null;
  }

  return { lightPoints, lightSelectedPoints, selectPoint, selectMark, togglePin, stepPin, stepPinned,
           setMarkLit, paintIssueHover, paintPin, repaint, repaintRows, reset,
           hovered: () => LIT, selected: () => SELECTED_LIT,
           lit: () => (LIT || SELECTED_LIT ? [...new Set([...(LIT || []), ...(SELECTED_LIT || [])])]
             : null) };
};
