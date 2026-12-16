"use strict";
// Pipeline view row anchoring, cycle stepping, playback loop, and SASS-row highlighting.
(function () {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  const { clamp, tip, model, occOf, drawnFixed, lowerBound, colOf, col, sbIntervals } = window.SassPipeModel;

  const DWELL_MS = 250;                // a row hovered this long is "looked at"
  const RATE_SETTING = "sass.pipe.playRate";
  const RATES = [1, 2, 3, 5, 8, 12, 20];
  const RATE_DEF = 3;
  const PLAY_LEAD = 3;                 // one cycle a tick from this many cycles before an event
  const PLAY_DIV = 4;                  // in a wait, a tick crosses about 1/PLAY_DIV of what is left
  const JUMP_SETTING = "sass.pipe.jumpOnHighlight";

  let ON, KS, GLYPH, view, ANCHOR, panel, head, LISTING,
      resizeDrag, resizeHoverAt, entry, current, sectionAsked, syncView,
      scheduleFetch, schedulePaint, paintLock, pinHeld, onListing;

  /**
   * Binds shared SassPipe state and callbacks into the playback/anchoring module.
   * @param {Object} h Shared state snapshot and orchestrator callbacks.
   * @returns {void}
   */
  function bind(h) {
    ({ ON, KS, GLYPH, view, ANCHOR, panel, head, LISTING,
        resizeDrag, resizeHoverAt, entry, current, sectionAsked, syncView,
        scheduleFetch, schedulePaint, paintLock, pinHeld, onListing } = h);
  }

  let gotEvent = false, hoverRow = null, hoverSince = 0, dwellRow = null, selectedRow = null;
  let ROWMAP = { rows: null, map: null };
  let PLAYING = false, PLAY_TIMER = 0, PLAY_FAST = false, PLAY_ENTRY = null, PLAY_AT = 0;
  let LIT = null, LIT_ROW = null, LIT_IDX = null;
  let HL = null;

  function noteHover(row) {
    const now = performance.now();
    if (hoverRow != null && now - hoverSince >= DWELL_MS) dwellRow = hoverRow;
    hoverRow = row; hoverSince = now;
  }
  function onRowHover(ev) {
    if (!ON) return;
    gotEvent = true;
    const d = ev.detail || {};
    if (d.listing != null && d.listing !== LISTING) {
      LISTING = d.listing;
      if (typeof onListing === "function") onListing(d.listing);
      scheduleFetch();
    }
    if (resizeDrag || resizeHoverAt) return;
    const was = selectedRow;
    selectedRow = Number.isInteger(d.selected) ? d.selected : null;
    const row = Number.isInteger(d.row) ? d.row : null;
    noteHover(row);
    // A hover never stops or retargets playback; a click does.
    if (PLAYING) {
      if (selectedRow !== was && selectedRow != null) stopPlay();
      else return;
    }
    if (view.locked) return;
    if (row != null) anchorRow(row);
    else if (selectedRow != null) anchorRow(selectedRow);
  }
  function onMouseOver(ev) {
    if (!ON || gotEvent || resizeDrag || resizeHoverAt) return;
    const t = ev.target;
    const r = t && t.closest ? t.closest("#sass .row[data-i]") : null;
    const row = r ? +r.dataset.i : null;
    if (row === hoverRow) return;
    if (row == null && (!t || !t.closest || !t.closest("#sass"))) {
      if (hoverRow == null) return;
    }
    noteHover(row);
    if (PLAYING) return;
    if (!view.locked && row != null) anchorRow(row);
  }
  function onRowFocus(ev) {
    if (!ON || PLAYING || view.locked || resizeDrag) return;
    if (typeof hClearResizeHover === "function") hClearResizeHover();
    const t = ev.target;
    const r = t && t.closest ? t.closest("#sass .row[data-i]") : null;
    if (!r) return;
    const row = +r.dataset.i;
    noteHover(row);
    if (row !== view.row) anchorRow(row);
  }
  let hClearResizeHover = null;
  function setClearResizeHover(fn) { hClearResizeHover = fn; }

  function onPanelEnter() {
    if (view.locked || PLAYING) return;
    const now = performance.now();
    if (hoverRow != null && now - hoverSince >= DWELL_MS) dwellRow = hoverRow;
    const back = selectedRow != null ? selectedRow : dwellRow;
    if (back != null && back !== view.row) anchorRow(back);
  }
  function listingRows() {
    try {
      const r = window.AppLive && AppLive.sassRows ? AppLive.sassRows() : null;
      if (Array.isArray(r) && r.length) return r;
    } catch (e) { }
    const c = current();
    return c ? c.insns : [];
  }
  function idxOfRow(row) {
    const rows = listingRows(), ins = rows[row];
    if (!ins || ins.label != null) return null;
    const c = current();
    const k = Number.isInteger(ins.idx) ? ins.idx : c && c.M && c.M.idxOf ? c.M.idxOf[row] : null;
    const s = sectionAsked();
    return k == null || !s ? k : s[0] <= k && k < s[1] ? k - s[0] : null;
  }
  function rowOfIdx(idx, rows = listingRows(), base = sectionAsked()?.[0] ?? 0) {
    if (ROWMAP.rows !== rows) {
      const map = new Map();
      rows.forEach((ins, i) => { if (ins && Number.isInteger(ins.idx)) map.set(ins.idx, i); });
      ROWMAP = { rows, map };
    }
    return ROWMAP.map.get(idx + base);
  }
  function setAnchor(row) {
    const c = current();
    ANCHOR.flow = c ? c.flow : null;
    ANCHOR.row = row;
  }

  /**
   * Anchors the pipeline view to listing `row` and schedules a repaint.
   * @param {number} row Listing row index.
   * @returns {void}
   */
  function anchorRow(row) {
    if (idxOfRow(row) == null) return;
    stopPlay();
    setAnchor(row);
    view.ent = null;                       // the cycle is read again, at this row
    syncView();
    schedulePaint();
  }

  /**
   * Steps the pipeline cycle forward or backward, optionally jumping to the next/previous issue cycle.
   * @param {number} d Direction (`-1` or `1`).
   * @param {boolean=} jump When true, jump to the next or previous instruction issue cycle.
   * @returns {void}
   */
  function stepT(d, jump) {
    stopPlay();
    const e = syncView();
    if (!e || e.st !== "ok" || e !== view.ent) return;
    const m = model(e);
    if (view.T == null) { if (!m.ord.length) return; view.T = m.tOrd[0]; }
    if (jump) {
      const a = lowerBound(m.tOrd, view.T + (d > 0 ? 1 : 0));
      const b = d > 0 ? a : a - 1;
      if (b >= 0 && b < m.ord.length) view.T = m.tOrd[b];
    } else {
      const lo = m.tOrd.length ? m.tOrd[0] - m.D : 0;
      const hi = m.tOrd.length ? m.tOrd[m.tOrd.length - 1] + m.W : 0;
      view.T = clamp(view.T + d, lo, hi);
    }
    schedulePaint();
  }

  // Playback: one cycle a tick, crossing pure-wait stretches in larger steps (docs/PIPELINE_VIEW.md "Stepping and playback").
  function playRate() {
    let v = null;
    try { v = KS && KS.get ? KS.get(RATE_SETTING) : null; } catch (e) { v = null; }
    return RATES.includes(v) ? v : RATE_DEF;
  }
  const playMs = () => Math.round(1000 / playRate());
  function setRate(d) {
    const k = RATES.indexOf(playRate()), n = clamp(k + d, 0, RATES.length - 1);
    if (n === k) return;
    try { if (KS && KS.set) KS.set(RATE_SETTING, RATES[n]); } catch (e) { }
    if (PLAYING) {
      if (PLAY_TIMER) clearTimeout(PLAY_TIMER);
      PLAY_TIMER = setTimeout(tick, Math.max(0, playMs() - (performance.now() - PLAY_AT)));
    }
    paintPlay();
  }

  /**
   * Computes merged active `[first, last]` cycle spans where pipeline state changes.
   * @param {Object} m Prepared pipeline model from `SassPipeModel.model`.
   * @returns {Array<[number, number]>}
   */
  function activity(m) {
    if (m.act) return m.act;
    const R = m.R, iv = [];
    const span = (a, b) => { if (b >= a) iv.push([a, b]); };
    const OFFS = ["lat", "latx", "rrel", "busy", "pgrd", "pdat", "br", "bw"];
    for (const j of m.ord) {
      const t = R.t[j];
      span(t - m.D, t);
      const offs = OFFS.map((k) => col(m, k, j)).filter((v) => v > 0);
      if (R.busy[j] > 0) span(t, t + R.busy[j]);
      if (drawnFixed(m, j)) span(t, t + Math.max(R.latx[j] >= m.xc.last ? R.latx[j] + 1 : m.xc.last, ...offs) +
                                        occOf(m, j) - 1);
      else for (const o of offs) span(t + o, t + o);
    }
    for (const b of sbIntervals(m)) for (const v of b) if (Number.isFinite(v.e)) span(v.e, v.e);
    if (m.fill) for (const f of m.fill) span(f.lo, f.hi);
    iv.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    const out = [];
    for (const [a, b] of iv) {
      const L = out[out.length - 1];
      if (L && a <= L[1] + 1) L[1] = Math.max(L[1], b);
      else out.push([a, b]);
    }
    return (m.act = out);
  }

  /**
   * Chooses the next playback cycle after `T`, fast-forwarding through long wait intervals.
   * @param {Object} m Prepared pipeline model.
   * @param {number} T Current cycle.
   * @returns {{T: number, fast: boolean}|null}
   */
  function playNext(m, T) {
    const A = activity(m);
    let lo = 0, hi = A.length;
    while (lo < hi) { const md = (lo + hi) >> 1; if (A[md][1] <= T) lo = md + 1; else hi = md; }
    if (lo >= A.length) return null;
    const nx = Math.max(A[lo][0], T + 1), gap = nx - T;
    if (gap <= PLAY_LEAD) return { T: T + 1, fast: false };
    const to = Math.min(T + Math.max(2, Math.ceil((gap - PLAY_LEAD) / PLAY_DIV)), nx - PLAY_LEAD);
    return { T: to, fast: to - T > 2 };
  }

  function play() {
    if (PLAYING || !ON) return;
    const e = syncView();
    if (!e || e.st !== "ok" || e !== view.ent) return;
    const m = model(e);
    if (!m.ord.length) return;
    if (view.T == null || !playNext(m, view.T)) view.T = m.tOrd[0];
    PLAYING = true; PLAY_FAST = false; PLAY_ENTRY = e;
    PLAY_AT = performance.now();
    PLAY_TIMER = setTimeout(tick, playMs());
    paintPlay();
    schedulePaint();
  }
  function stopPlay() {
    if (PLAY_TIMER) { clearTimeout(PLAY_TIMER); PLAY_TIMER = 0; }
    if (!PLAYING) return;
    PLAYING = false; PLAY_FAST = false; PLAY_ENTRY = null;
    paintPlay();
  }
  const togglePlay = () => (PLAYING ? stopPlay() : play());
  function tick() {
    PLAY_TIMER = 0;
    if (!PLAYING) return;
    const e = entry();
    if (!ON || e !== PLAY_ENTRY || !e || e.st !== "ok" || e !== view.ent || view.T == null) { stopPlay(); return; }
    const m = model(e), nx = playNext(m, view.T);
    if (!nx) { stopPlay(); return; }
    view.T = nx.T; PLAY_FAST = nx.fast;
    schedulePaint();
    if (!playNext(m, view.T)) { stopPlay(); return; }
    paintPlay();
    PLAY_AT = performance.now();
    PLAY_TIMER = setTimeout(tick, playMs());
  }
  const playTip = () => `Steps ${playRate()} times a second, fast through waits (Space); - or + changes the speed`;
  const stepWord = (word, alt) => `<span class="sp-stepw" data-alt="${alt}">${word}</span>`;
  function paintPlay() {
    if (panel) panel.classList.toggle("sp-playing", PLAYING);
    const b = head && head.__play;
    if (!b) return;
    paintLock();
    const st = PLAYING ? "playing" : "paused", sp = PLAYING && PLAY_FAST ? "fast" : "1";
    if (b.dataset.state !== st) b.dataset.state = st;
    if (b.dataset.speed !== sp) b.dataset.speed = sp;
    // each word holds room for its other face (data-alt), so play never moves the buttons under the pointer
    const face = (PLAYING ? GLYPH.pause : GLYPH.play) + stepWord(PLAYING ? "pause" : "play", PLAYING ? "play" : "pause") +
      `<span class="sp-rate">${playRate()}/s</span>` + GLYPH.fast;
    if (b.__face !== face) {
      const was = b.__face ? b.__face.startsWith(GLYPH.pause) : false;
      if (PLAYING && !was && window.KTooltips && KTooltips.hide && (b.getAttribute("aria-describedby") || "").includes("ktTip"))
        KTooltips.hide();
      b.innerHTML = face; b.__face = face;
      b.setAttribute("aria-label", PLAYING ? `pause (${playRate()} cycles a second)` : `play (${playRate()} cycles a second)`);
      tip(b, PLAYING ? `Pause (Space): the view stays on its cycle. The pointer moving never pauses it` : playTip());
    }
    const k = RATES.indexOf(playRate());
    for (const [btn, slow] of [[head.__prev, true], [head.__next, false]]) {
      if (!btn) continue;
      const act = PLAYING ? (slow ? "slower" : "faster") : (slow ? "prev" : "next");
      const edge = PLAYING && (slow ? k <= 0 : k >= RATES.length - 1);
      const w = slow ? "slower" : "faster";
      const bf = PLAYING ? (slow ? GLYPH.slower + stepWord(w, "cycle") : stepWord(w, "cycle") + GLYPH.faster)
        : (slow ? GLYPH.prev + stepWord("cycle", w) : stepWord("cycle", w) + GLYPH.next);
      if (btn.dataset.act !== act) btn.dataset.act = act;
      btn.classList.toggle("sp-edge", edge);
      btn.setAttribute("aria-disabled", String(edge));
      if (btn.__face !== bf) {
        if (btn.__face && window.KTooltips && KTooltips.hide && (btn.getAttribute("aria-describedby") || "").includes("ktTip"))
          KTooltips.hide();
        btn.innerHTML = bf; btn.__face = bf;
        btn.setAttribute("aria-label", PLAYING ? (slow ? "slower" : "faster") : (slow ? "previous cycle" : "next cycle"));
        // ("+" is the list's own joiner: "=" is the same key unshifted, and the panel takes both)
        btn.setAttribute("aria-keyshortcuts", PLAYING ? (slow ? "-" : "=") : (slow ? "ArrowLeft Shift+ArrowLeft" : "ArrowRight Shift+ArrowRight"));
        tip(btn, PLAYING ? (slow ? "Slower playback (-): fewer cycles a second" : "Faster playback (+): more cycles a second")
          : (slow ? "One cycle back (←; Shift: the previous issue)" : "One cycle on (→; Shift: the next issue)"));
      }
    }
  }

  // Highlight from a chip: a class on the row only, so the view keeps its cycle. A windowed listing repaints
  // rows as it scrolls, so the lit row takes its class again on each paint.
  const jumpWanted = () => { try { return !!(KS && KS.get && KS.get(JUMP_SETTING) !== false); } catch (e) { return false; } };
  function markLit(el) {
    el.classList.add("sp-lit");
    const e = entry();
    if (e && e.st === "ok") el.style.setProperty("--sp-u", colOf(model(e), LIT_IDX));
    LIT = el;
  }
  function applyLit(idx) {
    if (LIT) { LIT.classList.remove("sp-lit"); LIT.style.removeProperty("--sp-u"); LIT = null; }
    LIT_ROW = LIT_IDX = null;
    if (idx == null) return;
    const row = rowOfIdx(idx);
    if (row == null) return;
    LIT_ROW = row; LIT_IDX = idx;
    const jump = jumpWanted() && window.Panes && Panes.rowFor && Panes.scrollIntoBand;
    if (!jump) {
      const el = document.querySelector(`#sass .row[data-i="${row}"]`);
      if (el) markLit(el);
      return;
    }
    // A windowed listing that cannot scroll to the row paints its own band back, or rows stay blank until the next scroll.
    const pane = document.getElementById("sassPane"), win = window.RowWin && RowWin.of(document.getElementById("sass"));
    const band = win && win.windowed ? win.rendered() : null, top0 = pane ? pane.scrollTop : 0;
    const el = Panes.rowFor("#sass", row);
    if (!el) return;
    markLit(el);
    Panes.scrollIntoBand(pane, [el.getClientRects().length ? el : el.closest(".sbcard") || el]);
    if (band && (row < band[0] || row >= band[1]) && pane && pane.scrollTop === top0) win.refresh();
  }
  function relight(host) {
    if (!ON || LIT_ROW == null || !host || host.id !== "sass" || (LIT && LIT.isConnected)) return;
    const el = host.querySelector(`.row[data-i="${LIT_ROW}"]`);
    if (el) markLit(el);
  }
  if (window.RowWin && RowWin.onPaint) RowWin.onPaint(relight);
  function hl() {
    if (HL) return HL;
    // the latch may fire after a pin was made: it lights nothing then
    const lit = (v) => applyLit(v == null || pinHeld() ? null : +v);
    HL = window.KTooltips && KTooltips.latch ? KTooltips.latch(lit, 60, { tip: false })
      : { set: lit, now: () => applyLit(null) };
    return HL;
  }

  window.SassPipePlay = {
    bind, RATE_SETTING, RATES, RATE_DEF, PLAY_LEAD, PLAY_DIV,
    noteHover, onRowHover, onMouseOver, onRowFocus, onPanelEnter, setClearResizeHover,
    listingRows, idxOfRow, rowOfIdx, setAnchor, anchorRow, stepT,
    playRate, playMs, setRate, activity, playNext, play, stopPlay, togglePlay, tick, paintPlay, stepWord,
    markLit, applyLit, relight, hl,
    resetHover: () => { hoverRow = dwellRow = selectedRow = null; },
    resetRowMap: () => { ROWMAP = { rows: null, map: null }; },
    getPlaying: () => PLAYING,
    getPlayEntry: () => PLAY_ENTRY,
    getSelectedRow: () => selectedRow,
    clearHl: () => { if (HL && HL.now) HL.now(); else applyLit(null); },
  };
})();
