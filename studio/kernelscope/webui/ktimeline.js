"use strict";
// The measured per-warp timeline of a kernelscope/ktime@1 artifact
// (docs/KTIME_PLAN.md D11): which wait blocked each warp, for how long, and on
// which producer. Every band is a difference of two SR_CLOCKLO stamps the
// kernel took itself; nothing here estimates.
//
// A fetch-free widget: the caller loads data and owns any cross-pane wiring.
//   const kt = Ktimeline.create({hostEl, metaEl, detailEl, tooltip, onPick, onHover});
//   kt.setData(ktime, {stale}); kt.render(); kt.selectPoint(pid);
// Ktimeline.setHeld(fn) and Ktimeline.resetHovers(): the page's pin, for every widget at once (below).
// onPick/onHover get {point, warp, pc, i, wait, unfired, targets}. `pc` is
// the cross-pane join: label records take array slots, so `i` (the non-label
// row index) is a different number and only the fallback. An optional
// onGoto({pc, i}) makes the rows a pinned tip or the detail line names
// ("where", "on what") buttons that ask the host to show that row, each
// working while rowsShown(), the host's test of a row {pc, i} (null for
// none), passes it; kt.refreshLinks() asks again after a listing change.
//
// create() is the composition root. One widget is a few parts, each a script that
// loads before this one and owns its own state, made in this order so each takes
// only parts made before it:
//   ktquery.js   KtQuery    reads of the capture on screen (rankings, info records)
//   kttips.js    KtTips     the stylesheet, pinned tips, the hover card
//   ktpanel.js   KtPanel    the words around the canvas: strip, card, warnings, legend
//   ktanswer.js  KtAnswer   the answer for one band, mark or flag, and its copy
//   ktdetail.js  KtDetail   the sticky detail line
//   ktwire.js    KtWire     the zoom and the cross-pane link here; all input last
//   ktselect.js  KtSelect   the pin and the lights
//   ktactivity.js KtActivity the activity graph
//   ktcanvas.js  KtCanvas   the drawing and its virtual pages
// S below is the state the parts share; what only one part uses lives in that part.
// A part reads another through a checked interface (iface): a name it does not
// have throws when the widget is made, where a plain object would hand back undefined.
//
// classVar(cls) is the one place a latency class becomes a colour. The
// --kt-<class> variables are declared in the widget's CSS (kttips.js), for a host
// that loads only the widget, and in style.css :root; tests/test_ktime_ui.py pins them equal.
window.Ktimeline = (function () {
  const M = KtModel;
  const { injectCss, cssEsc, flushVars, hasDom, pinTip, esc, PINNED, OWN_TIP, closePinTip,
    focusIsOurs, followTips, copyText, closePinTips, ownsEscape, CSS } = KtTips;
  const { HINT } = KtPanel;
  const { LBL } = KtCanvas;

  // A comparison widget (opts.claimScreen false) prefixes its tip keys and SVG
  // ids so it never replaces, closes or clips the screen widget's.
  let INSTANCES = 0;
  // The page's pin, one hook for every widget: the Execution pane's timeline, the A | B comparison's B and each one's
  // activity graph. The page calls setHeld(fn) once, and while fn() is true a hover lights nothing and answers in its
  // tip alone (docs/SOURCE_IDE.md "Jump"). resetHovers() empties every live widget's hover layer, as the page does when
  // a pin is set or released. The widget never reads the page's pane hub itself.
  let HELD = null;
  const held = () => !!(HELD && HELD());
  function setHeld(fn) { HELD = typeof fn === "function" ? fn : null; }
  const LIVE = new Set();
  function resetHovers() { LIVE.forEach((f) => { try { f(); } catch (e) { /* that widget's DOM is gone */ } }); }

  function iface(name, obj) {
    return new Proxy(Object.freeze(obj), {
      get(t, k) {
        if (typeof k === "string" && !(k in t)) throw new Error("Ktimeline: " + name + " has no " + k);
        return t[k];
      },
    });
  }

  // View settings this browser keeps: S field -> [localStorage key, read, write].
  // Every storage access is guarded: a page with blocked storage or a stubbed DOM must still render.
  const on = (v) => v !== "0", off = (v) => v === "1", bit = (b) => (b ? "1" : "0");
  const PREFS = {
    FOLD: ["kt.foldGaps", on, bit],
    HOVERHL: ["kt.hoverHighlight", on, bit],
    TLONLY: ["kt.timelineOnly", off, bit],
    CARDOPEN: ["kt.cardOpen", on, bit],
    resultsOpen: ["kt.resultsOpen", on, bit],
    FOLLOW: ["kt.followHover", on, bit],
    STAT: ["kt.stat", (v) => M.statOf(v), String],
    TBASE: ["kt.timebase", (v) => M.timeBaseOf(v), String],
  };
  function lsGet(k) {
    try { return localStorage.getItem(k); } catch (e) { return null; }
  }
  function lsSet(k, v) {
    try { localStorage.setItem(k, v); } catch (e) { /* no storage: fine */ }
  }
  const loadPref = (field) => PREFS[field][1](lsGet(PREFS[field][0]));
  const prefSaved = (field) => lsGet(PREFS[field][0]) != null;
  function savePrefOf(S, field) {
    const [key, , write] = PREFS[field];
    lsSet(key, write(S[field]));
  }

  // Each fold whose open state survives a redraw: [selector, S field].
  const FOLDS = [[".kt-viewoptions", "viewOptionsOpen"], [".kt-activity-options", "GRAPH_OPTIONS"],
                 [".kt-results", "resultsOpen"], [".kt-topwaits", "topWaitsOpen"],
                 [".kt-cardfold", "CARDOPEN"], [".lg-fold", "legendOpen"], [".kt-warns", "warnsOpen"]];

  // A capture this big is analysed in the next task, behind an "analysing" line.
  const BUSY_WARPS = 4096;
  const BUSY_MARKS = 4096 * 32;

  // The warp rows are one Tab stop (a roving tabindex): one stop per warp put a
  // thousand stops in the Tab order. S.ROVE names the row ("l"/"d"/"c" + slot).
  // A redraw takes the focus with it: focusMemo/focusAgain put it back.
  function focusKeeper(S, hostEl) {
    const ROW_STOPS = "[data-lbl], [data-dense-warp], [data-dense-collapse]";
    const roveKey = (el) => el.dataset.lbl != null ? "l" + el.dataset.lbl
      : el.dataset.denseWarp != null ? "d" + el.dataset.denseWarp : "c" + el.dataset.denseCollapse;
    // A row not drawn yet when the focus came back for it: the canvas holds the focus meanwhile.
    let FOCUS_AGAIN = null;
    function fixRove() {
      if (!S.canvasEl) return;
      const all = [...S.canvasEl.querySelectorAll(ROW_STOPS)];
      if (!all.length) return;
      const on = all.find((el) => roveKey(el) === S.ROVE) || all[0];
      // A later partial redraw (a warp expanded by a click) draws the fallback as the stop again.
      S.ROVE = roveKey(on);
      for (const el of all) el.setAttribute("tabindex", el === on ? "0" : "-1");
    }
    // To find the focus again after a redraw: a row by its key, else an id, else the n-th of its tag.
    function focusMemo() {
      const a = typeof document !== "undefined" ? document.activeElement : null;
      if (!a || !hostEl.contains || !hostEl.contains(a) || a === hostEl) return null;
      if (a.matches && a.matches(ROW_STOPS)) return { rove: roveKey(a) };
      if (a.id) return { sel: "#" + cssEsc(a.id) };
      const cls = (a.getAttribute("class") || "").split(/\s+/).filter(Boolean)[0];
      const sel = a.tagName.toLowerCase() + (cls ? "." + cssEsc(cls) : "");
      return { sel, idx: [...hostEl.querySelectorAll(sel)].indexOf(a) };
    }
    function focusAgain(m) {
      if (!m) return;
      let el = null;
      if (m.rove) {
        // The same row, else the same warp in its other form (dense row <-> label).
        const rows = [...S.canvasEl.querySelectorAll(ROW_STOPS)], slot = m.rove.slice(1);
        el = rows.find((e) => roveKey(e) === m.rove) || ["l", "d", "c"]
          .map((k) => rows.find((e) => roveKey(e) === k + slot)).find(Boolean) || null;
        if (el) { S.ROVE = roveKey(el); fixRove(); }
      }
      else { const all = hostEl.querySelectorAll(m.sel); el = all[m.idx || 0] || null; }
      FOCUS_AGAIN = null;
      if (el && el.focus) { el.focus({ preventScroll: true }); return; }
      if (m.rove) FOCUS_AGAIN = m;
      if (S.canvasEl && S.canvasEl.focus) S.canvasEl.focus({ preventScroll: true });
    }
    // A virtual page painted in: the row the focus waited for may be there now.
    function focusPending() {
      if (FOCUS_AGAIN && document.activeElement === S.canvasEl) focusAgain(FOCUS_AGAIN);
    }
    return { ROW_STOPS, roveKey, fixRove, focusMemo, focusAgain, focusPending };
  }

  // Full window and timeline-only. Full window makes the host one fixed layer over the
  // browser window, so tooltips under <body> still draw above it; it never asks the browser
  // for fullscreen (F11 does that). Not remembered. Timeline only keeps the diagram bar and
  // the timeline; the card, chips, legend, warnings and (through onViewMode) the pane's own
  // folds go. Remembered. The two combine: the largest timeline is both.
  function screenModes(S, { hostEl, opts, listen, render, savePref, hostHidden }) {
    let VIEWMODE_SENT = null;
    // What draws over the full window layer: a dialog (the palette, Settings) and the pinned tips.
    const ABOVE = 'dialog[open], [role="dialog"], [aria-modal="true"], .kt-pintip';
    const FOCUSABLE = 'button:not(:disabled), input:not(:disabled), select:not(:disabled), summary, a[href], '
      + '[tabindex]:not([tabindex="-1"])';
    // Esc order: pinned tips (kttips.js), full window, timeline-only, then the warp
    // focus (ktwire.js). Each one that closes something claims the press. A press in a
    // field or a dialog is that field's or dialog's, as it is for the pinned tips (kttips.js
    // ownsEscape), so the order holds; a hidden widget (another tab) has nothing to close.
    if (hasDom())
      listen(window, "keydown", (e) => {
        // Tab in a dialog over the layer is the dialog's; a pinned tip's controls are on the layer's ring
        if (e.key === "Tab" && S.FULL && !hostHidden()
            && (!e.target?.closest?.(ABOVE) || e.target.closest(".kt-pintip"))) return keepTabIn(e);
        if (e.key !== "Escape" || e.defaultPrevented || e.ktTipsClosed || !(S.FULL || S.TLONLY)) return;
        if (e.target?.closest?.(ABOVE) || ownsEscape(e) || hostHidden()) return;
        if (S.FULL) { setFullWindow(false); e.ktFullExit = true; }
        else { setTimelineOnly(false); e.ktTlExit = true; }
        e.preventDefault();
        e.stopPropagation();
      }, true);
    // The keyboard stays in the full window layer and the pinned tips over it, never on the hidden page behind: Tab
    // steps through the layer's controls and then the tips', and wraps at either end.
    function keepTabIn(e) {
      // a control in a closed fold still has boxes in Chrome, so ask whether it shows
      const shows = (el) => (el.checkVisibility ? el.checkVisibility({ visibilityProperty: true })
        : el.getClientRects().length > 0);
      const stops = [hostEl, ...document.querySelectorAll(".kt-pintip")]
        .flatMap((box) => [...box.querySelectorAll(FOCUSABLE)]).filter(shows);
      if (!stops.length) return;
      e.preventDefault();
      const at = stops.indexOf(document.activeElement), step = e.shiftKey ? -1 : 1;
      let i = at < 0 ? (e.shiftKey ? stops.length : -1) : at;
      // a stop that does not take the focus is stepped past, never stuck on
      for (let n = 0; n < stops.length; n++) {
        i = (i + step + stops.length) % stops.length;
        stops[i].focus();
        if (document.activeElement === stops[i]) return;
      }
    }
    // Once per change, so the pane toggles one class and nothing repaints.
    function sendViewMode() {
      // With no capture there is nothing to be "only": the pane's form and folds must show.
      const eff = S.TLONLY && !!S.DATA;
      if (eff === VIEWMODE_SENT) return;
      VIEWMODE_SENT = eff;
      if (opts.onViewMode) opts.onViewMode({ timelineOnly: eff });
    }
    // A redraw replaces the bar and the canvas: a keyboard user's focus goes back to the
    // same button, or to the new canvas.
    function redrawKeepingFocus(btnSel) {
      const act = typeof document !== "undefined" ? document.activeElement : null;
      const had = S.canvasEl && S.canvasEl.contains && S.canvasEl.contains(act);
      const onButton = had && !!act.closest && !!act.closest(btnSel);
      if (S.DATA) render();
      const to = !had ? null : onButton ? hostEl.querySelector(btnSel) : S.canvasEl;
      if (to && to.focus) to.focus({ preventScroll: true });
    }
    // Leaving gives the keyboard back to the full window button. (The draw scrolls the bar into view: draw().)
    function setFullWindow(v) {
      const next = !!v && hasDom();
      if (next === S.FULL) return;
      S.FULL = next;
      hostEl.classList.toggle("kt-full", S.FULL);
      const inside = hostEl.contains(document.activeElement);
      redrawKeepingFocus(".kt-full-btn");
      if (!S.FULL && inside) hostEl.querySelector(".kt-full-btn")?.focus();
    }
    function setTimelineOnly(v) {
      const next = !!v;
      if (next === S.TLONLY) return;
      S.TLONLY = next;
      savePref("TLONLY");
      redrawKeepingFocus(".kt-tlonly-btn");
    }
    return { sendViewMode, setFullWindow, setTimelineOnly };
  }

  // The empty pane: a failed run says so (the reader paid for a GPU slot), a load says
  // what it loads, and stored runs beside it are offered, not "no capture yet".
  function emptyHtml(S, offer) {
    const { STORED, LOADING, STOREDOPEN, STOREDWHAT, STOREDBUSY, startedAt, CAN_CAPTURE = true } = offer;
    return `<div class="kt"><div class="kt-empty">`
      + (S.ERR
        ? `<b class="kt-fail">the Warp timeline capture failed</b> — ${esc(S.ERR)}`
          + `<div>Nothing was measured, so there is nothing to draw. `
          + (CAN_CAPTURE ? `Fix the cause and capture the Warp timeline again.` : `Open another stored capture.`) + `</div>`
        // the tab's progress line beside Stored runs carries this load's spinner and clock
        : LOADING ? esc(LOADING.replace(/…$/, "")) +
          /* not a wait: the tab's progress line carries this load's clock. */ "…"
        : STORED && STOREDOPEN ? `<div class="kt-emptyhead"><b>${M.plural(STORED, "stored capture")}</b>`
          + ` — none on screen yet.</div><div class="kt-emptyact"><button type="button" `
          + `class="kt-zoombtn kt-openstored" data-wait-label="Opening"${STOREDBUSY ? " disabled" : ""}>`
          + `${STOREDBUSY ? KElapsed.wait("Opening…", startedAt) : "Open the stored capture"}</button>`
          + (STOREDWHAT ? ` <span class="kt-emptywhat">${esc(STOREDWHAT)}</span>` : "")
          + `</div><div class="kt-emptynote">Or pick one in <b>Stored runs</b>`
          + (CAN_CAPTURE ? `, or measure this build with <b>Capture Warp timeline</b> (it runs on a GPU).` : `.`) + `</div>`
        : STORED ? `No capture shown — choose one of ${STORED} stored in <b>Stored runs</b>` +
          (CAN_CAPTURE ? `, or press <b>Capture Warp timeline</b> (it runs on a GPU).` : `.`)
        : `No capture yet.`)
      + `</div></div>`;
  }

  function create(opts) {
    opts = opts || {};
    const SIDE = opts.claimScreen === false ? "kt" + (++INSTANCES) : "";
    const TIPP = opts.ownerKey ? opts.ownerKey + "|" : SIDE ? SIDE + "|" : "";
    const IDP = SIDE ? SIDE + "_" : "";
    const hostEl = opts.hostEl;
    if (!hostEl) throw new Error("Ktimeline.create: missing hostEl");
    injectCss();
    let disposed = false, widthObserver = null, widthFrame = null;
    const cleanup = [];
    const listen = (target, name, fn, options) => {
      const guarded = e => { if (!disposed && hostEl.isConnected !== false) fn(e); };
      target.addEventListener(name, guarded, options);
      cleanup.push(() => target.removeEventListener(name, guarded, options));
    };
    const settings = typeof window !== "undefined" ? window.KSettings : null;

    // The state the parts share. What one part alone needs lives in that part.
    const S = {
      // The capture on screen (setData), and what is derived from it once per capture.
      DATA: null, STALE: null, ERR: null, DOMS: null, TAIL: null, CTA_COLORS: new Map(),
      // The drawn model, its canvas, and the layout of this draw (render): FRAME is the one cycle -> px map
      // every axis draws with (ktcanvas.js frame).
      MODEL: null, FRAME: null, canvasEl: null, LABELWIDTH: LBL, DRAW_WIDTH: 720, HANGW: 0,
      // The host variables a drawing writes after its last read (KtTips.holdVar), or null.
      VARQ: null,
      // The per-warp wait bar between the axis and the unfired tray.
      WBAR: 66,
      // The drawing's hit geometry per warp and its virtual pages (ktcanvas.js).
      HITS: new Map(), VIRTUAL: [],
      // The loop boxes' one label form in this draw (ktcanvas.js loopTier).
      LOOPTIER: 0,
      // View settings: each redraws the capture in hand, never a new run. A
      // warp_in_cta capture overrides ROWS for itself only; the next gets USER_ROWS back.
      SM: "all", ORDER: "slot", DESCENDING: false, FULLID: false, GROUP: "all",
      ROWS: M.ROWS_DEFAULT, USER_ROWS: M.ROWS_DEFAULT,
      DENSE: settings ? settings.get("ktime.ultraDense") : false,
      FOLD: loadPref("FOLD"), HOVERHL: loadPref("HOVERHL"), FOLLOW: loadPref("FOLLOW"),
      STAT: loadPref("STAT"), TBASE: loadPref("TBASE"), TLONLY: loadPref("TLONLY"), FULL: false,
      // The host shows the capture line (metaEl) above the widget: the card need not repeat it.
      METAOUT: !!opts.metaEl,
      // The capture's own view: the zoom ({f0, f1} in [0,1] or null), the zoom-window
      // rows, the iteration shown; setData resets them (rule 5: a capture starts on its default).
      ZOOM: null, TAILROWS: false, ITER: "last",
      // Legend toggles (view only): hidden classes and shapes, kept across stored runs of a
      // session, never past a reload, and always said on the legend's summary.
      HIDE: new Set(),
      // Expanded warps of the ultra-dense view.
      EXPANDED: new Set(),
      // The selection (ktselect.js): the pin {pid, warp, it[, mark]}, the focused warp
      // (its own waits in the SASS gutter), the mark a flag hover lights.
      PIN: null, FOCUS: null, MARKLIT: null,
      // The roving tab stop (focusKeeper).
      ROVE: null,
      // Which folds were open, kept across redraws (FOLDS).
      CARDOPEN: loadPref("CARDOPEN"), resultsOpen: loadPref("resultsOpen"), legendOpen: false,
      viewOptionsOpen: false, topWaitsOpen: false, warnsOpen: false, warnGroupsOpen: new Set(),
      // The warning groups closed in this capture, which WARNSOF is: a group that blocks precision is open until
      // it is closed, and opens again in the next capture (ktpanel.js warningsHtml).
      warnGroupsClosed: new Set(), WARNSOF: null,
      GRAPH_OPTIONS: false,
    };
    if (settings) cleanup.push(settings.on("ktime.ultraDense", v => { S.DENSE=v; render(); }));
    // The tooltips switch moves the hover's answer between the card and the line: the line starts over
    // (after helptips.js has set KTooltips.enabled, in its own listener).
    if (settings) cleanup.push(settings.on("ui.tooltips", () => setTimeout(() => { detail.reset(); render(); }, 0)));
    // A capture with no time base draws `warp` whatever is remembered.
    let USER_TBASE = S.TBASE;
    let USER_TBASE_SAVED = prefSaved("TBASE");
    const savePref = (field) => savePrefOf(S, field);

    // The empty pane's offer: stored runs listed beside an empty timeline. STOREDOPEN
    // makes the button open the run the pane picked; STOREDWHAT names it.
    let OFFER = { STORED: 0, LOADING: null, STOREDOPEN: null, STOREDWHAT: "", STOREDBUSY: false, CAN_CAPTURE: true };
    // setData deferred the default view to the analysis.
    let ITER_PENDING = false;
    let ANALYSING = 0, analyseSeq = 0;
    // The focus a deferred analysis took away, for its first render to put back.
    let PENDING_MEMO = null;
    let VIEWKEY = null;
    // The width the last render drew at, shared by the resize observer, the tab
    // switch and render(), so a capture draws once per width.
    let RENDER_W = -1;
    const sizeChanged = () => hostEl.clientWidth !== RENDER_W;
    // A drawing asked for while the host is hidden waits for the reveal, and the old one goes at once. A capture
    // that landed on a hidden tab was drawn twice (hidden at the fallback width, then at the real width as the
    // tab opened), and the hidden drawing's layout came due at the reveal too: 0.6 s of gemm_live's 2.1 s frame.
    let OWED = false;
    // Inside a call that needs the drawn model (drawn): a render() there draws now, or the model it reads goes.
    let INMODEL = 0;

    // The root's own actions, for the parts that call back into it.
    const core = iface("core", { render, savePref, toggleFocus, setTimeBase, exportPerfetto, setDense,
                                 setFollow, setIter, setStat, showTail });
    const Q = iface("query", KtQuery.create(S));
    const tip = iface("tip", KtTips.hoverTip(opts.tooltip));
    const panel = iface("panel", KtPanel.create(S, { Q }));
    const answer = iface("answer", KtAnswer.create(S, { Q, toggleFocus, rowsShown: opts.rowsShown, onGoto: opts.onGoto }));
    const detail = iface("detail", KtDetail.create(S, { hostEl, opts, Q, answer }));
    const zoom = iface("zoom", KtWire.zoom(S, render));
    const link = iface("link", KtWire.link(S, { opts, Q }));
    const rove = iface("rove", focusKeeper(S, hostEl));
    const select = iface("select", KtSelect.create(S, { hostEl, opts, TIPP, Q, answer, detail, link,
                                                        revealPinned: () => canvas.paintVirtualPinned(), drawn,
                                                        rowFrame: (slot) => canvas.rowFrame(slot) }));
    const activity = iface("activity", KtActivity.create(S, { settings, cleanup, render, Q, tip, zoom, link,
                                                              select, setTimeBase, held }));
    const canvas = iface("canvas", KtCanvas.create(S, { hostEl, IDP, Q, panel, zoom, select, rove, render,
                                                        modelWith, activity,
                                                        // the host starts captures, and this serve can (offerOf)
                                                        canCapture: () => !!opts.onCapture && OFFER.CAN_CAPTURE }));
    const screen = iface("screen", screenModes(S, { hostEl, opts, listen, render, savePref, hostHidden }));
    const wire = iface("wire", KtWire.create(S, { hostEl, opts, TIPP, listen, Q, tip, panel, answer, detail,
                                                 zoom, link, select, rove, canvas, screen, core, held,
                                                 activity }));
    const resetHover = () => { if (!disposed) { wire.resetHover(); activity.resetHover(); } };
    LIVE.add(resetHover);

    if (typeof ResizeObserver === "function" && hostEl) {
      try {
        widthObserver = new ResizeObserver(() => {
          // A full window whose tab or pane went away ends with it, so no later Esc goes to a layer nobody sees.
          if (S.FULL && hostHidden()) return screen.setFullWindow(false);
          if (!S.DATA || !hostEl.clientWidth || !sizeChanged()) return;
          if (widthFrame != null) return;
          widthFrame = requestAnimationFrame(() => {
            widthFrame = null;
            if (S.DATA && sizeChanged()) render();
          });
        });
        widthObserver.observe(hostEl);
      } catch (e) { /* a host that cannot be observed renders once */ }
    }

    // Pin the mark or bracket named d.name (else the first at d.pc) as a click
    // would, undoing a legend toggle or zoom that hides it; otherwise say why.
    function focusMark(d, refuse) {
      if (!S.DATA) return false;
      const recs = M.summaryMarks(S.DATA);
      const pc = d && d.pc != null ? (typeof d.pc === "number" ? d.pc : parseInt(String(d.pc), 16)) : null;
      const rec = d && d.name != null ? recs.find((r) => r.name === String(d.name))
        : recs.find((r) => parseInt(String(r.kind === M.BRACKET_KIND ? r.first_pc : r.pc), 16) === pc);
      const at = pc != null && Number.isFinite(pc) ? "0x" + pc.toString(16) : null;
      const name = d && d.name != null ? String(d.name) : rec ? rec.name : at || "?";
      const box = S.canvasEl && S.canvasEl.getBoundingClientRect ? S.canvasEl.getBoundingClientRect() : null;
      const note = (text) => {
        pinTip({ key: TIPP + "mf:" + name, title: M.markLabel(name, rec ? rec.kind : null),
                 html: `<div class="kt-sec"><span class="kt-secbody">${esc(text)}</span></div>`,
                 text, x: box ? box.left + 40 : null, y: box ? box.top + 4 : null });
        return false;
      };
      if (refuse) return note(String(refuse));
      if (!rec) return note("The capture on screen has no mark or bracket "
        + (d && d.name != null || !at ? "named “" + name + "”" : "at " + at)
        + ": capture again to time it.");
      if (!rec.timed) return note(M.markLabel(name, rec.kind) + " is not timed in the capture on screen: "
        + (rec.why || "no reason given") + ".");
      const shape = rec.kind === M.BRACKET_KIND ? "bracket" : "mark";
      if (S.HIDE.has(shape)) { S.HIDE.delete(shape); render(); }
      const pinned = () => (rec.kind === M.BRACKET_KIND
        ? S.PIN && !S.PIN.mark && S.PIN.pid === rec.point : S.PIN && S.PIN.mark === name);
      if (!pinned()) {
        if (rec.kind === M.BRACKET_KIND) select.selectPoint(rec.point); else select.selectMark(name);
      }
      if (!pinned()) return note(M.markLabel(name, rec.kind) + " is on none of the warps drawn: "
        + "widen the SM filter or show more warps.");
      let el = S.canvasEl && S.canvasEl.querySelector(".kt-pinned");
      if (!el && S.ZOOM) { zoom.resetZoom(); el = S.canvasEl && S.canvasEl.querySelector(".kt-pinned"); }
      // Past VIRTUAL_MIN rows only the pages near the view exist: paint the page that holds it.
      if (!el && S.canvasEl && S.VIRTUAL.length) {
        el = canvas.paintVirtualPinned();
        if (!el) return note(M.markLabel(name, rec.kind) + " is on none of the warps drawn: "
          + "widen the SM filter or show more warps.");
      }
      if (el && el.scrollIntoView) el.scrollIntoView({ block: "center", inline: "nearest" });
      return true;
    }
    const SELF = { data: () => S.DATA, focusMark: drawn(focusMark),
                   connected: () => !hostEl || hostEl.isConnected !== false,
                   onScreen: () => (typeof opts.screen === "function" ? !!opts.screen() : true) };

    function setData(ktime, o) {
      if (disposed) return;
      detail.reset();
      S.DATA = (ktime && typeof ktime === "object") ? ktime : null;
      // A comparison side (claimScreen false) draws another build's PCs and never claims the screen.
      if (S.DATA && opts.claimScreen !== false) SCREEN = SELF;
      Q.adopt();
      S.STALE = (o && o.stale) ? String(o.stale) : null;
      // A failed run says so, never "no measured timing yet": the reader paid for a GPU slot.
      S.ERR = (o && o.error) ? String(o.error) : null;
      OFFER = offerOf(o);
      // A big capture takes seconds to analyse: the host says "analysing N warps…"
      // and the work runs in the next task instead of freezing the tab.
      const nWarps = S.DATA ? M.warpsOf(S.DATA).length : 0;
      // One mark per point per warp: 64 warps of a 2101-point capture cost as much as 33k warps of four.
      const nPoints = S.DATA ? M.pointsOf(S.DATA).length : 0;
      const defer = (nWarps >= BUSY_WARPS || nWarps * nPoints + logFirings(S.DATA) >= BUSY_MARKS)
        && typeof requestAnimationFrame === "function";
      ANALYSING = 0;
      if (defer) { S.DOMS = null; S.TAIL = null; S.CTA_COLORS = new Map(); }
      else analyse();
      activity.reset();
      S.EXPANDED.clear();
      // A warp_in_cta capture shows every row on one axis; others get the reader's rows and base back.
      if (S.DATA?.selection?.warps?.warp_in_cta != null) { S.ROWS = Infinity; S.TBASE = "absolute"; }
      else {
        S.ROWS = S.USER_ROWS;
        S.TBASE = Q.lifetimeOnly() && !USER_TBASE_SAVED && M.hasTimeBase(S.DATA) ? "absolute" : USER_TBASE;
      }
      // The old capture's pin goes as a release does, so the host puts out the lights it made in other panes.
      if (S.PIN && opts.onPick) opts.onPick(null);
      select.reset();
      // A comparison widget closes its own tips; the screen widget closes all but a comparison's.
      closeOwnTips();
      S.ZOOM = null;
      S.TAILROWS = false;
      // The default view walks every ring and log: a deferred capture picks it after the busy line.
      S.ITER = S.DATA && !defer ? M.iterDefault(S.DATA) : "last";
      ITER_PENDING = !!(S.DATA && defer);
      S.FOCUS = null;
      VIEWKEY = null;
      // A follow still queued for the old capture must not fire on the new one.
      link.queueFollow(null);
      const hi = KtWire.hoverIntent();
      if (hi) { hi.drop("kthover"); hi.drop("ktmark"); }
      tip.drop();                      // the old capture's card, and its "?", which would open it
      if (!defer) { render(); return; }
      analyseLater(nWarps, nPoints, o?.startedAt);
    }
    function offerOf(o) {
      const STORED = o && Number.isInteger(o.stored) && o.stored > 0 ? o.stored : 0;
      const STOREDOPEN = STORED && o && typeof o.storedOpen === "function" ? o.storedOpen : null;
      return { startedAt: o?.startedAt ?? performance.now(), CAN_CAPTURE: o?.canCapture !== false, STORED, LOADING: o && o.loading ? String(o.loading) : null, STOREDOPEN,
               STOREDWHAT: STOREDOPEN && o.storedWhat ? String(o.storedWhat) : "",
               // A repaint mid-load keeps "opening"; the load's end clears it.
               STOREDBUSY: !!(STOREDOPEN && o.storedBusy) };
    }
    // A logged point adds one mark per kept log firing.
    function logFirings(K) {
      if (!K || !M.pointsOf(K).some(M.logOf)) return 0;
      return M.warpsOf(K).reduce((n, w) => n + (Array.isArray(w.log?.samples) ? w.log.samples.length : 0),
                                 0);
    }
    function analyse() {
      S.DOMS = S.DATA ? M.domains(S.DATA) : null;
      S.TAIL = S.DATA ? M.tailProfile(S.DATA, S.DOMS) : null;
      S.CTA_COLORS = S.DATA ? M.ctaColors(S.DATA, S.DOMS) : new Map();
    }
    // The busy line now, the analysis and the first draw a task later, unless a newer capture came.
    function analyseLater(nWarps, nPoints, startedAt = performance.now()) {
      const tok = ANALYSING = ++analyseSeq;
      // The focus is in the DOM the busy line replaces: note it, put it back once drawn.
      const memo = rove.focusMemo();
      S.MODEL = null; S.canvasEl = null;
      canvas.stopVirtualRows();
      OWED = false;                    // the busy line is the drawing now
      keepFolds();
      hostEl.innerHTML = `<div class="kt"><div class="kt-empty kt-busy" role="status">`
        + KElapsed.wait(`analysing ${nWarps.toLocaleString()} warps` +
          (nPoints > 64 ? ` &times; ${nPoints.toLocaleString()} points` : "") + "…", startedAt) + "</div></div>";
      requestAnimationFrame(() => setTimeout(() => {
        if (ANALYSING !== tok) return;   // a newer capture took the widget
        ANALYSING = 0;
        analyse();
        if (ITER_PENDING) { S.ITER = M.iterDefault(S.DATA); ITER_PENDING = false; }
        // render puts the focus back (unless the reader moved it meanwhile) before the line checks its reader.
        PENDING_MEMO = memo;
        render();
      }, 0));
    }
    function closeOwnTips() {
      [...PINNED.keys()].filter((k) => TIPP ? k.startsWith(TIPP) : !OWN_TIP.test(k))
        .forEach(closePinTip);
    }

    function setIter(v) {
      ITER_PENDING = false;
      const ok = M.iterOptions(S.DATA).some((o) => o.value === String(v));
      S.ITER = ok ? String(v) : (S.DATA ? M.iterDefault(S.DATA) : "last");
      // A pin names one firing; when the view hides it the pin goes, so no gap is
      // measured against a mark the reader cannot see.
      if (S.PIN && S.PIN.it != null && S.DOMS) {
        const row = S.DOMS.groups.flatMap((g) => g.rows).find((r) => r.slot === S.PIN.warp);
        const mk = row && row.marks.find((m) => m.pid === S.PIN.pid && (m.it || "") === S.PIN.it);
        if (mk && !M.iterShows(mk, S.ITER)) {
          S.PIN = null;
          detail.setDetail(HINT);
          if (opts.onPick) opts.onPick(null);
        }
      }
      render();
    }

    // Hidden the way panes and tabs hide, as Panes.paintWhenShown reads it: the [hidden] attribute or an inline
    // display:none on the host or an ancestor. The walk forces no layout.
    function hostHidden() {
      for (let e = hostEl; e && e.nodeType === 1; e = e.parentElement)
        if (e.hidden || (e.style && e.style.display === "none")) return true;
      return false;
    }
    function render() {
      if (disposed) return;
      if (ANALYSING) return;
      if (S.DATA && !INMODEL && hostHidden()) { owe(); return; }
      draw();
    }
    // The drawing goes now: a reveal draws the capture afresh, so nothing reads an earlier capture's bands, cards
    // or text. The SASS gutter needs no drawing, so a statistic or focus change still reaches it.
    function owe() {
      if (!OWED) {
        OWED = true;
        keepFolds();
        canvas.stopVirtualRows();
        tip.drop();
        if (typeof window !== "undefined" && window.KHoverIntent)
          ["kthover", "ktfollow", "ktmark"].forEach((s) => window.KHoverIntent.drop(s));
        S.MODEL = null; S.canvasEl = null;
        hostEl.innerHTML = "";
        setMeta("");
        if (opts.detailEl) opts.detailEl.innerHTML = "";
        RENDER_W = -1;
        drawWhenShown();
      }
      viewChanged();
    }
    // The reveal draws: a pane or tab that shows the host changes an attribute (Panes.paintWhenShown sees it before
    // the frame paints, whatever the size). Without Panes, the next frame looks once, and a later reveal changes the
    // host's width from 0, which the resize observer hears.
    function drawWhenShown() {
      const P = typeof window !== "undefined" ? (window.Panes || window.PanesBase) : null;
      if (P && typeof P.paintWhenShown === "function") { P.paintWhenShown(S, hostEl, drawOwed); return; }
      if (typeof requestAnimationFrame === "function")
        requestAnimationFrame(() => { if (OWED && !hostHidden()) drawOwed(); });
    }
    // The owed drawing, now, hidden or not: a pin or a read of the drawn model needs one (a SASS wait cell's
    // click pins its point while the Warp timeline tab is hidden).
    function drawOwed() {
      if (OWED && !disposed && !ANALYSING) draw();
    }
    function drawn(fn) {
      return (...a) => {
        drawOwed();
        INMODEL++;
        try { return fn(...a); } finally { INMODEL--; }
      };
    }
    function draw() {
      OWED = false;
      const pending = PENDING_MEMO;
      PENDING_MEMO = null;
      const memo = rove.focusMemo() || (pending && focusIsOurs(document.activeElement, hostEl) ? pending : null);
      renderNow();
      showBarFirst();
      if (PINNED.size) followTips();      // a zoom or a pan moved the bands (TIMING-17)
      if (memo && S.canvasEl && !hostEl.contains(document.activeElement)) rove.focusAgain(memo);
      wire.afterRender();
    }
    // In full window the timeline is what shows first: on entry, and for each capture drawn in it (another kernel or
    // stored run), the diagram bar goes to the layer's top and the card above it is a scroll away. A run measured on a
    // changed kernel or an unverified build keeps its schedule banner at the top instead, the bar below it.
    let FULL_SHOWN = null;
    function showBarFirst() {
      if (!S.FULL) { FULL_SHOWN = null; return; }
      const bar = hostEl.querySelector(".kt-canvasbar");
      if (!bar || FULL_SHOWN === S.DATA) return;
      FULL_SHOWN = S.DATA;
      const top = hostEl.querySelector(".kt-sched") || bar;
      // the bar is sticky, so it reports the layer's top once scrolled past: measure its own place from the top
      hostEl.scrollTop = 0;
      hostEl.scrollTop = top.getBoundingClientRect().top - hostEl.getBoundingClientRect().top - 4;
    }
    function renderNow() {
      keepFolds();
      const barScroll = hostEl.querySelector(".kt-canvasbar")?.scrollLeft || 0;
      canvas.stopVirtualRows();
      if (!S.DATA) { renderEmpty(); return; }
      layout();
      setMeta(panel.metaText());
      // View controls live above the timeline; clear a legacy external host.
      const chrome = S.TLONLY ? panel.stateChipsHtml() : panel.stripHtml();
      if (opts.controlsEl) opts.controlsEl.innerHTML = "";
      // A redraw replaces the bands a card or queued light was keyed to.
      tip.drop();
      if (typeof window !== "undefined" && window.KHoverIntent)
        ["kthover", "ktfollow", "ktmark"].forEach((s) => window.KHoverIntent.drop(s));
      const cls = (S.TLONLY ? " kt-tlonly" : "") + (Q.lifetimeOnly() ? " kt-lifetime" : "");
      // The activity graph sits above the bar, so the bar sticks at the scroller's top once the graph scrolls away.
      hostEl.innerHTML = `<div class="kt${cls}">`
        + `${chrome}<div class="kt-canvas" data-kt="canvas">${activity.html()}${canvas.canvasBarHtml()}`
        + `${canvas.canvasHtml()}</div>`
        + (opts.detailEl ? "" : `<div class="kt-detail" data-kt="detail"></div>`) + `</div>`;
      screen.sendViewMode();
      S.canvasEl = hostEl.querySelector('[data-kt="canvas"]');
      // The detail line and the scroll margins measure the new drawing, then write the host's variables once.
      S.VARQ = new Map();
      try {
        detail.redraw();
        const bar = S.canvasEl && S.canvasEl.querySelector(".kt-canvasbar");
        if (bar) bar.scrollLeft = barScroll;
        canvas.holdScrollMargins(bar);
      } finally { flushVars(S); }
      wire.wireViewControls(S.canvasEl);
      wire.wire();
      activity.wire();
      canvas.observeVirtualRows();
      rove.fixRove();
      const resultsFold = hostEl.querySelector(".kt-results");
      if (resultsFold) resultsFold.ontoggle = () => {
        S.resultsOpen = resultsFold.open;
        savePref("resultsOpen");
      };
      select.repaint();
      viewChanged();
    }
    // The folds keep their state across redraws: snapping shut on every zoom was unreadable.
    function keepFolds() {
      for (const [sel, field] of FOLDS) {
        const el = hostEl.querySelector(sel);
        if (el) S[field] = !!el.open;
      }
      // the folds on screen are the last drawn capture's, which a new one replaces
      const sameCapture = S.WARNSOF === S.DATA;
      hostEl.querySelectorAll(".kt-warns .kt-wgroup").forEach((g) => {
        S.warnGroupsOpen[g.open ? "add" : "delete"](g.dataset.code);
        if (sameCapture) S.warnGroupsClosed[g.open ? "delete" : "add"](g.dataset.code);
      });
      if (!sameCapture) S.warnGroupsClosed.clear();
      S.WARNSOF = S.DATA;
    }
    // The draw's width, the model under the view settings, the label column and the one cycle -> px map.
    function layout() {
      const pad = typeof getComputedStyle === "function" ? getComputedStyle(hostEl) : null;
      const life = Q.lifetimeOnly();
      RENDER_W = hostEl.clientWidth;
      S.DRAW_WIDTH = Math.max(1, Math.floor((hostEl.clientWidth || 720) - (parseFloat(pad?.paddingLeft) || 0)
                                            - (parseFloat(pad?.paddingRight) || 0)));
      S.WBAR = life ? 0 : 66;
      S.MODEL = modelWith({});
      S.LABELWIDTH = !S.FULLID ? LBL : S.MODEL.groups.reduce((w, g) => g.rows.reduce(
        (n, r) => Math.max(n, canvas.fullWarpLabel(r).length * 6.1 + 10), w), 290);
      S.HANGW = canvas.hangLabelWidth();
      S.FRAME = canvas.frame();
    }
    // The drawn model under the view settings, with `over` replacing some of them (the loop-box line asks
    // which one control hides every boxed warp).
    function modelWith(over) {
      const life = Q.lifetimeOnly();
      return M.buildModel(S.DATA, Object.assign({ sm: S.SM, order: life && S.ORDER === "wait" ? "slot" : S.ORDER,
                                                  descending: S.DESCENDING, rows: S.ROWS, fold: S.FOLD, domains: S.DOMS,
                                                  group: S.GROUP, iter: S.ITER, base: S.TBASE,
                                                  window: S.TAILROWS ? S.ZOOM : null }, over));
    }
    function renderEmpty() {
      tip.drop();                      // its canvas is gone: no mouseleave will close it, nor its "?"
      hostEl.innerHTML = emptyHtml(S, OFFER);
      const open = hostEl.querySelector(".kt-openstored");
      if (open) open.onclick = () => {
        if (open.disabled) return;
        open.disabled = true; KElapsed.show(open, "Opening…", true, performance.now());
        const go = OFFER.STOREDOPEN;
        if (go) go();
      };
      // the body says a failure (emptyHtml), so the capture line stays empty rather than say it again
      setMeta("");
      // Controls of a capture that is gone are dead: clear them.
      if (opts.controlsEl) opts.controlsEl.innerHTML = "";
      if (opts.detailEl) opts.detailEl.innerHTML = "";
      S.MODEL = null;
      screen.sendViewMode();
    }

    // What the SASS gutter needs: statistic, focused warp and (under a focus) the iteration view.
    function view() {
      return { stat: S.STAT, warp: S.FOCUS, iter: S.FOCUS == null ? null : S.ITER,
               warps: S.MODEL ? S.MODEL.warps : 0 };
    }
    // Only on a real change: a zoom re-renders per frame and the host re-keys every
    // SASS row per call. The first render after setData is silent.
    function viewChanged() {
      const v = view(), k = v.stat + "|" + (v.warp ?? "") + "|" + (v.iter || "");
      if (VIEWKEY != null && k !== VIEWKEY && opts.onView) opts.onView(v);
      VIEWKEY = k;
    }

    function showTail() {
      if (!S.TAIL) return;
      S.TBASE = "absolute"; S.FOLD = false; S.ORDER = "finish"; S.DESCENDING = true;
      S.SM = "all"; S.GROUP = "all"; S.ROWS = Infinity; S.TAILROWS = true;
      // The timeline runs through the instrumentation store block; target the user-kernel exits before it.
      const { span } = M.buildModel(S.DATA, {domains: S.DOMS, base: "absolute", rows: Infinity, fold: false});
      zoom.setZoom(0.9 * S.TAIL.end / span, S.TAIL.end / span);
    }

    // A plain <a download> over a Blob URL: the widget stays fetch-free.
    function exportPerfetto() {
      if (!S.DATA || typeof document === "undefined") return;
      detail.dropMsg();
      let url = null;
      try {
        const trace = M.perfettoTrace(S.DATA, { base: timeBase() });
        url = URL.createObjectURL(new Blob([JSON.stringify(trace)], { type: "application/json" }));
        const a = document.createElement("a");
        a.href = url;
        const name = String(S.DATA.kernel || "kernel").replace(/[^A-Za-z0-9_.-]+/g, "_");
        a.download = `ktime-${name}.perfetto.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
      } catch (e) {
        detail.setDetail(`<span class="kt-fail">could not write the trace</span> — `
          + esc(String((e && e.message) || e)), true);
      } finally {
        // Revoked later: the click has to reach the download.
        if (url && typeof setTimeout === "function")
          setTimeout(() => { try { URL.revokeObjectURL(url); } catch (e) { /* gone */ } }, 4000);
      }
    }

    // The host's one-line capture summary, written on a draw, a focused warp, a deferred draw and a clear. A host
    // may clip the line (ktime_demo.html does), so its title carries the same words, in helptips.js's "cut" tier:
    // the card opens only while the line is cut, never over a line the person can already read.
    function setMeta(text) {
      if (!opts.metaEl) return;
      opts.metaEl.textContent = text;
      opts.metaEl.title = text;
      opts.metaEl.dataset.tip = "cut";
    }

    // The SASS gutter shows the focused warp's own waits; focusing it again releases it.
    function toggleFocus(slot) {
      const next = (slot == null || S.FOCUS === slot) ? null : slot;
      if (next === S.FOCUS) return;
      S.FOCUS = next;
      // A keyboard reader's focused label must come back focused, or Esc and Enter go nowhere.
      const act = typeof document !== "undefined" ? document.activeElement?.closest?.("[data-lbl]") : null;
      render();
      if (act && S.canvasEl) S.canvasEl.querySelector(`[data-lbl="${act.dataset.lbl}"]`)?.focus?.();
      for (const el of KtTips.PINNED.values()) if (el._ktOwner === S) KtTips.labelFocus(el, S.FOCUS);
    }
    function setStat(v) {
      const s = M.statOf(v);
      if (s === S.STAT) return;
      S.STAT = s;
      savePref("STAT");
      render();
    }
    // `persist: false` is an implicit switch (an activity-graph zoom); the saved choice stays.
    function setTimeBase(v, {persist = true} = {}) {
      const b = M.timeBaseOf(v);
      if (b === S.TBASE) return;
      S.TBASE = b;
      if (persist) { USER_TBASE = S.TBASE; USER_TBASE_SAVED = true; savePref("TBASE"); }
      render();
    }
    // The chosen base when the capture has one, else `warp`.
    function timeBase() {
      return S.DATA && M.hasTimeBase(S.DATA) ? S.TBASE : "warp";
    }
    function setFollow(on) {
      S.FOLLOW = !!on;
      savePref("FOLLOW");
      // Turning it off gives the listing back if a follow moved it.
      if (!S.FOLLOW) link.queueFollow(null);
    }
    function setDense(value) {
      if (settings) settings.set("ktime.ultraDense",!!value);
      else { S.DENSE=!!value; render(); }
    }

    return {
      // The calls that pin, step or read the drawn model draw an owed capture first (drawn).
      setData, render, selectPoint: drawn(select.selectPoint),
      activate() { if (!disposed && S.DATA && opts.claimScreen !== false) SCREEN = SELF; },
      dispose() {
        if (disposed) return;
        disposed = true; ANALYSING = 0; link.dispose(); LIVE.delete(resetHover);
        cleanup.forEach(fn => { if (typeof fn === "function") fn(); });
        widthObserver?.disconnect(); canvas.dispose(); detail.dispose();
        if (widthFrame != null) cancelAnimationFrame(widthFrame);
        closeOwnTips();
        tip.dispose();
        if (SCREEN === SELF) SCREEN = null;
        S.DATA = null; S.MODEL = null; Q.adopt(null); activity.reset();
      },
      // Asked by the output pane before re-rendering on a tab switch.
      needsRender: () => !!S.DATA && (OWED || sizeChanged()),
      state: drawn(() => ({ DATA: S.DATA, SM: S.SM, ORDER: S.ORDER, DESCENDING: S.DESCENDING, FULLID: S.FULLID,
                      ROWS: S.ROWS, FOLD: S.FOLD, HOVER: S.HOVERHL, ZOOM: S.ZOOM, GRAPH: activity.graph(),
                      DENSE: S.DENSE, expanded: [...S.EXPANDED], activitySeries: activity.series(),
                      ITER: S.ITER, PIN: S.PIN, STALE: S.STALE, ERR: S.ERR, model: S.MODEL,
                      FOLLOW: S.FOLLOW, STAT: S.STAT, FOCUS: S.FOCUS,
                      LIT: select.hovered() ? [...select.hovered()] : null, TBASE: S.TBASE,
                      base: timeBase() })),
      toggleFocus, setStat, setFollow, view,
      setTimeBase, timeBase,
      focus: () => S.FOCUS,
      lightPoints: select.lightPoints, lightSelectedPoints: select.lightSelectedPoints, lit: select.lit,
      // The host's listing changed: each open answer's row links work exactly where the host now shows their rows.
      refreshLinks: () => {
        for (const el of KtTips.PINNED.values()) if (el._ktOwner === S) answer.wireActs(el);
        detail.relink();
      },
      setZoom: zoom.setZoom, resetZoom: zoom.resetZoom, zoomAbout: zoom.zoomAbout, panBy: zoom.panBy,
      showTail,
      setIter, iter: () => S.ITER,
      toggleHidden: wire.toggleHidden, hidden: () => [...S.HIDE],
      selectMark: drawn(select.selectMark), focusMark: drawn(focusMark), markLit: () => S.MARKLIT, setMarkLit: select.setMarkLit,
      exportPerfetto,
      trace: () => (S.DATA ? M.perfettoTrace(S.DATA) : null),
      pin: () => S.PIN,
      copySummary: drawn(panel.copySummary), copyPinned: drawn(answer.copyPinned), stepPin: drawn(select.stepPin),
      pointText: drawn((pid, warp, it) => {
        const info = Q.infoOf(pid, warp, it);
        return info ? answer.pointTextOf(info) : "";
      }),
      // The answer a hover card or a pinned tip shows for this point.
      pointHtml: drawn((pid, warp, it) => {
        const info = Q.infoOf(pid, warp, it);
        return info ? answer.detailHtml(info) : "";
      }),
      card: drawn(() => (Q.drawnCard() || (S.DATA ? M.cardModel(S.DATA) : null))),
      setTimelineOnly: screen.setTimelineOnly, timelineOnly: () => S.TLONLY,
      /** Is Timeline only in effect: chosen, and with a capture to show (what onViewMode sends)? */
      timelineOnlyShown: () => S.TLONLY && !!S.DATA,
      setFullWindow: screen.setFullWindow, fullWindow: () => S.FULL,
      /** Open or close View options and Graph options (the tab's "All options"). */
      setOptionsOpen: (on) => {
        S.viewOptionsOpen = S.GRAPH_OPTIONS = !!on;
        hostEl.querySelectorAll(".kt-viewoptions, .kt-activity-options").forEach((d) => { d.open = !!on; });
      },
      cardOpen: () => S.CARDOPEN,
      pointWarnings: (pid) => (S.DATA ? (Q.pointWarningsOf().get(pid) || []) : []),
    };
  }

  // The capture on screen: the SASS pane asks the timeline for the marks at a row
  // and asks it to show one. The widget that last took a capture answers.
  let SCREEN = null;
  const screenLive = () => (SCREEN && SCREEN.data() && SCREEN.connected() ? SCREEN : null);
  // The marks and brackets of the capture on screen at `pc` (the original kernel's
  // address): [{name, kind, med, timed, why}]. [] when none sit at `pc`; null when no
  // capture with marks is on screen or it was measured on another listing.
  function marksAt(pc) {
    const w = screenLive();
    if (!w || !w.onScreen()) return null;
    const recs = KtModel.summaryMarks(w.data());
    if (!recs.length) return null;
    const a = typeof pc === "number" ? pc : parseInt(String(pc), 16);
    if (!Number.isFinite(a)) return [];
    const at = (v) => v != null && parseInt(String(v), 16) === a;
    return recs.filter((r) => (r.kind === KtModel.BRACKET_KIND ? at(r.first_pc) : at(r.pc)))
      .map((r) => ({ name: r.name, kind: r.kind, timed: r.timed, why: r.why,
                     med: r.kind === KtModel.BRACKET_KIND ? (r.cycles ? r.cycles.med : null)
                       : (r.arrival ? r.arrival.med : null) }));
  }
  // the schedule block of the capture marksAt answers for, when ktime changed its kernel or its build is
  // unverified (its label set), so a reader of its times says so; null otherwise, and whenever marksAt is null.
  function scheduleOnScreen() {
    const w = screenLive();
    const sc = w && w.onScreen() ? w.data().schedule : null;
    return sc && typeof sc === "object" && sc.label ? sc : null;
  }
  // "Show in timeline": the SASS pane dispatches kscope:ktime-mark-focus {name, pc}.
  if (hasDom())
    document.addEventListener("kscope:ktime-mark-focus", (e) => {
      const w = screenLive();
      if (!w) return;
      w.focusMark(e && e.detail ? e.detail : {}, w.onScreen() ? null
        : "The capture on screen was not measured on the SASS listing shown: "
          + "capture again, or show the listing it was measured on.");
    });

  const PINS = { pinTip, closePinTip, closePinTips,
                 pinnedTips: () => [...PINNED.keys()], copyText };
  return Object.assign({ create, CSS, marksAt, scheduleOnScreen, setHeld, resetHovers }, PINS, KtModel);
})();
