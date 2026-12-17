"use strict";
// SM pipeline view of the SASS pane (docs/PIPELINE_VIEW.md). The numbers are the serve's (POST /api/sass_pipe);
// scene(T) places the modeled rows for a cycle. The SASS columns and SM Latency Timeline can request the
// same result while the SM Latency Model panel is closed.
(function () {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  const { model, pipeShort, scene, bankTip, bankDoubt, bankUnknown, bankCyc, bankCls, memOk } = window.SassPipeModel;
  const { needWidth, layout } = window.SassPipeDraw;
  const Api = window.SassPipeApi;
  const Play = window.SassPipePlay;
  const Panel = window.SassPipePanel;

  // The scalar global-load baseline, always sent as mem_cycles: the person's own number, else the Default Estimate
  // (500, between an L2 hit and DRAM). The serve's own default (the arch's L1 hit, pipemodel.py
  // mem_default) stays what API and MCP callers get; the serve primes a listing at this value (pipe_ops.py
  // PAGE_MEM_CYCLES, the same number). Measured on sm_120a (analysis/sm120/o_memlevel): L1 36, L2 348-365,
  // DRAM 870-1010 cycles.
  const MEM_DEFAULT = 500;
  const MEM_PRESETS = [
    { label: "L1 hit", cy: 40 },
    { label: "L2 hit", cy: 300 },
    { label: "Default Estimate", cy: MEM_DEFAULT },
    { label: "DRAM optimistic", cy: 700 },
    { label: "DRAM pessimistic", cy: 1200 },
  ];

  const SETTING = "sass.pipeView";
  const RECENT_SETTING = "sass.pipe.highlightLastIssued";
  // 0: none set, so the Default Estimate. settings.js stores only a value that differs from 0, so a person who never
  // chose has nothing stored and follows the default, and a stored number stays theirs. The range is the serve's,
  // never clamped here.
  const MEM_SETTING = "sass.pipe.memCycles";
  // Sent as bank_stall_hides only when on; the serve's default is off.
  const HIDES_SETTING = "sass.pipe.bankStallHides";
  const HIDES_TIP = "On, bank reads can drain during a stall (one warp alone); off, every conflict shows";
  const MEM_TIP = "Latency of a 32-bit global load. Wider LDG loads add their extra cycles.";
  const H_KEY = "kscope.sasspipe.height";
  const MODE_KEY = "kscope.sasspipe.layout";
  const H_MIN = 110, H_MAX = 640, LAYOUT_H = 260, COMPACT_H = 197;
  const LAYOUT_MODES = ["auto", "compact", "full"];
  const LAYOUT_SETTING = "sass.pipe.layout";
  const glyph = (d, cls) => `<svg class="sp-gl${cls ? " " + cls : ""}" viewBox="0 0 12 12" aria-hidden="true" focusable="false"><path d="${d}"/></svg>`;
  const GLYPH = {
    prev: glyph("M1.5 1.5h1.8v9H1.5zM10.5 1.5v9L4.2 6z"),
    next: glyph("M10.5 1.5H8.7v9h1.8zM1.5 1.5v9L7.8 6z"),
    play: glyph("M2.5 1.2v9.6L10.6 6z"),
    pause: glyph("M2 1.5h3v9H2zM7 1.5h3v9H7z"),
    fast: glyph("M.8 2v8L5.8 6zM6 2v8L11 6z", "sp-gl-fast"),
    slower: glyph("M1.5 5.1h9v1.8h-9z"),
    check: glyph("M1.2 6.3l1.3-1.3 2.3 2.3 4.7-4.8 1.3 1.3-6 6z", "sp-gl-check"),
    faster: glyph("M5.1 1.5h1.8v3.6h3.6v1.8H6.9v3.6H5.1V6.9H1.5V5.1h3.6z"),
  };

  const KS = window.KSettings;
  let OPENED = false;
  let ON = false;
  let MODE = "auto";
  let HGT = LAYOUT_H, USER_H = false;
  let LISTING = null;
  let panel = null, svg = null, head = null, scroller = null, facts = null, shortNote = null;
  const ANCHOR = { flow: null, row: null };
  const view = { row: null, idx: null, T: null, anchorT: null, locked: false, ent: null };
  let unPlan = null, RO = null, lastW = 0;
  let resizeDrag = false, resizeHoverAt = null;
  const listeners = [];
  let RAF = 0;

  if (KS && KS.define) {
    KS.define({ id: SETTING, cat: "sass", group: "Layers", label: "SM Latency Model", type: "bool",
      default: false, page: "index", help: "One warp's modeled pipeline at the hovered SASS row.",
      live: { get: () => isOn(), set: (v) => setOpen(!!v) }, note: () => Panel.getOpenWhy(),
      repaintEvent: "kscope:sass-pipe-open" });
    KS.define({ id: RECENT_SETTING, cat: "sass", group: "Layers",
      label: "Highlight the last issued instruction", type: "bool", default: true, page: "index",
      help: "Mark the most recently issued instruction in purple in the SM Latency Model." });
    KS.define({ id: MEM_SETTING, cat: "sass", group: "Layers", label: "SM Latency Model: global load (cycles)",
      type: "number", default: 0, hidden: true, page: "index",
      help: MEM_TIP + " 0 or empty: the Default Estimate, " + MEM_DEFAULT + "." });
    KS.define({ id: HIDES_SETTING, cat: "sass", group: "Layers", label: "SM Latency Model: a stall hides bank reads",
      type: "bool", default: false, hidden: true, page: "index", help: HIDES_TIP });
    KS.define({ id: LAYOUT_SETTING, cat: "sass", group: "Layers", label: "SM Latency Model: layout", type: "select",
      options: [{ v: "auto", l: "Auto view" }, { v: "compact", l: "Compact" }, { v: "full", l: "Full diagram" }],
      default: "auto", page: "index", help: "Auto goes compact when the full diagram does not fit",
      pane: { get: () => MODE, set: (v) => {
        if (!LAYOUT_MODES.includes(v)) return "one of auto, compact, full";
        setMode(v);
        const sel = head && head.querySelector(".sp-layout-mode");
        if (sel) sel.value = MODE;
        return undefined;
      } } });
    KS.define({ id: Play.RATE_SETTING, cat: "sass", group: "Layers", label: "SM Latency Model: playback speed (cycles a second)",
      type: "number", default: Play.RATE_DEF, hidden: true, page: "index",
      help: "Cycles a second the SM Latency Model's playback moves on (" + Play.RATES.join(", ") + "); slower / faster while it plays." });
  }

  const setOn = () => !!(KS && KS.get && KS.get(SETTING));
  const isOn = () => setOn() && (OPENED || !!(Api.getCaps() && Api.getCaps().available === true));
  const hidesWanted = () => { try { return !!(KS && KS.get && KS.get(HIDES_SETTING) === true); } catch (e) { return false; } };
  // The person's own number, or null when they never chose one (or emptied the box).
  function memChosen() {
    let v = null;
    try { v = KS && KS.get ? KS.get(MEM_SETTING) : null; } catch (e) { v = null; }
    return memOk(v) ? v : null;
  }
  const memWanted = () => memChosen() ?? MEM_DEFAULT;

  function setOpen(opening) {
    Panel.setOpenWhy("");
    if (!KS || !KS.set) return "";
    if (opening && !Panel.ensurePanel()) {
      Panel.setOpenWhy("opens with the SASS pane");
      document.dispatchEvent(new CustomEvent("kscope:sass-pipe-open"));
      return Panel.getOpenWhy();
    }
    OPENED = opening;
    if (!KS.set(SETTING, opening)) onSetting();
    return "";
  }

  try { const v = localStorage.getItem(MODE_KEY); if (LAYOUT_MODES.includes(v)) MODE = v; } catch (e) { }
  function setMode(v) {
    if (!LAYOUT_MODES.includes(v)) return;
    MODE = v;
    syncParts();
    try { localStorage.setItem(MODE_KEY, v); } catch (e) { }
    schedulePaint(); Panel.scheduleFit();
  }
  function edges() {
    if (!scroller) return;
    const l = scroller.scrollLeft, max = scroller.scrollWidth - scroller.clientWidth;
    scroller.classList.toggle("sp-more-l", l > 1);
    scroller.classList.toggle("sp-more-r", l < max - 1);
  }
  function lsGet() {
    try { const v = +localStorage.getItem(H_KEY); return Number.isFinite(v) && v > 0 ? v : null; }
    catch (e) { return null; }
  }
  function lsSet(v) { try { localStorage.setItem(H_KEY, String(Math.round(v))); } catch (e) { } }
  function svgWidth() {
    return Math.max(0, Math.floor(scroller ? scroller.clientWidth : panel ? panel.clientWidth : 0));
  }
  function chromeScale() {
    try {
      const v = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--chrome-scale"));
      return v > 0.1 && v < 10 ? v : 1;
    } catch (e) { return 1; }
  }

  function dropAnchor() {
    Play.stopPlay();
    ANCHOR.flow = null; ANCHOR.row = null;
    Object.assign(view, { row: null, idx: null, T: null, anchorT: null, locked: false, ent: null });
    Play.resetHover();
    Play.clearHl();
    Panel.clearXk();
  }
  function firstIssued(R) {
    for (let i = 0; i < R.n; i++) if (R.t[i] >= 0) return i;
    return null;
  }

  /**
   * Synchronizes the anchored SASS row and cycle against the latest cached model entry.
   * @returns {Object|null}
   */
  function syncView() {
    const c = Api.current();
    if (ANCHOR.row != null && c && c.flow !== ANCHOR.flow) dropAnchor();
    if (ANCHOR.row != null) {
      view.row = ANCHOR.row;
      view.idx = Play.idxOfRow(ANCHOR.row);
    }
    const e = Api.entry();
    if (e && e.st === "ok" && e !== view.ent) {
      view.ent = e;
      if (ANCHOR.row == null) view.idx = firstIssued(e.res);
      const i = view.idx;
      view.T = view.anchorT = i != null && i < e.res.n && e.res.t[i] >= 0 ? e.res.t[i] : null;
    }
    return e;
  }

  function on(target, type, fn, opts) { target.addEventListener(type, fn, opts); listeners.push([target, type, fn, opts]); }
  function enable() {
    if (ON) return;
    if (!Panel.ensurePanel()) return;
    Panel.readHeight();
    ON = true;
    syncParts();
    panel.hidden = noKernel();
    on(document, "sass-row-hover", Play.onRowHover);
    on(document, "mouseover", Play.onMouseOver, true);
    on(document, "focusin", Play.onRowFocus);
    if (window.SassCols && SassCols.onPlan) unPlan = SassCols.onPlan(() => {
      Api.bumpGen(); Play.resetRowMap(); Api.scheduleFetch(); schedulePaint(); });
    Api.bumpGen();
    if (window.ResizeObserver) {
      const pane = document.getElementById("sassPane");
      let paneSize = null;
      RO = new ResizeObserver(() => {
        const r = pane && pane.getBoundingClientRect(), size = r ? r.width + "x" + r.height : null;
        if (paneSize != null && size !== paneSize) Panel.sizeChanged();
        paneSize = size;
        if (svgWidth() !== lastW) schedulePaint();
        Panel.scheduleFit();
      });
      RO.observe(scroller || panel);
      if (pane) RO.observe(pane);
      if (panel.parentElement) RO.observe(panel.parentElement);
      const drawer = document.getElementById("sassDrawer");
      if (drawer) RO.observe(drawer);
    }
    Api.caps();
    Api.scheduleFetch();
    const c = Api.current();
    if (ANCHOR.row != null && c && c.flow === ANCHOR.flow) { Play.noteHover(ANCHOR.row); Play.anchorRow(ANCHOR.row); }
    try { Panel.paint(); lastW = svgWidth(); Panel.fitFoot(); } catch (e) { console.error("[sasspipe] paint", e); }
    schedulePaint();
  }
  function disable() {
    Play.stopPlay();
    Panel.stopWaitAria();
    ON = false;
    syncParts();
    for (const [t, ty, fn, o] of listeners.splice(0)) t.removeEventListener(ty, fn, o);
    if (unPlan) { unPlan(); unPlan = null; }
    if (RO) { RO.disconnect(); RO = null; }
    Play.clearHl();
    Panel.resetOnDisable();
    if (window.KHoverIntent && KHoverIntent.drop) KHoverIntent.drop("sasspipe");
    if (panel) panel.hidden = true;
    const foot = document.getElementById("sassFoot");
    if (foot) foot.style.maxHeight = "";
  }
  function apply() {
    Panel.paintChip();
    if (isOn()) enable(); else disable();
    document.dispatchEvent(new CustomEvent("kscope:sass-pipe-open"));
  }
  function noKernel() { return !!(window.KSubject && KSubject.none && KSubject.none()); }
  document.addEventListener("kscope:nokernel", () => {
    if (!ON || !panel || panel.hidden === noKernel()) return;
    panel.hidden = noKernel();
    if (!panel.hidden) { Panel.fitFoot(); schedulePaint(); }
  });

  const NOT_A_PERSON = new Set(["reset", "import", "storage", "bounds"]);
  function onSetting(v, origin) {
    const was = ON;
    if (setOn() && !was && !NOT_A_PERSON.has(origin)) OPENED = true;
    if (!setOn()) OPENED = false;
    apply();
    if (was || !ON) return;
    const take = () => {
      const a = document.activeElement;
      if (ON && panel && !panel.hidden && (!a || a === document.body || a.id === "ksMain")) panel.focus();
    };
    take();
    setTimeout(take, 0);
    setTimeout(take, 120);
  }
  function schedulePaint() {
    if (RAF || !ON) return;
    const run = () => { RAF = 0; try { Panel.paint(); lastW = svgWidth(); Panel.fitFoot(); } catch (e) { console.error("[sasspipe] paint", e); } };
    RAF = typeof requestAnimationFrame === "function" ? requestAnimationFrame(run) : (setTimeout(run, 16), 1);
  }

  function lingerHover(ev) {
    if (ON) return;
    const d = ev.detail || {};
    const row = Number.isInteger(d.row) ? d.row : Number.isInteger(d.selected) ? d.selected : null;
    if (d.listing != null) { LISTING = d.listing; syncParts(); }
    if (row != null) Play.setAnchor(row);
  }
  function lingerFocus(ev) {
    if (ON) return;
    const t = ev.target;
    const r = t && t.closest ? t.closest("#sass .row[data-i]") : null;
    if (r) Play.setAnchor(+r.dataset.i);
  }
  function watchShortPane() {
    const pane = document.getElementById("sassPane");
    if (pane && window.ResizeObserver) new ResizeObserver(() => { if (Panel.markShort() && ON) schedulePaint(); }).observe(pane);
  }

  function syncParts() {
    const pinHeld = () => !!(window.Panes && Panes.pinActive && Panes.pinActive());
    Api.bind({ ON, LISTING, memWanted, hidesWanted, schedulePaint, apply });
    Play.bind({
      ON, KS, GLYPH, view, ANCHOR, panel, head, LISTING,
      resizeDrag, resizeHoverAt,
      entry: Api.entry, current: Api.current, sectionAsked: Api.sectionAsked, syncView,
      scheduleFetch: Api.scheduleFetch, schedulePaint, paintLock: Panel.paintLock, pinHeld,
      onListing: (l) => { LISTING = l; syncParts(); },
    });
    Play.setClearResizeHover(() => { resizeHoverAt = null; syncParts(); });
    Panel.bind({
      ON, KS, SETTING, MEM_SETTING, HIDES_SETTING, LAYOUT_SETTING, MEM_PRESETS, MEM_DEFAULT, HIDES_TIP, MEM_TIP,
      H_KEY, MODE_KEY, H_MIN, H_MAX, LAYOUT_H, COMPACT_H, LAYOUT_MODES, GLYPH,
      MODE, HGT, USER_H, view, panel, svg, head, scroller, facts, shortNote,
      isOn, setOpen, enable, disable,
      caps: Api.caps, arch: Api.arch, law: Api.law, listingKey: Api.listingKey,
      entry: Api.entry, current: Api.current,
      memChosen, memWanted, hidesWanted, setMode, edges, lsGet, lsSet, svgWidth, chromeScale,
      scheduleFetch: Api.scheduleFetch, schedulePaint, onSetting,
      onPanelBuilt: (els) => { ({ panel, svg, head, scroller, facts, shortNote } = els); syncParts(); },
      onModeChange: (m) => { MODE = m; },
      onHeightChange: (h, u) => { HGT = h; USER_H = u; },
      onResizeState: (d) => { resizeDrag = d; syncParts(); },
      onResizeHover: (at) => { resizeHoverAt = at; syncParts(); },
      getResizeState: () => ({ resizeDrag, resizeHoverAt }),
      getListing: () => LISTING,
      playApi: Play,
    });
  }
  syncParts();

  function boot() {
    Panel.mountChip();
    watchShortPane();
    document.addEventListener("sass-row-hover", lingerHover);
    document.addEventListener("focusin", lingerFocus);
    if (KS && KS.on) { KS.on(RECENT_SETTING, schedulePaint); KS.on(SETTING, onSetting); KS.on(MEM_SETTING, Panel.onMem); KS.on(HIDES_SETTING, Panel.onMem); }
    Api.caps();
    apply();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot, { once: true });
  else boot();

  window.SassPipe = {
    entry: () => Api.entry(), isOpen: () => ON,
    scene: (T) => { const e = Api.entry(); if (!e || e.st !== "ok") return null; return scene(model(e), T != null ? T : view.T); },
    state: () => ({ on: ON, T: view.T, anchorT: view.anchorT, row: view.row, idx: view.idx, locked: view.locked,
                    posts: Api.getPosts(), scene: Panel.getState(),
                    drawing: { width: svgWidth(), needWidth: needWidth(MODE !== "full", Panel.getLabMore(), Panel.getRsOn()),
                               results: Panel.getRsOn(), labMore: Panel.getLabMore(), chromeScale: chromeScale(), narrow: Panel.getNarrowOn() } }),
    setT: (T) => { view.T = T; schedulePaint(); },
    play: () => Play.play(), pause: () => Play.stopPlay(), playing: () => Play.getPlaying(),
    playNext: (T) => { const e = Api.entry(); return e && e.st === "ok" ? Play.playNext(model(e), T) : null; },
    activity: () => { const e = Api.entry(); return e && e.st === "ok" ? Play.activity(model(e)) : null; },
    playTiming: { get ms() { return Play.playMs(); }, lead: Play.PLAY_LEAD, div: Play.PLAY_DIV, rates: Play.RATES, rateDefault: Play.RATE_DEF },
    sceneOf: (res, sass, T) => scene(model({ res, req: { sass: sass || [] }, m: null }), T),
    hoverRow: (row) => Play.anchorRow(row),
    pipeName: (i) => { const e = Api.entry(); return e && e.st === "ok" ? pipeShort(model(e), i) : null; },
    syncView,
    requestOf: Api.requestOf, shapeError: Api.shapeError, layout,
    demand: Api.demand, peek: Api.peek, demandHead: Api.demandHead, peekHead: Api.peekHead, headShapeError: Api.headShapeError,
    seed: Api.seed,
    bankTip, bankDoubt, bankUnknown, bankCycles: bankCyc,
    bankCls: (R, c) => bankCls(R, c).trim(),
    memPresets: MEM_PRESETS, memWanted, hidesWanted,
  };
})();
