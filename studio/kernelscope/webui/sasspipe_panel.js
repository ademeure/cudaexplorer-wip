"use strict";
// Pipeline view panel DOM, resize handling, layout sizing, facts view, memory presets, header, legend, and timeline.
(function () {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  const { F_UNREACHABLE, FILL_WORDS, esc, clamp, sgn, fit, mk, txt, tip, lawTip, model, lowerBound, pipeId,
    opName, colOf, rowNo, tMark, tWords, cycWords, unitLabel, rowCaption, rowTip, scene, memOk, MEM_MAX } =
    window.SassPipeModel;
  const { TL_PX, LAB_MIN, laneLabW, needWidth, layout, buildFrame, update, attach, frame, setFrame } = window.SassPipeDraw;

  const SHORT_WORDS = "drawing hidden, pane too short";
  const TEXT_MIN_PX = 7, TEXT_MIN_UNITS = 8;
  const NARROW_WORDS = "widen the SASS pane for the drawing";
  const SWITCH_HYST = 8;
  const SHORT_PANE = 520, FIT_MIN = 40, LIST_ROWS = 3;
  const SIZE_SETTLE_MS = 200;
  const SVG_LABEL = "SM sub-partition pipeline";
  const IDLE_WORDS = "Hover a SASS row, tap it, or Tab to it. Space plays.";
  const BARE_WORDS = {
    held: "These rows are from the last inline SASS build that applied, so they have no timing model.",
    noflow: "This listing has no timing model, because it carries no register or block data.",
    unpatched: "This build has no patched SASS rows to model.",
  };
  const WAIT_WORDS = "Loading SM Latency Model…";
  const MSG_FS = 11, MSG_LH = 15;
  const MARKS_WORDS = "≥ at least, ≤ at most, ~ an estimate, and a circled i has more detail.";

  let ON, KS, SETTING, MEM_SETTING, HIDES_SETTING, LAYOUT_SETTING, MEM_PRESETS, MEM_DEFAULT, HIDES_TIP, MEM_TIP,
      H_KEY, MODE_KEY, H_MIN, H_MAX, LAYOUT_H, COMPACT_H, LAYOUT_MODES, GLYPH,
      MODE, HGT, USER_H, view, panel, svg, head, scroller, facts, shortNote,
      isOn, setOpen, enable, disable, caps, arch, law, listingKey, entry, current,
      memChosen, memWanted, hidesWanted, setMode, edges, lsGet, lsSet, svgWidth, chromeScale,
      scheduleFetch, schedulePaint, onSetting, onPanelBuilt, onModeChange, onHeightChange, onResizeState,
      onResizeHover, getResizeState, getListing, playApi;

  /**
   * Binds shared SassPipe state and callbacks into the panel/layout module.
   * @param {Object} h Shared state snapshot and orchestrator callbacks.
   * @returns {void}
   */
  function bind(h) {
    ({ ON, KS, SETTING, MEM_SETTING, HIDES_SETTING, LAYOUT_SETTING, MEM_PRESETS, MEM_DEFAULT, HIDES_TIP, MEM_TIP,
        H_KEY, MODE_KEY, H_MIN, H_MAX, LAYOUT_H, COMPACT_H, LAYOUT_MODES, GLYPH,
        MODE, HGT, USER_H, view, panel, svg, head, scroller, facts, shortNote,
        isOn, setOpen, enable, disable, caps, arch, law, listingKey, entry, current,
        memChosen, memWanted, hidesWanted, setMode, edges, lsGet, lsSet, svgWidth, chromeScale,
        scheduleFetch, schedulePaint, onSetting, onPanelBuilt, onModeChange, onHeightChange, onResizeState,
        onResizeHover, getResizeState, getListing, playApi } = h);
  }

  let COMPACT = false;
  let FRAME_SIG = "";
  let lastEntry = null;
  let footCssCap = "none";
  let labMore = 0;
  let RS_ON = true;
  let MSG_PX = 0, NARROW_ON = false, hasDrawing = false, DRAWS = false, MSG_KEPT = false;
  let PAINT_BOX = -1;
  let FIT_RAF = 0;
  let XK = null;
  let xLitEls = [], recentLitEls = [];
  let idxMap = null, idxObs = null, idxRoot = null;
  let sizeTimer = 0;
  let STATE = null;
  let WAIT0 = { key: null, at: 0 }, waitAria = null;
  let MEMOPEN = false;
  let MEM_BAD = null;
  let memTimer = 0;
  let HEAD_LAST = { key: null, R: null };
  let HEAD_HOLD = null;
  let OPEN_WHY = "";

  const noteH = () => (shortNote && !shortNote.hidden ? shortNote.offsetHeight : 0);

  // tooltips.js hands a closed tip back as a native title; take it back so the panel never shows one.
  function keepTitlesOff(root) {
    if (!root || root.__spTitles || typeof MutationObserver !== "function") return;
    const mo = new MutationObserver((recs) => {
      for (const r of recs) {
        const el = r.target;
        const t = el.getAttribute && el.getAttribute("title");
        if (t == null) continue;
        el.removeAttribute("title");
        if (t) el.setAttribute("data-kstip", t);
      }
    });
    mo.observe(root, { attributes: true, attributeFilter: ["title"], subtree: true });
    root.__spTitles = mo;
  }

  function mountChip() {
    const host = document.getElementById("sassPipeChip");
    if (!host || host.dataset.spWired) return host;
    host.dataset.spWired = "1";
    const icon = window.KIcons ? KIcons.svg("gantt", { size: 13 }) : "";
    host.innerHTML = `<button type="button" class="sp-toggle" id="sassPipeToggle" aria-pressed="false" data-setting="${SETTING}" ` +
      `data-kstip="The SM Latency Model at the hovered row: pipes, operands and results, by cycle" ` +
      `data-tip="help">${icon}<span>SM Latency Model</span></button>`;
    host.querySelector("#sassPipeToggle").addEventListener("click", (e) => {
      const opening = !isOn();
      setOpen(opening);
      // A keyboard open moves focus into the panel so its keys work at once.
      if (opening && e.detail === 0 && panel && !panel.hidden) panel.focus();
    });
    paintChip();
    keepTitlesOff(host);
    return host;
  }

  function paintChip() {
    const b = document.getElementById("sassPipeToggle");
    if (b) b.setAttribute("aria-pressed", String(isOn()));
  }

  /**
   * Lazily builds and wires the `#sassPipe` panel inside `#sassFoot`.
   * @returns {HTMLElement|null}
   */
  function ensurePanel() {
    if (panel) return panel;
    panel = document.getElementById("sassPipe");
    if (!panel) {
      const foot = document.getElementById("sassFoot");
      if (!foot) return null;
      panel = document.createElement("div");
      panel.className = "sass-pipe"; panel.id = "sassPipe"; panel.hidden = true;
      foot.insertBefore(panel, foot.firstChild);
    }
    panel.setAttribute("tabindex", "0");
    panel.setAttribute("data-hover-surface", "");
    panel.setAttribute("role", "group");
    panel.setAttribute("aria-label", "SM Latency Model (1 Warp) at the hovered SASS row; arrow keys step the cycle");
    try { const v = localStorage.getItem(MODE_KEY); if (LAYOUT_MODES.includes(v)) { MODE = v; onModeChange(v); } }
    catch (e) { }
    panel.innerHTML =
      `<div class="sp-grip" role="separator" tabindex="0" aria-label="SM Latency Model height: drag or use arrow keys; Home resets" aria-orientation="horizontal" ` +
      `aria-valuemin="${H_MIN}" aria-valuemax="${H_MAX}" aria-valuenow="${Math.round(HGT)}"></div>` +
      `<button type="button" class="sp-btn sp-close" aria-label="Close the SM Latency Model (1 Warp)" data-tip="help" ` +
      `data-kstip="Close the SM Latency Model; the SM Latency Model button or ⋯ drawer opens it again">` +
      `${window.KIcons ? KIcons.svg("close", { size: 13 }) : "×"}</button>` +
      `<div class="sp-head"></div>`;
    head = panel.querySelector(".sp-head");
    scroller = document.createElement("div");
    scroller.className = "sp-scroll";
    // the drawing fits the pane's width (fitK), so the box never scrolls sideways, except on a phone (onPhone, where
    // paintOnce sets this); set here, not in sasspipe.css
    scroller.style.overflowX = "hidden";
    panel.appendChild(scroller);
    scroller.addEventListener("scroll", edges, { passive: true });
    svg = mk("svg", { class: "sp-svg", role: "img", "aria-label": "SM sub-partition pipeline" }, scroller);
    // The facts view: where the pane is too narrow for a readable drawing, the anchored row's facts in its place, as
    // wrapped text whose height holds from row to row (holdFactsHeight). Styled here, not in sasspipe.css (that file
    // is another lane's).
    facts = document.createElement("div");
    facts.className = "sp-facts";
    facts.hidden = true;
    facts.setAttribute("role", "status");
    // its own height, never the box's: the box takes the facts' height, so a stretched one would keep any old height
    Object.assign(facts.style, { flex: "1 1 auto", alignSelf: "flex-start", minWidth: "0", boxSizing: "border-box", padding: "6px 10px",
                                 lineHeight: "1.45", color: "var(--muted2)", overflowWrap: "anywhere" });
    scroller.appendChild(facts);
    // Where the footer's other lines leave the drawing's box no room (a narrow, short pane), this line stands in
    // its place (fitFoot), so the panel never just ends under its header. Styled here, as the facts view is.
    shortNote = document.createElement("div");
    shortNote.className = "sp-shortnote";
    shortNote.hidden = true;
    shortNote.textContent = SHORT_WORDS;
    Object.assign(shortNote.style, { padding: "2px 10px", color: "var(--muted)", fontStyle: "italic" });
    panel.appendChild(shortNote);
    facts.addEventListener("click", (e) => {
      if (!e.target.closest || !e.target.closest(".sp-facts-go")) return;
      const max = document.querySelector("#sassPane .pane-winmax");
      if (!max) return;
      max.click();                                 // the pane's own maximise
      // the words go once the pane is maximised, so the focus rests on the panel they sat in, never on the button that
      // restores the pane, whose next Enter would undo this (the focus rule)
      KFocus.rest(panel);
    });
    attach({ svg, crossKey: () => XK, paintCross });
    onPanelBuilt({ panel, svg, head, scroller, facts, shortNote });
    wirePanel();
    keepTitlesOff(panel);
    return panel;
  }

  // A size change rebuilds the drawing at its new size, and every rebuilt box fades in, so a drag that reports a size
  // each frame made the boxes vanish and fade back again and again. Instead the boxes stay hidden (sp-resized) until
  // the size has held for SIZE_SETTLE_MS, then fade in once. A drag reports a size about every 16 ms and a slow drag's
  // pauses are mostly under 150 ms, so 200 ms keeps them hidden through the drag yet brings them back soon after it.
  function sizeChanged() {
    if (!panel) return;
    panel.classList.add("sp-resized");
    clearTimeout(sizeTimer);
    sizeTimer = setTimeout(sizeSettled, SIZE_SETTLE_MS);
  }
  // A drag that pauses with the button still down has not finished, so the boxes wait for its release.
  function sizeSettled() {
    const { resizeDrag: rd } = getResizeState();
    const cls = document.body.classList;
    if (rd || cls.contains("pane-resizing") || cls.contains("pane-row-resizing")) {
      sizeTimer = setTimeout(sizeSettled, SIZE_SETTLE_MS);
      return;
    }
    sizeTimer = 0;
    if (panel) panel.classList.remove("sp-resized");
  }

  function wirePanel() {
    const grip = panel.querySelector(".sp-grip");
    // a window that becomes a phone's, or stops being one, swaps the facts view and the drawing (onPhone)
    if (PHONE_MQ && PHONE_MQ.addEventListener) PHONE_MQ.addEventListener("change", () => { schedulePaint(); scheduleFit(); });
    // Releasing a clipped grip can uncover a row under the stationary pointer. That is still the resize gesture;
    // a later move or press resumes following rows without selecting a newly exposed row at release.
    document.addEventListener("pointerdown", () => { if (!getResizeState().resizeDrag) onResizeHover(null); }, true);
    document.addEventListener("pointermove", (e) => {
      const { resizeDrag: rd, resizeHoverAt: rha } = getResizeState();
      if (rd || !rha || (e.clientX === rha.x && e.clientY === rha.y)) return;
      onResizeHover(null);
      if (!ON || playApi.getPlaying() || view.locked || pinHeld()) return;
      const r = e.target.closest && e.target.closest("#sass .row[data-i]");
      if (r) playApi.onRowHover({detail: {row: +r.dataset.i, listing: getListing(), selected: playApi.getSelectedRow()}});
    }, true);
    grip.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || !e.isPrimary) return;
      e.preventDefault();
      // Start from the box the user sees; the height is the user's from the first move.
      const shown = scroller ? scroller.getBoundingClientRect().height : HGT;
      const y0 = e.clientY, h0 = shown;
      grip.setPointerCapture(e.pointerId);
      onResizeState(true); onResizeHover(null);
      panel.classList.add("sp-resizing");
      const move = (ev) => {
        const want = h0 + (y0 - ev.clientY);
        // A clipped box dragged down stays: the box's minimum would make a shrinking drag end larger.
        if (!USER_H && want <= shown && shown < hMin()) return;
        USER_H = true;
        HGT = clamp(want, hMin(), H_MAX);
        onHeightChange(HGT, USER_H);
        sizeChanged();
        schedulePaint();
        scheduleFit();
      };
      const up = (ev) => {
        onResizeState(false);
        onResizeHover({x: ev.clientX, y: ev.clientY});
        grip.removeEventListener("pointermove", move);
        grip.removeEventListener("pointerup", up);
        grip.removeEventListener("pointercancel", up);
        grip.removeEventListener("lostpointercapture", up);
        panel.classList.remove("sp-resizing");
        if (sizeTimer) sizeChanged();   // the fade waits its settle time from the release
        if (USER_H) lsSet(HGT);
        scheduleFit();
      };
      grip.addEventListener("pointermove", move);
      grip.addEventListener("pointerup", up);
      grip.addEventListener("pointercancel", up);
      grip.addEventListener("lostpointercapture", up);
    });
    grip.addEventListener("keydown", (e) => {
      if (!["ArrowUp", "ArrowDown", "Home"].includes(e.key)) return;
      e.preventDefault(); e.stopPropagation();
      USER_H = e.key !== "Home";
      HGT = e.key === "Home" ? defaultH() : clamp((scroller ? scroller.getBoundingClientRect().height : HGT) + (e.key === "ArrowUp" ? 20 : -20), hMin(), H_MAX);
      onHeightChange(HGT, USER_H);
      if (USER_H) lsSet(HGT);
      else try { localStorage.removeItem(H_KEY); } catch (err) { }
      sizeChanged(); schedulePaint(); scheduleFit();
    });
    panel.addEventListener("keydown", (e) => {
      if (!ON || e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.target && e.target.matches("select, summary")) return;
      const inMem = !!(e.target && e.target.closest && e.target.closest(".sp-mem"));
      if (inMem && !(e.key === "Escape" && playApi.getPlaying() && !memMenuOpen())) { memKey(e); return; }
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        playApi.stepT(e.key === "ArrowRight" ? 1 : -1, e.shiftKey);
        e.preventDefault(); e.stopPropagation();
      } else if (e.key === "Home" && view.anchorT != null) {
        playApi.stopPlay(); view.T = view.anchorT; schedulePaint(); e.preventDefault(); e.stopPropagation();
      } else if (e.key === " " && !e.shiftKey && !(e.target && e.target.closest && e.target.closest("input, button:not(.sp-stepbtn)"))) {
        playApi.togglePlay(); e.preventDefault(); e.stopPropagation();
      } else if (e.key === "Escape" && playApi.getPlaying()) {
        playApi.stopPlay(); e.preventDefault(); e.stopPropagation();
      } else if (e.key === "l" || e.key === "L") {
        setLocked(!view.locked); e.preventDefault();
      } else if (e.key === "-" || e.key === "+" || e.key === "=") {
        playApi.setRate(e.key === "-" ? -1 : 1); e.preventDefault(); e.stopPropagation();
      }
    });
    panel.addEventListener("pointerenter", playApi.onPanelEnter);
    panel.querySelector(".sp-close").addEventListener("click", closeView);
    panel.addEventListener("click", (e) => {
      if (!frame() || !frame().tl || !svg.contains(e.target) || view.T == null) return;
      const t = e.target.closest ? e.target.closest(".sp-tl-hit, .sp-chip[data-zone=tick]") : null;
      if (!t) return;
      const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
      const ux = (e.clientX - r.left) * (vb && vb.width ? vb.width / r.width : 1);
      const d = Math.round((ux - frame().tl.cx) / TL_PX);
      playApi.stopPlay();
      if (d) { view.T += d; schedulePaint(); }
    });
    // While the page's pin holds (docs/SOURCE_IDE.md "Jump"), a chip's hover lights and scrolls nothing, neither the SASS
    // listing (applyLit) nor the chip's siblings (crossHl), and still clears what it lit before.
    panel.addEventListener("pointerover", (e) => {
      const g = e.target && e.target.closest ? e.target.closest("[data-idx]") : null;
      if (window.KTooltips && KTooltips.byTouch && KTooltips.byTouch()) return;
      const key = g && !pinHeld() ? g.getAttribute("data-idx") : null;
      playApi.hl().set(key);
      crossHl(key);
    });
    panel.addEventListener("pointerleave", () => { playApi.hl().set(null); crossHl(null); });
    head.addEventListener("click", (e) => {
      const b = e.target.closest ? e.target.closest("button[data-act]") : null;
      if (!b) return;
      const a = b.dataset.act;
      if (a === "mempre") {
        memMenu(!memMenuOpen());
        // a key press (no pointer, detail 0) opens it as a menu: on its checked item, else its first
        const mm = memMenuEl();
        if (memMenuOpen() && e.detail === 0 && mm)
          (mm.querySelector('.sp-mem-opt[aria-checked="true"]') || mm.querySelector(".sp-mem-opt")).focus();
      }
      else if (a === "memset") {
        // the picked item hides with its menu: the focus goes back to the menu's button, as Escape sends it
        memMenu(false);
        // the Default Estimate is the default: picking it stores nothing, so the viewer follows the default again
        memSet(+b.dataset.mc === MEM_DEFAULT ? 0 : +b.dataset.mc);
        if (document.activeElement === b) head.querySelector(".sp-mem-pre").focus();
      }
      else if (a === "prev") playApi.stepT(-1, e.shiftKey);
      else if (a === "next") playApi.stepT(1, e.shiftKey);
      else if (a === "slower") playApi.setRate(-1);
      else if (a === "faster") playApi.setRate(1);
      else if (a === "play") playApi.togglePlay();
      else if (a === "home" && view.anchorT != null) { playApi.stopPlay(); view.T = view.anchorT; schedulePaint(); }
      else if (a === "lock") setLocked(!view.locked);
      else if (a === "hides" && KS && KS.set) KS.set(HIDES_SETTING, !hidesWanted());
      else if (a === "model") {
        const body = head.querySelector(".sp-modelbody"), open = body.hidden;
        body.hidden = !open;
        b.setAttribute("aria-expanded", String(open));
        b.textContent = open ? "Keys ▴" : "Keys ▾";
        scheduleFit();
      }
    });
    head.addEventListener("change", (e) => {
      if (e.target.matches(".sp-layout-mode")) {
        setMode(e.target.value);
        if (KS && KS.paneChanged) KS.paneChanged(LAYOUT_SETTING);
      }
    });
  }
  function setLocked(v) { view.locked = !!v; schedulePaint(); }
  function closeView() {
    const had = panel && panel.contains(document.activeElement);
    if (KS && KS.set) setOpen(false); else disable();
    // the panel goes, so the focus rests on the pane's foot it sat in, never on 'SM Latency Model', whose next Enter would
    // open it again (the focus rule)
    if (had) KFocus.rest(panel);
  }

  // What the listing keeps of the pane while the view is open: the lines stuck at the pane's top (title, find, column
  // header), the first block's header, and LIST_ROWS rows at their real height. Three rows, so a short window
  // (1280x720 and below) still shows where the hovered row sits among its neighbours and leaves rows to hover, while
  // the SM Latency Model takes the rest and shows its compact drawing whole, because the model wins there. It
  // replaced a rule that kept 45 % of the pane for the listing and cut the timeline off at 1280x720.
  function listingKeep(pane) {
    // The first LIST_ROWS rows with a box, in listing order: their real extent, from the first one's top to the last
    // one's bottom, so a block header and the gap between two blocks count (a first block of one instruction), and
    // a folded block, whose rows stay in the DOM with no box, counts nothing (8e9364726f).
    const rows = [];
    for (const r of document.querySelectorAll("#sass .row[data-i]")) {
      const b = r.getBoundingClientRect();
      if (b.height > 0) { rows.push([r, b]); if (rows.length === LIST_ROWS) break; }
    }
    if (!rows.length) return null;
    const [row, rr] = rows[0], last = rows[rows.length - 1][1];
    let extent = last.top + last.height - rr.top;
    const host = document.getElementById("sass");
    const win = window.RowWin && RowWin.of && host ? RowWin.of(host) : null;
    let top;
    if (win && win.windowed && win.rendered()[0] > 0) {
      // A windowed listing (over 600 rows) scrolled down draws only the rows near the screen, so its first drawn row
      // sits far down the pane's content: the stuck lines, then a block header's lead, stand for what is above it.
      const ch = document.getElementById("sassColHead"), h2 = pane.querySelector(":scope > h2");
      top = h2 ? h2.offsetHeight : 0;
      if (ch && !ch.hidden && ch.getClientRects().length) {
        const st = parseFloat(getComputedStyle(ch).top);
        top = Math.max(top, (Number.isFinite(st) ? st : top) + ch.offsetHeight);
      }
      const card = row.closest(".sbcard"), first = card && card.querySelector(".row[data-i]");
      top += 12 + (first ? first.getBoundingClientRect().top - card.getBoundingClientRect().top : 0);
    } else {
      // the first row's place in the pane's content, under the stuck lines and the block headers above it; the pipe
      // stats panel above the listing scrolls away, so it is not kept
      const pr = pane.getBoundingClientRect(), stats = document.getElementById("sassStats");
      let at = rr;
      const card0 = host && [...host.querySelectorAll(".sbcard[data-b]")].find((c) =>
        !c.classList.contains("collapsed") && c.getClientRects().length);
      const body0 = card0 && !card0.contains(row) && card0.querySelector(".sbbody");
      if (body0 && body0.getClientRects().length) {
        at = body0.getBoundingClientRect();
        extent = LIST_ROWS * rr.height;
      }
      top = at.top - pr.top - pane.clientTop + pane.scrollTop -
        (stats && !stats.hidden && stats.getClientRects().length ? stats.offsetHeight : 0);
    }
    // Three rows are the default reservation. An explicit resize may borrow
    // their space while keeping the listing's headings above the model.
    return Math.max(0, Math.ceil(top + (USER_H ? 0 : extent) + 4));
  }

  function fitChrome(pane) {
    panel.classList.remove("sp-tight", "sp-crowded");
    const layoutSel = head?.querySelector(".sp-layout-mode");
    const labels = { auto: "Auto view", compact: "Compact", full: "Full diagram" };
    const setLabels = crowded => {
      for (const option of layoutSel?.options || []) {
        const label = crowded ? { auto: "Auto", compact: "Compact", full: "Full" }[option.value] : labels[option.value];
        if (option.textContent !== label) option.textContent = label;
      }
    };
    setLabels(false);
    const bar = document.getElementById("livebar"), src = document.getElementById("sassFootSrc");
    const row = bar && bar.classList.contains("lv-all") ? bar.querySelector(".lv-allhead") : bar;
    // the footer's row from its top to its bottom: one line, or two when the register view wraps under the
    // provenance column (sassflow.js fitBar, sf-wrap)
    const boxes = [src, row, document.getElementById("lvShow")].filter(e => e && e.getClientRects().length)
      .map(e => e.getBoundingClientRect());
    const rowHeight = boxes.length ? Math.max(...boxes.map(b => b.bottom)) - Math.min(...boxes.map(b => b.top)) : 0;
    const note = noteH();
    const chrome = () => panel.getBoundingClientRect().height - scroller.getBoundingClientRect().height - note +
      rowHeight + 1;
    const foot = panel.parentElement;
    if (!foot.style.maxHeight) footCssCap = getComputedStyle(foot).maxHeight;
    const mh = footCssCap;
    let room = pane.clientHeight;
    if (mh.endsWith("%")) {
      const cs = getComputedStyle(pane);
      room = Math.min(room, (pane.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom)) * parseFloat(mh) / 100);
    } else if (parseFloat(mh) > 0) room = Math.min(room, parseFloat(mh));
    const tight = chrome() + FIT_MIN > room;
    panel.classList.toggle("sp-tight", tight);
    const crowded = tight && chrome() > room;
    panel.classList.toggle("sp-crowded", crowded);
    setLabels(crowded);
  }
  // The footer's cap while the view is open: all but what the listing keeps (the CSS 45 % is for the footer alone).
  function capFoot() {
    const foot = panel && panel.parentElement, pane = document.getElementById("sassPane");
    if (!foot || !pane || foot.id !== "sassFoot") return;
    const cs = getComputedStyle(pane);
    const inner = pane.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    const note = noteH();
    const rest = scroller ? foot.scrollHeight + (foot.offsetHeight - foot.clientHeight) - scroller.offsetHeight - note
      : 0;
    const least = Math.min(inner, Math.ceil(rest + (keepsWords() ? MSG_PX : 0) + 1));
    const keep = listingKeep(pane);
    const v = keep == null ? "" : Math.min(inner, Math.max(least, Math.floor(inner - keep)) + note) + "px";
    if (foot.style.maxHeight !== v) foot.style.maxHeight = v;
  }
  const factsAct = () => NARROW_ON && !!(facts && facts.querySelector("button"));
  const keepsWords = () => factsAct() || (MSG_KEPT && MSG_PX > 0);
  function factsLines(room) {
    const cs = getComputedStyle(facts), pad = parseFloat(cs.paddingTop) || 0, lh = parseFloat(cs.lineHeight) || 0;
    const n = lh > 0 ? Math.floor((room - pad) / lh) : 0;
    return n > 0 ? Math.ceil(pad + n * lh) : 0;
  }
  function drawingRoom() {
    const own = NARROW_ON && !USER_H ? Math.max(1, MSG_PX) : Math.max(FIT_MIN, Math.round(HGT));
    if (!panel || !scroller) return own;
    const foot = panel.parentElement, pane = document.getElementById("sassPane");
    if (!foot || !pane) return own;
    fitChrome(pane);
    capFoot();
    const mh = getComputedStyle(foot).maxHeight, note = noteH();
    let max = Infinity;
    if (mh.endsWith("%")) {
      const cs = getComputedStyle(pane);
      max = (pane.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom)) * parseFloat(mh) / 100;
    } else if (parseFloat(mh) > 0) max = parseFloat(mh) - note;      // capFoot's cap holds the note's line too
    if (Number.isFinite(max)) {
      const rest = foot.scrollHeight + (foot.offsetHeight - foot.clientHeight) - scroller.offsetHeight - note;
      const grid = document.getElementById("livebar")?.classList.contains("lv-all");
      const floor = grid ? FIT_MIN : keepsWords() ? MSG_PX : 0;
      const room = Math.max(floor, Math.floor(max - rest - 1));
      return !floor && room < own && NARROW_ON && !USER_H ? factsLines(room) : Math.min(room, own);
    }
    return own;
  }
  // Off a phone the drawing never scrolls sideways: its px per user unit is the text size's
  // (chromeScale), or less where the pane is narrower than the layout's width, so a narrow pane gets a smaller and
  // shorter drawing and its box leaves the listing more rows. A long lane label (labMore) widens the layout, so it
  // shrinks too. A phone stops shrinking at the readable floor and scrolls (onPhone).
  function fitK(compact, Wpx) {
    const k = chromeScale(), w = Wpx != null ? Wpx : svgWidth();
    const fit = w > 0 ? Math.min(k, w / needWidth(compact, labMore, RS_ON)) : k;
    return onPhone() ? Math.max(fit, floorK()) : fit;
  }
  // The readable floor: the drawing scales down for a narrow pane only
  // while its smallest text stays TEXT_MIN_PX on screen. Its smallest reading text is TEXT_MIN_UNITS user units
  // (sasspipe.css: the info marks, the scoreboard digits, a narrow card's opcode; the 7 and 7.5-unit badges are
  // glyphs). A text size the person chose below that (chromeScale) is theirs, so the floor never passes it.
  const floorK = () => Math.min(chromeScale(), TEXT_MIN_PX / TEXT_MIN_UNITS);
  // A pane too narrow for the whole layout at that floor draws it without RESULTS, its rightmost box.
  // One too narrow even for that shows one line of the anchored row's facts instead of the drawing; the view stays
  // open, and the drawing comes back once the pane is wide enough. Auto would draw compact there.
  // A two-pixel dead band avoids alternating states at fractional splitter widths.
  const fitsAt = (Wpx, rs, was) => Wpx >= needWidth(MODE !== "full", labMore, rs) * floorK() + (was ? 0 : 2) - 1e-9;
  // A phone (Panes' one-pane layout) has no wider pane to give, and there the facts line shows far too little.
  // So a phone keeps the whole drawing at the readable floor, and where that is wider than the
  // pane its box scrolls sideways, which the rule above forbids everywhere else.
  // The test is Panes' own (panes.js MOBILE_MQ), not the body.ks-mobile class that Panes sets from it a tick later:
  // a window that crosses the width repaints on its resize, which can come before that tick, and nothing would
  // paint again once the class is on. Crossing it repaints in any case (wirePanel).
  const PHONE_MQ = typeof window.matchMedia === "function" ? window.matchMedia("(max-width: 700px)") : null;
  const onPhone = () => !!(PHONE_MQ && PHONE_MQ.matches);
  const tooNarrow = (Wpx) => {
    RS_ON = onPhone() || fitsAt(Wpx, true, RS_ON);
    return !onPhone() && !fitsAt(Wpx, false, !NARROW_ON);
  };
  // A drawing wider than its box opens on ISSUE, where the anchored row is at its issue cycle, with COLLECTOR and
  // EXECUTE after it and COMING UP one swipe back. ISSUE starts just clear of the box's faded left edge, which says
  // there is more that way (sasspipe.css .sp-more-l). It is placed once, when a wide drawing first shows, so the
  // part a person swiped to holds from row to row and from cycle to cycle. What drops the box's scroll makes the
  // next wide drawing open anew: a message, the facts view, and a paint that finds the drawing no wider than its
  // box (PLACED). Two things keep the box's scroll, so the drawing comes back where it was left: the view turned
  // off and on (Chromium gives a hidden box its scroll back), and the timeline of an arch with no catalog, which
  // is as wide as the drawing.
  const EDGE_FADE_PX = 28;
  let PLACED = false;
  function openOnIssue(L, ke) {
    const wide = scroller.scrollWidth > scroller.clientWidth + 1;
    if (wide && !PLACED) { scroller.scrollLeft = Math.max(0, Math.round(L.x.iss * ke) - EDGE_FADE_PX); edges(); }
    PLACED = wide;
  }
  // The rows' caption, as the drawing's hover gives it: the row and its text, then its issue cycle and pipe.
  function factsLine(m, i, T) {
    return rowCaption(m, i, T).map((l) => l.trim().replace(/\s+/g, " ")).join(" · ");
  }
  // Fills the facts view with the caption `text` of a row of the model `m` and shows it in the drawing's place (or
  // hides it), and returns its height.
  function showFacts(text, m) {
    if (!facts) return 0;
    if (text == null) {
      if (!facts.hidden) { facts.hidden = true; svg.style.display = ""; }
      return 0;
    }
    const max = document.querySelector("#sassPane .pane-winmax");
    markShort();                               // the pane's height now, so the first frame is the final one
    const maxed = !!(max && max.getAttribute("aria-pressed") === "true");
    const can = !!(max && max.getClientRects().length && !maxed && !(panel && panel.classList.contains("sp-short")));
    const kind = maxed ? "" : can ? "go" : "w";
    if (facts.__kind !== kind) {
      const had = facts.contains(document.activeElement);
      facts.innerHTML = `<span class="sp-facts-t"></span>` + (kind === "go"
        ? `<button type="button" class="sp-btn sp-facts-go">${esc(NARROW_WORDS)}</button>`
        : kind === "w" ? `<span class="sp-facts-w">${esc(NARROW_WORDS)}</span>` : "");
      facts.__kind = kind;
      const w = facts.querySelector(".sp-facts-go, .sp-facts-w");
      if (w) Object.assign(w.style, { display: "block", width: "fit-content", maxWidth: "100%", boxSizing: "border-box",
                                      marginTop: "2px" }, kind === "go" ? { font: "inherit", padding: "0 5px" }
                                                                          : { color: "var(--muted)", fontStyle: "italic" });
      if (had && kind === "go") w.focus();
    }
    const t = facts.querySelector(".sp-facts-t");
    if (t.textContent !== text) t.textContent = text;
    facts.hidden = false;
    svg.style.display = "none";
    holdFactsHeight(t, m);
    return Math.ceil(facts.getBoundingClientRect().height);
  }
  // The box takes the facts' height, and the facts follow the anchored row, which follows the pointer even while a
  // pin holds. So the caption holds one height for the whole model: that of its tallest caption at this width and
  // font, measured before the first one shows, up to two lines, the facts view's budget (test_sasspipe_default_ui.py
  // _narrow_line). A hover then never moves the footer or the listing above it (one caption of two lines
  // among captions of one moved them 16 px), except onto or off a caption of more lines in a very narrow pane,
  // which takes its own height.
  let FACTS_HOLD = { key: null, m: null, px: 0 };
  function holdFactsHeight(t, m) {
    if (t.style.display !== "block") t.style.display = "block";
    const cs = getComputedStyle(t), key = svgWidth() + "|" + cs.font + "|" + cs.letterSpacing;
    const most = 2 * (parseFloat(cs.lineHeight) || 0);
    if (FACTS_HOLD.key !== key || FACTS_HOLD.m !== m) {
      t.style.minHeight = "";
      FACTS_HOLD = { key, m, px: m ? Math.min(most, tallestCaptionPx(t, m)) : 0 };
    }
    // the caption is as tall as its lines, or as the height held, so one the measure missed still shows whole and
    // raises the hold, up to two lines
    FACTS_HOLD.px = Math.max(FACTS_HOLD.px, Math.min(most, t.getBoundingClientRect().height));
    const v = FACTS_HOLD.px + "px";
    if (t.style.minHeight !== v) t.style.minHeight = v;
  }
  // The height of the model's tallest caption at t's width: its few longest captions (by length, found once per
  // model), each laid out in a hidden copy of t, which is gone before the frame paints.
  function tallestCaptionPx(t, m) {
    if (!m.longCaptions) {
      const caps = [];
      for (let i = 0; i < m.R.n; i++) caps.push(factsLine(m, i, m.R.t[i] >= 0 ? m.R.t[i] : null));
      m.longCaptions = caps.sort((a, b) => b.length - a.length).slice(0, 3);
    }
    const probe = t.cloneNode(false);
    probe.setAttribute("aria-hidden", "true");
    Object.assign(probe.style, { position: "absolute", visibility: "hidden", minHeight: "",
                                 width: t.getBoundingClientRect().width + "px" });
    t.parentNode.appendChild(probe);
    let px = 0;
    for (const s of m.longCaptions) {
      probe.textContent = s;
      px = Math.max(px, probe.getBoundingClientRect().height);
    }
    probe.remove();
    return px;
  }
  // A box nobody resized holds its drawing exactly, at the drawing's scale: the full drawing in
  // Full, the compact one in Compact and Auto (Auto then draws compact, and full once the box is dragged taller).
  const defaultH = () => {
    const c = MODE !== "full";
    if (NARROW_ON) return Math.min(H_MAX, MSG_PX);
    if (MSG_PX && !hasDrawing) return Math.min(H_MAX, Math.max(FIT_MIN, MSG_PX));
    return Math.min(H_MAX, Math.max(FIT_MIN, MSG_PX, Math.ceil((c ? COMPACT_H : LAYOUT_H) * fitK(c))));
  };
  const hMin = () => Math.min(H_MIN, defaultH());
  function headLine() {
    if (!head) return 0;
    const lh = parseFloat(getComputedStyle(head).lineHeight);
    return Math.ceil(Math.max(head.__play ? head.__play.offsetHeight : 0, Number.isFinite(lh) ? lh : 0)) + 4;
  }
  function wantsCompact(width, scale, box) {
    if (MODE !== "auto") return MODE === "compact";
    if (width / scale < needWidth(false, labMore)) return true;
    if (!USER_H) return true;
    const need = Math.ceil(LAYOUT_H * scale);
    return COMPACT ? box < need + SWITCH_HYST + headLine() : box < need;
  }
  function markShort() {
    const pane = document.getElementById("sassPane");
    const short = !!pane && pane.clientHeight < SHORT_PANE;
    if (pane && pane.classList.contains("sp-short-pane") !== short) {
      pane.classList.toggle("sp-short-pane", short);
      window.SassFlow?.fitBar?.();
    }
    if (!panel) return false;
    const flipped = panel.classList.contains("sp-short") !== short;
    panel.classList.toggle("sp-short", short);
    return flipped;
  }

  /**
   * Fits the SASS footer and panel box dimensions to the pane and current layout mode.
   * @returns {void}
   */
  function fitFoot() {
    if (!ON || !panel || !scroller) return;
    if (!USER_H) { HGT = defaultH(); onHeightChange(HGT, USER_H); }
    const flipped = markShort();
    let room = drawingRoom();
    const short = DRAWS && room <= 0;
    if (shortNote && shortNote.hidden === short) {
      shortNote.hidden = !short;
      room = drawingRoom();
    }
    const v = room + "px";
    // An explicit height makes every drag visible even when compact content is shorter.
    if (scroller.style.height !== v) scroller.style.height = v;
    if (scroller.style.maxHeight !== v) scroller.style.maxHeight = v;
    // A box given no room (a short pane's facts) shows nothing, so it is no Tab stop either.
    if (scroller.inert !== (room <= 0)) scroller.inert = room <= 0;
    const grip = panel.querySelector(".sp-grip");
    const lo = Math.round(hMin());
    if (USER_H && HGT < lo) { HGT = lo; onHeightChange(HGT, USER_H); }
    grip.setAttribute("aria-valuemin", String(lo));
    grip.setAttribute("aria-valuenow", String(clamp(Math.round(HGT), lo, H_MAX)));
    if (flipped || room !== PAINT_BOX || wantsCompact(svgWidth(), chromeScale(), room) !== COMPACT) schedulePaint();
  }
  function scheduleFit() {
    if (FIT_RAF || !ON) return;
    FIT_RAF = requestAnimationFrame(() => { FIT_RAF = 0; fitFoot(); });
  }

  function idxElsFor(key) {
    if (!panel) return [];
    const touches = (n) => n && n.nodeType === 1 && ((n.matches && n.matches("[data-idx]")) || !!(n.querySelector && n.querySelector("[data-idx]")));
    const stale = (recs) => recs.some(r => r.type === "attributes"
      || [...r.addedNodes].some(touches) || [...r.removedNodes].some(touches));
    if (idxObs && idxRoot !== panel) { idxObs.disconnect(); idxObs = null; idxRoot = null; idxMap = null; }
    if (!idxObs && typeof MutationObserver === "function") {
      idxObs = new MutationObserver((recs) => { if (idxMap && stale(recs)) idxMap = null; });
      idxObs.observe(panel, { childList: true, subtree: true, attributes: true, attributeFilter: ["data-idx"] });
      idxRoot = panel;
    }
    if (idxObs && idxMap && stale(idxObs.takeRecords())) idxMap = null;
    if (!idxMap || !idxObs) {
      idxMap = new Map();
      panel.querySelectorAll("[data-idx]").forEach(el => {
        const k = +el.dataset.idx;
        if (!Number.isFinite(k)) return;
        let a = idxMap.get(k);
        if (!a) idxMap.set(k, (a = []));
        a.push(el);
      });
    }
    return idxMap.get(+key) || [];
  }
  function paintCross() {
    if (!panel) return;
    for (const el of xLitEls) el.classList.remove("sp-x");
    xLitEls = [];
    if (XK != null) {
      for (const el of idxElsFor(XK)) { el.classList.add("sp-x"); xLitEls.push(el); }
    }
  }
  function crossHl(key) {
    if (key === XK) return;
    XK = key;
    if (key == null) {
      if (window.KHoverIntent && KHoverIntent.drop) KHoverIntent.drop("sasspipe");
      paintCross();
      return;
    }
    if (!window.KHoverIntent || !KHoverIntent.pass || KHoverIntent.pass("sasspipe:" + key, paintCross, "sasspipe")) paintCross();
  }
  const pinHeld = () => !!(window.Panes && Panes.pinActive && Panes.pinActive());
  function resetPipeHover() {
    playApi.clearHl();
    if (XK != null) { XK = null; paintCross(); }
  }
  if (window.Panes && Panes.onHoverReset) Panes.onHoverReset(resetPipeHover);

  function readHeight() {
    USER_H = lsGet() != null;
    HGT = USER_H ? clamp(lsGet(), hMin(), H_MAX) : defaultH();
    onHeightChange(HGT, USER_H);
  }

  /**
   * Paints the pipeline panel while preserving focus on any active info dot.
   * @returns {void}
   */
  function paint() {
    const a = document.activeElement;
    const dot = svg && a && svg.contains(a) && a.classList.contains("sp-info") ? a.getAttribute("aria-label") : null;
    paintOnce();
    if (dot == null || (document.activeElement === a && a.getClientRects().length)) return;
    const same = [...svg.querySelectorAll(".sp-info")].find((g) => g.getAttribute("aria-label") === dot && g.getClientRects().length);
    if (same) same.focus({ preventScroll: true }); else KFocus.rest(panel);
  }
  function paintOnce() {
    if (!ON || !panel) return;
    panel.classList.toggle("sp-unpatched", window.SassFlow?.bare?.() === "unpatched");
    window.SassPipe.syncView();
    let NARROW = null, NARROW_M = null;
    {
      const e0 = entry(), m0 = messageOf(e0);
      const idle = !m0 && view.T == null && !(e0 && e0.st === "ok" && view.idx != null);
      if (!m0 && !idle && e0 && e0.st === "ok" && view.idx != null && view.T != null) {
        const mm = model(e0);
        if (mm.R.catalog) {
          labMore = laneLabW(mm) - LAB_MIN;
          if (tooNarrow(svgWidth())) { NARROW = factsLine(mm, view.idx, view.T); NARROW_M = mm; }
        }
      }
      NARROW_ON = NARROW != null;
      const fh = showFacts(NARROW, NARROW_M);
      const text = m0 ? m0.text : idle ? IDLE_WORDS : null;
      DRAWS = text == null && !NARROW_ON;
      MSG_KEPT = !!m0;
      if (DRAWS) hasDrawing = true;
      MSG_PX = NARROW_ON ? fh : text != null ? Math.ceil((msgRows(text) * MSG_LH + 32) * chromeScale()) : 0;
    }
    if (!USER_H) { HGT = defaultH(); onHeightChange(HGT, USER_H); }
    const Wpx = svgWidth(), k = chromeScale();
    const box = PAINT_BOX = drawingRoom();
    COMPACT = wantsCompact(Wpx, k, box);
    panel.classList.toggle("sp-compact", COMPACT);
    const lay = COMPACT ? "compact" : "full";
    if (panel.dataset.layout !== lay) panel.dataset.layout = lay;   // set on a change only: tests count its changes
    const need = COMPACT ? COMPACT_H : LAYOUT_H;
    let ke, W, H, Hpx;
    const dims = () => {
      ke = fitK(COMPACT, Wpx);
      W = Math.max(Math.floor(Wpx / ke), needWidth(COMPACT, labMore, RS_ON));
      Hpx = Math.max(MSG_PX || Math.ceil(need * ke), box);
      H = Math.floor(Hpx / ke);
    };
    dims();
    const size = () => {
      // a phone's drawing may be wider than its box, which then scrolls sideways (onPhone)
      const whole = Math.round(W * ke), Wdraw = onPhone() ? whole : Math.min(Wpx, whole);
      const flow = Wdraw > Wpx ? "auto" : "hidden";
      if (scroller.style.overflowX !== flow) scroller.style.overflowX = flow;
      svg.style.height = Hpx + "px";
      svg.style.width = Wdraw + "px";
      svg.setAttribute("width", Wdraw);
      svg.setAttribute("height", Hpx);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    };
    size();
    edges();
    const e = entry();
    if (e !== lastEntry) { lastEntry = e; FRAME_SIG = ""; }
    if (playApi.getPlaying() && e !== playApi.getPlayEntry()) playApi.stopPlay();
    if (e && e.st === "ok" && view.idx != null && view.T == null && view.idx < e.res.n && e.res.t[view.idx] >= 0)
      view.T = view.anchorT = e.res.t[view.idx];
    const msg = messageOf(e);
    if (!msg || msg.kind !== "wait") { WAIT0 = { key: null, at: 0 }; stopWaitAria(); }
    if (msg) { paintHead(null, null); paintMessage(Math.floor(Hpx / k), msg); return; }
    const m = model(e);
    if (view.T == null) {
      paintHead(m, null);
      paintMessage(Math.floor(Hpx / k), { text: IDLE_WORDS, kind: "idle" });
      return;
    }
    if (svg.getAttribute("aria-label") !== SVG_LABEL) svg.setAttribute("aria-label", SVG_LABEL);
    const S = scene(m, view.T);
    paintHead(m, S);
    if (!m.R.catalog) { paintTimeline(m, S, W, H); return; }
    // the facts view stands in for the drawing, which opens anew when it comes back
    if (NARROW != null) { PLACED = false; paintRecent(S); STATE = S; return; }
    const more = laneLabW(m) - LAB_MIN;
    if (more !== labMore) { labMore = more; dims(); size(); scheduleFit(); }
    const L = layout(W, H, COMPACT, more, RS_ON);
    const sig = [W, H, COMPACT, L.on.join(","), m.R.arch, m.R.law_sha, !!m.R.bank, !!m.fill, m.anyHalf].join("|");
    if (sig !== FRAME_SIG || !frame() || frame().kind !== "full") { buildFrame(m, L, W, H); FRAME_SIG = sig; }
    update(m, S, L);
    openOnIssue(L, ke);
    paintRecent(S);
    STATE = S;
  }
  function paintRecent(S) {
    for (const el of recentLitEls) el.classList.remove("sp-recent");
    recentLitEls = [];
    const row = S.issue != null ? S.issue : S.prev;
    if (KS.get(window.SassPipePanel.RECENT_SETTING) && row != null) {
      for (const el of idxElsFor(row)) { el.classList.add("sp-recent"); recentLitEls.push(el); }
    }
    if (facts && !facts.hidden && KS.get(window.SassPipePanel.RECENT_SETTING) && view.idx === row) {
      facts.classList.add("sp-recent");
      if (!recentLitEls.includes(facts)) recentLitEls.push(facts);
    }
  }

  function messageOf(e) {
    const c = current();
    if (!c) return { text: BARE_WORDS[window.SassFlow?.bare?.()] || "", kind: "idle" };
    const cp = window.SassPipeApi.getCaps();
    if (cp && cp.available === false)
      return { text: "SM Latency Model unavailable: " + (cp.why || cp.unavailable_why || "this serve has no pipeline model"), kind: "err" };
    if (!e || e.st === "wait") return { text: WAIT_WORDS, kind: "wait", at: waitSince(e) };
    if (e.st === "err" && Panes.preview() && KPreview.refused(e.err)) return { text: KPreview.QUIET, kind: "idle" };
    if (e.st === "err") return { text: "Model unavailable: " + ((e.err && e.err.error) || "no answer") +
      (e.err && e.err.hint ? " — " + e.err.hint : ""), kind: "err" };
    return null;
  }
  function stopWaitAria() { if (waitAria) { waitAria(); waitAria = null; } }
  function waitSince(e) {
    const k = listingKey(), now = performance.now();
    if (WAIT0.key !== k) WAIT0 = { key: k, at: now };
    return Math.min(WAIT0.at, e && e.st === "wait" && e.at ? e.at : now);
  }
  function wrapWords(s, n) {
    const out = [];
    let rest = String(s);
    while (rest.length > n) {
      const cut = rest.lastIndexOf(" ", n);
      const at = cut > 0 ? cut + 1 : n;
      out.push(rest.slice(0, at));
      rest = rest.slice(at);
    }
    if (rest) out.push(rest);
    return out;
  }
  const msgRows = (text) => Math.max(1, msgLines(text).length);
  function msgLines(text) {
    const k = chromeScale(), W = Math.max(1, Math.floor(Math.max(1, svgWidth()) / k));
    return wrapWords(text, Math.max(8, Math.floor((W - 32) / (MSG_FS * 0.6))));
  }
  function paintMessage(H, msg) {
    stopWaitAria();
    setFrame(null); FRAME_SIG = "";
    PLACED = false;                            // a message is as wide as its box, so the drawing after it opens anew
    const k = chromeScale(), Wpx = Math.max(1, svgWidth()), W = Math.max(1, Math.floor(Wpx / k));
    const lines = msgLines(msg.text);
    H = Math.max(H, msgRows(msg.text) * MSG_LH + 32);
    svg.style.width = Wpx + "px";
    svg.style.height = Math.ceil(H * k) + "px";
    svg.setAttribute("width", Wpx);
    svg.setAttribute("height", Math.ceil(H * k));
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    edges();
    svg.textContent = "";
    svg.setAttribute("aria-label", msg.text || SVG_LABEL);
    const g = mk("g", { class: "sp-msg sp-msg-" + msg.kind }, svg);
    mk("rect", { x: 8.5, y: 8.5, width: Math.max(0, W - 17), height: Math.max(0, H - 17), rx: 8, class: "sp-msg-box" }, g);
    if (msg.kind === "wait") {
      const tw = (WAIT_WORDS.length + 10) * MSG_FS * 0.6, x0 = Math.max(12, Math.round(W / 2 - (tw + 20) / 2));
      const box = mk("foreignObject", {x: x0, y: H / 2 - 10, width: Math.max(0, W - x0 - 12), height: 28}, g);
      const line = document.createElementNS("http://www.w3.org/1999/xhtml", "div");
      line.className = "sp-msg-t";
      line.innerHTML = KElapsed.wait(WAIT_WORDS, msg.at, {clockClass: "sp-msg-s"});
      box.appendChild(line);
      const label = () => svg.setAttribute("aria-label", line.textContent);
      label();
      waitAria = KElapsed.subscribe(label);
      STATE = null;
      return;
    }
    const t = txt(g, W / 2, 0, "", "sp-msg-t", { "text-anchor": "middle" });
    const y0 = H / 2 + 4 - (lines.length - 1) * MSG_LH / 2;
    lines.forEach((l, n) => { const sp = mk("tspan", { x: W / 2, y: y0 + n * MSG_LH }, t); sp.textContent = l; });
    STATE = null;
  }

  function memHtml() {
    const opts = MEM_PRESETS.map((p) =>
      `<button type="button" class="sp-mem-opt" role="menuitem" data-act="memset" data-mc="${p.cy}">` +
      `<span>${esc(p.label)}</span><b>${p.cy}</b></button>`).join("");
    return `<span class="sp-mem">` +
      `<label class="sp-mem-l" for="sassPipeMem" data-kstip="${esc(MEM_TIP)}" data-tip="help">global load</label>` +
      `<input id="sassPipeMem" class="sp-mem-in" type="text" inputmode="numeric" autocomplete="off" data-setting="${MEM_SETTING}" ` +
      `spellcheck="false" aria-label="global load cycles" data-kstip="${esc(MEM_TIP)}" data-tip="help">` +
      `<span class="sp-mem-u" aria-hidden="true">cy</span>` +
      `<button type="button" class="sp-btn sp-mem-pre" data-act="mempre" aria-haspopup="menu" aria-expanded="false" ` +
      `aria-label="global load presets" data-kstip="Presets: write a typical value into the box" data-tip="help">▾</button>` +
      `<span class="sp-mem-menu" role="menu" aria-label="global load presets" popover="manual" hidden>${opts}</span></span>`;
  }
  const memInput = () => (head ? head.querySelector(".sp-mem-in") : null);
  const memMenuEl = () => (head ? head.querySelector(".sp-mem-menu") : null);
  const memMenuOpen = () => MEMOPEN;
  function memMenu(open) {
    const mm = memMenuEl(), b = head && head.querySelector(".sp-mem-pre");
    if (!mm || !b) return;
    MEMOPEN = !!open;
    if (mm.showPopover) {
      if (mm.matches(":popover-open") && !open) mm.hidePopover();
      mm.hidden = !open;
      if (open && !mm.matches(":popover-open")) mm.showPopover();
    } else mm.hidden = !open;
    b.setAttribute("aria-expanded", String(!!open));
    if (open) {
      const want = memWanted();
      mm.querySelectorAll(".sp-mem-opt").forEach((o) =>
        o.setAttribute("aria-checked", String(+o.dataset.mc === want)));
      if (window.Panes && Panes.placePop) Panes.placePop(b, mm, { align: "end", gap: 3 });
    }
  }
  // The box always shows a number (the default muted), so the hover says how to get back to it, not "empty box".
  const memDefaultTip = () => MEM_TIP + "\n\nDefault: " + MEM_DEFAULT + " cy, the Default Estimate, between an L2 hit " +
    "and DRAM. Empty the box to go back to it.";
  function memBadWords(s) {
    return `Not used: ${JSON.stringify(s)} is not a whole number of cycles, 1..${MEM_MAX}; ` +
      `the model keeps ${memWanted()} cycles.`;   // the default's line below says how to empty it
  }
  function paintMem() {
    const inp = memInput();
    if (!inp) return;
    const t = (MEM_BAD != null ? memBadWords(MEM_BAD) + "\n\n" : "") + memDefaultTip();
    for (const el of [inp, head.querySelector(".sp-mem-l")])
      if (el && el.getAttribute("data-kstip") !== t) el.setAttribute("data-kstip", t);
    inp.classList.toggle("sp-mem-dflt", memChosen() == null);
    if (document.activeElement === inp) return;            // never rewrite what is being typed
    MEM_BAD = null;
    const s = String(memWanted());
    if (inp.value !== s) inp.value = s;
    inp.classList.remove("sp-bad");
    inp.removeAttribute("aria-invalid");
  }
  function memCommit(final) {
    clearTimeout(memTimer); memTimer = 0;
    const inp = memInput();
    if (!inp) return;
    const s = inp.value.trim();
    const n = /^\d{1,5}$/.test(s) ? +s : NaN;
    // leaving the default, however written, stores nothing (a stored number, 500 included, is kept as it is);
    // the repaint clears a rejected entry's hover, which an unfocused repaint has already restored to the default
    if (memChosen() == null && n === MEM_DEFAULT) {
      MEM_BAD = null; inp.classList.remove("sp-bad"); inp.removeAttribute("aria-invalid"); paintMem();
      return;
    }
    const ok = s === "" || memOk(n);
    inp.classList.toggle("sp-bad", !ok);
    if (ok) inp.removeAttribute("aria-invalid"); else inp.setAttribute("aria-invalid", "true");
    MEM_BAD = ok ? null : s;
    if (ok) memSet(s === "" ? 0 : n);
    else paintMem();
  }
  function memSet(v) {
    if (!(v === 0 || memOk(v)) || !KS || !KS.set) return;
    if (KS.get(MEM_SETTING) === v) { paintMem(); return; }
    KS.set(MEM_SETTING, v);
  }
  function memKey(e) {
    if (e.key === "Escape" && memMenuOpen()) {
      memMenu(false);
      const b = head.querySelector(".sp-mem-pre");
      if (b) b.focus();
      e.preventDefault(); e.stopPropagation();
    } else if (e.key === "Enter" && e.target === memInput()) {
      memCommit(false); e.preventDefault();
    } else if ((e.key === "ArrowDown" || e.key === "ArrowUp") && e.target.matches(".sp-mem-opt")) {
      const opts = [...memMenuEl().querySelectorAll(".sp-mem-opt")], n = opts.length;
      opts[(opts.indexOf(e.target) + (e.key === "ArrowDown" ? 1 : n - 1)) % n].focus();
      e.preventDefault(); e.stopPropagation();
    }
  }
  function wireMem() {
    const inp = memInput();
    if (!inp) return;
    inp.addEventListener("input", () => {
      clearTimeout(memTimer);
      memTimer = setTimeout(() => memCommit(false), 600);
    });
    inp.addEventListener("change", () => memCommit(false));
    inp.addEventListener("blur", () => memCommit(true));
    document.addEventListener("pointerdown", (e) => {
      if (memMenuOpen() && !(e.target && e.target.closest && e.target.closest(".sp-mem"))) memMenu(false);
    }, true);
    const grp = head.querySelector(".sp-mem");
    if (grp) grp.addEventListener("focusout", (e) => {
      const to = e.relatedTarget;
      if (memMenuOpen() && to && !grp.contains(to)) memMenu(false);
    });
  }
  function onMem() {
    playApi.stopPlay();
    paintMem();
    if (!ON) return;
    HEAD_HOLD = listingKey();
    scheduleFetch();
    schedulePaint();
  }

  function paintHead(m, S) {
    if (!head) return;
    if (!head.__info) {
      // Built once so stepping and playback keep keyboard focus.
      head.innerHTML = `<span class="sp-hinfo"></span><span class="sp-ctl">` +
        `<span class="sp-step" role="group" aria-label="cycle">` +
        `<button type="button" class="sp-btn sp-stepbtn" data-act="prev" data-key-repeats data-kstip="One cycle back (←; Shift: the previous issue)" data-tip="help" aria-label="previous cycle" aria-keyshortcuts="ArrowLeft Shift+ArrowLeft">${GLYPH.prev}${playApi.stepWord("cycle", "slower")}</button>` +
        `<button type="button" class="sp-btn sp-stepbtn sp-play" data-act="play" data-state="paused" data-speed="1" data-tip="help" aria-label="play" aria-keyshortcuts="Space"></button>` +
        `<button type="button" class="sp-btn sp-stepbtn" data-act="next" data-key-repeats data-kstip="One cycle on (→; Shift: the next issue)" data-tip="help" aria-label="next cycle" aria-keyshortcuts="ArrowRight Shift+ArrowRight">${playApi.stepWord("cycle", "faster")}${GLYPH.next}</button>` +
        `</span><span class="sp-ctl-r">` +
        `<button type="button" class="sp-btn" data-act="home" data-kstip="Back to the hovered row's issue cycle (Home)" data-tip="help" aria-label="back to the row" aria-keyshortcuts="Home">⌂</button>` +
        `<button type="button" class="sp-btn sp-lock" data-act="lock" aria-pressed="false" data-not-setting="holds the shown cycle for this row" data-tip="help" aria-keyshortcuts="L"></button>` +
        `<select class="sp-layout-mode" aria-label="Pipeline layout" data-setting="${LAYOUT_SETTING}" data-kstip="Auto goes compact (no predicates or reuse cache) when the full diagram does not fit" data-tip="help">` +
        `<option value="auto">Auto view</option><option value="compact">Compact</option><option value="full">Full diagram</option></select>` +
        memHtml() +
        `<button type="button" class="sp-btn sp-hides" data-act="hides" aria-pressed="false" data-setting="${HIDES_SETTING}" data-kstip="${esc(HIDES_TIP)}" data-tip="help">stall hides</button>` +
        `<button type="button" class="sp-btn sp-modeltoggle" data-act="model" aria-expanded="false" aria-controls="sassPipeModel">Keys ▾</button>` +
        `</span></span><div class="sp-modelbody" id="sassPipeModel" hidden><div class="sp-modellegend"></div></div>`;
      head.__info = head.querySelector(".sp-hinfo");
      head.__play = head.querySelector(".sp-play");
      head.__lock = head.querySelector(".sp-lock");
      head.__hides = head.querySelector(".sp-hides");
      head.__prev = head.querySelector('.sp-stepbtn[data-act="prev"]');
      head.__next = head.querySelector('.sp-stepbtn[data-act="next"]');
      for (const el of head.querySelectorAll(".sp-layout-mode, #sassPipeMem")) el.style.fontSize = "var(--control-font-size)";
      wireMem();
    }
    head.querySelector(".sp-layout-mode").value = MODE;
    paintMem();
    playApi.paintPlay();
    const hon = hidesWanted(), hf = `<span class="sp-cb" aria-hidden="true">${hon ? GLYPH.check : ""}</span>` +
      `stall hides <b class="sp-onoff" data-alt="${hon ? "off" : "on"}">${hon ? "on" : "off"}</b>`;
    head.__hides.setAttribute("aria-pressed", String(hon));
    if (head.__hides.__face !== hf) { head.__hides.innerHTML = hf; head.__hides.__face = hf; }
    const hk = arch() + "|" + law(), e = m ? null : entry();
    if (!m && (!e || e.st === "wait") && HEAD_HOLD != null && HEAD_HOLD === listingKey()) { paintLock(); return; }
    HEAD_HOLD = null;
    const carry = !m && (!e || e.st === "wait") && HEAD_LAST.key === hk ? HEAD_LAST : null;
    const R = m ? m.R : carry && carry.R;
    if (m && m.R) HEAD_LAST = { key: hk, R: { calibration: m.R.calibration, arch: m.R.arch,
                                              warning: m.R.warning, catalog: m.R.catalog } };
    const parts = [];
    parts.push(`<span class="sp-title">SM Latency Model (1 Warp)</span>`);
    if (m && S) {
      const i = S.issue;
      const ref = i != null ? i : S.prev, mark = tMark(m, ref);
      const cyc = `<span class="sp-cyc${mark ? " sp-cyc-soft" : ""}" data-kstip="${esc(cycWords(m, ref, S.T))}" ` +
        `data-tip="help">cycle <b>${S.T}</b></span>`;
      const rowp = i != null
        ? `<span class="sp-row${m.R.flags[i] & F_UNREACHABLE ? " sp-unreach" : ""}">row <b>${rowNo(i)}</b> · <b class="sp-op" style="--u:${colOf(m, i)}">${esc(opName(m, i))}</b></span>`
        : `<span class="sp-row sp-idle">no issue` + (S.next != null ? ` · next ${esc(rowNo(S.next))} in ${m.R.t[S.next] - S.T}` : "") + `</span>`;
      const stepped = view.anchorT != null && S.T !== view.anchorT;
      parts.push(cyc, `<span class="sp-where">${rowp}</span>`);
      if (m.anyNever == null) m.anyNever = Array.prototype.some.call(m.R.flags, (f) => !!(f & F_UNREACHABLE));
      if (m.anyNever) {
        const never = i != null && !!(m.R.flags[i] & F_UNREACHABLE);
        parts.push(`<span class="sp-never${never ? "" : " sp-off"}"${never ? ` data-kstip="${esc(window.SassPipeModel.neverWords(m))}"` : ""}>never runs</span>`);
      }
      if (stepped) parts.push(`<span class="sp-delta" data-kstip="Cycles from the hovered row's issue (Home returns)">` +
        `${sgn(S.T - view.anchorT)} from ${rowNo(view.idx)}</span>`);
    }
    if (R) {
      const cal = R.calibration === "measured", part = R.calibration === "partial";
      const near = (/Did you mean ([^?]*)\?/.exec(R.warning || "") || [])[1];
      const calTip = cal ? "" : part ? `${R.arch}: partly calibrated, so some units, rates and latencies are estimates`
        : `${R.arch}: no timing law, so ` + (R.catalog === false ? "units are unknown and latencies are estimates"
          : "units, rates and latencies are estimates") + (near ? `; build for ${near} to time it` : "");
      parts[0] = `<span class="sp-title"${calTip ? ` data-kstip="${esc(calTip)}" data-tip="help"` : ""}>SM Latency Model (1 Warp)</span>`;
      const ref = S && (S.issue != null ? S.issue : S.prev), mark = ref != null ? tMark(m, ref) : "";
      const confidence = part ? "Partly calibrated" : !cal ? "Not calibrated"
        : mark.includes("≥") ? "Lower bound" : mark.includes("~") ? "Estimated" : "";
      if (confidence) parts.push(`<span class="sp-confidence sp-confidence-warn" data-kstip="${esc(!cal ? calTip : ref != null ? tWords(m, ref).join(" ") : "")}" data-tip="help">${confidence}</span>`);
    }
    head.querySelector(".sp-modellegend").innerHTML = m ? legendHtml(m) : "";
    const html = parts.join("");
    if (head.__html !== html) { head.__info.innerHTML = html; head.__html = html; }
    paintLock();
  }
  function paintLock() {
    const lk = head && head.__lock;
    if (!lk) return;
    lk.setAttribute("aria-pressed", String(view.locked));
    tip(lk, view.locked ? "Held: hovering the listing does not move the view; click to follow again (L)"
      : "Follows the hovered row except while playing; click to hold the view (L)");
    lk.setAttribute("aria-label", view.locked ? "Follow the hovered row" : "Hold this row");
    const face = (window.KIcons ? KIcons.svg("pin", { size: 11 }) : "") +
      `<span class="sp-lockword" data-alt="${view.locked ? "follow" : "held"}">${view.locked ? "held" : "follow"}</span>`;
    if (lk.__face !== face) { lk.innerHTML = face; lk.__face = face; }
  }
  function legendHtml(m) {
    const { UCOL, SHORT } = window.SassPipeModel;
    const R = m.R;
    const ids = ["fmaheavy", "fma", "alu", "uniform", "xu", "lsu"];
    if (!m.usedUnits) {
      const used = new Set();
      for (let i = 0; i < m.n; i++) { const u = pipeId(m, i); if (u) used.add(u); }
      m.usedUnits = used;
    }
    for (const id of ["adu", "cbu", "tma", "fp64", "tensor", "tex", "misc", "control"]) if (m.usedUnits.has(id)) ids.push(id);
    const sw = ids.filter((id) => m.uix[id] != null).map((id) =>
      `<span class="sp-lg-u" style="--u:var(${UCOL[id]})" data-kstip="${esc(lawTip(unitLabel(m, id), R.units[m.uix[id]]))}" data-tip="help">${esc(SHORT[id])}</span>`).join("");
    const half = m.anyHalf
      ? `<span class="sp-lg-k sp-lg-half" data-kstip="Lanes 0-15 issue at +0 and lanes 16-31 at +1 on a 2-cycle unit" data-tip="help">half-warp</span>`
      : "";
    const fill = m.anyFill
      ? `<span class="sp-lg-k sp-lg-fill" data-kstip="${esc(FILL_WORDS)}" data-tip="help">fill</span>`
      : "";
    return `<span class="sp-legend">${sw}${half}${fill}` +
      `<span class="sp-lg-k sp-lg-ready" data-kstip="A result usable by a consumer in the same forwarding domain (a tick when usable across)" data-tip="help">ready</span>` +
      `<span class="sp-lg-k sp-lg-est" data-kstip="An estimated latency" data-tip="help">estimate</span>` +
      `<span class="sp-lg-k sp-lg-marks" data-kstip="${esc(MARKS_WORDS)}" data-tip="help">≥ ≤ ~ <span class="sp-lg-i" aria-hidden="true">i</span></span>` +
      `<span class="sp-lg-k sp-lg-rr" data-kstip="The read-barrier release: the sources are read and may be rewritten" data-tip="help">read rel.</span></span>`;
  }

  function paintTimeline(m, S, W, H) {
    setFrame({ kind: "timeline", chips: new Map() });
    FRAME_SIG = "";
    svg.textContent = "";
    const R = m.R, T = S.T;
    const g = mk("g", { class: "sp-tl" }, svg);
    mk("rect", { x: 6.5, y: 3.5, width: W - 13, height: H - 7, rx: 7, class: "sp-sec" }, g);
    txt(g, 14, 15, "ISSUE TIMELINE", "sp-sec-t");
    txt(g, W - 14, 15, fit(`${R.arch}: units and stages unknown`, W / 2, 9), "sp-sub", { "text-anchor": "end" });
    const span = 48, x0 = 20, x1 = W - 20, sc = (x1 - x0) / span, mid = H / 2;
    mk("path", { d: `M${x0} ${mid}H${x1}`, class: "sp-tl-axis" }, g);
    for (let c = -span / 2; c <= span / 2; c += 4) {
      const x = x0 + (c + span / 2) * sc;
      mk("path", { d: `M${x} ${mid - 3}v6`, class: "sp-tl-tick" }, g);
      txt(g, x, mid + 16, String(T + c), "sp-tl-n", { "text-anchor": "middle" });
    }
    mk("path", { d: `M${x0 + (span / 2) * sc} 24V${H - 14}`, class: "sp-tl-now" }, g);
    const lo = lowerBound(m.tOrd, T - span / 2), hi = lowerBound(m.tOrd, T + span / 2 + 1);
    for (let a = lo, n = 0; a < hi; a++, n++) {
      const i = m.ord[a], x = x0 + (R.t[i] - T + span / 2) * sc;
      const up = n % 2 === 0;
      const c = mk("g", { class: "sp-tl-row" + (i === S.issue ? " sp-on" : ""), "data-idx": i, "data-zone": "timeline" }, g);
      mk("circle", { cx: x, cy: mid, r: i === S.issue ? 4.5 : 3 }, c);
      mk("path", { d: `M${x} ${mid + (up ? -5 : 5)}V${mid + (up ? -22 : 22)}`, class: "sp-tl-stem" }, c);
      txt(c, x, mid + (up ? -26 : 34), opName(m, i), "sp-tl-op", { "text-anchor": "middle" });
      tip(c, rowTip(m, i, T));
    }
    STATE = S;
  }

  window.SassPipePanel = {
    bind, RECENT_SETTING: "sass.pipe.highlightLastIssued",
    mountChip, paintChip, ensurePanel, sizeChanged, sizeSettled, wirePanel,
    setLocked, closeView, fitFoot, scheduleFit, paintCross, crossHl, markShort,
    readHeight, paint, paintMem, onMem, paintHead, paintLock, stopWaitAria,
    resetOnDisable: () => {
      if (sizeTimer) { clearTimeout(sizeTimer); sizeTimer = 0; }
      if (panel) panel.classList.remove("sp-resized");
      if (FIT_RAF) { cancelAnimationFrame(FIT_RAF); FIT_RAF = 0; }
      XK = null;
      for (const el of xLitEls) el.classList.remove("sp-x");
      for (const el of recentLitEls) el.classList.remove("sp-recent");
      xLitEls = []; recentLitEls = [];
      if (idxObs) { idxObs.disconnect(); idxObs = null; idxMap = null; idxRoot = null; }
    },
    clearXk: () => { XK = null; },
    getCompact: () => COMPACT,
    getLabMore: () => labMore,
    getRsOn: () => RS_ON,
    getNarrowOn: () => NARROW_ON,
    getState: () => STATE,
    getOpenWhy: () => OPEN_WHY,
    setOpenWhy: (w) => { OPEN_WHY = w; },
  };
})();
