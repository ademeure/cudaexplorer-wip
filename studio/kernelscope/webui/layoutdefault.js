"use strict";
// window.KLayout: the first-run layout, one pure function of the window (docs/LAYOUT_DEFAULTS.md is the contract).
// layoutFor(width, height, dpr) -> {tier, visible, weights, dockRatio, preset, sizes, codeFontSize, scale}
// panes.js reads it only while the profile has saved no layout (and for "Reset workspace"); settings.js resolves
// ui.sizePreset = auto through it. paneMin(id) and builtinLayout(id, width, height) are read always.
// Source and SASS share the work lane; Execution and ISA Atlas share the bottom dock. Text follows the viewport.
// KS_LAYOUT_CLASSIC (or ?layout=classic) turns the feature off.
(function () {
  // settings.js builds its PRESETS from this when loaded and keeps an equal copy for pages without it;
  // tests/test_layout_default_ui.py pins that the two agree.
  const SIZE_PRESETS = {
    compact:     { "ui.fontSize": 12, "ui.codeFontSize": 12, "ui.chromeScale": 90,  "ui.lineHeight": 1.35, "ui.density": "compact" },
    default:     { "ui.fontSize": 13, "ui.codeFontSize": 13, "ui.chromeScale": 100, "ui.lineHeight": 1.5,  "ui.density": "normal" },
    comfortable: { "ui.fontSize": 14, "ui.codeFontSize": 14, "ui.chromeScale": 120, "ui.lineHeight": 1.6,  "ui.density": "roomy" },
    large:       { "ui.fontSize": 16, "ui.codeFontSize": 16, "ui.chromeScale": 125, "ui.lineHeight": 1.65, "ui.density": "roomy" },
  };

  // The panes this module decides. Any other pane keeps its own default.
  const MANAGED = ["orig", "sass", "lat", "output", "atlas"];

  const WIDE_MIN = 2200, STANDARD_MIN = 1400, TALL_MIN = 700, PHONE_MAX = 700;
  const DOCK_RATIO = 1 / 3;
  const num = (v, d) => (typeof v === "number" && Number.isFinite(v) && v > 0) ? v : d;

  // The grid never draws a pane narrower while its lane fits every floor; a pane whose floor does not fit opens in the
  // dock. Source: ~60 columns of code (XCUT-2). SASS: its gutter plus ~20 characters (XCUT-1).
  const PANE_MIN = { orig: 480, sass: 420 };
  function paneMin(id) { return PANE_MIN[id] || 0; }

  // It opens exactly what it names, and no bottom dock, so no Execution in "Source + SASS" (XCUT-1).
  // "Source + SASS + PTX" is retired (app.js).
  function builtinLayout(id) {
    if (id === "source+sass") return { visible: ["orig", "sass"], weights: { orig: 1, sass: 1 } };
    return null;
  }

  function tierOf(w, h) {
    if (w < STANDARD_MIN || h < TALL_MIN) return "compact";
    return w < WIDE_MIN ? "standard" : "wide";
  }
  // A wider window shows more of the kernel, never bigger text: on a 57" 7680 x 2160 screen the old wide-window
  // presets were too big, and compact at 85 % reads well there. From HUGE_MIN on, auto is compact at 85 %.
  // A phone opens at 70 %, because at 100 % a first visit on a phone was far too large.
  const HUGE_MIN = 3000, HUGE_SCALE = 85, PHONE_SCALE = 70;
  function presetOf(w, h) {
    // A phone keeps the standard text, drawn at its own scale; compact is for a small desktop window.
    if (w <= PHONE_MAX) return "default";
    if (tierOf(w, h) === "compact") return "compact";
    return w < HUGE_MIN ? "default" : "compact";
  }
  const scaleOf = (w) => (w <= PHONE_MAX ? PHONE_SCALE : w >= HUGE_MIN ? HUGE_SCALE : 100);

  // dpr changes no answer: the CSS width already carries the OS scaling, and no dpr tells a 27" 4K from a 57" screen.
  function layoutFor(width, height, dpr) {
    // Unreadable input falls back to a standard window, never a throw.
    const w = num(width, 1500), h = num(height, 1000);
    void dpr;
    const tier = tierOf(w, h);
    const preset = presetOf(w, h);
    const sizes = Object.assign({}, SIZE_PRESETS[preset]);
    // Halves across, two thirds over one third down: Source beside SASS, Execution beside Atlas.
    return {
      tier,
      visible: ["orig", "sass", "output", "atlas"],
      weights: { orig: 1, sass: 1, output: 1, atlas: 1 },
      orders: { atlas: 8 },
      zones: { orig: "main", sass: "main", output: "bottom", atlas: "bottom" },
      dockRatio: DOCK_RATIO,
      preset,
      sizes,
      codeFontSize: sizes["ui.codeFontSize"],
      // the UI scale auto starts at (ui.scale's default while the preset is auto)
      scale: scaleOf(w),
    };
  }

  // Is the feature on? `win` and `search` are injectable for the node test.
  function enabled(win, search) {
    const w = win || (typeof window !== "undefined" ? window : {});
    let s = search;
    if (s == null) { try { s = w.location ? w.location.search : ""; } catch (e) { s = ""; } }
    if (w.KS_LAYOUT_CLASSIC) return false;
    return !/(^|[?&])layout=classic(&|$)/.test(String(s || ""));
  }

  // A visitor's preview (the door stamps the shell data-kg-preview="1", panes_base.js preview) opens the bottom dock at
  // half the window, so the recorded Warp timeline and SASS trace show without scrolling. A signed-in person who waits
  // for a seat (data-kg-line) keeps the usual third. The ratio is only a first-run default (panes.js FIRST_DOCK): a dock
  // the visitor dragged is saved and wins, and the preview's storage is never a person's (personstore.js).
  const PREVIEW_DOCK_RATIO = 1 / 2;
  function visitorPreview() {
    const root = typeof document === "object" && document.documentElement;
    return !!root && root.getAttribute("data-kg-preview") === "1" && root.getAttribute("data-kg-line") !== "1";
  }

  // The layout for THIS window, or null when the feature is off.
  function current() {
    if (typeof window === "undefined" || !enabled()) return null;
    const layout = layoutFor(window.innerWidth, window.innerHeight, window.devicePixelRatio);
    if (visitorPreview()) layout.dockRatio = PREVIEW_DOCK_RATIO;
    return layout;
  }

  const API = { layoutFor, current, enabled, tierOf, paneMin, builtinLayout,
                SIZE_PRESETS, MANAGED };
  if (typeof window !== "undefined") window.KLayout = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})();
