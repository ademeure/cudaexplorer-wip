// Copyright (c) 2026 Aroun Demeure
"use strict";
// window.KSettingsSchema: categories, navigation, specs, pane text and layout tables for KSettings.
(function () {
  const AGG_KEY = "ks:settings@1";
  const DEFAULT_FONT = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  // every theme scripts/gen_theme.py writes (dark, light, hc and its EXTRA_THEMES), then "system", which follows the OS
  const THEMES = ["dark", "light", "hc", "paper", "dusk", "ember", "system"];
  // Owned by the producer (scripts/gen_theme.py DEFAULT_THEME); a theme the user picked is stored and never touched.
  const DEFAULT_THEME = (THEMES.indexOf((window.KS_THEME_TOKENS || {}).defaultTheme) >= 0)
    ? window.KS_THEME_TOKENS.defaultTheme : "dark";
  const TOKENS = (window.KS_THEME_TOKENS && window.KS_THEME_TOKENS.order) || [];
  // Overwritten in place from GET /api/status, so a spec reads them late through `options: () => …`.
  const { prof_modes: PROF_MODES, after_choices: AFTER_CHOICES } = UICaps.caps;
  const onIndex = /(^|\/)(index\.html)?$/.test(location.pathname);
  // docs/LAYOUT_DEFAULTS.md: where layoutdefault.js is on, a size preset nobody chose is auto (follows the window).
  const LAYOUT_ON = !!(window.KLayout && KLayout.current && KLayout.current());
  // ui.scale's default: 100, or the scale auto picked for this window at load (compact at 85 % on a very wide one).
  let rt = { getAutoScale: () => 100, getValue: () => undefined, readStored: () => undefined, settingCeiling: () => null, getServerLast: () => null, get: () => undefined };

  // A category is one section of the dialog; nav puts it under a sidebar group. "most" and "modified" are views
  // across sections, so search skips them. Order here is the sidebar order.
  const NAV = [
    { id: "general", label: "General" },
    { id: "edit", label: "Editing" },
    { id: "views", label: "Views" },
    { id: "run", label: "Run & results" },
  ];
  const CATEGORIES = [
    { id: "most", label: "Most useful", view: true, blurb: "" },
    { id: "modified", label: "Modified", view: true,
      blurb: "Changed browser settings." },
    { id: "appearance", nav: "general", label: "Appearance", blurb: "Theme, help tips, sizes, fonts and colors, on every page.",
      groups: ["Theme", "Help", "Text and size", "Pane text", "Custom colors"] },
    { id: "layout", nav: "general", label: "Layout", blurb: "Pane bar and kernel picker." },
    { id: "server", nav: "general", label: "Server", blurb: "Saved on the server the moment you change them, and shared by every browser.",
      // a serve whose status names no session_settings (a signed-in person, serve/status.py) says they are all fixed
      fixedBlurb: "Fixed by this server, so you can see them here but not change them." },
    { id: "srceditor", nav: "edit", label: "Source editor", blurb: "Source editing and navigation.",
      groups: ["Display", "Highlights", "Assistance"] },
    { id: "editing", nav: "edit", label: "Edit loop", blurb: "What happens after you edit the source.",
      // no Multi-perf sub-group: its one setting, perf.steps, is hidden (the setting keeps its group)
      groups: ["Build", "File watch", "Agent", "Scheduling", "Inline __sass__"] },
    { id: "compiler", nav: "edit", label: "Compiler", blurb: "Per-kernel flags in Execution → Compiler. GPU selects arch." },
    { id: "source", nav: "views", label: "Source pane", blurb: "What the Source and Split Source panes show on hover and at rest.",
      groups: ["Build", "Highlight", "Heat", "Libraries", "Dependencies", "Imported kernels", "Text size"] },
    { id: "diff", nav: "views", label: "Diff pane", blurb: "What the Diff pane compares and how it shows the two texts." },
    { id: "sass", nav: "views", label: "SASS pane", blurb: "The SASS listing, its layers and links, and its edit mode.",
      groups: ["Listing", "Layers", "Hover", "Header and links", "ISA Atlas", "Edit mode", "Text size"] },
    { id: "history", nav: "views", label: "History", blurb: "Timeline, runs, experiments or activity.",
      groups: ["Entries", "Retention", "Text size"] },
    { id: "launch", nav: "run", label: "Execution", blurb: "The verbs' run options, readback, plans, and where results open.",
      groups: ["Compare", "Readback", "Plans", "Results", "Text size"] },
    { id: "profile", nav: "run", label: "Timing & profile", blurb: "GPU-event timing, Nsight Compute profiles and speed-of-light metrics.",
      groups: ["Timing", "NCU profile", "Speed of light"] },
    { id: "ktime", nav: "run", label: "Warp timeline", blurb: "Your capture types, and how the timeline and its activity graph draw.",
      groups: ["Capture types", "View", "Activity graph", "Curves", "Bandwidth"] },
    { id: "trace", nav: "run", label: "Traces", blurb: "Which warps the next trace records, and how its records show.",
      groups: ["CUDA trace", "SASS trace"] },
  ];
  // The run panes' own settings: the Execution tab that draws them under its Advanced options, by
  // category, or by sub-group within one. The dialog leaves them out (spec.paneTab). The Warp timeline has none: its
  // view draws its own settings where they act (View options, Graph options), and the dialog holds them all with
  // the capture types.
  const PANE_TABS = { trace: { "CUDA trace": "waveform", "SASS trace": "sasstrace" },
    profile: { "NCU profile": "profile" } };

  // store: {key, scope: "path"
  // "global", enc: "json"
  // "str"
  // "bool01"
  // "numstr", field?}; absent means the blob.
  // page: "index" hides it elsewhere. capability: a dotted /api/status path; the option stays hidden while it is falsy.
  // ncu: an NCU profile option; it stays hidden while the boundary says it cannot profile (Boundary.profileUnavailable).
  // held: () => why another setting holds this bool on, or ""; the dialog then shows it ticked and greyed with the
  // why as its tip, as the pane's own control does, and never changes what is stored (list the holder in repaintOn).
  // server: a setting kept on the serve; every one stays hidden until a first read of /api/settings comes back and while
  // the serve refuses it, and shows read-only where it is not one the serve lets change (server.offered, editable).
  const P = (key, extra) => Object.assign({ key, scope: "path", enc: "json" }, extra || {});
  const G = (key, enc) => ({ key, scope: "global", enc: enc || "json" });
  // server.keepWarm's choices, in seconds: "" is the boundary's own window, labelled with the one its gpu_warm reply
  // names (Boundary.warmDefaultS), plain "default" until one is known, and "custom" opens a seconds box. The serve and KernelBox refuse anything outside
  // 0..KEEP_WARM_MAX_S; 0 and 1 apply as Modal's 2 s floor.
  const KEEP_WARM_MAX_S = 600;
  const KEEP_WARM_CUSTOM = "custom";
  const KEEP_WARM = ["", "0", "30", "60", "300", "600"];
  // idletail.js, the cost line's one JS formatter (a page that loads settings.js alone has none: no cost line)
  const idleTail = () => (typeof IdleTail === "object" && IdleTail) || null;
  function keepWarmDefaultS() {
    const B = window.Boundary, d = B && B.warmDefaultS ? B.warmDefaultS() : null;
    return Number.isInteger(d) ? d : null;
  }
  function keepWarmLabel(v) {
    if (v === "" || v == null) {
      const d = keepWarmDefaultS();
      return d == null ? "default" : `default (${d} s)`;
    }
    if (v === KEEP_WARM_CUSTOM) return /* not a wait: a code example or abbreviated explanation. */ "custom…";
    const n = Number(v);
    return n % 60 || n === 0 ? n + " s" : n / 60 + " min";
  }
  // A stored value off the list (an agent's 90 s) is listed as itself: neither face shows another.
  // Called only after load (VALUES is declared further down).
  function keepWarmOptions() {
    const cur = rt.getValue("server.keepWarm");
    const vs = cur == null || cur === KEEP_WARM_CUSTOM || KEEP_WARM.indexOf(cur) >= 0 ? KEEP_WARM
      : KEEP_WARM.concat([cur]);
    return vs.concat([KEEP_WARM_CUSTOM]).map(v => ({ v, l: keepWarmLabel(v) }));
  }
  // The seconds a typed custom value saves, or null when it is not a whole number in 0..KEEP_WARM_MAX_S.
  function keepWarmSeconds(text) {
    const t = String(text == null ? "" : text).trim();
    if (!/^[0-9]+$/.test(t)) return null;
    const n = Number(t);
    return n <= KEEP_WARM_MAX_S ? n : null;
  }
  // The lines under the control: the serve's word on a saved window it moved (a stored 20 min is now the 10 min
  // maximum), then what one run's idle tail costs on the default GPU at the window `v` picks ("" = the default's).
  function keepWarmNote(v) {
    const p = rt.getServerLast(), lines = [];
    if (p && typeof p.gpu_keep_warm_notice === "string" && p.gpu_keep_warm_notice) lines.push(p.gpu_keep_warm_notice);
    const it = idleTail(), B = window.Boundary;
    const w = v === "" || v == null ? keepWarmDefaultS() : keepWarmSeconds(v);
    if (it && w != null) {
      const gt = B && B.defaultGpuType ? B.defaultGpuType() : null;
      // a stored old spelling ("H100!") names the row the list shows as "H100", so find it the way the selector does
      const g = gt && B.gpuRow ? B.gpuRow(gt) : null;
      const t = it.text(g ? g.price_per_hour_usd : null, gt, w, keepWarmLabel(String(w)));
      lines.push(t.charAt(0).toUpperCase() + t.slice(1) + ".");
    }
    return lines.join(" ");
  }
  const KEEP_WARM_WHY = `a whole number of seconds from 0 to ${KEEP_WARM_MAX_S}`;
  // The line under the open custom box: the cost of the window typed there, or, while the text is not a whole number
  // from 0 to KEEP_WARM_MAX_S (empty, 700, "abc"), that nothing is saved and what to type. Never the default's cost,
  // which keepWarmNote gives for an unset value.
  function keepWarmTypedNote(text) {
    const n = keepWarmSeconds(text);
    if (n != null) return keepWarmNote(String(n));
    const t = String(text == null ? "" : text).trim();
    return t ? `Not saved: ${JSON.stringify(t)} is not ${KEEP_WARM_WHY}.` : `Not saved yet: type ${KEEP_WARM_WHY}.`;
  }
  // The readback rows' choices. The default's words say what it saves (the output default is 65536), and
  // a count the save line's fit button wrote (the largest that fits a run's limit) is a choice of its own.
  const READBACK_FIXED = [{ v: "plan", l: "Plan, else 65,536" }, { v: "0", l: "Off" },
    ...["10", "4096", "65536", "25%", "100%"].map(v => ({ v, l: v + " elements" }))];
  const readbackCount = (v) => /^[1-9]\d{0,8}$/.test(String(v));
  const readbackAccepts = (v) => READBACK_FIXED.some(o => o.v === v) || readbackCount(v);
  const readbackOptions = (cur) => readbackCount(cur) && !READBACK_FIXED.some(o => o.v === String(cur))
    ? READBACK_FIXED.concat({ v: String(cur), l: Number(cur).toLocaleString("en-US") + " elements" }) : READBACK_FIXED;
  // A count setting's choice as the serve stores it (serve/run_h5.py): "true" is every one, any other a count.
  const countWire = (v) => (v === "true" ? true : Number(v));
  // A count row accepts "true" or a whole count from `least`, as the serve does (handler_api._count_dearer), of any
  // length a page number holds exactly (else a stored 1,000,000,000 would show as the default).
  const countAccepts = (least) => (v) => v === "true" ||
    (/^\d+$/.test(String(v)) && Number.isSafeInteger(Number(v)) && Number(v) >= least);
  const counted = (n) => Number(n).toLocaleString("en-US");
  const runsWords = (n) => (Number(n) === 1 ? "1 run's" : counted(n) + " runs'");
  const KEEP_PREVIOUS_FIXED = [{ v: "0", l: "none" }, { v: "1", l: "1 run's" }, { v: "2", l: "2 runs'" },
                               { v: "3", l: "3 runs'" }, { v: "true", l: "every run's" }];
  const KEEP_PREVIOUS_MAX_FIXED = KEEP_PREVIOUS_FIXED.slice(0, 4).concat({ v: "10", l: "10 runs'" },
                                                                           { v: "true", l: "no limit" });
  const SAVED_OUTPUTS_FIXED = [{ v: "10", l: "first 10" }, { v: "256", l: "first 256" },
                               { v: "4096", l: "first 4,096" }, { v: "65536", l: "first 65,536" },
                               { v: "true", l: "all" }];
  // Keep previous H5's words under a counted ceiling, which its select offers (countOptions)
  const keepCapWords = (c) => (c.value === true ? "" : Number(c.value) === 0 ? "no previous run's .h5 on this server"
    : "at most " + counted(c.value) + (Number(c.value) === 1 ? " previous run's" : " previous runs'") +
      " .h5 on this server");
  // A count row's choices: its fixed list, and, where the list lacks them, the count the row holds (an agent's 7) and
  // this server's ceiling (10), each shown as itself, so the select never shows another count than the setting's.
  // Called only after load (VALUES is declared further down).
  function countOptions(id, fixed, label) {
    const c = rt.settingCeiling(id), extra = [rt.getValue(id), c && c.value];
    const add = extra.map(String).filter((v, i, all) => /^\d+$/.test(v) && all.indexOf(v) === i &&
                                                          !fixed.some((o) => o.v === v));
    if (!add.length) return fixed;
    const all = fixed.concat(add.map((v) => ({ v, l: label(v) })));
    return all.sort((a, b) => (a.v === "true") - (b.v === "true") || Number(a.v) - Number(b.v));
  }
  const SPECS = [
    { id: "ui.theme", cat: "appearance", label: "Theme", type: "select", most: true,
      default: DEFAULT_THEME,
      options: [{ v: "system", l: "follow the system" + (DEFAULT_THEME === "system" ? " (default)" : "") },
                { v: "dark", l: "dark" + (DEFAULT_THEME === "dark" ? " (default)" : "") }, { v: "light", l: "light" },
                { v: "paper", l: "paper (warm light)" }, { v: "dusk", l: "dusk (plum dark)" },
                { v: "ember", l: "ember (warm dark)" }, { v: "hc", l: "high contrast" }],
      help: "Pick a theme, or follow the system's dark or light. Paper is a warm cream page, dusk a plum dark with " +
        "coral, ember a warm charcoal with amber, and high contrast black and white, for accessibility. Custom colors " +
        "override the chosen theme." },
    // An automated browser (a test) defaults to on, so a hover check reads the tip rather than its "?"; welcome.js is
    // quiet there too. Tests of the "?" set "ask" themselves.
    { id: "ui.tooltips", cat: "appearance", label: "Tooltips", type: "select", most: true,
      default: globalThis.navigator?.webdriver ? "on" : "ask",
      options: [{ v: "ask", l: "? first" }, { v: "fade", l: "fade" }, { v: "on", l: "on" }, { v: "off", l: "off" }],
      help: "Show hover tips and cards, including ISA Atlas hovers. ? first: a hover shows a small ? beside the pointer, " +
        "and moving onto it opens the tip; once one is open, its neighbours open at once. " +
        "fade: a tip opens touching what it describes and fades away after a moment, unless the pointer moves onto it; " +
        "it then stays until the pointer leaves it, and its text can be selected. " +
        "Click actions and highlights still work when off." },
    // The Tooltips box sets it too (helptips.js); tooltips.js KTooltips.setFade
    { id: "ui.tipFadeS", cat: "appearance", label: "Fade after (s)", type: "number", default: 1.5, min: 0.5, max: 10,
      step: 0.5,
      help: "How long a tip waits in fade mode before it fades, unless the pointer moves onto it, and how long " +
        "the ? of ? first stays. Either then takes 0.75 s to fade out." },
    { id: "ui.tipIntent", cat: "appearance", label: "Tips wait for a slow pointer", type: "bool", default: true,
      help: "A tip or card opens only while the mouse moves slowly or rests; a fast pass over the page opens none. Off: every hover opens them." },
    // How soon a tip shows: the timings behind "Tips wait for a slow pointer" and the other waits before a tip
    // opens, each today's value by default: the Tooltips box sets them too (helptips.js);
    // tooltips.js KTooltips.setTiming
    { id: "ui.tipOpenMs", cat: "appearance", label: "Open after (ms)", type: "number", default: 200, min: 0, max: 2000,
      step: 50,
      help: "How long the pointer rests on something before its tip or card opens. Once one is open, its neighbours " +
        "open at once." },
    { id: "ui.tipWarmMs", cat: "appearance", label: "Next tip instant for (ms)", type: "number", default: 300, min: 0,
      max: 3000, step: 50,
      help: "After the last tip or card closes, the next one still opens at once for this long, with no wait." },
    { id: "ui.tipSlowPxS", cat: "appearance", label: "Slow pointer below (px/s)", type: "number", default: 300,
      min: 50, max: 5000, step: 50,
      help: "While tips wait for a slow pointer, a pointer moving faster than this many pixels a second opens no tip " +
        "until it slows down or rests." },
    { id: "ui.tipRestMs", cat: "appearance", label: "Pointer rests after (ms)", type: "number", default: 80, min: 20,
      max: 1000, step: 10,
      help: "While tips wait for a slow pointer, a pointer that has not moved for this long counts as resting, so a " +
        "tip it held back opens." },
    { id: "ui.helpTips", cat: "appearance", label: "Basic help tips", type: "bool", most: true, default: true,
      help: "Explain controls on hover. Value, status and error tips still show while Tooltips is on." },
    // The Tooltips box carries it (helptips.js), because these cards are especially annoying when unwanted
    { id: "ui.inlineSassTips", cat: "appearance", label: "Inline SASS tooltips", type: "bool", default: true,
      help: "Show the hover cards over an inline __sass__ block in the Source pane: an instruction's ISA Atlas card, " +
        "the help for the block's words, and the ISA Atlas hints, which say what they mean only on hover. " +
        "They follow the Tooltips mode like every tip." },
    { id: "ui.rowTips", cat: "appearance", label: "Tips on listing rows", type: "bool", default: false,
      help: "Show the tips on each row of the SASS, PTX, Source and trace listings, the Warp timeline and the NCU compare table. Off, a click still selects, pins or expands." },
    { id: "ui.sizePreset", cat: "appearance", label: "Size preset", type: "select", default: LAYOUT_ON ? "auto" : "default", most: true,
      options: [{ v: "auto", l: "auto (by screen width)" }, { v: "compact", l: "compact" },
                { v: "default", l: "default" }, { v: "comfortable", l: "comfortable" },
                { v: "large", l: "large" }, { v: "custom", l: "custom" }],
      help: "Set fonts, chrome, line height and padding together. Auto follows the window at page load (a very wide one: compact at 85 % scale); manual changes select custom." },
    { id: "ui.scale", cat: "appearance", label: "UI scale (%)", type: "number",
      get default() { return rt.getAutoScale(); }, min: 50, max: 200, step: 5,
      help: "Scale everything together, editors and boxes included. Alt = and Alt − step 5 % (⌃ on macOS); Alt 0 goes back to the default. Ctrl/⌘ + − 0 stay the browser's zoom." },
    { id: "ui.zoomKeys", cat: "appearance", type: "select", default: "kscope",
      label: "UI scale keys (" + (/Mac|iPhone|iPad/.test((typeof navigator !== "undefined" && navigator.platform) || "") ? "⌃" : "Alt") + " = − 0)",
      options: [{ v: "kscope", l: "on (default)" }, { v: "browser", l: "off" }],
      help: "Alt = − 0 (⌃ = − 0 on macOS) step the CUDA Explorer UI scale. Off leaves them alone. The browser keeps its own zoom keys, Ctrl/⌘ + − 0, either way." },
    { id: "ui.fontSize", cat: "appearance", label: "Base font size (px)", type: "number",
      default: 13, min: 10, max: 20, step: 1,
      help: "Text and tables. Editors use Code font size; controls use Chrome scale." },
    { id: "ui.codeFontSize", cat: "appearance", label: "Code font size (px)", type: "number",
      default: 13, min: 9, max: 24, step: 1,
      help: "Editors and code listings. SASS and plan editors use one pixel less." },
    { id: "ui.chromeScale", cat: "appearance", label: "Chrome scale (%)", type: "number",
      default: 100, min: 70, max: 140, step: 5,
      help: "Scale headers, controls and status text. Base and code fonts have separate sizes." },
    { id: "ui.lineHeight", cat: "appearance", label: "Line height (text panes)", type: "number",
      default: 1.5, min: 1.2, max: 1.9, step: 0.05,
      help: "Line height of page text: SASS / PTX / split rows, tables, hints. Monaco editors keep their own." },
    { id: "ui.density", cat: "appearance", label: "Density (padding)", type: "select", default: "normal",
      options: [{ v: "compact", l: "compact" }, { v: "normal", l: "normal" }, { v: "roomy", l: "roomy" }],
      help: "Vertical padding of pane headers, pills, table cells and binding rows: compact = 70 %, roomy = 130 % of the design value." },
    { id: "ui.fontFamily", cat: "appearance", label: "Font family", type: "text",
      default: DEFAULT_FONT,
      help: "A CSS font-family list for the page and the editors. Blank restores the default monospace stack." },
    { id: "diff.mode", cat: "diff", label: "Diff history", type: "select", default: "versions", page: "index",
      hint: "Choose which saved changes to compare.",
      options: [{ v: "versions", l: "Versions" }, { v: "runs", l: "Runs" }, { v: "agent", l: "Agent changes" }],
      help: "Compare saved source versions, run sources, the agent’s changes through go, or your edits since the agent’s last look." },
    { id: "diff.compare", cat: "diff", label: "Diff comparison", type: "select", default: "step", page: "index",
      options: [{ v: "step", l: "Step by step" }, { v: "now", l: "Against now" }],
      help: "Step through adjacent sources, or compare a selected source with the current Source text." },
    { id: "diff.agentBase", cat: "diff", label: "Diff agent baseline", type: "select", default: "replaced", page: "index",
      options: [{ v: "replaced", l: "Against what it replaced" }, { v: "agent", l: "Against the agent’s last change" }],
      help: "For an agent step, use the text it replaced or the preceding agent change." },
    { id: "diff.contextLines", cat: "diff", label: "Diff context lines", type: "text", default: "3", page: "index",
      hint: "Show this many lines beside each change, or all for the whole file.",
      validate: v => typeof v === "string" && (v.trim().toLowerCase() === "all" ||
        (/^\d+$/.test(v.trim()) && Number.isSafeInteger(Number(v)))) ? null : 'a whole number of 0 or more, or "all"',
      help: "Surrounding lines to show beside each change. Enter a nonnegative whole number, or all for the whole file." },
    { id: "diff.sideBySide", cat: "diff", label: "Diff side by side", type: "bool", default: false, page: "index",
      help: "Show the baseline and current source beside each other. Off shows one unified listing." },
    { id: "src.autoDiff", cat: "srceditor", label: "Diff on write", type: "bool", default: false,
      help: "Show source changes against the preceding file write or build. Turn off to keep the plain source editor." },
    { id: "ui.editorWrap", cat: "srceditor", label: "Wrap source lines", type: "bool", most: true,
      // Tests that measure unwrapped rows turn it off in their own setup.
      default: true,
      help: "Wrap source lines; off enables horizontal scrolling." },
    { id: "ui.editorMinimap", cat: "srceditor", label: "Source editor minimap", type: "select",
      default: "auto",
      options: [{ v: "auto", l: "auto (large files only)" }, { v: "on", l: "on" }, { v: "off", l: "off" }],
      help: "Monaco's minimap strip. `auto` shows it only for sources over 100k characters." },
    { id: "ui.colors", cat: "appearance", label: "Custom colors", type: "colors",
      default: {},
      help: "Override the theme's color tokens; each token also recolors every tint derived from it. Kept per theme." },

    // One selector for the mutually exclusive source-pane modes; the two booleans it replaced migrate below.
    { id: "src.hoverHighlight", cat: "source", label: "Source pane highlighting", type: "select", default: "sass-only",
      page: "index",
      options: [{ v: "hover", l: "hover highlights" },
                { v: "sass-only", l: "SASS highlight only" },
                { v: "off", l: "no highlights" },
                { v: "plain", l: "plain lineinfo" }],
      help: "Hover: every part. SASS only: mapped parts. Plain lineinfo: original compile lines, available on a proven or quick split." },
    // One choice per pane, each the jump button in its own header: what a hover or click in that
    // pane does to the other one. The SASS trace and the other SASS-row views follow the SASS pane's (Panes.jumpFollows).
    // They replaced nav.jump (one choice for both), whose saved value carries into both
    // (migrateJump), as nav.jump had replaced the bool nav.jumpOnHover. "never" stays the stored word for "no jump".
    { id: "nav.jumpSource", cat: "source", label: "Source jump", type: "select", default: "hover", page: "index",
      options: [{ v: "hover", l: "hover" }, { v: "select", l: "select" }, { v: "never", l: "no jump" }],
      help: "Hover: hovering a source part lights and scrolls its SASS rows. Select: only a click does. No jump: a click still lights the SASS rows, but the SASS pane stays where it is." },
    { id: "nav.jumpSass", cat: "source", label: "SASS jump", type: "select", default: "select", page: "index",
      options: [{ v: "hover", l: "hover" }, { v: "select", l: "select" }, { v: "never", l: "no jump" }],
      help: "Hover: hovering a SASS row lights and scrolls its source. Select: only a click does. No jump: a click still lights the source, but the Source pane stays where it is." },
    // The SASS trace's own jump button, in its toolbar: the same three words and steps as the panes'.
    // It sits with them, outside the "SASS trace" group, so the trace pane's Advanced options never list it a second
    // time. It was the bool "Jump to source" (true followed the SASS pane's choice), so true carries the SASS pane's
    // jump and false reads as no jump (RENAMED_VALUES, migrateTraceJump).
    { id: "trace.jumpSource", cat: "source", label: "SASS trace jump", type: "select", default: "select", page: "index",
      options: [{ v: "hover", l: "hover" }, { v: "select", l: "select" }, { v: "never", l: "no jump" }],
      help: "Hover: hovering a SASS trace record lights and scrolls its sub-expression in the source. Select: only a click does. No jump: a click still lights the source, but the Source pane stays where it is." },
    { id: "src.partColors", cat: "source", label: "Persistent part tints", type: "bool", default: false,
      page: "index", store: P("srctints"),
      help: "Keep part tints visible between hovers. Hover links work either way." },
    { id: "src.partTooltips", cat: "source", label: "Part tooltips", type: "bool", default: false,
      page: "index", store: P("srctips"),
      help: "Show the hovered part’s temporary and source text." },
    // Once the Source drawer's Compiler… door, which moved here; a pointer like compiler.open.
    { id: "src.compiler", cat: "source", label: "Compiler and CompileIQ", type: "action",
      button: "Open the Compiler tab", page: "index",
      action: () => {
        if (window.KSettingsDialog) KSettingsDialog.close();
        if (window.CompilePane) CompilePane.open();
      },
      help: "Edit this kernel's NVCC flags, or tune its ptxas heuristics with CompileIQ, in Execution → Compiler." },
    { id: "src.heat", cat: "source", label: "SASS heat", type: "bool", most: true, default: true,
      page: "index", store: P("srcheat"),
      // Reads the live palette (heatpalette.js), so a custom palette is described as painted.
      get help() {
        const words = window.HeatPalette ? HeatPalette.describeNow() : "green 1 · yellow 2–3 · orange 4–7 · red 8+";
        return "Part tints and line cells show instruction counts (" + words + "). All inlined frames adds call-site counts. Set colors and thresholds with the palette button.";
      } },
    { id: "src.heatPalette", cat: "source", label: "SASS heat colors", type: "heatpalette",
      page: "index",
      // The same literal as heatpalette.js DEFAULT (tests/test_heatpalette_ui.py).
      default: { preset: "traffic", scale: "absolute",
                 buckets: [{ min: 1, pct: 0, color: "#3fb950" }, { min: 2, pct: 12.5, color: "#d29a22" },
                           { min: 4, pct: 25, color: "#f0883e" }, { min: 8, pct: 50, color: "#f85149" }],
                 opacity: 33, gutterOpacity: 70, inline: true, gutter: true },
      help: "Use 2–8 count or percentage thresholds. Line and part heat scale separately. Adjust tint, line cells and visible layers here or beside SASS heat." },
    // The store keeps only non-default values, so an "off" chosen under the old default cannot be told from untouched.
    { id: "src.allLevels", cat: "source", label: "All inlined frames", type: "bool", default: true,
      page: "index",
      help: "Count and highlight every inlined frame. Off uses one attributed line per instruction. Line heat separates direct and inlined counts." },
    // The serve's library_depth (library_sources.DEPTH_SETTING), per person: off, a build keeps no library frame and
    // the page shows none of an older build's either (app_load.js libraryFiles, app_sass.js deriveSassRows).
    { id: "src.libraryDepth", cat: "source", label: "Library headers", type: "bool", default: true,
      server: "library_depth", page: "index",
      help: "A SASS row's source stack goes on down through the library headers it inlines, and a header this studio may show you opens read-only. Off shows each row at its nearest line in your own files and lists no library header." },
    // srcide.js definitionFor: a name the person's own files do not declare goes on to library_symbol and library_source,
    // never with src.libraryDepth off (the serve refuses both then)
    { id: "src.libraryDefinitions", cat: "source", label: "Go to definitions in library headers", type: "bool",
      default: false, page: "index",
      help: "F12, Ctrl+click and Peek on a name your own files do not declare open its declaration, read-only, in a CUDA library header the build read, such as CUB, Thrust, libcudacxx or CUTLASS. When only a header you may not see declares it, the status bar says so. Needs Library headers on." },
    { id: "src.bulkOpts", cat: "source", label: "Last source bulk options", type: "json", default: { scope: "file", build: false },
      page: "index", hidden: true,
      help: "The options the source `bulk` dialog used last. The dialog edits them; the `copy` button reads them." },
    { id: "src.fusions", cat: "source", label: "Mark speculative fusions on hover", type: "bool", default: false,
      page: "index", store: P("fushl"),
      help: "Mark fusion and reuse partners on hover." },
    { id: "deps.split", cat: "source", label: "Dependency tints in the split-form panes", type: "bool", default: false,
      page: "index", store: P("depsplit"),
      help: "Show split-statement dependencies: reads blue, consumers green." },
    { id: "deps.orig", cat: "source", label: "Dependency tints in the Source pane", type: "bool", default: false,
      page: "index", store: P("deporig2"),
      help: "Show the same read/consumer tints in original source." },

    { id: "src.occurrences", cat: "srceditor", label: "Symbol occurrences", type: "bool", default: true,
      page: "index",
      help: "Highlight uses of the symbol under the cursor. Member names match exactly." },
    { id: "src.selectionMatches", cat: "srceditor", label: "Selection matches", type: "bool", default: true,
      page: "index",
      help: "Highlight matching text. Whole-word selections match whole words." },
    { id: "src.stickyScroll", cat: "srceditor", label: "Sticky enclosing headers", type: "bool", default: false,
      page: "index",
      help: "Pin up to three enclosing function, loop or if headers above the code." },
    { id: "src.indentGuides", cat: "srceditor", label: "Indentation guides", type: "bool", default: true,
      page: "index",
      help: "Thin vertical lines that follow each indentation level." },
    { id: "src.whitespace", cat: "srceditor", label: "Render whitespace", type: "select", default: "selection",
      page: "index",
      options: [{ v: "none", l: "never" }, { v: "selection", l: "inside a selection" },
                { v: "boundary", l: "boundary (not single spaces between words)" },
                { v: "trailing", l: "trailing only" }, { v: "all", l: "always" }],
      help: "Show spaces and tabs as dots and arrows." },
    { id: "src.cursorLine", cat: "srceditor", label: "Cursor line highlight", type: "select", default: "gutter",
      page: "index",
      options: [{ v: "none", l: "off" }, { v: "gutter", l: "line number only" },
                { v: "line", l: "line background" }, { v: "all", l: "both" }],
      help: "`line number only` (default) keeps the line background free for the SASS line joins." },
    { id: "src.bracketColors", cat: "srceditor", label: "Bracket pair colors", type: "bool", default: true,
      page: "index",
      help: "Matching brackets share a color." },
    { id: "src.folding", cat: "srceditor", label: "Code folding", type: "bool", default: true,
      page: "index",
      help: "Fold controls in the gutter (indentation based, plus #pragma region)." },
    { id: "src.contextMenu", cat: "srceditor", label: "Right-click menu in the editor", type: "bool", default: true,
      page: "index",
      help: "Show editor actions on right-click." },
    { id: "src.hoverHelp", cat: "srceditor", label: "Hover help for __sass__ and __trace__", type: "bool", default: true,
      page: "index",
      help: "Explain __sass__ and __trace__ syntax on hover. CUDA builtins and PTX have no help." },
    { id: "src.atlasHints", cat: "srceditor", label: "ISA Atlas hints on inline SASS", type: "bool", default: true,
      page: "index",
      help: "Mark inline SASS spelling or modifier mismatches; Ctrl+. offers supported fixes. Hints are advisory; the build decides. Requires the SASS ISA Viewer." },
    { id: "src.completions", cat: "srceditor", label: "CUDA completions and snippets", type: "bool", default: true,
      page: "index",
      help: "Suggest CUDA builtins, intrinsics and snippets. File words are suggested regardless." },
    { id: "src.statusBar", cat: "srceditor", label: "Status bar under the editor", type: "bool", default: true,
      page: "index",
      help: "Show cursor position, selection, function, build problems, zoom and shortcuts." },

    { id: "sass.pipeline", cat: "sass", label: "Instruction pipeline", type: "select", default: "text",
      options: [{v: "text", l: "text"}, {v: "off", l: "none"}],
      help: "Show each instruction's pipeline name. A form with no known pipe reads \"no pipe data\"." },
    { id: "sass.pipeColours", cat: "sass", label: "Pipe colours", type: "bool", default: false,
      help: "Name each instruction's pipeline in its pipe's own colour, not in muted grey." },
    { id: "sass.instructionNumbers", cat: "sass", label: "Instruction numbers", type: "bool", default: true,
      help: "Use instruction numbers starting at 1, or hex addresses. Hover always shows the address." },
    { id: "sass.follow", cat: "sass", label: "Follow source hover", type: "bool", default: true,
      page: "index", store: P("sassfollow"),
      help: "Scroll matching SASS into view on source hover. Rows already in view stay put." },
    { id: "sass.pipe.jumpOnHighlight", cat: "sass", label: "Follow pipeline hover",
      type: "bool", default: true, page: "index",
      help: "Scroll SASS to the pipeline instruction on hover. Off marks it only when visible." },
    { id: "deps.sass", cat: "sass", label: "Dependency highlights in the SASS pane", type: "bool", default: false,
      page: "index", store: P("depsass3"),
      help: "Highlight register producers/consumers. Exact with flow data; otherwise a labelled linear approximation." },
    { id: "sass.regDataflow", cat: "sass", label: "Register producers/consumers on hover", type: "bool", default: true,
      page: "index", store: P("regdataflow"),
      help: "Highlight a register token’s producers/consumers. Exact with flow data; otherwise a linear approximation." },
    // A field store keeps only non-default values; a stored list from before is dropped once (migrateSassViewDefault).
    { id: "sass.view", cat: "sass", label: "SASS view: blocks or list", type: "select", default: "blocks",
      page: "index", store: P("sasslayers", { field: "view" }),
      options: [{ v: "blocks", l: "blocks" }, { v: "list", l: "list" }],
      help: "Blocks show control-flow cards; list shows flat instructions with flow layers." },
    { id: "sass.showTail", cat: "sass", label: "Unreachable padding", type: "bool", default: false,
      help: "Show unreachable trailing branches and NOPs. Editors always show all machine code; reachable loops remain visible." },
    { id: "sass.ctrlGutter", cat: "sass", label: "Control-bit gutter (barriers / waits)", type: "bool", default: true,
      page: "index", store: P("sasslayers", { field: "ctrl" }),
      help: "Scoreboard set (↑↓) and wait mask per row. The stall and the yield bit are the S/Y column beside the SASS text (`Column: S/Y`)." },
    { id: "sass.memoryFlight", cat: "sass", label: "Global memory bytes in flight", type: "bool", default: true,
      page: "index", store: P("sasslayers", { field: "memory" }),
      help: "Bytes of global loads (LDG) per 32-thread warp still on their way after each instruction. A count ending in ? is an estimate: it assumes the whole warp took the branches above the same way and every lane loaded, that a join holds the fullest of each scoreboard's ways in, that a nonzero DEPBAR leaves the newest loads (loads on one scoreboard complete in issue order), that a callee's own loads and waits are not counted at its return site, and that a subroutine's entry holds what was in flight at its calls. A bare ? means this instruction or one above has no control bits, so nothing can be followed. Stores, async copies and cache sectors are not counted." },
    { id: "sass.memoryBlue", cat: "sass", label: "Bytes in flight in blue", type: "bool", default: true,
      page: "index",
      help: "Show the bytes in flight in blue, not in muted grey." },
    { id: "sass.ctrlColours", cat: "sass", label: "Control bits in colour", type: "bool", default: true,
      page: "index",
      help: "Show the ctrl column's scoreboards and waits each in its own colour, not in muted grey." },
    { id: "sass.stallColours", cat: "sass", label: "Stalls in colour", type: "bool", default: true,
      page: "index",
      help: "Show each S/Y stall in its speed's colour (green fast, blue middling, orange slow), not in muted grey." },
    { id: "sass.liveDisplay", cat: "sass", label: "Register view and row totals", type: "select", default: "full",
      page: "index", store: P("sasslayers", { field: "liveDisplay" }),
      options: [{v: "none", l: "neither"}, {v: "total", l: "row totals"},
                {v: "full", l: "register view"}, {v: "both", l: "both"}],
      help: "Show nvdisasm live-register counts, the register view, or both. Hidden views remain available from regs in the footer." },
    { id: "sass.regView", cat: "sass", label: "Registers shown", type: "select", default: "used",
      page: "index",
      options: [{v: "used", l: "used: read or written here"}, {v: "live", l: "live: every live register"},
                {v: "all", l: "all: every register of the function"}],
      help: "Used: read/written here. Live: live after this row. All: every register, with dead ones dimmed. + written; ± read/write; × last read." },
    { id: "sass.regViewPos", cat: "sass", label: "Register view position", type: "select", default: "footer",
      page: "index",
      options: [{v: "footer", l: "SASS footer"}, {v: "top", l: "under the header"}],
      help: "Place registers below SASS or under the header. Hiding the view leaves the footer’s regs button." },
    { id: "sass.ktimeGutter", cat: "sass", label: "Measured wait cycles per row (Warp timeline)", type: "bool", default: true,
      page: "index", store: P("sasslayers", { field: "ktime" }),
      help: "Measured clock intervals include instrumentation effects. Blank means unmeasured, not zero. Hidden in reference diff." },
    { id: "sass.waitsView", cat: "sass", label: "Wait column view", type: "select", default: "one",
      page: "index",
      options: [{v: "one", l: "the number alone"}, {v: "zero", l: "and the share that did not wait"},
                {v: "range", l: "between min and max"}],
      help: "What each wait cell shows beside its number (the Warp timeline's SASS cells statistic, the median by default). Hover a cell for every statistic." },
    // Closed by default, like the SM Latency Model (sass.pipeView); counted by physical pipe by default.
    { id: "sass.pipeStats", cat: "sass", label: "Pipe stats panel", type: "bool", default: false,
      page: "index",
      help: "Instructions per pipe above the listing. The header's pipe stats button opens and closes it, and so does the panel's ✕." },
    { id: "sass.pipeStatsPhysical", cat: "sass", label: "Pipe stats by physical pipe", type: "bool", default: true,
      page: "index",
      help: "Count instructions per physical pipe, not per pipe column name. Instructions that issue to whichever of two pipes is free count once, as one \"dynamic\" entry." },
    { id: "sass.liveChipRoles", cat: "sass", label: "Register role highlights", type: "bool", default: true,
      page: "index", store: P("sasslayers", { field: "chiproles" }),
      help: "Hover to mark a register’s writers, readers, deaths and live interval. Click to keep the marks." },
    { id: "sass.diffCtrl", cat: "sass", label: "Control-bit gutter inside diff mode", type: "bool", default: false,
      page: "index", store: P("sasslayers", { field: "dctrl" }),
      help: "Show control words in reference diff. Equal text with different control bits gets a dotted cell." },
    { id: "sass.pairDiff", cat: "sass", label: "SASS comparison diff", type: "bool", default: true,
      help: "Show SASS differences when a comparison is selected. The SASS pane Diff button toggles this independently." },
    { id: "sass.bulkOpts", cat: "sass", label: "Bulk SASS options (last used)", type: "json", default: {}, hidden: true,
      page: "index", help: "The last options of the SASS pane's bulk dialog; the one-click copy button reuses them." },
    { id: "sass.stackPos", cat: "sass", label: "Source stack position (last moved)", type: "json", default: {}, hidden: true,
      page: "index", help: "Where you last moved the source stack box: {left, top} in pixels from the window's top-left corner. A drag of its bar or the arrow keys on its grip set it; Home on the grip, a double-click on the bar or a reset forget it, and the box opens at its start spot again, a quarter of the way down the SASS list." },
    { id: "sass.colOrder", cat: "sass", label: "SASS column order (last moved)", type: "text", default: "", hidden: true,
      page: "index", help: "The SASS pane's gutter columns, left to right: their ids, comma-separated. Blank is the default order. Drag a column's grip in the header's columns menu (or press the up and down arrows on it) to set it; the menu's Default order button, or a reset, clears it." },
    { id: "sass.colLines", cat: "sass", label: "Lines between the SASS columns", type: "bool", default: false,
      page: "index",
      help: "Draw separators between columns without changing row or column sizes." },
    { id: "links.isaBase", cat: "sass", label: "SASS ISA Viewer base URL (blank = auto)", type: "text", default: "",
      agent: false, agentWhy: "where the page's links lead: the person's choice",
      store: G("lps:sass_isa_base", "str"),
      help: "Where a SASS row's link to its ISA page goes. Blank uses the /isa/ beside this CUDA Explorer, a URL points elsewhere, and `off` turns the links off. A row links only when its SM and exact 128-bit encoding are known." },
    { id: "atlas.follow", cat: "sass", label: "ISA Atlas follows the selection", type: "bool", default: true,
      page: "index",
      help: "Follow SASS selection or inline source cursor. Pinning or unapplied atlas edits pause following." },
    { id: "atlas.regs", cat: "sass", label: "Registers when copying as inline SASS", type: "select", default: "binders",
      page: "index",
      options: [{v: "binders", l: /* not a wait: a static register example. */ "binders ($d, $a …)"}, {v: "scratch", l: /* not a wait: a static register example. */ "scratch (V0, D0 …)"}, {v: "literal", l: "as written"}],
      help: "Binders name operand slots; scratch uses V/D/Q/X groups; as written preserves literal registers." },
    { id: "atlas.allPaths", cat: "sass", label: "ISA Atlas shows all paths", type: "bool", default: false,
      page: "index",
      help: "Show every modifier path, dimming unpinned paths. Disabled choices say which pin excludes them." },

    { id: "edit.autoRecompile", cat: "editing", label: "Build automatically when idle", type: "bool", most: true, default: false,
      agent: false, agentWhy: "whether builds and the GPU step after them start by themselves: the person's choice, so the agent runs only what pair.allow lets it",
      page: "index", store: P("autorc"), noPreview: true,
      help: "Build after the idle delay, then run the chosen step. Typing resets the timer. Build-setting changes trigger it too. While it is off, no step runs after any build." },
    { id: "edit.idleSeconds", cat: "editing", label: "Idle delay (s, at least 0.2)", type: "number", default: 0.2,
      min: 0.2, max: 600, step: 0.1, page: "index", store: P("autorcN"),
      help: "How long the editor must stay idle before the automatic build fires: exactly this long, on any GPU, " +
            "and at least 0.2 s (a lower value is raised to 0.2 s). A build that fires mid-word shows its compile " +
            "errors only once the editor has been idle for 0.5 s." },
    { id: "edit.then", cat: "editing", label: "Step after each clean automatic build", type: "select", most: true, runs: true, default: "run",
      agent: false, agentWhy: "what runs on the GPU by itself: the person's choice, so the agent runs only what pair.allow lets it",
      page: "index", store: P("autorun"),
      options: [{ v: "", l: "build only" }, { v: "last", l: "rerun last" }, { v: "run", l: "run" },
                { v: "time", l: "time" }, { v: "ktime", l: "Warp timeline" }, { v: "trace", l: "CUDA trace" },
                { v: "sass_trace", l: "SASS trace" }, { v: "profile", l: "NCU profile" },
                { v: "all", l: "everything" }],
      // a shared GPU offers only the light steps (liveedit.js SHARED_STEPS); a saved heavier one shows as run
      offered: (v) => !(window.LiveEdit && LiveEdit.stepOffered) || LiveEdit.stepOffered(v),
      fallback: "run",
      help: "GPU action after each clean automatic build while auto is on, and after the builds you start too when 'Also on manual builds' is on; with auto off nothing runs after a build. On a shared GPU the choices are build only, rerun last, run and time. Run is untimed; time uses the plan benchmark. The Warp timeline, CUDA trace and SASS trace wait for verification. Rerun last repeats your last Execution action. Everything runs every capture this server offers, in order: time, power, Warp timeline, CUDA trace, SASS trace and NCU profile." },
    // a toggle at the foot of the strip's step select (liveedit.js wireAuto), off by default
    { id: "edit.thenManual", cat: "editing", label: "Also on manual builds", type: "bool", default: false,
      agent: false, agentWhy: "what runs on the GPU after the person's own builds: the person's choice",
      page: "index",
      help: "While auto is on, run the step after each clean build you start (Build, Ctrl/⌘+Enter) too. Off: only automatic builds run it." },
    { id: "edit.cancelStaleAuto", cat: "editing", label: "Cancel stale automatic builds", type: "bool", default: true,
      page: "index",
      help: "Cancel an automatic build when you edit again. Manual builds and builds under about 2.5 s finish normally." },
    { id: "edit.verifyAll", cat: "editing", label: "Verify all functions", type: "bool", default: false,
      page: "index", store: P("verifyall"),
      help: "Prove all functions and ELF sections. Off proves only the selected function; others stay unverified." },
    // Every build the page starts names this mode as its verify (docs/VERIFY_MODES.md, liveedit.js splitModeBody), and
    // a change rebuilds the editable kernel on screen (liveedit.js followSplitMode). build: an agent's go that sets it
    // builds before its kinds run (pairloop.js applySettings). It replaced the bool edit.splitLines (RENAMED_IDS).
    { id: "edit.splitMode", cat: "editing", label: "Split mode", type: "select", default: "full",
      page: "index", build: true,
      options: [{ v: "full", l: "full: split and prove" },
                { v: "quick", l: "quick: one split compile, no proof" },
                { v: "manual", l: "manual: parts fast, prove on demand" },
                { v: "off", l: "off: NVCC's statement lines" }],
      help: "How each of your builds maps SASS to your source. Full compiles the source split into sub-expressions " +
            "and proves the split makes the same machine code, so each SASS row links to the sub-expression it " +
            "came from. Quick split compiles the split once beside the source as written and shows the source's " +
            "own SASS: a row links to its sub-expression where the split made the same instructions, and to " +
            "NVCC's statement line elsewhere, with no proof, split search or background refine. Manual shows the " +
            "parts at once and proves on demand, or when a step needs the proof. Off compiles the source as " +
            "written once, with NVCC's own statement lines. Off used 24 to 37 % less CPU per build than full on " +
            "the three kernels measured, and about half on an eight-kernel file. Changing it rebuilds the kernel " +
            "on screen, and switching back replays the earlier build." },
    // serve/sched_setting.py: the serve's sched_default, saved on the serve (it was this browser's own
    // edit.inlineSassMode, retired below). "" is no setting: the serve's KG_SCHED_DEFAULT, else NVIDIA mimicry.
    { id: "edit.schedPreset", cat: "editing", label: "Stall & Scoreboard Scheduling", type: "select", default: "",
      server: "sched_default", page: "index",
      options: () => {
        // the serve's reply names a KG_SCHED_DEFAULT it was started with; settings.js binds its server's last
        // reply as rt.getServerLast, because its server object lives in that file's closure, not this one's
        let p = {};
        try { p = rt.getServerLast() || {}; } catch (e) { /* settings.js not loaded yet */ }
        const eff = p.sched_default_effective || {};
        const env = eff.env && eff.env !== "nvidia_mimicry" ? eff.env : "";
        const out = [{ v: "", l: env ? env + " (KG_SCHED_DEFAULT)" : "NVIDIA mimicry (default)" }];
        // NVIDIA mimicry by name: over a serve whose KG_SCHED_DEFAULT is another preset, or as saved elsewhere
        if (env || p.sched_default === "nvidia_mimicry") out.push({ v: "nvidia_mimicry", l: "NVIDIA mimicry" });
        return out.concat([{ v: "conservative", l: "conservative" },
                           { v: "conservative_edits", l: "conservative edits (mixed)" },
                           { v: "exact", l: "exact (unverified)" }]);
      },
      help: "Choose each row’s stall count and scoreboard (barrier) waits in its control word. " +
            "NVIDIA mimicry raises predicted stalls only to meet minimums. Conservative adds a margin for dependencies. " +
            "Conservative edits schedules the same way and can set aside findings on unchanged compiler code. " +
            "Exact skips the minimum check and stays unverified. A block or edit can override this server default. " +
            "On a shared server it applies to everyone." },
    { id: "edit.inlineSassOnPressure", cat: "editing", label: "Inline SASS register pressure", type: "select", default: "auto",
      page: "index",
      options: [{ v: "auto", l: "raise the register count (default)" },
                { v: "strict", l: "refuse — never raise it" },
                { v: "grow", l: "always raise it" }],
      help: "Auto fits the block's scratch registers into the current count and raises it only when they do not fit, which can cost warps per SM. Refuse never raises it; always raise skips the fitting. Uniform registers and predicates never grow." },
    { id: "edit.inlineSassPredLiveOut", cat: "editing", label: "Live marker predicates", type: "select", default: "warn",
      page: "index",
      options: [{ v: "warn", l: "patch anyway, and say so (default)" },
                { v: "refuse", l: "refuse the patch" }],
      help: "Warn applies the patch and lists predicates that still look live after the block; refuse blocks it. A register live after the block always needs an out or inout binder." },
    { id: "edit.inlineSassForce", cat: "editing", label: "Force inline SASS (unverified)", type: "bool", default: false,
      agent: false, agentWhy: "it skips the checks on the agent's own SASS: the person's choice",
      page: "index",
      help: "Skip the scheduling and register refusals and mark the build unverified. Parse, opcode, assembler and byte checks still refuse. Meant for synthetic microbenchmarks." },
    { id: "edit.inlineSassSbScope", cat: "editing", label: "Reschedule scope", type: "select", default: "block",
      page: "index",
      options: [{ v: "block", l: "the block only" },
                { v: "program", l: "the whole kernel" },
                { v: "program+stalls", l: "the whole kernel + stalls" }],
      help: "The block only: the compiler's control words stay, though the scheduler may raise a stall or add a wait. The whole kernel: scoreboards are solved again everywhere. + stalls: the compiler's stalls are redone too, up or down. Hand-written spans stay as written, and the scope never widens by itself." },

    { id: "import.follow", cat: "source", group: "Imported kernels", label: "Follow DSL rebuilds", type: "bool", default: true,
      page: "index",
      help: "Reload new DSL builds while preserving selection and scroll. The banner offers a SASS diff. Off leaves new builds in the picker." },

    // A change is an edit, so whether it builds is the edit loop's Auto-build rule; watch.immediate only says when.
    { id: "watch.immediate", cat: "editing", group: "File watch", label: "Build on watched save", type: "bool", default: true,
      page: "index",
      help: "With Auto-build on, saved files build immediately; off waits for the idle delay. Auto-build off only refreshes text. Changes during a build queue one rebuild." },
    // the person's rule for plain watched files and their own typing, and their control over what the agent may run:
    // the agent's table leaves these out (agentWhy)
    { id: "watch.conflict", cat: "editing", group: "File watch", label: "Plain watched-file conflict", type: "select", default: "disk",
      agent: false, agentWhy: "the person's rule for plain watched files",
      page: "index",
      options: [{ v: "disk", l: "the disk wins (undo restores your typing)" },
                { v: "keep", l: "keep your typing; skip the disk change" }],
      help: "For plain watched files and text triggers. Disk wins applies the save; undo restores your typing. Keep skips conflicting changes. A stale JSON request goes back to the agent." },
    { id: "watch.intervalMs", cat: "editing", group: "File watch", label: "File poll interval (ms)", type: "number", default: 1000,
      min: 250, max: 10000, step: 250, page: "index",
      help: "Browser file polling interval. Server file watches push changes instead, and an agent folder polls every 50 ms." },

    // Multi-perf: its steps in order. Hidden since the
    // Overview's [multi-perf] went, because nothing on the page starts this chain any more (nor does
    // edit.then = perf); the key and a stored value stay.
    { id: "perf.steps", cat: "editing", group: "Multi-perf", label: "Multi-perf steps", type: "text", default: "time, ktime, ncu",
      hidden: true, agent: false, agentWhy: "what runs on the GPU by itself: the person's choice, so the agent runs only what pair.allow lets it",
      page: "index",
      help: "Steps in order: run, time, Warp timeline, CUDA trace, SASS trace, NCU profile (or ncu). NCU runs only where this server profiles. The first error stops the rest." },

    // The agent (docs/PAIR_LOOP.md "The protocol"): what a local agent's go may run; the watch popover's Agent row.
    { id: "pair.agent", cat: "editing", group: "Agent", label: "Agent requests", type: "bool", default: true,
      agent: false, agentWhy: "the person's control over the agent",
      page: "index",
      help: "An agent's JSON request in go runs the kinds below. Off: its requests are refused in kscope-state.json; its file edits still land." },
    { id: "pair.allow", cat: "editing", group: "Agent", label: "Agent may run", type: "text",
      default: "time, ktime, ncu, sass_trace, cuda_trace",
      agent: false, agentWhy: "the person's control over the agent",
      page: "index",
      help: "Kinds the agent may ask for: time (which also allows output checks), ktime (Warp timeline), cuda_trace (CUDA trace), sass_trace (SASS trace), ncu. Others are refused as not allowed. Every kind starts on; on Modal each one is a paid GPU job, so switch off under Watch files what the agent should not run. A build is always allowed, and a CPU studio runs no GPU kind." },
    { id: "pair.mode", cat: "editing", group: "Agent", label: "Agent mode", type: "select", default: "fast",
      page: "index",
      options: [{ v: "fast", l: "fast: time first, each result as it lands" },
                { v: "cheap", l: "cheap: reuse, one at a time, stop at a failure" }],
      help: "For requests that name no mode. Fast times first and runs the rest right after. Cheap reuses results this code already has and stops at the first failure." },
    { id: "pair.history", cat: "editing", group: "Agent", label: "History files kept", type: "number", default: 50,
      min: 1, max: 1000, step: 1, page: "index",
      help: "kscope-history/ keeps this many result files; the oldest goes first." },

    { id: "sme.diff", cat: "sass", label: "Side-by-side diff in edit mode", type: "bool", default: true,
      page: "index",
      help: "Original compile left, editable draft right. Off shows only the draft. Draft and undo history survive switching." },
    { id: "sme.showCtrl", cat: "sass", label: "Editable control spans", type: "bool", default: true,
      page: "index", store: G("kscope.sme.showCtrl", "bool01"),
      help: "Show editable {S5 Y W2 R- B0,3} spans. Switching reloads the function; drafts are saved separately for each mode." },
    { id: "sme.ctrlMode", cat: "sass", label: "Control-span mode on Apply", type: "select", default: "auto",
      page: "index", store: G("kscope.sme.ctrlMode", "str"),
      options: [{ v: "auto", l: "auto" }, { v: "pins", l: "pins" }, { v: "manual", l: "manual" }],
      help: "auto: edited control spans are ignored; the scheduler fills changed rows. pins: a changed or !-marked span pins its row; the scheduler solves the rest. manual: every row is pinned as written; no scheduling (the oracle gate still runs)." },
    { id: "sme.autoApply", cat: "sass", label: "Auto-apply SASS", type: "bool", default: true,
      page: "index", store: G("kscope.sme.autoApply", "bool01"),
      help: "Apply after idle through the same oracle gate as Apply. Refusals appear in status. Off disables automatic writes." },
    { id: "sme.autoSecs", cat: "sass", label: "Auto-apply idle delay (s)", type: "number", default: 2,
      min: 0.5, max: 60, step: 0.5, page: "index", store: G("kscope.sme.autoSecs", "numstr"),
      help: "Delay before auto-apply. Rows with live-check errors block it." },
    { id: "sme.lint", cat: "sass", label: "Check changed rows", type: "bool", default: true,
      page: "index",
      help: "Assemble changed rows after idle without writing. Errors block auto-apply. Apply still schedules and oracle-checks the whole function." },
    { id: "sme.lintSecs", cat: "sass", label: "Lint idle delay (s)", type: "number", default: 1,
      min: 0.3, max: 30, step: 0.1, page: "index",
      help: "Delay before checking changed rows. Keep shorter than auto-apply." },
    { id: "sme.afterApply", cat: "sass", label: "Step after each clean SASS apply", type: "select", default: "",
      agent: false, agentWhy: "what runs on the GPU by itself: the person's choice, so the agent runs only what pair.allow lets it",
      page: "index",
      options: [{ v: "", l: "stop" }, { v: "run", l: "run" }, { v: "time", l: "time" },
                { v: "profile", l: "profile" }, { v: "ktime", l: "ktime" }],
      help: "Run the chosen action after manual or automatic Apply. CUDA trace is unavailable because it would measure the stored source instead of patched SASS." },

    ...[
      ["show", "Show the activity graph", true],
      ["warp", "Graph live warps", true], ["cta", "Graph live CTAs", false],
      ["global", "Graph global population", true],
      ["first", "Graph first-finishing SM", false], ["last", "Graph last-finishing SM", false],
      ["selected", "Graph selected SM", false],
      ["exit", "Include exit store block in live population", false],
      ["stalls", "Graph stalled warps", false],
      ["memory", "Graph global-load bandwidth", false],
      ["stats", "Show activity window statistics", true],
    ].map(([key,label,value]) => ({id:"ktime.activity."+key, cat:"ktime", label,
      type:"bool", default:value, page:"index",
      help:"Counts every timed captured warp, whatever the timeline's row limit. Each live curve is a percentage of its own peak, and a CTA lives as long as its captured warps. Stalls count the reference launch's waits, as a percentage of peak live warps."})),
    { id: "ktime.activity.height", cat: "ktime", label: "Graph height (px)",
      type: "number", default: 72, min: 40, max: 600, step: 1, page: "index",
      help: "Height of the plot above the timeline controls, in the pane; Timeline only and full window draw no graph. The graph's hide graph button, or Show the activity graph, hides it completely." },
    { id: "ktime.activity.sm", cat: "ktime", label: "Selected SM", type: "number",
      default: 0, min: 0, max: 65535, step: 1, page: "index",
      help: "SM index for the graph's independent selected-SM series. Does not filter timeline rows." },
    { id:"ktime.activity.scale", cat:"ktime", label:"Population units", type:"select", default:"peak", page:"index",
      options:[{v:"peak",l:"% of observed peak"},{v:"capacity",l:"% of hardware capacity"},{v:"count",l:"Absolute count"}],
      help:"Hardware capacity is the capture's SM count times the warp or CTA limit per SM of the capture's arch. The SM count comes from the capture, else from the GPU catalog. Where a value is unknown, the graph says so and draws no capacity %. Only captured warps count; nothing is extrapolated. The CTA limit ignores register and shared-memory limits." },
    { id:"ktime.activity.bandwidthUnit", cat:"ktime", label:"Bandwidth units", type:"select", default:"tb", page:"index",
      options:[{v:"tb",l:"TB/s"},{v:"device",l:"% of GPU bandwidth"},{v:"peak",l:"% of observed peak"}],
      help:"The GPU's bandwidth is the peak of the GPU catalog entry that names the board that ran. A B200 or B300 without one uses 8 TB/s. Where the bandwidth is unknown, the graph says so and draws no percentage. Per-SM percentages are shares of the whole GPU's bandwidth. Returned bytes are estimates, placed at the end of the wait that consumes them, and DRAM figures assume every load misses L1 and L2." },
    { id:"ktime.activity.memoryWarp",cat:"ktime",label:"Bandwidth warp ID",type:"text",default:"",page:"index",
      help:"Blank includes every captured warp. A global warp ID restricts bandwidth curves to that warp, without changing the live population curves." },
    { id:"ktime.activity.memoryTiming",cat:"ktime",label:"Bandwidth timing",type:"select",default:"aligned",page:"index",
      options:[{v:"aligned",l:"Aligned timeline"},{v:"reference",l:"Reference launch only"}],
      help:"Aligned timeline adds the load samples of every capture shard at their merged positions, which line up only approximately across launches. Reference launch only leaves those samples out." },
    { id: "ktime.activity.window", cat: "ktime", label: "Bandwidth rolling window (cycles)",
      type: "number", default: 100, min: 1, max: 10000000, step: 1, page: "index",
      help: "The cycles each point of a bandwidth curve averages its returned bytes over." },
    { id: "ktime.types", cat: "ktime", label: "Capture types", type: "kttypes", default: [], page: "index",
      help: "Define which waits and inline blocks get clocks. Duplicate a built-in type to edit. Captures retain expanded points; the separate ⚑ toggle controls marks." },
    { id: "ktime.ultraDense", cat: "ktime", label: "Ultra-dense timeline", type: "bool",
      default: false, page: "index",
      help: "Use 1.5 px warp rows instead of 15 px. Click a row to expand it; minus collapses it." },
    { id: "launch.checkSeeds", cat: "launch", label: "Random seeds to check", type: "number",
      default: 3, min: 0, max: 16, step: 1, page: "index", capability: "allow_run",
      help: "A compare also runs both sides on this many fresh random seeds, after your own inputs, and judges every element of every output on each. The run fails when any seed fails, and its note names that seed. A seed on which the GPU could not check every element is named as not checked. Each seed adds one run of both sides, and timing comes from your own inputs only. 0 checks your inputs only (max 16)." },
    { id: "launch.nonfinite", cat: "launch", label: "NaN and Inf values to check", type: "number",
      default: 3, min: 0, max: 96, step: 1, page: "index", capability: "allow_run",
      help: "A compare also runs one more input set with this many special values at seeded places in each generated float input, taking NaN, +Inf and -Inf in turn (3 puts one of each). Each NaN, +Inf and -Inf must come out exactly where the other side has the same one, and every other element must be within tolerance. The run fails when this set fails, and its note names it; if the GPU cannot judge it whole, it is named as not checked. It adds one run of both sides. 0 turns it off (max 96)." },
    // The defaults are fixed counts, the same on every serve: the first 10 values of each input and
    // the first 65,536 of each output. A choice equal to the default is never stored, so a person who never picked one,
    // or picked the old default "plan", reads the new defaults; any other stored choice stays.
    ...["inputs", "outputs"].map(role => ({
      id: "launch.readback." + role, cat: "launch", label: (role === "inputs" ? "Input" : "Output") + " readback",
      type: "select", default: role === "inputs" ? "10" : "65536", page: "index", capability: "allow_run",
      accepts: readbackAccepts,
      options: () => readbackOptions(rt.readStored(BY_ID.get("launch.readback." + role))),
      validate: (v) => (typeof v === "string" && readbackAccepts(v) ? null
        : "one of " + READBACK_FIXED.map(o => JSON.stringify(o.v)).join(", ") + ", or a count of elements as a string"),
      help: "How many leading elements of each buffer the run reads back, judges and answers with, at most the whole buffer (percentages round up); its .h5 keeps them all of each input and, of each output, as many as Saved outputs or the plan's saved key allows. By default, the first 10 of each input and the first 65,536 of each output; Plan keeps the plan's readback where it sets one. Outputs include inout buffers. Compares judge every element on the GPU server where it can, and a check that saw only part of a buffer says unverified, never pass. A run that would bring back more than the result budget (64 MiB, or 8 MiB from a Modal-hosted GPU server) keeps fewer values, the inputs first, and the save line says what it keeps." })),
    // Off by default: keeping whole buffers "just in case" is opt-in, so a run saves only its
    // readback values and KernelBox parks nothing for a later fetch. launchrules.js falls back to the same value.
    { id: "launch.readback.storage", cat: "launch", label: "Full buffers in H5", type: "select", default: "selected",
      page: "index", capability: "allow_run",
      options: [{ v: "auto", l: "Auto (<1 MiB)" }, { v: "full", l: "On" }, { v: "selected", l: "Off" }],
      help: "Off, the default, keeps only the readback elements. Auto keeps whole buffers when they total under 1 MiB. On copies and hashes whole buffers (slower, within server limits). Of each output, the .h5 still keeps only the first values Saved outputs or the plan's saved key allows. With readback off nothing is kept. Expected checks run either way." },
    // The serve's keep_previous_h5 (serve/run_h5.py keep_count), per person, under the server's keep_previous_h5_max;
    // the save popover's select mirrors it (h5store.js keepRowHtml). "true" is every run's; an older page's false reads
    // as the default.
    { id: "h5.keepPrevious", cat: "launch", label: "Keep previous H5", type: "select", default: "1",
      server: "keep_previous_h5", page: "index", wire: countWire, accepts: countAccepts(0),
      options: () => countOptions("h5.keepPrevious", KEEP_PREVIOUS_FIXED, runsWords),
      capWords: keepCapWords,
      help: "How many earlier runs' .h5 files each kernel keeps besides its newest run's. By default, 1: each new run deletes its kernel's older .h5 files except the previous run's. Runs and their results stay, and a compare against a run whose .h5 is gone says so. A server may keep fewer for you (3 on a public server)." },
    // The serve's saved_outputs (serve/run_h5.py saved_caps): what a run's .h5 keeps of each output, never what the run
    // reads back, judges or answers. A plan's own `saved` key may keep more (planhelp.js).
    { id: "h5.savedOutputs", cat: "launch", label: "Saved outputs", type: "select", default: "256",
      server: "saved_outputs", page: "index", wire: countWire, accepts: countAccepts(1),
      options: () => countOptions("h5.savedOutputs", SAVED_OUTPUTS_FIXED, (v) => "first " + counted(v)),
      capWords: (c) => (c.value === true ? "" : Number(c.value) === 1 ? "at most this server's first value"
        : "at most this server's first " + counted(c.value) + " values"),
      help: "How many leading values of each output a run's .h5 keeps, with its reference and differences. By default, the first 256. The run still reads back, judges and answers with every value Output readback brings back; only the file keeps fewer. A plan that needs more names its own saved count. Where this server allows more, choose more and run again to see the rest of an output in the H5 Explorer." },
    // The H5 Explorer's H5Web Matrix: the notation and cell width the reader picked there (h5view.js matrixFor)
    { id: "h5.h5webNotation", cat: "layout", label: "H5Web Matrix notation (last picked)", type: "text", default: "",
      hidden: true, page: "index", help: "The notation the H5Web Matrix opens with: Exact, Scientific or Auto, as you last picked it there. Blank is Exact, every digit of the stored value." },
    { id: "h5.h5webCellWidth", cat: "layout", label: "H5Web Matrix cell width (last set)", type: "number", default: 0,
      min: 0, hidden: true, page: "index", help: "The Matrix cell width you last set in H5Web, in pixels. 0 is H5Web's own width, widened to fit every digit while the notation is Exact." },
    { id: "launch.profileMode", cat: "profile", label: "NCU profile mode", type: "select", default: "full_no_pm",
      page: "index", store: P("lp.profmode"), capability: "execution.configured",
      options: () => PROF_MODES.map(m => ({ v: m, l: m })),
      help: "full_no_pm is the default: the full set without PM sampling, whose timelines make a long kernel's report large. When NCU cannot finish it in time, the press profiles again as hardware, which leaves out the passes that instrument the SASS (except on a public serve, which says to choose hardware). metrics is the cheapest. full_no_pm, full, detailed and sections collect SASS stall samples." },
    { id: "launch.profileReport", cat: "profile", label: "Keep the raw .ncu-rep report", type: "bool", default: true,
      page: "index", store: P("lp.profreport"), capability: "execution.configured",
      held: () => rt.get("launch.profileAutoDownload") === true
        ? "Auto-download .ncu-rep is on, so every profile keeps its .ncu-rep" : "",
      repaintOn: ["launch.profileAutoDownload"],
      help: "Keep the .ncu-rep for Nsight Compute. Older servers may refuse; disable report capture there." },
    // dlready.js; its box sits beside the NCU profile card's .ncu-rep download (outputpane_profile.js)
    { id: "launch.profileAutoDownload", cat: "profile", label: "Auto-download .ncu-rep", type: "bool", default: false,
      agent: false, agentWhy: "it writes files to the person's computer: the person's choice",
      page: "index", capability: "execution.configured", ncu: true,
      help: "Save each new NCU profile's .ncu-rep to your computer as soon as it exists. A profile then keeps its .ncu-rep. If the browser blocks the download, the download button beside it saves the same file." },
    { id: "launch.planComments", cat: "launch", label: "Annotated generated plans", type: "bool", default: false,
      page: "index", store: P("lp.plancomments"),
      help: "Annotate generated plans with parameter types, roles and vocabulary. Off keeps only the header." },
    // launchedit.js: the plan editor's suggestions (planhelp_editor.js) open as you type; Ctrl+Space opens them either way
    { id: "launch.planSuggest", cat: "launch", label: "Suggest plan keys as you type", type: "bool", default: true,
      page: "index",
      help: "While you type in the plan editor, list the keys and values that fit at the cursor, each with a line of help. Ctrl+Space lists them either way." },
    { id: "output.afterRun", cat: "launch", label: "Tab after run", type: "select", most: true, runs: true, default: "target",
      page: "index", store: G("op:after"),
      options: () => AFTER_CHOICES.map(c => ({ v: c, l: UICaps.outputLabel(c) })),
      help: "Target results opens the section for the action: Overview for Run, Timing for Perf or Power, or the matching trace or profile. Errors open Logs. Stay here preserves the tab; tab-local actions stay put." },
    // The Power phases' bounds and defaults are the KernelBox server's: installPhasedBounds takes them from /api/status's
    // phased_timing block into these specs, which the Timing tab's Perf & power settings read (benchform.js). The
    // phases themselves are the launch plan's (bench.phased), so these hold no value of their own and stay out of the
    // dialog.
    { id: "timing.phasedIdleMs", cat: "profile", label: "Idle warm-up (ms)", type: "number", page: "index", hidden: true,
      agent: false, agentWhy: "server bounds for plan.bench.phased.idle_ms; save the launch plan to change its value",
      capability: "phased_timing.schema", short: "idle", phasedKey: "idle_ms", step: 1,
      help: "Custom phases: one warp sleeps on the GPU this long just before the measured launches, so the clocks wake up; 0 skips it." },
    { id: "timing.phasedMeasureMs", cat: "profile", label: "Measured phase (ms)", type: "number", page: "index", hidden: true,
      agent: false, agentWhy: "server bounds for plan.bench.phased.measure_ms; save the launch plan to change its value",
      capability: "phased_timing.schema", short: "measure", phasedKey: "measure_ms", step: 1,
      help: "Custom phases: how long the kernel runs back to back while it is timed." },
    { id: "timing.phasedIntervalMs", cat: "profile", label: "Interval (ms)", type: "number", page: "index", hidden: true,
      agent: false, agentWhy: "server bounds for plan.bench.phased.interval_ms; save the launch plan to change its value",
      capability: "phased_timing.schema", short: "interval", phasedKey: "interval_ms", step: 1,
      help: "Custom phases: the measured phase is timed in intervals this long, each with its own time per launch and power; 0 times it as one interval. It may not exceed the measured phase." },
    { id: "timing.phasedPreMs", cat: "profile", label: "Pre phase: settle wait (ms)", type: "number", page: "index", hidden: true,
      agent: false, agentWhy: "server bounds for plan.bench.phased.pre_ms; save the launch plan to change its value",
      capability: "phased_timing.schema", short: "pre", phasedKey: "pre_ms", step: 1,
      help: "Custom phases: the longest the GPU waits idle for power and temperature to settle before the run; it ends early once they have." },
    { id: "timing.phasedPostMs", cat: "profile", label: "Post phase: cool-down reads (ms)", type: "number", page: "index", hidden: true,
      agent: false, agentWhy: "server bounds for plan.bench.phased.post_ms; save the launch plan to change its value",
      capability: "phased_timing.schema", short: "post", phasedKey: "post_ms", step: 1,
      help: "Custom phases: how long power and clocks are read after the measured phase, with the GPU idle." },
    // Power capture cards can retain the user's disclosure preference across reloads.
    { id: "timing.ledgerCount", cat: "profile", group: "Timing", label: "Timing history runs shown", type: "number",
      default: 20, min: 2, max: 200, step: 1, page: "index",
      help: "Recent benchmark runs shown below Kernel Time, including the history graph." },
    { id: "timing.powerCard", cat: "profile", label: "Power & clocks card open", type: "bool", default: false,
      hidden: true, page: "index" },
    { id: "timing.ncuClock", cat: "profile", label: "NCU clock control", type: "select", default: "auto", page: "index",
      options: [{v:"auto",l:"Base clocks, or unchanged if the host refuses"},{v:"base",l:"Base clocks only"},
                {v:"boost",l:"Boost clocks (NCU)"},{v:"none",l:"Leave clocks unchanged"}],
      help: "For NCU profiles only. The default locks the base clock, or, on a host that refuses the lock (every Modal GPU today), leaves the clocks unchanged and says so. Base clocks only fails on such a host. Boost needs an Nsight Compute version that supports it. On a GPU whose clocks the host fixed, the default and Leave clocks unchanged profile at those clocks, and Base and Boost fail. Each profile records the clock policy and the measured clock." },
    { id: "timing.ncuCache", cat: "profile", label: "NCU cache control", type: "select", default: "all", page: "index",
      options: [{v:"all",l:"flush each pass"},{v:"none",l:"keep warm"}],
      help: "For NCU profiles only. Flush empties the caches before each of ncu's replay passes, so every pass starts cold and the passes agree. Keep warm leaves what the previous pass loaded, which is closer to a kernel launched back to back, but the passes can then differ. Each profile records which it used." },
    { id: "output.sol.enabled", cat: "profile", label: "Show Speed of Light metrics", type: "bool", default: true, page: "index" },
    { id: "output.sol.achievablePct", cat: "profile", label: "Achievable GPU peak (%)", type: "number", default: 90, min: 1, max: 100, page: "index" },
    { id: "output.sol.workloads", cat: "profile", label: "SOL workload counts by launch", type: "json", default: {}, hidden: true, page: "index" },
    { id: "output.sol.overrides", cat: "profile", label: "SOL ceilings by recorded GPU", type: "json", default: {}, hidden: true, page: "index" },
    // zero: what 0 means, which the dialog's empty box says in its place (settingsdialog.js boxText).
    // A speed-of-light number left at 0 is not set: with none set, the default method is automatic (timingpane.js
    // solConfig), and under another method a 0 is one the card asks for, so "not set" is true in every method.
    { id: "output.sol.timeUs", cat: "profile", label: "Ideal SOL time (µs)", type: "number", default: 0, min: 0, zero: "not set", page: "index" },
    { id: "output.sol.peak", cat: "profile", label: "Performance at 100% SOL", type: "number", default: 0, min: 0, zero: "not set", page: "index" },
    { id: "output.sol.unit", cat: "profile", label: "Performance unit", type: "text", default: "TFLOPS", page: "index" },
    { id: "output.sol.overheadUs", cat: "profile", label: "Remove fixed overhead (µs)", type: "number", default: 0, min: 0, zero: "none", page: "index" },
    { id: "output.sol.mode", cat: "profile", label: "State the SOL ideal", type: "select", default: "", page: "index",
      options: [{v:"",l:"Automatic / saved ideal"},{v:"auto",l:"Automatic GPU ceilings"},{v:"work",l:"Legacy bytes / FLOPs"},{v:"time",l:"Explicit ideal time"}] },
    { id: "output.sol.bytesMB", cat: "profile", label: "SOL data moved (MB)", type: "number", default: 0, min: 0, zero: "not set", page: "index" },
    { id: "output.sol.gflop", cat: "profile", label: "SOL work (GFLOP)", type: "number", default: 0, min: 0, zero: "not set", page: "index" },
    { id: "output.sol.bwGBs", cat: "profile", label: "SOL peak bandwidth (GB/s)", type: "number", default: 0, min: 0, zero: "not set", page: "index" },
    { id: "output.sol.tflops", cat: "profile", label: "SOL peak compute (TFLOPS)", type: "number", default: 0, min: 0, zero: "not set", page: "index" },
    { id: "output.traceWarp", cat: "trace", label: "CUDA trace warps", type: "text", default: "0",
      page: "index", store: G("op:warp"), capability: "allow_run",
      help: "An index, `all` for every warp (may overflow the record budget), or a set: `blocks=0,17,40 in_block=0,3` is warps 0 and 3 of blocks 0, 17 and 40." },
    { id: "output.traceIters", cat: "trace", label: "Block trace loop iterations", type: "number", default: 1, min: 1, max: 64,
      step: 1, norm: Math.round,   // a count: 1.9 must not read 1.9 and send 1
      page: "index", store: G("op:iters"), capability: "allow_run",
      help: "How many loop iterations a block trace keeps per point and thread. 1 keeps the last one (a longer loop " +
        "shows `loop truncated`). N keeps the first N, but each probe then loads a counter, so in a file with a " +
        "__sass__ block the trace can refuse where 1 works. The whole-kernel CUDA trace ignores this." },
    { id: "output.traceOps", cat: "trace", label: "CUDA trace records CUDA operations", type: "bool", default: true,
      page: "index", store: G("op:ops"), capability: "allow_run",
      help: "On a kernel with __sass__ blocks, the CUDA trace records every CUDA operation outside the blocks " +
        "as well as each block's inputs and outputs, on both the SASS and the else side. Off records the blocks " +
        "and __trace__ calls alone, which builds faster and leaves the scheduler the most room." },
    { id: "output.traceLines", cat: "trace", label: "CUDA trace lines", type: "text", default: "",
      page: "index", store: G("op:lines"), capability: "allow_run",
      // the press's own parser decides (launchrules.js parseLineRange), so the box never holds what a press refuses
      validate: v => {
        try {
          if (typeof v !== "string") throw new Error("not text");
          if (typeof LaunchRules !== "undefined" && LaunchRules.parseLineRange) LaunchRules.parseLineRange(v);
          else if (!/^\s*(\d+(\s*-\s*\d+)?)?\s*$/.test(v)) throw new Error("not a range");
          return null;
        } catch (e) { return "a line, a range like 12-40 (first no more than last), or blank for every line"; }
      },
      help: "Which source lines' CUDA operations a trace of a kernel with __sass__ blocks records: `12-40`, one " +
        "line, or blank for every line. The blocks' own values are recorded whatever the range." },
    // the CUDA Trace's value columns, set beside its warp and lanes (waveform.js); 0 is automatic
    { id: "trace.colMin", cat: "trace", group: "CUDA trace", label: "CUDA trace narrowest column (px)", type: "number",
      default: 0, min: 0, max: 400, step: 1, norm: Math.round, zero: "auto", page: "index",
      help: "The narrowest a lane's value column is drawn, in px. 0 is automatic: 72, 56 or 44 px for up to 8, 16 " +
        "or 32 lanes." },
    { id: "trace.colMax", cat: "trace", group: "CUDA trace", label: "CUDA trace widest column (px)", type: "number",
      default: 0, min: 0, max: 400, step: 1, norm: Math.round, zero: "no limit", page: "index",
      help: "The widest a lane's value column is drawn, in px. A longer value is cut short, and its hover card " +
        "shows it whole. 0 is no limit." },
    { id: "sasstrace.first", cat: "trace", label: "First warp", type: "number", default: 0, min: 0,
      page: "index", capability: "allow_run",
      help: "The global index of the first traced warp (block-major: warp = linear block × warps per block + warp in block)." },
    { id: "sasstrace.count", cat: "trace", label: "Warps", type: "text", default: "auto",
      page: "index", capability: "allow_run",
      validate: v => /^\s*(auto|[1-9]\d?)\s*$/i.test(String(v)) && (String(v).trim().toLowerCase() === "auto" ||
        +v <= 64) ? null : "auto, or a number of warps from 1 to 64",
      help: "`auto` traces every warp of block 0, up to 8, in whole MMA warpgroups, or only First warp when that " +
        "is not 0. A number traces that many consecutive warps from First warp; a warpgroup range must be complete." },
    { id: "sasstrace.cta", cat: "trace", label: "Block", type: "text", default: "",
      page: "index", capability: "allow_run",
      help: "Blank uses First warp / Warps. Otherwise select a block by linear index or x,y,z, then Warp in block. A set of warps goes here whole: `blocks=0,17,40 in_block=0,3` is warps 0 and 3 of blocks 0, 17 and 40." },
    { id: "sasstrace.warpInCta", cat: "trace", label: "Warp in block", type: "text", default: "0",
      page: "index", capability: "allow_run",
      help: /* not a wait: a code example or abbreviated explanation. */ "With Block: the warp in that block (0, 1, ...), or `all` for every warp of the block." },
    { id: "sasstrace.captureMode", cat: "trace", label: "Capture mode", type: "select", default: "checked",
      page: "index", capability: "allow_run",
      options: [{ v: "checked", l: "checked: base runs + numeric gate" },
                { v: "crash", l: "crash: read even if the kernel faults or hangs" }],
      help: "Checked compares outputs with two baseline runs and refuses a mismatch. Crash uses a 10 s watchdog and reads the records even after a fault or hang; with ustgr it fences every record." },
    { id: "sasstrace.fence", cat: "trace", label: "Fence after each record", type: "select", default: "none",
      page: "index", capability: "allow_run",
      options: [{ v: "none", l: "none" }, { v: "gpu", l: "gpu (__threadfence)" },
                { v: "sys", l: "sys (__threadfence_system)" }],
      help: "Flush each record before the next instruction. Slower; also orders kernel memory traffic and can hide races." },
    { id: "sasstrace.ringBytes", cat: "trace", label: "Records per warp", type: "select", default: "auto",
      page: "index", capability: "allow_run",
      options: [{ v: "auto", l: "Auto" },
                { v: "8192", l: "16 (8 KiB: a wrap test)" }, { v: "65536", l: "128 (64 KiB)" },
                { v: "262144", l: "512 (256 KiB)" }, { v: "1048576", l: "2,048 (1 MiB)" },
                { v: "4194304", l: "8,192 (4 MiB)" }, { v: "16777216", l: "32,768 (16 MiB)" }],
      help: "Each warp keeps this many records (512 bytes each) and counts the rest. Auto keeps enough for every " +
        "pass code with no loop can make (one, or up to 32 where branches split the warp), or 256 passes through " +
        "a loop, within the read-back budget the traced warps " +
        "share (128 MiB on a server that returns large results, 64 MiB on a self-hosted GPU server, else 16 MiB through Modal). Fewer read back faster." },
    { id: "sasstrace.keep", cat: "trace", label: "When a warp's records are full", type: "select", default: "auto",
      page: "index", capability: "allow_run",
      options: [{ v: "auto", l: "First, or newest after a crash" },
                { v: "first", l: "First records" }, { v: "newest", l: "Newest records" }],
      help: "Which records a full warp keeps. The first show how a run began; the newest show where it got to. " +
        "Auto keeps the first, or the newest when the capture reads a crashed or hung kernel. " +
        "Either way the pane says how many were dropped." },
    { id: "sasstrace.reads", cat: "trace", label: "Registers read", type: "select", default: "memory",
      page: "index", capability: "allow_run",
      options: [{ v: "memory", l: "Load and store addresses" },
                { v: "all", l: "Every register read" },
                { v: "none", l: "None" }],
      help: "Records the registers a row reads, before it runs. Load and store addresses: the registers each load " +
        "and store reads, so the pane gives each lane's address. Every register read: all of them, on every row. " +
        "None: only what each row writes. More reads mean more records." },
    { id: "sasstrace.memory", cat: "trace", label: "Memory addresses", type: "select", default: "off",
      page: "index", capability: "allow_run",
      options: [{ v: "off", l: "Off" }, { v: "map", l: "Map, every warp" },
                { v: "log", l: "Every access, some blocks" }],
      help: "A map shows each buffer's bytes read and written; every access lists each address for the blocks the " +
        "budget holds. The map runs every warp of the grid and records no row, so the warp, row and ring settings " +
        "do not apply; Export map CSV gives each buffer's unique bytes and merged ranges, reads and writes apart. " +
        "Every access records only the load and store addresses of the warps, blocks and rows chosen above (whole " +
        "blocks from block 0 when Warps is auto), and the pane's export CSV cuts them by row, warp and lane." },
    { id: "sasstrace.blocks", cat: "trace", label: "Only the __sass__ blocks' rows", type: "bool", default: false,
      page: "index", capability: "allow_run",
      help: "Record only the rows your __sass__ blocks became, in every copy the compiler made of them. Much less " +
        "data and slowdown than every row." },
    { id: "sasstrace.lanes", cat: "trace", label: "Lanes shown", type: "text", default: "all",
      page: "index",
      help: "Downloaded lanes: all, 0-7 or 0,5,31. Every capture records all 32 lanes; fewer lanes here download less data. Invalid syntax refuses." },
    { id: "sasstrace.range", cat: "trace", label: "Rows recorded", type: "text", default: "",
      page: "index", capability: "allow_run",
      help: /* not a wait: it quotes a menu item's name. */ "Blank records every row. lo-hi records rows lo up to but not including hi (the original kernel's rows, counted from 0: the SASS pane's #19 is row 18), for less data and less ring wrapping, and several ranges, such as 120-140, 300-310, record the rows of each. The SASS pane's ⚑ menu adds ranges too (SASS trace rows from here…, then the end row) and draws the rows as a bar on the ⚑ cell's right edge. A malformed range refuses." },
    { id: "sasstrace.profile", cat: "trace", label: "Store profile", type: "select", default: "auto",
      page: "index", capability: "allow_run",
      options: [{ v: "auto", l: "auto (vector)" }, { v: "vector", l: "vector: per-lane 16-byte records" },
                { v: "ustgr", l: "ustgr: uniform metadata stores, slower (sm_100a/103a)" },
                { v: "dead", l: "dead: no fresh registers, rows short of free ones spill to the stack (sm_100a/103a/120a)" }],
      help: "How each record is written. Vector needs 7 spare registers. Ustgr needs 4, but its stores can slow the kernel and change its memory ordering. Dead needs none: it borrows free registers, saves live ones to the stack where it must, and skips a row it cannot cover. Auto picks vector and warns when register pressure forces another." },
    { id: "sasstrace.format", cat: "trace", label: "Value format", type: "select", default: "auto",
      page: "index",
      options: [{ v: "auto", l: "auto (by type)" }, { v: "hex", l: "raw hex" }, { v: "u32", l: "unsigned" },
                { v: "i32", l: "signed" }, { v: "f32", l: "float" }, { v: "f16x2", l: "half ×2" },
                { v: "bf16x2", l: "bfloat16 ×2" }],
      help: "Auto types each value by the instruction that writes it, else the first that reads it, else a load's " +
        "C++ type; a guess is marked ?. Pairs show 64 bits. Hover always includes raw hex." },
    { id: "sasstrace.wide", cat: "trace", group: "SASS trace", label: "64-bit values", type: "select", default: "64",
      page: "index", options: [{ v: "64", l: "one value" }, { v: "32", l: "two 32-bit halves" }],
      help: "How the auto format shows a 64-bit value in a register pair: one value on the low register's record, or " +
        "each register's 32-bit half on its own record. A 128-bit load always shows its four 32-bit words." },
    { id: "sasstrace.columns", cat: "trace", label: "SASS trace columns", type: "json", default: {}, hidden: true,
      page: "index", help: "The SASS trace table's hidden and resized columns: {hidden: [ids], widths: {id: px}}, with the " +
        "ids where (file:line), src (source), n (#), row, sass, dest, act (active), and lane for every lane. A click on a " +
        "column's name hides it and its + chip shows it again; a drag on a header's right edge resizes it, and a " +
        "double-click on that edge forgets the width." },
    { id: "trace.intFormat", cat: "trace", group: "SASS trace", label: "Integers in auto", type: "select",
      default: "dec", page: "index", hint: "Decimal (addresses too), or hex.",
      options: [{ v: "dec", l: "decimal" }, { v: "hex", l: "hex" }],
      help: "How the auto format shows the values it types as integers, addresses included." },

    // A pointer, never a second compile editor (docs/LAUNCH_SETTINGS.md).
    { id: "compiler.open", cat: "compiler", label: "Compile settings for this kernel", type: "action",
      button: "Open the Compiler tab", page: "index",
      action: () => {
        if (window.KSettingsDialog) KSettingsDialog.close();
        if (window.CompilePane) CompilePane.open();
      },
      help: "Edit fast math, register limits and NVCC flags in Execution → Compiler. GPU selects arch; Source selects forced unroll." },

    { id: "history.view", cat: "history", label: "History projection", type: "select", default: "timeline",
      page: "index",
      options: [{ v: "timeline", l: "timeline" }, { v: "runs", l: "runs" }, { v: "experiments", l: "experiments" }, { v: "activity", l: "activity" }],
      help: "Timeline: runs and optional builds. Runs: newest-first execution catalog. Experiments: branch tree. Activity: filterable event feed." },

    // serve/history_merge.py: saved on the serve, read per build.
    { id: "history.mergeBuilds", cat: "history", label: "Merge untouched builds (min)", type: "number",
      default: 2, min: 0, max: 120, step: 1, server: "history_merge_builds_min", page: "index",
      help: "Back-to-back builds that nothing used within this many minutes merge into the last one. Runs, bookmarks and explicit steps never merge. The builds in between leave History and undo but stay in Versions and Preview. 0 turns merging off. Saved on the server: yours alone on a server of your own, and shared by every browser on a shared one." },
    // retention.py: one nested settings.json object, so it is one spec whose value is the serve's whole retention
    // payload ({stored, policy, defaults, last}); retention.js draws its rows (docs/SETTINGS.md "Version retention").
    { id: "history.retention", cat: "history", label: "Version retention", type: "retention", default: null,
      server: "retention", page: "index",
      help: "Which old versions the server may thin (delete their artifact and cubin bytes, keep their History row), and when: " +
        "mode, keep-all window, thinning tiers, caps per kernel, project and server, check interval, overrides, a preview " +
        "and the deletion log. Protected states never go. Shared server setting." },

    // fixedWhy: the one sentence that says why a row this serve keeps fixed stays the owner's,
    // as the tip of its "Set by this server's owner" and the last paragraph of its help (settingsdialog.js)
    { id: "server.defaultBoundary", cat: "server", gpu: true, label: "KernelBox server", type: "select", default: "",
      server: "default_boundary",
      fixedWhy: "Fixed on this server: the owner chooses the GPU server your work goes to by default, because a " +
        "billed one charges the owner and a dedicated one makes other people's runs wait.",
      options: () => {
        const B = window.Boundary, names = (B && B.boundaries && B.boundaries()) || [];
        // a person reads the variable's name as a broken label, so it is named in the row's help only
        const out = [{ v: "", l: "This server's default" }];
        names.forEach(b => out.push({ v: b.name, l: b.name + (b.label && b.label !== b.name ? " — " + b.label : "") }));
        return out;
      },
      help: "The KernelBox server that runs kernels; its catalog lists the GPUs. Shared by every browser. When it is down, runs fail rather than fall back. A request can name another. This server's default is the KBOX_MCP_URL endpoint." },
    { id: "server.defaultGpu", cat: "server", gpu: true, label: "Default GPU", type: "select", default: "",
      server: "default_gpu_type",
      // on a person's serve, which sends ceilings, the default GPU is fixed only where no price says what is cheaper
      // (auto, an unpriced board, a count such as "B200:2", or a catalog it cannot read)
      fixedWhy: (st) => (st && st.setting_ceilings ? "Fixed on this server: its default GPU is not one GPU the " +
        "catalog prices, so no other GPU can be shown to cost less." : ""),
      // a GPU is refused for its price or for its arch (handler_api._gpu_type_dearer): words true of both
      capWords: (c) => "this server's " + c.value + ", or a GPU of its arch that costs no more per hour",
      options: () => {
        const B = window.Boundary, cat = B && B.catalog && B.catalog();
        // a local server's board under its own name (boundary.js gpuName); the value stays the catalog label
        const nm = (gt) => (B && B.gpuName ? B.gpuName(gt) : gt);
        // a person's "" is the server's own GPU, which the serve saves for them (handler_api.CAPPED_KEYS)
        const cap = rt.settingCeiling("server.defaultGpu");
        const out = [cap ? { v: "", l: "this server's" + (cap.value ? " (" + nm(cap.value) + ")" : "") }
          : { v: "", l: "auto" + (cat && cat.default_gpu_type ? " (" + nm(cat.default_gpu_type) + ")" : "") }];
        ((cat && cat.gpus) || []).forEach(g => {
          if (g.selectable === false) return;
          const n = nm(g.gpu_type);
          out.push({ v: g.gpu_type, l: n !== g.gpu_type ? n
            : g.gpu_type + (g.display_name && g.display_name !== g.gpu_type ? " — " + g.display_name : "") });
        });
        return out;
      },
      help: "Shared default GPU. Its arch drives compilation/analysis; actions may override the GPU. Choices come from the live catalog." },
    { id: "server.compileOnly", cat: "server", gpu: true, label: "Compile only (no GPU run)", type: "select", default: "",
      server: "compile_only_arch",
      options: () => {
        const B = window.Boundary, arches = (B && B.compileArches && B.compileArches()) || [];
        return [{ v: "", l: "off — builds follow the GPU" }].concat(arches.map(a => ({ v: a, l: a })));
      },
      help: "Compile for this arch; all GPU actions refuse. Shared by browsers and agents. Also available from the GPU chip." },
    // One setting, two faces: this row and the GPU chip's select (boundary.js), with the chip's choices.
    // "" is the boundary's own window: saving it resets the pool, which a chosen window otherwise outlives.
    // custom: the dialog's seconds box (settingsdialog.js); note: the cost line under it, repainted as the value, the
    // default GPU (repaintOn) or the boundary's answer (repaintEvent, boundary.js) changes.
    { id: "server.keepWarm", cat: "server", gpu: true, label: "Keep GPU warm", type: "select", most: true, default: "",
      server: "gpu_keep_warm_s", wire: (v) => (v === "" ? null : Number(v)), fmt: keepWarmLabel,
      fixedWhy: "Fixed on this server: the GPU's keep-warm time is one setting of the pool everyone shares, so " +
        "only the owner sets it.",
      options: () => keepWarmOptions(),
      custom: { v: KEEP_WARM_CUSTOM, min: 0, max: KEEP_WARM_MAX_S, parse: keepWarmSeconds,
                why: KEEP_WARM_WHY, note: keepWarmTypedNote },
      note: keepWarmNote, repaintOn: ["server.defaultGpu"], repaintEvent: "kscope:keepwarm-info",
      help: "How long the default GPU's pool stays up after a run, so the next run starts warm; other GPUs keep the server's own window. The default is the boundary's own window, 0 s lets the GPU go at once (Modal keeps it about 2 s), and custom takes any whole number of seconds from 0 to 600. Idle time is billed at the GPU's price, and the line under the choice says what one run's idle time costs. " +
            (idleTail() ? idleTail().STOP_NOTE + " " : "") +
            "Every browser and agent on this server shares it, and single-use (untrusted) runs never stay warm. Also in the GPU chip." },
    // The most previous runs' .h5 a person's Keep previous H5 keeps (serve/run_h5.py keep_ceiling): none by default, 3
    // on a public server; only the owner changes it (handler_api.OWNER_KEYS).
    { id: "server.keepPreviousMax", cat: "server", label: "Most previous H5 a person keeps", type: "select",
      default: "true", server: "keep_previous_h5_max", wire: countWire,
      fixedWhy: "Fixed on this server: the owner chooses how many previous runs' .h5 each person may keep, because " +
        "they fill the server's disk.",
      accepts: countAccepts(0),
      options: () => countOptions("server.keepPreviousMax", KEEP_PREVIOUS_MAX_FIXED, runsWords),
      help: "The most earlier runs' .h5 files each person's Keep previous H5 may keep per kernel. No limit by default, and 3 on a public server. A person's choice above it keeps this many." },
    { id: "server.verifyMode", cat: "server", label: "Split identity proof", type: "select",
      default: "full", server: "verify_mode",
      options: [{ v: "full", l: "full — prove every build (default)" },
                { v: "quick", l: "quick — one split compile, split lines where the SASS is unchanged" },
                { v: "manual", l: "manual — parts fast, prove on demand" },
                { v: "off", l: "off — no split: the source as written, statement lines" }],
      help: "The mode of builds that name none, such as an agent's (docs/VERIFY_MODES.md). A page's builds follow " +
            "each person's own Edit loop › Split mode instead. Full splits each build into sub-expressions and " +
            "proves the split makes the same machine code before anything uses it (a cold proof can take a " +
            "minute). Quick compiles the split once beside the source and places each row of the source's own " +
            "SASS on its sub-expression where the split made the same instructions, proving nothing. Manual shows " +
            "the parts at once and proves on demand, or when a step needs the proof. Off builds no split: one " +
            "compile of the source as written, with NVCC's own statement-level lines." },
    { id: "server.warmCheck", cat: "server", gpu: true, label: "Is a GPU warm right now?", type: "action", button: "check",
      action: "api/gpu_warm",
      help: "Check live pool runners and keep-warm policy without waking a GPU." },

    { id: "picker.showHidden", cat: "layout", label: "Show probe/smoke kernels", type: "bool",
      default: false, page: "index",
      help: "Include probe/smoke kernels. The current kernel always remains visible." },
    { id: "picker.newest", cat: "layout", label: "Newest first in the kernel list", type: "bool", default: false, page: "index",
      help: "The kernel search lists every kernel in one list, newest change first, with its project (or Tutorials) beside it." },
    { id: "picker.contents", cat: "layout", label: "Search file contents", type: "bool", default: false, page: "index", noPreview: true,
      help: "The kernel search also lists, below the name matches, the kernels whose source files hold a query of 3 or more characters, with their matching lines." },
    { id: "layout.pillCustom", cat: "layout", label: "Reorder tabs independently", type: "bool", default: true,
      store: P("pillcustom2"),
      help: "Tabs keep their own order, so a drop on the tab list moves the tab and not its pane. Off makes it move the pane too." },
    // the line under the header over a tutorial copy that differs from its original (staleness.js paint), whose ✕
    // turns this off for every kernel
    { id: "layout.differsNotice", cat: "layout", label: "Say when a tutorial copy differs from its original", type: "bool",
      default: true, page: "index",
      help: "The line 'Your copy differs from the tutorial's original' with its Restore original. The kernel list's 'differs' badge and its ⋯ Restore original stay either way." },
  ];

  // Px added to one pane's base size; 0 (never stored) follows the global sizes. It scales the pane's content
  // (hosts and registered Monaco editors); header and strips follow ui.scale alone.
  const PANE_TEXT = [
    { id: "src.fontDelta", pane: "orig", label: "Source", base: "code", hosts: ["#srcPane > #src"],
      what: "the source editor (its A− / A+ buttons step this)", also: "source" },
    { id: "sass.fontDelta", pane: "sass", label: "SASS", base: "code",
      hosts: ["#sass", "#sassPane > .sc-head"],
      what: "the SASS listing, its block cards and the SASS editor", also: "sass" },
    { id: "split.fontDelta", pane: "split", label: "Split Source", base: "code", hosts: ["#split"],
      what: "the Split Source listing", also: "source" },
    { id: "ptx.fontDelta", pane: "ptx", label: "PTX", base: "code", hosts: ["#ptx"], page: "index",
      what: "the PTX listing" },
    { id: "ir.fontDelta", pane: "ir", label: "IR Ladder", base: "code", hosts: ["#irBody"], page: "index",
      what: "the IR Ladder's listings" },
    { id: "output.fontDelta", pane: "output", label: "Execution", base: "ui", hosts: ["#opBody"], page: "index",
      what: "the Execution pane's tabs and the plan editor", also: "launch" },
    { id: "regs.fontDelta", pane: "regs", label: "Bindings", base: "ui", hosts: ["#vars", "#rf"], page: "index",
      what: "the bindings and register-file tables" },
    { id: "lat.fontDelta", pane: "lat", label: "SM Latency Timeline", base: "ui", hosts: ["#lat"], page: "index",
      what: "the SM Latency Timeline" },
    { id: "history.fontDelta", pane: "history", label: "History", base: "ui", hosts: ["#hsBody"], page: "index",
      what: "the History pane's lists", also: "history" },
    { id: "h5.fontDelta", pane: "h5", label: "H5", base: "ui", hosts: ["#h5Body"], page: "index",
      what: "the H5 Explorer" },
  ];
  PANE_TEXT.forEach((t) => SPECS.push(Object.assign(
    { id: t.id, cat: "appearance", label: t.label + " text (± px)", type: "number", default: 0,
      min: -6, max: 16, step: 1, paneText: t.pane, group: "Pane text",
      also: t.also ? { [t.also]: "Text size" } : undefined,
      hint: "Added to the " + (t.base === "code" ? "code" : "base") + " font size in " + t.what + ".",
      help: "Pixels added to the " + (t.base === "code" ? "code font size" : "base font size") + " in " + t.what +
        "; 0 follows the sizes above. UI scale multiplies the result. The pane's header, strips and footer keep the " +
        "chrome size. The Size group behind the Source and SASS panes' gears steps it; Alt = and Alt − (⌃ on macOS) step the UI scale instead." },
    t.page ? { page: t.page } : {})));
  // px added to the SASS text size for the instruction text alone (paneTextCss draws it).
  SPECS.splice(SPECS.findIndex((s) => s.id === "sass.fontDelta") + 1, 0,
    { id: "sass.insnFontDelta", cat: "appearance", label: "SASS instructions text (± px)", type: "number",
      default: 0, min: -6, max: 16, step: 1, group: "Pane text", page: "index",
      also: { sass: "Text size" },
      hint: "Added to the SASS text size for the instructions alone; the other columns keep it.",
      help: "Pixels added to the SASS text size for the instructions alone, in the SASS listing and its block " +
        "cards; the number, ctrl, bank, bytes, pipe and S/Y columns keep the SASS text size. 0 follows the SASS " +
        "text size. Each row is as tall as the larger of the two, so the columns stay on the instruction's line. " +
        "UI scale multiplies it." });

  // Where each setting sits in its section (group) and its hint, which the dialog's search matches but does not draw;
  // the full help stays behind ?. A spec's own group/hint wins. docs/SETTINGS.md.
  const LAYOUT = {
    "ui.theme": ["Theme", "Colors on every page. Custom colors sit on top of it."],
    "ui.tooltips": ["Help", "Every hover tip and card: a ? first, fading, on, or off. The header's Tooltips button too."],
    "ui.tipFadeS": ["Help", "How long a fading tip, or a ?, stays before it fades."],
    "ui.tipIntent": ["Help", "No tips while the mouse moves fast across the page."],
    "ui.tipOpenMs": ["Help", "How long the pointer rests on something before its tip opens."],
    "ui.tipWarmMs": ["Help", "After a tip closes, the next one opens at once for this long."],
    "ui.tipSlowPxS": ["Help", "A pointer faster than this opens no tip until it slows."],
    "ui.tipRestMs": ["Help", "A pointer still for this long counts as resting, and its tip opens."],
    "ui.helpTips": ["Help", "Tips that explain what a control does. Tips about values always show."],
    "ui.inlineSassTips": ["Help", "The cards over an inline __sass__ block's words in the Source pane."],
    "ui.rowTips": ["Help", "The tips over each row of a listing, which cover the rows below them."],
    "ui.sizePreset": ["Text and size", "Sets the size knobs below as one bundle."],
    "ui.scale": ["Text and size", "Zooms every pane and the header together. Alt = / − / 0 (⌃ on macOS)."],
    "ui.zoomKeys": ["Text and size", "Alt = − 0 (⌃ on macOS) step the UI scale; the browser keeps Ctrl/⌘ + − 0."],
    "ui.fontSize": ["Text and size", "Pane text, tables and the listings' surroundings."],
    "ui.codeFontSize": ["Text and size", "The editors and the SASS, PTX and split listings."],
    "ui.chromeScale": ["Text and size", "Pane headers, pills, chips, status lines and hints."],
    "ui.lineHeight": ["Text and size", "Rows, tables and hints. Editors keep their own."],
    "ui.density": ["Text and size", "Vertical padding of headers, pills and table cells."],
    "ui.fontFamily": ["Text and size", "A CSS font-family list for the page and the editors. Blank = default."],
    "ui.colors": ["Custom colors", "Override a theme token. Every tint derived from it follows."],
    "picker.showHidden": [null, "Off keeps them behind the picker's show hidden button."],
    "picker.newest": [null, "The search's own newest first button sets it too."],
    "picker.contents": [null, "The search's own file contents button sets it too."],
    "layout.pillCustom": [null, "On: pills keep their dragged order. Off: they follow the panes."],
    "layout.differsNotice": [null, "Its ✕ turns it off. The kernel list's badge and ⋯ Restore original stay."],
    "server.defaultBoundary": [null, "The KernelBox server every run goes to. Nothing falls back."],
    "server.defaultGpu": [null, "The GPU runs use by default. Its arch drives compile and analysis."],
    "server.compileOnly": [null, "Build for any arch; nothing runs on a GPU."],
    "server.keepWarm": [null, "The GPU's idle window after a run. Also in the GPU chip."],
    "server.keepPreviousMax": [null, "The most earlier runs' .h5 files a person may keep per kernel."],
    "server.warmCheck": [null, "Asks the boundary without waking anything."],
    "server.verifyMode": [null, "The split mode of builds that name none, an agent's. Yours follow Split mode."],
    "ui.editorWrap": ["Display", "Soft-wrap long lines. Off keeps the horizontal scroll."],
    "ui.editorMinimap": ["Display", "The overview strip at the right edge. Auto: large files only."],
    "src.stickyScroll": ["Display", "The enclosing function stays pinned at the top as you scroll."],
    "src.indentGuides": ["Display", "Thin lines along each indentation level."],
    "src.whitespace": ["Display", "Show spaces and tabs as dots and arrows."],
    "src.cursorLine": ["Display", "How the cursor line is marked. Line number only leaves room for SASS joins."],
    "src.bracketColors": ["Display", "Matching brackets share a color."],
    "src.folding": ["Display", "Fold controls in the gutter."],
    "src.statusBar": ["Display", "Line and column, the enclosing function, problems and zoom."],
    "src.autoDiff": ["Display", "Show the changes since the previous file write or build."],
    "src.occurrences": ["Highlights", "Every other use of the symbol under the cursor lights up."],
    "src.selectionMatches": ["Highlights", "Every other match of the selected text lights up."],
    "src.hoverHelp": ["Assistance", "What __sass__ and __trace__ do, with a link to the guide."],
    "src.atlasHints": ["Assistance", "A dotted hint on inline SASS the ISA Atlas reads only closely."],
    "src.completions": ["Assistance", "Builtins, intrinsics and snippets in the suggestion list."],
    "src.contextMenu": ["Assistance", "Cut, copy, paste, the command palette and this pane's actions."],
    "edit.autoRecompile": ["Build", "Build once the editor has been idle, then run the step below."],
    "edit.idleSeconds": ["Build", "How long the editor stays idle before an automatic build, at least 0.2 s."],
    "edit.then": ["Build", "What runs after every clean automatic build while auto is on."],
    "edit.thenManual": ["Build", "While auto is on, the step also runs after the builds you start."],
    "edit.cancelStaleAuto": ["Build", "A new edit cancels an automatic build that is still running."],
    "edit.verifyAll": ["Build", "Prove every function and ELF section, not only the one shown."],
    "edit.splitMode": ["Build", "Full proves the split; quick compiles it once; off keeps NVCC's statement lines."],
    "import.follow": ["Imported kernels", "A new DSL build reloads here, keeping your line and scroll."],
    "watch.immediate": ["File watch", "Only while auto-build is on. Off: wait for the idle delay, as typing does."],
    "watch.conflict": ["File watch", "The disk wins by default; undo brings your typing back."],
    "watch.intervalMs": ["File watch", "Files watched on the serve push their changes and ignore this."],
    "perf.steps": ["Multi-perf", "The multi-perf chain's steps (hidden: nothing on the page starts it since 2026-11-27)."],
    "pair.agent": ["Agent", "Let a local agent's go run the kinds below."],
    "pair.allow": ["Agent", "What the agent may ask for; others are refused."],
    "pair.mode": ["Agent", "Fast or cheap, for requests that name no mode."],
    "pair.history": ["Agent", "Result files kept in kscope-history/."],
    "edit.schedPreset": ["Scheduling", "Default stall counts and scoreboard waits for builds and SASS edits."],
    "edit.inlineSassOnPressure": ["Inline __sass__", "Whether a block may raise the kernel's register count."],
    "edit.inlineSassPredLiveOut": ["Inline __sass__", "Patch anyway and report the predicate, or refuse."],
    "edit.inlineSassForce": ["Inline __sass__", "Build past refusals that still leave a runnable cubin, as named warnings."],
    "edit.inlineSassSbScope": ["Inline __sass__", "Whose control words the scheduler may regenerate after a patch."],
    "compiler.open": [null, "Fast math, max registers and extra NVCC flags, kept per kernel."],
    "src.hoverHighlight": ["Highlight", "Which sub-expressions light up under the mouse, or plain lineinfo."],
    "nav.jumpSource": ["Highlight", "When a source part moves the SASS pane to its rows: on hover, on a click, or never."],
    "nav.jumpSass": ["Highlight", "When a SASS row moves the Source pane to its part: on hover, on a click, or never."],
    "trace.jumpSource": ["Highlight", "When a SASS trace record moves the Source pane to its part: on hover, on click, or never."],
    "src.partColors": ["Highlight", "Keep a faint tint on every sub-expression, not only on hover."],
    "src.partTooltips": ["Highlight", "A tooltip with the temp and its text on a hovered sub-expression."],
    "src.compiler": ["Build", "NVCC flags and CompileIQ for this kernel, in Execution → Compiler."],
    "src.fusions": ["Highlight", "Also mark fused-into, fused-from and CSE partners."],
    "src.heat": ["Heat", "Color the source by how many SASS instructions each part produced."],
    "src.allLevels": ["Heat", "Heat and highlights count every inlined frame of a SASS row."],
    "src.libraryDepth": ["Libraries", "Source stacks go on down into the library headers a row's code comes from."],
    "src.libraryDefinitions": ["Libraries", "F12 on a name your files do not declare opens it, read-only, in a library header."],
    "src.heatPalette": ["Heat", "Colors and thresholds of SASS heat, also on the palette button beside the toggle."],
    "deps.orig": ["Dependencies", "Tint what a hovered part reads and what reads it."],
    "deps.split": ["Dependencies", "The same tints in the Split Source, Bindings, PTX and waveform panes."],
    "sass.view": ["Listing", "Basic-block cards (the default), or a flat list with the flow layers."],
    "sass.instructionNumbers": ["Listing", "Number rows from 1. Off shows hex addresses."],
    "sass.pipeline": ["Listing", "The pipeline beside each instruction."],
    "sass.pipeColours": ["Listing", "The pipe names in their pipes' colours."],
    "sass.showTail": ["Listing", "Show the unreachable self-branch and NOP padding at the end."],
    "sass.colLines": ["Listing", "A thin line between the columns. Nothing moves."],
    "sass.pairDiff": ["Listing", "Show the SASS differences when a comparison is selected."],
    "sass.ctrlGutter": ["Layers", "Scoreboards set and waited per row (stall and yield: the S/Y column)."],
    "sass.memoryFlight": ["Layers", "Bytes of global loads per warp still on their way after each row (512? is an estimate)."],
    "sass.memoryBlue": ["Layers", "The bytes in flight in blue."],
    "sass.ctrlColours": ["Layers", "The ctrl column's sub-fields in their colours."],
    "sass.stallColours": ["Layers", "The S/Y stalls in their speeds' colours."],
    "sass.liveDisplay": ["Layers", "A live-register count per row, the register view, or both."],
    "sass.regView": ["Layers", "Registers read or written here, every live one, or the whole cast."],
    "sass.regViewPos": ["Layers", "The SASS footer, or a strip under the header."],
    "sass.ktimeGutter": ["Layers", "Measured wait cycles per row, from a Warp timeline capture."],
    "sass.waitsView": ["Layers", "The median alone, or wider: with the share that did not wait, or min and max."],
    "sass.pipeStats": ["Listing", "Keep the per-pipe instruction counts open above the listing."],
    "sass.pipeStatsPhysical": ["Listing", "Count per physical pipe, not per pipe column name."],
    "sass.diffCtrl": ["Layers", "Also show the control-bit gutter in diff-vs-ref mode."],
    "sass.follow": ["Hover", "Hovering the source scrolls the SASS to its rows."],
    "sass.pipe.jumpOnHighlight": ["Hover", "An instruction hovered in the SM Latency Model scrolls the SASS to it; the cycle stays."],
    "deps.sass": ["Hover", "Mark the SASS rows a hovered part truly depends on."],
    "sass.regDataflow": ["Hover", "Hovering a register marks its producers and consumers."],
    "sass.liveChipRoles": ["Hover", "Hovering or selecting a register marks its writes, reads and death."],
    "links.isaBase": ["Header and links", "Where ISA links point. Blank = auto, off = no links."],
    "atlas.follow": ["ISA Atlas", "Clicking an opcode or selecting an inline Source line updates the open Atlas."],
    "atlas.regs": ["ISA Atlas", /* not a wait: a code example or abbreviated explanation. */ "Binders ($d, $a …), scratch (V0 …) or the registers as written."],
    "atlas.allPaths": ["ISA Atlas", "Draw every path whatever you pin; pins mark theirs."],
    "sme.diff": ["Edit mode", "The original on the left, your draft on the right."],
    "sme.showCtrl": ["Edit mode", "Each row carries its editable control span {S5 Y W2 R- B0,3}."],
    "sme.ctrlMode": ["Edit mode", "What an edited control span means on Apply."],
    "sme.autoApply": ["Edit mode", "Apply the draft once it has sat unchanged for the delay."],
    "sme.autoSecs": ["Edit mode", "How long the draft must stay unchanged before auto-apply."],
    "sme.lint": ["Edit mode", "Assemble changed rows while you type. Nothing is written."],
    "sme.lintSecs": ["Edit mode", "How long the draft must stay unchanged before the check."],
    "sme.afterApply": ["Edit mode", "What runs after each clean apply."],
    "history.view": ["Entries", "The experiment tree, the run catalog, or the activity feed."],
    "history.mergeBuilds": ["Entries", "A plain build in this window updates the last build-only entry; 0 = never."],
    "history.retention": ["Retention", "Which old versions' bytes the serve may delete, and when."],
    "launch.checkSeeds": ["Compare", "Fresh random inputs a compare also checks, after yours."],
    "launch.nonfinite": ["Compare", "NaN and Inf values in one more input set a compare checks."],
    "launch.readback.inputs": ["Readback", "Leading elements returned per input buffer."],
    "launch.readback.outputs": ["Readback", "Leading elements returned per output and inout buffer."],
    "launch.readback.storage": ["Readback", "Keep whole buffers for H5 browsing, up to Saved outputs or the plan's saved count."],
    "h5.keepPrevious": ["Readback", "How many earlier runs' .h5 files each kernel keeps."],
    "h5.savedOutputs": ["Readback", "Leading values of each output a run's .h5 keeps."],
    "launch.planComments": ["Plans", "Write generated plans with every comment."],
    "launch.planSuggest": ["Plans", "Keys and values that fit at the cursor, as you type."],
    "output.afterRun": ["Results", "Where results open after a run."],
    "launch.profileMode": ["NCU profile", "How much Nsight Compute collects. metrics is the cheapest."],
    "launch.profileReport": ["NCU profile", "Bring back Nsight Compute's own .ncu-rep with each profile."],
    "launch.profileAutoDownload": ["NCU profile", "Save each new profile's .ncu-rep to your computer at once."],
    "timing.ncuClock": ["NCU profile", "The clock policy while Nsight Compute profiles."],
    "timing.ncuCache": ["NCU profile", "Whether Nsight Compute flushes the caches before each pass."],
    "output.sol.enabled": ["Speed of light", "Compare measured time with the recorded GPU’s ceilings and this launch’s workload."],
    "output.sol.achievablePct": ["Speed of light", "The share of the GPU's ceiling counted as reachable (default 90 %)."],
    "output.sol.timeUs": ["Speed of light", "The ideal kernel time."],
    "output.sol.peak": ["Speed of light", "The performance at 100 % of speed of light."],
    "output.sol.unit": ["Speed of light", "The performance unit, such as TFLOPS."],
    "output.sol.overheadUs": ["Speed of light", "Fixed launch overhead subtracted before comparing."],
    "output.sol.mode": ["Speed of light", "Auto uses the GPU recorded with execution; explicit ideals remain available."],
    "output.sol.bytesMB": ["Speed of light", "The bytes the kernel must read and write, at least."],
    "output.sol.gflop": ["Speed of light", "The floating-point operations the kernel must do (an FMA is 2)."],
    "output.sol.bwGBs": ["Speed of light", "The GPU's peak DRAM bandwidth."],
    "output.sol.tflops": ["Speed of light", "The GPU's peak rate for the kernel's data type."],
    "ktime.types": ["Capture types", "Your types, in the Warp timeline's time menu. A capture stores the points, not the name."],
    "ktime.ultraDense": ["View", "Draw each warp in 1.5 px. Click one to expand it."],
    "ktime.activity.show": ["Activity graph", "The population plot above the timeline."],
    "ktime.activity.height": ["Activity graph", "Plot height in pixels."],
    "ktime.activity.stats": ["Activity graph", "Statistics for the selected time window."],
    "ktime.activity.scale": ["Activity graph", "Population as % of peak, % of capacity, or a count."],
    "ktime.activity.warp": ["Curves", "Live warps over time."],
    "ktime.activity.cta": ["Curves", "Live CTAs over time."],
    "ktime.activity.global": ["Curves", "The whole GPU's population."],
    "ktime.activity.first": ["Curves", "The SM that finished first."],
    "ktime.activity.last": ["Curves", "The SM that finished last."],
    "ktime.activity.selected": ["Curves", "The SM set below."],
    "ktime.activity.sm": ["Curves", "Which SM the selected-SM curve follows."],
    "ktime.activity.exit": ["Curves", "Count warps in their exit store block as live."],
    "ktime.activity.stalls": ["Curves", "Stalled warps over time."],
    "ktime.activity.memory": ["Bandwidth", "Global-load bandwidth over time."],
    "ktime.activity.bandwidthUnit": ["Bandwidth", "TB/s, % of GPU bandwidth, or % of the observed peak."],
    "ktime.activity.memoryWarp": ["Bandwidth", "Limit the bandwidth curves to one warp. Blank = every warp."],
    "ktime.activity.memoryTiming": ["Bandwidth", "Samples from every capture shard, or the reference launch only."],
    "ktime.activity.window": ["Bandwidth", "The rolling window, in cycles."],
    "output.traceWarp": ["CUDA trace", "Warps the next CUDA trace captures: an index, all, or a set like blocks=0,17 in_block=0,3."],
    "output.traceIters": ["CUDA trace", "Loop iterations a block trace keeps per point and thread."],
    "output.traceOps": ["CUDA trace", "Record every CUDA operation beside the __sass__ blocks."],
    "output.traceLines": ["CUDA trace", "Source lines whose CUDA operations are recorded."],
    "sasstrace.first": ["SASS trace", "The global index of the first traced warp."],
    "sasstrace.count": ["SASS trace", "auto: block 0's warps, up to 8, or only First warp when it is not 0; or a number of warps."],
    "sasstrace.cta": ["SASS trace", "The block to trace instead of a warp range, or warps like blocks=0,17 in_block=0,3."],
    "sasstrace.warpInCta": ["SASS trace", "The warp in that block, or all."],
    "sasstrace.captureMode": ["SASS trace", "checked, or crash: read even if the kernel faults or hangs."],
    "sasstrace.fence": ["SASS trace", "A fence after each record: in memory before the next instruction."],
    "sasstrace.ringBytes": ["SASS trace", "Records each warp keeps; the rest are counted."],
    "sasstrace.keep": ["SASS trace", "A full warp keeps its first records, or its newest."],
    "sasstrace.reads": ["SASS trace", "Registers recorded before a row runs: addresses, all or none."],
    "sasstrace.memory": ["SASS trace", "A map of each buffer's bytes read and written, or every access's address."],
    "sasstrace.blocks": ["SASS trace", "Record only the rows of the __sass__ blocks."],
    "sasstrace.lanes": ["SASS trace", "Lanes the pane downloads and shows: all, 0-7 or 0,5,31."],
    "sasstrace.range": ["SASS trace", "Rows recorded: blank = every row, or lo-hi, or several such as 120-140, 300-310."],
    "sasstrace.profile": ["SASS trace", "How records reach memory. auto = plain STG; ustgr is slower."],
    "sasstrace.format": ["SASS trace", "How a 32-bit register word shows. The hex is in its tip."],
    "sasstrace.wide": ["SASS trace", "A 64-bit value: one value, or two 32-bit halves."],
  };
  // A spec's row tip, so a settings row says what it does on hover (settingsdialog.js textCell,
  // helptips.js fillBox): its hint, else its help's first sentence, so a new setting has one by default. Plain text,
  // so the backticks the dialog draws as code go. Read at each use, since a help may be a getter.
  function tipOf(s) {
    const help = String(s.help || "");
    return String(s.hint || (/^.*?[.!?](?=\s|$)/.exec(help) || [help])[0]).replace(/`/g, "");
  }
  // A spec's sub-group and hint from LAYOUT, and the run pane that holds it.
  function place(s) {
    const l = LAYOUT[s.id];
    if (l && s.group == null && l[0]) s.group = l[0];
    if (l && s.hint == null && l[1]) s.hint = l[1];
    const t = PANE_TABS[s.cat];
    s.paneTab = typeof t === "string" ? t : (t && t[s.group]) || null;
  }
  SPECS.forEach(place);
  // The tab that holds a dialog section, or one of its sub-groups, when the dialog has none of its rows left; else null.
  function paneTabOf(cat, group) {
    const t = PANE_TABS[cat];
    if (!t || typeof t === "string") return t || null;
    if (group) return t[group] || null;
    return SPECS.some(s => s.cat === cat && !s.paneTab && !s.hidden && !s.pane) ? null : Object.values(t)[0];
  }
  const BY_ID = new Map(SPECS.map(s => [s.id, s]));

  const schema = {
    AGG_KEY, DEFAULT_FONT, THEMES, DEFAULT_THEME, TOKENS, PROF_MODES, AFTER_CHOICES, onIndex, LAYOUT_ON,
    NAV, CATEGORIES, PANE_TABS, KEEP_WARM_MAX_S, KEEP_WARM_CUSTOM, KEEP_WARM,
    keepWarmDefaultS, keepWarmLabel, keepWarmOptions, keepWarmSeconds, keepWarmNote, KEEP_WARM_WHY, keepWarmTypedNote,
    READBACK_FIXED, readbackAccepts, readbackOptions, countWire, countAccepts, counted, runsWords,
    KEEP_PREVIOUS_FIXED, KEEP_PREVIOUS_MAX_FIXED, SAVED_OUTPUTS_FIXED, keepCapWords, countOptions,
    SPECS, PANE_TEXT, LAYOUT, place, tipOf, paneTabOf, BY_ID,
    bindRuntime(next) { Object.assign(rt, next); },
  };
  const root = typeof window !== "undefined" ? window : globalThis;
  root.KSettingsSchema = schema;
  if (typeof module === "object" && module.exports) module.exports = schema;
})();
