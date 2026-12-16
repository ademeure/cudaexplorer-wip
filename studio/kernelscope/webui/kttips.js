"use strict";
// The Warp timeline's stylesheet and its pinned tooltips: a click keeps a tip
// the reader can select and copy from. Shared by every widget, so the SASS gutter
// can pin the same box through the output pane. Without a DOM nothing here runs.
const KtTips = (function () {
  // A local twin of fmt.js escHtml keeps the widget loadable on its own dev page.
  const esc = (typeof escHtml === "function") ? escHtml : function (s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
         "'": "&#39;" }[c]));
  };
  // Colours are theme tokens only (tests/test_settings_ui.py). `CSS` is this
  // file's stylesheet; the browser's is window.CSS.
  const cssEsc = (v) => (typeof window !== "undefined" && window.CSS && window.CSS.escape)
    ? window.CSS.escape(String(v)) : String(v).replace(/[^\w-]/g, "\\$&");
  // A --kt-* variable on the widget's host. Every element of a drawing inherits it, so each write that changes
  // it restyles all of them (0.35 s on a 128-warp capture). An unchanged value is not written, and while a
  // drawing measures itself (S.VARQ, set by renderNow) its writes wait for its last read: one restyle, not one
  // per read that follows a write.
  function holdVar(S, el, name, value) {
    if (!el || !el.style || !el.style.setProperty) return;
    if (S.VARQ) { S.VARQ.set(name, [el, value]); return; }
    // a stub style (the node harness) may have no getter: it is always written
    const now = typeof el.style.getPropertyValue === "function" ? el.style.getPropertyValue(name) : null;
    if (now !== value) el.style.setProperty(name, value);
  }
  function flushVars(S) {
    const q = S.VARQ;
    S.VARQ = null;
    if (q) for (const [name, [el, value]] of q) holdVar(S, el, name, value);
  }
  const CSS = `
.kt { display: flex; flex-direction: column; gap: 4px; min-height: 0;
  --kt-vmem: var(--warn); --kt-tma: var(--info2); --kt-mma: var(--purple);
  --kt-smem: var(--cyan); --kt-sync: var(--pink); --kt-alu: var(--ok);
  --kt-other: var(--muted2);
  --kt-mark: var(--cyan); --kt-bracket: var(--purple2); }
.kt-strip { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 4px 14px;
  border: 1px solid var(--border); border-radius: 3px; padding: 4px 7px;
  background: var(--panel); }
.kt-head { flex: 1 1 100%; font-size: max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1)));
  color: var(--fg); font-weight: 600; }
.kt-chips { flex: 1 1 100%; display: flex; flex-wrap: wrap; gap: 3px 6px; }
.kt-chip { font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); color: var(--muted);
  border: 1px solid var(--border); border-radius: 9px; padding: 0 7px;
  cursor: help; white-space: nowrap; }
.kt-chip b { color: var(--fg); font-weight: 600; }
/* the capture's name ends the chip line as plain words, and wraps rather than clips (ktpanel.js metaChip) */
.kt-chip.kt-metachip { border-color: transparent; white-space: normal; overflow-wrap: anywhere; cursor: default; }
.kt-chip.kt-warnchip { color: var(--warn); border-color: var(--warn2); }
.kt-chip.kt-badchip { color: var(--bad); border-color: var(--bad); }
.kt-chip.kt-okchip { color: var(--ok); border-color: var(--ok2); }
.kt-sched { padding: 7px 10px; border-radius: 4px; border: 2px solid var(--bad);
  background: color-mix(in srgb, var(--bad) 10%, var(--panel)); color: var(--fg);
  font-size: max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); line-height: 1.45; }
.kt-sched.kt-sched-warn { border-color: var(--warn);
  background: color-mix(in srgb, var(--warn) 12%, var(--panel)); }
.kt-sched-rows { margin-top: 5px; max-height: 12em; overflow: auto; }
.kt-sched-rows table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
.kt-sched-rows caption { caption-side: top; text-align: left; color: var(--muted); }
.kt-sched-rows th, .kt-sched-rows td { padding: 0 10px 0 0; text-align: left; white-space: nowrap; }
.kt-sched-rows th { position: sticky; top: 0; background: var(--panel); }
.kt-sched-refusal, .kt-sched-more { margin-top: 4px; color: var(--muted); }
.kt-warns { flex: 1 1 100%; color: var(--warn);
  font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
.kt-warns summary { cursor: pointer; }
.kt-warns-notes, .kt-wnotes { color: var(--muted); }
.kt-wblock { color: var(--bad); }
.kt-warns ul { margin: 2px 0 2px 0; padding-left: 18px; color: var(--muted); }
.kt-warns li { margin: 1px 0; }
.kt-tw { flex: 1 1 100%; display: flex; flex-direction: column; gap: 1px; }
.kt-twrow { display: grid; grid-template-columns: minmax(22ch, 46ch) 1fr 12ch;
  align-items: center; gap: 6px; cursor: pointer; border-radius: 2px;
  font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); padding: 1px 2px; }
.kt-twrow:hover, .kt-twrow.kt-pin { background: var(--hl); }
.kt-twgroups { font-size: 11px; opacity: .85; padding: 0 0 2px 1.2em; }
.kt-twname { color: var(--fg); overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; }
.kt-ptcls { display: inline-block; margin-left: 4px; padding: 0 3px; border-radius: 2px;
  border: 1px solid var(--border); color: var(--muted); font-size: 10px; line-height: 13px;
  vertical-align: middle; }
/* Spans must be told to be boxes: inline elements drop height and the bar chart collapses to a hairline. */
.kt-twtrack { display: block; height: 10px; border-radius: 2px;
  background: var(--chip); border: 1px solid var(--border); overflow: hidden; }
.kt-twbar { display: block; height: 100%; border-radius: 2px; min-width: 2px; }
.kt-twnum { color: var(--muted); text-align: right; white-space: nowrap; }
.kt-twnum b { color: var(--fg); font-weight: 600; }
.kt-twloop { flex: 1 1 100%; color: var(--muted); padding: 0 2px 1px 2px;
  font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); }
.kt-iters { flex: 1 1 100%; display: flex; align-items: center; gap: 6px;
  padding: 0 2px 1px 2px; color: var(--muted);
  font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); cursor: pointer; }
.kt-iters:hover { background: var(--hl); }
.kt-spark { display: block; height: 12px; }
.kt-spark rect { fill-opacity: .75; }
.kt-itnum b { color: var(--fg); font-weight: 600; }
/* A zero-height timeline is the one state this view must never reach. */
.kt-canvas { flex: 1 0 auto; min-height: 240px; min-width: 0; overflow: clip; }
.kt-gh { display: flex; align-items: baseline; gap: 8px; margin: 6px 0 1px;
  font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); color: var(--muted); }
.kt-gh b { color: var(--info); font-weight: 700; }
.kt-svg { display: block; }
.kt-vpage { overflow: clip; display: flow-root; }
.kt-ax { fill: var(--muted); font-size: 9px; }
.kt-grid { stroke: var(--border); stroke-opacity: .55; }
.kt-lbl { fill: var(--muted); font-size: 10px; }
.kt-lbl.kt-slow { fill: var(--warn); }
.kt-rowbg { fill: transparent; }
.kt-wrow:hover .kt-rowbg { fill: var(--hl); }
.kt-life { stroke: var(--border); stroke-width: 1; }
.kt-lifetime .kt-life { stroke: var(--accent); stroke-width: 2; stroke-opacity: .65; }
.kt-life.kt-unplaced { stroke-dasharray: 3 3; }
.kt-lbl.kt-unplaced { fill: var(--warn); font-style: italic; }
.kt-lbl.kt-hanglbl { fill: var(--bad); }
.kt-issue { visibility: hidden; stroke: var(--accent); stroke-width: 1.5; fill: none; }
.kt-issue text { stroke: var(--bg); stroke-width: 3px; paint-order: stroke;
  fill: var(--accent); font-size: 9px; }
.kt-issue.kt-pinned, .kt-issue.kt-lit, .kt-issue.kt-hover { visibility: visible; }
.kt-band { stroke-width: .6; }
.kt-mark { stroke-width: .9; }
.kt-c-vmem { fill: var(--kt-vmem); stroke: var(--kt-vmem); }
.kt-c-tma { fill: var(--kt-tma); stroke: var(--kt-tma); }
.kt-c-mma { fill: var(--kt-mma); stroke: var(--kt-mma); }
.kt-c-smem { fill: var(--kt-smem); stroke: var(--kt-smem); }
.kt-c-sync { fill: var(--kt-sync); stroke: var(--kt-sync); }
.kt-c-alu { fill: var(--kt-alu); stroke: var(--kt-alu); }
.kt-c-other { fill: var(--kt-other); stroke: var(--kt-other); }
.kt-band { fill-opacity: .55; }
.kt-band.kt-c-block { fill: var(--fg); fill-opacity: .07; stroke: var(--fg);
  stroke-opacity: .6; stroke-width: 1; stroke-dasharray: 3 2; }
.kt-band.kt-c-block.kt-pinned { fill-opacity: .18; stroke: var(--hlborder);
  stroke-opacity: 1; stroke-width: 1.6; }
.kt-band.kt-c-block.kt-lit { stroke: var(--accent); stroke-opacity: 1; fill-opacity: .14; }
.kt-mark.kt-c-block { fill: var(--fg); stroke: var(--fg); }
.kt-band.kt-c-bracket { fill: var(--kt-bracket); fill-opacity: .08; stroke: var(--kt-bracket);
  stroke-opacity: .95; stroke-width: 1.2; }
.kt-band.kt-c-bracket.kt-pinned { fill-opacity: .2; stroke: var(--hlborder); stroke-width: 1.8; }
.kt-band.kt-c-bracket.kt-lit { stroke: var(--accent); fill-opacity: .16; stroke-width: 1.6; }
.kt-bandlbl.kt-spanlbl { fill: var(--fg); font-weight: 600; }
.kt-dense-row .kt-c-block { stroke: var(--fg); stroke-opacity: .45; }
.kt-dense-row .kt-c-bracket { stroke: var(--kt-bracket); stroke-opacity: .8; }
.kt-tick line { stroke: var(--kt-mark); stroke-width: 1; }
.kt-tick path { fill: var(--kt-mark); stroke: none; }
.kt-tick.kt-lit line, .kt-tick.kt-mlit line { stroke-width: 2; }
.kt-tick.kt-pinned line { stroke: var(--hlborder); stroke-width: 2; }
.kt-tick.kt-pinned path { fill: var(--hlborder); }
.kt-dense-row .kt-dense-tick { stroke: var(--kt-mark); stroke-width: 1; }
.kt-dense-row .kt-dense-tick.kt-mlit { stroke-width: 2; }
.kt-flags { display: block; overflow: visible; }
.kt-flag { cursor: pointer; outline: none; }
.kt-flag line { stroke: var(--kt-mark); stroke-width: 1; stroke-opacity: .7; }
.kt-flag path { fill: var(--kt-mark); }
.kt-flag text { fill: var(--kt-mark); font-size: 10px; }
.kt-flaghit, .kt-flagglyph { fill: transparent; }
.kt-flagsep { fill: var(--muted2); font-size: 10px; pointer-events: none; }
.kt-flag.kt-mlit text, .kt-flag:focus-visible text { font-weight: 700; }
.kt-flag:focus-visible .kt-flaghit { stroke: var(--hlborder); stroke-width: 1; }
.kt-flag.kt-pinned path { fill: var(--hlborder); }
.kt-flag.kt-pinned text { fill: var(--hlborder); font-weight: 700; }
/* The generic .kt-pinned stroke boxed a flag's hit area and blurred its name. */
.kt-flag.kt-pinned { stroke: none; }
.kt-flag.kt-pinned line { stroke: var(--hlborder); stroke-opacity: 1; }
.kt-flagguide { position: absolute; width: 0; pointer-events: none; z-index: 0;
  border-left: 1px dashed color-mix(in srgb, var(--kt-mark) 70%, transparent); }
.kt-unfired { fill: none; stroke-dasharray: 2,1.6; }
.kt-pinned { stroke: var(--hlborder); stroke-width: 1.6; fill-opacity: .8; }
.kt-band.kt-first { fill-opacity: .12; stroke-width: 1.4; }
.kt-mark.kt-first { fill-opacity: .15; stroke-width: 1.2; }
.kt-band.kt-first.kt-pinned, .kt-mark.kt-first.kt-pinned { fill-opacity: .35; }
.kt-band.kt-ring { fill-opacity: .3; }
.kt-lit { stroke: var(--accent); stroke-width: 1.8; fill-opacity: .95; }
.kt-band.kt-first.kt-lit, .kt-mark.kt-first.kt-lit { fill-opacity: .5; }
.kt-twrow.kt-lit { outline: 1px solid var(--accent); outline-offset: -1px; }
.kt-lbl { cursor: pointer; }
.kt-lbl:hover { fill: var(--fg); }
.kt-lbl.kt-focus { fill: var(--accent); font-weight: 700; }
.kt-rowbg.kt-focus { fill: var(--hl); }
.kt-wrow.kt-focus:hover .kt-rowbg { fill: var(--hl); }
.kt-focuschip { display: inline-flex; align-items: center; gap: 4px; }
.kt-unfocus, .kt-focusbtn { border: 1px solid var(--border); border-radius: 3px;
  background: var(--chip); color: var(--fg); cursor: pointer; padding: 0 4px;
  font: inherit; line-height: 1.2; }
.kt-unfocus:hover, .kt-focusbtn:hover { background: var(--hl); }
.kt-twtrack { position: relative; }
.kt-twbar.kt-twmax { position: absolute; left: 0; top: 0; height: 100%;
  background: none; border: 1px dashed; box-sizing: border-box; }
/* In the stacked first/last track the max belongs to the last firing, the lower bar. */
.kt-twtrack2 .kt-twbar.kt-twmax { top: auto; bottom: 1px; height: 4px; }
.kt-lbl:focus { outline: none; fill: var(--accent); }
.kt-lbl:focus-visible { outline: 1px solid var(--accent); }
.kt-xb { cursor: help; }
.kt-xbbg { fill: var(--chip); fill-opacity: .6; stroke: var(--muted2);
  stroke-width: .6; }
.kt-xbhatch { stroke: var(--muted2); stroke-width: .8; stroke-opacity: .9; }
/* A loop box: the earlier iterations of a loop, a blue beside the exit block's grey. Its fill is
   the accent mixed into the page, opaque so the life line, the grid and the row's hover tint stay
   out of it; high contrast mixes in more. The hover deepens it and shows the bracket over the
   last iteration, whose marks KtSelect lights (kt-lit). No custom property: the widget's own
   --kt-* names are the latency palette (test_ktime_ui.py). */
.kt-loopbox { cursor: help; }
.kt-loopboxbg { fill: color-mix(in srgb, var(--accent) 16%, var(--bg)); stroke: var(--accent);
  stroke-opacity: .6; stroke-width: .8; }
.kt-loopbox:hover .kt-loopboxbg, :root[data-theme="hc"] .kt-loopboxbg {
  fill: color-mix(in srgb, var(--accent) 30%, var(--bg)); stroke-opacity: 1; stroke-width: 1.2; }
:root[data-theme="hc"] .kt-loopbox:hover .kt-loopboxbg { fill: color-mix(in srgb, var(--accent) 45%, var(--bg)); }
.kt-loopboxcut { stroke: var(--accent); stroke-width: 1; stroke-opacity: .25; }
/* The label's halo is the box's own fill, so a gap fold's hatch never runs through the words. */
.kt-loopboxlbl { fill: var(--fg); font-size: 8px; pointer-events: none; paint-order: stroke;
  stroke: color-mix(in srgb, var(--accent) 16%, var(--bg)); stroke-width: 3px; stroke-linejoin: round; }
.kt-loopbox:hover .kt-loopboxlbl, :root[data-theme="hc"] .kt-loopboxlbl {
  stroke: color-mix(in srgb, var(--accent) 30%, var(--bg)); }
:root[data-theme="hc"] .kt-loopbox:hover .kt-loopboxlbl { stroke: color-mix(in srgb, var(--accent) 45%, var(--bg)); }
/* While a loop box is hovered its warp's last iteration is lit (.kt-lit) and the rest of the canvas dims, so the
   repeated part stands out: every row's marks, ticks, issue lines, labels, exit blocks and the other boxes. */
.kt-loopdim .kt-wrow :is(.kt-band, .kt-mark, .kt-issue, .kt-tick, .kt-loop, .kt-bandlbl, .kt-xb, .kt-wb):not(.kt-lit),
.kt-loopdim .kt-loopbox:not(:hover) { opacity: .22; transition: opacity .12s; }
:root[data-theme="hc"] .kt-loopdim .kt-wrow :is(.kt-band, .kt-mark, .kt-issue, .kt-tick, .kt-loop, .kt-bandlbl, .kt-xb, .kt-wb):not(.kt-lit),
:root[data-theme="hc"] .kt-loopdim .kt-loopbox:not(:hover) { opacity: .35; }
.kt-loopdim .kt-wrow .kt-lit { stroke-width: 2.2; }
.kt-loopbracket { visibility: hidden; pointer-events: none; }
.kt-loopbox:hover .kt-loopbracket { visibility: visible; }
.kt-loopbracket path { fill: none; stroke: var(--accent); stroke-width: 1.5; }
/* Its label: plain words in the page's text colour with a halo of the hovered box's fill, so nothing under them
   shows through and no outline makes them read as a second box. */
.kt-loopbracket text { fill: var(--fg); font-size: 8px; font-weight: 600; paint-order: stroke;
  stroke: color-mix(in srgb, var(--accent) 30%, var(--bg)); stroke-width: 4px; stroke-linejoin: round; }
:root[data-theme="hc"] .kt-loopbracket text { stroke: color-mix(in srgb, var(--accent) 45%, var(--bg)); }
/* The line just above the warp rows that says where the loop boxes are, or why this view draws none. Its
   button stays on the sentence's line: the words wrap beside it, never the button alone. */
.kt-loopwhy { display: flex; align-items: center; gap: 8px; font-size: 11px; color: var(--muted);
  padding: 3px 6px; }
.kt-loopwhy > span { min-width: 0; overflow-wrap: anywhere; }
.kt-loopwhy .kt-zoombtn { flex: none; white-space: nowrap; }
.kt-sw.kt-loopsw { background: color-mix(in srgb, var(--accent) 16%, var(--bg));
  border: 1px solid color-mix(in srgb, var(--accent) 60%, transparent); }
.kt-sw.kt-firstsw { background: none; border: 1.5px solid var(--muted2); }
.kt-sw.kt-xbsw { background: repeating-linear-gradient(135deg, var(--muted2) 0 1px,
  transparent 1px 4px); border: 1px solid var(--muted2); }
.kt-twtrack.kt-twtrack2 { height: 13px; display: flex; flex-direction: column;
  gap: 1px; padding: 1px 0; box-sizing: border-box; }
.kt-twtrack2 .kt-twbar { height: 4px; }
.kt-twbar.kt-twfirst { background: none; border: 1px solid; box-sizing: border-box; }
.kt-canvasbar label { display: inline-flex; align-items: center; gap: 5px;
  color: var(--muted); font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));
  padding: 2px 0; min-width: 0; }
/* decorative, so it takes no pointer, like .kt-bandlbl (the row's hit test is geometric either way) */
.kt-loop { fill: var(--warn); font-size: 9px; pointer-events: none; }
.kt-fold { cursor: help; }
.kt-foldbg { fill: var(--chip); fill-opacity: .5; stroke: var(--border); }
.kt-foldhatch { stroke: var(--border); stroke-width: 1; stroke-opacity: .9; }
.kt-foldlbl { fill: var(--warn); font-size: 9px; }
.kt-foldnote { fill: var(--muted2); font-size: 9px; }
.kt-trayrule { stroke: var(--border); stroke-dasharray: 2,3; }
/* The line and the toolbar share z 1 and the line paints over; both stay under the pane's sticky header (z 2). */
.kt-detail { border-top: 1px solid var(--border); padding-top: 3px;
  color: var(--muted); font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));
  max-height: 132px; flex: none; box-sizing: border-box; overflow: auto;
  scrollbar-gutter: stable; background: var(--panel); position: sticky; bottom: 0; z-index: 1; }
/* the chips' lines are balanced, so a chip that does not fit never wraps alone under a full line */
.kt-results > summary { cursor: pointer; white-space: normal; overflow-wrap: anywhere; padding: 3px 0; text-wrap: balance; }
.kt-results > summary .kt-chips { display: inline; }
.kt-results > summary .kt-chip { border: 0; padding: 0 3px; white-space: nowrap; }
/* the capture's name wraps rather than run past a narrow pane: it is the line's last chip, glued to the chip before
   it by a no-break space (ktpanel.js stripChips), so it never starts a line alone */
.kt-results > summary .kt-chip.kt-metachip { white-space: normal; }
.kt-population { display: block; color: var(--muted2); font-size: .9em; }
.kt-warp-latency { display: block; font-size: 1.15em; color: var(--fg); }
.kt-exposed { color: var(--warn); }
.kt-hidden { color: var(--ok); }
.kt-detail b { color: var(--fg); }
.kt-detail code { color: var(--info); }
.kt-restline { color: var(--muted); padding-top: 3px; }
/* Bring-into-view lands between the sticky bar and the sticky detail line (holdScrollMargins). */
.kt-canvas * {
  scroll-margin-top: var(--kt-bar-h, 0px); scroll-margin-bottom: var(--kt-detail-h, 0px); }
/* A toolbar that scrolls with the rows covers nothing, so bring-into-view keeps no room for it. */
.kt-canvas.kt-bar-scrolls { --kt-bar-h: 0px; }
.kt-canvas svg.kt-flags {
  scroll-margin-bottom: calc(var(--kt-detail-h, 0px) + var(--kt-flags-tail, 0px)); }
.kt-secs { display: flex; flex-direction: column; gap: 1px; }
.kt-sec { display: grid; grid-template-columns: 7.5ch 1fr; gap: 8px;
  align-items: baseline; padding: 1px 0; }
.kt-sec + .kt-sec { border-top: 1px solid var(--border); }
.kt-seclbl { color: var(--muted2); text-transform: uppercase;
  font-size: max(min(9px, var(--chrome-floor, 10px)), calc(9px * var(--chrome-scale, 1))); letter-spacing: .04em; }
.kt-secbody { color: var(--muted); }
.kt-secbody b { color: var(--fg); }
.kt-secbody code { color: var(--info); }
.kt-cls { display: inline-flex; align-items: center; gap: 4px; }
.kt-cls i { width: 8px; height: 8px; border-radius: 2px; display: inline-block; }
.kt-canvas { position: relative; }
.kt-sel { position: absolute; top: 0; pointer-events: none;
  background: var(--hl); border-left: 1px solid var(--hlborder);
  border-right: 1px solid var(--hlborder); }
.kt-zoombtn { border: 1px solid var(--border); border-radius: 3px;
  background: var(--chip); color: var(--fg); cursor: pointer;
  padding: 0 7px; font: inherit; }
.kt-zoombtn:hover { background: var(--hl); }
.kt-zoombtn[disabled] { opacity: .45; cursor: default; }
.kt-viewoptions { min-width: 0; }
.kt-viewoptions > summary, .kt-activity-options > summary { cursor: pointer;
  color: var(--muted); white-space: nowrap; padding: 3px 8px;
  border: 1px solid var(--border); border-radius: 5px; list-style: none; }
.kt-viewoptions > summary::after, .kt-activity-options > summary::after { content: " ▾"; color: var(--muted2); }
.kt-viewoptions > summary::-webkit-details-marker, .kt-activity-options > summary::-webkit-details-marker { display: none; }
/* Open, a fold's summary keeps its place on its row and its body takes the row's next line: the fold's box goes
   (display: contents), so the summary and the body are items of the row's own flex line. */
.kt-viewoptions[open], .kt-activity-options[open], .kt-activity-stats[open],
.kt-viewoptions[open]::details-content, .kt-activity-options[open]::details-content,
.kt-activity-stats[open]::details-content { display: contents; }
.kt-viewoptions[open] > summary, .kt-activity-options[open] > summary {
  color: var(--accent); background: var(--hl); border-color: var(--hlborder); }
.kt-viewoptions > .kt-optiongrid, .kt-activity-options > .kt-optiongrid,
.kt-activity-stats > .kt-activity-statsbody { order: 1; flex: 1 1 100%; }
.kt-optiongrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr));
  gap: 8px 14px; margin-top: 6px; padding: 8px; background: var(--panel);
  border: 1px solid var(--border); border-radius: 6px; white-space: normal; }
.kt-optiongroup { display: flex; align-content: flex-start; align-items: center;
  flex-wrap: wrap; gap: 5px 10px; min-width: 0; margin: 0; padding: 0; border: 0; }
.kt-optiongroup > legend { margin-bottom: 4px; padding: 0; color: var(--muted2);
  font-size: 10px; letter-spacing: .06em; text-transform: uppercase; }
.kt-optiongroup .kt-lg, .kt-optionnote { flex: 1 1 100%; color: var(--muted2);
  font-size: 10px; line-height: 1.4; overflow-wrap: anywhere; }
.kt-optiongroup label:has(> input:disabled, > select:disabled),
.kt-canvasbar label:has(> input:disabled, > select:disabled) { color: var(--muted2); opacity: .5; }
.kt-optiongroup select, .kt-optiongroup input { max-width: 100%; }
.kt-toolbar-main, .kt-toolbar-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 3px 12px; min-width: 0; }
.kt-toolbar-main { flex: 1 1 auto; }
.kt-toolbar-actions { margin-left: auto; gap: 4px; }
.kt-canvasbar :is(button, summary, select, input):focus-visible,
.kt-activity :is(button, summary, select, input):focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.kt-canvasbar { position: sticky; top: 0; z-index: 1; background: var(--bg);
  display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px;
  max-width: 100%; white-space: nowrap; box-sizing: border-box;
  font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));
  margin: 4px 0 0; padding: 5px 0; border-block: 1px solid var(--border); scrollbar-width: thin; }
.kt-canvas.kt-bar-scrolls > .kt-canvasbar { position: static; }   /* a short scroller: ktdetail.js holdDetailHeight */
.kt-canvasbar > * { flex: 0 0 auto; }
.kt-canvasbar > .kt-toolbar-main { flex: 1 1 auto; max-width: 100%; }
.kt-canvasbar select { field-sizing: content; padding: 2px 4px; border-radius: 4px; }
.kt-canvasbar .kt-viewpair { position: sticky; left: 0; z-index: 1; display: inline-flex;
  gap: 4px; background: var(--bg); }
.kt-canvasbar .kt-zoombtn, .kt-activity-toggle { min-height: 24px; border-radius: 5px; }
.kt-tlonly-btn[aria-pressed="true"] { background: var(--hl); color: var(--accent); border-color: var(--hlborder); }
@container ktime (max-width: 500px) {
  .kt-toolbar-main { gap: 2px 8px; }
  .kt-toolbar-actions { margin-left: 0; }
  .kt-canvasbar { gap: 4px 8px; }
  .kt-rowlimit .kt-rowtotal { display: none; }
}
/* Timeline only: the bar is the one line over the timeline. A timeline too narrow to hold the
   view's own controls beside the pair keeps them behind View options, and open, they take the line under it. */
@container ktime (max-width: 1099px) {
  .kt-tlonly .kt-canvasbar:not(:has(> .kt-viewoptions[open])) > .kt-toolbar-main { display: none; }
  .kt-tlonly .kt-canvasbar:has(> .kt-viewoptions[open]) > .kt-toolbar-main { order: 1; flex: 1 1 100%; }
}
/* The full window layer: under the pinned tips (.kt-pintip z 2100) and the tooltips over them (.tooltip and .kt-tip
   2200), over the page. It is
   the rows' scroller, so the bar sticks at its top and the virtual pages paint as it scrolls. */
.kt-full { position: fixed; inset: 0; z-index: 45; background: var(--bg);
  overflow: auto; padding: 4px 10px 10px; box-sizing: border-box; }
.kt-full-btn[aria-pressed="true"] { background: var(--hl); border-color: var(--hlborder);
  color: var(--fg); font-weight: 600; }
.kt-full-btn .ki { vertical-align: -2px; margin-right: 4px; }
/* The graph's foot is one line: the series legend, then the window stats fold at its end. */
.kt-activity-controls, .kt-activity-types, .kt-activity-foot {
  display: flex; align-items: center; flex-wrap: wrap; gap: 4px 10px;
  padding: 2px 4px; }
.kt-activity-controls label, .kt-activity-types label, .kt-activity-foot > span {
  display: inline-flex; align-items: center; gap: 3px; white-space: nowrap; }
.kt-activity-controls input[type=number] { width: 5em; }
.kt-activity { padding: 5px 0 6px; }
.kt-activity-head { display: flex; align-items: center; flex-wrap: wrap; gap: 4px 8px; }
.kt-activity-head > .kt-activity-controls { flex: 1 1 auto; padding: 0; gap: 4px 6px; }
.kt-activity-head > .kt-activity-controls label { border: 1px solid var(--border);
  border-radius: 5px; padding: 2px 6px; color: var(--muted); cursor: pointer; }
.kt-activity-head > .kt-activity-controls label:has(:checked) { background: var(--hl);
  color: var(--fg); border-color: color-mix(in srgb, var(--accent) 35%, var(--border)); }
.kt-activity-title { color: var(--fg); font-weight: 600; }
.kt-activity-options .kt-optiongroup label { font-size: 11px; white-space: normal; }
.kt-activity-options .kt-optiongroup input[type=number] { width: 5em; }
/* 28ch holds the longest value, "% of hardware capacity", beside the arrow; at 22ch "% of observed peak" lost its k */
.kt-activity-options .kt-optiongroup select { max-width: min(100%, 28ch); }
.kt-activity-caveat { color: var(--muted2); font-size: 10px; cursor: help; }
.kt-activity-plot { display: block; }
.kt-activity-foot > span { font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); }
.kt-activity-options { padding: 0; }
.kt-activity-stats, .kt-activity-stats > summary { margin-left: auto; }
.kt-activity-options > summary, .kt-activity-stats > summary { cursor: pointer; color: var(--muted); }
.kt-activity-stats table { border-collapse: collapse; font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
.kt-activity-stats th, .kt-activity-stats td { text-align: right; padding: 1px 12px; font-variant-numeric: tabular-nums; }
.kt-activity-stats th:first-child, .kt-activity-stats td:first-child { text-align: left; padding-left: 0; }
.kt-activity-stats td:first-child svg { margin-right: 5px; }
.kt-activity-stats .kt-lg { display: block; margin-top: 2px; color: var(--muted2);
  font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); }
.kt-activity-stats table { display: block; max-width: 100%; overflow-x: auto; }
.kt-activity-loadnote { padding: 1px 4px; overflow-wrap: anywhere; }
.kt-dense-row { cursor: pointer; }
.kt-dense-hit { fill: transparent; }
.kt-dense-life { stroke: var(--kt-cta, var(--muted)); stroke-width: 1; }
.kt-dense-exit { stroke: var(--muted2); stroke-width: 1; }
.kt-dense-row:hover .kt-dense-life { stroke-width: 1.5; filter: brightness(1.2); }
.kt-wrow[style] .kt-life { stroke: var(--kt-cta); stroke-width: 2; }
.kt-wrow[style] .kt-rowbg { cursor: pointer; }
.kt-dense-collapse { fill: var(--accent); cursor: pointer; }
.lg-fold.kt-footer { display: block; margin-top: 6px; }
.kt-footer > summary { display: flex; align-items: baseline; justify-content: space-between;
  gap: 12px; cursor: pointer; list-style: none; color: var(--muted); }
.kt-footer > summary::-webkit-details-marker { display: none; }
.kt-displaynote { cursor: default; font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
.kt-legend-toggle { flex: none; }
.kt-legend-toggle::before { content: "▸ "; }
.kt-footer[open] .kt-legend-toggle::before { content: "▾ "; }
.kt-canvasbar .kt-zoombtn { background: var(--panel); }
.kt-wsum { display: flex; flex-wrap: wrap; gap: 4px 10px; align-items: center; }
.kt-wgroup { margin: 2px 0 2px 4px; border-left: 2px solid var(--border);
  padding-left: 6px; color: var(--fg); }
.kt-wgroup > summary { cursor: pointer; display: flex; flex-wrap: wrap;
  gap: 6px; align-items: baseline; list-style: none; }
.kt-wgroup > summary::-webkit-details-marker { display: none; }
.kt-wgroup > summary::before { content: "▸"; color: var(--muted); }
.kt-wgroup[open] > summary::before { content: "▾"; }
.kt-wsev { font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); border-radius: 8px;
  padding: 0 6px; border: 1px solid var(--border); color: var(--muted);
  white-space: nowrap; }
.kt-wsev-precision { color: var(--bad); border-color: var(--bad); }
.kt-wsev-cycles { color: var(--warn); border-color: var(--warn2); }
.kt-wsev-info { color: var(--muted); }
.kt-wgroup.kt-wg-precision { border-left-color: var(--bad); }
.kt-wgroup.kt-wg-cycles { border-left-color: var(--warn2); }
.kt-wcount { color: var(--muted); }
.kt-waction { color: var(--muted); margin: 1px 0 1px 14px; }
.kt-canvas:focus { outline: 1px solid var(--hlborder); outline-offset: -1px; }
.kt-canvas:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.kt-dense-row:focus { outline: none; }
.kt-dense-row:focus-visible .kt-dense-hit { fill: var(--accent); fill-opacity: .35; }
.kt-dense-collapse:focus-visible { outline: 1px solid var(--accent); }
.kt-legend { display: flex; flex-wrap: wrap; gap: 4px 14px; }
.kt-legend .kt-lg { display: inline-flex; align-items: center; gap: 5px;
  color: var(--muted); font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
.kt-sw { width: 11px; height: 8px; border-radius: 2px; display: inline-block; }
.kt-sw.kt-hollow { background: none; border: 1px dashed var(--muted2); }
.kt-sw.kt-sw-block, .kt-cardsw.kt-cardsw-block { background: color-mix(in srgb, var(--fg) 8%, transparent);
  border: 1px dashed var(--fg); box-sizing: border-box; }
.kt-sw.kt-sw-bracket, .kt-cardsw.kt-cardsw-bracket {
  background: color-mix(in srgb, var(--kt-bracket) 12%, transparent);
  border: 1.5px solid var(--kt-bracket); box-sizing: border-box; }
.kt-sw.kt-sw-mark { width: 7px; background: linear-gradient(90deg, transparent 3px,
  var(--kt-mark) 3px 4px, transparent 4px); position: relative; }
.kt-sw.kt-sw-mark::after { content: ""; position: absolute; left: 4px; top: 0; width: 4px; height: 3px;
  background: var(--kt-mark); }
.kt-lgkey { flex: 1 1 100%; display: flex; flex-wrap: wrap; align-items: center; gap: 3px 6px;
  padding-bottom: 3px; border-bottom: 1px solid var(--border); margin-bottom: 2px; }
.kt-lghead { flex: 1 1 100%; color: var(--muted2); font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); }
.kt-lgtog { display: inline-flex; align-items: center; gap: 5px; font: inherit;
  font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); color: var(--fg); background: var(--panel);
  border: 1px solid var(--border); border-radius: 3px; padding: 1px 6px; cursor: pointer; }
.kt-lgtog:hover { background: var(--hl); }
.kt-lgtog.kt-lgoff { color: var(--muted2); border-style: dashed; background: none; }
.kt-lgtog.kt-lgoff .kt-sw { opacity: .3; }
.kt-lgtog.kt-lgoff .kt-lgname { text-decoration: line-through; }
.kt-lgcls { color: var(--muted); }
.kt-lgn { color: var(--muted2); font-variant-numeric: tabular-nums; }
.kt-lgn::before { content: "×"; }
.kt-lgabsent { color: var(--muted2); font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); }
.kt-lghid { color: var(--warn); display: inline-flex; align-items: center; gap: 6px; margin-right: 10px; }
.kt-lghid b { color: var(--warn); font-weight: 600; }
.kt-empty { color: var(--muted); font-size: max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1)));
  padding: 8px 2px; }
.kt-empty code { color: var(--info); }
.kt-empty > div + div { margin-top: 6px; }
.kt-emptyhead b { color: var(--fg); }
.kt-emptyact { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.kt-emptyact .kt-openstored { padding: 2px 12px; color: var(--accent);
  border-color: color-mix(in srgb, var(--accent) 55%, var(--border)); }
.kt-emptywhat { color: var(--muted2); }
.kt-fail { color: var(--bad); }
/* a reading width: on a 7680 px pane a wait's cycles sat 3500 px from its name */
.kt-card { flex: 1 1 100%; max-width: 220ch; display: flex; flex-direction: column; gap: 1px;
  font-size: max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); color: var(--muted); }
/* the copy button ends the card's fold line; it once had a line of its own that held nothing else */
.kt-cardfold > summary .kt-cardcopy { margin-left: auto; }
/* the line keeps the card's reading width, or the copy button would end it at a 7680 px pane's far edge */
.kt-cardfold > summary { max-width: 220ch; }
.kt { container: ktime / inline-size; }
.kt-cardcontent { display: grid; gap: 6px 18px; min-width: 0; }
.kt-cardwaits, .kt-cardmetrics { min-width: 0; }
/* Each row is a subgrid of one column set, so a longer spread never moves its cycles off its neighbours'.
   The label, cycles, share and n columns are as wide as their widest cell ("175.6k cy", "n 2048"), and the
   last three hold the latency, the class tag and a warning chip. Under 760 px a row takes two lines instead,
   so the name keeps its words. */
.kt-cardwaits { display: grid; align-content: start; column-gap: 10px;
  grid-template-columns: max-content minmax(12ch, 1fr) max-content max-content max-content auto auto auto; }
.kt-cardwaits > * { grid-column: 1 / -1; }
.kt-cardwaits > .kt-cardrow, .kt-cardwaits > .kt-cardrow.kt-cardnot {
  grid-template-columns: subgrid; }
.kt-cardwaits > .kt-cardnot .kt-cardval { grid-column: 3 / -1; }
/* an untimed mark's explanation wraps in the room the columns already have: sized by its words, it widened the
   content-sized columns it spans and left a narrow card's names no room */
.kt-cardwaits > .kt-cardnot .kt-cardval { contain: inline-size; white-space: normal; }
/* a wait with no latency figure keeps its tag in the tag column, not stretched over the latency one */
.kt-cardwaits .kt-cardtag { grid-column: 7; }
.kt-cardmetrics .kt-cardrow { grid-template-columns: 10ch minmax(0, 1fr); }
.kt-cardmetrics .kt-cardlbl { white-space: nowrap; }
.kt-cardmetrics .kt-cardval { white-space: normal; }
.kt-cardmetrics .kt-fact { display: inline-block; max-width: 100%; }
/* a kernel's many loops scroll in place, so the timeline stays in reach */
.kt-looptable { max-height: 15em; overflow: auto; margin-top: 4px; }
.kt-looptable table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
.kt-looptable th { position: sticky; top: 0; background: var(--panel); text-align: left; font-weight: 600; }
/* a cell too narrow for its figures puts the next one on a line of its own, whole, instead of cutting it off */
.kt-looptable th, .kt-looptable td { padding: 1px 12px 1px 0; vertical-align: baseline; }
.kt-looptable th, .kt-looptable td > span { white-space: nowrap; }
.kt-looptable .kt-loopwhynot { color: var(--muted); }
.kt-loopns, .kt-loopstore, .kt-looplead { color: var(--muted); }
@container ktime (min-width: 1000px) {
  /* the loop row takes a second column; a card without one keeps its waits full width */
  .kt-cardcontent:has(> .kt-cardmetrics) { grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); }
  .kt-cardmetrics { border-left: 1px solid var(--border); padding-left: 12px; }
}
@container ktime (max-width: 760px) {
  .kt-cardwaits { grid-template-columns: max-content minmax(0, 1fr) max-content max-content; column-gap: 4px; }
  .kt-cardtop .kt-cardn, .kt-cardtop .kt-cardtag:empty, .kt-cardtop .kt-cardlat:empty { display: none; }
  .kt-cardtop .kt-cardlat, .kt-cardtop .kt-cardtag { grid-column: 2 / -1; white-space: normal; }
  /* the loop table takes the card's whole width, its label above it */
  .kt-cardmetrics .kt-cardloop:has(.kt-looptable) { grid-template-columns: minmax(0, 1fr); }
  .kt-cardloop:has(.kt-looptable) > .kt-cardval { grid-column: 1; }
}
.kt-cardrow { display: grid; align-items: baseline; column-gap: 10px;
  grid-template-columns: 8ch minmax(12ch, 1fr) 9ch 7ch 5ch auto auto;
  padding: 1px 4px; border-radius: 3px; min-height: 18px; }
.kt-cardrow.kt-cardtop { cursor: pointer; }
.kt-cardhangs { margin-bottom: 4px; }
.kt-cardrow.kt-cardtop.kt-cardhang { grid-template-columns: 5ch minmax(0, 1fr); }
.kt-cardrow.kt-cardtop:hover, .kt-cardrow.kt-cardtop.kt-pin,
.kt-cardrow.kt-cardtop:focus-visible { background: var(--hl); outline: none; }
.kt-cardrow.kt-cardtop:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.kt-cardlbl { color: var(--muted2); text-transform: uppercase;
  font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); letter-spacing: .04em; }
.kt-cardname { color: var(--fg); overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; display: flex; align-items: center; gap: 6px; min-width: 0; }
.kt-cardname span { overflow: hidden; text-overflow: ellipsis; }
.kt-cardsw { flex: none; width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
.kt-cardcy { text-align: right; white-space: nowrap; }
.kt-cardcy b { color: var(--fg); font-size: max(min(14px, var(--chrome-floor, 10px)), calc(14px * var(--chrome-scale, 1))); font-weight: 700; }
.kt-cardshare { text-align: right; white-space: nowrap; color: var(--fg); }
.kt-cardshare.kt-share3 { color: var(--bad); font-weight: 700; }
.kt-cardshare.kt-share2 { color: var(--warn); font-weight: 600; }
.kt-cardn { white-space: nowrap; }
.kt-cardlat { white-space: nowrap; color: var(--muted); }
.kt-cardlat b { color: var(--fg); }
.kt-cardtag { white-space: nowrap; justify-self: start; }
.kt-cardtag:not(:empty) { border: 1px solid var(--border); border-radius: 8px;
  padding: 0 6px; font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); color: var(--muted); }
.kt-cardval { grid-column: 2 / -1; color: var(--muted); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.kt-cardblock .kt-cardval { grid-column: 3 / -1; }
.kt-cmk, .kt-markname { color: var(--kt-mark); }
.kt-cardwhere { color: var(--muted); }
.kt-cardmark .kt-cardshare { color: var(--muted); }
.kt-cardrow.kt-cardnot { grid-template-columns: 8ch max-content minmax(0, 1fr); }
.kt-cardnot .kt-cardval { grid-column: 3; min-width: 0; }
.kt-cardval b { color: var(--fg); }
.kt-cardval .kt-bad { color: var(--bad); }
.kt-cardval .kt-warn, .kt-cardval.kt-warn,
.kt-cardsumtxt .kt-warn { color: var(--warn); }
.kt-copybtn { border: 1px solid var(--border); border-radius: 3px; background: var(--chip);
  color: var(--fg); cursor: pointer; padding: 0 7px; font: inherit; margin-left: auto; }
.kt-copybtn:hover { background: var(--hl); }
.kt-copybtn.kt-copied { color: var(--ok); border-color: var(--ok2); }
.kt-bandlbl { fill: var(--fg); font-size: 8px; font-weight: 600; pointer-events: none; }
.kt-wbtrack { fill: var(--chip); stroke: var(--border); stroke-width: .6; }
.kt-wbfill { fill: var(--muted2); }
.kt-wbfill.kt-wbhot { fill: var(--warn); }
.kt-wbtxt { fill: var(--muted); font-size: 9px; }
.kt-wbtxt.kt-wbhot { fill: var(--warn); font-weight: 700; }
.tooltip.kt-hovtip { max-width: 560px; }
.kt-secbody b.kt-big { font-size: max(min(14px, var(--chrome-floor, 10px)), calc(14px * var(--chrome-scale, 1))); }
.kt-pintip { position: fixed; z-index: 2100; min-width: 260px; max-width: min(620px, 92vw);
  max-height: 70vh; overflow: auto; background: var(--panel); color: var(--fg);
  border: 1px solid var(--hlborder); border-radius: 6px; padding: 0 0 6px 0;
  font-size: max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); line-height: 1.45; user-select: text;
  box-shadow: 0 8px 24px color-mix(in srgb, var(--bg) 60%, transparent); }
.kt-pinbar { display: flex; align-items: center; gap: 6px; padding: 3px 6px 3px 8px;
  border-bottom: 1px solid var(--border); background: var(--chip); cursor: move;
  border-radius: 6px 6px 0 0; user-select: none; }
.kt-pingrip { flex: none; display: inline-flex; align-items: center; justify-content: center;
  width: 14px; height: 18px; margin: 0 -2px 0 -4px; border-radius: 3px; color: var(--muted); }
.kt-pingrip:hover { color: var(--fg); background: var(--hl); }
.kt-pingrip:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; color: var(--fg); }
.kt-pintitle { flex: 1 1 auto; font-weight: 600; color: var(--fg); overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.kt-pinbtn { border: 1px solid var(--border); border-radius: 3px; background: var(--panel);
  color: var(--fg); cursor: pointer; padding: 0 6px; font: inherit; line-height: 1.4; }
.kt-pinbtn:hover { background: var(--hl); }
.kt-pinkeep[aria-pressed="true"] { background: var(--hl); border-color: var(--accent); color: var(--accent); }
.kt-pinbtn:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.kt-pinbtn.kt-copied { color: var(--ok); border-color: var(--ok2); }
.kt-pinstep, .kt-pinsame { padding: 0 4px; }
.kt-pinsame { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 55%, var(--border)); }
.kt-pinbtn:disabled, .kt-pinbtn:disabled:hover { background: var(--panel); opacity: 0.35; cursor: default; }
.kt-pinbody { padding: 4px 8px 0 8px; }
.kt-goto { border: 0; padding: 0; margin: 0; background: none; font: inherit; color: inherit; text-align: inherit;
  cursor: pointer; text-decoration: underline dotted; }
.kt-goto:enabled:hover, .kt-goto:focus-visible { text-decoration: underline; }
.kt-goto:disabled { cursor: inherit; text-decoration: none; }
.kt-goto:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.kt-tlonly-btn[aria-pressed="true"] { background: var(--hl); border-color: var(--hlborder);
  color: var(--fg); font-weight: 600; }
.kt-cardfold { flex: 1 1 100%; }
.kt-cardfold > summary { cursor: pointer; color: var(--muted); display: flex;
  align-items: baseline; gap: 6px; flex-wrap: wrap; list-style: none;
  font-size: max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); }
.kt-cardfold > summary::-webkit-details-marker { display: none; }
.kt-cardfold > summary::before { content: "▸"; color: var(--muted); }
.kt-cardfold[open] > summary::before { content: "▾"; }
.kt-cardfold > summary b { color: var(--fg); }
/* the closed line takes the room between the title and the copy button and cuts there, so it stays one line */
.kt-cardsumtxt { flex: 1 1 0; color: var(--muted); overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; min-width: 0; }
.kt-cardsumtxt b { color: var(--fg); }
.kt-cardfold[open] > summary .kt-cardsumtxt { display: none; }
.kt-wi { border-radius: 3px; padding: 0 3px; }
.kt-wi:hover { background: var(--hl); }
.kt-wpt { border: 1px solid var(--border); border-radius: 8px; padding: 0 6px;
  margin-left: 4px; font: inherit; font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1)));
  background: var(--chip); color: var(--fg); cursor: pointer; white-space: nowrap; }
.kt-wpt:hover, .kt-wpt:focus-visible { background: var(--hl); border-color: var(--hlborder); outline: none; }
.kt-wpt.kt-wpt-none { cursor: default; color: var(--muted2); background: none; }
.kt-wsh { color: var(--muted2); margin-left: 4px; font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); white-space: nowrap; }
.kt-warnref { color: var(--warn); cursor: help; }
.kt-cardwref { color: var(--warn); font-size: max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); white-space: nowrap; cursor: help; }
.kt-pinbody .kt-sec { grid-template-columns: 8ch 1fr; }
`;
  function injectCss() {
    if (typeof document === "undefined" || document.getElementById("ktStyle")) return;
    const s = document.createElement("style");
    s.id = "ktStyle";
    s.textContent = CSS;
    document.head.appendChild(s);
  }
  const PINNED = new Map();
  // A warp's focus buttons say what a press does now (focus: the focused warp's slot, or null).
  function labelFocus(root, focus) {
    root?.querySelectorAll?.(".kt-focusbtn").forEach((b) => {
      const on = focus === +b.dataset.warp;
      b.textContent = on ? "unfocus" : "focus";
      b.title = on ? "The SASS gutter goes back to the median over warps" : "The SASS gutter shows this warp's own waits";
    });
  }
  // The hover card answers a hover unless the tooltips switch is off (tooltips.js KTooltips.mode), "?" first
  // included: the card opens with no "?" of its own (hoverTip below). Off, the detail line answers.
  const cardOn = () => !(typeof window !== "undefined" && window.KTooltips
    && typeof window.KTooltips.mode === "function" && window.KTooltips.mode() === "off");
  const hasDom = () => typeof document !== "undefined"
    && typeof HTMLElement !== "undefined";
  function closePinTip(key) {
    const el = PINNED.get(key);
    if (!el) return false;
    PINNED.delete(key);
    // A keyboard user inside the tip must not fall out of the widget: the canvas takes focus back.
    const held = typeof document !== "undefined" && el.contains
      && el.contains(document.activeElement);
    if (el._ktFloat) { el._ktFloat.destroy(); el._ktFloat = null; }
    if (el.parentNode) el.parentNode.removeChild(el);
    if (held) {
      const c = document.querySelector(".kt-canvas");
      if (c && c.focus) c.focus();
    }
    return true;
  }
  function closePinTips() {
    [...PINNED.keys()].forEach(closePinTip);
  }
  const OWN_TIP = /^kt\d+\|/;
  function pinTip(o) {
    if (!hasDom() || !o || !o.key) return null;
    const kept = PINNED.get(o.key)?.dataset.keepOpen === "true";
    for (const [key, tip] of PINNED) {
      if (key === o.key || tip.dataset.keepOpen !== "true") closePinTip(key);
    }
    const el = document.createElement("div");
    el.dataset.keepOpen = String(kept);
    el.className = "kt-pintip";
    el.dataset.tipBeside = "";         // the tips of its controls and spans open beside it (tooltips.js)
    el.dataset.key = String(o.key);
    el.setAttribute("role", "dialog");
    el.setAttribute("aria-label", "pinned: " + (o.title || "details"));
    // KChrome.float keeps the tip on screen through drags and resizes; without it, a clamped bar drag.
    const KC = typeof window !== "undefined" && window.KChrome
      && typeof window.KChrome.float === "function" ? window.KChrome : null;
    const gripSvg = typeof window !== "undefined" && window.KIcons
      ? window.KIcons.svg("grip", { size: 12 }) : "⠿";
    el.innerHTML = `<div class="kt-pinbar">`
      + (KC ? `<span class="kt-pingrip" tabindex="0" role="button" `
        + `aria-label="Move this tip: arrow keys move it, Home puts it back" `
        + `title="Drag to move. Arrow keys move it (Shift: further); Home or a `
        + `double-click puts it back">`
        + `${gripSvg}</span>` : "")
      + `<span class="kt-pintitle">`
      + `${esc(o.title || "pinned")}</span>`
      + (o.step ? stepBtn(-1, o.step.what) + stepBtn(1, o.step.what) + stepBtn(-1) + stepBtn(1) : "")
      + `<button type="button" class="kt-pinbtn kt-pinkeep" aria-pressed="${kept}" title="Keep this tip open when another one opens" data-tip="help">keep open</button>`
      + `<button type="button" class="kt-pinbtn kt-pincopy">copy</button>`
      + `<button type="button" class="kt-pinbtn kt-pinclose" aria-label="Close" `
      + `title="Close (Esc closes every pinned tip)">×</button></div>`
      + `<div class="kt-pinbody">${o.html || ""}</div>`;
    if (o.step) paintSteps(el, o.step.near);
    el.dataset.text = String(o.text || "");
    el._ktWithin = o.within || null;
    fitWidth(el);
    // A stepped tip keeps its right edge: it is no wider than the room left of that edge,
    // so its text wraps rather than the box sliding right under the pointer.
    if (o.spot) el.style.maxWidth = `min(${el.style.maxWidth || "620px, 92vw"}, `
      + `${o.spot.room != null ? o.spot.room : o.spot.right - 8}px)`;
    document.body.appendChild(el);
    // A second box opens a little lower so two pins never sit exactly on top of each other.
    const stagger = 18 * (PINNED.size % 6);
    el._ktStagger = stagger;
    // A step from another tip opens with that tip's top right corner, so the arrows
    // and the buttons beside them stay under the pointer whatever the new width.
    const start = (size) => (o.spot ? { left: o.spot.right - ((size && size.width) || 300), top: o.spot.top }
      : spotFor(o.x, o.y, (size && size.width) || 300, (size && size.height) || 120, stagger, o.within));
    if (o.spot) el._ktMoved = true;
    const bar = el.querySelector(".kt-pinbar");
    if (KC) {
      // Home or a double-click on the bar puts it back beside the click.
      const fl = KC.float(el, { handle: bar, grip: el.querySelector(".kt-pingrip"),
        start, margin: 8,
        // Moved by the reader: it stops following its band.
        onMove: (how) => { el._ktMoved = how !== "reset"; },
        maxHeight: () => {
          const vh = typeof innerHeight === "number" ? innerHeight * 0.7 : 560;
          const W = el._ktWithin;      // the pane now (followTips updates it)
          return W ? Math.max(120, Math.min(vh, W.bottom - W.top - 16)) : vh;
        } });
      el._ktFloat = fl;
      fl.place();
    } else {
      const p = start(el.getBoundingClientRect());     // exact, as KChrome.float measures it
      el.style.left = p.left + "px";
      el.style.top = p.top + "px";
      dragBy(el, bar);
    }
    PINNED.set(o.key, el);
    if (typeof o.anchor === "function") el._ktAnchor = o.anchor;
    const keep = el.querySelector(".kt-pinkeep");
    if (keep) keep.onclick = () => {
      const on = el.dataset.keepOpen !== "true";
      el.dataset.keepOpen = String(on);
      keep.setAttribute("aria-pressed", String(on));
    };
    el.querySelectorAll(".kt-pinstep, .kt-pinsame").forEach((b) => {
      b.onclick = (e) => { e.stopPropagation(); o.step.go(+b.dataset.dir, el, b.classList.contains("kt-pinsame")); };
    });
    const close = el.querySelector(".kt-pinclose");
    if (close) close.onclick = () => closePinTip(o.key);
    const copy = el.querySelector(".kt-pincopy");
    if (copy) copy.onclick = (e) => copyText(el.dataset.text, e.currentTarget);
    return el;
  }
  // A tip's step arrow: the white pair walks the warp's items in time order; the amber pair (given `what`
  // the pinned point is: wait, mark or point) walks the times that point itself fires on the warp.
  function stepBtn(dir, what) {
    const tip = what ? `${dir < 0 ? "Previous" : "Next"} time this ${what} fires on this warp`
      : dir < 0 ? "Previous item of this warp" : "Next item of this warp";
    return `<button type="button" class="kt-pinbtn ${what ? "kt-pinsame" : "kt-pinstep"}" data-dir="${dir}" `
      + `title="${tip}" aria-label="${tip}">${dir < 0 ? "←" : "→"}</button>`;
  }
  // What a tip's arrows reach, `near` = {prev, next, same: {prev, next}} (null: nothing). An arrow with
  // nothing that way is disabled; the amber pair shows only while the point fires again on this warp.
  function paintSteps(el, near) {
    el.querySelectorAll(".kt-pinstep, .kt-pinsame").forEach((b) => {
      const same = b.classList.contains("kt-pinsame"), pair = near && (same ? near.same : near);
      b.disabled = !(pair && pair[+b.dataset.dir < 0 ? "prev" : "next"]);
      if (same) b.hidden = !(pair && (pair.prev || pair.next));
    });
  }
  function dragBy(el, bar) {
    if (!bar) return;
    bar.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || (e.target.closest && e.target.closest("button"))) return;
      el._ktMoved = true;
      const r = el.getBoundingClientRect();
      const dx = e.clientX - r.left, dy = e.clientY - r.top;
      const clamp = (v, hi) => Math.max(8, Math.min(v, hi));
      const move = (m) => {
        el.style.left = clamp(m.clientX - dx, innerWidth - 8 - r.width) + "px";
        el.style.top = clamp(m.clientY - dy, innerHeight - 8 - Math.min(r.height, 120)) + "px";
      };
      const up = () => {
        document.removeEventListener("mousemove", move);
        document.removeEventListener("mouseup", up);
      };
      document.addEventListener("mousemove", move);
      document.addEventListener("mouseup", up);
      e.preventDefault();
    });
  }
  // Put the focus back after a deferred draw only when nothing else took it: it
  // fell to <body> with the replaced DOM, or it is still in our host.
  function focusIsOurs(active, host) {
    if (!active || active === document.body || active === document.documentElement) return true;
    return !!(host && host.contains && host.contains(active));
  }
  // The card narrows to a narrow pane (its CSS min-width, 260 px, still holds).
  function fitWidth(el) {
    const W = el._ktWithin;
    el.style.maxWidth = W && W.right - W.left - 16 < 620
      ? Math.max(260, W.right - W.left - 16) + "px" : "";
  }
  function spotFor(x, y, w, h, stagger, within) {
    const vw = typeof innerWidth === "number" ? innerWidth : 1200;
    const vh = typeof innerHeight === "number" ? innerHeight : 800;
    let left = (x != null ? x + 12 : 40) + stagger;
    let top = (y != null ? y + 14 : 40) + stagger;
    if (left + w > vw - 8) left = Math.max(8, vw - w - 8);
    if (top + h > vh - 8) top = Math.max(8, y != null ? y - h - 10 : vh - h - 8);
    return within ? inside(within, left, top, w, h, y) : { left, top };
  }
  function inside(R, left, top, w, h, y) {
    if (left + w > R.right - 8) left = R.right - w - 8;
    if (left < R.left + 8) left = R.left + 8;
    if (top + h > R.bottom - 8) top = y != null && y - h - 10 >= R.top + 8 ? y - h - 10 : R.bottom - h - 8;
    if (top < R.top + 8) top = R.top + 8;
    return { left, top };
  }
  // `at` null: a keyboard pin; {x, y, band: true}: a click on a band; other
  // {x, y}: a box outside the timeline (a SASS gutter cell, a card row). Only the
  // timeline's own pins stay inside the pane and follow their band.
  function tipPlan(at, br, box) {
    const own = !at || !!at.band;
    const x = at ? at.x : br ? br.right : box ? box.left + 140 : null;
    const y = at ? at.y : br ? br.top : box ? box.top + 10 : null;
    const fx = own && br && x != null && br.width ? (x - br.left) / br.width : 0;
    const dy = own && br && y != null ? y - br.top : 0;
    return { x, y, own, follow: own && !!br, fx, dy };
  }
  // A tip follows its band through zoom, pan and scroll until the reader drags it.
  // While the band is out of view the tip stays put: hiding it took its grip,
  // copy and close away. el._ktAnchor() is {x, y, within}, {within}, or null.
  function followTips() {
    for (const el of PINNED.values()) {
      if (!el._ktAnchor || el._ktMoved) continue;
      const a = el._ktAnchor();
      if (!a) continue;
      el._ktWithin = a.within;
      fitWidth(el);
      if (el._ktFloat && el._ktFloat.fit) el._ktFloat.fit();   // re-reads the height cap
      const r = el.getBoundingClientRect();
      const p = a.x == null ? inside(a.within, r.left, r.top, r.width, r.height, null)
        : spotFor(a.x, a.y, r.width, r.height, el._ktStagger || 0, a.within);
      if (el._ktFloat && el._ktFloat.moveTo) el._ktFloat.moveTo(p.left, p.top);
      else { el.style.left = p.left + "px"; el.style.top = p.top + "px"; }
    }
  }
  let followRaf = 0;
  if (hasDom())
    document.addEventListener("scroll", () => {
      if (!PINNED.size || followRaf || typeof requestAnimationFrame !== "function") return;
      followRaf = requestAnimationFrame(() => { followRaf = 0; followTips(); });
    }, { capture: true, passive: true });
  // Window capture phase: tooltips.js (document, capture) stops an Escape that
  // closes a focused title popup, and window capture runs first.
  if (hasDom())
    window.addEventListener("keydown", (e) => {
      // Escape closes the innermost thing only. A press another overlay took, or one
      // typed into a field or dialog, is left alone. A press that closes the tips is
      // claimed here, before any document listener; the widget's own handlers leave
      // full window, timeline-only and the warp focus for the next press.
      if (e.key !== "Escape" || e.defaultPrevented || !PINNED.size || ownsEscape(e)) return;
      closePinTips();
      e.ktTipsClosed = true;
      e.preventDefault();
      e.stopPropagation();
    }, true);
  function ownsEscape(e) {
    const t = e && e.target;
    if (!t || !t.closest || t.closest(".kt-pintip")) return false;
    return !!t.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"]), '
      + '[role="textbox"], [role="combobox"], [role="listbox"], [role="menu"], '
      + 'dialog[open], [role="dialog"], [aria-modal="true"]');
  }
  // Async clipboard first; selection + execCommand where the page lacks permission.
  function copyText(text, btn) {
    const done = (ok) => {
      if (!btn) return;
      if (btn.dataset.label == null) btn.dataset.label = btn.textContent;
      btn.textContent = ok ? "copied" : "copy failed — select the text";
      btn.classList.toggle("kt-copied", !!ok);
      if (btn._ktTimer) clearTimeout(btn._ktTimer);
      btn._ktTimer = setTimeout(() => {
        btn._ktTimer = null;
        btn.textContent = btn.dataset.label; btn.classList.remove("kt-copied");
      }, 1400);
    };
    try {
      if (typeof navigator !== "undefined" && navigator.clipboard
          && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(() => done(true),
                                                 () => done(legacyCopy(text)));
        return;
      }
    } catch (e) { /* fall through */ }
    done(legacyCopy(text));
  }
  function legacyCopy(text) {
    if (!hasDom()) return false;
    const was = document.activeElement;
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
    ta.remove();
    if (was && was.focus) was.focus();      // the button keeps the focus
    return ok;
  }

  // One widget's hover card: beside the pointer and on screen, shown once the tooltip
  // layer's latch applies (tooltips.js), so a sweep opens nothing. The latch is direct: a band, a wait
  // or a box answers a hover with its card in "?" first mode too. `given` is the
  // host's own element; else the widget makes one under <body> and removes it on dispose.
  function hoverTip(given) {
    let el = given || null;
    if (!el && typeof document !== "undefined") {
      el = document.createElement("div");
      el.className = "tooltip kt-hovtip";
      el.style.display = "none";
      document.body.appendChild(el);
    }
    // Measured once per content: show() resets it.
    let size = null;
    let at = null;                      // the last pointer, for a late open
    const latch = typeof window !== "undefined" && window.KTooltips && window.KTooltips.latch
      ? window.KTooltips.latch((k) => {
          if (!el) return;
          if (k == null) { el.style.display = "none"; return; }
          el.style.display = ""; size = null;
          if (at) move(at);
        }, 0, { direct: true, card: () => el, follows: true })     // in "fade" it fades as a title's tip does
      : null;
    // Write the card; it opens when the latch says so (at once with no key or no latch).
    function show(html, key) {
      if (!el) return;
      el.innerHTML = html;
      size = null;
      if (latch && key != null) latch.set(key); else el.style.display = "";
    }
    // Beside the pointer and inside the window (tooltips.js "inside the window"): below and right of it, above or
    // left of it where that side has no room. Sized once per content, since it moves with every pointer move.
    function move(e) {
      at = { clientX: e.clientX, clientY: e.clientY };
      if (!el || el.style.display === "none") return;
      const KT = typeof window !== "undefined" ? window.KTooltips : null;
      if (!size) size = KT && KT.fitSize ? KT.fitSize(el) : ((r) => [r.width, r.height])(el.getBoundingClientRect());
      const [left, top] = KT && KT.fitAt ? KT.fitAt(size[0], size[1], { x: e.clientX, y: e.clientY }) : bare(size, e);
      el.style.left = left + "px";
      el.style.top = top + "px";
    }
    // A page without the tooltip layer (the widget's bare test page): the clamp the card had before the layer's rule.
    function bare([w, h], e) {
      const vw = typeof innerWidth === "number" ? innerWidth : 1200;
      const vh = typeof innerHeight === "number" ? innerHeight : 800;
      const top = e.clientY + 16 + h > vh - 8 ? Math.max(8, e.clientY - 10 - h) : e.clientY + 16;
      return [Math.max(8, Math.min(e.clientX + 14, vw - 8 - w)), top];
    }
    function hide() { if (latch) latch.set(null); if (el) el.style.display = "none"; }
    // A redraw replaces the bands a card was keyed to: close at once, and its "?" goes with it.
    function drop() { if (latch) latch.now(); if (el) el.style.display = "none"; }
    function dispose() { latch?.now(); if (!given) el?.remove(); }
    return { show, move, hide, drop, dispose, has: () => !!el };
  }

  return { injectCss, cssEsc, holdVar, flushVars, hasDom, cardOn, labelFocus, pinTip, paintSteps, esc, PINNED, OWN_TIP,
           closePinTip, focusIsOurs, followTips, copyText, tipPlan, closePinTips, ownsEscape, CSS, hoverTip };
})();
