"use strict";
// window.HeatPalette: the colours and thresholds of SASS heat (docs/SASS_HEAT.md), for both layers: expression heat
// (.mn-heatN tints) and line heat (.mn-hg* glyph-margin cells). Both read one setting, src.heatPalette; the header
// button and the settings row write it through KSettings.set. Presets are theme-aware ramps (the hottest bucket is always
// the strongest mark); a custom palette is exactly the colours picked. The CSS is generated into <style> elements so CSS
// files stay free of colour literals (tests/test_settings_ui.py) and an edit recolours without repainting decorations.
// The top half is pure (tests/js_heatpalette_logic.mjs).
(function () {
  const ID = "src.heatPalette";
  const MIN_B = 2, MAX_B = 8;

  // dark serves every dark-tone theme (high contrast included). N buckets sample the ramp at i/(N-1) in OKLab, so a 4-bucket
  // traffic light gets its four stops exactly.
  const rev = (a) => a.slice().reverse();
  const VIRIDIS = ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c",
                   "#28ae80", "#5ec962", "#addc30", "#fde725"];
  const BLUES = ["#08306b", "#08519c", "#2171b5", "#4292c6", "#6baed6",
                 "#9ecae1", "#c6dbef", "#deebf7"];
  const GRAYS = ["#3d3d3d", "#5e5e5e", "#808080", "#a3a3a3", "#c6c6c6", "#e8e8e8"];
  const PRESETS = {
    // The traffic light the page always had (the dark stops are the old .mn-heatN colours).
    traffic: { label: "Traffic light",
      dark: ["#3fb950", "#d29a22", "#f0883e", "#f85149"],
      light: ["#1a7f37", "#bf8700", "#bc4c00", "#cf222e"] },
    viridis: { label: "Viridis", dark: VIRIDIS, light: rev(VIRIDIS) },
    // inferno on dark; the yellow-orange-red ramp made for white on light
    warm: { label: "Warm",
      dark: ["#1f0c48", "#550f6d", "#88226a", "#ba3655", "#e35933", "#f98c0a", "#f9c932", "#fcffa4"],
      light: ["#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c", "#bd0026", "#800026"] },
    blues: { label: "Blues", dark: BLUES, light: rev(BLUES) },
    gray: { label: "Grayscale", dark: GRAYS, light: rev(GRAYS) },
  };
  const ORDER = ["traffic", "viridis", "warm", "blues", "gray"];

  // settings.js carries the same literal (it loads first); the browser test pins the two equal.
  const DEFAULT = {
    preset: "traffic", scale: "absolute",
    buckets: [{ min: 1, pct: 0, color: "#3fb950" }, { min: 2, pct: 12.5, color: "#d29a22" },
              { min: 4, pct: 25, color: "#f0883e" }, { min: 8, pct: 50, color: "#f85149" }],
    opacity: 33, gutterOpacity: 70, inline: true, gutter: true,
  };

  // ----------------------------------------------------------- colour math
  const HEX = /^#[0-9a-f]{6}$/i;
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  function rgbOf(hex) {
    const h = HEX.test(hex) ? hex : "#808080";
    return [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  }
  const hexOf = (rgb) => "#" + rgb.map(v => clamp(Math.round(v), 0, 255).toString(16).padStart(2, "0")).join("");
  const toLin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
  const fromLin = (c) => 255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);
  function oklab(rgb) {
    const [r, g, b] = rgb.map(toLin);
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return [0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s];
  }
  function fromOklab([L, A, B]) {
    const l = Math.pow(L + 0.3963377774 * A + 0.2158037573 * B, 3);
    const m = Math.pow(L - 0.1055613458 * A - 0.0638541728 * B, 3);
    const s = Math.pow(L - 0.0894841775 * A - 1.2914855480 * B, 3);
    return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s].map(fromLin);
  }
  // a colour at t in [0, 1] along evenly spaced stops
  function rampAt(stops, t) {
    if (stops.length === 1) return stops[0].toLowerCase();
    const x = clamp(t, 0, 1) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(x)), f = x - i;
    if (f < 1e-9) return stops[i].toLowerCase();
    if (f > 1 - 1e-9) return stops[i + 1].toLowerCase();
    const a = oklab(rgbOf(stops[i])), b = oklab(rgbOf(stops[i + 1]));
    return hexOf(fromOklab(a.map((v, k) => v + (b[k] - v) * f)));
  }
  const sample = (stops, n) => Array.from({ length: n }, (_, i) => rampAt(stops, n === 1 ? 1 : i / (n - 1)));
  const variant = (theme) => theme === "light" ? "light" : "dark";

  // WCAG relative luminance, and the ink (text colour) that reads best on a fill
  function luminance(rgb) {
    const [r, g, b] = rgb.map(toLin);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  const INK_LIGHT = [250, 251, 252], INK_DARK = [16, 18, 22];
  function inkFor(rgb) {
    const L = luminance(rgb);
    const onLight = (L + 0.05) / (luminance(INK_DARK) + 0.05);
    const onDark = (luminance(INK_LIGHT) + 0.05) / (L + 0.05);
    return onDark >= onLight ? INK_LIGHT : INK_DARK;
  }
  const blend = (fg, bg, a) => fg.map((v, i) => v * a + bg[i] * (1 - a));
  const contrast = (x, y) => {
    const [hi, lo] = [luminance(x), luminance(y)].sort((a, b) => b - a);
    return (hi + 0.05) / (lo + 0.05);
  };

  // The bucket descriptions read the live palette, custom colours included.
  function colorName(hex) {
    const [r, g, b] = rgbOf(hex).map(v => v / 255);
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
    const l = (mx + mn) / 2;
    const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
    if (s < 0.15 || d < 0.06) {
      if (l < 0.13) return "black";
      if (l > 0.92) return "white";
      return l < 0.38 ? "dark gray" : l > 0.7 ? "light gray" : "gray";
    }
    let h = d === 0 ? 0 : mx === r ? 60 * (((g - b) / d) % 6) : mx === g ? 60 * ((b - r) / d + 2) : 60 * ((r - g) / d + 4);
    if (h < 0) h += 360;
    const base = h < 15 ? "red" : h < 40 ? "orange" : h < 68 ? "yellow" : h < 90 ? "lime"
      : h < 165 ? "green" : h < 195 ? "teal" : h < 255 ? "blue" : h < 300 ? "purple"
      : h < 335 ? "magenta" : "red";
    if (l < 0.3) return "dark " + base;
    if (l > 0.8) return "pale " + base;
    return base;
  }

  // ------------------------------------------------------------- the value
  const num = (v, d) => { const n = Number(v); return Number.isFinite(n) ? n : d; };
  const r1 = (x) => Math.round(x * 10) / 10;
  // Keys in one order (KSettings compares JSON). Thresholds strictly rise in row order: an edit pushes the rows below
  // up rather than re-sorting colours under the pointer.
  function normalize(v) {
    const o = (v && typeof v === "object" && !Array.isArray(v)) ? v : {};
    const preset = (o.preset === "custom" || PRESETS[o.preset]) ? o.preset : DEFAULT.preset;
    const scale = o.scale === "relative" ? "relative" : "absolute";
    let bs = Array.isArray(o.buckets) ? o.buckets.filter(b => b && typeof b === "object") : [];
    if (bs.length < MIN_B) bs = DEFAULT.buckets;
    bs = bs.slice(0, MAX_B);
    let prevMin = 0, prevPct = 0;
    const n = bs.length;
    const buckets = bs.map((b, i) => {
      let min = Math.round(num(b.min, i === 0 ? 1 : prevMin + 1));
      min = clamp(min, prevMin + 1, 1e9);
      // At least 0.1 % a row, the last at 100: an equal pair would leave a colour no count can land in.
      const top = r1(100 - (n - 1 - i) * 0.1);
      let pct = r1(clamp(num(b.pct, prevPct), 0, 100));
      pct = i === 0 ? Math.min(pct, top) : clamp(pct, r1(prevPct + 0.1), top);
      prevMin = min; prevPct = pct;
      const color = HEX.test(b.color) ? String(b.color).toLowerCase() : "#808080";
      return { min, pct, color };
    });
    // A preset stores its canonical dark samples, so equal presets compare equal; the theme picks the real ones.
    if (preset !== "custom") {
      const cs = sample(PRESETS[preset].dark, buckets.length);
      buckets.forEach((b, i) => { b.color = cs[i]; });
    }
    let inline = o.inline !== false, gutter = o.gutter !== false;
    if (!inline && !gutter) inline = gutter = true;    // heat on must show something
    return {
      preset, scale, buckets,
      opacity: Math.round(clamp(num(o.opacity, DEFAULT.opacity), 5, 90)),
      gutterOpacity: Math.round(clamp(num(o.gutterOpacity, DEFAULT.gutterOpacity), 10, 100)),
      inline, gutter,
    };
  }
  // the colours the page paints, for the theme on screen
  function colorsFor(pal, theme) {
    const p = normalize(pal);
    if (p.preset === "custom") return p.buckets.map(b => b.color);
    return sample(PRESETS[p.preset][variant(theme)], p.buckets.length);
  }
  // What decides which bucket a count lands in: app.js repaints decorations only when this changes.
  function structureKey(pal) {
    const p = normalize(pal);
    return JSON.stringify([p.scale, p.buckets.map(b => p.scale === "relative" ? b.pct : b.min),
                           p.inline, p.gutter]);
  }

  // -1 for zero or below the first threshold. max is used by the relative scale only.
  function bucketOf(n, pal, max) {
    if (!(n > 0)) return -1;
    const B = pal.buckets;
    let k = -1;
    if (pal.scale === "relative") {
      const r = 100 * n / (max > 0 ? Math.max(max, n) : n);
      for (let i = 0; i < B.length; i++) if (r >= B[i].pct - 1e-9) k = i;
    } else {
      for (let i = 0; i < B.length; i++) if (n >= B[i].min) k = i;
    }
    return k;
  }
  // Colder buckets draw lighter, so hot always outweighs cold; sqrt-shaped so 4 buckets at 33 % match the old tints.
  const fade = (i, n) => n <= 1 ? 1 : 0.67 + 0.33 * Math.sqrt(i / (n - 1));
  // the text of each bucket's range: "1", "2–3", "8+", or "12.5–25%"
  function ranges(pal) {
    const B = pal.buckets, rel = pal.scale === "relative";
    return B.map((b, i) => {
      const last = i === B.length - 1;
      if (rel) {
        if (last) return "≥" + b.pct + "%";
        return (i === 0 && b.pct === 0 ? "<" + B[1].pct : b.pct + "–" + B[i + 1].pct) + "%";
      }
      if (last) return b.min + "+";
      const hi = B[i + 1].min - 1;
      return hi === b.min ? String(b.min) : b.min + "–" + hi;
    });
  }
  // "green 1 · yellow 2–3 · orange 4–7 · red 8+" for the theme on screen
  function describe(pal, theme) {
    const p = normalize(pal);
    const cols = colorsFor(p, theme), rs = ranges(p);
    const words = cols.map((c, i) => colorName(c) + " " + rs[i]).join(" · ");
    return p.scale === "relative" ? words + " of the hottest" : words;
  }
  // the gutter's face for a count: "7", "49", "312", "2k"
  function shortCount(n) {
    n = Math.max(0, Math.round(n));
    if (n < 1000) return String(n);
    return Math.round(n / 1000) + "k";
  }

  // Each bucket's look on screen: the inline tint's alpha (ai) and the gutter cell's fill alpha (ag) and ink. Dark
  // draws translucent fills that glow on the dark page. On light those fills were pastels of one lightness that read
  // alike, so light spreads the tint's strength over the levels (a cold part is a faint wash, the hottest the
  // strongest fill), and only the hottest gutter cell is solid: a colder cell is a pale fill with its own colour,
  // darkened toward the ink, as its digits. (An underline that carried the level read as an underscore in C.)
  function looks(p, cols, theme, bg) {
    const n = cols.length;
    return cols.map((c, i) => {
      const rgb = rgbOf(c), f = fade(i, n), hot = i === n - 1;
      if (theme !== "light") {
        const ai = clamp(p.opacity / 100 * f, 0, 1), ag = clamp(p.gutterOpacity / 100 * f, 0, 1);
        return { rgb, ai, ag, ink: inkFor(blend(rgb, bg, ag)) };
      }
      // Light: each level is a clean wash of its own hue, a cold level about half a hot one's strength, and no wash
      // darker than luminance WASH_FLOOR, so every syntax ink (luminance <= 0.13, settings.js RULES.light) keeps
      // 4.5:1 on it. Yellow and orange may run richer than red before they reach the floor.
      // (The floor holds down to a custom page of luminance 0.84, where the washes grow faint. A darker custom page
      // lowers the floor with the page, so a little wash remains; there the inks' contrast is the page's own choice,
      // and a wash costs them up to about 7 % of it.)
      const WASH_FLOOR = Math.min(0.78, luminance(bg) * 0.93);
      let ai = clamp(p.opacity / 100 * (0.45 + 0.55 * (n <= 1 ? 1 : i / (n - 1))), 0, 1);
      while (ai > 0 && luminance(blend(rgb, bg, ai)) < WASH_FLOOR) ai = Math.max(0, ai - 0.005);
      let ag = hot ? clamp(p.gutterOpacity / 100 + 0.3, 0, 1) : clamp(p.gutterOpacity / 100 * f * 0.45, 0, 1);
      if (hot) {
        // the hottest cell takes the more readable ink, but a mid-strength fill (luminance about 0.17 to 0.20) reads
        // under 4.5:1 with either, so a low gutter opacity firms the cell up, step by step, until one of them reads
        // 4.6:1. A custom colour that no step brings there keeps the step that read best, never a worse one.
        const on = (a) => contrast(inkFor(blend(rgb, bg, a)), blend(rgb, bg, a));
        for (let a = ag, best = on(ag); best < 4.6 && a < 1;) {
          a = Math.min(1, a + 0.02);
          if (on(a) > best) { best = on(a); ag = a; }
        }
        return { rgb, ai, ag, ink: inkFor(blend(rgb, bg, ag)) };
      }
      // a colder cell's digits: its own colour darkened toward the ink, as far as it takes to read 4.6:1 on the cell
      // (a pale preset, such as grayscale or warm's coldest yellow, needs nearly the whole ink). A cell too dark for
      // the dark ink to reach that (a custom dark page) takes the more readable of the two inks outright.
      const cell = blend(rgb, bg, ag);
      if (contrast(INK_DARK, cell) < 4.6) return { rgb, ai, ag, ink: inkFor(cell) };
      let share = 0.6, ink = blend(rgb, INK_DARK, share);
      while (share > 0 && contrast(ink, cell) < 4.6) { share = Math.max(0, share - 0.05); ink = blend(rgb, INK_DARK, share); }
      return { rgb, ai, ag, ink: ink.map(Math.round) };
    });
  }

  // The selectors carry .monaco-editor so a heated part beats the at-rest tint while the hover roles (!important) win.
  function cssFor(pal, theme, bgHex) {
    const p = normalize(pal);
    const bg = rgbOf(HEX.test(bgHex) ? bgHex : (theme === "light" ? "#ffffff" : "#0e1116"));
    const out = [];
    looks(p, colorsFor(p, theme), theme, bg).forEach(({ rgb, ai, ag, ink }, i) => {
      out.push(`.monaco-editor .mn-heat${i + 1}{background-color:rgba(${rgb.join(",")},${ai.toFixed(3)})}`);
      out.push(`.monaco-editor .cgmr.mn-hg${i + 1}{background-color:rgba(${rgb.join(",")},${ag.toFixed(3)});color:rgb(${ink.join(",")})}`);
    });
    return out.join("\n");
  }

  const PURE = { ID, PRESETS, ORDER, DEFAULT, MIN_B, MAX_B, normalize, colorsFor, structureKey,
                 bucketOf, fade, ranges, describe, shortCount, colorName, inkFor, luminance,
                 rampAt, sample, cssFor, rgbOf, hexOf };
  if (typeof document === "undefined") {
    if (typeof module === "object" && module.exports) module.exports = PURE;
    return;
  }

  // ================================================================ DOM half
  const KS = window.KSettings;
  const $ = (id) => document.getElementById(id);
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // the tone of the theme on screen, "dark" or "light": a preset has a dark and a light ramp, and every theme of a tone
  // draws that tone's (its washes are still judged against its own background, bgHex)
  const theme = () => (KS && KS.effectiveTone) ? KS.effectiveTone() : "dark";
  // The tints are judged against the editor background (custom colours included).
  function bgHex() {
    const v = KS && KS.tokenValue ? KS.tokenValue("bg") : "";
    if (HEX.test(v)) return v.toLowerCase();
    if (/^#[0-9a-f]{3}$/i.test(v)) return "#" + v.slice(1).split("").map(c => c + c).join("");
    return theme() === "light" ? "#ffffff" : "#0e1116";
  }
  const get = () => normalize(KS ? KS.get(ID) : DEFAULT);

  // ------------------------------------------------------ generated styles
  let sheet = null, labelSheet = null;
  function styleEl(id) {
    let s = $(id);
    if (!s) { s = document.createElement("style"); s.id = id; document.head.appendChild(s); }
    return s;
  }
  function applyCss() {
    if (!sheet) sheet = styleEl("ksHeatPalette");
    const text = cssFor(get(), theme(), bgHex());
    if (sheet.textContent !== text) sheet.textContent = text;
  }
  // A Monaco decoration carries classes, not text: one ::before rule per count face, added once.
  const labels = new Set();
  let labelBuf = [];
  function gutterLabel(n) {
    const t = shortCount(n);
    if (!labels.has(t)) { labels.add(t); labelBuf.push(`.monaco-editor .cgmr.mn-hn-${t}::before{content:"${t}"}`); }
    return "mn-hn-" + t + (t.length >= 3 ? " mn-hw3" : "");
  }
  function flushLabels() {
    if (!labelBuf.length) return;
    if (!labelSheet) labelSheet = styleEl("ksHeatLabels");
    labelSheet.appendChild(document.createTextNode(labelBuf.join("\n") + "\n"));
    labelBuf = [];
  }

  // ------------------------------------------------ what the painters call
  // the inline class for a sub-expression that produced n rows
  function inlineClass(n, max, pal) {
    const k = bucketOf(n, pal || get(), max);
    return k < 0 ? null : "mn-heat" + (k + 1);
  }
  // the gutter cell's classes for a line total (fill + face)
  function gutterClass(n, max, pal) {
    const k = bucketOf(n, pal || get(), max);
    return "mn-hg mn-hg" + (k + 1) + " " + gutterLabel(n);
  }
  // a lane cell's words, for the status bar's count (the cell itself shows no popup)
  function gutterTitle(n, direct, via, levels, capped) {
    let s = `**${n}** SASS instruction${n === 1 ? "" : "s"}`;
    if (levels) s += ` · ${direct} direct · ${via} via inlining`;
    if (capped) s += " · the levels index is capped: later rows count on their own line only";
    return s + " · click to light them up in the SASS pane";
  }
  // The relative scale's 100 % and the editor's note (app.js, every paint).
  let stats = { line: 0, part: 0 };
  function setStats(s) {
    const next = { line: (s && s.line) || 0, part: (s && s.part) || 0 };
    if (next.line === stats.line && next.part === stats.part) return;
    stats = next;
    editors.forEach(ed => { if (current().scale === "relative") sync(ed); else paintNote(ed); });
  }

  // One editor, mounted by the header popover and the settings dialog. Writes go through commit() (rAF-batched);
  // every mounted editor re-syncs in place, so a live picker or slider is never replaced under the pointer.
  const editors = new Set();
  let pending = null, raf = 0;
  const current = () => pending || get();
  function flush() {
    raf = 0;
    if (!pending) return;
    const p = pending;
    pending = null;
    KS.set(ID, p, "heatpalette");
  }
  function commit(p, now) {
    pending = normalize(p);
    if (now) { if (raf) { cancelAnimationFrame(raf); raf = 0; } flush(); return; }
    if (!raf) raf = requestAnimationFrame(flush);
  }
  const clone = (p) => JSON.parse(JSON.stringify(p));
  // An edited colour turns the palette custom, keeping every other colour as the theme shows it.
  function materialize(p) {
    if (p.preset === "custom") return p;
    const cs = colorsFor(p, theme());
    p.buckets.forEach((b, i) => { b.color = cs[i]; });
    p.preset = "custom";
    return p;
  }
  function presetOptions(sel) {
    sel.innerHTML = ORDER.map(k => `<option value="${k}">${esc(PRESETS[k].label)}</option>`).join("")
      + `<option value="custom">Custom</option>`;
  }

  function mountEditor(host, opts) {
    const o = opts || {};
    host.classList.add("hp-ed");
    if (o.compact) host.classList.add("hp-compact");
    // an aligned form: a caption column, then the control
    host.innerHTML =
      `<div class="hp-form">
         <span class="hp-cap">Colors</span>
         <span class="hp-fc"><select class="hp-preset" aria-label="heat color preset"></select></span>
         <span class="hp-cap">Scale</span>
         <span class="hp-fc"><span class="hp-seg" role="radiogroup" aria-label="thresholds count">
           <button type="button" role="radio" data-scale="absolute">instructions</button><button type="button" role="radio" data-scale="relative">% of hottest</button>
         </span></span>
       </div>
       <div class="hp-rows" role="list" aria-label="heat buckets"></div>
       <div class="hp-under"><button type="button" class="hp-add">+ color</button><span class="hp-note" role="note"></span></div>
       <div class="hp-form hp-form-end">
         <span class="hp-cap">Code tint</span>
         <span class="hp-fc hp-sl"><input type="range" class="hp-op" min="5" max="90" step="1" aria-label="code tint strength"><span class="hp-val hp-opv"></span></span>
         <span class="hp-cap">Line cells</span>
         <span class="hp-fc hp-sl"><input type="range" class="hp-gop" min="10" max="100" step="1" aria-label="line cell strength"><span class="hp-val hp-gopv"></span></span>
         <span class="hp-cap">Show</span>
         <span class="hp-fc hp-layers">
           <label class="hp-chk"><input type="checkbox" data-layer="inline"> sub-expressions</label>
           <label class="hp-chk"><input type="checkbox" data-layer="gutter"> line totals</label>
         </span>
       </div>
       <div class="hp-foot"><button type="button" class="hp-reset">Reset to default</button></div>`;
    const ed = { host, rows: host.querySelector(".hp-rows"), shape: null, row: o.row || null };
    presetOptions(host.querySelector(".hp-preset"));

    host.querySelector(".hp-preset").addEventListener("change", (e) => {
      const p = clone(current());
      if (e.target.value === "custom") materialize(p); else p.preset = e.target.value;
      commit(p, true);
    });
    host.querySelectorAll(".hp-seg [data-scale]").forEach(b => b.addEventListener("click", () => {
      const p = clone(current());
      p.scale = b.dataset.scale;
      commit(p, true);
      // the radio that now holds the state keeps the focus (arrow-key model)
      const on = host.querySelector(`.hp-seg [data-scale="${p.scale}"]`);
      if (on) on.focus();
    }));
    host.querySelector(".hp-seg").addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      const p = clone(current());
      p.scale = p.scale === "relative" ? "absolute" : "relative";
      commit(p, true);
      const on = host.querySelector(`.hp-seg [data-scale="${p.scale}"]`);
      if (on) on.focus();
    });
    host.querySelector(".hp-add").addEventListener("click", () => {
      const p = clone(current());
      if (p.buckets.length >= MAX_B) return;
      const last = p.buckets[p.buckets.length - 1];
      p.buckets.push({ min: last.min * 2, pct: r1(last.pct + (100 - last.pct) / 2), color: last.color });
      commit(p, true);
      const inputs = host.querySelectorAll(".hp-row .hp-th");
      if (inputs.length) inputs[inputs.length - 1].focus();
    });
    host.querySelector(".hp-op").addEventListener("input", (e) => {
      const p = clone(current()); p.opacity = +e.target.value; commit(p);
    });
    host.querySelector(".hp-gop").addEventListener("input", (e) => {
      const p = clone(current()); p.gutterOpacity = +e.target.value; commit(p);
    });
    host.querySelectorAll(".hp-layers input[data-layer]").forEach(cb => cb.addEventListener("change", () => {
      const p = clone(current()); p[cb.dataset.layer] = cb.checked; commit(p, true);
    }));
    host.querySelector(".hp-reset").addEventListener("click", () => {
      pending = null;
      KS.reset(ID);
    });
    // the settings dialog's header row: its reset column and changed dot
    if (ed.row) {
      const slot = ed.row.children[2];
      if (slot && !slot.querySelector("button")) {
        const b = document.createElement("button");
        b.type = "button"; b.className = "kss-reset"; b.textContent = "↺";
        b.title = "Back to the default palette";
        b.dataset.tip = "help";
        b.setAttribute("aria-label", "Reset SASS heat colors");
        b.onclick = () => { pending = null; KS.reset(ID); };
        slot.appendChild(b);
      }
    }
    // A re-rendered dialog dropped its old row: forget that editor now.
    editors.forEach(e => { if (e.host === host || !e.host.isConnected) editors.delete(e); });
    editors.add(ed);
    sync(ed);
    return ed;
  }

  // one bucket row: the lane cell (colour input on top of it), a code
  // sample under the inline tint, the threshold, its range, remove
  function rowHtml(i, n, rel) {
    return `<div class="hp-row" role="listitem" data-i="${i}">
      <span class="hp-swatch"><span class="hp-cell mn-hg"></span><input type="color" class="hp-color" aria-label="color of bucket ${i + 1}"></span>
      <span class="hp-sample" aria-hidden="true"><span class="hp-code">a*b</span></span>
      <label class="hp-from"><span class="hp-cap">from</span><input type="number" class="hp-th" min="${rel ? 0 : 1}" max="${rel ? 100 : ""}" step="${rel ? 0.5 : 1}" aria-label="bucket ${i + 1} starts at"><span class="hp-unit">${rel ? "%" : ""}</span></label>
      <span class="hp-range"></span>
      <button type="button" class="hp-del" aria-label="remove bucket ${i + 1}" title="Remove this color" data-tip="help"${n <= MIN_B ? " disabled" : ""}>×</button>
    </div>`;
  }
  function wireRow(ed, row) {
    const i = +row.dataset.i;
    row.querySelector(".hp-color").addEventListener("input", (e) => {
      const p = materialize(clone(current()));
      p.buckets[i].color = e.target.value;
      commit(p);
    });
    row.querySelector(".hp-color").addEventListener("change", () => flush());
    row.querySelector(".hp-th").addEventListener("change", (e) => {
      const p = clone(current());
      const v = Number(e.target.value);
      if (!Number.isFinite(v)) { sync(ed); return; }
      // a threshold never passes the row above it; rows below get pushed
      if (p.scale === "relative") p.buckets[i].pct = i === 0 ? v : Math.max(v, r1(p.buckets[i - 1].pct + 0.1));
      else p.buckets[i].min = i === 0 ? Math.max(1, v) : Math.max(v, p.buckets[i - 1].min + 1);
      commit(p, true);
      sync(ed);
    });
    row.querySelector(".hp-del").addEventListener("click", () => {
      const p = clone(current());
      if (p.buckets.length <= MIN_B) return;
      p.buckets.splice(i, 1);
      commit(p, true);
      const add = ed.host.querySelector(".hp-add");
      if (add) add.focus();
    });
  }
  // repaint an editor from the value; rows rebuild only on a shape change
  function sync(ed) {
    if (!ed.host.isConnected && ed.shape) { editors.delete(ed); return; }
    const p = current(), n = p.buckets.length, rel = p.scale === "relative";
    const cols = colorsFor(p, theme());
    const shape = n + ":" + p.scale;
    if (ed.shape !== shape) {
      ed.rows.innerHTML = p.buckets.map((_, i) => rowHtml(i, n, rel)).join("");
      ed.rows.querySelectorAll(".hp-row").forEach(r => wireRow(ed, r));
      ed.shape = shape;
    }
    const setVal = (el, v) => { if (el && document.activeElement !== el && String(el.value) !== String(v)) el.value = String(v); };
    setVal(ed.host.querySelector(".hp-preset"), p.preset);
    ed.host.querySelectorAll(".hp-seg [data-scale]").forEach(b => {
      const on = b.dataset.scale === p.scale;
      b.setAttribute("aria-checked", String(on));
      b.tabIndex = on ? 0 : -1;
    });
    const bg = rgbOf(bgHex()), rs = ranges(p), look = looks(p, cols, theme(), bg);
    ed.rows.querySelectorAll(".hp-row").forEach((row, i) => {
      const b = p.buckets[i], { rgb, ai, ag, ink } = look[i];
      const cell = row.querySelector(".hp-cell");
      cell.style.backgroundColor = `rgba(${rgb.join(",")},${ag.toFixed(3)})`;
      cell.style.color = `rgb(${ink.join(",")})`;
      // relative: the line count this percent means in the selected function
      cell.textContent = !rel ? shortCount(b.min)
        : stats.line ? shortCount(Math.max(1, Math.ceil(b.pct / 100 * stats.line))) : "";
      row.querySelector(".hp-code").style.backgroundColor = `rgba(${rgb.join(",")},${ai.toFixed(3)})`;
      const ci = row.querySelector(".hp-color");
      if (document.activeElement !== ci && ci.value.toLowerCase() !== cols[i]) ci.value = cols[i];
      ci.title = colorName(cols[i]) + " " + cols[i];
      setVal(row.querySelector(".hp-th"), rel ? b.pct : b.min);
      const th = row.querySelector(".hp-th");
      if (th) {
        // The row above stays the step base; an equal value is pushed 0.1 % up by normalize.
        th.min = rel ? (i === 0 ? 0 : p.buckets[i - 1].pct) : (i === 0 ? 1 : p.buckets[i - 1].min + 1);
        th.max = rel ? 100 : "";
      }
      row.querySelector(".hp-range").textContent = rs[i];
      const del = row.querySelector(".hp-del");
      if (del) del.disabled = n <= MIN_B;
    });
    const add = ed.host.querySelector(".hp-add");
    if (add) {
      add.disabled = n >= MAX_B; add.title = n >= MAX_B ? "8 colors at most" : "Add a hotter color";
      if (n >= MAX_B) delete add.dataset.tip; else add.dataset.tip = "help";
    }
    const op = ed.host.querySelector(".hp-op"), gop = ed.host.querySelector(".hp-gop");
    setVal(op, p.opacity); setVal(gop, p.gutterOpacity);
    ed.host.querySelector(".hp-opv").textContent = p.opacity + "%";
    ed.host.querySelector(".hp-gopv").textContent = p.gutterOpacity + "%";
    op.disabled = !p.inline; gop.disabled = !p.gutter;
    ed.host.querySelectorAll(".hp-layers input[data-layer]").forEach(cb => {
      cb.checked = !!p[cb.dataset.layer];
      // The last layer on stays on: heat must show something.
      cb.disabled = cb.checked && !(p.inline && p.gutter);
    });
    const isDef = JSON.stringify(p) === JSON.stringify(normalize(DEFAULT));
    ed.host.querySelector(".hp-reset").disabled = isDef;
    if (ed.row) ed.row.classList.toggle("kss-changed", !isDef);
    paintNote(ed);
  }
  function paintNote(ed) {
    const note = ed.host.querySelector(".hp-note");
    if (!note) return;
    const p = current();
    if (!stats.line && !stats.part) { note.textContent = ""; return; }
    note.textContent = (p.scale === "relative" ? "100% = " : "hottest: ") +
      `line ${stats.line} · sub-expression ${stats.part}`;
    note.title = "This function's hottest line total and sub-expression; each layer " +
      "scales to its own";
    note.dataset.tip = "help";
  }

  // Beside the SASS heat toggle; its face is the palette. Fixed popover, so the header's clipping never cuts it.
  let btn = null, pop = null, popEd = null;
  function paintFace() {
    if (!btn) return;
    const p = get(), cols = colorsFor(p, theme());
    const strip = btn.querySelector(".hp-strip");
    if (strip) strip.innerHTML = cols.map(c => `<i style="background:${c}"></i>`).join("");
    const words = describe(p, theme());
    // The live thresholds: info, not help.
    btn.title = "Heat colors and thresholds: " + words;
    btn.removeAttribute("data-tip");
    const wrap = $("edHeatWrap");
    if (wrap) {
      // the thresholds are on the palette button beside it
      wrap.title = "Color code by SASS instruction count";
      wrap.dataset.tip = "help";
    }
  }
  function ensurePop() {
    if (pop) return pop;
    pop = document.createElement("div");
    pop.className = "hp-pop"; pop.id = "hpPop";
    pop.setAttribute("role", "dialog");
    pop.setAttribute("aria-label", "SASS heat colors and thresholds");
    pop.hidden = true;
    pop.tabIndex = -1;
    pop.innerHTML = `<div class="hp-head"><span class="hp-title">SASS heat</span>` +
      `<button type="button" class="hp-link" title="The same editor in Settings → Source pane" data-tip="help">in Settings</button>` +
      `<button type="button" class="hp-x" aria-label="close">×</button></div><div class="hp-body"></div>`;
    document.body.appendChild(pop);
    popEd = mountEditor(pop.querySelector(".hp-body"), { compact: true });
    pop.querySelector(".hp-x").onclick = () => closePop(true);
    pop.querySelector(".hp-link").onclick = () => {
      closePop(false);
      if (window.KSettingsDialog) KSettingsDialog.open("source");
      // bring the row into view once the dialog rendered it
      requestAnimationFrame(() => {
        const r = document.querySelector('#ksSettings .kss-row[data-id="' + ID + '"]');
        if (r) r.scrollIntoView({ block: "start" });
      });
    };
    pop.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closePop(true); }
    });
    return pop;
  }
  // Keyboard: focus the first control; mouse: the popover itself (no focus ring where nobody is typing).
  function openPop(viaKeyboard) {
    ensurePop();
    sync(popEd);
    pop.hidden = false;
    if (btn) btn.setAttribute("aria-expanded", "true");
    if (window.Panes && Panes.placePop) Panes.placePop(btn, pop, { gap: 6 });
    const first = viaKeyboard ? pop.querySelector(".hp-preset") : pop;
    if (first) first.focus({ preventScroll: true });
  }
  function closePop(refocus) {
    if (!pop || pop.hidden) return;
    flush();
    pop.hidden = true;
    if (btn) {
      btn.setAttribute("aria-expanded", "false");
      if (refocus) btn.focus();
    }
  }
  const isOpen = () => !!(pop && !pop.hidden);
  function mountButton() {
    const host = $("srcHeatCtl");
    if (!host || $("edHeatPal")) { btn = $("edHeatPal"); return; }
    btn = document.createElement("button");
    btn.type = "button"; btn.id = "edHeatPal"; btn.className = "hp-btn tb-bare";
    btn.setAttribute("aria-haspopup", "dialog");
    btn.setAttribute("aria-expanded", "false");
    btn.setAttribute("aria-label", "heat colors and thresholds");
    btn.innerHTML = '<span class="hp-strip" aria-hidden="true"></span>';
    host.appendChild(btn);
  }
  function wire() {
    mountButton();
    // A keyboard press on a button is a click with detail 0.
    if (btn) btn.addEventListener("click", (e) => { e.stopPropagation(); if (isOpen()) closePop(false); else openPop(e.detail === 0); });
    // outside click closes; so does a click on the header button again
    document.addEventListener("pointerdown", (e) => {
      if (!isOpen()) return;
      if (pop.contains(e.target) || (btn && btn.contains(e.target))) return;
      closePop(false);
    }, true);
    // Esc anywhere closes an open popover first (before a pin release)
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || !isOpen()) return;
      e.preventDefault(); e.stopImmediatePropagation();
      closePop(pop.contains(document.activeElement));
    }, true);
    window.addEventListener("resize", () => { if (isOpen() && window.Panes && Panes.placePop) Panes.placePop(btn, pop, { gap: 6 }); });
    paintFace();
  }

  // ---------------------------------------------------------------- effects
  function onChange() {
    applyCss();
    paintFace();
    editors.forEach(ed => sync(ed));
  }
  if (KS) {
    KS.on(ID, onChange);
    ["ui.theme", "ui.colors"].forEach(id => KS.on(id, onChange));
  }
  // system follows the OS: watch the theme attribute itself.
  if (window.MutationObserver)
    new MutationObserver(onChange).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  window.HeatPalette = Object.assign({}, PURE, {
    get, inlineClass, gutterClass, gutterTitle, flushLabels, setStats,
    stats: () => Object.assign({}, stats),
    describeNow: () => describe(get(), theme()),
    mountEditor, open: (kb) => openPop(kb !== false), close: closePop, isOpen,
    // tests: the CSS text on the page, the live editors
    _css: () => (sheet ? sheet.textContent : ""),
    _editors: () => editors.size,
  });
  applyCss();
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wire);
  else wire();
})();
