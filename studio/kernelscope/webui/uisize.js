"use strict";
// window.KSize: the doors to the page's sizes (docs/SETTINGS.md "Sizes and presets"). It owns no value: the scale is
// ui.scale and each pane's text its KSettings.PANE_TEXT setting, applied by settings.js. Doors: Alt = / − / 0 (⌃ on
// macOS) anywhere steps the UI scale by 5 % and leaves the browser its own zoom keys, Ctrl/⌘ + − 0
// (ui.zoomKeys = browser turns ours off); the reader's place is kept across a step; the Size group of each ⋯ drawer; a
// toast with Reset; step(), text() and the ladder for the palette and the source pane's A−/A+. It also carries the scale
// to every px box (the box scale, below), so one scale moves the whole page linearly.
(function () {
  const KS = window.KSettings;
  if (!KS) return;
  const $ = (id) => document.getElementById(id);
  const MAC = /Mac|iPhone|iPad/.test(navigator.platform || "");
  // The scale keys' modifier: Option types characters on macOS (≠ – º), so Control there, and Alt elsewhere.
  const KEY_MOD = MAC ? "⌃" : "Alt";
  /** How a scale key reads on this OS: "Alt+=" or "⌃=". */
  const keyName = (ch) => (MAC ? KEY_MOD : KEY_MOD + "+") + ch;

  // 5 % steps within ui.scale's 50–200 (80, 85, 90 …); PICKS is the palette's short list.
  const LADDER = Array.from({ length: 31 }, (_, i) => 50 + 5 * i);
  const PICKS = [50, 75, 80, 85, 90, 95, 100, 105, 110, 125, 150, 175, 200];
  // The scale Alt 0 (⌃ 0) and ↺ go back to: 100, or what auto picked for this window (settings.js).
  const home = () => { const s = KS.spec("ui.scale"); return (s && Number(s.default)) || 100; };
  // A value off the ladder goes to its nearest step that way.
  function nextScale(cur, dir) {
    cur = Number(cur) || 100;
    if (dir > 0) { for (const v of LADDER) if (v > cur + 0.5) return v; return LADDER[LADDER.length - 1]; }
    for (let i = LADDER.length - 1; i >= 0; i--) if (LADDER[i] < cur - 0.5) return LADDER[i];
    return LADDER[0];
  }
  // At a cap nothing changes and a key step says so.
  function step(dir, why) {
    const cur = KS.get("ui.scale");
    const v = dir === 0 ? home() : nextScale(cur, dir);
    // 0 is a reset: no stored scale is left behind, even one equal to the default
    if (dir === 0) KS.reset("ui.scale"); else KS.set("ui.scale", v, why || "size");
    const cap = dir !== 0 && v === cur ? (dir > 0 ? "at maximum" : "at minimum") : "";
    if (why === "key") toast(cap);
    return KS.get("ui.scale");
  }

  // --------------------------------------------------------- pane text
  const paneText = (pane) => (KS.PANE_TEXT || []).find(t => t.pane === pane || t.id === pane) || null;
  /** The pane's text size in px before the UI scale: its base plus its delta. */
  function textPx(pane) {
    const t = paneText(pane);
    if (!t) return null;
    return KS.get(t.base === "code" ? "ui.codeFontSize" : "ui.fontSize") + (Number(KS.get(t.id)) || 0);
  }
  /** Step a pane's text size by `dir` px (0 = back to the global size). */
  function text(pane, dir) {
    const t = paneText(pane);
    if (!t) return null;
    const cur = Number(KS.get(t.id)) || 0;
    KS.set(t.id, dir === 0 || dir == null ? 0 : cur + dir, "size");
    return textPx(pane);
  }
  const clamp = (id, v) => {
    const s = KS.spec(id) || {};
    return Math.max(s.min != null ? s.min : -Infinity, Math.min(s.max != null ? s.max : Infinity, v));
  };

  // ----------------------------------------------------------- the keys
  /** +1 / −1 / 0 for a scale key, else null. Exported for the tests. */
  function keyAction(e) {
    if (e.isComposing || e.metaKey) return null;
    // Alt alone on Windows and Linux (AltGr is Ctrl+Alt, a typing key), Control alone on macOS. The browser's zoom keys
    // (Ctrl/⌘ + − 0) are never ours (docs/SETTINGS.md "Keys").
    if (MAC ? !e.ctrlKey || e.altKey : !e.altKey || e.ctrlKey) return null;
    if (KS.get("ui.zoomKeys") === "browser") return null;
    // Windows types a character as Alt and numpad digits (Alt+0150 is –): a numpad digit is never ours there
    if (!MAC && /^Numpad\d$/.test(e.code || "")) return null;
    // By character, so every layout's own = − 0 keys work; a 0 that a layout shifts (AZERTY's à) by its key's code.
    // Shift only with = and +, which a layout may need it for (JIS types + as Shift+; and = as Shift+−).
    const k = e.key;
    if (k === "=" || k === "+") return 1;
    if (e.shiftKey) return null;
    if (k === "-" || k === "−") return -1;
    if (k === "0" || e.code === "Digit0") return 0;
    return null;
  }
  // Bubble phase: Monaco stops the keys it binds (Ctrl+K Ctrl+0 folds), which a capture listener would see first.
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented) return;
    const a = keyAction(e);
    if (a == null) return;
    e.preventDefault();
    step(a, "key");
  });

  // One fixed element; the first toast in a browser also says how to give the keys back.
  const SEEN_KEY = "ks:size:keysNoted";
  const seen = () => { try { return localStorage.getItem(SEEN_KEY) === "1"; } catch (e) { return true; } };
  const markSeen = () => { try { localStorage.setItem(SEEN_KEY, "1"); } catch (e) { /* private mode */ } };
  let toastEl = null, toastT = 0, toastCap = "";
  function toast(cap) {
    if (!toastEl) {
      toastEl = document.createElement("div");
      toastEl.className = "ksz-toast"; toastEl.id = "kszToast";
      toastEl.setAttribute("role", "status"); toastEl.setAttribute("aria-live", "polite");
      toastEl.innerHTML = '<span class="ksz-toast-v"></span><span class="ksz-toast-cap"></span>' +
        '<button type="button" class="ksz-toast-reset">Reset</button>' +
        `<span class="ksz-toast-k">${keyName("=")} · ${keyName("−")} · ${keyName("0")}</span>` +
        '<span class="ksz-toast-note" hidden>These keys scale CUDA Explorer; Ctrl/⌘ + − 0 still zoom the browser. ' +
        /* not a wait: an action label, input hint or layout measurement. */ '<button type="button" class="ksz-toast-set">Key settings…</button></span>';
      toastEl.querySelector(".ksz-toast-reset").onclick = () => { step(0); paintToast(); };
      toastEl.querySelector(".ksz-toast-set").onclick = () => {
        toastEl.hidden = true;
        if (window.KSettingsDialog) KSettingsDialog.open(null, { focus: "ui.zoomKeys" });
      };
      toastEl.addEventListener("pointerenter", () => clearTimeout(toastT));
      toastEl.addEventListener("pointerleave", () => hideSoon(900));
      document.body.appendChild(toastEl);
    }
    toastCap = cap || "";
    const note = toastEl.querySelector(".ksz-toast-note");
    const first = !seen();
    note.hidden = !first;
    if (first) markSeen();
    paintToast();
    toastEl.hidden = false;
    hideSoon(first ? 6000 : 1800);
  }
  function paintToast() {
    if (!toastEl) return;
    const v = KS.get("ui.scale");
    toastEl.querySelector(".ksz-toast-v").textContent = "UI scale " + v + "%";
    toastEl.querySelector(".ksz-toast-cap").textContent = toastCap ? " · " + toastCap : "";
    toastEl.querySelector(".ksz-toast-reset").hidden = v === home();
  }
  function hideSoon(ms) {
    clearTimeout(toastT);
    toastT = setTimeout(() => { if (toastEl) toastEl.hidden = true; }, ms);
  }

  // ------------------------------------------------ the drawers' Size group
  // The header's ↺ comes first and is drawn outside the box, on its left (uisize.css), so the box hugs − 100% + with
  // no blank slot after +, and − and + still never move when ↺ comes or goes. A drawer's ↺ stays last.
  function stepperHtml(kind, cap, label, resetFirst) {
    const reset = `<button type="button" class="ksz-btn ksz-reset" data-ksz-do="0" hidden>↺</button>`;
    return `<span class="ksz-step" data-ksz="${kind}" role="group" aria-label="${label}">` +
      (cap ? `<span class="tb-cap">${cap}</span>` : "") + (resetFirst ? reset : "") +
      `<button type="button" class="ksz-btn" data-ksz-do="-1" data-key-repeats></button>` +
      `<output class="ksz-val" aria-live="polite"></output>` +
      `<button type="button" class="ksz-btn" data-ksz-do="1" data-key-repeats></button>` +
      (resetFirst ? "" : reset) + `</span>`;
  }
  function mount(host) {
    if (!host || host.dataset.kszMounted) return;
    const t = paneText(host.dataset.ksSize);
    host.dataset.kszMounted = "1";
    host.classList.add("ksz");
    // The UI scale is the header's door; a pane's drawer holds only its own text size. The header's has no word:
    // − 100% + reads as a size, its group label and titles say "UI scale", and one face at every width and value
    // keeps the corner the same size (a "UI" a step's scaled breakpoint hid emptied it after the first +).
    const header = host.dataset.ksSize === "header";
    host.innerHTML = header ? stepperHtml("ui", "", "UI scale", true)
      : (t ? stepperHtml("text", t.label + " text", t.label + " text size") : "") +
        /* not a wait: an action label, input hint or layout measurement. */ '<button type="button" class="ksz-more" title="Every pane\'s text size, in Settings" data-tip="help">All sizes…</button>';
    host.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b || !host.contains(b)) return;
      if (b.classList.contains("ksz-more")) {
        if (window.KSettingsDialog) KSettingsDialog.open("appearance", { group: "Pane text" });
        return;
      }
      const kind = b.closest(".ksz-step").dataset.ksz, d = Number(b.dataset.kszDo);
      if (kind === "ui") step(d);
      else text(t.pane, d);
    });
    // the header's stepper sits out of the flow (uisize.css): the header keeps its exact width free on the right plus
    // the header's 4 px gap (its own 8 px padding already matches the stepper's 8 px offset), so the corner reserves
    // only itself and a wider font never runs it over the gear. Its border box: ↺'s room is the stepper's left padding,
    // which comes and goes with ↺ (uisize.css) and which a content-box observer never sees
    const head = header && host.parentElement;
    if (head && window.ResizeObserver)
      new ResizeObserver(() => { if (host.offsetWidth) head.style.setProperty("--ksz-hdr-w", host.offsetWidth + 4 + "px"); })
        .observe(host, { box: "border-box" });
    paint(host);
  }
  // A press that disables or hides its own button (↺ back home, + at the top) rests the keyboard on the value between
  // − and +, or it falls to <body>. Not on the other button: the next Enter would step back.
  // A pane's drawer stepper needs none of this: its drawer hands the focus to ⋯ (toolbar.js rescue).
  function keepKey(group, had) {
    if (group && group.contains(had) && (had.disabled || had.hidden)) KFocus.rest(group.querySelector("output"));
  }
  function paint(host) {
    const had = document.activeElement;
    const t = paneText(host.dataset.ksSize);
    const ui = host.querySelector('[data-ksz="ui"]');
    if (ui) {
      const v = KS.get("ui.scale");
      ui.querySelector("output").textContent = v + "%";
      const [minus, plus, reset] = ["-1", "1", "0"].map((d) => ui.querySelector(`[data-ksz-do="${d}"]`));
      minus.textContent = "−"; plus.textContent = "+";
      minus.setAttribute("aria-label", "UI smaller");
      plus.setAttribute("aria-label", "UI bigger");
      minus.title = `Every pane and the header smaller (${keyName("−")})`;
      plus.title = `Every pane and the header bigger (${keyName("=")})`;
      minus.dataset.tip = plus.dataset.tip = "help";
      minus.disabled = v <= LADDER[0]; plus.disabled = v >= LADDER[LADDER.length - 1];
      // − and + never move under the pointer: the header's ↺ is drawn outside the box, a drawer's keeps its slot
      // (uisize.css)
      const h = home();
      reset.hidden = v === h;
      reset.setAttribute("aria-label", `UI scale back to ${h}%`);
      reset.title = `Back to ${h}% (${keyName("0")})`;
    }
    const tx = t && host.querySelector('[data-ksz="text"]');
    if (tx) {
      const d = Number(KS.get(t.id)) || 0;
      const k = KS.get("ui.scale") / 100, p = textPx(t.pane);
      const shown = Math.round(p * k * 100) / 100;
      // the pane's size, and what the UI scale makes of it on screen; as wide as its longest value, so A+ stays put
      const face = (q) => q + " px" + (k !== 1 ? " → " + (Math.round(q * k * 10) / 10) : "");
      const out = tx.querySelector("output"), sp = KS.spec(t.id) || {};
      const base = p - d;
      out.textContent = face(p);
      out.style.minWidth = Math.max(face(base + (sp.min != null ? sp.min : -4)).length,
                                    face(base + (sp.max != null ? sp.max : 12)).length, face(p).length) + "ch";
      tx.querySelector("output").title = (d ? `${d > 0 ? "+" : ""}${d} px on the ${t.base === "code" ? "code" : "base"} font size. ` : "") +
        (k !== 1 ? `${p} px at 100%; ${shown} px on screen at the ${KS.get("ui.scale")}% UI scale` : "");
      const [minus, plus, reset] = tx.querySelectorAll("button");
      minus.textContent = "A−"; plus.textContent = "A+";
      minus.setAttribute("aria-label", t.label + " text smaller");
      plus.setAttribute("aria-label", t.label + " text bigger");
      minus.title = `${t.label} text smaller; the rest of the page stays`;
      plus.title = `${t.label} text bigger; the rest of the page stays`;
      minus.dataset.tip = plus.dataset.tip = "help";
      minus.disabled = clamp(t.id, d - 1) === d; plus.disabled = clamp(t.id, d + 1) === d;
      reset.hidden = d === 0;
      reset.setAttribute("aria-label", t.label + " text back to the global size");
      reset.title = "Back to the global code/base font size";
    }
    keepKey(ui, had);
  }
  // Runs with the old sizes still laid out; the returned function runs once the new ones apply. Each scroll box keeps
  // its first visible row at the same place; a row window (rowwin.js) is anchored by index and forgets its heights.
  const ROWS = ".row, tr";
  const boxOf = (el) => (window.RowWin && RowWin.scrollBoxOf ? RowWin.scrollBoxOf(el) : null);
  function hostsOf(pane) {
    const out = [];
    (KS.PANE_TEXT || []).forEach((t) => {
      if (pane != null && t.pane !== pane) return;
      t.hosts.forEach((sel) => { try { document.querySelectorAll(sel).forEach(el => out.push(el)); } catch (e) { /* bad selector */ } });
    });
    return out;
  }
  function firstBelow(list, y) {          // rows are in reading order: bisect
    let lo = 0, hi = list.length;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (list[m].getBoundingClientRect().bottom > y) hi = m; else lo = m + 1;
    }
    return lo < list.length ? list[lo] : null;
  }
  function capture(host) {
    if (!host.isConnected || !host.getClientRects().length) return null;
    const box = boxOf(host);
    if (!box || box.scrollTop <= 0) return null;       // at the top it stays there
    const bt = box.getBoundingClientRect().top + 0.5;
    const W = window.RowWin && RowWin.of(host);
    let el = null, idx = null;
    if (W && W.windowed) {
      let k = W.rendered()[0];
      for (let n = host.firstElementChild; n; n = n.nextElementSibling) {
        if (n.classList.contains("rw-pad")) continue;
        if (n.getBoundingClientRect().bottom > bt) { el = n; idx = k; break; }
        k++;
      }
    } else {
      el = firstBelow([...host.querySelectorAll(ROWS)].filter(r => r.getClientRects().length), bt);
    }
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { host, box, W: idx != null ? W : null, idx, el,
             fr: r.height > 0 ? (bt - 0.5 - r.top) / r.height : 0 };
  }
  // again: the second pass, after the row window's own repaint settled its heights.
  function restore(a, again) {
    let el = a.el;
    if (a.W) {
      const c = again ? RowWin.of(a.host) : RowWin.remeasure(a.host, a.idx);
      el = c && c.at(a.idx, true);
    }
    if (!el || !el.isConnected) return;
    const bt = a.box.getBoundingClientRect().top, r = el.getBoundingClientRect();
    const dy = r.top + a.fr * r.height - bt;
    if (Math.abs(dy) >= 0.5) a.box.scrollTop += dy;
  }
  if (KS.sizeWatch) KS.sizeWatch((pane) => {
    // the mirrors go in before the new sizes apply (they read --box-scale, still the old one), so rows remeasure once
    if (pane == null && KS.get("ui.scale") !== 100) buildBoxScale(lastK);
    const boxes = new Set(), anchors = [];
    hostsOf(pane).forEach((h) => {
      const a = capture(h);
      if (a && !boxes.has(a.box)) { boxes.add(a.box); anchors.push(a); }
    });
    return () => {
      // the breakpoints move with the new sizes
      if (pane == null && boxBuilt) { lastK = boxK(); ours().forEach(n => rescale(n, lastK)); }
      anchors.forEach(a => restore(a));
      if (anchors.length)
        requestAnimationFrame(() => requestAnimationFrame(() => anchors.forEach(a => restore(a, true))));
      if (!window.RowWin || !RowWin.remeasure) return;
      const done = new Set(anchors.filter(a => a.W).map(a => a.host));
      if (pane == null) RowWin.remeasureAll(done);
      else hostsOf(pane).forEach((h) => { if (!done.has(h)) RowWin.remeasure(h); });
    };
  });

  // ------------------------------------------------------- the box scale
  // ui.scale moves every px box too (widths, heights, paddings, gaps, offsets, radii, px fonts and line heights), so
  // the page scales linearly: each stylesheet gets a mirror, a <style data-ksz-box> right after it holding its box
  // declarations with every px length times var(--box-scale). settings.js sets --box-scale (ui.scale / 100) at :root
  // only, so a pane's text delta stays text. A copy has its rule's selector and sits after its sheet, so the cascade
  // still picks the same rule, now scaled. A size already routed through a scale token is copied as is. Built at the
  // first scale other than 100 (at 100 % no sheet is added); a sheet a module adds or rewrites later is mirrored then.
  // The header's UI stepper, the toast and the Monaco editors (their own font scale) keep --box-scale: 1 (uisize.css).
  // docs/SETTINGS.md "One scale".
  const BOX_PROP = new RegExp("^(?:(?:min-|max-)?(?:width|height|inline-size|block-size)|" +
    "(?:padding|margin|inset|scroll-padding|scroll-margin)(?:-[a-z-]+)?|(?:row-|column-)?gap|top|right|bottom|left|" +
    "flex|flex-basis|grid-(?:template|auto)-(?:columns|rows)|border(?:-[a-z]+)*-radius|" +
    "font|font-size|line-height|letter-spacing|text-indent)$");
  // A px length already times a scale token (or a scale token's fallback) stays; every other one is scaled, so
  // `calc(max(26px * var(--chrome-scale), …) + 14px)` scales its 14 px too.
  const SCALE_VAR = "var\\(--(?:chrome-scale|ui-scale|box-scale)(?:\\s*,\\s*[\\d.]+)?\\)";
  const KEPT = new RegExp("-?(?:\\d+\\.?\\d*|\\.\\d+)px\\s*\\*\\s*" + SCALE_VAR + "|" + SCALE_VAR +
    "\\s*\\*\\s*-?(?:\\d+\\.?\\d*|\\.\\d+)px|var\\(--[\\w-]+-(?:scale|floor)\\s*,\\s*[^)]*\\)", "g");
  const PX_LEN = /(^|[^\w.-])(-?(?:\d+\.?\d*|\.\d+))px\b/g;
  const scalePx = (t) => t.replace(PX_LEN, (m, pre, n) => Number(n) === 0 ? m : pre + "calc(" + n + "px * var(--box-scale, 1))");
  function boxValue(v) {
    let out = "", at = 0;
    for (const m of v.matchAll(KEPT)) { out += scalePx(v.slice(at, m.index)) + m[0]; at = m.index + m[0].length; }
    return out + scalePx(v.slice(at));
  }
  // "a: b; c: d" -> ["a: b", "c: d"], keeping ; inside quotes and brackets
  function decls(text) {
    const out = [];
    let depth = 0, q = "", from = 0;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (q) { if (c === "\\") i++; else if (c === q) q = ""; continue; }
      if (c === '"' || c === "'") q = c;
      else if (c === "(" || c === "[") depth++;
      else if (c === ")" || c === "]") depth--;
      else if (c === ";" && depth <= 0) { out.push(text.slice(from, i)); from = i + 1; }
    }
    out.push(text.slice(from));
    return out;
  }
  function boxDecls(style) {
    let out = "";
    for (const d of decls(style.cssText)) {
      const i = d.indexOf(":");
      const name = i > 0 ? d.slice(0, i).trim() : "";
      if (BOX_PROP.test(name)) out += name + ": " + boxValue(d.slice(i + 1).trim()) + "; ";
    }
    return out;
  }
  // Window breakpoints follow the scale too, as under browser zoom: an @media width or height above the phone line
  // (700 / 701 px, which the JS phone check keeps) is its 100 % value times the scale, in place in the CSSOM.
  const MQ_ORIG = new WeakMap();      // a media rule -> its text at 100 %
  const MQ_PX = /(\b(?:min-|max-)?(?:width|height)\s*:\s*)(\d+(?:\.\d+)?)px/g;
  const mqText = (r) => MQ_ORIG.get(r) || r.media.mediaText;
  const mqAt = (t, k) => t.replace(MQ_PX, (m, pre, n) => (+n <= 701 ? m : pre + Math.round(n * k * 100) / 100 + "px"));
  function rescaleMedia(rules, k) {
    for (const r of rules) {
      if (window.CSSMediaRule && r instanceof CSSMediaRule) {
        if (!MQ_ORIG.has(r)) MQ_ORIG.set(r, r.media.mediaText);
        const want = mqAt(MQ_ORIG.get(r), k);
        if (r.media.mediaText !== want) r.media.mediaText = want;
      }
      if (r.cssRules) rescaleMedia(r.cssRules, k);
    }
  }
  const boxK = () => (Number(KS.get("ui.scale")) || 100) / 100;
  const GROUP = (r) => (window.CSSMediaRule && r instanceof CSSMediaRule) ||
    (window.CSSSupportsRule && r instanceof CSSSupportsRule) || (window.CSSContainerRule && r instanceof CSSContainerRule);
  function mirrorRules(rules) {
    let css = "";
    for (const r of rules) {
      if (r instanceof CSSStyleRule) {
        const d = boxDecls(r.style);
        if (d) css += r.selectorText + " { " + d + "}\n";
      } else if (GROUP(r)) {
        const inner = mirrorRules(r.cssRules);
        const head = r instanceof CSSMediaRule ? "@media " + mqText(r) + " " : r.cssText.slice(0, r.cssText.indexOf("{"));
        if (inner) css += head + "{\n" + inner + "}\n";
      }
    }
    return css;
  }
  const MIRRORS = new Map();         // a sheet's node -> its mirror
  // Our own sheets only: Monaco's (vendor/) and served bundles (api/) lay out by their own rules.
  const OURS = (n) => n.tagName === "STYLE" ? n.id !== "ksPaneText" && !n.hasAttribute("data-ksz-box")
    : n.tagName === "LINK" && /(^|\s)stylesheet(\s|$)/i.test(n.rel) && n.href.startsWith(location.origin + "/") &&
      !/\/(vendor|api)\//.test(n.href.slice(location.origin.length));
  function mirror(node) {
    if (!OURS(node)) return;
    let css = "";
    try { css = node.isConnected && node.sheet ? mirrorRules(node.sheet.cssRules) : ""; } catch (e) { css = ""; }
    let m = MIRRORS.get(node);
    if (!css) { if (m) { m.remove(); MIRRORS.delete(node); } return; }
    if (!m) { m = document.createElement("style"); m.setAttribute("data-ksz-box", ""); MIRRORS.set(node, m); }
    if (m.textContent !== css) m.textContent = css;
    if (node.nextSibling !== m) node.after(m);
  }
  // A sheet and its mirror at the scale now.
  function rescale(node, k) {
    for (const n of [node, MIRRORS.get(node)]) {
      try { if (n && n.sheet) rescaleMedia(n.sheet.cssRules, k); } catch (e) { /* not readable */ }
    }
  }
  function watch(node) {
    if (!(node instanceof Element) || !OURS(node)) return;
    const go = () => { mirror(node); rescale(node, lastK); };
    if (node.tagName === "LINK" && !node.sheet) { node.addEventListener("load", go, { once: true }); return; }
    go();
  }
  const ours = () => [...document.querySelectorAll("link, style")].filter(OURS);
  let boxBuilt = false, lastK = 1;
  function buildBoxScale(k) {
    if (boxBuilt) return;
    boxBuilt = true;
    if (k != null) lastK = k;
    document.querySelectorAll("link, style").forEach(watch);
    new MutationObserver((muts) => {
      const dirty = new Set();
      for (const mu of muts) {
        const t = mu.target.nodeType === 1 ? mu.target : mu.target.parentNode;
        if (t && t.tagName === "STYLE" && t !== document.head) dirty.add(t);
        mu.addedNodes.forEach(n => { if (n.tagName === "STYLE" || n.tagName === "LINK") dirty.add(n); });
        mu.removedNodes.forEach(n => {
          const m = MIRRORS.get(n);
          if (m) { m.remove(); MIRRORS.delete(n); }
        });
      }
      dirty.forEach(watch);
    }).observe(document.head, { childList: true, subtree: true, characterData: true });
  }
  if (KS.get("ui.scale") !== 100) buildBoxScale(boxK());

  const hosts = () => document.querySelectorAll("[data-ks-size]");
  function paintAll() { hosts().forEach(paint); }
  hosts().forEach(mount);
  ["ui.scale", "ui.fontSize", "ui.codeFontSize"].concat((KS.PANE_TEXT || []).map(t => t.id))
    .forEach(id => KS.on(id, () => { paintAll(); paintToast(); }));

  window.KSize = { LADDER, PICKS, home, nextScale, step, text, textPx, keyAction, KEY_MOD, keyName, mount, paneText,
                   /** the toast element, once shown (tests) */
                   toastEl: () => toastEl };
})();
