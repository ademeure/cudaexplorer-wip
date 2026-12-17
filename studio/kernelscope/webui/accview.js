"use strict";
// window.AccView: the fetch-free accuracy-visualization widget. The caller
// fetches /api/h5_accuracy and hands the payload over; this
// file ONLY renders, the same convention as Waveform and SrcView, so it works
// wherever a caller mounts it. It draws a signed-error scatter and a block-max
// |err| heatmap; the H5 explorer draws the diff's verdict and numbers.
// Numeric payload values may arrive as the JSON string tokens
// "NaN"/"Infinity"/"-Infinity"; coerceNum (fmt.js) decodes them.

(function () {
  const esc = escHtml;   // fmt.js
  const num = (v) => (typeof coerceNum === "function" ? coerceNum(v)
    : (typeof v === "number" ? v : Number(v)));
  const fmtv = (v, isF) => (typeof vFmt === "function"
    ? vFmt(num(v), isF !== false) : String(v));

  // ------------------------------------------------------------- scatter
  function drawScatter(canvas, statusEl, sc) {
    const xs = (sc.x || []).map(num), es = (sc.err || []).map(num);
    const n = Math.min(xs.length, es.length);
    let amax = 0, aminPos = Infinity, xmin = Infinity, xmax = -Infinity;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(es[i]);
      if (Number.isFinite(a) && a > 0) {
        if (a > amax) amax = a;
        if (a < aminPos) aminPos = a;
      }
      if (Number.isFinite(xs[i])) {
        if (xs[i] < xmin) xmin = xs[i];
        if (xs[i] > xmax) xmax = xs[i];
      }
    }
    if (!Number.isFinite(xmin)) { xmin = 0; xmax = 1; }
    if (xmin === xmax) { xmin -= 1; xmax += 1; }
    const hiD = amax > 0 ? Math.ceil(Math.log10(amax)) : 0;
    const loD = amax > 0
      ? Math.max(Math.floor(Math.log10(aminPos)), hiD - 12) : -12;
    // drawn in 100 % units, shown at the UI scale (docs/SETTINGS.md "One scale")
    const k = boxScale();
    const W = Math.max(300, Math.min(680, (canvas.clientWidth || 460 * k) / k));
    const H = 150, dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * k * dpr);
    canvas.height = Math.round(H * k * dpr);
    canvas.style.width = W * k + "px";
    canvas.style.height = H * k + "px";
    const g = canvas.getContext("2d");
    g.scale(dpr * k, dpr * k);
    const padL = 34, padR = 6, padT = 6, padB = 16;
    const px = (x) => padL + (x - xmin) / (xmax - xmin) * (W - padL - padR);
    const py = (a) => {
      if (!(a > 0)) return H - padB;
      const t = (Math.log10(a) - loD) / Math.max(1e-9, hiD - loD);
      return padT + (1 - Math.max(0, Math.min(1, t))) * (H - padT - padB);
    };
    g.font = "9px system-ui, sans-serif";
    const muted = tok("--muted");
    g.strokeStyle = muted;
    g.fillStyle = muted;
    g.globalAlpha = .25;                     // the decade lines; their labels at full strength
    const step = Math.max(1, Math.ceil((hiD - loD) / 6));
    for (let d = loD; d <= hiD; d++) {
      const y = py(Math.pow(10, d));
      g.beginPath(); g.moveTo(padL, y); g.lineTo(W - padR, y); g.stroke();
      g.globalAlpha = 1;
      if ((hiD - d) % step === 0) g.fillText("1e" + d, 2, y + 3);
      g.globalAlpha = .25;
    }
    g.globalAlpha = .5;
    g.beginPath(); g.moveTo(padL, H - padB); g.lineTo(W - padR, H - padB);
    g.stroke();
    g.globalAlpha = 1;
    const pos = tok("--info"), neg = tok("--warn");
    for (let i = 0; i < n; i++) {
      const e = es[i];
      if (!Number.isFinite(e) || !Number.isFinite(xs[i])) continue;
      g.fillStyle = e > 0 ? pos : e < 0 ? neg : muted;
      g.fillRect(px(xs[i]) - 1.5, py(Math.abs(e)) - 1.5, 3, 3);
    }
    g.fillStyle = muted;
    g.fillText(fmtv(xmin), padL, H - 4);
    const tx = fmtv(xmax);
    g.fillText(tx, W - padR - g.measureText(tx).width, H - 4);
    canvas.onmousemove = (ev) => {
      const r = canvas.getBoundingClientRect();
      const mx = (ev.clientX - r.left) / k, my = (ev.clientY - r.top) / k;     // back to 100 % units
      let best = -1, bd = 12 * 12;
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(es[i]) || !Number.isFinite(xs[i])) continue;
        const dx = px(xs[i]) - mx, dy = py(Math.abs(es[i])) - my;
        const d2 = dx * dx + dy * dy;
        if (d2 < bd) { bd = d2; best = i; }
      }
      statusEl.textContent = best < 0 ? "" :
        (sc.kind === "input" ? "x " : "index ") + fmtv(xs[best]) +
        " · err " + fmtv(es[best]);
    };
    canvas.onmouseleave = () => { statusEl.textContent = ""; };
  }

  // ---------------------------------------------------------------- heat
  // The block-max ramp runs purple, red, amber, from the theme's own tokens, so each step reads on that theme's
  // background (a fixed dark-to-light ramp ended in pale orange, faint on the light theme's white).
  const RAMP = ["--purple", "--bad", "--warn"];
  function rampStops(g) {
    return RAMP.map((name) => {
      g.fillStyle = "#000";
      g.fillStyle = tok(name);             // the canvas reads it back as #rrggbb
      const h = String(g.fillStyle).replace("#", "");
      return [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16) || 0);
    });
  }
  function ramp(t, stops) {
    t = Math.max(0, Math.min(1, t));
    const s = t * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(s)), f = s - i;
    const c = stops[i].map((v, k) =>
      Math.round(v + (stops[i + 1][k] - v) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  // A theme token's colour now, so the plots draw in the page's theme (the + and − legend uses the same tokens).
  const tok = (name) => {
    try { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
    catch (e) { return ""; }
  };

  const boxScale = () => {
    try { return parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--box-scale")) || 1; }
    catch (e) { return 1; }
  };

  function drawHeat(canvas, statusEl, heat) {
    const R = heat.rows | 0, C = heat.cols | 0;
    if (!R || !C) { canvas.style.display = "none"; return; }
    const cs = Math.max(2, Math.min(10,
      Math.floor(Math.min(680 / C, 220 / R)) || 2));
    const W = C * cs, H = R * cs, dpr = window.devicePixelRatio || 1, k = boxScale();
    canvas.width = Math.round(W * k * dpr);
    canvas.height = Math.round(H * k * dpr);
    canvas.style.width = W * k + "px";
    canvas.style.height = H * k + "px";
    const g = canvas.getContext("2d");
    g.scale(dpr * k, dpr * k);
    const bad = tok("--bad"), stops = rampStops(g);
    g.fillStyle = tok("--bg");
    g.fillRect(0, 0, W, H);
    const vmax = num(heat.vmax);
    const hi = (Number.isFinite(vmax) && vmax > 0) ? Math.log10(vmax) : 0;
    const lo = hi - 8;                       // an 8-decade dynamic window
    for (let r = 0; r < R; r++) {
      const row = heat.values[r] || [];
      const srow = (heat.special || [])[r] || [];
      for (let c = 0; c < C; c++) {
        const v = row[c];
        if (v == null) {                     // empty (padding / all-special)
          if (srow[c]) {
            g.fillStyle = bad;
            g.globalAlpha = .3;
            g.fillRect(c * cs, r * cs, cs, cs);
            g.globalAlpha = 1;
            g.strokeStyle = bad;
            g.strokeRect(c * cs + .5, r * cs + .5, cs - 1, cs - 1);
          }
          continue;
        }
        const a = num(v);
        // a block with no error stays the background, so the ramp marks only the blocks that differ
        if (a > 0) {
          g.fillStyle = ramp((Math.log10(a) - lo) / Math.max(1e-9, hi - lo), stops);
          g.fillRect(c * cs, r * cs, cs, cs);
        }
        if (srow[c]) {
          g.strokeStyle = bad;
          g.strokeRect(c * cs + .5, r * cs + .5, cs - 1, cs - 1);
        }
      }
    }
    const br = (heat.block || [1, 1])[0], bc = (heat.block || [1, 1])[1];
    canvas.onmousemove = (ev) => {
      const rct = canvas.getBoundingClientRect();
      const c = Math.floor((ev.clientX - rct.left) / (cs * k));
      const r = Math.floor((ev.clientY - rct.top) / (cs * k));
      if (r < 0 || r >= R || c < 0 || c >= C) { statusEl.textContent = ""; return; }
      const v = (heat.values[r] || [])[c];
      const sp = ((heat.special || [])[r] || [])[c];
      statusEl.textContent =  `block [${r},${c}] (rows ${r * br}${/* not a wait: an abbreviated value or static text. */ "…"}` +
        `${Math.min((r + 1) * br, (heat.grid || [R * br])[0]) - 1}, cols ` +
         `${c * bc}${/* not a wait: an abbreviated value or static text. */ "…"}${Math.min((c + 1) * bc, (heat.grid || [0, C * bc])[1]) - 1})` +
        (v == null ? " · empty" : " · max |err| " + fmtv(v)) +
        (sp ? " · SPECIAL MISMATCH" : "");
    };
    canvas.onmouseleave = () => { statusEl.textContent = ""; };
  }

  // -------------------------------------------------------------- render
  // data = {acc?, labelA?, labelB?, note?}
  function render(el, data) {
    data = data || {};
    const acc = data.acc;
    let html = `<div class="accv">`;
    if (data.labelA || data.labelB)
      html += `<div class="accv-head se-note">A <b>${esc(data.labelA || "?")}` +
        `</b> (reference) vs B <b>${esc(data.labelB || "?")}</b> ` +
        `(candidate)</div>`;
    const figs = [];
    if (acc && acc.scatter && acc.scatter.shown > 0) {
      const sc = acc.scatter;
      figs.push({ kind: "scatter", data: sc,
        cap: (sc.kind === "input"
          ? "signed error vs INPUT value"
          : "signed error vs flat index") +
          ` — log |err| y; <span class="accv-pos">+</span>/` +
          `<span class="accv-neg">−</span> sign · ${sc.shown} of ${sc.n} pts` +
          ` (worst ${sc.worst_kept} kept)` });
    }
    if (acc && acc.heat && acc.heat.rows > 0) {
      const sm = num(acc.special_mismatch);
      figs.push({ kind: "heat", data: acc.heat,
        cap: `block-max |err| — ${acc.heat.grid[0]}×${acc.heat.grid[1]} as ` +
          `${acc.heat.rows}×${acc.heat.cols} blocks, purple→red→amber = log |err|` +
          (sm > 0 ? ` · <span class="accv-neg">${sm} special mismatch</span>`
                  : "") });
    }
    if (figs.length) {
      html += `<div class="accv-figs">` + figs.map((f, i) =>
        `<figure class="accv-fig"><figcaption>${f.cap}</figcaption>` +
        `<canvas data-accv="${i}"></canvas>` +
        `<div class="accv-status" data-accvs="${i}"></div></figure>`)
        .join("") + `</div>`;
    }
    if (data.note) html += `<div class="se-note">${esc(data.note)}</div>`;
    html += `</div>`;
    el.innerHTML = html;
    if (figs.length) {
      requestAnimationFrame(() => {
        for (const cv of DRAWN.keys()) if (!cv.isConnected) DRAWN.delete(cv);   // replaced plots hold no data
        figs.forEach((f, i) => {
          const cv = el.querySelector(`canvas[data-accv="${i}"]`);
          const st = el.querySelector(`[data-accvs="${i}"]`);
          if (!cv || !st) return;
          DRAWN.set(cv, () => (f.kind === "scatter" ? drawScatter : drawHeat)(cv, st, f.data));
          DRAWN.get(cv)();
        });
      });
    }
  }
  // redraw() draws the plots on screen again, at a new size or in new colours, and forgets a gone one. A UI scale step
  // calls it here; the H5 pane's theme signal (h5view.js retheme) calls it for a theme change of any kind.
  const DRAWN = new Map();
  const redraw = () => requestAnimationFrame(() => {
    for (const [cv, draw] of DRAWN) { if (cv.isConnected) draw(); else DRAWN.delete(cv); }
  });
  if (window.KSettings) KSettings.on("ui.scale", redraw);

  window.AccView = { render, redraw };
})();
