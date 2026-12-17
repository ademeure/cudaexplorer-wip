"use strict";
// window.KLaunchTimes: the Timing tab's Launch times card, drawn from a run reply's timing.launch_times
// (launch_times.py), which a plan with bench.launch_times = true records. It plots each launch's GPU time against its
// launch number, the warm-ups shaded, the timed median as a dashed line, and offers the same rows as a CSV. html()
// and csv() touch no DOM, so node loads this file; wire() hooks the download button up.
(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const W = 1000, H = 120, PAD = 8;
  // above this many points the hovers cover a run of neighbours each, so the card stays a few hundred nodes
  const HITS_MAX = 400;
  // a warm-up more than this many times the slowest timed launch is drawn at the top edge, so the timed ones stay readable
  const CLIP_X = 3;
  // the warm-up band's width (of W) below which its label would not fit inside it
  const WARM_LABEL_MIN = 120;
  // the median label's height in px, with a little room: a median line nearer the plot's top than this has its label
  // under the line, so the label stays inside the plot and off the card's header
  const MED_LABEL_PX = 20;

  const sig = (v) => (Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 10 ? v.toFixed(2) : v.toFixed(3));
  const median = (xs) => {
    const s = xs.slice().sort((a, b) => a - b), n = s.length;
    return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : null;
  };
  const nums = (xs) => Array.isArray(xs) && xs.every((v) => typeof v === "number" && Number.isFinite(v));

  // The reply's block as points: {launch, phase, launches, us} in launch order. A warm-up is one launch; a timed sample
  // is launches_per_sample chained launches, placed at its first launch's number, its time the mean over them.
  function rows(lt) {
    if (!lt || typeof lt !== "object" || !nums(lt.timed)) return null;
    const out = [];
    const warm = nums(lt.warmup) ? lt.warmup : [];
    const wStride = lt.warmup_stride > 1 ? lt.warmup_stride : 1;
    const wTotal = typeof lt.warmup_total === "number" ? lt.warmup_total : warm.length;
    warm.forEach((us, i) => out.push({ launch: i * wStride + 1, phase: "warm-up", launches: 1, us }));
    const per = lt.launches_per_sample > 1 ? lt.launches_per_sample : 1;
    const stride = lt.timed_stride > 1 ? lt.timed_stride : 1;
    lt.timed.forEach((us, j) => out.push({ launch: wTotal + j * stride * per + 1, phase: "timed", launches: per, us }));
    return out;
  }

  function csv(lt) {
    const rs = rows(lt);
    if (!rs) return "";
    return "launch,phase,launches,time_us\n" + rs.map((r) => `${r.launch},${r.phase},${r.launches},${r.us}`).join("\n") + "\n";
  }

  function chart(rs, lt) {
    const timed = rs.filter((r) => r.phase === "timed").map((r) => r.us);
    const tMax = Math.max(...timed), tMed = median(timed);
    // a launch past CLIP_X times the slowest timed one is marked at the top edge; with no timed time above 0 µs
    // there is no such multiple, so every launch is drawn at its time
    const cap = tMax > 0 ? CLIP_X * tMax : Infinity;
    const shown = rs.filter((r) => r.us <= cap).map((r) => r.us);
    // the time range drawn, padded so no point sits on an edge, but never below 0 µs when no time is, so a time of
    // exactly 0 µs sits on the bottom edge; the plot's top and bottom edges are exactly hi and lo, which its labels say
    let lo = Math.min(...shown), hi = Math.max(...shown);
    const floor = lo >= 0 ? 0 : -Infinity;
    if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
    const span = hi - lo;
    lo = Math.max(floor, lo - span * 0.06);
    hi += span * 0.06;
    const x0 = rs[0].launch, x1 = Math.max(rs[rs.length - 1].launch, x0 + 1);
    const X = (l) => +(((l - x0) / (x1 - x0)) * W).toFixed(1);
    const Y = (v) => +(H - ((Math.min(v, hi) - lo) / (hi - lo)) * H).toFixed(1);
    const warmN = rs.filter((r) => r.phase === "warm-up").length;
    const firstTimed = rs[warmN] ? rs[warmN].launch : x1;
    const band = warmN ? `<rect class="lt-warm" x="0" y="0" width="${X(firstTimed)}" height="${H}"/>` : "";
    let d = "";
    rs.forEach((r, i) => { d += (i ? "L" : "M") + X(r.launch) + " " + Y(r.us); });
    const clipped = rs.filter((r) => r.us > cap);
    const ticks = clipped.map((r) => `<path class="lt-clip" d="M${X(r.launch)} 0V${PAD + 4}" vector-effect="non-scaling-stroke"/>`).join("");
    const yMed = Y(tMed);
    const med = `<path class="lt-med" d="M0 ${yMed}H${W}" vector-effect="non-scaling-stroke"/>`;
    // hovers: one per point, or one per run of neighbours past HITS_MAX
    const per = Math.ceil(rs.length / HITS_MAX);
    let hits = "";
    for (let i = 0; i < rs.length; i += per) {
      const g = rs.slice(i, i + per);
      const a = i ? (X(rs[i - 1].launch) + X(g[0].launch)) / 2 : 0;
      const nxt = rs[i + per];
      const b = nxt ? (X(g[g.length - 1].launch) + X(nxt.launch)) / 2 : W;
      const us = g.map((r) => r.us);
      const what = (r) => r.phase === "warm-up" ? "warm-up" : r.launches > 1 ? `mean of ${r.launches} launches` : "timed";
      const t = g.length === 1
        ? `Launch ${g[0].launch} (${what(g[0])}): ${sig(g[0].us)} µs`
        : `Launches ${g[0].launch} to ${g[g.length - 1].launch + g[g.length - 1].launches - 1}: ` +
          `${sig(Math.min(...us))} to ${sig(Math.max(...us))} µs, median ${sig(median(us))} µs`;
      hits += `<rect class="lt-hit" x="${a.toFixed(1)}" y="0" width="${Math.max(0.6, b - a).toFixed(1)}" height="${H}" ` +
        `title="${esc(t)}" data-tip="help"/>`;
    }
    const svg = `<svg class="lt-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="height:${H}px" role="img" ` +
      `aria-label="Each launch's GPU time against its launch number">${band}${med}` +
      `<path class="lt-line" d="${d}" vector-effect="non-scaling-stroke"/>${ticks}${hits}</svg>`;
    const lastLaunch = rs[rs.length - 1].launch + rs[rs.length - 1].launches - 1;
    return `<div class="lt-plot"><div class="lt-yaxis"><span>${esc(sig(hi))} µs</span><span>${esc(sig(lo))} µs</span></div>` +
      // the band's own label only where it fits; the card's subtitle names the shading either way
      `<div class="lt-area">` + (warmN && X(firstTimed) >= WARM_LABEL_MIN
        ? `<span class="lt-warm-lbl" style="left:0;width:${(X(firstTimed) / 10).toFixed(2)}%">warm-up</span>` : "") +
      // the plot is H px tall at the top of its area, so a y in the plot's units is that many px down; the label
      // stands on its line, or hangs under it when it would not fit above inside the plot
      `<span class="lt-med-lbl${yMed < MED_LABEL_PX ? " lt-med-under" : ""}" style="top:${yMed}px">` +
      `median ${esc(sig(tMed))} µs</span>` + svg +
      `<div class="lt-xaxis"><span>launch ${esc(x0)}</span><span>${esc(lastLaunch)}</span></div></div></div>` +
      (clipped.length ? `<div class="lt-note">${clipped.length} ${clipped.length === 1 ? "launch" : "launches"} above ` +
        `${esc(sig(cap))} µs ${clipped.length === 1 ? "is" : "are"} marked at the top edge, the slowest ${esc(sig(Math.max(...clipped.map((r) => r.us))))} µs.</div>` : "");
  }

  // The card, or "" when the run recorded no launch times. ctx: {name} names the CSV.
  function html(lt, ctx) {
    const rs = rows(lt);
    if (!rs || !rs.some((r) => r.phase === "timed")) return "";
    const timedN = rs.filter((r) => r.phase === "timed").length, warmN = rs.length - timedN;
    const per = lt.launches_per_sample > 1 ? lt.launches_per_sample : 1;
    const sub = `${timedN.toLocaleString("en-US")} timed ${per > 1 ? `samples of ${per} chained launches` : "launches"}` +
      (warmN ? ` after ${warmN.toLocaleString("en-US")} warm-ups (shaded)` : "") +
      (lt.timed_stride > 1 ? ` · 1 in ${lt.timed_stride} of ${Number(lt.timed_total).toLocaleString("en-US")} samples kept` : "") +
      // each launch's own dither spin is not known, only their mean, so every point keeps up to two ticks of it
      (lt.dithered === true ? " · phase-dithered: each launch also carries up to two timer ticks of the dither's spread, " +
        "which the mean (the kernel time) does not" : "");
    const name = String((ctx && ctx.name) || "kernel").replace(/[^A-Za-z0-9_.-]+/g, "_").slice(0, 80);
    return `<section class="tm-card lt-card" aria-label="Launch times"><div class="tm-h"><b>Launch times</b>` +
      `<span class="tm-sub">${esc(sub)}</span>` +
      `<button type="button" class="lt-csv" data-lt-csv="${esc(name)}-launch-times.csv" title="Download every launch's time as CSV: ` +
      `launch number, phase, launches in the sample, time in µs">CSV</button></div>` + chart(rs, lt) + `</section>`;
  }

  // The CSV button under `host` saves `lt` as a file.
  function wire(host, lt) {
    const btn = host && host.querySelector("[data-lt-csv]");
    if (!btn) return;
    btn.onclick = () => {
      const url = URL.createObjectURL(new Blob([csv(lt)], { type: "text/csv" }));
      const a = document.createElement("a");
      a.href = url; a.download = btn.dataset.ltCsv;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    };
  }

  const api = { rows, csv, html, wire };
  if (typeof window !== "undefined") window.KLaunchTimes = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
