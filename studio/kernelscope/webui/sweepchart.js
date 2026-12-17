"use strict";
// window.KSweepChart: the Sweep tab's chart view (sweeppane.js, docs/WEBUI_MAP.md "Sweep"). It plots each loaded row's
// time against the values of one axis of the reply's `axes`, in the order the reply gives them (a SASS axis's values
// are text and keep that order too), so the values sit evenly spaced and nothing is ranked or scaled by the page. Each
// kernel is one series. The reference row is ringed when it is a row of this sweep, and drawn as a horizontal line
// labelled with its sweep when it comes from another. A row that failed, was refused or errored, has no time or has
// no value on the axis is not drawn: it is listed under the chart by name. The shape is launchtimes.js's: html()
// touches no DOM, the lines are one inline SVG, the points and axis labels are HTML over it (so a point stays round
// and two kernels' points at one value sit apart in pixels at any width), and wire() hooks the axis picker up, then
// lays the chart out for its width, again whenever that width changes: each kernel's line moves by its points' pixel
// dodge, and the value labels are thinned by their measured widths.
(function () {
  const W = 1000, H = 160;
  // the x positions' inset from each edge, of W, so the first and last points are not cut in half
  const INSET = 30;
  // how far apart, in pixels, the kernels' points at one value sit, so two kernels with the same time both show
  const DODGE_PX = 9;
  // the least gap, in pixels, between two value labels shown under the plot
  const X_LABEL_GAP_PX = 6;
  // the states whose time is drawn; a failed row's time measured wrong code, and the others have none
  const DRAWN = new Set(["pass", "unverified"]);

  const esc = (s) => escHtml(s == null ? "" : s);   // fmt.js
  const num = (v) => typeof v === "number" && Number.isFinite(v);

  /** The axes a chart can plot against: every axis of the reply but the kernel, in its order. */
  const axesOf = (axes) => (Array.isArray(axes) ? axes : [])
    .filter((a) => a && a.key !== "function" && Array.isArray(a.values) && a.values.length);
  /** Whether the chart is offered: the reply has an axis besides the kernel. */
  const offered = (axes) => axesOf(axes).length > 0;

  // Whether a row's value `v` is the axis value `x`, as sweepgrid.js matches them (=== or, for a list or a table, its
  // JSON text), and the first value of `axis` a row matches, or -1.
  const same = (v, x) => (v !== null && x !== null && typeof v === "object" && typeof x === "object"
    ? JSON.stringify(v) === JSON.stringify(x) : v === x);
  const slot = (r, axis) => axis.values.findIndex((x) => same(r.at ? r.at[axis.key] : undefined, x));

  /** Why row `r` is not drawn against `axis`, or "" when it is. */
  function notDrawn(r, axis, axisName) {
    if (!DRAWN.has(r.state)) return String(r.state || "no state");
    if (!num(r.time_us)) return "no time";
    if (slot(r, axis) < 0) return "no value on " + axisName(axis.key);
    return "";
  }

  /** The chart's markup. `o`: {axes, rows (the loaded rows), axisKey (the axis picked, else the first), kernels (the
   *  kernels in the sweep's order), reference (the reply's reference block, or null), refHere (it is a row of this
   *  sweep), refLabel (words naming the other sweep), axisName, valueText, kernelText, rowText(r), fmtUs, fmtSpeed}. */
  function html(o) {
    const axes = axesOf(o.axes);
    if (!axes.length) return "";
    const axis = axes.find((a) => a.key === o.axisKey) || axes[0];
    const drawn = o.rows.filter((r) => !notDrawn(r, axis, o.axisName));
    const left = o.rows.filter((r) => notDrawn(r, axis, o.axisName));
    const ref = o.reference;
    const refLine = !!ref && !o.refHere && num(ref.time_us);
    const kernels = o.kernels.length ? o.kernels : [...new Set(o.rows.map((r) => r.function))];
    const seriesOf = (r) => Math.max(0, kernels.indexOf(r.function));
    // each kernel's points sit DODGE_PX apart at one value, in pixels, so equal times of two kernels both show at
    // any width
    const dodge = (k) => (kernels.length > 1 ? (k - (kernels.length - 1) / 2) * DODGE_PX : 0);

    const picker = axes.length > 1 ? `<label class="sw-ch-pick">Against <select data-sw-chart-axis="1" ` +
      `aria-label="The axis the chart plots time against">` + axes.map((a) => `<option value="${esc(a.key)}"` +
      `${a === axis ? " selected" : ""}>${esc(o.axisName(a.key))}</option>`).join("") + `</select></label>` : "";
    const head = `<div class="sw-ch-h"><b>Time against ${esc(o.axisName(axis.key))}</b>${picker}</div>`;
    const leftHtml = left.length ? `<div class="sw-ch-left"><span class="sw-lead">Not drawn:</span> ` +
      left.map((r) => `${esc(o.rowText(r))} (${esc(notDrawn(r, axis, o.axisName))})`).join(", ") + `</div>` : "";
    // with no row to draw, a timed reference from another sweep is still drawn as its line
    if (!drawn.length && !refLine)
      return `<section class="sw-chart" aria-label="Time against ${esc(o.axisName(axis.key))}">${head}` +
        `<div class="sw-ch-none">No loaded row has a time to draw.</div>${leftHtml}</section>`;

    // the time range of what is drawn, the other sweep's reference line among it, padded so no point sits on an edge
    // (but never below 0 µs, so a time of exactly 0 µs sits on the bottom edge); the plot's top and bottom edges are
    // exactly hi and lo, which its labels say
    const times = drawn.map((r) => r.time_us).concat(refLine ? [ref.time_us] : []);
    let lo = Math.min(...times), hi = Math.max(...times);
    const floor = lo >= 0 ? 0 : -Infinity;
    if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
    const span = hi - lo;
    lo = Math.max(floor, lo - span * 0.08);
    hi += span * 0.08;
    const n = axis.values.length;
    const X = (i) => +(n === 1 ? W / 2 : INSET + (i * (W - 2 * INSET)) / (n - 1)).toFixed(1);
    const Y = (v) => +(H - ((v - lo) / (hi - lo)) * H).toFixed(1);
    // a point of the plot as an HTML position over it: x a share of the width plus the kernel's dodge, y in px (the
    // plot is H px tall at the top of its area)
    const at = (i, k, v) => `left:calc(${(X(i) / W * 100).toFixed(2)}% + ${dodge(k)}px);top:${Y(v)}px`;

    // one series per kernel, joined by a line in the axis's order when no two of its points share a value; the line
    // carries its kernel's dodge in pixels, which wire() turns into the plot's units for the width it is drawn at, so
    // two kernels with equal times show two lines
    let lines = "", joined = true;
    kernels.forEach((fn, k) => {
      const mine = drawn.filter((r) => seriesOf(r) === k).sort((a, b) => slot(a, axis) - slot(b, axis));
      const slots = mine.map((r) => slot(r, axis));
      if (new Set(slots).size !== slots.length) { joined = false; return; }
      if (mine.length > 1)
        lines += `<path class="sw-ch-line sw-ch-s${k % 4}" data-sw-dodge="${dodge(k)}" d="` + mine.map((r, i) => (i ? "L" : "M") +
          X(slot(r, axis)) + " " + Y(r.time_us)).join("") + `" vector-effect="non-scaling-stroke"/>`;
    });
    // the points: HTML dots over the plot, so each keeps its round shape and its pixel dodge however the plot stretches
    let dots = "", rings = "";
    for (const r of drawn) {
      const k = seriesOf(r), pos = at(slot(r, axis), k, r.time_us);
      const here = !!ref && o.refHere && r.function === ref.function && r.point === ref.point;
      const speed = here ? " · the reference" : r.vs_ref && num(r.vs_ref.speedup)
        ? ` · ${o.fmtSpeed(r.vs_ref.speedup)} vs the reference` : "";
      const tip = `${o.rowText(r)}: ${o.fmtUs(r.time_us)} µs${speed}${r.state === "pass" ? "" : " (" + r.state + ")"}`;
      if (here) rings += `<span class="sw-ch-refpt" style="${pos}" data-sw-chart-ref="point"></span>`;
      dots += `<span class="sw-ch-pt sw-ch-s${k % 4}${r.state === "pass" ? "" : " sw-ch-calm"}" style="${pos}" ` +
        `data-sw-chart-row="${esc(JSON.stringify([r.function, r.point]))}" title="${esc(tip)}" data-tip="help"></span>`;
    }
    const line = refLine ? `<path class="sw-ch-refline" d="M0 ${Y(ref.time_us)}H${W}" ` +
      `vector-effect="non-scaling-stroke" data-sw-chart-ref="line"/>` : "";
    const lineLbl = refLine ? `<span class="sw-ch-reflbl" style="top:${Y(ref.time_us)}px">` +
      `reference ${esc(o.rowText(ref))}, ${esc(o.refLabel)} · ${esc(o.fmtUs(ref.time_us))} µs</span>` : "";
    const svg = `<svg class="sw-ch-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="height:${H}px" ` +
      `role="img" aria-label="Each row's time against ${esc(o.axisName(axis.key))}">${line}${lines}</svg>`;

    // every value's label under the plot; wire() hides those that would overlap the one before, by measured width
    const xs = axis.values.map((v, i) => `<span class="sw-ch-x" style="left:${(X(i) / W * 100).toFixed(2)}%">` +
      `${esc(o.valueText(v))}</span>`).join("");
    const legend = (kernels.length > 1 ? kernels.map((fn, k) => `<span class="sw-ch-key"><i class="sw-ch-sw ` +
      `sw-ch-s${k % 4}"></i>${esc(o.kernelText(fn))}</span>`).join("") : "") +
      (rings ? `<span class="sw-ch-key"><i class="sw-ch-sw sw-ch-ring"></i>the reference</span>` : "") +
      (refLine ? `<span class="sw-ch-key"><i class="sw-ch-sw sw-ch-dash"></i>the reference, ${esc(o.refLabel)}</span>`
        : "");
    const notes = [
      joined ? "" : `Points of one kernel that share a value of ${o.axisName(axis.key)} differ on another axis, so ` +
        "they are not joined by a line.",
      ref && !o.refHere && !refLine ? "The reference row has no time, so it is not drawn." : "",
      drawn.length ? "" : "No loaded row has a time to draw.",
    ].filter(Boolean).map((t) => `<div class="sw-ch-note">${esc(t)}</div>`).join("");
    return `<section class="sw-chart" aria-label="Time against ${esc(o.axisName(axis.key))}">${head}` +
      `<div class="sw-ch-plot"><div class="sw-ch-y"><span>${esc(o.fmtUs(hi))} µs</span>` +
      `<span>${esc(o.fmtUs(lo))} µs</span></div><div class="sw-ch-area">${lineLbl}${svg}${rings}${dots}` +
      `<div class="sw-ch-xaxis">${xs}</div></div></div>` +
      (legend ? `<div class="sw-ch-legend">${legend}</div>` : "") + notes + leftHtml + `</section>`;
  }

  // Each kernel's line moved sideways by its points' dodge, in the plot's units at the width it is drawn at.
  function dodgeLines(area) {
    const svg = area.querySelector(".sw-ch-svg");
    const width = svg ? svg.getBoundingClientRect().width : 0;
    if (!width) return;
    for (const p of svg.querySelectorAll("path[data-sw-dodge]"))
      p.setAttribute("transform", `translate(${(Number(p.dataset.swDodge) * W / width).toFixed(3)} 0)`);
  }

  // The value labels thinned by their measured widths: the first is always shown, the last too when it clears the
  // first, and each other one when it clears the one shown before it and the last. A hidden label keeps its box
  // (visibility), so a later width measures every label again.
  function thinLabels(area) {
    const labels = [...area.querySelectorAll(".sw-ch-x")];
    const boxes = labels.map((el) => el.getBoundingClientRect());
    if (!boxes.length || !boxes[0].width) return;
    const clear = (a, b) => b.left >= a.right + X_LABEL_GAP_PX;
    const last = boxes.length - 1;
    const lastShown = last > 0 && clear(boxes[0], boxes[last]);
    let before = boxes[0];
    labels.forEach((el, i) => {
      const on = i === 0 || (i === last ? lastShown
        : clear(before, boxes[i]) && (!lastShown || clear(boxes[i], boxes[last])));
      el.classList.toggle("sw-ch-x-off", !on);
      if (on) before = boxes[i];
    });
  }

  // The chart on the page whose width is watched; a chart painted again replaces it.
  let WATCH = null;

  /** The chart under `host` once it is on the page: the axis picker calls onAxis(key) when a person picks another
   *  axis, and the chart is laid out for its width now and whenever that width changes (a chart in a hidden tab
   *  measures nothing, and is laid out once it shows). */
  function wire(host, onAxis) {
    const sel = host && host.querySelector("select[data-sw-chart-axis]");
    if (sel) sel.onchange = () => onAxis(sel.value);
    if (WATCH) { WATCH.disconnect(); WATCH = null; }
    const area = host && host.querySelector(".sw-chart .sw-ch-area");
    if (!area) return;
    const layout = () => { dodgeLines(area); thinLabels(area); };
    layout();
    if (window.ResizeObserver) { WATCH = new ResizeObserver(layout); WATCH.observe(area); }
  }

  window.KSweepChart = { offered, axesOf, html, wire };
})();
