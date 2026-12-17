// The Execution pane's Timing tab: a run's GPU-event timing, its speed of light (SOL) and the settings for the next
// measurement. outputpane.js binds the shared helpers and state and calls these functions; the Overview card shares
// solHtml and solConfig so its SOL line reads the same. Nothing here re-derives a statistic: every number is
// kernelbox's benchmark block, or arithmetic the SOL setup states.
(function () {
  "use strict";
  const ResultGpu = globalThis.ResultGpu || (typeof module === "object" && module.exports
    ? require("./resultgpu.js") : window.ResultGpu);
  const KElapsed = typeof module === "object" && module.exports ? require("./elapsed.js") : window.KElapsed;
  let esc, fmtNum, fmtUs, sideNames, tabEl, CUR, pairTiming, lookTag, timingView, resultsHeld, paintTabs,
      otherBuildChip, goToHtml, timingOther;
  // powercard.js, each card's power summary and the Power & clocks card: the page loads it first, node requires it
  // beside this file, and a copy of this file elsewhere (a test's mutant) has none, so it draws no power rather than
  // failing to load
  let pcMod;
  const PC = () => {
    if (pcMod === undefined) {
      pcMod = (typeof window !== "undefined" && window.PowerCard) || null;
      if (!pcMod && typeof require === "function") {
        try { pcMod = require("./powercard.js"); } catch (e) { pcMod = null; }
      }
    }
    return pcMod;
  };
  // launchtimes.js, the Launch times card, loaded the same way
  let ltMod;
  const LT = () => {
    if (ltMod === undefined) {
      ltMod = (typeof window !== "undefined" && window.KLaunchTimes) || null;
      if (!ltMod && typeof require === "function") {
        try { ltMod = require("./launchtimes.js"); } catch (e) { ltMod = null; }
      }
    }
    return ltMod;
  };
  // the plan on screen asks for every launch's time (bench.launch_times), which a Compare does not draw
  const launchTimesAsked = () => {
    const LP = typeof window !== "undefined" ? window.LaunchPanel : null;
    const p = LP && typeof LP.plan === "function" ? LP.plan() : null;
    return !!(p && p.resolved && p.resolved.bench_table && p.resolved.bench_table.launch_times === true);
  };
  const launchTimesOf = (r) => (r && r.timing && r.timing.launch_times && typeof r.timing.launch_times === "object"
    ? r.timing.launch_times : null);
  function bind(helpers) {
    ({ esc, fmtNum, fmtUs, sideNames, tabEl, CUR, pairTiming, lookTag, timingView, resultsHeld, paintTabs,
       otherBuildChip, goToHtml, timingOther } = helpers);
    if (PC()) PC().bind({ esc, fmtUs, l2Label });
  }
  const num = (v) => typeof v === "number" && Number.isFinite(v);
  // A phased block (design §8): its time per launch is back to back with the L2 carried over, over intervals of
  // one run, never a full-clean time.
  const phasedOf = (b) => !!(b && b.phased && typeof b.phased === "object");
  const powerOf = (r) => (r && r.timing && r.timing.power && typeof r.timing.power === "object" ? r.timing.power : null);
  // a Compare's two sides as powercard.js reads them (only the reply keys matter to drawsCard)
  const CMP_SIDES = [["", "original", ""], ["", "patched", ""]];

  function l2Label(b) {
    if (b.l2_start === "warm") return "warm L2 (untimed launch before each sample)";
    return ({ read: "read sweep", none: "none", memset: "memset", memset_read: "memset then read" })[b.l2_mode] ||
      (b.l2_flush === false ? "no scrub" : b.l2_read_only ? "read-only scrub" : b.l2_dirty ? "dirty scrub"
        : "memset + read scrub (legacy)");
  }
  // a phased side pooled over its ABBA rounds (iters counts the rounds), not one phased run
  const pooledOf = (b) => phasedOf(b) && num(b.iters) && b.iters > 1;
  // a spread below a microsecond keeps three significant digits, where fmtUs's two decimals would read 0.00
  const fineUs = (us) => (num(us) && us > 0 && us < 1 ? Number(us.toPrecision(3)) + " µs" : fmtUs(us));
  function usParts(us) {
    const s = fmtUs(us), i = s.lastIndexOf(" ");
    return i < 0 ? [s, ""] : [s.slice(0, i), s.slice(i + 1)];
  }
  const pct1 = (p) => (p >= 0 ? "+" : "−") + Math.abs(p).toFixed(1) + " %";
  // The cut points are a reading aid, not a statistic: under 2 % medians a few percent apart differ; over 5 % only a large gap does.
  function steadiness(cv) {
    if (!num(cv)) return null;
    const p = cv * 100;
    const word = p <= 2 ? "steady" : p <= 5 ? "some noise" : "noisy";
    const cls = p <= 2 ? "tm-good" : p <= 5 ? "tm-fair" : "tm-poor";
    return { word, cls, text: word + " · CV " + p.toFixed(1) + " %" };
  }

  // A phase-dithered block's per-sample spread is mostly the dither's own (Atlas 4 D8), so what it shows of the
  // kernel is its mean and that mean's 95 % interval, drawn as the box; an undithered block as it came.
  // Its interval is the absolute one (the reference's error included): the block's own mean_ci95 leaves that out
  // because two sides of one dispatch share the reference.
  // A block the serve subtracted the dither from holds a mean per launch (dither.basis "median" only when its guard fell
  // back to medians), dithered or not.
  function meanOf(b) {
    return !!b && (b.dithered === true || (!!b.dither && typeof b.dither === "object" && b.dither.basis !== "median"));
  }
  function shownOf(b) {
    if (!b || b.dithered !== true) return b;
    const d = b.dither || {};
    const abs = num(d.absolute_ci95_us) ? d.absolute_ci95_us
      : num(b.mean_ci95_us) ? Math.hypot(b.mean_ci95_us, num(d.reference_ci95_us) ? d.reference_ci95_us : 0) : null;
    const ci = abs !== null && num(b.mean_us) ? abs : null;
    return { median_us: b.median_us, mean_us: b.mean_us, mean_ci95_us: ci, iters: b.iters, dithered: true,
             ...(ci !== null ? { p25_us: b.mean_us - ci, p75_us: b.mean_us + ci } : {}) };
  }
  // Whiskers min..max, box p25..p75 (none on older results), median bold, mean thin; drawn in a 0..1000 box beside HTML numbers.
  function axisOf(bs) {
    const vs = [];
    bs.map(shownOf).forEach((b) => ["min_us", "max_us", "median_us", "p25_us", "p75_us"].forEach((k) => { if (num(b[k])) vs.push(b[k]); }));
    if (!vs.length) return null;
    // The axis ends are the extremes, so the labels under them are exact.
    const min = Math.min(...vs), max = Math.max(...vs);
    return max > min ? { lo: min, hi: max, min, max } : { lo: min - 0.5, hi: max + 0.5, min, max };
  }
  function spreadSvg(b, axis) {
    b = shownOf(b);
    const x = (v) => ((v - axis.lo) / (axis.hi - axis.lo) * 1000).toFixed(1);
    const line = (v, cls, y0, y1) => num(v) ? `<line class="${cls}" x1="${x(v)}" x2="${x(v)}" y1="${y0}" y2="${y1}" vector-effect="non-scaling-stroke"/>` : "";
    const lo = num(b.min_us) ? b.min_us : b.median_us, hi = num(b.max_us) ? b.max_us : b.median_us;
    const box = num(b.p25_us) && num(b.p75_us)
      ? `<rect class="tm-box" x="${x(b.p25_us)}" y="4" width="${Math.max(0.5, x(b.p75_us) - x(b.p25_us)).toFixed(1)}" height="16" rx="2"/>` : "";
    return `<svg class="tm-spread" viewBox="0 0 1000 24" preserveAspectRatio="none" aria-hidden="true">` +
      `<line class="tm-whisk" x1="${x(lo)}" x2="${x(hi)}" y1="12" y2="12" vector-effect="non-scaling-stroke"/>` +
      line(lo, "tm-whisk", 7, 17) + line(hi, "tm-whisk", 7, 17) + box +
      line(b.mean_us, "tm-mean", 2, 22) + line(b.median_us, "tm-med", 1, 23) + `</svg>`;
  }
  // `iters` false: the card's head already says how many runs were timed (singleCardHtml's subLine).
  function statsHtml(b, iters) {
    const cell = (k, v, tip) => `<div${tip ? ` title="${esc(tip)}"` : ""}><dt>${k}</dt><dd>${v}</dd></div>`;
    const cells = [];
    // one phased run is one observation (design §8.2): its mean has no confidence interval to show; a side pooled
    // over rounds has one, over its rounds
    // a dithered block shows its mean and its interval only (shownOf)
    const dith = b.dithered === true;
    b = shownOf(b);
    const ci = num(b.mean_ci95_us) && (!phasedOf(b) || pooledOf(b));
    if (num(b.mean_us)) cells.push(cell("mean", esc(fmtUs(b.mean_us)) +
      (ci ? ` <span class="tm-dim tm-ci">± ${esc(fineUs(b.mean_ci95_us))}</span>` : ""),
      ci ? "± the 95 % confidence interval of the mean" + (phasedOf(b) ? `, over the ${b.iters} rounds` : "") +
        (dith ? ", the dither reference's error included" : "")
        : phasedOf(b) ? "the measured phase's GPU time over its launches" : ""));
    if (!dith && num(b.p25_us) && num(b.p75_us)) {
      const [lo, lu] = usParts(b.p25_us), [hi, hu] = usParts(b.p75_us);
      cells.push(cell("middle half", esc(lu === hu ? lo : lo + " " + lu) + "–" + esc(hi + " " + hu),
        phasedOf(b) ? "p25 to p75 of the intervals' time per launch" : "p25 to p75: half of the timed runs fall here"));
    }
    if (num(b.iqr_us)) cells.push(cell("IQR", esc(fmtUs(b.iqr_us))));
    // one phased run is one observation, so its own variance is 0 by definition (design §8.2): the spread it has is
    // its intervals', which the serve gives as their CV. A side pooled over rounds has the rounds' spread.
    const sd = phasedOf(b) && !pooledOf(b) && num(b.cv) && num(b.mean_us) ? b.cv * b.mean_us : b.stddev_us;
    if (num(sd)) cells.push(cell("std dev", esc(fineUs(sd)), !phasedOf(b) ? ""
      : pooledOf(b) ? `the spread of the ${b.iters} rounds' times per launch, each round one phased run`
      : "the intervals' standard deviation (their CV times the mean); the run is one observation, so its own " +
        "variance is 0 by definition"));
    if (num(b.min_us)) cells.push(cell("min", esc(fmtUs(b.min_us))));
    if (num(b.max_us)) cells.push(cell("max", esc(fmtUs(b.max_us))));
    if (iters !== false && num(b.iters)) cells.push(cell("timed runs", esc(String(b.iters))));
    // GPU events bracket the kernel; the wall clock brackets the whole dispatch.
    if (num(b.wall_median_us)) {
      const wb = [];
      if (num(b.wall_iqr_us)) wb.push("IQR " + fmtUs(b.wall_iqr_us));
      if (num(b.wall_cv)) wb.push("CV " + (b.wall_cv * 100).toFixed(1) + "%");
      if (num(b.wall_min_us) && num(b.wall_max_us)) wb.push("min " + fmtUs(b.wall_min_us) + " · max " + fmtUs(b.wall_max_us));
      cells.push(cell("wall median", esc(fmtUs(b.wall_median_us)) + (wb.length ? ` <span class="tm-dim">${esc(wb.join(" · "))}</span>` : ""),
        "Wall time includes launch overhead; GPU time measures the kernel."));
    }
    return cells.length ? `<dl class="tm-stats">${cells.join("")}</dl>` : "";
  }

  // A real change is three standard errors of the medians' difference (a median's SE ~ 1.2533·σ/√n), never under the
  // floor; without run counts, twice the larger CV. The floor is 1 % within one compare dispatch, 2 % across runs whose
  // clocks and heat drift. A change inside the noise is not coloured.
  const SAME_DISPATCH = 1, ACROSS_RUNS = 2;
  // An unknown spread (an older history entry) makes the rule the cautious one.
  function noiseOf(floor, ...sides) {
    const ok = sides.filter((s) => s && num(s.cv));
    if (!ok.length) return floor;
    let pct;
    if (ok.length === sides.length && ok.every((s) => num(s.iters) && s.iters > 1)) {
      const v = ok.reduce((a, s) => a + (1.2533 * s.cv) ** 2 / s.iters, 0) * (ok.length === 1 ? 2 : 1);
      pct = 3 * 100 * Math.sqrt(v);
    } else pct = 2 * 100 * Math.max(...ok.map((s) => s.cv));
    return Math.max(floor, pct);
  }
  const verdictOf = (p, noise) => Math.abs(p) < noise ? "" : p < 0 ? "rc-ok" : "rc-stale";
  // The server's verdict first (serve/timing_verdict.py: kbox's paired_verdict for a compare), so the agent and this pane
  // read one answer; the local rules serve an older serve, and tests/test_timing_verdict.py holds noiseOf to the server.
  const clsOfCall = (call) => call === "FASTER" ? "rc-ok" : call === "SLOWER" ? "rc-stale" : "";
  const serverCompare = (r) => {
    const t = r && r.timing && r.timing.compare;
    return t && typeof t.call === "string" ? t : null;
  };
  function changeClass(before, after, b0, b1, sv) {
    if (sv && typeof sv.call === "string") return sv.discounted ? "" : clsOfCall(sv.call);
    if (!(before > 0) || !(after > 0)) return "";
    return verdictOf((after / before - 1) * 100, noiseOf(SAME_DISPATCH, b0, b1));
  }
  // null when the reply has none to give; undefined from an older serve, where the browser's own history applies.
  function serverPrev(r) {
    const t = r && r.timing;
    if (!t || !Object.prototype.hasOwnProperty.call(t, "prev")) return undefined;
    const s = t.prev;
    if (!s || !(s.median_us > 0)) return null;
    const g = t.gpu || {};
    return { t: typeof s.t === "number" ? s.t * 1000 : null, median_us: s.median_us, id: s.run_id || null,
             gpu: g.name || null, gpu_type: g.gpu_type || (r.run || {}).gpu_type || r.gpu_type || ((r.execution || {}).gpu || {}).gpu_type_requested, uuid: g.uuid || null, server: s };
  }
  // Another device is another GPU, even of the same model.
  const gpuOf = (r) => {
    const g = ((r && r.execution) || {}).gpu || {};
    return { name: g.device_name || null, uuid: g.uuid || null, fixed: g.clocks_fixed || null };
  };
  // The clocks the host fixed (execution.gpu.clocks_fixed): "SM 2400 MHz", or "SM 1500-2100 MHz" for a range.
  const fixedPart = (rng, label) => rng && Number.isInteger(rng.min) && Number.isInteger(rng.max)
    ? `${label} ${rng.min === rng.max ? rng.min : rng.min + "-" + rng.max} MHz` : "";
  // a quiet pill beside the steadiness one: the subline is already a full line in a narrow pane
  function fixedClocksHtml(f) {
    if (!f) return "";
    const sm = fixedPart(f.sm_mhz, "SM"), all = [sm, fixedPart(f.memory_mhz, "memory")].filter(Boolean).join(", ");
    const tip = "Clocks fixed: " + all + (f.held === false ? ". NVML did not confirm them after this run." : "");
    // "fixed?" when NVML did not confirm them: the run may not have run at these clocks
    return all ? `<span class="tm-pill tm-clocks" title="${esc(tip)}">clocks fixed${f.held === false ? "?" : ""}` +
      (sm ? ` · ${esc(sm)}` : "") + `</span>` : "";
  }
  // "unknown" when the runs share no field to compare; unknown is no baseline either.
  const gpuDiff = (prev, g) => {
    if (!prev) return "";
    if (prev.uuid && g.uuid) return prev.uuid === g.uuid ? "" : "other";
    if (prev.gpu && g.name) return prev.gpu === g.name ? "" : "other";
    return (prev.uuid || prev.gpu || g.uuid || g.name) ? "unknown" : "";
  };
  const otherGpu = (prev, g) => gpuDiff(prev, g) !== "";
  // A server previous run is a baseline only when the server gave it a call.
  const prevOnThisGpu = (prev, r) => (prev && (prev.server ? prev.server.call != null
    : !otherGpu(prev, gpuOf(r))) ? prev : null);
  const prevNoise = (prev, b) => prev && prev.server && typeof prev.server.noise_pct === "number"
    ? prev.server.noise_pct : noiseOf(ACROSS_RUNS, b, { cv: prev && prev.cv, iters: prev && prev.iters });
  // Only on the same GPU: a median from another GPU is not this kernel's.
  function prevOf(prev, median, b, r) {
    if (!prev || !(median > 0) || !(prev.median_us > 0)) return null;
    const s = prev.server;
    if (s) {
      const other = s.call ? "" : s.gpu || (s.inputs === "unknown" ? "inputs" : s.launch_differs ? "launch"
        : s.dither_differs ? "timer" : "unknown");
      return { p: typeof s.delta_pct === "number" ? s.delta_pct : (median / prev.median_us - 1) * 100,
               noise: prevNoise(prev, b), other, cls: s.discounted ? "" : clsOfCall(s.call), why: s.why || "",
               inconclusive: s.call === "INCONCLUSIVE" };
    }
    const p = (median / prev.median_us - 1) * 100;
    const other = gpuDiff(prev, gpuOf(r));
    const noise = prevNoise(prev, b);
    return { p, noise, other, cls: other ? "" : verdictOf(p, noise) };
  }
  function prevClass(prev, median, b, r) {
    const d = prevOf(prev, median, b, r);
    return d ? d.cls : "";
  }
  function prevDelta(prev, median, b, r) {
    const d = prevOf(prev, median, b, r);
    if (!d) return "";
    const when = prev.t != null ? new Date(prev.t).toLocaleTimeString() : "?";
    if (d.inconclusive)
      // A withheld round made no call: never "within the noise".
      return `<span class="tm-delta tm-same" title="${esc(d.why || "no call")}">? no call vs previous run` +
        `<span class="tm-dim"> ${esc(d.why || "")}</span></span>`;
    const tip = (prev.server ? `The last run of the same kernel, mode and L2 policy on this GPU: `
      : `The last run of the same kernel, mode and L2 policy in this browser: `) +
      `${fmtUs(prev.median_us)} at ${when}` + (prev.id ? ` (${prev.id})` : "") + (prev.gpu ? `, ${ResultGpu.name(prev.gpu_type, prev.gpu)}` : "") +
      (d.other === "other" ? ". It ran on another GPU: no comparison."
        : d.other === "launch" || d.other === "inputs" || d.other === "timer"
          ? `. ${d.why || "It had another launch"}: no comparison.`
        : d.other ? ". The two runs' GPUs cannot be matched: no comparison."
        : d.cls ? "" : `. Within the noise (${d.noise.toFixed(1)} %): not a real change.`);
    const cls = d.cls === "rc-ok" ? "tm-better" : d.cls === "rc-stale" ? "tm-worse" : "tm-same";
    const mark = d.other ? "≠" : !d.cls ? "≈" : d.p < 0 ? "▼" : "▲";
    return `<span class="tm-delta ${cls}" title="${esc(tip)}">${mark} ` +
      (d.other === "other" ? "previous run was on another GPU"
        : d.other === "launch" ? "previous run had another launch"
        : d.other === "inputs" ? "previous run's inputs are unknown"
        : d.other === "timer" ? "previous run was timed differently" : d.other ? "previous run's GPU can't be matched"
        : `${esc(pct1(d.p))} vs previous run`) +
      `<span class="tm-dim"> ${esc(fmtUs(prev.median_us))}</span></span>`;
  }
  // Name the frame, as ncu does, or two numbers from different frames read as two measurements.
  // The tab names the GPU once on its face (timingHtml says where); this line always keeps it on hover.
  function subLine(b, r, c) {
    const m = phasedOf(b) ? (b.phased.measured || {}) : null;
    const head = m ? esc("median of " + (num(m.intervals) ? Number(m.intervals).toLocaleString("en-US") + " " : "") +
                         "intervals' time per launch (GPU events, back to back, L2 carried over)")
      : esc((meanOf(b) ? "mean of " : "median of ") + (num(b.iters) ? Number(b.iters).toLocaleString("en-US") + " " : "") +
            "timed launches (GPU events, L2: " + l2Label(b) + ")");
    const g = ResultGpu.of(r);
    const tick = tickHtml(b, r);
    if (!g) return head + tick;
    const face = c && c.solNames ? "" : `<span class="tm-gpu"${c && c.gpuSaid ? ` data-said="${esc(c.gpuSaid)}"` : ""}> · ${esc(g)}</span>`;
    return `<span title="${esc("Timed on " + g)}">${head}${face}</span>${tick}`;
  }
  // Whether the time resolves below the GPU's timer tick (the serve's phase dither, Atlas 4 D8), or
  // sits on the tick and why: two times are comparable to a fraction of a tick only when both say dithered.
  function tickHtml(b, r) {
    const why = ((r && r.timing) || {}).on_the_tick;
    if (b && b.dithered === true)
      return `<span class="tm-dim" title="${esc("A short spin runs first in each timed launch, so its end lands across " +
        "the GPU's timer ticks and the mean resolves below one tick; the spin, timed alone, is subtracted")}"> · phase-dithered</span>`;
    return why ? `<span class="tm-dim" title="${esc("This time sits on the GPU's timer tick (about 2 us): " + why)}"> · on the timer tick</span>` : "";
  }
  function singleCardHtml(r, c) {
    const b = r.benchmark;
    const [n, unit] = usParts(b.median_us);
    // a phase-dithered spread is mostly the dither's own (by design), so its CV says nothing of the kernel
    const st = b.dithered === true ? null : steadiness(b.cv);
    const axis = axisOf([b]);
    // The number shares its head's line, and a spread of one value (a lone tick) is not drawn, so the card
    // wastes no vertical space.
    return `<section class="tm-card tm-time" aria-label="Kernel time">` +
      `<div class="tm-h"><b>Kernel time</b>` +
      `<div class="tm-hero"><span class="tm-big">${esc(n)}</span><span class="tm-unit">${esc(unit)}</span>` +
      `<span class="tm-lbl">${meanOf(b) ? "mean" : "median"}</span>` + prevDelta(c.prev, b.median_us, b, r) +
      (st ? `<span class="tm-pill ${st.cls}" title="How steady the timed runs were: the spread (CV) over the mean. ` +
            `Read the median; the CV says how far to trust it.">${esc(st.text)}</span>` : "") +
      fixedClocksHtml(gpuOf(r).fixed) + `</div>` +
      `<span class="tm-sub">${subLine(b, r, c)}</span></div>` +
      (axis && axis.max > axis.min ? `<div class="tm-spreadrow" title="${b.dithered === true
        ? "The mean per launch, its 95 % confidence interval boxed (a dithered run's spread is the dither's)"
        : "Every timed run: min to max, the middle half boxed, the median bold, the mean thin"}">` +
        spreadSvg(b, axis) + `</div>` + (b.dithered !== true && num(b.min_us) && num(b.max_us)
          ? `<div class="tm-axis"><span>${esc(fmtUs(b.min_us))}</span><span>${esc(fmtUs(b.max_us))}</span></div>` : "") : "") +
      statsHtml(b, false) + (PC() && powerOf(r) ? PC().summaryHtml(powerOf(r), b) : "") + `</section>`;
  }
  function compareCardHtml(r, c) {
    // a Compare judged on every launch shows each side's mean over every launch, the numbers its call is about
    const scv = serverCompare(r), om = scv && ["FASTER", "SLOWER", "PARITY"].includes(scv.call) && scv.own_launches
      ? scv.own_launches.mean_us : null;
    const everyLaunch = (b, us) => (b && om && num(om.a) && num(om.b)
      ? Object.assign({}, b, { mean_us: us, dither: Object.assign({}, b.dither || {}, { basis: "mean" }) }) : b);
    const b0 = everyLaunch((r.original || {}).benchmark, om && om.a), b1 = everyLaunch((r.patched || {}).benchmark, om && om.b);
    const sn = sideNames(r, c);
    const sides = [[sn.a, b0], [sn.b, b1]].filter(([, b]) => b && num(b.median_us));
    const axis = axisOf(sides.map(([, b]) => b));
    let verdict = "";
    if (b0 && b1 && b0.median_us > 0 && b1.median_us > 0) {
      // kbox's paired_verdict (mean per launch against the summed ci95, floored at the timer step), else the older median rule.
      const sv = serverCompare(r);
      const p = sv && typeof sv.delta_pct === "number" ? sv.delta_pct : (b1.median_us / b0.median_us - 1) * 100;
      const noise = sv ? (typeof sv.noise_pct === "number" ? sv.noise_pct : 0) : noiseOf(SAME_DISPATCH, b0, b1);
      // an item that named no chip leaves one board unproven (same_gpu null), and the tip says so
      const board = sv && sv.same_gpu === null ? " (that it ran on one GPU is unproven)" : " on the same GPU";
      // a side 1 faster only while its own slow launches are left out of its mean is no win (same_dispatch); the
      // charge explains a PARITY only, never a call a hold replaced
      const charge = sv && sv.call === "PARITY" && num(sv.tail_charge_us) && sv.tail_charge_us > 0
        ? `; ${sn.b} is faster only while ${fineUs(sv.tail_charge_us)} of slow launches of its own are left out of its ` +
          "mean, so it is not called faster" : "";
      // a side slow on launches of its own in nearly every round is judged with them (same_dispatch)
      const ol = sv && ["FASTER", "SLOWER", "PARITY"].includes(sv.call) ? sv.own_launches : null;
      const own = ol && (ol.side === "a" || ol.side === "b")
        ? `; ${ol.side === "a" ? sn.a : sn.b} is slow on launches of its own (the fence cut them in ${ol.rounds} of ` +
          `${ol.of} rounds, ${ol.side === "a" ? sn.b : sn.a}'s in ${ol.other_rounds}), so every launch counts` : "";
      const tip = sv ? "mean per launch vs mean per launch, both sides timed in the SAME dispatch" + board + ": " +
        sv.call + charge + own
        : "median vs median, both sides timed in the SAME dispatch on the same GPU";
      if (sv && sv.discounted)
        verdict = `<div class="tm-verdict tm-same" title="${esc(tip)}"><span class="tm-big">✗</span><span class="tm-lbl">` +
          `${esc(pct1(p))} (${esc(sv.call)}), but no win: ${esc(sv.discounted)}</span></div>`;
      else if (sv && sv.call === "INCONCLUSIVE")
        verdict = `<div class="tm-verdict tm-same" title="${esc(tip)}"><span class="tm-big">?</span><span class="tm-lbl">` +
          `no verdict for <b>${esc(sn.b)}</b> vs <b>${esc(sn.a)}</b> (${esc(pct1(p))}): ` +
          `${esc(sv.why || sv.inconclusive || "no noise estimate")}</span></div>`;
      else if (sv ? sv.call !== "FASTER" && sv.call !== "SLOWER" : Math.abs(p) < noise)
        verdict = `<div class="tm-verdict tm-same" title="${esc(tip)}"><span class="tm-big">≈</span><span class="tm-lbl">` +
          `<b>${esc(sn.b)}</b> and <b>${esc(sn.a)}</b> take the same time: ${esc(pct1(p))}, ` +
          (charge ? "but not faster once its own slow launches are counted"
            : `inside the noise (${esc(noise.toFixed(1))} %)` + (own ? ", every launch counted" : "")) +
          `</span></div>`;
      else {
        const faster = p < 0;
        verdict = `<div class="tm-verdict ${faster ? "tm-better" : "tm-worse"}" title="${esc(tip)}">` +
          `<span class="tm-big">${esc(Math.abs(p).toFixed(1))}%</span><span class="tm-lbl">` +
          `<b>${esc(sn.b)}</b> is ${faster ? "faster" : "slower"} than <b>${esc(sn.a)}</b>` +
          (own ? `<span class="tm-dim"> · every launch counted</span>` : "") + `</span></div>`;
      }
    }
    const rows = sides.map(([label, b]) => {
      // a dithered side's spread is mostly the dither's own, so it says nothing of the kernel's steadiness, and its
      // estimate is the mean
      const dith = b.dithered === true, mean = meanOf(b) && num(b.mean_us);
      const st = dith ? null : steadiness(b.cv);
      return `<div class="tm-cmprow"><span class="tm-cmpname">${esc(label)}</span>` +
        `<span class="tm-cmpval"><b>${esc(fmtUs(mean ? b.mean_us : b.median_us))}</b> ` +
        `<span class="tm-dim">${mean ? "mean" : "median"}</span></span>` +
        (axis ? `<span class="tm-spreadrow">${spreadSvg(b, axis)}</span>` : "<span></span>") +
        (st ? `<span class="tm-pill ${st.cls}">${esc(st.text)}</span>` : "<span></span>") + `</div>`;
    }).join("");
    const b = b1 || b0 || {};
    return `<section class="tm-card tm-time" aria-label="Kernel time">` +
      `<div class="tm-h"><b>Kernel time</b><span class="tm-sub">${subLine(b, r, c)}</span></div>` +
      verdict + (gpuOf(r).fixed ? `<div class="tm-clocksrow">${fixedClocksHtml(gpuOf(r).fixed)}</div>` : "") +
      `<div class="tm-cmp">${rows}` +
      (axis ? `<span></span><span></span><div class="tm-axis"><span>${esc(fmtUs(axis.min))}</span>` +
        `<span>${esc(fmtUs(axis.max))}</span></div><span></span>` : "") + `</div>` +
      (PC() && powerOf(r) ? PC().sidesHtml([
        { who: sn.a, cls: "tm-vs-a", p: powerOf(r).original, phased: phasedOf(b0) },
        { who: sn.b, cls: "tm-vs-b", p: powerOf(r).patched, phased: phasedOf(b1) }]) : "") +
      // the sides' clock and thermal caveats sit beside the Power & clocks card's overlay; with no such card, here
      (PC() && !PC().drawsCard(r, { sides: CMP_SIDES }) && PC().caveatsHtml(serverCompare(r))
        ? `<div class="tm-pw-cavrow">${PC().caveatsHtml(serverCompare(r))}</div>` : "") +
      (b1 && c.prev ? `<div class="tm-hero tm-hero-small"><span class="tm-lbl">${esc(sn.b)}</span>` +
        prevDelta(c.prev, b1.median_us, b1, r) + `</div>` : "") +
      sides.map(([label, sb]) => `<details class="tm-more"><summary>${esc(label)}: every number</summary>${statsHtml(sb)}</details>`).join("") +
      `</section>`;
  }

  // Display-only conversion. "work": bytes and flops against the GPU's peaks, the ideal time the larger (the bound
  // resource). "time": an ideal time and the performance at 100 % (older setups).
  const SOL_KEYS = ["enabled", "mode", "timeUs", "peak", "unit", "overheadUs", "bytesMB", "gflop", "bwGBs", "tflops",
                    "achievablePct", "workloads", "overrides"];
  const SOL_RESOURCES = [
    { key: "dram", label: "DRAM", unit: "GB/s", peak: "dram_gbps", units: { B: 1, KB: 1e3, MB: 1e6, GB: 1e9 } },
    { key: "fp32", label: "FP32", unit: "TFLOPS", peak: "fp32", units: { FLOP: 1, KFLOP: 1e3, MFLOP: 1e6, GFLOP: 1e9, TFLOP: 1e12 } },
    { key: "bf16", label: "BF16 Tensor", unit: "TFLOPS", peak: "bf16_tc", units: { FLOP: 1, KFLOP: 1e3, MFLOP: 1e6, GFLOP: 1e9, TFLOP: 1e12 } }
  ];
  function solConfig(run) {
    const c = Object.fromEntries(SOL_KEYS.map((k) => [k, KSettings.get("output.sol." + k)]));
    // An existing explicit setup keeps its interpretation.
    if (c.mode === "" && !["timeUs", "peak", "bytesMB", "gflop", "bwGBs", "tflops"].some(key => Number(c[key]) > 0)) c.mode = "auto";
    return run ? solResolve(c, run) : c;
  }
  function solMode(c) {
    if (c.mode === "time" || c.mode === "work" || c.mode === "auto") return c.mode;
    return Number(c.timeUs) > 0 && Number(c.peak) > 0 ? "time" : "work";
  }
  function launchOf(r) {
    return r && (r.launch || (r.run || {}).launch || (r.patched || {}).launch || (r.execution || {}).launch) || null;
  }
  function launchedThreads(r) {
    const launch = launchOf(r);
    if (!launch) return null;
    let n = 1;
    for (const key of ["grid", "block"]) {
      const dims = launch[key];
      if (!Array.isArray(dims) || dims.length < 1 || dims.length > 3) return null;
      for (const v of dims) {
        if (!Number.isSafeInteger(v) || v <= 0 || !Number.isSafeInteger(n * v)) return null;
        n *= v;
      }
    }
    return n;
  }
  // A run's buffer counts and scalar values, which a workload is kept under (solSubject), or {} when not recorded.
  // Buffer labels and roles are absent from the ledger and must not split one workload (timing_verdict.launch_key).
  // Params' buffer counts and scalar values in order, other kinds (a tensor map, raw parameter bytes) left out.
  const argsOfParams = (params) => ({ counts: params.filter(p => p && p.kind === "buffer").map(p => p.count),
                                      scalars: params.filter(p => p && p.kind === "scalar").map(p => p.value) });
  function launchArgsOf(v) {
    const params = v.params || (v.patched || {}).params, launch = launchOf(v);
    if (Array.isArray(params) && params.every(p => p && ["buffer", "scalar"].includes(p.kind)))
      return argsOfParams(params);
    // With a tensor map or raw parameter bytes, the stored row keeps the buffers and scalars alone and never an empty
    // list (timing_verdict.launch_key, and ledger_ops records no sol_args_recorded), so a live run is keyed the same:
    // a workload set on it holds when the page reloads it as a stored row
    if (Array.isArray(params)) {
      const a = argsOfParams(params);
      if (a.counts.length || a.scalars.length) return a;
    }
    if (launch && (Array.isArray(launch.counts) || Array.isArray(launch.scalars)))
      return { counts: launch.counts || [], scalars: launch.scalars || [] };
    return {};
  }
  function solSubject(r) {
    const v = r || {}, ctx = (CUR || {}).runCtx || {};
    const launch = launchOf(v);
    const name = v.name || ctx.name || "", fn = v.function || ctx.fn || "";
    const { counts, scalars } = launchArgsOf(v);
    if (!launch || !Array.isArray(launch.grid) || !Array.isArray(launch.block) || !Array.isArray(counts) || !Array.isArray(scalars) ||
        !counts.every(n => Number.isSafeInteger(n) && n >= 0) ||
        !scalars.every(x => typeof x === "string" || typeof x === "boolean" || typeof x === "number" && Number.isFinite(x))) {
      // Old partial records keep their own setup but never share counts with an unrecorded workload.
      return v.run_id ? JSON.stringify(["sol-record@2", name, fn, v.run_id]) : null;
    }
    // a phased item's launches per sample is its pilot's count, an output that moves with speed and noise (design
    // §8.3), so it never splits a workload
    const vb = v.benchmark || {};
    const lps = launch.launches_per_sample ?? (phasedOf(vb) ? 1 : vb.launches_per_sample) ?? 1;
    return JSON.stringify(["sol-workload@2", name, fn, [launch.grid, launch.block, launch.shmem || 0,
      launch.cluster || null, lps], counts, scalars]);
  }
  // Why a profile's launch `P` ({grid, block, shmem, args}, outputpane_profile.js profileLaunch) is not the run's, or
  // null. A part `P` leaves out is not compared.
  function launchMismatch(run, P) {
    const L = launchOf(run) || {};
    const same = (a, b) => JSON.stringify(a || null) === JSON.stringify(b || null);
    if (P.grid && (!same(L.grid, P.grid) || !same(L.block, P.block) || (L.shmem || 0) !== (P.shmem || 0)))
      return "the timed launch has another grid, block or shared memory";
    // The same grid can move other data (a grid-stride or persistent kernel at a larger n), so the buffers and
    // scalars must agree, read as timing_verdict.launch_key reads them: a live run's params with a tensor map or raw
    // parameter bytes left out, else the stored launch's own. A run that records neither cannot be matched.
    const params = run.params || (run.patched || {}).params;
    const A = Array.isArray(params) ? argsOfParams(params) : launchArgsOf(run);
    if (P.args && !Array.isArray(A.counts)) return "the timed run records no buffer sizes to match";
    if (P.args && (!same(A.counts, P.args.counts) || !same(A.scalars, P.args.scalars)))
      return "the timed launch has other buffer sizes or arguments";
    return null;
  }
  // Whether each timed launch starts from a scrubbed L2 ("cold") or a warm one ("warm"), or null when that is not
  // known: an untimed launch before each sample, no first scrub, no scrub, or a phased block (the L2 carried over) is
  // warm. A chain of launches per sample, or steps run before each launch, starts only its first launch where the
  // scrub left it, so it is neither. A stored Bench ledger row keeps only l2_mode, which a warm start shares with a
  // scrubbed one, so its scrub proves nothing (`stored`). A dirty scrub (full-dirty, l2_mode memset) writes back lines
  // NCU's invalidated caches never hold, so it is not NCU's cold frame either (core/rsi_core/l2_policy.py).
  function l2Frame(b, stored, launch) {
    if (!b || typeof b !== "object") return null;
    const lps = b.launches_per_sample ?? (launch || {}).launches_per_sample;
    // the reply's {steps, when, ...} when a pre-phase ran (bench.pre), a ledger row's count of its steps
    const pre = b.pre_steps || (launch || {}).pre_steps;
    if ((lps != null && lps !== 1) || (Array.isArray(pre) ? pre.length : pre)) return null;
    if (["warm", "none"].includes(b.l2_start) || b.l2_mode === "none" || b.l2_flush === false || phasedOf(b)) return "warm";
    return !stored && b.l2_start !== "full-dirty" && ["read", "memset_read"].includes(b.l2_mode) ? "cold" : null;
  }
  // A value with its objects' keys in order, so two records compare as JSON whatever order their producer wrote, and
  // -0 kept apart from 0 (JSON writes both as 0; the serve's JSON keeps -0.0, and a kernel can branch on its sign).
  const canon = (v) => Array.isArray(v) ? v.map(canon) : v && typeof v === "object"
    ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, canon(v[k])])) : Object.is(v, -0) ? "-0" : v;
  const sameRecord = (a, b) => JSON.stringify(canon(a ?? null)) === JSON.stringify(canon(b ?? null));
  // Whether a profile provably ran the timed run's arguments on the same data, in order. The run's params and the
  // profile's argument record (profile_diff.args_signature) give each buffer's element type and size and each scalar's
  // type and value; the two inputs' resolved fills (input.resolved, one producer) give each buffer's data, pattern,
  // seed, salt, value and draw, and a run's params never carry them. A kernel can do other work on other data at the
  // same sizes, so what cannot be told apart is not the same: raw parameter bytes, a tensor map (a scalar with no
  // type), a seed file, a measured table (its words are measured per chip), a packed buffer (a profile refuses one),
  // an integer past what a page number holds exactly, in a scalar or a fill, a scalar the worker sets at launch, and
  // a chosen input set, whose reseeded salts and NaN and Inf values its record leaves out.
  // lineinfo_split/page_side.py FILLS and plan_eval.py SM_MAP_FILLS: tables the GPU that runs the kernel measures
  const MEASURED_FILLS = new Set(["page_side", "side_hash", "sm_side", "sm_supplemental"]);
  const INTS = new Set(["i32", "u32", "i64", "u64"]);       // launch/args.py: the scalars a launch binding takes
  const exact = (v) => Array.isArray(v) ? v.every(exact) : v && typeof v === "object" ? Object.values(v).every(exact)
    : typeof v !== "number" || !Number.isInteger(v) || Number.isSafeInteger(v);
  function sameArgs(run, got) {
    const params = run.params || (run.patched || {}).params, args = got.args, theirs = got.params;
    if (!Array.isArray(params) || !Array.isArray(args) || params.length !== args.length) return false;
    const fills = ((run.run || {}).input || {}).resolved;
    if (run.input_set || !Array.isArray(fills) || !Array.isArray(got.fills)) return false;
    if (!exact(fills) || !exact(got.fills) || !sameRecord(fills, got.fills)) return false;
    if (fills.some((f) => !f || MEASURED_FILLS.has(f.pattern))) return false;
    // an integer scalar the worker sets at launch (gpu_id, num_gpu) reads 0 in the records, whatever it was: the run's
    // params name it, and a profile's integer 0 counts only where its own params show it unbound (a live profile's
    // reply has them, profile_ops.py "params"; a stored one, read through profile_get, does not)
    const bound = (q) => !q || q.gpu_id || q.num_gpu;
    return args.every((a, i) => {
      const p = params[i] || {};
      if (!a || a.kind !== p.kind) return false;
      if (a.kind === "buffer")
        return !a.bytes_sha16 && a.place == null && a.page_side_of == null && p.place == null && p.page_side_of == null
          && p.pack == null && a.count === p.count && a.elem === p.elem && fills.some((f) => f && f.param === i);
      return a.kind === "scalar" && !!a.ctype && a.ctype === (p.ctype || p.elem) && !p.gpu_id && !p.num_gpu
        && !(a.value === 0 && INTS.has(a.ctype) && bound(Array.isArray(theirs) ? theirs[i] : null))
        && exact(a.value) && exact(p.value) && sameRecord(a.value, p.value);
    });
  }
  // profileSolWork scans every metric of a profile, so each profile object is read once
  const SOL_WORK_OF = new WeakMap();
  // A result's SASS patch and cubin bytes' hash, wherever its reply keeps them: a live run's under `run`, a stored
  // row's and a profile's at the top.
  function buildOf(o) {
    const r = o.run || {};
    return { patch: Number(o.patch_id != null ? o.patch_id : r.patch_id) || 0,
             cubin: o.cubin_sha256 || r.cubin_sha256 || o.dispatched_cubin_sha256 || null };
  }
  // The NCU profile on the page (CUR.profile) when it provably measured this run's launch: the same kernel, function,
  // build and SASS patch, a GPU both name and share, the grid, block, cluster and shared memory, every argument with
  // its data (sameArgs), one launch, and a cache frame both know and share. Its counts stand in for the ones not
  // entered, before the buffer footprint. What is not known is not the same, so a profile or run that leaves any of
  // it out gives nothing: a figure from another launch's counts reads as measured, which the footprint never does.
  function profileWorkFor(run) {
    const OP = typeof window !== "undefined" ? window.OutputPaneProfile : null;
    const p = CUR && CUR.profile, key = run && (run.key || (run === CUR.run ? CUR.runKey : null));
    if (!p || !key || CUR.profileKey !== key || !OP || !OP.profileSolWork) return null;
    // a Compare's median is its patched side, which is not one build to match; a stored side of a Compare or a pair
    // reloads as a single run (outputpane_traces.js storedTimingRun)
    if (run.mode === "compare" || (run.original && run.patched) || run.stored_side) return null;
    // the same build: the same SASS patch and cubin bytes both hash alike (a run's source_cubin_sha256 and a profile's
    // gated cubin, both before any cluster is injected), whatever version each names (a patch's run names its saved
    // version, its profile the base's). One version id is not one build: a plan's defines or flags rebuild under it.
    const mine = buildOf(run), its = buildOf(p);
    if (mine.patch !== its.patch || !mine.cubin || mine.cubin !== its.cubin) return null;
    if (!SOL_WORK_OF.has(p)) SOL_WORK_OF.set(p, OP.profileSolWork(p));
    const got = SOL_WORK_OF.get(p);
    if (!got || !Object.keys(got.work).length || !got.launch.grid || !got.launch.args) return null;
    // ncu sums its counters over the launches it profiled, and Timing's median is of one launch
    if (got.launches !== 1) return null;
    // flushed caches count a clean scrubbed start's bytes. NCU's other frame (cache_control none) leaves the caches as
    // its previous replay pass did, and a profile of one pass had none, so it proves no warm start.
    if (!(got.cache === "all" && l2Frame(run.benchmark, !!run.stored, launchOf(run)) === "cold")) return null;
    // another GPU has another L2, so other DRAM bytes
    const gpu = ((run.execution || {}).gpu || {}).device_name;
    if (!gpu || !got.gpu || deviceKey(gpu) !== deviceKey(got.gpu)) return null;
    // the rest of the launch as both keep it (prepare.py _launch_view, profile_ops.py _launch_of). A profile runs on
    // one whole GPU with no launch attributes, so a run on one domain's SMs ([exec]), on several GPUs or with the
    // plan's cluster and L2 launch attributes is another launch; cluster, cooperative launch and carveout must match.
    const L = launchOf(run) || {}, P = got.ran || {};
    if (L.exec || L.multi_gpu || L.gpu_count != null || L.launch_attrs) return null;
    if (["cluster", "cooperative", "smem_carveout"].some((k) => !sameRecord(L[k], P[k]))) return null;
    if (!sameArgs(run, got)) return null;
    return launchMismatch(run, got.launch) ? null : got;
  }
  // Buffer sizes are a launch footprint, not measured DRAM traffic.
  function bufferFootprint(r) {
    const params = r && (r.params || (r.patched || {}).params || (r.original || {}).params);
    if (!Array.isArray(params)) return null;
    let bytes = 0, seen = false;
    for (const p of params) {
      if (!p || p.kind !== "buffer") continue;
      const size = ELEM_BYTES[p.elem], times = p.role === "inout" ? 2 : p.role === "input" || p.role === "output" ? 1 : null;
      if (!size || times == null || !Number.isSafeInteger(p.count) || p.count < 0) return null;
      bytes += size * p.count * times;
      if (!Number.isSafeInteger(bytes)) return null;
      seen = true;
    }
    return seen && bytes > 0 ? bytes : null;
  }
  function solRows() {
    const st = typeof window !== "undefined" && window.Panes && window.Panes.statusSync ? window.Panes.statusSync() : null;
    return ((st || {}).peaks || {}).rows || [];
  }
  const deviceKey = name => String(name || "").trim().toLowerCase();
  function selectPeakRow(rows, name, requested) {
    const keys = ["fp32", "fp16_tc", "bf16_tc", "fp8_tc", "int8_tc", "fp4_tc"];
    const score = row => {
      const values = [];
      for (const [key, bw] of [["published", "dram_gbps"], ["spec", "dram_gbps"],
                               ["spec_at_measured_clock", null], ["measured", "dram_read_gbps"]]) {
        const block = row[key] || {};
        if (bw) values.push(block[bw]);
        if (key !== "spec") values.push(...keys.map(k => (block.tflops || {})[k]));
      }
      return values.filter(x => typeof x === "number" && Number.isFinite(x) && x > 0).length;
    };
    let best = null, bestScore = -1, bestRequested = false;
    for (const row of rows || []) {
      if (!name || !row || ![row.device_name, ...(row.device_names || [])].some(alias => deviceKey(alias) === deviceKey(name))) continue;
      const n = score(row), matches = deviceKey(row.gpu_type) === deviceKey(requested);
      if (n > bestScore || n === bestScore && matches && !bestRequested) {
        best = row; bestScore = n; bestRequested = matches;
      }
    }
    return best;
  }
  function solResolve(config, run, rows) {
    const c = Object.assign({}, config || {});
    if (solMode(c) !== "auto") return c;
    const name = (((run || {}).execution || {}).gpu || {}).device_name || "";
    const physicalRow = selectPeakRow(rows || solRows(), name,
      (run || {}).gpu_type_requested || (((run || {}).execution || {}).gpu || {}).gpu_type_requested);
    // A run stored before the MPS partitions were removed ran on part of the GPU: no whole-GPU row
    // describes it, so it gets no ceilings at all.
    const partitionRun = ((run || {}).execution || {}).unsafe_mps_exec != null;
    const row = partitionRun ? null : physicalRow;
    const published = row && row.published;
    const fallback = row && row.spec;
    const derived = (row && row.spec_at_measured_clock || {}).tflops || {};
    const compute = published ? published.tflops : derived;
    const source = published || fallback || {};
    const base = { dram: source.dram_gbps, fp32: (compute || {}).fp32, bf16: (compute || {}).bf16_tc };
    // A compute peak worked out from the board's clock, not published, is marked "derived" on the card.
    const derivedResources = [];
    for (const [key, peakKey] of [["fp32", "fp32"], ["bf16", "bf16_tc"]]) {
      if (!(base[key] > 0) && derived[peakKey] > 0) { base[key] = derived[peakKey]; derivedResources.push(key); }
      else if (row && !published && base[key] > 0) derivedResources.push(key);
    }
    const modelKey = deviceKey(physicalRow ? physicalRow.device_name : name);
    const canonicalKey = name ? modelKey : "";
    const recordedKey = canonicalKey ? deviceKey(name) : "";
    // A user can set ceilings before the table arrives: keep that setup when an alias later gets its canonical row.
    const setups = c.overrides || {};
    const gpuKey = canonicalKey && (Object.hasOwn(setups, canonicalKey) ? canonicalKey :
      Object.hasOwn(setups, recordedKey) ? recordedKey : canonicalKey);
    const overrides = gpuKey && setups[gpuKey] || {};
    const ceilings = {};
    for (const res of SOL_RESOURCES) ceilings[res.key] = Object.hasOwn(overrides, res.key) ? overrides[res.key] : base[res.key];
    const subject = solSubject(run), work = subject && (c.workloads || {})[subject] || {};
    const threads = launchedThreads(run), override = work._threads;
    const effectiveThreads = override == null || String(override).trim() === "" ? threads :
      threads && /^\d+$/.test(String(override)) && Number.isSafeInteger(Number(override)) && Number(override) > 0 ? Number(override) : null;
    c.auto = { displayName: ResultGpu.of(run), name, gpuKey, partitionRun, row: row || null, published: !!published, ceilings, base,
      derivedResources: derivedResources.filter(key => !Object.hasOwn(overrides, key)), overrides, subject, work,
      threads, effectiveThreads, footprint: bufferFootprint(run), profile: profileWorkFor(run) };
    return c;
  }
  function solQuantity(resource, entry, threads) {
    if (!entry || entry.value == null || String(entry.value).trim() === "") return { missing: true };
    const raw = String(entry.value).trim();
    if (!/^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(raw)) return { error: "Enter a nonnegative number." };
    const value = Number(raw), scale = resource.units[entry.unit];
    if (!Number.isFinite(value) || !scale || !["total", "thread"].includes(entry.basis || "total")) return { error: "Invalid workload or unit." };
    if (entry.basis === "thread" && !Number.isSafeInteger(threads)) return { error: "Per-thread work needs a resolved grid and block." };
    const total = value * scale * (entry.basis === "thread" ? threads : 1);
    return Number.isFinite(total) && total <= Number.MAX_SAFE_INTEGER ? { total } : { error: "Workload exceeds the exact numeric range." };
  }
  function autoSolMetrics(us, c) {
    const a = c.auto || {}, pct = c.achievablePct == null ? 90 : Number(c.achievablePct);
    const overhead = Number(c.overheadUs || 0);
    if (!(pct > 0 && pct <= 100) || !Number.isFinite(pct)) return { error: "Achievable peak must be between 1 and 100%." };
    if (!Number.isFinite(overhead) || overhead < 0) return { error: "Fixed overhead must be nonnegative." };
    // quiet: the card's GPU line already says no execution GPU is recorded, so the card adds no line saying it again
    if (!a.name) return cannotMeasure()
      ? { error: "No execution GPU recorded.", quiet: !a.displayName }
      : { error: "Measure once to identify the execution GPU." };
    if (a.partitionRun) return { error: "Recorded on an MPS partition, which CUDA Explorer no longer runs: whole-GPU ceilings do not apply." };
    if (!a.row && !Object.keys(a.overrides || {}).length) return { error: "GPU ceilings unavailable for " + a.name + "." };
    const resources = [], missing = [], measured = [];
    let estimated = false;
    for (const res of SOL_RESOURCES) {
      let q = solQuantity(res, (a.work || {})[res.key], a.effectiveThreads);
      if (q.error) return { error: res.label + ": " + q.error };
      if (res.key === "bf16" && a.row && a.row.published && a.row.published.bf16_supported === false) {
        if (!q.missing && q.total > 0) return { error: "This GPU does not support BF16 Tensor operations." };
        continue;
      }
      const counted = a.profile && a.profile.work[res.key];
      if (q.missing && num(counted) && counted >= 0) { q = { total: counted }; measured.push(res.key); }
      if (q.missing && res.key === "dram" && a.footprint != null) { q = { total: a.footprint }; estimated = true; }
      if (q.missing) { missing.push(res.label); continue; }
      if (q.total === 0) continue; // explicit zero is distinct from unset
      const peak = Number((a.ceilings || {})[res.key]);
      if (!(peak > 0) || !Number.isFinite(peak)) return { error: res.label + " ceiling unavailable for this GPU." };
      const achievable = peak * pct / 100, scale = res.key === "dram" ? 1e9 : 1e12;
      resources.push({ key: res.key, label: res.label, unit: res.unit, total: q.total, peak, achievable,
        idealUs: q.total / (achievable * scale) * 1e6, scale });
    }
    if (!resources.length) return { error: "Enter workload counts; use 0 for a resource this kernel does not use.", missing };
    if (!num(us)) return { error: "No timing available." };
    const adjustedUs = us - overhead;
    if (!(adjustedUs > 0)) return { error: "Fixed overhead must be less than the measured time." };
    for (const res of resources) {
      res.rate = res.total / (adjustedUs * 1e-6) / res.scale;
      res.percent = res.idealUs / adjustedUs * 100;
    }
    const limiting = resources.reduce((best, x) => x.idealUs > best.idealUs ? x : best);
    // tensor work the profile counted that has no ceiling here may be the real limit, so the share is a floor
    const other = measured.length ? a.profile.other : [];
    const result = { adjustedUs, idealUs: limiting.idealUs, percent: limiting.percent, performance: limiting.rate,
      unit: limiting.unit, bound: limiting.label, resources, missing, estimated, achievablePct: pct,
      partial: missing.length > 0 || estimated || other.length > 0,
      // the share shown comes from the buffers' sizes, so a kernel that rereads them is nearer its limit than it says
      countedOnce: estimated && limiting.key === "dram",
      // what the page's NCU profile of this launch counted, and whether the limiting count is one of them
      measured: measured.length ? { keys: measured, runId: a.profile.runId, cache: a.profile.cache, other } : null,
      ncuBound: measured.includes(limiting.key) };
    if (![result.idealUs, result.percent, result.performance].every(Number.isFinite)) return { error: "Conversion exceeds the numeric range." };
    return result;
  }
  function solMetrics(us, config) {
    const c = config || {};
    if (!c.enabled) return null;
    if (solMode(c) === "auto") return autoSolMetrics(us, c);
    const overhead = Number(c.overheadUs || 0);
    if (solMode(c) === "work") {
      const bytes = Number(c.bytesMB) * 1e6, flops = Number(c.gflop) * 1e9;
      const bw = Number(c.bwGBs) * 1e9, peak = Number(c.tflops) * 1e12;
      const mem = bytes > 0 && bw > 0, math = flops > 0 && peak > 0;
      if (![bytes || 0, flops || 0, bw || 0, peak || 0, overhead].every(Number.isFinite) || !(overhead >= 0))
        return { error: "Set the data moved and the peak bandwidth, or the work and the peak compute." };
      // Leaving it out would name the other side the bound.
      if (bytes > 0 && !(bw > 0)) return { error: "Set the peak bandwidth for the data moved, or clear the data moved." };
      if (flops > 0 && !(peak > 0)) return { error: "Set the peak compute for the work, or clear the work." };
      if (!(mem || math))
        return { error: "Set the data moved and the peak bandwidth, or the work and the peak compute." };
      if (!num(us)) return { error: "No timing available." };
      const adjusted = us - overhead;
      if (!(adjusted > 0)) return { error: "Fixed overhead must be less than the measured time." };
      const memUs = mem ? bytes / bw * 1e6 : 0, mathUs = math ? flops / peak * 1e6 : 0;
      const ideal = Math.max(memUs, mathUs), seconds = adjusted * 1e-6;
      const out = { adjustedUs: adjusted, percent: ideal / adjusted * 100, idealUs: ideal,
                    bound: memUs >= mathUs ? "memory" : "compute",
                    mem: mem ? { rate: bytes / seconds / 1e9, peak: bw / 1e9, percent: memUs / adjusted * 100 } : null,
                    math: math ? { rate: flops / seconds / 1e12, peak: peak / 1e12, percent: mathUs / adjusted * 100 } : null };
      out.performance = out.bound === "memory" ? out.mem.rate : out.math.rate;
      out.unit = out.bound === "memory" ? "GB/s" : "TFLOPS";
      if (![out.percent, out.performance].every(Number.isFinite)) return { error: "Conversion exceeds the numeric range." };
      return out;
    }
    const ideal = Number(c.timeUs), peak = Number(c.peak);
    if (!(ideal > 0) || !(peak > 0) || !(overhead >= 0) ||
        ![ideal, peak, overhead].every(Number.isFinite))
      return { error: "Set positive SOL time and peak performance, and nonnegative overhead." };
    if (typeof us !== "number" || !Number.isFinite(us)) return { error: "No timing available." };
    const adjusted = us - overhead;
    if (!(adjusted > 0)) return { error: "Fixed overhead must be less than the measured time." };
    const fraction = ideal / adjusted;
    if (![fraction * 100, fraction * peak].every(Number.isFinite))
      return { error: "Conversion exceeds the numeric range." };
    return { adjustedUs: adjusted, percent: fraction * 100, performance: fraction * peak };
  }
  // Three significant digits: the inputs are rarely known better.
  const sig = (v) => fmtNum(Number(v.toPrecision(3)));
  // the same, ungrouped, for an input's placeholder: a number field takes "1000", never "1,000"
  const sigIn = (v) => String(Number(v.toPrecision(3)));
  // The note under a share that takes counts from the page's NCU profile of this launch (profileWorkFor).
  function profileWords(m) {
    const labels = m.keys.map(k => SOL_RESOURCES.find(r => r.key === k).label);
    const said = labels.length > 1 ? labels.slice(0, -1).join(", ") + " and " + labels[labels.length - 1] : labels[0];
    const frame = m.cache === "all" ? ", from flushed caches" : m.cache === "none"
      ? ", with the caches kept warm, so its DRAM bytes may be below a cold launch's" : "";
    return `${said} as NCU profile ${m.runId ? String(m.runId).slice(0, 11) + " " : ""}of this launch counted${frame}` +
      (m.other.length ? `. It also counted tensor work with no ceiling here (${m.other.join(", ")}), whose time the share leaves out` : "") +
      ". A count you enter replaces it.";
  }
  // noise (%): a previous run inside it is the same run as far as SOL goes.
  function solHtml(us, prev, config, noise) {
    const now = solMetrics(us, config);
    if (!now) return "";
    if (now.error) return now.quiet ? "" : `<div class="se-note op-sol" role="status">${esc(now.error)}</div>`;
    const unit = esc(now.unit || config.unit || "metric units");
    let html = `<div class="op-sol"><b>${sig(now.percent)}% ${now.partial ? "estimated SOL" : "SOL"}</b> · <b>${sig(now.performance)} ${unit}</b>` +
      (now.countedOnce ? " · DRAM if each input is read and each output written once"
        : now.ncuBound ? ` · ${esc(now.bound)} as its NCU profile counted it`
        : now.bound ? ` · ${esc(now.bound)}${now.partial ? " estimate" : "-bound"}` : "");
    // the profile's counts are of this run's launch and build, so they set no share for a run before it
    const before = now.measured ? null : solMetrics(prev && prev.median_us, config);
    const same = prev && num(noise) && prev.median_us > 0 && Math.abs((us / prev.median_us - 1) * 100) < noise;
    if (same) {
      html += `<div class="se-note">previous run: the same, within the noise</div>`;
    } else if (prev && before && !before.error) {
      const pp = now.percent - before.percent;
      const delta = now.performance - before.performance;
      const gain = (now.performance / before.performance - 1) * 100;
      const signed = v => (v >= 0 ? "+" : "") + sig(v);
      html += `<div class="se-note">previous: ${sig(before.percent)}% ${before.partial ? "estimated SOL" : "SOL"} · ${sig(before.performance)} ${unit}` +
        `; vs previous: ${signed(pp)} pp SOL · ${signed(delta)} ${unit} (${signed(gain)}%)</div>`;
    } else if (prev && before && before.error) {
      html += `<div class="se-note">previous: ${esc(before.error)}</div>`;
    }
    if (Number(config.overheadUs) > 0) html += `<div class="se-note">after overhead: ${esc(fmtUs(now.adjustedUs))}</div>`;
    if (now.missing && now.missing.length) html += `<div class="se-note">Partial estimate · ${esc(now.missing.join(" / "))} work unset.</div>`;
    if (now.measured) html += `<div class="se-note">${esc(profileWords(now.measured))}</div>`;
    if (now.estimated) html += `<div class="se-note">DRAM counts one read of each input and one write of each output, so ` +
      `a buffer updated in place counts twice. A kernel that reads a buffer again can move more; parts kept in L2 or never ` +
      // NCU's default cache_control "all" flushes every cache before each replay pass (profile_request.py)
      `read move less. An NCU profile counts the bytes, from flushed caches unless it kept them warm: press its ` +
      `“Use for Timing's speed of light”.</div>`;
    return html + `</div>`;
  }
  // Each input read once and each output written once; an unsized element type gives no estimate.
  const ELEM_BYTES = { f64: 8, f32: 4, f16: 2, bf16: 2, i64: 8, u64: 8, i32: 4, u32: 4, i16: 2, u16: 2, i8: 1, u8: 1 };
  const mbOf = (bytes) => Number((bytes / 1e6).toPrecision(6));
  function planBytes(r) {
    const params = (r && (r.params || (r.patched || {}).params || (r.original || {}).params)) || [];
    let total = 0, seen = 0;
    for (const p of params) {
      if (!p || p.kind !== "buffer") continue;
      const size = ELEM_BYTES[p.elem];
      if (!size || !num(p.count)) return 0;
      const times = p.role === "inout" ? 2 : p.role === "input" || p.role === "output" ? 1 : 0;
      total += size * p.count * times;
      seen += times ? 1 : 0;
    }
    return seen ? total : 0;
  }
  function gaugeHtml(m, before) {
    const clamp = (p) => Math.max(0, Math.min(100, p));
    const zone = m.percent >= 70 ? "tm-good" : m.percent >= 40 ? "tm-fair" : "tm-poor";
    const mark = before && !before.error ? `<span class="tm-gauge-prev" style="left:${clamp(before.percent).toFixed(1)}%" ` +
      `title="previous run: ${esc(sig(before.percent))}% SOL"></span>` : "";
    const shown = sig(m.percent);
    return `<div class="tm-gaugewrap"><div class="tm-gauge ${zone}" role="meter" aria-valuemin="0" ` +
      `aria-valuemax="${Math.max(100, m.percent).toFixed(1)}" aria-valuenow="${m.percent.toFixed(1)}" ` +
      `aria-valuetext="${esc(shown)}% of speed of light" aria-label="speed of light"><span class="tm-gauge-fill" ` +
      `style="width:${clamp(m.percent).toFixed(1)}%"></span>${mark}</div></div>` +
      `<div class="tm-axis tm-gauge-scale"><span>0</span><span>25</span><span>50</span><span>75</span><span>100 %</span></div>` +
      (m.percent > 100 ? `<div class="se-note">Above 100 %: check the ideal time and GPU peaks.</div>` : "");
  }
  function useRows(m) {
    const row = (name, u, tag) => u ? `<div class="tm-use${m.bound === tag ? " tm-bound" : ""}"><span>${name}</span>` +
      `<span class="tm-usebar"><span style="width:${Math.max(0, Math.min(100, u.percent)).toFixed(1)}%"></span></span>` +
      `<span><b>${esc(sig(u.rate))}</b> of ${esc(fmtNum(u.peak))} ${tag === "memory" ? "GB/s" : "TFLOPS"}` +
      (m.bound === tag ? "" : ` <span class="tm-dim">(${esc(sig(u.percent))}%)</span>`) + `</span></div>` : "";
    return `<div class="tm-uses">` + row("memory", m.mem, "memory") + row("compute", m.math, "compute") + `</div>`;
  }
  // status.peaks (serve/sol_ops.py), by the run's device name; NVIDIA's spec and the board's measured numbers stay two rows.
  function peaksRow(r) {
    const name = (((r || {}).execution || {}).gpu || {}).device_name;
    return selectPeakRow(solRows(), name,
      (r || {}).gpu_type_requested || (((r || {}).execution || {}).gpu || {}).gpu_type_requested);
  }
  function peakButtonsHtml(row) {
    if (!row) return "";
    const btn = (key, v, text, tip) => `<button type="button" class="tm-link" data-sol-set="${key}" ` +
      `data-sol-val="${esc(String(Number(v.toPrecision(5))))}" title="${esc(tip)}">${esc(text)}</button>`;
    const out = [];
    const spec = row.spec ? Object.assign({}, row.spec, { tflops: (row.spec_at_measured_clock || {}).tflops }) : null;
    for (const [basis, blk, bwKey] of [["measured", row.measured, "dram_read_gbps"], ["spec", spec, "dram_gbps"]]) {
      if (!blk) continue;
      const bits = [];
      if (num(blk[bwKey])) bits.push(btn("bwGBs", blk[bwKey], `${fmtNum(blk[bwKey])} GB/s`, "use as the peak bandwidth"));
      for (const [k, v] of Object.entries(blk.tflops || {}))
        if (num(v)) bits.push(btn("tflops", v, `${k} ${fmtNum(Number(v.toPrecision(4)))}`, `use as the peak TFLOPS (${k})`));
      if (bits.length) out.push(`<div class="se-note">${basis}: ${bits.join(" ")}</div>`);
    }
    return out.join("");
  }
  function solControlsHtml(c, suggestBytes, peaks) {
    const field = (key, label, unit, tip) => `<label${tip ? ` title="${esc(tip)}"` : ""}><span>${label}</span>` +
      `<input type="number" min="0" step="any" data-sol="${key}" value="${esc(c[key])}">${unit ? `<i>${unit}</i>` : ""}</label>`;
    const mode = solMode(c);
    const radio = (v, text) => `<label class="tm-seg${mode === v ? " tm-on" : ""}"><input type="radio" name="tmSolMode" ` +
      `data-sol="mode" value="${v}"${mode === v ? " checked" : ""}>${text}</label>`;
    const work = field("bytesMB", "data moved", "MB", "The bytes the kernel must read and write, at least") +
      (suggestBytes > 0 && Number(c.bytesMB) !== mbOf(suggestBytes)
        ? `<button type="button" class="tm-link" data-sol-use="${mbOf(suggestBytes)}" title="Each input buffer read once and each ` +
          `output written once: the least this launch moves">use the plan's buffers: ${esc(fmtNum(Number((suggestBytes / 1e6).toPrecision(4))))} MB</button>` : "") +
      field("gflop", "work", "GFLOP", "The floating-point operations the kernel must do (an FMA is 2)") +
      field("bwGBs", "peak bandwidth", "GB/s", "This GPU's DRAM bandwidth, from its data sheet or a copy benchmark") +
      field("tflops", "peak compute", "TFLOPS", "This GPU's peak rate for the kernel's data type") +
      peakButtonsHtml(peaks);
    const time = field("timeUs", "ideal time", "µs") + field("peak", "performance at 100 %", "") +
      `<label><span>unit</span><input type="text" data-sol="unit" value="${esc(c.unit)}" placeholder="TFLOPS"></label>`;
    const formula = mode === "work"
      ? "ideal time = the larger of data ÷ bandwidth and work ÷ compute. SOL % = ideal ÷ (measured − overhead); the larger share names the bound."
      : "SOL % = 100 × ideal time ÷ (measured time − overhead). Performance = peak × SOL % ÷ 100.";
    return `<div class="op-sol-controls tm-solform">` +
      `<div class="tm-segs" role="radiogroup" aria-label="how to state the ideal">${radio("work", "from the work")}${radio("time", "from an ideal time")}</div>` +
      `<div class="tm-fields">${mode === "work" ? work : time}` +
      field("overheadUs", "remove fixed overhead", "µs", "Subtracted from the measured time first, such as a launch cost you do not want to count") +
      `</div><div class="se-note">${formula} Use the same workload for both.</div></div>`;
  }
  function solReady(c) {
    const m = solMetrics(1e12, c);
    return !!(m && !m.error);
  }
  // What a ceiling means and when it is wrong, from the GPU table's note without where the number was published:
  // dense vs sparse BF16, a peak worked out from the clock, a cloud request that may land on another GPU, and a
  // bandwidth that is only a lower bound.
  function solCaveats(a) {
    if (!a || !a.row) return [];
    const out = [], note = String((a.row.published && a.row.published.note) || "");
    const own = (key) => Object.hasOwn(a.overrides || {}, key);
    const lower = note.match(/(\d+(?:\.\d+)?)\+ ?([GT]B\/s)/);
    if (lower && !own("dram")) out.push(`DRAM ${lower[1]} ${lower[2]} is a lower bound; the real peak may be higher.`);
    if ((a.ceilings || {}).bf16 > 0 && !own("bf16")) out.push("BF16 Tensor is the dense peak; sparsity doubles it.");
    const derived = (a.derivedResources || []).map(key => (SOL_RESOURCES.find(x => x.key === key) || {}).label).filter(Boolean);
    if (derived.length) out.push(`${derived.join(" / ")}: derived from the board's maximum clock, not a published peak.`);
    for (const m of note.matchAll(/A (?:plain )?Modal [^ .;]+ request may (?:return|be upgraded to) [^.;]+/g))
      out.push(m[0].replace(" plain ", " ") + "; the ceilings follow the GPU the run reports.");
    return out;
  }
  // a ceilings box sized by its text (autoSolCardHtml's --sol-ch) grows with what is typed in it
  function fitSolBox(input) {
    if (input.style.getPropertyValue("--sol-ch")) input.style.setProperty("--sol-ch", String(Math.max(input.value.length, input.placeholder.length)));
  }
  function autoSolCardHtml(us, prev, c, noise) {
    const a = c.auto || {}, m = num(us) ? solMetrics(us, c) : null;
    const displayGpu = a.displayName || a.name || "Execution GPU not recorded";
    const rows = SOL_RESOURCES.map(res => {
      const entry = (a.work || {})[res.key] || {}, perThread = entry.basis === "thread";
      const unsupported = res.key === "bf16" && a.row && a.row.published && a.row.published.bf16_supported === false;
      const disabled = unsupported || !a.name || !a.subject;
      const unit = entry.unit || (res.key === "dram" ? "MB" : "GFLOP");
      // an empty box shows the count that stands in for it, a whole launch's, so only while it counts the total: the
      // profile's, else (DRAM) the buffer footprint
      const empty = entry.value == null || String(entry.value).trim() === "";
      const counted = a.profile && a.profile.work[res.key];
      const inferred = !empty || perThread ? null : num(counted) && counted >= 0 ? counted
        : res.key === "dram" ? a.footprint : null;
      const placeholder = unsupported ? "Unsupported" : inferred != null ? sigIn(inferred / res.units[unit]) : "unknown";
      const rate = m && !m.error && m.resources.find(x => x.key === res.key);
      const peak = Number((a.ceilings || {})[res.key]);
      const ceiling = rate ? `${esc(sig(rate.rate))} ${res.unit} · ${esc(sig(rate.percent))}%` :
        unsupported ? "not supported" : num(peak) && peak > 0 ? `${esc(sig(peak))} ${res.unit} peak${Object.hasOwn(a.overrides || {}, res.key) ? " · custom" : (a.derivedResources || []).includes(res.key) ? " · derived" : ""}` :
        "ceiling unavailable";
      const threads = perThread && a.effectiveThreads ? `× ${esc(Number(a.effectiveThreads).toLocaleString("en-US"))} ${a.work._threads ? "effective" : "launched"} threads` : "";
      return `<div class="tm-workrow${unsupported ? " tm-work-disabled" : ""}" data-sol-resource="${res.key}">` +
        `<label for="tmWork-${res.key}">${res.label}<small>${[ceiling, threads].filter(Boolean).join(" · ")}</small></label>` +
        `<input id="tmWork-${res.key}" type="number" min="0" step="any" inputmode="decimal" data-sol-work="${res.key}" data-sol-part="value" ` +
        `aria-label="${res.label} workload" value="${esc(entry.value == null ? "" : entry.value)}" placeholder="${esc(placeholder)}"${disabled ? " disabled" : ""}>` +
        `<select data-sol-work="${res.key}" data-sol-part="unit" aria-label="${res.label} unit"${disabled ? " disabled" : ""}>` +
          Object.keys(res.units).map(u => `<option value="${u}"${unit === u ? " selected" : ""}>${u}</option>`).join("") + `</select>` +
        `<select data-sol-work="${res.key}" data-sol-part="basis" aria-label="${res.label} count basis" title="Per-thread counts multiply by all launched threads, including inactive lanes."${disabled ? " disabled" : ""}>` +
        `<option value="total"${perThread ? "" : " selected"}>total</option><option value="thread"${perThread ? " selected" : ""}${!a.threads && !perThread ? " disabled" : ""}>per thread</option></select></div>`;
    }).join("");
    const pct = c.achievablePct == null ? 90 : c.achievablePct;
    // --sol-ch is the longer of the value and the placeholder in characters, so the box (timingpane.css) fits a
    // ten-digit thread count and still hugs a '90'
    const input = (key, label, value, attrs, data, placeholder) => {
      const shown = value == null ? "" : String(value), hint = placeholder == null ? "" : String(placeholder);
      return `<label><span>${label}</span><input type="number" step="any" ${attrs || ""} ${data || `data-sol="${key}"`} ` +
        `value="${esc(shown)}"${hint ? ` placeholder="${esc(hint)}"` : ""} style="--sol-ch: ${Math.max(shown.length, hint.length)}"></label>`;
    };
    const overrides = SOL_RESOURCES.map(res => input(res.key, res.label + " (" + res.unit + ")", (a.overrides || {})[res.key],
      `min="0"${!a.gpuKey ? " disabled" : ""}`, `data-sol-peak="${res.key}"`,
      num((a.base || {})[res.key]) ? sigIn(a.base[res.key]) : "unavailable")).join("");
    const custom = Object.keys(a.overrides || {}).length > 0;
    const provenance = custom ? "Custom GPU ceilings" : a.row ? [(a.ceilings || {}).bf16 > 0 ? "dense BF16" : "",
        (a.derivedResources || []).length ? "derived" : ""].filter(Boolean).join(" · ") : "automatic GPU ceilings";
    // its GPU line shares the head's line, so the card wastes no vertical space
    return `<section class="tm-card tm-sol tm-sol-auto" data-sol-subject="${esc(a.subject || "")}" data-sol-gpu="${esc(deviceKey(a.name))}" aria-label="Speed of light"><div class="tm-h">` +
      `<label class="tm-switch"><input type="checkbox" data-sol="enabled" checked>Speed of light</label>` +
      `<span class="tm-sub"` +
        (a.name ? ` title="${esc("of the " + String(a.name).replace(/^NVIDIA /, "") + "'s ceilings")}"` : "") + `>${esc(pct)}% assumed achievable</span>` +
      `<div class="tm-sol-gpu"${a.name ? ` title="${esc(String(a.name).replace(/^NVIDIA /, "") + (provenance ? ": " + provenance : ""))}"` : ""}>` +
      `<b${a.said ? ` data-said="${esc(a.said)}"` : ""}>${esc(displayGpu)}</b>` +
      (provenance ? `<span>${esc(provenance)}</span>` : "") + `</div></div>` +
      (a.name && !a.subject ? `<div class="se-note">Launch arguments not recorded; workload counts cannot be saved for this run.</div>` : "") +
      // the error line, or with no timing a hint
      (num(us) ? solHtml(us, prev, c, noise)
        : a.name ? `<div class="se-note">Enter work below; measuring adds achieved rates.</div>`
        : !cannotMeasure() ? `<div class="se-note">Measure once to identify the execution GPU.</div>`
        // a GPU line that names a pool label instead of the execution GPU leaves the note to say none is recorded
        : a.displayName ? `<div class="se-note">No execution GPU recorded.</div>` : "") +
      // what the counts mean is the rows' hover, not a line of its own. Until a run names the GPU
      // every row is disabled and reads "ceiling unavailable" and "unknown", so the card keeps its one line instead.
      (!a.name ? "" : `<div class="tm-workload" aria-label="Workload counts" title="${a.threads
        ? `${esc(Number(a.threads).toLocaleString("en-US"))} threads, padded lanes included`
        : "Per-thread counts need a resolved launch"}. An FMA counts as 2 FLOPs; 0 is unused." data-tip="help">${rows}</div>`) +
      `<details class="tm-sol-advanced"><summary>Ceilings & adjustments</summary><div class="tm-fields">` +
      input("achievablePct", "Achievable peak (%)", pct, "min=\"1\" max=\"100\"") +
      input("overheadUs", "Fixed overhead (µs)", c.overheadUs || 0, "min=\"0\"") +
      input("threads", "Effective threads (optional)", (a.work || {})._threads, `min="1" step="1"${!a.threads || !a.subject ? " disabled" : ""}`,
        "data-sol-threads", a.threads || "launch unresolved") + `</div>` +
      (!a.row ? `<div class="se-note">No published ceiling matched the recorded GPU.</div>` : "") +
      solCaveats(a).map(t => `<div class="se-note">${esc(t)}</div>`).join("") +
      `<details class="tm-sol-custom"><summary>Override this GPU’s ceilings</summary><div class="tm-fields">${overrides}</div>` +
      `<div class="se-note">Blank restores automatic ceilings. Overrides apply only to ${esc(a.name || "the recorded GPU")}.</div></details>` +
      `<label class="tm-sol-method"><span>Method</span><select data-sol="mode" aria-label="Speed of light method"><option value="auto" selected>Automatic GPU ceilings</option>` +
      `<option value="work">Legacy bytes / FLOPs</option><option value="time">Explicit ideal time</option></select></label>` +
      `<div class="se-note">Ideal = max(DRAM ÷ bandwidth, FP32 ÷ FP32 peak, BF16 ÷ dense Tensor peak), using ${esc(pct)}% of each ceiling. Raw timing stays unchanged.</div></details></section>`;
  }
  function efficiencyHtml(us, config, power) {
    const p = power && (power.patched || power), watts = p && p.mean_w;
    if (!(watts > 0) || !num(watts)) return "";
    const c = config || {}, a = c.auto || {}, seconds = (us - Number(c.overheadUs || 0)) * 1e-6;
    if (!num(us) || !(seconds > 0)) return "";
    const rows = SOL_RESOURCES.flatMap(r => {
      const q = solQuantity(r, (a.work || {})[r.key], a.effectiveThreads);
      if (!(q.total > 0)) return [];
      const rate = q.total / seconds / 1e12;
      const unit = r.key === "dram" ? "TB/s" : "TFLOP/s";
      return [`<span>${esc(r.label)}: <b>${esc(sig(watts / rate))} W / (${unit})</b></span>`];
    });
    return rows.length ? `<div class="tm-efficiency" aria-label="Power per throughput">Mean power ${esc(sig(watts))} W · ${rows.join(" · ")}</div>` : "";
  }
  function solCardHtml(us, prev, config, suggestBytes, noise, peaks, power) {
    const c = config || {};
    const toggle = `<label class="tm-switch"><input type="checkbox" data-sol="enabled"${c.enabled ? " checked" : ""}> Speed of light</label>`;
    if (!c.enabled)
      return `<section class="tm-card tm-sol tm-sol-off" aria-label="Speed of light"><div class="tm-h">${toggle}</div>` +
        `<div class="tm-dim">How close this time comes to what the GPU could do: turn it on and state the ideal, ` +
        `from the bytes and flops the kernel needs or from an ideal time.</div></section>`;
    if (solMode(c) === "auto") return autoSolCardHtml(us, prev, c, noise).replace(/<\/section>$/, efficiencyHtml(us, c, power) + "</section>");
    const m = num(us) ? solMetrics(us, c) : null;
    const ok = m && !m.error, ready = solReady(c);
    const before = ok && prev ? solMetrics(prev.median_us, c) : null;
    const ideal = ok ? (m.idealUs != null ? m.idealUs : Number(c.timeUs)) : null;
    return `<section class="tm-card tm-sol" aria-label="Speed of light"><div class="tm-h">${toggle}` +
      (ok ? `<span class="tm-sub">ideal ${esc(fmtUs(ideal))}</span>` : "") + `</div>` +
      (num(us) ? solHtml(us, prev, c, noise) : "") +
      (ok ? gaugeHtml(m, before) + (m.mem || m.math ? useRows(m) : "") : "") +
      `<details class="tm-setup"${ready ? "" : " open"}><summary>${ready ? "the ideal" : "state the ideal"}</summary>` +
      solControlsHtml(c, suggestBytes, peaks) + `<button type="button" class="tm-link" data-sol-auto>Use automatic GPU ceilings</button></details></section>`;
  }

  // Each ABBA round's A − B (%) as a tick on one axis around zero, in the medians' grid (cells of .tm-cmp): an order
  // effect flips sign from round to round, so it shows as ticks on both sides of zero.
  function roundTicksHtml(ds, cls) {
    const cand = "A", base = "B";
    if (!ds || !ds.length) return "";
    const r = Math.max(1, ...ds.map((d) => Math.abs(d))) * 1.25;
    const x = (d) => ((d + r) / (2 * r) * 1000).toFixed(1);
    const words = ds.map((d) => pct1(d)).join(", ");
    const tip = esc(`Each round's ${cand} − ${base}, in the order timed: ${words}. The rounds alternate which kernel ` +
      "runs first, so an order effect would put ticks on both sides of zero.");
    return `<div class="tm-cmprow tm-bp-rounds"><span class="tm-cmpname" title="${tip}">rounds</span>` +
      `<span class="tm-cmpval tm-dim" title="${tip}">${ds.length} × ${esc(cand)} − ${esc(base)}</span>` +
      `<span class="tm-spreadrow" title="${tip}"><svg class="tm-spread tm-bp-ticks" viewBox="0 0 1000 24" ` +
      `preserveAspectRatio="none" role="img" aria-label="${esc("per round " + cand + " − " + base + ": " + words)}">` +
      `<line class="tm-vs-axis" x1="0" x2="1000" y1="12" y2="12" vector-effect="non-scaling-stroke"/>` +
      `<line class="tm-bp-zero" x1="${x(0)}" x2="${x(0)}" y1="2" y2="22" vector-effect="non-scaling-stroke"/>` +
      ds.map((d) => `<line class="tm-bp-tick ${cls}" x1="${x(d)}" x2="${x(d)}" y1="5" y2="19" ` +
        `vector-effect="non-scaling-stroke"/>`).join("") + `</svg></span><span></span></div>` +
      `<span></span><span></span><div class="tm-axis tm-bp-tickaxis"><span>${esc(pct1(-r))}</span><span>0</span>` +
      `<span>${esc(pct1(r))}</span></div><span></span>`;
  }
  // A compare card's numbers. vs [B, A]: the ledger's side a is B and its b is A, and a pair's adapter puts its sides
  // there the same way. D8: a phase-dithered pair is judged on its means (benchpair.js cardShape), every other card on
  // its medians. p is A − B in %: the verdict's own, else (across runs only) from the two times.
  function pairNumbers(T) {
    const v = T.d.vs || {};
    const basis = v.basis === "mean" ? "mean" : "median";
    const baseUs = (v.a || {})[basis + "_us"], candUs = (v.b || {})[basis + "_us"];
    const p = num(v.delta_pct) ? v.delta_pct
      : (num(candUs) && num(baseUs) && baseUs > 0 && !T.dispatch ? (candUs / baseUs - 1) * 100 : null);
    return { v, basis, baseUs, candUs, p };
  }
  // A compare card's call in a few words, for its shut line: [words, class].
  function pairHeadline(T) {
    if (T.paired) return pairHeadline(T.paired);
    if (T.state !== "ok") return [{ wait: "no result yet", notrun: "B not timed", same: "the same run" }[T.state] ||
      "no comparison", "tm-same"];
    const { v, p } = pairNumbers(T);
    if (v.call == null || v.call === "INCONCLUSIVE") return ["no call", "tm-same"];
    if (v.call === "PARITY" || !num(p)) return ["the same time", "tm-same"];
    const faster = v.call === "FASTER";
    return [`A is ${Math.abs(p).toFixed(1)} % ${faster ? "faster" : "slower"}`, faster ? "tm-better" : "tm-worse"];
  }
  // A compare card's head: its two sides and Δ = A − B. With a fold (paintTiming), a control before it shuts the card
  // to this one line, which then says the call, and a ✕ after it removes the card.
  function pairBarHtml(T, fold) {
    const delta = ` <span class="op-vs-foot">&Delta; = A &minus; B</span>`;
    if (!fold) return T.head ? `<div class="op-vs-bar"><span class="op-vs-head">${T.head}${delta}</span></div>` : "";
    const [call, cls] = pairHeadline(T);
    return `<div class="op-vs-bar"><button type="button" class="op-vs-btn tm-vs-fold" data-vs-fold="${esc(fold.key)}" ` +
      `aria-expanded="${fold.open}" title="${fold.open ? "Shut this comparison to one line" : "Open this comparison"}">` +
      `${fold.open ? "▾" : "▸"}</button>` +
      `<span class="op-vs-head">${T.head || esc(T.label || "")}${fold.open ? delta
        : ` <span class="tm-vs-call ${cls}">${esc(call)}</span>`}</span>` +
      // a pair still running holds the GPU: it has no ✕
      (T.running ? "" : `<button type="button" class="op-vs-btn tm-vs-drop" data-vs-drop="${esc(fold.key)}" ` +
        `aria-label="Remove this comparison" title="${fold.key.startsWith("state|") ? "Remove this comparison: stop comparing with B"
          : "Remove this comparison"}">✕</button>`) + `</div>`;
  }
  // The state bar's B (HISTORY_STATE_CONTRACTS.md §1.7, §2.6), judged by the bench ledger's across-runs rule; the band is
  // B ± the noise, so an A inside it takes the same time. A pair timed in one dispatch (benchpair.js, T.kind
  // "dispatch") draws in the same card, its numbers already from A's view (the kernel on screen), with T.dispatch
  // carrying where it ran, the per-round deltas and its caveats. A compare of a state that has such a pair shows it,
  // keeping the one-dispatch door open while that pair made no call. fold: {key, open} (paintTiming).
  function pairCardHtml(T, fold) {
    if (!T) return "";
    if (T.paired) return pairCardHtml(Object.assign({}, T.paired, { offerPair: T.offerPair }), fold);
    const D = T.dispatch || null;
    const box = (body) => `<section class="op-vs tm-vs${T.kind === "dispatch" ? " tm-bp-card" : ""}` +
      `${fold && !fold.open ? " tm-vs-shut" : ""}" aria-label="${esc(T.label || "compared with a state")}">` +
      pairBarHtml(T, fold) + `${fold && !fold.open ? "" : body}</section>`;
    const note = (cls, t) => `<div class="se-note ${cls}">${t}</div>`;
    if (T.state === "wait")
      return box(note("op-vs-wait", KElapsed.wait(T.waitWords ? esc(T.waitWords) : `finding the timed run at ${esc(T.bName)}…`, T.startedAt,
        {spinner: T.spin !== false})));
    if (T.state === "notrun")
      return box(note("op-vs-none", `No timing at ${esc(T.bName)} for this ` +
        ((typeof cpuNow === "function" && cpuNow()) ? "state." : T.p && T.p.implicit
          ? `state. To compare, time your working copy (Back to working, then Perf).`
          : `state. To compare, look at that state and choose Measure this state (its own build, your working copy untouched).`)));
    if (T.state === "same")
      return box(note("", `Same run on both sides (${esc(T.bName)}).`));
    if (T.state !== "ok")
      return box(note("op-vs-none", esc(T.why || "no comparison")) + (T.sideNote
        ? `<div class="se-note tm-bp-note"><span class="tm-dim" aria-hidden="true">ℹ</span> ${esc(T.sideNote)}</div>`
        : ""));
    const { v, basis, baseUs, candUs, p } = pairNumbers(T);
    // whether the two times resolve below the timer tick, as the single card says it (tickHtml); a step far below
    // one tick (phased timing, many chained launches per timer span) is not "on the tick", only not dithered
    // (timing_verdict.timer_clause words it the same way)
    const q = num(v.quantum_us) ? v.quantum_us : null;
    // with no step at hand (B200 and B300 chains step by a whole tick, a GPU with no tick in the catalog, a pair
    // stored before the ledger kept the step) nothing says the times resolve below the tick
    const fine = q !== null && q < 0.01;
    const timer = v.dithered === true ? tickHtml({ dithered: true }, null)
      : !v.on_the_tick ? ""
      : fine ? `<span class="tm-dim" title="${esc("Not phase-dithered: " +
          ({ phased: "phased timing", launches: "chained launches" }[v.on_the_tick] || v.on_the_tick) +
          " times many launches per timer span, which resolves far below one tick")}"> · not phase-dithered</span>`
      : `<span class="tm-dim" title="${esc(q !== null
          ? "These times sit on the GPU's timer tick, so a gain under " + fineUs(q) + " reads as the same time"
          : v.quantum_unknown === true
            ? "These times were not phase-dithered, so they may sit on the GPU's timer tick. How far one launch's " +
              "time steps is not known for this GPU, so the call is not held to a step"
            : "These times were not phase-dithered, so they may sit on the GPU's timer tick. This pair does not say " +
              "how far one launch's time steps")}"> · on the timer tick</span>`;
    const noise = num(v.noise_pct) ? v.noise_pct : null;
    let verdict;
    if (v.call == null)
      verdict = `<div class="tm-verdict tm-same tm-refused"><span class="tm-big">≠</span><span class="tm-lbl">` +
        `${D ? "no call" : "not compared"}: ${esc(v.why || "the runs are not like for like")}</span></div>`;
    else if (v.call === "INCONCLUSIVE")
      // a withheld round or an unchecked output: the reason, and no time
      verdict = `<div class="tm-verdict tm-same tm-refused"><span class="tm-big">?</span><span class="tm-lbl">` +
        `no call: ${esc(v.why || "inconclusive")}</span></div>`;
    else if (v.call === "PARITY" || !num(p))
      // D8: a PARITY the tail charge made is outside the noise; it says what made it
      verdict = `<div class="tm-verdict tm-same"><span class="tm-big">≈</span><span class="tm-lbl"><b>A</b> and <b>B</b> ` +
        `take the same time: ` + (num(v.tail_charge_us) && v.tail_charge_us > 0 && num(p)
          ? `${esc(pct1(p))} only while the faster one's own slow launches are left out ` +
            `(${esc(fineUs(v.tail_charge_us))} per launch once counted)`
          : `${num(p) ? esc(pct1(p)) + ", " : ""}inside the noise` +
            (num(noise) ? ` (±${esc(noise.toFixed(1))} %)` : "")) + timer + `</span></div>`;
    else {
      const faster = v.call === "FASTER";
      verdict = `<div class="tm-verdict ${faster ? "tm-better" : "tm-worse"}"><span class="tm-big">${esc(pct1(p))}</span>` +
        `<span class="tm-lbl"><b>A</b> is ${esc(Math.abs(p).toFixed(1))} % ${faster ? "faster" : "slower"} than <b>B</b>` +
        (num(noise) ? ` · noise ±${esc(noise.toFixed(1))} %` : "") + timer + `</span></div>`;
    }
    let rows = "";
    if (num(candUs) && num(baseUs)) {
      const n = num(noise) ? noise / 100 : 0;
      const lo0 = Math.min(candUs, baseUs, baseUs * (1 - n)), hi0 = Math.max(candUs, baseUs, baseUs * (1 + n));
      const pad = (hi0 - lo0) * 0.15 || hi0 * 0.05 || 1;
      const lo = lo0 - pad, hi = hi0 + pad;
      const x = (u) => ((u - lo) / (hi - lo) * 1000).toFixed(1);
      const band = n > 0 ? `<rect class="tm-vs-band" x="${x(baseUs * (1 - n))}" y="2" width="${(x(baseUs * (1 + n)) - x(baseUs * (1 - n))).toFixed(1)}" height="20"/>` : "";
      const svg = (u, cls) => `<svg class="tm-spread" viewBox="0 0 1000 24" preserveAspectRatio="none" aria-hidden="true">` +
        band + `<line class="tm-vs-axis" x1="0" x2="1000" y1="12" y2="12" vector-effect="non-scaling-stroke"/>` +
        `<line class="${cls}" x1="${x(u)}" x2="${x(u)}" y1="1" y2="23" vector-effect="non-scaling-stroke"/></svg>`;
      const row = (who, cls, u) => `<div class="tm-cmprow"><span class="tm-cmpname tm-vs-${cls}"><b>${who}</b></span>` +
        `<span class="tm-cmpval"><b>${esc(fmtUs(u))}</b> <span class="tm-dim">${basis}</span></span>` +
        `<span class="tm-spreadrow">${svg(u, "tm-vs-" + cls)}</span><span></span></div>`;
      const us = { A: candUs, B: baseUs };
      const called = v.call === "FASTER" || v.call === "SLOWER" || v.call === "PARITY";
      const ticks = D && called ? roundTicksHtml(D.rounds,
        v.call === "FASTER" ? "tm-better" : v.call === "SLOWER" ? "tm-worse" : "tm-same") : "";
      rows = `<div class="tm-cmp">` + row("A", "a", us.A) + row("B", "b", us.B) +
        `<span></span><span></span><div class="tm-axis"><span>${esc(fmtUs(lo))}</span><span>${esc(fmtUs(hi))}</span></div><span></span>` +
        ticks + `</div>`;
    }
    const band = num(noise) && rows ? (D
      ? `band: B's ${basis} ± ${noise.toFixed(1)} % noise of the paired verdict; an A inside it takes the same time`
      : `band: B's ${basis} ± ${noise.toFixed(1)} % noise (two separate runs); an A inside it takes the same time`) : "";
    // the same-board hint is the agent's words for what the button below does
    const foot = [band, D ? D.where : "", v.caveat || "", T.offerPair ? "" : v.same_board || ""].filter(Boolean);
    // the one-dispatch door of a compare refused across two boards (benchpair.js timeBoth)
    const both = T.offerPair && (!D || !["FASTER", "SLOWER", "PARITY"].includes(v.call)) ? `<div class="tm-bp-offer"><button type="button" class="se-btn tm-bp-both" data-bp-both` +
      `${T.offerPair.why ? ` disabled title="${esc("Time both in one dispatch needs " + T.offerPair.why)}"`
        : ` title="${esc("Time B's state and your working copy in ONE GPU dispatch, in alternating ABBA rounds on one " +
            "board, so the call is never across two boards")}"`}>Time both in one dispatch</button>` +
      (T.offerPair.busy ? ` <span class="se-note op-vs-wait">${KElapsed.wait("timing both in one dispatch…", T.offerPair.startedAt)}</span>`
        : T.offerPair.refused ? ` <span class="se-note op-vs-none">${esc(T.offerPair.refused)}</span>` : "") +
      `</div>` : "";
    const notes = D && D.notes && D.notes.length
      ? D.notes.map((t) => t && typeof t === "object"
        ? `<div class="se-note tm-bp-note"><span class="tm-dim" aria-hidden="true">ℹ</span> ${esc(t.info)}</div>`
        : `<div class="se-note tm-bp-note"><span class="tm-bp-warn" aria-hidden="true">⚠</span> ${esc(t)}</div>`).join("")
      : "";
    // each side's power and the two sides drawn over each other, only on a card with a call: a no-call card shows
    // no number of either side
    const called = ["FASTER", "SLOWER", "PARITY"].includes(v.call);
    const power = D && D.power && called && PC() ? PC().sidesHtml(D.power.rows) + PC().overlayHtml(D.power.overlay) : "";
    // the sides' clock and thermal caveats, as marks right under the overlay (a hover gives the server's words)
    const cav = D && D.caveats && PC() ? PC().caveatsHtml(D.caveats, D.caveats.note) : "";
    return box(verdict + both + rows + power + (cav ? `<div class="tm-pw-cavrow">${cav}</div>` : "") + notes +
      (foot.length ? `<div class="op-vs-foot">${foot.map(esc).join(" · ")}</div>` : ""));
  }

  // Power capture is offered while the KernelBox server advertises phased timing (UICaps "phased_timing.schema",
  // design §4.3) -> null (none), {pending: true} while /api/status or the serve's question to KernelBox is out (the bar
  // keeps the Power button's place), else {measure, cap}: the measured phase Power runs, the plan's or the server's
  // default, and the server's cap on each phase in ms (its schema's limits.max_phase_ms, set where people share the
  // GPU), or null.
  function phasedState() {
    const w = typeof window !== "undefined" ? window : {};
    const KS = w.KSettings, UC = w.UICaps;
    if (!KS || !UC || typeof UC.has !== "function") return null;
    if (!UC.has("phased_timing.schema")) {
      const st = typeof UC.status === "function" ? UC.status() : null;
      const pt = st && st.phased_timing;
      if (!(st === undefined || (pt && typeof pt === "object" && pt.checking === true))) return null;
      return { pending: true };
    }
    const spec = KS.spec && KS.spec("timing.phasedMeasureMs");
    const lp = w.LaunchPanel, res = lp && lp.plan ? (lp.plan() || {}).resolved : null;
    const table = res && res.bench_table && typeof res.bench_table === "object" ? res.bench_table : {};
    const own = table.phased && typeof table.phased === "object" ? table.phased.measure_ms : undefined;
    const st = typeof UC.status === "function" ? UC.status() : null;
    const limits = st && st.phased_timing && st.phased_timing.limits;
    const cap = limits && typeof limits.max_phase_ms === "number" ? limits.max_phase_ms : null;
    return { measure: typeof own === "number" ? own : spec && spec.installed ? spec.default : null, cap };
  }
  // A server that caps each phase (a GPU many people share) runs Power as a quick estimate, the measured phase alone
  // with no settle wait: two words beside the button, and what it costs on hover.
  // The costs are estimates, not measured on that box.
  function powerShortHtml(ph) {
    if (!ph || typeof ph.cap !== "number") return "";
    const tip = "Power here may be off by a few percent, and a comparison calls no gap under about half a percent; " +
      "both figures are estimates, not measured on this box.";
    return `<span class="tm-dim tm-power-short" title="${esc(tip)}" data-tip="help">quick estimate</span>`;
  }
  // A cpu-only server times nothing (panes_base.js cpuOnlyNow): the tab shows recorded timings with no controls.
  const cpuNow = () => typeof window !== "undefined" && !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  // A look at an earlier state (History) measures nothing either: its Perf stays greyed, so no line offers it.
  function lookNow() { return typeof KSubject !== "undefined" && !!(KSubject.looking && KSubject.looking()); }
  // a look, or a server that cannot time, has no Perf to press, so the Speed of light card asks for no measure
  function cannotMeasure() {
    return typeof Panes !== "undefined" && !!(Panes.cpuOnlyNow && Panes.cpuOnlyNow()) || lookNow();
  }
  // LaunchPanel.paintTabActions wires every [data-launch-verb] button. The Perf & power settings are the launch plan's
  // bench (benchform.js), drawn under the bar.
  function timingControlsHtml(settings) {
    // the verb button stays for paintTabActions, which hides it on a cpu-only server
    if (typeof cpuNow === "function" && cpuNow())
      return `<div class="op-sect-top tm-top"><div class="op-sect-bar">` +
        `<button type="button" class="op-sect-verb" id="opTimeNow" data-verb="time" data-launch-verb="time" ` +
        `data-launch-label="Perf" hidden style="display:none">Perf</button></div></div>`;
    const s = settings || {};
    const ph = s.phased || null;
    const seconds = ph && typeof ph.measure === "number" ? String(ph.measure / 1000) + " seconds" : "several seconds";
    // a server that caps each phase runs no cool-down (powerShortHtml)
    const around = ph && typeof ph.cap === "number" ? "warm-up" : "warm-up and cool-down";
    const w = typeof window !== "undefined" ? window : {};
    const form = w.KBenchForm ? KBenchForm.html({ plan: w.LaunchPanel && LaunchPanel.plan ? LaunchPanel.plan() : null,
                                                  open: !!s.benchOpen }) : "";
    return `<div class="op-sect-top tm-top"><div class="op-sect-bar">` +
      `<button type="button" class="op-sect-verb" id="opTimeNow" data-verb="time" data-launch-verb="time" ` +
      `data-launch-label="Perf">Perf</button>` +
      (ph && !ph.pending ? `<button type="button" class="op-sect-verb" id="opPowerNow" data-verb="time" data-launch-verb="time" ` +
        `data-power="true" data-launch-label="Power">Power</button>` + powerShortHtml(ph) : "") +
      (w.KBenchPair ? KBenchPair.controlHtml() : "") + `</div>` + form +
      `<div class="se-note tm-power-cost">Perf times the kernel with the settings above and reads summary power. ` +
      `Power captures a warm-cache graph for ${esc(seconds)}, plus ${around}. Comparisons repeat it for each side and round.` +
      `</div></div>`;
  }
  // A chip as wide as its words, not a wait of its own: the pane's busy line above it holds the press's spinner and
  // clock. One phrase; with a run already in the tab it says the numbers under it are that run's.
  function measuringHtml(had) {
    return `<div class="tm-measuring" role="status"><b>Measuring kernel time</b>` +
      `${had ? `<span class="tm-dim"> · showing the previous run</span>` : ""}</div>`;
  }
  function emptyHtml() {
    if (CUR.timingLoading) return `<section class="tm-card tm-empty tm-loading">${KElapsed.wait("<b>loading timings…</b>", CUR.timingLoadingAt)}</section>`;
    if (typeof cpuNow === "function" && cpuNow() || lookNow())
      return `<section class="tm-card tm-empty"><b>No recorded timing.</b></section>`;
    return `<section class="tm-card tm-empty"><b>No timing yet.</b> <span class="tm-dim">Perf runs this ` +
      `kernel and reports its median GPU time.</span></section>`;
  }
  function runTimed(r) {
    if (!r || r.ok !== true) return false;
    // A withheld timing still replaces a stored one so its reason shows, never an older time.
    const has = (b) => !!(b && (num(b.median_us) || b.withheld));
    return !!(r.timing_withheld || (r.timing || {}).timing_withheld) ||
      has(r.benchmark) || has((r.original || {}).benchmark) || has((r.patched || {}).benchmark);
  }
  // A stored timing shows until a timed run of yours on its subject is on screen; refused, untimed or failed runs do not hide it.
  function storedShown(cur) {
    const st = cur && cur.storedTiming;
    if (!st || st.ok !== true) return null;
    // An invalidated run measured no build: it replaces nothing.
    // a row the reader chose in the Bench ledger card stands until a timed run of theirs lands (storedRunLanded)
    if (!st.picked && runTimed(cur.run) && !(cur.runCtx || {}).invalidated &&
        (!st.key || !cur.runKey || cur.runKey === st.key)) return null;
    return st;
  }
  // The card's folds a user opens or shuts, kept across a repaint (a field's change repaints the card).
  const SOL_FOLDS = [[".tm-sol-advanced", "advancedOpen"], [".tm-sol-custom", "customOpen"]];
  // `el`: the tab, whose open "Go to" question a repaint keeps
  function storedLineHtml(r, el) {
    const chip = typeof SeededChip !== "undefined" ? SeededChip.provHtml(r) : "";
    // a timed run of another version (shown from the Bench ledger) wears the result tabs' mark and their Go to button
    const other = timingOther ? timingOther(r) : null;
    // a chip that is not a recording's says "stored · <when>" itself, so the lead does not say "stored" again
    const said = chip && !SeededChip.of(r);
    return `<div class="se-note tm-stored">${said ? "timing" : "stored timing"}` +
      // the run id cut as the NCU profile tab cuts it (rn_ and 8 hex), the whole id on hover
      (r.run_id ? ` &middot; run <code title="${esc(r.run_id)}">${esc(String(r.run_id).slice(0, 11))}</code>` : "") +
      (chip ? " " + chip : r.created_at ? ` &middot; ${esc(r.created_at)}` : "") +
      // the chip's hover (or the verdict line's, while that one hides it) says a run of yours replaces it, as the
      // NCU profile tab's stored line does; without a chip the line says so
      (chip ? "" : ` <span class="tm-dim">&middot; your own measurement replaces it</span>`) +
      (other ? otherBuildChip(other) + goToHtml(other, el) : "") +
      // a run shown from the Bench ledger: one press puts the card's own run back
      (r.picked ? ` <button type="button" class="tm-link" data-led-back title="Show the run this card shows by default ` +
        `again: your newest timed run, else the newest stored one of this build">back to newest</button>` : "") + `</div>`;
  }
  function timingHtml(r, ctx) {
    const c = Object.assign({}, ctx || {});
    if (c.sol) c.sol = solResolve(c.sol, r);
    const compare = r.mode === "compare" || (r.original && r.patched);
    const b = compare ? (r.patched || {}).benchmark : r.benchmark;
    const has = compare ? [(r.original || {}).benchmark, b].some((x) => x && num(x.median_us)) : b && num(b.median_us);
    // An ABBA round's benchmark withheld, or KernelBox's own check: no time, and why.
    const held = r.timing_withheld || (r.timing || {}).timing_withheld || (b && b.withheld) ||
      (compare && ((r.original || {}).benchmark || {}).withheld);
    if (!has && held)
      return `<div class="se-note tm-withheld"><b>Timing withheld.</b> ${esc(String(held))}</div>` + (c.ledger || "") +
        (c.sol ? solCardHtml(null, null, c.sol, planBytes(r)) : "");
    if (!has)
      return `<div class="se-note">No timing recorded.${(typeof cpuNow === "function" && cpuNow() || lookNow()) ? ""
        : " Choose <b>Perf</b> above to measure this kernel."}</div>` + (c.ledger || "") +
        (PC() ? PC().cardHtml(r, { sides: compare ? [["Original", "original", "tm-vs-a"], ["Patched", "patched", "tm-vs-b"]] : null }) : "") +
        (c.sol ? solCardHtml(null, null, c.sol, planBytes(r)) : "");
    const median = b && b.median_us;
    const prev = c.prev !== undefined ? c.prev : null;
    const prevHere = prevOnThisGpu(prev, r);
    // Name the GPU once on the face. A recording's verdict line leads with "recorded on <gpu>", and the copies
    // marked data-said hide while it does (outputpane.js syncTabProv); else the Speed of light card names it, whose
    // ceilings are that GPU's; else the Kernel time line does. The others keep it on hover.
    const seeded = typeof SeededChip !== "undefined" ? SeededChip.of(r) : null;
    c.gpuSaid = seeded && SeededChip.gpu(seeded) ? SeededChip.label(seeded) : "";
    c.solNames = !!(c.sol && c.sol.enabled && solMode(c.sol) === "auto" && c.sol.auto && c.sol.auto.name);
    if (c.solNames) c.sol.auto.said = c.gpuSaid;
    const sn = compare ? sideNames(r, c) : null;
    // The Power & clocks card sits outside the grid: as a grid item it would add a column, and opened across the row
    // it would bring back a collapsed one, so either way the cards beside it would change width. After a Power press
    // (a phased run) the graph is what the press was for, so the card comes first, open until the reader folds it
    // (powercard.js); after a Perf press it is the last row.
    const power = PC() ? PC().cardHtml(r, { sides: compare ? [[sn.a, "original", "tm-vs-a"], [sn.b, "patched", "tm-vs-b"]] : null }) : "";
    const powerFirst = power && phasedOf(b);
    return (powerFirst ? power : "") +
      `<div class="tm-grid"><div class="tm-time-column">` + (compare ? compareCardHtml(r, c) : singleCardHtml(r, c)) +
      (!compare && LT() && launchTimesOf(r) ? LT().html(launchTimesOf(r), { name: r.function || (c && c.fn) })
        : compare && launchTimesAsked() ? `<div class="se-note lt-note">Every launch's time is drawn for a single run; ` +
          `this Perf compared the patch with the original. Turn off <b>Compare original cubin</b> to see them.</div>` : "") +
      (c.ledger || "") + `</div>` +
      (c.sol ? solCardHtml(median, prevHere, c.sol, planBytes(r), prevNoise(prevHere, b), peaksRow(r), powerOf(r)) : "") + `</div>` +
      (powerFirst ? "" : power);
  }
  let drawnTiming = null;
  function paintTiming(opts = {}) {
    const held = resultsHeld?.();
    if (held && !opts.settings) return false;
    const el = tabEl("timing");
    if (!el) return false;
    const ui = timingView;
    const oldBench = el.querySelector(".bf-settings");
    if (oldBench) ui.benchOpen = oldBench.open;
    const sol = solConfig();
    // The bench ledger's newest timed entry of this build, unless a timed run of yours replaced it.
    const stored = held ? drawnTiming?.stored : storedShown(CUR);
    const r = held ? drawnTiming?.r : CUR.run && CUR.run.ok === true ? CUR.run : null;
    const runCtx = held ? drawnTiming?.runCtx : CUR.runCtx;
    // A run measured from look belongs to that saved state; the working copy's runs are no history of it.
    const looked = !stored && r && lookTag ? lookTag(r) : "";
    const act = typeof document !== "undefined" ? document.activeElement : null;
    const back = act && el.contains(act) && act.dataset
      ? act.dataset.bench ? `[data-bench="${act.dataset.bench}"]`
        : act.dataset.sol ? `[data-sol="${act.dataset.sol}"]` + (act.type === "radio" ? `[value="${act.value}"]` : "")
        : act.dataset.solWork ? `[data-sol-work="${act.dataset.solWork}"][data-sol-part="${act.dataset.solPart}"]`
        : act.dataset.solPeak ? `[data-sol-peak="${act.dataset.solPeak}"]` : act.hasAttribute("data-sol-threads") ? "[data-sol-threads]"
        : act.dataset.vsFold ? `[data-vs-fold="${act.dataset.vsFold}"]` : act.dataset.vsDrop ? `[data-vs-drop="${act.dataset.vsDrop}"]`
        : null : null;
    const oldCard = back && act.closest(".tm-sol-auto");
    // a focus resting on the Speed of light card (KFocus.rest) rests on the card that replaces it
    const rested = !back && act && el.contains(act) && act.matches(".tm-sol[data-focus-rest]");
    const draft = back ? { value: act.value, checked: act.checked, dirty: !!act.__solDraft,
      global: !!(act.dataset.sol || act.dataset.bench || act.dataset.vsFold || act.dataset.vsDrop), setting: !!act.dataset.sol,
      whole: !!act.__solWhole,
      start: act.selectionStart, end: act.selectionEnd, direction: act.selectionDirection,
      subject: oldCard ? oldCard.dataset.solSubject : el.__solSubject,
      gpu: oldCard ? oldCard.dataset.solGpu : null } : null;
    const measuring = !held && typeof window !== "undefined" && !!(window.OutputPane && OutputPane.busyTiming && OutputPane.busyTiming());
    const pair = pairTiming ? pairTiming() : null;
    // benchpair.js: the kernel on screen timed against another in one dispatch, and the bench ledger's rows
    const BP = typeof window !== "undefined" ? window.KBenchPair : null;
    const benchCard = BP ? BP.cardFor() : null;
    const ledger = BP ? BP.ledgerFor() : "";
    // A compare card's fold: open until the person shuts it, which lasts for this page and for what the card compares
    ui.pairOpen = ui.pairOpen || {};
    const fold = (key) => ({ key, open: ui.pairOpen[key] !== false });
    const pairFold = pair && pair.p && fold("state|" + pair.p.b + "|" + ((pair.a || {}).fn || ""));
    const benchFold = benchCard && fold("bench|" + benchCard.slot);
    for (const [selector, key] of SOL_FOLDS) {
      const previous = el.querySelector(selector);
      if (previous) ui[key] = previous.open;
    }
    // Removing a focused control can emit blur/change: that is a repaint, not a commit.
    if (back) act.__solReplacing = true;
    el.innerHTML = timingControlsHtml({ phased: phasedState(), benchOpen: ui.benchOpen }) +
      `<div class="tm-body">` + (measuring ? measuringHtml(!!(stored || r)) : "") +
      (looked ? `<div class="se-note tm-looked">${looked}</div>` : "") + pairCardHtml(pair, pairFold) +
      pairCardHtml(benchCard, benchFold) +
      (stored ? storedLineHtml(stored, el) + timingHtml(stored, { sol, prev: null, ledger })
        : r ? timingHtml(r, Object.assign({}, runCtx, { sol, ledger }))
        : `<div class="tm-grid">` + (measuring ? "" : emptyHtml()) + solCardHtml(null, null, solResolve(sol, null), 0) + `</div>`) +
      ((!stored && !r) ? ledger : "") + `</div>`;
    // a shut state card does not advertise its call: the tab's badge goes with it (outputpane_profile.js pairBadgeHtml)
    if (pairFold && pair.shut !== !pairFold.open) { pair.shut = !pairFold.open; paintTabs(); }
    const shownRun = stored || r;
    if (LT() && launchTimesOf(shownRun)) LT().wire(el, launchTimesOf(shownRun));
    // the Perf & power settings write the launch plan, and its next read repaints them (kscope:plan-bench)
    if (typeof window !== "undefined" && window.KBenchForm && window.LaunchPanel && LaunchPanel.updatePlan)
      KBenchForm.wire(el, { update: (u, gen) => LaunchPanel.updatePlan(u, gen), repaint: () => paintTiming({settings:true}),
                            gen: LaunchPanel.planGen ? () => LaunchPanel.planGen() : null });
    // The write waits a tick so a Tab has moved the focus and the repaint can put it back; an emptied number is 0 (not set).
    el.querySelectorAll("[data-sol]").forEach(input => {
      input.onchange = () => {
        if (input.__solReplacing) return;
        if (input.type === "number" && input.value.trim() && !input.checkValidity()) { input.reportValidity(); return; }
        const value = input.type === "checkbox" ? input.checked : input.type === "number" && !input.value.trim()
          ? input.dataset.sol === "achievablePct" ? 90 : 0 : input.value;
        if (input.closest(".tm-setup")) ui.setupOpen = true;
        setTimeout(() => KSettings.set("output.sol." + input.dataset.sol, value), 0);
      };
    });
    el.querySelectorAll("[data-sol-set]").forEach(button => {
      button.onclick = () => setTimeout(() => KSettings.set("output.sol." + button.dataset.solSet,
                                                            Number(button.dataset.solVal)), 0);
    });
    el.querySelectorAll("[data-sol-use]").forEach(button => {
      // Queued like a field's write, so an earlier field's write cannot land after it.
      button.onclick = () => setTimeout(() => KSettings.set("output.sol.bytesMB", Number(button.dataset.solUse)), 0);
    });
    // Each SOL control holds its output.sol row, which the agent reads and sets by that id (docs/PAIR_LOOP.md).
    el.querySelectorAll("[data-sol]").forEach(c => { c.dataset.setting = "output.sol." + c.dataset.sol; });
    el.querySelectorAll("[data-sol-work]").forEach(c => { c.dataset.setting = "output.sol.workloads"; });
    el.querySelectorAll("[data-sol-peak]").forEach(c => { c.dataset.setting = "output.sol.overrides"; });
    el.querySelectorAll("[data-sol-threads]").forEach(c => { c.dataset.setting = "output.sol.workloads"; });
    const resolved = solResolve(sol, stored || r), auto = resolved.auto || {};
    el.__solSubject = solSubject(stored || r);
    el.querySelectorAll("[data-sol-work]").forEach(input => {
      input.onchange = () => {
        if (input.__solReplacing || !auto.subject) return;
        if (input.type === "number" && !input.checkValidity()) { input.reportValidity(); return; }
        const key = input.dataset.solWork, part = input.dataset.solPart;
        const resource = SOL_RESOURCES.find(x => x.key === key), value = input.value;
        setTimeout(() => {
          const all = Object.assign({}, KSettings.get("output.sol.workloads"));
          const work = Object.assign({}, all[auto.subject] || {});
          const entry = Object.assign({ value: "", unit: key === "dram" ? "MB" : "GFLOP", basis: "total" }, work[key] || {});
          const old = solQuantity(resource, entry, auto.effectiveThreads);
          entry[part] = value;
          // Changing display units or basis preserves a stated total.
          if (part !== "value" && !old.error && !old.missing && (entry.basis !== "thread" || auto.effectiveThreads))
            entry.value = String(Number((old.total / resource.units[entry.unit] / (entry.basis === "thread" ? auto.effectiveThreads : 1)).toPrecision(12)));
          work[key] = entry; all[auto.subject] = work;
          KSettings.set("output.sol.workloads", all);
        }, 0);
      };
    });
    const threadInput = el.querySelector("[data-sol-threads]");
    if (threadInput) threadInput.onchange = () => {
      if (threadInput.__solReplacing || !auto.subject) return;
      if (!threadInput.checkValidity()) { threadInput.reportValidity(); return; }
      const value = threadInput.value.trim();
      setTimeout(() => {
        const all = Object.assign({}, KSettings.get("output.sol.workloads"));
        const work = Object.assign({}, all[auto.subject] || {});
        if (!value) delete work._threads; else work._threads = value;
        all[auto.subject] = work;
        KSettings.set("output.sol.workloads", all);
      }, 0);
    };
    el.querySelectorAll("[data-sol-peak]").forEach(input => {
      input.onchange = () => {
        if (input.__solReplacing || !auto.gpuKey) return;
        if (!input.checkValidity()) { input.reportValidity(); return; }
        const key = input.dataset.solPeak, text = input.value.trim();
        setTimeout(() => {
          const all = Object.assign({}, KSettings.get("output.sol.overrides"));
          const peaks = Object.assign({}, all[auto.gpuKey] || {});
          if (!text) delete peaks[key]; else peaks[key] = Number(text);
          all[auto.gpuKey] = peaks;
          KSettings.set("output.sol.overrides", all);
        }, 0);
      };
    });
    el.querySelectorAll("[data-sol-auto]").forEach(button => {
      button.onclick = () => {
        KSettings.set("output.sol.mode", "auto");
        // the button goes with the card it sat on, so the focus rests on the Speed of light card that replaced it
        if (!button.isConnected) window.KFocus?.rest(el.querySelector(".tm-sol") || el);
      };
    });
    for (const [selector, key] of SOL_FOLDS) {
      const fold = el.querySelector(selector);
      if (!fold) continue;
      if (ui[key] === true) fold.open = true;
      fold.ontoggle = () => { if (fold.isConnected) ui[key] = fold.open; };
    }
    // Opens by itself while the ideal is unset; a user's own open or close outlives repaints.
    const setup = el.querySelector(".tm-setup");
    if (setup) {
      const byDefault = setup.open;
      if (typeof ui.setupOpen === "boolean") setup.open = ui.setupOpen;
      setup.ontoggle = () => {
        if (setup.open !== byDefault || typeof ui.setupOpen === "boolean") ui.setupOpen = setup.open;
      };
    }
    // a box being typed in keeps its text through a repaint (an earlier box's save landing redraws the tab)
    el.querySelectorAll("[data-sol], [data-sol-work], [data-sol-peak], [data-sol-threads], [data-timing-num], [data-bench]").forEach(input => {
      input.addEventListener("input", () => { input.__solDraft = true; fitSolBox(input); });
      input.addEventListener("change", () => { if (input.checkValidity()) input.__solDraft = false; });
      // A Tab or Ctrl+A leaves the value selected whole; any other focus, a click or another key leaves a caret.
      input.addEventListener("pointerdown", () => { input.__solWhole = false; });
      input.addEventListener("focus", () => { input.__solWhole = tabbing; tabbing = false; });
      input.addEventListener("keydown", e => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "a") input.__solWhole = true;
        else if (!["Tab", "Shift", "Control", "Alt", "Meta"].includes(e.key)) input.__solWhole = false;
      });
      // A restored value is no native uncommitted edit: commit it on blur unless a change already did.
      input.addEventListener("blur", () => {
        if (input.__solDraft && input.isConnected && !input.__solReplacing)
          input.dispatchEvent(new Event("change", { bubbles: true }));
      });
    });
    if (draft) {
      // the Method select's setting is a radio group on the card it draws: the focus goes to the chosen radio
      const f = el.querySelector(back + ":checked") || el.querySelector(back), card = f && f.closest(".tm-sol-auto");
      const subject = card ? card.dataset.solSubject : el.__solSubject;
      const gpu = card ? card.dataset.solGpu : null;
      // An output.sol setting's control (the Speed of light switch) is one setting on any card, so it keeps the focus
      // when its card changes, as turning Speed of light back on draws the GPU's card. A Perf setting is the plan's.
      if (f && !f.disabled && (draft.setting || (draft.subject || draft.global) && draft.subject === subject && draft.gpu === gpu)) {
        if (draft.dirty) { f.value = draft.value; f.checked = draft.checked; f.__solDraft = true; fitSolBox(f); }
        f.focus();
        if (draft.start != null && typeof f.setSelectionRange === "function") {
          try { f.setSelectionRange(draft.start, draft.end, draft.direction); } catch (e) { /* number input */ }
        // A number box hides its selection (selectionStart is null) and focus() puts the caret before its text, so an
        // untouched one is selected whole if a Tab left it so, else its caret goes to the end: the previous box's write
        // lands a tick after the Tab or click that left it, and its repaint turned a 7 typed over the 0 into 70.
        } else if (f.type === "number" && !draft.dirty) {
          if (draft.whole) f.select(); else { const v = f.value; f.value = ""; f.value = v; }
        }
        f.__solWhole = draft.whole;   // its focus() above may have landed during a Tab
      }
    }
    if (rested && !el.contains(document.activeElement)) window.KFocus?.rest(el.querySelector(".tm-sol") || el);
    // A compare card's fold and ✕ (a person's click paints even while a press holds the results). A removed state pair
    // is B cleared (KPair owns B), with no setting written; with the card gone the focus rests on the tab.
    el.querySelectorAll("[data-vs-fold]").forEach((b) => {
      b.onclick = () => {
        ui.pairOpen[b.dataset.vsFold] = b.getAttribute("aria-expanded") !== "true";
        paintTiming({ settings: true });
      };
    });
    el.querySelectorAll("[data-vs-drop]").forEach((b) => {
      b.onclick = () => {
        delete ui.pairOpen[b.dataset.vsDrop];        // the same comparison asked for again opens
        if (b.dataset.vsDrop.startsWith("state|")) window.KPair?.clear({ unsaved: true }); else BP?.drop();
        if (b.isConnected) paintTiming({ settings: true });
        window.KFocus?.rest(el);
      };
    });
    if (BP && BP.wire) BP.wire(el);
    if (PC()) PC().wire(el);
    if (window.LaunchPanel && LaunchPanel.paintTabActions) LaunchPanel.paintTabActions();
    if (!held) drawnTiming = {stored, r, runCtx};
  }

  // A workload measured elsewhere, an NCU profile's counters (outputpane_profile.js ncuSolWork), written as the
  // speed of light's workload for the run this tab shows. The workload is kept per launch (solSubject), so that run
  // must be the profile's function at the same grid, block and shared memory. It turns the automatic method on,
  // which is the one that reads these counts. Returns null once written, else why not, in words for the button.
  function setSolWork(work, from) {
    const run = storedShown(CUR) || (CUR.run && CUR.run.ok === true ? CUR.run : null);
    if (!run) return "time this kernel once first";
    const fn = run.function || (CUR.runCtx || {}).fn;
    if (from && from.fn && fn && from.fn !== fn) return "Timing shows another function";
    const why = launchMismatch(run, (from && from.launch) || {});
    if (why) return why;
    const subject = solSubject(run);
    if (!subject) return "the timed run records no launch";
    const all = Object.assign({}, KSettings.get("output.sol.workloads"));
    const entry = Object.assign({}, all[subject] || {});
    for (const res of SOL_RESOURCES) {
      const total = (work || {})[res.key];
      if (!num(total) || total < 0) continue;
      // the largest unit that keeps the number at 1 or more, so the box reads 40.89 MFLOP and not 0.04089 GFLOP
      const units = Object.keys(res.units).sort((a, b) => res.units[b] - res.units[a]);
      const unit = units.find((u) => total >= res.units[u]) || units[units.length - 1];
      entry[res.key] = { value: String(Number((total / res.units[unit]).toPrecision(12))), unit, basis: "total" };
    }
    all[subject] = entry;
    KSettings.set("output.sol.workloads", all);
    if (solMode(solConfig()) !== "auto") KSettings.set("output.sol.mode", "auto");
    if (!KSettings.get("output.sol.enabled")) KSettings.set("output.sol.enabled", true);
    return null;
  }

  const API = { bind, setSolWork, SOL_KEYS, ACROSS_RUNS, l2Label, steadiness, noiseOf, changeClass, prevClass, prevOnThisGpu, prevNoise,
                serverPrev, serverCompare, peaksRow, peakButtonsHtml, solMetrics, solMode, solReady,
                solHtml, solConfig, solResolve, solSubject, launchedThreads, bufferFootprint, solQuantity, autoSolMetrics, solControlsHtml, solCardHtml,
                planBytes, timingControlsHtml, phasedState, paintTiming, pairCardHtml, pairHeadline, timingHtml,
                storedLineHtml, runTimed, storedShown, launchMismatch, profileWorkFor, profileWords };
  if (typeof window !== "undefined") window.TimingPane = API;
  // the plan's bench changed (a saved setting, an edit of the plan's text, another kernel): the settings show it
  if (typeof document !== "undefined" && document.addEventListener)
    document.addEventListener("kscope:plan-bench", () => {
      if (window.KBenchForm) KBenchForm.planChanged();
      if (tabEl("timing")) paintTiming({settings:true});
    });
  // A focus is a Tab's only while the Tab key is down, and only the first one: a script's focus(), a label or a
  // return to the window leaves the caret where Chromium last had it, not the value selected whole. A Tab whose
  // keyup lands outside the window ends with the window's blur.
  let tabbing = false;
  if (typeof document !== "undefined" && document.addEventListener) {
    document.addEventListener("keydown", e => { tabbing = e.key === "Tab"; }, true);
    for (const type of ["keyup", "pointerdown"]) document.addEventListener(type, () => { tabbing = false; }, true);
    if (typeof window !== "undefined") window.addEventListener("blur", () => { tabbing = false; });
  }
  if (typeof module === "object" && module.exports) module.exports = API;
})();
