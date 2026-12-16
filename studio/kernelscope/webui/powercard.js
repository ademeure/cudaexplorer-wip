// The Timing tab's power: the power summary on each timing card, the vs-ref
// strip's power words, and the Power & clocks card, which draws a timed run's power, clocks, temperature, throttle and
// per-interval time per launch, with the phases shaded and the flags as marks, and a pair's or a Compare's two sides
// over each other. The serve computes every number (timing_verdict.power_summary, the compact phased summary, the
// interval table and the raw series that power_get returns); this file only lays them out. The card fetches the table
// and the series through power_get when it opens, and reuses KtModel.populationPlot's min/max downsampling as a pure
// function (downsample below), never the Warp timeline's widget.
(function () {
  "use strict";
  const KElapsed = typeof module === "object" && module.exports ? require("./elapsed.js") : window.KElapsed;
  const _esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // the Timing tab's own µs rule (outputpane_render.js fmtUs), until timingpane.js binds the shipped one
  let esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s) : _esc;
  let fmtUs = (us) => (typeof us !== "number" || !isFinite(us)) ? "?"
    : us >= 1000 ? (us / 1000).toFixed(3) + " ms" : us.toFixed(2) + " µs";
  // timingpane.js's words for a benchmark block's L2 preparation, until it binds them
  let l2Label = (b) => (b && b.l2_mode ? String(b.l2_mode).replace(/_/g, " ") : "the plan's preparation");
  function bind(h) {
    if (h && typeof h.esc === "function") esc = h.esc;
    if (h && typeof h.fmtUs === "function") fmtUs = h.fmtUs;
    if (h && typeof h.l2Label === "function") l2Label = h.l2Label;
  }
  const num = (v) => typeof v === "number" && Number.isFinite(v);
  const W = typeof window !== "undefined" ? window : {};

  // ── printing the serve's numbers ─────────────────────────────────────────────────────────────────────────────────
  const int = (v) => Math.round(v).toLocaleString("en-US");
  // three significant digits, decimals never hex
  function sig(v) {
    const a = Math.abs(v);
    return a >= 100 ? int(v) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : String(Number(v.toPrecision(3)));
  }
  const pct = (v) => Math.round(v * 100) + " %";
  const words = (r) => String(r).replace(/_/g, " ");
  const MISSING = "—";

  // One power summary (timing_verdict.power_summary) as labelled cells: mean and max W, the energy where it is valid,
  // the SM clock before and after, the throttle reasons and the busy share. A value the serve names missing is a dash
  // whose hover says why. `phased`: the summary describes the measured phase, else the timed window.
  function cells(p, phased) {
    if (!p || typeof p !== "object") return [];
    if (p.state !== "sampled")
      return [{ k: "power", v: MISSING, miss: `no power reading (${p.state || "unknown"}): ${p.why || "no reason given"}` }];
    const where = phased ? "the measured phase" : "the timed window";
    const miss = p.missing && typeof p.missing === "object" ? p.missing : {};
    const out = [];
    out.push(num(p.mean_w) ? { k: "mean power", v: int(p.mean_w) + " W", tip: `board power averaged over ${where}` +
      (phased ? ", from the driver's power samples" : "") + (num(p.rounds) ? `; the median of ${p.rounds} rounds` : "") }
      : { k: "mean power", v: MISSING, miss: "the serve gave no mean power" });
    if (num(p.max_w)) out.push({ k: "max power", v: int(p.max_w) + " W", tip: `the highest power reading in ${where}` });
    if (num(p.energy_per_launch_mj))
      out.push({ k: "energy", v: sig(p.energy_per_launch_mj) + " mJ/launch",
                 tip: "board energy per launch over the measured phase, from the driver's power samples" +
                   (num(p.rounds) ? `; the median of ${p.rounds} rounds` : "") });
    else if (num(p.energy_mj))
      out.push({ k: "energy", v: sig(p.energy_mj / 1000) + " J", tip: "the energy counter's reading over the timed window" });
    else out.push({ k: "energy", v: MISSING, miss: miss.energy || "no energy reading" });
    const sm = Array.isArray(p.sm_mhz) ? p.sm_mhz : null;
    if (sm && (num(sm[0]) || num(sm[1])))
      out.push({ k: "SM clock", v: (num(sm[0]) ? int(sm[0]) : MISSING) + " → " + (num(sm[1]) ? int(sm[1]) : MISSING) + " MHz",
                 tip: phased ? "the SM clock as the measured phase began and as it ended" +
                   (num(p.rounds) ? `, each the median of ${p.rounds} rounds` : "")
                   : "the SM clock read before and after the timed launches" });
    else out.push({ k: "SM clock", v: MISSING, miss: miss.sm_mhz || "the SM clock was not read" });
    // "none" only where the serve has shares from polls that saw no reason; no shares and no reasons is a reading
    // the block does not have, so a dash
    const read = p.throttle_shares && typeof p.throttle_shares === "object";
    const shares = read ? Object.entries(p.throttle_shares)
      .filter(([, v]) => num(v) && v > 0).sort((a, b) => b[1] - a[1]) : [];
    const pooled = num(p.rounds) ? `, each the median of ${p.rounds} rounds` : "";
    // the reasons that do not slow the clocks, which the serve keeps apart (throttle_quiet)
    const quiet = Object.entries(p.throttle_quiet && typeof p.throttle_quiet === "object" ? p.throttle_quiet : {})
      .filter(([, v]) => num(v) && v > 0);
    const also = quiet.length ? "; also set, without slowing the clocks: " +
      quiet.map(([r, v]) => `${words(r)} ${pct(v)}`).join(", ") : "";
    if (shares.length)
      out.push({ k: "throttle", v: words(shares[0][0]) + " " + pct(shares[0][1]) + (shares.length > 1 ? ` +${shares.length - 1}` : ""),
                 tip: "the share of the clocks-event polls with each reason that slows the clocks set" + pooled + ": " +
                   shares.map(([r, v]) => `${words(r)} ${pct(v)}`).join(", ") + also });
    else if (Array.isArray(p.throttle) && p.throttle.length)
      out.push({ k: "throttle", v: p.throttle.map(words).join(", "), tip: "clocks-event reasons seen during " + where });
    else if (read) out.push({ k: "throttle", v: "none", tip: (num(p.rounds)
      ? `the clocks-event reasons were polled, and each slowing reason's median share over the ${p.rounds} rounds is 0`
      : "the clocks-event reasons were polled, and none that slows the clocks was set") + also });
    else if (Array.isArray(p.throttle))
      out.push({ k: "throttle", v: "none", tip: "the sampler polls the clocks-event reasons every tick, and none " +
                 "that slows the clocks was set during " + where });
    else out.push({ k: "throttle", v: MISSING, miss: "not read: the block lists no clocks-event reason, and it does " +
                    "not say whether the reasons were polled" });
    if (num(p.busy))
      out.push({ k: "busy", v: pct(p.busy), tip: phased ? "the measured GPU time over the measured phase's length"
        : "the share of the power window the GPU spent in the timed launches" });
    return out;
  }
  const cellHtml = (c) => `<div${c.tip || c.miss ? ` title="${esc(c.miss || c.tip)}" data-tip="help"` : ""}>` +
    `<dt>${esc(c.k)}</dt><dd${c.miss ? ` class="tm-pw-miss"` : ""}>${esc(c.v)}</dd></div>`;
  const isPhased = (b) => !!(b && b.phased && (Array.isArray(b.phased) ? b.phased.length : typeof b.phased === "object"));

  /** The power cells under a single run's time: `p` is the reply's timing.power, `b` its benchmark. */
  function summaryHtml(p, b) {
    const cs = cells(p, isPhased(b));
    if (!cs.length) return "";
    return `<div class="tm-pw-sum" aria-label="Power"><div class="tm-pw-h">power <span class="tm-dim">` +
      `${isPhased(b) ? "measured phase" : "timed window"}</span></div><dl class="tm-stats tm-pw-stats">` +
      cs.map(cellHtml).join("") + `</dl></div>`;
  }
  /** Each side's power on one line, for a Compare or a pair: rows [{who, cls, p, phased}]. */
  function sidesHtml(rows) {
    const shown = (rows || []).filter((r) => r && r.p && typeof r.p === "object");
    if (!shown.length) return "";
    return `<div class="tm-pw-sides" aria-label="Power per side">` + shown.map((r) =>
      `<div class="tm-pw-side"><span class="tm-pw-who${r.cls ? " " + r.cls : ""}">${esc(r.who)}</span>` +
      `<dl class="tm-pw-inline">${cells(r.p, r.phased).map(cellHtml).join("")}</dl></div>`).join("") + `</div>`;
  }
  /** One side's power in plain words, for a hover. */
  function lineText(p, phased) {
    return cells(p, phased).map((c) => `${c.k} ${c.v}${c.miss ? ` (${c.miss})` : ""}`).join(", ");
  }
  /** The vs-ref strip's power words (ref_compare's perf.power: ref and cur), for the perf chip's hover. */
  function notesText(pw, phased) {
    if (!pw || typeof pw !== "object") return "";
    const out = [];
    if (pw.ref) out.push("power, ref: " + lineText(pw.ref, phased));
    if (pw.cur) out.push("power, current: " + lineText(pw.cur, phased));
    return out.join("\n");
  }
  /** The vs-ref panel's power section. */
  function panelHtml(pw, phased) {
    if (!pw || typeof pw !== "object" || !(pw.ref || pw.cur)) return "";
    return `<div class="rfp-sec"><div class="rfp-mut">power${phased ? ", measured phase (back to back, L2 carried over)" : ""}</div>` +
      sidesHtml([{ who: "ref", p: pw.ref, phased }, { who: "current", p: pw.cur, phased }]) + `</div>`;
  }

  // ── min/max downsampling: KtModel.populationPlot as a pure function ───────────────────────────────────────────────
  // points [{t, v}] (sorted, a held step each) -> at most ~4 points per pixel column, each column's first, lowest,
  // highest and last kept, so a narrow peak survives. A missing value splits the series and each piece is thinned
  // apart; the ends are clamped to the piece's own span, because the plot reads 0 before its first point.
  function downsample(points, width, plot) {
    const fn = plot || (W.KtModel && W.KtModel.populationPlot);
    const pts = (points || []).filter((p) => p && num(p.t));
    if (!fn || pts.length <= 4 * Math.max(1, width)) return pts.filter((p) => num(p.v));
    const out = [];
    let piece = [];
    const flush = () => {
      if (!piece.length) return;
      const lo = piece[0].t, hi = piece[piece.length - 1].t;
      if (hi > lo) {
        const curve = { points: piece.map((p) => ({ t: p.t, active: p.v, src: p })) };
        for (const q of fn(curve, lo, hi, width)) out.push(q.src || { t: q.t, v: q.active });
      } else out.push(...piece);
      piece = [];
    };
    for (const p of pts) { if (num(p.v)) piece.push(p); else flush(); }
    flush();
    return out;
  }

  // ── the readings and the table, on one time base (seconds after the start of setup) ──────────────────────────────
  /** A power_get series body (bench_power_raw@2, or @1 for an unphased window) as plain lists. */
  function readingsOf(body) {
    if (!body || typeof body !== "object") return null;
    const pd = (body.polled && body.polled.data) || body.data || {};
    const ts = Array.isArray(pd.t_us) ? pd.t_us : [];
    const col = (name, scale) => {
      const vs = Array.isArray(pd[name]) ? pd[name] : [];
      const out = [];
      for (let i = 0; i < ts.length && i < vs.length; i++)
        if (num(ts[i]) && num(vs[i])) out.push({ t: ts[i] / 1e6, v: vs[i] * scale });
      return out.sort((a, b) => a.t - b.t);
    };
    const d = body.driver || {};
    const driver = [];
    (Array.isArray(d.t_us) ? d.t_us : []).forEach((t, i) => {
      const mw = (d.mw || [])[i];
      if (num(t) && num(mw)) driver.push({ t: t / 1e6, v: mw / 1000 });
    });
    driver.sort((a, b) => a.t - b.t);
    // The window each driver sample averages ends at its stamp (design §7.2). Until a measured model replaces it, the
    // serve's working window is this run's median driver sample spacing with no delay (kerneltools phased_stats
    // _driver_model), and the card takes the same, from the same samples.
    const gaps = driver.slice(1).map((p, i) => p.t - driver[i].t).filter((g) => g > 0).sort((a, b) => a - b);
    const driverW = gaps.length ? gaps[Math.floor(gaps.length / 2)] : null;
    const phases = (Array.isArray(body.phases) ? body.phases : [])
      .filter((p) => p && num(p.t0_us) && num(p.t1_us) && p.t1_us >= p.t0_us)
      .map((p) => ({ name: String(p.name), t0: p.t0_us / 1e6, t1: p.t1_us / 1e6 }));
    // the poll reads power, the SM clock and the reasons every tick; a column the poll did not add is read at the
    // phase edges only, so its value between two reads is held, not fresh
    const extra = Array.isArray((body.poll || {}).extra) ? body.poll.extra : [];
    const fresh = new Set(["mw", "sm_mhz", "reasons", ...extra]);
    return { kind: body.kind || null, phases, driver, driverW, power: col("mw", 1 / 1000), sm: col("sm_mhz", 1),
             mem: col("mem_mhz", 1), temp: col("temp_c", 1), fresh,
             windowMs: num((body.window || {}).ms) ? body.window.ms : null };
  }
  /** A power_get interval table as one object per row. */
  function rowsOf(ans) {
    if (!ans || !Array.isArray(ans.columns) || !Array.isArray(ans.rows)) return [];
    return ans.rows.filter(Array.isArray).map((r) => Object.fromEntries(ans.columns.map((c, i) => [c, r[i]])))
      .filter((r) => num(r.t0) && num(r.t1));
  }
  const FLAG_WORDS = {
    unsettled: "power or temperature had not settled when the measured phase began",
    baseline_unsettled: "the idle baseline had not settled",
    gapped: "the GPU ran out of queued launches during the measured phase",
    possibly_gapped: "the GPU may have run out of queued launches",
    start_gap: "a gap after the idle warm-up, before the first measured launch",
    possible_start_gap: "possibly a gap after the idle warm-up",
    edge_overlap: "the phase edge's sensor reads were still running as the measured launches began",
    clock_fit_rejected: "the GPU clock fit was rejected; times are placed from host times",
    clock_fit_unverified: "the GPU clock fit could hide a step longer than a tenth of an interval",
    launch_exceeds_interval: "one launch is longer than the interval",
    pilot_short: "the pilot's chain stayed short",
    pool_overlap: "a worker pool refill overlapped the run",
    dev_hook: "a dev hook disturbed the measured phase",
  };
  const flagText = (f) => (FLAG_WORDS[f] ? `${f}: ${FLAG_WORDS[f]}` : String(f));

  // The value at t0 is the last reading at or before it; later readings start their own step.
  function within(points, x0, x1) {
    let start = null;
    const out = [];
    for (const p of points || []) { if (p.t <= x0) start = p; else if (p.t < x1) out.push(p); }
    return (start ? [Object.assign({}, start, { t: x0 })] : []).concat(out);
  }
  // A lane's drawing range: its readings with a margin above and below, never narrower than `floor` (a span its
  // instrument cannot tell apart, such as the event timer's resolution per launch). Only the readings are labelled.
  const range = (vals, floor) => {
    const vs = vals.filter(num);
    if (!vs.length) return null;
    let lo = Math.min(...vs), hi = Math.max(...vs);
    const f = num(floor) && floor > 0 ? floor : 0;
    if (hi - lo < f) { const mid = (lo + hi) / 2; lo = mid - f / 2; hi = mid + f / 2; }
    const pad = (hi - lo) * 0.12 || Math.max(1, Math.abs(hi) * 0.02);
    return [lo - pad, hi + pad];
  };
  // The lanes a chart always has: one phased trace all six, two traces (a Compare's or a pair's sides) power, time per
  // launch and the SM clock when phased, else power and the SM clock, and an unphased window power and the SM clock.
  function laneKeys(n, phased) {
    if (n > 1) return phased ? ["power", "launch", "sm"] : ["power", "sm"];
    return phased ? ["power", "launch", "sm", "mem", "temp", "throttle"] : ["power", "sm"];
  }
  /**
   * The chart of one or two traces, pure: each trace {who, cls, rows (rowsOf), rd (readingsOf), phases (the compact
   * summary's phases), flags (its measured flags)}. One trace draws on the run's own clock, from the start of its first
   * phase (pre) or, unphased, from the power window's opening; two phased traces draw their measured phases, each from
   * its first measured launch, and two unphased ones their power windows, each from its opening.
   */
  function chartModel(traces, o) {
    o = o || {};
    const many = traces.length > 1;
    const phasedRows = traces.some((tr) => tr.rows.length);
    const shift = (tr) => many && tr.rows.length ? tr.rows[0].t0 : 0;
    // the span: pre to post (setup and teardown are outside the phases, design §3), else the intervals, else the
    // power window (an unphased series counts from the window's opening), else the readings
    let from = null;
    const spanOf = (tr) => {
      const ph = ((tr.rd && tr.rd.phases) || []).filter((p) => p.name !== "setup" && p.name !== "teardown");
      if (ph.length) { from = from || `from the start of ${ph[0].name}`; return [ph[0].t0, ph[ph.length - 1].t1]; }
      if (tr.rows.length) { from = from || "from the first measured launch"; return [tr.rows[0].t0, tr.rows[tr.rows.length - 1].t1]; }
      if (tr.rd && num(tr.rd.windowMs)) { from = from || "from the power window's opening"; return [0, tr.rd.windowMs / 1000]; }
      const all = tr.rd ? [...tr.rd.driver, ...tr.rd.power, ...tr.rd.sm] : [];
      if (all.length) from = from || "from the first reading";
      return all.length ? [Math.min(...all.map((p) => p.t)), Math.max(...all.map((p) => p.t))] : null;
    };
    let x0 = Infinity, x1 = -Infinity;
    for (const tr of traces) {
      const s = spanOf(tr);
      if (!s) continue;
      x0 = Math.min(x0, s[0] - shift(tr)); x1 = Math.max(x1, s[1] - shift(tr));
    }
    // two sides compare their measured phases, on one clock from each side's first measured launch: the phases before
    // it differ in length per side and round, and only the measured phase has both sides' intervals to set side by side
    const lens = traces.map((tr) => (tr.rows.length ? tr.rows[tr.rows.length - 1].t1 - tr.rows[0].t0 : 0));
    if (many && Math.max(0, ...lens) > 0) { x0 = 0; x1 = Math.max(...lens); }
    if (many) x0 = Math.min(x0, 0);
    if (!(x1 > x0)) { x0 = 0; x1 = 1; }
    const axisWords = many ? (phasedRows ? "0 = each side's first measured launch" : "0 = when each side's power window opened")
      : from || "";
    const X = (t) => +(((t - x0) / (x1 - x0)) * 1000).toFixed(1);
    // a time on the card's own axis (seconds after its left edge), for a hover; one before the edge says so
    const axisT = (t) => (t >= x0 - 5e-4 ? `${Math.max(0, t - x0).toFixed(3)} s on the chart's clock`
      : `${(x0 - t).toFixed(3)} s before the chart begins`);
    const width = o.width || 1000;
    const phaseBands = [];
    const first = traces[0];
    if (!many && first.rd)
      for (const p of first.rd.phases) {
        if (p.name === "setup" || p.name === "teardown" || p.t1 <= x0 || p.t0 >= x1) continue;
        const c = (first.phases || []).find((q) => q && q.name === p.name) || {};
        phaseBands.push({ name: p.name, a: X(Math.max(p.t0, x0)), b: X(Math.min(p.t1, x1)), t0: p.t0, t1: p.t1,
                          summary: c });
      }
    else if (many) {
      const len = Math.max(0, ...lens);
      if (len > 0) phaseBands.push({ name: "measured", a: X(0), b: X(len), t0: 0, t1: len, summary: {} });
    }
    // every lane of the mode is drawn, empty when it has no reading, so the card's height never depends on its data
    const keys = o.keys || laneKeys(traces.length, phasedRows);
    const lanes = [];
    const lane = (key, label, unit, h, series, floor) => {
      if (!keys.includes(key)) return;
      const vals = [];
      series.forEach((s) => (s.pts || s.segs || []).forEach((p) => vals.push(p.v)));
      const r = range(vals, floor);
      const vs = vals.filter(num);
      lanes.push({ key, label, unit, h, lo: r ? r[0] : null, hi: r ? r[1] : null, series: r ? series : [],
                   // the readings' own range, the only one a label states
                   rlo: vs.length ? Math.min(...vs) : null, rhi: vs.length ? Math.max(...vs) : null });
    };
    // power: the per-interval means (steps over each interval), the driver's samples (each over the window it averages,
    // ending at its stamp) and the polled reading (held from each poll); one trace also gets each phase's mean
    const pw = [], hits = [], marks = [];
    for (const tr of traces) {
      const sh = shift(tr);
      const iv = tr.rows.filter((r) => num(r.power_w)).map((r) => ({ t: r.t0 - sh, t1: r.t1 - sh, v: r.power_w, r }));
      if (iv.length) pw.push({ cls: "tm-pw-int" + (tr.cls ? " " + tr.cls : ""), kind: "intervals", pts: iv });
      // a single run draws its readings, and so do two sides with no intervals to draw (an unphased Compare or pair)
      if (tr.rd && (!many || !iv.length)) {
        const w = tr.rd.driverW;
        const lo = x0 + sh, hi = x1 + sh;
        let drv = [];
        if (num(w) && w > 0) {
          drv = downsample(tr.rd.driver.filter((p) => p.t > lo && p.t - w < hi), width)
            .map((p) => ({ t: Math.max(p.t - w, lo) - sh, t1: Math.min(p.t, hi) - sh, v: p.v }))
            .filter((p) => p.t1 > p.t);
          if (drv.length) pw.unshift({ cls: "tm-pw-drv" + (many && tr.cls ? " " + tr.cls : ""), kind: "intervals",
                                       pts: drv, w });
        }
        // the polled reading: always for one trace, and for a side whose driver buffer gave no series to draw
        if (!many || !drv.length) {
          const poll = downsample(within(tr.rd.power, lo, hi), width).map((p) => ({ t: p.t - sh, v: p.v }));
          if (poll.length) pw.unshift({ cls: "tm-pw-poll" + (many && tr.cls ? " " + tr.cls : ""), kind: "steps",
                                        pts: poll, tEnd: x1 });
        }
      }
      if (!many)
        for (const b of phaseBands)
          if (num(b.summary.mean_w)) pw.push({ cls: "tm-pw-mean", kind: "intervals",
                                                pts: [{ t: b.t0 < x0 ? x0 : b.t0, t1: b.t1 > x1 ? x1 : b.t1, v: b.summary.mean_w }] });
      for (const p of iv)
        hits.push({ lane: "power", a: X(p.t), b: X(p.t1), who: tr.who,
                    title: `${tr.who ? tr.who + ", " : ""}interval ${p.r.i}: ${int(p.v)} W, the mean of ` +
                      `${num(p.r.power_n) ? p.r.power_n : "?"} driver samples covering ` +
                      `${num(p.r.power_cover) ? pct(p.r.power_cover) : "?"} of it` +
                      (num(tr.rd && tr.rd.driverW) ? `, each drawn over the serve's working window of ` +
                        `${sig(tr.rd.driverW * 1000)} ms before its stamp (this run's median driver sample spacing, ` +
                        "not a measured window)" : "") + "." + (o.note ? " " + o.note : "") });
    }
    lane("power", "power", "W", 64, pw);
    // time per launch, per interval: back to back, L2 carried over. Its lane is never narrower than the event
    // timer's resolution per launch (each row's resolution over its launches), below which two times are one.
    const tl = [];
    let res = null;
    for (const tr of traces) {
      const sh = shift(tr);
      const iv = tr.rows.filter((r) => num(r.per_launch_us))
        .map((r) => ({ t: r.t0 - sh, t1: r.t1 - sh, v: r.per_launch_us, r }));
      if (iv.length) tl.push({ cls: "tm-pw-int" + (tr.cls ? " " + tr.cls : ""), kind: "intervals", pts: iv });
      for (const p of iv) {
        if (num(p.r.resolution_us) && num(p.r.launches) && p.r.launches > 0)
          res = Math.max(res || 0, p.r.resolution_us / p.r.launches);
        const fl = (Array.isArray(p.r.flags) ? p.r.flags : []).filter((f) => !String(f).startsWith("stale:"));
        hits.push({ lane: "launch", a: X(p.t), b: X(p.t1), who: tr.who,
                    title: `${tr.who ? tr.who + ", " : ""}interval ${p.r.i}: ${fmtUs(p.v)} per launch, ` +
                      `${num(p.r.launches) ? int(p.r.launches) : "?"} launches back to back, L2 carried over` +
                      (num(p.r.resolution_us) ? `; the interval's resolution ${fmtUs(p.r.resolution_us)}` : "") +
                      (fl.length ? `. Flagged ${fl.map(flagText).join("; ")}` : "") });
        if (fl.length) marks.push({ lane: "launch", x: X(p.t), title: `${tr.who ? tr.who + ", " : ""}interval ${p.r.i}: ` +
                                    fl.map(flagText).join("; ") });
      }
    }
    lane("launch", "time per launch", "µs", 34, tl, res);
    // the clocks and the temperature: held steps from each reading's own time. A column the poll did not read every
    // tick is drawn held (dashed) between its reads, and so is each stretch the interval table marks held: a value
    // unchanged since an earlier read, or a stale one read at a phase edge, up to where it was used.
    const held = (key, label, unit, pick, col, startCol, endCol) => {
      const ss = [];
      for (const tr of traces) {
        const sh = shift(tr);
        // A column the poll reads every tick: a read that changed the value starts a fresh stretch (solid) to the
        // next read, and a read that returned the same value a held one (dashed), unchanged since an earlier read.
        // A column read only at the phase edges is held all through. Marked over the whole series, then cut.
        const polled = tr.rd ? tr.rd.fresh.has(col) : false;
        const series = tr.rd ? tr.rd[pick].map((p, i, a) => ({ t: p.t, v: p.v,
                                                               fresh: polled && (i === 0 || p.v !== a[i - 1].v) })) : [];
        let pts = within(series, x0 + sh, x1 + sh).map((p) => ({ t: p.t - sh, v: p.v, fresh: p.fresh }));
        if (!pts.length && tr.rows.length) {
          // no series: each interval's start and end cells at their own read times, each fresh unless the table
          // says it was unchanged since an earlier read or read stale at a phase edge
          const cell = (r, c, tDef) => {
            if (!num(r[c])) return null;
            const ts = (r.t_sample || {})[c], u = (r.unchanged_since || {})[c];
            const stale = (Array.isArray(r.flags) ? r.flags : []).includes("stale:" + c);
            return { t: (num(ts) ? Math.max(ts, r.t0) : tDef) - sh, v: r[c],
                     fresh: !stale && !(num(u) && num(ts) && ts > u) };
          };
          pts = tr.rows.flatMap((r) => [cell(r, startCol, r.t0), cell(r, endCol, r.t1)]).filter(Boolean)
            .sort((a, b) => a.t - b.t);
        }
        pts = downsample(pts, width);
        const cls = "tm-pw-held" + (tr.cls ? " " + tr.cls : "");
        const solid = [], dashed = [];
        pts.forEach((p, i) => {
          const t1 = i + 1 < pts.length ? pts[i + 1].t : x1;
          if (t1 > p.t) (p.fresh ? solid : dashed).push({ t: p.t, t1, v: p.v });
        });
        if (pts.length) {
          // a step's rise is drawn as the read that made it: solid for a fresh read, dashed for a held one
          const rises = pts.map((p, i) => (i && p.v !== pts[i - 1].v ? { t: p.t, from: pts[i - 1].v, to: p.v, fresh: p.fresh }
            : null)).filter(Boolean);
          ss.push({ cls, kind: "segs", segs: solid, rises: rises.filter((r) => r.fresh) });
          if (dashed.length || rises.some((r) => !r.fresh))
            ss.push({ cls: cls + " tm-pw-stale", kind: "segs", segs: dashed, rises: rises.filter((r) => !r.fresh) });
        }
        if (!many)
          for (const r of tr.rows) {
            if (!num(r[startCol])) continue;
            const u = (r.unchanged_since || {})[startCol], age = (r.age_ms || {})[startCol];
            const stale = (Array.isArray(r.flags) ? r.flags : []).includes("stale:" + startCol);
            hits.push({ lane: key, a: X(r.t0 - sh), b: X(r.t1 - sh),
                        title: `interval ${r.i}: ${int(r[startCol])} ${unit} as it began` +
                          (num(age) ? `, read ${sig(age)} ms before` : "") +
                          (stale ? " at a phase edge: stale, not a fresh reading" : "") +
                          (num(u) ? `; unchanged since ${axisT(u - sh)}, so held, not fresh` : "") });
          }
      }
      lane(key, label, unit, 30, ss);
    };
    held("sm", "SM clock", "MHz", "sm", "sm_mhz", "sm_mhz_start", "sm_mhz_end");
    held("mem", "memory clock", "MHz", "mem", "mem_mhz", "mem_mhz_start", "mem_mhz_end");
    held("temp", "temperature", "°C", "temp", "temp_c", "temp_c_start", "temp_c_end");
    // throttle: each phase's and each interval's share of polls with a clocks-event reason set (the serve's shares)
    const th = [];
    if (!many) {
      // the reasons that do not slow the clocks, as the serve's compact phases keep them apart (throttle_quiet):
      // never a bar, named in the hover as also set
      const quietOf = (q) => Object.entries(q && typeof q === "object" ? q : {}).filter(([, v]) => num(v) && v > 0);
      const quietNames = new Set((first.phases || []).flatMap((ph) => quietOf(ph && ph.throttle_quiet).map(([r]) => r)));
      const also = (q) => (q.length ? "; also set, without slowing the clocks: " +
        q.map(([r, v]) => `${words(r)} ${pct(v)} of polls`).join(", ") : "");
      for (const b of phaseBands) {
        const sh = Object.entries((b.summary || {}).throttle || {}).filter(([, v]) => num(v) && v > 0);
        if (sh.length) th.push({ a: b.a, b: b.b, v: Math.max(...sh.map(([, v]) => v)),
                                 title: `${b.name}: ` + sh.map(([r, v]) => `${words(r)} ${pct(v)} of polls`).join(", ") +
                                   also(quietOf((b.summary || {}).throttle_quiet)) });
      }
      for (const r of first.rows) {
        const all = Object.entries(r.reasons && typeof r.reasons === "object" ? r.reasons : {}).filter(([, v]) => num(v) && v > 0);
        const sh = all.filter(([k]) => !quietNames.has(k)), q = all.filter(([k]) => quietNames.has(k));
        if (sh.length) th.push({ a: X(r.t0), b: X(r.t1), v: Math.max(...sh.map(([, v]) => v)), thin: true,
                                 title: `interval ${r.i}: ` + sh.map(([k, v]) => `${words(k)} ${pct(v)} of polls`).join(", ") +
                                   also(q) });
      }
    }
    if (keys.includes("throttle")) lanes.push({ key: "throttle", label: "throttle", unit: "", h: 16, lo: 0, hi: 1, bars: th, series: [] });
    // the measured flags as marks at the start of the measured phase
    const meas = phaseBands.find((b) => b.name === "measured");
    for (const tr of traces)
      if (Array.isArray(tr.flags) && tr.flags.length && meas)
        marks.push({ lane: "phases", x: meas.a, title: (tr.who ? tr.who + ": " : "") + tr.flags.map(flagText).join("; ") });
    const driverW = (traces.find((tr) => tr.rd && num(tr.rd.driverW)) || { rd: {} }).rd.driverW;
    return { x0, x1, X, many, phaseBands, lanes, hits, marks, axisWords, driverW: num(driverW) ? driverW : null };
  }

  // what each lane draws; the numbers a hover states come from the run's own data (chartHtml adds them)
  const LANE_TIPS = {
    power: "Per interval: the mean of the driver's power samples in it (steps). Thin: the driver's samples, each drawn " +
      "over the window it averages, which ends at its stamp; dotted: the polled reading (GetPowerUsage), held from " +
      "each poll; dashed: each phase's mean.",
    launch: "Each interval's GPU time per launch: the launches run back to back, L2 carried over.",
    sm: "The SM clock as polled, held from each reading; dashed where the interval table marks it unchanged since an " +
      "earlier read.",
    mem: "The memory clock, held from each reading; dashed where it was read only at the phase edges or was unchanged " +
      "since an earlier read.",
    temp: "The GPU temperature, held from each reading; dashed where it was read only at the phase edges or was " +
      "unchanged since an earlier read.",
    throttle: "The share of polls with a clocks-event reason set, per phase and per interval.",
  };
  function laneSvg(m, lane) {
    const H = lane.h, pad = 3;
    if (lane.lo == null && !(lane.bars || []).length) {
      return `<svg class="tm-pw-svg" viewBox="0 0 1000 ${H}" preserveAspectRatio="none" style="height:${H}px" ` +
        `role="img" aria-label="${esc(lane.label + ": no reading")}">` + m.phaseBands.map((b, i) =>
          `<rect class="tm-pw-band${i % 2 ? " tm-pw-band-b" : ""}" x="${b.a}" y="0" width="${Math.max(0, b.b - b.a).toFixed(1)}" height="${H}"/>`)
          .join("") + `</svg>`;
    }
    const Y = (v) => +(H - pad - ((v - lane.lo) / (lane.hi - lane.lo)) * (H - 2 * pad)).toFixed(1);
    const bands = m.phaseBands.map((b, i) => `<rect class="tm-pw-band${i % 2 ? " tm-pw-band-b" : ""}${b.name === "measured" ? " tm-pw-band-m" : ""}" ` +
      `x="${b.a}" y="0" width="${Math.max(0, b.b - b.a).toFixed(1)}" height="${H}"/>`).join("");
    let paths = "";
    for (const s of lane.series || []) {
      let d = "";
      if (s.kind === "intervals") {
        for (const p of s.pts) d += `M${m.X(p.t)} ${Y(p.v)}H${m.X(p.t1)}`;
      } else if (s.kind === "segs") {
        // held steps cut into read and held stretches; the read ones carry the step's rise at each new reading
        for (const p of s.segs) d += `M${m.X(p.t)} ${Y(p.v)}H${m.X(p.t1)}`;
        for (const r of s.rises || []) d += `M${m.X(r.t)} ${Y(r.from)}V${Y(r.to)}`;
      } else if (s.pts.length) {
        const p0 = s.pts[0];
        d = `M${m.X(p0.t)} ${Y(p0.v)}`;
        for (let i = 1; i < s.pts.length; i++) d += `H${m.X(s.pts[i].t)}V${Y(s.pts[i].v)}`;
        d += `H${m.X(s.tEnd != null ? s.tEnd : m.x1)}`;
      }
      if (d) paths += `<path class="${esc(s.cls)}" d="${d}" vector-effect="non-scaling-stroke"/>`;
    }
    const bars = (lane.bars || []).map((b) => `<rect class="tm-pw-thr${b.thin ? " tm-pw-thr-i" : ""}" x="${b.a}" ` +
      `y="${b.thin ? 0 : 2}" width="${Math.max(0.6, b.b - b.a).toFixed(1)}" height="${b.thin ? 2 : H - 2}" ` +
      `style="opacity:${(0.15 + 0.85 * b.v).toFixed(2)}" title="${esc(b.title)}" data-tip="help"/>`).join("");
    const hits = m.hits.filter((h) => h.lane === lane.key).map((h) => `<rect class="tm-pw-hit" x="${h.a}" y="0" ` +
      `width="${Math.max(0.6, h.b - h.a).toFixed(1)}" height="${H}" title="${esc(h.title)}" data-tip="help"/>`).join("");
    const mk = m.marks.filter((k) => k.lane === lane.key);
    const marks = mk.map((k) => `<line class="tm-pw-flagline" x1="${k.x}" ` +
      `x2="${k.x}" y1="0" y2="${H}" vector-effect="non-scaling-stroke"/>`).join("");
    // each flag line's hover: a wide clear stroke over it, above the interval hovers, with the flag's words
    const markHits = mk.map((k) => `<line class="tm-pw-flaghit" x1="${k.x}" x2="${k.x}" y1="0" y2="${H}" ` +
      `vector-effect="non-scaling-stroke" title="${esc(k.title)}" data-tip="help"/>`).join("");
    return `<svg class="tm-pw-svg" viewBox="0 0 1000 ${H}" preserveAspectRatio="none" style="height:${H}px" ` +
      `role="img" aria-label="${esc(lane.label)}">${bands}${bars}${paths}${marks}${hits}${markHits}</svg>`;
  }
  // A lane's label: the readings' own lowest and highest values in one unit, with as many decimals as their
  // difference needs, or one value and "flat" when they are equal. A time stays in µs below 10,000 µs.
  function rangeText(lo, hi, unit) {
    if (!num(lo) || !num(hi)) return "";
    let u = unit, k = 1;
    if (unit === "µs" && Math.max(Math.abs(lo), Math.abs(hi)) >= 10000) { u = "ms"; k = 1 / 1000; }
    const a = lo * k, b = hi * k, d = b - a;
    let dec = d > 0 ? Math.min(6, Math.max(0, Math.ceil(-Math.log10(d)) + 1))
      : Math.abs(a) >= 100 ? 0 : Math.abs(a) >= 10 ? 1 : 2;
    // whole readings (MHz, °C) need no decimals
    if (Number.isInteger(a) && Number.isInteger(b)) dec = 0;
    const f = (v) => v.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec });
    const ut = u ? " " + u : "";
    return d > 0 && f(a) !== f(b) ? `${f(a)} – ${f(b)}${ut}` : `${f(a)}${ut}, flat`;
  }
  function chartHtml(m) {
    if (!m) return "";
    const pctOf = (x) => (x / 10).toFixed(2) + "%";
    const head = `<div class="tm-pw-row tm-pw-phrow"><span class="tm-pw-lbl"></span><div class="tm-pw-phases">` +
      // a phase of no length (a post phase of 0 ms) has no room for its name
      m.phaseBands.filter((b) => b.b - b.a >= 0.5).map((b) => {
        const s = b.summary || {};
        const bits = [num(s.ms) ? `${sig(s.ms)} ms` : "", num(s.mean_w) ? `mean ${int(s.mean_w)} W` : "",
                      num(s.max_w) ? `max ${int(s.max_w)} W` : "", s.settled === false ? "not settled" : ""].filter(Boolean);
        return `<span class="tm-pw-phase" style="left:${pctOf(b.a)};width:${pctOf(Math.max(0, b.b - b.a))}" ` +
          `title="${esc(b.name + (bits.length ? ": " + bits.join(", ") : ""))}" data-tip="help">${esc(b.name)}</span>`;
      }).join("") +
      m.marks.filter((k) => k.lane === "phases").map((k) => `<span class="tm-pw-flag" style="left:${pctOf(k.x)}" ` +
        `title="${esc(k.title)}" data-tip="help" aria-label="flag">⚑</span>`).join("") + `</div></div>`;
    // each lane's range sits under its name, not on the plot, where a lane's foot and the next lane's top would meet
    const rows = m.lanes.map((l) => {
      const ranged = l.key !== "throttle" && num(l.rlo);
      // the readings' range in one unit; the drawing's margin above and below them is never labelled
      const rng = ranged ? rangeText(l.rlo, l.rhi, l.unit) : "";
      const tip = (LANE_TIPS[l.key] || "") + (l.key === "power" && num(m.driverW) ? ` Each driver sample here averages ` +
        `the ${sig(m.driverW * 1000)} ms before its stamp: this run's median driver sample spacing, the window the ` +
        "serve's interval means use." : "") +
        (ranged ? " The label gives the lowest and highest readings drawn; the drawing leaves a margin above and below " +
          "them." : "");
      return `<div class="tm-pw-row" data-lane="${esc(l.key)}">` +
        `<span class="tm-pw-lbl" title="${esc(tip)}" data-tip="help"><span class="tm-pw-name">${esc(l.label)}` +
        `</span>` + (rng ? `<span class="tm-pw-rng">${esc(rng)}</span>` : "") +
        `</span><div class="tm-pw-plot">${laneSvg(m, l)}` +
        (l.lo == null && !(l.bars || []).length && !m.wait ? `<span class="tm-pw-none">no reading</span>` : "") +
        `</div></div>`;
    }).join("");
    const t = (v) => (Math.abs(v) < 1e-9 ? "0" : v.toFixed(2)) + " s";
    const axis = `<div class="tm-pw-row"><span class="tm-pw-lbl"></span><div class="tm-axis"><span>${esc(t(m.many ? m.x0 : 0))}` +
      `</span><span>${esc(m.axisWords || "")}</span>` +
      `<span>${esc(t(m.many ? m.x1 : m.x1 - m.x0))}</span></div></div>`;
    return `<div class="tm-pw-chart">${head}${rows}${axis}` +
      (m.wait ? `<div class="tm-pw-wait" role="status">${KElapsed.wait("reading the interval table and the readings…", m.startedAt)}</div>` : "") + `</div>`;
  }
  /**
   * The compact summary's phases as a table: every phase's length, power, energy, clock and temperature. `rows` (the
   * interval table, when read) marks the measured phase's start and end values that the table calls stale with how
   * old they were: the first interval's start value and the last interval's end value are the phase's own.
   */
  function phaseTableHtml(phases, who, cls, rows) {
    const ps = (phases || []).filter((p) => p && p.name);
    if (!ps.length) return "";
    const rs = rows || [];
    const ageOf = (r, col) => {
      if (!r || !(Array.isArray(r.flags) && r.flags.includes("stale:" + col))) return null;
      const a = (r.age_ms || {})[col];
      return num(a) ? a : null;
    };
    const cell = (text, tip) => `<td${tip ? ` title="${esc(tip)}" data-tip="help"` : ""}>${esc(text)}</td>`;
    const pair = (p, key, f, startCol, endCol) => {
      const a = p[key];
      if (!Array.isArray(a)) return cell(MISSING, `this phase's summary has no ${key === "sm_mhz" ? "SM clock" : "temperature"}`);
      const tips = [];
      const one = (v, r, col, end) => {
        if (!num(v)) return MISSING;
        const age = p.name === "measured" && r && r[col] === v ? ageOf(r, col) : null;
        if (age == null) return f(v);
        tips.push(`the ${end ? "end" : "start"} value was read ${sig(age)} ms before the measured phase ${end ? "ended" : "began"}, ` +
                  "at a phase edge, so it is stale, not a fresh reading");
        return `${f(v)} (${sig(age)} ms old)`;
      };
      const text = one(a[0], rs[0], startCol, false) + " → " + one(a[1], rs[rs.length - 1], endCol, true);
      return cell(text, tips.join("; "));
    };
    const thr = (p) => {
      if (!p.throttle || typeof p.throttle !== "object")
        return cell(MISSING, "not read: this phase's summary has no clocks-event shares");
      const sh = Object.entries(p.throttle).filter(([, v]) => num(v) && v > 0);
      const quiet = Object.entries(p.throttle_quiet && typeof p.throttle_quiet === "object" ? p.throttle_quiet : {})
        .filter(([, v]) => num(v) && v > 0);
      const also = quiet.length ? "also set, without slowing the clocks: " +
        quiet.map(([r, v]) => `${words(r)} ${pct(v)} of polls`).join(", ") : "";
      return sh.length ? cell(sh.map(([r, v]) => `${words(r)} ${pct(v)}`).join(", "), also)
        : cell("none", "the clocks-event reasons were polled, and none that slows the clocks was set" +
          (also ? "; " + also : ""));
    };
    const v = (x, f) => (num(x) ? f(x) : MISSING);
    return `<details class="tm-pw-phasetbl"><summary>every phase` +
      (who ? `, <span class="tm-pw-who ${esc(cls || "")}">${esc(who)}</span>` : "") + `</summary><table><thead><tr><th>phase</th><th>ms</th>` +
      `<th>mean W</th><th>max W</th><th>energy J</th><th>SM MHz</th><th>temp °C</th><th>throttle</th></tr></thead><tbody>` +
      ps.map((p) => `<tr><td>${esc(p.name)}${p.settled === false ? " <span class=\"tm-dim\">(not settled)</span>" : ""}</td>` +
        `<td>${esc(v(p.ms, sig))}</td><td>${esc(v(p.mean_w, int))}</td><td>${esc(v(p.max_w, int))}</td>` +
        `<td>${esc(v(p.energy_j, sig))}</td>${pair(p, "sm_mhz", int, "sm_mhz_start", "sm_mhz_end")}` +
        `${pair(p, "temp_c", int, "temp_c_start", "temp_c_end")}${thr(p)}</tr>`)
        .join("") + `</tbody></table></details>`;
  }

  // ── fetching through power_get, once per run, side, round and part ────────────────────────────────────────────────
  const CACHE = new Map();       // key -> {state: "loading" | "ok" | "error", reply}
  const OPEN = new Map();        // a pair's or a Compare's overlay key -> {open, round}
  // Each map keeps its most recently used entries: a long session opens many runs' cards, and an evicted part is
  // only asked for again.
  const LIMITS = { cache: 48, cards: 32, open: 64 };
  function keep(map, key, val, max) {
    map.delete(key);
    map.set(key, val);
    while (map.size > max) map.delete(map.keys().next().value);
    return val;
  }
  const keyOf = (h, part) => [h.run_id, h.side || "run", h.round || 0, part].join("|");
  let post = (body) => W.Panes && W.Panes.httpPost ? W.Panes.httpPost("api/power_get", body)
    : Promise.resolve({ ok: false, json: { ok: false, error: "no serve to ask" } });
  function setPost(fn) { post = fn; }
  const RETRY_MS = 3000;
  // A series still being copied is asked for again every RETRY_MS while its card is on screen, at most PENDING_TRIES
  // times in a row (about two minutes) however its card is redrawn; opening the card again starts a new count.
  const PENDING_TRIES = 40;
  // Only an answer that can change is asked again, when the card is drawn a few seconds later: a series still being
  // copied, or no answer at all (the request failed on its way). A refusal the serve calls final stays.
  const mayChange = (e) => !!(e && e.state === "error" && (!e.reply || !e.reply.code || e.reply.code === "power_series_pending"));
  function need(h, name, part, done) {
    const k = keyOf(h, part);
    const had = CACHE.get(k);
    if (had && !(mayChange(had) && Date.now() - had.at > RETRY_MS && (had.tries || 0) < PENDING_TRIES))
      return keep(CACHE, k, had, LIMITS.cache);
    const e = keep(CACHE, k, { startedAt: performance.now(), state: "loading", tries: had ? (had.tries || 0) + 1 : 0 }, LIMITS.cache);
    const body = { run_id: h.run_id, part, round: h.round || 0 };
    if (h.side) body.side = h.side;
    if (name) body.name = name;
    Promise.resolve(post(body)).then((t) => {
      const j = t && t.json;
      if (j && j.ok === true) { e.state = "ok"; e.reply = j; }
      else { e.state = "error"; e.reply = j || { error: "HTTP " + (t && t.status) }; }
    }, (err) => { e.state = "error"; e.reply = { error: String((err && err.message) || err) }; })
      .then(() => {
        e.at = Date.now();
        if (done) done();
        if (done && e.reply && e.reply.code === "power_series_pending" && e.tries < PENDING_TRIES)
          setTimeout(done, RETRY_MS + 25);
      });
    return e;
  }
  // power_get's refusals in the card's words (serve/power_ops.py), with the serve's own reason
  function whyNot(e, part) {
    const r = (e && e.reply) || {};
    const series = part === "series";
    const what = series ? "the raw readings" : "the interval table";
    const is = series ? "are" : "is";
    if (r.code === "power_series_pending")
      return `${what} ${is} still on KernelBox; CUDA Explorer copies ${series ? "them" : "it"} in the background, so ` +
        (((e && e.tries) || 0) < PENDING_TRIES ? "the graph updates when they arrive" : "open this card again later");
    if (r.code === "power_series_failed") return `${what} could not be copied from KernelBox: ${r.error || "the copy failed"}`;
    if (r.code === "power_withheld") return `this run's times were withheld, and ${what} ${series ? "go" : "goes"} with them`;
    if (r.code === "not_found") return `${what} ${is} not found: ${r.error || "the serve has none for this run"}`;
    return `${what} could not be read: ${r.error || r.code || "no answer"}`;
  }

  // ── what a run's card draws: its traces' handles ──────────────────────────────────────────────────────────────────
  const handleOf = (b, rnd) => {
    if (!b || typeof b !== "object") return null;
    const ph = Array.isArray(b.phased) ? b.phased.find((x) => x && x.round === rnd) || b.phased[rnd] : b.phased;
    const h = (ph && ph.power_get) || (b.power && b.power.power_get) || null;
    return h && h.run_id ? { run_id: h.run_id, side: h.side || null, round: num(h.round) ? h.round : rnd || 0,
                             series: h.series || null, intervals: h.intervals !== false } : null;
  };
  const compactOf = (b, rnd) => {
    const ph = b && b.phased;
    if (Array.isArray(ph)) return ph.find((x) => x && x.round === rnd) || ph[rnd] || null;
    return ph && typeof ph === "object" ? ph : null;
  };
  const roundsOf = (b) => (b && Array.isArray(b.phased) ? b.phased.length : 1);

  /** The traces of a run reply: one for a single run, the two sides of a Compare (sides: [[label, key, cls]]). */
  // A run whose times were withheld draws no card: its power readings go with the times (serve/power_ops.py).
  const withheldOf = (r, sides) => !!(r.timing_withheld || (r.timing || {}).timing_withheld ||
    (sides ? sides.some(([, key]) => ((r[key] || {}).benchmark || {}).withheld) : (r.benchmark || {}).withheld));
  function tracesOf(r, sides, rnd) {
    if (sides) return sides.map(([who, key, cls]) => {
      const b = (r[key] || {}).benchmark;
      return { who, cls, b, h: handleOf(b, rnd) ||
        (((r.power || {}).handles || []).find(h => h.side === key && h.round === rnd)), c: compactOf(b, rnd) };
    });
    const b = r.benchmark;
    let h = handleOf(b, 0) || (((r.power || {}).handles || []).find(h => !h.side));
    // a stored ledger timing keeps its run id, side and summary only: its payloads are asked for by run id and side
    if (!h && r.stored && r.run_id && r.timing && r.timing.power && (isPhased(b) || (r.timing.power.raw && r.timing.power.raw.available))) h = { run_id: r.run_id, side: r.stored_side || null, round: 0 };
    return [{ who: "", cls: "", b, h, c: compactOf(b, 0) }];
  }

  function bodyHtml(r, o) {
    const trs = tracesOf(r, o.sides, o.round || 0);
    const phased = trs.some((t) => isPhased(t.b) || (t.b && t.b.phased_settings));
    const lead = [];
    const name = r.name || null;
    if (!phased) {
      // an unphased window: what it held (the launches, the L2 preparation, the busy share), never a phase's numbers
      const b = trs[0].b || {}, p = ((r.timing || {}).power) || {};
      lead.push(`<div class="se-note">Unphased: the power window held the timed launches (L2 between launches: ` +
        `${esc(l2Label(b))})` + (num(p.busy) ? `, and the GPU was busy ${esc(pct(p.busy))} of it` : "") +
        `. Phased timing draws each phase.</div>`);
    }
    let any = false, waiting = false, startedAt;
    const traces = [], notes = [], rowsBy = new Map();
    for (const t of trs) {
      if (!t.h) continue;
      any = true;
      const iv = phased && t.h.intervals !== false ? need(t.h, name, "intervals", () => refresh(o.key)) : null;
      const se = t.h.series === "none" ? null : need(t.h, name, "series", () => refresh(o.key));
      if ((iv && iv.state === "loading") || (se && se.state === "loading")) { waiting = true; startedAt = Math.min(startedAt ?? Infinity, iv?.startedAt ?? Infinity, se?.startedAt ?? Infinity); continue; }
      if (iv && iv.state === "error") notes.push((t.who ? t.who + ": " : "") + whyNot(iv, "intervals"));
      if (se && se.state === "error") notes.push((t.who ? t.who + ": " : "") + whyNot(se, "series"));
      else if (t.h.series === "none") notes.push((t.who ? t.who + ": " : "") + noRawWords(phased, o));
      const rows = iv && iv.state === "ok" ? rowsOf(iv.reply) : [];
      rowsBy.set(t, rows);
      const rd = se && se.state === "ok" ? readingsOf(se.reply.body) : null;
      if (rows.length || rd) traces.push({ who: t.who, cls: t.cls, rows, rd, phases: (t.c || {}).phases || [],
                                           flags: (t.c || {}).flags || [] });
    }
    // while a part is out, and when none could be read, the same lanes stand empty: the card's height is its mode's
    const keys = laneKeys(trs.length, phased);
    const m = !waiting && traces.length ? chartModel(traces, { keys, note: auditNote(r, trs, o.sides) })
      : chartModel([{ who: "", cls: "", rows: [], rd: null, phases: [], flags: [] }], { keys });
    if (waiting) { m.wait = true; m.startedAt = startedAt; }
    const chart = any ? chartHtml(m) : "";
    if (!any) notes.push("this run's reply names no stored power readings");
    const legend = any ? legendHtml(trs.length > 1 ? trs : null, m, phased) : "";
    const tables = trs.filter((t) => t.c).map((t) => (trs.length > 1 ? phaseTableHtml(t.c.phases, t.who, t.cls, rowsBy.get(t))
      : phaseTableHtml(t.c.phases, "", "", rowsBy.get(t)))).join("");
    return lead.join("") + chart + legend +
      (notes.length ? notes.map((n) => `<div class="se-note tm-pw-note">${esc(n)}</div>`).join("") : "") + tables;
  }
  // The phased timing audit's results (analysis/agent_audit/phased_timing/README.md, M3c) are RTX PRO 6000's: the
  // driver window it fitted on that GPU, and its per-interval power result at 50 ms intervals, each quoted only there.
  function auditNote(r, trs, sides) {
    const gpu = String((((r && r.execution) || (sides && r && (r[sides[0][1]] || {}).execution) || {}).gpu || {}).device_name || "");
    if (!/RTX PRO 6000/.test(gpu)) return "";
    const c = (trs.find((t) => t.c && t.c.settings) || {}).c;
    return "On RTX PRO 6000, the phased timing audit (M3c) fitted each driver sample's window at 29.5 ms (27.0 to " +
      "32.75)" + (c && c.settings.interval_ms === 50 ? ", and at 50 ms intervals it found 78 to 82 % of interval " +
        "means within ±3 % of their run's mean, short of the 95 % it asked for, so one interval's power is a rough " +
        "value" : "") + ".";
  }
  // Why a run has no raw readings, and what keeps them next time: only what this serve's KernelBox server and the
  // request path actually do (/api/status's power_samples, launchrules.js paramsFor, benchpair.js timedNow).
  function noRawWords(phased, o) {
    const pair = String((o && o.key) || "").startsWith("pair|");
    const what = pair ? "this pair kept no raw readings" : "no raw readings were kept for this run";
    if (phased) return what;
    const offered = !!(W.UICaps && typeof W.UICaps.has === "function" && W.UICaps.has("power_samples.raw"));
    if (!offered) return what + "; this KernelBox server keeps none (it does not list raw power readings)";
    return what + (pair ? "; a pair keeps them while the Power & clocks card is open, phased timing is off and both " +
      "sides' plans time alike" : "; with this card open, the next unphased timed run keeps them");
  }
  function legendHtml(sides, m, phased) {
    const mark = (cls, text, tip) => `<span title="${esc(tip || text)}" data-tip="help"><svg viewBox="0 0 24 8" ` +
      `class="tm-pw-key" aria-hidden="true"><path class="${cls}" d="M0 4H24" vector-effect="non-scaling-stroke"/></svg>${esc(text)}</span>`;
    const w = m && num(m.driverW) ? `, each drawn over the serve's working window of ${sig(m.driverW * 1000)} ms ` +
      "before its stamp (this run's median driver sample spacing)" : ", each drawn over the window it averages, which " +
      "ends at its stamp";
    const row = (inner) => `<div class="tm-pw-row tm-pw-legrow"><span class="tm-pw-lbl"></span>` +
      `<div class="tm-pw-legend">${inner}</div></div>`;
    if (sides) return row(sides.map((s) => mark((phased ? "tm-pw-int " : "tm-pw-drv ") + s.cls, s.who,
      phased ? `${s.who}: per interval, on its own measured phase's clock`
        : `${s.who}: the driver's power samples, on its own power window's clock`)).join(""));
    return row(mark("tm-pw-int", "per interval") +
      mark("tm-pw-drv", "driver samples", "the driver's power samples" + w) +
      mark("tm-pw-poll", "GetPowerUsage", "the polled power reading, held from each poll") +
      mark("tm-pw-mean", "phase mean", "each phase's mean power, from the driver's samples") +
      mark("tm-pw-held tm-pw-stale", "held", "a value read only at the phase edges, or unchanged since an earlier read"));
  }

  // The cards on screen, by key: what each draws, so a fetch that lands redraws its card in place.
  const CARDS = new Map();
  const hiddenIn = (el) => {
    for (let n = el; n; n = n.parentElement) if (n.hidden || (n.style && n.style.display === "none")) return true;
    return false;
  };
  // A card in a hidden tab is drawn, and so asks the serve, only once the tab shows (Panes.paintWhenShown). Each card
  // keeps one such wait and at most LIMITS.cards wait at once: the oldest is dropped, and its card is drawn again
  // when it next opens or repaints.
  const WAITS = new Map();
  function whenShown(wk, el, draw) {
    const P = W.Panes;
    if (!(P && typeof P.paintWhenShown === "function")) { if (!hiddenIn(el)) draw(); return; }
    WAITS.delete(wk);
    WAITS.set(wk, true);
    while (WAITS.size > LIMITS.cards) {
      const old = WAITS.keys().next().value;
      WAITS.delete(old);
      P.paintWhenShown(old, null, () => {});        // no element: it drops that key's wait
    }
    P.paintWhenShown(wk, el, () => { WAITS.delete(wk); draw(); });
  }
  function refresh(key) {
    const o = CARDS.get(key);
    if (!o || typeof document === "undefined") return;
    document.querySelectorAll(`[data-pw="${CSS.escape(key)}"] > .tm-pw-body`).forEach((el, i) => {
      if (el.closest("details") && !el.closest("details").open) return;
      whenShown("pw|" + key + "|" + i, el, () => { if (el.isConnected !== false) el.innerHTML = roundsHtml(o) + bodyHtml(o.r, o); });
    });
  }
  // Opening a card again asks again for its parts that are still being copied, whatever their count.
  function retryAgain(key) {
    const o = CARDS.get(key);
    if (!o) return;
    for (const t of tracesOf(o.r, o.sides, o.round || 0))
      for (const part of ["intervals", "series"]) {
        const e = t.h && CACHE.get(keyOf(t.h, part));
        if (e) e.tries = 0;
      }
  }
  function roundsHtml(o) {
    if (!(o.rounds > 1)) return "";
    return `<div class="tm-pw-rounds" role="group" aria-label="round">round ` + Array.from({ length: o.rounds }, (_, i) =>
      `<button type="button" class="tm-link${i === (o.round || 0) ? " tm-on" : ""}" data-pw-round="${i}" ` +
      `aria-pressed="${i === (o.round || 0)}">${i + 1}</button>`).join("") + `</div>`;
  }
  // ── the sides' clock and thermal caveats (design §9) as marks ───────────────────────────────────────────────────
  // A Compare's or a pair's sides that ran at other SM clocks or under other thermal conditions: the serve's
  // caveat words (timing_verdict.clock_check, thermal_check) on a slow hover, behind a sign and one word, so the card
  // spends no line on them. A plain title (data-tip "info"), which the Help tips switch never hides.
  const CAVEATS = [["clock_caveat", "clocks", "the two sides' SM clocks"], ["thermal_caveat", "thermal",
    "the two sides' thermal conditions"]];
  /** The marks of t's clock_caveat and thermal_caveat (a pair's timing, a Compare's timing.compare), "" for none.
   *  `note` leads each hover (a pair card whose letters are swapped says how to read the server's a and b). */
  function caveatsHtml(t, note) {
    if (!t || typeof t !== "object") return "";
    const marks = CAVEATS.filter(([k]) => typeof t[k] === "string" && t[k]).map(([k, word, what]) =>
      `<span class="tm-pw-cav" role="note" title="${esc((note ? note + "\n" : "") + t[k])}" data-tip="info" ` +
      `aria-label="${esc("caveat on " + what + ": " + t[k])}"><span aria-hidden="true">⚠</span> ${esc(word)}</span>`);
    return marks.length ? `<span class="tm-pw-cavs">${marks.join("")}</span>` : "";
  }
  /** Whether cardHtml draws a Power & clocks card for this reply (a Compare's caveats sit on it when it does). */
  function drawsCard(r, ctx) {
    if (!r || r.ok !== true || withheldOf(r, (ctx || {}).sides)) return false;
    return tracesOf(r, (ctx || {}).sides, 0).some((t) => t.h);
  }
  const settingOpen = () => !!(W.KSettings && W.KSettings.get("timing.powerCard"));
  const phasedSub = (b) => {
    const c = compactOf(b, 0);
    const s = (c && c.settings) || (b && b.phased_settings);
    // a stored ledger row keeps the serve's subject string, not the settings
    if (!s && c && typeof c.subject === "string") return c.subject.replace(/^phased /, "phased: ").replace(/_ms=/g, " ").replace(/,/g, " · ") + " ms";
    if (!s) return "unphased: the timed window";
    return "phased: " + ["pre", "idle", "measure", "interval", "post"].map((k) => {
      const v = s[k === "measure" ? "measure_ms" : k + "_ms"];
      return num(v) ? `${k} ${int(v)}` : "";
    }).filter(Boolean).join(" · ") + " ms";
  };

  /**
   * The Power & clocks card in the Timing tab's grid, open for a requested power capture and otherwise as the user
   * last left it. ctx.sides: a Compare's [[label, key, cls]]. "" for a run with no power to draw.
   */
  function cardHtml(r, ctx) {
    const c = ctx || {};
    if (!r || withheldOf(r, c.sides)) return "";
    const p = (r.timing || {}).power;
    const trs = tracesOf(r, c.sides, 0);
    if (!trs.some((t) => t.h)) return "";
    const b0 = trs[0].b;
    const key = "card|" + (trs.map((t) => t.h && t.h.run_id).find(Boolean) || r.run_id || "") + "|" + (c.sides ? "2" : "1");
    const prev = CARDS.get(key);
    const o = { key, r, sides: c.sides || null, rounds: Math.max(...trs.map((t) => roundsOf(t.b))),
                round: prev ? prev.round || 0 : 0 };
    keep(CARDS, key, o, LIMITS.cards);
    const open = OPEN.has(key) ? OPEN.get(key).open : settingOpen() || trs.some(t => isPhased(t.b) || (t.b && t.b.phased_settings));
    return `<details class="tm-card tm-power" data-pw="${esc(key)}"${open ? " open" : ""} aria-label="Power and clocks">` +
      `<summary class="tm-h"><b>Power &amp; clocks</b><span class="tm-sub">${esc(phasedSub(b0))}</span>` +
      // a Compare's clock and thermal caveats, beside its overlay and shown while the card is shut
      (c.sides ? caveatsHtml((r.timing || {}).compare) : "") + `</summary>` +
      `<div class="tm-pw-body">${open ? roundsHtml(o) + bodyHtml(r, o) : ""}</div></details>`;
  }
  /** A pair's A/B overlay (pairCardHtml): o {key, r: a reply-like {name, a, b}, sides: [[who, key, cls]], rounds}. */
  function overlayHtml(o) {
    if (!o || !o.r || !o.sides) return "";
    const st = OPEN.get(o.key) || { open: false, round: 0 };
    const card = Object.assign({}, o, { round: st.round });
    keep(CARDS, o.key, card, LIMITS.cards);
    if (!tracesOf(o.r, o.sides, 0).some((t) => t.h)) return "";
    return `<details class="tm-bp-power" data-pw="${esc(o.key)}"${st.open ? " open" : ""}>` +
      `<summary>power &amp; clocks, A over B</summary><div class="tm-pw-body">` +
      (st.open ? roundsHtml(card) + bodyHtml(card.r, card) : "") + `</div></details>`;
  }
  /** After a paint: the cards' toggles and round pickers. */
  function wire(root) {
    if (!root || !root.querySelectorAll) return;
    root.querySelectorAll("details[data-pw]").forEach((d) => {
      const key = d.dataset.pw;
      d.ontoggle = () => {
        if (!d.isConnected) return;
        const o = CARDS.get(key);
        if (d.open) retryAgain(key);
        if (key.startsWith("card|")) {
          keep(OPEN, key, { open: d.open, round: o ? o.round : 0 }, LIMITS.open);
          // Keep the explicit fold choice for this run; new power captures open automatically.
          if (W.KSettings && W.KSettings.get("timing.powerCard") !== d.open) W.KSettings.set("timing.powerCard", d.open);
          else if (d.open) refresh(key);
          return;
        }
        const st = OPEN.get(key) || { open: false, round: 0 };
        st.open = d.open;
        keep(OPEN, key, st, LIMITS.open);
        if (o) o.round = st.round;
        if (d.open) refresh(key);
      };
      d.onclick = (ev) => {
        const btn = ev.target && ev.target.closest ? ev.target.closest("[data-pw-round]") : null;
        if (!btn || !d.contains(btn)) return;
        const o = CARDS.get(key);
        if (!o) return;
        o.round = Number(btn.dataset.pwRound) || 0;
        const st = OPEN.get(key) || { open: true, round: 0 };
        st.round = o.round;
        keep(OPEN, key, st, LIMITS.open);
        refresh(key);
      };
    });
  }

  const API = { bind, cells, summaryHtml, sidesHtml, lineText, notesText, panelHtml, downsample, readingsOf, rowsOf,
                chartModel, chartHtml, laneKeys, phaseTableHtml, cardHtml, overlayHtml, wire, setPost, isPhased,
                rangeText, caveatsHtml, drawsCard, _cache: CACHE, _cards: CARDS, _open: OPEN, _limits: LIMITS,
                _need: need, _whyNot: whyNot };
  if (typeof window !== "undefined") window.PowerCard = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})();
