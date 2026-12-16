"use strict";
// The Warp timeline's activity graph: live warps and CTAs over time, stalled warps by
// wait type and estimated load bandwidth, per scope (all SMs, the first, last or one
// chosen SM), on the absolute cycle axis. Its settings live in KSettings
// (ktime.activity.*); without KSettings they are this widget's own. Which stall types it
// draws is this widget's alone: the types differ from capture to capture. ktimeline.js
// wires one per widget.
const KtActivity = {
  // A widget's settings before KSettings, or without it.
  DEFAULTS: Object.freeze({ show: true, height: 72, warp: true, cta: false, global: true,
    first: false, last: false, selected: false, sm: 0, exit: false, stalls: false,
    memory: false, memoryWarp: "", memoryTiming: "aligned", stats: true, scale: "peak", bandwidthUnit: "tb",
    window: 100 }),
  // Each number setting's [min, max, fallback for a non-number, whole numbers only].
  LIMITS: Object.freeze({ height: [40, 600, 72, true], sm: [0, 65535, 0, true],
    window: [1, 10000000, 0, true] }),
};
KtActivity.create = function (S, { settings, cleanup, render, Q, tip, zoom, link, select, setTimeBase, held }) {
  const M = KtModel;
  const { esc } = KtTips;
  const { hoverIntent } = KtWire;
  const { lifetimeOnly } = Q;
  const { setZoom, resetZoom } = zoom;
  const { queueHover, queueFollowGap } = link;
  const { setMarkLit } = select;
  const NO_SAMPLES = "Warp lifetimes contain no instruction waits or load samples.";
  const COLORS = ["var(--accent)", "var(--ok)", "var(--warn)", "var(--purple)"];
  // A stalled warp's colour is the timeline class of its wait type.
  const STALL_CLASS = { "global-load": "vmem", "shared-load": "smem", "constant-load": "vmem",
    "local-load": "vmem", texture: "tma", mma: "mma", mbarrier: "sync", barsync: "sync", store: "vmem" };

  const GRAPH = { ...KtActivity.DEFAULTS };
  // The stall curves drawn while "stalled warps" is on: "all", or a wait type the capture holds.
  const STALL_TYPES = new Set(["all"]);
  if (settings)
    Object.keys(GRAPH).forEach((key) => {
      const id = "ktime.activity." + key;
      GRAPH[key] = settings.get(id);
      cleanup.push(settings.on(id, (v) => { GRAPH[key] = v; render(); }));
    });
  // Per capture (reset): the profile per exit-block choice, the stall and load curves,
  // the rolling bandwidth, and the series the last draw plotted.
  const PROFILES = new Map();
  let STALL_CACHE = null, LOAD_CACHE = null, BW_CACHE = null, SERIES = [];

  function reset() {
    PROFILES.clear();
    STALL_CACHE = LOAD_CACHE = BW_CACHE = null;
    SERIES = [];
  }
  function activityOf() {
    if (!PROFILES.has(GRAPH.exit))
      PROFILES.set(GRAPH.exit, M.activityProfile(S.DATA, S.DOMS, GRAPH.exit));
    return PROFILES.get(GRAPH.exit);
  }
  function setGraph(key, value) {
    value = clampSetting(key, value);
    if (GRAPH[key] === value) return;
    if (settings) {
      settings.set("ktime.activity." + key, value);
      return;
    }
    GRAPH[key] = value;
    render();
  }
  function clampSetting(key, value) {
    if (key === "memoryWarp") return String(value).trim();
    const lim = KtActivity.LIMITS[key];
    if (!lim) return value;
    const [lo, hi, fallback, whole] = lim;
    const v = Math.max(lo, Math.min(hi, Number(value) || fallback));
    return whole ? Math.round(v) : v;
  }
  // The hardware scales, each from the capture or the GPU catalog, or null where neither knows, and then the graph
  // says so and never guesses. The SM count is the capture's own num_sms, else the catalog entry for the capture's
  // gpu_type. Under a plan's [exec] the capture's count is one locality domain's, which is the count the kernel
  // could fill. The warps per SM are the capture's max_warps_per_sm, which the serve adds from the arch's table
  // (occupancy.py), else the instrumentation plan's. The CTAs per SM are the capture's max_blocks_per_sm from the
  // same table. The peak bandwidth in TB/s is the catalog's dram_peak_gbps, taken only from the entry that names the
  // board that ran, because the gpu_type label is what was asked for and the catalog is this page's, not the run's.
  // A B200 or B300 without that number uses 8 TB/s.
  function activityReferences() {
    const D = S.DATA;
    const catalog = typeof window !== "undefined" ? window.Boundary?.catalog?.() : null;
    const gpu = catalog?.gpus?.find((g) => g.gpu_type === D.gpu_type);
    // The served catalog's facts are plain values (kerneltools gpu_catalog.catalog_response), and a board's name is
    // compared as that module compares it, without case or outer spaces.
    const boardKey = (s) => String(s || "").trim().toLowerCase();
    const board = boardKey(D.run_provenance?.gpu?.device_name);
    const named = board ? catalog?.gpus?.find((g) => boardKey(g.facts?.device_name) === board) : null;
    const whole = (n) => (Number.isInteger(n) && n > 0 ? n : null);
    const sms = whole(D.num_sms) || whole(gpu?.num_sms);
    const warps = whole(D.max_warps_per_sm) || whole(D.instrumentation_plan?.registers?.max_warps_per_sm);
    const ctas = whole(D.max_blocks_per_sm);
    const gbps = named?.facts?.dram_peak_gbps;
    // NVIDIA HGX AI Factory components: eight B200/B300 GPUs, 64 TB/s.
    // https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html
    const bandwidth = gbps > 0 ? gbps / 1000 : /^B[23]00$/.test(D.gpu_type || "") ? 8 : null;
    return { sms, warps, ctas, bandwidth };
  }
  function activityValue(value, s) {
    if (value == null) return "—";
    const n = value * s.factor;
    const text = s.unit === "%" ? (n > 0 && n < 0.1 ? n.toPrecision(2) : n.toFixed(1))
      : s.unit === "TB/s" ? (n > 0 && n < 0.01 ? n.toPrecision(3) : n.toFixed(3))
      : Number.isInteger(n) ? String(n) : n.toFixed(2);
    return text + " " + s.unit;
  }
  // The load returns for the chosen warp and timing, and their rolling bandwidth.
  function loadsOf(a) {
    const { memoryWarp: warp, memoryTiming: timing } = GRAPH;
    if (!LOAD_CACHE || LOAD_CACHE.warp !== warp || LOAD_CACHE.timing !== timing) {
      const data = M.loadReturns(S.DATA, a, warp === "" ? null : Number(warp), timing);
      LOAD_CACHE = { warp, timing, data };
      BW_CACHE = null;
    }
    const loads = LOAD_CACHE.data;
    if (loads && (!BW_CACHE || BW_CACHE.window !== GRAPH.window))
      BW_CACHE = { window: GRAPH.window, scopes: M.rollingBandwidth(loads, GRAPH.window) };
    return loads;
  }
  // The graph, above the timeline's bar and only docked in the pane (Timeline only and full window
  // are for the timeline): its controls, option fold and hide button, a note on what the load series
  // estimate, the plot on the absolute cycle axis (zoomed with the timeline under `absolute`), and one
  // line holding the series legend and the window stats fold. Hidden, or with no global entry times,
  // it takes no line at all: the bar's button brings it back (barButtonHtml), and its profile is not
  // built. The series it plots are kept for the hover readout.
  function html() {
    SERIES = [];
    const a = GRAPH.show && docked() && S.TAIL ? activityOf() : null;
    if (!a) return "";
    const life = lifetimeOnly(), refs = activityReferences(), problems = new Set();
    const stalls = GRAPH.stalls && !life ? (STALL_CACHE || (STALL_CACHE = M.activityStalls(a))) : null;
    const loads = GRAPH.memory && !life ? loadsOf(a) : null;
    const loadWarp = GRAPH.memoryWarp === "" ? null
      : a.records.find((r) => r.row.slot === Number(GRAPH.memoryWarp));
    if (loads && GRAPH.memoryWarp !== "" && !loadWarp)
      problems.add("Bandwidth warp ID is not in the timed capture.");
    plotSeries(a, refs, stalls, loads, loadWarp, STALL_TYPES, problems);
    const g = plotFrame(a);
    const unlinked = S.ZOOM && S.MODEL.base !== "absolute" ? '<div class="kt-lg">Graph shows the full '
      + "interval. Use origin: run start to link timeline zoom.</div>" : "";
    const legend = SERIES.map((s) => `<span>${swatch(s)}${esc(s.label)}</span>`).join("");
    const notes = [...problems, SERIES.length ? "" : "Choose a metric and at least one scope.",
                   GRAPH.selected && !a.sms.has(GRAPH.sm) ? `SM ${GRAPH.sm}: no timed captured warps.` : ""]
      .filter(Boolean).map(esc).join(" ");
    const hide = toggleButton("hide graph", "Hide the activity graph; the Activity graph button on the bar below "
                              + "brings it back");
    return `<div class="kt-activity"><div class="kt-activity-head">${controlsHtml(a)}`
      + `${optionsHtml(a, life, stalls, loads, refs)}${hide}</div>${loadNoteHtml(a, loads, refs)}`
      + unlinked + plotSvg(g) + `<div class="kt-activity-foot">${legend}${statsHtml(g)}</div>`
      + (notes ? `<div class="kt-lg">${notes}</div>` : "") + `</div>`;
  }
  // The graph draws docked only, so a Timeline only or full window view stays the timeline.
  const docked = () => !S.TLONLY && !S.FULL;
  // The bar's way back to a hidden graph: off, with the reason as its tip, for a capture with no global entry
  // times. S.TAIL (ktimeline.js analyse) is null exactly when the activity profile would be, and costs nothing here.
  function barButtonHtml() {
    if (!docked() || GRAPH.show && S.TAIL) return "";
    return toggleButton("Activity graph", S.TAIL ? "Show the activity graph above this bar"
      : "The activity graph needs a capture with global entry times", !S.TAIL);
  }
  // The graph's hide button and the bar's show button share their first class, so a redraw gives a keyboard
  // user's focus from one to the other (ktimeline.js focusMemo).
  const toggleButton = (text, tip, disabled) => `<button type="button" class="kt-activity-toggle `
    + `kt-zoombtn" data-setting="ktime.activity.show" title="${esc(tip)}"${disabled ? " disabled" : ""}>`
    + `${text}</button>`;
  // A setting's input: a checkbox (waits and loads are off for a lifetime capture), a
  // menu, a number box.
  function checkInput(key, label, title, life) {
    const disabled = life && ["stalls", "memory"].includes(key);
    const why = disabled ? NO_SAMPLES : title;
    return `<label${why ? ` title="${esc(why)}"` : ""}><input type="checkbox" data-activity="${key}" data-setting="ktime.activity.${key}"`
      + `${GRAPH[key] ? " checked" : ""}${disabled ? " disabled" : ""}>${esc(label)}</label>`;
  }
  const selectInput = (key, label, choices) => `<label>${label} <select data-activity="${key}" data-setting="ktime.activity.${key}">`
    + choices.map(([v, l]) => `<option value="${v}"${GRAPH[key] === v ? " selected" : ""}>${l}</option>`)
      .join("")
    + `</select></label>`;
  const numberInput = (key, label, min, max) => `<label>${label} <input type="number" `
    + `data-activity="${key}" data-setting="ktime.activity.${key}" min="${min}" max="${max}" step="1" `
    + `value="${GRAPH[key]}" aria-label="${esc(label)}"></label>`;
  // The series for each chosen scope (all SMs, first, last, one SM): live warps and
  // CTAs, stalled warps per chosen wait type, and load bandwidth. A hardware scale
  // neither the capture nor the catalog knows is a line under the plot, not a guess.
  function plotSeries(a, refs, stalls, loads, loadWarp, chosenTypes, problems) {
    const scopes = [["global", "global", a.global, "global"],
      ["first", "first SM " + a.first, a.sms.get(a.first), a.first],
      ["last", "last SM " + a.last, a.sms.get(a.last), a.last],
      ["selected", "SM " + GRAPH.sm, a.sms.get(GRAPH.sm), GRAPH.sm]];
    const count = GRAPH.scale === "count";
    scopes.forEach(([key, label, s, scopeKey], i) => {
      if (!GRAPH[key] || !s) return;
      // A share of the observed peak, a share of the hardware capacity, or a count.
      const population = (series, metric, observedPeak) => {
        const perSm = metric === "cta" ? refs.ctas : refs.warps;
        const capacity = (perSm || 0) * (key === "global" ? refs.sms || 0 : 1);
        if (GRAPH.scale === "capacity" && !capacity) {
          problems.add(!perSm ? `${metric === "cta" ? "CTAs" : "Warps"} per SM unknown for this capture, so no `
            + `${metric === "cta" ? "CTA" : "warp"} capacity %.` : "SM count unknown for this capture, so no global capacity %.");
          return;
        }
        const denominator = GRAPH.scale === "capacity" ? capacity : count ? 1 : observedPeak;
        SERIES.push({ ...series, denominator, factor: count ? 1 : 100 / Math.max(1, denominator),
                      unit: count ? (metric === "cta" ? "CTAs" : "warps") : "%", axis: "population",
                      start: s.start, end: s.end });
      };
      ["warp", "cta"].forEach((metric) => {
        if (!GRAPH[metric]) return;
        population({ id: key + ":" + metric, label: `live ${metric === "warp" ? "warps" : "CTAs"} · ${label}`,
                     curve: s[metric], color: COLORS[i], dash: metric === "cta" ? "5 3" : "" },
                   metric, s[metric].peak);
      });
      const byType = stalls?.scopes.get(scopeKey);
      (stalls ? ["all", ...stalls.types] : []).forEach((type, n) => {
        if (!chosenTypes.has(type)) return;
        population({ id: key + ":stall:" + type, label: `stalled warps (${type}) · ${label}`,
                     curve: byType?.get(type) || { points: [], peak: 0 },
                     color: type === "all" ? "var(--fg)" : M.classVar(STALL_CLASS[type] || "other"),
                     dash: `${2 + n * 2} 2` + " 1 2".repeat(i), type }, "warp", s.warp.peak);
      });
      const inScope = loadWarp && (key === "global" || loadWarp.row.smid === scopeKey);
      if (!loads || !(GRAPH.memoryWarp === "" || inScope)) return;
      const curve = BW_CACHE.scopes.get(scopeKey) || { points: [], peak: 0 };
      const toTB = a.ghz / (1000 * GRAPH.window), unit = GRAPH.bandwidthUnit;
      if (unit === "device" && !refs.bandwidth) {
        problems.add("Peak memory bandwidth unknown for this GPU, so no bandwidth %.");
        return;
      }
      SERIES.push({ id: key + ":memory",
                    label: `load returns · ${label}${loadWarp ? " · warp " + loadWarp.row.slot : ""}`, curve,
                    factor: unit === "tb" ? toTB : unit === "device" ? 100 * toTB / refs.bandwidth
                      : 100 / Math.max(1, curve.peak),
                    denominator: unit === "device" ? refs.bandwidth : curve.peak,
                    unit: unit === "tb" ? "TB/s" : "%", axis: "bandwidth", color: COLORS[i], dash: "8 2 2 2",
                    start: loadWarp?.start ?? s.start, end: loadWarp?.end ?? s.end });
    });
  }
  function controlsHtml(a) {
    const note = `${M.plural(a.records.length, "captured warp")}; ${a.skipped} without usable times excluded. `
      + "Sampled populations only, not whole-kernel occupancy.";
    return `<div class="kt-activity-controls" role="group" aria-label="Activity graph settings">`
      + `<b class="kt-activity-title">Activity</b>`
      + checkInput("warp", "warps") + checkInput("cta", "CTAs") + checkInput("global", "all SMs")
      + `<span class="kt-activity-caveat" title="${esc(note)}">sampled warps &#8505;</span></div>`;
  }
  const fieldset = (legend, body) =>
    `<fieldset class="kt-optiongroup"><legend>${legend}</legend>${body}</fieldset>`;
  const optionNote = (text, title) =>
    `<span class="kt-optionnote"${title ? ` title="${esc(title)}"` : ""}>${text}</span>`;
  // The option fold: scopes, waits and loads, scale and size with the capacity the capture gives,
  // and (with loads) the bandwidth's window, warp, unit and timing, with the GPU's peak.
  function optionsHtml(a, life, stalls, loads, refs) {
    const known = (v, unit) => (v ? v + " " + unit : "unknown");
    // A missing capacity value names itself, so that three of them never read "unknown · unknown · unknown".
    const capacity = (v, unit) => (v ? v + " " + unit : unit + " unknown");
    const scopeNote = "CTA spans run from the first sampled entry to the last sampled end, so uncaptured "
      + `warps may outlive them; ${a.missingCta} records lack CTA IDs. The first and last SM are picked by `
      + "their last sampled warp end.";
    const scopes = checkInput("first", `first SM ${a.first ?? "—"}`)
      + checkInput("last", `last SM ${a.last ?? "—"}`) + checkInput("selected", "SM")
      + `<input data-activity="sm" data-setting="ktime.activity.sm" type="number" min="0" max="65535" step="1" `
      + `value="${GRAPH.sm}" aria-label="Activity SM index">`
      + optionNote("Scopes may overlap. CTA spans use sampled warps only.", scopeNote);
    const waitNote = "Retained waits only (omitted loop batches are missing); candidate types may overlap. "
      + (stalls?.raw ? "Some waits keep their clock overhead" : "Clock overhead removed")
      + (stalls?.omittedShards ? "; other launches excluded." : ".");
    const types = !stalls ? "" : `<div class="kt-activity-types" role="group" aria-label="stalled on" `
      + `data-not-setting="the stall curves of the capture on screen">`
      + `<span class="kt-lg" title="Draw a curve of every stalled warp (all), or of the warps waiting on one `
      + `wait type. Types can overlap, so they need not add up to all.">stalled on</span>`
      + ["all", ...stalls.types].map((type) => `<label><input type="checkbox" data-stall-type="${esc(type)}"`
        + `${STALL_TYPES.has(type) ? " checked" : ""}>${esc(type)}</label>`).join("")
      + `<span class="kt-lg" title="${esc(waitNote)}">Retained waits · reference launch</span></div>`;
    const waits = checkInput("stalls", "stalled warps", "", life)
      + checkInput("memory", "load bandwidth", "", life)
      + checkInput("exit", "include exit store block", "Count the stamp-store instrumentation in each "
        + `lifetime (${a.missingExit} records lack it); kernel time never includes it.`)
      + types + (life ? optionNote("Lifetimes contain no instruction waits or load samples.") : "");
    const scale = selectInput("scale", "population",
      [["peak", "% of observed peak"], ["capacity", "% of hardware capacity"], ["count", "count"]])
      + numberInput("height", "height", 40, 600)
      + optionNote("% of peak compares shape. Capacity: " + capacity(refs.sms, "SMs") + " · "
        + capacity(refs.warps, "warps / SM") + " · " + capacity(refs.ctas, "CTAs / SM") + ".",
        "From the capture and the GPU catalog. Capacity ignores register and shared-memory limits; unsampled "
        + "warps are not extrapolated.");
    const bandwidth = !loads ? "" : fieldset("Load bandwidth",
      numberInput("window", "rolling cycles", 1, 10000000)
      + `<label>bandwidth warp <input data-activity="memoryWarp" data-setting="ktime.activity.memoryWarp" type="number" min="0" step="1" `
      + `value="${esc(GRAPH.memoryWarp)}" placeholder="all" aria-label="Bandwidth warp ID"></label>`
      + selectInput("bandwidthUnit", "bandwidth",
        [["tb", "TB/s"], ["device", "% of GPU bandwidth"], ["peak", "% of observed peak"]])
      + selectInput("memoryTiming", "load timing",
        [["aligned", "aligned timeline"], ["reference", "reference launch only"]])
      + optionNote("GPU peak: " + known(refs.bandwidth, "TB/s") + ".", "From the GPU catalog."));
    // A title on the plot would open over its own readout; its gestures ride aria-description.
    return `<details class="kt-activity-options"${S.GRAPH_OPTIONS ? " open" : ""}><summary title="Drag: `
      + `zoom · Shift-drag: pan · Ctrl/⌘ wheel: zoom · double-click: reset" data-tip="help">Graph options`
      + `</summary><div class="kt-optiongrid">` + fieldset("Scopes", scopes)
      + fieldset("Waits &amp; loads", waits) + fieldset("Scale &amp; size", scale) + bandwidth
      + `</div></details>`;
  }
  // What the load series are: consumer wait ends as an estimate of LDG returns, with
  // every exclusion counted in the title.
  function loadNoteHtml(a, loads, refs) {
    if (!loads) return "";
    const residual = loads.alignmentResidual > 0
      ? " · ~" + M.fmtCy(loads.alignmentResidual) + " cy typical alignment residual" : "";
    const timing = loads.alignedSamples ? "aligned across launches" + residual
      : GRAPH.memoryTiming === "reference" ? "reference launch only" : "aligned timeline";
    const title = "Consumer wait ends, not memory completion times: each static load counts once, nothing "
      + "is scaled up, and per-SM % is a share of the whole-GPU peak. "
      + `${loads.alignedSamples} samples placed by aligning launches; excluded ${loads.ambiguous} ambiguous, `
      + `${loads.otherShards} other-launch, ${loads.unknownWidths} unknown-width; ${loads.partialLoops} `
      + `incomplete-loop samples; ${loads.missingSites ?? "?"} load sites without returns.`;
    const partial = loads.partialLoops || loads.ambiguous || loads.otherShards || loads.unknownWidths
      || loads.missingSites || loads.totalWarps !== loads.capturedWarps;
    const sites = partial ? " · partial samples"
      : loads.staticSites == null ? " · site coverage unknown" : " · all listed sites observed";
    const burst = refs.bandwidth
      && BW_CACHE.scopes.get("global").peak * a.ghz / (1000 * GRAPH.window) > refs.bandwidth;
    return `<div class="kt-activity-loadnote kt-lg" title="${title}">estimated LDG returns · ${timing} · `
      + `${loads.capturedWarps}/${loads.totalWarps ?? "?"} ${M.pluralNoun(loads.totalWarps, "warp")} · `
      + `${loads.sites}/${loads.staticSites ?? "?"} ${M.pluralNoun(loads.staticSites, "load site")}${sites}`
      + " · 32 lanes, 1:1 coalescing · DRAM proxy only if all miss L1/L2"
      + (burst ? " · wait-end bursts exceed GPU peak" : "") + "</div>";
  }
  // The plot's frame: its width and height, the timeline's x range (S.FRAME, so the plot
  // starts and ends where the rows do), and the cycle window drawn (the timeline's zoom
  // under `absolute`, else the whole interval), on a linear axis: the timeline's folds
  // are not drawn here. Each series' window stats and each axis' top are set here.
  // The run-start span a graph x and a zoom fraction are measured on: the timeline's one span, or the
  // activity's own end when an SM filter keeps no SM (the model then has no span).
  const zoomSpan = () => S.MODEL.groups.length ? S.MODEL.span : activityOf().end;
  function plotFrame(a) {
    const H = GRAPH.height, { W, x0, x1 } = S.FRAME, abs = S.MODEL.base === "absolute";
    const span = abs ? zoomSpan() : a.end;
    const lo = abs && S.ZOOM ? S.ZOOM.f0 * span : 0;
    const hi = Math.max(lo + 1, abs && S.ZOOM ? S.ZOOM.f1 * span : span);
    const count = GRAPH.scale === "count", tb = GRAPH.bandwidthUnit === "tb";
    const axes = { population: { max: count ? 1 : 100, unit: count ? "count" : "%" },
                   bandwidth: { max: tb ? 0.001 : 100, unit: tb ? "TB/s" : "%" } };
    SERIES.forEach((s) => {
      s.stats = M.populationStats(s.curve, lo, hi, s.start, s.end);
      axes[s.axis].max = Math.max(axes[s.axis].max, s.curve.peak * s.factor);
    });
    return { W, H, x0, x1, span, lo, hi, axes };
  }
  function plotSvg({ W, H, x0, x1, span, lo, hi, axes }) {
    const x = (t) => x0 + (t - lo) / (hi - lo) * (x1 - x0), y = (f) => H - 18 - (H - 26) * f;
    let svg = "";
    [0, 0.5, 1].forEach((f) => {
      ["population", "bandwidth"].forEach((axis) => {
        if (!SERIES.some((s) => s.axis === axis)) return;
        const { max, unit } = axes[axis], n = max * f, left = axis === "population";
        const value = unit === "TB/s" ? Number(n.toPrecision(3)) : Number.isInteger(n) ? n : n.toFixed(1);
        svg += `<text class="kt-ax" x="${left ? x0 - 6 : x1 + 6}" y="${y(f) + 3}" `
          + `text-anchor="${left ? "end" : "start"}">${esc(value + " " + unit)}</text>`;
      });
      svg += `<line class="kt-grid" x1="${x0}" x2="${x1}" y1="${y(f)}" y2="${y(f)}"/>`;
    });
    SERIES.forEach((s) => {
      const points = M.populationPlot(s.curve, lo, hi, x1 - x0);
      const cy = (p) => y(p.active * s.factor / axes[s.axis].max).toFixed(2);
      const path = `M${x0},${cy(points[0])}`
        + points.slice(1).map((p) => `H${x(p.t).toFixed(2)}V${cy(p)}`).join("");
      svg += `<path data-activity-series="${esc(s.id)}" d="${path}" fill="none" stroke="${s.color}" `
        + `stroke-width="1.4" stroke-dasharray="${s.dash}"/>`;
    });
    return `<svg class="kt-activity-plot" width="${W}" height="${H}" role="img" `
      + `aria-label="Live populations and load bandwidth" aria-description="Drag to zoom a time range · `
      + `shift-drag to pan · Ctrl/⌘ wheel to zoom · double-click to reset" data-lo="${lo}" data-hi="${hi}" `
      + `data-span="${span}" data-x0="${x0}" data-x1="${x1}" style="cursor:crosshair;touch-action:pan-y pinch-zoom">`
      + `${svg}<line class="kt-activity-cursor" x1="${x0}" x2="${x0}" y1="4" y2="${H - 16}" `
      + `stroke="var(--muted)" visibility="hidden"/><text class="kt-ax" x="${x0}" y="${H - 3}">`
      + `${esc(Math.round(lo) + " cy absolute")}</text><text class="kt-ax" x="${x1}" y="${H - 3}" `
      + `text-anchor="end">${esc(Math.round(hi) + " cy")}</text></svg>`;
  }
  const swatch = (s) => `<svg width="18" height="8" aria-hidden="true"><path d="M0,4H18" stroke="${s.color}" `
    + `stroke-width="1.5" stroke-dasharray="${s.dash}"/></svg>`;
  function statsHtml({ lo, hi }) {
    const cell = (s, k) => `<td data-stat="${k}">${activityValue(s.stats?.[k], s)}</td>`;
    const active = (s) => (s.stats ? Math.round(s.stats.lo) + "–" + Math.round(s.stats.hi)
      : "outside window");
    const rows = SERIES.map((s) => `<tr data-activity-stats="${esc(s.id)}"><td>${swatch(s)}${esc(s.label)}`
      + `</td>${["min", "avg", "max"].map((k) => cell(s, k)).join("")}<td>${active(s)}</td></tr>`);
    // Open, the summary keeps its place at the legend line's end and the table and its note take the next line.
    return `<details class="kt-activity-stats" data-setting="ktime.activity.stats"${GRAPH.stats ? " open" : ""}><summary>window stats · `
      + `${Math.round(lo)}–${Math.round(hi)} cy</summary><div class="kt-activity-statsbody"><table><thead><tr>`
      + `<th>series</th><th>min</th><th>avg</th><th>max</th><th>active interval (cy)</th></tr></thead>`
      + `<tbody>${rows.join("")}</tbody></table><span class="kt-lg">Cycle-weighted, from each scope's first warp `
      + `to its last; idle gaps inside count.</span></div></details>`;
  }
  function wire() {
    if (!S.canvasEl) return;
    S.canvasEl.querySelectorAll("[data-activity]").forEach((el) => {
      el.onchange = () => setGraph(el.dataset.activity, el.type === "checkbox" ? el.checked : el.value);
    });
    S.canvasEl.querySelectorAll(".kt-activity-toggle").forEach((el) => { el.onclick = () => setGraph("show", !GRAPH.show); });
    S.canvasEl.querySelectorAll("[data-stall-type]").forEach((el) => {
      el.onchange = () => {
        if (el.checked) STALL_TYPES.add(el.dataset.stallType);
        else STALL_TYPES.delete(el.dataset.stallType);
        render();
      };
    });
    // The graph's presses stay in it (Escape still bubbles: the pane closes the fold it was pressed in).
    const keep = (e) => {
      if (e.type !== "keydown" || e.key !== "Escape") e.stopPropagation();
    };
    S.canvasEl.querySelectorAll(".kt-activity, .kt-activity-toggle").forEach((el) => {
      ["mousedown", "click", "keydown", "wheel"].forEach((event) => el.addEventListener(event, keep));
    });
    const stats = S.canvasEl.querySelector(".kt-activity-stats");
    if (stats) stats.querySelector("summary").onclick = (e) => {
      e.preventDefault();
      setGraph("stats", !GRAPH.stats);
    };
    const plot = S.canvasEl.querySelector(".kt-activity-plot");
    if (plot) wirePlot(plot);
  }
  // The plot shares the timeline's zoom: a drag selects a cycle range (Shift-drag pans),
  // Ctrl/⌘+wheel zooms about the pointer, a double click resets; a hover reads every series.
  function wirePlot(plot) {
    let drag = null;
    const geom = () => Object.fromEntries(Object.entries(plot.dataset).map(([k, v]) => [k, Number(v)]));
    const xOf = (e, g) => Math.max(g.x0, Math.min(g.x1, e.clientX - plot.getBoundingClientRect().left));
    const cyAt = (g, px) => g.lo + (px - g.x0) / (g.x1 - g.x0) * (g.hi - g.lo);
    const stop = (e) => { e.preventDefault(); e.stopPropagation(); };
    const zoomCycles = (lo, hi) => {
      tip.hide();
      if (S.TBASE !== "absolute") setTimeBase("absolute", { persist: false });
      setZoom(lo / zoomSpan(), hi / zoomSpan());
    };
    plot.onpointerdown = (e) => {
      // a pinch's second finger starts no second selection, which would leave the first one's band drawn
      if (e.button !== 0 || !e.isPrimary) return;
      stop(e);
      const g = geom(), px = xOf(e, g);
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      const attrs = { class: "kt-activity-selection", x: px, y: 4, width: 0, height: +plot.getAttribute("height") - 20,
                      fill: "var(--accent)", "fill-opacity": 0.2, stroke: "var(--accent)",
                      "pointer-events": "none" };
      for (const [key, value] of Object.entries(attrs)) rect.setAttribute(key, value);
      plot.appendChild(rect);
      drag = { ...g, px, pan: e.shiftKey, rect, pointer: e.pointerId };
      plot.setPointerCapture(e.pointerId);
      tip.hide();
    };
    // the selection follows the pointer that started it, so a second finger's move or lift neither moves its band
    // nor ends it (a cancel of any pointer still ends it, as a pinch's does)
    plot.onpointermove = (e) => {
      if (!drag || e.pointerId !== drag.pointer) return;
      e.stopPropagation();
      const px = xOf(e, geom());
      drag.rect.setAttribute("x", Math.min(px, drag.px));
      drag.rect.setAttribute("width", Math.abs(px - drag.px));
    };
    plot.onpointerup = (e) => {
      if (!drag || e.pointerId !== drag.pointer) return;
      e.stopPropagation();
      const d = drag, px = xOf(e, geom());
      drag = null;
      d.rect.remove();
      if (plot.hasPointerCapture(e.pointerId)) plot.releasePointerCapture(e.pointerId);
      if (Math.abs(px - d.px) < 3) return;
      const from = cyAt(d, d.px), to = cyAt(d, px), delta = from - to;
      if (d.pan) zoomCycles(d.lo + delta, d.hi + delta);
      else zoomCycles(Math.min(from, to), Math.max(from, to));
    };
    plot.onpointercancel = () => { drag?.rect.remove(); drag = null; };
    plot.ondblclick = (e) => {
      stop(e);
      tip.hide();
      resetZoom();
    };
    plot.addEventListener("wheel", (e) => {
      if (!e.ctrlKey && !e.metaKey) return;
      stop(e);
      const g = geom(), fraction = (xOf(e, g) - g.x0) / (g.x1 - g.x0), at = g.lo + fraction * (g.hi - g.lo);
      const width = (g.hi - g.lo) * Math.exp(Math.max(-1, Math.min(1, e.deltaY * 0.005)));
      zoomCycles(at - fraction * width, at + (1 - fraction) * width);
    }, { passive: false });
    plot.onmousemove = (e) => {
      if (drag) return;
      e.stopPropagation();
      queueHover(null);
      queueFollowGap();
      if (hoverIntent()) hoverIntent().drop("ktmark");
      if (S.MARKLIT) setMarkLit(null);
      const g = geom(), px = xOf(e, g), t = cyAt(g, px);
      const cursor = plot.querySelector(".kt-activity-cursor");
      // under the page's pin (held) the cursor lights nothing; the tip below still answers
      if (held && held()) cursor.setAttribute("visibility", "hidden");
      else {
        cursor.setAttribute("x1", px);
        cursor.setAttribute("x2", px);
        cursor.setAttribute("visibility", "visible");
      }
      if (!tip.has()) return;
      tip.show(`<b>${Math.round(t)} cy absolute</b>` + SERIES.map((s) => {
        const n = M.populationAt(s.curve, t);
        const per = s.axis === "bandwidth" ? " bytes / " + GRAPH.window + " cy" : " captured";
        return `<div>${esc(s.label)}: <b>${activityValue(n, s)}</b> · ${n}${per}</div>`;
      }).join(""), "activity");
      tip.move(e);
    };
    plot.onmouseleave = () => {
      plot.querySelector(".kt-activity-cursor").setAttribute("visibility", "hidden");
      tip.hide();
    };
  }
  // a pin was set or released (Ktimeline.resetHovers): the cursor a hover drew goes
  function resetHover() {
    const c = S.canvasEl && S.canvasEl.querySelector ? S.canvasEl.querySelector(".kt-activity-cursor") : null;
    if (c) c.setAttribute("visibility", "hidden");
  }
  return { html, barButtonHtml, wire, reset, resetHover, setGraph, zoomSpan, series: () => SERIES,
           graph: () => ({ ...GRAPH, stallTypes: [...STALL_TYPES].join(",") }) };
};
