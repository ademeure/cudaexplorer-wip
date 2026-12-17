"use strict";
// The launch pane's rules, free of the DOM and of pane state: verbs and subjects,
// plan bodies and parsers, the ktime capture options and their words, and the
// plan header and summary lines. launchpane.js draws with them; node requires it.
const LaunchRules = (function () {
  // The page takes Panes.esc (fmt.js's escHtml, which escapes ' too); node, where no Panes exists, takes _esc,
  // whose output the node tests of launchinfile.js and launchpaint.js read as it stands.
  const _esc = (s) => String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
  const esc = (typeof Panes === "object" && Panes && Panes.esc) || _esc;
  // The serve's plan_eval.DEFAULT_BENCH: what `time` runs without a plan bench.
  const BENCH_BODY = { benchtime: 0.25, warmup: 10 };
  const VERBS = {
    run:     { busy: "running",   label: "run",       tip: "Run once; check outputs against the plan’s expected values" },
    time:    { busy: "timing",    label: "perf",      tip: "Quick GPU-event timing with summary power readings and no trace (the plan's bench block, else " + BENCH_BODY.benchtime + " s after " + BENCH_BODY.warmup + " warm-ups)" },
    trace:   { busy: "tracing",   label: "CUDA trace", tip: "Capture source values; choose warps in CUDA trace" },
    sass_trace: { busy: "tracing SASS", label: "SASS trace", tip: "Record every SASS destination write for the chosen warps" },
    profile: { busy: "profiling", label: "NCU profile", tip: "Collect Nsight Compute metrics with this launch plan" },
    ktime:   { busy: "capturing the Warp timeline", planBusy: "planning the Warp timeline", label: "Warp timeline", tip: "Measure warp waits; configure in Warp timeline" },
    build:   { busy: "building",  label: "build",          tip: "Build only: compile the source and run nothing; After build does not fire" },
  };
  // The vocabularies live in uicaps.js, which updates them in place from GET /api/status.
  const CAPS = (typeof UICaps === "object" && UICaps) ? UICaps.caps
             : require("./uicaps.js").caps;
  const { verb_order: VERB_ORDER, kind_verbs: KIND_VERBS,
          autorun_modes: AUTORUN_MODES, formats: FORMATS,
          prof_modes: PROF_MODES } = CAPS;
  const FORMAT_LABEL = { toml: "TOML", python: "Python" };
  const FORMAT_LANG = { toml: "kplan-toml", python: "kplan-python" };
  function formatLabel(f) { return FORMAT_LABEL[f] || String(f || ""); }
  function langFor(f) { return FORMAT_LANG[f] || FORMAT_LANG.toml; }
  function formatOf(plan) {
    const f = plan && plan.format;
    return FORMATS.indexOf(f) >= 0 ? f : FORMATS[0];
  }
  function kindOf(s) { return (s && s.kind) || "artifact"; }
  function verbsFor(s) { return KIND_VERBS[kindOf(s)] || KIND_VERBS.artifact; }
  function hasVerb(s, v) { return verbsFor(s).indexOf(v) >= 0; }
  function subjectKey(s) {
    if (!s) return "";
    if (s.kind === "project")
      return "project:" + s.pid + "::" + s.tid + "::" + (s.fid || "");
    return "artifact:" + (s.name || "") + "::" + (s.fn || "");
  }
  function sameSubject(a, b) {
    if (!a || !b) return false;
    if (subjectKey(a) === subjectKey(b)) return true;
    if (a.kind !== "artifact" || b.kind !== "artifact") return false;
    if ((a.fn || "") !== (b.fn || "")) return false;
    return !!(a.alias && a.alias === b.name) || !!(b.alias && b.alias === a.name);
  }
  function subjectLabel(s) {
    if (!s || !s.name && !s.pid) return "";
    if (s.kind === "project") {
      const head = s.pid + " / " + s.tid;
      const fn = s.short || s.fn;
      return head + (fn ? " · " + fn : "") + (s.name ? " (" + s.name + ")" : "");
    }
    return (s.name || "") + (s.fn ? " · " + s.fn : "");
  }
  function planBody(s) {
    if (!s) return null;
    if (s.kind === "project") {
      if (!s.pid || !s.tid || !s.fn) return null;
      return { project: s.pid, target: s.tid, function: s.fn };
    }
    if (!s.name || !s.fn) return null;
    return { name: s.name, function: s.fn };
  }
  // SassTrace.parseLanes is the one grammar; text that is not a lane list throws, so a typo refuses.
  function parseLaneList(raw) {
    const ST = (typeof window !== "undefined" && window.SassTrace) || require("./sasstrace.js");
    const lanes = ST.parseLanes(raw);
    if (lanes === undefined) throw new Error("SASS trace: lanes must be 0-7, 0,5,31 or all (0..31)");
    return lanes;
  }
  // "lo-hi" or several "lo-hi, lo-hi" (each [lo, hi) in the original kernel's rows, at most 64), or blank for every
  // row. Anything else throws: a bad range must not trace every row.
  function parseRowRanges(raw) {
    const t = String(raw == null ? "" : raw).trim();
    if (!t) return null;
    const ranges = t.split(",").map((part) => /^\s*(\d+)\s*-\s*(\d+)\s*$/.exec(part));
    if (ranges.length > 64 || ranges.some((m) => !m || +m[1] >= +m[2]))
      throw new Error("SASS trace: rows recorded must be lo-hi (lo < hi), e.g. 120-140, or up to 64 of them, "
                      + "e.g. 120-140, 300-310");
    return ranges.map((m) => [+m[1], +m[2]]);
  }
  // The CUDA trace's source lines: "first-last" (first <= last), one line "12", or blank for every line. A typo throws:
  // it must not trace other lines.
  function parseLineRange(raw) {
    const t = String(raw == null ? "" : raw).trim();
    if (!t) return null;
    const m = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(t);
    const first = m ? +m[1] : 0, last = m ? +(m[2] || m[1]) : 0;
    if (!m || first < 1 || first > last)
      throw new Error("CUDA trace: lines must be first-last (first <= last), e.g. 12-40, or blank for all");
    return [first, last];
  }
  // A typo throws: it must not trace another block.
  function parseCtaText(raw) {
    const t = String(raw == null ? "" : raw).trim();
    if (!t) return null;
    if (!/^\d+(\s*,\s*\d+){0,2}$/.test(t))
      throw new Error("SASS trace: block must be its index (3), x,y,z (1,0,0), or a set of warps (blocks=0,17,40 in_block=0,3)");
    return t.split(",").map(v => +v.trim());
  }
  // {cta, warp} when Block names a block (docs/SASS_TRACE.md §9), the text of a set of warps when
  // Block holds one, else {first, count}; null at the defaults, so the serve picks its own default warp.
  function sassTraceWarps(st) {
    // a set of warps, in the trace ops' text form (docs/SASS_TRACE.md §9 "A set of warps"): the
    // serve checks it against the launch and refuses in words
    const set = String(st.stCta == null ? "" : st.stCta).trim().toLowerCase();
    if (set.includes("=")) return set;
    const cta = parseCtaText(st.stCta);
    if (!cta) {
      const first = Math.max(0, parseInt(st.stFirst, 10) || 0);
      // `auto` (or nothing) from warp 0 is the serve's default, every warp of block 0 up to 8; a number is that many
      const auto = st.stCount == null || /^\s*(auto)?\s*$/i.test(String(st.stCount));
      if (auto) return first === 0 ? null : { first, count: 1 };
      return { first, count: Math.max(1, parseInt(st.stCount, 10) || 1) };
    }
    const wt = String(st.stWarpInCta == null ? "0" : st.stWarpInCta).trim() || "0";
    if (wt !== "all" && !/^\d+$/.test(wt))
      throw new Error(/* not a wait: a code example or abbreviated explanation. */ "SASS trace: warp in block must be an index (0, 1, ...) or all");
    return { cta, warp: wt === "all" ? "all" : +wt };
  }
  function parseWarp(raw) {
    const w = String(raw == null ? "" : raw).trim().toLowerCase();
    if (w === "all" || w === "*" || w === "-1") return -1;
    if (/^\d+$/.test(w)) return +w;
    return undefined;
  }
  // A set of warps, in the words the trace op takes as text: "blocks=0,17,40 in_block=0,3"
  // (docs/HEADLESS.md "Choosing the warps a CUDA trace records"). The serve checks it and
  // refuses in words, so the page only tells a set from an index.
  function parseWarpSet(raw) {
    const w = String(raw == null ? "" : raw).trim().toLowerCase();
    return w.includes("=") ? w : undefined;
  }
  // The ktime loop mode (D8) is a launch option, not a view setting: it changes
  // what the engine instruments (D11.1 rule 12).
  const REGISTER_MODES = ["no-change", "same-occupancy", "same-waves", "lower-occupancy"];
  // Unset: a hang capture (D15) needs four fresh registers and lets occupancy fall; others keep
  // the grid's number of waves (D7 THE SAME WAVES).
  const registerModeOf = (value, capture) =>
    value || (capture === "hang" ? "lower-occupancy" : "same-waves");
  const HOMES_MODES = ["auto", "auto-unsafe", "uniform", "register"];
  const homesOf = value => value || "auto";
  const HOMES_LABELS = {
    auto: "cheapest; uniform under lane divergence (BSSY)",
    "auto-unsafe": "cheapest under divergence (unsafe)",
    uniform: "uniform registers",
    register: "ordinary registers",
  };
  // `total-global`: total + hidden only for waits on a global load (LDG, LDGSTS, generic LD).
  const LATENCY_MODES = ["exposed", "total", "total-global"];
  // The serve's own default (ktime/model.py LATENCY_DEFAULT; tests/test_ktime_defaults.py pins them equal).
  const LATENCY_DEFAULT = "total-global";
  // The latency a capture of these choices measures: the one chosen, else its mode's default, which for a direct
  // capture is the exposed wait (ktime/direct.py direct_latency).
  const latencyShown = (raw) => LATENCY_MODES.includes(raw.latency) ? raw.latency
    : raw.capture_mode === "direct" ? LATENCY_MODES[0] : LATENCY_DEFAULT;
  const LATENCY_NAMES = {
    exposed: "exposed wait",
    total: "total + hidden, every wait",
    "total-global": "total + hidden, global loads only",
  };
  // The short line beside the Latency menu; the row's tooltip (launchktime.js TIPS.latency) explains the modes.
  const LATENCY_LABELS = {
    exposed: "stall cycles only",
    total: "full latency of every wait · 1 register each",
    "total-global": "full latency of global loads (not TMA) · 1 register each",
  };
  const SECTIONS_TIP = "Time only part of the kernel, such as one loop or block, to add less code. Give SASS " +
    /* not a wait: a menu item's name. */
    "address or row ranges such as 0x120-0x180 or #40..#52, or use ⚑ › Warp timeline section from here… in the " +
    "SASS pane. Entry and exit still get a clock, and waits outside the sections are listed but not timed.";
  const sectionsHint = (K) => {
    const n = ktimeSectionsOf(K && K.points).length;
    return n ? plural(n, "section") + " · entry and exits stay · the rest is listed, not timed"
      : "every row may get a clock";
  };
  const LATENCY_SHORT = { exposed: "exposed", total: "total + hidden",
    "total-global": "total + hidden (global loads)" };
  // What of the kernel ktime may change so the scheduler can prove the timing build (the reported case; the serve's
  // ktime/schedule.py VALUES and DEFAULT, which tests/test_ktime_schedule_surfaces.py pins equal).
  const SCHEDULE_MODES = ["proven", "repair", "reschedule", "force"];
  const SCHEDULE_DEFAULT = "repair";
  const scheduleOf = value => SCHEDULE_MODES.includes(value) ? value : SCHEDULE_DEFAULT;
  const SCHEDULE_HINTS = {
    proven: "only ktime's own rows change; an unproven pair refuses the build",
    repair: "frees an unproven pair's own rows and builds again; the run is labelled as changed",
    reschedule: "the scheduler may re-solve the kernel's control words; labelled as changed",
    force: "an unproven pair of the compiler's rows ships; the run is labelled unverified",
  };
  const CAPTURE_MODES = ["detailed", "direct", "lifetime", "hang"];
  const CAPTURE_NAMES = { detailed: "waits (detailed)", direct: "waits (direct, every point)",
    lifetime: "warp lifetimes (low overhead)", hang: "hang (nonterminating kernel)" };
  // Each mode button's tooltip: what it records and when to pick it.
  const CAPTURE_HELP = {
    detailed: "Times each wait, so the timeline shows where warps stall and for how many cycles. A wait is " +
      "where a warp stops until a load, a barrier or another earlier result is ready. It adds a few instructions " +
      "and registers per timed wait.",
    direct: "Times every wait in one build, storing each clock read to memory as it is taken. Pick it for a big " +
      "kernel, where Detailed waits leaves waits out or cannot keep loop firings. It logs each warp's latest loop " +
      "firings and reads back more data. It records no loop start clock or iteration count, and it builds for " +
      "sm_100a, sm_103a and sm_120a only.",
    lifetime: "Records only when each warp starts and ends, so the kernel runs almost unchanged. That is one " +
      "16-byte store per warp. Use it to see load balance and tail effects, or when Detailed waits cannot build.",
    hang: "For a kernel that never finishes (a deadlock or a livelock). Every clock read is stored as it is " +
      "taken, and the kernel runs once under a short watchdog and is then stopped, so the timeline shows where " +
      "each warp got stuck." };
  // A NANOSLEEP chain after the exit stamp, before the exit stores, so a
  // persistent kernel's other warps can finish. `persistent` = the serve's 1 ms.
  const SETTLE_CHOICES = ["none", "persistent", "custom"];
  const SETTLE_NAMES = { none: "none", persistent: "persistent kernel (1 ms)", custom: "custom ns" };
  function ktimeSettleOf(raw) {
    raw = raw || {};
    if (raw.persistent === true || raw.persistent === "true") return "persistent";
    if (raw.settle === "custom" || String(raw.settle_ns == null ? "" : raw.settle_ns).trim() !== "") return "custom";
    return "none";
  }
  function ktimeSettleEdit(raw, choice, ns) {
    const out = Object.assign({}, raw || {});
    if (!SETTLE_CHOICES.includes(choice)) throw new Error("settle must be none, persistent or custom");
    delete out.persistent; delete out.settle;
    if (choice === "custom") { out.settle = "custom"; out.settle_ns = String(ns == null ? (raw && raw.settle_ns) || "" : ns); }
    else { delete out.settle_ns; if (choice === "persistent") out.persistent = true; }
    return out;
  }
  const registerModeLabel = (value, capture) => registerModeOf(value, capture).replaceAll("-", " ");
  const REGISTER_LABELS = {
    "no-change": "keep register count",
    "same-occupancy": "same occupancy",
    "same-waves": "same number of waves",
    "lower-occupancy": "allow lower occupancy",
  };
  // `immediate` is off the menu (the ring keeps every loop point at a third of the
  // cost); it shows only while a state already uses it.
  const LOOP_MODES = ["last", "immediate", "ring", "early"];
  const LOOP_MENU = ["last", "ring", "early"];
  const isRingLoop = (v) => v === "ring" || v === "early";
  const RING_STORAGES = ["smem", "global"];
  const RING_SCOPES = ["loops", "all"];
  const LOOP_NAMES = {
    last: "last iteration",
    ring: "early + recent (ring)",
    early: "early (ring)",
    immediate: "all firings, global ring (legacy)",
  };
  const LOOP_HELP = {
    last: "each loop point keeps its last iteration; each loop, its start clock and count",
    immediate: "every firing, in a global-memory ring; slow",
    ring: "every iteration until the ring fills, then early + newest",
    early: "every iteration until full, then keeps overwriting the last slot",
  };
  // What the choice changes outside loops (the plan preview makes it concrete: ktimeOutsideLine).
  const LOOP_OUTSIDE = {
    last: "a start clock and an iteration count per loop that holds a point",
    ring: "shared memory per warp (or global memory with ring_storage=global); clusters need global",
    early: "shared memory per warp (or global memory with ring_storage=global); clusters need global",
    immediate: "refuses any warp filter; its setup comes out of the read-back budget",
    direct: "the log shares the capture buffer with every wait's clocks",
  };
  // Keep modes the serve no longer takes (it refuses them with `ktime_loop_mode_removed`). A choice
  // saved in this browser before they went resolves to `last`, and the keep row says why once.
  const LOOP_REMOVED = ["stats", "totals"];
  const LOOP_REMOVED_NOTE = "first + last was removed; last iteration now also records each loop's start " +
    "clock and iteration count";
  const loopModeRemoved = (v) => LOOP_REMOVED.includes(String(v));
  // Every storage access is guarded: a page with no storage must still work.
  const LS_LOOPS = "kt.loops";
  function lsGetRaw(k) {
    try { return localStorage.getItem(k); } catch (e) { return null; }
  }
  function lsSetRaw(k, v) {
    try { localStorage.setItem(k, v); } catch (e) { /* no storage: fine */ }
  }
  function loopModeOf(v) {
    return LOOP_MODES.indexOf(String(v)) >= 0 ? String(v) : LOOP_MODES[0];
  }
  // Profiled sections (D2.5) persist in the capture's points and ride as typed:
  // ktime/select.py parse_sections is the one judge. These helpers only split.
  function ktimeSectionsOf(raw) {
    let p;
    try { p = ktimeSelection(raw, "points") || {}; } catch (e) { return []; }
    const v = p.sections;
    if (v == null) return [];
    if (typeof v === "string") return v.split(",").map(t => t.trim()).filter(Boolean);
    return Array.isArray(v) ? v.slice() : [];
  }
  const sectionText = (e) => typeof e === "string" ? e.trim()
    : Array.isArray(e) ? e.join("-")
    : e && typeof e === "object" ? (e.first + "-" + e.last) : String(e);
  function ktimeSectionsText(raw) {
    return ktimeSectionsOf(raw).map(sectionText).join(", ");
  }
  // A list stays a list, so a structured entry keeps its form and name.
  function ktimeSectionsEdit(raw, text) {
    const p = { ...(ktimeSelection(raw, "points") || {}) };
    if (Array.isArray(text)) {
      if (text.length) p.sections = text; else delete p.sections;
    } else {
      const t = String(text == null ? "" : text).trim();
      if (t) p.sections = t; else delete p.sections;
    }
    return Object.keys(p).length ? JSON.stringify(p) : "";
  }
  // A string stays a string, a list keeps its other entries untouched.
  function ktimeSectionsChange(raw, entry, drop) {
    let v;
    try { v = (ktimeSelection(raw, "points") || {}).sections; } catch (e) { v = undefined; }
    if (Array.isArray(v)) {
      const left = drop == null ? v.slice() : v.filter(e => sectionText(e) !== String(drop).trim());
      return entry == null ? left : left.concat([entry]);
    }
    const left = ktimeSectionsOf(raw).map(sectionText)
      .filter(t => drop == null || t !== String(drop).trim());
    return (entry == null ? left : left.concat([entry])).join(", ");
  }
  function ktimeSelection(raw, key) {
    if (!String(raw || "").trim()) return undefined;
    let value;
    try { value = JSON.parse(raw); }
    catch (e) { throw new Error(key + " needs valid JSON"); }
    if (!value || Array.isArray(value) || typeof value !== "object")
      throw new Error(key + " needs a JSON object");
    return value;
  }
  const QUICK_PRIORITIES = ["start", "middle", "end"];
  function ktimeQuickPriority(raw) {
    try { return (ktimeSelection(raw, "points") || {}).quick_priority || "start"; }
    catch (e) { return "start"; } // the points field reports invalid JSON
  }
  // The exit stores' L2 hint the capture settings offer (D5 store_cache). Evict last acts only on 256-bit stores,
  // which store width auto never builds, so it stays the CLI's.
  const STORE_CACHES = ["normal", "evict-first"];
  function ktimeOptions(raw) {
    raw = raw || {};
    // The page no longer sets exit_yield, timebase or store_width: the serve's defaults ride.
    const out = { quick: !!raw.quick, wait_shape: raw.wait_shape || "auto",
      register_mode: registerModeOf(raw.register_mode, raw.capture_mode), homes: homesOf(raw.homes) };
    if (raw.capture_mode != null) {
      out.capture_mode = raw.capture_mode;
      if (!CAPTURE_MODES.includes(out.capture_mode)) throw new Error("invalid capture mode");
    }
    if (raw.store_cache != null) {
      out.store_cache = raw.store_cache;
      if (!STORE_CACHES.includes(out.store_cache)) throw new Error("invalid exit store cache policy");
    }
    if (!REGISTER_MODES.includes(out.register_mode)) throw new Error("invalid register mode");
    if (!HOMES_MODES.includes(out.homes)) throw new Error("invalid homes mode");
    // Ride only when the pane set them: the serve's defaults stay the serve's.
    if (raw.latency != null && String(raw.latency).trim() !== "") {
      out.latency = String(raw.latency).trim();
      if (!LATENCY_MODES.includes(out.latency)) throw new Error("invalid latency mode");
    }
    // Rides only when the person chose another than the default, so the driver's default stays its own; never
    // for a hang capture, which builds as proven whatever the request says (ktime/schedule.py).
    if (raw.schedule != null && raw.schedule !== "" && raw.schedule !== SCHEDULE_DEFAULT
        && out.capture_mode !== "hang") {
      if (!SCHEDULE_MODES.includes(raw.schedule)) throw new Error("invalid schedule");
      out.schedule = raw.schedule;
    }
    for (const key of ["max_registers", "max_shards", "settle_ns", "timeout", "total_timeout", "ring_bytes", "readback_bytes"]) {
      const value = String(raw[key] == null ? "" : raw[key]).trim();
      // the shards cap is the detailed build's alone: a direct capture is one build
      if (!value || (key === "max_shards" && out.capture_mode === "direct")) continue;
      const n = Number(value);
      if (key === "total_timeout") {
        if (!Number.isFinite(n) || n <= 0)
          throw new Error("total budget needs a number greater than zero");
      } else if (key === "timeout") {
        if (!Number.isFinite(n)) throw new Error("dispatch timeout needs a number");
      } else if (!/^\d+$/.test(value) || !Number.isSafeInteger(n))
        throw new Error(key + " needs a whole number");
      out[key] = n;
    }
    // The serve's bound (serve/ktime_request.py _MAX_SETTLE_NS), said here first.
    if (out.settle_ns != null && out.settle_ns > 20000000)
      throw new Error("settle is at most 20 ms (20000000 ns)");
    if (raw.ring_storage != null && String(raw.ring_storage).trim() !== "") {
      const rs = String(raw.ring_storage).trim();
      if (!RING_STORAGES.includes(rs)) throw new Error("ring_storage must be smem or global");
      if (rs !== "smem") out.ring_storage = rs;
    }
    if (raw.ring_scope != null && String(raw.ring_scope).trim() !== "") {
      const sc = String(raw.ring_scope).trim();
      if (!RING_SCOPES.includes(sc)) throw new Error("ring_scope must be loops or all");
      if (sc !== "loops") out.ring_scope = sc;
    }
    const maxRing = out.ring_storage === "global" ? 1048576 : 131072;
    if (out.ring_bytes != null && (out.ring_bytes < 64 || out.ring_bytes > maxRing
        || (out.ring_bytes & (out.ring_bytes - 1))))
      throw new Error("ring size must be a power of two from 64 B to " + (maxRing / 1024) + " KiB per warp");
    for (const key of ["points", "warps"]) {
      const value = ktimeSelection(raw[key], key);
      if (value) out[key] = value;
    }
    if (out.points && Object.hasOwn(out.points, "quick_priority") &&
        !QUICK_PRIORITIES.includes(out.points.quick_priority))
      throw new Error("quick priority must be start, middle or end");
    if (out.quick) out.points = { ...out.points,
      quick_priority: out.points?.quick_priority || "start" };
    const w = out.warps || {}, whole = n => Number.isSafeInteger(n) && n >= 0;
    for (const [key, what] of [["ctas", "CTA"], ["smids", "SM"]]) {
      if (w[key] == null) continue;
      if (!Array.isArray(w[key]) || w[key].length !== 2 || !w[key].every(whole))
        throw new Error(what + " bounds need two nonnegative whole numbers");
      if (w[key][1] < w[key][0]) throw new Error("last " + what + " must be at least the first " + what);
    }
    for (const [key, what] of [["max_warps", "warp limit"], ["early", "early count"], ["late", "late count"]])
      if (w[key] != null && (!whole(w[key]) || !w[key]))
        throw new Error(what + " needs a whole number greater than zero");
    if (w.warp_in_cta != null && (!whole(w.warp_in_cta) || w.warp_in_cta > 31))
      throw new Error("warp within CTA must be an integer from 0 to 31");
    if (w.unit != null && !WARP_UNITS.includes(w.unit))
      throw new Error("warp unit must be one of " + WARP_UNITS.join(", "));
    if (w.by != null && !WARP_ORDERS.includes(w.by))
      throw new Error("warp order must be one of " + WARP_ORDERS.join(", "));
    if (raw.persistent) out.persistent = true;
    return out;
  }
  // Warp selection (D11): `counted` keeps only the first N warps to finish (the
  // engine's fallback over the readback budget). SMs and CTAs narrow any preset.
  const WARP_PRESETS = ["all", "per-cta", "1024", "counted", "early", "late", "early+late"];
  const WARP_UNITS = ["warp", "cta"];
  // "launch" = linear CTA id: what an over-budget by-entry request resolves to.
  const WARP_ORDERS = ["entry", "exit", "launch"];
  function ktimeWarpPreset(warps) {
    const w = warps || {};
    if (w.max_warps === 1024 && Object.keys(w).length === 1) return "1024";
    if (w.max_warps != null) return "counted";
    if (w.early != null && w.late != null) return "early+late";
    if (w.early != null) return "early";
    if (w.late != null) return "late";
    return w.warp_in_cta != null ? "per-cta" : "all";
  }
  // The fields the Warps row shows for a preset (the SM / CTA filters always).
  function ktimeWarpFields(p) {
    const grouped = ["early", "late", "early+late"].includes(p);
    return { early: p === "early" || p === "early+late", late: p === "late" || p === "early+late",
             max_warps: p === "counted", unit: grouped, by: grouped };
  }
  // What of the warps choice only the warp JSON shows, as "key value" words ("" when the Warps row shows it
  // all; null for JSON that does not read): a key outside the preset's fields, or a value its menus lack.
  function ktimeWarpHidden(raw) {
    let w;
    try { w = ktimeSelection(raw, "warps"); } catch (e) { return null; }
    if (!w) return "";
    const p = ktimeWarpPreset(w), f = ktimeWarpFields(p);
    const shows = { ...f, smids: true, ctas: true, max_warps: f.max_warps || p === "1024",
      by: f.by && w.by !== "launch", warp_in_cta: p === "per-cta" && w.warp_in_cta === 0 };
    return Object.keys(w).filter(k => shows[k] !== true).map(k => k + " " + JSON.stringify(w[k])).join(", ");
  }
  // Blank values remove the field; every other field survives, so advanced JSON outlives the controls.
  function ktimeWarpEdit(raw, key, values) {
    const warps = { ...(ktimeSelection(raw, "warps") || {}) };
    const number = v => /^\d+$/.test(v) && Number.isSafeInteger(Number(v)) ? Number(v) : v;
    const vals = values.map(v => String(v == null ? "" : v));
    if (key === "preset") {
      const p = vals[0];
      if (!WARP_PRESETS.includes(p)) throw new Error("warp preset must be one of " + WARP_PRESETS.join(", "));
      if (p === "1024") return JSON.stringify({max_warps:1024});
      if (p === "per-cta") return JSON.stringify({warp_in_cta:0});
      const early = warps.early, late = warps.late, cap = warps.max_warps;
      delete warps.early; delete warps.late; delete warps.max_warps; delete warps.warp_in_cta;
      if (p === "early" || p === "early+late") warps.early = early != null ? early : cap != null ? cap : 1;
      if (p === "late" || p === "early+late") warps.late = late != null ? late : 1;
      if (p === "counted") warps.max_warps = cap != null ? cap : early != null ? early : 1;
      if (!ktimeWarpFields(p).unit) { delete warps.unit; delete warps.by; }
    } else if (vals.every(v => !v.trim())) delete warps[key];
    else if (key === "ctas" || key === "smids") {
      const lo = vals[0].trim() || "0", hi = vals[1].trim() || lo;
      warps[key] = [number(lo), number(hi)];
    } else if (key === "unit" || key === "by") warps[key] = vals[0].trim();
    else warps[key] = number(vals[0].trim());
    return Object.keys(warps).length ? JSON.stringify(warps) : "";
  }
  const WARP_HELP = "Which warps record their clocks. Auto records as many CTAs as the capture buffer holds. A " +
    "limit, or early and late groups, keeps the first and last warps to run; filters keep only some SMs or CTAs. " +
    "How many warps the timeline draws is set above the timeline.";
  function ktimeWarpControl() {
    const num = (key, label, title) =>
      `<label title="${esc(title)}" data-tip="help">${label} <input data-kt-warp="${key}" aria-label="${esc(label === "first" ? "early count" : label === "last" ? "late count" : "captured warp limit")}" type="text" inputmode="numeric" size="3" placeholder="1"></label>`;
    const range = (key, name, first, last, title) =>
      `<label title="${esc(title)}" data-tip="help">${name} <input data-kt-warp="${key}" aria-label="${first}" type="text" inputmode="numeric" size="3" placeholder="0">–` +
      `<input data-kt-warp="${key}" aria-label="${last}" type="text" inputmode="numeric" size="3" placeholder="same"></label>`;
    return `<span class="lx-kt-warps">` +
      `<label><select data-kt-warp="preset" aria-label="warp selection preset">` +
        WARP_PRESETS.map(p => `<option value="${p}">${{all:"auto", "per-cta":"1 warp / CTA", "1024":"≤1024 warps",counted:"limit"}[p] || p}</option>`).join("") + `</select></label> ` +
      num("early", "first", "How many warps (or CTAs) form the early group: the first ones to start, or to finish") +
      num("late", "last", "How many warps (or CTAs) form the late group: the last ones to start, or to finish") +
      num("max_warps", "≤", "Record only the first N warps to finish; the others run without recording") +
      // Each select has its own label: a preset hides a field by its closest label.
      `<label title="Count the early and late groups in single warps or in whole CTAs" data-tip="help"><select data-kt-warp="unit" aria-label="warp group unit">` +
        `<option value="warp">warps</option><option value="cta">CTAs</option></select></label>` +
      `<label title="Order warps by when they start (entry) or when they finish (exit)" data-tip="help"><select data-kt-warp="by" aria-label="warp group order">` +
        `<option value="entry">by entry</option><option value="exit">by exit</option></select></label> ` +
      `<details class="lx-kt-warpfilters" id="lxKtWarpFilters"><summary aria-label="Warp capture filters">filters</summary>` +
        `<span class="lx-kt-warpfilterfields">` +
        range("smids", "SMs", "first SM", "last SM inclusive", "Record only warps on these SMs (first and last id, inclusive); blank: every SM. With a range, the early and late groups are counted per SM.") +
        range("ctas", "CTAs", "first CTA", "last CTA inclusive", "Record only these CTAs, by linear block id, first and last inclusive. Blank: every CTA; a blank last id: the first CTA only.") +
        `</span></details>` +
      `</span>`;
  }
  // The "time" menu: a type (kttypes.js owns the vocabulary) edits the type-owned
  // keys of the points JSON (classes, opcodes, an empty kinds, sass_blocks).
  // Marks belong to the ⚑ toggle, never a type: paramsFor adds points.marks.
  const KT = (typeof KtTypes === "object" && KtTypes) ? KtTypes : require("./kttypes.js");
  const POINT_CLASSES = KT.POINT_CLASSES;
  const userTypes = () => (typeof KT.list === "function" ? KT.list() : []);
  // `blocks` (D2.3) times each __sass__ block and no wait; `marks` keeps entry, exits and marks.
  const CLASS_PRESET_LABEL = Object.assign(Object.fromEntries(KT.BUILTINS.map(t => [t.id, t.label])),
    { custom: /* not a wait: a code example or abbreviated explanation. */ "Custom…" });
  const CLASS_HELP = "Which waits get a clock. A wait is where a warp stops until an earlier result is ready: a " +
    "load, a barrier, a tensor-core op. Timing fewer waits adds less code, so the kernel changes less. Kernel " +
    "entry and exit always get a clock. The list ▾ shows what the choice includes, and any change there makes " +
    "it Custom.";
  const NO_MARKS_WHY = "Place a mark first: a SASS row's ⚑ cell, or __mark__(\"name\") in the source";
  const BLOCKS_PICK = "sass_blocks";
  const NO_BLOCKS_WHY = "This kernel has no __sass__ blocks to time";
  // serve/ktime_blocks.py _TIME_THE_APPLY, for the tip.
  const TIME_THE_APPLY = "build again to apply inline SASS before timing it";
  const BLOCKS_READING_WHY = "Reading which __sass__ blocks the serve owes this patch";
  // The `__sass__` blocks a capture of `fn` owes (D2.3), from the serve's own
  // `sass_blocks` resolution, never re-derived here.
  // `owed: {}` = no inline-SASS apply beneath the patch (0); `owed: null` = an
  // apply from before bind reports (every block); no summary = the artifact's count.
  function ktimeBlockCount(inlineSass, served, fn) {
    const all = inlineSass ? Math.max(0, +inlineSass.blocks || 0) : 0;
    if (!all) return 0;
    const owed = served && typeof served === "object" ? served.owed : undefined;
    if (owed == null || typeof owed !== "object") return all;
    if (!fn) {
      const ids = new Set();
      Object.values(owed).forEach(per => {
        if (per && typeof per === "object") Object.keys(per).forEach(k => ids.add(k));
      });
      return ids.size;
    }
    const mine = owed[fn];
    return mine && typeof mine === "object" ? Object.keys(mine).length : 0;
  }
  // The kernel has blocks but the serve owes none: no inline-SASS apply lies under
  // the timed patch, so the words say what to time instead, as the serve's refusal does.
  function ktimeBlocksWhy(inlineSass, served, fn, top) {
    if (ktimeBlockCount(inlineSass, served, fn)) return "";
    const owed = served && typeof served === "object" ? served.owed : undefined;
    if (!(inlineSass && +inlineSass.blocks > 0 && owed && typeof owed === "object"
          && !Object.keys(owed).length)) return NO_BLOCKS_WHY;
    const where = "Inline SASS has not been applied to this build";
    return where + ": " + TIME_THE_APPLY;
  }
  const timesBlocks = (points) => !!points && points.sass_blocks === true;
  function ktimeClasses(points) {
    const c = points && Array.isArray(points.classes) ? points.classes : [];
    return POINT_CLASSES.filter(k => c.includes(k));
  }
  function ktimeOpcodes(points) {
    return points && Array.isArray(points.opcodes) ? points.opcodes.map(String) : [];
  }
  // `prefer` keeps the reader's pick while the JSON still matches it (two types may).
  function ktimeClassPreset(points, users, prefer) {
    return KT.match(points, users || userTypes(), prefer);
  }
  function ktimeClassEdit(raw, key, values, users) {
    const points = { ...(ktimeSelection(raw, "points") || {}) };
    const vals = (values || []).map(v => String(v == null ? "" : v));
    // With a class or an opcode the waits follow them; blocks alone need `kinds: []`;
    // nothing at all is every wait. A reader's own kinds filter is never touched.
    const settle = () => {
      const bare = Array.isArray(points.kinds) && !points.kinds.length;
      if (ktimeClasses(points).length || ktimeOpcodes(points).length) { if (bare) delete points.kinds; }
      else if (timesBlocks(points)) points.kinds = [];
      else if (bare) delete points.kinds;
    };
    if (key === "preset") {
      const p = vals[0];
      if (p !== "custom") {
        const all = users || userTypes();
        const t = KT.byId(p, all);
        if (!t) throw new Error("class preset must be one of " +
          [...Object.keys(CLASS_PRESET_LABEL), ...all.map(u => KT.userId(u.name))].join(", "));
        const next = KT.apply(points, t);
        Object.keys(points).forEach(k => delete points[k]);
        Object.assign(points, next);
      }
    } else if (key === "classes") {
      const blocks = vals.includes(BLOCKS_PICK);
      const bad = vals.filter(v => v !== BLOCKS_PICK && !POINT_CLASSES.includes(v));
      if (bad.length) throw new Error("unknown point class " + bad.join(", ") + "; the classes are " + POINT_CLASSES.join(", "));
      const list = POINT_CLASSES.filter(k => vals.includes(k));
      if (list.length) points.classes = list; else delete points.classes;
      if (blocks) points.sass_blocks = true; else delete points.sass_blocks;
      settle();
    } else if (key === "opcodes") {
      const parsed = KT.parseOpcodes(vals.join(","));
      if (parsed.error) throw new Error(parsed.error);
      if (parsed.list.length) points.opcodes = parsed.list; else delete points.opcodes;
      settle();
    } else throw new Error("unknown class edit " + key);
    return Object.keys(points).length ? JSON.stringify(points) : "";
  }
  function ktimeClassText(raw, users) {
    let p;
    try { p = ktimeSelection(raw, "points"); } catch (e) { return "points: invalid JSON"; }
    const all = users || userTypes();
    const id = ktimeClassPreset(p, all);
    if (id !== "custom" && id !== "all") {
      const t = KT.byId(id, all);
      return t.builtin ? t.label : t.name;
    }
    const c = ktimeClasses(p), ops = ktimeOpcodes(p);
    const kinds = p && Array.isArray(p.kinds) && p.kinds.length ? "kinds: " + p.kinds.join(", ") : "";
    const blocks = timesBlocks(p) ? " + SASS blocks" : "";
    const parts = [kinds, c.length ? "classes: " + c.join(", ") : "", ops.length ? "opcodes: " + ops.join(", ") : ""].filter(Boolean);
    if (!parts.length) return blocks ? "Every wait" + blocks : "";
    return parts.join(" + ") + blocks;
  }
  function ktimeWarpText(raw) {
    let w;
    try { w = ktimeSelection(raw, "warps"); } catch (e) { return "warps: invalid JSON"; }
    if (!w || !Object.keys(w).length) return "";
    const p = ktimeWarpPreset(w), unit = (w.unit || "warp") + "s";
    const bits = [];
    if (w.max_warps != null) bits.push("first " + w.max_warps + (w.late != null ? " + last " + w.late : "") + " warps to finish");
    else if (p === "per-cta") bits.push("warp " + w.warp_in_cta + " of each CTA");
    else if (p !== "all") bits.push([w.early != null ? "first " + w.early : null,
                                     w.late != null ? "last " + w.late : null]
      .filter(Boolean).join(" + ") + " " + unit + " by " + (w.by === "launch" ? "launch order" : (w.by || "entry")));
    if (w.smids) bits.push("SMs " + w.smids[0] + (w.smids[1] !== w.smids[0] ? "–" + w.smids[1] : ""));
    if (w.ctas) bits.push("CTAs " + w.ctas[0] + (w.ctas[1] !== w.ctas[0] ? "–" + w.ctas[1] : ""));
    return bits.join(" · ") || "custom warps";
  }
  const plural = (n, word) => n + " " + word + (n === 1 ? "" : "s");
  function ktimeLoopCounts(plan) {
    const l = plan && plan.loops;
    if (!l || typeof l !== "object") return null;
    const whole = (n) => Number.isInteger(n) && n >= 0;
    if (![l.loops, l.points, l.in_loops, l.loops_with_points].every(whole)) return null;
    return { loops: l.loops, points: l.points, inLoops: l.in_loops, loopsWithPoints: l.loops_with_points,
             keep: typeof l.keep === "string" ? l.keep : null, outside: l.outside == null ? null : l.outside };
  }
  // ktime_marks.base_name: only the exact " · N/M" spelling, so "body · extra" is
  // a mark of its own (test_ktime_marks holds the two readings together).
  const markBase = (n) => { const m = /^(.+) · [0-9]+\/[0-9]+$/s.exec(String(n)); return m ? m[1] : String(n); };
  const KTIME_LEFT_WHY = "Unchecked marks are left out by name: a source mark's id is its place " +
    "among the kernel's marks and moves when the source does, its name does not. So a SASS mark " +
    "renamed in another tab since the ⚑ list was read is timed under its new name.";
  function ktimePlanMarks(plan) {
    const sel = plan && plan.capture && plan.capture.selection;
    const m = sel && Array.isArray(sel.marks) ? sel.marks.filter(x => x && typeof x === "object") : [];
    if (!m.length) return null;
    const not = m.filter(x => x.timed !== true);
    return { placed: m.length - not.length, not: not.length,
             rows: not.map(x => ({ name: String(x.name || "?"), why: String(x.why || "not placed") })) };
  }
  // The plan's `row` is 0-based; the SASS pane's "#6" is row 5.
  function ktimeOmissionAt(p) {
    if (p && p.pc) return String(p.pc);
    const r = p && p.row != null && p.row !== "" ? Number(p.row) : NaN;
    return Number.isInteger(r) && r >= 0 ? "#" + (r + 1) : "?";
  }
  // A plan that records fewer warps than the grid has says so before Run, in five words, with the plan's
  // own reason on hover: the size law's warning, else the request's warps filter. {text, why}, or null when every
  // warp is recorded. Not for Direct (its slots count a discard slot) or Hang (it records every warp), nor where
  // slots are not warps: counted mode's slots are a cap and a late ring per counter, which may stay half empty,
  // whether the request names it or the size law falls back to it.
  function ktimeWarpsChip(plan) {
    if (!plan || plan.schema !== "ktime_plan@1" || plan.status !== "planned") return null;
    const mode = plan.request && plan.request.capture_mode;
    if (mode === "direct" || mode === "hang") return null;
    const asked = (plan.request && plan.request.warps) || {};
    const warned = (Array.isArray(plan.warnings) ? plan.warnings : []).map(String);
    if (["max_warps", "smids", "early", "late"].some(k => asked[k] != null)
        || warned.some(w => w.includes("(counted mode)"))) return null;
    const id = plan.identity || {}, kept = (plan.work || {}).warp_slots;
    const dims = (d) => (Array.isArray(d) ? d : []).concat([1, 1, 1]).slice(0, 3).map(Number);
    const ctas = dims(id.grid).reduce((a, b) => a * b, 1);
    const threads = dims(id.block).reduce((a, b) => a * b, 1);
    const total = ctas * Math.ceil(threads / 32);
    if (!Number.isSafeInteger(total) || !Number.isInteger(kept) || kept <= 0 || kept >= total) return null;
    const said = warned.find((w) => /read-back budget/.test(w) && /the build (captures CTAs|keeps)/.test(w));
    const n = (v) => v.toLocaleString("en-US");
    return { text: "Records " + n(kept) + " of " + n(total) + " warps",
             // a plan records warps {} for a request that names no filter
             why: said || (Object.keys(asked).length ? "the request's warps filter keeps these warps"
               : "the plan keeps these warps") };
  }
  // `left` counts by name, as the serve leaves them out (KTIME_LEFT_WHY).
  function ktimePlanLine(plan, left) {
    if (!plan || plan.schema !== "ktime_plan@1" || plan.status !== "planned") return "";
    const work = plan.work || {}, regs = plan.registers || {};
    if (!Number.isInteger(work.measurement_shards) || work.measurement_shards < 0) return "";
    const shards = plural(work.measurement_shards, "shard") +
      (work.duration_shards ? " + " + work.duration_shards + " duration control" : "");
    const ibl = work.initial_batch_launches || {}, launches = ibl.total;
    // Every build runs twice, base included: 20 = 2 x (base + 8 shards + 1 duration control).
    const builds = 1 + work.measurement_shards + (Number.isInteger(work.duration_shards) ? work.duration_shards : 0);
    const parts = [!(Number.isSafeInteger(launches) && launches > 0) ? "Plan: " + shards
      : launches === 2 * builds && ibl.warmup === builds
        ? "Plan: " + launches + " launches (base + " + shards + ", each twice: warm-up first)"
        : "Plan: " + shards + " · " + launches + (launches === 1 ? " launch" : " launches")];
    const capture = plan.capture || {};
    if (Number.isInteger(capture.planned_points) && Number.isInteger(capture.selected_points)) {
      const loops = ktimeLoopCounts(plan);
      // The loop count is of the selected points.
      const all = capture.planned_points === capture.selected_points;
      parts.push(capture.planned_points + (all ? "" : " of " + capture.selected_points) +
        " points planned" + (loops && loops.inLoops ? " (" + loops.inLoops +
          (all || loops.points !== capture.selected_points ? "" : " of the " + capture.selected_points) +
          " in " + plural(loops.loopsWithPoints, "loop") + ")" : ""));
    }
    const marks = ktimePlanMarks(plan);
    const out = Array.isArray(left) ? new Set(left.map(String)).size : 0;
    if (marks) parts.push("marks " + marks.placed + " placed" + (marks.not ? ", " + marks.not + " not" : "") +
      (out ? ", " + out + " left out by name" : ""));
    if (regs.base != null && regs.declared != null)
      parts.push("registers " + regs.base + "→" + regs.declared +
        (regs.modeled_allocation == null || regs.modeled_allocation === regs.declared ? ""
          : " (modeled allocation " + regs.modeled_allocation + ")"));
    if (regs.base_register_warp_limit != null && regs.register_warp_limit != null)
      parts.push("register-limited warps/SM " + regs.base_register_warp_limit + "→" + regs.register_warp_limit);
    // D7 THE SAME WAVES: the grid's waves on this GPU at the kernel's own count and as declared.
    const wv = regs.waves;
    if (wv && wv.base && wv.declared && Number.isInteger(wv.base.waves) && Number.isInteger(wv.declared.waves))
      parts.push(wv.ctas + " CTAs on " + wv.num_sms + " SMs: " + (wv.base.waves === wv.declared.waves
        ? plural(wv.base.waves, "wave") : wv.base.waves + "→" + wv.declared.waves + " waves") +
        " (" + wv.base.ctas_per_sm + "→" + wv.declared.ctas_per_sm + " CTAs/SM)");
    if (work.candidate_search?.complete === false) parts.push("candidate search incomplete");
    parts.push("hardware checks pending");
    return parts.join(" · ");
  }
  function ktimeOutsideLine(loops, plan, mode) {
    const fb = ktimeKeepFallback(loops, plan);
    if (fb) return fb.words || "runs as " + LOOP_NAMES[fb.effective] + (fb.reason ? ": " + fb.reason : "");
    if (mode === "direct" && loops !== "last") return LOOP_OUTSIDE.direct;   // its firing log
    const l = ktimeLoopCounts(plan);
    const o = l && l.keep === loops ? l.outside : null;
    if (typeof o === "string" && o.trim()) return o.trim();
    if (o && typeof o === "object") {
      const bits = [];
      const kib = (n) => n >= 1024 ? n / 1024 + " KiB" : n + " B";
      const n = (v) => Number.isInteger(v) && v > 0;
      if (n(o.smem_bytes_per_warp)) bits.push("+" + kib(o.smem_bytes_per_warp) + " shared memory per warp");
      if (n(o.exit_rows)) bits.push("exit block +" + o.exit_rows + " rows");
      if (Number.isInteger(o.ctas_captured) && Number.isInteger(o.ctas))
        bits.push(o.ctas_captured + " of " + o.ctas + " CTAs captured");
      // `extra_registers` counts uniform and per-thread registers; say which beside "registers 30→32".
      if (n(o.extra_registers)) {
        const ur = Number.isInteger(o.extra_uniform_registers) ? Math.min(o.extra_uniform_registers, o.extra_registers) : null;
        if (ur != null) {
          if (o.extra_registers - ur > 0) bits.push("+" + (o.extra_registers - ur) + " registers");
          if (ur > 0) bits.push("+" + ur + " uniform registers");
        } else bits.push("+" + o.extra_registers + (isRingLoop(loops) ? " registers (uniform + per-thread)" : " uniform registers"));
      }
      if (n(o.extra_launches)) bits.push("+" + o.extra_launches + (o.extra_launches === 1 ? " launch" : " launches"));
      if (bits.length) return bits.join(" · ");
    }
    return LOOP_OUTSIDE[loopModeOf(loops)];
  }
  // The keep mode the plan will actually run (a ring with no batch registers runs 'last'), or null. A ring
  // that no scoreboard can serve runs as another capture, and the serve says so in its own words.
  function ktimeKeepFallback(loops, plan) {
    const fell = plan && plan.capture_fallback;
    if (fell && fell.words && fell.asked && fell.asked.loops === loops)
      return { effective: "immediate", words: String(fell.words), note: String(fell.detail || "") };
    const sl = plan && plan.capture && plan.capture.selection && plan.capture.selection.loops;
    if (!sl || typeof sl !== "object" || sl.requested !== loops) return null;
    const eff = loopModeOf(sl.effective);
    if (!sl.effective || eff === loopModeOf(sl.requested)) return null;
    const note = typeof sl.note === "string" ? sl.note.trim() : "";
    // the engine's own line when it gives one (a note whose words the cut below would split)
    const reason = typeof sl.reason === "string" && sl.reason.trim() ? sl.reason.trim()
      : note.replace(/^[a-z]+: /, "").split(/ \(|; /)[0].trim();
    return { effective: eff, reason, note };
  }
  // What the serve says it picked for a capture that left the choice open (serve/ktime_ops.py _picked):
  // {picked, words, detail}, or null. "mbarrier": the kernel's mbarrier waits alone, in Detailed's ring; "direct":
  // every point as Direct, because Detailed would time few of them. A ring that ran as Direct named its loops, and
  // stays the person's choice for the next capture.
  function ktimePicked(reply) {
    const fell = reply && reply.ok !== false && reply.capture_fallback;
    if (!fell || !fell.words || !fell.asked || fell.asked.loops) return null;
    const picked = fell.picked || (fell.asked.capture_mode === "detailed" && !fell.asked.loops ? "direct" : null);
    return STAMPS_AS[picked] || picked === "direct"
      ? { picked, words: String(fell.words), detail: String(fell.detail || "") } : null;
  }
  // What the capture stamps: the Stamps choice, each with the mode and the loops it runs with. "" leaves all
  // three to the serve, which stamps a kernel's mbarrier waits alone where it has any; "every" leaves the mode to it.
  // POINT_KINDS is the twin of ktime/model.py's.
  const POINT_KINDS = ["entry", "exit", "sb_wait", "mbar_wait", "bar", "region"];
  const STAMPS = ["", "mbarrier", "passes", "every"];
  const STAMPS_AS = {
    "": { capture_mode: null, loops: "last", kinds: null },
    mbarrier: { capture_mode: "detailed", loops: "ring", kinds: ["mbar_wait"] },
    passes: { capture_mode: "direct", loops: "last", kinds: ["mbar_wait", "region"] },
    every: { capture_mode: null, loops: "last", kinds: POINT_KINDS },
  };
  const STAMPS_NAMES = { "": "automatic", mbarrier: "mbarrier waits", passes: "loop passes", every: "every point" };
  // What a Stamps choice that names its own kinds times, as the folded line and the mode hint say it, or "".
  const ktimeStampedText = (stamps) =>
    ({ mbarrier: "mbarrier waits", passes: "mbarrier waits and loop passes" })[stamps] || "";
  // The Stamps choice a sent request is exactly (STAMPS_AS), "auto" for one that leaves all three open, or null for one
  // shaped further (another mode pressed, Quick, a Waits type, points JSON): its measured cost belongs to no choice.
  // A section's capture is a part of the kernel, so its cost is no choice's either.
  function ktimeStampsOf(p) {
    const pts = (p && p.points) || {};
    if (!p || p.quick || p.max_shards || ["classes", "opcodes", "opcode_rule", "force", "skip", "sass_blocks", "anchors",
      "sections"].some(k => Object.prototype.hasOwnProperty.call(pts, k))) return null;
    const kinds = JSON.stringify(pts.kinds || null);
    const s = STAMPS.find(s => ktimeStampsModeFits(s, p.capture_mode)
      && (p.loops || "last") === STAMPS_AS[s].loops && kinds === JSON.stringify(STAMPS_AS[s].kinds));
    return s === undefined ? null : s || "auto";
  }
  // The Stamps choice a finished capture's cost is, or null: the choice the sent request was exactly, or the mbarrier
  // waits the serve picked for a request that left the choice open. A request shaped further is no choice's
  // cost whatever the serve picked, a section above all, which the serve stamps as the mbarrier waits too (a section's
  // cost was once stored as the whole kernel's); nor is a bag the press
  // brought (`brought`: a resumed capture's is empty), whatever the serve picked: its pick note names no request
  // (modepick.py's `asked` is {}), so a resumed section capture would pass for an open one.
  function ktimeCostChoice(params, picked, brought) {
    if (brought) return null;
    const shaped = ktimeStampsOf(params);
    return picked === "mbarrier" ? (shaped === "auto" ? "mbarrier" : null) : shaped;
  }
  // Whether a capture mode is the Stamps choice's own: "every point" leaves the mode to the serve, and a kernel keeps
  // the Direct it picked (launchrun.js), so its later captures are still that choice and still priced as it.
  const ktimeStampsModeFits = (stamps, mode) =>
    (mode || null) === STAMPS_AS[stamps].capture_mode || (stamps === "every" && mode === "direct");
  // The capture's own cost, its warps' time from entry to exit against the same kernel with only those two stamps in
  // the same dispatch (the timeline's ×R), as the page says it: "×1.003", or "" with none measured.
  function ktimeCostText(ratio) {
    const r = Number(ratio);
    return Number.isFinite(r) && r > 0 ? "×" + r.toFixed(r < 1.1 ? 3 : 2) : "";
  }
  const KEEP_SHORT = { last: "last", ring: "ring", early: "early ring", immediate: "all firings (legacy)" };
  // true (every mark), {except: [unchecked names]}, or undefined. Unchecked marks
  // ride as an exclusion, not as a list of the others, so a mark placed since (by
  // another client or an agent) rides by default.
  function ktimeMarksParam(toggle, info, force) {
    if (!info || !info.supported || !Array.isArray(info.list) || !info.list.length) return undefined;
    if (toggle === "off" && !force) return undefined;
    const skip = toggle && typeof toggle === "object" && Array.isArray(toggle.skip) ? toggle.skip.map(String) : [];
    if (!skip.length) return true;
    const names = [...new Set(info.list.map(m => String(m && m.name)))];
    if (!names.some(n => !skip.includes(n))) return undefined;         // every mark unchecked
    const except = names.filter(n => skip.includes(n));
    return except.length ? { except } : true;
  }
  // What a press does with the marks: {param}, {refuse} or {warn}. `read` =
  // {known, supported, list, error, pending}, or null when there is nothing to
  // read. An unanswered list is never guessed: the serve refuses `true` for a
  // function with no mark (serve/ktime_marks.py expand_request), so a plain press
  // goes without marks and says so, and a press that needs the list stops. While
  // this listing's read is out or failed, an earlier answer stands in.
  function ktimeMarksDecision(toggle, read, force, lifetime, what) {
    if (lifetime || !read) return {};
    if (read.known) {
      const param = ktimeMarksParam(toggle, read.supported ? { supported: true, list: read.list } : null, force);
      if (param !== undefined || !read.supported || !(read.pending || read.error)) return { param };
    }
    if (toggle === "off" && !force) return {};
    const why = read.error || "no answer yet";
    const skip = toggle && typeof toggle === "object" && Array.isArray(toggle.skip) && toggle.skip.length > 0;
    if (force) return { refuse: "Markers only: this kernel's marks could not be read (" + why + ") — press again" };
    if (skip) return { refuse: "The marks you unchecked cannot be left out: the ⚑ list could not be read (" +
      why + ") — press again" };
    return { warn: "Marks not read (" + why + "), so none rides this " + (what || "capture") +
      " — press again to time them" };
  }
  // A list for another kernel, function or listing would give a capture marks it
  // does not have, so such a reply counts as a failed read. Only a patch the query
  // named is checked; any other is the serve's to resolve.
  function ktimeMarksMismatch(q, r) {
    if (!r || r.schema !== "ktime_marks@1")
      return "the serve's reply is not a ktime_marks@1 list" +
        (r && r.schema ? " (" + String(r.schema) + ")" : "");
    const name = String(q.name || "").trim().replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^[_.]+|[_.]+$/g, "") || "live";
    if (r.name !== name) return "the serve answered for kernel " + JSON.stringify(r.name) + ", not " + JSON.stringify(name);
    if (r.function !== q.function)
      return "the serve answered for function " + JSON.stringify(r.function) + ", not " + JSON.stringify(q.function);
    if (q.patch_id != null) {
      const listed = r.listing && typeof r.listing === "object" ? r.listing.patch_id : r.patch_id;
      const got = r.patch_id !== q.patch_id ? r.patch_id : listed;
      if (got !== q.patch_id) return "the serve answered for patch " + JSON.stringify(got) + ", not p" + q.patch_id;
    }
    return "";
  }
  function ktimeSummaryText(raw, loops, marks, users) {
    return ktimeSummaryParts(raw, loops, marks, users).map(b => b.v).join(" · ");
  }
  // `k` is drawn as a muted key before the words, so copied text (and the tests) read the words alone.
  function ktimeSummaryParts(raw, loops, marks, users) {
    raw = raw || {};
    // the warps and the watchdog are named when set: a folded form shows only this line
    const warpWords = (w) => { const hidden = ktimeWarpHidden(w); return hidden ? "warp JSON: " + hidden : ktimeWarpText(w); };
    const warps = raw.warps && warpWords(raw.warps);
    // a schedule other than the default may change the timed kernel, so the folded line names it; a hang
    // capture builds as proven whatever it says, so its line never does
    const schedule = scheduleOf(raw.schedule) === SCHEDULE_DEFAULT ? []
      : [{ k: "schedule", v: "schedule " + scheduleOf(raw.schedule) }];
    if (raw.capture_mode === "lifetime") return [{ k: "capture", v: "warp lifetimes" },
      { k: "", v: "one 16-byte store per sampled warp" }].concat(warps ? [{ k: "", v: warps }] : [], schedule);
    if (raw.capture_mode === "hang") return [{ k: "capture", v: "hang capture" },
      { k: "", v: "every stamp stored at once" },
      { k: "", v: raw.timeout ? "one launch, " + raw.timeout + " s watchdog" : "one launch, short watchdog" }];
    // a Stamps choice names the kinds where no type does (paramsFor)
    const stamped = ktimeStampedText(raw.stamps);
    let what = ktimeClassText(raw.points, users) || (stamped && stamped[0].toUpperCase() + stamped.slice(1))
      || "Every wait";
    if (marks && marks > 0) what += " + " + plural(marks, "mark");
    // a direct capture is one build that stores each stamp as taken: the folded line names it first
    const direct = raw.capture_mode === "direct";
    const bits = (direct ? [{ k: "capture", v: "direct" }] : []).concat([
      { k: "time", v: what },
      // its ring choices keep each warp's latest firings in the capture's log (paramsFor)
      { k: "loops", v: "keep " + (direct && loopModeOf(loops) !== "last" ? "latest firings" : KEEP_SHORT[loopModeOf(loops)]) },
      { k: "latency", v: LATENCY_SHORT[latencyShown(raw)] },
      { k: "registers", v: registerModeLabel(raw.register_mode, raw.capture_mode) + (raw.max_registers ? " · ≤" + raw.max_registers + " registers" : "") }]);
    const more = (v) => bits.push({ k: "", v });
    const secs = ktimeSectionsOf(raw.points).length;
    if (secs) more(plural(secs, "profiled section"));
    if (raw.quick) more("quick · prioritise " + ktimeQuickPriority(raw.points));
    else if (raw.max_shards && !direct) more("≤" + raw.max_shards + " shards");
    if (raw.warps) more(warpWords(raw.warps) || "filtered warps");
    if (raw.readback_bytes) more(Number(raw.readback_bytes) / 1048576 + " MiB buffer");
    const settle = ktimeSettleOf(raw);
    if (settle === "persistent" && !direct) more("settle 1 ms");
    else if (settle === "custom" && String(raw.settle_ns || "").trim()) more("settle " + raw.settle_ns + " ns");
    if (raw.total_timeout) more("≤" + raw.total_timeout + " s total");
    return bits.concat(schedule);
  }
  const WAITS_WORDS = { global: "global-load waits", "memory+barriers": "load, sync and branch waits",
    barriers: "barrier waits" };
  const andList = (xs) => xs.length < 2 ? xs.join("") : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1];
  // What the capture's clocks read, for the Output pane's busy line.
  function ktimeClocksText(req, marks, users) {
    req = req || {};
    if (req.capture_mode === "lifetime") return "one clock read at each warp's entry and exit";
    const p = req.points && typeof req.points === "object" ? req.points : {};
    const sig = KT.signature(p);
    const around = [], at = [];
    if (sig && sig.waits === "none") at.push("entry", "exits");
    else if (sig && sig.waits === "every") around.push("every wait");
    else {
      const all = users || userTypes(), id = sig ? ktimeClassPreset(p, all) : "custom";
      const t = id !== "custom" ? KT.byId(id, all) : null;
      around.push(WAITS_WORDS[id] || (t && !t.builtin ? "the “" + t.name + "” waits" : "the chosen waits"));
    }
    if (sig && sig.blocks) around.push("each SASS block");
    if (marks > 0) at.push(plural(marks, "mark"));
    return "clock reads " + [around.length ? "around " + andList(around) : "",
      at.length ? "at " + andList(at) : ""].filter(Boolean).join(" and ");
  }
  // Only the block trace reads it, and never for a project (/api/project_trace takes no block scope).
  function itersBoxShown(nblocks, sub) {
    return nblocks > 0 && kindOf(sub) !== "project";
  }
  // A timed request's `phased_timing` field: "plan" while the KernelBox server
  // can phase a run (UICaps "phased_timing.schema"): Perf sends "off" and Power "plan", whose phases are the plan's
  // (bench.phased) or else the server's. Without the capability there is no field, so an older serve sees today's
  // request. st.phasedTiming, when given, is the answer (undefined: no field).
  function phasedTimingOf(st) {
    if (st && Object.prototype.hasOwnProperty.call(st, "phasedTiming")) return st.phasedTiming;
    const UC = typeof UICaps === "object" && UICaps ? UICaps : null;
    return UC && typeof UC.has === "function" && UC.has("phased_timing.schema") ? "plan" : undefined;
  }
  // plan_eval.UNPHASED_KEYS and l2_start: the bench keys only an unphased run honours, Perf's settings, which a Power
  // run leaves out (tests/test_plan_bench_settings.py holds the list to plan_eval's); launch_times rides the wire as
  // samples
  const UNPHASED_KEYS = ["benchtime", "launches", "launch_window_us", "wall_time",
                         "l2_mode", "l2_flush", "l2_dirty", "l2_read_only", "launch_times", "samples"];
  // plan_eval.LAST_LAUNCH_KEYS: Perf's reads of its last timed launch, which a phased run cannot make (KernelBox refuses
  // them beside phased), so a Power run leaves them out as it leaves out the keys above
  const LAST_LAUNCH_KEYS = ["verify_last_launch", "readback_last_launch"];
  // plan_eval.phased_last_launch: every key KernelBox refuses beside phased (the last-launch keys, span and pre), which a
  // Power run leaves out
  const PHASED_REFUSED_KEYS = LAST_LAUNCH_KEYS.concat(["span", "pre"]);
  // A phased run carries its L2 over from the launch before (design §5.3): no preparation of the UI's goes with it.
  const phasedOn = (pt) => pt !== undefined && pt !== "off";
  // The compare switch remembers the last COMPARE_KEEP choices. Defaults never enter that history.
  const COMPARE_KEY_V1 = "ks:compare@1";
  const COMPARE_KEY = "ks:compare@2";
  const EXPECTED_KEY = "ks:expected@1";
  const COMPARE_KEEP = 500;
  const COMPARE_TARGETS = ["none", "ref", "stated", "original", "stateB"];
  let tutorialDefault = () => false, startingDefault = () => false;
  function setCompareDefault(tutorial, starting) {
    tutorialDefault = typeof tutorial === "function" ? tutorial : () => false;
    startingDefault = typeof starting === "function" ? starting : () => false;
  }
  function readLruMap(key) {
    try {
      const m = JSON.parse(lsGetRaw(key) || "{}");
      return m && typeof m === "object" && !Array.isArray(m) ? m : {};
    } catch (e) { return {}; }
  }
  function writeLruMap(key, m, kernel, val) {
    if (!kernel) return;
    delete m[kernel];
    m[kernel] = val;
    const names = Object.keys(m);
    names.slice(0, Math.max(0, names.length - COMPARE_KEEP)).forEach((k) => { delete m[k]; });
    lsSetRaw(key, JSON.stringify(m));
  }
  function compareKernels() {
    const raw2 = lsGetRaw(COMPARE_KEY);
    if (raw2 != null) return readLruMap(COMPARE_KEY);
    const raw1 = lsGetRaw(COMPARE_KEY_V1);
    if (raw1 == null) return {};
    const m1 = readLruMap(COMPARE_KEY_V1);
    const out = {};
    for (const [k, v] of Object.entries(m1)) {
      if (v === 1) out[k] = "ref";
      else if (v === 0) out[k] = "none";
      else if (COMPARE_TARGETS.indexOf(v) >= 0) out[k] = v;
    }
    lsSetRaw(COMPARE_KEY, JSON.stringify(out));
    return out;
  }
  function sourceHasRef(kernel) {
    // Coverage stays the same after a failed twin build, so the chooser still shows the failure.
    const c = typeof RefCompare === "object" && RefCompare.coverageOf?.(kernel);
    return c?.state === "else" || c?.state === "ref_blocks";
  }
  function isTutorialDefault(kernel) {
    if (!kernel || !tutorialDefault(kernel)) return false;
    const m = compareKernels();
    return !Object.prototype.hasOwnProperty.call(m, kernel) && sourceHasRef(kernel);
  }
  function compareTarget(kernel) {
    if (!kernel) return "none";
    const m = compareKernels();
    const v = m[kernel];
    if (COMPARE_TARGETS.indexOf(v) >= 0) return v;
    if (v === 1) return "ref";
    if (v === 0) return "none";
    if (tutorialDefault(kernel) || startingDefault(kernel)) {
      if (sourceHasRef(kernel)) return "stated";
      if (startingDefault(kernel) && typeof RefCompare === "object" && RefCompare && RefCompare.pinOf?.(kernel)) return "ref";
    }
    return "none";
  }
  // Whether a starting kernel that compares by default reads as "none" (compareTarget) only because the page has not
  // read its pin yet: RefCompare.pinOf is undefined until then. A press waits for the pin instead of running alone.
  function defaultUnread(kernel) {
    return !!kernel && startingDefault(kernel) && !Object.prototype.hasOwnProperty.call(compareKernels(), kernel) &&
      typeof RefCompare === "object" && !!RefCompare && !!RefCompare.pinOf && RefCompare.pinOf(kernel) === undefined;
  }
  function setCompareTarget(kernel, target) {
    if (!kernel) return;
    const val = COMPARE_TARGETS.indexOf(target) >= 0 ? target : "none";
    writeLruMap(COMPARE_KEY, compareKernels(), kernel, val);
  }
  function compareOn(kernel) {
    return compareTarget(kernel) !== "none";
  }
  function setCompareOn(kernel, on) {
    setCompareTarget(kernel, on ? "ref" : "none");
  }
  function expectedOn(kernel) {
    if (!kernel) return true;
    const v = readLruMap(EXPECTED_KEY)[kernel];
    return v !== 0 && v !== false;
  }
  function setExpectedOn(kernel, on) {
    writeLruMap(EXPECTED_KEY, readLruMap(EXPECTED_KEY), kernel, on ? 1 : 0);
  }
  // What a Run or Perf compares against: "none", "ref", "stated", "original", or "stateB".
  const COMPARE_CHOICES = COMPARE_TARGETS;
  // The plan's bench.pre, which a timed compare against a saved build cannot carry: the other side would run its own
  // function of that name, with parameters nothing checks (serve/run/plan_layers.py pre_reference_refusal, a 400
  // pre_params). The original is the same build, so a compare with it can.
  const PRE_WHY = "Perf cannot run the plan's bench.pre beside a saved build, whose function of that name nothing checks";
  function comparePreWhy(mode, st) {
    st = st || {};
    const res = st.plan && st.plan.resolved;
    const pre = res && res.bench && typeof res.bench === "object" ? res.bench.pre : undefined;
    return mode !== "none" && mode !== "original" && st.timed === true && st.powerCapture !== true &&
      pre != null && pre !== false && pre !== "" ? PRE_WHY : "";
  }
  // Why this kernel cannot compare a Run or Perf one way, in words, or "" when it can. `st.timed` is a Perf.
  function compareWhyNot(mode, st) {
    st = st || {};
    if (mode === "none") return "";
    const pre = comparePreWhy(mode, st);
    if (pre) return pre;
    if (mode === "original")
      return st.markerBase ? "the original is the marker twin, which never runs" : st.stack ? "" : "no SASS patch is active";
    // "ref" needs a pin that can run (`st.ref`; a pin that is gone or cannot run is none, and says so in st.refWhy).
    // Nothing pins the source's reference by itself: "stated" names it.
    if (mode === "ref")
      return st.ref ? "" : st.refWhy || (st.refStated ? "no reference is pinned (\"source ref\" compares against the " +
                                                         "reference this source states)" : "no reference is pinned");
    if (mode === "stated")
      return (st.stated || (st.refStated && !st.twinFail)) ? ""
        : st.twinFail || "this source has no complete __ref__ or else blocks";
    if (mode === "stateB")
      return st.stateB ? "" : "no state B is picked on the state bar";
    return "";
  }
  // The words a Run or Perf refused for its compare says (#lxCmpWarn, launchpaint.js), wherever it was pressed: the
  // button, an armed run after a build or an Apply, a chain's step.
  const COMPARE_WORDS = { ref: "reference", stated: "source ref", original: "original", stateB: "state B" };
  const compareRefusalWords = (mode, why) => "Cannot compare (" + (COMPARE_WORDS[mode] || mode) + "): " + why + ".";
  // Exact saved compare choice with no silent fallback.
  function compareChoice(st) {
    st = st || {};
    return COMPARE_TARGETS.indexOf(st.cmp) >= 0 ? st.cmp : "none";
  }
  // What Run and Perf compare outputs against, or null. Power runs solo phased capture.
  function compareOf(st) {
    st = st || {};
    if (st.powerCapture === true) return null;
    const c = compareChoice(st);
    if (c === "none" || compareWhyNot(c, st)) return null;
    return c === "stateB" ? st.stateB : c;
  }
  // Run passes timed=false and Time true; an explicit false overrides a plan's saved benchmark.
  // A one-set pick's value, which keeps the NaN and Inf count so the set reruns as it ran.
  const REF_SET_RE = /^(?:(seed):(\d+)|(nonfinite):(\d+):(\d+))$/;
  // The compare's input checks (docs/INPUT_CHECKS.md) from the Run settings, as whole numbers;
  // undefined when both are 0. Every compare carries them, the vs-ref strip's included. `st.refSet` is the set the
  // dropdown beside the compare choice picked: one seed or the NaN and Inf set runs in place of the launch's own
  // inputs, and "inputs" runs those alone. `st.seedStart` is the start of the numbers the dropdown already lists.
  function inputChecksOf(st) {
    st = st || {};
    const settings = typeof KSettings === "object" ? KSettings : null;
    const whole = (v, d) => Math.max(0, Math.round(Number(v ?? d) || 0));
    const seeds = whole(st.checkSeeds ?? (settings ? settings.get("launch.checkSeeds") : undefined), 3);
    const nonfinite = whole(st.nonfinite ?? (settings ? settings.get("launch.nonfinite") : undefined), 3);
    if (st.refSet === "inputs") return undefined;
    const one = REF_SET_RE.exec(String(st.refSet));
    if (one) return { only: one[1] ? { seed: Number(one[2]) } : { seed: Number(one[4]), nonfinite: Number(one[5]) } };
    if (!(seeds > 0 || nonfinite > 0)) return undefined;
    return { seeds, nonfinite, ...(st.seedStart != null ? { seed: st.seedStart } : {}) };
  }
  // The dropdown's state, per kernel, for this page's life: a pick narrows what a compare proves, so it lasts while the
  // person is on it and a reload is back to several seeds. `sets` are the last several-seeds run's own numbers, and
  // `start` the numbers listed before any run, which that run then uses.
  const REF_STATE = new Map();
  const refEntry = (kernel) => {
    if (!REF_STATE.has(kernel)) REF_STATE.set(kernel, { pick: null, sets: null, start: null });
    return REF_STATE.get(kernel);
  };
  const refSetValue = (set) => set.seed == null ? "inputs"
    : set.nonfinite ? `nonfinite:${set.seed}:${set.nonfinite}` : `seed:${set.seed}`;
  const refSetWords = (set) => set.seed == null ? "your inputs"
    : set.nonfinite ? `NaN and Inf (seed ${set.seed})` : `seed ${set.seed}`;
  const refStateOf = (kernel) => {
    const e = refEntry(kernel);
    return { refSet: e.pick, seedStart: e.sets || e.start == null ? undefined : e.start };
  };
  const setRefSet = (kernel, value) => { refEntry(kernel).pick = value === "several" ? null : value; };
  // A several-seeds run's sets (verdict.input_checks.sets) become the numbers the dropdown lists.
  function noteRefSets(kernel, sets) {
    if (Array.isArray(sets) && sets.length > 1) refEntry(kernel).sets = sets;
  }
  const drawSeed = () => {
    const c = typeof crypto === "object" && crypto.getRandomValues ? crypto.getRandomValues(new Uint32Array(1))[0]
      : Math.floor(Math.random() * 2 ** 32);
    return c % 2 ** 31;
  };
  // The dropdown's options, the default first: { v, l }.
  function refSetChoices(kernel, opts) {
    const e = refEntry(kernel), o = opts || {};
    let sets = e.sets;
    if (!sets) {
      if (e.start == null) e.start = (o.draw || drawSeed)();
      sets = [];
      for (let i = 0; i < (o.seeds || 0); i++) sets.push({ seed: (e.start + i) % 2 ** 31 });
      if (o.nonfinite) sets.push({ seed: (e.start + (o.seeds || 0)) % 2 ** 31, nonfinite: o.nonfinite });
    }
    const out = [{ v: "several", l: "several seeds" }, { v: "inputs", l: "your inputs" }];
    for (const s of sets) if (s.seed != null) out.push({ v: refSetValue(s), l: refSetWords(s) });
    const one = REF_SET_RE.exec(String(e.pick));
    if (one && !out.some((c) => c.v === e.pick)) {
      // the pick's own count stands: a listed row of the same words is that set at today's setting
      const l = refSetWords(one[1] ? { seed: Number(one[2]) } : { seed: Number(one[4]), nonfinite: Number(one[5]) });
      return out.filter((c) => c.l !== l).concat([{ v: e.pick, l }]);
    }
    return out;
  }
  // The button a failed set's line carries: it picks that set in the dropdown and runs it (launchpaint.js).
  const refSetLinkHtml = (set, kernel, esc) => set && set.seed != null
    ? `<button type="button" class="se-btn ov-onlyset" data-refset="${refSetValue(set)}" data-refkernel="${esc(kernel || "")}">` +
      `run only this ${set.nonfinite ? "set" : "seed"}</button>` : "";

  function paramsFor(verb, st) {
    st = st || {};
    const p = { plan: true };
    const res = (st.plan && st.plan.resolved) || null;
    if (res && res.gpu_type) p.gpuHeld = true;
    if (verb === "run") {
      if (st.timed !== false) {
        p.bench = (res && res.bench && typeof res.bench === "object")
          ? Object.assign({}, res.bench) : Object.assign({}, BENCH_BODY);
        // the resolved bench carries KernelBox's spelling of every launch's time; the request says it as the plan does
        if (p.bench.samples === true) { delete p.bench.samples; p.bench.launch_times = true; }
        const wantedPhases = phasedTimingOf(st);
        if (st.powerCapture === true && wantedPhases === undefined) throw new Error("Power capture needs a server with phased timing support.");
        const pt = st.powerCapture === false ? (wantedPhases === undefined ? undefined : "off")
          : st.powerCapture === true ? (wantedPhases === "off" ? "plan" : wantedPhases) : wantedPhases;
        // beside bench, never in it: the serve resolves it against the bench it wires
        if (pt !== undefined) p.phased_timing = pt;
        // the Power & clocks card is open: an unphased timed run asks for its raw readings, so it has a series to
        // draw (a phased one already does), but only from a server that advertises them (/api/status's
        // power_samples block), as kbox refuses --power-raw without the capability; a power the plan set stays
        const KS = typeof KSettings === "object" && KSettings ? KSettings : null;
        const UC = typeof UICaps === "object" && UICaps ? UICaps : null;
        const raw = Object.prototype.hasOwnProperty.call(st, "powerRaw") ? st.powerRaw
          : !!(KS && KS.get("timing.powerCard"));
        const offered = !!(UC && typeof UC.has === "function" && UC.has("power_samples.raw"));
        if (st.powerCapture === false) {
          delete p.bench.phased;
          if (res && (res.bench_implied || []).includes("power") && p.bench.power === "raw") delete p.bench.power;
          // Perf asks for summary power, unless the plan turns sampling off or asks for every reading
          if (p.bench.power !== false && p.bench.power !== "raw") p.bench.power = true;
        } else if (st.powerCapture === true) {
          // Power is an explicit warm-cache capture with the plan's phases, including when the plan disables
          // sampling; Perf's settings beside them do not apply
          for (const key of UNPHASED_KEYS.concat(["l2_start"], PHASED_REFUSED_KEYS)) delete p.bench[key];
          if (res && res.bench_phased != null) p.bench.phased = res.bench_phased;
          if (p.bench.phased === false) delete p.bench.phased;
          p.bench.power = "raw";
        } else if (raw && offered && !phasedOn(pt) && p.bench.power === undefined) p.bench.power = "raw";
      } else p.bench = false;
      // a Power capture runs alone whatever else asks (compareOf)
      p.compare = st.powerCapture === true ? null : st.compareOverride !== undefined ? st.compareOverride : compareOf(st);
      if (st.expected === false) p.expected = false;
      // A timed compare runs the same input sets as any compare, and only its own pair is timed. One chosen set
      // also rides a Time press that times alone: the dropdown shows it beside any compare choice
      const checks = inputChecksOf(st);
      if (checks && (checks.only ? (st.compareOverride !== undefined ? !!st.compareOverride : compareChoice(st) !== "none") : p.compare))
        p.input_checks = checks;
      // the save line's defaults (settings.js launch.readback.*) when no setting reached this state
      p.readback_elements = { inputs: st.rbInputs || "10", outputs: st.rbOutputs || "65536" };
      p.readback_storage = st.readbackStorage || "selected";
    }
    if (verb === "trace") {
      const w = parseWarp(st.warp), set = parseWarpSet(st.warp);
      if (w !== undefined) p.warp = w;
      else if (set) p.warps = set;
      // "block" records each __sass__ block's inputs, outputs and __trace__ calls and
      // diffs them against the `else` twin. On such a build "parts" traces only a kernel
      // that reaches no block (the server refuses the rest by name): a build with blocks defaults to "block".
      if (String(st.traceScope || "").indexOf("block") === 0) {
        p.scope = "block";
        // "block:2" = that block alone; fewer probes schedule better.
        const one = String(st.traceScope).split(":")[1];
        if (one !== undefined && one !== "") p.blocks = [+one];
        // 1 (the server default) stays off the wire, so an untouched box sends the same body.
        const it = Math.floor(+st.iters);
        if (it > 1) p.iters = Math.min(it, 64);
        // every CUDA operation is recorded beside the blocks unless the CUDA ops box is off (the serve's default)
        if (st.ops === false) p.ops = false;
        else {
          const lines = parseLineRange(st.lines);
          if (lines) p.lines = lines;
        }
        if (st.traceRef === false) p.reference = false;
      }
    }
    if (verb === "profile") {
      // "auto" names no frame, so the worker locks base where it can and falls back to unchanged,
      // named in the result, where the host refuses; a named frame never falls back. Either one measures
      // the clock it ran at, as the old "base" default did; no setting at all sends nothing.
      if (["base", "boost", "none"].includes(st.ncuClock)) p.clock = st.ncuClock;
      if (p.clock || st.ncuClock === "auto") p.measclk = true;
      // the worker flushes before each pass unless told not to, so only "none" goes on the wire
      if (st.ncuCache === "none") p.cache = "none";
      if (st.profmode && st.profmode !== PROF_MODES[0] &&
          PROF_MODES.indexOf(st.profmode) >= 0) p.profmode = st.profmode;
      if (st.report) p.report = true;
    }
    // Lanes are a download choice, not a capture one.
    if (verb === "sass_trace") {
      const warps = sassTraceWarps(st);
      if (warps) p.warps = warps;          // untouched settings: the serve's default
      if (st.stCaptureMode === "crash") p.capture_mode = "crash";
      if (st.stFence === "gpu" || st.stFence === "sys") p.fence = st.stFence;
      const ring = parseInt(st.stRing, 10);
      if (ring > 0) p.ring_bytes = ring;
      const lanes = parseLaneList(st.stLanes);
      if (lanes) p.lanes = lanes;          // the first page's lanes only
      // the rows recorded (volume lever): one range as range, several as ranges, which the serve merges
      const ranges = parseRowRanges(st.stRange);
      if (ranges) { if (ranges.length === 1) p.range = ranges[0]; else p.ranges = ranges; }
      if (st.stProfile === "vector" || st.stProfile === "ustgr" || st.stProfile === "dead") p.profile = st.stProfile;
      // the serve's defaults (memory reads; keep the first, the newest after a crash) send nothing
      if (st.stReads === "all" || st.stReads === "none") p.reads = st.stReads;
      if (st.stKeep === "first" || st.stKeep === "newest") p.keep = st.stKeep;
      if (st.stBlocks === true) p.sass_blocks = true;
      // Memory addresses (docs/SASS_TRACE.md §3e, §3f): a map runs every warp and records no row, so it goes
      // alone; the address log keeps the trace's own selectors and records only addresses, so it takes no reads
      if (st.stMemory === "map") {
        for (const k of ["warps", "capture_mode", "ring_bytes", "range", "ranges", "profile", "reads", "keep",
                         "sass_blocks"]) delete p[k];
        p.address_map = true;
      } else if (st.stMemory === "log") {
        delete p.reads;
        p.address_log = true;
      }
    }
    // Always sent, `last` included, so the request says what its numbers mean.
    if (verb === "ktime") {
      p.loops = loopModeOf(st.loops);
      Object.assign(p, ktimeOptions(st.ktime));
      // An explicit points.marks in the JSON wins over the ⚑ toggle.
      if (st.marks !== undefined && st.marks !== null) {
        const pts = p.points || {};
        if (!Object.prototype.hasOwnProperty.call(pts, "marks"))
          p.points = Object.assign({}, pts, { marks: st.marks });
      }
      if (p.capture_mode === "lifetime") {
        Object.assign(p, {loops:"last",quick:true,homes:"auto",timebase:"on",settle_ns:0,persistent:false,
          store_width:"128",store_cache:"normal",points:{kinds:["entry","exit"]}});
        delete p.ring_storage;
        delete p.ring_scope;
      }
      // D15: one build, one launch under a short watchdog; every warp stores.
      if (p.capture_mode === "hang") delete p.warps;
      // D17: one build that stores every stamp as it is taken. A ring choice keeps loop firings in direct
      // capture's log, each warp's latest ones (loops "immediate"), and every wait is bracketed whatever
      // shape was saved. The log's other overflow rule (log_overflow "cap", the earliest firings) stays the
      // CLI's and the agents': the page sends no key the public page surface does not list
      // (serve/page_surface.py).
      if (p.capture_mode === "direct") {
        if (isRingLoop(p.loops)) p.loops = "immediate";
        p.wait_shape = "auto";
      }
      if (!isRingLoop(p.loops)) {
        delete p.ring_bytes;
        delete p.ring_storage;
        delete p.ring_scope;
      }
      // The Stamps choice names the kinds of point. The person's own points JSON and Waits types win, and Warp
      // lifetimes and Hang stamp what their modes stamp.
      const as = STAMPS_AS[(st.ktime || {}).stamps];
      const own = p.points && ["kinds", "classes", "opcodes"].some(k => Object.prototype.hasOwnProperty.call(p.points, k));
      if (as && as.kinds && !own && p.capture_mode !== "lifetime" && p.capture_mode !== "hang")
        p.points = Object.assign({}, p.points, { kinds: as.kinds });
    }
    // On a long function a Warp timeline or SASS trace that names no section of its own works on the SASS pane
    // selection (sasssection.js), so no request leaves the page for the whole function.
    const range = captureRange(st.section);
    if (range && !sectionScoped(verb, p)) {
      if (verb === "ktime") p.points = Object.assign({}, p.points, { sections: "#" + (range[0] + 1) + "..#" + range[1] });
      if (verb === "sass_trace") p.range = range.slice();
    }
    return p;
  }
  // Whether a request names a section of the function, as the serve's long-function checks count one: the Warp
  // timeline's points.sections, or no waits left (Markers only, SASS blocks, lifetime: kinds of entry and exit only,
  // which points.classes and points.opcodes can only narrow); the SASS trace's range, ranges or sass_blocks; the CUDA
  // trace's block scope with its lines, or without CUDA operations. Other verbs need none.
  function sectionScoped(verb, p) {
    const pts = p.points || {};
    if (verb === "ktime")
      return !!pts.sections || (Array.isArray(pts.kinds) && pts.kinds.every((k) => k === "entry" || k === "exit"));
    if (verb === "sass_trace") return !!(p.range || p.ranges || p.sass_blocks);
    if (verb === "trace") return p.scope === "block" && (p.ops === false || !!p.lines);
    return true;
  }
  // The selection a capture takes as its section: a range of two rows or more, because one row is what a plain click
  // pins (sasssection.js), and a capture would silently time that row alone. The SM Latency Model models one row's block.
  function captureRange(sec) {
    return sec && sec.range && sec.range[1] - sec.range[0] > 1 ? sec.range : null;
  }
  const SECTION_FEATURES = { ktime: "the Warp timeline", sass_trace: "the SASS trace", trace: "the CUDA trace" };
  // How to give each feature a section with this page's controls.
  const SECTION_WORDS = {
    ktime: /* not a wait: a menu item's name. */
      "fill sections (⚑ › Warp timeline section from here…), or pick Markers only in time",
    sass_trace: /* not a wait: a menu item's name. */
      "set Rows recorded (⚑ › SASS trace rows from here…), or turn on Only the __sass__ blocks' rows",
    trace: "trace the __sass__ blocks with CUDA trace lines set, or with CUDA trace records CUDA operations off",
  };
  // A long function's verb with no section, or a selection longer than the serve takes: "a section — " and the
  // serve's own sentence (long_function.needs_section), then how to give one. "" when the request is scoped. A
  // section the request names itself (points.sections, Rows recorded) is counted by the serve alone, which refuses
  // an over-long one before any build, so the page need not resolve ktime's section labels too.
  function sectionRefusal(verb, st) {
    const sec = st.section, feature = SECTION_FEATURES[verb];
    if (!sec || !feature) return "";
    let own;
    try { own = paramsFor(verb, Object.assign({}, st, { section: null })); }
    catch (e) { return ""; }                 // the press refuses in the parser's own words, and sends nothing
    if (sectionScoped(verb, own)) return "";
    // the CUDA trace reads only its own lines box, never the selection
    const range = verb !== "trace" ? captureRange(sec) : null, rows = range ? range[1] - range[0] : 0;
    if (rows && rows <= sec.most) return "";
    const S = (typeof window !== "undefined" && window.SassSection) || require("./sasssection.js");
    const pick = verb === "trace" ? "" : "select 2 to " + sec.most.toLocaleString("en-US") +
      " rows in the SASS pane, or ";
    // without __sass__ blocks the page has only the parts trace, of every CUDA operation, so no section of one
    const how = verb === "trace" && st.traceBlocks === 0
      ? "the page traces a long function's __sass__ blocks only, and this kernel has none" : SECTION_WORDS[verb];
    // "this selection", as the serve's Warp timeline and SASS trace name a too-long one
    return "a section — " + S.needsSection(rows ? "this selection" : "this function", rows || sec.rows, sec.most,
                                           feature) + ": " + pick + how;
  }
  // One wording for "no GPU" wherever a verb is grey for it; every refusal points at Overview's line.
  const NOGPU_WHY = "none is connected to this server. To run, connect one: " +
    "see \u201chow to connect a GPU\u201d on Overview";
  const NOGPU_REFUSAL = "a GPU \u2014 " + NOGPU_WHY;
  const NOGPU_SHORT = "no GPU connected \u2014 see Overview";
  // A cpu-only server runs nothing on a GPU, by design: no "connect one" advice there.
  const CPU_ONLY_LINE = "This server runs no GPU work.";
  const CPU_ONLY_REFUSAL = "a GPU \u2014 this server runs no GPU work";
  // `st.broken`: the file exists and does not evaluate.
  const LOOK_REFUSAL = "“Work from here” first, or press Back to working in the state bar — " +
    "an earlier state is on screen, read-only";
  // The GPU part of blockedFor: a verb that runs on a GPU, on a serve that has none. Multi-perf asks it per step.
  function gpuBlockedFor(verb, st) {
    st = st || {};
    if (verb !== "build" && st.gpu === false && !(verb === "ktime" && st.planOnly))
      return st.gpuWhy ? "a GPU — " + st.gpuWhy : NOGPU_REFUSAL;
    return "";
  }
  function blockedFor(verb, st) {
    st = st || {};
    if (!VERBS[verb]) return "an unknown verb (" + verb + ")";
    // An empty serve's blank scratch document builds nothing: say what is missing.
    // A project target is never held back here, or the first project could not build.
    if (st.noKernel && kindOf(st.subject) !== "project")
      return "a kernel — open or create a kernel first";
    if (!st.subject) return "a kernel in the viewer — nothing is selected";
    // Look mode: running an earlier state means making it the working copy first, never running the frozen build.
    if (st.look) return LOOK_REFUSAL;
    // A kernel's reference twin is rebuilt by each build of its kernel, and the serve refuses a build of it
    // (part_of_kernel). Every verb that only measures it runs.
    if (verb === "build" && st.refTwin)
      return "a build of " + st.refTwin + " — this is its reference, which each build of " + st.refTwin +
        " rebuilds";
    // A twin also runs on its kernel's saved plan. With none saved, the serve would fall back to its own default
    // geometry, not the default this pane shows, so every verb that runs it says so: a press, and each step of the
    // Overview's chains, which ask this too.
    if (verb !== "build" && st.refTwin && st.plan && st.plan.generated)
      return "a saved launch plan of " + st.refTwin + " — this reference runs on " + st.refTwin +
        "'s plan, and " + st.refTwin + " has none saved yet: open " + st.refTwin + " and save its plan (or run it once)";
    if (verb !== "build" && st.cpuOnly) return CPU_ONLY_REFUSAL;
    // An imported kernel (IMPORT_BINARY.md §8) runs by replaying a captured launch:
    // only once one is stored for its current build, and never on a stale plan. A verb that no import replays says
    // so first, since a stored launch would not enable it (asking for one sent a person to import it in vain).
    if (st.imported) {
      if (verb === "build")
        return "a source build — an imported kernel is built by its DSL, not here";
      const iv = Array.isArray(st.importVerbs) ? st.importVerbs : CAPS.import_verbs;
      if (iv.indexOf(verb) >= 0 && !st.importRuns)
        return st.importNeed || "a captured launch of this build";
      if (iv.indexOf(verb) < 0) {
        const names = iv.map(v => VERBS[v] ? VERBS[v].label : v);
        const list = names.length > 1
          ? names.slice(0, -1).join(", ") + " and " + names[names.length - 1] : names.join("");
        return "a " + (VERBS[verb] ? VERBS[verb].label : verb) + " that replays a captured launch — " +
          "an imported kernel's parameters are its captured parameter buffer, which only " +
          list + " replay today";
      }
      if (st.importStale && st.importStale.code)
        return "a fresh plan — " + st.importStale.why + "; " + st.importStale.fix;
    }
    if (!hasVerb(st.subject, verb))
      return "a subject with a " + verb + " (this one offers " +
        verbsFor(st.subject).join(", ") + ")";
    // Busy is not a refusal: the armed after-recompile run asks while its build still holds the pane.
    const noGpu = gpuBlockedFor(verb, st);
    if (noGpu) return noGpu;
    // A FAST boundary without Nsight Compute refuses profiling on the verb, not after the press.
    const B = typeof window !== "undefined" ? window.Boundary : null;
    if (verb === "profile" && B && B.profileUnavailable) {
      const np = B.profileUnavailable();
      if (np) return "Nsight Compute — " + np;
    }
    // A source that does not compile stops the run: the plan cannot evaluate without a build.
    if (verb !== "build" && st.compileErr && st.compileErr.text &&
        !(verb === "ktime" && st.planOnly))
      return (st.compileErr.kind === "inline-sass" ? "the inline SASS error to be fixed — "
        : "a successful build — ") + st.compileErr.text;
    if (st.saving) return "the plan to finish saving";
    // A header edit is never saved behind your back: the file may be shared.
    if (st.hdrDirty)
      return "the header to be saved — press [save header] or [back to plan]";
    if (st.broken)
      return "a plan that evaluates — fix the error under the plan editor";
    // a build compiles only: it never evaluates the plan
    if (st.planRefused && verb !== "build") return "a plan this serve can evaluate — " + st.planRefused;
    if (st.planArchRefused && verb !== "build" && !(verb === "ktime" && st.planOnly))
      return st.planArchRefused;
    // SASS trace on an edited source asks for a build, as before: building first would drop an applied SASS edit, and a
    // recapture with its own parameters cannot ride a build's fire. Inline SASS not applied still builds first.
    if (verb === "sass_trace" && st.srcAhead && !st.planOnly)
      return "a build first — the source changed since the last one " +
        "(Ctrl/⌘⏎ in the Source pane, or [Build])";
    // The serve refused this patch's plan as not runnable (the marker twin), and no build comes first to cure it; the
    // plan check still asks again.
    if (verb === "ktime" && st.twin && !st.buildFirst && !st.planOnly) return "a runnable patch — " + st.twin;
    return sectionRefusal(verb, st);
  }
  function headerOf(plan) {
    const h = plan && plan.header;
    if (!h || typeof h.name !== "string" || !h.name) return null;
    return { name: h.name,
             kind: ["local", "shared", "missing"].indexOf(h.path_kind) >= 0
               ? h.path_kind : "missing",
             used_by: typeof h.used_by === "number" ? h.used_by : 0,
             path: typeof h.path === "string" ? h.path : "" };
  }
  // Numbers ride the hover title; the actionable word stays on the face.
  function headerChip(h) {
    if (!h) return "";
    if (h.kind === "local") return "header " + h.name + " (own copy)";
    if (h.kind === "missing") return "header " + h.name + " (missing)";
    return "header " + h.name + " (shared)";
  }
  function headerTitle(h) {
    if (!h) return "";
    const n = h.used_by || 0;
    const who = n + " plan" + (n === 1 ? "" : "s") + " use this header";
    if (h.kind === "local")
      return "this plan's own copy of " + h.name + ".py — the shared file " +
        "no longer changes it (" + who + " by name). Click to edit it.";
    if (h.kind === "missing")
      return "this plan imports " + h.name + ", and no " + h.name +
        ".py exists yet — the plan cannot evaluate. Click to write it.";
    return "the SHARED " + h.name + ".py — " + who +
      ". Click to edit it, or clone it into this plan.";
  }
  function headerWarn(h) {
    if (!h || h.kind !== "shared") return "";
    const n = h.used_by || 0;
    return "Save the SHARED " + h.name + ".py?\n\n" + n + " launch plan" +
      (n === 1 ? "" : "s") + " name this header, and every one without its " +
      "own copy changes with it.\n\nPress Cancel, then [clone to this plan], " +
      "to give this plan its own copy instead.";
  }
  // The server's `on_run` for a missing or stale evaluation: evaluate first, or
  // refuse ("Stale evaluations" in docs/LAUNCH_PLAN.md). "" when used as is.
  function onRunLine(plan) {
    const o = plan && plan.on_run;
    if (!o || o.action === "use") return "";
    if (o.action === "evaluate") return "the next run evaluates it first";
    if (o.action === "refuse") {
      // trust ask: this exact text needs a grant, which a page user cannot give — an agent or the API grants it
      // (plan_trust, human-only), and the serve's own words ride the hover on the status line
      if (o.grant_required)
        return "runs refuse: this exact python plan is not granted yet — an agent or the API can grant it " +
          "(plan_trust), or convert it to toml";
      if (o.cause === "trust")
        return "runs refuse: this serve may not run a python plan " +
          "(trust.local_python) — convert it to toml, or raise the trust setting";
      return "runs refuse: " + (o.error || o.why || "the plan cannot be evaluated");
    }
    return "";
  }
  // A saved plan the serve will not run (`on_run` refuse: its evaluation is missing, stale or unreadable, and the
  // serve may not evaluate it, as for a python plan under trust never or with no evaluator): the serve's reason,
  // else "". The verbs refuse it in these words; with `on_run` evaluate or use they run it.
  const _ARCH_ALIAS = { sm_100: "sm_100a", sm_100f: "sm_100a", sm_103: "sm_103a",
                        sm_90: "sm_90a", sm_107: "sm_107a", sm_120: "sm_120a" };
  function _canonArch(a) {
    if (typeof a !== "string") return "";
    const m = /^sm_?([0-9]+)([a-z]?)$/i.exec(a.trim());
    if (!m) return a.trim().toLowerCase();
    const s = "sm_" + parseInt(m[1], 10) + m[2].toLowerCase();
    return _ARCH_ALIAS[s] || s;
  }
  // A plan's `allowed_arches` hard-lock against the live GPU catalog and selected GPU: "" when allowed.
  function planArchRefusal(plan, gpus, pickedGpu) {
    const res = plan && plan.resolved;
    const raw = res && Array.isArray(res.allowed_arches) && res.allowed_arches.length ? res.allowed_arches : null;
    if (!raw) return "";
    const allowed = raw.map(_canonArch).filter(Boolean);
    if (!allowed.length) return "";
    if (!Array.isArray(gpus) || !gpus.length) return "";
    const matching = gpus.filter((g) => g && g.selectable !== false && g.sm_arch &&
      allowed.indexOf(_canonArch(g.sm_arch)) >= 0);
    if (!matching.length) {
      const gpu = (typeof res.gpu_type === "string" && res.gpu_type) || allowed.join(" / ");
      return "a " + gpu + " GPU — it runs only on " + allowed.join(" or ") + ", and this server has no such GPU. " +
        "You can still read its source, SASS and plan";
    }
    const target = (res && typeof res.gpu_type === "string" && res.gpu_type) ? res.gpu_type : pickedGpu;
    if (target) {
      const row = gpus.find((g) => g && g.gpu_type === target);
      if (row && row.sm_arch && allowed.indexOf(_canonArch(row.sm_arch)) < 0) {
        return "a " + allowed.join(" / ") + " GPU — " + target + " (" + row.sm_arch +
          ") is not allowed by this plan";
      }
    }
    return "";
  }
  function planRefusal(plan) {
    if (!plan || !plan.exists || plan.generated) return "";
    const o = plan.on_run;
    if (!o || o.action !== "refuse") return "";
    return onRunLine(plan).replace(/^runs refuse: /, "");
  }
  // The serve's refusal `r` of a GPU press, when a plain build cures it: why, in a few words, else "". The page cannot
  // see these before the press, so the press builds once and goes again (launchrun.js). Never a refusal that names a
  // route of its own (a hint: a phased build still landing, a reference pinned on the marker twin, a trace that needs
  // scope "block"), a compare whose original side is the twin, or a SASS edit stacked on the twin, which a rebuild
  // would drop (a patch_id). An edit that does not compile has its own code and is never cured by building again.
  const CURE_WORDS = {
    stale_build: "the build is out of date",
    build_unfinished: "the last build did not finish",
    no_cubin: "this kernel has no compiled cubin",
    marker_twin_not_runnable: "inline SASS is not applied to this build",
    inline_sass_function_unpatched: "inline SASS is not applied to this kernel",
  };
  function buildCures(r) {
    if (!r || typeof r !== "object" || r.ok !== false || !Object.prototype.hasOwnProperty.call(CURE_WORDS, r.code))
      return "";
    if (r.hint || r.compare) return "";
    if (r.code === "marker_twin_not_runnable" && r.patch_id) return "";
    if (r.code === "no_cubin" && r.detail && r.detail.batch_artifact) return "";
    return CURE_WORDS[r.code];
  }
  // A step of the multi-perf or everything chain: its verb's own refusal,
  // except a ktime twin of a build that builds first, because a chain builds before its steps.
  // `power` is time with power.
  function chainBlockedFor(verb, st) {
    st = Object.assign({}, st || {});
    if (st.buildFirst || st.srcAhead) { st.buildFirst = ""; st.srcAhead = false; st.twin = ""; }
    return blockedFor(verb === "time" || verb === "power" ? "run" : verb, st);
  }
  // `at_risk`: an evaluation without a fill-rules stamp whose fills may draw other
  // bytes today. Information only. Only rule "old" says the salt keeps the bytes;
  // an unchecked fill says so with an "if".
  function atRiskLine(plan) {
    const r = plan && plan.at_risk;
    if (!r) return "";
    const fills = r.fills || [];
    const salts = (rule) => fills.filter(f => (f.rule == null ? null : f.rule) === rule)
      .map(f => "salt = " + f.salt + " on " + f.name);
    const keeps = (xs) => xs.join(", ") + (xs.length === 1 ? " keeps its bytes" : " keep their bytes");
    const old = salts("old"), maybe = salts(null);
    const neither = fills.filter(f => f.rule === "neither").map(f => f.name);
    const parts = [];
    if (old.length) parts.push("drawn under the old fill rules: " + keeps(old));
    if (maybe.length) parts.push("may predate the fill rules: if so, " + keeps(maybe));
    if (neither.length)
      parts.push(neither.join(", ") + (neither.length === 1 ? " matches" : " match") +
                 " neither fill rule — re-evaluate");
    return parts.length ? parts.join("; ") : "evaluated under older fill rules";
  }
  // `checks`: what a Run compares the outputs against when the plan has no expected values (launchpaint.js
  // paintPlanLine: a ticked pinned reference or original); "no expected values" only when nothing does.
  // `brief` leaves `checks` and "no expected values" out, for a line beside the compare choice (the Overview's).
  function summaryLine(plan, checks, brief, opts) {
    if (!plan) return "no plan yet";
    const imp = plan.import;
    if (imp && imp.stale && imp.stale.code)
      return "stale — " + (imp.stale.code === "plan_stale" ? "the kernel was rebuilt since its launch was captured"
        : imp.stale.why) + "; " + (imp.stale.action === "regenerate" ? "reset the plan" : "capture a launch of this build");
    const replays = imp && imp.launch && (imp.plan_launch || plan.generated)
      ? "replays launch " + imp.launch.id + " · " : "";
    // A default plan names what it passes: its [args] table sits under a fold.
    if (plan.generated) {
      // The read evaluates nothing: the serve names the default's args (an older serve, none).
      const args = argsLine(plan.generated_args);
      return replays + "default plan (not saved yet)" + (args ? ": " + args : "") +
        " — edit or press a verb to save it";
    }
    return replays + summaryRest(plan, checks, brief, opts);
  }
  // "in f32[8388608], out f32[8388608], n = 4096"
  function argsLine(list) {
    const args = Array.isArray(list) ? list : [];
    return args.map((a) => {
      if (!a || !a.name) return "";
      if (a.kind === "buffer") return a.name + " " + (a.elem || "?") + "[" + (a.count != null ? a.count : "?") + "]";
      return a.value != null ? a.name + " = " + a.value : a.name;
    }).filter(Boolean).join(", ");
  }
  // The saved plan's last evaluation failed: {stage, error}, else null. The plan reply's own `eval` (a save
  // or a plan_eval carries it; a plain read does not) is the one source, so the head and the foot agree.
  // An evaluation that failed on the serve's state rather than the text: a grant the text awaits, no kernel
  // signature yet, or no evaluator. The same rule as the serve's plan_names.py _unjudged_eval (the stages a save
  // lands through), so a trust failure without a grant to ask for (trust never, a judge plan) stays a broken plan.
  function serveFailed(ev) {
    return !!ev && ev.ok === false &&
      (["subject", "spawn"].indexOf(ev.stage) >= 0 || !!ev.grant_required);
  }
  // What the verbs make of the plan's last failed evaluation follows the read's `on_run`, in this order:
  //  1. refuse: they grey in on_run's words (planRefusal), and the evaluation adds nothing.
  //  2. use: the serve holds a fresh evaluation of this text, so they are free whatever failed since. A failure of
  //     this page's own last action (a save, a re-evaluate) shows only as a note, and the next read drops it.
  //  3. evaluate (or no on_run): a failure of the text greys them, since a run would evaluate it again and fail;
  //     a failure of the serve's own state (serveFailed) shows as a note.
  function failedEval(plan) {
    const ev = plan && plan.exists && !plan.generated ? plan.eval : null;
    return ev && ev.ok === false ? ev : null;
  }
  const runAction = (plan) => (plan && plan.on_run && plan.on_run.action) || "evaluate";
  // The status line's note for a failed evaluation that blocks nothing, in the words of the page's own action
  // (`eval_by` "re-evaluate" after the button, else a save); "" when there is none, when on_run's refusal already
  // speaks, or when the failure is a broken plan's (brokenLine says it). A plain read never carries such a failure
  // (launchpane.js loadPlan), so the note lasts until the next read.
  function serveFailNote(plan) {
    const ev = failedEval(plan), act = runAction(plan);
    if (!ev || act === "refuse" || (act === "evaluate" && !serveFailed(ev))) return "";
    const why = String(ev.error || "?").split("\n")[0];
    const short = why.length > 120 ? why.slice(0, 119) + /* not a wait: a code example or abbreviated explanation. */ "…" : why;
    return (plan.eval_by === "re-evaluate" ? "re-evaluate failed (" : "save not evaluated (") +
      (ev.stage || "eval") + "): " + short + (act === "use" ? "; runs use the last evaluation" : "");
  }
  // What a written-plan reply can carry about the new text (the serve's plan_ops.py _WRITTEN_KEYS, and the save's
  // own words), and what a read or the page derives from the old text (its python header, a project plan it stood
  // in for, its notes, a default it generated, the press its evaluation came from): a key the reply leaves out is
  // gone, never the old text's, or an old refusal, header chip or note wording would outlive its plan.
  const WRITTEN = ["resolved", "summary", "h5", "path", "exists", "previous", "import", "infile", "on_run",
                   "resolved_stale", "stale_why", "resolved_error", "at_risk", "eval", "broken", "saved", "retired",
                   "header", "header_error", "inherited", "notes", "copied_from", "generated_args",
                   "generate_error", "generate_stage", "generate_code", "eval_by"];
  // The plan a written-plan reply (a convert, a regenerate, a GPU-settings save) leaves on screen.
  function writtenPlan(old, r) {
    const out = Object.assign({}, old || {});
    WRITTEN.forEach((k) => { delete out[k]; });
    return Object.assign(out, r, { generated: false, exists: true, source: r.source, eval: r.eval || null });
  }
  // The plan a plan_eval reply leaves on screen. `by` is the press: "save" for one that saved first (a header save),
  // else the re-evaluate button, whose click event arrives here too. serveFailNote words its note by it. The reply
  // holds the whole read (plan_ops.py _read_payload), so an in-file plan it leaves out is gone, not the old one's.
  function evaluatedPlan(old, r, by) {
    const out = Object.assign({}, old || {});
    delete out.infile;
    return Object.assign(out, r, { eval_by: by === "save" ? "save" : "re-evaluate", ok: true });
  }
  // Whether a plain read of the same text (`reply`, which carries no evaluation) keeps the page's last one: a good
  // evaluation, or a failure of the text while the read's on_run says evaluate. Never a failure of the serve's own
  // state, which was one reply's news, nor any failure under use (a fresh evaluation) or refuse (on_run speaks).
  function carriesEval(ev, reply) {
    if (!ev) return false;
    return ev.ok !== false || (runAction(reply) === "evaluate" && !serveFailed(ev));
  }
  // A failure of the text while on_run says evaluate (case 3 above); never a failure of the serve's own state,
  // which never says "fix the error" about a text that has none.
  function planBroken(plan) {
    const ev = failedEval(plan);
    if (!ev || runAction(plan) !== "evaluate" || serveFailed(ev)) return null;
    return { stage: ev.stage || "eval", error: ev.error || "?" };
  }
  // "plan broken (contract)", and with `detail` the error after it.
  function brokenLine(plan, detail) {
    const b = planBroken(plan);
    return b ? "plan broken (" + b.stage + ")" + (detail ? ": " + b.error : "") : "";
  }
  function summaryRest(plan, checks, brief, opts) {
    const s = plan.summary || {};
    const res = plan.resolved;
    if (planBroken(plan)) return brokenLine(plan);
    if (!res) {
      if (!plan.exists) return "no plan file";
      const next = onRunLine(plan);
      // a resolved file the serve cannot read says so, as the status line does (its reason is that line's hover)
      return "plan saved, " + (plan.resolved_error ? "evaluation unreadable" : "not evaluated") +
        (next ? " — " + next : plan.resolved_error ? "" : " yet");
    }
    const dim = (v) => Array.isArray(v) ? v.join("×") : String(v);
    const bits = [];
    if (s.task) bits.push("task " + s.task);
    if (s.shape_name) bits.push("shape " + s.shape_name +
      (s.shapes && s.shapes.length > 1 ? " (of " + s.shapes.length + ": " +
        s.shapes.join(", ") + ")" : ""));
    if (s.grid) bits.push("grid " + dim(s.grid) +
      (s.grid_num_sms ? " (num_sms = " + s.grid_num_sms + ")" : ""));
    if (s.block) bits.push("block " + dim(s.block));
    if (s.shmem) bits.push("smem " + s.shmem);
    if (s.cooperative) bits.push("coop");
    if (typeof s.buffers === "number")
      bits.push(s.buffers + " buffer" + (s.buffers === 1 ? "" : "s"));
    const expOff = !!(opts && (opts.expected === false || opts.expectedOff));
    if (s.expected && s.expected.length) {
      bits.push(expOff ? "expected skipped (" + s.expected.join(", ") + ")" : "expected: " + s.expected.join(", "));
      if (!brief && checks) bits.push(checks);
    } else if (!brief) bits.push(checks || "no expected values");
    if (s.gpu_type) bits.push(String(s.gpu_type));
    if (Array.isArray(s.allowed_arches) && s.allowed_arches.length)
      bits.push("only " + s.allowed_arches.join("/"));
    if (res.gpu_count === "auto") bits.push("automatic GPU count; GPU 0 checked and timed");
    else if (res.gpu_count > 1) bits.push(res.gpu_count + " GPUs; GPU 0 checked and timed");
    if (s.places) bits.push("memory " + Object.entries(s.places).map(([name, side]) => name + " " + side).join(", "));
    if (s.bench) bits.push("timed");
    if (s.warps !== undefined && s.warps !== null)
      bits.push("warps " + (typeof s.warps === "string" ? s.warps : JSON.stringify(s.warps)));
    else if (s.warp !== undefined && s.warp !== null)
      bits.push("warp " + (s.warp === -1 ? "all" : s.warp));
    return (plan.resolved_stale ? "(plan changed) " : "") + bits.join(" · ");
  }
  // `ms` is a quiet window, not a deadline: while settling() says the work is under
  // way the window restarts, up to ceilMs.
  function waitFor(pred, ms, settling, ceilMs) {
    return new Promise(resolve => {
      const t0 = Date.now();
      let quiet = t0;
      const tick = () => {
        let v = false, busy = false;
        try { v = !!pred(); } catch (e) { v = false; }
        if (v) return resolve(true);
        const now = Date.now();
        try { busy = !!(settling && settling()); } catch (e) { busy = false; }
        if (busy) quiet = now;
        if (now - quiet > ms || (ceilMs != null && now - t0 > ceilMs))
          return resolve(false);
        setTimeout(tick, 100);
      };
      tick();
    });
  }
  // One cancel_id per press: every op it sends carries it and [cancel] stops them all.
  function newCancelId() {
    const c = (typeof crypto === "object" && crypto) ? crypto : null;
    if (c && typeof c.randomUUID === "function") return c.randomUUID();
    const b = new Uint8Array(16);
    let filled = false;
    try {
      if (c && typeof c.getRandomValues === "function") { c.getRandomValues(b); filled = true; }
    } catch (e) { filled = false; }
    if (!filled) for (let i = 0; i < b.length; i++) b[i] = Math.floor(Math.random() * 256);
    return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
  }

  return { ktimeBlockCount, NO_BLOCKS_WHY, BLOCKS_READING_WHY, ktimeBlocksWhy, userTypes,
           KT, esc, POINT_CLASSES, BLOCKS_PICK, VERBS, VERB_ORDER, KIND_VERBS,
           AUTORUN_MODES, BENCH_BODY, PROF_MODES, FORMATS, FORMAT_LABEL, FORMAT_LANG,
           formatLabel, langFor, formatOf, kindOf, verbsFor, hasVerb, subjectKey,
           sameSubject, subjectLabel, planBody, parseWarp, parseWarpSet, parseLaneList, parseRowRanges, parseLineRange,
           parseCtaText, COMPARE_TARGETS, compareTarget, setCompareTarget, isTutorialDefault,
           compareOn, setCompareOn, expectedOn, setExpectedOn,
           setCompareDefault, defaultUnread,
           COMPARE_CHOICES, compareWhyNot, comparePreWhy, compareRefusalWords, compareChoice, compareOf, inputChecksOf, refStateOf, setRefSet, noteRefSets, refSetChoices, refSetValue, refSetWords, refSetLinkHtml, paramsFor, sectionScoped, phasedTimingOf, phasedOn, UNPHASED_KEYS, LAST_LAUNCH_KEYS, PHASED_REFUSED_KEYS, blockedFor, gpuBlockedFor, itersBoxShown, ktimeOptions, ktimeWarpEdit,
           ktimeWarpPreset, ktimeWarpFields, ktimeWarpText, ktimeWarpControl, ktimePlanLine, ktimeWarpsChip,
           ktimeOmissionAt, ktimeLoopCounts, ktimePlanMarks, ktimeOutsideLine,
           ktimeKeepFallback, ktimePicked, ktimeCostText, POINT_KINDS, STAMPS, STAMPS_AS, STAMPS_NAMES, ktimeStampedText,
           ktimeStampsOf, ktimeCostChoice, ktimeStampsModeFits, ktimeSettleOf, ktimeSettleEdit, ktimeSectionsOf,
           ktimeSectionsText, ktimeSectionsEdit, ktimeSectionsChange, ktimeMarksParam,
           ktimeMarksDecision, ktimeMarksMismatch, ktimeSummaryText, ktimeSummaryParts,
           LATENCY_MODES, LATENCY_NAMES, LATENCY_DEFAULT, LOOP_MENU, LOOP_NAMES, isRingLoop, RING_STORAGES, RING_SCOPES,
           LOOP_OUTSIDE, CLASS_PRESET_LABEL, ktimeClasses, ktimeOpcodes,
           ktimeClassPreset, ktimeClassEdit, ktimeClassText, ktimeClocksText, markBase,
           summaryLine, onRunLine, planRefusal, planArchRefusal, chainBlockedFor, buildCures, atRiskLine, serveFailed, serveFailNote, carriesEval, writtenPlan, evaluatedPlan, planBroken, brokenLine, headerOf,
           headerChip, headerTitle, headerWarn, waitFor, newCancelId, NOGPU_REFUSAL,
           NOGPU_SHORT, CPU_ONLY_LINE, CPU_ONLY_REFUSAL, loopModeOf, lsGetRaw, LS_LOOPS, LOOP_MODES, registerModeOf,
           ktimeSelection, NO_MARKS_WHY, CAPS, LOOK_REFUSAL, homesOf, plural,
           CAPTURE_MODES, latencyShown, CAPTURE_HELP, CAPTURE_NAMES, CLASS_HELP,
           QUICK_PRIORITIES, ktimeQuickPriority, WARP_HELP, LATENCY_LABELS,
           LOOP_HELP, LOOP_REMOVED_NOTE, loopModeRemoved, REGISTER_MODES, REGISTER_LABELS, SETTLE_CHOICES, SETTLE_NAMES,
           HOMES_MODES, HOMES_LABELS, sectionsHint, SECTIONS_TIP,
           SCHEDULE_MODES, SCHEDULE_DEFAULT, SCHEDULE_HINTS, scheduleOf, STORE_CACHES,
           timesBlocks, lsSetRaw, KTIME_LEFT_WHY };
})();
if (typeof module === "object" && module.exports) module.exports = LaunchRules;
