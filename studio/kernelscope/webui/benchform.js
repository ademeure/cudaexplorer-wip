"use strict";
// window.KBenchForm: the launch plan's Perf and Power settings as controls in the Timing tab. They show the plan's
// bench table (resolved.bench_table) and write it through the plan op's `update` (LaunchPanel.updatePlan), so the page
// and the plan say the same thing both ways and nothing is stored in the browser. Each control shows its unit, its
// default and its allowed range; a value outside the range is refused next to the control, never clamped. Perf's
// limits are the plan check's own (plan_eval.py: BENCH_MAX_BENCHTIME_S, BENCH_MAX_LAUNCHES, the warm-up and window
// ranges; tests/test_plan_bench_settings.py holds them equal); Power's are the KernelBox server's, which KSettings' phased specs
// take from /api/status. html() and parse() touch no DOM, so node loads this file.
(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const L2 = [["full-clean", "Cold: cleaned before each sample"], ["full-dirty", "Dirty: dirty data before each sample"],
    ["warm", "Warm: one untimed run before each sample"], ["none", "As left: no preparation"]];
  // an older plan's l2_mode, shown as the l2_start it means; "read" has no l2_start of its own
  const L2_MODE_AS = { memset_read: "full-clean", memset: "full-dirty", none: "none", read: "read" };
  // Perf: one row per bench key, in the order the form shows them (the target time first)
  const PERF = [
    { key: "benchtime", label: "Target time", aria: "Perf target time", type: "number", unit: "ms", scale: 1000,
      hint: "The total target duration of one Perf measurement.",
      above: 0, max: 1000, def: 250, range: "up to 1,000 ms" },
    { key: "warmup", label: "Warm-up", aria: "Warm-up launches", type: "number", unit: "launches", int: true,
      hint: "Untimed launches before the measurement.",
      min: 0, max: 200, def: 10, range: "0 to 200" },
    { key: "launches", label: "Launches per sample", aria: "Launches per sample", type: "launches", int: true,
      hint: "Launches between each pair of timing events.",
      min: 1, max: 1024, def: 1, range: "1 to 1,024 or auto" },
    { key: "launch_window_us", label: "Sample length for auto", aria: "Sample length for auto launches",
      hint: "The target sample duration when launches is auto.",
      type: "number", unit: "µs", min: 10, max: 100000, def: 200, range: "10 to 100,000 µs" },
    { key: "l2_start", label: "L2 before each sample", aria: "L2 state before each timed sample", type: "l2",
      hint: "The L2 cache state before each timed sample.",
      def: "full-clean" },
    { key: "power", label: "Power readings", aria: "Power readings during Perf", type: "select", def: "summary",
      hint: "Sample board power during Perf.",
      options: [["summary", "Summary"], ["raw", "Every reading"], ["off", "Off"]] },
    { key: "wall_time", label: "Wall-clock stats", aria: "Wall-clock stats", type: "bool", def: false,
      hint: "Add wall-clock statistics beside GPU-event times." },
    { key: "launch_times", label: "Every launch's time", aria: "Record every launch's time", type: "bool", def: false,
      hint: "Record every timed launch for a graph and CSV download." },
  ];
  // Power's phases (bench.phased): the KSettings spec that holds each key's server bounds
  const PHASES = [
    { key: "pre_ms", hint: "Let the GPU settle before the idle warm-up.", label: "Settle wait", spec: "timing.phasedPreMs" },
    { key: "idle_ms", hint: "Run the idle warm-up before measuring.", label: "Idle warm-up", spec: "timing.phasedIdleMs" },
    { key: "measure_ms", hint: "The duration of the measured phase.", label: "Measured phase", spec: "timing.phasedMeasureMs" },
    { key: "interval_ms", hint: "The duration of each interval in the measured phase.", label: "Interval", spec: "timing.phasedIntervalMs" },
    { key: "post_ms", hint: "Keep reading power while the GPU cools down.", label: "Cool-down reads", spec: "timing.phasedPostMs" },
  ];
  const BY_KEY = new Map(PERF.map((r) => [r.key, r]));
  // bench.timed: whether a run that asks for no timing of its own is timed. Only this box changes it; a setting
  // written into an untimed plan keeps the plan untimed (the plan op's update writes timed = false).
  const TIMED = { key: "timed", label: "Time plain runs", aria: "Time plain runs",
    hint: "Time a run that asks for no timing of its own with these settings.",
    note: "Perf and Power use these settings either way" };

  // A value refused, kept until the plan changes or a write succeeds: {key: {msg, text}}
  const ERR = {};
  // writes run one after another, so a Tab through two changed boxes saves both
  let queue = Promise.resolve();

  const fmtNum = (n) => (Number.isInteger(n) ? String(n) : String(+n.toPrecision(6)));
  // a number said in words groups its thousands as the Execution pane does ("2,000 ms"); an input's value and
  // placeholder keep fmtNum's plain digits, which a number field takes
  const saidNum = (n) => (typeof window !== "undefined" && window.OutputPaneRender ? window.OutputPaneRender.fmtNum(n) : fmtNum(n));
  const help = (path) => {
    const H = typeof window !== "undefined" && window.KPlanHelp;
    const e = H && typeof H.entry === "function" ? H.entry(path) : null;
    return e ? [e.what, e.example ? "Example: " + e.example : ""].filter(Boolean).join(" ") : "";
  };

  // The plan's bench as the form reads it -> {table, phased, editable, why}
  function stateOf(plan) {
    const res = plan && plan.resolved;
    const raw = res && typeof res.bench_table === "object" && res.bench_table ? res.bench_table : {};
    const ph = raw.phased && typeof raw.phased === "object" ? raw.phased : {};
    const LR = typeof window !== "undefined" ? window.LaunchRules : null;
    const broken = LR && LR.planBroken ? LR.planBroken(plan) : null;
    let why = "";
    if (!plan) why = "Open a kernel to set its Perf and power settings.";
    else if (broken) why = "The plan has an error, so these settings are read-only until it is fixed: " + broken.error;
    else if (LR && LR.formatOf && LR.formatOf(plan) === "python")
      why = "A Python plan sets these in its text; convert it to TOML to use these controls.";
    return { table: raw, phased: ph, editable: !why, why, timed: timedOf(plan) };
  }
  // Whether the plan times a plain run -> true, false, or null while it is not known: no plan open, or a plan
  // file not evaluated yet, whose bench table may time plain runs. With no plan file a plain run is untimed. The
  // evaluated bench is the plan's table (true and a table alike) and bench_timed is false for timed = false.
  function timedOf(plan) {
    if (!plan) return null;
    const res = plan.resolved;
    if (!res) return plan.exists && !plan.generated ? null : false;
    return !!(res.bench && typeof res.bench === "object" && res.bench_timed !== false);
  }
  // The switch's row. Before a plan is open its box keeps its place but is not shown, so it appears once, in the
  // state the plan says.
  function timedHtml(st, off) {
    const known = st.timed !== null;
    return `<div class="bf-plain"><label class="bf-row bf-timed${known ? "" : " bf-unknown"}" title="${esc(TIMED.hint)}" ` +
      `data-tip="help"><span class="bf-name">${esc(TIMED.label)}</span><span class="bf-ctl">` +
      `<input type="checkbox" data-bench="timed" data-setting="plan.bench.timed" aria-label="${esc(TIMED.aria)}"` +
      `${st.timed === true ? " checked" : ""}${off}></span><span class="bf-range">${esc(TIMED.note)}</span></label>` +
      `<span class="bf-err" role="alert" data-bench-err="timed">${ERR.timed ? esc(ERR.timed.msg) : ""}</span></div>`;
  }
  function shownValue(row, table) {
    if (row.key === "l2_start") {
      if (table.l2_start != null) return table.l2_start;
      if (table.l2_mode != null) return L2_MODE_AS[table.l2_mode] || String(table.l2_mode);
      // the older booleans, read as l2_policy.py:_resolve_mode reads them
      if (table.l2_flush === false) return "none";
      if (table.l2_dirty === true) return "full-dirty";
      if (table.l2_read_only === true) return "read";
      return null;
    }
    if (row.key === "power") return table.power === false ? "off" : table.power === "raw" ? "raw"
      : table.power === true ? "summary" : null;
    // the evaluated bench's spelling of launch_times
    if (row.key === "launch_times" && table.launch_times == null && table.samples != null) return table.samples;
    const v = table[row.key];
    if (v == null) return null;
    if (row.scale && typeof v === "number") return fmtNum(v * row.scale);
    return v;
  }
  function rowHtml(row, st, off) {
    const v = shownValue(row, st.table), err = ERR[row.key];
    const set = `data-bench="${row.key}" data-setting="plan.bench.${row.key}" aria-label="${esc(row.aria)}"${off}`;
    let ctl;
    if (row.type === "number" || row.type === "launches") {
      const text = err ? err.text : v == null ? "" : String(v);
      const attrs = row.type === "number"
        ? `type="number" step="${row.int ? 1 : "any"}" min="${row.min != null ? row.min : row.above}" max="${row.max}"`
        : `type="text" inputmode="numeric"`;
      ctl = `<input ${attrs} ${set} placeholder="${esc(fmtNum(row.def))}" value="${esc(text)}"` +
        `${err ? ` aria-invalid="true"` : ""}>` + (row.unit ? ` <span class="bf-unit">${esc(row.unit)}</span>` : "");
    } else if (row.type === "bool") {
      ctl = `<input type="checkbox" ${set}${v === true ? " checked" : ""}>`;
    } else {
      const opts = row.type === "l2" ? L2.slice() : row.options.slice();
      if (row.type === "l2" && v != null && !opts.some(([k]) => k === v)) opts.push([v, "Read sweep: unrelated reads before each sample"]);
      const cur = v == null ? row.def : v;
      const rawOff = row.key === "power" && typeof window !== "undefined" &&
        !(window.UICaps && UICaps.has("power_samples.raw"));
      // Keep an authored raw value visible, but never offer a new raw capture on a boundary that lacks it.
      ctl = `<select ${set}>` + opts.map(([k, l]) => `<option value="${esc(k)}"${k === cur ? " selected" : ""}` +
        `${rawOff && k === "raw" ? " disabled hidden" : ""}>` +
        esc(l) + `</option>`).join("") + `</select>`;
    }
    const def = row.type === "bool" ? (row.def ? "on" : "off") : row.type === "l2" ? "cold"
      : row.type === "select" ? row.options.find(([k]) => k === row.def)[1].toLowerCase()
      : saidNum(row.def) + (row.unit && row.unit !== "launches" ? " " + row.unit : "");
    const range = `default ${def}` + (row.range ? ` · ${row.range}` : "");
    const tip = row.hint;
    return `<label class="bf-row"${tip ? ` title="${esc(tip)}" data-tip="help"` : ""}><span class="bf-name">${esc(row.label)}</span>` +
      `<span class="bf-ctl">${ctl}</span><span class="bf-range">${esc(range)}</span></label>` +
      `<span class="bf-err" role="alert" data-bench-err="${row.key}">${err ? esc(err.msg) : ""}</span>`;
  }
  function phaseRows() {
    const KS = typeof window !== "undefined" ? window.KSettings : null;
    return PHASES.map((p) => {
      const s = KS && KS.spec ? KS.spec(p.spec) : null;
      const ok = !!(s && s.installed);
      return Object.assign({}, p, ok ? { min: s.min, max: s.max, def: s.default, floor: s.floor } : {}, { ok });
    });
  }
  function phaseHtml(p, st, off) {
    const err = ERR["phased." + p.key], v = st.phased[p.key];
    const text = err ? err.text : v == null ? "" : String(v);
    const dis = off || (p.ok ? "" : " disabled");
    // without the server's bounds the group says once why its boxes are off (html), so the row shows no range
    // a server that caps each phase allows no pre or post phase: its min and max are both 0
    const range = !p.ok ? "" : p.min === p.max ? `always ${saidNum(p.max)} ms on this server`
      : `default ${saidNum(p.def)} ms · ` + (p.floor != null ? `0, or ${saidNum(p.floor)} to ${saidNum(p.max)} ms`
        : `${saidNum(p.min)} to ${saidNum(p.max)} ms`);
    const tip = p.hint;
    return `<label class="bf-row"${tip ? ` title="${esc(tip)}" data-tip="help"` : ""}><span class="bf-name">${esc(p.label)}</span>` +
      `<span class="bf-ctl"><input type="number" step="1" data-bench="phased.${p.key}" data-setting="plan.bench.phased.${p.key}" ` +
      `aria-label="Power ${esc(p.label.toLowerCase())}"${p.ok ? ` min="${p.min}" max="${p.max}" placeholder="${p.def}"` : ""} ` +
      `value="${esc(text)}"${err ? ` aria-invalid="true"` : ""}${dis}> <span class="bf-unit">ms</span></span>` +
      `<span class="bf-range">${esc(range)}</span></label>` +
      `<span class="bf-err" role="alert" data-bench-err="phased.${p.key}">${err ? esc(err.msg) : ""}</span>`;
  }
  // One line naming what Perf and Power will do with these settings
  function summary(st) {
    const t = st.table, ph = st.phased;
    const ms = typeof t.benchtime === "number" ? saidNum(t.benchtime * 1000) : "250";
    const wu = typeof t.warmup === "number" ? t.warmup : 10;
    const l2 = shownValue(BY_KEY.get("l2_start"), t) || "full-clean";
    const l2w = ({ "full-clean": "cold L2", "full-dirty": "dirty L2", warm: "warm L2", none: "L2 as left", read: "read-swept L2" })[l2] || l2;
    const p = phaseRows().find((r) => r.key === "measure_ms");
    const meas = ph.measure_ms != null ? ph.measure_ms : p && p.ok ? p.def : null;
    return [`Perf ${ms} ms after ${wu} warm-ups, ${l2w}`].concat(meas != null ? [`Power ${saidNum(meas)} ms measured`] : []);
  }
  // ctx: {plan, open}
  function html(ctx) {
    const st = stateOf(ctx && ctx.plan);
    const off = !st.editable ? " disabled" : "";
    return `<details class="bf-settings"${ctx && ctx.open ? " open" : ""}>` +
      // each phrase wraps as a whole: a narrow pane breaks the line between them, never inside one
      `<summary>Perf &amp; power settings <span class="bf-sum">${summary(st).map((p, i, all) =>
        `<span class="bf-sum-part">${esc(p + (i < all.length - 1 ? " ·" : ""))}</span>`).join(" ")}</span></summary>` +
      `<div class="bf-body">` + timedHtml(st, off) +
      `<div class="bf-group" role="group" aria-label="Perf settings"><b class="bf-h">Perf</b>` +
      PERF.map((r) => rowHtml(r, st, off)).join("") + `</div>` +
      `<div class="bf-group" role="group" aria-label="Power settings"><b class="bf-h">Power</b>` +
      (phaseRows().some((p) => p.ok) ? "" : `<span class="bf-gnote">Needs a server with power capture.</span>`) +
      phaseRows().map((p) => phaseHtml(p, st, off)).join("") + `</div></div>` +
      `<div class="se-note bf-note">${esc(st.why || "Saved in the launch plan. An empty box uses the default.")}</div></details>`;
  }

  // A control's text -> {value} (null takes the key out of the plan) or {error}
  function parse(key, text, checked) {
    if (key.startsWith("phased.")) {
      const p = phaseRows().find((r) => "phased." + r.key === key);
      const s = String(text).trim();
      if (!s) return { value: null };
      const n = Number(s);
      if (!p || !p.ok) return { error: "Power settings need a server with power capture." };
      if (!Number.isInteger(n)) return { error: `${p.label} is a whole number of ms.` };
      if (n < p.min || n > p.max)
        return { error: p.min === p.max ? `${p.label} is always ${p.max} ms on this server.`
          : `${p.label} is ${p.min} to ${p.max} ms.` };
      if (p.floor != null && n > 0 && n < p.floor) return { error: `${p.label} is 0, or at least ${p.floor} ms.` };
      return { value: n };
    }
    // true writes timed out of the table (a timed plan), false writes timed = false
    if (key === TIMED.key) return { value: !!checked };
    const row = BY_KEY.get(key);
    if (!row) return { error: "unknown setting " + key };
    if (row.type === "bool") return { value: checked ? true : null };
    if (row.type === "l2") return { value: text === row.def ? null : text };
    if (row.type === "select") return { value: text === "summary" ? null : text === "off" ? false : text };
    const s = String(text).trim();
    if (!s) return { value: null };
    if (row.type === "launches" && s.toLowerCase() === "auto") return { value: "auto" };
    const n = Number(s);
    if (!Number.isFinite(n)) return { error: `${row.label} is a number${row.type === "launches" ? " or auto" : ""}.` };
    if (row.int && !Number.isInteger(n)) return { error: `${row.label} is a whole number.` };
    if (row.above != null && !(n > row.above)) return { error: `${row.label} is more than ${row.above} ${row.unit}.` };
    if (row.min != null && n < row.min) return { error: `${row.label} is at least ${row.min}${row.unit ? " " + row.unit : ""}.` };
    if (n > row.max) return { error: `${row.label} is at most ${row.max}${row.unit ? " " + row.unit : ""}.` };
    return { value: row.scale ? n / row.scale : n };
  }
  // The plan op's bench update for one control's value
  function updateFor(key, value) {
    if (key.startsWith("phased.")) return { bench: { phased: { [key.slice(7)]: value } } };
    if (key === "l2_start") {
      // one L2 spelling: the older keys go
      const legacy = { l2_mode: null, l2_flush: null, l2_dirty: null, l2_read_only: null };
      return { bench: value === "read" ? Object.assign(legacy, { l2_start: null, l2_mode: "read" })
        : Object.assign(legacy, { l2_start: value }) };
    }
    return { bench: { [key]: value } };
  }
  // Hooks the controls under `host` up: a change is parsed, refused next to its control or written to the plan, and
  // `repaint` redraws the form from the plan that comes back. The write waits a tick, so a Tab has moved the focus.
  function wire(host, opts) {
    host.querySelectorAll("[data-bench]").forEach((input) => {
      input.onchange = () => {
        if (input.__solReplacing) return;
        const key = input.dataset.bench, got = parse(key, input.value, input.checked);
        const text = input.value;
        // the kernel the change was made on: a write still queued when another kernel opens is dropped, so
        // one kernel's setting never lands in another's plan
        const gen = opts.gen ? opts.gen() : null;
        const moved = () => !!opts.gen && opts.gen() !== gen;
        setTimeout(() => {
          if (got.error) { ERR[key] = { msg: got.error, text }; opts.repaint(); return; }
          delete ERR[key];
          queue = queue.then(async () => {
            if (moved()) return;
            let r;
            try { r = await opts.update(updateFor(key, got.value), gen); }
            catch (e) { r = { ok: false, error: String(e && e.message || e) }; }
            if (moved()) return;
            if (!r || !r.ok) ERR[key] = { msg: "Not saved: " + ((r && r.error) || "refused"), text };
            opts.repaint();
          });
        }, 0);
      };
    });
  }
  // The plan changed under the form (an edit of its text, another kernel): a refused value it kept no longer applies.
  function planChanged() { for (const k of Object.keys(ERR)) delete ERR[k]; }

  // The agent reads these controls in plan units and changes them by saving the plan, as the form does.
  // Derive the rows from the form's metadata so a new control cannot silently miss the shared table.
  function registerSettings() {
    const KS = typeof window !== "undefined" && window.KSettings;
    if (!KS || !KS.define) return;
    const value = (key) => {
      const lp = window.LaunchPanel;
      const st = stateOf(lp && lp.plan ? lp.plan() : null);
      if (key.startsWith("phased.")) return st.phased[key.slice(7)] ?? null;
      const row = BY_KEY.get(key), v = shownValue(row, st.table);
      if (v == null) return null;
      if (row.scale) return Number(v) / row.scale;
      if (key === "power") return v === "raw" ? "raw" : v !== "off";
      return v;
    };
    PERF.forEach(row => {
      const scale = row.scale || 1, unit = row.scale ? "s" : row.unit, min = row.min ?? row.above;
      const options = row.type === "l2" ? L2 : row.options;
      KS.define({ id: "plan.bench." + row.key, cat: "profile", group: "Perf", page: "index",
        label: row.label + (unit ? " (" + unit + ")" : ""),
        type: row.type === "launches" ? "json" : options ? "select" : row.type,
        plan: "bench." + row.key, get: () => value(row.key),
        default: row.key === "power" ? true : typeof row.def === "number" ? row.def / scale : row.def,
        min: min == null ? undefined : min / scale, max: row.max == null ? undefined : row.max / scale,
        options: options && (() => {
          const out = options.map(([v, l]) => ({ v: row.key === "power" ? v === "raw" ? v : v !== "off" : v, l }));
          const current = value(row.key);
          if (row.type === "l2" && current != null && !out.some(o => o.v === current))
            out.push({ v: current, l: "Read sweep: unrelated reads before each sample" });
          return out;
        }),
        help: help("bench." + row.key) });
    });
    KS.define({ id: "plan.bench." + TIMED.key, cat: "profile", group: "Perf", page: "index", label: TIMED.label,
      type: "bool", plan: "bench." + TIMED.key, default: false, help: help("bench." + TIMED.key),
      get: () => { const lp = window.LaunchPanel; return timedOf(lp && lp.plan ? lp.plan() : null); } });
    PHASES.forEach(p => {
      const bounds = KS.spec(p.spec);
      KS.define({ id: "plan.bench.phased." + p.key, cat: "profile", group: "Power", page: "index",
        label: p.label + " (ms)", type: "number", plan: "bench.phased." + p.key,
        get: () => value("phased." + p.key), phasedKey: p.key,
        min: bounds.min, max: bounds.max, default: bounds.default, floor: bounds.floor, installed: bounds.installed,
        help: help("bench.phased." + p.key) });
    });
    if (typeof document !== "undefined")
      document.addEventListener("kscope:plan-bench", () => KS.planChanged());
  }
  registerSettings();

  const api = { PERF, PHASES, TIMED, html, parse, updateFor, wire, summary, stateOf, timedOf, planChanged,
                idle: () => queue };
  if (typeof window !== "undefined") window.KBenchForm = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
