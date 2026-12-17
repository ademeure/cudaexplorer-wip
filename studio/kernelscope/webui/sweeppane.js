"use strict";
// window.KSweep: the Execution pane's Sweep tab (docs/PLAN_SWEEPS.md §1, docs/PLAN_DEFINES.md §6, docs/WEBUI_MAP.md
// "Sweep"). It lists the kernels of the artifact on screen and the sweep points of their launch plans, sends one
// `sweep` request for the kernels ticked and the points switched on (with a reference row and a build to compare
// with, if picked), and shows the reply: the aggregate line, the reference, and one row per point, each failed,
// refused, errored or unverified row with its reason on its own line. Any row can become the reference: `sweep_get`
// judges the stored rows against it with no GPU run. Rows past the reply's first page come from `sweep_get` too.
// With two or more axes the rows can also be laid out as a grid (sweepgrid.js).
//
// The tab shows only what the reply carries. It formats numbers and computes none: no ratio, no axis, no average.
// A sweep holds the launch verbs while it runs (LaunchPanel.holdBusy), as a bench pair does, and its Cancel stops it
// through the request's cancel_id, as a run's cancel does (LaunchPanel.cancelChain).
(function () {
  // The most rows one reply or page carries (serve/sweep_ops.py ROWS_MAX).
  const ROWS_PER_PAGE = 64;
  // The most rows one sweep runs over all its kernels: the serve refuses more (serve/sweep_ops.py, its
  // plan_eval.SWEEP_MAX_POINTS), so Run sweep holds a press past it and says so.
  const ROWS_PER_SWEEP = 256;
  // How many earlier sweeps one read of the list asks for, and the most it may (serve/sweep_ops.py LIST_DEFAULT and
  // LIST_MAX).
  const LIST_PAGE = 20;
  const LIST_MAX = 50;
  // The row states, in the order a sort by state lists them, and in the order the aggregate counts them.
  const STATES = ["fail", "error", "refused", "unverified", "pass"];
  const COUNTED = ["pass", "fail", "refused", "error", "unverified"];
  // The name of a plan's one point when it declares no [shapes] (serve/sweep_reference.py BASE_POINT).
  const BASE_POINT = "base";

  const esc = (s) => escHtml(s == null ? "" : s);   // fmt.js
  const num = (v) => typeof v === "number" && Number.isFinite(v);
  const $ = (id) => document.getElementById(id);
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

  // ------------------------------------------------------------------ formatting

  // A time in µs: about four significant digits.
  // a row's span cell: its median, or a dash when the span was withheld (the reason is the row's span.withheld)
  function spanText(s) {
    if (!s || typeof s !== "object") return "";
    return num(s.median_us) ? fmtUs(s.median_us) : "—";
  }
  function fmtUs(v) {
    if (!num(v)) return "";
    const a = Math.abs(v);
    return v.toFixed(a >= 1000 ? 0 : a >= 100 ? 1 : a >= 10 ? 2 : 3);
  }
  const fmtFixed = (digits) => (v) => (num(v) ? v.toFixed(digits) : "");
  const fmtTimes = (v) => (num(v) ? v.toFixed(3) + "×" : "");
  // A speedup against the reference row to the reply's own 4 places, trailing zeros past the second dropped (1.00×,
  // 1.25×, 1.2345×), so no digit the reply carries is lost and none is added.
  const fmtRefSpeedup = (v) => (num(v) ? v.toFixed(4).replace(/(\.\d\d\d*?)0+$/, "$1") + "×" : "");
  // A generated point's dims as the reply gives them, in its key order.
  function fmtDims(dims) {
    if (!dims || typeof dims !== "object") return "";
    return Object.keys(dims).map((k) => k + "=" + dims[k]).join(" ");
  }
  // A value on an axis as the reply holds it: a word as itself, true as true (never 1), a missing dim as "none".
  function valueText(v) {
    if (v === null || v === undefined) return "none";
    return typeof v === "string" ? v : typeof v === "object" ? JSON.stringify(v) : String(v);
  }
  // A kernel as the function picker shows it (FnNames.labels: demangled, and told apart when two collide).
  function kernelText(fn) {
    const names = window.AppLive && AppLive.funcs ? AppLive.funcs() : [];
    const labels = window.FnNames && FnNames.labels ? FnNames.labels(names.includes(fn) ? names : names.concat(fn))
      : null;
    return (labels && labels.get(fn)) || String(fn == null ? "" : fn);
  }
  // An axis's heading: "Kernel", or the dim's or define's own name.
  const axisName = (key) => (key === "function" ? "Kernel" : String(key).replace(/^(dims|sass)\./, ""));
  // A row as the reference picker and the reference line name it.
  const rowText = (fn, point, kernels) => (kernels > 1 ? `${kernelText(fn)} · ${point}` : String(point));
  const OUTPUT_WORDS = { same: "same", differ: "differ", not_compared: "not compared" };

  // The table's fixed columns: the row field a cell reads, its heading, how it reads, whether it is a number (right
  // aligned, sorted as a number), and when it shows: `dims` only for a reply with no axes, `compare` only for a
  // compare with a build, `ref` only once rows are judged against a reference row, `gpus` only when the sweep ran on
  // more than one board, and `optional` only when some row carries the field (the rates come only with a sol, which
  // the page does not send). The axis columns come from the reply's `axes`. A new column is one more entry here.
  const COLUMNS = [
    { key: "point", field: "point", head: "Point", text: (r) => String(r.point == null ? "" : r.point) },
    { key: "dims", field: "dims", head: "Dims", text: (r) => fmtDims(r.dims), dims: true },
    { key: "state", field: "state", head: "State", text: (r) => String(r.state || "") },
    { key: "time_us", field: "time_us", head: "Time (µs)", text: (r) => fmtUs(r.time_us), num: true },
    // bench.span: the kernel's own time from its CTAs' stamps (the row's span, serve/sweep_ops.py), or why it has none
    { key: "span_us", field: "span", head: "Span (µs)", text: (r) => spanText(r.span), num: true, optional: true },
    { key: "gbps", field: "gbps", head: "GB/s", text: (r) => fmtFixed(2)(r.gbps), num: true, optional: true },
    { key: "roof_pct", field: "roof_pct", head: "Roof %", text: (r) => fmtFixed(1)(r.roof_pct), num: true,
      optional: true },
    { key: "ref_time_us", field: "ref_time_us", head: "Ref time (µs)", text: (r) => fmtUs(r.ref_time_us), num: true,
      compare: true },
    { key: "ref_span_us", field: "ref_span", head: "Ref span (µs)", text: (r) => spanText(r.ref_span), num: true,
      compare: true, optional: true },
    { key: "speedup", field: "speedup", head: "Speedup", text: (r) => fmtTimes(r.speedup), num: true, compare: true },
    { key: "vs_ref", field: "vs_ref", head: "vs ref", num: true, ref: true,
      text: (r) => (r.vs_ref ? (num(r.vs_ref.speedup) ? fmtRefSpeedup(r.vs_ref.speedup) : "—") : "") },
    { key: "outputs", field: "vs_ref", head: "Outputs", ref: true,
      text: (r) => (r.vs_ref ? OUTPUT_WORDS[r.vs_ref.outputs] || String(r.vs_ref.outputs || "") : "") },
    { key: "gpu", field: "gpu", head: "GPU", text: (r) => String(r.gpu || ""), gpus: true },
  ];

  // ------------------------------------------------------------------ the kernels and their points

  function subjectNow() {
    const LP = window.LaunchPanel;
    const s = LP && LP.subject ? LP.subject() : null;
    if (!s || (s.kind && s.kind !== "artifact") || !s.name || !s.fn) return null;
    // keyed by the kernel, whichever build of it the launch pane names: its working build's `_live` twin, or the kernel
    // itself under a look, so a look still shows the working copy's sweep (and says so)
    return { name: s.name, fn: s.fn, key: String(s.name).replace(/_live$/, "") + "|" + s.fn };
  }
  const looking = () => !!(window.KSubject && KSubject.looking && KSubject.looking());

  /** The kernels of the artifact on screen, as the function picker lists them, the one on screen among them. */
  function kernelsOf(sub) {
    const all = window.AppLive && AppLive.funcs ? AppLive.funcs() : [];
    return all.includes(sub.fn) ? all : [sub.fn];
  }

  // The plan read of each other kernel ticked, by "name|function": {plan, out, again, since}. The kernel on screen
  // reads its plan through the launch pane (LaunchPanel.plan). Another kernel's plan may change under the tab (an
  // agent, the Plan tab on that kernel), so it is read again when the tab shows, on each event the tab follows, and
  // after a sweep that ran other rows than the chips showed. One kernel's reads go out one at a time, so they land in
  // the order they were asked and no older reply replaces a newer one: a read asked while one is out (`again`) goes
  // out as soon as that one lands, and the kernel's plan counts as being read until the last of them has. `since` is
  // when that wait began, the start of its clock. While a read is out the plan it had stays shown, and a press that
  // depends on it waits (planHold). The serve evaluates each plan again before it runs, so a plan that moved since its
  // read can run other rows than the chips showed: the result says so (checkPage).
  const PLANS = new Map();
  function readPlan(sub, fn) {
    const key = sub.name + "|" + fn;
    if (!PLANS.has(key)) PLANS.set(key, { plan: null, out: false, again: false, since: null });
    const got = PLANS.get(key);
    if (got.out) { got.again = true; return; }
    got.out = true;
    got.again = false;
    if (got.since === null) got.since = KElapsed.now();
    Panes.op("plan", { name: sub.name, function: fn }).catch((e) => ({ ok: false, error: String(e) })).then((r) => {
      got.plan = r || { ok: false, error: "the serve did not answer" };
      got.out = false;
      if (got.again) readPlan(sub, fn);
      else got.since = null;
      if (shown()) paint();
    });
  }
  // The other kernels ticked read again.
  function rereadPlans(sub) {
    const kernels = kernelsOf(sub);
    for (const fn of tickedOf(sub)) if (fn !== sub.fn && kernels.includes(fn)) readPlan(sub, fn);
  }
  // A kernel's plan, as its newest read gave it. The plan of the kernel on screen is the launch pane's; a read of it
  // that failed reads as {ok: false, error} in the launch pane's words, until its next read goes out.
  function planOf(sub, fn) {
    const LP = window.LaunchPanel;
    if (fn !== sub.fn) {
      const got = PLANS.get(sub.name + "|" + fn);
      return got ? got.plan : null;
    }
    const plan = LP && LP.plan ? LP.plan() : null;
    const failed = !plan && LP && LP.planError && planReadSince(sub, fn) === null ? LP.planError() : null;
    return failed ? { ok: false, error: failed } : plan;
  }
  // When the tab began waiting for kernel `fn`'s plan read, or null when no read of it is out: the launch pane's own
  // start for the kernel on screen.
  function planReadSince(sub, fn) {
    if (fn !== sub.fn) {
      const got = PLANS.get(sub.name + "|" + fn);
      return got && got.out ? got.since : null;
    }
    const LP = window.LaunchPanel;
    const asked = LP && LP.planReadStartedAt ? LP.planReadStartedAt() : null;
    return num(asked) ? asked : null;
  }

  /** One kernel's points as its plan read gives them (serve/sweep_ops.py _kernel_points): {declared, dflt, generated,
   *  why}. declared: its [sweep]'s points, else its [shapes]; why, when the read gives no points: reading, unread (the
   *  read failed), broken (an evaluation the read carries failed), refused (runs refuse the plan, in `words`),
   *  unevaluated (a saved plan with no evaluation, or one that cannot be read) or none (no plan). An evaluation older
   *  than the plan's text still gives its points: the serve evaluates the plan again before it runs, and the result
   *  says when what ran is not what the tab showed. */
  function planPoints(plan) {
    const none = (why, words) => ({ declared: [], dflt: BASE_POINT, generated: {}, why, words });
    if (!plan) return none("reading");
    if (plan.ok === false) return none("unread", plan.error);
    // launchrules.js declares LaunchRules as a top-level const, which is never a property of window; a plain read
    // carries no evaluation, so only a plan the launch pane saved or evaluated can show as broken
    const LR = typeof LaunchRules !== "undefined" ? LaunchRules : null;
    if (LR && LR.planBroken(plan)) return none("broken");
    const refused = LR ? LR.planRefusal(plan) : "";
    if (refused) return none("refused", refused);
    const resolved = plan.resolved;
    if (!resolved || typeof resolved !== "object") return none(plan.exists ? "unevaluated" : "none");
    const names = (v) => (Array.isArray(v) ? v.filter((n) => typeof n === "string") : []);
    const sweep = resolved.sweep && typeof resolved.sweep === "object" ? resolved.sweep : {};
    const shapes = names(resolved.shapes);
    const declared = names(sweep.points).length ? names(sweep.points) : shapes;
    const dflt = typeof resolved.shape_name === "string" && resolved.shape_name ? resolved.shape_name : BASE_POINT;
    return { declared, dflt, generated: sweep.generated && typeof sweep.generated === "object" ? sweep.generated : {},
             why: "" };
  }
  // The points a kernel's own sweep runs: its declared points, or beside others its one default point when it declares
  // none.
  const ownPoints = (k, alone) => (k.declared.length || alone ? k.declared : [k.dflt]);

  /** The chips of the kernels ticked: {kernels: [{fn, ...planPoints}], alone, chips: [{name, dims}], why, blocked}.
   *  One kernel shows its declared points; beside others, a plan with none shows its one default point, and the chips
   *  are every kernel's points once, in kernel order. `blocked` is the first kernel whose points are not known, and
   *  `why` says why (or "none" when no kernel has a point). */
  function sweepPlan(sub) {
    const ticked = tickedOf(sub);
    const kernels = kernelsOf(sub).filter((fn) => ticked.has(fn))
      .map((fn) => Object.assign({ fn }, planPoints(planOf(sub, fn))));
    const alone = kernels.length === 1;
    const chips = [], seen = new Set();
    for (const k of kernels) {
      for (const name of (k.why ? k.declared : ownPoints(k, alone))) {
        if (seen.has(name)) continue;
        seen.add(name);
        chips.push({ name, dims: k.generated[name] || null });
      }
    }
    const blocked = kernels.find((k) => k.why) || null;
    return { kernels, alone, chips, why: blocked ? blocked.why : chips.length ? "" : "none", blocked };
  }

  /** The points switched on, or null when every chip is on: the request then names none, and each kernel runs its
   *  own plan's sweep. Named points are one list for every kernel (targetsOf says which of them each runs). */
  function wanted(sp, off) {
    const on = sp.chips.map((c) => c.name).filter((n) => !off.has(n));
    return on.length === sp.chips.length ? null : on;
  }

  /** The rows a sweep runs, in the reply's order: [{fn, point}] (serve/sweep_ops.py _kernel_points). With no points
   *  named each kernel runs its own sweep; with points named a kernel swept alone runs them, and one beside others
   *  those of them its own sweep names, in order, which can be none. */
  function targetsOf(sp, off) {
    const want = wanted(sp, off);
    const out = [];
    // a kernel whose points are not known runs nothing the tab could name (and Run sweep waits for it)
    for (const k of sp.kernels.filter((x) => !x.why)) {
      const own = ownPoints(k, sp.alone);
      const points = want === null ? own : sp.alone ? want : want.filter((p) => own.includes(p));
      for (const point of points) out.push({ fn: k.fn, point });
    }
    return out;
  }

  // "a and b", "a, b and c"
  const andList = (xs) => (xs.length < 2 ? xs.join("") : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1]);

  /** Why a press with a point switched off, of two or more kernels, waits for a kernel's plan, or "" when none does:
   *  {reading: fn, startedAt} while a read of its plan is out, or words when its read says the evaluation is older
   *  than the plan's text. Either way the tab cannot know that kernel's points, so it cannot know which of the names
   *  it sends that kernel runs, or whether any sweep still names them. With every chip on no points are sent, and
   *  nothing waits. */
  function planHold(sub, sp, off) {
    if (sp.alone || wanted(sp, off) === null) return "";
    for (const k of sp.kernels) {
      const since = planReadSince(sub, k.fn);
      if (since !== null) return { reading: k.fn, startedAt: since };
    }
    const stale = sp.kernels.find((k) => !!(planOf(sub, k.fn) || {}).resolved_stale);
    if (!stale) return "";
    const kn = kernelText(stale.fn);
    return `Switching a point off needs the plan of ${kn} evaluated again: its text changed after its points were ` +
      `worked out (open the Plan tab on ${kn}). Switch every point on, or sweep ${kn} alone.`;
  }

  // ------------------------------------------------------------------ state

  // The sweep of each kernel on screen, by subject key: {req, cancelId, built, points, startedAt, busy, reply, rows,
  // total, error, pages, paging, pageError, reference, judging, selected}, and for a sweep opened from the list of
  // earlier sweeps also {entry (its line of the list), opening (its first page is out)}, and once another stored sweep
  // is picked to take the reference from, foreign {sweepId, entry, rows, row, error, startedAt}. `startedAt` is the
  // press (or the pick), the start of the "Sweeping" (or "Opening") wait's clock. `pages` is the sweep's own
  // Panes.latest() for its page and re-judge reads, so one kernel's read never aborts another's. `reference` is the
  // reference block of the rows shown ({function, point, time_us, state}, and the other sweep's own fields when it is
  // a row of another, or null), `judging` the row a re-judge is out for ({function, point, startedAt, entry}, startedAt
  // its press, entry the other sweep's line of the list), and `selected` the id of the row picked in the table or the
  // grid.
  const SWEEPS = new Map();
  // The points switched off, the kernels ticked, the "Reference" pick ({function, point} or null) and the "Compare
  // with" pick ("" for none, "original", "ref" or a saved state's id), by subject key.
  const OFF = new Map();
  const TICKED = new Map();
  const REFERENCE = new Map();
  const COMPARE = new Map();
  // A one-line note under the form, by subject key: why the last press sent nothing.
  const NOTE = new Map();
  // The table's sort: a column key and a direction (1 up, -1 down); no key keeps the reply's order.
  const SORT = { key: "", dir: 1 };
  // The result's view: "table", "grid" (offered only when two or more axes vary) or "chart" (offered when an axis
  // besides the kernel varies), and the axis the chart plots time against ("" for the reply's first).
  let VIEW = "table";
  let CHART_AXIS = "";
  let INFLIGHT = null;            // the subject key of the sweep out, or null
  // The wait for the plan of the kernel on screen, which the launch pane reads: {key, startedAt}, from when the
  // launch pane asked for it (or when the tab first found it unread), so a repaint never restarts its clock.
  let PLAN_READ = null;

  function offFor(key) {
    if (!OFF.has(key)) OFF.set(key, new Set());
    return OFF.get(key);
  }
  function tickedOf(sub) {
    if (!TICKED.has(sub.key)) TICKED.set(sub.key, new Set([sub.fn]));
    return TICKED.get(sub.key);
  }
  const rowId = (fn, point) => JSON.stringify([fn, point]);
  // Whether the reference of the rows shown is a row of another stored sweep (the reply's reference block names that
  // sweep), and whether row `r` is the reference, which only a row of the sweep itself can be.
  const foreignRef = (sweep) => !!sweep.reference && !!sweep.reference.sweep_id &&
    sweep.reference.sweep_id !== (sweep.reply && sweep.reply.sweep_id);
  const isReference = (sweep, r) => !!sweep.reference && !foreignRef(sweep) &&
    r.function === sweep.reference.function && r.point === sweep.reference.point;

  // ------------------------------------------------------------------ earlier sweeps
  //
  // The serve keeps each artifact's sweeps (its newest 200, of all its kernels together) under the exact name a sweep
  // was sent with: the launch pane's `sub.name`, which is the working build's `_live` twin, or the kernel's own name
  // under a look. So every list, open and judging below goes out under a name it is given, never one worked out from
  // the kernel: the "Earlier sweeps" picker lists under `sub.name` (where Run sweep stores), a sweep on screen keeps
  // the name it was stored under (`sweep.req.name`), and the tab remembers the last sweep it showed of each kernel as
  // {name, sweep_id}, so a reload opens it again under that name, whatever the kernel's name is then.

  // The list of earlier sweeps under each name: {name, sweeps, next, cap, count, overCap, capped, prunes, read (a read
  // has landed), loading, error (why the last read failed, in the serve's words), note (the tab's own line about the
  // last read), reads (its own Panes.latest(), so a newer read drops an older one)}.
  const LISTS = new Map();
  // The kernels (subject keys) whose remembered sweep is settled since the page loaded (opened, forgotten, or none
  // remembered), and those whose reopen is out.
  const REOPENED = new Set();
  const REOPENING = new Set();

  function listOf(name) {
    if (!LISTS.has(name))
      LISTS.set(name, { name, sweeps: [], next: null, cap: null, count: null, overCap: false, capped: null,
                        prunes: false, read: false, loading: false, error: "", note: "", reads: Panes.latest() });
    return LISTS.get(name);
  }
  const listRead = (name, limit, before, signal) => Panes.op("sweep_list",
    Object.assign({ name, limit }, before ? { before } : {}), signal ? { signal } : undefined)
    .catch((e) => ({ ok: false, error: String((e && e.message) || e) }));

  /** Read the list under `name` again from the newest, or (`more`) its next page after the ones listed. A failed read
   *  keeps the lines already listed and says why, with Try again; a next page whose cursor is gone (an older sweep
   *  removed meanwhile) reads the list again from the newest and says so in the tab's own words, until the next read
   *  of the list that lands (`keepNote`: the read again that the note is about). */
  async function loadList(name, more, keepNote) {
    const list = listOf(name);
    const ticket = list.reads.begin();
    list.loading = true;
    if (more) list.note = "";
    if (shown()) paint();
    const r = await listRead(name, LIST_PAGE, more ? list.next : null, ticket.signal);
    if (!ticket.live()) return;
    list.loading = false;
    if (r && r.ok === true && Array.isArray(r.sweeps)) {
      list.sweeps = more ? list.sweeps.concat(r.sweeps) : r.sweeps;
      Object.assign(list, { next: r.next || null, cap: r.cap, count: num(r.count) ? r.count : null,
                            overCap: r.over_cap === true, capped: typeof r.capped === "boolean" ? r.capped : null,
                            prunes: r.prunes === true, read: true, error: "" });
      if (!keepNote) list.note = "";
    } else if (more && r && r.code === "sweep_not_found") {
      list.note = "The list changed while it was read, so it was read again from the newest.";
      loadList(name, false, true);
      return;
    } else {
      list.error = (r && r.error) || "the serve did not answer";
      list.refused = Panes.preview() && KPreview.refused(r);     // a visitor's preview holds no such list
    }
    if (shown()) paint();
  }

  /** Stored sweep `id`'s line of the list under `name` -> the entry, null when that list no longer holds it, or
   *  undefined when the list could not be read. It pages the whole list when the sweep is not among the lines read. */
  async function entryOf(name, id) {
    const known = listOf(name).sweeps.find((e) => e.sweep_id === id);
    if (known) return known;
    let before = null;
    for (;;) {
      const r = await listRead(name, LIST_MAX, before);
      if (!r || r.ok !== true || !Array.isArray(r.sweeps)) return undefined;
      const e = r.sweeps.find((x) => x.sweep_id === id);
      if (e) return e;
      if (!r.next) return null;
      before = r.next;
    }
  }

  // The last sweep the tab showed of each kernel, {name, sweep_id}, kept in the browser (Panes.lsGet and lsSet never
  // throw; a private window keeps nothing, and the tab then opens none). A bare sweep id, as the tab kept it before it
  // kept the name, reads as stored under the kernel's name now; the reopen then keeps it in the new form or forgets
  // it, as for any other.
  const lastKey = (sub) => (window.Panes && Panes.lsKey ? Panes.lsKey("sweep-last:" + sub.key) : "");
  function lastShown(sub) {
    try {
      const v = lastKey(sub) && Panes.lsGet ? Panes.lsGet(lastKey(sub), null) : null;
      if (typeof v === "string" && v) return { name: sub.name, sweep_id: v };
      return v && typeof v.name === "string" && typeof v.sweep_id === "string" ? v : null;
    } catch (e) { return null; }
  }
  function rememberShown(sub, name, id) {
    try { if (lastKey(sub) && Panes.lsSet) Panes.lsSet(lastKey(sub), { name, sweep_id: id }); }
    catch (e) { /* kept nowhere */ }
  }
  // Forget the sweep remembered for the kernel, when it is sweep `id` under `name`: the serve said it is gone.
  function forgetShown(sub, name, id) {
    const last = lastShown(sub);
    if (last && last.name === name && last.sweep_id === id) rememberShown(sub, null, null);
  }

  /** Open stored sweep `id` under `name`: its first page of rows through `sweep_get`, shown as a fresh sweep's are,
   *  Use as reference and Show more included. `reopen`: the tab opens the sweep it showed last of the kernel. A sweep
   *  the serve says is gone (no longer in the list under its name, or sweep_get's sweep_not_found) is forgotten, with
   *  one line saying so. -> "retry" when the list or the sweep's rows could not be read (the serve unreachable, a
   *  503), so a reopen keeps it remembered and is tried again later. */
  async function openSweep(sub, name, id, reopen) {
    if (INFLIGHT === sub.key) return "";
    const sweep = { req: { name }, entry: null, opening: true, built: null, points: 0, shown: null, moved: false,
                    startedAt: KElapsed.now(), busy: false, reply: null, rows: [], error: null, pages: Panes.latest(),
                    paging: false, pageError: "", reference: null, judging: null, selected: "" };
    SWEEPS.set(sub.key, sweep);
    NOTE.delete(sub.key);
    SORT.key = "";
    paint();
    const mine = () => SWEEPS.get(sub.key) === sweep;
    const gone = () => {
      SWEEPS.delete(sub.key);
      forgetShown(sub, name, id);
      NOTE.set(sub.key, reopen ? "The sweep this tab showed last is no longer stored." : "That sweep is no longer stored.");
      loadList(name);
      paint();
      return "";
    };
    const entry = await entryOf(name, id);
    if (!mine()) return "";
    if (entry === null) return gone();
    if (!entry || entry.unreadable) {
      SWEEPS.delete(sub.key);
      NOTE.set(sub.key, entry ? "The sweep this tab showed last cannot be read."
        : reopen ? "The list of earlier sweeps could not be read, so the sweep this tab showed last was not opened."
          : "The list of earlier sweeps could not be read, so the sweep was not opened.");
      paint();
      return entry ? "" : "retry";
    }
    const fns = Array.isArray(entry.functions) ? entry.functions : [];
    sweep.entry = entry;
    sweep.points = num(entry.points) ? entry.points : 0;
    sweep.req = fns.length > 1 ? { name, functions: fns.slice() } : { name, function: fns[0] };
    const ticket = sweep.pages.begin();
    const page = await Panes.op("sweep_get", { name, sweep_id: id, offset: 0, limit: ROWS_PER_PAGE },
                                { signal: ticket.signal }).catch((e) => ({ ok: false, error: String(e) }));
    if (!ticket.live() || !mine()) return "";
    sweep.opening = false;
    if (page && page.code === "sweep_not_found") return gone();
    if (reopen && !pageOk(page)) {
      SWEEPS.delete(sub.key);
      NOTE.set(sub.key, "The sweep this tab showed last could not be read (" +
        String((page && page.error) || "the serve did not answer").replace(/[.\s]+$/, "") +
        "), so it is opened again when the tab shows.");
      paint();
      return "retry";
    }
    if (pageOk(page)) {
      // what sweep_get leaves out of a stored sweep's page, the list's line carries: its compare, its GPU, its patch
      sweep.reply = Object.assign({}, page, { compare: entry.compare, gpu_type: entry.gpu_type,
                                              patch_id: entry.patch_id });
      sweep.rows = page.rows.slice();
      sweep.reference = page.reference || null;
      rememberShown(sub, name, id);
      // the list the "Reference from an earlier sweep" pick offers is the one under this sweep's own name
      if (name !== sub.name && !listOf(name).read) loadList(name);
    } else {
      sweep.error = page || { ok: false, error: "the serve did not answer" };
    }
    paint();
    return "";
  }

  // Open the sweep this tab showed last of the kernel on screen, under the name it was stored under, unless a sweep
  // is on screen already. It is tried again (when the launch pane is ready, when the tab shows, and when the kernel on
  // screen changes) until it has opened or been forgotten, so a read that failed does not spend it.
  async function reopenLast(sub) {
    if (REOPENED.has(sub.key) || REOPENING.has(sub.key)) return;
    const last = lastShown(sub);
    if (!last || SWEEPS.has(sub.key)) { REOPENED.add(sub.key); return; }
    REOPENING.add(sub.key);
    const outcome = await openSweep(sub, last.name, last.sweep_id, true);
    REOPENING.delete(sub.key);
    if (outcome !== "retry") REOPENED.add(sub.key);
  }

  // The one line beside Run sweep about the cap, from the list's own fields alone: a folder past the cap that the cap
  // does not manage (`capped: false`) is one from before it, which keeps every record; `prunes` says the next sweep
  // removes the oldest; otherwise nothing is said.
  function capWords(list) {
    if (!list.read || !num(list.cap)) return "";
    const cap = list.cap, count = num(list.count) ? list.count.toLocaleString("en-US") : "more";
    if (list.overCap && list.capped === false)
      return `This artifact holds ${count} saved sweeps, more than the ${cap} kept; new sweeps remove none of them ` +
        `until it holds ${cap} or fewer.`;
    if (list.prunes && list.overCap)
      return `This artifact holds ${count} saved sweeps, more than the ${cap} kept per artifact (all its kernels ` +
        `together); the next sweep removes the oldest down to ${cap}.`;
    if (list.prunes)
      return `The newest ${cap} sweeps are kept per artifact (all its kernels together); the next sweep removes the ` +
        "oldest.";
    return "";
  }

  // The "Earlier sweeps" picker: the list under the name Run sweep stores with, the sweep on screen marked when it is
  // one of them.
  function historyHtml(sub, sweep) {
    const current = sweep && sweep.reply && sweep.req.name === sub.name ? sweep.reply.sweep_id : "";
    return KSweepList.pickerHtml({ list: listOf(sub.name), current, busy: !!INFLIGHT, kernelText });
  }

  /** The SASS patch on top of the kernel's stack (0 for none): a sweep measures it, as a run and a bench pair do. */
  function activePatch(sub) {
    const kb = window.SassEdit && SassEdit.ktimeBlocks ? SassEdit.ktimeBlocks() : null;
    return kb && kb.name === sub.name && Number.isInteger(kb.top) && kb.top > 0 ? kb.top : 0;
  }
  // An inline SASS build's original is its marker build, which never runs (launchrules.js compareWhyNot).
  const markerBase = () => !!(window.SassEdit && SassEdit.markerTwinBase && SassEdit.markerTwinBase());

  /** The builds a sweep can compare with: [{value, label}], none first. "original" is the build under the SASS
   *  patch, "ref" the pinned reference, "stated" the source's else reference, any other value a saved state's id. */
  function compareChoices(sub) {
    const B = window.KBenchPair;
    const RC = window.RefCompare;
    const out = [{ value: "", label: "none" }];
    if (activePatch(sub) && !markerBase()) out.push({ value: "original", label: "the original build" });
    const ref = B && B.pinnedRef ? B.pinnedRef() : null;
    if (ref) out.push({ value: "ref", label: "the reference · " + ref.face });
    const stated = sub && RC && RC.statedOf ? RC.statedOf(sub.name) : null;
    const states = !!(sub && RC && ((RC.statesRef && RC.statesRef(sub.name)) ||
      (RC.coverageOf && ["else", "ref_blocks"].includes((RC.coverageOf(sub.name) || {}).state))));
    // the pin is the reference the source states now, never an earlier build of it pinned by hand (refcompare.js)
    const refIsStated = !!(ref && ((stated && ref.version_id === stated.version_id) ||
      (sub && RC && RC.pinIsStated && RC.pinIsStated(sub.name))));
    if (states && !refIsStated) out.push({ value: "stated", label: "this source's reference (else)" });
    const saved = B && B.savedStates ? B.savedStates() : [];
    for (const v of saved) out.push({ value: v.id, label: "saved state " + (B.stateLabel ? B.stateLabel(v) : v.id) });
    return out;
  }

  // Why a kernel's points are not known, as the words after "Run sweep needs" (null while its plan is read).
  function blockedWords(k, alone) {
    const whose = alone ? "the launch plan" : `the plan of ${kernelText(k.fn)}`;
    const open = `open the Plan tab on ${kernelText(k.fn)}`;
    if (k.why === "reading") return null;
    if (k.why === "unread") return `${whose} read (${k.words || "the serve did not answer"})`;
    if (k.why === "broken") return `${whose} to evaluate (${open} to fix it)`;
    if (k.why === "refused") return `${whose} to run: ${k.words}`;
    if (k.why === "unevaluated") return `${whose} evaluated: its points show once it is (${open})`;
    return `a launch plan for ${kernelText(k.fn)} with sweep points (${open})`;
  }

  // The launch pane's run-gate state (launchrun.js stateFor) a sweep keeps when the kernel on screen is not ticked:
  // the subject, the GPU and the build. Every other gate (its plan, its reference twin's plan, an import's captured
  // launch) is about that kernel alone, and the import gates go per kernel ticked (importWhy).
  const GATES_OF_EVERY_SWEEP = new Set(["subject", "noKernel", "look", "cpuOnly", "gpu", "gpuWhy", "compileErr"]);
  // The gate state's keys the tab clears, read once: stateFor builds the same keys every time.
  let CLEARED = null;
  function runBlocked(sub, sp) {
    const LP = window.LaunchPanel;
    if (!LP || !LP.blocked) return "";
    if (sp.kernels.some((k) => k.fn === sub.fn) || !LP.gateState) return LP.blocked("run") || "";
    if (!CLEARED) {
      CLEARED = {};
      for (const key of Object.keys(LP.gateState())) if (!GATES_OF_EVERY_SWEEP.has(key)) CLEARED[key] = undefined;
    }
    return LP.blocked("run", false, CLEARED) || "";
  }

  const needs = (what) => "Run sweep needs " + String(what).replace(/[.\s]+$/, "") + ".";

  // What an imported artifact's sweep needs, as the sentence Run sweep shows, in the launch pane's words
  // (launchrules.js blockedFor): a server whose Run replays a captured launch, and for each kernel ticked a launch of
  // this build and a plan that is not stale. Beside other kernels the sentence says which kernel the need is for.
  function importWhy(sub, sp) {
    const LP = window.LaunchPanel, KI = window.KImport;
    if (!LP || !LP.imported || !LP.imported() || !KI) return "";
    // a sweep exports each point as Run does, so it replays what Run replays
    if (!(KI.verbs ? KI.verbs() : []).includes("run"))
      return needs("a server that runs imported kernels: this one replays no captured launch for Run, so none for a " +
                   "sweep");
    const forKernel = (words, fn) => (sp.kernels.length < 2 ? needs(words)
      : `Run sweep needs, for ${kernelText(fn)}, ${String(words).replace(/[.\s]+$/, "")}.`);
    for (const k of sp.kernels) {
      if (KI.canRun && !KI.canRun(k.fn)) return forKernel(KI.need(k.fn) || "a captured launch of this build", k.fn);
      const plan = planOf(sub, k.fn), stale = plan && plan.import && plan.import.stale;
      if (stale && stale.code) return forKernel("a fresh plan — " + stale.why + "; " + stale.fix, k.fn);
    }
    return "";
  }

  /** Why no sweep can start now: a sentence, {reading: fn, startedAt} while it waits for a read of that kernel's
   *  plan, or "" when one can start. */
  function startWhy(sub, sp, targets) {
    if (!sub) return needs("a kernel picked in the viewer");
    if (looking()) return needs("your working copy on screen (a look measures nothing)");
    if (INFLIGHT) return needs("the sweep in flight to finish");
    const LP = window.LaunchPanel;
    // the launch row's own work (a run out, a build, an inline SASS apply), in the words that row shows
    const word = LP && LP.busyWord ? LP.busyWord() : "";
    if (word) return "Run sweep waits: still " + word + ".";
    // the SASS pane's work too (a reschedule, an inline SASS run): the patch it replaces is the one a sweep measures
    if (window.SassEdit && SassEdit.isBusy && SassEdit.isBusy()) return needs("the SASS pane's work to finish");
    // Your Modal GPU runs only the steps this server relays to it, and a sweep is not one of them
    if (window.KboxLink && KboxLink.view && KboxLink.view().on)
      return needs("the " + KboxLink.INCLUDED_GPU + ": a sweep does not run on your Modal GPU");
    const gpu = LP && LP.gpuRefusal ? LP.gpuRefusal() : "";
    if (gpu) return needs(gpu);
    const blocked = runBlocked(sub, sp);
    if (blocked) return needs(blocked);
    const imported = importWhy(sub, sp);
    if (imported) return imported;
    if (!sp.kernels.length) return needs("at least one kernel ticked");
    if (sp.blocked) {
      const words = blockedWords(sp.blocked, sp.alone);
      if (words) return needs(words);
      const since = planReadSince(sub, sp.blocked.fn);
      return since === null ? `Run sweep waits for the plan of ${kernelText(sp.blocked.fn)}.`
        : { reading: sp.blocked.fn, startedAt: since };
    }
    if (sp.alone && !sp.chips.length) return needs(`sweep points in the plan of ${kernelText(sp.kernels[0].fn)} ` +
      "([shapes.<name>] tables or a [sweep] table)");
    if (!targets.length) return needs("at least one point switched on");
    if (targets.length > ROWS_PER_SWEEP)
      return needs(`at most ${ROWS_PER_SWEEP} rows over the kernels ticked, and these points run ` +
                   `${targets.length}: switch some off`);
    return planHold(sub, sp, offFor(sub.key));
  }
  // Why no sweep can start, as the HTML beside Run sweep: a wait on a plan read shows its clock.
  const whyHtml = (why) => (typeof why === "string" ? esc(why)
    : KElapsed.wait("Run sweep waits: reading the plan of " + esc(kernelText(why.reading)) + "…", why.startedAt));

  // ------------------------------------------------------------------ the request

  /** The GPU type a run of the kernel on screen asks for (sassedit.js runRequestBody), or null when a plan of the
   *  kernels swept pins one, as a run leaves it to the plan then. */
  function runGpuType(sub, sp) {
    // any kernel's plan that pins one: the sweep leaves it to the plans
    const pins = (k) => { const plan = planOf(sub, k.fn); return !!(plan && plan.resolved && plan.resolved.gpu_type); };
    if (sp.kernels.some(pins)) return null;
    return (window.SassEdit && SassEdit.runGpuType && SassEdit.runGpuType()) || null;
  }

  /** The `sweep` body: name, the kernel or kernels, timed, the SASS patch on screen, the GPU type a run would ask for,
   *  and what is picked. {name, kernels, points (null: every chip on), reference ({function, point} or null), compare
   *  ("" none, "original", "ref" or a saved state's id), patch, gpu}. */
  function sweepRequest(o) {
    // timed, as the Time verb times a point: an untimed sweep has no time to show
    const req = { name: o.name, bench: true, limit: ROWS_PER_PAGE };
    if (o.kernels.length === 1) req.function = o.kernels[0];
    else req.functions = o.kernels.slice();
    if (o.patch > 0) req.patch_id = o.patch;
    if (o.gpu) req.gpu_type = o.gpu;
    if (o.points) req.points = o.points.slice();
    if (o.reference) req.reference = { function: o.reference.function, point: o.reference.point };
    if (o.compare) req.compare = true;
    if (o.compare && o.compare !== "original") req.ref = o.compare;
    return req;
  }

  // Run sweep. A build that is not whole builds first, as a GPU press does (LaunchPanel.ensureBuilt), and the sweep
  // then reads the subject, plan, picks and patch of the build that landed.
  async function run() {
    const sub = subjectNow();
    if (sub && window.LaunchPanel && LaunchPanel.ensureBuilt) {
      const sp = sweepPlan(sub);
      if (!startWhy(sub, sp, targetsOf(sp, offFor(sub.key)))) {
        // the build's reload reads the kernels' plans again: the sweep waits for those reads, as the press would
        const notBuilt = await LaunchPanel.ensureBuilt(async () =>
          (await LaunchRules.waitFor(() => !readingPlans(), 60000)) ? "" : "the plans to be read again after the build");
        // under the kernel it was pressed on, even after a switch; its key holds no `_live`, so a fork keeps it
        if (notBuilt) { NOTE.set(sub.key, needs(notBuilt)); paint(); return null; }
      }
    }
    return sweepNow();
  }
  // Whether the kernel on screen still waits for a plan read before a sweep can start (startWhy's {reading}).
  function readingPlans() {
    const s = subjectNow();
    if (!s) return false;
    const sp = sweepPlan(s);
    const why = startWhy(s, sp, targetsOf(sp, offFor(s.key)));
    return !!why && typeof why === "object" && !!why.reading;
  }
  async function sweepNow() {
    const sub = subjectNow();
    if (!sub) { paint(); return null; }
    const sp = sweepPlan(sub);
    const off = offFor(sub.key);
    const targets = targetsOf(sp, off);
    // a press the gate refuses repaints, so the button and its reason show what holds it
    if (startWhy(sub, sp, targets)) { paint(); return null; }
    const LP = window.LaunchPanel, OP = window.OutputPane;
    const pick = COMPARE.get(sub.key) || "";
    const ref = REFERENCE.get(sub.key) || null;
    // a pick that is no longer on offer (the reference build unpinned, a state gone, the reference row's point
    // switched off): never a sweep without it in its place, so what runs is what the tab shows
    if (pick && !compareChoices(sub).some((c) => c.value === pick)) {
      COMPARE.set(sub.key, "");
      NOTE.set(sub.key, "The build picked to compare with is no longer offered: pick again, then run.");
      paint();
      return null;
    }
    if (ref && !targets.some((t) => t.fn === ref.function && t.point === ref.point)) {
      REFERENCE.set(sub.key, null);
      NOTE.set(sub.key, "The reference row picked is no longer one this sweep runs: pick again, then run.");
      paint();
      return null;
    }
    NOTE.delete(sub.key);
    const patch = activePatch(sub);
    const req = sweepRequest({ name: sub.name, kernels: sp.kernels.map((k) => k.fn), points: wanted(sp, off),
                               reference: ref, compare: pick, patch, gpu: runGpuType(sub, sp) });
    const cancelId = LaunchRules.newCancelId();
    // the build it measures, to say so once the build on screen is another (resultHtml)
    const built = { identity: window.AppLive && AppLive.buildIdentity ? AppLive.buildIdentity() : null, patch };
    // `shown`: the rows the tab showed at the press, to say when what ran is not that
    const sweep = { req, cancelId, built, points: targets.length, shown: targets, moved: false,
                    startedAt: KElapsed.now(), busy: true, reply: null, rows: [], error: null, pages: Panes.latest(),
                    paging: false, pageError: "", reference: null, judging: null, selected: "" };
    SWEEPS.set(sub.key, sweep);
    INFLIGHT = sub.key;
    SORT.key = "";
    // the launch pane's verbs wait while the sweep holds the GPU, as they wait for each other
    const release = LP && LP.holdBusy ? LP.holdBusy("sweeping") : null;
    const spin = OP && OP.showBusy ? OP.showBusy(esc("sweeping " + plural(targets.length, "point")) + "&hellip;",
                                                 { op: "sweep", cancelId, startedAt: sweep.startedAt }) : null;
    paint();
    let reply;
    try {
      reply = await Panes.op("sweep", Object.assign({}, req, { cancel_id: cancelId }));
    } catch (e) {
      reply = { ok: false, error: String((e && e.message) || e) };
    } finally {
      INFLIGHT = null;
      if (release) release();
    }
    sweep.busy = false;
    if (reply && reply.ok === true) {
      sweep.reply = reply;
      sweep.rows = Array.isArray(reply.rows) ? reply.rows.slice() : [];
      sweep.reference = reply.reference || null;
      checkPage(sub, sweep, sweep.rows, 0, reply.rows_total);
      // the sweep is stored: a reload opens it again, and the list of earlier sweeps lists it
      if (reply.sweep_id) rememberShown(sub, req.name, reply.sweep_id);
      loadList(req.name);
    } else {
      sweep.error = reply || { ok: false, error: "the serve did not answer" };
      // a refusal of a plan: the plans as they are now
      if (PLAN_CODES.has(sweep.error.code)) readPlansAgain(sub, sweep);
    }
    if (spin != null && OP && OP.clearBusy) OP.clearBusy(verdictHtml(sweep), spin);
    paint();
    return reply;
  }

  /** A page of the reply's rows, from `offset`, of `total` in all, against the rows the tab showed at the press. The
   *  first page that is not those rows, one for one in order, marks the sweep `moved`: a plan that moved since its
   *  read ran other rows than the chips showed, so the result says so and the plans are read again. */
  function checkPage(sub, sweep, rows, offset, total) {
    // a sweep opened from the list ran long ago: the chips of now say nothing about it
    if (sweep.moved || !sweep.shown) return;
    const shown = sweep.shown;
    const same = total === shown.length && rows.every((r, i) => {
      const t = shown[offset + i];
      return !!t && r.function === t.fn && r.point === t.point;
    });
    if (same) return;
    sweep.moved = true;
    readPlansAgain(sub, sweep);
  }
  // The plans of the kernels a sweep named read again: the others' by the tab, and the one on screen's by the launch
  // pane.
  function readPlansAgain(sub, sweep) {
    rereadPlans(sub);
    const LP = window.LaunchPanel;
    if (LP && LP.refresh && [].concat(sweep.req.functions || sweep.req.function).includes(sub.fn)) LP.refresh();
  }

  function cancel(btn) {
    const LP = window.LaunchPanel;
    if (LP && LP.cancelChain) LP.cancelChain(btn);
  }

  /** One `sweep_get` page of the sweep on screen (`body` adds offset and reference), or null when a newer read
   *  superseded it, so a late page never paints. The sweep stays `paging` until `landed` ends the read. */
  async function readPage(sweep, body) {
    const ticket = sweep.pages.begin();
    sweep.paging = true; sweep.pageError = "";
    paint();
    const page = await Panes.op("sweep_get", Object.assign({ name: sweep.req.name, sweep_id: sweep.reply.sweep_id },
                                                           body, { limit: ROWS_PER_PAGE }),
                                { signal: ticket.signal }).catch((e) => ({ ok: false, error: String(e) }));
    return ticket.live() ? page : null;
  }
  const pageOk = (page) => !!page && page.ok === true && Array.isArray(page.rows);
  // The read ends: `fold()` takes what landed, or a refusal leaves the rows shown and says why.
  function landed(sweep, page, fold) {
    sweep.paging = false; sweep.judging = null;
    if (pageOk(page)) fold();
    else sweep.pageError = (page && page.error) || "the serve did not answer";
    paint();
  }
  const sweepOnScreen = () => {
    const sub = subjectNow();
    const sweep = sub ? SWEEPS.get(sub.key) : null;
    return sweep && sweep.reply && sweep.reply.sweep_id && !sweep.paging ? sweep : null;
  };

  async function showMore() {
    const sub = subjectNow(), sweep = sweepOnScreen();
    if (!sweep) return;
    // the next page judged against the same reference row, of this sweep or of another, as sweep_get's own `next` asks
    const ref = sweep.reference;
    const page = await readPage(sweep, Object.assign({ offset: sweep.rows.length },
                                ref ? { reference: referenceOf(ref.function, ref.point, foreignRef(sweep)
                                  ? ref.sweep_id : "") } : {}));
    if (!page) return;
    landed(sweep, page, () => {
      checkPage(sub, sweep, page.rows, sweep.rows.length, page.rows_total);
      sweep.rows = sweep.rows.concat(page.rows);
      sweep.total = page.rows_total;
    });
  }

  // A sweep_get reference: a row of this sweep, or with `sweepId` a row of that other stored sweep.
  const referenceOf = (fn, point, sweepId) => (sweepId ? { sweep_id: sweepId, function: fn, point }
    : { function: fn, point });

  /** Every stored row judged against row `id` ([function, point]) from the record, with no GPU run: a row of this
   *  sweep, or with `other` ({sweepId, entry}) a row of that other stored sweep. As many rows as are on screen come
   *  back in their place, page by page, so a row picked from a later page stays shown. */
  async function useAsReference(id, other) {
    const sub = subjectNow(), sweep = sweepOnScreen();
    if (!sweep) return;
    const [fn, point] = JSON.parse(id);
    const reference = referenceOf(fn, point, other ? other.sweepId : ""), want = sweep.rows.length;
    sweep.judging = { function: fn, point, startedAt: KElapsed.now(), entry: other ? other.entry : null };
    let rows = [], page;
    do {
      page = await readPage(sweep, { offset: rows.length, reference });
      if (!page) return;
      if (!pageOk(page)) break;
      rows = rows.concat(page.rows);
    } while (page.rows.length && rows.length < want && rows.length < page.rows_total);
    landed(sweep, page, () => {
      sweep.rows = rows;
      sweep.total = page.rows_total;
      sweep.reference = page.reference || null;
      sweep.selected = other ? "" : id;
    });
    // a judging against another sweep that the serve refused says why beside the pick, where it was asked; a sweep
    // no longer stored also reads the list of earlier sweeps as it is now
    if (other && !pageOk(page) && sweep.foreign) {
      sweep.foreign.error = sweep.pageError;
      sweep.pageError = "";
      if (page && page.code === "sweep_not_found") loadList(sweep.req.name);
      paint();
    }
  }

  // ------------------------------------------------------------------ a reference from an earlier sweep

  // The words that name another stored sweep, from the reply's reference block or the list's line of that sweep:
  // when it ran (the list may know no time for it), its build, and its GPU.
  const otherSweepWords = (o) => (o.t == null ? "a sweep of unknown time" : "the sweep of " +
    KSweepList.whenWords(o.t)) + [KSweepList.buildWords(o), o.gpu_type].filter(Boolean).map((w) => " · " + w).join("");

  /** Pick stored sweep `sweepId` to take the reference row from, and read its rows for the row picker, every page of
   *  them. The row picked first is the one of the same kernel and point as the reference of the rows shown, else
   *  that sweep's own reference, else its first row. */
  async function pickForeign(sweep, sweepId) {
    if (!sweepId) { sweep.foreign = null; paint(); return; }
    const entry = listOf(sweep.req.name).sweeps.find((e) => e.sweep_id === sweepId) || null;
    const f = { sweepId, entry, rows: null, row: "", error: "", startedAt: KElapsed.now() };
    sweep.foreign = f;
    paint();
    let rows = [], page;
    do {
      page = await Panes.op("sweep_get", { name: sweep.req.name, sweep_id: sweepId, offset: rows.length,
                                           limit: ROWS_PER_PAGE }).catch((e) => ({ ok: false, error: String(e) }));
      if (sweep.foreign !== f) return;
      if (!pageOk(page)) break;
      rows = rows.concat(page.rows);
    } while (page.rows.length && rows.length < page.rows_total);
    if (!pageOk(page)) {
      f.error = (page && page.error) || "the serve did not answer";
      if (page && page.code === "sweep_not_found") loadList(sweep.req.name);
    } else {
      const has = (o) => !!o && rows.some((r) => r.function === o.function && r.point === o.point);
      const first = [sweep.reference, page.reference, rows[0]].find(has);
      f.rows = rows;
      f.row = first ? rowId(first.function, first.point) : "";
    }
    paint();
  }

  /** "Reference from an earlier sweep": the other stored sweeps under this sweep's own name, then the rows of the one
   *  picked, and Use as reference, which judges every row shown against that row. Only for a stored sweep. The sweep
   *  picked stays offered, picked, even once the list read again no longer holds it among the lines it loaded, so the
   *  pick never reads "none" while a sweep is picked. The line about builds under another name shows by the pick
   *  while it is in use, or when it has nothing to offer. When the sweep is stored under another name than the one
   *  on screen (the `_live` twin, under a look), its list is not the Earlier sweeps picker's, so the pick carries
   *  that list's own Show more, note and failed read with Try again. */
  function foreignHtml(sweep, sub) {
    if (!sweep.reply || !sweep.reply.sweep_id) return "";
    const list = listOf(sweep.req.name), f = sweep.foreign;
    const off = sweep.paging || !!INFLIGHT;
    const reads = sweep.req.name !== sub.name
      ? KSweepList.readsHtml(list, { more: "swForeignMore", again: "swForeignAgain" }, off) : "";
    if (!list.read && !f)
      return reads ? `<div class="op-sect-bar sw-foreign">${reads}</div>` : "";
    const others = list.sweeps.filter((e) => !e.unreadable && e.sweep_id !== sweep.reply.sweep_id);
    const help = `<div class="sw-foreign-help">${esc(KSweepList.ELSEWHERE)}</div>`;
    if (!others.length && !f)
      return `<div class="op-sect-bar sw-foreign"><span class="sw-list-why">Reference from an earlier sweep: no ` +
        `other sweep is stored.</span>${reads}</div>${help}`;
    const offered = f && !others.some((e) => e.sweep_id === f.sweepId)
      ? others.concat([f.entry || { sweep_id: f.sweepId, t: null }]) : others;
    const opts = [`<option value=""${f ? "" : " selected"}>none</option>`].concat(offered.map((e) =>
      `<option value="${esc(e.sweep_id)}"${f && f.sweepId === e.sweep_id ? " selected" : ""}>` +
      `${esc(KSweepList.entryText(e, kernelText))}</option>`));
    let rowPart = "";
    if (f && f.error) rowPart = `<span class="sw-bad sw-foreign-why">${esc(f.error)}</span>`;
    else if (f && !f.rows)
      rowPart = `<span class="sw-list-why">${KElapsed.wait("Reading its rows…", f.startedAt)}</span>`;
    else if (f && !f.rows.length) rowPart = `<span class="sw-list-why">That sweep keeps no rows.</span>`;
    else if (f) {
      // each row named with its kernel, as two sweeps may not have run the same kernels
      const rowOpts = f.rows.map((r) => {
        const id = rowId(r.function, r.point);
        return `<option value="${esc(id)}"${id === f.row ? " selected" : ""}>${esc(rowText(r.function, r.point, 2))}` +
          `${MARKED.has(r.state) ? esc(" (" + r.state + ")") : ""}</option>`;
      }).join("");
      rowPart = `<label>Row <select id="swForeignRow"${off ? " disabled" : ""}>${rowOpts}</select></label>` +
        `<button type="button" class="sw-cancel" id="swForeignUse"${off ? " disabled" : ""}>Use as reference</button>`;
    }
    return `<div class="op-sect-bar sw-foreign"><label>Reference from an earlier sweep <select id="swForeign"` +
      `${off ? " disabled" : ""}>${opts.join("")}</select></label>${reads}${rowPart}</div>${f ? help : ""}`;
  }

  // ------------------------------------------------------------------ painting: the form

  // Unverified reads calmly: a plan with no expected outputs leaves every point unverified, and nothing went wrong.
  const STATE_CLASS = { pass: "sw-pass", fail: "sw-bad", error: "sw-bad", refused: "sw-bad",
                        unverified: "sw-calm" };
  const stateHtml = (s) => `<span class="sw-state ${STATE_CLASS[s] || ""}">${esc(s || "?")}</span>`;

  // The Execution pane's status line once a sweep ends.
  function verdictHtml(sweep) {
    const agg = sweep.reply && sweep.reply.aggregate;
    if (agg) return `<span class="badge${agg.state === "fail" ? " bad" : ""}">sweep ${esc(agg.state)}</span> ` +
      `<span class="se-reason">${esc(plural(agg.points, "point"))}</span>`;
    if (window.Boundary && Boundary.gpuLimitCut(sweep.error)) return Boundary.gpuLimitHtml(sweep.error);
    return `<span class="badge bad">sweep not run</span> <span class="se-reason">` +
      `${esc((sweep.error && sweep.error.error) || "the serve did not answer")}</span>`;
  }

  // The kernels of the artifact, the ones a sweep runs ticked: shown only for an artifact with two or more.
  function kernelsHtml(sub, busy) {
    const all = kernelsOf(sub);
    if (all.length < 2) return "";
    const ticked = tickedOf(sub);
    const boxes = all.map((fn) => `<label class="op-sect-check sw-kn" title="${esc(fn)}">` +
      `<input type="checkbox" data-sw-kernel="${esc(fn)}"${ticked.has(fn) ? " checked" : ""}` +
      `${busy ? " disabled" : ""}> ${esc(kernelText(fn))}</label>`).join("");
    return `<div class="op-sect-bar sw-kernels" role="group" aria-label="Kernels to sweep">` +
      `<span class="sw-lead">Kernels</span>${boxes}</div>`;
  }

  // The point chips. With two or more kernels each chip switched on names the kernels it runs on, by what the request
  // will name.
  function chipsHtml(sp, off, targets, busy) {
    const chips = sp.chips.map((c) => {
      const dims = c.dims ? fmtDims(c.dims) : "";
      const on = sp.alone ? [] : sp.kernels.filter((k) => targets.some((t) => t.fn === k.fn && t.point === c.name));
      const where = on.map((k) => kernelText(k.fn)).join(", ");
      return `<label class="op-sect-check sw-pt"${dims ? ` title="${esc(dims)}"` : ""}>` +
        `<input type="checkbox" data-sw-point="${esc(c.name)}"${off.has(c.name) ? "" : " checked"}` +
        `${busy ? " disabled" : ""}> ${esc(c.name)}` +
        (where ? ` <span class="sw-on">${esc(where)}</span>` : "") + `</label>`;
    }).join("");
    const on = sp.chips.filter((c) => !off.has(c.name)).length;
    // a kernel ticked beside others that none of the points on runs: it is in the sweep, but adds no row (with no row
    // at all Run sweep says it needs a point switched on)
    const idle = sp.alone || !targets.length ? []
      : sp.kernels.filter((k) => !k.why && !targets.some((t) => t.fn === k.fn)).map((k) => kernelText(k.fn));
    const idleText = idle.length ? ` · ${andList(idle)} ${idle.length > 1 ? "run" : "runs"} nothing` : "";
    // the count switched on, and all or none in one press: a sweep over the serve's cap is fixed here
    const bulk = sp.chips.length > 1 ? `<span class="sw-count">${on} of ${sp.chips.length} on` +
      (sp.alone ? "" : ` · ${plural(targets.length, "row")}`) + esc(idleText) + `</span>` +
      `<button type="button" class="sw-cancel" data-sw-all="1"${busy ? " disabled" : ""}>All</button>` +
      `<button type="button" class="sw-cancel" data-sw-all="0"${busy ? " disabled" : ""}>None</button>` : "";
    return `<div class="op-sect-bar sw-points" role="group" aria-label="Sweep points">${chips}${bulk}</div>`;
  }

  // "Reference": none, or one row of what the sweep would run. A pick the sweep no longer runs (its point switched off,
  // the plan changed) stays shown, marked, so a press that refuses it says what the form shows.
  function referenceSelect(sub, sp, targets, busy) {
    const pick = REFERENCE.get(sub.key) || null;
    const runs = !!pick && targets.some((t) => t.fn === pick.function && t.point === pick.point);
    const opts = [`<option value=""${pick ? "" : " selected"}>none</option>`].concat(targets.map((t) => {
      const sel = runs && pick.function === t.fn && pick.point === t.point ? " selected" : "";
      return `<option value="${esc(rowId(t.fn, t.point))}"${sel}>${esc(rowText(t.fn, t.point, sp.kernels.length))}` +
        `</option>`;
    }));
    // its kernel named whenever that kernel is not ticked, so it is never mistaken for a row of the kernels that are
    const ticked = sp.kernels.some((k) => k.fn === (pick && pick.function));
    if (pick && !runs)
      opts.push(`<option value="${esc(rowId(pick.function, pick.point))}" selected disabled>` +
        `${esc(rowText(pick.function, pick.point, ticked ? sp.kernels.length : 2))} (not run now)</option>`);
    return `<label>Reference <select id="swReference"${busy ? " disabled" : ""}>${opts.join("")}</select></label>`;
  }

  function compareSelect(sub, busy) {
    const pick = COMPARE.get(sub.key) || "";
    const choices = compareChoices(sub);
    // a pick that is no longer on offer (a state removed, the reference unpinned) falls back to none
    const shown = choices.some((c) => c.value === pick) ? pick : "";
    return `<label>Compare with <select id="swCompare"${busy ? " disabled" : ""}>` +
      choices.map((c) => `<option value="${esc(c.value)}"${c.value === shown ? " selected" : ""}>` +
        `${esc(c.label)}</option>`).join("") + `</select></label>`;
  }

  function formHtml(sub, sp, sweep) {
    const off = offFor(sub.key);
    const targets = targetsOf(sp, off);
    const busy = !!(sweep && sweep.busy);
    const why = busy ? "" : startWhy(sub, sp, targets);
    const runBtn = `<button type="button" class="op-sect-verb" id="swRun"${why || busy ? " disabled" : ""}>` +
      `Run sweep</button>`;
    const cancelBtn = busy ? `<button type="button" class="sw-cancel" id="swCancel" data-cid="${esc(sweep.cancelId)}">` +
      `Cancel</button>` : "";
    const note = NOTE.get(sub.key);
    const cap = capWords(listOf(sub.name));
    // the action first, as on every tab: Run sweep starts the bar, then what it runs against and with
    return `<div class="op-sect-top sw-top">` +
      `<div class="op-sect-bar">${runBtn}${cancelBtn}${referenceSelect(sub, sp, targets, busy)}` +
      `${compareSelect(sub, busy)}${editButtonHtml(sub)}` +
      (why ? `<span class="sw-why-not">${whyHtml(why)}</span>` : "") +
      (note ? `<span class="sw-why-not">${esc(note)}</span>` : "") +
      (cap ? `<span class="sw-cap-note">${esc(cap)}</span>` : "") + `</div>` +
      kernelsHtml(sub, busy) + (sp.chips.length ? chipsHtml(sp, off, targets, busy) : "") +
      `${historyHtml(sub, sweep)}${editSlotHtml(sub)}</div>`;
  }

  // ------------------------------------------------------------------ the sweep editor (sweepedit.js)

  // The kernel on screen's sweep can be edited when its plan can: never under a look, and never on an imported kernel.
  const editable = () => !!window.KSweepEdit && !looking() &&
    !(window.LaunchPanel && LaunchPanel.imported && LaunchPanel.imported());
  const editButtonHtml = (sub) => (editable() ? KSweepEdit.buttonHtml(sub) : "");
  const editSlotHtml = (sub) => (editable() ? KSweepEdit.slotHtml(sub) : "");
  /** What the editor reads of the plan of the kernel on screen: its named points (the generated ones left out) and
   *  the points its evaluated sweep runs (null with no sweep). */
  function editPlan(sub) {
    const plan = planOf(sub, sub.fn);
    const resolved = plan && plan.resolved && typeof plan.resolved === "object" ? plan.resolved : {};
    const sweep = resolved.sweep && typeof resolved.sweep === "object" ? resolved.sweep : null;
    const generated = sweep && sweep.generated && typeof sweep.generated === "object" ? sweep.generated : {};
    const shapes = Array.isArray(resolved.shapes)
      ? resolved.shapes.filter((n) => typeof n === "string" && !(n in generated)) : [];
    return { shapes, points: sweep && Array.isArray(sweep.points) ? sweep.points : null };
  }
  function openEditor(sub) {
    if (editable()) KSweepEdit.open(sub, { plan: () => editPlan(sub), kernelText, repaint: paint });
  }

  // The tab when the kernel on screen, swept alone, has no points to show: what to add or do, and the way to the Plan
  // tab (`linksPlan` says which words carry it). `readStart` is when the read of its plan was asked, while it is out.
  const linksPlan = (k) => k.why !== "reading" && k.why !== "unread";
  function noPointsHtml(k, readStart) {
    const plan = `<a href="#" class="sw-plan-link" data-sw-plan="1">Open the Plan tab</a>`;
    if (k.why === "reading") return `<div class="sw-note">${KElapsed.wait("Reading the launch plan…", readStart)}</div>`;
    // the launch pane's words for a read that failed, and its way to read again (none for an imported kernel)
    if (k.why === "unread") {
      const LP = window.LaunchPanel;
      const again = LP && LP.imported && LP.imported() ? ""
        : ` <button type="button" class="sw-cancel" data-sw-reread="1">Try again</button>`;
      return `<div class="sw-note">Reading the launch plan failed: ${esc(String(k.words).replace(/[.\s]+$/, ""))}.` +
        `${again}</div>`;
    }
    if (k.why === "refused") return `<div class="sw-note">Runs refuse this launch plan: ${esc(k.words)}. ${plan}.</div>`;
    if (k.why === "broken") return `<div class="sw-note">The launch plan does not evaluate, so its points are not ` +
      `known. ${plan} to fix it.</div>`;
    if (k.why === "unevaluated") return `<div class="sw-note">The launch plan is saved but not evaluated, so its ` +
      `points show once it is. ${plan}.</div>`;
    return `<div class="sw-note">This plan has no sweep points. Add <code>[shapes.&lt;name&gt;]</code> tables, or a ` +
      `<code>[sweep]</code> table such as <code>product = { n = [1024, 4096] }</code>, to the plan. ${plan}.</div>`;
  }

  // ------------------------------------------------------------------ painting: the result

  // What a reply's compare.ref names, in the picker's words: a saved state reads as the picker lists it.
  function compareWords(ref) {
    if (ref === "original") return "the original build";
    if (ref === "ref") return "the reference";
    if (ref === "stated") return "this source's reference (else)";
    const B = window.KBenchPair;
    const state = (B && B.savedStates ? B.savedStates() : []).find((v) => v.id === ref) || { id: ref };
    return "saved state " + (B && B.stateLabel ? B.stateLabel(state) : String(ref || ""));
  }
  // The reason every row carries, when they all carry the same one (a plan with no expected outputs leaves every point
  // unverified for one reason): said once under the aggregate line instead of under each row. "" otherwise.
  // Only once every row is on screen: a row not paged in yet may give another reason.
  function sharedWhy(rows, total) {
    const why = (r) => (r.state !== "pass" ? r.why || r.error || "" : "");
    if (!(num(total) && rows.length >= total)) return "";
    return rows.length > 1 && why(rows[0]) && rows.every((r) => why(r) === why(rows[0])) ? why(rows[0]) : "";
  }
  const totalOf = (sweep) => (num(sweep.total) ? sweep.total : sweep.reply.rows_total);
  // The kernels the sweep named (its request's `functions`, sent for two or more), whether or not each of them ran a
  // row: the reply's kernel axis is there only when two or more ran.
  const kernelCount = (sweep) => (Array.isArray(sweep.req.functions) ? sweep.req.functions.length : 1);
  // A named row of the aggregate (its worst point, the slowest of a score), with its kernel when the reply names one.
  const namedText = (w) => (w.function ? `${kernelText(w.function)} · ${w.point}` : String(w.point));

  function aggregateHtml(sweep, total) {
    const reply = sweep.reply, rows = sweep.rows;
    const agg = reply.aggregate || {};
    const counts = COUNTED.filter((s) => num(agg[s]) && agg[s] > 0)
      .map((s) => `${esc(agg[s])} ${esc(s)}`).join(" · ");
    const parts = [`<b class="sw-agg-state">${stateHtml(agg.state)}</b>`,
                   esc(plural(agg.points, "point")) + (counts ? ` (${counts})` : "")];
    const w = agg.worst;
    if (w && w.point) parts.push(`worst <b>${esc(namedText(w))}</b>` +
      (w.state ? ` ${esc(w.state)}` : num(w.time_us) ? ` ${esc(fmtUs(w.time_us))} µs` : ""));
    if (reply.compare) {
      const vs = compareWords(reply.compare.ref);
      const sc = agg.score;
      if (sc && num(sc.geomean_speedup)) {
        parts.push(`geomean speedup <b>${esc(fmtTimes(sc.geomean_speedup))}</b> vs ${esc(vs)} over ` +
          esc(plural(sc.timed_points, "point")) + (sc.worst && sc.worst.point
          ? `, slowest ${esc(namedText(sc.worst))} ${esc(fmtTimes(sc.worst.speedup))}` : ""));
      } else {
        parts.push(`no speedup vs ${esc(vs)}`);
      }
    }
    if (reply.gpu_type) parts.push(`on ${esc(reply.gpu_type)}`);
    let html = `<div class="sw-agg">${parts.join(" · ")}</div>`;
    const ref = sweep.reference;
    if (ref) {
      // a row of another sweep is named with its kernel and that sweep, and every row shown says, in its reason, that
      // the reference ran in another dispatch (vs_ref.same_dispatch false)
      const other = foreignRef(sweep);
      html += `<div class="sw-agg-ref">Reference <b>${esc(rowText(ref.function, ref.point, other ? 2
        : kernelCount(sweep)))}</b>` + (num(ref.time_us) ? ` · ${esc(fmtUs(ref.time_us))} µs` : " · no time") +
        ` · ${stateHtml(ref.state)}` + (other ? `, from ${esc(otherSweepWords(ref))}` : "") + `</div>`;
      // what every row judged against another sweep shares (the reference ran in another dispatch, so times may
      // have drifted) is said once, in the reply's words: its reference block's note
      if (other && ref.note) html += `<div class="sw-agg-note sw-dispatch-note">${esc(ref.note)}</div>`;
    }
    const shared = sharedWhy(rows, total);
    if (shared) html += `<div class="sw-agg-note sw-shared-why">Every point: ${esc(shared)}</div>`;
    if (reply.compare && agg.score === null && Array.isArray(agg.score_why) && agg.score_why.length)
      html += `<div class="sw-agg-why">No geomean: ${esc(agg.score_why.join("; "))}.</div>`;
    if (reply.bench_note) html += `<div class="sw-agg-note">${esc(reply.bench_note)}</div>`;
    // the oldest sweeps this one's write removed to keep the cap, or why it could not, in the serve's words
    for (const words of [reply.pruned_note, reply.prune_error])
      if (words) html += `<div class="sw-agg-note sw-pruned">${esc(words)}</div>`;
    // a sweep the serve could not store (its store was busy): its rows are shown, and nothing can open or judge it
    if (reply.stored === false)
      html += `<div class="sw-agg-why sw-store-note">${esc(reply.store_note || "This sweep was not saved.")}</div>`;
    for (const e of Array.isArray(reply.dispatch_errors) ? reply.dispatch_errors : [])
      html += `<div class="sw-agg-why">${esc(typeof e === "string" ? e : JSON.stringify(e))}</div>`;
    return html;
  }

  /** The table's columns for the rows on screen: the fixed ones that apply, with one column per axis of the reply
   *  (the kernel first, then the point, then the dims and defines) in place of Dims. */
  function columnsOf(sweep) {
    const reply = sweep.reply, rows = sweep.rows;
    const axes = Array.isArray(reply.axes) ? reply.axes : null;
    // `cls`: an axis column's cells read in the mono font of every axis (sweeppane.css td.sw-c-axis)
    const axisCol = (a) => ({ key: "at:" + a.key, head: axisName(a.key), axis: a, cls: "axis",
                              text: (r) => (a.key === "function" ? kernelText(r.function)
                                : valueText(r.at ? r.at[a.key] : undefined)) });
    // the kernel is an axis only when two or more kernels ran rows, but the rows of a sweep of several kernels always
    // say whose they are, also when the points on left all but one kernel none
    const kernelAxis = axes ? axes.filter((a) => a.key === "function").map(axisCol) : [];
    const kernel = kernelAxis.length || kernelCount(sweep) < 2 ? kernelAxis
      : [{ key: "at:function", field: "function", head: axisName("function"), cls: "axis",
           text: (r) => kernelText(r.function) }];
    const others = axes ? axes.filter((a) => a.key !== "function").map(axisCol) : [];
    const fixed = COLUMNS.filter((c) => (!c.dims || !axes) && (!c.compare || reply.compare) &&
                                        (!c.ref || sweep.reference) &&
                                        (!c.gpus || (Array.isArray(reply.gpus) && reply.gpus.length > 1)) &&
                                        (!c.optional || rows.some((r) => r[c.field] != null)));
    const point = fixed.findIndex((c) => c.key === "point");
    return kernel.concat(fixed.slice(0, point + 1), others, fixed.slice(point + 1));
  }

  function sortedRows(sweep, cols) {
    const col = cols.find((c) => c.key === SORT.key);
    let rows = sweep.rows;
    if (col) {
      const rank = (r) => {
        // an axis sorts in the reply's own order of its values, a row at the first it matches (sweepgrid.js)
        if (col.axis) {
          const i = KSweepGrid.slot(r, col.axis);
          return i < 0 ? null : i;
        }
        if (col.key === "state") return STATES.indexOf(r.state);
        if (col.key === "vs_ref") return r.vs_ref && num(r.vs_ref.speedup) ? r.vs_ref.speedup : null;
        if (col.key === "outputs") return r.vs_ref ? String(r.vs_ref.outputs) : null;
        if (col.key === "dims") return fmtDims(r.dims);
        if (col.key === "span_us" || col.key === "ref_span_us") {
          const s = r[col.field];
          return s && num(s.median_us) ? s.median_us : null;
        }
        const v = r[col.field];
        return col.num ? (num(v) ? v : null) : (v == null ? null : String(v));
      };
      // an empty cell sorts last either way
      rows = rows.map((r, i) => ({ r, i, k: rank(r) })).sort((a, b) => {
        if (a.k === null || b.k === null) return a.k === b.k ? a.i - b.i : a.k === null ? 1 : -1;
        const d = typeof a.k === "number" && typeof b.k === "number" ? a.k - b.k
          : String(a.k).localeCompare(String(b.k));
        return d ? d * SORT.dir : a.i - b.i;
      }).map((x) => x.r);
    }
    // the reference row sits on top, whatever the sort
    const ref = rows.find((r) => isReference(sweep, r));
    return ref ? [ref].concat(rows.filter((r) => r !== ref)) : rows;
  }

  // A row's reason lines: why it did not pass (unless every row says the same), and what its judging against the
  // reference row says (why it has no speedup, or how its outputs differ).
  function reasonsOf(r, shared) {
    const out = [];
    const own = r.state !== "pass" ? (r.why || r.error || "") : "";
    if (own && own !== shared) out.push({ cls: "", text: own });
    if (r.vs_ref && r.vs_ref.why) out.push({ cls: "sw-why-ref", text: "vs reference: " + r.vs_ref.why });
    return out;
  }

  // Each row but the reference offers "Use as reference" (sweep_get judges the stored rows against it).
  // A sweep the serve did not store cannot be judged again, so its rows offer nothing (its note says why).
  function actionHtml(sweep, r, id) {
    if (isReference(sweep, r) || !sweep.reply.sweep_id) return "";
    return `<button type="button" class="sw-use" data-sw-use="${esc(id)}"${sweep.paging ? " disabled" : ""}>` +
      `Use as reference</button>`;
  }

  function rowHtml(sweep, r, cols, shared) {
    const id = rowId(r.function, r.point);
    const ref = isReference(sweep, r);
    const cells = cols.map((c) => {
      let text = c.key === "state" ? stateHtml(r.state) : esc(c.text(r));
      if (c.key === "vs_ref" && ref) text = `<span class="sw-tag">reference</span>`;
      if (c.key === "outputs" && r.vs_ref) text = `<span class="sw-out-${esc(r.vs_ref.outputs)}">${text}</span>`;
      return `<td class="sw-c-${esc(c.cls || c.key)}${c.num ? " sw-num" : ""}">${text}</td>`;
    }).join("") + `<td class="sw-c-act">${actionHtml(sweep, r, id)}</td>`;
    const whys = reasonsOf(r, shared).map((w) =>
      `<tr class="sw-why ${w.cls}"><td colspan="${cols.length + 1}"><div>${esc(w.text)}</div></td></tr>`).join("");
    const cls = `sw-row sw-row-${esc(r.state)}${ref ? " sw-row-ref" : ""}${sweep.selected === id ? " sw-selected" : ""}`;
    return `<tbody class="${cls}" data-sw-row="${esc(id)}"><tr>${cells}</tr>${whys}</tbody>`;
  }

  // The table of `rows` (all the rows on screen, sorted, when none are given); `sortable` makes its headings sort.
  function tableHtml(sweep, total, rows, sortable) {
    const cols = columnsOf(sweep);
    const shared = sharedWhy(sweep.rows, total);
    const head = cols.map((c) => {
      const on = SORT.key === c.key;
      const arrow = on ? (SORT.dir > 0 ? " ▲" : " ▼") : "";
      const sort = on ? (SORT.dir > 0 ? "ascending" : "descending") : "none";
      return `<th class="${c.num ? "sw-num" : ""}" aria-sort="${sort}">` + (sortable
        ? `<button type="button" class="sw-sort" data-sw-sort="${esc(c.key)}">${esc(c.head)}${arrow}</button>`
        : `<span class="sw-sort">${esc(c.head)}</span>`) + `</th>`;
    }).join("") + `<th class="sw-c-act"></th>`;
    const body = (rows || sortedRows(sweep, cols)).map((r) => rowHtml(sweep, r, cols, shared)).join("");
    return `<div class="sw-tablewrap"><table class="sw-table"><thead><tr>${head}</tr></thead>${body}</table></div>`;
  }

  // One grid cell's rows: each its time and its speedup against the reference row as the reply gives them, coloured
  // by its state, with a mark when it failed, was refused or errored, or has no speedup and a why for it (unverified
  // reads as calmly as in the table). `named` puts each row's name in the cell, for rows a place does not tell apart:
  // "point" its point (a cell inside one kernel's grid), "row" its kernel too when there are two or more.
  // A press selects the row, and its reasons show under the grid.
  const MARKED = new Set(["fail", "refused", "error"]);
  function cellHtml(sweep, rows, named) {
    return rows.map((r) => {
      const id = rowId(r.function, r.point);
      const ref = isReference(sweep, r);
      const nospeed = !!r.vs_ref && !num(r.vs_ref.speedup);
      const speed = ref ? "reference" : r.vs_ref ? (nospeed ? "—" : fmtRefSpeedup(r.vs_ref.speedup)) : "";
      const kernels = kernelCount(sweep);
      const tip = [`${rowText(r.function, r.point, kernels)}: ${r.state}`].concat(reasonsOf(r, "").map((w) => w.text))
        .join("\n");
      return `<button type="button" class="sw-cell ${STATE_CLASS[r.state] || ""}${ref ? " sw-cell-ref" : ""}` +
        `${sweep.selected === id ? " sw-selected" : ""}" data-sw-pick="${esc(id)}" title="${esc(tip)}">` +
        (named ? `<span class="sw-cell-p">${esc(named === "row" ? rowText(r.function, r.point, kernels) : r.point)}` +
          `</span>` : "") +
        `<span class="sw-cell-t">${num(r.time_us) ? esc(fmtUs(r.time_us)) + " µs" : esc(r.state)}</span>` +
        (speed ? `<span class="sw-cell-s">${esc(speed)}</span>` : "") +
        (MARKED.has(r.state) || (nospeed && r.vs_ref.why) ? `<span class="sw-mark" aria-label="has a reason">!</span>`
          : "") +
        `</button>`;
    }).join("");
  }

  // Table, Grid once two or more axes vary, and Chart once an axis besides the kernel varies; the Grid choice says
  // why when the axes are too many to lay out.
  const gridShown = (reply) => VIEW === "grid" && KSweepGrid.offered(reply.axes) && !KSweepGrid.whyNot(reply.axes);
  const chartShown = (reply) => VIEW === "chart" && KSweepChart.offered(reply.axes);
  function viewSwitchHtml(reply) {
    const gridOffered = KSweepGrid.offered(reply.axes), chartOffered = KSweepChart.offered(reply.axes);
    if (!gridOffered && !chartOffered) return "";
    const why = gridOffered ? KSweepGrid.whyNot(reply.axes) : "", grid = gridShown(reply), chart = chartShown(reply);
    const btn = (v, label, on, off) => `<button type="button" class="sw-cancel sw-view${on ? " sw-view-on" : ""}" ` +
      `data-sw-view="${v}" aria-pressed="${on}"${off ? " disabled" : ""}>${label}</button>`;
    return `<div class="sw-views" role="group" aria-label="View">${btn("table", "Table", !grid && !chart, false)}` +
      (gridOffered ? btn("grid", "Grid", grid, !!why) : "") +
      (chartOffered ? btn("chart", "Chart", chart, false) : "") +
      (why ? `<span class="sw-why-not">${esc(why)}</span>` : "") + `</div>`;
  }

  // The chart of the loaded rows' times against one axis (sweepchart.js), the reference ringed when it is a row of this
  // sweep and drawn as a line, named by its sweep, when it is a row of another.
  function chartViewHtml(sweep) {
    const reply = sweep.reply, ref = sweep.reference;
    const kernels = Array.isArray(sweep.req.functions) ? sweep.req.functions : [sweep.req.function].filter(Boolean);
    const named = kernels.length > 1;
    return KSweepChart.html({ axes: reply.axes, rows: sweep.rows, axisKey: CHART_AXIS, kernels, reference: ref,
                              refHere: !!ref && !foreignRef(sweep), refLabel: ref ? otherSweepWords(ref) : "",
                              axisName, valueText, kernelText, fmtUs, fmtSpeed: fmtRefSpeedup,
                              rowText: (r) => rowText(r.function, r.point, named || foreignRef(sweep) ? 2 : 1) });
  }

  function gridViewHtml(sweep, total) {
    const html = KSweepGrid.html({ axes: sweep.reply.axes, rows: sweep.rows,
                                   cell: (rows, named) => cellHtml(sweep, rows, named), axisName, valueText,
                                   kernelText, complete: !(num(total) && sweep.rows.length < total) });
    const picked = sweep.rows.find((r) => rowId(r.function, r.point) === sweep.selected);
    // the row picked, as the table shows it, with its reasons and its Use as reference
    return html + (picked ? `<div class="sw-picked">${tableHtml(sweep, total, [picked], false)}</div>`
      : `<div class="sw-agg-note">Pick a cell to see its row and its reasons.</div>`);
  }

  function moreHtml(sweep) {
    const total = totalOf(sweep);
    const j = sweep.judging;
    const judging = j ? `<div class="sw-more">` + KElapsed.wait("Judging every row against " +
      esc(j.entry ? rowText(j.function, j.point, 2) + " of " + otherSweepWords(j.entry)
        : rowText(j.function, j.point, kernelCount(sweep))) + "…", j.startedAt) + `</div>` : "";
    const error = sweep.pageError ? ` <span class="sw-bad">${esc(sweep.pageError)}</span>` : "";
    if (!num(total) || sweep.rows.length >= total)
      return judging + (error ? `<div class="sw-more">${error}</div>` : "");
    const shown = `Showing ${sweep.rows.length} of ${total} points.`;
    if (!sweep.reply.sweep_id) return judging + `<div class="sw-more">${shown}</div>`;
    return judging + `<div class="sw-more">${shown} <button type="button" class="sw-cancel" id="swMore"` +
      `${sweep.paging ? " disabled" : ""}>Show more</button>${error}</div>`;
  }

  const PLAN_CODES = new Set(["sweep_empty", "shape_not_found", "plan_not_found", "sweep_too_large"]);
  // The refusals whose hint is a step on this page (most hints name an agent's call, which the page never shows).
  const PAGE_HINT_CODES = new Set(["sweep_public_cap"]);
  // A refusal of the whole request: its words, and the Plan tab when `ownPlan` says the refusal is about the plan of
  // the kernel on screen, the one that tab shows.
  function refusalHtml(err, ownPlan) {
    let words = String(err.error || err.code || "refused");
    if (PAGE_HINT_CODES.has(err.code) && err.hint) words = words.replace(/[.\s]*$/, "") + ": " + err.hint;
    const plan = ownPlan ? ` <a href="#" class="sw-plan-link" data-sw-plan="1">Open the Plan tab</a>` : "";
    if (err.stage === "cancelled")
      return `<div class="sw-refused sw-stopped">Cancelled${err.error ? ": " + esc(err.error) : "."}</div>`;
    if (window.Boundary && Boundary.gpuLimitCut(err)) return `<div class="sw-stopped">${Boundary.gpuLimitHtml(err)}</div>`;
    return `<div class="sw-refused">Not run: ${esc(words)}${plan}</div>`;
  }

  // One line when the build on screen is not the one the sweep measured: the page's own build identity
  // (AppLive.buildIdentity, the file, its cubin and when this page built it) and the SASS patch on top of it.
  function otherBuildWords(sweep, sub) {
    if (looking()) return "Measured the working copy, not the state you are looking at.";
    const now = window.AppLive && AppLive.buildIdentity ? AppLive.buildIdentity() : null;
    const b = sweep.built || {};
    if ((b.identity && now && b.identity !== now) || b.patch !== activePatch(sub))
      return "Measured an earlier build of this kernel.";
    return "";
  }

  // The last sweep's result or refusal, shown until the next press whatever the plans say now. `planLinked`: the words
  // above it already offer the Plan tab.
  function resultHtml(sweep, sub, planLinked) {
    if (sweep.busy)
      return `<div class="sw-note">${KElapsed.wait("Sweeping " + esc(plural(sweep.points, "point")) + "…",
                                                    sweep.startedAt)}</div>`;
    if (sweep.opening)
      return `<div class="sw-opening">${KElapsed.wait("Opening an earlier sweep…", sweep.startedAt)}</div>`;
    // a sweep opened from the list: its line of the list says when it ran and on what, above its rows
    const opened = sweep.entry ? `<div class="sw-opened"><span class="sw-lead">Earlier sweep</span> ` +
      `${esc(KSweepList.entryText(sweep.entry, kernelText))}</div>` : "";
    if (sweep.entry && sweep.error)
      return opened + `<div class="sw-refused">This sweep could not be opened: ` +
        `${esc(sweep.error.error || sweep.error.code || "the serve did not answer")}</div>`;
    // a plan refusal is about the plan of the kernel on screen only when the sweep ran that kernel alone: beside
    // others the reply does not say whose plan it is about (or it is about the rows of every kernel together)
    if (sweep.error) return refusalHtml(sweep.error, PLAN_CODES.has(sweep.error.code) && !planLinked &&
                                                     sweep.req.function === sub.fn);
    if (!sweep.reply) return "";
    const total = totalOf(sweep);
    // an earlier sweep's line names its build itself, so only a fresh sweep says when the build on screen moved on
    const notes = [sweep.entry ? "" : otherBuildWords(sweep, sub),
                   sweep.moved ? "The plans changed since the tab read them, so these rows are what ran." : ""];
    const view = gridShown(sweep.reply) ? gridViewHtml(sweep, total) : chartShown(sweep.reply) ? chartViewHtml(sweep)
      : tableHtml(sweep, total, null, true);
    return opened + notes.filter(Boolean).map((n) => `<div class="sw-other-build">${esc(n)}</div>`).join("") +
      aggregateHtml(sweep, total) + foreignHtml(sweep, sub) + viewSwitchHtml(sweep.reply) + view + moreHtml(sweep);
  }

  // When the read of the plan of the kernel on screen was asked: the launch pane's own start for the read out, else
  // the first paint that found the plan unread. It holds until the plan lands or another kernel is on screen.
  function planReadStart(sub) {
    if (!PLAN_READ || PLAN_READ.key !== sub.key) {
      const LP = window.LaunchPanel;
      const asked = LP && LP.planReadStartedAt ? LP.planReadStartedAt() : null;
      PLAN_READ = { key: sub.key, startedAt: num(asked) ? asked : KElapsed.now() };
    }
    return PLAN_READ.startedAt;
  }

  // The chart's axis picker, when the chart is on screen, picks the axis it plots against.
  const wireChart = (host) => KSweepChart.wire(host, (key) => { CHART_AXIS = key; paint(); });

  function paint() {
    const host = $("sweepBody");
    if (!host) return;
    const sub = subjectNow();
    if (!sub) { host.innerHTML = `<div class="sw-note">Pick a kernel to sweep its launch plan's points.</div>`; return; }
    const sweep = SWEEPS.get(sub.key) || null;
    const sp = sweepPlan(sub);
    // the kernel on screen swept alone, its plan giving no points (still read, unread, broken, refused, or with none),
    // shows what to add or do and the kernels, to tick another, as long as no sweep of it is running, and under them
    // the last sweep's result or refusal; another kernel ticked alone keeps the form, whose Run sweep says what its
    // plan lacks
    const own = sp.alone && sp.kernels[0].fn === sub.fn;
    // the plan read's clock lasts while the plan of the kernel on screen is unread, and the next read gets its own
    if (!(own && sp.why === "reading")) PLAN_READ = null;
    if (own && sp.why && !(sweep && sweep.busy)) {
      // the earlier sweeps stay one pick away, whatever the plan says now
      const note = NOTE.get(sub.key);
      // a plan read that has no points can be given a sweep in the editor
      const plan = planOf(sub, sub.fn) || {};
      const edit = sp.why === "none" && (plan.exists || plan.infile) ? editButtonHtml(sub) : "";
      // its one action, Edit sweep, first, as every section's action is
      const top = (edit ? `<div class="op-sect-bar">${edit}</div>` : "") + kernelsHtml(sub, false) +
        historyHtml(sub, sweep) +
        (note ? `<div class="op-sect-bar"><span class="sw-why-not">${esc(note)}</span></div>` : "") + editSlotHtml(sub);
      const k = sp.kernels[0];
      const kept = window.KSweepEdit ? KSweepEdit.focused() : null;
      host.innerHTML = (top ? `<div class="op-sect-top sw-top">${top}</div>` : "") +
        noPointsHtml(k, sp.why === "reading" ? planReadStart(sub) : null) +
        (sweep ? `<div class="sw-result">${resultHtml(sweep, sub, linksPlan(k))}</div>` : "");
      if (window.KSweepEdit) KSweepEdit.mount(sub, kept);
      wireChart(host);
      return;
    }
    // the Cancel pressed keeps its node, and with it the cancel's state (cancelChain marks it sent), across repaints
    const pressed = $("swCancel");
    // the editor's field the person types in keeps its focus across the repaint
    const kept = window.KSweepEdit ? KSweepEdit.focused() : null;
    host.innerHTML = formHtml(sub, sp, sweep) +
      (sweep ? `<div class="sw-result">${resultHtml(sweep, sub, false)}</div>` : "");
    const fresh = $("swCancel");
    if (pressed && fresh && pressed.dataset.sent && pressed.dataset.cid === fresh.dataset.cid) fresh.replaceWith(pressed);
    if (window.KSweepEdit) KSweepEdit.mount(sub, kept);
    wireChart(host);
  }

  // ------------------------------------------------------------------ wiring

  // Select row `id` of the sweep on screen, in the table and the grid; in the table, bring it into view.
  function select(id) {
    const sub = subjectNow();
    const sweep = sub ? SWEEPS.get(sub.key) : null;
    if (!sweep) return;
    sweep.selected = id;
    paint();
    const row = [...document.querySelectorAll("#sweepBody tbody.sw-row")].find((b) => b.dataset.swRow === id);
    if (row && row.scrollIntoView) row.scrollIntoView({ block: "nearest" });
  }

  function onClick(ev) {
    // a control inside a row is that control's click, never the row's
    const el = ev.target.closest("button, a, select, input, label, tbody.sw-row");
    if (!el || !$("sweepBody").contains(el)) return;
    if (el.matches("tbody.sw-row")) { select(el.dataset.swRow); return; }
    if (el.id === "swRun") { run(); return; }
    if (el.id === "swEdit") { const sub = subjectNow(); if (sub) openEditor(sub); return; }
    if (el.id === "swCancel") { cancel(el); return; }
    if (el.id === "swMore") { showMore(); return; }
    if (el.id === "swListMore" || el.id === "swListAgain") {
      const sub = subjectNow();
      if (sub) loadList(sub.name, el.id === "swListMore");
      return;
    }
    // the list the reference pick offers, stored under another name than the kernel's now
    if (el.id === "swForeignMore" || el.id === "swForeignAgain") {
      const sweep = sweepOnScreen();
      if (sweep) loadList(sweep.req.name, el.id === "swForeignMore");
      return;
    }
    if (el.dataset.swUse) { useAsReference(el.dataset.swUse); return; }
    if (el.id === "swForeignUse") {
      const sweep = sweepOnScreen(), f = sweep && sweep.foreign;
      if (f && f.row) useAsReference(f.row, { sweepId: f.sweepId, entry: f.entry || null });
      return;
    }
    if (el.dataset.swPick) { select(el.dataset.swPick); return; }
    if (el.dataset.swView) { VIEW = el.dataset.swView; paint(); return; }
    if (el.dataset.swPlan) {
      ev.preventDefault();
      if (window.OutputPane && OutputPane.selectTab) OutputPane.selectTab("launch");
      return;
    }
    // the plan of the kernel on screen read again, as the launch pane's own "try again" reads it
    if (el.dataset.swReread) {
      if (window.LaunchPanel && LaunchPanel.refresh) LaunchPanel.refresh();
      return;
    }
    if (el.dataset.swAll) {
      const sub = subjectNow();
      if (!sub) return;
      const off = offFor(sub.key);
      off.clear();
      if (el.dataset.swAll === "0") sweepPlan(sub).chips.forEach((c) => off.add(c.name));
      paint();
      return;
    }
    if (el.dataset.swSort) {
      const key = el.dataset.swSort;
      SORT.dir = SORT.key === key ? -SORT.dir : 1;
      SORT.key = key;
      paint();
    }
  }
  function onChange(ev) {
    const el = ev.target;
    const sub = subjectNow();
    if (!sub) return;
    if (el.dataset && el.dataset.swPoint != null) {
      const off = offFor(sub.key);
      if (el.checked) off.delete(el.dataset.swPoint); else off.add(el.dataset.swPoint);
      paint();
    } else if (el.dataset && el.dataset.swKernel != null) {
      const ticked = tickedOf(sub), fn = el.dataset.swKernel;
      if (el.checked) {
        ticked.add(fn);
        if (fn !== sub.fn) readPlan(sub, fn);
      } else {
        ticked.delete(fn);
      }
      paint();
    } else if (el.id === "swReference") {
      const [fn, point] = el.value ? JSON.parse(el.value) : [];
      REFERENCE.set(sub.key, el.value ? { function: fn, point } : null);
    } else if (el.id === "swCompare") {
      COMPARE.set(sub.key, el.value);
    } else if (el.id === "swEarlier") {
      if (el.value) openSweep(sub, sub.name, el.value, false);
    } else if (el.id === "swForeign") {
      const sweep = sweepOnScreen();
      if (sweep) pickForeign(sweep, el.value);
    } else if (el.id === "swForeignRow") {
      const sweep = SWEEPS.get(sub.key);
      if (sweep && sweep.foreign) sweep.foreign.row = el.value;
    }
  }

  // Paint when the tab shows, and again once the plan for a new kernel has been read. The other kernels ticked read
  // their plans again, as an agent may have changed them while the tab was away.
  const shown = () => {
    const tab = document.querySelector('#opBody .op-tab[data-tab="sweep"]');
    return !!(tab && tab.style.display !== "none");
  };
  // Read the list under the kernel's name and the one under the name of the sweep on screen: again, or (`again`
  // false) only when it has not been read.
  function readLists(sub, again) {
    const sweep = SWEEPS.get(sub.key);
    const names = [sub.name].concat(sweep && sweep.reply && sweep.req.name !== sub.name ? [sweep.req.name] : []);
    for (const name of names) {
      const list = listOf(name);
      if (again || (!list.read && !list.loading)) loadList(name);
    }
  }
  function paintWhenRead() {
    if (!shown()) return;
    const sub = subjectNow();
    if (sub) {
      rereadPlans(sub);
      // the earlier sweeps as they are now (another tab, an agent or a reload may have added some), the list the
      // sweep on screen takes a reference from, and the one this tab showed last before a reload
      if (!INFLIGHT) readLists(sub, true);
      reopenLast(sub);
    }
    paint();
    const LP = window.LaunchPanel;
    // once the launch pane names the kernel's build, the lists are the ones of that name, and a reopen the list could
    // not serve yet is tried again
    if (LP && LP.ready) Promise.resolve(LP.ready()).then(() => {
      if (!shown()) return;
      const now = subjectNow();
      if (now && !INFLIGHT) readLists(now, false);
      if (now) reopenLast(now);
      paint();
    });
  }

  function wire() {
    const host = $("sweepBody");
    if (!host) return;
    host.addEventListener("click", onClick);
    host.addEventListener("change", onChange);
    document.addEventListener("kscope:output-tab", (e) => { if (e.detail && e.detail.tab === "sweep") paintWhenRead(); });
    document.addEventListener("kscope:subject", () => setTimeout(paintWhenRead, 0));
    // the plan's points, the launch row's busy work and its GPU gates changed (launchpaint.js announceLaunchState), the
    // SASS pane's work or a GPU dispatch ended, Your Modal GPU was switched (kboxlink.js), the reference was pinned or
    // unpinned (refcompare.js), or the saved states' names moved (a state saved): the tab follows
    for (const ev of ["kscope:launch-state", "kscope:stack", "kscope:dispatch-settled", "kscope:kbox-gpu",
                      "kscope:ref", "kscope:vnames"])
      document.addEventListener(ev, () => {
        if (!shown()) return;
        const sub = subjectNow();
        // the other kernels' plans may have moved too, unless a sweep of them is running
        if (sub && !INFLIGHT) rereadPlans(sub);
        paint();
      });
    // the reference twin moved, or an imported artifact gained a captured launch (importview.js changed)
    for (const ev of ["kernelscope:ref-changed", "kscope:import-changed"])
      window.addEventListener(ev, () => { if (shown()) paint(); });
    paint();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wire);
  else wire();

  window.KSweep = { paint, run, busy: () => !!INFLIGHT, sweepPlan, targetsOf, sweepRequest, COLUMNS };
})();
