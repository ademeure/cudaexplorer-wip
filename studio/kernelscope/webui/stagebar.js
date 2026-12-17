"use strict";
// window.StageBar: the one renderer for an op's `timings` block (stages.py), so recompile lines, trace lines and
// boundary chips cannot drift apart. A native <details> keeps the common case one thin bar with its table one click
// away, without call sites wiring events. Only bar[] (depth-0 spans on the op's thread) tiles the track; other_ms is
// drawn hatched, so a bar that fails to add up cannot lie. Remote stages are worker-reported, not measured: hatched
// and labelled (boundary.js provHtml then drops its own chip). No timings key renders "" (byte-identical caller line);
// a malformed block renders what it can.
// A build's panel (buildHtml) is one line of critical-path buckets that tile the build's dispatch from its start to
// its result (cpModel), with the tables behind it. The e2e bar (e2eModel/e2eHtml) tiles one buildprofile.js
// dispatch of a run with consecutive client phases.
// require()-able for tests/js_stagebar_logic.mjs.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.StageBar = api;
})(typeof window !== "undefined" ? window : null, function () {

  // fmt.js's escapers are page globals and this runs in node. Quotes too: the strings land in attributes and text.
  const esc = (typeof escHtml === "function") ? escHtml
    : (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // A non-number reads as 0 rather than NaN collapsing the bar.
  const num = (v) => (typeof v === "number" && isFinite(v)) ? v : 0;
  const finite = (v) => typeof v === "number" && isFinite(v);
  const obj = (v) => (v && typeof v === "object" && !Array.isArray(v)) ? v : null;

  function fmtMs(ms) {
    ms = Math.round(num(ms));
    return ms >= 10000 ? (ms / 1000).toFixed(1) + " s" : ms + " ms";
  }
  // The build line's unit: whole ms at every size, so the parts add up to the total as printed.
  const fmtWhole = (ms) => Math.round(num(ms)) + " ms";
  const pctStr = (p) =>
    (p >= 10 ? Math.round(p) : Math.round(p * 10) / 10) + "%";
  const parStr = (r) => (r >= 10 ? Math.round(r) : Math.round(r * 10) / 10) + "×";

  // Colour hashes the name so a stage keeps its colour across bars. Each host title says slow vs waiting.
  const HOST_TITLE = {
    accept_ms: "From the first request byte to the handler; seconds here " +
      "mean the server was starved",
    admit_ms: "From handler start to the lane queue: body read, actor and " +
      "gate checks",
    history_ms: "The history read before the op: the run and version " +
      "records it needs",
    queue_ms: "Queued behind this kernel's earlier request on its lane; the op " +
      "had not started",
    queue_capacity_ms: "Queued for one of the serve's parallel-op slots (KSCOPE_MAX_PARALLEL_OPS); the op " +
      "had not started",
    dispatch_ms: "Pipe round trip to the op's worker, minus the worker's " +
      "own time",
    exptree_ms: "History tail after the op: index rewrite and store mirror, " +
      "before the reply",
    ledger_ms: "The stage-ledger row: this op's timings appended to the " +
      "bench ledger",
    other_ms: "Time between the timed blocks: the remainder no host block names",
  };
  const PALETTE = ["#539bf5", "#3fb950", "#e3b341", "#a371f7",
                   "#ec775c", "#6bc2c9", "#db61a2", "#8ddb8c"];
  // Local time beside every relative `at` (docs/DISPATCH_CLOCK.md).
  function fmtWall(epochMs) {
    if (!(typeof epochMs === "number" && isFinite(epochMs))) return "?";
    const d = new Date(epochMs);
    const two = (v) => String(v).padStart(2, "0");
    return two(d.getHours()) + ":" + two(d.getMinutes()) + ":" + two(d.getSeconds()) +
      "." + String(d.getMilliseconds()).padStart(3, "0");
  }
  // The UI change a request caused: the first host change after it ended, within UI_AFTER_MS.
  const UI_AFTER_MS = 400;
  function uiAfter(rows, changes) {
    const ch = Array.isArray(changes) ? changes.slice().sort((a, b) => num(a.at_ms) - num(b.at_ms)) : [];
    if (!ch.length) return;
    const ends = rows.map(r => num(r.at_ms) + num(r.ms)).sort((a, b) => a - b);
    rows.forEach((r) => {
      const end = num(r.at_ms) + num(r.ms);
      const nextEnd = ends.find(e => e > end);
      const hit = ch.find(c => num(c.at_ms) >= end && num(c.at_ms) <= end + UI_AFTER_MS &&
                               (nextEnd == null || num(c.at_ms) < nextEnd));
      if (hit) r.ui_after = { host: hit.host, at_ms: num(hit.at_ms) };
    });
  }
  function uiTag(r, epoch0) {
    if (!r || !r.ui_after) return "";
    return '<span class="stgb-ui-tag" title="' + esc("this stage changed the page: " + r.ui_after.host +
      " at " + fmtWall(epoch0 + r.ui_after.at_ms) + " (+" + fmtMs(r.ui_after.at_ms) + ")") +
      '">&rarr; ui ' + esc(String(r.ui_after.host).replace(/^#/, "")) + "</span>";
  }
  function colorOf(name) {
    let h = 0;
    const s = String(name);
    for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
    return PALETTE[h % PALETTE.length];
  }

  // ------------------------------------------------------------ plain words
  // Every span name the serve emits (stages.span, span_since and add in src/lineinfo_split), in the words a
  // person reads. A row's hover keeps the raw name, so it can still be found in the code.
  const LABELS = {
    // a build's way in
    "project:load": "read the project",
    "project:save": "save the edited files",
    "project:arch": "choose the project's GPU arch",
    "project:index": "update the project's build list",
    "project:stamp": "stamp the project with this build",
    "patches:load": "read the SASS patch stack",
    lock: "take the build lock",
    guard: "check against a build in progress",
    prepare: "prepare the build",
    cancel: "stop the build this one replaces",
    materialize: "write the sources to the build folder",
    deps: "scan the included headers",
    // the same scan on a thread beside a build of a source with no record yet (serve/buildmemo.py AsyncDepScan)
    "deps:beside": "scan the included headers",
    inline_sass: "find the inline SASS blocks",
    memokey: "hash the build inputs",
    memolookup: "look for an identical earlier build",
    build: "build the artifact",
    // the first view (the machine code on screen first), the front end and the compile; phase_a's words depend on
    // which source the first view compiled (phaseAWords)
    phase_a: "compile the first view",
    phase_b: "collect the proof",
    parse: "parse the source",
    collect: "collect the statements to split",
    split: "split the source",
    "split:wait_original": "wait for the original's front end",
    split_compile: "compile the split source",
    nvcc: "run NVCC",
    "nvcc:preproc": "NVCC: preprocess",
    "nvcc:cicc": "NVCC: front end (cicc)",
    "nvcc:ptxas": "NVCC: PTX to machine code (ptxas)",
    verify: "prove the split: compile both, compare the SASS",
    disasm: "disassemble the cubin",
    "parts_view:disasm": "machine-code view: disassemble",
    "parts_view:plr": "machine-code view: line ranges",
    "parts_view:regmap": "machine-code view: register map",
    "parts_view:library": "machine-code view: library functions",
    "parts_view:flow": "machine-code view: data flow",
    "parts_view:latency": "machine-code view: latencies",
    artifact: "assemble the artifact",
    wave: "compile in parallel waves",
    attribute: "map SASS rows to source",
    sections: "read the cubin sections",
    // the phase-A reply
    "reply:park": "keep this build for its proof",
    "reply:view_write": "write the machine-code view",
    "reply:pending": "mark the proof as pending",
    "reply:publish": "publish the first view",
    "reply:entries": "list the kernels",
    // the upgrade
    "upgrade:check": "check the proof request",
    "upgrade:release": "release the build kept for its proof",
    "upgrade:runs": "move the early runs to the verified build",
    // a run's .h5 file
    "h5:prune": "h5: remove the kernel's older run files",
    "h5:attach": "h5: store the file with its run",
    // saving the verified build
    persist: "save the verified build",
    "persist:restore": "re-apply the SASS patches",
    "persist:restore:rebase": "rebase the SASS patches",
    "persist:restore:glue": "re-glue the SASS patches",
    "persist:memo_finalize": "finish the build memo",
    "persist:artifact_write": "serialize the artifact",
    "persist:stage": "write and flush the save's new files",
    "persist:archive": "archive the previous artifact",
    "persist:stack": "put the reset patch stack in place",
    "persist:cubin": "put the new cubin in place",
    "persist:inline_sass_store": "store the inline SASS state",
    "persist:dir_syncs": "sync the directories",
    "persist:tree_record": "record the source tree",
    "persist:prestage": "pre-stage the cubin for the GPU",
    "persist:warmers": "start the cache warmers",
    "persist:index": "update the kernel index",
    "persist:snapshot": "version snapshot",
    "persist:snapshot:proven": "version snapshot: record the proof",
    "persist:snapshot:hash": "version snapshot: hash the files",
    "persist:snapshot:files": "version snapshot: store the files",
    "persist:snapshot:catalog": "version snapshot: update the version catalog",
    "persist:snapshot:store": "version snapshot: write the history store",
    "persist:snapshot:proj": "version snapshot: refresh the version list",
    "persist:rindex:lock": "run index: take its lock",
    "persist:rindex:append": "run index: append the row",
    "persist:rindex:rewrite": "run index: rewrite it",
    "persist:rindex:mirror": "run index: mirror it",
    "persist:rindex:store": "run index: write the history store",
    "persist:rindex:proj": "run index: refresh its view",
    "persist:memo": "record the build memo",
    "persist:runs": "carry the earlier runs over",
    "persist:panes_compare": "compare the panes with the first view",
    "persist:kernels": "list the kernels' resources",
    "persist:local_mem": "read the local memory use",
    "persist:vs_previous": "compare with the previous build",
    "persist:publish": "publish the verified build",
    "persist:proof": "reuse a proof already earned",
    "persist:display_refresh": "refresh the displayed artifact",
    // history files
    history: "write the history",
    "history.load": "history: read",
    "history.lock": "history: take the lock",
    "history.copy": "history: copy the cubin",
    "history.save": "history: save",
    "history.save.stage": "history: stage the write",
    "history.save.replace": "history: replace the file",
    // runs, traces and the GPU boundary
    resolve: "resolve the launch",
    resolve_launch: "resolve the launch",
    resolve_cubin: "find the cubin",
    entry_args: "read the kernel's arguments",
    gpu_catalog: "read the GPU catalog",
    gpu_type: "resolve the GPU type",
    catalog: "read the GPU catalog",
    item: "build the GPU request",
    mcp: "GPU round trip",
    queue: "wait in the GPU queue",
    decode: "decode the results",
    assemble: "assemble the SASS",
    instrument: "instrument the kernel",
    snapshot: "snapshot the trace inputs",
    copytree: "copy the build folder",
    "vtrace-decode": "decode the CUDA trace",
    "import:validate": "check the imported files",
    "import:build": "build the imported kernel",
    "ncu:report": "read the Nsight Compute report",
    "ncu:source": "map the profile to source",
    // ktime and SASS trace
    plan: "plan the timing points",
    mode_pick: "choose the capture mode",
    regplan: "plan the registers",
    shard_build: "build an instrumented shard",
    workflow_batch: "run the shard batch",
    baseline: "time the baseline",
    readback: "read the clocks back",
    identity: "check the instrumented SASS",
    regcount: "read the register count",
    param_append: "append the clock buffer argument",
    frame_grow: "grow the stack frame",
    ktime_build: "build the timing cubins",
    ktime_db: "build the run database",
    ktime_sql: "query the run database",
    ktime_report: "build the timing report",
    sm_side: "decode the SM-side records",
    row_ledger: "write the row ledger",
    memo_store: "store the timing memo",
    doc_dumps: "serialize the report",
    doc_write: "write the report",
    doc_read: "read the report",
    doc_load: "load the report",
    doc_measure: "measure the report",
    blob_mirror: "mirror the report",
    run_catalog: "list the runs",
    sasstrace_plan: "plan the SASS trace",
    sasstrace_build: "build the SASS trace cubin",
    // inline SASS, text edits, plans and latency
    base_copy: "copy the base build",
    store_load: "read the inline SASS state",
    line_translation: "map the edited lines",
    sidecar: "write the patch sidecar",
    stale_check: "check the patch is current",
    version_snapshot: "version snapshot",
    mode_diff_join: "wait for the schedule comparison",
    sched_check: "check the schedule",
    reconcile_sched: "reconcile the control bits",
    oracle: "check against nvdisasm",
    latency: "compute the latencies",
    flow: "compute the data flow",
    replay: "replay the latency model",
    snapshot_read: "read the latency snapshot",
    snapshot_join: "wait for the latency snapshot",
    plan_eval: "evaluate the launch plan",
    plan_eval_lock: "wait for the plan lock",
  };
  const PREFIX_WORDS = [["persist:snapshot:", "version snapshot: "], ["persist:rindex:", "run index: "],
    ["persist:", "save: "], ["parts_view:", "machine-code view: "], ["nvcc:", "NVCC: "], ["history.", "history: "],
    ["w:", "on the GPU machine: "], ["reply:", "reply: "], ["upgrade:", "proof request: "], ["project:", "project: "]];
  // The first view compiles the split source on the default route and the source as written on the other;
  // a source that does not compile answers from the proof's own compile of it (proof_compile_error).
  function phaseAWords(t) {
    const fv = t && obj(t.counters) ? t.counters.first_view : null;
    return fv === "split" ? "compile the split source for the first view"
      : fv === "unsplit" ? "compile the source as written for the first view"
      : fv === "proof_compile_error" ? "compile the source as written, which failed" : LABELS.phase_a;
  }
  // A verbatim build (verify "off", counters.verbatim: pipeline.build_artifact, and its collect in
  // recompile_phased.upgrade) splits and proves nothing: its verify span is its one compile, its phase_b span
  // collects a build that had already ended, and its phased reply parks the build for its save, not for a proof.
  const VERBATIM_WORDS = { verify: "compile the source as written (no split, no proof)",
                           phase_b: "collect the finished build (nothing to prove)",
                           "reply:park": "keep this build for its save",
                           "reply:pending": "mark the save as pending",
                           "upgrade:check": "check the collect request",
                           "upgrade:release": "release the build kept for its save",
                           "upgrade:runs": "move the early runs to the saved build",
                           persist: "save the build",
                           "persist:publish": "publish the build",
                           "persist:snapshot:proven": "version snapshot: look for a version of the same bytes" };
  const verbatimIn = (t) => !!(t && obj(t.counters) && t.counters.verbatim);
  // a quick build (counters.quick beside verbatim) also compiles its split once, for its line table
  const QUICK_VERIFY = "compile the source and its split once, compare the SASS (no proof)";
  const verbatimLabel = (name) => Object.prototype.hasOwnProperty.call(VERBATIM_WORDS, name) ? VERBATIM_WORDS[name]
    : name.startsWith("upgrade:") ? "collect request: " + name.slice(8).replace(/[_:.]+/g, " ") : null;
  // in the patch op the inline_sass span is the whole patch, not a build's scan for the blocks
  const labelIn = (t, name) => name === "phase_a" ? phaseAWords(t)
    : name === "verify" && verbatimIn(t) && t.counters.quick ? QUICK_VERIFY
    : verbatimIn(t) && verbatimLabel(name) ? verbatimLabel(name)
    : name === "inline_sass" && t && t.op === "inline_sass" ? "patch the __sass__ blocks" : label(name);
  /** A span name in plain words; a name this table lacks keeps its own spelling. */
  function label(name) {
    name = String(name == null ? "?" : name);
    if (Object.prototype.hasOwnProperty.call(LABELS, name)) return LABELS[name];
    for (const [p, w] of PREFIX_WORDS)
      if (name.startsWith(p)) return w + name.slice(p.length).replace(/[_:.]+/g, " ");
    return name.replace(/_/g, " ");
  }

  // Pure: the harness pins tiling here instead of scraping widths from HTML.
  function model(t) {
    if (!t || typeof t !== "object") return null;
    const roll = (t.rollup && typeof t.rollup === "object") ? t.rollup : {};
    const bar = Array.isArray(t.bar) ? t.bar : [];
    const total = Math.max(num(t.total_ms), 0);

    const segs = [];
    let sum = 0;
    const inBar = Object.create(null);
    bar.forEach((b) => {
      if (!b || typeof b !== "object") return;
      const ms = num(b.ms);
      if (ms < 0) return;
      const name = String(b.name == null ? "?" : b.name);
      const r = (roll[name] && typeof roll[name] === "object") ? roll[name] : null;
      const union = r ? num(r.ms) : 0;
      const summed = r ? num(r.sum_ms) : 0;
      sum += ms;
      inBar[name] = true;
      segs.push({ name, ms, pct: 0,
                  remote: !!(r && r.src === "remote"),
                  n: r ? num(r.n) : 0, union_ms: union, sum_ms: summed,
                  par: (union > 0 && summed > 0) ? summed / union : 0,
                  color: colorOf(name) });
    });

    // The server's max(total - sum(bar), 0), recomputed when missing so the bar still tiles.
    const other = Math.max(
      t.other_ms == null ? total - sum : num(t.other_ms), 0);
    // The bar's own extent: spans exceeding total_ms would overflow the track and hide the tail.
    const den = sum + other;
    if (den > 0) {
      let acc = 0;
      segs.forEach((s) => { s.pct = s.ms / den * 100; acc += s.pct; });
      segs.push({ name: "other", ms: other, pct: Math.max(100 - acc, 0),
                  other: true, remote: false, n: 0, union_ms: other,
                  sum_ms: 0, par: 0, color: null });
    }

    // First-observation order reads like the pipeline (stages.compact() does the same).
    const rows = Object.keys(roll).map((name) => {
      const r = roll[name] || {};
      const union = num(r.ms), summed = num(r.sum_ms);
      return { name, ms: union, n: num(r.n), sum_ms: summed,
               par: (union > 0 && summed > 0) ? summed / union : 0,
               remote: r.src === "remote", src: r.src || "host",
               detail: !inBar[name], color: colorOf(name) };
    });

    // timings.host (queue wait, pipe round trip, history tail) never tiles with the worker bar, but a 100 ms op that
    // sat 40 s in a queue must show it: own rows, own total.
    const hostBlk = (t.host && typeof t.host === "object") ? t.host : null;
    const hostRows = [];
    let host_ms = 0;
    if (hostBlk) {
      Object.keys(hostBlk).forEach((k) => {
        // queue_capacity_ms is a part of queue_ms, not a block of its own
        if (k === "total_ms" || k === "queue_capacity_ms") return;
        const ms = num(hostBlk[k]);
        if (ms > 0) { hostRows.push({ name: k, ms }); host_ms += ms; }
      });
      if (num(hostBlk.total_ms) > 0) host_ms = num(hostBlk.total_ms);
    }
    const counters = (t.counters && typeof t.counters === "object")
      ? t.counters : null;
    return { op: t.op == null ? "" : String(t.op),
             total_ms: total, bar_ms: sum, other_ms: other,
             segs, rows, counters, hostRows, host_ms,
             partial: t.partial === true, truncated: t.truncated === true,
             drawable: den > 0 };
  }

  // ------------------------------------------------------------------- text
  const REMOTE_GPU = "GPU round trip, as the GPU machine reports it";
  const stageLabel = (s) => s.remote && s.name === "gpu" ? REMOTE_GPU : s.name;
  const remoteTitle = (s) => s.name === "gpu"
    ? "The GPU machine's own report of the round trip: queue, cold start, run and results; not the time " +
      "the GPU was busy"
    : s.name === "queue"
      ? "The GPU machine's report of its queue wait, already inside the GPU round trip, so not to be added again"
      : "Reported by the GPU machine; for a batch it may describe only the last item";

  function segTitle(s) {
    const head = s.other
      ? "untimed — " + fmtMs(s.ms) + " (" + pctStr(s.pct) + ")\n" +
        "time between the timed stages"
      : stageLabel(s) + " — " + fmtMs(s.ms) + " (" + pctStr(s.pct) + ")";
    const bits = [head];
    if (s.remote)
      bits.push(remoteTitle(s));
    // A stage can enter the bar more than once (verify disassembles twice): these lines describe the stage across all spans.
    if (s.par > 1)
      bits.push("stage " + s.name + ": " + s.n + " spans, " + fmtMs(s.sum_ms) +
                " summed across threads / " + fmtMs(s.union_ms) + " wall = " +
                parStr(s.par) + " parallel");
    else if (s.n > 1)
      bits.push("stage " + s.name + ": " + s.n + " spans, " +
                fmtMs(s.union_ms) + " wall in total");
    return bits.join("\n");
  }

  function ariaText(m) {
    const parts = m.segs.map((s) => stageLabel(s) + " " + fmtMs(s.ms));
    return "stage timings" + (m.op ? " for " + m.op : "") + ": " +
      (parts.length ? parts.join(", ") + "; " : "") +
      "total " + fmtMs(m.total_ms) + (m.partial ? " (stopped early)" : "");
  }

  // Injected once: this loads on pages whose stylesheet it does not own.
  const CSS_ID = "stagebar-css";
  const CSS = `
.stgb { display:inline-block; vertical-align:middle; }
/* Closed it is an inline chip on the status line; OPEN it becomes a block, so
   the rollup drops onto its own line instead of dragging the sentence it sits
   in down to its own baseline. Same shape as the existing .ed-stderr details
   in the status strip, which already expands in flow (the strip is
   max-height + overflow:auto), so nothing here can be clipped away. */
.stgb[open] { display:block; }
.stgb > summary { list-style:none; cursor:pointer; display:inline-flex;
  align-items:center; gap:6px; padding:0 2px; border-radius:5px; }
.stgb > summary::-webkit-details-marker { display:none; }
.stgb > summary::after { content:"\\25B8"; color:var(--muted); font-size:max(min(9px, var(--chrome-floor, 10px)), calc(9px * var(--chrome-scale, 1))); }
.stgb[open] > summary::after { content:"\\25BE"; }
.stgb > summary:hover, .stgb > summary:focus-visible { background:#1f6feb1f; }
.stgb-track { display:inline-flex; width:170px; height:7px; border-radius:4px;
  overflow:hidden; background:var(--bg2); border:1px solid var(--border); }
/* min-width keeps a real-but-tiny stage visible; a stage that took ZERO whole
   ms gets no pixel, or a pipeline with a few instant stages would spend its
   track on segments that measured nothing (a real recompile has two). */
.stgb-seg { height:100%; min-width:1px; }
.stgb-seg.stgb-zero { min-width:0; }
.stgb-seg.stgb-other { background-color:var(--chip);
  background-image:repeating-linear-gradient(135deg,var(--muted) 0 2px,transparent 2px 5px); }
.stgb-seg.stgb-remote {
  background-image:repeating-linear-gradient(45deg,#00000073 0 2px,transparent 2px 4px); }
.stgb-seg.stgb-e2e-gap {
  background-image:repeating-linear-gradient(135deg,#00000080 0 2px,transparent 2px 5px); }
.stgb-e2e { margin-right:4px; }
.stgb-total { color:var(--muted); font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
.stgb-total b { color:var(--fg); }
.stgb-flag { font-size:max(min(9.5px, var(--chrome-floor, 10px)), calc(9.5px * var(--chrome-scale, 1))); font-weight:700; letter-spacing:.05em;
  text-transform:uppercase; padding:1px 6px; border-radius:8px;
  color:var(--warn); background:#bb800022; border:1px solid #bb800055; }
.stgb.stgb-partial .stgb-track { border-color:#bb8000aa; border-right:2px dashed var(--warn); }
.stgb-body { margin:5px 0 2px; padding:5px 9px; background:var(--bg2);
  border:1px solid var(--border); border-radius:6px; max-width:70ch;
  white-space:normal; }
.stgb-tab { border-collapse:collapse; font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
.stgb-tab th { text-align:left; color:var(--muted); font-weight:600;
  text-transform:uppercase; font-size:max(min(9px, var(--chrome-floor, 10px)), calc(9px * var(--chrome-scale, 1))); letter-spacing:.05em;
  padding:0 10px 3px 0; border-bottom:1px solid var(--border); }
.stgb-tab td { padding:2px 10px 2px 0; border-bottom:1px solid color-mix(in srgb, var(--border) 33%, transparent);
  white-space:nowrap; }
.stgb-tab td.stgb-num { text-align:right; }
/* the loop timeline table (requestsHtml): full strip width, fixed columns */
.stgb-prof { display:block; max-width:100%; overflow-x:auto; margin:4px 0; }
.stgb-ptab { width:100%; table-layout:fixed; border-collapse:collapse;
  font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); font-variant-numeric:tabular-nums; }
.stgb-ptab th { text-align:left; color:var(--muted); font-weight:600; padding:2px 6px 2px 0;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.stgb-ptab td { padding:2px 6px 2px 0; border-bottom:1px solid color-mix(in srgb, var(--border) 33%, transparent); white-space:nowrap;
  overflow:hidden; text-overflow:ellipsis; vertical-align:middle; }
.stgb-ptab th.stgb-num, .stgb-ptab td.stgb-num { text-align:right; }
.stgb-c-name { width:22%; } .stgb-c-tl { width:35%; } .stgb-c-num { width:8%; } .stgb-c-kb { width:8%; } .stgb-c-clock { width:11%; }
.stgb-clock { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.stgb-ui-row td:first-child { border-left:3px solid currentColor; padding-left:.35em; font-weight:600; }
.stgb-ui-tag { font-size:.85em; opacity:.85; margin-left:.4em; white-space:nowrap; }
.stgb-body.stgb-body-wide { max-width:none; }
.stgb-c-r { width:11%; }
.stgb-pname { margin-left:4px; }
.stgb-ptag { display:inline-block; font-size:0.85em; line-height:1.3; padding:0 4px; margin-right:3px;
  border-radius:3px; background:var(--chip); color:var(--muted); vertical-align:middle; }
.stgb-ptag-warn { background:#bb800055; color:var(--fg); }
.stgb-ptag-bad { background:#f8514955; color:var(--fg); }
.stgb-prow-span td { color:var(--muted); }
.stgb-tl { display:block; position:relative; height:8px; background:var(--chip); border-radius:2px; margin:3px 0; }
.stgb-tlbar { position:absolute; top:0; height:8px; border-radius:2px; background:var(--accent); }
.stgb-tlspan .stgb-tlbar { background:var(--muted2); }
.stgb-tlafter .stgb-tlbar { background:var(--ok); }
.stgb-tlmark { position:absolute; top:-2px; width:1px; height:12px; background:#f0883e; }
.stgb-pdet { margin:3px 0; } .stgb-pdet > summary { cursor:pointer; color:var(--muted); }
.stgb-dl { font-size:0.9em; margin-left:6px; }
.stgb-swatch { display:inline-block; width:8px; height:8px; border-radius:2px;
  margin-right:6px; vertical-align:middle; }
.stgb-swatch.stgb-other {
  background-image:repeating-linear-gradient(135deg,var(--muted) 0 2px,transparent 2px 5px); }
.stgb-note { color:var(--muted); font-size:max(min(10.5px, var(--chrome-floor, 10px)), calc(10.5px * var(--chrome-scale, 1))); line-height:1.5;
  margin-top:4px; }
.stgb-remote-tag { color:var(--warn); }
.stgb-host-tag { color:var(--cyan); }
.stgb-swatch.stgb-host { background:var(--bg2); border:1px solid var(--cyan); }
.stgb-detail-tag { color:var(--muted); }
.stgb-cnt { display:inline-block; padding:1px 7px; border-radius:9px;
  border:1px solid var(--border); color:var(--muted); font-size:max(min(10.5px, var(--chrome-floor, 10px)), calc(10.5px * var(--chrome-scale, 1)));
  margin:4px 4px 0 0; }
/* a build's panel: the critical-path line is the summary, the tables open under it */
.stgb.stgb-cp { display:block; }
.stgb-cp > summary { display:flex; flex-wrap:wrap; align-items:center; gap:2px 6px; padding:2px 4px; line-height:1.6; }
.stgb-cp-track { width:110px; flex:none; }
.stgb-cp-total, .stgb-bk { white-space:nowrap; }
.stgb-cp-total b, .stgb-bk b { color:var(--fg); font-variant-numeric:tabular-nums; }
.stgb-bk { cursor:help; }
.stgb-bk .stgb-swatch { margin-right:3px; }
.stgb-plus { color:var(--muted); }
/* the stage tables: a label that wraps, its place on the op's clock, then the numbers */
.stgb-st { width:100%; table-layout:fixed; border-collapse:collapse; font-variant-numeric:tabular-nums; }
.stgb-st th { text-align:left; color:var(--muted); font-weight:600; padding:2px 6px 2px 0; white-space:nowrap; }
.stgb-st td { padding:2px 6px 2px 0; vertical-align:middle;
  border-bottom:1px solid color-mix(in srgb, var(--border) 33%, transparent); }
.stgb-st th.stgb-num, .stgb-st td.stgb-num { text-align:right; white-space:nowrap; }
.stgb-st td.stgb-what { overflow-wrap:anywhere; }
.stgb-st tr.stgb-head td { font-weight:600; border-top:1px solid var(--border); }
.stgb-st tr.stgb-sub td { color:var(--muted); }
.stgb-st .stgb-w-what { width:42%; } .stgb-st .stgb-w-tl { width:32%; }
.stgb-st .stgb-w-ms { width:10%; } .stgb-st .stgb-w-n { width:6%; } .stgb-st .stgb-w-par { width:10%; }
.stgb-st.stgb-pieces .stgb-w-what { width:50%; } .stgb-st.stgb-pieces .stgb-w-tl { width:36%; }
.stgb-st.stgb-pieces .stgb-w-ms { width:14%; }
.stgb-tag { display:inline-block; font-size:0.85em; line-height:1.3; padding:0 4px; margin-left:4px;
  border-radius:3px; background:var(--chip); color:var(--muted); vertical-align:middle; white-space:nowrap; }
.stgb-leg { margin-top:10px; }
.stgb-leghead { margin:2px 0 3px; }
.stgb-leghead span { color:var(--muted); }
.stgb-more { margin-top:10px; }
.stgb-more > summary { cursor:pointer; color:var(--muted); }
`;
  function ensureCss() {
    if (typeof document === "undefined" || !document.head) return;
    if (document.getElementById(CSS_ID)) return;
    const st = document.createElement("style");
    st.id = CSS_ID;
    st.textContent = CSS;
    document.head.appendChild(st);
  }

  // ----------------------------------------------------------- stage tables
  // Union length of [a, b) intervals.
  function unionMs(iv) {
    const s = iv.filter(([a, b]) => b > a).sort((x, y) => x[0] - y[0]);
    let sum = 0, end = -Infinity;
    s.forEach(([a, b]) => { if (b > end) { sum += b - Math.max(a, end); end = b; } });
    return sum;
  }
  // A row's place on its clock: one bar per interval, the clock's [0, total).
  function tlHtml(iv, total, color, title) {
    const den = Math.max(1, num(total));
    let bars = "";
    iv.slice(0, 48).forEach(([a, b]) => {
      const left = Math.min(100, Math.max(0, a / den * 100));
      const width = Math.min(100 - left, Math.max(0.4, (b - a) / den * 100));
      bars += '<span class="stgb-tlbar" style="left:' + left.toFixed(2) + "%;width:" + width.toFixed(2) + "%" +
        (color ? ";background:" + color : "") + '"></span>';
    });
    return '<span class="stgb-tl"' + (title ? ' title="' + esc(title) + '"' : "") + ">" + bars + "</span>";
  }
  const ROWS_MIN_UNTIMED_MS = 20;

  // One op's spans as a tree: a row per (parent, name, thread), nested under its parent, with the union of its
  // intervals, how many ran and how parallel they were. Names the rollup holds without a span (nvcc's own phases,
  // the remote worker's stages) hang under the row their prefix names, else at the end. Pure.
  function stageRows(t) {
    t = obj(t) || {};
    const roll = obj(t.rollup) || {};
    const useSpans = Array.isArray(t.spans) && t.spans.length && t.truncated !== true;
    const list = (useSpans ? t.spans : (Array.isArray(t.bar) ? t.bar : [])).filter(obj);
    const groups = [], byKey = new Map();
    list.forEach((sp) => {
      const name = String(sp.name == null ? "?" : sp.name);
      const parent = useSpans && sp.parent != null ? String(sp.parent) : "";
      const off = useSpans && !!sp.off;
      const key = parent + "\u0000" + (off ? 1 : 0) + "\u0000" + name;
      let g = byKey.get(key);
      if (!g) {
        g = { name, parent, off, first: num(sp.at), iv: [], n: 0, sum: 0 };
        byKey.set(key, g); groups.push(g);
      }
      const a = num(sp.at), ms = Math.max(0, num(sp.ms));
      g.iv.push([a, a + ms]); g.n += 1; g.sum += ms;
      if (a < g.first) g.first = a;
    });
    const groupsOf = new Map();
    groups.forEach(g => groupsOf.set(g.name, (groupsOf.get(g.name) || 0) + 1));
    groups.forEach((g) => {
      g.ms = unionMs(g.iv);
      const r = obj(roll[g.name]);
      // The rollup holds a stage's union, count and sum at full precision, where each span is cut to whole ms (a
      // hundred 0.9 ms spans read 0 ms each), and without the span list the bar is only a sample. A name that is one
      // row takes the rollup's figures; a name split across parents keeps each part's own spans.
      if (r && (!useSpans || groupsOf.get(g.name) === 1)) {
        g.ms = num(r.ms); g.n = num(r.n) || g.n; g.sum = r.sum_ms != null ? num(r.sum_ms) : g.ms;
      }
      g.remote = !!(r && r.src === "remote");
    });
    const named = new Set(groups.map(g => g.name));
    Object.keys(roll).forEach((name) => {
      const r = obj(roll[name]);
      if (!r || named.has(name)) return;
      const cut = name.lastIndexOf(":");
      const pre = cut > 0 ? name.slice(0, cut) : "";
      groups.push({ name, parent: pre && named.has(pre) ? pre : "", off: false, first: Infinity, iv: [],
                    ms: num(r.ms), n: num(r.n), sum: num(r.sum_ms) || num(r.ms), remote: r.src === "remote" });
    });
    const firstOf = new Map();
    groups.forEach((g) => { const f = firstOf.get(g.name); if (!f || g.first < f.first) firstOf.set(g.name, g); });
    const kids = new Map();
    groups.forEach((g) => { if (g.parent && named.has(g.parent)) (kids.get(g.parent) || kids.set(g.parent, []).get(g.parent)).push(g); });
    const byFirst = (a, b) => a.first - b.first;
    const rows = [], placed = new Set();
    const visit = (g, depth) => {
      if (placed.has(g)) return;
      placed.add(g);
      // a row that took no whole ms is left out, and its children move up to its place
      const show = Math.round(g.ms) > 0;
      if (show) rows.push({ name: g.name, label: labelIn(t, g.name), depth, ms: g.ms, n: g.n, iv: g.iv,
                            par: g.ms > 0 && g.sum > g.ms * 1.05 ? g.sum / g.ms : 0,
                            off: g.off && !g.parent, remote: g.remote });
      if (firstOf.get(g.name) === g)
        (kids.get(g.name) || []).slice().sort(byFirst).forEach(c => visit(c, show ? depth + 1 : depth));
    };
    groups.filter(g => !g.parent || !named.has(g.parent)).sort(byFirst).forEach(g => visit(g, 0));
    groups.slice().sort(byFirst).forEach(g => visit(g, 0));
    return rows;
  }

  // Which bucket each path segment of a leg feeds (cpModel), so the op's own row shows its critical path.
  const BUILD_MAP = { prepare: "prepare", split: "front end", compile: "compile", disasm: "compile", reply: "compile",
                      proof: "wait for proof", save: "save",
                      pre: "prepare", post: "compile", encode: "compile", other: "compile" };
  // a build that also collects its proof and saves in the same request (the synchronous route) ends like an upgrade
  const SYNC_MAP = Object.assign({}, BUILD_MAP, { reply: "save", post: "save", encode: "save" });
  const UPGRADE_MAP = { proof: "wait for proof", save: "save", reply: "save",
                        pre: "wait for proof", post: "save", encode: "save", other: "save" };
  // the inline SASS patch request is one bucket, whatever its stages
  const PATCH_MAP = { pre: "patch", post: "patch", encode: "patch", other: "patch" };
  const pathOf = (t) => (Array.isArray(t.path) ? t.path.filter(p => obj(p) && typeof p.name === "string") : []);
  const mapFor = (kind, path) => kind === "patch" ? PATCH_MAP : kind === "upgrade" ? UPGRADE_MAP
    : path.some(p => p.name === "proof" || p.name === "save") ? SYNC_MAP : BUILD_MAP;
  const HOST_POST = ["dispatch_ms", "exptree_ms", "ledger_ms", "other_ms"];
  const HOST_LABEL = {
    accept_ms: "receive the request", admit_ms: "admit the request",
    queue_ms: "waiting for this kernel's earlier request", queue_capacity_ms: "waiting for a free server slot",
    history_ms: "read the kernel's history", dispatch_ms: "hand the op to its worker and back",
    exptree_ms: "record the result in the history", ledger_ms: "save the build timings", other_ms: "untimed",
  };
  const kindOf = (t) => /_upgrade$/.test(String(t.op || "")) || (pathOf(t)[0] || {}).name === "proof"
    ? "upgrade" : "build";
  // The blocks before the worker, with the queue cut in two where the serve says part of it waited for a slot.
  function hostPre(host) {
    const cap = Math.min(num(host.queue_ms), Math.max(0, num(host.queue_capacity_ms)));
    return [["accept_ms", num(host.accept_ms)], ["admit_ms", num(host.admit_ms)],
            ["queue_ms", num(host.queue_ms) - cap], ["queue_capacity_ms", cap], ["history_ms", num(host.history_ms)]];
  }

  // A stopped op (killed, or out of time) recorded its stages up to its last checkpoint; the server's clock ran on.
  const STOPPED = "after the last recorded stage, until it stopped";
  const STOPPED_TITLE = "The op stopped (it was stopped, or it ran out of time) after its last recorded stage: " +
    "this is the time from that stage to the stop.";
  const stoppedNote = (what) => "This " + what + " stopped early (it was stopped, or it ran out of time), so these " +
    "are its stages up to the stop, and its total is when it stopped, not when it would have finished.";
  const cutNote = (what) => "The server kept only part of this " + what + "'s stage list, so each row is that " +
    "stage's total, without the nesting.";
  // The host blocks as rows, before the worker and then after it. Every block shows, so the rows add up to the host's
  // total: the untimed rest shows from 20 ms, and a smaller one rides the hand-off beside it. A stopped op's
  // hand-off holds its tail after the last recorded stage, so it is named as that.
  function hostRowsOf(t) {
    const host = obj(t.host) || {};
    // A small rest rides the hand-off where the host timed one. With none it is a row of its own at any size,
    // since no hand-off row is made up to carry it.
    const handoff = finite(host.dispatch_ms);
    const small = handoff && num(host.other_ms) < ROWS_MIN_UNTIMED_MS ? num(host.other_ms) : 0;
    const word = (k) => k === "other_ms" ? ["the server, untimed", HOST_TITLE[k] + " (" + k + ")"]
      : k !== "dispatch_ms" ? [HOST_LABEL[k], HOST_TITLE[k] + " (" + k + ")"]
      : t.partial ? [STOPPED, STOPPED_TITLE] : hostOnly(t) ? [BLIND_WORKER, BLIND_WORKER_TITLE]
      : [HOST_LABEL[k], HOST_TITLE[k] + " (" + k + ")"];
    return [...hostPre(host), ...HOST_POST.map(k => [k, k === "dispatch_ms" ? num(host[k]) + small
                                                       : k === "other_ms" ? num(host[k]) - small : num(host[k])])]
      .filter(([k, v]) => Math.round(v) > 0 && (k !== "other_ms" || !handoff || v >= ROWS_MIN_UNTIMED_MS))
      .map(([k, v]) => ({ key: k, ms: v, label: word(k)[0], title: word(k)[1] }));
  }
  // A reply whose worker kept no stages (the serve's stage timings off) still carries the host's blocks: its
  // hand-off block is then the worker's whole time, not a hand-off.
  const hostOnly = (t) => !!obj(t.host) && !(num(t.total_ms) > 0) && !pathOf(t).length &&
    !(Array.isArray(t.bar) && t.bar.length) && !(Array.isArray(t.spans) && t.spans.length);
  const BLIND_WORKER = "the op on its worker (no breakdown)";
  const BLIND_WORKER_TITLE = "The worker kept no record of its stages, so this is its whole time, from the " +
    "hand-off to its answer.";

  /** One op's server stages as a table (the tree of stageRows, the untimed rest, the blocks around the worker). */
  function stageTableHtml(t, opts) {
    t = obj(t);
    if (!t) return "";
    opts = opts || {};
    const total = Math.max(num(t.total_ms), 0);
    const rows = stageRows(t);
    const host = obj(t.host) || {};
    const ms = (v) => '<td class="stgb-num">' + esc(fmtMs(v)) + "</td>";
    let body = "";
    // The op's own row: its total and, where the serve cut one, its critical path on the op's clock.
    const kind = opts.kind || kindOf(t);
    const path = pathOf(t);
    const map = mapFor(kind, path);
    if (total > 0) {
      let bars = "", at = 0;
      const den = Math.max(1, total);
      path.forEach((p) => {
        const w = Math.max(0, num(p.ms));
        const b = map[p.name] || map.other;
        if (w > 0) bars += '<span class="stgb-tlbar" style="left:' + (at / den * 100).toFixed(2) + "%;width:" +
          (w / den * 100).toFixed(2) + "%;background:" + BUCKET_COLOR[b] + '" title="' +
          esc(segLabel(kind, p.name, path, false, verbatimIn(t)) + " " + fmtMs(w)) + '"></span>';
        at += w;
      });
      if (!bars) bars = '<span class="stgb-tlbar" style="left:0%;width:100%"></span>';
      body += '<tr class="stgb-head"><td class="stgb-what">' + esc(opts.title || "the op") + "</td>" +
        '<td><span class="stgb-tl">' + bars + "</span></td>" + ms(total) + "<td></td><td></td></tr>";
    }
    rows.forEach((r) => {
      const tags = (r.off ? '<span class="stgb-tag" title="ran on a helper thread, beside the rows around it">' +
                     "in parallel</span>" : "") +
        (r.remote ? '<span class="stgb-tag stgb-remote-tag" title="' + esc(remoteTitle(r)) + '" data-tip="help">' +
                     "remote</span>" : "");
      const words = r.remote && r.name === "gpu" ? REMOTE_GPU : r.label;
      body += "<tr><td class=\"stgb-what\" style=\"padding-left:" + (r.depth * 1.1).toFixed(1) + 'em" title="' +
        esc(r.name) + '">' + esc(words) + (tags ? " " + tags : "") + "</td>" +
        "<td>" + (r.iv.length ? tlHtml(r.iv, total) : "") + "</td>" + ms(r.ms) +
        '<td class="stgb-num">' + (r.n > 1 ? "&times;" + r.n : "") + "</td>" +
        '<td class="stgb-num">' + (r.par > 1 ? esc(parStr(r.par)) : "") + "</td></tr>";
    });
    const other = Math.max(0, t.other_ms == null ? 0 : num(t.other_ms));
    if (other >= ROWS_MIN_UNTIMED_MS)
      body += '<tr class="stgb-sub"><td class="stgb-what" title="time between the timed stages">untimed</td><td></td>' +
        ms(other) + "<td></td><td></td></tr>";
    // opts.extra: rows another clock timed inside this op (the inline SASS engine's own timers), as one group of the
    // same table, so the op still has one table. They split a row above, so they are not added to any total.
    const ex = obj(opts.extra);
    const exRows = ex && Array.isArray(ex.rows) ? ex.rows.filter(r => obj(r) && Math.round(num(r.ms)) > 0) : [];
    if (exRows.length) {
      body += '<tr class="stgb-head"><td class="stgb-what"' + (ex.tip ? ' title="' + esc(ex.tip) + '"' : "") + ">" +
        esc(ex.title || "inside the op") + "</td><td></td>" + (finite(ex.ms) ? ms(ex.ms) : "<td></td>") +
        "<td></td><td></td></tr>";
      exRows.forEach((r) => {
        body += '<tr><td class="stgb-what" style="padding-left:1.1em" title="' + esc(r.title || r.name || "") + '">' +
          esc(r.label || r.name || "?") + "</td><td></td>" + ms(r.ms) + "<td></td><td></td></tr>";
      });
    }
    // the blocks around the worker: before it (the request's way in) and after it (the history tail)
    const hostRows = hostRowsOf(t);
    if (hostRows.length) {
      body += '<tr class="stgb-head"><td class="stgb-what">around the op, in the server</td><td></td>' +
        ms(hostRows.reduce((a, r) => a + r.ms, 0)) + "<td></td><td></td></tr>";
      hostRows.forEach((r) => {
        body += '<tr><td class="stgb-what" style="padding-left:1.1em" title="' + esc(r.title) + '">' +
          esc(r.label) + "</td><td></td>" + ms(r.ms) + "<td></td><td></td></tr>";
      });
    }
    if (!body) return "";
    return '<table class="stgb-st"><colgroup><col class="stgb-w-what"><col class="stgb-w-tl"><col class="stgb-w-ms">' +
      '<col class="stgb-w-n"><col class="stgb-w-par"></colgroup><thead><tr><th>stage</th>' +
      '<th title="where it ran on the op\'s own clock">when</th>' +
      '<th class="stgb-num" title="wall time; overlapping spans of one row count once">ms</th>' +
      '<th class="stgb-num" title="how many times it ran">n</th>' +
      '<th class="stgb-num" title="its time summed across threads, over its wall time">parallel</th>' +
      "</tr></thead><tbody>" + body + "</tbody></table>";
  }

  // ------------------------------------------------- a build's critical path
  // The buckets, in the order the build reaches them; "browser" holds every stretch the browser had the build.
  // "before the build" is a Run press that built first: its clock starts at the click, ahead of the build. "patch" is
  // the inline SASS patch request of a build with __sass__ blocks, whose panes show only once it is done.
  const BUCKETS = ["before the build", "prepare", "front end", "compile", "wait for proof", "save", "patch", "browser"];
  const BUCKET_TITLE = {
    "before the build": "before the build: from your click to the build's start, which reads and saves the " +
      "launch plan first.",
    prepare: "prepare: getting the build ready before the compiler starts: the request leaving the browser, the " +
      "server's queue and history read, saving the files, scanning headers and hashing the inputs.",
    "front end": "front end: parsing, collecting and splitting the source before the split compile can start.",
    compile: "compile: compiling the split source, building the machine-code view and the reply.",
    "wait for proof": "wait for proof: waiting for the proof, which compiles the original and the split source " +
      "side by side and compares their SASS.",
    save: "save: saving the verified build (artifact, cubin, version snapshot) and building its reply.",
    patch: "patch: the inline SASS patch, which puts your __sass__ blocks into the build's machine code, schedules " +
      "and checks them, and saves the patched version (with an armed run, it runs it too).",
    browser: "browser: the requests and replies on the wire, reading the replies and painting the panes.",
  };
  const BUCKET_COLOR = {
    "before the build": "var(--info2)", prepare: "var(--muted2)", "front end": "var(--cyan)", compile: "var(--accent)",
    "wait for proof": "var(--warn)", save: "var(--purple)", patch: "var(--ok)", browser: "var(--pink)",
  };
  // A verbatim build's line in its own words (VERBATIM_WORDS has its table's): what waits on phase B waits for the
  // build's one compile of the source as written, and the save keeps a build that nothing proved. The buckets keep
  // their keys inside the model; only the names and titles it hands out change (its pieces: segLabel's VERBATIM_SEG).
  const VERBATIM_BUCKET = { "wait for proof": "wait for the build" };
  const VERBATIM_BUCKET_TITLE = {
    compile: "compile: compiling the source as written, building the machine-code view and the reply.",
    "wait for proof": "wait for the build: waiting for the one compile of the source as written, which runs beside " +
      "the request; nothing is split or proved.",
    save: "save: saving the build (artifact, cubin, version snapshot) and building its reply.",
  };
  const BUILD_RE = /\/api\/(recompile|project_build|rebuild)$/;
  const UPGRADE_RE = /\/api\/(recompile_upgrade|project_build_upgrade)$/;
  const PATCH_RE = /\/api\/inline_sass$/;
  // The names the bar falls back to when an op carries no path: what gets the build ready.
  const PREP = new Set(["project:load", "project:save", "project:arch", "patches:load", "lock", "guard", "prepare",
    "cancel", "materialize", "deps", "inline_sass", "memokey", "memolookup"]);
  function barBucket(kind, name) {
    if (kind === "patch") return "patch";
    if (name === "phase_b") return "wait for proof";
    if (kind === "upgrade") return "save";
    if (PREP.has(name)) return "prepare";
    if (name === "parse" || name === "collect" || name === "split") return "front end";
    if (/^persist/.test(name) || name === "project:stamp") return "save";
    return "compile";
  }
  const SEG_LABEL = {
    build: { prepare: "get the build ready", split: "parse, collect and split the source",
             compile: "compile the split source", disasm: "build the machine-code view",
             proof: "wait for the proof", save: "save the verified build", reply: "build the reply" },
    upgrade: { proof: "wait for the proof", save: "save the verified build", reply: "build the reply" },
  };
  // a verbatim build's phase B is its one compile, already over, and its save keeps a build nothing proved
  const VERBATIM_SEG = { proof: "wait for the build", save: "save the build" };
  function segLabel(kind, name, path, failed, verbatim) {
    if (verbatim && Object.prototype.hasOwnProperty.call(VERBATIM_SEG, name)) return VERBATIM_SEG[name];
    // a failed build has no machine-code view: what follows its split compile is the error's own work
    if (failed && kind === "build" && name === "disasm") return "after the split compile";
    // phase A of the source as written is one compile
    if (kind === "build" && name === "compile" && !(path || []).some(p => p.name === "split")) return "compile the source";
    return (SEG_LABEL[kind] || {})[name] || label(name);
  }

  // A leg's server time, in its order: the host blocks before the worker, the worker's path (or its bar), the host
  // blocks after it, then the reply's encoding (the handler's own time past the server's account). `rest` names the
  // part of the request's window the server's account leaves: the wire, a stopped op's tail, or, for a reply that
  // carried no breakdown and no server time, the whole wait.
  const BLIND = "waiting for the server (its reply carried no breakdown)";
  const WIRE = "on the wire: the request and the reply's first byte";
  const pieceWords = (r) => r.key === "other_ms" ? "untimed" : r.label;
  function legSegs(L, failed) {
    const out = [];
    const push = (bucket, words, ms) => { if (num(ms) > 0) out.push({ bucket, label: words, ms: num(ms) }); };
    const t = obj(L.stages);
    // a reply without a breakdown waits in the bucket its request is for
    const blind = L.kind === "upgrade" ? "wait for proof" : L.kind === "patch" ? "patch" : "compile";
    if (!t) {
      // the server's time, as far as the reply told it, is one wait
      push(blind, BLIND, Math.max(num(L.server_ms), num(L.handler_ms)));
      out.rest = out.length ? { bucket: "browser", label: WIRE } : { bucket: blind, label: BLIND };
      return out;
    }
    const host = obj(t.host) || {};
    const path = pathOf(t);
    let map = mapFor(L.kind, path);
    const srv = (bucket, words, ms) => push(bucket, "server: " + words, ms);
    hostPre(host).forEach(([k, v]) => srv(map.pre, HOST_LABEL[k], v));
    const posts = hostRowsOf(t).filter(r => HOST_POST.includes(r.key));
    let worker;
    if (hostOnly(t)) {
      // the worker kept no stages: its whole block is one wait, and the history tail after it waits with it
      posts.forEach(r => r.key === "dispatch_ms" ? push(blind, BLIND, r.ms) : srv(blind, pieceWords(r), r.ms));
      map = Object.assign({}, map, { encode: blind });
      worker = blind;
    } else {
      if (path.length) path.forEach(p => srv(map[p.name] || map.other, segLabel(L.kind, p.name, path, failed,
                                                                                 verbatimIn(t)), p.ms));
      else {
        const bar = (Array.isArray(t.bar) ? t.bar : []).filter(b => obj(b) && num(b.ms) > 0)
          .sort((a, b) => num(a.at) - num(b.at));
        let sum = 0;
        bar.forEach((b) => { sum += num(b.ms); srv(barBucket(L.kind, String(b.name)), labelIn(t, String(b.name)), b.ms); });
        // With no path the rest follows the bar: the untimed part rides its last stage, and the reply and history
        // tail save (a reused build, or one that collected its proof too), or for a failed request are the work of
        // the stage it ended on.
        const last = out.length ? out[out.length - 1].bucket : map.pre;
        const tail = failed || L.kind === "patch" ? last : "save";
        map = Object.assign({}, map, { other: last, post: tail, encode: tail });
        const rest = Math.max(0, num(t.total_ms) - sum);
        if (rest >= ROWS_MIN_UNTIMED_MS || !out.length) srv(map.other, "untimed", rest);
        else out[out.length - 1].ms += rest;
      }
      worker = out.length ? out[out.length - 1].bucket : map.post;
      posts.forEach(r => srv(r.label === STOPPED ? worker : map.post, pieceWords(r), r.ms));
    }
    const server = L.server_ms != null ? L.server_ms : num(t.total_ms) + num(host.total_ms);
    if (L.handler_ms != null && L.handler_ms > server) srv(map.encode, "encode the reply", L.handler_ms - server);
    // A stopped op's tail is in its hand-off block. Past the server's own time the window is the wire; only a reply
    // that gave no server time (none, or one the profile inferred from the checkpoint's totals) leaves its whole tail
    // unaccounted, so that is the stop too.
    out.rest = t.partial && (L.server_ms == null || L.server_inferred) ? { bucket: worker, label: "server: " + STOPPED }
      : { bucket: "browser", label: WIRE };
    return out;
  }
  // Integers that sum to `target`, each as near its value as can be (the largest remainders round up).
  function apportion(vals, target) {
    const fl = vals.map(v => Math.floor(Math.max(0, v)));
    let rest = target - fl.reduce((a, b) => a + b, 0);
    const order = vals.map((v, i) => [Math.max(0, v) - fl[i], i]).sort((a, b) => b[0] - a[0]);
    for (let k = 0; rest > 0 && k < order.length; k++, rest--) fl[order[k][1]] += 1;
    for (let k = order.length - 1; rest < 0 && k >= 0; k--) if (fl[order[k][1]] > 0) { fl[order[k][1]] -= 1; rest++; }
    return fl;
  }

  /**
   * The build's dispatch, from its start to its result, cut into the buckets of its critical path. Pure.
   * prof: a BuildProfile profile (requests with at_ms, headers_at_ms, stages = the reply's timings, server_ms,
   * response.ks_handler_ms). opts: start_ms (the build's start on that clock, 0 unless a click started it
   * earlier), end_ms (the result's paint), paint_ms (a phased build's first paint), end_label, failed, and
   * timings (the reply's, for a dispatch that recorded no build request). Times in the model are from start_ms.
   * Each instant goes to what the critical path was doing: before the build request left is prepare; inside a
   * request's window the server's own account, in its order, then the wire; after a reply, the browser. The upgrade
   * leaves before the first paint, so from that paint to its reply its own segments count, and what they do not
   * cover is the wait for the proof. Buckets and pieces are whole ms that sum exactly to the total.
   */
  function cpModel(prof, opts) {
    opts = opts || {};
    prof = obj(prof) || {};
    const start = Math.max(0, num(opts.start_ms));
    const end = Math.max(0, num(finite(opts.end_ms) ? opts.end_ms : prof.total_ms));
    if (!(end > start)) return null;
    const clamp = (v) => Math.min(end, Math.max(start, num(v)));
    const failed = !!opts.failed;
    const marks = Array.isArray(prof.marks) ? prof.marks.filter(k => obj(k) && finite(k.at_ms)) : [];
    const markAt = (name) => { const k = marks.find(x => x.name === name); return k ? k.at_ms : null; };
    // The build's own start: a Run press that built first marks it after the press's plan read and save.
    let dispatch = finite(opts.dispatch_ms) ? opts.dispatch_ms : markAt("build dispatch");
    dispatch = dispatch != null && dispatch > start && dispatch < end ? dispatch : start;
    const reqs = Array.isArray(prof.requests) ? prof.requests.filter(obj) : [];
    let legs = reqs.filter(r => typeof r.name === "string" &&
                                (BUILD_RE.test(r.name) || UPGRADE_RE.test(r.name) || PATCH_RE.test(r.name)) &&
                                finite(r.at_ms) && r.at_ms >= dispatch && r.at_ms < end)
      .map((r) => {
        const at = clamp(r.at_ms);
        const hdr = finite(r.headers_at_ms) ? r.headers_at_ms : (finite(r.end_ms) ? r.end_ms : end);
        const resp = obj(r.response) || {};
        const kind = UPGRADE_RE.test(r.name) ? "upgrade" : PATCH_RE.test(r.name) ? "patch" : "build";
        return { kind, name: r.name, at, hdr: Math.max(at, clamp(hdr)),
                 stages: obj(r.stages), server_ms: finite(r.server_ms) ? r.server_ms : null,
                 server_inferred: !!r.server_ms_inferred,
                 handler_ms: finite(resp.ks_handler_ms) ? resp.ks_handler_ms : null };
      })
      .sort((a, b) => a.at - b.at);
    // The reply's own timings belong to the last request of their kind. When that request recorded none (a
    // superseded dispatch's request, a reply recorded off the clock) they go on it, whatever the other requests
    // carry; with no request on the clock they start at the build's start.
    const own = obj(opts.timings);
    if (own) {
      const host = obj(own.host) || {};
      const measured = finite(own.server_ms);
      const server = measured ? own.server_ms : num(own.total_ms) + num(host.total_ms);
      // timings that do not say their kind (the host's blocks alone) belong to the last request, whose URL does
      const said = typeof own.op === "string" || pathOf(own).length > 0;
      const L = (said ? legs.filter(x => x.kind === kindOf(own)) : legs.filter(x => x.kind !== "patch")).slice(-1)[0];
      if (L && !L.stages) {
        L.stages = own;
        if (L.server_ms == null) { L.server_ms = server; L.server_inferred = !measured; }
      } else if (!L && !legs.some(x => x.kind !== "patch"))
        legs = [{ kind: kindOf(own), name: "", at: dispatch, hdr: clamp(dispatch + server), stages: own,
                  server_ms: server, server_inferred: !measured, handler_ms: null }].concat(legs);
    }
    if (!legs.some(L => L.kind !== "patch")) return null;
    const paint = finite(opts.paint_ms) ? clamp(opts.paint_ms) : null;
    // a build of the source as written says so on any of its requests (VERBATIM_BUCKET)
    const verbatim = legs.some(L => verbatimIn(L.stages));
    const pieces = [];
    const add = (bucket, words, a, b, leg) => {
      a = clamp(a); b = clamp(b);
      if (b > a) pieces.push({ bucket, label: words, at_ms: a - start, ms: b - a, leg });
    };
    // from the click to the build's start: the press's own steps, by its marks
    let t = start;
    if (dispatch > start) {
      [["plan read", "read the launch plan"], ["plan save", "save the launch plan"]].forEach(([name, words]) => {
        const at = markAt(name);
        if (at != null && at > t && at <= dispatch) { add("before the build", words, t, at); t = at; }
      });
      add("before the build", "browser: start the build", t, dispatch);
      t = dispatch;
    }
    let stopped = false, cut = false;
    legs.forEach((L, i) => {
      if (i === 0) { add("prepare", "browser: before the build request left", t, L.at); t = L.at; }
      const ws = Math.max(t, L.at);
      if (ws > t) add("browser", "browser: between the requests", t, ws, i);
      const we = Math.max(ws, L.hdr);
      // the server's segments from the request's start, clipped to the part of its window the path waited on
      let c = L.at;
      const segs = legSegs(L, failed && i === legs.length - 1);
      segs.forEach((s) => {
        add(s.bucket, s.label, Math.max(c, ws), Math.min(c + s.ms, we), i);
        c += s.ms;
      });
      add(segs.rest.bucket, segs.rest.label, Math.max(c, ws), we, i);
      stopped = stopped || !!(L.stages && L.stages.partial);
      cut = cut || !!(L.stages && L.stages.truncated);
      t = we;
      const nx = legs[i + 1];
      let until = nx ? nx.at : end;
      // the browser paints the first view's machine code while the upgrade is already out
      if (nx && paint != null && L.kind === "build" && nx.kind === "upgrade") until = Math.max(until, paint);
      until = Math.max(t, Math.min(end, until));
      // after an inline SASS patch's reply, the panes' rows request is named: it is the one wait left before they paint
      // the panes' own rows request (app.js refreshActiveSass marks it); a refresh another superseded asked earlier
      const rows = !nx && !failed && L.kind === "patch" && reqs.reduce((b, r) => r.role === "panes_rows" &&
        finite(r.at_ms) && r.at_ms >= t && r.at_ms < until && (!b || r.at_ms >= b.at_ms) ? r : b, null);
      if (rows) {
        const ra = clamp(rows.at_ms);
        const rh = Math.min(until, clamp(finite(rows.end_ms) ? rows.end_ms
          : finite(rows.headers_at_ms) ? rows.headers_at_ms : until));
        add("browser", "browser: read the reply and refresh the panes", t, ra, i);
        add("browser", "the patched panes' rows: the latency_recompute request", ra, rh, i);
        t = Math.max(t, rh);
      }
      add("browser", nx ? (L.kind === "build" && nx.kind === "upgrade"
                             ? "browser: read the reply and paint the machine code" : "browser: between the requests")
                        : (failed ? "browser: read the reply and show the error"
                                  : "browser: read the reply and refresh the panes"), t, until, i);
      t = until;
    });
    add("browser", "browser: after the last reply", t, end);
    // whole ms: the buckets sum to the total, each bucket's pieces to the bucket
    const total = Math.round(end - start);
    const sums = BUCKETS.map(b => pieces.filter(p => p.bucket === b).reduce((a, p) => a + p.ms, 0));
    const ints = apportion(sums, total);
    const buckets = [];
    BUCKETS.forEach((b, i) => {
      if (ints[i] <= 0) return;
      // one row per kind of piece in the bucket, in the order it first came
      const byLabel = new Map();
      pieces.filter(p => p.bucket === b).forEach((p) => {
        const g = byLabel.get(p.label) || byLabel.set(p.label, { label: p.label, ms: 0, iv: [] }).get(p.label);
        g.ms += p.ms; g.iv.push([p.at_ms, p.at_ms + p.ms]);
      });
      const parts = [...byLabel.values()];
      const pi = apportion(parts.map(p => p.ms), ints[i]);
      parts.forEach((p, k) => { p.ms_int = pi[k]; });
      buckets.push({ name: verbatim && VERBATIM_BUCKET[b] || b, ms: ints[i], exact_ms: sums[i],
                     title: verbatim && VERBATIM_BUCKET_TITLE[b] || BUCKET_TITLE[b], color: BUCKET_COLOR[b],
                     parts: parts.filter(p => p.ms_int > 0), iv: parts.reduce((a, p) => a.concat(p.iv), []) });
    });
    // the track: the pieces in time order, neighbours of one bucket merged
    const track = [];
    pieces.slice().sort((a, b) => a.at_ms - b.at_ms).forEach((p) => {
      const last = track[track.length - 1];
      if (last && last.bucket === p.bucket) last.ms += p.ms;
      else track.push({ bucket: p.bucket, ms: p.ms, color: BUCKET_COLOR[p.bucket] });
    });
    track.forEach((s) => { s.pct = Math.round(s.ms / (end - start) * 10000) / 100; });
    return { total_ms: total, end_label: String(opts.end_label || "result"), buckets, pieces, track, stopped,
             truncated: cut, clicked: dispatch > start,
             legs: legs.map((L, i) => ({ kind: L.kind, name: L.name, stages: L.stages, server_ms: L.server_ms,
                                          title: legTitle(legs, i, verbatim) })) };
  }
  function legTitle(legs, i, verbatim) {
    const L = legs[i];
    if (L.kind === "patch") return "the inline SASS patch request";
    if (L.kind === "upgrade") return verbatim ? "the collect request: save the finished build"
      : "the proof request: prove the split and save";
    if (legs[i + 1] && legs[i + 1].kind === "upgrade") return "the build request: machine code first";
    if (i > 0) return "the build request, again";
    return "the build request";
  }

  // What the line's total runs to, by its end label.
  const END_WORDS = {
    verified: "the verified panes on screen", saved: "the saved version's panes on screen",
    panes: "the panes on screen", error: "the error on screen", result: "the result on screen",
  };
  // a build with __sass__ blocks ends at its patched panes, whichever of these its line is named for
  const PATCHED_END = new Set(["panes", "verified", "saved"]);
  // The line: the total, then the buckets that add up to it, each with its sentence on hover. Whole ms throughout,
  // so the sum can be checked as printed.
  function cpLineHtml(m) {
    let track = "";
    m.track.forEach((s) => {
      track += '<span class="stgb-seg" style="background-color:' + s.color + ";width:" + s.pct + '%"></span>';
    });
    const words = m.buckets.map(b => b.name + " " + fmtWhole(b.ms));
    const parts = m.buckets.map(b => '<span class="stgb-bk" title="' + esc(b.title) + '">' +
      '<span class="stgb-swatch" style="background:' + b.color + '"></span>' + esc(b.name) + " <b>" +
      esc(fmtWhole(b.ms)) + "</b></span>");
    return '<span class="stgb-track stgb-cp-track" role="img" aria-label="' +
      esc("edit to " + m.end_label + " " + fmtWhole(m.total_ms) + ": " + words.join(", ")) + '">' + track + "</span>" +
      '<span class="stgb-cp-total" title="' + esc((m.clicked ? "from your click" : "from the build's start") +
        " to " + (PATCHED_END.has(m.end_label) && m.legs.some(L => L.kind === "patch") ? "the patched panes on screen"
          : END_WORDS[m.end_label] || "the " + m.end_label + " on screen")) + '">edit &rarr; ' +
      esc(m.end_label) + " <b>" + esc(fmtWhole(m.total_ms)) + "</b></span>" +
      (m.stopped ? ' <span class="stgb-flag" title="' + esc(stoppedNote("build")) + '">stopped early</span>' : "") +
      '<span class="stgb-plus">=</span>' + parts.join('<span class="stgb-plus">+</span>');
  }
  // What a piece's words cannot say on their own.
  const PIECE_TITLE = {
    "server: untimed": "time inside the server that none of its timed stages covers",
    [WIRE]: "the request travelling to the server and the reply's first byte coming back, with the browser's own " +
      "scheduling",
    [BLIND]: "the request's reply carried no breakdown of the server's time, so all of it shows as one wait",
    ["server: " + STOPPED]: STOPPED_TITLE,
    "browser: start the build": "the press's own work in the browser between the click and the build's start",
  };
  // The line, piece by piece: each bucket, then what it holds, on the dispatch's clock.
  function piecesHtml(m) {
    let body = "";
    m.buckets.forEach((b) => {
      body += '<tr class="stgb-head"><td class="stgb-what" title="' + esc(b.title) + '"><span class="stgb-swatch" ' +
        'style="background:' + b.color + '"></span>' + esc(b.name) + "</td><td>" +
        tlHtml(b.iv, m.total_ms, b.color) + '</td><td class="stgb-num">' + esc(fmtWhole(b.ms)) + "</td></tr>";
      b.parts.forEach((p) => {
        const tip = PIECE_TITLE[p.label];
        body += '<tr><td class="stgb-what" style="padding-left:1.5em"' + (tip ? ' title="' + esc(tip) + '"' : "") +
          ">" + esc(p.label) + "</td><td>" + tlHtml(p.iv, m.total_ms, b.color) + '</td><td class="stgb-num">' +
          esc(fmtWhole(p.ms_int)) + "</td></tr>";
      });
    });
    return '<table class="stgb-st stgb-pieces"><colgroup><col class="stgb-w-what"><col class="stgb-w-tl">' +
      '<col class="stgb-w-ms"></colgroup><thead><tr><th>where the time went</th>' +
      '<th title="when, from the build\'s start to its result">when</th><th class="stgb-num">ms</th></tr></thead><tbody>' +
      body + "</tbody></table>";
  }
  // One request's server stages under a header whose total is the table's own: the op and the blocks around it.
  function legHtml(L) {
    const t = obj(L.stages);
    const head = (extra) => '<div class="stgb-leghead"><b>' + esc(L.title) + "</b>" + extra + "</div>";
    if (!t) return '<div class="stgb-leg">' + head(" <span>&middot; " +
      esc("its reply carried no breakdown of the server's time") + "</span>") + "</div>";
    const table = stageTableHtml(t, { kind: L.kind, title: "the op on its worker" });
    if (!table) return "";
    const inServer = Math.max(0, num(t.total_ms)) + hostRowsOf(t).reduce((a, r) => a + r.ms, 0);
    const notes = [t.partial ? stoppedNote("request") : "", t.truncated ? cutNote("request") : ""].filter(Boolean);
    return '<div class="stgb-leg">' + head(" <span>&middot; " + esc(fmtWhole(inServer)) + " in the server</span>") +
      (notes.length ? '<div class="stgb-note">' + notes.map(esc).join("<br>") + "</div>" : "") + table + "</div>";
  }

  // ---------------------------------------------------- on demand ("more")
  // The browser-clock timeline of one edit (buildprofile.js): fixed columns (auto layout overflowed), a ~40% timeline,
  // short tags with tooltips, right-aligned tabular numbers.
  const PROF_LABELS = {
    ks_handler_ms: "server: request received → reply ready (body read, queue, op, tail, encoding)",
    ks_json_ms: "server: JSON encoding",
    ks_gzip_ms: "server: gzip / cache lookup",
    ks_file_read_ms: "server: file read",
    gateway_exchange_ms: "gateway: whole backend exchange (the rows below are inside it)",
    gateway_connect_ms: "gateway: TCP connect to the serve",
    gateway_headers_ms: "gateway: request sent → backend headers (includes the server work)",
    gateway_body_ms: "gateway: backend body read",
    gateway_prepare_ms: "gateway: response preparation (includes its gzip)",
    gateway_gzip_ms: "gateway: gzip"
  };
  // The build reply's own time fields, under "more". elapsed_ms is the server's time for what its request did.
  function elapsedWords(r, all) {
    const name = String(r.name || "");
    if (UPGRADE_RE.test(name)) return verbatimIn(r.stages) ? "the server's collect and save" : "the server's proof";
    if (!BUILD_RE.test(name)) return "the op's time in the server";
    // a build whose proof came on a request of its own showed its first view; else it is the whole build
    // (compile and proof, or a manual build's compile, or a compile that failed)
    const after = all.some(x => x && UPGRADE_RE.test(String(x.name || "")) && num(x.at_ms) >= num(r.at_ms));
    return after ? "the server's first view" : "the server's build";
  }
  const FIELD_LABELS = {
    phase_a_elapsed_ms: "the first view's compile",
    upgrade_wait_ms: "wait for the proof to be collected (0: it was already done)",
    server_ms: "the server, from the request's first byte to its reply",
  };
  function profName(r) {
    const path = String(r.name || "").replace(/^\/?(api|data)\//, "");
    // help: the title defines the tag; without it the title is this request's state or error.
    const tag = (t, title, cls, help) => '<span class="stgb-ptag' + (cls ? " " + cls : "") + '"' +
      (title ? ' title="' + esc(title) + '"' + (help ? ' data-tip="help"' : "") : "") +
      ">" + esc(t) + "</span>";
    let h = "";
    if (r.method) h += tag(r.method);
    h += '<span class="stgb-pname" title="' + esc(String(r.name || "")) + '">' + esc(path) + "</span>";
    if (r.primary) h += tag("primary", "The request that is this dispatch's own verb", "", true);
    if (r.pending) h += tag("pending", "still in flight when the loop finished — clipped to the finish", "stgb-ptag-warn");
    if (r.body_unmeasured) h += tag("body?", "the caller read the body its own way; only the headers wait was measured");
    if (r.error) h += tag("error", r.error, "stgb-ptag-bad");
    if (r.status && r.status >= 400) h += tag(String(r.status), "", "stgb-ptag-bad");
    return h;
  }
  /** Every request and render of a dispatch on its clock, the transport rows and the download, for "more". */
  function requestsHtml(p) {
    if (!p || !Array.isArray(p.requests)) return "";
    const total = Math.max(1, num(p.total_ms));
    const cell = (v, title) => '<td class="stgb-num"' + (title ? ' title="' + esc(title) + '"' : "") +
      ">" + (v == null ? "—" : esc(fmtMs(v))) + "</td>";
    const wallTitle = (r) => "wall " + fmtMs(r.ms) +
      (r.wait_headers_ms != null ? "\nheaders wait " + fmtMs(r.wait_headers_ms) + " (server work + browser scheduling)" : "") +
      (r.body_decode_ms != null ? "\nbody wait " + fmtMs(r.body_decode_ms) + " (transfer, decompression, decoding)" : "") +
      (r.json_parse_ms != null ? "\nJSON.parse " + fmtMs(r.json_parse_ms) : "");
    const kib = (r) => r && r.encoded_bytes != null
      ? Math.round(r.encoded_bytes / 1024) + "/" + (r.decoded_bytes == null ? "?" : Math.round(r.decoded_bytes / 1024))
      : "—";
    // build_ms (an explicit hand-off) or painted_ms.
    const buildEnd = num(p.build_ms) > 0 ? num(p.build_ms)
      : (num(p.painted_ms) > 0 ? num(p.painted_ms) : null);
    const chain = buildEnd != null && buildEnd < num(p.total_ms) - 1;
    const e0 = (typeof p.start_epoch_ms === "number" && isFinite(p.start_epoch_ms)) ? p.start_epoch_ms : null;
    const clock = (at, ms) => e0 == null ? '<td class="stgb-clock">&mdash;</td>'
      : '<td class="stgb-clock" title="' + esc("started " + fmtWall(e0 + num(at)) +
        (ms != null ? "\nended " + fmtWall(e0 + num(at) + num(ms)) : "")) + '">' + esc(fmtWall(e0 + num(at))) + "</td>";
    let h = '<div class="stgb-prof"><div class="stgb-note"><b>' +
      // no total of its own: the footer's clock reading is the action's one number
      (chain ? "Edit → results timeline" : "Build timeline") + "</b>" +
      (e0 != null ? " &middot; trigger" + (p.trigger ? " (" + esc(String(p.trigger)) + ")" : "") + " at <b>" +
        esc(fmtWall(e0)) + "</b>" : "") +
      ' <button type="button" class="stgb-dl" data-ks-act="timing-json" data-id="' + (Number.isFinite(p.id) ? p.id : "") +
      '">download timing JSON</button></div>';
    h += '<table class="stgb-ptab"><colgroup><col class="stgb-c-name"><col class="stgb-c-tl">' +
      '<col class="stgb-c-num"><col class="stgb-c-clock"><col class="stgb-c-num"><col class="stgb-c-num"><col class="stgb-c-kb"></colgroup>' +
      '<thead><tr><th>request / render</th><th>timeline</th>' +
      '<th class="stgb-num" title="Start time, from the edit" data-tip="help">start</th>' +
      '<th class="stgb-clock" title="Wall-clock start, local time; hover a cell for the end" data-tip="help">clock</th>' +
      '<th class="stgb-num" title="Start to body read; hover a cell for the headers / body / parse split" data-tip="help">wall</th>' +
      '<th class="stgb-num" title="Headers wait, including the server work and browser scheduling" data-tip="help">hdrs</th>' +
      '<th class="stgb-num" title="Encoded / decoded KiB" data-tip="help">KiB</th></tr></thead><tbody>';
    const all = [...p.requests.map(r => ({...r, kind: "req"})), ...(p.spans || []).map(r => ({...r, kind: "span"}))]
      .sort((a, b) => a.at_ms - b.at_ms);
    uiAfter(all, p.ui_changes);
    // the trigger row: the instant the dispatch started, before any request
    h += '<tr class="stgb-prow"><td><span class="stgb-ptag">trigger</span>' +
      '<span class="stgb-pname">' + esc(String(p.trigger || "")) + "</span></td><td></td>" + cell(0) + clock(0, null) +
      '<td class="stgb-num">—</td><td class="stgb-num">—</td><td class="stgb-num">—</td></tr>';
    const mark = chain ? '<span class="stgb-tlmark" style="left:' + (buildEnd / total * 100).toFixed(2) +
      '%" title="build finished: ' + esc(fmtMs(buildEnd)) + '"></span>' : "";
    all.forEach(r => {
      const left = Math.min(100, Math.max(0, num(r.at_ms) / total * 100));
      const width = Math.min(100 - left, Math.max(0.3, num(r.ms) / total * 100));
      const after = r.after_build != null ? !!r.after_build : (buildEnd != null && num(r.at_ms) >= buildEnd);
      const cls = (r.kind === "span" ? " stgb-tlspan" : "") + (after ? " stgb-tlafter" : "");
      h += '<tr class="' + (r.kind === "span" ? "stgb-prow-span" : "stgb-prow") + (r.ui_after ? " stgb-ui-row" : "") + '"><td>' +
        (r.kind === "span" ? '<span class="stgb-ptag">render</span>' +
          '<span class="stgb-pname">' + esc(r.name) + "</span>" + (r.pending ? '<span class="stgb-ptag stgb-ptag-warn">pending</span>' : "")
          : profName(r)) + uiTag(r, e0) + "</td>" +
        '<td><span class="stgb-tl' + cls + '" title="' + esc(fmtMs(r.at_ms) + " → " + fmtMs(r.at_ms + num(r.ms))) + '">' +
        '<span class="stgb-tlbar" style="left:' + left.toFixed(2) + "%;width:" + width.toFixed(2) + '%"></span>' + mark + "</span></td>" +
        cell(r.at_ms) + clock(r.at_ms, r.ms) + cell(r.ms, wallTitle(r)) + cell(r.wait_headers_ms) +
        '<td class="stgb-num">' + esc(kib(r.response)) + "</td></tr>";
    });
    h += "</tbody></table>";
    // per-request transport rows (the serve's encoding, a gateway's legs) and the reply's own fields, folded
    p.requests.forEach(r => {
      const resp = r.response || {};
      const rows = Object.entries(resp).filter(([k, v]) => PROF_LABELS[k] && num(v) > 0);
      const fields = Object.entries(r.build || {}).filter(([, v]) => num(v) > 0);
      if (!rows.length && !fields.length) return;
      h += '<details class="stgb-pdet"><summary>' + esc((r.method || "GET") + " " + String(r.name || "").replace(/^\/?(api|data)\//, "")) +
        " — transport and reply fields</summary><table class=\"stgb-tab\"><tbody>";
      rows.forEach(([k, v]) => { h += "<tr><td>" + esc(PROF_LABELS[k]) + "</td>" + cell(v) + "</tr>"; });
      fields.forEach(([k, v]) => {
        const words = k === "elapsed_ms" ? elapsedWords(r, p.requests) : FIELD_LABELS[k];
        h += "<tr><td>" + esc(words || (/^phase_a\./.test(k) ? "first view: " + k.slice(8) : k)) +
          "</td>" + cell(v) + "</tr>";
      });
      h += "</tbody></table></details>";
    });
    if ((p.resources || []).length) {
      h += '<details class="stgb-pdet"><summary>Browser resource timing — DNS, connect, first byte, download</summary>' +
        '<table class="stgb-ptab"><colgroup><col class="stgb-c-name"><col class="stgb-c-r"><col class="stgb-c-r"><col class="stgb-c-r"><col class="stgb-c-r"><col class="stgb-c-r"><col class="stgb-c-r"><col class="stgb-c-r"></colgroup>' +
        '<thead><tr><th>resource</th><th class="stgb-num">start</th><th class="stgb-num">DNS</th><th class="stgb-num">connect</th>' +
        '<th class="stgb-num" title="TLS time, inside connect" data-tip="help">TLS</th><th class="stgb-num" title="Request to first byte, including the server work" data-tip="help">1st byte</th>' +
        '<th class="stgb-num">download</th><th class="stgb-num" title="Encoded / decoded KiB" data-tip="help">KiB</th></tr></thead><tbody>';
      p.resources.forEach(r => {
        h += '<tr><td><span class="stgb-pname">' + esc(String(r.name || "").replace(/^\/?(api|data)\//, "")) + "</span></td>" +
          cell(r.at_ms) + cell(r.dns_ms) + cell(r.connect_ms) + cell(r.tls_ms) + cell(r.request_to_first_byte_ms) +
          cell(r.download_ms) + '<td class="stgb-num">' + esc(kib(r)) + "</td></tr>";
      });
      h += "</tbody></table></details>";
    }
    if ((p.long_tasks || []).length)
      h += '<div class="stgb-note">Main-thread long tasks: ' +
        p.long_tasks.map(r => esc(fmtMs(r.ms)) + " at +" + esc(fmtMs(r.at_ms))).join(", ") + ".</div>";
    if (p.truncated) h += '<div class="stgb-note">Profile capped at 256 entries per category.</div>';
    return h + "</div>";
  }
  // The dispatch's milestones, on one line.
  function ticksHtml(marks, e0) {
    let h = "";
    const ms = Array.isArray(marks) ? marks.slice().sort((a, b) => num(a.at_ms) - num(b.at_ms)) : [];
    if (ms.length)
      h += '<div class="stgb-note">milestones: ' + ms.map(mk =>
        esc(mk.name) + " " + esc(fmtMs(mk.at_ms)) +
        (e0 != null ? ' <span class="se-note">' + esc(fmtWall(e0 + num(mk.at_ms))) + "</span>" : "")).join(" · ") + "</div>";
    return h;
  }
  const moreWrap = (inner) => inner ? '<details class="stgb-more"><summary>more</summary>' + inner + "</details>" : "";

  /**
   * A build's panel: the critical-path line (cpModel) as the summary of a <details>, and behind it where each
   * bucket's time went, the server's stages of each request, and on demand ("more") every request, the milestones
   * and the page's changes. "" when the dispatch holds nothing to tile.
   */
  function buildHtml(prof, opts) {
    try {
      opts = opts || {};
      const m = cpModel(prof, opts);
      if (!m || !m.buckets.length) return "";
      ensureCss();
      const p = obj(prof) || {};
      const e0 = finite(p.start_epoch_ms) ? p.start_epoch_ms : null;
      const more = requestsHtml(p) + ticksHtml(p.marks, e0);
      return '<details class="stgb stgb-cp"' + (opts.open ? " open" : "") + '><summary class="stgb-sum" title="' +
        "where the time went: click for the tables" + '">' + cpLineHtml(m) + "</summary>" +
        '<div class="stgb-body stgb-body-wide">' + piecesHtml(m) + m.legs.map(legHtml).join("") + moreWrap(more) +
        "</div></details>";
    } catch (e) {
      // Telemetry is advisory: a renderer that can break the status strip has negative value.
      return "";
    }
  }

  function bodyHtml(t, m, opts) {
    let h = '<div class="stgb-body">' + stageTableHtml(t, { extra: opts && opts.extra });
    if (m.counters) {
      let chips = "";
      Object.keys(m.counters).forEach((k) => {
        const v = m.counters[k];
        if (v === null || typeof v === "object" || k === "first_view") return;
        chips += '<span class="stgb-cnt">' + esc(k) + " " + esc(String(v)) +
          "</span>";
      });
      if (chips) h += "<div>" + chips + "</div>";
    }
    const notes = [];
    if (m.partial) notes.push(stoppedNote("op"));
    if (m.truncated) notes.push(cutNote("op"));
    if (notes.length) h += '<div class="stgb-note">' + notes.map(esc).join("<br>") + "</div>";
    return h + "</div>";
  }

  // d = BuildProfile.e2e(id). Pure, like model().
  const E2E_TITLE = {
    gate: "before the request left: the busy paint, a plan save, a build-first",
    "server wait": "request out, no byte back yet: the wire, the server's " +
      "queue, the op and its tail",
    download: "first byte to last byte of the reply",
    parse: "reading the body and JSON.parse, on the browser's main thread",
    "reply → painted": "reply parsed to the result pane on screen; a " +
      "two-step build's proof lands here",
    "follow-ups": "after the result painted: the legs the panes fire next",
    "after reply": "reply parsed to the last activity; this dispatch " +
      "reported no paint",
  };
  function e2eModel(d) {
    if (!d || typeof d !== "object") return null;
    const total = Math.max(num(d.e2e_ms), 0);
    const p = (d.primary && typeof d.primary === "object") ? d.primary : null;
    const at = (v) => (typeof v === "number" && isFinite(v) && v >= 0) ? Math.min(v, total) : null;
    // A missing boundary merges its segment into the next.
    const bounds = [];
    const push = (name, t) => { if (t != null) bounds.push({ name, t }); };
    if (p) {
      push("gate", 0);
      push("server wait", at(p.at_ms));
      push("download", at(p.headers_at_ms));
      push("parse", at(p.body_end_ms));
      const parsed = at(p.end_ms);
      const painted = at(d.painted_ms);
      if (painted != null && parsed != null && painted >= parsed) {
        push("reply → painted", parsed); push("follow-ups", painted);
      } else if (parsed != null) push("after reply", parsed);
    } else {
      push("gate", 0);
      const painted = at(d.painted_ms);
      if (painted != null) push("follow-ups", painted);
    }
    // A boundary running backwards (clock skew) clamps, so no segment is negative.
    for (let i = 1; i < bounds.length; i++)
      if (bounds[i].t < bounds[i - 1].t) bounds[i].t = bounds[i - 1].t;
    const reqs = Array.isArray(d.requests) ? d.requests : [];
    const spans = Array.isArray(d.spans) ? d.spans : [];
    const ivs = [...reqs, ...spans].map(r => [num(r.at_ms), num(r.at_ms) + num(r.ms)]);
    const coverIn = (a, b) => unionMs(ivs.map(([x, y]) => [Math.max(a, x), Math.min(b, y)]));
    const segs = [];
    let unclassified = 0;
    bounds.forEach((b, i) => {
      const end = i + 1 < bounds.length ? bounds[i + 1].t : total;
      const ms = Math.max(0, end - b.t);
      const covered = coverIn(b.t, end);
      const gap = (b.name === "gate" || b.name === "follow-ups" || b.name === "after reply" ||
                   b.name === "reply → painted")
        ? Math.max(0, ms - covered) : 0;
      unclassified += gap;
      segs.push({ name: b.name, at_ms: b.t, ms, pct: total > 0 ? ms / total * 100 : 0,
                  covered_ms: covered, gap_ms: gap, hatched: gap > 0.5,
                  color: colorOf("e2e:" + b.name), title: E2E_TITLE[b.name] || "" });
    });
    // With no boundary at all the whole span is one hatched segment.
    if (!segs.length && total > 0)
      segs.push({ name: "untimed", at_ms: 0, ms: total, pct: 100, covered_ms: 0,
                  gap_ms: total, hatched: true, color: null,
                  title: "no request and no paint were recorded for this dispatch" });
    // The last segment absorbs rounding.
    let acc = 0;
    segs.forEach((sg, i) => {
      sg.pct = total > 0 ? Math.round(sg.ms / total * 10000) / 100 : 0;
      acc += sg.pct;
      if (i === segs.length - 1 && total > 0) sg.pct = Math.max(0, Math.round((sg.pct + (100 - acc)) * 100) / 100);
    });
    // the gate's own requests (a plan save, a build) and the follow-up legs,
    // for the rollup
    const primAt = p ? num(p.at_ms) : total;
    const painted = num(d.painted_ms);
    const gateReqs = reqs.filter(r => num(r.at_ms) < primAt && !r.primary);
    const followReqs = reqs.filter(r => !r.primary && num(r.at_ms) >= (d.painted_ms != null ? painted : primAt));
    const midReqs = reqs.filter(r => !r.primary && num(r.at_ms) >= primAt &&
                                (d.painted_ms == null || num(r.at_ms) < painted));
    const marks = Array.isArray(d.marks) ? d.marks.slice().sort((a, b) => num(a.at_ms) - num(b.at_ms)) : [];
    const nested = p && p.stages ? model(p.stages) : null;
    // the absolute clock: which requests changed the page, and when
    const epoch0 = (typeof d.start_epoch_ms === "number" && isFinite(d.start_epoch_ms)) ? d.start_epoch_ms : null;
    const ui = Array.isArray(d.ui_changes) ? d.ui_changes.map(u => ({...u})) : [];
    const annotated = reqs.map(r => ({...r}));
    uiAfter(annotated, ui);
    const byKey = new Map(annotated.map(r => [r.name + "@" + r.at_ms, r]));
    const pick = (list) => list.map(r => byKey.get(r.name + "@" + r.at_ms) || r);
    let prim = p;
    if (p) { const pr = byKey.get(p.name + "@" + p.at_ms); if (pr && pr.ui_after) prim = {...p, ui_after: pr.ui_after}; }
    segs.forEach((sg) => { sg.ui = ui.filter(u => num(u.at_ms) >= sg.at_ms && num(u.at_ms) < sg.at_ms + sg.ms).length; });
    return { total_ms: total, segs, marks, primary: prim, nested,
             start_epoch_ms: epoch0, trigger: String(d.trigger || ""), ui_changes: ui,
             server_ms: p && typeof p.server_ms === "number" ? p.server_ms : null,
             gpu_ms: p && typeof p.gpu_ms === "number" ? p.gpu_ms : null,
             gpu_label: (p && typeof p.gpu_label === "string" && p.gpu_label) || "gpu leg",
             gate_requests: pick(gateReqs), follow_requests: pick(followReqs), mid_requests: pick(midReqs),
             unclassified_ms: unclassified,
             settled: d.settled !== false, timed_out: d.timed_out === true,
             superseded: d.superseded === true, verb: d.verb || "",
             drawable: total > 0 && segs.length > 0 };
  }

  function e2eSegTitle(sg) {
    const bits = [sg.name + " — " + fmtMs(sg.ms) + " (" + pctStr(sg.pct) + ")"];
    if (sg.title) bits.push(sg.title);
    if (sg.hatched) bits.push("untimed inside this phase: " + fmtMs(sg.gap_ms) +
      " not covered by any request or render span");
    return bits.join("\n");
  }
  function e2eRowsHtml(m) {
    const e0 = m.start_epoch_ms;
    // the absolute clock cell: the instant a row STARTED; its end rides the title
    const clock = (at, ms) => e0 == null ? '<td class="stgb-clock">&mdash;</td>'
      : '<td class="stgb-clock" title="' + esc("started " + fmtWall(e0 + num(at)) +
        (ms != null ? "\nended " + fmtWall(e0 + num(at) + num(ms)) : "")) + '">' + esc(fmtWall(e0 + num(at))) + "</td>";
    const req = (r) => '<tr' + (r.ui_after ? ' class="stgb-ui-row"' : "") + '><td>&nbsp;&nbsp;' +
      esc((r.method ? r.method + " " : "") + r.name.replace(/^\/api\//, "")) +
      (r.pending ? " (pending)" : "") + (r.error ? " (" + esc(r.error) + ")" : "") + uiTag(r, e0) + "</td>" +
      '<td class="stgb-num">' + esc(fmtMs(r.ms)) + "</td><td class=\"stgb-num\">" + esc(fmtMs(r.at_ms)) + "</td>" +
      clock(r.at_ms, r.ms) + '<td><span class="stgb-detail-tag">request</span></td></tr>';
    let h = '<table class="stgb-tab"><thead><tr><th>click &rarr; painted</th>' +
      '<th class="stgb-num">wall</th><th class="stgb-num">at</th>' +
      '<th class="stgb-clock" title="Wall-clock start, local time; hover a cell for the end" data-tip="help">clock</th>' +
      "<th>where</th></tr></thead><tbody>";
    // THE TRIGGER: what started this dispatch and the instant it did
    h += '<tr><td><b>trigger</b>' + (m.trigger ? ' <span class="se-note">' + esc(m.trigger) + "</span>" : "") + "</td>" +
      '<td class="stgb-num"></td><td class="stgb-num">0 ms</td>' + clock(0, null) +
      '<td><span class="stgb-detail-tag" title="When the verb fired: a button, a key, or the auto-build after its idle wait" data-tip="help">' +
      "start</span></td></tr>";
    m.segs.forEach((sg) => {
      h += '<tr' + (sg.ui ? ' class="stgb-ui-row"' : "") + "><td>" + '<span class="stgb-swatch' + (sg.hatched ? " stgb-other" : "") + '" style="background:' +
        esc(sg.color || "var(--chip)") + '"></span>' + esc(sg.name) +
        (sg.ui ? '<span class="stgb-ui-tag" title="Result hosts that changed during this phase" data-tip="help">&rarr; ui &times;' + sg.ui + "</span>" : "") + "</td>" +
        '<td class="stgb-num">' + esc(fmtMs(sg.ms)) + "</td>" +
        '<td class="stgb-num">' + esc(fmtMs(sg.at_ms)) + "</td>" + clock(sg.at_ms, sg.ms) +
        "<td>client</td></tr>";
      if (sg.name === "gate") m.gate_requests.forEach(r => { h += req(r); });
      if (sg.name === "reply → painted") m.mid_requests.forEach(r => { h += req(r); });
      if (sg.name === "follow-ups" || sg.name === "after reply") m.follow_requests.forEach(r => { h += req(r); });
    });
    if (m.unclassified_ms >= ROWS_MIN_UNTIMED_MS)
      h += '<tr><td><span class="stgb-swatch stgb-other" style="background:var(--chip)"></span>untimed</td>' +
        '<td class="stgb-num">' + esc(fmtMs(m.unclassified_ms)) + '</td><td class="stgb-num"></td><td class="stgb-clock"></td>' +
        '<td><span class="stgb-detail-tag" title="Time between the timed requests and renders" ' +
        'data-tip="help">client</span></td></tr>';
    if (m.server_ms != null || m.gpu_ms != null) {
      if (m.server_ms != null)
        h += '<tr><td><span class="stgb-swatch stgb-host"></span>server</td><td class="stgb-num">' +
          esc(fmtMs(m.server_ms)) + '</td><td class="stgb-num"></td><td class="stgb-clock"></td><td><span class="stgb-host-tag" title="The ' +
          "server's own account of the primary leg, inside the server wait" +
          '" data-tip="help">host</span></td></tr>';
      if (m.gpu_ms != null) {
        // "gpu leg" only where elapsed_ms is the boundary round trip; otherwise it is the op's own time.
        const remote = m.gpu_label === "gpu leg";
        h += '<tr><td><span class="stgb-swatch stgb-host"></span>' + esc(m.gpu_label) + '</td><td class="stgb-num">' +
          esc(fmtMs(m.gpu_ms)) + '</td><td class="stgb-num"></td><td class="stgb-clock"></td><td><span class="' +
          (remote ? "stgb-remote-tag" : "stgb-host-tag") + '" title="' +
          (remote
            ? "The GPU round trip the server measured, transport included; inside the server wait"
            : "The op's own server-side time, not a GPU round trip; inside the server wait") +
          '" data-tip="help">' + (remote ? "remote" : "host") + '</span></td></tr>';
      }
    }
    h += "</tbody></table>";
    if (m.primary && m.primary.stages) {
      const st = stageTableHtml(m.primary.stages, { title: "the server's stages of the primary leg" });
      if (st) h += '<div class="stgb-leg">' + st + "</div>";
    }
    return h + moreWrap(ticksHtml(m.marks, e0));
  }
  function e2eAria(m) {
    return "click to painted " + fmtMs(m.total_ms) + ": " +
      m.segs.map(sg => sg.name + " " + fmtMs(sg.ms)).join(", ");
  }
  /** The end-to-end bar for a BuildProfile dispatch. "" when there is nothing to draw. */
  function e2eHtml(d, opts) {
    try {
      opts = opts || {};
      const m = e2eModel(d);
      if (!m || !m.drawable) return "";
      ensureCss();
      let track = "";
      m.segs.forEach((sg) => {
        const cls = "stgb-seg" + (sg.hatched ? " stgb-e2e-gap" : "") + (sg.ms <= 0 ? " stgb-zero" : "");
        track += '<span class="' + cls + '" style="background-color:' + esc(sg.color || "var(--chip)") +
          ";width:" + sg.pct + '%" title="' + esc(e2eSegTitle(sg)) + '"></span>';
      });
      const flag = m.timed_out ? '<span class="stgb-flag" title="the follow-ups never went quiet; closed at the cap">cap</span>'
        : m.superseded ? '<span class="stgb-flag" title="a newer dispatch started before this one settled">superseded</span>'
        : !m.settled ? '<span class="stgb-flag" title="the follow-up legs are still running">settling</span>' : "";
      const label = opts.label == null ? "click → painted" : String(opts.label);
      return '<details class="stgb stgb-e2e"' + (opts.open ? " open" : "") +
        '><summary class="stgb-sum" title="' + esc("The whole dispatch, from the " +
        "click to the last follow-up leg") + '" data-tip="help">' +
        (label ? '<span class="stgb-total">' + esc(label) + "</span>" : "") +
        '<span class="stgb-track" role="img" aria-label="' + esc(e2eAria(m)) + '">' + track + "</span>" +
        '<span class="stgb-total"><b>' + esc(fmtMs(m.total_ms)) + "</b></span>" + flag +
        "</summary>" + '<div class="stgb-body">' + e2eRowsHtml(m) + "</div></details>";
    } catch (e) {
      return "";
    }
  }

  /** The bar for a `timings` block. "" when there is nothing honest to draw. opts.open opens its table. */
  function html(timings, opts) {
    try {
      opts = opts || {};
      const m = model(timings);
      // A reply with no worker block still knows it queued 40 s: keep the bar.
      if (!m || (!m.drawable && !m.rows.length && !m.hostRows.length))
        return "";
      ensureCss();
      const label = opts.label == null ? "" : String(opts.label);
      let track = "";
      m.segs.forEach((s) => {
        const cls = "stgb-seg" + (s.other ? " stgb-other" : "") +
          (s.remote ? " stgb-remote" : "") + (s.ms <= 0 ? " stgb-zero" : "");
        const style = s.other ? "" : "background-color:" + esc(s.color) + ";";
        track += '<span class="' + cls + '" style="' + style + "width:" +
          (Math.round(s.pct * 100) / 100) + '%" title="' +
          esc(segTitle(s)) + '"></span>';
      });
      const sumTitle = "Stages of this " + (m.op || "op") + ": click for the table" +
        (m.bar_ms + m.other_ms > m.total_ms
          ? "\nNOTE: the recorded spans exceed the recorded total, so the " +
            "widths are relative to the spans, not to " + fmtMs(m.total_ms) + "."
          : "") +
        (m.partial ? "\nThe op stopped early: it did not finish." : "");
      return '<details class="stgb' + (m.partial ? " stgb-partial" : "") + '"' + (opts.open ? " open" : "") +
        '><summary class="stgb-sum" title="' + esc(sumTitle) + '">' +
        (label ? '<span class="stgb-total">' + esc(label) + "</span>" : "") +
        (m.drawable
          ? '<span class="stgb-track" role="img" aria-label="' +
            esc(ariaText(m)) + '">' + track + "</span>"
          : "") +
        '<span class="stgb-total"><b>' + esc(fmtMs(m.total_ms)) + "</b></span>" +
        (m.partial ? '<span class="stgb-flag" title="' + esc(stoppedNote("op")) + '">stopped early</span>' : "") +
        "</summary>" + bodyHtml(timings, m, opts) + "</details>";
    } catch (e) {
      // Telemetry is advisory: a renderer that can break the status strip has negative value.
      return "";
    }
  }

  /** Does this block carry remote-sourced stages (queue/GPU from the worker)? */
  function hasRemote(timings) {
    try {
      const roll = timings && timings.rollup;
      if (!roll || typeof roll !== "object") return false;
      return Object.keys(roll).some(
        (k) => roll[k] && roll[k].src === "remote");
    } catch (e) { return false; }
  }

  return { html, model, hasRemote, fmtMs, fmtWhole, fmtWall, CSS_ID, e2eModel, e2eHtml,
           label, LABELS, stageRows, stageTableHtml, cpModel, buildHtml, requestsHtml, BUCKETS };
});
