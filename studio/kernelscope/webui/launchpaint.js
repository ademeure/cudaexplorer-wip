"use strict";
// The launch pane's drawing: its stylesheet, the skeleton, the verb buttons, and
// the GPU, import and status lines (launchpane.js assembles the parts).
globalThis.LaunchParts = globalThis.LaunchParts || {};
LaunchParts.paint = function (S, T) {
  const { CPU_ONLY_LINE, NOGPU_REFUSAL, NOGPU_SHORT, VERBS, atRiskLine, esc, headerChip,
    headerTitle, itersBoxShown, kindOf, onRunLine, planBody, subjectLabel, summaryLine, brokenLine, serveFailNote,
    COMPARE_TARGETS, compareChoice, compareOf, compareOn, compareTarget, compareWhyNot, expectedOn, refSetChoices, refStateOf, setCompareOn, setCompareTarget, setExpectedOn, setRefSet } = LaunchRules;
  const { $, LOOK_PLAN_REFUSAL, apiDead, backToPlan, blockCount, blocked, gpuBlocked, chainBlocked, cloneHeader,
    compileErrNow, cpuOnlyNow, ctrlEnter, enterVerb, evalPlan, flushSave, gpuOk, headerNow, importedSub, opsNow,
    launch, leaveHeader, loadPlan, lookNow, markerBase, mountEditor, onEdit, openHeader, paintKtimeForm, planFrozen,
    paintKtimePreview, planArchRefused, refKnown, refPinned, refStated, refTwinFail, refTwinStated, refWhyNot, refreshKtimeBlocks, regenerate, saveHeader, stateBNow, verbShown,
    press, queueOpen, queueLook, faceOf, selFormatValue, setPlanNote, stackNow, switchFormat, waitsForKernel,
    wireKtimeCapture } = T;
  // The pane's words in a visitor's preview, and in the same demo for a signed-in person who waits for a seat (line.js
  // KLine), whose runs start once they have one
  const PREVIEW_RUN_ON = (gpu) => `Sign in to run on ${gpu}.`;
  const LINE_RUN_ON = (gpu) => `Runs on ${gpu} once you have a seat.`;
  // Compile only beside a grey GPU verb and under the verbs: five words, the rest on hover. The arch
  // is the person's compile-only pick, from the status the verbs' own reason comes from (launchrun.js gpuWhy); the SM
  // picker beside Build sets and clears it.
  const coArch = () => (S.STATE && S.STATE.execution && S.STATE.execution.compile_only_arch) || "another arch";
  const CO_SHORT = () => "compile only for " + coArch();
  // where compile only turns off: the SM picker beside Build where it shows (liveedit.js), else the GPU chip
  const CO_TIP = () => (window.Boundary && Boundary.compileOnlyOffered && Boundary.compileOnlyOffered()
    ? ". Pick the GPU's name beside Build, or turn compile only off in the GPU chip, to run again."
    : ". The GPU chip turns it off.");
  const PREVIEW_NO_PLAN = "not part of the preview";
  const LINE_NO_PLAN = "not part of this example";

  const CSS = `
.op-tab[data-tab="launch"] { display: flex; flex-direction: column; min-height: 0; }
.lx-body { padding: 4px 6px 8px; font-size:max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); display: flex; flex-direction: column; gap: 2px; min-height: 0; flex: 1 1 auto; overflow: auto; }
/* only the editor gives way in a short pane: a text row that wrapped must
   keep its lines (an explicit min-height lets flex shrink it under them
   and the next row paints over it) */
.lx-body > :not(.lx-ed) { flex: none; }
.lx-sub { display: flex; align-items: baseline; gap: 6px; flex-wrap: wrap; }
.lx-sub b { word-break: break-all; }
.lx-bar { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
.lx-bar button.lx-verb { font: inherit; font-size:max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); padding: 2px 9px; }
.lx-bar button.lx-verb.lx-last { border-color: var(--accent, #7bc96f); }
.lx-bar button.lx-verb:disabled { opacity: .4; cursor: not-allowed; }
.lx-modes { display: flex; gap: 4px 10px; flex-wrap: wrap; align-items: center; font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); color: var(--muted, #888); }
.lx-modes label { display: inline-flex; align-items: center; gap: 3px; }
.lx-modes select { padding: 1px 3px; }
.lx-cmp-warn { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-top: 2px; font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); color: var(--warn); }
.lx-cmp-warn[hidden] { display: none; }
.lx-cmp-warn button { font: inherit; font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); padding: 1px 7px; }
.lx-sum details { padding-top: 2px; }
.lx-sum summary { min-height: 24px; }
.lx-kt-options > summary { cursor: pointer; }
.lx-kt-fields { display: flex; gap: 6px 10px; flex-wrap: wrap; align-items: center; padding: 5px 0; }
.lx-kt-fields input[type="text"] { width: 24ch; max-width: 100%; }
.lx-kt-fields input[type="number"], .lx-kt-fields input[data-kt-warp] { width: 7ch; }
.lx-kt-preview:empty, .lx-note:empty, .lx-result:empty { display: none; }
.lx-kt-note { color: var(--muted); }
.lx-sum { font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); color: var(--muted, #888); min-height: 14px; }
.lx-sum.lx-stale { color: var(--warn); }
.lx-sum.lx-bad { color: var(--bad); }
/* the editor gives way down to about five lines, so a third-height Execution pane (a 1440x900 window's default layout)
   still shows the footer whole under it */
.lx-ed { flex: 1 1 96px; min-height: 96px; border: 1px solid var(--border, #333); position: relative; }
.lx-ed textarea { width: 100%; height: 100%; box-sizing: border-box; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: var(--code-font-size); background: transparent; color: inherit; border: 0; resize: vertical; padding: 4px; }
.lx-status { font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); min-height: 14px; }
.lx-status.lx-bad { color: var(--bad); white-space: pre-wrap; }
.lx-status.lx-ok { color: var(--muted, #888); }
.lx-note { font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); color: var(--warn); }
.lx-note .lx-why { display: block; opacity: .7; }
.lx-result { font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
.lx-foot { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); color: var(--muted, #888); }
.lx-foot button { font: inherit; font-size:max(min(10px, var(--chrome-floor, 10px)), calc(10px * var(--chrome-scale, 1))); padding: 1px 7px; }
.lx-foot label { display: inline-flex; align-items: center; gap: 3px; white-space: nowrap; }
.lx-chip { cursor: pointer; border: 1px solid var(--border, #333); border-radius: 3px; padding: 0 5px; }
.lx-chip.lx-on { color: var(--hlborder); border-color: var(--hlborder); }
/* the in-file plan (launchinfile.js): the editor below is the plan file, which merges on top of it */
.lx-infile { font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); }
.lx-infile > summary { cursor: pointer; color: var(--muted, #888); }
.lx-infile-keys { max-height: 12em; overflow: auto; border: 1px solid var(--border, #333); }
.lx-infile-keys table { border-collapse: collapse; }
.lx-infile-keys td { padding: 0 6px; white-space: nowrap; vertical-align: baseline; }
/* the TOML in the code font; the layer words and the notes in the pane's own */
.lx-infile-keys td.lx-ik, .lx-infile-keys td.lx-iv, .lx-infile-keys tr.lx-isect td { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: var(--code-font-size); }
.lx-infile-keys td.lx-iv { white-space: pre-wrap; word-break: break-all; }
.lx-infile-keys td.lx-il { color: var(--muted, #888); }
.lx-infile-keys tr[data-layer="plan file"] td.lx-iv { color: var(--muted, #888); text-decoration: line-through; }
/* a key of a block above that does not pass down: muted, and nothing struck, because no value of it applies */
.lx-infile-keys tr.lx-isect td, .lx-infile-keys tr[data-layer="not taken"] td, .lx-infile-note { color: var(--muted, #888); }
.lx-infile-text { margin: 0; max-height: 12em; overflow: auto; font-size: var(--code-font-size); }
`;
  function ensureCss() {
    if ($("lxStyle")) return;
    const st = document.createElement("style");
    st.id = "lxStyle"; st.textContent = CSS;
    document.head.appendChild(st);
  }
  function planPathLabel(path) {
    const p = String(path || "");
    return { text: p.split(/[\\/]/).pop(), title: p };
  }
  function skeleton() {
    S.HOST.innerHTML = `
      <div class="lx-sub" id="lxSub"><button type="button" class="lx-again" id="lxAgain" data-verb="run"></button>
        <b id="lxSubName"></b><span class="lx-sum" id="lxSum"></span>
        <a class="lx-help" id="lxHelp" href="planref.html" target="_blank" rel="noopener" aria-label="Launch plan reference"
          title="Launch plan reference: how to write a plan, and every key" data-tip="help"></a></div>
      <div class="lx-note" id="lxPlanNote"></div>
      <div class="lx-result" id="lxResult"></div>
      <div class="imp-plan" id="lxImport" hidden></div>
      <details class="lx-infile" id="lxInfile" open hidden></details>
      <div class="lx-empty" id="lxEmpty" role="status" hidden></div>
      <details id="lxGpuSettings"><summary>GPUs and memory placement</summary>
        <div class="lx-modes" id="lxGpuFields" data-not-setting="launch plan keys, saved with the plan"></div><div class="lx-sum" id="lxGpuHelp"></div></details>
      <div class="lx-ed" id="lxEd" data-not-setting="the launch plan's text"></div>
      <div class="lx-status" id="lxStatus"></div>
      <div class="lx-foot" id="lxFoot">
        <label title="TOML: data; Python: executed code. Conversion keeps the old file as .prev" data-tip="help">format
          <select id="lxFormat" data-setting="launch.planFormat" aria-label="plan format and generated-comment style">
            <option value="toml">TOML</option>
            <option value="toml+comments">TOML + comments</option>
            <option value="python">Python</option>
            <option value="python+comments">Python + comments</option>
          </select></label>
        <button type="button" id="lxRegen" title="Reset inputs and launch settings to defaults" data-tip="help">reset plan</button>
        <button type="button" id="lxEval">re-evaluate</button>
        <button type="button" class="lx-chip" id="lxHeader"></button>
        <button type="button" id="lxHdrSave">save header</button>
        <button type="button" id="lxHdrClone" title="Create a private header copy for this plan" data-tip="help">clone to this plan</button>
        <button type="button" id="lxHdrBack" title="Return to plan; keep unsaved header text until page closes" data-tip="help">back to plan</button>
        <button type="button" class="lx-chip" id="lxBuildChip" data-tip="help"></button>
        <button type="button" class="lx-chip ciq-dot" id="lxCiqChip" title="Tune this kernel's ptxas heuristics against GPU timing, in the Compiler tab" data-tip="help">CompileIQ</button>
        <span id="lxPath"></span>
      </div>`;
    // The verbs live on the Execution pane's Overview tab; a page without that host keeps them here.
    const top = $("exTop") || S.HOST;
    top.insertAdjacentHTML("afterbegin", `
      <div class="lx-bar" id="lxBar">
        <div class="lx-verbs" role="group" aria-label="run this kernel">
          <button type="button" class="lx-verb" data-verb="run" id="lxRun">run</button>
          <button type="button" class="lx-verb" data-verb="time" id="lxTime">perf</button>
          <button type="button" class="lx-verb" data-verb="time" data-power="true" id="lxPower">power</button>
          <button type="button" class="lx-verb" data-verb="ktime" id="lxKtime">Warp timeline</button>
          <button type="button" class="lx-verb" data-verb="trace" id="edTrace">CUDA trace</button>
          <button type="button" class="lx-verb" data-verb="sass_trace" id="lxSassTrace">SASS trace</button>
          <button type="button" class="lx-verb" data-verb="profile" id="lxProf">profile</button>
          <button type="button" class="lx-verb" data-verb="build" id="lxBuild">recompile</button>
        </div>
        <div class="lx-chains">
          <button type="button" class="op-sect-verb lx-queue" id="lxAll" data-verb="all" data-tip="help">everything</button>
        </div>
      </div>
      <div class="ex-gpu" id="exGpu" role="status" hidden></div>
      <div class="ex-status">
        <div class="lx-note" id="lxNote"><span id="lxNoteText"></span></div>
        <div class="ex-plan" id="exPlan"></div>
        <div class="lx-modes" id="lxModes"></div>
        <div class="lx-cmp-warn" id="lxCmpWarn" role="status" hidden></div>
      </div>`);
    S.HOST.querySelectorAll("button").forEach(b => b.classList.add("ed-btn"));
    $("lxBar").querySelectorAll("button").forEach(b => b.classList.add("ed-btn"));
    $("lxBar").querySelectorAll("button.lx-verb").forEach((b) => {
      b.onclick = () => press(b.dataset.verb, { powerCapture: b.dataset.power === "true",
        buildOnly: b.dataset.verb === "build" });
    });
    $("lxAgain").onclick = () => ctrlEnter();
    const qPaint = paintQueue;
    $("lxAll").onclick = () => { if (window.LiveEdit && LiveEdit.queue && LiveEdit.queue.all) LiveEdit.queue.all.run(); };
    // The steps are read again when it is pointed at: this bar can paint before LiveEdit loads.
    $("lxAll").onpointerenter = $("lxAll").onfocus = () =>
      qPaint(window.LiveEdit && LiveEdit.queue ? LiveEdit.queue.state() : null);
    // The run modes are drawn again only when they change (paint), so one listener serves them all.
    $("lxModes").onchange = (ev) => {
      const el = ev.target;
      if (el.id === "lxCompareSel" || el.name === "lxCompare") setCompare(el.tagName === "SELECT" ? el.value : (el.checked ? "ref" : "none"));
      else if (el.id === "lxExpected" || el.name === "lxExpected") {
        const kernel = (S.SUB && S.SUB.name) || "";
        setExpectedOn(kernel, el.checked);
        paint();
      }
      else if (el.id === "lxRefSet") { setRefSet(refSetName(), el.value); paint(); }
      else if (el.id === "lxSeed") pickSeed(el);
    };
    const warn = $("lxCmpWarn");
    if (warn) warn.onclick = (ev) => {
      const b = ev.target && ev.target.closest && ev.target.closest("button[data-lx-act]");
      if (!b) return;
      const act = b.dataset.lxAct;
      if (act === "cmp-off") setCompare("none");
      // the press the compare refused, alone: a refused Perf runs as a Perf (launchrun.js refuseCompare), else a Run
      else if (act === "run-alone")
        launch(cmpRefused() && cmpRefused().timed ? "time" : "run", { cmp: "none", compareOverride: null });
    };
    if (!S.QWIRED) {
      S.QWIRED = true;
      document.addEventListener("kscope:queue", (e) => qPaint(e.detail));
      const qAgain = () => qPaint(window.LiveEdit && LiveEdit.queue ? LiveEdit.queue.state() : null);
      // whether this deployment profiles (NCU) lands with the boundary probe; a hover stashes the title it found
      document.addEventListener("kscope:boundary-probe", qAgain);
    }
    qPaint(null);
    $("exPlan").onclick = (ev) => {
      const a = ev.target.closest("a[data-tab]");
      if (!a) return;
      ev.preventDefault();
      if (window.OutputPane && OutputPane.selectTab) OutputPane.selectTab(a.dataset.tab);
    };
    $("lxImport").onclick = (ev) => {
      const b = ev.target.closest("button[data-imp-act]");
      if (!b || b.disabled) return;
      if (b.dataset.impAct === "regen") regenerate();
      else if (b.dataset.impAct === "ack") ackPointerTables();
    };
    $("lxEmpty").onclick = (ev) => {
      const b = ev.target.closest("button[data-act]");
      if (!b || b.disabled) return;
      if (b.dataset.act === "build") launch("build");
      else loadPlan();
    };
    $("lxRegen").onclick = regenerate;
    $("lxEval").onclick = evalPlan;
    const gpuFields = $("lxGpuFields");
    // An open fold says its own failed save beside the controls, so the status line takes it back when the fold closes.
    $("lxGpuSettings").addEventListener("toggle", () => T.paint());
    for (const type of ["keydown", "mousedown", "click"]) gpuFields.addEventListener(type, holdGpuControl, true);
    gpuFields.onchange = (event) => {
      const el = event.target;
      // A list that was open when the save began can still pick, so the select goes back to what the plan holds.
      if (S.GPU_SAVING) {
        if (el.tagName === "SELECT") el.selectedIndex = Math.max(0, [...el.options].findIndex((o) => o.defaultSelected));
        S.GPU_REFUSED = S.SAVE_ERR = S.GPU_ERR = "That GPU setting was not saved, because another save was still running.";
        T.paint();
        return;
      }
      if (el.dataset.multiGpu) {
        const resolved = S.PLAN && S.PLAN.resolved, count = resolved && resolved.gpu_count;
        // h5_every_gpu needs a fixed count, so a plan that saves every GPU's buffers comes back on 2, not "auto"
        const fresh = resolved && resolved.h5_every_gpu === true ? 2 : "auto";
        T.updatePlan({ multi_gpu: el.checked, gpu_count: el.checked ? (count && count !== 1 ? count : fresh) : 1 });
      }
      else if (el.dataset.gpuCount) T.updatePlan({ gpu_count: el.value === "auto" ? "auto" : Number(el.value) });
      else if (el.dataset.h5EveryGpu) T.updatePlan({ h5_every_gpu: el.checked });
      else if (el.dataset.gpuPlace) T.updatePlan({ places: { [el.dataset.gpuPlace]: el.value || null } });
      // a constant drops the binding of a scalar [dims] sets, so it takes its [dims] value again: a 0 in [args]
      // would override [dims] and send the kernel 0
      else if (el.dataset.gpuArg) T.updatePlan({ args: { [el.dataset.gpuArg]: el.value === "gpu" ? { gpu_id: true } : el.value === "count" ? { num_gpu: true }
        : inDims(S.PLAN && S.PLAN.resolved, el.dataset.gpuArg) ? null : 0 } });
    };
    const fs = $("lxFormat");
    fs.value = selFormatValue();
    fs.onchange = () => pickFormat(fs.value);
    $("lxBuildChip").onclick = () => {
      if (window.CompilePane && CompilePane.open) CompilePane.open();
    };
    $("lxCiqChip").onclick = () => {
      if (window.CompileIQ && CompileIQ.open) CompileIQ.open();
      else if (window.CompilePane && CompilePane.open) CompilePane.open();
    };
    $("lxHeader").onclick = () => { if (S.HDR) backToPlan(); else openHeader(); };
    $("lxHdrSave").onclick = saveHeader;
    $("lxHdrClone").onclick = cloneHeader;
    $("lxHdrBack").onclick = backToPlan;
    mountEditor();
  }
  // The GPU the open kernel's plan pins steers its build (launchpane.js pinnedGpu), so the SASS chip and the GPU
  // popover repaint when it changes: a plan that resolved after their last paint left them naming the picker's GPU.
  let lastPin;
  function announcePin() {
    const r = S.PLAN && S.PLAN.resolved;
    const key = ((r && typeof r.gpu_type === "string" && r.gpu_type) || "") + "|" + ((S.SUB && S.SUB.name) || "");
    if (key === lastPin) return;
    lastPin = key;
    try { document.dispatchEvent(new CustomEvent("kscope:plan-pin")); } catch (e) { /* no listener */ }
  }
  // The Timing tab's Perf & power settings show the plan's bench table (benchform.js), so they repaint when it changes.
  let lastBench;
  function announceBench() {
    const r = S.PLAN && S.PLAN.resolved;
    // bench and bench_timed too: bench = true and bench = false have no table, and the "Time plain runs" box shows
    // which. Whether a plan file exists too: an unevaluated one's box waits, and with no file it shows unchecked
    // (benchform.js timedOf)
    const key = JSON.stringify([(S.SUB && S.SUB.name) || "", S.FMT || "", !!S.PLAN, r ? r.bench_table || null : null,
                                r ? [!!r.bench, r.bench_timed === false] : null,
                                S.PLAN ? [!!S.PLAN.exists, !!S.PLAN.generated] : null,
                                !!(S.PLAN && LaunchRules.planBroken(S.PLAN))]);
    if (key === lastBench) return;
    lastBench = key;
    try { document.dispatchEvent(new CustomEvent("kscope:plan-bench")); } catch (e) { /* no listener */ }
  }
  // The Sweep tab lists the plan's sweep points, and its Run sweep follows this row's busy work and its GPU gates
  // (sweeppane.js startWhy), so it repaints when any of them changes.
  let lastLaunchState;
  // what LaunchPanel says holds a run (the GPU, the plan); none before the panel is up
  function launchGates() {
    const LP = window.LaunchPanel;
    if (!LP || !LP.gpuRefusal || !LP.blocked) return null;
    return [LP.gpuRefusal() || "", String(LP.blocked("run") || "")];
  }
  function announceLaunchState() {
    const r = S.PLAN && S.PLAN.resolved;
    const key = JSON.stringify([(S.SUB && S.SUB.name) || "", (S.SUB && S.SUB.fn) || "", !!S.PLAN,
                                r ? [r.sweep || null, r.shapes || null, r.gpu_type || null] : null,
                                !!(S.PLAN && LaunchRules.planBroken(S.PLAN)), rowBusyWord(), launchGates()]);
    if (key === lastLaunchState) return;
    lastLaunchState = key;
    try { document.dispatchEvent(new CustomEvent("kscope:launch-state")); } catch (e) { /* no listener */ }
  }
  // On an inline SASS build what a Run checks against follows the pin and the source's reference, which the build's
  // reply says, so the plan line and the save line's chip wait for that read; a plain kernel draws at once and names
  // the reference when the read lands (a Run itself still waits for it).
  const pinRead = () => markerBase() && kindOf(S.SUB) === "artifact" && S.CMP !== "none" && !refKnown();
  // The compare switch's state, for LaunchRules.compareChoice and compareOf.
  const compareState = () => ({ cmp: S.CMP, stack: stackNow(), ref: refPinned(), refStated: refStated(),
                                refWhy: refWhyNot(), stated: refTwinStated(),
                                twinFail: refTwinFail(), stateB: stateBNow(), markerBase: markerBase() });
  // The Run or Perf of the kernel on screen that its compare refused last ({kernel, timed}, launchrun.js), or null
  const cmpRefused = () => (S.CMP_REFUSED && S.SUB && S.CMP_REFUSED.kernel === S.SUB.name ? S.CMP_REFUSED : null);
  // Why the chooser's target cannot be used now (#lxCmpWarn), or "": a pin not read yet is no reason, since a Run waits
  // for it, so the line never flashes while the page loads. A refused Perf adds Perf's own reasons (the plan's
  // bench.pre), which a Run does not have.
  function compareWarnWhy(chosen, cst) {
    if (chosen === "none") return "";
    const st = cmpRefused() && cmpRefused().timed ? Object.assign({}, cst, { timed: true, plan: S.PLAN }) : cst;
    const pre = LaunchRules.comparePreWhy(chosen, st);
    if (pre || ((chosen === "ref" || chosen === "stated") && !refKnown())) return pre;
    return compareWhyNot(chosen, st);
  }
  function shortVid(v) {
    return v ? (window.KVName && KVName.short ? KVName.short(v) : String(v).slice(0, 10)) : "";
  }
  // The compare chooser: kept per kernel in this browser. Switching to "stated" builds the source's reference (even
  // after its build failed), which pins nothing; "ref" is the pin, which only a person or an agent sets.
  function setCompare(target) {
    const kernel = (S.SUB && S.SUB.name) || "";
    const val = typeof target === "boolean" ? (target ? "ref" : "none") : (COMPARE_TARGETS.indexOf(target) >= 0 ? target : "none");
    setCompareTarget(kernel, val);
    S.CMP_REFUSED = null;           // a new choice: what #lxCmpWarn said of the last press no longer holds
    if (val === "stated" && window.RefCompare) {
      RefCompare.forgetFail(kernel);
      if (RefCompare.ensureStated) RefCompare.ensureStated();
    }
    paint();
  }
  // The plan line: what the next launch resolves to. With no expected values it names what a Run compares the
  // outputs against instead, by the rule the request follows (launchrules.js compareOf), so it follows those boxes.
  // The __sass__ blocks' else branches are the CUDA trace's check, which the CUDA trace tab names.
  // The dropdown beside the compare choice: which of the compare's input sets run (docs/INPUT_CHECKS.md).
  const refSetName = () => (S.SUB && S.SUB.name) || "";
  const refSetOptions = () => refSetChoices(refSetName(), {
    seeds: Math.max(0, Math.round(Number(KSettings.get("launch.checkSeeds")) || 0)),
    nonfinite: Math.max(0, Math.round(Number(KSettings.get("launch.nonfinite")) || 0)) });
  // the words of a one-set pick, or ""
  function refSetShown() {
    const pick = refStateOf(refSetName()).refSet;
    if (!pick) return "";
    const hit = refSetOptions().find((c) => c.v === pick);
    return hit ? hit.l : "";
  }
  // The seed field beside that dropdown: a seed typed there is the pick "seed:N", which the
  // dropdown then shows, and an empty field takes a seed pick back to several seeds. Each seeded fill takes its values
  // from the seed, so a Run on the same seed gets the same inputs (docs/INPUT_CHECKS.md "Running one set").
  const MAX_SEED = 2 ** 31 - 1;
  const seedOf = (pick) => /^seed:\d+$/.test(String(pick)) ? String(pick).slice(5) : "";
  function pickSeed(box) {
    const text = box.value.trim(), kernel = refSetName();
    const n = /^\d{1,10}$/.test(text) ? Number(text) : NaN;
    if (text && !(n <= MAX_SEED)) { box.setAttribute("aria-invalid", "true"); return; }
    box.removeAttribute("aria-invalid");
    if (text) setRefSet(kernel, "seed:" + n);
    else if (seedOf(refStateOf(kernel).refSet)) setRefSet(kernel, "several");
    paint();
  }
  // "run only this seed" on a failed set's line: pick it, then press Run when Run can go; a press in flight leaves
  // the pick for the next one. The Run compares against the kernel's own choice, which this never changes: a target
  // that cannot be used now refuses the press in #lxCmpWarn, as any Run's does, and with compare off one set alone
  // proves nothing, so the press says so on the pane's note and stays pressable for when compare is on again.
  document.addEventListener("click", (ev) => {
    const b = ev.target && ev.target.closest && ev.target.closest("[data-refset]");
    if (!b || !S.SUB || b.dataset.refkernel !== refSetName()) return;
    ev.preventDefault();
    if (compareChoice(compareState()) === "none") {
      const why = "Compare is off for this kernel, so one set cannot run as a compare. Choose what to compare " +
        "against beside Run first.";
      b.title = why;
      T.setNote("no run — compare is off for this kernel", why);
      paint();
      return;
    }
    setRefSet(refSetName(), b.dataset.refset);
    paint();
    const run = $("lxRun");
    if (run && !run.disabled) run.click();
  });
  function paintPlanLine() {
    const sum = $("lxSum"), ov = $("exPlan");
    if (!sum || !ov) return false;
    const cst = compareState();
    const cmp = compareOf(cst);
    // a run on one chosen set says which, because what it proves is that set alone
    const one = cmp ? refSetShown() : "";
    const checks = (cmp === "ref" ? "checked vs reference"
      : cmp === "stated" ? "checked vs source ref"
      : cmp === "original" ? "checked vs original"
      : cmp ? ("checked vs " + shortVid(cmp)) : "") +
      (one ? " on " + one : "");
    const expOff = S.EXPECTED === false;
    const missing = planMissing();
    const waiting = !!(S.LOADING && !S.PLAN) || pinRead();
    const line = waiting ? "loading the plan…"
      : missing ? missingLine() : summaryLine(S.PLAN, checks, false, { expectedOff: expOff });
    // The Overview's line leaves out what a Run checks against, which its compare choice beside it shows, so it
    // keeps to one line; its hover is the whole line. A Project row has no compare choice there.
    const short = waiting || missing || kindOf(S.SUB) === "project" ? line : summaryLine(S.PLAN, checks, true, { expectedOff: expOff }) || line;
    const stale = !!(S.PLAN && S.PLAN.resolved_stale);
    const notes = S.PLAN && S.PLAN.summary && S.PLAN.summary.notes && S.PLAN.summary.notes.length
      ? S.PLAN.summary.notes.join("\n") : "";
    KElapsed.show(sum, esc(missing ? "" : line), waiting, S.planStartedAt);
    sum.classList.toggle("lx-stale", stale);
    // A narrow pane cuts each plan line, so its hover carries the whole line, only while it is cut (helptips.js
    // data-tip="cut"), unless the plan's notes are the hover: those are words the line does not show.
    sum.title = notes || (missing ? "" : line);
    if (notes) sum.removeAttribute("data-tip"); else sum.setAttribute("data-tip", "cut");
    // its hover shows the whole line only while it is cut, unless the hover holds words the line leaves out
    const whole = notes ? (short !== line ? line + "\n\n" : "") + notes : line;
    ov.innerHTML = !S.SUB || waitsForKernel(S.SUB) ? "" : `<a href="#" data-tab="launch" title="Edit the plan: ` +
      `grid, block, inputs and expected outputs" data-tip="help">plan</a>` +
      `<span class="ex-plansum${missing ? " ex-planmissing" : ""}" title="${esc(whole)}"` +
      `${whole === short ? ' data-tip="cut"' : ""}>${KElapsed.message(esc(short), waiting, S.planStartedAt)}</span>`;
    ov.classList.toggle("lx-stale", stale);
    return missing;
  }
  // The format select's own change: the comment style is launch.planComments, and the format converts the plan file.
  function pickFormat(v) {
    const half = String(v).split("+");
    KSettings.set("launch.planComments", half.length > 1);
    switchFormat(half[0]);
  }
  const paneChanged = (id) => { if (typeof KSettings !== "undefined" && KSettings.paneChanged) KSettings.paneChanged(id); };
  // Why the format select is greyed now (paint's fsel.disabled, in words), or "".
  function formatWhy(v) {
    if (!planBody(S.SUB)) return "no kernel with a launch plan is open";
    if (planFrozen()) return planFrozen();
    if (S.BUSY) return "the Launch pane is busy: ask again when the run ends";
    if (S.SAVING) return "the plan is saving: ask again in a moment";
    if (S.HDR) return "the plan header is open in the editor";
    if (planNeedsBuild()) return "the kernel needs a build before it has a plan";
    // the select would ask the person before dropping unsaved edits for a fresh default; the agent never drops them
    const to = String(v).split("+")[0];
    if (to !== S.FMT && S.DIRTY && (!S.PLAN || S.PLAN.generated || !S.PLAN.exists))
      return "the plan has unsaved edits that a fresh default would drop";
    return "";
  }
  // The CUDA trace's check of a kernel with __sass__ blocks: every block against its else branch, or one block.
  // with one block, "every block" and "block 0" are the same capture, so it is the only choice
  const traceScopes = () => ["block"].concat(blockCount() > 1
    ? Array.from({ length: blockCount() }, (_, i) => "block:" + i) : []);
  // Its select is in the CUDA trace tab, beside the "CUDA ops" box (index.html #edScope), shown with several blocks.
  function paintTraceScope(nblocks) {
    const wrap = $("edScopeWrap"), sel = $("edScope");
    if (!wrap || !sel) return;
    wrap.hidden = nblocks < 2 || !itersBoxShown(nblocks, S.SUB);
    // its options change only with the blocks, so a paint never closes the list a person has open
    const html = traceScopes().map((v) => `<option value="${v}">` +
      `${v === "block" ? "all " + nblocks + " blocks" : "block " + v.slice(6)}</option>`).join("");
    if (sel._drawn !== html) { sel.innerHTML = html; sel._drawn = html; }
    if (sel.value !== S.TRACE_SCOPE) sel.value = S.TRACE_SCOPE;
    sel.onchange = () => { S.TRACE_SCOPE = sel.value; paneChanged("output.traceScope"); };
    const tr = $("edTraceRefWrap"), trBox = $("edTraceRef");
    if (tr) tr.hidden = !itersBoxShown(nblocks, S.SUB);
    if (trBox) {
      trBox.checked = S.TRACE_REF !== false;
      trBox.onchange = () => { S.TRACE_REF = trBox.checked; paint(); };
    }
  }
  // The select and the trace scope as KSettings pane rows (docs/SETTINGS.md "Adding a setting"): a set does what the
  // control's own change does, so the agent's change and the person's take one path.
  if (typeof KSettings !== "undefined" && KSettings.define) {
    KSettings.define({ id: "launch.planFormat", cat: "launch", label: "Plan format", type: "select", default: "toml",
      page: "index", options: [{ v: "toml", l: "TOML" }, { v: "toml+comments", l: "TOML + comments" },
        { v: "python", l: "Python" }, { v: "python+comments", l: "Python + comments" }],
      hint: "The plan file's format; a change converts the saved plan and keeps the old one as .prev.",
      help: "The open kernel's plan file format; a change converts the saved plan and keeps the old file as .prev",
      pane: {
        get: () => selFormatValue(),
        set: (v) => {
          const why = formatWhy(v);
          if (why) return why;
          pickFormat(v);
          return undefined;
        } } });
    KSettings.define({ id: "output.traceRef", cat: "trace", label: "Compare with else", type: "bool",
      default: true, page: "index",
      help: "Compare each selected inline SASS block with its CUDA else branch during a CUDA trace.",
      pane: {
        get: () => S.TRACE_REF !== false,
        set: (v) => {
          if (!blockCount()) return "the open kernel has no __sass__ blocks";
          S.TRACE_REF = v;
          paint();
          return undefined;
        } } });
    KSettings.define({ id: "output.traceScope", cat: "trace", label: "CUDA trace checks", type: "select",
      default: "block", page: "index", options: () => traceScopes().map(v => ({ v, l: v === "block" ? "every block" : v })),
      hint: "With several __sass__ blocks: check every block against its else branch, or one block.",
      help: "With several __sass__ blocks: check every block's inputs and outputs against its else branch, or one block's",
      pane: {
        get: () => S.TRACE_SCOPE,
        set: (v) => {
          if (!blockCount()) return "the open kernel has no __sass__ blocks";
          if (traceScopes().indexOf(v) < 0) return "one of " + traceScopes().join(", ");
          S.TRACE_SCOPE = v;
          const ts = $("edScope");
          if (ts) ts.value = v;
          return undefined;
        } } });
  }
  function rowBusyWord() {
    if (S.BUSY) return S.BUSY_WORD || "busy";
    const live = window.LiveEdit;
    if (!live || !S.SUB || kindOf(S.SUB) !== "artifact" || S.SUB.name !== live.subject?.()?.name) return "";
    if (live.inlineSassBusy?.()) return "applying inline SASS";
    if (live.isBusy?.()) return "building";
    return live.loopOpen?.() ? "finishing" : "";
  }
  function rowBusy() { return !!rowBusyWord(); }
  function paint() {
    announcePin();
    announceBench();
    announceLaunchState();
    if (!S.HOST) return;
    // every status event, build and probe repaints: an open list keeps its pick (selecthold.js); the Warp
    // Timeline form (#ktCapture, the ktime tab) and the CUDA trace tab's block choice (#edScope) are this paint's too
    if (window.KHold && KHold.defer([S.HOST, $("exTop"), $("ktCapture"), $("edScope")], "launch", paint)) return;
    if (!$("lxBar")) skeleton();
    paintGpuSettings();
    const name = $("lxSubName");
    const label = subjectLabel(S.SUB);
    // The demangled function (app.js FnNames); the exact symbol rides the title.
    const F = window.FnNames;
    // An artifact named after its one kernel says the name once, not "softmax_rows · softmax_rows".
    const fnl = label && kindOf(S.SUB) === "artifact" && S.SUB.fn && F && F.label ? F.label(String(S.SUB.fn)) : "";
    name.textContent = !label ? "no kernel selected"
      : fnl ? (S.SUB.name && S.SUB.name !== fnl ? S.SUB.name + " · " + fnl : fnl) : label;
    // the hover says the exact subject only where the name on screen differs from it (the name wraps, never cuts)
    name.title = label && label !== name.textContent ? label : "";
    name.classList.toggle("lx-none", !label);
    const enter = enterVerb();
    const lxb = $("lxBuild");
    if (lxb) {
      const imp = importedSub(S.SUB);
      lxb.hidden = imp;
      lxb.style.display = imp ? "none" : "";   // .ed-btn outranks [hidden]
    }
    // Only the verbs this serve offers (verbShown): a cpu-only server shows build alone, and nothing it cannot run.
    const cpu = cpuOnlyNow();
    $("lxBar").querySelectorAll("button.lx-verb").forEach((b) => {
      if (b.dataset.verb === "build") return;
      const off = !verbShown(b.dataset.verb);
      b.hidden = off;
      b.style.display = off ? "none" : "";
    });
    const qa = $("lxAll");
    qa.hidden = cpu;
    qa.style.display = cpu ? "none" : "";
    // The verb in flight is marked busy (the press's own; a timed run is [time]; a hold matches the word). Every face
    // keeps its word, so a run of a fraction of a second never widens the bar; the busy word is on the hover and
    // the verdict line.
    const flying = flyingVerb();
    const busy = rowBusy();
    $("lxBar").querySelectorAll("button.lx-verb").forEach((b) => {
      const v = b.dataset.verb;
      // a visitor's preview greys no verb (launchrun.js), power included: its press asks them to sign in, where the
      // serve's power capture, which the preview never asked about, would grey it in an owner's words
      const why = blocked(v) || (b.dataset.power === "true" && !Panes.preview() && !UICaps.has("phased_timing.schema")
        ? "a server with power capture support" : "");
      // B stays pressable, so cancellable, even once its verb is refused (an edit since): A's end then shows why
      const ql = queueLookFor(v, b.dataset.power === "true", why);
      const pressable = !busy || ql === "next" || ql === "queued";
      b.disabled = (!!why && ql !== "queued") || !pressable;
      b.title = ql === "queued" ? queueTip(ql) : why ? ("needs " + why) : ql ? queueTip(ql)
        : busy ? "still " + rowBusyWord() : verbTip(b, v);
      if (!why && pressable) b.dataset.tip = "help"; else delete b.dataset.tip;
      markQueued(b, ql);
      // the verb Ctrl/⌘-Enter presses: a timed run presses perf, never power
      b.classList.toggle("lx-last", v === enter && !b.dataset.timed && b.dataset.power !== "true");
      const mine = S.BUSY && (flying ? v === flying && flyingFace(b) : (VERBS[v].busy === S.BUSY_WORD ||
        String(S.BUSY_WORD).split(/\s+/).indexOf(v) >= 0));
      if (mine) b.setAttribute("aria-busy", "true"); else b.removeAttribute("aria-busy");
      if (mine && !why) b.title = "still " + (flying && S.INFLIGHT ? VERBS[v].busy : S.BUSY_WORD) + sameKindLine();
      const face = b.dataset.power === "true" ? "power" : VERBS[v].label;
      if (b.textContent !== face) b.textContent = face;
    });
    // Everything builds and runs the working copy: not in a look, not while a press runs, and not while a verb it runs
    // is refused (no GPU, a broken or refused plan), in that verb's words.
    paintQueue(window.LiveEdit && LiveEdit.queue ? LiveEdit.queue.state() : null);
    paintAgain(enter);
    paintTabActions();
    paintGpuLine();
    const modes = [];
    const cst = compareState();
    const chosen = compareChoice(cst);
    const activeCmp = compareOf(cst);
    const compares = kindOf(S.SUB) !== "project" && !Panes.preview();
    const hasExpected = !!(S.PLAN && S.PLAN.summary && Array.isArray(S.PLAN.summary.expected) && S.PLAN.summary.expected.length);
    const cmpOpts = [];
    if (compares) {
      const kname = (S.SUB && S.SUB.name) || "";
      const RC = window.RefCompare;
      const pinnedOn = !!(RC && RC.pinned && RC.pinned());
      const pinned = (RC && RC.pinnedInfo ? RC.pinnedInfo() : null) || (RC && RC.pinnedRef ? RC.pinnedRef() : null);
      // the pin is the reference the source states now, never an earlier build of it (refcompare.js statedIs)
      const pinnedIsTwin = !!(pinned && RC && RC.pinIsStated && RC.pinIsStated(kname));
      const refLabel = pinnedOn
        ? (pinned ? (pinnedIsTwin ? "ref · source ref" : "ref · " + (shortVid(pinned.version_id) || "pinned")) : "ref · pinned")
        : "ref (nothing pinned)";
      cmpOpts.push({ v: "none", l: "off" });
      cmpOpts.push({ v: "ref", l: refLabel });
      // this source's reference, with its build state for the current build: built only when something asks for it
      if (((cst.refStated || cst.stated) && !pinnedIsTwin) || chosen === "stated") {
        const state = cst.stated ? "" : RC && RC.stating && RC.stating(kname) ? " · building"
          : cst.twinFail ? " · did not build" : " · not built yet";
        cmpOpts.push({ v: "stated", l: "source ref (else)" + state });
      }
      if ((!cst.markerBase && cst.stack) || chosen === "original")
        cmpOpts.push({ v: "original", l: "original" });
      if (cst.stateB || chosen === "stateB")
        cmpOpts.push({ v: "stateB", l: "state B" + (cst.stateB ? " · " + shortVid(cst.stateB) : "") });
      // a tutorial's kernel starts on its reference until the person picks: the chosen row says so
      const tutorial = !!(LaunchRules.isTutorialDefault && LaunchRules.isTutorialDefault(kname));
      if (tutorial) cmpOpts.forEach((c) => { if (c.v === chosen) c.l += " (tutorial default)"; });
      const cmpTip = "Choose what Run and Perf compare outputs against for this kernel." +
        (tutorial ? " This tutorial starts on its reference; a choice of yours is kept for this kernel." : "");
      modes.push(`<span class="lx-cmp" id="lxCompare"><label title="${esc(cmpTip)}" data-tip="help">` +
        `<span>compare</span><select id="lxCompareSel" name="lxCompare" aria-label="what Run and Perf compare outputs against" ` +
        `data-not-setting="a per-kernel compare choice, kept in this browser"></select></label></span>`);
      if (hasExpected)
        modes.push(`<label class="lx-cmp lx-exp" id="lxExpectedWrap" title="Check [expected] assertions from the launch plan" data-tip="help">` +
          `<input type="checkbox" id="lxExpected" name="lxExpected">expected</label>`);
    }
    // Which input sets that compare runs, only while there is a compare.
    const pick = refStateOf(refSetName()).refSet || "several";
    let sets = null;
    if (compares && (activeCmp || chosen !== "none")) {
      sets = refSetOptions();
      if (sets.length > 2 || pick !== "several")
        modes.push(`<label class="lx-cmp" title="Which input sets a compare runs. Several seeds runs your inputs, then each seed, and saves the data of your inputs. One choice runs only that set on both sides, and the .h5, NumScope report and every view hold its data." data-tip="help"><span>on</span>` +
          `<select id="lxRefSet" aria-label="which input sets a compare runs"></select></label>`);
      modes.push(`<label class="lx-cmp lx-seed" title="Run only this seed: both sides get the inputs it fills, and the ` +
        `same seed fills the same inputs on every Run. Enter sets it; empty goes back to several seeds." ` +
        `data-tip="help"><input type="text" id="lxSeed" inputmode="numeric" maxlength="10" size="6" ` +
        `spellcheck="false" placeholder="seed" aria-label="one seed to run" data-not-setting="a per-kernel pick for ` +
        `this page, as the input sets dropdown's"></label>`);
    }
    const nblocks = blockCount();
    if (nblocks >= 1 && traceScopes().indexOf(S.TRACE_SCOPE) < 0) S.TRACE_SCOPE = "block";
    paintTraceScope(nblocks);
    if (window.OutputPane && OutputPane.paintH5Save) OutputPane.paintH5Save();
    const host = $("lxModes"), html = cpu ? "" : modes.join("");
    if (host._drawn !== html) {
      const had = host.contains(document.activeElement) ? document.activeElement : null;
      host.innerHTML = html;
      host._drawn = html;
      const again = had && (had.id ? $(had.id) : had.name === "lxCompare" ? $("lxCompareSel") : null);
      if (again && had.id === "lxSeed") again.value = had.value;
      if (again) again.focus({ preventScroll: true });
    }
    const csel = $("lxCompareSel");
    if (csel && compares) {
      const copts = cmpOpts.map((c) => `<option value="${esc(c.v)}">${esc(c.l)}</option>`).join("");
      if (csel._drawn !== copts) { csel.innerHTML = copts; csel._drawn = copts; }
      if (csel.value !== chosen) csel.value = chosen;
    }
    const expBox = $("lxExpected");
    if (expBox) expBox.checked = S.EXPECTED !== false;
    const warnEl = $("lxCmpWarn");
    const cmpWhy = (!cpu && compares) ? compareWarnWhy(chosen, cst) : "";
    // a refused press is remembered only while #lxCmpWarn says something: a Run alone pressed later, for a reason that
    // came back, is a Run, not the verb of a press whose refusal ended
    if (!cmpWhy) S.CMP_REFUSED = null;
    if (warnEl) {
      const whtml = cmpWhy ? `<span>${esc(LaunchRules.compareRefusalWords(chosen, cmpWhy))}</span>` +
        `<button type="button" class="ed-btn" data-lx-act="run-alone">Run alone</button>` +
        `<button type="button" class="ed-btn" data-lx-act="cmp-off">Turn off</button>` : "";
      // drawn again only when its words change, so the button a refused press focused keeps the keyboard
      if (warnEl._drawn !== whtml) {
        const a = document.activeElement;
        const had = a && warnEl.contains(a) && a.dataset ? a.dataset.lxAct : "";
        warnEl.innerHTML = whtml;
        warnEl._drawn = whtml;
        const again = had ? warnEl.querySelector(`[data-lx-act="${had}"]`) : null;
        if (again) again.focus({ preventScroll: true });
      }
      warnEl.hidden = !cmpWhy;
    }
    const rs = $("lxRefSet");
    if (rs && sets) {
      const opts = sets.map((c) => `<option value="${esc(c.v)}">${esc(c.l)}</option>`).join("");
      if (rs._drawn !== opts) { rs.innerHTML = opts; rs._drawn = opts; }
      if (rs.value !== pick) rs.value = pick;
    }
    // the seed being typed keeps its text; otherwise the field shows the pick's seed, if the pick is one
    const sd = $("lxSeed");
    if (sd && document.activeElement !== sd) { sd.value = seedOf(pick); sd.removeAttribute("aria-invalid"); }
    host.inert = errorInNote();
    if (warnEl) warnEl.inert = errorInNote();
    const iw = $("edItersWrap");
    if (iw) iw.hidden = !itersBoxShown(nblocks, S.SUB);
    const ow = $("edOpsWrap");
    if (ow) ow.hidden = !itersBoxShown(nblocks, S.SUB);
    const trw = $("edTraceRefWrap");
    if (trw) trw.hidden = !itersBoxShown(nblocks, S.SUB);
    // the line range picks CUDA operations, so it shows only while they are recorded
    const lw = $("edLinesWrap");
    if (lw) lw.hidden = !itersBoxShown(nblocks, S.SUB) || !opsNow();
    if (window.OutputPane && OutputPane.paintTraceSize) OutputPane.paintTraceSize();
    if (window.OutputPane && OutputPane.paintSassTraceSize) OutputPane.paintSassTraceSize();
    // The Warp timeline form lives in the ktime tab: it paints when that tab shows (a page open repainted it
    // ~15 times while hidden, ~220 ms of script, style and layout). Its SASS blocks read starts now, as it did.
    const shown = Panes.paintWhenShown("ktime-form", $("ktCapture"), () => {
      paintKtimeForm();
      wireKtimeCapture();
      paintKtimePreview();
    });
    if (!shown) {
      refreshKtimeBlocks();
      // a change before the form was ever wired (a sections edit from the SASS listing) is applied when it is
      if (!S.KTFORM) S.ktimeChanged = () => { S.KTHELD = S.SUB; };
    }
    paintEmpty(paintPlanLine());
    paintImport();
    paintInfile();
    paintStatus();
    const noteHtml = (t, why) => t ? esc(t) + (why ? `<span class="lx-why">${esc(why)}</span>` : "") : "";
    // a note of the pane's own (a refused GPU switch) or a compile error comes first: the queued look stays on B
    const queued = S.NOTE || errorInNote() ? null : queuedNote();
    $("lxNoteText").innerHTML = queued ? esc(queued.text) : noteHtml(S.NOTE, S.NOTE_WHY);
    $("lxNote").title = queued ? queued.title
      : (errorInNote() && compileErrNow().text) || [S.NOTE, S.NOTE_WHY].filter(Boolean).join("\n");
    // Plan shows a verb's note too: Ctrl/⌘-Enter presses one from here.
    $("lxPlanNote").innerHTML = [noteHtml(S.PNOTE, S.PNOTE_WHY),
      $("exTop") ? noteHtml(S.NOTE, S.NOTE_WHY) : ""].filter(Boolean).join("<br>");
    $("lxResult").innerHTML = S.RESULT + (S.RESULT && S.RESULT_CLOCK &&
      typeof BuildProfile !== "undefined" && BuildProfile.clockHtml
        ? " &middot; " + BuildProfile.clockHtml(S.RESULT_CLOCK, "total") : "");
    // The whole path is the hover (it took the footer at 1366).
    const pp = planPathLabel(S.PLAN && S.PLAN.path && S.PLAN.exists ? S.PLAN.path : "");
    $("lxPath").textContent = pp.text;
    if (pp.title) $("lxPath").title = pp.title; else $("lxPath").removeAttribute("title");
    const hasPlan = !!planBody(S.SUB);
    // With no build there is nothing to generate a default from: [build] is the one way on.
    const unbuilt = planNeedsBuild();
    $("lxRegen").disabled = !hasPlan || S.BUSY || unbuilt;
    $("lxEval").disabled = !hasPlan || !(S.PLAN && S.PLAN.exists) || S.BUSY;
    const fsel = $("lxFormat");
    fsel.disabled = !hasPlan || S.BUSY || !!S.SAVING || S.HDR || unbuilt;
    if (fsel.value !== selFormatValue()) fsel.value = selFormatValue();
    // a conversion that landed, or another kernel's plan, reaches the agent's table once it is on screen
    paneChanged("launch.planFormat");
    paneChanged("output.traceRef");
    paneChanged("output.traceScope");
    // Look mode, and a kernel's reference twin: the plan text is read-only too.
    const frozen = planFrozen();
    if (S.ED) S.ED.setReadOnly(!hasPlan || !!frozen || !!S.GPU_SAVING);
    if (frozen) { $("lxRegen").disabled = true; fsel.disabled = true; }
    // the skeleton's hover comes back once the subject's plan is writable again
    $("lxRegen").title = frozen || "Reset inputs and launch settings to defaults";
    paintHeader();
    paintBuildChip();
  }
  // While a save is out a person's change does nothing, so what the fold shows is what is saved. The controls are not
  // `disabled`, because that would drop the focus (and the next arrow key would reach the plan's format select).
  const CHANGES_A_CONTROL = /^(.|Arrow.*|Page.*|Home|End|Enter)$/;
  function holdGpuControl(e) {
    if (!S.GPU_SAVING) return;
    if (e.type !== "keydown" || (CHANGES_A_CONTROL.test(e.key) && !e.ctrlKey && !e.metaKey)) e.preventDefault();
  }
  function paintGpuSettings() {
    const host = $("lxGpuFields"), help = $("lxGpuHelp");
    if (!host) return;
    // The save's own kernel keeps the fold as it is, and the save's end repaints it. Another kernel opened meanwhile
    // paints its own values at once and shares the hold. The ids let the focus guard find each control again.
    if (!S.GPU_SAVING || S.GPU_SAVING_GEN !== S.SGEN) drawGpuFields(host, help);
    help.classList.toggle("lx-bad", gpuErrInFold());
    if (gpuErrInFold()) help.textContent = S.SAVE_ERR;
    const held = (el, name) => { if (S.GPU_SAVING) el.setAttribute(name, "true"); else el.removeAttribute(name); };
    held(host, "aria-busy");
    host.querySelectorAll("input, select").forEach((control) => held(control, "aria-disabled"));
  }
  // whether the plan sets this scalar under [dims], the value it takes when [args] binds nothing to it
  function inDims(resolved, name) {
    return !!(resolved && resolved.dims && Object.prototype.hasOwnProperty.call(resolved.dims, name));
  }
  function drawGpuFields(host, help) {
    const resolved = S.PLAN && S.PLAN.resolved;
    const count = (resolved && resolved.gpu_count) || 1;
    const enabled = resolved && (resolved.multi_gpu === true ||
      (resolved.multi_gpu !== false && count !== 1));
    const disabled = !S.SUB || S.BUSY || S.HDR || S.FMT !== "toml" || !!planFrozen();
    const off = disabled ? " disabled" : "";
    const options = (values, chosen, barred) => values.map(([value, label]) =>
      `<option value="${esc(String(value))}"${String(value) === String(chosen) ? " selected" : ""}${barred === value ? " disabled" : ""}>${esc(label)}</option>`).join("");
    let html = `<label><input type="checkbox" id="lxGpuMulti" data-multi-gpu="true" aria-label="Multi-GPU"${resolved && resolved.multi_gpu === true ? " checked" : ""}${off}> Multi-GPU</label>` +
      `<label>GPUs <select id="lxGpuCount" data-gpu-count="true" aria-label="GPU count"${off || (!enabled ? " disabled" : "")}>` +
      // h5_every_gpu sizes its copies before the run, so it needs a fixed count
      options([["auto", "automatic (all local / 2 Modal)"]].concat(Array.from({length: 8}, (_, i) => [i + 1, String(i + 1)])), count,
        resolved && resolved.h5_every_gpu === true ? "auto" : null) + "</select></label>";
    html += everyGpuBox(resolved, enabled, count, off);
    for (const row of (resolved && resolved.args) || []) {
      // a scalar the plan sets under [dims] has no value of its own in the args; a [dims] expression (n = "a * b")
      // comes unevaluated, so only a plain number is named. A bound scalar names what choosing constant gives it.
      const dim = (resolved.dims || {})[row.name], bound = row.gpu_id || row.num_gpu;
      const value = !bound && row.value !== undefined ? row.value : typeof dim === "number" ? dim
        : bound && !inDims(resolved, row.name) ? 0 : undefined;
      if (row.kind === "buffer" && !row.pack) html +=
        `<label>${esc(row.name)} memory <select id="lxGpuPlace-${esc(row.name)}" data-gpu-place="${esc(row.name)}" aria-label="${esc(row.name)} memory placement"${off}>` +
        options([["", "automatic"], ["side0", "side 0"], ["side1", "side 1"], ["stripe", "striped"]], row.place || "") + "</select></label>";
      if (row.kind === "scalar" && ["i32", "u32", "i64", "u64"].includes(row.ctype || row.elem)) html +=
        `<label>${esc(row.name)} <select id="lxGpuArg-${esc(row.name)}" data-gpu-arg="${esc(row.name)}" aria-label="${esc(row.name)} GPU id binding"${off}>` +
        options([["value", value === undefined ? "constant" : "constant " + value], ["gpu", "GPU id"], ["count", "GPU count (num_gpu)"]], row.gpu_id ? "gpu" : row.num_gpu ? "count" : "value") + "</select></label>";
    }
    host.innerHTML = html;
    host.querySelector("[data-multi-gpu]").indeterminate = !!(enabled && resolved.multi_gpu == null);
    help.textContent = S.FMT !== "toml" ? "Edit GPU count, GPU id bindings and places in the Python plan, or convert it to TOML to use these controls."
      : "Off uses device 0. Automatic uses all available GPUs on a fixed server, or 2 on Modal. Modal stays single-GPU until Multi-GPU is explicitly enabled. A fixed count must be available. Every GPU gets identical starting buffers; only GPU 0 is checked and timed.";
  }
  // The plan's h5_every_gpu (docs/LAUNCH_PLAN.md), with what it adds to the run .h5 at most, from the plan summary,
  // before anything runs. Whether a run fits the readback budget is the serve's call (the copies' transport counts),
  // so the run refuses then, in words, rather than the page guessing.
  function everyGpuBox(resolved, enabled, count, off) {
    const on = !!(resolved && resolved.h5_every_gpu === true);
    const why = !enabled ? "needs Multi-GPU" : !(Number.isInteger(count) && count > 1) ? "needs a fixed GPU count" : "";
    const sum = on && S.PLAN && S.PLAN.summary && S.PLAN.summary.h5_every_gpu;
    const fb = (n) => (typeof fmtBytes === "function" ? fmtBytes(n) : n + " B");
    const size = sum && typeof sum.bytes === "number"
      ? ` <span class="lx-every-size" data-h5-every-size="true" title="${esc(sum.gpus + " GPUs × " + fb(sum.per_gpu_bytes))}">` +
        `(up to ${esc(fb(sum.bytes))} more)</span>`
      : "";
    const tip = why || "The run .h5 also holds <buffer>_0 to <buffer>_<N-1>, each buffer as that GPU held it: inputs before the launch, " +
      "outputs after it (and an input packed with an output after it too). Each copy keeps a buffer's read_back, else by default its " +
      "first 65,536 elements, and a run whose copies pass the readback budget refuses before it starts. Only GPU 0 is checked and timed.";
    return `<label title="${esc(tip)}"><input type="checkbox" id="lxGpuEvery" data-h5-every-gpu="true" aria-label="Save every GPU's inputs and outputs in the .h5"` +
      `${on ? " checked" : ""}${off || (why && !on ? " disabled" : "")}> Save every GPU's inputs and outputs in the .h5${size}</label>`;
  }
  // A result tab's own action button (#opLaunchNow) keeps its tab: the result lands
  // there whatever "after run" says. `data-verb` picks its icon.
  // Everything is one of LiveEdit's chains: its button runs the chain's steps and
  // wears their progress while it runs. Another chain (a file-watch trigger's own steps) greys it while it runs.
  const qWord = { run: "run", time: "perf", trace: "CUDA trace", sass_trace: "SASS trace",
                  profile: "NCU profile", ktime: "Warp timeline", power: "power" };
  function paintQueue(st) {
    const qb = $("lxAll"), C = window.LiveEdit && LiveEdit.queue ? LiveEdit.queue.all || null : null;
    if (!qb) return;
    const run = !!(st && st.state === "running");
    const mine = !!st && st.chain === "all";
    const steps = C ? C.steps() : [], note = C && C.note ? C.note() : "";
    // a step's verb that is grey greys this too, in that verb's words (no GPU, a broken or refused plan); with no
    // steps yet (or LiveEdit not loaded) it still runs only GPU work, so no GPU greys it in run's words
    const why = run ? "" : steps.map(v => chainBlocked(v)).find(Boolean) || (steps.length ? "" : gpuBlocked("run")) || "";
    // The face keeps its word, so the bar never widens: the running chain's place is a fill and the hover's first line.
    const place = run ? (st.at + 1) + "/" + st.steps.length : "";
    qb.textContent = "everything";
    qb.classList.toggle("lx-q-run", run && mine);
    qb.style.setProperty("--q-done", run && mine ? Math.round(100 * (st.at + 1) / st.steps.length) + "%" : "0%");
    qb.dataset.step = mine ? place : "";
    qb.disabled = run || rowBusy() || !!lookNow() || !!why;
    if (why) { qb.title = "needs " + why; delete qb.dataset.tip; return; }
    if (run && !mine) { qb.title = "still running step " + place; delete qb.dataset.tip; return; }
    if (!run && rowBusy()) { qb.title = "still " + rowBusyWord(); delete qb.dataset.tip; return; }
    qb.dataset.tip = "help";
    // a run that skipped NCU (the probe or the serve said none here, late) says why once, as the probe's note does
    const skip = mine && !note && st.skipped ? "No NCU profile here: " + st.skipped : "";
    qb.title = (run ? "Running step " + place + ": " + (qWord[st.steps[st.at]] || st.steps[st.at]) + "\n" : "") +
      (steps.length ? "Run " + steps.map(v => qWord[v] || v).join(" → ") + " in order; the first error stops the rest"
        : "This server offers no capture") +
      (note ? "\n" + note : "") + (skip ? "\n" + skip : "") +
      (mine && st.state === "stopped" && st.why ? "\nLast: " + st.why : "");
  }
  // A power press is a timed run of its own kind, so the run bar's power and the Timing tab's Power share its hover.
  function verbTip(b, verb) {
    return b.dataset.power === "true"
      ? "Sustained warm-cache capture with power, clocks and throttling graphs; adds seconds of GPU work"
      : VERBS[verb].tip;
  }
  // One queued follow-up (launchrun.js queueLook): the words of each look, five or six to read, the rest on the hover.
  // A is the press in flight, B the one queued.
  const runningFace = () => faceOf(flyingVerb(), S.INFLIGHT?.powerCapture === true);
  const runningWords = () => flyingVerb() === "time" ? runningFace() + " run" : runningFace();
  const queuedFace = () => S.QUEUED ? faceOf(S.QUEUED.verb, S.QUEUED.power) : "";
  // Each starts with its reason in five or six words, the rest on the next line.
  function queueTip(look) {
    const a = runningWords();
    if (look === "next")
      return "press to queue after your " + runningFace() + "\nYour " + a + " is still going. This runs right after " +
        "it, at the back of the shared GPU line. Press again to cancel.";
    if (look === "queued")
      return "queued: runs after your " + runningFace() + "\nIt runs right after your " + a + ", at the back of the " +
        "shared GPU line. Press again to cancel.";
    if (look === "full")
      return "one task is already queued\nCancel it first: press the queued " + queuedFace() + " again.";
    return SAME_KIND + "\nPerf and power are one verb, so one never queues behind the other.";
  }
  // why the running task's own button never queues, on its hover's second line while the queue is open
  const SAME_KIND = "same kind as your running task";
  const sameKindLine = () => queueOpen() ? "\n" + SAME_KIND : "";
  // A button's look for the queue: none while its verb is refused (``why``), except B's own, which a press cancels
  const queueLookFor = (verb, power, why) => {
    const look = queueLook(verb, power);
    return why && look !== "queued" ? "" : look;
  };
  function markQueued(b, look) {
    b.classList.toggle("lx-qnext", look === "next");
    b.classList.toggle("lx-queued", look === "queued");
    if (look === "queued") b.setAttribute("aria-pressed", "true"); else b.removeAttribute("aria-pressed");
  }
  // While B waits, the launch note's line (#lxNote, a reserved row) reads "perf runs after your run", its hover the
  // whole sentence; else null. Never a line of its own: one beside the bar wrapped it and moved every row under it.
  function queuedNote() {
    if (!S.QUEUED || !queueOpen()) return null;
    return { text: queuedFace() + " runs after your " + runningFace(),
             title: "Your " + queuedFace() + " is queued: it runs right after your " + runningWords() +
               ", at the back of the shared GPU line. Press it again to cancel." };
  }
  function flyingVerb() {
    if (!S.BUSY) return null;
    if (S.INFLIGHT) return (S.INFLIGHT.verb === "run" && (S.INFLIGHT.timed ?? S.TIMED)) ? "time" : S.INFLIGHT.verb;
    return S.HOLD_INFO ? S.HOLD_INFO.verb : null;      // an armed or compile-done run
  }
  // perf and power are one verb, time: only the face the press came from is in flight
  const flyingFace = (b) => !S.INFLIGHT || (b.dataset.power === "true") === (S.INFLIGHT.powerCapture === true);
  // A visitor's preview captures nothing, and a press opens the sign-in dialog (launchrun.js launch). So the capture
  // tabs' buttons read as sign-in actions, as the run bar does: a plain face (execpane.css .op-sect-signin), a title
  // that says why, and the run bar's line beside them. A person waiting for a seat is signed in and keeps them as they are.
  const SIGN_IN_VERBS = new Set(["ktime", "trace", "sass_trace", "profile"]);
  const SIGN_IN_TIP = "Capturing needs a GPU, and signing in turns it on.";
  const visitorNow = () => !!(window.Panes && Panes.preview && Panes.preview()) && !(window.KLine && KLine.on());
  function paintTabActions() {
    const flying = flyingVerb();
    const cpu = cpuOnlyNow();
    const visitor = visitorNow(), previewGpu = visitor ? previewGpuName() : null;
    document.querySelectorAll("[data-launch-verb]").forEach(b => {
      const verb = b.dataset.launchVerb, why = blocked(verb);
      // A cpu-only server runs none of these: the tab keeps its recorded results and drops the button.
      const off = cpu && verb !== "build";
      if (off || b.dataset.cpuHid) {
        b.hidden = off;
        b.style.display = off ? "none" : "";
        if (off) b.dataset.cpuHid = "1"; else delete b.dataset.cpuHid;
      }
      b.classList.add("op-sect-verb");
      b.dataset.verb = verb;
      const ql = queueLookFor(verb, b.dataset.power === "true", why);
      const pressable = !rowBusy() || ql === "next" || ql === "queued";
      b.disabled = (!!why && ql !== "queued") || !pressable;
      b.title = ql === "queued" ? queueTip(ql) : why ? "needs " + why : ql ? queueTip(ql)
        : rowBusy() ? "still " + rowBusyWord() : verbTip(b, verb);
      if (!why && pressable) b.dataset.tip = "help"; else delete b.dataset.tip;
      markQueued(b, ql);
      // the face keeps its word (paint above): the verb in flight is marked busy, its word on the hover
      const mine = S.BUSY && verb === flying && flyingFace(b);
      if (mine) b.setAttribute("aria-busy", "true"); else b.removeAttribute("aria-busy");
      if (mine && !why) b.title = "still " + (S.INFLIGHT ? VERBS[verb].busy : S.BUSY_WORD) + sameKindLine();
      // not while the row is busy (a guest's Build): the button is grey then and its title says what it waits for
      const signIn = visitor && !off && !b.disabled && SIGN_IN_VERBS.has(verb);
      b.classList.toggle("op-sect-signin", signIn);
      if (signIn) b.title = SIGN_IN_TIP;
      if (b.textContent !== b.dataset.launchLabel) b.textContent = b.dataset.launchLabel;
      b.onclick = () => press(verb, { afterRun: "stay", powerCapture: b.dataset.power === "true" });
      // A lasting reason shows beside a grey section action, not only in its title; transient ones keep to the
      // title. Three are lasting: no GPU, a plan locked to GPUs this server does not have, and an imported kernel
      // with no launch of this build to replay, whose Plan tab says what to import. A visitor's capture button is
      // not grey, but its sign-in line lasts too.
      const gpu = !!why && gpuOk() === false && why.indexOf("a GPU \u2014 ") === 0;
      const need = !gpu && why && importedSub(S.SUB) ? importNeedNow() : "", noLaunch = !!need && why === need;
      const locked = !!why && why === planArchRefused();
      const lasting = signIn || (!off && verb !== "build" && !b.dataset.launchQuiet && (gpu || noLaunch || locked));
      let w = b.nextElementSibling;
      if (lasting && !(w && w.classList.contains("op-sect-why"))) {
        w = document.createElement("span");
        w.className = "op-sect-why";
        b.after(w);
      }
      if (w && w.classList.contains("op-sect-why")) {
        w.hidden = !lasting;
        w.textContent = !lasting ? "" : signIn ? (previewGpu ? PREVIEW_RUN_ON(previewGpu) : "Sign in to run.")
          : noLaunch ? "needs " + need.split(" \u2014 ")[0] + " \u2014 see Plan"
          : locked ? "needs " + why.split(" \u2014 ")[0]
          : why === NOGPU_REFUSAL ? NOGPU_SHORT : CO_SHORT();
        w.title = !lasting || signIn ? "" : "needs " + why + (gpu && why !== NOGPU_REFUSAL ? CO_TIP() : "");
      }
    });
    // a crashed SASS trace's press into crash mode captures too, so it is grey when the tab's capture button is
    // (outputpane_traces.js crashOfferHtml)
    const st = blocked("sass_trace"), busy = !st && rowBusy();
    document.querySelectorAll(".st-crash-go").forEach(b => {
      b.disabled = !!st || busy;
      b.title = st ? "needs " + st : busy ? "still " + rowBusyWord() : "";
    });
  }
  // With no execution boundary every GPU verb is grey and a disabled button takes
  // no focus, so the reason is said once under the verbs with the server's
  // configured_why and hint verbatim. A compile error comes first and links its line.
  // Whether this server has no GPU to offer (cpu-only, or no execution boundary).
  function noGpuLine() { return cpuOnlyNow() || (!!S.SUB && gpuOk() === false); }
  // A visitor's preview on a GPU box: its recorded status names no GPU, so the run lines name the one the door marked
  // on the shell (door_preview.py Snapshot.for_box), where a signed-in person's runs go. Anywhere else this is null.
  function previewGpuName() {
    const gpu = window.Panes && Panes.preview && Panes.preview() && typeof document === "object" &&
      document.documentElement?.getAttribute?.("data-kg-preview-gpu");
    if (!gpu) return null;
    return window.Boundary && Boundary.boardName ? Boundary.boardName(gpu) : gpu;
  }
  function gpuLineHtml() {
    const diagnostic = S.SUB ? compileErrNow() : null;
    const older = diagnostic?.sourceChanged ? diagnostic : null;
    if (older)
      return `<span class="badge bad">${older.kind === "inline-sass" ? "inline SASS error" : "compile error"}</span> ` +
        // the error first, so a narrow pane cuts the explanation and not the error
        `<span class="ex-gpu-why" title="${esc(older.text)}"><code>${esc(older.text)}</code> ` +
        `The last build had this error. The next build checks your edit.</span>` +
        (older.line ? ` <a href="#" class="ex-gpu-line" data-line="${older.line}" data-path="${esc(older.path || "")}">` +
          `show line ${older.line}${older.path ? " of " + esc(older.path.split("/").pop()) : ""}</a>` : "");
    const ce = S.SUB ? compileErrNow() : null;
    const cpu = cpuOnlyNow();
    const noGpu = noGpuLine();
    // with no GPU here, fixing the error brings back a build, not GPU actions
    // An edit that does not compile: the serve refuses a run of this kernel in the same words. "the error"
    // shows its line, and on a tutorial copy "Restore original" is the button that does it. Anything else, a project
    // target included, has no original to restore, so the sentence ends at the fix.
    if (ce && !cpu && ce.kind !== "inline-sass" && !ce.arch_refused) {
      const fix = ce.line ? `<a href="#" class="ex-gpu-line" data-line="${ce.line}" data-path="${esc(ce.path || "")}">` +
        "the error</a>" : "the error";
      const lead = `<span class="ex-gpu-why ex-gpu-broken" title="${esc(ce.text)}">` +
        `Your edit doesn't compile, so there's nothing to run yet. Fix ${fix}`;
      return window.KFreshness?.tutorial?.(ce.file)
        ? lead + ', or </span><button type="button" class="ex-gpu-restore">Restore original</button><span>.</span>'
        : lead + ".</span>";
    }
    if (ce)
      return `<span class="badge bad">${ce.kind === "inline-sass" ? "inline SASS error" : "compile error"}</span> <span class="ex-gpu-why" title="${esc(ce.text)}">` +
        (cpu ? "" : noGpu ? "GPU actions unavailable; the build needs this error fixed: "
          : "GPU actions are waiting for this error to be fixed: ") + `<code>${esc(ce.text)}</code></span>` +
        (ce.line ? ` <a href="#" class="ex-gpu-line" data-line="${ce.line}" data-path="${esc(ce.path || "")}">` +
          `show line ${ce.line}${ce.path ? " of " + esc(ce.path.split("/").pop()) : ""}</a>` : "");
    // A cpu-only server: one plain line where the GPU verbs would be, with no setup advice (there is none to give).
    if (cpu) return `<span class="ex-gpu-why ex-cpu-only">${esc(CPU_ONLY_LINE)}</span>`;
    const previewGpu = previewGpuName();
    if (previewGpu) {
      const gpu = esc(previewGpu);
      return `<span class="ex-gpu-why ex-preview-gpu">${window.KLine && KLine.on() ? LINE_RUN_ON(gpu)
        : PREVIEW_RUN_ON(gpu)}</span>`;
    }
    if (!noGpu) {
      // a plan locked to GPUs this server does not have: a plain fact beside the grey verbs, the rest on its hover
      const locked = S.SUB ? planArchRefused() : "";
      return locked ? `<span class="ex-gpu-why" title="${esc("needs " + locked)}">This kernel needs ` +
        `${esc(locked.split(" \u2014 ")[0])}.</span>` : "";
    }
    const ex = (S.STATE && S.STATE.execution) || null;
    const why = (ex && ex.configured_why) || "";
    if (ex && ex.compile_only_arch)
      return `<span class="badge">compile only &middot; ${esc(ex.compile_only_arch)}</span> ` +
        `<span class="ex-gpu-why" title="${esc("GPU execution unavailable: " + (why || "compile only") + CO_TIP())}">` +
        `nothing runs on a GPU</span>`;
    // A preview whose shell marks no GPU (a door from before the marks) has no GPU to connect, and says so as its GPU
    // chip does (docs/VISITOR_PREVIEW.md), in the line's words for a person who waits for a seat (boundary_catalog.js
    // LINE_CHIP)
    const panes = window.Panes;
    if (panes && panes.preview && panes.preview())
      return `<span class="ex-gpu-why ex-preview-gpu">${window.KLine && KLine.on() ? "No GPU in this example."
        : "No GPU in this preview."}</span>`;
    // a serve that does not build (allow_run false) offers neither a build nor a GPU of the person's own
    const builds = !(panes && panes.statusSync && panes.statusSync() && panes.allowRun && !panes.allowRun());
    // The server's own why and the setup hint share one fold: inline, they pushed the fold out of view at 1366.
    const body = (why ? `<div class="ex-gpu-srvwhy">${esc(why)}</div>` : "") +
      (!(ex && ex.hint) ? ""
        : (window.Boundary && Boundary.hintHtml) ? Boundary.hintHtml(ex.hint)
        : `<div class="bnd-hint">${esc(ex.hint)}</div>`);
    const fold = body && builds
      ? `<details class="ex-gpu-hint"><summary>how to connect a GPU</summary>${body}</details>` : "";
    // a kernel's reference twin is never built here (launchrules.js blockedFor), so it is not offered as available
    const twin = S.SUB && S.SUB.kind === "artifact" && window.AppLive && AppLive.twinKernel
      ? AppLive.twinKernel(S.SUB.name) : null;
    return `<span class="badge warn">no GPU</span> <span class="ex-gpu-why">${twin || !builds ? ""
      : "Build available; "}GPU actions unavailable.</span>${fold}`;
  }
  // A compile error takes the status row's note, so nothing under it moves. Where the GPU line's own row already
  // shows (no GPU, a cpu-only server), the error takes that row's place instead, for the same reason.
  const errorInNote = () => !!(S.SUB && compileErrNow()) && !(cpuOnlyNow() || gpuOk() === false);
  function paintGpuLine() {
    const el = $("exGpu");
    if (!el) return;
    const error = errorInNote();
    const parent = error ? $("lxNote") : $("exTop");
    if (parent && el.parentElement !== parent) {
      if (error) parent.appendChild(el);
      else parent.insertBefore(el, parent.querySelector(".ex-status"));
    }
    $("lxNoteText").hidden = error;
    const html = gpuLineHtml();
    el.hidden = !html;
    if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; }
    // Keep the first lines of the opened help in the dock's scrolling area.
    const fold = el.querySelector("details.ex-gpu-hint");
    if (fold) fold.ontoggle = () => {
      if (!fold.open) return;
      requestAnimationFrame(() => requestAnimationFrame(() => {
        const first = fold.querySelector(".bnd-hint") || fold.querySelector(".ex-gpu-srvwhy") || fold;
        try { first.scrollIntoView({ block: "nearest" }); } catch (e) { /* detached */ }
      }));
    };
    const restore = el.querySelector("button.ex-gpu-restore");
    if (restore) restore.onclick = () => window.KFreshness?.restoreFailed(compileErrNow()?.file);
    const a = el.querySelector("a.ex-gpu-line");
    if (a) a.onclick = (ev) => {
      ev.preventDefault();
      const l = parseInt(a.dataset.line, 10);
      // The error's own file first, whatever tab is on screen; an empty path is the main source.
      const path = a.dataset.path || "";
      if (window.AppLive && AppLive.showFile) AppLive.showFile(path);
      if (l && window.SrcView && SrcView.revealLine) SrcView.revealLine(l);
    };
  }
  // Plan's one launch: saves the tab switch after an edit and says what Ctrl/⌘-Enter does.
  function paintAgain(v) {
    const b = $("lxAgain");
    if (!b) return;
    const V = VERBS[v];
    b.hidden = !S.SUB || !V || S.HDR || planMissing();
    if (b.hidden) return;
    const why = blocked(v);
    b.disabled = !!why || rowBusy();
    b.dataset.verb = v;
    const key = (window.KChrome && KChrome.kbdFace) ? KChrome.kbdFace("⏎") : "Ctrl/⌘⏎";
    // its word stays while an op runs (the title says which), so the plan's row does not reflow
    b.innerHTML = `<span class="lx-again-v">${esc(V.label)}</span>` + `<kbd>${esc(key)}</kbd>`;
    if (S.BUSY) b.setAttribute("aria-busy", "true"); else b.removeAttribute("aria-busy");
    b.title = why ? "needs " + why
      : rowBusy() ? "still " + rowBusyWord()
      : "Save the plan and " + V.label + " (" + key + " in the editor). ";
    if (!why && !rowBusy()) b.dataset.tip = "help"; else delete b.dataset.tip;
  }
  // No plan file and no default: one line says what to do and the editor hides, as
  // an empty editor reads as the plan. The refusal code picks the line, never its words.
  const BUILD_CODES = ["no_cubin", "needs_build"];
  function planMissing() {
    if (S.HDR || !S.SUB) return false;
    if (S.PLAN && (S.PLAN.exists || S.PLAN.source)) return false;
    return !!(apiDead() || S.PLAN_ERR || (S.PLAN && S.PLAN.generate_error));
  }
  function planNeedsBuild() {
    return planMissing() && !!S.PLAN && BUILD_CODES.indexOf(S.PLAN.generate_code) >= 0;
  }
  function missingLine() {
    if (importedSub(S.SUB)) {
      const need = importNeedNow();
      return need ? "none — needs " + need.split(" — ")[0]
        : "none — the captured launch cannot be replayed" +
          (S.PLAN && S.PLAN.generate_code ? " (" + S.PLAN.generate_code + ")" : "");
    }
    if (planNeedsBuild()) return "none yet — needs a build first";
    if (apiDead()) return "none — the serve has not answered";
    // First run: no plan yet is a state, not a fault.
    return S.PLAN ? "none yet — generated when you run"
      : planRefused() ? (window.KLine && KLine.on() ? LINE_NO_PLAN : PREVIEW_NO_PLAN) : "could not be read";
  }
  function importNeedNow() {
    return (typeof KImport === "object" && KImport && KImport.need)
      ? KImport.need(S.SUB && S.SUB.fn) : "";
  }
  // The replay view (IMPORT_BINARY.md §8.8): an imported kernel's captured launch, read only, above the editor.
  function paintImport() {
    const el = $("lxImport");
    if (!el) return;
    const b = importedSub(S.SUB) && S.PLAN && S.PLAN.import;
    const quiet = b && !b.launch && !b.stale && planMissing();
    const html = b && !quiet && !S.HDR && typeof KImport === "object" && KImport && KImport.planPanelHtml
      ? KImport.planPanelHtml(b, KImport.data ? KImport.data() : null, { format: S.FMT }) : "";
    el.hidden = !html;
    if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; }
    el.querySelectorAll("button[data-imp-act]").forEach((x) => { x.disabled = S.BUSY || !!S.SAVING; });
  }
  // The in-file plan, read only, above the editor (the plan file): a kernel with no #plan block shows nothing here.
  function paintInfile() {
    const el = $("lxInfile");
    if (!el) return;
    const html = S.PLAN && S.PLAN.infile && !S.HDR ? LaunchInfile.html(S.PLAN.infile) : "";
    el.hidden = !html;
    if (el.dataset.html !== html) { el.innerHTML = html; el.dataset.html = html; }
  }
  // The checked pointer tables go into [param_bytes] not_pointer_tables, then the usual save.
  function ackPointerTables() {
    const el = $("lxImport");
    if (!el || S.HDR || S.FMT !== "toml") return;
    const names = Array.from(el.querySelectorAll("input[data-imp-ptr]"))
      .filter((x) => x.checked).map((x) => x.dataset.impPtr);
    const text = S.ED ? S.ED.getValue() : S.TEXT;
    const next = KImport.ackPointerTables(text, names);
    if (next == null) {
      setPlanNote("this plan has no [param_bytes] table to acknowledge in");
      paint(); return;
    }
    if (S.ED) S.ED.setValue(next, true);
    onEdit(next);
    setPlanNote(names.length ? "acknowledged " + names.join(", ") + " as coincidences, not pointer tables"
                             : "cleared the pointer-table acknowledgement");
    flushSave();
  }
  // the plan read a visitor's preview does not hold (preview.js): said calmly, never asked again
  const planRefused = () => Panes.preview() && !S.PLAN && S.PLAN_ERR === KPreview.QUIET;
  function paintEmpty(missing) {
    const el = $("lxEmpty"), ed = $("lxEd");
    if (!el) return;
    if (ed) ed.style.display = missing ? "none" : "";
    el.hidden = !missing;
    if (!missing) { el.innerHTML = ""; return; }
    if (planRefused()) { el.innerHTML = `<div class="lx-emptyline">${KPreview.quietHtml()}</div>`; return; }
    const imported = importedSub(S.SUB);
    const build = planNeedsBuild() && !imported;
    // no serve is the page's state now, never a stored error, so a status that lands later takes the words away
    const why = (S.PLAN && S.PLAN.generate_error) || S.PLAN_ERR ||
      (apiDead() ? "the serve has not answered — reload the page once it runs" : "");
    const need = imported ? importNeedNow() : "";
    const head = imported ? (need
        ? "No plan — this imported kernel runs by replaying a captured launch, and it needs " + need + "."
        : "No plan — the captured launch cannot be replayed" +
          (S.PLAN && S.PLAN.generate_code ? " (" + S.PLAN.generate_code + ")" : "") + ".")
      : build ? "No plan yet — this kernel needs a build first."
      : apiDead() ? "No plan — the serve has not answered."
      : S.PLAN ? "No launch plan yet — it is generated when you run."
      : "The plan could not be read.";
    const act = imported ? "" : build ? "build" : apiDead() ? "" : "retry";
    const was = el.querySelector("details");
    el.innerHTML = `<div class="lx-emptyline"><span>${esc(head)}</span>` +
      (act ? `<button type="button" class="lx-emptyact" data-act="${act}" data-verb="${act === "build" ? "build" : ""}"` +
        `${S.BUSY ? " disabled" : ""}>${act === "build" ? "build"
          : "try again"}</button>` : "") + `</div>` +
      (why ? `<details class="lx-emptywhy"${was && was.open ? " open" : ""}><summary>why</summary>` +
        `<div>${esc(why)}</div></details>` : "");
  }
  function paintHeader() {
    const chip = $("lxHeader");
    if (!chip) return;
    let h = headerNow();
    const btn = { save: $("lxHdrSave"), clone: $("lxHdrClone"),
                  back: $("lxHdrBack") };
    if (!h && S.HDR) {
      // The plan stopped declaring its header while the file was open: never strand the editor on it.
      leaveHeader();
      h = headerNow();
    }
    if (!h) {
      chip.style.display = "none";
      for (const k in btn) if (btn[k]) btn[k].style.display = "none";
      return;
    }
    chip.style.display = "";
    chip.textContent = S.HDR ? "editing " + h.name + ".py" : headerChip(h);
    chip.title = S.HDR ? "press to go back to the plan file" : headerTitle(h);
    if (S.HDR) chip.dataset.tip = "help"; else delete chip.dataset.tip;
    chip.classList.toggle("lx-on", S.HDR);
    btn.save.style.display = S.HDR ? "" : "none";
    btn.save.disabled = !S.HDR_DIRTY || S.BUSY;
    btn.save.textContent = S.HDR_DIRTY ? "save header" : "header saved";
    btn.save.title = h.kind === "shared"
      ? "write the SHARED " + h.name + ".py — " + (h.used_by || 0) +
        " plan(s) use it, and it asks before it writes"
      : "";
    if (h.kind !== "shared") btn.save.removeAttribute("data-kstip");
    btn.clone.style.display = (S.HDR && h.kind === "shared") ? "" : "none";
    btn.clone.disabled = S.BUSY;
    btn.back.style.display = S.HDR ? "" : "none";
    btn.back.disabled = S.BUSY;
    // Regenerate and re-evaluate act on the plan: not while the editor holds another file.
    if (S.HDR) { $("lxRegen").disabled = true; $("lxEval").disabled = true; }
  }
  // A failed GPU settings save while the fold is open: the status line sits under the editor, out of view in a
  // third-height pane, so the fold's help line says it under the control that reverted.
  const gpuErrInFold = () => !!(S.SAVE_ERR && S.GPU_ERR === S.SAVE_ERR && $("lxGpuSettings")?.open);
  function paintStatus() {
    const s = $("lxStatus");
    if (!s) return;
    let text, bad = false, refuse = false, unreadLine = false;
    const hnow = headerNow();
    if (S.planWait) {
      KElapsed.show(s, esc(S.planWait.label), true, S.planWait.startedAt);
      s.className = "lx-status"; return;
    }
    if (S.HDR && !S.SAVE_ERR && !brokenLine(S.PLAN)) {
      const n = hnow ? (hnow.used_by || 0) : 0;
      const where = hnow && hnow.kind === "local"
        ? "this plan's own copy"
        : "SHARED by " + n + " plan" + (n === 1 ? "" : "s");
      s.textContent = "header " + S.HDR_NAME + ".py · " + where +
        (S.HDR_DIRTY ? " · unsaved — press [save header]" : " · saved");
      s.className = "lx-status " + (S.HDR_DIRTY ? "lx-bad" : "lx-ok");
      s.title = hnow ? String(hnow.path || "") : "";
      return;
    }
    if (S.SAVE_ERR && !gpuErrInFold()) { text = S.SAVE_ERR; bad = true; }
    // typing a fix: the saved plan's broken evaluation is not the edited text's. A visitor's preview never saves the
    // edit by itself (launchpane.js scheduleSave), so there the line promises no save.
    else if (S.DIRTY)
      text = Panes.preview() ? "unsaved — kept on this page only" : "unsaved — saves 1 s after you stop typing";
    else if (brokenLine(S.PLAN)) { text = brokenLine(S.PLAN, true); bad = true; }
    else if (S.PLAN && S.PLAN.exists && S.PLAN.resolved && !S.PLAN.resolved_stale) {
      // the format is the select's and the file name's beside this line, so it is not said a third time here
      text = "saved · plan ok" + (S.PLAN.h5 ? " · inputs.h5 written" : "");
      const risk = atRiskLine(S.PLAN);
      if (risk) text += " · " + risk;
    }
    else if (S.PLAN && S.PLAN.generated) text = "default " + S.FMT + " plan — Ctrl/⌘-Enter saves + runs";
    else if (S.PLAN && S.PLAN.exists) {
      const next = onRunLine(S.PLAN);
      unreadLine = !S.PLAN.resolved && !!S.PLAN.resolved_error;
      text = "saved · " + (S.PLAN.resolved ? "changed since its evaluation"
        : S.PLAN.resolved_error ? "evaluation unreadable" : "not evaluated") +
        (next ? " — " + next : "");
      refuse = !!(S.PLAN.on_run && S.PLAN.on_run.action === "refuse");
    }
    else text = planBody(S.SUB) ? "" : "no plan for this subject";
    if (S.PLAN && S.PLAN.eval && S.PLAN.eval.stdout && !bad)
      text += " · plan printed: " + String(S.PLAN.eval.stdout).trim().slice(0, 120);
    // an evaluation the serve failed on its own state blocks nothing, but an explicit re-evaluate never fails in
    // silence: a short note, with the serve's whole error on the hover
    const failNote = (bad || S.DIRTY || S.SAVING) ? "" : serveFailNote(S.PLAN);
    if (failNote) text += " · " + failNote;
    KElapsed.show(s, esc(text));
    s.className = "lx-status " + (bad || refuse ? "lx-bad" : "lx-ok");
    // only while this line is the unreadable evaluation's, not an unsaved draft's or a failed save's
    const unreadable = unreadLine ? "The saved evaluation is unreadable: " + S.PLAN.resolved_error : "";
    if (bad && S.PLAN && S.PLAN.eval && S.PLAN.eval.tb) s.title = S.PLAN.eval.tb;
    else if (refuse) s.title = [unreadable, S.PLAN.on_run.error || "",
      ...(S.PLAN.on_run.fixes || []).map(f => "· " + f)].filter(Boolean).join("\n");
    // the saved evaluation the serve could not read, and why (an older schema or a corrupt file)
    else if (unreadable) s.title = unreadable;
    else if (failNote) s.title = String(S.PLAN.eval.error || "");
    else if (S.PLAN && S.PLAN.stale_why && S.PLAN.stale_why.length)
      // the line already says the plan changed, so the hover holds only the reasons it does not say
      s.title = S.PLAN.stale_why.filter(why => !why.startsWith("the plan file changed")).join("; ");
    // The serve's fixes, without its dated why or the script path inside them.
    else if (S.PLAN && S.PLAN.at_risk)
      s.title = ["The fills may draw other bytes than this evaluation did.",
        ...(S.PLAN.at_risk.fixes || []).map(f => "· " + String(f)
          .replace(/ \(scripts\/[^)]*\)/g, "").replace(/ of \d{4}-\d{2}-\d{2}/g, ""))].join("\n");
    else s.title = "";
  }
  // The nvcc chip is a face of compilepane.js's build record; a click opens that tab.
  function paintBuildChip() {
    const chip = $("lxBuildChip");
    if (!chip) return;
    const isArt = S.SUB && kindOf(S.SUB) === "artifact";
    const ciq = $("lxCiqChip");
    // CompileIQ tunes against GPU timing: a cpu-only server offers none (compileiq.js stays dormant there)
    if (ciq) ciq.style.display = isArt && !cpuOnlyNow() ? "" : "none";
    // A look has no record to show (the Compiler card does not load one), so the chip would read "nvcc: …" throughout.
    const hide = !isArt || lookNow();
    // The chip's margin-left:auto holds the CompileIQ chip and the file name at the right edge; with it hidden, the
    // first of those still shown takes that margin, so a look does not pull them left.
    const path = $("lxPath"), lead = ciq && ciq.style.display !== "none" ? ciq : path;
    for (const e of [ciq, path]) if (e) e.style.marginLeft = hide && e === lead ? "auto" : "";
    if (hide) { chip.style.display = "none"; return; }
    chip.style.display = "";
    const CP = window.CompilePane;
    const note = CP && CP.importNote ? CP.importNote() : null;
    if (note) {
      chip.textContent = note;
      chip.title = "The ptxas options this imported cubin was built with, from its build note: nothing here compiles it";
      return;
    }
    const rec = CP && CP.record ? CP.record(S.SUB.name) : null;
    const flags = rec && Array.isArray(rec.nvcc_flags) ? rec.nvcc_flags : null;
    const pol = rec && rec.build && rec.build.nvcc_policy;
    chip.textContent = "NVCC: " + (!rec ? /* not a wait: an abbreviated value or static text. */ "…"
      // "no flags", the Compiler tab's own words for an empty flag list ("plain (opted out)" was jargon)
      : flags ? (flags.length ? flags.join(" ") : "no flags")
      : ((rec.nvcc_default || []).join(" ") || "no flags") + " (default)")
      + (pol === "fast_math" ? " (fast_math)" : "");
    chip.title = "Open this kernel's compile settings in the Compiler tab";
  }
  return { CSS, ensureCss, planPathLabel, skeleton, paint, flyingVerb, paintTabActions, rowBusyWord,
    gpuLineHtml, paintGpuLine, planMissing, ackPointerTables, paintHeader, paintStatus,
    paintBuildChip, pinRead };
};
