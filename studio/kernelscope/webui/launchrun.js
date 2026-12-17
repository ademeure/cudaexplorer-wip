"use strict";
// The launch pane's dispatch: one press of a verb, the refusals that stop it,
// the cancel chain and the result line (launchpane.js assembles the parts).
globalThis.LaunchParts = globalThis.LaunchParts || {};
LaunchParts.run = function (S, T) {
  const { CAPS, LOOK_REFUSAL, VERBS, blockedFor, gpuBlockedFor, esc, hasVerb, kindOf, ktimePicked, ktimeStampsOf,
    ktimeOptions,
    ktimePlanLine, newCancelId, paramsFor, planBody, sameSubject, subjectKey, subjectLabel,
    planBroken, planRefusal, chainBlockedFor, buildCures, verbsFor, waitFor } = LaunchRules;
  const { API, MARKS_WAIT_MS, apiDead, blockCount, compileErrNow, flushSave, gpuOk, itersNow, opsNow,
    ktimeMarksWhy, loadPlan, marksDecision, marksParamNow, marksQuery, marksRead,
    marksSignature, markerBase, paneEngine, planChanged, pressBag, recordPress, refKnown, refPinned, refStated, refWhyNot,
    refreshMarks,
    revealLaunch, saveCapture, setNote, setPlanNote, sourceAhead, buildFirstWhy, inlineCuredByABuild, stackNow, typeIsMarks, viewerSubject,
    warpText, planFrozen } = T;

  // Its first sentence when that says what to do, else that and its last (where serve/run.py puts the action).
  function refusalWords(err) {
    const s = String(err || "the serve will not run this patch").split(/(?<=\.) /);
    return /\brun\b|instead|\bfirst\b/i.test(s[0]) || s.length < 2 ? s[0] : s[0] + " " + s[s.length - 1];
  }
  // While the kernel, its build and the SASS stack top match the plan check that was refused.
  function twinRefusal() {
    if (!S.KTTWIN || !S.SUB || subjectKey(S.SUB) !== S.KTTWIN.key) return "";
    const data = window.AppLive && AppLive.artifact ? (AppLive.artifact() || {}).data : null;
    const kb = window.SassEdit && SassEdit.ktimeBlocks ? SassEdit.ktimeBlocks() : null;
    const top = kb && Number.isInteger(kb.top) ? kb.top : null;
    return data === S.KTTWIN.data && top === S.KTTWIN.pid ? S.KTTWIN.why : "";
  }
  // The kernel whose reference twin the subject is (AppLive.twinKernel), else "": its kernel's builds rebuild it.
  function refTwinOf(sub) {
    if (!sub || kindOf(sub) !== "artifact" || typeof AppLive !== "object" || !AppLive || !AppLive.twinKernel) return "";
    return AppLive.twinKernel(sub.name) || "";
  }
  function importedSub(sub) {
    if (!sub || kindOf(sub) !== "artifact" || typeof AppLive !== "object" || !AppLive ||
        !AppLive.artifact) return false;
    const a = AppLive.artifact();
    return !!(a && a.data && a.data.origin === "import" &&
              String(a.file || "").replace(/\.json$/, "") === sub.name);
  }
  const noKernelNow = () => !!(window.KSubject && KSubject.none && KSubject.none());
  const waitsForKernel = (sub) => noKernelNow() && kindOf(sub) !== "project";
  const NOKERNEL_NOTE = "No kernel open";
  const lookNow = () => (window.KSubject && KSubject.looking ? KSubject.looking() : null);
  function stateFor() {
    const compileError = compileErrNow();
    return { look: lookNow(), plan: S.PLAN, timed: S.TIMED, powerCapture: false, cmp: S.CMP,
             expected: T.expectedNow ? T.expectedNow() : true,
             traceRef: T.traceRefNow ? T.traceRefNow() : true,
             ...LaunchRules.refStateOf(S.SUB && S.SUB.name),
             rbInputs: S.RB_INPUTS, rbOutputs: S.RB_OUTPUTS, readbackStorage: S.READBACK_STORAGE,
             warp: warpText(), iters: itersNow(), ops: opsNow(), lines: KSettings.get("output.traceLines"),
             profmode: S.PROFMODE,
             // "Auto-download .ncu-rep" needs the report to save it (dlready.js)
             report: window.DlReady ? DlReady.wantReport(S.REPORT) : S.REPORT,
             ncuClock: KSettings.get("timing.ncuClock"), ncuCache: KSettings.get("timing.ncuCache"),
             loops: S.KTLOOPS, ktime: S.KTCAPTURE, marks: marksParamNow(),
             stFirst: KSettings.get("sasstrace.first"), stCount: KSettings.get("sasstrace.count"),
             stKeep: KSettings.get("sasstrace.keep"), stReads: KSettings.get("sasstrace.reads"),
             stBlocks: KSettings.get("sasstrace.blocks"), stMemory: KSettings.get("sasstrace.memory"),
             stRing: KSettings.get("sasstrace.ringBytes"), stLanes: KSettings.get("sasstrace.lanes"),
             stRange: KSettings.get("sasstrace.range"), stProfile: KSettings.get("sasstrace.profile"),
             stCta: KSettings.get("sasstrace.cta"), stWarpInCta: KSettings.get("sasstrace.warpInCta"),
             stCaptureMode: KSettings.get("sasstrace.captureMode"), stFence: KSettings.get("sasstrace.fence"),
             // A source without blocks must never send a scope it cannot honour.
             traceScope: blockCount() > 0 ? S.TRACE_SCOPE : "parts",
             traceBlocks: blockCount(),
             stack: stackNow(), ref: refPinned(), refStated: refStated(), refWhy: refWhyNot(),
             stated: T.refTwinStated ? T.refTwinStated() : false,
             twinFail: T.refTwinFail ? T.refTwinFail() : "",
             stateB: T.stateBNow ? T.stateBNow() : null,
             markerBase: markerBase(),
             // a long function's section, the SASS pane selection (sasssection.js): blockedFor and paramsFor read it
             // from this one state, on a press, an After-build fire and an after-apply fire alike
             section: globalThis.SassSection ? SassSection.state() : null,
             subject: S.SUB, busy: S.BUSY, busyWord: S.BUSY_WORD, gpu: gpuOk(),
             cpuOnly: !!(globalThis.Panes && globalThis.Panes.cpuOnlyNow && globalThis.Panes.cpuOnlyNow()),
             noKernel: noKernelNow(),
             gpuWhy: (S.STATE && S.STATE.execution && S.STATE.execution.compile_only_arch)
               ? (S.STATE.execution.configured_why || "compile only: no GPU run") : null,
             imported: importedSub(S.SUB),
             importRuns: !!(typeof KImport === "object" && KImport && KImport.canRun &&
                            KImport.canRun(S.SUB && S.SUB.fn)),
             importNeed: (typeof KImport === "object" && KImport && KImport.need)
               ? KImport.need(S.SUB && S.SUB.fn) : "",
             importVerbs: CAPS.import_verbs,
             importStale: (S.PLAN && S.PLAN.import && S.PLAN.import.stale) || null,
             srcAhead: sourceAhead(), buildFirst: buildFirstWhy(), twin: twinRefusal(), refTwin: refTwinOf(S.SUB),
             // Diagnostics for different source stay visible, but cannot refuse this source.
             compileErr: compileError?.sourceChanged ? null : compileError,
             // A failed save is neither "saving" nor a broken plan: the press is the retry.
             saving: !!S.SAVING || (S.DIRTY && !S.SAVE_FAIL), hdrDirty: S.HDR && S.HDR_DIRTY,
             // ...nor does the saved plan's last evaluation block it: the edited text has not been evaluated yet.
             // A resolved file the serve cannot read (resolved_error) is no broken plan: the verbs follow the
             // serve's on_run, so they run it when it evaluates first and refuse in its words when it refuses.
             broken: !!(S.PLAN && S.PLAN.exists && !S.PLAN.generated &&
                        !(S.DIRTY && S.SAVE_FAIL) && (S.SAVE_ERR || planBroken(S.PLAN))),
             // ...an edited text is saved and evaluated again by the press, so only the saved plan's refusal counts
             planRefused: S.DIRTY ? "" : planRefusal(S.PLAN),
             planArchRefused: planArchRefused() };
  }
  // Why the plan's `allowed_arches` keeps this server's GPUs from running it, or "" (launchrules.js planArchRefusal).
  function planArchRefused() {
    const B = window.Boundary;
    // a plan that pins no GPU runs where the serve sends this build, not on a default that cannot load it
    const gpu = B && B.resolveRunGpu
      ? B.resolveRunGpu(window.AppLive && AppLive.arch ? AppLive.arch() : null, S.SUB && S.SUB.name) : null;
    return S.DIRTY ? "" : LaunchRules.planArchRefusal(S.PLAN, B && B.catalog && B.catalog() ? B.catalog().gpus : null, gpu);
  }
  // `opts` overrides per call: the armed source-strip modes pass {timed} so time and run keep their meaning.
  const paramsOf = (verb, opts) =>
    paramsFor(verb, opts ? Object.assign(stateFor(), opts) : stateFor());
  // A Time press on an untimed bag: the timed bench, the phased-timing choice that goes with it (none: none), and the
  // timed bag's compare with the input sets that follow it, so a Power capture runs alone (launchrules.js compareOf).
  // `own`: the press brought a bag of its own (a replay, a resumed run), whose compare stands.
  function timedInto(params, timed, own) {
    params.bench = timed.bench;
    if (timed.phased_timing !== undefined) params.phased_timing = timed.phased_timing;
    else delete params.phased_timing;
    if (!own) {
      params.compare = timed.compare;
      if (timed.input_checks !== undefined) params.input_checks = timed.input_checks;
      else delete params.input_checks;
    }
    return params;
  }
  // A compare the press chose for itself ("Run alone" sends compareOverride: null) rides every bag the press hands on:
  // the one "rerun last" keeps, a build's retry and the step a build-first press fires. Running alone takes the input
  // sets away with the compare they belong to, as the build-first run's fire does (livearmed.js LiveParts.stepInto),
  // so a replay or a retry runs the inputs that run ran.
  function ownCompare(bag, opts) {
    if (!bag || !opts || opts.compareOverride === undefined) return bag;
    bag.compare = opts.compareOverride;
    if (opts.compareOverride == null) delete bag.input_checks;
    return bag;
  }
  // The keys a build-first press hands the run its build fires (livearmed.js fireArmedInner), beside the panel's bag:
  // a Perf's or Power's bench and phases, a Power capture's solo run, and a compare of the press's own. A Perf's
  // compare is the fire's, decided on the pin the build leaves, so a bag read before that pin never overwrites it.
  function stepOf(then, opts) {
    let step = null;
    if (then === "time") {
      step = paramsFor("run", Object.assign(stateFor(), { timed: true, powerCapture: opts.powerCapture === true }));
      if (opts.powerCapture !== true) { delete step.compare; delete step.input_checks; }
    }
    if (opts.compareOverride !== undefined) step = ownCompare(step || {}, opts);
    // an NCU profile with its own parameters (the NCU card's "Count instructions", mode metrics and its metrics, and
    // "Try the full profile", full_no_pm and a 'timeout') keeps them through the build it waits for, rather than
    // taking the panel's mode
    if (then === "profile" && opts.params) {
      const p = opts.params;
      if (Array.isArray(p.profmetrics)) step = { profmode: "metrics", profmetrics: p.profmetrics.slice() };
      else if (p.proftimeout > 0) step = { profmode: p.profmode, proftimeout: p.proftimeout };
    }
    return step;
  }
  // Whether a Run or Perf of `sub` follows the kernel's compare chooser: a press with a compare of its own (Run alone,
  // a replay, a resumed run) and a Power capture, which runs alone, do not.
  const followsChooser = (sub, verb, opts) => verb === "run" && opts.powerCapture !== true &&
    kindOf(sub) === "artifact" && !opts.params && !opts.resume && opts.compareOverride === undefined && opts.cmp !== "none";
  // Why a Run or Perf of `sub` cannot compare as the kernel's chooser says (#lxCmpWarn), or "". A pin the page has not
  // read yet is no reason: the run waits for it (RefCompare.whenKnown, comparePinUnread). A press, an armed run and an
  // Apply's run all refuse with it, so none drops its compare in silence.
  function compareBlockedWhy(sub, verb, opts) {
    opts = opts || {};
    if (!followsChooser(sub, verb, opts)) return "";
    const st = Object.assign(stateFor(), opts, { timed: !!opts.timed });
    const ch = LaunchRules.compareChoice(st);
    if (ch === "none") return "";
    // the plan's bench.pre refuses a Perf whatever the pin says
    const pre = LaunchRules.comparePreWhy(ch, st);
    if (pre || ((ch === "ref" || ch === "stated") && !refKnown())) return pre;
    return LaunchRules.compareWhyNot(ch, st);
  }
  // Whether a Run or Perf of `sub` compares against a pin the page has not read yet ("ref" or "stated" while the pin
  // is unread, or a starting kernel whose default compare that pin decides), so it must wait for the read before
  // compareBlockedWhy can answer for it.
  function comparePinUnread(sub, verb, opts) {
    opts = opts || {};
    if (!followsChooser(sub, verb, opts) || refKnown()) return false;
    return LaunchRules.defaultUnread(sub.name) ||
      ["ref", "stated"].includes(LaunchRules.compareChoice(Object.assign(stateFor(), opts)));
  }
  // That refusal for the kernel on screen in #lxCmpWarn's words, or "" (LaunchPanel.compareRefusal).
  function compareRefusal(opts) {
    const why = compareBlockedWhy(S.SUB, "run", opts);
    return why ? LaunchRules.compareRefusalWords(LaunchRules.compareChoice(stateFor()), why) : "";
  }
  // A Run or Perf of the kernel on screen that its compare refused, wherever it started: #lxCmpWarn says why, and its
  // Run alone repeats that verb alone, a Perf as a Perf. The pane forgets it once #lxCmpWarn has nothing to say.
  function noteCompareRefused(kernel, timed) {
    S.CMP_REFUSED = { kernel: kernel || "", timed: !!timed };
    T.paint();
  }
  // A visitor's preview greys no verb: each stays pressable, and its press asks the visitor to sign in (launch).
  const blocked = (verb, planOnly, opts) => Panes.preview() ? "" : blockedFor(verb === "time" ? "run" : verb,
                                       Object.assign(stateFor(), opts, { planOnly }));
  const gpuBlocked = (verb) => Panes.preview() ? "" : gpuBlockedFor(verb === "time" ? "run" : verb, stateFor());
  // A chain step's refusal (launchrules.js:chainBlockedFor): the verb's own, less what the chain's build fixes.
  const chainBlocked = (verb) => Panes.preview() ? "" : chainBlockedFor(verb, stateFor());
  // The in-flight op's [cancel] link, appended to every busy line while this
  // pane's op runs (the engines repaint that line). Once pressed every repaint
  // says "cancelling…" until the cancel is refused.
  // The busy line's own spinner already turns beside it, so a sent cancel shows its word and clock only.
  function cancelHtml(f) {
    const sub = f && f.sub;
    const kind = kindOf(sub);
    if (!sub || (kind !== "artifact" && kind !== "project") || !sub.name) return "";
    if (f.cancelled)
      return ' <span class="ed-cancel ed-cancelling lx-cancel">' + KElapsed.wait("cancelling…", f.cancelledAt, { spinner: false }) + '</span>';
    return ' <a href="#" class="ed-cancel lx-cancel" title="stop this ' +
      esc(f.verb === "ktime" ? VERBS.ktime.label : f.verb) + ' on the server; the kernel keeps its last state" data-tip="help" ' +
      'data-ks-act="cancel">cancel</a>';
  }
  // Before the dispatch, launch() just never sends the op. After it, one POST
  // /api/cancel {cancel_id} stops every leg of the press.
  // The fallback cancels with scope "blocking", where "idle" means the op is not read
  // yet: ask again every 500 ms while it is out (docs/CONCURRENCY.md).
  function cancelInflight(el) {
    const f = S.INFLIGHT;
    if (!S.BUSY || !f || f.cancelled) return false;
    f.cancelledAt = performance.now(); f.cancelled = true;
    if (el) KElapsed.show(el, "cancelling…", true, f.cancelledAt, { spinner: false });
    // a build-first fire or a chain step of this press still waiting to be sent is never sent (livearmed.js)
    if (typeof f.cancel_id === "string" && f.cancel_id && typeof document !== "undefined")
      document.dispatchEvent(new CustomEvent("kscope:press-cancel", { detail: { cid: f.cancel_id } }));
    const giveBack = () => {
      if (S.INFLIGHT !== f) return;        // settled meanwhile: nothing to cancel
      f.cancelled = false;
      if (el) {
        el.textContent = "cancel";
        el.title = "the cancel request failed; press to try again";
        if (el.dataset) delete el.dataset.tip;
      }
    };
    const post = () => {
      if (S.INFLIGHT !== f || !f.dispatched) return;
      Panes.httpPost("api/cancel", { name: f.sub.name, scope: "blocking" })
        .then((t) => {
          if (S.INFLIGHT !== f) return;
          const j = t && t.parsed ? t.json : null;
          if (!t || !t.ok || !j || j.ok === false) giveBack();
          else if (j.mode === "idle") setTimeout(post, 500);
        }, giveBack);
    };
    const byId = () => {
      if (S.INFLIGHT !== f || !f.dispatched) return;
      Panes.httpPost("api/cancel", { cancel_id: f.cancel_id })
        .then((t) => {
          if (S.INFLIGHT !== f) return;
          const j = t && t.parsed ? t.json : null;
          if (t && t.ok && j && j.ok === true && j.blocks_future !== false) return;
          post();
        }, post);
    };
    if (typeof f.cancel_id === "string" && f.cancel_id) byId();
    else post();
    return false;
  }
  // The GPU-wait chip's pick (outputpane.js paintGpuWait), what a person does by hand: choose `gt`
  // in the GPU selector, stop this press, press the verb again. A build `gt` cannot load is rebuilt
  // for it first (the wrong-arch line's own rebuild), unless SASS edits ride on it: that press then
  // gets the wrong-arch line, which says what a rebuild would drop. False: nothing was sent.
  async function runOn(gt) {
    const f = S.INFLIGHT;
    if (!S.BUSY || !f || f.cancelled || !gt || !(window.Boundary && Boundary.setGpu)) return false;
    const word = T.flyingVerb(), sub = f.sub, gen = S.SGEN, LE = window.LiveEdit;
    const say = (why) => { setNote(why); T.paint(); return false; };
    // the switch first: one the serve refuses leaves this press running where it was
    const r = await Boundary.setGpu(gt);
    if (!r || !r.ok) return say("not switched to " + gt + ": " + ((r && r.error) || "the serve said no"));
    // A task queued behind this press (row B) is set aside in ``held``, so the stop below presses nothing, and the
    // queue stays closed until the re-press (S.SWITCHING, queueOpen), so no other task takes its place. The re-press
    // takes it back once in flight (launchOnce's busyNow empties ``held``); a way with no re-press drops it, and says so.
    const held = { task: S.QUEUED };
    S.QUEUED = null;
    const lost = (why) => say(why + (held.task ? "; the queued task was dropped" : ""));
    S.SWITCHING = true;
    try {
      // this press is the switch's re-run: the auto-build chain's own one would run it twice
      if (LE && LE.cancelSassInput) LE.cancelSassInput();
      if (S.INFLIGHT === f && !f.cancelled) cancelInflight(null);
      if (!(await waitFor(() => !S.BUSY, 15000))) return lost("the " + word + " is still stopping: press it again");
      if (gen !== S.SGEN) return lost("the kernel changed: press " + word + " again");
    } finally {
      S.SWITCHING = false;
    }
    const arch = window.AppLive && AppLive.arch ? AppLive.arch() : null;
    if (arch && kindOf(sub) === "artifact" && sameSubject(viewerSubject(), sub) &&
        !Boundary.archAccepts(Boundary.archOfGpu(gt), arch) &&
        !stackNow() && LE && LE.recompile && LE.editable && LE.editable() && !(LE.isBusy && LE.isBusy())) {
      let bag = null;
      try { bag = paramsOf("build"); } catch (e) { bag = null; }
      // the rebuild's chain presses the task again, with no way to carry B: it is dropped, and the note says so
      // whether the build starts or not
      const dropped = !!held.task;
      held.task = null;
      if (dropped) setNote("queued task dropped: the run moved to " + gt + " with a rebuild");
      // the press's own compare (Run alone) goes with it, as it went with the press
      const built = await LE.recompile({ gpuType: gt, then: word, launch: bag, trigger: "run on " + gt,
        stepLaunch: stepOf(word, Object.assign({ powerCapture: f.powerCapture === true }, f.own)) });
      return built || say("no build for " + gt + " started (the Source pane says why): press " + word + " again" +
                          (dropped ? "; the queued task was dropped" : ""));
    }
    const out = await launch(word, Object.assign({ subject: sub, trigger: "run on " + gt, powerCapture: f.powerCapture,
                                                   requeue: held }, f.own));
    if (held.task) { setNote((S.NOTE ? S.NOTE + "; " : "") + "the queued task was dropped"); T.paint(); }
    return out;
  }
  // The verdict line of a press that ended before an engine took it; the reason whole in its tooltip.
  const noVerdictHtml = (word, why) => '<span class="badge warn">no ' +
    esc(word === "ktime" ? VERBS.ktime.label : word) + "</span> " +
    '<span class="se-reason" title="' + esc(why) + '">' + esc(why) + "</span>";
  const threwWhy = (e) => "it failed before a result: " + String((e && e.message) || e);
  // The step a build-first chain fires, as its busy line and notes name it.
  const chainLabel = (v) => v === "ktime" ? "Warp timeline" : v === "sass_trace" ? "SASS trace" : v;
  // Besides its kernel a press lands on the viewer's function and, for the verbs
  // that run the SASS stack, the top patch. Neither moves SGEN, so the press takes
  // them at the click and compares them after every wait.
  const STACK_VERBS = ["run", "profile", "ktime", "sass_trace"];
  function pressPlace(sub, verb) {
    const vs = sub && kindOf(sub) === "artifact" ? viewerSubject() : null;
    const kb = window.SassEdit && SassEdit.ktimeBlocks ? SassEdit.ktimeBlocks() : null;
    return { fn: (vs && vs.fn) || null,
             top: STACK_VERBS.includes(verb) && kb && sub && kb.name === sub.name &&
               Number.isInteger(kb.top) ? kb.top : null };
  }
  // Only a value known on both sides moves: the SASS pane has no patch state while
  // it loads, and a press made then pinned none.
  const placeMoved = (a, b) =>
    a.top != null && b.top != null && a.top !== b.top ? "patch"
      : a.fn && b.fn && a.fn !== b.fn ? "function" : "";
  // Another kernel is opening: the page loads a file that is not the one on screen, nor the name a build of
  // this kernel reloads under (a fork's rename, liveedit.js reloadTarget). Its name, else "". The Launch pane's
  // subject is still the kernel on screen until the new one lands (kscope:subject).
  const bareFile = (f) => String(f || "").replace(/\.json$/, "");
  function openingOther() {
    const file = bareFile(window.AppLive && AppLive.opening ? AppLive.opening() : "");
    const reload = bareFile(window.LiveEdit && LiveEdit.reloadTarget ? LiveEdit.reloadTarget() : "");
    return file && file !== reload ? file : "";
  }
  let openWait = null;             // the press that waits for another kernel to open, { label, file } (launchOnce)
  // One exit for every press: however it ends, the busy token comes back and its
  // spinner leaves the verdict line, with the reason when nothing was sent.
  async function launch(verb, opts) {
    // a visitor's preview builds and runs nothing: every press, button, key or palette row, opens the sign-in dialog,
    // except a build in a preview that compiles one file, which is the Source pane's Build (liveedit.js guestBuild)
    if (Panes.preview()) {
      if (verb === "build" && KPreview.builds()) return LiveEdit.guestBuild();
      KPreview.ask();
      return null;
    }
    const exit = { release: null, unspin: null };
    const end = (why) => {
      if (exit.release) exit.release(why);
      if (exit.unspin) exit.unspin(why);         // a spinner up before the press went busy
    };
    try { return await launchOnce(verb, opts, exit); }
    catch (e) { end(threwWhy(e)); throw e; }
    finally { end("it ended before anything was sent"); }
  }
  async function launchOnce(verb, opts, exit) {
    // The dispatch clock starts at the click (buildprofile.js): click -> painted -> follow-ups done.
    const tClick = performance.now();
    opts = Object.assign({ afterRun: KSettings.get("output.afterRun") }, opts);
    // A key or the palette can still press a verb the buttons refuse: one plain answer, no empty build.
    if (waitsForKernel(opts.subject || S.SUB)) { setNote(NOKERNEL_NOTE); T.paint(); return null; }
    if (lookNow()) { setNote("To run, press Work from here first, or Back to working", LOOK_REFUSAL); T.paint(); return null; }
    // A press while another kernel opens is for that kernel, the one the page is about to show: it waits for
    // the kernel to land, and for the SASS pane to read its run state (sassedit.js setKernel), and is then pressed
    // there. A press bound to the kernel on screen (a step chained to a build, a resumed run, a recapture's settings,
    // a Build of the source on screen) sends nothing instead, and so does a wait that ends on another kernel (the
    // opening failed or was replaced). None of them runs the kernel the page leaves. A Project row's press keeps its
    // own target (project.js onAction), so only a press on the viewer's kernel waits.
    // A second press while one waits (through its run-state read too) is refused, unless it is tied to the kernel on
    // screen, as a resumed run of the kernel that just landed is.
    const viewerKernel = kindOf(opts.subject || S.SUB) === "artifact";
    const bound = !!(opts.subject || opts.resume || opts.params || opts.afterBuild);
    const opening = viewerKernel ? openingOther() : "";
    if (opening || (viewerKernel && openWait && !bound)) {
      const label = verb === "ktime" ? VERBS.ktime.label : verb;
      const refuse = (why) => {
        setNote("no " + label + " — " + why);
        if (verb === "ktime") { S.KTERROR = why; S.KTOPEN = true; }   // shown on its own tab
        T.paint(); return null;
      };
      if (opening && verb === "build")
        return refuse(opening + " began to open, so the source on screen was not built; build again once it opens");
      if (opening && bound) return refuse(opening + " began to open before it was sent, so nothing was sent");
      if (openWait)
        return refuse("the " + openWait.label + " already waits for " + openWait.file +
                      " to open; press again when it opens");
      // Landed: no other kernel opens, and the SASS pane holds the run state of the kernel on screen, or reads none
      // (it is not live, or its read failed). A read of the kernel left that is still out does not count.
      const landed = () => {
        if (openingOther()) return false;
        const cs = window.SassEdit?.cubinState?.();
        return !cs || !cs.live || cs.loaded || !cs.fetching;
      };
      // A subject change (the kernel landing, or another switch) clears the note (launchpane.js setSubject), so the
      // wait says it again.
      const waitNote = () => { setNote("the " + label + " waits for " + opening + " to open"); T.paint(); };
      const waiting = () => { if (landed()) return true; if (!S.NOTE) waitNote(); return false; };
      openWait = { label, file: opening };
      waitNote();
      try { await waitFor(waiting, 120000); } finally { openWait = null; }
      if (openingOther()) return refuse(opening + " is still opening after 2 minutes, so nothing was sent");
      if (bareFile(AppLive.loadTarget()) !== opening) return refuse(opening + " did not open, so nothing was sent");
      if (!landed()) return refuse(opening + "'s run state was not read in 2 minutes, so nothing was sent");
      setNote("");
      // the clock still starts at the click (buildprofile.js)
      return launchOnce(verb, Object.assign({}, opts, { tClick: opts.tClick || tClick }), exit);
    }
    if (verb === "time")
      return launch("run", Object.assign({}, opts, { timed: true, tClick: opts.tClick || tClick }));
    const V = VERBS[verb];
    if (!V) throw new Error("unknown verb: " + verb);
    // This press's spinner on the verdict line; unspin(why) replaces it with "no
    // <verb>" and the reason, unless an engine or another op took the line since.
    const word = (verb === "run" && opts.timed) ? "time" : verb;
    let spinner = null;
    const unspin = (why) => {
      const t = spinner;
      spinner = null;
      if (t != null) window.OutputPane?.clearBusy?.(why ? noVerdictHtml(word, why) : "", t);
    };
    exit.unspin = unspin;
    const BP = (typeof BuildProfile !== "undefined" && BuildProfile &&
                typeof BuildProfile.dispatch === "function") ? BuildProfile : null;
    // A nested call rides the caller's clock; an armed fire after a build joins the build's.
    let CLK = opts.clock || null;
    const clockStart = () => {
      if (CLK || !BP) return;
      CLK = BP.dispatch({ verb, at: opts.tClick || tClick, join: !!opts.fromChain,
                          trigger: opts.trigger || (opts.fromChain ? "armed after build" : "button") });
    };
    // A refusal after the clock started ends the dispatch, or the next build joined
    // this earlier click. A nested call leaves that to the caller.
    const clockEnd = (why) => {
      if (CLK && !opts.clock && CLK.abandon) CLK.abandon(why);
    };
    // The subject, patch and function are the ones on screen at the press; each wait
    // compares them again. For a press on the viewer's kernel, another kernel that began to open meanwhile
    // moves the kernel too.
    let sub = opts.subject || S.SUB;
    const gen = S.SGEN;
    const place = pressPlace(sub, verb);
    const moved = () => placeMoved(place, pressPlace(sub, verb)) ||
      (kindOf(sub) === "artifact" && openingOther() ? "kernel" : "");
    const preview = verb === "ktime" && opts.planOnly === true;
    const armedBuild = verb === "build" && !opts.buildOnly && !opts.clockNested ? API.armedMode() : "";
    // A capture that builds first is checked at its fire, against the new build.
    if (verb === "ktime" && !opts.params && (preview || opts.fromChain || !buildFirstWhy())) {
      const refuse = (why) => {
        S.KTERROR = why; S.KTOPEN = true; revealLaunch(); window.OutputPane?.selectTab("ktime"); T.paint(); return null;
      };
      try { ktimeOptions(S.KTCAPTURE); }
      catch (e) { return refuse(e.message); }
      // The serve already refused this patch's plan as not runnable, and no build comes first: refuse at once, no
      // busy line.
      const twin = preview ? "" : twinRefusal();
      if (twin) return refuse("needs a runnable patch — " + twin);
      if (S.KTMARKSWAIT) {
        setNote("a Warp timeline " + S.KTMARKSWAIT + " is reading this kernel's marks — press again when it goes");
        T.paint(); return null;
      }
      if (!S.BUSY) {
        const what = preview ? "plan" : "capture";
        S.KTERROR = ""; S.KTWARN = "";
        // The marks come from the serve's list: a failed read is retried and an
        // outstanding one awaited (at most MARKS_WAIT_MS), since its answer can change
        // what rides even with the toggle plainly on.
        const q = marksQuery();
        let waited = false;
        if (q && !apiDead() && S.KTCAPTURE.capture_mode !== "lifetime" && (typeIsMarks() || S.KTMARKS !== "off")) {
          const failed = !!(S.MARKS && S.MARKS.key === JSON.stringify(q) && S.MARKS.state === "error");
          const read = refreshMarks(failed);
          const r = marksRead();
          if (r && r.pending) {
            S.marksStartedAt = CLK?.startedAt ?? performance.now(); S.KTMARKSWAIT = what; waited = true; T.paint();
            if (!preview && window.OutputPane && OutputPane.showBusy)
              spinner = OutputPane.showBusy(esc(sub ? subjectLabel(sub) : "the kernel") + " &middot; reading its marks&hellip;",
                                            { op: VERBS.ktime.label, clock: CLK });
            try { await Promise.race([read, new Promise(res => setTimeout(res, MARKS_WAIT_MS))]); }
            finally { S.KTMARKSWAIT = null; }
            if (gen !== S.SGEN || moved()) {
              const why = "the " + (gen !== S.SGEN ? "kernel" : moved()) +
                " changed while its marks were read — press again";
              unspin(why);
              return refuse("No " + what + ": " + why);
            }
          }
        }
        const d = marksDecision(what);
        const why = d.refuse || ktimeMarksWhy();
        if (why) { unspin(why); return refuse(why); }
        // The press goes without marks it could not read and the fold says so.
        if (d.warn) { S.KTWARN = d.warn; S.KTOPEN = true; }
        if (waited || d.warn) T.paint();
      }
    }
    if (window.Panes && Panes.setPaneVisible) Panes.setPaneVisible("output", true);
    if (S.BUSY) {
      unspin("still " + (S.BUSY_WORD || "busy") + " — press again when it finishes");
      setNote("still " + (S.BUSY_WORD || "busy") + " — press again when it finishes",
              "one operation at a time from this surface");
      T.paint(); return null;
    }
    if (!sub) { setNote("nothing to launch — no kernel is selected"); T.paint(); return null; }
    if (!hasVerb(sub, verb)) {
      setNote(subjectLabel(sub) + " has no " + (verb === "ktime" ? V.label : verb),
              "this subject offers " + verbsFor(sub).join(", "));
      T.paint(); return null;
    }
    if (kindOf(sub) === "artifact") {
      // A run executes the document on screen, so the viewer's function dispatches.
      const vs = viewerSubject();
      if (vs && vs.fn && sub.fn !== vs.fn && verb !== "build")
        sub = Object.assign({}, sub, { fn: vs.fn });
    } else if (!paneEngine(sub)) {
      setNote("nothing to press for " + subjectLabel(sub),
              "the " + kindOf(sub) + " pane is not wired to the Execution pane");
      T.paint(); return null;
    }
    // A refused compare is said in #lxCmpWarn, whose Run alone then repeats this press alone, a Perf as a Perf.
    const refuseCompare = () => {
      revealLaunch();
      noteCompareRefused(sub && sub.name, opts.timed);
      const w = typeof document !== "undefined" ? document.getElementById("lxCmpWarn") : null;
      const btn = w && w.querySelector && w.querySelector('[data-lx-act="run-alone"]');
      if (btn) btn.focus({ preventScroll: true });
    };
    if (compareBlockedWhy(sub, verb, opts)) {
      refuseCompare();
      return null;
    }
    clockStart();
    if (kindOf(sub) === "artifact" && (verb === "run" || verb === "profile") &&
        !opts.afterBuild && !opts.resume && window.SassEdit && SassEdit.cubinState) {
      const cs = SassEdit.cubinState();
      // A static viewer artifact cannot run as is: the run targets the `_live` twin a build writes.
      if (!cs.live || (cs.loaded && !cs.cubin)) {
        const LE = window.LiveEdit;
        const can = !!(LE && LE.recompile && LE.editable && LE.editable() &&
                       !(LE.isBusy && LE.isBusy()));
        if (!can) {
          setNote("no " + (verb === "ktime" ? V.label : verb) + " — " + (cs.name || sub.name) +
                  " has no compiled cubin; press [build] (Ctrl/⌘⏎ in the " +
                  "Source pane) first",
                  LE && LE.isBusy && LE.isBusy()
                    ? "a build is running — press " + verb + " when it finishes"
                    : "the Source pane cannot build on this page");
          clockEnd("no compiled cubin and no build possible");
          T.paint(); return null;
        }
        // Accepted: recorded before its build, since an armed "rerun last" fires at compile-done.
        if (!opts.fromChain) recordPress(verb === "run" && opts.timed ? "time" : verb, sub,
                                         ownCompare(pressBag(verb === "run" && opts.timed ? "time" : verb, opts.powerCapture), opts));
        setNote("no compiled cubin for " + (cs.name || sub.name) +
                " — building it first, then " + verb,
                "one build persists the cubin next to the artifact; this is " +
                "what [build] / Ctrl/⌘⏎ does");
        T.paint();
        const want = sub.name;
        const sourceGen = LE.generation ? LE.generation() : null;
        let built, ok = false, release = null;
        const moved = () => {
          const v = viewerSubject();
          return (sourceGen !== null && sourceGen !== LE.generation()) ||
            (built && built.isCurrent && !built.isCurrent()) ||
            (v && sub.fn && v.fn !== sub.fn);
        };
        try {
          try {
            built = await launch("build", { subject: sub, clock: CLK, clockNested: true, buildOnly: true,
              retryRun: verb === "run" ? { mode: opts.timed ? "time" : "run", fn: sub.fn,
                params: ownCompare(pressBag(opts.timed ? "time" : "run", opts.powerCapture), opts) } : null });
            release = API.holdBusy("preparing " + verb);
            if (built && built.ready && !(await built.ready))
              built = Object.assign({}, built, { ok: false,
                error: LE.inlineSassError?.()?.error || "The inline SASS build failed." });
          } catch (e) { built = Object.assign({}, built, { ok: false, error: e.message || String(e) }); }
          if (moved()) { clockEnd("the viewer moved during the build"); return null; }
          if (built && built.stale) {
            setNote("no " + (verb === "ktime" ? V.label : verb) + " — the build was not adopted; see the Source pane");
            clockEnd("the build was not adopted");
            T.paint(); return null;
          }
          if (!built || built.ok !== true) {
            const reason = (built && (built.error || built.stage)) || "the build did not complete";
            setNote("no " + (verb === "ktime" ? V.label : verb) + " — " + reason);
            const inlineFailure = LE.inlineSassError?.();
            if (inlineFailure && window.OutputPane?.showInlineSass)
              OutputPane.showInlineSass(inlineFailure, {inline_mode: opts.timed ? "time" : verb,
                capture: OutputPane.beginCapture("inlineSass")});
            else if (window.OutputPane && OutputPane.showError)
              OutputPane.showError("<b>Build failed:</b> " + esc(reason));
            clockEnd("build failed: " + reason);
            T.paint(); return null;
          }
          // Wait for this build's adoption only; the 20 s window restarts while the patch
          // read, the source pane or the proof is still out.
          ok = await waitFor(() => {
            if (moved()) return true;
            const c = SassEdit.cubinState();
            return c.live && c.loaded && c.cubin && (!want || c.name === want);
          }, 20000, () => SassEdit.cubinState().fetching === true ||
                          (LE.isBusy && LE.isBusy()) ||
                          !!(window.AppLive && AppLive.isPreVerify && AppLive.isPreVerify()),
          600000);
        } finally { if (release) release(true); }
        if (moved()) { clockEnd("the viewer moved during the build"); return null; }
        const vs = viewerSubject();
        if (!ok || (vs && want && vs.name !== want)) {
          setNote("no " + (verb === "ktime" ? V.label : verb) + " — " + (!ok
                    ? "the build did not record a compiled cubin for " + want +
                      "; the Source pane's status line says why"
                    : "the viewer moved to " + vs.name + " while " + want +
                      " built"),
                  "press " + verb + " again on the kernel you want");
          clockEnd(!ok ? "the build recorded no cubin" : "the viewer moved");
          T.paint(); return null;
        }
        const out2 = await launch(verb, Object.assign({}, opts, { afterBuild: true,
                                                                  subject: null, clock: CLK }));
        if (out2 && out2.line && S.RESULT) {
          S.RESULT = '<span class="badge" title="The artifact had no compiled ' +
                   'cubin, so the source on screen was built, then run' +
                   '">built first</span> ' + S.RESULT;
          T.paint();
        }
        return out2;
      }
    }
    // [time] runs the run engine timed, and Ctrl/⌘-Enter presses time again.
    S.LASTVERB = (verb === "run" && opts.timed) ? "time" : verb;
    S.TIMED = !!opts.timed;
    // Busy at once, so the verdict line answers the click. A ktime preview takes the
    // token at the dispatch instead, so its options stay editable.
    const bmine = ++S.BGEN;
    // The engine copies the cancel id onto every op of its dispatch. A press taken up again after a reload
    // (opts.resume, sassedit.js resumePresses) keeps the id it was sent with, so its Stop reaches it.
    const cancelId = opts.resume ? opts.resume.cancel_id : newCancelId();
    // Every exit calls release, launch's net included, so no refusal leaves a spinner.
    let released = false, holds = 1;
    let finishDone;
    const finished = new Promise(resolve => { finishDone = resolve; });
    // What the press's end saw, for the cure below: a [cancel] of this press (either link, and whether or not the serve
    // took it) or a task queued behind it, so the press is never sent again.
    const endSeen = { cancelled: false, queued: false };
    const hearCancel = (ev) => { if (String(ev?.detail?.cid) === String(cancelId)) endSeen.cancelled = true; };
    if (typeof document !== "undefined") document.addEventListener("kscope:press-cancel", hearCancel);
    const finish = (why) => {
      if (--holds) return;
      // A skipped step has no result painter to make the shared dispatch ready.
      if (CLK && !opts.clockNested) BP?.readyId?.(CLK.id);
      const done = () => {
        const ended = bmine === S.BGEN;
        if (typeof document !== "undefined") document.removeEventListener("kscope:press-cancel", hearCancel);
        if (ended) {
          endSeen.cancelled = endSeen.cancelled || !!(S.INFLIGHT && S.INFLIGHT.cancelled);
          endSeen.queued = !!S.QUEUED;
          S.BUSY = false; S.BUSY_WORD = ""; S.INFLIGHT = null;
        }
        unspin(why);
        if (window.KBusy) KBusy.update("exec", {});
        T.paint();
        window.KBusy?.flush?.();
        finishDone();
        // The press that ended was the row's: its queued follow-up goes now, from the reply that ended it, never a timer.
        if (ended) pressQueued();
      };
      if (!why && !opts.clockNested && window.OutputPane?.afterResultsSettled) OutputPane.afterResultsSettled(done, CLK?.id);
      else done();
    };
    const release = (why) => {
      if (released) return;
      released = true;
      finish(why);
    };
    const borrow = () => {
      holds++;
      let done = false;
      return () => { if (!done) { done = true; finish(); } };
    };
    exit.release = release;
    // A GPU verb pressed on a build that is not whole (buildFirstWhy: the editor holds unbuilt text, or the build's
    // inline SASS is not applied) builds first, with this verb as the build's one-shot arm (liveedit.js armedNow /
    // fireArmed), so what runs is what is on screen. `fromChain` marks the fire. `opts.rebuilt` is a press sent again
    // because the serve refused it for a cause a build cures (below): it builds first whatever the page sees. A press
    // with its own parameters (a SASS trace again with room for every record) builds first only for an edited source,
    // as before, because a build's fire takes the pane's parameters. So does a CUDA trace, which compiles the saved
    // source itself and never runs the build's patched cubin (trace_scan.py), so an unapplied patch costs it nothing.
    // An NCU card's profile press builds first as a toolbar profile does, because stepOf hands its parameters on.
    const buildsFirst = () => !preview && !opts.fromChain && !opts.resume && !!(armedBuild || verb !== "build" &&
      ["run", "trace", "profile", "ktime", "sass_trace"].indexOf(verb) >= 0 &&
      (opts.rebuilt || (opts.params ? (verb === "profile" ? buildFirstWhy() : verb !== "sass_trace" && sourceAhead())
        : verb === "trace" ? sourceAhead() : buildFirstWhy())));
    // the compare a press chose for itself (Run alone) decides the timed bag's too, and goes with a GPU reroute (runOn)
    const own = opts.cmp !== undefined || opts.compareOverride !== undefined
      ? { cmp: opts.cmp, compareOverride: opts.compareOverride } : null;
    const busyNow = () => {
      S.BUSY = true; S.BUSY_WORD = preview ? V.planBusy : V.busy;
      S.INFLIGHT = preview ? null : { sub, verb, cancel_id: cancelId, borrow, powerCapture: opts.powerCapture === true,
        own,
        timed: S.TIMED,      // its own word on time, as S.TIMED is cleared before its results settle (row B)
        // a press that builds first, or is a build's fire, keeps the bar grey to its end: no queue (queueOpen)
        chain: !!opts.fromChain || buildsFirst() };
      // a task queued behind the press this one re-runs on another GPU (runOn) queues behind this one now
      // (not into a press that builds first, whose bar stays grey: runOn then says the task was dropped)
      if (opts.requeue && opts.requeue.task && S.INFLIGHT && !S.INFLIGHT.chain && !S.QUEUED) {
        S.QUEUED = opts.requeue.task;
        opts.requeue.task = null;          // taken: runOn says nothing of it
      }
      // a Run or Perf that goes out ends what #lxCmpWarn said of a refused one
      if (verb === "run") S.CMP_REFUSED = null;
      setNote(""); setPlanNote(""); T.paint();
    };
    if (!preview) {
      busyNow();
      if ((verb !== "build" || armedBuild) && window.OutputPane && OutputPane.showBusy) {
        const step = armedBuild || word;
        spinner = OutputPane.showBusy(buildsFirst()
          ? "building first, then " + esc(chainLabel(step)) + "&hellip;"
          : esc(subjectLabel(sub)) + " &middot; " + esc(V.busy) + "&hellip;", {clock: CLK, cancelId});
      }
    }
    // Save and evaluate an unsaved edit first, so what runs is what is on screen. An
    // in-flight plan read is awaited only when the pane knows nothing yet (the
    // subject just changed): a never-saved default still has to be written.
    if (planBody(sub) && verb !== "build" && !opts.resume) {
      const prep = (async () => {
        if (S.LOADING && !S.PLAN) {
          try { await S.LOADING; } catch (e) { /* read */ }
          if (CLK) CLK.mark("plan read");
        }
        // A frozen plan (a kernel's reference twin) is never written: the serve runs the twin on its kernel's plans.
        // Saving a generated default there was refused, so a CUDA trace pressed on the twin sent nothing.
        const frozen = sub && sub.kind === "artifact" && planFrozen ? planFrozen(sub.name) : "";
        if (!frozen && (S.DIRTY || S.SAVING || (S.PLAN && S.PLAN.generated))) {
          if (S.PLAN && S.PLAN.generated) S.DIRTY = true;
          try { await flushSave(); } catch (e) { /* save */ }
          if (CLK) CLK.mark("plan save");
        }
      })();
      S.PENDING = prep;
      try { await prep; } finally { if (S.PENDING === prep) S.PENDING = null; }
      if (gen !== S.SGEN || moved()) {
        const what = gen !== S.SGEN ? "kernel" : moved();
        const why = "the " + what + " changed while its plan was saved — nothing was sent";
        release(why);
        if (preview) { S.KTERROR = why; S.KTOPEN = true; }   // a preview has no spinner to say it
        clockEnd("the " + (gen !== S.SGEN ? "subject" : what) + " changed"); T.paint(); return null;
      }
      // A plan that would not save sends nothing, says why, and stays pressable.
      if (S.SAVE_FAIL && S.DIRTY) {
        const why = "the plan could not be saved (" + S.SAVE_FAIL + ") — press again to retry";
        release(why);
        setNote("no " + (preview ? "capture plan" : verb === "ktime" ? V.label : verb) + " — " + why);
        if (verb === "ktime") { S.KTERROR = why; S.KTOPEN = true; }
        clockEnd("refused: " + why); T.paint(); return null;
      }
      const b = blocked(verb, preview);
      if (b) {
        release("needs " + b);
        setNote("no " + (verb === "ktime" ? V.label : verb) + " — needs " + b);
        clockEnd("refused: needs " + b);
        T.paint(); return null;
      }
    }
    // [cancel] pressed before anything reached the server: send and build nothing.
    const cancelledEarly = () => !!(S.INFLIGHT && S.INFLIGHT.cancelled && bmine === S.BGEN);
    const stopCancelled = () => {
      release(); clockEnd("cancelled before the dispatch");
      if (window.OutputPane && OutputPane.showError)
        OutputPane.showError('<span class="badge warn">cancelled</span> ' +
          '<span class="se-reason">the ' + esc(V.label) + ' was stopped ' +
          'before it was sent</span>');
      T.paint(); return null;
    };
    if (cancelledEarly()) return stopCancelled();
    const LE = window.LiveEdit;
    const building = () => !!(LE && LE.isBusy && LE.isBusy());
    // The press is a chain only if it builds first now: the source can catch up during the plan save (an idle build
    // lands, an edit is undone), and the plain press then queues as any does; or it can fall behind (below).
    const first = buildsFirst() && !!(LE && LE.recompile);
    if (S.INFLIGHT) S.INFLIGHT.chain = !!opts.fromChain || first;
    if (first) {
      const then = armedBuild || ((verb === "run" && opts.timed) ? "time" : verb);
      const label = chainLabel(then);
      // A build already in flight (the idle auto-build, or another press's) cannot take a one-shot, and a second build
      // beside it would only repeat it: say so, as before.
      if (building()) {
        const why = (!armedBuild && sourceAhead() ? "the source changed and a build is already running"
          : "a build is already running") + "; press again when it lands";
        release(why);
        setNote("no " + label + " yet — " + why);
        clockEnd("a build is already running");
        window.OutputPane?.clearBusy?.(noVerdictHtml(word, why), null, {refused: true});
        T.paint(); return null;
      }
      // Build follows the persistent arm without replacing the last GPU press. A replay keeps its whole bag.
      // on a shared GPU rerun last is a plain run or time, never the recorded bag (a Power capture's)
      const shared = !!(window.Boundary && Boundary.sharedGpu && Boundary.sharedGpu());
      const last = armedBuild && KSettings.get("edit.then") === "last" && !shared ? API.lastGpu() : null;
      const replay = last && sameSubject(last.subject, sub) ? last : null;
      if (!armedBuild) recordPress(then, sub, ownCompare(pressBag(then, opts.powerCapture), opts));
      // A few words on the line, the reason on hover.
      const reason = armedBuild ? "" : opts.rebuilt || buildFirstWhy();
      setNote("building first, then " + label, (reason ? reason[0].toUpperCase() + reason.slice(1) + ". " : "") +
              "The build uses the source on screen, as Build does.");
      S.RESULT = ""; S.RESULT_CLOCK = null;
      S.BUSY_WORD = "building";
      // The build and its capture borrow this press until their loop ends.
      S.INFLIGHT.dispatched = true;
      // The queue stays closed to the chain's end (queueOpen). An edit during the plan save can make a press build
      // first after the queue opened: a task queued then is dropped with a note, not left unseen behind a grey bar.
      if (S.QUEUED) { S.QUEUED = null; setNote("queued task dropped: your " + label + " builds first"); }
      T.paint();
      let bparams = null;
      try { bparams = paramsOf("build"); } catch (e) { bparams = null; }
      // The chain is this press: the build and its fire carry the cancel id, so [cancel] stops both.
      if (bparams) bparams.cancel_id = cancelId;
      const chainSpin = window.OutputPane && OutputPane.showBusy
        ? OutputPane.showBusy("building first, then " + esc(label) + "&hellip; " +
            '<a href="#" class="ed-cancel lx-cancel" data-cid="' + esc(cancelId) +
            '" title="stop the build and the ' + esc(label) + ' after it" ' +
            'data-ks-act="cancel-chain">cancel</a>',
            { op: "build \u2192 " + ((VERBS[then] && VERBS[then].label) || then), clock: CLK, cancelId }) : null;
      // A build that does not fire (failed, stale, unreachable) ends the clock and
      // takes its own spinner off the verdict line, never a newer press's.
      const noChain = (why) => {
        release(); T.paint();
        clockEnd("no " + label + ": " + why);
        if (chainSpin != null && window.OutputPane?.busyToken?.() === chainSpin && OutputPane.showError)
          OutputPane.showError('<span class="badge bad">no ' + esc(label) + "</span> " +
            '<span class="se-reason">' + esc(why) + "</span>");
      };
      Promise.resolve(LiveEdit.recompile({ progressStartedAt: CLK?.startedAt, then, autoStep: !!armedBuild, launch: bparams, subject: sub, busyToken: chainSpin,
        afterRun: opts.afterRun === "target" && opts.timed ? "timing" : opts.afterRun,
        onSettled: () => { setNote(sourceAhead() ? "source edited since the last build" : ""); release(); T.paint(); },
        stepLaunch: replay?.params || stepOf(then, opts) }))
        .then((r) => {
          // The fire's end replaces this spinner. A build that fires nothing ends the
          // chain here, including one built but not adopted ({ok: true, stale: true}).
          if (r && r.ok === true && r.fires === true) return;
          if (r?.diagnostics?.length && !r.stale) {
            release(); T.paint(); clockEnd("inline SASS error");
            return;
          }
          noChain((r && r.stale) ? "the build was not adopted; see the Source pane"
                  : r && r.ok === true ? "the build did not fire the " + label + "; press " + label + " again"
                  : "the build did not complete — " + ((r && (r.error || r.stage)) || "see the Source pane"));
        }, (e) => noChain(String((e && e.message) || e)));
      exit.release = null;          // the build loop now owns this press
      return null;
    }
    const capture = S.KTCAPTURE;
    // A mark changed later makes the preview an earlier plan.
    const marksSig = preview ? marksSignature() : "";
    // A kernel's run whose compare would follow the reference pin ("vs reference", LaunchRules.compareOf) waits for
    // a pin the page has not read yet; a project row's run carries no compare. The read waits for a running inline
    // SASS patch, so this waits up to a minute, or for as long as a reference still being built takes (whenKnown),
    // and a cancel or a kernel switch ends the wait with nothing sent.
    if (comparePinUnread(sub, verb, opts) && window.RefCompare && RefCompare.whenKnown) {
      await RefCompare.whenKnown(60000, () => gen !== S.SGEN || !!moved() || cancelledEarly());
      if (gen !== S.SGEN || moved()) {
        const what = gen !== S.SGEN ? "kernel" : moved();
        release("the " + what + " changed before the run was sent — nothing was sent");
        clockEnd("the " + (gen !== S.SGEN ? "subject" : what) + " changed"); T.paint(); return null;
      }
      if (cancelledEarly()) return stopCancelled();
      // never a Run that drops the reference check because the pin was not read in time
      if (!refKnown()) {
        const why = "the reference pin was not read in time, so nothing was sent";
        release(why); setNote("no run — " + why); clockEnd("refused: " + why); T.paint(); return null;
      }
    }
    // Asked again of every press: the plan save above may have brought a bench.pre or cleared state B, and the pin read
    // may have answered, so a compare the press could use at the click can be refused now. It is never dropped.
    const afterWhy = compareBlockedWhy(sub, verb, opts);
    if (afterWhy) {
      release(afterWhy); clockEnd("compare blocked: " + afterWhy);
      refuseCompare(); return null;
    }
    let params;
    try {
      params = opts.params ? Object.assign({}, opts.params) : paramsOf(verb, own);
      // Decided again: a marks read may have answered during the plan save, and the fold must say what rode.
      if (verb === "ktime" && !opts.params) {
        const d = marksDecision(preview ? "plan" : "capture");
        const why = d.refuse || ktimeMarksWhy();
        if (why) throw new Error(why);
        S.KTWARN = d.warn || "";
        if (S.KTWARN) S.KTOPEN = true;
      }
    }
    catch (e) {
      release(String(e.message || e)); clockEnd("refused: " + (e.message || e));
      // ktime's options block shows its refusals; other verbs show them by their button.
      revealLaunch();
      if (verb === "ktime") { S.KTERROR = e.message; S.KTOPEN = true; window.OutputPane?.selectTab("ktime"); }
      else setNote("no " + V.label + " — " + (e.message || e));
      T.paint(); return null;
    }
    if (preview) params.plan_only = true;
    if (opts.timed)
      timedInto(params, paramsFor("run", Object.assign(stateFor(), own, { timed: true, powerCapture: opts.powerCapture === true })),
                !!opts.params);
    if (kindOf(sub) === "project" && sub.pid && sub.tid)
      params.plan = { project: sub.pid, target: sub.tid };
    // The press's id goes on the engine's ops only: paramsOf never carries one, so an
    // automatic build or armed fire is never cancelled by a press's id.
    params.cancel_id = cancelId;
    if (preview) busyNow();
    const planText = S.TEXT;
    let out = null, threw = null;
    const restoreAfter = window.OutputPane?.beginRunNavigation(opts.afterRun === "target" && opts.timed ? "timing" : opts.afterRun);
    if (S.INFLIGHT && bmine === S.BGEN) S.INFLIGHT.dispatched = true;
    if (!preview && verb !== "build" && !opts.fromChain && !opts.resume)
      recordPress(word, sub, params);
    // An engine puts up its busy line before its first await, so a changed token right after the call is its.
    let engineSpin = null;
    const start = (call) => {
      const before = window.OutputPane?.busyToken?.() ?? null;
      const p = call();
      const after = window.OutputPane?.busyToken?.() ?? null;
      if (after != null && after !== before) engineSpin = after;
      return p;
    };
    try {
      const pane = paneEngine(sub);
      if (pane)
        out = await start(() => pane(verb, { launch: params, subject: sub, progressStartedAt: CLK?.startedAt }));
      else if (verb === "build" && window.LiveEdit && LiveEdit.recompile) {
        // An explicit build-only request suppresses the step; Recompile honours After build.
        const then = opts.buildOnly ? "" : API.armedMode();
        out = await start(() => LiveEdit.recompile({ launch: params, subject: sub, progressStartedAt: CLK?.startedAt, buildOnly: opts.buildOnly === true,
          then, retryRun: opts.retryRun, onSettled: release }));
        if (out?.fires) exit.release = null;
      }
      else if (verb === "trace" && window.LiveEdit && LiveEdit.runTrace)
        out = await start(() => LiveEdit.runTrace({ launch: params, subject: sub, progressStartedAt: CLK?.startedAt }));
      // Every Run choice, "vs reference" too, goes through the run engine, so its .h5 is written and shown; the
      // Compare pane's "Compare vs ref" keeps /api/ref_compare and its four lenses
      else if (verb === "run" && window.SassEdit && SassEdit.runCompare)
        out = await start(() => SassEdit.runCompare({ launch: params, subject: sub, progressStartedAt: CLK?.startedAt,
                                                      resume: opts.resume }));
      else if (verb === "profile" && window.SassEdit && SassEdit.runProfile)
        out = await start(() => SassEdit.runProfile({ launch: params, subject: sub, progressStartedAt: CLK?.startedAt,
                                                      resume: opts.resume }));
      else if (verb === "ktime" && window.SassEdit && SassEdit.runKtime)
        out = await start(() => SassEdit.runKtime({ launch: params, subject: sub, progressStartedAt: CLK?.startedAt, top: place.top,
                                                    resume: opts.resume }));
      else if (verb === "sass_trace" && window.SassEdit && SassEdit.runSassTrace)
        out = await start(() => SassEdit.runSassTrace({ launch: params, subject: sub, progressStartedAt: CLK?.startedAt }));
    } catch (e) {
      threw = e;
    } finally {
      if (restoreAfter) restoreAfter();
    }
    // An engine that painted its verdict took the line. One that threw, dropped its
    // result or never started painted nothing, so the remaining spinner says why.
    const lineWhy = threw ? threwWhy(threw)
      : (out && out.stale) || gen !== S.SGEN ? "the kernel changed while it ran; its result is not shown"
      : !out ? "it did not start (busy or not ready) — press again" : "";
    // A cause the page could not see before the press came back as the serve's refusal, which a build cures
    // (LaunchRules.buildCures): the press builds once and goes again (opts.rebuilt), never twice, never for a build's
    // own fire, never behind a queued task, and never over SASS edits of the person's, which a rebuild would drop.
    const cure = !threw && !preview && !opts.rebuilt && !opts.fromChain && !opts.resume && !opts.params &&
      verb !== "build" &&
      gen === S.SGEN && out && !out.stale && !S.QUEUED && kindOf(sub) === "artifact" &&
      sameSubject(sub, viewerSubject()) && !(window.SassEdit && SassEdit.sassEdits && SassEdit.sassEdits()) &&
      !!(window.LiveEdit && LiveEdit.editable && LiveEdit.editable()) ? buildCures(out.payload) : "";
    if (engineSpin != null && lineWhy) window.OutputPane?.clearBusy?.(noVerdictHtml(word, lineWhy), engineSpin);
    if (!(verb === "build" && out?.fires)) release(lineWhy);
    if (threw) throw threw;
    S.TIMED = false;
    if (gen === S.SGEN && capture === S.KTCAPTURE && preview && !(out && out.stale)) {
      const r = out && out.payload;
      const changed = S.DIRTY || S.TEXT !== planText;
      // the reply says beside its plan that the plan is of another capture than the one asked
      S.KTPREVIEW = !changed && r && r.ok && ktimePlanLine(r.plan)
        ? Object.assign({}, r.plan, { capture_fallback: r.capture_fallback || null }) : null;
      // The reply's patch_id: the stack top, as a capture times it.
      S.KTPREVIEWPID = S.KTPREVIEW && Number.isInteger(r.patch_id) ? r.patch_id : null;
      S.KTCONTEXT = S.KTPREVIEW ? { text: planText, stack: JSON.stringify(stackNow()),
        artifact: window.AppLive && AppLive.artifact ? (AppLive.artifact() || {}).data : null,
        marks: marksSig } : null;
      S.KTERROR = changed ? "launch plan changed — preview again"
        : S.KTPREVIEW ? "" : (r && r.error) || "Warp timeline preview unavailable";
      // A refusal's short sentence leads the line while its own error is the one shown (launchktime.js).
      S.KTERRORSHORT = r && r.short && S.KTERROR === r.error ? { error: r.error, short: r.short } : null;
      // A patch the serve will not run turns the capture press off until another patch, build or kernel.
      const pid = r && Number.isInteger(r.patch_id) ? r.patch_id : place.top;
      S.KTTWIN = r && r.ok === false && r.code === "marker_twin_not_runnable" && Number.isInteger(pid)
        ? { key: subjectKey(sub), pid, why: refusalWords(r.error),
            data: window.AppLive && AppLive.artifact ? (AppLive.artifact() || {}).data : null }
        : null;
    }
    // The kernel keeps what the serve picked for it, so a capture after an edit names it and the serve counts
    // nothing again: the mbarrier waits in Detailed's ring, or Direct for every point. A choice made while this one
    // ran stands. Each capture's own cost is kept for its Stamps choice, which the form shows beside it.
    const mine = verb === "ktime" && gen === S.SGEN && out && !out.stale && !preview ? out.payload : null;
    // a press that brought its own bag (a replay, a resumed capture) sent no request of this form's
    const picked = verb === "ktime" && gen === S.SGEN && out && !out.stale && !opts.params && !opts.resume
      ? ktimePicked(out.payload) : null;
    const said = picked && { mode_note: picked.words.replace(/\.$/, ""), mode_why: picked.detail };
    if (picked && picked.picked === "mbarrier" && !S.KTCAPTURE.stamps && !S.KTCAPTURE.capture_mode) {
      S.KTCAPTURE = Object.assign({}, S.KTCAPTURE, { stamps: "mbarrier", capture_mode: "detailed" }, said);
      S.KTLOOPS = "ring"; S.KTLOOPSSET = true; S.KTLOOPSGONE = false;
      saveCapture(true);
    } else if (picked && picked.picked === "direct" && !S.KTCAPTURE.capture_mode) {
      S.KTCAPTURE = Object.assign({}, S.KTCAPTURE, { capture_mode: "direct" }, said);
      saveCapture(true);
    }
    const ratio = mine && mine.ok !== false && mine.ktime && mine.ktime.overhead
      ? Number(mine.ktime.overhead.measured_ratio) : NaN;
    if (Number.isFinite(ratio) && ratio > 0) {
      // the choice the sent request was exactly, or the mbarrier waits the serve picked for it; a request shaped
      // further is no choice's cost, nor is one the press brought (a resumed capture's bag is empty)
      const ran = picked && picked.picked === "mbarrier" ? "mbarrier" : opts.params ? null : ktimeStampsOf(params);
      if (ran) {
        S.KTCAPTURE = Object.assign({}, S.KTCAPTURE, { costs: Object.assign({}, S.KTCAPTURE.costs, { [ran]: ratio }) });
        saveCapture(true);
      }
    }
    if (out && out.line && gen === S.SGEN && sameSubject(S.SUB, sub)) {
      S.RESULT = `<b>${esc(subjectLabel(sub))}</b> ${out.line}`;
      S.RESULT_CLOCK = CLK ? CLK.id : null;
    }
    T.paint();
    // The clock now waits for the follow-up legs to go quiet; a nested hop leaves that to the leg that paints.
    if (CLK && !opts.clockNested) CLK.painted();
    if (!(verb === "build" && out?.fires)) await finished;
    // The refusal stays on the line only for the moment the build-first chain takes it. A task pressed meanwhile wins,
    // queued behind this press or pressed after it, and a [cancel] of this press stops the retry too.
    if (cure && !endSeen.cancelled && !endSeen.queued && !S.BUSY && gen === S.SGEN)
      return launch(verb, Object.assign({}, opts, { rebuilt: cure, tClick: undefined }));
    // A run does not change the plan file and the reply is computed from it alone, unless `plan_changed`.
    if (!preview && gen === S.SGEN && verb !== "build" && planBody(sub) &&
        planChanged(out)) loadPlan();
    return out;
  }
  // The build first of a surface that sends a GPU request of its own about the kernel on screen (the Compare pane's
  // "Compare vs ref", the Sweep tab's Run sweep, a bench pair's "Time against"), as a GPU press builds first: when the
  // build is not whole (buildFirstWhy), build as Build does and wait for the build and its inline SASS patch to land,
  // so the request measures what is on screen. -> "" once the build is whole, else what it still needs, in words that
  // follow "needs". The surface reads its request's state (a patch id, a reference version) after this resolves.
  // `after`, when given, is the surface's own wait for what a build moves (the reference pin, the kernels' plans). It
  // runs only after a build, answers "" or such words, and the kernel and the build are checked again once it ends,
  // since the person may switch the kernel or edit the source while it waits.
  async function ensureBuilt(after) {
    // An inline SASS patch still landing is not whole either, though buildFirstWhy says nothing while it runs: a
    // request sent now would run the marker twin.
    if (window.AppLive && AppLive.isInlineSassPatching && AppLive.isInlineSassPatching())
      return "the inline SASS patch in flight to land";
    const why = buildFirstWhy();
    if (!why) return "";
    const LE = window.LiveEdit;
    if (!(LE && LE.recompile)) return "a build first (" + why + ")";
    if (S.BUSY || (LE.isBusy && LE.isBusy())) return "the running build or run to finish";
    // The kernel, the same across a build that forks it to `<name>_live` (liveedit.js noteFork), which gives the pane
    // a new subject (S.SGEN moves) for the same kernel.
    const kernelOf = (s) => (s ? String(s.name || "").replace(/_live$/, "") + "|" + (s.fn || "") : "");
    const sub = S.SUB, want = kernelOf(sub);
    const moved = () => kernelOf(S.SUB) !== want;
    const MOVED = "the kernel it was pressed on, which another one replaced";
    let built = null, patched = true;
    try {
      built = await launch("build", { subject: sub, buildOnly: true });
      if (built && built.ready) patched = !!(await built.ready);
    } catch (e) {
      return "a build that completes (" + String((e && e.message) || e) + ")";
    }
    if (moved()) return MOVED;
    // a build the page did not adopt ({ok: true, stale: true}: the source moved while it built) is not what is on screen
    if (!built || built.ok !== true || built.stale)
      return built && built.stale ? "a build that is adopted (see the Source pane)"
        : "a build that completes (" + ((built && (built.error || built.stage)) || "see the Source pane") + ")";
    // a patch the source overtook (liveinline.js superseded) leaves no error at all, and a build cures it too
    if (!patched)
      return !(LE.inlineSassError && LE.inlineSassError()) || inlineCuredByABuild()
        ? "its inline SASS patch to land (it was cancelled or overtaken; build again)"
        : "the inline SASS error to be fixed";
    const whole = await waitFor(() => moved() || !buildFirstWhy(), 20000,
      () => !!(LE.isBusy && LE.isBusy()) || !!(window.SassEdit && SassEdit.cubinState && SassEdit.cubinState().fetching),
      600000);
    if (moved()) return MOVED;
    if (!whole) return "the build to land (" + (buildFirstWhy() || "it did not") + ")";
    if (!after) return "";
    const said = await after();
    if (moved()) return MOVED;
    if (said) return said;
    const ahead = buildFirstWhy();
    return ahead ? "a build first again (" + ahead + ")" : "";
  }
  // One queued follow-up (row B, GIGA-QUEUE-LOG-GB). While this pane's own GPU press A is in flight, a press on another
  // GPU verb's button queues it as B, at most one, in this page's memory only: nothing is sent while it waits. When A
  // ends, however it ends, done() above presses B through launch() with the options its click gave, so B reaches the
  // serve as a new press made at that moment, behind everyone already waiting. A second press on B cancels it, and a
  // kernel switch drops it (launchpane.js setSubject). The press comes from A's end, which a hidden tab still runs,
  // where a timer would be held back. A build, a press that builds first and the run it fires ("building first, then
  // run…", S.INFLIGHT.chain), a hold (LiveEdit, inline SASS), a visitor's preview and a cpu-only server keep today's
  // look: their buttons stay grey while the row is busy.
  // S.QUEUED is {verb, power, opts} or null.
  const QUEUE_VERBS = ["run", "time", "trace", "sass_trace", "profile", "ktime"];
  function queueOpen() {
    return !!(S.BUSY && S.INFLIGHT && !S.INFLIGHT.chain && !S.SWITCHING && QUEUE_VERBS.includes(T.flyingVerb()) &&
              !Panes.preview() && !(Panes.cpuOnlyNow && Panes.cpuOnlyNow()));
  }
  // How a GPU verb's button reads while A runs: "next" (a press queues it), "queued" (it is B, and a press cancels
  // it), "same" (A's kind on its other face: perf and power are one verb, time), "full" (B is another button), or ""
  // for today's look (no queue open, not a GPU verb, or A's own button).
  function queueLook(verb, power) {
    if (!queueOpen() || !QUEUE_VERBS.includes(verb)) return "";
    // A's kind first, so the other face of time says why it never queues whether or not B is queued
    const a = T.flyingVerb();
    if (verb === a) return a === "time" && (S.INFLIGHT.powerCapture === true) !== power ? "same" : "";
    const q = S.QUEUED;
    if (q) return q.verb === verb && q.power === power ? "queued" : "full";
    return "next";
  }
  // What a verb button's click does: queue or cancel B while A runs, else the press as today. B keeps the kernel it
  // was queued on (S.SUB, which a build's rename carries over: launchpane.js setSubject).
  function press(verb, opts) {
    const power = opts.powerCapture === true;
    const look = queueLook(verb, power);
    if (look === "next") { S.QUEUED = { verb, power, opts, sub: S.SUB }; T.paint(); return null; }
    if (look === "queued") { S.QUEUED = null; T.paint(); return null; }
    return launch(verb, opts);
  }
  // A's end: B is pressed as its click would press it, and a refusal (busy, the hourly budget, a full line) shows as
  // any press's does. A microtask, which a hidden tab runs at once, lets A's own press finish its last step first.
  // B is dropped, with a note, when the person has meanwhile moved to another kernel (the pane's, the viewer's or the
  // function selector's, compared by kernel, as a build's reload of the same one brings a new subject object) or one
  // is still opening, where a press would wait for that kernel and run there.
  function pressQueued() {
    const q = S.QUEUED;
    if (!q) return;
    S.QUEUED = null;
    // The kernel on screen, as the viewer and the function selector say it: a kernel that is not live changes them
    // without the pane following. A project's press is the pane's subject alone, and never waits for
    // a kernel being opened (launchOnce's viewerKernel), so a load in the viewer leaves it be.
    const artifact = kindOf(q.sub) === "artifact";
    const viewer = artifact ? viewerSubject() : null;
    const fnNow = artifact ? (document.getElementById("func")?.value || null) : null;
    if (!sameSubject(q.sub, S.SUB) || (viewer && !sameSubject(q.sub, viewer)) ||
        (fnNow && q.sub.fn && fnNow !== q.sub.fn) || (artifact && openingOther())) {
      setNote("queued task dropped: you opened another kernel");
      T.paint();
      return;
    }
    queueMicrotask(() => launch(q.verb, q.opts));
  }
  // The face a person reads for a verb: perf and power are the two faces of time.
  const faceOf = (verb, power) => verb === "time" ? (power ? "power" : "perf") : VERBS[verb].label;
  return { refusalWords, importedSub, noKernelNow, waitsForKernel, NOKERNEL_NOTE, lookNow, runOn,
    stateFor, paramsOf, timedInto, compareRefusal, comparePinUnread, noteCompareRefused, blocked, gpuBlocked, chainBlocked,
    planArchRefused, cancelHtml, cancelInflight, launch, launchOnce, queueOpen, queueLook, press, faceOf, ensureBuilt };
};
