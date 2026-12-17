"use strict";
// Live edit's build: one recompile from the dispatch to its outcome, phase A,
// and the delivery to the panes (liveedit.js assembles the parts).
globalThis.LiveParts = globalThis.LiveParts || {};
LiveParts.build = function (S, T) {
  const { AUTORUN_MODES, adoptDocBase, afterInlineSass, appendAwayNote, archTarget, armedNow, autoTraces, builtAsWritten,
    cancelAuto, cancelSassInput, compileErrOf, computeDirty, dirtyExtras, docBaseShas,
    editable, editorTexts, esc, inlineSassBlocks, inlineSassPatch, lsGet, lsSet,
    markersFromStderr, newReqId, noteFork, outcomeStale, outcomeStaleWhy, paintButtons,
    recompiled, renderOpError, renderRecompiled, renderReloadFailed, renderStaleOutcome,
    renderUnreachable, renderUnverified, resetStatusToCurrent, resolveTargetArch, sanitizeName,
    saveExtraFiles, setCompileErr, setStatus, setStatusBody, splitModeBody, startTick, stopTick, verifyScope } = T;
  const PLAN_WAIT_MS = 2000;     // a launch plan read a build waits for (dispatch)
  // The builds whose early run or profile still waits for a newer build's verdict, oldest first (settleEarly).
  S.earlyOps = S.earlyOps || [];

  function applyOutcome(spec, onReturn) {
    // A verdict for text that has since changed must never render as current. A save that landed during the build
    // (saved_during_build), or a retry the serve could not prove safe (fallback_unverified), is no verdict on any
    // text: it is about that change, which often reached the editor while the build ran, so its own line shows
    // (livestatus.js renderSavedDuringBuild, renderFallbackUnverified).
    const saved = spec.kind === "error" && spec.p && (spec.p.code === "saved_during_build" ||
      spec.p.code === "fallback_unverified");
    const staleWhy = saved ? null : outcomeStaleWhy(spec);
    if (staleWhy) { renderStaleOutcome(spec, onReturn, staleWhy); return; }
    if (spec.kind === "verified") T.renderVerified(spec.p);
    else if (spec.kind === "verify_failed") setStatus('<span class="badge warn">verify failed</span> ' +
      esc(String(spec.p.error || spec.p.stage || "").slice(0, 200)));
    else if (spec.kind === "manual") renderUnverified(spec.p && spec.p.retry ? spec.p.error : null, spec.p);
    else if (spec.kind === "unreachable") { renderUnreachable(); }
    else if (spec.kind === "malformed") {
      setStatus('<span class="badge bad">build failed</span> malformed server response', "bad");
      S.DOC.statusKind = "bad";
    } else if (spec.kind === "error") {
      renderOpError("recompile", spec.status, spec.p, spec);
      if (onReturn && spec.inlineSass) {
        // The source guard above admits this document's saved refusal. Its retry
        // keeps the original launch and binary stamp under the new selection.
        if (spec.inlineSass.subject)
          S.lastPatchSubject = {...spec.inlineSass.subject, gen: S.DOC.selection, file: S.DOC.file};
        window.OutputPane?.showInlineSass?.(spec.p, {compile: spec.inlineSass.compile});
      }
      if ((spec.p.stage || "") === "compile") {
        SrcView.setMarkers(markersFromStderr(spec.p.stderr));
        setCompileErr({...compileErrOf(spec.p.stderr), arch_refused: spec.p.arch_refused}, spec);
      }
    } else if (spec.kind === "ok") {
      SrcView.setMarkers(null);
      setCompileErr(null);
      recompiled.add(spec.p.name);
      renderRecompiled(spec.p, null);    // no edit->panes render happened
    }
    if (onReturn) appendAwayNote();
  }
  // Render it if the pane still shows the originating document, else stash it for the return.
  function documentCurrent(operation) {
    return S.DOC === operation.document && !S.DOC.look && S.DOC.selection === operation.selection &&
      operation.document.operation === operation;
  }
  function artifactLoadOptions(operation, file) {
    operation.target = file;
    return {clock: operation.clock, progressStartedAt: operation.startedAt,
      admit(data) {
        if (!documentCurrent(operation)) return false;
        operation.accepted = {file, data};
        return true;
      },
      adopted(data) {
        if (!documentCurrent(operation) || operation.accepted?.data !== data) return;
        operation.document.source = data;
        operation.document.epoch = AppLive.workingArtifactEpoch();
        operation.accepted = null;
      }};
  }
  // An automatic build fires once the editor has been idle for edit.idleSeconds, 0.2 s by default, which is often
  // mid-word. So an error in the text it built (the compiler's, or a __sass__ block's diagnostics) shows only once
  // the editor has been idle for AUTO_QUIET_MS (the delay's old default), and never for text the person has typed
  // past while auto will build the new text: the panes keep the last good build, and the next build's outcome speaks
  // for the text on screen. Any other failure shows as before.
  const textError = (p) => p?.stage === "compile" || !!p?.diagnostics?.length;
  // `show` paints the outcome on its document once it is due: finishOp's showOutcome, or the inline patch's own
  // (liveinline.js), whose failure lands after the build's.
  function holdsAutoFailure(operation, spec, show = showOutcome) {
    if (!operation?.auto || spec.kind !== "error" || !textError(spec.p) || !S.auto) return false;
    if (!S.busy) resetStatusToCurrent();       // not "building…" while the error waits, nor in the loop's record
    if (S.DOC.dirty && outcomeStaleWhy(spec)) return true;
    const left = () => T.AUTO_QUIET_MS - (performance.now() - S.editAt);
    if (left() <= 0) return false;
    const due = () => {
      if (operation.document.operation !== operation) return;       // a newer build answers instead
      if (left() > 0) { setTimeout(due, left()); return; }          // edited since, and undone: quiet counts anew
      // Back on this document after a switch, the error still shows: applyOutcome checks its text. Away, it waits
      // for the return as any outcome that lands away does.
      if (S.DOC === operation.document && !S.DOC.look) {
        if (!(S.DOC.dirty && outcomeStaleWhy(spec))) show(spec);
      } else operation.document.outcome = spec;
    };
    setTimeout(due, left());
    return true;
  }
  function finishOp(operation, spec) {
    if (operation.document.operation !== operation) return;
    if (spec.kind === "error" && spec.p?.diagnostics?.length && !spec.inlineSass)
      spec = {...spec, inlineSass: {compile: {inline_mode: operation.shot?.mode || armedNow()}}};
    paintButtons();
    if (documentCurrent(operation) && holdsAutoFailure(operation, spec)) return;
    if (S.DOC !== operation.document || S.DOC.look) operation.document.outcome = spec;
    else if (documentCurrent(operation)) showOutcome(spec);
    else resetStatusToCurrent();
  }
  function showOutcome(spec) {
    applyOutcome(spec, false);
    if (spec.kind === "error" && spec.p?.diagnostics?.length && !outcomeStaleWhy(spec))
      window.OutputPane?.showInlineSass?.(spec.p, {compile: {inline_mode: armedNow()}});
  }
  // Builds are always phased: phase B runs beside phase A, which costs almost nothing
  // and fires the armed run 1-2 s sooner. The build history only feeds the strip.
  const RCMS_KEY = "rcms";     // artifact name -> last full-build ms
  const RCMS_KEEP = 64;        // bounded: this is a cache, not a record
  function rcHistory() {
    const h = lsGet(RCMS_KEY, null);
    return (h && typeof h === "object" && !Array.isArray(h)) ? h : {};
  }
  function rcRemember(name, ms) {
    if (!name || typeof ms !== "number" || !isFinite(ms) || ms < 0) return;
    const h = rcHistory();
    delete h[name];                     // re-insert: key order is recency
    h[name] = Math.round(ms);
    const keys = Object.keys(h);
    keys.slice(0, Math.max(0, keys.length - RCMS_KEEP))
        .forEach(k => { delete h[k]; });
    lsSet(RCMS_KEY, h);
  }
  // Always phased; the sync path is only the error fallback.
  function predictPhased() {
    return { phased: true };
  }
  // Phase A's `nvcc -ptx` only fills the PTX pane: skip it while the live layout
  // positively hides that pane (phase B fills it). Anything unclear reads as shown.
  const PTX_PANE_ID = "ptx";
  function ptxPaneVisible() {
    try {
      const lay = (typeof Panes !== "undefined" && Panes && Panes.layout)
        ? Panes.layout() : null;
      const rows = lay && Array.isArray(lay.panes) ? lay.panes : null;
      if (!rows) return true;
      const row = rows.find(p => p && p.id === PTX_PANE_ID);
      if (!row) return true;                  // no PTX pane on this page
      // A `focused` pane not in the layout is a layout we do not understand: read it as nothing maximised.
      const focused = (lay.focused && rows.some(p => p && p.id === lay.focused))
        ? lay.focused : null;
      if (focused) return focused === PTX_PANE_ID;
      // Only a boolean `visible` is a statement about the pane.
      return typeof row.visible === "boolean" ? row.visible : true;
    } catch (e) {
      return true;
    }
  }
  // Phase A (serve/phased.py) is the source as compiled; phase B adds the split and the
  // proof split == unsplit, so the instructions on screen do not change when it lands.
  // A build's own reply notes its undo step here (app_load.js noteStep), so the fetch net does not parse it twice.
  function stepNoted() {
    return typeof STEP_NOTED_HEADER === "string" ? { [STEP_NOTED_HEADER]: "1" } : {};
  }
  function noted(op, j) {
    try { if (typeof noteStep === "function") noteStep(op, j); }
    catch (e) { /* the undo list re-reads on its next refresh; never the build's trouble */ }
  }
  function inlineArtifactOk(x) {
    return !!(x && typeof x === "object" && !Array.isArray(x) &&
              x.functions && typeof x.functions === "object");
  }
  // The whole explanation lives on hover. No time of its own: the build's one clock ticks beside it, and its last
  // reading is the build's time. A build of the source as written (the reply's verify_mode "off") is finished
  // when its view comes: nothing is split or checked, and only its save is left (docs/VERIFY_MODES.md).
  function phaseABanner(p) {
    if (p && p.preview)
      return '<span class="badge warn" title="NVRTC\'s preview of the split: nvcc is compiling the SASS of record. ' +
        'Its rows replace these if its code bytes or rows differ, and the version holds only nvcc\'s.">preview</span> ';
    if (builtAsWritten(p))
      return '<span class="badge info" title="The SASS on screen is final: NVCC compiled the source as written, ' +
        (p.verify_mode === "quick" ? "and one compile of its split placed its rows. "
          : "with its own line information and no sub-expression split. ") +
        'The version is being saved.">compiled</span> ';
    return '<span class="badge warn" title="The SASS on screen is final. The split view is still being ' +
      'checked; that only adds the links from each sub-expression to its SASS.">compiled</span> ';
  }
  // The proof's verdict, shown while the save goes on (serve/build_watch.py). Plain green only for a proof that
  // passed: verified, and not found to differ.
  const verdictPassed = (q) => !!q && q.verified === true && q.identical !== false;
  function verdictBadge(q) {
    if (!verdictPassed(q)) return "";
    const one = Array.isArray(q.verify_scope) && q.verify_scope.length;
    return '<span class="badge ok" title="the proof checked the split: the split build\'s machine code ' +
      (one ? "for this function " : "") + 'equals the source as written; the version is being saved">verified' +
      (one ? " (this function)" : "") + '</span> ';
  }
  function renderPhaseA(p, ms) {
    S.DOC.firstPaint = ms;
    // Phase A is an outcome: a previous error must clear in the same paint.
    setStatusBody("");
    // while the collect is out: a build of the source as written only saves
    startTick(builtAsWritten(p) ? "saving" : "proving the split", phaseABanner(p), (p && p.name) || S.DOC.name);
  }
  // The run a build sends after its reply, as `run_follows` (serve/run_preboot.py): its function, its GPU when
  // the launch panel picked one or the kernel's plan pins one, and stored_launch: false when the run leaves the
  // kernel's launch record out, whose GPU it then never takes. The run body leaves a pinned GPU to the serve's plan
  // layer (sassedit.js runRequestBody); the build names it, so the GPU it boots is the run's on screen.
  function runFollows(eb, lp) {
    const pin = lp && lp.gpuHeld && window.LaunchPanel && LaunchPanel.pinnedGpu ? LaunchPanel.pinnedGpu(S.DOC.name) : null;
    const gpu = eb.gpu_type || pin;
    return Object.assign(eb.function ? { function: eb.function } : {}, gpu ? { gpu_type: gpu } : {},
                         eb.stored_launch === false ? { stored_launch: false } : {});
  }
  // The server early run and its client fallback must carry the same press or replay.
  function earlyLaunch(owner, mode) {
    // on a shared GPU rerun last is a plain run or time with the panel's bag, never a Power capture's replayed one
    const rec = !owner.shot && S.armed === "last" && !T.sharedNow?.() ? T.lastRec?.() : null;
    const verb = mode === "time" ? "run" : mode;
    const bag = rec && rec.verb === mode && rec.params && T.sameSubject?.(rec)
      ? Object.assign({}, rec.params) : LaunchPanel.paramsOf(verb, { timed: mode === "time" });
    return LiveParts.stepInto(bag, owner.shot?.stepLaunch);
  }
  // A run of the fresh build is plain: the serve refuses a compare beside phase_a (serve/run/prepare.py) and leaves it
  // out of an early run (serve/early_run.py _LAUNCH_DENY). So an armed Run or Perf that compares, or whose chooser names
  // a target the page cannot use yet, never runs early: it fires once the build lands, with its compare, or is refused
  // there as a press is (livearmed.js fireArmedInner). A press that brought its own compare (Run alone) runs early.
  function earlyPlain(owner, mode) {
    if (mode !== "run" && mode !== "time") return true;
    try {
      const L = earlyLaunch(owner, mode);
      if (L.compare != null && L.compare !== false) return false;
      if (owner.shot && owner.shot.stepLaunch && "compare" in owner.shot.stepLaunch) return true;
      return !LaunchPanel.compareChosen || LaunchPanel.compareChosen() === "none";
    } catch (e) { return false; }
  }
  // a build's pin answer ranks by when the request that carries it goes out (RefCompare.sending)
  const refSending = (owner) => {
    if (owner && owner.refStamp && window.RefCompare && RefCompare.sending) RefCompare.sending(owner.refStamp);
  };

  // Returns the verified payload, or the sync fallback's, with its status; `p` null = unreachable.
  async function deliverPhaseA(p, operation, snap) {
    let renderedFile = null;
    // slice mode (the request's fast_sections): no whole view is read, and the verdict is the function's slice
    const slice = snap.body && snap.body.inline_slice ? snap.body.inline_slice : null;
    // The armed run or profile fires at compile-done on the phase-A cubin, before the
    // upgrade POST, so it holds the op lock while phase B builds: the split only
    // serves attribution, so the timing is valid before the proof. A trace waits for B.
    // earlyRunP says whether it fired (runCompare gives null when nothing ran).
    // Never for an inline-SASS build (the cubin still holds the marker loops), and
    // only for this build's own document and text.
    let earlyRunP = null;
    const owned = documentCurrent(operation) && !outcomeStaleWhy(snap);
    const earlyMode = owned ? armedNow() : "";
    const earlyVerb = earlyMode === "time" ? "run" : earlyMode;
    if ((earlyVerb === "run" || earlyVerb === "profile") &&
        Panes.execAvailable(S.API) &&
        !inlineSassBlocks(p) &&
        window.SassEdit && SassEdit.runCompare && SassEdit.runProfile &&
        window.LaunchPanel && LaunchPanel.paramsOf &&
        !(LaunchPanel.blocked && LaunchPanel.blocked(earlyVerb)) && earlyPlain(operation, earlyMode)) {
      // A cancel by name now reaches this run on the #run lane first, and kills its worker.
      S.busyAutoKeepsWorker = false;
      if (operation.auto) operation.document.autoKeepsWorker = false;
      // The busy token refuses a manual press in words. At phase A the recompile holds
      // it, so a refused hold does not cancel the fire: the poller takes it later.
      // an agent's request says so on the face (docs/PAIR_LOOP.md "The protocol")
      const actor = window.PairLoop && PairLoop.actorNow ? PairLoop.actorNow() : null;
      const holdInfo = Object.assign({ verb: earlyMode, name: S.DOC.name, press: operation.shot?.pressId }, actor ? { actor } : {});
      let release = LaunchPanel.holdBusy
        ? LaunchPanel.holdBusy(actor === "agent" ? "agent · run" : "auto run", holdInfo) : null;
      let settled = false;
      // The serve's early run (serve/early_run.py): a result, a token to collect, or nothing.
      const er = p && p.early_run && typeof p.early_run === "object" ? p.early_run : null;
      const early = (earlyVerb === "run" && er)
        ? (er.state === "done" && er.result ? { result: er.result, code: er.code }
           : (er.state === "pending" && p.upgrade_token ? { token: p.upgrade_token } : null))
        : null;
      // It runs this build's cubin, so where the build went unless the panel picked a GPU or the plan holds one: the
      // arch on screen is still the last build's, and a project build, which carries no early run, went to the
      // project's GPU.
      const builtOn = snap && snap.body && snap.body.gpu_type;
      const pressed = (L) => {
        if (L && operation.shot?.pressId) L.cancel_id = operation.shot.pressId;
        if (L && builtOn && !L.gpu && !L.gpuHeld) L.gpu = builtOn;
        return L;
      };
      // Its result is this build's capture whenever it lands (sassedit.js ownBuild); `latest` says only whether no
      // newer build was sent since, which decides whether the pair protocol hears of it as the latest result.
      const latest = () => S.dispatchSeq === operation.seq;
      operation.earlyVerb = earlyVerb;
      operation.earlyName = p.name;
      earlyRunP = Promise.resolve(
        earlyVerb === "profile"
          ? SassEdit.runProfile({ launch: pressed(earlyLaunch(operation, earlyMode)),
                                  afterRun: operation.shot?.afterRun, progressStartedAt: operation.startedAt, latest, phase_a: true })
          : SassEdit.runCompare({ launch: pressed(earlyLaunch(operation, earlyMode)),
                                  afterRun: operation.shot?.afterRun,
                                  progress: operation.shot?.busyToken != null, progressStartedAt: operation.startedAt, latest, phase_a: true, early }))
        .then(res => { operation.earlyRes = res; return res !== null; })
        .catch(() => false)
        .finally(() => { settled = true;
                         if (release) { release(); release = null; } });
      // its verdict comes from the builds of its source, whenever each lands (settleEarly)
      operation.earlyRunP = earlyRunP;
      S.earlyOps.push(operation);
      if (!release && LaunchPanel.holdBusy) {
        (async () => {
          while (!settled && !(release = LaunchPanel.holdBusy("auto run", holdInfo)))
            await new Promise((r) => { setTimeout(r, 100); });
          // acquired on the same tick the run settled: give it straight back
          if (settled && release) { release(); release = null; }
        })();
      }
    }
    // The upgrade goes out before the fast view renders, so its round trip overlaps the
    // pane work. In manual verify mode the token is stashed for verifyNow().
    const finalFile = p.artifact_final || (p.name + ".json");
    // A slice of this build's fast file, shown as the artifact of record's: it names that artifact, and reads its
    // other sections from the fast file (slice.read_from), never from the previous build's artifact. A slice of the
    // view of one function (`partial`) lists the build's functions and what that view left out, which come with the
    // verdict (awaits_verdict); the functions' sizes are the artifact's until then.
    const asPhaseSlice = (v) => {
      if (!inlineArtifactOk(v) || !v.slice) return null;
      const s = Object.assign({}, v.slice, { artifact_file: finalFile, read_from: p.fast_artifact });
      const part = v.partial;
      if (part) {
        if (Array.isArray(part.functions) && part.functions.length) s.functions = part.functions.slice();
        s.sections_omitted = [...new Set([...(s.sections_omitted || []), ...(part.sections_omitted || [])])].sort();
        s.awaits_verdict = true;
        delete s.read_from;
        const shown = window.AppLive && AppLive.artifactIdentity ? AppLive.artifactIdentity() : null;
        const was = shown && shown.slice && shown.slice.functions_meta;
        if (was) s.functions_meta = Object.assign({}, was, s.functions_meta || {});
      }
      const out = Object.assign({}, v, { slice: s });
      delete out.partial;
      return out;
    };
    const manualMode = p.upgrade_auto === false;
    operation.proving = !manualMode;
    if (manualMode && operation.document.operation === operation) {
      // a slice build's picks wait for this proof (the serve changed to manual since the build was sent)
      if (operation.sliceToken) operation.sliceHeld = true;
      // `build`: this build, whose early capture the proof judges when it lands (livearmed.js verifyNow)
      operation.document.verify = { name: p.name, token: p.upgrade_token, slice, sliceToken: operation.sliceToken,
                        project: p.project || null, target: p.target || null,
                        paths: snap.paths, texts: snap.texts, xtexts: snap.xtexts, build: operation };
    }
    // set once phase B answers: its verified artifact supersedes any view the poll below would apply
    let partsStop = false;
    // the held watch below ends with the upgrade's answer, whatever the serve does with it
    const watchAbort = typeof AbortController === "function" ? new AbortController() : null;
    const upgradeP = manualMode ? null : (async () => {
      try {
        // A collect landing first clears the pending marker and the early run is
        // refused (phase_a_gone), then re-fired cold: give it a 30 ms head start.
        if (earlyRunP) await new Promise((r) => { setTimeout(r, 30); });
        // A project target upgrades on its own op, keyed off the reply, not the request.
        const proj = p.project && p.target;
        // panes_if_changed: the verified reply leaves out the panes equal to this build's view, which the page holds
        // by then (AppLive.withHeldPanes and withHeldSlice rebuild it), or reads itself when it does not.
        // inline_slice (slice mode): the verified function's slice instead of the artifact.
        const keep = slice ? { panes_if_changed: true, inline_slice: slice } : { panes_if_changed: true };
        refSending(operation);
        const resp = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)(
          proj ? "api/project_build_upgrade" : "api/recompile_upgrade", {
          method: "POST", headers: { "Content-Type": "application/json", ...stepNoted() },
          body: JSON.stringify(Panes.withCancelId(proj
            ? { id: p.project, target: p.target, upgrade_token: p.upgrade_token, inline_artifact: true, ...keep }
            : { name: p.name, upgrade_token: p.upgrade_token, inline_artifact: true, ...keep },
            snap.body)) });
        const q = await resp.json();
        if (resp.ok) noted(proj ? "project_build_upgrade" : "recompile_upgrade", q);
        return { resp, q };
      } catch (e) { return { resp: null, q: null }; }
      finally { partsStop = true; if (watchAbort) watchAbort.abort(); }
    })();
    // 1. The fast view, rendered under the artifact-of-record identity so phase B's reload is a refresh, not a switch.
    // A view of the function on screen alone (`partial`, asked for with fast_function) is completed by a later write.
    // heldView: this build's parts view, or its slice in slice mode, as the serve sent it, once on screen (the
    // verdict's panes come from it)
    // heldVerdict: the proof's verdict while NVRTC's preview is still on screen, shown once nvcc's view replaces it
    let shownPartial = false, shownView = null, fastTag = null, heldView = null, verdictShown = false, heldVerdict = null;
    if (window.AppLive && typeof AppLive.applyArtifact === "function" &&
        documentCurrent(operation)) {
      try {
        // slice mode: phase A's slice of the function on screen (fast_slice), never a view of every function; none
        // when the serve could not cut it (fast_slice_error), and the verdict brings the slice then
        let fast = slice ? asPhaseSlice(p.fast_slice) : inlineArtifactOk(p.fast_view) ? p.fast_view : null;
        if (!fast && !slice) {
          const r = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("data/" + p.fast_artifact, { cache: "no-cache" });
          if (!r.ok) throw new Error("HTTP " + r.status);
          fast = await r.json();
          fastTag = r.headers.get("etag");
        }
        if (!fast) throw new Error("no fast slice");      // the catch below: nothing shown, the verdict brings it
        // A failed dependency scan cuts `files` to the main file; the document would then
        // read as another one and fail phase B's generation guard. Refill from the posted bytes.
        const have = new Set((fast.files || []).map(f => f.path));
        const refilled = snap.paths.some(pth => pth && !have.has(pth));
        if (refilled) {
          const had = fast.files || [];
          fast.files = snap.paths.map(pth =>
            had.find(f => f.path === pth) ||
            { path: pth, orig_source: snap.texts[pth] || "",
              split_source: snap.texts[pth] || "" });
        }
        if (documentCurrent(operation)) {
          // the build's wait follows its artifact's name, before the render loads that name
          if (operation.sliceToken) AppLive.beginSliceBuild(operation.sliceToken, finalFile);
          if (p.columns && AppLive.seedSassColumns) AppLive.seedSassColumns(fast, p.columns, snap.body?.columns);
          const applied = await AppLive.applyArtifact(finalFile, fast, artifactLoadOptions(operation, finalFile));
          if (applied !== false && documentCurrent(operation)) {
            renderedFile = finalFile;
            shownPartial = !!fast.partial;
            if (shownPartial) shownView = AppLive.artifactIdentity();
            else if (!refilled && fast.phase === "parts") heldView = fast;
          }
        }
      } catch (e) {
        // The fast view is an accelerator: failing to show it is not a failed recompile.
        renderedFile = null;
      }
    }
    const rendered = renderedFile !== null;
    // The upgrade's tick shows only over the document it belongs to.
    if (rendered) renderPhaseA(p, Math.round(performance.now() - snap.t0));
    else if (documentCurrent(operation))
      startTick(builtAsWritten(p) ? "saving" : "compiling + verifying", "", snap.body && snap.body.name);
    // Poll only after the initial view painted, so a ready parts view cannot race it. It waits for the parts view
    // until phase B answers, and, while a view of the shown function alone is on screen, for any whole view of this
    // build (the serve writes no partial view after a whole one): phase B's verdict, a look or another build
    // replacing that view ends the wait, and an exit that loads nothing (a stale or failed verdict) still gets it.
    let wantParts = p.phase !== "parts", wantWhole = shownPartial && !slice;
    const partialOnScreen = () => !!shownView && AppLive.artifactIdentity() === shownView;
    // The partial file's size, when the serve says it: a HEAD of the same size is the body already on screen.
    const partialBytes = shownPartial && Number.isFinite(p.fast_view_bytes) ? p.fast_view_bytes : null;
    // Is the fast file still a body this build already holds? Its etag says (`seen`), or a HEAD of the partial
    // view's size: phase A's view came inline with no etag, and reading it again was ~27 MB on a megakernel.
    // {same, tag}: tag is the etag to remember.
    const fastUnchanged = async (seen) => {
      if (partialBytes == null) return { same: false, tag: seen };
      const h = await fetch("data/" + p.fast_artifact, { method: "HEAD", cache: "no-cache" });
      const htag = h.headers.get("etag");
      const enc = (h.headers.get("content-encoding") || "").toLowerCase();
      if (h.ok && htag && htag === seen) return { same: true, tag: seen };
      if (h.ok && (!enc || enc === "identity") && Number(h.headers.get("content-length")) === partialBytes)
        return { same: true, tag: htag };
      return { same: false, tag: seen };
    };
    // One read of the fast view -> "done", "retry" (a look holds the screen: read it again later) or "skip" (not
    // this build's whole view).
    const takeView = async (v) => {
      if (partsStop || !documentCurrent(operation)) wantParts = false;  // a verified reply may have landed meanwhile
      const parts = !!v && v.phase === "parts";
      if (!v || v.partial || v.upgrade_token !== p.upgrade_token || !inlineArtifactOk(v) ||
          !(window.AppLive && AppLive.applyArtifact)) return "skip";
      if (wantWhole && partialOnScreen()) {
        try {
          const o = artifactLoadOptions(operation, finalFile);
          await (AppLive.adoptWhole ? AppLive.adoptWhole(finalFile, shownView, v, o)
                                    : AppLive.applyArtifact(finalFile, v, o));
        } catch (e) { /* keep */ }
        if (partialOnScreen()) return "retry";
        wantWhole = false;
        if (parts) { wantParts = false; heldView = v; }
        if (p.preview) {
          // nvcc's view replaced or confirmed NVRTC's preview: the SASS on screen is final now
          p.preview = null;
          const q = heldVerdict;
          heldVerdict = null;
          if (q) verdictIn(q);
          else if (!verdictShown && documentCurrent(operation)) startTick("proving the split", phaseABanner(p), p.name || S.DOC.name);
        }
      } else if (wantParts && parts) {
        wantParts = false;
        try {
          await AppLive.applyArtifact(finalFile, v, artifactLoadOptions(operation, finalFile));
          heldView = v;
        } catch (e) { /* keep */ }
      }
      return "done";
    };
    // The proof's verdict ahead of the save: the panes keep the whole view; the reply after the save adopts it.
    const verdictIn = (q) => {
      // never over text edited since the build: the reply after the save says it is stale
      if (partsStop || !documentCurrent(operation) || outcomeStaleWhy({ ...snap }) || !verdictPassed(q)) return;
      // the proof is nvcc's: never "verified" beside NVRTC's rows
      if (p.preview && partialOnScreen()) { heldVerdict = q; return; }
      verdictShown = true;
      S.DOC.verifiedAt = Math.round(performance.now() - snap.t0);
      if (typeof BuildProfile !== "undefined" && BuildProfile.mark)
        BuildProfile.mark("verified", undefined, operation.clock);
      startTick("saving", (rendered ? phaseABanner(p) : "") + verdictBadge(q),
                (p && p.name) || S.DOC.name);
    };
    // The serve pushes this build's news (serve/build_watch.py): one request held open, answered the moment the whole
    // view is written (with its bytes) or the proof's verdict is in, before the save. The poll below is the fallback,
    // for an older serve and for a dropped connection.
    // While a view is wanted a hold is short: a view written before the upgrade starts reaches the serve only when the
    // upgrade's worker reads it, so each hold that times out reads the file once, as a poll would.
    // Slice mode asks for no view bytes (build_watch 2): a cold build's parts view is announced, then read as the
    // shown function's slice; a warm one needs no view at all.
    const views = slice && p.build_watch >= 2 ? (wantParts ? "announce" : "0") : null;
    const watchUrl = (have, wait) => "api/build_watch?name=" + encodeURIComponent(p.name) + "&token=" +
      encodeURIComponent(p.upgrade_token) + "&have=" + have + "&wait=" + wait + (views ? "&views=" + views : "");
    // slice mode: the shown function's slice of this build's parts view, or null when the save removed the file
    // (the verdict brings the slice then), or when the file read is not the one announced (`generation`)
    const sliceView = async (generation) => {
      const t = await Panes.httpJson("api/artifact_slice?name=" + encodeURIComponent(p.fast_artifact) +
        "&function=" + encodeURIComponent(slice.function) + "&sections=" + slice.sections.join(","),
        { cache: "no-store" });
      const v = t.ok && t.json && t.json.functions && t.json.slice ? t.json : null;
      if (!v || (generation && v.slice.generation !== generation)) return null;
      return asPhaseSlice(v);
    };
    // Manual verify sends no upgrade, so nothing would end the watch: it polls, as before.
    let polling = manualMode || !(p.build_watch >= 1 && p.name && p.upgrade_token);
    const watched = polling ? Promise.resolve() : (async () => {
      let have = 0, seenTag = shownPartial ? fastTag : null;
      const wanted = () => (wantParts || wantWhole) && (documentCurrent(operation) || partialOnScreen());
      for (let n = 0; !partsStop && n < 200 && (wanted() || documentCurrent(operation)); n++) {
        let r;
        // slice mode holds long: its view is announced, and a timeout reads no file
        try { r = await fetch(watchUrl(have, wanted() && !slice ? 2 : 25),
                              { cache: "no-store", signal: watchAbort ? watchAbort.signal : undefined }); }
        catch (e) { if (!partsStop) polling = true; return; }  // dropped: the poll takes over (aborted: done)
        if (!r.ok) { polling = true; return; }
        if (r.headers.get("x-ks-event") === "view") {
          have = Number(r.headers.get("x-ks-seq")) || have + 1;
          // a view already on screen (phase A's whole one) is not read again: a megakernel's is tens of MB
          if (!(wantParts || wantWhole) || partsStop) {
            try { if (r.body) r.body.cancel(); } catch (e) { /* nothing to cancel */ }
            continue;
          }
          let v = null;
          if (slice) {
            let ev = null;
            try { ev = await r.json(); } catch (e) { /* the read below says */ }
            v = await sliceView(ev && ev.generation).catch(() => null);
            if (!v) continue;
            // phase A's slice was already of this view (a cold build parks its parts view): not drawn again
            const on = AppLive.artifactIdentity ? AppLive.artifactIdentity() : null;
            if (on && on.slice && on.slice.generation === v.slice.generation && on.phase === v.phase) {
              wantParts = false;
              continue;
            }
          } else try { v = await r.json(); } catch (e) { polling = true; return; }
          const got = await takeView(v);
          if (got === "retry") { polling = true; return; }
          if (got === "skip") { polling = true; return; } // not this build's whole view: poll, as before
          continue;
        }
        let q = null;
        try { q = await r.json(); } catch (e) { polling = true; return; }
        if (!q || typeof q !== "object") { polling = true; return; }
        if (Number.isFinite(q.seq)) have = q.seq;
        if (q.event === "verdict") { verdictIn(q); continue; }
        if (q.event === "timeout") {
          if (!wanted() || partsStop || slice) continue;
          try {
            const u = await fastUnchanged(seenTag);
            seenTag = u.tag;
            if (u.same) continue;
            const f = await fetch("data/" + p.fast_artifact, { cache: "no-cache" });
            const tag = f.ok ? f.headers.get("etag") : null;
            if (f.ok && (!tag || tag !== seenTag)) {
              const v = await f.json();
              seenTag = tag;
              if (await takeView(v) === "retry") { polling = true; return; }
            } else if (f.body) { try { f.body.cancel(); } catch (e) { /* nothing to cancel */ } }
          } catch (e) { /* the next hold tries again */ }
          continue;
        }
        if (q.event === "busy") polling = true;           // the serve holds too many: poll instead
        return;                                           // ended or gone: the upgrade's reply has the rest
      }
    })();
    (async () => {
      await watched;
      // The watch ended (the upgrade answered, or saved the view away): the reply's reload replaces a view of one
      // function, so wait for that rather than read a file the save removed; list what it holds only if nothing did.
      for (let i = 0; !polling && i < 155 && wantWhole && partialOnScreen(); i++)
        await new Promise(r => setTimeout(r, 400));
      // A body this poll already read is not read again: a 304 hands back the cached body, and re-parsing a
      // megakernel's 50 MB artifact every 400 ms held the page for the whole verify.
      let seen = shownPartial ? fastTag : null;
      for (let i = 0; polling && i < 155; i++) {
        if (i) await new Promise(r => setTimeout(r, Math.min(400, 50 * 2 ** (i - 1))));
        if (partsStop || !documentCurrent(operation)) wantParts = false;
        // the view of one function is completed whatever document the editor moved to, while it is on screen
        if (wantWhole && !partialOnScreen()) wantWhole = false;
        if (!(wantParts || wantWhole)) break;
        if (slice) {
          // the shown function's slice of the fast file, read again only once the file changed
          try {
            const v = await sliceView();
            if (v && v.slice.generation !== seen) { seen = v.slice.generation; await takeView(v); }
          } catch (e) { /* keep polling */ }
          continue;
        }
        try {
          const u = await fastUnchanged(seen);
          seen = u.tag;
          if (u.same) continue;
          const r = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("data/" + p.fast_artifact, { cache: "no-cache" });
          if (!r.ok) continue;
          const tag = r.headers.get("etag");
          if (tag && tag === seen) {
            try { if (r.body) r.body.cancel(); } catch (e) { /* nothing to cancel */ }
            continue;
          }
          const v = await r.json();
          seen = tag;                     // read whole: a failed read is tried again
          if (await takeView(v) === "retry") seen = null;
        } catch (e) { /* keep polling */ }
      }
      // nothing completes the view of the shown function alone now: list what it holds
      if (wantWhole && partialOnScreen()) AppLive.partialEnded(shownView);
    })();
    // 2. Phase B, collected here. Manual verify: the phase-A payload is the terminal outcome.
    if (manualMode) {
      if (documentCurrent(operation)) renderUnverified(null, p);
      return { p: p, status: 200, rendered, renderedFile, earlyRunP,
               manual: true };
    }
    const { resp, q } = await upgradeP;
    partsStop = true;
    // Panes left out of the verified reply are this build's view, when it is on screen; otherwise the reload reads
    // the artifact, or the function's slice, itself.
    if (q && q.ok && Array.isArray(q.artifact_json_omits))
      q.artifact_json = (AppLive.withHeldPanes && AppLive.withHeldPanes(finalFile, heldView, p.upgrade_token, q)) ||
        null;
    if (q && q.ok && q.artifact_slice_omits) {
      q.artifact_slice = AppLive.withHeldSlice(finalFile, heldView, p.upgrade_token, q);
      if (!q.artifact_slice) q.artifact_slice_error = { code: "not_held", error: "this build's slice is not on screen" };
    }
    if (q && q.ok) {
      if (documentCurrent(operation)) T.voidedBanner(q);
      return { p: q, status: resp.status, rendered, renderedFile, earlyRunP };
    }
    // a verdict pushed ahead of a save that then failed or was cancelled times nothing, and is no milestone
    // this build's document and clock, though the user may be on another kernel and a later build closed the clock
    if (operation.document.operation === operation) operation.document.verifiedAt = null;   // not a newer build's
    if (typeof BuildProfile !== "undefined" && BuildProfile.unmark)
      BuildProfile.unmark("verified", operation.clock, { closed: true });
    // Cancelled is not trouble: retrying the slow sync build would undo the cancel.
    if (q && q.stage === "cancelled") {
      // nothing completes a view of the shown function alone now: the function list falls back to what it holds
      if ((wantWhole || slice) && partialOnScreen()) AppLive.partialEnded(shownView);
      return { p: q, status: resp.status, rendered, renderedFile, earlyRunP };
    }
    // A save that landed while the build ran: the serve refused phase B for it and kept the save. The retry
    // below posts this build's text, which would write older text over the save, so the person decides, from the
    // refusal's line (livestatus.js renderSavedDuringBuild).
    if (q && q.code === "saved_during_build") {
      if ((wantWhole || slice) && partialOnScreen()) AppLive.partialEnded(shownView);
      return { p: q, status: resp.status, rendered, renderedFile, earlyRunP };
    }
    // A save that failed (serve/recompile_persist.py version_not_saved) is the build's answer: the kernel keeps its
    // previous build, and the retry below, refused for the token the collect spent (fallback_unverified), would hide
    // the store's error behind its own.
    if (q && q.code === "version_not_saved") {
      if ((wantWhole || slice) && partialOnScreen()) AppLive.partialEnded(shownView);
      return { p: q, status: resp.status, rendered, renderedFile, earlyRunP };
    }
    // 3. Any trouble -> the plain synchronous recompile; phase A persisted nothing, and this clears the upgrade gate.
    stopTick();
    if (documentCurrent(operation))
      startTick((builtAsWritten(p) ? "compiling" : "split + verify") + " (retrying without the fast path)",
                rendered ? phaseABanner(p) : "",
                snap.body && snap.body.name);
    const b = Object.assign({}, snap.body);
    delete b.phased;
    delete b.need_ptx;      // phase-A-only: the full build always makes PTX
    delete b.fast_function; // phase-A-only too: a plain build has no fast view
    delete b.fast_sections; // phase-A-only too; inline_slice stays, so a plain build answers the slice
    delete b.columns;       // and so are the column answers phase A's reply carries
    delete b.early_run;     // likewise: a plain build runs nothing early
    delete b.run_follows;   // and boots no GPU: an armed run went at phase A, except a __sass__ source's (rare here)
    // Other trouble can come from a save too (a save during phase B's compile can lose the upgrade), and the page
    // cannot see a file it does not watch. The serve holds phase A's stamps of every file it wrote, so it refuses this
    // retry with saved_during_build when one moved since, and with fallback_unverified when it can no longer tell.
    if (p.upgrade_token) b._fallback_of = p.upgrade_token;
    S.busyAutoKeepsWorker = false;   // and a cancel kills its worker
    if (operation.auto) operation.document.autoKeepsWorker = false;
    try {
      // The retry re-POSTs the same route: a bare recompile would bypass the project write-back.
      const op2 = (p.project && p.target) ? "project_build" : "recompile";
      refSending(operation);
      const r2 = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/" + op2, {
        method: "POST", headers: { "Content-Type": "application/json", ...stepNoted() },
        body: JSON.stringify(b) });
      const p2 = await r2.json();
      if (r2.ok) noted(op2, p2);
      return { p: p2, status: r2.status, rendered, renderedFile, earlyRunP };
    } catch (e) {
      return { p: null, status: 0, rendered, renderedFile, earlyRunP };
    }
  }
  const DOC_CHANGED = "the document changed before the armed step";
  // Which build the early capture (a run or an NCU profile at phase A) measured, by the serve's own record. The
  // upgrade's `phase_a_outcome` is the serve's verdict over this build's phase-A captures: "verified" files them under
  // the version it made, whether or not storing a run then succeeded. Without that verdict (a plain rebuild after a
  // failed phase B), the run's own stored record (stored_runs, or `persisted` when the version landed first) decides.
  // Identical bytes are the same build either way. Asked once both the capture and this build's verdict are in, so
  // their order never matters. Null: it counts for this build (or there is nothing to judge); else why its result is
  // an earlier build's (OutputPane.runBuilt).
  function judgeEarlyRun(owner, landed) {
    const verb = owner.earlyVerb;
    const r = (verb === "run" || verb === "profile") && owner.earlyRes ? owner.earlyRes.payload : null;
    if (!r || r.ok !== true || r.phase_a !== true || !r.run_id || !landed || landed.ok !== true) return null;
    const outcome = landed.phase_a_outcome;
    const filed = outcome ? outcome === "verified"
      : (Array.isArray(landed.stored_runs) && landed.stored_runs.indexOf(r.run_id) >= 0) || r.persisted === true;
    const same = filed || (!!r.cubin_sha256 && r.cubin_sha256 === landed.cubin_sha256);
    const why = same ? null : "This " + (verb === "profile" ? "profile" : "run") +
      " measured an earlier build of this source, not the build on screen.";
    try { if (window.OutputPane && OutputPane.runBuilt) OutputPane.runBuilt(r.run_id, landed.version_id || landed.landed_version_id || null, why); }
    catch (e) { /* the label is the pane's; the build stands */ }
    return why;
  }
  // One ownership path for every early capture: it is the capture of the build it was fired for, and its verdict comes
  // from the builds of its source, by identity, whenever it lands. The build it was fired for judges it when that
  // build's verdict comes (`landed`: its upgrade reply; null while a manual proof is still to come), and a newer
  // build of the same source that lands makes it an earlier build's, even one judged the same before. A look, a
  // verify reload or a replaced operation decides nothing here. Returns the owner's own verdict as a promise (null
  // when it fired nothing or its proof is still to come), for fireAfterPatch's rerun.
  function settleEarly(owner, landed, name) {
    let mine = null;
    S.earlyOps = S.earlyOps.filter((op) => {
      if (op.earlyName !== name || op.seq > owner.seq) return true;
      if (op === owner) {
        if (landed) mine = op.earlyRunP.then((ran) => (ran ? judgeEarlyRun(op, landed) : null), () => null);
        return true;                            // a newer build of this source still makes it an earlier build's
      }
      op.earlyRunP.then((ran) => { if (ran) earlierBuild(op); }, () => {});
      return false;
    });
    return mine;
  }
  function earlierBuild(op) {
    const r = op.earlyRes ? op.earlyRes.payload : null;
    if (!r || r.ok !== true || r.phase_a !== true || !r.run_id) return;
    try {
      if (window.OutputPane && OutputPane.runBuilt)
        OutputPane.runBuilt(r.run_id, null, "This " + (op.earlyVerb === "profile" ? "profile" : "run") +
                            " measured an earlier build of this source; a newer build replaced it.");
    } catch (e) { /* the label is the pane's; the build stands */ }
  }
  // Fire the armed mode once the patch step settled, unless the armed run already ran:
  // it rode the patch, or fired at compile-done and produced a result (either consumes
  // a one-shot arm). Detached, so a slow early run never pins the build's busy hold.
  // `judged` (judgeEarlyRun's answer): an early run of an earlier build's code fires the armed mode again on this build,
  // unless a press (a one-shot) asked for that one run.
  // The pin as the build left it (every committed build's reply says it, ref_pin): the armed Run, bundled with the
  // patch or fired after it, decides its compare on that pin, not on the read from before the build.
  // A reply whose pin read failed (ref_pin null) leaves the pin unknown, so a Run waits for the page's own read.
  // A build never moves the pin (docs/INLINE_SASS.md §14). Its reply's pin also says that this source's reference is
  // not built for the new build yet (no `stated`), which RefCompare.adopt then builds while the page wants it
  // (RefCompare.twinWanted: the compare chooser aims at it, or the SASS pane shows it).
  function adoptRefPin(p, owner) {
    if (!(p && window.RefCompare) || !("ref_pin" in p)) return;
    RefCompare.forgetFail(p.name);        // a new build: why the last build's reference failed no longer holds
    if (S.DOC.selection === owner.selection) RefCompare.adopt(p.ref_pin, owner.refStamp);
  }
  function fireAfterPatch(owner, mode, patched, earlyRunP, recheckDocument, judged) {
    // The run that rode the patch or fired early is this loop's step.
    const rec = owner.loop;
    const consume = (res) => {
      if (owner.shot && S.DOC.shot === owner.shot) S.DOC.shot = null;
      S.lh?.step(rec, mode, res);
      S.lh?.end(rec, null);
    };
    if (patched === "ran" && (mode === "run" || mode === "time")) {
      consume(S.patchRun ? { payload: S.patchRun, line: "ran with the inline SASS patch" } : null);
      return;
    }
    (async () => {
      const early = mode === "run" || mode === "time" || mode === "profile";
      let ran = false;
      if (early && earlyRunP) {
        try { ran = await earlyRunP; } catch (e) { ran = false; }
      }
      const earlier = early && ran && judged ? await judged : null;
      if (recheckDocument && !documentCurrent(owner)) T.dropArm(owner.shot, mode, DOC_CHANGED, rec, owner);
      else if (!(early && ran) || (earlier && (!owner.shot || owner.shot.autoStep))) {
        // The patch may have outlasted another edit. A button's queued capture still belongs to the
        // source it built, so it must not launch that cubin after the editor has moved on.
        if (owner.shot && (!documentCurrent(owner) || outcomeStaleWhy(owner.snapshot)))
          T.dropArm(owner.shot, mode, DOC_CHANGED, rec, owner);
        else T.fireArmed(mode, owner.shot, rec, owner.startedAt, owner.auto);
      }
      else consume(owner.earlyRes || null);
    })();
  }
  // The one-shot arm is finalised on every exit, so a build that fails or goes stale
  // fires nothing unless it handed the arm to the fire decision (`owner.handedOff`).
  async function buildOwned(opts) {
    if (!editable() || S.busy) {
      document.dispatchEvent(new CustomEvent("kscope:source-mapping-ready"));
      return;
    }
    // `busyToken`: the build-first chain's spinner on the verdict line.
    const owner = {
      shot: (opts && (AUTORUN_MODES.indexOf(opts.then) >= 0 || LiveParts.isChain(opts.then)))
        ? { mode: opts.then, docGen: S.DOC.selection, autoStep: opts.autoStep === true,
            steps: Array.isArray(opts.steps) && opts.steps.length ? opts.steps.slice() : null,
            // an agent's step keys beside the panel's (pairloop.js: the timeline that also times, ktime {time})
            stepLaunch: opts.stepLaunch && typeof opts.stepLaunch === "object" ? Object.assign({}, opts.stepLaunch) : null,
            afterRun: opts.afterRun,
            busyToken: opts.busyToken != null ? opts.busyToken : null,
            pressId: (opts.launch && opts.launch.cancel_id) || null } : null,
      kind: "build", startedAt: opts?.progressStartedAt ?? performance.now(), buildOnly: !!opts?.buildOnly,
      // an automatic build (idle, file watch, pair loop, a setting): its step needs only auto (liveedit.js armedNow)
      auto: !!opts?.fromAuto,
      // A cold launch owns its successful build, but a refused patch must retain
      // that launch for the separate Build anyway action.
      retryRun: opts?.retryRun || null,
      onSettled: opts?.onSettled,
      handedOff: false, document: S.DOC, selection: S.DOC.selection, clock: null,
      // what had answered the pin when the build started: adoptRefPin takes the reply's pin only if nothing has since
      refStamp: window.RefCompare && RefCompare.stamp ? RefCompare.stamp() : null,
      pending: true, target: null, accepted: null };
    S.DOC.operation = owner;
    const endResultWork = S.beginResultWork?.(owner);
    document.dispatchEvent(new CustomEvent("kscope:source-mapping-ready"));
    let r;
    try {
      r = await recompile(opts, owner);
      // `fires`: this build handed its arm and spinner to the fire decision; any other build fires nothing.
      return r && typeof r === "object"
        ? Object.assign({}, r, { fires: owner.handedOff && !!owner.shot }) : r;
    } finally {
      endResultWork?.();
      if (owner.preparationTick != null) stopTick(owner.preparationTick);
      owner.pending = false; owner.target = null; owner.accepted = null;
      if (!owner.handedOff) owner.onSettled?.();
      document.dispatchEvent(new CustomEvent("kscope:source-mapping-ready"));
      if (owner.clock != null) BuildProfile.finish(undefined, owner.clock);
      if (!owner.handedOff && owner.shot && owner.document.shot === owner.shot)
        owner.document.shot = null;
      // A build that hands nothing on ends its loop here; a hand-off ends it where its steps end.
      if (r !== undefined && !owner.handedOff && S.lh) {
        const rec = S.lh.open(r, owner);
        const ready = r && r.ready;
        // A build with __sass__ blocks is done when its patch lands; a refused patch fails the loop.
        if (ready && typeof ready.then === "function")
          ready.then((v) => {
            if (v === false && rec.build && owner.patchSuperseded) rec.build.stale = true;
            else if (v === false && rec.build) LiveParts.patchFailed(rec.build, owner.document.inlineError);
            S.lh.end(rec, null);
          }, () => { if (rec.build) { rec.build.ok = false; rec.build.patch = "the inline SASS step failed"; }
                     S.lh.end(rec, null); });
        else S.lh.end(rec, null);
      }
    }
  }
  // A slice build's end, whatever the exit: a pick that waited for its verdict opens (app.js endSliceBuild).
  async function recompile(opts, owner) {
    try { return await recompileOnce(opts, owner); }
    finally {
      if (owner && owner.sliceToken && !owner.sliceHeld && window.AppLive && AppLive.endSliceBuild)
        AppLive.endSliceBuild(owner.sliceToken);
    }
  }
  async function recompileOnce(opts, owner) {
    if (!editable() || S.busy) return;
    cancelAuto();
    if (!SrcView.isReady() || !S.DOC.file) return;
    // An auto recompile with waveform rows loaded chains a trace (the first trace is
    // always manual). `traceAfter` is runTrace's build-first hop.
    const chainTrace = !!(opts && opts.traceAfter) ||
      (!!(opts && opts.fromAuto) && !opts.buildOnly && autoTraces());
    let texts = editorTexts();
    if (!String(texts[S.DOC.paths[0]] || "").trim()) return;   // empty main: nothing to do
    // This accepted Build owns the next view, including capture repaints already waiting on a diff read.
    if (window.AppLive && AppLive.dropCaptureReveal) AppLive.dropCaptureReveal();
    S.DOC.shot = owner.shot;    // this build's arm; a build without one clears a stale one
    S.busy = true; S.dispatchSeq++; paintButtons();
    owner.clock = BuildProfile.start(owner.startedAt, {trigger: (opts && opts.trigger) ||
      (opts && opts.fromAuto
        ? (opts.note ? "auto build (setting changed)" : "auto build (idle)")
        : "source")}).id;
    owner.preparationTick = startTick("preparing build", "", null);
    if (owner) owner.seq = S.dispatchSeq;   // the loop record's build
    // A press of Build re-aims the launch pane at this document, which reads its plan again, and that plan may pin
    // the GPU the build targets (archTarget). A build sent before the read landed went to the picker's GPU, so it
    // waits for the read, PLAN_WAIT_MS at most. Compile only builds for its arch whatever the plan says.
    // Everything below reads the editor after the wait, so the build carries what is on screen then.
    const planRead = !(opts && opts.gpuType) && !(window.Boundary && Boundary.compileOnly && Boundary.compileOnly())
      && window.LaunchPanel && LaunchPanel.planRead ? LaunchPanel.planRead(S.DOC.name) : null;
    // After leaving Compile only with a cold GPU catalog, archTarget would otherwise reuse the old
    // compiler-only arch. The probe is already in flight. Give it time to resolve the selected GPU.
    const needsGpu = () => !opts?.gpuType && window.Boundary?.cudaOnlyReason?.(S.DOC.arch) &&
      !Boundary.compileOnly() && !Boundary.buildGpu(S.DOC.arch, S.DOC.name) &&
      !Boundary.ownKbox() && !Panes.preview();
    const catalogRead = needsGpu() && Boundary.pendingCatalog();
    if (planRead || catalogRead) {
      // no request exists to cancel yet: typing now rides in this build (liveedit.js cancelStaleAuto)
      S.busyAuto = false;
      const wait = (read, ms) => read && Promise.race([read.catch(() => {}), new Promise(res => setTimeout(res, ms))]);
      await Promise.all([wait(planRead, PLAN_WAIT_MS), wait(catalogRead, 30000)]);
      texts = editorTexts();
      if (!documentCurrent(owner) || !String(texts[S.DOC.paths[0]] || "").trim()) {
        S.busy = false; paintButtons();
        // a main emptied during the wait builds nothing, so the strip says what is on screen, not the last verdict
        if (documentCurrent(owner)) resetStatusToCurrent();
        return;
      }
    }
    if (needsGpu()) {
      S.busy = false; paintButtons();
      setStatus('<span class="badge bad">GPU unavailable</span> Choose a server GPU or Compile only, then press Build again.', "bad");
      S.DOC.statusKind = "bad";
      return;
    }
    // A new build supersedes any parked manual verification server-side.
    S.DOC.verify = null;
    // Any dispatch answers a pending SASS-input trigger, or a flags change double-compiled.
    cancelSassInput();
    // (go's add is never cancelled by typing: its saved build is adopted with the typing on top, below)
    S.busyAuto = !!(opts && opts.fromAuto) && !(opts && opts.add);
    S.staleCancelSent = false; S.busyAutoKeepsWorker = false;
    S.busyAutoName = S.busyAuto ? S.DOC.name : null;   // (NAME is final below before dispatch)
    // The panel's bag carries no target and no writes-as name, so a page without it sends the same body.
    S.DOC.name = sanitizeName(S.DOC.name);
    if (S.busyAuto) S.busyAutoName = S.DOC.name;       // the name this build actually uses
    // A project target builds through /api/project_build, which writes the edited files
    // back first (refusing on conflict). A rename forks a scratch artifact instead.
    let projCtx = null;
    if (window.KSubject && KSubject.current) {
      const scur = KSubject.current();
      if (scur.project && scur.project !== "scratch" && scur.target &&
          scur.file === S.DOC.file &&
          S.DOC.name === String(S.DOC.file).replace(/\.json$/, ""))
        projCtx = { pid: scur.project, tid: scur.target };
    }
    // Route outcomes by the originating file; snapFile is re-pointed once phase A
    // renders (a rename via #edName changes the artifact-of-record name).
    let snapFile = S.DOC.file;
    const fromFile = S.DOC.file;           // before phase A re-points snapFile
    // BASE is replaced wholesale on every setKernel, so this reference is stable across awaits.
    const snapMulti = S.DOC.multi, snapBase = S.DOC.base;
    S.DOC.firstPaint = null;
    S.DOC.verifiedAt = null;
    // The exact text this build belongs to: outcomes about it are checked against these at render time.
    const snapPaths = S.DOC.paths.slice();
    // The main texts are fixed now, before a compiler-card save or a project save can wait.
    owner.snapshot = { paths: snapPaths, texts };
    document.dispatchEvent(new CustomEvent("kscope:source-mapping-ready"));
    // A single-file doc whose artifact names no relpath cannot address the project
    // file, so it builds as a plain artifact rather than guess the filename.
    if (projCtx && !S.DOC.multi && !S.DOC.main) projCtx = null;
    // A project-only tab's edit saves through project_save before the build: the
    // build's write-back fails closed on files the last build never stamped a base for.
    const exDirty = dirtyExtras();
    if (exDirty.length && !projCtx) {
      // A renamed build forks a scratch artifact with no honest ride for a doc-only edit: refuse in words.
      S.busy = false; paintButtons();
      setStatus('<span class="badge bad">not saved</span> ' +
        esc(exDirty.join(", ")) + " is a project file outside this build " +
        "— its edits save only through the project's own build. Keep the " +
        "target's artifact name, or " +
        "revert the file", "bad");
      S.DOC.statusKind = "bad";
      return;
    }
    // The build compiles the saved record: a refused Compiler card edit would build the
    // old flags under the new ones on screen.
    const cpHeld = (window.CompilePane && CompilePane.pending)
      ? await CompilePane.pending(S.DOC.name) : null;
    // The await can outlive the document.
    if (S.DOC.selection !== owner.selection || S.DOC.file !== fromFile) {
      S.busy = false; paintButtons();
      return;
    }
    if (cpHeld) {
      S.busy = false; paintButtons();
      // chrome.js hoistActs moves the two links out of their own span.
      setStatus('<span class="badge bad">not built</span> <span title="A build would use the saved settings, not the ' +
        'ones on screen. The Compiler card says why.">Compiler settings refused</span>' +
        ' &middot; <a href="#" class="ed-fold-toggle ed-cp-fix" data-ks-act="cp-fix">fix them</a> &middot; ' +
        '<a href="#" class="ed-fold-toggle ed-cp-reset" data-ks-act="cp-reset" ' +
        'title="Put the card back to the saved settings">reset them</a>', "bad");
      S.DOC.statusKind = "card-refused";
      return;
    }
    if (exDirty.length && !(await saveExtraFiles(exDirty, opts && opts.launch))) {
      S.busy = false; paintButtons();
      return;                            // the refusal is already on screen
    }
    // Captured after the extras save, so the snapshot is what this build carries.
    const snapXTexts = Object.create(null);
    Object.keys(S.DOC.extras).forEach((xp) => {
      const t = SrcView.textOf(S.DOC.key(xp));
      snapXTexts[xp] = (t != null) ? t : S.DOC.extras[xp];
    });
    const snap = { paths: snapPaths, texts, xtexts: snapXTexts };
    owner.snapshot = snap;
    document.dispatchEvent(new CustomEvent("kscope:source-mapping-ready"));
    const buildStale = () => !documentCurrent(owner) || outcomeStale({ ...snap });
    // opts.add, {main, files}: files go's add builds into a kernel of its own (pairloop.js addFiles), so a build that
    // passes is their save; a project's files are saved by project_save instead. The serve saves that build whatever
    // the page does next, so the page adopts it whenever it still shows this document, typing or not: the store and
    // the page then hold the same files, and liveedit.js setKernel keeps the typing as the person's newer edit.
    const add = opts && opts.add && !projCtx ? opts.add : null;
    owner.add = add;
    let body, pfiles = null;
    if (projCtx) {
      pfiles = {};
      if (S.DOC.multi) S.DOC.paths.forEach(p => { pfiles[p] = texts[p]; });
      else pfiles[S.DOC.main] = texts[""];
      body = { id: projCtx.pid, target: projCtx.tid, files: pfiles,
               // The pane's own edit base, so the edit loop survives a failed build.
               base_sha256: await docBaseShas(pfiles, owner.document, snapMulti, snapBase) };
    } else if (S.DOC.multi || add) {
      // (`add`: go's add on a kernel of its own, pairloop.js addFiles; a one-file kernel's source goes by add.main)
      const files = {};
      S.DOC.paths.forEach(p => { files[p || add.main] = texts[p]; });
      body = { files: Object.assign(files, add && add.files), main: S.DOC.paths[0] || add.main, name: S.DOC.name };
    } else {
      body = { source: texts[""], name: S.DOC.name };
    }
    // The kernel this page opened must still exist, so a build from a tab left open on a kernel deleted elsewhere
    // refuses kernel_gone (livestatus.js). Only the person's Recreate press (`opts.recreate`) makes it again.
    // Null asks only that the kernel exists, so a build after another tab or an agent built it still wins as the
    // last writer: naming the version on screen refused it subject_moved, and every retry too, until a reload.
    if (!projCtx && fromFile && !(opts && opts.recreate) && String(fromFile).replace(/\.json$/, "") === body.name) {
      body.expect_version = null;
    }
    // Phase A's fast view may hold the function on screen alone, the rest following in a later write: on a
    // two-function megakernel that is half the reply to parse before the SASS paints (deliverPhaseA).
    const shownFn = window.AppLive && AppLive.func ? AppLive.func() : null;
    if (shownFn && !add) body.fast_function = shownFn;      // (go's add builds unphased, below: no fast view)
    if (!documentCurrent(owner)) {
      S.busy = false; paintButtons();
      return {ok: false, stale: true, error: "the document changed before the build request"};
    }
    // Ask for the artifact, index and fast view in the reply: the next acts would fetch them anyway.
    body.inline_artifact = true;
    // A fresh compile preempts the previous build's background split+verify (serve/__init__.py), except in project lanes.
    if (!projCtx) body.preempt = true;
    // Every branch keys off the reply, so an older server may ignore `phased`.
    const pred = predictPhased();
    // A megakernel opened one function at a time builds that way too: the reply is the function's slice, never the
    // whole artifact, and phase A carries the open sections of the function on screen alone (deliverPhaseA), so no
    // step parses the other functions; the whole views were ~85 MB of JSON per megakernel build.
    const slice = window.AppLive && AppLive.sliceBuild ? AppLive.sliceBuild() : null;
    if (slice) {
      body.inline_slice = slice;
      // one decision: the function the slice names is the one phase A shows
      if (body.fast_function) body.fast_function = slice.function;
      // from now on a pick of another function waits for this build (app_load.js sliceBuilding)
      owner.sliceToken = {};
      AppLive.beginSliceBuild(owner.sliceToken);
    }
    // go's add builds unphased: its files join the document only once the serve verified and saved the build, never
    // with a preview whose verification may still fail or be cancelled (pairloop.js addFiles)
    if (pred.phased && !add) {
      body.phased = true;
      // Computed from the live layout at request time: the pane can open or close between builds.
      body.need_ptx = ptxPaneVisible();
      if (body.inline_slice && body.fast_function === slice.function) body.fast_sections = slice.sections;
      // the SASS pane's column answers for the listing phase A shows, in its reply (serve/reply_columns.py)
      const cols = !projCtx && body.fast_function && AppLive.sassColumnsAsk ? AppLive.sassColumnsAsk() : null;
      if (cols && cols.function === body.fast_function) body.columns = cols;
    }
    // No nvcc_flags field: it would outrank the build record in every op table
    // (studio/kernelscope/docs/LAUNCH_SETTINGS.md).
    const vscope = verifyScope();
    if (vscope) {
      // Project route: the split config is doc truth the server owns.
      if (projCtx) body.verify_kernels = vscope;
      else body.split = Object.assign(body.split || {}, { verify_kernels: vscope });
    }
    // The armed run rides the request as `early_run`: the serve launches the cubin the
    // moment it compiles instead of after the first paint (serve/early_run.py). A project build or a source with
    // __sass__ blocks sends its run after the reply instead, and says so with `run_follows` (runFollows), so a serve
    // with KSCOPE_RUN_PREBOOT on can start that run's GPU while it compiles (serve/run_preboot.py).
    let earlyGpuPicked = false;
    // With Your Modal GPU on, a recompile is never stamped, so an early run it carried would go to the Included GPU;
    // the run goes after the reply instead, as a stamped sassrun (kboxlink.js), and the serve boots nothing for it.
    const ownGpu = !!(window.KboxLink && KboxLink.view && KboxLink.view().on);
    if (!ownGpu) {
      const em = armedNow();
      const ev = em === "time" ? "run" : em;
      try {
        if (ev === "run" && Panes.execAvailable(S.API) && !(Panes.cpuOnly && Panes.cpuOnly(S.API)) &&
            window.SassEdit && SassEdit.runRequestBody &&
            window.LaunchPanel && LaunchPanel.paramsOf &&
            !(LaunchPanel.blocked && LaunchPanel.blocked("run"))) {
          const lp = earlyLaunch(owner, em);
          earlyGpuPicked = !!(lp && (lp.gpu || lp.gpuHeld));
          const eb = SassEdit.runRequestBody({ launch: lp, phase_a: true }, { name: S.DOC.name, top: null });
          delete eb.name; delete eb.phase_a;
          // a Run that compares runs once the build lands, never early and alone (earlyPlain)
          if (!projCtx && SrcView.getText().indexOf("__sass__") < 0) { if (earlyPlain(owner, em)) body.early_run = eb; }
          else body.run_follows = runFollows(eb, lp);
        }
      } catch (e) { /* the run then fires after the reply */ }
    }
    // `opts.gpuType`: a build aimed at one GPU (boundary.js "Rebuild for <arch>").
    Object.assign(body, (opts && opts.gpuType) ? { gpu_type: opts.gpuType } : archTarget());
    // The early run launches the cubin this build makes, so it runs where the build targets. Its body took the GPU
    // from the old cubin's arch, and an sm_89 build for auto (L4) would go to an H100 that cannot load it.
    // A GPU the launch panel picked, or the kernel's record holds, stays. The run after the reply goes the same way
    // (deliverPhaseA `pressed`), so `run_follows` names the same GPU.
    const armedRun = body.early_run || body.run_follows;
    if (armedRun && !earlyGpuPicked) {
      if (body.gpu_type) armedRun.gpu_type = body.gpu_type;
      else delete armedRun.gpu_type;
    }
    // the person's Split mode, without the keys only a proven split build reads when it is quick or off
    splitModeBody(body);
    // A cancel stops a phased recompile at a checkpoint and keeps its worker (serve/op_stop.py). A project build,
    // or a stop that comes while the early run is on the GPU, kills the worker instead (liveedit.js cancelStaleAuto).
    S.busyAutoKeepsWorker = S.busyAuto && !projCtx && !!body.phased && !body.early_run;
    // and what this document's next automatic build's default delay goes by (liveedit.js autoDelayMs)
    if (S.busyAuto) S.DOC.autoKeepsWorker = S.busyAutoKeepsWorker;
    // Adopted only on success, or a failed build would read as "SASS unchanged".
    const snapArch = resolveTargetArch(body);
    const t0 = performance.now();
    // The operation clock also includes preparation before the compile request.
    // A launch-owned build already named its trigger at the click.
    // Registered as the server reads the request (lanes.pending), so the strip finds our request; popped at the transport.
    const reqId = newReqId();
    body.req_id = reqId;
    // The press's id, from this call's own bag only: paramsOf never carries one.
    Panes.withCancelId(body, opts && opts.launch);
    // `opts.note`: why an automatic dispatch fired, shown before the tick.
    startTick(body.verify === "off" || body.verify === "quick" ? "compiling" : "compiling + verifying", (opts && opts.note) || "", S.DOC.name,
              projCtx ? "project:" + projCtx.pid : null,
              projCtx ? "project_build" : "recompile", reqId);
    let resp, p = null, status = 0;
    refSending(owner);
    try {
      resp = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)(projCtx ? "api/project_build" : "api/recompile", {
        method: "POST", headers: { "Content-Type": "application/json", ...stepNoted() },
        body: JSON.stringify(body) });
      p = await resp.json();
      status = resp.status;
      if (resp.ok) noted(projCtx ? "project_build" : "recompile", p);
      if (p && typeof p === "object") p.e2e_clock = owner.clock;
    } catch (e) {
      // A reply that is not JSON still came from a server, so it is that server's failure (or a malformed 200): only
      // a proxy's 502 or 503 says the serve itself is gone. Its code stays out of `status`, because renderOpError
      // reads a 409 as a busy kernel, and only a reply the serve wrote says that.
      if (resp && resp.status !== 502 && resp.status !== 503) {
        p = resp.ok ? null : { ok: false, stage: "error", error: "the server answered HTTP " + resp.status,
                               e2e_clock: owner.clock };
        // a 504 says a gateway timed out whatever its body, so it keeps its timeout words
        if (resp.status === 504) status = 504;
      } else {
        stopTick(); S.busy = false;
        finishOp(owner, { kind: "unreachable" });
        return { ok: false, error: "server unreachable", stale: buildStale() };
      }
    }
    stopTick();
    if (!p || typeof p !== "object") {
      S.busy = false; finishOp(owner, { kind: "malformed" });
      return { ok: false, error: "malformed build response", stale: buildStale() };
    }
    // The doc took these bytes, build outcome aside; a conflict reply carries no write_back.
    if (pfiles && p.write_back && typeof p.write_back === "object")
      adoptDocBase(pfiles, p.write_back, owner.document, snapMulti);
    if (!p.ok) {
      S.busy = false; finishOp(owner, { kind: "error", status, p, ...snap });
      return Object.assign({}, p, { stale: buildStale() });
    }
    // Tell the project pane before any away or stale exit; a phased reply waits for the
    // upgrade, since project_entries is refused (409 upgrade_pending) until then.
    const projEvt = !projCtx ? null : (pp) => {
      try {
        document.dispatchEvent(new CustomEvent("kscope:project-built", {
          detail: { project: projCtx.pid, target: projCtx.tid,
                    name: (pp && pp.name) || p.name || null,
                    revision: (pp && pp.revision) || p.revision || null,
                    write_back: p.write_back || null } }));
      } catch (e) { /* a listener threw; not this pane's business */ }
    };
    if (projEvt && p.stage !== "phase_a" && p.phase !== "unsplit")
      projEvt(p);
    // Finish the two-phase flow first: the exits below are terminal and would leave the
    // server's upgrade gate up.
    let earlyRunP = null;    // resolves true iff the compile-done armed run ran
    let judged = null;       // judgeEarlyRun's answer once that run and this build's verdict are both in
    let earlyViewRendered = false;   // the early view is what the panes show
    if (p.stage === "phase_a" || p.phase === "unsplit") {
      // It compiled: the error goes before the compile-done run asks LaunchPanel.blocked.
      if (documentCurrent(owner) && S.DOC.compileError?.file === snapFile &&
          !(S.DOC.compileError.kind === "inline-sass" && inlineSassBlocks(p))) setCompileErr(null);
      let up;
      try {
        up = await deliverPhaseA(p, owner, { t0, body, ...snap });
      } catch (e) {
        // An escape here is unforeseen; `busy` gates the whole edit loop, so always release it.
        stopTick(); S.busy = false;
        finishOp(owner, { kind: "malformed" });
        return { ok: false, error: "malformed build upgrade response", stale: buildStale() };
      }
      if (up.p && typeof up.p === "object") up.p.e2e_clock = owner.clock;
      stopTick();
      // Re-key to the identity the fast view was painted under, never the current file.
      if (up.renderedFile) {
        snapFile = up.renderedFile;
        // Manual verify returns below before the clean-outcome notice.
        noteFork(fromFile, up.renderedFile);
      }
      if (up.manual) {
        // Manual verify: phase A is the outcome; nothing claims to be verified.
        S.busy = false; paintButtons();
        // the early captures of this source before it are earlier builds'; its own waits for its proof (verifyNow)
        settleEarly(owner, null, (up.p || p).name);
        if (!documentCurrent(owner)) {
          finishOp(owner, { kind: "manual", p: up.p, ...snap });
          return {...up.p, stale: true};
        }
        computeDirty();
        if (projEvt) projEvt(up.p);
        // Manual mode defers the proof, never the patch: a later run must not measure the
        // marker loops.
        const mp = up.p || p;
        adoptRefPin(mp, owner);
        const ready = S.DOC.selection === owner.selection && inlineSassBlocks(mp)
          ? inlineSassPatch(mp, owner.selection, armedNow())
              .catch((e) => { console.error("inline-SASS chain", e); return false; }) : null;
        // Deferred proof does not permit running the unpatched marker twin.
        const am = armedNow();
        if (AUTORUN_MODES.indexOf(am) >= 0 || LiveParts.isChain(am)) {
          owner.handedOff = true;
          owner.loop = S.lh ? S.lh.open(mp, owner) : null;
          afterInlineSass(ready, owner.selection, owner.document.file, am, (patched) => {
            if (!documentCurrent(owner)) T.dropArm(owner.shot, am, DOC_CHANGED, owner.loop, owner);
            else fireAfterPatch(owner, am, patched, up.earlyRunP, true);
          }, (why) => T.dropArm(owner.shot, am, why, owner.loop, owner));
        }
        return Object.assign({}, mp, { ready, stale: buildStale(), isCurrent: () => !buildStale() });
      }
      if (!up.p || typeof up.p !== "object") {
        S.busy = false; finishOp(owner, { kind: "unreachable" });
        return { ok: false, error: "build upgrade server unreachable", stale: buildStale() };
      }
      if (!up.p.ok) {
        S.busy = false;
        finishOp(owner, { kind: "error", status: up.status, p: up.p, ...snap });
        return Object.assign({}, up.p, { stale: buildStale() });
      }
      p = up.p;
      if (projEvt) projEvt(p);
      earlyRunP = up.earlyRunP || null;
      // settled before any away or stale exit: the version landed whatever this page then shows
      judged = settleEarly(owner, p, p.name);
      earlyViewRendered = !!up.rendered;
      // This build's own times live on its own document: an away result never takes the shown kernel's. Its first
      // paint stays true after a switch, so an away result rendered on the return still reports it.
      const doc = owner.document;
      if (up.rendered && doc && doc.firstPaint != null) p.edit_to_first_paint_ms = doc.firstPaint;
      // A pushed verdict keeps its own time whenever it came in for this document, first view rendered or not, so
      // renderRecompiled never moves its mark to the end.
      if (doc && doc.verifiedAt != null && documentCurrent(owner)) p.edit_to_verified_ms = doc.verifiedAt;
    }
    // a build with no phase A landed too: the early captures of this source before it are earlier builds'
    else settleEarly(owner, p, p.name);
    // What a full build costs, recorded before any away or stale exit: the measurement is true regardless.
    rcRemember(p.name, p.elapsed_ms);
    // Before any exit too: the server artifact changed regardless of what renders.
    S.sassArchSnap = snapArch;
    // Switched away while it ran: no reload (it would yank the pane back); stash the
    // verdict. busy releases first, so a hung index fetch never wedges the edit loop.
    if (!documentCurrent(owner)) {
      recompiled.add(p.name);
      S.busy = false; paintButtons();
      finishOp(owner, { kind: "ok", p, ...snap });   // don't strand the compile tick over the new kernel
      if (window.AppLive) {
        try { Promise.resolve(AppLive.refreshIndex(p.index, p.version_row, undefined, p.artifact)).catch(() => { /* picker keeps its options */ }); }
        catch (e) { /* picker keeps its options */ }
      }
      return Object.assign({}, p, { stale: true });
    }
    if (!(S.DOC.compileError?.kind === "inline-sass" && inlineSassBlocks(p))) {
      SrcView.setMarkers(null);
      setCompileErr(null);
    }
    recompiled.add(p.name);
    // Re-edited during the compile: the proof is for the earlier text. No pill, no reload (go's add reloads, above).
    const staleWhy1 = outcomeStaleWhy({ ...snap });
    if (staleWhy1 && !add) {
      S.busy = false; paintButtons(); computeDirty();
      if (window.AppLive) {
        try { Promise.resolve(AppLive.refreshIndex(p.index, p.version_row, undefined, p.artifact)).catch(() => { /* */ }); }
        catch (e) { /* */ }
      }
      renderStaleOutcome({ kind: "ok", p }, false, staleWhy1);
      return Object.assign({}, p, { stale: true });
    }
    // The patch request leaves now, so the serve patches while the panes below reload; the patch step collects its
    // reply, and a build whose step does not run settles it (liveinline.js patchAhead, settlePatchAhead).
    if (S.DOC.selection === owner.selection && inlineSassBlocks(p)) T.patchAhead?.(p, owner.selection);
    const settleAhead = () => { if (T.settlePatchAhead) T.settlePatchAhead(p).catch(() => { /* history keeps its view */ }); };
    // app.js keeps the selected function, file tab and pins where they still exist.
    const panesTick = startTick("compiling panes", "", p.name || S.DOC.name);
    let reloadErr = null;
    const endPanes = BuildProfile.begin("compiled artifact and picker", owner.clock);
    let loaded;
    try {
      if (window.AppLive) {
        // Each guard falls back to the fetch.
        await AppLive.refreshIndex(p.index, p.version_row, undefined, p.artifact);
        // The user may have switched documents during the picker refresh.
        if (S.DOC.selection !== owner.selection || S.DOC.file !== snapFile) {
          S.busy = false;
          finishOp(owner, { kind: "ok", p, ...snap });
          settleAhead();
          return Object.assign({}, p, { stale: true });
        }
        const loadOptions = artifactLoadOptions(owner, p.artifact);
        const inline = inlineArtifactOk(p.artifact_json) ? p.artifact_json : undefined;
        // slice mode: the verified function's slice (or, when the serve could not cut it, the open path's read)
        if (body.inline_slice && (p.artifact_slice || p.artifact_slice_error) &&
            typeof AppLive.adoptSlice === "function")
          loaded = await AppLive.adoptSlice(p.artifact, inlineArtifactOk(p.artifact_slice) ? p.artifact_slice : null,
                                   loadOptions, p.panes_unchanged === true && earlyViewRendered, p.artifact_slice_error);
        // The serve found the verified panes equal to the early view: only the verdict is new.
        else if (p.panes_unchanged === true && earlyViewRendered &&
            typeof AppLive.adoptVerdict === "function")
          loaded = await AppLive.adoptVerdict(p.artifact, inline, loadOptions, p.panes_unchanged_view, p.cubin_sha256);
        else
          loaded = await AppLive.reloadKernel(p.artifact, inline, loadOptions);
      }
    } catch (e) { reloadErr = e; }   // recompile succeeded; the VIEW refresh did not
    finally { endPanes(); stopTick(panesTick); }
    // go's add: the document holds the files the build read now, so the build is judged on them, each with the text it
    // was sent (a one-file document's by its main file's name), and `adopted` tells pairloop.js the page holds them
    // (a load that a newer navigation superseded answers false: the page does not hold the build then)
    if (add && !reloadErr && loaded !== false && documentCurrent(owner)) {
      if (snap.paths.join("\0") !== S.DOC.paths.join("\0")) {
        snap.paths = S.DOC.paths.slice();
        snap.texts = Object.fromEntries(S.DOC.paths.map(f => [f, body.files[f || add.main]]));
      }
      p.adopted = true;
    }
    let cleanOk = false, staleWhy2 = null;
    if (reloadErr) renderReloadFailed(p, reloadErr);
    // Typed during the refresh: the reload was legitimate, the verdict is for the earlier text.
    else if ((staleWhy2 = outcomeStaleWhy({ ...snap })))
      renderStaleOutcome({ kind: "ok", p }, false, staleWhy2);
    else {
      // From the operation's start, as its footer clock counts, so the build's one number is that clock's last
      // reading; t0 comes after the plan read and the press.
      renderRecompiled(p, Math.round(performance.now() - owner.startedAt), {hold: !!inlineSassBlocks(p)}); cleanOk = true;
      noteFork(fromFile, p.artifact);
    }
    S.busy = false; paintButtons(); computeDirty();
    // A build with __sass__ blocks patches first and the armed legs wait for it: a run
    // must measure the patched cubin.
    const _blocksNow = inlineSassBlocks(p);
    adoptRefPin(p, owner);
    const inlineSassP = (cleanOk && S.DOC.selection === owner.selection &&
                         _blocksNow)
      ? inlineSassPatch(p, owner.selection, armedNow() || (chainTrace ? "trace" : null))
          .catch((e) => { console.error("inline-SASS chain", e); return false; })
      : null;
    if (!inlineSassP) settleAhead();
    document.dispatchEvent(new CustomEvent("kscope:source-mapping-ready"));
    // Blocks removed: the previous patch's report card and ledger describe a cubin that is gone.
    if (cleanOk && S.DOC.selection === owner.selection && !_blocksNow &&
        window.OutputPane && OutputPane.clearInlineSass) {
      try { OutputPane.clearInlineSass(sanitizeName((p && p.name) || S.DOC.name)); }
      catch (e) { /* the card is cosmetic; the build outcome stands */ }
    }
    if (cleanOk && S.DOC.selection === owner.selection) {
      const autoRun = armedNow();
      if (AUTORUN_MODES.indexOf(autoRun) >= 0 || LiveParts.isChain(autoRun)) {
        owner.handedOff = true;             // the fire decision owns the arm now
        owner.loop = S.lh ? S.lh.open(p, owner) : null;
        const drop = (why) => T.dropArm(owner.shot, autoRun, why, owner.loop, owner);
        afterInlineSass(inlineSassP, owner.selection, owner.document.file, autoRun,
                        (patched) => fireAfterPatch(owner, autoRun, patched, earlyRunP, false, judged), drop);
      } else if (chainTrace && (opts?.traceAfter || (S.auto && !T.sharedNow?.()))) {
        // the waveform's chained trace is an automatic step too: auto turned off meanwhile drops it
        afterInlineSass(inlineSassP, owner.selection, owner.document.file, null, () => {
          // With the panel's bag and refusals: an absent `input` means inherit, so a
          // half-filled "from h5 file" pick would run the remembered fill.
          const blocked = (window.LaunchPanel && LaunchPanel.blocked)
            ? LaunchPanel.blocked("trace") : null;
          if (blocked) {
            setStatus('<span class="badge warn">auto-trace skipped</span> ' +
                      'needs ' + esc(blocked), "warn");
            S.DOC.statusKind = "warn";
          } else {
            // fromChain: this build answered the dirty source, so the trace must not bounce into another build.
            const tL = (window.LaunchPanel && LaunchPanel.paramsOf)
              ? LaunchPanel.paramsOf("trace") : null;
            if (tL && owner.shot && owner.shot.pressId)
              tL.cancel_id = owner.shot.pressId;
            T.runTrace(tL ? { launch: tL, fromChain: true } : { fromChain: true });
          }
        }, (why) => T.endChain(owner.shot, "trace", why, owner));
      }
    }
    // The caller may wait to run this build: keep the patch prerequisite and ownership with the payload.
    return Object.assign({}, p, { ready: inlineSassP, isCurrent: () => !buildStale(),
      stale: !cleanOk || S.DOC.selection !== owner.selection });
  }
  return { applyOutcome, documentCurrent, artifactLoadOptions, finishOp, holdsAutoFailure, rcHistory, rcRemember,
    predictPhased, ptxPaneVisible, inlineArtifactOk, phaseABanner, renderPhaseA, deliverPhaseA,
    buildOwned, recompile, judgeEarlyRun, settleEarly };
};
