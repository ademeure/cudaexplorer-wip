"use strict";
// Live edit's inline-SASS loop: the SASS-input triggers and the patch run that
// applies an __sass__ edit (liveedit.js assembles the parts).
globalThis.LiveParts = globalThis.LiveParts || {};
LiveParts.inline = function (S, T) {
  const { AUTORUN_MODES, armedNow, autoBag, buildArchNow, buildSummary, editable, esc,
    paintMode, resetStatusToCurrent, sanitizeName, setStatus, setStatusBody, startTick,
    stopTick, tickOwned, setBuildStatus } = T;

  function fireSassInput() {
    S.sassInpTimer = null;
    if (!S.sassInpPend) return;
    if (!S.auto || !editable() || !S.DOC.file) { S.sassInpPend = null; return; }
    // a build in flight, or the rebuild the file watch holds for its end (it carries a trigger's steps): the delay
    // has passed, so go the moment it ends, checked each frame, never a whole further delay later
    if (S.busy || (window.FileWatch && FileWatch.queued && FileWatch.queued())) {
      S.sassInpTimer = setTimeout(fireSassInput, T.AUTO_RECHECK_MS);
      return;
    }
    const p = S.sassInpPend;
    S.sassInpPend = null;
    const label = p.label || "a build input";
    const cur = buildArchNow();
    const archChanged = S.sassArchSnap == null || cur !== S.sassArchSnap;
    // Dirty text rides along: one pass compiles the new text and inputs, and its landing fires the armed leg.
    if (p.always || S.DOC.dirty || archChanged) {
      T.buildOwned({ fromAuto: true, launch: autoBag(),
                  note: '<span class="badge">' + esc(label) + '</span> ' +
                    (archChanged && !p.always
                      ? 'changes the compile target to <b>' +
                        esc(cur || "server default") + '</b> — '
                      : 'changed — ') });
      return;
    }
    if (!p.runOnSame) return;  // e.g. a target pick that resolves identically
    // Same arch, same SASS: re-fire the run leg on the new GPU, in words. The switch is an automatic trigger, so its
    // step is an automatic build's, whatever started the last build (fireArmed's `auto` carries it to the rechecks).
    const mode = armedNow(true);
    const head = '<span class="badge">' + esc(label) + '</span> same arch ' +
      '(<b>' + esc(cur || "?") + '</b>) — SASS unchanged; ';
    // A plan that pins its own GPU makes a default-GPU switch change nothing for its
    // runs; re-firing would re-bill the same GPU. paramsOf throws on a refused
    // setting: that is a skip in words too.
    const HELD = 'the launch plan pins its own GPU — runs keep landing ' +
      'there, so nothing re-fires';
    const planStops = (v, what) => {
      if (!(window.LaunchPanel && LaunchPanel.paramsOf)) return false;
      let held;
      try { held = !!((LaunchPanel.paramsOf(v) || {}).gpuHeld); } catch (e) {
        setStatus('<span class="badge warn">auto ' + esc(what) + ' skipped</span> ' +
                  esc(e.message || String(e)), "warn");
        S.DOC.statusKind = "warn";
        return true;
      }
      if (!held) return false;
      setStatus(head + HELD, "warn");
      S.DOC.statusKind = "warn";
      return true;
    };
    if (AUTORUN_MODES.indexOf(mode) >= 0) {
      const verb = mode === "time" ? "run" : mode;
      if (planStops(verb, mode)) return;
      setStatus(head + 're-running <b>auto ' + esc(mode) + '</b> on it');
      S.DOC.statusKind = "idle";
      T.fireArmed(mode, null, null, performance.now(), true);
    } else if (T.autoTraces()) {
      if (planStops("trace", "trace")) return;
      const blocked = (window.LaunchPanel && LaunchPanel.blocked)
        ? LaunchPanel.blocked("trace") : null;
      if (blocked) {
        setStatus('<span class="badge warn">auto-trace skipped</span> needs ' +
                  esc(blocked), "warn");
        S.DOC.statusKind = "warn";
      } else {
        setStatus(head + 're-tracing the waveform on it');
        S.DOC.statusKind = "idle";
        T.runTrace((window.LaunchPanel && LaunchPanel.paramsOf)
          ? { launch: LaunchPanel.paramsOf("trace") } : undefined);
      }
    }
  }
  // serve/__init__.py _run_op answers 409 {stage: "cancelled"}.
  function isCancelled(r) {
    return !!(r && typeof r === "object" && r.ok !== true &&
              String(r.stage || "") === "cancelled");
  }
  function inlineSassBlocks(p) {
    // A phase-A reply says it on its own, a slice the serve could not cut (fast_slice_error) included.
    // That count is the prepass's, the one the serve's carried GPU boot follows (run_preboot._sass_blocks),
    // so it wins over a view's.
    let b = (p && p.inline_sass_blocks !== undefined) ? { blocks: p.inline_sass_blocks } : null;
    if (!b && p) b = p.inline_sass;
    if (!b && p && p.fast_view) b = p.fast_view.inline_sass;
    if (!b && p && p.fast_slice) b = p.fast_slice.inline_sass;     // slice mode's phase-A view
    if (!b || typeof b !== "object") return 0;
    const n = Number(b.blocks);
    return (isFinite(n) && n > 0) ? n : 0;
  }
  // The contract default is `exact`; an older page without the row falls back to it.
  function inlineSassSbScope() {
    try {
      return window.KSettings
        ? KSettings.get("edit.inlineSassSbScope") : "block";
    } catch (e) { return "block"; }
  }
  function inlineSassOnPressure() {
    try {
      return window.KSettings
        ? KSettings.get("edit.inlineSassOnPressure") : "auto";
    } catch (e) { return "auto"; }
  }
  // A predicate cannot be bound as out/inout, so refusing would have no fix to offer: warn.
  function inlineSassPredLiveOut() {
    try {
      return (window.KSettings && KSettings.get)
        ? KSettings.get("edit.inlineSassPredLiveOut") : "warn";
    } catch (e) { return "warn"; }
  }
  // docs/INLINE_SASS.md §20: true sends `force: true` on every patch request.
  function inlineSassForceSetting() {
    try {
      return !!((window.KSettings && KSettings.get)
        ? KSettings.get("edit.inlineSassForce") : false);
    } catch (e) { return false; }
  }
  // The serve resolves the preset (a block's sched(...), else its sched_default, KG_SCHED_DEFAULT or default), so the
  // request names none; this is the serve's own answer for the running label, "" before settings load.
  function inlineSassMode() {
    try {
      const eff = (window.KSettings && KSettings.server && KSettings.server.last()
                   && KSettings.server.last().sched_default_effective) || {};
      return String(eff.preset || (window.KSettings ? KSettings.get("edit.schedPreset") : "") || "");
    } catch (e) { return ""; }
  }
  // A refusal announces ok:false too: a stale register claim must disappear.
  function announceInlineSass(name, file, payload) {
    try {
      document.dispatchEvent(new CustomEvent("kscope:inline-sass", {
        detail: { name: name, file: file,
                  ok: !!(payload && payload.ok === true),
                  payload: payload || null } }));
    } catch (e) { /* a listener threw; not this pane's business */ }
  }
  // While the patch window is open the cubin still holds marker loops, so the SASS
  // pane veils them (app.js applyPrePatchVeil). Every exit closes the window.
  function announceInlineSassPhase(phase, name, file, blocks, startedAt) {
    try {
      document.dispatchEvent(new CustomEvent("kscope:inline-sass-patching", {
        detail: { phase: phase, name: name, file: file, blocks: blocks, startedAt } }));
    } catch (e) { /* a listener threw; not this pane's business */ }
  }
  // The patch request's body, as inlineSassPatchRun sends it and patchAhead sends it early.
  function patchBody({ p, name, inOp, armedFn, pressId, force, sbScope, onPressure, predLiveOut }) {
    return { name: name,
             // The state the build `p` left, which a patch landing after an Undo no longer is, so the serve refuses
             // it. A manual-verify build's names the state its landing will make.
             expect: p?.working,
             // The final status strip needs the verdict on these bytes.
             // A build without an armed run has no later result to replace it.
             verify: inOp ? "parallel" : "inline",
             ...(pressId ? { cancel_id: pressId } : {}),
             sb_scope: sbScope,
             ...(onPressure !== "auto" ? { on_pressure: onPressure } : {}),
             ...(predLiveOut !== "warn" ? { pred_live_out: predLiveOut } : {}),
             ...(force ? { force: force } : {}),
             // an armed build patches the kernel its Run will launch, riding or not
             ...(inOp ? { function: inOp.fn, run: inOp.params }
                 : armedFn ? { function: armedFn } : {}) };
  }
  // A build's patch request sent the moment its reply is known good (livebuild.js recompileOnce), so the serve
  // patches while the page reloads the kernel's panes, about 60 ms of rendering before inlineSassPatchRun sends.
  // inlineSassPatchRun collects its reply when it sends the very same body for the very same build reply; any other
  // request sends its own. Only a patch that sends nothing but these fields goes ahead: no forced retry and no run
  // riding it (the serve's run_parallel). When the page wants this source's reference, it asks for it once the panes
  // have reloaded (livebuild.js adoptRefPin), while this patch is on the serve: the twin builds on its own lane beside
  // it (serve/lanes.py). The caller sends it only while the text is still what was built (outcomeStaleWhy), the
  // patch step's own test: S.DOC.dirty still compares with the old base until the reload. Nothing is cancelled: when
  // the patch step does not run after all (typed, switched documents or failed to reload meanwhile), settlePatchAhead
  // tells the page's history of the patch the serve applied.
  let PATCH_AHEAD = null;
  // the page lets go of the patch sent ahead: taken by the patch step, settled, or replaced by a newer one
  function dropAhead() {
    const a = PATCH_AHEAD;
    PATCH_AHEAD = null;
    if (a) a.letGo();
  }
  function patchAhead(p, gen) {
    dropAhead();
    try {
      const cap = S.API && S.API.inline_sass;
      const armedMode = typeof armedNow === "function" ? armedNow() : "";
      const armedRun = armedMode === "run" || armedMode === "time";
      // a run rides the patch only when one is armed and the serve takes it (inlineSassRunBag)
      if (!p || typeof p !== "object" || !inlineSassBlocks(p) || !cap || cap.available === false ||
          (armedRun && cap.run_parallel === true) || S.DOC.selection !== gen ||
          (typeof S.inlineSassForce !== "undefined" && S.inlineSassForce)) return false;
      const name = sanitizeName(p.name || S.DOC.name);
      const armedFn = armedRun ? (document.getElementById("func")?.value || null) : null;
      const pressId = S.DOC.shot?.docGen === gen ? S.DOC.shot.pressId : null;
      const force = typeof inlineSassForceSetting === "function" && inlineSassForceSetting();
      const body = JSON.stringify(patchBody({ p, name, inOp: null, armedFn, pressId, force, sbScope: inlineSassSbScope(),
        onPressure: inlineSassOnPressure(), predLiveOut: inlineSassPredLiveOut() }));
      const resp = (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/inline_sass", {
        method: "POST", headers: { "Content-Type": "application/json" }, body });
      resp.catch(() => { /* the collector sees the failure, or nobody does */ });
      PATCH_AHEAD = { p, body, resp, doc: S.DOC, name, gen, letGo: patchOutAhead(name, resp) };
      return true;
    } catch (e) { dropAhead(); return false; }
  }
  // Every inline SASS patch the serve holds or the page still takes in, by kernel, each with an id of its own: a patch
  // step from its start to its end, and a patch sent ahead until its reply is in and the page let go of it. The save
  // line waits for its own kernel's patch (outputpane_insass.js deferForPatch), for a while from the patch's start.
  const PATCHES_OUT = new Map();
  let PATCH_IDS = 0;
  function patchOutBegin(name) {
    const id = ++PATCH_IDS;
    PATCHES_OUT.set(id, { name, at: performance.now() });
    return id;
  }
  const patchOutEnd = (id) => { PATCHES_OUT.delete(id); };
  // A patch sent ahead stays out until the patch step takes it, whose own entry began before (inlineSassPatch), even
  // when its reply lands while the panes still reload: otherwise the save line asked in that gap, for the body
  // without the patch, and its ask took the kernel's lane just ahead of the armed Run. The function
  // returned lets go of it, once. A throw between the send and the take (a bug elsewhere) leaves it out until the next
  // patch goes ahead, and the save line's own wait bounds what that costs (outputpane_insass.js deferForPatch).
  function patchOutAhead(name, resp) {
    const id = patchOutBegin(name);
    let holds = 2;
    const release = () => { if (--holds === 0) patchOutEnd(id); };
    resp.then(release, release);
    let held = true;
    return () => { if (held) { held = false; release(); } };
  }
  // the newest patch out for the kernel ``name`` that began less than ``withinMs`` ago (its id), or 0
  function patchOutFor(name, withinMs = Infinity) {
    const want = sanitizeName(name || ""), since = performance.now() - withinMs;
    let out = 0;
    for (const [id, e] of PATCHES_OUT) if (e.name === want && e.at > since && id > out) out = id;
    return out;
  }
  function takePatchAhead(p, body) {
    const a = PATCH_AHEAD;
    dropAhead();
    return a && a.p === p && a.body === body ? a.resp : null;
  }
  // The build's patch step will not run, but its patch went ahead and lands on the serve: the page's history hears of
  // it as inlineSassPatchRun's superseded tells it of a patch whose keystroke came just after the request left. That
  // holds while the document, its operation and the history are the ones on screen now, the history is the patched
  // kernel's (a fork's reload moves the file to it, a failed reload leaves the old kernel's history up), and no newer
  // patch began. Until its reply lands it counts as inline SASS in flight, so an Undo or a SASS edit waits for it.
  async function settlePatchAhead(p) {
    const a = PATCH_AHEAD;
    if (!a || a.p !== p) return false;
    dropAhead();
    // another document is up: its history is not this patch's, and its Undo must not wait for it
    if (S.DOC !== a.doc) return false;
    const op = a.doc.operation, mine = S.inlineSassGen;
    const hist = window.SassEdit?.historyGeneration?.() ?? null;
    S.inlineSassInFlight += 1;
    if (typeof KBusy !== "undefined") T.busySync();
    try {
      let r = null;
      try { r = await (await a.resp).json(); } catch (e) { return false; }
      if (r?.ok !== true || hist === null || S.DOC !== a.doc || S.DOC.selection !== a.gen || a.doc.operation !== op ||
          S.inlineSassGen !== mine || window.SassEdit?.subject?.().name !== a.name ||
          window.SassEdit?.historyGeneration?.() !== hist) return false;
      try { window.SassEdit?.historyChanged?.(r); } catch (e) { /* history keeps its view */ }
      window.LiveEdit?.clearInlineError?.();
      return true;
    } finally {
      S.inlineSassInFlight -= 1;
      if (typeof KBusy !== "undefined") T.busySync();   // the page's busy chip: the settle is over
    }
  }
  // True when the cubin on record now holds the blocks, so the run leg may fire.
  async function inlineSassPatch(p, gen, mode) {
    const name0 = sanitizeName((p && p.name) || S.DOC.name);
    const file0 = S.DOC.file, blocks0 = inlineSassBlocks(p);
    const started = S.inlineSassGen + 1;      // the id inlineSassPatchRun takes
    const endResultWork = S.beginResultWork?.();
    announceInlineSassPhase("start", name0, file0, blocks0, S.DOC.operation?.startedAt ?? performance.now());
    S.inlineSassInFlight++;
    const outId = patchOutBegin(name0);
    try { return await inlineSassPatchRun(p, gen, mode); }
    finally {
      patchOutEnd(outId);
      endResultWork?.();
      S.inlineSassInFlight--;
      if (typeof KBusy !== "undefined") T.busySync();   // the page's busy chip: the patch is over
      // A newer patch owns the window: its own start re-opened it.
      if (S.inlineSassGen === started)
        announceInlineSassPhase("end", name0, file0, blocks0);
    }
  }
  async function inlineSassPatchRun(p, gen, requestedMode) {
    const mine = ++S.inlineSassGen;
    const patchDocument = S.DOC, patchOperation = patchDocument.operation;
    const patchSnapshot = patchOperation?.snapshot;
    let patchHistoryGeneration = null;
    let provisionalPainted = false;
    const historyCurrent = () => patchHistoryGeneration !== null &&
      window.SassEdit?.historyGeneration?.() === patchHistoryGeneration;
    const superseded = (reply) => {
      // Typing preserves the history owner; a reload, undo or newer patch replaces it.
      if (S.DOC === patchDocument && patchDocument.operation === patchOperation &&
          mine === S.inlineSassGen && S.DOC.selection === gen && S.DOC.file === file &&
          S.DOC.dirty && reply?.ok === true && !isCancelled(reply) && historyCurrent()) {
        try { window.SassEdit?.historyChanged?.(reply); } catch (e) { /* history keeps its view */ }
      }
      if (reply?.ok === true && patchDocument.operation === patchOperation &&
          S.DOC === patchDocument) window.LiveEdit?.clearInlineError?.();
      if (reply?.ok === true || provisionalPainted) {
        const adopted = window.OutputPane?.adoptCapture?.(capture, true);
        if (adopted) window.OutputPane?.clearInlineSass?.(name, adopted);
      }
      if (mine === S.inlineSassGen) S.inlineSassStale = mine;
      if (patchOperation) {
        patchOperation.patchSuperseded = true;
        if (patchOperation.shot) patchOperation.shot.superseded = true;
      }
      if (tickOwned(myTick)) resetStatusToCurrent();
      return false;
    };
    // An armed Run that waits on this patch (afterInlineSass) may send its request once this patch is the page's
    // active one.
    const runReady = (reply) => {
      const ready = patchOperation && patchOperation.runReady;
      if (typeof ready !== "function" || ranInOp || S.DOC !== patchDocument || S.DOC.dirty ||
          patchDocument.operation !== patchOperation || mine !== S.inlineSassGen ||
          S.DOC.selection !== gen || S.DOC.file !== file) return;
      const pid = Number(reply && reply.patch_id);
      if (!(pid > 0) || window.AppLive?.activePatch?.() !== pid) return;
      ready(mine);
    };
    S.patchRun = null;                   // the run that rode this patch (the loop record's step)
    let capture = window.OutputPane?.beginCapture("inlineSass");
    const n = inlineSassBlocks(p);
    const name = sanitizeName((p && p.name) || S.DOC.name);
    const file = S.DOC.file;
    const pressId = S.DOC.shot?.docGen === gen ? S.DOC.shot.pressId : null;
    // The one forced request is consumed by this
    // request whatever happens to it. Guarded: the node harness lifts this function
    // without the module state.
    const hasForce = typeof S.inlineSassForce !== "undefined";
    // With the refusal's base_sha256 the serve forces only that very build; else the standing setting.
    const retry = hasForce && S.inlineSassForce?.name === name ? S.inlineSassForce : null;
    const force = retry
      ? (retry.base || true)
      : (typeof inlineSassForceSetting === "function" && inlineSassForceSetting());
    if (hasForce) S.inlineSassForce = null;
    const subject = { p: p, gen: gen, name: name, file: file, run: null };
    if (typeof S.lastPatchSubject !== "undefined") S.lastPatchSubject = subject;
    // The build ledger, built once: the output pane draws its compile half from it.
    const ctx = { name: name,
                  inline_mode: requestedMode || retry?.run?.mode || (typeof armedNow === "function" ? armedNow() : null),
                  artifact: (p && p.artifact) || null,
                  timings: (p && p.timings) || null,
                  elapsed_ms: (p && typeof p.elapsed_ms === "number") ? p.elapsed_ms : null };
    // The client wall of that same build, matched by reply identity.
    const bTotal = (S.DOC.build && S.DOC.build.p === p) ? S.DOC.build.totalMs : null;
    const buildStartedAt = S.DOC.operation?.kind === "build" && S.DOC.operation.pending
      ? S.DOC.operation.startedAt : null;
    const progressStartedAt = buildStartedAt ?? performance.now();
    // Two clients editing one artifact name can pair one's build with the other's patch:
    // combine only when the patch's base_sha256 is our build's cubin. Unknown stays null.
    const expectStampP = (async () => {
      if (p && typeof p.cubin_sha256 === "string") return p.cubin_sha256;
      const vid = (p && typeof p.version_id === "string") ? p.version_id : null;
      if (!vid) return null;
      try {
        const vr = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/versions");
        const vj = await vr.json();
        const d = (vj && Array.isArray(vj.versions))
          ? vj.versions.find((v) => v && v.id === vid) : null;
        const sha = d && d.hashes && d.hashes.cubin_sha256;
        return (typeof sha === "string" && sha) ? sha : null;
      } catch (e) { return null; }
    })();
    // Every strip write goes through one composer that prints the build's summary in
    // front of the inline-SASS half, so the patch never deletes the build's line.
    // This leg is detached from `busy`, so `myTick` asks whether it may still paint.
    let myTick = null;
    const say = (html, cls, opt) => {
      if (!tickOwned(myTick)) return;   // a NEWER op owns the strip
      const o = opt || {};
      // No build, or one the patch reply disowns: the patch half stands alone and says whose cubin it patched.
      if (!p || typeof p !== "object" || ctx.stamp_mismatch) {
        const MMTXT = "The patch belongs to a different build. Build again to update this program.";
        const note = ctx.stamp_mismatch
          ? ' <span class="se-note ed-clamp" title="' + MMTXT + '">— ' +
            MMTXT + "</span>"
          : "";
        setStatus(html + note, cls); S.DOC.statusKind = cls || "idle"; return;
      }
      const completedMs = buildStartedAt != null ? Math.round(performance.now() - buildStartedAt) : bTotal;
      setBuildStatus(p, completedMs, {html, cls, fold: o.fold || ""});
    };
    const cap = S.API && S.API.inline_sass;
    if (cap && cap.available === false) {
      // The serve cannot run the engine: one honest line, no POST.
      announceInlineSass(name, file, null);
      const failure = window.LiveEdit?.reportInlineError?.({ok: false, stage: "unavailable"});
      if (failure) window.OutputPane?.showInlineSass(failure, {compile: ctx, capture});
      return false;
    }
    const mode = inlineSassMode();
    const sbScope = inlineSassSbScope();
    const onPressure = inlineSassOnPressure();
    const predLiveOut = inlineSassPredLiveOut();
    // The build's summary stays while the patch runs. A non-default scope rides the line: a kernel-wide re-solve must never be silent.
    // A stricter posture changes which edits land, so it is never silent; a narrow strip may cut it, so its own
    // hover holds it whole.
    const posture = (mode ? "sched " + mode : "sched") + (sbScope === "block" ? "" : ", SB " + sbScope) +
                    (predLiveOut === "warn" ? "" : ", live-out preds " + predLiveOut);
    const running = '<span class="badge">inline SASS</span> ' +
                    '<span class="ed-ms" title="' + esc(posture) + '">' + esc(posture) + "</span> ";
    // `name` is the cancel subject: the patch runs in that artifact's lane, so POST /api/cancel {name} interrupts it.
    myTick = startTick("patching " + n + " __sass__ block" + (n === 1 ? "" : "s"),
              (p && typeof p === "object")
                ? buildSummary(p, bTotal, { html: running, bare: true }).html + " "
                : running,
              name, undefined, undefined, undefined, progressStartedAt);
    // With run or time armed the patch request carries the launch bag and verify
    // "parallel", so the serve runs the patched bytes the moment they are final. No
    // `compare`: side 0 would be the marker twin. A skip falls back to fireArmed. The
    // typeof guard is for the node harness, which lifts this function alone.
    const inOp = (typeof inlineSassRunBag === "function")
      // a forced retry of a press that sent its patch alone builds that press's run now: nothing else fires it
      ? (retry ? (retry.run ? await inlineSassRunBag(mine, gen, file, retry.run)
               : retry.armed ? await inlineSassRunBag(mine, gen, file, null, null, retry.armed) : null)
               : await inlineSassRunBag(mine, gen, file)) : null;
    const deferred = patchOperation?.buildOnly ? patchOperation.retryRun : null;
    subject.run = inOp || (deferred && typeof inlineSassRunBag === "function"
      ? await inlineSassRunBag(mine, gen, file, null, deferred) : null);
    if (S.DOC === patchDocument && S.DOC.dirty) {
      stopTick(myTick);
      if (typeof settlePatchAhead === "function")
        settlePatchAhead(p).catch(() => { /* history keeps its view */ });
      return superseded();
    }
    if (inOp) window.OutputPane?.advanceBusy?.(inOp.mode === "time" ? "timing…" : "running…",
      S.DOC.shot?.busyToken);
    let runCapture = inOp ? window.OutputPane?.beginCapture("run", { afterRun: patchOperation?.shot?.afterRun }) : null;
    const armedMode = typeof armedNow === "function" ? armedNow() : "";
    const armedFn = !inOp && !retry && (armedMode === "run" || armedMode === "time")
      ? (document.getElementById("func")?.value || null) : null;
    // what a forced retry of this patch runs: the armed mode and function, and the press's own keys (a Power capture's,
    // a Run alone's compare), since that press is spent by the time a retry is asked for
    const press = S.DOC.shot;
    if (armedFn) subject.armed = { mode: armedMode, fn: armedFn,
                                   step: (press?.docGen === gen && press.stepLaunch) || null };
    let r = null;
    try {
      patchHistoryGeneration = window.SassEdit?.historyGeneration?.() ?? null;
      const body = JSON.stringify(patchBody({ p, name, inOp, armedFn, pressId, force, sbScope, onPressure, predLiveOut }));
      // this build's request sent ahead of the panes' reload (patchAhead), when it is this very request
      const ahead = typeof takePatchAhead === "function" ? takePatchAhead(p, body) : null;
      const resp = await (ahead || (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/inline_sass", {
        method: "POST", headers: { "Content-Type": "application/json" }, body }));
      r = await resp.json();
    } catch (e) { r = null; }
    stopTick(myTick);                  // a newer op's timer keeps running
    // every block compiled out: ok, but nothing patched (outputpane_insass.js insassCompiledOut)
    const compiledOut = r?.ok === true && r.patch_id === null && Number(r.compiled_out) > 0;
    if (r?.ok === true && !compiledOut && patchOperation) {
      patchOperation.patchLanded = true;
      // what the loop record's build says of the patch (livearmed.js patchLanded): its warnings, an unverified schedule
      patchOperation.patchFacts = { warnings: r.warnings, unverified_schedule: r.unverified_schedule };
    }
    // Publish a riding result only after the asynchronous source and pane checks settle.
    let ranInOp = false;
    const renderRun = (adopt = true) => {
      if (ranInOp) return;
      // no reference was pinned when the run read it (the build's twin did not build): nothing ran, so the chain
      // fires the Run the old way, which reads the pin first and checks against nothing
      if (inOp?.params?.ref === "ref" && r?.run?.code === "no_reference") return;
      if (runCapture && adopt) {
        runCapture = window.OutputPane?.adoptCapture?.(runCapture, true);
        if (!runCapture) return;
      }
      if (inOp && r && typeof r === "object" && r.run && typeof r.run === "object"
          && mine === S.inlineSassGen && window.OutputPane?.captureCurrent(runCapture) !== false
          && window.SassEdit && SassEdit.renderPendingRun) {
        try {
          const runPl = Object.assign({}, r.run,
            (r.unverified_schedule && typeof r.unverified_schedule === "object")
              ? { unverified_schedule: r.unverified_schedule } : {},
            (r.schedule_verdict && typeof r.schedule_verdict === "object")
              ? { schedule_verdict: r.schedule_verdict } : {});
          SassEdit.renderPendingRun(runPl, {
            fn: inOp.fn, topId: r.patch_id, capture: runCapture,
            verb: inOp.mode, panesPending: r.ok === true,
            resultClock: p?.e2e_clock ?? window.BuildProfile?.clockId?.(),
            invalidated: !!(r.run.invalidated || r.ok !== true),
            reason: r.run.invalidated_reason || (r.ok !== true ? r.error : undefined) });
          ranInOp = true;
          S.patchRun = (r.run.invalidated || r.ok !== true)
            ? Object.assign({}, runPl, { ok: false, error: r.run.invalidated_reason || r.error || "the run was invalidated" })
            : runPl;
        } catch (e) { console.error("inline-SASS in-op run render", e); }
      }
    };
    try {
    // Accept the bundled run while its working operation still owns the reply. Its panes gate the paint,
    // even if a saved view opens during their read; selection changes must not discard an accepted result.
    if (r?.ok === true && !r.diagnostics?.length && patchDocument.operation === patchOperation &&
        !patchDocument.dirty && window.LiveEdit?.workingDocumentIdentity?.() === patchDocument.identity &&
        window.OutputPane?.captureCurrent(runCapture) !== false) renderRun(false);
    // An Undo landed while this patch built, and the serve kept it: the patch is superseded, not a failure.
    // A state another tab or agent moved is this page's to say, so it paints as the refusal it is.
    if (r?.ok === false && r.code === "expect_mismatch" && !historyCurrent()) return superseded();
    const moved = S.DOC !== patchDocument || S.DOC.look || S.DOC.selection !== gen;
    if (moved && (r?.ok !== true || r.diagnostics?.length) && patchSnapshot &&
        patchDocument.operation === patchOperation && !patchDocument.dirty) {
      const expectedSha = await expectStampP;
      if (patchDocument.operation !== patchOperation || patchDocument.dirty) return superseded();
      ctx.base_cubin_sha256 = expectedSha;
      ctx.stamp_mismatch = !!(expectedSha && r?.base_sha256 && r.base_sha256 !== expectedSha);
      const raw = ctx.stamp_mismatch ? {...r, stage: "stale", diagnostics: [], explain: null} : r;
      const failure = T.inlineFailure(raw, patchDocument);
      const outcome = {kind: "error", status: 200, ...patchSnapshot, p: failure,
        inlineSass: {compile: ctx, subject}};
      // Keep the failure with its working document even if navigation retired
      // the output capture. Source equality is checked when the outcome paints.
      if (S.DOC === patchDocument && !S.DOC.look) T.applyOutcome(outcome, true);
      else patchDocument.outcome = outcome;
      // Navigation keeps the failure on its source document. A capture retired
      // by another working kernel must never be adopted as that kernel's result.
      if (S.DOC === patchDocument && window.OutputPane?.captureCurrent(capture) !== false)
        window.OutputPane?.showInlineSass(failure, {compile: ctx, capture});
      return false;
    }
    // Superseded by a newer build, or the user moved: this verdict paints nothing.
    if (window.OutputPane?.captureCurrent(capture) === false && !S.DOC.look &&
        mine === S.inlineSassGen && S.DOC.selection === gen && S.DOC.file === file &&
        r?.ok === true && Number(r.patch_id) > 0 &&
        Number(r.patch_id) === window.AppLive?.activePatch?.()) {
      capture = OutputPane.adoptCapture(capture);
      if (!capture) return superseded();
    }
    if (window.OutputPane?.captureCurrent(capture) === false) return superseded();
    if (S.DOC.look && (S.DOC.selection !== gen || S.DOC.file !== file)) {
      const expectedSha = await expectStampP;
      if (window.OutputPane?.captureCurrent(capture) === false) return superseded();
      ctx.base_cubin_sha256 = expectedSha;
      ctx.stamp_mismatch = !!(expectedSha && r?.base_sha256 && r.base_sha256 !== expectedSha);
      if (isCancelled(r)) OutputPane.clearInlineSass(name, capture);
      else OutputPane.showInlineSass(r || {ok: false, stage: "response", error: "No readable inline SASS reply"},
        {compile: ctx, capture});
      return false;
    }
    if (mine !== S.inlineSassGen || S.DOC.selection !== gen || S.DOC.file !== file) {
      // Never strand this op's tick over a document it is not about; a newer op may own the strip.
      if (mine === S.inlineSassGen && tickOwned(myTick)) resetStatusToCurrent();
      return superseded();
    }
    if (r?.ok === true && patchHistoryGeneration !== null && !historyCurrent()) return superseded();
    if (S.DOC.dirty || !tickOwned(myTick)) return superseded(r);
    // Activation and verification are separate facts. Even an invalidated patch
    // must be adopted, so the pane and history describe the bytes on record.
    if (r?.ok === true && r.diagnostics?.length) {
      try { window.SassEdit?.historyChanged?.(r); }
      catch (e) { /* The verification diagnostic remains visible. */ }
      try { await window.AppLive?.refreshActiveSass?.({name, target: r}); }
      catch (e) { /* The verification diagnostic remains the primary failure. */ }
      if (mine !== S.inlineSassGen || S.DOC.selection !== gen || S.DOC.file !== file) return superseded();
      if (window.OutputPane?.captureCurrent(capture) === false) {
        capture = OutputPane.adoptCapture(capture, true);
        if (!capture) return superseded();
      }
      r = {...r, ok: false};
    }
    if (S.DOC.dirty || !tickOwned(myTick)) return superseded(r);
    if (!r || typeof r !== "object") {
      announceInlineSass(name, file, null);
      const failure = window.LiveEdit?.reportInlineError?.({ok: false, stage: "response"});
      if (failure) window.OutputPane?.showInlineSass(failure, {compile: ctx, capture});
      return false;
    }
    // Patching has replied, but adopting its panes still needs the snapshot.
    // Keep this phase visible and timed; a completed patch cannot be cancelled.
    if (r.ok === true && !compiledOut && tickOwned(myTick)) {
      const patched = '<span class="badge ok">inline SASS patched</span> ';
      myTick = startTick("loading patched SASS panes",
        p && typeof p === "object"
          ? buildSummary(p, bTotal, { html: patched, bare: true }).html + " "
          : patched, name, undefined, undefined, undefined, progressStartedAt);
    }
    try {
    // Settled before anything paints: the line and the paired ledger both read it.
    let expectedSha = null;
    try { expectedSha = await expectStampP; } catch (e) { expectedSha = null; }
    if (S.DOC.dirty || !tickOwned(myTick)) return superseded(r);
    if (mine !== S.inlineSassGen || S.DOC.selection !== gen || S.DOC.file !== file) {
      if (mine === S.inlineSassGen && tickOwned(myTick)) resetStatusToCurrent();
      return superseded();
    }
    if (r?.ok === true && patchHistoryGeneration !== null && !historyCurrent()) return superseded();
    ctx.base_cubin_sha256 = expectedSha;
    ctx.stamp_mismatch = !!(expectedSha && typeof r.base_sha256 === "string" &&
                            r.base_sha256 !== expectedSha);
    // Cancelled is neither a refusal nor a pass: the op is fail-closed server-side,
    // so nothing may claim a patch exists. Decorations clear, the previous report
    // card retires, and the strip says what happened in neither red nor green.
    if (isCancelled(r)) {
      announceInlineSass(name, file, r);
      S.inlineSassCancelled = mine;
      r = window.LiveEdit?.reportInlineError?.(r) || r;
      window.OutputPane?.showInlineSass(r, {compile: ctx, capture});
      return false;
    }
    if (r.ok !== true) {
      if (ctx.stamp_mismatch) r = {...r, stage: "stale", diagnostics: [], explain: null};
      if (typeof T !== "undefined" && T.inlineFailure) r = T.inlineFailure(r);
      announceInlineSass(name, file, r);
    }
    const showReport = () => {
      if (!S.DOC.dirty && window.OutputPane && OutputPane.showInlineSass) {
        // The two stage ledgers sit side by side. A broken renderer must not swallow the verdict.
        try {
          OutputPane.showInlineSass(r, {compile: ctx, capture});
          provisionalPainted = r.ok === true;
        }
        catch (e) { console.error("inline-SASS report render", e); }
      }
    };
    if (r.ok !== true) {
      renderRun();
      const failure = r;
      const show = () => {
        showReport();
        if (window.LiveEdit?.reportInlineError) LiveEdit.reportInlineError(failure);
        else {
          const report = OutputPane.inlineSassStatus(failure, ctx);
          say(report.html, report.kind, report);
        }
      };
      // an automatic build's block error waits for the editor's quiet, as its compile error does (livebuild.js)
      const outcome = {kind: "error", status: 200, ...patchSnapshot, p: failure, inlineSass: {compile: ctx, subject}};
      if (!(S.DOC === patchDocument && patchSnapshot && T.holdsAutoFailure(patchOperation, outcome, show))) show();
      return false;
    }
    showReport();
    // The patch is the active cubin now (an inline-sass history node): show it as after an apply.
    if (window.SassEdit && SassEdit.historyChanged) {
      try { SassEdit.historyChanged(r); } catch (e) { /* pane keeps its view */ }
    }
    let paneError = "";
    if (window.AppLive && AppLive.refreshActiveSass) {
      try {
        // A run reads nothing of this patch but its id and the state shown, so an armed run waiting on it sends its
        // request the moment the refresh makes the patch active (onActive), before the panes repaint and while the
        // patched rows load. Once more when the refresh first waits, for a patch it found active already.
        const view = AppLive.refreshActiveSass({ name: name, target: r, onActive: () => runReady(r) });
        runReady(r);
        const shown = await view;
        if (shown && shown.ok === false) paneError = shown.error || "pane refresh failed";
      } catch (e) { paneError = String(e.message || e); }
    }
    if (patchDocument.operation !== patchOperation ||
        mine !== S.inlineSassGen || S.DOC.selection !== gen || S.DOC.file !== file) {
      if (mine === S.inlineSassGen && tickOwned(myTick)) resetStatusToCurrent();
      return superseded();
    }
    stopTick(myTick);
    window.LiveEdit?.clearInlineError?.();
    if (S.DOC.dirty) return superseded();
    if (window.OutputPane && OutputPane.showInlineSass) {
      capture = OutputPane.adoptCapture(capture);
      if (!capture) return superseded();
      try { OutputPane.showInlineSass(r, {compile: ctx, capture}); }
      catch (e) { console.error("inline-SASS pane timing", e); }
    }
    renderRun();
    // The register map only now, against the patch the panes adopted.
    announceInlineSass(name, file, r);
    const report = OutputPane.inlineSassStatus(r, {...ctx, blocks: n, mode, paneError});
    say(report.html, report.kind, report);
    // "ran": the armed run rode this patch; the chain must not fire it again.
    return ranInOp ? "ran" : true;
    } finally { stopTick(myTick); }
    } finally {
      if (ranInOp) window.OutputPane?.releasePendingResult?.(runCapture);
    }
  }
  // Null when the chain must fire the old way (nothing armed, no serve support, an
  // unread pin, a refusal). Awaits the panel's preview since the bag reads it.
  async function inlineSassRunBag(mine, gen, file, retry, deferred, rides) {
    const intent = retry || deferred;
    // `rides`: the {mode, fn} a press armed when it sent its patch alone; a one-shot press is spent by now
    const armedMode = intent ? intent.mode : rides ? rides.mode : armedNow();
    if (armedMode !== "run" && armedMode !== "time") return null;
    const cap = S.API && S.API.inline_sass;
    // A fresh build sends its patch alone when the serve says so (run_parallel false), and its Run follows the
    // reply. A forced or deferred retry has no later step that fires its Run, so it rides the patch as before.
    if (!(cap && (cap.run_parallel === true || ((intent || rides) && cap.available)))) return null;
    if (!Panes.execAvailable(S.API)) return null;
    // Your Modal GPU runs only the relayed ops, so the patch goes alone and the armed run follows it, stamped
    if (window.KboxLink?.view?.().on) return null;
    if (!(window.SassEdit && SassEdit.pendingRunParams && SassEdit.renderPendingRun &&
          window.LaunchPanel && LaunchPanel.paramsOf)) return null;
    const psub = LaunchPanel.subject ? LaunchPanel.subject() : null;
    if (psub && psub.kind && psub.kind !== "artifact") return null;
    try {
      if (LaunchPanel.ready) { try { await LaunchPanel.ready(); } catch (e) { /* refused */ } }
      if (mine !== S.inlineSassGen || S.DOC.selection !== gen || S.DOC.file !== file || S.DOC.dirty) return null;
      if (!intent && !rides && armedNow() !== armedMode) return null;          // disarmed while we waited
      // Compilation succeeded. This patch decides its diagnostic, while all
      // other launch requirements still apply to the bundled run.
      if (LaunchPanel.blocked && LaunchPanel.blocked("run", false, {compileErr: null})) return null;
      const sel = document.getElementById("func");
      const fn = intent ? intent.fn : rides ? rides.fn : sel && sel.value;
      if (!fn) return null;
      if (retry) return {mode: armedMode, fn, params: {...retry.params}};
      if (deferred && !deferred.params) return null;
      // the press's own keys (a Power capture's, a Run alone's compare), or those a forced retry kept of its press
      const press = S.DOC.shot;
      const step = deferred ? null : rides ? rides.step || null : (press?.docGen === gen && press.stepLaunch) || null;
      // An unread pin leaves whether the Run checks against it unknown: it fires after the patch, which waits for the
      // read (livearmed.js). A build's reply says the pin, so after a build it is known at once. A kernel whose compare
      // chooser is off checks against nothing, so its Run rides the patch whatever the pin, and so does a press whose
      // own compare runs alone (a Run alone's null, laid over the bag below).
      const RC = window.RefCompare;
      const tgt = step && "compare" in step ? step.compare
        : (!psub || typeof LaunchRules !== "object") ? "ref" : LaunchRules.compareTarget(psub.name);
      const needsRef = tgt === "ref" || tgt === "stated";
      if (!deferred && (armedMode === "run" || armedMode === "time") && needsRef && RC && RC.known && !RC.known()) return null;
      const L = deferred ? {...deferred.params} : LaunchPanel.paramsOf("run", { timed: armedMode === "time" });
      if (step) LiveParts.stepInto(L, step);
      // A target the chooser names but the bag cannot use (no pin, no state B, the marker twin as the original) never
      // rides the patch alone: the Run fires after it, where it is refused in #lxCmpWarn's words (livearmed.js).
      if (!deferred && (L.compare == null || L.compare === false) && !(step && "compare" in step) &&
          LaunchPanel.compareChosen && LaunchPanel.compareChosen() !== "none") return null;
      const params = SassEdit.pendingRunParams(L);
      // side 0 is an explicit ref target (ref/stated/v_.../patch:...) or nothing: an inline SASS build's original is its marker twin
      if (!params.ref) { delete params.compare; delete params.ref; }
      return { mode: armedMode, fn: fn, params: params };
    } catch (e) { return null; }
  }
  // The run leg waits for the inline-SASS patch (`pending`; null fires at once). A
  // refusal does not run: the strip says which step did not fire and why. Every
  // exit that does not call `go` calls `drop(why)`, or a chain's spinner stays up.
  const AHEAD_RETRY_MS = 50;
  function afterInlineSass(pending, gen, file, armed, go, drop) {
    if (!pending) { go(); return; }
    const patchGeneration = S.inlineSassGen;
    const patchOperation = S.DOC.operation;
    // A chain that does not fire leaves no run request waiting for it (livearmed.js runAhead).
    const dropped = (why) => { window.SassEdit?.dropAhead?.(); if (drop) drop(why); };
    // An armed Run or Time sends its request once its patch is the page's active one (inlineSassPatchRun's
    // runReady), while the patched rows load. Everything on the page still happens in the order below: the chain
    // fires the run after the patch ends, and that run collects the reply rather than sending again.
    // runAhead sends only while every one of its gates is open (the launch panel settled, the reference known, nothing
    // busy), and a gate shut at runReady's instant, likelier on a loaded box, used to lose the head start for good. So
    // it asks again every AHEAD_RETRY_MS until it sends or the patched rows land, when the run goes in its turn anyway
    // (test_early_armed_fire_ui, 24 reds that passed alone).
    let aheadTimer = null;
    if ((armed === "run" || armed === "time") && patchOperation && typeof patchOperation === "object") {
      patchOperation.runReady = (generation) => {
        patchOperation.runReady = null;
        const ahead = () => {
          aheadTimer = null;
          // a newer build or press (a new operation or generation) owns the page now: this one's run must not go
          if (generation !== patchGeneration || S.inlineSassGen !== patchGeneration ||
              S.DOC.operation !== patchOperation || S.DOC.selection !== gen || S.DOC.file !== file) return;
          if (!T.runAhead?.(armed, patchOperation.shot || null)) aheadTimer = setTimeout(ahead, AHEAD_RETRY_MS);
        };
        ahead();
      };
    }
    pending.then((patched) => {
      clearTimeout(aheadTimer);
      aheadTimer = null;
      if (patchOperation && patchOperation.runReady) patchOperation.runReady = null;
      if (S.DOC.selection !== gen || S.DOC.file !== file) {
        dropped("the document changed before the inline-SASS patch landed");
        return;
      }
      if (patched) { go(patched); return; }
      const cancelled = S.inlineSassCancelled === patchGeneration;
      if (S.inlineSassStale === patchGeneration || S.inlineSassGen !== patchGeneration) {
        dropped((patchOperation?.patchLanded
          ? 'The source changed after this build, so the queued action did not start. '
          : 'The source changed before inline SASS was ready. ') +
          '<button type="button" data-ks-act="source-rebuild">Build again</button>');
        return;
      }
      dropped(esc(S.DOC.inlineError?.error || (cancelled
        ? "The inline SASS patch was cancelled. Build again to retry."
        : "The inline SASS patch failed. Check the block and build again.")));
    }).catch((e) => {
      clearTimeout(aheadTimer);
      console.error("inline-SASS chain", e);
      dropped("the inline-SASS step failed: " + esc(String((e && e.message) || e)));
    });
  }
  // The editor takes the serve's status as it lands (Panes.onStatus): a status it already had only repaints its mode.
  function statusLanded(st, came) {
    // A cpu-only server runs nothing after a build, so the build loop's "then" choice goes (liveedit.js armedNow)
    const then = Panes.cpuOnly && Panes.cpuOnly(S.API) ? document.getElementById("edAutoRun") : null;
    if (then) { then.hidden = true; then.style.display = "none"; }
    paintMode(!!st && !came);
  }
  return { fireSassInput, isCancelled, inlineSassBlocks, inlineSassSbScope,
    inlineSassOnPressure, inlineSassPredLiveOut, inlineSassMode, announceInlineSass,
    announceInlineSassPhase, inlineSassPatch, inlineSassPatchRun, afterInlineSass, statusLanded, patchAhead, settlePatchAhead,
    patchOutFor };
};
